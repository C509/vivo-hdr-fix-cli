from __future__ import annotations

import math
import os
import stat
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .hdr_meta import (
    DEFAULT_GAMMA,
    DEFAULT_OFFSET,
    MPF_TIFF_OFFSET_IN_SEGMENT,
    MPF_WIRE_LEN,
    GainMapParams,
    GainMapXMPInfo,
    InvalidHDRMetadataError,
    ISO21496Metadata,
    MalformedXMPError,
    MPFData,
    PrimaryXMPInfo,
    build_gainmap_xmp_segment,
    build_iso21496_gainmap_segment,
    build_iso21496_primary_segment,
    build_mpf_segment,
    build_primary_xmp_segment,
    is_iso21496_segment,
    is_mpf_segment,
    is_standard_xmp_segment,
    parse_gainmap_xmp_payload,
    parse_iso21496_payload,
    parse_mpf_payload,
    parse_primary_xmp_payload,
    strip_hdr_from_xmp_payload,
)
from .jpeg import (
    InvalidJPEGError,
    JPEGImage,
    JPEGSegment,
    VivoHDRFixError,
    build_jpeg,
    extract_pixel_fingerprint,
    find_insertion_index,
    parse_jpeg,
    segment_offsets,
)
from .vivo import (
    STREAMDATA_TAG,
    InvalidVivoContainerError,
    VivoContainer,
    VivoStream,
    gainmap_offset_in_trailer,
    has_vivo_footer,
    parse_vivo_trailer,
    reorder_gainmap_first,
    serialize_vivo_trailer,
)


class VerificationError(VivoHDRFixError):
    """Raised when post-conversion binary or invariant verification fails."""


class ConvertMode(str, Enum):
    DUAL = "dual"
    DUAL_REORDERED = "dual-reordered"
    CLEAN = "clean"


class ConvertStatus(str, Enum):
    CONVERTED = "converted"
    DRY_RUN = "dry_run"
    SKIPPED_ALREADY_CONVERTED = "skipped_already_converted"
    SKIPPED_ALREADY_STANDARD_HDR = "skipped_already_standard_hdr"
    SKIPPED_NOT_VIVO = "skipped_not_vivo"
    SKIPPED_NO_GAINMAP = "skipped_no_gainmap"
    SKIPPED_NO_HDR_GAIN = "skipped_no_hdr_gain"
    ERROR = "error"


@dataclass(frozen=True)
class ConvertOptions:
    mode: ConvertMode = ConvertMode.DUAL
    gamma: float = DEFAULT_GAMMA
    offset: float = DEFAULT_OFFSET
    force: bool = False
    dry_run: bool = False
    in_place: bool = False
    backup: bool = False
    preserve_timestamps: bool = True


@dataclass(frozen=True)
class InspectReport:
    path: Optional[str]
    file_size: int
    is_valid_jpeg: bool
    has_vivo_container: bool
    vivo_version: Optional[str]
    vivo_max_gain: Optional[float]
    vivo_stream_count: int
    vivo_streams: Tuple[Dict[str, Any], ...]
    has_watermark: bool
    has_gainmap_stream: bool
    has_mpf: bool
    has_iso21496_primary: bool
    has_xmp_gcontainer: bool
    has_iso21496_gainmap: bool
    has_xmp_hdrgm: bool
    gainmap_headroom_linear: Optional[float]
    is_standard_hdr: bool


@dataclass(frozen=True)
class VerifyReport:
    ok: bool
    errors: Tuple[str, ...]
    warnings: Tuple[str, ...]
    inspect: Optional[InspectReport]


@dataclass(frozen=True)
class ConvertResult:
    source: Path
    destination: Optional[Path]
    status: ConvertStatus
    mode: ConvertMode
    input_size: int
    output_size: Optional[int]
    size_delta: Optional[int]
    max_gain: Optional[float]
    message: str
    error: Optional[str] = None


def _locate_gainmap_bytes_from_primary(
    data: bytes,
    primary: JPEGImage,
    mpf_seg_offset: Optional[int],
    mpf_data: Optional[MPFData],
    prim_xmp: Optional[PrimaryXMPInfo],
) -> Optional[bytes]:
    if mpf_seg_offset is not None and mpf_data is not None and len(mpf_data.entries) >= 2:
        fallback_slice: Optional[bytes] = None
        for entry in mpf_data.entries[1:]:
            gm_off = mpf_seg_offset + MPF_TIFF_OFFSET_IN_SEGMENT + entry.offset
            gm_end = gm_off + entry.size
            if entry.size <= 0 or gm_off < primary.primary_size() or gm_end > len(data):
                continue
            candidate = data[gm_off:gm_end]
            if fallback_slice is None:
                fallback_slice = candidate
            try:
                cand_img = parse_jpeg(candidate)
            except InvalidJPEGError:
                continue
            for seg in cand_img.segments:
                if is_iso21496_segment(seg):
                    try:
                        if not parse_iso21496_payload(seg.payload).is_version_only:
                            return candidate
                    except InvalidHDRMetadataError:
                        pass
                elif is_standard_xmp_segment(seg):
                    try:
                        if parse_gainmap_xmp_payload(seg.payload) is not None:
                            return candidate
                    except (MalformedXMPError, InvalidHDRMetadataError):
                        pass
        if fallback_slice is not None:
            return fallback_slice

    if prim_xmp is not None and prim_xmp.items:
        p_item = next((it for it in prim_xmp.items if it.semantic == "Primary"), None)
        g_item = next((it for it in prim_xmp.items if it.semantic == "GainMap"), None)
        if p_item is not None and g_item is not None and g_item.length is not None:
            gm_off = primary.primary_size() + p_item.padding
            gm_end = gm_off + g_item.length
            if g_item.length > 0 and gm_end <= len(data):
                return data[gm_off:gm_end]

    return None


def inspect_bytes(data: bytes, path: Optional[str] = None) -> InspectReport:
    """Inspect a JPEG byte buffer for Vivo XDR and standard Ultra HDR / ISO 21496-1 metadata."""
    file_size = len(data)
    try:
        primary = parse_jpeg(data)
    except InvalidJPEGError:
        return InspectReport(
            path=path,
            file_size=file_size,
            is_valid_jpeg=False,
            has_vivo_container=False,
            vivo_version=None,
            vivo_max_gain=None,
            vivo_stream_count=0,
            vivo_streams=(),
            has_watermark=False,
            has_gainmap_stream=False,
            has_mpf=False,
            has_iso21496_primary=False,
            has_xmp_gcontainer=False,
            has_iso21496_gainmap=False,
            has_xmp_hdrgm=False,
            gainmap_headroom_linear=None,
            is_standard_hdr=False,
        )

    offsets = segment_offsets(primary)
    mpf_data: Optional[MPFData] = None
    mpf_seg_offset: Optional[int] = None
    has_mpf = False
    has_iso21496_primary = False
    prim_xmp: Optional[PrimaryXMPInfo] = None
    has_xmp_gcontainer = False

    for idx, seg in enumerate(primary.segments):
        if is_mpf_segment(seg):
            try:
                mpf_data = parse_mpf_payload(seg.payload)
                mpf_seg_offset = offsets[idx]
                has_mpf = True
            except InvalidHDRMetadataError:
                pass
        elif is_iso21496_segment(seg):
            try:
                iso_meta = parse_iso21496_payload(seg.payload)
                if iso_meta.is_version_only:
                    has_iso21496_primary = True
            except InvalidHDRMetadataError:
                pass
        elif is_standard_xmp_segment(seg):
            try:
                info = parse_primary_xmp_payload(seg.payload)
                if info is not None:
                    prim_xmp = info
                    if any(it.semantic == "GainMap" for it in info.items):
                        has_xmp_gcontainer = True
            except (MalformedXMPError, InvalidHDRMetadataError):
                pass

    vivo_container: Optional[VivoContainer] = None
    try:
        vivo_container = parse_vivo_trailer(primary.trailing_data)
    except InvalidVivoContainerError:
        vivo_container = None

    has_vivo = vivo_container is not None
    vivo_version: Optional[str] = None
    vivo_max_gain: Optional[float] = None
    vivo_stream_count = 0
    vivo_streams: List[Dict[str, Any]] = []
    has_watermark = False
    has_gainmap_stream = False
    gm_bytes: Optional[bytes] = None

    if vivo_container is not None:
        vivo_version = vivo_container.version
        vivo_max_gain = vivo_container.max_gain
        vivo_stream_count = len(vivo_container.streams)
        has_watermark = vivo_container.has_watermark
        gm_idx = vivo_container.gainmap_index
        has_gainmap_stream = gm_idx is not None
        for i, s in enumerate(vivo_container.streams):
            vivo_streams.append(
                {
                    "index": i,
                    "group": s.group,
                    "stream_id": s.stream_id,
                    "fmt": s.fmt,
                    "size": len(s.data),
                    "is_gainmap": s.is_gainmap,
                    "is_watermark": s.is_watermark,
                }
            )
        if gm_idx is not None:
            gm_bytes = vivo_container.streams[gm_idx].data

    if gm_bytes is None:
        gm_bytes = _locate_gainmap_bytes_from_primary(
            data, primary, mpf_seg_offset, mpf_data, prim_xmp
        )

    has_iso21496_gainmap = False
    has_xmp_hdrgm = False
    gainmap_headroom_linear: Optional[float] = None

    if gm_bytes is not None:
        try:
            gm_img = parse_jpeg(gm_bytes)
            for seg in gm_img.segments:
                if is_iso21496_segment(seg):
                    try:
                        gm_iso = parse_iso21496_payload(seg.payload)
                        if not gm_iso.is_version_only:
                            has_iso21496_gainmap = True
                            if gm_iso.alternate_hdr_headroom is not None:
                                gainmap_headroom_linear = 2.0 ** gm_iso.alternate_hdr_headroom
                    except InvalidHDRMetadataError:
                        pass
                elif is_standard_xmp_segment(seg):
                    try:
                        gm_xmp = parse_gainmap_xmp_payload(seg.payload)
                        if gm_xmp is not None and gm_xmp.gain_map_max is not None:
                            has_xmp_hdrgm = True
                            if gainmap_headroom_linear is None:
                                gainmap_headroom_linear = 2.0 ** gm_xmp.gain_map_max
                    except (MalformedXMPError, InvalidHDRMetadataError):
                        pass
        except InvalidJPEGError:
            pass

    is_standard_hdr = (
        has_mpf
        and (has_iso21496_gainmap or has_xmp_hdrgm)
        and (has_iso21496_primary or has_xmp_gcontainer)
    )

    return InspectReport(
        path=path,
        file_size=file_size,
        is_valid_jpeg=True,
        has_vivo_container=has_vivo,
        vivo_version=vivo_version,
        vivo_max_gain=vivo_max_gain,
        vivo_stream_count=vivo_stream_count,
        vivo_streams=tuple(vivo_streams),
        has_watermark=has_watermark,
        has_gainmap_stream=has_gainmap_stream,
        has_mpf=has_mpf,
        has_iso21496_primary=has_iso21496_primary,
        has_xmp_gcontainer=has_xmp_gcontainer,
        has_iso21496_gainmap=has_iso21496_gainmap,
        has_xmp_hdrgm=has_xmp_hdrgm,
        gainmap_headroom_linear=gainmap_headroom_linear,
        is_standard_hdr=is_standard_hdr,
    )


def inspect_file(path: Path) -> InspectReport:
    p = Path(path)
    return inspect_bytes(p.read_bytes(), path=str(p))


def verify_bytes(
    data: bytes, *, expected_mode: Optional[ConvertMode] = None
) -> VerifyReport:
    """Strictly verify all structural, offset, metadata, and mode invariants of a converted HDR JPEG."""
    errors: List[str] = []
    warnings: List[str] = []
    report_inspect = inspect_bytes(data)

    try:
        primary = parse_jpeg(data)
    except InvalidJPEGError as exc:
        return VerifyReport(
            ok=False,
            errors=(f"Primary JPEG invalid: {exc}",),
            warnings=(),
            inspect=report_inspect,
        )

    if not extract_pixel_fingerprint(primary):
        errors.append("Primary JPEG has no image-coding segments")

    offsets = segment_offsets(primary)

    # 1. Primary MPF APP2
    mpf_indices = [i for i, s in enumerate(primary.segments) if is_mpf_segment(s)]
    mpf_data: Optional[MPFData] = None
    mpf_seg_offset: Optional[int] = None
    if len(mpf_indices) != 1:
        errors.append(f"Expected exactly 1 primary MPF segment, found {len(mpf_indices)}")
    else:
        mpf_idx = mpf_indices[0]
        mpf_seg_offset = offsets[mpf_idx]
        try:
            mpf_data = parse_mpf_payload(primary.segments[mpf_idx].payload)
        except InvalidHDRMetadataError as exc:
            errors.append(f"Invalid primary MPF payload: {exc}")

    # 2. Primary ISO 21496-1 APP2
    iso_prim_indices = [i for i, s in enumerate(primary.segments) if is_iso21496_segment(s)]
    if len(iso_prim_indices) != 1:
        errors.append(
            f"Expected exactly 1 primary ISO 21496-1 segment, found {len(iso_prim_indices)}"
        )
    else:
        try:
            iso_prim = parse_iso21496_payload(primary.segments[iso_prim_indices[0]].payload)
            if not iso_prim.is_version_only:
                errors.append("Primary ISO 21496-1 segment must be version-only (32B payload)")
            if iso_prim.min_version != 0:
                errors.append(
                    f"Primary ISO 21496-1 minimum_version expected 0, got {iso_prim.min_version}"
                )
        except InvalidHDRMetadataError as exc:
            errors.append(f"Invalid primary ISO 21496-1 payload: {exc}")

    # 3. Primary XMP APP1 (hdrgm:Version + GContainer)
    xmp_prim_indices = [
        i for i, s in enumerate(primary.segments) if is_standard_xmp_segment(s)
    ]
    prim_xmp: Optional[PrimaryXMPInfo] = None
    if not xmp_prim_indices:
        errors.append("Missing primary XMP APP1 segment")
    else:
        xmp_parse_error = False
        for idx in xmp_prim_indices:
            try:
                parsed = parse_primary_xmp_payload(primary.segments[idx].payload)
                if parsed is not None:
                    prim_xmp = parsed
                    break
            except (MalformedXMPError, InvalidHDRMetadataError) as exc:
                xmp_parse_error = True
                errors.append(f"Invalid primary XMP segment: {exc}")
        if prim_xmp is None and not xmp_parse_error:
            errors.append("Primary XMP segment missing GContainer/hdrgm metadata")

    primary_size = primary.primary_size()
    gm_abs_offset: Optional[int] = None
    gm_size: Optional[int] = None

    if mpf_data is not None and mpf_seg_offset is not None:
        if mpf_data.version != b"0100":
            errors.append(f"Unexpected MPF version {mpf_data.version!r}, expected b'0100'")
        if len(mpf_data.entries) < 2:
            errors.append(f"MPF must contain at least 2 entries, found {len(mpf_data.entries)}")
        else:
            e0, e1 = mpf_data.entries[0], mpf_data.entries[1]
            if e0.offset != 0:
                errors.append(f"MPF Entry 0 offset must be 0, got {e0.offset}")
            if e0.size != primary_size:
                errors.append(
                    f"MPF Entry 0 size ({e0.size}) != primary JPEG size ({primary_size})"
                )
            mpf_tiff_abs = mpf_seg_offset + MPF_TIFF_OFFSET_IN_SEGMENT
            gm_abs_offset = mpf_tiff_abs + e1.offset
            gm_size = e1.size
            if gm_size <= 0:
                errors.append("MPF Entry 1 size must be > 0")
            elif gm_abs_offset < primary_size or gm_abs_offset + gm_size > len(data):
                errors.append(
                    f"MPF Entry 1 range [{gm_abs_offset}, {gm_abs_offset + gm_size}) "
                    f"out of bounds for file size {len(data)} (primary_size={primary_size})"
                )

    primary_item = None
    gainmap_item = None
    if prim_xmp is not None:
        if not prim_xmp.has_hdrgm_version or prim_xmp.hdrgm_version != "1.0":
            errors.append(
                f"Primary XMP hdrgm:Version expected '1.0', got {prim_xmp.hdrgm_version!r}"
            )
        primary_item = next((it for it in prim_xmp.items if it.semantic == "Primary"), None)
        gainmap_item = next((it for it in prim_xmp.items if it.semantic == "GainMap"), None)
        if primary_item is None:
            errors.append("Primary XMP GContainer missing Primary item")
        if gainmap_item is None:
            errors.append("Primary XMP GContainer missing GainMap item")
        elif gainmap_item.length is None or gainmap_item.length <= 0:
            errors.append("Primary XMP GContainer GainMap item missing valid Item:Length")
        elif primary_item is not None:
            xmp_gm_abs = primary_size + primary_item.padding
            xmp_gm_len = gainmap_item.length
            xmp_total_end = xmp_gm_abs + xmp_gm_len + gainmap_item.padding
            if xmp_total_end != len(data):
                errors.append(
                    f"Primary XMP GContainer byte accounting mismatch: "
                    f"primary({primary_size}) + p_pad({primary_item.padding}) + "
                    f"gm_len({xmp_gm_len}) + gm_pad({gainmap_item.padding}) = "
                    f"{xmp_total_end} != file_size({len(data)})"
                )
            if gm_abs_offset is not None and xmp_gm_abs != gm_abs_offset:
                errors.append(
                    f"XMP GainMap offset ({xmp_gm_abs}) != MPF Entry 1 offset ({gm_abs_offset})"
                )
            if gm_size is not None and xmp_gm_len != gm_size:
                errors.append(
                    f"XMP GainMap length ({xmp_gm_len}) != MPF Entry 1 size ({gm_size})"
                )

    # 4. Gain map JPEG verification
    gm_iso: Optional[ISO21496Metadata] = None
    gm_xmp: Optional[GainMapXMPInfo] = None

    if (
        gm_abs_offset is not None
        and gm_size is not None
        and gm_size > 0
        and gm_abs_offset >= primary_size
        and gm_abs_offset + gm_size <= len(data)
    ):
        gm_slice = data[gm_abs_offset : gm_abs_offset + gm_size]
        try:
            gm_img = parse_jpeg(gm_slice)
        except InvalidJPEGError as exc:
            errors.append(f"Gain map JPEG invalid at offset {gm_abs_offset}: {exc}")
            gm_img = None

        if gm_img is not None:
            if gm_img.trailing_data:
                errors.append(
                    f"Gain map JPEG slice has {len(gm_img.trailing_data)} unexpected trailing bytes after EOI"
                )
            if not extract_pixel_fingerprint(gm_img):
                errors.append("Gain map JPEG has no image-coding segments")

            gm_iso_indices = [
                i for i, s in enumerate(gm_img.segments) if is_iso21496_segment(s)
            ]
            if len(gm_iso_indices) != 1:
                errors.append(
                    f"Expected exactly 1 gain map ISO 21496-1 segment, found {len(gm_iso_indices)}"
                )
            else:
                try:
                    gm_iso = parse_iso21496_payload(gm_img.segments[gm_iso_indices[0]].payload)
                    if gm_iso.is_version_only:
                        errors.append("Gain map ISO 21496-1 segment must not be version-only")
                    elif (
                        gm_iso.alternate_hdr_headroom is None
                        or gm_iso.alternate_hdr_headroom <= 0.0
                    ):
                        errors.append("Gain map ISO 21496-1 alternate_hdr_headroom must be > 0")
                    elif gm_iso.gain_map_max is None or gm_iso.gain_map_max[0] <= 0.0:
                        errors.append("Gain map ISO 21496-1 gain_map_max must be > 0")
                    elif gm_iso.gamma is None or gm_iso.gamma[0] <= 0.0:
                        errors.append("Gain map ISO 21496-1 gamma must be > 0")
                except InvalidHDRMetadataError as exc:
                    errors.append(f"Invalid gain map ISO 21496-1 payload: {exc}")

            gm_xmp_indices = [
                i for i, s in enumerate(gm_img.segments) if is_standard_xmp_segment(s)
            ]
            if not gm_xmp_indices:
                errors.append("Missing gain map XMP APP1 segment")
            else:
                for idx in gm_xmp_indices:
                    try:
                        parsed_gm = parse_gainmap_xmp_payload(gm_img.segments[idx].payload)
                        if parsed_gm is not None:
                            gm_xmp = parsed_gm
                            break
                    except (MalformedXMPError, InvalidHDRMetadataError) as exc:
                        errors.append(f"Invalid gain map XMP segment: {exc}")
                if gm_xmp is None:
                    errors.append("Gain map XMP segment missing hdrgm properties")
                else:
                    if gm_xmp.version != "1.0":
                        errors.append(
                            f"Gain map XMP hdrgm:Version expected '1.0', got {gm_xmp.version!r}"
                        )
                    if gm_xmp.gain_map_max is None or gm_xmp.gain_map_max <= 0.0:
                        errors.append("Gain map XMP hdrgm:GainMapMax must be > 0")
                    if gm_xmp.hdr_capacity_max is None or gm_xmp.hdr_capacity_max <= 0.0:
                        errors.append("Gain map XMP hdrgm:HDRCapacityMax must be > 0")
                    if gm_xmp.gamma is None or gm_xmp.gamma <= 0.0:
                        errors.append("Gain map XMP hdrgm:Gamma must be > 0")
                    if gm_xmp.base_rendition_is_hdr is not False:
                        errors.append("Gain map XMP hdrgm:BaseRenditionIsHDR must be False")

            # Cross-check ISO 21496-1 vs XMP hdrgm numerical agreement
            if gm_iso is not None and not gm_iso.is_version_only and gm_xmp is not None:
                tol = 1e-4
                if (
                    gm_iso.alternate_hdr_headroom is not None
                    and gm_xmp.hdr_capacity_max is not None
                    and abs(gm_iso.alternate_hdr_headroom - gm_xmp.hdr_capacity_max) > tol
                ):
                    errors.append(
                        f"ISO alternate_hdr_headroom ({gm_iso.alternate_hdr_headroom}) != "
                        f"XMP HDRCapacityMax ({gm_xmp.hdr_capacity_max})"
                    )
                if (
                    gm_iso.gain_map_max is not None
                    and gm_xmp.gain_map_max is not None
                    and abs(gm_iso.gain_map_max[0] - gm_xmp.gain_map_max) > tol
                ):
                    errors.append(
                        f"ISO gain_map_max ({gm_iso.gain_map_max[0]}) != "
                        f"XMP GainMapMax ({gm_xmp.gain_map_max})"
                    )
                if (
                    gm_iso.gamma is not None
                    and gm_xmp.gamma is not None
                    and abs(gm_iso.gamma[0] - gm_xmp.gamma) > tol
                ):
                    errors.append(
                        f"ISO gamma ({gm_iso.gamma[0]}) != XMP Gamma ({gm_xmp.gamma})"
                    )
                if (
                    gm_iso.base_offset is not None
                    and gm_xmp.offset_sdr is not None
                    and abs(gm_iso.base_offset[0] - gm_xmp.offset_sdr) > tol
                ):
                    errors.append(
                        f"ISO base_offset ({gm_iso.base_offset[0]}) != "
                        f"XMP OffsetSDR ({gm_xmp.offset_sdr})"
                    )
                if (
                    gm_iso.alternate_offset is not None
                    and gm_xmp.offset_hdr is not None
                    and abs(gm_iso.alternate_offset[0] - gm_xmp.offset_hdr) > tol
                ):
                    errors.append(
                        f"ISO alternate_offset ({gm_iso.alternate_offset[0]}) != "
                        f"XMP OffsetHDR ({gm_xmp.offset_hdr})"
                    )

    # 5. Vivo container & expected mode verification
    vivo_present = has_vivo_footer(primary.trailing_data) or (
        b"cameralbum!" in primary.trailing_data[-128:]
    )
    if vivo_present:
        if expected_mode == ConvertMode.CLEAN:
            errors.append(
                "Expected clean mode without Vivo container, but cameralbum! trailer is present"
            )
        try:
            vivo_container = parse_vivo_trailer(primary.trailing_data)
        except InvalidVivoContainerError as exc:
            errors.append(f"Invalid Vivo cameralbum! trailer: {exc}")
            vivo_container = None

        if vivo_container is not None:
            gm_idx = vivo_container.gainmap_index
            if gm_idx is None:
                errors.append("Vivo container missing gain map stream (3, 1, 1)")
            else:
                vivo_gm_rel = gainmap_offset_in_trailer(vivo_container)
                vivo_gm_abs = primary_size + vivo_gm_rel
                vivo_gm_len = len(vivo_container.streams[gm_idx].data)
                if gm_abs_offset is not None and vivo_gm_abs != gm_abs_offset:
                    errors.append(
                        f"Vivo gainmap offset ({vivo_gm_abs}) != MPF Entry 1 offset ({gm_abs_offset})"
                    )
                if gm_size is not None and vivo_gm_len != gm_size:
                    errors.append(
                        f"Vivo gainmap length ({vivo_gm_len}) != MPF Entry 1 size ({gm_size})"
                    )
                if expected_mode == ConvertMode.DUAL_REORDERED:
                    if gm_idx != 0:
                        errors.append(
                            f"Expected dual-reordered with gainmap at stream 0, found at stream {gm_idx}"
                        )
                    if primary_item is not None and primary_item.padding != len(STREAMDATA_TAG):
                        errors.append(
                            f"Expected Primary Padding == {len(STREAMDATA_TAG)} in dual-reordered mode, "
                            f"got {primary_item.padding}"
                        )
                if (
                    vivo_container.max_gain is not None
                    and vivo_container.max_gain > 1.0
                    and gm_iso is not None
                    and gm_iso.alternate_hdr_headroom is not None
                ):
                    iso_lin = 2.0 ** gm_iso.alternate_hdr_headroom
                    rel_err = abs(iso_lin - vivo_container.max_gain) / vivo_container.max_gain
                    if rel_err > 1e-3:
                        errors.append(
                            f"ISO headroom ({iso_lin:.6f}) disagrees with Vivo maxGain ({vivo_container.max_gain:.6f})"
                        )
    else:
        if expected_mode in (ConvertMode.DUAL, ConvertMode.DUAL_REORDERED):
            errors.append(
                f"Expected {expected_mode.value} mode with Vivo container, but cameralbum! trailer is absent"
            )
        if expected_mode == ConvertMode.CLEAN:
            if primary_item is not None and primary_item.padding != 0:
                errors.append(
                    f"Expected Primary Padding == 0 in clean mode, got {primary_item.padding}"
                )
            if gainmap_item is not None and gainmap_item.padding != 0:
                errors.append(
                    f"Expected GainMap Padding == 0 in clean mode, got {gainmap_item.padding}"
                )
            if gm_abs_offset is not None and gm_abs_offset != primary_size:
                errors.append(
                    f"Expected gain map immediately after EOI ({primary_size}) in clean mode, "
                    f"got {gm_abs_offset}"
                )
            if (
                gm_abs_offset is not None
                and gm_size is not None
                and gm_abs_offset + gm_size != len(data)
            ):
                errors.append(
                    f"Expected zero trailing bytes after gain map in clean mode "
                    f"({gm_abs_offset + gm_size} != {len(data)})"
                )

    return VerifyReport(
        ok=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
        inspect=report_inspect,
    )


def verify_file(
    path: Path, *, expected_mode: Optional[ConvertMode] = None
) -> VerifyReport:
    p = Path(path)
    report = verify_bytes(p.read_bytes(), expected_mode=expected_mode)
    if report.inspect is not None:
        updated_inspect = InspectReport(
            path=str(p),
            file_size=report.inspect.file_size,
            is_valid_jpeg=report.inspect.is_valid_jpeg,
            has_vivo_container=report.inspect.has_vivo_container,
            vivo_version=report.inspect.vivo_version,
            vivo_max_gain=report.inspect.vivo_max_gain,
            vivo_stream_count=report.inspect.vivo_stream_count,
            vivo_streams=report.inspect.vivo_streams,
            has_watermark=report.inspect.has_watermark,
            has_gainmap_stream=report.inspect.has_gainmap_stream,
            has_mpf=report.inspect.has_mpf,
            has_iso21496_primary=report.inspect.has_iso21496_primary,
            has_xmp_gcontainer=report.inspect.has_xmp_gcontainer,
            has_iso21496_gainmap=report.inspect.has_iso21496_gainmap,
            has_xmp_hdrgm=report.inspect.has_xmp_hdrgm,
            gainmap_headroom_linear=report.inspect.gainmap_headroom_linear,
            is_standard_hdr=report.inspect.is_standard_hdr,
        )
        return VerifyReport(
            ok=report.ok,
            errors=report.errors,
            warnings=report.warnings,
            inspect=updated_inspect,
        )
    return report


def _primary_has_hdr_metadata(segments: List[JPEGSegment]) -> bool:
    for seg in segments:
        if is_mpf_segment(seg) or is_iso21496_segment(seg):
            return True
        if is_standard_xmp_segment(seg):
            if parse_primary_xmp_payload(seg.payload) is not None:
                return True
    return False


def _gainmap_has_hdr_metadata(segments: List[JPEGSegment]) -> bool:
    for seg in segments:
        if is_iso21496_segment(seg) or is_mpf_segment(seg):
            return True
        if is_standard_xmp_segment(seg):
            if parse_gainmap_xmp_payload(seg.payload) is not None:
                return True
    return False


def _strip_existing_hdr_segments(
    segments: List[JPEGSegment], *, strip_container: bool, strip_hdrgm: bool
) -> List[JPEGSegment]:
    cleaned: List[JPEGSegment] = []
    for seg in segments:
        if is_mpf_segment(seg) or is_iso21496_segment(seg):
            continue
        if is_standard_xmp_segment(seg):
            stripped = strip_hdr_from_xmp_payload(
                seg.payload,
                strip_container=strip_container,
                strip_hdrgm=strip_hdrgm,
            )
            if stripped is not None:
                cleaned.append(JPEGSegment(marker=seg.marker, payload=stripped))
            continue
        cleaned.append(seg)
    return cleaned


def convert_bytes(
    data: bytes,
    options: ConvertOptions = ConvertOptions(),
) -> Tuple[ConvertStatus, Optional[bytes], str, Optional[float]]:
    """Convert a Vivo XDR JPEG byte buffer to standard ISO 21496-1 + Google Ultra HDR.

    Runs mandatory self-verification via verify_bytes() before returning CONVERTED or DRY_RUN.
    """
    # Validate user-supplied HDR parameters up front
    GainMapParams(
        max_gain=2.0,
        gamma=options.gamma,
        offset_sdr=options.offset,
        offset_hdr=options.offset,
    ).validate()

    primary = parse_jpeg(data)
    vivo_container = parse_vivo_trailer(primary.trailing_data)

    if vivo_container is None:
        insp = inspect_bytes(data)
        if insp.is_standard_hdr:
            return (
                ConvertStatus.SKIPPED_ALREADY_STANDARD_HDR,
                None,
                "Already a standard HDR JPEG (no Vivo container)",
                insp.gainmap_headroom_linear,
            )
        return (
            ConvertStatus.SKIPPED_NOT_VIVO,
            None,
            "Not a Vivo cameralbum! JPEG",
            None,
        )

    gm_idx = vivo_container.gainmap_index
    if gm_idx is None:
        return (
            ConvertStatus.SKIPPED_NO_GAINMAP,
            None,
            "Vivo container has no XDR gain map stream (3, 1, 1)",
            vivo_container.max_gain,
        )

    max_gain = vivo_container.max_gain
    if max_gain is None or not math.isfinite(max_gain) or max_gain <= 1.0:
        return (
            ConvertStatus.SKIPPED_NO_HDR_GAIN,
            None,
            f"No HDR headroom in Vivo metadata (com.vivo.xdr.maxGain={max_gain!r})",
            max_gain,
        )

    params = GainMapParams(
        max_gain=max_gain,
        gamma=options.gamma,
        offset_sdr=options.offset,
        offset_hdr=options.offset,
    )
    params.validate()

    gm_img = parse_jpeg(vivo_container.streams[gm_idx].data)
    if gm_img.trailing_data:
        raise InvalidJPEGError(
            f"Vivo gain map stream contains {len(gm_img.trailing_data)} unexpected trailing bytes after EOI"
        )

    if not options.force and (
        _primary_has_hdr_metadata(primary.segments)
        or _gainmap_has_hdr_metadata(gm_img.segments)
    ):
        return (
            ConvertStatus.SKIPPED_ALREADY_CONVERTED,
            None,
            "Already contains standard HDR metadata (use --force to re-convert)",
            max_gain,
        )

    # Record pixel fingerprints before any header manipulation
    orig_primary_fp = extract_pixel_fingerprint(primary)
    orig_gm_fp = extract_pixel_fingerprint(gm_img)

    # ------------------------------------------------------------------
    # Step A: Build updated Gain Map JPEG (lossless pixel preservation)
    # ------------------------------------------------------------------
    gm_segments = list(gm_img.segments)
    if options.force:
        gm_segments = _strip_existing_hdr_segments(
            gm_segments, strip_container=False, strip_hdrgm=True
        )

    existing_gm_xmp_idx = next(
        (i for i, s in enumerate(gm_segments) if is_standard_xmp_segment(s)), None
    )
    existing_gm_xmp_payload = (
        gm_segments[existing_gm_xmp_idx].payload if existing_gm_xmp_idx is not None else None
    )

    gm_xmp_seg = build_gainmap_xmp_segment(
        params, existing_xmp_payload=existing_gm_xmp_payload
    )
    gm_iso_seg = build_iso21496_gainmap_segment(params)

    gm_ins_idx = find_insertion_index(gm_segments)
    if existing_gm_xmp_idx is not None:
        gm_segments[existing_gm_xmp_idx] = gm_xmp_seg
        gm_segments.insert(gm_ins_idx, gm_iso_seg)
    else:
        gm_segments[gm_ins_idx:gm_ins_idx] = [gm_xmp_seg, gm_iso_seg]

    new_gm_img = JPEGImage(segments=gm_segments, trailing_data=b"")
    if extract_pixel_fingerprint(new_gm_img) != orig_gm_fp:
        raise VerificationError("Gain map pixel fingerprint changed during conversion")
    new_gm_bytes = build_jpeg(new_gm_img, include_trailing=False)
    gm_length = len(new_gm_bytes)

    # ------------------------------------------------------------------
    # Step B: Build updated trailing payload according to ConvertMode
    # ------------------------------------------------------------------
    if options.mode == ConvertMode.CLEAN:
        new_trailer = new_gm_bytes
        primary_padding = 0
        gainmap_padding = 0
    else:
        updated_streams: List[VivoStream] = []
        for idx, s in enumerate(vivo_container.streams):
            if idx == gm_idx:
                updated_streams.append(
                    VivoStream(
                        group=s.group,
                        stream_id=s.stream_id,
                        fmt=s.fmt,
                        data=new_gm_bytes,
                    )
                )
            else:
                updated_streams.append(s)

        updated_container = VivoContainer(
            streams=updated_streams,
            json_raw=vivo_container.json_raw,
            metadata=dict(vivo_container.metadata),
            footer=vivo_container.footer,
        )
        if options.mode == ConvertMode.DUAL_REORDERED:
            updated_container = reorder_gainmap_first(updated_container)

        new_trailer = serialize_vivo_trailer(updated_container)
        primary_padding = gainmap_offset_in_trailer(updated_container)
        gainmap_padding = len(new_trailer) - (primary_padding + gm_length)
        if gainmap_padding < 0:
            raise VerificationError("Negative gainmap_padding computed for Vivo trailer")

    # ------------------------------------------------------------------
    # Step C: Two-step deterministic Primary JPEG assembly
    # ------------------------------------------------------------------
    prim_segments = list(primary.segments)
    if options.force:
        prim_segments = _strip_existing_hdr_segments(
            prim_segments, strip_container=True, strip_hdrgm=True
        )

    existing_prim_xmp_idx = next(
        (i for i, s in enumerate(prim_segments) if is_standard_xmp_segment(s)), None
    )
    existing_prim_xmp_payload = (
        prim_segments[existing_prim_xmp_idx].payload
        if existing_prim_xmp_idx is not None
        else None
    )

    prim_xmp_seg = build_primary_xmp_segment(
        primary_padding=primary_padding,
        gainmap_length=gm_length,
        gainmap_padding=gainmap_padding,
        existing_xmp_payload=existing_prim_xmp_payload,
    )
    prim_iso_seg = build_iso21496_primary_segment()
    mpf_placeholder = build_mpf_segment(0, 0, 0)

    prim_ins_idx = find_insertion_index(prim_segments)
    if existing_prim_xmp_idx is not None:
        prim_segments[existing_prim_xmp_idx] = prim_xmp_seg
        prim_segments[prim_ins_idx:prim_ins_idx] = [prim_iso_seg, mpf_placeholder]
        mpf_idx = prim_ins_idx + 1
    else:
        prim_segments[prim_ins_idx:prim_ins_idx] = [
            prim_xmp_seg,
            prim_iso_seg,
            mpf_placeholder,
        ]
        mpf_idx = prim_ins_idx + 2

    draft_primary = JPEGImage(segments=prim_segments, trailing_data=new_trailer)
    draft_offsets = segment_offsets(draft_primary)
    mpf_seg_offset = draft_offsets[mpf_idx]
    mpf_tiff_abs = mpf_seg_offset + MPF_TIFF_OFFSET_IN_SEGMENT
    final_primary_size = draft_primary.primary_size()
    gm_abs_offset = final_primary_size + primary_padding
    secondary_offset = gm_abs_offset - mpf_tiff_abs

    final_mpf = build_mpf_segment(final_primary_size, gm_length, secondary_offset)
    if final_mpf.wire_size != MPF_WIRE_LEN:
        raise VerificationError(
            f"Final MPF wire size {final_mpf.wire_size} != expected {MPF_WIRE_LEN}"
        )
    prim_segments[mpf_idx] = final_mpf

    final_primary = JPEGImage(segments=prim_segments, trailing_data=new_trailer)
    if final_primary.primary_size() != final_primary_size:
        raise VerificationError("Primary JPEG size shifted after MPF patch")
    if extract_pixel_fingerprint(final_primary) != orig_primary_fp:
        raise VerificationError("Primary JPEG pixel fingerprint changed during conversion")

    output_bytes = build_jpeg(final_primary, include_trailing=True)

    # ------------------------------------------------------------------
    # Step D: Mandatory self-verification before returning
    # ------------------------------------------------------------------
    vreport = verify_bytes(output_bytes, expected_mode=options.mode)
    if not vreport.ok:
        raise VerificationError(
            "Post-conversion verification failed: " + "; ".join(vreport.errors)
        )

    if options.dry_run:
        return (
            ConvertStatus.DRY_RUN,
            output_bytes,
            f"Dry run OK ({options.mode.value}, maxGain={max_gain:.4f})",
            max_gain,
        )
    return (
        ConvertStatus.CONVERTED,
        output_bytes,
        f"Converted ({options.mode.value}, maxGain={max_gain:.4f})",
        max_gain,
    )


def _atomic_write_bytes(
    target: Path,
    payload: bytes,
    *,
    mode_bits: Optional[int] = None,
    times_ns: Optional[Tuple[int, int]] = None,
    verify_mode: Optional[ConvertMode] = None,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())

        if verify_mode is not None:
            vreport = verify_file(tmp_path, expected_mode=verify_mode)
            if not vreport.ok:
                raise VerificationError(
                    "Temporary output file failed verification before commit: "
                    + "; ".join(vreport.errors)
                )

        if times_ns is not None:
            os.utime(tmp_path, ns=times_ns)

        if mode_bits is not None:
            os.chmod(tmp_path, mode_bits)

        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def convert_file(
    source: Path,
    destination: Optional[Path],
    options: ConvertOptions = ConvertOptions(),
) -> ConvertResult:
    """Convert a JPEG file safely using atomic temp-file write, pre-commit verify, and mtime preservation."""
    src = Path(source)
    dest: Optional[Path] = src if options.in_place else (Path(destination) if destination is not None else None)

    if options.in_place and src.is_symlink():
        return ConvertResult(
            source=src,
            destination=dest,
            status=ConvertStatus.ERROR,
            mode=options.mode,
            input_size=src.stat().st_size if src.exists() and src.is_file() else 0,
            output_size=None,
            size_delta=None,
            max_gain=None,
            message=f"Refusing --in-place on symlink: {src} (pass the target file directly)",
            error=f"ValueError: refusing --in-place on symlink: {src}",
        )

    if not src.exists() or not src.is_file():
        return ConvertResult(
            source=src,
            destination=dest,
            status=ConvertStatus.ERROR,
            mode=options.mode,
            input_size=0,
            output_size=None,
            size_delta=None,
            max_gain=None,
            message=f"Source file not found: {src}",
            error=f"FileNotFoundError: {src}",
        )

    st = src.stat()
    input_size = st.st_size

    if not options.in_place and dest is None and not options.dry_run:
        return ConvertResult(
            source=src,
            destination=None,
            status=ConvertStatus.ERROR,
            mode=options.mode,
            input_size=input_size,
            output_size=None,
            size_delta=None,
            max_gain=None,
            message="Destination path is required unless --in-place or --dry-run is set",
            error="ValueError: destination is None",
        )

    if not options.in_place and dest is not None and dest.exists() and os.path.samefile(src, dest):
        return ConvertResult(
            source=src,
            destination=dest,
            status=ConvertStatus.ERROR,
            mode=options.mode,
            input_size=input_size,
            output_size=None,
            size_delta=None,
            max_gain=None,
            message=(
                f"Destination refers to the same file as source: {dest} "
                "(use --in-place to modify in place)"
            ),
            error=f"ValueError: destination is same file as source: {dest}",
        )

    if not options.dry_run:
        if (
            not options.in_place
            and dest is not None
            and (dest.exists() or dest.is_symlink())
            and not options.force
        ):
            return ConvertResult(
                source=src,
                destination=dest,
                status=ConvertStatus.ERROR,
                mode=options.mode,
                input_size=input_size,
                output_size=None,
                size_delta=None,
                max_gain=None,
                message=f"Destination already exists: {dest} (use --force to overwrite)",
                error=f"FileExistsError: {dest}",
            )
        if options.in_place and options.backup:
            bak_path = src.with_name(src.name + ".bak")
            if (bak_path.exists() or bak_path.is_symlink()) and not options.force:
                return ConvertResult(
                    source=src,
                    destination=dest,
                    status=ConvertStatus.ERROR,
                    mode=options.mode,
                    input_size=input_size,
                    output_size=None,
                    size_delta=None,
                    max_gain=None,
                    message=f"Backup file already exists: {bak_path} (use --force to overwrite)",
                    error=f"FileExistsError: {bak_path}",
                )

    try:
        raw_input = src.read_bytes()
        status, out_bytes, message, max_gain = convert_bytes(raw_input, options)
    except (VivoHDRFixError, OSError) as exc:
        return ConvertResult(
            source=src,
            destination=dest,
            status=ConvertStatus.ERROR,
            mode=options.mode,
            input_size=input_size,
            output_size=None,
            size_delta=None,
            max_gain=None,
            message=str(exc),
            error=f"{type(exc).__name__}: {exc}",
        )

    if status == ConvertStatus.DRY_RUN:
        out_len = len(out_bytes) if out_bytes is not None else None
        delta = (out_len - input_size) if out_len is not None else None
        return ConvertResult(
            source=src,
            destination=dest,
            status=ConvertStatus.DRY_RUN,
            mode=options.mode,
            input_size=input_size,
            output_size=out_len,
            size_delta=delta,
            max_gain=max_gain,
            message=message,
        )

    if status != ConvertStatus.CONVERTED or out_bytes is None:
        return ConvertResult(
            source=src,
            destination=dest,
            status=status,
            mode=options.mode,
            input_size=input_size,
            output_size=None,
            size_delta=None,
            max_gain=max_gain,
            message=message,
        )

    assert dest is not None
    src_mode = stat.S_IMODE(st.st_mode)
    times_ns = (st.st_atime_ns, st.st_mtime_ns) if options.preserve_timestamps else None

    try:
        if options.in_place and options.backup:
            bak_path = src.with_name(src.name + ".bak")
            _atomic_write_bytes(
                bak_path,
                raw_input,
                mode_bits=src_mode,
                times_ns=times_ns,
                verify_mode=None,
            )

        out_mode = src_mode if options.in_place else (src_mode | 0o600)
        _atomic_write_bytes(
            dest,
            out_bytes,
            mode_bits=out_mode,
            times_ns=times_ns,
            verify_mode=options.mode,
        )
    except (VivoHDRFixError, OSError) as exc:
        return ConvertResult(
            source=src,
            destination=dest,
            status=ConvertStatus.ERROR,
            mode=options.mode,
            input_size=input_size,
            output_size=None,
            size_delta=None,
            max_gain=max_gain,
            message=str(exc),
            error=f"{type(exc).__name__}: {exc}",
        )

    out_len = len(out_bytes)
    return ConvertResult(
        source=src,
        destination=dest,
        status=ConvertStatus.CONVERTED,
        mode=options.mode,
        input_size=input_size,
        output_size=out_len,
        size_delta=out_len - input_size,
        max_gain=max_gain,
        message=message,
    )
