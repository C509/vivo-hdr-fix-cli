"""Unit test suite for vivo_hdr_fix (Pure Python 3.9+ stdlib only, zero external deps).

Constructs deterministic synthetic JPEGs and Vivo cameralbum! containers purely in Python
to exhaustively test JPEG parsing/building, Vivo container round-tripping, ISO/TS 21496-1,
CIPA DC-007 MPF, Adobe XMP GContainer/hdrgm, converter edge cases, and CLI behavior.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import vivo_hdr_fix
from vivo_hdr_fix import (
    InvalidHDRMetadataError,
    InvalidHDRParameterError,
    InvalidJPEGError,
    InvalidVivoContainerError,
    MalformedXMPError,
    MetadataOverflowError,
    VerificationError,
    VivoHDRFixError,
    __version__,
)
from vivo_hdr_fix import cli
from vivo_hdr_fix.converter import (
    ConvertMode,
    ConvertOptions,
    ConvertStatus,
    convert_bytes,
    convert_file,
    inspect_bytes,
    inspect_file,
    verify_bytes,
    verify_file,
)
from vivo_hdr_fix.hdr_meta import (
    DEFAULT_GAMMA,
    DEFAULT_OFFSET,
    ISO_21496_1_URN,
    MPF_PAYLOAD_LEN,
    MPF_SIGNATURE,
    MPF_TIFF_HEADER_BE,
    MPF_TIFF_OFFSET_IN_SEGMENT,
    MPF_WIRE_LEN,
    XMP_NAMESPACE,
    GainMapParams,
    build_gainmap_xmp_segment,
    build_iso21496_gainmap_segment,
    build_iso21496_primary_segment,
    build_mpf_segment,
    build_primary_xmp_segment,
    float_to_srational,
    float_to_urational,
    is_iso21496_segment,
    is_mpf_segment,
    is_standard_xmp_segment,
    parse_gainmap_xmp_payload,
    parse_iso21496_payload,
    parse_mpf_payload,
    parse_primary_xmp_payload,
    strip_hdr_from_xmp_payload,
)
from vivo_hdr_fix.jpeg import (
    EXIF_PREFIX,
    JFIF_PREFIX,
    MARKER_APP0,
    MARKER_APP1,
    MARKER_APP2,
    MARKER_EOI,
    MARKER_SOI,
    MARKER_SOS,
    MARKER_TEM,
    MAX_SEGMENT_PAYLOAD,
    JPEGImage,
    JPEGSegment,
    build_jpeg,
    extract_pixel_fingerprint,
    find_insertion_index,
    is_exif_segment,
    is_jfif_segment,
    parse_jpeg,
    segment_offsets,
)
from vivo_hdr_fix.vivo import (
    CAMERALBUM_FOOTER_LEN,
    CAMERALBUM_MAGIC,
    GAINMAP_FMT_JPEG,
    GAINMAP_GROUP,
    GAINMAP_ID,
    STREAMCOUNT_TAG,
    STREAMDATA_TAG,
    STREAMINFO_TAG,
    VIVO_JSON_TAG,
    WATERMARK_GROUP,
    VivoContainer,
    VivoStream,
    gainmap_offset_in_trailer,
    has_vivo_footer,
    parse_vivo_trailer,
    reorder_gainmap_first,
    serialize_vivo_trailer,
)


# ---------------------------------------------------------------------------
# Deterministic Synthetic Builders (Pure Python, no PIL/Pillow needed)
# ---------------------------------------------------------------------------


def _raw_seg(marker: int, payload: bytes, ecs: bytes = b"") -> bytes:
    """Serialize a raw JPEG marker segment (marker + 2-byte big-endian length + payload + ecs)."""
    return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload + ecs


def _make_jfif_payload() -> bytes:
    return JFIF_PREFIX + b"\x01\x01\x00\x00\x01\x00\x01\x00\x00"


def _make_exif_payload(tag_bytes: bytes = b"VIVO_EXIF_STUB") -> bytes:
    return EXIF_PREFIX + b"MM\x00\x2a\x00\x00\x00\x08\x00\x00\x00\x00\x00\x00" + tag_bytes


def _make_user_xmp_payload(rating: str = "5", subjects: Sequence[str] = ("sunset", "HDR")) -> bytes:
    """Create a valid standard XMP APP1 payload with unrelated user metadata."""
    li_items = "".join(f"<rdf:li>{s}</rdf:li>" for s in subjects)
    xml_body = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        f'xmp:Rating="{rating}">'
        f"<dc:subject><rdf:Bag>{li_items}</rdf:Bag></dc:subject>"
        "</rdf:Description>"
        "</rdf:RDF>"
        "</x:xmpmeta>"
        '<?xpacket end="w"?>'
    ).encode("utf-8")
    return XMP_NAMESPACE + xml_body


def _make_synthetic_jpeg(
    *,
    include_jfif: bool = False,
    include_exif: bool = True,
    extra_segments: Sequence[Tuple[int, bytes]] = (),
    ecs: bytes = b"\x12\x34\xFF\x00\x56\x78\x9A",
    progressive: bool = False,
    trailing: bytes = b"",
    dqt_seed: int = 0x10,
) -> bytes:
    """Build a syntactically valid minimal baseline or progressive JPEG."""
    chunks: List[bytes] = [b"\xFF\xD8"]
    if include_jfif:
        chunks.append(_raw_seg(MARKER_APP0, _make_jfif_payload()))
    if include_exif:
        chunks.append(_raw_seg(MARKER_APP1, _make_exif_payload()))
    for marker, payload in extra_segments:
        chunks.append(_raw_seg(marker, payload))

    # DQT (0xDB) - 1 quantization table (65 bytes)
    dqt_payload = bytes([0x00]) + bytes([(dqt_seed + i) & 0xFF for i in range(64)])
    chunks.append(_raw_seg(0xDB, dqt_payload))

    # SOF0 (0xC0) or SOF2 (0xC2 for progressive): 8-bit, 16x16, 1 component
    sof_marker = 0xC2 if progressive else 0xC0
    sof_payload = struct.pack(">BHHBBBB", 8, 16, 16, 1, 1, 0x11, 0)
    chunks.append(_raw_seg(sof_marker, sof_payload))

    # DHT (0xC4) - minimal stub Huffman table
    dht_payload = bytes([0x00]) + bytes([1] + [0] * 15) + bytes([0x00])
    chunks.append(_raw_seg(0xC4, dht_payload))

    if progressive:
        # First progressive scan (DC)
        sos1 = struct.pack(">BBBBBB", 1, 1, 0x00, 0, 0, 0)
        chunks.append(_raw_seg(MARKER_SOS, sos1, b"\xAA\xFF\x00\xBB\xFF\xD0\xCC"))
        # Intervening DHT before AC scan
        dht2 = bytes([0x10]) + bytes([1] + [0] * 15) + bytes([0x01])
        chunks.append(_raw_seg(0xC4, dht2))
        # Second progressive scan (AC)
        sos2 = struct.pack(">BBBBBB", 1, 1, 0x00, 1, 63, 0)
        chunks.append(_raw_seg(MARKER_SOS, sos2, ecs))
    else:
        sos_payload = struct.pack(">BBBBBB", 1, 1, 0x00, 0, 63, 0)
        chunks.append(_raw_seg(MARKER_SOS, sos_payload, ecs))

    chunks.append(b"\xFF\xD9")
    if trailing:
        chunks.append(trailing)
    return b"".join(chunks)


def _make_default_footer() -> bytes:
    """Create a deterministic 42-byte Vivo cameralbum! footer."""
    return CAMERALBUM_MAGIC + b"\x00\x01\x02\x03" + (b"\x00" * (CAMERALBUM_FOOTER_LEN - len(CAMERALBUM_MAGIC) - 4))


def _make_vivo_trailer(
    streams: Sequence[Tuple[int, int, int, bytes]],
    metadata: Optional[Dict[str, Any]] = None,
    *,
    json_raw: Optional[bytes] = None,
    footer: Optional[bytes] = None,
) -> bytes:
    """Build an exact binary Vivo cameralbum! trailer."""
    parts: List[bytes] = []
    for _g, _sid, _fmt, data in streams:
        parts.append(STREAMDATA_TAG + data)
    for g, sid, fmt, data in streams:
        parts.append(STREAMINFO_TAG + struct.pack(">HHBI", g, sid, fmt, len(data)))
    parts.append(STREAMCOUNT_TAG + struct.pack(">H", len(streams)))
    if json_raw is None:
        assert metadata is not None
        json_raw = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    parts.append(VIVO_JSON_TAG + json_raw + struct.pack(">I", len(json_raw)))
    parts.append(footer if footer is not None else _make_default_footer())
    return b"".join(parts)


def _make_vivo_xdr_jpeg(
    *,
    max_gain: Optional[float] = 3.9033713,
    version: str = "2104",
    include_watermark: bool = True,
    include_gainmap: bool = True,
    include_custom_stream: bool = False,
    primary_extra_segments: Sequence[Tuple[int, bytes]] = (),
    json_raw_override: Optional[bytes] = None,
    primary_progressive: bool = False,
) -> Tuple[bytes, Optional[bytes], List[Tuple[int, int, int, bytes]]]:
    """Create a complete synthetic Vivo XDR JPEG.

    Returns (full_bytes, gainmap_jpeg_or_None, stream_tuples).
    """
    streams: List[Tuple[int, int, int, bytes]] = []
    if include_watermark:
        # Realistic Vivo v2104 watermark streams (group=2) before the gainmap
        wm_jpg = _make_synthetic_jpeg(include_exif=False, ecs=b"\xDE\xAD\xBE\xEF", dqt_seed=0x22)
        wm_png = b"\x89PNG\r\n\x1a\n" + b"FAKE_WATERMARK_PNG_PAYLOAD_123456"
        wm_bin = b"\x01\x02\x03\x04VIVO_WATERMARK_CONFIG_BIN"
        streams.append((WATERMARK_GROUP, 1, 1, wm_jpg))
        streams.append((WATERMARK_GROUP, 2, 2, wm_png))
        streams.append((WATERMARK_GROUP, 3, 10, wm_bin))

    gainmap_jpeg: Optional[bytes] = None
    if include_gainmap:
        gainmap_jpeg = _make_synthetic_jpeg(
            include_exif=False,
            ecs=b"\x44\x55\xFF\x00\x66\x77\xFF\xD1\x88",
            dqt_seed=0x55,
        )
        streams.append((GAINMAP_GROUP, GAINMAP_ID, GAINMAP_FMT_JPEG, gainmap_jpeg))

    if include_custom_stream:
        streams.append((9, 42, 7, b"UNKNOWN_VIVO_CUSTOM_STREAM_DATA"))

    meta: Dict[str, Any] = {"version": version, "com.vivo.custom.flag": True}
    if max_gain is not None:
        meta["com.vivo.xdr.maxGain"] = max_gain

    trailer = _make_vivo_trailer(
        streams,
        metadata=None if json_raw_override is not None else meta,
        json_raw=json_raw_override,
    )
    primary = _make_synthetic_jpeg(
        include_jfif=False,
        include_exif=True,
        extra_segments=primary_extra_segments,
        progressive=primary_progressive,
        trailing=trailer,
    )
    return primary, gainmap_jpeg, streams


def _run_cli(argv: Sequence[str]) -> Tuple[int, str, str]:
    """Invoke cli.main(argv), capturing stdout/stderr and catching SystemExit."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        try:
            rc = cli.main(list(argv))
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    return rc, out_buf.getvalue(), err_buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Package & Exception Hierarchy
# ---------------------------------------------------------------------------


class TestPackageAndExceptions(unittest.TestCase):
    def test_version_and_exception_hierarchy(self) -> None:
        self.assertEqual(__version__, "0.1.0")
        self.assertTrue(issubclass(VivoHDRFixError, Exception))
        for exc_cls in (
            InvalidJPEGError,
            InvalidVivoContainerError,
            InvalidHDRParameterError,
            InvalidHDRMetadataError,
            MalformedXMPError,
            MetadataOverflowError,
            VerificationError,
        ):
            self.assertTrue(issubclass(exc_cls, VivoHDRFixError), f"{exc_cls} must inherit from VivoHDRFixError")
            self.assertTrue(hasattr(vivo_hdr_fix, exc_cls.__name__))


# ---------------------------------------------------------------------------
# 2. JPEG Parser & Builder Tests
# ---------------------------------------------------------------------------


class TestJPEGParserAndBuilder(unittest.TestCase):
    def test_basic_round_trip_and_trailing_data(self) -> None:
        trailing = b"EXTRA_TRAILING_BYTES_12345"
        raw = _make_synthetic_jpeg(include_jfif=True, include_exif=True, trailing=trailing)
        img = parse_jpeg(raw)

        self.assertEqual(img.trailing_data, trailing)
        self.assertEqual(img.primary_size(), len(raw) - len(trailing))
        self.assertEqual(img.to_bytes(include_trailing=False), raw[:-len(trailing)])
        self.assertEqual(img.to_bytes(include_trailing=True), raw)
        self.assertEqual(build_jpeg(img, include_trailing=True), raw)

    def test_fill_bytes_before_markers_and_eoi(self) -> None:
        # Insert 0xFF fill bytes before APP1 (FF FF FF E1) and before EOI (FF FF D9)
        exif_seg = _raw_seg(MARKER_APP1, _make_exif_payload())
        dqt_seg = _raw_seg(0xDB, bytes([0]) + bytes(64))
        sof_seg = _raw_seg(0xC0, struct.pack(">BHHBBBB", 8, 8, 8, 1, 1, 0x11, 0))
        dht_seg = _raw_seg(0xC4, bytes([0]) + bytes([1] + [0] * 15) + bytes([0]))
        sos_seg = _raw_seg(MARKER_SOS, struct.pack(">BBBBBB", 1, 1, 0, 0, 63, 0), b"\x11\x22\x33")

        raw = (
            b"\xFF\xD8"
            + b"\xFF\xFF" + exif_seg  # FF FF FF E1
            + b"\xFF" + dqt_seg
            + sof_seg
            + dht_seg
            + sos_seg
            + b"\xFF\xFF\xD9"         # fill byte before EOI
            + b"TAIL"
        )
        img = parse_jpeg(raw)
        self.assertEqual(img.trailing_data, b"TAIL")
        self.assertTrue(is_exif_segment(img.segments[0]))
        rebuilt = build_jpeg(img, include_trailing=True)
        # Re-parsing rebuilt image yields identical segments & pixel fingerprint
        img2 = parse_jpeg(rebuilt)
        self.assertEqual(extract_pixel_fingerprint(img), extract_pixel_fingerprint(img2))
        self.assertEqual(img2.trailing_data, b"TAIL")

    def test_ecs_byte_stuffing_and_restart_markers(self) -> None:
        # ECS contains FF 00 byte-stuffing, all RST0..RST7 markers, and fill-padded FF FF D0
        ecs = (
            b"\x01\xFF\x00\x02"
            b"\xFF\xD0\x03\xFF\xD1\x04\xFF\xD2\x05\xFF\xD3\x06"
            b"\xFF\xD4\x07\xFF\xD5\x08\xFF\xD6\x09\xFF\xD7\x0A"
            b"\xFF\xFF\xD0\x0B\xFF\x00\x0C"
        )
        raw = _make_synthetic_jpeg(ecs=ecs)
        img = parse_jpeg(raw)
        sos_segs = [s for s in img.segments if s.marker == MARKER_SOS]
        self.assertEqual(len(sos_segs), 1)
        self.assertEqual(sos_segs[0].ecs, ecs)
        self.assertEqual(build_jpeg(img), raw)

    def test_standalone_marker_outside_ecs(self) -> None:
        # Standalone TEM (0x01) marker outside ECS
        raw = (
            b"\xFF\xD8"
            + b"\xFF\x01"
            + _raw_seg(0xDB, bytes([0]) + bytes(64))
            + _raw_seg(0xC0, struct.pack(">BHHBBBB", 8, 8, 8, 1, 1, 0x11, 0))
            + _raw_seg(MARKER_SOS, struct.pack(">BBBBBB", 1, 1, 0, 0, 63, 0), b"\x55")
            + b"\xFF\xD9"
        )
        img = parse_jpeg(raw)
        self.assertEqual(img.segments[0].marker, MARKER_TEM)
        self.assertTrue(img.segments[0].standalone)
        self.assertEqual(img.segments[0].wire_size, 2)
        self.assertEqual(build_jpeg(img), raw)

    def test_progressive_multi_sos_jpeg(self) -> None:
        raw = _make_synthetic_jpeg(progressive=True, ecs=b"\x77\xFF\x00\x88\xFF\xD5\x99")
        img = parse_jpeg(raw)
        sos_segs = [s for s in img.segments if s.marker == MARKER_SOS]
        self.assertEqual(len(sos_segs), 2)
        self.assertEqual(sos_segs[0].ecs, b"\xAA\xFF\x00\xBB\xFF\xD0\xCC")
        self.assertEqual(sos_segs[1].ecs, b"\x77\xFF\x00\x88\xFF\xD5\x99")
        self.assertEqual(build_jpeg(img), raw)

    def test_find_insertion_index_variants(self) -> None:
        jfif = JPEGSegment(MARKER_APP0, _make_jfif_payload())
        exif = JPEGSegment(MARKER_APP1, _make_exif_payload())
        app2 = JPEGSegment(MARKER_APP2, b"ICC_PROFILE\x00data")
        dqt = JPEGSegment(0xDB, bytes([0]) + bytes(64))

        self.assertTrue(is_jfif_segment(jfif))
        self.assertFalse(is_jfif_segment(exif))
        self.assertTrue(is_exif_segment(exif))
        self.assertFalse(is_exif_segment(jfif))

        # JFIF-only
        self.assertEqual(find_insertion_index([jfif, app2, dqt]), 1)
        # EXIF-only
        self.assertEqual(find_insertion_index([exif, app2, dqt]), 1)
        # JFIF + EXIF
        self.assertEqual(find_insertion_index([jfif, exif, app2, dqt]), 2)
        # EXIF + JFIF
        self.assertEqual(find_insertion_index([exif, jfif, app2, dqt]), 2)
        # Neither
        self.assertEqual(find_insertion_index([app2, dqt]), 0)
        self.assertEqual(find_insertion_index([dqt]), 0)
        self.assertEqual(find_insertion_index([]), 0)

    def test_segment_offsets(self) -> None:
        raw = _make_synthetic_jpeg(
            include_jfif=True,
            include_exif=True,
            extra_segments=[(MARKER_APP2, b"MPF\x00test"), (0xFE, b"comment")],
        )
        img = parse_jpeg(raw)
        offsets = segment_offsets(img)
        self.assertEqual(len(offsets), len(img.segments))
        self.assertEqual(offsets[0], 2)  # right after SOI
        for seg, off in zip(img.segments, offsets):
            self.assertEqual(raw[off], 0xFF)
            self.assertEqual(raw[off + 1], seg.marker)

    def test_extract_pixel_fingerprint_invariance_and_sensitivity(self) -> None:
        base_raw = _make_synthetic_jpeg(include_jfif=True, include_exif=True)
        with_meta_raw = _make_synthetic_jpeg(
            include_jfif=True,
            include_exif=True,
            extra_segments=[
                (MARKER_APP1, _make_user_xmp_payload()),
                (MARKER_APP2, b"ICC_PROFILE\x00stub"),
                (0xFE, b"hello world"),
            ],
        )
        diff_ecs_raw = _make_synthetic_jpeg(
            include_jfif=True,
            include_exif=True,
            ecs=b"\x12\x34\xFF\x00\x56\x78\x9B",  # 1 bit changed
        )
        diff_dqt_raw = _make_synthetic_jpeg(
            include_jfif=True,
            include_exif=True,
            dqt_seed=0x11,
        )

        fp_base = extract_pixel_fingerprint(parse_jpeg(base_raw))
        fp_meta = extract_pixel_fingerprint(parse_jpeg(with_meta_raw))
        fp_ecs = extract_pixel_fingerprint(parse_jpeg(diff_ecs_raw))
        fp_dqt = extract_pixel_fingerprint(parse_jpeg(diff_dqt_raw))

        self.assertEqual(fp_base, fp_meta)
        self.assertNotEqual(fp_base, fp_ecs)
        self.assertNotEqual(fp_base, fp_dqt)

    def test_corrupt_and_truncated_jpegs_raise_invalid_jpeg_error(self) -> None:
        bad_inputs: List[Tuple[str, bytes]] = [
            ("empty", b""),
            ("one_byte", b"\xFF"),
            ("missing_soi", b"\x00\x00\xFF\xD9"),
            ("only_soi", b"\xFF\xD8"),
            ("missing_eoi_after_seg", b"\xFF\xD8" + _raw_seg(MARKER_APP1, b"abc")),
            ("truncated_seg_len", b"\xFF\xD8\xFF\xE1\x00"),
            ("seg_len_lt_2", b"\xFF\xD8\xFF\xE1\x00\x01\xFF\xD9"),
            ("seg_len_zero", b"\xFF\xD8\xFF\xE1\x00\x00\xFF\xD9"),
            ("truncated_seg_payload", b"\xFF\xD8\xFF\xE1\x00\x20short"),
            ("ff_00_outside_ecs", b"\xFF\xD8\xFF\x00\xFF\xD9"),
            ("stray_byte_between_markers", b"\xFF\xD8\x12\xFF\xD9"),
            (
                "truncated_inside_ecs",
                b"\xFF\xD8" + _raw_seg(MARKER_SOS, struct.pack(">BBBBBB", 1, 1, 0, 0, 63, 0), b"\x12\x34"),
            ),
            (
                "ff_ff_00_inside_ecs",
                b"\xFF\xD8"
                + _raw_seg(MARKER_SOS, struct.pack(">BBBBBB", 1, 1, 0, 0, 63, 0), b"\x12\xFF\xFF\x00\x34")
                + b"\xFF\xD9",
            ),
        ]
        for name, bad_data in bad_inputs:
            with self.subTest(case=name):
                with self.assertRaises(InvalidJPEGError):
                    parse_jpeg(bad_data)

    def test_segment_payload_overflow_and_exact_limit(self) -> None:
        # Exact boundary 65533 bytes succeeds
        ok_img = JPEGImage(segments=[JPEGSegment(MARKER_APP1, b"A" * MAX_SEGMENT_PAYLOAD)])
        built = build_jpeg(ok_img)
        parsed = parse_jpeg(built)
        self.assertEqual(len(parsed.segments[0].payload), MAX_SEGMENT_PAYLOAD)

        # 65534 bytes overflows uint16 length field
        bad_img = JPEGImage(segments=[JPEGSegment(MARKER_APP1, b"A" * (MAX_SEGMENT_PAYLOAD + 1))])
        with self.assertRaises(MetadataOverflowError):
            build_jpeg(bad_img)


# ---------------------------------------------------------------------------
# 3. Vivo cameralbum! Container Tests
# ---------------------------------------------------------------------------


class TestVivoContainer(unittest.TestCase):
    def test_v2014_single_gainmap_round_trip(self) -> None:
        gm = _make_synthetic_jpeg(include_exif=False, ecs=b"\x01\x02\x03")
        raw = _make_vivo_trailer(
            [(GAINMAP_GROUP, GAINMAP_ID, GAINMAP_FMT_JPEG, gm)],
            metadata={"version": "2014", "com.vivo.xdr.maxGain": 4.25},
        )
        self.assertTrue(has_vivo_footer(raw))
        c = parse_vivo_trailer(raw)
        assert c is not None
        self.assertEqual(c.version, "2014")
        self.assertAlmostEqual(c.max_gain or 0.0, 4.25, places=6)
        self.assertFalse(c.has_watermark)
        self.assertEqual(c.gainmap_index, 0)
        self.assertEqual(gainmap_offset_in_trailer(c), len(STREAMDATA_TAG))
        self.assertEqual(c.streams[0].data, gm)
        self.assertTrue(c.streams[0].is_gainmap)
        self.assertEqual(serialize_vivo_trailer(c), raw)

    def test_v2104_watermark_gainmap_and_custom_streams_round_trip(self) -> None:
        _, gm, streams = _make_vivo_xdr_jpeg(
            max_gain=3.9033713,
            version="2104",
            include_watermark=True,
            include_gainmap=True,
            include_custom_stream=True,
        )
        assert gm is not None
        raw = _make_vivo_trailer(
            streams,
            metadata={"version": "2104", "com.vivo.xdr.maxGain": 3.9033713, "extra": [1, 2, 3]},
        )
        c = parse_vivo_trailer(raw)
        assert c is not None
        self.assertEqual(c.version, "2104")
        self.assertTrue(c.has_watermark)
        self.assertEqual(len(c.streams), 5)
        self.assertEqual(c.gainmap_index, 3)

        # Verify every single stream preserved byte-for-byte
        for parsed_s, (g, sid, fmt, data) in zip(c.streams, streams):
            self.assertEqual((parsed_s.group, parsed_s.stream_id, parsed_s.fmt), (g, sid, fmt))
            self.assertEqual(parsed_s.data, data)

        # Verify gainmap_offset_in_trailer points directly to gainmap SOI inside raw trailer
        gm_off = gainmap_offset_in_trailer(c)
        self.assertEqual(raw[gm_off : gm_off + len(gm)], gm)

        # Exact byte-for-byte round-trip
        self.assertEqual(serialize_vivo_trailer(c), raw)

    def test_reorder_gainmap_first(self) -> None:
        _, gm, streams = _make_vivo_xdr_jpeg(
            max_gain=3.5,
            version="2104",
            include_watermark=True,
            include_gainmap=True,
            include_custom_stream=True,
        )
        assert gm is not None
        raw = _make_vivo_trailer(streams, metadata={"version": "2104", "com.vivo.xdr.maxGain": 3.5})
        orig = parse_vivo_trailer(raw)
        assert orig is not None

        reordered = reorder_gainmap_first(orig)
        # Original not mutated
        self.assertEqual(orig.gainmap_index, 3)
        # Reordered has gainmap at index 0
        self.assertEqual(reordered.gainmap_index, 0)
        self.assertEqual(gainmap_offset_in_trailer(reordered), 10)
        self.assertEqual(reordered.streams[0].data, gm)
        # All non-gainmap streams keep exact relative order & bytes
        orig_others = [(s.group, s.stream_id, s.fmt, s.data) for s in orig.streams if not s.is_gainmap]
        reord_others = [(s.group, s.stream_id, s.fmt, s.data) for s in reordered.streams if not s.is_gainmap]
        self.assertEqual(reord_others, orig_others)
        self.assertEqual(reordered.json_raw, orig.json_raw)
        self.assertEqual(reordered.footer, orig.footer)

        # Serialized reordered trailer parses cleanly with 0 unaccounted bytes
        reord_raw = serialize_vivo_trailer(reordered)
        reparsed = parse_vivo_trailer(reord_raw)
        assert reparsed is not None
        self.assertEqual(serialize_vivo_trailer(reparsed), reord_raw)
        self.assertEqual(reord_raw[10 : 10 + len(gm)], gm)

    def test_non_vivo_trailer_returns_none(self) -> None:
        for trailer in (b"", b"random trailing data", b"\xFF\xD8\xFF\xD9" * 20):
            self.assertFalse(has_vivo_footer(trailer))
            self.assertIsNone(parse_vivo_trailer(trailer))

    def test_corrupt_trailers_raise_invalid_vivo_container_error(self) -> None:
        gm = _make_synthetic_jpeg(include_exif=False)
        valid_raw = _make_vivo_trailer(
            [(GAINMAP_GROUP, GAINMAP_ID, GAINMAP_FMT_JPEG, gm)],
            metadata={"version": "2014", "com.vivo.xdr.maxGain": 3.0},
        )

        cases: List[Tuple[str, bytes]] = [
            # 1. Bad magic offset (cameralbum! in last 128B but shifted by 3 bytes)
            ("bad_magic_offset", valid_raw + b"XYZ"),
            # 2. Unaccounted leading garbage bytes before first streamdata
            ("unaccounted_leading_bytes", b"GARBAGE" + valid_raw),
            # 3. Unaccounted gap bytes between streamdata and streaminfo
            (
                "unaccounted_gap_bytes",
                valid_raw.replace(STREAMINFO_TAG, b"GAP" + STREAMINFO_TAG, 1),
            ),
            # 4. Wrong streaminfo length (declared length differs from actual)
            (
                "wrong_streaminfo_length",
                valid_raw.replace(
                    STREAMINFO_TAG + struct.pack(">HHBI", 3, 1, 1, len(gm)),
                    STREAMINFO_TAG + struct.pack(">HHBI", 3, 1, 1, len(gm) + 5),
                    1,
                ),
            ),
            # 5. Wrong streamcount
            (
                "wrong_streamcount",
                valid_raw.replace(STREAMCOUNT_TAG + struct.pack(">H", 1), STREAMCOUNT_TAG + struct.pack(">H", 2), 1),
            ),
            # 6. Corrupt JSON syntax
            (
                "bad_json",
                _make_vivo_trailer(
                    [(GAINMAP_GROUP, GAINMAP_ID, GAINMAP_FMT_JPEG, gm)],
                    json_raw=b"{not valid json",
                ),
            ),
            # 7. Non-object JSON (array instead of dict)
            (
                "json_not_object",
                _make_vivo_trailer(
                    [(GAINMAP_GROUP, GAINMAP_ID, GAINMAP_FMT_JPEG, gm)],
                    json_raw=b"[1, 2, 3]",
                ),
            ),
            # 8. Invalid UTF-8 in JSON
            (
                "json_bad_utf8",
                _make_vivo_trailer(
                    [(GAINMAP_GROUP, GAINMAP_ID, GAINMAP_FMT_JPEG, gm)],
                    json_raw=b'{"a":"\xff\xfe"}',
                ),
            ),
            # 9. Duplicate (3, 1, 1) gainmap streams
            (
                "duplicate_gainmap",
                _make_vivo_trailer(
                    [
                        (GAINMAP_GROUP, GAINMAP_ID, GAINMAP_FMT_JPEG, gm),
                        (GAINMAP_GROUP, GAINMAP_ID, GAINMAP_FMT_JPEG, gm),
                    ],
                    metadata={"version": "2104", "com.vivo.xdr.maxGain": 3.0},
                ),
            ),
            # 10. Non-JPEG gainmap payload (does not start with FF D8)
            (
                "non_jpeg_gainmap",
                _make_vivo_trailer(
                    [(GAINMAP_GROUP, GAINMAP_ID, GAINMAP_FMT_JPEG, b"NOT_A_JPEG_PAYLOAD")],
                    metadata={"version": "2014", "com.vivo.xdr.maxGain": 3.0},
                ),
            ),
        ]
        for name, bad_trailer in cases:
            with self.subTest(case=name):
                with self.assertRaises(InvalidVivoContainerError):
                    parse_vivo_trailer(bad_trailer)

    def test_gainmap_offset_missing_raises(self) -> None:
        raw = _make_vivo_trailer(
            [(WATERMARK_GROUP, 1, 2, b"\x89PNG\r\n\x1a\n1234")],
            metadata={"version": "2104"},
        )
        c = parse_vivo_trailer(raw)
        assert c is not None
        self.assertIsNone(c.gainmap_index)
        with self.assertRaises(InvalidVivoContainerError):
            gainmap_offset_in_trailer(c)


# ---------------------------------------------------------------------------
# 4. Standard HDR Metadata Tests (ISO/TS 21496-1, MPF, XMP)
# ---------------------------------------------------------------------------


class TestHDRMetadata(unittest.TestCase):
    def test_rationals_exact_and_irrational_precision(self) -> None:
        # Exact dyadic / integer values
        self.assertEqual(float_to_urational(1.0 / 64.0), (1, 64))
        self.assertEqual(float_to_urational(0.0, allow_zero=True), (0, 1))
        self.assertEqual(float_to_urational(1.0), (1, 1))

        self.assertEqual(float_to_srational(1.0 / 64.0), (1, 64))
        self.assertEqual(float_to_srational(-1.0 / 64.0), (-1, 64))
        self.assertEqual(float_to_srational(0.0), (0, 1))
        self.assertEqual(float_to_srational(1.0), (1, 1))

        # Irrational log2(3.9033713) precision < 1e-6
        val = math.log2(3.9033713)
        un, ud = float_to_urational(val)
        self.assertLessEqual(ud, 1_000_000)
        self.assertGreater(ud, 0)
        self.assertLess(abs(un / ud - val), 1e-6)

        sn, sd = float_to_srational(val)
        self.assertLessEqual(sd, 1_000_000)
        self.assertLess(abs(sn / sd - val), 1e-6)

        nsn, nsd = float_to_srational(-val)
        self.assertLess(abs(nsn / nsd - (-val)), 1e-6)

        # Invalid inputs
        with self.assertRaises(InvalidHDRParameterError):
            float_to_urational(0.0, allow_zero=False)
        with self.assertRaises(InvalidHDRParameterError):
            float_to_urational(-0.1)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(InvalidHDRParameterError):
                float_to_urational(bad)
            with self.assertRaises(InvalidHDRParameterError):
                float_to_srational(bad)

    def test_gainmap_params_validation(self) -> None:
        GainMapParams(max_gain=3.9033713).validate()
        GainMapParams(max_gain=2.0, gamma=1.35, offset_sdr=0.0, offset_hdr=0.02, min_gain=0.5).validate()

        invalid_kwargs_list: List[Dict[str, Any]] = [
            {"max_gain": 1.0},
            {"max_gain": 0.9},
            {"max_gain": 0.0},
            {"max_gain": -3.0},
            {"max_gain": 10001.0},
            {"max_gain": float("nan")},
            {"max_gain": float("inf")},
            {"max_gain": 2.0, "gamma": 0.0},
            {"max_gain": 2.0, "gamma": -1.0},
            {"max_gain": 2.0, "gamma": 1e-5},
            {"max_gain": 2.0, "gamma": 101.0},
            {"max_gain": 2.0, "gamma": float("nan")},
            {"max_gain": 2.0, "offset_sdr": -0.01},
            {"max_gain": 2.0, "offset_hdr": -0.01},
            {"max_gain": 2.0, "offset_sdr": 11.0},
            {"max_gain": 2.0, "offset_hdr": float("inf")},
            {"max_gain": 2.0, "min_gain": 0.0},
            {"max_gain": 2.0, "min_gain": -1.0},
            {"max_gain": 2.0, "min_gain": 2.5},
        ]
        for kw in invalid_kwargs_list:
            with self.subTest(params=kw):
                with self.assertRaises(InvalidHDRParameterError):
                    GainMapParams(**kw).validate()

    def test_iso21496_primary_and_gainmap_round_trip(self) -> None:
        # Primary APP2 (32B payload)
        p_seg = build_iso21496_primary_segment()
        self.assertEqual(p_seg.marker, MARKER_APP2)
        self.assertTrue(is_iso21496_segment(p_seg))
        self.assertEqual(len(p_seg.payload), 32)
        self.assertTrue(p_seg.payload.startswith(ISO_21496_1_URN))

        p_meta = parse_iso21496_payload(p_seg.payload)
        self.assertTrue(p_meta.is_version_only)
        self.assertEqual(p_meta.min_version, 0)
        self.assertEqual(p_meta.writer_version, 0)

        # GainMap APP2 (89B payload)
        params = GainMapParams(max_gain=3.9033713, gamma=1.25, offset_sdr=0.015625, offset_hdr=0.02)
        g_seg = build_iso21496_gainmap_segment(params)
        self.assertEqual(g_seg.marker, MARKER_APP2)
        self.assertTrue(is_iso21496_segment(g_seg))
        self.assertEqual(len(g_seg.payload), 89)

        g_meta = parse_iso21496_payload(g_seg.payload)
        self.assertFalse(g_meta.is_version_only)
        self.assertEqual(g_meta.min_version, 0)
        self.assertEqual(g_meta.writer_version, 0)
        self.assertFalse(g_meta.is_multichannel)
        self.assertTrue(g_meta.use_base_colour_space)
        self.assertEqual(g_meta.base_hdr_headroom, 0.0)
        expected_log2 = math.log2(3.9033713)
        self.assertAlmostEqual(g_meta.alternate_hdr_headroom or 0.0, expected_log2, delta=1e-6)
        self.assertEqual(g_meta.gain_map_min, (0.0,))
        assert g_meta.gain_map_max is not None
        self.assertAlmostEqual(g_meta.gain_map_max[0], expected_log2, delta=1e-6)
        assert g_meta.gamma is not None
        self.assertAlmostEqual(g_meta.gamma[0], 1.25, delta=1e-6)
        assert g_meta.base_offset is not None and g_meta.alternate_offset is not None
        self.assertAlmostEqual(g_meta.base_offset[0], 0.015625, delta=1e-6)
        self.assertAlmostEqual(g_meta.alternate_offset[0], 0.02, delta=1e-6)

    def test_iso21496_3channel_parse_support_and_errors(self) -> None:
        # Construct a valid 3-channel ISO/TS 21496-1 payload (28B URN + 141B = 169B)
        # flags: 0x80 (is_multichannel) | 0x40 (use_base_colour_space) = 0xC0
        header = struct.pack(">HHBIIII", 0, 0, 0xC0, 0, 1, 2, 1)  # base=0, alt=2.0
        channels = b"".join(
            [
                struct.pack(">iIiIIIiIiI", 0, 1, 2, 1, 1, 1, 1, 64, 1, 64),  # R
                struct.pack(">iIiIIIiIiI", 0, 1, 3, 2, 5, 4, 1, 64, 1, 64),  # G
                struct.pack(">iIiIIIiIiI", -1, 2, 5, 2, 2, 1, 1, 32, 1, 32),  # B
            ]
        )
        payload = ISO_21496_1_URN + header + channels
        self.assertEqual(len(payload), 169)

        meta = parse_iso21496_payload(payload)
        self.assertFalse(meta.is_version_only)
        self.assertTrue(meta.is_multichannel)
        self.assertTrue(meta.use_base_colour_space)
        self.assertAlmostEqual(meta.alternate_hdr_headroom or 0.0, 2.0)
        self.assertEqual(meta.gain_map_min, (0.0, 0.0, -0.5))
        self.assertEqual(meta.gain_map_max, (2.0, 1.5, 2.5))
        self.assertEqual(meta.gamma, (1.0, 1.25, 2.0))
        self.assertEqual(meta.base_offset, (1 / 64, 1 / 64, 1 / 32))
        self.assertEqual(meta.alternate_offset, (1 / 64, 1 / 64, 1 / 32))

        # Corrupt ISO 21496-1 payloads
        for bad in (
            b"wrong_urn\x00" + b"\x00" * 24,
            ISO_21496_1_URN + b"\x00\x00",  # truncated
            ISO_21496_1_URN + struct.pack(">HHBIIIIiIiIIIiIiI", 0, 0, 0x40, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1),  # 0 den
        ):
            with self.assertRaises(InvalidHDRMetadataError):
                parse_iso21496_payload(bad)

    def test_mpf_exact_layout_be_and_le_and_offset_math(self) -> None:
        seg = build_mpf_segment(primary_size=123456, secondary_size=7890, secondary_offset=123400)
        self.assertEqual(seg.marker, MARKER_APP2)
        self.assertTrue(is_mpf_segment(seg))
        self.assertEqual(len(seg.payload), MPF_PAYLOAD_LEN)
        self.assertEqual(seg.wire_size, MPF_WIRE_LEN)
        self.assertTrue(seg.payload.startswith(MPF_SIGNATURE + MPF_TIFF_HEADER_BE))

        mpf = parse_mpf_payload(seg.payload)
        self.assertEqual(mpf.byte_order, "MM")
        self.assertEqual(mpf.version, b"0100")
        self.assertEqual(len(mpf.entries), 2)
        self.assertEqual(mpf.entries[0].attributes, 0x00030000)
        self.assertEqual(mpf.entries[0].size, 123456)
        self.assertEqual(mpf.entries[0].offset, 0)
        self.assertEqual(mpf.entries[1].attributes, 0x00000000)
        self.assertEqual(mpf.entries[1].size, 7890)
        self.assertEqual(mpf.entries[1].offset, 123400)

        # Little-endian ("II") MPF parse test
        le_tiff = b"II\x2a\x00\x08\x00\x00\x00"
        le_ifd = (
            struct.pack("<H", 3)
            + struct.pack("<HHII", 0xB000, 7, 4, int.from_bytes(b"0100", "little"))
            + struct.pack("<HHII", 0xB001, 4, 1, 2)
            + struct.pack("<HHII", 0xB002, 7, 32, 50)
            + struct.pack("<I", 0)
        )
        le_entries = (
            struct.pack("<IIIHH", 0x00030000, 50000, 0, 0, 0)
            + struct.pack("<IIIHH", 0x00000000, 4000, 49900, 0, 0)
        )
        le_payload = MPF_SIGNATURE + le_tiff + le_ifd + le_entries
        self.assertEqual(len(le_payload), MPF_PAYLOAD_LEN)
        mpf_le = parse_mpf_payload(le_payload)
        self.assertEqual(mpf_le.byte_order, "II")
        self.assertEqual(mpf_le.version, b"0100")
        self.assertEqual(mpf_le.entries[0].size, 50000)
        self.assertEqual(mpf_le.entries[1].size, 4000)
        self.assertEqual(mpf_le.entries[1].offset, 49900)

        # Verify exact offset arithmetic in a real assembled JPEG
        gainmap_bytes = _make_synthetic_jpeg(include_exif=False, ecs=b"\xAB\xCD")
        placeholder_mpf = build_mpf_segment(0, 0, 0)
        primary_img = parse_jpeg(_make_synthetic_jpeg(include_exif=True))
        ins = find_insertion_index(primary_img.segments)
        primary_img.segments.insert(ins, placeholder_mpf)
        mpf_off = segment_offsets(primary_img)[ins]
        p_size = primary_img.primary_size()
        padding = 10
        gm_abs_off = p_size + padding
        rel_off = gm_abs_off - (mpf_off + MPF_TIFF_OFFSET_IN_SEGMENT)
        primary_img.segments[ins] = build_mpf_segment(p_size, len(gainmap_bytes), rel_off)
        full = build_jpeg(primary_img) + (b"streamdata" + gainmap_bytes)

        reparsed = parse_jpeg(full)
        reparsed_mpf_off = segment_offsets(reparsed)[ins]
        reparsed_mpf = parse_mpf_payload(reparsed.segments[ins].payload)
        t_base = reparsed_mpf_off + MPF_TIFF_OFFSET_IN_SEGMENT
        e1 = reparsed_mpf.entries[1]
        self.assertEqual(full[t_base + e1.offset : t_base + e1.offset + e1.size], gainmap_bytes)

        # Corrupt MPF payloads
        for bad in (
            b"NOPE" + seg.payload[4:],
            MPF_SIGNATURE + b"XX\x00\x2a\x00\x00\x00\x08",
            MPF_SIGNATURE + b"MM\x00\x2a",  # truncated
        ):
            with self.assertRaises(InvalidHDRMetadataError):
                parse_mpf_payload(bad)

    def test_xmp_gcontainer_and_hdrgm_round_trip_and_user_xmp_preservation(self) -> None:
        # Primary XMP with non-zero paddings
        pxmp_seg = build_primary_xmp_segment(primary_padding=10, gainmap_length=4567, gainmap_padding=99)
        self.assertTrue(is_standard_xmp_segment(pxmp_seg))
        # Valid XML check
        xml_str = pxmp_seg.payload[len(XMP_NAMESPACE) :].decode("utf-8")
        # Strip xpacket PIs if needed for ElementTree check (ET handles PIs fine)
        ET.fromstring(xml_str)
        p_info = parse_primary_xmp_payload(pxmp_seg.payload)
        assert p_info is not None
        self.assertTrue(p_info.has_hdrgm_version)
        self.assertEqual(p_info.hdrgm_version, "1.0")
        self.assertEqual(len(p_info.items), 2)
        self.assertEqual(p_info.items[0].semantic, "Primary")
        self.assertEqual(p_info.items[0].mime, "image/jpeg")
        self.assertEqual(p_info.items[0].padding, 10)
        self.assertEqual(p_info.items[1].semantic, "GainMap")
        self.assertEqual(p_info.items[1].mime, "image/jpeg")
        self.assertEqual(p_info.items[1].length, 4567)
        self.assertEqual(p_info.items[1].padding, 99)

        # Primary XMP with zero paddings (Item:Padding omitted when 0)
        pxmp_zero = build_primary_xmp_segment(primary_padding=0, gainmap_length=4567, gainmap_padding=0)
        p_zero_info = parse_primary_xmp_payload(pxmp_zero.payload)
        assert p_zero_info is not None
        self.assertEqual(p_zero_info.items[0].padding, 0)
        self.assertEqual(p_zero_info.items[1].padding, 0)
        self.assertNotIn(b"Padding", pxmp_zero.payload)

        # GainMap XMP
        params = GainMapParams(max_gain=3.9033713, gamma=1.35, offset_sdr=0.02, offset_hdr=0.02)
        gxmp_seg = build_gainmap_xmp_segment(params)
        self.assertTrue(is_standard_xmp_segment(gxmp_seg))
        ET.fromstring(gxmp_seg.payload[len(XMP_NAMESPACE) :].decode("utf-8"))
        g_info = parse_gainmap_xmp_payload(gxmp_seg.payload)
        assert g_info is not None
        self.assertEqual(g_info.version, "1.0")
        self.assertAlmostEqual(g_info.gain_map_min or 0.0, 0.0, delta=1e-6)
        self.assertAlmostEqual(g_info.gain_map_max or 0.0, math.log2(3.9033713), delta=1e-5)
        self.assertAlmostEqual(g_info.gamma or 0.0, 1.35, delta=1e-5)
        self.assertAlmostEqual(g_info.offset_sdr or 0.0, 0.02, delta=1e-5)
        self.assertAlmostEqual(g_info.offset_hdr or 0.0, 0.02, delta=1e-5)
        self.assertAlmostEqual(g_info.hdr_capacity_min or 0.0, 0.0, delta=1e-6)
        self.assertAlmostEqual(g_info.hdr_capacity_max or 0.0, math.log2(3.9033713), delta=1e-5)
        self.assertIs(g_info.base_rendition_is_hdr, False)

        # User XMP preservation through merge and strip
        user_xmp = _make_user_xmp_payload(rating="5", subjects=("sunset", "HDR"))
        merged = build_primary_xmp_segment(
            primary_padding=10,
            gainmap_length=2000,
            gainmap_padding=0,
            existing_xmp_payload=user_xmp,
        )
        merged_str = merged.payload[len(XMP_NAMESPACE) :].decode("utf-8")
        self.assertIn("sunset", merged_str)
        self.assertIn("HDR", merged_str)
        self.assertIn('Rating="5"', merged_str)
        merged_info = parse_primary_xmp_payload(merged.payload)
        assert merged_info is not None
        self.assertEqual(merged_info.items[1].length, 2000)

        stripped = strip_hdr_from_xmp_payload(merged.payload, strip_container=True, strip_hdrgm=True)
        assert stripped is not None
        stripped_str = stripped[len(XMP_NAMESPACE) :].decode("utf-8")
        self.assertIn("sunset", stripped_str)
        self.assertIn("HDR", stripped_str)
        self.assertIn('Rating="5"', stripped_str)
        stripped_info = parse_primary_xmp_payload(stripped)
        self.assertTrue(stripped_info is None or (not stripped_info.has_hdrgm_version and len(stripped_info.items) == 0))

        # ExtendedXMP is NOT standard XMP
        ext_xmp_seg = JPEGSegment(MARKER_APP1, b"http://ns.adobe.com/xmp/extension/\x0012345")
        self.assertFalse(is_standard_xmp_segment(ext_xmp_seg))

    def test_malformed_xmp_raises(self) -> None:
        broken = XMP_NAMESPACE + b"<x:xmpmeta><rdf:RDF><unclosed></x:xmpmeta>"
        with self.assertRaises(MalformedXMPError):
            build_primary_xmp_segment(0, 100, 0, existing_xmp_payload=broken)
        with self.assertRaises(MalformedXMPError):
            build_gainmap_xmp_segment(GainMapParams(max_gain=2.5), existing_xmp_payload=broken)
        with self.assertRaises(MalformedXMPError):
            strip_hdr_from_xmp_payload(broken, strip_container=True, strip_hdrgm=True)
        with self.assertRaises(MalformedXMPError):
            parse_primary_xmp_payload(broken)
        with self.assertRaises(MalformedXMPError):
            parse_gainmap_xmp_payload(broken)

    def test_bounds_and_overflow_guards(self) -> None:
        # Rational int32/uint32 overflow
        with self.assertRaises(InvalidHDRParameterError):
            float_to_urational(1e12)
        with self.assertRaises(InvalidHDRParameterError):
            float_to_srational(1e12)
        with self.assertRaises(InvalidHDRParameterError):
            float_to_srational(-1e12)

        # MPF uint32 / negative bounds
        for bad_args in (
            (-1, 100, 100),
            (100, -1, 100),
            (100, 100, -1),
            (0x1_0000_0000, 100, 100),
            (100, 0x1_0000_0000, 100),
            (100, 100, 0x1_0000_0000),
        ):
            with self.subTest(mpf_args=bad_args):
                with self.assertRaises(InvalidHDRParameterError):
                    build_mpf_segment(*bad_args)

        # Primary XMP uint32 / negative / zero gainmap_length bounds
        for bad_args in (
            (-1, 100, 0),
            (0, 0, 0),
            (0, -5, 0),
            (0, 100, -1),
            (0x1_0000_0000, 100, 0),
            (0, 0x1_0000_0000, 0),
            (0, 100, 0x1_0000_0000),
        ):
            with self.subTest(pxmp_args=bad_args):
                with self.assertRaises(InvalidHDRParameterError):
                    build_primary_xmp_segment(*bad_args)

    def test_xmp_merge_metadata_overflow_raises(self) -> None:
        # Build a valid user XMP payload just under 65533 bytes so merging HDR metadata overflows APP1
        big_subject = "X" * 65100
        huge_xmp = _make_user_xmp_payload(rating="5", subjects=(big_subject,))
        self.assertLessEqual(len(huge_xmp), MAX_SEGMENT_PAYLOAD)
        with self.assertRaises(MetadataOverflowError):
            build_primary_xmp_segment(10, 1000, 0, existing_xmp_payload=huge_xmp)
        with self.assertRaises(MetadataOverflowError):
            build_gainmap_xmp_segment(GainMapParams(max_gain=3.0), existing_xmp_payload=huge_xmp)


# ---------------------------------------------------------------------------
# 5. Converter Edge Cases & Filesystem Safety Tests
# ---------------------------------------------------------------------------


class TestConverterEdgeCases(unittest.TestCase):
    def test_convert_modes_idempotency_force_determinism_and_mode_switching(self) -> None:
        user_xmp = _make_user_xmp_payload(rating="4", subjects=("vivo", "xdr"))
        ext_xmp = b"http://ns.adobe.com/xmp/extension/\x00EXTENDED_PAYLOAD"
        icc = b"ICC_PROFILE\x00\x01\x01FAKE_DISPLAY_P3"
        app6 = b"QTI_APP6_STUB"
        com = b"KEEP_THIS_COMMENT"

        raw, orig_gm, _ = _make_vivo_xdr_jpeg(
            max_gain=3.9033713,
            version="2104",
            include_watermark=True,
            include_gainmap=True,
            include_custom_stream=True,
            primary_extra_segments=[
                (MARKER_APP1, user_xmp),
                (MARKER_APP1, ext_xmp),
                (MARKER_APP2, icc),
                (0xE6, app6),
                (0xFE, com),
            ],
        )
        assert orig_gm is not None
        orig_primary_fp = extract_pixel_fingerprint(parse_jpeg(raw))
        orig_gm_fp = extract_pixel_fingerprint(parse_jpeg(orig_gm))

        # 1. Initial conversion: dual
        status, out_dual, _msg, mg = convert_bytes(raw, ConvertOptions(mode=ConvertMode.DUAL))
        self.assertEqual(status, ConvertStatus.CONVERTED)
        assert out_dual is not None
        self.assertAlmostEqual(mg or 0.0, 3.9033713, places=6)
        vr = verify_bytes(out_dual, expected_mode=ConvertMode.DUAL)
        self.assertTrue(vr.ok, f"verify_bytes(dual) failed: {vr.errors}")

        # Verify pixel fingerprints & unrelated segments preserved
        out_dual_img = parse_jpeg(out_dual)
        self.assertEqual(extract_pixel_fingerprint(out_dual_img), orig_primary_fp)
        payloads = [(s.marker, s.payload) for s in out_dual_img.segments]
        self.assertIn((MARKER_APP1, ext_xmp), payloads)
        self.assertIn((MARKER_APP2, icc), payloads)
        self.assertIn((0xE6, app6), payloads)
        self.assertIn((0xFE, com), payloads)
        std_xmp_segs = [s for s in out_dual_img.segments if is_standard_xmp_segment(s)]
        self.assertEqual(len(std_xmp_segs), 1)
        xmp_text = std_xmp_segs[0].payload.decode("utf-8", errors="replace")
        self.assertIn('Rating="4"', xmp_text)
        self.assertIn("vivo", xmp_text)
        self.assertIn("xdr", xmp_text)

        # 2. Idempotency (without --force)
        st_skip, out_skip, _, _ = convert_bytes(out_dual, ConvertOptions(mode=ConvertMode.DUAL, force=False))
        self.assertEqual(st_skip, ConvertStatus.SKIPPED_ALREADY_CONVERTED)
        self.assertIsNone(out_skip)

        # 3. --force byte-for-byte determinism
        st_force, out_dual_2, _, _ = convert_bytes(out_dual, ConvertOptions(mode=ConvertMode.DUAL, force=True))
        self.assertEqual(st_force, ConvertStatus.CONVERTED)
        self.assertEqual(out_dual_2, out_dual)

        # 4. --force --gamma 1.35 --offset 0.02 (also preserves user XMP!)
        st_tune, out_tuned, _, _ = convert_bytes(
            out_dual,
            ConvertOptions(mode=ConvertMode.DUAL, gamma=1.35, offset=0.02, force=True),
        )
        self.assertEqual(st_tune, ConvertStatus.CONVERTED)
        assert out_tuned is not None
        self.assertTrue(verify_bytes(out_tuned, expected_mode=ConvertMode.DUAL).ok)
        tuned_img = parse_jpeg(out_tuned)
        tuned_xmp_segs = [s for s in tuned_img.segments if is_standard_xmp_segment(s)]
        tuned_xmp_text = tuned_xmp_segs[0].payload.decode("utf-8", errors="replace")
        self.assertIn('Rating="4"', tuned_xmp_text)
        self.assertIn("vivo", tuned_xmp_text)
        self.assertIn("xdr", tuned_xmp_text)

        # Inspect gainmap ISO 21496-1 & XMP values after tuning
        tuned_vivo = parse_vivo_trailer(tuned_img.trailing_data)
        assert tuned_vivo is not None and tuned_vivo.gainmap_index is not None
        gm_img = parse_jpeg(tuned_vivo.streams[tuned_vivo.gainmap_index].data)
        self.assertEqual(extract_pixel_fingerprint(gm_img), orig_gm_fp)
        gm_iso_segs = [s for s in gm_img.segments if is_iso21496_segment(s)]
        gm_xmp_segs = [s for s in gm_img.segments if is_standard_xmp_segment(s)]
        self.assertEqual(len(gm_iso_segs), 1)
        self.assertEqual(len(gm_xmp_segs), 1)
        gm_iso = parse_iso21496_payload(gm_iso_segs[0].payload)
        gm_xmp = parse_gainmap_xmp_payload(gm_xmp_segs[0].payload)
        assert gm_iso.gamma is not None and gm_iso.base_offset is not None and gm_xmp is not None
        self.assertAlmostEqual(gm_iso.gamma[0], 1.35, delta=1e-5)
        self.assertAlmostEqual(gm_iso.base_offset[0], 0.02, delta=1e-5)
        self.assertAlmostEqual(gm_xmp.gamma or 0.0, 1.35, delta=1e-5)
        self.assertAlmostEqual(gm_xmp.offset_sdr or 0.0, 0.02, delta=1e-5)
        self.assertAlmostEqual(gm_xmp.offset_hdr or 0.0, 0.02, delta=1e-5)

        # 5. Mode switching: dual -> dual-reordered -> dual -> clean
        st_reord, out_reord, _, _ = convert_bytes(
            out_dual, ConvertOptions(mode=ConvertMode.DUAL_REORDERED, force=True)
        )
        self.assertEqual(st_reord, ConvertStatus.CONVERTED)
        assert out_reord is not None
        self.assertTrue(verify_bytes(out_reord, expected_mode=ConvertMode.DUAL_REORDERED).ok)
        reord_img = parse_jpeg(out_reord)
        reord_pxmp = parse_primary_xmp_payload([s for s in reord_img.segments if is_standard_xmp_segment(s)][0].payload)
        assert reord_pxmp is not None
        self.assertEqual(reord_pxmp.items[0].padding, 10)

        st_back_dual, out_back_dual, _, _ = convert_bytes(
            out_reord, ConvertOptions(mode=ConvertMode.DUAL, force=True)
        )
        self.assertEqual(st_back_dual, ConvertStatus.CONVERTED)
        assert out_back_dual is not None
        self.assertTrue(verify_bytes(out_back_dual, expected_mode=ConvertMode.DUAL).ok)

        st_clean, out_clean, _, _ = convert_bytes(
            out_back_dual, ConvertOptions(mode=ConvertMode.CLEAN, force=True)
        )
        self.assertEqual(st_clean, ConvertStatus.CONVERTED)
        assert out_clean is not None
        self.assertTrue(verify_bytes(out_clean, expected_mode=ConvertMode.CLEAN).ok)
        clean_img = parse_jpeg(out_clean)
        self.assertFalse(has_vivo_footer(clean_img.trailing_data))
        clean_pxmp = parse_primary_xmp_payload([s for s in clean_img.segments if is_standard_xmp_segment(s)][0].payload)
        assert clean_pxmp is not None
        self.assertEqual(clean_pxmp.items[0].padding, 0)
        self.assertEqual(clean_pxmp.items[1].padding, 0)

        # 6. Already standard HDR without Vivo trailer (even with --force!)
        for force_flag in (False, True):
            st_std, out_std, _, _ = convert_bytes(out_clean, ConvertOptions(mode=ConvertMode.DUAL, force=force_flag))
            self.assertEqual(st_std, ConvertStatus.SKIPPED_ALREADY_STANDARD_HDR)
            self.assertIsNone(out_std)

    def test_skip_cases_not_vivo_no_gainmap_and_no_hdr_gain(self) -> None:
        # Non-Vivo plain SDR JPEG
        sdr = _make_synthetic_jpeg(include_jfif=True, include_exif=True)
        st, out, _, _ = convert_bytes(sdr)
        self.assertEqual(st, ConvertStatus.SKIPPED_NOT_VIVO)
        self.assertIsNone(out)

        # Vivo watermark-only without gainmap
        wm_only, _, _ = _make_vivo_xdr_jpeg(include_watermark=True, include_gainmap=False, max_gain=3.5)
        st, out, _, _ = convert_bytes(wm_only)
        self.assertEqual(st, ConvertStatus.SKIPPED_NO_GAINMAP)
        self.assertIsNone(out)

        # maxGain <= 1.0 (1.0 and 0.8), missing (None), and NaN
        for label, mg_val, raw_json in [
            ("maxGain_eq_1", 1.0, None),
            ("maxGain_lt_1", 0.85, None),
            ("maxGain_missing", None, None),
            ("maxGain_NaN", None, b'{"version":"2104","com.vivo.xdr.maxGain":NaN}'),
        ]:
            with self.subTest(case=label):
                sample, _, _ = _make_vivo_xdr_jpeg(
                    max_gain=mg_val,
                    include_watermark=False,
                    include_gainmap=True,
                    json_raw_override=raw_json,
                )
                st, out, _, _ = convert_bytes(sample)
                self.assertEqual(st, ConvertStatus.SKIPPED_NO_HDR_GAIN)
                self.assertIsNone(out)

    def test_dry_run_writes_zero_files(self) -> None:
        raw, _, _ = _make_vivo_xdr_jpeg(max_gain=3.2)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "input.jpg"
            dst = tmp_path / "output.jpg"
            src.write_bytes(raw)
            orig_mtime = src.stat().st_mtime_ns

            # Non-in-place dry-run
            res = convert_file(src, dst, ConvertOptions(mode=ConvertMode.DUAL, dry_run=True))
            self.assertEqual(res.status, ConvertStatus.DRY_RUN)
            self.assertIsNotNone(res.output_size)
            self.assertFalse(dst.exists())

            # In-place dry-run
            res_ip = convert_file(src, None, ConvertOptions(mode=ConvertMode.DUAL, in_place=True, dry_run=True))
            self.assertEqual(res_ip.status, ConvertStatus.DRY_RUN)
            self.assertEqual(src.read_bytes(), raw)
            self.assertEqual(src.stat().st_mtime_ns, orig_mtime)
            self.assertEqual(list(tmp_path.iterdir()), [src])

    def test_in_place_backup_and_refusal_without_force(self) -> None:
        raw, _, _ = _make_vivo_xdr_jpeg(max_gain=3.5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target = tmp_path / "photo.jpg"
            bak = tmp_path / "photo.jpg.bak"
            target.write_bytes(raw)

            # First in-place with backup succeeds and creates .bak with original bytes
            res = convert_file(target, None, ConvertOptions(mode=ConvertMode.DUAL, in_place=True, backup=True))
            self.assertEqual(res.status, ConvertStatus.CONVERTED)
            self.assertTrue(bak.exists())
            self.assertEqual(bak.read_bytes(), raw)
            self.assertTrue(verify_file(target, expected_mode=ConvertMode.DUAL).ok)

            # Now place an unconverted file alongside an existing .bak with sentinel bytes
            target2 = tmp_path / "photo2.jpg"
            bak2 = tmp_path / "photo2.jpg.bak"
            sentinel = b"EXISTING_BACKUP_DO_NOT_OVERWRITE"
            target2.write_bytes(raw)
            bak2.write_bytes(sentinel)

            res_refuse = convert_file(
                target2, None, ConvertOptions(mode=ConvertMode.DUAL, in_place=True, backup=True, force=False)
            )
            self.assertEqual(res_refuse.status, ConvertStatus.ERROR)
            self.assertEqual(bak2.read_bytes(), sentinel)
            self.assertEqual(target2.read_bytes(), raw)

            # With --force, overwriting existing .bak is allowed
            res_force = convert_file(
                target2, None, ConvertOptions(mode=ConvertMode.DUAL, in_place=True, backup=True, force=True)
            )
            self.assertEqual(res_force.status, ConvertStatus.CONVERTED)
            self.assertEqual(bak2.read_bytes(), raw)
            self.assertTrue(verify_file(target2, expected_mode=ConvertMode.DUAL).ok)

    def test_nanosecond_mtime_preservation(self) -> None:
        raw, _, _ = _make_vivo_xdr_jpeg(max_gain=3.0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src.jpg"
            dst = tmp_path / "dst.jpg"
            src.write_bytes(raw)
            # Set explicit historical nanosecond timestamp, then read back actual FS granularity
            target_ns = 1700000000_123456789
            os.utime(src, ns=(target_ns, target_ns))
            expected_mtime_ns = src.stat().st_mtime_ns

            res = convert_file(src, dst, ConvertOptions(mode=ConvertMode.DUAL, preserve_timestamps=True))
            self.assertEqual(res.status, ConvertStatus.CONVERTED)
            self.assertEqual(dst.stat().st_mtime_ns, expected_mtime_ns)

            # Also verify --in-place preserves mtime_ns
            res_ip = convert_file(src, None, ConvertOptions(mode=ConvertMode.DUAL, in_place=True, preserve_timestamps=True))
            self.assertEqual(res_ip.status, ConvertStatus.CONVERTED)
            self.assertEqual(src.stat().st_mtime_ns, expected_mtime_ns)

    def test_atomic_temp_cleanup_on_failure(self) -> None:
        raw, _, _ = _make_vivo_xdr_jpeg(max_gain=3.5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src.jpg"
            dst = tmp_path / "dst.jpg"
            src.write_bytes(raw)

            # Force post-write verification failure inside convert_file
            with mock.patch(
                "vivo_hdr_fix.converter.verify_file",
                side_effect=VerificationError("injected verification failure"),
            ):
                res = convert_file(src, dst, ConvertOptions(mode=ConvertMode.DUAL))
                self.assertEqual(res.status, ConvertStatus.ERROR)
                self.assertFalse(dst.exists())
                # Zero leftover temporary files!
                self.assertEqual(list(tmp_path.iterdir()), [src])

            # Force os.replace failure during --in-place conversion
            with mock.patch("vivo_hdr_fix.converter.os.replace", side_effect=OSError("disk full")):
                res_ip = convert_file(src, None, ConvertOptions(mode=ConvertMode.DUAL, in_place=True))
                self.assertEqual(res_ip.status, ConvertStatus.ERROR)
                self.assertEqual(src.read_bytes(), raw)
                self.assertEqual(list(tmp_path.iterdir()), [src])

    def test_existing_output_file_refused_without_force_overwritten_with_force(self) -> None:
        raw, _, _ = _make_vivo_xdr_jpeg(max_gain=3.5)
        sentinel = b"EXISTING_OUTPUT_FILE_SENTINEL"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src.jpg"
            dst = tmp_path / "dst.jpg"
            src.write_bytes(raw)
            dst.write_bytes(sentinel)

            res_no_force = convert_file(src, dst, ConvertOptions(mode=ConvertMode.DUAL, force=False))
            self.assertEqual(res_no_force.status, ConvertStatus.ERROR)
            self.assertEqual(dst.read_bytes(), sentinel)

            res_force = convert_file(src, dst, ConvertOptions(mode=ConvertMode.DUAL, force=True))
            self.assertEqual(res_force.status, ConvertStatus.CONVERTED)
            self.assertTrue(verify_file(dst, expected_mode=ConvertMode.DUAL).ok)

    def test_dest_equals_src_direct_and_via_symlink_refused(self) -> None:
        raw, _, _ = _make_vivo_xdr_jpeg(max_gain=3.5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src.jpg"
            link = tmp_path / "link_to_src.jpg"
            src.write_bytes(raw)
            os.symlink(src, link)

            for s_path, d_path, force_flag in (
                (src, src, False),
                (src, src, True),
                (src, link, False),
                (src, link, True),
                (link, src, True),
            ):
                with self.subTest(src=s_path.name, dst=d_path.name, force=force_flag):
                    res = convert_file(
                        s_path, d_path, ConvertOptions(mode=ConvertMode.DUAL, in_place=False, force=force_flag)
                    )
                    self.assertEqual(res.status, ConvertStatus.ERROR)
                    self.assertEqual(src.read_bytes(), raw)
                    self.assertTrue(link.is_symlink())

    def test_dangling_symlink_at_dest_refused_without_force(self) -> None:
        raw, _, _ = _make_vivo_xdr_jpeg(max_gain=3.5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src.jpg"
            missing_target = tmp_path / "does_not_exist.jpg"
            dangling = tmp_path / "dangling_dst.jpg"
            src.write_bytes(raw)
            os.symlink(missing_target, dangling)

            res = convert_file(src, dangling, ConvertOptions(mode=ConvertMode.DUAL, force=False))
            self.assertEqual(res.status, ConvertStatus.ERROR)
            self.assertTrue(dangling.is_symlink())
            self.assertFalse(missing_target.exists())

    def test_in_place_on_symlink_refused(self) -> None:
        raw, _, _ = _make_vivo_xdr_jpeg(max_gain=3.5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            real = tmp_path / "real.jpg"
            link = tmp_path / "sym.jpg"
            real.write_bytes(raw)
            os.symlink(real, link)

            for force_flag in (False, True):
                with self.subTest(force=force_flag):
                    res = convert_file(
                        link, None, ConvertOptions(mode=ConvertMode.DUAL, in_place=True, force=force_flag)
                    )
                    self.assertEqual(res.status, ConvertStatus.ERROR)
                    self.assertTrue(link.is_symlink())
                    self.assertEqual(real.read_bytes(), raw)

    def test_malformed_existing_xmp_returns_error_and_preserves_original(self) -> None:
        broken_xmp = XMP_NAMESPACE + b"<x:xmpmeta><rdf:RDF><unclosed></x:xmpmeta>"
        raw, _, _ = _make_vivo_xdr_jpeg(
            max_gain=3.5,
            primary_extra_segments=[(MARKER_APP1, broken_xmp)],
        )
        for force_flag in (False, True):
            with self.assertRaises(MalformedXMPError):
                convert_bytes(raw, ConvertOptions(mode=ConvertMode.DUAL, force=force_flag))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "bad_xmp.jpg"
            dst = tmp_path / "out.jpg"
            src.write_bytes(raw)

            for force_flag in (False, True):
                res = convert_file(src, dst, ConvertOptions(mode=ConvertMode.DUAL, force=force_flag))
                self.assertEqual(res.status, ConvertStatus.ERROR)
                self.assertFalse(dst.exists())
                self.assertEqual(src.read_bytes(), raw)

                res_ip = convert_file(
                    src, None, ConvertOptions(mode=ConvertMode.DUAL, in_place=True, force=force_flag)
                )
                self.assertEqual(res_ip.status, ConvertStatus.ERROR)
                self.assertEqual(src.read_bytes(), raw)

    def test_corrupt_vivo_trailer_returns_error_not_skipped(self) -> None:
        gm = _make_synthetic_jpeg(include_exif=False)
        valid_trailer = _make_vivo_trailer(
            [(GAINMAP_GROUP, GAINMAP_ID, GAINMAP_FMT_JPEG, gm)],
            metadata={"version": "2014", "com.vivo.xdr.maxGain": 3.5},
        )
        corrupt_trailer = b"UNACCOUNTED_GARBAGE" + valid_trailer
        raw = _make_synthetic_jpeg(include_exif=True, trailing=corrupt_trailer)

        with self.assertRaises(InvalidVivoContainerError):
            convert_bytes(raw, ConvertOptions(mode=ConvertMode.DUAL))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "corrupt_vivo.jpg"
            dst = tmp_path / "out.jpg"
            src.write_bytes(raw)

            res = convert_file(src, dst, ConvertOptions(mode=ConvertMode.DUAL))
            self.assertEqual(res.status, ConvertStatus.ERROR)
            self.assertNotEqual(res.status, ConvertStatus.SKIPPED_NOT_VIVO)
            self.assertFalse(dst.exists())


# ---------------------------------------------------------------------------
# 6. CLI Tests via cli.main([...])
# ---------------------------------------------------------------------------


class TestCLI(unittest.TestCase):
    def test_argument_conflicts_and_invalid_params_return_exit_usage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp) / "a.jpg")
            out = str(Path(tmp) / "out.jpg")

            usage_cases = [
                ["convert", p, "--in-place", "-o", out],
                ["convert", p, "--backup", "-o", out],
                ["convert", p, "-o", out, "--gamma", "0"],
                ["convert", p, "-o", out, "--gamma", "-1.5"],
                ["convert", p, "-o", out, "--gamma", "nan"],
                ["convert", p, "-o", out, "--offset", "-0.01"],
                ["convert", p, "-o", out, "--offset", "nan"],
                ["convert", p, "-o", out, "--mode", "invalid-mode"],
            ]
            for argv in usage_cases:
                with self.subTest(argv=argv):
                    rc, _stdout, _stderr = _run_cli(argv)
                    self.assertEqual(rc, cli.EXIT_USAGE)

    def test_convert_inspect_verify_and_json_output(self) -> None:
        raw, _, _ = _make_vivo_xdr_jpeg(max_gain=3.9033713, version="2104", include_watermark=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "vivo.jpg"
            dst = tmp_path / "vivo_hdr.jpg"
            src.write_bytes(raw)

            # inspect original --json
            rc, out, _ = _run_cli(["inspect", str(src), "--json"])
            self.assertEqual(rc, cli.EXIT_OK)
            insp = json.loads(out)
            self.assertTrue(insp["is_valid_jpeg"])
            self.assertTrue(insp["has_vivo_container"])
            self.assertAlmostEqual(insp["vivo_max_gain"], 3.9033713, places=5)
            self.assertFalse(insp["is_standard_hdr"])

            # verify unconverted fails with EXIT_ERROR
            rc, out, _ = _run_cli(["verify", str(src), "--json"])
            self.assertEqual(rc, cli.EXIT_ERROR)
            v_fail = json.loads(out)
            self.assertFalse(v_fail["ok"])
            self.assertTrue(len(v_fail["errors"]) > 0)

            # convert --json
            rc, out, _ = _run_cli(["convert", str(src), "-o", str(dst), "--mode", "dual-reordered", "--json"])
            self.assertEqual(rc, cli.EXIT_OK)
            conv_json = json.loads(out)
            # Accept either {"results": [...], ...} or list[...] or single-result dict
            if isinstance(conv_json, dict) and "results" in conv_json:
                items = conv_json["results"]
            elif isinstance(conv_json, list):
                items = conv_json
            else:
                items = [conv_json]
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["status"], ConvertStatus.CONVERTED.value)
            self.assertEqual(items[0]["mode"], ConvertMode.DUAL_REORDERED.value)

            # verify converted --mode dual-reordered --json
            rc, out, _ = _run_cli(["verify", str(dst), "--mode", "dual-reordered", "--json"])
            self.assertEqual(rc, cli.EXIT_OK)
            v_ok = json.loads(out)
            self.assertTrue(v_ok["ok"])
            self.assertEqual(v_ok["errors"], [])

            # nonexistent input file returns EXIT_ERROR
            rc, _, _ = _run_cli(["inspect", str(tmp_path / "missing.jpg")])
            self.assertEqual(rc, cli.EXIT_ERROR)

    def test_recursive_batch_mode_mixed_directory(self) -> None:
        raw_vivo, _, _ = _make_vivo_xdr_jpeg(max_gain=3.6, version="2104")
        _, converted_vivo, _, _ = convert_bytes(raw_vivo, ConvertOptions(mode=ConvertMode.DUAL))
        assert converted_vivo is not None
        raw_sdr = _make_synthetic_jpeg(include_jfif=True, include_exif=True)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "in"
            sub_dir = in_dir / "nested"
            out_dir = tmp_path / "out"
            sub_dir.mkdir(parents=True)

            # Populate mixed files
            (in_dir / "valid_lower.jpg").write_bytes(raw_vivo)
            (sub_dir / "valid_upper.JPEG").write_bytes(raw_vivo)
            (sub_dir / "already.jpg").write_bytes(converted_vivo)
            (in_dir / "plain_sdr.jpg").write_bytes(raw_sdr)
            (in_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
            (sub_dir / "icon.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

            # Batch run without corrupt file => EXIT_OK
            rc, out, _ = _run_cli(["convert", str(in_dir), "-r", "-o", str(out_dir), "--json"])
            self.assertEqual(rc, cli.EXIT_OK)
            data = json.loads(out)
            items = data["results"] if isinstance(data, dict) and "results" in data else data
            # Non-JPEG files (.txt, .png) must be ignored => 4 JPEG files processed
            self.assertEqual(len(items), 4)
            statuses = [it["status"] for it in items]
            self.assertEqual(statuses.count(ConvertStatus.CONVERTED.value), 2)
            self.assertEqual(statuses.count(ConvertStatus.SKIPPED_ALREADY_CONVERTED.value), 1)
            self.assertEqual(statuses.count(ConvertStatus.SKIPPED_NOT_VIVO.value), 1)

            # Converted outputs exist and pass verify_file
            out_jpegs = list(out_dir.rglob("*.jpg")) + list(out_dir.rglob("*.JPEG"))
            self.assertEqual(len(out_jpegs), 2)
            for oj in out_jpegs:
                self.assertTrue(verify_file(oj, expected_mode=ConvertMode.DUAL).ok)

            # Now add a corrupt .jpg and run into a fresh output dir => EXIT_ERROR, valid files still convert
            (sub_dir / "corrupt.jpg").write_bytes(b"NOT_A_VALID_JPEG")
            out_dir2 = tmp_path / "out2"
            rc2, out2, _ = _run_cli(["convert", str(in_dir), "-r", "-o", str(out_dir2), "--json"])
            self.assertEqual(rc2, cli.EXIT_ERROR)
            data2 = json.loads(out2)
            items2 = data2["results"] if isinstance(data2, dict) and "results" in data2 else data2
            statuses2 = [it["status"] for it in items2]
            self.assertEqual(statuses2.count(ConvertStatus.ERROR.value), 1)
            self.assertEqual(statuses2.count(ConvertStatus.CONVERTED.value), 2)

    def test_inspect_json_strict_rfc8259_with_nan_max_gain(self) -> None:
        raw_nan, _, _ = _make_vivo_xdr_jpeg(
            include_watermark=False,
            include_gainmap=True,
            json_raw_override=b'{"version":"2104","com.vivo.xdr.maxGain":NaN}',
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "nan_gain.jpg"
            src.write_bytes(raw_nan)

            rc, out, err = _run_cli(["inspect", "--json", str(src)])
            self.assertEqual(rc, cli.EXIT_OK, err)
            self.assertNotIn("NaN", out)

            def _reject_non_rfc_constant(tok: str) -> Any:
                raise ValueError(f"Non-RFC-8259 JSON constant encountered: {tok}")

            parsed = json.loads(out, parse_constant=_reject_non_rfc_constant)
            self.assertTrue(parsed["is_valid_jpeg"])
            self.assertTrue(parsed["has_vivo_container"])
            self.assertIsNone(parsed["vivo_max_gain"])


if __name__ == "__main__":
    unittest.main()
