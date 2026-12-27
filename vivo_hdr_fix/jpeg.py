from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Sequence

MARKER_SOI = 0xD8
MARKER_EOI = 0xD9
MARKER_SOS = 0xDA
MARKER_TEM = 0x01
MARKER_APP0 = 0xE0
MARKER_APP1 = 0xE1
MARKER_APP2 = 0xE2

JFIF_PREFIX = b"JFIF\x00"
EXIF_PREFIX = b"Exif\x00\x00"
MAX_SEGMENT_PAYLOAD = 65533  # 0xFFFF - 2

_PIXEL_CODING_MARKERS = frozenset(
    {
        0xDB,  # DQT
        0xC4,  # DHT
        0xCC,  # DAC
        0xDD,  # DRI
        0xDC,  # DNL
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
        MARKER_SOS,
    }
)


class VivoHDRFixError(Exception):
    """Base exception for all vivo_hdr_fix errors."""


class InvalidJPEGError(VivoHDRFixError):
    """Raised when a JPEG byte stream is corrupt, truncated, or structurally invalid."""


class MetadataOverflowError(VivoHDRFixError):
    """Raised when a JPEG metadata segment payload exceeds 65533 bytes."""


def _is_standalone_marker(marker: int) -> bool:
    return marker == MARKER_TEM or (0xD0 <= marker <= 0xD7)


@dataclass(frozen=True)
class JPEGSegment:
    marker: int
    payload: bytes
    ecs: bytes = b""
    standalone: bool = False

    @property
    def wire_size(self) -> int:
        if self.standalone:
            return 2
        return 4 + len(self.payload) + len(self.ecs)


@dataclass
class JPEGImage:
    segments: List[JPEGSegment]
    trailing_data: bytes = b""

    def to_bytes(self, include_trailing: bool = False) -> bytes:
        return build_jpeg(self, include_trailing=include_trailing)

    def primary_size(self) -> int:
        return 2 + sum(seg.wire_size for seg in self.segments) + 2


def parse_jpeg(data: bytes) -> JPEGImage:
    """Parse a raw JPEG byte stream into ordered segments plus trailing data after EOI."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise InvalidJPEGError("JPEG input must be a bytes-like object")
    raw = bytes(data)
    n = len(raw)
    if n < 4 or raw[0] != 0xFF or raw[1] != MARKER_SOI:
        raise InvalidJPEGError("Missing JPEG SOI marker (0xFF 0xD8)")

    segments: List[JPEGSegment] = []
    pos = 2

    while pos < n:
        if raw[pos] != 0xFF:
            raise InvalidJPEGError(
                f"Expected marker prefix 0xFF at offset {pos}, found 0x{raw[pos]:02X}"
            )
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        if pos >= n:
            raise InvalidJPEGError("Truncated JPEG marker at end of stream")

        marker = raw[pos]
        pos += 1

        if marker == 0x00:
            raise InvalidJPEGError(
                f"Invalid stuffed byte 0xFF 0x00 outside entropy-coded scan at offset {pos - 2}"
            )
        if marker == MARKER_SOI:
            raise InvalidJPEGError(
                f"Unexpected nested SOI marker (0xFF 0xD8) at offset {pos - 2}"
            )
        if marker == MARKER_EOI:
            return JPEGImage(segments=segments, trailing_data=raw[pos:])

        if _is_standalone_marker(marker):
            segments.append(
                JPEGSegment(marker=marker, payload=b"", ecs=b"", standalone=True)
            )
            continue

        if pos + 2 > n:
            raise InvalidJPEGError(
                f"Truncated length field for marker 0xFF{marker:02X} at offset {pos}"
            )
        seg_len = (raw[pos] << 8) | raw[pos + 1]
        if seg_len < 2:
            raise InvalidJPEGError(
                f"Invalid segment length {seg_len} for marker 0xFF{marker:02X} at offset {pos}"
            )
        payload_start = pos + 2
        payload_end = pos + seg_len
        if payload_end > n:
            raise InvalidJPEGError(
                f"Truncated payload for marker 0xFF{marker:02X}: expected {seg_len - 2} bytes"
            )
        payload = raw[payload_start:payload_end]
        pos = payload_end

        if marker == MARKER_SOS:
            ecs_start = pos
            scan_pos = pos
            while True:
                ff_idx = raw.find(b"\xff", scan_pos)
                if ff_idx == -1:
                    raise InvalidJPEGError(
                        "Truncated entropy-coded scan: missing EOI marker"
                    )
                j = ff_idx + 1
                while j < n and raw[j] == 0xFF:
                    j += 1
                if j >= n:
                    raise InvalidJPEGError(
                        "Truncated marker inside entropy-coded scan at end of stream"
                    )
                nxt = raw[j]
                num_ff = j - ff_idx
                if nxt == 0x00:
                    if num_ff > 1:
                        raise InvalidJPEGError(
                            f"Invalid fill-padded 0xFF 0x00 sequence inside ECS at offset {ff_idx}"
                        )
                    scan_pos = j + 1
                    continue
                if 0xD0 <= nxt <= 0xD7:
                    # Restart marker (RST0..RST7), optionally preceded by 0xFF fill bytes.
                    scan_pos = j + 1
                    continue
                ecs = raw[ecs_start:ff_idx]
                pos = ff_idx
                break
            segments.append(
                JPEGSegment(marker=marker, payload=payload, ecs=ecs, standalone=False)
            )
        else:
            segments.append(
                JPEGSegment(marker=marker, payload=payload, ecs=b"", standalone=False)
            )

    raise InvalidJPEGError("Missing JPEG EOI marker (0xFF 0xD9)")


def build_jpeg(image: JPEGImage, include_trailing: bool = False) -> bytes:
    """Serialize a JPEGImage back to raw JPEG bytes, validating segment invariants."""
    parts: List[bytes] = [b"\xff\xd8"]

    for seg in image.segments:
        if not (0x01 <= seg.marker <= 0xFE) or seg.marker in (MARKER_SOI, MARKER_EOI):
            raise InvalidJPEGError(f"Invalid JPEG segment marker 0x{seg.marker:02X}")

        if seg.standalone != _is_standalone_marker(seg.marker):
            raise InvalidJPEGError(
                f"Segment 0xFF{seg.marker:02X} has standalone={seg.standalone}, "
                f"expected {_is_standalone_marker(seg.marker)}"
            )

        if seg.standalone:
            if seg.payload or seg.ecs:
                raise InvalidJPEGError(
                    f"Standalone marker 0xFF{seg.marker:02X} cannot carry payload or ECS data"
                )
            parts.append(bytes((0xFF, seg.marker)))
            continue

        if len(seg.payload) > MAX_SEGMENT_PAYLOAD:
            raise MetadataOverflowError(
                f"JPEG segment 0xFF{seg.marker:02X} payload ({len(seg.payload)} bytes) "
                f"exceeds maximum allowed {MAX_SEGMENT_PAYLOAD} bytes"
            )
        if seg.ecs and seg.marker != MARKER_SOS:
            raise InvalidJPEGError(
                f"Non-SOS marker 0xFF{seg.marker:02X} cannot carry ECS data"
            )

        parts.append(struct.pack(">BBH", 0xFF, seg.marker, len(seg.payload) + 2))
        if seg.payload:
            parts.append(seg.payload)
        if seg.ecs:
            parts.append(seg.ecs)

    parts.append(b"\xff\xd9")
    if include_trailing and image.trailing_data:
        parts.append(image.trailing_data)
    return b"".join(parts)


def is_jfif_segment(seg: JPEGSegment) -> bool:
    return (
        not seg.standalone
        and seg.marker == MARKER_APP0
        and seg.payload.startswith(JFIF_PREFIX)
    )


def is_exif_segment(seg: JPEGSegment) -> bool:
    return (
        not seg.standalone
        and seg.marker == MARKER_APP1
        and seg.payload.startswith(EXIF_PREFIX)
    )


def find_insertion_index(segments: Sequence[JPEGSegment]) -> int:
    """Return index immediately after leading JFIF and EXIF segments."""
    idx = 0
    while idx < len(segments) and (
        is_jfif_segment(segments[idx]) or is_exif_segment(segments[idx])
    ):
        idx += 1
    return idx


def segment_offsets(image: JPEGImage) -> List[int]:
    """Return absolute byte offset (from SOI=0) of each segment's 0xFF marker byte."""
    offsets: List[int] = []
    pos = 2  # SOI (0xFF 0xD8)
    for seg in image.segments:
        offsets.append(pos)
        pos += seg.wire_size
    return offsets


def extract_pixel_fingerprint(image: JPEGImage) -> bytes:
    """Return concatenation of exact wire bytes of all image-coding segments."""
    parts: List[bytes] = []
    for seg in image.segments:
        if not seg.standalone and seg.marker in _PIXEL_CODING_MARKERS:
            parts.append(struct.pack(">BBH", 0xFF, seg.marker, len(seg.payload) + 2))
            if seg.payload:
                parts.append(seg.payload)
            if seg.ecs:
                parts.append(seg.ecs)
    return b"".join(parts)
