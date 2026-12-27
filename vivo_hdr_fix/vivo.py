from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .jpeg import VivoHDRFixError

STREAMDATA_TAG = b"streamdata"
STREAMINFO_TAG = b"streaminfo"
STREAMCOUNT_TAG = b"streamcount"
VIVO_JSON_TAG = b"vivo"
CAMERALBUM_MAGIC = b"cameralbum!"
CAMERALBUM_FOOTER_LEN = 42
STREAMINFO_ENTRY_LEN = 19
STREAMCOUNT_BLOCK_LEN = 13

GAINMAP_GROUP = 3
GAINMAP_ID = 1
GAINMAP_FMT_JPEG = 1
WATERMARK_GROUP = 2

_MIN_TRAILER_LEN = (
    CAMERALBUM_FOOTER_LEN + 4 + len(VIVO_JSON_TAG) + STREAMCOUNT_BLOCK_LEN
)  # 63 bytes


class InvalidVivoContainerError(VivoHDRFixError):
    """Raised when a Vivo cameralbum! container trailer is malformed or inconsistent."""


@dataclass
class VivoStream:
    group: int
    stream_id: int
    fmt: int
    data: bytes

    @property
    def is_gainmap(self) -> bool:
        return (self.group, self.stream_id, self.fmt) == (
            GAINMAP_GROUP,
            GAINMAP_ID,
            GAINMAP_FMT_JPEG,
        )

    @property
    def is_watermark(self) -> bool:
        return self.group == WATERMARK_GROUP


@dataclass
class VivoContainer:
    streams: List[VivoStream]
    json_raw: bytes
    metadata: Dict[str, Any]
    footer: bytes

    @property
    def max_gain(self) -> Optional[float]:
        val = self.metadata.get("com.vivo.xdr.maxGain")
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            return float(val)
        return None

    @property
    def version(self) -> Optional[str]:
        val = self.metadata.get("version")
        if val is None:
            return None
        return str(val)

    @property
    def has_watermark(self) -> bool:
        return any(s.is_watermark for s in self.streams)

    @property
    def gainmap_index(self) -> Optional[int]:
        indices = [i for i, s in enumerate(self.streams) if s.is_gainmap]
        if not indices:
            return None
        if len(indices) > 1:
            raise InvalidVivoContainerError(
                f"Expected at most one Vivo XDR gainmap stream (3, 1, 1), found {len(indices)}"
            )
        return indices[0]


def has_vivo_footer(trailer: bytes) -> bool:
    """Fast check for a 42-byte cameralbum! footer at EOF."""
    return (
        len(trailer) >= _MIN_TRAILER_LEN
        and trailer[-CAMERALBUM_FOOTER_LEN : -CAMERALBUM_FOOTER_LEN + len(CAMERALBUM_MAGIC)]
        == CAMERALBUM_MAGIC
    )


def parse_vivo_trailer(trailer: bytes) -> Optional[VivoContainer]:
    """Parse a Vivo cameralbum! container trailer.

    Returns None if no cameralbum! signature exists within the last 128 bytes.
    Raises InvalidVivoContainerError if the signature is present but layout/lengths/JSON are corrupt.
    """
    if not trailer:
        return None

    tail = trailer[-128:]
    if CAMERALBUM_MAGIC not in tail:
        return None

    if not has_vivo_footer(trailer):
        raise InvalidVivoContainerError(
            "cameralbum! signature found near EOF but not at the required 42-byte footer offset"
        )

    n = len(trailer)
    footer_start = n - CAMERALBUM_FOOTER_LEN
    footer = trailer[footer_start:]

    # 4-byte big-endian JSON length immediately preceding the 42-byte footer
    json_len_pos = footer_start - 4
    if json_len_pos < STREAMCOUNT_BLOCK_LEN + len(VIVO_JSON_TAG):
        raise InvalidVivoContainerError("Vivo trailer too short for JSON length field")

    json_len = struct.unpack(">I", trailer[json_len_pos:footer_start])[0]
    json_start = json_len_pos - json_len
    vivo_tag_start = json_start - len(VIVO_JSON_TAG)
    if vivo_tag_start < STREAMCOUNT_BLOCK_LEN:
        raise InvalidVivoContainerError(
            f"Invalid Vivo JSON length {json_len}: extends past trailer start"
        )
    if trailer[vivo_tag_start:json_start] != VIVO_JSON_TAG:
        raise InvalidVivoContainerError(
            f"Missing 'vivo' tag before JSON payload at offset {vivo_tag_start}"
        )

    json_raw = trailer[json_start:json_len_pos]
    try:
        json_text = json_raw.decode("utf-8")
        metadata = json.loads(json_text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidVivoContainerError(f"Malformed Vivo JSON metadata: {exc}") from exc

    if not isinstance(metadata, dict):
        raise InvalidVivoContainerError("Vivo JSON metadata must be a JSON object")

    # streamcount block (11B "streamcount" + uint16 big-endian count)
    sc_start = vivo_tag_start - STREAMCOUNT_BLOCK_LEN
    if sc_start < 0 or trailer[sc_start : sc_start + len(STREAMCOUNT_TAG)] != STREAMCOUNT_TAG:
        raise InvalidVivoContainerError(
            f"Missing 'streamcount' tag before Vivo JSON at offset {sc_start}"
        )
    stream_count = struct.unpack(
        ">H", trailer[sc_start + len(STREAMCOUNT_TAG) : vivo_tag_start]
    )[0]

    # streaminfo table: stream_count * 19 bytes ("streaminfo" + >HHBI)
    si_start = sc_start - stream_count * STREAMINFO_ENTRY_LEN
    if si_start < 0:
        raise InvalidVivoContainerError(
            f"Invalid streamcount {stream_count}: streaminfo table extends before trailer start"
        )

    entries: List[Tuple[int, int, int, int]] = []
    for idx in range(stream_count):
        off = si_start + idx * STREAMINFO_ENTRY_LEN
        if trailer[off : off + len(STREAMINFO_TAG)] != STREAMINFO_TAG:
            raise InvalidVivoContainerError(
                f"Missing 'streaminfo' tag for stream #{idx} at offset {off}"
            )
        group, stream_id, fmt, size = struct.unpack(
            ">HHBI", trailer[off + len(STREAMINFO_TAG) : off + STREAMINFO_ENTRY_LEN]
        )
        entries.append((group, stream_id, fmt, size))

    # Forward parse of streamdata blocks from offset 0 through si_start (0 unaccounted bytes)
    pos = 0
    streams: List[VivoStream] = []
    for idx, (group, stream_id, fmt, size) in enumerate(entries):
        if pos + len(STREAMDATA_TAG) > si_start:
            raise InvalidVivoContainerError(
                f"Truncated 'streamdata' tag for stream #{idx} at offset {pos}"
            )
        if trailer[pos : pos + len(STREAMDATA_TAG)] != STREAMDATA_TAG:
            raise InvalidVivoContainerError(
                f"Expected 'streamdata' tag for stream #{idx} at offset {pos}"
            )
        pos += len(STREAMDATA_TAG)
        data_end = pos + size
        if data_end > si_start:
            raise InvalidVivoContainerError(
                f"Stream #{idx} payload ({size} bytes) overflows into streaminfo table"
            )
        stream_bytes = trailer[pos:data_end]
        pos = data_end
        streams.append(
            VivoStream(group=group, stream_id=stream_id, fmt=fmt, data=stream_bytes)
        )

    if pos != si_start:
        raise InvalidVivoContainerError(
            f"Unaccounted bytes in Vivo trailer: stream data ended at {pos}, "
            f"expected streaminfo at {si_start} ({si_start - pos} unaccounted bytes)"
        )

    # Validate gain map stream uniqueness and JPEG SOI
    gm_indices = [i for i, s in enumerate(streams) if s.is_gainmap]
    if len(gm_indices) > 1:
        raise InvalidVivoContainerError(
            f"Duplicate Vivo XDR gainmap stream (3, 1, 1) found ({len(gm_indices)} streams)"
        )
    if len(gm_indices) == 1:
        gm = streams[gm_indices[0]]
        if len(gm.data) < 2 or gm.data[:2] != b"\xff\xd8":
            raise InvalidVivoContainerError(
                "Vivo XDR gainmap stream (3, 1, 1) does not start with JPEG SOI (0xFF 0xD8)"
            )

    return VivoContainer(
        streams=streams,
        json_raw=json_raw,
        metadata=metadata,
        footer=footer,
    )


def serialize_vivo_trailer(container: VivoContainer) -> bytes:
    """Serialize a VivoContainer back to exact Vivo cameralbum! binary layout."""
    if (
        len(container.footer) != CAMERALBUM_FOOTER_LEN
        or not container.footer.startswith(CAMERALBUM_MAGIC)
    ):
        raise InvalidVivoContainerError(
            "VivoContainer footer must be exactly 42 bytes starting with b'cameralbum!'"
        )
    if len(container.streams) > 0xFFFF:
        raise InvalidVivoContainerError(
            f"Too many Vivo streams: {len(container.streams)} exceeds uint16 max"
        )
    if len(container.json_raw) > 0xFFFFFFFF:
        raise InvalidVivoContainerError("Vivo JSON payload exceeds uint32 max")

    parts: List[bytes] = []
    for s in container.streams:
        if not (0 <= s.group <= 0xFFFF) or not (0 <= s.stream_id <= 0xFFFF) or not (0 <= s.fmt <= 0xFF):
            raise InvalidVivoContainerError(
                f"Stream header field out of range: group={s.group}, id={s.stream_id}, fmt={s.fmt}"
            )
        if len(s.data) > 0xFFFFFFFF:
            raise InvalidVivoContainerError("Stream payload exceeds uint32 max")
        parts.append(STREAMDATA_TAG)
        parts.append(s.data)

    for s in container.streams:
        parts.append(STREAMINFO_TAG)
        parts.append(struct.pack(">HHBI", s.group, s.stream_id, s.fmt, len(s.data)))

    parts.append(STREAMCOUNT_TAG)
    parts.append(struct.pack(">H", len(container.streams)))
    parts.append(VIVO_JSON_TAG)
    parts.append(container.json_raw)
    parts.append(struct.pack(">I", len(container.json_raw)))
    parts.append(container.footer)
    return b"".join(parts)


def gainmap_offset_in_trailer(container: VivoContainer) -> int:
    """Return exact byte offset of the gain map JPEG SOI from the start of the trailer."""
    idx = container.gainmap_index
    if idx is None:
        raise InvalidVivoContainerError("Vivo container has no XDR gainmap stream (3, 1, 1)")
    return (
        sum(len(STREAMDATA_TAG) + len(s.data) for s in container.streams[:idx])
        + len(STREAMDATA_TAG)
    )


def reorder_gainmap_first(container: VivoContainer) -> VivoContainer:
    """Return a new VivoContainer with (3, 1, 1) moved to index 0, preserving relative order of others."""
    idx = container.gainmap_index
    if idx is None:
        raise InvalidVivoContainerError("Vivo container has no XDR gainmap stream (3, 1, 1)")
    reordered = [container.streams[idx]] + [
        s for i, s in enumerate(container.streams) if i != idx
    ]
    return VivoContainer(
        streams=reordered,
        json_raw=container.json_raw,
        metadata=dict(container.metadata),
        footer=container.footer,
    )
