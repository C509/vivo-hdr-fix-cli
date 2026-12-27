from __future__ import annotations

import io
import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from .jpeg import (
    MARKER_APP1,
    MARKER_APP2,
    MAX_SEGMENT_PAYLOAD,
    JPEGSegment,
    MetadataOverflowError,
    VivoHDRFixError,
)

XMP_NAMESPACE = b"http://ns.adobe.com/xap/1.0/\x00"  # 29 bytes
ISO_21496_1_URN = b"urn:iso:std:iso:ts:21496:-1\x00"  # 28 bytes
MPF_SIGNATURE = b"MPF\x00"  # 4 bytes
MPF_TIFF_HEADER_BE = b"MM\x00\x2a\x00\x00\x00\x08"  # 8 bytes
MPF_PAYLOAD_LEN = 86
MPF_WIRE_LEN = 90
MPF_TIFF_OFFSET_IN_SEGMENT = 8  # 2 (FF E2) + 2 (length) + 4 ("MPF\x00")

DEFAULT_GAMMA = 1.0
DEFAULT_OFFSET = 1.0 / 64.0  # 0.015625

_NS_X = "adobe:ns:meta/"
_NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_NS_HDRGM = "http://ns.adobe.com/hdr-gain-map/1.0/"
_NS_CONTAINER = "http://ns.google.com/photos/1.0/container/"
_NS_ITEM = "http://ns.google.com/photos/1.0/container/item/"

_CANONICAL_NAMESPACES: Dict[str, str] = {
    "x": _NS_X,
    "rdf": _NS_RDF,
    "hdrgm": _NS_HDRGM,
    "Container": _NS_CONTAINER,
    "Item": _NS_ITEM,
}

for _pfx, _uri in _CANONICAL_NAMESPACES.items():
    ET.register_namespace(_pfx, _uri)

_XPACKET_HEADER = '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
_XPACKET_FOOTER = '\n<?xpacket end="w"?>'


class InvalidHDRParameterError(VivoHDRFixError):
    """Raised when HDR gain map parameters violate mathematical or spec bounds."""


class InvalidHDRMetadataError(VivoHDRFixError):
    """Raised when ISO 21496-1, MPF, or GContainer/hdrgm metadata is malformed."""


class MalformedXMPError(VivoHDRFixError):
    """Raised when existing XMP XML cannot be safely parsed."""


def _check_finite_number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidHDRParameterError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise InvalidHDRParameterError(f"{name} must be finite, got {value!r}")
    return fval


def _check_nonneg_int(name: str, value: int, *, minimum: int = 0, maximum: int = 0xFFFFFFFF) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidHDRParameterError(f"{name} must be an integer, got {value!r}")
    if value < minimum or value > maximum:
        raise InvalidHDRParameterError(
            f"{name} must be in [{minimum}, {maximum}], got {value}"
        )
    return value


@dataclass(frozen=True)
class GainMapParams:
    max_gain: float
    gamma: float = DEFAULT_GAMMA
    offset_sdr: float = DEFAULT_OFFSET
    offset_hdr: float = DEFAULT_OFFSET
    min_gain: float = 1.0
    use_base_colour_space: bool = True

    def validate(self) -> None:
        max_gain = _check_finite_number("max_gain", self.max_gain)
        min_gain = _check_finite_number("min_gain", self.min_gain)
        gamma = _check_finite_number("gamma", self.gamma)
        offset_sdr = _check_finite_number("offset_sdr", self.offset_sdr)
        offset_hdr = _check_finite_number("offset_hdr", self.offset_hdr)

        if not isinstance(self.use_base_colour_space, bool):
            raise InvalidHDRParameterError("use_base_colour_space must be a bool")
        if not (1.0 < max_gain <= 10000.0):
            raise InvalidHDRParameterError(
                f"max_gain must be in (1.0, 10000.0], got {max_gain}"
            )
        if not (0.0 < min_gain <= max_gain):
            raise InvalidHDRParameterError(
                f"min_gain must be in (0.0, max_gain={max_gain}], got {min_gain}"
            )
        if not (1e-4 <= gamma <= 100.0):
            raise InvalidHDRParameterError(
                f"gamma must be in [1e-4, 100.0], got {gamma}"
            )
        if not (0.0 <= offset_sdr <= 10.0):
            raise InvalidHDRParameterError(
                f"offset_sdr must be in [0.0, 10.0], got {offset_sdr}"
            )
        if not (0.0 <= offset_hdr <= 10.0):
            raise InvalidHDRParameterError(
                f"offset_hdr must be in [0.0, 10.0], got {offset_hdr}"
            )


@dataclass(frozen=True)
class ISO21496Metadata:
    min_version: int
    writer_version: int
    is_version_only: bool
    flags: Optional[int] = None
    is_multichannel: Optional[bool] = None
    use_base_colour_space: Optional[bool] = None
    base_hdr_headroom: Optional[float] = None
    alternate_hdr_headroom: Optional[float] = None
    gain_map_min: Optional[Tuple[float, ...]] = None
    gain_map_max: Optional[Tuple[float, ...]] = None
    gamma: Optional[Tuple[float, ...]] = None
    base_offset: Optional[Tuple[float, ...]] = None
    alternate_offset: Optional[Tuple[float, ...]] = None


@dataclass(frozen=True)
class MPEntry:
    attributes: int
    size: int
    offset: int
    dependent_image1: int = 0
    dependent_image2: int = 0


@dataclass(frozen=True)
class MPFData:
    version: bytes
    entries: Tuple[MPEntry, ...]
    byte_order: str


@dataclass(frozen=True)
class GContainerItem:
    semantic: str
    mime: str
    length: Optional[int] = None
    padding: int = 0


@dataclass(frozen=True)
class PrimaryXMPInfo:
    has_hdrgm_version: bool
    hdrgm_version: Optional[str]
    items: Tuple[GContainerItem, ...]


@dataclass(frozen=True)
class GainMapXMPInfo:
    version: Optional[str]
    gain_map_min: Optional[float]
    gain_map_max: Optional[float]
    gamma: Optional[float]
    offset_sdr: Optional[float]
    offset_hdr: Optional[float]
    hdr_capacity_min: Optional[float]
    hdr_capacity_max: Optional[float]
    base_rendition_is_hdr: Optional[bool]


# ---------------------------------------------------------------------------
# Rational quantization helpers
# ---------------------------------------------------------------------------


def float_to_urational(
    value: float, max_den: int = 1_000_000, *, allow_zero: bool = True
) -> Tuple[int, int]:
    """Quantize a non-negative float to an unsigned 32-bit rational (num, den)."""
    val = _check_finite_number("value", value)
    if isinstance(max_den, bool) or not isinstance(max_den, int) or max_den < 1:
        raise InvalidHDRParameterError(f"max_den must be a positive int, got {max_den!r}")
    if allow_zero:
        if val < 0.0:
            raise InvalidHDRParameterError(f"Unsigned rational cannot be negative: {val}")
    else:
        if val <= 0.0:
            raise InvalidHDRParameterError(f"Unsigned rational must be strictly > 0: {val}")

    if val == 0.0:
        return (0, 1)

    frac = Fraction(val).limit_denominator(max_den)
    if not allow_zero and frac.numerator == 0:
        raise InvalidHDRParameterError(
            f"Value {val} underflows to 0 with max_den={max_den}"
        )
    if not (0 <= frac.numerator <= 0xFFFFFFFF) or not (1 <= frac.denominator <= 0xFFFFFFFF):
        raise InvalidHDRParameterError(
            f"Rational {frac.numerator}/{frac.denominator} out of uint32 bounds"
        )
    return (frac.numerator, frac.denominator)


def float_to_srational(value: float, max_den: int = 1_000_000) -> Tuple[int, int]:
    """Quantize a finite float to a signed 32-bit rational (num, den)."""
    val = _check_finite_number("value", value)
    if isinstance(max_den, bool) or not isinstance(max_den, int) or max_den < 1:
        raise InvalidHDRParameterError(f"max_den must be a positive int, got {max_den!r}")
    if val == 0.0:
        return (0, 1)

    frac = Fraction(val).limit_denominator(max_den)
    if not (-0x80000000 <= frac.numerator <= 0x7FFFFFFF) or not (
        1 <= frac.denominator <= 0xFFFFFFFF
    ):
        raise InvalidHDRParameterError(
            f"Signed rational {frac.numerator}/{frac.denominator} out of int32/uint32 bounds"
        )
    return (frac.numerator, frac.denominator)


# ---------------------------------------------------------------------------
# ISO/TS 21496-1 APP2
# ---------------------------------------------------------------------------


def is_iso21496_segment(seg: JPEGSegment) -> bool:
    return (
        not seg.standalone
        and seg.marker == MARKER_APP2
        and seg.payload.startswith(ISO_21496_1_URN)
    )


def build_iso21496_primary_segment() -> JPEGSegment:
    """Build 32-byte primary ISO/TS 21496-1 version-only APP2 segment."""
    payload = ISO_21496_1_URN + struct.pack(">HH", 0, 0)
    return JPEGSegment(marker=MARKER_APP2, payload=payload)


def build_iso21496_gainmap_segment(params: GainMapParams) -> JPEGSegment:
    """Build 89-byte single-channel ISO/TS 21496-1 gain map APP2 segment."""
    params.validate()
    flags = 0x40 if params.use_base_colour_space else 0x00
    base_hr = (0, 1)
    alt_hr = float_to_urational(math.log2(params.max_gain), allow_zero=False)
    gm_min = float_to_srational(math.log2(params.min_gain))
    gm_max = float_to_srational(math.log2(params.max_gain))
    gamma_rat = float_to_urational(params.gamma, allow_zero=False)
    base_off = float_to_srational(params.offset_sdr)
    alt_off = float_to_srational(params.offset_hdr)

    body = struct.pack(
        ">HHBIIIIiIiIIIiIiI",
        0,  # minimum_version
        0,  # writer_version
        flags,
        base_hr[0],
        base_hr[1],
        alt_hr[0],
        alt_hr[1],
        gm_min[0],
        gm_min[1],
        gm_max[0],
        gm_max[1],
        gamma_rat[0],
        gamma_rat[1],
        base_off[0],
        base_off[1],
        alt_off[0],
        alt_off[1],
    )
    payload = ISO_21496_1_URN + body
    return JPEGSegment(marker=MARKER_APP2, payload=payload)


def parse_iso21496_payload(payload: bytes) -> ISO21496Metadata:
    """Parse an ISO/TS 21496-1 APP2 payload (32B version-only, 89B 1-ch, or 169B 3-ch)."""
    if not payload.startswith(ISO_21496_1_URN):
        raise InvalidHDRMetadataError("Payload does not start with ISO 21496-1 URN")
    body = payload[len(ISO_21496_1_URN) :]

    if len(body) == 4:
        min_ver, writer_ver = struct.unpack(">HH", body)
        return ISO21496Metadata(
            min_version=min_ver,
            writer_version=writer_ver,
            is_version_only=True,
        )

    if len(body) < 21:
        raise InvalidHDRMetadataError(
            f"ISO 21496-1 body too short ({len(body)} bytes)"
        )

    min_ver, writer_ver, flags = struct.unpack(">HHB", body[:5])
    is_multichannel = bool(flags & 0x80)
    use_base_colour_space = bool(flags & 0x40)
    channel_count = 3 if is_multichannel else 1
    expected_len = 5 + 16 + channel_count * 40
    if len(body) != expected_len:
        raise InvalidHDRMetadataError(
            f"ISO 21496-1 body length mismatch: got {len(body)}, expected {expected_len} "
            f"for {channel_count}-channel payload"
        )

    base_n, base_d, alt_n, alt_d = struct.unpack(">IIII", body[5:21])
    if base_d == 0 or alt_d == 0:
        raise InvalidHDRMetadataError("Zero denominator in ISO 21496-1 headroom rational")

    gm_mins: List[float] = []
    gm_maxs: List[float] = []
    gammas: List[float] = []
    base_offs: List[float] = []
    alt_offs: List[float] = []

    for ch in range(channel_count):
        off = 21 + ch * 40
        mn_n, mn_d, mx_n, mx_d, g_n, g_d, bo_n, bo_d, ao_n, ao_d = struct.unpack(
            ">iIiIIIiIiI", body[off : off + 40]
        )
        if 0 in (mn_d, mx_d, g_d, bo_d, ao_d):
            raise InvalidHDRMetadataError(
                f"Zero denominator in ISO 21496-1 channel {ch} rational"
            )
        if g_n == 0:
            raise InvalidHDRMetadataError(
                f"ISO 21496-1 channel {ch} gamma numerator must be > 0"
            )
        gm_mins.append(mn_n / mn_d)
        gm_maxs.append(mx_n / mx_d)
        gammas.append(g_n / g_d)
        base_offs.append(bo_n / bo_d)
        alt_offs.append(ao_n / ao_d)

    return ISO21496Metadata(
        min_version=min_ver,
        writer_version=writer_ver,
        is_version_only=False,
        flags=flags,
        is_multichannel=is_multichannel,
        use_base_colour_space=use_base_colour_space,
        base_hdr_headroom=base_n / base_d,
        alternate_hdr_headroom=alt_n / alt_d,
        gain_map_min=tuple(gm_mins),
        gain_map_max=tuple(gm_maxs),
        gamma=tuple(gammas),
        base_offset=tuple(base_offs),
        alternate_offset=tuple(alt_offs),
    )


# ---------------------------------------------------------------------------
# MPF APP2 (CIPA DC-007)
# ---------------------------------------------------------------------------


def is_mpf_segment(seg: JPEGSegment) -> bool:
    return (
        not seg.standalone
        and seg.marker == MARKER_APP2
        and seg.payload.startswith(MPF_SIGNATURE)
    )


def build_mpf_segment(
    primary_size: int, secondary_size: int, secondary_offset: int
) -> JPEGSegment:
    """Build fixed 86-byte MPF APP2 payload (90 bytes on wire) for 2 images."""
    p_size = _check_nonneg_int("primary_size", primary_size)
    s_size = _check_nonneg_int("secondary_size", secondary_size)
    s_off = _check_nonneg_int("secondary_offset", secondary_offset)

    # TIFF header (8B) + IFD count (2B) + 3 IFD entries (36B) + next IFD (4B) = 50 bytes
    ifd = bytearray()
    ifd += MPF_TIFF_HEADER_BE
    ifd += struct.pack(">H", 3)  # 3 IFD entries
    ifd += struct.pack(">HHI4s", 0xB000, 7, 4, b"0100")  # MPFVersion
    ifd += struct.pack(">HHII", 0xB001, 4, 1, 2)  # NumberOfImages = 2
    ifd += struct.pack(">HHII", 0xB002, 7, 32, 50)  # MPEntry offset = 50
    ifd += struct.pack(">I", 0)  # Next IFD = 0
    # Entry 0: Baseline MP Primary Image (0x00030000), offset MUST be 0
    ifd += struct.pack(">IIIHH", 0x00030000, p_size, 0, 0, 0)
    # Entry 1: Gain Map secondary image (Undefined MP type 0x00000000)
    ifd += struct.pack(">IIIHH", 0x00000000, s_size, s_off, 0, 0)

    payload = MPF_SIGNATURE + bytes(ifd)
    assert len(payload) == MPF_PAYLOAD_LEN
    return JPEGSegment(marker=MARKER_APP2, payload=payload)


def parse_mpf_payload(payload: bytes) -> MPFData:
    """Parse a CIPA DC-007 MPF APP2 payload (supports big-endian MM and little-endian II)."""
    if not payload.startswith(MPF_SIGNATURE):
        raise InvalidHDRMetadataError("Payload does not start with MPF signature")
    tiff = payload[len(MPF_SIGNATURE) :]
    if len(tiff) < 8:
        raise InvalidHDRMetadataError("MPF TIFF header truncated")

    order_bytes = tiff[:2]
    if order_bytes == b"MM":
        endian = ">"
        byte_order = "MM"
    elif order_bytes == b"II":
        endian = "<"
        byte_order = "II"
    else:
        raise InvalidHDRMetadataError(f"Invalid MPF TIFF byte order: {order_bytes!r}")

    magic, ifd_offset = struct.unpack(endian + "HI", tiff[2:8])
    if magic != 0x002A:
        raise InvalidHDRMetadataError(f"Invalid MPF TIFF magic: 0x{magic:04X}")
    if ifd_offset + 2 > len(tiff):
        raise InvalidHDRMetadataError("MPF IFD offset out of bounds")

    entry_count = struct.unpack(endian + "H", tiff[ifd_offset : ifd_offset + 2])[0]
    ifd_end = ifd_offset + 2 + entry_count * 12
    if ifd_end > len(tiff):
        raise InvalidHDRMetadataError("MPF IFD entries extend past payload end")

    version: Optional[bytes] = None
    num_images: Optional[int] = None
    mp_entry_count: Optional[int] = None
    mp_entry_offset: Optional[int] = None

    for i in range(entry_count):
        pos = ifd_offset + 2 + i * 12
        tag, field_type, count = struct.unpack(endian + "HHI", tiff[pos : pos + 8])
        val_raw = tiff[pos + 8 : pos + 12]
        if tag == 0xB000:
            if count != 4:
                raise InvalidHDRMetadataError(f"Invalid MPFVersion count: {count}")
            version = val_raw
        elif tag == 0xB001:
            if count != 1 or field_type != 4:
                raise InvalidHDRMetadataError(
                    f"Invalid NumberOfImages tag: type={field_type}, count={count}"
                )
            num_images = struct.unpack(endian + "I", val_raw)[0]
        elif tag == 0xB002:
            mp_entry_count = count
            mp_entry_offset = struct.unpack(endian + "I", val_raw)[0]

    if version is None:
        raise InvalidHDRMetadataError("Missing MPFVersion (0xB000) tag")
    if num_images is None or num_images < 1:
        raise InvalidHDRMetadataError(f"Missing or invalid NumberOfImages (0xB001): {num_images}")
    if mp_entry_count is None or mp_entry_offset is None:
        raise InvalidHDRMetadataError("Missing MPEntry (0xB002) tag")
    if mp_entry_count != num_images * 16:
        raise InvalidHDRMetadataError(
            f"MPEntry byte count ({mp_entry_count}) != NumberOfImages * 16 ({num_images * 16})"
        )
    if mp_entry_offset + mp_entry_count > len(tiff):
        raise InvalidHDRMetadataError("MPEntry table extends past MPF payload end")

    entries: List[MPEntry] = []
    for i in range(num_images):
        off = mp_entry_offset + i * 16
        attrs, size, img_offset, dep1, dep2 = struct.unpack(
            endian + "IIIHH", tiff[off : off + 16]
        )
        entries.append(
            MPEntry(
                attributes=attrs,
                size=size,
                offset=img_offset,
                dependent_image1=dep1,
                dependent_image2=dep2,
            )
        )

    return MPFData(version=version, entries=tuple(entries), byte_order=byte_order)


# ---------------------------------------------------------------------------
# XMP APP1 (GContainer + hdrgm)
# ---------------------------------------------------------------------------


def is_standard_xmp_segment(seg: JPEGSegment) -> bool:
    return (
        not seg.standalone
        and seg.marker == MARKER_APP1
        and seg.payload.startswith(XMP_NAMESPACE)
    )


def _format_xmp_float(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    formatted = f"{val:.8f}".rstrip("0").rstrip(".")
    if formatted in ("-0", ""):
        return "0"
    return formatted


def _parse_xmp_root(payload: bytes) -> Tuple[ET.Element, ET.Element]:
    """Parse standard XMP payload into (root_xmpmeta, rdf_element).

    Registers discovered non-canonical XML namespaces so unrelated user XMP prefixes
    are preserved across round-trips. Raises MalformedXMPError on any syntax issue.
    """
    if not payload.startswith(XMP_NAMESPACE):
        raise MalformedXMPError("XMP payload missing standard Adobe XMP namespace prefix")

    raw_xml = payload[len(XMP_NAMESPACE) :].rstrip(b"\x00")
    try:
        xml_text = raw_xml.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise MalformedXMPError(f"XMP payload is not valid UTF-8: {exc}") from exc

    if not xml_text:
        raise MalformedXMPError("XMP payload is empty")

    xml_bytes = xml_text.encode("utf-8")
    try:
        for _event, (prefix, uri) in ET.iterparse(
            io.BytesIO(xml_bytes), events=("start-ns",)
        ):
            if prefix and uri not in _CANONICAL_NAMESPACES.values():
                if prefix not in _CANONICAL_NAMESPACES:
                    ET.register_namespace(prefix, uri)
        parsed = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise MalformedXMPError(f"Unparseable XMP XML: {exc}") from exc

    rdf_tag = f"{{{_NS_RDF}}}RDF"
    xmpmeta_tag = f"{{{_NS_X}}}xmpmeta"

    if parsed.tag == xmpmeta_tag:
        rdf_elem = parsed.find(rdf_tag)
        if rdf_elem is None:
            raise MalformedXMPError("XMP <x:xmpmeta> missing <rdf:RDF> child")
        return parsed, rdf_elem

    if parsed.tag == rdf_tag:
        wrapper = ET.Element(xmpmeta_tag, {f"{{{_NS_X}}}xmptk": "vivo-hdr-fix"})
        wrapper.append(parsed)
        return wrapper, parsed

    raise MalformedXMPError(
        f"Unexpected XMP root element {parsed.tag!r}; expected x:xmpmeta or rdf:RDF"
    )


def _strip_whitespace_formatting(elem: ET.Element) -> None:
    if len(elem) > 0 and elem.text is not None and elem.text.strip() == "":
        elem.text = None
    for child in elem:
        _strip_whitespace_formatting(child)
        if child.tail is not None and child.tail.strip() == "":
            child.tail = None


def _serialize_xmp_payload(root: ET.Element) -> bytes:
    _strip_whitespace_formatting(root)
    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    full_xml = (_XPACKET_HEADER + xml_body + _XPACKET_FOOTER).encode("utf-8")
    payload = XMP_NAMESPACE + full_xml
    if len(payload) > MAX_SEGMENT_PAYLOAD:
        raise MetadataOverflowError(
            f"XMP APP1 payload ({len(payload)} bytes) exceeds maximum {MAX_SEGMENT_PAYLOAD} bytes"
        )
    return payload


def _new_empty_xmp_tree() -> Tuple[ET.Element, ET.Element]:
    root = ET.Element(
        f"{{{_NS_X}}}xmpmeta",
        {f"{{{_NS_X}}}xmptk": "vivo-hdr-fix"},
    )
    rdf = ET.SubElement(root, f"{{{_NS_RDF}}}RDF")
    return root, rdf


def _description_is_empty(desc: ET.Element) -> bool:
    if len(desc) > 0:
        return False
    if desc.text is not None and desc.text.strip():
        return False
    about_key = f"{{{_NS_RDF}}}about"
    for attr_key, attr_val in desc.attrib.items():
        if attr_key == about_key and attr_val == "":
            continue
        return False
    return True


def _strip_hdr_from_rdf(
    rdf: ET.Element, *, strip_container: bool, strip_hdrgm: bool
) -> None:
    desc_tag = f"{{{_NS_RDF}}}Description"
    container_prefix = f"{{{_NS_CONTAINER}}}"
    item_prefix = f"{{{_NS_ITEM}}}"
    hdrgm_prefix = f"{{{_NS_HDRGM}}}"

    to_remove_descs: List[ET.Element] = []
    for desc in list(rdf):
        if desc.tag != desc_tag:
            continue

        if strip_container:
            for key in list(desc.attrib.keys()):
                if key.startswith(container_prefix) or key.startswith(item_prefix):
                    del desc.attrib[key]
            for child in list(desc):
                if child.tag.startswith(container_prefix) or child.tag.startswith(item_prefix):
                    desc.remove(child)

        if strip_hdrgm:
            for key in list(desc.attrib.keys()):
                if key.startswith(hdrgm_prefix):
                    del desc.attrib[key]
            for child in list(desc):
                if child.tag.startswith(hdrgm_prefix):
                    desc.remove(child)

        if _description_is_empty(desc):
            to_remove_descs.append(desc)

    for desc in to_remove_descs:
        rdf.remove(desc)


def _get_or_create_description(rdf: ET.Element) -> ET.Element:
    desc_tag = f"{{{_NS_RDF}}}Description"
    existing = rdf.find(desc_tag)
    if existing is not None:
        return existing
    return ET.SubElement(rdf, desc_tag, {f"{{{_NS_RDF}}}about": ""})


def strip_hdr_from_xmp_payload(
    payload: bytes, *, strip_container: bool, strip_hdrgm: bool
) -> Optional[bytes]:
    """Strip HDR GContainer and/or hdrgm nodes from an XMP APP1 payload.

    Returns None if no non-HDR user metadata remains; otherwise returns the cleaned payload.
    Raises MalformedXMPError if the payload is not valid XMP XML.
    """
    root, rdf = _parse_xmp_root(payload)
    _strip_hdr_from_rdf(rdf, strip_container=strip_container, strip_hdrgm=strip_hdrgm)
    if len(rdf) == 0:
        return None
    return _serialize_xmp_payload(root)


def build_primary_xmp_segment(
    primary_padding: int,
    gainmap_length: int,
    gainmap_padding: int,
    existing_xmp_payload: Optional[bytes] = None,
) -> JPEGSegment:
    """Build or merge Primary Ultra HDR XMP APP1 segment (hdrgm:Version + Container:Directory)."""
    p_pad = _check_nonneg_int("primary_padding", primary_padding)
    gm_len = _check_nonneg_int("gainmap_length", gainmap_length, minimum=1)
    gm_pad = _check_nonneg_int("gainmap_padding", gainmap_padding)

    if existing_xmp_payload is not None:
        root, rdf = _parse_xmp_root(existing_xmp_payload)
        _strip_hdr_from_rdf(rdf, strip_container=True, strip_hdrgm=True)
    else:
        root, rdf = _new_empty_xmp_tree()

    desc = _get_or_create_description(rdf)
    desc.set(f"{{{_NS_HDRGM}}}Version", "1.0")

    directory = ET.SubElement(desc, f"{{{_NS_CONTAINER}}}Directory")
    seq = ET.SubElement(directory, f"{{{_NS_RDF}}}Seq")

    # Primary item
    li_primary = ET.SubElement(seq, f"{{{_NS_RDF}}}li", {f"{{{_NS_RDF}}}parseType": "Resource"})
    primary_attrs: Dict[str, str] = {
        f"{{{_NS_ITEM}}}Semantic": "Primary",
        f"{{{_NS_ITEM}}}Mime": "image/jpeg",
    }
    if p_pad > 0:
        primary_attrs[f"{{{_NS_ITEM}}}Padding"] = str(p_pad)
    ET.SubElement(li_primary, f"{{{_NS_CONTAINER}}}Item", primary_attrs)

    # GainMap item
    li_gm = ET.SubElement(seq, f"{{{_NS_RDF}}}li", {f"{{{_NS_RDF}}}parseType": "Resource"})
    gm_attrs: Dict[str, str] = {
        f"{{{_NS_ITEM}}}Semantic": "GainMap",
        f"{{{_NS_ITEM}}}Mime": "image/jpeg",
        f"{{{_NS_ITEM}}}Length": str(gm_len),
    }
    if gm_pad > 0:
        gm_attrs[f"{{{_NS_ITEM}}}Padding"] = str(gm_pad)
    ET.SubElement(li_gm, f"{{{_NS_CONTAINER}}}Item", gm_attrs)

    payload = _serialize_xmp_payload(root)
    return JPEGSegment(marker=MARKER_APP1, payload=payload)


def build_gainmap_xmp_segment(
    params: GainMapParams,
    existing_xmp_payload: Optional[bytes] = None,
) -> JPEGSegment:
    """Build or merge Gain Map Ultra HDR XMP APP1 segment (hdrgm:* properties)."""
    params.validate()

    if existing_xmp_payload is not None:
        root, rdf = _parse_xmp_root(existing_xmp_payload)
        _strip_hdr_from_rdf(rdf, strip_container=False, strip_hdrgm=True)
    else:
        root, rdf = _new_empty_xmp_tree()

    desc = _get_or_create_description(rdf)
    log2_min = math.log2(params.min_gain)
    log2_max = math.log2(params.max_gain)

    desc.set(f"{{{_NS_HDRGM}}}Version", "1.0")
    desc.set(f"{{{_NS_HDRGM}}}GainMapMin", _format_xmp_float(log2_min))
    desc.set(f"{{{_NS_HDRGM}}}GainMapMax", _format_xmp_float(log2_max))
    desc.set(f"{{{_NS_HDRGM}}}Gamma", _format_xmp_float(params.gamma))
    desc.set(f"{{{_NS_HDRGM}}}OffsetSDR", _format_xmp_float(params.offset_sdr))
    desc.set(f"{{{_NS_HDRGM}}}OffsetHDR", _format_xmp_float(params.offset_hdr))
    desc.set(f"{{{_NS_HDRGM}}}HDRCapacityMin", _format_xmp_float(0.0))
    desc.set(f"{{{_NS_HDRGM}}}HDRCapacityMax", _format_xmp_float(log2_max))
    desc.set(f"{{{_NS_HDRGM}}}BaseRenditionIsHDR", "False")

    payload = _serialize_xmp_payload(root)
    return JPEGSegment(marker=MARKER_APP1, payload=payload)


def _get_xmp_prop(elem: ET.Element, ns: str, local: str) -> Optional[str]:
    key = f"{{{ns}}}{local}"
    if key in elem.attrib:
        return elem.attrib[key]
    child = elem.find(key)
    if child is not None:
        if child.text is not None and child.text.strip():
            return child.text.strip()
        # Handle rdf:Seq single-element lists occasionally written by XMP encoders
        seq = child.find(f"{{{_NS_RDF}}}Seq")
        if seq is not None:
            li = seq.find(f"{{{_NS_RDF}}}li")
            if li is not None and li.text is not None and li.text.strip():
                return li.text.strip()
    return None


def _parse_xmp_int(name: str, raw: Optional[str], *, default: Optional[int] = None) -> Optional[int]:
    if raw is None:
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise InvalidHDRMetadataError(f"Invalid integer for XMP {name}: {raw!r}") from exc
    if val < 0:
        raise InvalidHDRMetadataError(f"Negative value for XMP {name}: {val}")
    return val


def _parse_xmp_float(name: str, raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise InvalidHDRMetadataError(f"Invalid float for XMP {name}: {raw!r}") from exc
    if not math.isfinite(val):
        raise InvalidHDRMetadataError(f"Non-finite float for XMP {name}: {raw!r}")
    return val


def _parse_xmp_bool(name: str, raw: Optional[str]) -> Optional[bool]:
    if raw is None:
        return None
    low = raw.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    raise InvalidHDRMetadataError(f"Invalid boolean for XMP {name}: {raw!r}")


def parse_primary_xmp_payload(payload: bytes) -> Optional[PrimaryXMPInfo]:
    """Parse Primary XMP APP1 payload for hdrgm:Version and Container:Directory items."""
    if not payload.startswith(XMP_NAMESPACE):
        return None
    _root, rdf = _parse_xmp_root(payload)

    hdrgm_version: Optional[str] = None
    items: List[GContainerItem] = []

    for desc in rdf.findall(f"{{{_NS_RDF}}}Description"):
        ver = _get_xmp_prop(desc, _NS_HDRGM, "Version")
        if ver is not None:
            hdrgm_version = ver

        directory = desc.find(f"{{{_NS_CONTAINER}}}Directory")
        if directory is None:
            continue
        seq = directory.find(f"{{{_NS_RDF}}}Seq")
        if seq is None:
            raise InvalidHDRMetadataError("Container:Directory missing rdf:Seq")
        for li in seq.findall(f"{{{_NS_RDF}}}li"):
            item_elem = li.find(f"{{{_NS_CONTAINER}}}Item")
            target = item_elem if item_elem is not None else li
            semantic = _get_xmp_prop(target, _NS_ITEM, "Semantic")
            mime = _get_xmp_prop(target, _NS_ITEM, "Mime")
            if semantic is None or mime is None:
                raise InvalidHDRMetadataError(
                    "GContainer Item missing required Item:Semantic or Item:Mime"
                )
            length = _parse_xmp_int("Item:Length", _get_xmp_prop(target, _NS_ITEM, "Length"))
            padding = _parse_xmp_int(
                "Item:Padding", _get_xmp_prop(target, _NS_ITEM, "Padding"), default=0
            )
            assert padding is not None
            items.append(
                GContainerItem(
                    semantic=semantic,
                    mime=mime,
                    length=length,
                    padding=padding,
                )
            )

    if hdrgm_version is None and not items:
        return None

    return PrimaryXMPInfo(
        has_hdrgm_version=hdrgm_version is not None,
        hdrgm_version=hdrgm_version,
        items=tuple(items),
    )


def parse_gainmap_xmp_payload(payload: bytes) -> Optional[GainMapXMPInfo]:
    """Parse Gain Map XMP APP1 payload for hdrgm:* properties."""
    if not payload.startswith(XMP_NAMESPACE):
        return None
    _root, rdf = _parse_xmp_root(payload)

    version: Optional[str] = None
    gain_map_min: Optional[float] = None
    gain_map_max: Optional[float] = None
    gamma: Optional[float] = None
    offset_sdr: Optional[float] = None
    offset_hdr: Optional[float] = None
    hdr_capacity_min: Optional[float] = None
    hdr_capacity_max: Optional[float] = None
    base_rendition_is_hdr: Optional[bool] = None

    for desc in rdf.findall(f"{{{_NS_RDF}}}Description"):
        v = _get_xmp_prop(desc, _NS_HDRGM, "Version")
        if v is not None:
            version = v
        v_min = _parse_xmp_float("hdrgm:GainMapMin", _get_xmp_prop(desc, _NS_HDRGM, "GainMapMin"))
        if v_min is not None:
            gain_map_min = v_min
        v_max = _parse_xmp_float("hdrgm:GainMapMax", _get_xmp_prop(desc, _NS_HDRGM, "GainMapMax"))
        if v_max is not None:
            gain_map_max = v_max
        v_gam = _parse_xmp_float("hdrgm:Gamma", _get_xmp_prop(desc, _NS_HDRGM, "Gamma"))
        if v_gam is not None:
            gamma = v_gam
        v_osdr = _parse_xmp_float("hdrgm:OffsetSDR", _get_xmp_prop(desc, _NS_HDRGM, "OffsetSDR"))
        if v_osdr is not None:
            offset_sdr = v_osdr
        v_ohdr = _parse_xmp_float("hdrgm:OffsetHDR", _get_xmp_prop(desc, _NS_HDRGM, "OffsetHDR"))
        if v_ohdr is not None:
            offset_hdr = v_ohdr
        v_cmin = _parse_xmp_float(
            "hdrgm:HDRCapacityMin", _get_xmp_prop(desc, _NS_HDRGM, "HDRCapacityMin")
        )
        if v_cmin is not None:
            hdr_capacity_min = v_cmin
        v_cmax = _parse_xmp_float(
            "hdrgm:HDRCapacityMax", _get_xmp_prop(desc, _NS_HDRGM, "HDRCapacityMax")
        )
        if v_cmax is not None:
            hdr_capacity_max = v_cmax
        v_base = _parse_xmp_bool(
            "hdrgm:BaseRenditionIsHDR",
            _get_xmp_prop(desc, _NS_HDRGM, "BaseRenditionIsHDR"),
        )
        if v_base is not None:
            base_rendition_is_hdr = v_base

    if all(
        x is None
        for x in (
            version,
            gain_map_min,
            gain_map_max,
            gamma,
            offset_sdr,
            offset_hdr,
            hdr_capacity_min,
            hdr_capacity_max,
            base_rendition_is_hdr,
        )
    ):
        return None

    return GainMapXMPInfo(
        version=version,
        gain_map_min=gain_map_min,
        gain_map_max=gain_map_max,
        gamma=gamma,
        offset_sdr=offset_sdr,
        offset_hdr=offset_hdr,
        hdr_capacity_min=hdr_capacity_min,
        hdr_capacity_max=hdr_capacity_max,
        base_rendition_is_hdr=base_rendition_is_hdr,
    )
