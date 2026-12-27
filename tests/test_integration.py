"""Integration test suite for vivo_hdr_fix on real Vivo X100 Ultra XDR photos.

Pure Python 3.9+ stdlib only (zero external dependencies).
NEVER modifies the 3 original files in the configured private sample directory; all conversions run
strictly inside tempfile.TemporaryDirectory() and original SHA-256 digests are
verified unchanged before and after the suite.
"""
from __future__ import annotations

import contextlib
import ctypes
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple

from vivo_hdr_fix import cli
from vivo_hdr_fix.converter import (
    ConvertMode,
    ConvertOptions,
    ConvertStatus,
    convert_bytes,
    convert_file,
    inspect_file,
    verify_bytes,
    verify_file,
)
from vivo_hdr_fix.hdr_meta import (
    MPF_TIFF_OFFSET_IN_SEGMENT,
    is_iso21496_segment,
    is_mpf_segment,
    is_standard_xmp_segment,
    parse_gainmap_xmp_payload,
    parse_iso21496_payload,
    parse_mpf_payload,
    parse_primary_xmp_payload,
)
from vivo_hdr_fix.jpeg import (
    extract_pixel_fingerprint,
    parse_jpeg,
    segment_offsets,
)
from vivo_hdr_fix.vivo import (
    gainmap_offset_in_trailer,
    has_vivo_footer,
    parse_vivo_trailer,
    serialize_vivo_trailer,
)


SAMPLE_ROOT = Path(os.environ.get("VIVO_HDR_FIX_SAMPLES_DIR", str(Path(__file__).resolve().parent / "local_samples")))

REAL_SAMPLES: Tuple[Tuple[str, bool], ...] = (
    ("sample_no_watermark.jpg", False),          # gainmap only (no watermark)
    ("sample_watermark_1.jpg", True),  # watermark streams + gainmap
    ("sample_watermark_2.jpg", True),  # watermark streams + gainmap
)

ALL_MODES: Tuple[ConvertMode, ...] = (
    ConvertMode.DUAL,
    ConvertMode.DUAL_REORDERED,
    ConvertMode.CLEAN,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _probe_macos_imageio_hdr(jpeg_bytes: bytes) -> Optional[Dict[str, object]]:
    """Decode JPEG bytes with macOS native ImageIO (kCGImageSourceDecodeToHDR) via ctypes.

    Returns a dict with:
      - has_iso_gainmap: bool
      - bits_per_component: int
      - color_space_name: Optional[str]
      - content_headroom: float
    Or returns None if not running on macOS or if HDR ImageIO APIs are unavailable.
    """
    if sys.platform != "darwin":
        return None
    try:
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        iio = ctypes.CDLL("/System/Library/Frameworks/ImageIO.framework/ImageIO")
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    except OSError:
        return None

    required_iio = (
        "CGImageSourceCreateWithData",
        "CGImageSourceCreateImageAtIndex",
        "CGImageSourceCopyProperties",
        "kCGImageSourceDecodeRequest",
        "kCGImageSourceDecodeToHDR",
    )
    required_cg = (
        "CGImageGetBitsPerComponent",
        "CGImageGetColorSpace",
        "CGColorSpaceGetName",
        "CGImageGetContentHeadroom",
        "CGImageRelease",
    )
    if not all(hasattr(iio, s) for s in required_iio) or not all(hasattr(cg, s) for s in required_cg):
        return None

    cf.CFDataCreate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long]
    cf.CFDataCreate.restype = ctypes.c_void_p
    cf.CFDictionaryCreate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_long,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    cf.CFDictionaryCreate.restype = ctypes.c_void_p
    cf.CFCopyDescription.argtypes = [ctypes.c_void_p]
    cf.CFCopyDescription.restype = ctypes.c_void_p
    cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
    cf.CFStringGetCString.restype = ctypes.c_bool
    cf.CFRelease.argtypes = [ctypes.c_void_p]

    iio.CGImageSourceCreateWithData.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    iio.CGImageSourceCreateWithData.restype = ctypes.c_void_p
    iio.CGImageSourceCreateImageAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    iio.CGImageSourceCreateImageAtIndex.restype = ctypes.c_void_p
    iio.CGImageSourceCopyProperties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    iio.CGImageSourceCopyProperties.restype = ctypes.c_void_p

    cg.CGImageGetBitsPerComponent.argtypes = [ctypes.c_void_p]
    cg.CGImageGetBitsPerComponent.restype = ctypes.c_size_t
    cg.CGImageGetColorSpace.argtypes = [ctypes.c_void_p]
    cg.CGImageGetColorSpace.restype = ctypes.c_void_p
    cg.CGColorSpaceGetName.argtypes = [ctypes.c_void_p]
    cg.CGColorSpaceGetName.restype = ctypes.c_void_p
    cg.CGImageGetContentHeadroom.argtypes = [ctypes.c_void_p]
    cg.CGImageGetContentHeadroom.restype = ctypes.c_float
    cg.CGImageRelease.argtypes = [ctypes.c_void_p]

    cf_data = cf.CFDataCreate(None, jpeg_bytes, len(jpeg_bytes))
    if not cf_data:
        raise RuntimeError("CFDataCreate returned NULL")
    src = None
    opts = None
    img = None
    props = None
    props_desc = None
    try:
        src = iio.CGImageSourceCreateWithData(cf_data, None)
        if not src:
            raise RuntimeError("CGImageSourceCreateWithData returned NULL")

        has_iso_gainmap = False
        props = iio.CGImageSourceCopyProperties(src, None)
        if props:
            props_desc = cf.CFCopyDescription(props)
            if props_desc:
                pbuf = ctypes.create_string_buffer(16384)
                if cf.CFStringGetCString(props_desc, pbuf, 16384, 0x08000100):
                    has_iso_gainmap = "kCGImageAuxiliaryDataTypeISOGainMap" in pbuf.value.decode("utf-8", errors="replace")

        k_req = ctypes.c_void_p.in_dll(iio, "kCGImageSourceDecodeRequest")
        v_hdr = ctypes.c_void_p.in_dll(iio, "kCGImageSourceDecodeToHDR")
        keys = (ctypes.c_void_p * 1)(k_req.value)
        vals = (ctypes.c_void_p * 1)(v_hdr.value)
        key_cb = ctypes.addressof(ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryKeyCallBacks"))
        val_cb = ctypes.addressof(ctypes.c_void_p.in_dll(cf, "kCFTypeDictionaryValueCallBacks"))
        opts = cf.CFDictionaryCreate(None, keys, vals, 1, key_cb, val_cb)

        img = iio.CGImageSourceCreateImageAtIndex(src, 0, opts)
        if not img:
            raise RuntimeError("CGImageSourceCreateImageAtIndex returned NULL")

        bpc = int(cg.CGImageGetBitsPerComponent(img))
        cs = cg.CGImageGetColorSpace(img)
        cs_name: Optional[str] = None
        if cs:
            cs_name_cf = cg.CGColorSpaceGetName(cs)
            if cs_name_cf:
                buf = ctypes.create_string_buffer(256)
                if cf.CFStringGetCString(cs_name_cf, buf, 256, 0x08000100):  # kCFStringEncodingUTF8
                    cs_name = buf.value.decode("utf-8")
        headroom = float(cg.CGImageGetContentHeadroom(img))
        return {
            "has_iso_gainmap": has_iso_gainmap,
            "bits_per_component": bpc,
            "color_space_name": cs_name,
            "content_headroom": headroom,
        }
    finally:
        if props_desc:
            cf.CFRelease(props_desc)
        if props:
            cf.CFRelease(props)
        if img:
            cg.CGImageRelease(img)
        if opts:
            cf.CFRelease(opts)
        if src:
            cf.CFRelease(src)
        cf.CFRelease(cf_data)


class TestRealVivoX100UltraIntegration(unittest.TestCase):
    """End-to-end verification across all 3 real Vivo X100 Ultra XDR photos."""

    orig_hashes: Dict[str, str] = {}
    orig_bytes_cache: Dict[str, bytes] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.orig_hashes = {}
        cls.orig_bytes_cache = {}
        for filename, _has_wm in REAL_SAMPLES:
            path = SAMPLE_ROOT / filename
            if not path.is_file():
                raise unittest.SkipTest(f"Real Vivo sample not found: {path}")
            raw = path.read_bytes()
            cls.orig_bytes_cache[filename] = raw
            cls.orig_hashes[filename] = hashlib.sha256(raw).hexdigest()

    @classmethod
    def tearDownClass(cls) -> None:
        # Guarantee that none of the 3 originals were modified in any way
        for filename, expected_hash in cls.orig_hashes.items():
            actual_hash = _sha256_file(SAMPLE_ROOT / filename)
            if actual_hash != expected_hash:
                raise AssertionError(
                    f"CRITICAL: Original file {filename} was modified! "
                    f"expected={expected_hash}, actual={actual_hash}"
                )

    def test_originals_inspect_and_lossless_vivo_roundtrip(self) -> None:
        for filename, expected_watermark in REAL_SAMPLES:
            with self.subTest(sample=filename):
                path = SAMPLE_ROOT / filename
                report = inspect_file(path)
                self.assertTrue(report.is_valid_jpeg)
                self.assertTrue(report.has_vivo_container)
                self.assertTrue(report.has_gainmap_stream)
                self.assertEqual(report.has_watermark, expected_watermark)
                self.assertIsNotNone(report.vivo_max_gain)
                assert report.vivo_max_gain is not None
                self.assertGreater(report.vivo_max_gain, 1.0)
                self.assertFalse(report.is_standard_hdr)

                # Verify exact byte-for-byte Vivo trailer round-trip on original
                raw = self.orig_bytes_cache[filename]
                orig_img = parse_jpeg(raw)
                orig_vivo = parse_vivo_trailer(orig_img.trailing_data)
                assert orig_vivo is not None
                self.assertEqual(serialize_vivo_trailer(orig_vivo), orig_img.trailing_data)

    def test_all_samples_all_modes_binary_invariants_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for filename, expected_watermark in REAL_SAMPLES:
                src_path = SAMPLE_ROOT / filename
                orig_bytes = self.orig_bytes_cache[filename]
                orig_img = parse_jpeg(orig_bytes)
                orig_primary_fp = extract_pixel_fingerprint(orig_img)
                orig_vivo = parse_vivo_trailer(orig_img.trailing_data)
                assert orig_vivo is not None and orig_vivo.gainmap_index is not None
                orig_max_gain = orig_vivo.max_gain
                assert orig_max_gain is not None and orig_max_gain > 1.0
                orig_gm_bytes = orig_vivo.streams[orig_vivo.gainmap_index].data
                orig_gm_fp = extract_pixel_fingerprint(parse_jpeg(orig_gm_bytes))
                orig_non_gm_streams = [
                    (s.group, s.stream_id, s.fmt, s.data)
                    for s in orig_vivo.streams
                    if not s.is_gainmap
                ]

                for mode in ALL_MODES:
                    with self.subTest(sample=filename, mode=mode.value):
                        dst_path = tmp_path / f"{src_path.stem}_{mode.value}.jpg"
                        res = convert_file(src_path, dst_path, ConvertOptions(mode=mode))
                        self.assertEqual(res.status, ConvertStatus.CONVERTED)
                        self.assertTrue(dst_path.is_file())
                        out_bytes = dst_path.read_bytes()

                        # 1. verify_file & verify_bytes pass with zero errors
                        vf = verify_file(dst_path, expected_mode=mode)
                        self.assertTrue(vf.ok, f"verify_file failed: {vf.errors}")
                        self.assertEqual(vf.errors, ())
                        vb = verify_bytes(out_bytes, expected_mode=mode)
                        self.assertTrue(vb.ok, f"verify_bytes failed: {vb.errors}")
                        self.assertEqual(vb.errors, ())

                        # 2. Primary JPEG lossless pixel preservation
                        out_img = parse_jpeg(out_bytes)
                        self.assertEqual(extract_pixel_fingerprint(out_img), orig_primary_fp)

                        # 3. MPF exact binary offset & size verification
                        mpf_indices = [i for i, s in enumerate(out_img.segments) if is_mpf_segment(s)]
                        self.assertEqual(len(mpf_indices), 1)
                        mpf_idx = mpf_indices[0]
                        offsets = segment_offsets(out_img)
                        mpf_seg_off = offsets[mpf_idx]
                        mpf = parse_mpf_payload(out_img.segments[mpf_idx].payload)
                        self.assertEqual(len(mpf.entries), 2)
                        e0, e1 = mpf.entries[0], mpf.entries[1]
                        self.assertEqual(e0.size, out_img.primary_size())
                        self.assertEqual(e0.offset, 0)

                        t_base = mpf_seg_off + MPF_TIFF_OFFSET_IN_SEGMENT
                        gm_start = t_base + e1.offset
                        gm_end = gm_start + e1.size
                        self.assertGreaterEqual(gm_start, out_img.primary_size())
                        self.assertLessEqual(gm_end, len(out_bytes))
                        out_gm_bytes = out_bytes[gm_start:gm_end]
                        self.assertEqual(out_gm_bytes[:2], b"\xFF\xD8")
                        self.assertEqual(out_gm_bytes[-2:], b"\xFF\xD9")
                        out_gm_img = parse_jpeg(out_gm_bytes)
                        self.assertEqual(out_gm_img.primary_size(), e1.size)

                        # 4. Gain map JPEG lossless pixel preservation
                        self.assertEqual(extract_pixel_fingerprint(out_gm_img), orig_gm_fp)

                        # 5. Primary XMP GContainer arithmetic
                        p_xmp_segs = [s for s in out_img.segments if is_standard_xmp_segment(s)]
                        self.assertEqual(len(p_xmp_segs), 1)
                        p_xmp = parse_primary_xmp_payload(p_xmp_segs[0].payload)
                        assert p_xmp is not None
                        self.assertTrue(p_xmp.has_hdrgm_version)
                        self.assertEqual(len(p_xmp.items), 2)
                        p_item, gm_item = p_xmp.items[0], p_xmp.items[1]
                        self.assertEqual(p_item.semantic, "Primary")
                        self.assertEqual(gm_item.semantic, "GainMap")
                        assert gm_item.length is not None
                        self.assertEqual(gm_item.length, e1.size)
                        self.assertEqual(out_img.primary_size() + p_item.padding, gm_start)
                        self.assertEqual(
                            out_img.primary_size() + p_item.padding + gm_item.length + gm_item.padding,
                            len(out_bytes),
                        )

                        # 6. ISO/TS 21496-1 primary & gainmap + XMP hdrgm consistency
                        p_iso_segs = [s for s in out_img.segments if is_iso21496_segment(s)]
                        self.assertEqual(len(p_iso_segs), 1)
                        p_iso = parse_iso21496_payload(p_iso_segs[0].payload)
                        self.assertTrue(p_iso.is_version_only)

                        gm_iso_segs = [s for s in out_gm_img.segments if is_iso21496_segment(s)]
                        self.assertEqual(len(gm_iso_segs), 1)
                        gm_iso = parse_iso21496_payload(gm_iso_segs[0].payload)
                        self.assertFalse(gm_iso.is_version_only)
                        assert gm_iso.alternate_hdr_headroom is not None
                        iso_linear_headroom = 2.0 ** gm_iso.alternate_hdr_headroom
                        self.assertAlmostEqual(iso_linear_headroom, orig_max_gain, delta=1e-4)

                        gm_xmp_segs = [s for s in out_gm_img.segments if is_standard_xmp_segment(s)]
                        self.assertEqual(len(gm_xmp_segs), 1)
                        gm_xmp = parse_gainmap_xmp_payload(gm_xmp_segs[0].payload)
                        assert gm_xmp is not None
                        self.assertIsNotNone(gm_xmp.gain_map_max)
                        self.assertIsNotNone(gm_xmp.hdr_capacity_max)
                        self.assertAlmostEqual(
                            gm_xmp.gain_map_max or 0.0, gm_iso.alternate_hdr_headroom, delta=1e-4
                        )
                        self.assertAlmostEqual(
                            gm_xmp.hdr_capacity_max or 0.0, gm_iso.alternate_hdr_headroom, delta=1e-4
                        )
                        self.assertIs(gm_xmp.base_rendition_is_hdr, False)

                        # 7. Mode-specific invariants (Vivo round-trip, watermarks, paddings)
                        if mode in (ConvertMode.DUAL, ConvertMode.DUAL_REORDERED):
                            self.assertTrue(has_vivo_footer(out_img.trailing_data))
                            out_vivo = parse_vivo_trailer(out_img.trailing_data)
                            assert out_vivo is not None and out_vivo.gainmap_index is not None
                            # 0 unaccounted bytes round-trip
                            self.assertEqual(serialize_vivo_trailer(out_vivo), out_img.trailing_data)
                            self.assertEqual(out_vivo.json_raw, orig_vivo.json_raw)
                            self.assertEqual(out_vivo.footer, orig_vivo.footer)
                            self.assertEqual(out_vivo.has_watermark, expected_watermark)

                            # All watermark & other non-gainmap streams preserved byte-for-byte
                            out_non_gm_streams = [
                                (s.group, s.stream_id, s.fmt, s.data)
                                for s in out_vivo.streams
                                if not s.is_gainmap
                            ]
                            self.assertEqual(out_non_gm_streams, orig_non_gm_streams)
                            self.assertEqual(out_vivo.streams[out_vivo.gainmap_index].data, out_gm_bytes)

                            if mode == ConvertMode.DUAL_REORDERED:
                                self.assertEqual(out_vivo.gainmap_index, 0)
                                self.assertEqual(gainmap_offset_in_trailer(out_vivo), 10)
                                self.assertEqual(p_item.padding, 10)
                        else:
                            # CLEAN mode
                            self.assertFalse(has_vivo_footer(out_img.trailing_data))
                            self.assertIsNone(parse_vivo_trailer(out_img.trailing_data))
                            self.assertEqual(p_item.padding, 0)
                            self.assertEqual(gm_item.padding, 0)
                            self.assertEqual(out_img.trailing_data, out_gm_bytes)

                        # 8. Idempotency & --force byte-for-byte determinism on real files
                        if mode in (ConvertMode.DUAL, ConvertMode.DUAL_REORDERED):
                            st_idem, out_idem, _, _ = convert_bytes(
                                out_bytes, ConvertOptions(mode=mode, force=False)
                            )
                            self.assertEqual(st_idem, ConvertStatus.SKIPPED_ALREADY_CONVERTED)
                            self.assertIsNone(out_idem)

                            st_force, out_force, _, _ = convert_bytes(
                                out_bytes, ConvertOptions(mode=mode, force=True)
                            )
                            self.assertEqual(st_force, ConvertStatus.CONVERTED)
                            self.assertEqual(out_force, out_bytes)
                        else:
                            for force_flag in (False, True):
                                st_clean_again, out_clean_again, _, _ = convert_bytes(
                                    out_bytes, ConvertOptions(mode=mode, force=force_flag)
                                )
                                self.assertEqual(st_clean_again, ConvertStatus.SKIPPED_ALREADY_STANDARD_HDR)
                                self.assertIsNone(out_clean_again)

    def test_in_place_backup_and_mtime_on_real_sample_copy(self) -> None:
        filename = "sample_watermark_1.jpg"
        orig_bytes = self.orig_bytes_cache[filename]
        with tempfile.TemporaryDirectory() as tmp:
            copy_path = Path(tmp) / filename
            copy_path.write_bytes(orig_bytes)
            target_ns = 1716847611_500000000
            os.utime(copy_path, ns=(target_ns, target_ns))
            expected_mtime_ns = copy_path.stat().st_mtime_ns

            res = convert_file(
                copy_path,
                None,
                ConvertOptions(
                    mode=ConvertMode.DUAL,
                    in_place=True,
                    backup=True,
                    preserve_timestamps=True,
                ),
            )
            self.assertEqual(res.status, ConvertStatus.CONVERTED)
            bak_path = copy_path.with_name(copy_path.name + ".bak")
            self.assertTrue(bak_path.is_file())
            self.assertEqual(bak_path.read_bytes(), orig_bytes)
            self.assertEqual(copy_path.stat().st_mtime_ns, expected_mtime_ns)
            self.assertTrue(verify_file(copy_path, expected_mode=ConvertMode.DUAL).ok)

    def test_cli_end_to_end_on_real_sample(self) -> None:
        src = SAMPLE_ROOT / "sample_no_watermark.jpg"
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "sample_no_watermark_hdr.jpg"
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc = cli.main(["convert", str(src), "-o", str(dst), "--mode", "dual", "--json"])
            self.assertEqual(rc, cli.EXIT_OK, err_buf.getvalue())
            self.assertTrue(dst.is_file())

            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(io.StringIO()):
                rc_v = cli.main(["verify", str(dst), "--mode", "dual", "--json"])
            self.assertEqual(rc_v, cli.EXIT_OK)
            v_report = json.loads(out_buf.getvalue())
            self.assertTrue(v_report["ok"])

    @unittest.skipUnless(sys.platform == "darwin", "macOS ImageIO native HDR decode test")
    def test_macos_native_imageio_hdr_decode_all_samples_all_modes(self) -> None:
        # Quick availability probe on first original
        first_orig = self.orig_bytes_cache[REAL_SAMPLES[0][0]]
        probe = _probe_macos_imageio_hdr(first_orig)
        if probe is None:
            self.skipTest("macOS HDR ImageIO APIs unavailable on this OS version")

        for filename, _has_wm in REAL_SAMPLES:
            orig_bytes = self.orig_bytes_cache[filename]
            orig_vivo = parse_vivo_trailer(parse_jpeg(orig_bytes).trailing_data)
            assert orig_vivo is not None and orig_vivo.max_gain is not None
            expected_headroom = orig_vivo.max_gain

            # Baseline: unconverted Vivo XDR file is seen as SDR 8-bit by macOS ImageIO
            orig_probe = _probe_macos_imageio_hdr(orig_bytes)
            assert orig_probe is not None
            self.assertFalse(orig_probe["has_iso_gainmap"])
            self.assertEqual(orig_probe["bits_per_component"], 8)
            self.assertAlmostEqual(float(orig_probe["content_headroom"]), 1.0, delta=1e-4)

            for mode in ALL_MODES:
                with self.subTest(sample=filename, mode=mode.value):
                    st, out_bytes, _, _ = convert_bytes(orig_bytes, ConvertOptions(mode=mode))
                    self.assertEqual(st, ConvertStatus.CONVERTED)
                    assert out_bytes is not None

                    hdr_probe = _probe_macos_imageio_hdr(out_bytes)
                    assert hdr_probe is not None
                    self.assertTrue(
                        hdr_probe["has_iso_gainmap"],
                        f"ImageIO did not detect ISO GainMap for {filename} ({mode.value})",
                    )
                    self.assertEqual(
                        hdr_probe["bits_per_component"],
                        10,
                        f"Expected 10-bit HDR decode for {filename} ({mode.value})",
                    )
                    cs_name = hdr_probe["color_space_name"]
                    if cs_name is None:
                        # ImageIO can decode HDR into an unnamed color space.
                        # Keep testing the gainmap, bit depth and headroom, but
                        # report explicitly that the color-space name is unverified.
                        warnings.warn("ImageIO returned an unnamed color space; PQ name unverified", RuntimeWarning)
                    else:
                        self.assertIn("ITUR_2100_PQ", str(cs_name))
                    self.assertAlmostEqual(
                        float(hdr_probe["content_headroom"]),
                        expected_headroom,
                        delta=1e-3,
                    )

    def test_originals_sha256_unchanged(self) -> None:
        for filename, expected_hash in self.orig_hashes.items():
            self.assertEqual(
                _sha256_file(SAMPLE_ROOT / filename),
                expected_hash,
                f"Original file {filename} hash changed!",
            )


if __name__ == "__main__":
    unittest.main()
