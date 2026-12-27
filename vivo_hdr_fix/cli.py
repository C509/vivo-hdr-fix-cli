from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import __version__
from .converter import (
    ConvertMode,
    ConvertOptions,
    ConvertResult,
    ConvertStatus,
    InspectReport,
    VerifyReport,
    convert_file,
    inspect_file,
    verify_file,
)
from .hdr_meta import (
    DEFAULT_GAMMA,
    DEFAULT_OFFSET,
    GainMapParams,
    InvalidHDRParameterError,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

_JPEG_SUFFIXES = frozenset({".jpg", ".jpeg"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vivo-hdr-fix",
        description=(
            "Losslessly add standard ISO 21496-1 + Google Ultra HDR metadata "
            "to Vivo XDR (cameralbum!) JPEGs."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"vivo-hdr-fix {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # convert
    p_conv = subparsers.add_parser(
        "convert",
        help="Convert Vivo XDR JPEG file(s) or directory(ies) to standard Ultra HDR + ISO 21496-1.",
    )
    p_conv.add_argument(
        "paths",
        nargs="+",
        help="Input JPEG file(s) and/or directory(ies).",
    )
    target_group = p_conv.add_mutually_exclusive_group()
    target_group.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output file (for single input file) or output directory.",
    )
    target_group.add_argument(
        "--in-place",
        action="store_true",
        help="Modify input files in place atomically.",
    )
    p_conv.add_argument(
        "--backup",
        action="store_true",
        help="Create a .bak copy of each original file before replacing (requires --in-place).",
    )
    p_conv.add_argument(
        "--mode",
        choices=[m.value for m in ConvertMode],
        default=ConvertMode.DUAL.value,
        help="Output container mode: dual (default), dual-reordered, or clean.",
    )
    p_conv.add_argument(
        "--gamma",
        type=float,
        default=DEFAULT_GAMMA,
        help=f"Gain map gamma (default: {DEFAULT_GAMMA}).",
    )
    p_conv.add_argument(
        "--offset",
        type=float,
        default=DEFAULT_OFFSET,
        help=f"Gain map SDR/HDR offset (default: {DEFAULT_OFFSET}).",
    )
    p_conv.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recurse into subdirectories when scanning directory inputs for *.jpg/*.jpeg.",
    )
    p_conv.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Re-convert already converted Vivo files and overwrite existing outputs/backups.",
    )
    p_conv.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Perform full in-memory conversion and verification without writing any files.",
    )
    p_conv.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )

    # inspect
    p_insp = subparsers.add_parser(
        "inspect",
        help="Inspect Vivo XDR and standard Ultra HDR / ISO 21496-1 metadata in a JPEG.",
    )
    p_insp.add_argument("path", help="JPEG file to inspect.")
    p_insp.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )

    # verify
    p_ver = subparsers.add_parser(
        "verify",
        help="Strictly verify structural, offset, and metadata invariants of a converted HDR JPEG.",
    )
    p_ver.add_argument("path", help="JPEG file to verify.")
    p_ver.add_argument(
        "--mode",
        choices=[m.value for m in ConvertMode],
        default=None,
        help="Optionally assert that the file matches a specific conversion mode.",
    )
    p_ver.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )

    return parser


def _collect_inputs(
    raw_paths: Sequence[str], *, recursive: bool
) -> List[Tuple[Path, Path]]:
    """Expand file/directory arguments into sorted (source_path, relative_output_subpath) pairs."""
    items: List[Tuple[Path, Path]] = []
    for raw in raw_paths:
        p = Path(raw)
        if p.is_dir():
            if recursive:
                candidates = [
                    c
                    for c in p.rglob("*")
                    if c.is_file() and c.suffix.lower() in _JPEG_SUFFIXES
                ]
            else:
                candidates = [
                    c
                    for c in p.iterdir()
                    if c.is_file() and c.suffix.lower() in _JPEG_SUFFIXES
                ]
            candidates.sort()
            for c in candidates:
                items.append((c, c.relative_to(p)))
        else:
            items.append((p, Path(p.name)))
    return items


def _serialize_convert_result(res: ConvertResult) -> Dict[str, Any]:
    return {
        "source": str(res.source),
        "destination": str(res.destination) if res.destination is not None else None,
        "status": res.status.value,
        "mode": res.mode.value,
        "input_size": res.input_size,
        "output_size": res.output_size,
        "size_delta": res.size_delta,
        "max_gain": res.max_gain,
        "message": res.message,
        "error": res.error,
    }


def _print_inspect_text(report: InspectReport) -> None:
    print(f"File:                 {report.path or '<memory>'}")
    print(f"Size:                 {report.file_size} bytes")
    print(f"Valid JPEG:           {report.is_valid_jpeg}")
    print(f"Vivo Container:       {report.has_vivo_container}")
    if report.has_vivo_container:
        print(f"  Vivo Version:       {report.vivo_version}")
        print(f"  Vivo maxGain:       {report.vivo_max_gain}")
        print(f"  Vivo Streams:       {report.vivo_stream_count}")
        print(f"  Has GainMap (3,1,1):{report.has_gainmap_stream}")
        print(f"  Has Watermark:      {report.has_watermark}")
        for s in report.vivo_streams:
            tags: List[str] = []
            if s["is_gainmap"]:
                tags.append("gainmap")
            if s["is_watermark"]:
                tags.append("watermark")
            tag_str = f" [{' '.join(tags)}]" if tags else ""
            print(
                f"    #{s['index']}: group={s['group']} id={s['stream_id']} "
                f"fmt={s['fmt']} size={s['size']}{tag_str}"
            )
    print(f"Standard HDR:         {report.is_standard_hdr}")
    print(f"  Primary MPF:        {report.has_mpf}")
    print(f"  Primary ISO 21496-1:{report.has_iso21496_primary}")
    print(f"  Primary XMP GCont:  {report.has_xmp_gcontainer}")
    print(f"  GainMap ISO 21496-1:{report.has_iso21496_gainmap}")
    print(f"  GainMap XMP hdrgm:  {report.has_xmp_hdrgm}")
    if report.gainmap_headroom_linear is not None:
        print(f"  HDR Headroom (lin): {report.gainmap_headroom_linear:.4f}x")


def _print_verify_text(report: VerifyReport, path: str) -> None:
    status = "OK" if report.ok else "FAILED"
    print(f"Verify [{status}]: {path}")
    for warn in report.warnings:
        print(f"  WARNING: {warn}")
    for err in report.errors:
        print(f"  ERROR:   {err}")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _dumps_json(obj: Any) -> str:
    return json.dumps(_sanitize_json(obj), indent=2, allow_nan=False)


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists() or not path.is_file():
        err = f"File not found: {path}"
        if args.json:
            print(_dumps_json({"error": err}))
        else:
            print(f"Error: {err}", file=sys.stderr)
        return EXIT_ERROR

    try:
        report = inspect_file(path)
    except OSError as exc:
        if args.json:
            print(_dumps_json({"error": str(exc)}))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.json:
        print(_dumps_json(dataclasses.asdict(report)))
    else:
        _print_inspect_text(report)
    return EXIT_OK if report.is_valid_jpeg else EXIT_ERROR


def _cmd_verify(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists() or not path.is_file():
        err = f"File not found: {path}"
        if args.json:
            print(_dumps_json({"ok": False, "errors": [err], "warnings": [], "inspect": None}))
        else:
            print(f"Error: {err}", file=sys.stderr)
        return EXIT_ERROR

    expected_mode = ConvertMode(args.mode) if args.mode is not None else None
    try:
        report = verify_file(path, expected_mode=expected_mode)
    except OSError as exc:
        if args.json:
            print(
                _dumps_json(
                    {"ok": False, "errors": [str(exc)], "warnings": [], "inspect": None}
                )
            )
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.json:
        payload = {
            "ok": report.ok,
            "errors": list(report.errors),
            "warnings": list(report.warnings),
            "inspect": dataclasses.asdict(report.inspect) if report.inspect is not None else None,
        }
        print(_dumps_json(payload))
    else:
        _print_verify_text(report, str(path))
    return EXIT_OK if report.ok else EXIT_ERROR


def _cmd_convert(args: argparse.Namespace) -> int:
    if args.backup and not args.in_place:
        print("Error: --backup requires --in-place", file=sys.stderr)
        return EXIT_USAGE

    if not args.in_place and args.output is None and not args.dry_run:
        print(
            "Error: specify either -o/--output or --in-place (or --dry-run)",
            file=sys.stderr,
        )
        return EXIT_USAGE

    try:
        GainMapParams(
            max_gain=2.0,
            gamma=args.gamma,
            offset_sdr=args.offset,
            offset_hdr=args.offset,
        ).validate()
    except InvalidHDRParameterError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    raw_paths = [Path(p) for p in args.paths]
    single_file_input = len(raw_paths) == 1 and not raw_paths[0].is_dir()

    out_arg: Optional[Path] = Path(args.output) if args.output is not None else None
    out_is_file = False
    if out_arg is not None:
        if single_file_input:
            if out_arg.exists() and out_arg.is_dir():
                out_is_file = False
            elif str(args.output).endswith(("/", os.sep)):
                out_is_file = False
            else:
                out_is_file = True
        else:
            if out_arg.exists() and not out_arg.is_dir():
                print(
                    f"Error: output path '{out_arg}' must be a directory for multiple/directory inputs",
                    file=sys.stderr,
                )
                return EXIT_USAGE
            out_is_file = False

    mode = ConvertMode(args.mode)
    options = ConvertOptions(
        mode=mode,
        gamma=args.gamma,
        offset=args.offset,
        force=args.force,
        dry_run=args.dry_run,
        in_place=args.in_place,
        backup=args.backup,
        preserve_timestamps=True,
    )

    inputs = _collect_inputs(args.paths, recursive=args.recursive)
    results: List[ConvertResult] = []

    for src, rel in inputs:
        if options.in_place:
            dest: Optional[Path] = src
        elif out_arg is None:
            dest = None
        elif out_is_file:
            dest = out_arg
        else:
            dest = out_arg / rel

        res = convert_file(src, dest, options)
        results.append(res)

    converted_count = sum(1 for r in results if r.status == ConvertStatus.CONVERTED)
    dry_run_count = sum(1 for r in results if r.status == ConvertStatus.DRY_RUN)
    error_count = sum(1 for r in results if r.status == ConvertStatus.ERROR)
    skipped_count = len(results) - converted_count - dry_run_count - error_count

    if args.json:
        payload = {
            "mode": mode.value,
            "dry_run": options.dry_run,
            "summary": {
                "total": len(results),
                "converted": converted_count,
                "dry_run": dry_run_count,
                "skipped": skipped_count,
                "errors": error_count,
            },
            "results": [_serialize_convert_result(r) for r in results],
        }
        print(_dumps_json(payload))
    else:
        for r in results:
            delta_str = f" ({r.size_delta:+d} B)" if r.size_delta is not None else ""
            dest_str = f" -> {r.destination}" if r.destination is not None and r.status == ConvertStatus.CONVERTED else ""
            print(f"[{r.status.value}] {r.source}{dest_str}{delta_str}: {r.message}")
        print(
            f"Summary: total={len(results)} converted={converted_count} "
            f"dry_run={dry_run_count} skipped={skipped_count} errors={error_count}"
        )

    return EXIT_ERROR if error_count > 0 else EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        if exc.code is None:
            return EXIT_OK
        if isinstance(exc.code, int):
            return exc.code
        return EXIT_ERROR

    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "verify":
        return _cmd_verify(args)
    if args.command == "convert":
        return _cmd_convert(args)
    return EXIT_USAGE
