"""Ergonomic CLI for tulisin — designed for both humans (one-command shorthand) and AI agents (--json)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tulisin.api import export_pdf, inspect_file, render_file, render_text
from tulisin.config import load_config
from tulisin.converters.docx_converter import ConversionDependencyError
from tulisin.font_manager import FontManager

_KNOWN_SUBCOMMANDS = {"render", "text", "inspect", "export", "specimen", "-h", "--help", "--version"}


def _add_render_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("-o", "--output", default=None, help="Output directory or .pdf file path.")
    p.add_argument("--pages", default=None, help="Page selection, e.g. '1', '1,3-5', or 'all'.")
    p.add_argument(
        "--preset",
        choices=("natural", "consistent", "minimal"),
        default="natural",
        help="Handwriting rendering preset (default: natural).",
    )
    p.add_argument("--seed", type=int, default=None, help="Deterministic random seed override.")
    pdf_grp = p.add_mutually_exclusive_group()
    pdf_grp.add_argument("--pdf", dest="pdf", action="store_true", default=True, help="Export combined A4 PDF (default).")
    pdf_grp.add_argument("--no-pdf", dest="pdf", action="store_false", help="Only output PNG page images.")
    p.add_argument("--remove-headers", action="store_true", help="Remove decorative running headers.")
    p.add_argument("--remove-footers", action="store_true", help="Remove decorative running footers (keeps page numbers).")
    p.add_argument(
        "--header-pattern",
        action="append",
        dest="header_patterns",
        default=None,
        help="Substring/regex pattern for headers to remove (repeatable).",
    )
    p.add_argument(
        "--footer-pattern",
        action="append",
        dest="footer_patterns",
        default=None,
        help="Substring/regex pattern for footers to remove (repeatable).",
    )
    p.add_argument("--no-page-numbers", action="store_true", help="Suppress page numbers.")
    p.add_argument("--title", default=None, help="Optional title added to text/Markdown documents.")
    p.add_argument(
        "--engine",
        choices=("auto", "native", "libreoffice"),
        default="auto",
        help="DOCX conversion engine (auto uses native pure-Python OOXML; libreoffice required for .doc/.odt/.rtf).",
    )
    p.add_argument("--debug", action="store_true", help="Also emit layout bounding-box debug overlays.")
    p.add_argument(
        "--supersample",
        type=int,
        choices=(1, 2),
        default=None,
        help="Opt-in diagram supersampling factor (1=baseline default, 2=2x LANCZOS anti-aliasing).",
    )
    p.add_argument(
        "--soft-clamp",
        action="store_true",
        help="Apply soft luminance clamp LUT on supersampled diagrams to deepen thin ink at 300 DPI.",
    )
    p.add_argument(
        "--physics",
        action="store_true",
        help="Enable opt-in physics-based realism (row baseline sag, fatigue curve, per-block sub-seeds, diagram cohesion).",
    )
    p.add_argument(
        "--human-like",
        action="store_true",
        help="Enable opt-in Stage-2 human-like realism (margin drift, paragraph lead-in, punctuation/list micro-variation, directional graph strokes, canonical cross-page fatigue).",
    )
    p.add_argument(
        "--margin-drift-mm",
        type=float,
        default=None,
        help="Opt-in horizontal margin drift amplitude in mm [0.0..2.0] (auto-enables human_layout).",
    )
    p.add_argument(
        "--lead-in-mm",
        type=float,
        default=None,
        help="Opt-in paragraph first-line lead-in variation in mm [0.0..4.0] (auto-enables human_layout).",
    )
    p.add_argument(
        "--export-diagrams-svg",
        action="store_true",
        help="Export reconstructed vector diagrams separately as SVG files aligned to A4 coordinates.",
    )
    p.add_argument(
        "--export-diagrams-pdf",
        action="store_true",
        help="Export reconstructed vector diagrams separately as standalone A4-aligned PDF files.",
    )
    p.add_argument(
        "--diagram-grid",
        action="store_true",
        help="Overlay a faint coordinate grid on exported SVG/PDF vector diagrams.",
    )
    p.add_argument(
        "--diagram-node-indices",
        action="store_true",
        help="Annotate consistent node indices (#0, #1, ...) on exported SVG/PDF vector diagrams.",
    )
    p.add_argument(
        "--ghost",
        action="store_true",
        help="Render in print/copy-friendly light blue-gray ghost guide mode for manual paper tracing.",
    )
    p.add_argument(
        "--trace-opacity",
        type=float,
        default=None,
        help="Ink opacity in [0.05, 1.0] for translucent tracing guides (default: 1.0).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan pages, glyph coverage, and outputs without writing PNG or PDF files.",
    )
    p.add_argument(
        "--preview-dpi",
        type=int,
        default=None,
        help="Render a fast low-DPI preview (e.g. 120 or 150 DPI instead of 300 DPI).",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing valid rendered page PNGs in chunked batches; the combined PDF is still rebuilt using current PDF options (e.g. --grayscale-pdf).",
    )
    p.add_argument(
        "--grayscale-pdf",
        action="store_true",
        help="Export monochrome PDFs as lossless 8-bit grayscale (~55%% smaller file size at 300 DPI).",
    )
    p.add_argument("--config", default=None, help="Optional path to custom config.yaml.")
    p.add_argument("--json", action="store_true", help="Emit pure machine-readable JSON on stdout.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tulisin",
        description="Turn PDF, DOCX, DOC/ODT, Markdown, or plain text into realistic handwritten pages (300 DPI A4 PNG + PDF).",
    )
    parser.add_argument("--version", action="version", version="tulisin 0.1.0")
    sub = parser.add_subparsers(dest="command", required=True)

    p_render = sub.add_parser("render", help="Render a document file (.pdf, .docx, .doc, .odt, .rtf, .md, .txt).")
    p_render.add_argument("input", help="Input file path, or '-' to read Markdown/text from stdin.")
    _add_render_options(p_render)

    p_text = sub.add_parser("text", help="Render inline text or stdin directly into handwritten pages.")
    p_text.add_argument("content", nargs="?", default="-", help="Inline text string, or '-' to read from stdin.")
    p_text.add_argument("--plain", action="store_true", help="Treat input as plain text instead of Markdown.")
    _add_render_options(p_text)

    p_inspect = sub.add_parser("inspect", help="Inspect document structure, tables, diagrams, and glyph coverage.")
    p_inspect.add_argument("input", help="Input file path.")
    p_inspect.add_argument("--pages", default=None, help="Page selection, e.g. '1,3-5'.")
    p_inspect.add_argument("--engine", choices=("auto", "native", "libreoffice"), default="auto")
    p_inspect.add_argument("--config", default=None, help="Optional path to custom config.yaml.")
    p_inspect.add_argument("--json", action="store_true", help="Emit pure machine-readable JSON on stdout.")

    p_export = sub.add_parser("export", help="Combine rendered PNG images into an A4 portrait PDF.")
    p_export.add_argument("images", nargs="+", help="Directory containing PNGs, or ordered PNG file paths.")
    p_export.add_argument("-o", "--output", required=True, help="Output PDF path.")
    p_export.add_argument("--grayscale-pdf", action="store_true", help="Embed pages as lossless 8-bit grayscale.")
    p_export.add_argument("--json", action="store_true", help="Emit pure machine-readable JSON on stdout.")

    p_spec = sub.add_parser("specimen", help="Generate a handwriting & math fallback font specimen sheet.")
    p_spec.add_argument("-o", "--output", default="tulisin_output/font_specimen.png", help="Output PNG path.")
    p_spec.add_argument("--config", default=None, help="Optional path to custom config.yaml.")
    p_spec.add_argument("--json", action="store_true", help="Emit pure machine-readable JSON on stdout.")

    return parser


def _print_result_human(res) -> None:
    print(f"Status: {res.status} | Format: {res.input_format} | Preset: {res.preset} | Pages: {res.page_count}")
    for p in res.pages:
        print(
            f"  Page {p['page']:02d}: {p['status']} | {p['dimensions'][0]}x{p['dimensions'][1]} "
            f"| tables={p['tables']} diagrams={p['diagrams']} "
            f"missing_tok={p['missing_tokens']} missing_gly={p['missing_glyphs']}"
        )
    if res.pdf_path:
        print(f"PDF:    {res.pdf_path}")
    elif res.image_paths:
        print(f"Images: {Path(res.image_paths[0]).parent}")
    for w in res.warnings:
        print(f"Warning: {w}", file=sys.stderr)
    for e in res.errors:
        print(f"Error: {e}", file=sys.stderr)


def _preprocess_argv(argv: list[str]) -> list[str]:
    """Allow shorthand `tulisin file.pdf ...`, `tulisin - ...`, or `tulisin --text '...'`."""
    if not argv:
        return ["--help"]
    first = argv[0]
    if first in _KNOWN_SUBCOMMANDS:
        return argv
    if first == "--text":
        return ["text"] + argv[1:]
    if first == "-" or not first.startswith("-"):
        return ["render"] + argv
    return argv


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(_preprocess_argv(raw_argv))

    try:
        if args.command == "render":
            if args.input == "-":
                text = sys.stdin.read()
                res = render_text(
                    text,
                    output=args.output,
                    title=args.title,
                    markdown=True,
                    preset=args.preset,
                    pdf=args.pdf,
                    config=args.config,
                    seed=args.seed,
                    page_numbers=not args.no_page_numbers,
                    debug=args.debug,
                    supersample=args.supersample,
                    soft_clamp=args.soft_clamp,
                    physics=args.physics,
                    ghost=args.ghost,
                    trace_opacity=args.trace_opacity,
                    dry_run=args.dry_run,
                    preview_dpi=args.preview_dpi,
                    resume=args.resume,
                    grayscale_pdf=args.grayscale_pdf,
                    human_like=args.human_like,
                    margin_drift_mm=args.margin_drift_mm,
                    lead_in_mm=args.lead_in_mm,
                )
            else:
                res = render_file(
                    args.input,
                    output=args.output,
                    preset=args.preset,
                    pages=args.pages,
                    pdf=args.pdf,
                    config=args.config,
                    seed=args.seed,
                    engine=args.engine,
                    remove_headers=args.remove_headers,
                    remove_footers=args.remove_footers,
                    header_patterns=args.header_patterns,
                    footer_patterns=args.footer_patterns,
                    page_numbers=not args.no_page_numbers,
                    title=args.title,
                    debug=args.debug,
                    supersample=args.supersample,
                    soft_clamp=args.soft_clamp,
                    physics=args.physics,
                    export_diagrams_svg=args.export_diagrams_svg,
                    export_diagrams_pdf=args.export_diagrams_pdf,
                    diagram_grid=args.diagram_grid,
                    diagram_node_indices=args.diagram_node_indices,
                    ghost=args.ghost,
                    trace_opacity=args.trace_opacity,
                    dry_run=args.dry_run,
                    preview_dpi=args.preview_dpi,
                    resume=args.resume,
                    grayscale_pdf=args.grayscale_pdf,
                    human_like=args.human_like,
                    margin_drift_mm=args.margin_drift_mm,
                    lead_in_mm=args.lead_in_mm,
                )
            if args.json:
                print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            else:
                _print_result_human(res)
            return 1 if res.status == "FAILED" else 0

        if args.command == "text":
            content = sys.stdin.read() if args.content == "-" else args.content
            res = render_text(
                content,
                output=args.output,
                title=args.title,
                markdown=not args.plain,
                preset=args.preset,
                pdf=args.pdf,
                config=args.config,
                seed=args.seed,
                page_numbers=not args.no_page_numbers,
                debug=args.debug,
                supersample=args.supersample,
                soft_clamp=args.soft_clamp,
                physics=args.physics,
                ghost=args.ghost,
                trace_opacity=args.trace_opacity,
                dry_run=args.dry_run,
                preview_dpi=args.preview_dpi,
                resume=args.resume,
                grayscale_pdf=args.grayscale_pdf,
                human_like=args.human_like,
                margin_drift_mm=args.margin_drift_mm,
                lead_in_mm=args.lead_in_mm,
            )
            if args.json:
                print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            else:
                _print_result_human(res)
            return 1 if res.status == "FAILED" else 0

        if args.command == "inspect":
            info = inspect_file(args.input, pages=args.pages, config=args.config, engine=args.engine)
            if args.json:
                print(json.dumps(info, indent=2, ensure_ascii=False))
            else:
                print(f"File: {info['source']} ({info['input_format']}, {info['page_count']} pages)")
                for p in info["inspected_pages"]:
                    print(
                        f"  Page {p['page']:02d}: blocks={p['blocks']} tables={p['tables']} "
                        f"callouts={p['callouts']} diagrams={p['diagrams']} "
                        f"fallback_chars={len(p['fallback_chars'])} missing_chars={len(p['missing_chars'])}"
                    )
            return 0

        if args.command == "export":
            sources = [Path(p) for p in args.images]
            payload = export_pdf(
                sources[0] if len(sources) == 1 else sources,
                args.output,
                grayscale=args.grayscale_pdf,
            )
            if args.json:
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            else:
                print(f"Exported {payload['page_count']} page(s) to {payload['pdf_path']}")
            return 0

        if args.command == "specimen":
            cfg = load_config(args.config)
            fm = FontManager(cfg)
            saved = fm.generate_specimen_sheet(Path(args.output).resolve())
            payload = {"status": "SUCCESS", "specimen_path": str(saved)}
            if args.json:
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            else:
                print(f"Generated specimen sheet: {saved}")
            return 0

    except ConversionDependencyError as exc:
        if getattr(args, "json", False):
            print(json.dumps({"status": "ERROR", "error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError) as exc:
        if getattr(args, "json", False):
            print(json.dumps({"status": "ERROR", "error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
