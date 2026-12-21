"""High-level Python API for humans, scripts, and AI agents using tulisin."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tulisin.config import AppConfig, apply_preset, load_config
from tulisin.converters.registry import LoadedDocument, load_document, load_text_document
from tulisin.font_manager import FontManager
from tulisin.page_composer import PageComposer
from tulisin.pdf_exporter import PDFExporter
from tulisin.quality_checker import QualityChecker


@dataclass
class RenderJobResult:
    status: str  # SUCCESS | WARNING | FAILED
    input_source: str
    input_format: str
    preset: str
    page_count: int
    image_paths: list[str] = field(default_factory=list)
    pdf_path: str | None = None
    sha256: dict[str, str] = field(default_factory=dict)
    pages: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_page_selection(spec: str | None, total_pages: int) -> list[int]:
    """Parse '1,3-5' into sorted unique 1-indexed page numbers within [1, total_pages]."""
    if not spec or spec.strip().lower() == "all":
        return list(range(1, total_pages + 1))
    selected: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo < 1 or hi > total_pages or lo > hi:
                raise ValueError(f"Page range {token!r} out of bounds for {total_pages}-page document.")
            selected.update(range(lo, hi + 1))
        else:
            p = int(token)
            if p < 1 or p > total_pages:
                raise ValueError(f"Page {p} out of bounds for {total_pages}-page document.")
            selected.add(p)
    return sorted(selected)


def _prepare_config(
    config: AppConfig | str | Path | None,
    *,
    preset: str | None,
    seed: int | None,
    remove_headers: bool,
    remove_footers: bool,
    header_patterns: list[str] | None,
    footer_patterns: list[str] | None,
    page_numbers: bool,
    debug: bool,
) -> AppConfig:
    cfg = copy.deepcopy(config) if isinstance(config, AppConfig) else load_config(config)
    if preset:
        cfg = apply_preset(cfg, preset)
    if seed is not None:
        cfg.handwriting.random_seed = int(seed)
        cfg.natural_diagram_mode.seed = int(seed) + 59
        cfg.natural_orientation.seed = int(seed) + 160
        cfg.natural_spacing.seed = int(seed) + 261
    if remove_headers or remove_footers or header_patterns or footer_patterns or not page_numbers:
        cfg.header_footer_cleanup.enabled = True
        if remove_headers or header_patterns:
            cfg.header_footer_cleanup.remove_decorative_headers = True
            cfg.header_footer_cleanup.remove_decorative_rules = True
        if remove_footers or footer_patterns:
            cfg.header_footer_cleanup.remove_decorative_footers = True
            cfg.header_footer_cleanup.remove_decorative_rules = True
        if header_patterns:
            cfg.header_footer_cleanup.header_patterns = list(header_patterns)
        if footer_patterns:
            cfg.header_footer_cleanup.footer_patterns = list(footer_patterns)
        cfg.header_footer_cleanup.preserve_page_numbers = bool(page_numbers)
    if debug:
        cfg.rendering.create_debug_images = True
    return cfg


def _resolve_outputs(
    output: str | Path | None,
    stem: str,
    export_pdf_flag: bool,
) -> tuple[Path, Path | None, Path]:
    """Return (images_dir, pdf_path_or_none, debug_dir)."""
    if output is None:
        root = Path.cwd() / "tulisin_output" / stem
        return root / "images", (root / f"{stem}_handwritten.pdf" if export_pdf_flag else None), root / "debug"
    out = Path(output).resolve()
    if out.suffix.lower() == ".pdf":
        root = out.parent / f".{out.stem}_pages"
        return root, out, out.parent / f".{out.stem}_debug"
    return out / "images", (out / f"{stem}_handwritten.pdf" if export_pdf_flag else None), out / "debug"


def _render_loaded_document(
    doc: LoadedDocument,
    cfg: AppConfig,
    *,
    preset_name: str,
    stem: str,
    output: str | Path | None,
    pages: str | list[int] | None,
    pdf: bool,
    debug: bool,
) -> RenderJobResult:
    img_dir, pdf_path, debug_dir = _resolve_outputs(output, stem, pdf)
    img_dir.mkdir(parents=True, exist_ok=True)
    if debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    page_nums = (
        sorted(pages)
        if isinstance(pages, list)
        else parse_page_selection(pages, doc.page_count)
    )

    fm = FontManager(cfg)
    composer = PageComposer(cfg, fm)
    checker = QualityChecker(cfg, fm)

    image_paths: list[Path] = []
    page_summaries: list[dict[str, Any]] = []
    warnings: list[str] = []
    errors: list[str] = []
    hashes: dict[str, str] = {}

    for pnum in page_nums:
        extracted = doc.extracted_pages[pnum - 1]
        layout = doc.layouts[pnum - 1]
        out_png = img_dir / f"page_{pnum:02d}.png"
        dbg_png = debug_dir / f"page_{pnum:02d}_debug.png" if debug else None
        composed = composer.compose(
            layout,
            doc.pdf_reader,
            save_image_path=out_png,
            save_debug_path=dbg_png,
            create_debug=debug,
        )
        report = checker.check_page(extracted, layout, composed)
        image_paths.append(out_png)
        hashes[str(out_png)] = _sha256_file(out_png)
        if report.rendering_status == "FAILED":
            errors.append(f"Page {pnum:02d} failed QA checks.")
        elif report.rendering_status == "WARNING":
            warnings.append(f"Page {pnum:02d} reported QA warnings.")
        page_summaries.append(
            {
                "page": pnum,
                "status": report.rendering_status,
                "image_path": str(out_png),
                "dimensions": list(report.image_dimensions),
                "dpi": [round(report.image_dpi[0], 1), round(report.image_dpi[1], 1)],
                "tables": report.tables_detected,
                "diagrams": report.diagrams_detected,
                "missing_tokens": len(report.missing_extracted_tokens),
                "missing_glyphs": len(report.missing_glyphs),
                "overflow_warnings": len(report.overflow_warnings),
                "overlap_warnings": len(report.overlap_warnings),
                "removed_header_footer": len(composed.removed_header_footer_entries),
                "preserved_page_numbers": composed.preserved_page_numbers,
            }
        )

    saved_pdf_str: str | None = None
    if pdf_path is not None and image_paths:
        exporter = PDFExporter()
        saved_pdf, _ = exporter.export(image_paths, pdf_path)
        saved_pdf_str = str(saved_pdf)
        hashes[saved_pdf_str] = _sha256_file(saved_pdf)

    overall = "FAILED" if errors else ("WARNING" if warnings else "SUCCESS")
    return RenderJobResult(
        status=overall,
        input_source=doc.source,
        input_format=doc.input_format,
        preset=preset_name,
        page_count=len(image_paths),
        image_paths=[str(p) for p in image_paths],
        pdf_path=saved_pdf_str,
        sha256=hashes,
        pages=page_summaries,
        warnings=warnings,
        errors=errors,
    )


def render_file(
    source: str | Path,
    *,
    output: str | Path | None = None,
    preset: str = "natural",
    pages: str | list[int] | None = None,
    pdf: bool = True,
    config: AppConfig | str | Path | None = None,
    seed: int | None = None,
    engine: str = "auto",
    remove_headers: bool = False,
    remove_footers: bool = False,
    header_patterns: list[str] | None = None,
    footer_patterns: list[str] | None = None,
    page_numbers: bool = True,
    title: str | None = None,
    debug: bool = False,
) -> RenderJobResult:
    """Render any supported document (.pdf, .docx, .doc, .odt, .rtf, .md, .txt) to handwritten PNGs/PDF."""
    cfg = _prepare_config(
        config,
        preset=preset,
        seed=seed,
        remove_headers=remove_headers,
        remove_footers=remove_footers,
        header_patterns=header_patterns,
        footer_patterns=footer_patterns,
        page_numbers=page_numbers,
        debug=debug,
    )
    src_path = Path(source).resolve()
    with load_document(src_path, cfg, engine=engine, page_numbers=page_numbers, title=title) as doc:
        return _render_loaded_document(
            doc,
            cfg,
            preset_name=preset,
            stem=src_path.stem,
            output=output,
            pages=pages,
            pdf=pdf,
            debug=debug,
        )


def render_text(
    text: str,
    *,
    output: str | Path | None = None,
    title: str | None = None,
    markdown: bool = True,
    preset: str = "natural",
    pdf: bool = True,
    config: AppConfig | str | Path | None = None,
    seed: int | None = None,
    page_numbers: bool = True,
    debug: bool = False,
) -> RenderJobResult:
    """Render raw plain text or Markdown directly to handwritten PNGs/PDF."""
    cfg = _prepare_config(
        config,
        preset=preset,
        seed=seed,
        remove_headers=False,
        remove_footers=False,
        header_patterns=None,
        footer_patterns=None,
        page_numbers=page_numbers,
        debug=debug,
    )
    stem = (title or "notes").lower().strip().replace(" ", "_")
    stem = "".join(ch for ch in stem if ch.isalnum() or ch in ("_", "-")) or "notes"
    with load_text_document(text, title=title, markdown=markdown, page_numbers=page_numbers) as doc:
        return _render_loaded_document(
            doc,
            cfg,
            preset_name=preset,
            stem=stem,
            output=output,
            pages=None,
            pdf=pdf,
            debug=debug,
        )


def inspect_file(
    source: str | Path,
    *,
    pages: str | list[int] | None = None,
    config: AppConfig | str | Path | None = None,
    engine: str = "auto",
) -> dict[str, Any]:
    """Inspect document structure, tables, diagrams, and glyph coverage without rendering PNGs."""
    cfg = copy.deepcopy(config) if isinstance(config, AppConfig) else load_config(config)
    fm = FontManager(cfg)
    src_path = Path(source).resolve()
    with load_document(src_path, cfg, engine=engine) as doc:
        page_nums = (
            sorted(pages)
            if isinstance(pages, list)
            else parse_page_selection(pages, doc.page_count)
        )
        page_reports: list[dict[str, Any]] = []
        for pnum in page_nums:
            ext = doc.extracted_pages[pnum - 1]
            lay = doc.layouts[pnum - 1]
            cov = fm.inspect_text_coverage(ext.raw_text)
            page_reports.append(
                {
                    "page": pnum,
                    "blocks": len(ext.blocks),
                    "tables": len(lay.tables),
                    "callouts": len(lay.callouts),
                    "diagrams": len(lay.diagrams),
                    "headers": [h.text for h in lay.header_blocks],
                    "footers": [f.text for f in lay.footer_blocks],
                    "fallback_chars": cov["fallback"],
                    "missing_chars": cov["missing"],
                }
            )
        return {
            "source": str(src_path),
            "input_format": doc.input_format,
            "page_count": doc.page_count,
            "inspected_pages": page_reports,
        }


def export_pdf(images: str | Path | list[Path], output_pdf: str | Path) -> dict[str, Any]:
    """Combine ordered PNG images into an A4 portrait PDF."""
    exporter = PDFExporter()
    saved, count = exporter.export(images, output_pdf)
    return {
        "status": "SUCCESS",
        "pdf_path": str(saved),
        "page_count": count,
        "sha256": _sha256_file(saved),
    }
