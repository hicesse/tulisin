"""High-level Python API for humans, scripts, and AI agents using tulisin."""

from __future__ import annotations

import copy
import hashlib
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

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
    manifest: dict[str, Any] = field(default_factory=dict)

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


def _apply_preview_dpi(cfg: AppConfig, preview_dpi: int | None) -> None:
    """Scale page dimensions, margins, and font pixel sizes proportionally for fast low-DPI previews."""
    if preview_dpi is None or int(preview_dpi) == int(cfg.page.dpi):
        return
    dpi = int(preview_dpi)
    if dpi < 72 or dpi > 600:
        raise ValueError(f"preview_dpi must be between 72 and 600, got {dpi}.")
    ratio = dpi / float(cfg.page.dpi)
    cfg.page.dpi = dpi
    cfg.page.width = max(200, int(round(cfg.page.width * ratio)))
    cfg.page.height = max(200, int(round(cfg.page.height * ratio)))
    cfg.page.margins.top = max(12, int(round(cfg.page.margins.top * ratio)))
    cfg.page.margins.right = max(12, int(round(cfg.page.margins.right * ratio)))
    cfg.page.margins.bottom = max(12, int(round(cfg.page.margins.bottom * ratio)))
    cfg.page.margins.left = max(12, int(round(cfg.page.margins.left * ratio)))
    for attr in ("body_size", "heading_size", "table_size", "title_size", "eyebrow_size", "footer_size", "min_size", "max_size"):
        val = getattr(cfg.font, attr)
        setattr(cfg.font, attr, max(8, int(round(val * ratio))))
    cfg.rendering.table_cell_padding_x = max(4, int(round(cfg.rendering.table_cell_padding_x * ratio)))
    cfg.rendering.table_cell_padding_y = max(4, int(round(cfg.rendering.table_cell_padding_y * ratio)))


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
    supersample: int | None = None,
    soft_clamp: bool = False,
    physics: bool = False,
    export_diagrams_svg: bool = False,
    export_diagrams_pdf: bool = False,
    diagram_grid: bool = False,
    diagram_node_indices: bool = False,
    ghost: bool = False,
    trace_opacity: float | None = None,
    preview_dpi: int | None = None,
    grayscale_pdf: bool = False,
    human_like: bool = False,
    margin_drift_mm: float | None = None,
    lead_in_mm: float | None = None,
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
    if supersample is not None:
        if supersample not in (1, 2):
            raise ValueError(f"supersample must be 1 or 2, got {supersample}.")
        cfg.rendering.diagram_supersample = int(supersample)
    if soft_clamp:
        cfg.rendering.soft_luminance_clamp = True
    if physics:
        cfg.natural_physics.enabled = True
    if export_diagrams_svg:
        cfg.diagram_export.export_svg = True
    if export_diagrams_pdf:
        cfg.diagram_export.export_pdf = True
    if diagram_grid:
        cfg.diagram_export.include_grid = True
    if diagram_node_indices:
        cfg.diagram_export.include_node_indices = True
    if ghost:
        cfg.rendering.ghost_mode = True
    if trace_opacity is not None:
        if not (0.05 <= float(trace_opacity) <= 1.0):
            raise ValueError(f"trace_opacity must be in [0.05, 1.0], got {trace_opacity}.")
        cfg.rendering.trace_opacity = float(trace_opacity)
    if grayscale_pdf:
        cfg.rendering.grayscale_pdf = True
    if human_like:
        cfg.human_layout.enabled = True
        cfg.natural_physics.enabled = True
    if margin_drift_mm is not None:
        if not (0.0 <= float(margin_drift_mm) <= 2.0):
            raise ValueError(f"margin_drift_mm must be in [0.0, 2.0], got {margin_drift_mm}.")
        cfg.human_layout.enabled = True
        cfg.human_layout.margin_drift_mm = float(margin_drift_mm)
    if lead_in_mm is not None:
        if not (0.0 <= float(lead_in_mm) <= 4.0):
            raise ValueError(f"lead_in_mm must be in [0.0, 4.0], got {lead_in_mm}.")
        cfg.human_layout.enabled = True
        cfg.human_layout.paragraph_lead_in_mm = float(lead_in_mm)
    _apply_preview_dpi(cfg, preview_dpi)
    return cfg


def _resolve_outputs(
    output: str | Path | None,
    stem: str,
    export_pdf_flag: bool,
) -> tuple[Path, Path | None, Path, Path]:
    """Return (images_dir, pdf_path_or_none, debug_dir, diagrams_dir)."""
    if output is None:
        root = Path.cwd() / "tulisin_output" / stem
        return (
            root / "images",
            (root / f"{stem}_handwritten.pdf" if export_pdf_flag else None),
            root / "debug",
            root / "diagrams",
        )
    out = Path(output).resolve()
    if out.suffix.lower() == ".pdf":
        root = out.parent / f".{out.stem}_pages"
        return root, out, out.parent / f".{out.stem}_debug", out.parent / f"{out.stem}_diagrams"
    return (
        out / "images",
        (out / f"{stem}_handwritten.pdf" if export_pdf_flag else None),
        out / "debug",
        out / "diagrams",
    )


def _is_valid_existing_page(path: Path, expected_w: int, expected_h: int, expected_dpi: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as im:
            if im.size != (expected_w, expected_h):
                return False
            raw_dpi = im.info.get("dpi", (expected_dpi, expected_dpi))
            if abs(float(raw_dpi[0]) - expected_dpi) >= 1.5:
                return False
            im.load()
        return True
    except Exception:
        return False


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
    dry_run: bool = False,
    resume: bool = False,
) -> RenderJobResult:
    t0 = time.perf_counter()
    img_dir, pdf_path, debug_dir, diagrams_dir = _resolve_outputs(output, stem, pdf)

    page_nums = (
        sorted(pages)
        if isinstance(pages, list)
        else parse_page_selection(pages, doc.page_count)
    )

    if dry_run:
        fm = FontManager(cfg)
        planned_pages: list[dict[str, Any]] = []
        for pnum in page_nums:
            ext = doc.extracted_pages[pnum - 1]
            lay = doc.layouts[pnum - 1]
            cov = fm.inspect_text_coverage(ext.raw_text)
            planned_pages.append(
                {
                    "page": pnum,
                    "status": "PLANNED",
                    "image_path": str(img_dir / f"page_{pnum:02d}.png"),
                    "dimensions": [cfg.page.width, cfg.page.height],
                    "dpi": [float(cfg.page.dpi), float(cfg.page.dpi)],
                    "tables": len(lay.tables),
                    "diagrams": len(lay.diagrams),
                    "missing_tokens": 0,
                    "missing_glyphs": len(cov["missing"]),
                    "overflow_warnings": 0,
                    "overlap_warnings": 0,
                    "removed_header_footer": 0,
                    "preserved_page_numbers": [],
                }
            )
        elapsed = round(time.perf_counter() - t0, 3)
        return RenderJobResult(
            status="SUCCESS",
            input_source=doc.source,
            input_format=doc.input_format,
            preset=preset_name,
            page_count=len(planned_pages),
            image_paths=[],
            pdf_path=None,
            sha256={},
            pages=planned_pages,
            warnings=[],
            errors=[],
            manifest={
                "dry_run": True,
                "planned_pdf_path": str(pdf_path) if pdf_path is not None else None,
                "problematic_pages": [],
                "block_warnings": {},
                "assets": {},
                "exported_diagrams": [],
                "resumed_pages": [],
                "render_time_s": elapsed,
            },
        )

    img_dir.mkdir(parents=True, exist_ok=True)
    if debug:
        debug_dir.mkdir(parents=True, exist_ok=True)
    want_diag_export = cfg.diagram_export.export_svg or cfg.diagram_export.export_pdf
    if want_diag_export:
        diagrams_dir.mkdir(parents=True, exist_ok=True)

    fm = FontManager(cfg)
    composer = PageComposer(cfg, fm)
    checker = QualityChecker(cfg, fm)
    defined_refs = checker.collect_document_defined_references(doc.layouts)

    image_paths: list[Path] = []
    page_summaries: list[dict[str, Any]] = []
    warnings: list[str] = []
    errors: list[str] = []
    hashes: dict[str, str] = {}
    assets: dict[str, dict[str, Any]] = {}
    block_warnings: dict[str, list[str]] = {}
    problematic_pages: list[int] = []
    resumed_pages: list[int] = []
    exported_diagram_records: list[dict[str, Any]] = []

    for pnum in page_nums:
        extracted = doc.extracted_pages[pnum - 1]
        layout = doc.layouts[pnum - 1]
        out_png = img_dir / f"page_{pnum:02d}.png"
        dbg_png = debug_dir / f"page_{pnum:02d}_debug.png" if debug else None

        if resume and _is_valid_existing_page(out_png, cfg.page.width, cfg.page.height, cfg.page.dpi):
            resumed_pages.append(pnum)
            image_paths.append(out_png)
            h_val = _sha256_file(out_png)
            hashes[str(out_png)] = h_val
            assets[str(out_png)] = {"kind": "page_png", "sha256": h_val, "bytes": out_png.stat().st_size}
            page_summaries.append(
                {
                    "page": pnum,
                    "status": "RESUMED",
                    "image_path": str(out_png),
                    "dimensions": [cfg.page.width, cfg.page.height],
                    "dpi": [float(cfg.page.dpi), float(cfg.page.dpi)],
                    "tables": len(layout.tables),
                    "diagrams": len(layout.diagrams),
                    "missing_tokens": 0,
                    "missing_glyphs": 0,
                    "overflow_warnings": 0,
                    "overlap_warnings": 0,
                    "removed_header_footer": 0,
                    "preserved_page_numbers": [],
                }
            )
            continue

        composed = composer.compose(
            layout,
            doc.pdf_reader,
            save_image_path=out_png,
            save_debug_path=dbg_png,
            create_debug=debug,
            diagram_export_dir=(diagrams_dir if want_diag_export else None),
            total_pages=doc.page_count,
        )
        report = checker.check_page(extracted, layout, composed, defined_doc_references=defined_refs)
        if composed.applied_margin_drifts_px:
            report.metrics["max_margin_drift_px"] = round(
                max(abs(v) for v in composed.applied_margin_drifts_px), 2
            )
        if composed.page_fatigue_level > 0.0:
            report.metrics["page_fatigue_level"] = round(composed.page_fatigue_level, 4)
        image_paths.append(out_png)
        h_val = _sha256_file(out_png)
        hashes[str(out_png)] = h_val
        assets[str(out_png)] = {"kind": "page_png", "sha256": h_val, "bytes": out_png.stat().st_size}

        for art in composed.exported_diagrams:
            rec = {
                "page": art.page_number,
                "diagram_id": art.diagram_id,
                "bbox_pt": [round(v, 2) for v in art.bbox_pt],
                "svg_path": art.svg_path,
                "pdf_path": art.pdf_path,
                "node_count": len(art.nodes),
                "nodes": art.nodes,
            }
            exported_diagram_records.append(rec)
            for kind_name, fpath in (("diagram_svg", art.svg_path), ("diagram_pdf", art.pdf_path)):
                if fpath and Path(fpath).exists():
                    ah = _sha256_file(Path(fpath))
                    hashes[fpath] = ah
                    assets[fpath] = {"kind": kind_name, "sha256": ah, "bytes": Path(fpath).stat().st_size}

        page_warn_list = (
            list(report.overflow_warnings)
            + list(report.overlap_warnings)
            + list(report.empty_region_warnings)
            + list(report.knockout_clipping_warnings)
            + list(report.orphan_reference_warnings)
            + list(report.diagram_label_mismatch_warnings)
            + list(report.ink_density_warnings)
        )
        if page_warn_list:
            block_warnings[str(pnum)] = page_warn_list
        if report.rendering_status == "FAILED":
            errors.append(f"Page {pnum:02d} failed QA checks.")
            problematic_pages.append(pnum)
        elif report.rendering_status == "WARNING":
            warnings.append(f"Page {pnum:02d} reported QA warnings.")
            problematic_pages.append(pnum)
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
                "knockout_warnings": len(report.knockout_clipping_warnings),
                "orphan_reference_warnings": len(report.orphan_reference_warnings),
                "diagram_mismatch_warnings": len(report.diagram_label_mismatch_warnings),
                "ink_density_warnings": len(report.ink_density_warnings),
                "metrics": report.metrics,
                "removed_header_footer": len(composed.removed_header_footer_entries),
                "preserved_page_numbers": composed.preserved_page_numbers,
            }
        )

    saved_pdf_str: str | None = None
    pdf_compression = "none"
    if pdf_path is not None and image_paths:
        exporter = PDFExporter()
        use_gray = bool(cfg.rendering.grayscale_pdf and not cfg.rendering.ghost_mode)
        pdf_compression = "grayscale_8bit_lossless" if use_gray else "rgb_default"
        saved_pdf, _ = exporter.export(image_paths, pdf_path, grayscale=use_gray)
        saved_pdf_str = str(saved_pdf)
        ph = _sha256_file(saved_pdf)
        hashes[saved_pdf_str] = ph
        assets[saved_pdf_str] = {"kind": "output_pdf", "sha256": ph, "bytes": saved_pdf.stat().st_size}

    overall = "FAILED" if errors else ("WARNING" if warnings else "SUCCESS")
    elapsed = round(time.perf_counter() - t0, 3)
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
        manifest={
            "dry_run": False,
            "problematic_pages": problematic_pages,
            "block_warnings": block_warnings,
            "assets": assets,
            "exported_diagrams": exported_diagram_records,
            "resumed_pages": resumed_pages,
            "pdf_compression": pdf_compression,
            "pdf_rebuilt_from_cache": bool(saved_pdf_str and resumed_pages),
            "render_time_s": elapsed,
        },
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
    supersample: int | None = None,
    soft_clamp: bool = False,
    physics: bool = False,
    export_diagrams_svg: bool = False,
    export_diagrams_pdf: bool = False,
    diagram_grid: bool = False,
    diagram_node_indices: bool = False,
    ghost: bool = False,
    trace_opacity: float | None = None,
    dry_run: bool = False,
    preview_dpi: int | None = None,
    resume: bool = False,
    grayscale_pdf: bool = False,
    human_like: bool = False,
    margin_drift_mm: float | None = None,
    lead_in_mm: float | None = None,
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
        supersample=supersample,
        soft_clamp=soft_clamp,
        physics=physics,
        export_diagrams_svg=export_diagrams_svg,
        export_diagrams_pdf=export_diagrams_pdf,
        diagram_grid=diagram_grid,
        diagram_node_indices=diagram_node_indices,
        ghost=ghost,
        trace_opacity=trace_opacity,
        preview_dpi=preview_dpi,
        grayscale_pdf=grayscale_pdf,
        human_like=human_like,
        margin_drift_mm=margin_drift_mm,
        lead_in_mm=lead_in_mm,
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
            dry_run=dry_run,
            resume=resume,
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
    supersample: int | None = None,
    soft_clamp: bool = False,
    physics: bool = False,
    ghost: bool = False,
    trace_opacity: float | None = None,
    dry_run: bool = False,
    preview_dpi: int | None = None,
    resume: bool = False,
    grayscale_pdf: bool = False,
    human_like: bool = False,
    margin_drift_mm: float | None = None,
    lead_in_mm: float | None = None,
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
        supersample=supersample,
        soft_clamp=soft_clamp,
        physics=physics,
        ghost=ghost,
        trace_opacity=trace_opacity,
        preview_dpi=preview_dpi,
        grayscale_pdf=grayscale_pdf,
        human_like=human_like,
        margin_drift_mm=margin_drift_mm,
        lead_in_mm=lead_in_mm,
    )
    stem = (title or "notes").lower().strip().replace(" ", "_")
    stem = "".join(ch for ch in stem if ch.isalnum() or ch in ("_", "-")) or "notes"
    with load_text_document(
        text,
        title=title,
        markdown=markdown,
        page_numbers=page_numbers,
        block_aware=cfg.rendering.block_aware_pagination,
    ) as doc:
        return _render_loaded_document(
            doc,
            cfg,
            preset_name=preset,
            stem=stem,
            output=output,
            pages=None,
            pdf=pdf,
            debug=debug,
            dry_run=dry_run,
            resume=resume,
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


def export_pdf(
    images: str | Path | list[Path],
    output_pdf: str | Path,
    *,
    grayscale: bool = False,
) -> dict[str, Any]:
    """Combine ordered PNG images into an A4 portrait PDF."""
    exporter = PDFExporter()
    saved, count = exporter.export(images, output_pdf, grayscale=grayscale)
    return {
        "status": "SUCCESS",
        "pdf_path": str(saved),
        "page_count": count,
        "sha256": _sha256_file(saved),
    }
