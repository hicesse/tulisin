"""Regression tests for supersampling/fallback, physics realism, vector diagram export, pagination, batch resume, and advanced QA."""

from __future__ import annotations

import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from tulisin.api import render_file, render_text
from tulisin.cli import main as cli_main
from tulisin.config import HumanLayoutConfig, NaturalPhysicsConfig, load_config
from tulisin.converters.text_markdown import (
    DocBlock,
    DocCell,
    DocRun,
    DocTable,
    paginate_doc_blocks,
    parse_markdown_to_blocks,
)
from tulisin.diagram_renderer import apply_soft_luminance_clamp
from tulisin.font_manager import FontManager, PRIMARY_FONT_KEY
from tulisin.models import (
    DiagramPrimitive,
    DiagramRegion,
    ExtractedPage,
    PageLayout,
    TextBlock,
    TextLine,
    TextSpan,
)
from tulisin.natural_diagram import directional_nib_factor
from tulisin.natural_text import (
    PhysicsWritingState,
    canonical_page_fatigue,
    compute_margin_drift_px,
    compute_paragraph_lead_in_px,
    compute_punctuation_micro_variation,
    derive_block_subseed,
)
from tulisin.page_composer import ComposedPageResult
from tulisin.quality_checker import QualityChecker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = PROJECT_ROOT / "examples" / "sample_report.pdf"


def test_supersampling_diagram_aa_and_soft_clamp_determinism(tmp_path: Path) -> None:
    r_base = render_file(SAMPLE_PDF, output=tmp_path / "base", pages="2", seed=42, pdf=False)
    r_ss1 = render_file(
        SAMPLE_PDF, output=tmp_path / "ss1", pages="2", seed=42, pdf=False, supersample=2, soft_clamp=True
    )
    r_ss2 = render_file(
        SAMPLE_PDF, output=tmp_path / "ss2", pages="2", seed=42, pdf=False, supersample=2, soft_clamp=True
    )
    assert r_ss1.status == "SUCCESS"
    assert r_ss1.sha256[r_ss1.image_paths[0]] == r_ss2.sha256[r_ss2.image_paths[0]]
    # Supersampling changes diagram pixels relative to 1x baseline while preserving exact tokens
    assert r_ss1.sha256[r_ss1.image_paths[0]] != r_base.sha256[r_base.image_paths[0]]
    assert r_ss1.pages[0]["missing_tokens"] == 0

    # Verify soft luminance clamp LUT preserves pure black core & smooth intermediate grays
    grad_img = Image.new("RGB", (256, 4), "#FFFFFF")
    px = grad_img.load()
    for x in range(256):
        for y in range(4):
            px[x, y] = (x, x, x)
    clamped = apply_soft_luminance_clamp(grad_img)
    assert clamped.getpixel((0, 0)) == (0, 0, 0)
    assert clamped.getpixel((15, 0)) == (0, 0, 0)
    assert clamped.getpixel((250, 0)) == (255, 255, 255)
    mid = clamped.getpixel((128, 0))[0]
    assert 40 < mid < 200


def test_fallback_calibration_zero_overlap_and_math_number_lock() -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    fm = FontManager(cfg)
    cal = fm.get_fallback_calibration_report()
    assert cal["primary"]["cap_ratio"] > 0.5
    # Verified aligned system fallbacks preserve y_offset_ratio == 0.0
    for name, info in cal["fallbacks"].items():
        if "notosansmath" in name.lower() or "dejavusans" in name.lower():
            assert info["optical_scale"] == pytest.approx(0.94, abs=1e-6)
            assert info["y_offset_ratio"] == pytest.approx(0.0, abs=1e-6)

    # Check all required math & Unicode glyphs render cleanly with zero bounding-box overlap
    formula = "Θ(n²) + Ω(n) ≤ β·⌊log₂ n⌋ → ∞, x¹ + x² + x³ ≥ 0"
    img = Image.new("RGB", (1400, 100), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    x = 20.0
    base_y = 70.0
    boxes: list[tuple[str, float, float, float, float]] = []
    for ch in formula:
        rg = fm.resolve_char(ch, 30, font_key=PRIMARY_FONT_KEY, record=False)
        assert rg.is_missing is False
        if not ch.isspace():
            bb = draw.textbbox((x, base_y + rg.y_offset_px), rg.render_text, font=rg.font, anchor="ls")
            boxes.append((ch, float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
        x += float(rg.font.getlength(rg.render_text)) + (0.55 if not ch.isspace() else 0.0)

    for i in range(len(boxes) - 1):
        a, b = boxes[i], boxes[i + 1]
        ov_x = min(a[3], b[3]) - max(a[1], b[1])
        ov_y = min(a[4], b[4]) - max(a[2], b[2])
        assert not (ov_x > 1.5 and ov_y > 1.5), f"Unexpected overlap between {a[0]!r} and {b[0]!r}"


def test_physics_realism_sag_fatigue_subseed_and_render(tmp_path: Path) -> None:
    pcfg = NaturalPhysicsConfig(enabled=True, baseline_sag_px=1.6, fatigue_word_spacing_decay=0.05)
    st = PhysicsWritingState(pcfg, page_number=1)

    # Row-level sag resets to 0 at start of line, peaks mid-line, and stays 0 on protected math
    assert st.row_baseline_sag(0.0, is_protected=False) == pytest.approx(0.0, abs=1e-6)
    assert st.row_baseline_sag(0.5, is_protected=False) > 1.0
    assert st.row_baseline_sag(0.5, is_protected=True) == 0.0

    # Fatigue gently compresses spacing across line/paragraph and recovers on paragraph reset
    m_start = st.fatigue_word_spacing_mult(0.0, 0.0, is_protected=False)
    for _ in range(6):
        st.advance_line()
    m_late = st.fatigue_word_spacing_mult(1.0, 0.8, is_protected=False)
    assert 0.90 <= m_late < m_start
    assert st.fatigue_word_spacing_mult(1.0, 0.8, is_protected=True) == 1.0
    st.reset_paragraph()
    assert st.fatigue_word_spacing_mult(0.0, 0.0, is_protected=False) == pytest.approx(1.0, abs=1e-6)

    # Per-block deterministic sub-seed
    assert derive_block_subseed(42, 1, "block_3") == derive_block_subseed(42, 1, "block_3")
    assert derive_block_subseed(42, 1, "block_3") != derive_block_subseed(42, 1, "block_4")

    # End-to-end deterministic physics render preserves all tokens
    r1 = render_file(SAMPLE_PDF, output=tmp_path / "p1", seed=42, physics=True, pdf=False)
    r2 = render_file(SAMPLE_PDF, output=tmp_path / "p2", seed=42, physics=True, pdf=False)
    assert r1.status == "SUCCESS"
    assert r1.sha256[r1.image_paths[0]] == r2.sha256[r2.image_paths[0]]
    assert all(p["missing_tokens"] == 0 for p in r1.pages)


def test_vector_diagram_export_svg_pdf_grid_and_ghost_mode(tmp_path: Path) -> None:
    res = render_file(
        SAMPLE_PDF,
        output=tmp_path / "vec_out",
        pages="2",
        seed=42,
        export_diagrams_svg=True,
        export_diagrams_pdf=True,
        diagram_grid=True,
        diagram_node_indices=True,
        ghost=True,
        trace_opacity=0.55,
        pdf=True,
    )
    assert res.status == "SUCCESS"
    assert res.pages[0]["missing_tokens"] == 0
    assert res.pages[0]["missing_glyphs"] == 0

    exported = res.manifest["exported_diagrams"]
    assert len(exported) == 1
    art = exported[0]
    svg_path = Path(art["svg_path"])
    pdf_path = Path(art["pdf_path"])
    assert svg_path.exists() and pdf_path.exists()
    assert art["node_count"] == 3
    assert sorted(n["label"] for n in art["nodes"]) == ["A", "B", "C"]

    # Validate SVG XML, coordinate grid, node indices, and A4 bbox coordinate fidelity
    svg_text = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert 'id="coordinate-grid"' in svg_text
    assert 'id="node-indices"' in svg_text
    bx0, by0, bx1, by1 = art["bbox_pt"]
    for n in art["nodes"]:
        assert bx0 <= n["cx_pt"] <= bx1
        assert by0 <= n["cy_pt"] <= by1

    # Validate standalone vector PDF is exact A4
    with pymupdf.open(pdf_path) as ddoc:
        assert len(ddoc) == 1
        assert abs(ddoc[0].rect.width - 595.28) < 1.5
        assert abs(ddoc[0].rect.height - 841.89) < 1.5

    # Verify ghost mode tinted ink to soft blue-gray (B > R) and remained legible
    arr = np.asarray(Image.open(res.image_paths[0]).convert("RGB"))
    ink_mask = arr.mean(axis=2) < 245
    assert int(ink_mask.sum()) > 1000
    assert float(arr[ink_mask, 2].mean()) > float(arr[ink_mask, 0].mean()) + 8.0


def test_block_aware_pagination_splits_oversized_tables_and_protects_refs() -> None:
    # Build a 45-row table that cannot fit on a single A4 page
    rows = [[DocCell(runs=[DocRun("ID", is_bold=True)], is_header=True), DocCell(runs=[DocRun("Entry", is_bold=True)], is_header=True)]]
    for i in range(1, 46):
        rows.append([DocCell(runs=[DocRun(str(i))]), DocCell(runs=[DocRun(f"Synthetic benchmark row entry number {i}")])])
    blocks = [
        DocBlock(kind="heading", runs=[DocRun("Large Table", is_bold=True)]),
        DocBlock(kind="table", table=DocTable(rows=rows, has_header_row=True)),
        DocBlock(kind="heading", runs=[DocRun("References", is_bold=True)]),
        DocBlock(kind="body", runs=[DocRun("[1] Author One (2024). First synthetic citation.")]),
        DocBlock(kind="body", runs=[DocRun("[2] Author Two (2025). Second synthetic citation.")]),
    ]
    ext_pages, layouts = paginate_doc_blocks(blocks, page_numbers=True, block_aware=True)
    assert len(layouts) >= 2
    # Repeated header row on continuation table chunk
    tables_all = [t for lay in layouts for t in lay.tables]
    assert len(tables_all) >= 2
    assert tables_all[1].has_header_row is True
    assert tables_all[1].cells[0].text == "ID"


def test_dry_run_preview_dpi_resume_seed_equivalence_and_grayscale_pdf(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Dry-run writes zero files and returns valid JSON manifest
    dry_dir = tmp_path / "dry_should_not_exist"
    rc = cli_main(["render", str(SAMPLE_PDF), "-o", str(dry_dir), "--dry-run", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "SUCCESS"
    assert payload["manifest"]["dry_run"] is True
    assert payload["page_count"] == 2
    assert not dry_dir.exists()

    # 2. Low-DPI preview scales dimensions proportionally
    r_prev = render_file(SAMPLE_PDF, output=tmp_path / "prev", preview_dpi=150, seed=42, pdf=False)
    assert r_prev.status == "SUCCESS"
    assert r_prev.pages[0]["dimensions"] == [1240, 1754]
    assert r_prev.pages[0]["dpi"] == [150.0, 150.0]

    # 3. Single-pass vs chunked (--pages 1 + --pages 2) + --resume exact SHA-256 equivalence
    r_single = render_file(SAMPLE_PDF, output=tmp_path / "single", pages="1-2", seed=77, pdf=True)
    chunk_dir = tmp_path / "chunked"
    render_file(SAMPLE_PDF, output=chunk_dir, pages="1", seed=77, pdf=False)
    render_file(SAMPLE_PDF, output=chunk_dir, pages="2", seed=77, pdf=False)
    r_resume = render_file(
        SAMPLE_PDF, output=chunk_dir, pages="1-2", seed=77, pdf=True, resume=True, grayscale_pdf=True
    )
    assert r_resume.manifest["resumed_pages"] == [1, 2]
    for p_single, p_chunk in zip(r_single.image_paths, r_resume.image_paths):
        assert r_single.sha256[p_single] == r_resume.sha256[p_chunk]

    # 4. Grayscale PDF is valid A4 and smaller than ReportLab RGB PDF
    assert Path(r_resume.pdf_path).stat().st_size < Path(r_single.pdf_path).stat().st_size


def test_advanced_qa_detects_knockout_orphan_refs_diagram_mismatch_and_density(tmp_path: Path) -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    fm = FontManager(cfg)
    checker = QualityChecker(cfg, fm)

    # Synthetic page with:
    # - inline citation [9] where only [1] is defined (orphan ref)
    # - arrow path "S -> Z" where diagram only has nodes S and A (label mismatch)
    # - knockout zone on blank white patch (possible over-clipping)
    # - ink right at pixel x=2 (margin clipping)
    b0 = TextBlock(
        block_id=0,
        bbox=(40, 80, 500, 110),
        lines=[TextLine((40, 80, 500, 110), [TextSpan("Path S -> Z cites [1] and [9].", (40, 80, 500, 110), (40, 100), "F", 10, 0, 0)])],
        role="body",
    )
    b1 = TextBlock(
        block_id=1,
        bbox=(40, 140, 500, 160),
        lines=[TextLine((40, 140, 500, 160), [TextSpan("[1] Valid reference entry.", (40, 140, 500, 160), (40, 155), "F", 10, 0, 0)])],
        role="body",
    )
    b2 = TextBlock(
        block_id=2,
        bbox=(40, 170, 500, 190),
        lines=[TextLine((40, 170, 500, 190), [TextSpan("[3] Skipped ref 2.", (40, 170, 500, 190), (40, 185), "F", 10, 0, 0)])],
        role="body",
    )
    diag = DiagramRegion(
        diagram_id=0,
        bbox=(40, 220, 400, 400),
        reconstructible=True,
        status="HANDWRITTEN",
        primitives=[
            DiagramPrimitive(kind="circle", bbox=(80, 260, 120, 300), fill_white=True),
            DiagramPrimitive(kind="text_label", bbox=(90, 270, 110, 290), label="S"),
            DiagramPrimitive(kind="circle", bbox=(200, 260, 240, 300), fill_white=True),
            DiagramPrimitive(kind="text_label", bbox=(210, 270, 230, 290), label="A"),
        ],
    )
    ext = ExtractedPage(
        page_number=1,
        width_pt=595.28,
        height_pt=841.89,
        rotation=0,
        blocks=[b0, b1, b2],
        raw_text="Path S -> Z cites [1] and [9].\n[1] Valid reference entry.\n[3] Skipped ref 2.",
    )
    lay = PageLayout(
        page_number=1,
        width_pt=595.28,
        height_pt=841.89,
        blocks=[b0, b1, b2],
        diagrams=[diag],
    )

    canvas = Image.new("RGB", (cfg.page.width, cfg.page.height), "#FFFFFF")
    # Paint margin-edge ink to trigger margin clipping warning
    ImageDraw.Draw(canvas).rectangle([0, 0, 10, 40], fill="#000000")
    composed = ComposedPageResult(
        page_number=1,
        image=canvas,
        output_path=None,
        debug_image=None,
        debug_path=None,
        rendered_text_chunks=[ext.raw_text],
        diagram_knockout_zones=[(500.0, 500.0, 20.0, 14.0)],  # blank interior -> over-clipping warning
    )

    defined = checker.collect_document_defined_references([lay])
    rep = checker.check_page(ext, lay, composed, defined_doc_references=defined)
    assert rep.knockout_clipping_warnings
    assert any("9" in w for w in rep.orphan_reference_warnings)
    assert any("2" in w for w in rep.orphan_reference_warnings)
    assert any("Z" in w for w in rep.diagram_label_mismatch_warnings)
    assert any("outer page edge" in w for w in rep.ink_density_warnings)
    assert rep.rendering_status == "WARNING"


def test_human_layout_margin_drift_lead_in_and_print_bounds(tmp_path: Path) -> None:
    hl = HumanLayoutConfig(enabled=True, margin_drift_mm=1.8, paragraph_lead_in_mm=2.0)
    max_drift_px = 1.8 * (300.0 / 25.4)
    drifts = [
        compute_margin_drift_px(hl, master_seed=42, page_number=p, block_id=b, y_norm=b / 10.0, dpi=300)
        for p in range(1, 5)
        for b in range(10)
    ]
    assert all(abs(d) <= max_drift_px + 1e-6 for d in drifts)
    assert any(abs(d) > 2.0 for d in drifts)
    # Deterministic for identical seed/page/block
    assert compute_margin_drift_px(hl, master_seed=42, page_number=2, block_id=3, y_norm=0.4, dpi=300) == (
        compute_margin_drift_px(hl, master_seed=42, page_number=2, block_id=3, y_norm=0.4, dpi=300)
    )
    lead_px = compute_paragraph_lead_in_px(hl, master_seed=42, page_number=1, block_id=2, dpi=300)
    assert 0.0 < lead_px <= 2.0 * (300.0 / 25.4) + 1e-6

    # Invalid margin_drift_mm > 2.0 rejected cleanly
    with pytest.raises(ValueError, match="margin_drift_mm"):
        render_file(SAMPLE_PDF, output=tmp_path / "bad", margin_drift_mm=3.5)

    # Full render with --human-like stays inside print bounds (0 overflow, 0 overlap, deterministic)
    r1 = render_file(SAMPLE_PDF, output=tmp_path / "hl1", seed=42, human_like=True, pdf=False)
    r2 = render_file(SAMPLE_PDF, output=tmp_path / "hl2", seed=42, human_like=True, pdf=False)
    assert r1.status == "SUCCESS"
    assert r1.sha256[r1.image_paths[0]] == r2.sha256[r2.image_paths[0]]
    assert all(p["overflow_warnings"] == 0 and p["overlap_warnings"] == 0 for p in r1.pages)
    assert all(p["missing_tokens"] == 0 and p["missing_glyphs"] == 0 for p in r1.pages)


def test_punctuation_list_markers_micro_variation_respects_math_lock(tmp_path: Path) -> None:
    rng = random.Random(42)
    dx, dy, rad = compute_punctuation_micro_variation("•", rng, is_list_marker=True, is_protected_math=False)
    assert abs(dx) <= 1.1 and abs(dy) <= 0.85 and 0.91 <= rad <= 1.09
    bdx, bdy, brad = compute_punctuation_micro_variation("[", rng, is_ref_bracket=True, is_protected_math=False)
    assert abs(bdx) <= 0.55 and abs(bdy) <= 0.65 and brad == 1.0
    # Protected math / digits must NEVER perturb
    assert compute_punctuation_micro_variation("5", rng, is_protected_math=True) == (0.0, 0.0, 1.0)
    assert compute_punctuation_micro_variation("≤", rng, is_protected_math=True) == (0.0, 0.0, 1.0)

    md = (
        "# Reference & Step List\n\n"
        "- First bullet with weight 42 and formula O(n log n).\n"
        "- Second bullet referencing [1] and [2].\n\n"
        "1. Step one checks x² + y² = r².\n"
        "2. Step two confirms β = 10 and Θ(n).\n\n"
        "[1] Author A (2024). First Reference Title.\n\n"
        "[2] Author B (2025). Second Reference Title.\n"
    )
    res = render_text(md, output=tmp_path / "punct_hl.pdf", seed=42, human_like=True)
    assert res.status == "SUCCESS"
    assert all(p["missing_tokens"] == 0 and p["missing_glyphs"] == 0 for p in res.pages)


def test_directional_graph_stroke_raster_vector_sync(tmp_path: Path) -> None:
    # Directional nib varies smoothly with stroke orientation
    f_horiz = directional_nib_factor(100.0, 0.0)
    f_diag_pos = directional_nib_factor(100.0, 70.0)   # nearly parallel to 35 deg nib -> thinner
    f_diag_neg = directional_nib_factor(70.0, -100.0)  # nearly perpendicular to 35 deg nib -> fuller
    assert 0.88 <= f_diag_pos < f_diag_neg <= 1.16
    assert 0.88 <= f_horiz <= 1.16

    r_hl = render_file(
        SAMPLE_PDF,
        output=tmp_path / "dir_vec",
        pages="2",
        seed=42,
        human_like=True,
        supersample=2,
        soft_clamp=True,
        export_diagrams_svg=True,
        export_diagrams_pdf=True,
        diagram_grid=True,
        diagram_node_indices=True,
        pdf=False,
    )
    assert r_hl.status == "SUCCESS"
    assert r_hl.pages[0]["knockout_warnings"] == 0
    assert r_hl.pages[0]["missing_tokens"] == 0
    art = r_hl.manifest["exported_diagrams"][0]
    svg_text = Path(art["svg_path"]).read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert root.attrib.get("data-directional-stroke") == "true"
    assert 'id="coordinate-grid"' in svg_text
    assert 'id="node-indices"' in svg_text
    with pymupdf.open(art["pdf_path"]) as ddoc:
        assert len(ddoc) == 1


def test_canonical_cross_page_fatigue_cap_and_resume_cache_equivalence(tmp_path: Path) -> None:
    # 1. Cross-page fatigue saturates strictly <= cap even on page 50
    f1 = canonical_page_fatigue(1, total_pages=50, max_cap=0.35)
    f6 = canonical_page_fatigue(6, total_pages=50, max_cap=0.35)
    f12 = canonical_page_fatigue(12, total_pages=50, max_cap=0.35)
    f50 = canonical_page_fatigue(50, total_pages=50, max_cap=0.35)
    assert f1 == 0.0
    assert 0.0 < f6 <= 0.35
    assert 0.0 < f12 <= 0.35
    assert 0.0 < f50 <= 0.35

    pcfg = NaturalPhysicsConfig(enabled=True, fatigue_enabled=True, fatigue_word_spacing_decay=0.05)
    st50 = PhysicsWritingState(pcfg, page_number=50, total_pages=50, cross_page_fatigue=True, cross_page_fatigue_cap=0.35)
    assert st50.fatigue_word_spacing_mult(1.0, 1.0, is_protected=False) >= 0.90

    # 2. Single-pass vs chunked + --resume exact SHA-256 equivalence with --human-like active
    r_single = render_file(SAMPLE_PDF, output=tmp_path / "hl_single", pages="1-2", seed=55, human_like=True, pdf=True)
    chunk_dir = tmp_path / "hl_chunk"
    r_p1 = render_file(SAMPLE_PDF, output=chunk_dir, pages="1", seed=55, human_like=True, pdf=False)
    r_p2 = render_file(SAMPLE_PDF, output=chunk_dir, pages="2", seed=55, human_like=True, pdf=False)
    p1_path = Path(r_p1.image_paths[0])
    p2_path = Path(r_p2.image_paths[0])
    mtime1_before = p1_path.stat().st_mtime_ns
    mtime2_before = p2_path.stat().st_mtime_ns

    r_resumed = render_file(
        SAMPLE_PDF, output=chunk_dir, pages="1-2", seed=55, human_like=True, pdf=True, resume=True, grayscale_pdf=True
    )
    assert r_resumed.manifest["resumed_pages"] == [1, 2]
    assert r_resumed.manifest["pdf_compression"] == "grayscale_8bit_lossless"
    assert r_resumed.manifest["pdf_rebuilt_from_cache"] is True
    # Verify cached PNGs were genuinely reused (mtimes unchanged) and PDF was built cleanly
    assert p1_path.stat().st_mtime_ns == mtime1_before
    assert p2_path.stat().st_mtime_ns == mtime2_before
    assert Path(r_resumed.pdf_path).exists()
    with pymupdf.open(r_resumed.pdf_path) as pdf_doc:
        assert len(pdf_doc) == 2
    for ps, pc in zip(r_single.image_paths, r_resumed.image_paths):
        assert r_single.sha256[ps] == r_resumed.sha256[pc]


def test_docx_non_regression_with_human_like_and_contact_sheet_utility(tmp_path: Path) -> None:
    sample_docx = PROJECT_ROOT / "examples" / "sample_document.docx"
    r_def = render_file(sample_docx, output=tmp_path / "docx_def", seed=42, pdf=False)
    r_hl = render_file(sample_docx, output=tmp_path / "docx_hl", seed=42, human_like=True, pdf=False)
    assert r_def.status == "SUCCESS"
    assert r_hl.status == "SUCCESS"
    assert r_def.pages[0]["missing_tokens"] == 0
    assert r_hl.pages[0]["missing_tokens"] == 0

    # Verify contact sheet utility produces crisp 100% crop PNG
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "examples"))
    from compare_presets import build_contact_sheet

    p1 = Path(r_def.image_paths[0])
    p2 = Path(r_hl.image_paths[0])
    cs = build_contact_sheet([("default", p1, p1), ("human_like", p2, p2)], tmp_path / "cs.png")
    assert cs.exists()
    with Image.open(cs) as im:
        assert im.width > 1200 and im.height > 1000

