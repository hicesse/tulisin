"""PageComposer: maps PDF layout onto A4 300 DPI canvas with natural spacing and content alignment."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from tulisin.config import AppConfig
from tulisin.diagram_renderer import DiagramRenderer
from tulisin.font_manager import (
    PRIMARY_FONT_KEY,
    FontManager,
    is_eligible_prose_block,
    is_protected_token,
)
from tulisin.models import (
    BBox,
    CalloutBox,
    DiagramRegion,
    HorizontalRule,
    PageLayout,
    RenderedBox,
    TableRegion,
    TextBlock,
)
from tulisin.pdf_reader import PDFReader
from tulisin.natural_text import (
    PhysicsWritingState,
    TextOrientationPlanner,
    TextSpacingPlanner,
    compute_margin_drift_px,
    compute_paragraph_lead_in_px,
)
from tulisin.table_renderer import TableRenderer, draw_hand_drawn_line, draw_hand_drawn_rect
from tulisin.text_renderer import RenderTextResult, StyledRun, TextRenderer
from tulisin.vector_exporter import ExportedDiagramArtifact, export_diagram_pdf, export_diagram_svg


_CALLOUT_BREAK_START_RE = None
_REF_START_RE = re.compile(r"^\[\d+\]\s+")
_PAGE_NUMBER_RE = re.compile(
    r"^(?:Page\s+\d+(?:\s+of\s+\d+)?|\d+\s*/\s*\d+|[-–—]\s*\d+\s*[-–—]|\d{1,4})$",
    re.IGNORECASE,
)


def _matches_any_pattern(text: str, patterns: list[str] | tuple[str, ...] | None) -> bool:
    """Match text against case-insensitive substrings or regexes (empty patterns matches all non-empty text)."""
    stripped = text.strip()
    if not stripped:
        return False
    if not patterns:
        return True
    low = stripped.lower()
    for pat in patterns:
        p = pat.strip()
        if not p:
            continue
        if p.lower() in low:
            return True
        try:
            if re.search(p, stripped, re.IGNORECASE):
                return True
        except re.error:
            continue
    return False


def is_page_number_text(text: str) -> bool:
    """Return True if text matches a common standalone page number pattern."""
    return bool(_PAGE_NUMBER_RE.match(text.strip()))


def is_decorative_header_text(text: str, patterns: list[str] | tuple[str, ...] | None = None) -> bool:
    """Return True if a running header block matches configured decorative patterns (or any header when empty)."""
    return _matches_any_pattern(text, patterns)


def is_decorative_footer_text(text: str, patterns: list[str] | tuple[str, ...] | None = None) -> bool:
    """Return True if a non-page-number running footer block matches configured decorative patterns."""
    if is_page_number_text(text):
        return False
    return _matches_any_pattern(text, patterns)


def _bboxes_overlap(a: BBox, b: BBox, min_overlap: float = 0.5) -> bool:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    return (ix1 - ix0) > min_overlap and (iy1 - iy0) > min_overlap


def detect_reference_block_ids(blocks: list[TextBlock]) -> set[int]:
    """Identify numbered reference entry blocks and their hanging-indented continuations."""
    ref_ids: set[int] = set()
    in_ref = False
    ref_x0 = 0.0
    prev_y1 = 0.0
    for b in sorted(blocks, key=lambda blk: (blk.bbox[1], blk.bbox[0])):
        if _REF_START_RE.match(b.text.lstrip()):
            ref_ids.add(b.block_id)
            in_ref = True
            ref_x0 = b.bbox[0]
            prev_y1 = b.bbox[3]
        elif (
            in_ref
            and b.role in ("body", "list_item")
            and b.bbox[0] >= ref_x0 + 8.0
            and (b.bbox[1] - prev_y1) <= 24.0
        ):
            ref_ids.add(b.block_id)
            prev_y1 = max(prev_y1, b.bbox[3])
        else:
            in_ref = False
    return ref_ids


def _starts_structured_callout_line(text: str) -> bool:
    s = text.lstrip()
    return (
        s.startswith("•")
        or s.startswith("=")
        or s.startswith("where ")
        or (len(s) >= 3 and s[0] == "F" and s[1].isdigit() and s[2] == ":")
    )


def _join_hyphen_no_space(prev_runs: list[StyledRun], next_text: str) -> bool:
    if not prev_runs or not next_text:
        return False
    pt = prev_runs[-1].text
    return pt.endswith("-") and not pt.endswith(" -") and next_text[0].isalnum()


@dataclass
class ComposedPageResult:
    page_number: int
    image: Image.Image
    output_path: Path | None
    debug_image: Image.Image | None
    debug_path: Path | None
    rendered_boxes: list[RenderedBox] = field(default_factory=list)
    rendered_text_chunks: list[str] = field(default_factory=list)
    overflow_warnings: list[str] = field(default_factory=list)
    applied_rotations: list[float] = field(default_factory=list)
    applied_baselines: list[float] = field(default_factory=list)
    applied_char_rotations: list[float] = field(default_factory=list)
    applied_word_rotations: list[float] = field(default_factory=list)
    applied_line_rotations: list[float] = field(default_factory=list)
    applied_char_spacing_mults: list[float] = field(default_factory=list)
    applied_word_spacing_mults: list[float] = field(default_factory=list)
    applied_line_spacing_mults: list[float] = field(default_factory=list)
    removed_header_footer_entries: list[dict[str, Any]] = field(default_factory=list)
    preserved_page_numbers: list[str] = field(default_factory=list)
    diagram_knockout_zones: list[tuple[float, float, float, float]] = field(default_factory=list)
    exported_diagrams: list[ExportedDiagramArtifact] = field(default_factory=list)
    applied_margin_drifts_px: list[float] = field(default_factory=list)
    page_fatigue_level: float = 0.0


def _apply_trace_or_ghost_guide(
    canvas: Image.Image,
    *,
    ghost_mode: bool,
    trace_opacity: float,
    ghost_color: str,
) -> Image.Image:
    """Apply print/copy-friendly ghost tint or reduced trace opacity without altering glyph geometry."""
    op = max(0.05, min(1.0, float(trace_opacity)))
    if not ghost_mode and op >= 0.999:
        return canvas
    gray = canvas.convert("L")
    if ghost_mode:
        tinted = ImageOps.colorize(gray, black=ghost_color, white="#FFFFFF")
        if op < 0.999:
            white = Image.new("RGB", tinted.size, "#FFFFFF")
            return Image.blend(white, tinted, alpha=op)
        return tinted
    white = Image.new("RGB", canvas.size, "#FFFFFF")
    return Image.blend(white, canvas.convert("RGB"), alpha=op)


class PageComposer:
    """Reconstructs a full PageLayout on an A4 portrait white canvas in pure black ink."""

    def __init__(self, config: AppConfig, font_manager: FontManager) -> None:
        self.config = config
        self.font_manager = font_manager
        self.text_renderer = TextRenderer(config, font_manager)
        self.table_renderer = TableRenderer(config, self.text_renderer)
        self.diagram_renderer = DiagramRenderer(config, self.text_renderer)

    def compose(
        self,
        layout: PageLayout,
        pdf_reader: PDFReader | None = None,
        *,
        save_image_path: Path | None = None,
        save_debug_path: Path | None = None,
        create_debug: bool | None = None,
        diagram_export_dir: Path | None = None,
        total_pages: int = 1,
    ) -> ComposedPageResult:
        self.font_manager.reset_tracking()
        pc = self.config.page
        canvas = Image.new("RGB", (pc.width, pc.height), pc.background)
        draw = ImageDraw.Draw(canvas)

        scale_x = pc.width / max(1.0, layout.width_pt)
        scale_y = pc.height / max(1.0, layout.height_pt)
        dpi_scale = pc.dpi / 300.0

        rng = random.Random(self.config.handwriting.random_seed + layout.page_number * 10007)
        hw_on = self.config.handwriting.enabled
        wobble = self.config.handwriting.stroke_wobble if hw_on else 0.0
        thick_var = self.config.handwriting.line_thickness_variation if hw_on else 0.0

        margin_left = float(pc.margins.left)
        margin_right = float(pc.margins.right)
        margin_bottom = float(pc.margins.bottom)
        usable_right = pc.width - margin_right
        footer_reserve_y = pc.height - margin_bottom - 52.0 * dpi_scale

        # Compute consistent horizontal content bounds from source page elements so header,
        # tables, callouts, headings, rules, and footer align cleanly to one vertical grid.
        all_bboxes: list[BBox] = (
            [h.bbox for h in layout.header_blocks]
            + [b.bbox for b in layout.blocks]
            + [c.bbox for c in layout.callouts]
            + [t.bbox for t in layout.tables]
            + [d.bbox for d in layout.diagrams]
            + [r.bbox for r in layout.rules]
        )
        if all_bboxes:
            content_left = max(margin_left, min(bb[0] for bb in all_bboxes) * scale_x)
            content_right = min(usable_right, max(bb[2] for bb in all_bboxes) * scale_x)
        else:
            content_left = margin_left
            content_right = usable_right

        rendered_boxes: list[RenderedBox] = []
        rendered_chunks: list[str] = []
        overflow_warnings: list[str] = []
        applied_rotations: list[float] = []
        applied_baselines: list[float] = []
        applied_char_rotations: list[float] = []
        applied_word_rotations: list[float] = []
        applied_line_rotations: list[float] = []
        applied_char_spacing_mults: list[float] = []
        applied_word_spacing_mults: list[float] = []
        applied_line_spacing_mults: list[float] = []
        removed_header_footer_entries: list[dict[str, Any]] = []
        preserved_page_numbers: list[str] = []
        diagram_knockout_zones: list[tuple[float, float, float, float]] = []
        exported_diagrams: list[ExportedDiagramArtifact] = []
        applied_margin_drifts_px: list[float] = []
        hl_cfg = self.config.human_layout
        physics_state = (
            PhysicsWritingState(
                self.config.natural_physics,
                page_number=layout.page_number,
                total_pages=total_pages,
                cross_page_fatigue=bool(hl_cfg.enabled and hl_cfg.cross_page_fatigue),
                cross_page_fatigue_cap=hl_cfg.cross_page_fatigue_cap,
            )
            if self.config.natural_physics.enabled
            else None
        )

        hf_cfg = self.config.header_footer_cleanup
        content_bboxes: list[BBox] = (
            [b.bbox for b in layout.blocks]
            + [c.bbox for c in layout.callouts]
            + [t.bbox for t in layout.tables]
            + [d.bbox for d in layout.diagrams]
        )

        ori_planner = (
            TextOrientationPlanner(
                self.config.natural_orientation,
                random.Random(self.config.natural_orientation.seed + layout.page_number * 10009),
            )
            if self.config.natural_orientation.enabled
            else None
        )
        sp_planner = (
            TextSpacingPlanner(
                self.config.natural_spacing,
                random.Random(self.config.natural_spacing.seed + layout.page_number * 10037),
            )
            if self.config.natural_spacing.enabled
            else None
        )

        def _collect_text_telemetry(tr: RenderTextResult) -> None:
            applied_rotations.extend(tr.applied_rotations)
            applied_baselines.extend(tr.applied_baselines)
            applied_char_rotations.extend(tr.applied_char_rotations)
            applied_word_rotations.extend(tr.applied_word_rotations)
            applied_line_rotations.extend(tr.applied_line_rotations)
            applied_char_spacing_mults.extend(tr.applied_char_spacing_mults)
            applied_word_spacing_mults.extend(tr.applied_word_spacing_mults)
            applied_line_spacing_mults.extend(tr.applied_line_spacing_mults)

        # Plan coherent whole-block fonts for prose-heavy non-table blocks in Natural mode
        planned_block_fonts: dict[str, str] = {}
        if self.config.is_natural_mode():
            def _plain_prose_char_count(txt: str) -> int:
                return sum(
                    len(tok)
                    for tok in txt.split()
                    if not is_protected_token(tok)
                )

            eligible_prose_units: list[tuple[str, str, int]] = []
            locked_roles = {"eyebrow", "math", "heading", "subheading", "title", "header"}
            for blk in layout.blocks:
                if blk.role not in locked_roles and is_eligible_prose_block(blk.text):
                    eligible_prose_units.append((f"block_{blk.block_id}", blk.role, _plain_prose_char_count(blk.text)))
            for cbox in layout.callouts:
                if cbox.is_banner:
                    continue
                ctext = " ".join(b.text for b in cbox.blocks)
                if is_eligible_prose_block(ctext):
                    eligible_prose_units.append((f"callout_{cbox.box_id}", "callout_body", _plain_prose_char_count(ctext)))
            for fblk in layout.footer_blocks:
                if (
                    hf_cfg.enabled
                    and hf_cfg.remove_decorative_footers
                    and is_decorative_footer_text(fblk.text, hf_cfg.footer_patterns)
                    and not is_page_number_text(fblk.text)
                ):
                    continue
                if fblk.bbox[0] <= layout.width_pt * 0.55 and is_eligible_prose_block(fblk.text):
                    eligible_prose_units.append((f"footer_{fblk.block_id}", "footer", _plain_prose_char_count(fblk.text)))

            # Only invoke stratified page-level block planning when the page has substantial non-table prose
            if len(eligible_prose_units) >= 4 and sum(u[2] for u in eligible_prose_units) >= 400:
                planned_block_fonts = self.font_manager.plan_block_fonts(eligible_prose_units, rng)

        fc_cfg = self.config.natural_font_consistency
        resolved_pref_font = (
            fc_cfg.preferred_font
            if fc_cfg.preferred_font in self.font_manager.handwriting_fonts
            else PRIMARY_FONT_KEY
        )
        ref_block_ids = (
            detect_reference_block_ids(layout.blocks)
            if (fc_cfg.enabled and fc_cfg.lock_references)
            else set()
        )

        cursor_y = float(pc.margins.top)
        prev_orig_y1: float | None = None

        # Render optional top running header cleanly aligned left & right (Pages 2–24)
        if layout.header_blocks:
            kept_headers: list[TextBlock] = []
            removed_headers: list[TextBlock] = []
            if hf_cfg.enabled and hf_cfg.remove_decorative_headers:
                for hblk in layout.header_blocks:
                    if is_decorative_header_text(hblk.text, hf_cfg.header_patterns):
                        if any(_bboxes_overlap(hblk.bbox, cb) for cb in content_bboxes):
                            overflow_warnings.append(
                                f"Header {hblk.block_id} overlaps content bbox; kept for safety: {hblk.text!r}."
                            )
                            kept_headers.append(hblk)
                        else:
                            removed_headers.append(hblk)
                            removed_header_footer_entries.append(
                                {
                                    "kind": "header",
                                    "block_id": hblk.block_id,
                                    "text": hblk.text,
                                    "bbox": [float(v) for v in hblk.bbox],
                                    "reason": "decorative_header",
                                }
                            )
                    else:
                        kept_headers.append(hblk)
            else:
                kept_headers = list(layout.header_blocks)

            hdr_y = max(68.0 * dpi_scale, min(b.bbox[1] for b in layout.header_blocks) * scale_y)
            hdr_size = self.config.font.footer_size
            if not kept_headers and removed_headers:
                if not hf_cfg.remove_decorative_rules:
                    draw_hand_drawn_line(
                        draw,
                        (content_left, hdr_y + hdr_size * 1.15 + 10.0 * dpi_scale),
                        (content_right, hdr_y + hdr_size * 1.15 + 10.0 * dpi_scale),
                        rng,
                        ink=pc.ink,
                        width=1.8,
                        wobble=wobble * 0.75,
                        thickness_variation=thick_var,
                    )
                cursor_y = hdr_y + hdr_size * 1.15 + 28.0 * dpi_scale
                prev_orig_y1 = max(b.bbox[3] for b in layout.header_blocks)
            else:
                hdr_w = content_right - content_left
                hdr_bottom = hdr_y
                for hblk in kept_headers:
                    runs = self._block_to_runs(hblk)
                    is_right = hblk.bbox[0] > layout.width_pt * 0.48
                    h_res = self.text_renderer.render_runs(
                        canvas,
                        runs,
                        content_left,
                        hdr_y,
                        max_width_px=hdr_w if is_right else hdr_w * 0.60,
                        size_px=hdr_size,
                        rng=rng,
                        align="right" if is_right else "left",
                        allow_rotation=True,
                        rotation_category="headings",
                        role="header",
                        allow_secondary_fonts=False,
                        orientation_planner=ori_planner,
                        spacing_planner=sp_planner,
                    )
                    _collect_text_telemetry(h_res)
                    rendered_boxes.append(
                        RenderedBox(
                            element_type="header",
                            element_id=f"header_{hblk.block_id}",
                            bbox=h_res.bbox,
                            container_bbox=(content_left, hdr_y, content_right, hdr_y + 60.0 * dpi_scale),
                            text=h_res.rendered_text,
                            overflowed=h_res.overflowed_x or h_res.overflowed_y,
                            overflow_detail=h_res.overflow_detail,
                        )
                    )
                    if h_res.overflowed_x or h_res.overflowed_y:
                        overflow_warnings.append(f"Header {hblk.block_id}: {h_res.overflow_detail}")
                    rendered_chunks.append(h_res.rendered_text)
                    hdr_bottom = max(hdr_bottom, h_res.end_y)
                if not (hf_cfg.enabled and hf_cfg.remove_decorative_rules):
                    draw_hand_drawn_line(
                        draw,
                        (content_left, hdr_bottom + 10.0 * dpi_scale),
                        (content_right, hdr_bottom + 10.0 * dpi_scale),
                        rng,
                        ink=pc.ink,
                        width=1.8,
                        wobble=wobble * 0.75,
                        thickness_variation=thick_var,
                    )
                cursor_y = hdr_bottom + 28.0 * dpi_scale
                prev_orig_y1 = max(b.bbox[3] for b in layout.header_blocks)

        # Gather flow items sorted by original PDF top coordinate y0
        flow_items: list[tuple[float, float, str, Any]] = []
        for blk in layout.blocks:
            flow_items.append((blk.bbox[1], blk.bbox[3], "block", blk))
        for cbox in layout.callouts:
            flow_items.append((cbox.bbox[1], cbox.bbox[3], "callout", cbox))
        if self.config.rendering.render_tables:
            for tbl in layout.tables:
                flow_items.append((tbl.bbox[1], tbl.bbox[3], "table", tbl))
        if self.config.rendering.render_diagrams:
            for diag in layout.diagrams:
                flow_items.append((diag.bbox[1], diag.bbox[3], "diagram", diag))
        for rule in layout.rules:
            if hf_cfg.enabled and hf_cfg.remove_decorative_rules:
                if hf_cfg.remove_decorative_headers and rule.bbox[1] <= 55.0:
                    continue
                if hf_cfg.remove_decorative_footers and rule.bbox[1] >= layout.height_pt - 55.0:
                    continue
            flow_items.append((rule.bbox[1], rule.bbox[3], "rule", rule))

        flow_items.sort(key=lambda it: (it[0], 0 if it[2] != "rule" else 1))

        # Group consecutive horizontally-disjoint flow items sharing the same PDF y-band into side-by-side rows
        grouped_rows: list[list[tuple[float, float, str, Any]]] = []
        for entry in flow_items:
            ey0, ey1, ekind, eitem = entry
            ex0, _, ex1, _ = eitem.bbox
            if grouped_rows and ekind != "rule":
                cur_row = grouped_rows[-1]
                ref_y0 = cur_row[0][0]
                if (
                    abs(ey0 - ref_y0) <= 8.0
                    and all(rk != "rule" for _, _, rk, _ in cur_row)
                    and all(
                        (ex1 <= ritem.bbox[0] + 4.0 or ritem.bbox[2] <= ex0 + 4.0)
                        for _, _, _, ritem in cur_row
                    )
                ):
                    cur_row.append(entry)
                    continue
            grouped_rows.append([entry])

        for row in grouped_rows:
            row.sort(key=lambda it: it[3].bbox[0])
            is_sbs_row = len(row) > 1
            row_orig_y0 = min(it[0] for it in row)
            row_orig_y1 = max(it[1] for it in row)
            mapped_y0 = row_orig_y0 * scale_y

            # Preserve the source PDF's exact vertical gap between consecutive elements rather than
            # leaving unintentional dead gaps when a block wraps onto fewer lines than printed text.
            if prev_orig_y1 is None:
                start_y = max(float(pc.margins.top), mapped_y0)
            else:
                orig_gap_px = max(0.0, (row_orig_y0 - prev_orig_y1) * scale_y)
                # Keep natural breathing room (minimum 12px for text blocks, 8px for rules)
                min_gap = (8.0 if (not is_sbs_row and row[0][2] == "rule") else 14.0) * dpi_scale
                start_y = cursor_y + max(min_gap, orig_gap_px)

            row_end_y = cursor_y
            for orig_y0, orig_y1, kind, item in row:
                if kind == "rule":
                    rule: HorizontalRule = item
                    ry = start_y
                    rx0 = max(content_left, rule.bbox[0] * scale_x)
                    rx1 = min(content_right, rule.bbox[2] * scale_x)
                    draw_hand_drawn_line(
                        draw,
                        (rx0, ry),
                        (rx1, ry),
                        rng,
                        ink=pc.ink,
                        width=max(2.0, min(3.2, rule.thickness * 1.4)),
                        wobble=wobble * 0.85,
                        thickness_variation=thick_var,
                    )
                    row_end_y = max(row_end_y, ry + 6.0)
                    continue

                if kind == "block":
                    blk: TextBlock = item
                    # Align top-level headings/titles/eyebrows cleanly to content_left when close to it
                    raw_x0 = max(content_left, blk.bbox[0] * scale_x)
                    bx0 = content_left if abs(raw_x0 - content_left) < 42.0 else raw_x0
                    lead_in_px = 0.0
                    is_ref_blk_pre = blk.block_id in ref_block_ids
                    if (
                        hl_cfg.enabled
                        and not is_sbs_row
                        and blk.role in ("body", "list_item")
                        and not is_ref_blk_pre
                    ):
                        y_norm = max(0.0, min(1.0, start_y / max(1.0, float(pc.height))))
                        drift_px = compute_margin_drift_px(
                            hl_cfg,
                            master_seed=self.config.handwriting.random_seed,
                            page_number=layout.page_number,
                            block_id=blk.block_id,
                            y_norm=y_norm,
                            dpi=pc.dpi,
                        )
                        min_safe_x = max(24.0 * dpi_scale, margin_left * 0.70)
                        max_safe_x = max(min_safe_x, content_right - 160.0 * dpi_scale)
                        drifted_x0 = max(min_safe_x, min(max_safe_x, bx0 + drift_px))
                        applied_margin_drifts_px.append(drifted_x0 - bx0)
                        bx0 = drifted_x0
                        if blk.role == "body" and len(blk.text.strip()) >= 45:
                            lead_in_px = compute_paragraph_lead_in_px(
                                hl_cfg,
                                master_seed=self.config.handwriting.random_seed,
                                page_number=layout.page_number,
                                block_id=blk.block_id,
                                dpi=pc.dpi,
                            )
                    if is_sbs_row:
                        max_w = max(80.0, min(content_right, blk.bbox[2] * scale_x) - bx0)
                    else:
                        max_w = max(80.0, content_right - bx0)

                    size_px = self.font_manager.size_for_role(blk.role, blk.max_font_size, scale_x=scale_x)
                    runs = self._block_to_runs(blk)

                    if blk.role == "heading":
                        if blk.has_left_accent:
                            # Clean hand-drawn vertical left accent bar aligned precisely to content_left
                            bar_x = content_left + 2.0
                            text_x0 = content_left + 20.0
                            max_w = max(
                                80.0,
                                (min(content_right, blk.bbox[2] * scale_x) if is_sbs_row else content_right) - text_x0,
                            )
                            res = self.text_renderer.render_runs(
                                canvas,
                                runs,
                                text_x0,
                                start_y,
                                max_width_px=max_w,
                                size_px=size_px,
                                rng=rng,
                                max_y=footer_reserve_y,
                                allow_rotation=True,
                                rotation_category="headings",
                                role="heading",
                                allow_secondary_fonts=False,
                                orientation_planner=ori_planner,
                                spacing_planner=sp_planner,
                            )
                            # Draw accent bar vertically matched to the actual rendered heading height
                            bar_top = res.bbox[1] + 2.0
                            bar_bot = res.bbox[3] - 1.0
                            draw_hand_drawn_line(
                                draw,
                                (bar_x, bar_top),
                                (bar_x, bar_bot),
                                rng,
                                ink=pc.ink,
                                width=5.2,
                                wobble=wobble * 0.55,
                                thickness_variation=thick_var * 0.8,
                            )
                            bx0 = text_x0
                        else:
                            # Plain subheading without left accent bar (e.g. (a), (b), item 3.)
                            res = self.text_renderer.render_runs(
                                canvas,
                                runs,
                                bx0,
                                start_y,
                                max_width_px=max_w,
                                size_px=size_px,
                                rng=rng,
                                max_y=footer_reserve_y,
                                allow_rotation=True,
                                rotation_category="headings",
                                role="heading",
                                allow_secondary_fonts=False,
                                orientation_planner=ori_planner,
                                spacing_planner=sp_planner,
                            )
                    else:
                        rot_cat = (
                            "math"
                            if blk.role == "math"
                            else ("headings" if blk.role in ("title", "eyebrow", "subheading") else "body_text")
                        )
                        allow_sec = blk.role not in ("eyebrow", "math", "title", "subheading")
                        blk_font_override = planned_block_fonts.get(f"block_{blk.block_id}")
                        is_ref_blk = blk.block_id in ref_block_ids
                        if is_ref_blk:
                            allow_sec = False
                            blk_font_override = resolved_pref_font
                        use_phys_blk = (
                            physics_state
                            if (
                                physics_state is not None
                                and (not is_ref_blk or self.config.natural_physics.table_ref_micro_variation)
                            )
                            else None
                        )
                        res = self.text_renderer.render_runs(
                            canvas,
                            runs,
                            bx0,
                            start_y,
                            max_width_px=max_w,
                            size_px=size_px,
                            rng=rng,
                            max_y=footer_reserve_y,
                            allow_rotation=(rot_cat != "math"),
                            rotation_category=rot_cat,
                            role=blk.role,
                            is_critical=(blk.role == "math"),
                            allow_secondary_fonts=allow_sec,
                            coherent_block_font=True,
                            allow_mixed_prose=(blk.role in ("body", "list_item")),
                            font_key_override=blk_font_override,
                            orientation_planner=ori_planner,
                            spacing_planner=sp_planner,
                            physics_state=use_phys_blk,
                            block_subseed_key=f"block_{blk.block_id}",
                            page_number=layout.page_number,
                            first_line_indent_px=lead_in_px,
                        )
                    _collect_text_telemetry(res)

                    rendered_boxes.append(
                        RenderedBox(
                            element_type=f"text_{blk.role}",
                            element_id=f"block_{blk.block_id}",
                            bbox=res.bbox,
                            container_bbox=(bx0, start_y, bx0 + max_w, footer_reserve_y),
                            text=res.rendered_text,
                            overflowed=res.overflowed_x or res.overflowed_y,
                            overflow_detail=res.overflow_detail,
                        )
                    )
                    if res.overflowed_x or res.overflowed_y:
                        overflow_warnings.append(f"Block {blk.block_id} ({blk.role}): {res.overflow_detail}")
                    rendered_chunks.append(res.rendered_text)
                    row_end_y = max(row_end_y, res.end_y)

                elif kind == "callout":
                    cbox: CalloutBox = item
                    cx0 = max(content_left, cbox.bbox[0] * scale_x)
                    cx1 = min(content_right, cbox.bbox[2] * scale_x)
                    pad_left = 34.0 if cbox.has_left_accent else 24.0
                    pad_right = 24.0
                    pad_top = 18.0 if cbox.is_banner else 20.0
                    pad_bottom = 18.0 if cbox.is_banner else 20.0
                    inner_w = max(100.0, (cx1 - cx0) - pad_left - pad_right)

                    merged_runs = self._callout_blocks_to_runs(cbox.blocks, cbox.bbox)
                    avg_pdf_sz = (
                        sum(b.avg_font_size for b in cbox.blocks) / max(1, len(cbox.blocks))
                    )
                    if cbox.is_banner:
                        merged_runs = [
                            StyledRun(
                                text=r.text,
                                is_bold=True,
                                is_italic=r.is_italic,
                                is_superscript=r.is_superscript,
                                is_subscript=r.is_subscript,
                            )
                            for r in merged_runs
                        ]
                        max_banner_pdf_sz = max(b.max_font_size for b in cbox.blocks)
                        size_px = max(
                            self.config.font.heading_size,
                            self.font_manager.size_for_role("heading", max_banner_pdf_sz, scale_x=scale_x),
                        )
                        c_align = "left"
                        c_role = "heading"
                        c_allow_sec = False
                        c_font_override = None
                    else:
                        size_px = min(
                            self.config.font.body_size,
                            self.font_manager.size_for_role("body", avg_pdf_sz, scale_x=scale_x),
                        )
                        is_centered_single = (
                            len(cbox.blocks) == 1
                            and len(cbox.blocks[0].lines) == 1
                            and (cbox.blocks[0].bbox[0] - cbox.bbox[0]) > 20.0
                        )
                        c_align = "center" if is_centered_single else "left"
                        c_role = "callout_body"
                        c_allow_sec = not is_centered_single
                        c_font_override = None if is_centered_single else planned_block_fonts.get(f"callout_{cbox.box_id}")

                    inner_res = self.text_renderer.render_runs(
                        canvas,
                        merged_runs,
                        cx0 + pad_left,
                        start_y + pad_top,
                        max_width_px=inner_w,
                        size_px=size_px,
                        rng=rng,
                        max_y=footer_reserve_y - pad_bottom,
                        align=c_align,
                        line_height_multiplier=self.config.rendering.line_height_multiplier * 0.98,
                        allow_rotation=(not cbox.is_banner),
                        rotation_category="headings" if cbox.is_banner else "body_text",
                        role=c_role,
                        is_critical=cbox.is_banner,
                        allow_secondary_fonts=c_allow_sec,
                        coherent_block_font=True,
                        allow_mixed_prose=(not cbox.is_banner),
                        font_key_override=c_font_override,
                        orientation_planner=ori_planner,
                        spacing_planner=sp_planner,
                        physics_state=physics_state,
                        block_subseed_key=f"callout_{cbox.box_id}",
                        page_number=layout.page_number,
                    )
                    _collect_text_telemetry(inner_res)
                    # Symmetric visual padding around rendered callout text
                    box_bottom = inner_res.bbox[3] + pad_bottom
                    box_bbox: BBox = (cx0, start_y, cx1, box_bottom)
                    draw_hand_drawn_rect(
                        draw,
                        box_bbox,
                        rng,
                        ink=pc.ink,
                        width=3.2 if cbox.is_banner else 2.6,
                        wobble=wobble,
                        thickness_variation=thick_var,
                        double_left_accent=cbox.has_left_accent,
                    )
                    rendered_boxes.append(
                        RenderedBox(
                            element_type="callout",
                            element_id=f"callout_{cbox.box_id}",
                            bbox=inner_res.bbox,
                            container_bbox=box_bbox,
                            text=inner_res.rendered_text,
                            overflowed=inner_res.overflowed_x or inner_res.overflowed_y,
                            overflow_detail=inner_res.overflow_detail,
                        )
                    )
                    if inner_res.overflowed_x or inner_res.overflowed_y:
                        overflow_warnings.append(f"Callout {cbox.box_id}: {inner_res.overflow_detail}")
                    rendered_chunks.append(inner_res.rendered_text)
                    row_end_y = max(row_end_y, box_bottom)

                elif kind == "table":
                    tbl: TableRegion = item
                    tx0 = max(content_left, tbl.bbox[0] * scale_x)
                    tx1 = min(content_right, tbl.bbox[2] * scale_x)
                    t_res = self.table_renderer.render_table(
                        canvas,
                        tbl,
                        tx0,
                        start_y,
                        total_width_px=max(200.0, tx1 - tx0),
                        rng=rng,
                        max_y_px=footer_reserve_y,
                        orientation_planner=ori_planner,
                        spacing_planner=sp_planner,
                        physics_state=physics_state,
                        page_number=layout.page_number,
                    )
                    rendered_boxes.extend(t_res.rendered_boxes)
                    rendered_chunks.append(t_res.rendered_text)
                    overflow_warnings.extend(t_res.overflow_warnings)
                    applied_char_rotations.extend(t_res.applied_char_rotations)
                    applied_word_rotations.extend(t_res.applied_word_rotations)
                    applied_line_rotations.extend(t_res.applied_line_rotations)
                    applied_char_spacing_mults.extend(t_res.applied_char_spacing_mults)
                    applied_word_spacing_mults.extend(t_res.applied_word_spacing_mults)
                    applied_line_spacing_mults.extend(t_res.applied_line_spacing_mults)
                    row_end_y = max(row_end_y, t_res.end_y)

                elif kind == "diagram":
                    diag: DiagramRegion = item
                    y_shift = start_y - (orig_y0 * scale_y)
                    d_res = self.diagram_renderer.render_diagram(
                        canvas,
                        diag,
                        pdf_reader,
                        layout.page_number,
                        scale_x,
                        scale_y,
                        y_shift,
                        rng,
                    )
                    rendered_boxes.append(d_res.rendered_box)
                    if d_res.rendered_text:
                        rendered_chunks.append(d_res.rendered_text)
                    if d_res.knockout_zones:
                        diagram_knockout_zones.extend(d_res.knockout_zones)

                    dexp = self.config.diagram_export
                    if (
                        diagram_export_dir is not None
                        and diag.reconstructible
                        and diag.primitives
                        and (dexp.export_svg or dexp.export_pdf)
                    ):
                        svg_p: str | None = None
                        pdf_p: str | None = None
                        nodes_meta: list[dict[str, Any]] = []
                        if dexp.export_svg:
                            saved_svg, nodes_meta = export_diagram_svg(
                                diag,
                                diagram_export_dir / f"page_{layout.page_number:02d}_diagram_{diag.diagram_id}.svg",
                                page_number=layout.page_number,
                                page_width_pt=layout.width_pt,
                                page_height_pt=layout.height_pt,
                                transform=d_res.transform,
                                scale_x=scale_x,
                                scale_y=scale_y,
                                y_shift_px=y_shift,
                                include_grid=dexp.include_grid,
                                grid_step_pt=dexp.grid_step_pt,
                                include_node_indices=dexp.include_node_indices,
                                ghost_mode=self.config.rendering.ghost_mode,
                                trace_opacity=self.config.rendering.trace_opacity,
                                ghost_color=self.config.rendering.ghost_color,
                                directional_stroke=bool(hl_cfg.enabled and hl_cfg.directional_graph_stroke),
                            )
                            svg_p = str(saved_svg)
                        if dexp.export_pdf:
                            saved_dpdf, nodes_meta = export_diagram_pdf(
                                diag,
                                diagram_export_dir / f"page_{layout.page_number:02d}_diagram_{diag.diagram_id}.pdf",
                                page_number=layout.page_number,
                                page_width_pt=layout.width_pt,
                                page_height_pt=layout.height_pt,
                                transform=d_res.transform,
                                scale_x=scale_x,
                                scale_y=scale_y,
                                y_shift_px=y_shift,
                                include_grid=dexp.include_grid,
                                grid_step_pt=dexp.grid_step_pt,
                                include_node_indices=dexp.include_node_indices,
                                ghost_mode=self.config.rendering.ghost_mode,
                                trace_opacity=self.config.rendering.trace_opacity,
                                ghost_color=self.config.rendering.ghost_color,
                                directional_stroke=bool(hl_cfg.enabled and hl_cfg.directional_graph_stroke),
                            )
                            pdf_p = str(saved_dpdf)
                        exported_diagrams.append(
                            ExportedDiagramArtifact(
                                page_number=layout.page_number,
                                diagram_id=diag.diagram_id,
                                bbox_pt=diag.bbox,
                                svg_path=svg_p,
                                pdf_path=pdf_p,
                                nodes=nodes_meta,
                            )
                        )
                    row_end_y = max(row_end_y, d_res.bbox[3])

            cursor_y = max(cursor_y, row_end_y)
            prev_orig_y1 = row_orig_y1

        # Render footer blocks aligned cleanly to the exact page content column (content_left..content_right)
        if layout.footer_blocks:
            for fblk in layout.footer_blocks:
                if is_page_number_text(fblk.text) and (hf_cfg.preserve_page_numbers or not hf_cfg.enabled):
                    preserved_page_numbers.append(fblk.text.strip())

            kept_footers: list[TextBlock] = []
            removed_footers: list[TextBlock] = []
            if not hf_cfg.enabled:
                kept_footers = list(layout.footer_blocks)
            else:
                for fblk in layout.footer_blocks:
                    if is_page_number_text(fblk.text) and hf_cfg.preserve_page_numbers:
                        kept_footers.append(fblk)
                    elif hf_cfg.remove_decorative_footers and is_decorative_footer_text(fblk.text, hf_cfg.footer_patterns):
                        if any(_bboxes_overlap(fblk.bbox, cb) for cb in content_bboxes):
                            overflow_warnings.append(
                                f"Footer {fblk.block_id} overlaps content bbox; kept for safety: {fblk.text!r}."
                            )
                            kept_footers.append(fblk)
                        else:
                            removed_footers.append(fblk)
                            removed_header_footer_entries.append(
                                {
                                    "kind": "footer",
                                    "block_id": fblk.block_id,
                                    "text": fblk.text,
                                    "bbox": [float(v) for v in fblk.bbox],
                                    "reason": "decorative_footer",
                                }
                            )
                    else:
                        kept_footers.append(fblk)

            if kept_footers:
                footer_y = max(
                    min(b.bbox[1] for b in layout.footer_blocks) * scale_y,
                    cursor_y + 32.0 * dpi_scale,
                )
                if footer_y > pc.height - margin_bottom * 0.45:
                    overflow_warnings.append(
                        f"Footer pushed near bottom edge (y={footer_y:.1f}px / {pc.height}px)."
                    )
                suppress_bottom_rule = bool(
                    hf_cfg.enabled
                    and hf_cfg.remove_decorative_rules
                    and removed_footers
                    and all(is_page_number_text(b.text) for b in kept_footers)
                )
                if not suppress_bottom_rule:
                    draw_hand_drawn_line(
                        draw,
                        (content_left, footer_y - 18.0),
                        (content_right, footer_y - 18.0),
                        rng,
                        ink=pc.ink,
                        width=2.0,
                        wobble=wobble * 0.8,
                        thickness_variation=thick_var,
                    )
                f_size = self.config.font.footer_size
                footer_w = content_right - content_left
                for fblk in kept_footers:
                    runs = self._block_to_runs(fblk)
                    is_right = fblk.bbox[0] > layout.width_pt * 0.55
                    if is_right:
                        f_res = self.text_renderer.render_runs(
                            canvas,
                            runs,
                            content_left,
                            footer_y,
                            max_width_px=footer_w,
                            size_px=f_size,
                            rng=rng,
                            align="right",
                            allow_rotation=False,
                            rotation_category="math",
                            role="footer",
                            is_critical=True,
                            allow_secondary_fonts=False,
                            orientation_planner=ori_planner,
                            spacing_planner=sp_planner,
                        )
                    else:
                        f_res = self.text_renderer.render_runs(
                            canvas,
                            runs,
                            content_left,
                            footer_y,
                            max_width_px=footer_w * 0.78,
                            size_px=f_size,
                            rng=rng,
                            align="left",
                            allow_rotation=True,
                            rotation_category="body_text",
                            role="footer",
                            allow_secondary_fonts=True,
                            font_key_override=planned_block_fonts.get(f"footer_{fblk.block_id}"),
                            orientation_planner=ori_planner,
                            spacing_planner=sp_planner,
                        )
                    _collect_text_telemetry(f_res)
                    rendered_boxes.append(
                        RenderedBox(
                            element_type="footer",
                            element_id=f"footer_{fblk.block_id}",
                            bbox=f_res.bbox,
                            container_bbox=(content_left, footer_y, content_right, float(pc.height - 20)),
                            text=f_res.rendered_text,
                            overflowed=f_res.overflowed_x or f_res.overflowed_y,
                            overflow_detail=f_res.overflow_detail,
                        )
                    )
                    rendered_chunks.append(f_res.rendered_text)

        canvas = _apply_trace_or_ghost_guide(
            canvas,
            ghost_mode=self.config.rendering.ghost_mode,
            trace_opacity=self.config.rendering.trace_opacity,
            ghost_color=self.config.rendering.ghost_color,
        )

        if save_image_path is not None:
            save_image_path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(save_image_path, "PNG", dpi=(pc.dpi, pc.dpi))

        want_debug = self.config.rendering.create_debug_images if create_debug is None else create_debug
        debug_img: Image.Image | None = None
        if want_debug or save_debug_path is not None:
            debug_img = self._build_debug_overlay(canvas, layout, rendered_boxes, scale_x, scale_y)
            if save_debug_path is not None:
                save_debug_path.parent.mkdir(parents=True, exist_ok=True)
                debug_img.save(save_debug_path, "PNG", dpi=(pc.dpi, pc.dpi))

        return ComposedPageResult(
            page_number=layout.page_number,
            image=canvas,
            output_path=save_image_path,
            debug_image=debug_img,
            debug_path=save_debug_path if want_debug or save_debug_path else None,
            rendered_boxes=rendered_boxes,
            rendered_text_chunks=rendered_chunks,
            overflow_warnings=overflow_warnings,
            applied_rotations=applied_rotations,
            applied_baselines=applied_baselines,
            applied_char_rotations=applied_char_rotations,
            applied_word_rotations=applied_word_rotations,
            applied_line_rotations=applied_line_rotations,
            applied_char_spacing_mults=applied_char_spacing_mults,
            applied_word_spacing_mults=applied_word_spacing_mults,
            applied_line_spacing_mults=applied_line_spacing_mults,
            removed_header_footer_entries=removed_header_footer_entries,
            preserved_page_numbers=preserved_page_numbers,
            diagram_knockout_zones=diagram_knockout_zones,
            exported_diagrams=exported_diagrams,
            applied_margin_drifts_px=applied_margin_drifts_px,
            page_fatigue_level=(physics_state.page_fatigue_level if physics_state is not None else 0.0),
        )

    @staticmethod
    def _block_to_runs(blk: TextBlock) -> list[StyledRun]:
        runs: list[StyledRun] = []
        for l_idx, ln in enumerate(blk.lines):
            first_text = ln.spans[0].text if ln.spans else ""
            if l_idx > 0 and runs and not runs[-1].text.endswith(" "):
                if not _join_hyphen_no_space(runs, first_text):
                    runs.append(StyledRun(" "))
            for sp in ln.spans:
                runs.append(
                    StyledRun(
                        text=sp.text,
                        is_bold=sp.is_bold,
                        is_italic=sp.is_italic,
                        is_superscript=sp.is_superscript,
                        is_subscript=sp.is_subscript,
                    )
                )
        return runs

    @staticmethod
    def _callout_blocks_to_runs(
        blocks: list[TextBlock], cbox_bbox: BBox | None = None
    ) -> list[StyledRun]:
        runs: list[StyledRun] = []
        cbox_right = cbox_bbox[2] if cbox_bbox is not None else float("inf")
        cbox_width = (cbox_bbox[2] - cbox_bbox[0]) if cbox_bbox is not None else 0.0
        short_line_threshold = (
            cbox_right - 0.16 * cbox_width if cbox_bbox is not None else float("-inf")
        )

        prev_blk_bottom: float | None = None
        for b_idx, blk in enumerate(blocks):
            if b_idx > 0 and runs:
                v_gap = blk.bbox[1] - (prev_blk_bottom if prev_blk_bottom is not None else blk.bbox[1])
                sep = "\n\n" if v_gap > 5.0 else "\n"
                runs.append(StyledRun(sep))

            prev_ln_right: float | None = None
            for l_idx, ln in enumerate(blk.lines):
                ln_text = "".join(sp.text for sp in ln.spans)
                if l_idx > 0 and runs:
                    prev_short = prev_ln_right is not None and prev_ln_right < short_line_threshold
                    next_struct = _starts_structured_callout_line(ln_text)
                    if prev_short or next_struct:
                        runs.append(StyledRun("\n"))
                    elif not runs[-1].text.endswith((" ", "\n")):
                        if not _join_hyphen_no_space(runs, ln_text):
                            runs.append(StyledRun(" "))
                for sp in ln.spans:
                    runs.append(
                        StyledRun(
                            text=sp.text,
                            is_bold=sp.is_bold,
                            is_italic=sp.is_italic,
                            is_superscript=sp.is_superscript,
                            is_subscript=sp.is_subscript,
                        )
                    )
                prev_ln_right = ln.bbox[2]
            prev_blk_bottom = blk.bbox[3]
        return runs

    def _build_debug_overlay(
        self,
        canvas: Image.Image,
        layout: PageLayout,
        rendered_boxes: list[RenderedBox],
        scale_x: float,
        scale_y: float,
    ) -> Image.Image:
        dbg = canvas.copy().convert("RGB")
        d = ImageDraw.Draw(dbg)
        m = self.config.page.margins
        d.rectangle(
            [m.left, m.top, self.config.page.width - m.right, self.config.page.height - m.bottom],
            outline="#00A0C6",
            width=2,
        )
        for tbl in layout.tables:
            prefix = f"table_{tbl.table_id}_"
            cell_containers = [
                rb.container_bbox
                for rb in rendered_boxes
                if rb.element_type == "table_cell"
                and rb.element_id.startswith(prefix)
                and rb.container_bbox is not None
            ]
            if cell_containers:
                tb_rect = [
                    min(c[0] for c in cell_containers),
                    min(c[1] for c in cell_containers),
                    max(c[2] for c in cell_containers),
                    max(c[3] for c in cell_containers),
                ]
            else:
                tb_rect = [
                    tbl.bbox[0] * scale_x,
                    tbl.bbox[1] * scale_y,
                    tbl.bbox[2] * scale_x,
                    tbl.bbox[3] * scale_y,
                ]
            d.rectangle(tb_rect, outline="#8E44AD", width=2)
        for rb in rendered_boxes:
            if rb.element_type == "diagram_not_yet_handwritten":
                color = "#E67E22"
            elif rb.overflowed:
                color = "#E74C3C"
            else:
                color = "#27AE60"
            d.rectangle(list(rb.bbox), outline=color, width=2)
        return dbg
