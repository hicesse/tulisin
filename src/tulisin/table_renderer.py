"""Hand-drawn variable-thickness stroke primitives and structured TableRenderer."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from tulisin.config import AppConfig
from tulisin.font_manager import PRIMARY_FONT_KEY
from tulisin.models import BBox, RenderedBox, TableRegion
from tulisin.text_renderer import StyledRun, TextRenderer


def draw_hand_drawn_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    rng: random.Random,
    ink: str = "#000000",
    width: float = 2.2,
    wobble: float = 1.5,
    thickness_variation: float = 0.22,
) -> None:
    """Draw a continuous, organic hand-sketched black pen line with subtle thickness variation.

    Endpoints remain anchored at p1 and p2 so corners meet cleanly without broken gaps
    or protruding overlaps. Thickness varies smoothly along the stroke to emulate real
    pen pressure without jagged kinks.
    """
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return

    # Unit perpendicular normal
    nx = -dy / dist
    ny = dx / dist

    # Fine sampling so variable-thickness ribbon has zero aliasing breaks even on long horizontal lines
    steps = max(8, min(140, int(dist / 16.0)))
    arc_amp = rng.uniform(-wobble * 0.75, wobble * 0.75)
    wave_amp = rng.uniform(-wobble * 0.45, wobble * 0.45)
    wave_freq = rng.uniform(1.5, 3.0)
    phase = rng.uniform(0.0, math.tau)
    pressure_phase = rng.uniform(0.0, math.tau)
    pressure_freq = rng.uniform(1.2, 2.8)
    micro_amp = wobble * 0.14

    center_pts: list[tuple[float, float]] = []
    half_widths: list[float] = []
    base_half = max(0.7, float(width) * 0.5)

    for i in range(steps + 1):
        t = i / steps
        # Smooth bell envelope: 0 at exact endpoints (clean corners), 1 across body
        envelope = math.sin(math.pi * t)
        offset = (
            arc_amp * envelope
            + math.sin(phase + t * math.pi * wave_freq) * wave_amp * envelope
            + rng.uniform(-micro_amp, micro_amp) * envelope
        )
        px = x1 + dx * t + nx * offset
        py = y1 + dy * t + ny * offset
        center_pts.append((px, py))

        # Smooth pen-pressure thickness variation (slight natural swell/taper)
        pressure_mod = (
            1.0
            + math.sin(pressure_phase + t * math.pi * pressure_freq) * thickness_variation
            + rng.uniform(-thickness_variation * 0.28, thickness_variation * 0.28)
        )
        # Very gentle endpoint landing stability (no abrupt blob or disappearance)
        end_taper = 0.90 + 0.10 * math.sqrt(envelope) if envelope > 0 else 0.90
        half_widths.append(max(0.65, base_half * pressure_mod * end_taper))

    # Build a closed variable-width ribbon polygon from left & right offset rails
    left_rail: list[tuple[float, float]] = []
    right_rail: list[tuple[float, float]] = []
    for i, (px, py) in enumerate(center_pts):
        # Local tangent normal for smooth thickness perpendicular to actual curve
        if i == 0:
            tx, ty = center_pts[1][0] - px, center_pts[1][1] - py
        elif i == steps:
            tx, ty = px - center_pts[i - 1][0], py - center_pts[i - 1][1]
        else:
            tx, ty = center_pts[i + 1][0] - center_pts[i - 1][0], center_pts[i + 1][1] - center_pts[i - 1][1]
        tlen = math.hypot(tx, ty)
        if tlen < 1e-6:
            lnx, lny = nx, ny
        else:
            lnx, lny = -ty / tlen, tx / tlen

        hw = half_widths[i]
        left_rail.append((px + lnx * hw, py + lny * hw))
        right_rail.append((px - lnx * hw, py - lny * hw))

    polygon = left_rail + list(reversed(right_rail))
    draw.polygon(polygon, fill=ink)
    # Round endpoints subtly with filled discs so perpendicular corners fuse seamlessly
    r0 = half_widths[0]
    r1 = half_widths[-1]
    draw.ellipse((x1 - r0, y1 - r0, x1 + r0, y1 + r0), fill=ink)
    draw.ellipse((x2 - r1, y2 - r1, x2 + r1, y2 + r1), fill=ink)


def draw_hand_drawn_rect(
    draw: ImageDraw.ImageDraw,
    bbox: BBox,
    rng: random.Random,
    ink: str = "#000000",
    width: float = 2.6,
    wobble: float = 1.5,
    thickness_variation: float = 0.22,
    double_left_accent: bool = False,
) -> None:
    """Draw a hand-sketched rectangular border in pure black ink with clean fused corners."""
    x0, y0, x1, y1 = bbox
    draw_hand_drawn_line(
        draw, (x0, y0), (x1, y0), rng, ink=ink, width=width, wobble=wobble, thickness_variation=thickness_variation
    )
    draw_hand_drawn_line(
        draw, (x1, y0), (x1, y1), rng, ink=ink, width=width, wobble=wobble, thickness_variation=thickness_variation
    )
    draw_hand_drawn_line(
        draw, (x1, y1), (x0, y1), rng, ink=ink, width=width, wobble=wobble, thickness_variation=thickness_variation
    )
    draw_hand_drawn_line(
        draw, (x0, y1), (x0, y0), rng, ink=ink, width=width, wobble=wobble, thickness_variation=thickness_variation
    )
    if double_left_accent:
        draw_hand_drawn_line(
            draw,
            (x0 + 7.0, y0 + 2.5),
            (x0 + 7.0, y1 - 2.5),
            rng,
            ink=ink,
            width=width + 0.8,
            wobble=wobble * 0.75,
            thickness_variation=thickness_variation,
        )


@dataclass
class TableRenderResult:
    bbox: BBox
    end_y: float
    rendered_boxes: list[RenderedBox]
    rendered_text: str
    overflow_warnings: list[str]
    applied_char_rotations: list[float] = field(default_factory=list)
    applied_word_rotations: list[float] = field(default_factory=list)
    applied_line_rotations: list[float] = field(default_factory=list)
    applied_char_spacing_mults: list[float] = field(default_factory=list)
    applied_word_spacing_mults: list[float] = field(default_factory=list)
    applied_line_spacing_mults: list[float] = field(default_factory=list)


class TableRenderer:
    """Reconstructs structured tables using handwritten cell typography and organic hand-drawn borders."""

    def __init__(self, config: AppConfig, text_renderer: TextRenderer) -> None:
        self.config = config
        self.text_renderer = text_renderer

    def render_table(
        self,
        canvas: Image.Image,
        table: TableRegion,
        x0_px: float,
        y0_px: float,
        total_width_px: float,
        rng: random.Random,
        *,
        max_y_px: float | None = None,
        orientation_planner=None,
        spacing_planner=None,
        physics_state=None,
        page_number: int = 1,
    ) -> TableRenderResult:
        draw = ImageDraw.Draw(canvas)
        ink = self.config.page.ink
        hw_on = self.config.handwriting.enabled
        wobble = self.config.handwriting.stroke_wobble if hw_on else 0.0
        thick_var = self.config.handwriting.line_thickness_variation if hw_on else 0.0
        base_pad_x = self.config.rendering.table_cell_padding_x
        base_pad_y = self.config.rendering.table_cell_padding_y

        # Compute column widths proportionally from extracted PDF column edges
        pdf_w = max(1.0, table.bbox[2] - table.bbox[0])
        if len(table.col_edges) == table.num_cols + 1:
            col_ratios = [
                (table.col_edges[i + 1] - table.col_edges[i]) / pdf_w
                for i in range(table.num_cols)
            ]
        else:
            col_ratios = [1.0 / max(1, table.num_cols)] * table.num_cols

        col_x = [x0_px]
        acc = x0_px
        for ratio in col_ratios:
            acc += total_width_px * ratio
            col_x.append(acc)
        col_x[-1] = x0_px + total_width_px

        # Compact sizing for narrow side-by-side tables; keep full-width tables unchanged
        is_narrow_table = total_width_px < 1200.0
        eff_pad_y = min(float(base_pad_y), 10.0) if is_narrow_table else float(base_pad_y)

        # Adaptive horizontal padding for very narrow columns (e.g. '#' index column or side-by-side tables)
        def col_pad_x(c_idx: int) -> float:
            col_w = col_x[c_idx + 1] - col_x[c_idx]
            if is_narrow_table:
                return min(float(base_pad_x), max(8.0, col_w * 0.14))
            if col_w < 105.0:
                return min(base_pad_x, max(12.0, col_w * 0.16))
            return float(base_pad_x)

        cell_map = {(c.row, c.col): c for c in table.cells}
        covered_cells: set[tuple[int, int]] = set()
        for c in table.cells:
            span = max(1, int(getattr(c, "col_span", 1)))
            for dc in range(1, span):
                covered_cells.add((c.row, c.col + dc))

        # Calibrated size for table cells
        cell_size_px = self.config.font.table_size
        is_compact_meta = table.num_rows <= 2 and not table.has_header_row
        if is_compact_meta:
            cell_size_px = max(cell_size_px, self.config.font.body_size - 1)
        if is_narrow_table:
            cell_size_px = min(cell_size_px, 24)

        table_lh_mult = self.config.rendering.line_height_multiplier * 0.96

        # Measure exact visual block height for every cell so top/bottom padding is symmetric & collision-free
        row_heights: list[float] = []
        cell_runs_map: dict[tuple[int, int], list[StyledRun]] = {}
        cell_heights_map: dict[tuple[int, int], float] = {}

        for r_idx in range(table.num_rows):
            is_hdr_row = table.has_header_row and r_idx == 0
            row_pad_y = eff_pad_y + (3.0 if is_hdr_row else 0.0)
            min_row_h = float(cell_size_px * 1.15 + row_pad_y * 2)
            max_row_h = min_row_h

            for c_idx in range(table.num_cols):
                if (r_idx, c_idx) in covered_cells:
                    continue
                cell = cell_map.get((r_idx, c_idx))
                if cell is None:
                    continue
                span = max(1, int(getattr(cell, "col_span", 1)))
                span_end_col = min(table.num_cols, c_idx + span)
                px = col_pad_x(c_idx)
                cell_w = max(24.0, (col_x[span_end_col] - col_x[c_idx]) - px * 2)
                runs = self._build_cell_runs(cell)
                cell_runs_map[(r_idx, c_idx)] = runs
                _, line_cnt = self.text_renderer.measure_wrapped_height(
                    runs,
                    cell_w,
                    cell_size_px,
                    line_height_multiplier=table_lh_mult,
                )
                # Visual ink height of N wrapped lines: (N-1)*line_step + cap+descender span (~1.15 * size)
                line_step = cell_size_px * table_lh_mult
                visual_h = (max(1, line_cnt) - 1) * line_step + cell_size_px * 1.15
                cell_heights_map[(r_idx, c_idx)] = visual_h
                max_row_h = max(max_row_h, visual_h + row_pad_y * 2)

            row_heights.append(max_row_h)

        row_y = [y0_px]
        acc_y = y0_px
        for rh in row_heights:
            acc_y += rh
            row_y.append(acc_y)

        table_bbox: BBox = (x0_px, y0_px, x0_px + total_width_px, row_y[-1])
        overflow_warnings: list[str] = []
        if max_y_px is not None and table_bbox[3] > max_y_px:
            overflow_warnings.append(
                f"Table {table.table_id} bottom ({table_bbox[3]:.1f}px) exceeds page limit ({max_y_px:.1f}px)."
            )

        # 1. Draw internal dividers FIRST (cleanly inset by 1px inside outer border so corners never protrude)
        inner_wobble = wobble * 0.85
        for r_idx in range(1, table.num_rows):
            ry = row_y[r_idx]
            is_header_sep = table.has_header_row and r_idx == 1
            draw_hand_drawn_line(
                draw,
                (x0_px + 1.0, ry),
                (x0_px + total_width_px - 1.0, ry),
                rng,
                ink=ink,
                width=2.7 if is_header_sep else 1.85,
                wobble=inner_wobble,
                thickness_variation=thick_var,
            )
            if is_header_sep:
                # Subtle organic double pen underline under column header row, cleanly inset from outer frame
                draw_hand_drawn_line(
                    draw,
                    (x0_px + 4.0, ry + 5.5),
                    (x0_px + total_width_px - 4.0, ry + 5.5),
                    rng,
                    ink=ink,
                    width=1.75,
                    wobble=inner_wobble * 0.8,
                    thickness_variation=thick_var,
                )

        for c_idx in range(1, table.num_cols):
            cx = col_x[c_idx]
            seg_start: int | None = None
            for r_idx in range(table.num_rows):
                spanned_across = any(
                    c.row == r_idx and c.col < c_idx < c.col + max(1, int(getattr(c, "col_span", 1)))
                    for c in table.cells
                )
                if not spanned_across:
                    if seg_start is None:
                        seg_start = r_idx
                elif seg_start is not None:
                    y_top = (y0_px + 1.0) if seg_start == 0 else row_y[seg_start]
                    y_bot = row_y[r_idx]
                    draw_hand_drawn_line(
                        draw,
                        (cx, y_top),
                        (cx, y_bot),
                        rng,
                        ink=ink,
                        width=1.85,
                        wobble=inner_wobble,
                        thickness_variation=thick_var,
                    )
                    seg_start = None
            if seg_start is not None:
                y_top = (y0_px + 1.0) if seg_start == 0 else row_y[seg_start]
                y_bot = row_y[-1] - 1.0
                draw_hand_drawn_line(
                    draw,
                    (cx, y_top),
                    (cx, y_bot),
                    rng,
                    ink=ink,
                    width=1.85,
                    wobble=inner_wobble,
                    thickness_variation=thick_var,
                )

        # 2. Draw outer hand-drawn frame slightly heavier for natural visual hierarchy
        draw_hand_drawn_rect(
            draw,
            table_bbox,
            rng,
            ink=ink,
            width=2.9,
            wobble=wobble,
            thickness_variation=thick_var,
        )

        # 3. Render all cell texts with consistent, symmetric padding and safe border clearance
        fc_cfg = self.config.natural_font_consistency
        lock_tables = bool(fc_cfg.enabled and fc_cfg.lock_tables)
        resolved_pref_font = (
            fc_cfg.preferred_font
            if fc_cfg.preferred_font in self.text_renderer.font_manager.handwriting_fonts
            else PRIMARY_FONT_KEY
        )

        rendered_boxes: list[RenderedBox] = []
        rendered_texts: list[str] = []
        applied_char_rotations: list[float] = []
        applied_word_rotations: list[float] = []
        applied_line_rotations: list[float] = []
        applied_char_spacing_mults: list[float] = []
        applied_word_spacing_mults: list[float] = []
        applied_line_spacing_mults: list[float] = []

        for r_idx in range(table.num_rows):
            row_h = row_y[r_idx + 1] - row_y[r_idx]
            is_hdr_row = table.has_header_row and r_idx == 0
            # Extra top clearance right below the double header rule on row 1
            extra_top = 4.0 if (table.has_header_row and r_idx == 1) else 0.0

            for c_idx in range(table.num_cols):
                if (r_idx, c_idx) in covered_cells:
                    continue
                cell = cell_map.get((r_idx, c_idx))
                if cell is None or not cell.text.strip():
                    continue
                span = max(1, int(getattr(cell, "col_span", 1)))
                span_end_col = min(table.num_cols, c_idx + span)
                cell_align = getattr(cell, "align", "left") or "left"
                runs = cell_runs_map.get(
                    (r_idx, c_idx),
                    [StyledRun(cell.text, is_bold=cell.is_bold or cell.is_header)],
                )
                px = col_pad_x(c_idx)
                cx0 = col_x[c_idx] + px
                cell_w = max(20.0, (col_x[span_end_col] - col_x[c_idx]) - px * 2)

                visual_h = cell_heights_map.get((r_idx, c_idx), cell_size_px * 1.15)
                if is_compact_meta or is_hdr_row:
                    # Vertically center single/compact metadata and header cells cleanly
                    cy0 = row_y[r_idx] + max(eff_pad_y, (row_h - visual_h) * 0.5)
                else:
                    # Top-align multi-row body cells with consistent symmetric padding
                    cy0 = row_y[r_idx] + eff_pad_y + extra_top

                cell_max_y = row_y[r_idx + 1] - 6.0

                # Classify table cell sensitivity:
                # - Header rows and critical data/numeric/param columns stay strictly Architects Daughter
                #   with 0.0° rotation so columns align crisply and numerical values never shift.
                # - Non-critical prose explanation cells (wide last column) and short metadata labels
                #   may use subtle natural table_text variation (<= 0.15° rotation on non-math words).
                is_wide_prose_col = (
                    table.has_header_row
                    and not is_hdr_row
                    and c_idx == table.num_cols - 1
                    and (col_x[c_idx + 1] - col_x[c_idx]) >= total_width_px * 0.35
                )
                is_meta_label = is_compact_meta and c_idx in (0, 2)
                is_critical_cell = not (is_wide_prose_col or is_meta_label)
                cell_role = "table_prose" if is_wide_prose_col else ("table_label" if is_meta_label else "table_critical")

                if lock_tables:
                    if not is_critical_cell:
                        # Consume identical font-selection RNG draw so later cells/page text stay aligned.
                        use_sp_tbl = (
                            self.config.natural_spacing.enabled
                            and self.config.natural_spacing.apply_to_tables
                        )
                        use_pass2_tbl = self.config.natural_orientation.enabled or use_sp_tbl
                        wrapped_preview = self.text_renderer.wrap_runs(
                            runs,
                            cell_w,
                            cell_size_px,
                            apply_spacing_headroom=(use_sp_tbl if use_pass2_tbl else None),
                        )
                        block_preview = " ".join(
                            "".join(r.text for r in ln) for ln in wrapped_preview
                        )
                        self.text_renderer.font_manager.select_font_key(
                            cell_role,
                            block_preview,
                            rng,
                            is_critical=False,
                            allow_secondary=True,
                            allow_mixed_prose=False,
                        )
                    cell_allow_sec = False
                    cell_font_override: str | None = resolved_pref_font
                else:
                    cell_allow_sec = not is_critical_cell
                    cell_font_override = None

                phys_cfg = self.config.natural_physics
                hl_cfg = self.config.human_layout
                use_cell_subseed = bool(
                    phys_cfg.enabled and phys_cfg.table_ref_micro_variation and not is_critical_cell
                )
                use_cell_punct = bool(
                    hl_cfg.enabled and hl_cfg.punctuation_micro_variation and not is_critical_cell
                )
                res = self.text_renderer.render_runs(
                    canvas,
                    runs,
                    cx0,
                    cy0,
                    cell_w,
                    cell_size_px,
                    rng,
                    max_y=cell_max_y,
                    align=cell_align,
                    line_height_multiplier=table_lh_mult,
                    allow_rotation=(not is_critical_cell),
                    rotation_category="table_text",
                    role=cell_role,
                    is_critical=is_critical_cell,
                    allow_secondary_fonts=cell_allow_sec,
                    font_key_override=cell_font_override,
                    orientation_planner=orientation_planner,
                    spacing_planner=spacing_planner,
                    physics_state=(physics_state if use_cell_subseed else None),
                    block_subseed_key=(f"tbl_{table.table_id}_r{r_idx}_c{c_idx}" if use_cell_subseed else None),
                    page_number=page_number,
                    allow_punctuation_micro=use_cell_punct,
                )
                applied_char_rotations.extend(res.applied_char_rotations)
                applied_word_rotations.extend(res.applied_word_rotations)
                applied_line_rotations.extend(res.applied_line_rotations)
                applied_char_spacing_mults.extend(res.applied_char_spacing_mults)
                applied_word_spacing_mults.extend(res.applied_word_spacing_mults)
                applied_line_spacing_mults.extend(res.applied_line_spacing_mults)
                container = (col_x[c_idx], row_y[r_idx], col_x[span_end_col], row_y[r_idx + 1])
                rendered_boxes.append(
                    RenderedBox(
                        element_type="table_cell",
                        element_id=f"table_{table.table_id}_r{r_idx}_c{c_idx}",
                        bbox=res.bbox,
                        container_bbox=container,
                        text=res.rendered_text,
                        overflowed=res.overflowed_x or res.overflowed_y,
                        overflow_detail=res.overflow_detail,
                    )
                )
                if res.overflowed_x or res.overflowed_y:
                    overflow_warnings.append(
                        f"Table {table.table_id} cell (r{r_idx}, c{c_idx}): {res.overflow_detail}"
                    )
                rendered_texts.append(res.rendered_text)

        return TableRenderResult(
            bbox=table_bbox,
            end_y=table_bbox[3],
            rendered_boxes=rendered_boxes,
            rendered_text="\n".join(rendered_texts),
            overflow_warnings=overflow_warnings,
            applied_char_rotations=applied_char_rotations,
            applied_word_rotations=applied_word_rotations,
            applied_line_rotations=applied_line_rotations,
            applied_char_spacing_mults=applied_char_spacing_mults,
            applied_word_spacing_mults=applied_word_spacing_mults,
            applied_line_spacing_mults=applied_line_spacing_mults,
        )

    @staticmethod
    def _build_cell_runs(cell) -> list[StyledRun]:
        """Preserve span-level bold/superscript styling within a cell when available."""
        if not cell.spans:
            return [StyledRun(cell.text, is_bold=cell.is_bold or cell.is_header)]

        sorted_spans = sorted(cell.spans, key=lambda s: (round(s.bbox[1] / 3.0), s.bbox[0]))
        runs: list[StyledRun] = []
        prev_y: float | None = None
        prev_line_max_x: float = 0.0
        for sp in sorted_spans:
            txt = sp.text.replace("\u00a0", " ")
            if not txt:
                continue
            if prev_y is not None and abs(sp.bbox[1] - prev_y) > 4.5:
                if (
                    prev_line_max_x < cell.bbox[2] - 8.0
                    and txt.lstrip().startswith(("f(n)", "n^(", "n^", "a =", "b ="))
                ):
                    runs.append(StyledRun("\n"))
                elif runs and not runs[-1].text.endswith(" ") and not txt.startswith(" "):
                    runs.append(StyledRun(" "))
                prev_line_max_x = sp.bbox[2]
            else:
                prev_line_max_x = max(prev_line_max_x, sp.bbox[2])
            runs.append(
                StyledRun(
                    text=txt,
                    is_bold=sp.is_bold or cell.is_header,
                    is_italic=sp.is_italic,
                    is_superscript=sp.is_superscript,
                )
            )
            prev_y = sp.bbox[1]
        return runs or [StyledRun(cell.text, is_bold=cell.is_bold or cell.is_header)]
