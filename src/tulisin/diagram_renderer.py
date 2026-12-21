"""Modular DiagramRenderer for hand-drawn primitives and transparent NOT YET HANDWRITTEN preservation."""

from __future__ import annotations

import copy
import io
import math
import random
from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageDraw

from tulisin.config import AppConfig
from tulisin.font_manager import PRIMARY_FONT_KEY
from tulisin.models import BBox, DiagramPrimitive, DiagramRegion, RenderedBox
from tulisin.natural_diagram import (
    DiagramTransform,
    _point_to_segment_dist,
    compute_natural_diagram_transform,
    draw_natural_arrow,
    draw_natural_arrowhead_polygon,
    draw_natural_circle,
    draw_natural_dashed_polyline,
    draw_natural_line,
    draw_natural_polyline,
    draw_natural_rect,
)
from tulisin.pdf_reader import PDFReader
from tulisin.table_renderer import draw_hand_drawn_line, draw_hand_drawn_rect
from tulisin.text_renderer import StyledRun, TextRenderer


@dataclass
class DiagramRenderResult:
    bbox: BBox
    status: str  # HANDWRITTEN | NOT YET HANDWRITTEN
    rendered_box: RenderedBox
    rendered_text: str = ""
    natural_telemetry: dict[str, Any] | None = None
    knockout_zones: list[tuple[float, float, float, float]] = field(default_factory=list)
    transform: DiagramTransform | None = None


def apply_soft_luminance_clamp(
    img: Image.Image,
    black_cut: float = 20.0,
    white_cut: float = 245.0,
    gamma: float = 0.82,
) -> Image.Image:
    """Fast pure-PIL 256-entry LUT soft luminance clamp preserving AA edges & pure #000000 ink cores."""
    span = max(1.0, white_cut - black_cut)
    lut = [
        max(0, min(255, int(round((max(0.0, min(1.0, (i - black_cut) / span)) ** gamma) * 255.0))))
        for i in range(256)
    ]
    if img.mode == "RGB":
        return img.point(lut * 3)
    if img.mode == "L":
        return img.point(lut)
    return img


def _scale_transform(
    transform: DiagramTransform,
    ox: float,
    oy: float,
    ss: float,
) -> DiagramTransform:
    """Return a coordinate-scaled copy of DiagramTransform for local supersampled diagram rendering."""
    out = DiagramTransform(
        card_frame_idx=transform.card_frame_idx,
        prim_tilts=dict(transform.prim_tilts),
    )
    for k, (cx, cy, rx, ry) in transform.prim_circles.items():
        out.prim_circles[k] = ((cx - ox) * ss, (cy - oy) * ss, rx * ss, ry * ss)
    for k, pts in transform.prim_points.items():
        out.prim_points[k] = [((px - ox) * ss, (py - oy) * ss) for px, py in pts]
    for k, bb in transform.prim_bboxes.items():
        out.prim_bboxes[k] = ((bb[0] - ox) * ss, (bb[1] - oy) * ss, (bb[2] - ox) * ss, (bb[3] - oy) * ss)
    return out


def draw_hand_drawn_circle(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    radius_x: float,
    radius_y: float,
    rng: random.Random,
    ink: str = "#000000",
    width: int = 3,
    wobble: float = 1.2,
) -> None:
    """Draw a hand-sketched circle/ellipse in pure black ink."""
    cx, cy = center
    steps = 36
    pts: list[tuple[float, float]] = []
    phase = rng.uniform(0.0, math.tau)
    for i in range(steps + 1):
        theta = (i / steps) * math.tau
        r_var = 1.0 + (math.sin(phase + theta * 2.0) * 0.02 + rng.uniform(-0.015, 0.015)) * (wobble / 1.2)
        px = cx + math.cos(theta) * radius_x * r_var
        py = cy + math.sin(theta) * radius_y * r_var
        pts.append((px, py))
    draw.line(pts, fill=ink, width=width, joint="curve")


def draw_hand_drawn_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    rng: random.Random,
    ink: str = "#000000",
    width: float = 2.2,
    dash_px: float = 18.0,
    gap_px: float = 12.0,
    wobble: float = 0.9,
) -> None:
    """Draw an organic hand-drawn dashed black polyline along arbitrary waypoints."""
    if len(pts) < 2:
        return
    # Compute cumulative arc length
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = cum[-1]
    if total < 1.0:
        return

    def sample_at(s: float) -> tuple[float, float]:
        s = max(0.0, min(total, s))
        for i in range(1, len(cum)):
            if cum[i] >= s:
                seg_len = max(1e-6, cum[i] - cum[i - 1])
                t = (s - cum[i - 1]) / seg_len
                return (
                    pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * t,
                    pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * t,
                )
        return pts[-1]

    pos = 0.0
    w_int = max(2, int(round(width)))
    while pos < total:
        d_len = dash_px + rng.uniform(-1.5, 1.5)
        g_len = gap_px + rng.uniform(-1.0, 1.0)
        end = min(total, pos + d_len)
        if end - pos >= 2.0:
            sub_pts: list[tuple[float, float]] = [sample_at(pos)]
            mid = (pos + end) * 0.5
            mx, my = sample_at(mid)
            if wobble > 0:
                mx += rng.uniform(-wobble * 0.45, wobble * 0.45)
                my += rng.uniform(-wobble * 0.45, wobble * 0.45)
            sub_pts.append((mx, my))
            sub_pts.append(sample_at(end))
            draw.line(sub_pts, fill=ink, width=w_int, joint="curve")
        pos = end + g_len


def draw_hand_drawn_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    rng: random.Random,
    ink: str = "#000000",
    width: float = 3.4,
    wobble: float = 1.0,
) -> None:
    """Draw a smooth organic hand-drawn solid polyline in pure black ink."""
    if len(pts) < 2:
        return
    phase = rng.uniform(0.0, math.tau)
    out: list[tuple[float, float]] = []
    n = len(pts)
    for i, (px, py) in enumerate(pts):
        t = i / max(1, n - 1)
        env = math.sin(math.pi * t)
        if env > 0 and wobble > 0:
            jitter = (math.sin(phase + t * math.pi * 2.5) * 0.9 + rng.uniform(-0.35, 0.35)) * wobble * env
            if i == 0:
                tx, ty = pts[1][0] - px, pts[1][1] - py
            elif i == n - 1:
                tx, ty = px - pts[i - 1][0], py - pts[i - 1][1]
            else:
                tx, ty = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
            tlen = math.hypot(tx, ty)
            if tlen > 1e-6:
                px += (-ty / tlen) * jitter
                py += (tx / tlen) * jitter
        out.append((px, py))
    w_int = max(2, int(round(width)))
    draw.line(out, fill=ink, width=w_int, joint="curve")
    r = w_int * 0.45
    for end_pt in (out[0], out[-1]):
        draw.ellipse((end_pt[0] - r, end_pt[1] - r, end_pt[0] + r, end_pt[1] + r), fill=ink)


def draw_hand_drawn_arrow(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    rng: random.Random,
    ink: str = "#000000",
    width: int = 3,
    head_len: float = 16.0,
    wobble: float = 1.1,
) -> None:
    """Draw a hand-sketched line with an open V-shaped arrowhead pointing to p2."""
    draw_hand_drawn_line(draw, p1, p2, rng, ink=ink, width=width, wobble=wobble)
    angle = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    spread = math.radians(26.0)
    left_tip = (
        p2[0] - head_len * math.cos(angle - spread),
        p2[1] - head_len * math.sin(angle - spread),
    )
    right_tip = (
        p2[0] - head_len * math.cos(angle + spread),
        p2[1] - head_len * math.sin(angle + spread),
    )
    draw_hand_drawn_line(draw, p2, left_tip, rng, ink=ink, width=width, wobble=wobble * 0.6)
    draw_hand_drawn_line(draw, p2, right_tip, rng, ink=ink, width=width, wobble=wobble * 0.6)


class DiagramRenderer:
    """Renders structured diagram primitives in hand-drawn style or preserves complex diagrams transparently."""

    def __init__(self, config: AppConfig, text_renderer: TextRenderer) -> None:
        self.config = config
        self.text_renderer = text_renderer
        self.telemetry_by_diagram: dict[tuple[int, int], dict[str, Any]] = {}

    def draw_node(
        self,
        canvas: Image.Image,
        center: tuple[float, float],
        radius: float,
        label: str,
        rng: random.Random,
        font_size_px: int = 24,
    ) -> None:
        """Draw a hand-sketched circular graph/tree node with a centered handwritten label."""
        draw = ImageDraw.Draw(canvas)
        wobble = self.config.handwriting.stroke_wobble if self.config.handwriting.enabled else 0.0
        draw_hand_drawn_circle(draw, center, radius, radius, rng, ink=self.config.page.ink, width=3, wobble=wobble)
        if label:
            tw = self.text_renderer.measure_text_width(label, font_size_px)
            self.text_renderer.render_runs(
                canvas,
                [StyledRun(label)],
                center[0] - tw * 0.5,
                center[1] - font_size_px * 0.55,
                max_width_px=radius * 2.0,
                size_px=font_size_px,
                rng=rng,
                allow_rotation=False,
            )

    def draw_flowchart_box(
        self,
        canvas: Image.Image,
        bbox: BBox,
        label: str,
        rng: random.Random,
        font_size_px: int = 22,
    ) -> None:
        """Draw a hand-sketched rectangular flowchart block with centered handwritten text."""
        draw = ImageDraw.Draw(canvas)
        wobble = self.config.handwriting.stroke_wobble if self.config.handwriting.enabled else 0.0
        draw_hand_drawn_rect(draw, bbox, rng, ink=self.config.page.ink, width=3, wobble=wobble)
        if label:
            box_w = max(20.0, (bbox[2] - bbox[0]) - 20.0)
            self.text_renderer.render_runs(
                canvas,
                [StyledRun(label)],
                bbox[0] + 10.0,
                bbox[1] + 12.0,
                max_width_px=box_w,
                size_px=font_size_px,
                rng=rng,
                align="center",
                allow_rotation=False,
            )

    def render_diagram(
        self,
        canvas: Image.Image,
        diagram: DiagramRegion,
        pdf_reader: PDFReader,
        page_number: int,
        scale_x: float,
        scale_y: float,
        y_shift_px: float,
        rng: random.Random,
    ) -> DiagramRenderResult:
        """Render a detected diagram region (reconstructed primitives OR preserved NOT YET HANDWRITTEN layer)."""
        draw = ImageDraw.Draw(canvas)
        wobble = self.config.handwriting.stroke_wobble if self.config.handwriting.enabled else 0.0
        ink = "#000000"

        dx0 = diagram.bbox[0] * scale_x
        dy0 = diagram.bbox[1] * scale_y + y_shift_px
        dx1 = diagram.bbox[2] * scale_x
        dy1 = diagram.bbox[3] * scale_y + y_shift_px
        target_bbox: BBox = (dx0, dy0, dx1, dy1)

        if diagram.reconstructible and diagram.primitives:
            if self.config.natural_diagram_mode.enabled:
                return self._render_natural_diagram(
                    canvas, draw, diagram, page_number, scale_x, scale_y, y_shift_px, rng, target_bbox, ink, wobble
                )

            # Layer 1: outer card border + lines / polylines / arrows / polygons (edges FIRST)
            layer1 = [
                p for p in diagram.primitives
                if p.kind in ("line", "polyline", "arrow", "polygon")
                or (p.kind == "rect" and not p.fill_white)
            ]
            # Layer 2: filled white shapes (weight pills + circular nodes)
            layer2 = [
                p for p in diagram.primitives
                if p.kind == "circle" or (p.kind == "rect" and p.fill_white)
            ]
            # Layer 3: text labels LAST so edges never cut across nodes/weights/labels
            layer3 = [p for p in diagram.primitives if p.kind == "text_label"]

            for prim in layer1:
                self._render_primitive(canvas, draw, prim, scale_x, scale_y, y_shift_px, rng, ink, wobble)
            for prim in layer2:
                self._render_primitive(canvas, draw, prim, scale_x, scale_y, y_shift_px, rng, ink, wobble)

            drawn_labels: list[str] = []
            for prim in layer3:
                lbl = self._render_primitive(
                    canvas, draw, prim, scale_x, scale_y, y_shift_px, rng, ink, wobble
                )
                if lbl:
                    drawn_labels.append(lbl)

            diagram.status = "HANDWRITTEN"
            rendered_text = " ".join(drawn_labels)
            return DiagramRenderResult(
                bbox=target_bbox,
                status="HANDWRITTEN",
                rendered_box=RenderedBox(
                    element_type="diagram",
                    element_id=f"diagram_{diagram.diagram_id}",
                    bbox=target_bbox,
                    text=rendered_text or "[HANDWRITTEN DIAGRAM]",
                ),
                rendered_text=rendered_text,
            )

        # Complex diagram cannot yet be faithfully reconstructed -> preserve original in separate layer
        # and clearly mark as NOT YET HANDWRITTEN. Never pretend it was handwritten.
        png_bytes = pdf_reader.rasterize_region(page_number, diagram.bbox, dpi=self.config.page.dpi)
        crop = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        target_w = max(1, int(round(dx1 - dx0)))
        target_h = max(1, int(round(dy1 - dy0)))
        if crop.size != (target_w, target_h):
            crop = crop.resize((target_w, target_h), Image.Resampling.LANCZOS)
        canvas.paste(crop, (int(round(dx0)), int(round(dy0))))
        diagram.status = "NOT YET HANDWRITTEN"
        return DiagramRenderResult(
            bbox=target_bbox,
            status="NOT YET HANDWRITTEN",
            rendered_box=RenderedBox(
                element_type="diagram_not_yet_handwritten",
                element_id=f"diagram_{diagram.diagram_id}",
                bbox=target_bbox,
                text="[NOT YET HANDWRITTEN]",
            ),
            rendered_text="",
        )

    def _advance_baseline_rng(
        self,
        diagram: DiagramRegion,
        scale_x: float,
        scale_y: float,
        y_shift_px: float,
        rng: random.Random,
        ink: str,
        wobble: float,
    ) -> None:
        """Consume identical baseline RNG draws on a tiny scratch canvas without touching font telemetry."""
        fm = self.text_renderer.font_manager
        saved_fb = fm._fallback_counts.copy()
        saved_mg = fm._missing_counts.copy()
        saved_fl = fm._font_line_counts.copy()
        saved_fc = fm._font_char_counts.copy()
        try:
            scratch = Image.new("RGB", (16, 16), "#FFFFFF")
            sdraw = ImageDraw.Draw(scratch)
            layer1 = [
                p for p in diagram.primitives
                if p.kind in ("line", "polyline", "arrow", "polygon")
                or (p.kind == "rect" and not p.fill_white)
            ]
            layer2 = [
                p for p in diagram.primitives
                if p.kind == "circle" or (p.kind == "rect" and p.fill_white)
            ]
            layer3 = [p for p in diagram.primitives if p.kind == "text_label"]
            for prim in layer1:
                self._render_primitive(scratch, sdraw, prim, scale_x, scale_y, y_shift_px, rng, ink, wobble)
            for prim in layer2:
                self._render_primitive(scratch, sdraw, prim, scale_x, scale_y, y_shift_px, rng, ink, wobble)
            for prim in layer3:
                self._render_primitive(scratch, sdraw, prim, scale_x, scale_y, y_shift_px, rng, ink, wobble)
        finally:
            fm._fallback_counts = saved_fb
            fm._missing_counts = saved_mg
            fm._font_line_counts = saved_fl
            fm._font_char_counts = saved_fc

    def _render_natural_diagram(
        self,
        canvas: Image.Image,
        draw: ImageDraw.ImageDraw,
        diagram: DiagramRegion,
        page_number: int,
        scale_x: float,
        scale_y: float,
        y_shift_px: float,
        rng: random.Random,
        target_bbox: BBox,
        ink: str,
        wobble: float,
    ) -> DiagramRenderResult:
        """Render a reconstructed diagram using the isolated Natural Diagram Mode layer."""
        nd_cfg = self.config.natural_diagram_mode
        # Keep page-level RNG state aligned with baseline so text/tables outside diagrams are unchanged
        self._advance_baseline_rng(diagram, scale_x, scale_y, y_shift_px, rng, ink, wobble)

        diag_rng = random.Random(nd_cfg.seed + page_number * 10007 + diagram.diagram_id * 997)
        transform = compute_natural_diagram_transform(
            diagram, scale_x, scale_y, y_shift_px, nd_cfg, diag_rng
        )

        indexed_prims = list(enumerate(diagram.primitives))
        layer1 = [
            (i, p) for i, p in indexed_prims
            if p.kind in ("line", "polyline", "arrow", "polygon")
            or (p.kind == "rect" and not p.fill_white)
        ]
        layer2 = [
            (i, p) for i, p in indexed_prims
            if p.kind == "circle" or (p.kind == "rect" and p.fill_white)
        ]
        layer3 = [(i, p) for i, p in indexed_prims if p.kind == "text_label"]

        inline_knockout_zones: dict[int, tuple[float, float, float, float]] = {}
        dash_knockout_zones: list[tuple[float, float, float, float]] = []
        if nd_cfg.inline_edge_label_knockout:
            dashed_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
            for idx, prim in layer1:
                if prim.kind in ("line", "polyline") and prim.dashed:
                    pts = transform.prim_points.get(idx, [])
                    for si in range(len(pts) - 1):
                        dashed_segments.append((pts[si], pts[si + 1]))
            if dashed_segments:
                for idx, prim in layer3:
                    if not (prim.fill_white and prim.label):
                        continue
                    bb = transform.prim_bboxes.get(idx)
                    if bb is None:
                        continue
                    bx0, by0, bx1, by1 = bb
                    bw = bx1 - bx0
                    if bw > 120.0:
                        continue
                    cx = (bx0 + bx1) * 0.5
                    cy = (by0 + by1) * 0.5
                    min_d = min(
                        _point_to_segment_dist((cx, cy), a, b)[0] for a, b in dashed_segments
                    )
                    if min_d <= 6.0:
                        if prim.font_size_pt > 0:
                            raw_sz = prim.font_size_pt * scale_x * 0.88
                            sz_px = max(21, min(36, int(round(raw_sz))))
                        else:
                            sz_px = self.config.font.table_size
                        tw = self.text_renderer.measure_text_width(
                            prim.label, sz_px, font_key=PRIMARY_FONT_KEY, is_bold=prim.is_bold
                        )
                        skip_rx = tw * 0.5 + 11.5
                        skip_ry = sz_px * 0.52 + 6.5
                        ko_rx = tw * 0.5 + 8.5
                        ko_ry = sz_px * 0.48 + 4.5
                        dash_knockout_zones.append((cx, cy, skip_rx, skip_ry))
                        inline_knockout_zones[idx] = (cx, cy, ko_rx, ko_ry)

        ko_arg = dash_knockout_zones if dash_knockout_zones else None
        ss = max(1, min(2, int(self.config.rendering.diagram_supersample)))
        cohesion_on = bool(self.config.natural_physics.enabled and self.config.natural_physics.diagram_cohesion)

        if ss > 1:
            pad_px = 28
            x0_i = max(0, int(math.floor(target_bbox[0])) - pad_px)
            y0_i = max(0, int(math.floor(target_bbox[1])) - pad_px)
            x1_i = min(canvas.width, int(math.ceil(target_bbox[2])) + pad_px)
            y1_i = min(canvas.height, int(math.ceil(target_bbox[3])) + pad_px)
            crop_w = max(8, x1_i - x0_i)
            crop_h = max(8, y1_i - y0_i)
            ss_canvas = Image.new("RGB", (crop_w * ss, crop_h * ss), "#FFFFFF")
            ss_draw = ImageDraw.Draw(ss_canvas)
            ss_transform = _scale_transform(transform, float(x0_i), float(y0_i), float(ss))
            ss_ko = (
                [((kx - x0_i) * ss, (ky - y0_i) * ss, krx * ss, kry * ss) for kx, ky, krx, kry in dash_knockout_zones]
                if dash_knockout_zones
                else None
            )
            ss_nd_cfg = copy.deepcopy(nd_cfg)
            if cohesion_on:
                ss_nd_cfg.line_wobble = min(
                    ss_nd_cfg.line_wobble, max(1.6, self.config.handwriting.baseline_variation * 1.35)
                )
            ss_nd_cfg.line_wobble *= ss
            ss_nd_cfg.concentric_center_jitter *= ss
            ss_nd_cfg.concentric_min_gap_px *= ss
            for idx, prim in layer1:
                self._render_natural_primitive(
                    ss_canvas, ss_draw, idx, prim, ss_transform, scale_x * ss, diag_rng,
                    dash_knockout_zones=ss_ko,
                    stroke_scale=float(ss),
                    nd_cfg_override=ss_nd_cfg,
                )
            for idx, prim in layer2:
                self._render_natural_primitive(
                    ss_canvas, ss_draw, idx, prim, ss_transform, scale_x * ss, diag_rng,
                    stroke_scale=float(ss),
                    nd_cfg_override=ss_nd_cfg,
                )
            down = ss_canvas.resize((crop_w, crop_h), Image.Resampling.LANCZOS)
            if self.config.rendering.soft_luminance_clamp:
                down = apply_soft_luminance_clamp(down)
            canvas.paste(down, (x0_i, y0_i))
            transform.dash_lengths.extend(d / ss for d in ss_transform.dash_lengths)
            transform.gap_lengths.extend(g / ss for g in ss_transform.gap_lengths)
            transform.concentric_stats.extend(ss_transform.concentric_stats)
        else:
            eff_nd_cfg = copy.deepcopy(nd_cfg) if cohesion_on else None
            if eff_nd_cfg is not None:
                eff_nd_cfg.line_wobble = min(
                    eff_nd_cfg.line_wobble, max(1.6, self.config.handwriting.baseline_variation * 1.35)
                )
            for idx, prim in layer1:
                self._render_natural_primitive(
                    canvas, draw, idx, prim, transform, scale_x, diag_rng,
                    dash_knockout_zones=ko_arg,
                    nd_cfg_override=eff_nd_cfg,
                )
            for idx, prim in layer2:
                self._render_natural_primitive(
                    canvas, draw, idx, prim, transform, scale_x, diag_rng,
                    nd_cfg_override=eff_nd_cfg,
                )

        drawn_labels: list[str] = []
        for idx, prim in layer3:
            lbl = self._render_natural_primitive(
                canvas, draw, idx, prim, transform, scale_x, diag_rng,
                inline_knockout_zones=inline_knockout_zones if inline_knockout_zones else None,
            )
            if lbl:
                drawn_labels.append(lbl)

        telemetry = transform.to_telemetry_dict()
        telemetry["diagram_id"] = diagram.diagram_id
        telemetry["page_number"] = page_number
        telemetry["seed"] = nd_cfg.seed
        telemetry["supersample"] = ss
        self.telemetry_by_diagram[(page_number, diagram.diagram_id)] = telemetry

        diagram.status = "HANDWRITTEN"
        rendered_text = " ".join(drawn_labels)
        return DiagramRenderResult(
            bbox=target_bbox,
            status="HANDWRITTEN",
            rendered_box=RenderedBox(
                element_type="diagram",
                element_id=f"diagram_{diagram.diagram_id}",
                bbox=target_bbox,
                text=rendered_text or "[HANDWRITTEN DIAGRAM]",
            ),
            rendered_text=rendered_text,
            natural_telemetry=telemetry,
            knockout_zones=list(inline_knockout_zones.values()),
            transform=transform,
        )

    def _render_natural_primitive(
        self,
        canvas: Image.Image,
        draw: ImageDraw.ImageDraw,
        idx: int,
        prim: DiagramPrimitive,
        transform: DiagramTransform,
        scale_x: float,
        rng: random.Random,
        *,
        dash_knockout_zones: list[tuple[float, float, float, float]] | None = None,
        inline_knockout_zones: dict[int, tuple[float, float, float, float]] | None = None,
        stroke_scale: float = 1.0,
        nd_cfg_override=None,
    ) -> str:
        nd_cfg = nd_cfg_override if nd_cfg_override is not None else self.config.natural_diagram_mode
        dir_stroke = bool(self.config.human_layout.enabled and self.config.human_layout.directional_graph_stroke)
        s = stroke_scale
        ink = "#000000"
        bg = "#FFFFFF"

        if prim.kind == "line":
            pts = transform.prim_points.get(idx, [])
            if len(pts) < 2:
                return ""
            p1, p2 = pts[0], pts[-1]
            if prim.dashed:
                if prim.highlighted:
                    draw_natural_dashed_polyline(
                        draw, [p1, p2], rng, nd_cfg, width=5.0 * s, dash_px=21.0 * s, gap_px=10.5 * s,
                        dash_lengths_out=transform.dash_lengths, gap_lengths_out=transform.gap_lengths, ink=ink,
                        knockout_zones=dash_knockout_zones,
                        directional_stroke=dir_stroke,
                    )
                else:
                    draw_natural_dashed_polyline(
                        draw, [p1, p2], rng, nd_cfg, width=2.4 * s, dash_px=18.0 * s, gap_px=12.0 * s,
                        dash_lengths_out=transform.dash_lengths, gap_lengths_out=transform.gap_lengths, ink=ink,
                        knockout_zones=dash_knockout_zones,
                        directional_stroke=dir_stroke,
                    )
            else:
                lw = (5.6 if prim.highlighted else 3.4) * s
                draw_natural_line(draw, p1, p2, rng, nd_cfg, width=lw, ink=ink, directional_stroke=dir_stroke)
            return ""

        if prim.kind == "polyline":
            pts = transform.prim_points.get(idx, [])
            if len(pts) < 2:
                return ""
            if prim.dashed:
                if prim.highlighted:
                    draw_natural_dashed_polyline(
                        draw, pts, rng, nd_cfg, width=5.0 * s, dash_px=21.0 * s, gap_px=10.5 * s,
                        dash_lengths_out=transform.dash_lengths, gap_lengths_out=transform.gap_lengths, ink=ink,
                        knockout_zones=dash_knockout_zones,
                        directional_stroke=dir_stroke,
                    )
                else:
                    draw_natural_dashed_polyline(
                        draw, pts, rng, nd_cfg, width=2.4 * s, dash_px=18.0 * s, gap_px=12.0 * s,
                        dash_lengths_out=transform.dash_lengths, gap_lengths_out=transform.gap_lengths, ink=ink,
                        knockout_zones=dash_knockout_zones,
                        directional_stroke=dir_stroke,
                    )
            else:
                lw = (5.6 if prim.highlighted else 3.4) * s
                draw_natural_polyline(draw, pts, rng, nd_cfg, width=lw, ink=ink, directional_stroke=dir_stroke)
            return ""

        if prim.kind == "arrow":
            pts = transform.prim_points.get(idx, [])
            if len(pts) < 2:
                return ""
            lw = (5.0 if prim.highlighted else 3.0) * s
            draw_natural_arrow(draw, pts[0], pts[-1], rng, nd_cfg, width=lw, head_len=16.0 * s, ink=ink)
            return ""

        if prim.kind == "polygon":
            pts = transform.prim_points.get(idx, [])
            if len(pts) < 3:
                return ""
            draw_natural_arrowhead_polygon(draw, pts, rng, nd_cfg, ink=ink)
            return ""

        if prim.kind == "rect":
            rb = transform.prim_bboxes.get(idx)
            if rb is None:
                return ""
            is_card = idx == transform.card_frame_idx
            tilt_deg = transform.prim_tilts.get(idx, 0.0)
            if prim.fill_white:
                pad = 3.0 * s
                padded: BBox = (rb[0] - pad, rb[1] - pad, rb[2] + pad, rb[3] + pad)
                bw = (3.6 if prim.highlighted else 2.2) * s
                draw_natural_rect(
                    draw, padded, rng, nd_cfg, width=bw, fill_white=True,
                    is_card_frame=False, tilt_deg=tilt_deg, ink=ink,
                )
            else:
                bw = max(2.2, min(3.2, prim.stroke_width * 2.0)) * s
                draw_natural_rect(
                    draw, rb, rng, nd_cfg, width=bw, fill_white=False,
                    is_card_frame=is_card, tilt_deg=tilt_deg, ink=ink,
                )
            return ""

        if prim.kind == "circle":
            circ = transform.prim_circles.get(idx)
            if circ is None:
                return ""
            cx, cy, rx, ry = circ
            draw_natural_circle(
                draw, (cx, cy), rx, ry, rng, nd_cfg,
                width=4.0 * s, fill_white=prim.fill_white, highlighted=prim.highlighted, ink=ink,
                concentric_stats_out=transform.concentric_stats,
                directional_stroke=dir_stroke,
            )
            return ""

        if prim.kind == "text_label" and prim.label:
            bb = transform.prim_bboxes.get(idx)
            if bb is None:
                return ""
            bx0, by0, bx1, by1 = bb
            bw = bx1 - bx0
            cx = (bx0 + bx1) * 0.5
            cy = (by0 + by1) * 0.5

            dpi_scale = self.config.page.dpi / 300.0
            if prim.font_size_pt > 0:
                raw_sz = prim.font_size_pt * scale_x * 0.88
                sz_lo = max(10, int(round(21 * dpi_scale)))
                sz_hi = max(14, int(round(36 * dpi_scale)))
                sz_px = max(sz_lo, min(sz_hi, int(round(raw_sz))))
            else:
                sz_px = self.config.font.table_size

            tw = self.text_renderer.measure_text_width(
                prim.label, sz_px, font_key=PRIMARY_FONT_KEY, is_bold=prim.is_bold
            )
            is_wide_caption = bw > 400.0
            if not is_wide_caption and not prim.fill_white and bw >= 30.0:
                min_sz = 14 if bw < 100.0 else 15
                while sz_px > min_sz and tw > bw - 8.0:
                    sz_px -= 1
                    tw = self.text_renderer.measure_text_width(
                        prim.label, sz_px, font_key=PRIMARY_FONT_KEY, is_bold=prim.is_bold
                    )
            if is_wide_caption:
                max_w = max(bw, tw + 24.0)
                tx = bx0
                ty = cy - sz_px * 0.56
                align = "center"
            elif not prim.fill_white and bw >= 30.0:
                max_w = max(bw, tw + 8.0)
                tx = cx - max_w * 0.5
                ty = cy - sz_px * 0.56
                align = "center"
            else:
                max_w = max(bw + 48.0, tw + 24.0)
                tx = cx - max_w * 0.5
                ty = cy - sz_px * 0.56
                align = "center"
                if inline_knockout_zones and idx in inline_knockout_zones:
                    kcx, kcy, ko_rx, ko_ry = inline_knockout_zones[idx]
                    draw.ellipse(
                        [kcx - ko_rx, kcy - ko_ry, kcx + ko_rx, kcy + ko_ry],
                        fill=bg,
                    )
                elif prim.fill_white:
                    kpad_x = 5.0
                    kpad_y = 3.0
                    draw.rectangle(
                        [
                            cx - tw * 0.5 - kpad_x,
                            cy - sz_px * 0.50 - kpad_y,
                            cx + tw * 0.5 + kpad_x,
                            cy + sz_px * 0.44 + kpad_y,
                        ],
                        fill=bg,
                    )

            self.text_renderer.render_runs(
                canvas,
                [StyledRun(prim.label, is_bold=prim.is_bold)],
                tx,
                ty,
                max_width_px=max_w,
                size_px=sz_px,
                rng=rng,
                align=align,
                allow_rotation=False,
                role="diagram_label",
                is_critical=True,
                allow_secondary_fonts=False,
                font_key_override=PRIMARY_FONT_KEY,
            )
            return prim.label

        return ""

    def _render_primitive(
        self,
        canvas: Image.Image,
        draw: ImageDraw.ImageDraw,
        prim: DiagramPrimitive,
        scale_x: float,
        scale_y: float,
        y_shift_px: float,
        rng: random.Random,
        ink: str,
        wobble: float,
    ) -> str:
        bg = "#FFFFFF"
        if prim.kind == "line" and len(prim.points) >= 2:
            p1 = (prim.points[0][0] * scale_x, prim.points[0][1] * scale_y + y_shift_px)
            p2 = (prim.points[1][0] * scale_x, prim.points[1][1] * scale_y + y_shift_px)
            if prim.dashed:
                if prim.highlighted:
                    draw_hand_drawn_dashed_polyline(
                        draw, [p1, p2], rng, ink=ink, width=4.0, dash_px=20.0, gap_px=10.0, wobble=wobble * 0.7
                    )
                else:
                    draw_hand_drawn_dashed_polyline(
                        draw, [p1, p2], rng, ink=ink, width=2.2, dash_px=18.0, gap_px=12.0, wobble=wobble * 0.7
                    )
            else:
                lw = 5.6 if prim.highlighted else 3.4
                draw_hand_drawn_line(
                    draw, p1, p2, rng, ink=ink, width=lw, wobble=wobble * 0.75, thickness_variation=0.14
                )
            return ""

        if prim.kind == "polyline" and len(prim.points) >= 2:
            pts = [(px * scale_x, py * scale_y + y_shift_px) for px, py in prim.points]
            if prim.dashed:
                if prim.highlighted:
                    draw_hand_drawn_dashed_polyline(
                        draw, pts, rng, ink=ink, width=4.0, dash_px=20.0, gap_px=10.0, wobble=wobble * 0.65
                    )
                else:
                    draw_hand_drawn_dashed_polyline(
                        draw, pts, rng, ink=ink, width=2.2, dash_px=18.0, gap_px=12.0, wobble=wobble * 0.65
                    )
            else:
                lw = 5.6 if prim.highlighted else 3.4
                draw_hand_drawn_polyline(draw, pts, rng, ink=ink, width=lw, wobble=wobble * 0.55)
            return ""

        if prim.kind == "arrow" and len(prim.points) >= 2:
            p1 = (prim.points[0][0] * scale_x, prim.points[0][1] * scale_y + y_shift_px)
            p2 = (prim.points[1][0] * scale_x, prim.points[1][1] * scale_y + y_shift_px)
            lw = 5 if prim.highlighted else 3
            draw_hand_drawn_arrow(draw, p1, p2, rng, ink=ink, width=lw, wobble=wobble)
            return ""

        if prim.kind == "polygon" and len(prim.points) >= 3:
            pts = [(px * scale_x, py * scale_y + y_shift_px) for px, py in prim.points]
            draw.polygon(pts, fill=ink)
            return ""

        if prim.kind == "rect":
            rb: BBox = (
                prim.bbox[0] * scale_x,
                prim.bbox[1] * scale_y + y_shift_px,
                prim.bbox[2] * scale_x,
                prim.bbox[3] * scale_y + y_shift_px,
            )
            if prim.fill_white:
                pad = 3.0
                padded: BBox = (rb[0] - pad, rb[1] - pad, rb[2] + pad, rb[3] + pad)
                draw.rectangle([padded[0], padded[1], padded[2], padded[3]], fill=bg)
                bw = 3.6 if prim.highlighted else 2.2
                draw_hand_drawn_rect(draw, padded, rng, ink=ink, width=bw, wobble=wobble * 0.45)
            else:
                bw = max(2.2, min(3.2, prim.stroke_width * 2.0))
                draw_hand_drawn_rect(draw, rb, rng, ink=ink, width=bw, wobble=wobble * 0.75)
            return ""

        if prim.kind == "circle":
            cx = (prim.bbox[0] + prim.bbox[2]) * 0.5 * scale_x
            cy = (prim.bbox[1] + prim.bbox[3]) * 0.5 * scale_y + y_shift_px
            rx = (prim.bbox[2] - prim.bbox[0]) * 0.5 * scale_x
            ry = (prim.bbox[3] - prim.bbox[1]) * 0.5 * scale_y
            if prim.fill_white:
                draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=bg)
            draw_hand_drawn_circle(draw, (cx, cy), rx, ry, rng, ink=ink, width=4, wobble=wobble * 0.65)
            if prim.highlighted and rx > 12.0 and ry > 12.0:
                draw_hand_drawn_circle(
                    draw, (cx, cy), rx - 7.5, ry - 7.5, rng, ink=ink, width=2, wobble=wobble * 0.5
                )
            return ""

        if prim.kind == "text_label" and prim.label:
            bx0 = prim.bbox[0] * scale_x
            by0 = prim.bbox[1] * scale_y + y_shift_px
            bx1 = prim.bbox[2] * scale_x
            by1 = prim.bbox[3] * scale_y + y_shift_px
            bw = bx1 - bx0
            cx = (bx0 + bx1) * 0.5
            cy = (by0 + by1) * 0.5

            if prim.font_size_pt > 0:
                # Slight calibration matching handwriting legibility at 300 DPI
                raw_sz = prim.font_size_pt * scale_x * 0.88
                sz_px = max(21, min(36, int(round(raw_sz))))
            else:
                sz_px = self.config.font.table_size

            tw = self.text_renderer.measure_text_width(
                prim.label, sz_px, font_key=PRIMARY_FONT_KEY, is_bold=prim.is_bold
            )
            is_wide_caption = bw > 400.0
            if not is_wide_caption and not prim.fill_white and bw >= 30.0:
                min_sz = 14 if bw < 100.0 else 15
                while sz_px > min_sz and tw > bw - 8.0:
                    sz_px -= 1
                    tw = self.text_renderer.measure_text_width(
                        prim.label, sz_px, font_key=PRIMARY_FONT_KEY, is_bold=prim.is_bold
                    )
            if is_wide_caption:
                max_w = max(bw, tw + 24.0)
                tx = bx0
                ty = cy - sz_px * 0.56
                align = "center"
            elif not prim.fill_white and bw >= 30.0:
                max_w = max(bw, tw + 8.0)
                tx = cx - max_w * 0.5
                ty = cy - sz_px * 0.56
                align = "center"
            else:
                max_w = max(bw + 48.0, tw + 24.0)
                tx = cx - max_w * 0.5
                ty = cy - sz_px * 0.56
                align = "center"
                if prim.fill_white:
                    # Clean white knockout rectangle behind unboxed weight labels on dashed lines
                    kpad_x = 8.0
                    kpad_y = 4.0
                    draw.rectangle(
                        [
                            cx - tw * 0.5 - kpad_x,
                            cy - sz_px * 0.50 - kpad_y,
                            cx + tw * 0.5 + kpad_x,
                            cy + sz_px * 0.44 + kpad_y,
                        ],
                        fill=bg,
                    )

            self.text_renderer.render_runs(
                canvas,
                [StyledRun(prim.label, is_bold=prim.is_bold)],
                tx,
                ty,
                max_width_px=max_w,
                size_px=sz_px,
                rng=rng,
                align=align,
                allow_rotation=False,
                role="diagram_label",
                is_critical=True,
                allow_secondary_fonts=False,
                font_key_override=PRIMARY_FONT_KEY,
            )
            return prim.label

        return ""
