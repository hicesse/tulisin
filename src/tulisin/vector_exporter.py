"""Standalone vector diagram exporter (SVG & PDF) with exact A4 coordinate alignment and copy guides."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from reportlab.lib import colors
from reportlab.pdfgen import canvas as rl_canvas

from tulisin.models import BBox, DiagramPrimitive, DiagramRegion
from tulisin.natural_diagram import DiagramTransform, directional_nib_factor

A4_WIDTH_PT = 595.28
A4_HEIGHT_PT = 841.89


@dataclass
class ExportedDiagramArtifact:
    page_number: int
    diagram_id: int
    bbox_pt: BBox
    svg_path: str | None = None
    pdf_path: str | None = None
    nodes: list[dict[str, Any]] = field(default_factory=list)


def _extract_diagram_nodes_pt(
    diagram: DiagramRegion,
    *,
    transform: DiagramTransform | None = None,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    y_shift_px: float = 0.0,
) -> list[dict[str, Any]]:
    """Extract ordered graph/tree circular nodes with deterministic indices and A4 point coordinates."""
    circles: list[tuple[int, float, float, float, float, bool]] = []
    for idx, prim in enumerate(diagram.primitives):
        if prim.kind != "circle":
            continue
        if transform is not None and idx in transform.prim_circles and scale_x > 0 and scale_y > 0:
            cx_px, cy_px, rx_px, ry_px = transform.prim_circles[idx]
            cx = cx_px / scale_x
            cy = (cy_px - y_shift_px) / scale_y
            rx = rx_px / scale_x
            ry = ry_px / scale_y
        else:
            cx = (prim.bbox[0] + prim.bbox[2]) * 0.5
            cy = (prim.bbox[1] + prim.bbox[3]) * 0.5
            rx = (prim.bbox[2] - prim.bbox[0]) * 0.5
            ry = (prim.bbox[3] - prim.bbox[1]) * 0.5
        if rx < 5.0:
            continue
        circles.append((idx, cx, cy, rx, ry, prim.highlighted))

    # Match labels inside each circle
    labels: list[tuple[float, float, str]] = []
    for idx, prim in enumerate(diagram.primitives):
        if prim.kind == "text_label" and prim.label:
            if transform is not None and idx in transform.prim_bboxes and scale_x > 0 and scale_y > 0:
                bb = transform.prim_bboxes[idx]
                lx = ((bb[0] + bb[2]) * 0.5) / scale_x
                ly = (((bb[1] + bb[3]) * 0.5) - y_shift_px) / scale_y
            else:
                lx = (prim.bbox[0] + prim.bbox[2]) * 0.5
                ly = (prim.bbox[1] + prim.bbox[3]) * 0.5
            labels.append((lx, ly, prim.label.strip()))

    # Deterministic reading-order sort (top-to-bottom, left-to-right) for consistent node indices
    circles.sort(key=lambda item: (round(item[2] / 6.0), item[1]))
    nodes: list[dict[str, Any]] = []
    for node_idx, (prim_idx, cx, cy, rx, ry, highlighted) in enumerate(circles):
        matched_label = ""
        best_d = max(rx, ry) + 4.0
        for lx, ly, ltxt in labels:
            d = math.hypot(lx - cx, ly - cy)
            if d <= best_d:
                best_d = d
                matched_label = ltxt
        nodes.append(
            {
                "index": node_idx,
                "prim_index": prim_idx,
                "label": matched_label,
                "cx_pt": round(cx, 2),
                "cy_pt": round(cy, 2),
                "rx_pt": round(rx, 2),
                "ry_pt": round(ry, 2),
                "highlighted": highlighted,
            }
        )
    return nodes


def _prim_points_pt(
    idx: int,
    prim: DiagramPrimitive,
    transform: DiagramTransform | None,
    scale_x: float,
    scale_y: float,
    y_shift_px: float,
) -> list[tuple[float, float]]:
    if transform is not None and idx in transform.prim_points and scale_x > 0 and scale_y > 0:
        return [(px / scale_x, (py - y_shift_px) / scale_y) for px, py in transform.prim_points[idx]]
    return [(float(px), float(py)) for px, py in prim.points]


def _prim_bbox_pt(
    idx: int,
    prim: DiagramPrimitive,
    transform: DiagramTransform | None,
    scale_x: float,
    scale_y: float,
    y_shift_px: float,
) -> BBox:
    if transform is not None and idx in transform.prim_bboxes and scale_x > 0 and scale_y > 0:
        bb = transform.prim_bboxes[idx]
        return (
            bb[0] / scale_x,
            (bb[1] - y_shift_px) / scale_y,
            bb[2] / scale_x,
            (bb[3] - y_shift_px) / scale_y,
        )
    return (float(prim.bbox[0]), float(prim.bbox[1]), float(prim.bbox[2]), float(prim.bbox[3]))


def export_diagram_svg(
    diagram: DiagramRegion,
    output_svg: str | Path,
    *,
    page_number: int = 1,
    page_width_pt: float = A4_WIDTH_PT,
    page_height_pt: float = A4_HEIGHT_PT,
    transform: DiagramTransform | None = None,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    y_shift_px: float = 0.0,
    include_grid: bool = False,
    grid_step_pt: float = 20.0,
    include_node_indices: bool = False,
    ghost_mode: bool = False,
    trace_opacity: float = 1.0,
    ghost_color: str = "#8FA8C8",
    directional_stroke: bool = False,
) -> tuple[Path, list[dict[str, Any]]]:
    """Export a reconstructed DiagramRegion as a standalone A4-coordinate SVG with optional grid & node indices."""
    out_path = Path(output_svg).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bx0, by0, bx1, by1 = diagram.bbox
    pad = 8.0
    vx0 = max(0.0, bx0 - pad)
    vy0 = max(0.0, by0 - pad)
    vw = max(20.0, (bx1 - bx0) + pad * 2)
    vh = max(20.0, (by1 - by0) + pad * 2)

    ink_stroke = ghost_color if ghost_mode else "#000000"
    op = max(0.05, min(1.0, float(trace_opacity)))
    nodes = _extract_diagram_nodes_pt(
        diagram,
        transform=transform,
        scale_x=scale_x,
        scale_y=scale_y,
        y_shift_px=y_shift_px,
    )

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{vw:.2f}pt" height="{vh:.2f}pt" '
            f'viewBox="{vx0:.2f} {vy0:.2f} {vw:.2f} {vh:.2f}" '
            f'data-page="{page_number}" data-diagram-id="{diagram.diagram_id}" '
            f'data-a4-page-size="{page_width_pt:.2f}x{page_height_pt:.2f}" '
            f'data-page-bbox="{bx0:.2f},{by0:.2f},{bx1:.2f},{by1:.2f}" '
            f'data-directional-stroke="{"true" if directional_stroke else "false"}">'
        ),
        f'  <rect x="{vx0:.2f}" y="{vy0:.2f}" width="{vw:.2f}" height="{vh:.2f}" fill="#FFFFFF"/>',
    ]

    if include_grid and grid_step_pt >= 4.0:
        step = float(grid_step_pt)
        lines.append('  <g id="coordinate-grid" stroke="#D8E2EC" stroke-width="0.4" opacity="0.85">')
        gx = math.floor(vx0 / step) * step
        while gx <= vx0 + vw:
            lines.append(f'    <line x1="{gx:.2f}" y1="{vy0:.2f}" x2="{gx:.2f}" y2="{vy0 + vh:.2f}"/>')
            gx += step
        gy = math.floor(vy0 / step) * step
        while gy <= vy0 + vh:
            lines.append(f'    <line x1="{vx0:.2f}" y1="{gy:.2f}" x2="{vx0 + vw:.2f}" y2="{gy:.2f}"/>')
            gy += step
        lines.append("  </g>")

    lines.append(f'  <g id="diagram-primitives" opacity="{op:.3f}">')

    indexed = list(enumerate(diagram.primitives))
    layer1 = [
        (i, p) for i, p in indexed
        if p.kind in ("line", "polyline", "arrow", "polygon")
        or (p.kind == "rect" and not p.fill_white)
    ]
    layer2 = [
        (i, p) for i, p in indexed
        if p.kind == "circle" or (p.kind == "rect" and p.fill_white)
    ]
    layer3 = [(i, p) for i, p in indexed if p.kind == "text_label"]

    for idx, prim in layer1:
        sw = max(0.8, float(prim.stroke_width or 1.2))
        if prim.highlighted:
            sw = max(sw, 1.8)
        dash_attr = ' stroke-dasharray="5,3.5"' if prim.dashed else ""
        if prim.kind == "line":
            pts = _prim_points_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
            if len(pts) >= 2:
                eff_sw = sw * (
                    directional_nib_factor(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
                    if directional_stroke
                    else 1.0
                )
                lines.append(
                    f'    <line x1="{pts[0][0]:.2f}" y1="{pts[0][1]:.2f}" '
                    f'x2="{pts[-1][0]:.2f}" y2="{pts[-1][1]:.2f}" '
                    f'stroke="{ink_stroke}" stroke-width="{eff_sw:.2f}" stroke-linecap="round"{dash_attr}/>'
                )
        elif prim.kind in ("polyline", "arrow"):
            pts = _prim_points_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
            if len(pts) >= 2:
                eff_sw = sw * (
                    directional_nib_factor(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
                    if directional_stroke
                    else 1.0
                )
                pts_str = " ".join(f"{px:.2f},{py:.2f}" for px, py in pts)
                lines.append(
                    f'    <polyline points="{pts_str}" fill="none" '
                    f'stroke="{ink_stroke}" stroke-width="{eff_sw:.2f}" stroke-linecap="round" stroke-linejoin="round"{dash_attr}/>'
                )
                if prim.kind == "arrow":
                    p1, p2 = pts[-2], pts[-1]
                    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
                    hl = 5.5
                    for sgn in (-1.0, 1.0):
                        tx = p2[0] - hl * math.cos(ang + sgn * 0.45)
                        ty = p2[1] - hl * math.sin(ang + sgn * 0.45)
                        lines.append(
                            f'    <line x1="{p2[0]:.2f}" y1="{p2[1]:.2f}" x2="{tx:.2f}" y2="{ty:.2f}" '
                            f'stroke="{ink_stroke}" stroke-width="{sw:.2f}" stroke-linecap="round"/>'
                        )
        elif prim.kind == "polygon":
            pts = _prim_points_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
            if len(pts) >= 3:
                pts_str = " ".join(f"{px:.2f},{py:.2f}" for px, py in pts)
                lines.append(f'    <polygon points="{pts_str}" fill="{ink_stroke}"/>')
        elif prim.kind == "rect":
            rb = _prim_bbox_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
            lines.append(
                f'    <rect x="{rb[0]:.2f}" y="{rb[1]:.2f}" width="{max(1.0, rb[2]-rb[0]):.2f}" '
                f'height="{max(1.0, rb[3]-rb[1]):.2f}" fill="none" stroke="{ink_stroke}" stroke-width="{sw:.2f}"/>'
            )

    node_by_prim = {n["prim_index"]: n for n in nodes}
    for idx, prim in layer2:
        if prim.kind == "circle":
            if transform is not None and idx in transform.prim_circles and scale_x > 0 and scale_y > 0:
                cx_px, cy_px, rx_px, ry_px = transform.prim_circles[idx]
                cx, cy, rx, ry = cx_px / scale_x, (cy_px - y_shift_px) / scale_y, rx_px / scale_x, ry_px / scale_y
            else:
                cx = (prim.bbox[0] + prim.bbox[2]) * 0.5
                cy = (prim.bbox[1] + prim.bbox[3]) * 0.5
                rx = (prim.bbox[2] - prim.bbox[0]) * 0.5
                ry = (prim.bbox[3] - prim.bbox[1]) * 0.5
            fill_col = "#FFFFFF" if prim.fill_white else "none"
            n_info = node_by_prim.get(idx)
            n_attr = f' data-node-index="{n_info["index"]}" data-node-label="{xml_escape(n_info["label"])}"' if n_info else ""
            lines.append(
                f'    <ellipse cx="{cx:.2f}" cy="{cy:.2f}" rx="{rx:.2f}" ry="{ry:.2f}" '
                f'fill="{fill_col}" stroke="{ink_stroke}" stroke-width="1.4"{n_attr}/>'
            )
            if prim.highlighted and rx > 5.0 and ry > 5.0:
                lines.append(
                    f'    <ellipse cx="{cx:.2f}" cy="{cy:.2f}" rx="{max(2.0, rx - 2.6):.2f}" ry="{max(2.0, ry - 2.6):.2f}" '
                    f'fill="none" stroke="{ink_stroke}" stroke-width="0.9"/>'
                )
        elif prim.kind == "rect":
            rb = _prim_bbox_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
            lines.append(
                f'    <rect x="{rb[0]:.2f}" y="{rb[1]:.2f}" width="{max(1.0, rb[2]-rb[0]):.2f}" '
                f'height="{max(1.0, rb[3]-rb[1]):.2f}" fill="#FFFFFF" stroke="{ink_stroke}" stroke-width="0.9"/>'
            )

    for idx, prim in layer3:
        if not prim.label:
            continue
        rb = _prim_bbox_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
        cx = (rb[0] + rb[2]) * 0.5
        cy = (rb[1] + rb[3]) * 0.5
        fs = float(prim.font_size_pt) if prim.font_size_pt > 0 else 8.5
        if prim.fill_white:
            kw = max(rb[2] - rb[0], len(prim.label) * fs * 0.55) + 4.0
            kh = max(rb[3] - rb[1], fs * 1.1) + 2.0
            lines.append(
                f'    <rect x="{cx - kw * 0.5:.2f}" y="{cy - kh * 0.5:.2f}" '
                f'width="{kw:.2f}" height="{kh:.2f}" fill="#FFFFFF" stroke="none"/>'
            )
        weight = "bold" if prim.is_bold else "normal"
        lines.append(
            f'    <text x="{cx:.2f}" y="{cy + fs * 0.34:.2f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="{fs:.1f}" font-weight="{weight}" '
            f'fill="{ink_stroke}">{xml_escape(prim.label)}</text>'
        )

    if include_node_indices and nodes:
        lines.append('  <g id="node-indices" font-family="monospace" font-size="6.5" fill="#4A6B8A">')
        for n in nodes:
            ix = n["cx_pt"] + n["rx_pt"] * 0.78
            iy = n["cy_pt"] - n["ry_pt"] * 0.78
            lines.append(f'    <text x="{ix:.2f}" y="{iy:.2f}">#{n["index"]}</text>')
        lines.append("  </g>")

    lines.append("  </g>")
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path, nodes


def export_diagram_pdf(
    diagram: DiagramRegion,
    output_pdf: str | Path,
    *,
    page_number: int = 1,
    page_width_pt: float = A4_WIDTH_PT,
    page_height_pt: float = A4_HEIGHT_PT,
    transform: DiagramTransform | None = None,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    y_shift_px: float = 0.0,
    include_grid: bool = False,
    grid_step_pt: float = 20.0,
    include_node_indices: bool = False,
    ghost_mode: bool = False,
    trace_opacity: float = 1.0,
    ghost_color: str = "#8FA8C8",
    directional_stroke: bool = False,
) -> tuple[Path, list[dict[str, Any]]]:
    """Export a reconstructed DiagramRegion as a standalone A4-aligned vector PDF."""
    out_path = Path(output_pdf).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    nodes = _extract_diagram_nodes_pt(
        diagram,
        transform=transform,
        scale_x=scale_x,
        scale_y=scale_y,
        y_shift_px=y_shift_px,
    )

    c = rl_canvas.Canvas(str(out_path), pagesize=(page_width_pt, page_height_pt))
    c.setTitle(f"Tulisin Diagram Page {page_number} #{diagram.diagram_id}")

    def _to_rl_y(y_pt: float) -> float:
        return page_height_pt - y_pt

    if include_grid and grid_step_pt >= 4.0:
        bx0, by0, bx1, by1 = diagram.bbox
        step = float(grid_step_pt)
        c.saveState()
        c.setStrokeColor(colors.HexColor("#D8E2EC"))
        c.setLineWidth(0.4)
        gx = math.floor(bx0 / step) * step
        while gx <= bx1:
            c.line(gx, _to_rl_y(by0), gx, _to_rl_y(by1))
            gx += step
        gy = math.floor(by0 / step) * step
        while gy <= by1:
            c.line(bx0, _to_rl_y(gy), bx1, _to_rl_y(gy))
            gy += step
        c.restoreState()

    op = max(0.05, min(1.0, float(trace_opacity)))
    base_col = colors.HexColor(ghost_color) if ghost_mode else colors.black
    # Blend toward white according to trace_opacity for universal PDF viewer compatibility
    eff_col = colors.Color(
        1.0 - (1.0 - base_col.red) * op,
        1.0 - (1.0 - base_col.green) * op,
        1.0 - (1.0 - base_col.blue) * op,
    )

    indexed = list(enumerate(diagram.primitives))
    layer1 = [
        (i, p) for i, p in indexed
        if p.kind in ("line", "polyline", "arrow", "polygon")
        or (p.kind == "rect" and not p.fill_white)
    ]
    layer2 = [
        (i, p) for i, p in indexed
        if p.kind == "circle" or (p.kind == "rect" and p.fill_white)
    ]
    layer3 = [(i, p) for i, p in indexed if p.kind == "text_label"]

    c.setStrokeColor(eff_col)
    c.setFillColor(eff_col)
    for idx, prim in layer1:
        sw = max(0.8, float(prim.stroke_width or 1.2))
        if prim.highlighted:
            sw = max(sw, 1.8)
        c.setLineWidth(sw)
        c.setDash([5, 3.5] if prim.dashed else [])
        if prim.kind == "line":
            pts = _prim_points_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
            if len(pts) >= 2:
                if directional_stroke:
                    c.setLineWidth(sw * directional_nib_factor(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]))
                c.line(pts[0][0], _to_rl_y(pts[0][1]), pts[-1][0], _to_rl_y(pts[-1][1]))
        elif prim.kind in ("polyline", "arrow"):
            pts = _prim_points_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
            if len(pts) >= 2:
                if directional_stroke:
                    c.setLineWidth(sw * directional_nib_factor(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]))
                p_obj = c.beginPath()
                p_obj.moveTo(pts[0][0], _to_rl_y(pts[0][1]))
                for px, py in pts[1:]:
                    p_obj.lineTo(px, _to_rl_y(py))
                c.drawPath(p_obj, stroke=1, fill=0)
        elif prim.kind == "polygon":
            pts = _prim_points_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
            if len(pts) >= 3:
                p_obj = c.beginPath()
                p_obj.moveTo(pts[0][0], _to_rl_y(pts[0][1]))
                for px, py in pts[1:]:
                    p_obj.lineTo(px, _to_rl_y(py))
                p_obj.close()
                c.drawPath(p_obj, stroke=0, fill=1)
        elif prim.kind == "rect":
            rb = _prim_bbox_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
            c.rect(rb[0], _to_rl_y(rb[3]), max(1.0, rb[2] - rb[0]), max(1.0, rb[3] - rb[1]), stroke=1, fill=0)

    c.setDash([])
    for idx, prim in layer2:
        if prim.kind == "circle":
            if transform is not None and idx in transform.prim_circles and scale_x > 0 and scale_y > 0:
                cx_px, cy_px, rx_px, ry_px = transform.prim_circles[idx]
                cx, cy, rx, ry = cx_px / scale_x, (cy_px - y_shift_px) / scale_y, rx_px / scale_x, ry_px / scale_y
            else:
                cx = (prim.bbox[0] + prim.bbox[2]) * 0.5
                cy = (prim.bbox[1] + prim.bbox[3]) * 0.5
                rx = (prim.bbox[2] - prim.bbox[0]) * 0.5
                ry = (prim.bbox[3] - prim.bbox[1]) * 0.5
            c.setFillColor(colors.white)
            c.setStrokeColor(eff_col)
            c.setLineWidth(1.4)
            c.ellipse(cx - rx, _to_rl_y(cy + ry), cx + rx, _to_rl_y(cy - ry), stroke=1, fill=(1 if prim.fill_white else 0))
            if prim.highlighted and rx > 5.0 and ry > 5.0:
                c.setLineWidth(0.9)
                irx, iry = max(2.0, rx - 2.6), max(2.0, ry - 2.6)
                c.ellipse(cx - irx, _to_rl_y(cy + iry), cx + irx, _to_rl_y(cy - iry), stroke=1, fill=0)
        elif prim.kind == "rect":
            rb = _prim_bbox_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
            c.setFillColor(colors.white)
            c.setStrokeColor(eff_col)
            c.setLineWidth(0.9)
            c.rect(rb[0], _to_rl_y(rb[3]), max(1.0, rb[2] - rb[0]), max(1.0, rb[3] - rb[1]), stroke=1, fill=1)

    for idx, prim in layer3:
        if not prim.label:
            continue
        rb = _prim_bbox_pt(idx, prim, transform, scale_x, scale_y, y_shift_px)
        cx = (rb[0] + rb[2]) * 0.5
        cy = (rb[1] + rb[3]) * 0.5
        fs = float(prim.font_size_pt) if prim.font_size_pt > 0 else 8.5
        if prim.fill_white:
            kw = max(rb[2] - rb[0], len(prim.label) * fs * 0.55) + 4.0
            kh = max(rb[3] - rb[1], fs * 1.1) + 2.0
            c.setFillColor(colors.white)
            c.rect(cx - kw * 0.5, _to_rl_y(cy + kh * 0.5), kw, kh, stroke=0, fill=1)
        c.setFillColor(eff_col)
        c.setFont("Helvetica-Bold" if prim.is_bold else "Helvetica", fs)
        c.drawCentredString(cx, _to_rl_y(cy + fs * 0.32), prim.label)

    if include_node_indices and nodes:
        c.setFillColor(colors.HexColor("#4A6B8A"))
        c.setFont("Courier", 6.5)
        for n in nodes:
            ix = n["cx_pt"] + n["rx_pt"] * 0.78
            iy = n["cy_pt"] - n["ry_pt"] * 0.78
            c.drawString(ix, _to_rl_y(iy), f"#{n['index']}")

    c.showPage()
    c.save()
    return out_path, nodes
