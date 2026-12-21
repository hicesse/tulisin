"""Isolated, deterministic Natural Diagram Mode rendering layer.

Renders reconstructed vector diagrams in pure #000000 ink on #FFFFFF background
with geometrically constrained node displacement, preserved exact edge/arrow
connectivity, organic variable-thickness pen-ink strokes, non-uniform dashes,
and subtle asymmetric arrowheads. Text labels stay upright and undistorted.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from PIL import ImageDraw

from tulisin.config import NaturalDiagramModeConfig
from tulisin.models import BBox, DiagramPrimitive, DiagramRegion

INK_BLACK = "#000000"
BG_WHITE = "#FFFFFF"


@dataclass
class _EdgeIncidence:
    prim_idx: int
    start_node: int | None
    end_node: int | None
    orig_pts: list[tuple[float, float]]
    orig_segments: list[tuple[tuple[float, float], tuple[float, float]]]


@dataclass
class ConcentricStrokeStats:
    """Telemetry describing one independently drawn double-ring concentric node."""

    outer_nominal_width_px: float
    inner_nominal_width_px: float
    outer_mean_width_px: float
    inner_mean_width_px: float
    outer_tilt_deg: float
    inner_tilt_deg: float
    tilt_separation_deg: float
    outer_closure_angle_deg: float
    inner_closure_angle_deg: float
    closure_separation_deg: float
    min_edge_gap_px: float
    max_edge_gap_px: float
    mean_edge_gap_px: float
    outer_center_offset_px: tuple[float, float]
    inner_center_offset_px: tuple[float, float]
    outer_irregularity_metric: float
    inner_irregularity_metric: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "outer_nominal_width_px": round(self.outer_nominal_width_px, 3),
            "inner_nominal_width_px": round(self.inner_nominal_width_px, 3),
            "outer_mean_width_px": round(self.outer_mean_width_px, 3),
            "inner_mean_width_px": round(self.inner_mean_width_px, 3),
            "outer_tilt_deg": round(self.outer_tilt_deg, 2),
            "inner_tilt_deg": round(self.inner_tilt_deg, 2),
            "tilt_separation_deg": round(self.tilt_separation_deg, 2),
            "outer_closure_angle_deg": round(self.outer_closure_angle_deg, 2),
            "inner_closure_angle_deg": round(self.inner_closure_angle_deg, 2),
            "closure_separation_deg": round(self.closure_separation_deg, 2),
            "min_edge_gap_px": round(self.min_edge_gap_px, 3),
            "max_edge_gap_px": round(self.max_edge_gap_px, 3),
            "mean_edge_gap_px": round(self.mean_edge_gap_px, 3),
            "outer_center_offset_px": [
                round(self.outer_center_offset_px[0], 3),
                round(self.outer_center_offset_px[1], 3),
            ],
            "inner_center_offset_px": [
                round(self.inner_center_offset_px[0], 3),
                round(self.inner_center_offset_px[1], 3),
            ],
            "outer_irregularity_metric": round(self.outer_irregularity_metric, 4),
            "inner_irregularity_metric": round(self.inner_irregularity_metric, 4),
        }


@dataclass
class DiagramTransform:
    """Computed geometrically valid transform & telemetry for one DiagramRegion."""

    node_deltas: dict[int, tuple[float, float]] = field(default_factory=dict)
    prim_circles: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)  # (cx, cy, rx, ry)
    prim_points: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    prim_bboxes: dict[int, BBox] = field(default_factory=dict)
    prim_tilts: dict[int, float] = field(default_factory=dict)  # subtle box tilt in degrees
    moved_nodes: int = 0
    total_movable_nodes: int = 0
    max_displacement_px: float = 0.0
    max_endpoint_error_px: float = 0.0
    new_intersections: int = 0
    new_label_collisions: int = 0
    shifted_badges: int = 0
    shifted_pills: int = 0
    jittered_boxes: int = 0
    dash_lengths: list[float] = field(default_factory=list)
    gap_lengths: list[float] = field(default_factory=list)
    card_frame_idx: int | None = None
    concentric_stats: list[ConcentricStrokeStats] = field(default_factory=list)

    def to_telemetry_dict(self) -> dict[str, Any]:
        def _stats(vals: list[float]) -> dict[str, float] | None:
            if not vals:
                return None
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            return {
                "count": len(vals),
                "min": round(min(vals), 3),
                "max": round(max(vals), 3),
                "mean": round(mean, 3),
                "std": round(math.sqrt(var), 3),
            }

        data: dict[str, Any] = {
            "moved_nodes": self.moved_nodes,
            "total_movable_nodes": self.total_movable_nodes,
            "max_displacement_px": round(self.max_displacement_px, 3),
            "max_endpoint_error_px": round(self.max_endpoint_error_px, 4),
            "new_intersections": self.new_intersections,
            "new_label_collisions": self.new_label_collisions,
            "shifted_badges": self.shifted_badges,
            "shifted_pills": self.shifted_pills,
            "jittered_boxes": self.jittered_boxes,
            "dash_stats": _stats(self.dash_lengths),
            "gap_stats": _stats(self.gap_lengths),
        }
        if self.concentric_stats:
            data["concentric_stats"] = [s.to_dict() for s in self.concentric_stats]
        return data


# ---------------------------------------------------------------------------
# 2D geometry helpers
# ---------------------------------------------------------------------------


def _bbox_center(bb: BBox) -> tuple[float, float]:
    return ((bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5)


def _bbox_shift(bb: BBox, dx: float, dy: float) -> BBox:
    return (bb[0] + dx, bb[1] + dy, bb[2] + dx, bb[3] + dy)


def _bboxes_overlap(a: BBox, b: BBox, pad: float = 0.0) -> bool:
    return (
        a[0] - pad < b[2]
        and a[2] + pad > b[0]
        and a[1] - pad < b[3]
        and a[3] + pad > b[1]
    )


def _point_to_segment_dist(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, float]:
    """Return (distance, projection_t in [0, 1])."""
    px, py = p
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    v2 = vx * vx + vy * vy
    if v2 < 1e-9:
        return math.hypot(px - ax, py - ay), 0.0
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / v2))
    qx, qy = ax + vx * t, ay + vy * t
    return math.hypot(px - qx, py - qy), t


def _bbox_to_segment_dist(
    bb: BBox,
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, tuple[float, float]]:
    """Return approximate (min distance from bbox to segment, closest point on segment)."""
    best_d = float("inf")
    best_q = a
    for i in range(13):
        t = i / 12.0
        px = a[0] + (b[0] - a[0]) * t
        py = a[1] + (b[1] - a[1]) * t
        dx = max(bb[0] - px, 0.0, px - bb[2])
        dy = max(bb[1] - py, 0.0, py - bb[3])
        d = math.hypot(dx, dy)
        if d < best_d:
            best_d = d
            best_q = (px, py)
    return best_d, best_q


def _rects_share_wall(a: BBox, b: BBox, tol: float = 3.5) -> bool:
    """Return True if two rects share a fused horizontal or vertical wall (e.g. array cells)."""
    ah = max(1.0, a[3] - a[1])
    bh = max(1.0, b[3] - b[1])
    aw = max(1.0, a[2] - a[0])
    bw = max(1.0, b[2] - b[0])
    ov_y = min(a[3], b[3]) - max(a[1], b[1])
    ov_x = min(a[2], b[2]) - max(a[0], b[0])
    if ov_y > 0.5 * min(ah, bh) and (abs(a[2] - b[0]) <= tol or abs(b[2] - a[0]) <= tol):
        return True
    if ov_x > 0.5 * min(aw, bw) and (abs(a[3] - b[1]) <= tol or abs(b[3] - a[1]) <= tol):
        return True
    return False


def _segments_properly_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
    eps: float = 1e-3,
) -> bool:
    """Return True iff closed segments (a1, a2) and (b1, b2) cross strictly inside."""
    # Ignore shared endpoints
    for p in (a1, a2):
        for q in (b1, b2):
            if math.hypot(p[0] - q[0], p[1] - q[1]) < 2.0:
                return False

    def cross(o: tuple[float, float], p: tuple[float, float], q: tuple[float, float]) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    # Quick bbox reject
    if (
        max(a1[0], a2[0]) < min(b1[0], b2[0]) - eps
        or max(b1[0], b2[0]) < min(a1[0], a2[0]) - eps
        or max(a1[1], a2[1]) < min(b1[1], b2[1]) - eps
        or max(b1[1], b2[1]) < min(a1[1], a2[1]) - eps
    ):
        return False

    d1 = cross(a1, a2, b1)
    d2 = cross(a1, a2, b2)
    d3 = cross(b1, b2, a1)
    d4 = cross(b1, b2, a2)
    return ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    )


def _polyline_segments(pts: list[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def _interpolate_polyline(
    pts: list[tuple[float, float]],
    d_start: tuple[float, float],
    d_end: tuple[float, float],
) -> list[tuple[float, float]]:
    if len(pts) < 2:
        return list(pts)
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = cum[-1]
    if total < 1e-6:
        return list(pts)
    out: list[tuple[float, float]] = []
    for i, (px, py) in enumerate(pts):
        t = cum[i] / total
        out.append((
            px + (1.0 - t) * d_start[0] + t * d_end[0],
            py + (1.0 - t) * d_start[1] + t * d_end[1],
        ))
    return out


# ---------------------------------------------------------------------------
# Transform computation & constraint validation
# ---------------------------------------------------------------------------


def compute_natural_diagram_transform(
    diagram: DiagramRegion,
    scale_x: float,
    scale_y: float,
    y_shift_px: float,
    cfg: NaturalDiagramModeConfig,
    rng: random.Random,
) -> DiagramTransform:
    """Compute a deterministic, collision-free, topology-preserving transform in canvas pixels."""
    tx = DiagramTransform()
    prims = diagram.primitives

    # 1. Convert all primitives to canvas pixel space
    card_area = -1.0
    for idx, p in enumerate(prims):
        if p.kind == "circle":
            cx = (p.bbox[0] + p.bbox[2]) * 0.5 * scale_x
            cy = (p.bbox[1] + p.bbox[3]) * 0.5 * scale_y + y_shift_px
            rx = (p.bbox[2] - p.bbox[0]) * 0.5 * scale_x
            ry = (p.bbox[3] - p.bbox[1]) * 0.5 * scale_y
            tx.prim_circles[idx] = (cx, cy, rx, ry)
            tx.prim_bboxes[idx] = (cx - rx, cy - ry, cx + rx, cy + ry)
        elif p.kind in ("line", "polyline", "arrow", "polygon"):
            pts = [(x * scale_x, y * scale_y + y_shift_px) for x, y in p.points]
            tx.prim_points[idx] = pts
            if pts:
                xs = [pt[0] for pt in pts]
                ys = [pt[1] for pt in pts]
                tx.prim_bboxes[idx] = (min(xs), min(ys), max(xs), max(ys))
        else:
            bb: BBox = (
                p.bbox[0] * scale_x,
                p.bbox[1] * scale_y + y_shift_px,
                p.bbox[2] * scale_x,
                p.bbox[3] * scale_y + y_shift_px,
            )
            tx.prim_bboxes[idx] = bb
            if p.kind == "rect" and not p.fill_white:
                area = max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1])
                if area > card_area:
                    card_area = area
                    tx.card_frame_idx = idx

    card_bbox = tx.prim_bboxes.get(tx.card_frame_idx) if tx.card_frame_idx is not None else None

    # 2. Identify movable graph/tree nodes (rx >= 28.0 px excludes tiny Linked List pointer dots)
    movable_nodes: list[int] = [
        idx for idx, (_, _, rx, _) in tx.prim_circles.items() if rx >= 28.0
    ]
    tx.total_movable_nodes = len(movable_nodes)

    # All filled rects excluding card frame (array boxes, merge-sort boxes, pills, badges)
    all_filled_rects: list[int] = [
        idx for idx, p in enumerate(prims)
        if p.kind == "rect" and p.fill_white and idx != tx.card_frame_idx
    ]
    all_rect_indices: list[int] = [
        idx for idx, p in enumerate(prims)
        if p.kind == "rect" and idx != tx.card_frame_idx
    ]
    # Identify rects that share a fused wall with another rect (e.g., array strip cells on P03/P04)
    merged_wall_rects: set[int] = set()
    for i in range(len(all_rect_indices)):
        ra = all_rect_indices[i]
        ba = tx.prim_bboxes[ra]
        for j in range(i + 1, len(all_rect_indices)):
            rb = all_rect_indices[j]
            if _rects_share_wall(ba, tx.prim_bboxes[rb]):
                merged_wall_rects.add(ra)
                merged_wall_rects.add(rb)

    def _rect_enclosed_labels(ridx: int) -> list[int]:
        rbb = tx.prim_bboxes[ridx]
        out: list[int] = []
        for lidx, lp in enumerate(prims):
            if lp.kind != "text_label" or not lp.label:
                continue
            lbb = tx.prim_bboxes[lidx]
            if lbb[2] - lbb[0] > 400.0:
                continue
            lc = _bbox_center(lbb)
            if rbb[0] - 3.0 <= lc[0] <= rbb[2] + 3.0 and rbb[1] - 3.0 <= lc[1] <= rbb[3] + 3.0:
                out.append(lidx)
        return out

    def _apply_rect_box_refinements(
        edge_idxs_for_check: list[int],
        pill_attached_set: set[int],
        label_idxs_all: list[int],
    ) -> None:
        # (A) Horizontal overlap clearance for smaller right-side badges (e.g. P21 Row 7 '6 cmps (Total = 16)')
        for i in range(len(all_filled_rects)):
            a = all_filled_rects[i]
            for j in range(i + 1, len(all_filled_rects)):
                b = all_filled_rects[j]
                ba = tx.prim_bboxes[a]
                bb = tx.prim_bboxes[b]
                ov_y = min(ba[3], bb[3]) - max(ba[1], bb[1])
                ov_x = min(ba[2], bb[2]) - max(ba[0], bb[0])
                if ov_y <= 0.0 or ov_x <= 0.0:
                    continue
                ha = ba[3] - ba[1]
                hb = bb[3] - bb[1]
                wa = ba[2] - ba[0]
                wb = bb[2] - bb[0]
                cxa = (ba[0] + ba[2]) * 0.5
                cxb = (bb[0] + bb[2]) * 0.5
                # Identify smaller right-side badge overlapping a wider left-side array box
                if cxb > cxa and (hb < ha - 4.0 or wb < wa * 0.85):
                    left_bb, right_idx, right_bb = ba, b, bb
                elif cxa > cxb and (ha < hb - 4.0 or wa < wb * 0.85):
                    left_bb, right_idx, right_bb = bb, a, ba
                else:
                    continue
                overlap_amt = left_bb[2] - right_bb[0]
                if overlap_amt <= 0.0:
                    continue
                # Ensure clean ~10-12 px ink-to-ink white gap (nominal +22 accounts for pad=3 + stroke on both boxes)
                desired_shift = overlap_amt + 22.0
                max_shift = desired_shift
                if card_bbox is not None:
                    max_shift = min(desired_shift, max(0.0, (card_bbox[2] - 8.0) - right_bb[2]))
                if max_shift > 0.5:
                    enc_labels = _rect_enclosed_labels(right_idx)
                    tx.prim_bboxes[right_idx] = _bbox_shift(right_bb, max_shift, 0.0)
                    for lidx in enc_labels:
                        tx.prim_bboxes[lidx] = _bbox_shift(tx.prim_bboxes[lidx], max_shift, 0.0)
                    tx.shifted_badges += 1

        # (B) Outward clearance for floating boxed weight pills near edges (P15 β=10, 16, 6, 11; P16 10)
        for pi in all_filled_rects:
            if pi in merged_wall_rects:
                continue
            pbb = tx.prim_bboxes[pi]
            bw = pbb[2] - pbb[0]
            bh = pbb[3] - pbb[1]
            if not (bw < 170.0 and bh < 70.0):
                continue
            pc = _bbox_center(pbb)
            # Find nearest edge segment across ALL line & polyline edges
            best_d = float("inf")
            best_cd = float("inf")
            best_q: tuple[float, float] = pc
            best_cd_q: tuple[float, float] = pc
            best_ei: int | None = None
            for ei in edge_idxs_for_check:
                pts = tx.prim_points.get(ei, [])
                for si in range(len(pts) - 1):
                    d, q = _bbox_to_segment_dist(pbb, pts[si], pts[si + 1])
                    cd, ct = _point_to_segment_dist(pc, pts[si], pts[si + 1])
                    if cd < best_cd:
                        best_cd = cd
                        ax, ay = pts[si]
                        bx, by = pts[si + 1]
                        best_cd_q = (ax + (bx - ax) * ct, ay + (by - ay) * ct)
                    if d < best_d:
                        best_d = d
                        best_q = q
                        best_ei = ei
            if best_ei is None:
                continue
            # Skip inline pills that intentionally sit centered right on the edge (e.g. P15 2, 12, 13, 17)
            if best_cd <= min(bw, bh) * 0.35:
                continue
            ep = prims[best_ei]
            half_edge = (5.6 if ep.highlighted else 3.4) * 0.5
            # Account for pill pad=3.0 + half border stroke ~1.1 + freehand polyline drift
            poly_margin = 3.2 if ep.kind == "polyline" else 1.2
            target_d = 7.5 + half_edge + 4.1 + poly_margin
            if best_d >= target_d:
                continue
            # Push perpendicular away from edge using center projection (avoids corner-skating when overlapping)
            anchor_q = best_cd_q if best_d < 4.0 else best_q
            vx = pc[0] - anchor_q[0]
            vy = pc[1] - anchor_q[1]
            vlen = math.hypot(vx, vy)
            if vlen < 1e-4:
                continue
            ux, uy = vx / vlen, vy / vlen
            enc_labels = _rect_enclosed_labels(pi)
            group_ids = {pi} | set(enc_labels)
            max_push = min(24.0, max(12.0, (target_d - best_d) + 3.0))
            step = 1.5
            best_shift: tuple[float, float] | None = None
            dist_try = step
            while dist_try <= max_push + 0.01:
                dx = ux * dist_try
                dy = uy * dist_try
                cand_bb = _bbox_shift(pbb, dx, dy)
                ok = True
                if card_bbox is not None and (
                    cand_bb[0] < card_bbox[0] + 6.0
                    or cand_bb[2] > card_bbox[2] - 6.0
                    or cand_bb[1] < card_bbox[1] + 6.0
                    or cand_bb[3] > card_bbox[3] - 6.0
                ):
                    ok = False
                if ok:
                    for other_r in all_filled_rects:
                        if other_r in group_ids:
                            continue
                        if _bboxes_overlap(cand_bb, tx.prim_bboxes[other_r], pad=2.0):
                            ok = False
                            break
                if ok:
                    for other_l in label_idxs_all:
                        if other_l in group_ids:
                            continue
                        lbb = tx.prim_bboxes[other_l]
                        if lbb[2] - lbb[0] > 400.0:
                            continue
                        if _bboxes_overlap(cand_bb, lbb, pad=2.0):
                            ok = False
                            break
                if ok:
                    for nidx, (ncx, ncy, nrx, nry) in tx.prim_circles.items():
                        if nrx < 28.0:
                            continue
                        nbb: BBox = (ncx - nrx, ncy - nry, ncx + nrx, ncy + nry)
                        if _bboxes_overlap(cand_bb, nbb, pad=2.0):
                            ok = False
                            break
                if ok:
                    best_shift = (dx, dy)
                    # Check clearance against ALL edges at candidate bbox
                    new_min_d = float("inf")
                    for ei in edge_idxs_for_check:
                        pts = tx.prim_points.get(ei, [])
                        for si in range(len(pts) - 1):
                            d2, _ = _bbox_to_segment_dist(cand_bb, pts[si], pts[si + 1])
                            if d2 < new_min_d:
                                new_min_d = d2
                    if new_min_d >= target_d:
                        break
                else:
                    break
                dist_try += step

            if best_shift is not None:
                tx.prim_bboxes[pi] = _bbox_shift(pbb, best_shift[0], best_shift[1])
                for lidx in enc_labels:
                    tx.prim_bboxes[lidx] = _bbox_shift(tx.prim_bboxes[lidx], best_shift[0], best_shift[1])
                tx.shifted_pills += 1

        # (C) Subtle micro-jitter (±1.8 px) & tiny micro-tilt (±0.45°) for standalone box-tree nodes/badges (e.g. P21)
        if not movable_nodes:
            # Map line endpoints attached to any box edge BEFORE jittering boxes
            box_endpoint_links: list[tuple[int, int, int]] = []  # (edge_idx, end_pos_0_or_m1, box_idx)
            for ei in edge_idxs_for_check:
                pts = tx.prim_points.get(ei, [])
                if len(pts) < 2:
                    continue
                for end_pos in (0, -1):
                    px, py = pts[end_pos]
                    best_b: int | None = None
                    best_bd = 6.0
                    for ridx in all_filled_rects:
                        if ridx in merged_wall_rects:
                            continue
                        bb = tx.prim_bboxes[ridx]
                        dx = max(bb[0] - px, 0.0, px - bb[2])
                        dy = max(bb[1] - py, 0.0, py - bb[3])
                        d = math.hypot(dx, dy)
                        if d <= best_bd:
                            best_bd = d
                            best_b = ridx
                    if best_b is not None:
                        box_endpoint_links.append((ei, end_pos, best_b))

            box_deltas: dict[int, tuple[float, float]] = {}
            for ridx in all_filled_rects:
                if ridx in merged_wall_rects or ridx in pill_attached_set:
                    continue
                rbb = tx.prim_bboxes[ridx]
                dx = rng.uniform(-1.8, 1.8)
                dy = rng.uniform(-1.8, 1.8)
                tilt = rng.uniform(-0.45, 0.45)
                cand_bb = _bbox_shift(rbb, dx, dy)
                ok = True
                if card_bbox is not None and (
                    cand_bb[0] < card_bbox[0] + 8.0
                    or cand_bb[2] > card_bbox[2] - 8.0
                    or cand_bb[1] < card_bbox[1] + 8.0
                    or cand_bb[3] > card_bbox[3] - 8.0
                ):
                    ok = False
                if ok:
                    for other_r in all_filled_rects:
                        if other_r == ridx:
                            continue
                        # Preserve clean gap >= 4 px (or >= 8 px if originally >= 8 px)
                        obb = tx.prim_bboxes[other_r]
                        if _bboxes_overlap(cand_bb, obb, pad=3.0):
                            if not _bboxes_overlap(rbb, obb, pad=3.0):
                                ok = False
                                break
                if ok:
                    enc_labels = _rect_enclosed_labels(ridx)
                    tx.prim_bboxes[ridx] = cand_bb
                    tx.prim_tilts[ridx] = tilt
                    box_deltas[ridx] = (dx, dy)
                    for lidx in enc_labels:
                        tx.prim_bboxes[lidx] = _bbox_shift(tx.prim_bboxes[lidx], dx, dy)
                    tx.jittered_boxes += 1
                else:
                    tx.prim_tilts[ridx] = rng.uniform(-0.35, 0.35)

            # Propagate attached tree-line endpoints to match exact moved box edges
            for ei, end_pos, bidx in box_endpoint_links:
                if bidx in box_deltas:
                    bdx, bdy = box_deltas[bidx]
                    pts = list(tx.prim_points[ei])
                    pt = pts[end_pos]
                    pts[end_pos] = (pt[0] + bdx, pt[1] + bdy)
                    tx.prim_points[ei] = pts

    all_edge_indices: list[int] = [
        idx for idx, p in enumerate(prims)
        if p.kind in ("line", "polyline") and len(tx.prim_points.get(idx, [])) >= 2
    ]
    all_label_indices: list[int] = [
        idx for idx, p in enumerate(prims) if p.kind == "text_label" and p.label
    ]

    if not movable_nodes or cfg.position_jitter <= 0.0:
        _apply_rect_box_refinements(all_edge_indices, set(), all_label_indices)
        return tx

    movable_set = set(movable_nodes)

    def nearest_movable_node(pt: tuple[float, float], extra_tol: float) -> int | None:
        best_idx: int | None = None
        best_dist = float("inf")
        for nidx in movable_nodes:
            cx, cy, rx, ry = tx.prim_circles[nidx]
            r = max(rx, ry)
            d = math.hypot(pt[0] - cx, pt[1] - cy)
            if d <= r + extra_tol and d < best_dist:
                best_dist = d
                best_idx = nidx
        return best_idx

    # 3. Build exact incidence map BEFORE moving any node
    edge_incidences: dict[int, _EdgeIncidence] = {}
    edge_indices: list[int] = []
    for idx, p in enumerate(prims):
        if p.kind in ("line", "polyline") and len(tx.prim_points.get(idx, [])) >= 2:
            pts = tx.prim_points[idx]
            s_node = nearest_movable_node(pts[0], 25.0)
            e_node = nearest_movable_node(pts[-1], 25.0)
            edge_incidences[idx] = _EdgeIncidence(
                prim_idx=idx,
                start_node=s_node,
                end_node=e_node,
                orig_pts=list(pts),
                orig_segments=_polyline_segments(pts),
            )
            edge_indices.append(idx)

    # Pill rects (weight/badge rects)
    pill_rects: list[int] = []
    non_pill_rects: list[int] = []
    for idx, p in enumerate(prims):
        if p.kind == "rect" and idx != tx.card_frame_idx:
            bb = tx.prim_bboxes[idx]
            bw = bb[2] - bb[0]
            bh = bb[3] - bb[1]
            if p.fill_white and bw < 160.0 and bh < 70.0:
                pill_rects.append(idx)
            else:
                non_pill_rects.append(idx)

    def _inside_any_box(pt: tuple[float, float], boxes: list[int]) -> bool:
        for bidx in boxes:
            bb = tx.prim_bboxes[bidx]
            if bb[0] - 2.0 <= pt[0] <= bb[2] + 2.0 and bb[1] - 2.0 <= pt[1] <= bb[3] + 2.0:
                return True
        return False

    # Map edge-attached pills & enclosed text labels
    pill_edge_map: dict[int, tuple[int, float]] = {}  # pill_idx -> (edge_idx, proj_t)
    pill_labels: dict[int, list[int]] = {pi: [] for pi in pill_rects}

    for pi in pill_rects:
        pc = _bbox_center(tx.prim_bboxes[pi])
        best_e: int | None = None
        best_d = 45.0
        best_t = 0.5
        for eidx in edge_indices:
            inc = edge_incidences[eidx]
            # Compute min dist to edge segments and approximate normalized t
            n_seg = len(inc.orig_segments)
            for si, (a, b) in enumerate(inc.orig_segments):
                d, st = _point_to_segment_dist(pc, a, b)
                if d < best_d:
                    best_d = d
                    best_e = eidx
                    best_t = (si + st) / max(1, n_seg)
        if best_e is not None:
            pill_edge_map[pi] = (best_e, best_t)

    # Interior & satellite text labels (+ unboxed edge-weight labels)
    interior_label_node: dict[int, int] = {}
    satellite_label_node: dict[int, int] = {}
    edge_unboxed_label: dict[int, tuple[int, float]] = {}
    label_indices: list[int] = []

    for idx, p in enumerate(prims):
        if p.kind != "text_label" or not p.label:
            continue
        label_indices.append(idx)
        bb = tx.prim_bboxes[idx]
        bw = bb[2] - bb[0]
        if bw > 400.0:
            # Wide card title / figure caption — never moves
            continue
        lc = _bbox_center(bb)

        # Check enclosed in a pill rect first
        enclosed_pill: int | None = None
        for pi in pill_rects:
            pbb = tx.prim_bboxes[pi]
            if pbb[0] - 3.0 <= lc[0] <= pbb[2] + 3.0 and pbb[1] - 3.0 <= lc[1] <= pbb[3] + 3.0:
                enclosed_pill = pi
                break
        if enclosed_pill is not None:
            pill_labels[enclosed_pill].append(idx)
            continue

        # Check interior label inside a movable circle
        n_in = nearest_movable_node(lc, 8.0)
        if n_in is not None:
            interior_label_node[idx] = n_in
            continue

        # Ignore labels inside non-pill boxes (e.g., array cells)
        if _inside_any_box(lc, non_pill_rects):
            continue

        # Check if closer to a movable node as a satellite label vs unboxed edge weight
        n_sat = nearest_movable_node(lc, 85.0)
        node_gap = float("inf")
        if n_sat is not None:
            cx, cy, rx, ry = tx.prim_circles[n_sat]
            node_gap = math.hypot(lc[0] - cx, lc[1] - cy) - max(rx, ry)

        edge_match: tuple[int, float] | None = None
        best_ed = 45.0
        for eidx in edge_indices:
            inc = edge_incidences[eidx]
            n_seg = len(inc.orig_segments)
            for si, (a, b) in enumerate(inc.orig_segments):
                d, st = _point_to_segment_dist(lc, a, b)
                if d < best_ed:
                    best_ed = d
                    edge_match = (eidx, (si + st) / max(1, n_seg))

        if p.fill_white and edge_match is not None and (best_ed < 18.0 or n_sat is None):
            edge_unboxed_label[idx] = edge_match
        elif n_sat is not None and node_gap <= 85.0:
            satellite_label_node[idx] = n_sat

    # Arrowhead polygons touching an attached edge endpoint
    arrow_poly_node: dict[int, int] = {}
    for idx, p in enumerate(prims):
        if p.kind != "polygon" or idx not in tx.prim_points:
            continue
        pts = tx.prim_points[idx]
        if not pts:
            continue
        cent = (sum(pt[0] for pt in pts) / len(pts), sum(pt[1] for pt in pts) / len(pts))
        best_n: int | None = None
        best_d = 28.0
        for eidx in edge_indices:
            inc = edge_incidences[eidx]
            for end_pt, nidx in ((inc.orig_pts[0], inc.start_node), (inc.orig_pts[-1], inc.end_node)):
                if nidx is None:
                    continue
                d_cent = math.hypot(cent[0] - end_pt[0], cent[1] - end_pt[1])
                d_min = min(math.hypot(pt[0] - end_pt[0], pt[1] - end_pt[1]) for pt in pts)
                d = min(d_cent, d_min)
                if d <= best_d:
                    best_d = d
                    best_n = nidx
        if best_n is not None:
            arrow_poly_node[idx] = best_n

    # 4. Record original topology baselines
    def _edge_pairs_intersecting(
        edge_pts_map: dict[int, list[tuple[float, float]]],
    ) -> set[tuple[int, int]]:
        crossings: set[tuple[int, int]] = set()
        for i in range(len(edge_indices)):
            ei = edge_indices[i]
            ii = edge_incidences[ei]
            segs_i = _polyline_segments(edge_pts_map[ei])
            for j in range(i + 1, len(edge_indices)):
                ej = edge_indices[j]
                ij = edge_incidences[ej]
                # Skip edges sharing a node endpoint
                if (
                    (ii.start_node is not None and ii.start_node in (ij.start_node, ij.end_node))
                    or (ii.end_node is not None and ii.end_node in (ij.start_node, ij.end_node))
                ):
                    continue
                found = False
                for sa1, sa2 in segs_i:
                    for sb1, sb2 in _polyline_segments(edge_pts_map[ej]):
                        if _segments_properly_intersect(sa1, sa2, sb1, sb2):
                            found = True
                            break
                    if found:
                        break
                if found:
                    crossings.add((ei, ej))
        return crossings

    orig_edge_pts = {ei: edge_incidences[ei].orig_pts for ei in edge_indices}
    orig_crossings = _edge_pairs_intersecting(orig_edge_pts)

    # Original pairwise node gaps
    orig_node_gaps: dict[tuple[int, int], float] = {}
    for i in range(len(movable_nodes)):
        ni = movable_nodes[i]
        ci_x, ci_y, ri_x, ri_y = tx.prim_circles[ni]
        ri = max(ri_x, ri_y)
        for j in range(i + 1, len(movable_nodes)):
            nj = movable_nodes[j]
            cj_x, cj_y, rj_x, rj_y = tx.prim_circles[nj]
            rj = max(rj_x, rj_y)
            orig_node_gaps[(ni, nj)] = math.hypot(ci_x - cj_x, ci_y - cj_y) - (ri + rj)

    # Helper: compute bounding boxes of all collidable items (nodes, labels, pills, non-pill rects)
    # Excluding pairs that already legitimately belong together (interior label <-> its node, pill <-> its enclosed label)
    paired_ok: set[tuple[int, int]] = set()
    for lidx, nidx in interior_label_node.items():
        paired_ok.add((min(lidx, nidx), max(lidx, nidx)))
    for pidx, llist in pill_labels.items():
        for lidx in llist:
            paired_ok.add((min(pidx, lidx), max(pidx, lidx)))

    # Exclude wide caption labels from pairwise collision matrix (they are positioned in header/footer strip)
    collidable_items: list[int] = list(movable_nodes) + pill_rects + non_pill_rects
    for lidx in label_indices:
        bb = tx.prim_bboxes[lidx]
        if bb[2] - bb[0] <= 400.0:
            collidable_items.append(lidx)

    def _orig_overlapping_pairs() -> set[tuple[int, int]]:
        ov: set[tuple[int, int]] = set()
        for i in range(len(collidable_items)):
            a = collidable_items[i]
            ba = tx.prim_bboxes[a]
            for j in range(i + 1, len(collidable_items)):
                b = collidable_items[j]
                key = (min(a, b), max(a, b))
                if key in paired_ok:
                    continue
                if _bboxes_overlap(ba, tx.prim_bboxes[b], pad=1.0):
                    ov.add(key)
        return ov

    orig_overlaps = _orig_overlapping_pairs()

    # Track current accepted deltas
    deltas: dict[int, tuple[float, float]] = {ni: (0.0, 0.0) for ni in movable_nodes}

    def _current_state(
        cand_deltas: dict[int, tuple[float, float]],
        *,
        include_satellites: bool = False,
        include_pills: bool = False,
    ) -> tuple[dict[int, tuple[float, float, float, float]], dict[int, list[tuple[float, float]]], dict[int, BBox]]:
        circles: dict[int, tuple[float, float, float, float]] = {}
        bboxes: dict[int, BBox] = dict(tx.prim_bboxes)
        for ni in movable_nodes:
            cx, cy, rx, ry = tx.prim_circles[ni]
            dx, dy = cand_deltas[ni]
            circles[ni] = (cx + dx, cy + dy, rx, ry)
            bboxes[ni] = (cx + dx - rx, cy + dy - ry, cx + dx + rx, cy + dy + ry)
        for lidx, nidx in interior_label_node.items():
            dx, dy = cand_deltas[nidx]
            bboxes[lidx] = _bbox_shift(tx.prim_bboxes[lidx], dx, dy)
        edges: dict[int, list[tuple[float, float]]] = {}
        for ei in edge_indices:
            inc = edge_incidences[ei]
            ds = cand_deltas[inc.start_node] if inc.start_node in movable_set else (0.0, 0.0)
            de = cand_deltas[inc.end_node] if inc.end_node in movable_set else (0.0, 0.0)
            if prims[ei].kind == "polyline":
                edges[ei] = _interpolate_polyline(inc.orig_pts, ds, de)
            else:
                edges[ei] = [
                    (inc.orig_pts[0][0] + ds[0], inc.orig_pts[0][1] + ds[1]),
                    (inc.orig_pts[-1][0] + de[0], inc.orig_pts[-1][1] + de[1]),
                ]
        if include_satellites:
            for lidx, nidx in satellite_label_node.items():
                dx, dy = cand_deltas[nidx]
                bboxes[lidx] = _bbox_shift(tx.prim_bboxes[lidx], dx, dy)
        if include_pills:
            for pi, (ei, t) in pill_edge_map.items():
                inc = edge_incidences[ei]
                ds = cand_deltas[inc.start_node] if inc.start_node in movable_set else (0.0, 0.0)
                de = cand_deltas[inc.end_node] if inc.end_node in movable_set else (0.0, 0.0)
                dx = (1.0 - t) * ds[0] + t * de[0]
                dy = (1.0 - t) * ds[1] + t * de[1]
                bboxes[pi] = _bbox_shift(tx.prim_bboxes[pi], dx, dy)
                for lidx in pill_labels.get(pi, []):
                    bboxes[lidx] = _bbox_shift(tx.prim_bboxes[lidx], dx, dy)
        return circles, edges, bboxes

    def _is_valid_move(cand_deltas: dict[int, tuple[float, float]]) -> bool:
        circles, edges, bboxes = _current_state(cand_deltas)

        # Card frame clearance >= 14 px
        if card_bbox is not None:
            for ni in movable_nodes:
                cx, cy, rx, ry = circles[ni]
                if (
                    cx - rx < card_bbox[0] + 14.0
                    or cx + rx > card_bbox[2] - 14.0
                    or cy - ry < card_bbox[1] + 14.0
                    or cy + ry > card_bbox[3] - 14.0
                ):
                    return False

        # Pairwise node clearance >= max(12.0, orig_gap * 0.85)
        for (ni, nj), orig_gap in orig_node_gaps.items():
            cix, ciy, rix, riy = circles[ni]
            cjx, cjy, rjx, rjy = circles[nj]
            gap = math.hypot(cix - cjx, ciy - cjy) - (max(rix, riy) + max(rjx, rjy))
            min_allowed = max(12.0, orig_gap * 0.85) if orig_gap >= 12.0 else orig_gap * 0.95
            if gap < min_allowed:
                return False

        # Zero new edge-edge intersections
        crossings = _edge_pairs_intersecting(edges)
        if not crossings.issubset(orig_crossings):
            return False

        # Non-incident edge must not pass within r + 5 px of another circle center
        for ei in edge_indices:
            inc = edge_incidences[ei]
            segs = _polyline_segments(edges[ei])
            for ni in movable_nodes:
                if ni in (inc.start_node, inc.end_node):
                    continue
                cx, cy, rx, ry = circles[ni]
                r_lim = max(rx, ry) + 5.0
                for a, b in segs:
                    # Also skip if originally already closer than r_lim
                    d_new, _ = _point_to_segment_dist((cx, cy), a, b)
                    if d_new < r_lim:
                        ocx, ocy, _, _ = tx.prim_circles[ni]
                        d_orig = min(_point_to_segment_dist((ocx, ocy), oa, ob)[0] for oa, ob in inc.orig_segments)
                        if d_new < min(r_lim, d_orig - 0.5):
                            return False

        # Zero new label/pill/node bbox overlaps (for core moved nodes & interior labels)
        for i in range(len(collidable_items)):
            a = collidable_items[i]
            ba = bboxes[a]
            for j in range(i + 1, len(collidable_items)):
                b = collidable_items[j]
                key = (min(a, b), max(a, b))
                if key in paired_ok or key in orig_overlaps:
                    continue
                if _bboxes_overlap(ba, bboxes[b], pad=1.0):
                    return False

        return True

    # 5. Deterministically sample candidate (dx, dy) per movable node with damped retries
    for ni in movable_nodes:
        # Compute min neighbor gap for this node
        neighbor_gaps = [
            gap for (a, b), gap in orig_node_gaps.items() if a == ni or b == ni
        ]
        if neighbor_gaps:
            min_gap = max(0.0, min(neighbor_gaps))
            max_r = min(cfg.position_jitter, 0.14 * min_gap)
        else:
            max_r = cfg.position_jitter
        if max_r < 0.25:
            continue

        ang = rng.uniform(0.0, math.tau)
        # Bias toward visible-yet-subtle displacement inside [0.45 * max_r, max_r]
        rad = rng.uniform(0.45, 1.0) * max_r
        base_dx = math.cos(ang) * rad
        base_dy = math.sin(ang) * rad

        for damp in (1.0, 0.65, 0.35, 0.0):
            if damp == 0.0:
                deltas[ni] = (0.0, 0.0)
                break
            cand = dict(deltas)
            cand[ni] = (base_dx * damp, base_dy * damp)
            if _is_valid_move(cand):
                deltas[ni] = cand[ni]
                break

    # 6. Propagate accepted node deltas cleanly
    tx.node_deltas = deltas
    moved_count = 0
    max_disp = 0.0
    for ni in movable_nodes:
        dx, dy = deltas[ni]
        disp = math.hypot(dx, dy)
        if disp > 0.01:
            moved_count += 1
        max_disp = max(max_disp, disp)
        cx, cy, rx, ry = tx.prim_circles[ni]
        tx.prim_circles[ni] = (cx + dx, cy + dy, rx, ry)
        tx.prim_bboxes[ni] = (cx + dx - rx, cy + dy - ry, cx + dx + rx, cy + dy + ry)

    tx.moved_nodes = moved_count
    tx.max_displacement_px = max_disp

    # Propagate edges & measure exact endpoint error
    max_ep_err = 0.0
    for ei in edge_indices:
        inc = edge_incidences[ei]
        ds = deltas[inc.start_node] if inc.start_node in movable_set else (0.0, 0.0)
        de = deltas[inc.end_node] if inc.end_node in movable_set else (0.0, 0.0)
        if prims[ei].kind == "polyline":
            new_pts = _interpolate_polyline(inc.orig_pts, ds, de)
        else:
            new_pts = [
                (inc.orig_pts[0][0] + ds[0], inc.orig_pts[0][1] + ds[1]),
                (inc.orig_pts[-1][0] + de[0], inc.orig_pts[-1][1] + de[1]),
            ]
        tx.prim_points[ei] = new_pts
        xs = [pt[0] for pt in new_pts]
        ys = [pt[1] for pt in new_pts]
        tx.prim_bboxes[ei] = (min(xs), min(ys), max(xs), max(ys))

        # Check exact attachment preservation relative to attached node's shift
        if inc.start_node in movable_set:
            nd = deltas[inc.start_node]
            exp = (inc.orig_pts[0][0] + nd[0], inc.orig_pts[0][1] + nd[1])
            max_ep_err = max(max_ep_err, math.hypot(new_pts[0][0] - exp[0], new_pts[0][1] - exp[1]))
        if inc.end_node in movable_set:
            nd = deltas[inc.end_node]
            exp = (inc.orig_pts[-1][0] + nd[0], inc.orig_pts[-1][1] + nd[1])
            max_ep_err = max(max_ep_err, math.hypot(new_pts[-1][0] - exp[0], new_pts[-1][1] - exp[1]))
    tx.max_endpoint_error_px = max_ep_err

    # Propagate interior labels (always shift with their circle)
    for lidx, nidx in interior_label_node.items():
        dx, dy = deltas[nidx]
        tx.prim_bboxes[lidx] = _bbox_shift(tx.prim_bboxes[lidx], dx, dy)

    # Propagate arrowhead polygons touching an attached edge endpoint
    for pidx, nidx in arrow_poly_node.items():
        dx, dy = deltas[nidx]
        pts = [(pt[0] + dx, pt[1] + dy) for pt in tx.prim_points[pidx]]
        tx.prim_points[pidx] = pts
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        tx.prim_bboxes[pidx] = (min(xs), min(ys), max(xs), max(ys))

    # Helper to verify a shifted item bbox has zero new collisions against everything else
    def _can_shift_bboxes(shifts: dict[int, tuple[float, float]]) -> bool:
        proposed = dict(tx.prim_bboxes)
        for k, (dx, dy) in shifts.items():
            proposed[k] = _bbox_shift(tx.prim_bboxes[k], dx, dy)
        if card_bbox is not None:
            for k in shifts:
                bb = proposed[k]
                if (
                    bb[0] < card_bbox[0] + 4.0
                    or bb[2] > card_bbox[2] - 4.0
                    or bb[1] < card_bbox[1] + 4.0
                    or bb[3] > card_bbox[3] - 4.0
                ):
                    return False
        for k in shifts:
            bk = proposed[k]
            for other in collidable_items:
                if other in shifts:
                    continue
                key = (min(k, other), max(k, other))
                if key in paired_ok or key in orig_overlaps:
                    continue
                if _bboxes_overlap(bk, proposed[other], pad=1.0):
                    return False
        return True

    # Propagate satellite labels ONLY if collision-free
    for lidx, nidx in satellite_label_node.items():
        dx, dy = deltas[nidx]
        if abs(dx) + abs(dy) < 0.01:
            continue
        if _can_shift_bboxes({lidx: (dx, dy)}):
            tx.prim_bboxes[lidx] = _bbox_shift(tx.prim_bboxes[lidx], dx, dy)

    # Propagate edge weight pills (+ enclosed label) ONLY if collision-free
    for pi, (ei, t) in pill_edge_map.items():
        inc = edge_incidences[ei]
        ds = deltas[inc.start_node] if inc.start_node in movable_set else (0.0, 0.0)
        de = deltas[inc.end_node] if inc.end_node in movable_set else (0.0, 0.0)
        dx = (1.0 - t) * ds[0] + t * de[0]
        dy = (1.0 - t) * ds[1] + t * de[1]
        if abs(dx) + abs(dy) < 0.01:
            continue
        group_shifts = {pi: (dx, dy)}
        for lidx in pill_labels.get(pi, []):
            group_shifts[lidx] = (dx, dy)
        if _can_shift_bboxes(group_shifts):
            for k, (sx, sy) in group_shifts.items():
                tx.prim_bboxes[k] = _bbox_shift(tx.prim_bboxes[k], sx, sy)

    # Propagate unboxed edge weight labels ONLY if collision-free
    for lidx, (ei, t) in edge_unboxed_label.items():
        inc = edge_incidences[ei]
        ds = deltas[inc.start_node] if inc.start_node in movable_set else (0.0, 0.0)
        de = deltas[inc.end_node] if inc.end_node in movable_set else (0.0, 0.0)
        dx = (1.0 - t) * ds[0] + t * de[0]
        dy = (1.0 - t) * ds[1] + t * de[1]
        if abs(dx) + abs(dy) < 0.01:
            continue
        if _can_shift_bboxes({lidx: (dx, dy)}):
            tx.prim_bboxes[lidx] = _bbox_shift(tx.prim_bboxes[lidx], dx, dy)

    # 6b. Apply post-node-jitter badge overlap & floating pill outward clearance refinements
    _apply_rect_box_refinements(edge_indices, set(pill_edge_map.keys()), label_indices)

    # 7. Honest final telemetry audit
    final_edge_pts = {ei: tx.prim_points[ei] for ei in edge_indices}
    final_crossings = _edge_pairs_intersecting(final_edge_pts)
    tx.new_intersections = len(final_crossings - orig_crossings)

    new_cols = 0
    for i in range(len(collidable_items)):
        a = collidable_items[i]
        ba = tx.prim_bboxes[a]
        for j in range(i + 1, len(collidable_items)):
            b = collidable_items[j]
            key = (min(a, b), max(a, b))
            if key in paired_ok or key in orig_overlaps:
                continue
            if _bboxes_overlap(ba, tx.prim_bboxes[b], pad=1.0):
                new_cols += 1
    tx.new_label_collisions = new_cols

    return tx


# ---------------------------------------------------------------------------
# Variable-thickness organic pen-ink primitives (#000000 on #FFFFFF)
# ---------------------------------------------------------------------------


def directional_nib_factor(
    dx: float,
    dy: float,
    *,
    nib_angle_deg: float = 35.0,
    strength: float = 0.14,
) -> float:
    """Return bounded directional pen-nib thickness multiplier in [0.90, 1.15] for stroke vector (dx, dy).

    Shared by both raster (`natural_diagram.py`) and vector (`vector_exporter.py`) renderers so
    A4 PNG and standalone SVG/PDF stroke weights stay visually synchronized.
    """
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 1.0
    theta = math.atan2(dy, dx)
    nib_rad = math.radians(nib_angle_deg)
    perp = abs(math.sin(theta - nib_rad))
    factor = 1.0 + strength * (perp * 1.65 - 0.65)
    return max(0.88, min(1.16, factor))


def _apply_directional_ribbon_modulation(
    pts: list[tuple[float, float]],
    half_widths: list[float],
    *,
    junction_boost: bool = True,
) -> list[float]:
    """Modulate ribbon half-widths by local stroke direction, polyline bend angle, and junction landing."""
    n = len(pts)
    if n < 2 or len(half_widths) != n:
        return half_widths
    out: list[float] = []
    for i in range(n):
        if i == 0:
            tx, ty = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
            turn_boost = 1.0
        elif i == n - 1:
            tx, ty = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
            turn_boost = 1.0
        else:
            v1x, v1y = pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]
            v2x, v2y = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
            tx, ty = v1x + v2x, v1y + v2y
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 > 1e-5 and l2 > 1e-5:
                cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                turn_rad = math.acos(cos_a)
                turn_boost = 1.0 + 0.10 * min(1.0, turn_rad / 1.1)
            else:
                turn_boost = 1.0
        dir_mult = directional_nib_factor(tx, ty)
        t = i / max(1, n - 1)
        end_dist = min(t, 1.0 - t)
        junc_mult = (1.0 + 0.06 * math.exp(-((end_dist / 0.09) ** 2))) if junction_boost else 1.0
        out.append(max(0.50, half_widths[i] * min(1.22, dir_mult * turn_boost * junc_mult)))
    return out


def _draw_variable_ribbon(
    draw: ImageDraw.ImageDraw,
    center_pts: list[tuple[float, float]],
    half_widths: list[float],
    ink: str = INK_BLACK,
) -> None:
    """Draw a smooth closed variable-width ink ribbon polygon with rounded endpoint discs."""
    n = len(center_pts)
    if n < 2 or len(half_widths) != n:
        return

    left_rail: list[tuple[float, float]] = []
    right_rail: list[tuple[float, float]] = []
    last_nx, last_ny = 0.0, 1.0
    for i in range(n):
        px, py = center_pts[i]
        if i == 0:
            tx, ty = center_pts[1][0] - px, center_pts[1][1] - py
        elif i == n - 1:
            tx, ty = px - center_pts[i - 1][0], py - center_pts[i - 1][1]
        else:
            tx, ty = center_pts[i + 1][0] - center_pts[i - 1][0], center_pts[i + 1][1] - center_pts[i - 1][1]
        tlen = math.hypot(tx, ty)
        if tlen < 1e-6:
            lnx, lny = last_nx, last_ny
        else:
            lnx, lny = -ty / tlen, tx / tlen
            last_nx, last_ny = lnx, lny
        hw = max(0.45, half_widths[i])
        left_rail.append((px + lnx * hw, py + lny * hw))
        right_rail.append((px - lnx * hw, py - lny * hw))

    draw.polygon(left_rail + list(reversed(right_rail)), fill=ink)
    # Rounded endpoint caps so joints and pen lifts look natural
    for end_pt, r in ((center_pts[0], half_widths[0]), (center_pts[-1], half_widths[-1])):
        rr = max(0.45, r)
        draw.ellipse((end_pt[0] - rr, end_pt[1] - rr, end_pt[0] + rr, end_pt[1] + rr), fill=ink)


def compute_double_ring_contours(
    center: tuple[float, float],
    rx: float,
    ry: float,
    rng: random.Random,
    cfg: NaturalDiagramModeConfig,
    width: float = 4.0,
    steps: int = 64,
) -> tuple[
    list[tuple[float, float]],
    list[tuple[float, float]],
    list[tuple[float, float]],
    float,
    float,
]:
    """Compute coupled outer & inner organic contours with guaranteed radial clearance.

    Returns (outer_closed, outer_stroke, inner_stroke, min_center_gap_px, min_edge_gap_px).
    """
    cx, cy = center
    irr = cfg.node_irregularity
    outer_w = width
    inner_w = max(2.0, width * 0.72)
    # Guarantee edge-to-edge white gap >= 4.5 px even with mild pressure swell
    min_cl_gap = max(8.5, outer_w * 0.5 + inner_w * 0.5 + 4.5)
    # Add small buffer for variable pressure ribbon peaks (~1.0 px total)
    clamped_cl_gap = max(min_cl_gap, outer_w * 0.5 * 1.12 + inner_w * 0.5 * 1.12 + 4.5)

    tilt = rng.uniform(0.0, math.tau)
    asym_a = rng.uniform(-0.55 * irr, 0.55 * irr)
    asym_b = rng.uniform(-0.55 * irr, 0.55 * irr)
    c2 = rng.uniform(-0.50 * irr, 0.50 * irr)
    c3 = rng.uniform(-0.42 * irr, 0.42 * irr)
    c4 = rng.uniform(-0.24 * irr, 0.24 * irr)
    p2 = rng.uniform(0.0, math.tau)
    p3 = rng.uniform(0.0, math.tau)
    p4 = rng.uniform(0.0, math.tau)
    start_theta = rng.uniform(0.0, math.tau)
    cos_t = math.cos(tilt)
    sin_t = math.sin(tilt)

    def _outer_pt(theta: float) -> tuple[float, float]:
        mod = (
            1.0
            + c2 * math.sin(2.0 * theta + p2)
            + c3 * math.sin(3.0 * theta + p3)
            + c4 * math.sin(4.0 * theta + p4)
        )
        lx = math.cos(theta) * rx * (1.0 + asym_a) * mod
        ly = math.sin(theta) * ry * (1.0 + asym_b) * mod
        gx = lx * cos_t - ly * sin_t
        gy = lx * sin_t + ly * cos_t
        return (cx + gx, cy + gy)

    closed_pts = [_outer_pt(start_theta + (i / steps) * math.tau) for i in range(steps)]
    overlap_rad = rng.uniform(0.06, 0.13)
    total_ang = math.tau + overlap_rad
    stroke_steps = steps + max(2, int(round(overlap_rad / math.tau * steps)))
    drift_r = rng.uniform(-0.9, 0.9)
    drift_ang = start_theta + math.pi * 0.5
    outer_stroke: list[tuple[float, float]] = []
    for i in range(stroke_steps + 1):
        frac = i / stroke_steps
        ang = start_theta + frac * total_ang
        px, py = _outer_pt(ang)
        if ang > start_theta + math.tau * 0.85:
            ov_t = (ang - (start_theta + math.tau * 0.85)) / max(1e-4, total_ang - math.tau * 0.85)
            px += math.cos(drift_ang) * drift_r * ov_t
            py += math.sin(drift_ang) * drift_r * ov_t
        outer_stroke.append((px, py))

    # Inner contour coupled to outer harmonics (~75% amplitude + small bounded residual <= 0.012)
    in_c2 = c2 * 0.75 + rng.uniform(-0.010, 0.010)
    in_c3 = c3 * 0.75 + rng.uniform(-0.010, 0.010)
    in_c4 = c4 * 0.75 + rng.uniform(-0.010, 0.010)
    in_p2 = p2 + rng.uniform(-0.16, 0.16)
    in_p3 = p3 + rng.uniform(-0.16, 0.16)
    in_p4 = p4 + rng.uniform(-0.16, 0.16)
    in_asym_a = asym_a * 0.75 + rng.uniform(-0.012, 0.012)
    in_asym_b = asym_b * 0.75 + rng.uniform(-0.012, 0.012)
    in_tilt = tilt + rng.uniform(-0.03, 0.03)
    in_cos = math.cos(in_tilt)
    in_sin = math.sin(in_tilt)
    in_start_theta = rng.uniform(0.0, math.tau)
    in_overlap_rad = rng.uniform(0.05, 0.11)
    in_total_ang = math.tau + in_overlap_rad
    in_stroke_steps = steps + max(2, int(round(in_overlap_rad / math.tau * steps)))
    in_drift_r = rng.uniform(-0.45, 0.45)
    in_drift_ang = in_start_theta + math.pi * 0.5

    base_r_in_x = max(3.5, rx - clamped_cl_gap)
    base_r_in_y = max(3.5, ry - clamped_cl_gap)

    inner_stroke: list[tuple[float, float]] = []
    min_center_gap = float("inf")
    for i in range(in_stroke_steps + 1):
        frac = i / in_stroke_steps
        ang = in_start_theta + frac * in_total_ang
        # Evaluate outer radius at the exact same local angle
        ox, oy = _outer_pt(ang)
        odx, ody = ox - cx, oy - cy
        r_out = math.hypot(odx, ody)

        mod_in = (
            1.0
            + in_c2 * math.sin(2.0 * ang + in_p2)
            + in_c3 * math.sin(3.0 * ang + in_p3)
            + in_c4 * math.sin(4.0 * ang + in_p4)
        )
        lx = math.cos(ang) * base_r_in_x * (1.0 + in_asym_a) * mod_in
        ly = math.sin(ang) * base_r_in_y * (1.0 + in_asym_b) * mod_in
        igx = lx * in_cos - ly * in_sin
        igy = lx * in_sin + ly * in_cos
        if ang > in_start_theta + math.tau * 0.86:
            ov_t = (ang - (in_start_theta + math.tau * 0.86)) / max(1e-4, in_total_ang - math.tau * 0.86)
            igx += math.cos(in_drift_ang) * in_drift_r * ov_t
            igy += math.sin(in_drift_ang) * in_drift_r * ov_t

        # Explicitly clamp inner-ring sample radially along the outer vector at same angle θ
        r_in_cand = math.hypot(igx, igy)
        r_max_allowed = max(2.5, r_out - clamped_cl_gap)
        r_min_allowed = max(2.0, r_out - clamped_cl_gap - 3.2)
        r_in_final = min(r_max_allowed, max(r_min_allowed, r_in_cand))
        if r_out > 1e-6:
            ux, uy = odx / r_out, ody / r_out
            ix, iy = cx + ux * r_in_final, cy + uy * r_in_final
        else:
            ix, iy = cx, cy
        gap_cl = r_out - r_in_final
        if gap_cl < min_center_gap:
            min_center_gap = gap_cl
        inner_stroke.append((ix, iy))

    min_edge_gap = min_center_gap - (outer_w * 0.5 + inner_w * 0.5)
    return closed_pts, outer_stroke, inner_stroke, min_center_gap, min_edge_gap


def _ellipse_axis_sep_deg(a_rad: float, b_rad: float) -> float:
    """Shortest separation between two ellipse major-axis orientations in [0, 90] degrees."""
    diff = abs(math.degrees(a_rad - b_rad)) % 180.0
    return min(diff, 180.0 - diff)


def _circular_angle_sep_deg(a_rad: float, b_rad: float) -> float:
    """Shortest separation between two directed angles on a circle in [0, 180] degrees."""
    diff = abs(math.degrees(a_rad - b_rad)) % 360.0
    return min(diff, 360.0 - diff)


def _smooth_circular_5pt(vals: list[float], iterations: int = 2) -> list[float]:
    """Smooth a periodic radial array with a gentle 5-point kernel [0.1, 0.2, 0.4, 0.2, 0.1]."""
    n = len(vals)
    if n < 5:
        return list(vals)
    cur = list(vals)
    for _ in range(iterations):
        nxt = [
            0.10 * cur[(i - 2) % n]
            + 0.20 * cur[(i - 1) % n]
            + 0.40 * cur[i]
            + 0.20 * cur[(i + 1) % n]
            + 0.10 * cur[(i + 2) % n]
            for i in range(n)
        ]
        cur = nxt
    return cur


def _polar_interp(angles: list[float], radii: list[float], theta: float) -> float:
    """Linearly interpolate a periodic polar function sampled at sorted ascending angles in [0, 2π)."""
    n = len(angles)
    t = theta % math.tau
    idx = min(n - 1, int((t / math.tau) * n))
    # Walk slightly if rounding landed on neighbor bin
    while idx > 0 and angles[idx] > t:
        idx -= 1
    while idx < n - 1 and angles[idx + 1] <= t:
        idx += 1
    nxt = (idx + 1) % n
    a0 = angles[idx]
    a1 = angles[nxt] if nxt > idx else angles[nxt] + math.tau
    span = max(1e-9, a1 - a0)
    frac = max(0.0, min(1.0, (t - a0) / span))
    return radii[idx] + (radii[nxt] - radii[idx]) * frac


def _sample_independent_ring_pressure(
    n_pts: int,
    base_half: float,
    ring_rng: random.Random,
    svar: float,
    *,
    is_inner: bool,
) -> list[float]:
    """Sample an independent organic pen-pressure half-width profile for one ring stroke."""
    p1 = ring_rng.uniform(0.0, math.tau)
    p2 = ring_rng.uniform(0.0, math.tau)
    p3 = ring_rng.uniform(0.0, math.tau)
    f1 = ring_rng.uniform(1.1, 1.9) if not is_inner else ring_rng.uniform(1.5, 2.8)
    f2 = ring_rng.uniform(2.3, 3.7) if not is_inner else ring_rng.uniform(2.8, 4.6)
    lo_clamp = 0.78 if is_inner else 0.84
    hi_clamp = 1.14 if is_inner else 1.16
    out: list[float] = []
    for i in range(n_pts):
        t = i / max(1, n_pts - 1)
        pressure = (
            1.0
            + svar * 0.52 * math.sin(t * math.tau * f1 + p1)
            + svar * 0.24 * math.sin(t * math.tau * f2 + p2)
            + svar * 0.12 * math.sin(t * math.tau * 4.3 + p3)
            + ring_rng.uniform(-svar * 0.12, svar * 0.12)
        )
        pressure = max(lo_clamp, min(hi_clamp, pressure))
        taper = 0.74 + 0.26 * math.sin(math.pi * min(1.0, max(0.0, t))) ** 0.42
        out.append(max(0.45, base_half * pressure * taper))
    return out


def compute_independent_concentric_contours(
    center: tuple[float, float],
    rx: float,
    ry: float,
    rng: random.Random,
    cfg: NaturalDiagramModeConfig,
    width: float = 4.0,
    steps: int = 64,
    *,
    outer_rng: random.Random | None = None,
    inner_rng: random.Random | None = None,
) -> tuple[
    list[tuple[float, float]],
    list[tuple[float, float]],
    list[tuple[float, float]],
    list[float],
    list[float],
    ConcentricStrokeStats,
]:
    """Compute independently drawn outer & inner concentric contours with distinct pen rhythms.

    Uses separate deterministic outer_rng / inner_rng streams (never copying outer harmonics,
    asymmetry, or ellipse tilt to the inner contour), forces ellipse tilts >= 35 deg apart and
    closure start angles >= 90 deg apart, maintains >= cfg.concentric_min_gap_px white gap via
    a smooth 5-point radial safety barrier, and preserves inner label clearance.
    """
    base_seed = rng.getrandbits(64)
    if outer_rng is None:
        outer_rng = random.Random(base_seed ^ 0xA5A5_5A5A_1234_5678)
    if inner_rng is None:
        inner_rng = random.Random(base_seed ^ 0x5A5A_A5A5_8765_4321)

    cx, cy = center
    svar = cfg.stroke_variation
    outer_nom_w = max(1.6, width * cfg.outer_stroke_scale)
    inner_nom_w = max(1.1, width * cfg.inner_stroke_scale)
    outer_base_half = outer_nom_w * 0.5
    inner_base_half = inner_nom_w * 0.5

    outer_irr = cfg.node_irregularity * cfg.outer_irregularity_scale
    inner_irr = cfg.node_irregularity * cfg.inner_irregularity_scale
    jitter_max = max(0.0, cfg.concentric_center_jitter)

    # Independent small center micro-offsets
    o_c_ang = outer_rng.uniform(0.0, math.tau)
    o_c_rad = outer_rng.uniform(0.25, 1.0) * jitter_max if jitter_max > 0 else 0.0
    o_dx, o_dy = math.cos(o_c_ang) * o_c_rad, math.sin(o_c_ang) * o_c_rad

    i_c_ang = inner_rng.uniform(0.0, math.tau)
    i_c_rad = inner_rng.uniform(0.25, 1.0) * jitter_max if jitter_max > 0 else 0.0
    i_dx, i_dy = math.cos(i_c_ang) * i_c_rad, math.sin(i_c_ang) * i_c_rad

    # Independent ellipse tilts forced >= 35 degrees apart (ellipse axis period = pi)
    outer_tilt = outer_rng.uniform(0.0, math.pi)
    inner_tilt = inner_rng.uniform(0.0, math.pi)
    if _ellipse_axis_sep_deg(outer_tilt, inner_tilt) < 35.0:
        sign = inner_rng.choice((-1.0, 1.0))
        inner_tilt = (outer_tilt + sign * math.radians(inner_rng.uniform(38.0, 88.0))) % math.pi
    tilt_sep_deg = _ellipse_axis_sep_deg(outer_tilt, inner_tilt)

    # Independent closure overlap start angles forced >= 90 degrees apart
    outer_start = outer_rng.uniform(0.0, math.tau)
    inner_start = inner_rng.uniform(0.0, math.tau)
    if _circular_angle_sep_deg(outer_start, inner_start) < 90.0:
        sign = inner_rng.choice((-1.0, 1.0))
        inner_start = (outer_start + sign * math.radians(inner_rng.uniform(96.0, 175.0))) % math.tau
    closure_sep_deg = _circular_angle_sep_deg(outer_start, inner_start)

    # Independent outer contour harmonics & asymmetry
    o_asym_a = outer_rng.uniform(-0.55 * outer_irr, 0.55 * outer_irr)
    o_asym_b = outer_rng.uniform(-0.55 * outer_irr, 0.55 * outer_irr)
    o_c2 = outer_rng.uniform(-0.52 * outer_irr, 0.52 * outer_irr)
    o_c3 = outer_rng.uniform(-0.44 * outer_irr, 0.44 * outer_irr)
    o_c4 = outer_rng.uniform(-0.26 * outer_irr, 0.26 * outer_irr)
    o_c5 = outer_rng.uniform(-0.14 * outer_irr, 0.14 * outer_irr)
    o_p2 = outer_rng.uniform(0.0, math.tau)
    o_p3 = outer_rng.uniform(0.0, math.tau)
    o_p4 = outer_rng.uniform(0.0, math.tau)
    o_p5 = outer_rng.uniform(0.0, math.tau)
    o_cos, o_sin = math.cos(outer_tilt), math.sin(outer_tilt)

    def _outer_pt(theta: float) -> tuple[float, float]:
        mod = (
            1.0
            + o_c2 * math.sin(2.0 * theta + o_p2)
            + o_c3 * math.sin(3.0 * theta + o_p3)
            + o_c4 * math.sin(4.0 * theta + o_p4)
            + o_c5 * math.sin(5.0 * theta + o_p5)
        )
        lx = math.cos(theta) * rx * (1.0 + o_asym_a) * mod
        ly = math.sin(theta) * ry * (1.0 + o_asym_b) * mod
        return (cx + o_dx + lx * o_cos - ly * o_sin, cy + o_dy + lx * o_sin + ly * o_cos)

    outer_closed = [_outer_pt(outer_start + (i / steps) * math.tau) for i in range(steps)]
    outer_overlap_rad = outer_rng.uniform(0.09, 0.19)
    outer_total_ang = math.tau + outer_overlap_rad
    outer_stroke_steps = steps + max(3, int(round(outer_overlap_rad / math.tau * steps)))
    o_drift_r = outer_rng.uniform(-0.4, 1.3)
    o_drift_ang = outer_start + math.pi * 0.5
    outer_stroke: list[tuple[float, float]] = []
    for i in range(outer_stroke_steps + 1):
        ang = outer_start + (i / outer_stroke_steps) * outer_total_ang
        px, py = _outer_pt(ang)
        if ang > outer_start + math.tau * 0.84:
            ov_t = (ang - (outer_start + math.tau * 0.84)) / max(1e-4, outer_total_ang - math.tau * 0.84)
            px += math.cos(o_drift_ang) * o_drift_r * ov_t
            py += math.sin(o_drift_ang) * o_drift_r * ov_t
        outer_stroke.append((px, py))

    outer_hw = _sample_independent_ring_pressure(
        len(outer_stroke), outer_base_half, outer_rng, svar, is_inner=False
    )

    # Compute polar profile of outer contour relative to shared center (cx, cy)
    outer_polar_pairs: list[tuple[float, float, float]] = []  # (angle, r_out, hw_out)
    for i in range(steps):
        px, py = outer_closed[i]
        ang_g = math.atan2(py - cy, px - cx) % math.tau
        rad_g = math.hypot(px - cx, py - cy)
        hw_i = outer_hw[min(i, len(outer_hw) - 1)]
        outer_polar_pairs.append((ang_g, rad_g, hw_i))
    outer_polar_pairs.sort(key=lambda t: t[0])
    o_ang_grid = [p[0] for p in outer_polar_pairs]
    o_rad_grid = [p[1] for p in outer_polar_pairs]
    o_hw_grid = [p[2] for p in outer_polar_pairs]

    # Sample uniform base angular grid for the independent inner contour + barrier smoothing
    inner_overlap_rad = inner_rng.uniform(0.08, 0.17)
    inner_total_ang = math.tau + inner_overlap_rad
    inner_stroke_steps = steps + max(3, int(round(inner_overlap_rad / math.tau * steps)))
    inner_hw = _sample_independent_ring_pressure(
        inner_stroke_steps + 1, inner_base_half, inner_rng, svar, is_inner=True
    )
    max_outer_hw = max(outer_hw) if outer_hw else outer_base_half
    max_inner_hw = max(inner_hw) if inner_hw else inner_base_half
    min_gap_target = max(1.0, cfg.concentric_min_gap_px)
    # Extra safety cushion guards against polygon discretization, normal skew, and inward overlap drift
    cl_gap_barrier = max_outer_hw + max_inner_hw + min_gap_target + 0.65 + max(0.0, -o_drift_r)

    # Independent inner contour harmonics & asymmetry (zero dependence on outer harmonics)
    i_asym_a = inner_rng.uniform(-0.55 * inner_irr, 0.55 * inner_irr)
    i_asym_b = inner_rng.uniform(-0.55 * inner_irr, 0.55 * inner_irr)
    i_c2 = inner_rng.uniform(-0.50 * inner_irr, 0.50 * inner_irr)
    i_c3 = inner_rng.uniform(-0.42 * inner_irr, 0.42 * inner_irr)
    i_c4 = inner_rng.uniform(-0.26 * inner_irr, 0.26 * inner_irr)
    i_c5 = inner_rng.uniform(-0.14 * inner_irr, 0.14 * inner_irr)
    i_p2 = inner_rng.uniform(0.0, math.tau)
    i_p3 = inner_rng.uniform(0.0, math.tau)
    i_p4 = inner_rng.uniform(0.0, math.tau)
    i_p5 = inner_rng.uniform(0.0, math.tau)
    i_cos, i_sin = math.cos(inner_tilt), math.sin(inner_tilt)

    nom_in_x = max(3.5, rx - (outer_base_half + inner_base_half + min_gap_target + 2.4))
    nom_in_y = max(3.5, ry - (outer_base_half + inner_base_half + min_gap_target + 2.4))

    grid_angles = [(i / steps) * math.tau for i in range(steps)]
    r_upper_grid: list[float] = []
    r_lower_grid: list[float] = []
    r_raw_grid: list[float] = []

    for ang in grid_angles:
        r_out_at_ang = _polar_interp(o_ang_grid, o_rad_grid, ang)
        r_out_nom = math.hypot(math.cos(ang) * rx, math.sin(ang) * ry)
        r_in_nom = math.hypot(math.cos(ang) * nom_in_x, math.sin(ang) * nom_in_y)
        r_upper = max(2.5, r_out_at_ang - cl_gap_barrier)
        r_floor = max(r_in_nom * 0.84, r_out_nom * 0.56)
        r_lower = min(r_upper, r_floor)

        # Evaluate independent inner ellipse rotated by inner_tilt and offset by (i_dx, i_dy)
        local_ang = ang - inner_tilt
        mod_in = (
            1.0
            + i_c2 * math.sin(2.0 * local_ang + i_p2)
            + i_c3 * math.sin(3.0 * local_ang + i_p3)
            + i_c4 * math.sin(4.0 * local_ang + i_p4)
            + i_c5 * math.sin(5.0 * local_ang + i_p5)
        )
        lx = math.cos(local_ang) * nom_in_x * (1.0 + i_asym_a) * mod_in
        ly = math.sin(local_ang) * nom_in_y * (1.0 + i_asym_b) * mod_in
        ix_rel = i_dx + lx * i_cos - ly * i_sin
        iy_rel = i_dy + lx * i_sin + ly * i_cos
        r_cand = math.hypot(ix_rel, iy_rel)
        r_raw_grid.append(min(r_upper, max(r_lower, r_cand)))
        r_upper_grid.append(r_upper)
        r_lower_grid.append(r_lower)

    # Apply smooth 5-point moving average around the ring, re-enforcing upper barrier & lower floor
    r_smooth = list(r_raw_grid)
    for _ in range(2):
        r_smooth = _smooth_circular_5pt(r_smooth, iterations=1)
        r_smooth = [
            min(r_upper_grid[i], max(r_lower_grid[i], r_smooth[i]))
            for i in range(steps)
        ]

    # Build inner stroke polyline with independent start angle & subtle closure overlap tail
    i_drift_r = inner_rng.uniform(-0.95, 0.95)
    inner_stroke: list[tuple[float, float]] = []
    for i in range(inner_stroke_steps + 1):
        ang = inner_start + (i / inner_stroke_steps) * inner_total_ang
        r_in_ang = _polar_interp(grid_angles, r_smooth, ang)
        r_out_at_ang = _polar_interp(o_ang_grid, o_rad_grid, ang)
        r_upper = max(2.5, r_out_at_ang - cl_gap_barrier)
        r_out_nom = math.hypot(math.cos(ang) * rx, math.sin(ang) * ry)
        r_in_nom = math.hypot(math.cos(ang) * nom_in_x, math.sin(ang) * nom_in_y)
        r_lower = min(r_upper, max(r_in_nom * 0.84, r_out_nom * 0.56))
        if ang > inner_start + math.tau * 0.84:
            ov_t = (ang - (inner_start + math.tau * 0.84)) / max(1e-4, inner_total_ang - math.tau * 0.84)
            r_in_ang = min(r_upper, max(r_lower, r_in_ang + i_drift_r * ov_t))
        inner_stroke.append((cx + math.cos(ang) * r_in_ang, cy + math.sin(ang) * r_in_ang))

    # Collect exact gap & irregularity telemetry over the full 360-degree ring
    edge_gaps: list[float] = []
    o_dev_ratios: list[float] = []
    i_dev_ratios: list[float] = []
    for i, ang in enumerate(grid_angles):
        r_out_at_ang = _polar_interp(o_ang_grid, o_rad_grid, ang)
        hw_out_at_ang = _polar_interp(o_ang_grid, o_hw_grid, ang)
        r_in_at_ang = r_smooth[i]
        hw_in_at_ang = inner_hw[min(i, len(inner_hw) - 1)]
        edge_gaps.append(r_out_at_ang - r_in_at_ang - (hw_out_at_ang + hw_in_at_ang))
        r_out_nom = max(1e-6, math.hypot(math.cos(ang) * rx, math.sin(ang) * ry))
        r_in_nom = max(1e-6, math.hypot(math.cos(ang) * nom_in_x, math.sin(ang) * nom_in_y))
        o_dev_ratios.append((r_out_at_ang - r_out_nom) / r_out_nom)
        i_dev_ratios.append((r_in_at_ang - r_in_nom) / r_in_nom)

    def _std(vals: list[float]) -> float:
        if not vals:
            return 0.0
        m = sum(vals) / len(vals)
        return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))

    stats = ConcentricStrokeStats(
        outer_nominal_width_px=outer_nom_w,
        inner_nominal_width_px=inner_nom_w,
        outer_mean_width_px=(sum(outer_hw) / len(outer_hw)) * 2.0,
        inner_mean_width_px=(sum(inner_hw) / len(inner_hw)) * 2.0,
        outer_tilt_deg=math.degrees(outer_tilt) % 180.0,
        inner_tilt_deg=math.degrees(inner_tilt) % 180.0,
        tilt_separation_deg=tilt_sep_deg,
        outer_closure_angle_deg=math.degrees(outer_start) % 360.0,
        inner_closure_angle_deg=math.degrees(inner_start) % 360.0,
        closure_separation_deg=closure_sep_deg,
        min_edge_gap_px=min(edge_gaps),
        max_edge_gap_px=max(edge_gaps),
        mean_edge_gap_px=sum(edge_gaps) / len(edge_gaps),
        outer_center_offset_px=(o_dx, o_dy),
        inner_center_offset_px=(i_dx, i_dy),
        outer_irregularity_metric=_std(o_dev_ratios),
        inner_irregularity_metric=_std(i_dev_ratios),
    )
    return outer_closed, outer_stroke, inner_stroke, outer_hw, inner_hw, stats


def draw_natural_circle(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    rx: float,
    ry: float,
    rng: random.Random,
    cfg: NaturalDiagramModeConfig,
    width: float = 4.0,
    fill_white: bool = False,
    highlighted: bool = False,
    ink: str = INK_BLACK,
    concentric_stats_out: list[ConcentricStrokeStats] | None = None,
    directional_stroke: bool = False,
) -> None:
    """Draw a hand-drawn organic circle/ellipse (or filled ink pointer dot when rx < 16 px)."""
    cx, cy = center
    svar = cfg.stroke_variation

    # Small Linked-List pointer dots (rx < 16.0 px) -> organic solid-filled black pen dab
    if rx < 16.0:
        dot_steps = 24
        tilt = rng.uniform(0.0, math.tau)
        scale = rng.uniform(0.76, 0.90)
        ex = rng.uniform(0.90, 1.12)
        ey = rng.uniform(0.88, 1.10)
        p2 = rng.uniform(0.0, math.tau)
        p3 = rng.uniform(0.0, math.tau)
        a2 = rng.uniform(0.02, 0.06)
        a3 = rng.uniform(0.01, 0.04)
        cos_t, sin_t = math.cos(tilt), math.sin(tilt)
        dot_pts: list[tuple[float, float]] = []
        for i in range(dot_steps):
            ang = (i / dot_steps) * math.tau
            mod = 1.0 + a2 * math.sin(2.0 * ang + p2) + a3 * math.sin(3.0 * ang + p3)
            lx = math.cos(ang) * max(3.5, rx * scale * ex) * mod
            ly = math.sin(ang) * max(3.5, ry * scale * ey) * mod
            dot_pts.append((cx + lx * cos_t - ly * sin_t, cy + lx * sin_t + ly * cos_t))
        draw.polygon(dot_pts, fill=ink)
        return

    if cfg.independent_concentric and highlighted and rx > 12.0 and ry > 12.0:
        outer_closed, outer_stroke, inner_stroke, outer_hw, inner_hw, stats = (
            compute_independent_concentric_contours(center, rx, ry, rng, cfg, width=width, steps=64)
        )
        if fill_white:
            draw.polygon(outer_closed, fill=BG_WHITE)
        if directional_stroke:
            outer_hw = _apply_directional_ribbon_modulation(outer_stroke, outer_hw, junction_boost=False)
            inner_hw = _apply_directional_ribbon_modulation(inner_stroke, inner_hw, junction_boost=False)
        _draw_variable_ribbon(draw, outer_stroke, outer_hw, ink=ink)
        _draw_variable_ribbon(draw, inner_stroke, inner_hw, ink=ink)
        if concentric_stats_out is not None:
            concentric_stats_out.append(stats)
        return

    closed_pts, stroke_pts, inner_pts, _, _ = compute_double_ring_contours(
        center, rx, ry, rng, cfg, width=width, steps=64
    )

    if fill_white:
        draw.polygon(closed_pts, fill=BG_WHITE)

    base_half = max(0.75, width * 0.5)
    pp1 = rng.uniform(0.0, math.tau)
    pp2 = rng.uniform(0.0, math.tau)
    half_widths: list[float] = []
    n_s = len(stroke_pts)
    for i in range(n_s):
        t = i / max(1, n_s - 1)
        pressure = (
            1.0
            + svar * 0.60 * math.sin(t * math.tau * 1.3 + pp1)
            + svar * 0.22 * math.sin(t * math.tau * 2.7 + pp2)
            + rng.uniform(-svar * 0.10, svar * 0.10)
        )
        pressure = max(0.84, min(1.12, pressure))
        taper = 0.78 + 0.22 * math.sin(math.pi * min(1.0, max(0.0, t))) ** 0.45
        half_widths.append(max(0.6, base_half * pressure * taper))

    if directional_stroke:
        half_widths = _apply_directional_ribbon_modulation(stroke_pts, half_widths, junction_boost=False)
    _draw_variable_ribbon(draw, stroke_pts, half_widths, ink=ink)

    if highlighted and rx > 12.0 and ry > 12.0:
        inner_w = max(2.0, width * 0.72)
        in_base_half = max(0.65, inner_w * 0.5)
        ip1 = rng.uniform(0.0, math.tau)
        in_hw: list[float] = []
        ni = len(inner_pts)
        for i in range(ni):
            t = i / max(1, ni - 1)
            p = 1.0 + svar * 0.55 * math.sin(t * math.tau * 1.6 + ip1)
            p = max(0.85, min(1.12, p))
            taper = 0.78 + 0.22 * math.sin(math.pi * t) ** 0.45
            in_hw.append(max(0.55, in_base_half * p * taper))
        if directional_stroke:
            in_hw = _apply_directional_ribbon_modulation(inner_pts, in_hw, junction_boost=False)
        _draw_variable_ribbon(draw, inner_pts, in_hw, ink=ink)


def _bowed_line_samples(
    p1: tuple[float, float],
    p2: tuple[float, float],
    rng: random.Random,
    line_wobble: float,
    step_px: float = 12.0,
) -> list[tuple[float, float]]:
    """Generate smooth bowed + S-wave curve points with exact locked endpoints p1, p2."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1.0:
        return [p1, p2]

    nx, ny = -dy / length, dx / length
    eff_wobble = line_wobble * min(1.35, max(0.45, length / 240.0))
    if 20.0 <= length <= 140.0 and line_wobble > 0.0:
        # Ensure perceptible gentle organic bow even on short arrow shafts (P03, P06)
        bow_amp = rng.choice((-1.0, 1.0)) * rng.uniform(0.9, 1.6)
        swave_amp = rng.uniform(-0.35, 0.35)
    else:
        bow_amp = rng.uniform(-eff_wobble * 0.85, eff_wobble * 0.85)
        swave_amp = rng.uniform(-eff_wobble * 0.50, eff_wobble * 0.50)
    swave_phase = rng.uniform(0.0, math.tau)
    mid_drift = rng.uniform(-eff_wobble * 0.28, eff_wobble * 0.28)

    steps = max(8, min(140, int(math.ceil(length / step_px))))
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        if i == 0:
            pts.append(p1)
            continue
        if i == steps:
            pts.append(p2)
            continue
        env = math.sin(math.pi * t)
        offset = (
            bow_amp * env
            + swave_amp * math.sin(2.0 * math.pi * t + swave_phase * 0.15) * env
            + mid_drift * (t - 0.5) * env * 2.0
        )
        pts.append((x1 + dx * t + nx * offset, y1 + dy * t + ny * offset))
    return pts


def draw_natural_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    rng: random.Random,
    cfg: NaturalDiagramModeConfig,
    width: float = 3.4,
    ink: str = INK_BLACK,
    directional_stroke: bool = False,
) -> None:
    """Draw a variable-thickness organic hand-drawn line with exact locked endpoints."""
    pts = _bowed_line_samples(p1, p2, rng, cfg.line_wobble, step_px=12.0)
    if len(pts) < 2:
        return
    base_half = max(0.65, width * 0.5)
    svar = cfg.stroke_variation
    pp = rng.uniform(0.0, math.tau)
    pf = rng.uniform(1.1, 2.5)
    n = len(pts)
    half_widths: list[float] = []
    for i in range(n):
        t = i / max(1, n - 1)
        env = math.sin(math.pi * t)
        pressure = 1.0 + svar * 0.78 * math.sin(pp + t * math.pi * pf) + rng.uniform(-svar * 0.15, svar * 0.15)
        taper = 0.80 + 0.20 * math.sqrt(env) if env > 0 else 0.80
        half_widths.append(max(0.55, base_half * pressure * taper))
    if directional_stroke:
        half_widths = _apply_directional_ribbon_modulation(pts, half_widths, junction_boost=True)
    _draw_variable_ribbon(draw, pts, half_widths, ink=ink)


def draw_natural_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    rng: random.Random,
    cfg: NaturalDiagramModeConfig,
    width: float = 3.4,
    ink: str = INK_BLACK,
    directional_stroke: bool = False,
) -> None:
    """Draw a smooth variable-thickness organic polyline with exact locked start/end points."""
    if len(pts) < 2:
        return
    if len(pts) == 2:
        draw_natural_line(draw, pts[0], pts[1], rng, cfg, width=width, ink=ink, directional_stroke=directional_stroke)
        return

    # Cumulative arc length for smooth wobble scaling
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = cum[-1]
    if total < 1.0:
        return

    scale_drift = min(1.0, max(0.35, total / 300.0))
    primary_drift = rng.choice((-1.0, 1.0)) * rng.uniform(2.0, 3.2) * scale_drift
    s_inflect = rng.choice((-1.0, 1.0)) * rng.uniform(0.65, 1.15) * scale_drift
    phase = rng.uniform(-0.35, 0.35)
    n = len(pts)

    out: list[tuple[float, float]] = []
    for i, (px, py) in enumerate(pts):
        if i == 0 or i == n - 1:
            out.append((px, py))
            continue
        t = cum[i] / total
        offset = (
            primary_drift * math.sin(math.pi * t)
            + s_inflect * math.sin(2.0 * math.pi * t + phase) * math.sin(math.pi * t)
        )
        tx, ty = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
        tlen = math.hypot(tx, ty)
        if tlen > 1e-6:
            px += (-ty / tlen) * offset
            py += (tx / tlen) * offset
        out.append((px, py))

    base_half = max(0.65, width * 0.5)
    pp = rng.uniform(0.0, math.tau)
    pf = rng.uniform(1.4, 2.8)
    half_widths: list[float] = []
    for i in range(n):
        t = cum[i] / total
        pressure = 1.0 + 0.16 * math.sin(pp + t * math.pi * pf) + rng.uniform(-0.025, 0.025)
        pressure = max(0.82, min(1.18, pressure))
        half_widths.append(max(0.55, base_half * pressure))
    if directional_stroke:
        half_widths = _apply_directional_ribbon_modulation(out, half_widths, junction_boost=True)
    _draw_variable_ribbon(draw, out, half_widths, ink=ink)


def _inside_any_ellipse(
    px: float,
    py: float,
    zones: list[tuple[float, float, float, float]],
) -> bool:
    for zx, zy, zrx, zry in zones:
        if zrx <= 0.0 or zry <= 0.0:
            continue
        dx = (px - zx) / zrx
        dy = (py - zy) / zry
        if dx * dx + dy * dy <= 1.0:
            return True
    return False


def _clip_dash_to_knockout_zones(
    dash_pts: list[tuple[float, float]],
    dash_hw: list[float],
    knockout_zones: list[tuple[float, float, float, float]],
    min_subseg_len: float = 6.0,
) -> list[tuple[list[tuple[float, float]], list[float]]]:
    """Clip a dash polyline against ellipse knockout zones, keeping outside segments >= min_subseg_len."""
    if len(dash_pts) < 2 or not knockout_zones:
        return [(dash_pts, dash_hw)]

    d_cum = [0.0]
    for i in range(1, len(dash_pts)):
        d_cum.append(d_cum[-1] + math.hypot(dash_pts[i][0] - dash_pts[i - 1][0], dash_pts[i][1] - dash_pts[i - 1][1]))
    d_total = d_cum[-1]
    if d_total < 1e-6:
        return []

    n_samp = max(24, int(math.ceil(d_total / 0.5)) + 1)
    samp_pts: list[tuple[float, float]] = []
    samp_hw: list[float] = []
    samp_in: list[bool] = []
    seg_i = 1
    for k in range(n_samp):
        s = (k / (n_samp - 1)) * d_total
        while seg_i < len(d_cum) - 1 and d_cum[seg_i] < s:
            seg_i += 1
        seg_len = max(1e-9, d_cum[seg_i] - d_cum[seg_i - 1])
        t = max(0.0, min(1.0, (s - d_cum[seg_i - 1]) / seg_len))
        px = dash_pts[seg_i - 1][0] + (dash_pts[seg_i][0] - dash_pts[seg_i - 1][0]) * t
        py = dash_pts[seg_i - 1][1] + (dash_pts[seg_i][1] - dash_pts[seg_i - 1][1]) * t
        hw = dash_hw[seg_i - 1] + (dash_hw[seg_i] - dash_hw[seg_i - 1]) * t
        samp_pts.append((px, py))
        samp_hw.append(hw)
        samp_in.append(_inside_any_ellipse(px, py, knockout_zones))

    if not any(samp_in):
        return [(dash_pts, dash_hw)]

    out: list[tuple[list[tuple[float, float]], list[float]]] = []
    cur_pts: list[tuple[float, float]] = []
    cur_hw: list[float] = []
    for k in range(n_samp):
        if not samp_in[k]:
            cur_pts.append(samp_pts[k])
            cur_hw.append(samp_hw[k])
        else:
            if len(cur_pts) >= 2:
                sub_len = sum(
                    math.hypot(cur_pts[i][0] - cur_pts[i - 1][0], cur_pts[i][1] - cur_pts[i - 1][1])
                    for i in range(1, len(cur_pts))
                )
                if sub_len >= min_subseg_len:
                    out.append((cur_pts, cur_hw))
            cur_pts = []
            cur_hw = []
    if len(cur_pts) >= 2:
        sub_len = sum(
            math.hypot(cur_pts[i][0] - cur_pts[i - 1][0], cur_pts[i][1] - cur_pts[i - 1][1])
            for i in range(1, len(cur_pts))
        )
        if sub_len >= min_subseg_len:
            out.append((cur_pts, cur_hw))
    return out


def draw_natural_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    rng: random.Random,
    cfg: NaturalDiagramModeConfig,
    width: float = 2.4,
    dash_px: float = 18.0,
    gap_px: float = 12.0,
    dash_lengths_out: list[float] | None = None,
    gap_lengths_out: list[float] | None = None,
    ink: str = INK_BLACK,
    knockout_zones: list[tuple[float, float, float, float]] | None = None,
    directional_stroke: bool = False,
) -> None:
    """Draw a hand-drawn dashed path with natural non-uniform dash/gap lengths and pen-lift taper."""
    if len(pts) < 2:
        return

    # Build slightly bowed parent path first
    if len(pts) == 2:
        parent = _bowed_line_samples(pts[0], pts[1], rng, cfg.line_wobble * 0.85, step_px=10.0)
    else:
        parent = list(pts)

    cum = [0.0]
    for i in range(1, len(parent)):
        cum.append(cum[-1] + math.hypot(parent[i][0] - parent[i - 1][0], parent[i][1] - parent[i - 1][1]))
    total = cum[-1]
    if total < 2.0:
        return

    def sample_at(s: float) -> tuple[float, float]:
        s = max(0.0, min(total, s))
        for i in range(1, len(cum)):
            if cum[i] >= s:
                seg_len = max(1e-6, cum[i] - cum[i - 1])
                t = (s - cum[i - 1]) / seg_len
                return (
                    parent[i - 1][0] + (parent[i][0] - parent[i - 1][0]) * t,
                    parent[i - 1][1] + (parent[i][1] - parent[i - 1][1]) * t,
                )
        return parent[-1]

    dvar = cfg.dash_variation
    svar = cfg.stroke_variation
    base_half = max(0.65, width * 0.5)
    pos = 0.0

    while pos < total:
        d_len = dash_px * rng.uniform(1.0 - dvar, 1.0 + dvar)
        g_len = gap_px * rng.uniform(1.0 - dvar * 0.9, 1.0 + dvar * 0.9)
        end = min(total, pos + d_len)
        actual_d = end - pos
        if actual_d >= 3.0:
            if dash_lengths_out is not None and end < total - 1e-3:
                dash_lengths_out.append(actual_d)
            # Sample 5 points along this dash, apply slight lateral jitter & tiny tilt (±1.8°)
            p_start = sample_at(pos)
            p_end = sample_at(end)
            vx, vy = p_end[0] - p_start[0], p_end[1] - p_start[1]
            vlen = max(1e-6, math.hypot(vx, vy))
            nx, ny = -vy / vlen, vx / vlen
            lat_jitter = rng.uniform(-0.9, 0.9)
            tilt_rad = math.radians(rng.uniform(-1.8, 1.8))
            half_tilt_off = math.sin(tilt_rad) * actual_d * 0.5
            mid_bow = rng.uniform(-0.55, 0.55)

            dash_pts: list[tuple[float, float]] = []
            dash_hw: list[float] = []
            dash_press = rng.uniform(1.0 - svar * 0.35, 1.0 + svar * 0.35)
            n_sub = 5
            for si in range(n_sub):
                st = si / (n_sub - 1)
                bp = sample_at(pos + st * actual_d)
                off = lat_jitter + (st - 0.5) * 2.0 * half_tilt_off + math.sin(math.pi * st) * mid_bow
                dash_pts.append((bp[0] + nx * off, bp[1] + ny * off))
                taper = 0.72 + 0.28 * math.sin(math.pi * st) ** 0.5
                dash_hw.append(max(0.5, base_half * dash_press * taper))
            if directional_stroke:
                dash_hw = _apply_directional_ribbon_modulation(dash_pts, dash_hw, junction_boost=False)
            if knockout_zones:
                for sub_pts, sub_hw in _clip_dash_to_knockout_zones(
                    dash_pts, dash_hw, knockout_zones, min_subseg_len=6.0
                ):
                    _draw_variable_ribbon(draw, sub_pts, sub_hw, ink=ink)
            else:
                _draw_variable_ribbon(draw, dash_pts, dash_hw, ink=ink)

        if end < total and g_len >= 1.0:
            next_pos = end + g_len
            if gap_lengths_out is not None and next_pos < total:
                gap_lengths_out.append(g_len)
            pos = next_pos
        else:
            break


def draw_natural_rect(
    draw: ImageDraw.ImageDraw,
    bbox: BBox,
    rng: random.Random,
    cfg: NaturalDiagramModeConfig,
    width: float = 2.6,
    fill_white: bool = False,
    is_card_frame: bool = False,
    tilt_deg: float = 0.0,
    ink: str = INK_BLACK,
) -> None:
    """Draw a hand-sketched organic rectangle as 4 independent bowed variable-width strokes."""
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    rad = math.radians(tilt_deg)
    cos_t, sin_t = math.cos(rad), math.sin(rad)

    def _rot(px: float, py: float) -> tuple[float, float]:
        if abs(tilt_deg) < 1e-4:
            return (px, py)
        lx, ly = px - cx, py - cy
        return (cx + lx * cos_t - ly * sin_t, cy + lx * sin_t + ly * cos_t)

    jitter = 0.85 if is_card_frame else 1.35
    corners = [
        _rot(x0 + rng.uniform(-jitter, jitter), y0 + rng.uniform(-jitter, jitter)),
        _rot(x1 + rng.uniform(-jitter, jitter), y0 + rng.uniform(-jitter, jitter)),
        _rot(x1 + rng.uniform(-jitter, jitter), y1 + rng.uniform(-jitter, jitter)),
        _rot(x0 + rng.uniform(-jitter, jitter), y1 + rng.uniform(-jitter, jitter)),
    ]
    if fill_white:
        draw.polygon(corners, fill=BG_WHITE)

    side_wobble = cfg.line_wobble * (0.55 if is_card_frame else 0.72)
    side_cfg = NaturalDiagramModeConfig(
        enabled=True,
        seed=cfg.seed,
        node_irregularity=cfg.node_irregularity,
        line_wobble=side_wobble,
        dash_variation=cfg.dash_variation,
        stroke_variation=cfg.stroke_variation,
        position_jitter=cfg.position_jitter,
        arrow_variation=cfg.arrow_variation,
    )
    ov_lo = 0.5 if is_card_frame else 0.6
    ov_hi = 1.0 if is_card_frame else 1.6
    for i in range(4):
        a = corners[i]
        b = corners[(i + 1) % 4]
        vx, vy = b[0] - a[0], b[1] - a[1]
        vlen = math.hypot(vx, vy)
        if vlen < 1.0:
            continue
        ux, uy = vx / vlen, vy / vlen
        # Organic corner softening / micro-overshoot
        ov_a = rng.uniform(min(ov_lo, 0.08 * vlen), min(ov_hi, 0.10 * vlen))
        ov_b = rng.uniform(min(ov_lo, 0.08 * vlen), min(ov_hi, 0.10 * vlen))
        pa = (a[0] - ux * ov_a, a[1] - uy * ov_a)
        pb = (b[0] + ux * ov_b, b[1] + uy * ov_b)
        side_w = max(1.4, width * rng.uniform(0.88, 1.12))
        draw_natural_line(draw, pa, pb, rng, side_cfg, width=side_w, ink=ink)


def _dedupe_polygon_pts(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for pt in pts:
        if not out or math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) > 1e-3:
            out.append(pt)
    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 1e-3:
        out.pop()
    return out


def draw_natural_arrowhead_polygon(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    rng: random.Random,
    cfg: NaturalDiagramModeConfig,
    ink: str = INK_BLACK,
) -> None:
    """Draw an open 2-stroke hand-drawn chevron arrowhead meeting near locked tip vertex."""
    clean = _dedupe_polygon_pts(pts)
    if len(clean) < 3:
        if len(pts) >= 3:
            draw.polygon(pts, fill=ink)
        return

    # Identify sharpest acute vertex (V_tip)
    n = len(clean)
    best_tip_i = 0
    best_score = float("inf")
    for i in range(n):
        prev_pt = clean[(i - 1) % n]
        cur_pt = clean[i]
        next_pt = clean[(i + 1) % n]
        v1 = (prev_pt[0] - cur_pt[0], prev_pt[1] - cur_pt[1])
        v2 = (next_pt[0] - cur_pt[0], next_pt[1] - cur_pt[1])
        l1 = math.hypot(*v1)
        l2 = math.hypot(*v2)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cos_ang = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
        ang = math.acos(cos_ang)
        if ang < best_score:
            best_score = ang
            best_tip_i = i

    if n != 3:
        tip = clean[best_tip_i]
        av = cfg.arrow_variation
        perturbed: list[tuple[float, float]] = []
        for i, pt in enumerate(clean):
            if i == best_tip_i:
                perturbed.append(tip)
            else:
                perturbed.append((
                    pt[0] + rng.uniform(-1.5 * av / 0.14, 1.5 * av / 0.14),
                    pt[1] + rng.uniform(-1.5 * av / 0.14, 1.5 * av / 0.14),
                ))
        draw.polygon(perturbed, fill=ink)
        return

    raw_tip = clean[best_tip_i]
    b1 = clean[(best_tip_i + 1) % 3]
    b2 = clean[(best_tip_i + 2) % 3]
    # Subtle tip offset (<= 0.6 px) while preserving exact pointing direction
    tip = (raw_tip[0] + rng.uniform(-0.6, 0.6), raw_tip[1] + rng.uniform(-0.6, 0.6))

    for base_pt in (b1, b2):
        vx, vy = base_pt[0] - raw_tip[0], base_pt[1] - raw_tip[1]
        base_len = math.hypot(vx, vy)
        if base_len < 1.0:
            continue
        base_ang = math.atan2(vy, vx)
        # Independently extend/shorten each barb (1.0 ± 0.10) and perturb angle (±5.0°)
        new_len = base_len * rng.uniform(0.90, 1.10)
        new_ang = base_ang + math.radians(rng.uniform(-5.0, 5.0))
        end_pt = (tip[0] + math.cos(new_ang) * new_len, tip[1] + math.sin(new_ang) * new_len)

        dx, dy = end_pt[0] - tip[0], end_pt[1] - tip[1]
        slen = max(1e-6, math.hypot(dx, dy))
        nx, ny = -dy / slen, dx / slen
        curve_amp = rng.choice((-1.0, 1.0)) * rng.uniform(0.5, 1.1)

        barb_pts: list[tuple[float, float]] = []
        barb_hw: list[float] = []
        # Tapered variable-thickness pen stroke: slightly fuller near tip, fine at barb end
        base_hw = max(1.15, min(1.85, base_len * 0.072)) * rng.uniform(0.90, 1.12)
        steps = 6
        for si in range(steps + 1):
            t = si / steps
            off = curve_amp * math.sin(math.pi * t)
            barb_pts.append((tip[0] + dx * t + nx * off, tip[1] + dy * t + ny * off))
            taper = 1.08 - 0.34 * (t ** 0.85) + rng.uniform(-0.04, 0.04)
            barb_hw.append(max(0.75, base_hw * taper))
        _draw_variable_ribbon(draw, barb_pts, barb_hw, ink=ink)


def draw_natural_arrow(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    rng: random.Random,
    cfg: NaturalDiagramModeConfig,
    width: float = 3.0,
    head_len: float = 16.0,
    ink: str = INK_BLACK,
) -> None:
    """Draw a hand-sketched organic line with an asymmetric open V-shaped arrowhead at p2."""
    draw_natural_line(draw, p1, p2, rng, cfg, width=width, ink=ink)
    av = cfg.arrow_variation
    ang_scale = av / 0.14
    angle = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    spread = math.radians(26.0)
    l_len = head_len * rng.uniform(1.0 - 0.65 * av, 1.0 + 0.65 * av)
    r_len = head_len * rng.uniform(1.0 - 0.65 * av, 1.0 + 0.65 * av)
    l_ang = angle - spread + math.radians(rng.uniform(-4.5 * ang_scale, 4.5 * ang_scale))
    r_ang = angle + spread + math.radians(rng.uniform(-4.5 * ang_scale, 4.5 * ang_scale))
    left_tip = (p2[0] - l_len * math.cos(l_ang), p2[1] - l_len * math.sin(l_ang))
    right_tip = (p2[0] - r_len * math.cos(r_ang), p2[1] - r_len * math.sin(r_ang))
    draw_natural_line(draw, p2, left_tip, rng, cfg, width=width * 0.92, ink=ink)
    draw_natural_line(draw, p2, right_tip, rng, cfg, width=width * 0.92, ink=ink)
