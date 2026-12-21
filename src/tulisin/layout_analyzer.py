"""Layout analysis: separates tables, callout boxes, horizontal rules, diagrams, and text hierarchy."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from tulisin.models import (
    BBox,
    CalloutBox,
    DiagramPrimitive,
    DiagramRegion,
    ExtractedPage,
    HorizontalRule,
    PageLayout,
    TableCell,
    TableRegion,
    TextBlock,
    TextLine,
    TextSpan,
)
from tulisin.pdf_reader import RawPDFPageData

_LIST_RE = re.compile(r"^\s*(?:[\u2022\u25e6\-*]|(?:\d+|[a-zA-Z])[.)])\s+")
_NUM_HEADING_RE = re.compile(r"^\s*\d+\.\s+")


def _is_white_fill(fill: Any) -> bool:
    return (
        fill is not None
        and len(fill) >= 3
        and fill[0] >= 0.98
        and fill[1] >= 0.98
        and fill[2] >= 0.98
    )


def _is_black_fill(fill: Any) -> bool:
    return fill is not None and len(fill) >= 3 and max(fill[:3]) <= 0.05


def _is_chromatic_color(col: Any) -> bool:
    if col is None or len(col) < 3:
        return False
    r, g, b = float(col[0]), float(col[1]), float(col[2])
    # Distinguish chromatic accent (e.g. teal (0.059, 0.463, 0.431) or mint tint (0.80, 0.984, 0.945))
    # from neutral gray/white and dark navy (0.118, 0.227, 0.373).
    spread = max(r, g, b) - min(r, g, b)
    if spread >= 0.28:
        return True
    # Soft mint/teal tint used inside highlighted circles (S, T)
    if g >= 0.90 and g - r >= 0.12:
        return True
    return False


def _sample_cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 24,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = (mt**3) * p0[0] + 3 * (mt**2) * t * p1[0] + 3 * mt * (t**2) * p2[0] + (t**3) * p3[0]
        y = (mt**3) * p0[1] + 3 * (mt**2) * t * p1[1] + 3 * mt * (t**2) * p2[1] + (t**3) * p3[1]
        pts.append((float(x), float(y)))
    return pts


def _rect_intersects(a: BBox, b: BBox, pad: float = 0.0) -> bool:
    return not (
        a[2] < b[0] - pad
        or a[0] > b[2] + pad
        or a[3] < b[1] - pad
        or a[1] > b[3] + pad
    )


def _point_in_rect(x: float, y: float, r: BBox, pad: float = 1.5) -> bool:
    return (r[0] - pad) <= x <= (r[2] + pad) and (r[1] - pad) <= y <= (r[3] + pad)


def _rect_center(r: BBox) -> tuple[float, float]:
    return ((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5)


def _union_bbox(rects: list[BBox]) -> BBox:
    return (
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    )


def _merge_lines_to_cell_text(lines: list[TextLine]) -> str:
    """Reconstruct exact cell text preserving explicit line breaks where appropriate."""
    if not lines:
        return ""
    sorted_lines = sorted(lines, key=lambda ln: (round(ln.bbox[1] / 2.0), ln.bbox[0]))
    parts: list[str] = []
    for ln in sorted_lines:
        txt = "".join(s.text for s in sorted(ln.spans, key=lambda s: s.bbox[0])).strip()
        if txt:
            parts.append(txt)
    return " ".join(parts)


class LayoutAnalyzer:
    """Classifies extracted page content into tables, callout boxes, diagrams, rules, and text blocks."""

    def __init__(
        self,
        table_overrides_path: Path | None = None,
        max_diagram_primitives: int = 200,
    ) -> None:
        self.max_diagram_primitives = max(1, int(max_diagram_primitives))
        self.table_overrides: dict[str, Any] = {}
        if table_overrides_path is not None and table_overrides_path.exists():
            with table_overrides_path.open("r", encoding="utf-8") as fh:
                self.table_overrides = json.load(fh) or {}

    def analyze(self, raw_page: RawPDFPageData, extracted: ExtractedPage) -> PageLayout:
        all_spans: list[TextSpan] = [
            sp for blk in extracted.blocks for ln in blk.lines for sp in ln.spans
        ]

        # 1. Detect tables (override first if configured for this page, otherwise PyMuPDF tables)
        tables = self._build_tables(raw_page, all_spans)
        table_bboxes = [t.bbox for t in tables]

        # 2. Detect callout boxes, banners, figure cards, heading bars, and horizontal rules
        callouts, rules, figure_cards, heading_bar_bboxes, leftover_drawings = self._detect_boxes_and_rules(
            raw_page, table_bboxes
        )

        # 3. Assign non-table text blocks into figure cards, callout boxes, header/footer, or body blocks
        consumed_span_ids: set[int] = set()
        for tbl in tables:
            for cell in tbl.cells:
                for sp in cell.spans:
                    consumed_span_ids.add(id(sp))

        # 3a. Extract vector figure card diagrams FIRST and mark all enclosed spans as consumed
        card_diagrams = self._extract_vector_diagrams(
            figure_cards, all_spans, consumed_span_ids
        )

        remaining_blocks: list[TextBlock] = []
        for blk in extracted.blocks:
            # Keep only lines/spans not already owned by a table cell
            kept_lines: list[TextLine] = []
            for ln in blk.lines:
                kept_spans = [sp for sp in ln.spans if id(sp) not in consumed_span_ids]
                if kept_spans and "".join(s.text for s in kept_spans).strip():
                    kept_lines.append(
                        TextLine(
                            bbox=_union_bbox([s.bbox for s in kept_spans]),
                            spans=kept_spans,
                        )
                    )
            if not kept_lines:
                continue
            new_blk = TextBlock(
                block_id=blk.block_id,
                bbox=_union_bbox([ln.bbox for ln in kept_lines]),
                lines=kept_lines,
                role=blk.role,
                contains_math=blk.contains_math,
            )
            remaining_blocks.append(new_blk)

        # Place blocks inside callout boxes, running headers, or footers
        header_blocks: list[TextBlock] = []
        body_blocks: list[TextBlock] = []
        footer_blocks: list[TextBlock] = []
        for blk in remaining_blocks:
            cx, cy = _rect_center(blk.bbox)
            placed_in_callout = False
            for cbox in callouts:
                if _point_in_rect(cx, cy, cbox.bbox, pad=2.0):
                    blk.role = "callout_body"
                    cbox.blocks.append(blk)
                    placed_in_callout = True
                    break
            if placed_in_callout:
                continue

            # Detect top running header (y0 < 30 pt, e.g., Pages 2–24 running header bar)
            if blk.bbox[1] < 30.0 and blk.max_font_size <= 9.5:
                header_blocks.extend(self._split_margin_bar_block(blk, role="header"))
            # Detect footer region (bottom ~7% of page)
            elif blk.bbox[1] >= raw_page.height_pt * 0.93:
                footer_blocks.extend(self._split_margin_bar_block(blk, role="footer"))
            else:
                body_blocks.append(blk)

        # Keep only callout boxes that actually contain text blocks; sort inner blocks
        active_callouts: list[CalloutBox] = []
        for cbox in callouts:
            if cbox.blocks:
                cbox.blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
                active_callouts.append(cbox)

        # Split bold numbered colon heading lines from following non-bold body lines inside the same PDF block
        body_blocks = self._split_bold_numbered_headings(body_blocks)

        # Merge split bullet markers and split continuation lines of the same paragraph
        body_blocks = self._merge_continuation_blocks(body_blocks)

        # Classify semantic roles for body blocks
        self._classify_block_roles(body_blocks, raw_page)

        # Flag heading blocks that sit inside a section heading background bar (accent bar)
        for blk in body_blocks:
            if blk.role == "heading":
                cx, cy = _rect_center(blk.bbox)
                blk.has_left_accent = any(
                    _point_in_rect(cx, cy, hb, pad=2.5) for hb in heading_bar_bboxes
                )

        # 4. Detect remaining diagrams from leftover drawings + embedded images outside tables/callouts/cards
        excluded_rects = (
            table_bboxes
            + [c.bbox for c in active_callouts]
            + [b.bbox for b in body_blocks]
            + [cd.bbox for cd in card_diagrams]
        )
        other_diagrams = self._detect_diagrams(
            raw_page,
            leftover_drawings,
            table_bboxes + [cd.bbox for cd in card_diagrams],
            [c.bbox for c in active_callouts],
            excluded_rects,
        )
        diagrams = card_diagrams + other_diagrams
        diagrams.sort(key=lambda d: (d.bbox[1], d.bbox[0]))
        for d_idx, d in enumerate(diagrams):
            d.diagram_id = d_idx

        # If a diagram covers text blocks (e.g. diagram node labels inside an un-reconstructed diagram),
        # keep text blocks unless the diagram is marked NOT YET HANDWRITTEN (which preserves the raster).
        if diagrams:
            raster_diag_rects = [d.bbox for d in diagrams if not d.reconstructible]
            if raster_diag_rects:
                filtered_body: list[TextBlock] = []
                for blk in body_blocks:
                    cx, cy = _rect_center(blk.bbox)
                    if any(_point_in_rect(cx, cy, dr, pad=0.0) for dr in raster_diag_rects):
                        continue
                    filtered_body.append(blk)
                body_blocks = filtered_body

        return PageLayout(
            page_number=raw_page.page_number,
            width_pt=raw_page.width_pt,
            height_pt=raw_page.height_pt,
            tables=tables,
            callouts=active_callouts,
            diagrams=diagrams,
            rules=rules,
            header_blocks=header_blocks,
            blocks=body_blocks,
            footer_blocks=footer_blocks,
        )

    def _build_tables(self, raw_page: RawPDFPageData, all_spans: list[TextSpan]) -> list[TableRegion]:
        page_key = str(raw_page.page_number)
        if page_key in self.table_overrides:
            return self._load_override_tables(self.table_overrides[page_key], raw_page)

        claimed_span_ids: set[int] = set()
        tables: list[TableRegion] = []
        for raw_tbl in raw_page.raw_tables:
            raw_bbox: BBox = tuple(raw_tbl["bbox"])  # type: ignore[assignment]
            num_rows = int(raw_tbl["row_count"])
            num_cols = int(raw_tbl["col_count"])
            if num_rows == 0 or num_cols == 0:
                continue

            raw_cells: list[TableCell] = []
            orig_x_map: dict[int, tuple[float, float]] = {}

            for row_cells in raw_tbl["rows"]:
                for rc in row_cells:
                    cb: BBox = tuple(rc["bbox"])  # type: ignore[assignment]

                    # Find exact spans whose centers fall inside this cell
                    cell_spans: list[TextSpan] = []
                    for sp in all_spans:
                        if id(sp) in claimed_span_ids:
                            continue
                        cx, cy = _rect_center(sp.bbox)
                        if _point_in_rect(cx, cy, cb, pad=1.5):
                            cell_spans.append(sp)
                            claimed_span_ids.add(id(sp))

                    text, is_bold = self._reconstruct_cell_text_and_bold(cell_spans, rc["text"])

                    cell = TableCell(
                        row=int(rc["row"]),
                        col=int(rc["col"]),
                        bbox=cb,
                        text=text,
                        spans=cell_spans,
                        is_header=False,
                        is_bold=is_bold,
                    )
                    raw_cells.append(cell)
                    orig_x_map[id(cell)] = (cb[0], cb[2])

            # Detect clean side-by-side table splits separated by an empty column with no spanning drawings
            col_groups = self._split_side_by_side_col_groups(
                raw_cells, num_cols, raw_bbox, raw_page.drawings
            )

            for group_cols, x_bound_min, x_bound_max in col_groups:
                col_set = set(group_cols)
                g_cells = [c for c in raw_cells if c.col in col_set]
                if not g_cells:
                    continue

                base_col_remap = {old_c: new_c for new_c, old_c in enumerate(group_cols)}
                for cell in g_cells:
                    cell.col = base_col_remap[cell.col]
                sub_num_cols = len(group_cols)

                sub_bbox = _union_bbox([c.bbox for c in g_cells])
                sub_col_xs: set[float] = set()
                sub_row_ys: set[float] = set()
                for c in g_cells:
                    sub_col_xs.add(round(c.bbox[0], 2))
                    sub_col_xs.add(round(c.bbox[2], 2))
                    sub_row_ys.add(round(c.bbox[1], 2))
                    sub_row_ys.add(round(c.bbox[3], 2))

                # Snap outer bbox to surrounding table border/fill drawings inside y-band & gutter bounds
                snapped_bbox = self._snap_table_bbox_to_drawings(
                    sub_bbox, raw_page.drawings, x_bound_min, x_bound_max
                )

                # Expand outer edge cell bboxes slightly to match snapped outer borders and capture any
                # unclaimed edge spans (without duplicating spans across tables).
                snapped_row_edges = self._dedupe_edges(sorted(sub_row_ys))
                if snapped_row_edges:
                    snapped_row_edges[0] = min(snapped_row_edges[0], snapped_bbox[1])
                    snapped_row_edges[-1] = max(snapped_row_edges[-1], snapped_bbox[3])
                snapped_bbox = (
                    min(snapped_bbox[0], sub_bbox[0]),
                    min(snapped_bbox[1], sub_bbox[1]),
                    max(snapped_bbox[2], sub_bbox[2]),
                    max(snapped_bbox[3], sub_bbox[3]),
                )

                # Prune completely empty columns independently on each table (preserves Page 16 9->7 pruning)
                non_empty_cols = [
                    c for c in range(sub_num_cols)
                    if any(cell.col == c and cell.text.strip() for cell in g_cells)
                ]
                if 0 < len(non_empty_cols) < sub_num_cols:
                    col_remap = {old_c: new_c for new_c, old_c in enumerate(non_empty_cols)}
                    pruned_edges: list[float] = [snapped_bbox[0]]
                    for old_c in non_empty_cols[1:]:
                        c_cells = [cell for cell in g_cells if cell.col == old_c]
                        pruned_edges.append(min(cell.bbox[0] for cell in c_cells))
                    pruned_edges.append(snapped_bbox[2])

                    new_cells: list[TableCell] = []
                    for cell in g_cells:
                        if cell.col not in col_remap:
                            continue
                        cell.col = col_remap[cell.col]
                        new_cells.append(cell)
                    g_cells = new_cells
                    sub_num_cols = len(non_empty_cols)
                    col_edges = self._dedupe_edges(pruned_edges)
                else:
                    col_edges = self._dedupe_edges(sorted(sub_col_xs))
                    if col_edges:
                        col_edges[0] = snapped_bbox[0]
                        col_edges[-1] = snapped_bbox[2]

                # Ensure outer col_edges & row_edges strictly match snapped_bbox
                if col_edges:
                    col_edges[0] = snapped_bbox[0]
                    col_edges[-1] = snapped_bbox[2]
                row_edges = self._dedupe_edges(sorted(sub_row_ys))
                if row_edges:
                    row_edges[0] = snapped_bbox[1]
                    row_edges[-1] = snapped_bbox[3]

                # Compute true col_span from preserved orig_x1 against finalized col_edges,
                # snap cell bboxes to edges, capture any unclaimed edge spans, and detect right alignment.
                for cell in g_cells:
                    _, orig_x1 = orig_x_map[id(cell)]
                    if len(col_edges) == sub_num_cols + 1:
                        end_col = max(
                            (
                                ci
                                for ci in range(cell.col + 1, sub_num_cols + 1)
                                if col_edges[ci] <= orig_x1 + 3.5
                            ),
                            default=cell.col + 1,
                        )
                        cell.col_span = max(1, end_col - cell.col)
                        cx0 = col_edges[cell.col]
                        cx1 = col_edges[min(sub_num_cols, cell.col + cell.col_span)]
                    else:
                        cell.col_span = 1
                        cx0, cx1 = cell.bbox[0], cell.bbox[2]

                    cy0 = cell.bbox[1]
                    cy1 = cell.bbox[3]
                    if cell.row == 0:
                        cy0 = snapped_bbox[1]
                    if cell.row == num_rows - 1:
                        cy1 = snapped_bbox[3]
                    cell.bbox = (cx0, cy0, cx1, cy1)

                    # Re-check unclaimed spans inside expanded outer cell bounds
                    if cell.col == 0 or cell.col + cell.col_span >= sub_num_cols or cell.row in (0, num_rows - 1):
                        extra_spans: list[TextSpan] = []
                        for sp in all_spans:
                            if id(sp) in claimed_span_ids:
                                continue
                            scx, scy = _rect_center(sp.bbox)
                            if _point_in_rect(scx, scy, cell.bbox, pad=1.0):
                                extra_spans.append(sp)
                                claimed_span_ids.add(id(sp))
                        if extra_spans:
                            cell.spans.extend(extra_spans)
                            cell.text, cell.is_bold = self._reconstruct_cell_text_and_bold(
                                cell.spans, cell.text
                            )

                    # Detect right alignment on spanned cells
                    if cell.col_span > 1 and cell.spans:
                        right_margin = cell.bbox[2] - max(s.bbox[2] for s in cell.spans)
                        left_margin = min(s.bbox[0] for s in cell.spans) - cell.bbox[0]
                        if left_margin > 25.0 and right_margin < 0.35 * left_margin:
                            cell.align = "right"

                # Determine if row 0 is a header row (all non-empty cells bold, and table has >= 3 rows)
                row0_cells = [c for c in g_cells if c.row == 0 and c.text.strip()]
                has_header = num_rows >= 3 and bool(row0_cells) and all(c.is_bold for c in row0_cells)
                if has_header:
                    for c in row0_cells:
                        c.is_header = True

                tables.append(
                    TableRegion(
                        table_id=len(tables),
                        bbox=snapped_bbox,
                        num_rows=num_rows,
                        num_cols=sub_num_cols,
                        col_edges=col_edges,
                        row_edges=row_edges,
                        cells=g_cells,
                        has_header_row=has_header,
                        source="auto",
                    )
                )

        if not raw_page.raw_tables:
            tables = self._detect_closed_grid_tables(raw_page, all_spans, claimed_span_ids)
            tables.sort(key=lambda t: (t.bbox[1], t.bbox[0]))
            for idx, tbl in enumerate(tables):
                tbl.table_id = idx
            return tables

        tables.sort(key=lambda t: (t.bbox[1], t.bbox[0]))
        for idx, tbl in enumerate(tables):
            tbl.table_id = idx
        return tables

    def _detect_closed_grid_tables(
        self,
        raw_page: RawPDFPageData,
        all_spans: list[TextSpan],
        claimed_span_ids: set[int],
    ) -> list[TableRegion]:
        """Conservative fallback for closed multi-column grid tables missed by PyMuPDF find_tables()."""
        h_segs: list[tuple[float, float, float]] = []  # (x0, x1, y_mid)
        v_segs: list[tuple[float, float, float]] = []  # (y0, y1, x_mid)
        for d in raw_page.drawings:
            r = d.get("rect")
            if r is None or d.get("color") is None:
                continue
            w = float(r.x1 - r.x0)
            h = float(r.y1 - r.y0)
            if h < 2.0 and w >= 20.0:
                h_segs.append((float(r.x0), float(r.x1), float((r.y0 + r.y1) * 0.5)))
            elif w < 2.0 and h >= 10.0:
                v_segs.append((float(r.y0), float(r.y1), float((r.x0 + r.x1) * 0.5)))

        if not h_segs or not v_segs:
            return []

        # Build connected components across touching/intersecting H and V segments
        tol = 2.0
        n_h = len(h_segs)
        total_n = n_h + len(v_segs)
        parent = list(range(total_n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(n_h):
            x0a, x1a, ya = h_segs[i]
            for j in range(i + 1, n_h):
                x0b, x1b, yb = h_segs[j]
                if abs(ya - yb) <= tol and not (x1a + tol < x0b or x1b + tol < x0a):
                    union(i, j)
            for k, (y0v, y1v, xv) in enumerate(v_segs):
                if (x0a - tol <= xv <= x1a + tol) and (y0v - tol <= ya <= y1v + tol):
                    union(i, n_h + k)

        for k1 in range(len(v_segs)):
            y0a, y1a, xa = v_segs[k1]
            for k2 in range(k1 + 1, len(v_segs)):
                y0b, y1b, xb = v_segs[k2]
                if abs(xa - xb) <= tol and not (y1a + tol < y0b or y1b + tol < y0a):
                    union(n_h + k1, n_h + k2)

        comps: dict[int, tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]] = {}
        for i, seg in enumerate(h_segs):
            comps.setdefault(find(i), ([], []))[0].append(seg)
        for k, seg in enumerate(v_segs):
            comps.setdefault(find(n_h + k), ([], []))[1].append(seg)

        def _cluster_positions(vals: list[float], cluster_tol: float = 1.5) -> list[float]:
            if not vals:
                return []
            ordered = sorted(vals)
            clusters: list[list[float]] = [[ordered[0]]]
            for v in ordered[1:]:
                if v - clusters[-1][-1] <= cluster_tol:
                    clusters[-1].append(v)
                else:
                    clusters.append([v])
            return [sum(c) / len(c) for c in clusters]

        def _interval_coverage(intervals: list[tuple[float, float]], lo: float, hi: float) -> float:
            span = hi - lo
            if span <= 0.0:
                return 0.0
            clipped = sorted(
                (max(lo, a), min(hi, b))
                for a, b in intervals
                if b > lo and a < hi
            )
            if not clipped:
                return 0.0
            covered = 0.0
            cur_a, cur_b = clipped[0]
            for a, b in clipped[1:]:
                if a <= cur_b + 1.5:
                    cur_b = max(cur_b, b)
                else:
                    covered += cur_b - cur_a
                    cur_a, cur_b = a, b
            covered += cur_b - cur_a
            return covered / span

        tables: list[TableRegion] = []
        for comp_h, comp_v in comps.values():
            if not comp_h or not comp_v:
                continue
            row_edges = _cluster_positions([s[2] for s in comp_h], cluster_tol=1.5)
            col_edges = _cluster_positions([s[2] for s in comp_v], cluster_tol=1.5)
            if len(row_edges) < 3 or len(col_edges) < 4:
                continue

            x_min, x_max = col_edges[0], col_edges[-1]
            y_min, y_max = row_edges[0], row_edges[-1]

            def _h_cov(y_pos: float) -> float:
                ivs = [(a, b) for a, b, y in comp_h if abs(y - y_pos) <= 1.5]
                return _interval_coverage(ivs, x_min, x_max)

            def _v_cov(x_pos: float) -> float:
                ivs = [(a, b) for a, b, x in comp_v if abs(x - x_pos) <= 1.5]
                return _interval_coverage(ivs, y_min, y_max)

            # Outer boundary coverage >= 85% on all 4 edges
            if _h_cov(y_min) < 0.85 or _h_cov(y_max) < 0.85:
                continue
            if _v_cov(x_min) < 0.85 or _v_cov(x_max) < 0.85:
                continue
            # Require real internal row and column dividers across the grid
            if any(_h_cov(ry) < 0.80 for ry in row_edges[1:-1]):
                continue
            if any(_v_cov(cx) < 0.80 for cx in col_edges[1:-1]):
                continue

            num_rows = len(row_edges) - 1
            num_cols = len(col_edges) - 1
            tbl_bbox: BBox = (x_min, y_min, x_max, y_max)

            # Detect dark header fill in row 0
            r0_y0, r0_y1 = row_edges[0], row_edges[1]
            dark_r0_intervals: list[tuple[float, float]] = []
            for d in raw_page.drawings:
                r = d.get("rect")
                fill = d.get("fill")
                if r is None or fill is None or len(fill) < 3:
                    continue
                if (fill[0] + fill[1] + fill[2]) < 1.2:
                    cy_f = 0.5 * (float(r.y0) + float(r.y1))
                    if r0_y0 - 1.5 <= cy_f <= r0_y1 + 1.5 and r.x1 > x_min and r.x0 < x_max:
                        dark_r0_intervals.append((float(r.x0), float(r.x1)))
            has_dark_header = _interval_coverage(dark_r0_intervals, x_min, x_max) >= 0.50

            cells: list[TableCell] = []
            for r_idx in range(num_rows):
                for c_idx in range(num_cols):
                    cb: BBox = (
                        col_edges[c_idx],
                        row_edges[r_idx],
                        col_edges[c_idx + 1],
                        row_edges[r_idx + 1],
                    )
                    cell_spans: list[TextSpan] = []
                    for sp in all_spans:
                        if id(sp) in claimed_span_ids:
                            continue
                        scx, scy = _rect_center(sp.bbox)
                        if _point_in_rect(scx, scy, cb, pad=1.5):
                            cell_spans.append(sp)
                            claimed_span_ids.add(id(sp))
                    text, is_bold = self._reconstruct_cell_text_and_bold(cell_spans, "")
                    is_hdr = has_dark_header and r_idx == 0
                    cells.append(
                        TableCell(
                            row=r_idx,
                            col=c_idx,
                            bbox=cb,
                            text=text,
                            spans=cell_spans,
                            is_header=is_hdr,
                            is_bold=(is_bold or is_hdr),
                        )
                    )

            tables.append(
                TableRegion(
                    table_id=len(tables),
                    bbox=tbl_bbox,
                    num_rows=num_rows,
                    num_cols=num_cols,
                    col_edges=col_edges,
                    row_edges=row_edges,
                    cells=cells,
                    has_header_row=has_dark_header,
                    source="auto_grid",
                )
            )

        return tables

    @staticmethod
    def _reconstruct_cell_text_and_bold(
        cell_spans: list[TextSpan], fallback_text: str
    ) -> tuple[str, bool]:
        if cell_spans:
            cell_spans.sort(key=lambda s: (round(s.bbox[1] / 3.0), s.bbox[0]))
            grouped_lines: list[TextLine] = []
            for sp in cell_spans:
                if not grouped_lines or abs(sp.bbox[1] - grouped_lines[-1].bbox[1]) > 4.5:
                    grouped_lines.append(TextLine(bbox=sp.bbox, spans=[sp]))
                else:
                    grouped_lines[-1].spans.append(sp)
                    grouped_lines[-1].bbox = _union_bbox([grouped_lines[-1].bbox, sp.bbox])
            text = _merge_lines_to_cell_text(grouped_lines)
            bold_chars = sum(len(s.text.strip()) for s in cell_spans if s.is_bold)
            total_chars = sum(len(s.text.strip()) for s in cell_spans)
            is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.65
            return text, is_bold
        return " ".join(fallback_text.split()), False

    @staticmethod
    def _split_side_by_side_col_groups(
        cells: list[TableCell],
        num_cols: int,
        table_bbox: BBox,
        drawings: list[dict[str, Any]],
    ) -> list[tuple[list[int], float | None, float | None]]:
        """Detect empty separator columns where no drawing spans across the gutter."""
        if num_cols < 3:
            return [(list(range(num_cols)), None, None)]

        non_empty_by_col = [
            any(c.col == ci and c.text.strip() for c in cells) for ci in range(num_cols)
        ]
        y_min = table_bbox[1] - 14.0
        y_max = table_bbox[3] + 14.0

        split_points: list[tuple[int, float]] = []  # (empty_col_idx, gutter_mid_x)
        for c in range(1, num_cols - 1):
            if non_empty_by_col[c]:
                continue
            has_left = any(non_empty_by_col[j] for j in range(c))
            has_right = any(non_empty_by_col[j] for j in range(c + 1, num_cols))
            if not (has_left and has_right):
                continue

            left_cells = [cell for cell in cells if cell.col < c]
            right_cells = [cell for cell in cells if cell.col > c]
            if not left_cells or not right_cells:
                continue
            left_max_x = max(cell.bbox[2] for cell in left_cells)
            right_min_x = min(cell.bbox[0] for cell in right_cells)
            if right_min_x - left_max_x < 2.5:
                continue

            gap_lo = left_max_x + 1.0
            gap_hi = right_min_x - 1.0
            has_spanning_drawing = False
            for d in drawings:
                r = d.get("rect")
                if r is None:
                    continue
                if r.y0 >= y_min and r.y1 <= y_max:
                    if r.x0 <= gap_lo and r.x1 >= gap_hi:
                        has_spanning_drawing = True
                        break
            if not has_spanning_drawing:
                split_points.append((c, 0.5 * (left_max_x + right_min_x)))

        if not split_points:
            return [(list(range(num_cols)), None, None)]

        groups: list[tuple[list[int], float | None, float | None]] = []
        col_start = 0
        x_lo: float | None = None
        for sep_col, mid_x in split_points:
            cols = list(range(col_start, sep_col))
            if cols:
                groups.append((cols, x_lo, mid_x))
            col_start = sep_col + 1
            x_lo = mid_x
        tail_cols = list(range(col_start, num_cols))
        if tail_cols:
            groups.append((tail_cols, x_lo, None))
        return groups

    @staticmethod
    def _snap_table_bbox_to_drawings(
        sub_bbox: BBox,
        drawings: list[dict[str, Any]],
        x_bound_min: float | None,
        x_bound_max: float | None,
    ) -> BBox:
        """Expand table bbox to enclose its surrounding grid border/fill drawings cleanly."""
        bx0, by0, bx1, by1 = sub_bbox
        y_lo = by0 - 14.0
        y_hi = by1 + 14.0
        pad_x = 14.0
        matched: list[BBox] = [sub_bbox]
        for d in drawings:
            r = d.get("rect")
            if r is None:
                continue
            dx0, dy0, dx1, dy1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
            if dy0 < y_lo or dy1 > y_hi:
                continue
            if x_bound_min is not None and dx0 < x_bound_min:
                continue
            if x_bound_max is not None and dx1 > x_bound_max:
                continue
            if dx1 < bx0 - pad_x or dx0 > bx1 + pad_x:
                continue
            matched.append((dx0, dy0, dx1, dy1))
        return _union_bbox(matched)

    @staticmethod
    def _load_override_tables(entries: list[dict[str, Any]], raw_page: RawPDFPageData) -> list[TableRegion]:
        tables: list[TableRegion] = []
        for idx, entry in enumerate(entries):
            bbox = tuple(float(v) for v in entry["bbox"])  # type: ignore[assignment]
            rows_data: list[list[str]] = entry["rows"]
            num_rows = len(rows_data)
            num_cols = max((len(r) for r in rows_data), default=0)
            col_ratios = entry.get("col_ratios") or [1.0 / max(1, num_cols)] * num_cols
            total_w = bbox[2] - bbox[0]
            col_edges = [bbox[0]]
            acc = bbox[0]
            for ratio in col_ratios:
                acc += total_w * float(ratio)
                col_edges.append(acc)
            row_h = (bbox[3] - bbox[1]) / max(1, num_rows)
            row_edges = [bbox[1] + i * row_h for i in range(num_rows + 1)]
            has_header = bool(entry.get("has_header_row", True))

            cells: list[TableCell] = []
            for r_i, r_vals in enumerate(rows_data):
                for c_i, val in enumerate(r_vals):
                    cb = (col_edges[c_i], row_edges[r_i], col_edges[c_i + 1], row_edges[r_i + 1])
                    is_hdr = has_header and r_i == 0
                    cells.append(
                        TableCell(
                            row=r_i,
                            col=c_i,
                            bbox=cb,
                            text=str(val),
                            spans=[],
                            is_header=is_hdr,
                            is_bold=is_hdr,
                        )
                    )
            tables.append(
                TableRegion(
                    table_id=idx,
                    bbox=bbox,
                    num_rows=num_rows,
                    num_cols=num_cols,
                    col_edges=col_edges,
                    row_edges=row_edges,
                    cells=cells,
                    has_header_row=has_header,
                    source="override",
                )
            )
        return tables

    @staticmethod
    def _dedupe_edges(vals: list[float], tol: float = 2.0) -> list[float]:
        if not vals:
            return []
        out = [vals[0]]
        for v in vals[1:]:
            if v - out[-1] > tol:
                out.append(v)
        return out

    def _detect_boxes_and_rules(
        self, raw_page: RawPDFPageData, table_bboxes: list[BBox]
    ) -> tuple[
        list[CalloutBox],
        list[HorizontalRule],
        list[tuple[BBox, list[dict[str, Any]]]],
        list[BBox],
        list[dict[str, Any]],
    ]:
        callouts: list[CalloutBox] = []
        rules: list[HorizontalRule] = []
        figure_cards: list[tuple[BBox, list[dict[str, Any]]]] = []
        heading_bar_bboxes: list[BBox] = []
        leftover: list[dict[str, Any]] = []

        # Pass 0: collect candidate vector figure cards (white-filled or stroked frames) enclosing >= 4 inner drawings
        card_candidates: list[BBox] = []
        card_skip_indices: set[int] = set()
        for idx, d in enumerate(raw_page.drawings):
            if idx in card_skip_indices:
                continue
            r = d.get("rect")
            if r is None:
                continue
            bbox: BBox = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            if any(_rect_intersects(bbox, tb, pad=2.5) for tb in table_bboxes):
                continue
            d_fill = d.get("fill")
            d_color = d.get("color")
            d_tags = [it[0] for it in d.get("items", [])]
            is_white_bg_card = _is_white_fill(d_fill) and d_color is None
            is_stroked_rect_card = (
                d_color is not None
                and (d_fill is None or _is_white_fill(d_fill))
                and d_tags == ["re"]
            )
            if w >= raw_page.width_pt * 0.55 and h >= 60.0 and (is_white_bg_card or is_stroked_rect_card):
                # Count strictly inner drawings (excluding this card and its identical-bbox outer border)
                inner_list: list[dict[str, Any]] = []
                for j, d2 in enumerate(raw_page.drawings):
                    if j == idx:
                        continue
                    r2 = d2.get("rect")
                    if r2 is None:
                        continue
                    b2: BBox = (float(r2.x0), float(r2.y0), float(r2.x1), float(r2.y1))
                    same_frame = (
                        abs(b2[0] - bbox[0]) <= 2.5
                        and abs(b2[1] - bbox[1]) <= 2.5
                        and abs(b2[2] - bbox[2]) <= 2.5
                        and abs(b2[3] - bbox[3]) <= 2.5
                    )
                    if same_frame:
                        continue
                    cx, cy = _rect_center(b2)
                    if _point_in_rect(cx, cy, bbox, pad=0.5):
                        inner_list.append(d2)
                if len(inner_list) >= 4:
                    card_candidates.append(bbox)
                    card_skip_indices.add(idx)
                    inner_drawings_final: list[dict[str, Any]] = []
                    for j, d2 in enumerate(raw_page.drawings):
                        if j == idx:
                            continue
                        r2 = d2.get("rect")
                        if r2 is None:
                            continue
                        b2 = (float(r2.x0), float(r2.y0), float(r2.x1), float(r2.y1))
                        same_frame = (
                            abs(b2[0] - bbox[0]) <= 2.5
                            and abs(b2[1] - bbox[1]) <= 2.5
                            and abs(b2[2] - bbox[2]) <= 2.5
                            and abs(b2[3] - bbox[3]) <= 2.5
                        )
                        if same_frame:
                            card_skip_indices.add(j)
                            continue
                        cx, cy = _rect_center(b2)
                        if _point_in_rect(cx, cy, bbox, pad=0.5):
                            card_skip_indices.add(j)
                            inner_drawings_final.append(d2)
                    figure_cards.append((bbox, inner_drawings_final))

        # Pre-scan companion left-accent border drawings (WeasyPrint emits a 12-item filled path in accent color)
        accent_box_keys: set[tuple[int, int, int, int]] = set()
        for idx, d in enumerate(raw_page.drawings):
            if idx in card_skip_indices:
                continue
            r = d.get("rect")
            fill = d.get("fill")
            if r is None or fill is None or len(fill) < 3:
                continue
            if len(d.get("items", [])) == 12:
                is_dark = (fill[0] + fill[1] + fill[2]) < 1.2
                is_vivid = (max(fill) - min(fill)) > 0.25
                if is_dark or is_vivid:
                    accent_box_keys.add((round(r.x0), round(r.y0), round(r.x1), round(r.y1)))

        seen_box_keys: set[tuple[int, int, int, int]] = set()
        seen_rule_ys: list[float] = []

        for idx, d in enumerate(raw_page.drawings):
            if idx in card_skip_indices:
                continue
            r = d.get("rect")
            if r is None:
                continue
            bbox = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            fill = d.get("fill")

            # Ignore drawings inside or bordering detected tables
            if any(_rect_intersects(bbox, tb, pad=2.5) for tb in table_bboxes):
                continue

            # Ignore tiny inline code pill fills (height < 14 pt and narrow)
            if fill is not None and d.get("color") is None and h < 14.0 and w < 220.0:
                continue

            # Detect wide horizontal divider rule (or header bottom bar)
            if w >= raw_page.width_pt * 0.65 and h <= 3.5:
                if not any(abs(bbox[1] - sy) < 3.0 for sy in seen_rule_ys):
                    rules.append(HorizontalRule(bbox=bbox, thickness=max(1.0, h)))
                    seen_rule_ys.append(bbox[1])
                continue

            # Detect WeasyPrint header container bottom-border trick: wide rect starting near top margin with 2 path items
            if w >= raw_page.width_pt * 0.70 and bbox[1] <= 50.0 and h >= 50.0 and h <= 90.0 and len(d.get("items", [])) <= 3 and fill is None:
                rule_y = bbox[3]
                if not any(abs(rule_y - sy) < 3.0 for sy in seen_rule_ys):
                    rules.append(HorizontalRule(bbox=(bbox[0], rule_y, bbox[2], rule_y), thickness=2.0))
                    seen_rule_ys.append(rule_y)
                continue

            # Detect section heading background bar (wide, ~14..22.5pt tall) + its companion left accent bar
            if w >= raw_page.width_pt * 0.70 and 14.0 <= h <= 22.5 and fill is not None:
                if len(fill) >= 3 and min(fill[:3]) > 0.90:
                    heading_bar_bboxes.append(bbox)
                continue

            # Detect dark title/part banners (e.g. Page 24 h=27.7pt, Page 20 PART E h=45.0pt)
            if (
                w >= raw_page.width_pt * 0.70
                and fill is not None
                and len(fill) >= 3
                and (fill[0] + fill[1] + fill[2]) < 1.2
            ):
                if 22.5 <= h <= 60.0:
                    key = (round(bbox[0]), round(bbox[1]), round(bbox[2]), round(bbox[3]))
                    if key not in seen_box_keys:
                        seen_box_keys.add(key)
                        callouts.append(
                            CalloutBox(
                                box_id=len(callouts),
                                bbox=bbox,
                                blocks=[],
                                has_left_accent=False,
                                is_banner=True,
                            )
                        )
                # Larger dark hero cover header (e.g. Page 1 h=70.6pt) is skipped so eyebrow/title/subtitle stay intact
                continue

            # Detect wide callout box panel (tinted fill or plain stroked rectangular text box)
            d_tags = [it[0] for it in d.get("items", [])]
            is_tinted_callout = fill is not None and not _is_white_fill(fill)
            is_stroked_callout = (
                d.get("color") is not None
                and (fill is None or _is_white_fill(fill))
                and d_tags == ["re"]
                and h <= 200.0
            )
            if w >= raw_page.width_pt * 0.70 and 23.0 <= h <= 360.0 and (is_tinted_callout or is_stroked_callout):
                key = (round(bbox[0]), round(bbox[1]), round(bbox[2]), round(bbox[3]))
                if key not in seen_box_keys:
                    seen_box_keys.add(key)
                    callouts.append(
                        CalloutBox(
                            box_id=len(callouts),
                            bbox=bbox,
                            blocks=[],
                            has_left_accent=(key in accent_box_keys),
                            is_banner=False,
                        )
                    )
                continue

            leftover.append(d)

        return callouts, rules, figure_cards, heading_bar_bboxes, leftover

    def _extract_vector_diagrams(
        self,
        figure_cards: list[tuple[BBox, list[dict[str, Any]]]],
        all_spans: list[TextSpan],
        consumed_span_ids: set[int],
    ) -> list[DiagramRegion]:
        """Extract pure vector figure cards (edges, curves, circles, weight pills, labels) as HANDWRITTEN diagrams."""
        diagrams: list[DiagramRegion] = []
        for card_bbox, inner_drawings in figure_cards:
            card_x0, card_y0, card_x1, card_y1 = card_bbox
            primitives: list[DiagramPrimitive] = [
                DiagramPrimitive(
                    kind="rect",
                    bbox=card_bbox,
                    stroke_width=1.2,
                    fill_white=False,
                )
            ]

            boxed_label_rects: list[BBox] = []

            for d in inner_drawings:
                r = d.get("rect")
                if r is None:
                    continue
                rb: BBox = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
                w = rb[2] - rb[0]
                h = rb[3] - rb[1]
                fill = d.get("fill")
                color = d.get("color")
                lw = float(d.get("width") or 1.2)
                dashes_raw = str(d.get("dashes") or "").strip()
                is_dashed = bool(dashes_raw) and dashes_raw != "[] 0"
                items = d.get("items", [])
                tags = [it[0] for it in items]

                # 1. Closed 4-curve circle/ellipse (node)
                is_four_curves = len(items) == 4 and all(t == "c" for t in tags)
                if is_four_curves:
                    p_start = items[0][1]
                    p_end = items[-1][4]
                    is_closed = bool(d.get("closePath")) or (
                        abs(p_start.x - p_end.x) < 1.5 and abs(p_start.y - p_end.y) < 1.5
                    )
                    if is_closed:
                        is_hl = _is_chromatic_color(fill) or _is_chromatic_color(color)
                        primitives.append(
                            DiagramPrimitive(
                                kind="circle",
                                bbox=rb,
                                stroke_width=lw,
                                fill_white=True,
                                highlighted=is_hl,
                            )
                        )
                        boxed_label_rects.append(rb)
                        continue

                # 2. Single straight line segment (MUST run BEFORE rounded-box check because
                # WeasyPrint SVG <line> inherits fill=(0,0,0)!)
                if len(items) == 1 and tags[0] == "l":
                    p1, p2 = items[0][1], items[0][2]
                    is_hl = _is_chromatic_color(color) or lw >= 1.9
                    primitives.append(
                        DiagramPrimitive(
                            kind="line",
                            points=[(float(p1.x), float(p1.y)), (float(p2.x), float(p2.y))],
                            bbox=rb,
                            dashed=is_dashed,
                            stroke_width=lw,
                            highlighted=is_hl,
                        )
                    )
                    continue

                # 3. Open cubic Bézier curve (e.g. curved A->T edge)
                if tags and all(t == "c" for t in tags):
                    pts: list[tuple[float, float]] = []
                    for c_idx, op in enumerate(items):
                        seg_pts = _sample_cubic_bezier(
                            (op[1].x, op[1].y),
                            (op[2].x, op[2].y),
                            (op[3].x, op[3].y),
                            (op[4].x, op[4].y),
                            steps=24,
                        )
                        if c_idx > 0:
                            seg_pts = seg_pts[1:]
                        pts.extend(seg_pts)
                    is_hl = _is_chromatic_color(color) or lw >= 1.9
                    primitives.append(
                        DiagramPrimitive(
                            kind="polyline",
                            points=pts,
                            bbox=rb,
                            dashed=is_dashed,
                            stroke_width=lw,
                            highlighted=is_hl,
                        )
                    )
                    continue

                # 4. Filled+stroked rounded/rectangular diagram box/node/pill
                if (
                    fill is not None
                    and color is not None
                    and not _is_black_fill(fill)
                    and (len(items) >= 4 or tags == ["re"])
                    and w < (card_x1 - card_x0) * 0.85
                    and h < 80.0
                ):
                    is_hl = _is_chromatic_color(color) or _is_chromatic_color(fill)
                    primitives.append(
                        DiagramPrimitive(
                            kind="rect",
                            bbox=rb,
                            stroke_width=lw,
                            fill_white=True,
                            highlighted=is_hl,
                        )
                    )
                    boxed_label_rects.append(rb)
                    continue

                # 5. Filled dark arrowheads/polygons (e.g. arrowhead marker)
                if (
                    fill is not None
                    and not _is_white_fill(fill)
                    and color is None
                    and len(items) >= 2
                ):
                    poly_pts: list[tuple[float, float]] = []
                    for op in items:
                        if op[0] == "l":
                            if not poly_pts:
                                poly_pts.append((float(op[1].x), float(op[1].y)))
                            poly_pts.append((float(op[2].x), float(op[2].y)))
                        elif op[0] == "c":
                            seg_pts = _sample_cubic_bezier(
                                (op[1].x, op[1].y),
                                (op[2].x, op[2].y),
                                (op[3].x, op[3].y),
                                (op[4].x, op[4].y),
                                steps=6,
                            )
                            poly_pts.extend(seg_pts)
                    if len(poly_pts) >= 3:
                        primitives.append(
                            DiagramPrimitive(
                                kind="polygon",
                                points=poly_pts,
                                bbox=rb,
                                stroke_width=lw,
                            )
                        )
                        continue

                # Fallback straight polyline/rect inside figure card
                if tags == ["re"] and color is not None:
                    primitives.append(
                        DiagramPrimitive(
                            kind="rect",
                            bbox=rb,
                            dashed=is_dashed,
                            stroke_width=lw,
                            fill_white=(fill is not None),
                            highlighted=_is_chromatic_color(color),
                        )
                    )

            # Capture ALL TextSpans whose centers fall inside card_bbox
            card_spans: list[TextSpan] = []
            for sp in all_spans:
                if id(sp) in consumed_span_ids:
                    continue
                if not sp.text:
                    continue
                cx, cy = _rect_center(sp.bbox)
                if _point_in_rect(cx, cy, card_bbox, pad=0.5):
                    card_spans.append(sp)
                    consumed_span_ids.add(id(sp))

            # Separate top title / bottom caption spans from interior node/weight/distance labels
            top_caption_spans: list[TextSpan] = []
            bot_caption_spans: list[TextSpan] = []
            interior_spans: list[TextSpan] = []
            for sp in card_spans:
                if not sp.text.strip():
                    # Keep whitespace spans only if they belong to title/caption lines
                    cy = (sp.bbox[1] + sp.bbox[3]) * 0.5
                    if cy < card_y0 + 30.0:
                        top_caption_spans.append(sp)
                    elif cy > card_y1 - 25.0:
                        bot_caption_spans.append(sp)
                    continue
                cy = (sp.bbox[1] + sp.bbox[3]) * 0.5
                txt_strip = sp.text.strip()
                is_isolated_kv_label = (
                    cy >= card_y0 + 22.0
                    and bool(re.match(r"^[A-Za-z]{1,4}\s*=\s*-?\d+$", txt_strip))
                    and not any(
                        other is not sp
                        and other.text.strip()
                        and abs(((other.bbox[1] + other.bbox[3]) * 0.5) - cy) <= 4.5
                        and min(abs(other.bbox[0] - sp.bbox[2]), abs(sp.bbox[0] - other.bbox[2])) < 14.0
                        for other in card_spans
                    )
                )
                if cy < card_y0 + 30.0 and not is_isolated_kv_label:
                    top_caption_spans.append(sp)
                elif cy > card_y1 - 25.0:
                    bot_caption_spans.append(sp)
                else:
                    interior_spans.append(sp)

            def _group_caption_lines(spans: list[TextSpan]) -> list[list[TextSpan]]:
                if not spans:
                    return []
                ordered = sorted(spans, key=lambda s: (round(s.bbox[1] / 3.0), s.bbox[0]))
                groups: list[list[TextSpan]] = [[ordered[0]]]
                for sp in ordered[1:]:
                    prev = groups[-1][-1]
                    same_line = abs(sp.bbox[1] - prev.bbox[1]) <= 4.5
                    close_x = (sp.bbox[0] - prev.bbox[2]) < 14.0
                    if same_line and close_x:
                        groups[-1].append(sp)
                    else:
                        groups.append([sp])
                return groups

            for grp in _group_caption_lines(top_caption_spans) + _group_caption_lines(bot_caption_spans):
                txt = "".join(s.text for s in grp).strip()
                if not txt:
                    continue
                gb = _union_bbox([s.bbox for s in grp])
                # Center across full card width horizontally
                centered_bbox: BBox = (card_x0 + 8.0, gb[1], card_x1 - 8.0, gb[3])
                non_ws = [s for s in grp if s.text.strip()]
                is_bold = bool(non_ws) and (sum(len(s.text.strip()) for s in non_ws if s.is_bold) / max(1, sum(len(s.text.strip()) for s in non_ws))) >= 0.5
                avg_sz = max(s.font_size for s in non_ws) if non_ws else 8.0
                primitives.append(
                    DiagramPrimitive(
                        kind="text_label",
                        bbox=centered_bbox,
                        label=txt,
                        fill_white=False,
                        is_bold=is_bold,
                        font_size_pt=avg_sz,
                        align="center",
                    )
                )

            # Interior labels (nodes, distances, edge weights) grouped cleanly
            def _join_spans_cleanly(spans_grp: list[TextSpan]) -> str:
                ordered_grp = sorted(spans_grp, key=lambda s: s.bbox[0])
                parts: list[str] = []
                prev_sp: TextSpan | None = None
                for sp in ordered_grp:
                    st = sp.text.strip()
                    if not st:
                        continue
                    if prev_sp is not None:
                        gap = sp.bbox[0] - prev_sp.bbox[2]
                        if gap > 1.2 and parts and not parts[-1].endswith(" ") and not st.startswith(" "):
                            parts.append(" ")
                    parts.append(st)
                    prev_sp = sp
                return "".join(parts).strip()

            spans_in_box: dict[int, list[TextSpan]] = {}
            unboxed_spans: list[TextSpan] = []
            for sp in interior_spans:
                if not sp.text.strip():
                    continue
                cx, cy = _rect_center(sp.bbox)
                containing = [
                    bi for bi, br in enumerate(boxed_label_rects)
                    if _point_in_rect(cx, cy, br, pad=1.5)
                ]
                if containing:
                    # Prefer smallest enclosing box rect if nested
                    best_bi = min(
                        containing,
                        key=lambda bi: (boxed_label_rects[bi][2] - boxed_label_rects[bi][0])
                        * (boxed_label_rects[bi][3] - boxed_label_rects[bi][1]),
                    )
                    spans_in_box.setdefault(best_bi, []).append(sp)
                else:
                    unboxed_spans.append(sp)

            for bi, b_spans in spans_in_box.items():
                box_rect = boxed_label_rects[bi]
                ordered_b = sorted(b_spans, key=lambda s: (round(s.bbox[1] / 3.0), s.bbox[0]))
                line_groups: list[list[TextSpan]] = [[ordered_b[0]]]
                for sp in ordered_b[1:]:
                    if abs(sp.bbox[1] - line_groups[-1][-1].bbox[1]) <= 3.5:
                        line_groups[-1].append(sp)
                    else:
                        line_groups.append([sp])

                for lg in line_groups:
                    txt = _join_spans_cleanly(lg)
                    if not txt:
                        continue
                    lg_bbox = _union_bbox([s.bbox for s in lg])
                    lbl_bbox: BBox = (
                        box_rect
                        if len(line_groups) == 1
                        else (box_rect[0], lg_bbox[1], box_rect[2], lg_bbox[3])
                    )
                    non_ws = [s for s in lg if s.text.strip()]
                    total_c = max(1, sum(len(s.text.strip()) for s in non_ws))
                    is_bold = bool(non_ws) and (
                        sum(len(s.text.strip()) for s in non_ws if s.is_bold) / total_c
                    ) >= 0.5
                    max_sz = max(s.font_size for s in non_ws) if non_ws else 8.0
                    primitives.append(
                        DiagramPrimitive(
                            kind="text_label",
                            bbox=lbl_bbox,
                            label=txt,
                            fill_white=False,
                            is_bold=is_bold,
                            font_size_pt=max_sz,
                            align="center",
                        )
                    )

            if unboxed_spans:
                ordered_u = sorted(unboxed_spans, key=lambda s: (round(s.bbox[1] / 3.0), s.bbox[0]))
                u_groups: list[list[TextSpan]] = [[ordered_u[0]]]
                for sp in ordered_u[1:]:
                    prev = u_groups[-1][-1]
                    same_line = abs(sp.bbox[1] - prev.bbox[1]) <= 3.5
                    close_x = (sp.bbox[0] - prev.bbox[2]) < 7.0
                    if same_line and close_x:
                        u_groups[-1].append(sp)
                    else:
                        u_groups.append([sp])

                for ug in u_groups:
                    txt = _join_spans_cleanly(ug)
                    if not txt:
                        continue
                    gb = _union_bbox([s.bbox for s in ug])
                    non_ws = [s for s in ug if s.text.strip()]
                    total_c = max(1, sum(len(s.text.strip()) for s in non_ws))
                    is_bold = bool(non_ws) and (
                        sum(len(s.text.strip()) for s in non_ws if s.is_bold) / total_c
                    ) >= 0.5
                    max_sz = max(s.font_size for s in non_ws) if non_ws else 8.0
                    primitives.append(
                        DiagramPrimitive(
                            kind="text_label",
                            bbox=gb,
                            label=txt,
                            fill_white=True,
                            is_bold=is_bold,
                            font_size_pt=max_sz,
                            align="center",
                        )
                    )

            diagrams.append(
                DiagramRegion(
                    diagram_id=len(diagrams),
                    bbox=card_bbox,
                    reconstructible=True,
                    status="HANDWRITTEN",
                    primitives=primitives,
                    reason="Vector figure card reconstructed in pure black hand-drawn style.",
                )
            )

        return diagrams

    @staticmethod
    def _split_margin_bar_block(blk: TextBlock, role: str) -> list[TextBlock]:
        """Split a running header or footer block into left/right segments by wide horizontal gap or lines."""
        spans = [sp for ln in blk.lines for sp in ln.spans if sp.text.strip()]
        if not spans:
            return []
        spans.sort(key=lambda s: s.bbox[0])
        groups: list[list[TextSpan]] = [[spans[0]]]
        for sp in spans[1:]:
            gap = sp.bbox[0] - groups[-1][-1].bbox[2]
            if gap > 40.0:
                groups.append([sp])
            else:
                groups[-1].append(sp)

        out: list[TextBlock] = []
        for idx, grp in enumerate(groups):
            gb = _union_bbox([s.bbox for s in grp])
            out.append(
                TextBlock(
                    block_id=blk.block_id * 10 + idx,
                    bbox=gb,
                    lines=[TextLine(bbox=gb, spans=grp)],
                    role=role,
                    contains_math=False,
                )
            )
        return out

    @staticmethod
    def _line_bold_ratio(ln: TextLine) -> float:
        non_ws = [s for s in ln.spans if s.text.strip()]
        total = sum(len(s.text.strip()) for s in non_ws)
        if total == 0:
            return 0.0
        bold = sum(len(s.text.strip()) for s in non_ws if s.is_bold)
        return bold / total

    @classmethod
    def _split_bold_numbered_headings(cls, blocks: list[TextBlock]) -> list[TextBlock]:
        """Split bold numbered heading lines (ending with ':') away from following non-bold body lines."""
        if not blocks:
            return []
        next_id = max(b.block_id for b in blocks) + 1
        out: list[TextBlock] = []
        for blk in blocks:
            if len(blk.lines) < 2:
                out.append(blk)
                continue

            split_points: list[int] = []
            for idx in range(len(blk.lines) - 1):
                cur_ln = blk.lines[idx]
                nxt_ln = blk.lines[idx + 1]
                cur_txt = cur_ln.text.strip()
                nxt_non_ws = [s for s in nxt_ln.spans if s.text.strip()]
                nxt_is_non_bold = bool(nxt_non_ws) and not any(s.is_bold for s in nxt_non_ws[:1])
                if (
                    bool(_NUM_HEADING_RE.match(cur_txt))
                    and cur_txt.endswith(":")
                    and cls._line_bold_ratio(cur_ln) >= 0.5
                    and nxt_is_non_bold
                ):
                    split_points.append(idx + 1)

            if not split_points:
                out.append(blk)
                continue

            boundaries = [0] + split_points + [len(blk.lines)]
            for seg_idx in range(len(boundaries) - 1):
                seg_lines = blk.lines[boundaries[seg_idx] : boundaries[seg_idx + 1]]
                if not seg_lines:
                    continue
                seg_txt = "\n".join(ln.text for ln in seg_lines).strip()
                seg_is_heading = (
                    len(seg_lines) == 1
                    and bool(_NUM_HEADING_RE.match(seg_txt))
                    and seg_txt.endswith(":")
                    and cls._line_bold_ratio(seg_lines[0]) >= 0.5
                )
                seg_id = blk.block_id if seg_idx == 0 else next_id
                if seg_idx > 0:
                    next_id += 1
                out.append(
                    TextBlock(
                        block_id=seg_id,
                        bbox=_union_bbox([ln.bbox for ln in seg_lines]),
                        lines=seg_lines,
                        role="subheading" if seg_is_heading else "body",
                        contains_math=any(
                            any(ch in "ΘΩΣΠΔαβγδεζηθικλμνξπρστυφχψω≤≥≠≈≡∞∑∏√∅±×÷−·⌊⌋⌈⌉→←↔⇒" for ch in s.text)
                            or s.is_superscript
                            or s.is_subscript
                            for ln in seg_lines
                            for s in ln.spans
                        ),
                    )
                )
        return out

    @staticmethod
    def _merge_continuation_blocks(blocks: list[TextBlock]) -> list[TextBlock]:
        """Attach standalone bullet glyph blocks and merge PyMuPDF-split continuation lines of one paragraph."""
        if not blocks:
            return []
        ordered = sorted(blocks, key=lambda b: (round(b.bbox[1] / 2.5), b.bbox[0]))

        # Pass 1: attach standalone bullet marker (e.g. '• ') to the text block immediately to its right
        bullet_merged: list[TextBlock] = []
        i = 0
        while i < len(ordered):
            cur = ordered[i]
            cur_txt = cur.text.strip()
            if (
                cur_txt in ("•", "◦", "-", "*")
                and i + 1 < len(ordered)
                and abs(ordered[i + 1].bbox[1] - cur.bbox[1]) <= 3.5
                and ordered[i + 1].bbox[0] >= cur.bbox[0]
            ):
                nxt = ordered[i + 1]
                bullet_span = cur.lines[0].spans[0]
                if not bullet_span.text.endswith(" "):
                    bullet_span = TextSpan(
                        text=bullet_span.text + " ",
                        bbox=bullet_span.bbox,
                        origin=bullet_span.origin,
                        font_name=bullet_span.font_name,
                        font_size=bullet_span.font_size,
                        flags=bullet_span.flags,
                        color=bullet_span.color,
                        is_bold=bullet_span.is_bold,
                        is_italic=bullet_span.is_italic,
                        is_superscript=bullet_span.is_superscript,
                        is_monospace=bullet_span.is_monospace,
                    )
                first_ln = nxt.lines[0]
                merged_first = TextLine(
                    bbox=_union_bbox([cur.bbox, first_ln.bbox]),
                    spans=[bullet_span] + first_ln.spans,
                )
                merged_blk = TextBlock(
                    block_id=nxt.block_id,
                    bbox=_union_bbox([cur.bbox, nxt.bbox]),
                    lines=[merged_first] + nxt.lines[1:],
                    role="list_item",
                    contains_math=nxt.contains_math,
                )
                bullet_merged.append(merged_blk)
                i += 2
                continue
            bullet_merged.append(cur)
            i += 1

        # Pass 2: merge adjacent continuation blocks that belong to the same paragraph/bullet item
        final: list[TextBlock] = [bullet_merged[0]]
        for cur in bullet_merged[1:]:
            prev = final[-1]
            v_gap = cur.bbox[1] - prev.bbox[3]
            same_size = abs(cur.max_font_size - prev.max_font_size) <= 1.2
            starts_new_bullet = bool(_LIST_RE.match(cur.text.strip()))
            prev_non_ws = [s for ln in prev.lines for s in ln.spans if s.text.strip()]
            prev_bold_ratio = (
                sum(len(s.text.strip()) for s in prev_non_ws if s.is_bold)
                / max(1, sum(len(s.text.strip()) for s in prev_non_ws))
            )
            cur_non_ws = [s for ln in cur.lines for s in ln.spans if s.text.strip()]
            cur_is_non_bold = bool(cur_non_ws) and not any(s.is_bold for s in cur_non_ws[:1])
            prev_text_strip = prev.text.strip()
            prev_is_numbered_heading = (
                bool(_NUM_HEADING_RE.match(prev_text_strip))
                and prev_text_strip.endswith(":")
                and prev_bold_ratio >= 0.5
            )
            prev_is_bold_colon_heading = (
                prev_text_strip.endswith(":")
                and prev_bold_ratio >= 0.5
                and cur_is_non_bold
            )
            prev_is_heading_like = (
                (prev.max_font_size >= 9.6 and all(s.is_bold for s in prev_non_ws))
                or prev_is_numbered_heading
                or prev_is_bold_colon_heading
            )
            cur_is_heading_like = cur.max_font_size >= 9.6 and all(
                s.is_bold for ln in cur.lines for s in ln.spans if s.text.strip()
            )
            prev_x0 = prev.bbox[0]
            # For list_item, continuation lines align with the text after the bullet (~8–12pt right of bullet)
            x_aligned = (
                abs(cur.bbox[0] - prev_x0) <= 5.0
                or (prev.role == "list_item" and 0.0 <= (cur.bbox[0] - prev_x0) <= 14.0)
            )

            if (
                not starts_new_bullet
                and not prev_is_heading_like
                and not cur_is_heading_like
                and same_size
                and x_aligned
                and -1.0 <= v_gap <= 5.5
            ):
                prev.lines.extend(cur.lines)
                prev.bbox = _union_bbox([prev.bbox, cur.bbox])
                prev.contains_math = prev.contains_math or cur.contains_math
            else:
                final.append(cur)

        return final

    @staticmethod
    def _classify_block_roles(blocks: list[TextBlock], raw_page: RawPDFPageData) -> None:
        if not blocks:
            return
        max_size = max(b.max_font_size for b in blocks)
        for blk in blocks:
            if blk.role in ("list_item", "subheading"):
                continue
            txt = blk.text.strip()
            sz = blk.max_font_size
            non_ws = [s for ln in blk.lines for s in ln.spans if s.text.strip()]
            total_chars = sum(len(s.text.strip()) for s in non_ws)
            bold_ratio = (
                sum(len(s.text.strip()) for s in non_ws if s.is_bold) / max(1, total_chars)
            )
            all_bold = bool(non_ws) and all(s.is_bold for s in non_ws)
            is_bold_numbered_subheading = (
                bool(_NUM_HEADING_RE.match(txt))
                and bold_ratio >= 0.75
                and len(txt) < 140
                and txt.endswith(":")
            )
            if blk.bbox[1] < 65.0 and txt.isupper() and sz <= 9.5:
                blk.role = "eyebrow"
            elif sz >= 13.0 or (sz >= max_size - 0.5 and sz >= 11.5):
                blk.role = "title"
            elif blk.bbox[1] < 120.0 and " | " in txt and sz <= 9.5:
                blk.role = "subtitle"
            elif (sz >= 9.4 and all_bold) or (sz >= 10.5 and len(txt) < 120):
                blk.role = "heading"
            elif is_bold_numbered_subheading:
                blk.role = "subheading"
            elif _LIST_RE.match(txt):
                blk.role = "list_item"
            elif blk.contains_math and len(txt) < 100 and all(
                len(ln.text.strip()) < 90 for ln in blk.lines
            ):
                blk.role = "math"
            else:
                blk.role = "body"

    def _detect_diagrams(
        self,
        raw_page: RawPDFPageData,
        leftover_drawings: list[dict[str, Any]],
        table_bboxes: list[BBox],
        callout_bboxes: list[BBox],
        _excluded_rects: list[BBox],
    ) -> list[DiagramRegion]:
        """Cluster graphical elements outside tables/callouts into DiagramRegions."""
        graphic_rects: list[tuple[BBox, dict[str, Any] | None]] = []

        for d in leftover_drawings:
            r = d.get("rect")
            if r is None:
                continue
            bbox: BBox = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
            if any(_rect_intersects(bbox, b, pad=2.0) for b in table_bboxes + callout_bboxes):
                continue
            if (bbox[2] - bbox[0]) < 1.0 and (bbox[3] - bbox[1]) < 1.0:
                continue
            graphic_rects.append((bbox, d))

        for img in raw_page.images:
            ib: BBox = tuple(float(v) for v in img["bbox"])  # type: ignore[assignment]
            graphic_rects.append((ib, None))

        if not graphic_rects:
            return []

        # Simple spatial clustering (union-find by proximity pad=18pt)
        n = len(graphic_rects)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        for i in range(n):
            for j in range(i + 1, n):
                if _rect_intersects(graphic_rects[i][0], graphic_rects[j][0], pad=18.0):
                    union(i, j)

        clusters: dict[int, list[tuple[BBox, dict[str, Any] | None]]] = {}
        for i in range(n):
            clusters.setdefault(find(i), []).append(graphic_rects[i])

        diagrams: list[DiagramRegion] = []
        for items in clusters.values():
            cluster_bbox = _union_bbox([it[0] for it in items])
            cw = cluster_bbox[2] - cluster_bbox[0]
            ch = cluster_bbox[3] - cluster_bbox[1]
            # Ignore tiny decorative marks
            if cw < 30.0 or ch < 25.0:
                continue

            has_raster = any(it[1] is None for it in items)
            primitives: list[DiagramPrimitive] = []
            has_curves = False
            for bb, d in items:
                if d is None:
                    continue
                for op in d.get("items", []):
                    tag = op[0]
                    if tag == "l":
                        p1, p2 = op[1], op[2]
                        primitives.append(
                            DiagramPrimitive(
                                kind="line",
                                points=[(float(p1.x), float(p1.y)), (float(p2.x), float(p2.y))],
                                bbox=bb,
                                stroke_width=float(d.get("width") or 1.2),
                            )
                        )
                    elif tag == "re":
                        rr = op[1]
                        primitives.append(
                            DiagramPrimitive(
                                kind="rect",
                                bbox=(float(rr.x0), float(rr.y0), float(rr.x1), float(rr.y1)),
                                stroke_width=float(d.get("width") or 1.2),
                            )
                        )
                    elif tag == "c":
                        has_curves = True

            # Only mark reconstructible when simple geometric primitives suffice without embedded rasters/complex curves
            reconstructible = (
                (not has_raster)
                and (not has_curves)
                and 0 < len(primitives) <= self.max_diagram_primitives
            )
            status = "HANDWRITTEN" if reconstructible else "NOT YET HANDWRITTEN"
            reason = (
                "Simple vector primitives reconstructed in hand-drawn style."
                if reconstructible
                else "Complex vector/curve or embedded diagram preserved in separate layer (NOT YET HANDWRITTEN)."
            )
            diagrams.append(
                DiagramRegion(
                    diagram_id=len(diagrams),
                    bbox=cluster_bbox,
                    reconstructible=reconstructible,
                    status=status,
                    primitives=primitives,
                    reason=reason,
                )
            )

        diagrams.sort(key=lambda d: (d.bbox[1], d.bbox[0]))
        return diagrams
