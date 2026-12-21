"""Plain-text and Markdown parser + shared A4 pagination engine producing native PageLayouts."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from tulisin.models import (
    CalloutBox,
    ExtractedPage,
    HorizontalRule,
    PageLayout,
    TableCell,
    TableRegion,
    TextBlock,
    TextLine,
    TextSpan,
)

# Virtual A4 point dimensions matching PageComposer coordinate mapping (2480x3508 @ 300 DPI)
A4_WIDTH_PT = 595.28
A4_HEIGHT_PT = 841.89
CONTENT_X0_PT = 40.0
CONTENT_X1_PT = 555.28
CONTENT_WIDTH_PT = CONTENT_X1_PT - CONTENT_X0_PT
TOP_Y_PT = 44.0
BOTTOM_LIMIT_PT = 772.0
FOOTER_Y_PT = 804.0

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*?)\s*#*\s*$")
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_BULLET_RE = re.compile(r"^(\s*)[-*+•]\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\s*)(\d+[.)])\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_INLINE_RE = re.compile(
    r"(\*\*[^*]+\*\*|__[^_]+__|\*[^*\n]+\*|`[^`\n]+`)"
)
_SUP_MAP = str.maketrans("0123456789+-=()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ")


@dataclass
class DocRun:
    text: str
    is_bold: bool = False
    is_italic: bool = False
    is_superscript: bool = False
    is_subscript: bool = False
    is_monospace: bool = False


@dataclass
class DocCell:
    runs: list[DocRun]
    col_span: int = 1
    is_header: bool = False

    @property
    def text(self) -> str:
        return "".join(r.text for r in self.runs)


@dataclass
class DocTable:
    rows: list[list[DocCell]]
    has_header_row: bool = True


@dataclass
class DocBlock:
    kind: str  # title | heading | subheading | body | list_item | blockquote | rule | table | code
    runs: list[DocRun] = field(default_factory=list)
    table: DocTable | None = None
    indent_pt: float = 0.0
    font_size_pt: float | None = None

    @property
    def text(self) -> str:
        if self.table is not None:
            return "\n".join(" | ".join(c.text for c in r) for r in self.table.rows)
        return "".join(r.text for r in self.runs)


def _normalize_inline_caret(text: str) -> str:
    """Convert simple LaTeX-like ^2 or ^{10} tokens into Unicode superscripts where clean."""
    def repl_braced(m: re.Match[str]) -> str:
        inner = m.group(1)
        if all(ch in "0123456789+-=()n" for ch in inner):
            return inner.translate(_SUP_MAP)
        return m.group(0)

    text = re.sub(r"\^\{([0-9+\-=()n]+)\}", repl_braced, text)
    text = re.sub(r"(?<=[A-Za-z0-9)\]])\^([0-9n])(?![0-9A-Za-z])", lambda m: m.group(1).translate(_SUP_MAP), text)
    return text


def parse_inline_markdown(text: str, *, base_bold: bool = False) -> list[DocRun]:
    """Parse **bold**, *italic*, and `code` inline Markdown spans into DocRuns."""
    runs: list[DocRun] = []
    pos = 0
    for m in _INLINE_RE.finditer(text):
        if m.start() > pos:
            plain = _normalize_inline_caret(text[pos : m.start()])
            if plain:
                runs.append(DocRun(plain, is_bold=base_bold))
        tok = m.group(0)
        if (tok.startswith("**") and tok.endswith("**")) or (tok.startswith("__") and tok.endswith("__")):
            inner = _normalize_inline_caret(tok[2:-2])
            if inner:
                runs.append(DocRun(inner, is_bold=True))
        elif tok.startswith("*") and tok.endswith("*"):
            inner = _normalize_inline_caret(tok[1:-1])
            if inner:
                runs.append(DocRun(inner, is_bold=base_bold, is_italic=True))
        elif tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1]
            if inner:
                runs.append(DocRun(inner, is_bold=base_bold, is_monospace=True))
        pos = m.end()
    if pos < len(text):
        tail = _normalize_inline_caret(text[pos:])
        if tail:
            runs.append(DocRun(tail, is_bold=base_bold))
    return runs or [DocRun(_normalize_inline_caret(text), is_bold=base_bold)]


def _split_md_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [cell.strip() for cell in s.split("|")]


def parse_plain_text_to_blocks(text: str, *, title: str | None = None) -> list[DocBlock]:
    """Parse plain text into paragraph and list DocBlocks."""
    blocks: list[DocBlock] = []
    if title and title.strip():
        blocks.append(DocBlock(kind="title", runs=[DocRun(title.strip(), is_bold=True)]))

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    para_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            joined = " ".join(s.strip() for s in para_buf if s.strip())
            if joined:
                blocks.append(DocBlock(kind="body", runs=[DocRun(joined)]))
            para_buf.clear()

    for raw in lines:
        s = raw.strip()
        if not s:
            flush_para()
            continue
        bm = _BULLET_RE.match(raw)
        om = _ORDERED_RE.match(raw)
        if bm:
            flush_para()
            indent = min(40.0, len(bm.group(1)) * 6.0)
            blocks.append(DocBlock(kind="list_item", runs=[DocRun(f"• {bm.group(2).strip()}")], indent_pt=indent))
        elif om:
            flush_para()
            indent = min(40.0, len(om.group(1)) * 6.0)
            blocks.append(
                DocBlock(kind="list_item", runs=[DocRun(f"{om.group(2)} {om.group(3).strip()}")], indent_pt=indent)
            )
        else:
            para_buf.append(raw)
    flush_para()
    return blocks


def parse_markdown_to_blocks(text: str, *, title: str | None = None) -> list[DocBlock]:
    """Parse Markdown text into structured DocBlocks (headings, lists, quotes, rules, GFM tables, code)."""
    blocks: list[DocBlock] = []
    if title and title.strip():
        blocks.append(DocBlock(kind="title", runs=[DocRun(title.strip(), is_bold=True)]))

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    n = len(lines)
    para_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            joined = " ".join(s.strip() for s in para_buf if s.strip())
            if joined:
                blocks.append(DocBlock(kind="body", runs=parse_inline_markdown(joined)))
            para_buf.clear()

    while i < n:
        raw = lines[i]
        stripped = raw.strip()

        if not stripped:
            flush_para()
            i += 1
            continue

        # Fenced code block -> render cleanly inside callout box preserving line breaks
        if stripped.startswith("```"):
            flush_para()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i].rstrip())
                i += 1
            if i < n:
                i += 1
            if code_lines:
                code_runs: list[DocRun] = []
                for idx, cl in enumerate(code_lines):
                    if idx > 0:
                        code_runs.append(DocRun("\n"))
                    code_runs.append(DocRun(cl if cl else " ", is_monospace=True))
                blocks.append(DocBlock(kind="code", runs=code_runs))
            continue

        # GFM table: header row followed by separator row
        if (
            "|" in stripped
            and i + 1 < n
            and _TABLE_SEP_RE.match(lines[i + 1])
        ):
            flush_para()
            header_cells = [
                DocCell(runs=parse_inline_markdown(c, base_bold=True), is_header=True)
                for c in _split_md_table_row(raw)
            ]
            ncols = len(header_cells)
            tbl_rows: list[list[DocCell]] = [header_cells]
            i += 2
            while i < n and lines[i].strip() and "|" in lines[i]:
                vals = _split_md_table_row(lines[i])
                while len(vals) < ncols:
                    vals.append("")
                tbl_rows.append([DocCell(runs=parse_inline_markdown(c)) for c in vals[:ncols]])
                i += 1
            blocks.append(DocBlock(kind="table", table=DocTable(rows=tbl_rows, has_header_row=True)))
            continue

        # ATX Heading
        hm = _HEADING_RE.match(stripped)
        if hm:
            flush_para()
            level = len(hm.group(1))
            htxt = hm.group(2).strip()
            kind = "title" if level == 1 else ("heading" if level == 2 else "subheading")
            blocks.append(DocBlock(kind=kind, runs=parse_inline_markdown(htxt, base_bold=True)))
            i += 1
            continue

        # Horizontal rule
        if _HR_RE.match(stripped):
            flush_para()
            blocks.append(DocBlock(kind="rule"))
            i += 1
            continue

        # Blockquote -> CalloutBox
        if stripped.startswith(">"):
            flush_para()
            quote_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(re.sub(r"^\s*>\s?", "", lines[i]).strip())
                i += 1
            q_runs: list[DocRun] = []
            for q_idx, ql in enumerate(quote_lines):
                if q_idx > 0:
                    q_runs.append(DocRun("\n" if ql else "\n\n"))
                if ql:
                    q_runs.extend(parse_inline_markdown(ql))
            if q_runs:
                blocks.append(DocBlock(kind="blockquote", runs=q_runs))
            continue

        # Unordered list item
        bm = _BULLET_RE.match(raw)
        if bm:
            flush_para()
            indent = min(40.0, len(bm.group(1)) * 6.0)
            runs = [DocRun("• ")] + parse_inline_markdown(bm.group(2).strip())
            blocks.append(DocBlock(kind="list_item", runs=runs, indent_pt=indent))
            i += 1
            continue

        # Ordered list item
        om = _ORDERED_RE.match(raw)
        if om:
            flush_para()
            indent = min(40.0, len(om.group(1)) * 6.0)
            runs = [DocRun(f"{om.group(2)} ")] + parse_inline_markdown(om.group(3).strip())
            blocks.append(DocBlock(kind="list_item", runs=runs, indent_pt=indent))
            i += 1
            continue

        para_buf.append(raw)
        i += 1

    flush_para()
    return blocks


def _estimate_lines(text: str, avail_w_pt: float, font_size_pt: float) -> int:
    # Calibrated width estimate for Architects Daughter glyphs (~0.48 em average)
    chars_per_line = max(14, int(avail_w_pt / max(3.5, font_size_pt * 0.48)))
    total = 0
    for para in text.split("\n"):
        if not para.strip():
            total += 1
        else:
            total += max(1, math.ceil(len(para) / chars_per_line))
    return max(1, total)


def _doc_runs_to_text_lines(
    runs: list[DocRun],
    x0: float,
    y0: float,
    x1: float,
    font_size_pt: float,
) -> tuple[list[TextLine], float]:
    """Convert DocRuns (which may contain explicit '\\n') into TextLines and estimated end y."""
    line_step = font_size_pt * 1.18
    lines_runs: list[list[DocRun]] = [[]]
    for r in runs:
        parts = r.text.split("\n")
        for p_idx, part in enumerate(parts):
            if p_idx > 0:
                lines_runs.append([])
            if part:
                lines_runs[-1].append(
                    DocRun(
                        text=part,
                        is_bold=r.is_bold,
                        is_italic=r.is_italic,
                        is_superscript=r.is_superscript,
                        is_subscript=r.is_subscript,
                        is_monospace=r.is_monospace,
                    )
                )

    out_lines: list[TextLine] = []
    cur_y = y0
    for lr in lines_runs:
        if not lr:
            cur_y += line_step * 0.55
            continue
        l_txt = "".join(r.text for r in lr)
        n_wrap = _estimate_lines(l_txt, max(40.0, x1 - x0), font_size_pt)
        lh = n_wrap * line_step
        spans: list[TextSpan] = []
        for r in lr:
            spans.append(
                TextSpan(
                    text=r.text,
                    bbox=(x0, cur_y, x1, cur_y + lh),
                    origin=(x0, cur_y + font_size_pt * 0.85),
                    font_name="TulisinInput",
                    font_size=font_size_pt,
                    flags=0,
                    color=0,
                    is_bold=r.is_bold,
                    is_italic=r.is_italic,
                    is_superscript=r.is_superscript,
                    is_subscript=r.is_subscript,
                    is_monospace=r.is_monospace,
                )
            )
        out_lines.append(TextLine(bbox=(x0, cur_y, x1, cur_y + lh), spans=spans))
        cur_y += lh
    return out_lines, max(y0 + line_step, cur_y)


def _estimate_table_height(table: DocTable, total_w_pt: float, font_size_pt: float = 8.4) -> tuple[float, list[float], list[float]]:
    ncols = max((sum(max(1, c.col_span) for c in r) for r in table.rows), default=1)
    # Weight column widths lightly by max text length (bounded so short cols don't collapse)
    col_lens = [6.0] * ncols
    for r in table.rows:
        ci = 0
        for cell in r:
            span = max(1, cell.col_span)
            if span == 1 and ci < ncols:
                col_lens[ci] = max(col_lens[ci], min(42.0, float(len(cell.text))))
            ci += span
    total_len = sum(col_lens)
    col_edges = [CONTENT_X0_PT]
    acc = CONTENT_X0_PT
    for cl in col_lens:
        acc += total_w_pt * (cl / total_len)
        col_edges.append(acc)
    col_edges[-1] = CONTENT_X0_PT + total_w_pt

    row_edges = [0.0]
    y_acc = 0.0
    for r_idx, row in enumerate(table.rows):
        max_lines = 1
        ci = 0
        for cell in row:
            span = max(1, cell.col_span)
            c_end = min(ncols, ci + span)
            cw = max(24.0, (col_edges[c_end] - col_edges[ci]) - 10.0)
            max_lines = max(max_lines, _estimate_lines(cell.text, cw, font_size_pt))
            ci += span
        pad_y = 4.2 if (table.has_header_row and r_idx == 0) else 3.5
        rh = max_lines * (font_size_pt * 1.15) + pad_y * 2
        y_acc += rh
        row_edges.append(y_acc)
    return y_acc, col_edges, row_edges


_REF_ENTRY_RE = re.compile(r"^\[\d+\]\s+")


def _split_oversized_table(table: DocTable, max_page_h_pt: float) -> list[DocTable]:
    """Split a tall table across pages cleanly while repeating the header row on continuations."""
    est_h, _, row_edges = _estimate_table_height(table, CONTENT_WIDTH_PT)
    if est_h <= max_page_h_pt or len(table.rows) <= 2:
        return [table]

    header_row = table.rows[0] if table.has_header_row else None
    body_rows = table.rows[1:] if table.has_header_row else table.rows
    header_h = (row_edges[1] - row_edges[0]) if (header_row is not None and len(row_edges) > 1) else 0.0
    body_heights = [
        row_edges[i + 1] - row_edges[i]
        for i in range(1 if header_row is not None else 0, len(table.rows))
    ]

    chunks: list[DocTable] = []
    cur_rows: list[list[DocCell]] = [header_row] if header_row is not None else []
    cur_h = header_h
    for r, rh in zip(body_rows, body_heights):
        if len(cur_rows) > (1 if header_row is not None else 0) and (cur_h + rh > max_page_h_pt):
            chunks.append(DocTable(rows=cur_rows, has_header_row=table.has_header_row))
            cur_rows = ([header_row] if header_row is not None else []) + [r]
            cur_h = header_h + rh
        else:
            cur_rows.append(r)
            cur_h += rh
    if cur_rows:
        chunks.append(DocTable(rows=cur_rows, has_header_row=table.has_header_row))
    return chunks


def paginate_doc_blocks(
    doc_blocks: list[DocBlock],
    *,
    page_numbers: bool = True,
    block_aware: bool = True,
) -> tuple[list[ExtractedPage], list[PageLayout]]:
    """Paginate structured DocBlocks onto A4 PageLayout & ExtractedPage pairs."""
    if not doc_blocks:
        doc_blocks = [DocBlock(kind="body", runs=[DocRun(" ")])]

    pages_items: list[list[tuple[str, float, float, object]]] = [[]]
    cur_y = TOP_Y_PT
    max_usable_h = BOTTOM_LIMIT_PT - TOP_Y_PT

    role_sizes = {
        "title": 16.0,
        "heading": 11.8,
        "subheading": 10.0,
        "body": 9.4,
        "list_item": 9.4,
        "blockquote": 9.0,
        "code": 8.4,
    }
    role_gaps = {
        "title": 12.0,
        "heading": 9.0,
        "subheading": 7.0,
        "body": 7.5,
        "list_item": 4.5,
        "blockquote": 10.0,
        "code": 10.0,
        "rule": 8.0,
        "table": 11.0,
    }

    def _estimate_block_height(block: DocBlock) -> float:
        if block.kind == "rule":
            return 8.0
        if block.kind == "table" and block.table is not None:
            th, _, _ = _estimate_table_height(block.table, CONTENT_WIDTH_PT)
            return th
        fs = block.font_size_pt or role_sizes.get(block.kind, 9.4)
        x0 = CONTENT_X0_PT + block.indent_pt
        pad_extra = 18.0 if block.kind in ("blockquote", "code") else 0.0
        _, end_y = _doc_runs_to_text_lines(block.runs, x0, 0.0, CONTENT_X1_PT - (14.0 if pad_extra else 0.0), fs)
        return end_y + pad_extra

    i = 0
    n_blocks = len(doc_blocks)
    while i < n_blocks:
        db = doc_blocks[i]
        if db.kind == "rule":
            est_h = 8.0
            if cur_y + est_h > BOTTOM_LIMIT_PT and pages_items[-1]:
                pages_items.append([])
                cur_y = TOP_Y_PT
            pages_items[-1].append(("rule", cur_y, cur_y + 4.0, db))
            cur_y += 12.0
            i += 1
            continue

        if db.kind == "table" and db.table is not None:
            table_chunks = _split_oversized_table(db.table, max_usable_h - 10.0) if block_aware else [db.table]
            for tbl_part in table_chunks:
                est_h, _, _ = _estimate_table_height(tbl_part, CONTENT_WIDTH_PT)
                if cur_y + est_h > BOTTOM_LIMIT_PT and pages_items[-1]:
                    pages_items.append([])
                    cur_y = TOP_Y_PT
                part_block = DocBlock(kind="table", table=tbl_part)
                pages_items[-1].append(("table", cur_y, cur_y + est_h, part_block))
                cur_y += est_h + role_gaps["table"]
            i += 1
            continue

        # Block-aware reference group protection: avoid starting a short [1]..[n] block at the very bottom
        if block_aware and db.kind in ("body", "list_item") and _REF_ENTRY_RE.match(db.text.lstrip()):
            ref_group_h = _estimate_block_height(db)
            j = i + 1
            while j < n_blocks and j < i + 4 and _REF_ENTRY_RE.match(doc_blocks[j].text.lstrip()):
                ref_group_h += role_gaps.get(doc_blocks[j].kind, 7.5) + _estimate_block_height(doc_blocks[j])
                j += 1
            # If at least 2 consecutive reference entries fit together on a new page, move cleanly before splitting
            if j > i + 1 and cur_y + ref_group_h > BOTTOM_LIMIT_PT and ref_group_h <= max_usable_h and pages_items[-1]:
                pages_items.append([])
                cur_y = TOP_Y_PT

        est_h = _estimate_block_height(db)

        # Keep headings paired with the full next block (e.g. table/callout/first paragraph) when feasible
        min_keep = est_h
        if db.kind in ("title", "heading", "subheading"):
            if block_aware and i + 1 < n_blocks:
                nxt_h = _estimate_block_height(doc_blocks[i + 1])
                pair_h = est_h + role_gaps.get(db.kind, 9.0) + min(nxt_h, 140.0)
                min_keep = pair_h if pair_h <= max_usable_h else (est_h + 42.0)
            else:
                min_keep = est_h + 42.0

        if cur_y + min_keep > BOTTOM_LIMIT_PT and pages_items[-1]:
            pages_items.append([])
            cur_y = TOP_Y_PT

        pages_items[-1].append((db.kind, cur_y, cur_y + est_h, db))
        cur_y += est_h + role_gaps.get(db.kind, 7.5)
        i += 1

    total_pages = len(pages_items)
    extracted_pages: list[ExtractedPage] = []
    layouts: list[PageLayout] = []

    for p_idx, items in enumerate(pages_items):
        pnum = p_idx + 1
        blocks: list[TextBlock] = []
        callouts: list[CalloutBox] = []
        tables: list[TableRegion] = []
        rules: list[HorizontalRule] = []
        raw_text_parts: list[str] = []
        ext_blocks: list[TextBlock] = []
        next_bid = 0

        for kind, y0, y1, obj in items:
            assert isinstance(obj, DocBlock)
            if kind == "rule":
                rules.append(HorizontalRule(bbox=(CONTENT_X0_PT, y0, CONTENT_X1_PT, y0 + 1.5), thickness=1.2))
                continue

            if kind == "table" and obj.table is not None:
                est_h, col_edges, rel_row_edges = _estimate_table_height(obj.table, CONTENT_WIDTH_PT)
                row_edges = [y0 + ry for ry in rel_row_edges]
                ncols = len(col_edges) - 1
                t_cells: list[TableCell] = []
                for r_i, row in enumerate(obj.table.rows):
                    ci = 0
                    for cell in row:
                        span = max(1, cell.col_span)
                        c_end = min(ncols, ci + span)
                        cb = (col_edges[ci], row_edges[r_i], col_edges[c_end], row_edges[r_i + 1])
                        c_spans = [
                            TextSpan(
                                text=r.text,
                                bbox=cb,
                                origin=(cb[0] + 4.0, cb[1] + 10.0),
                                font_name="TulisinInput",
                                font_size=8.4,
                                flags=0,
                                color=0,
                                is_bold=r.is_bold or cell.is_header,
                                is_italic=r.is_italic,
                                is_superscript=r.is_superscript,
                                is_subscript=r.is_subscript,
                                is_monospace=r.is_monospace,
                            )
                            for r in cell.runs
                        ]
                        t_cells.append(
                            TableCell(
                                row=r_i,
                                col=ci,
                                bbox=cb,
                                text=cell.text,
                                spans=c_spans,
                                is_header=cell.is_header,
                                is_bold=cell.is_header or any(r.is_bold for r in cell.runs),
                                col_span=span,
                            )
                        )
                        raw_text_parts.append(cell.text)
                        ci += span
                tables.append(
                    TableRegion(
                        table_id=len(tables),
                        bbox=(CONTENT_X0_PT, y0, CONTENT_X1_PT, row_edges[-1]),
                        num_rows=len(obj.table.rows),
                        num_cols=ncols,
                        col_edges=col_edges,
                        row_edges=row_edges,
                        cells=t_cells,
                        has_header_row=obj.table.has_header_row,
                        source="converter",
                    )
                )
                continue

            fs = obj.font_size_pt or role_sizes.get(kind, 9.4)
            x0 = CONTENT_X0_PT + obj.indent_pt
            if kind in ("blockquote", "code"):
                inner_x0 = x0 + 10.0
                inner_x1 = CONTENT_X1_PT - 10.0
                t_lines, end_y = _doc_runs_to_text_lines(obj.runs, inner_x0, y0 + 6.0, inner_x1, fs)
                blk = TextBlock(
                    block_id=next_bid,
                    bbox=(inner_x0, y0 + 6.0, inner_x1, end_y),
                    lines=t_lines,
                    role="callout_body",
                )
                next_bid += 1
                callouts.append(
                    CalloutBox(
                        box_id=len(callouts),
                        bbox=(x0, y0, CONTENT_X1_PT, end_y + 6.0),
                        blocks=[blk],
                        has_left_accent=(kind == "blockquote"),
                        is_banner=False,
                    )
                )
                ext_blocks.append(blk)
                raw_text_parts.append(blk.text)
                continue

            t_lines, end_y = _doc_runs_to_text_lines(obj.runs, x0, y0, CONTENT_X1_PT, fs)
            blk = TextBlock(
                block_id=next_bid,
                bbox=(x0, y0, CONTENT_X1_PT, end_y),
                lines=t_lines,
                role=kind,
                has_left_accent=(kind == "heading"),
            )
            next_bid += 1
            blocks.append(blk)
            ext_blocks.append(blk)
            raw_text_parts.append(blk.text)

        footer_blocks: list[TextBlock] = []
        if page_numbers:
            pn_text = f"Page {pnum} of {total_pages}"
            pn_span = TextSpan(
                text=pn_text,
                bbox=(480.0, FOOTER_Y_PT, CONTENT_X1_PT, FOOTER_Y_PT + 11.0),
                origin=(480.0, FOOTER_Y_PT + 9.0),
                font_name="TulisinInput",
                font_size=7.6,
                flags=0,
                color=0,
            )
            pn_blk = TextBlock(
                block_id=next_bid,
                bbox=(480.0, FOOTER_Y_PT, CONTENT_X1_PT, FOOTER_Y_PT + 11.0),
                lines=[TextLine(bbox=pn_span.bbox, spans=[pn_span])],
                role="footer",
            )
            footer_blocks.append(pn_blk)
            ext_blocks.append(pn_blk)
            raw_text_parts.append(pn_text)

        extracted_pages.append(
            ExtractedPage(
                page_number=pnum,
                width_pt=A4_WIDTH_PT,
                height_pt=A4_HEIGHT_PT,
                rotation=0,
                blocks=ext_blocks,
                raw_text="\n".join(raw_text_parts),
                drawings_count=0,
                images_count=0,
            )
        )
        layouts.append(
            PageLayout(
                page_number=pnum,
                width_pt=A4_WIDTH_PT,
                height_pt=A4_HEIGHT_PT,
                tables=tables,
                callouts=callouts,
                diagrams=[],
                rules=rules,
                header_blocks=[],
                blocks=blocks,
                footer_blocks=footer_blocks,
            )
        )

    return extracted_pages, layouts
