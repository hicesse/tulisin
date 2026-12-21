"""Tests for Markdown & plain-text converter, pagination, and GFM tables."""

from __future__ import annotations

from tulisin.converters import (
    paginate_doc_blocks,
    parse_markdown_to_blocks,
    parse_plain_text_to_blocks,
)


def test_markdown_parses_headings_lists_quotes_rules_and_tables() -> None:
    md = """# Main Title

## Section One

Regular paragraph with **bold**, *italic*, and `code` plus x^2.

- First bullet
- Second bullet

1. Ordered one
2. Ordered two

> Important callout quote

---

| Col A | Col B |
| --- | --- |
| 1 | Alpha |
| 2 | Beta |
"""
    blocks = parse_markdown_to_blocks(md)
    kinds = [b.kind for b in blocks]
    assert "title" in kinds
    assert "heading" in kinds
    assert "body" in kinds
    assert kinds.count("list_item") == 4
    assert "blockquote" in kinds
    assert "rule" in kinds
    assert "table" in kinds
    assert "x²" in blocks[2].text

    tbl_blk = next(b for b in blocks if b.table is not None)
    assert len(tbl_blk.table.rows) == 3
    assert tbl_blk.table.rows[0][0].text == "Col A"


def test_plain_text_and_pagination_creates_multiple_pages() -> None:
    long_text = "\n\n".join(
        f"Paragraph {i}: This is a synthetic sentence repeated to test automatic A4 pagination across multiple pages."
        for i in range(1, 55)
    )
    blocks = parse_plain_text_to_blocks(long_text, title="Long Notes")
    ext_pages, layouts = paginate_doc_blocks(blocks, page_numbers=True)
    assert len(layouts) >= 2
    assert len(ext_pages) == len(layouts)
    assert layouts[0].footer_blocks[0].text == f"Page 1 of {len(layouts)}"
    assert layouts[-1].footer_blocks[0].text == f"Page {len(layouts)} of {len(layouts)}"
