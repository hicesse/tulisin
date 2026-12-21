"""Tests for generic pattern-based header/footer cleanup and page-number preservation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from tulisin.api import render_file
from tulisin.page_composer import (
    detect_reference_block_ids,
    is_decorative_footer_text,
    is_decorative_header_text,
    is_page_number_text,
)
from tulisin.models import TextBlock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = PROJECT_ROOT / "examples" / "sample_report.pdf"


def test_page_number_and_pattern_matchers() -> None:
    for pn in ("Page 1 of 24", "Page 3", "2 / 10", "- 4 -", "12"):
        assert is_page_number_text(pn) is True
    assert is_page_number_text("Draft — Internal Template") is False

    assert is_decorative_header_text("Sample Template Header", ["template header"]) is True
    assert is_decorative_header_text("Chapter 1: Intro", ["template header"]) is False
    assert is_decorative_header_text("Any Running Header", []) is True

    assert is_decorative_footer_text("Page 1 of 2", []) is False
    assert is_decorative_footer_text("Draft Copy", ["draft"]) is True
    assert is_decorative_footer_text("Copyright Note", ["draft"]) is False


def test_reference_block_detector_groups_hanging_indent() -> None:
    blks = [
        TextBlock(block_id=0, bbox=(40, 100, 500, 120), role="body"),
        TextBlock(block_id=1, bbox=(40, 140, 500, 155), role="body"),
        TextBlock(block_id=2, bbox=(56, 158, 500, 180), role="body"),
    ]
    from tulisin.models import TextLine, TextSpan

    blks[0].lines = [TextLine(blks[0].bbox, [TextSpan("Intro paragraph.", blks[0].bbox, (40, 110), "F", 9, 0, 0)])]
    blks[1].lines = [TextLine(blks[1].bbox, [TextSpan("[1] Author (2025). Title.", blks[1].bbox, (40, 150), "F", 9, 0, 0)])]
    blks[2].lines = [TextLine(blks[2].bbox, [TextSpan("Continuation line.", blks[2].bbox, (56, 170), "F", 9, 0, 0)])]
    assert detect_reference_block_ids(blks) == {1, 2}


def test_pdf_header_footer_cleanup_keeps_page_numbers(tmp_path: Path) -> None:
    res = render_file(
        SAMPLE_PDF,
        output=tmp_path / "clean_report.pdf",
        remove_headers=True,
        remove_footers=True,
        header_patterns=["Sample Template Header", "Demo Document"],
        footer_patterns=["Draft — Internal Template"],
        page_numbers=True,
    )
    assert res.status == "SUCCESS"
    assert res.page_count == 2
    assert res.pages[0]["removed_header_footer"] == 3
    assert res.pages[0]["preserved_page_numbers"] == ["Page 1 of 2"]
    assert res.pages[1]["preserved_page_numbers"] == ["Page 2 of 2"]
    assert res.pages[0]["missing_tokens"] == 0

    arr = np.asarray(Image.open(res.image_paths[0]).convert("L"))
    # Top decorative header band and bottom-left decorative footer band should be pure white
    assert int((arr[:120, :] < 200).sum()) == 0
    assert int((arr[3350:, :1800] < 200).sum()) == 0
    # Bottom-right page number must contain crisp ink
    assert int((arr[3350:, 1850:] < 200).sum()) > 100
