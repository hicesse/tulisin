"""Tests for pure-Python DOCX converter and missing-LibreOffice error handling."""

from __future__ import annotations

from pathlib import Path

import docx
import pytest

from tulisin.converters.docx_converter import (
    ConversionDependencyError,
    convert_via_libreoffice,
    parse_docx_to_blocks,
    parse_docx_to_pages,
)


def test_docx_parser_extracts_headings_runs_lists_and_tables(tmp_path: Path) -> None:
    doc_path = tmp_path / "sample.docx"
    d = docx.Document()
    d.add_heading("Doc Title", level=0)
    d.add_heading("Section Alpha", level=1)
    p = d.add_paragraph()
    p.add_run("Hello ")
    p.add_run("bold").bold = True
    p.add_run(" world")
    d.add_paragraph("Bullet item one", style="List Bullet")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text = "Key"
    t.cell(0, 1).text = "Value"
    t.cell(1, 0).text = "A"
    t.cell(1, 1).text = "42"
    d.save(str(doc_path))

    blocks = parse_docx_to_blocks(doc_path)
    kinds = [b.kind for b in blocks]
    assert "title" in kinds
    assert "heading" in kinds
    assert "body" in kinds
    assert "list_item" in kinds
    assert "table" in kinds

    ext_pages, layouts = parse_docx_to_pages(doc_path, page_numbers=True)
    assert len(layouts) == 1
    assert len(layouts[0].tables) == 1
    assert "42" in ext_pages[0].raw_text


def test_missing_libreoffice_raises_clear_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_doc = tmp_path / "legacy.doc"
    fake_doc.write_bytes(b"fake")
    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(ConversionDependencyError, match="LibreOffice"):
        convert_via_libreoffice(fake_doc, tmp_path / "out")
