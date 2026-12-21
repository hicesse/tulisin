"""Unified document loader dispatching PDF, DOCX, DOC/ODT/RTF, Markdown, and plain text."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from tulisin.config import AppConfig
from tulisin.converters.docx_converter import convert_via_libreoffice, parse_docx_to_pages
from tulisin.converters.text_markdown import (
    paginate_doc_blocks,
    parse_markdown_to_blocks,
    parse_plain_text_to_blocks,
)
from tulisin.layout_analyzer import LayoutAnalyzer
from tulisin.models import ExtractedPage, PageLayout
from tulisin.pdf_reader import PDFReader
from tulisin.text_extractor import TextExtractor

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".doc", ".odt", ".rtf", ".md", ".markdown", ".txt")


@dataclass
class LoadedDocument:
    source: str
    input_format: str  # pdf | docx | doc | odt | rtf | markdown | text
    extracted_pages: list[ExtractedPage]
    layouts: list[PageLayout]
    pdf_reader: PDFReader | None = None
    _temp_dir: tempfile.TemporaryDirectory[str] | None = None

    @property
    def page_count(self) -> int:
        return len(self.layouts)

    def close(self) -> None:
        if self.pdf_reader is not None:
            self.pdf_reader.close()
            self.pdf_reader = None
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> LoadedDocument:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def detect_input_format(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    if ext == ".docx":
        return "docx"
    if ext in (".doc", ".odt", ".rtf"):
        return ext.lstrip(".")
    if ext in (".md", ".markdown"):
        return "markdown"
    if ext == ".txt":
        return "text"
    raise ValueError(
        f"Unsupported input format {ext!r}. Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def _load_pdf_document(pdf_path: Path, cfg: AppConfig, *, temp_dir: tempfile.TemporaryDirectory[str] | None = None, fmt: str = "pdf", orig_source: str | None = None) -> LoadedDocument:
    reader = PDFReader(pdf_path).open()
    try:
        extractor = TextExtractor()
        overrides = cfg.resolve_path(cfg.rendering.table_overrides_path) if cfg.rendering.table_overrides_path else None
        analyzer = LayoutAnalyzer(overrides, max_diagram_primitives=cfg.rendering.max_diagram_primitives)
        extracted_pages: list[ExtractedPage] = []
        layouts: list[PageLayout] = []
        for pnum in range(1, reader.page_count + 1):
            raw = reader.read_page(pnum)
            ext = extractor.extract(raw)
            lay = analyzer.analyze(raw, ext)
            extracted_pages.append(ext)
            layouts.append(lay)
    except Exception:
        reader.close()
        raise
    return LoadedDocument(
        source=orig_source or str(pdf_path),
        input_format=fmt,
        extracted_pages=extracted_pages,
        layouts=layouts,
        pdf_reader=reader,
        _temp_dir=temp_dir,
    )


def load_text_document(
    text: str,
    *,
    title: str | None = None,
    markdown: bool = True,
    page_numbers: bool = True,
    block_aware: bool = True,
    source_label: str = "<text>",
) -> LoadedDocument:
    blocks = (
        parse_markdown_to_blocks(text, title=title)
        if markdown
        else parse_plain_text_to_blocks(text, title=title)
    )
    extracted_pages, layouts = paginate_doc_blocks(blocks, page_numbers=page_numbers, block_aware=block_aware)
    return LoadedDocument(
        source=source_label,
        input_format="markdown" if markdown else "text",
        extracted_pages=extracted_pages,
        layouts=layouts,
    )


def load_document(
    source: str | Path,
    cfg: AppConfig,
    *,
    engine: str = "auto",
    page_numbers: bool = True,
    title: str | None = None,
) -> LoadedDocument:
    """Load any supported document into a unified LoadedDocument ready for PageComposer."""
    path = Path(source).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    fmt = detect_input_format(path)
    if fmt == "pdf":
        return _load_pdf_document(path, cfg, fmt="pdf", orig_source=str(path))

    if fmt in ("doc", "odt", "rtf") or (fmt == "docx" and engine == "libreoffice"):
        tmp = tempfile.TemporaryDirectory(prefix="tulisin_lo_")
        try:
            pdf_out = convert_via_libreoffice(path, tmp.name)
            return _load_pdf_document(pdf_out, cfg, temp_dir=tmp, fmt=fmt, orig_source=str(path))
        except Exception:
            tmp.cleanup()
            raise

    if fmt == "docx":
        ext_pages, layouts = parse_docx_to_pages(
            path, page_numbers=page_numbers, block_aware=cfg.rendering.block_aware_pagination
        )
        return LoadedDocument(
            source=str(path),
            input_format="docx",
            extracted_pages=ext_pages,
            layouts=layouts,
        )

    raw_text = path.read_text(encoding="utf-8")
    return load_text_document(
        raw_text,
        title=title,
        markdown=(fmt == "markdown"),
        page_numbers=page_numbers,
        block_aware=cfg.rendering.block_aware_pagination,
        source_label=str(path),
    )
