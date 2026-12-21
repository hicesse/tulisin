"""Multi-format input converters turning PDF, DOCX, DOC/ODT/RTF, Markdown, and plain text into PageLayouts."""

from tulisin.converters.docx_converter import (
    ConversionDependencyError,
    convert_via_libreoffice,
    parse_docx_to_pages,
)
from tulisin.converters.registry import (
    LoadedDocument,
    SUPPORTED_EXTENSIONS,
    detect_input_format,
    load_document,
    load_text_document,
)
from tulisin.converters.text_markdown import (
    DocBlock,
    DocCell,
    DocRun,
    DocTable,
    paginate_doc_blocks,
    parse_markdown_to_blocks,
    parse_plain_text_to_blocks,
)

__all__ = [
    "ConversionDependencyError",
    "DocBlock",
    "DocCell",
    "DocRun",
    "DocTable",
    "LoadedDocument",
    "SUPPORTED_EXTENSIONS",
    "convert_via_libreoffice",
    "detect_input_format",
    "load_document",
    "load_text_document",
    "paginate_doc_blocks",
    "parse_docx_to_pages",
    "parse_markdown_to_blocks",
    "parse_plain_text_to_blocks",
]
