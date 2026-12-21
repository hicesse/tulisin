"""Pure-Python Word (.docx) converter plus optional LibreOffice bridge for .doc/.odt/.rtf."""

from __future__ import annotations

import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from tulisin.converters.text_markdown import (
    DocBlock,
    DocCell,
    DocRun,
    DocTable,
    paginate_doc_blocks,
)
from tulisin.models import ExtractedPage, PageLayout

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class ConversionDependencyError(RuntimeError):
    """Raised when an optional external converter (e.g., LibreOffice) is required but missing."""


def _wtag(name: str) -> str:
    return f"{_W_NS}{name}"


def _parse_docx_paragraph_ooxml(p_elem: ET.Element) -> DocBlock | None:
    style_val = ""
    has_numpr = False
    p_pr = p_elem.find(_wtag("pPr"))
    if p_pr is not None:
        p_style = p_pr.find(_wtag("pStyle"))
        if p_style is not None:
            style_val = (p_style.attrib.get(_wtag("val")) or "").lower()
        has_numpr = p_pr.find(_wtag("numPr")) is not None

    is_title = style_val in ("title",)
    is_h1 = style_val in ("heading1", "heading 1", "subtitle")
    is_h2 = style_val in ("heading2", "heading 2", "heading3", "heading 3", "heading4", "heading 4")
    is_list = has_numpr or "list" in style_val

    runs: list[DocRun] = []
    for child in p_elem.iter():
        if child.tag == _wtag("r"):
            r_pr = child.find(_wtag("rPr"))
            is_bold = is_title or is_h1 or is_h2
            is_italic = False
            is_sup = False
            is_sub = False
            if r_pr is not None:
                if r_pr.find(_wtag("b")) is not None:
                    b_val = r_pr.find(_wtag("b")).attrib.get(_wtag("val"), "true").lower()
                    is_bold = b_val not in ("0", "false", "off")
                if r_pr.find(_wtag("i")) is not None:
                    i_val = r_pr.find(_wtag("i")).attrib.get(_wtag("val"), "true").lower()
                    is_italic = i_val not in ("0", "false", "off")
                va = r_pr.find(_wtag("vertAlign"))
                if va is not None:
                    va_val = va.attrib.get(_wtag("val"), "").lower()
                    is_sup = va_val == "superscript"
                    is_sub = va_val == "subscript"

            parts: list[str] = []
            for r_child in child:
                if r_child.tag == _wtag("t") and r_child.text:
                    parts.append(r_child.text)
                elif r_child.tag == _wtag("tab"):
                    parts.append("    ")
                elif r_child.tag in (_wtag("br"), _wtag("cr")):
                    parts.append("\n")
            txt = "".join(parts)
            if txt:
                runs.append(
                    DocRun(
                        text=txt,
                        is_bold=is_bold,
                        is_italic=is_italic,
                        is_superscript=is_sup,
                        is_subscript=is_sub,
                    )
                )

    full_txt = "".join(r.text for r in runs).strip()
    if not full_txt:
        return None

    if is_list and not full_txt.startswith(("•", "-", "*")):
        runs.insert(0, DocRun("• "))

    if is_title:
        kind = "title"
    elif is_h1:
        kind = "heading"
    elif is_h2:
        kind = "subheading"
    elif is_list:
        kind = "list_item"
    elif "quote" in style_val:
        kind = "blockquote"
    else:
        kind = "body"
    return DocBlock(kind=kind, runs=runs)


def _parse_docx_table_ooxml(tbl_elem: ET.Element) -> DocBlock | None:
    rows: list[list[DocCell]] = []
    for r_idx, tr in enumerate(tbl_elem.findall(_wtag("tr"))):
        row_cells: list[DocCell] = []
        for tc in tr.findall(_wtag("tc")):
            col_span = 1
            tc_pr = tc.find(_wtag("tcPr"))
            if tc_pr is not None:
                gs = tc_pr.find(_wtag("gridSpan"))
                if gs is not None:
                    try:
                        col_span = max(1, int(gs.attrib.get(_wtag("val"), "1")))
                    except ValueError:
                        col_span = 1
            cell_runs: list[DocRun] = []
            for p_idx, p_elem in enumerate(tc.findall(_wtag("p"))):
                pb = _parse_docx_paragraph_ooxml(p_elem)
                if pb is None:
                    continue
                if cell_runs and p_idx > 0:
                    cell_runs.append(DocRun("\n"))
                cell_runs.extend(pb.runs)
            is_hdr = r_idx == 0
            if is_hdr:
                cell_runs = [
                    DocRun(
                        r.text,
                        is_bold=True,
                        is_italic=r.is_italic,
                        is_superscript=r.is_superscript,
                        is_subscript=r.is_subscript,
                    )
                    for r in cell_runs
                ]
            row_cells.append(DocCell(runs=cell_runs or [DocRun("")], col_span=col_span, is_header=is_hdr))
        if row_cells:
            rows.append(row_cells)
    if not rows:
        return None
    return DocBlock(kind="table", table=DocTable(rows=rows, has_header_row=len(rows) > 1))


def parse_docx_to_blocks(docx_path: str | Path) -> list[DocBlock]:
    """Parse a .docx document in exact body order using pure-Python OOXML parsing."""
    path = Path(docx_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"DOCX file not found: {path}")

    blocks: list[DocBlock] = []
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError(f"Invalid .docx archive (missing word/document.xml): {path}")
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    body = root.find(_wtag("body"))
    if body is None:
        return blocks

    for child in body:
        if child.tag == _wtag("p"):
            blk = _parse_docx_paragraph_ooxml(child)
            if blk is not None:
                blocks.append(blk)
        elif child.tag == _wtag("tbl"):
            tbl_blk = _parse_docx_table_ooxml(child)
            if tbl_blk is not None:
                blocks.append(tbl_blk)

    return blocks


def parse_docx_to_pages(
    docx_path: str | Path,
    *,
    page_numbers: bool = True,
    block_aware: bool = True,
) -> tuple[list[ExtractedPage], list[PageLayout]]:
    """Parse a .docx file directly into paginated A4 ExtractedPage/PageLayout pairs."""
    blocks = parse_docx_to_blocks(docx_path)
    return paginate_doc_blocks(blocks, page_numbers=page_numbers, block_aware=block_aware)


def convert_via_libreoffice(input_path: str | Path, output_dir: str | Path) -> Path:
    """Convert .doc/.odt/.rtf (or .docx with --engine libreoffice) to PDF via LibreOffice."""
    soffice = shutil.which("libreoffice") or shutil.which("soffice")
    if not soffice:
        raise ConversionDependencyError(
            f"LibreOffice (soffice) is required to convert {Path(input_path).suffix} files, "
            "but was not found on PATH. Install it with: "
            "`sudo apt install libreoffice` (Linux) or `brew install --cask libreoffice` (macOS), "
            "or convert the document to .docx / .pdf first."
        )

    src = Path(input_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(out_dir), str(src)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(
            f"LibreOffice conversion failed for {src} (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    out_pdf = out_dir / f"{src.stem}.pdf"
    if not out_pdf.exists():
        raise RuntimeError(f"LibreOffice finished without producing expected PDF: {out_pdf}")
    return out_pdf
