"""PyMuPDF wrapper for reading PDF pages, vector drawings, tables, and embedded images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf


@dataclass
class RawPDFPageData:
    page_number: int  # 1-indexed
    width_pt: float
    height_pt: float
    rotation: int
    text_dict: dict[str, Any]
    raw_text: str
    drawings: list[dict[str, Any]]
    images: list[dict[str, Any]]
    raw_tables: list[dict[str, Any]]


class PDFReader:
    """Context-managed PDF reader built on PyMuPDF."""

    def __init__(self, pdf_path: str | Path) -> None:
        self.pdf_path = Path(pdf_path).resolve()
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"Input PDF not found: {self.pdf_path}")
        self._doc: pymupdf.Document | None = None

    def open(self) -> "PDFReader":
        if self._doc is None:
            self._doc = pymupdf.open(self.pdf_path)
        return self

    def close(self) -> None:
        if self._doc is not None:
            self._doc.close()
            self._doc = None

    def __enter__(self) -> "PDFReader":
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def doc(self) -> pymupdf.Document:
        if self._doc is None:
            raise RuntimeError("PDFReader must be used as a context manager.")
        return self._doc

    @property
    def page_count(self) -> int:
        return len(self.doc)

    def get_metadata(self) -> dict[str, Any]:
        first_rect = self.doc[0].rect if self.page_count > 0 else pymupdf.Rect(0, 0, 0, 0)
        return {
            "path": str(self.pdf_path),
            "page_count": self.page_count,
            "metadata": dict(self.doc.metadata or {}),
            "first_page_size_pt": [round(first_rect.width, 2), round(first_rect.height, 2)],
        }

    def read_page(self, page_number: int) -> RawPDFPageData:
        """Read all structured data from a 1-indexed PDF page."""
        if page_number < 1 or page_number > self.page_count:
            raise ValueError(f"Page {page_number} out of range (1..{self.page_count}).")

        page = self.doc[page_number - 1]
        flags = pymupdf.TEXTFLAGS_DICT | pymupdf.TEXT_PRESERVE_WHITESPACE
        text_dict = page.get_text("dict", flags=flags)
        raw_text = page.get_text("text")
        drawings = page.get_drawings()

        images: list[dict[str, Any]] = []
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            rects = page.get_image_rects(xref)
            for rect in rects:
                images.append(
                    {
                        "xref": xref,
                        "bbox": [rect.x0, rect.y0, rect.x1, rect.y1],
                        "width": img_info[2],
                        "height": img_info[3],
                    }
                )

        raw_tables: list[dict[str, Any]] = []
        table_finder = page.find_tables()
        for t_idx, tbl in enumerate(getattr(table_finder, "tables", None) or []):
            rows_meta: list[list[dict[str, Any]]] = []
            extracted_rows = tbl.extract()
            for r_idx, row_obj in enumerate(tbl.rows):
                row_cells: list[dict[str, Any]] = []
                row_texts = extracted_rows[r_idx] if r_idx < len(extracted_rows) else []
                for c_idx, cell_rect in enumerate(row_obj.cells):
                    cell_text = row_texts[c_idx] if c_idx < len(row_texts) else ""
                    if cell_rect is None:
                        continue
                    row_cells.append(
                        {
                            "row": r_idx,
                            "col": c_idx,
                            "bbox": [float(cell_rect[0]), float(cell_rect[1]), float(cell_rect[2]), float(cell_rect[3])],
                            "text": cell_text or "",
                        }
                    )
                rows_meta.append(row_cells)

            raw_tables.append(
                {
                    "table_id": t_idx,
                    "bbox": [float(tbl.bbox[0]), float(tbl.bbox[1]), float(tbl.bbox[2]), float(tbl.bbox[3])],
                    "row_count": tbl.row_count,
                    "col_count": tbl.col_count,
                    "rows": rows_meta,
                }
            )

        return RawPDFPageData(
            page_number=page_number,
            width_pt=float(page.rect.width),
            height_pt=float(page.rect.height),
            rotation=int(page.rotation),
            text_dict=text_dict,
            raw_text=raw_text,
            drawings=drawings,
            images=images,
            raw_tables=raw_tables,
        )

    def rasterize_region(self, page_number: int, bbox_pt: tuple[float, float, float, float], dpi: int = 300) -> bytes:
        """Render a cropped PDF region to PNG bytes (used only for NOT YET HANDWRITTEN complex diagram layers)."""
        page = self.doc[page_number - 1]
        clip = pymupdf.Rect(*bbox_pt)
        pix = page.get_pixmap(clip=clip, dpi=dpi, alpha=False)
        return pix.tobytes("png")
