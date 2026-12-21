"""PDF exporter: packages high-resolution handwritten PNG pages into an A4 portrait PDF."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as rl_canvas


class PDFExporter:
    """Exports ordered PNG page images into an A4 PDF (ReportLab RGB default or opt-in lossless 8-bit grayscale)."""

    def export(
        self,
        image_source: str | Path | list[Path],
        output_pdf_path: str | Path,
        *,
        grayscale: bool = False,
    ) -> tuple[Path, int]:
        if isinstance(image_source, list):
            image_paths = [Path(p).resolve() for p in image_source]
        else:
            src = Path(image_source).resolve()
            if src.is_file():
                image_paths = [src]
            elif src.is_dir():
                image_paths = sorted(p for p in src.iterdir() if p.suffix.lower() == ".png")
            else:
                raise FileNotFoundError(f"Image source not found: {src}")

        if not image_paths:
            raise ValueError(f"No PNG images found to export from {image_source}")

        out_path = Path(output_pdf_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        page_w, page_h = A4  # 595.2756 x 841.8898 pt

        if grayscale:
            # Lossless 8-bit grayscale PNG/Flate stream via PyMuPDF (~55% smaller at 300 DPI)
            doc = pymupdf.open()
            try:
                for img_path in image_paths:
                    with Image.open(img_path) as im:
                        gray = im.convert("L")
                        buf = io.BytesIO()
                        gray.save(buf, format="PNG", optimize=True)
                    page = doc.new_page(width=page_w, height=page_h)
                    page.insert_image(pymupdf.Rect(0, 0, page_w, page_h), stream=buf.getvalue(), keep_proportion=True)
                doc.save(str(out_path), deflate=True, garbage=3)
            finally:
                doc.close()
            return out_path, len(image_paths)

        c = rl_canvas.Canvas(str(out_path), pagesize=A4)

        for img_path in image_paths:
            with Image.open(img_path) as im:
                im.verify()
            c.drawImage(
                ImageReader(str(img_path)),
                0,
                0,
                width=page_w,
                height=page_h,
                preserveAspectRatio=True,
                anchor="c",
            )
            c.showPage()

        c.save()
        return out_path, len(image_paths)
