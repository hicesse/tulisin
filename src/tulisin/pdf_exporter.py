"""PDF exporter: packages high-resolution handwritten PNG pages into an A4 portrait PDF."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as rl_canvas


class PDFExporter:
    """Exports ordered PNG page images into an A4 PDF using ReportLab."""

    def export(
        self,
        image_source: str | Path | list[Path],
        output_pdf_path: str | Path,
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
