"""Automated quality checker for rendered handwritten pages."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image

from tulisin.config import AppConfig
from tulisin.font_manager import FontManager
from tulisin.models import (
    BBox,
    ExtractedPage,
    PageLayout,
    PageQualityReport,
    RenderedBox,
)
from tulisin.page_composer import ComposedPageResult

_WS_RE = re.compile(r"\s+")
_HYPHEN_BREAK_RE = re.compile(r"(?<=[A-Za-z0-9])-\s*\n\s*(?=[A-Za-z0-9])")


def _tokenize(text: str) -> list[str]:
    clean = text.replace("\u00a0", " ")
    clean = _HYPHEN_BREAK_RE.sub("-", clean).strip()
    if not clean:
        return []
    return _WS_RE.split(clean)


def _boxes_overlap(a: BBox, b: BBox, min_overlap_px: float = 4.0) -> bool:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    return (ix1 - ix0) > min_overlap_px and (iy1 - iy0) > min_overlap_px


class QualityChecker:
    """Runs deterministic layout, glyph, completeness, and image integrity checks."""

    def __init__(self, config: AppConfig, font_manager: FontManager) -> None:
        self.config = config
        self.font_manager = font_manager

    def check_page(
        self,
        extracted: ExtractedPage,
        layout: PageLayout,
        composed: ComposedPageResult,
    ) -> PageQualityReport:
        # 1. Missing extracted text check (multiset token comparison, exact preservation)
        expected_tokens = Counter(_tokenize(extracted.raw_text))
        if composed.removed_header_footer_entries:
            removed_tokens = Counter(
                _tokenize("\n".join(str(e.get("text", "")) for e in composed.removed_header_footer_entries))
            )
            for tok, r_count in removed_tokens.items():
                if tok in expected_tokens:
                    new_count = expected_tokens[tok] - r_count
                    if new_count > 0:
                        expected_tokens[tok] = new_count
                    else:
                        del expected_tokens[tok]
        rendered_tokens = Counter(_tokenize("\n".join(composed.rendered_text_chunks)))
        missing_tokens: list[str] = []
        for tok, count in expected_tokens.items():
            diff = count - rendered_tokens.get(tok, 0)
            if diff > 0:
                missing_tokens.extend([tok] * diff)

        # 2. Missing glyphs & fallback report
        missing_glyphs = self.font_manager.get_missing_glyphs_report()
        fallbacks_used = self.font_manager.get_fallbacks_report()

        # 3. Overflow warnings (canvas bounds + renderer-reported overflows)
        overflow_warnings = list(composed.overflow_warnings)
        pw, ph = self.config.page.width, self.config.page.height
        for rb in composed.rendered_boxes:
            if rb.bbox[0] < 0 or rb.bbox[1] < 0 or rb.bbox[2] > pw or rb.bbox[3] > ph:
                overflow_warnings.append(
                    f"{rb.element_id} extends outside page canvas ({[round(v, 1) for v in rb.bbox]} vs {pw}x{ph})."
                )

        # 4. Overlap warnings (pairwise check across distinct non-diagram rendered text boxes)
        overlap_warnings: list[str] = []
        boxes = [rb for rb in composed.rendered_boxes if rb.bbox[2] > rb.bbox[0] and rb.bbox[3] > rb.bbox[1]]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if _boxes_overlap(a.bbox, b.bbox, min_overlap_px=5.0):
                    overlap_warnings.append(
                        f"Overlap between {a.element_id} and {b.element_id}."
                    )

        # 5. Unexpected empty region check (compare Ink coverage in vertical bands where source had text)
        empty_warnings = self._check_empty_regions(extracted, composed.image)

        # 6. Output file integrity, dimensions, DPI check
        file_ok = False
        dims = composed.image.size
        dpi: tuple[float, float] = (float(self.config.page.dpi), float(self.config.page.dpi))
        out_str = str(composed.output_path) if composed.output_path else ""
        if composed.output_path and composed.output_path.exists():
            try:
                with Image.open(composed.output_path) as im:
                    dims = im.size
                    raw_dpi = im.info.get("dpi", (self.config.page.dpi, self.config.page.dpi))
                    dpi = (float(raw_dpi[0]), float(raw_dpi[1]))
                    im.load()
                file_ok = (
                    dims == (pw, ph)
                    and abs(dpi[0] - self.config.page.dpi) < 1.5
                    and abs(dpi[1] - self.config.page.dpi) < 1.5
                )
            except Exception:
                file_ok = False
        else:
            file_ok = dims == (pw, ph)

        not_yet_hw = sum(1 for d in layout.diagrams if d.status != "HANDWRITTEN")

        if missing_glyphs or not file_ok or len(missing_tokens) > 0:
            status = "FAILED" if (not file_ok or missing_glyphs) else "WARNING"
        elif overflow_warnings or overlap_warnings or empty_warnings or not_yet_hw > 0:
            status = "WARNING"
        else:
            status = "SUCCESS"

        return PageQualityReport(
            page_number=extracted.page_number,
            text_blocks=len(extracted.blocks),
            missing_extracted_tokens=missing_tokens,
            missing_glyphs=missing_glyphs,
            fallbacks_used=fallbacks_used,
            overflow_warnings=overflow_warnings,
            overlap_warnings=overlap_warnings,
            empty_region_warnings=empty_warnings,
            tables_detected=len(layout.tables),
            diagrams_detected=len(layout.diagrams),
            diagrams_not_yet_handwritten=not_yet_hw,
            image_dimensions=dims,
            image_dpi=dpi,
            output_file=out_str,
            file_integrity_ok=file_ok,
            rendering_status=status,
            font_distribution=self.font_manager.get_font_distribution_report(),
            rendering_mode="natural" if self.config.is_natural_mode() else "consistent",
        )

    @staticmethod
    def _check_empty_regions(extracted: ExtractedPage, image: Image.Image) -> list[str]:
        """Flag horizontal bands where the source had substantial text but rendered image is blank."""
        warnings: list[str] = []
        if not extracted.blocks:
            return warnings
        gray = image.convert("L")
        w, h = gray.size
        band_count = 4
        band_h = h // band_count
        pad_px = int(round(h * 0.06))
        for b_idx in range(band_count):
            y0_pt = (b_idx / band_count) * extracted.height_pt
            y1_pt = ((b_idx + 1) / band_count) * extracted.height_pt
            source_chars = sum(
                len(blk.text.strip())
                for blk in extracted.blocks
                if y0_pt <= ((blk.bbox[1] + blk.bbox[3]) * 0.5) < y1_pt
            )
            if source_chars < 40:
                continue
            py0 = max(0, b_idx * band_h - pad_px)
            py1 = min(h, (b_idx + 1) * band_h + pad_px)
            crop = gray.crop((0, py0, w, py1))
            hist = crop.histogram()
            dark_pixels = sum(hist[:220])
            if dark_pixels < 100:
                warnings.append(
                    f"Vertical band {b_idx + 1}/{band_count} appears unexpectedly blank despite {source_chars} source chars."
                )
        return warnings

    @staticmethod
    def save_report(report: PageQualityReport, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2, ensure_ascii=False)
        return output_path
