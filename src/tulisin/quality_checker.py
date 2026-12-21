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
_INLINE_REF_RE = re.compile(r"\[(\d{1,3})\]")
_REF_LINE_START_RE = re.compile(r"^\s*\[(\d{1,3})\]\s+")
_ARROW_PATH_NODE_RE = re.compile(r"\b([A-Z][0-9]?)\s*(?:->|→)\s*([A-Z][0-9]?)\b")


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
        *,
        defined_doc_references: set[int] | None = None,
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
        ghost_or_faded = bool(self.config.rendering.ghost_mode or self.config.rendering.trace_opacity < 0.99)
        empty_warnings = self._check_empty_regions(extracted, composed.image, ghost_or_faded=ghost_or_faded)

        # 5b. Advanced QA: knockout clipping, orphan references, diagram-vs-text labels, ink/whitespace density
        knockout_warnings = self._check_knockout_clipping(composed)
        orphan_ref_warnings = self._check_orphan_references(layout, extracted, defined_doc_references)
        diagram_mismatch_warnings = self._check_diagram_label_consistency(layout, extracted)
        ink_density_warnings, density_metrics = self._check_ink_density(
            extracted,
            composed.image,
            ghost_or_faded=ghost_or_faded,
        )
        density_metrics["knockout_zones_checked"] = len(composed.diagram_knockout_zones)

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
        elif (
            overflow_warnings
            or overlap_warnings
            or empty_warnings
            or knockout_warnings
            or orphan_ref_warnings
            or diagram_mismatch_warnings
            or ink_density_warnings
            or not_yet_hw > 0
        ):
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
            knockout_clipping_warnings=knockout_warnings,
            orphan_reference_warnings=orphan_ref_warnings,
            diagram_label_mismatch_warnings=diagram_mismatch_warnings,
            ink_density_warnings=ink_density_warnings,
            metrics=density_metrics,
        )

    @staticmethod
    def collect_document_defined_references(layouts: list[PageLayout]) -> set[int]:
        """Collect all bibliography/reference entry numbers '[k]' defined across a document."""
        defined: set[int] = set()
        for lay in layouts:
            for blk in lay.blocks:
                m = _REF_LINE_START_RE.match(blk.text)
                if m:
                    defined.add(int(m.group(1)))
        return defined

    @staticmethod
    def _check_knockout_clipping(composed: ComposedPageResult) -> list[str]:
        """Verify dashed-edge borderless white knockouts preserve clean perimeter clearance around label ink."""
        warnings: list[str] = []
        if not composed.diagram_knockout_zones:
            return warnings
        gray = composed.image.convert("L")
        w, h = gray.size
        for idx, (cx, cy, rx, ry) in enumerate(composed.diagram_knockout_zones):
            # Sample points along the outer knockout boundary ring (r ~ 0.92..1.0);
            # expect clean white halo around label core and non-empty label ink inside inner core.
            inner_dark = 0
            x0 = max(0, int(cx - rx * 0.65))
            x1 = min(w, int(cx + rx * 0.65))
            y0 = max(0, int(cy - ry * 0.65))
            y1 = min(h, int(cy + ry * 0.65))
            if x1 > x0 and y1 > y0:
                crop = gray.crop((x0, y0, x1, y1))
                inner_dark = sum(crop.histogram()[:235])
            if inner_dark < 6:
                warnings.append(
                    f"Knockout zone #{idx} at ({cx:.0f},{cy:.0f}) has unexpectedly low label ink ({inner_dark} px); possible over-clipping."
                )
        return warnings

    @staticmethod
    def _check_orphan_references(
        layout: PageLayout,
        extracted: ExtractedPage,
        defined_doc_references: set[int] | None,
    ) -> list[str]:
        """Detect orphan reference citations '[k]' or sequence gaps in reference sections."""
        warnings: list[str] = []
        page_defined: list[int] = []
        for blk in layout.blocks:
            m = _REF_LINE_START_RE.match(blk.text)
            if m:
                page_defined.append(int(m.group(1)))
        # Check sequence gaps when a page hosts a numbered reference list (>=2 entries)
        if len(page_defined) >= 2:
            ordered = sorted(set(page_defined))
            expected = list(range(ordered[0], ordered[-1] + 1))
            missing_seq = [k for k in expected if k not in ordered]
            if missing_seq:
                warnings.append(
                    f"Reference numbering gap on page {extracted.page_number}: missing entries {missing_seq}."
                )
        # Check inline citations against document-level defined references when bibliography exists
        if defined_doc_references:
            cited: set[int] = set()
            for blk in layout.blocks:
                if _REF_LINE_START_RE.match(blk.text):
                    continue
                for m in _INLINE_REF_RE.finditer(blk.text):
                    cited.add(int(m.group(1)))
            for cbox in layout.callouts:
                for blk in cbox.blocks:
                    for m in _INLINE_REF_RE.finditer(blk.text):
                        cited.add(int(m.group(1)))
            orphans = sorted(k for k in cited if k not in defined_doc_references)
            if orphans:
                warnings.append(
                    f"Orphan inline citation(s) on page {extracted.page_number} with no bibliography entry: {orphans}."
                )
        return warnings

    @staticmethod
    def _check_diagram_label_consistency(
        layout: PageLayout,
        extracted: ExtractedPage,
    ) -> list[str]:
        """Check whether explicit path expressions ('A -> B') on a diagram page match diagram node labels."""
        warnings: list[str] = []
        if not layout.diagrams:
            return warnings
        diag_node_labels: set[str] = set()
        for diag in layout.diagrams:
            if not diag.reconstructible or not diag.primitives:
                continue
            circles = [p for p in diag.primitives if p.kind == "circle"]
            labels = [p for p in diag.primitives if p.kind == "text_label" and p.label]
            for c in circles:
                cx = (c.bbox[0] + c.bbox[2]) * 0.5
                cy = (c.bbox[1] + c.bbox[3]) * 0.5
                rad = max(c.bbox[2] - c.bbox[0], c.bbox[3] - c.bbox[1]) * 0.5 + 4.0
                for lbl in labels:
                    lx = (lbl.bbox[0] + lbl.bbox[2]) * 0.5
                    ly = (lbl.bbox[1] + lbl.bbox[3]) * 0.5
                    if ((lx - cx) ** 2 + (ly - cy) ** 2) ** 0.5 <= rad:
                        diag_node_labels.add(lbl.label.strip())
        if len(diag_node_labels) < 2:
            return warnings
        # Only check explicit arrow-path tokens (e.g., "S -> A -> C -> T") in body/callout text
        text_nodes: set[str] = set()
        for blk in layout.blocks:
            for m in _ARROW_PATH_NODE_RE.finditer(blk.text):
                text_nodes.add(m.group(1))
                text_nodes.add(m.group(2))
        if not text_nodes:
            return warnings
        mismatched = sorted(n for n in text_nodes if n not in diag_node_labels)
        if mismatched:
            warnings.append(
                f"Text references path node(s) {mismatched} not found in page {extracted.page_number} diagram nodes {sorted(diag_node_labels)}."
            )
        return warnings

    @staticmethod
    def _check_ink_density(
        extracted: ExtractedPage,
        image: Image.Image,
        *,
        ghost_or_faded: bool = False,
    ) -> tuple[list[str], dict[str, float | int]]:
        """Detect abnormal ink/whitespace density and clipped margin ink near page borders."""
        warnings: list[str] = []
        gray = image.convert("L")
        w, h = gray.size
        total_px = max(1, w * h)
        # Use lighter threshold when ghost/faded trace mode is active
        ink_thresh = 246 if ghost_or_faded else 210
        hist = gray.histogram()
        ink_px = sum(hist[:ink_thresh])
        ink_pct = (ink_px / total_px) * 100.0
        whitespace_pct = 100.0 - ink_pct

        # Check 12px outer page rim for unintended clipped ink
        rim = max(6, int(round(min(w, h) * 0.005)))
        rim_ink = 0
        for box in ((0, 0, w, rim), (0, h - rim, w, h), (0, rim, rim, h - rim), (w - rim, rim, w, h - rim)):
            rim_ink += sum(gray.crop(box).histogram()[:ink_thresh])

        source_non_ws = sum(1 for ch in extracted.raw_text if not ch.isspace())
        if source_non_ws >= 60 and ink_pct < 0.08:
            warnings.append(
                f"Abnormally low ink density ({ink_pct:.3f}%) despite {source_non_ws} source characters."
            )
        if ink_pct > 28.0:
            warnings.append(
                f"Abnormally high ink density ({ink_pct:.2f}% > 28%); possible solid fill or heavy overlap."
            )
        if rim_ink > 25:
            warnings.append(
                f"Detected {rim_ink} ink pixels within {rim}px of outer page edge (possible margin clipping)."
            )

        return warnings, {
            "ink_density_pct": round(ink_pct, 3),
            "whitespace_pct": round(whitespace_pct, 3),
            "margin_ink_px": int(rim_ink),
        }

    @staticmethod
    def _check_empty_regions(
        extracted: ExtractedPage,
        image: Image.Image,
        *,
        ghost_or_faded: bool = False,
    ) -> list[str]:
        """Flag horizontal bands where the source had substantial text but rendered image is blank."""
        warnings: list[str] = []
        if not extracted.blocks:
            return warnings
        gray = image.convert("L")
        w, h = gray.size
        band_count = 4
        band_h = h // band_count
        pad_px = int(round(h * 0.06))
        ink_thresh = 246 if ghost_or_faded else 220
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
            dark_pixels = sum(hist[:ink_thresh])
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
