"""Structured text extraction preserving exact original wording, spans, bboxes, and reading order."""

from __future__ import annotations

import json
import re
from pathlib import Path

from tulisin.font_manager import MATH_SYMBOL_CHARS, SUBSCRIPT_MAP, SUPERSCRIPT_MAP
from tulisin.models import ExtractedPage, TextBlock, TextLine, TextSpan
from tulisin.pdf_reader import RawPDFPageData

_MATH_PATTERN = re.compile(r"[=≤≥≠≈<>+\-×÷−→←↔⌊⌋⌈⌉αβγδεζηθικλμνξπρστυφχψωΘΩ∅∞∑√]|O\([^)]+\)|Θ\([^)]+\)|Ω\([^)]+\)")


def _contains_math(text: str) -> bool:
    if any(ch in SUBSCRIPT_MAP or ch in SUPERSCRIPT_MAP for ch in text):
        return True
    if any(ch in MATH_SYMBOL_CHARS and ch not in "()-+/" for ch in text):
        return True
    return bool(_MATH_PATTERN.search(text))


def _is_bold_font(font_name: str, flags: int) -> bool:
    if flags & 16:  # PyMuPDF bold bit
        return True
    lower = font_name.lower()
    return any(tok in lower for tok in ("bold", "semibold", "demi", "heavy", "black", "-bd", "medium"))


def _is_italic_font(font_name: str, flags: int) -> bool:
    if flags & 2:  # PyMuPDF italic bit
        return True
    lower = font_name.lower()
    return any(tok in lower for tok in ("italic", "oblique"))


def _is_monospace_font(font_name: str, flags: int) -> bool:
    if flags & 8:
        return True
    lower = font_name.lower()
    return any(tok in lower for tok in ("mono", "code", "courier", "consolas"))


class TextExtractor:
    """Converts RawPDFPageData into an ordered ExtractedPage with exact span metadata."""

    def extract(self, raw_page: RawPDFPageData) -> ExtractedPage:
        blocks: list[TextBlock] = []
        block_counter = 0

        for raw_block in raw_page.text_dict.get("blocks", []):
            if raw_block.get("type") != 0:
                continue

            lines: list[TextLine] = []
            for raw_line in raw_block.get("lines", []):
                spans: list[TextSpan] = []
                for raw_span in raw_line.get("spans", []):
                    text = raw_span.get("text", "")
                    if not text:
                        continue
                    # Preserve exact characters; convert non-breaking spaces to normal spaces only for width math
                    font_name = str(raw_span.get("font", ""))
                    flags = int(raw_span.get("flags", 0))
                    bbox_raw = raw_span.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    origin_raw = raw_span.get("origin", (bbox_raw[0], bbox_raw[3]))

                    spans.append(
                        TextSpan(
                            text=text,
                            bbox=(
                                float(bbox_raw[0]),
                                float(bbox_raw[1]),
                                float(bbox_raw[2]),
                                float(bbox_raw[3]),
                            ),
                            origin=(float(origin_raw[0]), float(origin_raw[1])),
                            font_name=font_name,
                            font_size=float(raw_span.get("size", 10.0)),
                            flags=flags,
                            color=int(raw_span.get("color", 0)),
                            is_bold=_is_bold_font(font_name, flags),
                            is_italic=_is_italic_font(font_name, flags),
                            is_superscript=bool(flags & 1),
                            is_monospace=_is_monospace_font(font_name, flags),
                        )
                    )

                if spans and "".join(s.text for s in spans).strip():
                    if len(spans) >= 2:
                        non_ws = [s for s in spans if s.text.strip()]
                        if len(non_ws) >= 2:
                            dom_size = max(s.font_size for s in non_ws)
                            dom_spans = [s for s in non_ws if s.font_size >= dom_size * 0.95]
                            # Majority baseline origin[1] among dominant-sized spans
                            dom_orig_y = sorted(s.origin[1] for s in dom_spans)[len(dom_spans) // 2]
                            for sp in spans:
                                if sp.font_size <= dom_size * 0.88:
                                    if sp.origin[1] >= dom_orig_y + 1.2:
                                        sp.is_subscript = True
                                    elif sp.origin[1] <= dom_orig_y - 1.5:
                                        sp.is_superscript = True
                    lb = raw_line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    lines.append(
                        TextLine(
                            bbox=(float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3])),
                            spans=spans,
                        )
                    )

            if not lines:
                continue

            bb = raw_block.get("bbox", (0.0, 0.0, 0.0, 0.0))
            full_text = "\n".join(ln.text for ln in lines)
            blocks.append(
                TextBlock(
                    block_id=block_counter,
                    bbox=(float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])),
                    lines=lines,
                    role="body",
                    contains_math=_contains_math(full_text),
                )
            )
            block_counter += 1

        # Preserve natural reading order: top-to-bottom (with small y-tolerance), left-to-right
        blocks.sort(key=lambda b: (round(b.bbox[1] / 6.0), b.bbox[0]))
        for idx, blk in enumerate(blocks):
            blk.block_id = idx

        return ExtractedPage(
            page_number=raw_page.page_number,
            width_pt=raw_page.width_pt,
            height_pt=raw_page.height_pt,
            rotation=raw_page.rotation,
            blocks=blocks,
            raw_text=raw_page.raw_text,
            drawings_count=len(raw_page.drawings),
            images_count=len(raw_page.images),
        )

    @staticmethod
    def save_json(extracted_page: ExtractedPage, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(extracted_page.to_dict(), fh, indent=2, ensure_ascii=False)
        return output_path
