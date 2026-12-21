"""Structured data models for PDF extraction, layout analysis, rendering, and QA."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


BBox = tuple[float, float, float, float]


@dataclass
class TextSpan:
    text: str
    bbox: BBox
    origin: tuple[float, float]
    font_name: str
    font_size: float
    flags: int
    color: int
    is_bold: bool = False
    is_italic: bool = False
    is_superscript: bool = False
    is_subscript: bool = False
    is_monospace: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TextLine:
    bbox: BBox
    spans: list[TextSpan] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.spans)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "text": self.text,
            "spans": [s.to_dict() for s in self.spans],
        }


@dataclass
class TextBlock:
    block_id: int
    bbox: BBox
    lines: list[TextLine] = field(default_factory=list)
    role: str = "body"  # eyebrow, title, subtitle, heading, subheading, body, list_item, math, footer, callout_body
    contains_math: bool = False
    has_left_accent: bool = False

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def max_font_size(self) -> float:
        sizes = [s.font_size for line in self.lines for s in line.spans if s.text.strip()]
        return max(sizes) if sizes else 10.0

    @property
    def avg_font_size(self) -> float:
        sizes = [s.font_size for line in self.lines for s in line.spans if s.text.strip()]
        return sum(sizes) / len(sizes) if sizes else 10.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "bbox": list(self.bbox),
            "role": self.role,
            "contains_math": self.contains_math,
            "has_left_accent": self.has_left_accent,
            "text": self.text,
            "lines": [line.to_dict() for line in self.lines],
        }


@dataclass
class TableCell:
    row: int
    col: int
    bbox: BBox
    text: str
    spans: list[TextSpan] = field(default_factory=list)
    is_header: bool = False
    is_bold: bool = False
    col_span: int = 1
    align: str = "left"

    def to_dict(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "col": self.col,
            "bbox": list(self.bbox),
            "text": self.text,
            "is_header": self.is_header,
            "is_bold": self.is_bold,
            "col_span": self.col_span,
            "align": self.align,
        }


@dataclass
class TableRegion:
    table_id: int
    bbox: BBox
    num_rows: int
    num_cols: int
    col_edges: list[float]
    row_edges: list[float]
    cells: list[TableCell] = field(default_factory=list)
    has_header_row: bool = False
    source: str = "auto"  # auto | override

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_id": self.table_id,
            "bbox": list(self.bbox),
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
            "col_edges": self.col_edges,
            "row_edges": self.row_edges,
            "has_header_row": self.has_header_row,
            "source": self.source,
            "cells": [c.to_dict() for c in self.cells],
        }


@dataclass
class CalloutBox:
    box_id: int
    bbox: BBox
    blocks: list[TextBlock] = field(default_factory=list)
    has_left_accent: bool = False
    is_banner: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "box_id": self.box_id,
            "bbox": list(self.bbox),
            "has_left_accent": self.has_left_accent,
            "is_banner": self.is_banner,
            "blocks": [b.to_dict() for b in self.blocks],
        }


@dataclass
class HorizontalRule:
    bbox: BBox
    thickness: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {"bbox": list(self.bbox), "thickness": self.thickness}


@dataclass
class DiagramPrimitive:
    kind: str  # line, polyline, rect, circle, polygon, arrow, text_label
    points: list[tuple[float, float]] = field(default_factory=list)
    bbox: BBox = (0.0, 0.0, 0.0, 0.0)
    label: str = ""
    dashed: bool = False
    stroke_width: float = 1.5
    fill_white: bool = False
    highlighted: bool = False
    is_bold: bool = False
    font_size_pt: float = 0.0
    align: str = "center"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiagramRegion:
    diagram_id: int
    bbox: BBox
    reconstructible: bool = False
    status: str = "NOT YET HANDWRITTEN"  # HANDWRITTEN | NOT YET HANDWRITTEN
    primitives: list[DiagramPrimitive] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagram_id": self.diagram_id,
            "bbox": list(self.bbox),
            "reconstructible": self.reconstructible,
            "status": self.status,
            "reason": self.reason,
            "primitives": [p.to_dict() for p in self.primitives],
        }


@dataclass
class ExtractedPage:
    page_number: int  # 1-indexed
    width_pt: float
    height_pt: float
    rotation: int
    blocks: list[TextBlock] = field(default_factory=list)
    raw_text: str = ""
    drawings_count: int = 0
    images_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "width_pt": self.width_pt,
            "height_pt": self.height_pt,
            "rotation": self.rotation,
            "raw_text": self.raw_text,
            "drawings_count": self.drawings_count,
            "images_count": self.images_count,
            "blocks": [b.to_dict() for b in self.blocks],
        }


@dataclass
class PageLayout:
    page_number: int
    width_pt: float
    height_pt: float
    tables: list[TableRegion] = field(default_factory=list)
    callouts: list[CalloutBox] = field(default_factory=list)
    diagrams: list[DiagramRegion] = field(default_factory=list)
    rules: list[HorizontalRule] = field(default_factory=list)
    header_blocks: list[TextBlock] = field(default_factory=list)
    blocks: list[TextBlock] = field(default_factory=list)
    footer_blocks: list[TextBlock] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "width_pt": self.width_pt,
            "height_pt": self.height_pt,
            "tables": [t.to_dict() for t in self.tables],
            "callouts": [c.to_dict() for c in self.callouts],
            "diagrams": [d.to_dict() for d in self.diagrams],
            "rules": [r.to_dict() for r in self.rules],
            "header_blocks": [h.to_dict() for h in self.header_blocks],
            "blocks": [b.to_dict() for b in self.blocks],
            "footer_blocks": [b.to_dict() for b in self.footer_blocks],
        }


@dataclass
class RenderedBox:
    element_type: str
    element_id: str
    bbox: BBox
    container_bbox: BBox | None = None
    text: str = ""
    overflowed: bool = False
    overflow_detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageQualityReport:
    page_number: int
    text_blocks: int
    missing_extracted_tokens: list[str]
    missing_glyphs: list[dict[str, Any]]
    fallbacks_used: list[dict[str, Any]]
    overflow_warnings: list[str]
    overlap_warnings: list[str]
    empty_region_warnings: list[str]
    tables_detected: int
    diagrams_detected: int
    diagrams_not_yet_handwritten: int
    image_dimensions: tuple[int, int]
    image_dpi: tuple[float, float]
    output_file: str
    file_integrity_ok: bool
    rendering_status: str  # SUCCESS | WARNING | FAILED
    font_distribution: dict[str, dict[str, Any]] = field(default_factory=dict)
    rendering_mode: str = "natural"
    knockout_clipping_warnings: list[str] = field(default_factory=list)
    orphan_reference_warnings: list[str] = field(default_factory=list)
    diagram_label_mismatch_warnings: list[str] = field(default_factory=list)
    ink_density_warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    disclaimer: str = (
        "Automated rendering checks verify layout/glyph metrics only; "
        "they do NOT verify semantic accuracy or replace independent visual review."
    )

    def format_summary(self) -> str:
        lines = [
            f"Page: {self.page_number:02d} (mode={self.rendering_mode})",
            f"Text blocks: {self.text_blocks}",
            f"Missing extracted tokens: {len(self.missing_extracted_tokens)}",
            f"Missing glyphs: {len(self.missing_glyphs)}",
            f"Fallback glyphs used: {len(self.fallbacks_used)} distinct",
            f"Overflow warnings: {len(self.overflow_warnings)}",
            f"Overlap warnings: {len(self.overlap_warnings)}",
            f"Empty region warnings: {len(self.empty_region_warnings)}",
            f"Tables detected: {self.tables_detected}",
            f"Diagrams detected: {self.diagrams_detected}"
            + (
                f" ({self.diagrams_not_yet_handwritten} NOT YET HANDWRITTEN)"
                if self.diagrams_not_yet_handwritten
                else ""
            ),
            f"Image dimensions: {self.image_dimensions[0]}x{self.image_dimensions[1]} @ {int(round(self.image_dpi[0]))} DPI",
            f"Output file: {self.output_file} (integrity={'OK' if self.file_integrity_ok else 'FAIL'})",
            f"Rendering status: {self.rendering_status}",
            f"Note: {self.disclaimer}",
        ]
        if self.font_distribution:
            dist_parts = [
                f"{k}={v['char_pct']:.1f}% ({v['lines']} lines, {v['chars']} chars)"
                for k, v in self.font_distribution.items()
            ]
            lines.append(f"Font distribution: {', '.join(dist_parts)}")
        if self.fallbacks_used:
            fb_str = ", ".join(
                f"{item['char']}({item['codepoint']}->{item['strategy']}:{item['count']}x)"
                for item in self.fallbacks_used
            )
            lines.append(f"Fallbacks detail: {fb_str}")
        if self.missing_glyphs:
            mg_str = ", ".join(f"{m['char']}({m['codepoint']})" for m in self.missing_glyphs)
            lines.append(f"Missing glyphs detail: {mg_str}")
        for w in self.overflow_warnings:
            lines.append(f"  [OVERFLOW] {w}")
        for w in self.overlap_warnings:
            lines.append(f"  [OVERLAP] {w}")
        for w in self.empty_region_warnings:
            lines.append(f"  [EMPTY] {w}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
