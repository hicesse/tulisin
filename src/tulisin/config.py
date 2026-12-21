"""Typed configuration loading, package font resolution, and presets for tulisin."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
BUNDLED_FONTS_DIR = PACKAGE_DIR / "assets" / "fonts"

# Candidate system math/Unicode fallback fonts discovered automatically across OSes.
DEFAULT_SYSTEM_FALLBACK_FONTS: tuple[str, ...] = (
    # Linux (Debian/Ubuntu/Fedora/Arch)
    "/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansSymbols-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansMath-Regular.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/STIXTwoMath.otf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/DejaVuSans.ttf",
    # Windows
    "C:/Windows/Fonts/cambria.ttc",
    "C:/Windows/Fonts/seguisym.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


def discover_fallback_fonts(configured: list[str] | None = None) -> list[str]:
    """Return existing math/Unicode fallback font paths, preserving user order."""
    candidates: list[str] = []
    if configured:
        candidates.extend(configured)
    for sys_path in DEFAULT_SYSTEM_FALLBACK_FONTS:
        if sys_path not in candidates:
            candidates.append(sys_path)
    return [p for p in candidates if Path(p).exists()]


@dataclass
class FallbackFontMetricSpec:
    optical_scale: float = 0.94
    y_offset_ratio: float = 0.0


def _default_fallback_metrics() -> dict[str, FallbackFontMetricSpec]:
    """Calibrated per-font optical scale & vertical offset ratios relative to Architects Daughter.

    Empirically verified on 32px baselines: NotoSansMath and DejaVuSans already align within
    <= 1px at optical_scale=0.94 and y_offset_ratio=0.0, so their offsets are intentionally 0.0.
    """
    return {
        "notosansmath": FallbackFontMetricSpec(optical_scale=0.94, y_offset_ratio=0.0),
        "dejavusans": FallbackFontMetricSpec(optical_scale=0.94, y_offset_ratio=0.0),
        "notosanssymbols-": FallbackFontMetricSpec(optical_scale=0.94, y_offset_ratio=0.0),
        "notosanssymbols2": FallbackFontMetricSpec(optical_scale=0.78, y_offset_ratio=0.0),
        "stixtwomath": FallbackFontMetricSpec(optical_scale=0.96, y_offset_ratio=0.0),
        "cambria": FallbackFontMetricSpec(optical_scale=0.96, y_offset_ratio=0.0),
        "seguisym": FallbackFontMetricSpec(optical_scale=0.92, y_offset_ratio=0.0),
    }


@dataclass
class FontConfig:
    family: str = "Architects Daughter"
    path: str = "assets/fonts/ArchitectsDaughter-Regular.ttf"
    body_size: int = 28
    heading_size: int = 35
    table_size: int = 25
    title_size: int = 52
    eyebrow_size: int = 24
    footer_size: int = 23
    size_scale: float = 0.90
    min_size: int = 22
    max_size: int = 62
    bold_stroke_offset: float = 0.65
    fallback_fonts: list[str] = field(default_factory=lambda: list(DEFAULT_SYSTEM_FALLBACK_FONTS))
    fallback_metrics: dict[str, FallbackFontMetricSpec] = field(default_factory=_default_fallback_metrics)
    auto_normalize_fallbacks: bool = False


@dataclass
class SecondaryFontSpec:
    family: str
    path: str
    optical_scale: float = 1.0


@dataclass
class SecondaryFontsConfig:
    enabled: bool = True
    distribution: dict[str, float] = field(
        default_factory=lambda: {
            "architects_daughter": 0.80,
            "caveat": 0.12,
            "patrick_hand": 0.08,
        }
    )
    fonts: dict[str, SecondaryFontSpec] = field(
        default_factory=lambda: {
            "caveat": SecondaryFontSpec(
                family="Caveat",
                path="assets/fonts/Caveat-Regular.ttf",
                optical_scale=1.20,
            ),
            "patrick_hand": SecondaryFontSpec(
                family="Patrick Hand",
                path="assets/fonts/PatrickHand-Regular.ttf",
                optical_scale=1.04,
            ),
        }
    )


@dataclass
class RotationConfig:
    body_text: float = 0.45
    headings: float = 0.25
    table_text: float = 0.15
    math: float = 0.0

    def for_category(self, category: str) -> float:
        return float(getattr(self, category, self.body_text))


@dataclass
class MarginsConfig:
    top: int = 110
    right: int = 110
    bottom: int = 110
    left: int = 110


@dataclass
class PageConfig:
    width: int = 2480
    height: int = 3508
    dpi: int = 300
    background: str = "#FFFFFF"
    ink: str = "#000000"
    orientation: str = "portrait"
    margins: MarginsConfig = field(default_factory=MarginsConfig)


@dataclass
class HandwritingConfig:
    enabled: bool = True
    mode: str = "natural"  # "natural" | "consistent" | "minimal"
    baseline_variation: float = 1.6
    baseline_wave_frequency: float = 0.72
    micro_jitter: float = 0.25
    base_char_spacing: float = 0.55
    character_spacing_variation: float = 0.8
    word_spacing_variation: float = 1.2
    line_position_variation: float = 1.1
    line_spacing_variation: float = 0.7
    size_variation: float = 0.035
    width_variation: float = 0.025
    rotation_variation: float = 0.2
    stroke_wobble: float = 1.5
    line_thickness_variation: float = 0.22
    random_seed: int = 42


@dataclass
class RenderingConfig:
    preserve_layout: bool = True
    render_tables: bool = True
    render_diagrams: bool = True
    create_debug_images: bool = False
    line_height_multiplier: float = 1.36
    table_cell_padding_x: int = 18
    table_cell_padding_y: int = 15
    table_overrides_path: str | None = None
    max_diagram_primitives: int = 200
    # Opt-in Module 1 (Anti-aliasing & Sharpness)
    diagram_supersample: int = 1  # 1 = default baseline; 2 = 2x LANCZOS supersampling
    text_supersample: int = 1     # 1 = default baseline (recommended); 2 = opt-in tile supersampling
    soft_luminance_clamp: bool = False
    # Opt-in Module 4 (Copy/Tracing guide mode)
    trace_opacity: float = 1.0    # 0.05..1.0; < 1.0 fades ink for paper tracing
    ghost_mode: bool = False      # Light blue-gray guide layer for manual copying
    ghost_color: str = "#8FA8C8"
    # Opt-in Module 5 (Layout & PDF compactness)
    block_aware_pagination: bool = True
    grayscale_pdf: bool = False


@dataclass
class MathNumberLockConfig:
    """Separates rotation/spacing/baseline stability for numbers, indices, and math operators from prose tilt."""

    enabled: bool = True
    lock_rotation: bool = True
    lock_spacing: bool = True
    lock_baseline: bool = True


@dataclass
class NaturalPhysicsConfig:
    """Opt-in controlled physics-based handwriting realism (disabled by default to preserve preset baselines)."""

    enabled: bool = False
    baseline_sag_px: float = 1.6
    fatigue_enabled: bool = True
    fatigue_word_spacing_decay: float = 0.05
    fatigue_ink_pressure_fade: float = 0.08
    per_block_subseed: bool = True
    table_ref_micro_variation: bool = True
    diagram_cohesion: bool = True


@dataclass
class HumanLayoutConfig:
    """Opt-in Stage-2 human-like layout, punctuation, directional stroke, and cross-page fatigue controls."""

    enabled: bool = False
    margin_drift_mm: float = 1.2
    paragraph_lead_in_mm: float = 1.5
    punctuation_micro_variation: bool = True
    directional_graph_stroke: bool = True
    cross_page_fatigue: bool = True
    cross_page_fatigue_cap: float = 0.35


@dataclass
class DiagramExportConfig:
    """Opt-in separate vector diagram export (SVG/PDF) with optional grid and node indices."""

    export_svg: bool = False
    export_pdf: bool = False
    include_grid: bool = False
    grid_step_pt: float = 20.0
    include_node_indices: bool = False


@dataclass
class NaturalDiagramModeConfig:
    enabled: bool = True
    seed: int = 101
    node_irregularity: float = 0.055
    line_wobble: float = 2.6
    dash_variation: float = 0.28
    stroke_variation: float = 0.30
    position_jitter: float = 4.5
    arrow_variation: float = 0.14
    independent_concentric: bool = True
    outer_stroke_scale: float = 1.18
    inner_stroke_scale: float = 0.50
    outer_irregularity_scale: float = 1.40
    inner_irregularity_scale: float = 1.05
    concentric_center_jitter: float = 1.8
    concentric_min_gap_px: float = 4.2
    inline_edge_label_knockout: bool = True


@dataclass
class NaturalOrientationConfig:
    enabled: bool = True
    seed: int = 202
    char_rotation_max: float = 0.55
    char_rotation_prob: float = 0.45
    word_rotation_max: float = 0.72
    line_rotation_max: float = 0.38
    max_combined_rotation: float = 1.65
    protect_math: bool = True


@dataclass
class NaturalSpacingConfig:
    enabled: bool = True
    seed: int = 303
    char_min_mult: float = 0.92
    char_max_mult: float = 1.12
    word_min_mult: float = 0.82
    word_max_mult: float = 1.32
    line_min_mult: float = 0.95
    line_max_mult: float = 1.07
    occasional_prob: float = 0.20
    drift_compensation: float = 0.35
    apply_to_tables: bool = False


@dataclass
class NaturalFontConsistencyConfig:
    enabled: bool = True
    lock_tables: bool = True
    lock_references: bool = True
    preferred_font: str = "architects_daughter"


@dataclass
class HeaderFooterCleanupConfig:
    enabled: bool = False
    remove_decorative_headers: bool = False
    remove_decorative_footers: bool = False
    preserve_page_numbers: bool = True
    remove_decorative_rules: bool = False
    # Empty list means "remove all running header/footer blocks" when enabled.
    # Non-empty list restricts removal to blocks matching any case-insensitive substring or regex.
    header_patterns: list[str] = field(default_factory=list)
    footer_patterns: list[str] = field(default_factory=list)


@dataclass
class PathsConfig:
    output_images: str = "tulisin_output/images"
    output_pdf: str = "tulisin_output/pdf"
    output_debug: str = "tulisin_output/debug"


@dataclass
class AppConfig:
    font: FontConfig = field(default_factory=FontConfig)
    secondary_fonts: SecondaryFontsConfig = field(default_factory=SecondaryFontsConfig)
    rotation: RotationConfig = field(default_factory=RotationConfig)
    page: PageConfig = field(default_factory=PageConfig)
    handwriting: HandwritingConfig = field(default_factory=HandwritingConfig)
    rendering: RenderingConfig = field(default_factory=RenderingConfig)
    natural_diagram_mode: NaturalDiagramModeConfig = field(default_factory=NaturalDiagramModeConfig)
    natural_orientation: NaturalOrientationConfig = field(default_factory=NaturalOrientationConfig)
    natural_spacing: NaturalSpacingConfig = field(default_factory=NaturalSpacingConfig)
    natural_font_consistency: NaturalFontConsistencyConfig = field(default_factory=NaturalFontConsistencyConfig)
    math_number_lock: MathNumberLockConfig = field(default_factory=MathNumberLockConfig)
    natural_physics: NaturalPhysicsConfig = field(default_factory=NaturalPhysicsConfig)
    human_layout: HumanLayoutConfig = field(default_factory=HumanLayoutConfig)
    diagram_export: DiagramExportConfig = field(default_factory=DiagramExportConfig)
    header_footer_cleanup: HeaderFooterCleanupConfig = field(default_factory=HeaderFooterCleanupConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    base_dir: Path = field(default_factory=Path.cwd)

    def resolve_path(self, raw_path: str | Path) -> Path:
        """Resolve path relative to base_dir, falling back to bundled package assets."""
        p = Path(raw_path)
        if p.is_absolute():
            return p
        candidate = (self.base_dir / p).resolve()
        if candidate.exists():
            return candidate
        pkg_candidate = (PACKAGE_DIR / p).resolve()
        if pkg_candidate.exists():
            return pkg_candidate
        # Also handle plain filenames inside bundled fonts dir
        font_candidate = (BUNDLED_FONTS_DIR / p.name).resolve()
        if p.parts and p.parts[0] == "assets" and font_candidate.exists():
            return font_candidate
        return candidate

    def is_natural_mode(self) -> bool:
        return (
            self.handwriting.enabled
            and self.handwriting.mode.lower() == "natural"
            and self.secondary_fonts.enabled
        )


def apply_preset(cfg: AppConfig, preset: str) -> AppConfig:
    """Return a copy of ``cfg`` tuned to a named rendering preset.

    Presets:
    - ``natural``: Default organic multi-font handwriting, independent concentric rings,
      inline dashed-edge knockouts, 3-level rotation, non-uniform spacing, and table/reference locking.
    - ``consistent``: Single-font Architects Daughter with gentle natural baseline/stroke jitter.
    - ``minimal``: Clean uniform Architects Daughter with minimal wobble and zero rotation.
    """
    out = copy.deepcopy(cfg)
    key = preset.strip().lower()
    if key == "natural":
        out.handwriting.enabled = True
        out.handwriting.mode = "natural"
        out.secondary_fonts.enabled = True
        out.natural_diagram_mode.enabled = True
        out.natural_diagram_mode.independent_concentric = True
        out.natural_diagram_mode.inline_edge_label_knockout = True
        out.natural_orientation.enabled = True
        out.natural_spacing.enabled = True
        out.natural_font_consistency.enabled = True
        out.natural_font_consistency.lock_tables = True
        out.natural_font_consistency.lock_references = True
    elif key == "consistent":
        out.handwriting.enabled = True
        out.handwriting.mode = "consistent"
        out.secondary_fonts.enabled = False
        out.natural_diagram_mode.enabled = False
        out.natural_diagram_mode.independent_concentric = False
        out.natural_diagram_mode.inline_edge_label_knockout = True
        out.natural_orientation.enabled = False
        out.natural_spacing.enabled = False
        out.natural_font_consistency.enabled = False
    elif key == "minimal":
        out.handwriting.enabled = True
        out.handwriting.mode = "minimal"
        out.handwriting.baseline_variation = 0.25
        out.handwriting.micro_jitter = 0.0
        out.handwriting.character_spacing_variation = 0.0
        out.handwriting.word_spacing_variation = 0.0
        out.handwriting.line_position_variation = 0.0
        out.handwriting.line_spacing_variation = 0.0
        out.handwriting.size_variation = 0.0
        out.handwriting.width_variation = 0.0
        out.handwriting.stroke_wobble = 0.45
        out.handwriting.line_thickness_variation = 0.0
        out.rotation = RotationConfig(body_text=0.0, headings=0.0, table_text=0.0, math=0.0)
        out.secondary_fonts.enabled = False
        out.natural_diagram_mode.enabled = False
        out.natural_orientation.enabled = False
        out.natural_spacing.enabled = False
        out.natural_font_consistency.enabled = False
    else:
        raise ValueError(f"Unknown preset {preset!r}. Expected one of: natural, consistent, minimal.")
    return out


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid = {f.name for f in cls.__dataclass_fields__.values()}
    kwargs = {k: v for k, v in data.items() if k in valid}
    return cls(**kwargs)


def _parse_secondary_fonts(raw: dict[str, Any] | None) -> SecondaryFontsConfig:
    cfg = SecondaryFontsConfig()
    if not raw:
        return cfg
    if "enabled" in raw:
        cfg.enabled = bool(raw["enabled"])
    if "distribution" in raw and isinstance(raw["distribution"], dict):
        cfg.distribution = {str(k): float(v) for k, v in raw["distribution"].items()}
    if "fonts" in raw and isinstance(raw["fonts"], dict):
        parsed: dict[str, SecondaryFontSpec] = {}
        for key, spec in raw["fonts"].items():
            if isinstance(spec, dict):
                parsed[str(key)] = SecondaryFontSpec(
                    family=str(spec.get("family", key)),
                    path=str(spec.get("path", "")),
                    optical_scale=float(spec.get("optical_scale", 1.0)),
                )
        if parsed:
            cfg.fonts = parsed
    return cfg


def _parse_fallback_metrics(raw: dict[str, Any] | None) -> dict[str, FallbackFontMetricSpec]:
    metrics = _default_fallback_metrics()
    if not raw or not isinstance(raw, dict):
        return metrics
    for key, spec in raw.items():
        if isinstance(spec, dict):
            metrics[str(key).strip().lower()] = FallbackFontMetricSpec(
                optical_scale=float(spec.get("optical_scale", 0.94)),
                y_offset_ratio=float(spec.get("y_offset_ratio", 0.0)),
            )
    return metrics


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load YAML configuration, falling back to package defaults if omitted."""
    if config_path is None:
        default_candidate = Path.cwd() / "config.yaml"
        if default_candidate.exists():
            config_path = default_candidate
        else:
            return AppConfig(base_dir=Path.cwd())

    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    page_raw = dict(raw.get("page") or {})
    margins_raw = page_raw.pop("margins", None)
    page_cfg = _merge_dataclass(PageConfig, page_raw)
    page_cfg.margins = _merge_dataclass(MarginsConfig, margins_raw)

    font_raw = dict(raw.get("font") or {})
    if "fallback_fonts" in font_raw and isinstance(font_raw["fallback_fonts"], list):
        font_raw["fallback_fonts"] = [str(p) for p in font_raw["fallback_fonts"]]
    fb_metrics_raw = font_raw.pop("fallback_metrics", None)
    font_cfg = _merge_dataclass(FontConfig, font_raw)
    font_cfg.fallback_metrics = _parse_fallback_metrics(fb_metrics_raw)

    hf_raw = dict(raw.get("header_footer_cleanup") or {})
    if "header_patterns" in hf_raw and hf_raw["header_patterns"] is not None:
        hf_raw["header_patterns"] = [str(p) for p in hf_raw["header_patterns"]]
    if "footer_patterns" in hf_raw and hf_raw["footer_patterns"] is not None:
        hf_raw["footer_patterns"] = [str(p) for p in hf_raw["footer_patterns"]]

    return AppConfig(
        font=font_cfg,
        secondary_fonts=_parse_secondary_fonts(raw.get("secondary_fonts")),
        rotation=_merge_dataclass(RotationConfig, raw.get("rotation")),
        page=page_cfg,
        handwriting=_merge_dataclass(HandwritingConfig, raw.get("handwriting")),
        rendering=_merge_dataclass(RenderingConfig, raw.get("rendering")),
        natural_diagram_mode=_merge_dataclass(NaturalDiagramModeConfig, raw.get("natural_diagram_mode")),
        natural_orientation=_merge_dataclass(NaturalOrientationConfig, raw.get("natural_orientation")),
        natural_spacing=_merge_dataclass(NaturalSpacingConfig, raw.get("natural_spacing")),
        natural_font_consistency=_merge_dataclass(NaturalFontConsistencyConfig, raw.get("natural_font_consistency")),
        math_number_lock=_merge_dataclass(MathNumberLockConfig, raw.get("math_number_lock")),
        natural_physics=_merge_dataclass(NaturalPhysicsConfig, raw.get("natural_physics")),
        human_layout=_merge_dataclass(HumanLayoutConfig, raw.get("human_layout")),
        diagram_export=_merge_dataclass(DiagramExportConfig, raw.get("diagram_export")),
        header_footer_cleanup=_merge_dataclass(HeaderFooterCleanupConfig, hf_raw),
        paths=_merge_dataclass(PathsConfig, raw.get("paths")),
        base_dir=path.parent,
    )
