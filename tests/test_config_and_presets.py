"""Tests for configuration loading, defaults, presets, and font discovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from tulisin.config import apply_preset, discover_fallback_fonts, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_default_config_loads_natural_preset() -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    assert cfg.is_natural_mode() is True
    assert cfg.natural_diagram_mode.enabled is True
    assert cfg.natural_diagram_mode.independent_concentric is True
    assert cfg.natural_diagram_mode.inline_edge_label_knockout is True
    assert cfg.natural_orientation.enabled is True
    assert cfg.natural_spacing.enabled is True
    assert cfg.natural_font_consistency.enabled is True
    assert cfg.natural_font_consistency.lock_tables is True
    assert cfg.natural_font_consistency.lock_references is True
    assert cfg.header_footer_cleanup.enabled is False
    assert cfg.header_footer_cleanup.preserve_page_numbers is True


def test_bundled_fonts_resolve_from_any_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = load_config(None)
    assert cfg.resolve_path(cfg.font.path).exists()
    for spec in cfg.secondary_fonts.fonts.values():
        assert cfg.resolve_path(spec.path).exists()


def test_apply_presets_switches_behavior() -> None:
    base = load_config(PROJECT_ROOT / "config.yaml")
    nat = apply_preset(base, "natural")
    assert nat.is_natural_mode() is True
    assert nat.natural_orientation.enabled is True

    cons = apply_preset(base, "consistent")
    assert cons.is_natural_mode() is False
    assert cons.secondary_fonts.enabled is False
    assert cons.natural_orientation.enabled is False

    mini = apply_preset(base, "minimal")
    assert mini.is_natural_mode() is False
    assert mini.rotation.body_text == 0.0
    assert mini.handwriting.character_spacing_variation == 0.0

    with pytest.raises(ValueError, match="Unknown preset"):
        apply_preset(base, "nonexistent")


def test_discover_fallback_fonts_ignores_missing_paths() -> None:
    found = discover_fallback_fonts(["/does/not/exist/missing.ttf"])
    assert "/does/not/exist/missing.ttf" not in found
    for p in found:
        assert Path(p).exists()
