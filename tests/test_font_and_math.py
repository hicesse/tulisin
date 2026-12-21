"""Tests for bundled font loading, raised superscripts, math protection, and specimen output."""

from __future__ import annotations

from pathlib import Path

from tulisin.config import load_config
from tulisin.font_manager import FontManager, PRIMARY_FONT_KEY, is_protected_token

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_loads_all_three_bundled_fonts() -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    fm = FontManager(cfg)
    assert PRIMARY_FONT_KEY in fm.handwriting_fonts
    assert "caveat" in fm.handwriting_fonts
    assert "patrick_hand" in fm.handwriting_fonts


def test_superscripts_123_use_raised_primary_sup() -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    fm = FontManager(cfg)
    for ch, expected_base in (("¹", "1"), ("²", "2"), ("³", "3")):
        rg = fm.resolve_char(ch, 28, font_key=PRIMARY_FONT_KEY, record=False)
        assert rg.font_source == "primary_sup"
        assert rg.render_text == expected_base
        assert rg.y_offset_px < -5.0
        assert rg.is_missing is False


def test_protected_math_tokens_detected() -> None:
    for tok in ("O(log", "n²", "42", "|V|", "A–H", "x=1", "deg(u)", "deleteMin"):
        assert is_protected_token(tok) is True
    for tok in ("algorithm", "handwritten", "references"):
        assert is_protected_token(tok) is False


def test_specimen_sheet_generation(tmp_path: Path) -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    fm = FontManager(cfg)
    out = tmp_path / "specimen.png"
    saved = fm.generate_specimen_sheet(out)
    assert saved.exists()
    assert saved.stat().st_size > 10_000
