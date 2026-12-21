"""Tests for natural orientation, spacing, independent concentric rings, and dash knockouts."""

from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw

from tulisin.config import NaturalDiagramModeConfig, NaturalOrientationConfig, NaturalSpacingConfig
from tulisin.natural_diagram import compute_independent_concentric_contours, draw_natural_dashed_polyline
from tulisin.natural_text import TextOrientationPlanner, TextSpacingPlanner, sample_bounded_mixture
from tulisin.text_renderer import StyledRun


def test_independent_concentric_differentiation_and_clearance() -> None:
    cfg = NaturalDiagramModeConfig(enabled=True, independent_concentric=True)
    for seed in range(1, 16):
        _, _, _, _, _, stats = compute_independent_concentric_contours(
            (200.0, 200.0), 50.0, 50.0, random.Random(seed), cfg, width=4.0
        )
        assert stats.outer_mean_width_px / stats.inner_mean_width_px >= 1.8
        assert stats.tilt_separation_deg >= 35.0
        assert stats.closure_separation_deg >= 90.0
        assert stats.min_edge_gap_px >= cfg.concentric_min_gap_px


def test_dashed_polyline_knockout_clears_ellipse_interior() -> None:
    cfg = NaturalDiagramModeConfig(enabled=True, inline_edge_label_knockout=True)
    img = Image.new("RGB", (400, 80), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    cx, cy, rx, ry = 200.0, 40.0, 22.0, 14.0
    draw_natural_dashed_polyline(
        draw,
        [(20.0, 40.0), (380.0, 40.0)],
        random.Random(42),
        cfg,
        width=2.4,
        dash_px=18.0,
        gap_px=10.0,
        knockout_zones=[(cx, cy, rx, ry)],
    )
    arr = np.asarray(img)[:, :, 0]
    ys, xs = np.where(arr < 200)
    # Centerline is clipped strictly outside (rx, ry); allow ~2.5 px stroke half-width margin
    inside = [
        (x, y)
        for x, y in zip(xs, ys)
        if ((x - cx) / max(1.0, rx - 2.5)) ** 2 + ((y - cy) / max(1.0, ry - 2.5)) ** 2 <= 1.0
    ]
    assert inside == []
    # Confirm dashes exist on both sides
    assert (xs < cx - rx).sum() > 20
    assert (xs > cx + rx).sum() > 20


def test_orientation_and_spacing_bounds_and_math_protection() -> None:
    ori = TextOrientationPlanner(NaturalOrientationConfig(enabled=True, seed=202))
    line_deg = ori.sample_line_rotation(role="body", is_critical=False, align="left", allow_rotation=True)
    assert abs(line_deg) <= 0.38
    assert ori.sample_line_rotation(role="math", is_critical=True, align="left", allow_rotation=True) == 0.0

    w_deg, c_degs = ori.plan_word_and_char_rotations(
        [StyledRun("O(n²)")], line_deg, is_critical=False, allow_rotation=True, token_protected=True
    )
    assert w_deg == 0.0 and all(a == 0.0 for a in c_degs)

    w_p, c_p = ori.plan_word_and_char_rotations(
        [StyledRun("handwriting")], line_deg, is_critical=False, allow_rotation=True, token_protected=False
    )
    assert abs(w_p) <= 0.72
    assert all(abs(line_deg + w_p + c) <= 1.65 + 1e-9 for c in c_p)

    sp_cfg = NaturalSpacingConfig(enabled=True, seed=303)
    sp = TextSpacingPlanner(sp_cfg)
    vals = [sample_bounded_mixture(random.Random(i), sp_cfg.word_min_mult, sp_cfg.word_max_mult, 1.0) for i in range(200)]
    assert all(sp_cfg.word_min_mult <= v <= sp_cfg.word_max_mult for v in vals)
    assert math.sqrt(sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / len(vals)) > 0.0
    _, eff_h = sp.next_line_step(base_line_h=30.0, size_px=30)
    assert eff_h >= 30.0 * 1.28 - 1e-9
