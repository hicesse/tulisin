"""Opt-in Pass 2 natural handwriting orientation & spacing planners.

Provides:
- sample_bounded_mixture: bounded peaked distribution with occasional larger deviations
  and zero-mean drift compensation.
- TextOrientationPlanner: 3-level coordinated rotation (line inclination, word angle,
  selective AR(1) character rotation) with strict math/critical protection.
- TextSpacingPlanner: bounded non-uniform char/word/line spacing multipliers with
  descender floor, cumulative drift clamp, and protected-token tightness.
"""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from tulisin.config import NaturalOrientationConfig, NaturalSpacingConfig
from tulisin.font_manager import (
    MATH_SYMBOL_CHARS,
    SUBSCRIPT_MAP,
    SUPERSCRIPT_MAP,
    is_protected_token,
)

if TYPE_CHECKING:
    from tulisin.text_renderer import StyledRun

# Math/operator chars excluding ordinary prose hyphen and parentheses so words like
# "self-balancing" or "(note)" remain eligible when not matched by is_protected_token.
_STRICT_MATH_CHARS: frozenset[str] = frozenset(MATH_SYMBOL_CHARS) - frozenset("-()")

_LOCKED_LINE_ROLES: frozenset[str] = frozenset(
    {"math", "table_critical", "footer", "header"}
)


def sample_bounded_mixture(
    rng: random.Random,
    lo: float,
    hi: float,
    center: float = 1.0,
    occasional_prob: float = 0.20,
    drift_bias: float = 0.0,
) -> float:
    """Sample a bounded peaked value near center with occasional larger excursions.

    Parameters
    ----------
    rng:
        Deterministic random generator.
    lo, hi:
        Strict inclusive bounds (lo <= hi).
    center:
        Nominal distribution center (clamped to [lo, hi]).
    occasional_prob:
        Probability in [0, 1] of drawing a larger excursion toward [lo, hi].
    drift_bias:
        Signed compensation subtracted from the effective center so long-run mean
        drifts back toward ``center``.
    """
    if hi <= lo:
        return lo
    c = max(lo, min(hi, center))
    eff_c = max(lo, min(hi, c - drift_bias))
    p_occ = max(0.0, min(1.0, occasional_prob))

    if rng.random() >= p_occ:
        # Tight peaked core around effective center (~42% of distance to each bound)
        left = eff_c - (eff_c - lo) * 0.42
        right = eff_c + (hi - eff_c) * 0.42
        if right <= left:
            return eff_c
        return max(lo, min(hi, rng.triangular(left, right, eff_c)))

    # Occasional excursion toward outer lobes [lo, left_cut] or [right_cut, hi]
    left_span = eff_c - lo
    right_span = hi - eff_c
    total_span = left_span + right_span
    if total_span <= 1e-12:
        return eff_c

    # Weight side probability proportionally to remaining room (auto-balances drift compensation)
    if rng.random() < (left_span / total_span):
        cut = eff_c - left_span * 0.35
        return max(lo, min(hi, rng.uniform(lo, max(lo, cut))))
    cut = eff_c + right_span * 0.35
    return max(lo, min(hi, rng.uniform(min(hi, cut), hi)))


def is_eligible_prose_word(
    word_runs: list[StyledRun],
    *,
    protect_math: bool = True,
) -> bool:
    """Return True for ordinary prose words (including hyphenated/punctuated words).

    Strictly rejects math expressions, numerical values, variable names, subscripts,
    superscripts, and protected algorithm identifiers when ``protect_math`` is True.
    """
    txt = "".join(r.text for r in word_runs)
    if not txt or not any(ch.isalpha() for ch in txt):
        return False
    if protect_math:
        if any(r.is_superscript or r.is_subscript for r in word_runs):
            return False
        if is_protected_token(txt):
            return False
        for ch in txt:
            if ch.isdigit() or ch in _STRICT_MATH_CHARS or ch in SUBSCRIPT_MAP or ch in SUPERSCRIPT_MAP:
                return False
    return True


def is_plain_alpha_char(ch: str) -> bool:
    """True strictly for plain ASCII alphabetic letters eligible for micro char rotation."""
    return len(ch) == 1 and ch.isascii() and ch.isalpha()


class TextOrientationPlanner:
    """Deterministic 3-level coordinated rotation planner (line, word, selective AR(1) char)."""

    def __init__(self, cfg: NaturalOrientationConfig, rng: random.Random | None = None) -> None:
        self.cfg = cfg
        self.rng = rng if rng is not None else random.Random(cfg.seed)
        self._ar_rho = 0.48

    def is_line_eligible(
        self,
        *,
        role: str,
        is_critical: bool,
        align: str,
        allow_rotation: bool,
    ) -> bool:
        """Line inclination stays eligible on normal prose even with inline math/numbers."""
        if not self.cfg.enabled or not allow_rotation:
            return False
        if is_critical or align == "right" or role in _LOCKED_LINE_ROLES:
            return False
        return self.cfg.line_rotation_max > 0.0

    def sample_line_rotation(
        self,
        *,
        role: str,
        is_critical: bool,
        align: str,
        allow_rotation: bool,
    ) -> float:
        """Sample bounded line inclination in degrees (±line_rotation_max)."""
        if not self.is_line_eligible(
            role=role,
            is_critical=is_critical,
            align=align,
            allow_rotation=allow_rotation,
        ):
            return 0.0
        lim = min(max(0.0, self.cfg.line_rotation_max), max(0.0, self.cfg.max_combined_rotation))
        if lim <= 0.0:
            return 0.0
        return self.rng.uniform(-lim, lim)

    def clamp_line_baseline_drift(
        self,
        raw_drift_px: float,
        base_line_h: float,
    ) -> float:
        """Clamp vertical baseline drift from line inclination to ±min(6.5, base_line_h * 0.16) px."""
        max_drift = min(6.5, max(0.0, base_line_h) * 0.16)
        return max(-max_drift, min(max_drift, raw_drift_px))

    def plan_word_and_char_rotations(
        self,
        word_runs: list[StyledRun],
        line_deg: float,
        *,
        is_critical: bool,
        allow_rotation: bool,
        token_protected: bool,
    ) -> tuple[float, list[float]]:
        """Return coordinated ``(word_deg, per_char_degs)`` with |line + word + char| <= max_combined."""
        total_chars = sum(len(r.text) for r in word_runs)
        if not self.cfg.enabled or not allow_rotation or is_critical:
            return 0.0, [0.0] * total_chars

        if self.cfg.protect_math and token_protected:
            return 0.0, [0.0] * total_chars

        if not is_eligible_prose_word(word_runs, protect_math=self.cfg.protect_math):
            return 0.0, [0.0] * total_chars

        max_comb = max(0.0, self.cfg.max_combined_rotation)
        # Word rotation bounded so |line_deg + word_deg| <= max_comb
        w_max = max(0.0, self.cfg.word_rotation_max)
        word_lo = max(-w_max, -max_comb - line_deg)
        word_hi = min(w_max, max_comb - line_deg)
        word_deg = self.rng.uniform(word_lo, word_hi) if word_hi > word_lo else 0.0

        # Selective AR(1) character rotation on plain alphabetic letters only
        c_max = max(0.0, self.cfg.char_rotation_max)
        c_prob = max(0.0, min(1.0, self.cfg.char_rotation_prob))
        char_degs: list[float] = []
        prev_char_deg = 0.0
        base_lw = line_deg + word_deg

        for run in word_runs:
            run_is_script = run.is_superscript or run.is_subscript
            for ch in run.text:
                if (
                    run_is_script
                    or not is_plain_alpha_char(ch)
                    or c_max <= 0.0
                    or self.rng.random() >= c_prob
                ):
                    char_degs.append(0.0)
                    prev_char_deg *= self._ar_rho * 0.5
                    continue

                innov = self.rng.uniform(-c_max, c_max)
                raw_c = self._ar_rho * prev_char_deg + (1.0 - self._ar_rho) * innov
                raw_c = max(-c_max, min(c_max, raw_c))
                # Coordinate inner character level so |line + word + char| <= max_comb
                c_lo = max(-c_max, -max_comb - base_lw)
                c_hi = min(c_max, max_comb - base_lw)
                final_c = max(c_lo, min(c_hi, raw_c)) if c_hi >= c_lo else 0.0
                char_degs.append(final_c)
                prev_char_deg = final_c

        return word_deg, char_degs


class TextSpacingPlanner:
    """Deterministic bounded non-uniform char/word/line spacing multiplier planner."""

    def __init__(self, cfg: NaturalSpacingConfig, rng: random.Random | None = None) -> None:
        self.cfg = cfg
        self.rng = rng if rng is not None else random.Random(cfg.seed)
        self._char_drift = 0.0
        self._word_drift = 0.0
        self._line_drift = 0.0
        self._paragraph_y_drift_px = 0.0

    def is_active_for_role(self, role: str) -> bool:
        """Tables stay untouched unless ``apply_to_tables`` is explicitly enabled."""
        if not self.cfg.enabled:
            return False
        if role.startswith("table") and not self.cfg.apply_to_tables:
            return False
        return True

    def reset_paragraph_drift(self) -> None:
        self._paragraph_y_drift_px = 0.0

    def next_char_mult(self, *, is_protected: bool = False) -> float:
        """Return bounded character-spacing multiplier."""
        if not self.cfg.enabled:
            return 1.0
        if is_protected:
            return self.rng.uniform(0.97, 1.03)
        bias = self._char_drift * max(0.0, min(1.0, self.cfg.drift_compensation))
        m = sample_bounded_mixture(
            self.rng,
            self.cfg.char_min_mult,
            self.cfg.char_max_mult,
            center=1.0,
            occasional_prob=self.cfg.occasional_prob,
            drift_bias=bias,
        )
        self._char_drift = max(-0.25, min(0.25, self._char_drift + (m - 1.0)))
        return m

    def next_word_mult(self, *, is_protected: bool = False) -> float:
        """Return bounded word-spacing multiplier (applied proportionally to space advance)."""
        if not self.cfg.enabled:
            return 1.0
        if is_protected:
            return self.rng.uniform(0.97, 1.03)
        bias = self._word_drift * max(0.0, min(1.0, self.cfg.drift_compensation))
        m = sample_bounded_mixture(
            self.rng,
            self.cfg.word_min_mult,
            self.cfg.word_max_mult,
            center=1.0,
            occasional_prob=self.cfg.occasional_prob,
            drift_bias=bias,
        )
        self._word_drift = max(-0.60, min(0.60, self._word_drift + (m - 1.0)))
        return m

    def next_line_step(
        self,
        base_line_h: float,
        size_px: int,
        *,
        is_protected: bool = False,
    ) -> tuple[float, float]:
        """Return ``(applied_mult, effective_line_h_px)`` with descender floor & ±6 px drift clamp."""
        if not self.cfg.enabled:
            return 1.0, base_line_h
        if is_protected:
            raw_m = self.rng.uniform(0.97, 1.03)
        else:
            bias = self._line_drift * max(0.0, min(1.0, self.cfg.drift_compensation))
            raw_m = sample_bounded_mixture(
                self.rng,
                self.cfg.line_min_mult,
                self.cfg.line_max_mult,
                center=1.0,
                occasional_prob=self.cfg.occasional_prob,
                drift_bias=bias,
            )
            self._line_drift = max(-0.20, min(0.20, self._line_drift + (raw_m - 1.0)))

        descender_floor = size_px * 1.28
        cand_h = max(descender_floor, base_line_h * raw_m)

        # Clamp cumulative paragraph vertical drift relative to nominal base_line_h to ±6.0 px
        cand_drift = self._paragraph_y_drift_px + (cand_h - base_line_h)
        if cand_drift > 6.0:
            cand_h = max(descender_floor, base_line_h + (6.0 - self._paragraph_y_drift_px))
        elif cand_drift < -6.0:
            cand_h = max(descender_floor, base_line_h + (-6.0 - self._paragraph_y_drift_px))

        self._paragraph_y_drift_px += cand_h - base_line_h
        eff_mult = cand_h / max(1e-6, base_line_h)
        return eff_mult, cand_h
