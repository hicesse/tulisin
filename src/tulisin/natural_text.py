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

import hashlib
import math
import random
from typing import TYPE_CHECKING

from tulisin.config import (
    HumanLayoutConfig,
    NaturalOrientationConfig,
    NaturalPhysicsConfig,
    NaturalSpacingConfig,
)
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


def derive_block_subseed(master_seed: int, page_number: int, block_key: str) -> int:
    """Derive a stable, cross-process deterministic 32-bit sub-seed for a single block."""
    raw = f"{master_seed}:{page_number}:{block_key}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:4], "big")


def canonical_page_fatigue(
    page_number: int,
    total_pages: int = 1,
    *,
    max_cap: float = 0.35,
) -> float:
    """Stateless canonical cross-page fatigue in [0, max_cap] derived purely from page position.

    Uses an asymptotically bounded curve with gentle periodic recovery (~every 6 pages) so
    long (>10 page) documents never over-accumulate fatigue AND chunked ``--pages`` + ``--resume``
    batches produce byte-for-byte identical fatigue to single-pass rendering.
    """
    cap = max(0.0, min(0.50, float(max_cap)))
    if cap <= 0.0 or page_number <= 1:
        return 0.0
    p_idx = max(0, int(page_number) - 1)
    # Asymptotic rise saturating around page ~10 with subtle periodic recovery rhythm
    asymptotic = 1.0 - math.exp(-0.22 * p_idx)
    recovery_wave = 0.85 + 0.15 * math.cos(p_idx * 0.95)
    # Slight normalization hint for very short vs multi-page docs while staying invariant to chunking
    doc_scale = 1.0 if total_pages <= 1 else min(1.0, 0.72 + 0.28 * min(1.0, (total_pages - 1) / 10.0))
    return max(0.0, min(cap, cap * asymptotic * recovery_wave * doc_scale))


def compute_margin_drift_px(
    cfg: HumanLayoutConfig,
    *,
    master_seed: int,
    page_number: int,
    block_id: int,
    y_norm: float,
    dpi: int = 300,
) -> float:
    """Compute bounded deterministic horizontal margin drift in pixels (clamped to <= 2.0 mm)."""
    if not cfg.enabled or cfg.margin_drift_mm <= 0.0:
        return 0.0
    drift_mm = max(0.0, min(2.0, float(cfg.margin_drift_mm)))
    max_px = drift_mm * (float(dpi) / 25.4)
    page_rng = random.Random(derive_block_subseed(master_seed, page_number, "page_margin_wave"))
    page_phase = page_rng.uniform(0.0, math.tau)
    page_bias = page_rng.uniform(-0.35, 0.35)
    blk_rng = random.Random(derive_block_subseed(master_seed, page_number, f"margin_blk_{block_id}"))
    micro = blk_rng.uniform(-0.22, 0.22)
    wave = math.sin(page_phase + max(0.0, min(1.0, y_norm)) * math.pi * 1.35) * 0.65
    val = (page_bias + wave + micro) * max_px
    return max(-max_px, min(max_px, val))


def compute_paragraph_lead_in_px(
    cfg: HumanLayoutConfig,
    *,
    master_seed: int,
    page_number: int,
    block_id: int,
    dpi: int = 300,
) -> float:
    """Compute subtle deterministic first-line lead-in indent in pixels for prose paragraphs."""
    if not cfg.enabled or cfg.paragraph_lead_in_mm <= 0.0:
        return 0.0
    lead_mm = max(0.0, min(4.0, float(cfg.paragraph_lead_in_mm)))
    max_px = lead_mm * (float(dpi) / 25.4)
    blk_rng = random.Random(derive_block_subseed(master_seed, page_number, f"lead_in_blk_{block_id}"))
    # Gentle non-negative lead-in variation so prose starts organically without left-margin clipping
    return max(0.0, min(max_px, blk_rng.uniform(0.15, 1.0) * max_px))


def compute_punctuation_micro_variation(
    ch: str,
    rng: random.Random,
    *,
    is_list_marker: bool = False,
    is_ref_bracket: bool = False,
    is_protected_math: bool = False,
) -> tuple[float, float, float]:
    """Return subtle (dx_px, dy_px, radius_scale) micro-irregularity for punctuation & list markers.

    Strictly returns (0.0, 0.0, 1.0) when math/number protection applies to digits/operators.
    """
    if is_protected_math:
        return (0.0, 0.0, 1.0)
    if is_list_marker or ch in ("•", "◦"):
        return (
            rng.uniform(-1.1, 1.1),
            rng.uniform(-0.85, 0.85),
            rng.uniform(0.91, 1.09),
        )
    if is_ref_bracket and ch in "[]":
        return (
            rng.uniform(-0.55, 0.55),
            rng.uniform(-0.65, 0.65),
            1.0,
        )
    if ch in ".,;:!?()":
        return (
            rng.uniform(-0.45, 0.45),
            rng.uniform(-0.55, 0.55),
            1.0,
        )
    return (0.0, 0.0, 1.0)


class PhysicsWritingState:
    """Opt-in controlled physics-based handwriting modulation (sag, fatigue, cadence).

    Strictly bounded and disabled for protected math/numbers/critical cells so legibility
    and formula alignment never degrade.
    """

    def __init__(
        self,
        cfg: NaturalPhysicsConfig,
        *,
        page_number: int = 1,
        total_pages: int = 1,
        cross_page_fatigue: bool = False,
        cross_page_fatigue_cap: float = 0.35,
    ) -> None:
        self.cfg = cfg
        self.page_number = page_number
        self.total_pages = max(1, int(total_pages))
        self.cross_page_fatigue = bool(cross_page_fatigue)
        self.cross_page_fatigue_cap = float(cross_page_fatigue_cap)
        self._page_fatigue_base = (
            canonical_page_fatigue(
                self.page_number,
                self.total_pages,
                max_cap=self.cross_page_fatigue_cap,
            )
            if self.cross_page_fatigue
            else 0.0
        )
        self._para_line_index = 0

    @property
    def page_fatigue_level(self) -> float:
        """Expose canonical cross-page fatigue level in [0, cross_page_fatigue_cap]."""
        return self._page_fatigue_base

    def reset_paragraph(self) -> None:
        """Recover paragraph-local fatigue cleanly at the start of a new paragraph."""
        self._para_line_index = 0

    def advance_line(self) -> None:
        self._para_line_index += 1

    def row_baseline_sag(self, u: float, *, is_protected: bool = False) -> float:
        """Gentle per-line quadratic/sine baseline sag resetting to 0 at start of each row."""
        if not self.cfg.enabled or is_protected or self.cfg.baseline_sag_px <= 0.0:
            return 0.0
        u_clamped = max(0.0, min(1.0, u))
        sag_env = math.sin(math.pi * (u_clamped ** 0.92))
        return float(self.cfg.baseline_sag_px) * sag_env

    def fatigue_word_spacing_mult(
        self,
        line_progress: float,
        page_progress: float = 0.0,
        *,
        is_protected: bool = False,
    ) -> float:
        """Subtle inter-word spacing compression toward end of line/paragraph/doc, bounded >= 0.90."""
        if not self.cfg.enabled or not self.cfg.fatigue_enabled or is_protected:
            return 1.0
        decay = max(0.0, min(0.12, float(self.cfg.fatigue_word_spacing_decay)))
        lp = max(0.0, min(1.0, line_progress))
        pp = max(0.0, min(1.0, page_progress))
        para_factor = min(1.0, self._para_line_index / 8.0)
        local_red = decay * (0.55 * lp + 0.25 * para_factor + 0.20 * pp)
        # Canonical bounded cross-page component (strictly capped so page 50 never crushes spacing)
        doc_red = decay * 0.45 * self._page_fatigue_base
        return max(0.90, 1.0 - min(0.09, local_red + doc_red))

    def fatigue_ink_rgb(
        self,
        base_hex: str,
        line_progress: float,
        page_progress: float = 0.0,
        *,
        is_protected: bool = False,
    ) -> tuple[int, int, int]:
        """Subtle pen-pressure luminance lift on prose lines; protected tokens stay pure base ink."""
        hex_str = base_hex.lstrip("#")
        if len(hex_str) == 6:
            r, g, b = int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16)
        else:
            r, g, b = 0, 0, 0
        if not self.cfg.enabled or not self.cfg.fatigue_enabled or is_protected:
            return (r, g, b)
        fade_max = max(0.0, min(0.16, float(self.cfg.fatigue_ink_pressure_fade)))
        lp = max(0.0, min(1.0, line_progress))
        pp = max(0.0, min(1.0, page_progress))
        para_factor = min(1.0, self._para_line_index / 8.0)
        local_fade = fade_max * (0.45 * lp + 0.35 * para_factor + 0.20 * pp)
        doc_fade = fade_max * 0.40 * self._page_fatigue_base
        fade = min(0.14, local_fade + doc_fade)
        return (
            min(255, int(round(r + (255 - r) * fade))),
            min(255, int(round(g + (255 - g) * fade))),
            min(255, int(round(b + (255 - b) * fade))),
        )
