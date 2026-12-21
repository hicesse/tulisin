"""Handwriting text renderer with natural multi-font, rotation, baseline, size & rhythm variations."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from tulisin.config import AppConfig
from tulisin.font_manager import (
    FontManager,
    MATH_SYMBOL_CHARS,
    PRIMARY_FONT_KEY,
    ResolvedGlyph,
    SUBSCRIPT_MAP,
    is_protected_math_or_code,
    is_protected_token,
)
from tulisin.models import BBox
from tulisin.natural_text import (
    PhysicsWritingState,
    TextOrientationPlanner,
    TextSpacingPlanner,
    compute_punctuation_micro_variation,
    derive_block_subseed,
    is_eligible_prose_word,
)

_TOKEN_RE = re.compile(r"\n|\S+|[^\S\n]+")
_REF_TOKEN_RE = re.compile(r"^\[\d{1,3}\][.,:;!?]?$")
_STEP_MARKER_RE = re.compile(r"^(?:[-*•◦]|(?:\d+|[a-zA-Z])[.)]|\([a-zA-Z0-9]\))$")


@dataclass
class StyledRun:
    text: str
    is_bold: bool = False
    is_italic: bool = False
    is_superscript: bool = False
    is_subscript: bool = False


@dataclass
class RenderTextResult:
    bbox: BBox
    end_y: float
    line_count: int
    rendered_text: str
    overflowed_x: bool = False
    overflowed_y: bool = False
    overflow_detail: str = ""
    applied_rotations: list[float] = field(default_factory=list)
    applied_baselines: list[float] = field(default_factory=list)
    applied_font_keys: list[str] = field(default_factory=list)
    applied_char_rotations: list[float] = field(default_factory=list)
    applied_word_rotations: list[float] = field(default_factory=list)
    applied_line_rotations: list[float] = field(default_factory=list)
    applied_char_spacing_mults: list[float] = field(default_factory=list)
    applied_word_spacing_mults: list[float] = field(default_factory=list)
    applied_line_spacing_mults: list[float] = field(default_factory=list)


class TextRenderer:
    """Renders text onto a Pillow canvas using Architects Daughter + optional natural variations."""

    def __init__(self, config: AppConfig, font_manager: FontManager) -> None:
        self.config = config
        self.font_manager = font_manager
        self.ink_color = config.page.ink

    def _char_tracking(self, is_bold: bool, is_space: bool) -> float:
        if is_space:
            return 0.0
        base = self.config.handwriting.base_char_spacing if self.config.handwriting.enabled else 0.0
        return base + (0.45 if is_bold else 0.0)

    def _measure_glyph(self, rg: ResolvedGlyph, is_bold: bool = False) -> float:
        if rg.original_char == "—" and rg.font_key == PRIMARY_FONT_KEY:
            return float(rg.size_px) * 0.86 + self._char_tracking(is_bold=is_bold, is_space=False)
        if rg.original_char in ("•", "◦"):
            return float(rg.size_px) * 0.50 + self._char_tracking(is_bold=is_bold, is_space=False)
        adv = float(rg.font.getlength(rg.render_text))
        return adv + self._char_tracking(is_bold=is_bold, is_space=rg.render_text.isspace())

    def measure_text_width(
        self,
        text: str,
        size_px: int,
        *,
        font_key: str = PRIMARY_FONT_KEY,
        is_bold: bool = False,
        is_superscript: bool = False,
        is_subscript: bool = False,
    ) -> float:
        total = 0.0
        prev_was_sub = False
        for ch in text:
            if prev_was_sub and ch == ".":
                total += max(1.5, size_px * 0.06)
            rg = self.font_manager.resolve_char(
                ch,
                size_px,
                font_key=font_key,
                force_superscript=is_superscript,
                force_subscript=is_subscript,
                record=False,
            )
            total += self._measure_glyph(rg, is_bold=is_bold)
            prev_was_sub = is_subscript or (ch in SUBSCRIPT_MAP) or (rg.font_source == "primary_sub")
        return total

    def wrap_runs(
        self,
        runs: list[StyledRun],
        max_width_px: float,
        size_px: int,
        *,
        font_key: str = PRIMARY_FONT_KEY,
        apply_spacing_headroom: bool | None = None,
    ) -> list[list[StyledRun]]:
        """Wrap styled runs onto lines respecting max_width_px and explicit '\\n' without losing tokens."""
        units: list[StyledRun] = []
        for run in runs:
            clean = run.text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
            for part in _TOKEN_RE.findall(clean):
                if part == "\n":
                    units.append(StyledRun("\n"))
                elif part.isspace():
                    units.append(StyledRun(" ", is_bold=run.is_bold, is_italic=run.is_italic))
                else:
                    units.append(
                        StyledRun(
                            part,
                            is_bold=run.is_bold,
                            is_italic=run.is_italic,
                            is_superscript=run.is_superscript,
                            is_subscript=run.is_subscript,
                        )
                    )

        atomic_tokens: list[list[StyledRun]] = []
        current_word: list[StyledRun] = []
        for u in units:
            if u.text in (" ", "\n"):
                if current_word:
                    atomic_tokens.append(current_word)
                    current_word = []
                atomic_tokens.append([u])
            else:
                current_word.append(u)
        if current_word:
            atomic_tokens.append(current_word)

        # Bind standalone math operators '·' / '×' to preceding short token + space
        # so lines never start with an orphan '·' or '×' (e.g. 'c · 3^(log₂ n)').
        bound_tokens: list[list[StyledRun]] = []
        for tok in atomic_tokens:
            tok_txt = "".join(r.text for r in tok)
            if (
                tok_txt in ("·", "×")
                and len(bound_tokens) >= 2
                and len(bound_tokens[-1]) == 1
                and bound_tokens[-1][0].text == " "
            ):
                prev_txt = "".join(r.text for r in bound_tokens[-2])
                if prev_txt and prev_txt != "\n" and not prev_txt.isspace() and len(prev_txt) <= 4:
                    space_tok = bound_tokens.pop()
                    prev_tok = bound_tokens.pop()
                    bound_tokens.append(prev_tok + space_tok + tok)
                    continue
            bound_tokens.append(tok)
        atomic_tokens = bound_tokens

        # Conservative right buffer accounting for subtle size, width, and char/word spacing variation
        hw = self.config.handwriting
        var_headroom = (
            max_width_px * (hw.size_variation * 0.45 + hw.width_variation * 0.35) + 12.0
            if hw.enabled
            else 8.0
        )
        use_spacing_hr = (
            self.config.natural_spacing.enabled
            if apply_spacing_headroom is None
            else apply_spacing_headroom
        )
        if use_spacing_hr:
            effective_max = max(
                20.0,
                max_width_px - min(var_headroom + max_width_px * 0.04, max_width_px * 0.18),
            )
        else:
            effective_max = max(20.0, max_width_px - min(var_headroom, max_width_px * 0.14))

        lines: list[list[StyledRun]] = []
        current_line: list[StyledRun] = []
        current_w = 0.0

        def word_width(word_runs: list[StyledRun]) -> float:
            # Measure using primary Architects Daughter (widest of the 3 fonts) as safe upper bound
            return sum(
                self.measure_text_width(
                    r.text,
                    size_px,
                    font_key=font_key,
                    is_bold=r.is_bold,
                    is_superscript=r.is_superscript,
                    is_subscript=r.is_subscript,
                )
                for r in word_runs
            )

        prev_was_newline = False
        for token in atomic_tokens:
            is_newline = len(token) == 1 and token[0].text == "\n"
            if is_newline:
                while current_line and current_line[-1].text == " ":
                    current_line.pop()
                if current_line:
                    lines.append(current_line)
                    current_line = []
                    current_w = 0.0
                elif prev_was_newline:
                    # Preserve explicit blank-line gap (e.g. "\n\n")
                    lines.append([])
                prev_was_newline = True
                continue

            prev_was_newline = False
            is_space = len(token) == 1 and token[0].text == " "
            if is_space:
                if not current_line:
                    continue
                sw = word_width(token)
                current_line.extend(token)
                current_w += sw
                continue

            tw = word_width(token)
            if current_line and (current_w + tw > effective_max):
                while current_line and current_line[-1].text == " ":
                    current_line.pop()
                if current_line:
                    lines.append(current_line)
                current_line = []
                current_w = 0.0

            if tw > effective_max and not current_line:
                char_buf: list[StyledRun] = []
                buf_w = 0.0
                for sub_run in token:
                    for ch in sub_run.text:
                        cw = self.measure_text_width(
                            ch,
                            size_px,
                            font_key=font_key,
                            is_bold=sub_run.is_bold,
                            is_superscript=sub_run.is_superscript,
                            is_subscript=sub_run.is_subscript,
                        )
                        if char_buf and buf_w + cw > effective_max:
                            lines.append(char_buf)
                            char_buf = []
                            buf_w = 0.0
                        char_buf.append(
                            StyledRun(
                                ch,
                                is_bold=sub_run.is_bold,
                                is_italic=sub_run.is_italic,
                                is_superscript=sub_run.is_superscript,
                                is_subscript=sub_run.is_subscript,
                            )
                        )
                        buf_w += cw
                if char_buf:
                    current_line = char_buf
                    current_w = buf_w
            else:
                current_line.extend(token)
                current_w += tw

        while current_line and current_line[-1].text == " ":
            current_line.pop()
        if current_line:
            lines.append(current_line)

        return lines

    def measure_wrapped_height(
        self,
        runs: list[StyledRun],
        max_width_px: float,
        size_px: int,
        line_height_multiplier: float | None = None,
    ) -> tuple[float, int]:
        lines = self.wrap_runs(runs, max_width_px, size_px)
        mult = line_height_multiplier or self.config.rendering.line_height_multiplier
        lh = size_px * mult
        return (len(lines) * lh, len(lines))

    def _draw_glyph_baseline(
        self,
        draw: ImageDraw.ImageDraw,
        x: float,
        baseline_y: float,
        rg: ResolvedGlyph,
        is_bold: bool,
        *,
        ink_fill: str | tuple[int, int, int] | None = None,
        bullet_radius_scale: float = 1.0,
    ) -> None:
        fill_col = self.ink_color if ink_fill is None else ink_fill
        y = baseline_y + rg.y_offset_px
        s = float(rg.size_px)
        if rg.original_char == "—" and rg.font_key == PRIMARY_FONT_KEY:
            stroke_y = y - s * 0.31
            thickness = max(2.2, s * 0.085) + (0.8 if is_bold else 0.0)
            draw.line(
                [(x + s * 0.06, stroke_y), (x + s * 0.80, stroke_y)],
                fill=fill_col,
                width=int(round(thickness)),
            )
            return
        if rg.original_char == "•":
            cx = x + s * 0.22
            cy = y - s * 0.30
            rad = max(3.2, s * 0.13) * bullet_radius_scale
            draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=fill_col)
            return
        if rg.original_char == "◦":
            cx = x + s * 0.22
            cy = y - s * 0.30
            rad = max(3.2, s * 0.13) * bullet_radius_scale
            draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=fill_col, width=2)
            return
        draw.text((x, y), rg.render_text, font=rg.font, fill=fill_col, anchor="ls")
        if is_bold:
            off = self.config.font.bold_stroke_offset
            draw.text(
                (x + off, y + off * 0.25),
                rg.render_text,
                font=rg.font,
                fill=fill_col,
                anchor="ls",
            )

    @staticmethod
    def _is_safe_plain_word(word_runs: list[StyledRun]) -> bool:
        """True only for plain non-math, non-numeric, non-code alphabetic words."""
        txt = "".join(r.text for r in word_runs)
        if len(txt) < 2 or len(txt) > 18:
            return False
        if any(r.is_superscript or r.is_subscript for r in word_runs):
            return False
        if is_protected_math_or_code(txt):
            return False
        if any(ch in MATH_SYMBOL_CHARS or ch.isdigit() for ch in txt):
            return False
        return all(ch.isalpha() or ch in "'-.,:;!" for ch in txt)

    def _compute_baseline_offset(
        self,
        rel_x: float,
        line_span_w: float,
        phase: float,
        line_slope_rad: float,
        rng: random.Random,
        is_math: bool,
        *,
        max_slope_drift_px: float | None = None,
        physics_state: PhysicsWritingState | None = None,
    ) -> float:
        hw = self.config.handwriting
        if not hw.enabled:
            return 0.0
        ml = self.config.math_number_lock
        lock_base = bool(is_math and ml.enabled and ml.lock_baseline)
        u_row = max(0.0, min(1.0, rel_x / max(120.0, line_span_w)))
        sag_y = (
            physics_state.row_baseline_sag(u_row, is_protected=lock_base)
            if physics_state is not None
            else 0.0
        )
        if max_slope_drift_px is None:
            if lock_base:
                # Never distort mathematical symbols; keep strictly steady
                return rng.uniform(-0.12, 0.12)
            u = rel_x / max(320.0, line_span_w)
            wave_y = math.sin(phase + u * math.tau * hw.baseline_wave_frequency) * hw.baseline_variation
            micro_y = rng.uniform(-hw.micro_jitter, hw.micro_jitter) * hw.baseline_variation
            slope_y = max(-2.2, min(2.2, math.tan(line_slope_rad) * (rel_x - line_span_w * 0.35)))
            return wave_y + micro_y + slope_y + sag_y

        # Pass 2 orientation path: follow coordinated line inclination drift smoothly
        slope_y = max(
            -max_slope_drift_px,
            min(max_slope_drift_px, math.tan(line_slope_rad) * (rel_x - line_span_w * 0.35)),
        )
        if lock_base:
            return rng.uniform(-0.12, 0.12) + slope_y
        u = rel_x / max(320.0, line_span_w)
        wave_y = math.sin(phase + u * math.tau * hw.baseline_wave_frequency) * hw.baseline_variation
        micro_y = rng.uniform(-hw.micro_jitter, hw.micro_jitter) * hw.baseline_variation
        return wave_y + micro_y + slope_y + sag_y

    def _draw_natural_word_strip(
        self,
        canvas: Image.Image,
        x: float,
        baseline_y: float,
        word_runs: list[StyledRun],
        base_size_px: int,
        font_key: str,
        rng: random.Random,
        angle_deg: float,
        width_scale: float,
        phase: float,
        line_slope_rad: float,
        line_offset_x: float,
        line_span_w: float,
        rhythm_spacing: float,
        baselines_out: list[float],
        *,
        char_angles: list[float] | None = None,
        char_spacing_mults: list[float] | None = None,
        max_slope_drift_px: float | None = None,
        physics_state: PhysicsWritingState | None = None,
        ink_rgba: tuple[int, int, int, int] = (0, 0, 0, 255),
    ) -> tuple[float, float, float]:
        """Render a plain word onto a tight RGBA strip with subtle rotation & width variation."""
        hw = self.config.handwriting
        ss = max(1, min(2, int(self.config.rendering.text_supersample)))
        glyphs: list[tuple[ResolvedGlyph, bool, float, float, float]] = []
        cursor_x = 0.0
        has_char_rot = bool(char_angles and any(abs(a) > 0.005 for a in char_angles))
        ch_idx = 0

        for run in word_runs:
            for ch in run.text:
                rg = self.font_manager.resolve_char(
                    ch,
                    base_size_px,
                    font_key=font_key,
                    force_superscript=run.is_superscript,
                    force_subscript=run.is_subscript,
                    record=True,
                )
                adv = self._measure_glyph(rg, is_bold=run.is_bold)
                jy = self._compute_baseline_offset(
                    line_offset_x + cursor_x,
                    line_span_w,
                    phase,
                    line_slope_rad,
                    rng,
                    is_math=False,
                    max_slope_drift_px=max_slope_drift_px,
                    physics_state=physics_state,
                )
                baselines_out.append(jy)
                if char_spacing_mults is not None and ch_idx < len(char_spacing_mults):
                    c_mult = char_spacing_mults[ch_idx]
                    step = max(adv * 0.84, adv * c_mult)
                else:
                    jx = (
                        rng.uniform(-hw.character_spacing_variation * 0.65, hw.character_spacing_variation * 0.65)
                        + rhythm_spacing
                    )
                    # Prevent character collisions by enforcing minimum 86% of glyph advance width
                    step = max(adv * 0.86, adv + jx)
                c_ang = char_angles[ch_idx] if (char_angles is not None and ch_idx < len(char_angles)) else 0.0
                glyphs.append((rg, run.is_bold, cursor_x, jy, c_ang))
                cursor_x += max(1.0, step)
                ch_idx += 1

        pad = max(12, int(base_size_px * 0.65))
        strip_w = max(8, int(math.ceil(cursor_x)) + pad * 2)
        strip_h = max(14, int(math.ceil(base_size_px * 2.4)) + pad * 2)
        strip_baseline = pad + int(base_size_px * 1.25)

        draw_w = strip_w * ss
        draw_h = strip_h * ss
        draw_pad = pad * ss
        draw_baseline = strip_baseline * ss
        draw_sz = base_size_px * ss

        strip = Image.new("RGBA", (draw_w, draw_h), (255, 255, 255, 0))
        sdraw = ImageDraw.Draw(strip)
        for rg, is_bold, gx, jy, c_ang in glyphs:
            if ss > 1:
                rg_draw = self.font_manager.resolve_char(
                    rg.original_char,
                    draw_sz,
                    font_key=font_key,
                    record=False,
                )
            else:
                rg_draw = rg
            gy = draw_baseline + jy * ss + rg_draw.y_offset_px
            if has_char_rot and abs(c_ang) > 0.005:
                # Render rotated glyph on padded RGBA tile around baseline-center pivot
                g_adv = max(4.0, self._measure_glyph(rg_draw, is_bold=is_bold))
                g_pad = max(8, int(math.ceil(draw_sz * 0.55)))
                tile_w = max(12, int(math.ceil(g_adv)) + g_pad * 2)
                tile_h = max(16, int(math.ceil(draw_sz * 2.2)) + g_pad * 2)
                tile_baseline = g_pad + int(draw_sz * 1.2)
                tile = Image.new("RGBA", (tile_w, tile_h), (0, 0, 0, 0))
                tdraw = ImageDraw.Draw(tile)
                tdraw.text((g_pad, tile_baseline), rg_draw.render_text, font=rg_draw.font, fill=ink_rgba, anchor="ls")
                if is_bold:
                    off = self.config.font.bold_stroke_offset * ss
                    tdraw.text(
                        (g_pad + off, tile_baseline + off * 0.25),
                        rg_draw.render_text,
                        font=rg_draw.font,
                        fill=ink_rgba,
                        anchor="ls",
                    )
                pivot = (g_pad + g_adv * 0.5, float(tile_baseline))
                tile = tile.rotate(
                    c_ang,
                    resample=Image.Resampling.BICUBIC,
                    expand=False,
                    center=pivot,
                )
                dest_x = int(round(draw_pad + gx * ss - g_pad))
                dest_y = int(round(gy - tile_baseline))
                # Safe clip-aware alpha composite onto word strip
                src_x0 = max(0, -dest_x)
                src_y0 = max(0, -dest_y)
                dst_x0 = max(0, dest_x)
                dst_y0 = max(0, dest_y)
                src_x1 = min(tile_w, draw_w - dest_x)
                src_y1 = min(tile_h, draw_h - dest_y)
                if src_x1 > src_x0 and src_y1 > src_y0:
                    patch = tile.crop((src_x0, src_y0, src_x1, src_y1))
                    strip.alpha_composite(patch, (dst_x0, dst_y0))
            else:
                sdraw.text((draw_pad + gx * ss, gy), rg_draw.render_text, font=rg_draw.font, fill=ink_rgba, anchor="ls")
                if is_bold:
                    off = self.config.font.bold_stroke_offset * ss
                    sdraw.text(
                        (draw_pad + gx * ss + off, gy + off * 0.25),
                        rg_draw.render_text,
                        font=rg_draw.font,
                        fill=ink_rgba,
                        anchor="ls",
                    )

        # Subtle natural character/word width variation (e.g. ±2.5%)
        scaled_cursor_x = cursor_x
        scaled_pad = pad
        target_w = strip_w
        if abs(width_scale - 1.0) > 0.002:
            target_w = max(8, int(round(strip_w * width_scale)))
            if ss == 1:
                strip = strip.resize((target_w, strip_h), Image.Resampling.BICUBIC)
                strip_w = target_w
            scaled_cursor_x = cursor_x * width_scale
            scaled_pad = int(round(pad * width_scale))

        if abs(angle_deg) > 0.005:
            strip = strip.rotate(
                angle_deg,
                resample=Image.Resampling.BICUBIC,
                expand=False,
                center=(strip.width / 2.0, draw_baseline),
            )

        if ss > 1:
            strip = strip.resize((target_w, strip_h), Image.Resampling.LANCZOS)
            if self.config.rendering.soft_luminance_clamp:
                r_ch, g_ch, b_ch, a_ch = strip.split()
                a_lut = [min(255, int(round(((i / 255.0) ** 0.85) * 255.0))) for i in range(256)]
                a_ch = a_ch.point(a_lut)
                strip = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch))

        paste_x = int(round(x - scaled_pad))
        paste_y = int(round(baseline_y - strip_baseline))
        canvas.paste(strip, (paste_x, paste_y), strip)
        return (x + scaled_cursor_x, baseline_y - base_size_px * 0.88, baseline_y + base_size_px * 0.30)

    def render_runs(
        self,
        canvas: Image.Image,
        runs: list[StyledRun],
        x: float,
        y: float,
        max_width_px: float,
        size_px: int,
        rng: random.Random,
        *,
        max_y: float | None = None,
        align: str = "left",
        line_height_multiplier: float | None = None,
        allow_rotation: bool = True,
        rotation_category: str = "body_text",
        role: str = "body",
        is_critical: bool = False,
        allow_secondary_fonts: bool = True,
        coherent_block_font: bool = True,
        allow_mixed_prose: bool = False,
        font_key_override: str | None = None,
        orientation_planner: TextOrientationPlanner | None = None,
        spacing_planner: TextSpacingPlanner | None = None,
        physics_state: PhysicsWritingState | None = None,
        block_subseed_key: str | None = None,
        page_number: int = 1,
        first_line_indent_px: float = 0.0,
        allow_punctuation_micro: bool | None = None,
    ) -> RenderTextResult:
        """Wrap and draw styled runs onto canvas with controlled natural handwriting variations."""
        phys_cfg = self.config.natural_physics
        hl_cfg = self.config.human_layout
        use_punct_micro = (
            bool(hl_cfg.enabled and hl_cfg.punctuation_micro_variation)
            if allow_punctuation_micro is None
            else bool(allow_punctuation_micro)
        )
        if phys_cfg.enabled and phys_cfg.per_block_subseed and block_subseed_key:
            rng = random.Random(
                derive_block_subseed(self.config.handwriting.random_seed, page_number, block_subseed_key)
            )
        if physics_state is None and phys_cfg.enabled:
            physics_state = PhysicsWritingState(
                phys_cfg,
                page_number=page_number,
                cross_page_fatigue=bool(hl_cfg.enabled and hl_cfg.cross_page_fatigue),
                cross_page_fatigue_cap=hl_cfg.cross_page_fatigue_cap,
            )
        if physics_state is not None:
            physics_state.reset_paragraph()

        ori_cfg = self.config.natural_orientation
        sp_cfg = self.config.natural_spacing
        ml_cfg = self.config.math_number_lock
        is_table_role = role.startswith("table")
        use_ori = ori_cfg.enabled
        use_sp = sp_cfg.enabled and (not is_table_role or sp_cfg.apply_to_tables)
        use_pass2 = use_ori or use_sp

        draw = ImageDraw.Draw(canvas)
        hw = self.config.handwriting
        natural_on = self.config.is_natural_mode()
        mult = line_height_multiplier or self.config.rendering.line_height_multiplier
        if role == "body" and line_height_multiplier is None:
            mult *= 1.03
        base_line_h = size_px * mult

        eff_indent = max(0.0, float(first_line_indent_px)) if align == "left" else 0.0
        wrap_width_px = max(60.0, max_width_px - eff_indent) if eff_indent > 0.0 else max_width_px

        if use_pass2:
            wrapped_lines = self.wrap_runs(
                runs, wrap_width_px, size_px, apply_spacing_headroom=use_sp
            )
            ori_pl = (
                orientation_planner
                if orientation_planner is not None
                else TextOrientationPlanner(
                    ori_cfg,
                    random.Random(ori_cfg.seed ^ int(round(x * 31 + y * 131))),
                )
            ) if use_ori else None
            sp_pl = (
                spacing_planner
                if spacing_planner is not None
                else TextSpacingPlanner(
                    sp_cfg,
                    random.Random(sp_cfg.seed ^ int(round(x * 37 + y * 137))),
                )
            ) if use_sp else None
            if sp_pl is not None:
                sp_pl.reset_paragraph_drift()
        else:
            wrapped_lines = self.wrap_runs(runs, wrap_width_px, size_px)
            ori_pl = None
            sp_pl = None

        if not wrapped_lines:
            return RenderTextResult(bbox=(x, y, x, y), end_y=y, line_count=0, rendered_text="")

        max_rot_deg = (
            0.0
            if (not allow_rotation or not hw.enabled or is_critical)
            else self.config.rotation.for_category(rotation_category)
        )

        # Keep related text blocks & table cells visually coherent: pick ONE font per block/cell
        # (whole-line selection is opt-in via coherent_block_font=False on multi-line prose blocks).
        block_text = " ".join("".join(r.text for r in ln) for ln in wrapped_lines)
        block_font_key: str | None = font_key_override
        if block_font_key is None and (coherent_block_font or len(wrapped_lines) == 1):
            block_font_key = self.font_manager.select_font_key(
                role,
                block_text,
                rng,
                is_critical=is_critical,
                allow_secondary=allow_secondary_fonts,
                allow_mixed_prose=allow_mixed_prose,
            )

        min_x = float("inf")
        min_y = float("inf")
        max_x = float("-inf")
        max_bottom = float("-inf")
        rendered_line_texts: list[str] = []
        applied_rotations: list[float] = []
        applied_baselines: list[float] = []
        applied_font_keys: list[str] = []
        applied_char_rotations: list[float] = []
        applied_word_rotations: list[float] = []
        applied_line_rotations: list[float] = []
        applied_char_spacing_mults: list[float] = []
        applied_word_spacing_mults: list[float] = []
        applied_line_spacing_mults: list[float] = []
        overflowed_x = False
        overflowed_y = False

        cur_top = y
        for line_idx, line_runs in enumerate(wrapped_lines):
            if not line_runs:
                # Explicit blank line gap preserved from "\n\n"
                cur_top += base_line_h * 0.55
                rendered_line_texts.append("")
                if physics_state is not None:
                    physics_state.reset_paragraph()
                continue

            page_progress = max(0.0, min(1.0, cur_top / max(1.0, float(self.config.page.height))))

            line_text_str = "".join(r.text for r in line_runs)
            line_has_math = is_protected_math_or_code(line_text_str) or any(
                r.is_subscript or r.is_superscript for r in line_runs
            )

            # Determine coherent line-level font (never switches character-by-character; protects math/critical)
            if block_font_key is not None:
                line_font_key = (
                    PRIMARY_FONT_KEY
                    if (line_has_math and not allow_mixed_prose)
                    else block_font_key
                )
            else:
                line_font_key = self.font_manager.select_font_key(
                    role,
                    line_text_str,
                    rng,
                    is_critical=is_critical,
                    allow_secondary=allow_secondary_fonts,
                    allow_mixed_prose=allow_mixed_prose,
                )

            applied_font_keys.append(line_font_key)
            line_chars_by_font: dict[str, int] = {}

            line_x_jitter = (
                rng.uniform(-hw.line_position_variation, hw.line_position_variation)
                if hw.enabled and align == "left" and not is_critical
                else 0.0
            )
            line_y_jitter = (
                rng.uniform(-hw.line_spacing_variation, hw.line_spacing_variation)
                if hw.enabled and line_idx > 0
                else 0.0
            )
            baseline_y = cur_top + size_px * 0.86 + line_y_jitter

            line_plain_w = sum(
                self.measure_text_width(
                    r.text,
                    size_px,
                    font_key=line_font_key,
                    is_bold=r.is_bold,
                    is_superscript=r.is_superscript,
                    is_subscript=r.is_subscript,
                )
                for r in line_runs
            )
            if align == "right":
                cursor_x = x + max(0.0, max_width_px - 8.0 - line_plain_w)
            elif align == "center":
                cursor_x = x + max(0.0, (max_width_px - line_plain_w) * 0.5)
            else:
                cursor_x = x + line_x_jitter + (eff_indent if line_idx == 0 else 0.0)

            phase = rng.uniform(0.0, math.tau) if hw.enabled else 0.0
            rhythm_phase = rng.uniform(0.0, math.tau) if hw.enabled else 0.0

            # Gentle line-level slope strictly within 40% of category rotation bound (0.0 on math/critical)
            if ori_pl is not None:
                line_slope_deg = ori_pl.sample_line_rotation(
                    role=role,
                    is_critical=is_critical,
                    align=align,
                    allow_rotation=allow_rotation,
                )
                applied_line_rotations.append(line_slope_deg)
                max_slope_drift_px: float | None = min(6.5, base_line_h * 0.16)
            else:
                line_slope_deg = (
                    rng.uniform(-max_rot_deg * 0.40, max_rot_deg * 0.40)
                    if (max_rot_deg > 0.0 and not line_has_math and not is_critical)
                    else 0.0
                )
                max_slope_drift_px = None
            line_slope_rad = math.radians(line_slope_deg)

            segments: list[list[StyledRun]] = []
            buf: list[StyledRun] = []
            for sr in line_runs:
                if sr.text == " ":
                    if buf:
                        segments.append(buf)
                        buf = []
                    segments.append([sr])
                else:
                    buf.append(sr)
            if buf:
                segments.append(buf)

            line_start_x = cursor_x
            word_idx = 0
            prev_effective_font_key: str | None = None
            for seg_idx, seg in enumerate(segments):
                is_space = len(seg) == 1 and seg[0].text == " "
                if is_space:
                    rg = self.font_manager.resolve_char(" ", size_px, font_key=line_font_key, record=False)
                    adv = self._measure_glyph(rg)
                    if sp_pl is not None:
                        w_mult = sp_pl.next_word_mult(
                            is_protected=(is_critical or role == "math" or align == "right")
                        )
                        extra_pad_px = 0.0
                        next_effective_font_key: str | None = None
                        for nxt in segments[seg_idx + 1:]:
                            if not (len(nxt) == 1 and nxt[0].text == " "):
                                nxt_txt = "".join(r.text for r in nxt)
                                nxt_prot = is_protected_token(nxt_txt) or any(
                                    r.is_subscript or r.is_superscript for r in nxt
                                )
                                next_effective_font_key = PRIMARY_FONT_KEY if nxt_prot else line_font_key
                                break
                        # Prevent slanted-prose (Caveat) -> upright math/protected token pinch
                        if (
                            prev_effective_font_key is not None
                            and next_effective_font_key is not None
                            and prev_effective_font_key != next_effective_font_key
                        ):
                            prim_rg = self.font_manager.resolve_char(
                                " ", size_px, font_key=PRIMARY_FONT_KEY, record=False
                            )
                            adv = max(adv, self._measure_glyph(prim_rg))
                            w_mult = max(1.0, w_mult)
                            if prev_effective_font_key == "caveat":
                                extra_pad_px = size_px * 0.10
                        applied_word_spacing_mults.append(w_mult)
                        line_prog = max(0.0, min(1.0, (cursor_x - line_start_x) / max(120.0, max_width_px)))
                        fat_w_mult = (
                            physics_state.fatigue_word_spacing_mult(
                                line_prog,
                                page_progress,
                                is_protected=(is_critical or role == "math" or align == "right" or is_table_role),
                            )
                            if physics_state is not None
                            else 1.0
                        )
                        cursor_x += max(3.0, adv * w_mult * fat_w_mult + extra_pad_px)
                    elif hw.enabled and align != "right":
                        rhythm_w = math.sin(rhythm_phase + word_idx * 0.7) * (hw.word_spacing_variation * 0.35)
                        w_jitter = rng.uniform(-hw.word_spacing_variation * 0.65, hw.word_spacing_variation * 0.65)
                        # Keep tighter word spacing inside critical table cells
                        if is_critical:
                            w_jitter *= 0.4
                            rhythm_w *= 0.4
                        line_prog = max(0.0, min(1.0, (cursor_x - line_start_x) / max(120.0, max_width_px)))
                        fat_w_mult = (
                            physics_state.fatigue_word_spacing_mult(
                                line_prog,
                                page_progress,
                                is_protected=(is_critical or role == "math" or is_table_role),
                            )
                            if physics_state is not None
                            else 1.0
                        )
                        cursor_x += max(3.0, (adv + w_jitter + rhythm_w) * fat_w_mult)
                    else:
                        cursor_x += adv
                    continue

                word_idx += 1
                seg_text = "".join(r.text for r in seg)
                has_script = any(r.is_subscript or r.is_superscript for r in seg)
                token_protected = is_protected_token(seg_text) or has_script
                safe_plain = (not token_protected) and self._is_safe_plain_word(seg)
                # Strict protection: inline math, numbers, variables, and algorithm identifiers
                # ALWAYS use Architects Daughter even inside a secondary-font prose paragraph!
                effective_font_key = PRIMARY_FONT_KEY if token_protected else line_font_key
                prev_effective_font_key = effective_font_key
                seg_non_ws = sum(1 for ch in seg_text if not ch.isspace())
                line_chars_by_font[effective_font_key] = line_chars_by_font.get(effective_font_key, 0) + seg_non_ws

                # Subtle word-level size variation (disabled on math, numbers, critical cells, and right-aligned headers)
                if hw.enabled and natural_on and safe_plain and not is_critical and align != "right" and hw.size_variation > 0:
                    size_mult = 1.0 + rng.uniform(-hw.size_variation, hw.size_variation)
                    word_size = max(10, int(round(size_px * size_mult)))
                else:
                    word_size = size_px

                rhythm_char_sp = (
                    math.sin(rhythm_phase + word_idx * 0.55) * (hw.character_spacing_variation * 0.25)
                    if (hw.enabled and safe_plain and not is_critical and align != "right")
                    else 0.0
                )

                # Word-level rotation strictly bounded by category max (0.0 for math/critical/non-plain)
                char_angles_word: list[float] | None = None
                rot_token_protected = token_protected and (not ml_cfg.enabled or ml_cfg.lock_rotation)
                if ori_pl is not None:
                    word_angle, char_angles_word = ori_pl.plan_word_and_char_rotations(
                        seg,
                        line_slope_deg,
                        is_critical=is_critical,
                        allow_rotation=allow_rotation,
                        token_protected=rot_token_protected,
                    )
                    applied_word_rotations.append(word_angle)
                    applied_char_rotations.extend(char_angles_word)
                elif max_rot_deg > 0.0 and safe_plain and not is_critical:
                    word_angle = rng.uniform(-max_rot_deg, max_rot_deg)
                else:
                    word_angle = 0.0
                applied_rotations.append(word_angle)

                char_mults_word: list[float] | None = None
                if sp_pl is not None:
                    char_mults_word = []
                    for sr in seg:
                        sr_script = sr.is_subscript or sr.is_superscript
                        for ch in sr.text:
                            sp_math_lock = bool(ml_cfg.enabled and ml_cfg.lock_spacing)
                            ch_prot = (
                                (token_protected and sp_math_lock)
                                or is_critical
                                or align == "right"
                                or sr_script
                                or (ch.isdigit() and sp_math_lock)
                                or (not ch.isascii())
                            )
                            cm = sp_pl.next_char_mult(is_protected=ch_prot)
                            char_mults_word.append(cm)
                    applied_char_spacing_mults.extend(char_mults_word)

                width_scale = (
                    1.0 + rng.uniform(-hw.width_variation, hw.width_variation)
                    if (hw.enabled and natural_on and safe_plain and not is_critical and align != "right" and hw.width_variation > 0)
                    else 1.0
                )

                ori_eligible_word = (
                    ori_pl is not None
                    and is_eligible_prose_word(seg, protect_math=ori_cfg.protect_math)
                    and not token_protected
                    and not is_critical
                    and allow_rotation
                )
                has_any_char_rot = bool(char_angles_word and any(abs(a) > 0.005 for a in char_angles_word))
                use_strip = (
                    (safe_plain and (abs(word_angle) > 0.005 or abs(width_scale - 1.0) > 0.002))
                    or (ori_eligible_word and (abs(word_angle) > 0.005 or has_any_char_rot))
                )
                line_prog_word = max(0.0, min(1.0, (cursor_x - line_start_x) / max(120.0, max_width_px)))
                seg_ink_protected = bool(token_protected or is_critical or is_table_role or role == "math")
                seg_ink_rgb = (
                    physics_state.fatigue_ink_rgb(
                        self.ink_color, line_prog_word, page_progress, is_protected=seg_ink_protected
                    )
                    if physics_state is not None
                    else (0, 0, 0)
                )
                if use_strip:
                    new_x, top_b, bot_b = self._draw_natural_word_strip(
                        canvas,
                        cursor_x,
                        baseline_y,
                        seg,
                        word_size,
                        effective_font_key,
                        rng,
                        word_angle,
                        width_scale,
                        phase,
                        line_slope_rad,
                        cursor_x - line_start_x,
                        max_width_px,
                        rhythm_char_sp,
                        applied_baselines,
                        char_angles=char_angles_word,
                        char_spacing_mults=char_mults_word,
                        max_slope_drift_px=max_slope_drift_px,
                        physics_state=physics_state,
                        ink_rgba=(seg_ink_rgb[0], seg_ink_rgb[1], seg_ink_rgb[2], 255),
                    )
                    cursor_x = new_x
                    min_y = min(min_y, top_b)
                    max_bottom = max(max_bottom, bot_b)
                else:
                    prev_was_sub = False
                    ch_cursor_idx = 0
                    is_lead_marker = (word_idx == 1 and bool(_STEP_MARKER_RE.match(seg_text)))
                    is_ref_tok = bool(_REF_TOKEN_RE.match(seg_text))
                    for sr in seg:
                        for ch in sr.text:
                            if prev_was_sub and ch == ".":
                                cursor_x += max(1.5, word_size * 0.06)
                            rg = self.font_manager.resolve_char(
                                ch,
                                word_size,
                                font_key=effective_font_key,
                                force_superscript=sr.is_superscript,
                                force_subscript=sr.is_subscript,
                                record=True,
                            )
                            adv = self._measure_glyph(rg, is_bold=sr.is_bold)
                            jy = self._compute_baseline_offset(
                                cursor_x - line_start_x,
                                max_width_px,
                                phase,
                                line_slope_rad,
                                rng,
                                is_math=rg.is_math_symbol or ch.isdigit() or token_protected,
                                max_slope_drift_px=max_slope_drift_px,
                                physics_state=physics_state,
                            )
                            applied_baselines.append(jy)
                            p_dx, p_dy, b_rad_scale = (0.0, 0.0, 1.0)
                            if use_punct_micro and not is_critical and role != "math":
                                # Protect digits, math operators, and non-marker math tokens strictly
                                ch_is_math_locked = (
                                    ch.isdigit()
                                    or sr.is_subscript
                                    or sr.is_superscript
                                    or (
                                        token_protected
                                        and not is_ref_tok
                                        and not is_lead_marker
                                    )
                                )
                                is_marker_ch = is_lead_marker and (not ch.isdigit())
                                p_dx, p_dy, b_rad_scale = compute_punctuation_micro_variation(
                                    ch,
                                    rng,
                                    is_list_marker=is_marker_ch,
                                    is_ref_bracket=(is_ref_tok and ch in "[]"),
                                    is_protected_math=ch_is_math_locked,
                                )
                            if char_mults_word is not None and ch_cursor_idx < len(char_mults_word):
                                step = max(adv * 0.84, adv * char_mults_word[ch_cursor_idx])
                            elif (
                                hw.enabled
                                and align != "right"
                                and not rg.is_math_symbol
                                and not ch.isdigit()
                                and not token_protected
                            ):
                                sp_scale = 0.45 if is_critical else 0.65
                                jx = (
                                    rng.uniform(
                                        -hw.character_spacing_variation * sp_scale,
                                        hw.character_spacing_variation * sp_scale,
                                    )
                                    + rhythm_char_sp
                                )
                                step = max(adv * 0.86, adv + jx)
                            else:
                                step = adv

                            self._draw_glyph_baseline(
                                draw,
                                cursor_x + p_dx,
                                baseline_y + jy + p_dy,
                                rg,
                                sr.is_bold,
                                ink_fill=(seg_ink_rgb if physics_state is not None else None),
                                bullet_radius_scale=b_rad_scale,
                            )
                            cursor_x += max(1.0, step)
                            prev_was_sub = sr.is_subscript or (ch in SUBSCRIPT_MAP) or (rg.font_source == "primary_sub")
                            ch_cursor_idx += 1

                    min_y = min(min_y, baseline_y - word_size * 0.86)
                    max_bottom = max(max_bottom, baseline_y + word_size * 0.30)

            # Record exact empirical font character usage for this line
            dominant_fk = (
                max(line_chars_by_font.items(), key=lambda kv: kv[1])[0]
                if line_chars_by_font
                else line_font_key
            )
            for fk, cnt in line_chars_by_font.items():
                self.font_manager._font_char_counts[fk] += cnt
            if line_chars_by_font:
                self.font_manager._font_line_counts[dominant_fk] += 1

            min_x = min(min_x, line_start_x)
            max_x = max(max_x, cursor_x)
            if cursor_x > x + max_width_px + 4.0:
                overflowed_x = True
            rendered_line_texts.append(line_text_str)
            if sp_pl is not None:
                line_sp_mult, eff_line_h = sp_pl.next_line_step(
                    base_line_h,
                    size_px,
                    is_protected=(is_critical or role == "math" or role == "table_critical"),
                )
                applied_line_spacing_mults.append(line_sp_mult)
                cur_top += eff_line_h
            else:
                cur_top += base_line_h
            if physics_state is not None:
                physics_state.advance_line()

        if max_y is not None and max_bottom > max_y + 4.0:
            overflowed_y = True

        details: list[str] = []
        if overflowed_x:
            details.append(f"horizontal overflow ({max_x:.1f} > {x + max_width_px:.1f})")
        if overflowed_y and max_y is not None:
            details.append(f"vertical overflow ({max_bottom:.1f} > {max_y:.1f})")

        return RenderTextResult(
            bbox=(min_x, min_y, max_x, max_bottom),
            end_y=cur_top,
            line_count=len(wrapped_lines),
            rendered_text="\n".join(rendered_line_texts),
            overflowed_x=overflowed_x,
            overflowed_y=overflowed_y,
            overflow_detail="; ".join(details),
            applied_rotations=applied_rotations,
            applied_baselines=applied_baselines,
            applied_font_keys=applied_font_keys,
            applied_char_rotations=applied_char_rotations,
            applied_word_rotations=applied_word_rotations,
            applied_line_rotations=applied_line_rotations,
            applied_char_spacing_mults=applied_char_spacing_mults,
            applied_word_spacing_mults=applied_word_spacing_mults,
            applied_line_spacing_mults=applied_line_spacing_mults,
        )
