"""Font management, multi-font natural variation, glyph coverage inspection, and math fallbacks."""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from tulisin.config import AppConfig, discover_fallback_fonts

PRIMARY_FONT_KEY = "architects_daughter"

SUBSCRIPT_MAP: dict[str, str] = {
    "₀": "0",
    "₁": "1",
    "₂": "2",
    "₃": "3",
    "₄": "4",
    "₅": "5",
    "₆": "6",
    "₇": "7",
    "₈": "8",
    "₉": "9",
    "₊": "+",
    "₋": "-",
    "₌": "=",
    "₍": "(",
    "₎": ")",
    "ᵢ": "i",
    "ⱼ": "j",
    "ₙ": "n",
}

SUPERSCRIPT_MAP: dict[str, str] = {
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "⁺": "+",
    "⁻": "-",
    "⁼": "=",
    "⁽": "(",
    "⁾": ")",
    "ⁿ": "n",
    "ⁱ": "i",
    "ʰ": "h",
    "ᵏ": "k",
    "ᵐ": "m",
}

LIGATURE_MAP: dict[str, str] = {
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬀ": "ff",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
}

MATH_SYMBOL_CHARS: set[str] = set(
    "αβγδεζηθικλμνξπρστυφχψωΘΩΣΠΔ"
    "←↑→↓↔⇒⇐⇔"
    "≤≥≠≈≡∞∑∏√∅∎±×÷−·⌊⌋⌈⌉"
    "∈∉⊂⊆∪∩∧∨¬∀∃⋮⋯"
    "+-=<>|/{}[]()"
)

# Strict detector for tokens/lines containing math, numbers, variable names, or algorithm notation
_PROTECTED_MATH_RE = re.compile(
    r"[0-9=≤≥≠≈<>×÷−→←↔⌊⌋⌈⌉αβγδεζηθικλμνξπρστυφχψωΘΩ∅∞∑√{}\[\]]"
    r"|\|[^\|\s]+\|"                   # vertical-bar cardinality/norm e.g. |V|, |E|, |BF(z)|
    r"|\b[A-Za-z][–-][A-Za-z]\b"       # single-letter vertex/edge/range pairs e.g. A–H, D–H, u–v
    r"|\b[a-zA-Z_]{2,}\([a-zA-Z0-9_]*" # function-call spans e.g. fib(n), deg(u), find(u), root(v)
    r"|\b[a-z]+[A-Z][a-zA-Z]*\b"       # camelCase algorithm/var names e.g. deleteMin, newNode, eC, mC
    r"|\b[A-Z]{2,}\("                  # BF(, AVL(, etc.
    r"|\b[a-zA-Z]\([a-zA-Z0-9]+\)"     # h(left), W(8), f(n), O(h), O(1), F(h)
    r"|[A-Za-z0-9]+\.[a-zA-Z]+"        # 600.right, prev.next
)

_ALGO_ACRONYM_TOKENS: set[str] = {
    "AVL", "BST", "BFS", "DFS", "MST", "SPT", "DAG", "TSP", "RR", "LL", "LR", "RL",
    "LR/RL", "BF", "HEAD", "TAIL", "NULL", "NIM", "DSA",
}

_PLAIN_WORD_RE = re.compile(r"^[A-Za-z][a-z'-]*[.,:;!?]?$")


def is_protected_math_or_code(text: str) -> bool:
    """Return True if text contains math expressions, numbers, variables, or algorithm notation."""
    if not text:
        return False
    if any(ch in SUBSCRIPT_MAP or ch in SUPERSCRIPT_MAP for ch in text):
        return True
    return bool(_PROTECTED_MATH_RE.search(text))


def is_protected_token(token: str) -> bool:
    """Return True if a single word/token is math, a number, a variable name, or an algorithm identifier."""
    stripped = token.strip(".,:;!?()\"'")
    if not stripped:
        return False
    if is_protected_math_or_code(token):
        return True
    # Single-letter mathematical variable (z, y, H, h, n, x, etc.), excluding English 'a'/'A'/'I'
    if len(stripped) == 1 and stripped.isalpha() and stripped not in ("a", "A", "I"):
        return True
    # Possessive variable like y's
    if len(stripped) == 3 and stripped[1:] == "'s" and stripped[0].isalpha():
        return True
    if stripped in _ALGO_ACRONYM_TOKENS:
        return True
    # Mathematical operator / complexity tokens like log, max, min, lim when paired or standalone
    if stripped in ("log", "ln", "max", "min", "lim", "O(log", "Θ(log"):
        return True
    return False


def is_eligible_prose_block(text: str) -> bool:
    """Return True for pure prose blocks OR multi-word explanatory prose paragraphs (>=70% plain prose chars
    and <=46% protected tokens).

    Short math/code snippets, equation blocks, and heavily math-interleaved sentences (like Page 12 C1 intro)
    return False so they stay strictly in upright Architects Daughter.
    """
    if not text or not text.strip():
        return False
    if not is_protected_math_or_code(text):
        return True
    tokens = text.split()
    plain_words = [
        t for t in tokens
        if len(t.strip(".,:;!?()\"'")) >= 2
        and _PLAIN_WORD_RE.match(t.strip("()\"'"))
        and not is_protected_token(t)
    ]
    if len(plain_words) < 6:
        return False
    plain_chars = sum(len(w.strip(".,:;!?()\"'")) for w in plain_words)
    total_non_ws = sum(1 for ch in text if not ch.isspace())
    if total_non_ws <= 0 or (plain_chars / total_non_ws) < 0.70:
        return False
    protected_count = sum(1 for t in tokens if is_protected_token(t))
    return (protected_count / max(1, len(tokens))) <= 0.46


@dataclass
class LoadedHandwritingFont:
    key: str
    family: str
    path: Path
    cmap: set[int]
    optical_scale: float = 1.0


@dataclass
class ResolvedGlyph:
    original_char: str
    render_text: str
    font: ImageFont.FreeTypeFont
    font_source: str  # "primary" | "secondary:<key>" | "primary_sub" | "primary_sup" | fallback filename | "missing"
    font_key: str     # "architects_daughter" | "caveat" | "patrick_hand" | "fallback"
    size_px: int
    y_offset_px: float = 0.0
    is_math_symbol: bool = False
    is_fallback: bool = False
    is_missing: bool = False


class FontManager:
    """Loads Architects Daughter + optional secondary fonts, tracks coverage, fallbacks & distribution."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.primary_path: Path = config.resolve_path(config.font.path)
        if not self.primary_path.exists():
            raise FileNotFoundError(
                f"Primary handwriting font not found at {self.primary_path}. "
                "Download ArchitectsDaughter-Regular.ttf from Google Fonts."
            )

        self.primary_cmap: set[int] = self._load_cmap(self.primary_path)
        self.primary_metadata: dict[str, str] = self._load_metadata(self.primary_path)

        family = self.primary_metadata.get("family", "")
        if "architects daughter" not in family.lower():
            raise ValueError(
                f"Font at {self.primary_path} has family {family!r}, expected 'Architects Daughter'."
            )

        self.handwriting_fonts: dict[str, LoadedHandwritingFont] = {
            PRIMARY_FONT_KEY: LoadedHandwritingFont(
                key=PRIMARY_FONT_KEY,
                family=self.primary_metadata.get("family", "Architects Daughter"),
                path=self.primary_path,
                cmap=self.primary_cmap,
                optical_scale=1.0,
            )
        }

        # Load configured secondary handwriting fonts if available on disk
        for key, spec in config.secondary_fonts.fonts.items():
            sec_path = config.resolve_path(spec.path)
            if not sec_path.exists():
                continue
            sec_meta = self._load_metadata(sec_path)
            self.handwriting_fonts[key] = LoadedHandwritingFont(
                key=key,
                family=sec_meta.get("family", spec.family),
                path=sec_path,
                cmap=self._load_cmap(sec_path),
                optical_scale=float(spec.optical_scale),
            )

        self.fallback_paths: list[Path] = []
        self.fallback_cmaps: dict[Path, set[int]] = {}
        self.fallback_calibration: dict[Path, tuple[float, float]] = {}
        self._primary_optical_metrics: dict[str, float] | None = None
        for raw_fb in discover_fallback_fonts(config.font.fallback_fonts):
            fb_path = Path(raw_fb) if Path(raw_fb).is_absolute() else config.resolve_path(raw_fb)
            if fb_path.exists():
                self.fallback_paths.append(fb_path)
                self.fallback_cmaps[fb_path] = self._load_cmap(fb_path)
                self.fallback_calibration[fb_path] = self._compute_fallback_calibration(fb_path)

        self._font_cache: dict[tuple[Path, int], ImageFont.FreeTypeFont] = {}
        self._fallback_counts: Counter[tuple[str, str]] = Counter()
        self._missing_counts: Counter[str] = Counter()
        self._font_line_counts: Counter[str] = Counter()
        self._font_char_counts: Counter[str] = Counter()

    @staticmethod
    def _load_cmap(font_path: Path) -> set[int]:
        with TTFont(font_path) as tt:
            cmap = tt.getBestCmap() or {}
            return set(cmap.keys())

    @staticmethod
    def _load_metadata(font_path: Path) -> dict[str, str]:
        with TTFont(font_path) as tt:
            name_table = tt["name"]
            meta: dict[str, str] = {}
            for rec in name_table.names:
                if rec.nameID == 1 and "family" not in meta:
                    meta["family"] = rec.toUnicode()
                elif rec.nameID == 2 and "subfamily" not in meta:
                    meta["subfamily"] = rec.toUnicode()
                elif rec.nameID == 4 and "full_name" not in meta:
                    meta["full_name"] = rec.toUnicode()
                elif rec.nameID == 6 and "postscript_name" not in meta:
                    meta["postscript_name"] = rec.toUnicode()
            return meta

    def reset_tracking(self) -> None:
        self._fallback_counts.clear()
        self._missing_counts.clear()
        self._font_line_counts.clear()
        self._font_char_counts.clear()

    def record_line_font(self, font_key: str, char_count: int) -> None:
        if char_count <= 0:
            return
        self._font_line_counts[font_key] += 1
        self._font_char_counts[font_key] += char_count

    def get_font_distribution_report(self) -> dict[str, dict[str, Any]]:
        total_chars = sum(self._font_char_counts.values())
        total_lines = sum(self._font_line_counts.values())
        report: dict[str, dict[str, Any]] = {}
        for key in self.handwriting_fonts:
            chars = self._font_char_counts.get(key, 0)
            lines = self._font_line_counts.get(key, 0)
            if chars == 0 and lines == 0 and key != PRIMARY_FONT_KEY:
                continue
            report[key] = {
                "family": self.handwriting_fonts[key].family,
                "lines": lines,
                "chars": chars,
                "line_pct": round((lines / total_lines) * 100.0, 2) if total_lines else 0.0,
                "char_pct": round((chars / total_chars) * 100.0, 2) if total_chars else 0.0,
            }
        return report

    def plan_block_fonts(
        self,
        eligible_blocks: list[tuple[str, str, int]],
        rng: random.Random,
    ) -> dict[str, str]:
        """Deterministically assign whole-block fonts across a page to hit configured distribution coherently.

        Args:
            eligible_blocks: list of (block_key, role, eligible_prose_char_count)
            rng: deterministic page RNG

        Returns:
            mapping of block_key -> font_key ("architects_daughter" | "caveat" | "patrick_hand")
        """
        assignments = {bk: PRIMARY_FONT_KEY for bk, _, _ in eligible_blocks}
        if not self.config.is_natural_mode() or not eligible_blocks:
            return assignments

        locked_roles = {"heading", "subheading", "title", "eyebrow", "header"}
        eligible_blocks = [
            (bk, role, cnt) for bk, role, cnt in eligible_blocks if role not in locked_roles
        ]
        if not eligible_blocks:
            return assignments

        total_chars = sum(max(0, ch) for _, _, ch in eligible_blocks)
        if total_chars <= 0:
            return assignments

        dist = self.config.secondary_fonts.distribution
        cav_target = (
            float(dist.get("caveat", 0.12)) * total_chars
            if "caveat" in self.handwriting_fonts
            else 0.0
        )
        pat_target = (
            float(dist.get("patrick_hand", 0.08)) * total_chars
            if "patrick_hand" in self.handwriting_fonts
            else 0.0
        )

        # Strict caps prevent a single huge paragraph from skewing secondary share outside readable bounds
        cav_max = min(total_chars * 0.18, cav_target * 1.45 + 30.0)
        pat_max = min(total_chars * 0.12, pat_target * 1.45 + 25.0)

        used: set[str] = set()

        def allocate(font_key: str, target_chars: float, max_chars: float, preferred_roles: set[str]) -> None:
            if target_chars <= 0:
                return
            candidates = [
                (bk, role, cnt)
                for bk, role, cnt in eligible_blocks
                if bk not in used and cnt > 0 and cnt <= max_chars
            ]
            if not candidates:
                return
            # Deterministic tie-break order prioritizing role affinity + closest fit to target budget
            scored = []
            for bk, role, cnt in candidates:
                role_bonus = 0 if role in preferred_roles else 1
                tie = rng.random()
                scored.append((role_bonus, abs(cnt - target_chars), tie, bk, cnt))
            scored.sort()

            acc = 0.0
            for _, _, _, bk, cnt in scored:
                if acc >= target_chars * 0.82:
                    break
                if acc + cnt <= max_chars:
                    assignments[bk] = font_key
                    used.add(bk)
                    acc += cnt

        # Caveat: secondary explanations, intro/body paragraphs, subtitles
        allocate("caveat", cav_target, cav_max, {"body", "subtitle", "callout_body", "list_item"})
        # Patrick Hand: short labels, footers, annotations, selected shorter prose blocks
        allocate("patrick_hand", pat_target, pat_max, {"footer", "table_label", "short_label", "body"})

        return assignments

    def select_font_key(
        self,
        role: str,
        text: str,
        rng: random.Random,
        *,
        is_critical: bool = False,
        allow_secondary: bool = True,
        allow_mixed_prose: bool = False,
    ) -> str:
        """Deterministically choose a line/block handwriting font while protecting math & critical data."""
        if not allow_secondary or is_critical or not self.config.is_natural_mode():
            return PRIMARY_FONT_KEY
        if role in ("heading", "subheading", "title", "eyebrow", "header"):
            return PRIMARY_FONT_KEY
        if allow_mixed_prose:
            if not is_eligible_prose_block(text):
                return PRIMARY_FONT_KEY
        else:
            if is_protected_math_or_code(text):
                return PRIMARY_FONT_KEY

        dist = self.config.secondary_fonts.distribution
        w_ad = max(0.0, float(dist.get(PRIMARY_FONT_KEY, 0.80)))
        w_cav = max(0.0, float(dist.get("caveat", 0.12))) if "caveat" in self.handwriting_fonts else 0.0
        w_pat = max(0.0, float(dist.get("patrick_hand", 0.08))) if "patrick_hand" in self.handwriting_fonts else 0.0

        # Role-aware affinity matching recommended natural handwriting usage while preserving global targets:
        # - Caveat: occasional headings, subtitles, annotations, and secondary prose explanations
        # - Patrick Hand: short labels, annotations, and occasional prose lines
        if role in ("heading", "title", "subtitle", "footer"):
            w_pat *= 0.60
        elif role in ("header", "table_label", "short_label"):
            w_cav *= 0.45
            w_pat *= 1.60
        elif role in ("table_prose", "body", "callout_body", "list_item"):
            w_cav *= 1.05
            w_pat *= 1.05

        total = w_ad + w_cav + w_pat
        if total <= 0.0:
            return PRIMARY_FONT_KEY

        r = rng.random() * total
        if r < w_ad:
            return PRIMARY_FONT_KEY
        if r < w_ad + w_cav:
            return "caveat"
        return "patrick_hand"

    def get_font(self, font_path: Path, size_px: int) -> ImageFont.FreeTypeFont:
        size_px = max(8, int(round(size_px)))
        key = (font_path, size_px)
        if key not in self._font_cache:
            self._font_cache[key] = ImageFont.truetype(str(font_path), size=size_px)
        return self._font_cache[key]

    def get_primary_font(self, size_px: int) -> ImageFont.FreeTypeFont:
        return self.get_font(self.primary_path, size_px)

    def has_primary_glyph(self, ch: str) -> bool:
        return ord(ch) in self.primary_cmap

    def inspect_text_coverage(self, text: str) -> dict[str, Any]:
        """Inspect glyph coverage for a string without altering tracking counters."""
        native: set[str] = set()
        script_scaled: set[str] = set()
        fallback: dict[str, str] = {}
        missing: set[str] = set()

        for ch in text:
            if ch.isspace():
                continue
            if self.has_primary_glyph(ch):
                native.add(ch)
            elif ch in SUBSCRIPT_MAP and self.has_primary_glyph(SUBSCRIPT_MAP[ch]):
                script_scaled.add(ch)
            elif ch in SUPERSCRIPT_MAP and self.has_primary_glyph(SUPERSCRIPT_MAP[ch]):
                script_scaled.add(ch)
            elif ch in LIGATURE_MAP and all(self.has_primary_glyph(c) for c in LIGATURE_MAP[ch]):
                script_scaled.add(ch)
            else:
                fb_path = self._find_fallback(ch)
                if fb_path is not None:
                    fallback[ch] = fb_path.name
                else:
                    missing.add(ch)

        return {
            "primary_family": self.primary_metadata.get("family"),
            "loaded_secondary_fonts": [
                {"key": k, "family": f.family, "optical_scale": f.optical_scale}
                for k, f in self.handwriting_fonts.items()
                if k != PRIMARY_FONT_KEY
            ],
            "native_count": len(native),
            "script_scaled": sorted(script_scaled),
            "fallback": {k: fallback[k] for k in sorted(fallback)},
            "missing": sorted(missing),
        }

    @staticmethod
    def compute_font_optical_metrics(font_path: Path) -> dict[str, float]:
        """Compute cap-height/x-height ratios from OS/2 metrics (falling back to glyph bounds)."""
        with TTFont(font_path) as tt:
            upm = float(tt["head"].unitsPerEm or 1000)
            os2 = tt["OS/2"] if "OS/2" in tt else None
            cap_os2 = getattr(os2, "sCapHeight", None) if os2 is not None else None
            xh_os2 = getattr(os2, "sxHeight", None) if os2 is not None else None
            hhea = tt["hhea"] if "hhea" in tt else None
            asc = float(getattr(hhea, "ascent", upm * 0.8)) / upm
            desc = float(getattr(hhea, "descent", -upm * 0.2)) / upm
        cap_ratio = float(cap_os2) / upm if cap_os2 else 0.0
        xh_ratio = float(xh_os2) / upm if xh_os2 else 0.0
        if cap_ratio <= 0.0 or xh_ratio <= 0.0:
            ref_sz = 64
            fnt = ImageFont.truetype(str(font_path), size=ref_sz)
            if cap_ratio <= 0.0:
                bb = fnt.getbbox("H", anchor="ls")
                cap_ratio = max(0.0, float(bb[3] - bb[1]) / ref_sz) if bb else 0.70
            if xh_ratio <= 0.0:
                bb = fnt.getbbox("x", anchor="ls")
                xh_ratio = max(0.0, float(bb[3] - bb[1]) / ref_sz) if bb else 0.50
        return {
            "upm": upm,
            "cap_ratio": round(cap_ratio, 4),
            "xh_ratio": round(xh_ratio, 4),
            "ascent_ratio": round(asc, 4),
            "descent_ratio": round(desc, 4),
        }

    def _compute_fallback_calibration(self, fb_path: Path) -> tuple[float, float]:
        """Return (optical_scale, y_offset_ratio) for a fallback font.

        Priority:
        1. Explicit configured match in ``config.font.fallback_metrics`` (by filename substring).
        2. Optional auto-normalization when ``config.font.auto_normalize_fallbacks`` is enabled
           (blending cap-height & x-height ratios without forcing vertical offset if already aligned).
        3. Calibrated baseline default ``(0.94, 0.0)``.
        """
        fname = fb_path.name.lower()
        for key, spec in self.config.font.fallback_metrics.items():
            if key and key.lower() in fname:
                return (float(spec.optical_scale), float(spec.y_offset_ratio))

        if self.config.font.auto_normalize_fallbacks:
            if self._primary_optical_metrics is None:
                self._primary_optical_metrics = self.compute_font_optical_metrics(self.primary_path)
            fb_m = self.compute_font_optical_metrics(fb_path)
            p_cap = self._primary_optical_metrics["cap_ratio"]
            p_xh = self._primary_optical_metrics["xh_ratio"]
            f_cap = max(0.25, fb_m["cap_ratio"])
            f_xh = max(0.20, fb_m["xh_ratio"])
            # 60/40 cap-height + x-height optical blend clamped to safe legible bounds
            blend = 0.60 * (p_cap / f_cap) + 0.40 * (p_xh / f_xh)
            opt_scale = max(0.70, min(1.12, round(blend, 3)))
            return (opt_scale, 0.0)

        return (0.94, 0.0)

    def get_fallback_calibration_report(self) -> dict[str, dict[str, Any]]:
        """Return measured optical ratios and active scale/offset for primary and all fallback fonts."""
        p_metrics = self.compute_font_optical_metrics(self.primary_path)
        report: dict[str, Any] = {
            "primary": {
                "font": self.primary_path.name,
                **p_metrics,
            },
            "fallbacks": {},
        }
        for fp in self.fallback_paths:
            sc, y_off = self.fallback_calibration.get(fp, (0.94, 0.0))
            report["fallbacks"][fp.name] = {
                **self.compute_font_optical_metrics(fp),
                "optical_scale": sc,
                "y_offset_ratio": y_off,
            }
        return report

    def _find_fallback(self, ch: str) -> Path | None:
        cp = ord(ch)
        for fb_path in self.fallback_paths:
            if cp in self.fallback_cmaps[fb_path]:
                return fb_path
        return None

    def resolve_char(
        self,
        ch: str,
        size_px: int,
        *,
        font_key: str = PRIMARY_FONT_KEY,
        force_superscript: bool = False,
        force_subscript: bool = False,
        record: bool = True,
    ) -> ResolvedGlyph:
        """Resolve one character to its exact font, optical size, vertical offset, and fallback status."""
        if ch == "\u00a0":
            ch = " "

        is_math = ch in MATH_SYMBOL_CHARS or ch in SUBSCRIPT_MAP or ch in SUPERSCRIPT_MAP

        # Math symbols, digits, superscripts, and subscripts ALWAYS stay in primary Architects Daughter + math fallback
        if is_math or ch.isdigit() or force_superscript or force_subscript:
            font_key = PRIMARY_FONT_KEY

        # 0. Native subscript flag from PDF span (uniform scaling + offset for BOTH primary and fallback glyphs)
        if force_subscript:
            sub_size = max(10, int(round(size_px * 0.68)))
            sub_offset = size_px * 0.20
            if ch.isspace() or self.has_primary_glyph(ch):
                return ResolvedGlyph(
                    original_char=ch,
                    render_text=ch,
                    font=self.get_primary_font(sub_size),
                    font_source="primary_sub",
                    font_key=PRIMARY_FONT_KEY,
                    size_px=sub_size,
                    y_offset_px=sub_offset,
                    is_math_symbol=True,
                    is_fallback=False,
                )
            fb_path = self._find_fallback(ch)
            if fb_path is not None:
                fb_scale, fb_y_ratio = self.fallback_calibration.get(fb_path, (0.94, 0.0))
                fb_size = max(10, int(round(sub_size * fb_scale)))
                if record:
                    self._fallback_counts[(ch, fb_path.name)] += 1
                return ResolvedGlyph(
                    original_char=ch,
                    render_text=ch,
                    font=self.get_font(fb_path, fb_size),
                    font_source=fb_path.name,
                    font_key="fallback",
                    size_px=fb_size,
                    y_offset_px=sub_offset + fb_y_ratio * sub_size,
                    is_math_symbol=True,
                    is_fallback=True,
                )
            if record:
                self._missing_counts[ch] += 1
            return ResolvedGlyph(
                original_char=ch,
                render_text=ch,
                font=self.get_primary_font(sub_size),
                font_source="missing",
                font_key=PRIMARY_FONT_KEY,
                size_px=sub_size,
                y_offset_px=sub_offset,
                is_math_symbol=True,
                is_fallback=False,
                is_missing=True,
            )

        # 1. Native superscript flag from PDF span
        if force_superscript and self.has_primary_glyph(ch):
            sup_size = max(10, int(round(size_px * 0.68)))
            return ResolvedGlyph(
                original_char=ch,
                render_text=ch,
                font=self.get_primary_font(sup_size),
                font_source="primary_sup",
                font_key=PRIMARY_FONT_KEY,
                size_px=sup_size,
                y_offset_px=-size_px * 0.32,
                is_math_symbol=True,
                is_fallback=False,
            )

        # 2. Secondary handwriting font when explicitly selected for a pure-prose line/block
        if font_key != PRIMARY_FONT_KEY and font_key in self.handwriting_fonts:
            sec = self.handwriting_fonts[font_key]
            if ch.isspace() or ord(ch) in sec.cmap:
                opt_size = max(10, int(round(size_px * sec.optical_scale)))
                return ResolvedGlyph(
                    original_char=ch,
                    render_text=ch,
                    font=self.get_font(sec.path, opt_size),
                    font_source=f"secondary:{font_key}",
                    font_key=font_key,
                    size_px=opt_size,
                    y_offset_px=0.0,
                    is_math_symbol=False,
                    is_fallback=False,
                )

        # 3. Direct Architects Daughter glyph
        # Architects Daughter ships ¹/²/³ drawn at baseline height; route them to step 5 (primary_sup).
        if ch.isspace() or (
            self.has_primary_glyph(ch)
            and not (ch in ("¹", "²", "³") and self.has_primary_glyph(SUPERSCRIPT_MAP[ch]))
        ):
            return ResolvedGlyph(
                original_char=ch,
                render_text=ch,
                font=self.get_primary_font(size_px),
                font_source="primary",
                font_key=PRIMARY_FONT_KEY,
                size_px=size_px,
                y_offset_px=0.0,
                is_math_symbol=is_math,
                is_fallback=False,
            )

        # 4. Unicode subscript rendered natively in Architects Daughter (scaled + lowered)
        if ch in SUBSCRIPT_MAP and self.has_primary_glyph(SUBSCRIPT_MAP[ch]):
            base = SUBSCRIPT_MAP[ch]
            sub_size = max(10, int(round(size_px * 0.68)))
            if record:
                self._fallback_counts[(ch, "ArchitectsDaughter:subscript")] += 1
            return ResolvedGlyph(
                original_char=ch,
                render_text=base,
                font=self.get_primary_font(sub_size),
                font_source="primary_sub",
                font_key=PRIMARY_FONT_KEY,
                size_px=sub_size,
                y_offset_px=size_px * 0.16,
                is_math_symbol=True,
                is_fallback=True,
            )

        # 5. Unicode superscript rendered natively in Architects Daughter (scaled + raised)
        if ch in SUPERSCRIPT_MAP and self.has_primary_glyph(SUPERSCRIPT_MAP[ch]):
            base = SUPERSCRIPT_MAP[ch]
            sup_size = max(10, int(round(size_px * 0.68)))
            if record:
                self._fallback_counts[(ch, "ArchitectsDaughter:superscript")] += 1
            return ResolvedGlyph(
                original_char=ch,
                render_text=base,
                font=self.get_primary_font(sup_size),
                font_source="primary_sup",
                font_key=PRIMARY_FONT_KEY,
                size_px=sup_size,
                y_offset_px=-size_px * 0.30,
                is_math_symbol=True,
                is_fallback=True,
            )

        # 6. Typographic ligature decomposition
        if ch in LIGATURE_MAP and all(self.has_primary_glyph(c) for c in LIGATURE_MAP[ch]):
            if record:
                self._fallback_counts[(ch, "ArchitectsDaughter:ligature")] += 1
            return ResolvedGlyph(
                original_char=ch,
                render_text=LIGATURE_MAP[ch],
                font=self.get_primary_font(size_px),
                font_source="primary_ligature",
                font_key=PRIMARY_FONT_KEY,
                size_px=size_px,
                y_offset_px=0.0,
                is_math_symbol=False,
                is_fallback=True,
            )

        # 7. Fallback math/Unicode font chain
        fb_path = self._find_fallback(ch)
        if fb_path is not None:
            fb_scale, fb_y_ratio = self.fallback_calibration.get(fb_path, (0.94, 0.0))
            fb_size = max(10, int(round(size_px * fb_scale)))
            if record:
                self._fallback_counts[(ch, fb_path.name)] += 1
            return ResolvedGlyph(
                original_char=ch,
                render_text=ch,
                font=self.get_font(fb_path, fb_size),
                font_source=fb_path.name,
                font_key="fallback",
                size_px=fb_size,
                y_offset_px=fb_y_ratio * size_px,
                is_math_symbol=True,
                is_fallback=True,
            )

        # 8. Truly missing glyph — never silently replace with wrong character
        if record:
            self._missing_counts[ch] += 1
        return ResolvedGlyph(
            original_char=ch,
            render_text=ch,
            font=self.get_primary_font(size_px),
            font_source="missing",
            font_key=PRIMARY_FONT_KEY,
            size_px=size_px,
            y_offset_px=0.0,
            is_math_symbol=is_math,
            is_fallback=False,
            is_missing=True,
        )

    def get_fallbacks_report(self) -> list[dict[str, Any]]:
        items = []
        for (ch, strategy), count in sorted(self._fallback_counts.items(), key=lambda kv: ord(kv[0][0])):
            items.append(
                {
                    "char": ch,
                    "codepoint": f"U+{ord(ch):04X}",
                    "strategy": strategy,
                    "count": count,
                }
            )
        return items

    def get_missing_glyphs_report(self) -> list[dict[str, Any]]:
        items = []
        for ch, count in sorted(self._missing_counts.items(), key=lambda kv: ord(kv[0])):
            items.append(
                {
                    "char": ch,
                    "codepoint": f"U+{ord(ch):04X}",
                    "count": count,
                }
            )
        return items

    def size_for_role(self, role: str, pdf_font_size: float | None = None, scale_x: float = 4.1667) -> int:
        """Compute calibrated pixel font size for a semantic role and PDF span size."""
        fc = self.config.font
        if role == "title":
            return fc.title_size
        if role == "eyebrow":
            return fc.eyebrow_size
        if role == "heading":
            return fc.heading_size
        if role == "table":
            return fc.table_size
        if role == "footer":
            return fc.footer_size
        if pdf_font_size is not None:
            scaled = int(round(pdf_font_size * scale_x * fc.size_scale))
            return max(fc.min_size, min(fc.max_size, scaled))
        return fc.body_size

    def generate_specimen_sheet(self, output_path: Path) -> Path:
        """Generate a high-resolution multi-font & math fallback specimen PNG."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (2000, 1500), self.config.page.background)
        draw = ImageDraw.Draw(img)
        ink = self.config.page.ink

        y = 70
        title_font = self.get_primary_font(44)
        draw.text(
            (80, y),
            f"Font Specimen: {self.primary_metadata.get('family', 'Architects Daughter')} (+ Secondary Natural Fonts)",
            font=title_font,
            fill=ink,
        )
        y += 80

        loaded_summary = ", ".join(
            f"{f.family} (x{f.optical_scale:.2f})" for f in self.handwriting_fonts.values()
        )
        draw.text(
            (80, y),
            f"Loaded handwriting fonts: {loaded_summary}",
            font=self.get_primary_font(22),
            fill=ink,
        )
        y += 60
        draw.line([(80, y), (1920, y)], fill=ink, width=2)
        y += 45

        sample_sentence = "Tulisin Sample: 0123456789 [Title] [Note] f(x) = a·x² + b·x + c"
        for sz in (22, 26, 28, 31, 38, 48):
            fnt = self.get_primary_font(sz)
            draw.text((80, y), f"{sz:2d}px: {sample_sentence}", font=fnt, fill=ink)
            y += int(sz * 1.55)

        y += 25
        draw.line([(80, y), (1920, y)], fill=ink, width=2)
        y += 40
        draw.text(
            (80, y),
            "Optical Alignment Comparison at base_size = 28px (baseline anchored):",
            font=self.get_primary_font(26),
            fill=ink,
        )
        y += 72
        for fk, loaded in self.handwriting_fonts.items():
            line_sample = f"{loaded.family}: Chosen so that clean handwritten explanations stay natural and readable."
            x = 80.0
            for ch in line_sample:
                rg = self.resolve_char(ch, 28, font_key=fk, record=False)
                draw.text((x, y + rg.y_offset_px), rg.render_text, font=rg.font, fill=ink, anchor="ls")
                x += rg.font.getlength(rg.render_text)
            y += 58

        y += 20
        draw.line([(80, y), (1920, y)], fill=ink, width=2)
        y += 40
        draw.text((80, y), "Math, Subscripts & Fallback Symbols (28px, strictly Architects Daughter + Math Fallback):", font=self.get_primary_font(26), fill=ink)
        y += 68

        math_lines = [
            "Page 1 Math: Floor ⌊x⌋; h(empty) = −1, h(leaf) = 0; |BF(v)| ≤ 1; α = 2400 = 4 × 600; β = 10",
            "Subscripts: t₁ = 250, t₂ = 275; b₁ = 10, b₂ = 35; v₀ = B, eC = D–H; mC: M2 → M3; p₀ = C; e₁..e₄",
            "All-Doc Math: Θ(n log n), Ω(n), O(n²), ∅, ∞, ≈, ≠, ≥, ←, ↑, →, ↔, ⇒, ∑, √, 2ⁿ, c = 3/4, W(8) = 17",
        ]
        for line in math_lines:
            x = 80.0
            for ch in line:
                rg = self.resolve_char(ch, 28, font_key=PRIMARY_FONT_KEY, record=False)
                draw.text((x, y + rg.y_offset_px), rg.render_text, font=rg.font, fill=ink, anchor="ls")
                x += rg.font.getlength(rg.render_text)
            y += 60

        img.save(output_path, "PNG", dpi=(300, 300))
        return output_path
