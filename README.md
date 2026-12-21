# tulisin

A local, deterministic document-to-handwriting renderer that transforms **PDF**, **Word (`.docx` / `.doc` / `.odt`)**, **Markdown**, and **plain text** into high-resolution handwritten pages (300 DPI A4 portrait PNGs + combined PDF).

- **100% local & deterministic** — no paid APIs, no cloud services, no generative image models, and no GPU required. Fixed seeds reproduce identical pixels every time.
- **Built for both humans and AI agents** — use one-command shorthand (`tulisin notes.md`), a structured `--json` CLI mode with clean exit codes, or import the Python API directly.
- **Exact content preservation** — keeps all text, numbers, equations, tables, diagrams, and references intact, logging every glyph fallback and running automated QA checks on every rendered page.

---

## Key Features

- **Multi-format input:**
  - `.pdf` — full PyMuPDF extraction with tables, callouts, rules, vector diagrams, and layout preservation
  - `.docx` — pure-Python OOXML parser (headings, bold/italic, superscript/subscript, lists, tables)
  - `.md` / `.txt` / stdin / inline `--text` — ATX headings, lists, blockquotes, fenced code, inline styles, and GFM tables with automatic A4 pagination
  - `.doc` / `.odt` / `.rtf` — optional LibreOffice (`soffice`) bridge (fails gracefully with install hints if missing)
- **Realistic multi-font natural handwriting (`natural` preset, default):**
  - Bundled SIL OFL fonts: **Architects Daughter** (primary) + **Caveat** & **Patrick Hand** (optional prose accents)
  - Coordinated 3-level rotation (selective AR(1) character tilt, word tilt, gentle line inclination) with strict math/number protection
  - Bounded non-uniform character, word, and line spacing with drift compensation, descender safety floor, and Caveat→math gap protection
  - Raised superscript routing for Unicode `¹`, `²`, `³` (fixes Architects Daughter's baseline-aligned glyphs)
- **Hand-drawn diagrams & tables:**
  - Organic bowed lines, variable pen pressure, irregular dashed strokes, open-chevron arrowheads, and independently drawn concentric double rings
  - Borderless white knockout clipping around inline dashed-edge labels
  - Opt-in single-writer font locking for tables and multi-line `[1]`, `[2]` references
- **Configurable header/footer cleanup:**
  - Remove recurring decorative running headers, footers, and divider rules using pattern matching while preserving page numbers (`Page N of M`, `1 / 10`, etc.) and checking for content overlaps before erasing anything.
- **Built-in QA checks:**
  - Verifies extracted-token completeness, missing glyphs, overflow, bounding-box overlap, blank bands, borderless white-knockout clipping, orphan `[k]` citations/reference gaps, text-vs-diagram path node consistency, and ink/whitespace density anomalies on every page.
- **Opt-in rendering, vector export & batch features:**
  - **2x diagram supersampling (`--supersample 2 --soft-clamp`)** with `LANCZOS` downsampling and pure-PIL soft luminance clamping for smoother diagonal edges and concentric rings
  - **Physics-based & Stage-2 human-like realism (`--physics`, `--human-like`, `--margin-drift-mm`, `--lead-in-mm`)** with per-row baseline sag, bounded canonical cross-page fatigue (chunked `--resume` equivalent), per-block deterministic sub-seeds, organic margin drift & paragraph lead-in, punctuation/list-marker micro-variation (respecting `math_number_lock`), and directional pen-nib graph strokes synchronized across raster & SVG/PDF vector exports
  - **Standalone vector diagram export (`--export-diagrams-svg`, `--export-diagrams-pdf`, `--diagram-grid`, `--diagram-node-indices`)** aligned to exact A4 page coordinates
  - **Copy/tracing guide mode (`--ghost`, `--trace-opacity 0.45`)** for light blue-gray or translucent guides when manually tracing onto paper *(recommended print/copy range: `0.35–0.55`)*
  - **Batch & preview workflow (`--dry-run`, `--preview-dpi 150`, `--resume`, `--grayscale-pdf`)** with exact deterministic per-page SHA-256 equivalence across chunked `--pages` runs and compact `--json` manifests *(note: `--resume` reuses valid cached page PNGs without re-rendering them, while always rebuilding the combined PDF according to the active `--grayscale-pdf` flag)*

---

## Tech Stack

- **Language:** Python 3.11+
- **Core Runtime Dependencies:** PyMuPDF (`pymupdf`), Pillow, ReportLab, FontTools, PyYAML *(pure-Python stdlib `.docx` parser requires zero external Word libraries at runtime)*
- **Optional Dev / Example Dependencies (`pip install -e ".[dev]"`):** `pytest`, `numpy`, `python-docx` (for test fixtures and `examples/generate_samples.py`)
- **Optional System Tool:** LibreOffice (`soffice`) only for legacy `.doc`, `.odt`, and `.rtf` inputs
- **Bundled Fonts:** Architects Daughter, Caveat, Patrick Hand (SIL OFL 1.1)
- **Testing & CI:** `pytest`, GitHub Actions (Python 3.11 & 3.12)

---

## Prerequisites

- **Python 3.11+**
- **System math/Unicode fallback fonts** (recommended so Greek letters and math operators like `Θ`, `Ω`, `≤`, `≥`, `→`, `⌊`, `⌋`, `∞` render cleanly):
  - **Ubuntu / Debian:** `sudo apt install fonts-noto-core fonts-dejavu-core`
  - **macOS / Windows:** existing system math/Unicode fonts (`STIXTwoMath`, `Arial Unicode`, `Cambria`, `Segoe UI Symbol`) are auto-discovered automatically; custom paths can also be added under `font.fallback_fonts` in `config.yaml`.
- **Optional — LibreOffice** (only needed for legacy `.doc`, `.odt`, or `.rtf` files, or `--engine libreoffice`):
  - **Ubuntu / Debian:** `sudo apt install libreoffice`
  - **macOS:** `brew install --cask libreoffice`

---

## Getting Started

### 1. Clone and install

```bash
git clone https://github.com/hicesse/tulisin.git
cd tulisin

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

*(Or with `uv`: `uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -e ".[dev]"`.)*

### 2. Try the included synthetic examples

```bash
# PDF (strips sample running headers/footers, keeps page numbers)
tulisin examples/sample_report.pdf --remove-headers --remove-footers

# Word document (.docx)
tulisin examples/sample_document.docx

# Markdown notes (with math & table)
tulisin examples/sample_notes.md

# Inline text or stdin
tulisin --text "# Quick Note\n- Buy coffee\n- Review chapter 4" -o quick_note.pdf
echo "# Hello from stdin" | tulisin - -o stdin_note.pdf

# Opt-in 2x diagram supersampling + standalone SVG/PDF vector diagrams with coordinate grid
tulisin render examples/sample_report.pdf --supersample 2 --soft-clamp \
  --export-diagrams-svg --export-diagrams-pdf --diagram-grid --diagram-node-indices \
  -o out/report_enhanced.pdf

# Print/copy-friendly ghost tracing guide, physics realism & Stage-2 human-like mode
tulisin render examples/sample_report.pdf --physics --ghost --trace-opacity 0.50 -o out/trace_guide.pdf
tulisin render examples/sample_report.pdf --human-like --margin-drift-mm 1.2 --lead-in-mm 1.5 --supersample 2 --soft-clamp -o out/human_like.pdf

# Fast preview, dry-run, chunked resume & compact lossless 8-bit grayscale PDF
tulisin render examples/sample_report.pdf --dry-run --json
tulisin render examples/sample_report.pdf --preview-dpi 150 -o out/preview.pdf
tulisin render examples/sample_report.pdf --pages 1-2 --resume --grayscale-pdf -o out/compact.pdf

# Compare all presets, opt-in modes & generate a 100% crop visual contact sheet
python examples/compare_presets.py -o tulisin_output/preset_comparison
```

Outputs are written to `./tulisin_output/<stem>/` (both `images/page_XX.png` at 300 DPI and `<stem>_handwritten.pdf`) unless `-o` specifies a directory or `.pdf` file path.

---

## Usage for AI Agents & Automation

Pass `--json` to any subcommand for pure machine-readable JSON on stdout (no banners or progress noise):

```bash
tulisin render examples/sample_report.pdf \
  --preset natural \
  --remove-headers \
  --remove-footers \
  --header-pattern "Sample Template Header" \
  --footer-pattern "Draft — Internal Template" \
  -o out/report.pdf \
  --json
```

### Example JSON output

```json
{
  "status": "SUCCESS",
  "input_source": "/path/to/examples/sample_report.pdf",
  "input_format": "pdf",
  "preset": "natural",
  "page_count": 2,
  "image_paths": ["/path/to/out/.report_pages/page_01.png", "..."],
  "pdf_path": "/path/to/out/report.pdf",
  "sha256": { "/path/to/out/report.pdf": "..." },
  "pages": [
    {
      "page": 1,
      "status": "SUCCESS",
      "dimensions": [2480, 3508],
      "dpi": [300.0, 300.0],
      "tables": 1,
      "diagrams": 0,
      "missing_tokens": 0,
      "missing_glyphs": 0,
      "overflow_warnings": 0,
      "overlap_warnings": 0,
      "removed_header_footer": 2,
      "preserved_page_numbers": ["Page 1 of 2"]
    }
  ],
  "warnings": [],
  "errors": []
}
```

### Python API

```python
from tulisin import inspect_file, render_file, render_text

# Render a PDF, DOCX, Markdown, or text file
result = render_file(
    "examples/sample_report.pdf",
    output="out/report.pdf",
    preset="natural",
    remove_headers=True,
    remove_footers=True,
    header_patterns=["Sample Template Header"],
    footer_patterns=["Draft — Internal Template"],
)
print(result.status, result.pdf_path)

# Render inline Markdown directly
note = render_text("# Lecture Summary\n- Time complexity: **O(n log n)**", output="out/note.pdf")

# Inspect structure & glyph coverage without rendering
info = inspect_file("examples/sample_report.pdf")
```

### CLI Reference

| Command | Description |
| :--- | :--- |
| `tulisin <file>` | Shorthand for `tulisin render <file> --pdf` |
| `tulisin -` | Read Markdown/text from stdin and render PDF + PNGs |
| `tulisin --text "..."` | Render inline Markdown/text string |
| `tulisin render <file>` | Full options: `-o`, `--pages 1,3-5`, `--preset`, `--seed`, `--pdf/--no-pdf`, `--remove-headers`, `--remove-footers`, `--header-pattern`, `--footer-pattern`, `--no-page-numbers`, `--supersample 1\|2`, `--soft-clamp`, `--physics`, `--human-like`, `--margin-drift-mm`, `--lead-in-mm`, `--export-diagrams-svg`, `--export-diagrams-pdf`, `--diagram-grid`, `--diagram-node-indices`, `--ghost`, `--trace-opacity`, `--dry-run`, `--preview-dpi`, `--resume`, `--grayscale-pdf`, `--engine auto\|native\|libreoffice`, `--debug`, `--config`, `--json` |
| `tulisin text [TEXT\|-]` | Render Markdown or `--plain` text with optional `--title` |
| `tulisin inspect <file>` | Inspect blocks, tables, diagrams, headers/footers, and glyph coverage |
| `tulisin export <imgs...> -o out.pdf` | Combine ordered PNG images into an A4 portrait PDF |
| `tulisin specimen -o specimen.png` | Generate a font & math fallback specimen sheet |

Exit codes: `0` success/warning, `1` QA/render failure, `2` invalid arguments or missing optional dependency (e.g., LibreOffice for `.doc`).

---

## Presets & Configuration

Three built-in presets are available via `--preset` or `apply_preset(cfg, name)`:

- **`natural`** *(default)* — multi-font `Architects Daughter` (80%) + `Caveat` (12%) + `Patrick Hand` (8%), independent concentric double rings, inline dashed-edge knockouts, 3-level coordinated rotation, non-uniform spacing, and table/reference font locking.
- **`consistent`** — `Architects Daughter` only with gentle baseline/stroke jitter and inline knockouts.
- **`minimal`** — uniform `Architects Daughter` with minimal wobble and zero rotation.

Full defaults live in [`config.yaml`](config.yaml), including `font`, `secondary_fonts`, `rotation`, `page` (`2480×3508` @ `300 DPI`), `handwriting`, `rendering`, `natural_diagram_mode`, `natural_orientation`, `natural_spacing`, `natural_font_consistency`, and `header_footer_cleanup` (`header_patterns` / `footer_patterns`).

---

## Project Structure

```text
tulisin/
├── src/tulisin/
│   ├── __init__.py            # Public Python API exports
│   ├── api.py                 # High-level render_file, render_text, inspect_file, export_pdf
│   ├── cli.py                 # Human shorthand + --json agent CLI
│   ├── config.py              # Typed YAML config, presets & cross-platform font discovery
│   ├── font_manager.py        # FontTools cmap, bundled fonts, math fallbacks & raised ¹/²/³
│   ├── pdf_reader.py          # PyMuPDF page/table/drawing/image extraction
│   ├── text_extractor.py      # Structured block/line/span extraction
│   ├── layout_analyzer.py     # Tables (incl. closed-grid fallback), callouts, diagrams & hierarchy
│   ├── natural_diagram.py     # Organic strokes, independent concentric rings & dash knockouts
│   ├── natural_text.py        # 3-level orientation & non-uniform spacing planners
│   ├── text_renderer.py       # Baseline-aligned rendering + rotated glyph tiles
│   ├── table_renderer.py      # Hand-drawn tables + opt-in font locking
│   ├── diagram_renderer.py    # Hand-drawn vector diagrams + transparent fallback layer
│   ├── page_composer.py       # A4 composition + pattern-based header/footer cleanup
│   ├── pdf_exporter.py        # ReportLab A4 PDF export
│   ├── quality_checker.py     # Token, glyph, overflow, overlap & blank-band checks
│   ├── assets/fonts/          # Bundled SIL OFL 1.1 TTF fonts + OFL.txt
│   └── converters/            # Markdown/text, pure-Python DOCX, optional LibreOffice bridge
├── examples/                  # Synthetic sample_notes.md, sample_document.docx, sample_report.pdf
├── tests/                     # Self-contained pytest suite (no private files needed)
├── config.yaml
├── LICENSE                    # Apache License 2.0
└── NOTICE                     # Project + SIL OFL 1.1 font notices
```

---

## Running Tests

```bash
.venv/bin/pytest -v
```

All tests are self-contained and run on synthetic fixtures with zero external or private files required.

---

## License

- **Code:** Licensed under the [Apache License, Version 2.0](LICENSE).
- **Bundled Fonts:** `Architects Daughter`, `Caveat`, and `Patrick Hand` in `src/tulisin/assets/fonts/` are licensed under the **SIL Open Font License, Version 1.1** — see [`src/tulisin/assets/fonts/OFL.txt`](src/tulisin/assets/fonts/OFL.txt) and [`NOTICE`](NOTICE).
