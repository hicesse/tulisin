"""Generate side-by-side preset & opt-in feature comparisons on examples/sample_report.pdf.

Usage:
    python examples/compare_presets.py -o tulisin_output/preset_comparison
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from tulisin.api import render_file

EXAMPLES_DIR = Path(__file__).resolve().parent


def build_contact_sheet(
    variant_images: list[tuple[str, Path, Path]],
    output_path: Path,
    *,
    prose_crop: tuple[int, int, int, int] = (140, 260, 860, 620),
    table_crop: tuple[int, int, int, int] = (140, 960, 860, 1320),
    graph_crop: tuple[int, int, int, int] = (520, 620, 1240, 980),
) -> Path:
    """Assemble a 100% (1:1 pixel) side-by-side contact sheet for visual blind-spot auditing.

    Each entry in ``variant_images`` is ``(label, page1_png, page2_png)``.
    Rows cover: (1) prose spacing/margin/lead-in, (2) table & numeric lock, (3) graph strokes & knockout.
    """
    if not variant_images:
        raise ValueError("variant_images must not be empty")

    cw = prose_crop[2] - prose_crop[0]
    ch = prose_crop[3] - prose_crop[1]
    pad = 24
    row_lbl_h = 30
    hdr_h = 46
    ncols = len(variant_images)
    total_w = pad + ncols * (cw + pad)
    total_h = hdr_h + 3 * (row_lbl_h + ch + pad) + pad

    sheet = Image.new("RGB", (total_w, total_h), "#F3F4F6")
    draw = ImageDraw.Draw(sheet)

    row_specs = [
        ("Row 1 (100% crop): Prose Word Spacing, Margin Drift & Paragraph Lead-In", 0, prose_crop),
        ("Row 2 (100% crop): Table Numeric Lock & Punctuation Stability", 0, table_crop),
        ("Row 3 (100% crop): Graph Directional Strokes, Knockout & Ghost/Trace Guide", 1, graph_crop),
    ]

    for col_idx, (label, _, _) in enumerate(variant_images):
        x0 = pad + col_idx * (cw + pad)
        draw.text((x0 + 4, 14), label, fill="#111827")

    for r_idx, (row_title, page_slot, box) in enumerate(row_specs):
        ry_lbl = hdr_h + r_idx * (row_lbl_h + ch + pad)
        ry_img = ry_lbl + row_lbl_h
        draw.text((pad, ry_lbl + 6), row_title, fill="#374151")
        for col_idx, (_, p1_path, p2_path) in enumerate(variant_images):
            src_path = p1_path if page_slot == 0 else p2_path
            with Image.open(src_path) as im:
                rgb = im.convert("RGB")
                bx0 = max(0, min(rgb.width - 10, box[0]))
                by0 = max(0, min(rgb.height - 10, box[1]))
                bx1 = max(bx0 + 10, min(rgb.width, box[2]))
                by1 = max(by0 + 10, min(rgb.height, box[3]))
                crop = rgb.crop((bx0, by0, bx1, by1))
            x0 = pad + col_idx * (cw + pad)
            sheet.paste(crop, (x0, ry_img))
            draw.rectangle([x0 - 1, ry_img - 1, x0 + crop.width, ry_img + crop.height], outline="#CBD5E1", width=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, "PNG", dpi=(300, 300))
    return output_path


def run_comparison(
    output_dir: Path,
    seed: int = 42,
    *,
    make_contact_sheet: bool = True,
) -> dict[str, dict[str, object]]:
    sample_pdf = EXAMPLES_DIR / "sample_report.pdf"
    variants: list[tuple[str, dict[str, object]]] = [
        ("natural_default", {"preset": "natural"}),
        ("consistent", {"preset": "consistent"}),
        ("minimal", {"preset": "minimal"}),
        ("natural_ss2_soft", {"preset": "natural", "supersample": 2, "soft_clamp": True}),
        ("natural_physics", {"preset": "natural", "physics": True}),
        ("natural_human_like", {"preset": "natural", "human_like": True, "supersample": 2, "soft_clamp": True}),
        ("natural_ghost_trace", {"preset": "natural", "ghost": True, "trace_opacity": 0.55}),
    ]

    summary: dict[str, dict[str, object]] = {}
    sheet_inputs: list[tuple[str, Path, Path]] = []
    sheet_labels = {"natural_default", "natural_physics", "natural_human_like", "natural_ghost_trace"}

    for label, opts in variants:
        res = render_file(
            sample_pdf,
            output=output_dir / label,
            seed=seed,
            pdf=True,
            remove_headers=True,
            remove_footers=True,
            header_patterns=["Sample Template Header", "Demo Document"],
            footer_patterns=["Draft — Internal Template"],
            export_diagrams_svg=(label in ("natural_ss2_soft", "natural_human_like")),
            diagram_grid=(label in ("natural_ss2_soft", "natural_human_like")),
            diagram_node_indices=(label == "natural_human_like"),
            **opts,
        )
        summary[label] = {
            "status": res.status,
            "page_count": res.page_count,
            "pdf_path": res.pdf_path,
            "render_time_s": res.manifest.get("render_time_s"),
            "exported_diagrams": len(res.manifest.get("exported_diagrams", [])),
            "page_sha256": {Path(p).name: res.sha256[p] for p in res.image_paths},
        }
        if label in sheet_labels and len(res.image_paths) >= 2:
            sheet_inputs.append((label, Path(res.image_paths[0]), Path(res.image_paths[1])))

    if make_contact_sheet and sheet_inputs:
        cs_path = build_contact_sheet(sheet_inputs, output_dir / "contact_sheet_100pct.png")
        summary["_contact_sheet"] = {"path": str(cs_path)}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare tulisin presets and opt-in rendering modes.")
    parser.add_argument("-o", "--output", default="tulisin_output/preset_comparison", help="Output directory.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--no-contact-sheet", action="store_true", help="Skip generating 100% crop contact sheet.")
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary = run_comparison(out, seed=args.seed, make_contact_sheet=not args.no_contact_sheet)
    manifest_path = out / "comparison_summary.json"
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
