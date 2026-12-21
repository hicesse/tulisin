"""Generate clean, non-private synthetic demo documents in examples/."""

from __future__ import annotations

from pathlib import Path

import docx
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

EXAMPLES_DIR = Path(__file__).resolve().parent


def generate_markdown() -> Path:
    out = EXAMPLES_DIR / "sample_notes.md"
    out.write_text(
        """# Study Notes: Search & Sorting

A quick handwritten reference sheet covering **binary search**, **merge sort**, and basic asymptotic growth.

## 1. Binary Search

Binary search divides a sorted array in half at every step:

- Requires the input array to be sorted in ascending order.
- Time complexity: **O(log n)** worst case, *O(1)* best case.
- Space complexity: `O(1)` iterative, `O(log n)` recursive.

> Key insight: each comparison removes half of the remaining search interval, giving h = ⌊log₂ n⌋ steps.

## 2. Complexity Summary

| Algorithm | Best | Average | Worst | Extra Space |
| --- | --- | --- | --- | --- |
| Binary Search | O(1) | O(log n) | O(log n) | O(1) |
| Insertion Sort | O(n) | O(n²) | O(n²) | O(1) |
| Merge Sort | O(n log n) | O(n log n) | O(n log n) | O(n) |

---

### Recurrence Note

Merge sort obeys T(n) = 2T(n/2) + n, while simple nested loops yield T(n) = n² and T(n) = n³.
""",
        encoding="utf-8",
    )
    return out


def generate_docx() -> Path:
    out = EXAMPLES_DIR / "sample_document.docx"
    doc = docx.Document()
    doc.add_heading("Project Planning Summary", level=0)
    doc.add_paragraph(
        "This synthetic Word document demonstrates native pure-Python DOCX parsing in tulisin, "
        "including headings, bold and italic runs, bullet lists, and structured tables."
    )

    doc.add_heading("Key Objectives", level=1)
    p = doc.add_paragraph()
    p.add_run("Build a ").bold = False
    p.add_run("100% local, deterministic").bold = True
    p.add_run(" renderer that works without cloud APIs or GPUs.")

    for item in [
        "Support PDF, DOCX, Markdown, and plain text inputs.",
        "Preserve exact numbers, formulas (e.g. x² + y² = r²), and tables.",
        "Expose ergonomic CLI shorthand plus JSON output for automation.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("Milestone Schedule", level=2)
    table = doc.add_table(rows=4, cols=3)
    table.style = "Table Grid"
    headers = ["Phase", "Deliverable", "Status"]
    for i, h in enumerate(headers):
        table.cell(0, i).text = h
    rows = [
        ("1", "Core handwriting renderer", "Complete"),
        ("2", "Natural diagram & spacing layers", "Complete"),
        ("3", "Multi-format converters & CLI", "Complete"),
    ]
    for r_idx, row_vals in enumerate(rows, start=1):
        for c_idx, val in enumerate(row_vals):
            table.cell(r_idx, c_idx).text = val

    doc.save(str(out))
    return out


def generate_pdf() -> Path:
    out = EXAMPLES_DIR / "sample_report.pdf"
    w, h = A4  # 595.28 x 841.89 pt
    c = canvas.Canvas(str(out), pagesize=A4)

    def draw_running_chrome(page_num: int, total_pages: int) -> None:
        c.setFont("Helvetica", 8.5)
        c.setFillColor(colors.grey)
        c.drawString(42, h - 24, "Sample Template Header")
        c.drawRightString(w - 42, h - 24, "Demo Document")
        c.setStrokeColor(colors.lightgrey)
        c.setLineWidth(0.6)
        c.line(42, h - 30, w - 42, h - 30)

        c.line(42, 34, w - 42, 34)
        c.drawString(42, 20, "Draft — Internal Template")
        c.drawRightString(w - 42, 20, f"Page {page_num} of {total_pages}")
        c.setFillColor(colors.black)
        c.setStrokeColor(colors.black)

    # Page 1: Title, prose, math, bordered table
    draw_running_chrome(1, 2)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(42, h - 72, "Sample Technical Report")
    c.setFont("Helvetica", 10.5)
    c.drawString(42, h - 98, "A synthetic two-page PDF for testing tulisin end to end.")
    c.drawString(42, h - 116, "Includes headings, formulas, a bordered table, and a simple vector graph.")

    c.setFont("Helvetica-Bold", 13)
    c.drawString(42, h - 156, "1. Runtime Formulas")
    c.setFont("Helvetica", 10)
    c.drawString(42, h - 178, "Quadratic growth: T(n) = n^2 + 3n + 1, yielding O(n^2) worst-case time.")
    c.drawString(42, h - 196, "Divide and conquer: T(n) = 2T(n/2) + n = Theta(n log n).")

    # Simple 3-column x 4-row table
    c.setFont("Helvetica-Bold", 13)
    c.drawString(42, h - 236, "2. Benchmark Summary")
    tx0, ty_top = 42, h - 256
    col_ws = [150, 140, 221]
    row_h = 26
    data = [
        ["Input Size", "Comparisons", "Observation"],
        ["n = 16", "49", "Fast linear-logarithmic curve"],
        ["n = 64", "321", "Matches expected scaling"],
        ["n = 256", "1793", "Consistent across runs"],
    ]
    for r_i, row in enumerate(data):
        ry = ty_top - (r_i + 1) * row_h
        x = tx0
        for c_i, val in enumerate(row):
            cw = col_ws[c_i]
            if r_i == 0:
                c.setFillColor(colors.HexColor("#1E3A5F"))
                c.rect(x, ry, cw, row_h, fill=1, stroke=1)
                c.setFillColor(colors.white)
                c.setFont("Helvetica-Bold", 9.5)
            else:
                c.setFillColor(colors.white)
                c.rect(x, ry, cw, row_h, fill=1, stroke=1)
                c.setFillColor(colors.black)
                c.setFont("Helvetica", 9.5)
            c.drawString(x + 8, ry + 9, val)
            x += cw
    c.setFillColor(colors.black)

    # Note callout
    c.setStrokeColor(colors.black)
    c.setLineWidth(1.0)
    c.rect(42, h - 432, 511, 44, fill=0, stroke=1)
    c.setFont("Helvetica", 9.5)
    c.drawString(54, h - 406, "Note: All numbers above are synthetic examples generated by examples/generate_samples.py.")
    c.drawString(54, h - 421, "Try passing --remove-headers --remove-footers to strip the running template chrome.")
    c.showPage()

    # Page 2: Simple vector graph card
    draw_running_chrome(2, 2)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(42, h - 72, "3. Sample Graph Diagram")
    c.setFont("Helvetica", 10)
    c.drawString(42, h - 94, "A minimal three-node directed graph reconstructed with hand-drawn strokes.")

    card_x0, card_y0, card_w, card_h = 42, h - 340, 511, 220
    c.setLineWidth(0.9)
    c.rect(card_x0, card_y0, card_w, card_h, fill=0, stroke=1)
    c.setFont("Helvetica-Bold", 9.5)
    c.drawCentredString(card_x0 + card_w / 2, card_y0 + card_h - 18, "Figure 1: Three-Node Directed Flow")

    nodes = {"A": (150, h - 220), "B": (298, h - 165), "C": (445, h - 220)}
    c.setLineWidth(1.2)
    c.line(nodes["A"][0] + 20, nodes["A"][1] + 7, nodes["B"][0] - 20, nodes["B"][1] - 7)
    c.line(nodes["B"][0] + 20, nodes["B"][1] - 7, nodes["C"][0] - 20, nodes["C"][1] + 7)
    c.setDash(6, 4)
    c.line(nodes["A"][0] + 21, nodes["A"][1], nodes["C"][0] - 21, nodes["C"][1])
    c.setDash()

    for label, (nx, ny) in nodes.items():
        c.setFillColor(colors.white)
        c.circle(nx, ny, 20, fill=1, stroke=1)
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 11)
        c.drawCentredString(nx, ny - 4, label)

    c.setFont("Helvetica", 8.5)
    c.drawCentredString(card_x0 + card_w / 2, card_y0 + 14, "Figure 1: Dashed edge shows optional shortcut path A to C.")
    c.save()
    return out


def main() -> None:
    print("Generated:", generate_markdown())
    print("Generated:", generate_docx())
    print("Generated:", generate_pdf())


if __name__ == "__main__":
    main()
