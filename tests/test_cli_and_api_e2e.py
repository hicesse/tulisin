"""End-to-end tests for tulisin CLI (shorthand + --json) and Python API across all formats."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from tulisin.api import render_file, render_text
from tulisin.cli import main as cli_main

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = PROJECT_ROOT / "examples"


def test_cli_shorthand_markdown_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_pdf = tmp_path / "notes.pdf"
    rc = cli_main([str(EXAMPLES / "sample_notes.md"), "-o", str(out_pdf), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "SUCCESS"
    assert payload["input_format"] == "markdown"
    assert Path(payload["pdf_path"]).exists()
    assert payload["page_count"] >= 1


def test_cli_render_docx_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "docx_out"
    rc = cli_main(["render", str(EXAMPLES / "sample_document.docx"), "-o", str(out_dir), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "SUCCESS"
    assert payload["input_format"] == "docx"
    assert Path(payload["pdf_path"]).exists()


def test_cli_stdin_and_inline_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("# Stdin Note\n- Item A\n- Item B\n"))
    out_stdin = tmp_path / "stdin.pdf"
    rc = cli_main(["-", "-o", str(out_stdin), "--json"])
    assert rc == 0
    p1 = json.loads(capsys.readouterr().out)
    assert p1["status"] == "SUCCESS"
    assert out_stdin.exists()

    out_inline = tmp_path / "inline.pdf"
    rc2 = cli_main(["--text", "Hello world from tulisin", "-o", str(out_inline), "--json"])
    assert rc2 == 0
    p2 = json.loads(capsys.readouterr().out)
    assert p2["status"] == "SUCCESS"
    assert out_inline.exists()


def test_cli_inspect_and_api_determinism(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["inspect", str(EXAMPLES / "sample_report.pdf"), "--json"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["page_count"] == 2
    assert info["inspected_pages"][0]["tables"] == 1
    assert info["inspected_pages"][1]["diagrams"] == 1

    r1 = render_file(EXAMPLES / "sample_report.pdf", output=tmp_path / "r1.pdf", seed=99)
    r2 = render_file(EXAMPLES / "sample_report.pdf", output=tmp_path / "r2.pdf", seed=99)
    assert r1.sha256[r1.image_paths[0]] == r2.sha256[r2.image_paths[0]]

    t = render_text("# API Test\nSimple paragraph.", output=tmp_path / "api.pdf", preset="minimal")
    assert t.status == "SUCCESS"
    assert Path(t.pdf_path).exists()
