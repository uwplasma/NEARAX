"""Execute README Python and CLI snippets and compare printed output verbatim."""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from pathlib import Path

from nearax import cli

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"


def _fenced_blocks(text: str, lang: str) -> list[str]:
    pattern = re.compile(rf"```{re.escape(lang)}\n(.*?)```", re.DOTALL)
    return [m.group(1) for m in pattern.finditer(text)]


def test_readme_python_and_cli_snippets_match_quoted_outputs(tmp_path: Path, monkeypatch) -> None:
    text = README.read_text(encoding="utf-8")
    py_blocks = _fenced_blocks(text, "python")
    text_blocks = _fenced_blocks(text, "text")
    toml_blocks = _fenced_blocks(text, "toml")

    assert len(py_blocks) >= 3
    assert len(text_blocks) >= 1
    assert len(toml_blocks) >= 1

    namespace: dict[str, object] = {}

    # 1. Quickstart block vs quoted ```text output
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(py_blocks[0], "README.md#quickstart", "exec"), namespace)
    assert buf.getvalue().strip() == text_blocks[0].strip()

    # 2. optimize_B2c block vs inline `# ...` expected line
    expected_opt = [
        line[2:].strip() for line in py_blocks[1].splitlines() if line.strip().startswith("# ")
    ]
    assert expected_opt
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(py_blocks[1], "README.md#optimize_B2c", "exec"), namespace)
    assert buf.getvalue().strip().splitlines() == expected_opt

    # 3. QI blocks (Fourier, then splines) vs inline `# ...` expected lines
    for block in py_blocks[2:4]:
        expected_qi = [line[2:].strip() for line in block.splitlines() if line.startswith("# ")]
        assert expected_qi
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(block, "README.md#qi", "exec"), namespace)
        assert buf.getvalue().strip().splitlines() == expected_qi

    # 4. VMEC export block (run inside tmp_path without touching repo root or requiring vmex)
    export_lines = [
        line.replace('"input.qa"', repr(str(tmp_path / "input.qa")))
        for line in py_blocks[4].splitlines()
        if "to_vmex_problem(" not in line
    ]
    assert any("to_vmec(" in line for line in export_lines)
    exec(compile("\n".join(export_lines), "README.md#to_vmec", "exec"), namespace)
    vmec_file = tmp_path / "input.qa"
    assert vmec_file.is_file()
    assert "order = r3" in vmec_file.read_text(encoding="utf-8")

    # 5. CLI case.toml block
    case_path = tmp_path / "case.toml"
    case_path.write_text(toml_blocks[0], encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nearax", str(case_path)])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli.run()
    summary = json.loads(buf.getvalue())
    assert abs(summary["iota"] - (-0.4204733518)) < 1e-6
