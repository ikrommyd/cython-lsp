import subprocess
from types import SimpleNamespace

from cython_lsp.lint import lint


def test_lint_reports_issues_with_project_settings(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        "[tool.cython-lint]\nmax-line-length = 30\n", encoding="utf-8"
    )
    path = tmp_path / "mod.pyx"
    path.write_text(
        "import os\n\ncdef int long_function_name(int argument):\n    return argument\n",
        encoding="utf-8",
    )
    issues = {(i.line, i.col, i.code): i for i in lint(str(path))}
    assert issues[(0, 7, None)].message == "'os' imported but unused"
    assert issues[(0, 7, None)].unused
    assert (2, 30, "E501") in issues


def test_lint_of_missing_file_is_empty(tmp_path):
    assert lint(str(tmp_path / "missing.pyx")) == []


def test_lint_failures(tmp_path, monkeypatch):
    path = str(tmp_path / "mod.pyx")

    def run_with(result):
        def run(*args, **kwargs):
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(subprocess, "run", run)
        return lint(path)

    assert run_with(subprocess.TimeoutExpired("cython-lint", 30)) == []
    assert run_with(OSError("no python")) == []
    crashed = SimpleNamespace(returncode=2, stdout="", stderr="Traceback ...")
    assert run_with(crashed) == []
    output = f"Skipping file {path}\n{path}:3:1: E302 expected 2 blank lines\n"
    found = run_with(SimpleNamespace(returncode=1, stdout=output, stderr=""))
    assert [(i.line, i.col, i.code, i.unused) for i in found] == [(2, 0, "E302", False)]
