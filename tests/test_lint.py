from pathlib import Path

from cython_lsp.lint import lint


def test_lint_reports_issues_with_project_settings(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[tool.cython-lint]\nmax-line-length = 30\n")
    path = tmp_path / "mod.pyx"
    path.write_text(
        "import os\n\ncdef int long_function_name(int argument):\n    return argument\n"
    )
    issues = {(i.line, i.col, i.code): i for i in lint(str(path))}
    assert issues[(0, 7, None)].message == "'os' imported but unused"
    assert issues[(0, 7, None)].unused
    assert (2, 30, "E501") in issues


def test_lint_of_missing_file_is_empty(tmp_path: Path) -> None:
    assert lint(str(tmp_path / "missing.pyx")) == []
