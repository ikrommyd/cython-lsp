import shutil
from pathlib import Path

import pytest

from cython_lsp.tags import main


@pytest.mark.skipif(shutil.which("ctags") is None, reason="needs Universal Ctags")
def test_tags_prefer_implementation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "mod.pxd").write_text("cdef int f(int x)\n\ncdef class A:\n    cdef int y\n")
    (tmp_path / "mod.pyx").write_text(
        "IF UNAME_SYSNAME == 'Linux':\n"
        "    cdef int f(int x):\n"
        "        return x\n\n"
        "cdef class A:\n"
        "    def get(self):\n"
        "        return self.y\n"
    )
    (tmp_path / "helper.c").write_text("int helper(void) { return 0; }\n")
    monkeypatch.chdir(tmp_path)
    main(["-o", str(tmp_path / "tags")])
    tags = {tuple(line.split("\t")[:2]) for line in (tmp_path / "tags").read_text().splitlines()}
    assert {("f", "mod.pyx"), ("A", "mod.pyx"), ("get", "mod.pyx"), ("helper", "helper.c")} <= tags
    assert ("f", "mod.pxd") not in tags
    assert ("y", "mod.pxd") in tags
