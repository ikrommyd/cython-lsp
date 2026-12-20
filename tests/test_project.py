import os
import subprocess
import sys

import pytest

from cython_lsp import project as project_module
from cython_lsp.project import ModuleFiles, Project, _find_builds, _interpreter, _sys_path, norm


def write(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_workspace_files_from_git(tmp_path):
    write(
        tmp_path,
        {
            ".gitignore": "ignored/\n",
            "pkg/__init__.py": "",
            "pkg/a.pyx": "x = 1\n",
            "pkg/b.pxd": "cdef int b\n",
            "ignored/c.pyx": "y = 1\n",
            "src/lib/__init__.pxd": "",
            "pyproject.toml": "",
        },
    )
    git(tmp_path, "init", "-q")
    project = Project(str(tmp_path))
    project.scan_workspace()
    names = [os.path.relpath(f, tmp_path).replace(os.sep, "/") for f in project.workspace_files]
    assert names == ["pkg/b.pxd", "src/lib/__init__.pxd", "pkg/a.pyx"]  # .pxd files first
    assert str(tmp_path / "src") in project.search_paths


def test_workspace_files_without_git(tmp_path, monkeypatch):
    write(
        tmp_path, {f"m{i}.pyx": "" for i in range(5)} | {"build/x.pyx": "", "a.egg-info/y.pyx": ""}
    )
    assert len(Project(str(tmp_path)).list_workspace()) == 5
    monkeypatch.setattr(project_module, "MAX_FILES", 2)
    assert len(Project(str(tmp_path)).list_workspace()) == 2
    assert Project(None).list_workspace() == []


def test_build_folders(tmp_path, monkeypatch):
    cmake = tmp_path / "out"
    write(
        tmp_path,
        {
            "out/CMakeCache.txt": f"# cache\nCMAKE_HOME_DIRECTORY:INTERNAL={tmp_path}\n",
            "broken/meson-info/meson-info.json": "{",
            "other/CMakeCache.txt": "# no source folder\n",
            "a/b/c/d/e/meson-info/meson-info.json": "{}",
        },
    )
    assert _find_builds(str(tmp_path)) == [(str(tmp_path), str(cmake))]
    monkeypatch.setattr(project_module, "BUILD_SEARCH_FOLDERS", 1)
    assert _find_builds(str(tmp_path)) == []


def test_module_names_and_lookup(tmp_path, monkeypatch):
    write(
        tmp_path,
        {
            "pkg/__init__.pxd": "",
            "pkg/sub/__init__.py": "",
            "pkg/sub/mod.pyx": "",
            "pkg/sub/_impl.pxd": "",
            "pkg/sub/_impl_windows.pyx": "",
            "first/ns/placeholder.txt": "",
            "second/ns/real.pxd": "",
            "dir.pyx/keep": "",
        },
    )
    project = Project(
        str(tmp_path), extra_paths=[str(tmp_path / "first"), str(tmp_path / "second")]
    )
    mod = str(tmp_path / "pkg/sub/mod.pyx")
    assert project.module_name(mod) == ("pkg.sub.mod", str(tmp_path))
    assert project.module_name(str(tmp_path / "pkg/sub/__init__.py"))[0] == "pkg.sub"
    assert project.absolute("x", 1, mod) == "pkg.sub.x"
    assert project.absolute("x", 2, mod) == "pkg.x"
    assert project.absolute("", 1, str(tmp_path / "pkg/__init__.pxd")) == "pkg"
    assert project.absolute("x", 9, mod) == "x"
    assert project.absolute("x", 0, mod) == "x"
    assert project.find_module("") is None
    assert project.find_module("pkg.sub.missing") is None
    assert project.find_module("pkg.sub.missing") is None  # from the cache
    impl = project.find_module("pkg.sub._impl")
    assert impl.pyx == str(tmp_path / "pkg/sub/_impl_windows.pyx")
    assert project.module_files(impl.pyx) == [impl.pxd, impl.pyx]
    ns = project.find_module("ns")
    assert ns.package == str(tmp_path / "first/ns") and ns.sources == []
    assert project.find_module("ns.real").pxd == str(tmp_path / "second/ns/real.pxd")
    assert project.find_module("cython.cimports.libc.math").pxd.endswith("math.pxd")
    assert project.submodules(project.find_module("pkg")) == ["sub"]
    assert project.submodules(ModuleFiles("x")) == []
    assert project.submodules(ModuleFiles("x", package=str(tmp_path / "gone"))) == []
    assert "pkg" in project.top_level_modules()
    assert project.index(str(tmp_path / "dir.pyx")) is None  # a folder

    # Every folder up to the root a package: stops at the root.
    monkeypatch.setattr(Project, "_is_package", lambda self, d: True)
    assert project.module_name(mod)[1] == os.path.splitdrive(mod)[0] + os.sep


def test_module_files_preferred():
    files = ModuleFiles("m", pxd="m.pxd", pyx="m.pyx")
    assert files.preferred() == "m.pyx"
    assert files.preferred(declaration=True) == "m.pxd"
    assert ModuleFiles("m").preferred() is None


def test_index_cache_and_open_buffers(tmp_path, monkeypatch):
    path = tmp_path / "m.pyx"
    path.write_text("cdef int good():\n    pass\n", encoding="utf-8")
    project = Project(str(tmp_path))
    good = project.index(str(path))
    assert project.index(str(path)) is good  # unchanged
    path.write_text("\tx = 1\n  y = 2\n", encoding="utf-8")  # does not parse
    os.utime(path, ns=(0, 0))
    assert project.index(str(path)) is good
    assert not project.index(str(path), fresh=True).ok
    project.set_open(str(path), 1, "cdef int typed():\n    pass\n")
    typed = project.index(str(path))
    assert "typed" in typed.symbols
    project.set_closed(str(path))
    project.set_open(str(path), 1, "cdef int other():\n    pass\n")  # reopened, as long
    other = project.index(str(path))
    assert "other" in other.symbols
    project.set_closed(str(path))
    assert project.index(str(path)) is other  # the file on disk still does not parse
    assert not project.index(str(path), fresh=True).ok
    assert project.index(str(tmp_path / "missing.pyx")) is None
    assert project.index(str(tmp_path / "notes.txt")) is None
    assert project.index(None) is None
    (tmp_path / "notes.txt").write_text("", encoding="utf-8")
    assert project.index(str(tmp_path / "notes.txt")) is None

    def crash(*args):
        raise RuntimeError("indexer bug")

    monkeypatch.setattr(project.indexer, "index", crash)
    project.set_open(str(path), 2, "x = 1\n")
    assert project.index(str(path), fresh=True) is None


def test_names(tmp_path):
    write(tmp_path, {"a.pyx": "cdef int fa():\n    pass\n", "b.py": "def fb():\n    pass\n"})
    project = Project(str(tmp_path))
    project.scan_workspace()
    project.index(str(tmp_path / "b.py"))
    outside = Project(str(tmp_path / "a.pyx"))  # a root that holds no files
    outside.index(str(tmp_path / "a.pyx"))
    assert "fa" in project.names()
    assert "fb" not in project.names()  # Python files are left to Python servers
    assert project.names() is project.names()
    assert outside.names() == {}


def test_includes_and_headers(tmp_path):
    write(
        tmp_path,
        {
            "pkg/a.pyx": 'include "inc.pxi"\ninclude "inc.pxi"\ninclude "missing.pxi"\n',
            "pkg/inc.pxi": "x = 1\n",
            "pkg/other.pyx": "inc.pxi is mentioned, not included\n",
            "pkg/unreadable.pyx": "",
            "pkg/local.h": "",
            "include/deep/api.h": "",
            "vendor/deep/api.h": "",
            "only/here.h": "",
        },
    )
    (tmp_path / "pkg/unreadable.pyx").chmod(0)
    git(tmp_path, "init", "-q")
    project = Project(str(tmp_path))
    a, inc = str(tmp_path / "pkg/a.pyx"), str(tmp_path / "pkg/inc.pxi")
    assert project.find_include(a, "missing.pxi") is None
    assert project.includers_of(inc) == [a]
    assert project.includers_of(inc) == [a]  # known now
    assert project.find_header(a, "local.h") == str(tmp_path / "pkg/local.h")
    assert project.find_header(a, "include/deep/api.h") == str(tmp_path / "include/deep/api.h")
    assert project.find_header(a, "deep/api.h") in {
        str(tmp_path / "include/deep/api.h"),
        str(tmp_path / "vendor/deep/api.h"),
    }
    assert project.find_header(a, "sub/here.h") == str(tmp_path / "only/here.h")
    assert project.find_header(a, "nowhere.h") is None
    (tmp_path / "pkg/unreadable.pyx").chmod(0o644)


def test_interpreter(tmp_path):
    assert _interpreter(None, "/custom/python") == "/custom/python"
    venv = tmp_path / ".venv" / ("Scripts" if sys.platform == "win32" else "bin")
    venv.mkdir(parents=True)
    exe = venv / ("python.exe" if sys.platform == "win32" else "python")
    exe.write_text("", encoding="utf-8")
    assert _interpreter(str(tmp_path), None) == str(exe)
    assert _interpreter(None, None)
    assert _sys_path(str(tmp_path / "no-python")) == _sys_path(None)


def test_interpreter_on_path(monkeypatch):
    monkeypatch.setattr(project_module.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(project_module.sys, "platform", "linux")
    assert _interpreter(None, None) == "/bin/python3"
    monkeypatch.setattr(project_module.sys, "platform", "win32")
    assert _interpreter(None, None) == "/bin/python"  # Windows environments have no python3


@pytest.mark.skipif(sys.platform != "win32", reason="Windows drive letters")
def test_drive_letters():
    assert norm("c:\\x\\y.pyx") == norm("C:/x/y.pyx") == "C:\\x\\y.pyx"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_mirrors(tmp_path):
    info = '{"directories": {"source": "%s", "build": "%s"}}'
    build = tmp_path / "build" / "cp312"
    write(
        tmp_path,
        {
            "build/cp312/meson-info/meson-info.json": info % (tmp_path, build),
            "pkg/__init__.py": "",
            "pkg/t.pxi.in": "",
            "build/cp312/pkg/t.pxi": "x = 1\n",
            "build/cp312/pkg/gen.pyx": 'include "t.pxi"\n',
            "lonely/x.pxi": "",
        },
    )
    project = Project(str(tmp_path))
    generated = str(build / "pkg/gen.pyx")
    assert project.module_name(generated) == ("pkg.gen", str(tmp_path))
    assert project.mirrors(str(tmp_path / "pkg")) == [str(build / "pkg")]
    assert project.mirrors(str(build / "pkg")) == [str(tmp_path / "pkg")]
    assert project.includers_of(str(build / "pkg/t.pxi")) == [generated]
    assert project.includers_of(str(tmp_path / "lonely/x.pxi")) == []  # no build mirror
