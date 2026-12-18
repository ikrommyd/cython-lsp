import json
import os
import textwrap
from collections.abc import Iterable

import pytest

from cython_lsp.analysis import Analyzer, FileRef, ModuleRef, Target
from cython_lsp.model import ModuleIndex
from cython_lsp.project import Project
from cython_lsp.textutil import blank_code, chain_before

FILES = {
    "pkg/__init__.py": "",
    "pkg/shapes.pxd": """
        cdef struct Point:
            double x
            double y

        cdef class Shape:
            cdef readonly int sides
            cdef Point origin
            cpdef double area(self)
            cdef Shape scaled(self, double k)

        cdef Shape make_shape(int n)
    """,
    "pkg/shapes.pyx": '''
        include "helpers.pxi"

        cdef class Shape:
            """A polygon."""

            def __init__(self, int sides):
                self.sides = sides
                self.label = "shape"

            cpdef double area(self):
                return helper(self.sides)

            cdef Shape scaled(self, double k):
                return Shape(self.sides)

        cdef Shape make_shape(int n):
            cdef Shape s = Shape(n)
            s.scaled(2.0).area()
            total = s.origin.x
            return s
    ''',
    "pkg/helpers.pxi": """
        cdef double helper(int n):
            return n * make_shape(n).sides
    """,
    "pkg/user.pyx": """
        from .shapes cimport Shape, make_shape
        cimport pkg.shapes as sh
        from pkg import shapes
        from numlike cimport float64_t
        from otherpkg.core cimport other_fn

        def go(int n):
            cdef Shape s = make_shape(n)
            s.area()
            sh.make_shape(1).sides
            for i in range(n):
                print(i)
            broken = (
            return s
    """,
    "pkg/proto.pxd": """
        cdef extern from "lib.h":
            ctypedef struct Handle:
                int id
            int open_handle(Handle* handle, int flags)
            cdef cppclass Box[T]:
                T get()
            T first[T](T* items)

        cdef int helper(int count, double scale=*)
    """,
    "pkg/proto.pyx": """
        from cpython.mem cimport (
            PyMem_Malloc as malloc,
            PyMem_Free,
        )
        import missing_module_xyz
        from missing_module_xyz import thing
        DEF BUFFER_SIZE = 64

        cdef int helper(int count, double scale=1.0):
            values = [count * k for k in range(BUFFER_SIZE)]
            key = lambda item: item + count
            return open_handle(NULL, flags=count)

        def use():
            helper(count=1)
            missing_module_xyz.call()
            thing()
            return "-".join(["a"])

        cdef class Old:
            cdef int _size
            property size:
                def __get__(self):
                    return self._size
    """,
    "pkg/_bind.pxd": "cdef int bound(int x)\n",
    "pkg/_bind_linux.pyx": "cdef int bound(int x):\n    return x\n",
    "vendor/numlike/__init__.pxd": "# replaced by the versioned file\n",
    "vendor/numlike/__init__.cython-30.pxd": "ctypedef double float64_t\n",
    "libs/other/pyproject.toml": "",
    "libs/other/otherpkg/__init__.py": "",
    "libs/other/otherpkg/core.pxd": "cdef int other_fn()\n",
    "pkg/uses_generated.pyx": 'include "generated.pxi"\n\nx = generated_fn()\n',
    "pkg/templated.pxd": "cdef int from_template(int x)\n",
    "build/cp312/pkg/generated.pxi": "cdef int generated_fn():\n    return 1\n",
    "build/cp312/pkg/templated.pyx": "cdef int from_template(int x):\n    return x\n",
    "build/cp312/pkg/generated_user.pyx": (
        'include "extra.pxi"\ncdef int gen_helper():\n    pass\n'
    ),
    "pkg/extra.pxi": "y = gen_helper()\n",
    "pkg/misc.pyx": """
        class Config:
            limit: ClassVar[int]

            def get(self):
                return self.limit

        def check(children):
            from pkg.shapes import Shape as ShapeAlias
            ok = all(
                isinstance(child, ShapeAlias)
                for child in children
            )
            return lambda f: max(
                f, ok)

        class Base:
            def __init__(self, size=0):
                pass

        class Child(Base):
            def __new__(cls, value=None):
                pass

            def __init__(self, **kwargs):
                pass

        z = Child(value=1, size=2)
    """,
}


Env = tuple[Project, Analyzer, str]


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Env:
    root = tmp_path_factory.mktemp("ws")
    for rel, text in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip("\n"))
    info = {"directories": {"source": str(root), "build": str(root / "build/cp312")}}
    (root / "build/cp312/meson-info").mkdir()
    (root / "build/cp312/meson-info/meson-info.json").write_text(json.dumps(info))
    project = Project(str(root), extra_paths=[str(root / "vendor")])
    project.scan_workspace()
    return project, Analyzer(project), str(root)


def index(env: Env, rel: str) -> ModuleIndex:
    project, _, root = env
    idx = project.index(os.path.join(root, rel))
    assert idx is not None, rel
    return idx


def at(
    env: Env, rel: str, needle: str, nth: int = 0, offset: int = 0, mode: str = "impl"
) -> list[Target]:
    _, analyzer, _ = env
    idx = index(env, rel)
    for i, line in enumerate(idx.lines):
        col = line.find(needle)
        while col >= 0 and nth:
            col = line.find(needle, col + 1)
            nth -= 1
        if col >= 0:
            return analyzer.definition(idx, i, col + offset, mode)
    raise AssertionError(needle)


def where(targets: Iterable[Target], root: str) -> list[str]:
    out = []
    for t in targets:
        if isinstance(t, ModuleRef):
            out.append(f"module:{t.name}")
            continue
        path = os.path.relpath(t.path, root) if t.path.startswith(root) else t.path
        out.append(path if isinstance(t, FileRef) else f"{path}:{t.line + 1}")
    return out


def test_pxd_declaration_jumps_to_pyx(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/shapes.pxd", "area"), root) == ["pkg/shapes.pyx:10"]
    assert where(at(env, "pkg/shapes.pyx", "area"), root) == ["pkg/shapes.pxd:8"]


def test_cimported_function_prefers_implementation(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/user.pyx", "make_shape(n)"), root) == ["pkg/shapes.pyx:16"]
    decl = at(env, "pkg/user.pyx", "make_shape(n)", mode="decl")
    assert where(decl, root) == ["pkg/shapes.pxd:11"]


def test_typed_local_members(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/user.pyx", "s.area", offset=2), root) == ["pkg/shapes.pyx:10"]
    call = at(env, "pkg/shapes.pyx", "scaled(2.0).area", offset=12)
    assert where(call, root) == ["pkg/shapes.pyx:10"]
    member = at(env, "pkg/shapes.pyx", "origin.x", offset=7)
    assert where(member, root) == ["pkg/shapes.pxd:2"]


def test_module_alias_and_attribute_chain(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/user.pyx", "sh.make", offset=3), root) == ["pkg/shapes.pyx:16"]
    assert where(at(env, "pkg/user.pyx", ".sides", offset=1), root) == ["pkg/shapes.pxd:6"]
    assert where(at(env, "pkg/user.pyx", "shapes", nth=1), root) == ["module:pkg.shapes"]


def test_include_scope(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/helpers.pxi", "make_shape"), root) == ["pkg/shapes.pyx:16"]
    assert where(at(env, "pkg/shapes.pyx", "helper("), root) == ["pkg/helpers.pxi:1"]


def test_locals_and_self_attributes(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/user.pyx", "print(i)", offset=6), root) == ["pkg/user.pyx:11"]
    sides = at(env, "pkg/shapes.pyx", "self.sides)", offset=5)
    assert where(sides, root) == ["pkg/shapes.pxd:6"]


def test_syntax_error_recovery(env: Env) -> None:
    root = env[2]
    idx = env[0].index(os.path.join(root, "pkg/user.pyx"), fresh=True)
    assert idx is not None
    assert idx.ok
    assert idx.errors
    assert where(at(env, "pkg/user.pyx", "return s", offset=7), root) == ["pkg/user.pyx:8"]


def test_prototype_and_template_parameters(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/proto.pxd", "handle,"), root) == ["pkg/proto.pxd:4"]
    assert where(at(env, "pkg/proto.pxd", "T get"), root) == ["pkg/proto.pxd:5"]
    assert where(at(env, "pkg/proto.pxd", "T* items"), root) == ["pkg/proto.pxd:7"]


def test_keyword_arguments(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/proto.pyx", "flags="), root) == ["pkg/proto.pxd:4"]
    assert "pkg/proto.pyx:9" in where(at(env, "pkg/proto.pyx", "count=1"), root)


def test_comprehension_lambda_and_constants(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/proto.pyx", "k for"), root) == ["pkg/proto.pyx:10"]
    assert where(at(env, "pkg/proto.pyx", "item +"), root) == ["pkg/proto.pyx:11"]
    assert where(at(env, "pkg/proto.pyx", "item + count", offset=7), root) == ["pkg/proto.pyx:9"]
    assert where(at(env, "pkg/proto.pyx", "BUFFER_SIZE)"), root) == ["pkg/proto.pyx:7"]


def test_imports(env: Env) -> None:
    root = env[2]
    free = where(at(env, "pkg/proto.pyx", "PyMem_Free"), root)
    malloc = where(at(env, "pkg/proto.pyx", "PyMem_Malloc"), root)
    assert free[0].split(":")[0].endswith(os.path.join("cpython", "mem.pxd"))
    assert malloc[0].split(":")[0].endswith(os.path.join("cpython", "mem.pxd"))
    assert where(at(env, "pkg/proto.pyx", "missing_module_xyz.call"), root) == ["pkg/proto.pyx:5"]
    assert where(at(env, "pkg/proto.pyx", "thing()"), root) == ["pkg/proto.pyx:6"]


def test_project_layouts(env: Env) -> None:
    root = env[2]
    numlike = at(env, "pkg/user.pyx", "float64_t")
    assert where(numlike, root) == ["vendor/numlike/__init__.cython-30.pxd:1"]
    assert where(at(env, "pkg/user.pyx", "other_fn"), root) == ["libs/other/otherpkg/core.pxd:1"]
    assert where(at(env, "pkg/_bind.pxd", "bound"), root) == ["pkg/_bind_linux.pyx:1"]


def test_old_style_property(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/proto.pyx", "self._size", offset=5), root) == ["pkg/proto.pyx:21"]


def test_completion_and_hover(env: Env) -> None:
    _, analyzer, _ = env
    idx = index(env, "pkg/user.pyx")
    line = next(i for i, t in enumerate(idx.lines) if "s.area" in t)
    names = {n for n, _, _ in analyzer.completions(idx, line, idx.lines[line].index(".") + 1)}
    assert {"area", "scaled", "sides", "origin", "label"} <= names
    shapes = index(env, "pkg/shapes.pyx")
    cls_line = next(i for i, t in enumerate(shapes.lines) if t.startswith("cdef class"))
    text = analyzer.hover(shapes, cls_line, 11)
    assert text is not None
    assert "cdef class Shape" in text
    assert "A polygon." in text


def test_references(env: Env) -> None:
    _, analyzer, root = env
    idx = index(env, "pkg/shapes.pxd")
    line = next(i for i, t in enumerate(idx.lines) if "make_shape" in t)
    col = idx.lines[line].index("make_shape")
    refs = {
        (os.path.relpath(f, root), ln + 1) for f, ln, _, _ in analyzer.references(idx, line, col)
    }
    expected = {
        ("pkg/shapes.pxd", 11),
        ("pkg/shapes.pyx", 16),
        ("pkg/helpers.pxi", 2),
        ("pkg/user.pyx", 1),
        ("pkg/user.pyx", 8),
        ("pkg/user.pyx", 10),
    }
    assert expected <= refs


def test_strings_are_blanked() -> None:
    code = blank_code("x = '-'.join(y)  # note\ncdef int f \"c_name\"(int a)\n")
    assert "note" not in code
    assert "c_name" not in code
    assert chain_before(code.split("\n")[0], code.index("join")) is None


def test_meson_build_folder(env: Env) -> None:
    project, _, root = env
    generated = where(at(env, "pkg/uses_generated.pyx", "generated_fn"), root)
    assert generated == ["build/cp312/pkg/generated.pxi:1"]
    templated = where(at(env, "pkg/templated.pxd", "from_template"), root)
    assert templated == ["build/cp312/pkg/templated.pyx:1"]
    assert not any("cp312" in f for f in project.workspace_files)
    assert where(at(env, "pkg/extra.pxi", "gen_helper"), root) == [
        "build/cp312/pkg/generated_user.pyx:2"
    ]


def test_annotations_multiline_scopes_and_local_imports(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/misc.pyx", "self.limit", offset=5), root) == ["pkg/misc.pyx:2"]
    assert where(at(env, "pkg/misc.pyx", "child,"), root) == ["pkg/misc.pyx:11"]
    assert where(at(env, "pkg/misc.pyx", "f, ok"), root) == ["pkg/misc.pyx:13"]
    assert where(at(env, "pkg/misc.pyx", "ShapeAlias"), root) == ["pkg/shapes.pyx:3"]


def test_constructor_keyword_arguments(env: Env) -> None:
    root = env[2]
    assert where(at(env, "pkg/misc.pyx", "value=1"), root) == ["pkg/misc.pyx:21"]
    assert where(at(env, "pkg/misc.pyx", "size=2"), root) == ["pkg/misc.pyx:17"]
