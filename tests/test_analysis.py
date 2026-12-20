import json
import os
import textwrap

import pytest

from cython_lsp.analysis import Analyzer, ModuleRef
from cython_lsp.project import Project
from cython_lsp.textutil import Seg, blank_code, chain_before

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
    "pkg/regress.pyx": """
        from pkg.shapes cimport Shape, make_shape, Point


        async def walk(items):
            async for item in items:
                print(item)


        def cast(obj):
            name = make_shape.__name__
            return (<Shape>obj).sides


        def build():
            cdef Point p = Point(x=1, y=2)
            return p
    """,
    "pkg/pyside.py": """
        import os

        os.environ["X"] = "1"
        table = {}
        table[os.sep] = 1
    """,
    "pkg/bom.pyx": "\ufeffcdef int with_bom():\n    return 1\n",
}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("ws")
    for rel, text in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    info = {"directories": {"source": str(root), "build": str(root / "build/cp312")}}
    (root / "build/cp312/meson-info").mkdir()
    (root / "build/cp312/meson-info/meson-info.json").write_text(json.dumps(info), encoding="utf-8")
    project = Project(str(root), extra_paths=[str(root / "vendor")])
    project.scan_workspace()
    return project, Analyzer(project), str(root)


def index(env, rel):
    project, _, root = env
    return project.index(os.path.join(root, rel))


def at(env, rel, needle, nth=0, offset=0, mode="impl"):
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


def where(targets, root):
    out = []
    for t in targets:
        if isinstance(t, ModuleRef):
            out.append(f"module:{t.name}")
        else:
            path = os.path.relpath(t.path, root) if t.path.startswith(root) else t.path
            path = path.replace(os.sep, "/")
            out.append(f"{path}:{t.line + 1}")
    return out


def test_pxd_declaration_jumps_to_pyx(env):
    root = env[2]
    assert where(at(env, "pkg/shapes.pxd", "area"), root) == ["pkg/shapes.pyx:10"]
    assert where(at(env, "pkg/shapes.pyx", "area"), root) == ["pkg/shapes.pxd:8"]


def test_cimported_function_prefers_implementation(env):
    root = env[2]
    assert where(at(env, "pkg/user.pyx", "make_shape(n)"), root) == ["pkg/shapes.pyx:16"]
    decl = at(env, "pkg/user.pyx", "make_shape(n)", mode="decl")
    assert where(decl, root) == ["pkg/shapes.pxd:11"]


def test_typed_local_members(env):
    root = env[2]
    assert where(at(env, "pkg/user.pyx", "s.area", offset=2), root) == ["pkg/shapes.pyx:10"]
    call = at(env, "pkg/shapes.pyx", "scaled(2.0).area", offset=12)
    assert where(call, root) == ["pkg/shapes.pyx:10"]
    member = at(env, "pkg/shapes.pyx", "origin.x", offset=7)
    assert where(member, root) == ["pkg/shapes.pxd:2"]


def test_module_alias_and_attribute_chain(env):
    root = env[2]
    assert where(at(env, "pkg/user.pyx", "sh.make", offset=3), root) == ["pkg/shapes.pyx:16"]
    assert where(at(env, "pkg/user.pyx", ".sides", offset=1), root) == ["pkg/shapes.pxd:6"]
    assert where(at(env, "pkg/user.pyx", "shapes", nth=1), root) == ["module:pkg.shapes"]


def test_include_scope(env):
    root = env[2]
    assert where(at(env, "pkg/helpers.pxi", "make_shape"), root) == ["pkg/shapes.pyx:16"]
    assert where(at(env, "pkg/shapes.pyx", "helper("), root) == ["pkg/helpers.pxi:1"]


def test_locals_and_self_attributes(env):
    root = env[2]
    assert where(at(env, "pkg/user.pyx", "print(i)", offset=6), root) == ["pkg/user.pyx:11"]
    sides = at(env, "pkg/shapes.pyx", "self.sides)", offset=5)
    assert where(sides, root) == ["pkg/shapes.pxd:6"]


def test_syntax_error_recovery(env):
    root = env[2]
    idx = env[0].index(os.path.join(root, "pkg/user.pyx"), fresh=True)
    assert idx.ok
    assert idx.errors
    assert where(at(env, "pkg/user.pyx", "return s", offset=7), root) == ["pkg/user.pyx:8"]


def test_prototype_and_template_parameters(env):
    root = env[2]
    assert where(at(env, "pkg/proto.pxd", "handle,"), root) == ["pkg/proto.pxd:4"]
    assert where(at(env, "pkg/proto.pxd", "T get"), root) == ["pkg/proto.pxd:5"]
    assert where(at(env, "pkg/proto.pxd", "T* items"), root) == ["pkg/proto.pxd:7"]


def test_keyword_arguments(env):
    root = env[2]
    assert where(at(env, "pkg/proto.pyx", "flags="), root) == ["pkg/proto.pxd:4"]
    assert "pkg/proto.pyx:9" in where(at(env, "pkg/proto.pyx", "count=1"), root)


def test_comprehension_lambda_and_constants(env):
    root = env[2]
    assert where(at(env, "pkg/proto.pyx", "k for"), root) == ["pkg/proto.pyx:10"]
    assert where(at(env, "pkg/proto.pyx", "item +"), root) == ["pkg/proto.pyx:11"]
    assert where(at(env, "pkg/proto.pyx", "item + count", offset=7), root) == ["pkg/proto.pyx:9"]
    assert where(at(env, "pkg/proto.pyx", "BUFFER_SIZE)"), root) == ["pkg/proto.pyx:7"]


def test_imports(env):
    root = env[2]
    free = where(at(env, "pkg/proto.pyx", "PyMem_Free"), root)
    malloc = where(at(env, "pkg/proto.pyx", "PyMem_Malloc"), root)
    assert free[0].rsplit(":", 1)[0].endswith("cpython/mem.pxd")
    assert malloc[0].rsplit(":", 1)[0].endswith("cpython/mem.pxd")
    assert where(at(env, "pkg/proto.pyx", "missing_module_xyz.call"), root) == ["pkg/proto.pyx:5"]
    assert where(at(env, "pkg/proto.pyx", "thing()"), root) == ["pkg/proto.pyx:6"]


def test_project_layouts(env):
    root = env[2]
    numlike = at(env, "pkg/user.pyx", "float64_t")
    assert where(numlike, root) == ["vendor/numlike/__init__.cython-30.pxd:1"]
    assert where(at(env, "pkg/user.pyx", "other_fn"), root) == ["libs/other/otherpkg/core.pxd:1"]
    assert where(at(env, "pkg/_bind.pxd", "bound"), root) == ["pkg/_bind_linux.pyx:1"]


def test_old_style_property(env):
    root = env[2]
    assert where(at(env, "pkg/proto.pyx", "self._size", offset=5), root) == ["pkg/proto.pyx:21"]


def test_completion_and_hover(env):
    _, analyzer, _ = env
    idx = index(env, "pkg/user.pyx")
    line = next(i for i, t in enumerate(idx.lines) if "s.area" in t)
    names = {n for n, _, _ in analyzer.completions(idx, line, idx.lines[line].index(".") + 1)}
    assert {"area", "scaled", "sides", "origin", "label"} <= names
    shapes = index(env, "pkg/shapes.pyx")
    cls_line = next(i for i, t in enumerate(shapes.lines) if t.startswith("cdef class"))
    text = analyzer.hover(shapes, cls_line, 11)
    assert "cdef class Shape" in text
    assert "A polygon." in text


def test_references(env):
    _, analyzer, root = env
    idx = index(env, "pkg/shapes.pxd")
    line = next(i for i, t in enumerate(idx.lines) if "make_shape" in t)
    col = idx.lines[line].index("make_shape")
    refs = {
        (os.path.relpath(f, root).replace(os.sep, "/"), ln + 1)
        for f, ln, _, _ in analyzer.references(idx, line, col)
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


def test_strings_are_blanked():
    code = blank_code("x = '-'.join(y)  # note\ncdef int f \"c_name\"(int a)\n")
    assert "note" not in code
    assert "c_name" not in code
    assert chain_before(code.split("\n")[0], code.index("join")) is None


def test_meson_build_folder(env):
    project, _, root = env
    generated = where(at(env, "pkg/uses_generated.pyx", "generated_fn"), root)
    assert generated == ["build/cp312/pkg/generated.pxi:1"]
    templated = where(at(env, "pkg/templated.pxd", "from_template"), root)
    assert templated == ["build/cp312/pkg/templated.pyx:1"]
    assert not any("cp312" in f for f in project.workspace_files)
    assert where(at(env, "pkg/extra.pxi", "gen_helper"), root) == [
        "build/cp312/pkg/generated_user.pyx:2"
    ]


def test_annotations_multiline_scopes_and_local_imports(env):
    root = env[2]
    assert where(at(env, "pkg/misc.pyx", "self.limit", offset=5), root) == ["pkg/misc.pyx:2"]
    assert where(at(env, "pkg/misc.pyx", "child,"), root) == ["pkg/misc.pyx:11"]
    assert where(at(env, "pkg/misc.pyx", "f, ok"), root) == ["pkg/misc.pyx:13"]
    assert where(at(env, "pkg/misc.pyx", "ShapeAlias"), root) == ["pkg/shapes.pyx:3"]


def test_constructor_keyword_arguments(env):
    root = env[2]
    assert where(at(env, "pkg/misc.pyx", "value=1"), root) == ["pkg/misc.pyx:21"]
    assert where(at(env, "pkg/misc.pyx", "size=2"), root) == ["pkg/misc.pyx:17"]


def test_async_for_target(env):
    root = env[2]
    assert where(at(env, "pkg/regress.pyx", "print(item)", offset=6), root) == ["pkg/regress.pyx:5"]


def test_cast_in_the_middle_of_a_line(env):
    _, analyzer, _ = env
    assert chain_before("y = (<Foo>x).bar", 13) == [Seg("<cast>", cast="Foo")]
    assert chain_before("if (x).bar", 7) is None
    idx = index(env, "pkg/regress.pyx")
    line = next(i for i, t in enumerate(idx.lines) if "(<Shape>obj)" in t)
    col = idx.lines[line].index(".sides") + 1
    assert "sides" in {n for n, _, _ in analyzer.completions(idx, line, col)}


def test_no_members_for_a_function_itself(env):
    _, analyzer, _ = env
    idx = index(env, "pkg/regress.pyx")
    line = next(i for i, t in enumerate(idx.lines) if "make_shape.__name__" in t)
    col = idx.lines[line].index("__name__")
    assert analyzer.completions(idx, line, col) == []


def test_python_assignments_declare_only_their_targets(env):
    idx = index(env, "pkg/pyside.py")
    assert set(idx.symbols) == {"table"}
    assert set(idx.bindings) == {"os"}


def test_byte_order_mark(env):
    idx = index(env, "pkg/bom.pyx")
    assert idx.ok and not idx.errors
    assert [(s.name, s.line, s.col) for s in idx.children] == [("with_bom", 0, 9)]


def test_includes_that_include_each_other(tmp_path):
    (tmp_path / "a.pxi").write_text(
        'include "b.pxi"\ncdef int fa():\n    return 1\n', encoding="utf-8"
    )
    (tmp_path / "b.pxi").write_text(
        'include "a.pxi"\ncdef int fb():\n    return fa()\n', encoding="utf-8"
    )
    (tmp_path / "self.pxi").write_text('include "self.pxi"\nx = 1\n', encoding="utf-8")
    project = Project(str(tmp_path))
    project.scan_workspace()
    analyzer = Analyzer(project)
    b = project.index(str(tmp_path / "b.pxi"))
    assert where(analyzer.definition(b, 2, 11), str(tmp_path)) == ["a.pxi:2"]
    own = project.index(str(tmp_path / "self.pxi"))
    assert analyzer.scope_indexes(own) == [own]


def test_deleted_file_is_forgotten(tmp_path):
    path = tmp_path / "gone.pyx"
    path.write_text("cdef int gone_fn():\n    return 1\n", encoding="utf-8")
    project = Project(str(tmp_path))
    project.scan_workspace()
    assert "gone_fn" in project.names()
    path.unlink()
    assert project.index(str(path)) is None
    assert "gone_fn" not in project.names()


def test_keyword_argument_in_an_initializer(env):
    assert where(at(env, "pkg/regress.pyx", "x=1"), env[2]) == ["pkg/shapes.pxd:2"]


def test_module_references_on_import_lines(env):
    _, analyzer, root = env
    idx = index(env, "pkg/regress.pyx")
    col = idx.lines[0].index("shapes")
    refs = {
        (os.path.relpath(f, root).replace(os.sep, "/"), ln + 1)
        for f, ln, _, _ in analyzer.references(idx, 0, col)
    }
    assert {("pkg/regress.pyx", 1), ("pkg/user.pyx", 1), ("pkg/user.pyx", 2)} <= refs


def test_reopened_buffer(tmp_path):
    project = Project(str(tmp_path))
    path = str(tmp_path / "m.pyx")
    project.set_open(path, 1, "cdef int aa():\n    pass\n")
    assert "aa" in project.index(path).symbols
    project.set_closed(path)
    project.set_open(path, 1, "cdef int bb():\n    pass\n")  # the same version and length
    assert "bb" in project.index(path).symbols


def test_unsaved_buffer(tmp_path):
    # Cython quotes the source line of warnings and errors; the file does not exist,
    # and a header being typed at the end has no body yet.
    project = Project(str(tmp_path))
    path = str(tmp_path / "new.pyx")
    text = "cdef struct S:\n    int\n\ncdef int ok():\n    pass\n\ndef broken(:\n"
    project.set_open(path, 1, text)
    idx = project.index(path, fresh=True)
    assert idx.ok
    assert sorted(idx.symbols) == ["S", "ok"]
    assert idx.errors[0].line == 6
