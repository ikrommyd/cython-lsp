"""Language features on a workspace built for them: definitions, hover, references,
completion and semantic tokens."""

import os
import textwrap

import pytest

from cython_lsp.analysis import (
    DECLARATION,
    DEFAULT_LIBRARY,
    READONLY,
    TOKEN_TYPES,
    Analyzer,
    FileRef,
    ModuleRef,
)
from cython_lsp.model import Symbol
from cython_lsp.project import Project

FILES = {
    "feat/__init__.pxd": "",
    "feat/zoo.h": "int feed(int amount);\n",
    "feat/data.txt": "not Cython\n",
    "feat/base.pxd": """
        cdef struct Point:
            double x
            double y

        ctypedef Point Coord

        cdef enum Size:
            SMALL

        cdef class Animal:
            cdef public str name
            cpdef str speak(self)

        cdef extern from "zoo.h":
            int feed(int amount)

        ctypedef void (*callback)(int)
    """,
    "feat/base.pyx": '''
        DEF LIMIT = 3


        cdef class Animal:
            """Makes noise."""

            def __init__(self, name="x", **kwargs):
                self.name = name

            cpdef str speak(self):
                return self.name


        class Dog(Animal):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)

            def fetch(self):
                return self.speak()


        class Loop(Loop2):
            pass


        class Loop2(Loop):
            pass
    ''',
    "feat/reexport.pxd": """
        from feat.base cimport Animal
        from feat.base cimport *
        from missing_pkg cimport ghost
    """,
    "feat/stars_a.pxd": "from feat.stars_b cimport *\n",
    "feat/stars_b.pxd": "from feat.stars_a cimport *\n",
    "feat/user.pyx": """
        include "data.txt"
        include "nothere.pxi"
        cdef extern from "zoo.h":
            pass
        from feat.base cimport Animal, \\
            Point
        from feat cimport base, reexport
        cimport feat.base as fb
        from feat.stars_a cimport *
        from feat.base import Dog, Loop
        import os.path, json as js
        from feat.reexport cimport ghost
        from cpython.mem cimport PyMem_Malloc

        ctypedef Point Coord2
        ctypedef fb.Point Coord3
        ctypedef fb Module


        def use(int n, Animal a, unknown):
            from feat.base cimport Point as P
            cdef P p = P(x=1, y=2)
            cdef Coord2 c
            cdef Coord3 d
            cdef Module m
            c.x
            d.y
            p.x
            a.speak().upper
            fb.Animal.speak
            base.Animal
            reexport.Animal
            reexport.SMALL
            unknown.fetch()
            fb.feed(amount=n)
            "{}".format(value=n)
            (a)(name=1)
            n = 2
            nothing_here.attr
            Dog(name="rex").fetch()
            Loop().missing
            fb.base_missing.x
            typed: Animal = a
            n(k=1)
            Dog(nothing=1)
            important = n
            fb(k=1)
            return a[0].name
    """,
}


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    root = tmp_path_factory.mktemp("features")
    for rel, text in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    project = Project(str(root))
    project.scan_workspace()
    return project, Analyzer(project), str(root)


def find(ws, rel, needle, offset=0):
    """The index of ``rel``, and the line and column of ``needle`` plus ``offset``."""
    project, _, root = ws
    idx = project.index(os.path.join(root, rel))
    for i, line in enumerate(idx.lines):
        if needle in line:
            return idx, i, line.index(needle) + offset
    raise AssertionError(needle)


def go(ws, rel, needle, offset=0, mode="impl"):
    _, analyzer, root = ws
    idx, line, col = find(ws, rel, needle, offset)
    out = []
    for t in analyzer.definition(idx, line, col, mode):
        if isinstance(t, ModuleRef):
            out.append(f"module:{t.name}")
            continue
        path = os.path.relpath(t.path, root) if t.path.startswith(root) else t.path
        path = path.replace(os.sep, "/")
        out.append(path if isinstance(t, FileRef) else f"{path}:{t.line + 1}")
    return out


def test_special_lines(ws):
    assert go(ws, "feat/user.pyx", "data.txt") == ["feat/data.txt"]
    assert go(ws, "feat/user.pyx", "nothere.pxi") == []
    assert go(ws, "feat/user.pyx", "zoo.h") == ["feat/zoo.h"]
    assert go(ws, "feat/user.pyx", "feat.base cimport Animal") == ["module:feat"]
    assert go(ws, "feat/user.pyx", "base cimport Animal") == ["module:feat.base"]
    assert go(ws, "feat/user.pyx", "from feat") == []
    assert go(ws, "feat/user.pyx", "cimport base, ") == []
    assert go(ws, "feat/user.pyx", "base, reexport") == ["module:feat.base"]
    assert go(ws, "feat/user.pyx", "Point") == ["feat/base.pxd:1"]  # after a backslash
    assert go(ws, "feat/user.pyx", "feat.base as fb", 5) == ["module:feat.base"]
    assert go(ws, "feat/user.pyx", "as fb", 3) == ["module:feat.base"]
    assert go(ws, "feat/user.pyx", "os.path") == ["module:os"]
    assert go(ws, "feat/user.pyx", "json as") == ["module:json"]
    assert go(ws, "feat/user.pyx", "import os") == []
    assert go(ws, "feat/user.pyx", "from feat.reexport cimport ghost", 10) == [
        "module:feat.reexport"
    ]
    assert go(ws, "feat/user.pyx", "cimport ghost", 8) == ["feat/reexport.pxd:3"]  # re-exported
    assert go(ws, "feat/user.pyx", "ghost", -1) == []  # the space before it
    assert go(ws, "feat/user.pyx", "Point as P", 6) == []  # on "as"


def test_resolution(ws):
    assert go(ws, "feat/user.pyx", "c.x", 2) == ["feat/base.pxd:2"]  # through typedefs
    assert go(ws, "feat/user.pyx", "d.y", 2) == ["feat/base.pxd:3"]  # a dotted typedef
    assert go(ws, "feat/user.pyx", "p.x", 2) == ["feat/base.pxd:2"]  # a local cimport
    assert go(ws, "feat/user.pyx", "fb.Animal.speak", 10) == ["feat/base.pyx:10"]
    assert go(ws, "feat/user.pyx", "reexport.Animal", 9) == ["feat/base.pyx:4"]
    assert go(ws, "feat/user.pyx", "reexport.SMALL", 9) == ["feat/base.pxd:8"]  # by a star
    assert go(ws, "feat/user.pyx", "base.Animal", 5) == ["feat/base.pyx:4"]
    assert go(ws, "feat/user.pyx", "feed(amount", 5) == ["feat/base.pxd:15"]
    assert go(ws, "feat/user.pyx", "P(x=1", 2) == ["feat/base.pxd:2"]  # a struct's field
    assert go(ws, "feat/user.pyx", "(value=n", 1) == []
    assert go(ws, "feat/user.pyx", "(name=1", 1) == []
    assert go(ws, "feat/user.pyx", "    n = 2", 4) == ["feat/user.pyx:20"]
    assert go(ws, "feat/user.pyx", "Dog(name", 4) == ["feat/base.pyx:7"]  # **kwargs
    assert go(ws, "feat/user.pyx", ".fetch()", 1) == ["feat/base.pyx:18"]
    assert go(ws, "feat/user.pyx", "unknown.fetch", 8) == ["feat/base.pyx:18"]  # by name
    assert go(ws, "feat/user.pyx", "Loop().missing", 7) == []  # classes in a cycle
    assert go(ws, "feat/user.pyx", "a.speak().upper", 10) == []
    # An item of something: any attribute by that name.
    assert go(ws, "feat/user.pyx", "a[0].name", 5) == ["feat/base.pyx:8", "feat/base.pxd:11"]
    assert go(ws, "feat/user.pyx", "nothing_here.attr", 13) == []
    assert go(ws, "feat/user.pyx", "as js") == []
    assert go(ws, "feat/user.pyx", ".format(", 1) == []
    assert go(ws, "feat/user.pyx", "n(k=1", 2) == []  # not something to call
    assert go(ws, "feat/user.pyx", "Dog(nothing", 4) == []
    assert go(ws, "feat/user.pyx", "fb(k", 3) == []  # a module
    assert go(ws, "feat/user.pyx", "base_missing.x", 13) == ["feat/base.pxd:2"]  # any x
    _, analyzer, _ = ws
    idx, line, _ = find(ws, "feat/user.pyx", "def use")
    assert analyzer.definition(idx, 999, 0) == []
    assert analyzer.definition(idx, line - 1, 0) == []  # an empty line
    assert analyzer.members(FileRef("x"), "y") == []
    assert analyzer.members(Symbol("f", "function", "x.pyx", 0, 0), "y") == []
    fresh = Analyzer(ws[0])  # results are cached, whatever the depth
    assert fresh.module_lookup(idx, "SMALL", depth=99) == []
    stars, _, _ = find(ws, "feat/stars_a.pxd", "")
    assert analyzer.module_lookup(stars, "nothing") == []  # stars that import each other
    assert fresh.module_member("feat.base", "Animal", depth=99) == []
    assert analyzer.resolve_type(idx, line, "int") == []
    assert analyzer.resolve_type(idx, line, "fb") == []  # a module
    base, _, _ = find(ws, "feat/base.pxd", "")
    assert analyzer.resolve_type(base, 0, "callback") == []  # a function pointer
    reexport, _, _ = find(ws, "feat/reexport.pxd", "")
    assert [s.name for s in analyzer.module_lookup(reexport, "Size")] == ["Size"]  # by a star
    assert analyzer.members(Symbol("v", "variable", "x.pyx", 0, 0, type_name="T"), "y", 99) == []


def test_go_to_declaration(ws):
    assert go(ws, "feat/user.pyx", "fb.Animal.speak", 10, mode="decl") == ["feat/base.pxd:12"]
    assert go(ws, "feat/base.pyx", "speak(self)", mode="decl") == ["feat/base.pxd:12"]
    assert go(ws, "feat/base.pxd", "speak(self)", mode="decl") == ["feat/base.pxd:12"]


def test_hover(ws):
    _, analyzer, _ = ws

    def hover(rel, needle, offset=0):
        idx, line, col = find(ws, rel, needle, offset)
        text = analyzer.hover(idx, line, col)
        return text and text.replace(os.sep, "/")

    module = "```cython\nmodule feat.base\n```\n\n`feat/base.pxd`  \n`feat/base.pyx`"
    assert hover("feat/user.pyx", "feat.base as fb", 5) == module
    assert hover("feat/user.pyx", "data.txt") == "`feat/data.txt`"
    assert hover("feat/user.pyx", "a.speak", 2) == (
        "```cython\ncpdef str speak(self)\n```\n\nmethod of `Animal` · `feat/base.pyx:10`"
    )
    # The docstring of the implementation, on the declaration too.
    assert hover("feat/base.pxd", "class Animal", 6).endswith("\n\nMakes noise.")
    assert hover("feat/base.pyx", "self.name").endswith(
        "Animal self\n```\n\nparameter · `feat/base.pyx:7`"
    )
    assert hover("feat/user.pyx", "fb.feed", 3) == (
        "```cython\nint feed(int amount)\n```\n\nfunction · from `zoo.h` · `feat/base.pxd:15`"
    )
    assert "enum member of `Size`" in hover("feat/user.pyx", "SMALL")
    assert hover("feat/user.pyx", "typed:").startswith("```cython\ntyped: Animal = a\n```")
    inferred = Symbol("x", "variable", "x.pyx", 0, 0, detail="x = make()", type_name="Animal")
    assert analyzer.describe(inferred).endswith("variable · type `Animal` · `x.pyx:1`")
    idx, _, _ = find(ws, "feat/user.pyx", "")
    assert analyzer.hover(idx, 999, 0) is None
    assert hover("feat/user.pyx", "nothing_here") is None
    assert analyzer.describe(ModuleRef("nowhere", None)) == "```cython\nmodule nowhere\n```"


def test_references(ws):
    _, analyzer, root = ws

    def refs(rel, needle, offset=0, **kwargs):
        idx, line, col = find(ws, rel, needle, offset)
        found = analyzer.references(idx, line, col, **kwargs)
        return [(os.path.relpath(p, root).replace(os.sep, "/"), ln + 1, c) for p, ln, c, _ in found]

    assert refs("feat/user.pyx", "a.speak", 2) == [
        ("feat/user.pyx", 29, 6),
        ("feat/user.pyx", 30, 14),
        ("feat/base.pxd", 12, 14),
        ("feat/base.pyx", 10, 14),
        ("feat/base.pyx", 19, 20),
    ]
    in_file = refs("feat/user.pyx", "a.speak", 2, include_declaration=False, only_file=True)
    assert in_file == [("feat/user.pyx", 29, 6), ("feat/user.pyx", 30, 14)]
    # A local: only its own file, here without the parameter that declares it.
    assert refs("feat/user.pyx", "    n = 2", 4, include_declaration=False) == [
        ("feat/user.pyx", 35, 19),
        ("feat/user.pyx", 36, 22),
        ("feat/user.pyx", 38, 4),
        ("feat/user.pyx", 44, 4),
        ("feat/user.pyx", 46, 16),
    ]
    # A module: the module paths of import lines too.
    assert refs("feat/user.pyx", "feat.base as fb", 5) == [
        ("feat/user.pyx", 5, 10),
        ("feat/user.pyx", 7, 18),
        ("feat/user.pyx", 8, 13),
        ("feat/user.pyx", 10, 10),
        ("feat/user.pyx", 21, 14),
        ("feat/user.pyx", 31, 4),
        ("feat/reexport.pxd", 1, 10),
        ("feat/reexport.pxd", 2, 10),
    ]
    assert len(refs("feat/base.pxd", "class Animal", 6)) == 10
    assert refs("feat/base.pxd", "class Animal", 6, include_declaration=False, only_file=True) == []
    assert refs("feat/user.pyx", "data.txt") == []
    assert analyzer._ref_key(FileRef("feat/data.txt")) is None
    # Fields of Point, not any other x.
    assert refs("feat/user.pyx", "c.x", 2) == [
        ("feat/user.pyx", 22, 17),
        ("feat/user.pyx", 26, 6),
        ("feat/user.pyx", 28, 6),
        ("feat/base.pxd", 2, 11),
    ]
    assert refs("feat/user.pyx", "nothing_here") == []
    idx, _, _ = find(ws, "feat/user.pyx", "")
    assert analyzer.references(idx, 999, 0) == []
    assert analyzer.references(idx, 3, 0) == []  # an empty line


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("from feat.base cimport ", {"Animal", "Point", "SMALL", "feed"}),
        ("from feat.base cimport Point as ", set()),
        ("from feat.", {"base", "reexport", "stars_a", "stars_b", "user"}),
        ("from .", {"base", "reexport", "stars_a", "stars_b", "user"}),
        ("from feat cimport ", {"base", "reexport"}),
        ("from nothere cimport ", set()),
        ("reexport.", {"Animal", "ghost"}),
        ("Loop().", set()),
        ("a().", set()),
        ("cimport nothere.", set()),
        ("import js", {"feat", "json"}),
        ("fb.", {"Animal", "Point", "SMALL", "feed"}),
        ("base.Animal.", {"__init__", "name", "speak"}),
        ("c.", {"x", "y"}),
        ("Dog().", {"__init__", "fetch", "name", "speak"}),
        ("fb.feed().", set()),
        ('"x".', set()),
        ("x = 1 + ", {"n", "a", "P", "Coord2", "fb", "base", "Animal", "Py_UCS4", "nogil"}),
    ],
)
def test_completion(ws, line, expected):
    project, analyzer, root = ws
    path = os.path.join(root, "feat/user.pyx")
    with open(path, encoding="utf-8") as f:
        text = f.read().replace("n = 2", line, 1)
    project.set_open(path, hash(line), text)
    try:
        idx = project.index(path, fresh=True)
        number = idx.lines.index("    " + line)
        names = {name for name, _, _ in analyzer.completions(idx, number, len(idx.lines[number]))}
    finally:
        project.set_closed(path)
    assert expected <= names
    assert names or not expected
    assert analyzer.completions(idx, 999, 0) == []


def test_completion_in_a_class_body(ws):
    _, analyzer, _ = ws
    idx, line, _ = find(ws, "feat/base.pyx", "    def fetch")
    names = {name for name, _, _ in analyzer.completions(idx, line - 1, 0)}
    assert {"__init__", "fetch", "Animal", "LIMIT"} <= names


def test_semantic_tokens(ws):
    _, analyzer, _ = ws
    idx, _, _ = find(ws, "feat/user.pyx", "")
    tokens = {
        (idx.lines[line][col : col + length], line + 1): (TOKEN_TYPES[kind], mods)
        for line, col, length, kind, mods in analyzer.semantic_tokens(idx)
    }
    assert tokens[("feat", 5)] == ("namespace", 0)
    assert tokens[("js", 11)] == ("namespace", 0)
    assert tokens[("PyMem_Malloc", 13)] == ("function", DEFAULT_LIBRARY)
    assert tokens[("Coord2", 15)] == ("type", DECLARATION)
    assert tokens[("int", 20)] == ("type", DEFAULT_LIBRARY)
    assert tokens[("n", 20)] == ("parameter", DECLARATION)
    assert tokens[("P", 22)] == ("struct", 0)
    assert tokens[("x", 22)] == ("property", 0)  # a keyword argument
    assert tokens[("SMALL", 33)] == ("enumMember", READONLY)
    assert tokens[("amount", 35)] == ("parameter", 0)
    assert ("value", 36) not in tokens and ("fetch", 34) not in tokens
    assert ("ghost", 12) not in tokens  # an import that leads nowhere
    assert tokens[("Animal", 30)] == ("class", 0)


def test_included_file_sources(ws):
    project, analyzer, root = ws
    pxi = os.path.join(root, "feat", "part.pxi")
    pyx = os.path.join(root, "feat", "whole.pyx")
    with open(pxi, "w", encoding="utf-8") as f:
        f.write("cdef int part = 1\n")
    with open(pyx, "w", encoding="utf-8") as f:
        f.write('include "part.pxi"\n')
    try:
        assert analyzer.module_sources(pxi) == [pyx, pxi]
    finally:
        os.remove(pxi)
        os.remove(pyx)
        project.index(pxi), project.index(pyx)
