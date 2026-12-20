import textwrap

import pytest
from Cython.Compiler import Errors

from cython_lsp import cyindex
from cython_lsp.cyindex import CythonIndexer, _base_names, _Builder
from cython_lsp.pyindex import index_python

CYTHON = """
from libcpp.vector cimport vector
from libc.math cimport *
cimport libc.stdlib
from os import *
from os import path as ospath, sep
import os.path

DEF SIZE = 4

ctypedef fused number:
    int
    double

ctypedef int (*callback)(int code, double value)
ctypedef vector[int] IntVector

cdef enum Color:
    RED
    GREEN = 2

cdef enum:
    ANONYMOUS

cpdef enum class Scoped:
    ONE

cdef struct Pair:
    int first
    int second

cdef extern from "box.h" namespace "geo":
    cdef cppclass Box[T, U]:
        Box()
        T get(U)
    cdef cppclass Outer:
        cppclass Inner:
            int depth
    void unnamed(int, double)
    T pick[T](T* items, int count)
    T scaled[T*2](T x)
    cdef cppclass Widget:
        enum Mode:
            FAST

cdef int (*handler)(int status)
cdef (int, double) pair_value
ctypedef int (unnamed_typedef)
cdef double[:] view
cdef vector[int].iterator it
cdef Outer.Inner inner
cdef IntVector numbers = [i for i in range(SIZE)]

counter = 0
counter = 1
first, *rest = [1, 2, 3]
[left, right] = 1, 2
rest[0], last = 1, 2
global counter


cdef class Base:
    cdef public int size


class Plain(ospath.Thing, Base, make_base()):
    total: int

    @staticmethod
    def build(x):
        return x

    def method(self, int a, a):
        self.extra: int
        other.attr = 1
        self.size = a


def outer(values):
    cdef enum Local:
        NEAR
    global counter
    counter += 1
    total = 0
    total += 1
    with open("f") as handle, open("g"):
        pass
    try:
        pass
    except ValueError as error:
        pass
    except KeyError:
        pass
    for key, (a, b) in values:
        pass
    for i from 0 <= i < 10:
        pass
    while (n := len(values)) > 3:
        pass
    squares = {k: k * k for k in values}
    gen = (g for g in values if g)
    fn = lambda p, *ps, **kw: p
    return handle, error


cdef int (unnamed_function)(int x):
    return x
"""


def cython_index(text, kind="pyx"):
    return CythonIndexer().index(f"/nowhere/m.{kind}", textwrap.dedent(text).lstrip("\n"), kind)


def symbol(idx, name):
    [sym] = idx.symbols[name]
    return sym


def scope_at(idx, text):
    """The innermost scope of the first line that contains ``text``."""
    line = next(i for i, t in enumerate(idx.lines) if text in t)
    return idx.scope_at(line)


def test_cython_declarations():
    idx = cython_index(CYTHON)
    assert idx.ok
    assert not idx.errors
    kinds = {name: syms[0].kind for name, syms in idx.symbols.items()}
    assert kinds == {
        "SIZE": "constant",
        "number": "fused",
        "callback": "typedef",
        "IntVector": "typedef",
        "Color": "enum",
        "RED": "enummember",
        "GREEN": "enummember",
        "ANONYMOUS": "enummember",
        "Scoped": "enum",
        "Pair": "struct",
        "Box": "class",
        "Outer": "class",
        "unnamed": "function",
        "pick": "function",
        "scaled": "function",
        "Widget": "class",
        "handler": "variable",
        "pair_value": "variable",
        "view": "variable",
        "it": "variable",
        "inner": "variable",
        "numbers": "variable",
        "counter": "variable",
        "first": "variable",
        "rest": "variable",
        "left": "variable",
        "right": "variable",
        "last": "variable",
        "Base": "class",
        "Plain": "class",
        "outer": "function",
    }
    # Members of a C enum are module names too, but not those of a scoped enum.
    assert list(symbol(idx, "Color").members) == ["RED", "GREEN"]
    assert list(symbol(idx, "Scoped").members) == ["ONE"]
    assert [s.name for s in idx.children if s.kind == "enummember"] == ["ANONYMOUS"]
    # Types, as far as they name something to look members up in.
    assert symbol(idx, "IntVector").type_name == "vector"
    assert symbol(idx, "it").type_name == "vector.iterator"
    assert symbol(idx, "inner").type_name == "Outer.Inner"
    assert symbol(idx, "view").type_name is None
    assert list(symbol(idx, "callback").params) == ["code", "value"]
    assert symbol(idx, "unnamed").params == {}
    assert symbol(idx, "unnamed").origin == "box.h"
    box = symbol(idx, "Box")
    assert [s.name for s in box.children] == ["Box", "get"]
    assert {"T", "U"} <= set(box.members)
    assert list(symbol(idx, "Outer").members["Inner"][0].members) == ["depth"]
    widget = symbol(idx, "Widget")
    assert list(widget.members) == ["Mode", "FAST"]  # a nested enum's members
    assert symbol(idx, "pair_value").type_name is None
    plain = symbol(idx, "Plain")
    assert plain.bases == ["ospath.Thing", "Base"]
    assert plain.members["size"][0].implicit
    assert "attr" not in plain.members
    assert idx.lines[symbol(idx, "counter").line] == "counter = 0"  # the first one declares


def test_cython_imports_and_scopes():
    idx = cython_index(CYTHON)
    imported = {k: (b.module, b.attr, b.cimport) for k, b in idx.bindings.items()}
    assert imported == {
        "vector": ("libcpp.vector", "vector", True),
        "libc": ("libc", None, True),
        "ospath": ("os", "path", False),
        "sep": ("os", "sep", False),
        "os": ("os", None, False),
    }
    assert idx.stars == [("libc.math", 0), ("os", 0)]
    template = scope_at(idx, "T pick[T]")
    assert template.transparent and list(template.locals) == ["T"]
    assert list(scope_at(idx, "T scaled[T*2]").locals) == []
    module_comprehension = scope_at(idx, "numbers = [")
    assert list(module_comprehension.locals) == ["i"]
    assert module_comprehension.parent is None
    static, method = scope_at(idx, "return x"), scope_at(idx, "self.size = a")
    assert static.self_name is None and static.params["x"].type_name is None
    assert method.self_name == "self" and method.params["self"].type_name == "Plain"
    assert list(method.params) == ["self", "a"]
    body = scope_at(idx, "    counter += 1")
    assert body.globals == {"counter"}
    assert list(body.locals) == [
        *("Local", "NEAR", "total", "handle", "error", "key", "a", "b", "i", "n"),
        *("squares", "gen", "fn"),
    ]
    lambda_scope = scope_at(idx, "fn = lambda")
    assert list(lambda_scope.params) == ["p", "ps", "kw"]
    assert lambda_scope.parent is body


def test_parse_recovery():
    many = cython_index("x = )\n" * 70)
    assert not many.ok
    assert many.errors[0].line == 0
    first_line = cython_index("\tx = 1\n  y = 2\n")  # no earlier line to blank out
    assert not first_line.ok
    body = cython_index("def f(:\n    x = 1\ny = 2\n")
    assert body.ok and set(body.symbols) == {"x", "y"}


def test_parser_failures(monkeypatch):
    monkeypatch.delattr(Errors.threadlocal, "cython_errors_stack", raising=False)
    assert cython_index("x = 1\n").ok  # sets up Cython's per-thread error state

    def fail(error):
        def p_module(*args, **kwargs):
            raise error

        monkeypatch.setattr(cyindex, "p_module", p_module)
        return cython_index("x = 1\n")

    assert not fail(Errors.CompileError(None, "no position")).ok
    assert not fail(RuntimeError("parser crash")).ok


def test_locate_and_helpers():
    idx = cython_index("x = 1\n")
    builder = _Builder(idx)
    assert builder.locate((None, 99, 3), "x") == (98, 3)
    assert builder.locate((None, 1, 0), "missing") == (0, 0)
    assert _base_names(None) == []


PYTHON = '''
"""Module doc."""
import os, os.path as osp
import json as \\
    js
from . import sibling
from .pkg import *
from typing import List as L

CONST: int = 1
a, (b, *c) = 1, (2, 3)
os.environ["X"] = "1"

if True:
    in_if = 1
else:
    in_else = 2
try:
    in_try = 1
except Exception:
    in_except = 1
finally:
    in_finally = 1
with open("x") as f:
    in_with = 1
for item in []:
    in_for = 1
while False:
    in_while = 1


class Base:
    pass


class Child(Base, os.PathLike, "Fwd", fn()):
    """Child doc."""

    attr: "Base"

    def __init__(self, x: int, *args, y: osp.Thing = None, **kw) -> "Child":
        self.x = x
        self.y: int = y
        self.attr = 1
        other.z = 2
        self.\\
            w = 3

    @property
    def prop(self):
        return self.x

    async def run(self, /, p):
        pass


def \\
        continued(a, b=1) -> L[int]:
    return a
'''


def test_python_declarations():
    idx = index_python("/nowhere/m.py", PYTHON.lstrip("\n"))
    assert idx.ok
    assert idx.doc == "Module doc."
    assert set(idx.symbols) == {
        *("CONST", "a", "b", "c", "in_if", "in_else", "in_try", "in_except"),
        *("in_finally", "in_with", "in_for", "in_while"),
        *("Base", "Child", "continued"),
    }
    assert {k: (b.module, b.level, b.attr) for k, b in idx.bindings.items()} == {
        "os": ("os", 0, None),
        "osp": ("os.path", 0, None),
        "js": ("json", 0, None),
        "sibling": ("", 1, "sibling"),
        "L": ("typing", 0, "List"),
    }
    js = idx.bindings["js"]
    assert (js.line, js.col) == (2, 7)  # the alias is on the next line
    assert idx.stars == [("pkg", 1)]
    assert symbol(idx, "CONST").type_name == "int"
    child = symbol(idx, "Child")
    assert child.bases == ["Base", "os.PathLike", "Fwd"]
    assert child.doc == "Child doc."
    assert child.members["attr"][0].type_name == "Base"
    assert {"x", "y", "w"} <= set(child.members)
    assert "z" not in child.members
    assert all(child.members[n][0].implicit for n in "xyw")
    init = child.members["__init__"][0]
    assert list(init.params) == ["self", "x", "args", "y", "kw"]
    assert init.params["y"].type_name == "osp.Thing"
    assert init.type_name == "Child"
    assert list(child.members["run"][0].params) == ["self", "p"]
    continued = symbol(idx, "continued")
    def_line = idx.lines.index("def \\")  # the name is on the next line
    assert (continued.kind, continued.line, continued.type_name) == ("function", def_line, "L")


def test_python_syntax_error():
    idx = index_python("/nowhere/m.py", "x = 1\ndef (:\n")
    assert not idx.ok
    assert idx.errors[0].line == 1


@pytest.mark.parametrize("kind", ["pxd", "pxi"])
def test_other_cython_kinds(kind):
    idx = cython_index("cdef int f(int x)\n", kind)
    assert idx.ok and symbol(idx, "f").declaration
