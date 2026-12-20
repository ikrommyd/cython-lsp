"""Name resolution, and the language features built on it."""

from __future__ import annotations

import keyword
import os
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from textwrap import dedent
from typing import Any, Literal, TypeVar

from .model import CLASS_LIKE, Binding, ModuleIndex, Symbol
from .project import ModuleFiles, Project
from .textutil import IDENT, Seg, chain_before, word_at

BUILTIN_TYPES = frozenset(
    "void char short int long float double bint size_t ssize_t ptrdiff_t Py_ssize_t Py_hash_t "
    "Py_UCS4 Py_UNICODE Py_buffer object signed unsigned complex".split()
)
CYTHON_KEYWORDS = frozenset(
    "cdef cpdef ctypedef cimport include extern struct union enum fused cppclass nogil gil "
    "noexcept inline public readonly api packed const volatile sizeof NULL IF ELIF ELSE DEF "
    "new operator namespace except print exec by".split()
)
KEYWORDS = frozenset(keyword.kwlist) | frozenset(keyword.softkwlist) | CYTHON_KEYWORDS

TOKEN_TYPES = [
    "namespace", "type", "class", "enum", "struct", "typeParameter",
    "parameter", "variable", "property", "enumMember", "function", "method",
]  # fmt: skip
TOKEN_MODIFIERS = ["declaration", "readonly", "defaultLibrary"]
DECLARATION, READONLY, DEFAULT_LIBRARY = 1, 2, 4
_TOKEN = {t: i for i, t in enumerate(TOKEN_TYPES)}
_KIND_TOKEN = {
    "module": "namespace", "class": "class", "struct": "struct", "union": "struct",
    "enum": "enum", "enummember": "enumMember", "typedef": "type", "fused": "type",
    "template": "typeParameter", "constant": "variable", "function": "function",
    "method": "method", "property": "property", "variable": "variable", "parameter": "parameter",
}  # fmt: skip
KIND_LABEL = {
    "enummember": "enum member", "property": "attribute", "typedef": "ctypedef",
    "fused": "fused type", "template": "template parameter", "constant": "compile-time constant",
}  # fmt: skip
_NO_TOKEN = KEYWORDS | {"self", "cls"}

_INCLUDE_LINE = re.compile(r"""^\s*include\s+(['"])(.+?)\1""")
_EXTERN_LINE = re.compile(r"""^\s*cdef\s+extern\s+from\s+(['"])(.+?)\1""")
_FROM_LINE = re.compile(r"^(\s*from\s+)(\.*)([\w.]*)(\s+c?import\b)")
_IMPORT_LINE = re.compile(r"^(\s*c?import\s+)(.*)$")
_IMPORT_ITEM = re.compile(r"([\w.]+)(?:\s+as\s+(\w+))?")
_KEYWORD_ARGUMENT = re.compile(r"\s*=(?!=)")
_CALLEE = re.compile(r"([^\W\d]\w*)\s*$")
# Before the name a definition defines: "cdef int f(", but not "cdef T t = f(".
_DEFINES = re.compile(r"\b(?:def|cdef|cpdef|class)\b[^=]*$")
MAX_DEPTH = 8
_TYPED_KINDS = ("variable", "property", "parameter", "typedef")


@dataclass(frozen=True)
class ModuleRef:
    name: str
    files: ModuleFiles | None = field(default=None, compare=False, hash=False)


@dataclass(frozen=True)
class FileRef:
    path: str


Target = Symbol | ModuleRef | FileRef
Key = tuple[object, ...]
ClassKey = tuple[str, tuple[str, ...]]  # path, qualified name
_T = TypeVar("_T")
Completion = tuple[str, str, str]  # name, kind, detail


def _dedupe(targets: Iterable[Target]) -> list[Target]:
    return list(
        {(t.path, t.line, t.col) if isinstance(t, Symbol) else t: t for t in targets}.values()
    )


def _find_qualified(idx: ModuleIndex, qualname: tuple[str, ...]) -> list[Symbol]:
    found = list(idx.symbols.get(qualname[0], ()))
    for part in qualname[1:]:
        found = [m for c in found for m in c.members.get(part, ())]
    return found


def _is_pxd(path: str) -> bool:
    return path.endswith(".pxd")


class Analyzer:
    def __init__(self, project: Project) -> None:
        self.p = project
        self._generation = -1
        self._memo: dict[Key, Any] = {}

    def _cached(self, key: Key, compute: Callable[[], _T]) -> _T:
        if self._generation != self.p.generation:
            self._memo.clear()
            self._generation = self.p.generation
        if key not in self._memo:
            self._memo[key] = compute()
        return self._memo[key]

    def scope_indexes(self, idx: ModuleIndex) -> list[ModuleIndex]:
        """The indexes whose module-level names are visible in ``idx``."""
        return self._cached(("scope", id(idx)), lambda: self._scope_indexes(idx))

    def _scope_indexes(
        self, idx: ModuleIndex, including: frozenset[str] = frozenset()
    ) -> list[ModuleIndex]:
        out, seen = [idx], {idx.path}
        if idx.kind == "pxi":
            for user in self.p.includers_of(idx.path)[:1]:
                if user not in including and (uix := self.p.index(user)) is not None:
                    for s in self._scope_indexes(uix, including | {idx.path}):
                        if s.path not in seen:
                            seen.add(s.path)
                            out.append(s)
            return out
        if idx.kind == "pyx":
            pxd = next(filter(_is_pxd, self.p.module_files(idx.path)), None)
            if (pix := self.p.index(pxd)) is not None:
                seen.add(pix.path)
                out.append(pix)
                self._add_included(pix, seen, out)
        self._add_included(idx, seen, out)
        return out

    def _add_included(self, idx: ModuleIndex, seen: set[str], out: list[ModuleIndex]) -> None:
        for _, _, name in idx.includes:
            path = self.p.find_include(idx.path, name)
            if path and path not in seen:
                seen.add(path)
                if (inc := self.p.index(path)) is not None:
                    out.append(inc)
                    self._add_included(inc, seen, out)

    def module_sources(self, path: str) -> list[str]:
        """The .pxd, .pyx, .py and included files of the module of ``path``."""
        return self._cached(("sources", path), lambda: self._module_sources(path))

    def _module_sources(self, path: str) -> list[str]:
        if path.endswith(".pxi") and (users := self.p.includers_of(path)):
            path = users[0]
        out = self.p.module_files(path)
        seen = set(out)
        included: list[ModuleIndex] = []
        for f in out:
            if f.endswith(".pyx") and (pyx := self.p.index(f)) is not None:
                self._add_included(pyx, seen, included)
        return out + [i.path for i in included]

    def counterparts(self, sym: Symbol) -> list[Symbol]:
        """The same declaration in the other files of its module (pxd and pyx)."""
        if sym.local:
            return []
        out = []
        for path in self.module_sources(sym.path):
            if path != sym.path and (ix := self.p.index(path)) is not None:
                out += _find_qualified(ix, sym.qualname)
        return out

    def lookup(
        self, idx: ModuleIndex, line: int, name: str, class_scope: bool = True
    ) -> list[Target]:
        scope = idx.scope_at(line)
        s = scope
        while s is not None and name not in s.globals:
            if found := s.params.get(name) or s.locals.get(name):
                return [found]
            if (b := s.bindings.get(name)) is not None:
                return self.resolve_binding(b)
            s = s.parent
        if class_scope and (scope is None or not scope.in_function()):
            c = idx.class_at(line)
            if c is not None and line != c.line and name in c.members:
                return list(c.members[name])
        return self.module_lookup(idx, name)

    def module_lookup(self, idx: ModuleIndex, name: str, depth: int = 0) -> list[Target]:
        return self._cached(
            ("module", id(idx), name), lambda: self._module_lookup(idx, name, depth)
        )

    def _module_lookup(self, idx: ModuleIndex, name: str, depth: int) -> list[Target]:
        if depth > MAX_DEPTH:
            return []
        scopes = self.scope_indexes(idx)
        if found := [s for ix in scopes for s in ix.symbols.get(name, ())]:
            return _dedupe(found)
        for ix in scopes:
            if (b := ix.bindings.get(name)) is not None:
                return self.resolve_binding(b, depth + 1)
        for ix in scopes:
            for module, level in ix.stars:
                absolute = self.p.absolute(module, level, ix.path)
                if found := self.module_member(absolute, name, ix.path, depth + 1):
                    return found
        return []

    def resolve_binding(self, b: Binding, depth: int = 0, fallback: bool = True) -> list[Target]:
        """What an import binds; with ``fallback`` the import itself, when
        what it imports cannot be found."""
        module = self.p.absolute(b.module, b.level, b.path)
        if b.attr is None:
            files = self.p.find_module(module, b.path)
            found: list[Target] = [ModuleRef(module, files)] if files else []
        else:
            found = self.module_member(module, b.attr, b.path, depth)
        return found or ([self._import_symbol(b, module)] if fallback else [])

    def _import_symbol(self, b: Binding, module: str) -> Symbol:
        def make() -> Symbol:
            kw = "cimport" if b.cimport else "import"
            if b.attr is None:
                detail = f"{kw} {module}" + ("" if b.name == module else f" as {b.name}")
            else:
                alias = "" if b.name == b.attr else f" as {b.name}"
                detail = f"from {module} {kw} {b.attr}{alias}"
            kind = "module" if b.attr is None else "import"
            return Symbol(b.name, kind, b.path, b.line, b.col, detail=detail, local=True)

        return self._cached(("import", id(b)), make)

    def module_member(
        self, module: str, name: str, from_path: str | None = None, depth: int = 0
    ) -> list[Target]:
        key = ("member", module, name, from_path)
        return self._cached(key, lambda: self._module_member(module, name, from_path, depth))

    def _module_member(
        self, module: str, name: str, from_path: str | None, depth: int
    ) -> list[Target]:
        if depth > MAX_DEPTH:
            return []
        files = self.p.find_module(module, from_path)
        unresolved = None
        if files is not None:
            idxs = [ix for ix in map(self.p.index, files.sources) if ix is not None]
            if found := [
                s for ix in idxs for sc in self.scope_indexes(ix) for s in sc.symbols.get(name, ())
            ]:
                return _dedupe(found)
            for ix in idxs:
                if (b := ix.bindings.get(name)) is not None:
                    if found := self.resolve_binding(b, depth + 1, fallback=False):
                        return found
                    unresolved = unresolved or b
            for ix in idxs:
                for star, level in ix.stars:
                    absolute = self.p.absolute(star, level, ix.path)
                    if found := self.module_member(absolute, name, ix.path, depth + 1):
                        return found
        if module and (sub := self.p.find_module(f"{module}.{name}", from_path)) is not None:
            return [ModuleRef(f"{module}.{name}", sub)]
        if unresolved is not None:
            return self.resolve_binding(unresolved, depth + 1)
        return []

    def resolve_type(
        self, idx: ModuleIndex | None, line: int, type_name: str | None, depth: int = 0
    ) -> list[Symbol]:
        """The classes, structs and enums that ``type_name`` names at ``line``."""
        if not type_name or idx is None or depth > MAX_DEPTH or type_name in BUILTIN_TYPES:
            return []
        first, *rest = type_name.split(".")
        found = self.lookup(idx, line, first, class_scope=False)
        for part in rest:
            found = [m for t in found for m in self.members(t, part, depth + 1)]
        out: list[Symbol] = []
        for t in found:
            if not isinstance(t, Symbol):
                continue
            if t.kind in CLASS_LIKE:
                out.append(t)
            elif t.kind in ("typedef", "fused") and t.type_name and t.type_name != t.name:
                out += self.resolve_type(self.p.index(t.path), t.line, t.type_name, depth + 1)
        return out

    def members(self, t: Target, name: str, depth: int = 0) -> list[Target]:
        if depth > MAX_DEPTH:
            return []
        if isinstance(t, ModuleRef):
            return self.module_member(t.name, name, None, depth + 1)
        if not isinstance(t, Symbol):
            return []
        if t.kind in CLASS_LIKE:
            return list(self.class_member(t, name))
        if t.type_name and t.kind in _TYPED_KINDS:
            types = self.resolve_type(self.p.index(t.path), t.line, t.type_name, depth + 1)
            return [m for c in types for m in self.class_member(c, name)]
        return []

    def _class_group(self, cls: Symbol) -> list[Symbol]:
        return [cls, *(c for c in self.counterparts(cls) if c.kind in CLASS_LIKE)]

    def _bases(self, cls: Symbol) -> Iterable[Symbol]:
        for c in self._class_group(cls):
            idx = self.p.index(c.path)
            for base in c.bases:
                yield from self.resolve_type(idx, c.line, base)

    def class_member(
        self, cls: Symbol, name: str, seen: set[ClassKey] | None = None
    ) -> list[Symbol]:
        seen = set() if seen is None else seen
        if (cls.path, cls.qualname) in seen:
            return []
        seen.add((cls.path, cls.qualname))
        if found := [m for c in self._class_group(cls) for m in c.members.get(name, ())]:
            return [m for m in found if not m.implicit] or found
        for base in self._bases(cls):
            if found := self.class_member(base, name, seen):
                return found
        return []

    def all_members(self, cls: Symbol, seen: set[ClassKey] | None = None) -> dict[str, Symbol]:
        seen = set() if seen is None else seen
        if (cls.path, cls.qualname) in seen:
            return {}
        seen.add((cls.path, cls.qualname))
        out: dict[str, Symbol] = {}
        for c in self._class_group(cls):
            for name, syms in c.members.items():
                out.setdefault(name, syms[0])
        for base in self._bases(cls):
            for name, sym in self.all_members(base, seen).items():
                out.setdefault(name, sym)
        return out

    def apply(self, found: Sequence[Target], suffix: str | None) -> list[Target]:
        """The values of ``found`` after a call or subscript."""
        if suffix is None:
            return list(found)
        out: list[Target] = []
        if suffix == "call":
            for t in found:
                if isinstance(t, Symbol) and t.kind in CLASS_LIKE:
                    out.append(t)
                elif isinstance(t, Symbol) and t.kind in ("function", "method", "typedef"):
                    out += self.resolve_type(self.p.index(t.path), t.line, t.type_name)
        return out

    def resolve_chain(self, idx: ModuleIndex, line: int, segs: list[Seg]) -> list[Target]:
        values: list[Target] = []
        for i, seg in enumerate(segs):
            if i == 0:
                found = (
                    list(self.resolve_type(idx, line, seg.cast))
                    if seg.cast
                    else self.lookup(idx, line, seg.name)
                )
            else:
                found = [m for t in values for m in self.members(t, seg.name)]
            if i == len(segs) - 1:
                return _dedupe(found)
            values = self.apply(found, seg.suffix)
            if not values:
                break
        return []

    def resolve_at(self, idx: ModuleIndex, line: int, start: int, name: str) -> list[Target] | None:
        """What the name at ``(line, start)`` refers to.

        None for an attribute of something that cannot be followed.
        """
        chain = chain_before(idx.code_lines[line], start)
        if chain is None:
            return None
        if not chain and (params := self.keyword_argument(idx, line, start, name)) is not None:
            return params
        targets = self.resolve_chain(idx, line, [*chain, Seg(name)])
        return None if not targets and chain else targets

    def keyword_argument(
        self, idx: ModuleIndex, line: int, start: int, name: str
    ) -> list[Target] | None:
        """The parameters that ``name`` in ``f(name=...)`` names.

        None when ``name`` is not a keyword argument.
        """
        if not _KEYWORD_ARGUMENT.match(idx.code_lines[line], start + len(name)):
            return None
        bracket = idx.enclosing_bracket(idx.offset(line, start))
        if bracket is None or bracket[0] != "(":
            return None
        call_line, call_col = idx.position(bracket[1])
        text = idx.code_lines[call_line]
        m = _CALLEE.search(text, 0, call_col)
        if m is None or _DEFINES.search(text, 0, m.start()):
            return None
        chain = chain_before(text, m.start())
        if chain is None:
            return []
        out: list[Target] = []
        for t in self.resolve_chain(idx, call_line, [*chain, Seg(m.group(1))]):
            for f in self._signatures(t):
                out += self._parameter(f, name)
        return _dedupe(out)

    def _parameter(self, f: Symbol, name: str, depth: int = 0) -> list[Symbol]:
        """The parameter ``name`` of ``f``, or of the base class method that an
        override taking ``**kwargs`` passes it on to."""
        if name in f.params:
            return [f.params[name]]
        if f.kind in ("struct", "union"):
            return list(f.members.get(name, ()))
        forwards = any(p.detail.startswith("**") for p in f.params.values())
        if not forwards or f.parent is None or f.kind != "method" or depth > MAX_DEPTH:
            return []
        for base in self._bases(f.parent):
            for g in self.class_member(base, f.name):
                if found := self._parameter(g, name, depth + 1):
                    return found
        return []

    def _signatures(self, t: Target) -> list[Symbol]:
        """What defines the keyword arguments of a call to ``t``."""
        if not isinstance(t, Symbol):
            return []
        if t.kind in ("struct", "union"):
            return [t]
        if t.kind in CLASS_LIKE:
            constructors = ("__init__", "__cinit__", "__new__")
            return [m for init in constructors for m in self.class_member(t, init)]
        if t.kind in ("function", "method", "typedef"):
            return [t, *(c for c in self.counterparts(t) if c.kind == t.kind)]
        return []

    def prefer(self, targets: Sequence[Target], mode: str) -> list[Target]:
        """Swap .pxd declarations for implementations ("impl"), or back ("decl")."""
        out: list[Target] = []
        for t in targets:
            if isinstance(t, Symbol) and not t.local:
                pxd = _is_pxd(t.path)
                if mode == "impl" and pxd:
                    impl = [
                        c for c in self.counterparts(t) if not _is_pxd(c.path) and not c.implicit
                    ]
                elif mode == "decl" and not pxd:
                    impl = [c for c in self.counterparts(t) if _is_pxd(c.path)]
                else:
                    impl = []
                if impl:
                    out += impl
                    continue
            out.append(t)
        return _dedupe(out)

    def definition(self, idx: ModuleIndex, line: int, col: int, mode: str = "impl") -> list[Target]:
        if not 0 <= line < len(idx.lines):
            return []
        special = self._special(idx, line, col, mode)
        if special is not None:
            return special
        w = word_at(idx.code_lines[line], col)
        if w is None:
            return []
        name, start, _ = w
        d = idx.defs.get((line, start))
        if isinstance(d, Binding):
            return self.prefer(self.resolve_binding(d), mode)
        if isinstance(d, Symbol):
            if d.local:
                return [d]
            # On a declaration: go to its other half.
            impl = mode == "impl" and _is_pxd(d.path)
            other: list[Target] = [
                c for c in self.counterparts(d) if _is_pxd(c.path) != impl and not c.implicit
            ]
            return other or [d]
        targets = self.resolve_at(idx, line, start, name)
        if targets is None:
            return self.fallback_member(idx, name)
        return self.prefer(targets, mode)

    def _special(self, idx: ModuleIndex, line: int, col: int, mode: str) -> list[Target] | None:
        """Definitions on include, cdef extern and import lines."""
        text = idx.lines[line]
        m = _INCLUDE_LINE.match(text)
        if m and m.start(2) <= col <= m.end(2):
            path = self.p.find_include(idx.path, m.group(2))
            return [FileRef(path)] if path else []
        m = _EXTERN_LINE.match(text)
        if m and m.start(2) <= col <= m.end(2):
            path = self.p.find_header(idx.path, m.group(2))
            return [FileRef(path)] if path else []
        m = _FROM_LINE.match(text)
        if m:
            if m.start(2) <= col < m.end(3):
                end = text.find(".", max(col, m.start(3)), m.end(3))
                dotted = (
                    text[m.start(3) : m.end(3) if end < 0 else end] if col >= m.start(3) else ""
                )
                module = self.p.absolute(dotted, len(m.group(2)), idx.path)
                files = self.p.find_module(module, idx.path)
                return [ModuleRef(module, files)] if files else []
            return self._imported_name(idx, line, col, m, mode) if col >= m.end(4) else []
        bracket = idx.enclosing_bracket(idx.offset(line, min(col, len(text))))
        if bracket is not None and bracket[0] == "(":
            from_line = idx.position(bracket[1])[0]
            m = _FROM_LINE.match(idx.lines[from_line])
            if m and from_line != line and bracket[1] >= idx.offset(from_line, m.end(4)):
                return self._imported_name(idx, line, col, m, mode)
        m = _IMPORT_LINE.match(text)
        if m and col >= m.end(1):
            for item in _IMPORT_ITEM.finditer(text, m.end(1)):
                start, end = item.span(1)
                alias = item.group(2) and item.start(2) <= col <= item.end(2)
                if start <= col <= end or alias:
                    dot = -1 if alias else text.find(".", col, end)
                    dotted = text[start : end if dot < 0 else dot]
                    files = self.p.find_module(dotted, idx.path)
                    return [ModuleRef(dotted, files)] if files else []
        return None

    def _imported_name(
        self, idx: ModuleIndex, line: int, col: int, m: re.Match[str], mode: str
    ) -> list[Target]:
        """The name at ``col`` in the names that ``from ... cimport`` imports."""
        w = word_at(idx.code_lines[line], col)
        if w is None or w[0] == "as":
            return []
        if isinstance(b := idx.defs.get((line, w[1])), Binding):
            return self.prefer(self.resolve_binding(b), mode)
        module = self.p.absolute(m.group(3), len(m.group(2)), idx.path)
        return self.prefer(self.module_member(module, w[0], idx.path), mode)

    def fallback_member(self, idx: ModuleIndex, name: str) -> list[Target]:
        """The workspace's members called ``name``, for ``x.name`` with ``x`` of unknown type."""
        kinds = ("method", "property", "function", "enummember")
        found = [
            s for s in self.p.names().get(name, ()) if s.parent is not None and s.kind in kinds
        ]
        stem, folder = os.path.splitext(idx.path)[0], os.path.dirname(idx.path)

        def rank(s: Symbol) -> tuple[int, bool, str, int]:
            near = (
                0
                if os.path.splitext(s.path)[0] == stem
                else 1
                if os.path.dirname(s.path) == folder
                else 2
            )
            return near, _is_pxd(s.path), s.path, s.line

        return self.prefer(sorted(found, key=rank), "impl")[:25]

    def hover(self, idx: ModuleIndex, line: int, col: int) -> str | None:
        if not 0 <= line < len(idx.lines):
            return None
        w = word_at(idx.code_lines[line], col)
        d = idx.defs.get((line, w[1])) if w else None
        if isinstance(d, Symbol):
            return self.describe(d)
        targets = self.definition(idx, line, col)
        return self.describe(targets[0]) if targets else None

    def describe(self, t: Target) -> str:
        if isinstance(t, ModuleRef):
            text = f"```cython\nmodule {t.name}\n```"
            if t.files is not None and t.files.sources:
                text += "\n\n" + "  \n".join(f"`{self.p.rel(f)}`" for f in t.files.sources)
            return text
        if isinstance(t, FileRef):
            return f"`{self.p.rel(t.path)}`"
        meta = KIND_LABEL.get(t.kind, t.kind)
        if t.scope:
            meta += f" of `{'.'.join(t.scope)}`"
        if (
            t.type_name
            and t.kind in ("parameter", "variable", "property")
            and t.type_name not in t.detail
        ):
            meta += f" · type `{t.type_name}`"
        if t.origin and t.origin != "*":
            meta += f" · from `{t.origin}`"
        meta += f" · `{self.p.rel(t.path)}:{t.line + 1}`"
        parts = [f"```cython\n{t.detail or t.name}\n```", meta]
        doc = t.doc or next((c.doc for c in self.counterparts(t) if c.doc), None)
        if doc:
            parts.append(dedent(doc).strip())
        return "\n\n".join(parts)

    def _ref_key(self, t: Target) -> Key | None:
        if isinstance(t, Symbol):
            if t.local:
                return ("local", t.path, t.line, t.col)
            sources = self.module_sources(t.path)
            return ("symbol", os.path.splitext(sources[0] if sources else t.path)[0], t.qualname)
        if isinstance(t, ModuleRef):
            return ("module", t.name)
        return None

    def references(
        self,
        idx: ModuleIndex,
        line: int,
        col: int,
        include_declaration: bool = True,
        only_file: bool = False,
    ) -> list[tuple[str, int, int, int]]:
        """(path, line, column, length) of every reference to the name at ``col``."""
        w = word_at(idx.code_lines[line], col) if 0 <= line < len(idx.lines) else None
        if w is None:
            return []
        name, start, _ = w
        targets = list(self.definition(idx, line, col))
        if isinstance(d := idx.defs.get((line, start)), Symbol):
            targets.append(d)
        keys = {k for k in map(self._ref_key, targets) if k is not None}
        if not keys:
            return []
        if only_file or all(k[0] == "local" for k in keys):
            paths = [idx.path]
        else:
            paths = list(dict.fromkeys([idx.path, *self.p.workspace_files]))
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")
        out = []
        for path in paths:
            ix = idx if path == idx.path else self.p.index(path)
            if ix is None or name not in ix.text:
                continue
            for m in pattern.finditer(ix.code):
                ln, c = ix.position(m.start())
                d = ix.defs.get((ln, c))
                if isinstance(d, Symbol):
                    if not include_declaration:
                        continue
                    found: list[Target] = [d]
                elif isinstance(d, Binding):
                    found = self.resolve_binding(d)
                elif (special := self._special(ix, ln, c, "impl")) is not None:
                    found = special  # a module path on an import line
                else:
                    found = self.resolve_at(ix, ln, c, name) or []
                if keys & {self._ref_key(t) for t in found}:
                    out.append((ix.path, ln, c, len(name)))
        return out

    def completions(self, idx: ModuleIndex, line: int, col: int) -> list[Completion]:
        if not 0 <= line < len(idx.lines):
            return []
        text = idx.lines[line][:col]
        m = re.match(r"^\s*from\s+(\.*)([\w.]*)\s+c?import\s+(.*)$", text)
        if m:
            if re.search(r"\bas\s+\w*$", m.group(3)):
                return []
            module = self.p.absolute(m.group(2), len(m.group(1)), idx.path)
            return self._names_of([ModuleRef(module, self.p.find_module(module, idx.path))])
        m = re.match(r"^\s*(?:from|c?import)\s+(\.*)([\w.]*)$", text)
        if m:
            parent, level = m.group(2).rpartition(".")[0], len(m.group(1))
            if not parent and not level:
                return [(n, "module", "") for n in self.p.top_level_modules()]
            files = self.p.find_module(self.p.absolute(parent, level, idx.path), idx.path)
            return [(n, "module", "") for n in self.p.submodules(files)] if files else []
        code = idx.code_lines[line]
        word = re.search(r"[^\W\d]\w*$", code[:col])
        chain = chain_before(code, word.start() if word else col)
        if chain is None:
            return []
        if chain:
            return self._names_of(
                self.apply(self.resolve_chain(idx, line, chain), chain[-1].suffix)
            )
        return self._scope_names(idx, line)

    def _names_of(self, values: list[Target]) -> list[Completion]:
        out: dict[str, Completion] = {}
        for v in values:
            if isinstance(v, ModuleRef) and v.files is not None:
                for ix in filter(None, map(self.p.index, v.files.sources)):
                    for sc in self.scope_indexes(ix):
                        for name, syms in sc.symbols.items():
                            out.setdefault(name, (name, syms[0].kind, syms[0].detail))
                    for name, b in ix.bindings.items():
                        out.setdefault(name, (name, "module" if b.attr is None else "variable", ""))
                for name in self.p.submodules(v.files):
                    out.setdefault(name, (name, "module", ""))
            elif isinstance(v, Symbol):
                if v.kind in CLASS_LIKE:
                    classes = [v]
                elif v.kind in _TYPED_KINDS:
                    classes = self.resolve_type(self.p.index(v.path), v.line, v.type_name)
                else:
                    classes = []
                for c in classes:
                    for name, sym in self.all_members(c).items():
                        out.setdefault(name, (name, sym.kind, sym.detail))
        return list(out.values())

    def _scope_names(self, idx: ModuleIndex, line: int) -> list[Completion]:
        out: dict[str, Completion] = {}
        scope = idx.scope_at(line)
        s = scope
        while s is not None:
            for name, sym in (*s.params.items(), *s.locals.items()):
                out.setdefault(name, (name, sym.kind, sym.detail))
            for name in s.bindings:
                out.setdefault(name, (name, "variable", ""))
            s = s.parent
        if (scope is None or not scope.in_function()) and (c := idx.class_at(line)) is not None:
            for name, syms in c.members.items():
                out.setdefault(name, (name, syms[0].kind, syms[0].detail))
        for ix in self.scope_indexes(idx):
            for name, syms in ix.symbols.items():
                out.setdefault(name, (name, syms[0].kind, syms[0].detail))
            for name, b in ix.bindings.items():
                out.setdefault(name, (name, "module" if b.attr is None else "variable", ""))
        for name in BUILTIN_TYPES:
            out.setdefault(name, (name, "typedef", "builtin C type"))
        for name in CYTHON_KEYWORDS:
            out.setdefault(name, (name, "keyword", ""))
        return list(out.values())

    def semantic_tokens(self, idx: ModuleIndex) -> list[tuple[int, int, int, int, int]]:
        """(line, column, length, token type, modifiers) of each name, in order."""
        out = []
        memo: dict[Key, list[Target]] = {}
        module_spans = self._module_spans(idx)
        for m in IDENT.finditer(idx.code):
            name = m.group()
            if name[0].isdigit():
                continue
            line, col = idx.position(m.start())
            if any(s <= col < e for s, e in module_spans.get(line, ())):
                out.append((line, col, len(name), _TOKEN["namespace"], 0))
                continue
            if name in _NO_TOKEN:
                continue
            target, mods = self._token_target(idx, line, col, name, memo)
            if isinstance(target, ModuleRef):
                kind = "module"
            elif isinstance(target, Symbol):
                kind = target.kind
                if self.p.root and not self.p.in_workspace(target.path):
                    mods |= DEFAULT_LIBRARY
            elif target == "builtin":
                out.append((line, col, len(name), _TOKEN["type"], DEFAULT_LIBRARY))
                continue
            else:
                continue
            if (token := _KIND_TOKEN.get(kind)) is not None:
                if kind in ("enummember", "constant"):
                    mods |= READONLY
                out.append((line, col, len(name), _TOKEN[token], mods))
        return out

    def _token_target(
        self, idx: ModuleIndex, line: int, col: int, name: str, memo: dict[Key, list[Target]]
    ) -> tuple[Target | Literal["builtin"] | None, int]:
        d = idx.defs.get((line, col))
        if isinstance(d, Symbol):
            return d, DECLARATION
        if isinstance(d, Binding):
            key: Key = ("binding", id(d))
            if key not in memo:
                memo[key] = self.resolve_binding(d)
        else:
            chain = chain_before(idx.code_lines[line], col)
            if chain is None:
                return None, 0
            if not chain and name in BUILTIN_TYPES:
                return "builtin", 0
            params = None if chain else self.keyword_argument(idx, line, col, name)
            if params is not None:
                return (params[0] if params else None), 0
            scope = idx.scope_at(line)
            key = (id(scope) if scope else ("class", id(idx.class_at(line))), tuple(chain), name)
            if key not in memo:
                memo[key] = self.resolve_chain(idx, line, [*chain, Seg(name)])
        return (memo[key][0] if memo[key] else None), 0

    @staticmethod
    def _module_spans(idx: ModuleIndex) -> dict[int, list[tuple[int, int]]]:
        """The columns of module paths on import lines."""
        spans: dict[int, list[tuple[int, int]]] = {}
        for i, text in enumerate(idx.code_lines):
            if "import" not in text:
                continue
            if m := _FROM_LINE.match(text):
                spans[i] = [(m.start(2), m.end(3))]
            elif m := _IMPORT_LINE.match(text):
                spans[i] = [item.span(1) for item in _IMPORT_ITEM.finditer(text, m.end(1))]
        return spans
