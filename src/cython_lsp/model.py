"""What the indexers extract from a source file."""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

CLASS_LIKE = frozenset({"class", "struct", "union", "enum"})


@dataclass(eq=False)
class Symbol:
    """A declared name.

    ``kind`` is one of class, struct, union, enum, enummember, function, method,
    property, variable, parameter, typedef, fused, template, constant, module
    or import. Lines and columns are 0-based and count code points.
    """

    name: str
    kind: str
    path: str
    line: int
    col: int
    end_line: int = -1
    scope: tuple[str, ...] = ()  # names of the enclosing classes and structs
    detail: str = ""  # the declaration's source text
    type_name: str | None = None  # declared type, or what a function returns
    bases: list[str] = field(default_factory=list)
    members: dict[str, list[Symbol]] = field(default_factory=dict)
    params: dict[str, Symbol] = field(default_factory=dict)
    children: list[Symbol] = field(default_factory=list)
    doc: str | None = None
    declaration: bool = False  # a prototype, without a body
    local: bool = False  # not visible outside its function or file
    implicit: bool = False  # an attribute only assigned as self.x = ...
    origin: str | None = None  # the header of its cdef extern block
    parent: Symbol | None = None

    def __post_init__(self) -> None:
        self.end_line = max(self.end_line, self.line)

    @property
    def qualname(self) -> tuple[str, ...]:
        return (*self.scope, self.name)

    def add(self, member: Symbol, listed: bool = True) -> None:
        member.parent = self
        self.members.setdefault(member.name, []).append(member)
        if listed:
            self.children.append(member)


@dataclass(eq=False)
class Binding:
    """A name bound by an import or cimport."""

    name: str
    module: str  # without its leading dots
    level: int  # the number of leading dots
    attr: str | None  # the imported name, or None when the module itself is bound
    line: int
    col: int
    cimport: bool
    path: str


@dataclass(eq=False)
class Scope:
    """The names of a function body, comprehension or lambda."""

    start: int
    end: int
    params: dict[str, Symbol] = field(default_factory=dict)
    locals: dict[str, Symbol] = field(default_factory=dict)
    bindings: dict[str, Binding] = field(default_factory=dict)
    globals: set[str] = field(default_factory=set)
    cls: Symbol | None = None
    self_name: str | None = None
    parent: Scope | None = None
    transparent: bool = False  # sees the names of an enclosing class body

    def in_function(self) -> bool:
        s: Scope | None = self
        while s is not None and s.transparent:
            s = s.parent
        return s is not None


@dataclass
class SyntaxIssue:
    line: int
    col: int
    message: str


@dataclass(eq=False)
class ModuleIndex:
    path: str
    kind: str  # pyx, pxd, pxi or py
    text: str
    lines: list[str]
    code: str  # text with strings and comments blanked out
    code_lines: list[str]
    symbols: dict[str, list[Symbol]] = field(default_factory=dict)
    children: list[Symbol] = field(default_factory=list)
    bindings: dict[str, Binding] = field(default_factory=dict)
    stars: list[tuple[str, int]] = field(default_factory=list)
    includes: list[tuple[int, int, str]] = field(default_factory=list)
    scopes: list[Scope] = field(default_factory=list)
    classes: list[Symbol] = field(default_factory=list)
    defs: dict[tuple[int, int], Symbol | Binding] = field(default_factory=dict)
    errors: list[SyntaxIssue] = field(default_factory=list)
    ok: bool = True
    doc: str | None = None
    _line_starts: list[int] = field(default_factory=list)
    _line_scope: list[Scope | None] | None = None
    _line_class: list[Symbol | None] | None = None
    _brackets: tuple[list[int], list[int], list[int], str] | None = None

    def add(self, sym: Symbol, listed: bool = True) -> None:
        self.symbols.setdefault(sym.name, []).append(sym)
        if listed:
            self.children.append(sym)

    def position(self, offset: int) -> tuple[int, int]:
        starts = self._starts()
        line = bisect.bisect_right(starts, offset) - 1
        return line, offset - starts[line]

    def offset(self, line: int, col: int) -> int:
        return self._starts()[line] + col

    def _starts(self) -> list[int]:
        if not self._line_starts:
            pos = 0
            for line in self.lines:
                self._line_starts.append(pos)
                pos += len(line) + 1
        return self._line_starts

    def enclosing_bracket(self, offset: int) -> tuple[str, int, int] | None:
        """The innermost bracket around ``offset``: its kind, start and end."""
        if self._brackets is None:
            opens: list[int] = []
            closes: list[int] = []
            parents: list[int] = []
            kinds: list[str] = []
            stack: list[int] = []
            for m in re.finditer(r"[(\[{}\])]", self.code):
                if m.group() in "([{":
                    parents.append(stack[-1] if stack else -1)
                    stack.append(len(opens))
                    opens.append(m.start())
                    closes.append(len(self.code))
                    kinds.append(m.group())
                elif stack:
                    closes[stack.pop()] = m.start()
            self._brackets = (opens, closes, parents, "".join(kinds))
        opens, closes, parents, kinds = self._brackets
        i = bisect.bisect_left(opens, offset) - 1
        while i >= 0 and closes[i] < offset:
            i = parents[i]
        return (kinds[i], opens[i], closes[i]) if i >= 0 else None

    def scope_at(self, line: int) -> Scope | None:
        if self._line_scope is None:
            self._line_scope = [None] * len(self.lines)
            for s in sorted(self.scopes, key=lambda s: (s.start, -s.end)):
                for i in range(max(s.start, 0), min(s.end + 1, len(self.lines))):
                    self._line_scope[i] = s
        return self._line_scope[line] if 0 <= line < len(self.lines) else None

    def class_at(self, line: int) -> Symbol | None:
        if self._line_class is None:
            self._line_class = [None] * len(self.lines)
            for c in sorted(self.classes, key=lambda c: (c.line, -c.end_line)):
                for i in range(max(c.line, 0), min(c.end_line + 1, len(self.lines))):
                    self._line_class[i] = c
        return self._line_class[line] if 0 <= line < len(self.lines) else None

    def walk(self) -> Iterator[Symbol]:
        """Every symbol of the module and its members, but no locals."""
        stack = list(self.children)
        while stack:
            sym = stack.pop()
            yield sym
            stack.extend(sym.children)
