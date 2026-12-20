"""Index .py files with the ast module.

A Python language server serves .py buffers; this index is only there so
that imports can be followed from Cython code.
"""

from __future__ import annotations

import ast
import re

from .model import Binding, ModuleIndex, Symbol, SyntaxIssue
from .textutil import blank_code, header_text

_BLOCKS = (
    ast.If,
    ast.Try,
    ast.With,
    ast.For,
    ast.While,
    *([ast.TryStar] if hasattr(ast, "TryStar") else []),
)


def index_python(path: str, text: str) -> ModuleIndex:
    code = blank_code(text)
    idx = ModuleIndex(path, "py", text, text.split("\n"), code, code.split("\n"))
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError) as e:
        idx.ok = False
        line = max((getattr(e, "lineno", 1) or 1) - 1, 0)
        col = max((getattr(e, "offset", 1) or 1) - 1, 0)
        idx.errors.append(SyntaxIssue(line, col, str(e)))
        return idx
    idx.doc = ast.get_docstring(tree)
    _Builder(idx).body(tree.body, None)
    return idx


def _dotted(e: ast.expr | None) -> str | None:
    if isinstance(e, ast.Name):
        return e.id
    if isinstance(e, ast.Attribute):
        base = _dotted(e.value)
        return f"{base}.{e.attr}" if base else None
    if isinstance(e, ast.Subscript):
        return _dotted(e.value)
    if isinstance(e, ast.Constant) and isinstance(e.value, str):
        return e.value
    return None


class _Builder:
    def __init__(self, idx: ModuleIndex) -> None:
        self.idx = idx
        self.path = idx.path

    def col(self, line: int, byte_col: int) -> int:
        """The code point column of an ast (UTF-8 byte) column."""
        text = self.idx.lines[line] if line < len(self.idx.lines) else ""
        return len(text.encode()[:byte_col].decode(errors="ignore"))

    def find(self, pattern: str, line: int, start: int) -> int | None:
        text = self.idx.code_lines[line] if line < len(self.idx.code_lines) else ""
        m = re.compile(pattern).search(text, start)
        return m.start(1) if m else None

    def make(
        self,
        name: str,
        kind: str,
        line: int,
        col: int,
        container: Symbol | None,
        end_line: int = -1,
        *,
        type_name: str | None = None,
        bases: list[str] | None = None,
        detail: str = "",
        doc: str | None = None,
        implicit: bool = False,
    ) -> Symbol:
        scope = container.qualname if container is not None else ()
        sym = Symbol(
            name,
            kind,
            self.path,
            line,
            col,
            end_line,
            scope=scope,
            detail=detail,
            type_name=type_name,
            bases=bases or [],
            doc=doc,
            implicit=implicit,
        )
        sym.detail = sym.detail or header_text(self.idx.lines, self.idx.code_lines, line)
        self.idx.defs[(line, col)] = sym
        return sym

    def put(self, sym: Symbol, container: Symbol | None) -> None:
        if container is not None:
            container.add(sym)
        else:
            self.idx.add(sym)

    def body(self, stmts: list[ast.stmt], container: Symbol | None) -> None:
        for node in stmts:
            self.stmt(node, container)

    def stmt(self, node: ast.stmt, container: Symbol | None) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self.definition(node, container)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            annotation = _dotted(node.annotation) if isinstance(node, ast.AnnAssign) else None
            members = container.members if container is not None else self.idx.symbols
            kind = "property" if container is not None else "variable"
            for n in (n for t in targets for n in ast.walk(t)):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id not in members:
                    line = n.lineno - 1
                    col = self.col(line, n.col_offset)
                    sym = self.make(n.id, kind, line, col, container, type_name=annotation)
                    self.put(sym, container)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                self.bind(alias, alias.asname or top, alias.name if alias.asname else top, 0, None)
        elif isinstance(node, ast.ImportFrom):
            module, level = node.module or "", node.level or 0
            for alias in node.names:
                if alias.name == "*":
                    self.idx.stars.append((module, level))
                else:
                    self.bind(alias, alias.asname or alias.name, module, level, alias.name)
        elif isinstance(node, _BLOCKS):
            for field in ("body", "orelse", "finalbody"):
                self.body(getattr(node, field, None) or [], container)
            for handler in getattr(node, "handlers", None) or []:
                self.body(handler.body, container)

    def definition(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
        container: Symbol | None,
    ) -> None:
        line = node.lineno - 1
        keyword = "class" if isinstance(node, ast.ClassDef) else "def"
        col = self.find(rf"\b{keyword}\s+({re.escape(node.name)})\b", line, 0)
        if col is None:
            col = self.col(line, node.col_offset)
        doc = ast.get_docstring(node)
        if isinstance(node, ast.ClassDef):
            bases = [b for b in map(_dotted, node.bases) if b]
            sym = self.make(
                node.name,
                "class",
                line,
                col,
                container,
                (node.end_lineno or node.lineno) - 1,
                bases=bases,
                doc=doc,
            )
            self.put(sym, container)
            self.idx.classes.append(sym)
            self.body(node.body, sym)
            return
        kind = "method" if container is not None and container.kind == "class" else "function"
        returns = _dotted(node.returns)
        sym = self.make(
            node.name,
            kind,
            line,
            col,
            container,
            (node.end_lineno or node.lineno) - 1,
            type_name=returns,
            doc=doc,
        )
        self.put(sym, container)
        self.parameters(sym, node.args)
        if kind == "method" and container is not None and node.args.args:
            self.self_attributes(node, node.args.args[0].arg, container)

    def parameters(self, func: Symbol, args: ast.arguments) -> None:
        for arg in (*args.posonlyargs, *args.args, args.vararg, *args.kwonlyargs, args.kwarg):
            if arg is None or arg.arg in func.params:
                continue
            line = arg.lineno - 1
            col = self.col(line, arg.col_offset)
            p = self.make(
                arg.arg,
                "parameter",
                line,
                col,
                None,
                type_name=_dotted(arg.annotation),
                detail=arg.arg,
            )
            p.local = True
            func.params[arg.arg] = p

    def self_attributes(self, func: ast.AST, self_name: str, cls: Symbol) -> None:
        """Attributes that methods assign as ``self.x = ...``."""
        for n in ast.walk(func):
            if isinstance(n, ast.Assign):
                targets = n.targets
            elif isinstance(n, ast.AnnAssign):
                targets = [n.target]
            else:
                continue
            for t in targets:
                if (
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == self_name
                    and t.attr not in cls.members
                ):
                    line = t.lineno - 1
                    col = self.find(rf"\.\s*({re.escape(t.attr)})\b", line, 0)
                    if col is None:
                        col = self.col(line, t.col_offset)
                    cls.add(self.make(t.attr, "property", line, col, cls, implicit=True))

    def bind(self, alias: ast.alias, name: str, module: str, level: int, attr: str | None) -> None:
        line = alias.lineno - 1
        start = self.col(line, alias.col_offset)
        pattern = rf"\bas\s+({re.escape(name)})\b" if alias.asname else rf"({re.escape(name)})\b"
        col = self.find(pattern, line, start)
        b = Binding(
            name, module, level, attr, line, start if col is None else col, False, self.path
        )
        self.idx.bindings[name] = b
        self.idx.defs[(b.line, b.col)] = b
