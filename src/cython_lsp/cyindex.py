"""Index .pyx, .pxd and .pxi files with Cython's own parser."""

from __future__ import annotations

import io
import re
import threading
from collections.abc import Iterable
from typing import Any

from Cython.Compiler import Errors
from Cython.Compiler import ExprNodes as E
from Cython.Compiler import Nodes as N
from Cython.Compiler.Main import CompilationOptions, Context
from Cython.Compiler.Parsing import p_module
from Cython.Compiler.Scanning import PyrexScanner, StringSourceDescriptor
from Cython.Compiler.Symtab import ModuleScope

from .model import Binding, ModuleIndex, Scope, Symbol, SyntaxIssue
from .textutil import blank_code, block_end, header_end, header_text, indent_of

# Cython's parse tree nodes get their attributes from keyword arguments, so a type
# checker cannot see them.
Node = Any
Pos = tuple[Any, int, int]  # source descriptor, 1-based line, column

# Every branch of a compile-time IF is indexed: the build's compile-time
# environment is unknown here.
_COMPILE_TIME_IF = re.compile(
    r"^([ \t]*)(?:(?:IF|ELIF)\b[^#\n]*|ELSE[ \t]*):(?=[ \t]*(?:#[^\n]*)?$)", re.M
)
# The parser would read included files in the middle of a parse, so include
# statements are taken out and followed by the project instead.
_INCLUDE = re.compile(r"""^([ \t]*)include[ \t]+(['"])(.+?)\2[^\n]*$""", re.M)
_DEF = re.compile(r"^[ \t]*DEF[ \t]+([^\W\d]\w*)[ \t]*=", re.M)
_MAX_RECOVERY = 60
# CConstDeclaratorNode is called CQualifierDeclaratorNode in newer Cython versions.
_DECLARATOR_WRAPPERS = tuple(
    getattr(N, name)
    for name in (
        "CPtrDeclaratorNode",
        "_CReferenceDeclaratorBaseNode",
        "CConstDeclaratorNode",
        "CQualifierDeclaratorNode",
    )
    if hasattr(N, name)
)


class CythonIndexer:
    def __init__(self) -> None:
        self.context = Context([], {}, cpp=True, language_level="3", options=CompilationOptions())
        self.lock = threading.Lock()  # the parser keeps global state

    def index(self, path: str, text: str, kind: str) -> ModuleIndex:
        code = blank_code(text)
        idx = ModuleIndex(path, kind, text, text.split("\n"), code, code.split("\n"))

        def take_include(m: re.Match[str]) -> str:
            line = text.count("\n", 0, m.start())
            col = m.start(3) - (text.rfind("\n", 0, m.start()) + 1)
            idx.includes.append((line, col, m.group(3)))
            return m.group(1) + "pass"

        source = _COMPILE_TIME_IF.sub(r"\1IF 1:", _INCLUDE.sub(take_include, text))
        tree = self._parse(path, source, kind == "pxd", idx.errors)
        if tree is None:
            idx.ok = False
        else:
            _Builder(idx).run(tree)
        return idx

    def _parse(self, path: str, source: str, pxd: bool, errors: list[SyntaxIssue]) -> Node | None:
        """Parse, blanking out the lines with syntax errors until that works."""
        lines = source.split("\n")
        done: set[int] = set()
        for _ in range(_MAX_RECOVERY):
            if not hasattr(Errors.threadlocal, "cython_errors_stack"):
                Errors.init_thread()  # Cython 3.0 leaves this to its compiler driver
            try:
                code = "\n".join(lines)
                with self.lock, Errors.local_errors(ignore=True):
                    scope = ModuleScope("m", parent_module=None, context=self.context)
                    # Errors quote their line from the source descriptor: from this
                    # text, not from a file on disk, which may differ or not exist.
                    scanner = PyrexScanner(
                        io.StringIO(code),
                        StringSourceDescriptor(path, code),
                        scope=scope,
                        context=self.context,
                        source_encoding="utf-8",
                    )
                    return p_module(scanner, pxd, "m")
            except Errors.CompileError as e:
                if not e.position:
                    return None
                message = str(getattr(e, "message_only", e))
                line = min(max(e.position[1] - 1, 0), len(lines) - 1)
                if not errors:
                    errors.append(SyntaxIssue(line, e.position[2], message))
                header = True
                if "indented block" in message or line in done or not lines[line].strip():
                    line = _previous_code_line(lines, line, done)
                    header = False
                if line is None:
                    return None
                lines[line] = _neutralize(lines, line, header)
                done.add(line)
            except Exception:
                return None
        return None


def _previous_code_line(lines: list[str], line: int, done: set[int]) -> int | None:
    return next((i for i in range(line - 1, -1, -1) if lines[i].strip() and i not in done), None)


def _neutralize(lines: list[str], line: int, header: bool) -> str:
    """A statement to put in place of ``lines[line]``: ``if 1:`` for the header
    of a block, so that its body stays valid, else ``pass``."""
    text = lines[line]
    indent = indent_of(text)
    if header and text.split("#", 1)[0].rstrip().endswith(":"):
        body = next((t for t in lines[line + 1 :] if t.strip()), "")
        if indent_of(body) > indent:
            return text[:indent] + "if 1:"
    return text[:indent] + "pass"


def _declared(d: Node) -> Node | None:
    while d is not None and not isinstance(d, N.CNameDeclaratorNode):
        d = getattr(d, "base", None)
    return d if d is not None and d.name else None


def _function_declarator(d: Node) -> Node | None:
    """The declarator of a function, but not of a function pointer."""
    while isinstance(d, _DECLARATOR_WRAPPERS):
        d = d.base
    if not isinstance(d, N.CFuncDeclaratorNode):
        return None
    base = d.base.base if isinstance(d.base, N.CArrayDeclaratorNode) else d.base  # f[T](...)
    return d if isinstance(base, N.CNameDeclaratorNode) else None


def _any_function_declarator(d: Node) -> Node | None:
    while d is not None and not isinstance(d, N.CFuncDeclaratorNode):
        d = getattr(d, "base", None)
    return d


def _type_name(bt: Node) -> str | None:
    while bt is not None:
        if isinstance(bt, N.CSimpleBaseTypeNode):
            return ".".join([*(bt.module_path or ()), bt.name]) if bt.name else None
        if isinstance(bt, N.CNestedBaseTypeNode):
            base = _type_name(bt.base_type)
            return f"{base}.{bt.name}" if base else None
        if isinstance(bt, N.MemoryViewSliceTypeNode):
            return None
        bt = (
            bt.base_type_node
            if isinstance(bt, N.TemplatedTypeNode)
            else getattr(bt, "base_type", None)
        )
    return None


def _expr_name(e: Node) -> str | None:
    if isinstance(e, E.NameNode):
        return e.name
    if isinstance(e, E.AttributeNode):
        base = _expr_name(e.obj)
        return f"{base}.{e.attribute}" if base else None
    if isinstance(e, E.IndexNode):
        return _expr_name(e.base)
    return None


def _annotation_name(ann: Node) -> str | None:
    return None if ann is None else _expr_name(getattr(ann, "expr", ann))


def _base_names(e: Node) -> list[str]:
    if e is None:
        return []
    items = e.args if isinstance(e, (E.TupleNode, E.ListNode)) else [e]
    return [n for n in map(_expr_name, items) if n]


class _Builder:
    def __init__(self, idx: ModuleIndex) -> None:
        self.idx = idx
        self.path = idx.path
        self.lines = idx.lines
        self.code = idx.code_lines
        self.extern: str | None = None

    def run(self, tree: Node) -> None:
        self.idx.doc = getattr(tree, "doc", None)
        for m in _DEF.finditer(self.idx.code):
            line, col = self.idx.position(m.start(1))
            detail = header_text(self.lines, self.code, line)
            sym = Symbol(m.group(1), "constant", self.path, line, col, detail=detail)
            self.idx.defs[(line, col)] = sym
            self.idx.add(sym)
        self.visit(tree.body, None, None)

    def locate(self, pos: Pos, name: str, keyword: bool = False) -> tuple[int, int]:
        """Where ``name`` is written, at or after the node position ``pos``."""
        line, col = pos[1] - 1, pos[2]
        if not 0 <= line < len(self.code):
            return max(line, 0), max(col, 0)
        name = re.escape(name)
        patterns = [re.compile(rf"(?<!\w)({name})(?!\w)")]
        if keyword:  # a decorated def or class starts at its first decorator
            patterns.insert(0, re.compile(rf"\b(?:def|class|cppclass)\s+({name})(?!\w)"))
        for pat in patterns:
            for i in range(line, min(len(self.code), line + 40)):
                m = pat.search(self.code[i], col if i == line else 0)
                if m:
                    return i, m.start(1)
        return line, col

    def make(
        self,
        name: str,
        kind: str,
        pos: Pos,
        container: Symbol | None,
        keyword: bool = False,
        *,
        type_name: str | None = None,
        bases: list[str] | None = None,
        detail: str = "",
        doc: str | None = None,
        declaration: bool = False,
        local: bool = False,
        implicit: bool = False,
    ) -> Symbol:
        line, col = self.locate(pos, name, keyword)
        scope = container.qualname if container is not None else ()
        sym = Symbol(
            name,
            kind,
            self.path,
            line,
            col,
            scope=scope,
            detail=detail,
            type_name=type_name,
            bases=bases or [],
            doc=doc,
            declaration=declaration,
            local=local,
            implicit=implicit,
            origin=self.extern,
        )
        sym.detail = sym.detail or header_text(self.lines, self.code, line)
        self.idx.defs[(line, col)] = sym
        return sym

    def put(
        self, sym: Symbol, container: Symbol | None, func: Scope | None, listed: bool = True
    ) -> None:
        if func is not None:
            sym.local = True
            if sym.name not in func.globals:
                func.locals.setdefault(sym.name, sym)
        elif container is not None:
            container.add(sym, listed)
        else:
            self.idx.add(sym, listed)

    def exists(self, name: str, container: Symbol | None, func: Scope | None) -> bool:
        if func is not None:
            return name in func.locals or name in func.params
        if container is not None:
            return name in container.members
        return name in self.idx.symbols

    def declare(
        self,
        name: str,
        pos: Pos,
        container: Symbol | None,
        func: Scope | None,
        type_name: str | None = None,
    ) -> None:
        """A variable, or an attribute when declared in a class body."""
        if not self.exists(name, container, func):
            kind = "property" if container is not None and func is None else "variable"
            self.put(self.make(name, kind, pos, container, type_name=type_name), container, func)

    def visit(self, node: Node, container: Symbol | None, func: Scope | None) -> None:
        if node is None:
            return
        if isinstance(node, list):
            for n in node:
                self.visit(n, container, func)
        elif isinstance(node, N.CDefExternNode):
            saved, self.extern = self.extern, node.include_file or "*"
            self.visit(node.body, container, func)
            self.extern = saved
        elif isinstance(node, N.CClassDefNode):
            self.klass(node, node.class_name, _base_names(node.bases), container, func)
        elif isinstance(node, N.PyClassDefNode):
            bases = getattr(node, "orig_bases", None) or getattr(node, "bases", None)
            self.klass(node, node.name, _base_names(bases), container, func)
        elif isinstance(node, N.CppClassNode):
            self.cppclass(node, container, func)
        elif isinstance(node, N.CStructOrUnionDefNode):
            sym = self.make(node.name, node.kind, node.pos, container)
            sym.end_line = block_end(self.code, sym.line)
            self.put(sym, container, func)
            self.visit(node.attributes, sym, None)
        elif isinstance(node, N.CEnumDefNode):
            self.enum(node, container, func)
        elif isinstance(node, N.FusedTypeNode):
            sym = self.make(node.name, "fused", node.pos, container)
            sym.end_line = block_end(self.code, sym.line)
            self.put(sym, container, func)
        elif isinstance(node, N.CTypeDefNode):
            self.typedef(node, container, func)
        elif isinstance(node, N.CFuncDefNode):
            self.function(node, container, func, cdef=True)
        elif isinstance(node, N.DefNode):
            self.function(node, container, func, cdef=False)
        elif isinstance(node, N.PropertyNode):
            sym = self.make(node.name, "property", node.pos, container, doc=node.doc)
            sym.end_line = block_end(self.code, sym.line)
            self.put(sym, container, func)
            self.visit(node.body, sym, None)
        elif isinstance(node, N.CVarDefNode):
            self.cvar(node, container, func)
        elif isinstance(node, N.FromCImportStatNode):
            module, level = node.module_name or "", node.relative_level or 0
            for pos, name, as_name, *_ in node.imported_names or ():
                if name == "*":
                    self.idx.stars.append((module, level))
                else:
                    self.bind(as_name or name, module, level, name, pos, True, func)
        elif isinstance(node, N.CImportStatNode):
            if node.as_name:
                self.bind(node.as_name, node.module_name, 0, None, node.pos, True, func)
            else:
                top = node.module_name.split(".")[0]
                self.bind(top, top, 0, None, node.pos, True, func)
        elif isinstance(node, N.FromImportStatNode):
            module = node.module.module_name.value
            level = node.module.level or 0
            for name, target in node.items:
                if name == "*":
                    self.idx.stars.append((module, level))
                elif isinstance(target, E.NameNode):
                    self.bind(target.name, module, level, name, target.pos, False, func)
        elif isinstance(node, (N.SingleAssignmentNode, N.CascadedAssignmentNode)):
            self.assign(node, container, func)
        elif isinstance(node, N.InPlaceAssignmentNode):
            self.targets(node.lhs, container, func)
            self.expressions(node.rhs, container, func)
        elif isinstance(node, N.GlobalNode):
            if func is not None:
                func.globals.update(node.names)
        elif isinstance(node, (N.ForInStatNode, N.AsyncForStatNode, N.ForFromStatNode)):
            self.targets(node.target, container, func)
            self.expressions(getattr(node, "iterator", None), container, func)
            self.visit(node.body, container, func)
            self.visit(node.else_clause, container, func)
        elif isinstance(node, (N.WithStatNode, N.ExceptClauseNode)):
            if node.target is not None:
                self.targets(node.target, container, func)
            self.visit(node.body, container, func)
        elif (
            isinstance(node, N.ExprStatNode) and getattr(node.expr, "annotation", None) is not None
        ):
            e = node.expr
            if isinstance(e, E.NameNode):
                self.declare(e.name, e.pos, container, func, _annotation_name(e.annotation))
        elif isinstance(node, E.ExprNode):
            self.expressions(node, container, func)
        else:
            for attr in node.child_attrs:
                self.visit(getattr(node, attr, None), container, func)

    def klass(
        self,
        node: Node,
        name: str,
        bases: list[str],
        container: Symbol | None,
        func: Scope | None,
    ) -> None:
        sym = self.make(name, "class", node.pos, container, keyword=True, bases=bases, doc=node.doc)
        sym.end_line = block_end(self.code, sym.line)
        self.put(sym, container, func)
        self.idx.classes.append(sym)
        self.visit(node.body, sym, None)

    def cppclass(self, node: Node, container: Symbol | None, func: Scope | None) -> None:
        sym = self.make(node.name, "class", node.pos, container, keyword=True)
        sym.bases = [t for t in map(_type_name, node.base_classes or ()) if t]
        sym.end_line = block_end(self.code, sym.line)
        self.put(sym, container, func)
        self.idx.classes.append(sym)
        bracket = self.code[sym.line].find("[", sym.col + len(sym.name))
        for template in node.templates or ():
            name = template[0] if isinstance(template, tuple) else template
            if name:
                pos = (None, sym.line + 1, max(bracket, 0))
                sym.add(self.make(name, "template", pos, sym), listed=False)
        self.visit(node.attributes, sym, None)

    def enum(self, node: Node, container: Symbol | None, func: Scope | None) -> None:
        sym = None
        if node.name:
            sym = self.make(node.name, "enum", node.pos, container)
            sym.end_line = block_end(self.code, sym.line)
            self.put(sym, container, func)
        for item in node.items or ():
            member = self.make(item.name, "enummember", item.pos, sym or container)
            if sym is None:
                self.put(member, container, func)
                continue
            sym.add(member)
            if getattr(node, "scoped", False):
                continue
            # The members of a C enum are names of the enclosing scope too.
            if func is not None:
                func.locals.setdefault(member.name, member)
            elif container is not None:
                container.members.setdefault(member.name, []).append(member)
            else:
                self.idx.add(member, listed=False)

    def typedef(self, node: Node, container: Symbol | None, func: Scope | None) -> None:
        d = _declared(node.declarator)
        if d is None:
            return
        signature = _any_function_declarator(node.declarator)
        alias = None if signature else _type_name(node.base_type)
        sym = self.make(d.name, "typedef", d.pos, container, type_name=alias)
        if signature is not None:
            sym.params = self.parameters(signature.args, typed_only=True)
        self.put(sym, container, func)

    def cvar(self, node: Node, container: Symbol | None, func: Scope | None) -> None:
        type_name = _type_name(node.base_type)
        for decl in node.declarators:
            d = _declared(decl)
            if d is None:
                continue
            signature = _function_declarator(decl)
            if signature is not None:
                self.prototype(d, signature, type_name, container, func)
                continue
            pointer = _any_function_declarator(decl)
            if pointer is not None:
                self.parameters(pointer.args, typed_only=True)
            self.declare(d.name, d.pos, container, func, type_name)
            self.expressions(getattr(decl, "default", None), container, func)

    def prototype(
        self,
        d: Node,
        signature: Node,
        type_name: str | None,
        container: Symbol | None,
        func: Scope | None,
    ) -> None:
        method = container is not None and container.kind == "class"
        kind = "method" if method else "function"
        sym = self.make(d.name, kind, d.pos, container, type_name=type_name, declaration=True)
        sym.end_line = header_end(self.code, sym.line)
        # In an extern block a lone name in a signature is the type of an unnamed argument.
        extern = self.extern is not None
        self_type = container.name if method and not extern else None
        sym.params = self.parameters(signature.args, typed_only=extern, self_type=self_type)
        if isinstance(signature.base, N.CArrayDeclaratorNode):
            dim = signature.base.dimension
            scope = Scope(sym.line, sym.end_line, transparent=True)
            for n in dim.args if isinstance(dim, E.TupleNode) else [dim]:
                if isinstance(n, E.NameNode):
                    scope.locals[n.name] = self.make(n.name, "template", n.pos, None, local=True)
            self.idx.scopes.append(scope)
        self.put(sym, container, func)

    def function(
        self, node: Node, container: Symbol | None, outer: Scope | None, cdef: bool
    ) -> None:
        if cdef:
            d = _declared(node.declarator)
            if d is None:
                return
            name, pos, keyword = d.name, d.pos, False
            signature = _any_function_declarator(node.declarator)
            args = list(signature.args) if signature is not None else []
            returns = _type_name(node.base_type)
        else:
            name, pos, keyword = node.name, node.pos, True
            args = list(node.args or ())
            returns = _annotation_name(node.return_type_annotation)
        # The methods of an old-style "property x:" block belong to its class.
        cls = (
            container.parent
            if container is not None and container.kind == "property"
            else container
        )
        in_class = outer is None and cls is not None and cls.kind == "class"
        sym = self.make(
            name,
            "method" if in_class else "function",
            pos,
            container,
            keyword=keyword,
            type_name=returns,
            doc=node.doc,
        )
        sym.end_line = block_end(self.code, sym.line)
        self.put(sym, container, outer)

        scope = Scope(sym.line, sym.end_line, parent=outer)
        scope.cls = cls if in_class else (outer.cls if outer else None)
        scope.self_name = outer.self_name if outer else None
        decorators = {_expr_name(dn.decorator) for dn in node.decorators or ()}
        method = in_class and "staticmethod" not in decorators
        stars = [getattr(node, "star_arg", None), getattr(node, "starstar_arg", None)]
        args += [s for s in stars if isinstance(s, N.PyArgDeclNode)]
        self_type = cls.name if method and cls is not None else None
        sym.params = scope.params = self.parameters(args, self_type=self_type)
        for prefix, star in zip(("*", "**"), stars, strict=True):
            if isinstance(star, N.PyArgDeclNode) and star.name in sym.params:
                sym.params[star.name].detail = prefix + star.name
        if method and scope.params:
            scope.self_name = next(iter(scope.params))
        self.idx.scopes.append(scope)
        self.visit(node.body, None, scope)

    def parameters(
        self, args: Iterable[Node], typed_only: bool = False, self_type: str | None = None
    ) -> dict[str, Symbol]:
        params: dict[str, Symbol] = {}
        for a in args:
            if (found := self.argument(a, typed_only)) is None or found[0] in params:
                continue
            name, pos, type_name = found
            if self_type and not params:
                type_name = type_name or self_type
            detail = f"{type_name} {name}" if type_name else name
            p = self.make(name, "parameter", pos, None, type_name=type_name, detail=detail)
            p.local = True
            params[name] = p
        return params

    def argument(self, a: Node, typed_only: bool) -> tuple[str, Pos, str | None] | None:
        if isinstance(a, N.PyArgDeclNode):
            return (a.name, a.pos, None) if a.name else None
        d = _declared(a.declarator)
        bt = a.base_type
        if d is not None:
            untyped = isinstance(bt, N.CSimpleBaseTypeNode) and not bt.name
            type_name = None if untyped else _type_name(bt)
            return d.name, d.pos, type_name or _annotation_name(getattr(a, "annotation", None))
        # Cython parses the x of "def f(x)" as a type without a declarator.
        if (
            not typed_only
            and isinstance(bt, N.CSimpleBaseTypeNode)
            and bt.name
            and not bt.is_basic_c_type
            and not bt.module_path
        ):
            return bt.name, bt.pos, None
        return None

    def assign(self, node: Node, container: Symbol | None, func: Scope | None) -> None:
        lhs_list = node.lhs_list if isinstance(node, N.CascadedAssignmentNode) else [node.lhs]
        rhs = node.rhs
        self.expressions(rhs, container, func)
        if isinstance(rhs, E.ImportNode):  # import a.b [as c]
            module = rhs.module_name.value
            top = module.split(".")[0]
            for lhs in lhs_list:
                if isinstance(lhs, E.NameNode):
                    bound = top if lhs.name == top else module
                    self.bind(lhs.name, bound, rhs.level or 0, None, lhs.pos, False, func)
            return
        for lhs in lhs_list:
            if isinstance(lhs, E.NameNode):
                annotation = _annotation_name(getattr(lhs, "annotation", None))
                self.declare(lhs.name, lhs.pos, container, func, annotation)
            elif isinstance(lhs, (E.TupleNode, E.ListNode)):
                self.targets(lhs, container, func)
            elif (
                isinstance(lhs, E.AttributeNode)
                and func is not None
                and func.cls is not None
                and isinstance(lhs.obj, E.NameNode)
                and lhs.obj.name == func.self_name
                and lhs.attribute not in func.cls.members
            ):
                sym = self.make(lhs.attribute, "property", lhs.pos, func.cls, implicit=True)
                func.cls.add(sym)

    def expressions(self, node: Node, container: Symbol | None, func: Scope | None) -> None:
        """Bind the names that expressions introduce: comprehension targets,
        lambda parameters and assignment expressions."""
        stack = [node]
        while stack:
            e = stack.pop()
            if e is None:
                continue
            if isinstance(e, list):
                stack.extend(e)
            elif isinstance(e, (E.ComprehensionNode, E.GeneratorExpressionNode)):
                if getattr(e, "loop", None) is not None:
                    self.visit(e.loop, container, self.inner_scope(e.pos, func))
            elif isinstance(e, E.LambdaNode):
                scope = self.inner_scope(e.pos, func)
                stars = [getattr(e, "star_arg", None), getattr(e, "starstar_arg", None)]
                args = [*(getattr(e, "args", None) or ()), *(s for s in stars if s is not None)]
                scope.params = self.parameters(args)
                stack.append(getattr(e, "result_expr", None))
            elif hasattr(e, "child_attrs"):
                if isinstance(e, E.AssignmentExpressionNode):
                    self.targets(e.assignment.lhs, container, func)
                stack.extend(getattr(e, attr, None) for attr in e.child_attrs)

    def inner_scope(self, pos: Pos, func: Scope | None) -> Scope:
        """A scope for a comprehension or lambda: the brackets around it, or
        else the rest of its statement."""
        line = min(max(pos[1] - 1, 0), len(self.code) - 1)
        offset = self.idx.offset(line, pos[2]) + 1
        bracket = self.idx.enclosing_bracket(offset) if offset < len(self.idx.code) else None
        if bracket is None:
            start, end = line, header_end(self.code, line)
        else:
            start, end = self.idx.position(bracket[1])[0], self.idx.position(bracket[2])[0]
        scope = Scope(min(start, line), max(end, line), parent=func, transparent=True)
        if func is not None:
            scope.cls, scope.self_name = func.cls, func.self_name
        self.idx.scopes.append(scope)
        return scope

    def targets(self, t: Node, container: Symbol | None, func: Scope | None) -> None:
        if isinstance(t, E.NameNode):
            self.declare(t.name, t.pos, container, func)
        elif isinstance(t, (E.TupleNode, E.ListNode)):
            for a in t.args:
                self.targets(a, container, func)
        elif isinstance(t, E.StarredUnpackingNode):
            self.targets(t.target, container, func)

    def bind(
        self,
        name: str,
        module: str,
        level: int,
        attr: str | None,
        pos: Pos,
        cimport: bool,
        func: Scope | None,
    ) -> None:
        line, col = self.locate(pos, name)
        b = Binding(name, module, level, attr, line, col, cimport, self.path)
        (func.bindings if func is not None else self.idx.bindings)[name] = b
        self.idx.defs[(line, col)] = b
