"""A language server for Cython."""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import threading
from collections.abc import Sequence

from lsprotocol import types as T
from pygls.lsp.server import LanguageServer
from pygls.uris import from_fs_path, to_fs_path

from . import __version__
from .analysis import KIND_LABEL, TOKEN_MODIFIERS, TOKEN_TYPES, Analyzer, FileRef, ModuleRef, Target
from .lint import LintIssue, lint
from .model import ModuleIndex, Symbol
from .project import CYTHON_EXTS, Project, norm

log = logging.getLogger("cython_lsp")

SYMBOL_KIND = {
    "class": T.SymbolKind.Class,
    "struct": T.SymbolKind.Struct,
    "union": T.SymbolKind.Struct,
    "enum": T.SymbolKind.Enum,
    "enummember": T.SymbolKind.EnumMember,
    "function": T.SymbolKind.Function,
    "method": T.SymbolKind.Method,
    "property": T.SymbolKind.Field,
    "typedef": T.SymbolKind.TypeParameter,
    "fused": T.SymbolKind.TypeParameter,
    "template": T.SymbolKind.TypeParameter,
    "constant": T.SymbolKind.Constant,
    "module": T.SymbolKind.Module,
}
COMPLETION_KIND = {
    "class": T.CompletionItemKind.Class,
    "struct": T.CompletionItemKind.Struct,
    "union": T.CompletionItemKind.Struct,
    "enum": T.CompletionItemKind.Enum,
    "enummember": T.CompletionItemKind.EnumMember,
    "function": T.CompletionItemKind.Function,
    "method": T.CompletionItemKind.Method,
    "property": T.CompletionItemKind.Field,
    "variable": T.CompletionItemKind.Variable,
    "parameter": T.CompletionItemKind.Variable,
    "typedef": T.CompletionItemKind.TypeParameter,
    "fused": T.CompletionItemKind.TypeParameter,
    "template": T.CompletionItemKind.TypeParameter,
    "constant": T.CompletionItemKind.Constant,
    "module": T.CompletionItemKind.Module,
    "keyword": T.CompletionItemKind.Keyword,
}
DIAGNOSTICS_DELAY = {"open": 0.05, "change": 0.4, "save": 0.05}


class CythonServer(LanguageServer):
    def __init__(self) -> None:
        super().__init__("cython-lsp", __version__)
        self.project: Project | None = None
        self.analyzer: Analyzer | None = None
        self.lint_enabled = False
        self._timers: dict[str, threading.Timer] = {}
        self._lint: dict[str, list[LintIssue]] = {}
        self._lint_due: set[str] = set()

    def lines_of(self, path: str) -> list[str]:
        idx = self.project.index(path, fresh=True) if self.project else None
        if idx is not None:
            return idx.lines
        try:
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                return f.read().split("\n")
        except OSError:
            return []

    def to_client(self, lines: Sequence[str], line: int, col: int) -> T.Position:
        if not 0 <= line < len(lines):
            return T.Position(line=max(line, 0), character=0)
        codec = self.workspace.position_codec
        return codec.position_to_client_units(list(lines), T.Position(line=line, character=col))

    def span(self, lines: Sequence[str], line: int, col: int, length: int) -> T.Range:
        return T.Range(
            start=self.to_client(lines, line, col), end=self.to_client(lines, line, col + length)
        )

    def from_client(self, idx: ModuleIndex, pos: T.Position) -> tuple[int, int]:
        p = self.workspace.position_codec.position_from_client_units(idx.lines, pos)
        return p.line, p.character

    def location(self, t: Target, mode: str) -> T.Location | None:
        if isinstance(t, Symbol):
            span = self.span(self.lines_of(t.path), t.line, t.col, len(t.name))
            return T.Location(uri=from_fs_path(t.path), range=span)
        if isinstance(t, ModuleRef) and t.files is not None:
            path = t.files.preferred(declaration=mode == "decl")
            if path is None and t.files.package:
                init = os.path.join(t.files.package, "__init__.py")
                path = init if os.path.isfile(init) else None
        elif isinstance(t, FileRef):
            path = t.path
        else:
            path = None
        if path is None:
            return None
        start = T.Position(line=0, character=0)
        return T.Location(uri=from_fs_path(path), range=T.Range(start=start, end=start))

    def document(self, uri: str) -> tuple[str | None, ModuleIndex | None]:
        """The path and index of an open document.

        The index is the newest one, so that positions match the buffer even
        while it does not parse.
        """
        path = to_fs_path(uri)
        if not path or not path.endswith(CYTHON_EXTS) or self.project is None:
            return None, None
        path = norm(path)
        if uri in self.workspace.text_documents:
            doc = self.workspace.get_text_document(uri)
            self.project.set_open(path, doc.version or 0, doc.source)
        return path, self.project.index(path, fresh=True)

    def ready(self, uri: str) -> tuple[ModuleIndex, Analyzer] | None:
        """The index of an open document, and the analyzer once initialized."""
        _, idx = self.document(uri)
        if idx is None or self.analyzer is None:
            return None
        return idx, self.analyzer

    def schedule_diagnostics(self, uri: str, delay: float, lint: bool = False) -> None:
        """Publish diagnostics after ``delay``; with ``lint``, run cython-lint first,
        on the file as saved."""
        if lint and self.lint_enabled:
            self._lint_due.add(uri)
        if (old := self._timers.pop(uri, None)) is not None:
            old.cancel()
        timer = threading.Timer(delay, self.publish_diagnostics, (uri,))
        timer.daemon = True
        self._timers[uri] = timer
        timer.start()

    def publish_diagnostics(self, uri: str) -> None:
        if uri not in self.workspace.text_documents:  # closed meanwhile
            return
        try:
            path, idx = self.document(uri)
        except Exception:
            log.exception("diagnostics failed")
            return
        if path is None or idx is None:
            return
        if uri in self._lint_due:
            self._lint_due.discard(uri)
            self._lint[uri] = lint(path)
        diagnostics = []
        for e in idx.errors:
            line = min(e.line, len(idx.lines) - 1)
            col = min(e.col, len(idx.lines[line]))
            word = re.match(r"\w+", idx.lines[line][col:])
            diagnostics.append(
                T.Diagnostic(
                    range=self.span(idx.lines, line, col, word.end() if word else 1),
                    message=e.message,
                    severity=T.DiagnosticSeverity.Error,
                    source="cython",
                )
            )
        for issue in self._lint.get(uri, ()):
            diagnostics.append(self._lint_diagnostic(idx, issue))
        self.text_document_publish_diagnostics(
            T.PublishDiagnosticsParams(uri=uri, diagnostics=diagnostics)
        )

    def _lint_diagnostic(self, idx: ModuleIndex, issue: LintIssue) -> T.Diagnostic:
        line = min(issue.line, len(idx.lines) - 1)
        text = idx.lines[line]
        col = min(issue.col, len(text))
        word = re.match(r"\w+", text[col:])
        length = len(text) - col if issue.code == "E501" or not word else word.end()
        return T.Diagnostic(
            range=self.span(idx.lines, line, col, max(length, 1)),
            message=issue.message,
            severity=T.DiagnosticSeverity.Warning,
            code=issue.code,
            source="cython-lint",
            tags=[T.DiagnosticTag.Unnecessary] if issue.unused else None,
        )


server = CythonServer()


@server.feature(T.INITIALIZE)
def initialize(ls: CythonServer, params: T.InitializeParams) -> None:
    root = None
    if params.workspace_folders:
        root = to_fs_path(params.workspace_folders[0].uri)
    elif params.root_uri:
        root = to_fs_path(params.root_uri)
    elif params.root_path:
        root = params.root_path
    options = (
        params.initialization_options if isinstance(params.initialization_options, dict) else {}
    )
    ls.project = Project(root, options.get("extraPaths") or (), options.get("python"))
    ls.lint_enabled = options.get("lint") is True
    ls.analyzer = Analyzer(ls.project)
    log.info("root %s, search paths %s", root, ls.project.search_paths)


@server.feature(T.INITIALIZED)
def initialized(ls: CythonServer, params: T.InitializedParams) -> None:
    project = ls.project
    if project is None:
        return

    def scan() -> None:
        try:
            project.scan_workspace()
        except Exception:
            log.exception("workspace scan failed")

    threading.Thread(target=scan, name="cython-lsp-scan", daemon=True).start()


@server.feature(T.TEXT_DOCUMENT_DID_OPEN)
def did_open(ls: CythonServer, params: T.DidOpenTextDocumentParams) -> None:
    ls.schedule_diagnostics(params.text_document.uri, DIAGNOSTICS_DELAY["open"], lint=True)


@server.feature(T.TEXT_DOCUMENT_DID_CHANGE)
def did_change(ls: CythonServer, params: T.DidChangeTextDocumentParams) -> None:
    ls.schedule_diagnostics(params.text_document.uri, DIAGNOSTICS_DELAY["change"])


@server.feature(T.TEXT_DOCUMENT_DID_SAVE)
def did_save(ls: CythonServer, params: T.DidSaveTextDocumentParams) -> None:
    ls.schedule_diagnostics(params.text_document.uri, DIAGNOSTICS_DELAY["save"], lint=True)


@server.feature(T.TEXT_DOCUMENT_DID_CLOSE)
def did_close(ls: CythonServer, params: T.DidCloseTextDocumentParams) -> None:
    uri = params.text_document.uri
    if (path := to_fs_path(uri)) and ls.project is not None:
        ls.project.set_closed(path)
    if (timer := ls._timers.pop(uri, None)) is not None:
        timer.cancel()
    ls._lint.pop(uri, None)
    ls._lint_due.discard(uri)
    ls.text_document_publish_diagnostics(T.PublishDiagnosticsParams(uri=uri, diagnostics=[]))


def _goto(
    ls: CythonServer, params: T.DefinitionParams | T.DeclarationParams, mode: str
) -> list[T.Location] | None:
    if (ready := ls.ready(params.text_document.uri)) is None:
        return None
    idx, analyzer = ready
    line, col = ls.from_client(idx, params.position)
    locations = [ls.location(t, mode) for t in analyzer.definition(idx, line, col, mode)]
    return [loc for loc in locations if loc is not None] or None


@server.feature(T.TEXT_DOCUMENT_DEFINITION)
@server.thread()
def definition(ls: CythonServer, params: T.DefinitionParams) -> list[T.Location] | None:
    return _goto(ls, params, "impl")


@server.feature(T.TEXT_DOCUMENT_DECLARATION)
@server.thread()
def declaration(ls: CythonServer, params: T.DeclarationParams) -> list[T.Location] | None:
    return _goto(ls, params, "decl")


@server.feature(T.TEXT_DOCUMENT_HOVER)
@server.thread()
def hover(ls: CythonServer, params: T.HoverParams) -> T.Hover | None:
    if (ready := ls.ready(params.text_document.uri)) is None:
        return None
    idx, analyzer = ready
    text = analyzer.hover(idx, *ls.from_client(idx, params.position))
    return (
        T.Hover(contents=T.MarkupContent(kind=T.MarkupKind.Markdown, value=text)) if text else None
    )


@server.feature(T.TEXT_DOCUMENT_REFERENCES)
@server.thread()
def references(ls: CythonServer, params: T.ReferenceParams) -> list[T.Location] | None:
    if (ready := ls.ready(params.text_document.uri)) is None:
        return None
    idx, analyzer = ready
    line, col = ls.from_client(idx, params.position)
    refs = analyzer.references(idx, line, col, params.context.include_declaration)
    return [
        T.Location(uri=from_fs_path(path), range=ls.span(ls.lines_of(path), ln, c, n))
        for path, ln, c, n in refs
    ]


@server.feature(T.TEXT_DOCUMENT_DOCUMENT_HIGHLIGHT)
@server.thread()
def highlight(
    ls: CythonServer, params: T.DocumentHighlightParams
) -> list[T.DocumentHighlight] | None:
    if (ready := ls.ready(params.text_document.uri)) is None:
        return None
    idx, analyzer = ready
    line, col = ls.from_client(idx, params.position)
    refs = analyzer.references(idx, line, col, only_file=True)
    return [
        T.DocumentHighlight(range=ls.span(idx.lines, ln, c, n))
        for path, ln, c, n in refs
        if path == idx.path
    ]


def _document_symbol(ls: CythonServer, idx: ModuleIndex, sym: Symbol) -> T.DocumentSymbol:
    end_line = min(sym.end_line, len(idx.lines) - 1)
    full = T.Range(
        start=ls.to_client(idx.lines, sym.line, 0),
        end=ls.to_client(idx.lines, end_line, len(idx.lines[end_line])),
    )
    return T.DocumentSymbol(
        name=sym.name,
        kind=SYMBOL_KIND.get(sym.kind, T.SymbolKind.Variable),
        range=full,
        selection_range=ls.span(idx.lines, sym.line, sym.col, len(sym.name)),
        detail=sym.detail.split("\n", 1)[0] or None,
        children=[_document_symbol(ls, idx, c) for c in sym.children if c.path == idx.path],
    )


@server.feature(T.TEXT_DOCUMENT_DOCUMENT_SYMBOL)
@server.thread()
def document_symbol(
    ls: CythonServer, params: T.DocumentSymbolParams
) -> list[T.DocumentSymbol] | None:
    _, idx = ls.document(params.text_document.uri)
    return None if idx is None else [_document_symbol(ls, idx, s) for s in idx.children]


@server.feature(T.WORKSPACE_SYMBOL)
@server.thread()
def workspace_symbol(
    ls: CythonServer, params: T.WorkspaceSymbolParams
) -> list[T.SymbolInformation]:
    if ls.project is None:
        return []
    query = params.query.lower()
    fuzzy = re.compile(".*?".join(map(re.escape, query)))
    found = [
        s for name, syms in ls.project.names().items() if fuzzy.search(name.lower()) for s in syms
    ]
    found.sort(key=lambda s: (not s.name.lower().startswith(query), len(s.name), s.name, s.path))
    return [
        T.SymbolInformation(
            name=s.name,
            kind=SYMBOL_KIND.get(s.kind, T.SymbolKind.Variable),
            location=location,
            container_name=".".join(s.scope) or None,
        )
        for s in found[:500]
        if (location := ls.location(s, "impl")) is not None
    ]


@server.feature(T.TEXT_DOCUMENT_COMPLETION, T.CompletionOptions(trigger_characters=["."]))
@server.thread()
def completion(ls: CythonServer, params: T.CompletionParams) -> T.CompletionList | None:
    if (ready := ls.ready(params.text_document.uri)) is None:
        return None
    idx, analyzer = ready
    items = [
        T.CompletionItem(
            label=name,
            kind=COMPLETION_KIND.get(kind, T.CompletionItemKind.Text),
            detail=detail.split("\n", 1)[0] if detail else KIND_LABEL.get(kind, kind),
            sort_text=("1" if name.startswith("_") else "0") + name,
        )
        for name, kind, detail in analyzer.completions(idx, *ls.from_client(idx, params.position))
    ]
    return T.CompletionList(is_incomplete=False, items=items)


@server.feature(
    T.TEXT_DOCUMENT_SEMANTIC_TOKENS_FULL,
    T.SemanticTokensLegend(token_types=TOKEN_TYPES, token_modifiers=TOKEN_MODIFIERS),
)
@server.thread()
def semantic_tokens(ls: CythonServer, params: T.SemanticTokensParams) -> T.SemanticTokens:
    if (ready := ls.ready(params.text_document.uri)) is None:
        return T.SemanticTokens(data=[])
    idx, analyzer = ready
    units = ls.workspace.position_codec.client_num_units
    data: list[int] = []
    prev_line = prev_col = 0
    for line, col, length, token, mods in analyzer.semantic_tokens(idx):
        text = idx.lines[line]
        client_col = units(text[:col])
        data += [
            line - prev_line,
            client_col - prev_col if line == prev_line else client_col,
            units(text[col : col + length]),
            token,
            mods,
        ]
        prev_line, prev_col = line, client_col
    return T.SemanticTokens(data=data)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cython-lsp", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--stdio", action="store_true", help="talk over stdin and stdout (the default)"
    )
    parser.add_argument("--log-level", default=os.environ.get("CYTHON_LSP_LOG", "WARNING"))
    parser.add_argument("--log-file")
    args = parser.parse_args(argv)
    handler = (
        logging.FileHandler(args.log_file) if args.log_file else logging.StreamHandler(sys.stderr)
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(args.log_level.upper())
    logging.getLogger("pygls").setLevel(max(root.level, logging.WARNING))
    server.start_io()
