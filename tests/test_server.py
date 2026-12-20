"""End-to-end: talk to the server over stdio the way VS Code does (UTF-16 positions)."""

import json
import os
import queue
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest
from lsprotocol import types as T
from pygls.uris import from_fs_path

from cython_lsp.analysis import FileRef, ModuleRef
from cython_lsp.project import ModuleFiles
from cython_lsp.server import CythonServer, initialize, initialized, workspace_symbol

# Fail rather than hang when the server dies or a message never comes, as when a Cython
# change breaks cython-lint and its diagnostics stay empty.
TIMEOUT = 30


class Client:
    def __init__(self, root):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "cython_lsp"],
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.next_id = 0
        self.messages = queue.Queue()
        threading.Thread(target=self.reader, daemon=True).start()

    def send(self, method, params, request=True):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if request:
            self.next_id += 1
            msg["id"] = self.next_id
        body = json.dumps(msg).encode()
        self.proc.stdin.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
        self.proc.stdin.flush()
        if request:
            return self.wait(self.next_id)

    def reader(self):
        length = 0
        while line := self.proc.stdout.readline():
            if line in (b"\r\n", b"\n"):
                self.messages.put(json.loads(self.proc.stdout.read(length)))
                length = 0
            elif line.lower().startswith(b"content-length:"):
                length = int(line.split(b":")[1])
        self.messages.put(None)  # the server exited

    def read(self):
        try:
            msg = self.messages.get(timeout=TIMEOUT)
        except queue.Empty:
            pytest.fail(f"no message from the server in {TIMEOUT}s")
        assert msg is not None, "the server exited"
        return msg

    def wait(self, msg_id=None, method=None):
        while True:
            msg = self.read()
            if msg_id is not None and msg.get("id") == msg_id and "method" not in msg:
                assert "error" not in msg, msg
                return msg.get("result")
            if method is not None and msg.get("method") == method:
                return msg["params"]

    def diagnostics(self, uri, source, count=1):
        """The next diagnostics published for ``uri`` with at least ``count`` from ``source``."""
        while True:
            params = self.wait(method="textDocument/publishDiagnostics")
            found = [d for d in params["diagnostics"] if d.get("source") == source]
            if params["uri"] == uri and len(found) >= count:
                return params["diagnostics"]

    def close(self):
        self.send("shutdown", None)
        self.send("exit", None, request=False)
        self.proc.wait(timeout=10)


def test_stdio_utf16(tmp_path):
    (tmp_path / "mod.pxd").write_text("cdef int helper(int n)\n", encoding="utf-8")
    (tmp_path / "mod.pyx").write_text("cdef int helper(int n):\n    return n\n", encoding="utf-8")
    src = textwrap.dedent("""\
        from mod cimport helper
        import os
        def f():
            s = "😀"; x = helper(1)
            return x
    """)
    use = tmp_path / "use.pyx"
    use.write_text(src, encoding="utf-8")
    uri = use.as_uri()

    c = Client(tmp_path)
    try:
        init = c.send(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": tmp_path.as_uri(),
                "capabilities": {},
                "initializationOptions": {"python": sys.executable},
            },
        )
        assert init["capabilities"].get("positionEncoding", "utf-16") == "utf-16"
        assert init["capabilities"]["semanticTokensProvider"]["full"]
        c.send("initialized", {}, request=False)
        c.send(
            "textDocument/didOpen",
            {"textDocument": {"uri": uri, "languageId": "cython", "version": 1, "text": src}},
            request=False,
        )

        line = src.split("\n")[3]
        # the emoji is two UTF-16 code units: positions after it shift by one
        col16 = len(line[: line.index("helper")].encode("utf-16-le")) // 2
        res = c.send(
            "textDocument/definition",
            {"textDocument": {"uri": uri}, "position": {"line": 3, "character": col16}},
        )
        assert [(Path(r["uri"]).name, r["range"]["start"]["line"]) for r in res] == [("mod.pyx", 0)]

        hover = c.send(
            "textDocument/hover",
            {"textDocument": {"uri": uri}, "position": {"line": 4, "character": 11}},
        )
        assert "x" in hover["contents"]["value"]

        tokens = c.send("textDocument/semanticTokens/full", {"textDocument": {"uri": uri}})
        assert tokens["data"]

        c.send(
            "textDocument/didChange",
            {
                "textDocument": {"uri": uri, "version": 2},
                "contentChanges": [{"text": src + "def broken(:\n"}],
            },
            request=False,
        )
        published = c.diagnostics(uri, "cython")
        assert published[0]["range"]["start"]["line"] == 5
        assert {d["source"] for d in published} == {"cython"}
    finally:
        c.close()


def test_lint_on_open_and_save(tmp_path):
    path = tmp_path / "mod.pyx"
    path.write_text("import os\n\ncdef int f(int x):\n    return x\n", encoding="utf-8")
    uri = path.as_uri()
    c = Client(tmp_path)
    try:
        init = {"processId": os.getpid(), "rootUri": tmp_path.as_uri(), "capabilities": {}}
        c.send("initialize", {**init, "initializationOptions": {"lint": True}})
        c.send("initialized", {}, request=False)
        doc = {
            "uri": uri,
            "languageId": "cython",
            "version": 1,
            "text": path.read_text(encoding="utf-8"),
        }
        c.send("textDocument/didOpen", {"textDocument": doc}, request=False)
        [unused] = c.diagnostics(uri, "cython-lint")
        assert unused["message"] == "'os' imported but unused"
        assert unused["range"]["start"] == {"line": 0, "character": 7}
        assert unused["tags"] == [1]

        path.write_text(
            "import os\nimport sys\n\ncdef int f(int x):\n    return x\n", encoding="utf-8"
        )
        c.send("textDocument/didSave", {"textDocument": {"uri": uri}}, request=False)
        found = c.diagnostics(uri, "cython-lint", count=2)
        assert [d["range"]["start"]["line"] for d in found] == [0, 1]
    finally:
        c.close()


def test_unopened_documents_follow_the_disk(tmp_path):
    path = tmp_path / "mod.pyx"
    path.write_text("cdef int first():\n    return 1\n", encoding="utf-8")
    uri = path.as_uri()
    c = Client(tmp_path)
    try:
        c.send(
            "initialize",
            {"processId": os.getpid(), "rootUri": tmp_path.as_uri(), "capabilities": {}},
        )
        c.send("initialized", {}, request=False)
        symbols = c.send("textDocument/documentSymbol", {"textDocument": {"uri": uri}})
        assert [s["name"] for s in symbols] == ["first"]
        path.write_text("cdef int second():\n    return 2\n", encoding="utf-8")
        symbols = c.send("textDocument/documentSymbol", {"textDocument": {"uri": uri}})
        assert [s["name"] for s in symbols] == ["second"]
        # Saving a file that is not open publishes nothing.
        c.send("textDocument/didSave", {"textDocument": {"uri": uri}}, request=False)
        assert c.send("textDocument/documentSymbol", {"textDocument": {"uri": uri}})
    finally:
        c.close()


def test_every_request(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg/mod.pxd").write_text("cdef int helper(int n)\n", encoding="utf-8")
    (tmp_path / "pkg/mod.pyx").write_text(
        "cdef int helper(int n):\n    return n\n", encoding="utf-8"
    )
    (tmp_path / "pkg/part.pxi").write_text("cdef int _hidden = 0\n", encoding="utf-8")
    src = textwrap.dedent("""\
        include "part.pxi"
        from pkg.mod cimport helper
        def f(int n):
            return helper(n) + helper(1)
    """)
    use = tmp_path / "pkg/use.pyx"
    use.write_text(src, encoding="utf-8")
    uri = use.as_uri()
    notes = (tmp_path / "notes.txt").as_uri()

    def at(line, character, target=uri):
        return {"textDocument": {"uri": target}, "position": {"line": line, "character": character}}

    c = Client(tmp_path)
    try:
        folders = [{"uri": tmp_path.as_uri(), "name": "ws"}]
        c.send("initialize", {"processId": None, "workspaceFolders": folders, "capabilities": {}})
        c.send("initialized", {}, request=False)
        doc = {"uri": uri, "languageId": "cython", "version": 1, "text": src}
        c.send("textDocument/didOpen", {"textDocument": doc}, request=False)

        def names(locations):
            return [(Path(r["uri"]).name, r["range"]["start"]["line"]) for r in locations]

        assert names(c.send("textDocument/definition", at(3, 12))) == [("mod.pyx", 0)]
        assert names(c.send("textDocument/declaration", at(3, 12))) == [("mod.pxd", 0)]
        assert names(c.send("textDocument/definition", at(0, 10))) == [("part.pxi", 0)]
        assert names(c.send("textDocument/definition", at(1, 9))) == [("mod.pyx", 0)]
        assert c.send("textDocument/definition", at(2, 0)) is None
        refs = c.send(
            "textDocument/references", {**at(3, 12), "context": {"includeDeclaration": True}}
        )
        assert {("use.pyx", 1), ("use.pyx", 3)} <= set(names(refs))
        highlights = c.send("textDocument/documentHighlight", at(3, 12))
        assert [h["range"]["start"] for h in highlights] == [
            {"line": 1, "character": 21},
            {"line": 3, "character": 11},
            {"line": 3, "character": 23},
        ]
        items = c.send("textDocument/completion", at(3, 13))["items"]
        details = {i["label"]: i["detail"] for i in items}
        assert details["f"] == "def f(int n)" and details["helper"] == "variable"
        hidden = next(i for i in items if i["label"] == "_hidden")
        assert hidden["sortText"] == "1_hidden"
        found = c.send("workspace/symbol", {"query": "hlp"})
        assert ("helper", "mod.pxd") in {
            (s["name"], Path(s["location"]["uri"]).name) for s in found
        }
        symbols = c.send("textDocument/documentSymbol", {"textDocument": {"uri": uri}})
        assert [(s["name"], s["detail"]) for s in symbols] == [("f", "def f(int n)")]

        # Not a Cython file: nothing to say.
        for method in ("definition", "declaration", "hover", "documentHighlight", "completion"):
            assert c.send(f"textDocument/{method}", at(0, 0, notes)) is None
        assert (
            c.send(
                "textDocument/references",
                {**at(0, 0, notes), "context": {"includeDeclaration": True}},
            )
            is None
        )
        assert c.send("textDocument/semanticTokens/full", {"textDocument": {"uri": notes}}) == {
            "data": []
        }
        assert c.send("textDocument/documentSymbol", {"textDocument": {"uri": notes}}) is None

        c.send("textDocument/didClose", {"textDocument": {"uri": notes}}, request=False)
        c.send("textDocument/didClose", {"textDocument": {"uri": "untitled:1"}}, request=False)
        c.send("textDocument/didClose", {"textDocument": {"uri": uri}}, request=False)
        while (params := c.wait(method="textDocument/publishDiagnostics"))["uri"] != uri or params[
            "diagnostics"
        ]:
            pass
    finally:
        c.close()


def started(root=None):
    """A server in this process, initialized as a client would."""
    ls = CythonServer()
    params = T.InitializeParams(
        capabilities=T.ClientCapabilities(),
        root_path=str(root) if root else None,
        initialization_options={"extraPaths": [], "lint": "yes"},
    )
    for _ in ls.protocol.lsp_initialize(params):  # pygls's part
        pass
    if root is not None:
        initialize(ls, params)
    return ls


def test_server_helpers(tmp_path):
    (tmp_path / "notes.txt").write_text("one\ntwo\n", encoding="utf-8")
    (tmp_path / "ns").mkdir()
    ls = started(tmp_path)
    assert ls.project.root == str(tmp_path) and ls.lint_enabled is False
    assert ls.lines_of(str(tmp_path / "notes.txt")) == ["one", "two", ""]
    assert ls.lines_of(str(tmp_path / "missing.pyx")) == []
    assert ls.to_client(["x"], 5, 3) == T.Position(line=5, character=0)
    assert ls.to_client(["x"], -1, 3) == T.Position(line=0, character=0)
    assert ls.location(ModuleRef("missing", None), "impl") is None
    assert (
        ls.location(ModuleRef("ns", ModuleFiles("ns", package=str(tmp_path / "ns"))), "impl")
        is None
    )
    location = ls.location(FileRef(str(tmp_path / "notes.txt")), "impl")
    assert location.uri == from_fs_path(str(tmp_path / "notes.txt"))
    assert ls.location("something else", "impl") is None


def test_diagnostics_that_are_not_published(tmp_path, monkeypatch):
    path = tmp_path / "mod.pyx"
    path.write_text("x = 1\n", encoding="utf-8")
    ls = started()
    assert ls.document(path.as_uri()) == (None, None)  # not initialized
    assert ls.ready(path.as_uri()) is None
    assert workspace_symbol(ls, T.WorkspaceSymbolParams(query="x")) == []
    initialized(ls, T.InitializedParams())  # nothing to scan
    ls.publish_diagnostics(path.as_uri())  # not open
    notes = tmp_path / "notes.txt"
    for target in (notes, path):
        item = T.TextDocumentItem(uri=target.as_uri(), language_id="x", version=1, text="")
        ls.workspace.put_text_document(item)
    ls.publish_diagnostics(notes.as_uri())  # not Cython

    def crash(uri):
        raise RuntimeError("index failed")

    monkeypatch.setattr(ls, "document", crash)
    ls.publish_diagnostics(path.as_uri())


def test_initialize_without_a_root():
    ls = started()
    initialize(ls, T.InitializeParams(capabilities=T.ClientCapabilities()))
    assert ls.project.root is None


def test_failed_workspace_scan(tmp_path, monkeypatch):
    ls = started(tmp_path)

    def crash():
        raise OSError("unreadable")

    monkeypatch.setattr(ls.project, "scan_workspace", crash)
    before = set(threading.enumerate())
    initialized(ls, T.InitializedParams())
    for thread in set(threading.enumerate()) - before:
        thread.join(timeout=10)
