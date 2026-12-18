"""End-to-end: talk to the server over stdio the way VS Code does (UTF-16 positions)."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any


class Client:
    def __init__(self, root: Path) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "cython_lsp"],
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.stdin, self.stdout = self.proc.stdin, self.proc.stdout
        self.next_id = 0

    def send(self, method: str, params: object, request: bool = True) -> Any:
        msg: dict[str, object] = {"jsonrpc": "2.0", "method": method, "params": params}
        if request:
            self.next_id += 1
            msg["id"] = self.next_id
        body = json.dumps(msg).encode()
        self.stdin.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
        self.stdin.flush()
        return self.wait(self.next_id) if request else None

    def read(self) -> dict[str, Any]:
        length = 0
        while True:
            line = self.stdout.readline()
            if line in (b"\r\n", b"\n"):
                break
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":")[1])
        return json.loads(self.stdout.read(length))

    def wait(self, msg_id: int | None = None, method: str | None = None) -> Any:
        while True:
            msg = self.read()
            if msg_id is not None and msg.get("id") == msg_id and "method" not in msg:
                assert "error" not in msg, msg
                return msg.get("result")
            if method is not None and msg.get("method") == method:
                return msg["params"]

    def diagnostics(self, uri: str, source: str, count: int = 1) -> list[dict[str, Any]]:
        """The next diagnostics published for ``uri`` with at least ``count`` from ``source``."""
        while True:
            params = self.wait(method="textDocument/publishDiagnostics")
            found = [d for d in params["diagnostics"] if d.get("source") == source]
            if params["uri"] == uri and len(found) >= count:
                return params["diagnostics"]

    def close(self) -> None:
        self.send("shutdown", None)
        self.send("exit", None, request=False)
        self.proc.wait(timeout=10)


def test_stdio_utf16(tmp_path: Path) -> None:
    (tmp_path / "mod.pxd").write_text("cdef int helper(int n)\n")
    (tmp_path / "mod.pyx").write_text("cdef int helper(int n):\n    return n\n")
    src = textwrap.dedent("""\
        from mod cimport helper
        import os
        def f():
            s = "😀"; x = helper(1)
            return x
    """)
    use = tmp_path / "use.pyx"
    use.write_text(src)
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


def test_lint_on_open_and_save(tmp_path: Path) -> None:
    path = tmp_path / "mod.pyx"
    path.write_text("import os\n\ncdef int f(int x):\n    return x\n")
    uri = path.as_uri()
    c = Client(tmp_path)
    try:
        init = {"processId": os.getpid(), "rootUri": tmp_path.as_uri(), "capabilities": {}}
        c.send("initialize", {**init, "initializationOptions": {"lint": True}})
        c.send("initialized", {}, request=False)
        doc = {"uri": uri, "languageId": "cython", "version": 1, "text": path.read_text()}
        c.send("textDocument/didOpen", {"textDocument": doc}, request=False)
        [unused] = c.diagnostics(uri, "cython-lint")
        assert unused["message"] == "'os' imported but unused"
        assert unused["range"]["start"] == {"line": 0, "character": 7}
        assert unused["tags"] == [1]

        path.write_text("import os\nimport sys\n\ncdef int f(int x):\n    return x\n")
        c.send("textDocument/didSave", {"textDocument": {"uri": uri}}, request=False)
        found = c.diagnostics(uri, "cython-lint", count=2)
        assert [d["range"]["start"]["line"] for d in found] == [0, 1]
    finally:
        c.close()
