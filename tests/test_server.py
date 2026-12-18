"""End-to-end: talk to the server over stdio the way VS Code does (UTF-16 positions)."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path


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

    def read(self):
        length = 0
        while True:
            line = self.proc.stdout.readline()
            if line in (b"\r\n", b"\n"):
                break
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":")[1])
        return json.loads(self.proc.stdout.read(length))

    def wait(self, msg_id=None, method=None):
        while True:
            msg = self.read()
            if msg_id is not None and msg.get("id") == msg_id and "method" not in msg:
                assert "error" not in msg, msg
                return msg.get("result")
            if method is not None and msg.get("method") == method:
                return msg["params"]

    def close(self):
        self.send("shutdown", None)
        self.send("exit", None, request=False)
        self.proc.wait(timeout=10)


def test_stdio_utf16(tmp_path: Path):
    (tmp_path / "mod.pxd").write_text("cdef int helper(int n)\n")
    (tmp_path / "mod.pyx").write_text("cdef int helper(int n):\n    return n\n")
    src = textwrap.dedent("""\
        from mod cimport helper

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
        diags = c.wait(method="textDocument/publishDiagnostics")
        while not diags["diagnostics"]:
            diags = c.wait(method="textDocument/publishDiagnostics")
        assert diags["diagnostics"][0]["range"]["start"]["line"] == 5
    finally:
        c.close()
