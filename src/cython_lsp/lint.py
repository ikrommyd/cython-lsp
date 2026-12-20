"""cython-lint, run on files as they are on disk."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass

log = logging.getLogger(__name__)

TIMEOUT_SECONDS = 30
MAX_ISSUES = 1000
_ISSUE = re.compile(r":(\d+):(\d+): (?:([EW]\d+) )?(.*)$")
_UNUSED = re.compile(r"but (?:unused|never used)")


@dataclass
class LintIssue:
    line: int
    col: int
    message: str
    code: str | None = None

    @property
    def unused(self) -> bool:
        return bool(_UNUSED.search(self.message))


def lint(path: str) -> list[LintIssue]:
    """The issues cython-lint finds in ``path``, with 0-based positions.

    cython-lint reads the project's [tool.cython-lint] settings itself, and
    runs pycodestyle by name, so this environment's scripts go first on PATH. Its stdin
    is not the server's: on Windows, a child that inherits the pipe the server reads
    from can block until the client sends something.
    """
    scripts = os.path.dirname(sys.executable)
    env = {**os.environ, "PATH": os.pathsep.join([scripts, os.environ.get("PATH", "")])}
    try:
        result = subprocess.run(
            [sys.executable, "-m", "cython_lint.cython_lint", path],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            timeout=TIMEOUT_SECONDS,
            env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        log.exception("cython-lint failed on %s", path)
        return []
    if result.returncode not in (0, 1):
        log.warning("cython-lint failed on %s: %s", path, result.stderr.strip()[-500:])
        return []
    issues = []
    for out in result.stdout.splitlines():
        if m := _ISSUE.search(out):
            line, col, code, message = m.groups()
            issues.append(LintIssue(int(line) - 1, max(int(col) - 1, 0), message, code))
    return issues[:MAX_ISSUES]
