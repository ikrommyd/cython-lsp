"""Run the server's analysis over every name in real Cython projects.

    uv run scripts/stress.py ~/src/cupy ~/src/pandas --python ~/envs/dev/bin/python

``--python`` is the interpreter whose site-packages hold the projects'
dependencies (numpy, ...). Without it the server picks ``python3`` on PATH, which
``uv run`` makes this repository's own environment.

For each project it reports crashes, slow files, the share of names that go to
a definition, and the most common names that do not. It exits with 1 when
anything crashed.
"""

from __future__ import annotations

import argparse
import builtins
import collections
import random
import re
import sys
import time
import traceback
from collections.abc import Callable
from typing import TypeVar

from cython_lsp.analysis import BUILTIN_TYPES, KEYWORDS, Analyzer
from cython_lsp.project import Project
from cython_lsp.textutil import IDENT, chain_before

T = TypeVar("T")

IGNORED = set(dir(builtins)) | {"cython", "self", "cls", "NULL", "unicode", "long"}
KEYWORD_ARGUMENT = re.compile(r"\s*=(?!=)")
SLOW_SECONDS = 2.0


def stress(root: str, python: str | None) -> bool:
    random.seed(0)
    project = Project(root, python=python)
    analyzer = Analyzer(project)
    start = time.perf_counter()
    project.scan_workspace()
    scan = time.perf_counter() - start
    crashes: dict[tuple[str, str], tuple[int, str]] = {}
    unresolved: collections.Counter[str] = collections.Counter()
    where: dict[str, str] = {}
    slow = []
    total = resolved = attributes = attributes_unresolved = keywords_unresolved = 0

    def run(request: str, path: str, line: int, call: Callable[..., T], *args: object) -> T | None:
        try:
            return call(*args)
        except Exception as e:
            key = (request, type(e).__name__)
            example = f"{project.rel(path)}:{line + 1}\n{traceback.format_exc()}"
            count, example = crashes.get(key, (0, example))
            crashes[key] = (count + 1, example)
            return None

    for path in project.workspace_files:
        idx = project.index(path, fresh=True)
        if idx is None:
            continue
        start = time.perf_counter()
        run("semantic tokens", path, 0, analyzer.semantic_tokens, idx)
        for m in IDENT.finditer(idx.code):
            name = m.group()
            if name[0].isdigit() or name in KEYWORDS or name in BUILTIN_TYPES:
                continue
            line, col = idx.position(m.start())
            targets = run("definition", path, line, analyzer.definition, idx, line, col)
            if targets is None:
                continue
            total += 1
            chain = chain_before(idx.code_lines[line], col)
            attributes += chain != []
            if random.random() < 0.02:
                run("hover", path, line, analyzer.hover, idx, line, col)
                run("completion", path, line, analyzer.completions, idx, line, col)
            if random.random() < 0.002:
                run("references", path, line, analyzer.references, idx, line, col)
            if targets:
                resolved += 1
            elif chain != []:
                attributes_unresolved += 1
            elif KEYWORD_ARGUMENT.match(idx.code_lines[line], col + len(name)):
                keywords_unresolved += 1
            elif name not in IGNORED:
                unresolved[name] += 1
                where.setdefault(name, f"{project.rel(path)}:{line + 1}")
        if (elapsed := time.perf_counter() - start) > SLOW_SECONDS:
            slow.append(f"{project.rel(path)} ({len(idx.lines)} lines, {elapsed:.1f}s)")

    share = resolved / total if total else 1.0
    print(f"{root}: {len(project.workspace_files)} files indexed in {scan:.1f}s")
    print(f"  {share:.1%} of {total} names resolved")
    print(f"  unresolved: {attributes_unresolved} of {attributes} attributes, ", end="")
    print(f"{keywords_unresolved} keyword arguments, {sum(unresolved.values())} names")
    for name, count in unresolved.most_common(15):
        print(f"    {name} x{count}  {where[name]}")
    for file in slow:
        print(f"  slow: {file}")
    for (request, error), (count, example) in crashes.items():
        print(f"  CRASH in {request}: {error} x{count} at {example}")
    return not crashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--python")
    args = parser.parse_args()
    ok = [stress(root, args.python) for root in args.roots]
    sys.exit(0 if all(ok) else 1)
