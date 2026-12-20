"""Write a Vim/Neovim tags file for a Cython, Python and C/C++/CUDA project.

Cython files are tagged with Cython's parser, everything else with Universal Ctags.
Compared with ctags alone, every Cython 3 declaration is tagged with the class,
struct or enum it belongs to, every branch of compile-time IF blocks is tagged,
and a .pxd declaration is left out when the module's .pyx or .py defines it, so
CTRL-] lands on the implementation. Remaining duplicates are sorted
implementation first.

Kinds: c class, f function, m method/attribute/field, p prototype, v variable,
s struct, u union, g enum, e enumerator, t ctypedef or fused type.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator

from Cython.Compiler import Errors
from Cython.Compiler import ExprNodes as E
from Cython.Compiler import Nodes as N
from Cython.Compiler.Main import CompilationOptions, Context
from Cython.Compiler.Parsing import p_module
from Cython.Compiler.Scanning import FileSourceDescriptor, PyrexScanner
from Cython.Compiler.Symtab import ModuleScope

from .cyindex import _COMPILE_TIME_IF, Node, Pos, _declared, _function_declarator

CYTHON_EXTS = frozenset({".pyx", ".pxd", ".pxi"})
# Vim takes the first of equally good matches, so implementations go first.
RANK = {
    ".pyx": 0, ".pxi": 0, ".py": 1, ".pxd": 2,
    ".c": 3, ".cc": 3, ".cpp": 3, ".cxx": 3, ".cu": 3,
    ".h": 4, ".hh": 4, ".hpp": 4, ".hxx": 4, ".cuh": 4,
}  # fmt: skip
C_FAMILY = frozenset(RANK) - CYTHON_EXTS - {".py"}
SKIP_DIRS = frozenset(
    {".git", "build", "dist", ".venv", "venv", "node_modules", "__pycache__", ".tox", ".eggs"}
)
CTAGS_ARGS = ["--sort=no", "--langmap=C++:+.h", "-f", "-", "-L", "-"]
_SCOPE_FIELD = re.compile(r"^(?:class|struct|union|enum|function|member):")

Tag = tuple[str, str, str]  # name, path, tag line


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="cython-tags", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("-o", "--output", help="default: <repository root>/tags")
    parser.add_argument(
        "--no-submodules", action="store_true", help="leave out files of git submodules"
    )
    parser.add_argument(
        "--keep-pxd",
        action="store_true",
        help="keep .pxd declarations of names the .pyx defines, after the .pyx ones",
    )
    args = parser.parse_args(argv)
    if shutil.which("ctags") is None:
        sys.exit("cython-tags: Universal Ctags (ctags) is not on PATH")

    root = _repo_root()
    output = os.path.abspath(args.output or os.path.join(root, "tags"))
    os.chdir(root)
    files = sorted(_source_files(root, not args.no_submodules))
    cython_files = [f for f in files if _ext(f) in CYTHON_EXTS]
    other_files = [f for f in files if _ext(f) not in CYTHON_EXTS]

    with tempfile.TemporaryFile() as ctags_in, tempfile.TemporaryFile() as ctags_out:
        ctags_in.write(_file_list(other_files))
        ctags_in.seek(0)
        ctags = subprocess.Popen(["ctags", *CTAGS_ARGS], stdin=ctags_in, stdout=ctags_out)

        tagger = _CythonTagger()
        tags: list[Tag] = []
        defined: dict[str, set[tuple[str, str]]] = {}  # module path -> {(name, scope)}
        failed = []
        for path in cython_files:
            try:
                own, included = tagger.tags(path)
            except Exception as e:
                failed.append(path)
                print(f"cython-tags: {path}: {e}; tagged by ctags instead", file=sys.stderr)
                continue
            tags += [(name, p, line) for name, _, p, line in own]
            if path.endswith(".pyx"):
                defined[path[:-4]] = {(n, s) for n, s, _, _ in own} | included
        if failed:
            out = subprocess.run(
                ["ctags", *CTAGS_ARGS], input=_file_list(failed), stdout=subprocess.PIPE, check=True
            ).stdout
            tags += _parse_ctags(out)
        if ctags.wait():
            sys.exit(f"cython-tags: ctags exited with {ctags.returncode}")
        ctags_out.seek(0)
        ctags_tags = _parse_ctags(ctags_out.read())

    for name, path, line in ctags_tags:
        if path.endswith(".py"):
            defined.setdefault(path[:-3], set()).add((name, _ctags_scope(line)))
    tags += ctags_tags

    before = len(tags)
    if not args.keep_pxd:
        tags = [
            (name, path, line)
            for name, path, line in tags
            if not path.endswith(".pxd")
            or (name, _ctags_scope(line)) not in defined.get(path[:-4], ())
        ]
    written = _write(output, tags)
    parsed = len(cython_files) - len(failed)
    note = f", left out {before - len(tags)} .pxd declarations" if before > len(tags) else ""
    print(
        f"cython-tags: {written} tags from {len(files)} files ({parsed} parsed by Cython{note})"
        f" -> {output}",
        file=sys.stderr,
    )


def _repo_root() -> str:
    try:
        cmd = ["git", "rev-parse", "--show-toplevel"]
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return os.getcwd()


def _source_files(root: str, submodules: bool) -> Iterator[str]:
    try:
        files = set(_git_ls(root, "--cached", "--others", "--exclude-standard"))
        if submodules:
            files.update(_git_ls(root, "--cached", "--recurse-submodules"))
    except (OSError, subprocess.CalledProcessError):
        files = set(_walk(root))
    for f in files:
        ext = _ext(f)
        # Symlinks would tag their targets twice.
        if ext not in RANK or not os.path.isfile(f) or os.path.islink(f):
            continue
        if ext not in C_FAMILY or not _generated_by_cython(f):
            yield f


def _git_ls(root: str, *args: str) -> list[str]:
    cmd = ["git", "ls-files", "-z", *args]
    out = subprocess.run(cmd, cwd=root, capture_output=True, check=True).stdout
    return [f for f in out.decode("utf-8", "surrogateescape").split("\0") if f]


def _walk(root: str) -> Iterator[str]:
    for d, dirs, names in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.endswith(".egg-info")]
        for name in names:
            yield os.path.relpath(os.path.join(d, name), root)


def _generated_by_cython(path: str) -> bool:
    with open(path, "rb") as f:
        return b"Generated by Cython" in f.read(200)


def _ext(path: str) -> str:
    return os.path.splitext(path)[1]


def _file_list(paths: list[str]) -> bytes:
    return "".join(p + "\n" for p in paths).encode("utf-8", "surrogateescape")


def _parse_ctags(data: bytes) -> list[Tag]:
    tags = []
    for line in data.decode("utf-8", "surrogateescape").splitlines():
        if line and not line.startswith("!_"):
            name, path, _ = line.split("\t", 2)
            tags.append((name, path, line))
    return tags


def _ctags_scope(line: str) -> str:
    fields = line.partition(';"\t')[2]
    return next((f for f in fields.split("\t") if _SCOPE_FIELD.match(f)), "")


def _write(output: str, tags: list[Tag]) -> int:
    def key(item: tuple[int, Tag]) -> tuple[bytes, int, str, int]:
        i, (name, path, _) = item
        return name.encode("utf-8", "surrogateescape"), RANK.get(_ext(path), 9), path, i

    header = (
        "!_TAG_FILE_FORMAT\t2\t/extended format/\n"
        "!_TAG_FILE_SORTED\t1\t/0=unsorted, 1=sorted, 2=foldcase/\n"
        "!_TAG_FILE_ENCODING\tutf-8\t//\n"
        "!_TAG_PROGRAM_NAME\tcython-tags\t/Cython parser + Universal Ctags/\n"
    )
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(output), prefix=".tags.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors="surrogateescape", newline="\n") as f:
            f.write(header)
            seen = set()  # a declaration repeated in #if/#else branches
            for _, (_, _, line) in sorted(enumerate(tags), key=key):
                if line not in seen:
                    seen.add(line)
                    f.write(line + "\n")
        os.replace(tmp, output)
        return len(seen)
    except BaseException:
        os.unlink(tmp)
        raise


class _CythonTagger:
    def __init__(self) -> None:
        self.context = Context(
            [os.getcwd()], {}, cpp=True, language_level="3", options=CompilationOptions()
        )

    def tags(self, path: str) -> tuple[list[tuple[str, str, str, str]], set[tuple[str, str]]]:
        """This file's tags as (name, scope, path, tag line), and the (name, scope)
        pairs defined in the files it includes."""
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            text = f.read()
        lines = text.split("\n")
        source = FileSourceDescriptor(os.path.abspath(path), path)
        module = os.path.splitext(os.path.basename(path))[0]
        scope = ModuleScope(module, parent_module=None, context=self.context)
        if not hasattr(Errors.threadlocal, "cython_errors_stack"):
            Errors.init_thread()
        scanner = PyrexScanner(
            io.StringIO(_COMPILE_TIME_IF.sub(r"\1IF 1:", text)),
            source,
            scope=scope,
            context=self.context,
            source_encoding="utf-8",
        )
        # Semantic errors do not matter for tags; syntax errors raise.
        with Errors.local_errors(ignore=True):
            tree = p_module(scanner, path.endswith(".pxd"), module)

        own, included = [], set()
        for name, pos, kind, owner, decorated in self._visit(tree.body, ""):
            if not name:
                continue
            if pos[0] is not source:
                included.add((name, owner))
                continue
            lineno = _locate(lines, pos[1], name) if decorated else pos[1]
            text = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
            pattern = text.replace("\\", "\\\\").replace("/", "\\/")
            line = f'{name}\t{path}\t/^{pattern}$/;"\t{kind}'
            own.append((name, owner, path, f"{line}\t{owner}" if owner else line))
        return own, included

    def _visit(self, node: Node, scope: str) -> Iterator[tuple[str, Pos, str, str, bool]]:
        """(name, pos, kind, scope, decorated) of each definition."""
        if node is None:
            return
        if isinstance(node, list):
            for n in node:
                yield from self._visit(n, scope)
        elif isinstance(node, N.CClassDefNode):
            yield node.class_name, node.pos, "c", scope, bool(node.decorators)
            yield from self._visit(node.body, f"class:{node.class_name}")
        elif isinstance(node, N.PyClassDefNode):
            yield node.name, node.pos, "c", scope, bool(node.decorators)
            yield from self._visit(node.body, f"class:{node.name}")
        elif isinstance(node, N.CppClassNode):
            yield node.name, node.pos, "c", scope, False
            yield from self._visit(node.attributes, f"class:{node.name}")
        elif isinstance(node, N.CStructOrUnionDefNode):
            yield node.name, node.pos, node.kind[0], scope, False
            yield from self._visit(node.attributes, f"{node.kind}:{node.name}")
        elif isinstance(node, N.CEnumDefNode):
            inner = scope
            if node.name:
                yield node.name, node.pos, "g", scope, False
                inner = f"enum:{node.name}"
            for item in node.items or ():
                yield item.name, item.pos, "e", inner, False
        elif isinstance(node, N.FusedTypeNode):
            yield node.name, node.pos, "t", scope, False
        elif isinstance(node, N.CTypeDefNode):
            if (d := _declared(node.declarator)) is not None:
                yield d.name, d.pos, "t", scope, False
        elif isinstance(node, N.CFuncDefNode):
            if (d := _declared(node.declarator)) is not None:
                yield d.name, d.pos, "m" if scope else "f", scope, False
        elif isinstance(node, N.DefNode):
            yield node.name, node.pos, "m" if scope else "f", scope, bool(node.decorators)
        elif isinstance(node, N.PropertyNode):
            yield node.name, node.pos, "m", scope, False
        elif isinstance(node, N.CVarDefNode):
            for decl in node.declarators:
                if (d := _declared(decl)) is not None:
                    kind = "p" if _function_declarator(decl) else "m" if scope else "v"
                    yield d.name, d.pos, kind, scope, False
        elif isinstance(node, (N.SingleAssignmentNode, N.CascadedAssignmentNode)):
            for target in getattr(node, "lhs_list", None) or [node.lhs]:
                if isinstance(target, E.NameNode):
                    yield target.name, target.pos, "v", scope, False
        elif isinstance(node, (N.FuncDefNode, E.ExprNode)):
            return
        else:
            for attr in node.child_attrs:
                yield from self._visit(getattr(node, attr, None), scope)


def _locate(lines: list[str], lineno: int, name: str) -> int:
    """The def or class line of a decorated definition, which starts at its decorator."""
    pattern = re.compile(rf"\b(?:def|class)\s+{re.escape(name)}\b")
    for i in range(max(lineno - 1, 0), min(len(lines), lineno + 50)):
        if pattern.search(lines[i]):
            return i + 1
    return lineno
