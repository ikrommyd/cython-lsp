"""The files of a workspace, module resolution and the cache of indexes."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass

import Cython
from Cython.Utils import find_versioned_file

from .cyindex import CythonIndexer
from .model import ModuleIndex, Symbol
from .pyindex import index_python

log = logging.getLogger(__name__)

CYTHON_EXTS = (".pyx", ".pxd", ".pxi")
HEADER_PATTERNS = ("*.h", "*.hh", "*.hpp", "*.hxx", "*.cuh", "*.inc")
SKIP_DIRS = frozenset(
    {".git", "build", "dist", ".venv", "venv", "node_modules", "__pycache__", ".tox", ".eggs"}
)
MAX_FILES = 20000
# Generated bindings such as cuda-python's pair foo.pxd with foo_linux.pyx and foo_windows.pyx.
PLATFORM_SUFFIXES = ("_linux", "_windows")
PROJECT_FILES = ("pyproject.toml", "setup.py", "setup.cfg")
NEGATIVE_CACHE_SECONDS = 30
BUILD_SEARCH_DEPTH = 4
BUILD_SEARCH_FOLDERS = 5000
_NEVER_BUILDS = frozenset({"node_modules", "__pycache__", "venv", "site-packages"})


def norm(path: str) -> str:
    # pygls writes drive letters as c:, Python as C:, so one file could have two paths.
    drive, rest = os.path.splitdrive(os.path.normpath(os.path.abspath(path)))
    return drive[:2].upper() + drive[2:] + rest


def _source(base: str, ext: str) -> str | None:
    if ext == "pxd":
        # Cython prefers versioned files, such as numpy's __init__.cython-30.pxd.
        return find_versioned_file(os.path.dirname(base), os.path.basename(base), ".pxd")
    path = f"{base}.{ext}"
    return path if os.path.isfile(path) else None


def _platform_pyx(base: str) -> list[str]:
    return [p for s in PLATFORM_SUFFIXES if os.path.isfile(p := f"{base}{s}.pyx")]


def _within(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder + os.sep)


def _build_source(folder: str, dirs: list[str], files: list[str]) -> str | None:
    """The source folder of a meson or CMake build folder."""
    try:
        if "meson-info" in dirs:
            with open(os.path.join(folder, "meson-info", "meson-info.json"), encoding="utf-8") as f:
                return json.load(f)["directories"]["source"]
        if "CMakeCache.txt" in files:
            with open(
                os.path.join(folder, "CMakeCache.txt"), encoding="utf-8", errors="replace"
            ) as f:
                for line in f:
                    if line.startswith("CMAKE_HOME_DIRECTORY:"):
                        return line.split("=", 1)[1].strip()
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _find_builds(root: str) -> list[tuple[str, str]]:
    """The (source, build) folders of the builds under ``root``, newest first.

    Meson and CMake write the files they generate from templates, such as
    pandas' .pxi.in and scikit-learn's .pyx.tp, to the same place in the build
    folder as the template has in the source folder.
    """
    found = []
    depth = root.count(os.sep)
    for i, (d, dirs, files) in enumerate(os.walk(root)):
        if i >= BUILD_SEARCH_FOLDERS:
            break
        source = _build_source(d, dirs, files)
        if source:
            found.append((os.path.getmtime(d), norm(source), norm(d)))
            dirs.clear()
        elif d.count(os.sep) - depth >= BUILD_SEARCH_DEPTH:
            dirs.clear()
        else:
            dirs[:] = [x for x in dirs if not x.startswith(".") and x not in _NEVER_BUILDS]
    return [(source, build) for _, source, build in sorted(found, reverse=True)]


def _git_files(root: str, patterns: tuple[str, ...]) -> list[str] | None:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "-co", "--exclude-standard", "--", *patterns],
            cwd=root,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [os.path.join(root, f) for f in out.decode("utf-8", "surrogateescape").split("\0") if f]


def _interpreter(root: str | None, python: str | None) -> str | None:
    """The project's Python: the given one, the project's .venv, or the one on PATH."""
    if python:
        return python
    if root:
        bin_dir, exe = ("Scripts", "python.exe") if sys.platform == "win32" else ("bin", "python")
        if os.path.isfile(venv := os.path.join(root, ".venv", bin_dir, exe)):
            return venv
    # Windows environments have no python3, and its python3 may be the Microsoft Store's.
    names = ("python", "python3") if sys.platform == "win32" else ("python3", "python")
    return shutil.which(names[0]) or shutil.which(names[1])


def _sys_path(python: str | None) -> list[str]:
    if python:
        try:
            out = subprocess.run(
                [python, "-c", "import json, sys; print(json.dumps(sys.path))"],
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
                timeout=10,
                check=True,
            ).stdout
            return [norm(p) for p in json.loads(out) if p]
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            log.warning("could not get sys.path of %s: %s", python, e)
    return [norm(p) for p in sys.path if p]


@dataclass
class ModuleFiles:
    name: str
    pxd: str | None = None
    pyx: str | None = None
    py: str | None = None
    package: str | None = None

    @property
    def sources(self) -> list[str]:
        return [p for p in (self.pxd, self.pyx, self.py) if p]

    def preferred(self, declaration: bool = False) -> str | None:
        order = (self.pxd, self.pyx, self.py) if declaration else (self.pyx, self.py, self.pxd)
        return next((p for p in order if p), None)


class Project:
    def __init__(
        self, root: str | None, extra_paths: Iterable[str] = (), python: str | None = None
    ) -> None:
        self.root = norm(root) if root else None
        self.indexer = CythonIndexer()
        self.workspace_files: list[str] = []
        self.generation = 0  # changes whenever an index does
        self._lock = threading.RLock()
        self._cache: dict[str, tuple[tuple[object, ...], ModuleIndex]] = {}
        self._good: dict[str, ModuleIndex] = {}
        self._open: dict[str, tuple[int, str]] = {}
        self._modules: dict[tuple[str, str | None], tuple[float, ModuleFiles | None]] = {}
        self._packages: dict[str, bool] = {}
        self._includers: dict[str, list[str]] = {}
        self._headers: dict[str, list[str]] | None = None
        self._names: dict[str, list[Symbol]] | None = None
        self._builds: list[tuple[str, str]] = []
        self._builds_checked = -float("inf")

        paths = [self.root, os.path.join(self.root, "src")] if self.root else []
        self._local_paths = [p for p in paths if os.path.isdir(p)]
        others = [norm(os.path.expanduser(p)) for p in extra_paths]
        others.append(os.path.join(os.path.dirname(Cython.__file__), "Includes"))
        others += _sys_path(_interpreter(self.root, python))
        self._other_paths = [p for p in dict.fromkeys(others) if os.path.isdir(p)]
        self.search_paths = self._local_paths + self._other_paths

    def rel(self, path: str) -> str:
        return os.path.relpath(path, self.root) if self.in_workspace(path) else path

    @property
    def builds(self) -> list[tuple[str, str]]:
        """The (source, build) folders of the workspace's builds."""
        now = time.monotonic()
        if self.root and now - self._builds_checked > NEGATIVE_CACHE_SECONDS:
            builds = _find_builds(self.root)
            with self._lock:
                self._builds_checked = now
                if builds != self._builds:
                    self._builds = builds
                    self._modules.clear()
                    self.generation += 1
        return self._builds

    def mirrors(self, path: str) -> list[str]:
        """Where ``path`` would be in the build folders, or in the source folder
        for a path in a build folder."""
        out = []
        for source, build in self.builds:
            if _within(path, build):
                out.append(os.path.join(source, os.path.relpath(path, build)))
            elif _within(path, source):
                out.append(os.path.join(build, os.path.relpath(path, source)))
        return out

    def in_workspace(self, path: str) -> bool:
        return bool(self.root) and path.startswith(self.root + os.sep)

    def set_open(self, path: str, version: int, text: str) -> None:
        with self._lock:
            self._open[norm(path)] = (version, text)

    def set_closed(self, path: str) -> None:
        with self._lock:
            self._open.pop(norm(path), None)

    def index(self, path: str | None, fresh: bool = False) -> ModuleIndex | None:
        """The index of ``path``, or its last one that parsed while it does not.

        ``fresh`` asks for the newest index even when the file does not parse.
        """
        if not path:
            return None
        path = norm(path)
        with self._lock:
            text = None
            if path in self._open:
                # The text, not the version: a document reopened starts its versions over.
                text = self._open[path][1]
                key: tuple[object, ...] = ("open", text)
            else:
                try:
                    st = os.stat(path)
                except OSError:
                    if self._cache.pop(path, None) is not None:
                        self._good.pop(path, None)
                        self._names = None
                        self.generation += 1
                    return None
                key = (st.st_mtime_ns, st.st_size)
            hit = self._cache.get(path)
            if hit is None or hit[0] != key:
                if text is None:
                    try:
                        with open(path, encoding="utf-8-sig", errors="replace") as f:
                            text = f.read()
                    except OSError:
                        return None
                idx = self._build(path, text)
                if idx is None:
                    return None
                hit = self._cache[path] = (key, idx)
                self.generation += 1
                if idx.ok:
                    self._good[path] = idx
                    self._note_includes(idx)
                    self._names = None
            idx = hit[1]
            if not fresh and not idx.ok and path in self._good:
                return self._good[path]
            return idx

    def _build(self, path: str, text: str) -> ModuleIndex | None:
        ext = os.path.splitext(path)[1]
        try:
            if ext in CYTHON_EXTS:
                return self.indexer.index(path, text, ext[1:])
            if ext == ".py":
                return index_python(path, text)
        except Exception:
            log.exception("indexing %s failed", path)
        return None

    def cached(self) -> list[ModuleIndex]:
        with self._lock:
            return [self._good.get(p, idx) for p, (_, idx) in self._cache.items()]

    def list_workspace(self) -> list[str]:
        if not self.root:
            return []
        files = _git_files(self.root, tuple("*" + e for e in CYTHON_EXTS))
        if files is None:
            files = []
            for d, dirs, names in os.walk(self.root):
                dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.endswith(".egg-info")]
                files += [os.path.join(d, n) for n in names if n.endswith(CYTHON_EXTS)]
                if len(files) > MAX_FILES:
                    break
        builds = [build for _, build in self.builds]
        files = [norm(f) for f in files if not any(_within(f, b) for b in builds)]
        return [f for f in files if os.path.isfile(f)][:MAX_FILES]

    def scan_workspace(self) -> None:
        start = time.perf_counter()
        files = self.list_workspace()
        files.sort(key=lambda f: (not f.endswith(".pxd"), f))
        self.workspace_files = files
        self._add_package_roots(files)
        for f in files:
            self.index(f)
        log.info("indexed %d files in %.1fs", len(files), time.perf_counter() - start)

    def _add_package_roots(self, files: list[str]) -> None:
        """Search the folders that hold the workspace's packages.

        Monorepos such as cudf and cuda-python keep several projects, some of
        them with namespace packages, so every folder with a project file
        counts too.
        """
        roots: set[str] = set()
        projects: dict[str, str | None] = {}
        for f in files:
            d = os.path.dirname(f)
            if self._is_package(d):
                roots.add(self.module_name(f)[1])
            top = self._project_dir(d, projects)
            if top:
                roots.add(top)
                if os.path.isdir(src := os.path.join(top, "src")):
                    roots.add(src)
        roots -= set(self._local_paths)
        self.search_paths = self._local_paths + sorted(roots) + self._other_paths
        self._modules.clear()

    def _project_dir(self, d: str, known: dict[str, str | None]) -> str | None:
        """The nearest folder at or above ``d`` with a Python project file."""
        visited = []
        found = None
        while d not in known:
            visited.append(d)
            if any(os.path.isfile(os.path.join(d, n)) for n in PROJECT_FILES):
                found = d
                break
            parent = os.path.dirname(d)
            if parent == d or d == self.root:
                break
            d = parent
        else:
            found = known[d]
        for v in visited:
            known[v] = found
        return found

    def names(self) -> dict[str, list[Symbol]]:
        """Every module-level name and member in the workspace's Cython files."""
        with self._lock:
            if self._names is None:
                self._names = {}
                for idx in self.cached():
                    if idx.kind != "py" and self.in_workspace(idx.path):
                        for sym in idx.walk():
                            self._names.setdefault(sym.name, []).append(sym)
            return self._names

    def _is_package(self, d: str) -> bool:
        if d not in self._packages:
            self._packages[d] = any(
                os.path.isfile(os.path.join(d, "__init__" + e)) for e in (".py", ".pxd", ".pyx")
            )
        return self._packages[d]

    def module_name(self, path: str) -> tuple[str, str]:
        """The dotted module name of ``path``, and the folder it is relative to."""
        for source, build in self.builds:
            if _within(path, build):
                path = os.path.join(source, os.path.relpath(path, build))
                break
        d = os.path.dirname(path)
        stem = os.path.basename(path).split(".", 1)[0]
        parts = [] if stem == "__init__" else [stem]
        while self._is_package(d):
            parts.insert(0, os.path.basename(d))
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
        return ".".join(parts), d

    def absolute(self, module: str, level: int, importer: str) -> str:
        """The absolute name of a relative import."""
        if not level:
            return module
        parts = self.module_name(importer)[0].split(".")
        if not os.path.basename(importer).startswith("__init__."):
            parts = parts[:-1]
        parts = parts[: max(len(parts) - (level - 1), 0)]
        return ".".join([p for p in parts if p] + ([module] if module else []))

    def find_module(self, dotted: str, from_path: str | None = None) -> ModuleFiles | None:
        if not dotted:
            return None
        first = self.module_name(from_path)[1] if from_path else None
        key = (dotted, first)
        now = time.monotonic()
        hit = self._modules.get(key)
        if hit is not None and (hit[1] is not None or now - hit[0] < NEGATIVE_CACHE_SECONDS):
            return hit[1]
        # Pure Python mode spells "cimport x" as "from cython.cimports import x".
        parts = dotted.removeprefix("cython.cimports.").split(".")
        found = None
        for root in ([first] if first else []) + self.search_paths:
            files = self._module_at(dotted, os.path.join(root, *parts))
            if files.sources:
                found = files
                break
            if files.package and found is None:
                found = files  # a namespace package: a later root may have its sources
        self._modules[key] = (now, found)
        return found

    def _module_at(self, dotted: str, base: str) -> ModuleFiles:
        files = ModuleFiles(dotted)
        for b in (base, *self.mirrors(base)):
            files.pxd = files.pxd or _source(b, "pxd")
            files.pyx = files.pyx or _source(b, "pyx")
            files.py = files.py or _source(b, "py")
        if files.pxd and not files.pyx:
            files.pyx = next(iter(_platform_pyx(base)), None)
        if os.path.isdir(base):
            files.package = base
            init = os.path.join(base, "__init__")
            files.pxd = files.pxd or _source(init, "pxd")
            files.pyx = files.pyx or _source(init, "pyx")
            files.py = files.py or _source(init, "py")
        return files

    def module_files(self, path: str) -> list[str]:
        """The .pxd, .pyx and .py files of the module that ``path`` belongs to."""
        stem = os.path.splitext(path)[0]
        for suffix in PLATFORM_SUFFIXES:
            base = stem.removesuffix(suffix)
            if base != stem and os.path.isfile(base + ".pxd") and not os.path.isfile(stem + ".pxd"):
                stem = base
                break
        stems = [stem, *self.mirrors(stem)]
        found = (
            next(filter(None, (_source(s, ext) for s in stems)), None)
            for ext in ("pxd", "pyx", "py")
        )
        out = [p for p in found if p]
        if not any(p.endswith(".pyx") for p in out):
            out += _platform_pyx(stem)
        return out

    def submodules(self, files: ModuleFiles) -> list[str]:
        return self._modules_in([files.package] if files.package else [], (".pxd", ".pyx", ".py"))

    def top_level_modules(self) -> list[str]:
        return self._modules_in(self.search_paths[:4], (".pxd", ".pyx"))

    def _modules_in(self, folders: list[str], exts: tuple[str, ...]) -> list[str]:
        names = set()
        for folder in folders:
            try:
                entries = os.listdir(folder)
            except OSError:
                continue
            for entry in entries:
                stem, ext = os.path.splitext(entry)
                if ext in exts and stem.isidentifier() and stem != "__init__":
                    names.add(stem)
                elif entry.isidentifier() and self._is_package(os.path.join(folder, entry)):
                    names.add(entry)
        return sorted(names)

    def find_include(self, from_path: str, name: str) -> str | None:
        folder = os.path.dirname(from_path)
        for d in [folder, *self.mirrors(folder), *self.search_paths]:
            if os.path.isfile(p := os.path.join(d, name)):
                return norm(p)
        return None

    def _note_includes(self, idx: ModuleIndex) -> None:
        for _, _, name in idx.includes:
            target = self.find_include(idx.path, name)
            if target:
                users = self._includers.setdefault(target, [])
                if idx.path not in users:
                    users.append(idx.path)

    def includers_of(self, pxi: str) -> list[str]:
        """The files that include ``pxi``, preferring .pyx and .pxd files."""
        pxi = norm(pxi)
        with self._lock:
            known = pxi in self._includers
        if not known:
            # Not indexed yet: index the files next to it that mention it.
            folder, name = os.path.split(pxi)
            for d in (folder, *self.mirrors(folder)):
                try:
                    entries = sorted(os.listdir(d))
                except OSError:
                    continue
                for entry in entries:
                    path = os.path.join(d, entry)
                    if not entry.endswith(CYTHON_EXTS) or path == pxi:
                        continue
                    try:
                        with open(path, encoding="utf-8", errors="replace") as f:
                            if name not in f.read():
                                continue
                    except OSError:
                        continue
                    self.index(path)
        with self._lock:
            users = list(self._includers.get(pxi, ()))
        return [u for u in users if not u.endswith(".pxi")] or users

    def find_header(self, from_path: str, name: str) -> str | None:
        for d in [os.path.dirname(from_path), *self._local_paths]:
            if os.path.isfile(p := os.path.join(d, name)):
                return norm(p)
        if self._headers is None:
            self._headers = {}
            for f in (_git_files(self.root, HEADER_PATTERNS) or []) if self.root else []:
                self._headers.setdefault(os.path.basename(f), []).append(norm(f))
        candidates = self._headers.get(os.path.basename(name), [])
        tail = "/" + name.replace("\\", "/")
        return next((c for c in candidates if c.replace("\\", "/").endswith(tail)), None) or (
            candidates[0] if candidates else None
        )
