# Notes for agents

cython-lsp is a language server for Cython (`.pyx`, `.pxd`, `.pxi`) written in Python on
top of pygls. It parses files with Cython's own parser (`Cython.Compiler`), builds an index
of declarations per file, and resolves names across files the way Cython does: cimports,
`.pxd`/`.pyx` pairs, includes, extern blocks, C++ classes and templates. There is no type
inference beyond declared types. Nobody reads this code but agents, so keep it correct,
tested and plain.

## Commands

```sh
uv sync                      # dev environment (.venv)
uv run pytest                # unit tests and a real stdio session
uv run ruff format . && uv run ruff check .
uv run scripts/stress.py ~/src/cupy ~/src/pandas --python /path/to/env/bin/python
cython-lsp --log-level debug --log-file /tmp/cython-lsp.log   # or CYTHON_LSP_LOG=debug
```

The server talks LSP over stdio. Every change must keep ruff clean and pytest green, and
should be checked with the stress script on real projects (see Testing).

## Layout

```
src/cython_lsp/
  server.py    LSP features (pygls), position encoding, diagnostics, entry point main()
  project.py   workspace files, module search paths, module/include/header lookup, index cache
  analysis.py  name resolution and every feature built on it (definition, hover, ...)
  cyindex.py   indexer for .pyx/.pxd/.pxi on Cython's parser
  pyindex.py   indexer for .py files on the ast module (for Python imports)
  model.py     data classes: Symbol, Binding, Scope, ModuleIndex
  textutil.py  text helpers on source with strings and comments blanked out
tests/         test_analysis.py (fixture workspace), test_server.py (stdio session)
scripts/       stress.py: runs the analysis over whole real projects
editors/vscode TypeScript client + TextMate grammar, packaged as a .vsix
editors/zed    Rust (wasm) extension + tree-sitter-cython queries
```

## How a request flows

1. `server.py` gets a request, calls `CythonServer.document(uri)`, which pushes the open
   buffer's text into `Project.set_open` and returns `Project.index(path, fresh=True)`.
2. Positions from the client are UTF-16; `from_client`/`to_client` convert them with pygls'
   position codec. Everything inside is 0-based lines and code-point columns.
3. The feature calls into `Analyzer` (`definition`, `hover`, `references`, `completions`,
   `semantic_tokens`), which returns `Symbol`, `ModuleRef` or `FileRef` targets.
4. `server.py` turns targets into LSP locations. Most handlers run in pygls threads
   (`@server.thread()`); the workspace scan runs in its own thread after `initialized`.

Initialization options: `python` (interpreter whose `sys.path` is searched) and
`extraPaths`. Diagnostics are Cython syntax errors only, debounced per document.

## Data model (model.py)

- `Symbol`: a declared name. `kind` is one of class, struct, union, enum, enummember,
  function, method, property, variable, parameter, typedef, fused, template, constant,
  module, import. `scope` is the tuple of enclosing class names, `qualname` adds the name.
  `type_name` is the declared type (or return type) as text, used for member lookup.
  `members` (by name) and `children` (in order, for the outline) hold class/struct
  members; `params` holds a function's parameters (also prototypes, function pointers and
  typedefs of function types). `local` symbols are never matched across files.
  `implicit` marks attributes known only from `self.x = ...`. `declaration` marks
  prototypes. `detail` is the source text of the declaration (hover, completion detail);
  `*args`/`**kwargs` parameters have that prefix in `detail`.
- `Binding`: a name bound by `import`/`cimport` (module, relative level, imported attr).
- `Scope`: a function body, or a transparent scope for a comprehension or lambda (spans
  the brackets around it, or the rest of its statement). Holds params, locals, bindings,
  `global` names, the class and the name of `self` for methods.
- `ModuleIndex`: one file. `symbols` (module level), `bindings`, `stars` (star imports),
  `includes`, `scopes`, `classes`, `defs` maps the (line, col) of every declaring name to
  its Symbol or Binding (how "the cursor is on a declaration" is detected), `errors`,
  `ok` (False when the file could not be parsed at all). `code`/`code_lines` are the text
  with strings and comments blanked (same offsets). Helpers: `position`/`offset`,
  `enclosing_bracket`, `scope_at(line)`, `class_at(line)`.

## Indexing (cyindex.py, pyindex.py)

`CythonIndexer.index` prepares the source before parsing:
- `include "x.pxi"` lines become `pass` and are recorded in `idx.includes`; includes are
  followed by the project instead of the parser.
- Compile-time `IF`/`ELIF` conditions become `IF 1:` so every branch is indexed, since the
  build's compile-time environment is unknown.
- On a syntax error the offending line is neutralized (or the previous code line, for
  indentation errors) and parsing retried, up to `_MAX_RECOVERY` times. The first error is
  reported as the diagnostic. `Project.index` keeps the last index that parsed (`_good`)
  so features keep working while the buffer is broken; `fresh=True` asks for the newest.
- The parser keeps global state: parse under `CythonIndexer.lock`, with
  `Errors.local_errors(ignore=True)`; `Errors.init_thread()` is needed on Cython 3.0.

`_Builder` walks the tree. Cython node positions are often the start of a statement, so
`locate` searches for the name itself from that position (40 lines at most). Notes:
- `visit` dispatches on node classes. Node class names differ between Cython versions:
  use `getattr` on `Cython.Compiler.Nodes` for anything renamed (see
  `_DECLARATOR_WRAPPERS`: `CConstDeclaratorNode` became `CQualifierDeclaratorNode`).
- `cvar`/`prototype` handle `cdef` variables and function prototypes; inside
  `cdef extern` blocks a lone name in a signature is a type, not a parameter.
- `function` makes a `Scope`; methods get `self_name` and the class as `self`'s type.
  Old-style `property x:` blocks attach their methods to the class.
- `expressions` binds comprehension targets, lambda parameters and walrus targets.
- `assign` declares names (class body → property, else variable), with annotation types;
  annotation-only statements (`x: int`) declare too. `self.x = ...` in methods adds an
  implicit attribute.
- `DEF NAME = ...` lines are indexed as `constant` symbols with a regex in `run`.

`pyindex.py` does the same for `.py` files with `ast`, enough for imports to resolve into
Python modules (classes, functions, module variables, parameters, `self` attributes).

## Project (project.py)

- Workspace files: `git ls-files` (tracked and untracked, ignore rules applied), else
  `os.walk` skipping `SKIP_DIRS`; capped at `MAX_FILES`. `.pxd` files are indexed first.
  Files inside build folders are never workspace files.
- Search paths, in order: root, root/src, package roots and project folders found in the
  workspace (monorepos like cudf and cuda-python keep several projects, some using
  namespace packages), `extraPaths`, Cython's `Includes` (libc, libcpp, cpython, ...),
  then `sys.path` of the interpreter: the `python` option, else `<root>/.venv`, else
  `python3` on PATH.
- `find_module(dotted, from_path)` returns `ModuleFiles` (pxd, pyx, py, package folder):
  first match over the importer's own root then the search paths; versioned pxd files
  (`__init__.cython-30.pxd`, via `Cython.Utils.find_versioned_file`); generated platform
  pairs (`foo.pxd` with `foo_linux.pyx`/`foo_windows.pyx`, `PLATFORM_SUFFIXES`); namespace
  packages; `cython.cimports.x` means `x`. Results are cached; misses expire after
  `NEGATIVE_CACHE_SECONDS`.
- Build folders: meson (`meson-info/meson-info.json`) and CMake (`CMakeCache.txt`) build
  folders under the root (depth 4) are found by `builds`, refreshed every 30 s.
  Templates (`.pyx.in`, `.pxi.in`, `.pyx.tp`) are generated into the build folder at the
  same relative path, so `mirrors(path)` maps a path between source and build folder and
  module, include and includer lookups also look there (`_module_at`, `module_files`,
  `find_include`, `includers_of`). `module_name` maps build paths back to the source tree.
- `index(path)` caches by mtime/size, or by document version for open buffers. Any new
  index bumps `generation`, which clears the analyzer's memo.
- `module_files(path)`: the pxd/pyx/py of one module. `includers_of(pxi)`: the files that
  include a `.pxi` (its names live in the includer's scope). `find_header`: C headers for
  `cdef extern from "x.h"` (go to definition on the header name).

## Analysis (analysis.py)

`Analyzer` holds a memo (`_cached`) keyed by tuples and cleared when
`Project.generation` changes. Name resolution, in order:
1. `lookup(idx, line, name)`: the scope chain at `line` (params, locals, bindings; stops
   at `global` names), then the class body when outside a function, then
   `module_lookup`.
2. `module_lookup`: symbols of `scope_indexes(idx)` (the file, its `.pxd` when it is a
   `.pyx`, included `.pxi` files, and for a `.pxi` the scope of its includer), then
   bindings, then star imports.
3. `resolve_binding`: a module (`ModuleRef`) or `module_member`. When nothing is found it
   returns a synthetic `import` symbol at the import line, so unresolvable imports still
   go somewhere. Inside `module_member` bindings are resolved without that fallback first,
   then star imports and submodules are tried, and only then the fallback.
4. Attribute chains: `textutil.chain_before` parses `a.b(c)[d].e` before the cursor into
   `Seg`s (name plus call/index suffix, or a `<T>x` cast). It returns `[]` for a plain
   name and `None` for something unfollowable (a literal, `x[0].y` on unknown types...).
   `resolve_chain` resolves the first segment by `lookup`, then `members` of each value:
   module members, class members (through `_class_group`, the same class in the pxd and
   pyx, and through base classes), or members of a variable's declared type
   (`resolve_type`, following typedef chains). `apply` turns a call of a class or of a
   function with a return type into that type.
5. `keyword_argument`: `f(name=...)` resolves to `f`'s parameter (constructors via
   `__init__`/`__cinit__`/`__new__`, struct fields for struct literals, base class methods
   when an override only takes `**kwargs`).

Features:
- `definition`: special lines first (`include`, `cdef extern from`, import lines and
  parenthesized multi-line `from x cimport (...)`), then declarations (`defs`: jump to the
  other half, pxd ↔ pyx), then `resolve_at`. `prefer(targets, "impl")` swaps pxd
  declarations for implementations; "decl" (LSP declaration) does the reverse. An
  attribute of an unknown type falls back to members with that name in the workspace
  (`fallback_member`).
- `references`: text search for the name in workspace files, each hit resolved and kept
  when its `_ref_key` matches (module + qualname, or exact position for local symbols).
- `completions`: module names on import lines, members after a dot, else scope names,
  builtin C types and Cython keywords.
- `semantic_tokens`: every identifier resolved (memoized per scope and chain), mapped by
  `_KIND_TOKEN` to `TOKEN_TYPES`; modifiers `declaration`, `readonly` (enum members, DEF
  constants), `defaultLibrary` (outside the workspace, builtin C types). The legend order
  is the protocol: append to `TOKEN_TYPES`, never reorder.

## Testing

- `tests/test_analysis.py` builds a workspace from the `FILES` dict (including a fake
  meson build folder) once per module. `at(env, file, needle, nth=0, offset=0, mode=...)`
  runs go to definition at the first occurrence of `needle` (plus `offset` characters);
  `where(targets, root)` turns results into `"relative/path:line"` (1-based). To cover a
  case, add the files to `FILES` and assert with `at`/`where`. Line numbers in existing
  assertions depend on the fixture text: append to fixture files, do not insert.
- `tests/test_server.py` starts the real server over stdio and checks UTF-16 positions,
  hover, semantic tokens and diagnostics.
- `scripts/stress.py` runs semantic tokens and definition on every identifier of real
  projects (hover, completion and references on a sample) and reports crashes, slow
  files, the share of names resolved and the most common unresolved names. Clone
  projects with `git clone --depth 1` and pass `--python` with an environment that has
  their dependencies (under `uv run`, `python3` on PATH is this repo's `.venv`, which
  has no numpy). Results at the time of writing, all without crashes: cupy 95.5%,
  nvmath-python 99.6%, cuda-python 94.8%, cudf 94.0%, numpy 94.8%, scipy 94.7%,
  pandas 93.3%, scikit-learn 94.7%, scikit-image 95.3%, statsmodels 98.3%. Any change
  must not crash, and should not lower these.
- What stays unresolved, by design: attributes of untyped Python objects, keyword
  arguments of functions without Cython or Python source (numpy, stdlib, builtins),
  compile-time names passed by the build (`IF CUPY_USE_CUDA_PYTHON`), uninstalled
  dependencies, builtin modules without source (`sys`, `math`).

## Editors

- VS Code (`editors/vscode`): `src/extension.ts` starts `cython-lsp` (setting, PATH, or
  `<python> -m cython_lsp`), passes the Python extension's interpreter as `python`, and
  contributes the `cython` language with a TextMate grammar. `npm install && npm run
  package` builds `cython-lsp.vsix`.
- Zed (`editors/zed`): `src/lib.rs` finds `cython-lsp` on the worktree's PATH or in
  `lsp.cython-lsp.binary`; `languages/cython` holds the tree-sitter-cython queries; the
  grammar commit is pinned in `extension.toml`. Zed needs
  `"semantic_tokens": "combined"` to show the server's highlighting.
- Neovim: no plugin, see the README snippet (filetype `pyrex`).

## Conventions

- Python >= 3.10, Cython >= 3.0, pygls >= 2.0. Check compatibility with
  `uv run --with cython==3.0.12 --with pygls==2.0.0 pytest` after touching parser or
  protocol code.
- Ruff with the rules in `pyproject.toml`, line length 100. Modern typing, f-strings,
  walrus where it reads better.
- Comments only for what the code cannot say (why, or a Cython quirk). Short docstrings
  on public methods. No section banners, no comments restating the code.
- Behavior changes come with a test in `tests/test_analysis.py` and a stress run.
- Build backend is hatchling; the version lives in `pyproject.toml` only.
- Commits: one short line, imperative ("Resolve keyword arguments through **kwargs").
