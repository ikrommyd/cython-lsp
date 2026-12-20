# Notes for agents

cython-lsp is a language server for Cython (`.pyx`, `.pxd`, `.pxi`) written in Python on
pygls. It indexes files with Cython's own parser (`Cython.Compiler`) and resolves names the
way Cython does: cimports, `.pxd`/`.pyx` pairs, includes, `cdef extern` blocks, C++ classes
and templates. It does no type inference beyond declared types. Editor clients for VS Code
and Zed live in `editors/`.

`ARCHITECTURE.md` explains the internals: the data model, how indexing works, the order of
name resolution, and how each feature is built. Read it before changing indexing,
resolution or module lookup.

## Commands

```sh
uv sync                                    # dev environment in .venv
uv run pytest                              # unit tests and a real stdio session
uv run coverage run -m pytest && uv run coverage combine && uv run coverage report
uv run ruff format . && uv run ruff check .
uv run ty check                            # type check
prek run --all-files                       # pre-commit hooks (ruff, ty, file checks)
uv run scripts/stress.py ~/src/cupy ~/src/pandas --python /path/to/env/bin/python
cython-lsp --log-level debug --log-file /tmp/cython-lsp.log   # server logs
```

## Layout

```
src/cython_lsp/
  server.py    LSP handlers (pygls), UTF-16 position conversion, diagnostics, main()
  lint.py      cython-lint as a subprocess on saved files
  tags.py      the cython-tags command: a ctags file, Cython files tagged by Cython's parser
  project.py   workspace files, search paths, module/include/header lookup, index cache
  analysis.py  name resolution and the features on top of it
  cyindex.py   indexer for .pyx/.pxd/.pxi on Cython's parser
  pyindex.py   indexer for .py files on ast, so that Python imports resolve
  model.py     Symbol, Binding, Scope, ModuleIndex
  textutil.py  helpers on source with strings and comments blanked out
tests/         test_analysis.py (fixture workspace), test_server.py (stdio session)
scripts/       stress.py, the analysis over whole real projects
editors/       vscode (TypeScript, .vsix) and zed (Rust/wasm, tree-sitter-cython)
```

## Testing

- `tests/test_analysis.py` writes a small workspace from the `FILES` dict. Use
  `at(env, file, needle, offset=...)` to run go to definition on some text, and
  `where(...)` to get `"path:line"` results. Append to fixture files rather than inserting,
  because existing assertions depend on line numbers.
- `scripts/stress.py` runs semantic tokens and go to definition on every identifier of real
  projects, and samples hover, completion and references. It reports crashes, slow files,
  the share of names resolved and the most common unresolved names. Test against shallow
  clones (`git clone --depth 1`) of cupy, nvmath-python, cuda-python, cudf, numpy, scipy,
  pandas, scikit-learn, scikit-image and statsmodels. Compare with the baseline in
  `ARCHITECTURE.md`.
- Pass `--python` to the stress script with an environment that has the projects'
  dependencies. Under `uv run`, `python3` on PATH is this repo's `.venv`, which has no
  numpy, so the numbers drop.

## Rules

- Keep ruff clean and pytest green. Behavior changes come with a test.
- Keep line and branch coverage at 100%: Cython's CI runs these tests to catch parser
  changes that break the server. Tests that run `cython-tags` need Universal Ctags and
  skip without it.
- After changing indexing or resolution, run the stress script on a few projects. It must
  not crash, and resolution must not drop.
- Support Python >= 3.10, Cython >= 3.0 and pygls >= 2.0. After touching parser or protocol
  code, also run `uv run --with cython==3.0.12 --with pygls==2.0.0 pytest`.
- Cython renames node classes between versions, so look them up with `getattr` (see
  `_DECLARATOR_WRAPPERS` in `cyindex.py`).
- Cython's parser has global state: only parse through `CythonIndexer`, which holds a lock.
- Inside the server, positions are 0-based lines and code-point columns. Only `server.py`
  converts to and from the client's UTF-16.
- Never reorder `TOKEN_TYPES`, only append to it: the order is part of the protocol.
- CI builds the editor extensions on Linux, macOS and Windows but does not test them. Keep
  `npm ci && npm run package` in `editors/vscode` and
  `cargo build --locked --release --target wasm32-wasip2` in `editors/zed` working.
- `Project.generation` changes whenever an index changes, and that clears the analyzer's
  memo. Cache only through `Analyzer._cached`, or something keyed on the generation.
- Some names stay unresolved by design, so don't chase them:
  - attributes of untyped Python objects;
  - keyword arguments of functions with no source (numpy, the stdlib, builtins);
  - compile-time names that the build passes in;
  - dependencies that aren't installed;
  - builtin modules such as `sys`.

## Style

- Plain, modern Python: f-strings, small functions, ruff rules from `pyproject.toml`
  (line length 100).
- Fully typed, except the tests, which stay untyped. Every function is annotated
  (ruff's `ANN` rules) and `ty check` must pass. Cython's parse tree has no types, so its nodes are `Node` (an alias of `Any`)
  in `cyindex.py`; narrow them with `isinstance`. Avoid `Any` and `cast` elsewhere.
- Comments only for what the code can't say: why something is done, or a Cython quirk.
  Short docstrings on public methods. No section banners, and no comments that restate
  the code.
- The build backend is hatchling. The version lives only in `pyproject.toml`.
- Commit messages are one short imperative line, for example
  "Resolve keyword arguments through **kwargs".
