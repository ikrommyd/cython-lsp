# cython-lsp

A language server for Cython (`.pyx`, `.pxd`, `.pxi`), built on Cython's own parser.

It provides go to definition (`.pyx` implementation) and declaration (`.pxd`), hover,
references, completion, semantic highlighting, document/workspace symbols and syntax errors.

It can also run [cython-lint](https://github.com/MarcoGorelli/cython-lint) when a file is
opened or saved. This is off by default; turn it on with the `lint` initialization option,
as shown for each editor below. cython-lint reads `[tool.cython-lint]` from your
`pyproject.toml`.

## Install

```sh
uv tool install cython-lsp
```

This puts `cython-lsp` on your `PATH`. It talks LSP over stdio.

The server looks for cimported modules (numpy, libc, ...) in the project's `.venv`, then
the active virtualenv or conda env, then `python3` (`python` on Windows) on `PATH`. To
point it somewhere else, use the `python` and `extraPaths` initialization options.

The editor extensions below are built from `editors/`, which is in a clone of this
repository (`git clone https://github.com/ikrommyd/cython-lsp`) and in the sdist on PyPI
(`pip download --no-deps --no-binary :all: cython-lsp`, then unpack the `.tar.gz`). For
development, `uv sync` sets up everything, then `uv run pytest`.

## Tags for Vim and Neovim

The install also provides `cython-tags`, which writes a `tags` file for the repository
you run it in. It needs [Universal Ctags](https://ctags.io). Cython files are tagged with
Cython's parser and everything else with ctags. `.pxd` declarations that the `.pyx`
defines are left out, so CTRL-] lands on the implementation.

```sh
cd your/repo && cython-tags
```

Neovim's CTRL-] asks the language server first and falls back to the `tags` file.

## VS Code

```sh
cd editors/vscode
npm install && npm run package
code --install-extension cython-lsp.vsix
```

Settings: `cython-lsp.server.path`, `cython-lsp.python` (it defaults to the interpreter
selected in the Python extension), `cython-lsp.extraPaths` and `cython-lsp.lint` (set it
to `true` for cython-lint). Disable other Cython
extensions, since they define the same language.

## Zed

Install Rust with rustup and run `rustup target add wasm32-wasip2`. Then, in Zed, run
`zed: install dev extension` and pick `editors/zed`. Uninstall the `cython` extension if you
have it.

Zed turns semantic highlighting off by default. To turn it on, and to pass options, add
this to `settings.json`:

```json
{
  "languages": { "Cython": { "semantic_tokens": "combined" } },
  "lsp": {
    "cython-lsp": {
      "initialization_options": { "python": "/path/to/env/bin/python", "lint": true }
    }
  }
}
```

## Neovim

```lua
vim.lsp.config("cython_lsp", {
  cmd = { "cython-lsp" },
  filetypes = { "pyrex" },
  root_markers = { "pyproject.toml", "setup.py", ".git" },
  init_options = { lint = true }, -- cython-lint on open and save
})
vim.lsp.enable("cython_lsp")
```
