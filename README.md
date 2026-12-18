# cython-lsp

A language server for Cython (`.pyx`, `.pxd`, `.pxi`), built on Cython's own parser.

It provides go to definition (`.pyx` implementation) and declaration (`.pxd`), hover,
references, completion, semantic highlighting, document/workspace symbols and syntax errors.

## Install

```sh
uv tool install git+https://github.com/ikrommyd/cython-lsp
```

This puts `cython-lsp` on your `PATH`. It talks LSP over stdio.

The server looks for cimported modules (numpy, libc, ...) in the project's `.venv`, then
the active virtualenv or conda env, then `python3` on `PATH`. To point it somewhere else,
use the `python` and `extraPaths` initialization options.

The editor extensions below are built from a clone of this repository
(`git clone https://github.com/ikrommyd/cython-lsp`). For development, `uv sync` sets up
everything, then `uv run pytest`.

## VS Code

```sh
cd editors/vscode
npm install && npm run package
code --install-extension cython-lsp.vsix
```

Settings: `cython-lsp.server.path`, `cython-lsp.python` (it defaults to the interpreter
selected in the Python extension) and `cython-lsp.extraPaths`. Disable other Cython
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
      "initialization_options": { "python": "/path/to/env/bin/python" }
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
})
vim.lsp.enable("cython_lsp")
```
