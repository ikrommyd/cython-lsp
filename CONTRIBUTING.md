# Contributing

Bug reports, feature requests and pull requests are all welcome. Please file them as
[issues](https://github.com/ikrommyd/cython-lsp/issues) and pull requests on GitHub.

## Reporting a bug

Please include:

- the editor and how you installed the server, plus the output of `cython-lsp --version`
  and your Cython version;
- a small snippet that shows the problem, or a link to the public project and the file
  and line;
- what you expected, and what happened instead;
- the server log, if there is an error. Start the server with
  `--log-level debug --log-file /tmp/cython-lsp.log` (in VS Code, add those to
  `cython-lsp.server.args`).

For a wrong or missing go to definition, the most useful thing is the line you were on,
plus what that name should resolve to.

## Pull requests

Fork the repository on GitHub, then work on a branch of your fork:

```sh
git clone git@github.com:<you>/cython-lsp.git && cd cython-lsp
git switch -c my-fix
uv sync
uv tool install prek    # or: uv tool install pre-commit
prek install            # or: pre-commit install
uv run pytest
```

The hooks run ruff, ty and a few file checks on every commit. To run them on all files, use
`prek run --all-files`.

- `ARCHITECTURE.md` explains how the server works, and `AGENTS.md` lists the rules the
  code follows. Both are short.
- Add a test for the bug or feature in `tests/test_analysis.py`. The helpers at the top
  of that file make most cases a few lines.
- Coverage stays at 100%, lines and branches. Check it with
  `uv run coverage run -m pytest && uv run coverage combine && uv run coverage report`.
- If you change how names are resolved, run `scripts/stress.py` on a real project or two
  (for example cupy, pandas or scikit-learn) and make sure nothing crashes and nothing
  resolves worse than before.
- Keep pull requests focused, one fix or feature each.
