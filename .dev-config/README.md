# Tool configuration

Ruff and Pyright settings for the whole repository. The commands that use them are in the
main README's [Development](../README.md#development) section:

```bash
make check      # format-check + lint + typecheck, read-only
make format     # ruff check --fix, then ruff format
```

The settings live in this folder rather than in `pyproject.toml`, which only holds two
pointers:

```toml
[tool.ruff]
extend = ".dev-config/ruff.toml"

[tool.pyright]
extends = ".dev-config/pyrightconfig.json"
```

Both tools follow these on their own, so `ruff`, `pyright`, the `Makefile`, pre-commit,
and editor language servers all work with no extra flags.

**NOTICE** that the two files resolve relative paths **differently**:

| file | paths resolve against | so `include`/`exclude` are written as |
| --- | --- | --- |
| `.dev-config/ruff.toml` | the project root | `dataset`, `.venv`, … |
| `.dev-config/pyrightconfig.json` | **its own directory** | `../dataset`, `../.venv`, … |

If you drop the `../` prefixes in the Pyright config it will match nothing, analyze
**zero files, and still exit 0** — a passing check that verified nothing. Keep the
prefixes when editing that file.
