# Quantar Language Support

> **AI-assisted docs.** Parts of this page were drafted or edited with AI
> assistance. The project creator reviews and maintains the final text; see
> [the AI notice](../website/docs/ai-notice.md).

VS Code support for Quantar's `.qtr` and `.quantar` files.

## Features

- Python syntax highlighting for `.qtr` and `.quantar` files, including binary
  and unary operators and built-in symbolic gates such as `<->`, `<-i->`,
  `<-s->`, and `~[x]`.
- Hover, completion, diagnostics, and semantic highlighting for binary/unary
  operators and built-in gates.
- `Quantar: Check Program` runs `python -m lang_systems.runner check <file>` on
  the active file and its local imports, including parser, compile-time,
  undefined-name, and mypy-backed type diagnostics. Errors from `[CHECK] ERROR`
  output are shown as diagnostics.
- Python-language hover, completions, definitions, references, type definitions,
  implementations, and signature help through Pylance.

For Pylance, the extension creates a temporary Python mirror under the
workspace in `.quantar-pylance-mirrors/` and replaces binary/unary Quantar
operators with position-preserving Python placeholders. Results map back to the
original `.qtr` document, so Python language features work directly on Quantar
sources; inferred types for expressions using custom operators are approximate.

## Setup

Install the extension, then install Quantar with its LSP support in the Python
interpreter selected by the VS Code Python extension:

```powershell
python -m pip install "quantar[lsp]"
```

`mypy` is a core Quantar dependency, so the check command has its type checker
without an extra extension-side install step.

For development from a Quantar checkout, run this at the project root instead:

```powershell
python -m pip install -e ".[lsp]"
cd extension
npm install
```

Open the project root in VS Code and press F5 to launch the extension host.

## Custom operators

Set `QUANTAR_OPERATOR_MODULES` to a comma-separated list of Python modules that
register binary or unary operators. The language server imports these modules
at startup so hover, completion, diagnostics, and highlighting include them.
Built-in symbolic gates are recognized without any configuration.
