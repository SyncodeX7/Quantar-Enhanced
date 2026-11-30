"""Static type checking for ``qtr check``.

Quantar sources are mirrored into a temporary tree of ordinary Python files,
with custom operators replaced by position-preserving placeholders.  Mypy then
type-checks that mirror, and diagnostics are mapped back to the original
``.qtr``/``.py`` paths.  Nothing from the checked project is imported or run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import hashlib
import os
import re
import sys
import tempfile

from . import ast_builder

_STUB_MODULE = "_quantar_check_stubs"
_STUB_NAMES = (
    "__quantar_apply__",
    "__quantar_install_import_hook__",
    "_quantar_backend",
    "_quantar_use_rust_physics",
)

_OUTPUT = re.compile(
    r"^(?P<path>.+?):(?P<line>\d+)(?::(?P<col>\d+))?:\s*"
    r"(?P<severity>error|warning|note):\s*(?P<message>.*)$"
)


@dataclass(frozen=True)
class TypeIssue:
    """A type-checker diagnostic mapped back to a checked source file."""

    path: Path
    message: str
    line: int | None = None


def _common_root(paths: Sequence[Path]) -> Path:
    """Return a stable mirror root for a set of source files."""
    parents = [str(path.resolve().parent) for path in paths]
    try:
        return Path(os.path.commonpath(parents)).resolve()
    except ValueError:
        return Path.cwd().resolve()


def _relative_target(path: Path, root: Path) -> Path:
    """Return the mirror path for a source file."""
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError:
        relative = Path(resolved.name)
    return relative.with_suffix(".py")


def _stub_source() -> str:
    lines = ["from typing import Any", ""]
    lines.extend(f"{name}: Any" for name in _STUB_NAMES)
    return "\n".join(lines) + "\n"


def _is_module_bound(source: str, name: str) -> bool:
    """Return whether ``name`` already has a module-level binding."""
    escaped = re.escape(name)
    patterns = (
        rf"^from\s+\S+\s+import\s+[^\n]*\b{escaped}\b",
        rf"^import\s+[^\n]*\b{escaped}\b",
        rf"^{escaped}\s*(?::[^=\n]+)?=",
        rf"^{escaped}\s*:\s*[^=\n]+$",
        rf"^(?:async\s+)?def\s+{escaped}\b",
        rf"^class\s+{escaped}\b",
    )
    return any(
        re.search(pattern, source, re.MULTILINE) is not None
        for pattern in patterns
    )


def _inject_runtime_stubs(source: str) -> str:
    """Make Quantar's injected runtime helpers visible to the type checker.

    The imports are appended, and therefore cannot shift diagnostic lines, and
    they sit behind ``TYPE_CHECKING`` so they describe names the runner injects
    rather than changing the mirrored program's runtime meaning.
    """
    missing = [name for name in _STUB_NAMES if not _is_module_bound(source, name)]
    if not missing:
        return source

    lines = [
        "",
        "from typing import TYPE_CHECKING as _QuantarTypeCheckingForCheck",
        "if _QuantarTypeCheckingForCheck:",
    ]
    lines.extend(
        f"    from {_STUB_MODULE} import {name} as {name}" for name in missing
    )
    return source.rstrip("\r\n") + "\n" + "\n".join(lines) + "\n"


def _mirror_sources(sources: Sequence[Path], mirror_root: Path, common_root: Path) -> dict[str, Path]:
    """Write position-preserving Python mirrors and return path mappings."""
    mapping: dict[str, Path] = {}
    for source_path in sources:
        text = source_path.read_text(encoding="utf-8")
        if source_path.suffix.lower() == ".qtr":
            text = ast_builder.python_compatible_source(text)
        target = mirror_root / _relative_target(source_path, common_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_inject_runtime_stubs(text), encoding="utf-8")
        mapping[os.path.normcase(str(target.resolve()))] = source_path
    return mapping


def _python_version() -> str:
    """Return a Python version mypy is willing to type-check against."""
    try:
        from mypy.defaults import PYTHON3_VERSION_MIN

        minimum = tuple(PYTHON3_VERSION_MIN)
    except ImportError:
        minimum = (3, 10)
    current = (sys.version_info.major, sys.version_info.minor)
    major, minor = max(current, minimum)
    return f"{major}.{minor}"


def _cache_digest(targets: Sequence[Path]) -> str:
    """Return a stable key for a source set, interpreter, and Python target."""
    digest = hashlib.sha256()
    digest.update(sys.executable.encode("utf-8"))
    digest.update(_python_version().encode("ascii"))
    for path in targets:
        digest.update(str(path.resolve()).encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(path.read_bytes())
        except OSError:
            digest.update(b"<unreadable>")
        digest.update(b"\0")
    return digest.hexdigest()[:24]


def _parse_output(output: str, mapping: dict[str, Path]) -> list[TypeIssue]:
    """Parse mypy diagnostics and map them back to original sources."""

    issues: list[TypeIssue] = []
    seen: set[tuple[str, int | None, str]] = set()

    for raw_line in output.splitlines():
        match = _OUTPUT.match(raw_line.strip())
        if match is None or match.group("severity") == "note":
            continue

        key = os.path.normcase(
            str(Path(match.group("path")).expanduser().resolve())
        )
        original = mapping.get(key)
        if original is None:
            continue

        message = f"type error: {match.group('message').strip()}"
        line = int(match.group("line")) or None
        identity = (str(original), line, message)

        if identity not in seen:
            seen.add(identity)
            issues.append(TypeIssue(original, message, line))

    return issues


def type_check_sources(sources: Sequence[Path], *, skip: frozenset[Path] = frozenset()) -> list[TypeIssue]:
    """Type-check reachable sources without importing or executing them."""
    targets = [
        path.resolve()
        for path in sources
        if path.resolve() not in skip and path.suffix.lower() in {".qtr", ".py"}
    ]
    if not targets:
        return []

    try:
        from mypy.api import run
    except ImportError:
        return [
            TypeIssue(
                targets[0],
                "type checker unavailable: mypy is required for qtr check",
            )
        ]

    root = Path(tempfile.gettempdir()) / "quantar-typecheck" / _cache_digest(targets)
    root.mkdir(parents=True, exist_ok=True)
    config = root / "mypy.ini"
    config.write_text("[mypy]\n", encoding="utf-8")
    (root / f"{_STUB_MODULE}.pyi").write_text(_stub_source(), encoding="utf-8")

    mapping = _mirror_sources(targets, root, _common_root(targets))

    arguments = [
        "--config-file",
        str(config),
        "--cache-dir",
        str(root / "cache"),
        "--no-error-summary",
        "--show-column-numbers",
        "--no-pretty",
        "--ignore-missing-imports",
        "--follow-imports=silent",
        "--check-untyped-defs",
        "--namespace-packages",
        "--explicit-package-bases",
        "--python-executable",
        sys.executable,
        "--python-version",
        _python_version(),
    ]
    arguments.extend(str(target) for target in sorted(mapping))

    previous_mypypath = os.environ.get("MYPYPATH")
    os.environ["MYPYPATH"] = (
        f"{root}{os.pathsep}{previous_mypypath}"
        if previous_mypypath
        else str(root)
    )
    try:
        stdout, stderr, exit_code = run(arguments)
    finally:
        if previous_mypypath is None:
            os.environ.pop("MYPYPATH", None)
        else:
            os.environ["MYPYPATH"] = previous_mypypath

    output = f"{stdout}\n{stderr}"
    issues = _parse_output(output, mapping)
    if exit_code not in (0, 1) and not issues:
        detail = output.strip().replace("\n", " ")[:300]
        issues.append(TypeIssue(targets[0], f"type checker failed: {detail}"))
    return issues


__all__ = ["TypeIssue", "type_check_sources"]
