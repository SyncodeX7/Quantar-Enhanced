"""Static project checking for Quantar programs.

This module powers ``qtr check``. It walks the local module graph, parses and
compiles every reachable source file, and reports errors without executing any
of the checked code. The CLI stays thin; editor extensions can also call
:func:`check_project` directly and format :class:`CheckIssue` objects however
they need.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence
from itertools import chain
import ast
import builtins
import importlib.util
import linecache
import re
import tokenize

from . import ast_builder
from .imports import iter_import_statements, resolve_import_name
from .operators import register_declared_operators
from .type_check import type_check_sources

_SOURCE_SUFFIXES = {".qtr", ".py"}

# Names supplied by Python itself or by Quantar's lowering/runtime layer rather
# than by an assignment or import in the checked source file.
_RUNTIME_GLOBAL_NAMES = frozenset(
    {
        "__annotations__",
        "__builtins__",
        "__cached__",
        "__debug__",
        "__doc__",
        "__file__",
        "__loader__",
        "__name__",
        "__package__",
        "__path__",
        "__spec__",
        "__quantar_apply__",
        "__quantar_install_import_hook__",
        "_quantar_backend",
        "_quantar_use_rust_physics",
    }
)
_BUILTIN_NAMES = frozenset(dir(builtins)) | _RUNTIME_GLOBAL_NAMES

# These constructs can introduce names that are impossible to see statically.
# A module using them is intentionally skipped by the undefined-name pass.
_DYNAMIC_NAME_CALLS = frozenset(
    {"exec", "eval", "globals", "locals", "vars", "setattr", "delattr", "__import__"}
)


@dataclass(frozen=True)
class CheckIssue:
    """A single problem found while checking a project."""

    path: Path
    message: str
    line: int | None = None

    def format(self) -> str:
        """Return a cargo-style ``file:line: message`` description."""
        location = str(self.path)
        if self.line is not None:
            location = f"{location}:{self.line}"
        return f"{location}: {self.message}"


class QuantarCheckError(Exception):
    """Raised when a static check finds one or more errors."""

    def __init__(self, issues: Sequence[CheckIssue]):
        self.issues = tuple(issues)
        super().__init__(f"{len(self.issues)} check error(s)")


@dataclass(frozen=True)
class CheckReport:
    """Summary of a completed static check."""

    checked: tuple[Path, ...]
    issues: tuple[CheckIssue, ...]


# ---------------------------------------------------------------------------
# Module resolution
# ---------------------------------------------------------------------------


def _check_roots(path: Path) -> list[Path]:
    """Return search roots for resolving a source file's local imports."""
    directory = path.parent.resolve()
    roots = [directory]
    while (directory / "__init__.qtr").is_file() or (directory / "__init__.py").is_file():
        directory = directory.parent
        if directory not in roots:
            roots.append(directory)

    cwd = Path.cwd().resolve()
    if cwd not in roots:
        try:
            path.resolve().relative_to(cwd)
        except ValueError:
            pass
        else:
            roots.append(cwd)
    return roots


def _module_name_for(path: Path, roots: Sequence[Path]) -> str:
    """Derive a dotted module name by using the longest matching root."""
    resolved = path.resolve()
    best: list[str] = []
    for root in roots:
        try:
            relative = resolved.relative_to(root)
        except ValueError:
            continue
        parts = list(relative.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts.pop()
        if parts and len(parts) > len(best):
            best = parts
    return ".".join(best) if best else resolved.stem


def _local_module_path(module_name: str, roots: Sequence[Path]) -> Path | None:
    """Return the local ``.qtr`` or ``.py`` file for ``module_name``."""
    if not module_name:
        return None
    parts = module_name.split(".")
    for root in roots:
        base = root.joinpath(*parts)
        candidates = (base.with_suffix(".qtr"), base.with_suffix(".py"), base / "__init__.qtr", base / "__init__.py")
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
    return None


def _package_for_source(path: Path, roots: Sequence[Path]) -> str:
    """Return the package name to use for a source file's relative imports."""
    module_name = _module_name_for(path, roots)
    if path.name.startswith("__init__."):
        return module_name
    return module_name.rpartition(".")[0]


def _parent_modules(module_name: str) -> list[str]:
    """Return the parent packages named by a dotted module path."""
    parts = module_name.split(".")
    return [".".join(parts[:depth]) for depth in range(1, len(parts))]


def _import_line(source: str, needle: str) -> int | None:
    """Find the source line that mentions ``needle`` for error locations."""
    for number, line in enumerate(source.splitlines(), 1):
        if needle in line:
            return number
    return None


def _module_outside_local_exists(module_name: str) -> bool:
    """Return whether the top-level name is importable outside local sources."""
    top_level = module_name.split(".")[0]
    if not top_level:
        return False
    try:
        return importlib.util.find_spec(top_level) is not None
    except (ImportError, ValueError):
        return False


def _resolve_required_module(module_name: str, path: Path, roots: Sequence[Path], issues: list[CheckIssue], line: int | None = None) -> Path | None:
    """Resolve a required module, recording an issue when it cannot be found."""
    local_path = _local_module_path(module_name, roots)
    if local_path is not None:
        return local_path

    top_level = module_name.split(".")[0]
    if _local_module_path(top_level, roots) is not None:
        # A local package must contain the requested submodule; a top-level
        # match alone would hide `import pkg.missing` in a local `pkg`.
        issues.append(CheckIssue(path, f"cannot resolve import {module_name!r}", line))
    elif not _module_outside_local_exists(module_name):
        issues.append(CheckIssue(path, f"cannot resolve import {module_name!r}", line))
    return None


# ---------------------------------------------------------------------------
# Import and export analysis
# ---------------------------------------------------------------------------


def _assigned_names(target: ast.expr) -> set[str]:
    """Return the names bound by an assignment target."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for element in target.elts:
            names.update(_assigned_names(element))
        return names
    if isinstance(target, ast.Starred):
        return _assigned_names(target.value)
    return set()


def _exported_names(path: Path) -> set[str] | None:
    """Return top-level exported names, or ``None`` when exports are dynamic."""
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast_builder.parse_ast(source, str(path))
    except Exception:
        return None

    names: set[str] = set()
    dynamic = False

    def collect(statements: Sequence[ast.stmt]) -> None:
        nonlocal dynamic
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(statement.name)
                if statement.name == "__getattr__":
                    dynamic = True
            elif isinstance(statement, ast.Assign):
                for target in statement.targets:
                    names.update(_assigned_names(target))
            elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
                names.update(_assigned_names(statement.target))
            elif isinstance(statement, (ast.Import, ast.ImportFrom)):
                if any(alias.name == "*" for alias in statement.names):
                    dynamic = True
                for alias in statement.names:
                    names.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(statement, ast.If):
                collect(statement.body)
                collect(statement.orelse)
            elif isinstance(statement, ast.Try):
                collect(statement.body)
                collect(statement.orelse)
                collect(statement.finalbody)
                for handler in statement.handlers:
                    collect(handler.body)
            elif isinstance(statement, (ast.With, ast.AsyncWith)):
                collect(statement.body)
            elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                called = statement.value.func
                if isinstance(called, ast.Name) and called.id in {"setattr", "globals", "locals"}:
                    dynamic = True

    collect(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__all__":
            dynamic = True

    if dynamic:
        return None
    return names


def _analyze_imports(source: str, path: Path, roots: Sequence[Path], package: str, issues: list[CheckIssue]) -> list[Path]:
    """Resolve imports and return local dependencies that still need checking."""
    dependencies: list[Path] = []

    for statement in iter_import_statements(source):
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                found = _resolve_required_module(alias.name, path, roots, issues, _import_line(source, alias.name))
                if found is not None:
                    dependencies.append(found)
                for parent in _parent_modules(alias.name):
                    parent_path = _local_module_path(parent, roots)
                    if parent_path is not None:
                        dependencies.append(parent_path)
            continue

        try:
            base = resolve_import_name(statement, package or None)
        except ImportError as error:
            issues.append(CheckIssue(path, str(error), _import_line(source, "import")))
            continue
        if not base:
            continue

        base_path = _resolve_required_module(base, path, roots, issues, _import_line(source, base))
        if base_path is not None:
            dependencies.append(base_path)
        for parent in _parent_modules(base):
            parent_path = _local_module_path(parent, roots)
            if parent_path is not None:
                dependencies.append(parent_path)

        for alias in statement.names:
            if alias.name == "*":
                continue
            child_path = _local_module_path(f"{base}.{alias.name}", roots)
            if child_path is not None:
                dependencies.append(child_path)
                continue
            if base_path is None:
                continue
            exported = _exported_names(base_path)
            if exported is not None and alias.name not in exported:
                issues.append(CheckIssue(path, f"module {base!r} has no exported name {alias.name!r}", _import_line(source, alias.name)))

    return dependencies


# ---------------------------------------------------------------------------
# Syntax checking
# ---------------------------------------------------------------------------


def _cache_source(source_name: str, source_code: str) -> None:
    """Keep source lines available to reported errors."""
    source_lines = source_code.splitlines(keepends=True)
    linecache.cache[source_name] = (len(source_code), None, source_lines, source_name)


# ---------------------------------------------------------------------------
# Undefined-name analysis
# ---------------------------------------------------------------------------


@dataclass
class _NameScope:
    """One Python lexical scope used by the undefined-name pass."""

    kind: str
    parent: _NameScope | None = None
    bindings: set[str] = field(default_factory=set)
    globals: set[str] = field(default_factory=set)
    nonlocals: set[str] = field(default_factory=set)


def _type_param_names(node: ast.AST) -> list[str]:
    """Return PEP 695 type-parameter names declared by ``node``."""
    names: list[str] = []
    for parameter in getattr(node, "type_params", ()) or ():
        name = getattr(parameter, "name", None)
        if isinstance(name, str):
            names.append(name)
    return names


def _type_param_expressions(node: ast.AST) -> list[ast.expr]:
    """Return bounds/defaults attached to PEP 695 type parameters."""
    expressions: list[ast.expr] = []
    for parameter in getattr(node, "type_params", ()) or ():
        for attribute in ("bound", "default"):
            value = getattr(parameter, attribute, None)
            if isinstance(value, ast.expr):
                expressions.append(value)
    return expressions


def _argument_names(arguments: ast.arguments | None) -> list[str]:
    """Return every parameter name bound by an argument list."""
    if arguments is None:
        return []
    parameters = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    if arguments.vararg is not None:
        parameters.append(arguments.vararg)
    if arguments.kwarg is not None:
        parameters.append(arguments.kwarg)
    return [parameter.arg for parameter in parameters]


def _argument_expressions(arguments: ast.arguments | None) -> list[ast.expr]:
    """Return annotations and defaults evaluated outside a function scope."""
    if arguments is None:
        return []
    expressions: list[ast.expr] = list(arguments.defaults)
    expressions.extend(default for default in arguments.kw_defaults if default is not None)
    parameters = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    if arguments.vararg is not None:
        parameters.append(arguments.vararg)
    if arguments.kwarg is not None:
        parameters.append(arguments.kwarg)
    for parameter in parameters:
        if parameter.annotation is not None:
            expressions.append(parameter.annotation)
    return expressions


def _outer_expressions(node: ast.AST) -> list[ast.expr]:
    """Return expressions evaluated in the scope around a nested scope."""
    expressions: list[ast.expr] = []
    for attribute in ("decorator_list", "bases"):
        expressions.extend(getattr(node, attribute, ()) or ())
    for keyword in getattr(node, "keywords", ()) or ():
        expressions.append(keyword.value)
    expressions.extend(_argument_expressions(getattr(node, "args", None)))
    returns = getattr(node, "returns", None)
    if isinstance(returns, ast.expr):
        expressions.append(returns)
    expressions.extend(_type_param_expressions(node))
    return expressions


def _source_is_dynamic(tree: ast.AST) -> bool:
    """Return whether a source file can bind names outside static analysis."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
            return True
        if not isinstance(node, ast.Call):
            continue
        called: str | None = None
        if isinstance(node.func, ast.Name):
            called = node.func.id
        elif isinstance(node.func, ast.Attribute):
            called = node.func.attr
        if called in _DYNAMIC_NAME_CALLS:
            return True
    return False


class _BindingCollector(ast.NodeVisitor):
    """Collect names bound by one lexical scope, ignoring nested scope bodies."""

    def __init__(self, scope: _NameScope):
        self.scope = scope

    def _add(self, name: str | None) -> None:
        if name:
            self.scope.bindings.add(name)

    def _add_type_params(self, node: ast.AST) -> None:
        for name in _type_param_names(node):
            self._add(name)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._add(node.id)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._add(alias.asname or alias.name.split(".")[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self._add(alias.asname or alias.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._add(node.name)
        self._add_type_params(node)
        for expression in _outer_expressions(node):
            self.visit(expression)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
        self._add(node.name)
        self._add_type_params(node)
        for expression in _outer_expressions(node):
            self.visit(expression)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._add(node.name)
        self._add_type_params(node)
        for expression in _outer_expressions(node):
            self.visit(expression)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expression in _outer_expressions(node):
            self.visit(expression)

    def visit_Global(self, node: ast.Global) -> None:
        self.scope.globals.update(node.names)
        if self.scope.kind != "module":
            self.scope.bindings.difference_update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.scope.nonlocals.update(node.names)
        self.scope.bindings.difference_update(node.names)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._add(node.name)
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        self._add(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        self._add(node.name)
        self.generic_visit(node)

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        self._add(node.rest)
        self.generic_visit(node)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self._add_type_params(node)
        self.generic_visit(node)


class _NameResolver(ast.NodeVisitor):
    """Resolve visible name loads and record unresolved global names."""

    def __init__(self, analyzer: _UndefinedNameAnalyzer, scope: _NameScope):
        self.analyzer = analyzer
        self.scope = scope

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._check(node.id, getattr(node, "lineno", None))

    def _check(self, name: str, line: int | None) -> None:
        if not self.analyzer.is_defined(self.scope, name):
            self.analyzer.report(name, line)

    def _resolve_outer(self, node: ast.AST) -> None:
        scope = _NameScope("type_params", self.scope)
        scope.bindings.update(_type_param_names(node))
        resolver = _NameResolver(self.analyzer, scope)
        for expression in _outer_expressions(node):
            resolver.visit(expression)

    def _resolve_child_scope(self, node: ast.AST, kind: str, body: ast.AST | Sequence[ast.AST]) -> None:
        child = _NameScope(kind, self.scope)
        for name in _argument_names(getattr(node, "args", None)):
            child.bindings.add(name)
        for name in _type_param_names(node):
            child.bindings.add(name)

        statements = list(body) if isinstance(body, (list, tuple, Sequence)) else [body]

        collector = _BindingCollector(child)
        for statement in statements:
            collector.visit(statement)
        resolver = _NameResolver(self.analyzer, child)
        for statement in statements:
            resolver.visit(statement)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._resolve_outer(node)
        self._resolve_child_scope(node, "function", node.body)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
        self._resolve_outer(node)
        self._resolve_child_scope(node, "async_function", node.body)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._resolve_outer(node)
        self._resolve_child_scope(node, "class", node.body)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._resolve_outer(node)
        self._resolve_child_scope(node, "lambda", node.body)


class _UndefinedNameAnalyzer:
    """Find global name loads that no scope, import, or builtin can satisfy."""

    def __init__(self, tree: ast.AST, path: Path):
        self.tree = tree
        self.path = path
        self.root = _NameScope("module")
        self.dynamic = _source_is_dynamic(tree)
        self.issues: dict[tuple[str, int | None], CheckIssue] = {}

    def run(self) -> list[CheckIssue]:
        if self.dynamic:
            return []

        body = getattr(self.tree, "body", [])
        collector = _BindingCollector(self.root)
        for statement in body:
            collector.visit(statement)
        resolver = _NameResolver(self, self.root)
        for statement in body:
            resolver.visit(statement)
        return list(self.issues.values())

    def is_defined(self, scope: _NameScope, name: str) -> bool:
        if name in scope.globals:
            return self._module_defines(name)
        if name in scope.nonlocals:
            # CPython rejects an unsatisfied `nonlocal` while compiling, so a
            # valid program already has a binding somewhere in the chain.
            return True

        current: _NameScope | None = scope
        while current is not None:
            # Class namespaces are not visible to nested functions or classes.
            if current.kind == "class" and current is not scope:
                current = current.parent
                continue
            if name in current.bindings:
                return True
            current = current.parent
        return self._module_defines(name)

    def _module_defines(self, name: str) -> bool:
        return name in self.root.bindings or name in _BUILTIN_NAMES

    def report(self, name: str, line: int | None) -> None:
        key = (name, line)
        if key not in self.issues:
            self.issues[key] = CheckIssue(self.path, f"undefined name {name!r}", line)


def _undefined_name_issues(tree: ast.AST, path: Path) -> list[CheckIssue]:
    """Return undefined-name issues for one parsed source tree."""
    return _UndefinedNameAnalyzer(tree, path).run()


def _dynamic_source_paths(sources: Sequence[Path]) -> set[Path]:
    """Return sources where static name/type analysis could be misleading."""
    dynamic: set[Path] = set()
    for path in sources:
        try:
            tree = ast_builder.parse_ast(path.read_text(encoding="utf-8"), str(path))
        except Exception:
            dynamic.add(path)
            continue
        if _source_is_dynamic(tree):
            dynamic.add(path)
    return dynamic


def _register_declared_operators(source: str) -> None:
    """Register operators declared in source without executing the module."""
    register_declared_operators(source)


def register_operators_for_sources(sources: Sequence[Path]) -> None:
    """Register operators declared by a project's reachable source files."""
    for source_path in sources:
        try:
            _register_declared_operators(source_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
        except ValueError as error:
            # Invalid declarations are surfaced by check_project(); lowering
            # only needs the valid names that follow them.
            continue


def register_operators_for_project(entry: str | Path) -> tuple[Path, ...]:
    """Register local operator declarations without importing or executing code."""
    path = Path(entry).resolve()
    issues: list[CheckIssue] = []
    sources = _discover_sources(path, _check_roots(path), issues)
    register_operators_for_sources(sources)
    return tuple(sources)


def _discover_sources(entry: Path, roots: Sequence[Path], issues: list[CheckIssue]) -> list[Path]:
    """Walk reachable local sources without importing or executing them."""
    pending = [entry.resolve()]
    seen: set[Path] = set()
    sources: list[Path] = []

    while pending:
        path = pending.pop(0)
        if path in seen or path.suffix not in _SOURCE_SUFFIXES:
            continue
        seen.add(path)
        sources.append(path)

        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            issues.append(CheckIssue(path, f"cannot read source: {error}"))
            continue

        package = _package_for_source(path, roots)
        for dependency in _analyze_imports(source, path, roots, package, issues):
            if dependency not in seen:
                pending.append(dependency)

    return sources


def _check_source(path: Path) -> list[CheckIssue]:
    """Parse, lower, compile, and name-check one source without executing it."""
    source = path.read_text(encoding="utf-8")
    source_name = str(path)
    _cache_source(source_name, source)
    tree = ast_builder.parse_ast(source, source_name)
    ast_builder.compile_ast(tree, source_name)
    return _undefined_name_issues(tree, path)


def check_project(entry: str | Path) -> CheckReport:
    """Check an entry point and every reachable local source file."""
    path = Path(entry).resolve()
    roots = _check_roots(path)
    issues: list[CheckIssue] = []
    sources = _discover_sources(path, roots, issues)

    # Operator decorators have to be known before Quantar parses custom syntax.
    for source_path in sources:
        try:
            register_declared_operators(source_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
        except ValueError as error:
            issues.append(CheckIssue(source_path, str(error)))

    for source_path in sources:
        try:
            issues.extend(_check_source(source_path))
        except SyntaxError as error:
            issues.append(CheckIssue(source_path, error.msg or str(error), error.lineno))
        except tokenize.TokenError as error:
            message, position = error.args if len(error.args) == 2 else (str(error), None)
            line = position[0] if isinstance(position, tuple) and position else None
            issues.append(CheckIssue(source_path, f"invalid syntax: {message}", line))
        except Exception as error:
            issues.append(CheckIssue(source_path, f"{type(error).__name__}: {error}"))

    skip_types = frozenset(_dynamic_source_paths(sources))
    for issue in type_check_sources(sources, skip=skip_types):
        name_match = re.search(r'Name "([^"]+)" is not defined', issue.message)
        if name_match and any(
            existing.path == issue.path
            and existing.line == issue.line
            and existing.message == f"undefined name {name_match.group(1)!r}"
            for existing in issues
        ):
            continue
        issues.append(CheckIssue(issue.path, issue.message, issue.line))

    return CheckReport(checked=tuple(sources), issues=tuple(issues))


__all__ = [
    "CheckIssue",
    "CheckReport",
    "QuantarCheckError",
    "check_project",
    "register_operators_for_project",
    "register_operators_for_sources",
]
