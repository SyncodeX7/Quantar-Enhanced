"""Small read-only check to run before cutting a Quantar release.

Usage::

    python pre_release.py

It verifies version consistency (Python, Cargo, and VS Code extension), runs the
Python test suite, builds the docs in strict mode, and checks tracked files for
whitespace errors. It does not build distributions, commit, tag, or upload.
"""

from __future__ import annotations

from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import version_sync

ROOT = Path(__file__).resolve().parent


def _extension_versions() -> tuple[str, str]:
    """Return the extension versions from package.json and package-lock.json."""
    package = json.loads((ROOT / "extension" / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "extension" / "package-lock.json").read_text(encoding="utf-8"))
    return package["version"], lock["packages"][""]["version"]


def check_versions() -> str:
    """Check that Python, Cargo, and extension versions agree."""
    expected = version_sync.source_version()
    version_sync.assert_versions_match()
    package_version, lock_version = _extension_versions()
    if package_version != expected or lock_version != expected:
        raise RuntimeError(
            "Extension version mismatch: "
            f"package.json has {package_version}, package-lock.json has "
            f"{lock_version}, expected {expected}"
        )
    print(f"[PRE] OK: versions match at {expected}")
    return expected


def _run(label: str, args: list[str], env: dict[str, str] | None = None) -> None:
    """Run a subprocess and print only a short summary unless it fails."""
    print(f"[PRE] {label}...", flush=True)
    started = time.monotonic()
    result = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[PRE] FAILED: {label}", file=sys.stderr)
        detail = (result.stdout + result.stderr).strip()
        if detail:
            print(detail[-4000:], file=sys.stderr)
        raise SystemExit(1)
    print(f"[PRE] OK: {label} ({time.monotonic() - started:.1f}s)")


def check_tests() -> None:
    """Run the Python unit tests against the source tree."""
    env = os.environ.copy()
    source = str(ROOT / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{source}{os.pathsep}{existing}" if existing else source
    env["QUANTAR_RUST_AUTO_BUILD"] = "0"
    _run("tests", [sys.executable, "-m", "unittest", "discover", "-s", "test/pytests"], env)


def check_docs() -> None:
    """Build the website with warnings treated as errors."""
    with tempfile.TemporaryDirectory(prefix="quantar-pre-release-docs-") as site:
        _run(
            "docs",
            [
                sys.executable,
                "-m",
                "mkdocs",
                "build",
                "-f",
                "website/mkdocs.yml",
                "--site-dir",
                site,
                "--clean",
                "--strict",
            ],
        )


def check_whitespace() -> None:
    """Check tracked files for whitespace errors when git is available."""
    if shutil.which("git") is None:
        print("[PRE] SKIP: whitespace check (git unavailable)")
        return
    _run("whitespace", ["git", "diff", "--check"])


def main() -> None:
    """Run every pre-release check in a sensible order."""
    try:
        check_versions()
        check_whitespace()
        check_tests()
        check_docs()
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
        print(f"[PRE] FAILED: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    print("[PRE] READY: build and upload are still manual steps")


if __name__ == "__main__":
    main()
