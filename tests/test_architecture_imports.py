"""Architecture DAG, line ceiling, and lazy-import guardrails (Law 1 & Tier DAG)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "biocrrl"

MAX_LINES_PER_FILE = 350

ALLOWED_INTERNAL_IMPORTS: dict[str, set[str]] = {
    "core": set(),
    "backends": {"core"},
    "preprocessing": {"core"},
    "connectome": {"core"},
    "readouts": {"core"},
    "data": {"core"},
    "tracking": {"core"},
    "reservoir": {"core", "backends", "connectome", "readouts"},
    "rl": {"core", "backends", "reservoir", "readouts"},
    "strategies": {"core", "backends", "preprocessing", "readouts", "reservoir", "rl"},
    "estimators": {"core", "backends", "preprocessing", "connectome", "strategies", "tracking"},
    "eval": {"core", "readouts", "reservoir"},
    "experiments": {"core", "data", "estimators", "eval", "tracking", "backends", "connectome"},
    "app": {
        "core", "data", "connectome", "preprocessing",
        "reservoir", "estimators", "eval", "experiments", "tracking",
    },
}

HEAVY_LAZY_MODULES: set[str] = {
    "tensorflow",
    "keras",
    "tensorboard",
    "mlflow",
    "numba",
    "streamlit",
    "aeon",
}

ESTIMATORS_FORBIDDEN_EXTERNAL: set[str] = {"streamlit", "aeon"}
ESTIMATORS_FORBIDDEN_INTERNAL: set[str] = {"data", "eval", "experiments", "app"}


def _iter_package_files() -> list[Path]:
    return sorted(PKG_ROOT.rglob("*.py"))


def _is_type_checking_if(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _collect_top_level_imports(body: list[ast.stmt]) -> list[ast.Import | ast.ImportFrom]:
    found: list[ast.Import | ast.ImportFrom] = []
    for stmt in body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            found.append(stmt)
        elif isinstance(stmt, ast.If) and not _is_type_checking_if(stmt):
            found.extend(_collect_top_level_imports(stmt.body))
            found.extend(_collect_top_level_imports(stmt.orelse))
        elif isinstance(stmt, ast.Try):
            found.extend(_collect_top_level_imports(stmt.body))
            for handler in stmt.handlers:
                found.extend(_collect_top_level_imports(handler.body))
            found.extend(_collect_top_level_imports(stmt.orelse))
            found.extend(_collect_top_level_imports(stmt.finalbody))
    return found


def _extract_root_module(name: str) -> str:
    return name.split(".", 1)[0]


def _resolve_internal_targets(
    node: ast.Import | ast.ImportFrom,
    rel_parts: tuple[str, ...],
) -> set[str]:
    targets: set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            parts = alias.name.split(".")
            if parts[0] == "biocrrl" and len(parts) >= 2:
                targets.add(parts[1])
        return targets

    if node.level == 0:
        if node.module is None:
            return targets
        parts = node.module.split(".")
        if parts[0] == "biocrrl":
            if len(parts) >= 2:
                targets.add(parts[1])
            else:
                for alias in node.names:
                    targets.add(alias.name.split(".", 1)[0])
        return targets

    # Relative import inside biocrrl/<pkg>/...
    pkg_parts = ("biocrrl", *rel_parts[:-1])
    up = node.level - 1
    if up > len(pkg_parts):
        return targets
    base = pkg_parts[: len(pkg_parts) - up]
    if base == ("biocrrl",):
        if node.module:
            targets.add(node.module.split(".", 1)[0])
        else:
            for alias in node.names:
                targets.add(alias.name.split(".", 1)[0])
    elif len(base) >= 2 and base[0] == "biocrrl":
        targets.add(base[1])
    return targets


def test_file_line_ceiling() -> None:
    """Every module under biocrrl/ must remain <= 350 lines (Law 1)."""
    violations: list[str] = []
    for path in _iter_package_files():
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        if line_count > MAX_LINES_PER_FILE:
            violations.append(f"{path.relative_to(REPO_ROOT)}: {line_count} lines")
    assert not violations, f"Files exceeding {MAX_LINES_PER_FILE} lines: {violations}"


def test_strict_4_tier_dag_imports() -> None:
    """Enforce the 4-tier DAG and forbid cross-tier/estimator leakage."""
    violations: list[str] = []
    for path in _iter_package_files():
        rel_parts = path.relative_to(PKG_ROOT).parts
        if len(rel_parts) < 2:
            continue
        subpkg = rel_parts[0]
        if subpkg not in ALLOWED_INTERNAL_IMPORTS:
            continue
        allowed = ALLOWED_INTERNAL_IMPORTS[subpkg] | {subpkg}
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for target in _resolve_internal_targets(node, rel_parts):
                if target in ALLOWED_INTERNAL_IMPORTS and target not in allowed:
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno} "
                        f"({subpkg} -> {target})"
                    )
            if subpkg == "estimators":
                ext_names: list[str] = []
                if isinstance(node, ast.Import):
                    ext_names = [_extract_root_module(a.name) for a in node.names]
                elif node.module and node.level == 0:
                    ext_names = [_extract_root_module(node.module)]
                for mod_name in ext_names:
                    if mod_name in ESTIMATORS_FORBIDDEN_EXTERNAL:
                        violations.append(
                            f"{path.relative_to(REPO_ROOT)}:{node.lineno} "
                            f"forbidden external import {mod_name!r} in estimators"
                        )
                for target in _resolve_internal_targets(node, rel_parts):
                    if target in ESTIMATORS_FORBIDDEN_INTERNAL:
                        violations.append(
                            f"{path.relative_to(REPO_ROOT)}:{node.lineno} "
                            f"forbidden internal import {target!r} in estimators"
                        )
    assert not violations, f"DAG violations: {violations}"


def test_lazy_heavy_imports_only() -> None:
    """Heavy frameworks must never be imported at module top-level."""
    violations: list[str] = []
    for path in _iter_package_files():
        rel_parts = path.relative_to(PKG_ROOT).parts
        subpkg = rel_parts[0] if len(rel_parts) >= 2 else ""
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        for node in _collect_top_level_imports(tree.body):
            roots: list[str] = []
            if isinstance(node, ast.Import):
                roots = [_extract_root_module(a.name) for a in node.names]
            elif node.module and node.level == 0:
                roots = [_extract_root_module(node.module)]
            for root in roots:
                if root in HEAVY_LAZY_MODULES:
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno} top-level {root}"
                    )

        if subpkg != "app":
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = [_extract_root_module(a.name) for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    roots = [_extract_root_module(node.module)]
                else:
                    roots = []
                if "streamlit" in roots:
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno} streamlit outside app/"
                    )
    assert not violations, f"Lazy-import violations: {violations}"


def test_core_imports_do_not_load_heavy_modules_in_subprocess() -> None:
    """Importing biocrrl and core modules must leave heavy modules unloaded."""
    code = (
        "import sys\n"
        "import biocrrl\n"
        "import biocrrl.core.config\n"
        "import biocrrl.core.contracts\n"
        "import biocrrl.core.protocols\n"
        "import biocrrl.core.seeds\n"
        "import biocrrl.core.hardware\n"
        "import biocrrl.core.assertions\n"
        "forbidden = {'tensorflow', 'mlflow', 'tensorboard', 'numba', 'streamlit', 'aeon'}\n"
        "loaded = sorted(m for m in forbidden if m in sys.modules)\n"
        "assert not loaded, f'Unexpected heavy modules loaded: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
