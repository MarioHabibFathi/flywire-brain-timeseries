"""Start the workbench, TensorBoard or MLflow with a console that shows colours instead of raw escape codes (W1).

    python -m biocrrl.app.cli_launch ui|tensorboard|mlflow [extra arguments]

On Windows consoles that do not process ANSI codes, Click (8.5) writes them as text: `←[34m`. Virtual-terminal
mode is switched on for the console (child processes share it); where a legacy console refuses, codes are stripped.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
_VT_PROCESSING = 0x0004
_STD_HANDLES = (-11, -12)  # STD_OUTPUT_HANDLE, STD_ERROR_HANDLE


def enable_virtual_terminal() -> bool:
    """Turn on ANSI processing for stdout/stderr consoles; False if a console refuses (redirected output is fine)."""
    if os.name != "nt":
        return True
    import ctypes
    from ctypes import wintypes

    kernel32, ok = ctypes.windll.kernel32, True
    for which in _STD_HANDLES:
        handle, mode = kernel32.GetStdHandle(which), wintypes.DWORD()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)) and not mode.value & _VT_PROCESSING:
            ok = bool(kernel32.SetConsoleMode(handle, mode.value | _VT_PROCESSING)) and ok
    return ok


def fix_console() -> bool:
    """Make colour codes render, or remove them; True when colours are shown."""
    try:
        import colorama

        colorama.just_fix_windows_console()
    except ImportError:
        colorama = None
    if enable_virtual_terminal():
        return True
    import click.utils

    click.utils.should_strip_ansi = lambda stream=None, color=None: True  # Click writes to the console directly.
    if colorama is not None:
        sys.stdout = colorama.AnsiToWin32(sys.stdout, strip=True).stream
        sys.stderr = colorama.AnsiToWin32(sys.stderr, strip=True).stream
    return False


def _ui(args: list[str]) -> list[str]:
    return ["streamlit", "run", str(ROOT / "biocrrl" / "app" / "dashboard.py"), *args]


def _tensorboard(args: list[str]) -> list[str]:
    (ROOT / "artifacts" / "tensorboard").mkdir(parents=True, exist_ok=True)
    return ["tensorboard", "--logdir", str(ROOT / "artifacts" / "tensorboard"), "--port", "6006", *args]


def _mlflow(args: list[str]) -> list[str]:
    (ROOT / "artifacts" / "mlflow" / "runs").mkdir(parents=True, exist_ok=True)
    root = ROOT.as_posix()  # MLflow store URIs need forward slashes.
    return ["mlflow", "ui", "--backend-store-uri", f"sqlite:///{root}/artifacts/mlflow/mlflow.db",
            "--default-artifact-root", f"file:///{root}/artifacts/mlflow/runs", "--port", "5000", *args]


def _entry(name: str) -> Callable[..., Any]:
    """The tool's own console entry point, imported only when it is used."""
    if name == "ui":
        from streamlit.web.cli import main
    elif name == "tensorboard":
        from tensorboard.main import run_main as main
    else:
        from mlflow.cli import cli as main
    return main


COMMANDS = {"ui": (_ui, "--server.port", 8501, "Bio-CR-RL Workbench"),
            "tensorboard": (_tensorboard, "--port", 6006, "TensorBoard"), "mlflow": (_mlflow, "--port", 5000, "MLflow UI")}


def _port(args: list[str], flag: str, default: int) -> str:
    """Port the tool will use: the last --flag value given (as `--flag N` or `--flag=N`), else the default."""
    found = str(default)
    for i, arg in enumerate(args):
        if arg == flag and i + 1 < len(args):
            found = args[i + 1]
        elif arg.startswith(f"{flag}="):
            found = arg.split("=", 1)[1]
    return found


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: python -m biocrrl.app.cli_launch {{{'|'.join(COMMANDS)}}} [arguments]", file=sys.stderr)
        return 2
    build, flag, default, title = COMMANDS[argv[0]]
    colours = fix_console()
    print(f"{title} -> http://localhost:{_port(argv[1:], flag, default)}"
          + ("" if colours else "  (colours off: legacy console)"), flush=True)
    sys.argv = build(argv[1:])
    return int(_entry(argv[0])() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
