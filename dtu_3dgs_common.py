from __future__ import annotations

import subprocess
import sys
import zipfile
import os
from collections.abc import Callable, Sequence
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "DTU" / "graphdeco"
RECTIFIED_ARCHIVE = ROOT / "DTU" / "Rectified.zip"
GRAPHDECO_REPOSITORY = ROOT / "third_party" / "gaussian-splatting"
GAUSSIAN_SPLATTING_PYTHON = (
    ROOT.parent.parent
    / ".local"
    / "share"
    / "mamba"
    / "envs"
    / "gaussian_splatting"
    / "bin"
    / "python"
)
PYTHON_EXECUTABLE = os.environ.get(
    "3DGS_PYTHON",
    str(
        GAUSSIAN_SPLATTING_PYTHON
        if GAUSSIAN_SPLATTING_PYTHON.is_file()
        else sys.executable
    ),
)


def image_name(view: int) -> str:
    return f"view_{view:03d}.png"


def experiment_directory(scan: int, light: int, count: int) -> Path:
    return OUTPUT_ROOT / f"scan{scan}" / f"light{light}_{count}views"


def run_command(command: Sequence[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def run_with_errors(action: Callable[[], None]) -> int:
    try:
        action()
    except (
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
        ValueError,
        zipfile.BadZipFile,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
