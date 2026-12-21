#!/usr/bin/env python3
"""Porównanie jakości 3DGS dla różnych liczb widoków DTU."""

import csv
import json
import subprocess
from pathlib import Path

from dtu_3dgs_common import (
    GRAPHDECO_REPOSITORY,
    PYTHON_EXECUTABLE,
    RECTIFIED_ARCHIVE,
    OUTPUT_ROOT,
)
from dtu_3dgs_prepare import prepare_scene
from dtu_3dgs_train import train_scene
from dtu_3dgs_triangulate import triangulate_scene


SCAN = 1
LIGHTING_INDEX = 3
VIEW_COUNTS = [3, 6, 12, 24]
TEST_VIEW_COUNT = 8
TRAINING_ITERATIONS = 30000
IMAGE_RESOLUTION = 2


def run(command: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> int:
    prepare_scene(
        rectified_zip=RECTIFIED_ARCHIVE,
        output_root=OUTPUT_ROOT,
        scan=SCAN,
        light=LIGHTING_INDEX,
        counts=VIEW_COUNTS,
        test_views=TEST_VIEW_COUNT,
        overwrite=True,
    )

    summary = []
    for count in VIEW_COUNTS:
        experiment_dir = (
            OUTPUT_ROOT / f"scan{SCAN}" / f"light{LIGHTING_INDEX}_{count}views"
        )
        try:
            triangulate_scene(experiment_dir, "colmap", overwrite=True)
        except (subprocess.CalledProcessError, RuntimeError, FileNotFoundError) as exc:
            print(f"UWAGA: pomijam {count} widoków: nie udało się stworzyć modelu COLMAP.", flush=True)
            print(f"Szczegóły: {exc}", flush=True)
            summary.append({
                "views": count,
                "status": "COLMAP failed",
                "PSNR": "",
                "SSIM": "",
                "LPIPS": "",
            })
            continue

        train_scene(
            experiment_dir,
            GRAPHDECO_REPOSITORY,
            PYTHON_EXECUTABLE,
            TRAINING_ITERATIONS,
            IMAGE_RESOLUTION,
            "cuda",
        )

        model_dir = experiment_dir / "output"
        run(
            [
                PYTHON_EXECUTABLE,
                "render.py",
                "-m",
                str(model_dir),
                "--iteration",
                str(TRAINING_ITERATIONS),
            ],
            GRAPHDECO_REPOSITORY,
        )
        run(
            [PYTHON_EXECUTABLE, "metrics.py", "-m", str(model_dir)],
            GRAPHDECO_REPOSITORY,
        )

        results = json.loads((model_dir / "results.json").read_text())
        method = f"ours_{TRAINING_ITERATIONS}"
        metrics = results[method]
        summary.append({
            "views": count,
            "status": "OK",
            "PSNR": metrics["PSNR"],
            "SSIM": metrics["SSIM"],
            "LPIPS": metrics["LPIPS"],
        })

    csv_path = OUTPUT_ROOT / "sparse_views_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output, fieldnames=["views", "status", "PSNR", "SSIM", "LPIPS"]
        )
        writer.writeheader()
        writer.writerows(summary)

    print(csv_path)
    for row in summary:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
