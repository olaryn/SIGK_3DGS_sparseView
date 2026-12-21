#!/usr/bin/env python3
"""Train Graphdeco 3DGS on a prepared DTU experiment."""

from __future__ import annotations

import json
from pathlib import Path

from dtu_3dgs_common import (
    GRAPHDECO_REPOSITORY,
    PYTHON_EXECUTABLE,
    experiment_directory,
    image_name,
    run_command,
    run_with_errors,
)


SCAN = 1
LIGHTING_INDEX = 3
TRAINING_VIEW_COUNT = 6
TRAINING_ITERATIONS = 30000
IMAGE_RESOLUTION = 2
IMAGE_DATA_DEVICE = "cuda"


def train_scene(
    experiment_dir: Path,
    graphdeco_repo: Path,
    python: str,
    iterations: int,
    resolution: int,
    data_device: str,
) -> None:
    train_script = graphdeco_repo / "train.py"
    reader = graphdeco_repo / "scene" / "dataset_readers.py"
    model_dir = experiment_dir / "sparse" / "0"

    if not train_script.is_file():
        raise FileNotFoundError(f"Graphdeco repository not found at {graphdeco_repo}.")
    if '"test_views"' not in reader.read_text(encoding="utf-8"):
        raise RuntimeError(
            "Graphdeco loader must read test_views from experiment.json."
        )
    for filename in ("cameras.txt", "images.txt", "points3D.txt"):
        if not (model_dir / filename).is_file():
            raise FileNotFoundError(f"Run triangulate first; missing {model_dir / filename}.")

    metadata = json.loads(
        (experiment_dir / "experiment.json").read_text(encoding="utf-8")
    )
    model_names = set()
    for line in (model_dir / "images.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) == 10 and fields[0].isdigit():
            model_names.add(fields[9])

    expected_names = {
        image_name(view)
        for split in ("training_views", "test_views")
        for view in metadata[split]
    }
    if model_names != expected_names:
        raise ValueError(f"{model_dir}/images.txt does not match experiment.json.")

    test_iterations = [7000, iterations] if iterations > 7000 else [iterations]
    print(f"Training Graphdeco 3DGS with {len(metadata['training_views'])} views.", flush=True)
    run_command(
        [
            python,
            str(train_script),
            "--source_path",
            str(experiment_dir),
            "--model_path",
            str(experiment_dir / "output"),
            "--eval",
            "--iterations",
            str(iterations),
            "--resolution",
            str(resolution),
            "--data_device",
            data_device,
            "--disable_viewer",
            "--test_iterations",
            *map(str, test_iterations),
            "--save_iterations",
            str(iterations),
        ]
    )


def main() -> int:
    def train() -> None:
        if TRAINING_VIEW_COUNT < 1:
            raise ValueError("TRAINING_VIEW_COUNT must be a positive integer.")
        if TRAINING_ITERATIONS < 1 or IMAGE_RESOLUTION < 1:
            raise ValueError("TRAINING_ITERATIONS and IMAGE_RESOLUTION must be positive.")
        if IMAGE_DATA_DEVICE not in {"cpu", "cuda"}:
            raise ValueError('IMAGE_DATA_DEVICE must be either "cpu" or "cuda".')

        train_scene(
            experiment_dir=experiment_directory(
                SCAN, LIGHTING_INDEX, TRAINING_VIEW_COUNT
            ),
            graphdeco_repo=GRAPHDECO_REPOSITORY,
            python=PYTHON_EXECUTABLE,
            iterations=TRAINING_ITERATIONS,
            resolution=IMAGE_RESOLUTION,
            data_device=IMAGE_DATA_DEVICE,
        )

    return run_with_errors(train)


if __name__ == "__main__":
    raise SystemExit(main())
