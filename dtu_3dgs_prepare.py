#!/usr/bin/env python3
"""Prepare DTU images and train/test splits from Rectified.zip."""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from collections.abc import Sequence
from pathlib import Path

from dtu_3dgs_common import (
    OUTPUT_ROOT,
    RECTIFIED_ARCHIVE,
    image_name,
    run_with_errors,
)


SCAN = 1  # Numer skanu DTU, np. 1 oznacza scan1.
LIGHTING_INDEX = 3  # Indeks wariantu oświetlenia, od 0 do 6.
TRAINING_VIEW_COUNTS = [3, 6, 12, 24]  # Liczby zdjęć treningowych dla osobnych eksperymentów.
TEST_VIEW_COUNT = 8  # Liczba widoków odłożonych do oceny, poza treningiem 3DGS.
OVERWRITE_OUTPUTS = True  # Czy zastąpić istniejące pliki wynikowe.


def _evenly_spaced(items: Sequence[int], count: int) -> list[int]:
    if count == 0:
        return []
    if count == 1:
        return [items[len(items) // 2]]
    positions = [
        round(index * (len(items) - 1) / (count - 1))
        for index in range(count)
    ]
    return [items[index] for index in positions]


def _spread_order(items: Sequence[int]) -> list[int]:
    """Order views so prefixes remain distributed across the camera path."""
    remaining = list(items)
    if not remaining:
        return []

    selected = [remaining.pop(len(remaining) // 2)]
    while remaining:
        next_view = remaining[0]
        greatest_distance = min(
            abs(next_view - chosen) for chosen in selected
        )

        for view in remaining[1:]:
            distance = min(abs(view - chosen) for chosen in selected)
            if distance > greatest_distance or (
                distance == greatest_distance and view < next_view
            ):
                next_view = view
                greatest_distance = distance

        selected.append(next_view)
        remaining.remove(next_view)

    return selected


def _write_or_check(path: Path, content: bytes, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        if path.read_bytes() != content:
            raise FileExistsError(
                f"{path} already exists with different contents; "
                "set OVERWRITE_OUTPUTS = True to replace it."
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def prepare_scene(
    rectified_zip: Path,
    output_root: Path,
    scan: int,
    light: int,
    counts: Sequence[int],
    test_views: int,
    overwrite: bool,
) -> list[Path]:
    prefix = f"Rectified/scan{scan}/rect_"
    suffix = f"_{light}_r5000.png"

    with zipfile.ZipFile(rectified_zip) as images_archive:
        image_members: dict[int, str] = {}
        for member in images_archive.namelist():
            if not member.startswith(prefix) or not member.endswith(suffix):
                continue

            view_number = member[len(prefix):].split("_", 1)[0]
            if len(view_number) == 3 and view_number.isdigit():
                image_members[int(view_number)] = member

        view_ids = sorted(image_members)
        if not view_ids:
            raise ValueError(f"No images found for scan {scan} and light {light}.")

        test_ids = _evenly_spaced(view_ids, test_views)
        test_id_set = set(test_ids)
        train_candidates = [view for view in view_ids if view not in test_id_set]
        train_order = _spread_order(train_candidates)
        if max(counts) > len(train_order):
            raise ValueError(
                f"Requested {max(counts)} training views, but only "
                f"{len(train_order)} are available."
            )

        prepared: list[Path] = []
        for count in sorted(counts):
            train_ids = train_order[:count]
            experiment_dir = output_root / f"scan{scan}" / f"light{light}_{count}views"
            images_dir = experiment_dir / "images"
            train_images_dir = experiment_dir / "colmap_train_images"
            images_dir.mkdir(parents=True, exist_ok=True)
            train_images_dir.mkdir(parents=True, exist_ok=True)

            selected_ids = sorted(set(train_ids) | test_id_set)
            for view in selected_ids:
                image_data = images_archive.read(image_members[view])
                image_path = images_dir / image_name(view)
                _write_or_check(image_path, image_data, overwrite)

            for view in train_ids:
                source = images_dir / image_name(view)
                destination = train_images_dir / source.name
                if destination.exists():
                    if not os.path.samefile(source, destination) and not overwrite:
                        raise FileExistsError(
                            f"{destination} exists; set OVERWRITE_OUTPUTS = True "
                            "to recreate it."
                        )
                    if overwrite and not os.path.samefile(source, destination):
                        destination.unlink()
                if not destination.exists():
                    try:
                        os.link(source, destination)
                    except OSError:
                        shutil.copy2(source, destination)

            metadata = {
                "training_views": train_ids,
                "test_views": test_ids,
            }
            metadata_path = experiment_dir / "experiment.json"
            text = (
                json.dumps(metadata, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            _write_or_check(metadata_path, text, overwrite)
            prepared.append(experiment_dir)

    return prepared


def main() -> int:
    def prepare() -> None:
        paths = prepare_scene(
            rectified_zip=RECTIFIED_ARCHIVE,
            output_root=OUTPUT_ROOT,
            scan=SCAN,
            light=LIGHTING_INDEX,
            counts=TRAINING_VIEW_COUNTS,
            test_views=TEST_VIEW_COUNT,
            overwrite=OVERWRITE_OUTPUTS,
        )
        for path in paths:
            print(path)

    return run_with_errors(prepare)


if __name__ == "__main__":
    raise SystemExit(main())
