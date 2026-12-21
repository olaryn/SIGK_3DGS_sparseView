import shutil
from pathlib import Path

from dtu_3dgs_common import (
    experiment_directory,
    run_command,
    run_with_errors,
)


SCAN = 1
LIGHTING_INDEX = 3
TRAINING_VIEW_COUNT = 3
COLMAP_EXECUTABLE = "colmap"
OVERWRITE_OUTPUTS = True


def triangulate_scene(
    experiment_dir: Path,
    colmap: str,
    overwrite: bool,
) -> None:
    colmap_dir = experiment_dir / "colmap"
    database = colmap_dir / "database.db"
    mapped_dir = colmap_dir / "mapped"
    registered_dir = colmap_dir / "registered"
    final_model = experiment_dir / "sparse" / "0"

    outputs = [database, mapped_dir, registered_dir, final_model]
    existing_outputs = [path for path in outputs if path.exists()]
    if existing_outputs and not overwrite:
        raise FileExistsError(
            f"COLMAP outputs already exist under {experiment_dir}; "
            "set OVERWRITE_OUTPUTS = True to recreate them."
        )
    for path in existing_outputs:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()

    colmap_dir.mkdir(parents=True, exist_ok=True)
    for output_dir in (mapped_dir, registered_dir, final_model):
        output_dir.mkdir(parents=True, exist_ok=True)

    all_images = experiment_dir / "images"
    training_images = experiment_dir / "colmap_train_images"
    # COLMAP znajduje na zdjęciach charakterystyczne punkty i zapisuje je w bazie database. Później użyje tych punktów do dopasowywania zdjęć między sobą.
    run_command(
        [
            colmap,
            "feature_extractor",
            "--database_path",
            str(database),
            "--image_path",
            str(all_images),
            "--ImageReader.camera_model",
            "SIMPLE_RADIAL",
            "--ImageReader.single_camera",
            "1",
            "--FeatureExtraction.use_gpu",
            "0",
        ],
    )
    # Ten fragment uruchamia w COLMAP etap dopasowywania zdjęć. Bierze punkty charakterystyczne zapisane wcześniej w database i porównuje je między każdą parą zdjęć. Wyniki dopasowań zapisuje w tej samej bazie.
    run_command(
        [
            colmap,
            "exhaustive_matcher",
            "--database_path",
            str(database),
            "--FeatureMatching.use_gpu",
            "0",
        ],
    )
    # Ten fragment uruchamia w COLMAP etap budowania rekonstrukcji. Bierze dopasowane punkty z bazy i tworzy model 3D.
    run_command(
        [
            colmap,
            "mapper",
            "--database_path",
            str(database),
            "--image_path",
            str(training_images),
            "--output_path",
            str(mapped_dir),
        ],
    )
    mapped_model = mapped_dir / "0"

    # Bierze model 3D z poprzedniego kroku i dopasowuje go do zdjęć, tworząc ostateczny model.
    run_command(
        [
            colmap,
            "image_registrator",
            "--database_path",
            str(database),
            "--input_path",
            str(mapped_model),
            "--output_path",
            str(registered_dir),
        ],
    )
    run_command(
        [
            colmap,
            "model_converter",
            "--input_path",
            str(registered_dir),
            "--output_path",
            str(final_model),
            "--output_type",
            "TXT",
        ],
    )

    points_file = final_model / "points3D.txt"
    points = [
        line
        for line in points_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not points:
        raise RuntimeError(
            "COLMAP triangulated no 3D points. Try a scene with more texture "
            "or a larger number of training views."
        )

    print("COLMAP model ready.")


def main() -> int:
    def triangulate() -> None:
        triangulate_scene(
            experiment_dir=experiment_directory(
                SCAN, LIGHTING_INDEX, TRAINING_VIEW_COUNT
            ),
            colmap=COLMAP_EXECUTABLE,
            overwrite=OVERWRITE_OUTPUTS,
        )

    return run_with_errors(triangulate)


if __name__ == "__main__":
    raise SystemExit(main())
