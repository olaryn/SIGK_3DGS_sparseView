#!/usr/bin/env python3
"""Create side-by-side ground-truth/render sheets for 3DGS train and test views."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from dtu_3dgs_common import OUTPUT_ROOT


SCAN = 1
LIGHTING_INDEX = 3
VIEW_COUNTS = [3, 6, 12, 24]
ITERATION = 30000


def create_sheet(model_dir: Path, split: str) -> None:
    render_dir = model_dir / split / f"ours_{ITERATION}" / "renders"
    gt_dir = model_dir / split / f"ours_{ITERATION}" / "gt"
    pairs = [
        (gt_path, render_dir / gt_path.name)
        for gt_path in sorted(gt_dir.glob("*.png"))
        if (render_dir / gt_path.name).is_file()
    ]
    if not pairs:
        raise FileNotFoundError(f"No matching images found under {model_dir / split}.")

    sizes = []
    for gt_path, render_path in pairs:
        with Image.open(gt_path) as gt, Image.open(render_path) as render:
            sizes.append((max(gt.width, render.width), max(gt.height, render.height)))

    margin, label_height = 12, 26
    cell_width = max(width for width, _ in sizes)
    sheet_width = margin * 3 + cell_width * 2
    sheet_height = margin + label_height + sum(
        label_height + height + margin for _, height in sizes
    )
    sheet = Image.new("RGB", (sheet_width, sheet_height), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text((margin, margin), "Ground truth", fill="black", font=font)
    draw.text((margin * 2 + cell_width, margin), "Render", fill="black", font=font)

    y = margin + label_height
    for (gt_path, render_path), (_, height) in zip(pairs, sizes):
        draw.text((margin, y), gt_path.stem, fill="black", font=font)
        y += label_height
        with Image.open(gt_path) as gt, Image.open(render_path) as render:
            sheet.paste(gt.convert("RGB"), (margin, y))
            sheet.paste(render.convert("RGB"), (margin * 2 + cell_width, y))
        y += height + margin

    output_path = model_dir / f"comparison_{split}.png"
    sheet.save(output_path)
    print(output_path)


def main() -> None:
    for count in VIEW_COUNTS:
        model_dir = (
            OUTPUT_ROOT
            / f"scan{SCAN}"
            / f"light{LIGHTING_INDEX}_{count}views"
            / "output"
        )
        for split in ("train", "test"):
            try:
                create_sheet(model_dir, split)
            except FileNotFoundError as exc:
                print(f"Skipping {count}-view {split}: {exc}")


if __name__ == "__main__":
    main()
