#!/usr/bin/env python3
"""Convert DocBank seal-10000 folders into a grouped YOLO detection dataset."""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image


BBOX_PATTERN = re.compile(r"^(?P<id>.+?)-\((?P<x1>\d+),\s*(?P<y1>\d+),\s*(?P<x2>\d+),\s*(?P<y2>\d+)\)\.(?:png|jpg|jpeg)$", re.IGNORECASE)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, type=Path, help="DocBank seal image folder; repeat for each source.")
    parser.add_argument("--output", type=Path, default=Path("data/seal_yolo"), help="YOLO dataset output directory.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true", help="Copy images instead of creating symlinks.")
    return parser.parse_args()


def split_groups(group_ids: set[str], seed: int) -> dict[str, str]:
    shuffled = sorted(group_ids)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    train_end = round(total * 0.7)
    val_end = train_end + round(total * 0.2)
    return {
        group_id: "train" if index < train_end else "val" if index < val_end else "test"
        for index, group_id in enumerate(shuffled)
    }


def image_record(path: Path, source_index: int) -> tuple[str, tuple[int, int, int, int]] | None:
    match = BBOX_PATTERN.match(path.name)
    if not match:
        return None
    return match.group("id"), tuple(int(match.group(name)) for name in ("x1", "y1", "x2", "y2"))


def yolo_label(box: tuple[int, int, int, int], width: int, height: int) -> str | None:
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    center_x = (x1 + x2) / 2 / width
    center_y = (y1 + y2) / 2 / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    return f"0 {center_x:.8f} {center_y:.8f} {box_width:.8f} {box_height:.8f}\n"


def link_or_copy(source: Path, destination: Path, copy_images: bool) -> None:
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    if copy_images:
        shutil.copy2(source, destination)
    else:
        destination.symlink_to(source.resolve())


def main() -> None:
    args = parse_args()
    source_files: list[tuple[int, Path, str, tuple[int, int, int, int]]] = []
    malformed: list[str] = []
    for source_index, folder in enumerate(args.source, start=1):
        if not folder.is_dir():
            raise SystemExit(f"找不到数据目录：{folder}")
        for path in sorted(item for item in folder.iterdir() if item.suffix.lower() in IMAGE_EXTENSIONS):
            record = image_record(path, source_index)
            if record is None:
                malformed.append(str(path))
                continue
            group_id, box = record
            source_files.append((source_index, path, group_id, box))

    if not source_files:
        raise SystemExit("未找到带坐标命名的图像。")
    splits = split_groups({record[2] for record in source_files}, args.seed)
    output = args.output.resolve()
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    invalid_boxes: list[str] = []
    for source_index, path, group_id, box in source_files:
        split = splits[group_id]
        image_name = f"source{source_index}_{path.name}"
        image_path = output / "images" / split / image_name
        label_path = output / "labels" / split / f"{Path(image_name).stem}.txt"
        with Image.open(path) as image:
            label = yolo_label(box, *image.size)
        if label is None:
            invalid_boxes.append(str(path))
            continue
        link_or_copy(path, image_path, args.copy)
        label_path.write_text(label, encoding="ascii")
        counts[split] += 1

    yaml_path = output / "data.yaml"
    yaml_path.write_text(
        "\n".join((
            f"path: {output}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "",
            "names:",
            "  0: seal",
            "",
        )),
        encoding="utf-8",
    )
    report = {
        "sources": [str(path.resolve()) for path in args.source],
        "output": str(output),
        "copy_images": args.copy,
        "seed": args.seed,
        "grouped_by_original_document_id": True,
        "images": dict(counts),
        "malformed_filenames": malformed,
        "invalid_boxes": invalid_boxes,
    }
    (output / "preparation-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if malformed or invalid_boxes:
        raise SystemExit("数据集中存在无法导入的文件，请查看 preparation-report.json。")


if __name__ == "__main__":
    main()
