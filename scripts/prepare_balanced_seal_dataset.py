#!/usr/bin/env python3
"""Create a grouped, balanced YOLO seal dataset from DocBank's three folders."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from prepare_seal_dataset import BBOX_PATTERN, IMAGE_EXTENSIONS, link_or_copy, split_groups, yolo_label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal-source", action="append", required=True, type=Path, help="A seal-10000 folder; provide exactly two.")
    parser.add_argument("--blank-source", required=True, type=Path, help="The clean doc_img folder.")
    parser.add_argument("--positive-groups", type=int, default=2500, help="Document IDs to use from both seal sources.")
    parser.add_argument("--negative-images", type=int, default=5000, help="Number of blank document images to use.")
    parser.add_argument("--output", type=Path, default=Path("data/seal_yolo_10k"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true", help="Copy images instead of creating symlinks.")
    parser.add_argument("--move", action="store_true", help="Move selected source images into the output dataset without duplicating disk usage.")
    return parser.parse_args()


def seal_records(folder: Path) -> dict[str, tuple[Path, tuple[int, int, int, int]]]:
    records = {}
    for path in folder.iterdir():
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        match = BBOX_PATTERN.match(path.name)
        if match is None:
            continue
        records[match.group("id")] = (path, tuple(int(match.group(name)) for name in ("x1", "y1", "x2", "y2")))
    return records


def blank_records(folder: Path) -> dict[str, Path]:
    return {path.stem: path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS and path.stem.isdigit()}


def main() -> None:
    args = parse_args()
    if args.copy and args.move:
        raise SystemExit("--copy 与 --move 不能同时使用。")
    if len(args.seal_source) != 2:
        raise SystemExit("请恰好提供两个 --seal-source 目录。")
    if any(not path.is_dir() for path in [*args.seal_source, args.blank_source]):
        raise SystemExit("至少有一个数据目录不存在。")
    first_seals, second_seals = (seal_records(folder) for folder in args.seal_source)
    blanks = blank_records(args.blank_source)
    available_positive_ids = sorted(set(first_seals) & set(second_seals) & set(blanks))
    if len(available_positive_ids) < args.positive_groups:
        raise SystemExit(f"仅找到 {len(available_positive_ids)} 组可配对正样本，不足 {args.positive_groups} 组。")

    randomizer = random.Random(args.seed)
    randomizer.shuffle(available_positive_ids)
    positive_ids = set(available_positive_ids[:args.positive_groups])
    extra_blank_ids = sorted(set(blanks) - positive_ids)
    randomizer.shuffle(extra_blank_ids)
    needed_extra = args.negative_images - len(positive_ids)
    if needed_extra < 0:
        raise SystemExit("negative-images 不能小于 positive-groups，否则无法保留每个正样本底图的负例。")
    if len(extra_blank_ids) < needed_extra:
        raise SystemExit("空白底图数量不足。")
    negative_ids = positive_ids | set(extra_blank_ids[:needed_extra])
    group_splits = split_groups(positive_ids | negative_ids, args.seed)

    output = args.output.resolve()
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    invalid_boxes: list[str] = []

    def add_image(group_id: str, prefix: str, source: Path, box: tuple[int, int, int, int] | None) -> None:
        split = group_splits[group_id]
        image_name = f"{prefix}_{source.name}"
        image_path = output / "images" / split / image_name
        label_path = output / "labels" / split / f"{Path(image_name).stem}.txt"
        if box is None:
            label = ""
        else:
            with Image.open(source) as image:
                label = yolo_label(box, *image.size)
            if label is None:
                invalid_boxes.append(str(source))
                return
        if args.move:
            source.replace(image_path)
        else:
            link_or_copy(source, image_path, args.copy)
        label_path.write_text(label, encoding="ascii")
        counts[split] += 1
        class_counts["positive" if box else "negative"] += 1

    for group_id in sorted(positive_ids):
        add_image(group_id, "seal1", first_seals[group_id][0], first_seals[group_id][1])
        add_image(group_id, "seal2", second_seals[group_id][0], second_seals[group_id][1])
    for group_id in sorted(negative_ids):
        add_image(group_id, "blank", blanks[group_id], None)

    (output / "data.yaml").write_text(
        "\n".join((f"path: {output}", "train: images/train", "val: images/val", "test: images/test", "", "names:", "  0: seal", "")),
        encoding="utf-8",
    )
    report = {
        "sources": {"seal": [str(path.resolve()) for path in args.seal_source], "blank": str(args.blank_source.resolve())},
        "output": str(output),
        "seed": args.seed,
        "storage_mode": "move" if args.move else "copy" if args.copy else "symlink",
        "grouped_by_original_document_id": True,
        "positive_document_groups": len(positive_ids),
        "images": dict(counts),
        "class_distribution": dict(class_counts),
        "invalid_boxes": invalid_boxes,
    }
    (output / "preparation-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if invalid_boxes:
        raise SystemExit("发现越界标注，请查看 preparation-report.json。")


if __name__ == "__main__":
    main()
