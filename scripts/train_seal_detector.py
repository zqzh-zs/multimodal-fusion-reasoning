#!/usr/bin/env python3
"""Train the first-stage real-seal detector and publish its best checkpoint."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/seal_yolo_10k_portable/data.yaml"))
    parser.add_argument("--model", default="model/weights/base/yolo11s.pt", help="Ultralytics model name or local checkpoint.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="mps", help="Use mps on Apple Silicon, cpu as fallback.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--project", type=Path, default=Path("runs/detect"))
    parser.add_argument("--name", default="document-seal")
    parser.add_argument("--publish", type=Path, default=Path("model/weights/detector/document-elements.pt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise SystemExit(f"找不到 YOLO 数据配置：{args.data}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("未安装 ultralytics。请运行：pip install -r requirements-optional.txt") from exc

    model = YOLO(args.model)
    results = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
    )
    best_checkpoint = Path(results.save_dir) / "weights" / "best.pt"
    if not best_checkpoint.is_file():
        raise SystemExit(f"训练未产生最佳权重：{best_checkpoint}")
    args.publish.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_checkpoint, args.publish)
    print(f"已发布模型：{args.publish.resolve()}")
    print("注意：该首版仅识别真实印章；接入业务流程前应以真实审批表和预印占位负样本补充微调。")


if __name__ == "__main__":
    main()
