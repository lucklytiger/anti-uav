#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_train_yolo.py - YOLO 训练入口
使用 ultralytics 训练 YOLOv8/v11
"""
import os
import yaml
import argparse
from pathlib import Path


def create_yolo_yaml(coco_root: str, modality: str, runs_root: str, cfg: dict) -> str:
    """生成 YOLO 所需的 data.yaml（images+labels 结构）"""
    base = os.path.abspath(os.path.join(coco_root, modality))
    data_yaml = {
        "path": base,
        "train": "train",
        "val": "val",
        "names": {0: "drone"},
        "nc": 1,
    }
    out_path = os.path.join(runs_root, f"yolo_{modality}_data.yaml")
    os.makedirs(runs_root, exist_ok=True)
    with open(out_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="YOLO 训练")
    parser.add_argument("--config", default="configs/yolo_visible.yaml", help="配置文件")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    coco_root = cfg.get("coco_root", "./dataset/coco")
    modality = cfg.get("modality", "visible")
    runs_root = cfg.get("runs_root", "./runs")

    data_yaml = create_yolo_yaml(coco_root, modality, runs_root, cfg)
    model = cfg.get("model", "yolov8s.pt")
    epochs = args.epochs or cfg.get("epochs", 100)
    batch = args.batch or cfg.get("batch", 8)
    imgsz = args.imgsz or cfg.get("imgsz", 1280)
    device = args.device if args.device is not None else cfg.get("device", 0)
    workers = cfg.get("workers", 4)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("请安装 ultralytics: pip install ultralytics")
        return

    model = YOLO(model)
    project = os.path.join(runs_root, "yolo")
    name = f"{modality}_v1"
    model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=workers,
        project=project,
        name=name,
        exist_ok=True,
        seed=cfg.get("seed", 42),
    )
    print(f"训练完成，权重保存在 {project}/{name}/weights/best.pt")


if __name__ == "__main__":
    main()
