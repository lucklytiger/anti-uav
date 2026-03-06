#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_eval.py - 在 val/test 上评估 mAP、Recall 等
"""
import os
import json
import argparse
import tempfile
import yaml


def main():
    parser = argparse.ArgumentParser(description="评估检测模型")
    parser.add_argument("--weights", required=True, help="权重路径")
    parser.add_argument("--data", default="./dataset/coco/visible", help="COCO 数据目录")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--output", default=None, help="结果 JSON 路径")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("请安装 ultralytics: pip install ultralytics")
        return

    split_dir = os.path.join(args.data, args.split)
    img_dir = os.path.join(split_dir, "images")
    if not os.path.exists(img_dir):
        print(f"错误: 未找到 {img_dir}")
        return

    # ultralytics 要求 data.yaml 必须同时包含 train 和 val
    data_yaml = {
        "path": os.path.abspath(args.data),
        "train": "train",
        "val": args.split,
        "names": {0: "drone"},
        "nc": 1,
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)
        tmp_path = f.name

    model = YOLO(args.weights)
    try:
        results = model.val(data=tmp_path, imgsz=args.imgsz)
    finally:
        os.unlink(tmp_path)

    metrics = {
        "mAP50": float(results.box.map50) if hasattr(results.box, "map50") else 0,
        "mAP50_95": float(results.box.map) if hasattr(results.box, "map") else 0,
        "precision": float(results.box.mp) if hasattr(results.box, "mp") else 0,
        "recall": float(results.box.mr) if hasattr(results.box, "mr") else 0,
    }

    print("\n=== 评估结果 ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    out_path = args.output
    if not out_path:
        base = os.path.dirname(args.weights)
        out_path = os.path.join(base, f"eval_{args.split}.json")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
