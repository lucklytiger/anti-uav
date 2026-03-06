#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_visualize_samples.py - 随机抽帧画框，检查标注正确性
"""
import json
import os
import random
import argparse
import cv2
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="可视化 COCO 标注样本")
    parser.add_argument(
        "--data_dir",
        default="./dataset/coco/visible",
        help="COCO 数据目录（含 train/val/test）",
    )
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--n", type=int, default=100, help="抽样数量")
    parser.add_argument("--output", default=None, help="输出目录，默认 dataset/vis_samples_{split}_{modality}")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mod = os.path.basename(os.path.normpath(args.data_dir))
    if mod not in ("visible", "infrared"):
        mod = "visible"

    split_dir = os.path.join(args.data_dir, args.split)
    ann_path = os.path.join(split_dir, "annotations.json")
    img_dir = os.path.join(split_dir, "images")

    if not os.path.exists(ann_path) or not os.path.exists(img_dir):
        print(f"错误: 未找到 {ann_path} 或 {img_dir}")
        return

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco["images"]
    anns = coco["annotations"]
    img_id_to_anns = {}
    for a in anns:
        iid = a["image_id"]
        if iid not in img_id_to_anns:
            img_id_to_anns[iid] = []
        img_id_to_anns[iid].append(a)

    random.seed(args.seed)
    sampled = random.sample(images, min(args.n, len(images)))

    out_dir = args.output or os.path.join(
        os.path.dirname(args.data_dir), f"vis_samples_{args.split}_{mod}"
    )
    os.makedirs(out_dir, exist_ok=True)

    for img_info in sampled:
        img_id = img_info["id"]
        fname = img_info["file_name"]
        img_path = os.path.join(img_dir, fname)
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue

        box_anns = img_id_to_anns.get(img_id, [])
        for a in box_anns:
            x, y, w, h = [int(v) for v in a["bbox"]]
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                img, "drone", (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )

        out_path = os.path.join(out_dir, fname)
        cv2.imwrite(out_path, img)

    print(f"已保存 {len(sampled)} 张可视化图像到 {out_dir}")


if __name__ == "__main__":
    main()
