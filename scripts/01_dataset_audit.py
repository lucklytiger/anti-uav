#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_dataset_audit.py - 数据审计脚本
统计样本数、空帧比例、框尺度分布、异常框数量
"""
import json
import os
import argparse
from pathlib import Path
from collections import defaultdict


def load_split_labels(label_dir: str, split: str) -> dict:
    """加载 label_new 下的 split 标注（seq_id -> tags）"""
    path = os.path.join(label_dir, f"{split}.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_seq_annotations(seq_dir: str, modality: str) -> dict | None:
    """加载单个序列的 visible.json 或 infrared.json"""
    path = os.path.join(seq_dir, f"{modality}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def audit_split(
    data_root: str,
    label_dir: str,
    split: str,
    modality: str = "visible",
) -> dict:
    """审计单个 split"""
    seq_ids = list(load_split_labels(label_dir, split).keys())
    split_dir = os.path.join(data_root, split)

    total_frames = 0
    empty_frames = 0
    total_boxes = 0
    widths = []
    heights = []
    areas = []
    invalid_boxes = 0
    missing_seqs = []
    missing_annos = []

    for seq_id in seq_ids:
        seq_dir = os.path.join(split_dir, seq_id)
        if not os.path.isdir(seq_dir):
            missing_seqs.append(seq_id)
            continue

        ann = load_seq_annotations(seq_dir, modality)
        if ann is None:
            missing_annos.append(seq_id)
            continue

        exist = ann.get("exist", [])
        gt_rect = ann.get("gt_rect", [])

        n_frames = len(exist)
        total_frames += n_frames
        empty_frames += sum(1 for e in exist if e == 0)

        for i, box in enumerate(gt_rect):
            if not isinstance(box, list) or len(box) != 4:
                invalid_boxes += 1
                continue
            x, y, w, h = box
            if w <= 0 or h <= 0:
                invalid_boxes += 1
                continue
            total_boxes += 1
            widths.append(w)
            heights.append(h)
            areas.append(w * h)

    def percentile(arr, p):
        if not arr:
            return 0
        arr = sorted(arr)
        idx = min(len(arr) - 1, int(len(arr) * p / 100))
        return arr[idx]

    result = {
        "split": split,
        "modality": modality,
        "n_seqs": len(seq_ids),
        "n_seqs_found": len(seq_ids) - len(missing_seqs) - len(missing_annos),
        "missing_seqs": len(missing_seqs),
        "missing_annos": len(missing_annos),
        "total_frames": total_frames,
        "empty_frames": empty_frames,
        "empty_ratio": round(empty_frames / total_frames, 4) if total_frames else 0,
        "total_boxes": total_boxes,
        "invalid_boxes": invalid_boxes,
        "bbox_w": {
            "min": min(widths) if widths else 0,
            "p10": percentile(widths, 10),
            "p50": percentile(widths, 50),
            "p90": percentile(widths, 90),
            "max": max(widths) if widths else 0,
        },
        "bbox_h": {
            "min": min(heights) if heights else 0,
            "p10": percentile(heights, 10),
            "p50": percentile(heights, 50),
            "p90": percentile(heights, 90),
            "max": max(heights) if heights else 0,
        },
        "bbox_area": {
            "min": min(areas) if areas else 0,
            "p50": percentile(areas, 50),
            "max": max(areas) if areas else 0,
        },
    }
    if missing_seqs:
        result["missing_seq_ids"] = missing_seqs[:10]  # 只保留前10个示例
    if missing_annos:
        result["missing_anno_seq_ids"] = missing_annos[:10]
    return result


def main():
    parser = argparse.ArgumentParser(description="Anti-UAV 数据集审计")
    parser.add_argument(
        "--data_root",
        default="./dataset",
        help="数据集根目录（含 train/val/test）",
    )
    parser.add_argument(
        "--label_dir",
        default="./dataset/label_new",
        help="label_new 目录",
    )
    parser.add_argument(
        "--modality",
        choices=["visible", "infrared"],
        default="visible",
        help="模态",
    )
    parser.add_argument(
        "--output",
        default="audit_report.json",
        help="输出 JSON 报告路径",
    )
    args = parser.parse_args()

    report = {}
    for split in ["train", "val", "test"]:
        r = audit_split(args.data_root, args.label_dir, split, args.modality)
        report[split] = r

        print(f"\n=== {split.upper()} ({args.modality}) ===")
        print(f"  序列数: {r['n_seqs']} (找到 {r['n_seqs_found']})")
        if r["missing_seqs"]:
            print(f"  缺失目录: {r['missing_seqs']} 个")
        if r["missing_annos"]:
            print(f"  缺失标注: {r['missing_annos']} 个")
        print(f"  总帧数: {r['total_frames']}")
        print(f"  空帧数: {r['empty_frames']} ({r['empty_ratio']*100:.2f}%)")
        print(f"  总框数: {r['total_boxes']}, 异常框: {r['invalid_boxes']}")
        print(f"  框宽 w: min={r['bbox_w']['min']} p50={r['bbox_w']['p50']} max={r['bbox_w']['max']}")
        print(f"  框高 h: min={r['bbox_h']['min']} p50={r['bbox_h']['p50']} max={r['bbox_h']['max']}")

    out_path = args.output
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n报告已保存: {out_path}")


if __name__ == "__main__":
    main()
