#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_convert_to_coco.py - 将 Anti-UAV JSON 转为 COCO 格式
从 mp4 提取帧，生成 COCO annotations.json
"""
import json
import os
import argparse
import cv2
from pathlib import Path
from tqdm import tqdm


def load_split_labels(label_dir: str, split: str) -> dict:
    path = os.path.join(label_dir, f"{split}.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_seq_annotations(seq_dir: str, modality: str) -> dict | None:
    path = os.path.join(seq_dir, f"{modality}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_frames_from_video(
    video_path: str, out_dir: str, seq_id: str, indices: list[int] | None = None
) -> list[str]:
    """从视频提取帧。indices 指定要提取的帧索引，None 表示全部"""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    paths = []
    need_all = indices is None
    max_idx = max(indices) if indices else 0
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if need_all or idx in indices:
            name = f"{seq_id}_frame_{idx:06d}.jpg"
            out_path = os.path.join(out_dir, name)
            cv2.imwrite(out_path, frame)
            paths.append((idx, out_path))
        if not need_all and idx > max_idx:
            break
        idx += 1
    cap.release()
    paths.sort(key=lambda x: x[0])
    return [p[1] for p in paths]


def convert_split_to_coco(
    data_root: str,
    label_dir: str,
    coco_root: str,
    split: str,
    modality: str,
    extract_frames: bool = True,
    max_frames_per_seq: int | None = None,
    max_seqs: int | None = None,
    sample_ratio: float = 1.0,
) -> dict:
    """
    将单个 split 转为 COCO 格式。
    extract_frames: 是否从 mp4 提取帧（否则需预先用 framecut 提取）
    max_frames_per_seq: 每个序列最多取多少帧（None=全部）
    sample_ratio: 帧采样比例 0~1，用于快速生成小数据集
    """
    seq_ids = list(load_split_labels(label_dir, split).keys())
    if max_seqs is not None:
        seq_ids = seq_ids[:max_seqs]
    split_dir = os.path.join(data_root, split)
    out_img_dir = os.path.join(coco_root, modality, split, "images")
    out_label_dir = os.path.join(coco_root, modality, split, "labels")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_label_dir, exist_ok=True)

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "drone", "supercategory": "object"}],
    }
    img_id = 1
    ann_id = 1

    for seq_id in tqdm(seq_ids, desc=f"{split} {modality}"):
        seq_dir = os.path.join(split_dir, seq_id)
        video_path = os.path.join(seq_dir, f"{modality}.mp4")
        ann_path = os.path.join(seq_dir, f"{modality}.json")

        if not os.path.exists(video_path) or not os.path.exists(ann_path):
            continue

        with open(ann_path, "r", encoding="utf-8") as f:
            ann = json.load(f)
        exist = ann.get("exist", [])
        gt_rect = ann.get("gt_rect", [])

        # 确定要处理的帧索引
        n_total = min(len(exist), len(gt_rect))
        step = max(1, int(1.0 / sample_ratio)) if sample_ratio < 1.0 else 1
        indices = []
        for i in range(0, n_total, step):
            if max_frames_per_seq is not None and len(indices) >= max_frames_per_seq:
                break
            if exist[i] == 0:
                continue
            box = gt_rect[i]
            if not isinstance(box, list) or len(box) != 4:
                continue
            x, y, w, h = box
            if w <= 0 or h <= 0:
                continue
            indices.append(i)

        if not indices:
            continue

        if extract_frames:
            frame_paths = extract_frames_from_video(
                video_path, out_img_dir, seq_id, indices
            )
            # frame_paths 顺序与 indices 对应
            idx_to_path = {indices[i]: frame_paths[i] for i in range(len(indices))}
        else:
            mod_dir = os.path.join(seq_dir, modality)
            if not os.path.isdir(mod_dir):
                continue
            all_files = sorted(
                [f for f in os.listdir(mod_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            )
            idx_to_path = {}
            for i in indices:
                if i < len(all_files):
                    idx_to_path[i] = os.path.join(mod_dir, all_files[i])

        for i in indices:
            if i not in idx_to_path:
                continue
            src_path = idx_to_path[i]
            img_name = os.path.basename(src_path)
            dst_path = os.path.join(out_img_dir, img_name)

            if not extract_frames:
                import shutil
                shutil.copy2(src_path, dst_path)

            box = gt_rect[i]
            x, y, w, h = box

            try:
                img = cv2.imread(dst_path)
                height, width = img.shape[:2] if img is not None else (0, 0)
            except Exception:
                height, width = 0, 0
            if width <= 0 or height <= 0:
                continue

            # YOLO 格式标签：class_id x_center y_center w h (归一化)
            xc = (x + w / 2) / width
            yc = (y + h / 2) / height
            wn = w / width
            hn = h / height
            label_name = os.path.splitext(img_name)[0] + ".txt"
            label_path = os.path.join(out_label_dir, label_name)
            with open(label_path, "w") as lf:
                lf.write(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")

            coco["images"].append({
                "id": img_id,
                "file_name": img_name,
                "width": width,
                "height": height,
                "seq_id": seq_id,
                "frame_idx": i,
            })

            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0,
            })

            img_id += 1
            ann_id += 1

    return coco


def main():
    parser = argparse.ArgumentParser(description="Anti-UAV 转 COCO")
    parser.add_argument("--data_root", default="./dataset", help="数据集根目录")
    parser.add_argument("--label_dir", default="./dataset/label_new", help="label_new 目录")
    parser.add_argument("--coco_root", default="./dataset/coco", help="COCO 输出根目录")
    parser.add_argument("--modality", choices=["visible", "infrared"], default="visible")
    parser.add_argument("--no_extract", action="store_true", help="不提取帧，使用已存在的 jpg")
    parser.add_argument("--max_frames", type=int, default=None, help="每序列最大帧数（调试用）")
    parser.add_argument("--max_seqs", type=int, default=None, help="每 split 最大序列数（调试用）")
    parser.add_argument("--sample_ratio", type=float, default=0.1, help="帧采样比例 0~1，1.0=全部")
    args = parser.parse_args()

    for split in ["train", "val", "test"]:
        coco = convert_split_to_coco(
            data_root=args.data_root,
            label_dir=args.label_dir,
            coco_root=args.coco_root,
            split=split,
            modality=args.modality,
            extract_frames=not args.no_extract,
            max_frames_per_seq=args.max_frames,
            max_seqs=args.max_seqs,
            sample_ratio=args.sample_ratio,
        )
        out_dir = os.path.join(args.coco_root, args.modality, split)
        os.makedirs(out_dir, exist_ok=True)
        ann_path = os.path.join(out_dir, "annotations.json")
        with open(ann_path, "w", encoding="utf-8") as f:
            json.dump(coco, f, indent=2, ensure_ascii=False)
        print(f"{split}: {len(coco['images'])} images, {len(coco['annotations'])} annotations -> {ann_path}")


if __name__ == "__main__":
    main()
