#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_export_onnx.py - 导出 ONNX 便于部署
"""
import os
import shutil
import argparse


def main():
    parser = argparse.ArgumentParser(description="导出 ONNX")
    parser.add_argument("--weights", required=True, help="权重路径")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", default=None, help="输出路径，默认同目录 .onnx")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("请安装 ultralytics: pip install ultralytics")
        return

    model = YOLO(args.weights)
    # ultralytics 8.4+ 不再支持 file 参数，export 返回导出路径
    exported = model.export(format="onnx", imgsz=args.imgsz)
    out_path = exported if isinstance(exported, str) else str(exported)
    if args.output and os.path.abspath(out_path) != os.path.abspath(args.output):
        shutil.copy2(out_path, args.output)
        out_path = args.output
    print(f"已导出: {out_path}")


if __name__ == "__main__":
    main()
