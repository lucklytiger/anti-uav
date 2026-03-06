#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_export_sd3403.py - 将 YOLO 模型转换为海思 SD3403/SS928 可用的 .om 格式

转换流程: .pt -> .onnx -> .om (通过海思 ATC 工具)

环境要求:
  - 步骤1 (pt->onnx): pip install ultralytics
  - 步骤2 (onnx->om): 需安装海思 Ascend-cann-toolkit，并 source set_env.sh
"""
import os
import shutil
import sys
import argparse
import subprocess
from pathlib import Path


def get_onnx_input_info(onnx_path: str) -> tuple[str, tuple]:
    """获取 ONNX 模型的输入名称和 shape"""
    try:
        import onnx
        model = onnx.load(onnx_path)
        inp = model.graph.input[0]
        name = inp.name
        shape = []
        for d in inp.type.tensor_type.shape.dim:
            if d.dim_value:
                shape.append(d.dim_value)
            else:
                shape.append(1)  # 动态维度默认 1
        if len(shape) < 4:
            shape = [1, 3, 640, 640]  # 默认
        return name, tuple(shape)
    except Exception as e:
        print(f"读取 ONNX 失败: {e}，使用默认 images:1,3,640,640")
        return "images", (1, 3, 640, 640)


def export_pt_to_onnx(weights: str, imgsz: int, out_onnx: str, simplify: bool = True) -> str:
    """导出 .pt 到 .onnx"""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("请安装 ultralytics: pip install ultralytics")
        sys.exit(1)

    model = YOLO(weights)
    # simplify 可减少部分算子，提高 ATC 兼容性；dynamic=False 固定 shape
    # ultralytics 8.4+ 不再支持 file 参数，export 返回导出路径
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        simplify=simplify,
        opset=12,  # 较低 opset 提高 SD3403 兼容性
    )
    exported_path = str(exported) if exported else ""
    if exported_path and os.path.abspath(exported_path) != os.path.abspath(out_onnx):
        shutil.copy2(exported_path, out_onnx)
    print(f"已导出 ONNX: {out_onnx}")
    return out_onnx


def run_atc(
    onnx_path: str,
    output_om: str,
    input_name: str,
    input_shape: tuple,
    soc_version: str = "SS928V100",
    atc_path: str = "atc",
    insert_op_conf: str | None = None,
    image_list: str | None = None,
) -> bool:
    """调用 ATC 将 ONNX 转为 .om"""
    shape_str = ",".join(map(str, input_shape))
    input_shape_arg = f"{input_name}:{shape_str}"

    cmd = [
        atc_path,
        "--framework=5",
        f"--model={onnx_path}",
        f"--output={output_om}",
        f"--input_shape={input_shape_arg}",
        "--input_format=NCHW",
        f"--soc_version={soc_version}",
        "--log=error",
    ]
    if insert_op_conf and os.path.exists(insert_op_conf):
        cmd.append(f"--insert_op_conf={insert_op_conf}")
    if image_list and os.path.exists(image_list):
        cmd.append(f"--image_list={input_name}:{image_list}")

    cmd_str = " ".join(cmd)
    print("\n=== ATC 转换命令 ===\n", cmd_str, "\n")

    # 检查 atc 是否可用
    try:
        ret = subprocess.run(["which", atc_path], capture_output=True, text=True)
        if ret.returncode != 0:
            print("未找到 ATC 工具，请先安装 Ascend-cann-toolkit 并执行:")
            print("  source /usr/local/Ascend/ascend-toolkit/set_env.sh")
            print("\n或手动在已配置 ATC 的环境中执行上述命令。")
            return False
    except Exception:
        pass

    ret = subprocess.run(cmd)
    return ret.returncode == 0


def main():
    parser = argparse.ArgumentParser(
        description="YOLO 模型转海思 SD3403/SS928 .om 格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 仅导出 ONNX（无 ATC 环境时）
  python scripts/08_export_sd3403.py --weights runs/yolo/visible_v1/weights/best.pt --onnx_only

  # 完整转换（需已安装 ATC 并 source set_env.sh）
  python scripts/08_export_sd3403.py --weights runs/yolo/visible_v1/weights/best.pt --imgsz 640

  # 指定输出路径
  python scripts/08_export_sd3403.py --weights best.pt --output ./model/drone_det
        """,
    )
    parser.add_argument("--weights", required=True, help="YOLO 权重路径 (.pt)")
    parser.add_argument("--output", default=None, help="输出 .om 路径（不含后缀），默认与权重同目录")
    parser.add_argument("--imgsz", type=int, default=640, help="输入尺寸，SD3403 常用 640")
    parser.add_argument("--soc_version", default="SS928V100", help="SoC 版本，如 SS928V100")
    parser.add_argument("--onnx_only", action="store_true", help="仅导出 ONNX，不调用 ATC")
    parser.add_argument("--no_simplify", action="store_true", help="ONNX 不简化（若 ATC 报错可尝试）")
    parser.add_argument("--insert_op_conf", default=None, help="量化/预处理配置 insert_op.cfg 路径")
    parser.add_argument("--image_list", default=None, help="量化校准图片列表路径")
    parser.add_argument("--atc_path", default="atc", help="ATC 可执行文件路径")
    args = parser.parse_args()

    base_dir = os.path.dirname(args.weights)
    name = Path(args.weights).stem
    if args.output:
        out_base = args.output.rstrip("/")
    else:
        out_base = os.path.join(base_dir, f"{name}_sd3403")

    os.makedirs(os.path.dirname(out_base) or ".", exist_ok=True)
    onnx_path = f"{out_base}.onnx"
    om_path = out_base  # ATC 输出不含后缀，生成 xxx.om

    # 1. PT -> ONNX
    export_pt_to_onnx(
        args.weights,
        args.imgsz,
        onnx_path,
        simplify=not args.no_simplify,
    )

    if args.onnx_only:
        print("已跳过 ATC 转换 (--onnx_only)")
        return

    # 2. 获取 ONNX 输入信息
    input_name, input_shape = get_onnx_input_info(onnx_path)
    print(f"ONNX 输入: {input_name}, shape={input_shape}")

    # 3. ONNX -> OM
    ok = run_atc(
        onnx_path=onnx_path,
        output_om=om_path,
        input_name=input_name,
        input_shape=input_shape,
        soc_version=args.soc_version,
        atc_path=args.atc_path,
        insert_op_conf=args.insert_op_conf,
        image_list=args.image_list,
    )
    if ok:
        print(f"\n转换成功: {om_path}.om")
    else:
        print("\nATC 转换未完成，请检查环境后手动执行上述命令。")


if __name__ == "__main__":
    main()
