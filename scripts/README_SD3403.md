# 海思 SD3403/SS928 模型转换说明

## 转换流程

```
.pt (YOLO 权重)  →  .onnx  →  .om (SD3403 可执行)
       ↑                    ↑
   ultralytics          海思 ATC 工具
```

## 快速使用

```bash
# 1. 仅导出 ONNX（无 ATC 环境时，用于后续在 SD3403 开发机上转换）
python scripts/08_export_sd3403.py --weights runs/yolo/visible_v1/weights/best.pt --imgsz 640 --onnx_only

# 2. 完整转换（需已安装 Ascend-cann-toolkit 并 source set_env.sh）
python scripts/08_export_sd3403.py --weights runs/yolo/visible_v1/weights/best.pt --imgsz 640
```

## 环境要求

### 步骤 1：PT → ONNX
- `pip install ultralytics onnx`
- 任意平台（Windows/Linux/Mac）

### 步骤 2：ONNX → OM
- 海思提供的 **Ascend-cann-toolkit**（如 `Ascend-cann-toolkit_6.10.t01spc030b330_linux.x86_64.run`）
- 推荐 Ubuntu 18.04
- 安装后执行：`source /usr/local/Ascend/ascend-toolkit/set_env.sh`

## 参数说明

| 参数 | 说明 | 默认 |
|------|------|------|
| --weights | YOLO 权重路径 | 必填 |
| --output | 输出路径（不含后缀） | 与权重同目录 |
| --imgsz | 输入尺寸 | 640 |
| --soc_version | SoC 版本 | SS928V100 |
| --onnx_only | 仅导出 ONNX | - |
| --no_simplify | ONNX 不简化（ATC 报错时可试） | - |
| --insert_op_conf | 量化/预处理配置 | - |
| --image_list | 量化校准图片列表 | - |

## 常见问题

### 1. ATC 报错 "5-D input does not support axis"
- 尝试 `--no_simplify` 或使用 YOLOv5 架构（部分 YOLOv8 算子可能不兼容）
- 参考社区 patch 对 YOLO 结构做适配

### 2. 找不到 ATC
- 确认已安装 Ascend-cann-toolkit
- 执行 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`
- 用 `which atc` 检查

### 3. 量化推理
- 准备 `insert_op.cfg` 和校准图片列表
- 使用 `--insert_op_conf`、`--image_list` 传入

## 参考

- [海思 SS928 YOLOv5-YOLOv7 迁移详解](https://www.ebaina.com/articles/140000017431)
- [YOLOv5 在 SD3403 上的部署](https://www.ebaina.com/articles/140000017270)
