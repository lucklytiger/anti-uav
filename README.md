# Anti-UAV 小目标无人机检测

基于 YOLO/RT-DETR 的可见光/红外无人机检测项目，支持本地开发与 Colab 训练。

## 目录结构

```
anti-uav/
├── configs/          # 训练配置
├── dataset/          # 数据集（train/val/test 含 mp4+json）
├── scripts/          # 执行脚本
├── src/              # 工具模块
└── runs/             # 训练输出
```

## 快速开始

### 1. 环境安装

```bash
pip install -r requirements.txt
```

### 2. 数据审计

```bash
python scripts/01_dataset_audit.py --modality visible
# 输出: 序列数、帧数、框尺度分布、audit_report.json
```

### 3. 转换为 COCO + YOLO 格式

```bash
# 快速测试（3 序列、每序列 30 帧、20% 采样）
python scripts/02_convert_to_coco.py --modality visible --max_seqs 3 --max_frames 30 --sample_ratio 0.2

# 完整转换（10% 采样，节省磁盘）
python scripts/02_convert_to_coco.py --modality visible --sample_ratio 0.1

# 全量转换
python scripts/02_convert_to_coco.py --modality visible --sample_ratio 1.0
```

输出：`dataset/coco/visible/{train,val,test}/images/`、`labels/`、`annotations.json`

### 4. 可视化抽检

```bash
python scripts/03_visualize_samples.py --data_dir ./dataset/coco/visible --split train --n 100
```

### 5. 训练

```bash
# YOLO visible
python scripts/04_train_yolo.py --config configs/yolo_visible.yaml

# YOLO infrared
python scripts/04_train_yolo.py --config configs/yolo_infrared.yaml

# RT-DETR
python scripts/05_train_rtdetr.py --config configs/rtdetr_visible.yaml
```

### 6. 评估

```bash
python scripts/06_eval.py --weights runs/yolo/visible_v1/weights/best.pt --data ./dataset/coco/visible --split val
```

### 7. 导出 ONNX

```bash
python scripts/07_export_onnx.py --weights runs/yolo/visible_v1/weights/best.pt --imgsz 640
```

### 8. 导出海思 SD3403/SS928 .om 格式

```bash
# 仅导出 ONNX（无 ATC 环境时）
python scripts/08_export_sd3403.py --weights runs/yolo/visible_v1/weights/best.pt --imgsz 640 --onnx_only

# 完整转换（需安装 Ascend-cann-toolkit）
python scripts/08_export_sd3403.py --weights runs/yolo/visible_v1/weights/best.pt --imgsz 640
```

详见 `scripts/README_SD3403.md`

## Colab 训练

**推荐**：使用 `colab_train.ipynb`，在 Colab 中打开后按顺序运行各单元格即可。

或使用脚本方式：
1. 上传项目到 Colab 或挂载 Drive
2. 运行 `!bash scripts/colab_setup.sh`
3. 上传/挂载数据集到 `dataset/`
4. 执行步骤 2–5

## 参数说明

| 脚本 | 常用参数 |
|------|----------|
| 02_convert_to_coco | `--modality visible\|infrared` `--sample_ratio 0.1` `--max_seqs N` `--max_frames N` |
| 04_train_yolo | `--config` `--epochs` `--batch` `--imgsz` |
| 06_eval | `--weights` `--data` `--split val\|test` |
