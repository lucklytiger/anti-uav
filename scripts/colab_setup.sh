#!/bin/bash
# Colab 环境初始化脚本
# 在 Colab 中执行: !bash scripts/colab_setup.sh

set -e
echo "=== Anti-UAV Colab 环境初始化 ==="

# 挂载 Google Drive（可选）
if [ -d /content/drive ]; then
    echo "Drive 已挂载"
else
    echo "挂载 Drive: from google.colab import drive; drive.mount('/content/drive')"
fi

# 安装依赖
pip install -q torch torchvision ultralytics opencv-python pycocotools pyyaml tqdm

# 创建目录
mkdir -p dataset/coco dataset/vis_samples runs
echo "目录已创建"

# 进入项目目录（若在 Colab 中项目在 /content/anti-uav）
if [ -d /content/anti-uav ]; then
    cd /content/anti-uav
    echo "当前目录: $(pwd)"
fi

echo "=== 完成 ==="
echo "下一步: 上传数据集到 dataset/ 或挂载 Drive 中的数据集"
echo "运行: python scripts/02_convert_to_coco.py --modality visible --sample_ratio 0.1"
