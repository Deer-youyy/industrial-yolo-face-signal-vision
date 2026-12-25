#!/usr/bin/env bash
# =============================================================================
# 阿里云魔搭社区 ModelScope PAI-DSW (国内免梯子! 36~100h免费 A10 24GB GPU) 一键运行脚本
# 使用方法：在 https://www.modelscope.cn 启动免费 GPU Notebook -> 打开终端运行本脚本！
# =============================================================================
set -e

# 使用国内高速 HuggingFace 镜像，免梯子秒下 S2TLD 真实中国道路交通灯数据集！
export HF_ENDPOINT="https://hf-mirror.com"

WORKDIR="${HOME}/YOLO_Vision_Thesis_Cloud"
mkdir -p "${WORKDIR}"
cd "${WORKDIR}"

echo "=== 1. 检查 NVIDIA A10 GPU ==="
nvidia-smi

echo "=== 2. 安装精简依赖 (清华镜像源) ==="
pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple ultralytics openvino onnx huggingface-hub pyyaml opencv-python-headless

echo "=== 3. 自动从国内 hf-mirror 拉取 yangxue/S2TLD 并转换标准 YOLO ==="
python3 prepare_datasets.py prepare-s2tld --out "${WORKDIR}/datasets/s2tld" --include-720p

echo "=== 4. 启动工业防毒化 YOLO11s 交通灯训练 (hsv_h=0.0, fliplr=0.0, flipud=0.0) ==="
python3 train_traffic_yolo.py \
  --data "${WORKDIR}/datasets/s2tld/s2tld_yolo/data.yaml" \
  --model yolo11s.pt \
  --project "${WORKDIR}/runs" \
  --name traffic_yolo11s_industrial \
  --epochs 70 \
  --imgsz 960 \
  --batch 24 \
  --device 0

echo "=== 5. 一键导出 OpenVINO FP16 IR 供本机 Intel UHD 核显部署 ==="
python3 export_to_openvino.py \
  --weights "${WORKDIR}/runs/traffic_yolo11s_industrial/weights/best.pt" \
  --imgsz 640

echo "🎉 训练与导出完成！将 runs/traffic_yolo11s_industrial/weights/best_openvino_model/ 打包下载到本机 D:\\YOLO_Vision_Thesis\\02_models\\yolo\\traffic_light_yolo11s_openvino_model 即可自动启用！"
