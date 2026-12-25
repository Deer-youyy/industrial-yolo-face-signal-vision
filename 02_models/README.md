# 模型权重目录说明 (`02_models/`)

为保证公开 GitHub 仓库轻量、合规（不二次分发第三方预训练权重），本目录在 `.gitignore` 中排除了所有 `.pt / .onnx / .xml / .bin` 权重文件及 OpenVINO 核显缓存。

## 一键自动下载与导出基座权重

克隆仓库并安装依赖后，直接运行：

```bash
python scripts/download_models.py
```

脚本会自动完成以下准备（全部缓存于项目 `.cache/` 内，不占用 C 盘）：
1. 下载 `yolo11n.pt` 并自动导出 OpenVINO FP16 IR 到 `02_models/yolo/yolo11n_openvino_model/`
2. 从 HuggingFace 下载官方标准 ONNX 人脸检测与识别权重到 `02_models/face_buffalo_l/`：
   * `det_10g.onnx` (SCRFD-10G 人脸检测 + 5 关键点)
   * `w600k_r50.onnx` (ArcFace-R50 512 维特征提取)

## 云端微调权重热插拔位置（无需改代码）

在 Kaggle / ModelScope / Colab 完成信号灯微调后，将导出的模型放入对应路径，系统重启即自动优先启用：

| 模型角色 | 放置路径 |
| :--- | :--- |
| 交通信号灯微调 YOLO OpenVINO IR | `02_models/yolo/traffic_light_yolo11s_openvino_model/` |
| 工业三色塔灯微调 YOLO OpenVINO IR | `02_models/yolo/stack_light_yolo11n_openvino_model/` |
| 交通灯二阶段细分类 ONNX（可选） | `02_models/classifiers/traffic_cls_mobilenetv3.onnx` |
| 工业塔灯多标签分类 ONNX（可选） | `02_models/classifiers/stack_multilabel_mobilenetv3.onnx` |
| 静默活体防伪 ONNX（可选） | `02_models/classifiers/minifasnet_v2.onnx` |
