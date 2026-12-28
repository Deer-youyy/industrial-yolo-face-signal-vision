# 工业级 PC 端视觉检测系统：1:N 人脸核验 ＋ 交通信号灯 ＋ 工业三色塔灯

> **项目记忆与架构总纲**：完整硬件实测、工业防坑决策、数据集清单与迭代 TODO 请阅读 **[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)**（切换会话/新环境接管直接读取此文件即可 100% 恢复上下文）。

一套面向**毕业论文（工业级精度与高可靠工程标准）**设计的纯开源视觉检测系统，基于 **OpenVINO Intel iGPU/CPU 异构加速**，同一套解耦核心引擎同时驱动 **PySide6 工业上位机桌面端** 与 **FastAPI 离线 Web 控制台**。

---

## 核心特性与工业级闭环设计

1. **双分支解耦架构（杜绝单模型合练负迁移）**
   * **1:N 员工人脸核验分支**：免 C++ 编译直载官方 `SCRFD-10G` (5 关键点) ＋ `ArcFace-R50` (512 维)，内置 **ByteTrack 轨迹跟踪 → 四维质量门控（尺寸/清晰度/偏航角/曝光）→ Umeyama 112×112 仿射对齐 → 多帧质量加权特征融合 → 锁定身份降频复检 → SQLite 1:N 防重检底库与双阈值开放集拒识**。
   * **交通信号灯分支**：`YOLO11 / YOLO26` 定位 ＋ 二阶段细分类 ＋ **夜间 LED 过曝外环光晕（Halo）色度校验** ＋ 迟滞防抖状态机（Fail-Safe `UNKNOWN` 遮挡兜底），训练脚本强制锁死 `hsv_h=0.0 / fliplr=0.0 / flipud=0.0` 防色相/箭头毒化。
   * **工业机台三色塔灯分支**：支持自定义定位或固定机台 ROI 锚定 ＋ **Multi-Label Sigmoid 多标签分类（原生支持红+黄多灯同亮）** ＋ **时间戳滑动窗口闪烁状态机（FSM）**，精准区分 `常亮 / 慢闪 / 快闪 / 熄灭 / 遮挡 UNKNOWN`，完全免疫帧率波动与 `<110ms` PWM 频闪假熄灭。
2. **工业级软件工程稳定性**
   * 独立拉流线程 + 丢旧保新单槽缓冲（零队列堆积延迟）+ RTSP 指数退避断流重连 + 相机黑屏/过曝/失焦/冻帧健康监测 + 难例存图滚动磁盘配额熔断。
   * **双端界面开箱即用**：PySide6 桌面端 **`0.87s` 极速秒开窗口**（后台异步预热 OpenVINO 核显引擎 + 实时塔灯波形时间轴 + 员工入库弹窗 + 一键导出 300-DPI 论文图表）；FastAPI Web 控制台 **`0.59s` 响应**（异步 MJPEG + WebSocket 遥测 + 零外网 CDN，离线答辩可用）。

---

## 真机实测性能与消融实验结果

### 1. 本机 Intel i5-1340P + Intel UHD 核显 OpenVINO 加速实测

| 模型 | ONNX Runtime CPU | OpenVINO CPU | **OpenVINO GPU (Intel UHD)** | 加速比 |
| :--- | :---: | :---: | :---: | :---: |
| **YOLO11n (640×640 FP16)** | — | `57.5 ms` | **`12.2 ~ 17.6 ms` (~57–82 FPS)** | **3.3× ~ 3.9×** |
| **S2TLD 微调 YOLO11s (640×640 FP16)** | — | `119.2 ms` (`8.4 FPS`) | **`28.8 ms` (`34.7 FPS`)** | **4.14×** |
| **SCRFD-10G (640×640 人脸+5点)** | `90.9 ms` | `125.5 ms` | **`24.1 ~ 28.4 ms`** | **3.2× ~ 4.3×** |
| **ArcFace-R50 (112×112 512维)** | `140.0 ms` | `87.0 ms` | **`13.6 ~ 20.4 ms`** | **5.9× ~ 10.3×** |

![OpenVINO 加速实测对比](docs/figures/fig1_hardware_openvino_benchmark.png)

### 2. S2TLD 中国 1080p 小目标交通信号灯 5 组跨代主干对比与防毒化消融实测

在 `yangxue/S2TLD`（1,219 张中国道路 1080p 真实小目标图像、2,435 个交通灯标注框，固定 `seed=42` 划分 `977/121/121`）上的独立测试集全量实测对比：

| 模型与配置 | 参数量 | 工业防毒化增强 | `mAP@0.5` | `mAP@0.5:0.95` | Precision | Recall | Green AP50 | **红误判绿(次)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO11s（默认增强消融） | `9.46M` | ❌ (`hsv_h=0.015, fliplr=0.5`) | `92.79%` | `44.36%` | `93.77%` | `93.58%` | `84.41%` | **`1` (危)** |
| **YOLO11s（工业防毒化）** | `9.46M` | ✅ (`hsv_h=0, flip=0`) | `93.57%` | `45.15%` | `93.52%` | `94.04%` | `87.14%` | **`0`** |
| **YOLO11n（轻量防毒化）** | **`2.62M`** | ✅ (`hsv_h=0, flip=0`) | `94.35%` | `43.01%` | **`95.11%`** | `92.18%` | `89.12%` | **`0`** |
| **YOLOv8s（跨代防毒化）** | `11.17M` | ✅ (`hsv_h=0, flip=0`) | **`94.97%`** | **`47.79%`** | `95.01%` | **`94.87%`** | `90.38%` | **`0`** |
| **YOLO26s（2026 NMS-Free）** | `10.01M` | ✅ (`hsv_h=0, flip=0`) | `93.90%` | `46.17%` | `94.28%` | `94.09%` | **`91.13%`** | **`0`** |

* 二阶段 `MobileNetV3-Small` 细分类器（365 张真实 S2TLD 裁剪测试）：**`98.90%`**（RED `177/177`、GREEN `131/131`、红误判绿 = `0`）。
* 工业三色塔灯：`YOLO11n` 定位 `mAP@0.5 = 98.02%`；`Multi-Label MobileNetV3` 全 8 种多灯同亮组合 Exact Match **`100.0%`**；6 场景闭环状态机 **`100.00%` (`348/348`)**。

![S2TLD 5组跨代主干对比与消融](docs/figures/fig8_s2tld_5model_ablation_bar.png)
![S2TLD YOLO11s 训练收敛曲线](docs/figures/fig5_s2tld_yolo11s_training_curves.png)
![S2TLD 独立测试集混淆矩阵](docs/figures/fig6_s2tld_yolo11s_confusion_matrix.png)
![6场景塔灯与稳定性烤机](docs/figures/fig7_system_stability_soak_test.png)

### 3. LFW 真实开放集 1:N 人脸核验消融实验（150 名员工底库 vs 300 名陌生人）

| 消融方案 | Rank-1 准确率 | **TAR @ FAR=0.1%** | **等错率 EER** | 正/负样本均值 |
| :--- | :---: | :---: | :---: | :---: |
| 基线：直接 BBox Resize（无对齐无质检） | `97.99%` | `93.08%` | `2.333%` | `0.575 / 0.203` |
| + 5 点 Umeyama 仿射对齐 | `99.78%` | **`99.55%`** | `0.667%` | `0.703 / 0.181` |
| **+ 5 点对齐 + 四维质量门控（完整方案）** | `99.74%` | `99.48%` | **`0.394%` (降 5.9×)** | **`0.705 / 0.181`** |

![LFW 1:N 消融 ROC 对比](docs/figures/fig4_face_ablation_roc_comparison.png)
![LFW 余弦相似度分布与 ROC](docs/figures/fig2_face_1n_roc_and_distribution.png)

---

## 工程目录结构

```text
├── PROJECT_CONTEXT.md          # 防失忆项目总纲（硬件/决策/数据集/TODO 进度）
├── 01_configs/                 # 系统、人脸流水线、信号灯状态机 YAML 配置
├── 02_models/                  # 模型权重目录说明（权重由 scripts/download_models.py 一键获取）
├── 04_training_colab/          # Kaggle (30h/周双T4) / ModelScope (国内免梯子A10) / Colab 训练与导出套件
├── 05_src/vision_core/         # 桌面端与 Web 端共享核心引擎 (ingest / tracking / face / signal_light / pipeline / eval)
├── 06_desktop_pyside6/         # 选项 A：PySide6 工业上位机桌面软件
├── 07_web_fastapi/             # 选项 B：FastAPI + HTML5 离线 Web 控制台
├── 08_tests/                   # 自动化单元测试与双端集成测试套件 (8/8 PASS)
├── docs/figures/               # 300-DPI 论文实验图表
└── scripts/                    # Windows 一键启动与模型下载脚本
```

---

## 快速开始

```bash
# 1. 创建虚拟环境并安装 CPU PyTorch + 依赖
python -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt

# 2. 一键拉取基座模型并导出 OpenVINO IR（国内可先设 HF_ENDPOINT=https://hf-mirror.com）
.venv\Scripts\python scripts/download_models.py

# 3. 启动选项 A（PySide6 工业桌面软件）或选项 B（FastAPI 本地 Web 控制台）
scripts\start_desktop.bat
scripts\start_web.bat

# 4. 运行全量 8 项自动化测试
scripts\run_tests.bat
```

## 云端训练与权重回传

* **Kaggle（每周 30h 免费双卡 T4）**：上传 [04_training_colab/Kaggle_DualT4_30h_Training.ipynb](04_training_colab/Kaggle_DualT4_30h_Training.ipynb)
* **魔搭 ModelScope PAI-DSW（国内免梯子 36~100h 免费 A10）**：运行 [04_training_colab/run_modelscope_china.sh](04_training_colab/run_modelscope_china.sh)
* **Google Colab（免费 T4 + 自动挂载 Drive 断点续训）**：上传 [04_training_colab/Colab_Industrial_Vision_Training.ipynb](04_training_colab/Colab_Industrial_Vision_Training.ipynb)
