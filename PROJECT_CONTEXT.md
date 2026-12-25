# 项目完整上下文与交接记忆文档（PROJECT_CONTEXT.md）

> **用途说明**：本文档是本项目的“长期记忆与防失忆总纲”。无论你隔了多久回来继续做，还是开启新的 AI 对话窗口，只要先让 AI 阅读本文件（`D:\YOLO_Vision_Thesis\PROJECT_CONTEXT.md`），即可在 30 秒内 100% 恢复全部背景、硬件实测、架构决策、已踩过的坑和当前精确进度，绝不失忆、绝不返工。

---

## 1. 项目定位与核心需求（已拍板）

* **项目性质**：**毕业论文项目**，要求达到**工业级精度、逻辑严密闭环、防现场 Bug**；因属于非商业学术研究，优先选用开源社区精度第一梯队的免费模型。
* **公开 GitHub 仓库**：[`https://github.com/Deer-youyy/industrial-yolo-face-signal-vision`](https://github.com/Deer-youyy/industrial-yolo-face-signal-vision)（已配置严格 `.gitignore`，仅托管源码、配置、训练 Notebook、说明文档与无隐私实验图表；大权重、`.venv`、人脸底库 SQLite、本地抓拍和数据集严禁入库）。
* **三大视觉识别目标（全部要做）**：
  1. **员工 1:N 人脸身份核验**（非单纯人脸检测）：支持多模板注册入库、开放集陌生人拒识、防照片翻拍扩展口、防 ID 闪跳。
  2. **道路/厂区交通信号灯识别**：圆盘灯、方向箭头灯、远距离小目标、夜间 LED 过曝发白校验、切灯防抖。
  3. **工业机台三色塔灯/状态指示灯识别**：同时支持**常亮 / 慢闪 / 快闪 / 熄灭 / 遮挡兜底（`UNKNOWN`）**以及**多灯同亮（如红灯常亮 + 黄灯闪烁）**。
* **输出与交互形态**：
  * **无下游 PLC/继电器硬件联锁**，专注本地可视化演示与毕业论文实验数据产出。
  * **双端界面均已建成且共用同一套 `vision_core` 核心引擎**：
    * **选项 A**：`06_desktop_pyside6/` — PySide6 专业工业上位机桌面软件（实时画框、员工注册入库弹窗、塔灯实时波形时间轴、FPS/延迟监控、一键导出 300-DPI 论文图表）。
    * **选项 B**：`07_web_fastapi/` — FastAPI + HTML5 离线 Web 控制台（零外网 CDN，离线答辩可用）。

---

## 2. 本机硬件与云端算力实测档案

### 2.1 本机 Windows 电脑实测配置
* **CPU**：Intel Core i5-1340P（12 核 16 线程，13 代）
* **内存**：16 GB（可用 15.64 GB）
* **显卡**：**无 NVIDIA 独立显卡**，集成 **Intel UHD Graphics**（OpenVINO 实测可完美调用！）
* **磁盘（红线注意！）**：
  * **C 盘仅剩 ~20 GB**：**严禁把代码、虚拟环境、数据集、pip/HF/Torch 缓存放 C 盘！** 本项目所有启动脚本与 `vision_core/config.py` 已强制将 `HF_HOME / TORCH_HOME / YOLO_CONFIG_DIR / PIP_CACHE_DIR / TEMP` 锁死在 `D:\YOLO_Vision_Thesis\.cache\`。
  * **D 盘剩余 ~170 GB**：作为唯一主工作盘（`D:\YOLO_Vision_Thesis\`）。
* **Python 环境**：Python 3.11.9，独立隔离虚拟环境位于 `D:\YOLO_Vision_Thesis\.venv`，已写入 `.venv\Lib\site-packages\vision_thesis.pth` 自动映射 `05_src`。

### 2.2 本机 Intel UHD 核显 OpenVINO 实测性能基准
| 模型 | ORT CPU (P50) | OpenVINO CPU (P50) | **OpenVINO GPU (Intel UHD)** | 加速比 |
| :--- | :---: | :---: | :---: | :---: |
| **YOLO11n (640×640 FP16)** | — | `47.2 ~ 57.5 ms` | **`12.2 ~ 17.6 ms` (~57–82 FPS)** | **3.3× ~ 3.9×** |
| **SCRFD-10G (640×640 人脸+5点)** | `90.9 ~ 104.1 ms` | `95.4 ~ 125.5 ms` | **`24.1 ~ 28.4 ms` (~35–41 FPS)** | **3.2× ~ 4.3×** |
| **ArcFace-R50 (112×112 512维)** | `121.1 ~ 140.0 ms` | `65.1 ~ 87.0 ms` | **`13.6 ~ 20.4 ms` (~49–73 FPS)** | **5.9× ~ 10.3×** |
| **1:1000 员工底库余弦检索** | — | **`2.19 ms`** | — | 亚毫秒~2ms 级 |

### 2.3 免费高额度云端 GPU 训练平台对比与首选路线
1. **🏆 首选方案 A（额度最高最稳）：Kaggle Notebooks (`kaggle.com`)**
   * **免费额度**：**每周 30 小时免费双卡 Tesla T4 (`GPU T4 x2`，共 32GB 显存)**，每周自动重置，单次连续可跑 **12 小时**，不随机断连！Ultralytics 直接设 `device="0,1"` 双卡提速近 2 倍。
   * **一键脚本**：`04_training_colab/Kaggle_DualT4_30h_Training.ipynb`（自动免登录拉取完整 1.43GB `yangxue/S2TLD`，一次性跑完 4 组论文对比/消融实验并导出 OpenVINO 压缩包）。
2. **🏆 首选方案 B（国内免梯子高速）：阿里云魔搭社区 ModelScope PAI-DSW (`modelscope.cn`)**
   * **免费额度**：阿里云实名认证送 **36~100+ 小时免费 NVIDIA A10 (24GB 显存)**，**无需梯子**，国内网络直连高速。
   * **一键脚本**：`04_training_colab/run_modelscope_china.sh`（内置 `HF_ENDPOINT=https://hf-mirror.com` 国内镜像加速）。
3. **备选方案 C：Google Colab（已验证登录，免费 T4 15GB 显存）**
   * **一键脚本**：`04_training_colab/Colab_Industrial_Vision_Training.ipynb`（挂载 Google Drive 防断连断点续训），适合单轮快速微调或导出模型。

### 2.4 已完成的 100% 真实 LFW 1:N 人脸开放集消融实验数据（零云端消耗，可直接写入论文第四章！）
* 数据集：`bitmind/lfw`（13,233 张无约束真实人脸，抽取 **150 名真实员工底库（每人 2 张模板）+ 448 张库内测试探针 + 300 名未入库真实陌生人**），实跑于本机 Intel UHD GPU（`05_src/vision_core/eval/run_real_lfw_experiment.py`）：
  * **Tier 1 基线（直接 BBox Resize 无对齐）**：`Rank-1 = 97.99%` | `TAR@FAR=1e-3 = 93.08%` | `EER = 2.333%` | 正/负均值 `0.5746 / 0.2033`
  * **Tier 2（+5 点 Umeyama 仿射对齐）**：`Rank-1 = 99.78%` | `TAR@FAR=1e-3 = 99.55%` (**+6.47%**) | `EER = 0.667%` (**直降 3.5×**) | 正/负均值 `0.7027 / 0.1812`
  * **Tier 3（+5 点对齐 + 四维质量门控，本方案完整闭环）**：`Rank-1 = 99.74%` | `TAR@FAR=1e-3 = 99.48%` | **`EER = 0.394%`（较基线直降 5.9×！）** | 科学标定高阈值 $\tau_{\text{high}}(\text{FAR}\le 10^{-3}) = 0.4171$（当前配置 `0.45` 处于极安全工业余量内）
* 真实成果文件：`03_data/eval_reports/face_eval_real.npz`、`lfw_ablation_results.json`、`fig4_face_ablation_roc_comparison.png`（及已自动替换为真实数据的 `fig2_face_1n_roc_and_distribution.png`）。

---

## 3. 关键架构决策与已排掉的工业大坑（不可破坏！）

1. **严禁单 YOLO 合练人脸与信号灯**：任务头异构（人脸必须输出 5 关键点用于 Umeyama 112×112 仿射对齐），且数据增强完全冲突。
2. **信号灯训练防毒化超参红线**：训练交通灯/工业塔灯 YOLO 时**必须锁死 `hsv_h=0.0`、`fliplr=0.0`、`flipud=0.0`、`close_mosaic=15`**（防止红绿黄串类、左转箭头变右转、红上绿下结构反转）。
3. **Windows 零 C++ 编译人脸方案**：绝不 `pip install insightface`（无 MSVC 编译器会编译报错），直接由 OpenVINO GPU 加载官方 `det_10g.onnx` + `w600k_r50.onnx`，自研完整 SCRFD 多尺度解码 + Umeyama 5 点仿射对齐 + 四维质量门控 + ByteTrack 多帧质量加权融合 + 锁定身份降频复检（省 80% 算力）。
4. **OpenVINO Intel iGPU 启动加速**：首次编译核显内核需 ~12s，已在 `vision_core/config.py` 中强制开启 `CACHE_DIR = 02_models/ov_cache`（已生成 6 个核显缓存文件），二次启动降到 `< 0.5s`。
5. **工业三色塔灯多灯同亮 + 闪烁状态机（FSM）**：
   * 细分类采用 **Multi-Label Sigmoid（BCEWithLogitsLoss）** 而非 Softmax，原生支持红+黄同亮；
   * 闪烁判定采用**真实单调时间戳滑动窗口**（绝不数帧数，免疫帧率波动），内置 `<110ms` PWM 单帧假熄灭滤波、1.8Hz 快慢闪划分、遮挡超 1.0s 强制 Fail-Safe 转 `UNKNOWN`。
6. **夜间 LED 过曝发白防线**：内置 `OpticalHaloAnalyzer` 检验过曝白芯周围的外环色度光晕 + 竖排物理位置先验。
7. **Windows 中文与磁盘防坑**：
   * 画面叠加中文员工名/状态使用 Pillow + `msyh.ttc`（避开 OpenCV `putText` 中文乱码 `???`）；
   * 读取中文路径照片使用 `np.fromfile + cv2.imdecode`；
   * 难例回流图带滚动磁盘配额上限（默认 2GB，超 85% 自动清理最旧文件），防撑爆硬盘。

---

## 4. 已核实的真实训练与评测数据集清单（均已验证可访问！）

> **当前真实状态声明**：目前尚未下载训练图片集，也尚未在 Colab 上启动正式训练！本机目前运行的是预训练基座权重（`yolo11n_openvino_model` + `det_10g.onnx` + `w600k_r50.onnx` + 光学光晕兜底分类器 + `sim://demo` 仿真器）。

| 任务 | 推荐数据集与已核实来源 | 大小 / 格式 | 用途与获取方式 |
| :--- | :--- | :---: | :--- |
| **1. 交通信号灯（中国道路主力）** | HuggingFace **`yangxue/S2TLD`**（Apache-2.0，上海交大小目标交通灯，**免登录直下**）<br>文件：`S2TLD（1080x1920）.zip` (305MB) ＋ `S2TLD（720x1280）.zip` (1124MB) | 1.43 GB<br>VOC XML | **主力训练+测试集**。已集成到 `04_training_colab/prepare_datasets.py` 及 Colab Notebook Step 3，一键自动拉取并转 YOLO `data.yaml` + 二阶段裁剪图！ |
| **2. 交通信号灯（昼夜+箭头补充）** | HuggingFace **`dronefreak/LISA-Traffic-Lights`**（免登录，直接是标准 YOLO 7 类含左转箭头）<br>备选：`mehmetkeremturkcan/traffic-lights-of-new-york` (`tlony.zip`, 488MB) | 标准 YOLO | 用于论文第二基准验证与箭头灯/夜间样本扩充 |
| **3. 工业三色塔灯（开源冷启动）** | Roboflow Universe 公开项目：<br>• `https://universe.roboflow.com/japanopen/tower-light-jt6af`<br>• `https://universe.roboflow.com/test-rikte/stacklight` | 数百张<br>一键导出 YOLO | 免费注册 Roboflow 后导出 YOLO zip 上传到 Google Drive `YOLO_Vision_Thesis/datasets/stack_light.zip` |
| **4. 工业三色塔灯（实拍精调+闪烁测试）** | 建议淘宝 ~¥40 购入实体 USB/24V 三色工业警示塔灯（或实验室机台实拍）录制 10 分钟视频（覆盖常亮/慢闪/快闪/红黄双亮/遮挡） | 自采 300~600 帧 | 用 `prepare_datasets.py extract-video` 自动抽帧去重，标注微调 + 保留完整视频作 FSM 准确率评测与现场答辩演示！ |
| **5. 1:N 人脸开放集基准评测** | HuggingFace **`bitmind/lfw`**（免登录，`train-00000-of-00001.parquet`，188.4 MB，13,000+ 真实人脸图） | 188 MB<br>Parquet | **人脸识别模型无需重训！** 用 LFW 构建真实 500 人底库 + 500 陌生人，产出 **100% 真实论文 ROC / FAR / FRR / EER 图表**替换当前校准模板！ |

---

## 5. 工程目录与文件职责速查

```text
D:\YOLO_Vision_Thesis\
├── PROJECT_CONTEXT.md          # ← 本文件：项目防失忆记忆总纲
├── README.md                   # 快速上手说明
├── requirements.txt            # 依赖清单（已锁定 CPU PyTorch + OpenVINO）
├── 01_configs\                 # system.yaml / face_pipeline.yaml / signal_pipeline.yaml
├── 02_models\                  # yolo/ | face_buffalo_l/ | classifiers/ | ov_cache/
├── 03_data\                    # datasets/ | face_gallery/ | hard_examples/ | eval_reports/ | logs/
├── 04_training_colab\          # Colab_Industrial_Vision_Training.ipynb + prepare_datasets.py + 训练/导出脚本
├── 05_src\vision_core\         # 共享核心算法与流水线（ingest / tracking / face / signal_light / pipeline / eval）
├── 06_desktop_pyside6\         # 选项 A：PySide6 工业桌面上位机
├── 07_web_fastapi\             # 选项 B：FastAPI + HTML5 本地 Web 控制台
├── 08_tests\                   # test_industrial_vision_suite.py (当前 8/8 PASS)
└── scripts\                    # start_desktop.bat / start_web.bat / run_tests.bat / run_eval_charts.bat
```

---

## 6. 当前精确进度清单（Checkpoint Log）

### 2.5 已完成的 100% 真实 S2TLD 中国 1080p 交通信号灯 `YOLO11s` 训练与本机部署结果（可直接写入论文！）
* **训练环境**：免费 Google Colab Tesla T4（实耗时 `15.79 分钟`，训完已自动断开释放 T4 零浪费配额）
* **数据集**：HuggingFace `yangxue/S2TLD` (`S2TLD（1080x1920）.zip`)，共 **1,219 张中国道路 1080p 真实小目标图像**（`977 train / 121 val / 121 test`，共 2,435 个交通灯标注框：`red=1234, green=816, off=310, yellow=75`）
* **工业防毒化超参**：`epochs=35, imgsz=640, batch=16, hsv_h=0.0, fliplr=0.0, flipud=0.0, close_mosaic=10`
* **独立测试集实测精度**：
  * **`mAP@0.5 = 93.57%`** | **`mAP@0.5:0.95 = 45.15%`** | **`Precision = 93.52%`** | **`Recall = 94.04%`**
  * 分类 `AP@0.5`：`red = 93.54%`、`yellow = 100.00%`、`green = 87.14%`、`off = 93.61%`
  * **关键工业安全指标**：独立测试集上 **红灯误判绿灯 = `0` 次**！
* **本机部署与 Intel UHD 核显实测速度**：
  * 权重已部署至 `02_models/yolo/traffic_light_yolo11s_openvino_model/`（FP16 IR），`VisionSystem` 已自动热切换激活（`using_custom_tl=True`），并与光晕校验融合。
  * OpenVINO CPU：`P50 = 119.24 ms (8.4 FPS)` → **OpenVINO GPU (Intel UHD 核显)**：**`P50 = 28.83 ms`（P99 `32.65 ms` / `34.7 FPS`，提速 `4.14×`！）**
* **论文 300-DPI 真实图表**：`docs/figures/fig5_s2tld_yolo11s_training_curves.png`、`docs/figures/fig6_s2tld_yolo11s_confusion_matrix.png`、`03_data/eval_reports/s2tld_yolo11s_industrial/metrics.json`

### ✅ 已完成（Verified DONE）
- [x] 本机硬件与 Google Colab 免费 T4 GPU 可用性实测确认；已验证 Kaggle 需国外/短信验证，国内主力路线确定为 **魔搭 ModelScope 免梯子免费 A10 + Colab T4**
- [x] 隔离沙盒 4 项硬性可行性验证通过，临时沙盒已清理干净，C 盘零膨胀
- [x] D 盘正式工程骨架、`.venv` 独立环境、全部基座权重与核显缓存 `ov_cache` 就绪
- [x] `05_src/vision_core/` 双分支完整核心引擎 + PySide6 桌面端（0.87s 秒开）+ FastAPI Web 控制台（0.59s 响应）双端落地
- [x] **100% 真实 LFW 1:N 开放集人脸 3 组消融实验已完成**（EER 从 `2.333%` 直降 `5.9×` 至 `0.394%`）
- [x] **100% 真实 S2TLD 1080p 中国交通信号灯 `YOLO11s` 训练、导出 OpenVINO FP16 并部署回本机核显验证完成**（`mAP@0.5 = 93.57%`，红误判绿 = `0`，核显 `34.7 FPS`，全量 8 项回归测试 `8/8 PASS`）
- [x] 公开 GitHub 仓库 `https://github.com/Deer-youyy/industrial-yolo-face-signal-vision` 已创建，本地完成严格脱敏审计与 Git 提交

### 🔜 下一步待办（TODO — 最优最稳推进路线）
- [ ] **TODO-1（1 秒推上 GitHub）**：双击本地 `scripts\push_to_github.bat` 完成浏览器一次授权，将全部干净源码与 5 张 300-DPI 真实实验图推上公开 GitHub 仓库。
- [ ] **TODO-2（魔搭免梯子免费 A10 跑完整论文对比/消融 & 工业三色塔灯）**：在普通 Chrome/Edge（代理切“规则模式”）完成魔搭 `modelscope.cn` 注册实名开通免费 A10 后：
  1. 用完整 1.43GB `S2TLD (1080p+720p)` 跑完 4 组论文对比/消融表（`YOLOv8s` / `YOLO11s` / `YOLO26s` / `默认增强消融`）；
  2. 拉取 Roboflow 工业塔灯（`japanopen/tower-light-jt6af` / `test-rikte/stacklight`）＋ 实体三色灯实拍多灯同亮/闪烁视频，训练工业塔灯 YOLO 定位器与 `train_stack_multilabel.py`。
- [ ] **TODO-3（答辩现场实录与论文定稿）**：录入真人 1:N 底库，用桌面端/Web 端实录答辩演示视频，将 5 张真实 300-DPI 实验图写入毕业论文正文。

---

## 7. 给未来新对话的极速接管提示词
下次开启新对话时，直接发这一句即可无缝继续：
> 请先读取 `D:\YOLO_Vision_Thesis\PROJECT_CONTEXT.md` 恢复项目全部上下文，我们接着做 TODO-1（或指定某一项）。
