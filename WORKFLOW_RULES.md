# 工程边界规则与防失忆工作流规范（WORKFLOW_RULES.md）

> 本文档定义本项目的**强制性工程边界、数据安全红线、模型质量门槛与防失忆检查点协议**。每完成一个子阶段，必须同步更新 `PROJECT_CONTEXT.md` 并执行一次脱敏校验后的 `git commit`。

---

## 1. 磁盘与环境隔离红线（Windows 本机强约束）
1. **C 盘保护红线**：本机 C 盘仅余 ~20GB，严禁向 C 盘写入虚拟环境、pip 缓存、HuggingFace/Torch/Ultralytics 模型缓存或数据集；所有缓存必须强制锁定在 `D:\YOLO_Vision_Thesis\.cache\`。
2. **依赖与启动器红线**：
   * 仅在 `D:\YOLO_Vision_Thesis\.venv` 安装精简 CPU 版 PyTorch + OpenVINO；
   * 严禁在 Windows 本机执行 `pip install insightface`（防 MSVC C++ 编译失败），人脸检测与特征提取必须通过 OpenVINO/ONNX Runtime 直接加载官方 ONNX 权重；
   * 所有 Windows `.bat` 脚本必须保持 **纯 ASCII ＋ 严格 `CRLF (\r\n)` 行尾**（受 `.gitattributes` 保护），且显式设置 `NO_PROXY=127.0.0.1,localhost` 防止系统代理拦截本地服务。

## 2. 公开 GitHub 仓库安全红线（零泄密审计）
每次 `git commit` 前必须满足全部以下检查：
1. **严禁提交大权重与非商用权重**：`*.pt / *.pth / *.onnx / *.xml / *.bin / ov_cache/` 必须被 `.gitignore` 屏蔽，仅提交 `02_models/README.md` 与 `scripts/download_models.py`。
2. **严禁提交个人隐私与人脸生物特征库**：`03_data/face_gallery/*.db`、`03_data/samples/`、`03_data/hard_examples/`、`03_data/logs/`、`*.npz` 严禁入库。
3. **严禁提交个人邮箱、密钥与 Token**：提交作者邮箱强制锁定 GitHub 官方匿名邮箱 `Deer-youyy@users.noreply.github.com`，提交前正则扫描确认零个人邮箱、零 `ghp_ / hf_ / AIza` 凭证。
4. **允许提交的论文实验产物**：仅允许提交无个人隐私的 300-DPI `matplotlib` 统计图表（`docs/figures/*.png`）、汇总指标表、论文正文/答辩大纲与全套源码。

## 3. 算法与训练防毒化边界（工业精度硬门槛）
1. **信号灯训练三禁令**：训练交通灯与工业三色塔灯 YOLO 或细分类器时，**强制锁死 `hsv_h=0.0`、`fliplr=0.0`、`flipud=0.0`**（防止红绿黄串类、左转箭头变右转、红上绿下结构反转）；最后 10~15 轮关闭 Mosaic（`close_mosaic`）。
2. **工业三色塔灯多标签与时序红线**：
   * 细分类器必须使用 **Multi-Label Sigmoid (`BCEWithLogitsLoss`)**，原生支持红+黄等多灯同亮；
   * 闪烁判定必须基于**真实单调时间戳滑动窗**（严禁数帧数），内置 `<110ms` PWM 瞬灭抗频闪滤波、1.8Hz 快慢闪划分与遮挡超 1.0s 强制 Fail-Safe 转 `UNKNOWN`。
3. **人脸 1:N 核验红线**：必须严格执行 `SCRFD 5关键点 → 四维质量门控 → Umeyama 112×112 仿射对齐 → ArcFace 512维 → ByteTrack 多帧质量加权融合 → 双阈值+Margin 开放集拒识`。
4. **严禁虚假/模板数据混入论文**：论文中引用的所有数字、表格与图表（mAP、Precision/Recall、混淆矩阵、EER/ROC、OpenVINO 加速延迟、长跑内存曲线）必须 **100% 来自真实模型运行实测并可溯源至 `03_data/eval_reports/` 中的 JSON/CSV 原始记录**，绝不允许保留任何模拟模板数据。

## 4. 云端免费 GPU 调度规则
1. 优先使用免费 Google Colab Tesla T4（15GB）完成分批训练任务；每个子任务完成后**立即打包下载权重与 `metrics.json` 到本地 D 盘**，防止会话回收丢数据；
2. 若 Colab 免费额度耗尽或限流，无缝切换至国内免梯子 **阿里云魔搭社区 ModelScope PAI-DSW（免费 24GB NVIDIA A10）** 接力完成剩余对比/消融实验；
3. 所有云端任务完成后**必须主动断开/释放 GPU 实例**，杜绝空转浪费额度。

## 5. 里程碑检查点协议（防失忆闭环）
每完成一个小阶段必须立即执行：
1. 运行自动化测试验证新增模块零报错；
2. 更新 `PROJECT_CONTEXT.md` 中的精确实测数据与进度清单；
3. 通过公开仓库安全扫描后执行 `git commit`（并在本机授权后通过 `scripts/push_to_github.bat` 同步远程）。
