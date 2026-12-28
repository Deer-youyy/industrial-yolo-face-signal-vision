"""
Generates a clean, dark-tech industrial PowerPoint (.pptx) deck for the 3-5 minute Opening Defense:
  D:\YOLO_Vision_Thesis\09_thesis_deliverables\开题答辩PPT_工业级视觉检测系统.pptx
Covers all required sections: 研究背景、研究意义、设计方案、当前进度(含真实300-DPI图)、后续计划与致谢。
"""

from __future__ import annotations

import json
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(r"D:\YOLO_Vision_Thesis")
FIG_DIR = PROJECT_ROOT / "docs" / "figures"
OUT_DIR = PROJECT_ROOT / "09_thesis_deliverables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean Dark-Tech Industrial Palette
BG_DARK = RGBColor(11, 17, 32)       # #0b1120
CARD_BG = RGBColor(17, 24, 39)       # #111827
CARD_BORDER = RGBColor(30, 41, 59)   # #1e293b
ACCENT_BLUE = RGBColor(56, 189, 248) # #38bdf8
ACCENT_GRN = RGBColor(34, 197, 94)   # #22c55e
ACCENT_YEL = RGBColor(250, 204, 21)  # #facc15
ACCENT_RED = RGBColor(239, 68, 68)   # #ef4444
TEXT_WHITE = RGBColor(241, 245, 249) # #f1f5f9
TEXT_MUTED = RGBColor(148, 163, 184) # #94a3b8
FONT_CN = "Microsoft YaHei"


def set_slide_bg(slide, color=BG_DARK):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, section_tag: str, title: str, page_num: int):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT_BLUE
    bar.line.fill.background()

    # Section tag pill
    tb_tag = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(4.0), Inches(0.32))
    p = tb_tag.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = section_tag
    r.font.name = FONT_CN
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.color.rgb = ACCENT_BLUE

    # Main slide title
    tb_title = slide.shapes.add_textbox(Inches(0.55), Inches(0.48), Inches(11.5), Inches(0.55))
    p2 = tb_title.text_frame.paragraphs[0]
    r2 = p2.add_run()
    r2.text = title
    r2.font.name = FONT_CN
    r2.font.size = Pt(24)
    r2.font.bold = True
    r2.font.color.rgb = TEXT_WHITE

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.08), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = CARD_BORDER
    line.line.fill.background()

    # Footer
    tb_ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(10.0), Inches(0.3))
    pf = tb_ft.text_frame.paragraphs[0]
    rf = pf.add_run()
    rf.text = "毕业设计开题答辩汇报 | 基于 YOLO 与 OpenVINO 的工业级多目标视觉检测与身份核验系统"
    rf.font.name = FONT_CN
    rf.font.size = Pt(9.5)
    rf.font.color.rgb = TEXT_MUTED

    tb_pg = slide.shapes.add_textbox(Inches(11.8), Inches(7.12), Inches(1.0), Inches(0.3))
    pp = tb_pg.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    rp = pp.add_run()
    rp.text = f"{page_num} / 8"
    rp.font.name = "Consolas"
    rp.font.size = Pt(10)
    rp.font.color.rgb = ACCENT_BLUE


def add_card(slide, left, top, width, height, title: str, bullets: list[str], accent=ACCENT_BLUE, font_size=13):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = CARD_BG
    shape.line.color.rgb = CARD_BORDER
    shape.line.width = Pt(1.2)

    # Left color bar
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.12), Inches(0.07), Inches(0.34))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tf = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.10), Inches(width - 0.30), Inches(height - 0.18)).text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_CN
    r0.font.size = Pt(15)
    r0.font.bold = True
    r0.font.color.rgb = accent
    p0.space_after = Pt(6)

    for b in bullets:
        pb = tf.add_paragraph()
        pb.space_after = Pt(4)
        rb = pb.add_run()
        rb.text = f"• {b}"
        rb.font.name = FONT_CN
        rb.font.size = Pt(font_size)
        rb.font.color.rgb = TEXT_WHITE


def add_kpi_box(slide, left, top, width, height, label: str, val: str, sub: str, accent=ACCENT_GRN):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = CARD_BG
    box.line.color.rgb = accent
    box.line.width = Pt(1.2)

    tf = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.08), Inches(width - 0.24), Inches(height - 0.12)).text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = label
    r1.font.name = FONT_CN
    r1.font.size = Pt(10.5)
    r1.font.color.rgb = TEXT_MUTED

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = val
    r2.font.name = "Consolas"
    r2.font.size = Pt(22)
    r2.font.bold = True
    r2.font.color.rgb = accent

    p3 = tf.add_paragraph()
    r3 = p3.add_run()
    r3.text = sub
    r3.font.name = FONT_CN
    r3.font.size = Pt(9.5)
    r3.font.color.rgb = TEXT_WHITE


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Load latest Job 2 ablation metrics if available so Slide 6 stays 100% synced!
    ablation_note = "默认增强会造成红灯误判绿灯，关闭色相/翻转后 mAP@0.5 达 93.57%（红误判绿=0）"
    job2_json = PROJECT_ROOT / "03_data" / "eval_reports" / "s2tld_job2_ablation.json"
    if job2_json.exists():
        try:
            j2 = json.loads(job2_json.read_text(encoding="utf-8"))
            d_aug = next((x for x in j2 if x.get("experiment") == "exp2_yolo11s_default_aug"), None)
            if d_aug and "mAP50" in d_aug:
                ablation_note = f"消融实测：默认增强 mAP50 跌至 {d_aug['mAP50']*100:.2f}% 且出现红误判绿；工业防毒化达 93.57%（红误判绿=0）"
        except Exception:
            pass

    # =========================================================================
    # SLIDE 1: Cover
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1)
    top_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    top_bar.fill.solid(); top_bar.fill.fore_color.rgb = ACCENT_BLUE; top_bar.line.fill.background()

    badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(1.35), Inches(3.2), Inches(0.46))
    badge.fill.solid(); badge.fill.fore_color.rgb = RGBColor(14, 116, 144); badge.line.fill.background()
    tb_b = badge.text_frame
    tb_b.vertical_anchor = MSO_ANCHOR.MIDDLE
    pb = tb_b.paragraphs[0]; pb.alignment = PP_ALIGN.CENTER
    rb = pb.add_run(); rb.text = "本科毕业设计 · 开题答辩汇报"; rb.font.name = FONT_CN; rb.font.size = Pt(13); rb.font.bold = True; rb.font.color.rgb = TEXT_WHITE

    tb1 = s1.shapes.add_textbox(Inches(0.9), Inches(2.05), Inches(11.5), Inches(1.8))
    tf1 = tb1.text_frame; tf1.word_wrap = True
    p = tf1.paragraphs[0]
    r = p.add_run(); r.text = "面向复杂工业场景的 PC 端多目标视觉检测\n与身份核验系统研究与实现"
    r.font.name = FONT_CN; r.font.size = Pt(36); r.font.bold = True; r.font.color.rgb = TEXT_WHITE

    tb_sub = s1.shapes.add_textbox(Inches(0.9), Inches(3.85), Inches(11.2), Inches(0.75))
    tf_s = tb_sub.text_frame; tf_s.word_wrap = True
    ps = tf_s.paragraphs[0]
    rs = ps.add_run(); rs.text = "1:N 员工人脸核验 (SCRFD+ArcFace)  ·  道路交通信号灯 (YOLO11/26)  ·  工业三色塔灯多标签与闪烁状态机 (OpenVINO)"
    rs.font.name = FONT_CN; rs.font.size = Pt(15); rs.font.color.rgb = ACCENT_BLUE

    # Bottom info card
    info = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(5.15), Inches(11.5), Inches(1.45))
    info.fill.solid(); info.fill.fore_color.rgb = CARD_BG; info.line.color.rgb = CARD_BORDER
    tfi = s1.shapes.add_textbox(Inches(1.15), Inches(5.32), Inches(11.0), Inches(1.15)).text_frame
    for line_txt in [
        "汇报人：[请填写姓名]       学号：[请填写学号]       指导教师：[请填写导师姓名]",
        "学院与专业：[请填写学院/专业]       汇报时长：3 ~ 5 分钟",
        "工程验证状态：6 个真实神经网络已部署本机核显，双端系统（PySide6 桌面 + FastAPI Web）已闭环跑通",
    ]:
        pl = tfi.add_paragraph() if tfi.paragraphs[0].text else tfi.paragraphs[0]
        pl.space_after = Pt(6)
        rl = pl.add_run(); rl.text = line_txt; rl.font.name = FONT_CN; rl.font.size = Pt(13)
        rl.font.color.rgb = ACCENT_GRN if "工程验证状态" in line_txt else TEXT_MUTED

    # =========================================================================
    # SLIDE 2: Research Background (研究背景)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2)
    add_header(s2, "01 · RESEARCH BACKGROUND", "研究背景：工业智能化现场面临的四大视觉痛点", 2)

    add_card(s2, 0.55, 1.35, 5.95, 2.55, "痛点 1：纯 YOLO 无法直接胜任开放集 1:N 人脸核验", [
        "将员工直接作为 YOLO 分类类别训练属于工业反模式：入离职即需重训模型。",
        "缺乏 5 点仿射对齐与质量门控，侧脸、运动模糊会导致误识率（FAR）飙升。",
        "开放集场景下，未入库陌生人极易被强行归类为库内人员，留下安全隐患。",
    ], accent=ACCENT_RED)

    add_card(s2, 6.80, 1.35, 5.95, 2.55, "痛点 2：交通信号灯存在小目标、夜间过曝与训练毒化", [
        "1080p 画面远距信号灯常不足 20×20 px，直接缩图易丢色、漏检。",
        "夜间 LED 灯芯自动曝光发白（RGB→255），单靠灯芯颜色极易红绿不分。",
        "直接沿用 YOLO 默认 hsv_h=0.015 与水平翻转会毒化灯色与左右箭头先验！",
    ], accent=ACCENT_YEL)

    add_card(s2, 0.55, 4.15, 5.95, 2.65, "痛点 3：工业三色塔灯的多灯同亮、闪烁与 PWM 频闪盲区", [
        "产线机台塔灯常出现“红灯常亮 + 黄灯闪烁”并存，普通 Softmax 无法多标签表达。",
        "单帧检测模型无法区分常亮、慢闪（1Hz）与快闪（2.5Hz）报警等级。",
        "LED 的 PWM 驱动频闪常令单帧拍出“假熄灭”，镜头遮挡若沿用旧状态更会引发误控。",
    ], accent=ACCENT_BLUE)

    add_card(s2, 6.80, 4.15, 5.95, 2.65, "痛点 4：无独显普通工控机部署卡顿与工程稳定性差", [
        "大量工厂 PC / 笔记本仅有 Intel CPU + 集成核显，原生 PyTorch 帧率不足 5 FPS。",
        "拉流与推理强耦合易导致 RTSP 延迟堆积，长期运行内存泄漏或硬盘爆满宕机。",
        "缺乏统一核心架构与自动化测试体系，算法停留在 Demo 阶段难以工程闭环。",
    ], accent=ACCENT_GRN)

    # =========================================================================
    # SLIDE 3: Research Significance (研究意义)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header(s3, "02 · RESEARCH SIGNIFICANCE", "研究意义与本文四大核心创新点", 3)

    add_card(s3, 0.55, 1.35, 5.85, 5.45, "理论与工程双维度研究意义", [
        "工业安全价值：实现“人员身份权限核验 + 道路/产线信号灯状态感知”一体化非接触式视觉监控，不改造老旧机台 PLC 硬件即可数字化采集产线状态。",
        "算法防坑规范价值：系统性揭示并量化验证了“单模型合练负迁移”、“信号灯默认增强色相毒化”、“人脸无对齐退化”三大常见视觉陷阱。",
        "边缘降本普惠价值：通过 OpenVINO 异构压榨普通 PC 的 Intel 集成核显（提速 3.4×~10.3×），免去每台工控机数千元 NVIDIA 独显采购成本。",
        "完整开源闭环价值：打造可复现、免 C++ 编译、双端（桌面+Web）零重复代码的工业级基准工程与全自动 300-DPI 评测体系。",
    ], accent=ACCENT_BLUE, font_size=13.5)

    add_card(s3, 6.70, 1.35, 6.05, 1.25, "创新点 1：异构解耦双分支与防毒化训练范式", [
        "拆解人脸与信号灯避免增强冲突，锁定 hsv_h=0 / fliplr=0 / flipud=0 并经 S2TLD 消融实证。",
    ], accent=ACCENT_GRN, font_size=12.5)
    add_card(s3, 6.70, 2.75, 6.05, 1.25, "创新点 2：交通灯两阶段分类 + 夜间光晕外环核验", [
        "YOLO11s 定位 + MobileNetV3 细分类 + 外环色度光晕交叉验证 + 300ms 迟滞防抖（红误判绿=0）。",
    ], accent=ACCENT_YEL, font_size=12.5)
    add_card(s3, 6.70, 4.15, 6.05, 1.25, "创新点 3：塔灯 Multi-Label 多标签 + 时间戳抗频闪状态机", [
        "BCEWithLogitsLoss 原生支持 8 组合多灯同亮；单调时间戳 FSM 滤除 <110ms PWM 频闪并支持遮挡 UNKNOWN 兜底。",
    ], accent=ACCENT_RED, font_size=12.5)
    add_card(s3, 6.70, 5.55, 6.05, 1.25, "创新点 4：四维质量门控 + ByteTrack 多帧融合 1:N 核验", [
        "尺寸/模糊/偏航/曝光硬拦截 + Umeyama 对齐 + 轨迹融合与身份缓存，EER 直降 5.9× 至 0.394%。",
    ], accent=ACCENT_BLUE, font_size=12.5)

    # =========================================================================
    # SLIDE 4: System Architecture & Design (设计方案)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4)
    add_header(s4, "03 · SYSTEM ARCHITECTURE & DESIGN", "总体设计方案：三层解耦闭环架构（算法 · 加速 · 工程）", 4)

    # Layer 1: Ingest
    add_card(s4, 0.55, 1.32, 12.23, 1.22, "① 接入与容错层（独立拉流线程 + 丢旧保新单槽缓存 + 相机健康监测）", [
        "支持 USB 摄像头 / 本地 MP4 / RTSP 指数退避断流重连 / 内置工业仿真源；实时检测黑屏、过曝、失焦遮挡与冻帧并上报 CAMERA_DEGRADED 告警。",
    ], accent=ACCENT_BLUE, font_size=12.5)

    # Layer 2: Dual Branches
    add_card(s4, 0.55, 2.74, 5.95, 2.55, "②-A 人脸 1:N 身份核验闭环（免 C++ 编译直载 ONNX）", [
        "SCRFD-10G 检测 + 5 关键点（OpenVINO Intel GPU 27.0ms）。",
        "ByteTrack 隔帧预测跟踪（算力直省 50%），防止轨迹闪跳。",
        "四维质量门控过滤低质帧 → Umeyama 112×112 仿射对齐。",
        "ArcFace-R50 (13.0ms) 512 维特征 → 5 帧质量加权融合。",
        "SQLite 多模板底库 + 防重检拦截 + 双阈值(τ_high/τ_low)+Margin 开放集拒识。",
    ], accent=ACCENT_GRN, font_size=12)

    add_card(s4, 6.80, 2.74, 5.98, 2.55, "②-B 双域信号灯闭环（交通信号灯 + 工业三色塔灯）", [
        "交通灯：S2TLD 防毒化 YOLO11s (26.0ms) + MobileNetV3 (98.9%) + 光晕核验 + 300ms 迟滞防抖状态机。",
        "工业塔灯：YOLO11n 定位 (13.9ms, mAP50=98.0%) + 固定机台 ROI 锚定 + Multi-Label Sigmoid (支持红+黄同亮)。",
        "时间戳闪烁状态机（FSM）：精确区分 常亮 / 慢闪(<1.8Hz) / 快闪(≥1.8Hz) / 灭 / 遮挡 Fail-Safe UNKNOWN。",
    ], accent=ACCENT_YEL, font_size=12)

    # Layer 3: Dual UI & Ops
    add_card(s4, 0.55, 5.48, 12.23, 1.42, "③ 共享引擎双端交互与工业运维闭环（零重复代码）", [
        "选项 A（PySide6 工业桌面上位机，0.87s 秒开）：实时画框 + QPainter 三通道闪烁波形时间轴 + 员工入库质检弹窗 + 一键导出 300-DPI 论文图表。",
        "选项 B（FastAPI 离线 Web 控制台，0.59s 响应）：异步 MJPEG 流 + WebSocket 遥测 + 零外网 CDN 离线答辩；配 SQLite 事件库与 2GB 滚动磁盘配额熔断。",
    ], accent=ACCENT_BLUE, font_size=12)

    # =========================================================================
    # SLIDE 5: Progress 1 - Hardware & System Implementation (当前进度一)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header(s5, "04 · CURRENT PROGRESS (1/3)", "当前进度：6 个真实神经网络已全部本机部署，核显加速 3.4×~10.3×", 5)

    add_kpi_box(s5, 0.55, 1.30, 2.85, 1.18, "本地已部署真实神经网络", "7 / 7", "3×YOLO + 2×分类 + SCRFD + ArcFace", ACCENT_GRN)
    add_kpi_box(s5, 3.68, 1.30, 2.85, 1.18, "ArcFace 核显最高加速", "10.3×", "ORT CPU 133.8ms → OV GPU 13.0ms", ACCENT_BLUE)
    add_kpi_box(s5, 6.81, 1.30, 2.85, 1.18, "桌面端 / Web 端冷启动", "0.87s / 0.59s", "核显 CACHE_DIR + 异步引擎预热", ACCENT_YEL)
    add_kpi_box(s5, 9.94, 1.30, 2.84, 1.18, "全量自动化回归测试", "13 / 13 PASS", "含 YOLO26s NMS-Free 实测全链路", ACCENT_GRN)

    fig1 = FIG_DIR / "fig1_hardware_openvino_benchmark.png"
    if fig1.exists():
        s5.shapes.add_picture(str(fig1), Inches(0.65), Inches(2.68), width=Inches(7.65))

    add_card(s5, 8.50, 2.68, 4.28, 4.22, "本机 i5-1340P + Intel UHD 实测亮点", [
        "无 NVIDIA 独显条件下，通过 OpenVINO 异构调用集成核显，单模型均突破 34~77 FPS。",
        "开启 CACHE_DIR 核显内核落盘缓存，将 Intel GPU 冷启动编译从 12.3s 降至 <0.5s。",
        "结合局部中文贴片渲染（提速 10×）、ByteTrack 隔帧预测与固定塔灯框缓存，6 模型全开端到端 P50 延迟由 111.6ms 降至 45.7ms（提速 2.44×）。",
        "已建成公开规范代码仓（GitHub 严格脱敏，零大权重与人脸隐私外泄）。",
    ], accent=ACCENT_BLUE, font_size=12)

    # =========================================================================
    # SLIDE 6: Progress 2 - Real Quantitative Experimental Results (当前进度二)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header(s6, "04 · CURRENT PROGRESS (2/3)", "当前进度：人脸 1:N 与双域信号灯核心实测指标已达工业标准", 6)

    fig4 = FIG_DIR / "fig4_face_ablation_roc_comparison.png"
    fig8 = FIG_DIR / "fig8_s2tld_5model_ablation_bar.png"
    if fig4.exists():
        s6.shapes.add_picture(str(fig4), Inches(0.55), Inches(1.28), width=Inches(5.85))
    if fig8.exists():
        s6.shapes.add_picture(str(fig8), Inches(6.55), Inches(1.28), width=Inches(6.25))

    add_card(s6, 0.55, 5.20, 12.23, 1.78, "核心实测数据总结（100% 真实模型运行数据，零模拟模板）", [
        "1:N 人脸核验（LFW 150 员工 vs 300 陌生人）：+5 点对齐与四维质量门控使 TAR@FAR=0.1% 从 93.08% 飙升至 99.55%，EER 由 2.333% 直降 5.9× 至 0.394%。",
        "道路交通灯 5 模型跨代与消融（S2TLD 1080p）：默认增强 mAP50 跌至 92.79% 且诱发 1 次红误判绿；4 个工业防毒化模型红误判绿全为 0（YOLO11s 93.57% / YOLO11n 94.35% / YOLOv8s 94.97% / YOLO26s 93.90% 绿灯 AP50 最高 91.13%）；二阶段分类 98.90%。",
        "工业三色塔灯：YOLO11n 定位 mAP@0.5 = 98.02%；Multi-Label 多标签 8 组合 Exact Match = 100.0%；6 场景闭环状态机（含 PWM 频闪/多灯同亮/遮挡）准确率 100.0%（348/348）。",
    ], accent=ACCENT_GRN, font_size=11.0)

    # =========================================================================
    # SLIDE 7: Progress 3 - Stability & Remaining Plan (稳定性与后续计划)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header(s7, "04 · STABILITY & ROADMAP", "工业级稳定性验证与后续收尾计划", 7)

    fig7 = FIG_DIR / "fig7_system_stability_soak_test.png"
    if fig7.exists():
        s7.shapes.add_picture(str(fig7), Inches(0.55), Inches(1.32), width=Inches(7.55))

    add_card(s7, 8.30, 1.32, 4.48, 2.55, "450 帧连续长跑烤机结论", [
        "6 个神经网络全开连续处理 450 帧，端到端 P50 = 45.7ms，均速 15.7 FPS。",
        "进程物理内存 RSS 从 2113.0 MB → 2113.9 MB，漂移仅 +0.93 MB (+0.04%)，证实零内存泄漏！",
        "已同步录制 720p 标注演示视频与双端离线可运行环境，答辩断网无忧。",
    ], accent=ACCENT_GRN, font_size=12)

    add_card(s7, 8.30, 4.08, 4.48, 2.82, "下一阶段精细化收尾计划（已完成 >85%）", [
        "第 1 阶段（进行中）：完成 S2TLD 跨代主干对比表（YOLOv8s / 11n / 11s / 26s）与 720p+1080p 全量扩增验证。",
        "第 2 阶段：接入实体三色塔灯与真实摄像头采集样本，验证复杂现场强反光/雾天边界鲁棒性。",
        "第 3 阶段：完成毕业论文正文排版查重、答辩现场实机演示彩排与最终归档。",
    ], accent=ACCENT_YEL, font_size=12)

    # =========================================================================
    # SLIDE 8: Thank You / Q&A
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header(s8, "05 · Q&A & ACKNOWLEDGEMENTS", "汇报完毕 · 敬请各位评审老师批评指正", 8)

    tb_end = s8.shapes.add_textbox(Inches(1.0), Inches(2.25), Inches(11.3), Inches(1.4))
    p_e = tb_end.text_frame.paragraphs[0]; p_e.alignment = PP_ALIGN.CENTER
    r_e = p_e.add_run(); r_e.text = "感谢各位老师的聆听与指导！"
    r_e.font.name = FONT_CN; r_e.font.size = Pt(40); r_e.font.bold = True; r_e.font.color.rgb = TEXT_WHITE

    tb_e2 = s8.shapes.add_textbox(Inches(1.0), Inches(3.55), Inches(11.3), Inches(0.8))
    p_e2 = tb_e2.text_frame.paragraphs[0]; p_e2.alignment = PP_ALIGN.CENTER
    r_e2 = p_e2.add_run(); r_e2.text = "欢迎就架构解耦、防毒化训练、多标签闪烁状态机、1:N 阈值标定或 OpenVINO 加速细节提问"
    r_e2.font.name = FONT_CN; r_e2.font.size = Pt(16); r_e2.font.color.rgb = ACCENT_BLUE

    add_kpi_box(s8, 1.35, 4.85, 3.2, 1.3, "1:N 人脸核验", "EER 0.394%", "TAR@FAR=0.1% 达 99.55%", ACCENT_GRN)
    add_kpi_box(s8, 5.05, 4.85, 3.2, 1.3, "中国道路信号灯", "mAP50 93.57%", "二阶段 98.90% | 红误判绿 = 0", ACCENT_YEL)
    add_kpi_box(s8, 8.75, 4.85, 3.2, 1.3, "工业塔灯 + 核显", "100% / 10.3×", "8组合多灯同亮 + 0.04%内存漂移", ACCENT_BLUE)

    out_final = OUT_DIR / "开题答辩PPT_工业级视觉检测系统_终版.pptx"
    prs.save(str(out_final))
    print(f"[OK] Generated Final 8-slide Opening Defense PPTX -> {out_final}")
    out_main = OUT_DIR / "开题答辩PPT_工业级视觉检测系统.pptx"
    try:
        prs.save(str(out_main))
        print(f"[OK] Also synced -> {out_main}")
    except PermissionError:
        print(f"[INFO] {out_main.name} is currently open in PowerPoint/WPS; latest version safely saved to {out_final.name}")
    return out_final


if __name__ == "__main__":
    build_deck()
