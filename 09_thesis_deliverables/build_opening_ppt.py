"""
Authentic, Clean, Human-Style Blue-White Opening Defense PPT Generator (8 Slides, 3-5 min).
Designed to look genuinely hand-crafted by a diligent senior undergraduate in PowerPoint/WPS:
  - Pure white canvas (#FFFFFF), classic university blue (#1B4F9C), soft tint (#EDF4FC), zero drop-shadows
  - Simple clean header (no flashy corporate top nav bar), generous whitespace, 14.5-16.5pt readable body
  - Native PowerPoint simple flowchart blocks on Slide 5 + simple clean tables + 2 crisp charts on Slide 7
  - Strictly covers the 4 items requested by the defense notice: 研究背景、研究意义、设计方案、当前进度与计划
Output:
  D:\YOLO_Vision_Thesis\09_thesis_deliverables\开题答辩PPT_自然蓝白风_推荐.pptx
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(r"D:\YOLO_Vision_Thesis")
EVAL_DIR = PROJECT_ROOT / "03_data" / "eval_reports"
FIG_DIR = PROJECT_ROOT / "docs" / "figures"
OUT_DIR = PROJECT_ROOT / "09_thesis_deliverables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean Classic University Blue-White Palette
WHITE = RGBColor(255, 255, 255)
BLUE_MAIN = RGBColor(27, 79, 156)     # #1B4F9C Classic University Blue
BLUE_SUB = RGBColor(52, 118, 196)     # #3476C4 Clean Medium Blue
BLUE_TINT = RGBColor(237, 244, 252)   # #EDF4FC Soft Ice Blue
GRAY_LINE = RGBColor(208, 218, 230)   # #D0DAE6 Subtle Divider
TEXT_DARK = RGBColor(38, 38, 38)      # #262626 Crisp Body Text
TEXT_GRAY = RGBColor(108, 117, 125)   # #6C757D Muted Caption
RED_NOTE = RGBColor(180, 40, 40)

FONT_CN = "Microsoft YaHei"
TOTAL_SLIDES = 8


def _no_shadow(shape) -> None:
    """Remove PowerPoint's default drop shadow so shapes look clean, flat, and authentic."""
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    effectLst = spPr.find(qn("a:effectLst"))
    if effectLst is None:
        effectLst = OxmlElement("a:effectLst")
        spPr.append(effectLst)


def _set_bg_white(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def _set_run_font(run, size_pt: float, color: RGBColor = TEXT_DARK, bold: bool = False, font_name: str = FONT_CN) -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = OxmlElement("a:ea")
        rPr.append(ea)
    ea.set("typeface", font_name)


def _add_clean_header(slide, title: str, page_num: int) -> None:
    """Simple, authentic undergraduate slide header: thin blue top bar + clean title + hairline."""
    top_stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    top_stripe.fill.solid(); top_stripe.fill.fore_color.rgb = BLUE_MAIN; top_stripe.line.fill.background()
    _no_shadow(top_stripe)

    # Small blue vertical accent beside title
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(0.42), Inches(0.10), Inches(0.46))
    bar.fill.solid(); bar.fill.fore_color.rgb = BLUE_MAIN; bar.line.fill.background()
    _no_shadow(bar)

    tb_t = slide.shapes.add_textbox(Inches(0.88), Inches(0.36), Inches(10.5), Inches(0.58))
    p = tb_t.text_frame.paragraphs[0]
    r = p.add_run(); r.text = title
    _set_run_font(r, 23, BLUE_MAIN, bold=True)

    # Thin divider line under title
    hr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.02), Inches(12.03), Inches(0.02))
    hr.fill.solid(); hr.fill.fore_color.rgb = GRAY_LINE; hr.line.fill.background()
    _no_shadow(hr)

    # Simple subtle footer
    tb_fl = slide.shapes.add_textbox(Inches(0.65), Inches(7.02), Inches(8.0), Inches(0.32))
    pf = tb_fl.text_frame.paragraphs[0]
    rf = pf.add_run(); rf.text = "黄冈师范学院  物理与电信学院  ·  毕业设计开题答辩"
    _set_run_font(rf, 10, TEXT_GRAY)

    tb_pg = slide.shapes.add_textbox(Inches(11.6), Inches(7.02), Inches(1.08), Inches(0.32))
    pp = tb_pg.text_frame.paragraphs[0]; pp.alignment = PP_ALIGN.RIGHT
    rp = pp.add_run(); rp.text = f"{page_num} / {TOTAL_SLIDES}"
    _set_run_font(rp, 10.5, BLUE_MAIN, bold=True)


def _add_flow_box(slide, left: float, top: float, width: float, height: float, text: str, fill_rgb=BLUE_TINT, border_rgb=BLUE_SUB, text_rgb=TEXT_DARK, size_pt=12.5, bold=False):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.adjustments[0] = 0.08
    sh.fill.solid(); sh.fill.fore_color.rgb = fill_rgb
    sh.line.color.rgb = border_rgb; sh.line.width = Pt(1.2)
    _no_shadow(sh)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.10); tf.margin_right = Inches(0.10)
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_after = Pt(2)
        r = p.add_run(); r.text = line
        _set_run_font(r, size_pt if i == 0 else size_pt - 1.2, text_rgb, bold=(bold or i == 0))
    return sh


def _add_arrow(slide, left: float, top: float, width: float, height: float, direction: str = "right"):
    shape_type = MSO_SHAPE.RIGHT_ARROW if direction == "right" else MSO_SHAPE.DOWN_ARROW
    arr = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    arr.fill.solid(); arr.fill.fore_color.rgb = BLUE_SUB
    arr.line.fill.background()
    _no_shadow(arr)
    return arr


def _add_bullet_list(slide, left: float, top: float, width: float, height: float, items: List[tuple], size_pt: float = 14.5, space_after_pt: float = 12.0):
    """Clean human-style bullet list: bold blue lead-in + concise plain-language explanation."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after_pt)
        p.line_spacing = 1.32
        r0 = p.add_run(); r0.text = "●  "
        _set_run_font(r0, size_pt - 3.0, BLUE_SUB)
        if lead:
            r1 = p.add_run(); r1.text = lead
            _set_run_font(r1, size_pt, BLUE_MAIN, bold=True)
        r2 = p.add_run(); r2.text = body
        _set_run_font(r2, size_pt, TEXT_DARK)


def _add_simple_table(slide, left: float, top: float, width: float, height: float, headers: List[str], rows: List[List[str]], col_widths: List[float], font_size: float = 12.0):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    tbl.first_row = False
    tbl.horz_banding = False
    for idx, cw in enumerate(col_widths):
        tbl.columns[idx].width = Inches(cw)

    for j, h in enumerate(headers):
        c = tbl.cell(0, j)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.fill.solid(); c.fill.fore_color.rgb = BLUE_MAIN
        p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = h
        _set_run_font(r, font_size, WHITE, bold=True)

    for i, rvals in enumerate(rows):
        bg = BLUE_TINT if i % 2 == 1 else WHITE
        for j, val in enumerate(rvals):
            c = tbl.cell(i + 1, j)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid(); c.fill.fore_color.rgb = bg
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j > 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = val
            _set_run_font(r, font_size - 0.5, BLUE_MAIN if j == 0 else TEXT_DARK, bold=(j == 0))


def _add_pic_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    with Image.open(img_path) as im:
        iw, ih = im.size
    sc = min(max_w / iw, max_h / ih)
    w, h = iw * sc, ih * sc
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def build_natural_student_deck() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Clean, Honest University Cover
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg_white(s1)

    # Classic top blue banner + subtle bottom strip
    top_band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.24))
    top_band.fill.solid(); top_band.fill.fore_color.rgb = BLUE_MAIN; top_band.line.fill.background()
    _no_shadow(top_band)

    bot_band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.32), Inches(13.333), Inches(0.18))
    bot_band.fill.solid(); bot_band.fill.fore_color.rgb = BLUE_MAIN; bot_band.line.fill.background()
    _no_shadow(bot_band)

    tb_sch = s1.shapes.add_textbox(Inches(0.95), Inches(0.75), Inches(11.4), Inches(0.55))
    ps = tb_sch.text_frame.paragraphs[0]; ps.alignment = PP_ALIGN.CENTER
    rs = ps.add_run(); rs.text = "黄冈师范学院  ·  物理与电信学院  ·  本科毕业设计开题答辩"
    _set_run_font(rs, 16, BLUE_SUB, bold=True)

    tb_t1 = s1.shapes.add_textbox(Inches(0.95), Inches(1.85), Inches(11.4), Inches(1.85))
    tf1 = tb_t1.text_frame; tf1.word_wrap = True
    p1 = tf1.paragraphs[0]; p1.alignment = PP_ALIGN.CENTER; p1.line_spacing = 1.35
    r1 = p1.add_run(); r1.text = "面向复杂工业场景的 PC 端多目标视觉检测\n与身份核验系统研究与实现"
    _set_run_font(r1, 32, BLUE_MAIN, bold=True)

    line1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(4.65), Inches(3.88), Inches(4.03), Inches(0.05))
    line1.fill.solid(); line1.fill.fore_color.rgb = BLUE_SUB; line1.line.fill.background()
    _no_shadow(line1)

    info_lines = [
        "专　　业：电子信息工程（或电子信息科学与技术）",
        "汇 报 人：[请填写姓名]　　　学　　号：[请填写学号]",
        "指导教师：[请填写导师姓名及职称]",
        "汇报日期：2026 年",
    ]
    tb_i = s1.shapes.add_textbox(Inches(2.8), Inches(4.45), Inches(7.8), Inches(2.2))
    tfi = tb_i.text_frame; tfi.word_wrap = True
    for i, txt in enumerate(info_lines):
        pi = tfi.paragraphs[0] if i == 0 else tfi.add_paragraph()
        pi.alignment = PP_ALIGN.CENTER
        pi.space_after = Pt(11)
        ri = pi.add_run(); ri.text = txt
        _set_run_font(ri, 15.5, TEXT_DARK)

    # =========================================================================
    # SLIDE 2: Simple 4-Item Contents (Matches Teacher Notice Directly)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _set_bg_white(s2)
    _add_clean_header(s2, "汇报目录", 2)

    toc = [
        ("01", "研究背景", "课题来源及工业现场视觉检测面临的实际问题"),
        ("02", "研究意义", "低成本改造价值与现有开源方案的不足对比"),
        ("03", "设计方案", "系统整体框架、1:N 人脸核验与双域信号灯设计思路"),
        ("04", "当前进度与后续计划", "前期原型搭建、阶段性测试数据与下一步安排"),
    ]
    for idx, (num, title_t, sub_t) in enumerate(toc):
        y = 1.65 + idx * 1.22
        b_num = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.75), Inches(y), Inches(0.88), Inches(0.82))
        b_num.adjustments[0] = 0.15
        b_num.fill.solid(); b_num.fill.fore_color.rgb = BLUE_MAIN; b_num.line.fill.background()
        _no_shadow(b_num)
        b_num.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        pn = b_num.text_frame.paragraphs[0]; pn.alignment = PP_ALIGN.CENTER
        rn = pn.add_run(); rn.text = num
        _set_run_font(rn, 20, WHITE, bold=True)

        tb = s2.shapes.add_textbox(Inches(2.90), Inches(y + 0.04), Inches(8.6), Inches(0.76))
        tf = tb.text_frame; tf.word_wrap = True
        p0 = tf.paragraphs[0]; p0.space_after = Pt(3)
        r0 = p0.add_run(); r0.text = title_t
        _set_run_font(r0, 18, BLUE_MAIN, bold=True)
        p1 = tf.add_paragraph()
        r1 = p1.add_run(); r1.text = sub_t
        _set_run_font(r1, 13.5, TEXT_GRAY)

    # =========================================================================
    # SLIDE 3: 01 研究背景 (Clean Bullets + Simple Scenario Block)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _set_bg_white(s3)
    _add_clean_header(s3, "一、研究背景", 3)

    _add_bullet_list(
        s3, 0.72, 1.38, 7.65, 5.25,
        [
            ("工业现场并发需求：", "车间关键工位和厂区出入口通常同时需要人员 1:N 身份核验，以及厂区交通信号灯与产线机台三色塔灯状态监测。"),
            ("老旧设备改造困难：", "许多存量产线机台未开放 PLC 通信接口，直接做硬件电路改造停产成本高，通过摄像头做非接触式视觉识别是更务实的路径。"),
            ("常规算法直接套用的问题：", "直接拿 YOLO 按员工姓名分类无法动态增删人员；远距交通灯像素小且夜间容易过曝发白；工业塔灯存在红黄多灯同亮、快慢闪与人工遮挡。"),
            ("硬件算力现实约束：", "车间普通工控机和个人笔记本大多没有 NVIDIA 独立显卡，仅依靠 Intel CPU 与集成核显，原生框架难以流畅运行多任务模型。"),
        ],
        size_pt=14.8,
        space_after_pt=16.0,
    )

    # Simple right-side student-drawn diagram box
    panel = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.75), Inches(1.45), Inches(3.90), Inches(5.05))
    panel.adjustments[0] = 0.04
    panel.fill.solid(); panel.fill.fore_color.rgb = BLUE_TINT
    panel.line.color.rgb = GRAY_LINE; panel.line.width = Pt(1.0)
    _no_shadow(panel)

    tb_p = s3.shapes.add_textbox(Inches(8.95), Inches(1.62), Inches(3.50), Inches(0.45))
    pp3 = tb_p.text_frame.paragraphs[0]; pp3.alignment = PP_ALIGN.CENTER
    rp3 = pp3.add_run(); rp3.text = "本课题三大识别对象"
    _set_run_font(rp3, 15, BLUE_MAIN, bold=True)

    _add_flow_box(s3, 9.08, 2.22, 3.24, 1.15, "1. 员工 1:N 人脸核验\n支持增删底库与陌生人拒识", WHITE, BLUE_SUB, TEXT_DARK, 13.0)
    _add_flow_box(s3, 9.08, 3.60, 3.24, 1.15, "2. 道路/厂区交通信号灯\n红/黄/绿/灭与夜间防过曝", WHITE, BLUE_SUB, TEXT_DARK, 13.0)
    _add_flow_box(s3, 9.08, 4.98, 3.24, 1.15, "3. 工业机台三色塔灯\n多灯同亮、快慢闪与遮挡保护", WHITE, BLUE_SUB, TEXT_DARK, 13.0)

    # =========================================================================
    # SLIDE 4: 02 研究意义与方案对比
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _set_bg_white(s4)
    _add_clean_header(s4, "二、研究意义与现有方案对比", 4)

    _add_bullet_list(
        s4, 0.72, 1.32, 11.9, 1.85,
        [
            ("工程实用价值：", "在不改动老旧机台硬件电路、不采购独立显卡的前提下，利用普通 Intel 核显 PC 本地完成人员核验与信号灯状态记录，降低部署门槛。"),
            ("学术研究意义：", "围绕开放集人脸质量筛选、信号灯数据增强约束、多标签灯态识别和时序防抖状态机开展控制变量对比实验，总结可靠的参数与边界设计依据。"),
        ],
        size_pt=14.2,
        space_after_pt=10.0,
    )

    tb_t4 = s4.shapes.add_textbox(Inches(0.72), Inches(3.25), Inches(11.9), Inches(0.38))
    p4 = tb_t4.text_frame.paragraphs[0]
    r4 = p4.add_run(); r4.text = "现有常见开源做法与本课题设计思路对比："
    _set_run_font(r4, 14, BLUE_MAIN, bold=True)

    _add_simple_table(
        s4, 0.72, 3.72, 11.90, 2.95,
        headers=["对比方面", "常见开源单模型做法", "本课题拟采用方案"],
        rows=[
            ["模型组织", "单 YOLO 合练人脸与信号灯，增强策略互相冲突", "人脸与信号灯双分支解耦，各自独立训练维护"],
            ["人脸核验", "直接裁剪提特征，侧脸与模糊帧容易误认陌生人", "5 点仿射对齐 + 四维质量门控 + 双阈值拒识"],
            ["交通信号灯", "沿用默认色相抖动与翻转增强，夜间白芯易误判", "禁用色相与翻转增强 + 二阶段分类 + 外环光晕校验"],
            ["工业塔灯", "单标签 Softmax 无法多灯同亮，数帧判闪受掉帧影响", "三通道 Sigmoid 多标签 + 单调时间戳抗频闪状态机"],
            ["本地运行", "纯 CPU 帧率较低，缺少完整交互软件", "OpenVINO 调用 Intel 核显加速 + 桌面/Web 双端界面"],
        ],
        col_widths=[1.85, 5.00, 5.05],
        font_size=12.0,
    )

    # =========================================================================
    # SLIDE 5: 03 总体设计方案 (Simple Native PowerPoint Flowchart!)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _set_bg_white(s5)
    _add_clean_header(s5, "三、总体设计方案", 5)

    # Simple, crisp student-drawn 3-stage horizontal flowchart
    _add_flow_box(s5, 0.72, 2.25, 2.35, 2.25, "视频接入与质检\n\nUSB / MP4 / RTSP\n单槽覆盖防延迟堆积\n黑屏/失焦/冻帧检测", BLUE_TINT, BLUE_MAIN, TEXT_DARK, 13.0)
    _add_arrow(s5, 3.18, 3.18, 0.52, 0.36, "right")

    # Middle dual-branch boxes
    _add_flow_box(s5, 3.82, 1.50, 4.35, 1.75, "分支 A：1:N 员工人脸核验\nSCRFD-10G (检测+5关键点) → 四维质量门控\n→ Umeyama 对齐 → ArcFace-R50 (512维)\n→ ByteTrack 多帧融合 + SQLite 底库检索", WHITE, BLUE_MAIN, TEXT_DARK, 12.2)
    _add_flow_box(s5, 3.82, 3.55, 4.35, 1.75, "分支 B：双域信号灯感知\n交通灯：YOLO11s + MobileNetV3 + 光晕与防抖\n工业塔灯：YOLO11n + 3通道 Sigmoid 多标签\n→ 单调时间戳抗频闪状态机 + 遮挡 UNKNOWN", WHITE, BLUE_MAIN, TEXT_DARK, 12.2)

    _add_arrow(s5, 8.28, 3.18, 0.52, 0.36, "right")

    # Right UI & Storage box
    _add_flow_box(s5, 8.92, 1.85, 3.70, 3.10, "OpenVINO 核显加速\n与本地双端软件\n\nIntel UHD 核显 + 缓存加速\nPySide6 工业桌面端\nFastAPI 离线 Web 端\nSQLite 事件日志与图表导出", BLUE_TINT, BLUE_MAIN, TEXT_DARK, 12.8)

    # Concise bottom tech stack line
    tb_b5 = s5.shapes.add_textbox(Inches(0.72), Inches(5.65), Inches(11.9), Inches(1.10))
    tf5 = tb_b5.text_frame; tf5.word_wrap = True
    p5a = tf5.paragraphs[0]; p5a.space_after = Pt(6)
    r5a1 = p5a.add_run(); r5a1.text = "开发环境与硬件平台："; _set_run_font(r5a1, 13.5, BLUE_MAIN, bold=True)
    r5a2 = p5a.add_run(); r5a2.text = "云端使用 Google Colab T4 GPU 完成训练，本地部署于个人笔记本（Intel i5-1340P + 16 GB 内存 + Intel UHD 核显，无独立显卡）。"; _set_run_font(r5a2, 13.5, TEXT_DARK)
    p5b = tf5.add_paragraph()
    r5b1 = p5b.add_run(); r5b1.text = "软件架构特点："; _set_run_font(r5b1, 13.5, BLUE_MAIN, bold=True)
    r5b2 = p5b.add_run(); r5b2.text = "桌面端与 Web 端共享同一底层核心引擎（vision_core），避免重复开发，且 Web 端不依赖外网资源，便于现场离线演示。"; _set_run_font(r5b2, 13.5, TEXT_DARK)

    # =========================================================================
    # SLIDE 6: 03 核心模块设计思路 (Clean 2-Column Split, No Heavy Boxes)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _set_bg_white(s6)
    _add_clean_header(s6, "三、核心算法模块设计思路", 6)

    # Left column header strip
    lh = s6.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.72), Inches(1.32), Inches(5.65), Inches(0.46))
    lh.fill.solid(); lh.fill.fore_color.rgb = BLUE_TINT; lh.line.color.rgb = BLUE_SUB; lh.line.width = Pt(0.8)
    _no_shadow(lh)
    plh = lh.text_frame.paragraphs[0]; plh.alignment = PP_ALIGN.CENTER; lh.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    rlh = plh.add_run(); rlh.text = "1. 1:N 员工人脸核验模块"; _set_run_font(rlh, 15, BLUE_MAIN, bold=True)

    _add_bullet_list(
        s6, 0.72, 1.98, 5.65, 4.75,
        [
            ("检测与 5 点对齐：", "直接通过 OpenVINO 运行 SCRFD-10G 获取 5 个关键点，做 Umeyama 仿射变换对齐至 112×112 模板。"),
            ("四维质量过滤：", "在特征提取前拦截小脸（<55 px）、运动模糊、偏航侧脸及过暗过曝帧，减少误识风险。"),
            ("多帧融合与拒识：", "配合 ByteTrack 隔帧跟踪对最近 5 帧做质量加权融合，通过高阈值（0.45）与次高间隔（0.05）拦截陌生人。"),
            ("员工库管理：", "支持通过界面拍照或导入图片实时增删员工，并做入库防重检（0.62 阈值）。"),
        ],
        size_pt=13.5,
        space_after_pt=13.0,
    )

    # Right column header strip
    rh = s6.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.95), Inches(1.32), Inches(5.73), Inches(0.46))
    rh.fill.solid(); rh.fill.fore_color.rgb = BLUE_TINT; rh.line.color.rgb = BLUE_SUB; rh.line.width = Pt(0.8)
    _no_shadow(rh)
    prh = rh.text_frame.paragraphs[0]; prh.alignment = PP_ALIGN.CENTER; rh.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    rrh = prh.add_run(); rrh.text = "2. 交通信号灯与工业三色塔灯模块"; _set_run_font(rrh, 15, BLUE_MAIN, bold=True)

    _add_bullet_list(
        s6, 6.95, 1.98, 5.73, 4.75,
        [
            ("训练增强约束：", "微调交通灯检测器时关闭色相偏移（hsv_h=0）和翻转（flip=0），防止红黄串类与方向反转。"),
            ("夜间过曝核验：", "一阶段定位后接 MobileNetV3 细分类，夜间灯芯发白时结合灯珠外环光晕色度交叉核验，并做 300 ms 防抖。"),
            ("塔灯多标签分类：", "将分类头改为红、黄、绿三通道独立 Sigmoid，支持全部 8 种亮灭组合（含红常亮+黄闪烁）。"),
            ("时间戳抗频闪：", "按单调时钟构建 2.4 s 滑动窗，滤除 <110 ms 的 PWM 瞬灭毛刺，遮挡超 1 s 输出 UNKNOWN 保护。"),
        ],
        size_pt=13.5,
        space_after_pt=13.0,
    )

    # =========================================================================
    # SLIDE 7: 04 当前进度与阶段性测试 (Humble Opening-Defense Framing + 2 Clear Charts)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _set_bg_white(s7)
    _add_clean_header(s7, "四、当前进度与阶段性测试结果", 7)

    tb_p7 = s7.shapes.add_textbox(Inches(0.72), Inches(1.18), Inches(11.9), Inches(0.45))
    p7 = tb_p7.text_frame.paragraphs[0]
    r7 = p7.add_run()
    r7.text = "目前已完成系统基础框架搭建、公开数据集（S2TLD / LFW）初步模型训练与本机 Intel 核显部署联调："
    _set_run_font(r7, 13.8, TEXT_DARK, bold=True)

    _add_pic_fit(s7, FIG_DIR / "fig8_s2tld_5model_ablation_bar.png", 0.55, 1.72, 6.05, 3.65)
    tb_c1 = s7.shapes.add_textbox(Inches(0.55), Inches(5.38), Inches(6.05), Inches(0.32))
    pc1 = tb_c1.text_frame.paragraphs[0]; pc1.alignment = PP_ALIGN.CENTER
    rc1 = pc1.add_run(); rc1.text = "图 1  S2TLD 1080p 交通灯模型对比与增强消融初测"; _set_run_font(rc1, 10.8, TEXT_GRAY)

    _add_pic_fit(s7, FIG_DIR / "fig4_face_ablation_roc_comparison.png", 6.72, 1.72, 6.05, 3.65)
    tb_c2 = s7.shapes.add_textbox(Inches(6.72), Inches(5.38), Inches(6.05), Inches(0.32))
    pc2 = tb_c2.text_frame.paragraphs[0]; pc2.alignment = PP_ALIGN.CENTER
    rc2 = pc2.add_run(); rc2.text = "图 2  LFW 开放集 1:N 人脸对齐与质量门控对比"; _set_run_font(rc2, 10.8, TEXT_GRAY)

    # Clean bottom bullet takeaway
    _add_bullet_list(
        s7, 0.72, 5.78, 11.9, 1.15,
        [
            ("算法初测：", "关闭色相/翻转增强后 S2TLD 测试集 mAP@0.5 达 93.57%～94.97% 且红误判绿为 0 次；LFW 开放集引入对齐和质量门控后 EER 由 2.333% 降至 0.394%。"),
            ("本机部署：", "在无独显 i5 核显笔记本上通过 OpenVINO 调度，初步联调帧率约 21 FPS（延迟约 36 ms），PySide6 桌面端和本地 Web 端原型均已跑通。"),
        ],
        size_pt=12.2,
        space_after_pt=5.0,
    )

    # =========================================================================
    # SLIDE 8: 04 后续工作计划与致谢
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _set_bg_white(s8)
    _add_clean_header(s8, "四、后续工作计划", 8)

    _add_simple_table(
        s8, 0.72, 1.38, 11.90, 2.85,
        headers=["时间阶段", "计划完成的主要工作", "阶段目标"],
        rows=[
            ["已完成（前期）", "文献查阅、三层系统框架设计、公开数据集初步训练与核显原型联调", "确定技术路线与可行性"],
            ["第 1 ～ 3 周", "补充实体三色报警灯在不同光照和遮挡下的实拍测试样本，开展微调验证", "缩小合成数据与实拍场景差异"],
            ["第 4 ～ 6 周", "完善系统界面交互与日志异常处理，按学校格式规范撰写毕业论文初稿并修改", "完成论文初稿与实验章节"],
            ["第 7 ～ 8 周", "论文查重、终稿排版定稿，准备结题答辩现场演示与备份视频", "顺利完成毕业设计结题答辩"],
        ],
        col_widths=[2.10, 6.70, 3.10],
        font_size=12.5,
    )

    # Simple honest limitations note
    tb_l8 = s8.shapes.add_textbox(Inches(0.72), Inches(4.52), Inches(11.9), Inches(0.85))
    tfl8 = tb_l8.text_frame; tfl8.word_wrap = True
    pl8 = tfl8.paragraphs[0]; pl8.line_spacing = 1.3
    rl8a = pl8.add_run(); rl8a.text = "后续重点难点："; _set_run_font(rl8a, 13.5, BLUE_MAIN, bold=True)
    rl8b = pl8.add_run(); rl8b.text = "工业三色塔灯当前主要用域随机化数据完成冷启动，下一阶段重点通过实拍数据提升泛化能力；同时进一步评估复杂逆光和反光场景下的误报控制。"; _set_run_font(rl8b, 13.2, TEXT_DARK)

    # Simple sincere closing banner
    ack_bar = s8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(2.50), Inches(5.65), Inches(8.33), Inches(1.00))
    ack_bar.adjustments[0] = 0.15
    ack_bar.fill.solid(); ack_bar.fill.fore_color.rgb = BLUE_TINT
    ack_bar.line.color.rgb = BLUE_SUB; ack_bar.line.width = Pt(1.0)
    _no_shadow(ack_bar)
    ack_bar.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    pa = ack_bar.text_frame.paragraphs[0]; pa.alignment = PP_ALIGN.CENTER
    ra = pa.add_run(); ra.text = "汇报完毕，感谢各位老师的聆听，恳请批评指正。"
    _set_run_font(ra, 18.5, BLUE_MAIN, bold=True)

    out_path = OUT_DIR / "开题答辩PPT_自然蓝白风_推荐.pptx"
    prs.save(str(out_path))
    print(f"[OK] Saved natural human-style blue-white PPT -> {out_path} ({len(prs.slides)} slides)")
    return out_path


if __name__ == "__main__":
    build_natural_student_deck()
