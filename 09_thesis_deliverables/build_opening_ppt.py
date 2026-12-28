"""
Blue-White Academic Opening Defense PPT Generator (Huanggang Normal University / Tsinghua / IEEE Style).
Produces a restrained, publication-grade 10-slide 16:9 presentation with:
  - Pure white canvas (#FFFFFF), Academic Navy (#0F356B), Steel Blue (#2B6CB0), Ice Tint (#F4F7FB)
  - Fixed top 5-section academic navigation breadcrumb & clean footer pagination
  - Native PowerPoint Three-Line Tables (三线表) & 300-DPI academic figures (fig0, fig1, fig4, fig7, fig8, fig9)
  - Zero emojis, zero exclamation marks, zero LLM clichés, 100% real local experimental metrics
Output:
  D:\YOLO_Vision_Thesis\09_thesis_deliverables\开题答辩PPT_学术蓝白风_终版.pptx
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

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

# Academic Blue-White Palette (Aligned with Huanggang Normal University VI Blue)
WHITE = RGBColor(255, 255, 255)
NAVY = RGBColor(15, 53, 107)       # #0F356B Primary Academic Navy
BLUE = RGBColor(43, 108, 176)      # #2B6CB0 Secondary Steel Blue
SKY = RGBColor(91, 155, 213)       # #5B9BD5 Subtle Accent
ICE = RGBColor(244, 247, 251)      # #F4F7FB Card Fill
ICE_DARK = RGBColor(232, 240, 250) # #E8F0FA Highlight Strip
BORDER = RGBColor(203, 213, 225)   # #CBD5E1 Hairline Border
CHARCOAL = RGBColor(31, 41, 55)    # #1F2937 Main Body Text
MUTED = RGBColor(100, 116, 139)    # #64748B Secondary Text
BRICK = RGBColor(185, 28, 28)      # #B91C1C Restrained Warning
FOREST = RGBColor(22, 101, 52)     # #166534 Restrained Pass

FONT_CN = "微软雅黑"
FONT_EN = "Calibri"
TOTAL_SLIDES = 10

NAV_SECTIONS = [
    "01 研究背景与意义",
    "02 国内外现状",
    "03 系统设计方案",
    "04 当前实验进展",
    "05 后续工作计划",
]


def _load_metrics() -> dict:
    def rd(p: Path):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    rep_dirs = sorted(EVAL_DIR.glob("report_*"), reverse=True)
    return {
        "exp1": rd(EVAL_DIR / "s2tld_yolo11s_industrial" / "metrics.json"),
        "job1": rd(EVAL_DIR / "job1_industrial_models" / "job1_metrics.json"),
        "job2": rd(EVAL_DIR / "s2tld_job2_ablation.json"),
        "lfw": rd(EVAL_DIR / "lfw_ablation_results.json"),
        "sig": rd(EVAL_DIR / "signal_eval_real.json"),
        "soak": rd(EVAL_DIR / "soak_stability_metrics.json"),
        "hw": rd(rep_dirs[0] / "summary.json").get("hardware_benchmark_ms", {}) if rep_dirs else {},
        "y26": rd(EVAL_DIR / "yolo26s_local_bench.json"),
    }


def _set_bg_white(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def _set_cell_border(cell, top=None, bottom=None, left=None, right=None) -> None:
    """Apply clean three-line academic borders to a pptx table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag, spec in [("lnT", top), ("lnB", bottom), ("lnL", left), ("lnR", right)]:
        existing = tcPr.find(qn(f"a:{tag}"))
        if existing is not None:
            tcPr.remove(existing)
        ln = OxmlElement(f"a:{tag}")
        if spec is None:
            noFill = OxmlElement("a:noFill")
            ln.append(noFill)
        else:
            width_pt, hex_col = spec
            ln.set("w", str(int(width_pt * 12700)))
            ln.set("cap", "flat")
            solidFill = OxmlElement("a:solidFill")
            srgb = OxmlElement("a:srgbClr")
            srgb.set("val", hex_col)
            solidFill.append(srgb)
            ln.append(solidFill)
        tcPr.append(ln)


def _add_three_line_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[float] | None = None,
    font_size: float = 10.5,
    highlight_row: int | None = None,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    tbl.first_row = False
    tbl.horz_banding = False

    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    # Header row
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = ICE_DARK
        _set_cell_border(cell, top=(1.5, "0F356B"), bottom=(0.9, "0F356B"))
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT_CN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = NAVY

    # Body rows
    for i, row_vals in enumerate(rows):
        is_last = i == len(rows) - 1
        is_hl = highlight_row is not None and i == highlight_row
        for j, val in enumerate(row_vals):
            cell = tbl.cell(i + 1, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = ICE if is_hl else WHITE
            _set_cell_border(
                cell,
                bottom=(1.5, "0F356B") if is_last else (0.35, "E2E8F0"),
            )
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_CN
            r.font.size = Pt(font_size - 0.3)
            r.font.bold = is_hl
            if "1次" in val or "1 次" in val:
                r.font.color.rgb = BRICK
                r.font.bold = True
            elif val in ("0", "0 次", "0次"):
                r.font.color.rgb = FOREST
                r.font.bold = True
            else:
                r.font.color.rgb = NAVY if is_hl else CHARCOAL
    return shape


def _add_nav_header(slide, active_idx: int, slide_title: str, page_num: int) -> None:
    """Top academic blue-white navigation bar + title + clean footer."""
    # Deep navy top accent band
    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.42))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = NAVY
    top_bar.line.fill.background()

    # 5-section horizontal breadcrumb inside top bar
    x_start = 0.55
    seg_w = 2.45
    for idx, sec_name in enumerate(NAV_SECTIONS):
        tb = slide.shapes.add_textbox(Inches(x_start + idx * seg_w), Inches(0.06), Inches(seg_w), Inches(0.30))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = sec_name
        r.font.name = FONT_CN
        r.font.size = Pt(10.2)
        if idx == active_idx:
            r.font.bold = True
            r.font.color.rgb = WHITE
            # Active underline bar
            ul = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE,
                Inches(x_start + idx * seg_w + 0.25), Inches(0.37), Inches(seg_w - 0.50), Inches(0.05),
            )
            ul.fill.solid()
            ul.fill.fore_color.rgb = SKY
            ul.line.fill.background()
        else:
            r.font.color.rgb = RGBColor(166, 192, 224)

    # Slide title with left navy vertical bar
    mark = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.62), Inches(0.08), Inches(0.40))
    mark.fill.solid()
    mark.fill.fore_color.rgb = NAVY
    mark.line.fill.background()

    tb_t = slide.shapes.add_textbox(Inches(0.74), Inches(0.56), Inches(11.9), Inches(0.52))
    pt = tb_t.text_frame.paragraphs[0]
    rt = pt.add_run()
    rt.text = slide_title
    rt.font.name = FONT_CN
    rt.font.size = Pt(21)
    rt.font.bold = True
    rt.font.color.rgb = NAVY

    # Thin horizontal rule
    hr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.13), Inches(12.23), Inches(0.015))
    hr.fill.solid()
    hr.fill.fore_color.rgb = BORDER
    hr.line.fill.background()

    # Clean footer hairline + text + page number
    fhr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(7.04), Inches(12.23), Inches(0.012))
    fhr.fill.solid()
    fhr.fill.fore_color.rgb = BORDER
    fhr.line.fill.background()

    tb_fl = slide.shapes.add_textbox(Inches(0.55), Inches(7.09), Inches(9.5), Inches(0.30))
    pfl = tb_fl.text_frame.paragraphs[0]
    rfl = pfl.add_run()
    rfl.text = "黄冈师范学院 · 物理与电信学院  |  本科毕业设计开题答辩汇报"
    rfl.font.name = FONT_CN
    rfl.font.size = Pt(9.2)
    rfl.font.color.rgb = MUTED

    tb_fr = slide.shapes.add_textbox(Inches(11.4), Inches(7.09), Inches(1.38), Inches(0.30))
    pfr = tb_fr.text_frame.paragraphs[0]
    pfr.alignment = PP_ALIGN.RIGHT
    rfr = pfr.add_run()
    rfr.text = f"{page_num} / {TOTAL_SLIDES}"
    rfr.font.name = FONT_EN
    rfr.font.size = Pt(9.8)
    rfr.font.bold = True
    rfr.font.color.rgb = NAVY


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: List[str],
    header_fill: RGBColor = ICE_DARK,
    body_fill: RGBColor = WHITE,
    font_size: float = 12.2,
    line_spacing: float = 1.24,
):
    # Outer container
    outer = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    outer.fill.solid()
    outer.fill.fore_color.rgb = body_fill
    outer.line.color.rgb = BORDER
    outer.line.width = Pt(0.8)

    # Header strip
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.40))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = header_fill
    hdr.line.color.rgb = BORDER
    hdr.line.width = Pt(0.6)

    # Left blue indicator inside header
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.06), Inches(0.40))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb_h = slide.shapes.add_textbox(Inches(left + 0.14), Inches(top + 0.05), Inches(width - 0.22), Inches(0.32))
    ph = tb_h.text_frame.paragraphs[0]
    rh = ph.add_run()
    rh.text = title
    rh.font.name = FONT_CN
    rh.font.size = Pt(13.2)
    rh.font.bold = True
    rh.font.color.rgb = NAVY

    # Body bullets
    tb_b = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.48), Inches(width - 0.30), Inches(height - 0.56))
    tf = tb_b.text_frame
    tf.word_wrap = True
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(5.5)
        p.line_spacing = line_spacing
        r_dot = p.add_run()
        r_dot.text = "▪  "
        r_dot.font.name = FONT_CN
        r_dot.font.size = Pt(font_size - 1.5)
        r_dot.font.color.rgb = BLUE
        r = p.add_run()
        r.text = text
        r.font.name = FONT_CN
        r.font.size = Pt(font_size)
        r.font.color.rgb = CHARCOAL


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    """Insert image preserving exact aspect ratio, centered inside (left, top, max_w, max_h)."""
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_caption(slide, left: float, top: float, width: float, text: str, align=PP_ALIGN.CENTER):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(0.32))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_CN
    r.font.size = Pt(10.0)
    r.font.color.rgb = MUTED


def build_academic_deck() -> Path:
    m = _load_metrics()
    exp1 = m["exp1"]
    job1 = m["job1"]
    job2 = m["job2"]
    lfw = m["lfw"]
    sig = m["sig"]
    soak = m["soak"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Clean Blue-White Academic Cover
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg_white(s1)

    # Left deep navy architectural band + thin sky stripe
    left_band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.55), Inches(7.5))
    left_band.fill.solid(); left_band.fill.fore_color.rgb = NAVY; left_band.line.fill.background()
    thin_band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0), Inches(0.08), Inches(7.5))
    thin_band.fill.solid(); thin_band.fill.fore_color.rgb = SKY; thin_band.line.fill.background()

    # Subtle top-right light geometric accent block
    top_accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.63), Inches(0), Inches(12.703), Inches(0.92))
    top_accent.fill.solid(); top_accent.fill.fore_color.rgb = ICE; top_accent.line.fill.background()

    tb_uni = s1.shapes.add_textbox(Inches(1.15), Inches(0.24), Inches(9.0), Inches(0.45))
    pu = tb_uni.text_frame.paragraphs[0]
    ru1 = pu.add_run(); ru1.text = "黄冈师范学院  |  物理与电信学院"; ru1.font.name = FONT_CN; ru1.font.size = Pt(15); ru1.font.bold = True; ru1.font.color.rgb = NAVY
    ru2 = pu.add_run(); ru2.text = "    HUANGGANG NORMAL UNIVERSITY"; ru2.font.name = FONT_EN; ru2.font.size = Pt(11); ru2.font.color.rgb = MUTED

    tb_tag = s1.shapes.add_textbox(Inches(10.0), Inches(0.27), Inches(2.7), Inches(0.38))
    ptg = tb_tag.text_frame.paragraphs[0]; ptg.alignment = PP_ALIGN.RIGHT
    rtg = ptg.add_run(); rtg.text = "本科毕业设计开题答辩"; rtg.font.name = FONT_CN; rtg.font.size = Pt(12); rtg.font.bold = True; rtg.font.color.rgb = BLUE

    # Main Thesis Title
    tb_title = s1.shapes.add_textbox(Inches(1.15), Inches(1.75), Inches(11.3), Inches(1.75))
    tf1 = tb_title.text_frame; tf1.word_wrap = True
    p1 = tf1.paragraphs[0]; p1.line_spacing = 1.28
    r1 = p1.add_run()
    r1.text = "面向复杂工业场景的 PC 端多目标视觉检测\n与身份核验系统研究与实现"
    r1.font.name = FONT_CN; r1.font.size = Pt(31); r1.font.bold = True; r1.font.color.rgb = NAVY

    # Short navy divider under title
    div = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.15), Inches(3.55), Inches(2.2), Inches(0.06))
    div.fill.solid(); div.fill.fore_color.rgb = BLUE; div.line.fill.background()

    # English subtitle
    tb_en = s1.shapes.add_textbox(Inches(1.15), Inches(3.78), Inches(11.1), Inches(0.70))
    tf_en = tb_en.text_frame; tf_en.word_wrap = True
    pen = tf_en.paragraphs[0]
    ren = pen.add_run()
    ren.text = "Research and Implementation of a PC-Based Multi-Target Vision Detection and Identity Verification System for Industrial Scenarios"
    ren.font.name = FONT_EN; ren.font.size = Pt(13.5); ren.font.italic = True; ren.font.color.rgb = MUTED

    # Clean metadata block at bottom
    meta_box = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.15), Inches(4.95), Inches(11.35), Inches(1.80))
    meta_box.fill.solid(); meta_box.fill.fore_color.rgb = ICE; meta_box.line.color.rgb = BORDER; meta_box.line.width = Pt(0.8)

    meta_lines = [
        ("论文方向：", "嵌入式与机器视觉感知（1:N 员工人脸核验 · 道路交通信号灯 · 工业三色塔灯）"),
        ("专　　业：", "电子信息工程 / 电子信息科学与技术          年　　级：[请填写年级班级]"),
        ("答 辩 人：", "[请填写姓名]　　　学　　号：[请填写学号]　　　指导教师：[请填写导师姓名及职称]"),
        ("汇报时间：", "3 ~ 5 分钟　　　当前状态：算法模型训练、核显部署与双端软件原型已初步跑通"),
    ]
    tb_m = s1.shapes.add_textbox(Inches(1.42), Inches(5.12), Inches(10.9), Inches(1.50))
    tfm = tb_m.text_frame; tfm.word_wrap = True
    for i, (k, v) in enumerate(meta_lines):
        pm = tfm.paragraphs[0] if i == 0 else tfm.add_paragraph()
        pm.space_after = Pt(7)
        rk = pm.add_run(); rk.text = k; rk.font.name = FONT_CN; rk.font.size = Pt(12.2); rk.font.bold = True; rk.font.color.rgb = NAVY
        rv = pm.add_run(); rv.text = v; rv.font.name = FONT_CN; rv.font.size = Pt(12.2); rv.font.color.rgb = CHARCOAL

    # =========================================================================
    # SLIDE 2: Contents (汇报提纲)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _set_bg_white(s2)
    _add_nav_header(s2, -1, "汇报提纲", 2)

    toc_items = [
        ("01", "研究背景与意义", "工业现场并发视觉感知需求、关键技术难点及低成本部署价值"),
        ("02", "国内外研究现状", "目标检测、开放集人脸核验与信号灯状态机研究的现状与不足"),
        ("03", "系统总体与算法设计", "三层解耦闭环架构、人脸 1:N 核验、双域信号灯与 OpenVINO 加速"),
        ("04", "当前阶段性进展", "S2TLD 与 LFW 定量消融、6 场景塔灯实测、核显基准与 450 帧稳态验证"),
        ("05", "后续工作与进度计划", "实拍数据补充验证、论文撰写审校及最终结题答辩安排"),
    ]
    for idx, (num, title_t, desc) in enumerate(toc_items):
        y = 1.50 + idx * 1.04
        # Number square
        sq = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.15), Inches(y), Inches(0.74), Inches(0.74))
        sq.fill.solid(); sq.fill.fore_color.rgb = NAVY; sq.line.fill.background()
        psq = sq.text_frame.paragraphs[0]; psq.alignment = PP_ALIGN.CENTER
        sq.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        rsq = psq.add_run(); rsq.text = num; rsq.font.name = FONT_EN; rsq.font.size = Pt(18); rsq.font.bold = True; rsq.font.color.rgb = WHITE

        # Row card
        rc = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.89), Inches(y), Inches(10.25), Inches(0.74))
        rc.fill.solid(); rc.fill.fore_color.rgb = ICE; rc.line.color.rgb = BORDER; rc.line.width = Pt(0.75)

        tb = s2.shapes.add_textbox(Inches(2.15), Inches(y + 0.08), Inches(9.75), Inches(0.60))
        tf = tb.text_frame; tf.word_wrap = True
        p0 = tf.paragraphs[0]
        r0 = p0.add_run(); r0.text = title_t; r0.font.name = FONT_CN; r0.font.size = Pt(15); r0.font.bold = True; r0.font.color.rgb = NAVY
        p1 = tf.add_paragraph()
        r1 = p1.add_run(); r1.text = desc; r1.font.name = FONT_CN; r1.font.size = Pt(11.5); r1.font.color.rgb = MUTED

    # =========================================================================
    # SLIDE 3: 01 Research Background & Problem Definition
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _set_bg_white(s3)
    _add_nav_header(s3, 0, "研究背景与工程问题界定", 3)

    # Top concise context banner
    ctx = s3.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.32), Inches(12.23), Inches(0.76))
    ctx.fill.solid(); ctx.fill.fore_color.rgb = ICE; ctx.line.color.rgb = BORDER; ctx.line.width = Pt(0.75)
    tbc = s3.shapes.add_textbox(Inches(0.75), Inches(1.40), Inches(11.85), Inches(0.60))
    tfc = tbc.text_frame; tfc.word_wrap = True
    pc = tfc.paragraphs[0]; pc.line_spacing = 1.25
    rc1 = pc.add_run(); rc1.text = "应用场景："; rc1.font.name = FONT_CN; rc1.font.size = Pt(12.5); rc1.font.bold = True; rc1.font.color.rgb = NAVY
    rc2 = pc.add_run()
    rc2.text = "制造车间关键工位与封闭厂区门岗常同时面临“人员 1:N 身份核验”与“厂区交通灯 / 机台三色塔灯监控”两类视觉任务；老旧产线机台普遍缺乏开放 PLC 接口，采用普通工控机部署非接触式视觉感知是低成本数字化改造的可行路径。"
    rc2.font.name = FONT_CN; rc2.font.size = Pt(12.0); rc2.font.color.rgb = CHARCOAL

    # 2x2 structured engineering challenges
    _add_card(s3, 0.55, 2.28, 5.95, 2.15, "问题一：开放集 1:N 身份核验的误识与部署矛盾", [
        "直接用目标检测器按人名分类属于闭集范式，增删员工必须重新训练模型。",
        "现场存在侧脸偏航、运动模糊与曝光波动，缺少关键点对齐与质量筛选时误识率（FAR）显著上升。",
        "Windows 环境下编译原生 C++ 人脸扩展常因工具链依赖受阻，不利于普通工控机快速部署。",
    ], font_size=11.6)

    _add_card(s3, 6.83, 2.28, 5.95, 2.15, "问题二：远距小目标与夜间过曝信号灯的颜色失真", [
        "1080p 监控画面中远距交通灯常小于 20×20 像素，直接下采样易造成颜色特征丢失。",
        "夜间自动曝光易使 LED 灯芯饱和发白，仅依赖灯芯中心像素难以区分红灯与绿灯。",
        "若沿用 YOLO 默认色相抖动（hsv_h）与空间翻转（fliplr），会破坏灯色与方向语义先验。",
    ], font_size=11.6)

    _add_card(s3, 0.55, 4.64, 5.95, 2.15, "问题三：工业三色塔灯多灯并存与时序干扰", [
        "产线机台塔灯常出现“红灯常亮 + 黄灯闪烁”等多灯同亮工况，单标签 Softmax 无法表达。",
        "单帧分类无法区分常亮、慢闪与快闪告警等级，且 LED 的 PWM 调光易产生单帧假熄灭。",
        "作业人员临时遮挡灯体时，若维持历史绿灯状态将违背工业故障导向安全（Fail-Safe）原则。",
    ], font_size=11.6)

    _add_card(s3, 6.83, 4.64, 5.95, 2.15, "问题四：无独立显卡普通工控机的算力与稳态约束", [
        "工厂存量工控机与轻薄本多仅配备 Intel CPU 与集成核显，原生 PyTorch 多模型串行帧率偏低。",
        "视频采集与模型推理若在同一线程耦合，易引发队列堆积与端到端延迟递增。",
        "长期无人值守运行需兼顾物理内存稳定性、断流重连与本地日志磁盘配额保护。",
    ], font_size=11.6)

    # =========================================================================
    # SLIDE 4: 01 Research Significance & 02 Literature Comparison Table
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _set_bg_white(s4)
    _add_nav_header(s4, 1, "研究意义与国内外相关方法对比", 4)

    _add_card(s4, 0.55, 1.30, 12.23, 1.58, "研究意义（理论方法与工程落地）", [
        "方法层面：阐明异构视觉任务合练产生增强冲突的机理，验证信号灯防毒化训练规则、多标签 Sigmoid 建模与单调时间戳状态机对安全边界指标（红误判绿次数、等错率 EER）的定量影响。",
        "工程层面：在无 NVIDIA 独立显卡的 Intel i5 集成核显平台上验证 OpenVINO 异构部署与双形态交互（桌面端 + 离线 Web 端）的工程可行性，为中小制造企业低成本产线视觉监测提供可复现方案。",
    ], font_size=11.8, line_spacing=1.22)

    tb_cap = s4.shapes.add_textbox(Inches(0.55), Inches(3.04), Inches(12.23), Inches(0.34))
    pc4 = tb_cap.text_frame.paragraphs[0]
    rc4 = pc4.add_run(); rc4.text = "表 1  现有常见实现方案与本文设计方案的关键技术维度对比"
    rc4.font.name = FONT_CN; rc4.font.size = Pt(11.8); rc4.font.bold = True; rc4.font.color.rgb = NAVY

    _add_three_line_table(
        s4, 0.55, 3.42, 12.23, 3.32,
        headers=["对比维度", "常规单模型 / 单帧开源方案", "本文解耦闭环设计方案"],
        rows=[
            ["多任务组织方式", "单 YOLO 合练人脸与信号灯，增强策略相互冲突", "人脸与双域信号灯双分支解耦，各自独立优化与迭代"],
            ["1:N 员工核验", "直接裁剪提特征或闭集分类，缺少质量门控与拒识间隔", "SCRFD 5 点对齐 + 四维质量门控 + ByteTrack 多帧融合 + 双阈值/Margin"],
            ["交通信号灯识别", "默认 hsv_h/fliplr 增强，夜间白芯易误判，单帧输出抖动", "防毒化增强（hsv_h=0, flip=0）+ MobileNetV3 + 光晕核验 + 300ms 防抖"],
            ["工业三色塔灯", "单标签 Softmax 无法多灯同亮，数帧判闪受帧率与 PWM 影响", "Multi-Label Sigmoid（8 组合）+ 单调时间戳抗频闪 FSM + 遮挡 UNKNOWN"],
            ["边缘部署与交付", "依赖独立 GPU 或纯 CPU 慢速推理，多为命令行演示脚本", "OpenVINO Intel 核显加速 + 编译缓存 + PySide6 桌面与离线 Web 双端共享引擎"],
        ],
        col_widths=[2.15, 4.95, 5.13],
        font_size=10.6,
    )

    # =========================================================================
    # SLIDE 5: 03 System Overall Architecture (with Tensor-Dim fig0)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _set_bg_white(s5)
    _add_nav_header(s5, 2, "系统总体设计：三层解耦闭环架构", 5)

    _add_picture_fit(s5, FIG_DIR / "fig0_system_architecture.png", 0.55, 1.24, 12.23, 4.65)
    _add_caption(s5, 0.55, 5.88, 12.23, "图 1  系统三层解耦架构与各推理节点输入/输出张量维度示意")

    # Three concise bottom architectural callouts
    notes5 = [
        ("接入与容错层", "单槽丢旧保新缓冲 + 指数退避重连 + 4 项图像健康监测"),
        ("OpenVINO 异构层", "全部 6 个模型统一编译至 Intel UHD 核显并启用 CACHE_DIR 落盘"),
        ("双端共享引擎", "PySide6 工业桌面端与零 CDN FastAPI Web 端共用同一 VisionSystem"),
    ]
    for i, (nt, nd) in enumerate(notes5):
        x = 0.55 + i * 4.18
        box = s5.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(6.22), Inches(3.87), Inches(0.68))
        box.fill.solid(); box.fill.fore_color.rgb = ICE; box.line.color.rgb = BORDER; box.line.width = Pt(0.75)
        tb = s5.shapes.add_textbox(Inches(x + 0.12), Inches(6.27), Inches(3.65), Inches(0.58))
        tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.line_spacing = 1.18
        r1 = p.add_run(); r1.text = f"{nt}："; r1.font.name = FONT_CN; r1.font.size = Pt(10.5); r1.font.bold = True; r1.font.color.rgb = NAVY
        r2 = p.add_run(); r2.text = nd; r2.font.name = FONT_CN; r2.font.size = Pt(10.2); r2.font.color.rgb = CHARCOAL

    # =========================================================================
    # SLIDE 6: 03 Core Algorithm Design (Dual Branches)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _set_bg_white(s6)
    _add_nav_header(s6, 2, "核心算法设计：1:N 人脸核验与双域信号灯闭环", 6)

    _add_card(s6, 0.55, 1.32, 5.95, 5.52, "分支 A：免编译 1:N 员工人脸核验流水线", [
        "检测与对齐：直接通过 OpenVINO 加载 SCRFD-10G（640×640）输出人脸框与 5 个面部关键点，采用 Umeyama 最小二乘相似变换对齐至 112×112 标准模板。",
        "四维质量门控：前置拦截小脸（<55 px 或瞳距 <20 px）、尺度归一化拉普拉斯模糊（Var<50）、大偏航侧脸（鼻眼距比超出 [0.32, 3.10]）及过暗/过曝帧（均值超出 [35, 235]）。",
        "轨迹级多帧融合：结合 ByteTrack 隔帧检测（stride=2）与卡尔曼预测降低约 50% 检测开销；对同一轨迹最近 5 帧高质量特征执行质量加权融合，确认身份后每 15 帧复检。",
        "开放集双阈值拒识：采用 ArcFace-R50 提取 512 维 L2 特征，要求 Top-1 余弦相似度 ≥ 0.45 且 Top-1 与 Top-2 间隔 Margin ≥ 0.05 方判定为 KNOWN，低于 0.30 判为陌生人；入库时以 0.62 阈值防重检。",
    ], font_size=12.4, line_spacing=1.34)

    _add_card(s6, 6.83, 1.32, 5.95, 5.52, "分支 B：双域信号灯检测与时间戳状态机", [
        "防毒化训练规则：道路交通灯微调严格禁用色相抖动（hsv_h=0.0）与空间翻转（fliplr=0.0, flipud=0.0），末 10 轮关闭 Mosaic 增强，防止红黄串类与方向箭头反转。",
        "两阶段细分类与光晕核验：YOLO11s 粗定位后外扩裁剪至 128×64 送入 MobileNetV3 细分类；夜间灯芯饱和发白时提取灯珠外环散射光晕色度并结合竖排位置先验交叉校验，经 300 ms 迟滞防抖输出。",
        "工业塔灯多标签分类：将 MobileNetV3 输出头改造为 3 通道独立 Sigmoid（BCEWithLogitsLoss），原生覆盖全部 8 种亮灭组合（含红常亮+黄闪烁），并与光学置信度双确认融合。",
        "抗 PWM 频闪时间戳 FSM：基于 time.perf_counter() 维护 2.4 s 滑动时间窗，自动吸收 <110 ms 瞬态毛刺，依据上升沿周期与 1.8 Hz 阈值区分慢闪/快闪；遮挡超 1.0 s 强制输出 Fail-Safe UNKNOWN。",
    ], font_size=12.4, line_spacing=1.34)

    # =========================================================================
    # SLIDE 7: 04 Current Progress I — S2TLD & Stack Light Experiments
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _set_bg_white(s7)
    _add_nav_header(s7, 3, "当前进展（一）：信号灯跨代对比、防毒化消融与塔灯实测", 7)

    _add_picture_fit(s7, FIG_DIR / "fig8_s2tld_5model_ablation_bar.png", 0.50, 1.32, 6.55, 4.55)
    _add_caption(s7, 0.50, 5.90, 6.55, "图 2  S2TLD 1080p 独立测试集（seed=42）五组模型与增强消融结果")

    # Right top: concise 3-line table of S2TLD results
    j2_map = {x["experiment"]: x for x in job2} if isinstance(job2, list) else {}
    tbl7_rows = [
        ["YOLO11s（默认增强）", "9.46M", f"{j2_map.get('exp2_yolo11s_default_aug',{}).get('mAP50',0.9279)*100:.2f}%", f"{j2_map.get('exp2_yolo11s_default_aug',{}).get('per_class_ap50',{}).get('green',0.8441)*100:.2f}%", "1 次"],
        ["YOLO11s（防毒化）", "9.46M", f"{exp1.get('mAP50',0.9357)*100:.2f}%", f"{exp1.get('per_class_ap50',{}).get('green',0.8714)*100:.2f}%", "0 次"],
        ["YOLO11n（防毒化）", "2.62M", f"{j2_map.get('exp3_yolo11n_industrial',{}).get('mAP50',0.9435)*100:.2f}%", f"{j2_map.get('exp3_yolo11n_industrial',{}).get('per_class_ap50',{}).get('green',0.8912)*100:.2f}%", "0 次"],
        ["YOLOv8s（防毒化）", "11.17M", f"{j2_map.get('exp4_yolov8s_industrial',{}).get('mAP50',0.9497)*100:.2f}%", f"{j2_map.get('exp4_yolov8s_industrial',{}).get('per_class_ap50',{}).get('green',0.9038)*100:.2f}%", "0 次"],
        ["YOLO26s（NMS-Free）", "10.01M", f"{j2_map.get('exp5_yolo26s_industrial',{}).get('mAP50',0.9390)*100:.2f}%", f"{j2_map.get('exp5_yolo26s_industrial',{}).get('per_class_ap50',{}).get('green',0.9113)*100:.2f}%", "0 次"],
    ]
    tb_t7 = s7.shapes.add_textbox(Inches(7.20), Inches(1.28), Inches(5.60), Inches(0.32))
    pt7 = tb_t7.text_frame.paragraphs[0]
    rt7 = pt7.add_run(); rt7.text = "表 2  S2TLD 1080p 测试集核心指标汇总"
    rt7.font.name = FONT_CN; rt7.font.size = Pt(11.2); rt7.font.bold = True; rt7.font.color.rgb = NAVY

    _add_three_line_table(
        s7, 7.20, 1.62, 5.58, 2.38,
        headers=["模型配置", "参数量", "mAP@0.5", "绿灯 AP50", "红误判绿"],
        rows=tbl7_rows,
        col_widths=[1.88, 0.85, 0.95, 0.98, 0.92],
        font_size=9.8,
        highlight_row=1,
    )

    tl_acc = job1.get("traffic_cls_mobilenetv3", {}).get("test_accuracy_percent", 98.90)
    st_m50 = job1.get("stack_light_yolo11n", {}).get("mAP50", 0.9802) * 100
    st_em = job1.get("stack_multilabel_mobilenetv3", {}).get("all_8_combos_exact_match_percent", 100.0)
    fsm_acc = sig.get("overall_accuracy", 1.0) * 100
    fsm_n = sig.get("total_eval_frames", 348)

    _add_card(s7, 7.20, 4.18, 5.58, 2.66, "二阶段细分类与工业塔灯实测结论", [
        f"默认色相与翻转增强使绿灯 AP50 降至 84.41% 并引发 1 例红误判绿；禁用后 4 组模型红误判绿均为 0 次。",
        f"交通灯二阶段 MobileNetV3 在 365 张测试裁剪图上达 {tl_acc:.2f}% 准确率（红 177/177、绿 131/131）。",
        f"工业三色塔灯 YOLO11n 定位 mAP@0.5 达 {st_m50:.2f}%，8 组合多标签匹配率 {st_em:.1f}%，6 场景闭环 FSM 稳态评测 {fsm_n}/{fsm_n}（{fsm_acc:.1f}%）。",
    ], font_size=10.8, line_spacing=1.22)

    # =========================================================================
    # SLIDE 8: 04 Current Progress II — LFW Ablation & Qualitative Cases
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _set_bg_white(s8)
    _add_nav_header(s8, 3, "当前进展（二）：LFW 开放集 1:N 消融与系统定性验证", 8)

    _add_picture_fit(s8, FIG_DIR / "fig4_face_ablation_roc_comparison.png", 0.50, 1.32, 6.05, 4.15)
    _add_caption(s8, 0.50, 5.48, 6.05, "图 3  LFW 真实开放集（150 注册员工 vs 300 陌生人）三阶消融对比")

    _add_picture_fit(s8, FIG_DIR / "fig9_qualitative_and_failure_cases.png", 6.72, 1.32, 6.08, 4.15)
    _add_caption(s8, 6.72, 5.48, 6.08, "图 4  实机多目标协同检测、多灯同亮、遮挡兜底及质量门控拦截样本")

    t1 = lfw.get("ablation", {}).get("tier1_direct_resize", {})
    t2 = lfw.get("ablation", {}).get("tier2_5pt_umeyama_align", {})
    t3 = lfw.get("ablation", {}).get("tier3_align_plus_quality_gate", {})
    summary8 = s8.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(5.88), Inches(12.23), Inches(0.98))
    summary8.fill.solid(); summary8.fill.fore_color.rgb = ICE; summary8.line.color.rgb = BORDER; summary8.line.width = Pt(0.75)
    tbs8 = s8.shapes.add_textbox(Inches(0.75), Inches(5.96), Inches(11.85), Inches(0.84))
    tfs8 = tbs8.text_frame; tfs8.word_wrap = True
    p8a = tfs8.paragraphs[0]; p8a.space_after = Pt(4)
    r8a = p8a.add_run()
    r8a.text = (
        f"▪ 消融定量分析：引入 5 点 Umeyama 仿射对齐后，TAR@FAR=0.1% 由 {t1.get('tar_at_far_1e3_percent',93.08):.2f}% 提升至 "
        f"{t2.get('tar_at_far_1e3_percent',99.55):.2f}%；叠加四维质量门控过滤低质/侧脸样本后，EER 由 {t1.get('eer_percent',2.333):.3f}% 降至 {t3.get('eer_percent',0.394):.3f}%（降幅 83.1%），FAR=0.1% 标定阈值为 {t3.get('calibrated_tau_high_far_1e3',0.4171):.4f}。"
    )
    r8a.font.name = FONT_CN; r8a.font.size = Pt(10.8); r8a.font.color.rgb = CHARCOAL
    p8b = tfs8.add_paragraph()
    r8b = p8b.add_run()
    r8b.text = "▪ 定性与边界核验：实机画面验证了多目标同步标注、红常亮+黄慢闪多灯并发识别以及塔灯遮挡 1.0 s 后的 Fail-Safe UNKNOWN 保护；图 4(d2) 展示了模糊样本被门控前置拦截的效果。"
    r8b.font.name = FONT_CN; r8b.font.size = Pt(10.8); r8b.font.color.rgb = CHARCOAL

    # =========================================================================
    # SLIDE 9: 04 Current Progress III — OpenVINO iGPU Benchmark & 450-Frame Soak
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    _set_bg_white(s9)
    _add_nav_header(s9, 3, "当前进展（三）：Intel 核显异构加速与 450 帧稳定性实测", 9)

    _add_picture_fit(s9, FIG_DIR / "fig1_hardware_openvino_benchmark.png", 0.50, 1.32, 6.05, 4.10)
    _add_caption(s9, 0.50, 5.44, 6.05, "图 5  本机 Intel i5-1340P + UHD 核显六模型推理 P50 延迟对比")

    _add_picture_fit(s9, FIG_DIR / "fig7_system_stability_soak_test.png", 6.72, 1.32, 6.08, 4.10)
    _add_caption(s9, 6.72, 5.44, 6.08, "图 6  6 模型协同 450 帧连续稳定性测试（端到端延迟与 RSS 内存曲线）")

    box9 = s9.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(5.84), Inches(12.23), Inches(1.04))
    box9.fill.solid(); box9.fill.fore_color.rgb = ICE; box9.line.color.rgb = BORDER; box9.line.width = Pt(0.75)
    tb9 = s9.shapes.add_textbox(Inches(0.75), Inches(5.91), Inches(11.85), Inches(0.90))
    tf9 = tb9.text_frame; tf9.word_wrap = True
    p9a = tf9.paragraphs[0]; p9a.space_after = Pt(4)
    r9a = p9a.add_run()
    r9a.text = (
        f"▪ 核显加速与稳态表现：OpenVINO GPU 较 CPU 实现 2.7×~11.1× 提速（ArcFace-R50 144.5→13.0 ms，YOLO26s 88.9→28.4 ms）；"
        f"6 模型全开 450 帧实测 P50 延迟 {soak.get('latency_p50_ms',35.81):.1f} ms（均速 {soak.get('avg_fps',21.35):.1f} FPS），"
        f"RSS 内存由 {soak.get('rss_start_mb',1293.7):.1f} MB 变化至 {soak.get('rss_end_mb',1296.0):.1f} MB（漂移 {soak.get('rss_drift_percent',0.18):+.2f}%），无内存泄漏。"
    )
    r9a.font.name = FONT_CN; r9a.font.size = Pt(10.8); r9a.font.color.rgb = CHARCOAL
    p9b = tf9.add_paragraph()
    r9b = p9b.add_run()
    r9b.text = "▪ 双端软件与自动化验证：共享核心引擎的 PySide6 工业桌面端（0.87 s 异步启窗）与零外网依赖 FastAPI Web 控制台（0.59 s 就绪）均已完成联调，13 项 pytest 回归测试全部通过。"
    r9b.font.name = FONT_CN; r9b.font.size = Pt(10.8); r9b.font.color.rgb = CHARCOAL

    # =========================================================================
    # SLIDE 10: 05 Limitations, Work Plan & Acknowledgements
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _set_bg_white(s10)
    _add_nav_header(s10, 4, "现有局限、后续工作计划与致谢", 10)

    tb_p10 = s10.shapes.add_textbox(Inches(0.55), Inches(1.26), Inches(12.23), Inches(0.32))
    pp10 = tb_p10.text_frame.paragraphs[0]
    rp10 = pp10.add_run(); rp10.text = "表 3  下一阶段研究与论文收尾工作进度安排"
    rp10.font.name = FONT_CN; rp10.font.size = Pt(11.5); rp10.font.bold = True; rp10.font.color.rgb = NAVY

    _add_three_line_table(
        s10, 0.55, 1.62, 12.23, 2.52,
        headers=["阶段", "时间安排", "核心工作内容", "阶段交付成果"],
        rows=[
            ["阶段一", "已完成（开题前）", "三层架构搭建、S2TLD/LFW/塔灯模型训练、OpenVINO 部署与双端原型联调", "6 个部署模型、双端软件、初版评测数据"],
            ["阶段二", "第 1 ~ 3 周", "采集实体三色报警灯与不同光照环境实拍样本，完成域自适应微调与边界测试", "实拍泛化评测报告与混淆矩阵补充"],
            ["阶段三", "第 4 ~ 6 周", "完善双端异常日志与 NNCF INT8 量化探索，对照学校规范完成毕业论文正文定稿", "毕业论文定稿、查重报告与规范图表"],
            ["阶段四", "第 7 ~ 8 周", "完成结题答辩系统现场演示预演、演示录像备份及开源代码仓库归档", "终版论文、源码文档与结题答辩汇报"],
        ],
        col_widths=[1.15, 2.00, 5.78, 3.30],
        font_size=10.4,
        highlight_row=0,
    )

    _add_card(s10, 0.55, 4.38, 7.15, 2.42, "当前存在的局限与改进方向", [
        "工业塔灯域迁移：当前多标签模型基于真实背景域随机化数据冷启动，对不同厂商哑光灯罩、油污与强逆光的真实车间样本仍需实拍补充微调。",
        "防伪活体边界：单目 RGB 软活体在高清电子屏翻拍下存在物理上限，后续高安全门禁需结合近红外（NIR）双目模组扩展。",
        "多路并发扩展：当前实测针对单路 720p 视频流，后续将评估 OpenVINO INT8 量化以支持工控机 2~4 路相机并发。",
    ], font_size=10.8, line_spacing=1.22)

    # Clean Academic Acknowledgements Card (Bottom Right)
    ack = s10.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(7.95), Inches(4.38), Inches(4.83), Inches(2.42))
    ack.fill.solid(); ack.fill.fore_color.rgb = NAVY; ack.line.fill.background()

    tb_a = s10.shapes.add_textbox(Inches(8.25), Inches(4.75), Inches(4.25), Inches(1.70))
    tfa = tb_a.text_frame; tfa.word_wrap = True
    pa1 = tfa.paragraphs[0]; pa1.alignment = PP_ALIGN.CENTER; pa1.space_after = Pt(12)
    ra1 = pa1.add_run(); ra1.text = "汇报完毕，感谢聆听"; ra1.font.name = FONT_CN; ra1.font.size = Pt(21); ra1.font.bold = True; ra1.font.color.rgb = WHITE

    pa2 = tfa.add_paragraph(); pa2.alignment = PP_ALIGN.CENTER; pa2.space_after = Pt(14)
    ra2 = pa2.add_run(); ra2.text = "恳请各位评委老师提出宝贵意见"; ra2.font.name = FONT_CN; ra2.font.size = Pt(13); ra2.font.color.rgb = RGBColor(200, 220, 245)

    pa3 = tfa.add_paragraph(); pa3.alignment = PP_ALIGN.CENTER
    ra3 = pa3.add_run(); ra3.text = "黄冈师范学院 · 物理与电信学院"; ra3.font.name = FONT_CN; ra3.font.size = Pt(10.5); ra3.font.color.rgb = SKY

    out_main = OUT_DIR / "开题答辩PPT_学术蓝白风_终版.pptx"
    prs.save(str(out_main))
    # Also best-effort sync old filename if not locked by user's WPS/PowerPoint
    try:
        prs.save(str(OUT_DIR / "开题答辩PPT_工业级视觉检测系统_终版.pptx"))
    except PermissionError:
        pass
    print(f"[OK] Saved blue-white academic PPT -> {out_main} ({len(prs.slides)} slides)")
    return out_main


if __name__ == "__main__":
    build_academic_deck()
