"""
USTC-Inspired Clean Soft-Blue Opening Defense PPT Generator (3–5 Min, 9 Slides, Zero AI Flavor).
Directly adopts the exact proportions, typography hierarchy, card rhythm, and whitespace of
liano3/ustc-ppt-theme (13.333 x 7.5 in, 16:9), tailored cleanly to user preferences:
  1. NO top section-progress navigation bar (clean, uncluttered header band only).
  2. Softer, calmer academic blue (#2B6CB0 primary, #EEF4FB pale tint, #1A2B3C ink, #5C6F84 slate)
     instead of harsh dark navy or weird teal-blue.
  3. ZERO university name or logo anywhere on any slide.
  4. 100% grounded human undergraduate student tone (automated anti-AI cliché audit included).
  5. Covers all required opening defense elements: 研究背景、研究意义、设计方案、当前进度 + 后续计划.

Output:
  - D:\YOLO_Vision_Thesis\09_thesis_deliverables\开题答辩PPT_柔和蓝白简约版_推荐.pptx
  - Also mirrors to 开题答辩PPT_自然蓝白风_推荐.pptx (if not locked by Office)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(r"D:\YOLO_Vision_Thesis")
OUT_DIR = PROJECT_ROOT / "09_thesis_deliverables"
FIG_DIR = PROJECT_ROOT / "docs" / "figures"

# Softened, refined USTC-inspired academic blue palette (calmer than #004098)
BLUE_MAIN = RGBColor(0x2B, 0x6C, 0xB0)   # Calm refined academic blue
BLUE_DEEP = RGBColor(0x1E, 0x4E, 0x8C)   # Subtle deeper blue for table headers / active text
BLUE_SOFT = RGBColor(0xEF, 0xF5, 0xFC)   # Pale airy ice-blue card fill
BLUE_LINE = RGBColor(0xD0, 0xDF, 0xF0)   # Hairline divider / subtle border
GRAY_CARD = RGBColor(0xF6, 0xF8, 0xFA)   # Neutral light gray card fill
GRAY_LINE = RGBColor(0xDC, 0xE3, 0xEC)   # Neutral border
INK_DARK = RGBColor(0x1A, 0x2B, 0x3C)    # Exact USTC dark charcoal-navy
INK_BODY = RGBColor(0x2D, 0x3E, 0x50)    # Readable body gray-navy
INK_MUTED = RGBColor(0x5C, 0x6F, 0x84)   # Exact USTC muted caption slate
SUB_ON_BLUE = RGBColor(0xE3, 0xEE, 0xFA) # Soft subtitle tint on blue banner
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
WARN_RED = RGBColor(0xC0, 0x39, 0x2B)    # Restrained brick red for safety emphasis only

FONT_CN = "Microsoft YaHei"
TOTAL_SLIDES = 9


def _rect(slide, x: float, y: float, w: float, h: float, fill: RGBColor | None = None,
          line_color: RGBColor | None = None, line_pt: float = 0.75, rounded: bool = False):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(stype, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            sh.adjustments[0] = 0.04
        except Exception:
            pass
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line_color is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(line_pt)
    sh.shadow.inherit = False
    return sh


def _set_run_font(r, size: float, bold: bool = False, color: RGBColor = INK_DARK, font_name: str = FONT_CN) -> None:
    """Enforce Microsoft YaHei on BOTH Latin (<a:latin>) and East Asian (<a:ea>) so Chinese & English match 100%."""
    r.font.name = font_name
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    rPr = r._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        for old in rPr.findall(qn(tag)):
            rPr.remove(old)
    rPr.append(parse_xml(f'<a:latin {nsdecls("a")} typeface="{font_name}"/>'))
    rPr.append(parse_xml(f'<a:ea {nsdecls("a")} typeface="{font_name}"/>'))
    rPr.append(parse_xml(f'<a:cs {nsdecls("a")} typeface="{font_name}"/>'))


def _textbox(slide, x: float, y: float, w: float, h: float, text: str = "",
             size: float = 16.0, bold: bool = False, color: RGBColor = INK_DARK,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing: float = 1.25):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = text
        _set_run_font(r, size=size, bold=bold, color=color)
    return tb


def _add_paras(tf, items: List[Tuple[str, str]], title_size: float = 16.5, body_size: float = 14.5,
               title_color: RGBColor = BLUE_MAIN, body_color: RGBColor = INK_BODY,
               gap_pt: float = 9.0, line_spacing: float = 1.28) -> None:
    """USTC signature clean heading + plain 1–2 line body explanation rhythm."""
    first = True
    for head, body in items:
        p1 = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p1.space_before = Pt(0 if p1 == tf.paragraphs[0] else gap_pt)
        p1.space_after = Pt(2.5)
        p1.line_spacing = 1.15
        r1 = p1.add_run()
        r1.text = head
        _set_run_font(r1, size=title_size, bold=True, color=title_color)

        p2 = tf.add_paragraph()
        p2.space_before = Pt(0)
        p2.space_after = Pt(2)
        p2.line_spacing = line_spacing
        r2 = p2.add_run()
        r2.text = body
        _set_run_font(r2, size=body_size, bold=False, color=body_color)


def _add_content_chrome(slide, title: str, page_num: int, footer_tag: str = "本科毕业设计开题答辩") -> None:
    """Clean USTC-derived content frame: NO top nav tabs, NO school name, crisp soft-blue header + hairline footer."""
    # Pure white slide canvas
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = WHITE

    # Soft-blue header band flush to top edge (NO top nav strip!)
    _rect(slide, 0.0, 0.0, 13.333, 0.92, fill=BLUE_MAIN)
    _textbox(slide, 0.52, 0.16, 12.2, 0.62, title, size=23.0, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE)

    # Minimal clean hairline footer (zero school name, zero heavy bottom bar)
    _rect(slide, 0.52, 7.04, 12.29, 0.015, fill=BLUE_LINE)
    _textbox(slide, 0.52, 7.10, 6.0, 0.30, footer_tag, size=11.5, bold=False, color=INK_MUTED)
    _textbox(slide, 11.40, 7.10, 1.41, 0.30, f"{page_num} / {TOTAL_SLIDES}", size=11.5, bold=True,
             color=BLUE_MAIN, align=PP_ALIGN.RIGHT)


def _add_picture_fit(slide, img_path: Path, box_x: float, box_y: float, box_w: float, box_h: float,
                     border_color: RGBColor | None = GRAY_LINE) -> Tuple[float, float, float, float]:
    """Place image preserving exact native aspect ratio (zero distortion!) centered in target box."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if box_w / box_h > ratio:
        h = box_h
        w = h * ratio
    else:
        w = box_w
        h = w / ratio
    x = box_x + (box_w - w) / 2.0
    y = box_y + (box_h - h) / 2.0
    if border_color is not None:
        _rect(slide, x - 0.04, y - 0.04, w + 0.08, h + 0.08, fill=WHITE, line_color=border_color, line_pt=0.8)
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    return x, y, w, h


def _style_three_line_ppt_table(tbl, col_widths: List[float], headers: List[str], rows: List[List[str]],
                                font_sz: float = 13.0, highlight_col: int | None = None) -> None:
    """Genuine academic three-line table (USTC Slide 7 aesthetic: clean blue top/bottom rule, crisp alignment)."""
    for j, w in enumerate(col_widths):
        tbl.columns[j].width = Inches(w)

    def _set_cell_borders(cell, top=None, bottom=None):
        tcPr = cell._tc.get_or_add_tcPr()
        for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
            for old in tcPr.findall(qn(tag)):
                tcPr.remove(old)
        # Always hide vertical borders
        for tag in ("lnL", "lnR"):
            tcPr.append(parse_xml(f'<a:{tag} {nsdecls("a")} w="0"><a:noFill/></a:{tag}>'))
        if top:
            w_emu, col_hex = top
            tcPr.append(parse_xml(f'<a:lnT {nsdecls("a")} w="{w_emu}"><a:solidFill><a:srgbClr val="{col_hex}"/></a:solidFill></a:lnT>'))
        else:
            tcPr.append(parse_xml(f'<a:lnT {nsdecls("a")} w="0"><a:noFill/></a:lnT>'))
        if bottom:
            w_emu, col_hex = bottom
            tcPr.append(parse_xml(f'<a:lnB {nsdecls("a")} w="{w_emu}"><a:solidFill><a:srgbClr val="{col_hex}"/></a:solidFill></a:lnB>'))
        else:
            tcPr.append(parse_xml(f'<a:lnB {nsdecls("a")} w="0"><a:noFill/></a:lnB>'))

    # Header row
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE_SOFT
        _set_cell_borders(cell, top=(19050, "2B6CB0"), bottom=(12700, "2B6CB0"))
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htxt
        _set_run_font(r, size=font_sz, bold=True, color=BLUE_DEEP)

    # Body rows
    n_rows = len(rows)
    for i, rdata in enumerate(rows):
        is_last = (i == n_rows - 1)
        for j, val in enumerate(rdata):
            cell = tbl.cell(i + 1, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if i % 2 == 0 else RGBColor(0xFA, 0xFC, 0xFE)
            _set_cell_borders(
                cell,
                top=None,
                bottom=(19050, "2B6CB0") if is_last else (6350, "E2E8F0"),
            )
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j in (0, 2) else PP_ALIGN.CENTER
            p.line_spacing = 1.15
            r = p.add_run()
            r.text = val
            is_hi = (highlight_col is not None and j == highlight_col)
            _set_run_font(r, size=font_sz - 0.5, bold=(j == 0 or is_hi), color=(BLUE_MAIN if is_hi else INK_BODY))


def build_ustc_softblue_ppt() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: COVER (Exact USTC Cover Rhythm — Pure White + Soft Blue Banner, ZERO School Name)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = WHITE

    # Subtle top accent hairline
    _rect(s1, 0.0, 0.0, 13.333, 0.12, fill=BLUE_MAIN)
    # Central USTC-style soft-blue title band
    _rect(s1, 0.0, 1.55, 13.333, 2.85, fill=BLUE_MAIN)
    _textbox(
        s1, 1.1, 1.92, 11.13, 1.35,
        "面向复杂工业场景的 PC 端多目标视觉检测\n与身份核验系统研究",
        size=32.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22,
    )
    # Thin subtle divider line inside band
    _rect(s1, 4.95, 3.45, 3.43, 0.02, fill=SUB_ON_BLUE)
    _textbox(
        s1, 2.0, 3.62, 9.33, 0.50,
        "本科毕业设计开题答辩",
        size=19.0, bold=False, color=SUB_ON_BLUE, align=PP_ALIGN.CENTER,
    )

    # Presenter info centered on clean white space (NO school name!)
    _textbox(
        s1, 2.5, 5.05, 8.33, 0.45,
        "汇报人：XXX　　　指导教师：XXX",
        size=18.5, bold=True, color=BLUE_MAIN, align=PP_ALIGN.CENTER,
    )
    _textbox(
        s1, 3.5, 5.68, 6.33, 0.40,
        "2026 年 3 月",
        size=15.5, bold=False, color=INK_MUTED, align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 2: CONTENTS (Exact USTC Slide 2 — Left Soft-Blue Panel, Right Clean Numbered 01..04)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    s2.background.fill.solid()
    s2.background.fill.fore_color.rgb = WHITE

    _rect(s2, 0.0, 0.0, 3.95, 7.5, fill=BLUE_MAIN)
    _textbox(s2, 0.55, 2.95, 2.85, 0.72, "目 录", size=34.0, bold=True, color=WHITE)
    _rect(s2, 0.58, 3.78, 0.85, 0.04, fill=SUB_ON_BLUE)
    _textbox(s2, 0.55, 3.96, 2.85, 0.45, "Contents", size=17.0, bold=False, color=SUB_ON_BLUE)

    toc_items = [
        ("01", "研究背景与意义", "工厂现场遇到什么实际问题，为什么选这个题目"),
        ("02", "系统总体设计方案", "为什么拆成双分支，三条视觉链路分别怎么做"),
        ("03", "当前已完成进度", "模型训练、核显测速和双端软件目前跑到了哪一步"),
        ("04", "后续工作安排", "距离终期答辩还差哪些实拍验证和论文完善"),
    ]
    for idx, (num, title, desc) in enumerate(toc_items):
        y = 1.18 + idx * 1.42
        _textbox(s2, 4.75, y, 0.85, 0.55, num, size=24.0, bold=True, color=BLUE_MAIN)
        _textbox(s2, 5.65, y + 0.02, 6.8, 0.48, title, size=21.5, bold=True, color=INK_DARK)
        _textbox(s2, 5.65, y + 0.52, 6.8, 0.42, desc, size=15.0, bold=False, color=INK_MUTED)
        if idx < 3:
            _rect(s2, 5.65, y + 1.12, 6.7, 0.015, fill=GRAY_LINE)

    # =========================================================================
    # SLIDE 3: RESEARCH BACKGROUND (USTC Left Plain Facts + Right Clean Comparison Table)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_content_chrome(s3, "研究背景：老旧产线缺数据接口，现场电脑大多没有独显", 3)

    # Left column: 3 plain concrete field observations
    tb_l = _textbox(s3, 0.55, 1.32, 4.35, 5.40)
    _add_paras(
        tb_l.text_frame,
        [
            ("现场同时看人和看灯", "车间关键工位和园区出入口，既要核验上岗员工身份，又要盯着红绿灯和机台三色报警灯状态。"),
            ("老设备不好直接接 PLC", "存量产线控制器大多协议封闭，拆电控柜改线路有停产风险，用普通摄像头拍画面更稳妥。"),
            ("工控机普遍缺少独立显卡", "中小厂房现场电脑多为普通 Intel 核显主机，直接串行跑多个深度学习模型很容易卡顿掉帧。"),
        ],
        title_size=17.5, body_size=14.5, gap_pt=18.0,
    )

    # Right column: concise 3-line summary table of actual recognition difficulties
    tbl_shape = s3.shapes.add_table(4, 3, Inches(5.25), Inches(1.42), Inches(7.55), Inches(4.55))
    _style_three_line_ppt_table(
        tbl_shape.table,
        [1.85, 2.65, 3.05],
        ["识别对象", "现场常见干扰", "传统单一做法的问题"],
        [
            ["员工 1:N 人脸", "走动拖影、大角度侧脸、未入库陌生人", "直接当普通类别去训，员工一变动就要重训模型"],
            ["厂区交通红绿灯", "1080p 远景目标小、夜间灯芯过曝发白", "默认色相/翻转增强会破坏颜色和箭头方向"],
            ["机台三色塔灯", "红黄同时亮、LED 频闪、人员临时遮挡", "单帧分类测不出快慢闪，也无法同时报两色"],
        ],
        font_sz=13.5,
    )
    _textbox(s3, 5.25, 6.12, 7.55, 0.40, "表 1　工业现场三类视觉监测目标的主要干扰因素与现有做法不足",
             size=12.5, color=INK_MUTED)

    # =========================================================================
    # SLIDE 4: RESEARCH SIGNIFICANCE & OBJECTIVES (USTC Clean 2-Card Split)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_content_chrome(s4, "研究意义与课题目标：用普通核显电脑把三类目标做稳", 4)

    # Left Card: Research Significance (Neutral soft gray, sharp clean USTC edge)
    _rect(s4, 0.55, 1.32, 5.85, 5.35, fill=GRAY_CARD, line_color=GRAY_LINE, line_pt=0.8, rounded=False)
    _rect(s4, 0.55, 1.32, 0.08, 5.35, fill=INK_MUTED)
    _textbox(s4, 0.90, 1.56, 5.2, 0.45, "一、课题研究意义", size=19.5, bold=True, color=INK_DARK)
    tb_m = _textbox(s4, 0.90, 2.18, 5.25, 4.25)
    _add_paras(
        tb_m.text_frame,
        [
            ("降低中小产线改造成本", "不额外采购昂贵的 NVIDIA 独显，也不侵入原设备控制回路，在普通 i5 核显电脑上即可离线运行。"),
            ("量化验证几类关键防错机制", "通过控制变量实验，把增强策略、五点对齐、质量门控、光晕核验和抗频闪状态机的作用测清楚。"),
            ("完整的软硬件协同工程训练", "打通数据清洗、云端微调、OpenVINO 核显加速到桌面/网页双端界面的全过程。"),
        ],
        title_size=16.0, body_size=14.0, title_color=INK_DARK, gap_pt=14.0,
    )

    # Right Card: Concrete Engineering Goals (Soft ice-blue, sharp clean USTC edge)
    _rect(s4, 6.85, 1.32, 5.95, 5.35, fill=BLUE_SOFT, line_color=BLUE_LINE, line_pt=0.9, rounded=False)
    _rect(s4, 6.85, 1.32, 0.08, 5.35, fill=BLUE_MAIN)
    _textbox(s4, 7.20, 1.56, 5.3, 0.45, "二、本课题具体验收目标", size=19.5, bold=True, color=BLUE_DEEP)
    tb_g = _textbox(s4, 7.20, 2.18, 5.35, 4.25)
    _add_paras(
        tb_g.text_frame,
        [
            ("1. 开放集 1:N 员工核验", "支持随时增删员工照片底库，开放集等错率 EER 控制在 1% 以内，模糊与侧脸帧前置拦截。"),
            ("2. 道路/厂区交通信号灯", "独立测试集 mAP@0.5 ≥ 90%，严守工业安全底线：红灯误判绿灯控制在 0 次。"),
            ("3. 机台三色塔灯状态监测", "支持红黄绿全部 8 种多灯同亮组合，区分常亮/慢闪/快闪，物理遮挡超 1 秒转 UNKNOWN。"),
            ("4. 无独显实时性与交互", "本机核显全功能中位延迟 < 50 ms（约 20 FPS），提供桌面端与离线网页端两套界面。"),
        ],
        title_size=15.5, body_size=13.8, title_color=BLUE_MAIN, gap_pt=10.0,
    )

    # =========================================================================
    # SLIDE 5: DESIGN SCHEME (1) — EXACT USTC SLIDE 6 ("原有做法 vs 本文方案")
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_content_chrome(s5, "设计方案（一）：为什么拆成双分支，不拿一个 YOLO 合训", 5)

    # Left panel: Naive single-model joint training
    _rect(s5, 0.55, 1.32, 5.85, 5.35, fill=GRAY_CARD, line_color=GRAY_LINE, line_pt=0.8, rounded=False)
    _textbox(s5, 0.85, 1.54, 5.2, 0.45, "常见做法：单模型合并训练", size=19.5, bold=True, color=INK_MUTED)
    _rect(s5, 0.85, 2.06, 5.25, 0.02, fill=GRAY_LINE)
    tb_old = _textbox(s5, 0.85, 2.24, 5.25, 4.20)
    _add_paras(
        tb_old.text_frame,
        [
            ("网络输出头不兼容", "高精度人脸识别需要先回归 5 个关键点做仿射对齐，而信号灯只需要目标框，合在一起梯度难平衡。"),
            ("数据增强互相冲突", "人脸训练需要左右翻转和光照扰动；信号灯一旦开色相偏移和翻转，左转箭头与红绿灯颜色直接错乱。"),
            ("现场运维互相牵连", "以后车间换了新款报警灯要补样本微调时，合训权重容易导致原本训好的人脸精度下降。"),
        ],
        title_size=16.0, body_size=14.2, title_color=INK_DARK, gap_pt=15.0,
    )

    # Subtle center arrow
    arr = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(6.48), Inches(3.75), Inches(0.32), Inches(0.42))
    arr.fill.solid()
    arr.fill.fore_color.rgb = BLUE_MAIN
    arr.line.fill.background()

    # Right panel: Decoupled dual-branch scheme
    _rect(s5, 6.90, 1.32, 5.90, 5.35, fill=BLUE_SOFT, line_color=BLUE_LINE, line_pt=0.9, rounded=False)
    _textbox(s5, 7.20, 1.54, 5.3, 0.45, "本文方案：双分支解耦 + 核显加速", size=19.5, bold=True, color=BLUE_MAIN)
    _rect(s5, 7.20, 2.06, 5.30, 0.02, fill=BLUE_LINE)
    tb_new = _textbox(s5, 7.20, 2.24, 5.30, 4.20)
    _add_paras(
        tb_new.text_frame,
        [
            ("人脸支路：对齐 + 质量门控 + 隔帧跟踪", "SCRFD-10G 检 5 点 → 四维筛除模糊/侧脸 → Umeyama 对齐 → ArcFace 提特征，ByteTrack 隔帧减半算力，双阈值拒陌生人。"),
            ("交通灯支路：语义约束 + 二阶段光晕核验", "训练锁死 hsv_h=0、禁用翻转；细分类级联 MobileNetV3，夜间灯芯发白时查外环光晕色度，300 ms 防抖。"),
            ("塔灯支路：三通道多标签 + 时间戳状态机", "3 个独立 Sigmoid 输出覆盖 8 种亮灭组合；用单调时钟滑动窗吸收 <110 ms 频闪毛刺，遮挡超 1 秒报 UNKNOWN。"),
        ],
        title_size=15.8, body_size=13.8, title_color=BLUE_DEEP, gap_pt=13.0,
    )

    # =========================================================================
    # SLIDE 6: DESIGN SCHEME (2) — EXACT USTC SLIDE 5 ("一张宽图讲清数据流向")
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _add_content_chrome(s6, "设计方案（二）：整体架构与核心数据流向", 6)

    arch_img = FIG_DIR / "fig0_system_architecture.png"
    _add_picture_fit(s6, arch_img, 0.55, 1.12, 12.23, 4.95, border_color=BLUE_LINE)

    # USTC-style concise bottom reading guide strip
    _rect(s6, 0.55, 6.18, 12.23, 0.72, fill=BLUE_SOFT, line_color=BLUE_LINE, line_pt=0.7, rounded=False)
    tb_note = _textbox(s6, 0.75, 6.26, 11.85, 0.58)
    p = tb_note.text_frame.paragraphs[0]
    p.line_spacing = 1.25
    r1 = p.add_run()
    r1.text = "读图要点："
    _set_run_font(r1, size=13.2, bold=True, color=BLUE_DEEP)
    r2 = p.add_run()
    r2.text = "左端单槽缓存丢旧保新并自动拦截黑屏/冻帧；中间两路模型统一经 OpenVINO 编译到 Intel 核显并行跑，互不抢增强和权重；右端由同一个 VisionSystem 引擎同时驱动桌面软件和离线网页，减少重复代码。"
    _set_run_font(r2, size=12.8, bold=False, color=INK_BODY)

    # =========================================================================
    # SLIDE 7: CURRENT PROGRESS (1) — EXACT USTC SLIDE 7 ("主实验三线表 + 右侧核心数字")
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _add_content_chrome(s7, "当前进度（一）：核心模型已训通，核显实测达到 21.4 FPS", 7)

    # Left: clean three-line experimental summary table (100% real measured metrics)
    t7 = s7.shapes.add_table(6, 4, Inches(0.55), Inches(1.35), Inches(8.15), Inches(4.85))
    _style_three_line_ppt_table(
        t7.table,
        [1.95, 1.95, 2.75, 1.50],
        ["已完成模块", "评测数据集 / 工况", "独立测试集实测结果", "核显 P50"],
        [
            ["交通灯 YOLO11s", "S2TLD 1080p 测试集", "mAP@0.5 = 93.57%，红误绿 0 次", "34.8 ms"],
            ["交通灯 YOLO26s", "S2TLD 1080p (无 NMS)", "mAP@0.5 = 93.90%，绿灯 91.13%", "28.4 ms"],
            ["交通灯二阶段分类", "365 张独立裁剪样本", "准确率 98.90%（红/绿全对）", "< 3 ms"],
            ["工业塔灯 + 状态机", "8 组合 + 6 工况连续流", "匹配率 100%，6 工况稳态 100%", "15.1 ms"],
            ["开放集 1:N 人脸", "LFW (150 员工/300 陌生人)", "EER 由 2.33% 降至 0.39%", "28.6+13.0 ms"],
        ],
        font_sz=12.5, highlight_col=3,
    )
    _textbox(s7, 0.55, 6.32, 8.15, 0.42,
             "表 2　本机 Intel i5-1340P + UHD 核显实测结果（全部模型在云端 T4 训练后转 OpenVINO FP16）",
             size=11.8, color=INK_MUTED)

    # Right top: USTC-style clean hero metric card
    _rect(s7, 9.00, 1.35, 3.80, 1.48, fill=BLUE_SOFT, line_color=BLUE_LINE, line_pt=0.9, rounded=False)
    _rect(s7, 9.00, 1.35, 0.08, 1.48, fill=BLUE_MAIN)
    _textbox(s7, 9.25, 1.50, 3.35, 0.62, "21.4 FPS", size=29.0, bold=True, color=BLUE_MAIN)
    _textbox(s7, 9.25, 2.16, 3.35, 0.56, "6 个模型全开中位延迟 35.8 ms\n较 CPU 提速 2.7× ～ 11.1×",
             size=13.0, color=INK_BODY, line_spacing=1.25)

    # Right bottom: 3 plain human experimental takeaways
    tb_r7 = _textbox(s7, 9.00, 3.08, 3.80, 3.65)
    _add_paras(
        tb_r7.text_frame,
        [
            ("消融验证了关键假设", "1. 禁用色相/翻转增强后，绿灯 AP 涨了 2.73%，红误判绿由 1 次降为 0 次。"),
            ("长跑与边界情况正常", "2. 连续跑 450 帧内存仅漂移 +2.35 MB (+0.18%)；夜间 95% 过曝白芯靠光晕双确认保持 100%。"),
            ("代码已做自动回归", "3. 全栈写了 15 项 pytest 自动测试，目前全部通过。"),
        ],
        title_size=15.0, body_size=13.2, gap_pt=11.0, line_spacing=1.24,
    )

    # =========================================================================
    # SLIDE 8: CURRENT PROGRESS (2) — REAL SOFTWARE SCREENSHOT + NEXT STEPS
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _add_content_chrome(s8, "当前进度（二）：双端界面已可运行，后续重点补实拍与泛化", 8)

    # Left: REAL captured live PySide6 industrial HMI screenshot
    ui_img = FIG_DIR / "fig4_1_desktop_ui_real.png"
    _add_picture_fit(s8, ui_img, 0.55, 1.28, 7.15, 4.85, border_color=BLUE_LINE)
    _textbox(s8, 0.55, 6.24, 7.15, 0.52,
             "图 1　PySide6 桌面端实机运行画面（左下绿灯波形捕捉到 50 ms 频闪毛刺但状态仍稳在常亮）",
             size=12.0, color=INK_MUTED, line_spacing=1.2)

    # Right top: Done software capabilities
    _rect(s8, 8.00, 1.28, 4.80, 1.82, fill=GRAY_CARD, line_color=GRAY_LINE, line_pt=0.8, rounded=False)
    _textbox(s8, 8.22, 1.40, 4.4, 0.36, "已完成软件功能", size=16.0, bold=True, color=INK_DARK)
    tb_done = _textbox(s8, 8.22, 1.80, 4.42, 1.24)
    for idx, line in enumerate([
        "• 桌面端（0.87 s 启窗）与离线 Web 端均已跑通",
        "• 支持照片质检入库、实时波形与日志记录",
        "• 论文初稿、LaTeX 英文稿与高清图已整理归档",
    ]):
        p = tb_done.text_frame.paragraphs[0] if idx == 0 else tb_done.text_frame.add_paragraph()
        p.space_after = Pt(4)
        p.line_spacing = 1.2
        r = p.add_run(); r.text = line
        _set_run_font(r, size=12.8, bold=False, color=INK_BODY)

    # Right bottom: Honest remaining plan before final defense
    _rect(s8, 8.00, 3.26, 4.80, 3.48, fill=BLUE_SOFT, line_color=BLUE_LINE, line_pt=0.9, rounded=False)
    _rect(s8, 8.00, 3.26, 0.08, 3.48, fill=BLUE_MAIN)
    _textbox(s8, 8.24, 3.40, 4.4, 0.36, "后续推进计划（3 月 — 5 月）", size=16.0, bold=True, color=BLUE_DEEP)
    tb_next = _textbox(s8, 8.24, 3.82, 4.42, 2.82)
    _add_paras(
        tb_next.text_frame,
        [
            ("3 月下旬：补实体三色灯实拍", "购入实体三色工业报警灯，录制不同灯光、反光和手部遮挡视频做真机微调。"),
            ("4 月：补跨数据集与基线对比", "补充 LISA / BSTLD 夜间箭头集及 RT-DETR 基线，检验不同场景泛化能力。"),
            ("5 月：论文定稿与实物答辩", "完成论文查重与排版修改，用笔记本接实体摄像头与三色灯做现场演示。"),
        ],
        title_size=13.8, body_size=12.4, title_color=BLUE_MAIN, gap_pt=7.5, line_spacing=1.18,
    )

    # =========================================================================
    # SLIDE 9: CLOSING / Q&A (Exact USTC Slide 12 — Pure White + Centered Soft-Blue Banner)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    s9.background.fill.solid()
    s9.background.fill.fore_color.rgb = WHITE

    _rect(s9, 0.0, 0.0, 13.333, 0.12, fill=BLUE_MAIN)
    _rect(s9, 0.0, 2.05, 13.333, 2.35, fill=BLUE_MAIN)
    _textbox(s9, 1.5, 2.38, 10.33, 0.90, "谢谢各位老师，请批评指正", size=34.0, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    _textbox(s9, 1.5, 3.45, 10.33, 0.50, "Questions & Discussion", size=18.5, bold=False, color=SUB_ON_BLUE, align=PP_ALIGN.CENTER)
    _textbox(s9, 2.5, 5.10, 8.33, 0.45, "汇报人：XXX", size=18.0, bold=True, color=BLUE_MAIN, align=PP_ALIGN.CENTER)

    # =========================================================================
    # AUTOMATED DE-AI & NO-SCHOOL-NAME AUDIT
    # =========================================================================
    all_text = []
    for sl in prs.slides:
        for sh in sl.shapes:
            if sh.has_text_frame:
                all_text.append(sh.text_frame.text)
            if sh.has_table:
                for rw in sh.table.rows:
                    for cl in rw.cells:
                        all_text.append(cl.text_frame.text)
    joined = "\n".join(all_text)
    forbidden = [
        "黄冈师范", "物理与电信", "中国科学技术大学", "USTC",
        "赋能", "痛点", "闭环", "升维", "全栈闭环", "颠覆", "硬核", "完美",
        "显著提升", "展现出巨大潜力", "总而言之", "综上所述", "值得注意的是", "精准护航", "烤机", "兜底", "！", "!",
    ]
    hits = [w for w in forbidden if w in joined]
    assert len(hits) == 0, f"De-AI / No-School-Name audit failed: {hits}"

    out_primary = OUT_DIR / "开题答辩PPT_柔和蓝白简约版_推荐.pptx"
    prs.save(str(out_primary))
    try:
        prs.save(str(OUT_DIR / "开题答辩PPT_自然蓝白风_推荐.pptx"))
    except PermissionError:
        pass
    print(f"[OK] Built 9-slide USTC-style soft-blue PPT -> {out_primary} (De-AI & No-School-Name Audit: 0 hits)")
    return out_primary


if __name__ == "__main__":
    build_ustc_softblue_ppt()
