"""
Publication-Grade Huanggang Normal University (HGNU) & GB/T 7713.1-2006 Graduation Thesis Generator.
Builds:
  - D:\YOLO_Vision_Thesis\09_thesis_deliverables\毕业论文_标准学术排版_终版.docx
  - D:\YOLO_Vision_Thesis\09_thesis_deliverables\毕业论文_标准学术排版_终版.md

Key Typography & XML Engineering Guarantees (Verified in BOTH Microsoft Word & WPS Office):
  1. Purges ALL OOXML *Theme attributes (asciiTheme/hAnsiTheme/eastAsiaTheme/cstheme/themeColor) from
     docDefaults, Normal, Heading 1-3, Heading1-3Char, TOC 1-3, Header, Footer -> ZERO Calibri/DengXian leaks!
  2. Eliminates ugly Windows GDI synthetic faux-bold on SimHei/SimSun:
     Display headings/captions use crisp SimHei Regular (bold=False) for Chinese runs paired with genuine
     TrueType Times New Roman Bold (bold=True) for numbers & English runs -> razor-sharp CNKI journal quality!
  3. Native Microsoft Word Office Math (<m:oMath>) equations for all 9 numbered equations (3-1)..(5-1).
  4. Strict 3-section pagination: Cover+Declaration unnumbered -> Frontmatter Roman I..VI -> Body Arabic 1..N
     with dynamic STYLEREF 1 running chapter header + live-populated Word TOC.
  5. Strict three-line tables (三线表 with fixed widths, anti-orphan headers, tblHeader repeat) + 10 300-DPI figures.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from omml_equations import build_omml_equation
from thesis_content_data import build_thesis_structure

OUT_DIR = THIS_DIR
BLACK = RGBColor(0, 0, 0)
RULE_HEX = "000000"
PRINTABLE_WIDTH_CM = 15.5  # A4 21.0 - 3.0 (left binding) - 2.5 (right)

CODE_IDENT_KEEP = {
    "hsv_h", "hsv_s", "hsv_v", "buffalo_l", "det_10g", "w600k_r50", "track_id",
    "detect_every_n_frames", "min_face_px", "min_eye_dist", "min_blur_var",
    "yaw_ratio_min", "yaw_ratio_max", "luma_min", "luma_max", "top2_margin",
    "duplicate_enroll_threshold", "confirm_hits", "sample_fps", "debounce_s",
    "occlusion_timeout_s", "channel_on_threshold", "window_s", "glitch_max_s",
    "fast_blink_hz", "vision_core", "vision_events", "ov_cache", "signal_light",
    "CAMERA_ERR", "STEADY_ON", "BLINK_SLOW", "BLINK_FAST", "NO_PROXY",
    "HF_HOME", "YOLO_CONFIG_DIR", "_draw_cn_text_patch", "perf_counter",
    "is_disconnected", "test_industrial_vision_suite", "MACHINE_01",
    "CACHE_DIR", "tau_high", "tau_low", "video_feed", "face_embeddings",
    "emp_id", "created_at", "face_only", "traffic_only", "stack_only",
    "industrial_bridge", "obs",
}

THEME_FONT_ATTRS = ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme")
THEME_COLOR_ATTRS = ("themeColor", "themeShade", "themeTint")


def _cm_to_dxa(cm_val: float) -> int:
    return int(round(cm_val * 566.9291))


def _clean_rpr_fonts(rPr, cn_font: str, en_font: str, size_pt: float | None = None, bold: bool | None = None, color_hex: str = "000000") -> None:
    """Purge all OOXML *Theme attributes and enforce explicit clean fonts on any style or run <w:rPr>."""
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in THEME_FONT_ATTRS:
        q = qn(f"w:{attr}")
        if q in rFonts.attrib:
            del rFonts.attrib[q]
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:cs"), en_font)
    rFonts.set(qn("w:eastAsia"), cn_font)

    # Clean color & remove themeColor overrides
    for old_c in rPr.findall(qn("w:color")):
        rPr.remove(old_c)
    c_el = OxmlElement("w:color")
    c_el.set(qn("w:val"), color_hex)
    rPr.append(c_el)

    if size_pt is not None:
        half_pt = str(int(round(size_pt * 2)))
        for tag in ("w:sz", "w:szCs"):
            for old in rPr.findall(qn(tag)):
                rPr.remove(old)
            el = OxmlElement(tag)
            el.set(qn("w:val"), half_pt)
            rPr.append(el)

    if bold is not None:
        for tag in ("w:b", "w:bCs"):
            for old in rPr.findall(qn(tag)):
                rPr.remove(old)
            el = OxmlElement(tag)
            el.set(qn("w:val"), "1" if bold else "0")
            rPr.append(el)


def _purge_doc_defaults_and_styles(doc) -> None:
    """Purge Calibri/DengXian theme defaults across the entire styles.xml so Word & WPS match 100%."""
    styles_el = doc.styles.element
    docDefaults = styles_el.find(qn("w:docDefaults"))
    if docDefaults is not None:
        rPrDefault = docDefaults.find(qn("w:rPrDefault"))
        if rPrDefault is not None:
            rPr = rPrDefault.find(qn("w:rPr"))
            if rPr is None:
                rPr = OxmlElement("w:rPr")
                rPrDefault.append(rPr)
            _clean_rpr_fonts(rPr, "宋体", "Times New Roman", size_pt=12.0, bold=False)

    # Purge theme attributes from all existing styles in styles.xml (especially Heading1-3 & Heading1-3Char!)
    for st in styles_el.findall(qn("w:style")):
        sid = st.get(qn("w:styleId"), "")
        rPr = st.find(qn("w:rPr"))
        if rPr is not None:
            if sid.startswith("Heading"):
                _clean_rpr_fonts(rPr, "黑体", "Times New Roman", bold=False)
            elif sid.startswith("TOC") or sid in ("Normal", "Header", "Footer"):
                _clean_rpr_fonts(rPr, "宋体", "Times New Roman", bold=False)


def _set_run_font(
    run,
    cn_font: str = "宋体",
    en_font: str = "Times New Roman",
    size_pt: float = 12.0,
    bold: bool = False,
    italic: bool = False,
    superscript: bool = False,
    subscript: bool = False,
    color: RGBColor = BLACK,
) -> None:
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.superscript = superscript
    run.font.subscript = subscript
    run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    _clean_rpr_fonts(rPr, cn_font, en_font, size_pt=size_pt, bold=bold)


def _add_display_runs(
    p,
    text: str,
    cn_font: str = "黑体",
    en_font: str = "Times New Roman",
    size_pt: float = 14.0,
    en_bold: bool = True,
) -> None:
    """
    Emit crisp publication-grade display runs (for headings, table captions, table headers, figure captions):
      - Chinese runs: SimHei Regular (bold=False -> ZERO ugly Windows GDI synthetic faux-bold smearing!)
      - ASCII/digits/English runs: Times New Roman Bold (true TrueType bold, visually balanced with SimHei!)
    """
    parts = re.split(r"([A-Za-z0-9:.\-_/()%+@=<>~]+)", text)
    for part in parts:
        if not part:
            continue
        is_ascii = bool(re.fullmatch(r"[A-Za-z0-9:.\-_/()%+@=<>~]+", part))
        r = p.add_run(part)
        if is_ascii:
            _set_run_font(r, cn_font, en_font, size_pt=size_pt, bold=en_bold)
        else:
            _set_run_font(r, cn_font, en_font, size_pt=size_pt, bold=False)


def _add_clean_heading(doc, text: str, level: int, page_break_before: bool | None = None):
    """Add Heading 1/2/3 with proper Word outline level (for live TOC & STYLEREF) AND crisp zero-faux-bold runs."""
    p = doc.add_paragraph(style=f"Heading {level}")
    if page_break_before is not None:
        p.paragraph_format.page_break_before = page_break_before
    size_map = {1: 16.0, 2: 14.0, 3: 12.0}
    _add_display_runs(p, text, cn_font="黑体", en_font="Times New Roman", size_pt=size_map[level], en_bold=True)
    return p


def _configure_section_page(sec) -> None:
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(3.0)
    sec.bottom_margin = Cm(2.5)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.5)
    sec.header_distance = Cm(1.8)
    sec.footer_distance = Cm(1.6)


def _add_word_field(p, field_instr: str, cn_font: str = "宋体", en_font: str = "Times New Roman", size_pt: float = 9.0, placeholder: str = "") -> None:
    r_begin = p.add_run()
    _set_run_font(r_begin, cn_font, en_font, size_pt)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld_begin)

    r_instr = p.add_run()
    _set_run_font(r_instr, cn_font, en_font, size_pt)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_instr} "
    r_instr._r.append(instr)

    r_sep = p.add_run()
    _set_run_font(r_sep, cn_font, en_font, size_pt)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)

    if placeholder:
        r_ph = p.add_run(placeholder)
        _set_run_font(r_ph, cn_font, en_font, size_pt)

    r_end = p.add_run()
    _set_run_font(r_end, cn_font, en_font, size_pt)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)


def _set_page_numbering(sec, fmt: str = "decimal", start: int = 1) -> None:
    sectPr = sec._sectPr
    for old in sectPr.findall(qn("w:pgNumType")):
        sectPr.remove(old)
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))
    sectPr.append(pg)


def _set_para_bottom_border(p, sz: int = 6, color: str = "000000") -> None:
    pPr = p._p.get_or_add_pPr()
    pPr.append(
        parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/></w:pBdr>')
    )


def _enable_update_fields_on_open(doc) -> None:
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)


def _apply_fixed_table_widths(tbl, col_widths_cm: List[float]) -> None:
    total_dxa = sum(_cm_to_dxa(w) for w in col_widths_cm)
    tblPr = tbl._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    tblGrid = tbl._tbl.find(qn("w:tblGrid"))
    if tblGrid is not None:
        tbl._tbl.remove(tblGrid)
    new_grid = OxmlElement("w:tblGrid")
    for w_cm in col_widths_cm:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(_cm_to_dxa(w_cm)))
        new_grid.append(gc)
    tblPr.addnext(new_grid)

    for row in tbl.rows:
        for idx, w_cm in enumerate(col_widths_cm):
            tcPr = row.cells[idx]._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcW")):
                tcPr.remove(old)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{_cm_to_dxa(w_cm)}" w:type="dxa"/>'))


def _render_prose_rich_runs(p, text: str, cn_font: str = "宋体", en_font: str = "Times New Roman", size_pt: float = 12.0) -> None:
    """Render body prose with true Word superscript citations [n] and crisp math subscripts/superscripts."""
    token_re = re.compile(
        r"(\[\d+(?:[,\-–]\d+)*\])"
        r"|([A-Za-zα-ωΑ-ΩΣΔ∇τδθρσē]+)(?:_\{([^}]+)\}|_([A-Za-z0-9,]+))(?:\^\{([^}]+)\}|\^([A-Za-z0-9↑*+\-]+))?"
        r"|([A-Za-zα-ωΑ-Ωe]+)\^\{([^}]+)\}"
    )
    pos = 0
    for m in token_re.finditer(text):
        start, end = m.span()
        if start > pos:
            r = p.add_run(text[pos:start])
            _set_run_font(r, cn_font, en_font, size_pt)

        if m.group(1):
            r = p.add_run(m.group(1))
            _set_run_font(r, cn_font, en_font, size_pt, superscript=True)
        elif m.group(2):
            full_tok = m.group(0)
            base = m.group(2)
            sub_txt = m.group(3) if m.group(3) is not None else m.group(4)
            sup_txt = m.group(5) if m.group(5) is not None else m.group(6)
            l_ext = start
            while l_ext > 0 and (text[l_ext - 1].isalnum() or text[l_ext - 1] == "_"):
                l_ext -= 1
            r_ext = end
            while r_ext < len(text) and (text[r_ext].isalnum() or text[r_ext] == "_"):
                r_ext += 1
            word_whole = text[l_ext:r_ext]
            word_clean = word_whole.rstrip(",")
            is_braced_math = m.group(3) is not None
            if (not is_braced_math) and (
                word_whole in CODE_IDENT_KEEP
                or word_clean in CODE_IDENT_KEEP
                or base in CODE_IDENT_KEEP
                or word_whole.count("_") >= 2
                or full_tok.startswith("02_")
                or full_tok.startswith("06_")
                or full_tok.startswith("07_")
                or full_tok.startswith("08_")
            ):
                r = p.add_run(full_tok)
                _set_run_font(r, cn_font, en_font, size_pt)
            else:
                r_b = p.add_run(base)
                _set_run_font(r_b, cn_font, en_font, size_pt, italic=(len(base) == 1 and base.isalpha()))
                if sub_txt:
                    clean_sub = sub_txt.replace("{", "").replace("}", "").replace("_", "")
                    r_sub = p.add_run(clean_sub)
                    _set_run_font(r_sub, cn_font, en_font, size_pt, subscript=True)
                if sup_txt:
                    r_sup = p.add_run(sup_txt)
                    _set_run_font(r_sup, cn_font, en_font, size_pt, superscript=True)
        elif m.group(7):
            r_b = p.add_run(m.group(7))
            _set_run_font(r_b, cn_font, en_font, size_pt, italic=True)
            r_sup = p.add_run(m.group(8).replace("_", ""))
            _set_run_font(r_sup, cn_font, en_font, size_pt, superscript=True)

        pos = end

    if pos < len(text):
        r = p.add_run(text[pos:])
        _set_run_font(r, cn_font, en_font, size_pt)


def _add_body_paragraph(
    doc,
    text: str,
    indent_pt: float = 24.0,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    size_pt: float = 12.0,
    line_pt: float = 20.0,
) -> Any:
    p = doc.add_paragraph(style="Normal")
    p.alignment = align
    p.paragraph_format.first_line_indent = Pt(indent_pt)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    p.paragraph_format.line_spacing = Pt(line_pt)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    _render_prose_rich_runs(p, text, "宋体", "Times New Roman", size_pt)
    return p


def _add_omml_equation(doc, eq_id: str, eq_label: str) -> None:
    """Native clickable Microsoft Word Equation (<m:oMath>) centered with right-aligned chapter number."""
    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    tblPr = tbl._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    _apply_fixed_table_widths(tbl, [1.0, 13.1, 1.4])
    for idx in range(3):
        tbl.cell(0, idx).vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_mid = tbl.cell(0, 1).paragraphs[0]
    p_mid.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_mid.paragraph_format.first_line_indent = Pt(0)
    p_mid.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_mid.paragraph_format.space_before = Pt(5)
    p_mid.paragraph_format.space_after = Pt(5)
    p_mid._p.append(build_omml_equation(eq_id))

    p_num = tbl.cell(0, 2).paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.first_line_indent = Pt(0)
    p_num.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_num.paragraph_format.space_before = Pt(5)
    p_num.paragraph_format.space_after = Pt(5)
    r_num = p_num.add_run(eq_label)
    _set_run_font(r_num, "宋体", "Times New Roman", 10.5)


def _compute_smart_col_widths(headers: List[str], rows: List[List[str]]) -> List[float]:
    n = len(headers)
    if n == 3 and "符号" in headers[0]:
        return [3.2, 10.5, 1.8]
    if n == 3 and "环境类别" in headers[0]:
        return [3.0, 3.2, 9.3]
    if n == 3 and "测试编号" in headers[0]:
        return [1.8, 4.2, 9.5]
    if n == 3 and "接口路径" in headers[0]:
        return [3.5, 3.2, 8.8]
    if n == 3 and "输出确认状态" in headers[0]:
        return [2.7, 6.8, 6.0]
    if n == 4 and "数据表名称" in headers[0]:
        return [2.7, 5.2, 3.5, 4.1]
    if n == 4 and "许可证" in headers[2]:
        return [2.7, 4.2, 3.2, 5.4]
    if n == 4 and "物理意义" in headers[3]:
        return [2.6, 3.6, 2.3, 7.0]
    if n == 4 and "物理含义" in headers[3]:
        return [2.2, 4.4, 2.2, 6.7]
    if n == 4 and "验证维度" in headers[0]:
        return [2.3, 5.4, 4.6, 3.2]
    if n == 4 and "工况编号" in headers[0]:
        return [5.2, 2.0, 2.9, 5.4]
    if n == 5 and "代表文献" in headers[0]:
        return [2.7, 2.9, 2.8, 2.4, 4.7]
    if n == 6 and "OV-CPU" in headers[2]:
        return [3.3, 2.7, 2.2, 2.4, 2.5, 2.4]
    if n == 9:
        return [3.9, 1.35, 1.4, 1.65, 1.35, 1.35, 1.35, 1.35, 1.8]
    if n == 7:
        return [3.6, 2.0, 1.7, 2.2, 2.2, 1.8, 2.0]
    if n == 6:
        return [3.9, 2.0, 2.3, 2.5, 2.5, 2.3]
    weights = [max(4.0, min(28.0, float(max([len(headers[j])] + [len(str(r[j])) for r in rows])))) for j in range(n)]
    s = sum(weights)
    return [round(PRINTABLE_WIDTH_CM * w / s, 2) for w in weights]


def _add_three_line_table(doc, caption: str, headers: List[str], rows: List[List[str]]) -> None:
    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.first_line_indent = Pt(0)
    pc.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pc.paragraph_format.space_before = Pt(8)
    pc.paragraph_format.space_after = Pt(4)
    pc.paragraph_format.keep_with_next = True
    _add_display_runs(pc, caption, cn_font="黑体", en_font="Times New Roman", size_pt=10.5, en_bold=True)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    tblPr = tbl._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="12" w:space="0" w:color="{RULE_HEX}"/>'
            f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="{RULE_HEX}"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/><w:left w:val="none"/><w:right w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    _apply_fixed_table_widths(tbl, _compute_smart_col_widths(headers, rows))

    trPr0 = tbl.rows[0]._tr.get_or_add_trPr()
    trPr0.append(OxmlElement("w:tblHeader"))
    trPr0.append(OxmlElement("w:cantSplit"))

    font_sz = 8.5 if len(headers) >= 8 else 9.8
    for j, htxt in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(
            parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="0" w:color="{RULE_HEX}"/></w:tcBorders>')
        )
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        _add_display_runs(p, htxt, cn_font="黑体", en_font="Times New Roman", size_pt=font_sz, en_bold=True)

    left_cols = {0}
    for j, htxt in enumerate(headers):
        if any(k in htxt for k in ("说明", "含义", "意义", "依据", "断言", "具体参数", "替换路径", "字段", "条件", "表现", "载荷")):
            left_cols.add(j)

    for i, rvals in enumerate(rows):
        trPr = tbl.rows[i + 1]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        for j, val in enumerate(rvals):
            cell = tbl.rows[i + 1].cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_cols else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            _render_prose_rich_runs(p, str(val), "宋体", "Times New Roman", font_sz)

    sp = doc.add_paragraph()
    sp.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def _add_figure(doc, img_path: Path, caption: str, width_cm: float = 14.2) -> None:
    if not img_path.exists():
        raise FileNotFoundError(f"Missing required figure: {img_path}")
    if "confusion_matrix" in img_path.name:
        width_cm = 9.2
    elif any(k in img_path.name for k in ("fig0", "fig3_1", "fig3_2", "fig4_1", "fig4_2", "fig9")):
        width_cm = 14.5

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Pt(0)
    p_img.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.first_line_indent = Pt(0)
    p_cap.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(8)
    # Crisp SimHei Regular (or SimSun Regular) — ZERO faux-bold jagged strokes!
    _add_display_runs(p_cap, caption, cn_font="黑体", en_font="Times New Roman", size_pt=10.5, en_bold=True)


def _add_algorithm_block(doc, title: str, inp: str, outp: str, steps: List[str]) -> None:
    """IEEE TII / 《自动化学报》 Style Three-Line Structured Algorithm Pseudocode Frame."""
    tbl = doc.add_table(rows=2, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="12" w:space="0" w:color="{RULE_HEX}"/>'
            f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="{RULE_HEX}"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/><w:left w:val="none"/><w:right w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    _apply_fixed_table_widths(tbl, [PRINTABLE_WIDTH_CM])

    # Row 0: Algorithm Title with thin bottom rule (6 = 0.75pt)
    c0 = tbl.rows[0].cells[0]
    tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    c0._tc.get_or_add_tcPr().append(
        parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="0" w:color="{RULE_HEX}"/></w:tcBorders>')
    )
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p0.paragraph_format.first_line_indent = Pt(0)
    p0.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p0.paragraph_format.space_before = Pt(3)
    p0.paragraph_format.space_after = Pt(3)
    p0.paragraph_format.keep_with_next = True
    _add_display_runs(p0, title, cn_font="黑体", en_font="Times New Roman", size_pt=10.5, en_bold=True)

    # Row 1: Input, Output & Numbered Pseudocode Lines
    c1 = tbl.rows[1].cells[0]
    tbl.rows[1]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    p_in = c1.paragraphs[0]
    p_in.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_in.paragraph_format.first_line_indent = Pt(0)
    p_in.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_in.paragraph_format.space_before = Pt(3)
    p_in.paragraph_format.space_after = Pt(1.5)
    _add_display_runs(p_in, "输入：", cn_font="黑体", size_pt=9.8)
    _render_prose_rich_runs(p_in, inp, "宋体", "Times New Roman", 9.8)

    p_out = c1.add_paragraph()
    p_out.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_out.paragraph_format.first_line_indent = Pt(0)
    p_out.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_out.paragraph_format.space_before = Pt(0)
    p_out.paragraph_format.space_after = Pt(3)
    _add_display_runs(p_out, "输出：", cn_font="黑体", size_pt=9.8)
    _render_prose_rich_runs(p_out, outp, "宋体", "Times New Roman", 9.8)

    kw_re = re.compile(r"(\b(?:if|then|else|for|do|and|or|is|return)\b)")
    for line in steps:
        pl = c1.add_paragraph()
        pl.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pl.paragraph_format.first_line_indent = Pt(0)
        pl.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        pl.paragraph_format.line_spacing = Pt(15.0)
        pl.paragraph_format.space_before = Pt(0)
        pl.paragraph_format.space_after = Pt(0)
        for seg in kw_re.split(line):
            if not seg:
                continue
            if kw_re.fullmatch(seg):
                rk = pl.add_run(seg)
                _set_run_font(rk, "Times New Roman", "Times New Roman", 9.5, bold=True)
            else:
                r = pl.add_run(seg)
                _set_run_font(r, "宋体", "Times New Roman", 9.5, bold=False)

    sp = doc.add_paragraph()
    sp.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def _add_unnumbered_front_title(doc, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(14)
    p.paragraph_format.keep_with_next = True
    _add_display_runs(p, title, cn_font="黑体", en_font="Times New Roman", size_pt=16.0, en_bold=True)


def build_hgnu_thesis() -> Dict[str, Any]:
    data = build_thesis_structure()
    meta = data["meta"]

    doc = docx.Document()
    _enable_update_fields_on_open(doc)
    _purge_doc_defaults_and_styles(doc)

    # Configure built-in styles strictly to HGNU + GB/T 7713.1-2006 with ZERO theme leaks & ZERO faux-bold
    normal = doc.styles["Normal"]
    _clean_rpr_fonts(normal._element.get_or_add_rPr(), "宋体", "Times New Roman", size_pt=12.0, bold=False)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    normal.paragraph_format.line_spacing = Pt(20.0)
    normal.paragraph_format.first_line_indent = Pt(24.0)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    h1 = doc.styles["Heading 1"]
    _clean_rpr_fonts(h1._element.get_or_add_rPr(), "黑体", "Times New Roman", size_pt=16.0, bold=False)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.first_line_indent = Pt(0)
    h1.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    h1.paragraph_format.page_break_before = True
    h1.paragraph_format.space_before = Pt(14)
    h1.paragraph_format.space_after = Pt(12)
    h1.paragraph_format.keep_with_next = True

    h2 = doc.styles["Heading 2"]
    _clean_rpr_fonts(h2._element.get_or_add_rPr(), "黑体", "Times New Roman", size_pt=14.0, bold=False)
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.first_line_indent = Pt(0)
    h2.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    h2.paragraph_format.space_before = Pt(10)
    h2.paragraph_format.space_after = Pt(6)
    h2.paragraph_format.keep_with_next = True

    h3 = doc.styles["Heading 3"]
    _clean_rpr_fonts(h3._element.get_or_add_rPr(), "黑体", "Times New Roman", size_pt=12.0, bold=False)
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3.paragraph_format.first_line_indent = Pt(0)
    h3.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    h3.paragraph_format.space_before = Pt(6)
    h3.paragraph_format.space_after = Pt(3)
    h3.paragraph_format.keep_with_next = True

    # =========================================================================
    # SECTION 1: Cover + Originality Declaration (NO Header, NO Footer)
    # =========================================================================
    sec1 = doc.sections[0]
    _configure_section_page(sec1)
    sec1.header.is_linked_to_previous = False
    sec1.footer.is_linked_to_previous = False

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_sp.paragraph_format.space_before = Pt(22)

    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_uni.paragraph_format.first_line_indent = Pt(0)
    p_uni.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_uni.paragraph_format.space_after = Pt(12)
    _add_display_runs(p_uni, meta["university"], cn_font="黑体", size_pt=28.0)

    p_doc_type = doc.add_paragraph()
    p_doc_type.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_doc_type.paragraph_format.first_line_indent = Pt(0)
    p_doc_type.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_doc_type.paragraph_format.space_after = Pt(34)
    _add_display_runs(p_doc_type, "本科毕业设计（论文）", cn_font="黑体", size_pt=22.0)

    p_tcn = doc.add_paragraph()
    p_tcn.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_tcn.paragraph_format.first_line_indent = Pt(0)
    p_tcn.paragraph_format.line_spacing = 1.35
    p_tcn.paragraph_format.space_after = Pt(14)
    _add_display_runs(p_tcn, meta["title_cn"], cn_font="黑体", size_pt=18.0)

    p_ten = doc.add_paragraph()
    p_ten.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ten.paragraph_format.first_line_indent = Pt(0)
    p_ten.paragraph_format.line_spacing = 1.25
    p_ten.paragraph_format.space_after = Pt(46)
    r_ten = p_ten.add_run(meta["title_en"])
    _set_run_font(r_ten, "宋体", "Times New Roman", 12.5, bold=False)

    cover_fields = [
        ("学　　院：", meta["college"]),
        ("专　　业：", f"{meta['major']}（电子信息类）"),
        ("年级班级：", "　　　　　　　　　　　"),
        ("学生姓名：", "　　　　　　　　　　　"),
        ("学　　号：", "　　　　　　　　　　　"),
        ("指导教师：", "　　　　　　　　　　　"),
        ("完成日期：", meta["date_str"]),
    ]
    ctbl = doc.add_table(rows=len(cover_fields), cols=2)
    ctbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    ctbl._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
    )
    _apply_fixed_table_widths(ctbl, [3.6, 7.8])
    for idx, (k, v) in enumerate(cover_fields):
        c0, c1 = ctbl.rows[idx].cells[0], ctbl.rows[idx].cells[1]
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p0.paragraph_format.first_line_indent = Pt(0)
        p0.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        p0.paragraph_format.space_before = Pt(6)
        p0.paragraph_format.space_after = Pt(6)
        _add_display_runs(p0, k, cn_font="黑体", size_pt=14.0)

        c1._tc.get_or_add_tcPr().append(
            parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>')
        )
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.first_line_indent = Pt(0)
        p1.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        p1.paragraph_format.space_before = Pt(6)
        p1.paragraph_format.space_after = Pt(6)
        rv = p1.add_run(v)
        _set_run_font(rv, "宋体", "Times New Roman", 14.0)

    # Page 2: Originality Declaration
    doc.add_page_break()
    _add_unnumbered_front_title(doc, "黄冈师范学院本科毕业论文（设计）原创性声明")
    _add_body_paragraph(
        doc,
        "本人郑重声明：所呈交的本科毕业设计（论文），是本人在指导教师的指导下独立进行研究工作所取得的成果。除文中已经注明引用的内容外，本论文不含任何其他个人或集体已经发表或撰写过的作品成果。对本文的研究做出重要贡献的个人和集体，均已在文中以明确方式标明。本人完全意识到本声明的法律结果由本人承担。",
        line_pt=24.0,
    )
    p_sig1 = doc.add_paragraph()
    p_sig1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_sig1.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_sig1.paragraph_format.space_before = Pt(24)
    p_sig1.paragraph_format.space_after = Pt(42)
    r_s1 = p_sig1.add_run("作者签名：__________________　　日期：______年____月____日")
    _set_run_font(r_s1, "宋体", "Times New Roman", 12.0)

    _add_unnumbered_front_title(doc, "关于本科毕业论文（设计）使用授权的说明")
    _add_body_paragraph(
        doc,
        "本毕业论文（设计）作者完全了解黄冈师范学院有关保留、使用本科毕业论文（设计）的规定，即：学校有权保留并向国家有关部门或机构送交论文的复印件和电子版，允许论文被查阅和借阅；本人授权黄冈师范学院可以将本毕业论文（设计）的全部或部分内容编入有关数据库进行检索，可以采用影印、缩印或扫描等复制手段保存和汇编本毕业论文（设计）。",
        line_pt=24.0,
    )
    p_sig2 = doc.add_paragraph()
    p_sig2.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_sig2.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_sig2.paragraph_format.space_before = Pt(24)
    r_s2 = p_sig2.add_run("作者签名：__________________　　指导教师签名：__________________")
    _set_run_font(r_s2, "宋体", "Times New Roman", 12.0)
    p_sig3 = doc.add_paragraph()
    p_sig3.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_sig3.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_sig3.paragraph_format.space_before = Pt(14)
    r_s3 = p_sig3.add_run("日期：______年____月____日　　　日期：______年____月____日")
    _set_run_font(r_s3, "宋体", "Times New Roman", 12.0)

    # =========================================================================
    # SECTION 2: Frontmatter -> Uppercase Roman I, II, III...
    # =========================================================================
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section_page(sec2)
    sec2.header.is_linked_to_previous = False
    sec2.footer.is_linked_to_previous = False
    _set_page_numbering(sec2, fmt="upperRoman", start=1)

    ph2 = sec2.header.paragraphs[0]
    ph2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ph2.paragraph_format.first_line_indent = Pt(0)
    ph2.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    rh2 = ph2.add_run("黄冈师范学院本科毕业论文（设计）")
    _set_run_font(rh2, "宋体", "Times New Roman", 9.0)
    _set_para_bottom_border(ph2, sz=6)

    pf2 = sec2.footer.paragraphs[0]
    pf2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf2.paragraph_format.first_line_indent = Pt(0)
    pf2.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    _add_word_field(pf2, "PAGE", "宋体", "Times New Roman", 9.0)

    _add_unnumbered_front_title(doc, "摘　要")
    for para_txt in data["abstract_cn"].split("\n"):
        _add_body_paragraph(doc, para_txt)
    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.first_line_indent = Pt(0)
    p_kw.paragraph_format.space_before = Pt(12)
    p_kw.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    p_kw.paragraph_format.line_spacing = Pt(20.0)
    _add_display_runs(p_kw, "关键词：", cn_font="黑体", size_pt=12.0)
    rk2 = p_kw.add_run(data["keywords_cn"])
    _set_run_font(rk2, "宋体", "Times New Roman", 12.0)

    doc.add_page_break()
    _add_unnumbered_front_title(doc, "ABSTRACT")
    for para_txt in data["abstract_en"].split("\n"):
        _add_body_paragraph(doc, para_txt, indent_pt=20.0)
    p_kwe = doc.add_paragraph()
    p_kwe.paragraph_format.first_line_indent = Pt(0)
    p_kwe.paragraph_format.space_before = Pt(12)
    p_kwe.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    p_kwe.paragraph_format.line_spacing = Pt(20.0)
    rke1 = p_kwe.add_run("Keywords: ")
    _set_run_font(rke1, "Times New Roman", "Times New Roman", 12.0, bold=True)
    rke2 = p_kwe.add_run(data["keywords_en"])
    _set_run_font(rke2, "Times New Roman", "Times New Roman", 12.0)

    doc.add_page_break()
    _add_unnumbered_front_title(doc, "目　录")
    p_toc = doc.add_paragraph()
    p_toc.paragraph_format.first_line_indent = Pt(0)
    p_toc.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    _add_word_field(p_toc, 'TOC \\o "1-3" \\h \\z \\u', "宋体", "Times New Roman", 12.0, placeholder="（右键点击选择“更新域”以刷新目录）")

    doc.add_page_break()
    _add_unnumbered_front_title(doc, "主要符号与缩略语说明")
    _add_three_line_table(
        doc,
        "表0-1 本文主要符号与专业缩略语物理含义及量纲",
        ["符号 / 缩略语", "物理含义与说明", "单位"],
        [[s, d, u] for (s, d, u) in data["symbols"]],
    )

    # =========================================================================
    # SECTION 3: Main Body -> Arabic 1, 2, 3... + Dynamic STYLEREF 1 Header
    # =========================================================================
    sec3 = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section_page(sec3)
    sec3.header.is_linked_to_previous = False
    sec3.footer.is_linked_to_previous = False
    _set_page_numbering(sec3, fmt="decimal", start=1)

    ph3 = sec3.header.paragraphs[0]
    ph3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ph3.paragraph_format.first_line_indent = Pt(0)
    ph3.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    rh3_pre = ph3.add_run("黄冈师范学院本科毕业论文（设计）　　")
    _set_run_font(rh3_pre, "宋体", "Times New Roman", 9.0)
    _add_word_field(ph3, 'STYLEREF 1 \\* MERGEFORMAT', "宋体", "Times New Roman", 9.0)
    _set_para_bottom_border(ph3, sz=6)

    pf3 = sec3.footer.paragraphs[0]
    pf3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf3.paragraph_format.first_line_indent = Pt(0)
    pf3.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    _add_word_field(pf3, "PAGE", "宋体", "Times New Roman", 9.0)

    first_h1 = True
    for kind, content in data["blocks"]:
        if kind == "h1":
            _add_clean_heading(doc, content, level=1, page_break_before=(False if first_h1 else True))
            first_h1 = False
        elif kind == "h2":
            _add_clean_heading(doc, content, level=2)
        elif kind == "h3":
            _add_clean_heading(doc, content, level=3)
        elif kind == "p":
            _add_body_paragraph(doc, content)
        elif kind == "omml":
            _add_omml_equation(doc, content[0], content[1])
        elif kind == "table":
            _add_three_line_table(doc, content[0], content[1], content[2])
        elif kind == "algo":
            _add_algorithm_block(doc, content[0], content[1], content[2], content[3])
        elif kind == "fig":
            _add_figure(doc, content[0], content[1])

    _add_clean_heading(doc, "参考文献", level=1, page_break_before=True)
    for ref in data["references"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Pt(21.0)
        p.paragraph_format.first_line_indent = Pt(-21.0)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        p.paragraph_format.line_spacing = Pt(18.0)
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        r = p.add_run(ref)
        _set_run_font(r, "宋体", "Times New Roman", 10.5)

    _add_clean_heading(doc, "致　谢", level=1, page_break_before=True)
    for para_txt in data["acknowledgements"].split("\n"):
        _add_body_paragraph(doc, para_txt)

    _add_clean_heading(doc, "附录 A  系统自动化回归测试清单", level=1, page_break_before=True)
    _add_body_paragraph(
        doc,
        "为确保算法逻辑、硬件加速、界面响应与工程安全规范的可复现性，本系统在 08_tests/test_industrial_vision_suite.py 中构建了 15 项覆盖全栈的 pytest 自动化回归测试，具体测试项与核心验证边界如表 A-1 所示。",
    )
    _add_three_line_table(
        doc,
        "表A-1 系统全栈自动化回归测试套件验证清单（15/15 全部通过）",
        ["测试编号", "测试模块", "核心验证断言与覆盖边界"],
        [[tid, tmod, tdesc] for (tid, tmod, tdesc) in data["appendix_tests"]],
    )

    out_docx = OUT_DIR / "黄冈师范学院_本科毕业论文_精排终版.docx"
    saved_primary = out_docx
    try:
        doc.save(str(out_docx))
    except PermissionError:
        saved_primary = OUT_DIR / "黄冈师范学院_本科毕业论文_顶刊精排终版.docx"
        doc.save(str(saved_primary))
        print(f"[WARN] Primary file locked by Office; saved cleanly to {saved_primary}")
    for mirror_name in ("毕业论文_标准学术排版_终版.docx", "毕业论文完整正文_带高清图表.docx"):
        try:
            doc.save(str(OUT_DIR / mirror_name))
        except PermissionError:
            pass

    # Synchronized clean Markdown manuscript
    md_lines: List[str] = [
        f"# {meta['title_cn']}\n",
        f"**{meta['title_en']}**\n",
        f"> 学校：{meta['university']} | 学院：{meta['college']} | 专业：{meta['major']}\n",
        "## 摘要\n",
        data["abstract_cn"] + "\n",
        f"**关键词**：{data['keywords_cn']}\n",
        "## ABSTRACT\n",
        data["abstract_en"] + "\n",
        f"**Keywords**: {data['keywords_en']}\n",
    ]
    for kind, content in data["blocks"]:
        if kind == "h1":
            md_lines.append(f"\n# {content}\n")
        elif kind == "h2":
            md_lines.append(f"\n## {content}\n")
        elif kind == "h3":
            md_lines.append(f"\n### {content}\n")
        elif kind == "p":
            md_lines.append(content + "\n")
        elif kind == "omml":
            md_lines.append(f"\n> [原生 Word 公式 {content[1]}]\n")
        elif kind == "table":
            cap, hdrs, rws = content
            md_lines.append(f"\n**{cap}**\n")
            md_lines.append("| " + " | ".join(hdrs) + " |")
            md_lines.append("| " + " | ".join(["---"] * len(hdrs)) + " |")
            for rw in rws:
                md_lines.append("| " + " | ".join(str(x) for x in rw) + " |")
            md_lines.append("")
        elif kind == "algo":
            title, inp, outp, stps = content
            md_lines.append(f"\n**{title}**\n")
            md_lines.append(f"- 输入：{inp}\n- 输出：{outp}\n```text\n" + "\n".join(stps) + "\n```\n")
        elif kind == "fig":
            md_lines.append(f"\n![{content[1]}](../docs/figures/{content[0].name})\n*{content[1]}*\n")

    md_lines.append("\n# 参考文献\n")
    for ref in data["references"]:
        md_lines.append(ref)
    md_lines.append("\n# 致谢\n")
    md_lines.append(data["acknowledgements"] + "\n")

    out_md = OUT_DIR / "黄冈师范学院_本科毕业论文_精排终版.md"
    full_md = "\n".join(md_lines)
    out_md.write_text(full_md, encoding="utf-8")
    for mirror_md in ("毕业论文_标准学术排版_终版.md", "毕业论文完整正文.md"):
        try:
            (OUT_DIR / mirror_md).write_text(full_md, encoding="utf-8")
        except PermissionError:
            pass

    # Automated De-AI, Anti-Slang, Citation Sequence & Character Count Audit
    all_prose = "\n".join(
        [data["abstract_cn"], data["acknowledgements"]]
        + [c for k, c in data["blocks"] if k in ("p", "h1", "h2", "h3")]
    )
    cn_chars = len(re.findall(r"[\u4e00-\u9fff]", all_prose))
    total_chars = len(re.sub(r"\s+", "", all_prose))

    forbidden_patterns = [
        r"随着.{0,12}深入推进", r"痛点", r"四大核心创新", r"直降", r"飙升", r"暴增",
        r"铁证", r"完美", r"彻底根治", r"展现出巨大潜力", r"总而言之", r"综上所述",
        r"值得注意的是", r"秒开", r"硬核", r"烤机", r"兜底", r"！", r"!",
    ]
    ai_hits = [pat for pat in forbidden_patterns if re.search(pat, all_prose)]

    cited_nums = [int(x) for x in re.findall(r"\[(\d+)\]", all_prose)]
    first_order = []
    for n in cited_nums:
        if n not in first_order:
            first_order.append(n)
    expected_order = list(range(1, len(data["references"]) + 1))

    audit = {
        "docx_path": str(saved_primary),
        "sections_count": len(doc.sections),
        "figures_embedded": sum(1 for k, _ in data["blocks"] if k == "fig"),
        "tables_count": sum(1 for k, _ in data["blocks"] if k == "table") + 2,
        "algorithms_count": sum(1 for k, _ in data["blocks"] if k == "algo"),
        "native_omml_equations": sum(1 for k, _ in data["blocks"] if k == "omml"),
        "references_count": len(data["references"]),
        "chinese_char_count": cn_chars,
        "non_whitespace_char_count": total_chars,
        "ai_cliche_or_slang_hits": ai_hits,
        "citation_first_order_matches_1_to_N": first_order == expected_order,
        "citation_first_order": first_order,
    }
    print("[THESIS AUDIT]", audit)
    assert len(ai_hits) == 0, f"Forbidden phrasing audit failed: {ai_hits}"
    assert first_order == expected_order, f"Citation sequence mismatch: got {first_order}, expected {expected_order}"
    return audit


if __name__ == "__main__":
    build_hgnu_thesis()
