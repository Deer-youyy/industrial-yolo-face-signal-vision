"""
IEEE TII / CVPR / 《自动化学报》 Publication-Grade Vector Engineering Diagrams (SVG -> 600-DPI PNG via PySide6.QtSvg).
Genuine Visio/TikZ visual grammar:
  - Explicit crisp geometric arrowheads (100% compatible with QtSvg, Inkscape, Illustrator, Visio & Chrome/Edge)
  - Orthogonal 90-degree Manhattan wire routing, junction dots, hairline engineering borders
  - Authentic engineering primitives: Camera schematic, 3D CNN tensor stacks, ISO decision diamonds,
    3D SQLite database cylinders, traffic-light & 3-tier tower-light schematics, double-ring FSM states
  - True LaTeX/TikZ-style <tspan> mathematical subscripts/superscripts + SimSun / SimHei / Times New Roman typography

Outputs (saved to docs/figures/, 03_data/eval_reports/, and editable .svg sources in docs/figures/svg/):
  1. fig0_system_architecture.png        (图2-1 系统三层解耦体系架构与核心推理节点张量维度示意)
  2. fig3_1_face_pipeline_flowchart.png  (图3-1 开放集 1:N 人脸核验与 ByteTrack 多帧融合算法流程图)
  3. fig3_2_stack_fsm_state_diagram.png  (图3-2 单通道工业三色塔灯抗 PWM 频闪有限状态机状态转移图)
"""

from __future__ import annotations

import math
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_QPA_FONTDIR"] = r"C:\Windows\Fonts"

from PySide6.QtCore import QByteArray, QRectF
from PySide6.QtGui import QFontDatabase, QImage, QPainter, Qt
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = PROJECT_ROOT / "docs" / "figures"
SVG_DIR = FIG_DIR / "svg"
EVAL_DIR = PROJECT_ROOT / "03_data" / "eval_reports"
SVG_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# Typography constants (exact Windows font family names)
F_HEI = "SimHei, Microsoft YaHei, sans-serif"
F_SONG = "SimSun, Microsoft YaHei, serif"
F_TNR = "Times New Roman, SimSun, serif"

# Unified Nature Publishing Group (NPG) academic color palette
C_INK = "#1E293B"
C_NAVY = "#3C5488"
C_RED = "#E64B35"
C_GREEN = "#00A087"
C_AMBER = "#D97706"
C_MUTED = "#64748B"


def _init_qt_fonts() -> QApplication:
    qapp = QApplication.instance() or QApplication([])
    for fpath in (
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\timesbd.ttf",
        r"C:\Windows\Fonts\timesi.ttf",
        r"C:\Windows\Fonts\msyh.ttc",
    ):
        if Path(fpath).exists():
            QFontDatabase.addApplicationFont(fpath)
    return qapp


def _svg_to_png(svg_code: str, out_name: str, out_w: int, out_h: int) -> Path:
    # Strict XML validation before rendering
    ET.fromstring(svg_code)
    svg_path = SVG_DIR / out_name.replace(".png", ".svg")
    svg_path.write_text(svg_code, encoding="utf-8")

    renderer = QSvgRenderer(QByteArray(svg_code.encode("utf-8")))
    assert renderer.isValid(), f"Invalid SVG for {out_name}"

    img = QImage(out_w, out_h, QImage.Format_ARGB32)
    img.fill(Qt.white)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.TextAntialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
    renderer.render(painter, QRectF(0, 0, out_w, out_h))
    painter.end()

    out_png = FIG_DIR / out_name
    img.save(str(out_png), "PNG")
    shutil.copy2(out_png, EVAL_DIR / out_name)
    print(f"[OK] Rendered IEEE vector diagram -> {out_png} ({out_w}x{out_h})")
    return out_png


def _arrowhead(tip_x: float, tip_y: float, angle_deg: float, color: str = C_INK, length: float = 9.0, half_w: float = 3.8) -> str:
    """Explicit crisp triangular IEEE arrowhead pointing along angle_deg (0=+x, 90=+y, 180=-x, -90=-y)."""
    rad = math.radians(angle_deg)
    bx = tip_x - length * math.cos(rad)
    by = tip_y - length * math.sin(rad)
    px = -math.sin(rad) * half_w
    py = math.cos(rad) * half_w
    p1 = f"{tip_x:.1f},{tip_y:.1f}"
    p2 = f"{bx + px:.1f},{by + py:.1f}"
    p3 = f"{bx - px:.1f},{by - py:.1f}"
    return f'<polygon points="{p1} {p2} {p3}" fill="{color}"/>'


def _wire(
    pts: List[Tuple[float, float]],
    color: str = C_INK,
    width: float = 1.5,
    dashed: str = "",
    arrow_end: bool = True,
    arrow_start: bool = False,
) -> str:
    """Crisp orthogonal polyline with explicit triangular arrowheads (shortens line behind tip for razor sharpness)."""
    if len(pts) < 2:
        return ""
    draw_pts = list(pts)
    parts: List[str] = []

    if arrow_end:
        x1, y1 = draw_pts[-2]
        x2, y2 = draw_pts[-1]
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        rad = math.radians(ang)
        draw_pts[-1] = (x2 - 6.5 * math.cos(rad), y2 - 6.5 * math.sin(rad))
        parts.append(_arrowhead(x2, y2, ang, color=color))

    if arrow_start:
        x1, y1 = draw_pts[1]
        x2, y2 = draw_pts[0]
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        rad = math.radians(ang)
        draw_pts[0] = (x2 - 6.5 * math.cos(rad), y2 - 6.5 * math.sin(rad))
        parts.append(_arrowhead(x2, y2, ang, color=color))

    pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in draw_pts)
    dash_attr = f' stroke-dasharray="{dashed}"' if dashed else ""
    line_svg = f'<polyline points="{pts_str}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="miter"{dash_attr}/>'
    return "\n  ".join([line_svg] + parts)


def _quad_arrow(
    p0: Tuple[float, float],
    pc: Tuple[float, float],
    p1: Tuple[float, float],
    color: str = C_INK,
    width: float = 1.45,
    dashed: str = "",
) -> str:
    """Smooth quadratic Bezier curve with exact tangent arrowhead at endpoint p1."""
    # Derivative of Q(t) at t=1 is 2*(p1 - pc)
    ang = math.degrees(math.atan2(p1[1] - pc[1], p1[0] - pc[0]))
    rad = math.radians(ang)
    ex = p1[0] - 6.0 * math.cos(rad)
    ey = p1[1] - 6.0 * math.sin(rad)
    dash_attr = f' stroke-dasharray="{dashed}"' if dashed else ""
    path = f'<path d="M {p0[0]:.1f},{p0[1]:.1f} Q {pc[0]:.1f},{pc[1]:.1f} {ex:.1f},{ey:.1f}" fill="none" stroke="{color}" stroke-width="{width}"{dash_attr}/>'
    return path + "\n  " + _arrowhead(p1[0], p1[1], ang, color=color)


def _cubic_arrow(
    p0: Tuple[float, float],
    c1: Tuple[float, float],
    c2: Tuple[float, float],
    p1: Tuple[float, float],
    color: str = C_INK,
    width: float = 1.45,
    dashed: str = "",
) -> str:
    """Smooth cubic Bezier curve with exact tangent arrowhead at endpoint p1."""
    ang = math.degrees(math.atan2(p1[1] - c2[1], p1[0] - c2[0]))
    rad = math.radians(ang)
    ex = p1[0] - 6.0 * math.cos(rad)
    ey = p1[1] - 6.0 * math.sin(rad)
    dash_attr = f' stroke-dasharray="{dashed}"' if dashed else ""
    path = f'<path d="M {p0[0]:.1f},{p0[1]:.1f} C {c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {ex:.1f},{ey:.1f}" fill="none" stroke="{color}" stroke-width="{width}"{dash_attr}/>'
    return path + "\n  " + _arrowhead(p1[0], p1[1], ang, color=color)


def _common_defs() -> str:
    return """
  <defs>
    <linearGradient id="dbGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#E2E8F0"/>
      <stop offset="48%" stop-color="#FFFFFF"/>
      <stop offset="100%" stop-color="#CBD5E1"/>
    </linearGradient>
    <linearGradient id="nnFace" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#F0F6FF"/>
      <stop offset="100%" stop-color="#DCE9FA"/>
    </linearGradient>
    <linearGradient id="nnSig" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#F2F9FD"/>
      <stop offset="100%" stop-color="#E0F1FA"/>
    </linearGradient>
    <linearGradient id="busGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#1E3A5F"/>
      <stop offset="100%" stop-color="#102542"/>
    </linearGradient>
  </defs>
"""


def _db_cylinder(cx: float, top_y: float, rx: float, ry: float, h: float, title: str, sub: str) -> str:
    x0 = cx - rx
    x1 = cx + rx
    bot_y = top_y + h
    return f"""
  <g>
    <path d="M {x0},{top_y} L {x0},{bot_y} A {rx},{ry} 0 0,0 {x1},{bot_y} L {x1},{top_y} Z"
          fill="url(#dbGrad)" stroke="#334155" stroke-width="1.4"/>
    <ellipse cx="{cx}" cy="{top_y}" rx="{rx}" ry="{ry}" fill="#F8FAFC" stroke="#334155" stroke-width="1.4"/>
    <text x="{cx}" y="{top_y + ry + h*0.42}" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">{title}</text>
    <text x="{cx}" y="{top_y + ry + h*0.42 + 17}" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">{sub}</text>
  </g>
"""


def _cnn_stack_icon(x: float, y: float, color: str = C_NAVY, fill: str = "#DBEAFE") -> str:
    return f"""
  <g transform="translate({x},{y})">
    <polygon points="0,4 8,0 8,16 0,20" fill="{fill}" stroke="{color}" stroke-width="1.05"/>
    <polygon points="5,5 12,1.5 12,15.5 5,19" fill="{fill}" stroke="{color}" stroke-width="1.05"/>
    <polygon points="10,6.5 16,3.5 16,14.5 10,17.5" fill="#FFFFFF" stroke="{color}" stroke-width="1.05"/>
  </g>
"""


def _camera_icon(x: float, y: float) -> str:
    return f"""
  <g transform="translate({x},{y})">
    <rect x="0" y="3" width="22" height="15" rx="2" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.35"/>
    <polygon points="22,7 29,3.5 29,17.5 22,14" fill="#E2E8F0" stroke="{C_NAVY}" stroke-width="1.35"/>
    <circle cx="10.5" cy="10.5" r="4" fill="#DBEAFE" stroke="{C_NAVY}" stroke-width="1.15"/>
  </g>
"""


def _traffic_light_icon(x: float, y: float) -> str:
    return f"""
  <g transform="translate({x},{y})">
    <rect x="0" y="0" width="16" height="38" rx="3" fill="#1E293B" stroke="#0F172A" stroke-width="1.0"/>
    <circle cx="8" cy="7.5" r="4.0" fill="#DC2626"/>
    <circle cx="8" cy="19.0" r="4.0" fill="#D97706"/>
    <circle cx="8" cy="30.5" r="4.0" fill="#16A34A"/>
  </g>
"""


def _stack_light_icon(x: float, y: float) -> str:
    return f"""
  <g transform="translate({x},{y})">
    <rect x="2" y="0" width="12" height="10" fill="#DC2626" stroke="#1E293B" stroke-width="0.9"/>
    <rect x="2" y="10" width="12" height="10" fill="#EAB308" stroke="#1E293B" stroke-width="0.9"/>
    <rect x="2" y="20" width="12" height="10" fill="#16A34A" stroke="#1E293B" stroke-width="0.9"/>
    <rect x="6" y="30" width="4" height="7" fill="#64748B"/>
    <rect x="0" y="37" width="16" height="3" rx="1" fill="#334155"/>
  </g>
"""


def _face_5pt_icon(x: float, y: float) -> str:
    return f"""
  <g transform="translate({x},{y})">
    <rect x="0" y="0" width="22" height="24" rx="2" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.1"/>
    <ellipse cx="11" cy="12" rx="7" ry="8.5" fill="none" stroke="#64748B" stroke-width="0.9"/>
    <circle cx="8.2" cy="9.5" r="1.25" fill="{C_NAVY}"/>
    <circle cx="13.8" cy="9.5" r="1.25" fill="{C_NAVY}"/>
    <circle cx="11.0" cy="12.5" r="1.25" fill="#DC2626"/>
    <circle cx="8.8" cy="16.2" r="1.15" fill="{C_NAVY}"/>
    <circle cx="13.2" cy="16.2" r="1.15" fill="{C_NAVY}"/>
  </g>
"""


def build_fig0_system_architecture() -> str:
    """Fig 2-1: IEEE TII / Visio-Grade Three-Layer Decoupled System Architecture (Left-to-Right Signal Flow)."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1480 700" width="1480" height="700">
  {_common_defs()}
  <rect x="0" y="0" width="1480" height="700" fill="#FFFFFF"/>

  <!-- ZONE I: INGEST AND HEALTH (LEFT) -->
  <rect x="18" y="20" width="250" height="660" rx="3" fill="#F8FAFC" stroke="#64748B" stroke-width="1.35" stroke-dasharray="6,4"/>
  <rect x="18" y="20" width="250" height="32" rx="3" fill="#E2E8F0" stroke="#64748B" stroke-width="1.1"/>
  <text x="143" y="41" text-anchor="middle" font-family="{F_HEI}" font-size="14" fill="#0F172A">(I) 多源采集与流健康监测层</text>

  <!-- Node 1: Multi-source Camera -->
  <rect x="42" y="76" width="202" height="68" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  {_camera_icon(54, 99)}
  <text x="156" y="103" text-anchor="middle" font-family="{F_HEI}" font-size="13.5" fill="#0F172A">多源视频输入</text>
  <text x="156" y="124" text-anchor="middle" font-family="{F_TNR}" font-size="12" fill="#334155">USB / MP4 / RTSP / Sim</text>

  {_wire([(143, 144), (143, 190)])}
  <text x="152" y="171" font-family="{F_TNR}" font-size="11.5" fill="#334155">1280×720×3</text>

  <!-- Node 2: Single-slot Buffer -->
  <rect x="42" y="190" width="202" height="64" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="143" y="216" text-anchor="middle" font-family="{F_HEI}" font-size="13.5" fill="#0F172A">单槽覆盖缓冲</text>
  <text x="143" y="237" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">容量 N=1 · 指数退避重连</text>

  {_wire([(143, 254), (143, 296)])}

  <!-- Node 3: Frame Health Monitor -->
  <rect x="42" y="296" width="202" height="64" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="143" y="322" text-anchor="middle" font-family="{F_HEI}" font-size="13.5" fill="#0F172A">帧健康在线监测</text>
  <text x="143" y="343" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">黑屏 / 过曝 / 失焦 / 冻帧</text>

  {_wire([(143, 360), (143, 400)])}

  <!-- ISO Decision Diamond: Frame Health Abnormal? -->
  <polygon points="143,400 223,444 143,488 63,444" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="143" y="440" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">流健康</text>
  <text x="143" y="458" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">异常?</text>

  <!-- Abnormal YES to CAMERA_ERR -->
  {_wire([(143, 488), (143, 550)], color=C_RED, dashed="5,3")}
  <text x="152" y="523" font-family="{F_SONG}" font-size="11.5" fill="{C_RED}">是（异常）</text>
  <rect x="46" y="550" width="194" height="66" rx="3" fill="#FEF2F2" stroke="{C_RED}" stroke-width="1.55"/>
  <text x="143" y="577" text-anchor="middle" font-family="{F_TNR}" font-size="13.5" font-weight="bold" fill="{C_RED}">CAMERA_ERR</text>
  <text x="143" y="598" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="{C_RED}">故障导向安全（Fail-Safe）</text>

  <!-- ZONE II: OPENVINO DUAL-BRANCH ENGINE (CENTER) -->
  <rect x="318" y="20" width="808" height="660" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.55"/>
  <rect x="318" y="20" width="808" height="32" rx="3" fill="{C_NAVY}"/>
  <text x="722" y="41" text-anchor="middle" font-family="{F_HEI}" font-size="14" fill="#FFFFFF">(II) OpenVINO 异构解耦双分支推理层（Intel UHD 核显 + 本地内核缓存）</text>

  <!-- Main Frame Bus from Zone I Diamond (NO = Normal Frame) -->
  {_wire([(223, 444), (294, 444)], color=C_NAVY, width=1.6, arrow_end=False)}
  <text x="246" y="435" font-family="{F_SONG}" font-size="11.5" fill="{C_NAVY}">否</text>
  <circle cx="294" cy="444" r="3.8" fill="{C_NAVY}"/>
  {_wire([(294, 444), (294, 166), (350, 166)], color=C_NAVY, width=1.6)}
  {_wire([(294, 444), (294, 498), (350, 498)], color=C_NAVY, width=1.6)}
  <text x="285" y="276" font-family="{F_TNR}" font-size="11.5" fill="{C_NAVY}" transform="rotate(-90 285,276)">BGR 720×1280×3</text>

  <!-- BRANCH A: 1:N EMPLOYEE FACE VERIFICATION -->
  <rect x="336" y="64" width="772" height="272" rx="3" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.15" stroke-dasharray="4,3"/>
  <text x="350" y="85" font-family="{F_HEI}" font-size="12.5" fill="{C_NAVY}">分支 A：开放集 1:N 员工人脸核验流水线（隔帧步长 N=2）</text>

  <!-- A1: SCRFD-10G -->
  <rect x="350" y="130" width="130" height="72" rx="3" fill="url(#nnFace)" stroke="{C_NAVY}" stroke-width="1.4"/>
  {_cnn_stack_icon(358, 138)}
  <text x="427" y="155" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="#0F172A">SCRFD-10G</text>
  <text x="415" y="176" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">人脸框 + 5 关键点</text>
  <text x="415" y="193" text-anchor="middle" font-family="{F_TNR}" font-size="11" fill="#334155">640×640×3</text>

  {_wire([(480, 166), (512, 166)])}

  <!-- A2: ByteTrack -->
  <rect x="512" y="134" width="110" height="64" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.35"/>
  <text x="567" y="160" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="#0F172A">ByteTrack</text>
  <text x="567" y="181" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">卡尔曼轨迹关联</text>

  {_wire([(622, 166), (650, 166)])}

  <!-- A3: 4D Quality Gate Diamond -->
  <polygon points="710,122 770,166 710,210 650,166" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="710" y="162" text-anchor="middle" font-family="{F_HEI}" font-size="12.5" fill="#0F172A">4D 质量</text>
  <text x="710" y="179" text-anchor="middle" font-family="{F_HEI}" font-size="12.5" fill="#0F172A">门控</text>
  <!-- Reject path down -->
  {_wire([(710, 210), (710, 258)], color=C_MUTED, width=1.3, dashed="4,3")}
  <text x="717" y="238" font-family="{F_SONG}" font-size="11" fill="{C_MUTED}">不合格</text>
  <rect x="652" y="258" width="116" height="36" rx="2" fill="#F1F5F9" stroke="#64748B" stroke-width="1.15"/>
  <text x="710" y="280" text-anchor="middle" font-family="{F_SONG}" font-size="11" fill="#334155">拦截等待清晰帧</text>

  {_wire([(770, 166), (804, 166)])}
  <text x="786" y="157" text-anchor="middle" font-family="{F_SONG}" font-size="11" fill="#1E293B">合格</text>

  <!-- A4: Umeyama Align -->
  <rect x="804" y="130" width="132" height="72" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.35"/>
  {_face_5pt_icon(812, 148)}
  <text x="884" y="156" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="#0F172A">Umeyama</text>
  <text x="884" y="175" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">5 点仿射对齐</text>
  <text x="884" y="192" text-anchor="middle" font-family="{F_TNR}" font-size="11" fill="#334155">112×112×3</text>

  {_wire([(936, 166), (966, 166)])}

  <!-- A5: ArcFace-R50 -->
  <rect x="966" y="130" width="128" height="72" rx="3" fill="url(#nnFace)" stroke="{C_NAVY}" stroke-width="1.4"/>
  {_cnn_stack_icon(972, 138)}
  <text x="1040" y="155" text-anchor="middle" font-family="{F_TNR}" font-size="12.5" font-weight="bold" fill="#0F172A">ArcFace-R50</text>
  <text x="1030" y="175" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">5 帧质量加权</text>
  <text x="1030" y="193" text-anchor="middle" font-family="{F_SONG}" font-size="11" fill="#334155">512 维 L2 特征</text>

  <!-- A5 down to A6: 1:N Matcher -->
  {_wire([(1030, 202), (1030, 246)])}
  <rect x="946" y="246" width="148" height="74" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="1020" y="272" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">1:N 开放集判决</text>
  <text x="1020" y="292" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">双阈值 + Top-2 间隔</text>
  <text x="1020" y="310" text-anchor="middle" font-family="{F_TNR}" font-size="11" fill="#334155">KNOWN / UNKNOWN</text>

  <!-- 3D Database Cylinder: SQLite Employee Gallery -->
  {_db_cylinder(852, 250, 54, 10, 58, "员工特征库", "SQLite BLOB")}
  {_wire([(906, 283), (946, 283)], arrow_end=True, arrow_start=True)}

  <!-- BRANCH B: DUAL-DOMAIN SIGNAL LIGHT PERCEPTION -->
  <rect x="336" y="352" width="772" height="312" rx="3" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.15" stroke-dasharray="4,3"/>
  <text x="350" y="373" font-family="{F_HEI}" font-size="12.5" fill="{C_NAVY}">分支 B：双域信号灯感知与时序状态机流水线（15 Hz 独立节拍）</text>

  <!-- Splitter node inside Branch B -->
  {_wire([(350, 498), (366, 498)], color=C_NAVY, width=1.6, arrow_end=False)}
  <circle cx="366" cy="498" r="3.5" fill="{C_NAVY}"/>
  {_wire([(366, 498), (366, 434), (434, 434)], color=C_NAVY, width=1.5)}
  {_wire([(366, 498), (366, 586), (434, 586)], color=C_NAVY, width=1.5)}

  <!-- Sub-track B1: Traffic Light -->
  {_traffic_light_icon(388, 412)}
  <text x="396" y="468" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">交通灯</text>

  <rect x="434" y="395" width="164" height="78" rx="3" fill="url(#nnSig)" stroke="{C_NAVY}" stroke-width="1.4"/>
  {_cnn_stack_icon(442, 405)}
  <text x="526" y="422" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="#0F172A">YOLO11s / 26s</text>
  <text x="516" y="443" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">语义约束微调定位</text>
  <text x="516" y="461" text-anchor="middle" font-family="{F_TNR}" font-size="11" fill="#334155">640×640×3 (hsv_h=0)</text>

  {_wire([(598, 434), (670, 434)])}
  <text x="634" y="425" text-anchor="middle" font-family="{F_TNR}" font-size="11" fill="#334155">128×64×3</text>

  <rect x="670" y="395" width="190" height="78" rx="3" fill="url(#nnSig)" stroke="{C_NAVY}" stroke-width="1.4"/>
  {_cnn_stack_icon(678, 405)}
  <text x="774" y="422" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="#0F172A">MobileNetV3</text>
  <text x="765" y="443" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">二阶段细分类 + 外环光晕</text>
  <text x="765" y="461" text-anchor="middle" font-family="{F_SONG}" font-size="11" fill="#334155">夜间白芯过曝双确认</text>

  {_wire([(860, 434), (908, 434)])}

  <rect x="908" y="395" width="186" height="78" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="1001" y="422" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">迟滞防抖状态机</text>
  <text x="1001" y="443" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">300 ms 稳定切换确认</text>
  <text x="1001" y="461" text-anchor="middle" font-family="{F_SONG}" font-size="11" fill="#334155">丢失超时 → UNKNOWN</text>

  <!-- Sub-track B2: Industrial Stack Light -->
  {_stack_light_icon(388, 562)}
  <text x="396" y="620" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">工业塔灯</text>

  <rect x="434" y="547" width="164" height="78" rx="3" fill="url(#nnSig)" stroke="{C_NAVY}" stroke-width="1.4"/>
  {_cnn_stack_icon(442, 557)}
  <text x="526" y="574" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="#0F172A">YOLO11n / ROI</text>
  <text x="516" y="595" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">三色塔灯周期定位</text>
  <text x="516" y="613" text-anchor="middle" font-family="{F_TNR}" font-size="11" fill="#334155">640×640×3 + 遮挡判定</text>

  {_wire([(598, 586), (670, 586)])}
  <text x="634" y="577" text-anchor="middle" font-family="{F_TNR}" font-size="11" fill="#334155">128×64×3</text>

  <rect x="670" y="547" width="190" height="78" rx="3" fill="url(#nnSig)" stroke="{C_NAVY}" stroke-width="1.4"/>
  {_cnn_stack_icon(678, 557)}
  <text x="774" y="574" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="#0F172A">3-Ch Sigmoid</text>
  <text x="765" y="595" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">独立多标签 + 光学融合</text>
  <text x="765" y="613" text-anchor="middle" font-family="{F_SONG}" font-size="11" fill="#334155">3 通道概率 [0,1]³ (8 态)</text>

  {_wire([(860, 586), (908, 586)])}

  <rect x="908" y="547" width="186" height="78" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="1001" y="574" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">单调时间戳状态机</text>
  <text x="1001" y="595" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">2.4 s 窗 · 抗 PWM 频闪</text>
  <text x="1001" y="613" text-anchor="middle" font-family="{F_SONG}" font-size="11" fill="#334155">常亮 / 慢闪 / 快闪 / 遮挡</text>

  <!-- ZONE III: SHARED CORE BUS AND LOCAL HMI (RIGHT) -->
  <rect x="1156" y="20" width="306" height="660" rx="3" fill="#F8FAFC" stroke="#64748B" stroke-width="1.35" stroke-dasharray="6,4"/>
  <rect x="1156" y="20" width="306" height="32" rx="3" fill="#E2E8F0" stroke="#64748B" stroke-width="1.1"/>
  <text x="1309" y="41" text-anchor="middle" font-family="{F_HEI}" font-size="14" fill="#0F172A">(III) 共享引擎与双端交互层</text>

  <!-- Vertical Shared Bus Bar -->
  <rect x="1174" y="96" width="34" height="538" rx="3" fill="url(#busGrad)"/>
  <text x="1196" y="365" text-anchor="middle" font-family="{F_HEI}" font-size="13.5" fill="#FFFFFF" transform="rotate(-90 1196,365)">VisionSystem 共享核心引擎总线</text>

  <!-- Orthogonal Connections from Zone II into Bus -->
  {_wire([(1094, 283), (1174, 283)], color=C_NAVY, width=1.6)}
  {_wire([(1094, 434), (1174, 434)], color=C_NAVY, width=1.6)}
  {_wire([(1094, 586), (1174, 586)], color=C_NAVY, width=1.6)}

  <!-- Out 1: PySide6 Desktop -->
  {_wire([(1208, 146), (1244, 146)])}
  <rect x="1244" y="106" width="202" height="80" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="1345" y="133" text-anchor="middle" font-family="{F_HEI}" font-size="13.5" fill="#0F172A">PySide6 桌面端</text>
  <text x="1345" y="154" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">实时标注 · 塔灯波形示波器</text>
  <text x="1345" y="173" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">员工注册入库与图表导出</text>

  <!-- Out 2: FastAPI Web -->
  {_wire([(1208, 274), (1244, 274)])}
  <rect x="1244" y="234" width="202" height="80" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="1345" y="261" text-anchor="middle" font-family="{F_HEI}" font-size="13.5" fill="#0F172A">FastAPI 离线 Web 端</text>
  <text x="1345" y="282" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">异步 MJPEG · WebSocket</text>
  <text x="1345" y="301" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">零外网 CDN 本地回环访问</text>

  <!-- Out 3: 3D Cylinder SQLite Audit & Quota -->
  {_wire([(1208, 418), (1268, 418)])}
  {_db_cylinder(1345, 376, 76, 12, 76, "本地审计与存储配额", "SQLite 日志 · 难例自动清理")}

  <!-- Out 4: 16-bit Industrial Register Interface -->
  {_wire([(1208, 566), (1244, 566)], color=C_MUTED, width=1.35, dashed="4,3")}
  <rect x="1244" y="528" width="202" height="76" rx="3" fill="#FFFFFF" stroke="#475569" stroke-width="1.3" stroke-dasharray="4,3"/>
  <text x="1345" y="554" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">工业寄存器映射接口</text>
  <text x="1345" y="575" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">16 位保持寄存器 40001–40008</text>
  <text x="1345" y="593" text-anchor="middle" font-family="{F_TNR}" font-size="11" fill="#475569">可选激活 · 0x8000 安全位</text>
</svg>
"""


def build_fig3_1_face_flowchart() -> str:
    """Fig 3-1: Standard ISO 5807 / IEEE Flowchart for Open-Set 1:N Face Verification & ByteTrack Fusion."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1420 600" width="1420" height="600">
  {_common_defs()}
  <rect x="0" y="0" width="1420" height="600" fill="#FFFFFF"/>
  <rect x="16" y="16" width="1388" height="568" rx="3" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.15"/>

  <!-- START Stadium -->
  <rect x="38" y="138" width="118" height="44" rx="22" fill="#F1F5F9" stroke="{C_NAVY}" stroke-width="1.55"/>
  <text x="97" y="165" text-anchor="middle" font-family="{F_HEI}" font-size="13.5" fill="#0F172A">输入帧 I(t)</text>

  {_wire([(156, 160), (190, 160)])}

  <!-- Diamond 1: Stride-2 Detection -->
  <polygon points="258,116 326,160 258,204 190,160" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="258" y="156" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="#0F172A">t mod 2</text>
  <text x="258" y="174" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="#0F172A">= 0 ?</text>

  <!-- YES: SCRFD-10G -->
  {_wire([(258, 116), (258, 74), (362, 74)])}
  <text x="268" y="96" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">是（检测帧）</text>
  <rect x="362" y="44" width="178" height="60" rx="3" fill="url(#nnFace)" stroke="{C_NAVY}" stroke-width="1.4"/>
  <text x="451" y="70" text-anchor="middle" font-family="{F_TNR}" font-size="13.5" font-weight="bold" fill="#0F172A">SCRFD-10G</text>
  <text x="451" y="90" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">人脸边界框 + 5 关键点</text>

  <!-- NO: Kalman Predict -->
  {_wire([(258, 204), (258, 246), (362, 246)])}
  <text x="268" y="236" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">否（跳检帧）</text>
  <rect x="362" y="216" width="178" height="60" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.35"/>
  <text x="451" y="242" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">卡尔曼运动预测</text>
  <text x="451" y="262" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">外推轨迹框（降耗 50%）</text>

  <!-- Merge into ByteTrack -->
  {_wire([(540, 74), (572, 74), (572, 160), (602, 160)])}
  {_wire([(540, 246), (572, 246), (572, 160)], arrow_end=False)}
  <circle cx="572" cy="160" r="3.2" fill="{C_INK}"/>

  <!-- ByteTrack Association -->
  <rect x="602" y="128" width="146" height="64" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="675" y="155" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">ByteTrack 关联</text>
  <text x="675" y="176" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">分配/维持 track_id</text>

  {_wire([(748, 160), (786, 160)])}

  <!-- Diamond 2: Identity Lock Cache -->
  <polygon points="870,112 954,160 870,208 786,160" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="870" y="156" text-anchor="middle" font-family="{F_HEI}" font-size="12.5" fill="#0F172A">已锁定 KNOWN</text>
  <text x="870" y="175" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">且 Δf &lt; 15 ?</text>

  <!-- Cache YES -->
  {_wire([(954, 160), (1182, 160)])}
  <text x="1068" y="150" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">是（复用锁定身份，免重提特征）</text>
  <rect x="1182" y="130" width="190" height="60" rx="3" fill="#F0FDF4" stroke="{C_GREEN}" stroke-width="1.5"/>
  <text x="1277" y="156" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="{C_GREEN}">KNOWN（缓存复用）</text>
  <text x="1277" y="176" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">每 15 帧周期复检防漂移</text>

  <!-- Cache NO -> 4D Quality Gate -->
  {_wire([(870, 208), (870, 260)])}
  <text x="880" y="238" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">否</text>

  <!-- Diamond 3: 4D Quality Gate -->
  <polygon points="870,256 978,312 870,368 762,312" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="870" y="306" text-anchor="middle" font-family="{F_HEI}" font-size="12.5" fill="#0F172A">4D 质量门控通过?</text>
  <text x="870" y="326" text-anchor="middle" font-family="{F_SONG}" font-size="11" fill="#334155">尺度 / 清晰 / 偏航 / 曝光</text>

  <!-- Quality Gate FAIL -->
  {_wire([(978, 312), (1182, 312)], color=C_MUTED, width=1.35, dashed="4,3")}
  <text x="1080" y="302" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="{C_MUTED}">否（过滤模糊/大侧脸/过曝）</text>
  <rect x="1182" y="284" width="190" height="56" rx="3" fill="#F1F5F9" stroke="#64748B" stroke-width="1.25"/>
  <text x="1277" y="309" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">拦截低质帧</text>
  <text x="1277" y="328" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">保持轨迹 · 等待清晰帧</text>

  <!-- Quality Gate PASS -> Serpentine Left -->
  {_wire([(762, 312), (726, 312)])}
  <text x="746" y="302" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">是</text>

  <!-- Umeyama Align -->
  <rect x="574" y="282" width="152" height="60" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.4"/>
  <text x="650" y="308" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">Umeyama 仿射对齐</text>
  <text x="650" y="328" text-anchor="middle" font-family="{F_TNR}" font-size="11.5" fill="#334155">5 点 SVD → 112×112×3</text>

  {_wire([(574, 312), (538, 312)])}

  <!-- ArcFace-R50 -->
  <rect x="382" y="282" width="156" height="60" rx="3" fill="url(#nnFace)" stroke="{C_NAVY}" stroke-width="1.4"/>
  <text x="460" y="308" text-anchor="middle" font-family="{F_TNR}" font-size="13.5" font-weight="bold" fill="#0F172A">ArcFace-R50</text>
  <text x="460" y="328" text-anchor="middle" font-family="{F_SONG}" font-size="11" fill="#334155">512 维单位特征 e(k)</text>

  {_wire([(382, 312), (344, 312)])}

  <!-- 5-Frame Quality-Weighted Fusion -->
  <rect x="174" y="282" width="170" height="60" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.4"/>
  <text x="259" y="308" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">5 帧质量加权融合</text>
  <text x="259" y="328" text-anchor="middle" font-family="{F_TNR}" font-size="11" fill="#334155">ē = Σ q(k)e(k) / ‖Σ q(k)e(k)‖</text>

  <!-- Down to 1:N Retrieval -->
  {_wire([(259, 342), (259, 456)])}

  <!-- 3D DB Cylinder: SQLite Employee Gallery -->
  {_db_cylinder(96, 446, 56, 10, 62, "SQLite 底库", "多模板矩阵")}
  {_wire([(152, 487), (182, 487)])}

  <!-- 1:N Retrieval Box -->
  <rect x="182" y="456" width="180" height="62" rx="3" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="272" y="482" text-anchor="middle" font-family="{F_HEI}" font-size="13" fill="#0F172A">1:N 余弦矩阵检索</text>
  <text x="272" y="503" text-anchor="middle" font-family="{F_TNR}" font-size="11.5" fill="#334155">求 Top-1 (s₁) 与 Top-2 (s₂)</text>

  {_wire([(362, 487), (404, 487)])}

  <!-- Diamond 4: High Threshold + Margin -->
  <polygon points="508,432 612,487 508,542 404,487" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="508" y="482" text-anchor="middle" font-family="{F_TNR}" font-size="12" font-weight="bold" fill="#0F172A">s₁ ≥ τ_high 且</text>
  <text x="508" y="502" text-anchor="middle" font-family="{F_TNR}" font-size="12" font-weight="bold" fill="#0F172A">s₁ − s₂ ≥ δ_margin ?</text>

  <!-- Diamond 4 YES -> KNOWN -->
  {_wire([(508, 432), (508, 402), (688, 402)])}
  <text x="518" y="422" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">是（连续命中 ≥ 2 帧）</text>
  <rect x="688" y="376" width="186" height="52" rx="3" fill="#F0FDF4" stroke="{C_GREEN}" stroke-width="1.5"/>
  <text x="781" y="399" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="{C_GREEN}">确认身份 KNOWN</text>
  <text x="781" y="418" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#334155">写入通行日志并锁定轨迹</text>

  <!-- Diamond 4 NO -> Diamond 5 -->
  {_wire([(612, 487), (674, 487)])}
  <text x="643" y="478" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">否</text>

  <!-- Diamond 5: s1 < tau_low ? -->
  <polygon points="760,446 846,487 760,528 674,487" fill="#FFFFFF" stroke="{C_NAVY}" stroke-width="1.45"/>
  <text x="760" y="492" text-anchor="middle" font-family="{F_TNR}" font-size="12.5" font-weight="bold" fill="#0F172A">s₁ &lt; τ_low ?</text>

  <!-- Diamond 5 YES -> UNKNOWN -->
  {_wire([(846, 487), (940, 487)], color=C_RED, dashed="5,3")}
  <text x="892" y="478" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="{C_RED}">是</text>
  <rect x="940" y="458" width="188" height="58" rx="3" fill="#FEF2F2" stroke="{C_RED}" stroke-width="1.5"/>
  <text x="1034" y="483" text-anchor="middle" font-family="{F_TNR}" font-size="13" font-weight="bold" fill="{C_RED}">未注册 UNKNOWN</text>
  <text x="1034" y="503" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="{C_RED}">陌生人告警与难例截图</text>

  <!-- Diamond 5 NO -> PENDING -->
  {_wire([(760, 528), (760, 554), (940, 554)])}
  <text x="848" y="546" text-anchor="middle" font-family="{F_SONG}" font-size="11" fill="#1E293B">否（灰区或间隔不足）</text>
  <rect x="940" y="532" width="188" height="42" rx="3" fill="#FFFBEB" stroke="#B45309" stroke-width="1.4"/>
  <text x="1034" y="558" text-anchor="middle" font-family="{F_TNR}" font-size="12.5" font-weight="bold" fill="{C_AMBER}">灰区挂起 PENDING</text>

  <!-- Unified Output Collector to Terminal Stadium -->
  {_wire([(1277, 190), (1277, 230), (1388, 230), (1388, 487), (1372, 487)], color=C_MUTED, width=1.3, dashed="4,3", arrow_end=True)}
  {_wire([(1372, 312), (1388, 312)], color=C_MUTED, width=1.3, dashed="4,3", arrow_end=False)}
  <circle cx="1388" cy="312" r="3" fill="{C_MUTED}"/>
  {_wire([(874, 402), (1277, 402), (1277, 464)], color=C_INK, width=1.4)}
  {_wire([(1128, 487), (1182, 487)])}
  {_wire([(1128, 553), (1154, 553), (1154, 487)], arrow_end=False)}
  <circle cx="1154" cy="487" r="3" fill="{C_INK}"/>
  <rect x="1182" y="464" width="190" height="46" rx="23" fill="{C_NAVY}"/>
  <text x="1277" y="492" text-anchor="middle" font-family="{F_HEI}" font-size="13.5" fill="#FFFFFF">输出结构化核验结果</text>
</svg>
"""


def build_fig3_2_stack_fsm() -> str:
    """Fig 3-2: IEEE Control-Theory Finite State Machine Diagram for StackLightChannelFSM."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1380 660" width="1380" height="660">
  {_common_defs()}
  <rect x="0" y="0" width="1380" height="660" fill="#FFFFFF"/>
  <rect x="18" y="16" width="1344" height="572" rx="3" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.15"/>

  <!-- Initial Entry Dot -> UNKNOWN -->
  <circle cx="520" cy="108" r="7" fill="#0F172A"/>
  {_wire([(527, 108), (620, 108)])}
  <text x="572" y="98" text-anchor="middle" font-family="{F_SONG}" font-size="12" fill="#1E293B">系统初始化</text>

  <!-- STATE S0: UNKNOWN (Double-ring Fail-Safe, cx=690, cy=108) -->
  <circle cx="690" cy="108" r="68" fill="#FEF2F2" stroke="{C_RED}" stroke-width="2.1"/>
  <circle cx="690" cy="108" r="61" fill="none" stroke="{C_RED}" stroke-width="1.15"/>
  <text x="690" y="103" text-anchor="middle" font-family="{F_TNR}" font-size="14.5" font-weight="bold" fill="{C_RED}">UNKNOWN</text>
  <text x="690" y="124" text-anchor="middle" font-family="{F_SONG}" font-size="12" fill="{C_RED}">故障导向安全态</text>

  <!-- STATE S1: OFF (cx=290, cy=286) -->
  <circle cx="290" cy="286" r="62" fill="#F8FAFC" stroke="#334155" stroke-width="1.85"/>
  <text x="290" y="281" text-anchor="middle" font-family="{F_TNR}" font-size="14.5" font-weight="bold" fill="#0F172A">OFF</text>
  <text x="290" y="302" text-anchor="middle" font-family="{F_SONG}" font-size="12" fill="#334155">通道熄灭态</text>

  <!-- STATE S2: STEADY_ON (cx=1090, cy=286) -->
  <circle cx="1090" cy="286" r="62" fill="#EFF6FF" stroke="{C_NAVY}" stroke-width="1.85"/>
  <text x="1090" y="281" text-anchor="middle" font-family="{F_TNR}" font-size="14" font-weight="bold" fill="{C_NAVY}">STEADY_ON</text>
  <text x="1090" y="302" text-anchor="middle" font-family="{F_SONG}" font-size="12" fill="{C_NAVY}">稳定常亮态</text>

  <!-- STATE S3: BLINK_SLOW (cx=430, cy=490) -->
  <circle cx="430" cy="490" r="62" fill="#FFFBEB" stroke="#B45309" stroke-width="1.85"/>
  <text x="430" y="485" text-anchor="middle" font-family="{F_TNR}" font-size="13.5" font-weight="bold" fill="{C_AMBER}">BLINK_SLOW</text>
  <text x="430" y="506" text-anchor="middle" font-family="{F_SONG}" font-size="12" fill="{C_AMBER}">预警慢闪态</text>

  <!-- STATE S4: BLINK_FAST (cx=950, cy=490) -->
  <circle cx="950" cy="490" r="62" fill="#FEF2F2" stroke="#B91C1C" stroke-width="1.85"/>
  <text x="950" y="485" text-anchor="middle" font-family="{F_TNR}" font-size="13.5" font-weight="bold" fill="{C_RED}">BLINK_FAST</text>
  <text x="950" y="506" text-anchor="middle" font-family="{F_SONG}" font-size="12" fill="{C_RED}">紧急快闪态</text>

  <!-- Self-loop on STEADY_ON: Anti-PWM Glitch Absorption -->
  {_cubic_arrow((1138, 244), (1216, 178), (1262, 276), (1152, 296), color=C_NAVY, width=1.5)}
  <rect x="1166" y="186" width="182" height="44" rx="2" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.95"/>
  <text x="1257" y="205" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="{C_NAVY}">瞬灭毛刺 Δt &lt; 110 ms</text>
  <text x="1257" y="222" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="{C_NAVY}">自动吸收（抗 PWM 频闪）</text>

  <!-- Self-loop on OFF: Short Reflection Noise Absorption -->
  {_cubic_arrow((242, 244), (164, 178), (118, 276), (228, 296), color=C_INK, width=1.45)}
  <rect x="32" y="186" width="176" height="44" rx="2" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.95"/>
  <text x="120" y="205" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">反光毛刺 Δt &lt; 110 ms</text>
  <text x="120" y="222" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">自动吸收，维持 OFF</text>

  <!-- UNKNOWN -> OFF and STEADY_ON (Recovery, bowing cleanly ABOVE red arcs) -->
  {_quad_arrow((622, 120), (446, 122), (324, 232))}
  <rect x="368" y="128" width="166" height="24" fill="#FFFFFF"/>
  <text x="451" y="144" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">灭态有效恢复 ≥ 0.25 s</text>

  {_quad_arrow((758, 120), (934, 122), (1056, 232))}
  <rect x="846" y="128" width="166" height="24" fill="#FFFFFF"/>
  <text x="929" y="144" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">亮态有效恢复 ≥ 0.25 s</text>

  <!-- Global Occlusion Fail-Safe Return Arrows (Dashed Crimson, bowing cleanly BELOW black arcs) -->
  {_quad_arrow((342, 248), (496, 196), (632, 152), color=C_RED, dashed="5,3")}
  {_quad_arrow((1038, 248), (884, 196), (748, 152), color=C_RED, dashed="5,3")}
  {_quad_arrow((466, 438), (562, 294), (662, 174), color=C_RED, dashed="5,3")}
  {_quad_arrow((914, 438), (818, 294), (718, 174), color=C_RED, dashed="5,3")}
  <rect x="574" y="200" width="232" height="28" rx="2" fill="#FEF2F2" stroke="#FCA5A5" stroke-width="1.0"/>
  <text x="690" y="218" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="{C_RED}">任意状态物理遮挡 / 断流 ≥ 1.00 s</text>

  <!-- OFF <-> STEADY_ON -->
  {_quad_arrow((352, 272), (690, 244), (1028, 272))}
  <rect x="580" y="244" width="220" height="22" fill="#FFFFFF"/>
  <text x="690" y="259" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">亮态稳定持续 ≥ 0.25 s（无跳变）</text>

  {_quad_arrow((1028, 300), (690, 328), (352, 300))}
  <rect x="580" y="302" width="220" height="22" fill="#FFFFFF"/>
  <text x="690" y="317" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">灭态稳定持续 ≥ 0.25 s（无跳变）</text>

  <!-- OFF <-> BLINK_SLOW -->
  {_quad_arrow((316, 344), (350, 398), (386, 440))}
  {_quad_arrow((370, 458), (312, 416), (288, 348), color=C_MUTED, dashed="4,3")}
  <rect x="116" y="388" width="228" height="42" rx="2" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="0.9"/>
  <text x="230" y="405" text-anchor="middle" font-family="{F_TNR}" font-size="11.5" fill="#1E293B">N_edge ≥ 3, D ∈ [0.15, 0.85]</text>
  <text x="230" y="423" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">且 f_blink &lt; 1.80 Hz</text>

  <!-- STEADY_ON <-> BLINK_FAST -->
  {_quad_arrow((1064, 344), (1030, 398), (994, 440))}
  {_quad_arrow((1010, 458), (1068, 416), (1092, 348), color=C_MUTED, dashed="4,3")}
  <rect x="1036" y="388" width="228" height="42" rx="2" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="0.9"/>
  <text x="1150" y="405" text-anchor="middle" font-family="{F_TNR}" font-size="11.5" fill="#1E293B">N_edge ≥ 3, D ∈ [0.15, 0.85]</text>
  <text x="1150" y="423" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">且 f_blink ≥ 1.80 Hz</text>

  <!-- BLINK_SLOW <-> BLINK_FAST -->
  {_quad_arrow((492, 474), (690, 442), (888, 474))}
  <rect x="602" y="444" width="176" height="22" fill="#FFFFFF"/>
  <text x="690" y="460" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">实测频率 f_blink ≥ 1.80 Hz</text>

  {_quad_arrow((888, 506), (690, 538), (492, 506))}
  <rect x="602" y="512" width="176" height="22" fill="#FFFFFF"/>
  <text x="690" y="528" text-anchor="middle" font-family="{F_SONG}" font-size="11.5" fill="#1E293B">实测频率 f_blink &lt; 1.80 Hz</text>

  <!-- Footer Legend Bar -->
  <rect x="18" y="600" width="1344" height="44" rx="3" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.15"/>
  <text x="690" y="627" text-anchor="middle" font-family="{F_SONG}" font-size="12" fill="#334155">
    注：滑动窗长 W = 2.40 s（基于高精度单调时钟 time.perf_counter()，免疫帧率抖动）；实线为主跃迁，灰虚线为跳变消失返回稳态，红虚线为遮挡 Fail-Safe 回退。
  </text>
</svg>
"""


def main() -> None:
    _init_qt_fonts()
    _svg_to_png(build_fig0_system_architecture(), "fig0_system_architecture.png", 2960, 1400)
    _svg_to_png(build_fig3_1_face_flowchart(), "fig3_1_face_pipeline_flowchart.png", 2840, 1200)
    _svg_to_png(build_fig3_2_stack_fsm(), "fig3_2_stack_fsm_state_diagram.png", 2760, 1320)


if __name__ == "__main__":
    main()
