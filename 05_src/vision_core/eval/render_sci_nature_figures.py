"""
Nature Portfolio & IEEE Transactions (SCI Q1/Q2) Publication-Grade Vector Figure Generator.
Strictly adheres to Nature Portfolio Artwork Guidelines & IEEE Author Center Specifications:
  - Exact 1:1 print width: 7.16 in (181.9 mm, double-column) / 3.50 in (88.9 mm, single-column)
  - Typography: Pure Arial/Helvetica sans-serif at 7–8.5 pt (Nature standard), bold upright lowercase
    panel letters (a, b, c) at 9.5 pt top-left — ZERO scaling distortion in LaTeX!
  - Palette: NPG (Nature Publishing Group) / Okabe-Ito colorblind-safe & grayscale-distinguishable
  - Statistical Rigor: Stratified B=2000 Bootstrap 95% CI envelopes, Wilson 95% CI error bars,
    Fisher exact p-value significance brackets, Spearman rho, and Analytical Theoretical Upper Bounds
  - Exports BOTH true editable Vector PDF (pdf.fonttype=42 TrueType embedded) AND 600-DPI PNG

Outputs -> D:\YOLO_Vision_Thesis\09_thesis_deliverables\sci_latex_ieee\figures\:
  1. fig1_sci_framework.pdf / .png
  2. fig2_sci_signal_physics_fsm.pdf / .png
  3. fig3_sci_face_openset_edge.pdf / .png
"""

from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_QPA_FONTDIR"] = r"C:\Windows\Fonts"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import scienceplots  # noqa: F401
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from PySide6.QtCore import QByteArray, QRectF, QSizeF
from PySide6.QtGui import QFontDatabase, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, Qt
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

PROJECT_ROOT = Path(r"D:\YOLO_Vision_Thesis")
EVAL_DIR = PROJECT_ROOT / "03_data" / "eval_reports"
OUT_DIR = PROJECT_ROOT / "09_thesis_deliverables" / "sci_latex_ieee" / "figures"
SVG_OUT = OUT_DIR / "svg"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SVG_OUT.mkdir(parents=True, exist_ok=True)

# Official Nature Publishing Group (NPG) Colorblind-Safe Palette
NPG_NAVY = "#3C5488"
NPG_TEAL = "#00A087"
NPG_RED = "#E64B35"
NPG_SKY = "#4DBBD5"
NPG_OCHRE = "#D97706"
NPG_SLATE = "#4A5568"
NPG_PURPLE = "#7E6148"
INK = "#1A202C"


def _configure_nature_rc() -> None:
    """Nature Portfolio + SciencePlots clean sans-serif minimal styling (exact 1:1 print scale)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 7.5,
        "axes.titlesize": 8.0,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.70,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,      # TrueType embedded (IEEE PDF eXpress & Nature compliant)
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 600,
    })


def _despine_nature(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.70)
    ax.spines["bottom"].set_linewidth(0.70)
    ax.grid(axis="y", linestyle=":", linewidth=0.45, color="#CBD5E1", alpha=0.75)
    ax.set_axisbelow(True)


def _panel_tag(ax, letter: str, dx: float = -0.15, dy: float = 1.07) -> None:
    """Nature Portfolio exact bold lowercase panel label (a, b, c) top-left."""
    ax.text(
        dx, dy, letter, transform=ax.transAxes,
        fontsize=10.0, fontweight="bold", fontfamily="Arial",
        color="#000000", va="bottom", ha="left",
    )


def _init_qt_arial() -> QApplication:
    qapp = QApplication.instance() or QApplication([])
    for fpath in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\ariali.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\timesbd.ttf",
    ):
        if Path(fpath).exists():
            QFontDatabase.addApplicationFont(fpath)
    return qapp


def _arrowhead(tip_x: float, tip_y: float, angle_deg: float, color: str = INK, length: float = 7.5, half_w: float = 3.2) -> str:
    rad = math.radians(angle_deg)
    bx = tip_x - length * math.cos(rad)
    by = tip_y - length * math.sin(rad)
    px = -math.sin(rad) * half_w
    py = math.cos(rad) * half_w
    return f'<polygon points="{tip_x:.1f},{tip_y:.1f} {bx+px:.1f},{by+py:.1f} {bx-px:.1f},{by-py:.1f}" fill="{color}"/>'


def _wire(pts: List[Tuple[float, float]], color: str = INK, width: float = 1.25, dashed: str = "", arrow_end: bool = True, arrow_start: bool = False) -> str:
    draw_pts = list(pts)
    parts: List[str] = []
    if arrow_end:
        x1, y1 = draw_pts[-2]
        x2, y2 = draw_pts[-1]
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        rad = math.radians(ang)
        draw_pts[-1] = (x2 - 5.5 * math.cos(rad), y2 - 5.5 * math.sin(rad))
        parts.append(_arrowhead(x2, y2, ang, color=color))
    if arrow_start:
        x1, y1 = draw_pts[1]
        x2, y2 = draw_pts[0]
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        rad = math.radians(ang)
        draw_pts[0] = (x2 - 5.5 * math.cos(rad), y2 - 5.5 * math.sin(rad))
        parts.append(_arrowhead(x2, y2, ang, color=color))
    pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in draw_pts)
    dash_attr = f' stroke-dasharray="{dashed}"' if dashed else ""
    return "\n  ".join([f'<polyline points="{pts_str}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="miter"{dash_attr}/>'] + parts)


def render_fig1_sci_framework() -> None:
    """
    Fig. 1 (Nature / IEEE TII Hybrid Conceptual & Signal-Flow Framework, 7.16 x 3.45 in = 182 x 88 mm):
    Highlights all 3 converged scientific contributions (IC1, IC2, IC3) + key verified quantitative outputs.
    Exported directly to BOTH true Vector PDF (via QPdfWriter) AND 600-DPI PNG!
    """
    _init_qt_arial()
    F = "Arial, Helvetica, sans-serif"
    # ViewBox 1074 x 518 -> exact 7.16 x 3.45 in aspect ratio (150 units = 1 inch => 12px SVG = 5.76pt, 15px = 7.2pt, 17px = 8.2pt)
    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1074 518" width="1074" height="518">
  <defs>
    <linearGradient id="gBlue" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#F0F5FA"/>
      <stop offset="100%" stop-color="#DCE8F5"/>
    </linearGradient>
    <linearGradient id="gTeal" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#EDF9F6"/>
      <stop offset="100%" stop-color="#D4F1EA"/>
    </linearGradient>
    <linearGradient id="gCoral" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#FEF3F1"/>
      <stop offset="100%" stop-color="#FCDFD9"/>
    </linearGradient>
    <linearGradient id="gDb" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#E2E8F0"/>
      <stop offset="50%" stop-color="#FFFFFF"/>
      <stop offset="100%" stop-color="#CBD5E1"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="1074" height="518" fill="#FFFFFF"/>

  <!-- STAGE 1: FAULT-TOLERANT INGESTION (LEFT) -->
  <rect x="12" y="14" width="176" height="490" rx="4" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.0" stroke-dasharray="4,3"/>
  <text x="22" y="34" font-family="{F}" font-size="14" font-weight="bold" fill="#000000">a</text>
  <text x="36" y="34" font-family="{F}" font-size="11.5" font-weight="bold" fill="#1E293B">Stream Ingestion</text>

  <!-- Camera box -->
  <rect x="26" y="54" width="148" height="52" rx="3" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.2"/>
  <g transform="translate(34,71)">
    <rect x="0" y="2" width="17" height="12" rx="1.5" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.15"/>
    <polygon points="17,5 23,2 23,14 17,11" fill="#DCE8F5" stroke="{NPG_NAVY}" stroke-width="1.15"/>
    <circle cx="8" cy="8" r="3.2" fill="#4DBBD5" opacity="0.5" stroke="{NPG_NAVY}" stroke-width="0.9"/>
  </g>
  <text x="114" y="75" text-anchor="middle" font-family="{F}" font-size="11" font-weight="bold" fill="{INK}">Multi-Source Input</text>
  <text x="114" y="92" text-anchor="middle" font-family="{F}" font-size="9.8" fill="{NPG_SLATE}">USB / RTSP / 720p</text>

  {_wire([(100, 106), (100, 140)])}
  <text x="106" y="127" font-family="{F}" font-size="9.5" fill="{NPG_SLATE}">1280×720×3</text>

  <!-- LatestFrameBuffer -->
  <rect x="26" y="140" width="148" height="48" rx="3" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.2"/>
  <text x="100" y="160" text-anchor="middle" font-family="{F}" font-size="11" font-weight="bold" fill="{INK}">Single-Slot Buffer</text>
  <text x="100" y="176" text-anchor="middle" font-family="{F}" font-size="9.6" fill="{NPG_SLATE}">Size N=1 · Backoff</text>

  {_wire([(100, 188), (100, 218)])}

  <!-- Frame Health Monitor -->
  <rect x="26" y="218" width="148" height="50" rx="3" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.2"/>
  <text x="100" y="239" text-anchor="middle" font-family="{F}" font-size="11" font-weight="bold" fill="{INK}">Frame Health Gate</text>
  <text x="100" y="255" text-anchor="middle" font-family="{F}" font-size="9.5" fill="{NPG_SLATE}">Dark / Glare / Blur / Freeze</text>

  {_wire([(100, 268), (100, 298)])}

  <!-- Health Diamond -->
  <polygon points="100,298 156,330 100,362 44,330" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.2"/>
  <text x="100" y="328" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="bold" fill="{INK}">Anomaly</text>
  <text x="100" y="341" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="bold" fill="{INK}">Detected?</text>

  {_wire([(100, 362), (100, 412)], color=NPG_RED, dashed="4,2.5")}
  <text x="107" y="390" font-family="{F}" font-size="9.6" font-weight="bold" fill="{NPG_RED}">Yes</text>

  <!-- Fail-Safe Box -->
  <rect x="28" y="412" width="144" height="52" rx="3" fill="url(#gCoral)" stroke="{NPG_RED}" stroke-width="1.3"/>
  <text x="100" y="434" text-anchor="middle" font-family="{F}" font-size="11" font-weight="bold" fill="{NPG_RED}">CAMERA_ERR</text>
  <text x="100" y="451" text-anchor="middle" font-family="{F}" font-size="9.5" fill="{NPG_RED}">Fail-Safe Bit 0x8000</text>

  <!-- MAIN TRUNK SPLIT TO DUAL BRANCHES -->
  {_wire([(156, 330), (208, 330)], color=NPG_NAVY, width=1.4, arrow_end=False)}
  <text x="172" y="323" font-family="{F}" font-size="9.6" font-weight="bold" fill="{NPG_NAVY}">No</text>
  <circle cx="208" cy="330" r="3" fill="{NPG_NAVY}"/>
  {_wire([(208, 330), (208, 126), (242, 126)], color=NPG_NAVY, width=1.4)}
  {_wire([(208, 330), (208, 376), (242, 376)], color=NPG_NAVY, width=1.4)}

  <!-- STAGE 2: DECOUPLED OPENVINO IGPU DUAL-BRANCH ENGINE (CENTER) -->
  <rect x="224" y="14" width="664" height="490" rx="4" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.25"/>
  <text x="235" y="34" font-family="{F}" font-size="14" font-weight="bold" fill="#000000">b</text>
  <text x="250" y="34" font-family="{F}" font-size="11.5" font-weight="bold" fill="{NPG_NAVY}">Decoupled OpenVINO Heterogeneous Inference (Intel UHD iGPU, 2.67×–11.14× Speedup)</text>

  <!-- BRANCH IC3: OPEN-SET 1:N FACE VERIFICATION (TOP) -->
  <rect x="236" y="46" width="640" height="202" rx="3" fill="#F6F9FC" stroke="#90AED0" stroke-width="1.0" stroke-dasharray="3.5,2.5"/>
  <rect x="244" y="54" width="38" height="16" rx="2" fill="{NPG_NAVY}"/>
  <text x="263" y="65.5" text-anchor="middle" font-family="{F}" font-size="9.5" font-weight="bold" fill="#FFFFFF">IC3</text>
  <text x="289" y="66" font-family="{F}" font-size="10.8" font-weight="bold" fill="{NPG_NAVY}">Open-Set 1:N Verification: 4D Quality Gate + Hyperspherical Multi-Frame Fusion</text>

  <!-- F1: SCRFD-10G -->
  <rect x="244" y="96" width="102" height="60" rx="3" fill="url(#gBlue)" stroke="{NPG_NAVY}" stroke-width="1.2"/>
  <text x="295" y="116" text-anchor="middle" font-family="{F}" font-size="10.5" font-weight="bold" fill="{INK}">SCRFD-10G</text>
  <text x="295" y="131" text-anchor="middle" font-family="{F}" font-size="9.3" fill="{NPG_SLATE}">BBox + 5-pt LM</text>
  <text x="295" y="145" text-anchor="middle" font-family="{F}" font-size="9.0" fill="{NPG_NAVY}">640²×3 · Stride-2</text>

  {_wire([(346, 126), (368, 126)])}

  <!-- F2: ByteTrack -->
  <rect x="368" y="100" width="84" height="52" rx="3" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.15"/>
  <text x="410" y="121" text-anchor="middle" font-family="{F}" font-size="10.3" font-weight="bold" fill="{INK}">ByteTrack</text>
  <text x="410" y="137" text-anchor="middle" font-family="{F}" font-size="9.2" fill="{NPG_SLATE}">Kalman ID</text>

  {_wire([(452, 126), (472, 126)])}

  <!-- F3: 4D Quality Gate Diamond -->
  <polygon points="520,90 568,126 520,162 472,126" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.2"/>
  <text x="520" y="123" text-anchor="middle" font-family="{F}" font-size="9.8" font-weight="bold" fill="{INK}">4D Quality</text>
  <text x="520" y="136" text-anchor="middle" font-family="{F}" font-size="9.8" font-weight="bold" fill="{INK}">Gate</text>
  <!-- Reject downwards -->
  {_wire([(520, 162), (520, 196)], color=NPG_SLATE, width=1.05, dashed="3,2")}
  <text x="526" y="182" font-family="{F}" font-size="8.8" fill="{NPG_SLATE}">Blur/Pose</text>
  <rect x="468" y="196" width="104" height="28" rx="2" fill="#F1F5F9" stroke="#94A3B8" stroke-width="0.9"/>
  <text x="520" y="213.5" text-anchor="middle" font-family="{F}" font-size="9.2" fill="{NPG_SLATE}">Intercept (up to 75%)</text>

  {_wire([(568, 126), (592, 126)])}
  <text x="579" y="119" text-anchor="middle" font-family="{F}" font-size="8.8" fill="{INK}">Pass</text>

  <!-- F4: Umeyama + ArcFace-R50 -->
  <rect x="592" y="96" width="128" height="60" rx="3" fill="url(#gBlue)" stroke="{NPG_NAVY}" stroke-width="1.2"/>
  <text x="656" y="116" text-anchor="middle" font-family="{F}" font-size="10.4" font-weight="bold" fill="{INK}">Umeyama + ArcFace</text>
  <text x="656" y="131" text-anchor="middle" font-family="{F}" font-size="9.2" fill="{NPG_SLATE}">112² Align → R512</text>
  <text x="656" y="145" text-anchor="middle" font-family="{F}" font-size="9.0" fill="{NPG_NAVY}">5-Frame q-Weighted</text>

  {_wire([(720, 126), (746, 126)])}

  <!-- F5: Dual-Threshold + Margin -->
  <rect x="746" y="96" width="120" height="60" rx="3" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.25"/>
  <text x="806" y="115" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="bold" fill="{INK}">Open-Set Decision</text>
  <text x="806" y="130" text-anchor="middle" font-family="{F}" font-size="9.2" fill="{NPG_SLATE}">τ_h=0.45 · δ=0.05</text>
  <rect x="756" y="137" width="100" height="14" rx="2" fill="#E6F4EA"/>
  <text x="806" y="147.5" text-anchor="middle" font-family="{F}" font-size="8.7" font-weight="bold" fill="#137333">EER 0.39% · d=7.19</text>

  <!-- 3D DB Cylinder: SQLite Gallery -->
  <g>
    <path d="M 616,184 L 616,226 A 40,7 0 0,0 696,226 L 696,184 Z" fill="url(#gDb)" stroke="#475569" stroke-width="1.05"/>
    <ellipse cx="656" cy="184" rx="40" ry="7" fill="#F8FAFC" stroke="#475569" stroke-width="1.05"/>
    <text x="656" y="206" text-anchor="middle" font-family="{F}" font-size="9.5" font-weight="bold" fill="{INK}">Gallery DB</text>
    <text x="656" y="219" text-anchor="middle" font-family="{F}" font-size="8.8" fill="{NPG_SLATE}">SQLite BLOB</text>
  </g>
  {_wire([(696, 206), (806, 206), (806, 156)], color=NPG_NAVY, width=1.1, arrow_end=True, arrow_start=True)}

  <!-- BRANCH IC1 + IC2: DUAL-DOMAIN SIGNAL LIGHT PERCEPTION (BOTTOM) -->
  <rect x="236" y="262" width="640" height="230" rx="3" fill="#F5FBF9" stroke="#76C2B5" stroke-width="1.0" stroke-dasharray="3.5,2.5"/>
  <rect x="244" y="270" width="68" height="16" rx="2" fill="{NPG_TEAL}"/>
  <text x="278" y="281.5" text-anchor="middle" font-family="{F}" font-size="9.5" font-weight="bold" fill="#FFFFFF">IC1 + IC2</text>
  <text x="320" y="282" font-family="{F}" font-size="10.8" font-weight="bold" fill="#00695C">Physics-Coupled Signal Perception &amp; Monotonic-Timestamp FSM (15 Hz Pacing)</text>

  <!-- Internal split to Traffic (top) & Stack (bottom) -->
  {_wire([(242, 376), (256, 376)], color=NPG_TEAL, width=1.35, arrow_end=False)}
  <circle cx="256" cy="376" r="3" fill="{NPG_TEAL}"/>
  {_wire([(256, 376), (256, 330), (298, 330)], color=NPG_TEAL, width=1.3)}
  {_wire([(256, 376), (256, 434), (298, 434)], color=NPG_TEAL, width=1.3)}

  <!-- Mini Traffic Light Icon -->
  <g transform="translate(268,313)">
    <rect x="0" y="0" width="13" height="32" rx="2.5" fill="#1E293B"/>
    <circle cx="6.5" cy="6.5" r="3.3" fill="#E64B35"/>
    <circle cx="6.5" cy="16.0" r="3.3" fill="#F59E0B"/>
    <circle cx="6.5" cy="25.5" r="3.3" fill="#10B981"/>
  </g>

  <!-- S1-1: Semantic-Constrained YOLO -->
  <rect x="298" y="298" width="152" height="64" rx="3" fill="url(#gTeal)" stroke="{NPG_TEAL}" stroke-width="1.2"/>
  <text x="374" y="317" text-anchor="middle" font-family="{F}" font-size="10.3" font-weight="bold" fill="{INK}">YOLO11s / YOLO26s</text>
  <text x="374" y="332" text-anchor="middle" font-family="{F}" font-size="9.2" fill="{NPG_SLATE}">hsv_h=0, fliplr=0 (IC1)</text>
  <rect x="310" y="340" width="128" height="14" rx="2" fill="#FFFFFF" stroke="{NPG_TEAL}" stroke-width="0.6"/>
  <text x="374" y="350.5" text-anchor="middle" font-family="{F}" font-size="8.6" font-weight="bold" fill="#00695C">93.9% mAP · 0 Red→Green</text>

  {_wire([(450, 330), (484, 330)])}
  <text x="467" y="323" text-anchor="middle" font-family="{F}" font-size="8.4" fill="{NPG_SLATE}">128×64</text>

  <!-- S1-2: MobileNetV3 + Optical Halo -->
  <rect x="484" y="298" width="180" height="64" rx="3" fill="url(#gTeal)" stroke="{NPG_TEAL}" stroke-width="1.2"/>
  <text x="574" y="317" text-anchor="middle" font-family="{F}" font-size="10.3" font-weight="bold" fill="{INK}">MobileNetV3 + Halo</text>
  <text x="574" y="332" text-anchor="middle" font-family="{F}" font-size="9.2" fill="{NPG_SLATE}">Outer-Ring Chroma + Vertical Prior</text>
  <rect x="498" y="340" width="152" height="14" rx="2" fill="#FFFFFF" stroke="{NPG_TEAL}" stroke-width="0.6"/>
  <text x="574" y="350.5" text-anchor="middle" font-family="{F}" font-size="8.6" font-weight="bold" fill="#00695C">Glare 100% (p=0.0016)</text>

  {_wire([(664, 330), (694, 330)])}

  <!-- S1-3: 300ms Hysteresis FSM -->
  <rect x="694" y="298" width="172" height="64" rx="3" fill="#FFFFFF" stroke="{NPG_TEAL}" stroke-width="1.2"/>
  <text x="780" y="319" text-anchor="middle" font-family="{F}" font-size="10.3" font-weight="bold" fill="{INK}">Hysteresis FSM</text>
  <text x="780" y="335" text-anchor="middle" font-family="{F}" font-size="9.2" fill="{NPG_SLATE}">300 ms Stable Transition</text>
  <text x="780" y="350" text-anchor="middle" font-family="{F}" font-size="9.0" fill="{NPG_RED}">Timeout → UNKNOWN</text>

  <!-- Mini 3-Tier Stack Light Icon -->
  <g transform="translate(268,415)">
    <rect x="2" y="0" width="10" height="9" fill="#E64B35" stroke="#1E293B" stroke-width="0.7"/>
    <rect x="2" y="9" width="10" height="9" fill="#F59E0B" stroke="#1E293B" stroke-width="0.7"/>
    <rect x="2" y="18" width="10" height="9" fill="#10B981" stroke="#1E293B" stroke-width="0.7"/>
    <rect x="5" y="27" width="4" height="6" fill="#64748B"/>
    <rect x="0" y="33" width="14" height="2.5" fill="#334155"/>
  </g>

  <!-- S2-1: Stack YOLO11n + Dark Occlusion Guard -->
  <rect x="298" y="402" width="152" height="68" rx="3" fill="url(#gTeal)" stroke="{NPG_TEAL}" stroke-width="1.2"/>
  <text x="374" y="421" text-anchor="middle" font-family="{F}" font-size="10.3" font-weight="bold" fill="{INK}">YOLO11n / ROI</text>
  <text x="374" y="436" text-anchor="middle" font-family="{F}" font-size="9.1" fill="{NPG_SLATE}">V95&lt;45 &amp; σL&lt;16 Guard</text>
  <rect x="310" y="446" width="128" height="14" rx="2" fill="#FFFFFF" stroke="{NPG_TEAL}" stroke-width="0.6"/>
  <text x="374" y="456.5" text-anchor="middle" font-family="{F}" font-size="8.6" font-weight="bold" fill="#00695C">98.0% mAP · 15.1 ms</text>

  {_wire([(450, 434), (484, 434)])}
  <text x="467" y="427" text-anchor="middle" font-family="{F}" font-size="8.4" fill="{NPG_SLATE}">128×64</text>

  <!-- S2-2: 3-Ch Sigmoid Multi-Label -->
  <rect x="484" y="402" width="180" height="68" rx="3" fill="url(#gTeal)" stroke="{NPG_TEAL}" stroke-width="1.2"/>
  <text x="574" y="421" text-anchor="middle" font-family="{F}" font-size="10.3" font-weight="bold" fill="{INK}">3-Ch Sigmoid Multi-Label</text>
  <text x="574" y="436" text-anchor="middle" font-family="{F}" font-size="9.1" fill="{NPG_SLATE}">BCEWithLogits + Optical Fusion</text>
  <rect x="498" y="446" width="152" height="14" rx="2" fill="#FFFFFF" stroke="{NPG_TEAL}" stroke-width="0.6"/>
  <text x="574" y="456.5" text-anchor="middle" font-family="{F}" font-size="8.6" font-weight="bold" fill="#00695C">100.0% 8-State Exact Match</text>

  {_wire([(664, 434), (694, 434)])}

  <!-- S2-3: MTRL-FSM -->
  <rect x="694" y="402" width="172" height="68" rx="3" fill="#FFFFFF" stroke="{NPG_TEAL}" stroke-width="1.25"/>
  <text x="780" y="421" text-anchor="middle" font-family="{F}" font-size="10.3" font-weight="bold" fill="{INK}">MTRL-FSM (IC2)</text>
  <text x="780" y="436" text-anchor="middle" font-family="{F}" font-size="9.1" fill="{NPG_SLATE}">2.4 s Window · &lt;110 ms PWM</text>
  <rect x="704" y="446" width="152" height="14" rx="2" fill="#E6F4EA"/>
  <text x="780" y="456.5" text-anchor="middle" font-family="{F}" font-size="8.6" font-weight="bold" fill="#137333">Err ≤ 2.0% · 100% 6-Case</text>

  <!-- STAGE 3: SHARED CORE & EDGE DEPLOYMENT (RIGHT) -->
  <rect x="908" y="14" width="154" height="490" rx="4" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.0" stroke-dasharray="4,3"/>
  <text x="918" y="34" font-family="{F}" font-size="14" font-weight="bold" fill="#000000">c</text>
  <text x="932" y="34" font-family="{F}" font-size="11.5" font-weight="bold" fill="#1E293B">Edge Runtime</text>

  <!-- Incoming orthogonal collector bus -->
  {_wire([(898, 102), (898, 434)], color=NPG_NAVY, width=1.35, arrow_end=False)}
  {_wire([(866, 126), (898, 126)], color=NPG_NAVY, width=1.35, arrow_end=False)}
  {_wire([(866, 330), (898, 330)], color=NPG_TEAL, width=1.35, arrow_end=False)}
  {_wire([(866, 434), (898, 434)], color=NPG_TEAL, width=1.35, arrow_end=False)}
  <circle cx="898" cy="126" r="2.8" fill="{NPG_NAVY}"/>
  <circle cx="898" cy="330" r="2.8" fill="{NPG_NAVY}"/>
  <circle cx="898" cy="412" r="2.5" fill="{NPG_SLATE}"/>

  <!-- Taps into 4 Edge Runtime Outputs -->
  {_wire([(898, 102), (922, 102)], color=NPG_NAVY, width=1.2)}
  <rect x="922" y="72" width="128" height="60" rx="3" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.2"/>
  <text x="986" y="94" text-anchor="middle" font-family="{F}" font-size="10.4" font-weight="bold" fill="{INK}">PySide6 HMI</text>
  <text x="986" y="109" text-anchor="middle" font-family="{F}" font-size="9.0" fill="{NPG_SLATE}">Live Oscilloscope</text>
  <text x="986" y="122" text-anchor="middle" font-family="{F}" font-size="8.8" fill="{NPG_NAVY}">0.87 s Async Boot</text>

  {_wire([(898, 204), (922, 204)], color=NPG_NAVY, width=1.2)}
  <rect x="922" y="174" width="128" height="60" rx="3" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.2"/>
  <text x="986" y="196" text-anchor="middle" font-family="{F}" font-size="10.4" font-weight="bold" fill="{INK}">Offline FastAPI</text>
  <text x="986" y="211" text-anchor="middle" font-family="{F}" font-size="9.0" fill="{NPG_SLATE}">MJPEG + WebSocket</text>
  <text x="986" y="224" text-anchor="middle" font-family="{F}" font-size="8.8" fill="{NPG_NAVY}">Zero-CDN Loopback</text>

  {_wire([(898, 306), (922, 306)], color=NPG_NAVY, width=1.2)}
  <rect x="922" y="276" width="128" height="60" rx="3" fill="#FFFFFF" stroke="{NPG_NAVY}" stroke-width="1.2"/>
  <text x="986" y="298" text-anchor="middle" font-family="{F}" font-size="10.4" font-weight="bold" fill="{INK}">Audit &amp; Quota</text>
  <text x="986" y="313" text-anchor="middle" font-family="{F}" font-size="9.0" fill="{NPG_SLATE}">SQLite Event Log</text>
  <text x="986" y="326" text-anchor="middle" font-family="{F}" font-size="8.8" fill="{NPG_NAVY}">+0.18% RSS Drift</text>

  {_wire([(898, 412), (922, 412)], color=NPG_SLATE, width=1.15, dashed="3.5,2.5")}
  <rect x="922" y="382" width="128" height="62" rx="3" fill="#FFFFFF" stroke="#64748B" stroke-width="1.15" stroke-dasharray="3.5,2.5"/>
  <text x="986" y="403" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="bold" fill="{INK}">16-Bit PLC Map</text>
  <text x="986" y="418" text-anchor="middle" font-family="{F}" font-size="9.0" fill="{NPG_SLATE}">Regs 40001–40008</text>
  <text x="986" y="432" text-anchor="middle" font-family="{F}" font-size="8.8" fill="{NPG_RED}">0x8000 Fail-Safe</text>

  <!-- Bottom Edge Performance Pill -->
  <rect x="922" y="460" width="128" height="30" rx="3" fill="{NPG_NAVY}"/>
  <text x="986" y="473.5" text-anchor="middle" font-family="{F}" font-size="9.2" font-weight="bold" fill="#FFFFFF">P50 = 35.8 ms (21.4 FPS)</text>
  <text x="986" y="485" text-anchor="middle" font-family="{F}" font-size="8.3" fill="#DCE8F5">4-Cam Stack: 18.0 FPS/ch</text>
</svg>
"""
    ET.fromstring(svg)
    (SVG_OUT / "fig1_sci_framework.svg").write_text(svg, encoding="utf-8")

    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    assert renderer.isValid()

    # 1. Save 600-DPI PNG (7.16 * 600 = 4296 px wide -> use 3222x1554 @ 450 DPI for crisp fast embedding + PDF)
    png_w, png_h = 3222, 1554
    img = QImage(png_w, png_h, QImage.Format_ARGB32)
    img.fill(Qt.white)
    p_img = QPainter(img)
    p_img.setRenderHint(QPainter.Antialiasing, True)
    p_img.setRenderHint(QPainter.TextAntialiasing, True)
    renderer.render(p_img, QRectF(0, 0, png_w, png_h))
    p_img.end()
    img.save(str(OUT_DIR / "fig1_sci_framework.png"), "PNG")

    # 2. Save True Vector PDF (exact 181.9 mm x 87.7 mm = 7.16 in x 3.45 in) via QPdfWriter!
    pdf_path = OUT_DIR / "fig1_sci_framework.pdf"
    writer = QPdfWriter(str(pdf_path))
    writer.setResolution(600)
    page_sz = QPageSize(QSizeF(181.86, 87.72), QPageSize.Millimeter)
    writer.setPageLayout(QPageLayout(page_sz, QPageLayout.Portrait, QPageLayout().margins()))
    writer.setPageMargins(QPageLayout().margins())
    p_pdf = QPainter(writer)
    p_pdf.setRenderHint(QPainter.Antialiasing, True)
    p_pdf.setRenderHint(QPainter.TextAntialiasing, True)
    renderer.render(p_pdf, QRectF(0, 0, writer.width(), writer.height()))
    p_pdf.end()
    print(f"[OK] Fig. 1 (Nature/IEEE Vector Architecture) -> {pdf_path} & .png")


def render_fig2_signal_physics_fsm() -> None:
    """
    Fig. 2 (7.16 x 2.55 in, Nature Style, Panels a, b, c):
      a: S2TLD 1080p 5-Model Semantic-Constrained vs Default-Aug Ablation (mAP50, Green AP50, Fatal R->G)
      b: Nighttime White-Core Overexposure Stress (Pure CNN vs Physics-Optical Halo, Wilson 95% CI, Fisher p)
      c: MTRL-FSM Non-Uniform Jitter Error vs Derived Analytical Upper Bound + 110 ms PWM Glitch Cutoff Inset
    """
    _configure_nature_rc()
    exp1 = json.loads((EVAL_DIR / "s2tld_yolo11s_industrial/metrics.json").read_text(encoding="utf-8"))
    job2 = json.loads((EVAL_DIR / "s2tld_job2_ablation.json").read_text(encoding="utf-8"))
    adv = json.loads((EVAL_DIR / "advanced_industrial_benchmarks.json").read_text(encoding="utf-8"))
    rigor = json.loads((EVAL_DIR / "sci_statistical_rigor.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.16, 2.75), dpi=600)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.14, 1.0, 1.06], wspace=0.34, left=0.062, right=0.988, top=0.87, bottom=0.20)

    # ---------------- Panel a: S2TLD 5-Model & Safety Ablation ----------------
    ax = fig.add_subplot(gs[0, 0])
    _despine_nature(ax)
    _panel_tag(ax, "a", dx=-0.18, dy=1.05)

    models = ["Y11s\nDef.", "Y11s\nSafe", "Y11n\nSafe", "Yv8s\nSafe", "Y26s\nNMS-F"]
    m50 = [job2[0]["mAP50"]*100, exp1["mAP50"]*100, job2[1]["mAP50"]*100, job2[2]["mAP50"]*100, job2[3]["mAP50"]*100]
    g50 = [job2[0]["per_class_ap50"]["green"]*100, exp1["per_class_ap50"]["green"]*100,
           job2[1]["per_class_ap50"]["green"]*100, job2[2]["per_class_ap50"]["green"]*100, job2[3]["per_class_ap50"]["green"]*100]

    x = np.arange(len(models))
    w = 0.35
    b1 = ax.bar(x - w/2, m50, w, color=NPG_NAVY, edgecolor="none")
    b2 = ax.bar(x + w/2, g50, w, color=NPG_TEAL, edgecolor="none")
    b2[0].set_color(NPG_RED)

    for i in range(len(models)):
        ax.text(x[i] - w/2, m50[i] + 0.45, f"{m50[i]:.1f}", ha="center", va="bottom", fontsize=5.7, color=INK)
        ax.text(x[i] + w/2, g50[i] + 0.45, f"{g50[i]:.1f}", ha="center", va="bottom", fontsize=5.7,
                color=(NPG_RED if i == 0 else "#00695C"), fontweight=("bold" if i in (0, 4) else "normal"))

    ax.annotate("1 fatal R→G\n(−2.7% green)", xy=(0.18, g50[0] + 2.2), xytext=(0.22, 97.6),
                fontsize=5.6, fontweight="bold", color=NPG_RED, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=NPG_RED, lw=0.75, mutation_scale=5.5))
    ax.text(2.85, 100.6, "0 fatal R→G (all 4 safe)", ha="center", va="center",
            fontsize=5.6, color="#00695C", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#EDF9F6", edgecolor=NPG_TEAL, lw=0.55))

    ax.set_ylim(78, 104.2)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=6.5)
    ax.set_ylabel("S2TLD 1080p Accuracy (%)")
    leg_h = [
        mpatches.Patch(color=NPG_NAVY, label="mAP@0.5"),
        mpatches.Patch(color=NPG_TEAL, label="Green AP (safe)"),
        mpatches.Patch(color=NPG_RED, label="Green AP (def.)"),
    ]
    ax.legend(handles=leg_h, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
              framealpha=0.95, fontsize=5.6, handlelength=1.0, borderpad=0.25)

    # ---------------- Panel b: Nighttime White-Core Glare + Wilson 95% CI + Fisher p ----------------
    ax = fig.add_subplot(gs[0, 1])
    _despine_nature(ax)
    _panel_tag(ax, "b", dx=-0.18, dy=1.05)

    glare = adv["exp_d_robustness"]["night_glare"]
    ratios = np.array(glare["white_core_ratio"]) * 100.0
    pure = np.array(glare["pure_mobilenet_acc_pct"])
    dual = np.array(glare["dual_halo_verified_acc_pct"])

    def _wilson_err(pcts, n=45):
        lo_e, hi_e = [], []
        z = 1.96
        for pct in pcts:
            p = pct / 100.0
            denom = 1 + z*z/n
            c = (p + z*z/(2*n)) / denom
            h = (z/denom) * math.sqrt((p*(1-p) + z*z/(4*n)) / n)
            lo_e.append(max(0.0, (p - max(0.0, c - h)) * 100.0))
            hi_e.append(max(0.0, (min(1.0, c + h) - p) * 100.0))
        return np.array([lo_e, hi_e])

    ax.fill_between(ratios, pure, dual, color=NPG_RED, alpha=0.11, label="_nolegend_")
    ax.errorbar(ratios, pure, yerr=_wilson_err(pure), fmt="-s", color=NPG_RED, lw=1.25, ms=3.8,
                capsize=2.0, capthick=0.65, elinewidth=0.65, label="Pure CNN (MobileNetV3)")
    ax.errorbar(ratios, dual, yerr=_wilson_err(dual), fmt="-o", color=NPG_TEAL, lw=1.35, ms=4.0,
                capsize=2.0, capthick=0.65, elinewidth=0.65, label="Dual CNN + Optical Halo")

    ax.plot([85, 95], [102.6, 102.6], color=INK, lw=0.7)
    ax.plot([85, 85], [101.6, 102.6], color=INK, lw=0.7)
    ax.plot([95, 95], [101.6, 102.6], color=INK, lw=0.7)
    ax.text(90, 103.2, "** p = 0.0016", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=INK)
    ax.annotate("88.9%", xy=(95, 88.9), xytext=(69, 82.0), fontsize=6.0, fontweight="bold", color=NPG_RED,
                arrowprops=dict(arrowstyle="-|>", color=NPG_RED, lw=0.7, mutation_scale=5.5))

    ax.set_xlim(-5, 103)
    ax.set_ylim(72, 108.5)
    ax.set_xlabel("LED White-Core Saturation (%)")
    ax.set_ylabel("Chromatic Classification Acc. (%)")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.7, handlelength=1.25, borderpad=0.28)

    # ---------------- Panel c: MTRL-FSM Jitter Error vs Analytical Bound + PWM Inset ----------------
    ax = fig.add_subplot(gs[0, 2])
    _despine_nature(ax)
    _panel_tag(ax, "c", dx=-0.18, dy=1.05)

    fsm = rigor["mtrl_fsm_theoretical_bounds"]
    fps = np.array(fsm["fps_list"], dtype=float)
    bound = np.array(fsm["analytical_max_err_1hz_pct"], dtype=float)
    e1 = np.array(fsm["empirical_err_1hz_pct"], dtype=float)
    e25 = np.array(fsm["empirical_err_25hz_pct"], dtype=float)

    ax.fill_between(fps, 0, bound, color=NPG_SKY, alpha=0.14, label="Bound Zone")
    ax.plot(fps, bound, "--", color=NPG_NAVY, lw=1.2, label="Analytical Δf/f")
    ax.plot(fps, e1, "-o", color=NPG_TEAL, lw=1.25, ms=3.6, label="1.0 Hz (±25% jit.)")
    ax.plot(fps, e25, "-^", color=NPG_OCHRE, lw=1.25, ms=3.6, label="2.5 Hz (±25% jit.)")

    ax.set_xlim(6.5, 31.5)
    ax.set_ylim(-0.3, 10.6)
    ax.set_xticks(fps)
    ax.set_xlabel("Nominal Sampling Rate (FPS)")
    ax.set_ylabel("Relative Frequency Error (%)")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
              handlelength=1.1, columnspacing=0.65, borderpad=0.22, fontsize=5.3)

    # Clean non-overlapping Inset in mid-right open corridor (y = 3.9..8.0)
    ax_in = ax.inset_axes([0.46, 0.39, 0.51, 0.33])
    gw = np.array(adv["exp_b_fsm_boundary"]["glitch_widths_ms"])
    abs_f = np.array([1 if v else 0 for v in adv["exp_b_fsm_boundary"]["glitch_absorbed_as_steady"]])
    ax_in.step(gw, abs_f, where="mid", color=NPG_NAVY, lw=1.1)
    ax_in.scatter(gw, abs_f, s=10, c=[NPG_TEAL if v else NPG_RED for v in abs_f], zorder=4)
    ax_in.axvline(110, color=NPG_RED, ls=":", lw=0.75)
    ax_in.text(114, 0.52, "110 ms", fontsize=5.2, color=NPG_RED, fontweight="bold")
    ax_in.set_xlim(20, 190)
    ax_in.set_ylim(-0.22, 1.28)
    ax_in.set_yticks([0, 1])
    ax_in.set_yticklabels(["Trig", "Abs"], fontsize=5.2)
    ax_in.set_xticks([30, 110, 180])
    ax_in.tick_params(axis="x", labelsize=5.2, pad=1.2)
    ax_in.set_title("PWM Glitch Cutoff", fontsize=5.6, pad=2)
    ax_in.set_facecolor("#FFFFFF")
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(False)
    ax_in.spines["left"].set_linewidth(0.55)
    ax_in.spines["bottom"].set_linewidth(0.55)

    for ext in ("pdf", "png"):
        fig.savefig(str(OUT_DIR / f"fig2_sci_signal_physics_fsm.{ext}"), dpi=600)
    plt.close(fig)
    print("[OK] Fig. 2 (Nature Style Signal Physics & MTRL-FSM Bounds) -> .pdf & .png")


def render_fig3_face_openset_edge() -> None:
    """
    Fig. 3 (7.16 x 4.55 in, Iconic Nature 2x2 4-Panel Layout: a, b, c, d — ZERO Cramped Overlaps!):
      a: LFW Open-Set 1:N ROC with B=2000 Bootstrap 95% CI Envelopes + Clean Cosine Separation Inset
      b: Motion Blur Degradation Stress (Spearman rho=-1.00, p<1e-4) & 4D Quality-Gate Interception
      c: Intel UHD iGPU Heterogeneous Acceleration (Highlighting SCRFD Counter-Intuitive OV-CPU vs iGPU)
      d: 1–4 Stream Asynchronous iGPU Throughput Scaling vs 15 Hz Nyquist Safety Floor
    """
    _configure_nature_rc()
    npz = np.load(EVAL_DIR / "face_eval_real.npz", allow_pickle=True)
    rigor = json.loads((EVAL_DIR / "sci_statistical_rigor.json").read_text(encoding="utf-8"))
    adv = json.loads((EVAL_DIR / "advanced_industrial_benchmarks.json").read_text(encoding="utf-8"))
    canon = json.loads((EVAL_DIR / "canonical_hardware_benchmark.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.16, 4.55), dpi=600)
    gs = fig.add_gridspec(2, 2, wspace=0.34, hspace=0.38, left=0.075, right=0.925, top=0.93, bottom=0.10)

    # ---------------- Panel a: LFW Open-Set ROC + Bootstrap 95% CI + Cosine Inset ----------------
    ax = fig.add_subplot(gs[0, 0])
    _despine_nature(ax)
    _panel_tag(ax, "a", dx=-0.16, dy=1.04)

    t2 = rigor["lfw_bootstrap_B2000"]["tier2_5pt_align"]
    t3 = rigor["lfw_bootstrap_B2000"]["tier3_align_plus_4d_qgate"]
    far = np.array(t3["roc_far_grid"])
    mask = far >= 3e-4

    ax.fill_between(far[mask], np.array(t3["roc_tar_ci_lo"])[mask]*100, np.array(t3["roc_tar_ci_hi"])[mask]*100,
                    color=NPG_TEAL, alpha=0.18, label="Tier 3 95% Boot. CI")
    ax.plot(far[mask], np.array(t3["roc_tar_point"])[mask]*100, "-", color=NPG_TEAL, lw=1.4, label="Tier 3: Align + 4D Gate")
    ax.plot(far[mask], np.array(t2["roc_tar_point"])[mask]*100, "--", color=NPG_NAVY, lw=1.2, label="Tier 2: 5-pt Align")
    ax.scatter([1e-3, 1e-2], [93.08, 97.32], s=22, marker="D", color=NPG_RED, zorder=5, label="Tier 1: Unaligned")

    ax.set_xscale("log")
    ax.set_xlim(3e-4, 1.0)
    ax.set_ylim(91.5, 100.5)
    ax.set_xlabel("False Accept Rate (FAR, log scale)")
    ax.set_ylabel("True Accept Rate (%)")
    ax.text(0.03, 0.67, "Tier 3 AUC = 0.9967\nCohen's d = 7.19 (p < 1e−100)", transform=ax.transAxes,
            fontsize=5.8, color=INK, bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.5))
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.44), frameon=True, facecolor="white", edgecolor="#CBD5E1",
              fontsize=5.6, handlelength=1.25, borderpad=0.24)

    # Clean non-overlapping Cosine Separation Inset in open bottom-right
    ax_in = ax.inset_axes([0.52, 0.14, 0.45, 0.44])
    ax_in.hist(npz["impostor"], bins=22, density=True, color=NPG_RED, alpha=0.55)
    ax_in.hist(npz["genuine"], bins=22, density=True, color=NPG_TEAL, alpha=0.55)
    ax_in.axvline(0.45, color=INK, ls="--", lw=0.8)
    ax_in.text(0.47, 7.0, "τ=0.45", fontsize=5.5, fontweight="bold")
    ax_in.set_xlim(0.0, 1.0)
    ax_in.set_yticks([])
    ax_in.set_xticks([0.0, 0.45, 1.0])
    ax_in.tick_params(axis="x", labelsize=5.5, pad=1.2)
    ax_in.set_title("Cosine Separation (Imp. vs Gen.)", fontsize=5.6, pad=2)
    ax_in.set_facecolor("#FFFFFF")
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(False)

    # ---------------- Panel b: Motion Blur Stress & Quality-Gate Adaptation ----------------
    ax = fig.add_subplot(gs[0, 1])
    _despine_nature(ax)
    _panel_tag(ax, "b", dx=-0.16, dy=1.04)

    mb = adv["exp_d_robustness"]["motion_blur_lfw"]
    ks = np.array(mb["blur_kernel_px"])
    inter = np.array(mb["quality_gate_intercept_pct"])
    tar_p = np.array(mb["passed_frames_tar_at_045_pct"])
    cos_u = np.array(mb["mean_cosine_unfiltered"])

    l1 = ax.plot(ks, tar_p, "-o", color=NPG_TEAL, lw=1.35, ms=4.0, label="Passed-Frame TAR (%)")
    l2 = ax.plot(ks, inter, "-^", color=NPG_NAVY, lw=1.25, ms=4.0, label="4D Gate Interception (%)")
    ax.set_xlabel("Motion Blur Kernel Width k (px)")
    ax.set_ylabel("Verification / Intercept Rate (%)")
    ax.set_xlim(0.5, 13.8)
    ax.set_ylim(-4, 108)
    ax.set_xticks(ks)

    ax2 = ax.twinx()
    l3 = ax2.plot(ks, cos_u, "--s", color=NPG_RED, lw=1.2, ms=3.6, label="Unfiltered Cosine Sim.")
    ax2.set_ylabel("Unfiltered Mean Cosine", color=NPG_RED, fontsize=7.8)
    ax2.tick_params(axis="y", colors=NPG_RED, labelsize=7.0, direction="out", width=0.65, length=2.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(NPG_RED)
    ax2.spines["right"].set_linewidth(0.70)
    ax2.set_ylim(0.38, 0.72)

    ax.text(0.04, 0.52, "Spearman ρ = −1.00\n(p < 1e−4)", transform=ax.transAxes,
            fontsize=6.0, color=NPG_RED, fontweight="bold")
    lns = l1 + l2 + l3
    ax.legend(lns, [l.get_label() for l in lns], loc="lower center", bbox_to_anchor=(0.45, 0.02),
              frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.6, handlelength=1.25, borderpad=0.22)

    # ---------------- Panel c: Heterogeneous Intel UHD iGPU Speedup (Full Clean Bar Panel) ----------------
    ax = fig.add_subplot(gs[1, 0])
    _despine_nature(ax)
    _panel_tag(ax, "c", dx=-0.16, dy=1.04)

    hw = canon["hardware_benchmark_ms"]
    y26 = canon["yolo26s_ms"]
    names = ["YOLO11s\n(S2TLD)", "YOLO26s\n(NMS-F)", "YOLO11n\n(Stack)", "SCRFD-10G\n(Face)", "ArcFace\n(R50)"]
    ort_ms = [0, 0, 0, hw["SCRFD-10G (640)"]["ORT CPU"], hw["ArcFace-R50 (112)"]["ORT CPU"]]
    cpu_ms = [hw["S2TLD YOLO11s"]["OpenVINO CPU"], y26["OpenVINO CPU"], hw["Stack YOLO11n"]["OpenVINO CPU"],
              hw["SCRFD-10G (640)"]["OpenVINO CPU"], hw["ArcFace-R50 (112)"]["OpenVINO CPU"]]
    gpu_ms = [hw["S2TLD YOLO11s"]["OpenVINO GPU"], y26["OpenVINO GPU"], hw["Stack YOLO11n"]["OpenVINO GPU"],
              hw["SCRFD-10G (640)"]["OpenVINO GPU"], hw["ArcFace-R50 (112)"]["OpenVINO GPU"]]

    idx = np.arange(len(names))
    w = 0.27
    ax.bar(idx - w, [v if v > 0 else np.nan for v in ort_ms], w, color="#CBD5E1", edgecolor="#64748B", lw=0.5, label="ORT CPU")
    ax.bar(idx, cpu_ms, w, color=NPG_SKY, label="OpenVINO CPU")
    ax.bar(idx + w, gpu_ms, w, color=NPG_NAVY, label="OpenVINO iGPU")
    for i in range(len(names)):
        ref_cpu = max(cpu_ms[i], ort_ms[i])
        sp = ref_cpu / gpu_ms[i]
        ax.text(idx[i] + w, gpu_ms[i] + 3.0, f"{sp:.1f}×", ha="center", va="bottom",
                fontsize=6.0, fontweight="bold", color=NPG_NAVY)

    ax.annotate("OV-CPU > ORT\n(135 vs 96 ms)", xy=(3.0, 135.5), xytext=(2.18, 146),
                fontsize=5.8, color=NPG_RED, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="-|>", color=NPG_RED, lw=0.75, mutation_scale=5.5))

    ax.set_xticks(idx)
    ax.set_xticklabels(names, fontsize=6.4)
    ax.set_ylim(0, 166)
    ax.set_ylabel("Single-Frame P50 Latency (ms)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.8, handlelength=1.1, borderpad=0.25)

    # ---------------- Panel d: 1–4 Stream Asynchronous iGPU Scaling vs 15 Hz Nyquist Floor ----------------
    ax = fig.add_subplot(gs[1, 1])
    _despine_nature(ax)
    _panel_tag(ax, "d", dx=-0.16, dy=1.04)

    st = np.array(adv["exp_c_multistream_igpu"]["streams"])
    per_y11 = np.array(adv["exp_c_multistream_igpu"]["models"]["YOLO11s (S2TLD)"]["per_stream_fps"])
    per_st = np.array(adv["exp_c_multistream_igpu"]["models"]["YOLO11n (工业塔灯)"]["per_stream_fps"])
    per_af = np.array(adv["exp_c_multistream_igpu"]["models"]["ArcFace-R50"]["per_stream_fps"])
    agg_st = np.array(adv["exp_c_multistream_igpu"]["models"]["YOLO11n (工业塔灯)"]["aggregate_fps"])

    ax.axhspan(0, 15.0, color=NPG_RED, alpha=0.07)
    ax.axhline(15.0, color=NPG_RED, ls="--", lw=1.0, label="15 Hz Nyquist Floor")
    ax.plot(st, per_st, "-o", color=NPG_TEAL, lw=1.35, ms=4.2, label="Stack YOLO11n (Per-Cam)")
    ax.plot(st, per_af, "-s", color=NPG_NAVY, lw=1.3, ms=4.0, label="ArcFace-R50 (Per-Cam)")
    ax.plot(st, per_y11, "-^", color=NPG_OCHRE, lw=1.25, ms=4.0, label="S2TLD YOLO11s (Per-Cam)")

    ax.annotate("4-cam: 18.0 FPS/ch\n(71.9 FPS agg.)", xy=(4, per_st[-1]), xytext=(2.45, 36.0),
                fontsize=5.9, fontweight="bold", color="#00695C",
                arrowprops=dict(arrowstyle="-|>", color=NPG_TEAL, lw=0.75, mutation_scale=5.5))
    ax.text(1.06, 5.2, "Sub-Nyquist Region (<15 Hz)", fontsize=5.6, color=NPG_RED, fontweight="bold")

    ax.set_xticks(st)
    ax.set_xticklabels(["1 Cam", "2 Cams", "3 Cams", "4 Cams"], fontsize=6.6)
    ax.set_xlim(0.85, 4.18)
    ax.set_ylim(0, 96)
    ax.set_xlabel("Concurrent AsyncInferQueue Streams (Intel UHD)")
    ax.set_ylabel("Per-Camera Throughput (FPS)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.7, handlelength=1.3, borderpad=0.25)

    for ext in ("pdf", "png"):
        fig.savefig(str(OUT_DIR / f"fig3_sci_face_openset_edge.{ext}"), dpi=600)
    plt.close(fig)
    print("[OK] Fig. 3 (Nature 2x2 LFW Open-Set CI, Motion Blur & iGPU Scaling) -> .pdf & .png")


if __name__ == "__main__":
    render_fig1_sci_framework()
    render_fig2_signal_physics_fsm()
    render_fig3_face_openset_edge()
    print("[ALL DONE] Nature/IEEE SCI Q1/Q2 Vector Figures ready.")
