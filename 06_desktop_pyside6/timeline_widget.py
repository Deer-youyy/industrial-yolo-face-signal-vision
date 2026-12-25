"""Custom QPainter Industrial Oscilloscope-Style Stack-Light Blinking Timeline Widget."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget


class StackLightTimelineWidget(QWidget):
    """Draws real-time scrolling ON/OFF/OCCLUDED waveforms for RED / YELLOW / GREEN tiers."""

    CHANNEL_ORDER = [
        ("RED", "红灯 RED", QColor("#ef4444"), QColor("#450a0a")),
        ("YELLOW", "黄灯 YEL", QColor("#facc15"), QColor("#422006")),
        ("GREEN", "绿灯 GRN", QColor("#22c55e"), QColor("#052e16")),
    ]

    def __init__(self, history_s: float = 15.0, parent=None):
        super().__init__(parent)
        self.history_s = float(history_s)
        self._timeline: Dict[str, List[Tuple[float, Optional[int]]]] = {}
        self._channel_labels: Dict[str, str] = {}
        self.setMinimumHeight(148)
        self.setMaximumHeight(180)

    def update_data(
        self,
        timeline: Dict[str, List[Tuple[float, Optional[int]]]],
        channel_labels: Dict[str, str],
    ) -> None:
        self._timeline = timeline or {}
        self._channel_labels = channel_labels or {}
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor("#0f172a"))

        # Header
        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont("Microsoft YaHei", 9, QFont.Weight.Bold))
        painter.drawText(12, 18, f"工业三色塔灯实时状态时间轴（最近 {int(self.history_s)}s 波形 | 高电平=亮 / 低电平=灭 / 虚线=遮挡UNKNOWN）")

        left_pad = 92
        right_pad = 155
        top_pad = 28
        bot_pad = 18
        plot_w = max(40, w - left_pad - right_pad)
        plot_h = max(30, h - top_pad - bot_pad)
        row_h = plot_h / 3.0

        # Vertical time grid
        grid_pen = QPen(QColor("#1e293b"), 1, Qt.PenStyle.DashLine)
        painter.setPen(grid_pen)
        for sec in range(0, int(self.history_s) + 1, 3):
            x = int(left_pad + plot_w * (1.0 - sec / self.history_s))
            painter.drawLine(x, top_pad, x, h - bot_pad)
            painter.setPen(QColor("#64748b"))
            painter.setFont(QFont("Consolas", 8))
            painter.drawText(x - 12, h - 4, f"-{sec}s" if sec > 0 else "now")
            painter.setPen(grid_pen)

        # Draw each channel track
        for idx, (key, title, stroke_color, fill_bg) in enumerate(self.CHANNEL_ORDER):
            ry_top = top_pad + idx * row_h + 4
            ry_bot = top_pad + (idx + 1) * row_h - 4
            y_hi = ry_top + 4
            y_lo = ry_bot - 4
            y_mid = (y_hi + y_lo) * 0.5

            # Row background band
            painter.fillRect(int(left_pad), int(ry_top), int(plot_w), int(ry_bot - ry_top), QColor("#111c33"))
            painter.setPen(QPen(QColor("#1e293b"), 1))
            painter.drawRect(int(left_pad), int(ry_top), int(plot_w), int(ry_bot - ry_top))

            # Left label
            painter.setPen(stroke_color)
            painter.setFont(QFont("Microsoft YaHei", 9, QFont.Weight.Bold))
            painter.drawText(10, int(y_mid + 4), title)

            # Right live FSM badge
            st_txt = self._channel_labels.get(key, "WAITING")
            badge_col = QColor("#f97316") if "UNKNOWN" in st_txt else (stroke_color if ("常亮" in st_txt or "闪" in st_txt) else QColor("#64748b"))
            painter.setPen(badge_col)
            painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
            painter.drawText(int(left_pad + plot_w + 10), int(y_mid + 4), st_txt)

            pts = self._timeline.get(key, [])
            if len(pts) < 2:
                continue

            # Draw step waveform
            for i in range(1, len(pts)):
                t0, v0 = pts[i - 1]
                t1, v1 = pts[i]
                x0 = left_pad + plot_w * max(0.0, min(1.0, 1.0 + t0 / self.history_s))
                x1 = left_pad + plot_w * max(0.0, min(1.0, 1.0 + t1 / self.history_s))

                if v0 is None or v1 is None:
                    painter.setPen(QPen(QColor("#f97316"), 2, Qt.PenStyle.DotLine))
                    painter.drawLine(int(x0), int(y_mid), int(x1), int(y_mid))
                else:
                    y0 = y_hi if v0 == 1 else y_lo
                    y1 = y_hi if v1 == 1 else y_lo
                    if v0 == 1:
                        painter.fillRect(int(x0), int(y_hi), max(1, int(x1 - x0)), int(y_lo - y_hi), fill_bg)
                    painter.setPen(QPen(stroke_color, 2))
                    painter.drawLine(int(x0), int(y0), int(x1), int(y0))
                    if y0 != y1:
                        painter.drawLine(int(x1), int(y0), int(x1), int(y1))

        painter.end()
