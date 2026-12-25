"""
Option A: Industrial PySide6 Desktop Workstation (Instant Startup + Async Engine Loader).
Features:
  - Opens the industrial HMI window in < 1.5s (lazy imports matplotlib/sklearn, loads OpenVINO async!)
  - Live annotated video viewport (Face 1:N + Traffic Light + Industrial Stack Light)
  - Real-time Stack-Light Blinking Timeline Oscilloscope (QPainter)
  - 1:N Employee Enrollment & Gallery Management Popup Dialog
  - Live FPS / P50 Latency / CPU / RAM / Camera Health telemetry dashboard
  - One-Click 300-DPI Graduation Thesis Evaluation Chart Exporter
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "05_src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vision_core.config import bootstrap_env
bootstrap_env(PROJECT_ROOT)

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vision_core.types import PipelineResult

# Local sibling imports
DESKTOP_DIR = Path(__file__).resolve().parent
if str(DESKTOP_DIR) not in sys.path:
    sys.path.insert(0, str(DESKTOP_DIR))
from timeline_widget import StackLightTimelineWidget

DARK_STYLESHEET = """
QMainWindow, QDialog { background-color: #0b1120; color: #e2e8f0; font-family: "Microsoft YaHei", sans-serif; }
QLabel { color: #e2e8f0; }
QFrame#Card { background-color: #111827; border: 1px solid #1f2937; border-radius: 8px; }
QPushButton { background-color: #1e293b; color: #f1f5f9; border: 1px solid #334155; border-radius: 5px; padding: 6px 12px; font-weight: 600; }
QPushButton:hover { background-color: #334155; border-color: #38bdf8; }
QPushButton:disabled { color: #64748b; background-color: #0f172a; }
QPushButton#Primary { background-color: #0284c7; border-color: #0369a1; }
QPushButton#Primary:hover { background-color: #0369a1; }
QPushButton#Success { background-color: #15803d; border-color: #166534; }
QComboBox { background-color: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 5px; padding: 5px 10px; }
QTableWidget { background-color: #0f172a; color: #cbd5e1; gridline-color: #1e293b; border: 1px solid #1e293b; font-size: 12px; }
QHeaderView::section { background-color: #1e293b; color: #94a3b8; padding: 4px; border: none; font-weight: bold; }
QLineEdit { background-color: #0f172a; color: #f8fafc; border: 1px solid #334155; border-radius: 4px; padding: 5px; }
"""


class EngineInitWorker(QThread):
    """Loads OpenVINO models off the GUI thread so the desktop window appears instantly."""

    ready = Signal(object)
    failed = Signal(str)

    def run(self) -> None:
        try:
            from vision_core.pipeline import VisionSystem

            sys_obj = VisionSystem(PROJECT_ROOT)
            sys_obj.start()
            self.ready.emit(sys_obj)
        except Exception:
            self.failed.emit(traceback.format_exc())


class InferenceWorker(QThread):
    frame_ready = Signal(object, object)  # (annotated_bgr, PipelineResult)

    def __init__(self, system):
        super().__init__()
        self.system = system
        self._running = True
        self.paused = False

    def stop(self) -> None:
        self._running = False
        self.wait(3000)

    def run(self) -> None:
        while self._running:
            if self.paused:
                self.msleep(50)
                continue
            annotated, result = self.system.step()
            if result is not None:
                self.frame_ready.emit(annotated, result)
            self.msleep(12)


class EvalExportWorker(QThread):
    finished_report = Signal(dict)
    failed = Signal(str)

    def run(self) -> None:
        try:
            # Lazy import matplotlib + sklearn ONLY when user clicks Export (saves ~10s startup!)
            from vision_core.eval import generate_thesis_evaluation_report

            real_face_npz = PROJECT_ROOT / "03_data" / "eval_reports" / "face_eval_real.npz"
            summary = generate_thesis_evaluation_report(
                PROJECT_ROOT,
                face_eval_npz=real_face_npz if real_face_npz.exists() else None,
            )
            self.finished_report.emit(summary)
        except Exception:
            self.failed.emit(traceback.format_exc())


class IndustrialVisionWindow(QMainWindow):
    def __init__(self, system=None):
        super().__init__()
        self.setWindowTitle("工业级多目标视觉检测上位机 | 人脸 1:N 核验 · 交通信号灯 · 工业三色塔灯 (OpenVINO)")
        self.resize(1380, 840)

        self.system = system
        self.worker: Optional[InferenceWorker] = None
        self._init_worker: Optional[EngineInitWorker] = None
        self._eval_worker: Optional[EvalExportWorker] = None
        self._last_event_refresh = 0.0

        self._build_ui()

        if self.system is not None:
            self._attach_system(self.system)
        else:
            self._set_controls_enabled(False)
            self._init_worker = EngineInitWorker()
            self._init_worker.ready.connect(self._on_engine_ready)
            self._init_worker.failed.connect(self._on_engine_failed)
            self._init_worker.start()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        # ---- Top Control Bar ----
        toolbar = QFrame()
        toolbar.setObjectName("Card")
        tb_l = QHBoxLayout(toolbar)
        tb_l.setContentsMargins(10, 8, 10, 8)

        tb_l.addWidget(QLabel("输入源:"))
        self.cmb_source = QComboBox()
        self.cmb_source.addItems(["内置工业仿真演示 (sim://demo)", "本机摄像头 (0)", "打开本地视频/图片...", "输入 RTSP 网络流..."])
        self.cmb_source.currentIndexChanged.connect(self._on_source_changed)
        tb_l.addWidget(self.cmb_source)

        tb_l.addWidget(QLabel("检测模式:"))
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["全功能双检 (人脸+双信号灯)", "仅道路/厂区交通信号灯", "仅工业机台三色塔灯", "仅 1:N 员工人脸核验"])
        self.cmb_mode.currentIndexChanged.connect(self._on_mode_changed)
        tb_l.addWidget(self.cmb_mode)

        self.btn_pause = QPushButton("⏸ 暂停")
        self.btn_pause.clicked.connect(self._on_toggle_pause)
        tb_l.addWidget(self.btn_pause)

        self.btn_snap = QPushButton("📸 抓拍存图")
        self.btn_snap.clicked.connect(self._on_snapshot)
        tb_l.addWidget(self.btn_snap)

        tb_l.addStretch()

        self.btn_enroll = QPushButton("👤 员工注册 / 1:N 底库管理")
        self.btn_enroll.setObjectName("Primary")
        self.btn_enroll.clicked.connect(self._on_open_enroll)
        tb_l.addWidget(self.btn_enroll)

        self.btn_eval = QPushButton("📊 导出论文 300DPI 评测图表")
        self.btn_eval.setObjectName("Success")
        self.btn_eval.clicked.connect(self._on_export_eval)
        tb_l.addWidget(self.btn_eval)

        main_layout.addWidget(toolbar)

        # ---- Main Body ----
        body = QHBoxLayout()
        body.setSpacing(10)

        left_col = QVBoxLayout()
        self.video_label = QLabel("⏳ 正在后台加载 OpenVINO Intel UHD 核显引擎 (YOLO11 + SCRFD + ArcFace)...\n请稍候 2~5 秒，窗口不会卡死")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(820, 480)
        self.video_label.setStyleSheet("background:#020617; border:1px solid #1e293b; border-radius:8px; color:#38bdf8; font-size:15px;")
        left_col.addWidget(self.video_label, 4)

        self.timeline_widget = StackLightTimelineWidget(history_s=15.0)
        left_col.addWidget(self.timeline_widget, 1)
        body.addLayout(left_col, 7)

        right_col = QVBoxLayout()
        right_col.setSpacing(8)

        kpi_card = QFrame()
        kpi_card.setObjectName("Card")
        kpi_grid = QGridLayout(kpi_card)
        self.lbl_fps = self._kpi_cell(kpi_grid, 0, 0, "实时帧率", "-- FPS", "#38bdf8")
        self.lbl_lat = self._kpi_cell(kpi_grid, 0, 1, "单帧总耗时", "初始化中...", "#a78bfa")
        self.lbl_dev = self._kpi_cell(kpi_grid, 1, 0, "加速引擎", "OpenVINO 加载中", "#22c55e")
        self.lbl_sys = self._kpi_cell(kpi_grid, 1, 1, "CPU / 内存", "-- / --", "#f59e0b")
        self.lbl_cam = self._kpi_cell(kpi_grid, 2, 0, "相机健康状态", "等待引擎就绪", "#94a3b8")
        self.lbl_emp_cnt = self._kpi_cell(kpi_grid, 2, 1, "1:N 员工底库", "-- 人", "#38bdf8")
        right_col.addWidget(kpi_card)

        det_card = QFrame()
        det_card.setObjectName("Card")
        det_l = QVBoxLayout(det_card)
        det_title = QLabel("实时检测状态面板（人 · 交通灯 · 工业塔灯）")
        det_title.setStyleSheet("font-weight:bold; color:#38bdf8;")
        det_l.addWidget(det_title)
        self.lbl_live_summary = QLabel("后台正在加载模型权重，请稍候...")
        self.lbl_live_summary.setWordWrap(True)
        self.lbl_live_summary.setStyleSheet("font-family: Consolas, 'Microsoft YaHei'; font-size: 12px; color: #e2e8f0;")
        det_l.addWidget(self.lbl_live_summary)
        right_col.addWidget(det_card)

        log_card = QFrame()
        log_card.setObjectName("Card")
        log_l = QVBoxLayout(log_card)
        log_title = QLabel("工业级状态跳变与告警事件日志（SQLite 持久化）")
        log_title.setStyleSheet("font-weight:bold; color:#38bdf8;")
        log_l.addWidget(log_title)

        self.tbl_events = QTableWidget(0, 3)
        self.tbl_events.setHorizontalHeaderLabels(["时间", "类别", "事件详情"])
        self.tbl_events.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_events.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_events.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.tbl_events.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        log_l.addWidget(self.tbl_events)
        right_col.addWidget(log_card, 3)

        body.addLayout(right_col, 3)
        main_layout.addLayout(body)

    def _set_controls_enabled(self, enabled: bool) -> None:
        for w in (self.cmb_source, self.cmb_mode, self.btn_pause, self.btn_snap, self.btn_enroll, self.btn_eval):
            w.setEnabled(enabled)

    def _attach_system(self, sys_obj) -> None:
        self.system = sys_obj
        self.lbl_dev.setText(f"OV-{self.system.device}")
        self.lbl_emp_cnt.setText(f"{self.system.face_pipeline.gallery.count_employees()} 人")
        self._set_controls_enabled(True)
        self.worker = InferenceWorker(self.system)
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.start()

    def _on_engine_ready(self, sys_obj) -> None:
        self._attach_system(sys_obj)

    def _on_engine_failed(self, tb: str) -> None:
        self.video_label.setText(f"❌ 视觉引擎初始化失败，请查看错误详情：\n{tb[-600:]}")
        QMessageBox.critical(self, "引擎初始化失败", tb[-1200:])

    def _kpi_cell(self, grid: QGridLayout, r: int, c: int, title: str, init_val: str, color: str) -> QLabel:
        box = QVBoxLayout()
        t = QLabel(title)
        t.setStyleSheet("color:#94a3b8; font-size:11px;")
        v = QLabel(init_val)
        v.setStyleSheet(f"color:{color}; font-size:15px; font-weight:bold;")
        box.addWidget(t)
        box.addWidget(v)
        grid.addLayout(box, r, c)
        return v

    def _on_source_changed(self, idx: int) -> None:
        if self.system is None:
            return
        if idx == 0:
            self.system.switch_source("sim://demo")
        elif idx == 1:
            self.system.switch_source("0")
        elif idx == 2:
            path, _ = QFileDialog.getOpenFileName(
                self, "选择测试视频或图片", str(PROJECT_ROOT / "03_data"),
                "Media (*.mp4 *.avi *.mkv *.mov *.jpg *.jpeg *.png)"
            )
            if path:
                self.system.switch_source(path)
            else:
                self.cmb_source.blockSignals(True)
                self.cmb_source.setCurrentIndex(0)
                self.cmb_source.blockSignals(False)
        elif idx == 3:
            url, ok = QInputDialog.getText(self, "输入 RTSP 流地址", "RTSP URL:", text="rtsp://127.0.0.1:8554/live")
            if ok and url.strip():
                self.system.switch_source(url.strip())

    def _on_mode_changed(self, idx: int) -> None:
        if self.system is None:
            return
        modes = ["all", "traffic_light", "industrial_stack", "face_only"]
        if 0 <= idx < len(modes):
            self.system.set_mode(modes[idx])

    def _on_toggle_pause(self) -> None:
        if self.worker is None:
            return
        self.worker.paused = not self.worker.paused
        self.btn_pause.setText("▶ 继续" if self.worker.paused else "⏸ 暂停")

    def _on_snapshot(self) -> None:
        if self.system is None or self.system._latest_frame_annotated is None:
            return
        out_dir = PROJECT_ROOT / "03_data" / "samples"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"snap_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(str(out_file), self.system._latest_frame_annotated)
        QMessageBox.information(self, "抓拍成功", f"已保存当前标注画面至：\n{out_file}")

    def _on_open_enroll(self) -> None:
        if self.system is None:
            return
        from enroll_dialog import EmployeeEnrollDialog

        dlg = EmployeeEnrollDialog(self.system, self)
        dlg.exec()
        self.lbl_emp_cnt.setText(f"{self.system.face_pipeline.gallery.count_employees()} 人")

    def _on_export_eval(self) -> None:
        if self._eval_worker and self._eval_worker.isRunning():
            return
        self.btn_eval.setEnabled(False)
        self.btn_eval.setText("⏳ 正在压测并生成 300DPI 论文图表...")
        self._eval_worker = EvalExportWorker()
        self._eval_worker.finished_report.connect(self._on_eval_done)
        self._eval_worker.failed.connect(self._on_eval_fail)
        self._eval_worker.start()

    def _on_eval_done(self, summary: dict) -> None:
        self.btn_eval.setEnabled(True)
        self.btn_eval.setText("📊 导出论文 300DPI 评测图表")
        QMessageBox.information(
            self,
            "论文评测图表导出完成",
            f"已生成 3 张 300-DPI 高清论文图表与 CSV/JSON 报表！\n\n输出目录：\n{summary['output_dir']}",
        )

    def _on_eval_fail(self, err: str) -> None:
        self.btn_eval.setEnabled(True)
        self.btn_eval.setText("📊 导出论文 300DPI 评测图表")
        QMessageBox.critical(self, "导出失败", err[-1000:])

    def _on_frame_ready(self, annotated_bgr: Optional[np.ndarray], result: PipelineResult) -> None:
        if annotated_bgr is not None:
            rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            pix = QPixmap.fromImage(qimg).scaled(
                max(100, self.video_label.width() - 4),
                max(100, self.video_label.height() - 4),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            self.video_label.setPixmap(pix)

        tel = result.telemetry
        self.lbl_fps.setText(f"{tel.fps:.1f} FPS")
        self.lbl_lat.setText(f"{tel.total_ms:.1f} ms (F:{tel.face_ms:.0f}/S:{tel.signal_ms:.0f})")
        self.lbl_sys.setText(f"{tel.cpu_percent:.0f}% / {tel.ram_percent:.0f}%")
        if result.camera_health.ok:
            self.lbl_cam.setText("正常 (OK)")
            self.lbl_cam.setStyleSheet("color:#22c55e; font-size:14px; font-weight:bold;")
        else:
            self.lbl_cam.setText(f"异常:{result.camera_health.code}")
            self.lbl_cam.setStyleSheet("color:#ef4444; font-size:14px; font-weight:bold;")

        lines = []
        if result.faces:
            for f in result.faces[:4]:
                if f.status == "KNOWN":
                    lines.append(f"👤 [员工] {f.employee_name}({f.employee_id}) sim={f.similarity:.3f} {'(缓存)' if f.from_cache else ''}")
                else:
                    lines.append(f"👤 [Track#{f.track_id}] {f.status} ({f.quality_reason}) sim={f.similarity:.3f}")
        else:
            lines.append("👤 人脸通道：当前画面无目标")

        if result.traffic_lights:
            for tl in result.traffic_lights[:3]:
                lines.append(f"🚦 交通灯#{tl.track_id}: {tl.confirmed_state} (raw={tl.raw_state}, conf={tl.cls_score:.2f})")
        else:
            lines.append("🚦 交通信号灯：未检出或已关闭")

        ch_labels = {}
        if result.stack_lights:
            st = result.stack_lights[0]
            lines.append(f"🏭 塔灯[{st.machine_id}]: {st.summary_label}")
            for cname, ch in st.channels.items():
                if ch.state == "STEADY_ON":
                    ch_labels[cname] = "常亮 ON"
                elif ch.state == "BLINK_SLOW":
                    ch_labels[cname] = f"慢闪 {ch.blink_hz:.1f}Hz"
                elif ch.state == "BLINK_FAST":
                    ch_labels[cname] = f"快闪 {ch.blink_hz:.1f}Hz"
                elif ch.state == "UNKNOWN":
                    ch_labels[cname] = "UNKNOWN(遮挡)"
                else:
                    ch_labels[cname] = "灭 OFF"
        else:
            lines.append("🏭 工业三色塔灯：未启用")

        self.lbl_live_summary.setText("\n".join(lines))
        self.timeline_widget.update_data(result.timeline_snapshot, ch_labels)

        now = time.monotonic()
        if self.system is not None and (now - self._last_event_refresh >= 1.0):
            self._last_event_refresh = now
            evs = self.system.events.recent_events(limit=25)
            self.tbl_events.setRowCount(len(evs))
            for r, ev in enumerate(evs):
                self.tbl_events.setItem(r, 0, QTableWidgetItem(ev["time"].split(" ")[-1]))
                self.tbl_events.setItem(r, 1, QTableWidgetItem(ev["category"]))
                self.tbl_events.setItem(r, 2, QTableWidgetItem(ev["summary"]))

    def closeEvent(self, event) -> None:
        if self._init_worker and self._init_worker.isRunning():
            self._init_worker.wait(5000)
        if self.worker:
            self.worker.stop()
        if self.system:
            self.system.stop()
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)
    win = IndustrialVisionWindow()
    win.show()
    win.raise_()
    win.activateWindow()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
