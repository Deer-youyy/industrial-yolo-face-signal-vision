"""1:N Employee Face Registration & Gallery Management Dialog (PySide6)."""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from vision_core.pipeline import VisionSystem


class EmployeeEnrollDialog(QDialog):
    """Enroll new employees from live camera snapshots or photos + manage existing 1:N gallery."""

    def __init__(self, system: VisionSystem, parent=None):
        super().__init__(parent)
        self.system = system
        self._captured_images: List[np.ndarray] = []

        self.setWindowTitle("员工 1:N 人脸特征库管理与入库质检")
        self.resize(820, 560)
        self._build_ui()
        self._refresh_table()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)

        # Left panel: enrollment form + preview
        left = QVBoxLayout()
        title_l = QLabel("新增员工注册（自动执行 SCRFD 5点对齐 + 四维质量门控 + 防重检）")
        title_l.setStyleSheet("font-weight: bold; color: #38bdf8; font-size: 13px;")
        left.addWidget(title_l)

        form = QFormLayout()
        self.ed_id = QLineEdit()
        self.ed_id.setPlaceholderText("例如: EMP001")
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("例如: 张三")
        self.ed_dept = QLineEdit("智能制造车间")
        self.chk_strict = QCheckBox("开启严格入库质量门控（推荐，自动拦截模糊/侧脸）")
        self.chk_strict.setChecked(True)
        form.addRow("员工工号*:", self.ed_id)
        form.addRow("员工姓名*:", self.ed_name)
        form.addRow("所属部门:", self.ed_dept)
        form.addRow("", self.chk_strict)
        left.addLayout(form)

        # Preview box
        self.lbl_preview = QLabel("尚未采集/选择照片\n建议采集 1~5 张正脸/微侧脸照片")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(300, 220)
        self.lbl_preview.setStyleSheet("background:#0f172a; border:1px solid #334155; border-radius:6px; color:#94a3b8;")
        left.addWidget(self.lbl_preview)

        self.lbl_count = QLabel("待入库样张数: 0")
        left.addWidget(self.lbl_count)

        btn_row1 = QHBoxLayout()
        btn_snap = QPushButton("📷 从当前实时画面抓拍1张")
        btn_snap.clicked.connect(self._on_capture_live)
        btn_files = QPushButton("📂 选择本地照片(可多选)")
        btn_files.clicked.connect(self._on_pick_files)
        btn_clear = QPushButton("清空样张")
        btn_clear.clicked.connect(self._on_clear_samples)
        btn_row1.addWidget(btn_snap)
        btn_row1.addWidget(btn_files)
        btn_row1.addWidget(btn_clear)
        left.addLayout(btn_row1)

        btn_enroll = QPushButton("✅ 质检并写入 1:N 员工特征底库")
        btn_enroll.setStyleSheet("background:#16a34a; color:white; font-weight:bold; padding:9px; border-radius:5px;")
        btn_enroll.clicked.connect(self._on_enroll)
        left.addWidget(btn_enroll)
        left.addStretch()

        # Right panel: enrolled employees table
        right = QVBoxLayout()
        title_r = QLabel("已入库员工底库列表（实时热更新，无需重启）")
        title_r.setStyleSheet("font-weight: bold; color: #38bdf8; font-size: 13px;")
        right.addWidget(title_r)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["工号", "姓名", "部门", "模板数", "入库时间"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        right.addWidget(self.table)

        r_btns = QHBoxLayout()
        btn_del = QPushButton("🗑 删除选中员工")
        btn_del.setStyleSheet("background:#dc2626; color:white; padding:6px 12px; border-radius:4px;")
        btn_del.clicked.connect(self._on_delete)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.accept)
        r_btns.addWidget(btn_del)
        r_btns.addStretch()
        r_btns.addWidget(btn_close)
        right.addLayout(r_btns)

        root.addLayout(left, 5)
        root.addLayout(right, 6)

    def _show_preview(self, img_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.lbl_preview.width() - 8,
            self.lbl_preview.height() - 8,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl_preview.setPixmap(pix)

    def _on_capture_live(self) -> None:
        frame = self.system.get_latest_raw_frame()
        if frame is None:
            QMessageBox.warning(self, "提示", "当前未获取到实时视频画面，请先打开摄像头或视频。")
            return
        self._captured_images.append(frame)
        self._show_preview(frame)
        self.lbl_count.setText(f"待入库样张数: {len(self._captured_images)}")

    def _on_pick_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择员工正脸照片", "", "Images (*.jpg *.jpeg *.png *.bmp *.webp)"
        )
        if not paths:
            return
        added = 0
        for p in paths:
            # Handle Chinese file paths safely on Windows via np.fromfile + cv2.imdecode
            buf = np.fromfile(p, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is not None:
                self._captured_images.append(img)
                added += 1
        if added > 0:
            self._show_preview(self._captured_images[-1])
            self.lbl_count.setText(f"待入库样张数: {len(self._captured_images)}")

    def _on_clear_samples(self) -> None:
        self._captured_images.clear()
        self.lbl_preview.setPixmap(QPixmap())
        self.lbl_preview.setText("已清空待入库样张")
        self.lbl_count.setText("待入库样张数: 0")

    def _on_enroll(self) -> None:
        emp_id = self.ed_id.text().strip()
        name = self.ed_name.text().strip()
        dept = self.ed_dept.text().strip()
        if not emp_id or not name:
            QMessageBox.warning(self, "参数缺失", "请填写员工工号和姓名。")
            return
        if not self._captured_images:
            QMessageBox.warning(self, "缺少照片", "请先从实时画面抓拍或选择本地员工照片。")
            return

        ok, msg = self.system.face_pipeline.enroll_from_images(
            employee_id=emp_id,
            name=name,
            department=dept,
            images_bgr=self._captured_images,
            strict_quality=self.chk_strict.isChecked(),
        )
        if ok:
            QMessageBox.information(self, "入库成功", msg)
            self._on_clear_samples()
            self.ed_id.clear()
            self.ed_name.clear()
            self._refresh_table()
        else:
            QMessageBox.warning(self, "入库质检拦截", msg)

    def _refresh_table(self) -> None:
        recs = self.system.face_pipeline.gallery.list_employees()
        self.table.setRowCount(len(recs))
        for r, rec in enumerate(recs):
            self.table.setItem(r, 0, QTableWidgetItem(rec.employee_id))
            self.table.setItem(r, 1, QTableWidgetItem(rec.name))
            self.table.setItem(r, 2, QTableWidgetItem(rec.department))
            self.table.setItem(r, 3, QTableWidgetItem(str(rec.template_count)))
            self.table.setItem(r, 4, QTableWidgetItem(rec.enrolled_at))

    def _on_delete(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            QMessageBox.information(self, "提示", "请先在右侧表格选中要删除的员工。")
            return
        emp_id = self.table.item(row, 0).text()
        emp_name = self.table.item(row, 1).text()
        ans = QMessageBox.question(
            self, "确认删除", f"确定从 1:N 特征底库删除 [{emp_id} {emp_name}] 吗？"
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.system.face_pipeline.gallery.delete_employee(emp_id)
            self._refresh_table()
