"""
Industrial 1:N Employee Face Gallery (SQLite + In-Memory Vector Matrix).
Features:
  - Multi-template enrollment per employee (3~5 poses/lighting recommended)
  - Thread-safe live hot-reload without restarting inference
  - Duplicate identity guard (prevents enrolling the same person under two employee IDs)
  - Open-set dual-threshold (tau_high, tau_low) + Top1-Top2 margin rejection
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class EmployeeRecord:
    employee_id: str
    name: str
    department: str
    template_count: int
    enrolled_at: str


@dataclass
class SearchMatch:
    status: str                  # "KNOWN" | "UNKNOWN" | "PENDING"
    employee_id: Optional[str]
    name: Optional[str]
    department: Optional[str]
    similarity: float
    second_similarity: float
    margin: float


class EmployeeGallery:
    """Thread-safe local 1:N employee embedding store with sub-millisecond matrix search."""

    def __init__(
        self,
        db_path: Path,
        tau_high: float = 0.45,
        tau_low: float = 0.30,
        top2_margin: float = 0.05,
        duplicate_threshold: float = 0.62,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.tau_high = float(tau_high)
        self.tau_low = float(tau_low)
        self.top2_margin = float(top2_margin)
        self.duplicate_threshold = float(duplicate_threshold)

        self._lock = threading.RLock()
        self._matrix: np.ndarray = np.zeros((0, 512), dtype=np.float32)
        self._emp_ids: List[str] = []
        self._emp_meta: Dict[str, Tuple[str, str, str]] = {}  # emp_id -> (name, dept, enrolled_at)

        self._init_db()
        self.reload()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS employees (
                    employee_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    department TEXT NOT NULL DEFAULT '生产部',
                    enrolled_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS templates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    thumb_jpg BLOB,
                    quality_score REAL NOT NULL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (employee_id) REFERENCES employees(employee_id) ON DELETE CASCADE
                )
                """
            )
            conn.commit()

    def reload(self) -> None:
        with self._lock:
            with self._connect() as conn:
                emp_rows = conn.execute(
                    "SELECT employee_id, name, department, enrolled_at FROM employees ORDER BY employee_id"
                ).fetchall()
                tpl_rows = conn.execute(
                    "SELECT employee_id, embedding FROM templates"
                ).fetchall()

            self._emp_meta = {r[0]: (r[1], r[2], r[3]) for r in emp_rows}
            vecs: List[np.ndarray] = []
            ids: List[str] = []
            for emp_id, blob in tpl_rows:
                if emp_id not in self._emp_meta:
                    continue
                v = np.frombuffer(blob, dtype=np.float32).copy()
                if v.shape == (512,):
                    n = float(np.linalg.norm(v))
                    if n > 1e-6:
                        vecs.append(v / n)
                        ids.append(emp_id)

            self._matrix = np.stack(vecs, axis=0).astype(np.float32) if vecs else np.zeros((0, 512), dtype=np.float32)
            self._emp_ids = ids

    def list_employees(self) -> List[EmployeeRecord]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT e.employee_id, e.name, e.department, COUNT(t.id), e.enrolled_at
                    FROM employees e
                    LEFT JOIN templates t ON e.employee_id = t.employee_id
                    GROUP BY e.employee_id
                    ORDER BY e.enrolled_at DESC
                    """
                ).fetchall()
            return [EmployeeRecord(r[0], r[1], r[2], int(r[3]), r[4]) for r in rows]

    def count_employees(self) -> int:
        with self._lock:
            return len(self._emp_meta)

    def get_thumbnail(self, employee_id: str) -> Optional[bytes]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT thumb_jpg FROM templates WHERE employee_id = ? AND thumb_jpg IS NOT NULL ORDER BY id DESC LIMIT 1",
                (employee_id,),
            ).fetchone()
        return bytes(row[0]) if row and row[0] else None

    def enroll(
        self,
        employee_id: str,
        name: str,
        department: str,
        embeddings: List[np.ndarray],
        aligned_thumbs: Optional[List[np.ndarray]] = None,
        quality_scores: Optional[List[float]] = None,
        allow_append: bool = True,
        check_duplicate: bool = True,
    ) -> Tuple[bool, str]:
        """Enroll or append validated 512-d face templates for an employee."""
        employee_id = employee_id.strip()
        name = name.strip()
        department = (department or "未分配").strip()
        if not employee_id or not name:
            return False, "工号和姓名不能为空"
        if not embeddings:
            return False, "至少需要 1 张有效合格的人脸模板"

        norm_vecs: List[np.ndarray] = []
        for e in embeddings:
            v = np.asarray(e, dtype=np.float32).reshape(-1)
            if v.shape != (512,):
                return False, f"特征维度异常：{v.shape}"
            v = v / (float(np.linalg.norm(v)) + 1e-12)
            norm_vecs.append(v)

        with self._lock:
            # Duplicate Identity Guard: block accidental duplicate registration under a different ID
            if check_duplicate and len(self._matrix) > 0:
                mean_vec = np.mean(np.stack(norm_vecs, axis=0), axis=0)
                mean_vec /= float(np.linalg.norm(mean_vec)) + 1e-12
                match = self.search(mean_vec)
                if (
                    match.employee_id is not None
                    and match.employee_id != employee_id
                    and match.similarity >= self.duplicate_threshold
                ):
                    return (
                        False,
                        f"防重检拦截：该人脸与已有员工 [{match.employee_id} {match.name}] "
                        f"高度相似 (sim={match.similarity:.3f})，禁止重复注册不同工号",
                    )

            now_str = time.strftime("%Y-%m-%d %H:%M:%S")
            with self._connect() as conn:
                exists = conn.execute(
                    "SELECT 1 FROM employees WHERE employee_id = ?", (employee_id,)
                ).fetchone()
                if exists and not allow_append:
                    return False, f"工号 {employee_id} 已存在"
                conn.execute(
                    """
                    INSERT INTO employees (employee_id, name, department, enrolled_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(employee_id) DO UPDATE SET name=excluded.name, department=excluded.department
                    """,
                    (employee_id, name, department, now_str),
                )
                for idx, vec in enumerate(norm_vecs):
                    jpg_bytes = None
                    if aligned_thumbs and idx < len(aligned_thumbs) and aligned_thumbs[idx] is not None:
                        ok, buf = cv2.imencode(".jpg", aligned_thumbs[idx], [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                        if ok:
                            jpg_bytes = buf.tobytes()
                    q_score = float(quality_scores[idx]) if (quality_scores and idx < len(quality_scores)) else 1.0
                    conn.execute(
                        "INSERT INTO templates (employee_id, embedding, thumb_jpg, quality_score, created_at) VALUES (?, ?, ?, ?, ?)",
                        (employee_id, vec.astype(np.float32).tobytes(), jpg_bytes, q_score, now_str),
                    )
                conn.commit()

            self.reload()
        return True, f"成功入库 [{employee_id} {name}]，新增 {len(norm_vecs)} 组特征模板"

    def delete_employee(self, employee_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM employees WHERE employee_id = ?", (employee_id,))
                conn.commit()
                deleted = cur.rowcount > 0
            if deleted:
                self.reload()
            return deleted

    def search(self, query_embedding: np.ndarray) -> SearchMatch:
        """
        1:N Cosine Similarity Retrieval with:
          - Per-employee max pooling across multi-templates
          - Dual thresholds (tau_high / tau_low)
          - Top1-Top2 margin check (open-set rejection)
        """
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q = q / (float(np.linalg.norm(q)) + 1e-12)

        with self._lock:
            if len(self._matrix) == 0:
                return SearchMatch("UNKNOWN", None, None, None, 0.0, 0.0, 0.0)

            sims = self._matrix @ q  # (M,)
            # Aggregate max similarity per distinct employee_id
            per_emp: Dict[str, float] = {}
            for emp_id, s in zip(self._emp_ids, sims):
                sf = float(s)
                if emp_id not in per_emp or sf > per_emp[emp_id]:
                    per_emp[emp_id] = sf

            ranked = sorted(per_emp.items(), key=lambda kv: kv[1], reverse=True)
            top1_id, s1 = ranked[0]
            s2 = ranked[1][1] if len(ranked) >= 2 else 0.0
            margin = s1 - s2
            name, dept, _ = self._emp_meta[top1_id]

            if s1 >= self.tau_high and (len(ranked) == 1 or margin >= self.top2_margin):
                return SearchMatch("KNOWN", top1_id, name, dept, round(s1, 4), round(s2, 4), round(margin, 4))
            if s1 < self.tau_low:
                return SearchMatch("UNKNOWN", None, None, None, round(s1, 4), round(s2, 4), round(margin, 4))
            return SearchMatch("PENDING", top1_id, name, dept, round(s1, 4), round(s2, 4), round(margin, 4))
