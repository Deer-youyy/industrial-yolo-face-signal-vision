"""
Master Industrial Vision System Orchestrator.
Shared directly by BOTH PySide6 Desktop Workstation (06_desktop_pyside6)
and FastAPI Web Local Console (07_web_fastapi) — zero duplicated logic!

Includes:
  - Decoupled FrameGrabber + Camera Health Monitoring
  - Dual-branch Face (1:N) + Signal Light (Traffic & Industrial Stack) execution
  - SQLite Event Logger & Disk-Quota Hard-Example Recorder (prevents disk overflow!)
  - Chinese-safe HUD overlay renderer (Pillow + Windows msyh/simhei fallback)
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont

from vision_core.config import PROJECT_ROOT, load_all_configs, resolve_path, select_best_device
from vision_core.face import FacePipeline
from vision_core.ingest import FrameGrabber
from vision_core.signal_light import SignalLightPipeline
from vision_core.types import CameraHealth, FrameTelemetry, PipelineResult

_FONT_CACHE: Dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _get_cn_font(size: int = 18):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                f = ImageFont.truetype(fp, size)
                _FONT_CACHE[size] = f
                return f
            except Exception:
                continue
    f = ImageFont.load_default()
    _FONT_CACHE[size] = f
    return f


def draw_overlay(frame_bgr: np.ndarray, result: PipelineResult) -> np.ndarray:
    """Render industrial-grade HUD boxes & crisp Chinese labels on a BGR frame."""
    canvas = frame_bgr.copy()

    # 1. Draw geometric boxes & landmarks quickly with OpenCV
    text_items: List[Tuple[int, int, str, Tuple[int, int, int]]] = []

    for f in result.faces:
        x1, y1, x2, y2 = f.bbox
        if f.status == "KNOWN":
            bgr = (50, 220, 80)
            rgb = (50, 230, 90)
            lbl = f"ID:{f.track_id} {f.employee_name}({f.employee_id}) {f.similarity:.2f}"
        elif f.status == "UNKNOWN":
            bgr = (40, 60, 245)
            rgb = (255, 80, 70)
            lbl = f"ID:{f.track_id} 陌生人 ({f.similarity:.2f})"
        elif f.status == "SPOOF":
            bgr = (20, 20, 220)
            rgb = (255, 40, 40)
            lbl = f"ID:{f.track_id} 疑似翻拍攻击!"
        elif f.status == "LOW_QUALITY":
            bgr = (140, 140, 150)
            rgb = (200, 205, 215)
            lbl = f"ID:{f.track_id} 低质跳过({f.quality_reason})"
        else:
            bgr = (0, 200, 255)
            rgb = (255, 210, 40)
            lbl = f"ID:{f.track_id} 复判中..."

        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, 2)
        for lx, ly in f.landmarks:
            cv2.circle(canvas, (int(lx), int(ly)), 2, (255, 220, 0), -1)
        text_items.append((x1, max(4, y1 - 26), lbl, rgb))

    # Traffic lights
    tl_color_map = {
        "RED": ((40, 40, 255), (255, 75, 75)),
        "LEFT_RED": ((40, 40, 255), (255, 75, 75)),
        "YELLOW": ((0, 215, 255), (255, 220, 40)),
        "GREEN": ((60, 235, 60), (70, 240, 80)),
        "LEFT_GREEN": ((60, 235, 60), (70, 240, 80)),
        "OFF": ((150, 150, 150), (190, 190, 190)),
        "UNKNOWN": ((0, 140, 255), (255, 165, 40)),
    }
    for tl in result.traffic_lights:
        x1, y1, x2, y2 = tl.bbox
        bgr, rgb = tl_color_map.get(tl.confirmed_state, ((200, 200, 200), (220, 220, 220)))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, 2)
        halo_mark = "★光晕核验" if tl.halo_verified else ""
        lbl = f"交通灯#{tl.track_id} {tl.confirmed_state} ({tl.cls_score:.2f}) {halo_mark}"
        text_items.append((max(4, x1 - 40), max(4, y1 - 26), lbl, rgb))

    # Industrial stack lights
    for st in result.stack_lights:
        x1, y1, x2, y2 = st.bbox
        if st.occluded or "UNKNOWN" in st.summary_label:
            bgr, rgb = (0, 140, 255), (255, 165, 50)
        elif "RED:" in st.summary_label:
            bgr, rgb = (40, 40, 255), (255, 80, 80)
        elif "YELLOW:" in st.summary_label:
            bgr, rgb = (0, 215, 255), (255, 220, 50)
        elif "GREEN:" in st.summary_label:
            bgr, rgb = (60, 235, 80), (80, 240, 100)
        else:
            bgr, rgb = (160, 160, 165), (200, 200, 205)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, 2)
        text_items.append((x1, max(4, y1 - 28), f"[{st.machine_id}] {st.summary_label}", rgb))

    # Camera health banner if degraded
    if not result.camera_health.ok:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 44), (20, 20, 180), -1)
        text_items.append((16, 10, f"⚠ 相机异常告警: {result.camera_health.code} - {result.camera_health.message}", (255, 255, 255)))

    # 2. Fast patch-only Pillow Chinese text rendering (avoids 1280x720 full-frame RGB copy -> 10x faster!)
    if text_items:
        font = _get_cn_font(17)
        ch_h, ch_w = canvas.shape[:2]
        dummy = Image.new("RGB", (4, 4))
        d_meas = ImageDraw.Draw(dummy)
        pad = 3
        for tx, ty, txt, rgb in text_items:
            bx0, by0, bx1, by1 = d_meas.textbbox((0, 0), txt, font=font)
            tw = max(4, (bx1 - bx0) + pad * 2)
            th = max(4, (by1 - by0) + pad * 2)
            patch = Image.new("RGB", (tw, th), (18, 22, 28))
            ImageDraw.Draw(patch).text((pad - bx0, pad - by0), txt, font=font, fill=rgb)
            bgr_patch = cv2.cvtColor(np.asarray(patch), cv2.COLOR_RGB2BGR)
            px1 = max(0, min(ch_w - 1, tx))
            py1 = max(0, min(ch_h - 1, ty))
            px2 = min(ch_w, px1 + tw)
            py2 = min(ch_h, py1 + th)
            if px2 > px1 and py2 > py1:
                canvas[py1:py2, px1:px2] = bgr_patch[: py2 - py1, : px2 - px1]

    return canvas


class EventStore:
    """SQLite industrial event logger + disk-quota hard-example saver."""

    def __init__(self, db_path: Path, hard_dir: Path, max_mb: float = 2048.0):
        self.db_path = Path(db_path)
        self.hard_dir = Path(hard_dir)
        self.max_bytes = int(max_mb * 1024 * 1024)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.hard_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last_event_ts: Dict[str, float] = {}
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_str TEXT NOT NULL,
                    category TEXT NOT NULL,
                    level TEXT NOT NULL,
                    summary TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_event(self, category: str, level: str, summary: str, dedup_key: Optional[str] = None, cooldown_s: float = 2.5) -> None:
        now = time.monotonic()
        with self._lock:
            if dedup_key:
                prev = self._last_event_ts.get(dedup_key, 0.0)
                if (now - prev) < cooldown_s:
                    return
                self._last_event_ts[dedup_key] = now
            ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                conn.execute(
                    "INSERT INTO events (ts_str, category, level, summary) VALUES (?, ?, ?, ?)",
                    (ts_str, category, level, summary),
                )
                conn.commit()

    def recent_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                rows = conn.execute(
                    "SELECT id, ts_str, category, level, summary FROM events ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [{"id": r[0], "time": r[1], "category": r[2], "level": r[3], "summary": r[4]} for r in rows]

    def save_hard_example(self, frame_bgr: np.ndarray, tag: str) -> Optional[Path]:
        """Save hard example with strict rolling disk quota to guarantee zero disk-full crashes."""
        with self._lock:
            files = sorted(self.hard_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
            total_size = sum(p.stat().st_size for p in files)
            while total_size > int(self.max_bytes * 0.85) and files:
                victim = files.pop(0)
                total_size -= victim.stat().st_size
                try:
                    victim.unlink()
                except OSError:
                    pass
            fname = f"{time.strftime('%Y%m%d_%H%M%S')}_{tag}.jpg"
            out_path = self.hard_dir / fname
            cv2.imwrite(str(out_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            return out_path


class VisionSystem:
    """Unified industrial runtime engine powering both PySide6 Desktop & FastAPI Web."""

    def __init__(self, project_root: Path = PROJECT_ROOT):
        self.project_root = Path(project_root)
        self.configs = load_all_configs(self.project_root)
        sys_cfg = self.configs["system"]
        ing_cfg = sys_cfg.get("ingest", {})
        sto_cfg = sys_cfg.get("storage", {})

        self.device = select_best_device(sys_cfg.get("runtime", {}).get("default_device", "GPU"))
        self.run_mode = "all"  # "all" | "traffic_light" | "industrial_stack" | "face_only"

        self.face_pipeline = FacePipeline(self.configs["face"], self.project_root)
        self.signal_pipeline = SignalLightPipeline(self.configs["signal"], self.project_root)

        self.grabber = FrameGrabber(
            source=str(ing_cfg.get("default_source", "sim://demo")),
            target_size=(int(ing_cfg.get("target_width", 1280)), int(ing_cfg.get("target_height", 720))),
            reconnect_backoff=ing_cfg.get("reconnect_backoff_s", [1.0, 2.0, 5.0, 10.0]),
        )
        self.events = EventStore(
            db_path=resolve_path(sto_cfg.get("event_db_path", "03_data/logs/vision_events.db"), self.project_root),
            hard_dir=resolve_path(sto_cfg.get("hard_examples_dir", "03_data/hard_examples"), self.project_root),
            max_mb=float(sto_cfg.get("hard_examples_max_mb", 2048)),
        )
        self.save_hard_examples = bool(sto_cfg.get("save_hard_examples", True))

        self._proc_lock = threading.Lock()
        self._frame_index = 0
        self._fps_times: Deque[float] = deque(maxlen=30)
        self._last_stack_summary: Dict[str, str] = {}
        self._last_tl_state: Dict[int, str] = {}
        self._last_hard_save_ts: float = 0.0
        self._latest_frame_raw: Optional[np.ndarray] = None
        self._latest_frame_annotated: Optional[np.ndarray] = None
        self._latest_result: Optional[PipelineResult] = None

    def start(self) -> None:
        self.grabber.start()
        self.events.log_event("SYSTEM", "INFO", f"系统启动 | OpenVINO设备={self.device} | 源={self.grabber.source}")

    def stop(self) -> None:
        self.grabber.stop()

    def set_mode(self, mode: str) -> None:
        """mode: 'all' | 'traffic_light' | 'industrial_stack' | 'face_only'"""
        with self._proc_lock:
            self.run_mode = mode
            self.face_pipeline.enabled = mode in ("all", "face_only")
            if mode == "all":
                self.signal_pipeline.mode = "both"
            elif mode in ("traffic_light", "industrial_stack"):
                self.signal_pipeline.mode = mode
            else:
                self.signal_pipeline.mode = "off"
            self.events.log_event("SYSTEM", "INFO", f"切换运行模式 -> {mode}")

    def switch_source(self, source: str) -> None:
        with self._proc_lock:
            self.face_pipeline.reset_tracks()
            self.signal_pipeline.reset_state()
            self.grabber.switch_source(source)
            self.events.log_event("CAMERA", "INFO", f"切换输入源 -> {source}")

    def get_latest_raw_frame(self) -> Optional[np.ndarray]:
        if self._latest_frame_raw is not None:
            return self._latest_frame_raw.copy()
        frame, _, _ = self.grabber.get_latest()
        return frame

    def step(self, external_frame: Optional[np.ndarray] = None, force_signal: bool = False) -> Tuple[Optional[np.ndarray], Optional[PipelineResult]]:
        """Run one complete closed-loop inference + FSM + telemetry + annotation cycle."""
        with self._proc_lock:
            t_start = time.perf_counter()
            if external_frame is not None:
                frame = external_frame
                ts = t_start
            else:
                frame, ts, _ = self.grabber.get_latest()

            if frame is None:
                health = CameraHealth(False, "OFFLINE", 0.0, 0.0, "等待视频流输入...")
                tel = FrameTelemetry(
                    timestamp=t_start,
                    frame_index=self._frame_index,
                    fps=0.0,
                    total_ms=0.0,
                    face_ms=0.0,
                    signal_ms=0.0,
                    cpu_percent=psutil.cpu_percent(interval=None),
                    ram_percent=psutil.virtual_memory().percent,
                    device=self.device,
                    mode=self.run_mode,
                    source=self.grabber.source,
                )
                return None, PipelineResult(telemetry=tel, camera_health=health)

            self._latest_frame_raw = frame
            self._frame_index += 1
            health = self.grabber.health_monitor.inspect(frame)
            alerts: List[str] = []

            faces = []
            traffic_lights = []
            stack_lights = []
            face_ms = 0.0
            signal_ms = 0.0

            if not health.ok:
                alerts.append(f"CAMERA_DEGRADED:{health.code}")
                self.events.log_event("CAMERA", "WARN", f"相机异常 {health.code}: {health.message}", dedup_key="cam_health", cooldown_s=5.0)
            else:
                if self.face_pipeline.enabled:
                    tf0 = time.perf_counter()
                    faces = self.face_pipeline.process(frame)
                    face_ms = (time.perf_counter() - tf0) * 1000.0

                if self.signal_pipeline.mode != "off":
                    ts0 = time.perf_counter()
                    traffic_lights, stack_lights = self.signal_pipeline.process(
                        frame, ts, source_hint=self.grabber.source, force_step=force_signal
                    )
                    signal_ms = (time.perf_counter() - ts0) * 1000.0

            # Record industrial state transitions & security events
            for f in faces:
                if f.status == "KNOWN" and not f.from_cache:
                    self.events.log_event(
                        "FACE", "INFO",
                        f"员工核验通过: {f.employee_name}({f.employee_id}) sim={f.similarity:.3f}",
                        dedup_key=f"face_{f.employee_id}", cooldown_s=4.0,
                    )
                elif f.status == "UNKNOWN":
                    alerts.append(f"UNKNOWN_FACE_T{f.track_id}")
                    self.events.log_event("FACE", "WARN", f"检测到未入库陌生人 Track#{f.track_id}", dedup_key=f"unk_{f.track_id}", cooldown_s=5.0)
                elif f.status == "SPOOF":
                    alerts.append(f"SPOOF_ALERT_T{f.track_id}")
                    self.events.log_event("SECURITY", "ALERT", f"拦截疑似翻拍攻击 Track#{f.track_id}", dedup_key=f"spoof_{f.track_id}", cooldown_s=3.0)

            for st in stack_lights:
                prev = self._last_stack_summary.get(st.machine_id)
                if prev != st.summary_label:
                    self._last_stack_summary[st.machine_id] = st.summary_label
                    lvl = "ALERT" if ("RED:" in st.summary_label or "UNKNOWN" in st.summary_label) else "INFO"
                    self.events.log_event("STACK_LIGHT", lvl, f"[{st.machine_id}] 状态切换 -> {st.summary_label}")
                    if st.occluded and self.save_hard_examples and (t_start - self._last_hard_save_ts) > 10.0:
                        self.events.save_hard_example(frame, f"stack_occluded_{st.machine_id}")
                        self._last_hard_save_ts = t_start
                if "RED:" in st.summary_label or "UNKNOWN" in st.summary_label:
                    alerts.append(f"{st.machine_id}:{st.summary_label}")

            for tl in traffic_lights:
                prev_tl = self._last_tl_state.get(tl.track_id)
                if prev_tl != tl.confirmed_state:
                    self._last_tl_state[tl.track_id] = tl.confirmed_state
                    self.events.log_event("TRAFFIC_LIGHT", "INFO", f"交通灯#{tl.track_id} -> {tl.confirmed_state} (conf={tl.cls_score:.2f})")

            total_ms = (time.perf_counter() - t_start) * 1000.0
            now = time.perf_counter()
            self._fps_times.append(now)
            fps = 0.0
            if len(self._fps_times) >= 2:
                span = self._fps_times[-1] - self._fps_times[0]
                if span > 1e-6:
                    fps = (len(self._fps_times) - 1) / span

            tel = FrameTelemetry(
                timestamp=ts,
                frame_index=self._frame_index,
                fps=round(fps, 1),
                total_ms=round(total_ms, 2),
                face_ms=round(face_ms, 2),
                signal_ms=round(signal_ms, 2),
                cpu_percent=round(psutil.cpu_percent(interval=None), 1),
                ram_percent=round(psutil.virtual_memory().percent, 1),
                device=self.device,
                mode=self.run_mode,
                source=self.grabber.source,
            )

            timeline = self.signal_pipeline.get_timeline_snapshot("MACHINE_01", now_ts=ts)
            result = PipelineResult(
                telemetry=tel,
                camera_health=health,
                faces=faces,
                traffic_lights=traffic_lights,
                stack_lights=stack_lights,
                timeline_snapshot=timeline,
                alerts=alerts,
            )
            annotated = draw_overlay(frame, result)
            self._latest_frame_annotated = annotated
            self._latest_result = result
            return annotated, result
