"""
Industrial Decoupled Video Ingestion Layer.
Features:
  - Dedicated background capture thread with drop-oldest single-slot buffer (zero queue lag!)
  - Exponential-backoff RTSP / camera auto-reconnect
  - Real-time FrameHealthMonitor (blackout / overexposure / lens occlusion / frozen stream)
  - Built-in Industrial Demo Simulator ("sim://demo") for zero-hardware full-cycle verification
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from vision_core.types import CameraHealth


class FrameHealthMonitor:
    """Detects camera blackout, glare saturation, lens occlusion, and frozen streams."""

    def __init__(
        self,
        min_luma: float = 12.0,
        max_luma: float = 248.0,
        min_blur_var: float = 8.0,
        frozen_frames: int = 60,
    ):
        self.min_luma = min_luma
        self.max_luma = max_luma
        self.min_blur_var = min_blur_var
        self.frozen_frames = frozen_frames
        self._prev_thumb: Optional[np.ndarray] = None
        self._same_count = 0

    def reset(self) -> None:
        self._prev_thumb = None
        self._same_count = 0

    def inspect(self, frame_bgr: Optional[np.ndarray]) -> CameraHealth:
        if frame_bgr is None or frame_bgr.size == 0:
            return CameraHealth(False, "OFFLINE", 0.0, 0.0, "视频源离线或无画面")

        small = cv2.resize(frame_bgr, (160, 90))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if mean_luma < self.min_luma:
            return CameraHealth(False, "BLACK_FRAME", mean_luma, blur_var, "画面过暗或镜头全黑遮挡")
        if mean_luma > self.max_luma:
            return CameraHealth(False, "OVEREXPOSED", mean_luma, blur_var, "画面严重过曝致盲")
        if blur_var < self.min_blur_var:
            return CameraHealth(False, "BLURRY_OCCLUDED", mean_luma, blur_var, "镜头失焦或近距离遮挡")

        if self._prev_thumb is not None:
            diff = float(np.mean(np.abs(gray.astype(np.float32) - self._prev_thumb)))
            if diff < 0.05:
                self._same_count += 1
            else:
                self._same_count = 0
        self._prev_thumb = gray.astype(np.float32)

        if self._same_count >= self.frozen_frames:
            return CameraHealth(False, "FROZEN", mean_luma, blur_var, "视频流冻结无变化")

        return CameraHealth(True, "OK", round(mean_luma, 1), round(blur_var, 1), "画面正常")


class IndustrialDemoGenerator:
    """
    Deterministic live industrial simulation source ("sim://demo").
    Cycles through real industrial conditions every 24 seconds:
      - Left: Machine #1 3-Tier Stack Light (Steady Green -> Slow Blink Yellow ->
              Multi-Lamp Red+Yellow -> Fast Blink Red + PWM glitch -> Hand Occlusion UNKNOWN)
      - Top-Right: Road/Factory Traffic Signal Light (Green -> Yellow -> Red with nighttime halo!)
      - Center: Moving industrial background grid + subtle realistic noise (prevents false frozen alert)
    """

    def __init__(self, width: int = 1280, height: int = 720, sample_face_path: Optional[Path] = None):
        self.width = width
        self.height = height
        self._t0 = time.perf_counter()
        self._sample_face: Optional[np.ndarray] = None
        if sample_face_path and sample_face_path.exists():
            img = cv2.imread(str(sample_face_path))
            if img is not None:
                self._sample_face = img

    def set_sample_face(self, img_bgr: Optional[np.ndarray]) -> None:
        self._sample_face = img_bgr.copy() if img_bgr is not None else None

    def next_frame(self) -> Tuple[np.ndarray, float]:
        ts = time.perf_counter()
        elapsed = ts - self._t0
        phase = elapsed % 24.0

        # Dark factory floor studio background with textured grid (realistic Laplacian texture)
        img = np.full((self.height, self.width, 3), (26, 30, 36), dtype=np.uint8)
        for x in range(0, self.width, 64):
            cv2.line(img, (x, 0), (x, self.height), (36, 42, 50), 1)
        for y in range(0, self.height, 64):
            cv2.line(img, (0, y), (self.width, y), (36, 42, 50), 1)

        # Subtle moving scanline bar so stream is live
        bar_x = int((elapsed * 120) % self.width)
        cv2.line(img, (bar_x, 0), (bar_x, self.height), (48, 56, 68), 2)

        # ---------------------------------------------------------------------
        # 1. Left: Industrial 3-Tier Stack Light at normalized ROI [0.06, 0.14, 0.18, 0.72]
        # ---------------------------------------------------------------------
        sx1, sy1 = int(0.06 * self.width), int(0.14 * self.height)
        sx2, sy2 = int(0.18 * self.width), int(0.72 * self.height)
        cx = (sx1 + sx2) // 2
        tier_h = (sy2 - sy1 - 24) // 3

        # Metal base & cap
        cv2.rectangle(img, (sx1 + 12, sy1 - 12), (sx2 - 12, sy1 + 10), (90, 95, 102), -1)
        cv2.rectangle(img, (sx1 + 12, sy2 - 10), (sx2 - 12, sy2 + 24), (75, 80, 88), -1)
        cv2.rectangle(img, (sx1 + 12, sy1), (sx2 - 12, sy2), (50, 54, 60), 2)

        # Determine industrial scenario phase
        occluded = False
        if phase < 5.0:
            # Phase 1: Normal production -> GREEN steady (with 1 brief 50ms PWM glitch at 2.5s)
            r_on, y_on = False, False
            g_on = not (2.50 <= phase <= 2.55)
            scenario_txt = "SIM: NORMAL (GREEN STEADY + PWM GLITCH TEST)"
        elif phase < 10.5:
            # Phase 2: Warning -> YELLOW slow blink 1.0 Hz
            r_on, g_on = False, False
            y_on = (phase % 1.0) < 0.50
            scenario_txt = "SIM: WARNING (YELLOW BLINK 1.0Hz)"
        elif phase < 15.5:
            # Phase 3: Multi-lamp simultaneous -> RED steady + YELLOW slow blink
            r_on = True
            y_on = (phase % 1.0) < 0.50
            g_on = False
            scenario_txt = "SIM: MULTI-LAMP (RED STEADY + YELLOW BLINK)"
        elif phase < 20.5:
            # Phase 4: Critical Alarm -> RED fast blink 2.5 Hz
            r_on = (phase % 0.40) < 0.20
            y_on, g_on = False, False
            scenario_txt = "SIM: CRITICAL ALARM (RED FAST BLINK 2.5Hz)"
        else:
            # Phase 5: Physical hand/object occlusion -> Fail-Safe UNKNOWN
            r_on, y_on, g_on = False, False, False
            occluded = True
            scenario_txt = "SIM: HAND OCCLUSION -> FAIL-SAFE UNKNOWN"

        tier_specs = [
            ("RED", r_on, (0, 0, 255), (25, 25, 58)),
            ("YELLOW", y_on, (0, 235, 255), (25, 55, 60)),
            ("GREEN", g_on, (0, 240, 40), (25, 58, 25)),
        ]
        for idx, (cname, is_on, bgr_on, bgr_off) in enumerate(tier_specs):
            ty1 = sy1 + 12 + idx * tier_h
            ty2 = ty1 + tier_h - 8
            if is_on:
                # Outer optical halo glow
                overlay = img.copy()
                cv2.ellipse(
                    overlay,
                    (cx, (ty1 + ty2) // 2),
                    (int((sx2 - sx1) * 0.72), int(tier_h * 0.65)),
                    0, 0, 360, bgr_on, -1,
                )
                cv2.addWeighted(overlay, 0.32, img, 0.68, 0, img)
                cv2.rectangle(img, (sx1 + 18, ty1), (sx2 - 18, ty2), bgr_on, -1)
                # Realistic bright center core (simulates slight LED overexposure)
                cv2.rectangle(img, (sx1 + 36, ty1 + 16), (sx2 - 36, ty2 - 16), (235, 245, 255), -1)
            else:
                cv2.rectangle(img, (sx1 + 18, ty1), (sx2 - 18, ty2), bgr_off, -1)
            cv2.rectangle(img, (sx1 + 18, ty1), (sx2 - 18, ty2), (120, 125, 130), 1)

        if occluded:
            # Draw opaque dark cover simulating worker/hand blocking stack light
            cv2.rectangle(img, (sx1 - 6, sy1 - 6), (sx2 + 6, sy2 + 6), (22, 24, 28), -1)
            cv2.putText(
                img, "OCCLUDED", (sx1 + 6, (sy1 + sy2) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 140, 150), 2, cv2.LINE_AA
            )

        # ---------------------------------------------------------------------
        # 2. Top-Right: Road/Factory Traffic Signal Light (cycles Green -> Yellow -> Red)
        # ---------------------------------------------------------------------
        tx1, ty1_tl = int(0.78 * self.width), int(0.10 * self.height)
        tw, th = 78, 198
        cv2.rectangle(img, (tx1, ty1_tl), (tx1 + tw, ty1_tl + th), (18, 20, 22), -1)
        cv2.rectangle(img, (tx1, ty1_tl), (tx1 + tw, ty1_tl + th), (110, 115, 120), 2)

        tl_cycle = elapsed % 12.0
        tl_active = 2 if tl_cycle < 5.0 else (1 if tl_cycle < 7.0 else 0)  # 0=RED,1=YELLOW,2=GREEN
        tl_colors = [((0, 0, 255), (20, 20, 42)), ((0, 220, 255), (20, 40, 44)), ((0, 245, 50), (20, 45, 22))]
        for idx, (c_on, c_off) in enumerate(tl_colors):
            ly = ty1_tl + 36 + idx * 62
            lx = tx1 + tw // 2
            if idx == tl_active:
                ov = img.copy()
                cv2.circle(ov, (lx, ly), 34, c_on, -1)
                cv2.addWeighted(ov, 0.35, img, 0.65, 0, img)
                cv2.circle(img, (lx, ly), 22, c_on, -1)
                cv2.circle(img, (lx, ly), 9, (245, 250, 255), -1)  # Bright LED center
            else:
                cv2.circle(img, (lx, ly), 22, c_off, -1)

        # ---------------------------------------------------------------------
        # 3. Optional embedded sample face in center for demoing face tracking
        # ---------------------------------------------------------------------
        if self._sample_face is not None:
            fh, fw = self._sample_face.shape[:2]
            scale = min(320.0 / max(1, fw), 360.0 / max(1, fh))
            nw, nh = int(fw * scale), int(fh * scale)
            resized = cv2.resize(self._sample_face, (nw, nh))
            ox = int(self.width * 0.48 - nw / 2 + 24 * math.sin(elapsed * 0.8))
            oy = int(self.height * 0.50 - nh / 2)
            ox = max(0, min(self.width - nw, ox))
            oy = max(0, min(self.height - nh, oy))
            img[oy : oy + nh, ox : ox + nw] = resized

        cv2.putText(
            img, scenario_txt, (24, self.height - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (190, 210, 230), 2, cv2.LINE_AA
        )
        return img, ts


class FrameGrabber:
    """
    Decoupled industrial capture worker.
    Always serves the LATEST frame (drop-oldest), preventing RTSP/camera buffer buildup.
    """

    def __init__(
        self,
        source: str = "sim://demo",
        target_size: Tuple[int, int] = (1280, 720),
        reconnect_backoff: Optional[List[float]] = None,
        sample_face_path: Optional[Path] = None,
    ):
        self.source = str(source)
        self.target_size = target_size
        self.reconnect_backoff = reconnect_backoff or [1.0, 2.0, 5.0, 10.0]
        self.demo_gen = IndustrialDemoGenerator(target_size[0], target_size[1], sample_face_path)
        self.health_monitor = FrameHealthMonitor()

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._latest_seq: int = 0
        self._is_static_image = False

        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run_loop, name="FrameGrabber", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

    def switch_source(self, new_source: str) -> None:
        self.stop()
        self.source = str(new_source)
        self.health_monitor.reset()
        with self._lock:
            self._latest_frame = None
            self._latest_ts = 0.0
        self.start()

    def get_latest(self) -> Tuple[Optional[np.ndarray], float, int]:
        with self._lock:
            if self._latest_frame is None:
                return None, 0.0, self._latest_seq
            return self._latest_frame.copy(), self._latest_ts, self._latest_seq

    def _publish(self, frame: np.ndarray, ts: float) -> None:
        with self._lock:
            self._latest_frame = frame
            self._latest_ts = ts
            self._latest_seq += 1

    def _run_loop(self) -> None:
        src = self.source.strip()
        if src.startswith("sim://"):
            self._is_static_image = False
            while not self._stop_evt.is_set():
                frame, ts = self.demo_gen.next_frame()
                self._publish(frame, ts)
                self._stop_evt.wait(1.0 / 30.0)
            return

        # Single image file mode
        p = Path(src)
        if p.exists() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            self._is_static_image = True
            img = cv2.imread(str(p))
            if img is not None:
                while not self._stop_evt.is_set():
                    self._publish(img.copy(), time.perf_counter())
                    self._stop_evt.wait(0.10)
            return

        self._is_static_image = False
        is_cam_idx = src.isdigit()
        cap_arg = int(src) if is_cam_idx else src
        backoff_idx = 0

        while not self._stop_evt.is_set():
            cap = cv2.VideoCapture(cap_arg, cv2.CAP_DSHOW) if is_cam_idx else cv2.VideoCapture(cap_arg)
            if is_cam_idx:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_size[1])
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                cap.release()
                wait_s = self.reconnect_backoff[min(backoff_idx, len(self.reconnect_backoff) - 1)]
                backoff_idx += 1
                self._stop_evt.wait(wait_s)
                continue

            backoff_idx = 0
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            is_file = (not is_cam_idx) and (not src.lower().startswith(("rtsp://", "http://", "https://")))
            frame_delay = (1.0 / video_fps) if (is_file and 1.0 <= video_fps <= 120.0) else 0.0

            while not self._stop_evt.is_set():
                t0 = time.perf_counter()
                ret, frame = cap.read()
                if not ret or frame is None:
                    if is_file:
                        # Loop local video cleanly for continuous testing/demos
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break  # Trigger exponential-backoff reconnect for camera/RTSP
                self._publish(frame, time.perf_counter())
                if frame_delay > 0:
                    sleep_s = frame_delay - (time.perf_counter() - t0)
                    if sleep_s > 0:
                        self._stop_evt.wait(sleep_s)

            cap.release()
            if not self._stop_evt.is_set():
                wait_s = self.reconnect_backoff[min(backoff_idx, len(self.reconnect_backoff) - 1)]
                backoff_idx += 1
                self._stop_evt.wait(wait_s)
