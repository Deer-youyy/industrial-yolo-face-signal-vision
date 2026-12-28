"""
Two-Stage Fine-Grained Signal Light Classifier + Nighttime Optical Halo Verifier.
Supports:
  1. Neural ONNX / OpenVINO MobileNetV3 classifiers (single-label for traffic lights,
     multi-label Sigmoid for industrial stack lights) when placed in 02_models/classifiers/.
  2. Built-in Optical Halo + HSV + Physical Tier Geometry Analyzer:
     - Works out-of-the-box before Colab fine-tuning
     - Cross-checks nighttime overexposed white LED cores using outer chromatic halo rings
     - Independently scores multi-lamp simultaneous ON states (e.g. RED + YELLOW both ON)
     - Detects physical occlusion of stack lights -> triggers Fail-Safe UNKNOWN
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from vision_core.config import get_openvino_core, select_best_device

TRAFFIC_LABELS_4 = ["RED", "YELLOW", "GREEN", "OFF"]
TRAFFIC_LABELS_8 = [
    "RED",
    "YELLOW",
    "GREEN",
    "LEFT_RED",
    "LEFT_GREEN",
    "STRAIGHT_GREEN",
    "RIGHT_GREEN",
    "OFF",
]


def _color_mask_hsv(hsv: np.ndarray, color: str) -> np.ndarray:
    """Compute chromatic mask tuned for industrial & traffic LEDs (robust to bright halo)."""
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    c = color.upper()
    if c == "RED":
        return (((h <= 12) | (h >= 164)) & (s >= 65) & (v >= 95))
    if c == "YELLOW":
        return ((h >= 14) & (h <= 38) & (s >= 70) & (v >= 105))
    if c == "GREEN":
        return ((h >= 40) & (h <= 94) & (s >= 60) & (v >= 95))
    if c == "BLUE":
        return ((h >= 96) & (h <= 135) & (s >= 65) & (v >= 95))
    if c == "WHITE":
        return ((s <= 45) & (v >= 220))
    return np.zeros(h.shape, dtype=bool)


class OpticalHaloAnalyzer:
    """
    Physics-aware optical & halo analyzer for:
      - Nighttime overexposed traffic LEDs (bright white core + chromatic outer halo + vertical prior)
      - Multi-tier industrial stack lights (supports simultaneous RED+YELLOW & occlusion detection)
    """

    def classify_traffic_light(self, crop_bgr: np.ndarray) -> Tuple[str, float, bool]:
        """Returns (state_label, confidence, halo_verified)."""
        if crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 8:
            return "UNKNOWN", 0.0, False

        resized = cv2.resize(crop_bgr, (48, 96), interpolation=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        h_img, w_img = resized.shape[:2]

        # Check overall brightness peak to see if any lamp is lit
        v_chan = hsv[:, :, 2]
        top_v = float(np.percentile(v_chan, 95))
        if top_v < 115.0:
            return "OFF", 0.85, True

        # Score each color using chromatic pixels weighted by intensity + vertical physical prior
        # (Standard vertical traffic light: top=RED, middle=YELLOW, bottom=GREEN)
        third = h_img // 3
        zone_slices = {
            "RED": slice(0, int(third * 1.15)),
            "YELLOW": slice(int(third * 0.85), int(third * 2.15)),
            "GREEN": slice(int(third * 1.85), h_img),
        }

        scores: Dict[str, float] = {}
        halo_hits: Dict[str, float] = {}
        for color in ("RED", "YELLOW", "GREEN"):
            full_mask = _color_mask_hsv(hsv, color)
            zone_mask = _color_mask_hsv(hsv[zone_slices[color]], color)
            # Detect overexposed white core inside this color's vertical zone
            z_hsv = hsv[zone_slices[color]]
            white_core_ratio = float(np.mean((z_hsv[:, :, 1] < 45) & (z_hsv[:, :, 2] > 230)))
            halo_ratio = float(np.mean(zone_mask))
            full_ratio = float(np.mean(full_mask))
            # Combine outer halo chroma + white core presence in matching zone
            scores[color] = full_ratio * 0.50 + halo_ratio * 0.50 + (0.20 * white_core_ratio if halo_ratio > 0.03 else 0.0)
            halo_hits[color] = halo_ratio

        best_color = max(scores, key=scores.get)
        best_score = scores[best_color]
        if best_score < 0.025:
            return "OFF", 0.72, False

        total = sum(scores.values()) + 1e-6
        conf = min(0.99, max(0.50, best_score / total))
        halo_ok = halo_hits[best_color] >= 0.04
        return best_color, round(float(conf), 3), halo_ok

    def analyze_stack_light(
        self,
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        tiers: List[str],
        on_threshold: float = 0.45,
    ) -> Tuple[bool, Dict[str, Tuple[Optional[bool], float]]]:
        """
        Analyze an industrial stack light ROI (with outer halo padding).
        Returns: (is_occluded, {color: (is_on_or_None, probability)}).
        """
        fh, fw = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)

        # Pad horizontally by 25% so LED outer halo outside the lamp cylinder is captured
        pad_x = int(bw * 0.25)
        px1, px2 = max(0, x1 - pad_x), min(fw, x2 + pad_x)
        py1, py2 = max(0, y1), min(fh, y2)
        roi = frame_bgr[py1:py2, px1:px2]
        inner = frame_bgr[max(0, y1):min(fh, y2), max(0, x1):min(fw, x2)]

        if roi.size == 0 or inner.size == 0 or min(inner.shape[:2]) < 12:
            return True, {c: (None, 0.0) for c in tiers}

        # Physical occlusion detection:
        # (a) Pitch-dark uniform cover (when V<45, HSV saturation S=delta/V becomes numerically noisy)
        # (b) Dim low-saturation uniform cover
        hsv_in = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        v95 = float(np.percentile(hsv_in[:, :, 2], 95))
        s90 = float(np.percentile(hsv_in[:, :, 1], 90))
        gray_in = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        std_luma = float(np.std(gray_in))
        if (v95 < 45.0 and std_luma < 16.0) or (v95 < 75.0 and s90 < 65.0 and std_luma < 28.0):
            return True, {c: (None, 0.0) for c in tiers}

        n = max(1, len(tiers))
        tier_h = roi.shape[0] / float(n)
        out: Dict[str, Tuple[Optional[bool], float]] = {}

        for idx, color in enumerate(tiers):
            c = color.upper()
            ty1 = int(round(idx * tier_h))
            ty2 = int(round((idx + 1) * tier_h))
            seg = roi[ty1:ty2, :]
            if seg.size == 0:
                out[c] = (None, 0.0)
                continue

            hsv_seg = cv2.cvtColor(seg, cv2.COLOR_BGR2HSV)
            # Exclude outer background when measuring core brightness
            seg_cx1 = int(seg.shape[1] * 0.18)
            seg_cx2 = max(seg_cx1 + 2, int(seg.shape[1] * 0.82))
            core_hsv = hsv_seg[:, seg_cx1:seg_cx2]

            mask_color = _color_mask_hsv(hsv_seg, c)
            color_ratio = float(np.mean(mask_color))
            bright_core_ratio = float(np.mean(core_hsv[:, :, 2] >= 185))
            v_peak = float(np.percentile(core_hsv[:, :, 2], 92)) / 255.0

            # Smooth probability estimate in [0, 1]
            prob = float(np.clip(color_ratio * 2.2 + bright_core_ratio * 0.55 + max(0.0, v_peak - 0.55), 0.0, 1.0))
            # Must have genuine illumination AND matching chromatic halo (blocks ambient gray glare!)
            is_on = bool(prob >= on_threshold and color_ratio >= 0.08 and v_peak >= 0.62)
            out[c] = (is_on, round(prob, 3))

        return False, out


class SignalLightClassifier:
    """
    Two-stage classifier wrapper:
      - Uses OpenVINO/ORT neural MobileNetV3 ONNX if weights exist in 02_models/classifiers/
      - Seamlessly falls back to (and cross-verifies with) OpticalHaloAnalyzer
    """

    def __init__(
        self,
        traffic_onnx: Optional[Path] = None,
        stack_multilabel_onnx: Optional[Path] = None,
        device: str = "CPU",
        enable_halo_verifier: bool = True,
    ):
        self.enable_halo_verifier = enable_halo_verifier
        self.halo = OpticalHaloAnalyzer()
        self.device = select_best_device(device)

        self._tl_req = self._load_ov(traffic_onnx, [1, 3, 128, 64]) if traffic_onnx and traffic_onnx.exists() else None
        self._st_req = (
            self._load_ov(stack_multilabel_onnx, [1, 3, 128, 64])
            if stack_multilabel_onnx and stack_multilabel_onnx.exists()
            else None
        )

    def _load_ov(self, model_path: Path, shape: List[int]):
        try:
            core = get_openvino_core()
            m = core.read_model(str(model_path))
            m.reshape({0: shape})
            comp = core.compile_model(m, self.device)
            req = comp.create_infer_request()
            req.infer({0: np.zeros(shape, dtype=np.float32)})
            return req
        except Exception:
            return None

    @staticmethod
    def _prep_crop(crop_bgr: np.ndarray, w: int = 64, h: int = 128) -> np.ndarray:
        img = cv2.resize(crop_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = (rgb - mean) / std
        return norm.transpose(2, 0, 1)[None, ...].astype(np.float32)

    def classify_traffic(self, crop_bgr: np.ndarray) -> Tuple[str, float, bool, str]:
        """Returns (state, confidence, halo_verified, source_tag)."""
        halo_label, halo_conf, halo_ok = self.halo.classify_traffic_light(crop_bgr)

        if self._tl_req is not None:
            blob = self._prep_crop(crop_bgr, 64, 128)
            logits = next(iter(self._tl_req.infer({0: blob}).values())).reshape(-1)
            exps = np.exp(logits - np.max(logits))
            probs = exps / (np.sum(exps) + 1e-12)
            idx = int(np.argmax(probs))
            lbl_table = TRAFFIC_LABELS_4 if len(probs) == 4 else TRAFFIC_LABELS_8
            nn_label = lbl_table[idx] if idx < len(lbl_table) else "UNKNOWN"
            nn_conf = float(probs[idx])
            # Cross-verify critical color conflicts using optical halo + vertical physical prior
            if self.enable_halo_verifier and halo_ok and halo_label in ("RED", "YELLOW", "GREEN"):
                if halo_label not in nn_label and (nn_conf < 0.72 or halo_conf >= 0.88):
                    return halo_label, round(0.5 * (nn_conf + halo_conf), 3), True, "mobilenet+halo_override"
            return nn_label, round(nn_conf, 3), halo_ok, "mobilenetv3+halo"

        return halo_label, halo_conf, halo_ok, "yolo+optical_halo"

    def classify_stack(
        self,
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        tiers: List[str],
        on_threshold: float = 0.45,
    ) -> Tuple[bool, Dict[str, Tuple[Optional[bool], float]]]:
        """Returns (is_occluded, {color: (is_on_or_None, probability)})."""
        occluded, optical_res = self.halo.analyze_stack_light(frame_bgr, bbox, tiers, on_threshold)
        if occluded:
            return True, optical_res

        if self._st_req is not None:
            fh, fw = frame_bgr.shape[:2]
            x1, y1, x2, y2 = bbox
            px = int((x2 - x1) * 0.15)
            crop = frame_bgr[max(0, y1 - 4):min(fh, y2 + 4), max(0, x1 - px):min(fw, x2 + px)]
            if crop.size > 0:
                blob = self._prep_crop(crop, 64, 128)
                logits = next(iter(self._st_req.infer({0: blob}).values())).reshape(-1)
                probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
                nn_res: Dict[str, Tuple[Optional[bool], float]] = {}
                for i, c in enumerate(tiers):
                    c_up = c.upper()
                    if i < len(probs):
                        p_nn = float(probs[i])
                        opt_on, p_opt = optical_res[c_up]
                        # Physics-guided dual-confirmation fusion:
                        # Combines Multi-Label Sigmoid global context with optical halo certainty
                        p_blend = 0.55 * p_nn + 0.45 * float(p_opt)
                        if opt_on and float(p_opt) >= 0.85:
                            p_fused = max(p_blend, 0.70 * float(p_opt))
                        else:
                            p_fused = p_blend
                        nn_res[c_up] = (bool(p_fused >= on_threshold), round(p_fused, 3))
                    else:
                        nn_res[c_up] = optical_res[c_up]
                return False, nn_res

        return False, optical_res
