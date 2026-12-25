"""
Industrial 4-Dimensional Face Quality Gate.
Blocks tiny, blurred, extreme-pose, border-truncated, or poorly exposed faces
before 1:N identity matching to keep FAR <= 1e-4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class QualityReport:
    passed: bool
    reason: str      # "PASS" | "SMALL_FACE" | "SMALL_EYE_DIST" | "TRUNCATED" | "EXPOSURE" | "BLURRY" | "BAD_POSE"
    score: float     # Normalized scalar quality in [0.0, 1.0] for multi-frame weighted fusion
    blur_var: float
    mean_luma: float
    yaw_ratio: float


class FaceQualityGate:
    """Evaluates face geometry, sharpness, pose symmetry, and illumination."""

    def __init__(
        self,
        min_face_px: int = 55,
        min_eye_dist_px: int = 20,
        min_blur_var: float = 50.0,
        yaw_ratio_min: float = 0.32,
        yaw_ratio_max: float = 3.10,
        luma_min: float = 35.0,
        luma_max: float = 235.0,
        border_margin_px: int = 4,
    ):
        self.min_face_px = int(min_face_px)
        self.min_eye_dist_px = int(min_eye_dist_px)
        self.min_blur_var = float(min_blur_var)
        self.yaw_ratio_min = float(yaw_ratio_min)
        self.yaw_ratio_max = float(yaw_ratio_max)
        self.luma_min = float(luma_min)
        self.luma_max = float(luma_max)
        self.border_margin_px = int(border_margin_px)

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        bbox: np.ndarray,
        landmarks5: np.ndarray,
    ) -> QualityReport:
        fh, fw = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        bw, bh = x2 - x1, y2 - y1

        if min(bw, bh) < self.min_face_px:
            return QualityReport(False, "SMALL_FACE", 0.0, 0.0, 0.0, 1.0)

        # Reject edge-truncated faces
        m = self.border_margin_px
        if x1 < m or y1 < m or x2 > (fw - m) or y2 > (fh - m):
            # Only reject if truly clipped against frame edge (allow full-portrait photos where crop fills frame)
            if bw < fw * 0.75 and bh < fh * 0.75:
                return QualityReport(False, "TRUNCATED", 0.0, 0.0, 0.0, 1.0)

        # Inter-ocular distance & yaw symmetry from 5 landmarks
        kps = np.asarray(landmarks5, dtype=np.float32).reshape(5, 2)
        le, re, nose = kps[0], kps[1], kps[2]
        eye_dist = float(np.linalg.norm(re - le))
        if eye_dist < self.min_eye_dist_px:
            return QualityReport(False, "SMALL_EYE_DIST", 0.0, 0.0, 0.0, 1.0)

        d_left = max(1.0, abs(float(nose[0] - le[0])))
        d_right = max(1.0, abs(float(re[0] - nose[0])))
        yaw_ratio = d_left / d_right
        if yaw_ratio < self.yaw_ratio_min or yaw_ratio > self.yaw_ratio_max:
            return QualityReport(False, "BAD_POSE", 0.0, 0.0, 0.0, round(yaw_ratio, 3))

        # Crop face region for illumination and sharpness analysis
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(fw, int(x2)), min(fh, int(y2))
        crop = frame_bgr[iy1:iy2, ix1:ix2]
        if crop.size == 0:
            return QualityReport(False, "SMALL_FACE", 0.0, 0.0, 0.0, round(yaw_ratio, 3))

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        if mean_luma < self.luma_min or mean_luma > self.luma_max:
            return QualityReport(False, "EXPOSURE", 0.0, 0.0, round(mean_luma, 1), round(yaw_ratio, 3))

        # Standardize crop scale before Laplacian so blur metric is scale-invariant
        gray_norm = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
        blur_var = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
        if blur_var < self.min_blur_var:
            return QualityReport(False, "BLURRY", 0.0, round(blur_var, 1), round(mean_luma, 1), round(yaw_ratio, 3))

        # Composite scalar quality score in [0, 1] for multi-frame weighted embedding fusion
        sharp_score = min(1.0, blur_var / 300.0)
        pose_score = max(0.0, 1.0 - abs(np.log(max(0.1, yaw_ratio))) / 1.2)
        size_score = min(1.0, min(bw, bh) / 180.0)
        luma_score = max(0.0, 1.0 - abs(mean_luma - 128.0) / 110.0)
        quality = float(0.40 * sharp_score + 0.30 * pose_score + 0.20 * size_score + 0.10 * luma_score)

        return QualityReport(
            passed=True,
            reason="PASS",
            score=round(max(0.05, min(1.0, quality)), 3),
            blur_var=round(blur_var, 1),
            mean_luma=round(mean_luma, 1),
            yaw_ratio=round(yaw_ratio, 3),
        )
