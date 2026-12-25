"""
Zero-C++-Compiler ArcFace 512-d Feature Extractor + Standard 5-Point Umeyama Alignment.
Runs InsightFace w600k_r50.onnx natively on OpenVINO (Intel iGPU/CPU) with ORT fallback.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from vision_core.config import get_openvino_core, select_best_device

# Canonical 112x112 ArcFace 5-point reference template
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float32,
)


def align_face_umeyama(frame_bgr: np.ndarray, landmarks5: np.ndarray) -> np.ndarray:
    """Apply similarity transform (rotation + uniform scale + translation) to 112x112."""
    src = np.asarray(landmarks5, dtype=np.float32).reshape(5, 2)
    M, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST_112, method=cv2.LMEDS)
    if M is None:
        M, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST_112, method=cv2.RANSAC)
    if M is None:
        raise ValueError("Unable to compute 5-point similarity alignment matrix")
    return cv2.warpAffine(frame_bgr, M, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0.0)


class ArcFaceRecognizer:
    """512-d L2-normalized ArcFace embedding engine (OpenVINO GPU/CPU)."""

    def __init__(self, model_path: Path, device: str = "GPU"):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ArcFace ONNX model not found: {self.model_path}")
        self.device = select_best_device(device)
        self._backend = "openvino"
        self._ov_req = None
        self._ort_sess = None
        self._ort_input_name = ""
        self._init_runtime()

    def _init_runtime(self) -> None:
        try:
            core = get_openvino_core()
            ov_model = core.read_model(str(self.model_path))
            ov_model.reshape({0: [1, 3, 112, 112]})
            compiled = core.compile_model(ov_model, self.device)
            self._ov_req = compiled.create_infer_request()
            self._ov_req.infer({0: np.zeros((1, 3, 112, 112), dtype=np.float32)})
            self._backend = "openvino"
        except Exception:
            import onnxruntime as ort

            self._ort_sess = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
            self._ort_input_name = self._ort_sess.get_inputs()[0].name
            self._backend = "onnxruntime"
            self.device = "CPU"

    def extract_from_aligned(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        if aligned_bgr_112.shape[:2] != (112, 112):
            aligned_bgr_112 = cv2.resize(aligned_bgr_112, (112, 112), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb - 127.5) / 128.0).transpose(2, 0, 1)[None, ...]

        if self._backend == "openvino":
            out = next(iter(self._ov_req.infer({0: blob}).values()))
            vec = np.asarray(out, dtype=np.float32).reshape(-1)
        else:
            out = self._ort_sess.run(None, {self._ort_input_name: blob})[0]
            vec = np.asarray(out, dtype=np.float32).reshape(-1)

        norm = float(np.linalg.norm(vec))
        return vec / (norm + 1e-12)

    def extract(self, frame_bgr: np.ndarray, landmarks5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        aligned = align_face_umeyama(frame_bgr, landmarks5)
        return self.extract_from_aligned(aligned), aligned


class OptionalSilentLiveness:
    """
    Optional MiniFASNet ONNX passive liveness detector.
    Auto-activates only if weights exist at 02_models/classifiers/minifasnet_v2.onnx.
    """

    def __init__(self, model_path: Path, threshold: float = 0.50):
        self.model_path = Path(model_path)
        self.threshold = float(threshold)
        self.available = self.model_path.exists()
        self._sess = None
        self._in_name = ""
        if self.available:
            import onnxruntime as ort

            self._sess = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
            self._in_name = self._sess.get_inputs()[0].name

    def predict_live_prob(self, frame_bgr: np.ndarray, bbox: np.ndarray) -> Optional[float]:
        if not self.available or self._sess is None:
            return None
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        scale = 2.7
        half = 0.5 * max(bw, bh) * scale
        nx1 = max(0, int(cx - half))
        ny1 = max(0, int(cy - half))
        nx2 = min(w, int(cx + half))
        ny2 = min(h, int(cy + half))
        crop = frame_bgr[ny1:ny2, nx1:nx2]
        if crop.size == 0:
            return None
        inp = cv2.resize(crop, (80, 80)).astype(np.float32).transpose(2, 0, 1)[None, ...]
        logits = self._sess.run(None, {self._in_name: inp})[0].reshape(-1)
        exps = np.exp(logits - np.max(logits))
        probs = exps / (np.sum(exps) + 1e-12)
        # MiniFASNet convention: index 1 = real face
        return float(probs[1]) if len(probs) >= 2 else float(probs[0])
