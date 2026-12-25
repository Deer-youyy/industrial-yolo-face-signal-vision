"""
Zero-C++-Compiler SCRFD Face Detector + 5-Keypoint Extractor.
Runs official InsightFace det_10g.onnx / det_2.5g.onnx natively on OpenVINO (Intel iGPU/CPU)
with automatic fallback to ONNX Runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from vision_core.config import get_openvino_core, select_best_device


@dataclass
class RawFaceDet:
    bbox: np.ndarray       # [x1, y1, x2, y2] float32 in original frame coords
    score: float
    landmarks: np.ndarray  # (5, 2) float32 in original frame coords


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDDetector:
    """High-accuracy SCRFD face + 5-landmark detector powered by OpenVINO / ORT."""

    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2

    def __init__(
        self,
        model_path: Path,
        device: str = "GPU",
        input_size: Tuple[int, int] = (640, 640),
        conf_threshold: float = 0.55,
        nms_threshold: float = 0.40,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"SCRFD ONNX model not found: {self.model_path}")
        self.input_w, self.input_h = int(input_size[0]), int(input_size[1])
        self.conf_threshold = float(conf_threshold)
        self.nms_threshold = float(nms_threshold)
        self.device = select_best_device(device)
        self._anchor_cache: Dict[int, np.ndarray] = {}

        self._backend = "openvino"
        self._ov_req = None
        self._ort_sess = None
        self._ort_input_name = ""

        self._init_runtime()
        self._build_anchors()

    def _init_runtime(self) -> None:
        try:
            core = get_openvino_core()
            ov_model = core.read_model(str(self.model_path))
            ov_model.reshape({0: [1, 3, self.input_h, self.input_w]})
            compiled = core.compile_model(ov_model, self.device)
            self._ov_req = compiled.create_infer_request()
            # Warmup
            self._ov_req.infer({0: np.zeros((1, 3, self.input_h, self.input_w), dtype=np.float32)})
            self._backend = "openvino"
        except Exception:
            import onnxruntime as ort

            self._ort_sess = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
            self._ort_input_name = self._ort_sess.get_inputs()[0].name
            self._backend = "onnxruntime"
            self.device = "CPU"

    def _build_anchors(self) -> None:
        for stride in self.STRIDES:
            fh = self.input_h // stride
            fw = self.input_w // stride
            gy, gx = np.mgrid[:fh, :fw]
            centers = np.stack([gx, gy], axis=-1).astype(np.float32) * stride
            centers = np.repeat(centers.reshape(-1, 2), self.NUM_ANCHORS, axis=0)
            self._anchor_cache[stride] = centers

    def _infer_raw(self, blob: np.ndarray) -> List[np.ndarray]:
        if self._backend == "openvino":
            out_dict = self._ov_req.infer({0: blob})
            return [np.asarray(v) for v in out_dict.values()]
        return [np.asarray(v) for v in self._ort_sess.run(None, {self._ort_input_name: blob})]

    def detect(self, frame_bgr: np.ndarray, conf_threshold: float | None = None) -> List[RawFaceDet]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        thresh = self.conf_threshold if conf_threshold is None else float(conf_threshold)

        orig_h, orig_w = frame_bgr.shape[:2]
        scale = min(self.input_w / max(1, orig_w), self.input_h / max(1, orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.input_h, self.input_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized

        # Official InsightFace SCRFD normalization: RGB, (pixel - 127.5) / 128.0
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb - 127.5) / 128.0).transpose(2, 0, 1)[None, ...]

        raw_outs = self._infer_raw(blob)

        # Robustly group output heads by channel width (1=score, 4=bbox, 10=kps) and row count descending
        score_heads, bbox_heads, kps_heads = [], [], []
        for arr in raw_outs:
            a = arr.reshape(-1, arr.shape[-1])
            c = a.shape[-1]
            if c == 1:
                score_heads.append(a)
            elif c == 4:
                bbox_heads.append(a)
            elif c == 10:
                kps_heads.append(a)

        score_heads.sort(key=lambda x: x.shape[0], reverse=True)
        bbox_heads.sort(key=lambda x: x.shape[0], reverse=True)
        kps_heads.sort(key=lambda x: x.shape[0], reverse=True)

        all_boxes: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_kps: List[np.ndarray] = []

        for idx, stride in enumerate(self.STRIDES):
            if idx >= len(score_heads) or idx >= len(bbox_heads):
                continue
            scores = score_heads[idx][:, 0]
            pos = np.where(scores >= thresh)[0]
            if pos.size == 0:
                continue

            centers = self._anchor_cache[stride][pos]
            bpred = bbox_heads[idx][pos] * stride
            x1 = centers[:, 0] - bpred[:, 0]
            y1 = centers[:, 1] - bpred[:, 1]
            x2 = centers[:, 0] + bpred[:, 2]
            y2 = centers[:, 1] + bpred[:, 3]
            boxes = np.stack([x1, y1, x2, y2], axis=-1)

            if idx < len(kps_heads):
                kpred = kps_heads[idx][pos] * stride
                kps = np.zeros((pos.size, 5, 2), dtype=np.float32)
                for k in range(5):
                    kps[:, k, 0] = centers[:, 0] + kpred[:, 2 * k]
                    kps[:, k, 1] = centers[:, 1] + kpred[:, 2 * k + 1]
            else:
                kps = np.zeros((pos.size, 5, 2), dtype=np.float32)

            all_boxes.append(boxes)
            all_scores.append(scores[pos])
            all_kps.append(kps)

        if not all_boxes:
            return []

        boxes_cat = np.concatenate(all_boxes, axis=0) / scale
        scores_cat = np.concatenate(all_scores, axis=0)
        kps_cat = np.concatenate(all_kps, axis=0) / scale

        # Clamp to original frame boundaries
        boxes_cat[:, [0, 2]] = np.clip(boxes_cat[:, [0, 2]], 0, orig_w - 1)
        boxes_cat[:, [1, 3]] = np.clip(boxes_cat[:, [1, 3]], 0, orig_h - 1)
        kps_cat[:, :, 0] = np.clip(kps_cat[:, :, 0], 0, orig_w - 1)
        kps_cat[:, :, 1] = np.clip(kps_cat[:, :, 1], 0, orig_h - 1)

        keep = _nms(boxes_cat, scores_cat, self.nms_threshold)
        results: List[RawFaceDet] = []
        for i in keep:
            results.append(
                RawFaceDet(
                    bbox=boxes_cat[i].astype(np.float32),
                    score=float(scores_cat[i]),
                    landmarks=kps_cat[i].astype(np.float32),
                )
            )
        return results
