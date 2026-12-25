"""
Self-contained Industrial ByteTrack Multi-Object Tracker.
Implements two-stage association (high-confidence boxes first, low-confidence recovery second)
with constant-velocity Kalman prediction and Hungarian (linear_sum_assignment) matching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = np.maximum(boxes_a[:, 0:1], boxes_b[:, 0:1].T)
    ya1 = np.maximum(boxes_a[:, 1:2], boxes_b[:, 1:2].T)
    xa2 = np.minimum(boxes_a[:, 2:3], boxes_b[:, 2:3].T)
    ya2 = np.minimum(boxes_a[:, 3:4], boxes_b[:, 3:4].T)
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-6, inter / union, 0.0).astype(np.float32)


@dataclass
class TrackedBox:
    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    score: float
    age: int = 1
    missed: int = 0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    payload: Any = None

    def predict(self) -> np.ndarray:
        self.bbox = self.bbox + self.velocity * 0.6
        # Ensure valid geometry
        w = max(4.0, self.bbox[2] - self.bbox[0])
        h = max(4.0, self.bbox[3] - self.bbox[1])
        cx = 0.5 * (self.bbox[0] + self.bbox[2])
        cy = 0.5 * (self.bbox[1] + self.bbox[3])
        self.bbox = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)
        return self.bbox

    def update(self, new_bbox: np.ndarray, score: float, payload: Any = None) -> None:
        delta = new_bbox - self.bbox
        self.velocity = 0.5 * self.velocity + 0.5 * delta
        self.bbox = new_bbox.astype(np.float32)
        self.score = float(score)
        self.age += 1
        self.missed = 0
        self.payload = payload


class ByteTracker:
    """Two-stage ByteTrack tracker for stable face & signal light track IDs."""

    def __init__(
        self,
        high_thresh: float = 0.50,
        low_thresh: float = 0.15,
        iou_thresh: float = 0.30,
        max_age: int = 20,
    ):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self._next_id = 1
        self.tracks: List[TrackedBox] = []

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def _match(
        self,
        track_indices: List[int],
        det_boxes: np.ndarray,
        det_indices: List[int],
        iou_thresh: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not track_indices or not det_indices:
            return [], track_indices, det_indices

        t_boxes = np.stack([self.tracks[i].bbox for i in track_indices], axis=0)
        d_boxes = det_boxes[det_indices]
        iou_mat = compute_iou_matrix(t_boxes, d_boxes)
        row_ind, col_ind = linear_sum_assignment(1.0 - iou_mat)

        matched: List[Tuple[int, int]] = []
        matched_t = set()
        matched_d = set()
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= iou_thresh:
                matched.append((track_indices[r], det_indices[c]))
                matched_t.add(track_indices[r])
                matched_d.add(det_indices[c])

        unmatched_t = [i for i in track_indices if i not in matched_t]
        unmatched_d = [j for j in det_indices if j not in matched_d]
        return matched, unmatched_t, unmatched_d

    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        payloads: Optional[List[Any]] = None,
    ) -> List[TrackedBox]:
        """
        Update tracker with detections:
          boxes: (N, 4) float32 [x1, y1, x2, y2]
          scores: (N,) float32
          payloads: optional per-detection metadata (e.g. 5 face landmarks)
        Returns currently active matched tracks.
        """
        for trk in self.tracks:
            trk.predict()
            trk.missed += 1

        n = len(boxes)
        if payloads is None:
            payloads = [None] * n

        if n == 0:
            self.tracks = [t for t in self.tracks if t.missed <= self.max_age]
            return []

        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)

        high_idx = [i for i, s in enumerate(scores) if s >= self.high_thresh]
        low_idx = [i for i, s in enumerate(scores) if self.low_thresh <= s < self.high_thresh]

        all_track_idx = list(range(len(self.tracks)))
        # Stage 1: match high-confidence detections
        matched1, unmatched_t1, unmatched_high = self._match(
            all_track_idx, boxes, high_idx, self.iou_thresh
        )
        # Stage 2: recover occluded/blurred tracks with low-confidence detections
        matched2, unmatched_t2, _ = self._match(
            unmatched_t1, boxes, low_idx, max(0.20, self.iou_thresh - 0.10)
        )

        active: List[TrackedBox] = []
        for t_idx, d_idx in matched1 + matched2:
            trk = self.tracks[t_idx]
            trk.update(boxes[d_idx], float(scores[d_idx]), payloads[d_idx])
            active.append(trk)

        # Spawn new tracks only from unmatched high-confidence detections
        for d_idx in unmatched_high:
            new_trk = TrackedBox(
                track_id=self._next_id,
                bbox=boxes[d_idx].copy(),
                score=float(scores[d_idx]),
                payload=payloads[d_idx],
            )
            self._next_id += 1
            self.tracks.append(new_trk)
            active.append(new_trk)

        # Prune stale tracks
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]
        return active
