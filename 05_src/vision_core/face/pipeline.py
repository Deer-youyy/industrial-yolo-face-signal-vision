"""
Industrial Face Pipeline Orchestrator.
SCRFD (5-pt) -> ByteTrack -> 4D Quality Gate -> Umeyama Align ->
[Optional Liveness] -> ArcFace 512-d -> Quality-Weighted Multi-Frame Fusion + Identity Cache.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from vision_core.config import resolve_path
from vision_core.face.arcface import ArcFaceRecognizer, OptionalSilentLiveness
from vision_core.face.gallery import EmployeeGallery
from vision_core.face.quality_gate import FaceQualityGate
from vision_core.face.scrfd import SCRFDDetector
from vision_core.tracking import ByteTracker
from vision_core.types import FaceResult


@dataclass
class _TrackMemory:
    emb_queue: deque = field(default_factory=lambda: deque(maxlen=5))  # (vec512, quality_weight)
    locked_status: str = "PENDING"
    locked_emp_id: Optional[str] = None
    locked_name: Optional[str] = None
    locked_dept: Optional[str] = None
    locked_sim: float = 0.0
    locked_margin: float = 0.0
    consecutive_hits: int = 0
    candidate_emp_id: Optional[str] = None
    frames_since_rec: int = 999


class FacePipeline:
    """Complete 1:N employee recognition pipeline with multi-frame fusion & compute throttling."""

    def __init__(self, face_cfg: Dict[str, Any], project_root: Path):
        f_cfg = face_cfg.get("face", {})
        q_cfg = face_cfg.get("quality_gate", {})
        r_cfg = face_cfg.get("recognition", {})
        l_cfg = face_cfg.get("liveness", {})

        self.enabled = bool(f_cfg.get("enabled", True))
        self.device = str(f_cfg.get("device", "GPU"))
        self.detect_every_n = max(1, int(f_cfg.get("detect_every_n_frames", 1)))

        det_path = resolve_path(f_cfg["detector_model"], project_root)
        rec_path = resolve_path(f_cfg["recognizer_model"], project_root)
        live_path = resolve_path(f_cfg.get("liveness_model", "02_models/classifiers/minifasnet_v2.onnx"), project_root)
        db_path = resolve_path(r_cfg["gallery_db_path"], project_root)

        in_size = tuple(f_cfg.get("input_size", [640, 640]))
        self.detector = SCRFDDetector(
            model_path=det_path,
            device=self.device,
            input_size=(int(in_size[0]), int(in_size[1])),
            conf_threshold=float(f_cfg.get("det_conf_threshold", 0.55)),
            nms_threshold=float(f_cfg.get("det_nms_threshold", 0.40)),
        )
        self.recognizer = ArcFaceRecognizer(model_path=rec_path, device=self.device)
        self.liveness = OptionalSilentLiveness(model_path=live_path, threshold=float(l_cfg.get("threshold", 0.50)))
        self.liveness_enabled = bool(l_cfg.get("enabled", False)) and self.liveness.available

        self.quality_gate = FaceQualityGate(
            min_face_px=int(q_cfg.get("min_face_px", 55)),
            min_eye_dist_px=int(q_cfg.get("min_eye_dist_px", 20)),
            min_blur_var=float(q_cfg.get("min_blur_var", 50.0)),
            yaw_ratio_min=float(q_cfg.get("yaw_ratio_min", 0.32)),
            yaw_ratio_max=float(q_cfg.get("yaw_ratio_max", 3.10)),
            luma_min=float(q_cfg.get("luma_min", 35.0)),
            luma_max=float(q_cfg.get("luma_max", 235.0)),
            border_margin_px=int(q_cfg.get("border_margin_px", 4)),
        )
        self.gallery = EmployeeGallery(
            db_path=db_path,
            tau_high=float(r_cfg.get("tau_high", 0.45)),
            tau_low=float(r_cfg.get("tau_low", 0.30)),
            top2_margin=float(r_cfg.get("top2_margin", 0.05)),
            duplicate_threshold=float(r_cfg.get("duplicate_enroll_threshold", 0.62)),
        )
        self.fusion_window = int(r_cfg.get("fusion_window_frames", 5))
        self.confirm_hits = int(r_cfg.get("confirm_hits", 2))
        self.recheck_interval = int(r_cfg.get("recheck_interval_frames", 15))

        self.tracker = ByteTracker(
            high_thresh=float(f_cfg.get("det_conf_threshold", 0.55)),
            low_thresh=0.25,
            iou_thresh=0.30,
            max_age=int(r_cfg.get("track_max_age_frames", 20)),
        )
        self._memories: Dict[int, _TrackMemory] = {}
        self._frame_count = 0
        self._last_results: List[FaceResult] = []

    def reset_tracks(self) -> None:
        self.tracker.reset()
        self._memories.clear()
        self._frame_count = 0
        self._last_results.clear()

    def enroll_from_images(
        self,
        employee_id: str,
        name: str,
        department: str,
        images_bgr: List[np.ndarray],
        strict_quality: bool = True,
    ) -> Tuple[bool, str]:
        """Validate photos via SCRFD + Quality Gate and enroll multi-templates into SQLite gallery."""
        vecs: List[np.ndarray] = []
        thumbs: List[np.ndarray] = []
        q_scores: List[float] = []
        reject_reasons: List[str] = []

        for idx, img in enumerate(images_bgr):
            dets = self.detector.detect(img, conf_threshold=0.50)
            if len(dets) == 0:
                reject_reasons.append(f"图{idx+1}:未检测到人脸")
                continue
            if len(dets) > 1:
                # Pick largest centered face if multiple exist, or warn
                dets.sort(key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]), reverse=True)
            det = dets[0]
            qr = self.quality_gate.evaluate(img, det.bbox, det.landmarks)
            if strict_quality and not qr.passed:
                reject_reasons.append(f"图{idx+1}:质量不达标({qr.reason})")
                continue
            emb, aligned = self.recognizer.extract(img, det.landmarks)
            vecs.append(emb)
            thumbs.append(aligned)
            q_scores.append(max(0.3, qr.score))

        if not vecs:
            detail = "；".join(reject_reasons) if reject_reasons else "无有效图像"
            return False, f"注册失败：{detail}"

        ok, msg = self.gallery.enroll(
            employee_id=employee_id,
            name=name,
            department=department,
            embeddings=vecs,
            aligned_thumbs=thumbs,
            quality_scores=q_scores,
        )
        if ok and reject_reasons:
            msg += f"（已自动过滤 {len(reject_reasons)} 张低质图：{'，'.join(reject_reasons)}）"
        return ok, msg

    def process(self, frame_bgr: np.ndarray) -> List[FaceResult]:
        if not self.enabled or frame_bgr is None:
            return []

        self._frame_count += 1
        # Stride-N detection: skip SCRFD on intermediate frames & carry forward ByteTrack predictions (cuts CPU/GPU cost 50%!)
        if self.detect_every_n > 1 and (self._frame_count % self.detect_every_n != 1) and self._last_results:
            fh, fw = frame_bgr.shape[:2]
            carried: List[FaceResult] = []
            trk_map = {t.track_id: t for t in self.tracker.tracks}
            for prev in self._last_results:
                trk = trk_map.get(prev.track_id)
                if trk is not None:
                    pb = trk.predict()
                    bbox_int = (
                        max(0, int(round(pb[0]))),
                        max(0, int(round(pb[1]))),
                        min(fw - 1, int(round(pb[2]))),
                        min(fh - 1, int(round(pb[3]))),
                    )
                    carried.append(
                        FaceResult(
                            track_id=prev.track_id,
                            bbox=bbox_int,
                            det_score=prev.det_score,
                            landmarks=prev.landmarks,
                            quality_ok=prev.quality_ok,
                            quality_reason=prev.quality_reason,
                            quality_score=prev.quality_score,
                            status=prev.status,
                            employee_id=prev.employee_id,
                            employee_name=prev.employee_name,
                            department=prev.department,
                            similarity=prev.similarity,
                            margin=prev.margin,
                            liveness_score=prev.liveness_score,
                            from_cache=True,
                        )
                    )
            return carried

        raw_dets = self.detector.detect(frame_bgr)

        if raw_dets:
            boxes = np.stack([d.bbox for d in raw_dets], axis=0)
            scores = np.array([d.score for d in raw_dets], dtype=np.float32)
            payloads = [d.landmarks for d in raw_dets]
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            payloads = []

        active_tracks = self.tracker.update(boxes, scores, payloads)
        active_ids = {t.track_id for t in self.tracker.tracks}
        for stale_id in list(self._memories.keys()):
            if stale_id not in active_ids:
                del self._memories[stale_id]

        results: List[FaceResult] = []
        for trk in active_tracks:
            tid = trk.track_id
            kps = trk.payload
            bbox_int = tuple(int(round(v)) for v in trk.bbox)
            kps_list = [(round(float(p[0]), 1), round(float(p[1]), 1)) for p in kps] if kps is not None else []

            mem = self._memories.get(tid)
            if mem is None:
                mem = _TrackMemory(emb_queue=deque(maxlen=self.fusion_window))
                self._memories[tid] = mem
            mem.frames_since_rec += 1

            # Quality Gate check
            qr = self.quality_gate.evaluate(frame_bgr, trk.bbox, kps)

            # Reuse locked identity for intermediate frames to save 80% ArcFace compute!
            if mem.locked_status == "KNOWN" and mem.frames_since_rec < self.recheck_interval:
                results.append(
                    FaceResult(
                        track_id=tid,
                        bbox=bbox_int,
                        det_score=round(trk.score, 3),
                        landmarks=kps_list,
                        quality_ok=qr.passed,
                        quality_reason=qr.reason,
                        quality_score=qr.score,
                        status="KNOWN",
                        employee_id=mem.locked_emp_id,
                        employee_name=mem.locked_name,
                        department=mem.locked_dept,
                        similarity=mem.locked_sim,
                        margin=mem.locked_margin,
                        from_cache=True,
                    )
                )
                continue

            if not qr.passed:
                # If already locked previously, hold status transiently rather than flickering
                if mem.locked_status == "KNOWN":
                    results.append(
                        FaceResult(
                            track_id=tid,
                            bbox=bbox_int,
                            det_score=round(trk.score, 3),
                            landmarks=kps_list,
                            quality_ok=False,
                            quality_reason=qr.reason,
                            quality_score=qr.score,
                            status="KNOWN",
                            employee_id=mem.locked_emp_id,
                            employee_name=mem.locked_name,
                            department=mem.locked_dept,
                            similarity=mem.locked_sim,
                            margin=mem.locked_margin,
                            from_cache=True,
                        )
                    )
                else:
                    results.append(
                        FaceResult(
                            track_id=tid,
                            bbox=bbox_int,
                            det_score=round(trk.score, 3),
                            landmarks=kps_list,
                            quality_ok=False,
                            quality_reason=qr.reason,
                            quality_score=qr.score,
                            status="LOW_QUALITY",
                        )
                    )
                continue

            # Optional passive liveness anti-spoofing
            live_prob = None
            if self.liveness_enabled:
                live_prob = self.liveness.predict_live_prob(frame_bgr, trk.bbox)
                if live_prob is not None and live_prob < self.liveness.threshold:
                    results.append(
                        FaceResult(
                            track_id=tid,
                            bbox=bbox_int,
                            det_score=round(trk.score, 3),
                            landmarks=kps_list,
                            quality_ok=True,
                            quality_reason="PASS",
                            quality_score=qr.score,
                            status="SPOOF",
                            liveness_score=round(live_prob, 3),
                        )
                    )
                    continue

            # Extract 512-d ArcFace embedding and fuse with recent track frames by quality weight
            emb, _ = self.recognizer.extract(frame_bgr, kps)
            mem.emb_queue.append((emb, qr.score))
            mem.frames_since_rec = 0

            weights = np.array([w for _, w in mem.emb_queue], dtype=np.float32)
            vecs = np.stack([v for v, _ in mem.emb_queue], axis=0)
            fused = np.sum(vecs * weights[:, None], axis=0)
            fused /= float(np.linalg.norm(fused)) + 1e-12

            match = self.gallery.search(fused)
            if match.status == "KNOWN":
                if mem.candidate_emp_id == match.employee_id:
                    mem.consecutive_hits += 1
                else:
                    mem.candidate_emp_id = match.employee_id
                    mem.consecutive_hits = 1

                if mem.consecutive_hits >= self.confirm_hits or match.similarity >= (self.gallery.tau_high + 0.12):
                    mem.locked_status = "KNOWN"
                    mem.locked_emp_id = match.employee_id
                    mem.locked_name = match.name
                    mem.locked_dept = match.department
                    mem.locked_sim = match.similarity
                    mem.locked_margin = match.margin
                    status_out = "KNOWN"
                else:
                    status_out = "PENDING"
            elif match.status == "UNKNOWN":
                mem.consecutive_hits = 0
                mem.candidate_emp_id = None
                # Reset lock only if recheck strongly contradicts it
                if mem.locked_status == "KNOWN":
                    mem.locked_status = "UNKNOWN"
                    mem.locked_emp_id = None
                    mem.locked_name = None
                    mem.locked_dept = None
                status_out = "UNKNOWN"
            else:
                status_out = "PENDING"

            results.append(
                FaceResult(
                    track_id=tid,
                    bbox=bbox_int,
                    det_score=round(trk.score, 3),
                    landmarks=kps_list,
                    quality_ok=True,
                    quality_reason="PASS",
                    quality_score=qr.score,
                    status=status_out,
                    employee_id=match.employee_id if status_out == "KNOWN" else None,
                    employee_name=match.name if status_out == "KNOWN" else None,
                    department=match.department if status_out == "KNOWN" else None,
                    similarity=match.similarity,
                    margin=match.margin,
                    liveness_score=round(live_prob, 3) if live_prob is not None else None,
                    from_cache=False,
                )
            )
        self._last_results = results
        return results
