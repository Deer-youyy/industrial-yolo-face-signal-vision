"""
Dual-Domain Signal Light Pipeline:
  - Traffic Signal Lights (Road / Factory Gate): OpenVINO GPU YOLO11 + ByteTrack + Two-Stage Classifier + Debounce FSM
  - Industrial Stack / Tower Lights (Factory Machine): Custom YOLO11 or Fixed Machine ROIs +
    Multi-Label Tier Classifier (simultaneous multi-lamp ON!) + Per-Channel Timestamp Blinking FSM
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from vision_core.config import get_openvino_core, resolve_path, select_best_device
from vision_core.signal_light.classifier import SignalLightClassifier
from vision_core.signal_light.fsm import StackLightChannelFSM, TrafficLightFSM
from vision_core.tracking import ByteTracker
from vision_core.types import LampChannelStatus, StackLightResult, TrafficLightResult


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = boxes.copy()
    out[:, 0] = boxes[:, 0] - boxes[:, 2] * 0.5
    out[:, 1] = boxes[:, 1] - boxes[:, 3] * 0.5
    out[:, 2] = boxes[:, 0] + boxes[:, 2] * 0.5
    out[:, 3] = boxes[:, 1] + boxes[:, 3] * 0.5
    return out


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= iou_thresh)[0] + 1]
    return keep


class OpenVINOYOLODetector:
    """Direct OpenVINO GPU/CPU YOLO11/YOLO26 detector (runs at ~12ms / 82 FPS on Intel UHD)."""

    def __init__(self, model_dir_or_xml: Path, device: str = "GPU", imgsz: int = 640):
        self.model_path = Path(model_dir_or_xml)
        self.imgsz = int(imgsz)
        self.device = select_best_device(device)
        self.class_names: Dict[int, str] = {}
        self._req = None

        xml_path = self._find_xml(self.model_path)
        meta_path = xml_path.parent / "metadata.yaml"
        if meta_path.exists():
            try:
                meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
                names = meta.get("names", {})
                if isinstance(names, dict):
                    self.class_names = {int(k): str(v) for k, v in names.items()}
                elif isinstance(names, list):
                    self.class_names = {i: str(v) for i, v in enumerate(names)}
            except Exception:
                pass

        core = get_openvino_core()
        ov_model = core.read_model(str(xml_path))
        compiled = core.compile_model(ov_model, self.device)
        self._req = compiled.create_infer_request()
        # Warmup
        self._req.infer({0: np.zeros((1, 3, self.imgsz, self.imgsz), dtype=np.float32)})

    @staticmethod
    def _find_xml(path: Path) -> Path:
        if path.is_file() and path.suffix.lower() in {".xml", ".onnx"}:
            return path
        if path.is_dir():
            xmls = list(path.glob("*.xml"))
            if xmls:
                return xmls[0]
        raise FileNotFoundError(f"OpenVINO XML/ONNX model not found at {path}")

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        allowed_classes: Optional[set[int]] = None,
    ) -> List[Tuple[np.ndarray, float, int, str]]:
        """Returns list of (bbox_xyxy, score, class_id, class_name)."""
        oh, ow = frame_bgr.shape[:2]
        scale = min(self.imgsz / max(1, ow), self.imgsz / max(1, oh))
        nw, nh = int(round(ow * scale)), int(round(oh * scale))
        pad_x = (self.imgsz - nw) // 2
        pad_y = (self.imgsz - nh) // 2

        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = rgb.transpose(2, 0, 1)[None, ...]

        raw = np.asarray(next(iter(self._req.infer({0: blob}).values())))
        # Handle both YOLO11 (1, 4+C, N) and NMS-free YOLO26 (1, K, 6) output layouts!
        if raw.ndim == 3 and raw.shape[-1] == 6 and raw.shape[1] <= 500:
            # End-to-end NMS-free layout: [x1, y1, x2, y2, conf, cls]
            preds = raw[0]
            keep_mask = preds[:, 4] >= conf_threshold
            preds = preds[keep_mask]
            results = []
            for row in preds:
                cls_id = int(row[5])
                if allowed_classes is not None and cls_id not in allowed_classes:
                    continue
                b = row[:4].copy()
                b[[0, 2]] = np.clip((b[[0, 2]] - pad_x) / scale, 0, ow - 1)
                b[[1, 3]] = np.clip((b[[1, 3]] - pad_y) / scale, 0, oh - 1)
                results.append((b.astype(np.float32), float(row[4]), cls_id, self.class_names.get(cls_id, str(cls_id))))
            return results

        # Standard Ultralytics YOLO8/YOLO11 layout: (1, 4+C, 8400) -> (8400, 4+C)
        preds = raw[0].T
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(preds)), cls_ids]

        mask = confs >= conf_threshold
        if allowed_classes is not None:
            mask &= np.isin(cls_ids, list(allowed_classes))

        if not np.any(mask):
            return []

        boxes = _xywh_to_xyxy(preds[mask, :4])
        scores = confs[mask]
        cids = cls_ids[mask]

        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / scale, 0, ow - 1)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / scale, 0, oh - 1)

        keep = _nms_xyxy(boxes, scores, iou_threshold)
        out = []
        for i in keep:
            cid = int(cids[i])
            out.append((boxes[i].astype(np.float32), float(scores[i]), cid, self.class_names.get(cid, str(cid))))
        return out


class SignalLightPipeline:
    """Unified Traffic Signal Light + Industrial Stack Light detection & temporal FSM engine."""

    def __init__(self, sig_cfg: Dict[str, Any], project_root: Path):
        s_cfg = sig_cfg.get("signal", {})
        tl_cfg = sig_cfg.get("traffic_light", {})
        st_cfg = sig_cfg.get("industrial_stack", {})
        fsm_cfg = st_cfg.get("fsm", {})

        self.mode = str(s_cfg.get("mode", "both"))  # both | traffic_light | industrial_stack | off
        self.device = str(s_cfg.get("device", "GPU"))
        self.sample_interval_s = 1.0 / max(1.0, float(s_cfg.get("sample_fps", 15.0)))

        # 1. Load Traffic Light Detector (prefer custom Colab-trained weights; fallback to COCO YOLO11n)
        self.tl_enabled = bool(tl_cfg.get("enabled", True))
        self.tl_conf = float(tl_cfg.get("conf_threshold", 0.25))
        self.tl_iou = float(tl_cfg.get("iou_threshold", 0.45))
        self.tl_roi_norm = list(tl_cfg.get("roi_norm", [0.0, 0.0, 1.0, 1.0]))
        self.tl_debounce_s = float(tl_cfg.get("debounce_s", 0.30))
        self.tl_occ_timeout_s = float(tl_cfg.get("occlusion_timeout_s", 1.20))

        custom_tl_path = resolve_path(tl_cfg.get("custom_model", "02_models/yolo/traffic_light_yolo11s_openvino_model"), project_root)
        fallback_coco_path = resolve_path(tl_cfg.get("fallback_coco_model", "02_models/yolo/yolo11n_openvino_model"), project_root)

        self.using_custom_tl = custom_tl_path.exists()
        tl_model_path = custom_tl_path if self.using_custom_tl else fallback_coco_path
        self.tl_detector: Optional[OpenVINOYOLODetector] = (
            OpenVINOYOLODetector(tl_model_path, device=self.device) if tl_model_path.exists() else None
        )
        # COCO class 9 is "traffic light"; custom models accept all classes
        self.tl_allowed_classes = None if self.using_custom_tl else {9}

        # 2. Load Optional Custom Industrial Stack-Light Detector + Fixed Machine ROIs
        self.st_enabled = bool(st_cfg.get("enabled", True))
        self.st_conf = float(st_cfg.get("conf_threshold", 0.30))
        self.st_on_thresh = float(st_cfg.get("channel_on_threshold", 0.45))
        custom_st_path = resolve_path(st_cfg.get("custom_model", "02_models/yolo/stack_light_yolo11n_openvino_model"), project_root)
        self.st_detector: Optional[OpenVINOYOLODetector] = (
            OpenVINOYOLODetector(custom_st_path, device=self.device) if custom_st_path.exists() else None
        )
        self.fixed_rois = list(st_cfg.get("fixed_rois", []))

        # 3. Two-Stage Fine-Grained Classifiers + Optical Halo Verifier
        tl_cls_path = resolve_path(tl_cfg.get("classifier_model", "02_models/classifiers/traffic_cls_mobilenetv3.onnx"), project_root)
        st_cls_path = resolve_path(st_cfg.get("multilabel_classifier_model", "02_models/classifiers/stack_multilabel_mobilenetv3.onnx"), project_root)
        self.classifier = SignalLightClassifier(
            traffic_onnx=tl_cls_path,
            stack_multilabel_onnx=st_cls_path,
            device="CPU",
            enable_halo_verifier=bool(tl_cfg.get("enable_halo_verifier", True)),
        )

        # 4. Trackers & Temporal State Machines
        self.tl_tracker = ByteTracker(high_thresh=self.tl_conf, low_thresh=0.10, iou_thresh=0.25, max_age=20)
        self._tl_fsms: Dict[int, TrafficLightFSM] = {}
        self._fsm_params = {
            "window_s": float(fsm_cfg.get("window_s", 2.40)),
            "debounce_s": float(fsm_cfg.get("debounce_s", 0.25)),
            "glitch_max_s": float(fsm_cfg.get("glitch_max_s", 0.11)),
            "fast_blink_hz": float(fsm_cfg.get("fast_blink_hz", 1.80)),
            "occlusion_timeout_s": float(fsm_cfg.get("occlusion_timeout_s", 1.00)),
            "timeline_history_s": float(fsm_cfg.get("timeline_history_s", 15.0)),
        }
        self._stack_fsms: Dict[str, Dict[str, StackLightChannelFSM]] = {}

        # Pace throttling & fixed-machine stack-box localization cache
        self._last_process_ts: float = 0.0
        self._cached_tl: List[TrafficLightResult] = []
        self._cached_st: List[StackLightResult] = []
        self._st_tick_count: int = 0
        self._cached_st_targets: List[Tuple[str, str, Tuple[int, int, int, int], List[str]]] = []

    def reset_state(self) -> None:
        self.tl_tracker.reset()
        self._tl_fsms.clear()
        for ch_map in self._stack_fsms.values():
            for fsm in ch_map.values():
                fsm.reset()
        self._cached_tl.clear()
        self._cached_st.clear()
        self._cached_st_targets.clear()
        self._st_tick_count = 0
        self._last_process_ts = 0.0

    def get_timeline_snapshot(self, machine_id: str = "MACHINE_01", now_ts: Optional[float] = None) -> Dict[str, List[Tuple[float, Optional[int]]]]:
        ch_map = self._stack_fsms.get(machine_id, {})
        return {color: fsm.get_timeline(now_ts) for color, fsm in ch_map.items()}

    def process(
        self,
        frame_bgr: np.ndarray,
        ts: float,
        source_hint: str = "",
        force_step: bool = False,
    ) -> Tuple[List[TrafficLightResult], List[StackLightResult]]:
        if self.mode == "off" or frame_bgr is None:
            return [], []

        if not force_step and self._last_process_ts > 0 and (ts - self._last_process_ts) < self.sample_interval_s:
            return list(self._cached_tl), list(self._cached_st)
        self._last_process_ts = ts

        tl_results: List[TrafficLightResult] = []
        st_results: List[StackLightResult] = []

        if self.tl_enabled and self.mode in ("both", "traffic_light"):
            tl_results = self._process_traffic_lights(frame_bgr, ts, source_hint)

        if self.st_enabled and self.mode in ("both", "industrial_stack"):
            st_results = self._process_stack_lights(frame_bgr, ts)

        self._cached_tl = tl_results
        self._cached_st = st_results
        return tl_results, st_results

    def _process_traffic_lights(
        self, frame_bgr: np.ndarray, ts: float, source_hint: str
    ) -> List[TrafficLightResult]:
        fh, fw = frame_bgr.shape[:2]
        rx1 = int(self.tl_roi_norm[0] * fw)
        ry1 = int(self.tl_roi_norm[1] * fh)
        rx2 = int(self.tl_roi_norm[2] * fw)
        ry2 = int(self.tl_roi_norm[3] * fh)
        roi_crop = frame_bgr[ry1:ry2, rx1:rx2]

        dets = []
        if self.tl_detector is not None and roi_crop.size > 0:
            raw = self.tl_detector.detect(
                roi_crop,
                conf_threshold=self.tl_conf,
                iou_threshold=self.tl_iou,
                allowed_classes=self.tl_allowed_classes,
            )
            for box, score, cid, cname in raw:
                b = box.copy()
                b[[0, 2]] += rx1
                b[[1, 3]] += ry1
                dets.append((b, score, cname))

        # Built-in simulator anchor for synthetic traffic light when no custom model is trained on synthetic drawings
        if not dets and source_hint.startswith("sim://"):
            tx1, ty1 = int(0.78 * fw), int(0.10 * fh)
            dets.append((np.array([tx1, ty1, tx1 + 78, ty1 + 198], dtype=np.float32), 0.99, "sim_traffic_light"))

        if dets:
            boxes = np.stack([d[0] for d in dets], axis=0)
            scores = np.array([d[1] for d in dets], dtype=np.float32)
            payloads = [d[2] for d in dets]
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            payloads = []

        active_tracks = self.tl_tracker.update(boxes, scores, payloads)
        active_ids = {t.track_id for t in self.tl_tracker.tracks}
        for stale in list(self._tl_fsms.keys()):
            if stale not in active_ids:
                del self._tl_fsms[stale]

        results: List[TrafficLightResult] = []
        for trk in active_tracks:
            x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw, x2), min(fh, y2)
            crop = frame_bgr[y1:y2, x1:x2]
            halo_state, halo_conf, halo_ok, cls_tag = self.classifier.classify_traffic(crop)

            # Two-stage fusion: S2TLD YOLO11s + optional 2nd-stage MobileNetV3 + Optical Halo cross-check
            yolo_cname = str(trk.payload or "").strip().upper()
            if self.using_custom_tl and yolo_cname in ("RED", "YELLOW", "GREEN", "OFF"):
                if cls_tag.startswith("mobilenetv3") and halo_conf >= 0.70 and halo_state == yolo_cname:
                    raw_state = yolo_cname
                    cls_conf = round(0.5 * (float(trk.score) + halo_conf), 3)
                    halo_verified = True
                    src_tag = "s2tld_yolo11s+mobilenetv3+halo"
                elif cls_tag.startswith("mobilenetv3") and halo_conf >= 0.85 and float(trk.score) < 0.55:
                    raw_state = halo_state
                    cls_conf = halo_conf
                    halo_verified = bool(halo_ok)
                    src_tag = "mobilenetv3_refine"
                else:
                    raw_state = yolo_cname
                    cls_conf = round(float(trk.score), 3)
                    halo_verified = bool(halo_ok and (halo_state == yolo_cname))
                    src_tag = "s2tld_yolo11s+halo"
            else:
                raw_state = halo_state
                cls_conf = halo_conf
                halo_verified = halo_ok
                src_tag = cls_tag

            fsm = self._tl_fsms.get(trk.track_id)
            if fsm is None:
                fsm = TrafficLightFSM(debounce_s=self.tl_debounce_s, occlusion_timeout_s=self.tl_occ_timeout_s)
                self._tl_fsms[trk.track_id] = fsm
            confirmed = fsm.update(ts, raw_state)

            results.append(
                TrafficLightResult(
                    track_id=trk.track_id,
                    bbox=(x1, y1, x2, y2),
                    det_score=round(trk.score, 3),
                    raw_state=raw_state,
                    confirmed_state=confirmed,
                    cls_score=cls_conf,
                    halo_verified=halo_verified,
                    source_tag=src_tag,
                )
            )
        return results

    def _process_stack_lights(self, frame_bgr: np.ndarray, ts: float) -> List[StackLightResult]:
        fh, fw = frame_bgr.shape[:2]
        targets: List[Tuple[str, str, Tuple[int, int, int, int], List[str]]] = []

        # 1. If a custom YOLO stack-light detector is deployed, re-localize every 6 ticks (bolted-down machine lamps)
        self._st_tick_count += 1
        if self.st_detector is not None:
            if not self._cached_st_targets or (self._st_tick_count % 6 == 1):
                raw = self.st_detector.detect(frame_bgr, conf_threshold=self.st_conf)
                raw.sort(key=lambda item: float(item[0][0]))
                found = []
                for idx, (box, score, cid, cname) in enumerate(raw):
                    bbox = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                    found.append((f"MACHINE_{idx+1:02d}", f"产线机台塔灯#{idx+1}", bbox, ["RED", "YELLOW", "GREEN"]))
                if found:
                    self._cached_st_targets = found
                else:
                    # Detector lost target (e.g. occlusion!) -> clear cache so fixed ROI occlusion check triggers Fail-Safe!
                    self._cached_st_targets = []
            targets = list(self._cached_st_targets)

        # 2. Fixed-camera industrial Machine ROI bindings (standard factory deployment)
        if not targets:
            for item in self.fixed_rois:
                bn = item["bbox_norm"]
                bbox = (int(bn[0] * fw), int(bn[1] * fh), int(bn[2] * fw), int(bn[3] * fh))
                targets.append((str(item["id"]), str(item.get("name", item["id"])), bbox, list(item.get("tiers", ["RED", "YELLOW", "GREEN"]))))

        results: List[StackLightResult] = []
        for mid, mname, bbox, tiers in targets:
            if mid not in self._stack_fsms:
                self._stack_fsms[mid] = {
                    c.upper(): StackLightChannelFSM(**self._fsm_params) for c in tiers
                }

            occluded, per_tier = self.classifier.classify_stack(frame_bgr, bbox, tiers, self.st_on_thresh)
            channels: Dict[str, LampChannelStatus] = {}
            active_parts: List[str] = []
            unknown_count = 0

            for c_raw in tiers:
                c = c_raw.upper()
                is_on_raw, prob = per_tier.get(c, (None, 0.0))
                fsm_st = self._stack_fsms[mid][c].update(ts, None if occluded else is_on_raw)
                channels[c] = LampChannelStatus(
                    color=c,
                    is_on_raw=None if occluded else is_on_raw,
                    probability=prob,
                    state=fsm_st.state,
                    blink_hz=fsm_st.blink_hz,
                    duty_cycle=fsm_st.duty_cycle,
                )
                if fsm_st.state == "UNKNOWN":
                    unknown_count += 1
                elif fsm_st.state == "STEADY_ON":
                    active_parts.append(f"{c}:常亮")
                elif fsm_st.state in ("BLINK_SLOW", "BLINK_FAST"):
                    tag = "快闪" if fsm_st.state == "BLINK_FAST" else "慢闪"
                    active_parts.append(f"{c}:{tag}({fsm_st.blink_hz:.1f}Hz)")

            if unknown_count == len(tiers):
                summary = "UNKNOWN(遮挡/异常兜底)"
            elif active_parts:
                summary = " + ".join(active_parts)
            else:
                summary = "ALL OFF(全灭)"

            results.append(
                StackLightResult(
                    machine_id=mid,
                    machine_name=mname,
                    bbox=bbox,
                    occluded=occluded,
                    channels=channels,
                    summary_label=summary,
                )
            )
        return results
