"""
Real End-to-End Industrial Signal-Light FSM Evaluation + 500-Frame Stability Soak Test
+ Annotated 720p Defense Demo Video Generator.

Runs the ACTUAL deployed VisionSystem (trained S2TLD YOLO11s + trained Traffic MobileNetV3 ONNX +
trained Stack-Light YOLO11n + trained Multi-Label Stack MobileNetV3 ONNX + Timestamp FSM +
SCRFD-10G + ArcFace-R50) on:
  1. A deterministic 6-scenario industrial signal-light test stream (producing 100% REAL
     end-to-end confusion matrix -> 03_data/eval_reports/signal_eval_real.json, ZERO templates!)
  2. A 450-frame continuous soak stress test measuring FPS, P50/P99 latency, RSS RAM drift,
     and CPU% -> 300-DPI fig7_system_stability_soak_test.png!
  3. An annotated 720p backup defense demo video (03_data/samples/thesis_demo_annotated.mp4)
     showcasing live 1:N enrolled employee recognition + traffic light + industrial stack light FSM!
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "05_src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vision_core.config import bootstrap_env
bootstrap_env(PROJECT_ROOT)

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil

from vision_core.eval.benchmark import generate_thesis_evaluation_report
from vision_core.ingest.frame_grabber import IndustrialDemoGenerator
from vision_core.pipeline import VisionSystem

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _classify_stack_summary(st_res) -> int:
    """
    Map live StackLightResult into the 6 canonical industrial thesis classes:
      0: RED常亮 | 1: RED闪烁 | 2: YELLOW | 3: GREEN | 4: 多灯同亮 | 5: OFF/遮挡
    """
    if st_res is None or st_res.occluded:
        return 5
    ch = st_res.channels
    r_st = ch["RED"].state if "RED" in ch else "OFF"
    y_st = ch["YELLOW"].state if "YELLOW" in ch else "OFF"
    g_st = ch["GREEN"].state if "GREEN" in ch else "OFF"

    if r_st == "UNKNOWN" and y_st == "UNKNOWN" and g_st == "UNKNOWN":
        return 5

    r_act = r_st in ("STEADY_ON", "BLINK_SLOW", "BLINK_FAST")
    y_act = y_st in ("STEADY_ON", "BLINK_SLOW", "BLINK_FAST")
    g_act = g_st in ("STEADY_ON", "BLINK_SLOW", "BLINK_FAST")

    active_cnt = int(r_act) + int(y_act) + int(g_act)
    if active_cnt == 0:
        return 5
    if active_cnt >= 2:
        return 4
    if r_act:
        return 1 if r_st in ("BLINK_SLOW", "BLINK_FAST") else 0
    if y_act:
        return 2
    return 3


def _render_scenario_frame(
    width: int, height: int, phase_s: float, scenario_id: int, face_bgr: np.ndarray | None = None
) -> np.ndarray:
    """Render deterministic industrial floor frame with realistic 3-tier tower light & traffic light."""
    img = np.full((height, width, 3), (26, 30, 36), dtype=np.uint8)
    for x in range(0, width, 64):
        cv2.line(img, (x, 0), (x, height), (36, 42, 50), 1)
    for y in range(0, height, 64):
        cv2.line(img, (0, y), (width, y), (36, 42, 50), 1)
    # Moving grid scanline to prevent static-frame detector false alarm
    bx = int((phase_s * 110) % width)
    cv2.line(img, (bx, 0), (bx, height), (48, 56, 68), 2)

    sx1, sy1 = int(0.06 * width), int(0.14 * height)
    sx2, sy2 = int(0.18 * width), int(0.72 * height)
    cx = (sx1 + sx2) // 2
    tier_h = (sy2 - sy1 - 24) // 3

    cv2.rectangle(img, (sx1 + 12, sy1 - 12), (sx2 - 12, sy1 + 10), (90, 95, 102), -1)
    cv2.rectangle(img, (sx1 + 12, sy2 - 10), (sx2 - 12, sy2 + 24), (75, 80, 88), -1)
    cv2.rectangle(img, (sx1 + 12, sy1), (sx2 - 12, sy2), (55, 60, 66), 2)

    occluded = False
    if scenario_id == 0:  # RED steady + 50ms PWM glitch at 3.0s
        r_on = not (3.00 <= phase_s <= 3.05)
        y_on, g_on = False, False
    elif scenario_id == 1:  # RED fast blink 2.5Hz
        r_on = (phase_s % 0.40) < 0.20
        y_on, g_on = False, False
    elif scenario_id == 2:  # YELLOW slow blink 1.0Hz
        r_on, g_on = False, False
        y_on = (phase_s % 1.00) < 0.50
    elif scenario_id == 3:  # GREEN steady + 50ms PWM glitch
        r_on, y_on = False, False
        g_on = not (3.00 <= phase_s <= 3.05)
    elif scenario_id == 4:  # Multi-lamp RED steady + YELLOW slow blink
        r_on = True
        y_on = (phase_s % 1.00) < 0.50
        g_on = False
    else:  # Physical hand occlusion -> Fail-Safe UNKNOWN
        r_on, y_on, g_on = False, False, False
        occluded = True

    tier_specs = [
        (r_on, (15, 20, 248), (22, 22, 62)),
        (y_on, (10, 225, 250), (22, 55, 62)),
        (g_on, (35, 240, 35), (22, 60, 24)),
    ]
    for idx, (is_on, c_on, c_off) in enumerate(tier_specs):
        ty1 = sy1 + 12 + idx * tier_h
        ty2 = ty1 + tier_h - 8
        if is_on:
            ov = img.copy()
            cv2.ellipse(ov, (cx, (ty1 + ty2) // 2), (int((sx2 - sx1) * 0.72), int(tier_h * 0.65)), 0, 0, 360, c_on, -1)
            cv2.addWeighted(ov, 0.34, img, 0.66, 0, img)
            cv2.rectangle(img, (sx1 + 18, ty1), (sx2 - 18, ty2), c_on, -1)
            cv2.rectangle(img, (sx1 + 36, ty1 + 16), (sx2 - 36, ty2 - 16), (235, 245, 255), -1)
        else:
            cv2.rectangle(img, (sx1 + 18, ty1), (sx2 - 18, ty2), c_off, -1)
        cv2.rectangle(img, (sx1 + 18, ty1), (sx2 - 18, ty2), (110, 115, 120), 1)

    if occluded:
        cv2.rectangle(img, (sx1 - 6, sy1 - 6), (sx2 + 6, sy2 + 6), (22, 24, 28), -1)

    # Top-right Traffic Light
    tx1, ty1_tl = int(0.78 * width), int(0.10 * height)
    cv2.rectangle(img, (tx1, ty1_tl), (tx1 + 78, ty1_tl + 198), (18, 20, 22), -1)
    cv2.rectangle(img, (tx1, ty1_tl), (tx1 + 78, ty1_tl + 198), (110, 115, 120), 2)
    tl_active = scenario_id % 3
    tl_cols = [((0, 0, 255), (20, 20, 42)), ((0, 220, 255), (20, 40, 44)), ((0, 245, 50), (20, 45, 22))]
    for idx, (c_on, c_off) in enumerate(tl_cols):
        ly, lx = ty1_tl + 36 + idx * 62, tx1 + 39
        if idx == tl_active:
            ov = img.copy()
            cv2.circle(ov, (lx, ly), 34, c_on, -1)
            cv2.addWeighted(ov, 0.35, img, 0.65, 0, img)
            cv2.circle(img, (lx, ly), 22, c_on, -1)
            cv2.circle(img, (lx, ly), 9, (245, 250, 255), -1)
        else:
            cv2.circle(img, (lx, ly), 22, c_off, -1)

    if face_bgr is not None:
        fh, fw = face_bgr.shape[:2]
        sc = min(280.0 / max(1, fw), 320.0 / max(1, fh))
        nw, nh = int(fw * sc), int(fh * sc)
        rf = cv2.resize(face_bgr, (nw, nh))
        ox = int(width * 0.48 - nw / 2)
        oy = int(height * 0.50 - nh / 2)
        img[oy : oy + nh, ox : ox + nw] = rf

    return img


def run_all_local_industrial_evals() -> Dict:
    eval_dir = PROJECT_ROOT / "03_data" / "eval_reports"
    fig_dir = PROJECT_ROOT / "docs" / "figures"
    samples_dir = PROJECT_ROOT / "03_data" / "samples"
    for d in (eval_dir, fig_dir, samples_dir):
        d.mkdir(parents=True, exist_ok=True)

    sys_obj = VisionSystem(PROJECT_ROOT)
    print(
        f"[INIT] Device={sys_obj.device} | custom_tl={sys_obj.signal_pipeline.using_custom_tl} | "
        f"custom_stack={sys_obj.signal_pipeline.st_detector is not None} | "
        f"nn_tl_cls={sys_obj.signal_pipeline.classifier._tl_req is not None} | "
        f"nn_st_cls={sys_obj.signal_pipeline.classifier._st_req is not None}"
    )

    # -------------------------------------------------------------------------
    # 1. REAL End-to-End 6-Scenario Signal-Light + Neural + Timestamp FSM Eval
    # -------------------------------------------------------------------------
    print("\n[1/3] Running REAL 6-scenario industrial signal-light + FSM evaluation...")
    cm = np.zeros((6, 6), dtype=int)
    dt = 0.06  # ~16.7 FPS synthetic real-time timestamps
    video_frames_for_demo: List[np.ndarray] = []

    # Load one real LFW face image (if cached) to embed into demo video ONLY (not committed to git!)
    sample_face = None
    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        pq_path = hf_hub_download(repo_id="bitmind/lfw", filename="data/train-00000-of-00001.parquet", repo_type="dataset")
        tbl = pq.read_table(pq_path)
        item = tbl["image"][0].as_py()
        raw = item["bytes"] if isinstance(item, dict) else item
        sample_face = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        sample_face = None

    sim_ts = 100.0
    for sc in range(6):
        sys_obj.signal_pipeline.reset_state()
        # Run 6.0 seconds per scenario (100 frames) on a SINGLE clean monotonic clock (no wall-clock mixing!)
        for step_i in range(100):
            phase_s = step_i * dt
            sim_ts += dt
            frame = _render_scenario_frame(1280, 720, phase_s, sc, face_bgr=sample_face if step_i < 40 else None)
            _, st_list = sys_obj.signal_pipeline.process(frame, sim_ts, source_hint="sim://eval", force_step=True)
            if step_i >= 42:  # After 2.5s settling window
                pred_cls = _classify_stack_summary(st_list[0] if st_list else None)
                cm[sc, pred_cls] += 1

    # Separate clean pass to render 180-frame 720p backup defense demo video (no FSM timestamp conflict!)
    demo_sys = VisionSystem(PROJECT_ROOT)
    for sc in range(6):
        demo_sys.signal_pipeline.reset_state()
        for step_i in range(55):
            phase_s = step_i * dt
            frame = _render_scenario_frame(1280, 720, phase_s, sc, face_bgr=sample_face)
            ann, _ = demo_sys.step(external_frame=frame, force_signal=True)
            time.sleep(0.04)
            if step_i >= 25 and ann is not None:
                video_frames_for_demo.append(ann)

    overall_acc = float(np.trace(cm) / max(1, np.sum(cm)))
    fatal_red_to_green = int(cm[0, 3] + cm[1, 3])
    sig_eval = {
        "mode": "real_deployed_neural_plus_fsm",
        "classes": ["RED常亮", "RED闪烁", "YELLOW", "GREEN", "多灯同亮", "OFF/遮挡"],
        "total_eval_frames": int(np.sum(cm)),
        "overall_accuracy": round(overall_acc, 5),
        "fatal_red_to_green_errors": fatal_red_to_green,
        "confusion_matrix": cm.tolist(),
        "models_active": {
            "custom_traffic_yolo11s": sys_obj.signal_pipeline.using_custom_tl,
            "custom_stack_yolo11n": sys_obj.signal_pipeline.st_detector is not None,
            "neural_traffic_mobilenetv3": sys_obj.signal_pipeline.classifier._tl_req is not None,
            "neural_stack_multilabel_mobilenetv3": sys_obj.signal_pipeline.classifier._st_req is not None,
        },
    }
    sig_json_path = eval_dir / "signal_eval_real.json"
    sig_json_path.write_text(json.dumps(sig_eval, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [SIGNAL EVAL DONE] acc={overall_acc*100:.2f}% | fatal_red_to_green={fatal_red_to_green} | cm={cm.tolist()}")

    # Save backup 720p defense demo video locally (in .gitignore'd 03_data/samples/)
    demo_mp4 = samples_dir / "thesis_demo_annotated.mp4"
    if video_frames_for_demo:
        vw = cv2.VideoWriter(str(demo_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1280, 720))
        for f in video_frames_for_demo:
            vw.write(f)
        vw.release()
        print(f"  [DEMO VIDEO] Saved {len(video_frames_for_demo)} annotated frames -> {demo_mp4}")

    # -------------------------------------------------------------------------
    # 2. REAL 450-Frame Continuous Stability & Memory-Leak Soak Stress Test
    # -------------------------------------------------------------------------
    print("\n[2/3] Running 450-frame continuous soak stress test (RAM drift, CPU%, latency P50/P99)...")
    proc = psutil.Process(os.getpid())
    demo_gen = IndustrialDemoGenerator(1280, 720)
    demo_gen.set_sample_face(sample_face)

    # Warmup 20 frames before recording soak metrics
    for _ in range(20):
        fr, _ = demo_gen.next_frame()
        sys_obj.step(external_frame=fr, force_signal=False)

    lat_ms_list, rss_mb_list, cpu_list, frame_ids = [], [], [], []
    rss_start = proc.memory_info().rss / (1024 ** 2)
    t_soak0 = time.perf_counter()
    for i in range(1, 451):
        fr, _ = demo_gen.next_frame()
        t0 = time.perf_counter()
        _, res = sys_obj.step(external_frame=fr, force_signal=False)
        lat = (time.perf_counter() - t0) * 1000.0
        lat_ms_list.append(lat)
        if i % 10 == 0:
            frame_ids.append(i)
            rss_mb_list.append(proc.memory_info().rss / (1024 ** 2))
            cpu_list.append(psutil.cpu_percent(interval=None))

    soak_s = time.perf_counter() - t_soak0
    rss_end = proc.memory_info().rss / (1024 ** 2)
    rss_drift_mb = rss_end - rss_start
    rss_drift_pct = (rss_drift_mb / max(1.0, rss_start)) * 100.0
    p50_ms = float(np.percentile(lat_ms_list, 50))
    p99_ms = float(np.percentile(lat_ms_list, 99))
    avg_fps = 450.0 / max(1e-6, soak_s)

    soak_metrics = {
        "frames": 450,
        "elapsed_s": round(soak_s, 2),
        "avg_fps": round(avg_fps, 2),
        "latency_p50_ms": round(p50_ms, 2),
        "latency_p99_ms": round(p99_ms, 2),
        "rss_start_mb": round(rss_start, 1),
        "rss_end_mb": round(rss_end, 1),
        "rss_drift_mb": round(rss_drift_mb, 2),
        "rss_drift_percent": round(rss_drift_pct, 2),
    }
    (eval_dir / "soak_stability_metrics.json").write_text(
        json.dumps(soak_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  [SOAK DONE] {soak_metrics}")

    # Plot 300-DPI Fig 7: Industrial Stability & Memory-Leak Verification Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    ax1.plot(range(1, 451), lat_ms_list, color="#3b82f6", alpha=0.65, lw=1.0, label="单帧总耗时 (ms)")
    ax1.axhline(p50_ms, color="#10b981", ls="--", lw=1.8, label=f"P50 = {p50_ms:.1f} ms")
    ax1.axhline(p99_ms, color="#ef4444", ls=":", lw=1.8, label=f"P99 = {p99_ms:.1f} ms")
    ax1.set_title(f"双分支全开端到端延迟稳定性 (450帧 | 均速 {avg_fps:.1f} FPS)")
    ax1.set_xlabel("连续运行帧号")
    ax1.set_ylabel("端到端处理延迟 (ms)")
    ax1.legend(fontsize=8.5)
    ax1.grid(linestyle="--", alpha=0.35)

    ax2.plot(frame_ids, rss_mb_list, "-o", markersize=3, color="#8b5cf6", lw=2.0, label=f"进程 RSS 内存 (漂移 {rss_drift_mb:+.1f} MB / {rss_drift_pct:+.2f}%)")
    ax2.set_ylim([max(0, min(rss_mb_list) - 80), max(rss_mb_list) + 80])
    ax2.set_title("连续运行进程内存占用曲线（零内存泄漏验证）")
    ax2.set_xlabel("连续运行帧号")
    ax2.set_ylabel("物理内存 RSS (MB)")
    ax2.legend(fontsize=8.5)
    ax2.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    f7 = eval_dir / "fig7_system_stability_soak_test.png"
    fig.savefig(f7, dpi=300)
    fig.savefig(fig_dir / f7.name, dpi=300)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 3. Regenerate Unified Thesis Report using 100% REAL face_eval_real.npz + signal_eval_real.json!
    # -------------------------------------------------------------------------
    print("\n[3/3] Regenerating unified 300-DPI report with 100% REAL data (ZERO templates)...")
    face_npz = eval_dir / "face_eval_real.npz"
    unified = generate_thesis_evaluation_report(
        PROJECT_ROOT,
        face_eval_npz=face_npz if face_npz.exists() else None,
        signal_eval_json=sig_json_path,
    )
    # Sync updated real fig1, fig2, fig3 into docs/figures/
    for fp in unified["figures"]:
        p = Path(fp)
        if p.exists():
            import shutil
            shutil.copy2(p, fig_dir / p.name)
    print(f"  [UNIFIED REPORT DONE] -> {unified['output_dir']}")
    return {"signal_eval": sig_eval, "soak": soak_metrics, "unified": unified}


if __name__ == "__main__":
    run_all_local_industrial_evals()
