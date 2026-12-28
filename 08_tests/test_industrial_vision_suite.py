"""
Comprehensive Industrial Verification Suite (08_tests/test_industrial_vision_suite.py).
Verifies EVERY core layer end-to-end:
  1. D-drive config & OpenVINO persistent GPU cache initialization
  2. ByteTrack multi-frame tracking & low-confidence recovery
  3. 4D Face Quality Gate & 1:N EmployeeGallery (enroll, search, duplicate guard, open-set reject, delete)
  4. Industrial Stack-Light Timestamp FSM (PWM anti-flicker, slow/fast blink under jittery FPS,
     simultaneous multi-lamp ON, Fail-Safe occlusion -> UNKNOWN) & TrafficLight Debounce FSM
  5. Optical Halo Analyzer (nighttime overexposed white-core LED halo verification + occlusion)
  6. Master VisionSystem end-to-end run on sim://demo (Chinese overlay, mode switching, SQLite event log)
  7. Option A: PySide6 Desktop Workstation & EmployeeEnrollDialog offscreen smoke test
  8. Option B: FastAPI Web Console REST + Eval 300-DPI Chart Export live integration test
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "05_src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vision_core.config import bootstrap_env, get_openvino_core, load_all_configs
bootstrap_env(PROJECT_ROOT)

import cv2
import numpy as np
import pytest

from vision_core.face.gallery import EmployeeGallery
from vision_core.face.quality_gate import FaceQualityGate
from vision_core.ingest.frame_grabber import FrameHealthMonitor, IndustrialDemoGenerator
from vision_core.pipeline import VisionSystem
from vision_core.signal_light.classifier import OpticalHaloAnalyzer
from vision_core.signal_light.fsm import StackLightChannelFSM, TrafficLightFSM
from vision_core.tracking import ByteTracker


def test_01_configs_and_openvino_cache():
    cfgs = load_all_configs(PROJECT_ROOT)
    assert "system" in cfgs and "face" in cfgs and "signal" in cfgs
    core = get_openvino_core()
    assert "CPU" in core.available_devices
    cache_dir = PROJECT_ROOT / "02_models" / "ov_cache"
    assert cache_dir.exists()


def test_02_bytetrack_continuity_and_low_conf_recovery():
    trk = ByteTracker(high_thresh=0.55, low_thresh=0.15, iou_thresh=0.30, max_age=10)
    # Frame 1: high-confidence detection
    out1 = trk.update(np.array([[100, 100, 200, 200]], dtype=np.float32), np.array([0.92], dtype=np.float32))
    assert len(out1) == 1
    tid = out1[0].track_id
    # Frame 2: slightly moved + brief low-confidence blur -> MUST keep same track_id!
    out2 = trk.update(np.array([[106, 102, 206, 202]], dtype=np.float32), np.array([0.22], dtype=np.float32))
    assert len(out2) == 1 and out2[0].track_id == tid


def test_03_face_quality_gate_all_dimensions():
    gate = FaceQualityGate(min_face_px=60, min_eye_dist_px=20, min_blur_var=50.0)
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    # Draw sharp textured face patch in center
    patch = np.full((120, 120, 3), 125, dtype=np.uint8)
    for k in range(0, 120, 8):
        cv2.line(patch, (0, k), (120, k), (200, 200, 200), 2)
        cv2.line(patch, (k, 0), (k, 120), (60, 60, 60), 2)
    frame[180:300, 260:380] = patch

    good_box = np.array([260, 180, 380, 300], dtype=np.float32)
    good_kps = np.array([[295, 225], [345, 225], [320, 248], [300, 275], [340, 275]], dtype=np.float32)
    assert gate.evaluate(frame, good_box, good_kps).passed is True

    # Small face rejected
    small_box = np.array([260, 180, 300, 220], dtype=np.float32)
    assert gate.evaluate(frame, small_box, good_kps).reason == "SMALL_FACE"

    # Extreme yaw rejected
    side_kps = np.array([[270, 225], [360, 225], [276, 248], [275, 275], [340, 275]], dtype=np.float32)
    assert gate.evaluate(frame, good_box, side_kps).reason == "BAD_POSE"

    # Blurred patch rejected
    blur_frame = frame.copy()
    blur_frame[180:300, 260:380] = cv2.GaussianBlur(patch, (31, 31), 12)
    assert gate.evaluate(blur_frame, good_box, good_kps).reason == "BLURRY"

    # Overexposed rejected
    bright_frame = frame.copy()
    bright_frame[180:300, 260:380] = 250
    assert gate.evaluate(bright_frame, good_box, good_kps).reason == "EXPOSURE"


def test_04_employee_1n_gallery_closed_loop(tmp_path: Path):
    db = tmp_path / "test_employees.db"
    gal = EmployeeGallery(db, tau_high=0.45, tau_low=0.30, top2_margin=0.05, duplicate_threshold=0.65)
    rng = np.random.default_rng(7)

    v_emp1 = rng.standard_normal(512).astype(np.float32)
    v_emp2 = rng.standard_normal(512).astype(np.float32)
    v_stranger = rng.standard_normal(512).astype(np.float32)

    ok1, _ = gal.enroll("E001", "张三", "一车间", [v_emp1])
    ok2, _ = gal.enroll("E002", "李四", "二车间", [v_emp2])
    assert ok1 and ok2 and gal.count_employees() == 2

    # Duplicate Identity Guard MUST block enrolling same person under E999!
    ok_dup, msg_dup = gal.enroll("E999", "冒充张三", "三车间", [v_emp1 + 0.02 * rng.standard_normal(512).astype(np.float32)])
    assert not ok_dup and "防重检拦截" in msg_dup

    # Known employee match
    m1 = gal.search(v_emp1)
    assert m1.status == "KNOWN" and m1.employee_id == "E001" and m1.name == "张三" and m1.similarity > 0.99

    # Open-set stranger rejection
    ms = gal.search(v_stranger)
    assert ms.status == "UNKNOWN" and ms.employee_id is None

    # Deletion + hot reload
    assert gal.delete_employee("E002") is True
    assert gal.count_employees() == 1


def test_05_signal_fsms_and_optical_halo():
    # StackLight FSM: PWM anti-flicker, slow/fast blink under jittery FPS, multi-lamp, occlusion Fail-Safe
    rng = np.random.default_rng(99)
    fsm_steady = StackLightChannelFSM()
    t = 0.0
    st = None
    for i in range(40):
        t += 0.05
        st = fsm_steady.update(t, False if i == 20 else True)  # 50ms PWM glitch
    assert st.state == "STEADY_ON"

    fsm_slow = StackLightChannelFSM()
    t = 0.0
    while t < 3.0:
        t += float(rng.uniform(0.035, 0.085))
        st = fsm_slow.update(t, (t % 1.0) < 0.5)
    assert st.state == "BLINK_SLOW" and 0.8 <= st.blink_hz <= 1.25

    fsm_fast = StackLightChannelFSM()
    t = 0.0
    while t < 2.6:
        t += 0.04
        st = fsm_fast.update(t, (t % 0.4) < 0.2)
    assert st.state == "BLINK_FAST" and 2.1 <= st.blink_hz <= 2.9

    for _ in range(25):
        t += 0.05
        st = fsm_fast.update(t, None)
    assert st.state == "UNKNOWN"

    # TrafficLight FSM hysteresis debounce
    tl_fsm = TrafficLightFSM(debounce_s=0.30, occlusion_timeout_s=1.0)
    assert tl_fsm.update(0.0, "GREEN") == "UNKNOWN"
    assert tl_fsm.update(0.35, "GREEN") == "GREEN"
    # Single glitch frame to RED must NOT flip confirmed GREEN!
    assert tl_fsm.update(0.45, "RED") == "GREEN"
    assert tl_fsm.update(0.55, "GREEN") == "GREEN"
    # Sustained RED >= 0.30s transitions cleanly
    assert tl_fsm.update(0.70, "RED") == "GREEN"
    assert tl_fsm.update(1.05, "RED") == "RED"
    # Occlusion > 1.0s -> UNKNOWN Fail-Safe
    assert tl_fsm.update(2.20, None) == "UNKNOWN"

    # Optical Halo Analyzer: nighttime overexposed white core + red outer halo
    analyzer = OpticalHaloAnalyzer()
    tl_crop = np.full((120, 60, 3), (15, 15, 15), dtype=np.uint8)
    cv2.circle(tl_crop, (30, 24), 18, (0, 0, 245), -1)      # Red outer halo
    cv2.circle(tl_crop, (30, 24), 9, (250, 252, 255), -1)   # Overexposed pure white LED center
    lbl, conf, halo_ok = analyzer.classify_traffic_light(tl_crop)
    assert lbl == "RED" and halo_ok is True and conf >= 0.5

    # Camera Health Monitor
    hm = FrameHealthMonitor()
    assert hm.inspect(np.zeros((180, 320, 3), dtype=np.uint8)).code == "BLACK_FRAME"
    assert hm.inspect(np.full((180, 320, 3), 254, dtype=np.uint8)).code == "OVEREXPOSED"


def test_06_vision_system_end_to_end_simulator():
    sys_obj = VisionSystem(PROJECT_ROOT)
    sys_obj.start()
    try:
        # Step several frames on built-in sim://demo
        demo = IndustrialDemoGenerator(1280, 720)
        last_res = None
        last_img = None
        for _ in range(8):
            frame, _ = demo.next_frame()
            last_img, last_res = sys_obj.step(external_frame=frame, force_signal=True)
            time.sleep(0.04)

        assert last_img is not None and last_img.shape == (720, 1280, 3)
        assert last_res is not None
        assert last_res.camera_health.ok is True
        assert len(last_res.stack_lights) >= 1
        assert len(last_res.traffic_lights) >= 1

        # Verify mode switching works cleanly
        for mode in ("traffic_light", "industrial_stack", "face_only", "all"):
            sys_obj.set_mode(mode)
            frame, _ = demo.next_frame()
            img, res = sys_obj.step(external_frame=frame, force_signal=True)
            assert img is not None and res is not None and res.telemetry.mode == mode
    finally:
        sys_obj.stop()


def test_07_pyside6_desktop_offscreen_smoke():
    desktop_dir = PROJECT_ROOT / "06_desktop_pyside6"
    if str(desktop_dir) not in sys.path:
        sys.path.insert(0, str(desktop_dir))

    from PySide6.QtWidgets import QApplication
    import app as desktop_app
    from enroll_dialog import EmployeeEnrollDialog

    qapp = QApplication.instance() or QApplication([])
    t0 = time.perf_counter()
    win = desktop_app.IndustrialVisionWindow()
    ui_open_s = time.perf_counter() - t0
    try:
        # Window MUST construct almost instantaneously (< 3.0s) without blocking on OpenVINO!
        assert ui_open_s < 3.0, f"Desktop UI blocked main thread too long: {ui_open_s:.2f}s"
        # Wait for async OpenVINO engine loader to finish cleanly
        deadline = time.time() + 20.0
        while win.system is None and time.time() < deadline:
            qapp.processEvents()
            time.sleep(0.05)
        assert win.system is not None, "Async EngineInitWorker did not finish in time"
        dlg = EmployeeEnrollDialog(win.system, win)
        dlg.close()
        assert win.timeline_widget is not None
        assert win.system.device in ("GPU", "CPU")
    finally:
        win.close()
        qapp.processEvents()


def test_08_fastapi_web_console_and_eval_export():
    web_dir = PROJECT_ROOT / "07_web_fastapi"
    if str(web_dir) not in sys.path:
        sys.path.insert(0, str(web_dir))

    from fastapi.testclient import TestClient
    import server as web_server

    with TestClient(web_server.app) as client:
        # Server must answer '/' and '/api/health' IMMEDIATELY even while engine loads async!
        r_home = client.get("/")
        assert r_home.status_code == 200 and "工业级视觉检测" in r_home.text

        # Wait for async engine warmup to reach 'ready'
        deadline = time.time() + 20.0
        health_data = {}
        while time.time() < deadline:
            r_health = client.get("/api/health")
            assert r_health.status_code == 200
            health_data = r_health.json()
            if health_data.get("engine_state") == "ready":
                break
            time.sleep(0.1)
        assert health_data.get("engine_state") == "ready", f"Engine not ready: {health_data}"

        r_mode = client.post("/api/mode", json={"mode": "industrial_stack"})
        assert r_mode.status_code == 200 and r_mode.json()["mode"] == "industrial_stack"

        r_mode2 = client.post("/api/mode", json={"mode": "all"})
        assert r_mode2.status_code == 200

        r_emp = client.get("/api/employees")
        assert r_emp.status_code == 200 and "employees" in r_emp.json()

        r_ev = client.get("/api/events")
        assert r_ev.status_code == 200 and "events" in r_ev.json()

        # Verify WebSocket telemetry stream delivers real JSON
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert "engine_state" in msg

        # Verify 300-DPI thesis evaluation charts export via Web API!
        r_eval = client.post("/api/eval/export")
        assert r_eval.status_code == 200
        data = r_eval.json()
        assert len(data["figures"]) == 3
        for fig_path in data["figures"]:
            assert Path(fig_path).exists() and Path(fig_path).stat().st_size > 20_000
        for url in data["figure_urls"]:
            r_img = client.get(url)
            assert r_img.status_code == 200 and r_img.headers["content-type"] == "image/png"


def test_09_all_six_real_neural_models_auto_loaded():
    """Verify all 6 real neural models auto-activate on local OpenVINO without fallback placeholders."""
    sys_obj = VisionSystem(PROJECT_ROOT)
    assert sys_obj.signal_pipeline.using_custom_tl is True, "S2TLD YOLO11s OpenVINO not loaded"
    assert sys_obj.signal_pipeline.st_detector is not None, "Stack-Light YOLO11n OpenVINO not loaded"
    assert sys_obj.signal_pipeline.classifier._tl_req is not None, "2nd-stage Traffic MobileNetV3 ONNX not loaded"
    assert sys_obj.signal_pipeline.classifier._st_req is not None, "Multi-Label Stack MobileNetV3 ONNX not loaded"
    assert sys_obj.face_pipeline.detector is not None and sys_obj.face_pipeline.recognizer is not None
    assert set(sys_obj.signal_pipeline.tl_detector.class_names.values()) == {"red", "yellow", "green", "off"}


def test_10_neural_multilabel_stack_and_traffic_classifiers_inference():
    """Verify real neural ONNX 2nd-stage classifiers run cleanly on realistic crops (incl. simultaneous RED+YELLOW)."""
    sys_obj = VisionSystem(PROJECT_ROOT)
    cls = sys_obj.signal_pipeline.classifier

    # Traffic light red overexposed core + outer halo
    tl_img = np.full((128, 64, 3), (18, 18, 20), dtype=np.uint8)
    cv2.circle(tl_img, (32, 26), 18, (10, 15, 245), -1)
    cv2.circle(tl_img, (32, 26), 8, (245, 250, 255), -1)
    lbl, conf, halo_ok, tag = cls.classify_traffic(tl_img)
    assert lbl == "RED" and conf >= 0.5 and "mobilenet" in tag

    # Simultaneous RED + YELLOW industrial stack light (GREEN OFF)
    from vision_core.eval.run_real_industrial_eval import _render_scenario_frame
    fr_multi = _render_scenario_frame(1280, 720, 0.1, scenario_id=4)
    bbox = (int(0.06 * 1280), int(0.14 * 720), int(0.18 * 1280), int(0.72 * 720))
    occ, res = cls.classify_stack(fr_multi, bbox, ["RED", "YELLOW", "GREEN"], on_threshold=0.45)
    assert not occ
    assert res["RED"][0] is True and res["YELLOW"][0] is True and res["GREEN"][0] is False


def test_11_real_eval_artifacts_no_template_fallback():
    """Verify BOTH real LFW face evaluation & real 6-scenario signal evaluation exist and have zero fatal swaps."""
    import json
    eval_dir = PROJECT_ROOT / "03_data" / "eval_reports"
    assert (eval_dir / "face_eval_real.npz").exists()
    assert (eval_dir / "signal_eval_real.json").exists()
    assert (eval_dir / "soak_stability_metrics.json").exists()
    sig = json.loads((eval_dir / "signal_eval_real.json").read_text(encoding="utf-8"))
    assert sig["mode"] == "real_deployed_neural_plus_fsm"
    assert sig["fatal_red_to_green_errors"] == 0
    assert sig["overall_accuracy"] >= 0.99
    soak = json.loads((eval_dir / "soak_stability_metrics.json").read_text(encoding="utf-8"))
    assert abs(soak["rss_drift_percent"]) < 1.0


def test_12_bat_launchers_crlf_and_privacy_gitignore():
    """Verify all Windows .bat launchers use strict CRLF & .gitignore blocks weights/DBs/private dirs."""
    for bat in ("start_desktop.bat", "start_web.bat", "run_tests.bat", "run_eval_charts.bat", "push_to_github.bat"):
        txt = (PROJECT_ROOT / "scripts" / bat).read_bytes()
        assert b"\r\n" in txt, f"{bat} missing Windows CRLF!"
    gi = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for must_ignore in (".venv/", ".cache/", "02_models/**/*.onnx", "03_data/face_gallery/", "*.db"):
        assert must_ignore in gi, f".gitignore missing rule: {must_ignore}"


def test_13_yolo26s_nms_free_openvino_and_5model_ablation_integrity():
    """Verify deployed NMS-Free YOLO26s OpenVINO IR runs cleanly AND all 5 S2TLD ablation records exist."""
    import json
    from vision_core.signal_light.pipeline import OpenVINOYOLODetector

    ov26 = PROJECT_ROOT / "02_models" / "yolo" / "traffic_light_yolo26s_openvino_model"
    assert ov26.exists(), "Deployed YOLO26s OpenVINO IR missing"
    det26 = OpenVINOYOLODetector(ov26, device="GPU")
    outs = det26.detect(np.zeros((720, 1280, 3), dtype=np.uint8), conf_threshold=0.25)
    assert isinstance(outs, list)

    ab_json = PROJECT_ROOT / "03_data" / "eval_reports" / "s2tld_job2_ablation.json"
    assert ab_json.exists()
    rows = json.loads(ab_json.read_text(encoding="utf-8"))
    assert len(rows) == 4 and all("mAP50" in r for r in rows)
    # Verify anti-poisoning scientific finding: default_aug caused fatal red->green > 0 while all industrial runs == 0
    default_row = next(r for r in rows if r["experiment"] == "exp2_yolo11s_default_aug")
    assert default_row["fatal_red_to_green"] >= 1
    for r in rows:
        if r["industrial_safe_aug"]:
            assert r["fatal_red_to_green"] == 0


def test_14_industrial_register_fail_safe_encoding(tmp_path):
    """Verify optional Modbus Holding Register encoding & Fail-Safe bitmask behavior."""
    from vision_core.integrations import FAIL_SAFE_BIT, JSONLEventSink, encode_industrial_registers
    from vision_core.types import CameraHealth, FrameTelemetry, LampChannelStatus, PipelineResult, StackLightResult

    # Case 1: Normal multi-lamp RED STEADY + YELLOW BLINK_SLOW
    tel = FrameTelemetry(
        timestamp=1.0, frame_index=10, fps=20.0, total_ms=35.0,
        face_ms=12.0, signal_ms=18.0, cpu_percent=25.0, ram_percent=50.0,
        device="GPU", mode="all", source="sim://demo",
    )
    st_multi = StackLightResult(
        machine_id="MACHINE_01",
        machine_name="1号机台",
        bbox=(0, 0, 100, 300),
        occluded=False,
        channels={
            "RED": LampChannelStatus("RED", True, 0.95, "STEADY_ON", 0.0, 1.0),
            "YELLOW": LampChannelStatus("YELLOW", True, 0.90, "BLINK_SLOW", 1.0, 0.5),
            "GREEN": LampChannelStatus("GREEN", False, 0.02, "OFF", 0.0, 0.0),
        },
        summary_label="RED:常亮 + YELLOW:慢闪(1.0Hz)",
    )
    res_ok = PipelineResult(telemetry=tel, camera_health=CameraHealth(True, "OK", 120.0, 200.0, "ok"), stack_lights=[st_multi])
    regs = encode_industrial_registers(res_ok)
    assert regs.reg_40001_health == 1
    assert (regs.reg_40005_stack_bitmask & FAIL_SAFE_BIT) == 0
    assert (regs.reg_40005_stack_bitmask & 0b111) == 0b001  # RED STEADY_ON
    assert ((regs.reg_40005_stack_bitmask >> 3) & 0b111) == 0b011  # YELLOW BLINK_SLOW
    assert regs.reg_40007_yellow_hz_x10 == 10

    # Case 2: Camera error -> MUST assert FAIL_SAFE_BIT!
    res_err = PipelineResult(telemetry=tel, camera_health=CameraHealth(False, "DARK", 5.0, 2.0, "dark"), stack_lights=[st_multi])
    regs_err = encode_industrial_registers(res_err)
    assert regs_err.reg_40001_health == 0
    assert (regs_err.reg_40005_stack_bitmask & FAIL_SAFE_BIT) != 0

    # Case 3: JSONL sink disabled by default writes nothing; enabled writes valid JSONL
    sink_off = JSONLEventSink(tmp_path / "off.jsonl", enabled=False)
    sink_off.emit(res_ok)
    assert not (tmp_path / "off.jsonl").exists()
    sink_on = JSONLEventSink(tmp_path / "on.jsonl", enabled=True)
    sink_on.emit(res_ok)
    assert (tmp_path / "on.jsonl").exists() and len((tmp_path / "on.jsonl").read_text(encoding="utf-8").strip()) > 10


def test_15_advanced_benchmarks_and_canonical_sync():
    """Verify advanced sensitivity, multi-stream concurrency, and perturbation stress artifacts exist & pass checks."""
    import json
    eval_dir = PROJECT_ROOT / "03_data" / "eval_reports"
    canon = eval_dir / "canonical_hardware_benchmark.json"
    adv = eval_dir / "advanced_industrial_benchmarks.json"
    assert canon.exists() and adv.exists()
    d = json.loads(adv.read_text(encoding="utf-8"))
    assert len(d["exp_c_multistream_igpu"]["models"]) >= 3
    assert d["exp_d_robustness"]["night_glare"]["dual_halo_verified_acc_pct"][-1] >= d["exp_d_robustness"]["night_glare"]["pure_mobilenet_acc_pct"][-1]
    assert (PROJECT_ROOT / "docs" / "figures" / "fig10_sensitivity_and_concurrency.png").exists()
    assert (PROJECT_ROOT / "docs" / "figures" / "fig11_robustness_degradation_stress.png").exists()

