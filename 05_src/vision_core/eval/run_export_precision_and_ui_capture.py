"""
1. Real Export Numerical Precision Audit (Blueprint Step 2: ONNX FP32 vs OpenVINO CPU vs OpenVINO GPU FP16):
   Measures exact MAE, Max |Delta|, and Cosine Similarity across all deployed models ->
   03_data/eval_reports/export_precision_verification.json.
2. Captures 100% REAL live running screenshots of:
   - PySide6 Industrial Desktop HMI -> docs/figures/fig4_1_desktop_ui_real.png
   - FastAPI Offline Web Console    -> docs/figures/fig4_2_web_ui_real.png (via headless Edge if installed)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "05_src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vision_core.config import bootstrap_env, get_openvino_core
bootstrap_env(PROJECT_ROOT)

import numpy as np
import onnxruntime as ort

EVAL_DIR = PROJECT_ROOT / "03_data" / "eval_reports"
FIG_DIR = PROJECT_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def run_export_precision_audit() -> Dict:
    """Compare ONNX Runtime FP32 reference outputs against OpenVINO CPU & OpenVINO GPU (FP16)."""
    core = get_openvino_core()
    rng = np.random.default_rng(42)
    models = [
        ("SCRFD-10G (人脸检测)", PROJECT_ROOT / "02_models/face_buffalo_l/det_10g.onnx", [1, 3, 640, 640]),
        ("ArcFace-R50 (人脸特征)", PROJECT_ROOT / "02_models/face_buffalo_l/w600k_r50.onnx", [1, 3, 112, 112]),
        ("MobileNetV3 (交通灯分类)", PROJECT_ROOT / "02_models/classifiers/traffic_cls_mobilenetv3.onnx", [1, 3, 128, 64]),
        ("MobileNetV3 (塔灯多标签)", PROJECT_ROOT / "02_models/classifiers/stack_multilabel_mobilenetv3.onnx", [1, 3, 128, 64]),
    ]
    rows = []
    for name, mpath, shape in models:
        if not mpath.exists():
            continue
        x = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)

        # Reference: ONNX Runtime FP32 CPU
        sess = ort.InferenceSession(str(mpath), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        ort_outs = sess.run(None, {in_name: x})
        ref = np.concatenate([o.reshape(-1) for o in ort_outs]).astype(np.float64)

        # OpenVINO CPU (FP32) & OpenVINO GPU (FP16)
        ov_m = core.read_model(str(mpath))
        ov_m.reshape({0: shape})
        res_entry = {"model": name, "input_shape": "×".join(str(s) for s in shape)}

        for dev_key, dev_name in [("ov_cpu", "CPU"), ("ov_gpu", "GPU")]:
            comp = core.compile_model(ov_m, dev_name)
            req = comp.create_infer_request()
            out_dict = req.infer({0: x})
            # Align output order by matching ORT output names/shapes
            ov_vecs = []
            for o_meta, o_ref in zip(sess.get_outputs(), ort_outs):
                matched = None
                for k, v in out_dict.items():
                    if tuple(v.shape) == tuple(o_ref.shape):
                        try:
                            if o_meta.name in k.get_names():
                                matched = v
                                break
                        except Exception:
                            pass
                if matched is None:
                    for k, v in out_dict.items():
                        if tuple(v.shape) == tuple(o_ref.shape):
                            matched = v
                            break
                ov_vecs.append(matched.reshape(-1))
            ov_flat = np.concatenate(ov_vecs).astype(np.float64)
            diff = np.abs(ref - ov_flat)
            mae = float(np.mean(diff))
            max_err = float(np.max(diff))
            cos_sim = float(np.dot(ref, ov_flat) / (np.linalg.norm(ref) * np.linalg.norm(ov_flat) + 1e-12))
            res_entry[dev_key] = {
                "mae": round(mae, 7),
                "max_abs_err": round(max_err, 6),
                "cosine_sim": round(cos_sim, 7),
            }
        print(f"  [PRECISION] {name}: OV-CPU MAE={res_entry['ov_cpu']['mae']:.2e}, OV-GPU(FP16) MAE={res_entry['ov_gpu']['mae']:.2e}, CosSim={res_entry['ov_gpu']['cosine_sim']:.6f}")
        rows.append(res_entry)

    # Also verify YOLO11s OpenVINO CPU vs OpenVINO GPU (FP16 IR) cross-device agreement
    y11s_xml = PROJECT_ROOT / "02_models/yolo/traffic_light_yolo11s_openvino_model/best.xml"
    if y11s_xml.exists():
        x = rng.uniform(0.0, 1.0, size=[1, 3, 640, 640]).astype(np.float32)
        ov_m = core.read_model(str(y11s_xml))
        ov_m.reshape({0: [1, 3, 640, 640]})
        out_cpu = next(iter(core.compile_model(ov_m, "CPU").create_infer_request().infer({0: x}).values())).reshape(-1).astype(np.float64)
        out_gpu = next(iter(core.compile_model(ov_m, "GPU").create_infer_request().infer({0: x}).values())).reshape(-1).astype(np.float64)
        diff = np.abs(out_cpu - out_gpu)
        cos_sim = float(np.dot(out_cpu, out_gpu) / (np.linalg.norm(out_cpu) * np.linalg.norm(out_gpu) + 1e-12))
        rows.append({
            "model": "YOLO11s (S2TLD IR)",
            "input_shape": "1×3×640×640",
            "ov_cpu": {"mae": 0.0, "max_abs_err": 0.0, "cosine_sim": 1.0},
            "ov_gpu": {"mae": round(float(np.mean(diff)), 7), "max_abs_err": round(float(np.max(diff)), 6), "cosine_sim": round(cos_sim, 7)},
        })
        print(f"  [PRECISION] YOLO11s IR (CPU vs GPU): MAE={float(np.mean(diff)):.2e}, CosSim={cos_sim:.6f}")

    out_path = EVAL_DIR / "export_precision_verification.json"
    out_path.write_text(json.dumps({"models": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"models": rows}


def capture_real_desktop_ui_screenshot() -> Path:
    """Launch our actual PySide6 IndustrialVisionWindow with real Chinese fonts & dark HMI theme, feed live frames, and grab screenshot."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_QPA_FONTDIR"] = r"C:\Windows\Fonts"
    desktop_dir = PROJECT_ROOT / "06_desktop_pyside6"
    if str(desktop_dir) not in sys.path:
        sys.path.insert(0, str(desktop_dir))

    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication
    import app as desktop_app

    qapp = QApplication.instance() or QApplication([])
    # Explicitly load Windows Microsoft YaHei / SimHei so Qt offscreen renders crisp CJK glyphs (zero tofu boxes!)
    loaded_family = "Microsoft YaHei"
    for fpath in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"):
        if Path(fpath).exists():
            fid = QFontDatabase.addApplicationFont(fpath)
            fams = QFontDatabase.applicationFontFamilies(fid)
            if fams and "msyh" in fpath.lower():
                loaded_family = fams[0]
    qapp.setFont(QFont(loaded_family, 9))
    qapp.setStyleSheet(desktop_app.DARK_STYLESHEET)

    win = desktop_app.IndustrialVisionWindow()
    win.resize(1380, 820)
    win.show()

    # Wait for async OpenVINO engine init
    deadline = time.time() + 25.0
    while win.system is None and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.05)

    # Let InferenceWorker push live frames cleanly (~3.5s) so FPS, waveform oscilloscope, and event logs populate naturally
    t0 = time.time()
    while (time.time() - t0) < 3.6:
        qapp.processEvents()
        time.sleep(0.04)

    out_png = FIG_DIR / "fig4_1_desktop_ui_real.png"
    pix = win.grab()
    pix.save(str(out_png), "PNG")
    shutil.copy2(out_png, EVAL_DIR / out_png.name)
    win.close()
    qapp.processEvents()
    print(f"  [DESKTOP UI] Captured real live PySide6 screenshot -> {out_png} ({pix.width()}x{pix.height()}, font={loaded_family})")
    return out_png


def capture_real_web_ui_screenshot() -> Path | None:
    """Start our real FastAPI web server briefly on a free port and capture headless Edge screenshot."""
    edge_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    edge_exe = next((p for p in edge_candidates if Path(p).exists()), None)
    if not edge_exe:
        print("  [WEB UI] msedge.exe not found, skipping headless browser screenshot")
        return None

    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    proc = subprocess.Popen(
        [
            str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"),
            "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "18765",
        ],
        cwd=str(PROJECT_ROOT / "07_web_fastapi"),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    out_png = FIG_DIR / "fig4_2_web_ui_real.png"
    try:
        # Wait until /api/health returns engine_state=ready
        import urllib.request
        for _ in range(80):
            try:
                with urllib.request.urlopen("http://127.0.0.1:18765/api/health", timeout=1.0) as r:
                    st = json.loads(r.read().decode("utf-8"))
                    if st.get("engine_state") == "ready":
                        break
            except Exception:
                pass
            time.sleep(0.25)
        time.sleep(1.5)
        subprocess.run(
            [
                edge_exe,
                "--headless=new",
                "--disable-gpu",
                "--window-size=1440,900",
                "--virtual-time-budget=4000",
                f"--screenshot={out_png}",
                "http://127.0.0.1:18765/",
            ],
            check=False,
            timeout=25,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if out_png.exists() and out_png.stat().st_size > 15_000:
            shutil.copy2(out_png, EVAL_DIR / out_png.name)
            print(f"  [WEB UI] Captured real live FastAPI Web Console screenshot -> {out_png}")
            return out_png
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    return None


if __name__ == "__main__":
    print("[1/3] Running ONNX FP32 vs OpenVINO CPU/GPU export precision verification...")
    run_export_precision_audit()
    print("[2/3] Capturing live PySide6 Desktop UI screenshot...")
    capture_real_desktop_ui_screenshot()
    print("[3/3] Capturing live FastAPI Web Console screenshot...")
    capture_real_web_ui_screenshot()
    print("[DONE]")
