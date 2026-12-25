"""
One-Command Pretrained Model Bootstrapper (scripts/download_models.py).
Downloads base weights cleanly into 02_models/ after cloning from GitHub:
  1. yolo11n.pt -> exports OpenVINO FP16 IR (02_models/yolo/yolo11n_openvino_model/)
  2. SCRFD det_10g.onnx + ArcFace w600k_r50.onnx (02_models/face_buffalo_l/)
Set HF_ENDPOINT=https://hf-mirror.com in Mainland China for fast download without VPN.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "05_src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vision_core.config import bootstrap_env
bootstrap_env(PROJECT_ROOT)


def download_yolo_openvino() -> None:
    from ultralytics import YOLO

    yolo_dir = PROJECT_ROOT / "02_models" / "yolo"
    yolo_dir.mkdir(parents=True, exist_ok=True)
    pt_path = yolo_dir / "yolo11n.pt"
    ov_dir = yolo_dir / "yolo11n_openvino_model"

    if ov_dir.exists() and list(ov_dir.glob("*.xml")):
        print(f"[SKIP] OpenVINO YOLO model already ready: {ov_dir}")
        return

    print("[1/2] Downloading yolo11n.pt and exporting to OpenVINO FP16 IR...")
    model = YOLO(str(pt_path))
    exported = Path(model.export(format="openvino", half=True, imgsz=640, dynamic=False))
    if exported.resolve() != ov_dir.resolve() and not ov_dir.exists():
        shutil.move(str(exported), str(ov_dir))
    print(f"[OK] Ready: {ov_dir}")


def download_face_onnx() -> None:
    from huggingface_hub import hf_hub_download

    face_dir = PROJECT_ROOT / "02_models" / "face_buffalo_l"
    face_dir.mkdir(parents=True, exist_ok=True)
    mirrors = [
        ("Aitrepreneur/insightface", "models/buffalo_l/{fn}"),
        ("lithiumice/insightface", "models/buffalo_l/{fn}"),
        ("emee-ai/buffalo_l", "{fn}"),
    ]

    for fn in ("det_10g.onnx", "w600k_r50.onnx"):
        target = face_dir / fn
        if target.exists() and target.stat().st_size > 1_000_000:
            print(f"[SKIP] Face ONNX already ready: {target}")
            continue
        ok = False
        for repo_id, pattern in mirrors:
            try:
                print(f"[2/2] Downloading {fn} from {repo_id} ...")
                dl = hf_hub_download(repo_id=repo_id, filename=pattern.format(fn=fn))
                shutil.copy2(dl, target)
                print(f"[OK] Ready: {target} ({target.stat().st_size / 1e6:.1f} MB)")
                ok = True
                break
            except Exception as e:
                print(f"  Mirror {repo_id} skipped: {type(e).__name__}")
        if not ok:
            raise RuntimeError(f"Failed to download {fn} from all HuggingFace mirrors.")


def main() -> None:
    download_yolo_openvino()
    download_face_onnx()
    print("\nAll base models are ready! You can now run scripts/start_desktop.bat or scripts/start_web.bat.")


if __name__ == "__main__":
    main()
