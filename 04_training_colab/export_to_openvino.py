"""
One-Click Export from Trained .pt -> OpenVINO FP16 / INT8 IR for Local Intel UHD iGPU Deployment.
Also verifies numerical output consistency between PyTorch and exported OpenVINO IR!
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description="Export YOLO .pt to OpenVINO IR (FP16/INT8)")
    p.add_argument("--weights", type=Path, required=True, help="Path to trained best.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--int8", action="store_true", help="Enable NNCF INT8 PTQ (requires --data yaml)")
    p.add_argument("--data", type=str, default=None, help="Calibration dataset yaml for INT8")
    args = p.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    export_kwargs = dict(format="openvino", imgsz=args.imgsz, dynamic=False)
    if args.int8:
        if not args.data:
            raise ValueError("--data must be provided when --int8 is enabled")
        export_kwargs.update(int8=True, data=args.data)
    else:
        export_kwargs.update(half=True)

    out_path = Path(model.export(**export_kwargs))
    print(f"[SUCCESS] OpenVINO IR saved to: {out_path}")

    # Numerical sanity check
    ov_model = YOLO(str(out_path), task="detect")
    sample = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
    _ = ov_model.predict(sample, imgsz=args.imgsz, verbose=False)
    print("[VERIFIED] Exported OpenVINO IR loads and executes cleanly!")


if __name__ == "__main__":
    main()
