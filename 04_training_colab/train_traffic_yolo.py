"""
Industrial-Safe Traffic Light & Stack Light YOLO Training Script (Colab / AutoDL).
Key industrial safeguards built-in:
  - Forces hsv_h=0.0 (prevents RED/YELLOW/GREEN hue corruption!)
  - Forces fliplr=0.0 and flipud=0.0 (prevents Left<->Right arrow flip & top-RED/bottom-GREEN inversion!)
  - Automatic checkpoint save_period=5 + seamless resume=True after Colab T4 disconnect
  - Supports thesis comparison & ablation flags (--model yolo11s.pt / yolo26s.pt / yolov8s.pt, --ablation-default-aug)
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Industrial YOLO Signal Light Trainer")
    p.add_argument("--data", type=str, required=True, help="Path to YOLO dataset data.yaml")
    p.add_argument("--model", type=str, default="yolo11s.pt", help="yolo11s.pt | yolo26s.pt | yolov8s.pt | yolo11n.pt")
    p.add_argument("--project", type=str, default="/content/drive/MyDrive/YOLO_Vision_Thesis/runs", help="Persistent output dir")
    p.add_argument("--name", type=str, default="traffic_yolo11s_industrial", help="Experiment run name")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--imgsz", type=int, default=960, help="High-res 960/1280 strongly boosts small traffic light AP_S")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--ablation-default-aug", action="store_true", help="Thesis ablation ONLY: keep default YOLO hsv_h/fliplr")
    p.add_argument("--resume-auto", action="store_true", default=True, help="Auto-resume from last.pt if exists")
    return p.parse_args()


def main() -> None:
    from ultralytics import YOLO

    args = parse_args()
    run_dir = Path(args.project) / args.name
    last_ckpt = run_dir / "weights" / "last.pt"

    if args.resume_auto and last_ckpt.exists():
        print(f"[RESUME] Found existing checkpoint: {last_ckpt} -> Resuming training seamlessly!")
        model = YOLO(str(last_ckpt))
        model.train(resume=True)
        return

    model = YOLO(args.model)
    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        save=True,
        save_period=5,       # Persist every 5 epochs to Drive (anti-Colab-disconnect!)
        patience=20,
        close_mosaic=15,     # Disable mosaic in final 15 epochs for tight small-object boxes
        cos_lr=True,
        workers=4,
    )

    if args.ablation_default_aug:
        print("[ABLATION MODE] Using standard Ultralytics augmentations (hsv_h=0.015, fliplr=0.5)")
    else:
        print("[INDUSTRIAL SAFE MODE] Locking hsv_h=0.0, fliplr=0.0, flipud=0.0 to protect lamp color & arrows!")
        train_kwargs.update(
            hsv_h=0.0,       # CRITICAL: Zero hue shift!
            hsv_s=0.30,      # Mild saturation variation (glare/aging)
            hsv_v=0.35,      # Brightness variation (day/night)
            fliplr=0.0,      # CRITICAL: Never flip left/right arrows!
            flipud=0.0,      # CRITICAL: Never invert red-top/green-bottom geometry!
            degrees=3.0,     # Mild camera tilt tolerance
            scale=0.45,
        )

    model.train(**train_kwargs)
    metrics = model.val(data=args.data, imgsz=args.imgsz)
    print(f"[DONE] mAP50={metrics.box.map50:.4f} | mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
