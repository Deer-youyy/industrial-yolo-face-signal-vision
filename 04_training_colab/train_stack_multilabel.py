"""
Industrial Stack-Light Multi-Label Fine-Grained Classifier Trainer (MobileNetV3-Small).
Uses BCEWithLogitsLoss so a single stack light can simultaneously output:
  [RED_ON, YELLOW_ON, GREEN_ON, BLUE_ON, WHITE_ON]
(e.g., RED=1 & YELLOW=1 at the same time — impossible with standard Softmax!).

Expected CSV format (labels.csv):
  image_path,red,yellow,green
  crops/0001.jpg,1,1,0
  crops/0002.jpg,0,0,1
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models


class StackLightMultiLabelDataset(Dataset):
    def __init__(self, csv_path: Path, img_root: Path, train: bool = True):
        self.img_root = img_root
        self.train = train
        self.samples: List[Tuple[Path, np.ndarray]] = []
        with csv_path.open("r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            header = next(reader)
            self.label_names = header[1:]
            for row in reader:
                if len(row) < 2:
                    continue
                p = img_root / row[0]
                y = np.array([float(v) for v in row[1:]], dtype=np.float32)
                self.samples.append((p, y))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        p, y = self.samples[idx]
        img = cv2.imread(str(p))
        if img is None:
            img = np.zeros((128, 64, 3), dtype=np.uint8)
        img = cv2.resize(img, (64, 128), interpolation=cv2.INTER_LINEAR)
        if self.train:
            # Brightness/contrast jitter ONLY — NEVER hue shift or vertical flip!
            alpha = float(np.random.uniform(0.75, 1.25))
            beta = float(np.random.uniform(-20, 20))
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1))
        return tensor, torch.from_numpy(y)


def build_model(num_channels: int = 3) -> nn.Module:
    net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    in_f = net.classifier[-1].in_features
    net.classifier[-1] = nn.Linear(in_f, num_channels)
    return net


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", type=Path, required=True)
    p.add_argument("--val-csv", type=Path, required=True)
    p.add_argument("--img-root", type=Path, required=True)
    p.add_argument("--out-onnx", type=Path, default=Path("stack_multilabel_mobilenetv3.onnx"))
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_tr = StackLightMultiLabelDataset(args.train_csv, args.img_root, train=True)
    ds_va = StackLightMultiLabelDataset(args.val_csv, args.img_root, train=False)
    num_ch = len(ds_tr.label_names)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=2)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=2)

    model = build_model(num_ch).to(device)
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_exact = -1.0
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(x)
        sched.step()

        model.eval()
        exact_hits, total = 0, 0
        with torch.no_grad():
            for x, y in dl_va:
                preds = (torch.sigmoid(model(x.to(device))) >= 0.5).cpu()
                exact_hits += int((preds == y.bool()).all(dim=1).sum().item())
                total += len(y)
        exact_acc = exact_hits / max(1, total)
        print(f"Epoch {ep:02d}/{args.epochs} | train_loss={tr_loss/max(1,len(ds_tr)):.4f} | val_exact_multilabel_acc={exact_acc:.4f}")
        if exact_acc >= best_exact:
            best_exact = exact_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()
    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 128, 64)
    torch.onnx.export(
        model, dummy, str(args.out_onnx),
        input_names=["input"], output_names=["logits"], opset_version=17,
    )
    print(f"[EXPORTED] Multi-Label Stack Light Classifier -> {args.out_onnx} (best_exact_acc={best_exact:.4f})")


if __name__ == "__main__":
    main()
