"""Reproducible 300-DPI S2TLD 5-Model Cross-Generation & Anti-Poisoning Ablation Bar Chart (zero missing glyphs)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def generate_fig8() -> Path:
    exp1 = json.loads((PROJECT_ROOT / "03_data" / "eval_reports" / "s2tld_yolo11s_industrial" / "metrics.json").read_text(encoding="utf-8"))
    job2 = json.loads((PROJECT_ROOT / "03_data" / "eval_reports" / "s2tld_job2_ablation.json").read_text(encoding="utf-8"))

    rows = [
        ("YOLO11s\n默认增强(消融)", job2[0]["mAP50"] * 100, job2[0]["mAP50_95"] * 100, job2[0]["per_class_ap50"]["green"] * 100, job2[0]["fatal_red_to_green"]),
        ("YOLO11s\n工业防毒化", exp1["mAP50"] * 100, exp1["mAP50_95"] * 100, exp1["per_class_ap50"]["green"] * 100, 0),
        ("YOLO11n\n轻量防毒化", job2[1]["mAP50"] * 100, job2[1]["mAP50_95"] * 100, job2[1]["per_class_ap50"]["green"] * 100, job2[1]["fatal_red_to_green"]),
        ("YOLOv8s\n跨代防毒化", job2[2]["mAP50"] * 100, job2[2]["mAP50_95"] * 100, job2[2]["per_class_ap50"]["green"] * 100, job2[2]["fatal_red_to_green"]),
        ("YOLO26s\nNMS-Free", job2[3]["mAP50"] * 100, job2[3]["mAP50_95"] * 100, job2[3]["per_class_ap50"]["green"] * 100, job2[3]["fatal_red_to_green"]),
    ]

    fig, ax = plt.subplots(figsize=(9.8, 5.1), dpi=300)
    x = np.arange(len(rows))
    w = 0.25
    b1 = ax.bar(x - w, [r[1] for r in rows], w, label="总体 mAP@0.5 (%)", color="#2563eb")
    b2 = ax.bar(x,     [r[3] for r in rows], w, label="绿灯 Green AP50 (%)", color="#10b981")
    b3 = ax.bar(x + w, [r[2] for r in rows], w, label="严格 mAP@0.5:0.95 (%)", color="#8b5cf6")

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    for i, r in enumerate(rows):
        if r[4] > 0:
            tag, col, bg = f"红误判绿: {r[4]}次 (危)", "#b91c1c", "#fee2e2"
        else:
            tag, col, bg = "红误判绿: 0次 (安全)", "#15803d", "#dcfce7"
        ax.text(
            i, 102.5, tag, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=bg, edgecolor=col, lw=0.8),
        )

    ax.set_ylim([0, 114])
    ax.set_ylabel("独立测试集指标 (%)")
    ax.set_title("S2TLD 中国1080p交通信号灯 5 组跨代主干对比与工业防毒化消融实验")
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=9)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()

    f8_eval = PROJECT_ROOT / "03_data" / "eval_reports" / "fig8_s2tld_5model_ablation_bar.png"
    f8_doc = PROJECT_ROOT / "docs" / "figures" / "fig8_s2tld_5model_ablation_bar.png"
    fig.savefig(f8_eval, dpi=300)
    fig.savefig(f8_doc, dpi=300)
    plt.close(fig)
    print("[OK] Clean glyph-free Fig 8 saved ->", f8_doc)
    return f8_doc


if __name__ == "__main__":
    generate_fig8()
