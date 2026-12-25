"""
Real 1:N Open-Set Employee Face Verification Benchmark & 3-Way Thesis Ablation Study.
Uses real LFW identities from HuggingFace (bitmind/lfw, gated=False, 188 MB) on local OpenVINO GPU:
  - Gallery: 150 real employees (2 enrollment images each -> multi-template matrix)
  - Genuine Probes: unseen photos of the same 150 employees
  - Impostor Probes: 300 real unseen strangers (open-set rejection test)

Compares 3 ablation tiers (directly usable in Graduation Thesis Chapter 4):
  Tier 1 (Baseline): Direct BBox Resize (no 5-pt alignment, no Quality Gate)
  Tier 2 (+Align)  : 5-Point Umeyama Similarity Alignment (no Quality Gate)
  Tier 3 (Full)    : 5-Point Umeyama Alignment + 4D Industrial Quality Gate

Outputs:
  - 03_data/eval_reports/face_eval_real.npz (genuine & impostor scores for report generator)
  - 03_data/eval_reports/lfw_ablation_results.json (TAR@FAR=1e-3, TAR@FAR=1e-2, EER, AUC, tau_high)
  - 03_data/eval_reports/fig4_face_ablation_roc_comparison.png (300-DPI thesis chart)
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "05_src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vision_core.config import bootstrap_env, load_all_configs, resolve_path
bootstrap_env(PROJECT_ROOT)

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from vision_core.face.arcface import ArcFaceRecognizer
from vision_core.face.quality_gate import FaceQualityGate
from vision_core.face.scrfd import SCRFDDetector

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _decode_img(item) -> np.ndarray | None:
    raw = item["bytes"] if isinstance(item, dict) else item
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _compute_metrics(genuine: np.ndarray, impostor: np.ndarray) -> Dict[str, float]:
    y_true = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))])
    y_score = np.concatenate([genuine, impostor])
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_auc = float(auc(fpr, tpr))
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float(fpr[eer_idx])

    def tar_at(target_far: float) -> Tuple[float, float]:
        idxs = np.where(fpr <= target_far)[0]
        if len(idxs) == 0:
            return 0.0, float(thresholds[0])
        i = int(idxs[-1])
        return float(tpr[i]), float(thresholds[i])

    tar_1e3, th_1e3 = tar_at(1e-3)
    tar_1e2, th_1e2 = tar_at(1e-2)
    return {
        "n_genuine": int(len(genuine)),
        "n_impostor": int(len(impostor)),
        "roc_auc": round(roc_auc, 5),
        "eer_percent": round(eer * 100.0, 3),
        "tar_at_far_1e3_percent": round(tar_1e3 * 100.0, 2),
        "tar_at_far_1e2_percent": round(tar_1e2 * 100.0, 2),
        "calibrated_tau_high_far_1e3": round(th_1e3, 4),
        "calibrated_tau_high_far_1e2": round(th_1e2, 4),
        "genuine_mean": round(float(np.mean(genuine)), 4),
        "impostor_mean": round(float(np.mean(impostor)), 4),
    }


def _eval_1n_scores(
    gallery_vecs: Dict[str, List[np.ndarray]],
    genuine_probes: List[Tuple[str, np.ndarray]],
    impostor_probes: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute real 1:N max-similarity retrieval scores & Top-1 closed-set Rank-1 accuracy."""
    emp_ids: List[str] = []
    vecs: List[np.ndarray] = []
    for eid, vlist in gallery_vecs.items():
        for v in vlist:
            emp_ids.append(eid)
            vecs.append(v)
    mat = np.stack(vecs, axis=0).astype(np.float32)  # (M, 512)

    gen_scores = []
    rank1_hits = 0
    for true_eid, q in genuine_probes:
        sims = mat @ q
        best_i = int(np.argmax(sims))
        best_eid = emp_ids[best_i]
        # Score for true identity vs max across gallery
        true_mask = [i for i, e in enumerate(emp_ids) if e == true_eid]
        true_sim = float(np.max(sims[true_mask])) if true_mask else 0.0
        gen_scores.append(true_sim)
        if best_eid == true_eid:
            rank1_hits += 1

    imp_scores = []
    for q in impostor_probes:
        sims = mat @ q
        imp_scores.append(float(np.max(sims)))

    rank1_acc = rank1_hits / max(1, len(genuine_probes))
    return np.array(gen_scores, dtype=np.float32), np.array(imp_scores, dtype=np.float32), round(rank1_acc * 100.0, 2)


def run_experiment(max_employees: int = 150, max_impostors: int = 300) -> Dict:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    t0 = time.perf_counter()
    print(f"[LFW BENCHMARK] Downloading/loading bitmind/lfw (188MB) into D-drive cache...")
    pq_path = hf_hub_download(
        repo_id="bitmind/lfw",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(pq_path)
    cols = table.column_names
    print(f"[LFW] Loaded {table.num_rows} rows | columns={cols}")

    # Detect identity column robustly (bitmind/lfw stores 'filename' like 'George_W_Bush_0001.jpg')
    import re
    name_col = "name" if "name" in cols else ("label" if "label" in cols else [c for c in cols if c != "image"][0])
    raw_names = table[name_col].to_pylist()
    img_col = table["image"]

    by_person: Dict[str, List[int]] = defaultdict(list)
    for i, nm in enumerate(raw_names):
        s = Path(str(nm)).name
        # Strip trailing _0001.jpg / _0001 to recover exact LFW person identity
        person = re.sub(r"_\d+(?:\.[A-Za-z0-9]+)?$", "", s)
        by_person[person].append(i)

    multi = [(p, idxs) for p, idxs in by_person.items() if len(idxs) >= 3]
    single = [(p, idxs) for p, idxs in by_person.items() if len(idxs) == 1]
    multi.sort(key=lambda x: len(x[1]), reverse=True)

    sel_emp = multi[:max_employees]
    sel_imp = single[:max_impostors]
    print(f"[LFW] Selected {len(sel_emp)} real employees (>=3 imgs each) + {len(sel_imp)} real unseen strangers")

    cfgs = load_all_configs(PROJECT_ROOT)
    f_cfg = cfgs["face"]["face"]
    q_cfg = cfgs["face"]["quality_gate"]

    detector = SCRFDDetector(
        model_path=resolve_path(f_cfg["detector_model"], PROJECT_ROOT),
        device=f_cfg.get("device", "GPU"),
        conf_threshold=0.45,
    )
    recognizer = ArcFaceRecognizer(
        model_path=resolve_path(f_cfg["recognizer_model"], PROJECT_ROOT),
        device=f_cfg.get("device", "GPU"),
    )
    gate = FaceQualityGate(
        min_face_px=int(q_cfg.get("min_face_px", 55)),
        min_eye_dist_px=int(q_cfg.get("min_eye_dist_px", 20)),
        min_blur_var=float(q_cfg.get("min_blur_var", 50.0)),
        yaw_ratio_min=float(q_cfg.get("yaw_ratio_min", 0.32)),
        yaw_ratio_max=float(q_cfg.get("yaw_ratio_max", 3.10)),
        luma_min=float(q_cfg.get("luma_min", 35.0)),
        luma_max=float(q_cfg.get("luma_max", 235.0)),
    )

    def extract_both(img_bgr: np.ndarray):
        dets = detector.detect(img_bgr, conf_threshold=0.45)
        if not dets:
            return None
        dets.sort(key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]), reverse=True)
        d = dets[0]
        h, w = img_bgr.shape[:2]
        x1, y1, x2, y2 = [max(0, int(v)) for v in d.bbox]
        x2, y2 = min(w, x2), min(h, y2)
        crop = img_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        vec_raw = recognizer.extract_from_aligned(cv2.resize(crop, (112, 112)))
        vec_aln, _ = recognizer.extract(img_bgr, d.landmarks)
        qr = gate.evaluate(img_bgr, d.bbox, d.landmarks)
        return vec_raw, vec_aln, qr.passed, qr.reason

    # 1. Build 1:N employee galleries (raw vs aligned) + genuine probes
    gal_raw: Dict[str, List[np.ndarray]] = defaultdict(list)
    gal_aln: Dict[str, List[np.ndarray]] = defaultdict(list)
    probes_raw: List[Tuple[str, np.ndarray]] = []
    probes_aln: List[Tuple[str, np.ndarray]] = []
    probes_full: List[Tuple[str, np.ndarray]] = []
    q_filtered_gen = 0

    for idx_e, (eid, row_idxs) in enumerate(sel_emp):
        # First 2 photos enroll; up to 3 remaining photos as unseen genuine probes
        for ridx in row_idxs[:2]:
            im = _decode_img(img_col[ridx].as_py())
            if im is None:
                continue
            res = extract_both(im)
            if res is None:
                continue
            vr, va, _, _ = res
            gal_raw[eid].append(vr)
            gal_aln[eid].append(va)

        if eid not in gal_aln:
            continue
        for ridx in row_idxs[2:5]:
            im = _decode_img(img_col[ridx].as_py())
            if im is None:
                continue
            res = extract_both(im)
            if res is None:
                continue
            vr, va, q_ok, _ = res
            probes_raw.append((eid, vr))
            probes_aln.append((eid, va))
            if q_ok:
                probes_full.append((eid, va))
            else:
                q_filtered_gen += 1

        if (idx_e + 1) % 50 == 0:
            print(f"  Processed employees: {idx_e + 1}/{len(sel_emp)} ...")

    # 2. Extract unseen stranger impostor probes
    imp_raw: List[np.ndarray] = []
    imp_aln: List[np.ndarray] = []
    imp_full: List[np.ndarray] = []
    q_filtered_imp = 0

    for idx_i, (_, row_idxs) in enumerate(sel_imp):
        im = _decode_img(img_col[row_idxs[0]].as_py())
        if im is None:
            continue
        res = extract_both(im)
        if res is None:
            continue
        vr, va, q_ok, _ = res
        imp_raw.append(vr)
        imp_aln.append(va)
        if q_ok:
            imp_full.append(va)
        else:
            q_filtered_imp += 1

        if (idx_i + 1) % 100 == 0:
            print(f"  Processed unseen impostors: {idx_i + 1}/{len(sel_imp)} ...")

    # 3. Evaluate all 3 ablation tiers
    g_raw, i_raw, r1_raw = _eval_1n_scores(gal_raw, probes_raw, imp_raw)
    g_aln, i_aln, r1_aln = _eval_1n_scores(gal_aln, probes_aln, imp_aln)
    g_ful, i_ful, r1_ful = _eval_1n_scores(gal_aln, probes_full, imp_full)

    m_raw = {**_compute_metrics(g_raw, i_raw), "rank1_accuracy_percent": r1_raw}
    m_aln = {**_compute_metrics(g_aln, i_aln), "rank1_accuracy_percent": r1_aln}
    m_ful = {**_compute_metrics(g_ful, i_ful), "rank1_accuracy_percent": r1_ful}

    eval_dir = PROJECT_ROOT / "03_data" / "eval_reports"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Persist real genuine/impostor scores so Desktop & Web 'Export Charts' automatically use REAL data!
    npz_path = eval_dir / "face_eval_real.npz"
    np.savez(str(npz_path), genuine=g_ful, impostor=i_ful, genuine_all=g_aln, impostor_all=i_aln)

    # Plot 300-DPI 3-Way Ablation ROC comparison figure for Thesis Chapter 4!
    ablation_png = eval_dir / "fig4_face_ablation_roc_comparison.png"
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=300)
    for label, g_sc, i_sc, col, ls in [
        (f"基线: 直接Resize裁剪 (AUC={m_raw['roc_auc']:.4f}, Rank1={r1_raw:.1f}%)", g_raw, i_raw, "#ef4444", "--"),
        (f"+5点Umeyama仿射对齐 (AUC={m_aln['roc_auc']:.4f}, Rank1={r1_aln:.1f}%)", g_aln, i_aln, "#3b82f6", "-."),
        (f"+5点对齐+四维质量门控 (AUC={m_ful['roc_auc']:.4f}, Rank1={r1_ful:.1f}%)", g_ful, i_ful, "#10b981", "-"),
    ]:
        yt = np.concatenate([np.ones(len(g_sc)), np.zeros(len(i_sc))])
        ys = np.concatenate([g_sc, i_sc])
        fpr, tpr, _ = roc_curve(yt, ys)
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=2.2, label=label)

    ax.set_xscale("log")
    ax.set_xlim([1e-3, 1.0])
    ax.set_ylim([0.4, 1.01])
    ax.set_xlabel("开放集误识率 FAR (对数刻度)")
    ax.set_ylabel("真识率 TAR")
    ax.set_title(f"LFW 真实开放集 1:N 人脸核验消融实验 ({len(gal_aln)}名库内员工 vs {len(imp_aln)}名陌生人)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(ablation_png, dpi=300)
    plt.close(fig)

    # Also regenerate the unified thesis report using REAL face_eval_real.npz!
    from vision_core.eval.benchmark import generate_thesis_evaluation_report
    unified = generate_thesis_evaluation_report(PROJECT_ROOT, face_eval_npz=npz_path)

    report = {
        "dataset": "bitmind/lfw (real unconstrained faces)",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "gallery_employees": len(gal_aln),
        "quality_gate_filtered": {"genuine_rejected": q_filtered_gen, "impostor_rejected": q_filtered_imp},
        "ablation": {
            "tier1_direct_resize": m_raw,
            "tier2_5pt_umeyama_align": m_aln,
            "tier3_align_plus_quality_gate": m_ful,
        },
        "saved_npz": str(npz_path),
        "ablation_figure": str(ablation_png),
        "unified_report_dir": unified["output_dir"],
    }
    out_json = eval_dir / "lfw_ablation_results.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 72)
    print("[REAL LFW 1:N ABLATION DONE]")
    print(json.dumps(report["ablation"], indent=2, ensure_ascii=False))
    print(f"Saved real scores -> {npz_path}")
    print(f"Saved 300-DPI ablation chart -> {ablation_png}")
    print("=" * 72)
    return report


if __name__ == "__main__":
    run_experiment()
