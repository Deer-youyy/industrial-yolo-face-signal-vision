"""
Automated Dataset Preparation & Standardization Toolkit (04_training_colab/prepare_datasets.py).
Runs identically on Google Colab (high-speed cloud bandwidth!) AND local Windows PC (D-drive).

Verified non-gated HuggingFace datasets supported out-of-the-box:
  1. prepare-s2tld     : Downloads yangxue/S2TLD (SJTU China Small Traffic Light Dataset, Apache-2.0),
                         auto-parses VOC XML annotations -> standard YOLO train/val/test + data.yaml
                         AND generates cropped images for 2nd-stage fine-grained classifier training!
  2. prepare-lfw-eval  : Downloads bitmind/lfw (188 MB, 13,000+ real faces) -> builds real 1:N
                         open-set gallery + probe + impostor split for genuine thesis ROC/FAR/FRR!
  3. extract-video     : Extracts deduplicated keyframes from your filmed industrial stack-light
                         or traffic-light video for fast annotation & fine-tuning.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

# Canonical 4-class YOLO mapping for S2TLD traffic lights
S2TLD_CLASS_MAP: Dict[str, int] = {
    "red": 0,
    "stop": 0,
    "yellow": 1,
    "warning": 1,
    "amber": 1,
    "green": 2,
    "go": 2,
    "off": 3,
    "wait": 3,
    "wait_on": 3,
    "black": 3,
}
S2TLD_NAMES = {0: "red", 1: "yellow", 2: "green", 3: "off"}


def _map_s2tld_label(raw_name: str) -> Optional[int]:
    key = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
    if key in S2TLD_CLASS_MAP:
        return S2TLD_CLASS_MAP[key]
    for k, cid in S2TLD_CLASS_MAP.items():
        if k in key:
            return cid
    return None


def convert_voc_dir_to_yolo(
    raw_dir: Path,
    out_yolo_dir: Path,
    out_cls_dir: Optional[Path] = None,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, int]:
    """Recursively discover VOC XML + matching images and convert cleanly to YOLO format."""
    xml_files = sorted(raw_dir.rglob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No VOC .xml annotation files found inside {raw_dir}")

    # Index all image files by stem for fast robust matching
    img_by_stem: Dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        for p in raw_dir.rglob(ext):
            img_by_stem[p.stem] = p

    pairs: List[Tuple[Path, List[Tuple[int, float, float, float, float]], List[Tuple[int, int, int, int, int]]]] = []
    class_counts: Counter = Counter()
    skipped_unknown_cls: Counter = Counter()

    for xml_p in xml_files:
        try:
            tree = ET.parse(str(xml_p))
            root = tree.getroot()
        except Exception:
            continue

        img_p = img_by_stem.get(xml_p.stem)
        if img_p is None:
            fn_node = root.find("filename")
            if fn_node is not None and fn_node.text:
                img_p = img_by_stem.get(Path(fn_node.text.strip()).stem)
        if img_p is None or not img_p.exists():
            continue

        size_node = root.find("size")
        w = int(float(size_node.findtext("width", "0"))) if size_node is not None else 0
        h = int(float(size_node.findtext("height", "0"))) if size_node is not None else 0
        if w <= 0 or h <= 0:
            im = cv2.imread(str(img_p))
            if im is None:
                continue
            h, w = im.shape[:2]

        yolo_lines = []
        raw_crops = []
        for obj in root.findall("object"):
            cname = obj.findtext("name", "")
            cid = _map_s2tld_label(cname)
            if cid is None:
                skipped_unknown_cls[cname] += 1
                continue
            bb = obj.find("bndbox")
            if bb is None:
                continue
            xmin = max(0.0, min(float(w - 1), float(bb.findtext("xmin", "0"))))
            ymin = max(0.0, min(float(h - 1), float(bb.findtext("ymin", "0"))))
            xmax = max(0.0, min(float(w), float(bb.findtext("xmax", "0"))))
            ymax = max(0.0, min(float(h), float(bb.findtext("ymax", "0"))))
            bw, bh = xmax - xmin, ymax - ymin
            if bw < 2.0 or bh < 2.0:
                continue
            cx = (xmin + xmax) * 0.5 / w
            cy = (ymin + ymax) * 0.5 / h
            nw = bw / w
            nh = bh / h
            yolo_lines.append((cid, cx, cy, nw, nh))
            raw_crops.append((cid, int(xmin), int(ymin), int(xmax), int(ymax)))
            class_counts[S2TLD_NAMES[cid]] += 1

        if yolo_lines:
            pairs.append((img_p, yolo_lines, raw_crops))

    if not pairs:
        raise RuntimeError(f"Found {len(xml_files)} XMLs but 0 valid image+label pairs in {raw_dir}")

    rng = random.Random(seed)
    rng.shuffle(pairs)
    n = len(pairs)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    splits = {
        "test": pairs[:n_test],
        "val": pairs[n_test : n_test + n_val],
        "train": pairs[n_test + n_val :],
    }

    for sp in ("train", "val", "test"):
        (out_yolo_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_yolo_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    cls_rows = defaultdict(list)
    crop_idx = 0
    for sp, items in splits.items():
        for idx, (img_p, yolo_lines, raw_crops) in enumerate(items):
            stem = f"{sp}_{idx:06d}_{img_p.stem}"
            dst_img = out_yolo_dir / "images" / sp / f"{stem}{img_p.suffix.lower()}"
            dst_lbl = out_yolo_dir / "labels" / sp / f"{stem}.txt"
            shutil.copy2(img_p, dst_img)
            with dst_lbl.open("w", encoding="utf-8") as f:
                for cid, cx, cy, nw, nh in yolo_lines:
                    f.write(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

            if out_cls_dir is not None and sp in ("train", "val"):
                im = cv2.imread(str(img_p))
                if im is not None:
                    ih, iw = im.shape[:2]
                    for cid, x1, y1, x2, y2 in raw_crops:
                        px = int((x2 - x1) * 0.12)
                        py = int((y2 - y1) * 0.12)
                        cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
                        cx2, cy2 = min(iw, x2 + px), min(ih, y2 + py)
                        crop = im[cy1:cy2, cx1:cx2]
                        if crop.size == 0 or min(crop.shape[:2]) < 8:
                            continue
                        cname = S2TLD_NAMES[cid]
                        cdir = out_cls_dir / sp / cname
                        cdir.mkdir(parents=True, exist_ok=True)
                        cfile = cdir / f"crop_{crop_idx:07d}.jpg"
                        cv2.imwrite(str(cfile), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                        cls_rows[sp].append((str(cfile.relative_to(out_cls_dir)), cid, cname))
                        crop_idx += 1

    data_yaml = {
        "path": str(out_yolo_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(S2TLD_NAMES),
        "names": S2TLD_NAMES,
    }
    (out_yolo_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    stats = {
        "total_images": n,
        "train_images": len(splits["train"]),
        "val_images": len(splits["val"]),
        "test_images": len(splits["test"]),
        "crops_exported": crop_idx,
        **{f"boxes_{k}": v for k, v in class_counts.items()},
    }
    print("[S2TLD->YOLO DONE]", stats)
    if skipped_unknown_cls:
        print("[INFO] Skipped unmapped XML classes:", dict(skipped_unknown_cls))
    return stats


def cmd_prepare_s2tld(out_dir: Path, include_720p: bool = False, export_crops: bool = True) -> None:
    """Download verified yangxue/S2TLD zips from HuggingFace and convert to clean YOLO format."""
    from huggingface_hub import hf_hub_download

    raw_dir = out_dir / "_raw_s2tld"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Exact verified filenames on HuggingFace yangxue/S2TLD (note full-width Chinese parentheses!)
    zip_files = ["S2TLD（1080x1920）.zip"]
    if include_720p:
        zip_files.append("S2TLD（720x1280）.zip")

    for fn in zip_files:
        print(f"[DOWNLOAD] HuggingFace yangxue/S2TLD :: {fn} ...")
        local_zip = hf_hub_download(repo_id="yangxue/S2TLD", filename=fn, repo_type="dataset")
        print(f"[EXTRACT] {local_zip} -> {raw_dir}")
        with zipfile.ZipFile(local_zip, "r") as zf:
            zf.extractall(raw_dir)

    yolo_dir = out_dir / "s2tld_yolo"
    cls_dir = (out_dir / "s2tld_cls_crops") if export_crops else None
    convert_voc_dir_to_yolo(raw_dir, yolo_dir, out_cls_dir=cls_dir)
    print(f"[READY] YOLO data.yaml -> {yolo_dir / 'data.yaml'}")


def cmd_prepare_lfw_eval(out_dir: Path, max_employees: int = 200, max_impostors: int = 300) -> None:
    """Download bitmind/lfw (188MB) and organize real multi-image 1:N open-set face evaluation set."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq  # type: ignore

    print("[DOWNLOAD] HuggingFace bitmind/lfw :: data/train-00000-of-00001.parquet (188 MB) ...")
    pq_path = hf_hub_download(
        repo_id="bitmind/lfw",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(pq_path)
    cols = table.column_names
    print(f"[LFW] Loaded {table.num_rows} rows | columns={cols}")

    # Group row indices by identity name (bitmind/lfw uses 'filename' like 'Aaron_Peirsol_0001.jpg')
    import re
    by_person: Dict[str, List[int]] = defaultdict(list)
    name_col = "name" if "name" in cols else ("label" if "label" in cols else [c for c in cols if c != "image"][0])
    for idx, raw_nm in enumerate(table[name_col].to_pylist()):
        person = re.sub(r"_\d+(?:\.[A-Za-z0-9]+)?$", "", Path(str(raw_nm)).name)
        by_person[person].append(idx)

    multi_img = [(p, idxs) for p, idxs in by_person.items() if len(idxs) >= 3]
    single_img = [(p, idxs) for p, idxs in by_person.items() if len(idxs) == 1]
    multi_img.sort(key=lambda x: len(x[1]), reverse=True)

    sel_emp = multi_img[:max_employees]
    sel_imp = single_img[:max_impostors]

    gal_dir = out_dir / "gallery"
    probe_dir = out_dir / "probe_genuine"
    imp_dir = out_dir / "probe_impostor"
    for d in (gal_dir, probe_dir, imp_dir):
        d.mkdir(parents=True, exist_ok=True)

    img_col = table["image"]
    def _save_row(row_idx: int, dest: Path) -> None:
        item = img_col[row_idx].as_py()
        raw_bytes = item["bytes"] if isinstance(item, dict) else item
        dest.write_bytes(raw_bytes)

    for p, idxs in sel_emp:
        safe_p = "".join(c if c.isalnum() or c in "_-" else "_" for c in p)
        (gal_dir / safe_p).mkdir(exist_ok=True)
        (probe_dir / safe_p).mkdir(exist_ok=True)
        # First 2 images -> enrollment templates; remaining -> genuine probe test images
        for k, ridx in enumerate(idxs[:2]):
            _save_row(ridx, gal_dir / safe_p / f"enroll_{k}.jpg")
        for k, ridx in enumerate(idxs[2:5]):
            _save_row(ridx, probe_dir / safe_p / f"probe_{k}.jpg")

    for p, idxs in sel_imp:
        safe_p = "".join(c if c.isalnum() or c in "_-" else "_" for c in p)
        _save_row(idxs[0], imp_dir / f"{safe_p}.jpg")

    print(
        f"[LFW READY] Output={out_dir} | Gallery employees={len(sel_emp)} | Impostors={len(sel_imp)}"
    )


def cmd_extract_video(video_path: Path, out_dir: Path, every_n_frames: int = 8, min_diff: float = 3.0) -> None:
    """Extract deduplicated sharp keyframes from filmed industrial stack-light/traffic-light video."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    saved, idx = 0, 0
    prev_small = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % every_n_frames == 0:
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (128, 72)).astype(np.float32)
            if prev_small is None or float(np.mean(np.abs(small - prev_small))) >= min_diff:
                out_f = out_dir / f"{video_path.stem}_{saved:05d}.jpg"
                cv2.imwrite(str(out_f), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
                prev_small = small
                saved += 1
        idx += 1
    cap.release()
    print(f"[VIDEO EXTRACT DONE] Read {idx} frames -> Saved {saved} deduplicated keyframes to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Industrial Vision Thesis Dataset Preparation Tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare-s2tld", help="Download yangxue/S2TLD from HuggingFace & convert VOC->YOLO")
    p1.add_argument("--out", type=Path, default=Path("/content/datasets/traffic_light"))
    p1.add_argument("--include-720p", action="store_true", help="Also download 1.1GB 720p split (recommended for full thesis run)")
    p1.add_argument("--no-crops", action="store_true")

    p2 = sub.add_parser("prepare-lfw-eval", help="Download bitmind/lfw & build real 1:N open-set face evaluation set")
    p2.add_argument("--out", type=Path, default=Path(r"D:\YOLO_Vision_Thesis\03_data\datasets\lfw_eval"))
    p2.add_argument("--max-employees", type=int, default=200)
    p2.add_argument("--max-impostors", type=int, default=300)

    p3 = sub.add_parser("extract-video", help="Extract deduplicated keyframes from filmed stack-light/traffic-light video")
    p3.add_argument("--video", type=Path, required=True)
    p3.add_argument("--out", type=Path, required=True)
    p3.add_argument("--every-n", type=int, default=8)

    args = parser.parse_args()
    if args.cmd == "prepare-s2tld":
        cmd_prepare_s2tld(args.out, include_720p=args.include_720p, export_crops=not args.no_crops)
    elif args.cmd == "prepare-lfw-eval":
        cmd_prepare_lfw_eval(args.out, max_employees=args.max_employees, max_impostors=args.max_impostors)
    elif args.cmd == "extract-video":
        cmd_extract_video(args.video, args.out, every_n_frames=args.every_n)


if __name__ == "__main__":
    main()
