"""Configuration loader, D-drive cache lock, and OpenVINO singleton manager."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

# Resolve project root dynamically from 05_src/vision_core/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "01_configs"

_OV_LOCK = threading.Lock()
_OV_CORE = None


def bootstrap_env(root: Path = PROJECT_ROOT) -> None:
    """Lock all model/pip/HF caches inside the project D-drive folder (zero C-drive bloat)."""
    cache_root = root / ".cache"
    for sub in ("hf", "torch", "ultralytics", "tmp", "pip"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_root / "hf"))
    os.environ.setdefault("TORCH_HOME", str(cache_root / "torch"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_root / "ultralytics"))
    os.environ.setdefault("TEMP", str(cache_root / "tmp"))
    os.environ.setdefault("TMP", str(cache_root / "tmp"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def resolve_path(rel_or_abs: str | Path, root: Path = PROJECT_ROOT) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (root / p)


def load_yaml(name: str, config_dir: Path = CONFIG_DIR) -> Dict[str, Any]:
    path = config_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Missing configuration file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_all_configs(root: Path = PROJECT_ROOT) -> Dict[str, Dict[str, Any]]:
    bootstrap_env(root)
    cfg_dir = root / "01_configs"
    return {
        "system": load_yaml("system.yaml", cfg_dir),
        "face": load_yaml("face_pipeline.yaml", cfg_dir),
        "signal": load_yaml("signal_pipeline.yaml", cfg_dir),
    }


def get_openvino_core(cache_dir: Optional[Path] = None):
    """Return process-wide OpenVINO Core configured with persistent GPU kernel cache."""
    global _OV_CORE
    with _OV_LOCK:
        if _OV_CORE is None:
            import openvino as ov

            core = ov.Core()
            ov_cache = cache_dir or (PROJECT_ROOT / "02_models" / "ov_cache")
            ov_cache.mkdir(parents=True, exist_ok=True)
            try:
                core.set_property({"CACHE_DIR": str(ov_cache)})
            except Exception:
                pass
            _OV_CORE = core
        return _OV_CORE


def select_best_device(preferred: str = "GPU") -> str:
    """Select preferred OpenVINO device with automatic safe fallback to CPU."""
    core = get_openvino_core()
    available = core.available_devices
    pref = (preferred or "GPU").upper()
    if pref in available:
        return pref
    if pref == "AUTO":
        return "GPU" if "GPU" in available else "CPU"
    return "CPU"
