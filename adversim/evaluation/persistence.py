"""Per-sample persistence for attack cells.

Every attack cell run through this module writes its full per-sample output
to disk, not just the aggregate row that goes into a CSV. The reason this
exists: an earlier conditional-ASR investigation needed a ~10.5 hour rerun
solely because the earlier attack runner only ever persisted aggregate
metrics -- no metric invented after the fact could be computed without
regenerating the adversarial examples from scratch. Any future metric must
be derivable from what's on disk here without rerunning an attack.
"""

import importlib.metadata as _md
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

PINNED_PACKAGES = [
    "adversarial-robustness-toolbox", "torch", "scikit-learn",
    "stable-baselines3", "numpy", "gymnasium",
]

_GIT_CANDIDATES = [
    "git",
    r"C:\Program Files\Git\bin\git.exe",
    r"C:\Program Files\Git\cmd\git.exe",
]


def _git_commit() -> str:
    for git in _GIT_CANDIDATES:
        try:
            out = subprocess.run(
                [git, "rev-parse", "HEAD"], capture_output=True, text=True,
                cwd=Path(__file__).resolve().parents[2], timeout=10,
            )
            if out.returncode == 0:
                return out.stdout.strip()
        except (FileNotFoundError, OSError):
            continue
    return "unknown"


def _versions() -> dict:
    versions = {}
    for pkg in PINNED_PACKAGES:
        try:
            versions[pkg] = _md.version(pkg)
        except _md.PackageNotFoundError:
            versions[pkg] = "not installed"
    return versions


def cell_dir(root: str | Path, dataset: str, split: str, model_name: str,
             attack: str, seed) -> Path:
    return Path(root) / f"{dataset}__{split}__{model_name}__{attack}__seed{seed}"


def save_cell(
    root: str | Path,
    dataset: str,
    split: str,
    model_name: str,
    attack: str,
    seed,
    X_clean: np.ndarray,
    X_adv: np.ndarray,
    y_true: np.ndarray,
    pred_clean: np.ndarray,
    pred_adv: np.ndarray,
    proba_clean: np.ndarray | None = None,
    proba_adv: np.ndarray | None = None,
    mutable_feature_names: list[str] | None = None,
    attack_params: dict | None = None,
    extra_meta: dict | None = None,
) -> Path:
    """Persist one attack cell's full per-sample output. Returns the cell dir.

    Arrays are compressed (.npz) -- at the volumes this repo's sweeps run at,
    uncompressed .npy per-array would multiply file count by 7 for no benefit;
    a single compressed archive keeps the total on-disk footprint manageable.
    """
    d = cell_dir(root, dataset, split, model_name, attack, seed)
    d.mkdir(parents=True, exist_ok=True)

    arrays = {
        "X_clean": np.asarray(X_clean, dtype=np.float32),
        "X_adv": np.asarray(X_adv, dtype=np.float32),
        "y_true": np.asarray(y_true, dtype=np.int32),
        "pred_clean": np.asarray(pred_clean, dtype=np.int32),
        "pred_adv": np.asarray(pred_adv, dtype=np.int32),
    }
    if proba_clean is not None:
        arrays["proba_clean"] = np.asarray(proba_clean, dtype=np.float32)
    if proba_adv is not None:
        arrays["proba_adv"] = np.asarray(proba_adv, dtype=np.float32)
    np.savez_compressed(d / "arrays.npz", **arrays)

    meta = {
        "dataset": dataset,
        "split": split,
        "model": model_name,
        "attack": attack,
        "seed": seed,
        "n_samples": int(len(X_clean)),
        "n_features": int(X_clean.shape[1]),
        "mutable_feature_names": mutable_feature_names or [],
        "n_mutable": len(mutable_feature_names) if mutable_feature_names else None,
        "attack_params": attack_params or {},
        "package_versions": _versions(),
        "git_commit": _git_commit(),
        "timestamp": datetime.now().isoformat(),
    }
    if extra_meta:
        meta.update(extra_meta)
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str),
                                  encoding="utf-8")
    return d


def load_cell(root: str | Path, dataset: str, split: str, model_name: str,
              attack: str, seed) -> tuple[dict, dict]:
    """Load a persisted cell back. Returns (arrays_dict, meta_dict)."""
    d = cell_dir(root, dataset, split, model_name, attack, seed)
    with np.load(d / "arrays.npz") as npz:
        arrays = {k: npz[k] for k in npz.files}
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return arrays, meta


def directory_footprint_bytes(root: str | Path) -> int:
    root = Path(root)
    if not root.exists():
        return 0
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
