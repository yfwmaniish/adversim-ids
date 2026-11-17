"""Shared helpers for the round-2 review experiments (Part B).

Deliberately thin. Anything the repository already provides is imported, not
reimplemented: the dataset loaders, MLPIDS, FeatureConstraints, the attack
classes, tier_pools, and attack_success_rate all come from `adversim`.

Seed discipline, kept separate throughout as the review asks:
  - target-model training seed  -> `set_all_seeds(seed)` then `MLPIDS.fit(seed=seed)`
  - subset / partition-draw seed -> explicit `np.random.RandomState(...)` objects
  - attack seed                  -> `set_all_seeds(attack_seed)` immediately before
                                    a stochastic attack (NES, ZOO, PPO, DQN).
FGSM, PGD and JSMA are deterministic given a fixed model and sample set and
therefore take no attack seed.
"""
from __future__ import annotations

import contextlib
import io
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "review2"
CKPT = ROOT / "models" / "saved"

N_SAMPLES = 1000
SEEDS = list(range(5))
ATTACK_SAMPLE_SEED = 42          # the project's fixed attack-sample draw


def set_all_seeds(s: int) -> None:
    """Identical in effect to the copy in every committed measure_* script."""
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def quiet():
    """Suppress the training/attack progress chatter."""
    return contextlib.redirect_stdout(io.StringIO())


def full_classification_metrics(y_true, y_pred) -> dict:
    """Byte-for-byte the same definition as
    scripts/measure_multimodel_hardening.py::full_classification_metrics."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall,
            "f1": f1, "fpr": fpr, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def feature_weights(X, X_adv, mutable_idx, mutable_names):
    """Byte-for-byte the same definition as the committed measure_* scripts."""
    diff = np.abs(X_adv - X)
    mean_change = diff.mean(axis=0)
    mut = mean_change[mutable_idx]
    total = float(mut.sum())
    frac = mut / total if total > 0 else np.zeros_like(mut)
    order = np.argsort(mut)[::-1]
    return [
        {"feature": mutable_names[k], "mean_abs_delta": round(float(mut[k]), 5),
         "mass_fraction": round(float(frac[k]), 5)}
        for k in order
    ]


def attack_sample(X_test, y_test, n=N_SAMPLES, seed=ATTACK_SAMPLE_SEED):
    """The project's fixed attack-flow draw: n attack flows, RandomState(42)."""
    X_all = X_test[y_test == 1]
    idx = np.random.RandomState(seed).choice(len(X_all), min(n, len(X_all)), replace=False)
    return X_all[idx].astype(np.float32)


def conditional_asr(model, X_clean, X_adv) -> tuple[float, float, int]:
    """(raw ASR, conditional ASR, n detected pre-attack), the project's definition."""
    detected = model.predict(X_clean) == 1
    pred_adv = model.predict(X_adv)
    raw = float(np.mean(pred_adv == 0))
    cond = float(np.mean(pred_adv[detected] == 0)) if detected.sum() else float("nan")
    return raw, cond, int(detected.sum())


def train_mlp(X_train, y_train, seed: int, n_features: int | None = None):
    from adversim.models.mlp import MLPIDS
    set_all_seeds(seed)
    mlp = MLPIDS(n_features=n_features if n_features is not None else X_train.shape[1])
    with quiet():
        mlp.fit(X_train, y_train, seed=seed)
    return mlp


def load_fullfeature(split: str, seed: int, n_features: int):
    """Load a baseline checkpoint re-derived on this machine."""
    from adversim.models.mlp import MLPIDS
    mlp = MLPIDS(n_features=n_features)
    mlp.load(CKPT / f"mlp_nslkdd_{split}_fullfeature_seed{seed}.pt")
    return mlp


def jsma_on(model, constraints, X_attack):
    from adversim.attacks.jsma import JSMAAttack
    atk = JSMAAttack(model, constraints, theta=0.1, gamma=1.0)
    with quiet():
        X_adv = atk.generate(X_attack)
    return X_adv


def drop_feature_arrays(ds, drop_features: list[str]):
    """Return (X_train, X_test, kept_names, reduced_mask) with `drop_features`
    removed from the model's input entirely. Mirrors
    scripts/measure_multimodel_hardening.py exactly."""
    feature_names = ds.feature_names
    drop_idx = [feature_names.index(f) for f in drop_features]
    keep_idx = [i for i in range(len(feature_names)) if i not in drop_idx]
    kept_names = [feature_names[i] for i in keep_idx]
    reduced_mutable = set(ds.mutable_feature_names) - set(drop_features)
    reduced_mask = np.array([n in reduced_mutable for n in kept_names])
    return (ds.X_train[:, keep_idx], ds.X_test[:, keep_idx],
            kept_names, reduced_mask, keep_idx)


def fitted_scaler(ds, split: str):
    """Rebuild the loader's fitted MinMaxScaler and VERIFY it against the
    cached X_test. `load_and_preprocess()` restores cached arrays without
    refitting, so the scaler object on the dataset is unusable; this replays
    `adversim/data/nslkdd.py`'s own code path instead of trusting it."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler
    from adversim.data.nslkdd import COLUMN_NAMES, CATEGORICAL_COLS

    tr = pd.read_csv(ROOT / "Datasets/archive/KDDTrain+.txt", header=None, names=COLUMN_NAMES)
    if split == "random":
        y = (tr["label"] != "normal").astype(np.int32).values
        enc = pd.get_dummies(tr.drop(columns=["difficulty", "label"]),
                             columns=CATEGORICAL_COLS, dtype=np.float32)
        assert list(enc.columns) == ds.feature_names
        X_tr, X_te, _, _ = train_test_split(enc.values, y, test_size=0.2,
                                            random_state=42, stratify=y)
        sc = MinMaxScaler().fit(X_tr)
        chk = sc.transform(X_te).astype(np.float32)
    else:
        te = pd.read_csv(ROOT / "Datasets/archive/KDDTest+.txt", header=None, names=COLUMN_NAMES)
        enc_tr = pd.get_dummies(tr.drop(columns=["difficulty", "label"]),
                                columns=CATEGORICAL_COLS, dtype=np.float32)
        assert list(enc_tr.columns) == ds.feature_names
        enc_te = pd.get_dummies(te.drop(columns=["difficulty", "label"]),
                                columns=CATEGORICAL_COLS, dtype=np.float32)
        enc_te = enc_te.reindex(columns=ds.feature_names,
                                fill_value=np.float32(0.0)).astype(np.float32)
        sc = MinMaxScaler().fit(enc_tr.values)
        chk = sc.transform(enc_te.values).astype(np.float32)
    assert np.allclose(chk, ds.X_test, atol=1e-6), (
        f"reconstructed scaler does not reproduce cached X_test for split={split}")
    return sc


def boot_ratio_ci(base: np.ndarray, abl: np.ndarray, rng, n_boot: int = 10_000):
    """Bootstrap CI for mean(base)/mean(abl), resampling each arm separately."""
    bi = rng.integers(0, len(base), size=(n_boot, len(base)))
    ai = rng.integers(0, len(abl), size=(n_boot, len(abl)))
    bm = base[bi].mean(axis=1)
    am = abl[ai].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(am > 0, bm / am, np.inf)
    finite = np.isfinite(ratio)
    lo, hi = (np.percentile(ratio[finite], [2.5, 97.5]) if finite.any() else (np.inf, np.inf))
    point = base.mean() / abl.mean() if abl.mean() else np.inf
    return float(point), float(lo), float(hi), float(1 - finite.mean())


def write_csv(rows, name: str) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / name, index=False)
    print(f"  wrote results/review2/{name} ({len(df)} rows)", flush=True)
    return df
