"""Shared helpers for round 3.

Everything that round 2 already settled is imported from
`scripts/review2_common.py` rather than rewritten, so the attack-sample draw,
the conditional-ASR definition, the metrics block, the MLP training procedure
and the bootstrap ratio interval are byte-for-byte the ones already committed
and reviewed. This module adds only what round 3 needs on top:

  - a results directory and write_csv for results/review3/
  - 10 training seeds (round 2 used 5; see results/review3/PLAN.md for why)
  - dataset loading for both datasets behind one name
  - Random Forest training, which is new in this round
  - tier pools for either dataset behind one name
  - Spearman rho with a bootstrap interval over subset seeds
  - normalised entropy and Gini of perturbation mass, the paper's own
    adjudication method for dense versus sparse
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review2_common import (  # noqa: E402,F401  (re-exported on purpose)
    N_SAMPLES, attack_sample, boot_ratio_ci, conditional_asr, feature_weights,
    full_classification_metrics, jsma_on, quiet, set_all_seeds, train_mlp,
)

OUT = ROOT / "results" / "review3"

# Round 3 uses 10 training seeds per arm for anything resting on a
# significance test. See PLAN.md: at 5 vs 5 the smallest two-sided
# Mann-Whitney p is 2/C(10,5) = 0.0079, at 10 vs 10 it is 2/C(20,10) = 1.08e-5.
SEEDS = list(range(10))
SUBSET_SEEDS = list(range(5))
ATTACK_SEEDS = list(range(5))
BOOTSTRAP_SEED = 20261118
N_BOOT = 10_000

DATASETS = ("nslkdd", "cicids")


def read_results_csv(path) -> pd.DataFrame:
    """Read a results CSV back without losing the last bit of any float.

    pandas' default CSV float parser is fast but not correctly rounded, so
    reading a committed value like 0.16141258565043426 and writing it out
    again yields 0.1614125856504342, one unit in the last place away. That
    matters here only because the resume paths read their own committed
    output back and rewrite it: a reused row would come back 1 ULP off and
    the committed file would change, which this round forbids. Every
    read-back of a results file goes through this, and
    float_precision="round_trip" makes the parse exact.

    This is deliberately NOT used for reading the raw datasets. Those are
    parsed the same way on every run, so they are self-consistent, and
    switching their parser would move real numbers.
    """
    return pd.read_csv(path, float_precision="round_trip")


def write_csv(rows, name: str) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / name, index=False)
    print(f"  wrote results/review3/{name} ({len(df)} rows)", flush=True)
    return df


def load_dataset(which: str):
    """Load either dataset through its committed loader, unchanged."""
    if which == "nslkdd":
        from adversim.data.nslkdd import NSLKDDDataset
        ds = NSLKDDDataset(split="random")
    elif which == "cicids":
        from adversim.data.cicids2017_corrected import CICIDS2017CorrectedDataset
        ds = CICIDS2017CorrectedDataset()
    else:
        raise ValueError(f"unknown dataset {which!r}, expected one of {DATASETS}")
    ds.load_and_preprocess()
    return ds


def tier_pools_for(which: str, feature_names: list[str]) -> dict[int, list[str]]:
    """Tier pools for either dataset, each from its own recorded taxonomy."""
    if which == "nslkdd":
        from adversim.constraints.tiers import tier_pools
        return tier_pools(feature_names)
    if which == "cicids":
        from adversim.constraints.tiers_cicids import tier_pools_cicids
        return tier_pools_cicids(feature_names)
    raise ValueError(f"unknown dataset {which!r}")


def train_rf(X_train, y_train, seed: int, n_jobs: int = 6, predict_n_jobs: int = 1):
    """Committed RandomForestIDS, random_state varied per seed.

    Fits with n_jobs threads, then drops to predict_n_jobs=1 for inference.
    This is a pure performance setting and changes no result: a forest's trees
    are fully determined by random_state and n_estimators, and scikit-learn
    draws each tree's seed sequentially before fitting them in parallel, so the
    fitted model is identical at any thread count.

    Why it matters here: NES queries the model in 50-row batches, and at that
    size thread dispatch costs more than the work. Measured on this machine,
    one 50-row predict_proba against a 200-tree forest takes 13.10 ms at
    n_jobs=1 against 30.85 ms at n_jobs=5, so the single-threaded setting is
    2.4x faster. Since each process then needs only one core, many NES runs can
    be sharded across cores instead, which compounds the gain.
    """
    from adversim.models.random_forest import RandomForestIDS
    rf = RandomForestIDS(n_estimators=200, random_state=seed)
    try:
        rf.model.set_params(n_jobs=n_jobs)
    except Exception:
        pass
    with quiet():
        rf.fit(X_train, y_train)
    try:
        rf.model.set_params(n_jobs=predict_n_jobs)
    except Exception:
        pass
    return rf


def fpr(y_true, y_pred) -> float:
    """False positive rate on the benign class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    neg = y_true == 0
    n = int(neg.sum())
    return float(((y_pred == 1) & neg).sum() / n) if n else float("nan")


def zero_perturbation_floor(model, X_attack) -> float:
    """Conditional ASR of a no-op attack. Must be exactly 0.0.

    A pipeline sanity check that the conditional denominator and the success
    test are wired correctly, recorded per model (PLAN.md).
    """
    _, cond, _ = conditional_asr(model, X_attack, X_attack.copy())
    return float(cond)


def spearman_boot(sizes, per_seed_means, rng, n_boot: int = N_BOOT):
    """Spearman rho over sizes, with a bootstrap interval over subset seeds.

    per_seed_means: array (n_seeds, n_sizes) of mean conditional ASR.
    Resamples seeds, recomputes per-size means, recomputes rho. This is the
    same construction round 2 used for the nested-arm rho.
    """
    from scipy.stats import spearmanr
    per_seed_means = np.asarray(per_seed_means, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    point = float(spearmanr(sizes, per_seed_means.mean(axis=0)).statistic)
    n_seeds = per_seed_means.shape[0]
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_seeds, n_seeds)
        draws[b] = spearmanr(sizes, per_seed_means[idx].mean(axis=0)).statistic
    draws = draws[~np.isnan(draws)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi), float((draws >= 1.0 - 1e-12).mean())


def boot_mean_ci(vals, rng, n_boot: int = N_BOOT):
    """Percentile bootstrap interval for a mean."""
    vals = np.asarray(vals, dtype=float)
    draws = np.array([vals[rng.integers(0, len(vals), len(vals))].mean()
                      for _ in range(n_boot)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def mass_concentration(X, X_adv, mutable_idx) -> dict:
    """Normalised entropy and Gini of per-feature perturbation mass.

    The paper's own adjudication method for dense versus sparse
    (results/TRANSFERABILITY.md), applied here so a nominal label can be
    checked rather than trusted.
    """
    d = np.abs(np.asarray(X_adv) - np.asarray(X))[:, mutable_idx]
    mass = d.sum(axis=0)
    total = mass.sum()
    k = len(mass)
    if total <= 0 or k == 0:
        return {"normalised_entropy": float("nan"), "gini": float("nan"),
                "n_features_with_mass": 0}
    p = mass / total
    nz = p[p > 0]
    ent = float(-(nz * np.log(nz)).sum())
    norm_ent = ent / np.log(k) if k > 1 else float("nan")
    s = np.sort(mass)
    cum = np.arange(1, k + 1)
    gini = float((2 * (cum * s).sum()) / (k * s.sum()) - (k + 1) / k)
    return {"normalised_entropy": norm_ent, "gini": gini,
            "n_features_with_mass": int((mass > 0).sum())}


def cliffs_delta(a, b) -> float:
    """Cliff's delta for a versus b. Byte-identical construction to round 2."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))
