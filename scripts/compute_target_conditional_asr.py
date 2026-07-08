"""Table F -- compute TARGET-model conditional ASR for the
transferability matrix via pure inference on already-persisted per-sample
arrays (X_clean, X_adv). No attack is regenerated and no model is
retrained -- this only loads existing checkpoints and scores existing
arrays, which the run_attack_suite.py pipeline never did for the transfer
column (it only ever computed target *raw* ASR via attack_success_rate()).

For any cell with no persisted per-sample directory (all NSL-KDD MLP-source
cells -- fgsm/pgd/jsma/nes/zoo/rl_ppo/rl_dqn -- were run before persistence
was standardised for MLP and were never re-run with --persist), this is
reported as unavailable, not silently backfilled with raw ASR.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adversim.models.mlp import MLPIDS
from adversim.models.random_forest import RandomForestIDS
from adversim.data.registry import model_path

# (dataset_label_in_matrix, dataset_key_for_model_path, per_sample_dataset_prefix, split)
DATASETS = [
    ("nsl-kdd", "nsl-kdd", "nsl-kdd", "random"),
    ("cicids2017", "cicids2017", "cicids2017", "random"),
    ("cicids2017-corrected", "cicids2017-corrected", "cicids2017-corrected", "random"),
]

ATTACKS_BY_SOURCE = {
    "mlp": ["fgsm", "pgd", "jsma", "nes", "zoo", "rl_ppo", "rl_dqn"],
    "rf": ["nes", "zoo", "rl_ppo", "rl_dqn"],
}

_model_cache = {}
def load_model(dataset_key, split, name):
    key = (dataset_key, split, name)
    if key in _model_cache:
        return _model_cache[key]
    p = model_path(dataset_key, split, name, seed=0)
    if name == "mlp":
        n_features = {"nsl-kdd": 122, "cicids2017": 78, "cicids2017-corrected": 82}[dataset_key]
        m = MLPIDS(n_features=n_features)
    else:
        m = RandomForestIDS()
    try:
        m.load(p)
    except Exception as e:
        print(f"  COULD NOT LOAD {p}: {e}")
        return None
    _model_cache[key] = m
    return m


def main() -> int:
    rows = []
    for matrix_label, dataset_key, ps_prefix, split in DATASETS:
        for source in ["mlp", "rf"]:
            target = "rf" if source == "mlp" else "mlp"
            target_model = load_model(dataset_key, split, target)
            for attack in ATTACKS_BY_SOURCE[source]:
                cell_dirs = sorted(ROOT.glob(f"results/per_sample/{ps_prefix}__{split}__{source}__{attack}__seed*"))
                if not cell_dirs:
                    rows.append({
                        "dataset": matrix_label, "source": source, "target": target,
                        "attack": attack, "n_seeds_available": 0,
                        "target_cond_asr_mean": None, "target_cond_asr_sd": None,
                        "status": "unavailable (no persisted per-sample data)",
                    })
                    print(f"{matrix_label}/{source}->{target}/{attack}: NO PERSISTED DATA")
                    continue
                per_seed_cond = []
                for d in cell_dirs:
                    npz = np.load(d / "arrays.npz")
                    X_clean, X_adv = npz["X_clean"], npz["X_adv"]
                    pred_clean_t = target_model.predict(X_clean)
                    pred_adv_t = target_model.predict(X_adv)
                    detected_t = pred_clean_t == 1
                    if detected_t.sum() == 0:
                        cond = float("nan")
                    else:
                        cond = float(np.mean(pred_adv_t[detected_t] == 0))
                    per_seed_cond.append(cond)
                arr = np.array(per_seed_cond)
                rows.append({
                    "dataset": matrix_label, "source": source, "target": target,
                    "attack": attack, "n_seeds_available": len(cell_dirs),
                    "target_cond_asr_mean": round(float(np.nanmean(arr)) * 100, 2),
                    "target_cond_asr_sd": round(float(np.nanstd(arr)) * 100, 2) if len(arr) > 1 else 0.0,
                    "status": "ok",
                    "per_seed": ";".join(f"{v*100:.2f}" for v in per_seed_cond),
                })
                print(f"{matrix_label}/{source}->{target}/{attack}: n={len(cell_dirs)} "
                      f"target_cond_mean={np.nanmean(arr)*100:.2f}%")

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "transferability_target_conditional.csv", index=False)
    print("\nWrote results/transferability_target_conditional.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
