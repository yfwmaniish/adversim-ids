"""Train the MLP and RF baselines under a dataset/protocol combination.

Every seed is trained from scratch and scored on that protocol's test
partition. Seed-level rows are appended to results/baselines_seeds.csv so a
partial run is still usable and nothing has to be recomputed to aggregate.

The seed-0 checkpoints are also written to models/saved/ -- those are the
fixed targets the attack suite runs against, matching the existing method
where the IDS is held constant and only attack randomness varies.

Usage:
    python scripts/run_baselines.py --dataset nsl-kdd --split random --seeds 5
    python scripts/run_baselines.py --dataset nsl-kdd --split official --seeds 5
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def set_all_seeds(s: int) -> None:
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Binary metrics with attack (1) as the positive class, plus FPR."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    accuracy = (tp + tn) / len(y_true) if len(y_true) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "accuracy": accuracy, "precision": precision, "recall": recall,
        "f1": f1, "fpr": fpr, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nsl-kdd",
                    choices=["nsl-kdd", "cicids2017", "cicids2017-corrected"])
    ap.add_argument("--split", default="random", choices=["random", "official"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-list", default="",
                    help="explicit comma list of seeds (overrides --seeds)")
    ap.add_argument("--models", default="rf,mlp")
    ap.add_argument("--out", default="results/baselines_seeds.csv")
    ap.add_argument("--save-seed", type=int, default=0,
                    help="which seed's checkpoints become the attack targets")
    args = ap.parse_args()

    seeds = ([int(s) for s in args.seed_list.split(",")]
             if args.seed_list else list(range(args.seeds)))
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    def log(m):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)

    from adversim.data.registry import build_dataset, combo_slug, model_path
    from adversim.models.mlp import MLPIDS
    from adversim.models.random_forest import RandomForestIDS

    log(f"Loading {args.dataset} (split={args.split}) ...")
    ds = build_dataset(args.dataset, args.split)
    ds.load_and_preprocess()
    log(f"X_train={ds.X_train.shape} X_test={ds.X_test.shape} "
        f"features={ds.n_features} mutable={ds.n_mutable}")
    log(f"train attack ratio={ds.y_train.mean():.4f} "
        f"test attack ratio={ds.y_test.mean():.4f}")

    # Persist the preprocessing diagnostics next to the results so schema and
    # categorical handling are auditable without rerunning anything.
    diag = getattr(ds, "diagnostics", {}) or {}
    if diag:
        diag_dir = Path("results/diagnostics")
        diag_dir.mkdir(parents=True, exist_ok=True)
        p = diag_dir / f"preprocessing_{combo_slug(args.dataset, args.split)}.json"
        p.write_text(json.dumps(diag, indent=2), encoding="utf-8")
        log(f"diagnostics -> {p}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        for name in models:
            t0 = time.time()
            set_all_seeds(seed)
            try:
                if name == "rf":
                    clf = RandomForestIDS(random_state=seed)
                    clf.fit(ds.X_train, ds.y_train)
                else:
                    clf = MLPIDS(n_features=ds.n_features)
                    clf.fit(ds.X_train, ds.y_train, seed=seed)

                pred = clf.predict(ds.X_test)
                m = classification_metrics(ds.y_test, pred)
                row = {
                    "dataset": args.dataset,
                    "split": args.split,
                    "model": name,
                    "seed": seed,
                    "n_train": int(len(ds.X_train)),
                    "n_test": int(len(ds.X_test)),
                    "n_features": int(ds.n_features),
                    "n_mutable": int(ds.n_mutable),
                    "train_attack_ratio": round(float(ds.y_train.mean()), 6),
                    "test_attack_ratio": round(float(ds.y_test.mean()), 6),
                    **{k: (round(v, 6) if isinstance(v, float) else v)
                       for k, v in m.items()},
                    "train_secs": round(time.time() - t0, 1),
                    "status": "ok",
                }
                pd.DataFrame([row]).to_csv(
                    out, mode="a", header=not out.exists(), index=False
                )
                log(f"DONE {args.dataset}/{args.split}/{name} seed={seed}  "
                    f"acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
                    f"fpr={m['fpr']:.4f}  ({time.time()-t0:.0f}s)")

                if seed == args.save_seed:
                    p = model_path(args.dataset, args.split, name, seed=seed)
                    clf.save(p)
                    log(f"  saved target checkpoint -> {p}")
            except Exception as e:  # recorded, never silently skipped
                pd.DataFrame([{
                    "dataset": args.dataset, "split": args.split,
                    "model": name, "seed": seed, "status": f"FAILED: {e}",
                }]).to_csv(out, mode="a", header=not out.exists(), index=False)
                log(f"FAIL {args.dataset}/{args.split}/{name} seed={seed}: {e}")

    log("baselines done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
