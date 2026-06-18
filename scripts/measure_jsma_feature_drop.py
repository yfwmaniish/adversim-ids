"""Issue 4 (optional): accuracy cost of dropping JSMA's top-value features.

Retrains the MLP on NSL-KDD (random split) with `num_root` and
`num_access_files` removed from the model's input entirely -- not from the
attacker's reach (the mask is untouched), from what the classifier looks at
-- and reports accuracy/precision/recall/F1/FPR against the existing 5-seed
full-feature baseline. Standalone and separate from the ratio sweep: this
measures a different intervention (dropping model inputs) from what the
sweep measures (varying attacker access).

Does not modify the constraint mask, any attack implementation, or the
existing baseline artefacts -- writes to its own output file.

Usage:
    python scripts/measure_jsma_feature_drop.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DROP_FEATURES = ["num_root", "num_access_files"]


def set_all_seeds(s: int) -> None:
    import random
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall,
            "f1": f1, "fpr": fpr}


def main() -> int:
    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.models.mlp import MLPIDS

    print("Loading NSL-KDD (random split) ...")
    ds = NSLKDDDataset(split="random")
    ds.load_and_preprocess()
    feature_names = ds.feature_names
    drop_idx = [feature_names.index(f) for f in DROP_FEATURES]
    keep_idx = [i for i in range(len(feature_names)) if i not in drop_idx]
    print(f"Dropping {DROP_FEATURES} (indices {drop_idx}) from {len(feature_names)} "
          f"features -> {len(keep_idx)} remain")

    X_train = ds.X_train[:, keep_idx]
    X_test = ds.X_test[:, keep_idx]
    y_train, y_test = ds.y_train, ds.y_test

    rows = []
    for seed in range(5):
        set_all_seeds(seed)
        mlp = MLPIDS(n_features=X_train.shape[1])
        mlp.fit(X_train, y_train, seed=seed)
        pred = mlp.predict(X_test)
        m = classification_metrics(y_test, pred)
        rows.append({"seed": seed, **m})
        print(f"  seed={seed} acc={m['accuracy']:.4f} recall={m['recall']:.4f} "
              f"precision={m['precision']:.4f} f1={m['f1']:.4f} fpr={m['fpr']:.4f}")

    df = pd.DataFrame(rows)
    out = Path("results/jsma_feature_drop_mlp.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print("\n=== dropped-feature MLP, 5 seeds ===")
    for col in ["accuracy", "precision", "recall", "f1", "fpr"]:
        print(f"  {col}: {df[col].mean():.4f} +/- {df[col].std():.4f}")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
