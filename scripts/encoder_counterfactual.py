"""
Counterfactual check for the pre-split one-hot encoding in the NSL-KDD random split.

The reviewer asks whether fitting the encoder on all of KDDTrain+ before the 80/20
split affected the reported results. This script answers it without retraining.

Argument
--------
The only categorical level present in the test fold and absent from the training
fold is `service_http_2784`. Its column is zero for every training row, so the
gradient of the loss with respect to its first-layer weights is exactly zero at
every optimisation step: the weight never leaves its initialisation, and because
its contribution to every training forward pass is x_j * W[:, j] = 0, it never
influences any other weight's gradient either. The model that would have been
trained with the encoder fitted train-only (121 columns) is therefore the model
that was trained (122 columns) with that column removed.

The counterfactual is then exactly: re-evaluate the committed checkpoints with
that column zeroed in the test matrix.

Run from the repo root. Writes results/encoder_audit/counterfactual.csv.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
PROC = REPO / "data" / "processed" / "nslkdd"
CKPT = REPO / "models" / "saved"
OUT = REPO / "results" / "encoder_audit"
SEEDS = range(5)
CKPT_FMT = "mlp_nslkdd_random_fullfeature_seed{seed}.pt"
N_ATTACK_SAMPLE = 1000          # evaluator.py:53
SAMPLE_SEED = 42                # evaluator.py:53


def forward(state, X):
    """Eval-mode forward pass for the committed MLP (Linear/ReLU/Dropout x2 + Linear)."""
    x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    x = torch.relu(x @ state["net.0.weight"].T + state["net.0.bias"])
    x = torch.relu(x @ state["net.3.weight"].T + state["net.3.bias"])
    return (x @ state["net.6.weight"].T + state["net.6.bias"]).numpy()


def main():
    X = np.load(PROC / "X_test.npy")
    y = np.load(PROC / "y_test.npy")
    X_train = np.load(PROC / "X_train.npy")
    names = json.loads((PROC / "meta.json").read_text())["feature_names"]

    onehot = [i for i, n in enumerate(names)
              if n.startswith(("protocol_type_", "service_", "flag_"))]
    tr = X_train[:, onehot].sum(axis=0)
    te = X[:, onehot].sum(axis=0)
    leaked = [onehot[k] for k in range(len(onehot)) if tr[k] == 0 and te[k] > 0]
    assert leaked, "no test-only levels found; nothing to check"
    print(f"test-only one-hot columns: {[names[c] for c in leaked]}")

    affected = np.where((X[:, leaked] > 0).any(axis=1))[0]
    print(f"affected test rows: {len(affected)} of {len(X)} "
          f"({100 * len(affected) / len(X):.4f}%)")

    # Counterfactual matrix: encoder fitted train-only would not emit these columns,
    # so the affected rows carry an all-zero block for that categorical field.
    X_cf = X.copy()
    X_cf[:, leaked] = 0.0

    attack_rows = np.where(y == 1)[0]
    idx = np.random.RandomState(SAMPLE_SEED).choice(
        len(attack_rows), N_ATTACK_SAMPLE, replace=False
    )
    sample = attack_rows[idx]
    in_sample = int(np.isin(affected, sample).sum())
    print(f"affected rows inside the {N_ATTACK_SAMPLE}-flow attack sample: {in_sample}")

    rows = []
    for seed in SEEDS:
        ck = torch.load(CKPT / CKPT_FMT.format(seed=seed),
                        map_location="cpu", weights_only=False)
        state = ck["model_state"]
        W = state["net.0.weight"].numpy()
        norms = np.linalg.norm(W, axis=0)

        logit_a, logit_b = forward(state, X), forward(state, X_cf)
        pred_a, pred_b = logit_a.argmax(1), logit_b.argmax(1)

        rows.append({
            "seed": seed,
            "leaked_col_weight_norm": float(norms[leaked[0]]),
            "init_scale_expected": float(np.sqrt(W.shape[0] * (1 / np.sqrt(W.shape[1])) ** 2 / 3)),
            "median_col_weight_norm": float(np.median(norms)),
            "leaked_col_norm_rank": int((norms < norms[leaked[0]]).sum()) + 1,
            "n_columns": W.shape[1],
            "pred_flips_full_test": int((pred_a != pred_b).sum()),
            "pred_flips_attack_sample": int((pred_a[sample] != pred_b[sample]).sum()),
            "accuracy_actual": float((pred_a == y).mean()),
            "accuracy_counterfactual": float((pred_b == y).mean()),
            "affected_row_detected": bool(pred_a[affected[0]] == 1),
            "affected_row_margin_actual": float(logit_a[affected[0], 1] - logit_a[affected[0], 0]),
            "affected_row_margin_counterfactual": float(logit_b[affected[0], 1] - logit_b[affected[0], 0]),
            "median_abs_margin": float(np.median(np.abs(logit_a[:, 1] - logit_a[:, 0]))),
        })

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "counterfactual.csv", index=False)
    print(df.to_string(index=False))

    total = int(df.pred_flips_full_test.sum())
    print(f"\nTotal prediction flips across all seeds and all test rows: {total}")
    if total == 0:
        print("The counterfactual leaves every clean prediction unchanged.")
    print(f"Upper bound on any conditional-ASR change: {in_sample}/{N_ATTACK_SAMPLE} "
          f"= {100 * in_sample / N_ATTACK_SAMPLE:.1f} percentage points, by counting.")


if __name__ == "__main__":
    main()
