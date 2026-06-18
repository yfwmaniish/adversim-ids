"""Part 2, Round 3 -- official split only.

Round 2 showed a further substantial drop with no accuracy cost on the
official split (conditional ASR 24.34% -> 0.35%, accuracy 0.8080 -> 0.8130),
which is exactly the trigger condition for continuing. The random
split did NOT meet that condition (JSMA was already at floor after Round 2:
0.02% -> 0.02%, unchanged) so it stops at Round 2 and is not rerun here.

Round 2's residual weight distribution on the official split
(results/hardening_round2_weights.csv) found the migration target to be
src_bytes (30.0% of perturbation mass, mean over 5 seeds) and su_attempted
(24.9%) -- taken directly from that aggregate, not hand-picked.

6 features dropped total: num_root, num_access_files, hot, logged_in,
src_bytes, su_attempted. Retrains from scratch, 5 seeds, official split only
(scope note: this script targets NSL-KDD/MLP only; CICIDS2017 and RF are
explicitly out of scope).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DROP_FEATURES = ["num_root", "num_access_files", "hot", "logged_in", "src_bytes", "su_attempted"]
N_SAMPLES = 1000
SEEDS = list(range(5))
SPLIT = "official"


def set_all_seeds(s: int) -> None:
    import random
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def full_classification_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    accuracy = (tp + tn) / len(y_true)
    attack_precision = tp / (tp + fp) if (tp + fp) else 0.0
    attack_recall = tp / (tp + fn) if (tp + fn) else 0.0
    attack_f1 = (2 * attack_precision * attack_recall / (attack_precision + attack_recall)
                 if (attack_precision + attack_recall) else 0.0)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    normal_precision = tn / (tn + fn) if (tn + fn) else 0.0
    normal_recall = tn / (tn + fp) if (tn + fp) else 0.0
    normal_f1 = (2 * normal_precision * normal_recall / (normal_precision + normal_recall)
                 if (normal_precision + normal_recall) else 0.0)
    return {
        "accuracy": accuracy, "attack_precision": attack_precision,
        "attack_recall": attack_recall, "attack_f1": attack_f1, "fpr": fpr,
        "normal_precision": normal_precision, "normal_recall": normal_recall,
        "normal_f1": normal_f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def feature_weights(X, X_adv, mutable_idx, mutable_names):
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


def load_baseline_jsma() -> dict:
    p = Path("results/asr_comparison.csv")
    d = pd.read_csv(p, converters={"attack": str})
    d = d[(d.target == "mlp") & (d.attack == "jsma") &
          (d.comparison == "nsl-kdd: random -> official")]
    row = d.iloc[0]
    return {"raw": row.new_asr_mean, "cond": row.new_asr_conditional_mean}


def main() -> int:
    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.data.registry import model_path
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.jsma import JSMAAttack
    from adversim.evaluation.metrics import attack_success_rate

    baseline_jsma = load_baseline_jsma()
    acc_rows, jsma_rows, weight_rows = [], [], []

    print(f"=== {SPLIT} split -- dropping {DROP_FEATURES} ===")
    ds = NSLKDDDataset(split=SPLIT)
    ds.load_and_preprocess()
    feature_names = ds.feature_names
    drop_idx = [feature_names.index(f) for f in DROP_FEATURES]
    keep_idx = [i for i in range(len(feature_names)) if i not in drop_idx]
    kept_names = [feature_names[i] for i in keep_idx]
    print(f"Dropping {DROP_FEATURES} -> {len(keep_idx)} of {len(feature_names)} features remain")

    orig_mutable = set(ds.mutable_feature_names)
    reduced_mutable = orig_mutable - set(DROP_FEATURES)
    assert len(reduced_mutable) == len(orig_mutable) - 6
    reduced_mask = np.array([n in reduced_mutable for n in kept_names])
    reduced_mutable_idx = np.where(reduced_mask)[0]
    reduced_mutable_names = [kept_names[i] for i in reduced_mutable_idx]
    print(f"Mutable set: {len(orig_mutable)} -> {reduced_mask.sum()} ({sorted(reduced_mutable)})")

    X_train_full, X_test_full = ds.X_train, ds.X_test
    y_train, y_test = ds.y_train, ds.y_test
    X_train = X_train_full[:, keep_idx]
    X_test = X_test_full[:, keep_idx]

    X_all_full = X_test_full[y_test == 1]
    idx = np.random.RandomState(42).choice(
        len(X_all_full), min(N_SAMPLES, len(X_all_full)), replace=False)
    X_attack_full = X_all_full[idx].astype(np.float32)
    X_attack = X_attack_full[:, keep_idx]

    constraints = FeatureConstraints(mask=reduced_mask)

    for seed in SEEDS:
        set_all_seeds(seed)
        mlp = MLPIDS(n_features=len(keep_idx))
        mlp.fit(X_train, y_train, seed=seed)

        ckpt = model_path("nsl-kdd", SPLIT, "mlp", seed=seed,
                          root="models/saved").with_name(
            f"mlp_nslkdd_{SPLIT}_round3_seed{seed}.pt")
        mlp.save(ckpt)

        pred = mlp.predict(X_test)
        m = full_classification_metrics(y_test, pred)
        acc_rows.append({"split": SPLIT, "seed": seed, **m})
        print(f"  [acc] seed={seed} acc={m['accuracy']:.4f} "
              f"attack_recall={m['attack_recall']:.4f} fpr={m['fpr']:.4f}")

        det_before = int((mlp.predict(X_attack) == 1).sum())
        atk = JSMAAttack(mlp, constraints, theta=0.1, gamma=1.0)
        X_adv = atk.generate(X_attack)
        asr = attack_success_rate(mlp, X_adv)
        pred_adv = mlp.predict(X_adv)
        detected = mlp.predict(X_attack) == 1
        asr_cond = (float(np.mean(pred_adv[detected] == 0))
                    if detected.sum() else float("nan"))
        jsma_rows.append({
            "split": SPLIT, "seed": seed, "asr": asr, "asr_conditional": asr_cond,
            "n": len(X_attack), "n_detected_pre_attack": det_before,
            "checkpoint": str(ckpt),
        })
        print(f"  [jsma] seed={seed} ASR={asr:.4f} cond={asr_cond:.4f} "
              f"(full-feature baseline raw={baseline_jsma['raw']:.4f} "
              f"cond={baseline_jsma['cond']:.4f})")

        w = feature_weights(X_attack, X_adv, reduced_mutable_idx, reduced_mutable_names)
        for r in w:
            weight_rows.append({"split": SPLIT, "seed": seed, **r})

    acc_df = pd.DataFrame(acc_rows)
    jsma_df = pd.DataFrame(jsma_rows)
    weight_df = pd.DataFrame(weight_rows)
    Path("results").mkdir(exist_ok=True)
    acc_df.to_csv("results/hardening_round3_accuracy.csv", index=False)
    jsma_df.to_csv("results/hardening_round3_jsma.csv", index=False)
    weight_df.to_csv("results/hardening_round3_weights.csv", index=False)

    print("\n=== SUMMARY: accuracy cost, official split, 5 seeds ===")
    for col in ["accuracy", "attack_precision", "attack_recall", "attack_f1",
                "fpr", "normal_precision", "normal_recall", "normal_f1"]:
        print(f"  {col:18s} {acc_df[col].mean():.4f} +/- {acc_df[col].std():.4f}")

    print("\n=== SUMMARY: JSMA vs round-3-ablated model (6 features dropped), 5 seeds ===")
    print(f"full-feature baseline raw={baseline_jsma['raw']*100:.2f}% cond={baseline_jsma['cond']*100:.2f}%")
    print(f"  round3   raw={jsma_df.asr.mean()*100:.2f}% +/- {jsma_df.asr.std()*100:.2f}  "
          f"cond={jsma_df.asr_conditional.mean()*100:.2f}% +/- {jsma_df.asr_conditional.std()*100:.2f}")

    print("\nWrote results/hardening_round3_{accuracy,jsma,weights}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
