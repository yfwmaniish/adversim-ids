"""Part 1 -- specificity control: drop two LOW-saliency Tier-1
features instead of the two JSMA targets (num_root/num_access_files) and
measure whether JSMA is still suppressed.

If JSMA collapses just as much when the *wrong* (low-saliency) pair is
removed, the earlier feature-hardening result is not about targeting JSMA's
actual salient features -- it would be a generic effect of shrinking the
mutable dimensionality by two. If JSMA stays roughly at its full-feature
baseline, the earlier result is specific to the removed features, not a
side effect of dimensionality.

The two features (root_shell, num_shells) were selected mechanically as the
two lowest-saliency Tier-1 features under the same compute_saliency() used
by scripts/run_ratio_sweep.py, on the same full-feature random-split MLP
checkpoint (models/saved/mlp_nslkdd.pt) -- see
results/diagnostics/low_saliency_selection.json for the full ranking. Not
hand-picked to favour either outcome.

Retrains from scratch (not inference-time zeroing), same convention as
scripts/measure_feature_hardening.py: both NSL-KDD protocols, 5 seeds,
checkpoints saved so this is inspectable without rerunning.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DROP_FEATURES = ["root_shell", "num_shells"]
N_SAMPLES = 1000
SEEDS = list(range(5))


def set_all_seeds(s: int) -> None:
    import random
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def full_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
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
        "accuracy": accuracy,
        "attack_precision": attack_precision, "attack_recall": attack_recall,
        "attack_f1": attack_f1, "fpr": fpr,
        "normal_precision": normal_precision, "normal_recall": normal_recall,
        "normal_f1": normal_f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def load_baseline_jsma() -> dict:
    p = Path("results/asr_comparison.csv")
    d = pd.read_csv(p, converters={"attack": str})
    d = d[(d.target == "mlp") & (d.attack == "jsma") &
          (d.comparison == "nsl-kdd: random -> official")]
    row = d.iloc[0]
    return {
        "random": {"raw": row.old_asr_mean, "cond": row.old_asr_conditional_mean},
        "official": {"raw": row.new_asr_mean, "cond": row.new_asr_conditional_mean},
    }


def main() -> int:
    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.data.registry import model_path
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.jsma import JSMAAttack
    from adversim.evaluation.metrics import attack_success_rate

    baseline_jsma = load_baseline_jsma()
    print(f"Baseline (full-feature) JSMA: random raw={baseline_jsma['random']['raw']:.4f} "
          f"cond={baseline_jsma['random']['cond']:.4f} | official "
          f"raw={baseline_jsma['official']['raw']:.4f} cond={baseline_jsma['official']['cond']:.4f}")

    acc_rows = []
    jsma_rows = []

    for split in ["random", "official"]:
        print(f"\n=== {split} split ===")
        ds = NSLKDDDataset(split=split)
        ds.load_and_preprocess()
        feature_names = ds.feature_names
        drop_idx = [feature_names.index(f) for f in DROP_FEATURES]
        keep_idx = [i for i in range(len(feature_names)) if i not in drop_idx]
        kept_names = [feature_names[i] for i in keep_idx]
        print(f"Dropping {DROP_FEATURES} -> {len(keep_idx)} of {len(feature_names)} features remain")

        orig_mutable = set(ds.mutable_feature_names)
        reduced_mutable = orig_mutable - set(DROP_FEATURES)
        assert len(reduced_mutable) == len(orig_mutable) - 2
        reduced_mask = np.array([n in reduced_mutable for n in kept_names])
        print(f"Mutable set: {len(orig_mutable)} -> {reduced_mask.sum()} "
              f"({sorted(reduced_mutable)})")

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

            ckpt = model_path("nsl-kdd", split, "mlp", seed=seed,
                              root="models/saved").with_name(
                f"mlp_nslkdd_{split}_lowsal_seed{seed}.pt")
            mlp.save(ckpt)

            pred = mlp.predict(X_test)
            m = full_classification_metrics(y_test, pred)
            acc_rows.append({"split": split, "seed": seed, **m})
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
                "split": split, "seed": seed, "asr": asr, "asr_conditional": asr_cond,
                "n": len(X_attack), "n_detected_pre_attack": det_before,
                "checkpoint": str(ckpt),
            })
            print(f"  [jsma] seed={seed} ASR={asr:.4f} cond={asr_cond:.4f} "
                  f"(baseline raw={baseline_jsma[split]['raw']:.4f} "
                  f"cond={baseline_jsma[split]['cond']:.4f})")

    acc_df = pd.DataFrame(acc_rows)
    jsma_df = pd.DataFrame(jsma_rows)
    Path("results").mkdir(exist_ok=True)
    acc_df.to_csv("results/low_saliency_control_accuracy.csv", index=False)
    jsma_df.to_csv("results/low_saliency_control_jsma.csv", index=False)

    print("\n=== SUMMARY: accuracy cost, both protocols, 5 seeds ===")
    for split in ["random", "official"]:
        sub = acc_df[acc_df.split == split]
        print(f"\n{split}:")
        for col in ["accuracy", "attack_precision", "attack_recall", "attack_f1",
                    "fpr", "normal_precision", "normal_recall", "normal_f1"]:
            print(f"  {col:18s} {sub[col].mean():.4f} +/- {sub[col].std():.4f}")

    print("\n=== SUMMARY: JSMA vs low-saliency-ablated model, both protocols, 5 seeds ===")
    for split in ["random", "official"]:
        sub = jsma_df[jsma_df.split == split]
        b = baseline_jsma[split]
        print(f"\n{split}: baseline raw={b['raw']*100:.2f}% cond={b['cond']*100:.2f}%")
        print(f"  ablated  raw={sub.asr.mean()*100:.2f}% +/- {sub.asr.std()*100:.2f}  "
              f"cond={sub.asr_conditional.mean()*100:.2f}% +/- {sub.asr_conditional.std()*100:.2f}")

    print("\nWrote results/low_saliency_control_accuracy.csv, "
          "results/low_saliency_control_jsma.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
