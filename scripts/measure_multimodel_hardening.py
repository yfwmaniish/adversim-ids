"""Steps 2-4 -- multi-model hardening replication.

Step 1 (scripts/measure_multimodel_saliency.py) found each of the 3
target models' own top-2 JSMA-critical features by mass fraction:
  - model 0 (source JSMA 14.87%): num_root, logged_in
  - model 1 (source JSMA 26.51%): num_root, logged_in  (identical set to model 0)
  - model 2 (source JSMA 40.82%): num_root, num_access_files

Only 2 distinct feature pairs are therefore needed to cover both the
"own-pair" (Step 2/3) and "cross-model" (Step 4) conditions for all three
models -- retraining is deduplicated accordingly:

  pair_A = {num_root, logged_in}          -- model 0's own pair, model 1's
                                              own pair (identical set), and
                                              the cross-model test on model 2
  pair_B = {num_root, num_access_files}   -- model 2's own pair, the
                                              historical pair from earlier
                                              hardening rounds, and
                                              the cross-model test on
                                              models 0 and 1

Each pair is retrained from scratch, both NSL-KDD protocols, 5 seeds
(0-4, the project's standard convention for every prior ablation study --
not the 0/1/2 "source model" index, which only selects *which pair* to
drop). Compared seed-matched (ablated seed k vs. full-feature seed k) against
the already-existing 5-seed full-feature baseline
(results/baselines_seeds.csv for accuracy,
results/fullfeature_seedmatched_jsma.csv for JSMA) -- no baseline retraining
needed, matching established best practice from earlier rounds for like-for-like
comparison.

Retrains from scratch, not inference-time zeroing. Does not modify any
attack implementation, tier definition, or the constraint mask.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = {
    "pair_A_num_root_logged_in": ["num_root", "logged_in"],
    "pair_B_num_root_num_access_files": ["num_root", "num_access_files"],
}
N_SAMPLES = 1000
SEEDS = list(range(5))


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
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall,
            "f1": f1, "fpr": fpr, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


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


def main() -> int:
    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.jsma import JSMAAttack
    from adversim.evaluation.metrics import attack_success_rate

    acc_rows, jsma_rows, weight_rows = [], [], []

    for pair_name, drop_features in PAIRS.items():
        for split in ["random", "official"]:
            print(f"\n=== {pair_name} ({drop_features}) -- {split} split ===")
            ds = NSLKDDDataset(split=split)
            ds.load_and_preprocess()
            feature_names = ds.feature_names
            drop_idx = [feature_names.index(f) for f in drop_features]
            keep_idx = [i for i in range(len(feature_names)) if i not in drop_idx]
            kept_names = [feature_names[i] for i in keep_idx]

            orig_mutable = set(ds.mutable_feature_names)
            reduced_mutable = orig_mutable - set(drop_features)
            assert len(reduced_mutable) == len(orig_mutable) - 2
            reduced_mask = np.array([n in reduced_mutable for n in kept_names])
            reduced_mutable_idx = np.where(reduced_mask)[0]
            reduced_mutable_names = [kept_names[i] for i in reduced_mutable_idx]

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

                ckpt = Path(f"models/saved/mlp_nslkdd_{split}_{pair_name}_seed{seed}.pt")
                mlp.save(ckpt)

                pred = mlp.predict(X_test)
                m = full_classification_metrics(y_test, pred)
                acc_rows.append({"pair": pair_name, "split": split, "seed": seed, **m})
                print(f"  [acc] seed={seed} acc={m['accuracy']:.4f} "
                      f"recall={m['recall']:.4f} fpr={m['fpr']:.4f}")

                det_before = int((mlp.predict(X_attack) == 1).sum())
                atk = JSMAAttack(mlp, constraints, theta=0.1, gamma=1.0)
                X_adv = atk.generate(X_attack)
                asr = attack_success_rate(mlp, X_adv)
                pred_adv = mlp.predict(X_adv)
                detected = mlp.predict(X_attack) == 1
                asr_cond = (float(np.mean(pred_adv[detected] == 0))
                            if detected.sum() else float("nan"))
                jsma_rows.append({
                    "pair": pair_name, "split": split, "seed": seed,
                    "asr": asr, "asr_conditional": asr_cond,
                    "n": len(X_attack), "n_detected_pre_attack": det_before,
                    "checkpoint": str(ckpt),
                })
                print(f"  [jsma] seed={seed} ASR={asr:.4f} cond={asr_cond:.4f}")

                w = feature_weights(X_attack, X_adv, reduced_mutable_idx, reduced_mutable_names)
                for r in w:
                    weight_rows.append({"pair": pair_name, "split": split, "seed": seed, **r})

    acc_df = pd.DataFrame(acc_rows)
    jsma_df = pd.DataFrame(jsma_rows)
    weight_df = pd.DataFrame(weight_rows)
    Path("results").mkdir(exist_ok=True)
    acc_df.to_csv("results/multimodel_hardening_accuracy.csv", index=False)
    jsma_df.to_csv("results/multimodel_hardening_jsma.csv", index=False)
    weight_df.to_csv("results/multimodel_hardening_weights.csv", index=False)

    print("\n=== SUMMARY ===")
    for pair_name in PAIRS:
        for split in ["random", "official"]:
            a = acc_df[(acc_df.pair == pair_name) & (acc_df.split == split)]
            j = jsma_df[(jsma_df.pair == pair_name) & (jsma_df.split == split)]
            print(f"\n{pair_name} / {split}: "
                  f"acc={a.accuracy.mean():.4f}+/-{a.accuracy.std():.4f}  "
                  f"jsma_raw={j.asr.mean()*100:.2f}%+/-{j.asr.std()*100:.2f}  "
                  f"jsma_cond={j.asr_conditional.mean()*100:.2f}%+/-{j.asr_conditional.std()*100:.2f}")

    print("\nWrote results/multimodel_hardening_{accuracy,jsma,weights}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
