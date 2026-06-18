"""Part 1 (+ Part 3 via --extra-pair) -- single-feature ablations
on model 0, to decompose the earlier pair effects.

An earlier multi-model hardening pass found pair_B = {num_root, num_access_files} reduces JSMA on model 0
by 740.7x (random split) while pair_A = {num_root, logged_in} reduces it by
only 8.8x, despite logged_in carrying MORE perturbation mass than
num_access_files on model 0 (17.19% vs 12.01%). This script isolates each
feature's individual contribution by dropping exactly one at a time (plus,
optionally via --extra-pair, a pair that excludes num_root entirely, to test
its necessity -- Part 3).

Retrains from scratch, both protocols, 5 seeds (0-4), matching every prior
ablation study's convention. Does not modify any attack implementation,
tier definition, or the constraint mask.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SINGLE_FEATURES = ["num_root", "num_access_files", "logged_in"]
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


def run_condition(cond_name, drop_features, ds_cache):
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.jsma import JSMAAttack
    from adversim.evaluation.metrics import attack_success_rate

    acc_rows, jsma_rows, weight_rows = [], [], []

    for split in ["random", "official"]:
        ds = ds_cache[split]
        feature_names = ds.feature_names
        drop_idx = [feature_names.index(f) for f in drop_features]
        keep_idx = [i for i in range(len(feature_names)) if i not in drop_idx]
        kept_names = [feature_names[i] for i in keep_idx]

        orig_mutable = set(ds.mutable_feature_names)
        reduced_mutable = orig_mutable - set(drop_features)
        assert len(reduced_mutable) == len(orig_mutable) - len(drop_features)
        reduced_mask = np.array([n in reduced_mutable for n in kept_names])
        reduced_mutable_idx = np.where(reduced_mask)[0]
        reduced_mutable_names = [kept_names[i] for i in reduced_mutable_idx]

        X_train = ds.X_train[:, keep_idx]
        X_test = ds.X_test[:, keep_idx]
        y_train, y_test = ds.y_train, ds.y_test

        X_all_full = ds.X_test[ds.y_test == 1]
        idx = np.random.RandomState(42).choice(
            len(X_all_full), min(N_SAMPLES, len(X_all_full)), replace=False)
        X_attack_full = X_all_full[idx].astype(np.float32)
        X_attack = X_attack_full[:, keep_idx]

        constraints = FeatureConstraints(mask=reduced_mask)
        print(f"\n=== {cond_name} ({drop_features}) -- {split} split ===")

        for seed in SEEDS:
            set_all_seeds(seed)
            mlp = MLPIDS(n_features=len(keep_idx))
            mlp.fit(X_train, y_train, seed=seed)

            ckpt = Path(f"models/saved/mlp_nslkdd_{split}_{cond_name}_seed{seed}.pt")
            mlp.save(ckpt)

            pred = mlp.predict(X_test)
            m = full_classification_metrics(y_test, pred)
            acc_rows.append({"condition": cond_name, "split": split, "seed": seed, **m})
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
                "condition": cond_name, "split": split, "seed": seed,
                "asr": asr, "asr_conditional": asr_cond,
                "n": len(X_attack), "n_detected_pre_attack": det_before,
                "checkpoint": str(ckpt),
            })
            print(f"  [jsma] seed={seed} ASR={asr:.4f} cond={asr_cond:.4f}")

            w = feature_weights(X_attack, X_adv, reduced_mutable_idx, reduced_mutable_names)
            for r in w:
                weight_rows.append({"condition": cond_name, "split": split, "seed": seed, **r})

    return acc_rows, jsma_rows, weight_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-pair", action="store_true",
                     help="also run Part 3: {num_access_files, logged_in} "
                          "(no num_root) to test num_root's necessity")
    ap.add_argument("--skip-singles", action="store_true",
                     help="skip the 3 single-feature conditions (use when only "
                          "--extra-pair is wanted, e.g. a resumed/separate run)")
    ap.add_argument("--out-prefix", default="results/single_feature_ablation")
    args = ap.parse_args()

    from adversim.data.nslkdd import NSLKDDDataset
    ds_cache = {}
    for split in ["random", "official"]:
        ds = NSLKDDDataset(split=split)
        ds.load_and_preprocess()
        ds_cache[split] = ds

    conditions = [] if args.skip_singles else [(f"single_{f}", [f]) for f in SINGLE_FEATURES]
    if args.extra_pair:
        conditions.append(("nopair_num_access_files_logged_in",
                            ["num_access_files", "logged_in"]))

    all_acc, all_jsma, all_weights = [], [], []
    for cond_name, drop_features in conditions:
        a, j, w = run_condition(cond_name, drop_features, ds_cache)
        all_acc.extend(a)
        all_jsma.extend(j)
        all_weights.extend(w)

    acc_df = pd.DataFrame(all_acc)
    jsma_df = pd.DataFrame(all_jsma)
    weight_df = pd.DataFrame(all_weights)
    Path("results").mkdir(exist_ok=True)
    acc_df.to_csv(f"{args.out_prefix}_accuracy.csv", index=False)
    jsma_df.to_csv(f"{args.out_prefix}_jsma.csv", index=False)
    weight_df.to_csv(f"{args.out_prefix}_weights.csv", index=False)

    print("\n=== SUMMARY ===")
    for cond_name, _ in conditions:
        for split in ["random", "official"]:
            a = acc_df[(acc_df.condition == cond_name) & (acc_df.split == split)]
            j = jsma_df[(jsma_df.condition == cond_name) & (jsma_df.split == split)]
            print(f"\n{cond_name} / {split}: "
                  f"acc={a.accuracy.mean():.4f}+/-{a.accuracy.std():.4f}  "
                  f"jsma_raw={j.asr.mean()*100:.2f}%+/-{j.asr.std()*100:.2f}  "
                  f"jsma_cond={j.asr_conditional.mean()*100:.2f}%+/-{j.asr_conditional.std()*100:.2f}")

    print(f"\nWrote {args.out_prefix}_{{accuracy,jsma,weights}}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
