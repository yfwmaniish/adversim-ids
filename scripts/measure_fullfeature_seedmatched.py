"""Issue 2 -- seed-matched full-feature baseline.

Part 1's specificity comparison used a single-run full-feature baseline
(14.80%/14.87%, from results/asr_comparison.csv, itself a single
deterministic JSMA run against the canonical seed-0 checkpoint) against a
5-seed-retrained low-saliency-ablated model (8.66% +/- 4.69). That is not a
like-for-like comparison -- the ablated model's spread could be retraining
variance rather than an effect of the ablation, and a single-run baseline
cannot show whether the full-feature model has the same spread.

This script retrains the FULL-FEATURE MLP 5 times (seeds 0-4, the same
seeds used everywhere else in this project) and runs JSMA against each,
both protocols, so the comparison is seed-matched on both sides.

Retrains from scratch; does not modify any attack implementation or the
constraint mask.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_SAMPLES = 1000
SEEDS = list(range(5))


def set_all_seeds(s: int) -> None:
    import random
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def main() -> int:
    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.data.registry import model_path
    from adversim.models.mlp import MLPIDS
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.jsma import JSMAAttack
    from adversim.evaluation.metrics import attack_success_rate

    jsma_rows = []

    for split in ["random", "official"]:
        print(f"\n=== {split} split (full-feature, seed-matched) ===")
        ds = NSLKDDDataset(split=split)
        ds.load_and_preprocess()
        full_mask = ds.feature_mask

        X_test_full = ds.X_test
        y_test = ds.y_test
        X_all_full = X_test_full[y_test == 1]
        idx = np.random.RandomState(42).choice(
            len(X_all_full), min(N_SAMPLES, len(X_all_full)), replace=False)
        X_attack = X_all_full[idx].astype(np.float32)

        constraints = FeatureConstraints(mask=full_mask)

        for seed in SEEDS:
            set_all_seeds(seed)
            mlp = MLPIDS(n_features=ds.n_features)
            mlp.fit(ds.X_train, ds.y_train, seed=seed)

            ckpt = model_path("nsl-kdd", split, "mlp", seed=seed,
                              root="models/saved").with_name(
                f"mlp_nslkdd_{split}_fullfeature_seed{seed}.pt")
            mlp.save(ckpt)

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
            print(f"  [jsma] seed={seed} ASR={asr:.4f} cond={asr_cond:.4f}")

    jsma_df = pd.DataFrame(jsma_rows)
    Path("results").mkdir(exist_ok=True)
    jsma_df.to_csv("results/fullfeature_seedmatched_jsma.csv", index=False)

    print("\n=== SUMMARY: full-feature JSMA, seed-matched, both protocols ===")
    for split in ["random", "official"]:
        sub = jsma_df[jsma_df.split == split]
        print(f"\n{split}:")
        print(f"  raw:  {sub.asr.mean()*100:.2f}% +/- {sub.asr.std()*100:.2f}  "
              f"per-seed: {[round(v*100,1) for v in sub.asr]}")
        print(f"  cond: {sub.asr_conditional.mean()*100:.2f}% +/- {sub.asr_conditional.std()*100:.2f}  "
              f"per-seed: {[round(v*100,1) for v in sub.asr_conditional]}")

    print("\nWrote results/fullfeature_seedmatched_jsma.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
