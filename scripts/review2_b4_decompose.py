"""B4 supplementary: which half of the projection does the damage?

The main B4 result differs sharply between protocols: JSMA retains 68.8% of its
conditional ASR after projection on the random split but 97.3% on KDDTest+.
The obvious reviewer question is why, and the obvious hypothesis is that
snapping a BINARY feature to 0/1 is a decisive change while rounding an INTEGER
feature whose raw span is in the hundreds of thousands is a rounding error.

This separates the two by projecting only one domain at a time. It reuses
project() from scripts/review2_b4_projection.py unchanged; the domain selection
is done by relabelling the domains the pass should ignore as "continuous",
which project() leaves alone.

Deterministic attacks only (FGSM, PGD, JSMA), so no attack seed is involved.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review2_common import (  # noqa: E402
    N_SAMPLES, attack_sample, conditional_asr, fitted_scaler, load_fullfeature,
    quiet, write_csv,
)
from scripts.review2_b4_projection import project  # noqa: E402

TARGET_MODEL_SEED = 0


def main() -> int:
    import torch
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)

    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.gym_env.constraints import FeatureConstraints
    from adversim.attacks.fgsm import FGSMAttack
    from adversim.attacks.pgd import PGDAttack
    from adversim.attacks.jsma import JSMAAttack

    rows = []
    for split in ["random", "official"]:
        ds = NSLKDDDataset(split=split)
        ds.load_and_preprocess()
        scaler = fitted_scaler(ds, split)
        dom_df = pd.read_csv(ROOT / "results/review2/b4_feature_domains.csv")
        assert list(dom_df.feature) == ds.feature_names
        domains = list(dom_df.domain)
        mask = ds.feature_mask
        X_attack = attack_sample(ds.X_test, ds.y_test, N_SAMPLES)
        cons = FeatureConstraints(mask=mask)
        model = load_fullfeature(split, TARGET_MODEL_SEED, ds.n_features)

        # "continuous" is ignored by project(), so relabelling suppresses a pass
        modes = {
            "binary only": ["continuous" if d == "integer" else d for d in domains],
            "integer only": ["continuous" if d == "binary" else d for d in domains],
            "both (main B4 result)": domains,
        }

        for name, mk in [("fgsm", lambda: FGSMAttack(model, cons, eps=0.1)),
                         ("pgd", lambda: PGDAttack(model, cons, eps=0.1,
                                                   eps_step=0.01, max_iter=100)),
                         ("jsma", lambda: JSMAAttack(model, cons, theta=0.1, gamma=1.0))]:
            with quiet():
                X_adv = mk().generate(X_attack)
            _, before, det = conditional_asr(model, X_attack, X_adv)
            n_bin_cells = int(((np.abs(X_adv - X_attack) > 1e-9) & mask[None, :]
                               & np.array([d == "binary" for d in domains])[None, :]).sum())
            for mode, dm in modes.items():
                X_proj, _, _ = project(X_adv, X_attack, scaler, dm, mask)
                _, after, _ = conditional_asr(model, X_attack, X_proj)
                rows.append({
                    "protocol": split, "attack": name, "projection": mode,
                    "n_detected_pre_attack": det,
                    "asr_cond_before": before, "asr_cond_after": after,
                    "cond_rel_retained": after / before if before else np.nan,
                    "pct_lost": 100 * (1 - after / before) if before else np.nan,
                    "binary_cells_moved": n_bin_cells,
                })
                print(f"  [{split}] {name:5s} {mode:22s} {100*before:6.2f}% -> "
                      f"{100*after:6.2f}%  retained {100*after/before:5.1f}%", flush=True)
            write_csv(rows, "b4_projection_decomposition.csv")

    write_csv(rows, "b4_projection_decomposition.csv")
    print("B4 decomposition done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
