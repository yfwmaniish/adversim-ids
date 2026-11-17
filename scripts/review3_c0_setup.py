"""Round 3, C0: verify the CICIDS tier assignment against the live schema and
build the preprocessing cache.

Runs before any measurement. It does three things and persists all of them:

1. Loads the corrected CICIDS2017 release through the committed loader
   (stratified 80/20, random_state=42, MinMaxScaler fitted on train only), which
   also writes the preprocessing cache every later part reuses.
2. Checks the recorded paper-2 tier assignment against the loader's own
   processed feature names and writes the full 82-row assignment to CSV. Nothing
   is reclassified here; tier_pools_cicids() raises on any mismatch.
3. Records the raw attack-class distribution, so C3 knows in advance which
   classes have fewer than 100 flows and must be flagged.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results/review3"


def write_csv(rows, name: str) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / name, index=False)
    print(f"  wrote results/review3/{name} ({len(df)} rows)", flush=True)
    return df


def main() -> int:
    import torch
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 6)

    from adversim.data.cicids2017_corrected import CICIDS2017CorrectedDataset
    from adversim.constraints.tiers_cicids import (
        justification_for, tier_pools_cicids,
    )

    t0 = time.time()
    ds = CICIDS2017CorrectedDataset()
    ds.load_and_preprocess()
    print(f"[C0] loaded in {time.time()-t0:.0f}s", flush=True)
    print(f"[C0] X_train {ds.X_train.shape}  X_test {ds.X_test.shape}  "
          f"n_features {ds.n_features}  n_mutable {ds.n_mutable}", flush=True)

    # ---- authoritative tier check against the loader's feature names ----
    pools = tier_pools_cicids(ds.feature_names)
    print(f"[C0] tier pools verified: Tier1={len(pools[1])} Tier2={len(pools[2])} "
          f"Tier3={len(pools[3])} total={sum(len(v) for v in pools.values())}",
          flush=True)

    mutable = set(ds.mutable_feature_names)
    rows = []
    for i, name in enumerate(ds.feature_names):
        tier, why = justification_for(name)
        rows.append({
            "index": i, "feature": name, "tier": tier,
            "in_loader_mutable_mask": name in mutable,
            "justification": why,
        })
    assign = write_csv(rows, "c0_cicids_tier_assignment.csv")

    # Tier 1 must be exactly the loader's mutable mask, or the sweep's low end
    # is not the paper's unmodified constraint mask.
    t1 = set(assign[assign.tier == 1].feature)
    assert t1 == mutable, (
        f"Tier 1 is not identical to the loader's mutable mask: "
        f"only in Tier 1 {sorted(t1 - mutable)}, only in mask {sorted(mutable - t1)}"
    )
    print("[C0] Tier 1 is identical to the loader's mutable mask", flush=True)

    write_csv([{
        "dataset": "cicids2017-corrected", "split": "stratified 80/20",
        "random_state": 42,
        "train_rows": int(ds.X_train.shape[0]), "test_rows": int(ds.X_test.shape[0]),
        "n_features": int(ds.n_features), "n_mutable": int(ds.n_mutable),
        "train_attack_ratio": float(ds.y_train.mean()),
        "test_attack_ratio": float(ds.y_test.mean()),
        "n_tier1": len(pools[1]), "n_tier2": len(pools[2]), "n_tier3": len(pools[3]),
        "load_secs": round(time.time() - t0, 1),
    }], "c0_cicids_shape.csv")

    # ---- raw attack-class distribution, for C3's per-class recall ----
    csvs = sorted((ROOT / "Datasets/cicids2017_improved").rglob("*.csv"))
    counts: dict[str, int] = {}
    for c in csvs:
        for chunk in pd.read_csv(c, usecols=lambda col: col in ("Label", "label"),
                                 chunksize=400_000):
            col = "Label" if "Label" in chunk.columns else "label"
            for k, v in chunk[col].value_counts().items():
                counts[str(k)] = counts.get(str(k), 0) + int(v)
    total = sum(counts.values())
    crows = [{
        "label": k, "n_flows": v, "pct_of_all": 100 * v / total,
        "expected_test_flows_at_20pct": round(0.2 * v),
        "under_100_test_flows": round(0.2 * v) < 100,
    } for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]
    cls = write_csv(crows, "c0_cicids_class_distribution.csv")
    print(f"[C0] {len(cls)} distinct labels over {total} flows", flush=True)
    print(cls.to_string(index=False), flush=True)
    thin = cls[cls.under_100_test_flows]
    print(f"\n[C0] classes expected to have under 100 test flows: "
          f"{list(thin.label) or 'none'}", flush=True)
    print("C0 done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
