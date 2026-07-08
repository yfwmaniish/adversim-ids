"""Assembles the transferability matrix from the
reused NSL-KDD shards and the fresh/reused CICIDS2017 shards, applying the
5% source-ASR floor before computing a transfer ratio (see
results/TRANSFERABILITY.md for the full writeup and rationale)."""
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLOOR = 0.05

# (dataset_label, source_files) -> list of csvs to concat for that source model
GROUPS = {
    ("nsl-kdd", "mlp"): ["asr_seeds_mlp_random.csv"],
    ("nsl-kdd", "rf"): ["asr_seeds_rf_parity_random.csv"],
    ("cicids2017", "mlp"): ["asr_seeds_cic_orig_mlp.csv", "asr_seeds_cic_orig_zoo.csv", "asr_seeds_cic_orig_mlp_rl.csv"],
    ("cicids2017", "rf"): ["asr_seeds_cic_orig_rf.csv", "asr_seeds_cic_orig_zoo.csv", "asr_seeds_cic_orig_rf_rl.csv"],
    ("cicids2017-corrected", "mlp"): ["asr_seeds_cic_corr_mlp.csv", "asr_seeds_cic_corr_zoo.csv", "asr_seeds_cic_corr_mlp_rl.csv"],
    ("cicids2017-corrected", "rf"): ["asr_seeds_cic_corr_rf.csv", "asr_seeds_cic_corr_zoo.csv", "asr_seeds_cic_corr_rf_rl.csv"],
}

rows = []
for (dataset, source), files in GROUPS.items():
    dfs = []
    for f in files:
        d = pd.read_csv(ROOT / "results" / f, converters={"attack": str, "seed": str})
        # for zoo files, filter to this source's target only
        d = d[d.target == source]
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df = df[df.status == "ok"] if "status" in df.columns else df
    for attack in sorted(df.attack.unique()):
        if attack == "no_attack":
            continue
        sub = df[df.attack == attack]
        n_seeds = len(sub)
        source_asr_mean = sub.asr.mean()
        source_asr_sd = sub.asr.std() if n_seeds > 1 else 0.0
        target_asr_mean = sub.transfer_asr.mean()
        target_asr_sd = sub.transfer_asr.std() if n_seeds > 1 else 0.0
        transfer_to = sub.transfer_to.iloc[0] if len(sub) else ""
        ratio = (target_asr_mean / source_asr_mean) if source_asr_mean > FLOOR else None
        rows.append({
            "dataset": dataset, "source": source, "target": transfer_to, "attack": attack,
            "n_seeds": n_seeds,
            "source_asr_mean": round(source_asr_mean*100, 2), "source_asr_sd": round(source_asr_sd*100, 2),
            "target_asr_mean": round(target_asr_mean*100, 2), "target_asr_sd": round(target_asr_sd*100, 2),
            "transfer_ratio": round(ratio*100, 1) if ratio is not None else None,
            "per_seed_source": ";".join(str(round(v*100,2)) for v in sub.asr),
            "per_seed_target": ";".join(str(round(v*100,2)) for v in sub.transfer_asr),
        })

out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "transferability_matrix.csv", index=False)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print(out.to_string())
