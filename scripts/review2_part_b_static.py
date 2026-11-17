"""Round-2 review, Part B: the pieces that need no target model.

B3 (prerequisite): establish whether NSL-KDD attack-family labels are
available in this repository, and reuse the committed mapping rather than
inventing one. The mapping lives in scripts/fix_accuracy.py
(ATTACK_CATEGORIES) and is imported here, not re-typed.

B4 (step 1): classify every processed NSL-KDD feature as binary,
integer-valued or continuous, from the TRAINING partition only, and record
the inverse-scaling constants needed to project an adversarial example back
onto valid values.

Trains nothing and attacks nothing. Writes to results/review2/.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "review2"
INT_TOL = 1e-9


def committed_attack_categories() -> dict[str, str]:
    """Import ATTACK_CATEGORIES from scripts/fix_accuracy.py WITHOUT executing
    the module (it runs a full training pipeline at import time). Parsed from
    the source text so the committed mapping is used verbatim."""
    import ast
    src = (ROOT / "scripts" / "fix_accuracy.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "ATTACK_CATEGORIES":
                    return ast.literal_eval(node.value)
    raise RuntimeError("ATTACK_CATEGORIES not found in scripts/fix_accuracy.py")


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from adversim.data.nslkdd import (COLUMN_NAMES, CATEGORICAL_COLS,
                                      MUTABLE_RAW_FEATURES, NSLKDDDataset)
    from adversim.constraints.tiers import justification_for

    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------- B3: label availability ----------------
    cats = committed_attack_categories()
    train = pd.read_csv(ROOT / "Datasets/archive/KDDTrain+.txt", header=None, names=COLUMN_NAMES)
    test = pd.read_csv(ROOT / "Datasets/archive/KDDTest+.txt", header=None, names=COLUMN_NAMES)

    rows = []
    for name, df in [("KDDTrain+", train), ("KDDTest+", test)]:
        attacks = df[df.label != "normal"]
        unmapped = sorted(set(attacks.label) - set(cats))
        fam = attacks.label.map(cats)
        for family in ["DoS", "Probe", "R2L", "U2R"]:
            n = int((fam == family).sum())
            rows.append({
                "partition": name, "family": family, "n_flows": n,
                "pct_of_attacks": round(100 * n / len(attacks), 4),
                "pct_of_partition": round(100 * n / len(df), 4),
                "n_distinct_attack_types": int(attacks[fam == family].label.nunique()),
                "attack_types": ";".join(sorted(attacks[fam == family].label.unique())),
            })
        rows.append({
            "partition": name, "family": "normal", "n_flows": int((df.label == "normal").sum()),
            "pct_of_attacks": np.nan,
            "pct_of_partition": round(100 * (df.label == "normal").sum() / len(df), 4),
            "n_distinct_attack_types": 0, "attack_types": "",
        })
        rows.append({
            "partition": name, "family": "UNMAPPED", "n_flows": int(fam.isna().sum()),
            "pct_of_attacks": round(100 * fam.isna().sum() / len(attacks), 4),
            "pct_of_partition": round(100 * fam.isna().sum() / len(df), 4),
            "n_distinct_attack_types": len(unmapped),
            "attack_types": ";".join(unmapped),
        })
    fam_df = pd.DataFrame(rows)
    fam_df.to_csv(OUT / "b3_family_label_availability.csv", index=False)
    print(f"B3  wrote b3_family_label_availability.csv ({len(fam_df)} rows)")
    tot_unmapped = int(fam_df[fam_df.family == "UNMAPPED"].n_flows.sum())
    print(f"B3  attack flows with no family under the committed mapping: {tot_unmapped}")

    # ---------------- B4 step 1: feature domains ----------------
    ds = NSLKDDDataset(split="random")
    ds.load_and_preprocess()
    feature_names = ds.feature_names

    # Rebuild the scaler by replaying the loader's own random-split code path
    # (adversim/data/nslkdd.py::_preprocess_random). load_and_preprocess() may
    # have restored cached arrays without refitting, so the fitted scaler is
    # reconstructed here and then VERIFIED against the cached X_test.
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.model_selection import train_test_split

    raw = train.drop(columns=["difficulty", "label"])
    y_all = (train["label"] != "normal").astype(np.int32).values
    raw_enc = pd.get_dummies(raw, columns=CATEGORICAL_COLS, dtype=np.float32)
    assert list(raw_enc.columns) == feature_names, "feature order drift"

    X_tr_raw, X_te_raw, _, _ = train_test_split(
        raw_enc.values, y_all, test_size=0.2, random_state=42, stratify=y_all)
    scaler = MinMaxScaler().fit(X_tr_raw)
    check = scaler.transform(X_te_raw).astype(np.float32)
    assert np.allclose(check, ds.X_test, atol=1e-6), (
        "reconstructed scaler does not reproduce the cached X_test")
    print("B4  scaler reconstruction verified against cached X_test: exact")

    scaler_min = scaler.data_min_
    scaler_max = scaler.data_max_

    drows = []
    for i, name in enumerate(feature_names):
        col = raw_enc[name].values.astype(np.float64)
        uniq = np.unique(col)
        all_int = bool(np.all(np.abs(col - np.round(col)) < INT_TOL))
        is_binary = bool(set(np.unique(np.round(col[np.abs(col - np.round(col)) < INT_TOL]))).issubset({0.0, 1.0})
                         and all_int and len(uniq) <= 2)
        if is_binary:
            domain = "binary"
        elif all_int:
            domain = "integer"
        else:
            domain = "continuous"
        tier, _ = justification_for(name)
        span = float(scaler_max[i] - scaler_min[i])
        drows.append({
            "feature": name, "index": i, "domain": domain, "tier": tier,
            "is_mutable_tier1": name in MUTABLE_RAW_FEATURES,
            "is_onehot": any(name.startswith(p + "_") for p in CATEGORICAL_COLS),
            "n_distinct_train_values": int(len(uniq)),
            "raw_min": float(col.min()), "raw_max": float(col.max()),
            "scaler_data_min": float(scaler_min[i]), "scaler_data_max": float(scaler_max[i]),
            "scaler_span": span,
            "scaled_step_per_unit": (1.0 / span) if span > 0 else np.nan,
            "degenerate_constant": bool(span == 0.0),
        })
    dom = pd.DataFrame(drows)
    dom.to_csv(OUT / "b4_feature_domains.csv", index=False)
    print(f"B4  wrote b4_feature_domains.csv ({len(dom)} features)")

    summ = (dom.groupby(["domain", "tier"]).size().rename("n_features").reset_index())
    summ.to_csv(OUT / "b4_feature_domain_summary.csv", index=False)
    print("\nB4  domain x tier counts:")
    print(summ.to_string(index=False))
    print("\nB4  Tier 1 (the attack surface) by domain:")
    t1 = dom[dom.is_mutable_tier1]
    for _, r in t1.iterrows():
        print(f"      {r.feature:20s} {r.domain:11s} distinct={r.n_distinct_train_values:6d} "
              f"span={r.scaler_span:12.1f} scaled_step_per_unit={r.scaled_step_per_unit:.3e}")
    print(f"\nB4  degenerate (constant) features: "
          f"{dom[dom.degenerate_constant].feature.tolist()}")

    # ---------------- B4 step 1b: realisability headroom ----------------
    # Model-free. For each Tier-1 feature, how many RAW units does the
    # epsilon = 0.1 L-infinity budget buy, and what is the smallest scaled
    # move that survives rounding to the nearest valid value (half a unit)?
    EPS = 0.1
    JSMA_THETA = 0.1
    hrows = []
    for _, r in dom[dom.is_mutable_tier1].iterrows():
        span = r.scaler_span
        if span == 0:
            units_per_eps = np.nan
            half_unit_scaled = np.nan
        else:
            units_per_eps = EPS * span
            half_unit_scaled = 0.5 / span
        hrows.append({
            "feature": r.feature, "domain": r.domain, "raw_span": span,
            "raw_units_per_eps_0.1": units_per_eps,
            "raw_units_per_jsma_theta_0.1": JSMA_THETA * span if span else np.nan,
            "scaled_move_worth_half_a_unit": half_unit_scaled,
            "eps_0.1_rounds_to_zero": bool(span > 0 and EPS < half_unit_scaled),
            "binary_snap_required": r.domain == "binary",
            "note": ("binary: only 0 or 1 is valid, so any intermediate scaled value "
                     "is off-domain and snapping can erase or double the perturbation"
                     if r.domain == "binary" else
                     "integer: the perturbation must round to a whole number of units"),
        })
    head = pd.DataFrame(hrows)
    head.to_csv(OUT / "b4_realisability_headroom.csv", index=False)
    print(f"\nB4  wrote b4_realisability_headroom.csv ({len(head)} Tier-1 features)")
    print(head[["feature", "domain", "raw_units_per_eps_0.1",
                "scaled_move_worth_half_a_unit", "eps_0.1_rounds_to_zero"]]
          .to_string(index=False))
    n_round_zero = int(head["eps_0.1_rounds_to_zero"].sum())
    print(f"\nB4  Tier-1 features where the whole eps=0.1 budget still rounds away "
          f"to no change at all: {n_round_zero}")

    # ---------------- B4 step 1c: per-attack reachability ----------------
    # Uses the COMMITTED mean L-infinity per attack. This is an aggregate, so
    # it is indicative of the typical adversarial example, not a per-sample
    # count; the per-sample version needs the adversarial arrays themselves.
    suite = pd.read_csv(ROOT / "results" / "asr_seeds_mlp_random.csv")
    linf = suite.groupby("attack").linf.mean()
    reach_rows = []
    for attack, li in linf.items():
        if attack == "no_attack":
            continue
        reachable, blocked_f = [], []
        for _, r in head.iterrows():
            if np.isnan(r["scaled_move_worth_half_a_unit"]):
                continue
            (reachable if li >= r["scaled_move_worth_half_a_unit"] else blocked_f).append(r.feature)
        reach_rows.append({
            "attack": attack, "mean_linf_scaled": round(float(li), 6),
            "n_tier1_reachable": len(reachable),
            "n_tier1_unreachable": len(blocked_f),
            "reachable_features": ";".join(reachable),
            "unreachable_features": ";".join(blocked_f),
            "source": "results/asr_seeds_mlp_random.csv (mean linf) + b4_feature_domains.csv",
        })
    reach = pd.DataFrame(reach_rows).sort_values("mean_linf_scaled")
    reach.to_csv(OUT / "b4_attack_reachability.csv", index=False)
    print(f"\nB4  wrote b4_attack_reachability.csv ({len(reach)} attacks)")
    print(reach[["attack", "mean_linf_scaled", "n_tier1_reachable",
                 "n_tier1_unreachable"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
