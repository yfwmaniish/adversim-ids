"""Round-2 review, Part A: statistics from already-committed results.

Reads only `results/*.csv` that are already in the repository. Retrains
nothing, regenerates no attack, and overwrites no existing results file.
Every output goes to `results/review2/`.

Outputs
-------
review2/test_inventory.csv            A1: every statistical comparison in the paper
review2/multiplicity_correction.csv   A2: Holm-Bonferroni + Benjamini-Hochberg
review2/wilson_per_cell_asr.csv       A3: Wilson 95% CI per measured cell
review2/nested_arm_intervals.csv      A3: bootstrap + t intervals, nested arm
review2/nested_arm_rho_bootstrap.csv  A3: Spearman rho bootstrap over subset seeds
review2/hardening_reduction_ci.csv    A3: bootstrap ratio intervals for reductions
review2/target_model_spread.csv       A3: n=3 range and max/min only
review2/effect_sizes.csv              A4: Cliff's delta and Cohen's d / Hedges' g

Seeds: the bootstrap RNG is pinned at BOOTSTRAP_SEED. No target model is
trained here, so no target-model seed and no attack seed are involved; the
only seed dimension present in the inputs is the subset-draw seed (ratio
sweep) and the ablated-model training seed (hardening studies), and those
are kept distinct in every table below.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, t as student_t, ttest_ind

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "review2"

BOOTSTRAP_SEED = 20261117
N_BOOT = 10_000
ALPHA = 0.05

# The six Table VIII conditions, in the order the paper lists them.
TABLE8_CONDITIONS = {
    "num_root alone": ("single", "single_num_root"),
    "num_access_files alone": ("single", "single_num_access_files"),
    "logged_in alone": ("single", "single_logged_in"),
    "no num_root (naf+logged_in)": ("noroot", "nopair_num_access_files_logged_in"),
    "pair A (num_root+logged_in)": ("pair", "pair_A_num_root_logged_in"),
    "pair B (num_root+num_access_files)": ("pair", "pair_B_num_root_num_access_files"),
}
PROTOCOLS = ["random", "official"]


# --------------------------------------------------------------------------
# loaders
# --------------------------------------------------------------------------

def load_sources() -> dict:
    return {
        "ff": pd.read_csv(RES / "fullfeature_seedmatched_jsma.csv"),
        "single": pd.read_csv(RES / "single_feature_ablation_jsma.csv"),
        "noroot": pd.read_csv(RES / "noroot_pair_ablation_jsma.csv"),
        "pair": pd.read_csv(RES / "multimodel_hardening_jsma.csv"),
        "pair_acc": pd.read_csv(RES / "multimodel_hardening_accuracy.csv"),
        "base_acc": pd.read_csv(RES / "baselines_seeds.csv"),
        "nested": pd.read_csv(RES / "ratio_sweep_nested_clean.csv"),
        "mm_nested": pd.read_csv(RES / "multi_model_nested_sweep.csv"),
        "saliency": pd.read_csv(RES / "multimodel_saliency.csv"),
    }


def ablated_values(src: dict, kind: str, key: str, split: str, col: str) -> np.ndarray:
    """Per-seed values for one Table VIII condition, seeds in order."""
    if kind == "single":
        d = src["single"]
        sub = d[(d.condition == key) & (d.split == split)]
    elif kind == "noroot":
        d = src["noroot"]
        sub = d[(d.condition == key) & (d.split == split)]
    else:
        d = src["pair"]
        sub = d[(d.pair == key) & (d.split == split)]
    return sub.sort_values("seed")[col].values * (100.0 if col != "accuracy" else 1.0)


# --------------------------------------------------------------------------
# statistics helpers
# --------------------------------------------------------------------------

def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta of a relative to b. Positive => a tends to exceed b."""
    gt = sum(1 for x in a for y in b if x > y)
    lt = sum(1 for x in a for y in b if x < y)
    return (gt - lt) / (len(a) * len(b))


def cliffs_magnitude(d: float) -> str:
    ad = abs(d)
    if ad < 0.147:
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def cohens_d(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Cohen's d (pooled SD) of a minus b, and the Hedges' g bias correction."""
    na, nb = len(a), len(b)
    sp2 = (((na - 1) * a.var(ddof=1)) + ((nb - 1) * b.var(ddof=1))) / (na + nb - 2)
    sp = float(np.sqrt(sp2))
    d = float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")
    J = 1.0 - 3.0 / (4 * (na + nb) - 9)
    return d, d * J


def wilson(k: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    from scipy.stats import norm
    z = float(norm.ppf(1 - alpha / 2))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def holm(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (monotone-enforced)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """BH step-up q-values (monotone-enforced)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = m * p[idx] / (rank + 1)
        running = min(running, val)
        adj[idx] = min(1.0, running)
    return adj


def spearman_exact_p(x, y) -> tuple[float, float]:
    """Spearman rho with an EXACT two-sided permutation p-value for small n.

    scipy's asymptotic p-value returns exactly 0.0 when rho = +/-1, which is
    not a usable number to Holm-correct or to print in a paper. For n <= 8 the
    full permutation null is cheap, so compute it directly.
    """
    from itertools import permutations
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rho = float(spearmanr(x, y).statistic)
    n = len(x)
    if n > 8:
        return rho, float(spearmanr(x, y).pvalue)
    count = 0
    total = 0
    for perm in permutations(range(n)):
        r = spearmanr(x, y[list(perm)]).statistic
        total += 1
        if abs(r) >= abs(rho) - 1e-12:
            count += 1
    return rho, count / total


def t_interval(x: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    n = len(x)
    if n < 2:
        return (float("nan"), float("nan"))
    se = x.std(ddof=1) / np.sqrt(n)
    crit = float(student_t.ppf(1 - alpha / 2, n - 1))
    return (float(x.mean() - crit * se), float(x.mean() + crit * se))


def boot_mean_ci(x: np.ndarray, rng, n_boot: int = N_BOOT, alpha: float = ALPHA):
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), means


# --------------------------------------------------------------------------
# A1 + A4: inventory and effect sizes
# --------------------------------------------------------------------------

def build_table8(src: dict) -> pd.DataFrame:
    """Recompute every Table VIII comparison from per-seed values."""
    rows = []
    for split in PROTOCOLS:
        baseline = src["ff"][src["ff"].split == split].sort_values("seed")
        base = baseline.asr_conditional.values * 100
        for label, (kind, key) in TABLE8_CONDITIONS.items():
            abl = ablated_values(src, kind, key, split, "asr_conditional")
            t_stat, p_welch = ttest_ind(abl, base, equal_var=False)
            u_stat, p_mwu = mannwhitneyu(abl, base, alternative="two-sided")
            d, g = cohens_d(abl, base)
            delta = cliffs_delta(abl, base)
            rows.append({
                "comparison": label,
                "protocol": split,
                "metric": "JSMA conditional ASR (%)",
                "n_a": len(abl), "n_b": len(base),
                "mean_a": abl.mean(), "sd_a": abl.std(ddof=1),
                "mean_b": base.mean(), "sd_b": base.std(ddof=1),
                "reduction_b_over_a": (base.mean() / abl.mean()) if abl.mean() else np.inf,
                "welch_p": float(p_welch), "mwu_p": float(p_mwu),
                "cohens_d": d, "hedges_g": g,
                "cliffs_delta": delta, "cliffs_magnitude": cliffs_magnitude(delta),
                "source_a": {"single": "single_feature_ablation_jsma.csv",
                             "noroot": "noroot_pair_ablation_jsma.csv",
                             "pair": "multimodel_hardening_jsma.csv"}[kind],
                "source_b": "fullfeature_seedmatched_jsma.csv",
            })
    return pd.DataFrame(rows)


def build_accuracy_tests(src: dict) -> pd.DataFrame:
    """The paper asserts 'no accuracy cost' with no test. Run one."""
    rows = []
    base_all = src["base_acc"]
    base_mlp = base_all[(base_all.dataset == "nsl-kdd") & (base_all.model == "mlp")]
    for pair in ["pair_A_num_root_logged_in", "pair_B_num_root_num_access_files"]:
        for split in PROTOCOLS:
            base = base_mlp[base_mlp.split == split].sort_values("seed").accuracy.values
            d_ = src["pair_acc"]
            abl = d_[(d_.pair == pair) & (d_.split == split)].sort_values("seed").accuracy.values
            t_stat, p_welch = ttest_ind(abl, base, equal_var=False)
            u_stat, p_mwu = mannwhitneyu(abl, base, alternative="two-sided")
            d, g = cohens_d(abl, base)
            delta = cliffs_delta(abl, base)
            rows.append({
                "comparison": f"accuracy: {pair} vs full-feature",
                "protocol": split,
                "metric": "test accuracy",
                "n_a": len(abl), "n_b": len(base),
                "mean_a": abl.mean(), "sd_a": abl.std(ddof=1),
                "mean_b": base.mean(), "sd_b": base.std(ddof=1),
                "reduction_b_over_a": np.nan,
                "welch_p": float(p_welch), "mwu_p": float(p_mwu),
                "cohens_d": d, "hedges_g": g,
                "cliffs_delta": delta, "cliffs_magnitude": cliffs_magnitude(delta),
                "source_a": "multimodel_hardening_accuracy.csv",
                "source_b": "baselines_seeds.csv",
            })
    return pd.DataFrame(rows)


def build_spearman_rows(src: dict) -> pd.DataFrame:
    """Every Spearman correlation the paper reports."""
    rows = []

    # Mass vs reduction factor (SELECTION_CRITERION.md Part 2), n = 3 features.
    mass = {"num_root": 70.06, "logged_in": 17.19, "num_access_files": 12.01}
    single_red = {
        "random": {"num_root": 13.45, "num_access_files": 2.26, "logged_in": 0.46},
        "official": {"num_root": 6.25, "num_access_files": 0.96, "logged_in": 0.83},
    }
    for split in PROTOCOLS:
        feats = list(mass)
        rho, p = spearman_exact_p([mass[f] for f in feats], [single_red[split][f] for f in feats])
        rows.append({
            "comparison": "Spearman: JSMA perturbation mass vs single-feature reduction",
            "protocol": split, "test": "Spearman rho, exact permutation p (n=3 features)",
            "n_a": 3, "n_b": 3, "raw_p": float(p), "statistic": float(rho),
            "source": "SELECTION_CRITERION.md Part 2 / multimodel_saliency.csv",
        })

    # Nested-arm monotonicity, single model, raw ASR, sizes 4-48 (n = 7 sizes).
    nested = src["nested"]
    for attack in ["fgsm", "pgd", "jsma", "nes"]:
        g = nested[nested.attack == attack].groupby("size").asr.mean()
        rho, p = spearman_exact_p(g.index.values, g.values)
        rows.append({
            "comparison": f"Spearman: nested-arm monotonicity, {attack.upper()}, single model, sizes 4-48",
            "protocol": "random", "test": "Spearman rho, exact permutation p (n=7 mask sizes)",
            "n_a": 7, "n_b": 7, "raw_p": float(p), "statistic": float(rho),
            "source": "ratio_sweep_nested_clean.csv",
        })

    # Multi-model nested monotonicity, conditional ASR, two size ranges.
    mm = src["mm_nested"]
    for attack in ["fgsm", "pgd", "jsma", "nes"]:
        for model in sorted(mm.target_seed.unique()):
            for label, sizes in [("4-24", [4, 8, 12, 16, 24]), ("4-48", [4, 8, 12, 16, 24, 32, 48])]:
                sub = mm[(mm.attack == attack) & (mm.target_seed == model) & (mm["size"].isin(sizes))]
                g = sub.groupby("size").asr_conditional.mean()
                rho, p = spearman_exact_p(g.index.values, g.values)
                rows.append({
                    "comparison": (f"Spearman: nested-arm monotonicity, {attack.upper()}, "
                                   f"target model {model}, sizes {label}"),
                    "protocol": "random", "test": f"Spearman rho, exact permutation p (n={len(sizes)} mask sizes)",
                    "n_a": len(sizes), "n_b": len(sizes), "raw_p": float(p), "statistic": float(rho),
                    "source": "multi_model_nested_sweep.csv",
                })
    return pd.DataFrame(rows)


def build_descriptive_rows(src: dict) -> pd.DataFrame:
    """Claims made with no test attached. Inventoried as such, not invented."""
    rows = []
    mm = src["mm_nested"]
    for split, label in [("random", "size-16 nested, conditional ASR")]:
        vals = (mm[(mm.attack == "jsma") & (mm["size"] == 16)]
                .groupby("target_seed").asr_conditional.mean().values * 100)
        rows.append({
            "comparison": f"Target-model spread, JSMA {label} (14.87/26.51/40.82)",
            "protocol": split, "test": "none -- descriptive, n=3 target models",
            "n_a": len(vals), "n_b": 0, "raw_p": np.nan, "statistic": np.nan,
            "source": "multi_model_nested_sweep.csv",
        })
    for split in PROTOCOLS:
        rows.append({
            "comparison": "Per-model hardening reduction factors (single-run baseline / 5-seed ablated mean)",
            "protocol": split, "test": "none -- ratio of a single run to a 5-seed mean, no test performed",
            "n_a": 1, "n_b": 5, "raw_p": np.nan, "statistic": np.nan,
            "source": "HARDENING_MULTIMODEL.md / fullfeature_seedmatched_jsma.csv",
        })
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    src = load_sources()

    t8 = build_table8(src)
    acc = build_accuracy_tests(src)
    two_sample = pd.concat([t8, acc], ignore_index=True)

    # ---------------- A1: inventory ----------------
    inv_rows = []
    for _, r in two_sample.iterrows():
        for test_name, p in [("Welch two-sample t (unequal variance)", r.welch_p),
                             ("Mann-Whitney U (two-sided)", r.mwu_p)]:
            inv_rows.append({
                "comparison": r.comparison, "protocol": r.protocol,
                "n_a": int(r.n_a), "n_b": int(r.n_b),
                "test": test_name, "raw_p": p,
                "statistic": np.nan, "metric": r.metric,
                "source": f"{r.source_a} vs {r.source_b}",
            })
    sp = build_spearman_rows(src)
    for _, r in sp.iterrows():
        inv_rows.append({
            "comparison": r.comparison, "protocol": r.protocol,
            "n_a": int(r.n_a), "n_b": int(r.n_b), "test": r.test,
            "raw_p": r.raw_p, "statistic": r.statistic,
            "metric": "rank correlation", "source": r.source,
        })
    de = build_descriptive_rows(src)
    for _, r in de.iterrows():
        inv_rows.append({
            "comparison": r.comparison, "protocol": r.protocol,
            "n_a": int(r.n_a), "n_b": int(r.n_b), "test": r.test,
            "raw_p": r.raw_p, "statistic": r.statistic,
            "metric": "descriptive", "source": r.source,
        })
    inventory = pd.DataFrame(inv_rows)[
        ["comparison", "protocol", "n_a", "n_b", "test", "raw_p", "statistic", "metric", "source"]
    ]
    inventory.to_csv(OUT / "test_inventory.csv", index=False)
    print(f"A1  wrote test_inventory.csv  ({len(inventory)} comparisons)")

    # ---------------- A2: multiplicity ----------------
    corr_rows = []
    families = {
        "A: within protocol, Table VIII only": lambda d: [
            (f"{p}", d[(d.protocol == p) & (d.family_tag == "table8")]) for p in PROTOCOLS],
        "B: whole paper, Table VIII only": lambda d: [
            ("all", d[d.family_tag == "table8"])],
        "C: whole paper, Table VIII + accuracy nulls": lambda d: [
            ("all", d[d.family_tag.isin(["table8", "accuracy"])])],
    }
    two_sample = two_sample.copy()
    two_sample["family_tag"] = ["table8"] * len(t8) + ["accuracy"] * len(acc)

    for fam_name, selector in families.items():
        for sub_name, sub in selector(two_sample):
            for test_col, test_label in [("welch_p", "Welch t"), ("mwu_p", "Mann-Whitney U")]:
                p = sub[test_col].values
                h = holm(p)
                q = benjamini_hochberg(p)
                for i, (_, r) in enumerate(sub.reset_index(drop=True).iterrows()):
                    corr_rows.append({
                        "family": fam_name, "family_member_set": sub_name,
                        "family_size_m": len(sub), "test": test_label,
                        "comparison": r.comparison, "protocol": r.protocol,
                        "raw_p": p[i], "holm_p": h[i], "bh_q": q[i],
                        "raw_sig_05": bool(p[i] < ALPHA),
                        "holm_sig_05": bool(h[i] < ALPHA),
                        "bh_sig_05": bool(q[i] < ALPHA),
                        "status_change": ("survives" if (p[i] < ALPHA and h[i] < ALPHA)
                                          else "LOST under Holm" if p[i] < ALPHA
                                          else "was never significant"),
                    })
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(OUT / "multiplicity_correction.csv", index=False)
    n_lost = (corr.status_change == "LOST under Holm").sum()
    print(f"A2  wrote multiplicity_correction.csv  ({len(corr)} rows, {n_lost} entries lose significance)")

    # ---------------- A3a: Wilson per-cell ----------------
    wilson_rows = []

    def add_wilson(label, protocol, seed, asr, n, cond, n_det, source, target="mlp"):
        for metric, prop, trials in [("raw ASR", asr, n), ("conditional ASR", cond, n_det)]:
            if trials is None or (isinstance(trials, float) and np.isnan(trials)):
                continue
            if prop is None or (isinstance(prop, float) and np.isnan(prop)):
                continue
            trials = int(trials)
            k = int(round(prop * trials))
            lo, hi = wilson(k, trials)
            wilson_rows.append({
                "cell": label, "protocol": protocol, "target": target, "seed": seed,
                "metric": metric, "successes": k, "trials": trials,
                "point_pct": 100 * k / trials,
                "wilson_lo_pct": 100 * lo, "wilson_hi_pct": 100 * hi,
                "wilson_width_pp": 100 * (hi - lo), "source": source,
            })

    for _, r in src["ff"].iterrows():
        add_wilson("full-feature baseline (JSMA)", r.split, r.seed, r.asr, r.n,
                   r.asr_conditional, r.n_detected_pre_attack, "fullfeature_seedmatched_jsma.csv")
    for _, r in src["single"].iterrows():
        add_wilson(f"{r.condition} (JSMA)", r.split, r.seed, r.asr, r.n,
                   r.asr_conditional, r.n_detected_pre_attack, "single_feature_ablation_jsma.csv")
    for _, r in src["noroot"].iterrows():
        add_wilson(f"{r.condition} (JSMA)", r.split, r.seed, r.asr, r.n,
                   r.asr_conditional, r.n_detected_pre_attack, "noroot_pair_ablation_jsma.csv")
    for _, r in src["pair"].iterrows():
        add_wilson(f"{r.pair} (JSMA)", r.split, r.seed, r.asr, r.n,
                   r.asr_conditional, r.n_detected_pre_attack, "multimodel_hardening_jsma.csv")
    for fname, protocol, target in [
        ("asr_seeds_mlp_random.csv", "random", "mlp"),
        ("asr_seeds_mlp_official.csv", "official", "mlp"),
        ("asr_seeds_rf_parity_random.csv", "random", "rf"),
        ("asr_seeds_rf_parity_official.csv", "official", "rf"),
    ]:
        d = pd.read_csv(RES / fname)
        for _, r in d.iterrows():
            add_wilson(f"attack suite: {r.attack}", protocol, r.seed, r.asr, r.n,
                       r.get("asr_conditional", np.nan), r.get("n_detected_pre_attack", np.nan),
                       fname, target=target)
    # Pooled across the 5 seeds of each hardening condition: the sample-level
    # bound on the headline reduction factors. Pooling is legitimate here only
    # as a bound -- the 5 seeds are different models, so this answers "given
    # these 4,979 attacked flows, how precisely is the ablated rate pinned
    # down", not "how much does retraining move it".
    pooled_rows = []
    for label, frame, keycol in [
        ("full-feature baseline (JSMA)", src["ff"], None),
        (None, src["single"], "condition"),
        (None, src["noroot"], "condition"),
        (None, src["pair"], "pair"),
    ]:
        groups = ([(label, split, frame[frame.split == split]) for split in PROTOCOLS]
                  if keycol is None else
                  [(k, split, frame[(frame[keycol] == k) & (frame.split == split)])
                   for k in frame[keycol].unique() for split in PROTOCOLS])
        for name, split, sub in groups:
            if sub.empty:
                continue
            k = int(round((sub.asr_conditional * sub.n_detected_pre_attack).sum()))
            n_tot = int(sub.n_detected_pre_attack.sum())
            lo, hi = wilson(k, n_tot)
            pooled_rows.append({
                "cell": f"POOLED over 5 seeds: {name}", "protocol": split, "target": "mlp",
                "seed": "pooled", "metric": "conditional ASR", "successes": k,
                "trials": n_tot, "point_pct": 100 * k / n_tot,
                "wilson_lo_pct": 100 * lo, "wilson_hi_pct": 100 * hi,
                "wilson_width_pp": 100 * (hi - lo), "source": "pooled from per-seed CSVs",
            })
    wilson_rows.extend(pooled_rows)

    wil = pd.DataFrame(wilson_rows)
    wil.to_csv(OUT / "wilson_per_cell_asr.csv", index=False)
    print(f"A3  wrote wilson_per_cell_asr.csv  ({len(wil)} cells)")

    # ---------------- A3b: nested-arm intervals ----------------
    nested = src["nested"]
    nb_rows = []
    for attack in ["fgsm", "pgd", "jsma", "nes"]:
        for size in sorted(nested["size"].unique()):
            v = (nested[(nested.attack == attack) & (nested["size"] == size)]
                 .sort_values("seed").asr_conditional.values * 100)
            lo, hi, _ = boot_mean_ci(v, rng)
            tlo, thi = t_interval(v)
            nb_rows.append({
                "attack": attack.upper(), "mask_size": int(size), "n_subset_seeds": len(v),
                "mean_cond_asr_pct": v.mean(), "sd_pp": v.std(ddof=1),
                "boot_lo_pct": lo, "boot_hi_pct": hi, "boot_width_pp": hi - lo,
                "t_lo_pct": tlo, "t_hi_pct": thi, "t_width_pp": thi - tlo,
                "per_seed_pct": ";".join(f"{x:.4f}" for x in v),
                "source": "ratio_sweep_nested_clean.csv",
            })
    nbi = pd.DataFrame(nb_rows)
    nbi.to_csv(OUT / "nested_arm_intervals.csv", index=False)
    print(f"A3  wrote nested_arm_intervals.csv  ({len(nbi)} cells)")

    # ---------------- A3c: Spearman rho bootstrap over subset seeds ----------------
    rho_rows = []
    seeds = sorted(nested.seed.unique())
    sizes = sorted(nested["size"].unique())
    for attack in ["fgsm", "pgd", "jsma", "nes"]:
        piv = (nested[nested.attack == attack]
               .pivot_table(index="seed", columns="size", values="asr_conditional")
               .loc[seeds, sizes].values * 100)            # (5 seeds, 7 sizes)
        obs_rho, obs_p = spearman_exact_p(sizes, piv.mean(axis=0))
        idx = rng.integers(0, len(seeds), size=(N_BOOT, len(seeds)))
        rhos = np.empty(N_BOOT)
        for i in range(N_BOOT):
            rhos[i] = spearmanr(sizes, piv[idx[i]].mean(axis=0)).statistic
        lo, hi = np.percentile(rhos, [2.5, 97.5])
        rho_rows.append({
            "attack": attack.upper(), "observed_rho": float(obs_rho), "observed_p": float(obs_p),
            "boot_mean_rho": float(rhos.mean()), "boot_median_rho": float(np.median(rhos)),
            "boot_lo_rho": float(lo), "boot_hi_rho": float(hi),
            "boot_min_rho": float(rhos.min()),
            "share_rho_eq_1": float(np.mean(np.isclose(rhos, 1.0))),
            "share_rho_ge_0.9": float(np.mean(rhos >= 0.9)),
            "n_boot": N_BOOT, "resample_unit": "subset-draw seed (n=5)",
            "source": "ratio_sweep_nested_clean.csv",
        })
    rhod = pd.DataFrame(rho_rows)
    rhod.to_csv(OUT / "nested_arm_rho_bootstrap.csv", index=False)
    print(f"A3  wrote nested_arm_rho_bootstrap.csv  ({len(rhod)} attacks)")

    # ---------------- A3d: hardening reduction-factor intervals ----------------
    red_rows = []

    def boot_ratio(base: np.ndarray, abl: np.ndarray, label, protocol, kind, note):
        bi = rng.integers(0, len(base), size=(N_BOOT, len(base)))
        ai = rng.integers(0, len(abl), size=(N_BOOT, len(abl)))
        bm = base[bi].mean(axis=1)
        am = abl[ai].mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(am > 0, bm / am, np.inf)
        finite = np.isfinite(ratio)
        share_inf = float(1 - finite.mean())
        if finite.any():
            lo, hi = np.percentile(ratio[finite], [2.5, 97.5])
        else:
            lo = hi = np.inf
        red_rows.append({
            "comparison": label, "protocol": protocol, "kind": kind,
            "baseline_mean_pct": base.mean(), "baseline_n": len(base),
            "ablated_mean_pct": abl.mean(), "ablated_n": len(abl),
            "point_reduction_x": (base.mean() / abl.mean()) if abl.mean() else np.inf,
            "boot_lo_x": float(lo), "boot_hi_x": float(hi) if np.isfinite(hi) else np.inf,
            "share_resamples_infinite": share_inf,
            "n_boot": N_BOOT, "note": note,
        })

    ff = src["ff"]
    for split in PROTOCOLS:
        base = ff[ff.split == split].sort_values("seed").asr_conditional.values * 100
        for pair_key, pair_label in [
            ("pair_A_num_root_logged_in", "pair A (num_root+logged_in)"),
            ("pair_B_num_root_num_access_files", "pair B (num_root+num_access_files)"),
        ]:
            d_ = src["pair"]
            abl = d_[(d_.pair == pair_key) & (d_.split == split)].sort_values("seed").asr_conditional.values * 100
            boot_ratio(base, abl, pair_label, split, "5-seed baseline vs 5-seed ablated",
                       "model-0-equivalent group-level figure; baseline is the 5-seed aggregate, "
                       "not model 0's own checkpoint")

    # Per-model figures as the paper defines them: single-run numerator.
    mm = src["mm_nested"]
    own_pair = {0: "pair_A_num_root_logged_in", 1: "pair_A_num_root_logged_in",
                2: "pair_B_num_root_num_access_files"}
    cross_pair = {0: "pair_B_num_root_num_access_files", 1: "pair_B_num_root_num_access_files",
                  2: "pair_A_num_root_logged_in"}
    for split in PROTOCOLS:
        for model in [0, 1, 2]:
            b = ff[(ff.split == split) & (ff.seed == model)].asr_conditional.values * 100
            for role, pk in [("own", own_pair[model]), ("cross", cross_pair[model])]:
                d_ = src["pair"]
                abl = d_[(d_.pair == pk) & (d_.split == split)].sort_values("seed").asr_conditional.values * 100
                ai = rng.integers(0, len(abl), size=(N_BOOT, len(abl)))
                am = abl[ai].mean(axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(am > 0, b[0] / am, np.inf)
                finite = np.isfinite(ratio)
                lo, hi = (np.percentile(ratio[finite], [2.5, 97.5]) if finite.any() else (np.inf, np.inf))
                red_rows.append({
                    "comparison": f"model {model} {role}-pair ({pk})", "protocol": split,
                    "kind": "single-run baseline vs 5-seed ablated (as the paper defines it)",
                    "baseline_mean_pct": float(b[0]), "baseline_n": 1,
                    "ablated_mean_pct": abl.mean(), "ablated_n": len(abl),
                    "point_reduction_x": float(b[0] / abl.mean()) if abl.mean() else np.inf,
                    "boot_lo_x": float(lo), "boot_hi_x": float(hi) if np.isfinite(hi) else np.inf,
                    "share_resamples_infinite": float(1 - finite.mean()),
                    "n_boot": N_BOOT,
                    "note": ("numerator is a single run and carries no interval; the ablated mean is "
                             "SHARED across models -- only 2 physical retrains exist, so models 0/1 "
                             "own-pair and model 2 cross-pair are the same 5 ablated runs"),
                })
    red = pd.DataFrame(red_rows)
    red.to_csv(OUT / "hardening_reduction_ci.csv", index=False)
    print(f"A3  wrote hardening_reduction_ci.csv  ({len(red)} rows)")

    # ---------------- A3e: target-model spread ----------------
    spread_rows = []
    vals = (mm[(mm.attack == "jsma") & (mm["size"] == 16)]
            .groupby("target_seed").asr_conditional.mean() * 100)
    spread_rows.append({
        "quantity": "JSMA conditional ASR, nested size 16, 3 target models",
        "protocol": "random", "n": len(vals),
        "values_pct": ";".join(f"{v:.2f}" for v in vals.values),
        "min_pct": vals.min(), "max_pct": vals.max(),
        "range_pp": vals.max() - vals.min(), "max_over_min": vals.max() / vals.min(),
        "interval": "not reported -- n=3, no meaningful confidence interval",
        "source": "multi_model_nested_sweep.csv",
    })
    for split in PROTOCOLS:
        v = ff[ff.split == split].asr_conditional.values * 100
        spread_rows.append({
            "quantity": "JSMA conditional ASR, full-feature, 5 training seeds",
            "protocol": split, "n": len(v),
            "values_pct": ";".join(f"{x:.2f}" for x in v),
            "min_pct": v.min(), "max_pct": v.max(),
            "range_pp": v.max() - v.min(), "max_over_min": v.max() / v.min(),
            "interval": "see hardening_reduction_ci.csv; n=5",
            "source": "fullfeature_seedmatched_jsma.csv",
        })
    sprd = pd.DataFrame(spread_rows)
    sprd.to_csv(OUT / "target_model_spread.csv", index=False)
    print(f"A3  wrote target_model_spread.csv  ({len(sprd)} rows)")

    # ---------------- A4: effect sizes ----------------
    eff = two_sample[[
        "comparison", "protocol", "metric", "n_a", "n_b", "mean_a", "sd_a", "mean_b", "sd_b",
        "welch_p", "mwu_p", "cohens_d", "hedges_g", "cliffs_delta", "cliffs_magnitude",
        "source_a", "source_b",
    ]].copy()
    eff.to_csv(OUT / "effect_sizes.csv", index=False)
    print(f"A4  wrote effect_sizes.csv  ({len(eff)} comparisons)")

    # ---------------- committed-number discrepancies found while reading ----
    base_r = ff[ff.split == "random"].asr_conditional.mean() * 100
    abl_r = src["pair"][(src["pair"].pair == "pair_B_num_root_num_access_files")
                        & (src["pair"].split == "random")].asr_conditional.mean() * 100
    base_o = ff[ff.split == "official"].asr_conditional.mean() * 100
    abl_o = src["pair"][(src["pair"].pair == "pair_B_num_root_num_access_files")
                        & (src["pair"].split == "official")].asr_conditional.mean() * 100
    disc = pd.DataFrame([
        {"quantity": "pair B 5-seed-vs-5-seed reduction, random",
         "committed_value_1": 1084.5, "source_1": "results/SELECTION_CRITERION.md Part 4 table",
         "committed_value_2": 1080.06, "source_2": "results/paper_tables.md Table D / table_d_5seed_baseline_comparison.csv",
         "recomputed_exact": round(base_r / abl_r, 4),
         "cause": "SELECTION_CRITERION.md divides the ROUNDED means (21.69 / 0.02); Table D divides the unrounded means",
         "which_is_right": "1080.06x -- the unrounded computation"},
        {"quantity": "pair B 5-seed-vs-5-seed reduction, official",
         "committed_value_1": 32.6, "source_1": "results/SELECTION_CRITERION.md Part 4 table",
         "committed_value_2": 32.74, "source_2": "results/paper_tables.md Table D / table_d_5seed_baseline_comparison.csv",
         "recomputed_exact": round(base_o / abl_o, 4),
         "cause": "SELECTION_CRITERION.md divides the ROUNDED means (33.24 / 1.02); Table D divides the unrounded means",
         "which_is_right": "32.74x -- the unrounded computation"},
    ])
    disc.to_csv(OUT / "committed_number_discrepancies.csv", index=False)
    print(f"--  wrote committed_number_discrepancies.csv ({len(disc)} rows)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
