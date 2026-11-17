"""Renders results/review2/EXPERIMENTS.md (Part B) and SUMMARY.md.

Numbers in the tables are read from CSVs written by
scripts/review2_part_b_static.py and scripts/review2_part_a_stats.py, plus the
reproduction-gate CSV results/review2/ENVCHECK_fullfeature_seedmatched_jsma.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "review2"


def f(x, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    if isinstance(x, float) and np.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


def main() -> int:
    fam = pd.read_csv(OUT / "b3_family_label_availability.csv")
    dom = pd.read_csv(OUT / "b4_feature_domains.csv")
    head = pd.read_csv(OUT / "b4_realisability_headroom.csv")
    reach = pd.read_csv(OUT / "b4_attack_reachability.csv")
    envc = pd.read_csv(OUT / "ENVCHECK_fullfeature_seedmatched_jsma.csv")
    comm = pd.read_csv(RES / "fullfeature_seedmatched_jsma.csv")

    L: list[str] = []
    A = L.append

    A("# Round-2 review, Part B: small new experiments")
    A("")
    A("## Status of each task")
    A("")
    A("| Task | Status | Why |")
    A("|---|---|---|")
    A("| B1 held-out selection split | **blocked, not started** | needs target-model retraining; see the blocker below |")
    A("| B2 non-content-feature hardening | **blocked, not started** | needs target-model retraining |")
    A("| B3 per-family recall | **prerequisite answered, measurement blocked** | the labels and the mapping are both in the repo, so this is not a data problem; the measurement needs retraining |")
    A("| B4 realisability projection | **step 1 delivered, steps 2 and 3 blocked** | the feature-domain classification needs only the dataset; projecting adversarial examples needs the models |")
    A("| B5 matched-comparison table | **not started** | gated on your go-ahead for the PPO cost, and on the same blocker |")
    A("| B6 tree-vote geometry | **not started** | optional, and gated on B1 to B5 |")
    A("")

    # ---------------- blocker ----------------
    A("## The blocker: this machine does not reproduce the committed target models")
    A("")
    A("Nothing in Part B can be compared to a committed number until this is resolved, so")
    A("per the ground rule I stopped rather than producing numbers against a different")
    A("model population.")
    A("")
    A("### What was set up")
    A("")
    A("The repository ships no datasets, no checkpoints and no per-sample arrays:")
    A("`data/processed/`, `Datasets/`, `models/saved/` and `results/per_sample*/` are all")
    A("in `.gitignore`. NSL-KDD was fetched with the repository's own")
    A("`scripts/fetch_datasets.py`, and a virtual environment was built with the exact")
    A("versions `pyproject.toml` pins (torch 2.13.0, numpy 2.4.6, pandas 3.0.5,")
    A("scikit-learn 1.9.0, adversarial-robustness-toolbox 1.20.1).")
    A("")
    A("### The data is bit-identical, the model is not")
    A("")
    A("Preprocessing reproduces `results/diagnostics/preprocessing_nslkdd_random.json`")
    A("exactly: 100,778 train rows, 25,195 test rows, 122 features, train attack ratio")
    A("0.465419, test attack ratio 0.46541, and the single out-of-range scaled value with")
    A("`test_max` 1.25. The MinMaxScaler was also reconstructed from the loader's own code")
    A("path and verified to reproduce the cached `X_test` array exactly. So the input to")
    A("training is correct.")
    A("")
    A("Retraining the model-0 full-feature MLP (NSL-KDD random, seed 0) with the")
    A("repository's own procedure gives a different model:")
    A("")
    A("| Quantity | Committed | Rerun here |")
    A("|---|--:|--:|")
    c0 = comm[(comm.split == "random") & (comm.seed == 0)].iloc[0]
    r0 = envc[(envc.split == "random") & (envc.seed == 0)].iloc[0]
    A(f"| test accuracy | 0.995317 | {f(r0.test_accuracy,6)} |")
    A(f"| flows detected pre-attack (of 1,000) | {int(c0.n_detected_pre_attack)} | {int(r0.n_detected_pre_attack)} |")
    A(f"| JSMA raw ASR | {f(100*c0.asr,2)}% | {f(100*r0.asr,2)}% |")
    A(f"| JSMA conditional ASR | {f(100*c0.asr_conditional,2)}% | {f(100*r0.asr_conditional,2)}% |")
    A("")
    A("### What was ruled out")
    A("")
    A("| Hypothesis | Test | Result |")
    A("|---|---|---|")
    A("| Nondeterministic training | trained seed 0 twice | bit-identical, same first-layer weight sum to 8 decimals |")
    A("| torch version drift | torch 2.12.0+cpu and the pinned 2.13.0+cpu | identical loss curve, identical early stop at epoch 30, identical 990 detected |")
    A("| CPU thread-count reduction order | `torch.set_num_threads` at 1, 2, 4, 8, 12 | identical in all five |")
    A("| Wrong dataset bytes | preprocessing diagnostics and scaler reconstruction | exact match to the committed diagnostics |")
    A("")
    A("Training here is perfectly deterministic and lands on a different point in weight")
    A("space than the committed checkpoints. The remaining explanation is the BLAS backend")
    A("and platform the committed checkpoints were trained on, which changes float")
    A("accumulation order inside the matmul and compounds over 30 epochs. That is not")
    A("something a version pin fixes.")
    A("")
    A("### How far off is it")
    A("")
    A("The per-seed values do not match, but the population does:")
    A("")
    A("| Protocol | Source | Per-seed conditional ASR % | Mean | SD |")
    A("|---|---|---|--:|--:|")
    for split in ["random", "official"]:
        cv = comm[comm.split == split].sort_values("seed").asr_conditional.values * 100
        rv = envc[envc.split == split].sort_values("seed").asr_conditional.values * 100
        A(f"| {split} | committed | {', '.join(f'{x:.2f}' for x in cv)} | {f(cv.mean())} | {f(cv.std(ddof=1))} |")
        A(f"| {split} | rerun here | {', '.join(f'{x:.2f}' for x in rv)} | {f(rv.mean())} | {f(rv.std(ddof=1))} |")
    A("")
    A("Source: `results/review2/ENVCHECK_fullfeature_seedmatched_jsma.csv` against")
    A("`results/fullfeature_seedmatched_jsma.csv`.")
    A("")
    A("**Reading note:** the group means agree to within about 1 to 2 percentage points, so")
    A("the paper's population-level claims are unaffected, but no individual checkpoint")
    A("reproduces and the rerun spread is roughly half the committed spread on both")
    A("protocols, which means a rerun here is not a like-for-like substitute for the")
    A("committed per-model figures.")
    A("")
    A("**This independently corroborates a caveat the paper already makes.**")
    A("`results/SELECTION_CRITERION.md` Part 4 says a given model's reduction factor should")
    A("be read as accurate to roughly a factor of two. The present finding is stronger:")
    A("model 0's 14.87% is not a reproducible property of seed 0 at all, it is one draw")
    A("that depends on the machine. Quoting 14.87 / 26.51 / 40.82 as though they identify")
    A("three specific models overstates what a reader can reproduce.")
    A("")

    # ---------------- B3 ----------------
    A("## B3 prerequisite: the attack-family labels are available")
    A("")
    A("Source CSV: `results/review2/b3_family_label_availability.csv`.")
    A("")
    A("You asked me to say what is missing rather than guess a mapping. Nothing is missing,")
    A("and no mapping had to be guessed:")
    A("")
    A("- The attack-type string is present in the raw files, in the `label` column of")
    A("  `KDDTrain+.txt` and `KDDTest+.txt`. The loader keeps only the binary")
    A("  normal-versus-attack label (`adversim/data/nslkdd.py::_split_labels` drops the")
    A("  column), which is why it is not visible downstream, but it is in the data.")
    A("- The DoS / Probe / R2L / U2R mapping is already committed, as `ATTACK_CATEGORIES`")
    A("  in `scripts/fix_accuracy.py`. It is imported from there, not retyped.")
    A("- That committed mapping covers every attack type in both partitions with zero")
    A("  unmapped flows, including the 17 attack types that appear only in KDDTest+.")
    A("")
    A("| Partition | Family | Flows | % of attacks | Distinct attack types |")
    A("|---|---|--:|--:|--:|")
    for _, r in fam.iterrows():
        pct = "n/a" if np.isnan(r.pct_of_attacks) else f(r.pct_of_attacks, 2)
        A(f"| {r.partition} | {r.family} | {int(r.n_flows)} | {pct} | {int(r.n_distinct_attack_types)} |")
    A("")
    A("**Reading note:** U2R is the reason this measurement is worth doing and also the")
    A("reason it will be imprecise, because KDDTest+ holds only "
      f"{int(fam[(fam.partition=='KDDTest+') & (fam.family=='U2R')].n_flows.iloc[0])} U2R flows "
      f"against {int(fam[(fam.partition=='KDDTest+') & (fam.family=='DoS')].n_flows.iloc[0])} DoS flows, "
      "so a per-family recall interval for U2R will be very wide whatever the result.")
    A("")
    A("The measurement itself, recall per family for the baseline and ablated models across")
    A("three models by five seeds, still needs the retraining decision.")
    A("")

    # ---------------- B4 ----------------
    A("## B4 step 1: every NSL-KDD feature classified by domain")
    A("")
    A("Source CSVs: `results/review2/b4_feature_domains.csv` (all 122 features),")
    A("`b4_feature_domain_summary.csv`, `b4_realisability_headroom.csv`,")
    A("`b4_attack_reachability.csv`. Classification is from the training partition only.")
    A("")
    summ = dom.groupby(["domain", "tier"]).size().rename("n").reset_index()
    A("| Domain | Tier 1 | Tier 2 | Tier 3 | Total |")
    A("|---|--:|--:|--:|--:|")
    for d in ["binary", "integer", "continuous"]:
        cells = [int(summ[(summ.domain == d) & (summ.tier == t)].n.sum()) for t in (1, 2, 3)]
        A(f"| {d} | {cells[0]} | {cells[1]} | {cells[2]} | {sum(cells)} |")
    A(f"| **total** | {int((dom.tier==1).sum())} | {int((dom.tier==2).sum())} | "
      f"{int((dom.tier==3).sum())} | {len(dom)} |")
    A("")
    A("**Reading note, and the headline of this section:** every one of the 16 Tier-1")
    A("mutable features is binary or integer-valued and not one of them is continuous, so")
    A("*every* adversarial example this project produces is off-domain on every feature it")
    A("moves by a non-integral amount, before any traffic-level realisability argument is")
    A("even reached.")
    A("")
    A("### Realisability headroom per Tier-1 feature")
    A("")
    A("`scaled_move_worth_half_a_unit` is the smallest perturbation in scaled space that")
    A("still rounds to a change of at least one raw unit. Below it, projection erases the")
    A("perturbation entirely.")
    A("")
    A("| Feature | Domain | Raw units bought by eps = 0.1 | Scaled move worth half a unit | eps = 0.1 rounds to zero |")
    A("|---|---|--:|--:|:-:|")
    for _, r in head.iterrows():
        A(f"| {r.feature} | {r.domain} | {f(r['raw_units_per_eps_0.1'],1)} | "
          f"{r['scaled_move_worth_half_a_unit']:.3e} | "
          f"{'**yes**' if r['eps_0.1_rounds_to_zero'] else 'no'} |")
    A("")
    nz = int(head["eps_0.1_rounds_to_zero"].sum())
    A(f"**Reading note:** for {nz} of the 16 Tier-1 features the entire eps = 0.1")
    A("L-infinity budget buys less than half a raw unit, so an attack bounded by that")
    A("budget cannot produce a valid change in them at all; at the other extreme the same")
    A("budget buys 747 units of `num_root` and 138 million bytes of `src_bytes`, because")
    A("the MinMaxScaler span is set by extreme outliers in KDDTrain+.")
    A("")
    A("### Which Tier-1 features each attack can actually reach")
    A("")
    A("Using the committed mean L-infinity per attack from")
    A("`results/asr_seeds_mlp_random.csv`. This is an aggregate over the 1,000 attacked")
    A("flows, so it describes the typical adversarial example rather than giving a")
    A("per-sample count; the per-sample version is part of the blocked work.")
    A("")
    A("| Attack | Mean L-inf (scaled) | Tier-1 features reachable | Unreachable |")
    A("|---|--:|--:|--:|")
    for _, r in reach.iterrows():
        A(f"| {r.attack} | {f(r.mean_linf_scaled,4)} | {int(r.n_tier1_reachable)} of 16 | {int(r.n_tier1_unreachable)} |")
    A("")
    A("**Reading note:** NES, the attack with the smallest measured perturbation, can")
    A("produce a valid change in only 6 of the 16 features it is nominally allowed to")
    A("touch, and FGSM and PGD in only 8, which means a meaningful part of the reported")
    A("constrained ASR for the low-magnitude attacks is already unrealisable at the feature")
    A("domain level; DQN at L-inf 0.55 is the only attack that can reach all 16.")
    A("")
    A("Steps 2 and 3 of B4, the measured share of adversarial examples that violate the")
    A("domains and the conditional ASR before and after projection, need the adversarial")
    A("arrays and therefore the models.")
    A("")

    A("## B1, B2, B5, B6")
    A("")
    A("Not started, pending your decision on the blocker. B5 additionally needs your")
    A("go-ahead on the PPO cost, which I have not estimated in detail because the estimate")
    A("would be meaningless until the target-model question is settled.")
    A("")

    (OUT / "EXPERIMENTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'EXPERIMENTS.md'} ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
