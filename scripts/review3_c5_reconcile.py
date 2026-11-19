"""Round 3, C5: reconciliation table, one row per paper claim tested.

Columns are the four settings; cells carry replicate / partial / does not
replicate plus the numbers behind the call.

Finding definitions come from the repository's own text where it states them,
and from the round-3 decision where it does not. The repository has no
enumerated findings list: Findings 2, 3 and 4 are referenced in
results/paper_tables.md and their content is recoverable from that text, while
Findings 5 and 8 were supplied verbatim as part of the round-3 decisions
because the repo states only parts of 5 and never names 8 at all. Every row
records in definition_source which of the two it came from, and for a supplied
definition, which repository text does and does not corroborate it. Nothing is
guessed, because this is the table the manuscript will cite.

Finding 5 is two claims in one sentence pair, so it is emitted as two rows: the
suppression claim, and the claim that one fixed prescription carries to models
it was not derived from. The second is also exactly the round-3 brief's C4
transfer question, so the two are reported together rather than twice.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review3_common import (  # noqa: E402
    OUT, read_results_csv, write_csv,
)

SETTINGS = ["NSL-KDD MLP (paper)", "CICIDS2017 MLP", "NSL-KDD RF", "CICIDS2017 RF"]

FINDINGS = {
    "Finding 2": {
        "statement": ("Under nested feature orderings, vulnerability rises "
                      "monotonically with the controllable ratio "
                      "(all four attacks rho = +1.000)."),
        "definition_source": "results/paper_tables.md line 216",
    },
    "Finding 3": {
        "statement": ("Dense attacks scale with how many features are "
                      "controllable; sparse attacks scale with which."),
        "definition_source": "results/paper_tables.md line 234 (referenced as Finding 3/4)",
    },
    "Finding 4": {
        "statement": ("The nested arm diverges increasingly from the random arm "
                      "with size (bounding comparison, 1.94x / 3.22x / 4.74x at "
                      "sizes 24 / 32 / 48 on NSL-KDD)."),
        "definition_source": "results/paper_tables.md line 234",
    },
    "Finding 5": {
        "statement": ("Targeted feature removal suppresses sparse attacks with "
                      "negligible change in aggregate detection metrics, and "
                      "replicates across independently trained models."),
        "definition_source": ("round-3 decision, supplied verbatim (first clause). "
                              "Corroborated in part at results/paper_tables.md "
                              "lines 294 to 299; the repo never states the full "
                              "wording."),
    },
    "Finding 8": {
        "statement": ("Single-target-model adversarial evaluation is not "
                      "reproducible for sparse attacks. Holding architecture, "
                      "hyperparameters, data and code constant and varying only "
                      "the training seed, conditional ASR spans 14.87% to 40.82% "
                      "on identical feature subsets on the original platform, and "
                      "13.15% to 31.12% across five seeds on a rerun on a second "
                      "platform."),
        "definition_source": ("round-3 decision, supplied verbatim. The 14.87 to "
                              "40.82% span is corroborated at "
                              "results/MULTI_MODEL_SWEEP.md line 183 and "
                              "results/HARDENING_MULTIMODEL.md lines 24 to 26. The "
                              "second-platform span 13.15 to 31.12% appears nowhere "
                              "in the repository and could not be checked here."),
    },
}

# Second clause of Finding 5, carried as its own row. Reported separately
# because round 3 can test it independently and it does not land the same way.
F5_SECOND = {
    "statement": ("A single fixed prescription works: both candidate pairs tested "
                  "produce substantial reduction on every model, including models "
                  "from which they were not derived. As published this ranges over "
                  "training seeds within one architecture; round 3 extends it to a "
                  "second architecture, which is also the brief's C4 transfer "
                  "question."),
    "definition_source": ("round-3 decision, supplied verbatim (second clause). "
                          "The within-architecture evidence is at "
                          "results/HARDENING_MULTIMODEL.md lines 78 to 80, where "
                          "pair A and pair B each hold on all three models. No "
                          "cross-architecture test existed before round 3."),
}


def get(name):
    p = OUT / name
    if not p.exists():
        return None
    try:
        d = read_results_csv(p)
    except Exception:
        return None
    return d if len(d) else None


def claimA_cell(verdict_csv, sweep_csv, label):
    """Format a Claim A cell from a verdict file, or from a sweep if no
    verdict file exists yet (the RF arms produce only a sweep)."""
    v = get(verdict_csv) if verdict_csv else None
    if v is not None:
        r = v.iloc[0]
        return f"{r.verdict} (A1={r.A1_dense_scale_with_size}, A2={r.A2_sparse_monotone})"
    s = get(sweep_csv) if sweep_csv else None
    if s is None:
        return "not measured"
    from scipy.stats import spearmanr
    per = s.groupby("size").asr_conditional.mean()
    rho = float(spearmanr(per.index.values, per.values).statistic)
    return f"rho={rho:.3f} over {len(per)} sizes (NES only; see note)"


def claimA_cell_rf(which):
    """Claim A for a forest arm. Prefers the pre-registered verdict written by
    scripts/review3_c4_analyse.py and appends the rho that drove it, so the
    cell carries both the word and the number the brief asks for. Falls back to
    recomputing rho from the sweep only if the verdict file is absent."""
    v = get("c4_claimA_verdict.csv")
    if v is not None:
        row = v[v.source_csv.str.contains(which, na=False)]
        if len(row):
            r = row.iloc[0]
            bits = f"{r.verdict}"
            rho = get("c4_rho.csv")
            if rho is not None:
                rr = rho[(rho.dataset == which)
                         & (rho.range == "all sizes (decision range)")]
                if len(rr):
                    q = rr.iloc[0]
                    bits += (f"; NES rho={q.rho:.3f} "
                             f"CI[{q.boot_lo:.3f},{q.boot_hi:.3f}]")
            bits += f"; {int(r.n_cells)}/{int(r.n_cells_expected)} cells"
            if not r.A2_testable:
                bits += "; A2 untestable (no sparse attack applies to a forest)"
            return bits
    return claimA_cell(None, f"c4_sweep_{which}_merged.csv", f"{which} rf")


def claimB_cell(red_csv, comparison=None):
    d = get(red_csv)
    if d is None:
        return "not measured"
    if comparison is not None:
        d = d[d.comparison == comparison]
        if not len(d):
            return "not measured"
    r = d.iloc[0]
    lo, hi = r.boot_lo_x, r.boot_hi_x
    # Finding 5's first clause is two conditions, not one: suppression by a
    # large factor AND negligible change in aggregate detection. Report which
    # of the two failed, because in every round-3 setting it is the same one.
    b1 = bool(lo > 3)
    cost_ok = bool(abs(r.delta_accuracy) < 0.01 and abs(r.delta_f1) < 0.01)
    verdict = "replicate" if (b1 and cost_ok) else "does not replicate"
    sup = (f"suppression half {'passes' if b1 else 'FAILS'} "
           f"(lower bound {lo:.2f}, rule needs 3)")
    cst = (f"cost half {'passes' if cost_ok else 'FAILS'} "
           f"(delta accuracy {r.delta_accuracy:+.2e}, "
           f"delta F1 {r.delta_f1:+.2e})")
    return (f"{verdict}: {r.point_reduction_x:.2f}x [{lo:.2f}, {hi:.2f}], "
            f"{int(r.ablated_total_evasions)} evasions in the ablated arm; "
            f"{sup}; {cst}")


def seed_spread(df, label, attack, density):
    """Min to max conditional ASR over training seeds at a fixed feature set.

    This is Finding 8's own design: architecture, hyperparameters, data and code
    are held constant and only the training seed moves, so the spread is
    attributable to the seed alone. Reported as a span in percentage points and
    as a ratio, because a ratio alone is misleading when the level is pinned
    near a floor or a ceiling.
    """
    v = df.cond_pct.values
    lo, hi = float(v.min()), float(v.max())
    ratio = (hi / lo) if lo > 0 else float("inf")
    return (f"{lo:.2f}% to {hi:.2f}% over {len(v)} training seeds "
            f"({hi - lo:.2f} pp span, {ratio:.2f}x) on {attack} ({density}), "
            f"{label}")


def finding8_cell(which):
    """Finding 8 for a forest arm, from the committed per-seed evaluation and
    from the sweep's three model seeds per feature subset."""
    bits = []
    d = get(f"c4_per_seed_{which}.csv")
    if d is not None:
        b = d[d.arm == "baseline"]
        if len(b):
            bits.append(seed_spread(b, f"c4_per_seed_{which}.csv baseline arm",
                                    "NES", "dense"))
    sw = get(f"c4_sweep_{which}_merged.csv")
    if sw is not None:
        g = sw.groupby(["size", "subset_seed"]).asr_conditional
        sp = (g.max() - g.min()) * 100
        n_over = int((sp > 5).sum())
        bits.append(f"across the sweep, {n_over} of {len(sp)} feature subsets "
                    f"move by more than 5 pp between model seeds "
                    f"(max {sp.max():.1f} pp, median {sp.median():.1f} pp)")
    if not bits:
        return "not measured"
    return ("untestable for sparse attacks (no sparse attack applies to a "
            "forest); for NES: " + "; ".join(bits))


def main() -> int:
    rows = []

    a_cells = {
        "NSL-KDD MLP (paper)": "replicate (as published, rho = +1.000 all four attacks)",
        "CICIDS2017 MLP": claimA_cell("c2_claimA_verdict.csv", None, "cicids mlp"),
        "NSL-KDD RF": claimA_cell_rf("nslkdd"),
        "CICIDS2017 RF": claimA_cell_rf("cicids"),
    }
    b_cells = {
        "NSL-KDD MLP (paper)": "replicate (as published; round 2 B1 gives 183.7x [89.6, 828.0] leak-free)",
        "CICIDS2017 MLP": claimB_cell("c3_reduction.csv"),
        "NSL-KDD RF": claimB_cell("c4_reduction_nslkdd.csv", "RF-native pair"),
        "CICIDS2017 RF": claimB_cell("c4_reduction_cicids.csv", "RF-native pair"),
    }
    transfer_cells = {
        "NSL-KDD MLP (paper)": ("replicate (as published, within architecture): "
                                "pair A 8.8x and pair B 740.7x on model 0, both "
                                "holding on all three seeds "
                                "(results/HARDENING_MULTIMODEL.md lines 78 to 80)"),
        "CICIDS2017 MLP": ("not tested: the pair was selected and evaluated on "
                           "one architecture, separated by data fold (sel_val "
                           "versus the untouched test fold) rather than by model"),
        "NSL-KDD RF": claimB_cell("c4_reduction_nslkdd.csv", "MLP-selected pair"),
        "CICIDS2017 RF": claimB_cell("c4_reduction_cicids.csv", "MLP-selected pair"),
    }
    f8_cells = {
        "NSL-KDD MLP (paper)": ("replicate (as published): JSMA conditional ASR "
                                "14.87 / 26.51 / 40.82% across three training "
                                "seeds at size 16, a 2.75x range "
                                "(results/MULTI_MODEL_SWEEP.md line 183)"),
        "CICIDS2017 MLP": "not measured",
        "NSL-KDD RF": finding8_cell("nslkdd"),
        "CICIDS2017 RF": finding8_cell("cicids"),
    }
    c3ps = get("c3_per_seed.csv")
    if c3ps is not None:
        b = c3ps[c3ps.arm == "baseline"]
        if len(b):
            f8_cells["CICIDS2017 MLP"] = "replicate: " + seed_spread(
                b, "c3_per_seed.csv baseline arm", "JSMA", "sparse")

    for fid, meta in FINDINGS.items():
        if fid == "Finding 2":
            cells = a_cells
        elif fid in ("Finding 3", "Finding 4"):
            cells = {k: "see c2_composition.csv / c2_tier_retention.csv"
                     if k == "CICIDS2017 MLP" else
                     ("replicate (as published)" if "paper" in k else "not measured")
                     for k in SETTINGS}
            if fid == "Finding 3":
                c = get("c2_composition.csv")
                if c is not None:
                    sz4 = c[(c["size"] == 4)]
                    jm = sz4[sz4.attack == "jsma"]
                    fg = sz4[sz4.attack == "fgsm"]
                    if len(jm) and len(fg):
                        cells["CICIDS2017 MLP"] = (
                            f"partial: sparse half confirmed (JSMA best/worst "
                            f"{jm.best_first_pct.iloc[0]:.1f}/{jm.worst_first_pct.iloc[0]:.1f}%, "
                            f"flat in size), dense half contradicted (FGSM ratio "
                            f"{fg.ratio_best_over_worst.iloc[0]:.0f}x at size 4)")
            if fid == "Finding 4":
                t = get("c2_tier_retention.csv")
                if t is not None:
                    piv = t.pivot_table(index="size", columns="arm",
                                        values="tier1_retention")
                    if "random" in piv and "nested" in piv and 48 in piv.index:
                        cells["CICIDS2017 MLP"] = (
                            f"replicate with caveat: random Tier1 retention "
                            f"{piv.loc[48,'random']:.2f} vs nested "
                            f"{piv.loc[48,'nested']:.2f} at size 48, so divergence "
                            f"is partly tier dilution")
        elif fid == "Finding 5":
            cells = b_cells
        elif fid == "Finding 8":
            cells = f8_cells
        else:
            cells = {k: "" for k in SETTINGS}

        rows.append({
            "finding": fid, "statement": meta["statement"],
            "definition_source": meta["definition_source"],
            **{s: cells.get(s, "") for s in SETTINGS},
        })
        if fid == "Finding 5":
            rows.append({
                "finding": "Finding 5, second clause",
                "statement": F5_SECOND["statement"],
                "definition_source": F5_SECOND["definition_source"],
                **transfer_cells,
            })

    df = write_csv(rows, "c5_reconciliation.csv")
    pd.set_option("display.max_colwidth", 48)
    print(df[["finding", "definition_source"] + SETTINGS].to_string(index=False))
    missing = df[df.definition_source == "NOT IN REPO"]
    if len(missing):
        print(f"\n{len(missing)} finding(s) could not be defined from the "
              f"repository and are left blank rather than guessed: "
              f"{', '.join(missing.finding)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
