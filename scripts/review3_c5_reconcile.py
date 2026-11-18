"""Round 3, C5: reconciliation table, one row per paper claim tested.

Columns are the four settings; cells carry replicate / partial / does not
replicate plus the numbers behind the call.

Finding definitions are taken from the repository's own text where it states
them. The repository has no enumerated findings list: Findings 2, 3 and 4 are
referenced in results/paper_tables.md and their content is recoverable from
that text, Finding 5 is recoverable only in part, and "Finding 8" does not
appear anywhere in the repository. Rows whose definition cannot be evidenced
from the repo are emitted with a definition_source of "NOT IN REPO" and a blank
verdict rather than being guessed, because this is the table the manuscript
will cite.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.review3_common import OUT, write_csv  # noqa: E402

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
        "statement": ("Removing the few features a sparse attack depends on "
                      "suppresses it by a large factor at negligible detection "
                      "cost (pair-level synergy and num_root's necessity). "
                      "PARTIAL DEFINITION: the repo states 5b (the logged_in "
                      "backfire, since retracted) but not the full wording of 5."),
        "definition_source": "results/paper_tables.md lines 294-299, partial",
    },
    "Finding 8": {
        "statement": "NOT RECOVERABLE: no occurrence of 'Finding 8' in the repository.",
        "definition_source": "NOT IN REPO",
    },
}


def get(name):
    p = OUT / name
    if not p.exists():
        return None
    try:
        d = pd.read_csv(p)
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
    b1 = bool(lo > 3)
    verdict = "replicate" if b1 else "does not replicate"
    return (f"{verdict}: {r.point_reduction_x:.1f}x "
            f"[{lo:.1f}, {hi:.1f}], "
            f"{int(r.ablated_total_evasions)} evasions in ablated arm")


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
        "NSL-KDD MLP (paper)": "n/a (this is the source setting)",
        "CICIDS2017 MLP": "n/a",
        "NSL-KDD RF": claimB_cell("c4_reduction_nslkdd.csv", "MLP-selected pair"),
        "CICIDS2017 RF": claimB_cell("c4_reduction_cicids.csv", "MLP-selected pair"),
    }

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
        else:
            cells = {k: "" for k in SETTINGS}

        rows.append({
            "finding": fid, "statement": meta["statement"],
            "definition_source": meta["definition_source"],
            **{s: cells.get(s, "") for s in SETTINGS},
        })

    rows.append({
        "finding": "Transfer of the MLP-selected pair to the forest",
        "statement": ("Does the pair selected against the MLP also harden a "
                      "Random Forest? Asked by the round-3 brief, not a "
                      "numbered paper finding."),
        "definition_source": "round-3 brief, part C4",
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
