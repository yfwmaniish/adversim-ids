"""Emit the markdown tables for REPORT.md straight from the result CSVs.

Every number in the report comes through here, so nothing can be transcribed
by hand or filled in from memory. Cells that never ran print as "not run".

Usage:
    python scripts/make_report_tables.py > results/report_tables.md
"""

import sys
from pathlib import Path

import pandas as pd

R = Path("results")


def pct(x, nd=2):
    if x == "" or pd.isna(x):
        return "not run"
    return f"{100 * float(x):.{nd}f}%"


def num(x, nd=4):
    if x == "" or pd.isna(x):
        return "not run"
    return f"{float(x):.{nd}f}"


def baselines_table() -> None:
    p = R / "baselines_comparison.csv"
    if not p.exists():
        print("_baselines_comparison.csv not present._\n")
        return
    df = pd.read_csv(p)
    print("| dataset | protocol | model | n_train | n_test | accuracy | precision | "
          "recall | F1 | FPR | seeds |")
    print("|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|")
    for r in df.itertuples():
        if getattr(r, "n_seeds", 0) == 0:
            print(f"| {r.dataset} | {r.split} | {r.model} | — | — | "
                  f"FAILED | | | | | 0 |")
            continue
        def ms(m):
            mean = getattr(r, f"{m}_mean")
            sd = getattr(r, f"{m}_sd")
            return f"{mean:.4f} ±{sd:.4f}"
        print(f"| {r.dataset} | {r.split} | {r.model} | {r.n_train:,} | "
              f"{r.n_test:,} | {ms('accuracy')} | {ms('precision')} | "
              f"{ms('recall')} | {ms('f1')} | {ms('fpr')} | {r.n_seeds} |")
    print()


def baseline_shift_table() -> None:
    p = R / "baselines_comparison.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[df["n_seeds"] > 0]
    print("| comparison | model | accuracy before | accuracy after | Δ (pp) | "
          "recall before | recall after | Δ recall (pp) |")
    print("|---|---|--:|--:|--:|--:|--:|--:|")

    pairs = [
        ("NSL-KDD random → official (KDDTest+)",
         ("nsl-kdd", "random"), ("nsl-kdd", "official")),
        ("CICIDS2017 original → corrected",
         ("cicids2017", "random"), ("cicids2017-corrected", "random")),
    ]
    for label, a, b in pairs:
        for model in ("rf", "mlp"):
            ra = df[(df.dataset == a[0]) & (df.split == a[1]) & (df.model == model)]
            rb = df[(df.dataset == b[0]) & (df.split == b[1]) & (df.model == model)]
            if ra.empty or rb.empty:
                print(f"| {label} | {model} | "
                      f"{'not run' if ra.empty else num(ra.accuracy_mean.iloc[0])} | "
                      f"{'not run' if rb.empty else num(rb.accuracy_mean.iloc[0])} | "
                      f"— | — | — | — |")
                continue
            aa, bb = ra.accuracy_mean.iloc[0], rb.accuracy_mean.iloc[0]
            ar, br = ra.recall_mean.iloc[0], rb.recall_mean.iloc[0]
            print(f"| {label} | {model} | {aa:.4f} | {bb:.4f} | "
                  f"{100*(bb-aa):+.2f} | {ar:.4f} | {br:.4f} | "
                  f"{100*(br-ar):+.2f} |")
    print()


ORDER = {"no_attack": 0, "fgsm": 1, "pgd": 2, "jsma": 3,
         "zoo": 4, "nes": 5, "rl_ppo": 6, "rl_dqn": 7}


def _load_asr(comparison: str) -> pd.DataFrame | None:
    p = R / "asr_comparison.csv"
    if not p.exists():
        print("_asr_comparison.csv not present._\n")
        return None
    df = pd.read_csv(p, converters={"attack": str})
    df = df[df.comparison == comparison]
    if df.empty:
        print(f"_No rows for {comparison}._\n")
        return None
    return df.sort_values(
        by=["target", "attack"],
        key=lambda s: s.map(ORDER) if s.name == "attack" else s,
    )


def _cell(r, tag, field="asr"):
    m = getattr(r, f"{tag}_{field}_mean")
    sd = getattr(r, f"{tag}_{field}_sd")
    ns = getattr(r, f"{tag}_n_seeds")
    if m == "" or pd.isna(m):
        return "not run"
    if ns == 1:
        return f"{100*float(m):.2f}% (single run)"
    return f"{100*float(m):.2f}% ±{100*float(sd):.2f}"


def asr_table(comparison: str, old_label: str, new_label: str) -> None:
    df = _load_asr(comparison)
    if df is None:
        return
    print(f"| target | attack | {old_label} raw ASR | {new_label} raw ASR | "
          f"Δ raw (pp) | {old_label} cond. ASR | {new_label} cond. ASR | "
          "Δ cond. (pp) | seeds (old/new) | N |")
    print("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|")
    for r in df.itertuples():
        d = r.asr_delta_pp
        dt = "—" if d == "" or pd.isna(d) else f"{float(d):+.2f}"
        cd = r.asr_conditional_delta_pp
        cdt = "—" if cd == "" or pd.isna(cd) else f"{float(cd):+.2f}"
        n = r.new_n_samples if r.new_n_samples != "" else r.old_n_samples
        print(f"| {r.target} | `{r.attack}` | {_cell(r,'old')} | "
              f"{_cell(r,'new')} | {dt} | "
              f"{_cell(r,'old','asr_conditional')} | "
              f"{_cell(r,'new','asr_conditional')} | {cdt} | "
              f"{r.old_n_seeds}/{r.new_n_seeds} | {n} |")
    print()


def net_evasion_table(comparison: str) -> None:
    """ASR minus the no_attack floor -- what the perturbation actually bought."""
    df = _load_asr(comparison)
    if df is None:
        return
    floors = {}
    for r in df[df.attack == "no_attack"].itertuples():
        floors[r.target] = (r.old_asr_mean, r.new_asr_mean)
    print("| target | attack | old ASR | old floor | old net | new ASR | "
          "new floor | new net |")
    print("|---|---|--:|--:|--:|--:|--:|--:|")
    for r in df[df.attack != "no_attack"].sort_values(["target", "attack"]).itertuples():
        of, nf = floors.get(r.target, ("", ""))
        def net(a, f):
            if a == "" or pd.isna(a) or f == "" or pd.isna(f):
                return "not run"
            return f"{100*(float(a)-float(f)):+.2f}pp"
        print(f"| {r.target} | `{r.attack}` | {pct(r.old_asr_mean)} | "
              f"{pct(of)} | {net(r.old_asr_mean, of)} | "
              f"{pct(r.new_asr_mean)} | {pct(nf)} | "
              f"{net(r.new_asr_mean, nf)} |")
    print()


def coverage() -> None:
    """What ran and what did not, counted from the seed-level shards."""
    shards = sorted(R.glob("asr_seeds*.csv"))
    if not shards:
        print("_No asr_seeds shards._\n")
        return
    frames = [pd.read_csv(p, converters={"attack": str, "seed": str})
              for p in shards]
    df = pd.concat(frames, ignore_index=True)
    # Same fix as build_asr() in build_comparisons.py: glob order is
    # alphabetical, not chronological, so an older shard lacking a later
    # column (e.g. asr_conditional) can otherwise win keep="last" purely on
    # filename. Only affects which duplicate is kept, not the count below,
    # but kept consistent so this function stays correct if extended.
    if "asr_conditional" in df.columns:
        df = df.sort_values(by="asr_conditional", key=lambda s: s.notna(),
                            kind="stable")
    df = df.drop_duplicates(
        subset=["dataset", "split", "target", "attack", "seed"], keep="last")
    ok = df[df.status == "ok"]
    bad = df[df.status != "ok"]
    print(f"- attack cells recorded: **{len(df)}** "
          f"({len(ok)} ok, {len(bad)} failed)")
    g = ok.groupby(["dataset", "split"]).size()
    for (ds, sp), n in g.items():
        print(f"  - `{ds}` / `{sp}`: {n} cells")
    if len(bad):
        print("\n  Failures:")
        for r in bad.itertuples():
            print(f"  - `{r.dataset}/{r.split}/{r.target}/{r.attack}` "
                  f"seed={r.seed}: {r.status}")
    print()

    bshards = sorted(R.glob("baselines_seeds*.csv"))
    if bshards:
        bdf = pd.concat([pd.read_csv(p) for p in bshards], ignore_index=True)
        bdf = bdf.drop_duplicates(subset=["dataset", "split", "model", "seed"],
                                  keep="last")
        bok = bdf[bdf.status == "ok"]
        bbad = bdf[bdf.status != "ok"]
        print(f"- baseline training runs recorded: **{len(bdf)}** "
              f"({len(bok)} ok, {len(bbad)} failed)")
        for (ds, sp, m), n in bok.groupby(["dataset", "split", "model"]).size().items():
            print(f"  - `{ds}` / `{sp}` / {m}: {n} seeds")
        if len(bbad):
            print("\n  Failures:")
            for r in bbad.itertuples():
                print(f"  - `{r.dataset}/{r.split}/{r.model}` "
                      f"seed={r.seed}: {r.status}")
    print()


NSL = "nsl-kdd: random -> official"
CIC = "cicids2017: original -> corrected"


def main() -> int:
    print("## Baselines (mean ± SD across seeds)\n")
    baselines_table()
    print("## Baseline shift\n")
    baseline_shift_table()
    print("## ASR — NSL-KDD: random 80/20 vs official KDDTest+\n")
    asr_table(NSL, "random", "official")
    print("## ASR net of the no-attack floor — NSL-KDD\n")
    net_evasion_table(NSL)
    print("## ASR — CICIDS2017: original vs corrected\n")
    asr_table(CIC, "original", "corrected")
    print("## ASR net of the no-attack floor — CICIDS2017\n")
    net_evasion_table(CIC)
    print("## Coverage\n")
    coverage()
    return 0


if __name__ == "__main__":
    sys.exit(main())
