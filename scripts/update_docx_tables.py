"""Regenerate Table 8 (CICIDS L2/ASR) and Table 9 (per-feature weights) in the
paper .docx from the corrected result CSVs, preserving run formatting.

Table 8 : CICIDS2017 rows rewritten from results/cicids2017_benchmark.csv
          (real L2/ASR after the MinMaxScaler fix). NSL-KDD rows untouched.
Table 9 : rewritten from results/seeds/table9_weights.csv as true fraction of
          total perturbation mass (JSMA deterministic; PPO mean over seeds),
          and the caption clarified.

Run with --dry-run first to preview cell edits without saving.
"""

import argparse
from pathlib import Path

import pandas as pd
import docx

DOCX = "AdverSim_IDS_Paper_v6_IEEE_Tiwari_Mishra (1).docx"


def set_cell_text(cell, text):
    """Replace a cell's text while keeping the first run's formatting."""
    text = str(text)
    p = cell.paragraphs[0]
    if not p.runs:
        p.add_run(text)
    else:
        p.runs[0].text = text
        for r in p.runs[1:]:
            r.text = ""
    # blank any extra paragraphs in the cell
    for extra in cell.paragraphs[1:]:
        for r in extra.runs:
            r.text = ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    d = docx.Document(DOCX)
    t8 = d.tables[7]   # Table 8 (doc order == table number)
    t9 = d.tables[8]   # Table 9

    # ---------- Table 8: CICIDS rows ----------
    cic = pd.read_csv("results/cicids2017_benchmark.csv")
    cic_lookup = {(r.model, r.attack.lower()): r for r in cic.itertuples()}

    print("=== TABLE 8 (before) ===")
    for row in t8.rows:
        print(" | ".join(c.text.strip() for c in row.cells))

    for row in t8.rows[1:]:
        cells = row.cells
        dataset = cells[0].text.strip()
        model = cells[1].text.strip()
        attack = cells[2].text.strip().lower()
        if dataset.upper().startswith("CICIDS"):
            key = (model, attack)
            if key in cic_lookup:
                r = cic_lookup[key]
                set_cell_text(cells[3], f"{r.asr*100:.1f}%")
                set_cell_text(cells[4], f"{r.l2_mean:.3f}")
                # refresh the note only if it made a now-false claim
                note = cells[5].text.strip()
                if "fully defeated" in note.lower():
                    set_cell_text(cells[5], "" if r.asr < 0.99 else "RF fully defeated")

    print("\n=== TABLE 8 (after) ===")
    for row in t8.rows:
        print(" | ".join(c.text.strip() for c in row.cells))

    # ---------- Table 9: corrected mass fractions ----------
    w = Path("results/seeds/weights_rows.csv")
    if w.exists():
        wdf = pd.read_csv(w)
        # per-feature JSMA (deterministic) mass fraction
        jsma = wdf[(wdf.attack == "jsma") & (wdf.target == "mlp")]
        jsma_frac = jsma.groupby("feature")["mass_fraction"].mean().to_dict()
        # per-feature PPO mean/SD mass fraction across seeds
        ppo = wdf[(wdf.attack == "rl_ppo") & (wdf.target == "mlp") & (wdf.seed != "det")]
        ppo_g = ppo.groupby("feature")["mass_fraction"].agg(["mean", "std"])
        n_ppo_seeds = ppo.seed.nunique()

        print(f"\n=== TABLE 9 (before) [PPO over {n_ppo_seeds} seeds] ===")
        for row in t9.rows:
            print(" | ".join(c.text.strip() for c in row.cells))

        header = t9.rows[0].cells
        set_cell_text(header[1], "JSMA (mass frac.)")
        set_cell_text(header[2], "PPO (mass frac., mean±SD)")

        for row in t9.rows[1:]:
            feat = row.cells[0].text.strip()
            jf = jsma_frac.get(feat, 0.0)
            set_cell_text(row.cells[1], f"{jf*100:.1f}%" if jf > 0.0005 else "—")
            if feat in ppo_g.index:
                pm = float(ppo_g.loc[feat, "mean"])
                ps = float(ppo_g.loc[feat, "std"])
                set_cell_text(row.cells[2], f"{pm*100:.1f}% ± {ps*100:.1f}%")
            else:
                set_cell_text(row.cells[2], "—")

        print("\n=== TABLE 9 (after) ===")
        for row in t9.rows:
            print(" | ".join(c.text.strip() for c in row.cells))

        # ---- caption fix ----
        for p in d.paragraphs:
            if p.text.strip().startswith("Table 9.") and "fraction of total perturbation mass" in p.text:
                for r in p.runs:
                    if "fraction of total perturbation mass" in r.text:
                        r.text = r.text.replace(
                            "Weights represent fraction of total perturbation mass.",
                            "Weights are each feature's fraction of the total mean "
                            "absolute perturbation mass (JSMA is deterministic; PPO is "
                            "mean ± SD over 5 seeds). Note PPO spreads mass nearly "
                            "uniformly across all mutable features, whereas JSMA concentrates it.",
                        )
                print("\n[caption updated]")
    else:
        print("\n[Table 9 weights CSV not ready — skipped]")

    # ---------- Table 10: our CICIDS MLP row (same corrected numbers) ----------
    t10 = d.tables[9]
    by_attack = {r.attack.lower(): r for r in cic.itertuples() if r.model == "MLP"}
    print("\n=== TABLE 10 (before) ===")
    for row in t10.rows:
        print(" | ".join(c.text.strip() for c in row.cells))
    # header: Work | Dataset | FGSM | PGD | JSMA | GAN | RL
    for row in t10.rows[1:]:
        work = row.cells[0].text.strip()
        dataset = row.cells[1].text.strip()
        if "this work" in work.lower() and dataset.upper().startswith("CICIDS"):
            for col, atk in ((2, "fgsm"), (3, "pgd"), (4, "jsma")):
                if atk in by_attack:
                    set_cell_text(row.cells[col], f"{by_attack[atk].asr*100:.1f}%")
    print("\n=== TABLE 10 (after) ===")
    for row in t10.rows:
        print(" | ".join(c.text.strip() for c in row.cells))

    if args.dry_run:
        print("\n(dry-run: not saved)")
    else:
        d.save(DOCX)
        print("\nSaved.")


if __name__ == "__main__":
    main()
