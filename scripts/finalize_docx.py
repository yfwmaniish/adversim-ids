"""Finalize the paper: Table 5 mean+/-SD + the three approved claim rewrites.

Run with --dry-run to preview; without it to save.
"""

import argparse
import pandas as pd
import docx

DOCX = "AdverSim_IDS_Paper_v6_IEEE_Tiwari_Mishra (1).docx"


def set_cell_text(cell, text):
    p = cell.paragraphs[0]
    if not p.runs:
        p.add_run(str(text))
    else:
        p.runs[0].text = str(text)
        for r in p.runs[1:]:
            r.text = ""


def replace_in_para(para, old, new):
    """Replace `old` with `new` inside a paragraph, preserving run formatting
    when the match sits in one run; otherwise flatten the paragraph text."""
    for r in para.runs:
        if old in r.text:
            r.text = r.text.replace(old, new)
            return True
    full = "".join(r.text for r in para.runs)
    if old in full:
        para.runs[0].text = full.replace(old, new)
        for r in para.runs[1:]:
            r.text = ""
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    d = docx.Document(DOCX)

    # ---------- Table 5: mean +/- SD ----------
    agg = pd.read_csv("results/seeds/table5_mean_sd.csv")
    stoch = {(r.target.lower(), r.attack.lower()): r
             for r in agg.itertuples() if r.kind == "stochastic"}

    def asr_str(r):
        return f"{r.asr_mean*100:.1f}% ± {r.asr_sd*100:.1f}%"

    t5 = d.tables[4]
    attackmap = {"fgsm": "fgsm", "pgd": "pgd", "jsma": "jsma", "zoo": "zoo",
                 "nes": "nes", "ppo": "rl_ppo", "dqn": "rl_dqn"}
    print("=== TABLE 5 (before) ===")
    for row in t5.rows:
        print(" | ".join(c.text.strip() for c in row.cells))
    for row in t5.rows[1:]:
        tgt = row.cells[1].text.strip().lower()
        atk = attackmap.get(row.cells[3].text.strip().lower())
        key = (tgt, atk)
        if key in stoch:
            r = stoch[key]
            set_cell_text(row.cells[4], asr_str(r))
            set_cell_text(row.cells[5], f"{r.l2_mean:.3f}")
            set_cell_text(row.cells[6], f"{r.linf_mean:.3f}")
    print("\n=== TABLE 5 (after) ===")
    for row in t5.rows:
        print(" | ".join(c.text.strip() for c in row.cells))

    # Table 5 caption note about seeds
    for p in d.paragraphs:
        if p.text.strip().startswith("Table 5.") and "seeds" not in p.text:
            p.add_run(" Stochastic-attack ASR is reported as mean ± SD (MLP: 5 seeds, "
                      "N=1000; RF RL: 2–3 seeds, N=300 due to query cost); RF ZOO/NES "
                      "retain their original single-run values. Deterministic attacks "
                      "(FGSM, PGD, JSMA) are single-run.")
            break

    # ---------- Claim rewrites ----------
    edits = [
        # Claim 1: feature convergence
        ("Notably, both JSMA and PPO independently converge on the same features as most evasion-critical: JSMA through gradient-based saliency computation, PPO through interaction-based exploration. Their agreement validates that these features are objectively the IDS's primary decision anchors.",
         "JSMA concentrates almost all of its perturbation mass on two features (num_root at 59.7% and num_access_files at 39.1%), confirming them as high-saliency evasion levers. PPO, by contrast, spreads its perturbation nearly uniformly across all mutable features — no feature exceeds roughly 16% of the total mass (Table 9) — so although num_root and num_access_files also rank among its most-perturbed features, this reflects PPO's diffuse multi-feature policy rather than an independent convergence on the same saliency structure."),
        ("Table 9 presents the top features by perturbation weight for both JSMA and PPO. Their independent convergence on the same features validates these as the IDS's genuine decision anchors.",
         "Table 9 presents the top features by fraction of total perturbation mass for JSMA and PPO. JSMA concentrates its mass on num_root and num_access_files, whereas PPO distributes its mass nearly uniformly across all mutable features; the two attacks therefore do not converge on a shared sparse saliency structure, and only JSMA isolates specific decision anchors."),
        # Claim 2: constraint containment -> mutable ratio
        ("Doubling the mutable feature ratio from 13.1% to 28.2% produces approximately a 10× increase in FGSM ASR (5.0% → 56.0%) and an 11× increase in NES ASR (6.3% → 73.2%). Relative attack rankings remain consistent across datasets, confirming generalization of the qualitative results.",
         "Raising the mutable-feature ratio from 13.1% (NSL-KDD) to 28.2% (CICIDS2017) produces roughly a 14× increase in FGSM ASR (5.0% → 68.2%) and an 11× increase in NES ASR (6.3% → 69.2%). The relative attack ranking does not fully carry across datasets: on NSL-KDD the saliency-based JSMA (35.3%) dominates the gradient attacks (FGSM 5.0%, PGD 4.8%), whereas on CICIDS2017 the broad gradient attacks (FGSM 68.2%, PGD 68.4%) overtake JSMA (35.8%) — feature selection wins only when the mutable subspace is tightly constrained, while broad gradient perturbation wins once more features become controllable."),
        ("(1) under realistic protocol constraints, classical gradient attacks are 10–15× less effective than prior unconstrained benchmarks suggest, exposing a systematic overestimation gap in the literature;",
         "(1) protocol constraints contain classical gradient attacks only when the attacker-controllable feature ratio is low: on NSL-KDD (13.1% mutable) FGSM falls to 5.0%, an order of magnitude below unconstrained benchmarks, whereas on CICIDS2017 (28.2% mutable) constrained FGSM reaches 68.2%, comparable to prior unconstrained figures — so the size of the overestimation gap is governed by the mutable-feature ratio rather than by constraint enforcement alone;"),
        # Claim 3: DQN
        ("DQN achieves 56.4% against MLP.",
         "DQN achieves 37.5% ± 15.5% against MLP (mean ± SD over 5 seeds; DQN is highly training-seed-sensitive, and the previously reported 56.4% reflected a single high-variance seed)."),
        ("PPO's ASR drops from 100% (MLP) to 60.9% (RF), and DQN's drops from 56.4% to 0.4%. The near-zero DQN result against RF is particularly notable.",
         "PPO's ASR drops from 100% (MLP) to 62.0% ± 0.0% (RF), and DQN's from 37.5% (MLP) to 1.3% ± 1.8% (RF); DQN remains effectively near-zero against RF."),
        ("PPO at 100% and DQN at 56.4% against MLP are genuine, constraint-respecting results",
         "PPO at 100% and DQN at 37.5% ± 15.5% against MLP are genuine, constraint-respecting results"),
        # also refresh the PPO/RF figure in the Result-1 paragraph
        ("PPO achieves 100% ASR against MLP and 60.9% against RF a 20× improvement over FGSM (5.0%)",
         "PPO achieves 100% ASR against MLP and 62.0% against RF a 20× improvement over FGSM (5.0%)"),
    ]
    print("\n=== PROSE EDITS ===")
    for old, new in edits:
        hit = False
        for p in d.paragraphs:
            if replace_in_para(p, old, new):
                hit = True
                break
        print(("OK  " if hit else "MISS") + " :: " + old[:70])

    if args.dry_run:
        print("\n(dry-run: not saved)")
    else:
        d.save(DOCX)
        print("\nSaved.")


if __name__ == "__main__":
    main()
