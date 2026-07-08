"""Build transferability matrix from existing benchmark CSVs."""
import pandas as pd

# MLP attacks (with transfer_rf column)
p1 = pd.read_csv("results/benchmark_20260515_035750.csv")
p2 = pd.read_csv("results/benchmark_20260515_040044.csv")
p3 = pd.read_csv("results/benchmark_20260515_040336.csv")

# RF attacks (with transfer_mlp column)
p4 = pd.read_csv("results/benchmark_20260515_092107.csv")
p5 = pd.read_csv("results/rf_rl_benchmark.csv")

rows = []

print("=" * 60)
print("TRANSFERABILITY MATRIX")
print("=" * 60)

print("\nAttacks crafted on MLP:")
print(f"  {'Attack':<10} {'ASR(MLP)':>10} {'ASR(RF)':>10}")
print("  " + "-" * 32)
for df in [p1, p2, p3]:
    for _, r in df.iterrows():
        tr = r.get("transfer_rf", 0)
        print(f"  {r['attack']:<10} {r['asr']:>9.1%} {tr:>9.1%}")
        rows.append({
            "source": "MLP", "attack": r["attack"],
            "asr_source": r["asr"], "asr_target": tr, "target": "RF",
        })

print("\nAttacks crafted on RF:")
print(f"  {'Attack':<10} {'ASR(RF)':>10} {'ASR(MLP)':>10}")
print("  " + "-" * 32)
for df in [p4, p5]:
    for _, r in df.iterrows():
        tr = r.get("transfer_mlp", 0)
        if tr is not None and not pd.isna(tr):
            print(f"  {r['attack']:<10} {r['asr']:>9.1%} {tr:>9.1%}")
            rows.append({
                "source": "RF", "attack": r["attack"],
                "asr_source": r["asr"], "asr_target": tr, "target": "MLP",
            })

tdf = pd.DataFrame(rows)
tdf.to_csv("results/transferability_matrix.csv", index=False)
print(f"\nSaved to results/transferability_matrix.csv")
