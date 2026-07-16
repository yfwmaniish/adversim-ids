"""Regenerate Figure 4 (MLP NSL-KDD confusion matrix) from the pinned checkpoint,
matching the original grayscale style, and optionally embed it into the docx.
"""

import argparse, io, os, shutil, zipfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

DOCX = "AdverSim_IDS_Paper_v6_IEEE_Tiwari_Mishra (1).docx"
OUT = r"C:\tmp\fig4_pinned.png"


def build_matrix():
    from adversim.data.nslkdd import NSLKDDDataset
    from adversim.models.mlp import MLPIDS
    ds = NSLKDDDataset(); ds.load_and_preprocess()
    m = MLPIDS(n_features=ds.n_features); m.load("models/saved/mlp_nslkdd.pt")
    cm = confusion_matrix(ds.y_test, m.predict(ds.X_test), labels=[0, 1])
    acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
    return cm, acc


def render(cm, acc):
    fig, ax = plt.subplots(figsize=(7.6, 8.0))
    vmax = cm.max()
    ax.imshow(cm, cmap="gray_r", vmin=0, vmax=vmax)
    ax.set_title(f"MLP — NSL-KDD validation\n({acc*100:.2f}% accuracy)",
                 fontsize=22, fontweight="bold", pad=18)
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    fontsize=26, fontweight="bold",
                    color="white" if v > 0.5 * vmax else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted\nNormal", "Predicted\nAttack"], fontsize=15)
    ax.set_yticklabels(["Actual\nNormal", "Actual\nAttack"], fontsize=15)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(True); s.set_edgecolor("black"); s.set_linewidth(1.5)
    ax.set_xticks(np.arange(-.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 2, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=1.5)
    plt.tight_layout()
    fig.savefig(OUT, dpi=120, bbox_inches="tight")
    print(f"saved {OUT}")


def embed():
    shutil.copy(DOCX, r"C:\tmp\paper_backup_pre_fig4.docx")
    zin = zipfile.ZipFile(DOCX, "r")
    data = {n: zin.read(n) for n in zin.namelist()}
    zin.close()
    with open(OUT, "rb") as f:
        data["word/media/image4.png"] = f.read()
    with zipfile.ZipFile(DOCX, "w", zipfile.ZIP_DEFLATED) as zout:
        for n, b in data.items():
            zout.writestr(n, b)
    print("embedded new image4.png (Figure 4) into docx")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true")
    args = ap.parse_args()
    cm, acc = build_matrix()
    tn, fp, fn, tp = cm.ravel()
    print(f"matrix [[TN {tn}, FP {fp}],[FN {fn}, TP {tp}]]  acc={acc*100:.2f}%")
    render(cm, acc)
    if args.embed:
        embed()
