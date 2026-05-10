"""Retrain the NSL-KDD MLP deterministically -> released reproducible checkpoint.

Proves determinism (retrain twice, same seed -> identical accuracy + matrix),
saves the checkpoint, reloads it, and reports the definitive accuracy and
confusion matrix (attack = positive).
"""

import os, random, numpy as np, torch
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score


def set_seed(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


from adversim.data.nslkdd import NSLKDDDataset
from adversim.models.mlp import MLPIDS

ds = NSLKDDDataset(); ds.load_and_preprocess()
Xtr, ytr, Xte, yte = ds.X_train, ds.y_train, ds.X_test, ds.y_test


def train_eval():
    set_seed(42)
    m = MLPIDS(n_features=ds.n_features)
    set_seed(42)
    m.fit(Xtr, ytr, seed=42)
    preds = m.predict(Xte)
    cm = confusion_matrix(yte, preds, labels=[0, 1])
    acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
    return m, acc, cm


print("Retrain #1 ..."); m1, a1, cm1 = train_eval()
print("Retrain #2 (determinism check) ..."); m2, a2, cm2 = train_eval()
det_ok = np.array_equal(cm1, cm2) and abs(a1 - a2) < 1e-12
print(f"  determinism: acc1={a1*100:.4f}% acc2={a2*100:.4f}%  identical_matrix={np.array_equal(cm1,cm2)}  -> {'OK' if det_ok else 'FAIL'}")

# save the released checkpoint (backup old first)
import shutil
old = "models/saved/mlp_nslkdd.pt"
if os.path.exists(old):
    shutil.copy(old, "models/saved/mlp_nslkdd_prepinned.pt")
m1.save(old)

# reload + eval to confirm the checkpoint round-trips
mr = MLPIDS(n_features=ds.n_features); mr.load(old)
predsr = mr.predict(Xte)
cmr = confusion_matrix(yte, predsr, labels=[0, 1])
accr = (cmr[0, 0] + cmr[1, 1]) / cmr.sum()
tn, fp, fn, tp = cmr.ravel()
P = precision_score(yte, predsr, pos_label=1)
R = recall_score(yte, predsr, pos_label=1)
F = f1_score(yte, predsr, pos_label=1)
print(f"\nreload check: acc={accr*100:.4f}%  matches_trained={np.array_equal(cmr,cm1)}")
print("\n==== RELEASED MLP (NSL-KDD, pinned seed=42) ====")
print(f"accuracy = {accr*100:.2f}%   (eval n={cmr.sum()})")
print(f"matrix   = [[TN {tn}, FP {fp}], [FN {fn}, TP {tp}]]")
print(f"attack-class  P={P*100:.2f}%  R={R*100:.2f}%  F1={F*100:.2f}%")
