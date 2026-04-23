"""Retrain RF + MLP on fixed NSL-KDD pipeline and validate accuracy."""
from adversim.data.nslkdd import NSLKDDDataset
from adversim.models.random_forest import RandomForestIDS
from adversim.models.mlp import MLPIDS
from sklearn.metrics import classification_report
import numpy as np

# Load data (fresh — cache cleared)
ds = NSLKDDDataset()
ds.load_and_preprocess()
print(f"Data loaded: X_train={ds.X_train.shape}, X_test={ds.X_test.shape}")
print(f"Train attack ratio: {ds.y_train.mean():.2%}")
print(f"Test attack ratio:  {ds.y_test.mean():.2%}")
print(f"Features: {ds.n_features}  Mutable: {ds.n_mutable}")

# Train RF
print("\n" + "=" * 60)
print("Training Random Forest (n_estimators=200, max_depth=None)")
print("=" * 60)
rf = RandomForestIDS()
rf.fit(ds.X_train, ds.y_train)
result = rf.evaluate(ds.X_test, ds.y_test)
print(f"RF Accuracy: {result['accuracy']:.4f}")
print(classification_report(ds.y_test, rf.predict(ds.X_test),
      target_names=["normal", "attack"], digits=4))
rf.save("models/saved/rf_nslkdd.pkl")
print("RF model saved.")

# Train MLP
print("\n" + "=" * 60)
print("Training MLP (epochs=50, patience=5)")
print("=" * 60)
mlp = MLPIDS(n_features=ds.n_features)
mlp.fit(ds.X_train, ds.y_train)
result = mlp.evaluate(ds.X_test, ds.y_test)
print(f"MLP Accuracy: {result['accuracy']:.4f}")
print(classification_report(ds.y_test, mlp.predict(ds.X_test),
      target_names=["normal", "attack"], digits=4))
mlp.save("models/saved/mlp_nslkdd.pt")
print("MLP model saved.")

# Sanity checks
print("\n" + "=" * 60)
print("SANITY CHECKS")
print("=" * 60)
print(f"NaN in X_train: {np.isnan(ds.X_train).sum()}")
print(f"NaN in X_test:  {np.isnan(ds.X_test).sum()}")
print(f"Inf in X_train: {np.isinf(ds.X_train).sum()}")
print(f"Inf in X_test:  {np.isinf(ds.X_test).sum()}")

# Confirm constraint mask
from adversim.gym_env.constraints import FeatureConstraints
from adversim.attacks.fgsm import FGSMAttack

constraints = FeatureConstraints(mask=ds.feature_mask)
attack_mask = ds.y_test == 1
X_attacks = ds.X_test[attack_mask][:100]

print(f"\nAttack samples for FGSM test: {X_attacks.shape}")
print(f"Original detection rate (RF):  {rf.predict(X_attacks).mean():.2%}")
print(f"Original detection rate (MLP): {mlp.predict(X_attacks).mean():.2%}")

# Quick FGSM test
fgsm = FGSMAttack(mlp, constraints, eps=0.1)
X_adv = fgsm.generate(X_attacks)
asr = fgsm.attack_success_rate(X_attacks, X_adv)
print(f"\nFGSM ASR against MLP: {asr:.2%}")
immutable_perturbation = np.abs(X_adv[:, ~ds.feature_mask] - X_attacks[:, ~ds.feature_mask]).sum()
print(f"Constraint enforcement: {'PASSED' if immutable_perturbation < 1e-7 else 'FAILED'}")
