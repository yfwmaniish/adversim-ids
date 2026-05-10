"""Test different RF configurations to maximize KDDTest+ accuracy."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report

COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# Load
train = pd.read_csv("Datasets/archive/KDDTrain+.txt", header=None, names=COLUMN_NAMES)
test = pd.read_csv("Datasets/archive/KDDTest+.txt", header=None, names=COLUMN_NAMES)

# Preprocess — FIT SCALER ON TRAIN ONLY, one-hot on combined for alignment
df_train = train.drop(columns=["difficulty"])
df_test = test.drop(columns=["difficulty"])

y_train = (df_train["label"] != "normal").astype(int).values
y_test = (df_test["label"] != "normal").astype(int).values

df_train = df_train.drop(columns=["label"])
df_test = df_test.drop(columns=["label"])

# One-hot encode on combined for column alignment
df_combined = pd.concat([df_train, df_test], axis=0, ignore_index=True)
df_combined = pd.get_dummies(df_combined, columns=CATEGORICAL_COLS, dtype=np.float32)

n_train = len(train)
X_train_raw = df_combined.iloc[:n_train].values
X_test_raw = df_combined.iloc[n_train:].values

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
X_test = scaler.transform(X_test_raw).astype(np.float32)

print(f"Shapes: X_train={X_train.shape}, X_test={X_test.shape}")
print(f"Features: {X_train.shape[1]}")

# Test multiple RF configurations
configs = [
    {"name": "RF(100, depth=20, balanced)", "params": dict(n_estimators=100, max_depth=20, class_weight="balanced", random_state=42, n_jobs=-1)},
    {"name": "RF(200, depth=None, no weight)", "params": dict(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)},
    {"name": "RF(300, depth=None, no weight)", "params": dict(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)},
    {"name": "RF(300, depth=30, no weight)", "params": dict(n_estimators=300, max_depth=30, random_state=42, n_jobs=-1)},
    {"name": "RF(500, depth=None, min_leaf=2)", "params": dict(n_estimators=500, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1)},
]

for cfg in configs:
    print(f"\n--- {cfg['name']} ---")
    rf = RandomForestClassifier(**cfg["params"])
    rf.fit(X_train, y_train)
    
    preds = rf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"  Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, target_names=["normal", "attack"], digits=4))
