"""Diagnose the NSL-KDD accuracy problem."""
import numpy as np
import pandas as pd
from collections import Counter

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

train = pd.read_csv("Datasets/archive/KDDTrain+.txt", header=None, names=COLUMN_NAMES)
test = pd.read_csv("Datasets/archive/KDDTest+.txt", header=None, names=COLUMN_NAMES)

print("=== DISTRIBUTION ANALYSIS ===")
print(f"\nTrain size: {len(train)}  Test size: {len(test)}")

# Label distributions
print(f"\n--- Train label distribution ---")
train_binary = (train["label"] != "normal")
print(f"  Normal: {(~train_binary).sum()}  Attack: {train_binary.sum()}")
print(f"  Attack ratio: {train_binary.mean():.2%}")

print(f"\n--- Test label distribution ---")
test_binary = (test["label"] != "normal")
print(f"  Normal: {(~test_binary).sum()}  Attack: {test_binary.sum()}")
print(f"  Attack ratio: {test_binary.mean():.2%}")

# Attack type distributions
print(f"\n--- Train attack types (top 10) ---")
train_attacks = train[train["label"] != "normal"]["label"].value_counts().head(10)
print(train_attacks)

print(f"\n--- Test attack types (top 10) ---")
test_attacks = test[test["label"] != "normal"]["label"].value_counts().head(10)
print(test_attacks)

# Novel attack types in test
train_types = set(train["label"].unique())
test_types = set(test["label"].unique())
novel = test_types - train_types
print(f"\n--- Novel attack types in test (NOT in train) ---")
print(f"  Count: {len(novel)}")
if novel:
    for n in sorted(novel):
        count = (test["label"] == n).sum()
        print(f"    {n}: {count} samples")

# Service distribution
train_services = set(train["service"].unique())
test_services = set(test["service"].unique())
novel_services = test_services - train_services
print(f"\n--- Novel services in test ---")
print(f"  Train: {len(train_services)} services, Test: {len(test_services)} services")
print(f"  Novel in test: {len(novel_services)}: {novel_services}")

# Flag distribution
train_flags = set(train["flag"].unique())
test_flags = set(test["flag"].unique())
novel_flags = test_flags - train_flags
print(f"\n--- Novel flags in test ---")
print(f"  Novel: {novel_flags}")

# Now test RF accuracy with own split from KDDTrain+ only
print("\n\n=== CONTROL TEST: Own split from KDDTrain+ ===")
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report

# Preprocess train only
df = train.drop(columns=["difficulty"])
y = (df["label"] != "normal").astype(int).values
df = df.drop(columns=["label"])
df = pd.get_dummies(df, columns=["protocol_type", "service", "flag"], dtype=np.float32)

X = df.values
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = MinMaxScaler()
X_tr = scaler.fit_transform(X_tr)
X_val = scaler.transform(X_val)

rf = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)
acc = accuracy_score(y_val, rf.predict(X_val))
print(f"RF accuracy on KDDTrain+ 80/20 split: {acc:.4f}")
print(classification_report(y_val, rf.predict(X_val), target_names=["normal", "attack"]))

# Now test on actual KDDTest+
print("\n=== RF on actual KDDTest+ ===")
df_test_p = test.drop(columns=["difficulty"])
y_test_true = (df_test_p["label"] != "normal").astype(int).values
df_test_p = df_test_p.drop(columns=["label"])
df_test_p = pd.get_dummies(df_test_p, columns=["protocol_type", "service", "flag"], dtype=np.float32)

# Align columns (test may have columns not in train and vice versa)
missing_in_test = set(df.columns) - set(df_test_p.columns)
extra_in_test = set(df_test_p.columns) - set(df.columns)
print(f"  Missing columns in test: {len(missing_in_test)}")
print(f"  Extra columns in test: {len(extra_in_test)}")
if missing_in_test:
    print(f"    Missing: {missing_in_test}")
if extra_in_test:
    print(f"    Extra: {extra_in_test}")

# Align
for col in missing_in_test:
    df_test_p[col] = 0
df_test_p = df_test_p[df.columns]

X_test_aligned = scaler.transform(df_test_p.values)
acc_test = accuracy_score(y_test_true, rf.predict(X_test_aligned))
print(f"RF accuracy on KDDTest+ (aligned): {acc_test:.4f}")
print(classification_report(y_test_true, rf.predict(X_test_aligned), target_names=["normal", "attack"]))
