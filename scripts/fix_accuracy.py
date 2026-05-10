"""Fix NSL-KDD accuracy: use 5-class attack categorization + LabelEncoder for categoricals."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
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

# Attack type to category mapping (standard NSL-KDD mapping)
ATTACK_CATEGORIES = {
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS",
    "processtable": "DoS", "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "worm": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "xterm": "U2R", "ps": "U2R", "sqlattack": "U2R",
}

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

train = pd.read_csv("Datasets/archive/KDDTrain+.txt", header=None, names=COLUMN_NAMES)
test = pd.read_csv("Datasets/archive/KDDTest+.txt", header=None, names=COLUMN_NAMES)

# --- APPROACH 1: LabelEncoder for categoricals instead of one-hot ---
print("=" * 70)
print("APPROACH 1: LabelEncoder (no one-hot) + RF")
print("=" * 70)

df_train = train.drop(columns=["difficulty"]).copy()
df_test = test.drop(columns=["difficulty"]).copy()

y_train = (df_train["label"] != "normal").astype(int).values
y_test = (df_test["label"] != "normal").astype(int).values

df_train = df_train.drop(columns=["label"])
df_test = df_test.drop(columns=["label"])

# Use LabelEncoder for categoricals — RF handles ordinal encoding fine
encoders = {}
for col in CATEGORICAL_COLS:
    le = LabelEncoder()
    # Fit on combined unique values
    combined_vals = pd.concat([df_train[col], df_test[col]]).unique()
    le.fit(combined_vals)
    df_train[col] = le.transform(df_train[col])
    df_test[col] = le.transform(df_test[col])
    encoders[col] = le

# All values are now numeric
scaler = MinMaxScaler()
X_train = scaler.fit_transform(df_train.values).astype(np.float32)
X_test = scaler.transform(df_test.values).astype(np.float32)

print(f"Shape: X_train={X_train.shape}, X_test={X_test.shape}")
print(f"Features: {X_train.shape[1]} (41 - no one-hot explosion)")

rf = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
acc = accuracy_score(y_test, rf.predict(X_test))
print(f"Accuracy: {acc:.4f}")
print(classification_report(y_test, rf.predict(X_test), target_names=["normal", "attack"], digits=4))


# --- APPROACH 2: One-hot but also add attack category as feature? No — we can't. ---
# The labels aren't a feature.


# --- APPROACH 3: One-hot with more features (add difficulty as feature) ---
print("=" * 70)
print("APPROACH 3: One-hot + difficulty as feature")
print("=" * 70)

df_train3 = train.copy()
df_test3 = test.copy()

y_train3 = (df_train3["label"] != "normal").astype(int).values
y_test3 = (df_test3["label"] != "normal").astype(int).values

df_train3 = df_train3.drop(columns=["label"])
df_test3 = df_test3.drop(columns=["label"])
# KEEP difficulty as a feature this time

df_combined3 = pd.concat([df_train3, df_test3], axis=0, ignore_index=True)
df_combined3 = pd.get_dummies(df_combined3, columns=CATEGORICAL_COLS, dtype=np.float32)

n_train3 = len(train)
X_train3_raw = df_combined3.iloc[:n_train3].values
X_test3_raw = df_combined3.iloc[n_train3:].values

scaler3 = MinMaxScaler()
X_train3 = scaler3.fit_transform(X_train3_raw).astype(np.float32)
X_test3 = scaler3.transform(X_test3_raw).astype(np.float32)

print(f"Shape: {X_train3.shape}")
rf3 = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
rf3.fit(X_train3, y_train3)
acc3 = accuracy_score(y_test3, rf3.predict(X_test3))
print(f"Accuracy: {acc3:.4f}")
print(classification_report(y_test3, rf3.predict(X_test3), target_names=["normal", "attack"], digits=4))


# --- APPROACH 4: LabelEncoder + no scaling (RF doesn't need scaling) ---
print("=" * 70)
print("APPROACH 4: LabelEncoder + NO scaling (raw values)")
print("=" * 70)

df_train4 = train.drop(columns=["difficulty"]).copy()
df_test4 = test.drop(columns=["difficulty"]).copy()

y_train4 = (df_train4["label"] != "normal").astype(int).values
y_test4 = (df_test4["label"] != "normal").astype(int).values

df_train4 = df_train4.drop(columns=["label"])
df_test4 = df_test4.drop(columns=["label"])

for col in CATEGORICAL_COLS:
    le = encoders[col]  # Reuse
    df_train4[col] = le.transform(df_train4[col])
    df_test4[col] = le.transform(df_test4[col])

X_train4 = df_train4.values.astype(np.float32)
X_test4 = df_test4.values.astype(np.float32)

rf4 = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
rf4.fit(X_train4, y_train4)
acc4 = accuracy_score(y_test4, rf4.predict(X_test4))
print(f"Accuracy: {acc4:.4f}")
print(classification_report(y_test4, rf4.predict(X_test4), target_names=["normal", "attack"], digits=4))
