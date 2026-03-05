"""CICIDS2017 dataset loader and preprocessor."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from adversim.data.base import BaseDataset

# Files to load (Mon-Fri)
CSV_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

# Features that can be perturbed without breaking flow semantics
MUTABLE_RAW_FEATURES = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
]


class CICIDS2017Dataset(BaseDataset):
    """CICIDS2017 network intrusion detection dataset.

    Loads all 8 CSV files (Mon-Fri), handles infinity values, drops NaN rows,
    normalizes with MinMaxScaler to [0,1], and builds a mutable feature mask.
    """

    def __init__(self, data_root: str | Path = "Datasets"):
        super().__init__(data_root)
        self._processed_feature_names: list[str] = []
        self._mutable_names: list[str] = []
        self._scaler = MinMaxScaler()

    def load_and_preprocess(self) -> None:
        cache_dir = Path("data/processed/cicids2017")
        if self.load_processed(cache_dir):
            self._processed_feature_names = [
                f"feature_{i}" for i in range(self._X_train.shape[1])
            ]
            return

        frames = []
        data_dir = self.data_root / "archive (1)"
        for csv_file in CSV_FILES:
            filepath = data_dir / csv_file
            if not filepath.exists():
                raise FileNotFoundError(f"CICIDS2017 file not found: {filepath}")
            df = pd.read_csv(filepath, encoding="utf-8", low_memory=False)
            # Strip whitespace from column names
            df.columns = df.columns.str.strip()
            frames.append(df)

        df_all = pd.concat(frames, axis=0, ignore_index=True)

        # Extract labels before dropping
        label_col = "Label"
        y_all = (df_all[label_col] != "BENIGN").astype(np.int32).values
        df_all = df_all.drop(columns=[label_col])

        # Convert all columns to numeric, coerce errors to NaN
        df_all = df_all.apply(pd.to_numeric, errors="coerce")

        # Replace infinity with column max (finite values only)
        for col in df_all.columns:
            finite_max = df_all[col][np.isfinite(df_all[col])].max()
            df_all[col] = df_all[col].replace([np.inf, -np.inf], finite_max)

        # Drop rows with NaN
        valid_mask = ~df_all.isna().any(axis=1)
        df_all = df_all[valid_mask].reset_index(drop=True)
        y_all = y_all[valid_mask.values]

        self._processed_feature_names = list(df_all.columns)

        # Train/test split (80/20 stratified)
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            df_all.values, y_all,
            test_size=0.2, random_state=42, stratify=y_all,
        )

        # Normalize
        X_train = self._scaler.fit_transform(X_train).astype(np.float32)
        X_test = self._scaler.transform(X_test).astype(np.float32)

        # Replace any remaining NaN/Inf from scaling
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

        # Build mutable feature mask
        mask = np.zeros(X_train.shape[1], dtype=bool)
        for feat in MUTABLE_RAW_FEATURES:
            if feat in self._processed_feature_names:
                idx = self._processed_feature_names.index(feat)
                mask[idx] = True

        self._mutable_names = [
            self._processed_feature_names[i]
            for i in range(len(mask))
            if mask[i]
        ]

        self._X_train = X_train
        self._X_test = X_test
        self._y_train = y_train.astype(np.int32)
        self._y_test = y_test.astype(np.int32)
        self._feature_mask = mask

        self.save_processed(cache_dir)

    @property
    def feature_names(self) -> list[str]:
        if not self._processed_feature_names:
            raise RuntimeError("Call load_and_preprocess() first.")
        return self._processed_feature_names

    @property
    def mutable_feature_names(self) -> list[str]:
        if not self._mutable_names:
            raise RuntimeError("Call load_and_preprocess() first.")
        return self._mutable_names


if __name__ == "__main__":
    ds = CICIDS2017Dataset()
    ds.load_and_preprocess()
    print(f"X_train: {ds.X_train.shape}  X_test: {ds.X_test.shape}")
    print(f"y_train: {ds.y_train.shape}  attack ratio: {ds.y_train.mean():.2%}")
    print(f"Features: {ds.n_features}  Mutable: {ds.n_mutable}")
    print(f"NaN check: {np.isnan(ds.X_train).sum()}")
    print(f"Inf check: {np.isinf(ds.X_train).sum()}")
