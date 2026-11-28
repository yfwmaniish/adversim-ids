"""NSL-KDD dataset loader and preprocessor.

Two evaluation protocols are supported, selected with ``split``:

``split="random"`` (default, the original protocol)
    Split KDDTrain+ 80/20 for train/test. The IDS is evaluated on the same
    attack families it was trained on. This is what every result prior to
    the KDDTest+ work used, and it is preserved bit-for-bit.

``split="official"``
    Train on KDDTrain+, test on the shipped KDDTest+ partition. KDDTest+
    contains attack types absent from the training set, so this measures
    generalisation rather than in-distribution fit. Accuracy is expected to
    be far lower (the literature reports roughly 70-85%); that drop is the
    point of the protocol, not a defect.

The MinMaxScaler is fitted on the training partition only in both protocols.
The one-hot encoder is fitted on the training partition only in the *official*
protocol. In the *random* protocol it is fitted on all of KDDTrain+ before the
split, preserved from the original pipeline, so the held-out fold contributes
its categorical levels to the encoder vocabulary. Categorical values that
appear in the test partition but not in the training partition are encoded as
all-zero across that categorical block -- rows are never dropped -- and every
such value is recorded in the diagnostics record so the effect is visible
rather than silent. scripts/encoder_counterfactual.py measures the consequence
for the random protocol: one level on one row, no change to any prediction.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from adversim.data.base import BaseDataset

# KDD99 / NSL-KDD column names (41 features + label + difficulty)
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

# Features that can be perturbed without breaking protocol semantics
MUTABLE_RAW_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
]

# Categorical columns to one-hot encode
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

TRAIN_FILE = "KDDTrain+.txt"
TEST_FILE = "KDDTest+.txt"

VALID_SPLITS = ("random", "official")


class NSLKDDDataset(BaseDataset):
    """NSL-KDD network intrusion detection dataset.

    One-hot encodes categoricals, normalises with MinMaxScaler, and builds a
    mutable feature mask for constraint enforcement. See the module docstring
    for the two evaluation protocols.
    """

    def __init__(
        self,
        data_root: str | Path = "Datasets",
        test_size: float = 0.2,
        split: str = "random",
        random_state: int = 42,
    ):
        if split not in VALID_SPLITS:
            raise ValueError(
                f"split must be one of {VALID_SPLITS}, got {split!r}"
            )
        super().__init__(data_root)
        self._processed_feature_names: list[str] = []
        self._mutable_names: list[str] = []
        self._scaler = MinMaxScaler()
        self._test_size = test_size
        self._split = split
        self._random_state = random_state
        self._diagnostics: dict = {}

    # ------------------------------------------------------------------ #
    # paths
    # ------------------------------------------------------------------ #

    @property
    def split(self) -> str:
        return self._split

    @property
    def cache_dir(self) -> Path:
        # The random-split cache keeps its historical path so previously
        # generated artefacts stay valid.
        if self._split == "random":
            return Path("data/processed/nslkdd")
        return Path(f"data/processed/nslkdd_{self._split}")

    def _load_raw(self, filename: str) -> pd.DataFrame:
        filepath = self.data_root / "archive" / filename
        if not filepath.exists():
            raise FileNotFoundError(f"NSL-KDD file not found: {filepath}")
        return pd.read_csv(filepath, header=None, names=COLUMN_NAMES)

    @staticmethod
    def _split_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Drop difficulty, peel off binary labels (normal=0, attack=1)."""
        df = df.drop(columns=["difficulty"])
        y = (df["label"] != "normal").astype(np.int32).values
        df = df.drop(columns=["label"])
        return df, y

    # ------------------------------------------------------------------ #
    # preprocessing
    # ------------------------------------------------------------------ #

    def load_and_preprocess(self) -> None:
        if self.load_processed(self.cache_dir):
            self._load_meta(self.cache_dir)
            if self._processed_feature_names:
                return
            # Cache predates the metadata sidecar -- rebuild names from source.
            self._rebuild_feature_names()
            return

        if self._split == "random":
            self._preprocess_random()
        else:
            self._preprocess_official()

        self.save_processed(self.cache_dir)
        self._save_meta(self.cache_dir)

    def _preprocess_random(self) -> None:
        """Original protocol: stratified 80/20 split of KDDTrain+."""
        df_full = self._load_raw(TRAIN_FILE)
        df_full, y_all = self._split_labels(df_full)

        # One-hot encode on full KDDTrain+ for column consistency.
        df_full = pd.get_dummies(df_full, columns=CATEGORICAL_COLS, dtype=np.float32)
        self._processed_feature_names = list(df_full.columns)

        X_all = df_full.values
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_all, y_all,
            test_size=self._test_size,
            random_state=self._random_state,
            stratify=y_all,
        )

        # Fit scaler on TRAIN ONLY, transform both.
        X_train = self._scaler.fit_transform(X_train_raw).astype(np.float32)
        X_test = self._scaler.transform(X_test_raw).astype(np.float32)

        # The encoder was fitted before the split, so levels the training fold
        # never sees still have a column; it is simply all-zero in train.
        unseen: dict[str, dict] = {}
        cols = self._processed_feature_names
        for col in CATEGORICAL_COLS:
            block = [k for k, n in enumerate(cols) if n.startswith(f"{col}_")]
            tr = X_train_raw[:, block].sum(axis=0)
            te = X_test_raw[:, block].sum(axis=0)
            hit = [k for k in range(len(block)) if tr[k] == 0 and te[k] > 0]
            affected = (
                int((X_test_raw[:, [block[k] for k in hit]] > 0).any(axis=1).sum())
                if hit else 0
            )
            unseen[col] = {
                "values_in_test_not_in_train": sorted(
                    cols[block[k]][len(col) + 1:] for k in hit
                ),
                "n_rows_affected": affected,
                "pct_rows_affected": round(100 * affected / len(X_test_raw), 4),
                "n_levels_train": int((tr > 0).sum()),
                "n_levels_test": int((te > 0).sum()),
                "levels_in_train_not_in_test": int(((tr > 0) & (te == 0)).sum()),
            }

        self._finalise(X_train, X_test, y_train, y_test)
        self._diagnostics = {
            "dataset": "nsl-kdd",
            "split": "random",
            "train_source": TRAIN_FILE,
            "test_source": f"{TRAIN_FILE} (held-out {self._test_size:.0%})",
            "encoder_fitted_on": (
                "full KDDTrain+ before the split -- preserved from the "
                "original pipeline; note the held-out fold contributes its "
                "categorical levels to the encoder vocabulary"
            ),
            "unseen_categoricals": unseen,
            **self._common_diagnostics(),
        }

    def _preprocess_official(self) -> None:
        """Official protocol: KDDTrain+ for training, KDDTest+ for evaluation."""
        df_train = self._load_raw(TRAIN_FILE)
        df_test = self._load_raw(TEST_FILE)

        train_labels = df_train["label"].value_counts().to_dict()
        test_labels = df_test["label"].value_counts().to_dict()

        df_train, y_train = self._split_labels(df_train)
        df_test, y_test = self._split_labels(df_test)

        # Record categorical levels present in KDDTest+ but not KDDTrain+
        # *before* encoding, so nothing is lost silently.
        unseen: dict[str, dict] = {}
        for col in CATEGORICAL_COLS:
            train_vals = set(df_train[col].unique())
            test_vals = set(df_test[col].unique())
            missing = sorted(test_vals - train_vals)
            affected = int(df_test[col].isin(missing).sum()) if missing else 0
            unseen[col] = {
                "values_in_test_not_in_train": missing,
                "n_rows_affected": affected,
                "pct_rows_affected": round(100 * affected / len(df_test), 4),
                "n_levels_train": len(train_vals),
                "n_levels_test": len(test_vals),
                "levels_in_train_not_in_test": len(train_vals - test_vals),
            }

        # Encoder is fitted on the TRAINING partition only; the test frame is
        # reindexed onto the training columns. Unseen levels therefore encode
        # as all-zero across their categorical block. No row is dropped.
        df_train_enc = pd.get_dummies(
            df_train, columns=CATEGORICAL_COLS, dtype=np.float32
        )
        self._processed_feature_names = list(df_train_enc.columns)

        df_test_enc = pd.get_dummies(
            df_test, columns=CATEGORICAL_COLS, dtype=np.float32
        )
        dropped_cols = [
            c for c in df_test_enc.columns
            if c not in self._processed_feature_names
        ]
        df_test_enc = df_test_enc.reindex(
            columns=self._processed_feature_names, fill_value=np.float32(0.0)
        ).astype(np.float32)

        all_zero_rows = int(
            sum(
                (df_test_enc[[c for c in self._processed_feature_names
                              if c.startswith(f"{col}_")]].sum(axis=1) == 0).sum()
                for col in CATEGORICAL_COLS
            )
        )

        # Fit scaler on TRAIN ONLY, apply unchanged to KDDTest+.
        X_train = self._scaler.fit_transform(df_train_enc.values).astype(np.float32)
        X_test = self._scaler.transform(df_test_enc.values).astype(np.float32)

        self._finalise(X_train, X_test, y_train, y_test)
        self._diagnostics = {
            "dataset": "nsl-kdd",
            "split": "official",
            "train_source": TRAIN_FILE,
            "test_source": TEST_FILE,
            "encoder_fitted_on": "KDDTrain+ only (test reindexed onto train columns)",
            "unseen_categoricals": unseen,
            "encoded_columns_dropped_from_test": dropped_cols,
            "test_rows_with_all_zero_categorical_block": all_zero_rows,
            "n_label_types_train": len(train_labels),
            "n_label_types_test": len(test_labels),
            "label_types_in_test_not_in_train": sorted(
                set(test_labels) - set(train_labels)
            ),
            **self._common_diagnostics(),
        }

    def _finalise(self, X_train, X_test, y_train, y_test) -> None:
        """Build the mask and store arrays. Shared by both protocols."""
        mask = np.zeros(X_train.shape[1], dtype=bool)
        unmapped = []
        for feat in MUTABLE_RAW_FEATURES:
            if feat in self._processed_feature_names:
                mask[self._processed_feature_names.index(feat)] = True
            else:
                unmapped.append(feat)
        if unmapped:
            raise ValueError(
                "mutable-feature mask could not be mapped onto the NSL-KDD "
                f"schema; missing columns: {unmapped}"
            )

        self._mutable_names = [
            self._processed_feature_names[i] for i in range(len(mask)) if mask[i]
        ]
        self._X_train = X_train
        self._X_test = X_test
        self._y_train = np.asarray(y_train, dtype=np.int32)
        self._y_test = np.asarray(y_test, dtype=np.int32)
        self._feature_mask = mask

    def _common_diagnostics(self) -> dict:
        """Shape, class balance, mask mapping, and scaler range overflow."""
        X_test = self._X_test
        below = int((X_test < 0.0).sum())
        above = int((X_test > 1.0).sum())
        mut = self._feature_mask
        mut_below = int((X_test[:, mut] < 0.0).sum())
        mut_above = int((X_test[:, mut] > 1.0).sum())
        rows_oob = int(((X_test < 0.0) | (X_test > 1.0)).any(axis=1).sum())
        rows_oob_mut = int(
            ((X_test[:, mut] < 0.0) | (X_test[:, mut] > 1.0)).any(axis=1).sum()
        )
        return {
            "n_train": int(len(self._X_train)),
            "n_test": int(len(X_test)),
            "n_features": int(self._X_train.shape[1]),
            "n_mutable": int(mut.sum()),
            "mutable_features": list(self._mutable_names),
            "unmapped_mask_features": [],
            "train_attack_ratio": round(float(self._y_train.mean()), 6),
            "test_attack_ratio": round(float(self._y_test.mean()), 6),
            "scaled_test_out_of_range": {
                "note": (
                    "MinMaxScaler is fitted on train, so test values may fall "
                    "outside [0,1]. apply_constraint_mask clips to [0,1], which "
                    "moves such features even under a zero perturbation. The "
                    "null-attack control in the benchmark quantifies this."
                ),
                "values_below_0": below,
                "values_above_1": above,
                "rows_affected": rows_oob,
                "pct_rows_affected": round(100 * rows_oob / len(X_test), 4),
                "mutable_values_below_0": mut_below,
                "mutable_values_above_1": mut_above,
                "mutable_rows_affected": rows_oob_mut,
                "pct_mutable_rows_affected": round(
                    100 * rows_oob_mut / len(X_test), 4
                ),
                "test_max": round(float(X_test.max()), 6),
                "test_min": round(float(X_test.min()), 6),
            },
        }

    # ------------------------------------------------------------------ #
    # metadata sidecar
    # ------------------------------------------------------------------ #

    def _save_meta(self, output_dir: Path | str) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "meta.json").write_text(
            json.dumps(
                {
                    "split": self._split,
                    "feature_names": self._processed_feature_names,
                    "mutable_names": self._mutable_names,
                    "diagnostics": self._diagnostics,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _load_meta(self, output_dir: Path | str) -> None:
        meta_path = Path(output_dir) / "meta.json"
        if not meta_path.exists():
            return
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._processed_feature_names = meta.get("feature_names", [])
        self._mutable_names = meta.get("mutable_names", [])
        self._diagnostics = meta.get("diagnostics", {})

    def _rebuild_feature_names(self) -> None:
        """Rebuild feature names from a re-read of the training partition."""
        df = self._load_raw(TRAIN_FILE)
        df = df.drop(columns=["difficulty", "label"])
        df = pd.get_dummies(df, columns=CATEGORICAL_COLS, dtype=np.float32)
        self._processed_feature_names = list(df.columns)
        if self._feature_mask is not None:
            self._mutable_names = [
                self._processed_feature_names[i]
                for i in range(len(self._feature_mask))
                if self._feature_mask[i]
            ]

    # ------------------------------------------------------------------ #
    # accessors
    # ------------------------------------------------------------------ #

    @property
    def diagnostics(self) -> dict:
        return self._diagnostics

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
    import sys

    split = sys.argv[1] if len(sys.argv) > 1 else "random"
    ds = NSLKDDDataset(split=split)
    ds.load_and_preprocess()
    print(f"split={ds.split}")
    print(f"X_train: {ds.X_train.shape}  X_test: {ds.X_test.shape}")
    print(f"y_train: {ds.y_train.shape}  attack ratio: {ds.y_train.mean():.2%}")
    print(f"y_test:  {ds.y_test.shape}  attack ratio: {ds.y_test.mean():.2%}")
    print(f"Features: {ds.n_features}  Mutable: {ds.n_mutable}")
    print(f"NaN check: {np.isnan(ds.X_train).sum()}")
    print(f"Inf check: {np.isinf(ds.X_train).sum()}")
    print(json.dumps(ds.diagnostics, indent=2)[:4000])
