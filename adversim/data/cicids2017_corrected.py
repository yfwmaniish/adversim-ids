"""Corrected CICIDS2017 loader (Liu et al., IEEE CNS 2022).

The original CICIDS2017 has documented defects in traffic generation, flow
construction, feature extraction and labelling (Engelen et al. 2021; Liu et
al. 2022; Lanvin et al. 2023). This loader consumes the corrected release
published by DistriNet/KU Leuven, which re-extracts flows from the original
PCAPs with a fixed CICFlowMeter and re-derives the labels.

The corrected release does not have the same schema as the original: it adds
flow identifiers, renames several columns, and carries an extra label column.
Nothing here coerces one schema onto the other. The differences are detected,
recorded in the diagnostics record, and -- critically -- if any feature in the
mutable-feature mask cannot be mapped one-to-one onto the corrected schema,
loading fails with the list of unmapped features instead of guessing.

The mask itself is not redefined here: MUTABLE_RAW_FEATURES is imported from
the original loader and only *matched* against the new column names.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from adversim.data.base import BaseDataset
from adversim.data.cicids2017 import (
    MUTABLE_RAW_FEATURES,
    CSV_FILES as ORIGINAL_CSV_FILES,
)

# Columns the corrected release adds that identify a flow rather than describe
# it. They are dropped before modelling -- an IDS keyed on source IP or
# timestamp would not generalise, and the original 78-feature release does not
# contain them either.
IDENTIFIER_COLS = {
    "id", "Flow ID", "Src IP", "Source IP", "Dst IP", "Destination IP",
    "Src Port", "Source Port", "Timestamp", "Protocol",
    "Attempted Category", "Unnamed: 0",
}

LABEL_COLS = ("Label", "label")

# Name differences between the original CICFlowMeter output and the corrected
# release's fixed extractor. Each entry is a pure naming change for the same
# measured quantity -- singular/plural, word order, or capitalisation -- not a
# semantic remapping, and no values are transformed. Any column that is not
# listed here and not present in both schemas is reported as a genuine schema
# difference rather than being force-fitted.
KNOWN_RENAMES = {
    # -- these four are the only renames that touch the mutable mask --
    "Total Fwd Packet": "Total Fwd Packets",
    "Total Bwd packets": "Total Backward Packets",
    "Total Length of Fwd Packet": "Total Length of Fwd Packets",
    "Total Length of Bwd Packet": "Total Length of Bwd Packets",
    # -- remaining renames affect non-mask features only --
    "Dst Port": "Destination Port",
    "Packet Length Min": "Min Packet Length",
    "Packet Length Max": "Max Packet Length",
    "Fwd Segment Size Avg": "Avg Fwd Segment Size",
    "Bwd Segment Size Avg": "Avg Bwd Segment Size",
    "Fwd Bytes/Bulk Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Packet/Bulk Avg": "Fwd Avg Packets/Bulk",
    "Fwd Bulk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Bytes/Bulk Avg": "Bwd Avg Bytes/Bulk",
    "Bwd Packet/Bulk Avg": "Bwd Avg Packets/Bulk",
    "Bwd Bulk Rate Avg": "Bwd Avg Bulk Rate",
    "FWD Init Win Bytes": "Init_Win_bytes_forward",
    "Bwd Init Win Bytes": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
    "CWR Flag Count": "CWE Flag Count",
}


class SchemaMappingError(RuntimeError):
    """Raised when the mutable-feature mask cannot be mapped onto the schema."""


class CICIDS2017CorrectedDataset(BaseDataset):
    """Corrected CICIDS2017 (Liu et al. CNS 2022) with schema verification.

    Preprocessing is deliberately identical to the original loader --
    numeric coercion, infinity replaced by the column's finite max, NaN rows
    dropped, stratified 80/20 split, MinMaxScaler fitted on train only -- so
    that a difference between the two datasets is attributable to the data
    rather than to the pipeline.
    """

    def __init__(
        self,
        data_root: str | Path = "Datasets",
        subdir: str = "cicids2017_improved",
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        super().__init__(data_root)
        self._subdir = subdir
        self._test_size = test_size
        self._random_state = random_state
        self._processed_feature_names: list[str] = []
        self._mutable_names: list[str] = []
        self._scaler = MinMaxScaler()
        self._diagnostics: dict = {}

    @property
    def cache_dir(self) -> Path:
        return Path("data/processed/cicids2017_corrected")

    @property
    def source_dir(self) -> Path:
        return self.data_root / self._subdir

    # ------------------------------------------------------------------ #

    def _discover_csvs(self) -> list[Path]:
        if not self.source_dir.exists():
            raise FileNotFoundError(
                f"Corrected CICIDS2017 directory not found: {self.source_dir}. "
                "Run scripts/fetch_datasets.py --what cicids2017-corrected"
            )
        csvs = sorted(p for p in self.source_dir.rglob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV files under {self.source_dir}")
        return csvs

    @staticmethod
    def _original_feature_names() -> list[str]:
        """Feature names of the original release, from its own schema."""
        return list(_ORIGINAL_SCHEMA)

    def _align_columns(self, cols: list[str]) -> tuple[list[str], dict]:
        """Apply known renames; return aligned names and the rename record."""
        applied = {}
        aligned = []
        for c in cols:
            if c in KNOWN_RENAMES:
                applied[c] = KNOWN_RENAMES[c]
                aligned.append(KNOWN_RENAMES[c])
            else:
                aligned.append(c)
        return aligned, applied

    def load_and_preprocess(self) -> None:
        if self.load_processed(self.cache_dir):
            self._load_meta(self.cache_dir)
            if self._processed_feature_names:
                return

        csvs = self._discover_csvs()
        frames = []
        per_file = {}
        for path in csvs:
            df = pd.read_csv(path, low_memory=False)
            df.columns = df.columns.str.strip()
            per_file[path.name] = {
                "rows": int(len(df)), "cols": int(df.shape[1]),
            }
            frames.append(df)

        # Refuse to proceed if the release is internally inconsistent.
        col_sets = {tuple(f.columns) for f in frames}
        if len(col_sets) > 1:
            raise SchemaMappingError(
                "corrected CICIDS2017 CSVs do not share a single schema; "
                f"found {len(col_sets)} distinct column layouts across "
                f"{len(frames)} files -- refusing to concatenate"
            )

        df_all = pd.concat(frames, axis=0, ignore_index=True)
        del frames
        raw_cols = list(df_all.columns)

        # ---- labels ----
        label_col = next((c for c in LABEL_COLS if c in df_all.columns), None)
        if label_col is None:
            raise SchemaMappingError(
                f"no label column found in corrected CICIDS2017; "
                f"looked for {LABEL_COLS}, columns are {raw_cols[:20]}..."
            )
        label_values = df_all[label_col].astype(str).str.strip()
        label_counts = label_values.value_counts().to_dict()
        # Class handling is identical to the original loader: anything that is
        # not BENIGN is an attack. The corrected release adds "- Attempted"
        # variants for attacks that did not succeed; folding them into the
        # attack class is what the original rule does, so it is kept for
        # parity. The count is recorded so the alternative (dropping them, or
        # relabelling them benign) can be assessed without a rerun.
        attempted = int(label_values.str.contains("Attempted", case=False).sum())
        y_all = (label_values.str.upper() != "BENIGN").astype(np.int32).values

        # ---- drop identifiers and label, then align names ----
        drop = [c for c in df_all.columns
                if c in IDENTIFIER_COLS or c in LABEL_COLS]
        df_all = df_all.drop(columns=drop)
        aligned, renames_applied = self._align_columns(list(df_all.columns))
        df_all.columns = aligned

        # ---- schema diff against the original release ----
        original = self._original_feature_names()
        new_cols = list(df_all.columns)
        only_in_new = [c for c in new_cols if c not in original]
        only_in_original = [c for c in original if c not in new_cols]
        schema_diff = {
            "n_features_original": len(original),
            "n_features_corrected": len(new_cols),
            "identifier_columns_dropped": drop,
            "renames_applied": renames_applied,
            "present_in_corrected_only": only_in_new,
            "present_in_original_only": only_in_original,
            "order_matches_original": new_cols == original,
        }

        # ---- map the mutable mask onto the corrected schema ----
        mapped, unmapped = [], []
        for feat in MUTABLE_RAW_FEATURES:
            if feat in new_cols:
                mapped.append(feat)
            else:
                unmapped.append(feat)
        if unmapped:
            raise SchemaMappingError(
                "the mutable-feature mask cannot be mapped one-to-one onto the "
                "corrected CICIDS2017 schema.\n"
                f"  unmapped mask features ({len(unmapped)}/"
                f"{len(MUTABLE_RAW_FEATURES)}): {unmapped}\n"
                f"  columns present only in the corrected release: {only_in_new}\n"
                f"  columns present only in the original release: {only_in_original}\n"
                "Refusing to guess a mapping. Extend KNOWN_RENAMES in "
                "adversim/data/cicids2017_corrected.py only if a rename is "
                "documented by the dataset authors."
            )

        # ---- preprocessing, identical to the original loader ----
        df_all = df_all.apply(pd.to_numeric, errors="coerce")
        for col in df_all.columns:
            finite_max = df_all[col][np.isfinite(df_all[col])].max()
            df_all[col] = df_all[col].replace([np.inf, -np.inf], finite_max)

        valid_mask = ~df_all.isna().any(axis=1)
        n_dropped = int((~valid_mask).sum())
        df_all = df_all[valid_mask].reset_index(drop=True)
        y_all = y_all[valid_mask.values]

        self._processed_feature_names = list(df_all.columns)

        X_train, X_test, y_train, y_test = train_test_split(
            df_all.values, y_all,
            test_size=self._test_size,
            random_state=self._random_state,
            stratify=y_all,
        )
        del df_all

        X_train = self._scaler.fit_transform(X_train).astype(np.float32)
        X_test = self._scaler.transform(X_test).astype(np.float32)
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

        mask = np.zeros(X_train.shape[1], dtype=bool)
        for feat in mapped:
            mask[self._processed_feature_names.index(feat)] = True
        self._mutable_names = [
            self._processed_feature_names[i] for i in range(len(mask)) if mask[i]
        ]

        self._X_train = X_train
        self._X_test = X_test
        self._y_train = y_train.astype(np.int32)
        self._y_test = y_test.astype(np.int32)
        self._feature_mask = mask

        self._diagnostics = {
            "dataset": "cicids2017-corrected",
            "split": "random",
            "source": str(self.source_dir),
            "source_files": per_file,
            "raw_columns": raw_cols,
            "schema_diff_vs_original": schema_diff,
            "mask_mapping": {
                "requested": list(MUTABLE_RAW_FEATURES),
                "mapped": mapped,
                "unmapped": unmapped,
                "n_mapped": len(mapped),
                "n_requested": len(MUTABLE_RAW_FEATURES),
            },
            "rows_dropped_nan": n_dropped,
            "label_counts": label_counts,
            "class_handling": {
                "rule": "label != BENIGN -> attack (identical to the original loader)",
                "attempted_labelled_flows": attempted,
                "note": (
                    "'- Attempted' flows are counted as attacks by the shared "
                    "rule. Liu et al. leave this choice to the user; it is "
                    "recorded rather than decided silently."
                ),
            },
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_features": int(X_train.shape[1]),
            "n_mutable": int(mask.sum()),
            "train_attack_ratio": round(float(self._y_train.mean()), 6),
            "test_attack_ratio": round(float(self._y_test.mean()), 6),
        }

        self.save_processed(self.cache_dir)
        self._save_meta(self.cache_dir)

    # ------------------------------------------------------------------ #

    def _save_meta(self, output_dir: Path | str) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "meta.json").write_text(
            json.dumps({
                "feature_names": self._processed_feature_names,
                "mutable_names": self._mutable_names,
                "diagnostics": self._diagnostics,
            }, indent=2),
            encoding="utf-8",
        )

    def _load_meta(self, output_dir: Path | str) -> None:
        p = Path(output_dir) / "meta.json"
        if not p.exists():
            return
        meta = json.loads(p.read_text(encoding="utf-8"))
        self._processed_feature_names = meta.get("feature_names", [])
        self._mutable_names = meta.get("mutable_names", [])
        self._diagnostics = meta.get("diagnostics", {})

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


# Schema of the original release (78 features, Label excluded), used only as
# the reference side of the schema diff.
_ORIGINAL_SCHEMA = [
    "Destination Port", "Flow Duration", "Total Fwd Packets",
    "Total Backward Packets", "Total Length of Fwd Packets",
    "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total",
    "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max",
    "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags",
    "Bwd URG Flags", "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s",
    "Bwd Packets/s", "Min Packet Length", "Max Packet Length",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size",
    "Avg Bwd Segment Size", "Fwd Header Length.1", "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate", "Subflow Fwd Packets",
    "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd",
    "min_seg_size_forward", "Active Mean", "Active Std", "Active Max",
    "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]


if __name__ == "__main__":
    ds = CICIDS2017CorrectedDataset()
    ds.load_and_preprocess()
    print(f"X_train: {ds.X_train.shape}  X_test: {ds.X_test.shape}")
    print(f"Features: {ds.n_features}  Mutable: {ds.n_mutable}")
    print(json.dumps(ds.diagnostics.get("schema_diff_vs_original", {}), indent=2))
    print(json.dumps(ds.diagnostics.get("mask_mapping", {}), indent=2))
