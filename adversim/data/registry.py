"""Dataset/protocol selection shared by the CLI, configs and scripts.

Keeps the ``--dataset`` / ``--split`` vocabulary in one place so every entry
point resolves the same names to the same loader.
"""

from pathlib import Path

DATASETS = ("nsl-kdd", "cicids2017", "cicids2017-corrected")
SPLITS = ("random", "official")

# Which protocols each dataset actually ships. CICIDS2017 (original and
# corrected alike) has no vendor-supplied train/test partition, so "official"
# is not a meaningful option there and is rejected rather than silently
# falling back to a random split.
SUPPORTED_SPLITS = {
    "nsl-kdd": ("random", "official"),
    "cicids2017": ("random",),
    "cicids2017-corrected": ("random",),
}


def build_dataset(dataset: str, split: str = "random", **kwargs):
    """Return an unloaded dataset instance for (dataset, split).

    Call ``load_and_preprocess()`` on the result. Raises ValueError for an
    unknown name or an unsupported dataset/split pairing.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    allowed = SUPPORTED_SPLITS[dataset]
    if split not in allowed:
        raise ValueError(
            f"dataset {dataset!r} does not define a {split!r} split "
            f"(supported: {allowed}). CICIDS2017 ships no official train/test "
            "partition, so only the random protocol is available for it."
        )

    if dataset == "nsl-kdd":
        from adversim.data.nslkdd import NSLKDDDataset
        return NSLKDDDataset(split=split, **kwargs)
    if dataset == "cicids2017":
        from adversim.data.cicids2017 import CICIDS2017Dataset
        return CICIDS2017Dataset(**kwargs)
    from adversim.data.cicids2017_corrected import CICIDS2017CorrectedDataset
    return CICIDS2017CorrectedDataset(**kwargs)


def combo_slug(dataset: str, split: str) -> str:
    """Filesystem-safe identifier for a (dataset, protocol) combination."""
    return f"{dataset.replace('-', '')}_{split}"


def model_path(dataset: str, split: str, model: str, seed: int | None = None,
               root: str | Path = "models/saved") -> Path:
    """Where a trained checkpoint for this combination lives.

    The original ``rf_nslkdd.pkl`` / ``mlp_nslkdd.pt`` names are kept for
    nsl-kdd + random + seed 0 so existing artefacts and scripts still resolve.
    """
    root = Path(root)
    ext = ".pkl" if model == "rf" else ".pt"
    if dataset == "nsl-kdd" and split == "random" and seed in (None, 0):
        return root / f"{model}_nslkdd{ext}"
    slug = combo_slug(dataset, split)
    suffix = "" if seed is None else f"_seed{seed}"
    return root / f"{model}_{slug}{suffix}{ext}"
