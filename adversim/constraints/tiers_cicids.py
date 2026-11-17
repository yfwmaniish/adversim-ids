"""Tiered feature-defensibility classification for CICIDS2017 (corrected release).

This module **records** the paper-2 taxonomy; it does not derive one. The
assignment is used unchanged:

  Tier 1 = 22 features. Imported, not redefined, from
           `adversim.data.cicids2017.MUTABLE_RAW_FEATURES`, exactly as
           `adversim/constraints/tiers.py` imports NSL-KDD's Tier 1. There is no
           second copy of that list anywhere in this module.
  Tier 2 = 16 features. The paper-2 list, stored verbatim below.
  Tier 3 = the remaining 44 of the corrected release's 82 modelling features.
           Defined as the complement, so it cannot drift out of sync with the
           schema: 17 backward-only, 16 bidirectional aggregates, 8 Active/Idle
           timing and 3 structural features.

Verified against the corrected release's schema before use: every Tier 1 and
Tier 2 name matches a modelling column exactly, the two tiers do not overlap,
and 22 + 16 + 44 = 82. `tier_pools_cicids()` re-runs that check on every call
and raises rather than silently drawing from a wrong pool, which is the same
failure mode `tiers.py` guards against.

Names are in the post-rename convention the loader produces, that is after
`KNOWN_RENAMES` maps corrected-release column names onto the original
CICIDS2017 schema. See `adversim/data/cicids2017_corrected.py`.
"""

from adversim.data.cicids2017 import MUTABLE_RAW_FEATURES as TIER1_FEATURES

N_TIER1_EXPECTED = 22
N_TIER2_EXPECTED = 16
N_TIER3_EXPECTED = 44
N_FEATURES_EXPECTED = 82

# ---------------------------------------------------------------------------
# Tier 2, paper-2 assignment, stored verbatim and not reclassified here.
#
# The common property: each is a forward-direction or subflow quantity that the
# attacker's own sending behaviour sets, one step removed from Tier 1's direct
# per-packet quantities. Backward-direction counterparts are Tier 3, because
# they are produced by the responding host rather than the attacker.
# ---------------------------------------------------------------------------
TIER2_FEATURES: list[str] = [
    "Avg Fwd Segment Size",
    "Fwd Avg Bulk Rate",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Header Length",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Fwd PSH Flags",
    "Fwd Packets/s",
    "Fwd RST Flags",
    "Fwd URG Flags",
    "Init_Win_bytes_forward",
    "Subflow Fwd Bytes",
    "Subflow Fwd Packets",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
]

_TIER1_JUSTIFICATION = (
    "existing Tier 1 mutable feature "
    "(adversim.data.cicids2017.MUTABLE_RAW_FEATURES)"
)
_TIER2_JUSTIFICATION = (
    "paper-2 Tier 2: forward-direction or subflow quantity driven by the "
    "attacker's own sending behaviour, one step removed from a directly "
    "settable per-packet value"
)
_TIER3_JUSTIFICATION = (
    "paper-2 Tier 3: not in Tier 1 or Tier 2. Backward-direction, "
    "bidirectional-aggregate, Active/Idle timing or structural quantity, not "
    "set by the attacker alone"
)


def justification_for(feature_name: str) -> tuple[int, str]:
    """Return (tier, one-line justification) for a single processed feature."""
    if feature_name in TIER1_FEATURES:
        return 1, _TIER1_JUSTIFICATION
    if feature_name in TIER2_FEATURES:
        return 2, _TIER2_JUSTIFICATION
    return 3, _TIER3_JUSTIFICATION


def tier_pools_cicids(all_feature_names: list[str]) -> dict[int, list[str]]:
    """Split the corrected release's processed feature names into the 3 tiers.

    Raises if the recorded assignment does not match the live schema, so a
    silent mismatch cannot quietly change which pool the sweep draws from.
    """
    missing_t1 = [f for f in TIER1_FEATURES if f not in all_feature_names]
    missing_t2 = [f for f in TIER2_FEATURES if f not in all_feature_names]
    overlap = sorted(set(TIER1_FEATURES) & set(TIER2_FEATURES))
    if missing_t1 or missing_t2 or overlap:
        raise ValueError(
            "CICIDS tier assignment does not match the dataset's processed "
            f"feature names. Missing Tier 1: {missing_t1}. "
            f"Missing Tier 2: {missing_t2}. Tier 1/2 overlap: {overlap}."
        )

    pools: dict[int, list[str]] = {1: [], 2: [], 3: []}
    for name in all_feature_names:
        tier, _ = justification_for(name)
        pools[tier].append(name)

    sizes = {t: len(v) for t, v in pools.items()}
    expected = {1: N_TIER1_EXPECTED, 2: N_TIER2_EXPECTED, 3: N_TIER3_EXPECTED}
    if sizes != expected or len(all_feature_names) != N_FEATURES_EXPECTED:
        raise ValueError(
            f"CICIDS tier sizes {sizes} over {len(all_feature_names)} features "
            f"do not match the recorded paper-2 assignment {expected} over "
            f"{N_FEATURES_EXPECTED}."
        )
    return pools


def tier_breakdown(subset_names: list[str]) -> dict[str, int]:
    """Count how many of a chosen subset's features fall in each tier."""
    counts = {1: 0, 2: 0, 3: 0}
    for name in subset_names:
        counts[justification_for(name)[0]] += 1
    return {"tier1": counts[1], "tier2": counts[2], "tier3": counts[3]}
