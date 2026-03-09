"""Tiered feature-defensibility classification for NSL-KDD.

Built for the mutable-ratio sweep (Stage D). Sizes at or below the
existing Tier 1 mutable set (16 features) draw from Tier 1 only -- the
sweep's low end is exactly the existing, unmodified constraint mask. Larger
mask sizes need more features than a defensible attacker-controllable set
actually contains, so Tier 2 (weaker, but arguable justification) and, once
that is exhausted too, Tier 3 (not attacker-controllable) are opened up. This
is disclosed per-cell by the sweep runner precisely so the upper end of the
ratio curve is never silently equivalent to "no constraint" -- see
`tier_breakdown()` below, which every sweep cell records.

Tier 1 is **imported, not redefined** from `adversim.data.nslkdd` -- the
constraint ("do not modify the Tier 1 mutable-feature definition") is
enforced by construction: there is no second copy of that list anywhere in
this module.
"""

from adversim.data.nslkdd import MUTABLE_RAW_FEATURES as TIER1_FEATURES

# ---------------------------------------------------------------------------
# Tier 2 -- arguably attacker-influenceable, weaker justification than Tier 1.
# Every Tier 1 feature is something a single crafted packet/flow sets
# directly (byte counts, flags, login attempts). Tier 2 features are one
# step removed: either a login-context flag the attacker chooses by picking
# which account/credentials to use, or a rate/count computed by the sensor
# over a 2-second window -- not set directly by one packet, but driven
# entirely by *this attacker's own* connection behaviour (scan speed,
# same-service repetition, SYN/RST pattern), unlike Tier 3's window
# statistics which mix in other hosts' traffic too.
# ---------------------------------------------------------------------------
TIER2_JUSTIFICATIONS: dict[str, str] = {
    "is_guest_login": "attacker chooses which account type to authenticate as",
    "is_host_login": "attacker chooses which account type to authenticate as",
    "num_outbound_cmds": "nominally attacker-issued command count; NSL-KDD's "
        "own documentation notes this column is constant/degenerate in the "
        "shipped data, so its practical influence is close to nil -- kept "
        "here rather than Tier 1 specifically because of that caveat",
    "count": "connections to the same host in the past 2s -- driven by the "
        "attacker's own scan/flood rate, not by other traffic",
    "srv_count": "connections to the same service in the past 2s -- same "
        "reasoning as `count`, service-scoped",
    "serror_rate": "SYN-error rate among this attacker's own recent "
        "connections -- a direct consequence of the packet-crafting choice "
        "(e.g. SYN flood), not of other hosts' behaviour",
    "srv_serror_rate": "SYN-error rate, service-scoped version of `serror_rate`",
    "rerror_rate": "REJ-error rate among this attacker's own recent "
        "connections -- same reasoning as `serror_rate`",
    "srv_rerror_rate": "REJ-error rate, service-scoped version of `rerror_rate`",
    "same_srv_rate": "fraction of the attacker's own recent connections to "
        "the same service -- a direct function of the attacker's own "
        "targeting choices",
    "diff_srv_rate": "fraction of the attacker's own recent connections to "
        "different services -- same reasoning, complementary quantity",
    "srv_diff_host_rate": "fraction of the attacker's own same-service "
        "connections that went to different hosts -- still a function of "
        "this attacker's own connection pattern",
}
TIER2_FEATURES: list[str] = list(TIER2_JUSTIFICATIONS)

# ---------------------------------------------------------------------------
# Tier 3 -- clearly not attacker-controllable. Matched by prefix/name rather
# than enumerated, because the one-hot-expanded categorical columns
# (protocol_type_*, service_*, flag_*) depend on exactly which categorical
# levels happened to appear in the training data, which this module should
# not hardcode and risk drifting out of sync with. Every name in the live
# feature list that is neither Tier 1 nor Tier 2 falls here automatically.
# ---------------------------------------------------------------------------
TIER3_PREFIX_JUSTIFICATIONS: dict[str, str] = {
    "protocol_type_": "one-hot level of a single categorical value (the "
        "connection's protocol) -- perturbing one level in isolation while "
        "leaving its sibling levels alone produces an internally "
        "inconsistent flow (multiple or zero protocols simultaneously "
        "'active'), which is not a valid attacker action",
    "service_": "one-hot level of a single categorical value (the "
        "connection's target service) -- same inconsistency argument as "
        "protocol_type_*; which service is targeted is an attacker choice "
        "made once per connection, not a continuously perturbable dial",
    "flag_": "one-hot level of a single categorical value (the connection's "
        "TCP flag state) -- same inconsistency argument as protocol_type_*",
    "dst_host_": "aggregated over the last 100 connections to the "
        "destination host, which mixes in *other* hosts' traffic, not just "
        "this attacker's own -- unlike Tier 2's count/rate features, this "
        "is not fully determined by the attacker's own behaviour",
}
_DEFAULT_TIER3_JUSTIFICATION = (
    "not covered by any Tier 1/2 rationale above; treated as sensor-computed "
    "or protocol-structural rather than attacker-settable"
)


def justification_for(feature_name: str) -> tuple[int, str]:
    """Return (tier, one-line justification) for a single processed feature name."""
    if feature_name in TIER1_FEATURES:
        return 1, "existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES)"
    if feature_name in TIER2_JUSTIFICATIONS:
        return 2, TIER2_JUSTIFICATIONS[feature_name]
    for prefix, justification in TIER3_PREFIX_JUSTIFICATIONS.items():
        if feature_name.startswith(prefix):
            return 3, justification
    return 3, _DEFAULT_TIER3_JUSTIFICATION


def tier_pools(all_feature_names: list[str]) -> dict[int, list[str]]:
    """Split a dataset's full processed feature-name list into the 3 tiers.

    Validates that every declared Tier 1/2 name actually exists in the
    dataset's feature list -- a silent mismatch here would mean the sweep is
    quietly drawing from the wrong pool.
    """
    missing_t1 = [f for f in TIER1_FEATURES if f not in all_feature_names]
    missing_t2 = [f for f in TIER2_FEATURES if f not in all_feature_names]
    if missing_t1 or missing_t2:
        raise ValueError(
            "tier feature(s) not found in dataset's processed feature names -- "
            f"missing Tier 1: {missing_t1}, missing Tier 2: {missing_t2}"
        )
    pools: dict[int, list[str]] = {1: [], 2: [], 3: []}
    for name in all_feature_names:
        tier, _ = justification_for(name)
        pools[tier].append(name)
    return pools


def tier_breakdown(subset_names: list[str]) -> dict[str, int]:
    """Count how many of a chosen subset's features fall in each tier."""
    counts = {1: 0, 2: 0, 3: 0}
    for name in subset_names:
        tier, _ = justification_for(name)
        counts[tier] += 1
    return {"tier1": counts[1], "tier2": counts[2], "tier3": counts[3]}


if __name__ == "__main__":
    from adversim.data.nslkdd import NSLKDDDataset

    ds = NSLKDDDataset(split="random")
    ds.load_and_preprocess()
    pools = tier_pools(ds.feature_names)
    for tier, names in pools.items():
        print(f"Tier {tier}: {len(names)} features")
        if tier in (1, 2):
            for n in names:
                _, j = justification_for(n)
                print(f"    {n:25s} {j}")
        else:
            # Tier 3 is large (one-hot expansions) -- summarise by prefix.
            from collections import Counter
            prefixes = Counter(
                next((p for p in TIER3_PREFIX_JUSTIFICATIONS if n.startswith(p)), "(other)")
                for n in names
            )
            for p, c in prefixes.items():
                print(f"    {p or '(other)':20s} x{c}")
    print(f"\nTier1 pool: {len(pools[1])}  Tier1+2 pool: {len(pools[1]) + len(pools[2])}  "
          f"Tier1+2+3 pool: {sum(len(v) for v in pools.values())}")
