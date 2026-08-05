# Query-budget characterisation of PPO against MLP (Part 1)

## What this replaces

The original study reported PPO reaching 100% ASR at ~150,000 training
timesteps and falling to ~11% capped at 1,000 — a single run each, and
(per this project's established finding from earlier runs) RL results carry high
enough seed variance that single-run points are not usable. This document
reruns the characterisation with 5 seeds per budget point.

## Scope

- Attack: RL/PPO (`adversim/attacks/rl_agent.py`, unmodified) against the
  MLP target, NSL-KDD, both protocols.
- Budgets: all 9 requested points run — 500, 1,000, 2,500, 5,000, 10,000,
  25,000, 50,000, 100,000, 150,000. No points were dropped; wall-clock was
  not prohibitive (measured ~175-880s/cell, ~5 hours for the full
  90-cell grid).
- 5 seeds per budget point, both protocols. 90/90 cells completed, 0
  failures.
- `queries_total` recorded via the `QueryCountingModel` wrapper (introduced earlier),
  wrapping the model for both the training rollout collection (through the
  `IDSGym` environment `RLAttack` builds internally) and the final
  `generate()` evaluation rollout — every query issued across the attack's
  full lifecycle, not just the nominal training budget.
- Source: `scripts/run_query_budget.py`, `results/query_budget_raw.csv`,
  per-sample data in `results/per_sample_query_budget/`.

## A structural finding before the results: budgets 500 and 1,000 are identical

PPO's rollout size is fixed at `n_steps=2048` (`rl_agent.py`, unmodified —
out of scope to change). Stable-Baselines3 always collects at least one
full rollout before checking `total_timesteps` against the requested
budget, so a requested budget below 2048 has no effect: **the 500 and
1,000 conditions produced bit-identical results, seed for seed, query
count for query count** (verified directly: identical `queries_total` per
seed at both budgets, e.g. seed 0/random: 165,776 queries at both). The
practical minimum training budget achievable under this attack's current
configuration is one rollout, ~2,048 steps — no smaller budget can be
tested without modifying the attack implementation, which is out of scope.
This is disclosed rather than treated as two separate data points.

## Results

Conditional ASR, mean ± SD over 5 seeds:

| Budget | Random: cond. ASR | Random: queries (mean) | Official: cond. ASR | Official: queries (mean) |
|--:|--:|--:|--:|--:|
| 500 | 12.84% ± 8.03 | 182,646 | 25.10% ± 15.76 | 113,999 |
| 1,000 | 12.84% ± 8.03 (identical to 500) | 182,646 | 25.10% ± 15.76 (identical to 500) | 113,999 |
| 2,500 | 20.60% ± 10.13 | 174,451 | 28.95% ± 9.01 | 114,975 |
| 5,000 | 21.05% ± 8.83 | 177,844 | 44.14% ± 26.49 | 96,679 |
| 10,000 | 38.51% ± 31.31 | 155,493 | 73.09% ± 17.15 | 68,902 |
| 25,000 | 59.30% ± 35.11 | 145,765 | 98.40% ± 2.60 | 66,195 |
| 50,000 | 68.32% ± 31.83 | 175,217 | 100.00% ± 0.00 | 112,834 |
| 100,000 | 99.80% ± 0.45 | 217,635 | 100.00% ± 0.00 | 223,675 |
| 150,000 | 100.00% ± 0.00 | 327,612 | 100.00% ± 0.00 | 343,390 |

Per-seed conditional ASR (%), seeds 0-4 in order:

**Random split:**
- 500 / 1,000: 21.6, 6.1, 11.5, 4.3, 20.7
- 2,500: 23.3, 16.3, 37.1, 12.1, 14.3
- 5,000: 24.0, 22.8, 9.3, 16.2, 32.9
- 10,000: 39.2, 92.0, 16.7, 16.6, 28.1
- 25,000: 39.0, 100.0, 93.4, 21.6, 42.5
- 50,000: 45.6, 100.0, 100.0, 29.2, 66.7
- 100,000: 100.0, 100.0, 100.0, 99.0, 100.0
- 150,000: 100.0, 100.0, 100.0, 100.0, 100.0

**Official split:**
- 500 / 1,000: 33.1, 5.5, 33.4, 11.4, 42.1
- 2,500: 32.1, 16.5, 34.1, 23.2, 38.9
- 5,000: 29.0, 38.9, 32.9, 28.9, 91.0
- 10,000: 72.6, 76.7, 59.2, 57.1, 99.9
- 25,000: 98.5, 100.0, 93.9, 99.6, 100.0
- 50,000-150,000: 100.0 all seeds

`no_attack` floor (conditional): 0.0% on both protocols (raw floor: 0.5%
random, 31.4% official — matches this project's established figures).

Figure: `results/figures/query_budget.png`.

## Does a query-budget threshold exist?

**Definition used (as specified):** the largest budget at which conditional
ASR does not exceed the `no_attack` floor by a margin exceeding one SD.

**No such budget exists in the tested range.** The floor (conditional) is
0.0% on both protocols, so the criterion reduces to: is the mean at or
below its own SD? At the *smallest* tested/achievable budget (500/1,000,
effectively one 2,048-step rollout), conditional ASR is already
12.84% ± 8.03 (random) and 25.10% ± 15.76 (official) — the mean exceeds
its SD at every single budget point on both protocols, starting from the
first one. **There is no query budget in [500, 150,000] at which the
attack demonstrably fails to train.**

## Interpretation

**The threshold does not exist — the curve is gradual, not a step
function, and the paper's countermeasure claim needs restating.** This
absence of a threshold is itself the result, not a null finding. Three
things are true simultaneously:

1. **Even the smallest practically achievable training budget (~2,048
   steps) already produces a meaningfully evading policy** — 12-25%
   conditional ASR, far above the 0% floor, on both protocols. A defender
   hoping a strict query-rate cap prevents training entirely would need to
   cap below the *minimum* budget PPO can train on at all under its
   current configuration (`n_steps=2048`), not below some larger
   "safe" threshold — there isn't a large threshold to find.
2. **The middle of the range (5,000-50,000) is gradual and highly variable
   across seeds, not a sharp jump.** SD is frequently 30-45% of the mean in
   this band (e.g. random/25,000: 59.30% ± 35.11 — per-seed range 21.6% to
   100%). Some seeds train a near-fully-evading policy by 10,000-25,000
   steps; others remain well below 50% at the same budget. A given
   attacker's actual outcome at a mid-range budget is essentially a
   coin flip, not a predictable point on a curve.
3. **Both protocols converge to 100% by 100,000-150,000**, loosely
   consistent with the original study's ~150,000-for-100% figure — but the
   original's "~11% at 1,000" single-run point does not reproduce as
   characteristic behaviour. This session's budget=1,000 mean (12.84%
   random / 25.10% official) is numerically close to 11% only on the
   random split, and even there the per-seed spread (4.3%-21.6%) shows the
   original single run was one sample from a wide distribution, not a
   stable operating point.

**Restated countermeasure, using the explicit fallback framing:** a
per-source query-rate limit is a **cost-raising measure, not a preventive
one**, at least against this specific PPO configuration. It cannot be set
to reliably prevent training (no safe threshold exists below which the
attack provably fails), but it does control how quickly an attacker
reaches high-confidence evasion — budgets under ~10,000 leave substantial
per-seed probability of the policy training poorly, and budgets under
~2,000 are not even achievable as a distinct condition from the attack's
practical minimum. A defender should present rate-limiting as raising the
attacker's expected training cost and time-to-reliable-evasion, not as a
hard barrier.

## `queries_total` vs. nominal budget

The two diverge substantially, and the divergence *shrinks* in relative
terms as the nominal budget grows, not the reverse. At the smallest
budgets (500/1,000 nominal), `queries_total` is 114,000-183,000 —
two orders of magnitude above the nominal figure — because the
`generate()` evaluation phase (up to 100 steps x 1,000 attack samples,
`IDSGym`'s `max_steps=100`) dominates when the trained policy is weak and
rarely terminates episodes early. At 150,000 nominal, `queries_total`
(~328,000-343,000) is only ~2.2-2.3x the nominal figure, because training
queries now form the majority of the total and the (now strong) policy
also terminates most evaluation episodes early. **Nominal training budget
is not a reliable proxy for total model queries at low budgets** — a
defender reasoning about query-based detection or rate-limiting should use
the measured `queries_total`, not the attacker's nominal timestep target.
