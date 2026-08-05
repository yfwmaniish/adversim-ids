# Paper tables (Part 3)

All tables below are generated mechanically from live code/data reads performed in this session (see `results/diagnostics/table1_table2_raw.json` and `results/diagnostics/part4_crosscheck_raw.json` for the raw script output backing Tables 1, 2 and 5). Tables 3 and 4 cite exact `file:line` locations read directly from source during this session; nothing here is carried forward from prior documentation.

## Table 1 -- Feature tier assignment

Source: `adversim/constraints/tiers.py` (`tier_pools()`, `justification_for()`), read live against `NSLKDDDataset(split="random").feature_names` (122 processed features). Verified identical against the `official`-split feature list (`nslkdd_feature_lists_identical_across_splits` = True), so this single table applies to both NSL-KDD protocols.

Counts: Tier 1 = 16, Tier 2 = 12, Tier 3 = 94, total = 122.


### Tier 1 (16 features)

| Feature | Justification |
|---|---|
| `duration` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `src_bytes` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `dst_bytes` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `land` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `wrong_fragment` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `urgent` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `hot` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `num_failed_logins` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `logged_in` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `num_compromised` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `root_shell` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `su_attempted` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `num_root` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `num_file_creations` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `num_shells` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |
| `num_access_files` | existing Tier 1 mutable feature (adversim.data.nslkdd.MUTABLE_RAW_FEATURES) |

### Tier 2 (12 features)

| Feature | Justification |
|---|---|
| `num_outbound_cmds` | nominally attacker-issued command count; NSL-KDD's own documentation notes this column is constant/degenerate in the shipped data, so its practical influence is close to nil -- kept here rather than Tier 1 specifically because of that caveat |
| `is_host_login` | attacker chooses which account type to authenticate as |
| `is_guest_login` | attacker chooses which account type to authenticate as |
| `count` | connections to the same host in the past 2s -- driven by the attacker's own scan/flood rate, not by other traffic |
| `srv_count` | connections to the same service in the past 2s -- same reasoning as `count`, service-scoped |
| `serror_rate` | SYN-error rate among this attacker's own recent connections -- a direct consequence of the packet-crafting choice (e.g. SYN flood), not of other hosts' behaviour |
| `srv_serror_rate` | SYN-error rate, service-scoped version of `serror_rate` |
| `rerror_rate` | REJ-error rate among this attacker's own recent connections -- same reasoning as `serror_rate` |
| `srv_rerror_rate` | REJ-error rate, service-scoped version of `rerror_rate` |
| `same_srv_rate` | fraction of the attacker's own recent connections to the same service -- a direct function of the attacker's own targeting choices |
| `diff_srv_rate` | fraction of the attacker's own recent connections to different services -- same reasoning, complementary quantity |
| `srv_diff_host_rate` | fraction of the attacker's own same-service connections that went to different hosts -- still a function of this attacker's own connection pattern |

### Tier 3 (94 features)

| Prefix group | Count | Justification | Member features |
|---|--:|---|---|
| `dst_host_` | 10 | aggregated over the last 100 connections to the destination host, which mixes in *other* hosts' traffic, not just this attacker's own -- unlike Tier 2's count/rate features, this is not fully determined by the attacker's own behaviour | `dst_host_count`, `dst_host_srv_count`, `dst_host_same_srv_rate`, `dst_host_diff_srv_rate`, `dst_host_same_src_port_rate`, `dst_host_srv_diff_host_rate`, `dst_host_serror_rate`, `dst_host_srv_serror_rate`, `dst_host_rerror_rate`, `dst_host_srv_rerror_rate` |
| `protocol_type_` | 3 | one-hot level of a single categorical value (the connection's protocol) -- perturbing one level in isolation while leaving its sibling levels alone produces an internally inconsistent flow (multiple or zero protocols simultaneously 'active'), which is not a valid attacker action | `protocol_type_icmp`, `protocol_type_tcp`, `protocol_type_udp` |
| `service_` | 70 | one-hot level of a single categorical value (the connection's target service) -- same inconsistency argument as protocol_type_*; which service is targeted is an attacker choice made once per connection, not a continuously perturbable dial | `service_IRC`, `service_X11`, `service_Z39_50`, `service_aol`, `service_auth`, `service_bgp`, `service_courier`, `service_csnet_ns`, `service_ctf`, `service_daytime`, `service_discard`, `service_domain`, `service_domain_u`, `service_echo`, `service_eco_i`, `service_ecr_i`, `service_efs`, `service_exec`, `service_finger`, `service_ftp`, `service_ftp_data`, `service_gopher`, `service_harvest`, `service_hostnames`, `service_http`, `service_http_2784`, `service_http_443`, `service_http_8001`, `service_imap4`, `service_iso_tsap`, `service_klogin`, `service_kshell`, `service_ldap`, `service_link`, `service_login`, `service_mtp`, `service_name`, `service_netbios_dgm`, `service_netbios_ns`, `service_netbios_ssn`, `service_netstat`, `service_nnsp`, `service_nntp`, `service_ntp_u`, `service_other`, `service_pm_dump`, `service_pop_2`, `service_pop_3`, `service_printer`, `service_private`, `service_red_i`, `service_remote_job`, `service_rje`, `service_shell`, `service_smtp`, `service_sql_net`, `service_ssh`, `service_sunrpc`, `service_supdup`, `service_systat`, `service_telnet`, `service_tftp_u`, `service_tim_i`, `service_time`, `service_urh_i`, `service_urp_i`, `service_uucp`, `service_uucp_path`, `service_vmnet`, `service_whois` |
| `flag_` | 11 | one-hot level of a single categorical value (the connection's TCP flag state) -- same inconsistency argument as protocol_type_* | `flag_OTH`, `flag_REJ`, `flag_RSTO`, `flag_RSTOS0`, `flag_RSTR`, `flag_S0`, `flag_S1`, `flag_S2`, `flag_S3`, `flag_SF`, `flag_SH` |

## Table 2 -- Datasets

Source: live `load_and_preprocess()` on each dataset/protocol loader in this session (`adversim/data/{nslkdd,cicids2017,cicids2017_corrected}.py` via `adversim/data/registry.py`). CICIDS2017 ships no vendor train/test split for either release, so "split" there means the project's random 80/20 partition, not an official protocol (see `registry.SUPPORTED_SPLITS`).

| Dataset | Protocol | Train size | Test size | Total features | Mutable features | Mutable ratio | Test attack ratio |
|---|---|--:|--:|--:|--:|--:|--:|
| nsl-kdd | random | 100,778 | 25,195 | 122 | 16 | 0.1311 | 0.4654 |
| nsl-kdd | official | 125,973 | 22,544 | 122 | 16 | 0.1311 | 0.5692 |
| cicids2017 | original (random) | 2,263,508 | 565,877 | 78 | 22 | 0.2821 | 0.1968 |
| cicids2017-corrected | corrected (random) | 1,679,980 | 419,996 | 82 | 22 | 0.2683 | 0.2464 |

## Table 3 -- Models

### Random Forest -- `adversim/models/random_forest.py:20-33`

```python
class RandomForestIDS(IDSModel):
    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_leaf: int = 2,
        random_state: int = 42,
    ):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, random_state=random_state,
            n_jobs=-1,
        )
```

**`max_depth` resolution:** the deployed constructor default is `max_depth=None` (unlimited depth), read directly at `adversim/models/random_forest.py:23`. `scripts/train_nslkdd.py:20` instantiates `RandomForestIDS()` with no override, and no other pipeline script overrides it either -- every RF checkpoint actually used to produce a reported result in this project was trained with unlimited depth. The historical `max_depth=20` figure has a concrete source: `scripts/tune_rf.py:58` lists `{"name": "RF(100, depth=20, balanced)", "params": dict(..., max_depth=20, ...)}` as one of five exploratory configurations that script compares (alongside two `depth=None` and one `depth=30` config) using its own standalone `RandomForestClassifier` call -- not `adversim.models.random_forest.RandomForestIDS`, and not saved to any checkpoint under `models/saved/` (`tune_rf.py` contains no `joblib`/`.save()`/`models/saved` reference at all). **`max_depth=20` was one candidate explored during hyperparameter tuning and never became the deployed configuration; the current code and every current result use `max_depth=None`.**

### MLP -- `adversim/models/mlp.py:14-79`

Architecture (`MLPNetwork`, lines 14-38):

```
Linear(n_features, 256) -> ReLU -> Dropout(0.3)
  -> Linear(256, 128) -> ReLU -> Dropout(0.3)
  -> Linear(128, 2)
```

Training hyperparameters (`MLPIDS.__init__`, lines 48-65, and `.fit()`, lines 67-79+):

| Hyperparameter | Value | Citation |
|---|---|---|
| Optimizer | Adam | `mlp.py:65` |
| Learning rate | 1e-3 | `mlp.py:51` |
| Batch size | 512 | `mlp.py:52` |
| Max epochs | 50 | `mlp.py:53` |
| Early-stopping patience | 5 (epochs without val-loss improvement) | `mlp.py:54` |
| Dropout | 0.3 (both hidden layers) | `mlp.py:25` |
| Loss | CrossEntropyLoss | `mlp.py:64` |
| Train/val split for early stopping | 90/10, `RandomState(42)` permutation | `mlp.py:82-84` |
| Weight init / DataLoader shuffle seed | per-call `seed` arg pins `torch.manual_seed`, `np.random.seed`, `random.seed`, `PYTHONHASHSEED`, and sets `torch.use_deterministic_algorithms(True, warn_only=True)` | `mlp.py:67-76` |

### RL agents (PPO / DQN) -- `adversim/attacks/rl_agent.py:54-83`

| Hyperparameter | PPO | DQN | Citation |
|---|---|---|---|
| Policy | `MlpPolicy` | `MlpPolicy` | `rl_agent.py:67,73` |
| Policy net architecture | default (not overridden): `dict(pi=[64,64], vf=[64,64])` | default (not overridden): `[64, 64]` | SB3 `common/policies.py:496-500`, `dqn/policies.py:50` (installed `stable_baselines3==2.9.0`) |
| `n_steps` | 2048 | -- | `rl_agent.py:68` |
| `batch_size` | 64 | (n/a, uses replay buffer) | `rl_agent.py:68` |
| `n_epochs` | 10 | -- | `rl_agent.py:68` |
| `buffer_size` | -- | 10,000 | `rl_agent.py:74` |
| `exploration_fraction` | -- | 0.3 | `rl_agent.py:74` |
| `learning_starts` | -- | 1,000 | `rl_agent.py:75` |
| `total_timesteps` (as invoked by `run_attack_suite.py`) | 150,000 | 50,000 | `run_attack_suite.py:108-109` (`--rl-steps-ppo`/`--rl-steps-dqn` defaults) |
| Action space | continuous `Box` | discrete `MultiDiscrete`, `n_bins=5` | `rl_agent.py:41-47` |


## Table 4 -- Attack configurations

"Class default" = the attack class's `__init__` default, used whenever `scripts/run_attack_suite.py` does not pass an explicit override for that parameter. "Invoked" = the literal value passed at the call site in `run_attack_suite.py::run_cell()` (lines 225-240), which is what every reported ASR number in this project was actually measured with -- read from the call site itself, not from any prior documentation, precisely to avoid the ZOO-config-drift class of error found earlier in this project (an earlier internal note claimed ZOO ran with 200 iterations / 5 parallel workers; the actual data-producing script used 50 / 1).

| Attack | Parameter | Class default | Invoked value | Citation (class / call site) |
|---|---|---|---|---|
| FGSM | `eps` | 0.1 | 0.1 | `fgsm.py:22` / `run_attack_suite.py:226` |
| FGSM | `eps_step` | 0.01 | 0.01 (not overridden) | `fgsm.py:23` |
| PGD | `eps` | 0.1 | 0.1 | `pgd.py:21` / `run_attack_suite.py:228` |
| PGD | `eps_step` | 0.01 | 0.01 (not overridden) | `pgd.py:22` |
| PGD | `max_iter` | 100 | 100 | `pgd.py:23` / `run_attack_suite.py:228` |
| JSMA | `theta` | 0.1 | 0.1 | `jsma.py:22` / `run_attack_suite.py:230` |
| JSMA | `gamma` | 1.0 | 1.0 | `jsma.py:23` / `run_attack_suite.py:230` |
| ZOO | `confidence` | 0.5 | 0.5 (not overridden) | `zoo.py:23` |
| ZOO | `max_iter` | 50 | 50 | `zoo.py:24` / `run_attack_suite.py:232` |
| ZOO | `learning_rate` | 0.01 | 0.01 (not overridden) | `zoo.py:25` |
| ZOO | `nb_parallel` | 1 | 1 | `zoo.py:26` / `run_attack_suite.py:232` |
| ZOO | `binary_search_steps` | -- (hardcoded, not a constructor param) | 5 | `zoo.py:38` |
| NES | `sigma` | 0.01 | 0.01 | `nes.py:23` / `run_attack_suite.py:234` |
| NES | `lr` | 0.01 | 0.01 (not overridden) | `nes.py:24` |
| NES | `iterations` | 100 | 200 | `nes.py:25` / `run_attack_suite.py:234` |
| NES | `n_samples` | 50 | 50 (not overridden) | `nes.py:26` |
| RL/PPO | `total_timesteps` | 100,000 (`RLAttack` default) | 150,000 | `rl_agent.py:30` / `run_attack_suite.py:108,239` |
| RL/DQN | `total_timesteps` | 100,000 (`RLAttack` default) | 50,000 | `rl_agent.py:30` / `run_attack_suite.py:109,239` |
| RL/PPO, DQN | `n_bins` (DQN discretization) | 5 | 5 (not overridden) | `rl_agent.py:31` |
| all gradient attacks (FGSM/PGD/JSMA) | ART backend | `get_art_classifier()` -> ART's `FastGradientMethod` / `ProjectedGradientDescent` / `SaliencyMapMethod` | same | attack files' `__init__` |
| ZOO | ART backend | `art.attacks.evasion.ZooAttack` | same | `zoo.py:4` |
| NES, RL | backend | custom (this repo), not ART | -- | `nes.py`, `rl_agent.py` |
| attack sample count | `n_samples_mlp` / `n_samples_rf` | -- | 1000 / 300, fixed draw `RandomState(42)` from `X_test[y_test==1]` | `run_attack_suite.py:106-107,186-191` |
| seeds per (dataset,target,attack) cell | -- | -- | 5 (deterministic attacks FGSM/PGD/JSMA/no_attack run once and are recorded as a single-run cell, since they produce identical output every seed) | `run_attack_suite.py:102` |


## Table 5 -- Mask ablation

Source: `results/ablation_mask_v2_nslkdd.csv`, `results/ablation_mask_v2_cicids.csv` (Stage C). `constrained` = existing Tier-1 mask on; `unconstrained` = mask off (all features perturbable). FGSM/PGD/JSMA are deterministic attacks and ran as a single labelled `det` run each (no seed variance to report, SD is not applicable); NES ran 5 seeds and is reported mean +/- SD. "On/off ratio" = unconstrained mean ASR / constrained mean ASR.

**Seed source (Part 2 labelling): attack seed only, against a single fixed target checkpoint** -- `scripts/run_mask_ablation.py` loads one seed-0 checkpoint (`.load(model_path(..., seed=0))`) and never retrains it; NES's 5 seeds vary its own noise-sampling randomness only. No target-model retraining variance is captured by the NES rows' SD -- see `results/HARDENING.md` for the measured between-model range (7.7%-40.8% conditional ASR, JSMA/MLP/NSL-KDD-random) that this table's SDs do not include. Tables 1-4 above carry no seed-varying data (single reads of code/config/live dataset loaders).


### NSL-KDD

| Attack | Constrained ASR | Unconstrained ASR | On/off ratio |
|---|--:|--:|--:|
| FGSM | 5.20% (single deterministic run) | 31.20% (single deterministic run) | 6.00x |
| PGD | 4.70% (single deterministic run) | 31.60% (single deterministic run) | 6.72x |
| JSMA | 14.80% (single deterministic run) | 96.30% (single deterministic run) | 6.51x |
| NES | 6.74% +/- 0.05 (n=5 seeds) | 7.42% +/- 0.04 (n=5 seeds) | 1.10x |


### CICIDS2017 (original release)

| Attack | Constrained ASR | Unconstrained ASR | On/off ratio |
|---|--:|--:|--:|
| FGSM | 82.20% (single deterministic run) | 87.80% (single deterministic run) | 1.07x |
| PGD | 82.00% (single deterministic run) | 87.20% (single deterministic run) | 1.06x |
| JSMA | 28.60% (single deterministic run) | 97.80% (single deterministic run) | 3.42x |
| NES | 68.56% +/- 0.09 (n=5 seeds) | 69.12% +/- 0.11 (n=5 seeds) | 1.01x |

---

# Metric alignment and results tables

Tables A-F below are generated mechanically from `results/*.csv` for metric alignment against the paper's stated conditional-ASR primary metric, and results tables for Sections VI-VII. Continues the lettered numbering scheme (A-F), appended after the existing Tables 1-5.

## Table A -- Nested arm, conditional ASR, all sizes (Part 1)

Source: `results/ratio_sweep_nested_clean.csv`, `asr_conditional` column (5 subset seeds per cell). Generated to align with the paper's stated primary metric (Section III-G) -- Tables VI/VII in the current draft report **raw** ASR for these same cells (see `RATIO_SWEEP.md`'s metric note).

| Attack | 4 | 8 | 12 | 16 | 24 | 32 | 48 | rho (4-24) | rho (full) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| FGSM | 2.13 | 3.34 | 4.08 | 5.23 | 6.05 | 7.06 | 13.79 | +1.000 | +1.000 |
| PGD | 1.83 | 3.12 | 3.86 | 4.72 | 5.27 | 5.87 | 8.08 | +1.000 | +1.000 |
| JSMA | 1.57 | 4.50 | 6.85 | 14.87 | 15.36 | 19.64 | 28.96 | +1.000 | +1.000 |
| NES | 4.16 | 5.03 | 5.61 | 6.27 | 6.41 | 6.47 | 6.67 | +1.000 | +1.000 |

Subset-seed SD per cell:

| Attack | 4 | 8 | 12 | 16 | 24 | 32 | 48 |
|---|--:|--:|--:|--:|--:|--:|--:|
| FGSM | 1.71 | 1.04 | 0.84 | 0.00 | 0.22 | 0.75 | 2.63 |
| PGD | 1.82 | 1.14 | 0.88 | 0.00 | 0.20 | 0.35 | 2.24 |
| JSMA | 2.15 | 6.01 | 7.47 | 0.00 | 0.27 | 9.30 | 11.77 |
| NES | 1.12 | 0.95 | 0.51 | 0.06 | 0.04 | 0.09 | 0.06 |

**Monotonicity under conditional ASR: unchanged from raw ASR.** All four attacks are monotonic non-decreasing (rho = +1.000) over both the constrained range (4-24) and the full range (4-48) -- identical qualitative conclusion to the paper's raw-ASR Table VI. Finding 2 is unaffected by the metric switch.

## Table B -- Random vs. nested, JSMA, conditional ASR, all sizes (Part 1)

Source: `results/ratio_sweep_random.csv`, `results/ratio_sweep_nested_clean.csv`, `asr_conditional` column.

| Mask size | Random mean +/- SD | Nested mean +/- SD | Ratio (nested/random) |
|--:|--:|--:|--:|
| 4 | 1.57 +/- 2.15 | 1.57 +/- 2.15 | 1.00x |
| 8 | 4.50 +/- 6.01 | 4.50 +/- 6.01 | 1.00x |
| 12 | 6.85 +/- 7.47 | 6.85 +/- 7.47 | 1.00x |
| 16 | 14.87 +/- 0.00 | 14.87 +/- 0.00 | 1.00x |
| 24 | 7.92 +/- 6.97 | 15.36 +/- 0.27 | 1.94x |
| 32 | 5.83 +/- 6.16 | 19.64 +/- 9.30 | 3.37x |
| 48 | 5.91 +/- 6.21 | 28.96 +/- 11.77 | 4.90x |

**Random arm's shape under conditional ASR: unchanged.** Peaks exactly at size 16 (14.87%) and declines afterward (7.92% -> 5.83% -> 5.91%), the same shape as raw ASR (14.80% -> 7.88% -> 6.06% -> 6.08%).

**Divergence ratios: size 24 unchanged, sizes 32/48 shift slightly.** The paper (Table VII, raw ASR) reports 1.94x / 3.22x / 4.74x at sizes 24/32/48. Under conditional ASR: **1.94x / 3.37x / 4.90x** -- size 24 matches exactly; size 32 moves +4.7% relative, size 48 moves +3.4% relative. Not a qualitative change (nested still diverges increasingly from random with size; Finding 3/4 stand), but these specific numbers would need updating if Table VII is switched to conditional ASR. **New structural note:** sizes 4, 8 and 12 also show ratio = 1.00x, not just size 16 -- the random and nested arms draw identical subsets at these sizes under the same RNG seed (confirmed at the per-seed level, not just in aggregate), a fact about the sampling procedure the paper's Table VII (which starts at size 16) does not show.

## Table C -- Hardening replication across target models (Part 2)

Source: `results/multimodel_hardening_jsma.csv`, `results/multimodel_hardening_accuracy.csv`, `results/fullfeature_seedmatched_jsma.csv` (single-run baseline per model), `results/baselines_seeds.csv` (5-seed full-feature accuracy baseline).

| Model | Protocol | Baseline cond. ASR (single-run) | Own-pair ablated cond. ASR | Own reduction | Cross-pair ablated cond. ASR | Cross reduction | Own pair |
|--:|---|--:|--:|--:|--:|--:|---|
| 0 | random | 14.87% | 1.69% +/- 0.38 | 8.8x | 0.02% +/- 0.04 | 740.7x | num_root+logged_in |
| 1 | random | 26.51% | 1.69% +/- 0.38 | 15.7x | 0.02% +/- 0.04 | 1320.3x | num_root+logged_in |
| 2 | random | 40.82% | 0.02% +/- 0.04 | 2033.0x | 1.69% +/- 0.38 | 24.2x | num_root+num_access_files |
| 0 | official | 24.34% | 1.65% +/- 0.47 | 14.8x | 1.02% +/- 1.38 | 24.0x | num_root+logged_in |
| 1 | official | 48.06% | 1.65% +/- 0.47 | 29.2x | 1.02% +/- 1.38 | 47.3x | num_root+logged_in |
| 2 | official | 41.95% | 1.02% +/- 1.38 | 41.3x | 1.65% +/- 0.47 | 25.5x | num_root+num_access_files |

### Accuracy block: each ablated condition vs. the 5-seed full-feature baseline

| Pair | Protocol | Accuracy (delta) | Precision (delta) | Recall (delta) | F1 (delta) | FPR (delta) |
|---|---|---|---|---|---|---|
| pair_A_num_root_logged_in | random | 0.9954 (-0.0001) | 0.9957 (+0.0001) | 0.9943 (-0.0004) | 0.9950 (-0.0002) | 0.0037 (-0.0001) |
| pair_A_num_root_logged_in | official | 0.8058 (-0.0022) | 0.9683 (+0.0024) | 0.6812 (-0.0058) | 0.7997 (-0.0032) | 0.0295 (-0.0026) |
| pair_B_num_root_num_access_files | random | 0.9952 (-0.0003) | 0.9949 (-0.0008) | 0.9949 (+0.0002) | 0.9949 (-0.0003) | 0.0045 (+0.0007) |
| pair_B_num_root_num_access_files | official | 0.8096 (+0.0015) | 0.9679 (+0.0020) | 0.6883 (+0.0013) | 0.8044 (+0.0015) | 0.0302 (-0.0019) |

**Largest deviation in any metric: 0.0058** (pair_A_num_root_logged_in, official split, recall: 0.6812 vs. baseline, delta -0.0058).

**Baseline comparability note:** the per-model baselines in the first table above are single-run (one specific trained checkpoint per model index), while ablated figures are 5-seed means -- reduction factors are therefore approximate, not precise ratios of two equally-robust estimates. The coefficient of variation established in an earlier Part 4 analysis: the 5-seed *aggregate* full-feature baseline (which does not correspond to any single model index, but characterises typical retraining variance for this architecture) has SD/mean = 12.66/21.69 = **58% (random split)** and 11.62/33.24 = **35% (official split)** -- single-run baselines at this magnitude of relative uncertainty should not be read as precise.

## Table D -- Single-feature ablations and the selection criterion (Part 2)

Source: `results/single_feature_ablation_jsma.csv`, `results/noroot_pair_ablation_jsma.csv`, `results/multimodel_hardening_jsma.csv` (both candidate pairs), `results/multimodel_saliency.csv` (mass shares, model 0).

**Original version, single-run baseline** (model 0's own checkpoint, `results/fullfeature_seedmatched_jsma.csv` seed 0 only):

| Removed | Mass share on model 0 | Random cond. ASR | Random reduction | Official cond. ASR | Official reduction |
|---|--:|--:|--:|--:|--:|
| num_root | 70.06% | 1.11% +/- 0.61 | 13.45x | 3.89% +/- 1.12 | 6.25x |
| num_access_files | 12.01% | 6.57% +/- 3.20 | 2.26x | 25.41% +/- 7.46 | 0.96x |
| logged_in | 17.19% | 32.60% +/- 22.39 | 0.46x | 29.29% +/- 12.84 | 0.83x |
| num_access_files + logged_in (no num_root) | 29.20% | 14.09% +/- 8.16 | 1.06x | 18.02% +/- 4.56 | 1.35x |
| num_root + logged_in (pair A) | 87.25% | 1.69% +/- 0.38 | 8.81x | 1.65% +/- 0.47 | 14.78x |
| num_root + num_access_files (pair B) | 82.07% | 0.02% +/- 0.04 | 740.74x | 1.02% +/- 1.38 | 23.98x |

Model 0 full-feature baseline (single run): random 14.87%, official 24.34% conditional ASR.

### Table D, recomputed against the 5-seed aggregate full-feature baseline

The single-run baseline above is one point from a distribution measured directly in earlier work: 5 independently retrained full-feature models give conditional ASR 14.87/26.51/40.82/18.49/7.74 (random, mean 21.69 +/- 12.65) and 24.34/48.06/41.95/20.55/31.28 (official, mean 33.24 +/- 11.61) -- `results/fullfeature_seedmatched_jsma.csv`, all 5 seeds. Recomputing every reduction factor against this 5-seed distribution instead, with a two-sample comparison (Welch's t-test and Mann-Whitney U, n=5 vs n=5) to test whether each ablated condition is actually distinguishable from the baseline distribution rather than reading a single point-estimate ratio:

| Removed | Random reduction (5v5) | Random Welch p / MWU p | Random verdict | Official reduction (5v5) | Official Welch p / MWU p | Official verdict |
|---|--:|--:|---|--:|--:|---|
| num_root | 19.61x | 0.022 / 0.008 | separated | 8.54x | 0.005 / 0.008 | separated |
| num_access_files | 3.30x | 0.054 / 0.032 | weakly separated | 1.31x | 0.246 / 0.310 | **not distinguishable** |
| logged_in | 0.67x (still nominally an increase) | 0.378 / 0.421 | **not distinguishable** | 1.13x (direction flips to a decrease) | 0.624 / 0.548 | **not distinguishable** |
| num_access_files + logged_in (no num_root) | 1.54x | 0.297 / 0.310 | **not distinguishable** | 1.84x | 0.040 / 0.032 | weakly separated |
| num_root + logged_in (pair A) | 12.85x | 0.024 / 0.008 | separated | 20.19x | 0.004 / 0.008 | separated |
| num_root + num_access_files (pair B) | 1080.06x | 0.019 / 0.010 | separated | 32.74x | 0.003 / 0.012 | separated |

"Separated" = both tests p < 0.05 against the 5-seed baseline distribution. "Weakly separated" = one test crosses p = 0.05, the other does not. "Not distinguishable" = neither test reaches p < 0.05 -- the ablated condition's 5-seed distribution overlaps the baseline's 5-seed distribution enough that the observed mean difference could plausibly be retraining noise alone.

**Revised finding: the pair-level results (synergy, num_root's necessity) are robust to this recomputation; the single-feature "logged_in backfires" claim is not.**

- **num_root alone, pair A, and pair B remain clearly separated from baseline on both protocols** even against the properly-uncertain 5-seed distribution -- these reductions are real, not artifacts of comparing against a lucky single baseline run.
- **Synergy still holds:** pair B's 5v5 reduction (1080.06x) vastly exceeds the product of its two single-feature 5v5 reductions (19.61x * 3.30x =~ 64.7x expected under independence) -- a ~16.7x synergy factor, smaller than the single-run estimate (~24x) but still large and still backed by "separated" significance on every component.
- **num_root's necessity still holds:** the pair excluding it reaches only 1.54x/1.84x, both far below any pair containing num_root, and one of the two is not even distinguishable from no effect at all.
- **logged_in's "backfire" does not survive this comparison.** Against model 0's single-run baseline, removing logged_in alone looked like a ~2x *increase* in JSMA effectiveness on the random split (reduction 0.46x) and a smaller increase on official (0.83x). Against the proper 5-seed baseline distribution: the random-split "increase" (mean 32.60% vs. baseline mean 21.69%, nominally still ablated > baseline) has a mean difference (+10.91pp) smaller than its own standard error (11.50pp) -- Welch p=0.378, Mann-Whitney p=0.421, not distinguishable from zero effect. On the official split the direction even **flips**: ablated mean (29.29%) is now *below* the baseline mean (33.24%), i.e. nominally a mild reduction, not an increase -- and this too is not significant (p=0.624/0.548). **Finding 5b as originally stated ("ablating logged_in alone increases JSMA conditional ASR by a factor of roughly two... feature-level hardening is not monotonically safe") does not hold up against a properly-uncertain baseline and should not be reported as a dramatized "backfire."**
- **The weaker, still-correct claim:** ablation benefit is not guaranteed by feature choice, and for at least one plausible candidate (logged_in) the effect is statistically indistinguishable from zero given retraining variance -- it is neither reliably helpful nor reliably harmful, it is simply *not a useful hardening target*, distinguishable from num_root/num_access_files only by ablate-and-remeasure, not by inspection. This still fully supports the section's actual argument (selection cannot be shortcut by saliency inspection) without the stronger, unsupported "removing a feature backfires" dramatization.

Mass does not predict ablation benefit either way under this revised reading: num_access_files (12.01% mass) is weakly-to-clearly separated from baseline on both protocols, while logged_in (17.19% mass, higher than num_access_files) is not distinguishable from baseline on either protocol -- the higher-mass feature is the *less* reliable hardening target, not a more harmful one.

## Table E -- Query budget (Part 2)

Source: `results/query_budget_raw.csv`.

| Nominal budget | Actual queries (mean) | Random cond. ASR | Random CV | Official cond. ASR | Official CV |
|--:|--:|--:|--:|--:|--:|
| 500 | random: 182646 / official: 113999 | 12.84% +/- 8.03 | 63% | 25.10% +/- 15.76 | 63% |
| 1000 (bit-identical to 500) | random: 182646 / official: 113999 | 12.84% +/- 8.03 | 63% | 25.10% +/- 15.76 | 63% |
| 2500 | random: 174451 / official: 114975 | 20.60% +/- 10.13 | 49% | 28.95% +/- 9.01 | 31% |
| 5000 | random: 177844 / official: 96679 | 21.05% +/- 8.83 | 42% | 44.14% +/- 26.49 | 60% |
| 10000 | random: 155493 / official: 68902 | 38.51% +/- 31.31 | 81% | 73.09% +/- 17.15 | 23% |
| 25000 | random: 145765 / official: 66195 | 59.30% +/- 35.11 | 59% | 98.40% +/- 2.60 | 3% |
| 50000 | random: 175217 / official: 112834 | 68.32% +/- 31.83 | 47% | 100.00% +/- 0.00 | 0% |
| 100000 | random: 217635 / official: 223675 | 99.80% +/- 0.45 | 0% | 100.00% +/- 0.00 | 0% |
| 150000 | random: 327612 / official: 343390 | 100.00% +/- 0.00 | 0% | 100.00% +/- 0.00 | 0% |

**First budget at which conditional ASR reaches >=99%:** official = **50000**, random = **100000**.

**Bit-identical budgets:** 500 and 1,000 produce identical results (same per-seed values, same query counts) on both protocols -- PPO's fixed `n_steps=2048` rollout means any requested budget below 2,048 collapses to one full rollout; see `results/QUERY_BUDGET.md` for the detailed explanation.

## Table F -- Transferability (Part 2)

Source: `results/transferability_matrix.csv` (source raw ASR -- kept for reference), `results/transferability_target_conditional.csv` (target **conditional** ASR, computed via pure inference on already-persisted per-sample arrays against the target model's own pre-attack predictions -- the existing pipeline's `transfer_asr` column is raw, and no prior artifact computed the target's conditional figure; no attack was regenerated and no model was retrained, so this is generation from existing results, not a new experiment).

### Dense attacks (FGSM, PGD, NES, RL/PPO)

| Dataset | Source | Target | Attack | Source cond. ASR | Target cond. ASR | Transfer rate | Seeds |
|---|--:|--:|---|--:|--:|--:|--:|
| nsl-kdd | mlp | rf | fgsm | 5.23% +/- 0.00 | 2.41% +/- 0.00 | 46.1% | 1 (regenerated) |
| nsl-kdd | mlp | rf | pgd | 4.72% +/- 0.00 | 2.21% +/- 0.00 | undefined (source <=5%) | 1 (regenerated) |
| nsl-kdd | mlp | rf | nes | 6.27% +/- 0.06 | 2.55% +/- 0.14 | 40.7% | 5 (regenerated) |
| nsl-kdd | mlp | rf | rl_ppo | 100.00% +/- 0.00 | 2.39% +/- 0.08 | 2.4% | 5 (regenerated) |
| nsl-kdd | rf | mlp | fgsm | N/A -- RF not differentiable | -- | -- | -- |
| nsl-kdd | rf | mlp | pgd | N/A -- RF not differentiable | -- | -- | -- |
| nsl-kdd | rf | mlp | nes | 3.13% +/- 0.30 | 0.87% +/- 0.27 | undefined (source <=5%) | 5 |
| nsl-kdd | rf | mlp | rl_ppo | 63.67% +/- 3.17 | 4.63% +/- 4.27 | 7.3% | 5 |
| cicids2017 | mlp | rf | fgsm | 82.82% +/- 0.00 | 81.53% +/- 0.00 | 98.4% | 1 |
| cicids2017 | mlp | rf | pgd | 82.41% +/- 0.00 | 86.35% +/- 0.00 | 104.8% | 1 |
| cicids2017 | mlp | rf | nes | 67.85% +/- 0.09 | 67.87% +/- 0.22 | 100.0% | 5 |
| cicids2017 | mlp | rf | rl_ppo | 100.00% +/- 0.00 | 98.01% +/- 0.34 | 98.0% | 5 |
| cicids2017 | rf | mlp | fgsm | N/A -- RF not differentiable | -- | -- | -- |
| cicids2017 | rf | mlp | pgd | N/A -- RF not differentiable | -- | -- | -- |
| cicids2017 | rf | mlp | nes | 99.93% +/- 0.15 | 30.72% +/- 0.89 | 30.7% | 5 |
| cicids2017 | rf | mlp | rl_ppo | 100.00% +/- 0.00 | 85.15% +/- 2.22 | 85.2% | 2 (n=2, RF-source RL on CICIDS2017) |
| cicids2017-corrected | mlp | rf | fgsm | 99.80% +/- 0.00 | 98.00% +/- 0.00 | 98.2% | 1 |
| cicids2017-corrected | mlp | rf | pgd | 99.80% +/- 0.00 | 76.60% +/- 0.00 | 76.8% | 1 |
| cicids2017-corrected | mlp | rf | nes | 98.80% +/- 0.14 | 59.40% +/- 2.22 | 60.1% | 5 |
| cicids2017-corrected | mlp | rf | rl_ppo | 100.00% +/- 0.00 | 96.20% +/- 1.28 | 96.2% | 5 |
| cicids2017-corrected | rf | mlp | fgsm | N/A -- RF not differentiable | -- | -- | -- |
| cicids2017-corrected | rf | mlp | pgd | N/A -- RF not differentiable | -- | -- | -- |
| cicids2017-corrected | rf | mlp | nes | 99.60% +/- 0.15 | 16.80% +/- 2.09 | 16.9% | 5 |
| cicids2017-corrected | rf | mlp | rl_ppo | 99.83% +/- 0.24 | 98.17% +/- 0.50 | 98.3% | 2 (n=2, RF-source RL on CICIDS2017) |

### Sparse attacks (JSMA, ZOO, RL/DQN)

| Dataset | Source | Target | Attack | Source cond. ASR | Target cond. ASR | Transfer rate | Seeds |
|---|--:|--:|---|--:|--:|--:|--:|
| nsl-kdd | mlp | rf | jsma | 14.87% +/- 0.00 | 0.10% +/- 0.00 | 0.7% | 1 (regenerated) |
| nsl-kdd | mlp | rf | zoo | 0.20% +/- 0.07 | 0.06% +/- 0.08 | undefined (source <=5%) | 5 (regenerated) |
| nsl-kdd | mlp | rf | rl_dqn | 36.52% +/- 8.27 | 0.12% +/- 0.10 | 0.3% | 5 (regenerated) |
| nsl-kdd | rf | mlp | jsma | N/A -- RF not differentiable | -- | -- | -- |
| nsl-kdd | rf | mlp | zoo | 0.00% +/- 0.00 | 0.00% +/- 0.00 | undefined (source <=5%) | 5 |
| nsl-kdd | rf | mlp | rl_dqn | 0.07% +/- 0.15 | 1.81% +/- 1.39 | undefined (source <=5%) | 5 |
| cicids2017 | mlp | rf | jsma | 27.81% +/- 0.00 | 0.00% +/- 0.00 | 0.0% | 1 |
| cicids2017 | mlp | rf | zoo | 10.55% +/- 0.75 | 0.20% +/- 0.09 | 1.9% | 5 |
| cicids2017 | mlp | rf | rl_dqn | 66.83% +/- 14.38 | 0.28% +/- 0.43 | 0.4% | 5 |
| cicids2017 | rf | mlp | jsma | N/A -- RF not differentiable | -- | -- | -- |
| cicids2017 | rf | mlp | zoo | 3.61% +/- 1.47 | 19.66% +/- 2.02 | undefined (source <=5%) | 5 |
| cicids2017 | rf | mlp | rl_dqn | 47.66% +/- 7.33 | 83.62% +/- 9.90 | 175.5% | 2 (n=2, RF-source RL on CICIDS2017) |
| cicids2017-corrected | mlp | rf | jsma | 36.27% +/- 0.00 | 0.00% +/- 0.00 | 0.0% | 1 |
| cicids2017-corrected | mlp | rf | zoo | 2.23% +/- 0.34 | 0.00% +/- 0.00 | undefined (source <=5%) | 5 |
| cicids2017-corrected | mlp | rf | rl_dqn | 87.00% +/- 12.88 | 0.00% +/- 0.00 | 0.0% | 5 |
| cicids2017-corrected | rf | mlp | jsma | N/A -- RF not differentiable | -- | -- | -- |
| cicids2017-corrected | rf | mlp | zoo | 0.00% +/- 0.00 | 16.60% +/- 1.91 | undefined (source <=5%) | 5 |
| cicids2017-corrected | rf | mlp | rl_dqn | 65.50% +/- 40.31 | 85.83% +/- 9.50 | 131.0% | 2 (n=2, RF-source RL on CICIDS2017) |

**Update: NSL-KDD MLP-source rows completed.** The 7 rows above marked "(regenerated)" were regenerated with per-sample persistence enabled (`results/asr_seeds_mlp_random_persisted.csv`, `scripts/run_attack_suite.py`) -- source-side figures were confirmed to reproduce the original `results/asr_seeds_mlp_random.csv` values exactly before the target-conditional figures were computed. Every cell in the full matrix (all of CICIDS2017 both releases both directions, and all of NSL-KDD both directions) now has a true target-conditional figure computed from persisted arrays -- no cell remains unavailable.

**RL/PPO anomaly on NSL-KDD, investigated:** RL/PPO transfers at only 2.4% (mlp->rf) / 7.3% (rf->mlp) on NSL-KDD despite being the strongest attack in the entire matrix (100% source ASR) and nominally dense -- worse than FGSM/NES on the same dataset. Investigated in `results/TRANSFERABILITY.md` ("The RL/PPO anomaly on NSL-KDD"): the perturbation-magnitude hypothesis is refuted (NSL-KDD's PPO perturbation is *larger* relative to budget, 2.82x, than CICIDS2017's, 0.86x); the perturbation-sparsity hypothesis is supported by direct measurement (NSL-KDD PPO's mass distribution has normalised entropy 0.776 / Gini 0.567 vs. CICIDS2017 PPO's 0.990 / 0.139 -- meaningfully more concentrated, and concentrated specifically on JSMA's own dependency features `num_root`/`num_access_files`). The target-geometry account holds on NSL-KDD with the anomaly explained: PPO's *nominal* dense classification was wrong for this dataset, not the concentration-governs-transfer account itself.
