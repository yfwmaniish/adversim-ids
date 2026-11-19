# Execution environment for round 3

Recorded because round 2 established that the committed NSL-KDD checkpoints do
not reproduce across machines (see `results/review2/EXPERIMENTS.md`). Every
round-3 comparison is between arms trained on this machine in the same run, so
this record exists to let a later reader tell whether a difference is the data
or the platform.

## Hardware and OS

| Item | Value |
|---|---|
| Platform | Windows-10-10.0.26200-SP0 (Windows 11 Pro 26200) |
| Machine | AMD64 |
| Processor | AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD |
| Logical cores | 12 (`std::thread::hardware_concurrency()`) |

## Interpreter and libraries

All runs use `.venv-pinned/Scripts/python.exe`, which holds the exact versions
`pyproject.toml` pins.

| Package | Version |
|---|---|
| Python | 3.11.9 |
| torch | 2.13.0+cpu |
| numpy | 2.4.6 |
| scikit-learn | 1.9.0 |
| scipy | 1.17.1 |
| pandas | 3.0.5 |

pandas is listed because its CSV float parser turned out to matter. The default
parser is not correctly rounded, so a resume path that reads its own committed
output and writes it back degrades every reused row by one unit in the last
place. Round 3 reads every results file through
`review3_common.read_results_csv`, which passes `float_precision="round_trip"`
and parses exactly. A reader reproducing these tables on another pandas version
should expect the last bit of `normalised_entropy`, `gini` and `linf_mean` to
depend on that choice, and nothing else to.

## BLAS backends, and why there are two

This is the detail that matters for reproducibility, and it is worth stating
plainly because it is the most likely cause of the round-2 divergence.

| Consumer | Backend |
|---|---|
| torch (ATen) | Intel oneAPI Math Kernel Library 2026.1, build 20260612 |
| torch (conv/matmul primitives) | Intel MKL-DNN v3.12.0, git 80afa71049cd69a3df32adcccb623b12cd7baa22 |
| torch parallel backend | OpenMP 2019 |
| numpy / scipy | scipy-openblas 0.3.31.188.0 |

**torch runs on Intel MKL while the processor is AMD.** MKL dispatches a
different code path on non-Intel CPUs than on Intel ones, which changes float
accumulation order inside the matmul. Over 30 training epochs that compounds.
This is consistent with the round-2 finding that training here is perfectly
deterministic yet lands on a different point in weight space than the committed
checkpoints, and it is not something a version pin can fix.

## Threading

| Setting | Value at interpreter start |
|---|---|
| `torch.get_num_threads()` | 6 |
| `torch.get_num_interop_threads()` | 6 |
| `omp_get_max_threads()` | 6 |
| `mkl_get_max_threads()` | 6 |
| `OMP_NUM_THREADS` | not set |
| `MKL_NUM_THREADS` | not set |

Round-2 testing showed MLP training here is bit-identical at thread counts 1,
2, 4, 8 and 12, so thread count is not a source of run-to-run variation for the
MLP arm. Every round-3 script takes an explicit thread count as a command-line
argument and records it in its output CSV, so the value used for each table is
recoverable.

Random Forest is a new arm for this round and has not been checked for
thread-count determinism. `RandomForestIDS` fixes `random_state`, and
scikit-learn's forest construction is deterministic given `random_state` and
`n_jobs`, but the plan records `n_jobs` per run rather than assuming it.
