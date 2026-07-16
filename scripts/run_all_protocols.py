"""Sequential driver for the full old-vs-new protocol comparison.

Runs every stage in order, one at a time, so nothing contends for the CPU.
Each underlying script is itself resumable (completed cells are skipped), so
this can be interrupted and relaunched without losing or repeating work.

Stage failures are logged and the driver continues -- a dataset that cannot be
loaded must not stop the protocols that can.

Usage:
    python scripts/run_all_protocols.py                 # everything
    python scripts/run_all_protocols.py --stages nsl-rl,cicids-baselines
    python scripts/run_all_protocols.py --list
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PY = sys.executable

# (stage name, argv). Order matters: cheap and load-bearing stages first.
STAGES: list[tuple[str, list[str]]] = [
    # ---- NSL-KDD: baselines, both protocols ----
    ("nsl-baselines-random", [
        "scripts/run_baselines.py", "--dataset", "nsl-kdd",
        "--split", "random", "--seeds", "5",
    ]),
    ("nsl-baselines-official", [
        "scripts/run_baselines.py", "--dataset", "nsl-kdd",
        "--split", "official", "--seeds", "5",
    ]),

    # ---- NSL-KDD: non-RL attacks, both protocols ----
    ("nsl-nonrl-random", [
        "scripts/run_attack_suite.py", "--dataset", "nsl-kdd",
        "--split", "random", "--attacks", "no_attack,fgsm,pgd,jsma,nes,zoo",
        "--seeds", "5",
    ]),
    ("nsl-nonrl-official", [
        "scripts/run_attack_suite.py", "--dataset", "nsl-kdd",
        "--split", "official", "--attacks", "no_attack,fgsm,pgd,jsma,nes,zoo",
        "--seeds", "5",
    ]),

    # ---- NSL-KDD: RL attacks, both protocols (the expensive half) ----
    ("nsl-rl-random", [
        "scripts/run_attack_suite.py", "--dataset", "nsl-kdd",
        "--split", "random", "--attacks", "rl_ppo,rl_dqn", "--seeds", "5",
    ]),
    ("nsl-rl-official", [
        "scripts/run_attack_suite.py", "--dataset", "nsl-kdd",
        "--split", "official", "--attacks", "rl_ppo,rl_dqn", "--seeds", "5",
    ]),

    # ---- CICIDS2017 original: remaining baseline seeds ----
    ("cicids-baselines", [
        "scripts/run_baselines.py", "--dataset", "cicids2017",
        "--split", "random", "--seed-list", "1,2,3,4",
    ]),

    # ---- CICIDS2017 corrected: baselines ----
    ("cicids-corrected-baselines", [
        "scripts/run_baselines.py", "--dataset", "cicids2017-corrected",
        "--split", "random", "--seeds", "5",
    ]),

    # ---- CICIDS attack suites. Restricted to the attacks the repo actually
    # ran on CICIDS (FGSM/PGD/JSMA/NES), plus the null control. ----
    ("cicids-attacks", [
        "scripts/run_attack_suite.py", "--dataset", "cicids2017",
        "--split", "random", "--attacks", "null,fgsm,pgd,jsma,nes",
        "--seeds", "5",
    ]),
    ("cicids-corrected-attacks", [
        "scripts/run_attack_suite.py", "--dataset", "cicids2017-corrected",
        "--split", "random", "--attacks", "null,fgsm,pgd,jsma,nes",
        "--seeds", "5",
    ]),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="",
                    help="comma list of stage names to run (default: all)")
    ap.add_argument("--list", action="store_true", help="print stages and exit")
    ap.add_argument("--log", default="results/run_all.log")
    args = ap.parse_args()

    if args.list:
        for name, argv in STAGES:
            print(f"{name}\n    {' '.join(argv)}")
        return 0

    wanted = {s.strip() for s in args.stages.split(",") if s.strip()}
    stages = [s for s in STAGES if not wanted or s[0] in wanted]

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    log(f"driver start -- {len(stages)} stage(s)")
    summary = []
    for name, argv in stages:
        log(f"=== STAGE {name} ===")
        t0 = time.time()
        proc = subprocess.run([PY, *argv], capture_output=True, text=True)
        dt = time.time() - t0
        tail = "\n".join(
            l for l in (proc.stdout or "").splitlines()
            if any(k in l for k in ("DONE", "FAIL", "skip", "Traceback", "Error"))
        )[-4000:]
        if tail:
            log(f"--- {name} output ---\n{tail}")
        if proc.returncode != 0:
            err = (proc.stderr or "")[-3000:]
            log(f"STAGE FAILED {name} (rc={proc.returncode}) after {dt:.0f}s\n{err}")
            summary.append((name, "FAILED", dt))
        else:
            log(f"STAGE OK {name} in {dt:.0f}s")
            summary.append((name, "ok", dt))

    log("=== SUMMARY ===")
    for name, status, dt in summary:
        log(f"  {name:32s} {status:8s} {dt/60:7.1f} min")
    log("driver done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
