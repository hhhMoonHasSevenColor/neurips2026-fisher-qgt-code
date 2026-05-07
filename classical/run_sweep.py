"""
Driver: launch all combinations of (optimizer, LR, seed) for the
NeurIPS multi-seed + LR sweep on GPT-2 / WikiText-2.

Each combination is run by invoking train_sweep.py as a subprocess so the
CUDA context is fully released between runs (avoids memory accumulation).

Output:
  train_sweep_results/{optimizer}_lr{lr}_seed{seed}_steps{steps}.json

Run:
  python run_sweep.py                        # full sweep (27 runs)
  python run_sweep.py --quick                # 1-LR x 3-seed x 3-opt (9 runs)
  python run_sweep.py --steps 1500           # default 1500 step
  python run_sweep.py --dryrun               # just print commands
"""

import argparse
import os
import subprocess
import sys
import time

# Sweep configuration
LR_GRID = {
    "adamw": [1e-4, 3e-4, 1e-3],     # standard transformer LRs
    "kfac":  [3e-4, 1e-3, 3e-3],     # K-FAC tolerates larger LRs (preconditioned)
    "dap":   [3e-4, 1e-3, 3e-3],     # same as K-FAC for fair comparison
    # P0-2 Fisher-family optimizers (pytorch-optimizer):
    "soap":  [1e-4, 3e-4, 1e-3],
    "fadam": [1e-4, 3e-4, 1e-3],
    "sophia": [1e-4, 3e-4, 1e-3],    # blocked: needs train loop changes
}

QUICK_LR = {
    "adamw": [3e-4],
    "kfac":  [1e-3],
    "dap":   [1e-3],
    "soap":  [3e-4],
    "fadam": [3e-4],
    "sophia": [3e-4],
}

SEEDS = [0, 1, 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="single LR per opt (3 opt x 1 LR x 3 seed = 9 runs)")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--dryrun", action="store_true")
    p.add_argument("--optimizers", nargs="+",
                   default=["adamw", "kfac", "dap"],
                   help="optimizer subset; valid: adamw, kfac, dap, soap, "
                        "fadam, sophia (sophia=NotImpl pending Hessian loop)")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()

    grid = QUICK_LR if args.quick else LR_GRID
    grid = {k: v for k, v in grid.items() if k in args.optimizers}

    runs = []
    for opt in args.optimizers:
        for lr in grid[opt]:
            for seed in args.seeds:
                runs.append((opt, lr, seed))

    print(f"Total runs queued: {len(runs)}")
    print(f"Optimizers: {args.optimizers}")
    print(f"Seeds: {args.seeds}")
    print(f"Steps per run: {args.steps}")
    for r in runs:
        print(f"  {r[0]:<6} lr={r[1]:.0e} seed={r[2]}")
    if args.dryrun:
        return

    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "train_sweep.py")
    py = sys.executable

    t0 = time.time()
    for i, (opt, lr, seed) in enumerate(runs, 1):
        elapsed = time.time() - t0
        print(f"\n{'='*70}")
        print(f"RUN {i}/{len(runs)}  optimizer={opt}  lr={lr:.0e}  seed={seed}  "
              f"elapsed_total={elapsed:.0f}s")
        print(f"{'='*70}")
        cmd = [py, script,
               "--optimizer", opt,
               "--lr", str(lr),
               "--seed", str(seed),
               "--steps", str(args.steps)]
        try:
            subprocess.run(cmd, check=True, cwd=here)
        except subprocess.CalledProcessError as e:
            print(f"FAILED: {e}")
            # Continue with next run

    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f"All runs complete in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"Results in train_sweep_results/")


if __name__ == "__main__":
    main()
