"""
Robustness check: rerun the AdamW vs K-FAC sweep on DistilGPT-2 (82M)
to address the "single architecture" concern in the classical paper.

Same protocol as run_sweep.py but with --model distilgpt2.
Skips DAP (which would require a separate diagnostic on distilgpt2).
"""
import argparse, os, subprocess, sys, time

LR_GRID = {
    "adamw": [1e-4, 3e-4, 1e-3],
    "kfac":  [3e-4, 1e-3, 3e-3],
}
SEEDS = [0, 1, 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--model", default="distilgpt2")
    p.add_argument("--dryrun", action="store_true")
    args = p.parse_args()

    runs = []
    for opt, lrs in LR_GRID.items():
        for lr in lrs:
            for seed in SEEDS:
                runs.append((opt, lr, seed))

    print(f"Robustness sweep: {len(runs)} runs ({args.model}, {args.steps} steps)")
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
        print(f"RUN {i}/{len(runs)}  {opt}  lr={lr:.0e}  seed={seed}  "
              f"model={args.model}  elapsed={elapsed:.0f}s")
        print(f"{'='*70}")
        cmd = [py, script,
               "--optimizer", opt, "--lr", str(lr), "--seed", str(seed),
               "--steps", str(args.steps), "--model", args.model]
        try:
            subprocess.run(cmd, check=True, cwd=here)
        except subprocess.CalledProcessError as e:
            print(f"FAILED: {e}")

    print(f"\nAll runs complete in {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
