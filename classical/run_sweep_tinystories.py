"""TinyStories sweep: GPT-2 124M finetuning, AdamW + K-FAC × 3 LRs × 3 seeds."""
import os, subprocess, sys, time

LR_GRID = {"adamw": [1e-4, 3e-4, 1e-3], "kfac": [3e-4, 1e-3, 3e-3]}
SEEDS = [0, 1, 2]


def main():
    runs = [(opt, lr, seed) for opt, lrs in LR_GRID.items() for lr in lrs for seed in SEEDS]
    print(f"TinyStories sweep: {len(runs)} runs")

    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "train_sweep.py")
    py = sys.executable

    t0 = time.time()
    for i, (opt, lr, seed) in enumerate(runs, 1):
        elapsed = time.time() - t0
        print(f"\n{'='*70}")
        print(f"RUN {i}/{len(runs)}  {opt}  lr={lr:.0e}  seed={seed}  "
              f"elapsed={elapsed:.0f}s")
        print(f"{'='*70}")
        cmd = [py, script,
               "--optimizer", opt, "--lr", str(lr), "--seed", str(seed),
               "--steps", "1500", "--dataset", "tinystories"]
        try:
            subprocess.run(cmd, check=True, cwd=here)
        except subprocess.CalledProcessError as e:
            print(f"FAILED: {e}")

    print(f"\nAll done in {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
