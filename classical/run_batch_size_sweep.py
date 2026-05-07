"""
Driver: batch-size sweep for the magnitude gap empirical validation (P0-1).

Tests the prediction:
    F_diag - E[v_t] = sigma^2 * (B - 1) / B

By measuring (AdamW best loss) - (K-FAC best loss) at multiple batch sizes
B, then checking whether the gap follows the predicted curve.

Implementation choice (A6000 48GB host):
  We use NATIVE batch sizes (no gradient accumulation) for B in {1,4,16,64}.
  K-FAC factor estimation then naturally sees a sample of size B per step,
  exactly matching how AdamW sees the gradient noise. For B=256 (which may
  exceed VRAM on K-FAC's QKV factor), pass --include_256 and we'll attempt
  it; if it OOMs, the run is skipped and a warning is logged.

Output files:
  - B=4: train_sweep_results/{opt}_lr{lr:.0e}_seed{seed}_steps{steps}.json
    (legacy name, matches existing 27 results — automatically reused)
  - B!=4: train_sweep_results/{opt}_lr{lr:.0e}_seed{seed}_steps{steps}_bs{B}.json

Run:
  python run_batch_size_sweep.py --quick           # 4 batch x 1 LR x 1 seed (8 runs, smoke)
  python run_batch_size_sweep.py                   # full default sweep (54 runs, ~12-18h on A6000)
  python run_batch_size_sweep.py --include_256     # add B=256 (may OOM on K-FAC)
  python run_batch_size_sweep.py --batch_sizes 4 16 64
  python run_batch_size_sweep.py --dryrun
"""

import argparse
import os
import subprocess
import sys
import time

# Default batch sizes for the magnitude gap test. B=1 is the most extreme
# noise regime (gradient = single-sample SGD), B=64 is the most batched
# regime that fits comfortably on 48GB. B=256 optional via --include_256.
BATCH_SIZES_DEFAULT = [1, 4, 16, 64]

LR_GRID = {
    "adamw": [3e-5, 1e-4, 3e-4],   # WikiText regime, see paper §3.6
    "kfac":  [3e-4, 1e-3, 3e-3],
    # P0-2 Fisher-family optimizers (pytorch-optimizer 3.10.0):
    "soap":  [1e-4, 3e-4, 1e-3],   # SOAP paper used 3e-4 for LLMs
    "fadam": [1e-4, 3e-4, 1e-3],   # similar regime to AdamW
    "sophia": [1e-4, 3e-4, 1e-3],  # Sophia paper used 3e-4-6e-4 for LLMs
}

QUICK_LR = {
    "adamw": [3e-4],
    "kfac":  [1e-3],
    "soap":  [3e-4],
    "fadam": [3e-4],
    "sophia": [3e-4],
}

SEEDS = [0, 1, 2]
DEFAULT_STEPS = 1500
DEFAULT_BATCH = 4   # train_dap.BATCH_SIZE; legacy filename doesn't get _bs suffix

RESULTS_DIR = "train_sweep_results"


def result_filename(optimizer, lr, seed, steps, B):
    """Mirror train_sweep.py output naming.

    B=DEFAULT_BATCH -> legacy name (no _bs suffix), so we automatically
    reuse the 27 existing GPT-2/WikiText-2 sweep results.
    """
    base = f"{optimizer}_lr{lr:.0e}_seed{seed}_steps{steps}"
    if B == DEFAULT_BATCH:
        return f"{base}.json"
    return f"{base}_bs{B}.json"


def already_done(out_dir, opt, lr, seed, steps, B):
    fn = result_filename(opt, lr, seed, steps, B)
    return os.path.exists(os.path.join(out_dir, fn))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="4 batch sizes x 1 LR x 1 seed = 8 runs (smoke test)")
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--batch_sizes", nargs="+", type=int, default=None,
                   help=f"effective batch sizes (default: {BATCH_SIZES_DEFAULT})")
    p.add_argument("--include_256", action="store_true",
                   help="extend sweep with B=256 (may OOM on K-FAC QKV factor)")
    p.add_argument("--optimizers", nargs="+", default=["adamw", "kfac"])
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--dryrun", action="store_true")
    p.add_argument("--skip_existing", action="store_true", default=True)
    p.add_argument("--results_dir", default=RESULTS_DIR)
    p.add_argument("--no_confirm", action="store_true",
                   help="skip the >1h confirmation prompt (use on remote server)")
    args = p.parse_args()

    if args.batch_sizes is None:
        args.batch_sizes = list(BATCH_SIZES_DEFAULT)
        if args.include_256:
            args.batch_sizes.append(256)

    grid = QUICK_LR if args.quick else LR_GRID
    grid = {k: v for k, v in grid.items() if k in args.optimizers}

    seeds = args.seeds[:1] if args.quick else args.seeds

    runs = []
    for B in args.batch_sizes:
        for opt in args.optimizers:
            for lr in grid[opt]:
                for seed in seeds:
                    runs.append({
                        "optimizer": opt, "lr": lr, "seed": seed,
                        "steps": args.steps, "B": B,
                    })

    if args.skip_existing:
        before = len(runs)
        runs = [r for r in runs if not already_done(
            args.results_dir, r["optimizer"], r["lr"], r["seed"],
            r["steps"], r["B"]
        )]
        skipped = before - len(runs)
        if skipped:
            print(f"Skipping {skipped} cells (results already on disk; "
                  f"includes legacy B={DEFAULT_BATCH} from prior sweep).")

    print(f"\nTotal runs queued: {len(runs)}")
    print(f"Batch sizes: {args.batch_sizes}")
    print(f"Optimizers:  {args.optimizers}")
    print(f"Seeds:       {seeds}")
    print(f"Steps:       {args.steps}\n")

    for r in runs:
        print(f"  B={r['B']:>3}  opt={r['optimizer']:<6} "
              f"lr={r['lr']:.0e}  seed={r['seed']}")

    # Wall-time estimate calibrated for A6000 (~2x A5500 Laptop):
    #   AdamW: ~0.10 s/step at B=4, scales ~ B^0.6 (sublinear thanks to GPU)
    #   K-FAC: ~0.25 s/step at B=4, scales ~ B^0.7 (factor ops grow with B)
    est_seconds = 0.0
    for r in runs:
        base = 0.25 if r["optimizer"] == "kfac" else 0.10
        scale = (r["B"] / 4.0) ** (0.7 if r["optimizer"] == "kfac" else 0.6)
        est_seconds += base * scale * r["steps"]
    print(f"\nEstimated wall time: {est_seconds/3600:.1f}h "
          f"({est_seconds/60:.0f} min) on A6000")
    print(f"VRAM peak: ~10-14 GB at B=64 (K-FAC factors+activations); "
          f"~30+ GB at B=256")

    if args.dryrun:
        return

    if est_seconds > 3600 and not args.quick and not args.no_confirm:
        try:
            resp = input(f"\nProceed with {est_seconds/3600:.1f}h compute? [y/N] ")
        except EOFError:
            resp = ""
        if resp.strip().lower() != "y":
            print("Aborted. Use --no_confirm to skip this prompt on remote.")
            return

    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "train_sweep.py")
    py = sys.executable

    t0 = time.time()
    failures = []
    for i, r in enumerate(runs, 1):
        elapsed = time.time() - t0
        eta = elapsed / max(i - 1, 1) * (len(runs) - i + 1) if i > 1 else 0
        print(f"\n{'='*78}")
        print(f"RUN {i}/{len(runs)}  B={r['B']} opt={r['optimizer']} "
              f"lr={r['lr']:.0e} seed={r['seed']}  "
              f"elapsed={elapsed/60:.1f}min  eta={eta/60:.1f}min")
        print(f"{'='*78}")
        cmd = [
            py, script,
            "--optimizer", r["optimizer"],
            "--lr", str(r["lr"]),
            "--seed", str(r["seed"]),
            "--steps", str(r["steps"]),
            "--batch_size", str(r["B"]),
        ]
        try:
            subprocess.run(cmd, check=True, cwd=here)
        except subprocess.CalledProcessError as e:
            print(f"FAILED (continuing): {e}")
            failures.append(r)

    elapsed = time.time() - t0
    print(f"\n{'='*78}")
    print(f"DONE  total={elapsed/60:.1f}min  "
          f"successful={len(runs)-len(failures)}/{len(runs)}")
    if failures:
        print(f"Failures ({len(failures)}):")
        for r in failures:
            print(f"  B={r['B']} opt={r['optimizer']} lr={r['lr']:.0e} "
                  f"seed={r['seed']}")
    print(f"\nNext steps:")
    print(f"  1. python aggregate_sweep.py            # extend to handle _bs suffix")
    print(f"  2. python make_figures.py --batch_gap   # produces fig_batch_size_gap.pdf")
    print(f"  3. Compare measured AdamW-KFAC gap vs theoretical sigma^2*(B-1)/B")
    print(f"     R^2 > 0.85 means fig2 has empirical teeth; submit to v7.")


if __name__ == "__main__":
    main()
