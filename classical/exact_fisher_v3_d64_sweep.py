"""
d=64 LR sweep — to determine whether Exact Fisher's apparent failure to scale
is due to LR mismatch or a real failure.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
import json, os, time, copy, math

# Reuse existing infrastructure
from exact_fisher_v3_sweep import (
    DEVICE, BATCH_SIZE, EVAL_EVERY, LOG_EVERY, FISHER_UPDATE_EVERY,
    N_FISHER_SAMPLES, DAMPING, OUTPUT_DIR,
    MarkovDataset, MicroTransformer, AllLayerFisher, train_one,
)

# Smaller LR sweep at d=64
sweep = [
    ("SGD",   "sgd",   [3e-2, 1e-1, 3e-1]),
    ("Adam",  "adam",  [1e-3, 3e-3, 1e-2]),
    ("K-FAC", "kfac",  [1e-2, 3e-2, 1e-1]),
    ("Exact", "exact", [1e-3, 3e-3, 1e-2]),
]
TOTAL_STEPS = 1500


def main():
    print(f"Device: {DEVICE}")
    torch.manual_seed(42)
    dataset = MarkovDataset()

    print("=" * 70)
    print("d=64 LR sweep")
    print("=" * 70)

    model_template = MicroTransformer(d_model=64, n_layers=2, ff_mult=2).to(DEVICE)
    n_params = sum(p.numel() for p in model_template.parameters())
    print(f"Model: d=64, 2 layers, {n_params:,} params")
    base_state = copy.deepcopy(model_template.state_dict())
    del model_template

    all_results = {}
    for opt_name, mode, lr_list in sweep:
        print(f"\n--- {opt_name} (mode={mode}) ---")
        all_results[opt_name] = {}
        for lr in lr_list:
            print(f"  lr={lr:.0e}")
            model = MicroTransformer(d_model=64, n_layers=2, ff_mult=2).to(DEVICE)
            model.load_state_dict(base_state)
            mgr = None
            if mode in ("kfac", "exact"):
                mgr = AllLayerFisher(model, damping=DAMPING)
                mgr.collect_and_compute(dataset,
                                        mode=("exact" if mode == "exact" else "kfac"))
            history = train_one(model, dataset, mode, mgr, lr, TOTAL_STEPS)
            all_results[opt_name][f"lr={lr:.0e}"] = {
                "lr": lr,
                "history": history,
            }
            if mgr is not None:
                mgr.cleanup()
            del model, mgr
            torch.cuda.empty_cache()

    out_path = os.path.join(OUTPUT_DIR, "exact_fisher_d64_sweep_results.json")
    with open(out_path, "w") as f:
        json.dump({"d64_sweep": all_results}, f, indent=2)
    print(f"\nResults saved to {out_path}")

    print("\n" + "=" * 70)
    print("d=64 LR sweep summary (best loss per (optimizer, lr))")
    print("=" * 70)
    print(f"{'Optimizer':<10} ", end="")
    all_lrs = sorted(set(lr for _, _, lrs in sweep for lr in lrs))
    for lr in all_lrs:
        print(f"{f'lr={lr:.0e}':>11} ", end="")
    print()
    for opt_name, mode, _ in sweep:
        print(f"{opt_name:<10} ", end="")
        for lr in all_lrs:
            lr_key = f"lr={lr:.0e}"
            if lr_key in all_results[opt_name]:
                ls = all_results[opt_name][lr_key]["history"]["train_loss"]
                if ls and not all_results[opt_name][lr_key]["history"].get("diverged"):
                    print(f"{min(ls):>11.4f} ", end="")
                else:
                    print(f"{'DIV':>11} ", end="")
            else:
                print(f"{'---':>11} ", end="")
        print()

    print("\nBest per optimizer:")
    print(f"{'Optimizer':<10} {'Best LR':>10} {'Best Loss':>12}")
    for opt_name in all_results:
        best_lr, best_loss = None, float("inf")
        for lr_key, run in all_results[opt_name].items():
            ls = run["history"]["train_loss"]
            if ls and not run["history"].get("diverged"):
                if min(ls) < best_loss:
                    best_loss = min(ls)
                    best_lr = run["lr"]
        if best_lr is not None:
            print(f"{opt_name:<10} {best_lr:>10.0e} {best_loss:>12.4f}")


if __name__ == "__main__":
    main()
