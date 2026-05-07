"""
Exact Fisher + Momentum experiment.

Question: Does adding momentum to Exact Fisher recover Adam's scaling advantage?

If yes: Adam's d=64 dominance comes from momentum, not from Adam-specific structure.
        The structural-Fisher-information argument is preserved.

If no:  Adam has some other mechanism (bias correction, adaptive lr, etc.) that
        full Fisher cannot replicate. The structural argument is weaker.

Compare at both d=32 and d=64:
  - Adam (already done, baseline)
  - Exact Fisher (already done, baseline)
  - Exact Fisher + heavy-ball momentum (preconditioned momentum)
  - Optionally: K-FAC + momentum (sanity check)
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
import json, os, time, copy, math

from exact_fisher_v3_sweep import (
    DEVICE, BATCH_SIZE, EVAL_EVERY, LOG_EVERY, FISHER_UPDATE_EVERY,
    N_FISHER_SAMPLES, DAMPING, OUTPUT_DIR,
    MarkovDataset, MicroTransformer, AllLayerFisher,
)

# ═══════════════════════════════════════════════════════════════════════
# Training with momentum
# ═══════════════════════════════════════════════════════════════════════

def train_with_momentum(model, dataset, mode, fisher_mgr, lr, total_steps,
                         beta=0.9):
    """
    mode: 'exact_mom' | 'kfac_mom'
    Preconditioned momentum (Adam-style):
        m_t = beta * m_{t-1} + (1 - beta) * F^{-1} g_t
        theta_{t+1} = theta_t - lr * m_t

    Other parameters use Adam (same as before).
    """
    precond_params = set()
    for info in fisher_mgr.layers.values():
        precond_params.add(id(info['module'].weight))
    other_params = [p for p in model.parameters()
                    if id(p) not in precond_params and p.requires_grad]
    other_opt = torch.optim.Adam(other_params, lr=1e-3)

    # Initialize momentum buffers per layer
    m_buffer = {name: None for name in fisher_mgr.layers}

    history = {"train_loss": [], "steps": []}
    model.train()
    t0 = time.time()
    diverged = False

    for step in range(1, total_steps + 1):
        ids = dataset.sample(BATCH_SIZE, SEQ_LEN := 48)
        model.zero_grad()
        _, loss = model(ids, ids)
        if not torch.isfinite(loss):
            diverged = True
            break
        loss.backward()

        for name, info in fisher_mgr.layers.items():
            w = info['module'].weight
            if w.grad is None:
                continue
            if mode == "exact_mom":
                precond = fisher_mgr.precondition_exact(name, w.grad.data)
            elif mode == "kfac_mom":
                precond = fisher_mgr.precondition_kfac(name, w.grad.data)
            else:
                raise ValueError(mode)

            if not torch.all(torch.isfinite(precond)):
                diverged = True
                break

            # Heavy-ball / Adam-style momentum on preconditioned gradient
            if m_buffer[name] is None:
                m_buffer[name] = (1 - beta) * precond.float()
            else:
                m_buffer[name] = beta * m_buffer[name] + (1 - beta) * precond.float()

            w.data -= lr * m_buffer[name]

        if diverged:
            break

        other_opt.step()

        if mode in ("exact_mom", "kfac_mom") and step % FISHER_UPDATE_EVERY == 0:
            fisher_mgr.collect_and_compute(
                dataset, n_samples=N_FISHER_SAMPLES // 2,
                mode=("exact" if mode == "exact_mom" else "kfac"))

        if step % LOG_EVERY == 0:
            history["train_loss"].append(loss.item())
            history["steps"].append(step)
        if step % EVAL_EVERY == 0:
            elapsed = time.time() - t0
            print(f"      step {step:>5}  loss={loss.item():.4f}  t={elapsed:.0f}s")

    history["diverged"] = diverged
    return history


# ═══════════════════════════════════════════════════════════════════════
# Main: LR sweep at d=32 and d=64 for Exact+momentum and K-FAC+momentum
# ═══════════════════════════════════════════════════════════════════════

def run_sweep_at_scale(d_model, total_steps=1500):
    """LR sweep for Exact+mom, K-FAC+mom at given d_model."""
    print(f"\n{'='*70}")
    print(f"d={d_model} sweep: Exact+mom and K-FAC+mom")
    print(f"{'='*70}")

    torch.manual_seed(42)
    dataset = MarkovDataset()

    model_template = MicroTransformer(d_model=d_model, n_layers=2, ff_mult=2).to(DEVICE)
    n_params = sum(p.numel() for p in model_template.parameters())
    print(f"Model: d={d_model}, 2 layers, {n_params:,} params")
    base_state = copy.deepcopy(model_template.state_dict())
    del model_template

    sweeps = [
        ("Exact+mom", "exact_mom", [3e-4, 1e-3, 3e-3, 1e-2]),
        ("K-FAC+mom", "kfac_mom",  [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]),
    ]

    results = {}
    for name, mode, lr_list in sweeps:
        print(f"\n--- {name} ---")
        results[name] = {}
        for lr in lr_list:
            print(f"  lr={lr:.0e}")
            model = MicroTransformer(d_model=d_model, n_layers=2, ff_mult=2).to(DEVICE)
            model.load_state_dict(base_state)
            mgr = AllLayerFisher(model, damping=DAMPING)
            mgr.collect_and_compute(
                dataset, mode=("exact" if mode == "exact_mom" else "kfac"))
            history = train_with_momentum(model, dataset, mode, mgr, lr,
                                          total_steps, beta=0.9)
            results[name][f"lr={lr:.0e}"] = {"lr": lr, "history": history}
            mgr.cleanup()
            del model, mgr
            torch.cuda.empty_cache()

    return results


def main():
    print(f"Device: {DEVICE}")

    out = {}

    # d=32 sweep
    out["d32_mom"] = run_sweep_at_scale(d_model=32, total_steps=1500)

    # d=64 sweep
    out["d64_mom"] = run_sweep_at_scale(d_model=64, total_steps=1500)

    out_path = os.path.join(OUTPUT_DIR, "exact_fisher_momentum_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # Summary
    print(f"\n{'='*70}")
    print("FINAL SUMMARY: Exact+momentum vs Adam vs Exact (no mom)")
    print(f"{'='*70}")

    for scale_key in ["d32_mom", "d64_mom"]:
        d = scale_key.replace("_mom", "").replace("d", "d=")
        print(f"\nScale {d}:")
        print(f"  {'Method':<20} {'Best LR':>10} {'Best Loss':>12}")
        for method_name, runs in out[scale_key].items():
            best_lr, best_loss = None, float("inf")
            for lr_key, run in runs.items():
                ls = run["history"]["train_loss"]
                if ls and not run["history"].get("diverged"):
                    if min(ls) < best_loss:
                        best_loss = min(ls)
                        best_lr = run["lr"]
            if best_lr is not None:
                print(f"  {method_name:<20} {best_lr:>10.0e} {best_loss:>12.4f}")

    # Reference: existing Exact and Adam baselines
    print(f"\nReference (from previous experiments):")
    print(f"  d=32: Adam=4.141 (lr=3e-3), Exact=4.143 (lr=1e-2)")
    print(f"  d=64: Adam=4.087 (lr=3e-3), Exact=4.134 (lr=3e-3)")


if __name__ == "__main__":
    main()
