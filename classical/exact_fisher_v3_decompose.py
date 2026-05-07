"""
Adam Decomposition Experiment.

Question: Why does Adam outperform Exact+momentum at d=64?

Hypothesis: It's the form of v_t (Adam's adaptive scaling).
We test by holding everything else equal (β1, β2, bias correction)
and only varying what v_t represents.

Methods (all use β1=0.9 momentum, β2=0.999 EMA on v, bias correction):
  1. Adam (baseline): v_t = EMA of (mean batch gradient)^2
  2. Adam-EmpFish: v_t = EMA of mean per-sample (∇L_n)^2 = empirical Fisher diagonal
  3. Adam-TrueFish: v_t = EMA of diag(F_true), where F_true is computed periodically
  4. Adam-FullFish: use full F_true^{-1} instead of 1/sqrt(v_t) [Adam-style momentum]

Compare at d=64 to determine which feature(s) of Adam beat Exact+mom.
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
import json, os, time, copy, math

from exact_fisher_v3_sweep import (
    DEVICE, BATCH_SIZE, EVAL_EVERY, LOG_EVERY, FISHER_UPDATE_EVERY,
    N_FISHER_SAMPLES, DAMPING, OUTPUT_DIR,
    MarkovDataset, MicroTransformer, AllLayerFisher,
)

SEQ_LEN = 48
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8


# ═══════════════════════════════════════════════════════════════════════
# Helper: compute empirical Fisher diagonal from per-sample gradients
# ═══════════════════════════════════════════════════════════════════════

def compute_emp_fisher_diag_via_hooks(model, dataset, fisher_mgr, n_samples=512):
    """
    Compute empirical Fisher diagonal: E[g_i^2] over per-sample gradients.
    Returns dict: layer_name -> diagonal vector matching weight shape.
    """
    diag = {name: torch.zeros_like(info['module'].weight)
            for name, info in fisher_mgr.layers.items()}
    n_total = 0
    while n_total < n_samples:
        ids = dataset.sample(BATCH_SIZE, SEQ_LEN)
        # We need per-sample gradients. Approximate with small batches of 1.
        # For efficiency, use full batch and rely on hooks tracking activations/gradients.
        for b in range(min(BATCH_SIZE, n_samples - n_total)):
            single_id = ids[b:b+1]
            model.zero_grad()
            _, loss = model(single_id, single_id)
            loss.backward()
            for name, info in fisher_mgr.layers.items():
                w = info['module'].weight
                if w.grad is not None:
                    diag[name] = diag[name] + w.grad.detach() ** 2
            n_total += 1
    for name in diag:
        diag[name] = diag[name] / n_total
    return diag


def compute_true_fisher_diag(fisher_mgr):
    """Extract diagonal of true Fisher per layer (already computed in fisher_mgr)."""
    diag = {}
    for name, info in fisher_mgr.layers.items():
        if info['F'] is None:
            continue
        F_mat = info['F']
        # Reshape diagonal back to weight shape
        d_in, d_out = info['d_in'], info['d_out']
        diag_vec = torch.diagonal(F_mat).reshape(d_out, d_in)
        diag[name] = diag_vec
    return diag


# ═══════════════════════════════════════════════════════════════════════
# Generic Adam-style training with custom v_t
# ═══════════════════════════════════════════════════════════════════════

def train_adam_style(model, dataset, fisher_mgr, lr, total_steps,
                     v_mode="standard"):
    """
    v_mode:
      - 'standard'  : v_t = EMA((∇L)^2)  [vanilla Adam]
      - 'emp_fisher': v_t = EMA(diag(F_emp))  [per-sample squared gradients]
      - 'true_fisher': v_t = EMA(diag(F_true))  [true Fisher diagonal]
      - 'full_fisher': use F_true^{-1} g instead of g/sqrt(v); momentum on preconditioned
    """
    other_params = []
    target_layers = list(fisher_mgr.layers.keys())
    target_param_ids = set()
    for name in target_layers:
        target_param_ids.add(id(fisher_mgr.layers[name]['module'].weight))
    for p in model.parameters():
        if id(p) not in target_param_ids and p.requires_grad:
            other_params.append(p)
    other_opt = torch.optim.Adam(other_params, lr=1e-3)

    # State per layer
    m = {name: None for name in target_layers}
    v = {name: None for name in target_layers}

    history = {"train_loss": [], "steps": []}
    model.train()
    t0 = time.time()
    diverged = False

    for step in range(1, total_steps + 1):
        ids = dataset.sample(BATCH_SIZE, SEQ_LEN)
        model.zero_grad()
        _, loss = model(ids, ids)
        if not torch.isfinite(loss):
            diverged = True
            break
        loss.backward()

        # Update v_t for emp/true Fisher modes (computed externally, less frequent)
        if v_mode in ("emp_fisher", "true_fisher", "full_fisher"):
            if step % FISHER_UPDATE_EVERY == 1 or any(vv is None for vv in v.values()):
                if v_mode == "emp_fisher":
                    new_v = compute_emp_fisher_diag_via_hooks(
                        model, dataset, fisher_mgr, n_samples=256)
                    # Restore gradients for current step
                    model.zero_grad()
                    _, loss_again = model(ids, ids)
                    loss_again.backward()
                elif v_mode == "true_fisher":
                    fisher_mgr.collect_and_compute(dataset,
                                                    n_samples=N_FISHER_SAMPLES // 2,
                                                    mode="exact")
                    new_v = compute_true_fisher_diag(fisher_mgr)
                    model.zero_grad()
                    _, loss_again = model(ids, ids)
                    loss_again.backward()
                elif v_mode == "full_fisher":
                    fisher_mgr.collect_and_compute(dataset,
                                                    n_samples=N_FISHER_SAMPLES // 2,
                                                    mode="exact")
                    new_v = None  # not used in full_fisher mode

                if new_v is not None:
                    for name in target_layers:
                        if v[name] is None:
                            v[name] = new_v[name]
                        else:
                            v[name] = BETA2 * v[name] + (1 - BETA2) * new_v[name]

        # Per-layer parameter update
        for name in target_layers:
            info = fisher_mgr.layers[name]
            w = info['module'].weight
            if w.grad is None:
                continue
            g = w.grad.data.float()

            # Compute "preconditioned gradient" for momentum
            if v_mode == "standard":
                # vanilla Adam: v_t = EMA(g^2)
                if v[name] is None:
                    v[name] = (1 - BETA2) * g ** 2
                else:
                    v[name] = BETA2 * v[name] + (1 - BETA2) * g ** 2
                v_hat = v[name] / (1 - BETA2 ** step)
                precond = g / (torch.sqrt(v_hat) + EPS)
            elif v_mode in ("emp_fisher", "true_fisher"):
                v_hat = v[name] / (1 - BETA2 ** max(step, 1))
                precond = g / (torch.sqrt(v_hat.abs()) + EPS)
            elif v_mode == "full_fisher":
                precond = fisher_mgr.precondition_exact(name, g)

            if not torch.all(torch.isfinite(precond)):
                diverged = True
                break

            # Momentum (with bias correction)
            if m[name] is None:
                m[name] = (1 - BETA1) * precond
            else:
                m[name] = BETA1 * m[name] + (1 - BETA1) * precond
            m_hat = m[name] / (1 - BETA1 ** step)

            w.data -= lr * m_hat

        if diverged:
            break
        other_opt.step()

        if step % LOG_EVERY == 0:
            history["train_loss"].append(loss.item())
            history["steps"].append(step)
        if step % EVAL_EVERY == 0:
            elapsed = time.time() - t0
            print(f"      step {step:>5}  loss={loss.item():.4f}  t={elapsed:.0f}s")

    history["diverged"] = diverged
    return history


# ═══════════════════════════════════════════════════════════════════════
# Main: at d=64, compare Adam variants
# ═══════════════════════════════════════════════════════════════════════

def main():
    print(f"Device: {DEVICE}")
    torch.manual_seed(42)
    dataset = MarkovDataset()

    print("=" * 70)
    print("d=64 Adam Decomposition: which v_t form drives Adam's advantage?")
    print("=" * 70)

    model_template = MicroTransformer(d_model=64, n_layers=2, ff_mult=2).to(DEVICE)
    n_params = sum(p.numel() for p in model_template.parameters())
    print(f"Model: d=64, {n_params:,} params")
    base_state = copy.deepcopy(model_template.state_dict())
    del model_template

    # Different v_t modes; lr-tune each separately
    configs = [
        ("Adam (baseline)",         "standard",     [1e-3, 3e-3, 1e-2]),
        ("Adam-EmpFisher (per-sample diag)", "emp_fisher",   [1e-3, 3e-3, 1e-2]),
        ("Adam-TrueFisher (true diag)",      "true_fisher",  [1e-3, 3e-3, 1e-2]),
        ("Adam-FullFisher (full F^-1)",      "full_fisher",  [1e-3, 3e-3, 1e-2]),
    ]
    TOTAL_STEPS = 1500

    results = {}
    for name, v_mode, lr_list in configs:
        print(f"\n--- {name} ({v_mode}) ---")
        results[name] = {}
        for lr in lr_list:
            print(f"  lr={lr:.0e}")
            model = MicroTransformer(d_model=64, n_layers=2, ff_mult=2).to(DEVICE)
            model.load_state_dict(base_state)
            mgr = AllLayerFisher(model, damping=DAMPING)
            mgr.collect_and_compute(dataset, mode="exact")
            history = train_adam_style(model, dataset, mgr, lr, TOTAL_STEPS, v_mode)
            results[name][f"lr={lr:.0e}"] = {"lr": lr, "history": history}
            mgr.cleanup()
            del model, mgr
            torch.cuda.empty_cache()

    out_path = os.path.join(OUTPUT_DIR, "exact_fisher_decompose_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # Summary
    print("\n" + "=" * 70)
    print("ADAM DECOMPOSITION SUMMARY (d=64)")
    print("=" * 70)
    print(f"{'Method':<40} {'Best LR':>10} {'Best Loss':>12}")
    for name in results:
        best_lr, best_loss = None, float("inf")
        for lr_key, run in results[name].items():
            ls = run["history"]["train_loss"]
            if ls and not run["history"].get("diverged"):
                if min(ls) < best_loss:
                    best_loss = min(ls)
                    best_lr = run["lr"]
        if best_lr is not None:
            print(f"{name:<40} {best_lr:>10.0e} {best_loss:>12.4f}")
        else:
            print(f"{name:<40} {'DIVERGED':>10}")

    print(f"\nReference (from previous d=64 sweeps):")
    print(f"  Adam standard:      4.0874")
    print(f"  Exact full Fisher:  4.1343")
    print(f"  Exact + momentum:   4.1274")
    print(f"  K-FAC:              4.1573")
    print(f"  SGD:                4.1443")


if __name__ == "__main__":
    main()
