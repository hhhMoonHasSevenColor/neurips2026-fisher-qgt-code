"""
Why does Adam win? Mechanism-level decomposition.

Hypotheses to test:
  H1: Adam-TrueFisher just needed higher LR to compensate for larger v_t
      → Test by extending LR sweep
  H2: The sqrt vs no-sqrt matters: 1/sqrt(v) vs 1/v
      → Test "Adam-TrueFisher-NoSqrt" = use 1/diag(F) directly (no sqrt)
  H3: Per-parameter scaling alone is enough
      → Test "Adagrad-style" = sum(g_sq) without EMA decay
  H4: Adam wins via signal-to-noise heuristic
      → Test "Adam-NoVariance" = use only |mean grad|, separating Var vs mean

All experiments at d=64, with proper LR sweep.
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


def compute_true_fisher_diag(fisher_mgr):
    diag = {}
    for name, info in fisher_mgr.layers.items():
        if info['F'] is None:
            continue
        F_mat = info['F']
        d_in, d_out = info['d_in'], info['d_out']
        diag_vec = torch.diagonal(F_mat).reshape(d_out, d_in)
        diag[name] = diag_vec
    return diag


def train_variant(model, dataset, fisher_mgr, lr, total_steps, mode):
    """
    mode:
      - 'adam'                   : standard Adam (1/sqrt(v))
      - 'adam_truefisher_sqrt'   : Adam with diag(F) instead of g_sq, still 1/sqrt
      - 'adam_truefisher_nosqrt' : use diag(F)^{-1} directly, no sqrt
      - 'adam_truefisher_full'   : use full F^{-1}, no sqrt
      - 'adagrad_like'           : v_t = cumulative sum of g_sq, 1/sqrt(v)
      - 'no_variance_adam'       : v_t = (sign-aware mean grad EMA)², excluding variance
    """
    target_layers = list(fisher_mgr.layers.keys())
    target_param_ids = set(id(fisher_mgr.layers[n]['module'].weight)
                           for n in target_layers)
    other_params = [p for p in model.parameters()
                    if id(p) not in target_param_ids and p.requires_grad]
    other_opt = torch.optim.Adam(other_params, lr=1e-3)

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

        # Update Fisher-based v_t periodically
        if mode in ("adam_truefisher_sqrt", "adam_truefisher_nosqrt", "adam_truefisher_full"):
            if step % FISHER_UPDATE_EVERY == 1 or any(vv is None for vv in v.values()):
                fisher_mgr.collect_and_compute(dataset,
                                                n_samples=N_FISHER_SAMPLES // 2,
                                                mode="exact")
                model.zero_grad()
                _, loss_again = model(ids, ids)
                loss_again.backward()
                if mode != "adam_truefisher_full":
                    new_v = compute_true_fisher_diag(fisher_mgr)
                    for name in target_layers:
                        if v[name] is None:
                            v[name] = new_v[name]
                        else:
                            v[name] = BETA2 * v[name] + (1 - BETA2) * new_v[name]

        for name in target_layers:
            info = fisher_mgr.layers[name]
            w = info['module'].weight
            if w.grad is None:
                continue
            g = w.grad.data.float()

            # Compute preconditioned gradient
            if mode == "adam":
                if v[name] is None:
                    v[name] = (1 - BETA2) * g ** 2
                else:
                    v[name] = BETA2 * v[name] + (1 - BETA2) * g ** 2
                v_hat = v[name] / (1 - BETA2 ** step)
                precond = g / (torch.sqrt(v_hat) + EPS)

            elif mode == "adam_truefisher_sqrt":
                v_hat = v[name] / (1 - BETA2 ** max(step, 1))
                precond = g / (torch.sqrt(v_hat.abs()) + EPS)

            elif mode == "adam_truefisher_nosqrt":
                v_hat = v[name] / (1 - BETA2 ** max(step, 1))
                # Use 1/v directly, no sqrt; clamp for stability
                precond = g / (v_hat.abs() + DAMPING)

            elif mode == "adam_truefisher_full":
                # Use full F^{-1} on gradient
                precond = fisher_mgr.precondition_exact(name, g)

            elif mode == "adagrad_like":
                # Cumulative sum (no decay)
                if v[name] is None:
                    v[name] = g ** 2
                else:
                    v[name] = v[name] + g ** 2
                precond = g / (torch.sqrt(v[name]) + EPS)

            elif mode == "no_variance_adam":
                # Track running MEAN of g (not g_sq), then square at use-time
                # This isolates "Adam = sign-aware running mean magnitude"
                if v[name] is None:
                    v[name] = (1 - BETA2) * g  # running mean of gradient
                else:
                    v[name] = BETA2 * v[name] + (1 - BETA2) * g
                v_hat = v[name] / (1 - BETA2 ** step)
                # Use sqrt of squared running mean
                precond = g / (v_hat.abs() + EPS)

            else:
                raise ValueError(mode)

            if not torch.all(torch.isfinite(precond)):
                diverged = True
                break

            # Standard momentum + bias correction (uniform across modes)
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


def main():
    print(f"Device: {DEVICE}")
    torch.manual_seed(42)
    dataset = MarkovDataset()

    print("=" * 70)
    print("d=64 Adam Mechanism Decomposition")
    print("=" * 70)

    model_template = MicroTransformer(d_model=64, n_layers=2, ff_mult=2).to(DEVICE)
    n_params = sum(p.numel() for p in model_template.parameters())
    print(f"Model: d=64, {n_params:,} params")
    base_state = copy.deepcopy(model_template.state_dict())
    del model_template

    # Extended LR sweeps targeted at each method's likely optimal range
    configs = [
        # Adam baseline (already known but rerun for consistency)
        ("Adam (standard)",                "adam",
         [1e-3, 3e-3, 1e-2]),

        # H1: Adam-TrueFisher needed higher LR
        ("Adam-TrueFisher (sqrt)",         "adam_truefisher_sqrt",
         [1e-2, 3e-2, 1e-1, 3e-1, 1e0]),

        # H2: sqrt vs no-sqrt for Fisher diagonal
        ("Adam-TrueFisher (no sqrt)",      "adam_truefisher_nosqrt",
         [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]),

        # AdaGrad-style: cumulative sum, no EMA decay
        ("AdaGrad-like (cumulative g_sq)",  "adagrad_like",
         [3e-3, 1e-2, 3e-2, 1e-1]),

        # Test if "running mean of g squared" works (Adam-like but signed)
        ("Adam (mean-g instead of g_sq)",    "no_variance_adam",
         [3e-4, 1e-3, 3e-3, 1e-2]),
    ]
    TOTAL_STEPS = 1500

    results = {}
    for name, mode, lr_list in configs:
        print(f"\n--- {name} ({mode}) ---")
        results[name] = {}
        for lr in lr_list:
            print(f"  lr={lr:.0e}")
            model = MicroTransformer(d_model=64, n_layers=2, ff_mult=2).to(DEVICE)
            model.load_state_dict(base_state)
            mgr = AllLayerFisher(model, damping=DAMPING)
            mgr.collect_and_compute(dataset, mode="exact")
            history = train_variant(model, dataset, mgr, lr, TOTAL_STEPS, mode)
            results[name][f"lr={lr:.0e}"] = {"lr": lr, "history": history}
            mgr.cleanup()
            del model, mgr
            torch.cuda.empty_cache()

    out_path = os.path.join(OUTPUT_DIR, "exact_fisher_adam_mechanisms_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    print("\n" + "=" * 70)
    print("ADAM MECHANISMS SUMMARY (d=64)")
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


if __name__ == "__main__":
    main()
