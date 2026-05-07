"""
Exact Fisher Experiment v3 -- LR Sweep + Scaling Study
=========================================================

Purpose:
  1. Confirm that Exact Fisher's advantage over K-FAC/Adam/SGD is robust
     to learning rate choice (not lr cherry-picking).
  2. Confirm that the advantage persists or grows when scaled to a larger
     model (d=64, ~130K params).

Phase 1: LR sweep on d=32 micro-Transformer
  - 4 optimizers x 4 learning rates x 1500 steps
  - Compare best-loss across LR per optimizer

Phase 2: Scale-up to d=64 with best-LR per optimizer
  - 4 optimizers x best-lr x 2000 steps
  - Compare best-loss + final-loss

Output: comprehensive JSON + matplotlib comparison plot
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import os
import time
import copy
import math
import argparse

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Default hyperparameters (overridable per phase) ──
VOCAB_SIZE = 64
SEQ_LEN = 48
BATCH_SIZE = 64
EVAL_EVERY = 100
LOG_EVERY = 10
FISHER_UPDATE_EVERY = 200
N_FISHER_SAMPLES = 1024
DAMPING = 1e-4

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════════════════════════════════
# Markov dataset
# ═══════════════════════════════════════════════════════════════════════

class MarkovDataset:
    def __init__(self, vocab_size=VOCAB_SIZE, order=2, seed=42):
        rng = np.random.RandomState(seed)
        self.vocab_size = vocab_size
        self.order = order
        n_contexts = vocab_size ** order
        self.trans = np.zeros((n_contexts, vocab_size), dtype=np.float32)
        for i in range(n_contexts):
            self.trans[i] = rng.dirichlet(np.ones(vocab_size) * 0.3)
        self.trans_torch = torch.from_numpy(self.trans).to(DEVICE)

    def sample(self, batch_size, seq_len):
        seqs = torch.zeros(batch_size, seq_len, dtype=torch.long, device=DEVICE)
        seqs[:, :self.order] = torch.randint(0, self.vocab_size,
                                              (batch_size, self.order), device=DEVICE)
        for t in range(self.order, seq_len):
            ctx = 0
            for k in range(self.order):
                ctx = ctx * self.vocab_size + seqs[:, t - self.order + k]
            probs = self.trans_torch[ctx]
            seqs[:, t] = torch.multinomial(probs, 1).squeeze(-1)
        return seqs


# ═══════════════════════════════════════════════════════════════════════
# Micro-Transformer (parameterized by d_model)
# ═══════════════════════════════════════════════════════════════════════

class MicroLayer(nn.Module):
    def __init__(self, d, n_heads, ff_mult):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.d_head = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.ff1 = nn.Linear(d, d * ff_mult, bias=False)
        self.ff2 = nn.Linear(d * ff_mult, d, bias=False)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:,:,0], qkv[:,:,1], qkv[:,:,2]
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
        attn = (q @ k.transpose(-2,-1)) / math.sqrt(self.d_head)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        attn = attn.masked_fill(mask, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.out_proj(out)
        h = self.ln2(x)
        x = x + self.ff2(F.gelu(self.ff1(h)))
        return x


class MicroTransformer(nn.Module):
    def __init__(self, d_model=32, n_heads=4, n_layers=2, ff_mult=2):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_embed = nn.Embedding(SEQ_LEN, d_model)
        self.layers = nn.ModuleList([
            MicroLayer(d_model, n_heads, ff_mult) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)

    def forward(self, ids, labels=None):
        B, T = ids.shape
        x = self.embed(ids) + self.pos_embed(torch.arange(T, device=ids.device))
        for layer in self.layers:
            x = layer(x)
        logits = self.ln_f(x)
        logits = self.head(logits)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:,:-1].reshape(-1, logits.shape[-1]),
                                   labels[:,1:].reshape(-1))
        return logits, loss


# ═══════════════════════════════════════════════════════════════════════
# Fisher computation manager
# ═══════════════════════════════════════════════════════════════════════

class AllLayerFisher:
    def __init__(self, model, damping=DAMPING):
        self.model = model
        self.damping = damping
        self.layers = {}
        self._hooks = []
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and 'head' not in name:
                d_in = mod.weight.shape[1]
                d_out = mod.weight.shape[0]
                self.layers[name] = {
                    'module': mod, 'd_in': d_in, 'd_out': d_out,
                    'n_params': d_in * d_out,
                    'A': None, 'G': None, 'A_inv': None, 'G_inv': None,
                    'F': None, 'F_inv': None,
                    '_act': None, '_grad': None,
                }
                fh = mod.register_forward_hook(self._make_fwd(name))
                bh = mod.register_full_backward_hook(self._make_bwd(name))
                self._hooks.extend([fh, bh])
        total_mem = sum(info['n_params']**2 * 4 / 1e6 for info in self.layers.values())
        print(f"  {len(self.layers)} linear layers, total Fisher: {total_mem:.0f} MB")

    def _make_fwd(self, name):
        def hook(mod, inp, out):
            act = inp[0].detach()
            if act.dim() == 3:
                act = act.reshape(-1, act.shape[-1])
            self.layers[name]['_act'] = act
        return hook

    def _make_bwd(self, name):
        def hook(mod, gi, go):
            grad = go[0].detach()
            if grad.dim() == 3:
                grad = grad.reshape(-1, grad.shape[-1])
            self.layers[name]['_grad'] = grad
        return hook

    def collect_and_compute(self, dataset, n_samples=None, mode="both"):
        """mode: 'kfac', 'exact', or 'both'."""
        if n_samples is None:
            n_samples = N_FISHER_SAMPLES
        buffers = {name: {'a': [], 'g': []} for name in self.layers}
        self.model.train()
        collected = 0
        while collected < n_samples:
            ids = dataset.sample(BATCH_SIZE, SEQ_LEN)
            self.model.zero_grad()
            _, loss = self.model(ids, ids)
            loss.backward()
            for name, info in self.layers.items():
                a, g = info['_act'], info['_grad']
                if a is not None and g is not None:
                    n = a.shape[0]
                    n_keep = min(32, n)
                    idx = torch.randperm(n, device=DEVICE)[:n_keep]
                    buffers[name]['a'].append(a[idx].float())
                    buffers[name]['g'].append(g[idx].float())
                info['_act'] = None
                info['_grad'] = None
            collected += 32

        avg_kfac_err = 0.0
        n_layers = 0
        for name, info in self.layers.items():
            all_a = torch.cat(buffers[name]['a'], dim=0)[:n_samples]
            all_g = torch.cat(buffers[name]['g'], dim=0)[:n_samples]
            N = all_a.shape[0]
            d_in, d_out = info['d_in'], info['d_out']
            n_p = info['n_params']

            # K-FAC factors (always compute)
            A = (all_a.T @ all_a) / N
            G = (all_g.T @ all_g) / N
            info['A'] = A
            info['G'] = G
            pi = torch.sqrt(
                (torch.trace(A)/d_in) / (torch.trace(G)/d_out + 1e-10)
            ).clamp(0.01, 100.0)
            info['A_inv'] = torch.linalg.inv(
                A + (self.damping * pi) * torch.eye(d_in, device=DEVICE))
            info['G_inv'] = torch.linalg.inv(
                G + (self.damping / pi) * torch.eye(d_out, device=DEVICE))

            # Exact Fisher (only if needed)
            if mode in ("exact", "both"):
                F_mat = torch.zeros(n_p, n_p, device=DEVICE)
                for s in range(0, N, 64):
                    e = min(s + 64, N)
                    ac = all_a[s:e]
                    gc = all_g[s:e]
                    outer = gc.unsqueeze(2) * ac.unsqueeze(1)
                    vecs = outer.reshape(e - s, -1)
                    F_mat += vecs.T @ vecs
                F_mat /= N
                info['F'] = F_mat
                info['F_inv'] = torch.linalg.inv(
                    F_mat + self.damping * torch.eye(n_p, device=DEVICE))
                F_kfac = torch.kron(G, A)
                rel_err = (F_mat - F_kfac).norm() / (F_mat.norm() + 1e-10)
                avg_kfac_err += rel_err.item()
                n_layers += 1
                del F_mat, F_kfac
            del all_a, all_g
            buffers[name] = None

        if n_layers > 0:
            avg_kfac_err /= n_layers
            return avg_kfac_err
        return None

    def precondition_exact(self, name, grad):
        info = self.layers[name]
        if info['F_inv'] is None:
            return grad
        g_vec = grad.reshape(-1).float()
        return (info['F_inv'] @ g_vec).reshape(grad.shape).to(grad.dtype)

    def precondition_kfac(self, name, grad):
        info = self.layers[name]
        if info['A_inv'] is None:
            return grad
        return (info['G_inv'] @ grad.float() @ info['A_inv']).to(grad.dtype)

    def cleanup(self):
        for h in self._hooks:
            h.remove()


# ═══════════════════════════════════════════════════════════════════════
# Training (single config)
# ═══════════════════════════════════════════════════════════════════════

def train_one(model, dataset, mode, fisher_mgr, lr, total_steps):
    """mode: 'sgd' | 'adam' | 'kfac' | 'exact'"""
    precond_params = set()
    if mode in ("kfac", "exact") and fisher_mgr is not None:
        for info in fisher_mgr.layers.values():
            precond_params.add(id(info['module'].weight))
    other_params = [p for p in model.parameters()
                    if id(p) not in precond_params and p.requires_grad]

    if mode == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif mode == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    else:
        other_opt = torch.optim.Adam(other_params, lr=1e-3)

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
        if mode in ("sgd", "adam"):
            optimizer.step()
        else:
            for name, info in fisher_mgr.layers.items():
                w = info['module'].weight
                if w.grad is None:
                    continue
                if mode == "exact":
                    precond = fisher_mgr.precondition_exact(name, w.grad.data)
                else:
                    precond = fisher_mgr.precondition_kfac(name, w.grad.data)
                if not torch.all(torch.isfinite(precond)):
                    diverged = True
                    break
                w.data -= lr * precond.float()
            if diverged:
                break
            other_opt.step()
        if mode in ("kfac", "exact") and step % FISHER_UPDATE_EVERY == 0:
            fisher_mgr.collect_and_compute(dataset, n_samples=N_FISHER_SAMPLES // 2,
                                           mode=("exact" if mode == "exact" else "kfac"))

        if step % LOG_EVERY == 0:
            history["train_loss"].append(loss.item())
            history["steps"].append(step)
        if step % EVAL_EVERY == 0:
            elapsed = time.time() - t0
            print(f"      step {step:>5}  loss={loss.item():.4f}  t={elapsed:.0f}s")

    if diverged:
        print(f"      DIVERGED at step {step}")
        history["diverged"] = True
        history["diverged_at"] = step
    else:
        history["diverged"] = False

    return history


# ═══════════════════════════════════════════════════════════════════════
# Phase 1: LR sweep on d=32
# ═══════════════════════════════════════════════════════════════════════

def phase1_lr_sweep(dataset, total_steps=1500):
    """4 optimizers x 4 learning rates."""
    print("\n" + "=" * 70)
    print("PHASE 1: LR SWEEP on d=32 micro-Transformer")
    print("=" * 70)

    model_template = MicroTransformer(d_model=32, n_layers=2, ff_mult=2).to(DEVICE)
    n_params = sum(p.numel() for p in model_template.parameters())
    print(f"Model: d=32, 2 layers, {n_params:,} params")
    base_state = copy.deepcopy(model_template.state_dict())
    del model_template

    # LR grids per optimizer (covering reasonable range)
    sweep_configs = [
        # (name, mode, lr_list)
        ("SGD",   "sgd",   [3e-3, 1e-2, 3e-2, 1e-1]),
        ("Adam",  "adam",  [1e-4, 3e-4, 1e-3, 3e-3]),
        ("K-FAC", "kfac",  [1e-3, 3e-3, 1e-2, 3e-2]),
        ("Exact", "exact", [1e-3, 3e-3, 1e-2, 3e-2]),
    ]

    all_results = {}
    for opt_name, mode, lr_list in sweep_configs:
        print(f"\n--- {opt_name} (mode={mode}) ---")
        all_results[opt_name] = {}
        for lr in lr_list:
            print(f"  lr={lr:.0e}")
            model = MicroTransformer(d_model=32, n_layers=2, ff_mult=2).to(DEVICE)
            model.load_state_dict(base_state)
            mgr = None
            if mode in ("kfac", "exact"):
                mgr = AllLayerFisher(model, damping=DAMPING)
                mgr.collect_and_compute(dataset,
                                        mode=("exact" if mode == "exact" else "kfac"))
            history = train_one(model, dataset, mode, mgr, lr, total_steps)
            all_results[opt_name][f"lr={lr:.0e}"] = {
                "lr": lr,
                "history": history,
            }
            if mgr is not None:
                mgr.cleanup()
            del model, mgr
            torch.cuda.empty_cache()

    # Identify best lr per optimizer
    print("\n" + "-" * 70)
    print("Phase 1 best-LR summary:")
    print(f"{'Optimizer':<12} {'Best LR':>10} {'Best Loss':>12} {'Final Loss':>12}")
    best_lrs = {}
    for opt_name in all_results:
        best_lr = None
        best_loss = float("inf")
        for lr_key, run in all_results[opt_name].items():
            losses = run["history"]["train_loss"]
            if not losses or run["history"].get("diverged"):
                continue
            run_best = min(losses)
            if run_best < best_loss:
                best_loss = run_best
                best_lr = run["lr"]
        if best_lr is not None:
            final_loss = all_results[opt_name][f"lr={best_lr:.0e}"]["history"]["train_loss"][-1]
            print(f"{opt_name:<12} {best_lr:>10.0e} {best_loss:>12.4f} {final_loss:>12.4f}")
            best_lrs[opt_name] = (best_lr, mode_for_name(opt_name))
        else:
            print(f"{opt_name:<12} ALL DIVERGED")

    return all_results, best_lrs


def mode_for_name(name):
    return {"SGD":"sgd", "Adam":"adam", "K-FAC":"kfac", "Exact":"exact"}[name]


# ═══════════════════════════════════════════════════════════════════════
# Phase 2: Scale up to d=64
# ═══════════════════════════════════════════════════════════════════════

def phase2_scaleup(dataset, best_lrs, total_steps=2000):
    print("\n" + "=" * 70)
    print("PHASE 2: SCALE UP to d=64 micro-Transformer")
    print("=" * 70)

    model_template = MicroTransformer(d_model=64, n_layers=2, ff_mult=2).to(DEVICE)
    n_params = sum(p.numel() for p in model_template.parameters())
    print(f"Model: d=64, 2 layers, {n_params:,} params")
    base_state = copy.deepcopy(model_template.state_dict())
    del model_template

    all_results = {}
    for opt_name, (lr, mode) in best_lrs.items():
        print(f"\n--- {opt_name} (mode={mode}, lr={lr:.0e}) ---")
        model = MicroTransformer(d_model=64, n_layers=2, ff_mult=2).to(DEVICE)
        model.load_state_dict(base_state)
        mgr = None
        if mode in ("kfac", "exact"):
            mgr = AllLayerFisher(model, damping=DAMPING)
            mgr.collect_and_compute(dataset,
                                    mode=("exact" if mode == "exact" else "kfac"))
        history = train_one(model, dataset, mode, mgr, lr, total_steps)
        all_results[opt_name] = {"lr": lr, "history": history}
        if mgr is not None:
            mgr.cleanup()
        del model, mgr
        torch.cuda.empty_cache()
    return all_results


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-only", action="store_true",
                        help="Only run Phase 1 (LR sweep on d=32)")
    parser.add_argument("--phase2-only", action="store_true",
                        help="Only run Phase 2 (skip sweep, use defaults)")
    parser.add_argument("--phase1-steps", type=int, default=1500)
    parser.add_argument("--phase2-steps", type=int, default=2000)
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    torch.manual_seed(42)
    dataset = MarkovDataset()

    out = {}

    if not args.phase2_only:
        p1, best_lrs = phase1_lr_sweep(dataset, total_steps=args.phase1_steps)
        out["phase1"] = p1
        out["best_lrs"] = {k: {"lr": v[0], "mode": v[1]} for k, v in best_lrs.items()}
    else:
        # Best LRs from completed Phase 1 (1500 steps on d=32 Markov-2 task)
        best_lrs = {
            "SGD":   (1e-1, "sgd"),
            "Adam":  (3e-3, "adam"),
            "K-FAC": (3e-2, "kfac"),
            "Exact": (1e-2, "exact"),
        }

    if not args.phase1_only:
        # If --phase2-only, try to load Phase 1 results from disk to use correct best LRs
        if args.phase2_only:
            try:
                with open(os.path.join(OUTPUT_DIR, "exact_fisher_v3_results.json")) as f:
                    prev = json.load(f)
                if "best_lrs" in prev:
                    best_lrs = {k: (v["lr"], v["mode"]) for k, v in prev["best_lrs"].items()}
                    print(f"Loaded best LRs from previous Phase 1: {best_lrs}")
                elif "phase1" in prev:
                    # Recompute from phase1
                    new_best = {}
                    for opt_name, runs in prev["phase1"].items():
                        best_lr, best_loss = None, float("inf")
                        for lr_key, run in runs.items():
                            ls = run["history"]["train_loss"]
                            if ls and not run["history"].get("diverged"):
                                if min(ls) < best_loss:
                                    best_loss = min(ls)
                                    best_lr = run["lr"]
                        if best_lr is not None:
                            new_best[opt_name] = (best_lr, mode_for_name(opt_name))
                    best_lrs = new_best
                    print(f"Computed best LRs from previous Phase 1: {best_lrs}")
            except (FileNotFoundError, KeyError) as e:
                print(f"Could not load best LRs from disk ({e}); using defaults")

        p2 = phase2_scaleup(dataset, best_lrs, total_steps=args.phase2_steps)
        out["phase2"] = p2

    out_path = os.path.join(OUTPUT_DIR, "exact_fisher_v3_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # Summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    if "phase1" in out:
        print("\nPhase 1 (d=32, LR sweep): best loss across LRs")
        print(f"{'Optimizer':<12} {'Best LR':>10} {'Best Loss':>12} {'Robust to LR?':>20}")
        for opt_name, runs in out["phase1"].items():
            best_lr = None
            best_loss = float("inf")
            losses_at_each_lr = []
            for lr_key, run in runs.items():
                ls = run["history"]["train_loss"]
                if not ls or run["history"].get("diverged"):
                    losses_at_each_lr.append(None)
                    continue
                rl = min(ls)
                losses_at_each_lr.append(rl)
                if rl < best_loss:
                    best_loss = rl
                    best_lr = run["lr"]
            valid = [l for l in losses_at_each_lr if l is not None]
            if valid:
                spread = max(valid) - min(valid)
                robust = "yes" if spread < 0.1 else f"spread={spread:.3f}"
                print(f"{opt_name:<12} {best_lr:>10.0e} {best_loss:>12.4f} {robust:>20}")

    if "phase2" in out:
        print("\nPhase 2 (d=64, best LR per optimizer):")
        print(f"{'Optimizer':<12} {'LR':>10} {'Best Loss':>12} {'Final Loss':>12}")
        for opt_name, run in out["phase2"].items():
            ls = run["history"]["train_loss"]
            if not ls:
                print(f"{opt_name:<12} {'DIVERGED':>10}")
                continue
            print(f"{opt_name:<12} {run['lr']:>10.0e} {min(ls):>12.4f} {ls[-1]:>12.4f}")

    # Plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(16, 10))

        # Phase 1: 4 subplots, one per optimizer, showing all lr curves
        if "phase1" in out:
            for i, (opt_name, runs) in enumerate(out["phase1"].items()):
                ax = fig.add_subplot(2, 4, i+1)
                for lr_key, run in runs.items():
                    h = run["history"]
                    if not h["train_loss"]:
                        continue
                    losses = np.array(h["train_loss"])
                    steps = np.array(h["steps"])
                    w = 20
                    if len(losses) > w:
                        sm = np.convolve(losses, np.ones(w)/w, mode='valid')
                        st = steps[w-1:]
                    else:
                        sm, st = losses, steps
                    ax.plot(st, sm, label=lr_key, lw=1.2)
                ax.set_title(f"{opt_name} (d=32 LR sweep)", fontsize=11)
                ax.set_xlabel("Step")
                ax.set_ylabel("Loss")
                ax.legend(fontsize=7)
                ax.grid(True, alpha=0.3)

        # Phase 2: 1 big plot comparing optimizers at d=64
        if "phase2" in out:
            ax = fig.add_subplot(2, 1, 2)
            colors = {"SGD":"gray", "Adam":"C0", "K-FAC":"C1", "Exact":"C2"}
            for opt_name, run in out["phase2"].items():
                h = run["history"]
                if not h["train_loss"]:
                    continue
                losses = np.array(h["train_loss"])
                steps = np.array(h["steps"])
                w = 20
                if len(losses) > w:
                    sm = np.convolve(losses, np.ones(w)/w, mode='valid')
                    st = steps[w-1:]
                else:
                    sm, st = losses, steps
                lw = 2.5 if opt_name == "Exact" else 1.5
                ax.plot(st, sm, label=f"{opt_name} (lr={run['lr']:.0e})",
                        color=colors.get(opt_name, "black"), lw=lw)
            ax.set_xlabel("Step", fontsize=12)
            ax.set_ylabel("Loss (smoothed)", fontsize=12)
            ax.set_title("Phase 2: Scaled-up d=64 with best LR per optimizer",
                         fontsize=13)
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3)

        fig.tight_layout()
        plot_path = os.path.join(OUTPUT_DIR, "exact_fisher_v3_plot.png")
        fig.savefig(plot_path, dpi=130)
        print(f"Plot saved to {plot_path}")
    except ImportError:
        print("matplotlib not available")


if __name__ == "__main__":
    main()
