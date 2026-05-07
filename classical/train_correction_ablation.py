"""
K-FAC Correction Strategy Ablation
====================================

Test multiple correction strategies to find one that beats vanilla K-FAC.
Shorter runs (1500 steps) for faster iteration.

Strategies:
  A. Higher rank (r=32, r=128) with higher strength
  B. Per-sample reweighted K-FAC: reweight per-sample preconditioned
     gradients by their deviation from the Kronecker-independent model
  C. Empirical covariance mixing: blend K-FAC with a direct empirical
     Fisher estimate using the M most recent samples
"""

import torch
import torch.nn as nn
import numpy as np
import json
import os
import time
import copy
from collections import defaultdict
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOTAL_STEPS = 1500
BATCH_SIZE = 4
SEQ_LEN = 128
EVAL_EVERY = 100
LOG_EVERY = 10

KFAC_LR = 1e-3
KFAC_DAMPING = 1e-2
KFAC_EMA_DECAY = 0.95
KFAC_UPDATE_FREQ = 10
KFAC_INV_FREQ = 100

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════════════

def load_data(tokenizer, split="train"):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    all_text = "\n".join([t for t in ds["text"] if t.strip()])
    all_ids = tokenizer.encode(all_text, add_special_tokens=False)
    n = (len(all_ids) // SEQ_LEN) * SEQ_LEN
    return torch.tensor(all_ids[:n]).reshape(-1, SEQ_LEN)


def get_batch(chunks, batch_idx):
    start = (batch_idx * BATCH_SIZE) % (chunks.shape[0] - BATCH_SIZE)
    ids = chunks[start:start + BATCH_SIZE].to(DEVICE)
    return ids, ids.clone()


# ═══════════════════════════════════════════════════════════════════════
# K-FAC Layer with pluggable correction strategies
# ═══════════════════════════════════════════════════════════════════════

class KFACLayer:
    def __init__(self, module, name):
        self.module = module
        self.name = name
        if module.__class__.__name__ == "Conv1D":
            self.d_in = module.weight.shape[0]
            self.d_out = module.weight.shape[1]
        else:
            self.d_in = module.weight.shape[1]
            self.d_out = module.weight.shape[0]

        self.A = torch.zeros(self.d_in, self.d_in, device=DEVICE)
        self.G = torch.zeros(self.d_out, self.d_out, device=DEVICE)
        self.A_inv = None
        self.G_inv = None
        self._act = None
        self._grad = None
        self.n_updates = 0

        # Buffers for correction methods
        self.sample_buffer_a = []
        self.sample_buffer_g = []
        self.BUFFER_MAX = 128

    def update_factors(self):
        if self._act is None or self._grad is None:
            return
        act = self._act.float()
        grad = self._grad.float()
        n = act.shape[0]
        A_new = (act.T @ act) / n
        G_new = (grad.T @ grad) / n
        if self.n_updates == 0:
            self.A = A_new
            self.G = G_new
        else:
            a = KFAC_EMA_DECAY
            self.A = a * self.A + (1 - a) * A_new
            self.G = a * self.G + (1 - a) * G_new
        self.n_updates += 1

    def update_inverses(self):
        d_A, d_G = self.A.shape[0], self.G.shape[0]
        pi = torch.sqrt(
            (torch.trace(self.A) / d_A) / (torch.trace(self.G) / d_G + 1e-10)
        ).clamp(0.01, 100.0)
        self.A_inv = torch.linalg.inv(
            self.A + (KFAC_DAMPING * pi) * torch.eye(d_A, device=DEVICE))
        self.G_inv = torch.linalg.inv(
            self.G + (KFAC_DAMPING / pi) * torch.eye(d_G, device=DEVICE))

    def precondition_kfac(self, grad):
        """Standard K-FAC: A_inv @ grad @ G_inv (for Conv1D)."""
        if self.A_inv is None:
            return grad
        if self.module.__class__.__name__ == "Conv1D":
            return self.A_inv @ grad @ self.G_inv
        else:
            return self.G_inv @ grad @ self.A_inv

    def buffer_samples(self):
        """Store subsampled (a, g) for correction methods."""
        if self._act is None or self._grad is None:
            return
        n = self._act.shape[0]
        n_keep = min(16, n)
        idx = torch.randperm(n)[:n_keep]
        self.sample_buffer_a.append(self._act[idx].float())
        self.sample_buffer_g.append(self._grad[idx].float())
        # Trim
        total = sum(a.shape[0] for a in self.sample_buffer_a)
        while total > self.BUFFER_MAX and len(self.sample_buffer_a) > 1:
            removed = self.sample_buffer_a.pop(0)
            self.sample_buffer_g.pop(0)
            total -= removed.shape[0]

    def clear_cache(self):
        self._act = None
        self._grad = None


# ═══════════════════════════════════════════════════════════════════════
# Correction Strategy Implementations
# ═══════════════════════════════════════════════════════════════════════

def correction_none(kl, kfac_grad, raw_grad):
    """No correction -- vanilla K-FAC."""
    return kfac_grad


def make_correction_svd(rank, strength):
    """Strategy A: SVD-based low-rank correction (improved from v1)."""
    # Cache per layer
    cache = {}

    def correction(kl, kfac_grad, raw_grad):
        if not kl.sample_buffer_a or kl.A_inv is None:
            return kfac_grad

        name = kl.name

        # Recompute correction every KFAC_INV_FREQ steps
        if kl.n_updates % (KFAC_INV_FREQ // KFAC_UPDATE_FREQ) == 0 or name not in cache:
            all_a = torch.cat(kl.sample_buffer_a, dim=0).to(DEVICE)
            all_g = torch.cat(kl.sample_buffer_g, dim=0).to(DEVICE)
            M = all_a.shape[0]
            if M < rank * 2:
                return kfac_grad

            # Per-sample preconditioned gradients
            a_prec = all_a @ kl.A_inv.T   # (M, d_in)
            g_prec = all_g @ kl.G_inv.T   # (M, d_out)

            # Mean raw gradient
            mean_grad = (all_a.T @ all_g) / M
            # K-FAC of mean
            kfac_of_mean = kl.A_inv @ mean_grad @ kl.G_inv
            # Mean of per-sample K-FAC
            mean_persample = (a_prec.T @ g_prec) / M
            # Residual
            residual = kfac_of_mean - mean_persample

            try:
                U, S, Vh = torch.linalg.svd(residual, full_matrices=False)
                r = min(rank, len(S))
                cache[name] = (U[:, :r], S[:r], Vh[:r, :].T)
            except Exception:
                return kfac_grad

        if name not in cache:
            return kfac_grad

        U, S, V = cache[name]
        correction_term = strength * (U @ torch.diag(S) @ V.T)
        return kfac_grad + correction_term

    return correction


def make_correction_reweight(alpha):
    """
    Strategy B: Per-sample reweighted natural gradient.

    Instead of K-FAC's A_inv @ (mean grad) @ G_inv,
    compute a reweighted average of per-sample preconditioned gradients
    where each sample is weighted by its deviation from independence.

    w_i = (a_i^T A_inv a_i)(g_i^T G_inv g_i) / d_in / d_out
    This upweights samples where a and g are "large" in the preconditioned space,
    which are exactly the samples that violate the independence assumption most.
    """
    def correction(kl, kfac_grad, raw_grad):
        if not kl.sample_buffer_a or kl.A_inv is None:
            return kfac_grad

        all_a = torch.cat(kl.sample_buffer_a, dim=0).to(DEVICE)
        all_g = torch.cat(kl.sample_buffer_g, dim=0).to(DEVICE)
        M = all_a.shape[0]
        if M < 8:
            return kfac_grad

        # Per-sample preconditioned vectors
        a_prec = all_a @ kl.A_inv.T  # (M, d_in)
        g_prec = all_g @ kl.G_inv.T  # (M, d_out)

        # Per-sample "leverage" score
        lev_a = (all_a * a_prec).sum(dim=1)  # (M,) = a_i^T A_inv a_i
        lev_g = (all_g * g_prec).sum(dim=1)  # (M,) = g_i^T G_inv g_i
        weights = lev_a * lev_g  # (M,)

        # Normalize weights
        weights = weights / (weights.sum() + 1e-10)

        # Weighted mean of per-sample preconditioned gradients
        # per-sample grad_i = a_prec_i @ g_prec_i^T
        # weighted_mean = sum_i w_i * a_prec_i g_prec_i^T
        weighted_grad = (a_prec * weights.unsqueeze(1)).T @ g_prec  # (d_in, d_out)

        # Uniform-weighted mean (= standard K-FAC of empirical mean)
        uniform_grad = (a_prec.T @ g_prec) / M  # (d_in, d_out)

        # The correction is the difference between reweighted and uniform
        correction_term = weighted_grad - uniform_grad

        return kfac_grad + alpha * correction_term

    return correction


def make_correction_empirical_blend(alpha, n_samples=32):
    """
    Strategy C: Blend K-FAC with empirical per-sample Fisher direction.

    Compute the per-sample Fisher-weighted gradient direction using a
    small number of samples, which captures cross-correlations that
    K-FAC misses. Blend with K-FAC output.

    The per-sample Fisher direction for grad G is:
      g_fisher = (1/M) sum_i <vec(a_i g_i^T), vec(G)> * vec(a_i g_i^T)
               = (1/M) sum_i (a_i^T G g_i) * (a_i g_i^T)

    This is the empirical Fisher times the vectorized gradient.
    Reshaped back to matrix form, this captures the actual per-sample
    correlations, not the Kronecker-factored version.
    """
    def correction(kl, kfac_grad, raw_grad):
        if not kl.sample_buffer_a or kl.A_inv is None:
            return kfac_grad

        all_a = torch.cat(kl.sample_buffer_a, dim=0).to(DEVICE)
        all_g = torch.cat(kl.sample_buffer_g, dim=0).to(DEVICE)
        M = min(all_a.shape[0], n_samples)
        if M < 8:
            return kfac_grad

        # Use last M samples
        a = all_a[-M:]  # (M, d_in)
        g = all_g[-M:]  # (M, d_out)

        # raw_grad is the gradient matrix (d_in, d_out) for Conv1D
        # Per-sample inner product: <vec(a_i g_i^T), vec(raw_grad)>
        # = sum over (j,k) of a_i[j]*g_i[k]*raw_grad[j,k]
        # = a_i^T @ raw_grad @ g_i  (scalar for each i)
        proj = (a @ raw_grad) * g  # (M, d_out), then sum over d_out
        proj = proj.sum(dim=1)     # (M,) scalar projections

        # Empirical Fisher direction: (1/M) sum_i proj_i * (a_i g_i^T)
        # = (1/M) (a * proj.unsqueeze(1))^T @ g
        fisher_dir = ((a * proj.unsqueeze(1)).T @ g) / M  # (d_in, d_out)

        # Normalize fisher_dir to same scale as kfac_grad
        fn = fisher_dir.norm()
        kn = kfac_grad.norm()
        if fn > 1e-10 and kn > 1e-10:
            fisher_dir = fisher_dir * (kn / fn)

        # Blend
        return (1 - alpha) * kfac_grad + alpha * fisher_dir

    return correction


# ═══════════════════════════════════════════════════════════════════════
# K-FAC Optimizer with pluggable correction
# ═══════════════════════════════════════════════════════════════════════

class KFACOptimizer:
    def __init__(self, model, lr=KFAC_LR, weight_decay=0.01,
                 correction_fn=correction_none, needs_buffer=False):
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.correction_fn = correction_fn
        self.needs_buffer = needs_buffer
        self.step_count = 0

        self.kfac_layers = {}
        self._hooks = []
        for name, module in model.named_modules():
            if module.__class__.__name__ in ("Conv1D", "Linear"):
                if "lm_head" in name:
                    continue
                kl = KFACLayer(module, name)
                self.kfac_layers[name] = kl
                fh = module.register_forward_hook(self._fwd(name))
                bh = module.register_full_backward_hook(self._bwd(name))
                self._hooks.extend([fh, bh])

        kfac_params = set()
        for kl in self.kfac_layers.values():
            kfac_params.add(id(kl.module.weight))
            if kl.module.bias is not None:
                kfac_params.add(id(kl.module.bias))
        other_params = [p for p in model.parameters()
                        if id(p) not in kfac_params and p.requires_grad]
        self.other_opt = torch.optim.AdamW(other_params, lr=lr, weight_decay=weight_decay)

    def _fwd(self, name):
        def hook(mod, inp, out):
            act = inp[0].detach()
            if act.dim() == 3:
                act = act.reshape(-1, act.shape[-1])
            self.kfac_layers[name]._act = act
        return hook

    def _bwd(self, name):
        def hook(mod, gi, go):
            grad = go[0].detach()
            if grad.dim() == 3:
                grad = grad.reshape(-1, grad.shape[-1])
            self.kfac_layers[name]._grad = grad
        return hook

    def step(self):
        self.step_count += 1
        if self.step_count % KFAC_UPDATE_FREQ == 1 or self.step_count == 1:
            for kl in self.kfac_layers.values():
                kl.update_factors()
        if self.step_count % KFAC_INV_FREQ == 1 or self.step_count == 1:
            for kl in self.kfac_layers.values():
                kl.update_inverses()
        if self.needs_buffer:
            for kl in self.kfac_layers.values():
                kl.buffer_samples()

        for name, kl in self.kfac_layers.items():
            w = kl.module.weight
            if w.grad is None:
                continue
            raw_grad = w.grad.data.float()
            precond = kl.precondition_kfac(raw_grad)

            # Apply correction (only Conv1D for simplicity)
            if kl.module.__class__.__name__ == "Conv1D":
                precond = self.correction_fn(kl, precond, raw_grad)

            precond = precond + self.weight_decay * w.data.float()

            # Gradient clipping: scale preconditioned gradient
            gn = raw_grad.norm()
            pn = precond.norm()
            if pn > 0 and gn > 0:
                scale = min(gn / pn * 5.0, 10.0)
                precond = precond * scale

            w.data -= self.lr * precond.to(w.dtype)

            if kl.module.bias is not None and kl.module.bias.grad is not None:
                b = kl.module.bias
                b.data -= self.lr * (b.grad.data + self.weight_decay * b.data)
            kl.clear_cache()

        self.other_opt.step()

    def zero_grad(self):
        self.model.zero_grad()
        self.other_opt.zero_grad()

    def cleanup(self):
        for h in self._hooks:
            h.remove()


# ═══════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════

def evaluate(model, val_chunks, n_batches=10):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(n_batches):
            ids, labels = get_batch(val_chunks, i)
            total += model(input_ids=ids, labels=labels).loss.item()
    model.train()
    return total / n_batches


def train_config(name, model, kfac_opt, train_chunks, val_chunks):
    history = {"train_loss": [], "val_loss": [], "steps": [], "val_steps": []}
    model.train()
    print(f"\n--- {name} ---")
    t0 = time.time()
    for step in range(1, TOTAL_STEPS + 1):
        ids, labels = get_batch(train_chunks, step)
        out = model(input_ids=ids, labels=labels)
        loss = out.loss
        kfac_opt.zero_grad()
        loss.backward()
        kfac_opt.step()

        if step % LOG_EVERY == 0:
            history["train_loss"].append(loss.item())
            history["steps"].append(step)
        if step % EVAL_EVERY == 0:
            vl = evaluate(model, val_chunks)
            history["val_loss"].append(vl)
            history["val_steps"].append(step)
            elapsed = time.time() - t0
            print(f"  step {step:>5}  train={loss.item():.4f}  val={vl:.4f}  t={elapsed:.0f}s")

    kfac_opt.cleanup()
    return history


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    print(f"Device: {DEVICE}, Steps: {TOTAL_STEPS}")

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    train_chunks = load_data(tokenizer, "train")
    val_chunks = load_data(tokenizer, "validation")

    base_model = GPT2LMHeadModel.from_pretrained("gpt2")
    base_state = copy.deepcopy(base_model.state_dict())
    del base_model

    # ── Configurations to test ─────────────────────────────────────
    configs = {
        "K-FAC (baseline)": {
            "correction_fn": correction_none,
            "needs_buffer": False,
        },
        "SVD r=32 s=0.5": {
            "correction_fn": make_correction_svd(rank=32, strength=0.5),
            "needs_buffer": True,
        },
        "SVD r=128 s=1.0": {
            "correction_fn": make_correction_svd(rank=128, strength=1.0),
            "needs_buffer": True,
        },
        "Reweight a=0.3": {
            "correction_fn": make_correction_reweight(alpha=0.3),
            "needs_buffer": True,
        },
        "Reweight a=1.0": {
            "correction_fn": make_correction_reweight(alpha=1.0),
            "needs_buffer": True,
        },
        "EmpFisher a=0.2": {
            "correction_fn": make_correction_empirical_blend(alpha=0.2, n_samples=64),
            "needs_buffer": True,
        },
        "EmpFisher a=0.5": {
            "correction_fn": make_correction_empirical_blend(alpha=0.5, n_samples=64),
            "needs_buffer": True,
        },
    }

    all_results = {}

    for cname, cfg in configs.items():
        model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
        model.load_state_dict(base_state)
        kfac_opt = KFACOptimizer(
            model, lr=KFAC_LR, correction_fn=cfg["correction_fn"],
            needs_buffer=cfg["needs_buffer"]
        )
        history = train_config(cname, model, kfac_opt, train_chunks, val_chunks)
        all_results[cname] = history
        del model, kfac_opt
        torch.cuda.empty_cache()

    # ── Save ───────────────────────────────────────────────────────
    out_path = os.path.join(OUTPUT_DIR, "correction_ablation_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # ── Summary ────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"{'Config':<22} {'val_final':>10} {'val_best':>10} {'val@500':>10}")
    print(f"{'-'*70}")
    for name, h in all_results.items():
        vl = h["val_loss"]
        v500 = vl[4] if len(vl) > 4 else float("nan")  # step 500
        print(f"{name:<22} {vl[-1]:>10.4f} {min(vl):>10.4f} {v500:>10.4f}")

    # ── Plot ───────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        for name, h in all_results.items():
            lw = 2.5 if "baseline" in name else 1.2
            ls = "-" if "baseline" in name else "--"
            ax1.plot(h["steps"], h["train_loss"], label=name, lw=lw, ls=ls, alpha=0.8)
            ax2.plot(h["val_steps"], h["val_loss"], label=name, lw=lw, ls=ls,
                     marker="o", markersize=3, alpha=0.8)

        ax1.set_xlabel("Step"); ax1.set_ylabel("Train Loss")
        ax1.set_title("Training Loss"); ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)
        ax2.set_xlabel("Step"); ax2.set_ylabel("Val Loss")
        ax2.set_title("Validation Loss"); ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, "correction_ablation_plot.png"), dpi=150)
        print("Plot saved.")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
