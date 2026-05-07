"""
DAP Causality Test
==================

Compare three optimizers on GPT-2 (124M) finetuning:
  1. AdamW          -- baseline first-order optimizer
  2. K-FAC          -- Kronecker-factored approximate curvature
  3. DAP            -- per-layer routing: exact CG on attn.c_attn (high
                       K-FAC error), K-FAC elsewhere

Hypothesis: the DAP routing converts the diagnostic finding (QKV layers
have 5x K-FAC error vs MLP/proj at ~1x) into a measurable optimization
gain that the uniform low-rank correction (K-FAC+LR) failed to extract.

Routing data: read from kfac_loss_results_wikitext.json when present.

Hardware: single GPU (tested on RTX A5500 16GB).
"""

import argparse
import copy
import json
import os
import time
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset

from dap_optimizer import DAPOptimizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Default training config (matches train_comparison.py for direct comparability)
DEFAULT_TOTAL_STEPS = 3000
BATCH_SIZE = 4
SEQ_LEN = 128
EVAL_EVERY = 100
LOG_EVERY = 10

ADAMW_LR = 3e-4
KFAC_LR = 1e-3
KFAC_DAMPING = 1e-2
KFAC_EMA_DECAY = 0.95
KFAC_UPDATE_FREQ = 10
KFAC_INV_FREQ = 100

# DAP-specific
DAP_LR = 1e-3
DAP_CG_ITERS = 10
DAP_CG_DAMPING = 1e-3
DAP_ERROR_THRESHOLD = 2.0  # use exact for layers with rel_err > 2.0

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════════════

def load_data(tokenizer, split="train", max_chunks=None, dataset="wikitext"):
    """
    dataset: 'wikitext' (wikitext-2-raw-v1) or 'tinystories' (roneneldan/TinyStories).
    For TinyStories, we cap to 5M tokens (more than enough for 1500-step training).
    """
    if dataset == "wikitext":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        all_text = "\n".join([t for t in ds["text"] if t.strip()])
    elif dataset == "tinystories":
        ts_split = "train" if split == "train" else "validation"
        ds = load_dataset("roneneldan/TinyStories", split=ts_split)
        # Cap to 50K stories ≈ 5M tokens (way more than 1500 steps × 4×128 = 768k tokens needed)
        if split == "train":
            ds = ds.select(range(min(50000, len(ds))))
        else:
            ds = ds.select(range(min(5000, len(ds))))
        all_text = "\n".join([t for t in ds["text"] if t.strip()])
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    all_ids = tokenizer.encode(all_text, add_special_tokens=False)
    n = (len(all_ids) // SEQ_LEN) * SEQ_LEN
    chunks = torch.tensor(all_ids[:n]).reshape(-1, SEQ_LEN)
    if max_chunks is not None:
        chunks = chunks[:max_chunks]
    return chunks


def get_batch(chunks, batch_idx, batch_size=None):
    """Fetch a contiguous batch.

    batch_size=None defaults to the module-level BATCH_SIZE (=4) for
    backward compatibility. Pass an explicit value to override (e.g.
    batch-size sweep in run_batch_size_sweep.py).
    """
    B = BATCH_SIZE if batch_size is None else batch_size
    start = (batch_idx * B) % max(chunks.shape[0] - B, 1)
    ids = chunks[start:start + B].to(DEVICE)
    return ids, ids.clone()


# ═══════════════════════════════════════════════════════════════════════
# K-FAC baseline (mirrors train_comparison.py minus low-rank correction)
# ═══════════════════════════════════════════════════════════════════════

class KFACLayer:
    def __init__(self, module, name, damping=KFAC_DAMPING, ema_decay=KFAC_EMA_DECAY):
        self.module = module
        self.name = name
        self.damping = damping
        self.ema_decay = ema_decay
        if module.__class__.__name__ == "Conv1D":
            self.d_in = module.weight.shape[0]
            self.d_out = module.weight.shape[1]
            self.is_conv1d = True
        else:
            self.d_in = module.weight.shape[1]
            self.d_out = module.weight.shape[0]
            self.is_conv1d = False
        self.A = torch.zeros(self.d_in, self.d_in, device=DEVICE)
        self.G = torch.zeros(self.d_out, self.d_out, device=DEVICE)
        self.A_inv = None
        self.G_inv = None
        self._act = None
        self._grad = None
        self.n_updates = 0

    def update_factors(self):
        if self._act is None or self._grad is None:
            return
        a = self._act.float()
        g = self._grad.float()
        n = a.shape[0]
        A_new = (a.T @ a) / n
        G_new = (g.T @ g) / n
        if self.n_updates == 0:
            self.A = A_new
            self.G = G_new
        else:
            self.A = self.ema_decay * self.A + (1 - self.ema_decay) * A_new
            self.G = self.ema_decay * self.G + (1 - self.ema_decay) * G_new
        self.n_updates += 1

    def update_inverses(self):
        d_A = self.A.shape[0]
        d_G = self.G.shape[0]
        pi = torch.sqrt(
            (torch.trace(self.A) / d_A) /
            (torch.trace(self.G) / d_G + 1e-10)
        ).clamp(min=0.01, max=100.0)
        self.A_inv = torch.linalg.inv(
            self.A + (self.damping * pi) * torch.eye(d_A, device=DEVICE)
        )
        self.G_inv = torch.linalg.inv(
            self.G + (self.damping / pi) * torch.eye(d_G, device=DEVICE)
        )

    def precondition(self, grad):
        if self.A_inv is None or self.G_inv is None:
            return grad
        if self.is_conv1d:
            return self.A_inv @ grad @ self.G_inv
        else:
            return self.G_inv @ grad @ self.A_inv

    def clear_cache(self):
        self._act = None
        self._grad = None


class KFACOptimizer:
    def __init__(self, model, lr=KFAC_LR, weight_decay=0.01):
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.step_count = 0
        self.kfac_layers = {}
        self._hooks = []
        for name, module in model.named_modules():
            if module.__class__.__name__ in ("Conv1D", "Linear"):
                if "lm_head" in name:
                    continue
                kl = KFACLayer(module, name)
                self.kfac_layers[name] = kl
                fh = module.register_forward_hook(self._make_fwd_hook(name))
                bh = module.register_full_backward_hook(self._make_bwd_hook(name))
                self._hooks.extend([fh, bh])
        kfac_param_ids = set()
        for kl in self.kfac_layers.values():
            kfac_param_ids.add(id(kl.module.weight))
            if kl.module.bias is not None:
                kfac_param_ids.add(id(kl.module.bias))
        other_params = [p for p in model.parameters()
                        if id(p) not in kfac_param_ids and p.requires_grad]
        self.other_optimizer = torch.optim.AdamW(
            other_params, lr=lr, weight_decay=weight_decay
        )
        print(f"  K-FAC layers: {len(self.kfac_layers)}")

    def _make_fwd_hook(self, name):
        def hook(module, inp, out):
            a = inp[0].detach()
            if a.dim() == 3:
                a = a.reshape(-1, a.shape[-1])
            self.kfac_layers[name]._act = a
        return hook

    def _make_bwd_hook(self, name):
        def hook(module, gin, gout):
            g = gout[0].detach()
            if g.dim() == 3:
                g = g.reshape(-1, g.shape[-1])
            self.kfac_layers[name]._grad = g
        return hook

    def step(self):
        self.step_count += 1
        if self.step_count % KFAC_UPDATE_FREQ == 1 or self.step_count == 1:
            for kl in self.kfac_layers.values():
                kl.update_factors()
        if self.step_count % KFAC_INV_FREQ == 1 or self.step_count == 1:
            for kl in self.kfac_layers.values():
                kl.update_inverses()

        for kl in self.kfac_layers.values():
            w = kl.module.weight
            if w.grad is None:
                continue
            grad = w.grad.data.float()
            precond = kl.precondition(grad)
            precond = precond + self.weight_decay * w.data.float()
            gn = grad.norm()
            pn = precond.norm()
            if pn > 0 and gn > 0:
                scale = min(gn / pn * 5.0, 10.0)
                precond = precond * scale
            w.data -= self.lr * precond.to(w.dtype)
            if kl.module.bias is not None and kl.module.bias.grad is not None:
                b = kl.module.bias
                b.data -= self.lr * (b.grad.data + self.weight_decay * b.data)
            kl.clear_cache()

        self.other_optimizer.step()

    def zero_grad(self):
        self.model.zero_grad()
        self.other_optimizer.zero_grad()

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()


# ═══════════════════════════════════════════════════════════════════════
# Diagnostic loading (for routing)
# ═══════════════════════════════════════════════════════════════════════

def load_kfac_errors():
    """Load per-layer K-FAC relative errors from diagnostic file."""
    path = os.path.join(OUTPUT_DIR, "kfac_loss_results_wikitext.json")
    if not os.path.exists(path):
        print("  [DAP] no diagnostic file; using name-based routing")
        return None
    with open(path) as f:
        diag = json.load(f)
    return {name: m["relative_error"] for name, m in diag.items()}


# ═══════════════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════════════

def evaluate(model, val_chunks, n_batches=10, batch_size=None):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(n_batches):
            ids, lab = get_batch(val_chunks, i, batch_size=batch_size)
            out = model(input_ids=ids, labels=lab)
            total += out.loss.item()
    model.train()
    return total / n_batches


def train_one_config(config_name, model, optimizer, total_steps,
                     train_chunks, val_chunks, custom_opt=None,
                     batch_size=None):
    """Train one (optimizer, lr, seed) configuration.

    batch_size=None falls back to the module-level BATCH_SIZE (=4) for
    backward compatibility with existing sweep scripts. Pass an explicit
    int to test the magnitude-gap prediction at varying B (P0-1).
    """
    eff_B = BATCH_SIZE if batch_size is None else batch_size
    history = {
        "config": config_name,
        "train_loss": [],
        "val_loss": [],
        "steps": [],
        "val_steps": [],
        "time_per_step": [],
        "batch_size": eff_B,
    }
    model.train()
    print(f"\n{'='*60}\nTraining: {config_name}  (B={eff_B}xSEQ_LEN={SEQ_LEN})\n{'='*60}")
    t0 = time.time()
    for step in range(1, total_steps + 1):
        s_t0 = time.time()
        ids, lab = get_batch(train_chunks, step, batch_size=eff_B)
        out = model(input_ids=ids, labels=lab)
        loss = out.loss
        if custom_opt:
            custom_opt.zero_grad()
        else:
            optimizer.zero_grad()
        loss.backward()
        if custom_opt:
            custom_opt.step()
        else:
            optimizer.step()
        s_t = time.time() - s_t0
        if step % LOG_EVERY == 0 or step == 1:
            history["train_loss"].append(loss.item())
            history["steps"].append(step)
            history["time_per_step"].append(s_t)
        if step % EVAL_EVERY == 0 or step == 1:
            v = evaluate(model, val_chunks, batch_size=eff_B)
            history["val_loss"].append(v)
            history["val_steps"].append(step)
            elapsed = time.time() - t0
            print(f"  Step {step:>5}/{total_steps}  "
                  f"train={loss.item():.4f}  val={v:.4f}  "
                  f"time={elapsed:.0f}s  step={s_t:.3f}s")
    v = evaluate(model, val_chunks, batch_size=eff_B)
    print(f"  Final val={v:.4f}")
    if custom_opt:
        custom_opt.remove_hooks()
    return history


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=DEFAULT_TOTAL_STEPS)
    parser.add_argument("--smoke", action="store_true",
                        help="200-step smoke test (fast verification)")
    parser.add_argument("--configs", nargs="+",
                        default=["adamw", "kfac", "dap"],
                        help="Which optimizers to run")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.smoke:
        total_steps = 200
        suffix = "_smoke"
    else:
        total_steps = args.steps
        suffix = ""

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Device: {DEVICE}")
    print(f"Steps: {total_steps}, Batch: {BATCH_SIZE}x{SEQ_LEN}")
    print(f"Configs: {args.configs}")

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading data...")
    train_chunks = load_data(tokenizer, split="train")
    val_chunks = load_data(tokenizer, split="validation")
    print(f"  Train: {train_chunks.shape[0]} chunks, Val: {val_chunks.shape[0]} chunks")

    print("Loading GPT-2 base...")
    base_model = GPT2LMHeadModel.from_pretrained("gpt2")
    base_state = copy.deepcopy(base_model.state_dict())
    del base_model

    kfac_errors = load_kfac_errors()
    if kfac_errors is not None:
        n_high = sum(1 for v in kfac_errors.values() if v > DAP_ERROR_THRESHOLD)
        print(f"  Loaded {len(kfac_errors)} layer errors; "
              f"{n_high} above threshold {DAP_ERROR_THRESHOLD}")

    all_results = {}

    if "adamw" in args.configs:
        torch.manual_seed(args.seed)
        m = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
        m.load_state_dict(base_state)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=ADAMW_LR, weight_decay=0.01)
        h = train_one_config("AdamW", m, opt, total_steps,
                             train_chunks, val_chunks)
        all_results["AdamW"] = h
        del m, opt
        torch.cuda.empty_cache()

    if "kfac" in args.configs:
        torch.manual_seed(args.seed)
        m = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
        m.load_state_dict(base_state)
        m.train()
        kfac_opt = KFACOptimizer(m, lr=KFAC_LR)
        h = train_one_config("K-FAC", m, None, total_steps,
                             train_chunks, val_chunks, custom_opt=kfac_opt)
        all_results["K-FAC"] = h
        del m, kfac_opt
        torch.cuda.empty_cache()

    if "dap" in args.configs:
        torch.manual_seed(args.seed)
        m = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
        m.load_state_dict(base_state)
        m.train()
        dap_opt = DAPOptimizer(
            m, lr=DAP_LR, weight_decay=0.01,
            damping=KFAC_DAMPING, ema_decay=KFAC_EMA_DECAY,
            update_freq=KFAC_UPDATE_FREQ, inv_freq=KFAC_INV_FREQ,
            cg_iters=DAP_CG_ITERS, cg_damping=DAP_CG_DAMPING,
            kfac_errors=kfac_errors, error_threshold=DAP_ERROR_THRESHOLD,
            device=DEVICE,
        )
        h = train_one_config("DAP", m, None, total_steps,
                             train_chunks, val_chunks, custom_opt=dap_opt)
        all_results["DAP"] = h
        del m, dap_opt
        torch.cuda.empty_cache()

    out_path = os.path.join(OUTPUT_DIR, f"train_dap_results{suffix}.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved: {out_path}")

    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    for name, h in all_results.items():
        if not h["val_loss"]:
            continue
        val_min = min(h["val_loss"])
        val_argmin_step = h["val_steps"][int(np.argmin(h["val_loss"]))]
        val_final = h["val_loss"][-1]
        avg_t = np.mean(h["time_per_step"]) if h["time_per_step"] else 0
        print(f"  {name:<10}  val_min={val_min:.4f}@{val_argmin_step}  "
              f"val_final={val_final:.4f}  avg_step={avg_t:.3f}s")

    # Plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
        colors = {"AdamW": "C0", "K-FAC": "C1", "DAP": "C3"}
        for name, h in all_results.items():
            c = colors.get(name, "C2")
            a1.plot(h["steps"], h["train_loss"], label=name, color=c, alpha=0.8)
            a2.plot(h["val_steps"], h["val_loss"], label=name, color=c,
                    marker="o", markersize=3)
        a1.set_xlabel("Step")
        a1.set_ylabel("Training Loss")
        a1.set_title("Training Loss")
        a1.legend()
        a1.grid(True, alpha=0.3)
        a2.set_xlabel("Step")
        a2.set_ylabel("Validation Loss")
        a2.set_title("Validation Loss")
        a2.legend()
        a2.grid(True, alpha=0.3)
        fig.tight_layout()
        plot_path = os.path.join(OUTPUT_DIR, f"train_dap_plot{suffix}.png")
        fig.savefig(plot_path, dpi=150)
        print(f"Plot saved: {plot_path}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
