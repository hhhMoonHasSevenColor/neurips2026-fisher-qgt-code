"""
Measure K-FAC Information Loss in GPT-2 (124M)
===============================================

For each linear layer in GPT-2, measure how much Fisher information
is lost by K-FAC's Kronecker independence assumption.

K-FAC approximates:  F = E[aa^T ⊗ gg^T]  ≈  E[aa^T] ⊗ E[gg^T] = A ⊗ G

The approximation error is:  ΔF = F - A⊗G = Cov(aa^T, gg^T)

We compute:  relative_error = ||ΔF||_F / ||F||_F

All norms are computed via the kernel trick (N×N matrices)
to avoid materializing the (d_in*d_out)^2 Fisher matrix.

Key identities (N = number of token-level samples):
  K_a[i,j] = a_i^T a_j,   K_g[i,j] = g_i^T g_j

  ||F||_F^2       = (1/N^2) Σ_{i,j} K_a[i,j]^2 · K_g[i,j]^2
  ||A⊗G||_F^2     = [(1/N^2) Σ K_a^2] · [(1/N^2) Σ K_g^2]
  <F, A⊗G>_F      = (1/N) Σ_i [(1/N) Σ_j K_a[i,j]^2] · [(1/N) Σ_k K_g[i,k]^2]
  ||ΔF||_F^2      = ||F||^2 - 2<F,A⊗G> + ||A⊗G||^2
"""

import torch
import torch.nn as nn
import numpy as np
import json
import os
from collections import defaultdict
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# ─── Configuration ──────────────────────────────────────────────────
NUM_BATCHES = 8           # number of batches to accumulate
BATCH_SIZE = 4            # sequences per batch
SEQ_LEN = 128             # tokens per sequence
MAX_SAMPLES = 1024        # max token-level samples per layer
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_FILE = "kfac_loss_results_wikitext.json"

print(f"Device: {DEVICE}")
print(f"Samples per layer: min({BATCH_SIZE}*{SEQ_LEN}*{NUM_BATCHES}, {MAX_SAMPLES}) "
      f"= {min(BATCH_SIZE * SEQ_LEN * NUM_BATCHES, MAX_SAMPLES)}")


# ─── Hook infrastructure ───────────────────────────────────────────

class ActivationGradientCollector:
    """Collect input activations and output gradients for linear layers."""

    def __init__(self, max_samples=MAX_SAMPLES):
        self.max_samples = max_samples
        self.activations = {}   # layer_name -> list of (N, d_in) tensors
        self.gradients = {}     # layer_name -> list of (N, d_out) tensors
        self._hooks = []
        self._act_cache = {}    # temporary forward pass storage

    def register(self, model):
        """Register hooks on all linear/Conv1D layers."""
        for name, module in model.named_modules():
            # GPT-2 uses Conv1D (functionally identical to Linear)
            if module.__class__.__name__ in ("Linear", "Conv1D"):
                self.activations[name] = []
                self.gradients[name] = []

                # forward hook: capture input
                fh = module.register_forward_hook(self._make_forward_hook(name))
                self._hooks.append(fh)

                # backward hook: capture grad w.r.t. output
                bh = module.register_full_backward_hook(
                    self._make_backward_hook(name)
                )
                self._hooks.append(bh)

    def _make_forward_hook(self, name):
        def hook(module, input, output):
            # input[0]: (batch, seq, d_in)
            act = input[0].detach()
            if act.dim() == 3:
                act = act.reshape(-1, act.shape[-1])  # (B*T, d_in)
            self._act_cache[name] = act.float().cpu()
        return hook

    def _make_backward_hook(self, name):
        def hook(module, grad_input, grad_output):
            grad = grad_output[0].detach()
            if grad.dim() == 3:
                grad = grad.reshape(-1, grad.shape[-1])  # (B*T, d_out)
            grad = grad.float().cpu()
            act = self._act_cache.pop(name, None)
            if act is None:
                return

            # subsample if we already have enough
            current_n = sum(a.shape[0] for a in self.activations[name])
            remaining = self.max_samples - current_n
            if remaining <= 0:
                return
            if act.shape[0] > remaining:
                idx = torch.randperm(act.shape[0])[:remaining]
                act = act[idx]
                grad = grad[idx]

            self.activations[name].append(act)
            self.gradients[name].append(grad)
        return hook

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def get_data(self, name):
        """Return (activations, gradients) as (N, d_in) and (N, d_out) tensors."""
        if not self.activations[name]:
            return None, None
        A = torch.cat(self.activations[name], dim=0)
        G = torch.cat(self.gradients[name], dim=0)
        return A, G


# ─── Kernel-based Fisher norm computation ──────────────────────────

def compute_kfac_loss(act, grad):
    """
    Compute the relative K-FAC approximation error using kernel trick.

    Args:
        act: (N, d_in) input activations
        grad: (N, d_out) output gradients

    Returns:
        dict with metrics
    """
    N = act.shape[0]
    d_in = act.shape[1]
    d_out = grad.shape[1]

    # Kernel matrices (N x N)
    K_a = act @ act.T          # (N, N)
    K_g = grad @ grad.T        # (N, N)

    # ||F||_F^2 = (1/N^2) Σ_{i,j} K_a[i,j]^2 * K_g[i,j]^2
    F_norm_sq = (K_a ** 2 * K_g ** 2).sum().item() / (N ** 2)

    # ||A⊗G||_F^2 = ||A||_F^2 * ||G||_F^2
    #             = [(1/N^2) Σ K_a^2] * [(1/N^2) Σ K_g^2]
    A_norm_sq = (K_a ** 2).sum().item() / (N ** 2)
    G_norm_sq = (K_g ** 2).sum().item() / (N ** 2)
    KFAC_norm_sq = A_norm_sq * G_norm_sq

    # <F, A⊗G>_F = (1/N) Σ_i row_a_sq[i] * row_g_sq[i]
    # where row_a_sq[i] = (1/N) Σ_j K_a[i,j]^2 = (1/N) * (a_i^T A a_i) * N
    #                    = a_i^T A a_i  (since A = (1/N) Σ aa^T)
    row_a_sq = (K_a ** 2).sum(dim=1) / N   # (N,)  each = a_i^T A a_i
    row_g_sq = (K_g ** 2).sum(dim=1) / N   # (N,)  each = g_i^T G g_i
    cross = (row_a_sq * row_g_sq).sum().item() / N

    # ||ΔF||_F^2 = ||F||^2 - 2<F, A⊗G> + ||A⊗G||^2
    delta_sq = F_norm_sq - 2 * cross + KFAC_norm_sq

    # Clamp for numerical stability
    delta_sq = max(delta_sq, 0.0)
    F_norm = np.sqrt(max(F_norm_sq, 1e-30))

    relative_error = np.sqrt(delta_sq) / F_norm if F_norm > 1e-15 else 0.0

    # Additional diagnostics
    # Explained ratio: ||A⊗G||_F / ||F||_F
    explained_ratio = np.sqrt(KFAC_norm_sq) / F_norm if F_norm > 1e-15 else 1.0

    # Spectral analysis of A and G
    A_mat = act.T @ act / N  # (d_in, d_in)
    G_mat = grad.T @ grad / N  # (d_out, d_out)

    # Condition numbers (proxy for how "diagonal" they are)
    with torch.no_grad():
        eig_A = torch.linalg.eigvalsh(A_mat)
        eig_G = torch.linalg.eigvalsh(G_mat)

    eig_A = eig_A.clamp(min=1e-10)
    eig_G = eig_G.clamp(min=1e-10)

    cond_A = (eig_A[-1] / eig_A[0]).item()
    cond_G = (eig_G[-1] / eig_G[0]).item()

    # Effective rank: exp(entropy of normalized eigenvalues)
    def effective_rank(eigs):
        p = eigs / eigs.sum()
        entropy = -(p * p.log()).sum()
        return entropy.exp().item()

    eff_rank_A = effective_rank(eig_A)
    eff_rank_G = effective_rank(eig_G)

    return {
        "d_in": d_in,
        "d_out": d_out,
        "n_params": d_in * d_out,
        "n_samples": N,
        "relative_error": relative_error,        # ||ΔF|| / ||F||
        "explained_ratio": explained_ratio,       # ||A⊗G|| / ||F||
        "F_norm": F_norm,
        "KFAC_norm": np.sqrt(KFAC_norm_sq),
        "delta_norm": np.sqrt(delta_sq),
        "cond_A": cond_A,
        "cond_G": cond_G,
        "eff_rank_A": eff_rank_A,
        "eff_rank_G": eff_rank_G,
    }


# ─── Main experiment ───────────────────────────────────────────────

def main():
    print("Loading GPT-2 (124M)...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    model.train()  # need gradients

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Register hooks
    collector = ActivationGradientCollector(max_samples=MAX_SAMPLES)
    collector.register(model)

    # Use real text from WikiText-2
    print("Loading WikiText-2 dataset...")
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    # Concatenate all text, tokenize, split into chunks
    all_text = "\n".join([t for t in ds["text"] if t.strip()])
    all_ids = tokenizer.encode(all_text, add_special_tokens=False)
    all_ids = all_ids[: (len(all_ids) // SEQ_LEN) * SEQ_LEN]
    all_ids = torch.tensor(all_ids).reshape(-1, SEQ_LEN)
    print(f"  Total chunks: {all_ids.shape[0]}, using {NUM_BATCHES * BATCH_SIZE}")

    print(f"Running {NUM_BATCHES} forward-backward passes...")

    for batch_idx in range(NUM_BATCHES):
        start = batch_idx * BATCH_SIZE
        input_ids = all_ids[start : start + BATCH_SIZE].to(DEVICE)
        labels = input_ids.clone()

        # Forward + backward
        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss
        loss.backward()

        model.zero_grad()

        print(f"  Batch {batch_idx + 1}/{NUM_BATCHES}, loss={loss.item():.4f}")

    collector.remove_hooks()

    # Compute metrics for each layer
    print("\nComputing K-FAC approximation error per layer...")
    print("=" * 90)

    results = {}
    summary_lines = []

    header = f"{'Layer':<45} {'dims':>12} {'N':>5} {'rel_err':>8} {'expl':>8} {'cond(A)':>10} {'cond(G)':>10}"
    print(header)
    print("-" * 90)

    for name in sorted(collector.activations.keys()):
        act, grad = collector.get_data(name)
        if act is None or act.shape[0] < 16:
            continue

        metrics = compute_kfac_loss(act, grad)
        results[name] = metrics

        line = (
            f"{name:<45} "
            f"{metrics['d_in']:>5}x{metrics['d_out']:<5} "
            f"{metrics['n_samples']:>5} "
            f"{metrics['relative_error']:>8.4f} "
            f"{metrics['explained_ratio']:>8.4f} "
            f"{metrics['cond_A']:>10.1f} "
            f"{metrics['cond_G']:>10.1f}"
        )
        print(line)
        summary_lines.append(line)

    # Summary statistics
    print("\n" + "=" * 90)
    errors = [r["relative_error"] for r in results.values()]
    if errors:
        print(f"\nSummary across {len(errors)} layers:")
        print(f"  Relative error  ||ΔF||/||F||:")
        print(f"    Mean:   {np.mean(errors):.4f}")
        print(f"    Median: {np.median(errors):.4f}")
        print(f"    Min:    {np.min(errors):.4f}")
        print(f"    Max:    {np.max(errors):.4f}")
        print(f"    Std:    {np.std(errors):.4f}")

        # Breakdown by layer type
        attn_errors = [r["relative_error"] for n, r in results.items()
                       if "attn" in n]
        mlp_errors = [r["relative_error"] for n, r in results.items()
                      if "mlp" in n]

        if attn_errors:
            print(f"\n  Attention layers ({len(attn_errors)}):")
            print(f"    Mean error: {np.mean(attn_errors):.4f}")
        if mlp_errors:
            print(f"  MLP layers ({len(mlp_errors)}):")
            print(f"    Mean error: {np.mean(mlp_errors):.4f}")

        # Per-block summary
        print(f"\n  Per transformer block (mean relative error):")
        for block_idx in range(12):  # GPT-2 has 12 blocks
            block_errors = [r["relative_error"] for n, r in results.items()
                            if f".{block_idx}." in n]
            if block_errors:
                print(f"    Block {block_idx:>2}: {np.mean(block_errors):.4f}")

    print(f"\nInterpretation:")
    print(f"  relative_error = ||F - A x G||_F / ||F||_F")
    print(f"  = fraction of Fisher info lost by K-FAC independence assumption")
    print(f"  If > 0.05: significant info loss, enhanced preconditioner may help")
    print(f"  If < 0.01: K-FAC captures almost all Fisher structure")

    # Save results
    output_path = os.path.join(os.path.dirname(__file__), OUTPUT_FILE)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to {output_path}")


if __name__ == "__main__":
    main()
