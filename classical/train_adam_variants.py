"""
GPT-2 Adam mechanism decomposition at scale.

Run 4 Adam variants × 3 seeds × 2 LRs at GPT-2 124M / WikiText-2 finetune
to test whether the d=64 mechanism (only v_t = (\bar g)^2 breaks K-FAC ceiling)
replicates at GPT-2 scale.

Variants:
  - novariance       : v_t = EMA(g) [running mean, no squaring]
                       precond = g / |v_t|
  - truefisher_sqrt  : v_t = EMA(g_sampled^2) [model-sampled true Fisher diag]
                       precond = g / sqrt(v_t)
  - truefisher_nosqrt: same v_t, precond = g / v_t
  - empfisher        : v_t = EMA of (per-sample squared gradients), precond = g / sqrt(v_t)
                       (uses microbatch=1 accumulation; ~4x slower)

All use the standard Adam scaffolding (β1=0.9, β2=0.999, bias correction).
Single optimizer module; outputs JSON to train_sweep_results/.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from train_dap import (
    BATCH_SIZE, SEQ_LEN, EVAL_EVERY, LOG_EVERY,
    load_data, get_batch, evaluate,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "train_sweep_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
EPS_NOVAR = 1e-3   # NoVariance is unstable at GPT-2 scale without stronger damping
DAMPING = 1e-2
GRAD_CLIP = 1.0    # Stability: clip gradients before optimizer step
FISHER_REFRESH_EVERY = 50
FISHER_REFRESH_SAMPLES = 4


class AdamVariant:
    """Adam scaffolding with pluggable v_t rule."""

    def __init__(self, params, lr, mode):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.mode = mode
        self.step_count = 0
        self.m = [torch.zeros_like(p, device=p.device) for p in self.params]
        self.v = [torch.zeros_like(p, device=p.device) for p in self.params]
        # For TrueFisher: v stores running EMA of sampled-gradient squared
        # For NoVariance: v stores running EMA of gradient (NOT squared)
        # For EmpFisher: v stores running EMA of per-sample squared gradient

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

    def step(self):
        self.step_count += 1
        bc1 = 1 - BETA1 ** self.step_count
        bc2 = 1 - BETA2 ** self.step_count
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad.data

            if self.mode == "novariance":
                # v_t tracks running mean of g (NO squaring)
                self.v[i].mul_(BETA2).add_(g, alpha=1 - BETA2)
                v_hat = self.v[i] / bc2
                # Precondition by 1/|v_hat|. Larger EPS for stability at GPT-2 scale:
                # high-dim gradients have many directions where E[g] ~ 0,
                # which would make precond explode without damping.
                precond = g / (v_hat.abs() + EPS_NOVAR)

            elif self.mode == "truefisher_sqrt":
                # v_t was already updated externally via update_fisher_diag.
                # Add damping inside sqrt to prevent precond explosion when Fisher
                # diag is small (common in GPT-2 init / under-estimated layers).
                v_hat = self.v[i] / max(bc2, 1e-12)
                precond = g / (torch.sqrt(v_hat.abs() + DAMPING) + EPS)

            elif self.mode == "truefisher_nosqrt":
                v_hat = self.v[i] / max(bc2, 1e-12)
                # 1/v directly with damping (DAMPING=1e-2 floor)
                precond = g / (v_hat.abs() + DAMPING)

            elif self.mode == "empfisher":
                # v_t was already updated externally via accumulate_empfisher
                v_hat = self.v[i] / bc2
                precond = g / (torch.sqrt(v_hat.abs()) + EPS)

            else:
                raise ValueError(f"unknown mode: {self.mode}")

            if not torch.all(torch.isfinite(precond)):
                # Diverged
                return False

            self.m[i].mul_(BETA1).add_(precond, alpha=1 - BETA1)
            m_hat = self.m[i] / bc1
            p.data.add_(m_hat, alpha=-self.lr)
        return True

    def update_truefisher_diag(self, model, ids, n_samples=4):
        """Refresh self.v[i] using gradient² of model-sampled labels.

        Sample y ~ p_theta(y|x), compute -log p_theta(y|x), backward, accumulate g²,
        then set self.v[i] = (1-BETA2) * accumulated + BETA2 * self.v[i] (EMA).
        """
        model.eval()
        with torch.no_grad():
            logits = model(input_ids=ids).logits  # [B, T, V]
        model.train()
        # Sample labels y_t ~ Categorical(softmax(logits[:, t, :]))
        probs = torch.softmax(logits, dim=-1)
        sampled = torch.multinomial(
            probs.view(-1, probs.shape[-1]), n_samples, replacement=True
        ).view(*probs.shape[:-1], n_samples)
        # Average squared grad over n_samples
        g_sq_acc = [torch.zeros_like(p, device=p.device) for p in self.params]
        for s in range(n_samples):
            self.zero_grad()
            y_s = sampled[..., s]
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]), y_s.view(-1), reduction="mean"
            )
            # Need grad of loss wrt model params; but logits is a tensor with no graph
            # Solution: re-do forward to get a fresh graph
            re_out = model(input_ids=ids)
            loss = F.cross_entropy(
                re_out.logits.view(-1, re_out.logits.shape[-1]),
                y_s.view(-1),
                reduction="mean",
            )
            loss.backward()
            for i, p in enumerate(self.params):
                if p.grad is not None:
                    g_sq_acc[i].add_(p.grad.data ** 2)
        # EMA update
        for i in range(len(self.v)):
            avg_sq = g_sq_acc[i] / n_samples
            self.v[i].mul_(BETA2).add_(avg_sq, alpha=1 - BETA2)
        self.zero_grad()

    def accumulate_empfisher(self, model, ids, lab):
        """Compute per-sample (per-sequence) g², EMA into v_t.

        Then also do a standard batch backward to populate p.grad for step().
        """
        # Per-sample squared gradient via micro-batch=1 loop
        B = ids.shape[0]
        g_sq_acc = [torch.zeros_like(p, device=p.device) for p in self.params]
        for b in range(B):
            self.zero_grad()
            ids_b = ids[b:b + 1]
            lab_b = lab[b:b + 1]
            out = model(input_ids=ids_b, labels=lab_b)
            out.loss.backward()
            for i, p in enumerate(self.params):
                if p.grad is not None:
                    g_sq_acc[i].add_(p.grad.data ** 2)
        # EMA update
        for i in range(len(self.v)):
            avg_sq = g_sq_acc[i] / B
            self.v[i].mul_(BETA2).add_(avg_sq, alpha=1 - BETA2)
        # Now do a standard batch backward to populate gradients for step()
        self.zero_grad()
        out = model(input_ids=ids, labels=lab)
        out.loss.backward()
        return out.loss


def train_adam_variant(model, mode, lr, total_steps, train_chunks, val_chunks):
    opt = AdamVariant(model.parameters(), lr=lr, mode=mode)

    # Initialize: for truefisher modes, do an initial fisher diag estimate
    if mode in ("truefisher_sqrt", "truefisher_nosqrt"):
        ids, _ = get_batch(train_chunks, 0)
        opt.update_truefisher_diag(model, ids, n_samples=FISHER_REFRESH_SAMPLES)

    history = {
        "config": f"{mode}_lr{lr:.0e}",
        "train_loss": [],
        "val_loss": [],
        "steps": [],
        "val_steps": [],
        "time_per_step": [],
    }
    model.train()
    print(f"\n=== {mode} lr={lr:.0e} ===")
    t0 = time.time()
    for step in range(1, total_steps + 1):
        s_t0 = time.time()
        ids, lab = get_batch(train_chunks, step)

        if mode == "empfisher":
            loss = opt.accumulate_empfisher(model, ids, lab)
        else:
            opt.zero_grad()
            out = model(input_ids=ids, labels=lab)
            loss = out.loss
            loss.backward()

        # Gradient clipping for stability across all variants
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad and p.grad is not None],
            GRAD_CLIP
        )

        # Periodic Fisher diag refresh for truefisher modes
        if mode in ("truefisher_sqrt", "truefisher_nosqrt") and step % FISHER_REFRESH_EVERY == 0:
            opt.update_truefisher_diag(model, ids, n_samples=FISHER_REFRESH_SAMPLES)
            # update_truefisher_diag clears grads at end; redo backward
            opt.zero_grad()
            out = model(input_ids=ids, labels=lab)
            loss = out.loss
            loss.backward()

        ok = opt.step()
        if not ok:
            print(f"  Step {step}: DIVERGED")
            break

        s_t = time.time() - s_t0
        if step % LOG_EVERY == 0 or step == 1:
            history["train_loss"].append(loss.item())
            history["steps"].append(step)
            history["time_per_step"].append(s_t)
        if step % EVAL_EVERY == 0 or step == 1:
            v = evaluate(model, val_chunks)
            history["val_loss"].append(v)
            history["val_steps"].append(step)
            elapsed = time.time() - t0
            print(f"  Step {step:>5}/{total_steps}  "
                  f"train={loss.item():.4f}  val={v:.4f}  "
                  f"time={elapsed:.0f}s  step={s_t:.3f}s",
                  flush=True)
    v = evaluate(model, val_chunks)
    history["val_loss"].append(v)
    history["val_steps"].append(total_steps)
    print(f"  Final val={v:.4f}", flush=True)
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True,
                   choices=["novariance", "truefisher_sqrt",
                            "truefisher_nosqrt", "empfisher"])
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--model", default="gpt2")
    p.add_argument("--dataset", default="wikitext", choices=["wikitext", "tinystories"])
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    model_tag = "" if args.model == "gpt2" else f"_{args.model}"
    dataset_tag = "" if args.dataset == "wikitext" else f"_{args.dataset}"
    out_path = os.path.join(
        RESULTS_DIR,
        f"{args.mode}_lr{args.lr:.0e}_seed{args.seed}_steps{args.steps}{model_tag}{dataset_tag}.json"
    )
    if os.path.exists(out_path) and not args.force:
        print(f"SKIP (exists): {out_path}")
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Loading {args.model} / {args.dataset} ...")
    tokenizer = GPT2Tokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    train_chunks = load_data(tokenizer, "train", dataset=args.dataset)
    val_chunks = load_data(tokenizer, "validation", dataset=args.dataset)
    print(f"Train chunks: {len(train_chunks)}, Val chunks: {len(val_chunks)}")

    model = GPT2LMHeadModel.from_pretrained(args.model).to(DEVICE)

    history = train_adam_variant(
        model, args.mode, args.lr, args.steps, train_chunks, val_chunks
    )

    # Compute summary
    val_min = min(history["val_loss"])
    val_min_step = history["val_steps"][history["val_loss"].index(val_min)]
    val_final = history["val_loss"][-1]
    avg_step = sum(history["time_per_step"]) / max(len(history["time_per_step"]), 1)
    wall = sum(history["time_per_step"])
    history["val_min"] = val_min
    history["val_min_step"] = val_min_step
    history["val_final"] = val_final
    history["avg_step_time"] = avg_step
    history["wall_time"] = wall

    with open(out_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved: {out_path}")
    print(f"  val_min={val_min:.4f}@{val_min_step}  val_final={val_final:.4f}  "
          f"avg_step={avg_step:.3f}s  wall={wall:.0f}s")


if __name__ == "__main__":
    main()
