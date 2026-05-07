"""
Single-run training script for the LR sweep + multi-seed protocol.

Each invocation runs ONE optimizer × ONE LR × ONE seed and writes a JSON
to train_sweep_results/{optimizer}_lr{lr}_seed{seed}_steps{steps}.json.

Use run_sweep.py to drive all combinations.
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
from train_dap import (
    KFACLayer, KFACOptimizer,
    KFAC_DAMPING, KFAC_EMA_DECAY, KFAC_UPDATE_FREQ, KFAC_INV_FREQ,
    DAP_CG_ITERS, DAP_CG_DAMPING, DAP_ERROR_THRESHOLD,
    BATCH_SIZE, SEQ_LEN, EVAL_EVERY, LOG_EVERY,
    load_data, get_batch, evaluate, train_one_config, load_kfac_errors,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(OUTPUT_DIR, "train_sweep_results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_optimizer(optimizer_name, model, lr, kfac_errors=None):
    """Build the requested optimizer at the given LR.

    Returns: (standard_torch_optimizer, custom_optimizer_with_hooks)
        Exactly one is non-None. Custom-hook optimizers (KFAC, DAP) need
        the train loop's `custom_opt` path; standard ones use plain `step()`.

    Standard optimizers (P0-2):
      - sophia/soap/fadam come from pytorch-optimizer (>=3.10.0); install
        via `pip install pytorch-optimizer` on the server.
      - SophiaH is currently STUBBED OUT with NotImplementedError because
        it requires periodic Hessian-vector updates (`update_period=10`) in
        the training loop, which `train_one_config` does not yet support.
    """
    if optimizer_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01), None
    if optimizer_name == "kfac":
        opt = KFACOptimizer(model, lr=lr)
        return None, opt
    if optimizer_name == "dap":
        opt = DAPOptimizer(
            model, lr=lr, weight_decay=0.01,
            damping=KFAC_DAMPING, ema_decay=KFAC_EMA_DECAY,
            update_freq=KFAC_UPDATE_FREQ, inv_freq=KFAC_INV_FREQ,
            cg_iters=DAP_CG_ITERS, cg_damping=DAP_CG_DAMPING,
            kfac_errors=kfac_errors, error_threshold=DAP_ERROR_THRESHOLD,
            device=DEVICE,
        )
        return None, opt
    if optimizer_name == "soap":
        # SOAP: Shampoo + Adam hybrid. Vyas et al. 2024.
        # Key params: betas=(0.95, 0.95), precondition_frequency=10 (=K-FAC inv_freq).
        from pytorch_optimizer import SOAP
        return SOAP(
            model.parameters(), lr=lr,
            betas=(0.95, 0.95), shampoo_beta=0.95,
            weight_decay=0.01,
            precondition_frequency=10,
            max_precondition_dim=10000,
        ), None
    if optimizer_name == "fadam":
        # FAdam: Adam-as-natural-gradient with diagonal empirical Fisher. Hwang 2024.
        # 2026-05-03 update: revert to paper-default clip=1.0 and weight_decay=0.1.
        # Earlier "no clipping" config (clip=1e9, weight_decay=0.01) caused NaN
        # divergence at step 1 across all tested LRs. FAdam appears to require
        # gradient clipping for numerical stability — this is a known property of
        # natural-gradient methods using sqrt(F) precondition (the conditioning
        # of F^(p) at p=0.5 amplifies tail gradients).
        # Note: the paper's "no gradient clipping" rule is for THE COMPARISON
        # methods (AdamW, K-FAC) for fairness; if FAdam intrinsically needs
        # clipping to function, we report it WITH clipping and note this caveat.
        from pytorch_optimizer import FAdam
        return FAdam(
            model.parameters(), lr=lr,
            betas=(0.9, 0.999),
            weight_decay=0.1,   # FAdam paper default
            clip=1.0,           # FAdam paper default; required for stability
            p=0.5,
            eps=1e-8,
        ), None
    if optimizer_name == "sophia":
        raise NotImplementedError(
            "SophiaH requires a Hutchinson-Hessian update step every 10 "
            "iterations; train_one_config in train_dap.py needs to be "
            "extended before sophia can be used. Defer to follow-up work."
        )
    raise ValueError(f"unknown optimizer: {optimizer_name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--optimizer", required=True,
                   choices=["adamw", "kfac", "dap", "soap", "fadam", "sophia"])
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--model", default="gpt2",
                   help="HuggingFace model id (gpt2, distilgpt2, etc.)")
    p.add_argument("--dataset", default="wikitext",
                   choices=["wikitext", "tinystories"],
                   help="Training dataset (wikitext-2 or TinyStories)")
    p.add_argument("--force", action="store_true",
                   help="re-run even if result already exists")
    p.add_argument("--batch_size", type=int, default=None,
                   help="effective batch size (default: train_dap.BATCH_SIZE=4). "
                        "P0-1 batch-size sweep passes 1/4/16/64/256.")
    args = p.parse_args()

    model_tag = "" if args.model == "gpt2" else f"_{args.model}"
    dataset_tag = "" if args.dataset == "wikitext" else f"_{args.dataset}"
    # bs_tag: omit when default (B=4) so existing run_sweep.py outputs keep
    # their original filenames (back-compat with figure scripts that glob
    # train_sweep_results/*.json without _bs filtering).
    bs_tag = "" if args.batch_size in (None, BATCH_SIZE) else f"_bs{args.batch_size}"
    out_path = os.path.join(
        RESULTS_DIR,
        f"{args.optimizer}_lr{args.lr:.0e}_seed{args.seed}_steps{args.steps}{model_tag}{dataset_tag}{bs_tag}.json"
    )
    if os.path.exists(out_path) and not args.force:
        print(f"SKIP (exists): {out_path}")
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"=== {args.optimizer} lr={args.lr} seed={args.seed} steps={args.steps} model={args.model} ===")
    print(f"Device: {DEVICE}")

    tokenizer = GPT2Tokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_chunks = load_data(tokenizer, split="train", dataset=args.dataset)
    val_chunks = load_data(tokenizer, split="validation", dataset=args.dataset)

    base_model = GPT2LMHeadModel.from_pretrained(args.model)
    base_state = copy.deepcopy(base_model.state_dict())
    del base_model

    kfac_errors = load_kfac_errors() if args.optimizer == "dap" else None

    model = GPT2LMHeadModel.from_pretrained(args.model).to(DEVICE)
    model.load_state_dict(base_state)
    model.train()

    torch.manual_seed(args.seed)  # reset for optimizer init
    np.random.seed(args.seed)
    optimizer, custom_opt = build_optimizer(args.optimizer, model, args.lr,
                                              kfac_errors=kfac_errors)

    label = f"{args.optimizer}_lr{args.lr}_seed{args.seed}"
    t0 = time.time()
    history = train_one_config(label, model, optimizer, args.steps,
                                train_chunks, val_chunks, custom_opt=custom_opt,
                                batch_size=args.batch_size)
    elapsed = time.time() - t0

    history["optimizer"] = args.optimizer
    history["lr"] = args.lr
    history["seed"] = args.seed
    history["total_steps"] = args.steps
    history["model"] = args.model
    history["dataset"] = args.dataset
    history["wall_time_seconds"] = elapsed
    # batch_size also stored by train_one_config; ensure top-level key for
    # downstream aggregators that read result["batch_size"] directly.
    history.setdefault("batch_size", args.batch_size or BATCH_SIZE)

    val_min = min(history["val_loss"]) if history["val_loss"] else float("nan")
    val_argmin_step = history["val_steps"][int(np.argmin(history["val_loss"]))] \
        if history["val_loss"] else -1
    val_final = history["val_loss"][-1] if history["val_loss"] else float("nan")
    avg_step = float(np.mean(history["time_per_step"])) if history["time_per_step"] else 0.0
    history["val_min"] = val_min
    history["val_min_step"] = val_argmin_step
    history["val_final"] = val_final
    history["avg_step_time"] = avg_step

    with open(out_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved: {out_path}")
    print(f"  val_min={val_min:.4f}@{val_argmin_step}  val_final={val_final:.4f}  "
          f"avg_step={avg_step:.3f}s  wall={elapsed:.0f}s")


if __name__ == "__main__":
    main()
