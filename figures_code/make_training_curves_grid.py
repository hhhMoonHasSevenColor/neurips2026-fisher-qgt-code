"""Generate the (optimizer × batch-size) val-loss grid figure.

3 rows (AdamW / K-FAC / SOAP) × 4 cols (B=1, 4, 16, 64).

Each cell shows three thin seed lines + one bold median line. A red dot
marks the val-min step. The B=4 cell for SOAP is genuinely empty —
SOAP was added in P0-2 and only ran at B∈{1,16,64}; we annotate that
explicitly instead of leaving a bare "(no data)" placeholder.
"""
import json
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "train_sweep_results")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "paper_polish", "scripts"))
from lib.aesthetic import PALETTE, apply_paper_style

apply_paper_style(base_size=13)
plt.rcParams.update({
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 1.4,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
})

OPTIMIZERS = ["adamw", "kfac", "soap"]
OPT_LABELS = {"adamw": "AdamW", "kfac": "K-FAC", "soap": "SOAP"}
OPT_COLORS = {
    "adamw": PALETTE["adamw"],
    "kfac":  "#F59E0B",   # amber — distinct from green-family
    "soap":  PALETTE["reference"],
}
BATCH_SIZES = [1, 4, 16, 64]
STEPS = 1500


def load_runs():
    """Group runs by (opt, B, lr) → {seed: history}."""
    grouped = defaultdict(dict)
    for fn in os.listdir(RESULTS_DIR):
        if not fn.endswith(".json"):
            continue
        if "_distilgpt2" in fn or "_tinystories" in fn or "_steps300" in fn:
            continue
        m = re.match(r"(\w+)_lr([\de.\-]+)_seed(\d+)_steps(\d+)(.*)\.json", fn)
        if not m:
            continue
        opt, lr_s, seed, steps, suffix = m.groups()
        if int(steps) != STEPS:
            continue
        if opt not in OPTIMIZERS:
            continue
        bs_m = re.search(r"_bs(\d+)", suffix)
        B = int(bs_m.group(1)) if bs_m else 4
        with open(os.path.join(RESULTS_DIR, fn)) as f:
            d = json.load(f)
        if "val_loss" not in d or "val_steps" not in d:
            continue
        grouped[(opt, B, float(lr_s))][int(seed)] = d
    return grouped


def best_lr_for_cell(grouped, opt, B):
    """Pick LR with lowest median val_min across seeds."""
    candidates = []
    for (o, b, lr), seed_runs in grouped.items():
        if o != opt or b != B:
            continue
        if len(seed_runs) < 1:
            continue
        val_mins = [min(d["val_loss"]) for d in seed_runs.values()
                    if d.get("val_loss")]
        if not val_mins:
            continue
        median_min = float(np.median(val_mins))
        candidates.append((median_min, lr, seed_runs))
    if not candidates:
        return None
    candidates.sort()
    _, lr, runs = candidates[0]
    return lr, runs


def draw_cell(ax, opt, B, runs):
    color = OPT_COLORS[opt]
    seed_curves = []
    common_steps = None
    for seed in sorted(runs.keys()):
        d = runs[seed]
        s = d["val_steps"]
        v = d["val_loss"]
        if not v:
            continue
        ax.plot(s, v, color=color, alpha=0.32, linewidth=1.0, zorder=2)
        seed_curves.append((s, v))
        if common_steps is None or len(s) < len(common_steps):
            common_steps = s
    if not seed_curves:
        return
    # Bold trace: median across seeds when ≥2, else the single-seed curve.
    ref = common_steps
    if len(seed_curves) >= 2:
        v_stack = []
        for s, v in seed_curves:
            v_interp = np.interp(ref, s, v)
            v_stack.append(v_interp)
        v_bold = np.median(np.stack(v_stack), axis=0)
        n_label = ""
    else:
        s, v = seed_curves[0]
        v_bold = np.interp(ref, s, v)
        n_label = ""
    ax.plot(ref, v_bold, color=color, linewidth=2.4, zorder=4,
            solid_capstyle="round")
    i = int(np.argmin(v_bold))
    vmin = float(v_bold[i])
    ax.scatter([ref[i]], [vmin], s=42, color="#DC2626",
               edgecolors="white", linewidths=1.0, zorder=6)
    ax.text(0.96, 0.96, f"min={vmin:.3f}@{ref[i]}{n_label}",
            transform=ax.transAxes, fontsize=8.5,
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.20", fc="white",
                      ec=PALETTE["muted"], lw=0.5, alpha=0.92))


def draw_empty_cell(ax, msg):
    """A genuinely-empty cell — clearly explain why."""
    ax.text(0.5, 0.55, "—", transform=ax.transAxes,
            fontsize=28, ha="center", va="center",
            color=PALETTE["muted"], alpha=0.6)
    ax.text(0.5, 0.30, msg, transform=ax.transAxes,
            fontsize=10.5, ha="center", va="center",
            color=PALETTE["muted"], style="italic", wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_alpha(0.3)
        spine.set_linestyle((0, (3, 3)))


def main():
    grouped = load_runs()

    fig, axes = plt.subplots(
        len(OPTIMIZERS), len(BATCH_SIZES),
        figsize=(8.5, 5.6),
        sharex="col", sharey="row",
    )

    for row, opt in enumerate(OPTIMIZERS):
        for col, B in enumerate(BATCH_SIZES):
            ax = axes[row, col]
            picked = best_lr_for_cell(grouped, opt, B)
            if picked is None:
                draw_empty_cell(
                    ax,
                    "SOAP not run at B=4\n(added post-hoc; B∈{1,16,64} only)"
                    if (opt == "soap" and B == 4)
                    else "no data",
                )
                continue
            lr, runs = picked
            draw_cell(ax, opt, B, runs)
            ax.text(0.03, 0.05, f"lr={lr:.0e}",
                    transform=ax.transAxes, fontsize=8.5,
                    color=PALETTE["muted"], ha="left", va="bottom",
                    style="italic")

    # Column titles (top row)
    for col, B in enumerate(BATCH_SIZES):
        axes[0, col].set_title(f"B = {B}", fontsize=12,
                               fontweight="medium", pad=6)
    # Row labels (leftmost column)
    for row, opt in enumerate(OPTIMIZERS):
        axes[row, 0].set_ylabel(
            f"{OPT_LABELS[opt]}\nval loss",
            fontsize=11, fontweight="medium",
        )
    # X label only on bottom row
    for col in range(len(BATCH_SIZES)):
        axes[-1, col].set_xlabel("step", fontsize=10.5)

    for ax in axes.flat:
        ax.tick_params(axis="both", labelsize=9.5)

    fig.suptitle(
        "Val loss across (optimizer, batch size) — best LR per cell, "
        "3 seeds + median, red dot = val-min step",
        fontsize=12, y=0.99,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_pdf = os.path.join(FIG_DIR, "fig_training_curves_grid.pdf")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_pdf.replace(".pdf", ".png"), dpi=160,
                bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_pdf}")
    print(f"saved {out_pdf.replace('.pdf', '.png')}")


if __name__ == "__main__":
    main()
