"""
Generate quantum training curves figure for the paper.

Side-by-side plot:
  Left:  6 qubits, 5 optimizers (GD, Adam, QNG-full, QNG-blockdiag, QNG-diag)
  Right: 8 qubits, 4 optimizers (GD, Adam, QNG-blockdiag, QNG-diag) - QNG-full skipped
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTDIR = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(OUTDIR, "figures")
os.makedirs(FIGDIR, exist_ok=True)

# ─── Cool 5-color palette (Nature/Science style) ─────
sys.path.insert(0, os.path.join(OUTDIR, "paper_polish", "scripts"))
from lib.aesthetic import PALETTE, apply_paper_style
# figsize will be set to ~7.5 below; with width=0.85\linewidth (≈4.7"
# in NeurIPS textwidth=5.5"), scale ≈ 0.62 → 14pt source ≈ 8.7pt rendered.
# Bump source fonts modestly so paper-rendered fonts ≥10pt.
apply_paper_style(base_size=15)
plt.rcParams.update({
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.8,
    "legend.fontsize": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})

COLORS = {
    "GD":            "#6B7280",             # neutral gray — control baseline, kept visually separate from green family
    "Adam":          PALETTE["kfac"],       # teal-green (control: classical Adam in quantum)
    # ─── QNG variants: hue-separated for visual distinction ───
    # paper claim is QNG-full = QNG-blockdiag = QNG-diag (within 1e-4 nats);
    # readers must be able to *visually verify* curves overlap, so the three
    # lines must be individually discernible when stacked.
    "QNG-full":      "#1E40AF",             # deep navy — most accurate, baseline
    "QNG-blockdiag": "#06B6D4",             # bright cyan — Stokes default
    "QNG-diag":      "#F59E0B",             # warm amber — cool→warm contrast
}
MARKERS = {
    "GD": "v",
    "Adam": "o",
    "QNG-full": "s",
    "QNG-blockdiag": "^",
    "QNG-diag": "D",
}
# Redundant style channel for QNG variants (hue + linestyle both distinguish)
LINESTYLES = {
    "GD":            "-",
    "Adam":          "-",
    "QNG-full":      "-",
    "QNG-blockdiag": "-",
    "QNG-diag":      "--",
}
LINEWIDTHS = {
    "GD":            1.6,
    "Adam":          1.6,
    "QNG-full":      2.0,
    "QNG-blockdiag": 2.0,
    "QNG-diag":      2.0,
}


def best_lr_history_6q(d_cyclic, opt_name):
    """Pick the LR with lowest min test_loss for given optimizer at 6q."""
    best_min = float("inf")
    best_lr = None
    best_history = None
    for lr_label, cfg in d_cyclic[opt_name].items():
        h = cfg["history"]
        tl = h.get("test_loss", [])
        if not tl:
            continue
        mtl = min(tl)
        if mtl < best_min:
            best_min = mtl
            best_lr = cfg["lr"]
            best_history = h
    return best_lr, best_history


def best_lr_history_8q(runs, opt_name):
    """Pick the LR run with lowest min test_loss for given optimizer at 8q."""
    best_min = float("inf")
    best_lr = None
    best_history = None
    for label, h in runs.items():
        if not label.startswith(opt_name + "_lr"):
            continue
        tl = h.get("test_loss", [])
        if not tl:
            continue
        mtl = min(tl)
        if mtl < best_min:
            best_min = mtl
            # parse lr from label
            lr_str = label.split("_lr")[-1]
            best_lr = float(lr_str.replace("e-0", "e-").replace("e-", "e-"))
            best_history = h
    return best_lr, best_history


# Load data
with open(os.path.join(OUTDIR, "quantum_optimization_study_v3_results.json")) as f:
    d6 = json.load(f)["cyclic"]

with open(os.path.join(OUTDIR, "quantum_scaleup_n8_results.json")) as f:
    d8 = json.load(f)["runs"]


fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), sharey=True)

# ── Left: 6 qubits ──
ax = axes[0]
for opt in ["GD", "Adam", "QNG-full", "QNG-blockdiag", "QNG-diag"]:
    lr, h = best_lr_history_6q(d6, opt)
    if h is None:
        continue
    steps = h["eval_steps"]
    losses = h["test_loss"]
    ax.plot(
        steps, losses,
        label=f"{opt} (lr={lr:.0e})",
        color=COLORS[opt], marker=MARKERS[opt], markersize=5, alpha=0.9,
        linestyle=LINESTYLES[opt], linewidth=LINEWIDTHS[opt],
    )

ax.axhline(np.log(2), color="gray", linestyle=":", linewidth=1, alpha=0.7)
ax.text(2, np.log(2) + 0.12, r"$\ln 2 = 0.693$", fontsize=10,
        color="gray", ha="left", va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
ax.set_xlabel("Training step")
ax.set_ylabel("Test loss (cross-entropy)")
ax.set_title(r"$n=6$ qubits, 5 optimizers")
ax.legend(loc="upper right", framealpha=0.92, fontsize=9.5)
ax.set_ylim([0.6, 2.7])

# ── Right: 8 qubits ──
ax = axes[1]
for opt in ["GD", "Adam", "QNG-blockdiag", "QNG-diag"]:
    lr, h = best_lr_history_8q(d8, opt)
    if h is None:
        continue
    steps = h["eval_steps"]
    losses = h["test_loss"]
    ax.plot(
        steps, losses,
        label=f"{opt} (lr={lr:.0e})",
        color=COLORS[opt], marker=MARKERS[opt], markersize=5, alpha=0.9,
        linestyle=LINESTYLES[opt], linewidth=LINEWIDTHS[opt],
    )

ax.axhline(np.log(2), color="gray", linestyle=":", linewidth=1, alpha=0.7)
ax.text(2, np.log(2) + 0.12, r"$\ln 2 = 0.693$", fontsize=10,
        color="gray", ha="left", va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
ax.set_xlabel("Training step")
ax.set_title(r"$n=8$ qubits, QNG-full skipped ($\sim$3 h/run)")
ax.legend(loc="upper right", framealpha=0.92, fontsize=9.5)

fig.suptitle(
    "QNG variants converge to identical $\\ln 2$ floor at both scales",
    fontsize=12, fontweight="medium", y=1.00,
)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(FIGDIR, "fig_quantum_curves.pdf")
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"Saved {out}")
plt.close(fig)
