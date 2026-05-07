"""
Hero/Teaser figure for page 1 of paper_neurips_classical.

Two-panel layout:
  Left: K-FAC discards 88% of Fisher info (per-layer-type bar chart)
  Right: Despite that, AdamW still beats K-FAC family (multi-seed comparison)
"""
import json
import os
import glob
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTDIR = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(OUTDIR, "figures")

# ─── Cool 5-color palette (Nature/Science style) ─────
sys.path.insert(0, os.path.join(OUTDIR, "paper_polish", "scripts"))
from lib.aesthetic import PALETTE, apply_paper_style
apply_paper_style(base_size=14)
plt.rcParams.update({
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 1.8,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5,
})


# ── LEFT PANEL: K-FAC error per layer type ──
def left_panel(ax):
    with open(os.path.join(OUTDIR, "kfac_loss_results_wikitext.json")) as f:
        data = json.load(f)

    by_type = defaultdict(list)
    for name, m in data.items():
        if "lm_head" in name:
            continue
        if "attn.c_attn" in name:
            kind = "Attn QKV\n(c_attn)"
        elif "attn.c_proj" in name:
            kind = "Attn proj\n(c_proj)"
        elif "mlp.c_fc" in name:
            kind = "MLP fc\n(c_fc)"
        elif "mlp.c_proj" in name:
            kind = "MLP proj\n(c_proj)"
        else:
            continue
        by_type[kind].append(m["relative_error"])

    types = ["Attn QKV\n(c_attn)", "Attn proj\n(c_proj)", "MLP fc\n(c_fc)", "MLP proj\n(c_proj)"]
    medians = [np.median(by_type[t]) for t in types]
    means = [np.mean(by_type[t]) for t in types]
    maxs = [np.max(by_type[t]) for t in types]
    counts = [len(by_type[t]) for t in types]

    x = np.arange(len(types))
    colors = [PALETTE["kfac"], PALETTE["adamw"], PALETTE["soap"], PALETTE["dap"]]
    bars = ax.bar(x, medians, color=colors, alpha=0.85, edgecolor="black",
                  linewidth=0.5, label="Median")

    # Whiskers showing min-max
    for i, t in enumerate(types):
        vals = by_type[t]
        ax.plot([x[i], x[i]], [min(vals), max(vals)], color="black", linewidth=1.5, alpha=0.6)
        ax.plot([x[i] - 0.05, x[i] + 0.05], [max(vals), max(vals)], color="black", linewidth=1.5, alpha=0.6)
        ax.plot([x[i] - 0.05, x[i] + 0.05], [min(vals), min(vals)], color="black", linewidth=1.5, alpha=0.6)

    # Bar median values — uniformly placed JUST ABOVE the bar
    # (above whisker top would collide with max-marker; above bar is
    # cleanest because for short bars the bar height is 0.7–0.9 and
    # the whisker only extends ~0.2–0.7 above that, giving room).
    # For the tall bar the value goes inside.
    tall_threshold = 2.0
    for i, m in enumerate(medians):
        if m > tall_threshold:
            ax.text(i, m / 2, f"{m:.2f}",
                    ha="center", va="center", fontsize=14,
                    fontweight="bold", color="white")
        else:
            # Place ABOVE the whisker top (=max), with breathing room
            mx = maxs[i]
            ax.text(i, mx + 0.4, f"{m:.2f}",
                    ha="center", va="bottom", fontsize=12,
                    fontweight="bold", color="black")

    # NO per-bar "max X.Y×" labels — the whisker already visualizes the
    # range and labelling each one creates clutter and overlap on short
    # bars. The single most-extreme value is called out by the corner
    # box below; readers can read precise max off the y-axis.

    # Median line across all 49 layers
    all_errs = [v for vs in by_type.values() for v in vs]
    overall_median = np.median(all_errs)
    ax.axhline(overall_median, color="black", linestyle="--",
               linewidth=1.2, alpha=0.45)

    # Single corner annotation that summarizes the headline finding
    # (replaces all four per-bar "max X.Y×" labels)
    max_attn = maxs[0]  # Attn QKV is always the tallest
    other_max = max(maxs[1:])
    ax.text(
        0.985, 0.97,
        f"All-layer median = {overall_median:.2f}\n"
        f"Attn QKV peaks at {max_attn:.1f}×; others ≤ {other_max:.1f}×",
        transform=ax.transAxes,
        fontsize=10.5, color="black", ha="right", va="top",
        linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                  edgecolor="#888888", lw=0.7, alpha=0.94),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(types, fontsize=10.5)
    ax.set_ylabel(r"$\|F - A \otimes G\|_F \, / \, \|F\|_F$", fontsize=13)
    ax.set_title("K-FAC discards 88% of Fisher info\n"
                 "(GPT-2 124M, 49 layers)",
                 fontsize=12, fontweight="medium")
    ax.set_ylim([0, max(maxs) * 1.18])
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='y', alpha=0.3)
    ax.grid(axis='x', alpha=0)


# ── RIGHT PANEL: Optimizer comparison (multi-seed mean ± std) ──
def right_panel(ax):
    # Build summary from sweep results + Kaggle
    runs = []
    for path in sorted(glob.glob(os.path.join(OUTDIR, "train_sweep_results", "*.json"))):
        if "_distilgpt2" in path or "_steps200" in path or "_tinystories" in path:
            continue
        with open(path) as f:
            runs.append(json.load(f))
    grouped = defaultdict(list)
    for r in runs:
        if r.get("total_steps") == 1500:
            grouped[(r["optimizer"], r["lr"])].append(r["val_min"])

    laptop_best = {}
    for (opt, lr), vs in grouped.items():
        if len(vs) >= 3:
            mean = float(np.mean(vs))
            std = float(np.std(vs, ddof=1))
            if opt not in laptop_best or mean < laptop_best[opt][1]:
                laptop_best[opt] = (lr, mean, std)

    # Kaggle baselines
    kaggle_path = os.path.join(OUTDIR, "kaggle_output", "kaggle_baseline_summary.json")
    kaggle = {}
    if os.path.exists(kaggle_path):
        with open(kaggle_path) as f:
            ks = json.load(f)
        for k, info in ks.items():
            if info.get("n_seeds", 0) > 0 and info.get("mean") is not None:
                kaggle[k] = (info["lr"], info["mean"], info["std"])

    # Build entries
    entries = []
    if "adamw" in laptop_best:
        entries.append(("AdamW", laptop_best["adamw"][1], laptop_best["adamw"][2], PALETTE["adamw"], True))
    if "kfac" in laptop_best:
        entries.append(("K-FAC", laptop_best["kfac"][1], laptop_best["kfac"][2], PALETTE["kfac"], False))
    if "dap" in laptop_best:
        entries.append(("DAP\n(ours)", laptop_best["dap"][1], laptop_best["dap"][2], PALETTE["dap"], False))
    if "fadam" in kaggle:
        entries.append(("FAdam", kaggle["fadam"][1], kaggle["fadam"][2], PALETTE["soap"], False))
    if "sophia" in kaggle:
        entries.append(("Sophia", kaggle["sophia"][1], kaggle["sophia"][2], PALETTE["reference"], False))

    entries.sort(key=lambda e: e[1])

    names = [e[0] for e in entries]
    means = [e[1] for e in entries]
    stds = [e[2] for e in entries]
    colors = [e[3] for e in entries]
    is_best = [e[4] for e in entries]

    x = np.arange(len(entries))
    # IMPORTANT: bars start at y_floor (NOT y=0), otherwise the bar
    # rectangle extends from y=0 down below the visible axes (since
    # ylim starts at ~3.2). That extra "invisible" rectangle fools
    # bbox_inches="tight" into expanding the canvas downward, which
    # was the root cause of the bottom-whitespace problem.
    y_floor = min(means) - 0.1
    means_above_floor = [m - y_floor for m in means]
    bars = ax.bar(x, means_above_floor, bottom=y_floor,
                  yerr=stds, capsize=6, color=colors,
                  alpha=0.85, edgecolor="black", linewidth=0.6,
                  error_kw={"linewidth": 1.4})

    # Annotations (use absolute y values, not floor-relative)
    for i, (m, s) in enumerate(zip(means, stds)):
        if is_best[i]:
            ax.text(i, m + s + 0.030, f"{m:.3f}\n±{s:.3f}",
                    ha="center", va="bottom", fontsize=12, fontweight="bold")
        else:
            gap = m - means[0]  # gap to best
            ax.text(i, m + s + 0.030, f"{m:.3f}\n+{gap:.3f}",
                    ha="center", va="bottom", fontsize=11.5)

    # Star on best — placed at midpoint of bar (between floor and mean)
    ax.text(0, (y_floor + means[0]) / 2, "★",
            ha="center", va="center", fontsize=24, color="white")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel("Best validation loss (nats)", fontsize=13)
    ax.set_title("Yet AdamW dominates\n(3 seeds, best LR)",
                 fontsize=12, fontweight="medium")
    ax.set_ylim([y_floor, max(means) + max(stds) * 2 + 0.22])

    # Highlight gap
    ax.axhline(means[0], color=PALETTE["adamw"], linestyle=":", linewidth=1.2, alpha=0.5)


# ── Compose ──
# No suptitle — the two panel titles + the LaTeX caption already
# convey the story. constrained_layout=True replaces tight_layout +
# bbox_inches='tight' which were fighting each other and leaving a
# big bottom whitespace.
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(8.0, 3.3),
    gridspec_kw={"width_ratios": [1, 1.05]},
)
left_panel(ax1)
right_panel(ax2)

# Manual tight margins (no suptitle so top margin can be tiny).
fig.subplots_adjust(top=0.88, bottom=0.20, left=0.075, right=0.985,
                    wspace=0.32)

out = os.path.join(FIGDIR, "fig_hero.pdf")
fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
fig.savefig(out.replace(".pdf", ".png"), dpi=150,
            bbox_inches="tight", pad_inches=0.05)
print(f"Saved {out}")
plt.close(fig)
