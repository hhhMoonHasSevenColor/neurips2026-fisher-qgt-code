"""
Cross-scale consistency figure: AdamW vs K-FAC at 4 scales.

Shows the AdamW > K-FAC pattern is robust across:
  - Micro-Transformer d=32 (22K params, pre-training from scratch)
  - Micro-Transformer d=64 (77K params, pre-training from scratch)
  - DistilGPT-2 82M (finetuning)
  - GPT-2 124M (finetuning)

This addresses the "single-architecture artifact" concern.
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
os.makedirs(FIGDIR, exist_ok=True)

# ─── Cool 5-color palette (Nature/Science style) ─────
sys.path.insert(0, os.path.join(OUTDIR, "paper_polish", "scripts"))
from lib.aesthetic import PALETTE, apply_paper_style
apply_paper_style(base_size=13)
plt.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 13,
    "axes.titlesize": 13.5,
    "legend.fontsize": 11,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# ── Collect data ──

# Micro-Transformer values from paper Table 2 (single seed, LR-swept best)
# (Phase 1 d=32, Phase 2 d=64 from exact_fisher_v3_*_results.json)
micro_data = {
    "d=32": {"adamw": 4.141, "kfac": 4.156, "gap": 0.015},
    "d=64": {"adamw": 4.087, "kfac": 4.157, "gap": 0.070},
}

# GPT-2 multi-seed multi-LR (laptop)
def best_per_optimizer(filter_substr=""):
    runs = []
    for path in sorted(glob.glob(os.path.join(OUTDIR, "train_sweep_results", "*.json"))):
        if filter_substr and filter_substr not in os.path.basename(path):
            continue
        if not filter_substr and "_distilgpt2" in os.path.basename(path):
            continue
        if not filter_substr and "_tinystories" in os.path.basename(path):
            # GPT-2 / WikiText-2 panel only — TinyStories is a different
            # corpus with a different loss scale (mean ~1.9 vs ~3.5).
            # Mixing inflates std massively and breaks the bar chart.
            continue
        if "_steps200" in os.path.basename(path):
            continue
        if "_bs" in os.path.basename(path):
            # Skip batch-size-sweep runs (they reuse legacy lrs); these
            # are aggregated separately by fig_batch_size_gap.
            continue
        with open(path) as f:
            r = json.load(f)
        # Some auxiliary JSONs may lack "optimizer"/"val_min" — skip them
        if "optimizer" not in r or "lr" not in r or "val_min" not in r:
            continue
        runs.append(r)
    grouped = defaultdict(list)
    for r in runs:
        grouped[(r["optimizer"], r["lr"])].append(r["val_min"])
    by_opt = {}
    for (opt, lr), vs in grouped.items():
        if len(vs) >= 3:
            mean = float(np.mean(vs))
            std = float(np.std(vs, ddof=1))
            if opt not in by_opt or mean < by_opt[opt][1]:
                by_opt[opt] = (lr, mean, std, len(vs))
    return by_opt

gpt2_best = best_per_optimizer("")  # gpt2 (default)
distilgpt2_best = best_per_optimizer("_distilgpt2")

print("GPT-2 best:", gpt2_best)
print("DistilGPT-2 best:", distilgpt2_best)

# ── Build figure ──

fig, ax = plt.subplots(figsize=(7.0, 5.0))

scales = [
    ("Micro\n($d{=}32$, 22K)\nMarkov-2\nfrom scratch", "d=32 micro", "Pre-training"),
    ("Micro\n($d{=}64$, 77K)\nMarkov-2\nfrom scratch", "d=64 micro", "Pre-training"),
    ("DistilGPT-2\n(82M)\nWikiText-2\nfinetune", "DistilGPT-2", "Finetune"),
    ("GPT-2\n(124M)\nWikiText-2\nfinetune", "GPT-2", "Finetune"),
]

adamw_vals = [micro_data["d=32"]["adamw"], micro_data["d=64"]["adamw"]]
kfac_vals = [micro_data["d=32"]["kfac"], micro_data["d=64"]["kfac"]]
adamw_stds = [0, 0]  # single seed
kfac_stds = [0, 0]

# Add DistilGPT-2
if "adamw" in distilgpt2_best and "kfac" in distilgpt2_best:
    adamw_vals.append(distilgpt2_best["adamw"][1])
    adamw_stds.append(distilgpt2_best["adamw"][2])
    kfac_vals.append(distilgpt2_best["kfac"][1])
    kfac_stds.append(distilgpt2_best["kfac"][2])

# Add GPT-2
if "adamw" in gpt2_best and "kfac" in gpt2_best:
    adamw_vals.append(gpt2_best["adamw"][1])
    adamw_stds.append(gpt2_best["adamw"][2])
    kfac_vals.append(gpt2_best["kfac"][1])
    kfac_stds.append(gpt2_best["kfac"][2])

# Different y-scale per group (pretraining vs finetune are different scales)
# Plot as grouped bars but normalize: report GAP not absolute
gaps = [k - a for k, a in zip(kfac_vals, adamw_vals)]
gap_stds = [np.sqrt(ks**2 + as_**2) for ks, as_ in zip(kfac_stds, adamw_stds)]

x = np.arange(len(scales))
colors = [PALETTE["adamw"] if "Pre-training" in s[2] else PALETTE["kfac"] for s in scales]
bars = ax.bar(x, gaps, yerr=gap_stds, color=colors, alpha=0.85,
              capsize=6, error_kw={"linewidth": 1.5},
              edgecolor="black", linewidth=0.5)

# Annotations
for i, (bar, gap) in enumerate(zip(bars, gaps)):
    n_seeds = "n=1" if i < 2 else "n=3"
    ax.text(bar.get_x() + bar.get_width()/2, gap + (gap_stds[i] or 0.005) + 0.003,
            f"{gap:.3f}\n({n_seeds})",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold")

ax.axhline(0, color="black", linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels([s[0] for s in scales], fontsize=9.5)
ax.set_ylabel("K-FAC $-$ AdamW gap (nats)", fontsize=12.5)
ax.set_title("AdamW outperforms K-FAC at every scale tested",
             fontsize=13)
ax.set_ylim([0, max(gaps) * 1.35])

# Legend
import matplotlib.patches as mpatches
legend_handles = [
    mpatches.Patch(color=PALETTE["adamw"], label="Pre-training (micro)"),
    mpatches.Patch(color=PALETTE["kfac"], label="Finetuning (LM)"),
]
ax.legend(handles=legend_handles, loc="upper left")

out = os.path.join(FIGDIR, "fig_scale_consistency.pdf")
fig.savefig(out, bbox_inches="tight", pad_inches=0.10)
fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight", pad_inches=0.10)
print(f"Saved {out}")
plt.close(fig)
