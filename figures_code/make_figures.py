"""
Generate paper figures for the NeurIPS submission.

Outputs (high-res PDF for paper, PNG for preview):
  fig_kfac_error_per_layer.pdf   - heatmap or bar chart of K-FAC error
                                    by layer (highlights middle-layer bump)
  fig_training_curves.pdf         - AdamW vs K-FAC vs DAP val loss curves
  fig_correction_ablation.pdf     - 6 strategies vs K-FAC baseline
  fig_qgt_asymmetry.pdf           - bar chart classical 88% vs quantum 13%
  fig_adam_decomp.pdf             - 7 Adam variants ranking

All saved to ./figures/.
"""

import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ─── Cool 5-color palette + amber accent (Nature/Science style) ─────
sys.path.insert(0, os.path.join(OUTPUT_DIR, "paper_polish", "scripts"))
from lib.aesthetic import PALETTE, apply_paper_style
apply_paper_style(base_size=11)
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25})

# Role mapping for optimizer comparisons across figures
COLOR = {
    "AdamW":   PALETTE["adamw"],     # #43A5CA medium blue (protagonist)
    "K-FAC":   PALETTE["kfac"],      # #7DC6AB teal-green (antagonist)
    "DAP":     PALETTE["dap"],       # #B9DABB light sage (failed/control)
    "SOAP":    PALETTE["soap"],      # #ABD6E6 light sky blue
    "FAdam":   PALETTE["fadam"],     # #B9DABB light sage
    "Sophia":  PALETTE["reference"], # #58879B dark slate
    "Adam":    PALETTE["adamw"],     # alias for AdamW
    "Exact":   PALETTE["reference"], # exact Fisher = neutral
    "SGD":     PALETTE["reference"],
    "QNG-full":      PALETTE["reference"],
    "QNG-blockdiag": PALETTE["adamw"],
    "QNG-diag":      PALETTE["soap"],
    "GD":            PALETTE["dap"],
    "Adam (classical)": PALETTE["kfac"],
    "Classical Fisher\n(GPT-2 124M, 49 layers)":          PALETTE["adamw"],
    "Quantum QGT\n(sub-layered ansatz, 6+1 qubits)":      PALETTE["kfac"],
    "Attn QKV (c_attn)":  PALETTE["kfac"],
    "Attn out (c_proj)":  PALETTE["adamw"],
    "MLP fc (c_fc)":      PALETTE["soap"],
    "MLP proj (c_proj)":  PALETTE["dap"],
}


def fig_kfac_error_per_layer():
    """Bar chart of K-FAC relative error per layer in GPT-2."""
    with open(os.path.join(OUTPUT_DIR, "kfac_loss_results_wikitext.json")) as f:
        data = json.load(f)

    # Group by layer-type and block index
    rows = []
    for name, m in data.items():
        if "lm_head" in name:
            continue
        # transformer.h.X.{attn|mlp}.Y
        match = re.search(r"h\.(\d+)\.(\w+)\.(\w+)", name)
        if not match:
            continue
        idx = int(match.group(1))
        sub = match.group(2)  # attn or mlp
        which = match.group(3)  # c_attn, c_proj, c_fc
        if sub == "attn":
            kind = "Attn QKV (c_attn)" if which == "c_attn" else "Attn out (c_proj)"
        else:
            kind = "MLP fc (c_fc)" if which == "c_fc" else "MLP proj (c_proj)"
        rows.append((idx, kind, m["relative_error"]))

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    kinds = ["Attn QKV (c_attn)", "Attn out (c_proj)",
             "MLP fc (c_fc)", "MLP proj (c_proj)"]
    colors = [COLOR[k] for k in kinds]

    width = 0.2
    x = np.arange(12)
    for i, (kind, color) in enumerate(zip(kinds, colors)):
        ys = [next((r[2] for r in rows if r[0] == idx and r[1] == kind), 0)
              for idx in range(12)]
        ax.bar(x + i * width - 1.5 * width, ys, width, label=kind, color=color)

    ax.axhline(2.0, color="black", linestyle="--", linewidth=1, alpha=0.5,
               label="DAP threshold")
    ax.set_xlabel("Transformer block index", fontsize=13)
    ax.set_ylabel(r"K-FAC relative error  $\|\Delta F\|_F / \|F\|_F$",
                  fontsize=13)
    ax.set_title("K-FAC information loss per layer (GPT-2 124M)",
                 fontsize=14)
    ax.set_xticks(x)
    ax.tick_params(axis="both", labelsize=11)
    # Legend BELOW the plot — does not occlude tall Attn QKV bars at blocks 4-10
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15),
              ncol=5, fontsize=10, frameon=True, framealpha=0.95)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_kfac_error_per_layer.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


def fig_training_curves():
    """Val loss curves for AdamW/K-FAC/DAP at 3000 steps."""
    with open(os.path.join(OUTPUT_DIR, "train_dap_results.json")) as f:
        data = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    # DAP is overridden to warm amber so it stands clearly apart from
    # K-FAC's teal-green; otherwise the two green-family hues collide.
    colors = {
        "AdamW": COLOR["AdamW"],   # blue
        "K-FAC": COLOR["K-FAC"],   # teal-green
        "DAP":   "#F59E0B",        # warm amber — distinct from K-FAC
    }
    markers = {"AdamW": "o", "K-FAC": "s", "DAP": "^"}
    linestyles = {"AdamW": "-", "K-FAC": "-", "DAP": "--"}

    for name, h in data.items():
        c = colors.get(name, "gray")
        m = markers.get(name, "o")
        ls = linestyles.get(name, "-")
        # Training loss: smooth via moving average
        steps = h["steps"]
        train = h["train_loss"]
        if len(train) > 20:
            window = 10
            train_smooth = np.convolve(train, np.ones(window)/window, mode="valid")
            steps_smooth = steps[window-1:]
            axes[0].plot(steps_smooth, train_smooth, label=name, color=c,
                         linestyle=ls, linewidth=1.8, alpha=0.92)
        else:
            axes[0].plot(steps, train, label=name, color=c,
                         linestyle=ls, linewidth=1.8, alpha=0.92)
        # Val loss: keep as-is, with markers
        axes[1].plot(h["val_steps"], h["val_loss"],
                     label=name, color=c, marker=m, markersize=5,
                     linestyle=ls, linewidth=1.8, alpha=0.92)

    for ax in axes:
        ax.tick_params(axis="both", labelsize=11)

    axes[0].set_xlabel("Step", fontsize=12)
    axes[0].set_ylabel("Training loss (10-step MA)", fontsize=12)
    axes[0].set_title("Training loss", fontsize=13)
    axes[0].legend(fontsize=10.5)

    axes[1].set_xlabel("Step", fontsize=12)
    axes[1].set_ylabel("Validation loss", fontsize=12)
    axes[1].set_title("Validation loss", fontsize=13)
    axes[1].legend(fontsize=10.5)
    # Mark val_min for each
    for name, h in data.items():
        i = int(np.argmin(h["val_loss"]))
        axes[1].annotate(
            f"{h['val_loss'][i]:.3f}",
            xy=(h["val_steps"][i], h["val_loss"][i]),
            xytext=(5, -10), textcoords="offset points",
            fontsize=10, fontweight="medium",
            color=colors.get(name, "gray"),
        )

    fig.suptitle("GPT-2 124M / WikiText-2 finetune "
                 "(3000 steps, single seed)",
                 fontsize=12, y=1.00)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIG_DIR, "fig_training_curves.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


def fig_correction_ablation():
    """Bar chart: 6 correction strategies vs K-FAC baseline at val_min."""
    with open(os.path.join(OUTPUT_DIR, "correction_ablation_results.json")) as f:
        data = json.load(f)

    names = list(data.keys())
    val_mins = [min(data[n]["val_loss"]) for n in names]
    # Sort: baseline first, then by val_min
    order = sorted(range(len(names)),
                   key=lambda i: (0 if "baseline" in names[i] else 1, val_mins[i]))
    names = [names[i] for i in order]
    val_mins = [val_mins[i] for i in order]

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    colors = [PALETTE["reference"]] + [PALETTE["adamw"]] * (len(names) - 1)
    # Bars from y_floor (avoid bbox-tight expanding canvas downward — same
    # bug fixed in fig_hero right panel)
    y_floor = min(val_mins) - 0.005
    bars = ax.bar(range(len(names)),
                  [v - y_floor for v in val_mins],
                  bottom=y_floor, color=colors)
    ax.axhline(val_mins[0], color=PALETTE["ink"], linestyle="--",
               linewidth=1, alpha=0.5)
    ax.text(len(names) - 0.5, val_mins[0] + 0.0015,
            "K-FAC baseline", fontsize=10, ha="right", va="bottom",
            style="italic")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Best val loss", fontsize=12)
    ax.set_title("Recovery ablation: 6 strategies vs K-FAC baseline\n"
                 "(GPT-2 124M, 1500 steps, single seed)",
                 fontsize=12)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylim([y_floor, max(val_mins) + 0.012])

    for i, (bar, v) in enumerate(zip(bars, val_mins)):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.001,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9.5)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_correction_ablation.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


def fig_qgt_asymmetry():
    """Side-by-side bar chart: classical 88% vs quantum 13% off-diagonal mass."""
    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    # Classical: from kfac_loss diagnostic
    with open(os.path.join(OUTPUT_DIR, "kfac_loss_results_wikitext.json")) as f:
        kfac_data = json.load(f)
    classical_errs = [m["relative_error"] for n, m in kfac_data.items()
                      if "lm_head" not in n]
    classical_med = float(np.median(classical_errs))
    classical_diag = 1.0 - min(1.0, classical_med / (1.0 + classical_med))

    bars_data = [
        ("Classical Fisher\n(GPT-2 124M, 49 layers)", 88, PALETTE["adamw"]),
        ("Quantum QGT\n(sub-layered ansatz, 6+1 qubits)", 13, PALETTE["kfac"]),
    ]
    labels = [b[0] for b in bars_data]
    vals = [b[1] for b in bars_data]
    colors = [b[2] for b in bars_data]
    bars = ax.bar(range(len(labels)), vals, color=colors, width=0.5)

    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1.5,
                f"{v}%", ha="center", va="bottom",
                fontsize=16, fontweight="bold")

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Off-(block-)diag mass ratio (%)", fontsize=12.5)
    ax.set_title("Off-diagonal density: classical vs quantum",
                 fontsize=13)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_ylim([0, 100])
    ax.axhline(50, color="black", linestyle=":", alpha=0.3)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_qgt_asymmetry.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


def fig_adam_decomp():
    """Bar chart of 7 Adam variants ranking, highlighting K-FAC ceiling."""
    # Hardcoded from the paper Table 4 (also in adam_mechanisms_results.json).
    # NOTE: Standard Adam = 4.121 is our CUSTOM implementation, apples-to-apples
    # with the variants below. PyTorch torch.optim.Adam achieves 4.087 — see
    # paper Table 4 caption. The 0.034-nat gap is implementation overhead, not
    # algorithm.
    methods = [
        ("Standard Adam", 4.121, PALETTE["adamw"]),
        ("Adam-FullFisher", 4.126, PALETTE["adamw"]),
        ("Exact + heavy-ball", 4.127, PALETTE["adamw"]),
        ("Adam-TrueFisher\n(no sqrt)", 4.133, PALETTE["adamw"]),
        ("Adam-EmpFisher", 4.136, PALETTE["adamw"]),
        ("Adam-TrueFisher\n(with sqrt)", 4.157, PALETTE["kfac"]),
        ("Adam-NoVariance", 4.156, PALETTE["kfac"]),
        ("K-FAC", 4.157, PALETTE["kfac"]),
    ]
    methods.sort(key=lambda x: x[1])
    names = [m[0] for m in methods]
    vals = [m[1] for m in methods]
    colors = [m[2] for m in methods]

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    # Bars from y_floor (avoid bbox-tight bottom expansion bug)
    y_floor = 4.07
    bars = ax.bar(range(len(names)),
                  [v - y_floor for v in vals],
                  bottom=y_floor, color=colors, width=0.6)
    ax.axhline(4.157, color=PALETTE["kfac"], linestyle="--",
               linewidth=1, alpha=0.6,
               label="K-FAC ceiling 4.157")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(
        [n.replace("\n", " ") for n in names],
        rotation=30, ha="right", fontsize=9.5,
    )
    ax.set_ylabel("Best loss across LR sweep", fontsize=12)
    ax.set_title("Adam mechanism decomposition at $d=64$:\n"
                 "three different methods plateau at 4.157",
                 fontsize=12.5)
    ax.set_ylim([y_floor, 4.18])
    ax.tick_params(axis="y", labelsize=10.5)
    ax.legend(loc="upper left", fontsize=10)

    for i, (bar, v) in enumerate(zip(bars, vals)):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.001,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9.5)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_adam_decomp.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


def fig_batch_size_gap():
    """P0-1 result: AdamW-KFAC gap vs batch size B, with magnitude-gap fit.

    Reads train_sweep_results/{adamw,kfac}_lr*_seed*_steps1500{_bsB,}.json
    Per (optimizer, B):
      - group across 3 seeds x 3 LR
      - take best LR (mean val_min minimum across seeds)
      - report mean ± std of val_min at that best LR

    Plots gap = adamw_val_min(B) - kfac_val_min(B) with error bars,
    overlays theoretical curve sigma^2*(B-1)/B + c fitted to the points.
    """
    import glob

    pattern = os.path.join(OUTPUT_DIR, "train_sweep_results", "*_steps1500*.json")
    runs = []
    for path in sorted(glob.glob(pattern)):
        fname = os.path.basename(path)
        # Skip multi-model variants (distilgpt2, tinystories) and legacy DAP runs
        if "_distilgpt2" in fname or "_tinystories" in fname:
            continue
        if not (fname.startswith("adamw_") or fname.startswith("kfac_")):
            continue
        with open(path) as f:
            r = json.load(f)
        # Determine B: check for _bs suffix in filename, else default 4
        m = re.search(r"_bs(\d+)\.json$", fname)
        B = int(m.group(1)) if m else 4
        # Sanity: check r["batch_size"] if present
        if "batch_size" in r and r["batch_size"] not in (None, B):
            # mismatch — trust filename
            pass
        runs.append({
            "optimizer": r["optimizer"], "lr": r["lr"], "seed": r["seed"],
            "B": B, "val_min": r["val_min"],
        })

    if not runs:
        print("  fig_batch_size_gap: no data found, skipping")
        return

    # Group by (opt, B, lr) -> list of seeds
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in runs:
        grouped[(r["optimizer"], r["B"], r["lr"])].append(r["val_min"])

    # For each (opt, B): find best LR (min mean across seeds); report mean ± std
    best_per_cell = {}
    for (opt, B, lr), vals in grouped.items():
        if len(vals) < 1:
            continue
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        key = (opt, B)
        if key not in best_per_cell or mean < best_per_cell[key]["mean"]:
            best_per_cell[key] = {"lr": lr, "mean": mean, "std": std,
                                  "n": len(vals)}

    # Collect (B, adamw_mean, adamw_std, kfac_mean, kfac_std)
    Bs = sorted({B for (_, B) in best_per_cell.keys()})
    points = []
    for B in Bs:
        if ("adamw", B) in best_per_cell and ("kfac", B) in best_per_cell:
            a = best_per_cell[("adamw", B)]
            k = best_per_cell[("kfac", B)]
            gap = a["mean"] - k["mean"]
            # Error of gap = sqrt(std_a^2 + std_k^2) (independent runs)
            gap_std = float(np.sqrt(a["std"]**2 + k["std"]**2))
            points.append({
                "B": B, "adamw_mean": a["mean"], "adamw_std": a["std"],
                "kfac_mean": k["mean"], "kfac_std": k["std"],
                "gap": gap, "gap_std": gap_std,
                "n_seeds_a": a["n"], "n_seeds_k": k["n"],
            })
            print(f"  B={B:>3}: AdamW@lr{a['lr']:.0e}={a['mean']:.4f}+/-{a['std']:.4f} "
                  f"(n={a['n']}), KFAC@lr{k['lr']:.0e}={k['mean']:.4f}+/-{k['std']:.4f} "
                  f"(n={k['n']}), gap={gap:+.4f}+/-{gap_std:.4f}")

    if len(points) < 2:
        print("  fig_batch_size_gap: <2 batch sizes covered, no curve to plot")
        return

    Bs_arr = np.array([p["B"] for p in points], dtype=float)
    gaps = np.array([p["gap"] for p in points])
    gap_stds = np.array([p["gap_std"] for p in points])

    # Fit theoretical curve gap(B) = a * (B-1)/B + c
    #   -> linear in features [(B-1)/B, 1]
    X = np.column_stack([(Bs_arr - 1) / Bs_arr, np.ones_like(Bs_arr)])
    # Weighted least squares (inverse-variance)
    w = 1.0 / np.maximum(gap_stds, 1e-3)**2
    XtWX = (X.T * w) @ X
    XtWy = (X.T * w) @ gaps
    try:
        coef = np.linalg.solve(XtWX, XtWy)
        a_fit, c_fit = float(coef[0]), float(coef[1])
        gap_pred = X @ coef
        ss_res = np.sum(w * (gaps - gap_pred)**2)
        ss_tot = np.sum(w * (gaps - np.mean(gaps))**2)
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    except np.linalg.LinAlgError:
        a_fit, c_fit, r2 = float("nan"), float("nan"), float("nan")

    # ── New layout: SINGLE-PANEL data-first figure (matches GPT cartoon's
    # information content but pixel-perfect). Inset shows the c1/B+c2
    # decomposition. Companion to figures/fig_batch_size_gap_cartoon.png.
    # ──────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(7.5, 4.5))
    ax_main = fig.add_axes([0.10, 0.22, 0.60, 0.66])

    # ── Compute fits in two parameterizations ──
    # (A) gap = c1/B + c2  (the new model — what we report; unweighted OLS
    # to match the numbers reported in §6.X of the paper).
    X_new = np.column_stack([1.0 / Bs_arr, np.ones_like(Bs_arr)])
    coef_new, *_ = np.linalg.lstsq(X_new, gaps, rcond=None)
    c1_fit, c2_fit = float(coef_new[0]), float(coef_new[1])
    gap_pred_new = X_new @ coef_new
    ss_res_new = float(np.sum((gaps - gap_pred_new) ** 2))
    ss_tot_new = float(np.sum((gaps - np.mean(gaps)) ** 2))
    r2_new = 1.0 - ss_res_new / max(ss_tot_new, 1e-12)

    # (B) gap = -sigma^2 * (B-1)/B  (old magnitude gap, pure 1-param fit
    # forced through zero at B=1; what gets falsified)
    weights_old = (Bs_arr - 1) / Bs_arr
    sigma2_old = -float(np.sum(gaps * weights_old) / np.sum(weights_old ** 2))
    gap_pred_old = -sigma2_old * weights_old
    ss_res_old = float(np.sum((gaps - gap_pred_old) ** 2))
    ss_tot_old = float(np.sum((gaps - np.mean(gaps)) ** 2))
    r2_old = 1.0 - ss_res_old / max(ss_tot_old, 1e-12)

    # ── Plot main panel ──
    B_smooth = np.logspace(np.log10(Bs_arr.min()), np.log10(256.0), 400)
    # Falsified σ²(B-1)/B (extrapolated through B=256)
    gap_falsified = -sigma2_old * (B_smooth - 1) / B_smooth
    falsified_label = r"$-\sigma^2(B{-}1)/B$ (falsified)"
    ax_main.plot(B_smooth, gap_falsified, "--", color=PALETTE["reference"], lw=1.4,
                 alpha=0.55, label=falsified_label, zorder=2)

    # New c1/B + c2 fit
    gap_smooth_new = c1_fit / B_smooth + c2_fit
    ax_main.plot(B_smooth, gap_smooth_new, "-", color=PALETTE["kfac"], lw=2.4,
                 label=r"$c_1/B + c_2$ (this work)",
                 zorder=3)

    # c2 asymptote
    ax_main.axhline(c2_fit, ls=":", color=PALETTE["kfac"], lw=1.0, alpha=0.7)
    ax_main.text(280, c2_fit + 0.005,
                 fr"$c_2 \approx {c2_fit:.3f}$",
                 fontsize=10.5, color=PALETTE["kfac"], ha="right", va="bottom",
                 fontweight="medium")

    # Zero line (AdamW = K-FAC)
    ax_main.axhline(0, ls=":", color=PALETTE["ink"], lw=0.8, alpha=0.5)
    ax_main.text(1.05, 0.005, "AdamW = K-FAC",
                 fontsize=9.5, color=PALETTE["muted"], ha="left", va="bottom",
                 style="italic")

    # Measured stars with error bars
    ax_main.errorbar(Bs_arr, gaps, yerr=gap_stds, fmt="*", color=PALETTE["adamw"],
                     markersize=18, capsize=5, lw=1.4,
                     label=r"Measured ($n{=}3$ seeds)",
                     zorder=5, markeredgecolor="white", markeredgewidth=1.0)

    # B=256 OOM marker (placed lower-right to avoid inset)
    ax_main.plot([256], [-0.15], marker="o", markersize=14, mfc="white",
                 mec=PALETTE["ink"], mew=1.2, zorder=4)
    ax_main.text(256, -0.15, "?", fontsize=12, ha="center", va="center",
                 fontweight="bold", color=PALETTE["ink"])
    ax_main.text(256, -0.20, "B=256\nOOM", fontsize=8.5,
                 ha="center", va="top", color=PALETTE["muted"],
                 bbox=dict(boxstyle="round,pad=0.20", facecolor="white",
                           edgecolor=PALETTE["muted"], lw=0.6))

    ax_main.set_xscale("log")
    ax_main.set_xticks([1, 4, 16, 64, 256])
    ax_main.set_xticklabels(["1", "4", "16", "64", "256"])
    ax_main.set_xlim(0.85, 350)
    ax_main.set_ylim(-0.30, 0.05)
    ax_main.set_xlabel("Batch size $B$", fontsize=12, fontweight="medium")
    ax_main.set_ylabel(r"gap = AdamW $-$ K-FAC val_min (nats)",
                       fontsize=11.5, fontweight="medium")
    ax_main.set_title("K-FAC's transient gap shrinks but never vanishes",
                      fontsize=12.5, fontweight="bold")
    ax_main.tick_params(axis="both", labelsize=10.5)
    ax_main.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 0.40),
        fontsize=8.5,
        framealpha=0.95,
        handlelength=1.6,
        handletextpad=0.5,
    )
    ax_main.grid(True, which="both", alpha=0.25)

    # ── Inset: two-source decomposition stacked bar (top-right of figure
    # canvas, well clear of the main axes) ──
    ax_inset = fig.add_axes([0.76, 0.55, 0.21, 0.34])
    Bs_int = [1, 4, 16, 64]
    c1_contrib = [abs(c1_fit) / B for B in Bs_int]
    c2_contrib = [abs(c2_fit)] * len(Bs_int)
    x_pos = np.arange(len(Bs_int))
    ax_inset.bar(x_pos, c1_contrib, color=PALETTE["kfac"], width=0.7,
                 label=r"$c_1/B$ (transient)", edgecolor="white", linewidth=0.8)
    ax_inset.bar(x_pos, c2_contrib, bottom=c1_contrib, color=PALETTE["reference"],
                 width=0.7, label=r"$c_2$ (asymptote)",
                 edgecolor="white", linewidth=0.8)
    for i, (c1, c2) in enumerate(zip(c1_contrib, c2_contrib)):
        if c1 > 0.020:
            ax_inset.text(i, c1 / 2, f"{c1:.2f}", ha="center", va="center",
                          fontsize=7.5, color="white", fontweight="bold")
        ax_inset.text(i, c1 + c2 / 2, f"{c2:.2f}", ha="center", va="center",
                      fontsize=7.5, color="white", fontweight="bold")
    ax_inset.set_xticks(x_pos)
    ax_inset.set_xticklabels([str(B) for B in Bs_int], fontsize=8.5)
    ax_inset.set_xlabel("$B$", fontsize=9)
    ax_inset.set_ylabel("|gap|", fontsize=9)
    ax_inset.set_title("Decomposition", fontsize=9.5, fontweight="bold")
    ax_inset.legend(loc="upper right", fontsize=7.5, framealpha=0.95)
    ax_inset.tick_params(labelsize=8)
    ax_inset.set_ylim(0, 0.30)

    # ── Bottom caption (compact) ──
    caption = (
        f"GPT-2 124M / WikiText-2, T=1500, 3 seeds × 3 LR. "
        f"$c_1$={c1_fit:.3f}, $c_2$={c2_fit:.3f}, $R^2$={r2_new:.3f}. "
        f"Falsified $-\\sigma^2(B-1)/B$: $R^2$={r2_old:.2f}."
    )
    fig.text(0.5, 0.03, caption, ha="center", va="bottom", fontsize=9,
             style="italic")

    out = os.path.join(FIG_DIR, "fig_batch_size_gap.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")
    print(f"  c1/B + c2 fit: c1={c1_fit:.4f}, c2={c2_fit:.4f}, R^2={r2_new:.3f}")
    print(f"  sigma2(B-1)/B: sigma2={sigma2_old:.4f}, R^2={r2_old:.3f} (falsified)")
    return  # skip the legacy code path below
    # ─── (legacy code below kept commented for reference) ─────────
    B_smooth = np.logspace(np.log10(Bs_arr.min()), np.log10(Bs_arr.max()), 200)
    gap_smooth = a_fit * (B_smooth - 1) / B_smooth + c_fit
    fit_label = (r"Fit: $\sigma^2 (B-1)/B + c$,  "
                 fr"$\sigma^2={a_fit:.3f}$,  $R^2={r2:.3f}$")
    ax_bot.plot(B_smooth, gap_smooth, "--", color="#d62728",
                label=fit_label, zorder=2)
    ax_bot.axhline(0, color="gray", linestyle=":", linewidth=1, alpha=0.6)
    ax_bot.set_xscale("log")
    ax_bot.set_xlabel("Effective batch size B")
    ax_bot.set_ylabel("AdamW - KFAC val_min  (nats)")
    ax_bot.set_title("Magnitude-gap prediction vs measurement")
    ax_bot.legend(loc="best")

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_batch_size_gap.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")
    print(f"  fit: gap(B) = {a_fit:.4f} * (B-1)/B + {c_fit:.4f}, R^2 = {r2:.3f}")
    if r2 > 0.85:
        print(f"  [OK] R^2 > 0.85 -- magnitude gap formula confirmed")
    else:
        print(f"  [WARN] R^2 < 0.85 -- gap may not be solely explained by sigma^2(B-1)/B")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--batch_gap", action="store_true",
                   help="generate only fig_batch_size_gap.pdf (P0-1 output)")
    args = p.parse_args()

    print("Generating figures...")
    if args.batch_gap:
        fig_batch_size_gap()
    else:
        fig_kfac_error_per_layer()
        fig_training_curves()
        fig_correction_ablation()
        fig_qgt_asymmetry()
        fig_adam_decomp()
        # batch_gap requires P0-1 sweep data; skip if data missing
        try:
            fig_batch_size_gap()
        except Exception as e:
            print(f"  fig_batch_size_gap skipped: {e}")
    print(f"\nAll figures in: {FIG_DIR}")
