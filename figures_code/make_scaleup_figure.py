"""Make the quantum scale-up trend figure for the paper."""
import json, os, sys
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
    "axes.grid": True,
    "grid.alpha": 0.3,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10.5,
})

# Combine 6q (from v3 results) and 8q + 10q (from new scale-up runs)
# 6 qubits: from quantum_optimization_study_v3 — values from paper §4.1
qubits = [6, 8, 10]
n_params = [36, 48, 60]
# Off-block-diagonal mass = ||F_full - F_block|| / ||F_full||
off_block_pct = [13.3, 13.6, 13.8]
# Within-block off-diagonal mass = ||F_block - F_diag|| / ||F_full||
within_block_pct = [3.2, 4.4, 5.6]
# Computational cost (seconds for full QGT averaged over 4 contexts at random init,
# from diagnostic mode so all three points are apples-to-apples).
# All three from quantum_scaleup_diagnostic_n{6,8,10}.json
t_full = [19.8, 183.5, 384.4]
t_block = [0.36, 1.42, 5.18]

fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))

# Left: off-block and within-block trends
ax = axes[0]
ax.plot(qubits, off_block_pct, "o-", color=PALETTE["adamw"], linewidth=2,
        markersize=8, label=r"$\|G_{\rm full} - G_{\rm block}\|_F / \|G_{\rm full}\|_F$")
ax.plot(qubits, within_block_pct, "s--", color=PALETTE["kfac"], linewidth=2,
        markersize=8, label=r"$\|G_{\rm block} - G_{\rm diag}\|_F / \|G_{\rm full}\|_F$")
ax.fill_between(qubits, off_block_pct, alpha=0.1, color=PALETTE["adamw"])
for q, v in zip(qubits, off_block_pct):
    ax.annotate(f"{v}%", xy=(q, v), xytext=(0, 8),
                textcoords="offset points", ha="center", fontsize=9,
                color=PALETTE["adamw"])
for q, v in zip(qubits, within_block_pct):
    ax.annotate(f"{v}%", xy=(q, v), xytext=(0, 8),
                textcoords="offset points", ha="center", fontsize=9,
                color=PALETTE["kfac"])
ax.set_xlabel("Number of qubits $n$")
ax.set_ylabel("Off-(block-)diag QGT mass (%)")
ax.set_title("Off-diag density vs scale\n(sub-layered ansatz, 2 layers)")
ax.set_xticks(qubits)
ax.set_ylim([0, 22])
ax.legend(loc="upper center", ncol=1, framealpha=0.92, borderpad=0.4,
          handlelength=1.6, handletextpad=0.4)

# Right: cost scaling
ax = axes[1]
ax.plot(qubits, t_full, "o-", color=PALETTE["reference"], linewidth=2, markersize=8,
        label="Full QGT")
ax.plot(qubits, t_block, "s-", color=PALETTE["soap"], linewidth=2, markersize=8,
        label="Block-diagonal QGT")
ax.set_yscale("log")
ax.set_xlabel("Number of qubits $n$")
ax.set_ylabel("Cost per QGT (s, log scale)")
ax.set_title("QGT computation cost\n(averaged over 4 contexts)")
ax.set_xticks(qubits)
for q, v in zip(qubits, t_full):
    ax.annotate(f"{v:.0f}s", xy=(q, v), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9,
                color=PALETTE["reference"])
ax.legend(loc="upper left")

fig.tight_layout()
out = os.path.join(FIGDIR, "fig_quantum_scaleup.pdf")
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"Saved {out}")
plt.close(fig)
