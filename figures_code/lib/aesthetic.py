"""Shared aesthetic / publication-style module for paper figures.

Goal: one import, every figure looks like it belongs in the same NeurIPS
paper. Data values are NEVER touched by this module; it only sets
matplotlib rcParams, exposes a curated palette, and provides a few helper
functions for storytelling annotations.

Usage
-----
    from paper_polish.scripts.lib.aesthetic import (
        apply_paper_style, PALETTE, add_callout, place_legend, save_figure
    )

    apply_paper_style()           # at top of script, after `import matplotlib`
    fig, ax = plt.subplots(...)
    ax.plot(x, y, color=PALETTE['adamw'])
    add_callout(ax, x=64, y=-0.093, text="permanent loss: 0.093 nats",
                dx=80, dy=-30, color=PALETTE['accent'])
    save_figure(fig, "fig_name", out_dir)

Design rules
------------
1. Palette is small (8 named colors) so every figure uses the SAME meaning
   for the SAME color. AdamW is always navy. K-FAC is always crimson.
   Reviewers internalize this in 2 figures.
2. Two type weights only: regular + medium. No bold body text inside axes.
   Bold reserved for figure title and callout numbers.
3. Spines: bottom + left only. Cleanliness > decoration.
4. Gridlines: 0.3 alpha. Visible but quiet.
5. Marker style: filled with white edge — pops on any background.
"""

from __future__ import annotations

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D


# ─── Curated palette: cool 5-color + 1 warm accent for callouts ──────
# Inspired by Nature/Science journal-style palettes (sage / sky / teal / blue / slate).
PALETTE = {
    # Primary roles — AdamW vs K-FAC story
    'adamw':      '#43A5CA',  # medium blue — protagonist (most saturated)
    'kfac':       '#7DC6AB',  # teal-green — antagonist (cool but distinct)
    # Supporting cast
    'soap':       '#ABD6E6',  # light sky blue — same family as AdamW, lighter
    'dap':        '#B9DABB',  # light sage — failed/control variant
    'fadam':      '#B9DABB',  # alias — failed optimizer
    # Reference / baseline / falsified curve
    'reference':  '#58879B',  # dark slate — neutral but visible
    # Callout / highlight — only warm color, used SPARINGLY (callouts only)
    'accent':     '#D97706',  # warm amber — for callout arrows + box edges
    'highlight':  '#FCD34D',  # soft yellow — region shading (rare)
    # Quantum (when classical/quantum mix in same fig)
    'quantum':    '#7DC6AB',  # use teal (matches K-FAC — quantum is "cool")
    # Neutrals
    'ink':        '#1E293B',  # near-black for text
    'muted':      '#64748B',  # slate grey for captions/subtitles
    'paper_bg':   '#FFFFFF',  # plain white — most journal-friendly
    'soft_bg':    '#FBF8F3',  # cream — for figures wanting warmth
    # Aliases for common usage
    'fit':        '#7DC6AB',  # main fit line — uses K-FAC color (it's a K-FAC story)
    'fit_red':    '#7DC6AB',  # back-compat alias
    'fit_blue':   '#43A5CA',  # back-compat alias
}


# Layered orderings for multi-line plots (use in iteration order)
SEQUENCE_PRIMARY = [
    PALETTE['adamw'], PALETTE['kfac'], PALETTE['soap'],
    PALETTE['accent'], PALETTE['quantum'], PALETTE['fadam'],
]


def apply_paper_style(font_family: str = "DejaVu Sans",
                      base_size: float = 11,
                      bg: str = "paper_bg") -> None:
    """Apply uniform publication style. Call once at top of figure script.

    Args
    ----
    font_family : sans-serif font. DejaVu Sans is matplotlib-bundled and
        looks clean. Use 'Source Sans Pro' or 'Inter' if installed.
    base_size : body font size in points. NeurIPS captions render at ~9pt
        in print, so 11pt source → 9pt print is fine.
    bg : 'paper_bg' (white) or 'soft_bg' (cream). White is safest for
        journal submission.
    """
    bg_color = PALETTE.get(bg, PALETTE['paper_bg'])
    plt.rcParams.update({
        # Fonts
        'font.family':      font_family,
        'font.size':        base_size,
        'axes.titlesize':   base_size + 2,
        'axes.labelsize':   base_size,
        'xtick.labelsize':  base_size - 1,
        'ytick.labelsize':  base_size - 1,
        'legend.fontsize':  base_size - 1.5,
        # Backgrounds
        'figure.facecolor': bg_color,
        'axes.facecolor':   bg_color,
        # Spines: keep bottom + left only — Tufte-style
        'axes.spines.top':   False,
        'axes.spines.right': False,
        'axes.linewidth':    0.8,
        'axes.edgecolor':    PALETTE['ink'],
        'axes.labelcolor':   PALETTE['ink'],
        'axes.titlecolor':   PALETTE['ink'],
        'xtick.color':       PALETTE['ink'],
        'ytick.color':       PALETTE['ink'],
        # Ticks: short, outward, low-contrast minors
        'xtick.direction':   'out',
        'ytick.direction':   'out',
        'xtick.major.size':  4,
        'ytick.major.size':  4,
        'xtick.minor.size':  2,
        'ytick.minor.size':  2,
        'xtick.major.width': 0.7,
        'ytick.major.width': 0.7,
        # Grid: quiet, off by default; enable per-ax with ax.grid(True, alpha=0.3)
        'grid.linewidth':    0.4,
        'grid.alpha':        0.3,
        'grid.color':        PALETTE['muted'],
        'axes.grid':         False,
        # Legend: clean, frameless by default
        'legend.frameon':       True,
        'legend.framealpha':    0.92,
        'legend.edgecolor':     PALETTE['muted'],
        'legend.borderpad':     0.5,
        'legend.handlelength':  1.6,
        'legend.handletextpad': 0.6,
        # Lines + markers
        'lines.linewidth':       1.6,
        'lines.markersize':      6,
        'lines.markeredgewidth': 0.8,
        # Errorbars
        'errorbar.capsize':  3,
        # Save defaults — high-DPI for journal print
        'savefig.dpi':         300,
        'savefig.bbox':        'tight',
        'savefig.facecolor':   bg_color,
        'savefig.edgecolor':   'none',
        # PDF compatibility — ensure embedded fonts
        'pdf.fonttype':  42,   # TrueType, not Type 3 (NeurIPS requires this)
        'ps.fonttype':   42,
    })


def add_callout(ax,
                x: float,
                y: float,
                text: str,
                dx: float = 30,
                dy: float = 30,
                color: str = None,
                fontsize: float = 9.5,
                arrow: bool = True,
                bbox: bool = True,
                weight: str = "medium") -> None:
    """Storytelling annotation: arrow + boxed text pointing to (x, y).

    Use sparingly — at most 1-2 per panel, only on the THE finding the
    figure is supposed to convey. Position dx/dy in DATA units (not axes).

    Args
    ----
    x, y : data point being called out
    text : short label (≤ 6 words)
    dx, dy : offset in points (matplotlib annotation coords)
    color : defaults to PALETTE['accent']
    arrow : if True, draws curved arrow from text to (x, y)
    bbox : if True, wraps text in soft rounded background
    """
    if color is None:
        color = PALETTE['accent']
    arrowprops = None
    if arrow:
        arrowprops = dict(
            arrowstyle="->",
            color=color,
            lw=1.0,
            connectionstyle="arc3,rad=0.18",
            shrinkA=2, shrinkB=4,
        )
    bbox_props = None
    if bbox:
        bbox_props = dict(
            boxstyle="round,pad=0.35,rounding_size=0.4",
            facecolor="white",
            edgecolor=color,
            linewidth=0.7,
            alpha=0.95,
        )
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=fontsize,
        color=color,
        fontweight=weight,
        ha="left" if dx >= 0 else "right",
        va="center",
        arrowprops=arrowprops,
        bbox=bbox_props,
        zorder=20,
    )


def place_legend(ax, loc: str = "best", title: str = None,
                 ncol: int = 1) -> None:
    """Drop a uniform-style legend. Frame is on but quiet."""
    leg = ax.legend(loc=loc, title=title, ncol=ncol)
    if leg is not None:
        leg.get_frame().set_linewidth(0.6)
        if title:
            leg.get_title().set_fontweight("medium")
            leg.get_title().set_fontsize(plt.rcParams['legend.fontsize'])


def shade_region(ax, ymin: float, ymax: float,
                 color: str = None, alpha: float = 0.10,
                 label: str = None) -> None:
    """Faint horizontal shading for a region (e.g. 'permanent gap below c2').

    Always uses zorder=0 so it stays behind data. Use to encode a
    semantic region without adding text on top of curves.
    """
    if color is None:
        color = PALETTE['kfac']
    ax.axhspan(ymin, ymax, color=color, alpha=alpha, zorder=0,
               label=label, linewidth=0)


def star_marker_proxy(label: str, color: str = None,
                      markersize: float = 13) -> Line2D:
    """Return a Line2D for use in ax.legend() to add star data series."""
    if color is None:
        color = PALETTE['adamw']
    return Line2D([0], [0], marker="*", color="w",
                  markerfacecolor=color, markersize=markersize,
                  markeredgecolor="white", markeredgewidth=1.0,
                  label=label)


def save_figure(fig, name: str, out_dir: str,
                formats=("pdf", "png"), dpi_png: int = 200) -> list:
    """Save figure as PDF (vector, paper) + PNG (preview, presentations).

    Returns list of file paths written.
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for fmt in formats:
        path = os.path.join(out_dir, f"{name}.{fmt}")
        kwargs = dict(bbox_inches="tight")
        if fmt == "png":
            kwargs["dpi"] = dpi_png
        fig.savefig(path, **kwargs)
        paths.append(path)
    return paths


# ─── Self-test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import numpy as np
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.linspace(0, 10, 100)
    ax.plot(x, np.sin(x),    color=PALETTE['adamw'], label="AdamW")
    ax.plot(x, np.cos(x),    color=PALETTE['kfac'],  label="K-FAC")
    ax.plot(x, np.sin(x*2)*0.5, color=PALETTE['soap'], label="SOAP")
    add_callout(ax, x=np.pi, y=0,
                text="zero crossing", dx=30, dy=30)
    place_legend(ax, loc="upper right")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title("aesthetic.py self-test")
    out = save_figure(fig, "_aesthetic_selftest",
                      os.path.dirname(os.path.abspath(__file__)))
    plt.close(fig)
    print("self-test ok:", out)
