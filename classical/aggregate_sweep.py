"""
Aggregate sweep results into mean +/- std tables for the NeurIPS paper.

Reads train_sweep_results/*.json and produces:
  1. summary table (per (optimizer, LR), mean+/-std across seeds)
  2. best-LR-per-optimizer comparison
  3. LaTeX-friendly table
  4. consolidated train_sweep_summary.json

Usage:
  python aggregate_sweep.py
  python aggregate_sweep.py --steps 1500
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(OUTPUT_DIR, "train_sweep_results")


def load_runs(steps_filter=None, batch_size_filter=None,
              include_batch_sweep=False, model_filter=None,
              dataset_filter=None):
    """Load result JSONs.

    By default ignores P0-1 batch-sweep outputs (filename `*_bs{B}.json`)
    so they don't pollute the canonical Table 4 (which assumes B=4). Pass
    include_batch_sweep=True or batch_size_filter=<int> to include them.

    model_filter / dataset_filter: keep only runs matching these (e.g.
    model_filter="gpt2", dataset_filter="wikitext"). Default None = no filter.
    Recommended for --batch_sweep: model="gpt2", dataset="wikitext" so the
    P0-1 magnitude-gap analysis stays apples-to-apples (legacy distilgpt2
    and tinystories runs also have batch_size=4 and would otherwise pollute).
    """
    runs = []
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json"))):
        fname = os.path.basename(path)
        is_batch_sweep = "_bs" in fname
        if is_batch_sweep and not include_batch_sweep and batch_size_filter is None:
            continue
        with open(path) as f:
            r = json.load(f)
        if steps_filter and r.get("total_steps") != steps_filter:
            continue
        if batch_size_filter is not None and r.get("batch_size", 4) != batch_size_filter:
            continue
        if model_filter is not None and r.get("model", "gpt2") != model_filter:
            continue
        if dataset_filter is not None and r.get("dataset", "wikitext") != dataset_filter:
            continue
        runs.append(r)
    return runs


def aggregate_for_batch(B, steps_filter, metric, model="gpt2", dataset="wikitext"):
    """Single-B aggregation: returns dict with per-(opt,lr) summary and best-LR-per-opt.

    Defaults to gpt2/wikitext so the magnitude-gap analysis is apples-to-apples.
    Used by both single-B mode and the multi-B `--batch_sweep` driver.
    """
    runs = load_runs(steps_filter=steps_filter, batch_size_filter=B,
                     include_batch_sweep=True,
                     model_filter=model, dataset_filter=dataset)
    grouped = defaultdict(list)
    for r in runs:
        grouped[(r["optimizer"], r["lr"])].append(r)
    summary = []
    for (opt, lr), group in sorted(grouped.items()):
        vals = [r[metric] for r in group]
        summary.append({
            "optimizer": opt, "lr": lr, "n_seeds": len(group),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)), "max": float(np.max(vals)),
            "raw": vals,
        })
    by_opt = defaultdict(list)
    for s in summary:
        by_opt[s["optimizer"]].append(s)
    best = {opt: min(by_opt[opt], key=lambda x: x["mean"]) for opt in by_opt}
    return {"B": B, "n_runs": len(runs), "summary": summary,
            "best_per_optimizer": best}


def run_batch_sweep_mode(args):
    """Multi-B aggregation: produces wide table (rows = optimizer, cols = B)
    of best-LR mean +/- std, plus the AdamW - K-FAC magnitude gap per B.

    Output:
      - console wide table
      - LaTeX wide table for §6.X (magnitude gap section)
      - train_sweep_batch_summary.json with full per-B breakdown
    """
    Bs = args.batch_sweep_sizes
    print(f"\n{'='*78}\n  Batch-size sweep aggregation (metric: {args.metric})")
    print(f"  Bs = {Bs}, model={args.model!r}, dataset={args.dataset!r}\n{'='*78}")

    per_B = {B: aggregate_for_batch(B, args.steps, args.metric,
                                     model=args.model, dataset=args.dataset)
             for B in Bs}

    # Wide table: rows = (opt), cols = B
    opts = sorted({s["optimizer"] for B in Bs for s in per_B[B]["summary"]})
    print(f"\n  {'Opt':<8}  " + "  ".join(f"B={B:<3}".ljust(22) for B in Bs))
    print(f"  {'-'*78}")
    for opt in opts:
        row = [f"  {opt:<8}"]
        for B in Bs:
            best = per_B[B]["best_per_optimizer"].get(opt)
            if best is None:
                row.append("(no data)".ljust(22))
            else:
                cell = f"{best['mean']:.4f}+/-{best['std']:.4f} (lr={best['lr']:.0e},n={best['n_seeds']})"
                row.append(cell.ljust(22))
        print("  ".join(row))

    # AdamW - K-FAC gap per B (for §6.X magnitude-gap test)
    if "adamw" in opts and "kfac" in opts:
        print(f"\n  {'='*78}\n  AdamW - K-FAC magnitude gap per B (negative = AdamW better)\n  {'-'*78}")
        gaps = []
        for B in Bs:
            a = per_B[B]["best_per_optimizer"].get("adamw")
            k = per_B[B]["best_per_optimizer"].get("kfac")
            if a and k:
                gap = a["mean"] - k["mean"]
                # Std-of-difference: sqrt(s_a^2/n_a + s_k^2/n_k) (independent seeds)
                se_gap = float(np.sqrt(a["std"]**2/max(a["n_seeds"],1) + k["std"]**2/max(k["n_seeds"],1)))
                gaps.append({"B": B, "gap": gap, "se_gap": se_gap,
                             "adamw": a["mean"], "kfac": k["mean"],
                             "n_a": a["n_seeds"], "n_k": k["n_seeds"]})
                sign = "AdamW better" if gap < 0 else "K-FAC better"
                print(f"  B={B:>3}: gap = {gap:+.4f} +/- {se_gap:.4f}   ({sign})")

        # Theoretical fit: gap(B) = -sigma^2 * (B-1) / B   (sigma^2 free param)
        # Solve sigma^2 = -gap(B) * B / (B - 1) for B > 1; report mean & R^2.
        if len(gaps) >= 2:
            xs = np.array([g["B"] for g in gaps if g["B"] > 1])
            ys = np.array([g["gap"] for g in gaps if g["B"] > 1])
            if len(xs) >= 2:
                # Fit y = -sigma^2 * (B-1)/B   →   sigma^2 = -mean(y * B/(B-1))
                weights = (xs - 1) / xs
                sigma2 = float(-np.sum(ys * weights) / np.sum(weights**2))
                y_pred = -sigma2 * weights
                ss_res = float(np.sum((ys - y_pred)**2))
                ss_tot = float(np.sum((ys - np.mean(ys))**2))
                r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
                print(f"\n  Magnitude-gap fit:  sigma^2 = {sigma2:.4f}   R^2 = {r2:.3f}")
                print(f"  (model: gap(B) = -sigma^2 * (B-1)/B; fit excludes B=1)")
                fit = {"sigma2": sigma2, "r2": r2,
                       "model": "gap(B) = -sigma^2 * (B-1)/B"}
            else:
                fit = None
        else:
            fit = None
    else:
        gaps, fit = [], None

    # LaTeX wide table for §6.X
    print(f"\n{'='*78}\n  LaTeX (paste into section_magnitude_gap_draft.tex)\n{'='*78}")
    print("\\begin{tabular}{@{}l" + "c"*len(Bs) + "@{}}")
    print("\\toprule")
    print("Optimizer & " + " & ".join(f"$B={B}$" for B in Bs) + " \\\\")
    print("\\midrule")
    for opt in opts:
        cells = []
        for B in Bs:
            best = per_B[B]["best_per_optimizer"].get(opt)
            cells.append(f"${best['mean']:.3f} \\pm {best['std']:.3f}$" if best else "---")
        print(f"{opt} & " + " & ".join(cells) + " \\\\")
    if "adamw" in opts and "kfac" in opts:
        print("\\midrule")
        gap_cells = []
        for B in Bs:
            g = next((x for x in gaps if x["B"] == B), None)
            gap_cells.append(f"${g['gap']:+.3f}$" if g else "---")
        print("gap (AdamW $-$ K-FAC) & " + " & ".join(gap_cells) + " \\\\")
    print("\\bottomrule\n\\end{tabular}")

    # Save
    out_path = os.path.join(OUTPUT_DIR, "train_sweep_batch_summary.json")
    with open(out_path, "w") as f:
        json.dump({"metric": args.metric, "Bs": Bs,
                   "per_B": {str(B): per_B[B] for B in Bs},
                   "gaps": gaps, "fit": fit}, f, indent=2)
    print(f"\nSaved: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=None,
                   help="Filter to runs with this total_steps")
    p.add_argument("--metric", default="val_min",
                   choices=["val_min", "val_final"])
    p.add_argument("--batch_size", type=int, default=None,
                   help="filter to a specific batch size (e.g. 16 for P0-1 slice)")
    p.add_argument("--include_batch_sweep", action="store_true",
                   help="include P0-1 _bs* files in the aggregation")
    p.add_argument("--batch_sweep", action="store_true",
                   help="multi-B aggregation: produces wide table + LaTeX + "
                        "magnitude-gap fit. See --batch_sweep_sizes.")
    p.add_argument("--batch_sweep_sizes", nargs="+", type=int,
                   default=[1, 4, 16, 64],
                   help="batch sizes to include in --batch_sweep mode "
                        "(default: 1 4 16 64)")
    p.add_argument("--model", default="gpt2",
                   help="filter to this model in --batch_sweep mode "
                        "(default: gpt2; legacy distilgpt2/tinystories runs "
                        "have batch_size=4 and would otherwise pollute B=4)")
    p.add_argument("--dataset", default="wikitext",
                   help="filter to this dataset in --batch_sweep mode "
                        "(default: wikitext)")
    args = p.parse_args()

    if args.batch_sweep:
        run_batch_sweep_mode(args)
        return

    runs = load_runs(steps_filter=args.steps,
                     batch_size_filter=args.batch_size,
                     include_batch_sweep=args.include_batch_sweep)
    if not runs:
        print("No runs found.")
        return
    print(f"Loaded {len(runs)} runs.")

    # Group by (optimizer, lr)
    grouped = defaultdict(list)
    for r in runs:
        key = (r["optimizer"], r["lr"])
        grouped[key].append(r)

    # Build summary table
    summary = []
    for (opt, lr), group in sorted(grouped.items()):
        vals = [r[args.metric] for r in group]
        summary.append({
            "optimizer": opt,
            "lr": lr,
            "n_seeds": len(group),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "raw": vals,
        })

    # Print human-readable table
    print(f"\n{'='*78}")
    print(f"  Multi-seed sweep summary  (metric: {args.metric})")
    print(f"{'='*78}")
    print(f"  {'Optimizer':<10}  {'LR':>10}  {'N':>3}  {'Mean':>8}  {'Std':>8}  {'Min':>8}  {'Max':>8}")
    print(f"  {'-'*78}")
    for s in summary:
        print(f"  {s['optimizer']:<10}  {s['lr']:>10.0e}  {s['n_seeds']:>3}  "
              f"{s['mean']:>8.4f}  {s['std']:>8.4f}  {s['min']:>8.4f}  {s['max']:>8.4f}")

    # Best LR per optimizer
    print(f"\n{'='*78}")
    print(f"  Best LR per optimizer (by mean {args.metric})")
    print(f"{'='*78}")
    by_opt = defaultdict(list)
    for s in summary:
        by_opt[s["optimizer"]].append(s)
    for opt in sorted(by_opt.keys()):
        group = sorted(by_opt[opt], key=lambda x: x["mean"])
        best = group[0]
        print(f"  {opt:<10}  best_lr={best['lr']:.0e}  "
              f"{best['mean']:.4f} +/- {best['std']:.4f}  (n={best['n_seeds']})")

    # LaTeX table
    print(f"\n{'='*78}")
    print(f"  LaTeX table (per (opt, LR) row)")
    print(f"{'='*78}")
    print("\\begin{tabular}{@{}llccc@{}}")
    print("\\toprule")
    print("Optimizer & LR & N seeds & Mean $\\pm$ Std (val\\_min) & Best of seeds \\\\")
    print("\\midrule")
    for s in summary:
        print(f"{s['optimizer']} & ${s['lr']:.0e}$ & {s['n_seeds']} & "
              f"${s['mean']:.4f} \\pm {s['std']:.4f}$ & {s['min']:.4f} \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")

    # Save consolidated summary
    out = {
        "metric": args.metric,
        "n_runs": len(runs),
        "summary": summary,
        "best_per_optimizer": {
            opt: min(by_opt[opt], key=lambda x: x["mean"])
            for opt in by_opt
        },
    }
    out_path = os.path.join(OUTPUT_DIR, "train_sweep_summary.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
