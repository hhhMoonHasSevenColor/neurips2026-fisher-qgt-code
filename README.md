# When Off-Diagonals Matter: A Cross-Domain Test of Fisher and QGT

Anonymous code release accompanying the NeurIPS 2026 submission
*"When Off-Diagonals Matter: A Cross-Domain Test of Fisher and QGT"*.

This repository contains the experiment scripts, figure-generation code, and
cached result JSONs needed to reproduce every numerical claim and every figure
in the paper. The classical experiments use PyTorch + HuggingFace; the quantum
experiments use PennyLane.

## Layout

```
.
|-- classical/         Sec. 3 — classical Fisher / K-FAC experiments
|-- quantum/           Sec. 4 — quantum QGT / QNG experiments
|-- figures_code/      Figure-generation scripts (read results/, write PDFs)
|   `-- lib/           Shared matplotlib aesthetic helper
|-- results/           Cached JSON outputs from every experiment in the paper
|   `-- sweep_runs/    Per-(optimizer, lr, seed) JSONs for Sec. 3.4 / 3.6
|-- requirements.txt
`-- README.md          (this file)
```

Total cached-results size: ~3.4 MB (231 per-run JSONs + 19 summary JSONs).

## Section -> script -> data map

The table below tells you, for each numbered claim in the paper, which script
produced it and which JSON in `results/` holds the cached output.

### Sec. 3 — Classical investigation

| Paper element | Script | Cached output |
|---|---|---|
| Sec. 3.1, Tab. C (per-layer 88% diagnostic) | `classical/measure_kfac_loss.py` | `results/kfac_loss_results_wikitext.json` |
| Sec. 3.2 micro-Transformer ceiling, Tab. 1 (d=32, d=64) | `classical/exact_fisher_v3_d64_sweep.py` (depends on `exact_fisher_v3_sweep.py`) | `results/exact_fisher_v3_results.json`, `results/exact_fisher_d64_sweep_results.json` |
| Sec. 3.3 six low-rank corrections, Fig. 4 | `classical/train_correction_ablation.py` | `results/correction_ablation_results.json` |
| Sec. 3.3 DAP, Tab. D (and Fig. 5) | `classical/train_dap.py`, `classical/dap_optimizer.py` | `results/train_dap_results.json` |
| Sec. 3.4 multi-corpus replication, Tab. 2 | `classical/run_sweep.py` (GPT-2 / WikiText-2), `classical/run_sweep_distilgpt2.py`, `classical/run_sweep_tinystories.py`; aggregated by `classical/aggregate_sweep.py` | `results/sweep_runs/*.json`, `results/merged_optimizer_summary.json`, `results/train_sweep_summary.json` |
| Sec. 3.5 Adam mechanism decomposition, Tab. E | `classical/exact_fisher_v3_adam_mechanisms.py`, `classical/train_adam_variants.py` | `results/exact_fisher_adam_mechanisms_results.json`, `results/exact_fisher_decompose_results.json`, `results/exact_fisher_momentum_results.json` |
| Sec. 3.6 batch-size sweep, Fig. 3 + Tab. G | `classical/run_batch_size_sweep.py` (drives `train_sweep.py`) | `results/sweep_runs/*_bs{1,4,16,64}.json`, `results/train_sweep_batch_summary.json` |

### Sec. 4 — Quantum investigation

| Paper element | Script | Cached output |
|---|---|---|
| Sec. 4.1 setup + 13.3% diagnostic | `quantum/quantum_lm_experiment.py` | `results/quantum_lm_results.json` |
| Sec. 4.2 main result, Tab. 3 (n=6, five optimizers) | `quantum/quantum_optimization_study_v3.py` | `results/quantum_optimization_study_v3_results.json` |
| Sec. 4.2 n=8 replication + scale-up (App. H) | `quantum/quantum_optimization_scale_up.py` | `results/quantum_scaleup_n8_results.json`, `results/quantum_scaleup_diagnostic_n{6,8,10}.json` |

### Figures

All figure scripts read from `../results/` and write PDFs to a user-specified
output directory. Run from the `figures_code/` directory.

| Figure | Script |
|---|---|
| Fig. 1 (overview) | hand-drawn (`overview_final.pdf` in paper sources) |
| Fig. 2 (hero: K-FAC paradox) | `figures_code/make_hero_figure.py` |
| Fig. 3 (batch-size gap) | `figures_code/make_figures.py` |
| Fig. 4 (correction ablation) | `figures_code/make_figures.py` |
| Fig. 5 (training curves: AdamW/K-FAC/DAP) | `figures_code/make_figures.py` |
| Fig. 6 (Adam decomposition) | `figures_code/make_figures.py` |
| Fig. 7 (per-layer K-FAC error) | `figures_code/make_figures.py` |
| Fig. 8 (training curves grid) | `figures_code/make_training_curves_grid.py` |
| Fig. 9 (quantum curves, n=6 + n=8) | `figures_code/make_quantum_curves.py` |
| Fig. 10 (quantum scaleup) | `figures_code/make_scaleup_figure.py` |
| Fig. 11 (QGT asymmetry) | `figures_code/make_figures.py` |
| Fig. 12 (scale consistency) | `figures_code/make_scale_consistency_figure.py` |

## Reproducing from cached JSONs (~5 minutes, no GPU)

The `results/` tree contains every numerical output reported in the paper. To
regenerate every figure from the cache without re-running any experiment:

```bash
pip install -r requirements.txt
cd figures_code
python make_hero_figure.py            --results ../results --out ./out
python make_figures.py                --results ../results --out ./out
python make_quantum_curves.py         --results ../results --out ./out
python make_scaleup_figure.py         --results ../results --out ./out
python make_scale_consistency_figure.py --results ../results --out ./out
python make_training_curves_grid.py   --results ../results/sweep_runs --out ./out
```

Each script prints the path of the PDF/PNG it wrote.

## Reproducing from scratch

### Hardware
- Sec. 3.1, 3.3, 3.4, 3.5, 3.6: a single NVIDIA GPU with >= 24 GB
  (we used an A6000 48 GB; B=64 fits, B=256 OOMs). Wall-clock for the full
  multi-seed multi-LR sweep across three (model, corpus) cells is roughly
  9 GPU-hours.
- Sec. 3.2 (micro-Transformer): CPU is enough (< 30 minutes per LR x seed).
- Sec. 4 (quantum, n in {6, 8, 10}): CPU-only PennyLane simulation.
  QNG-full at n=6 is ~87 s/step; n=8 takes ~3 hours per LR for QNG-full,
  hence we report only QNG-blockdiag and QNG-diag at n=8.

### Sec. 3 — classical
```bash
# 3.1 K-FAC info-loss diagnostic on GPT-2 / WikiText-2
python classical/measure_kfac_loss.py

# 3.2 Micro-Transformer LR sweep (d=32 and d=64)
python classical/exact_fisher_v3_sweep.py        # d=32
python classical/exact_fisher_v3_d64_sweep.py    # d=64

# 3.3 Six low-rank correction strategies
python classical/train_correction_ablation.py

# 3.3 DAP (depends on the per-layer errors from Sec. 3.1)
python classical/train_dap.py --optimizer dap --steps 3000 --seed 0

# 3.4 Three (model, corpus) replication; each driver enumerates
# (optimizer, LR, seed) and calls train_sweep.py per cell.
python classical/run_sweep.py             --steps 1500    # GPT-2 / WikiText-2
python classical/run_sweep_distilgpt2.py  --steps 1500    # DistilGPT-2 / WikiText-2
python classical/run_sweep_tinystories.py --steps 1500    # GPT-2 / TinyStories
python classical/aggregate_sweep.py       --results train_sweep_results

# 3.5 Adam mechanism decomposition (custom-Adam variants at d=64)
python classical/exact_fisher_v3_adam_mechanisms.py
python classical/train_adam_variants.py --steps 1500

# 3.6 Batch-size sweep B in {1,4,16,64}, 3 LRs x 3 seeds
python classical/run_batch_size_sweep.py
```

### Sec. 4 — quantum
```bash
# 4.1 setup + 13.3% off-block QGT diagnostic at n=6
python quantum/quantum_lm_experiment.py

# 4.2 main result: GD / Adam / QNG-{full, blockdiag, diag} at n=6
python quantum/quantum_optimization_study_v3.py

# 4.2 scale-up at n in {8, 10}; QNG-full omitted at n>=8
python quantum/quantum_optimization_scale_up.py --n 8
python quantum/quantum_optimization_scale_up.py --n 10
```

## Reproducibility settings

These are baked into the scripts; listed here as a reference.

- Random seeds: 0, 1, 2 (multi-seed sweeps); single-seed runs use seed 0
- Default LR grids:
  - AdamW: {3e-5, 1e-4, 3e-4, 1e-3} (extended down where boundary hit)
  - K-FAC: {3e-4, 1e-3, 3e-3}
  - SOAP / FAdam: {1e-4, 3e-4, 1e-3}
- K-FAC damping: 1e-2 at GPT-2 scale, 1e-4 at micro-Transformer
- K-FAC factor re-estimation every 10 steps (GPT-2) or 200 steps (micro);
  inverse update every 100 steps
- Effective batch: 4 x 128 tokens unless explicitly varied
- Steps: 1500 (sweeps), 3000 (DAP run), 60 (quantum)
- Gradient norm clipping: disabled in all optimizer comparisons (turning it
  on changes the AdamW / K-FAC ordering and is reported as a known confound
  in the paper)
- DAP threshold: route to exact-Fisher CG when per-layer
  `||DeltaF||_F / ||F||_F > 2`; CG iterations = 10; rolling buffer = 256 tokens

## Anonymity statement

This release is anonymized for double-blind review. Author names, institution
information, and any external links to non-public infrastructure have been
removed.
