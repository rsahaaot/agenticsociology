# Digital Youth Culture and Mental Well-Being: An Agent-Based Computational Analysis

Code and data for the paper by Mousumi Saha, Gulshan Kumar, Rahul Saha, and Brady Lund.

The repository contains two agent-based models of adolescents on peer networks and three secondary analyses of published U.S. data:

* **Model 1 (feed ranking)** compares a ranking objective (engagement or the well-being-aware recommender, WAR), a vulnerability guardrail, and session controls (soft stop cue, hard limits of 40 and 24 items) in a 2 × 2 × 4 factorial design, with a 27-setting sensitivity grid. A robustness test gives WAR wrong beliefs about mood effects (noisy, shrunk, sign-flipped, pooled, random, or none), and an out-of-sample check compares the model's dose–response shape with the PATH cohort.
* **Model 2 (AI companions)** compares an engagement-optimized companion with break reminders at 180, 60, and 30 minutes, each of four design levers on its own, and a bounded design that combines them, with a 5 × 4 sensitivity grid.
* **Empirical anchors** compute the population attributable fraction (Miettinen) from YRBS 2023, fit log-linear and log-concave dose–response curves to PATH cohort estimates by generalized least squares, and translate meta-analytic correlations into variance explained and binomial effect size displays.

All inputs are published aggregate statistics. No individual-level or personal data are used.

## Requirements

* Python 3.10 or later (results come from Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0, Matplotlib 3.11, NetworkX 3.7)
* For the framework diagram only: a TeX Live installation with `pdflatex` and Poppler's `pdftoppm`

```bash
pip install -r requirements.txt
```

## Reproduce everything

```bash
bash code/run_all.sh
```

This runs every analysis and simulation (about 35 minutes on a laptop), writes the outputs to `data/results_*.json`, draws all figures as 600-dpi PNG files in `figures/`, and regenerates the supplementary tables. Every simulation uses fixed random seeds, and the seeds are shared across conditions, so differences between conditions are paired comparisons.

## Run single steps

| Command (from `code/`) | Output | Time |
|---|---|---|
| `python3 analysis.py` | `results_analysis.json`: attributable fraction, dose–response fits, effect sizes | seconds |
| `python3 simulate.py` | `results_simulation.json`: Model 1 main policies, calibration, λ frontier, accuracy check | ~4 min |
| `python3 factorial_d.py` | `results_factorial_d.json`: 16-cell factorial design | ~10 min |
| `python3 sensitivity_d.py` | `results_sensitivity_d.json`: 27-setting grid × 5 policies | ~12 min |
| `python3 robustness_d.py` | `results_robustness_d.json`: WAR under wrong mood beliefs; out-of-sample dose–response check | ~3 min (2 cores) |
| `python3 companion.py` | `results_companion.json`: Model 2 main designs and sensitivity grid | ~1 min |
| `python3 factorial_e.py` | `results_factorial_e.json`: lever decomposition and reminder thresholds | ~1 min |
| `python3 make_figures.py` | `figures/f2*.png`–`f4*.png`, `results_companion_boundary.json` | seconds |
| `bash make_diagrams.sh` | `figures/f1_framework.png` | seconds |
| `python3 make_supplement_tables.py` | `supplementary_tables_*.tex` | seconds |

## Repository layout

```
code/       Python and shell scripts for every result, figure, and supplementary table
data/       Published inputs (CSV, with sources) and all model outputs (JSON)
figures/    Figures of the paper as 600-dpi PNG files
diagrams/   TikZ source of the framework diagram
```

## Input data

| File | Source |
|---|---|
| `data/yrbs2023_frequent_use.csv` | Young et al. (2024), MMWR Supplements 73(4):23–30, doi:10.15585/mmwr.su7304a3 |
| `data/yrbs_trends.csv` | CDC (2026), Youth Health in Focus: Findings from the National YRBS 2015–2025, technical notes and data tables |
| `data/riehm2019_dose_response.csv` | Riehm et al. (2019), JAMA Psychiatry 76(12):1266–1273 |

## Main results reproduced by this code

| Quantity | Value |
|---|---|
| WAR objective vs. engagement ranking (no controls), mean 90-day change | +0.063 vs. −0.070 SD |
| Hard 24-item limit on engagement ranking: exposure cut and gain | −42% items, +0.021 SD |
| WAR vs. engagement at matched exposure (24-item limit) | +0.147 SD |
| WAR objective beats matched hard limit | 27 of 27 settings |
| WAR + 24-item limit vs. engagement + 24-item limit, under wrong mood beliefs | +0.097 to +0.147 SD; 30 of 30 runs in every variant |
| Values-only WAR (no mood term) vs. engagement + 24-item limit | +0.122 SD |
| Companion, engagement-optimized: loneliness change, users / non-users | +0.172 / +0.072 SD |
| Reminder at 180 / 60 / 30 min: share of harm removed | 2% / 10% / 17% |
| Bounded companion: loneliness change among users | −0.053 SD |
| Bounded beats engagement design | 20 of 20 settings |
| Use–outcome correlation with all causal paths off, Model 1 / Model 2 | −0.110 / +0.257 |
| Population attributable fraction, YRBS 2023 (upper bound) | 21.2% (15.5–26.5) |

## License

Code is released under the MIT License (see `LICENSE`). The input CSV files transcribe published aggregate statistics; please cite the original sources listed above.

## Citation

See `CITATION.cff`.
