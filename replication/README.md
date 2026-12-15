# PS / "Green" feature-set study — replication package

This package contains all the code used to run the experiments for the study of whether a
curated, **non-leaky** 35-feature NetFlow set (the **Green** set, labelled **PS** in the
paper/figures) detects **out-of-distribution** (unseen) SSH brute-force attack families as well
as — or better than — alternative feature sets, across five classifiers.

- **Attack families (8):** hydra, medusa, metasploit, ncrack, nmap, paramiko, patator, sshpass.
- **Models (5):** `RF` (random forest), `SVM` (RBF), `XGB`, `DT` (decision tree), `DNN` (a torch MLP, shown as **MLP** in figures).
- **Feature sets (6):** `PS`/Green (35), `All` (full 83-feature non-leaky pool), `MI`, `mRMR`, `RFE` (filter/wrapper selections, k=35 or adaptive-k), `High-card` (top-35 by distinct values).
- **Operating point:** fixed **FPR = 0.02** on a benign holdout (γ tie-break interpolation).
- **Metric:** **TPR** on the held-out family (= 1 − FNR); higher is better.

Everything is deterministic (all RNG seeded from `hash(experiment | split | purpose)`), and every
expensive step is cached, so re-runs are cheap and reproducible.

---

## 1. Layout

```
replication/
  core/              Importable library (shared by every experiment)
    ood_experiment.py     data loading (CIC CSVs), FAMILIES, read_set, Xm
    ps_core.py            operating point (γ), models, selectors, hashing, feature-set defs
    splits.py             E1/E2 random family splits; E3 diversity (fixed-budget) splits
    fs_select.py          MI / mRMR(FCQ) / RFE(LinearSVC) rankings + adaptive-k
    fs_experiment.py      cardinality bins, high-cardinality, cardinality-matched sets
    cached_experiments.py parallel helpers (_start_method/_default_jobs) + null/t-test caching
    dnn_experiment.py     torch MLP scorer (median-impute → quantile → ReLU 128→64 → 1 logit)
    *.txt                 the feature-set lists read by ood_experiment.read_set()
  feature_sets/
    make_feature_sets.py  regenerates core/*.txt from the green/yellow/red tier table
  experiments/            training/scoring drivers — WRITE to $PSGREEN_ROOT/cache/
    e1_null.py            E1  null test        (Green & High-card vs 300 random + 300 card-matched)
    e2_selection.py      E2  selection compare (Green vs MI/mRMR/RFE @35 & adaptive, High-card)
    e2_all_extra.py      E2  add-on           (Green vs All on the E2 splits)
    e3_diversity.py      E3  training diversity (6 sets over 254 subsets × 4 seeds, budget B)
    e3_adaptive.py       E3  add-on           (MI/mRMR/RFE with adaptive-k in the diversity setting)
    m1_idf1.py           in-distribution F1 vs OOD TPR, m=1 (train on 1 family)
    m2_idf1.py           in-distribution F1 vs OOD TPR, m=2
    m7_idf1.py           in-distribution F1 vs OOD TPR, m=7
  analysis/               READ cache, produce numbers/tables — no training
    e4_slope.py          E4  Green diversity slope β̄ + permutation test (R=100k), Holm×5
    slope_holm30.py      diversity-slope significance across all 30 tests (Holm×30) + per-family
    sanity.py            spec sanity checks (operating point, budget, sign-flip, Holm, determinism)
    make_outputs.py      builds every result table (CSV + LaTeX) and figure F1–F4 into results/
  figures/                READ cache, render publication figures (PDF+PNG)
    results_figures_2x3.py  F1–F4 in the 2×3 layout (PS/MLP labels)
    idf1_m7.py / idf1_m1.py / idf1_m2.py   ID-F1 vs OOD-TPR scatter grids
    idf1_pooled.py          single-panel ID-F1 vs OOD-TPR pooling all models (m=2 and m=7)
    adaptive_k_scatter.py   E2 adaptive-k distribution scatter
    diversity_effect_table.py  extended diversity-effect LaTeX table (Green/All + adaptive-k)
  config/
    decisions.yaml       the frozen design decisions (D1–D7); config_hash = dd552b643c5abf11
  run/
    run_all.sh           convenience orchestrator for the full pipeline
  README.md
  requirements.txt
```

---

## 2. Setup

### 2.1 Data root (`PSGREEN_ROOT`)

All code is self-locating for its own modules, but the **raw data, Python libraries, and
cache/results** live under one directory selected by the `PSGREEN_ROOT` environment variable.
It **defaults to `/home/max/training`** (the original machine), so on that machine you can run
everything with no configuration. To point at a different copy:

```bash
export PSGREEN_ROOT=/path/to/data_root
```

`PSGREEN_ROOT` must contain:

```
$PSGREEN_ROOT/
  CIC-malicious/*.csv     per-family rustiflow/CIC-FlowMeter flow CSVs (filenames start with the family)
  CIC-benign/*.csv        benign flow CSVs
  pylibs/                 the Python dependencies (numpy, pandas, sklearn, scipy, statsmodels,
                          pyarrow, matplotlib, torch, …) — added to sys.path automatically
  cache/                  created on first run; holds all intermediate Parquet/CSV/JSON
  results/                created by analysis/ ; tables, figures, SUMMARY.md
```

Figures are written to `PSGREEN_FIGDIR` (default `$PSGREEN_ROOT/figures`); override with
`export PSGREEN_FIGDIR=/where/you/want/figs`.

### 2.2 Python

Use the interpreter that has `pylibs` (or install `requirements.txt` into any Python ≥3.11):

```bash
PY=$PSGREEN_ROOT/.venv/bin/python     # the original environment, or your own venv
```

The torch MLP (`DNN`) uses a GPU if present (CUDA requires the `spawn` start-method, handled
automatically). Everything else is CPU + scikit-learn.

---

## 3. Running the pipeline

The dependency order is **feature sets → experiments (write cache) → analysis/figures (read cache)**.
Each experiment driver takes an optional comma-separated model list (default: all five).

### 3.0 (once) regenerate the feature-set lists — optional

`core/*.txt` are already present. To rebuild them from the tier table:

```bash
$PY feature_sets/make_feature_sets.py        # writes core/green.txt, all.txt, … (reads one CIC CSV header to validate names)
```

### 3.1 Experiments (produce the cache)

```bash
$PY experiments/e1_null.py                 # -> cache/E1/rows_<model>.parquet
$PY experiments/e2_selection.py            # -> cache/E2/rows_<model>.parquet, adaptive_k.parquet, rbar.json
$PY experiments/e2_all_extra.py            # -> cache/E2_all/all_<model>.csv  (+ prints Green-vs-All t-test)
$PY experiments/e3_diversity.py            # -> cache/E3/rows_<model>.parquet  (the main diversity run)
$PY experiments/e3_adaptive.py             # -> cache/E3_adaptive/rows_<model>.csv (adaptive-k variant)
$PY experiments/m7_idf1.py                 # -> cache/idf1_m7/rows_<model>.csv
$PY experiments/m2_idf1.py                 # -> cache/idf1_m2/rows_<model>.csv
$PY experiments/m1_idf1.py                 # -> cache/idf1_m1/rows_<model>.csv
```

Run a single model to test quickly:

```bash
$PY experiments/e3_diversity.py RF         # just random forest
$PY experiments/m7_idf1.py DNN             # just the MLP
```

Selection rankings (E2/E3) and adaptive-k are cached once per split/subset under
`cache/selection/`, so re-running a different model reuses them.

### 3.2 Analysis (numbers + tables)

```bash
$PY analysis/sanity.py        # pass/fail checks -> results/SANITY.md
$PY analysis/e4_slope.py      # Green diversity slope, permutation test -> results/E4_slope.csv
$PY analysis/slope_holm30.py  # diversity-slope significance, Holm×30, + per-family (prints)
$PY analysis/make_outputs.py  # ALL tables T0–T7 (CSV+LaTeX) and figures F1–F4 -> results/
```

### 3.3 Figures

```bash
$PY figures/results_figures_2x3.py     # F1 null, F2 per-family Δ, F3 TPR-vs-m, F4 PS slopes (2×3)
$PY figures/idf1_m7.py                 # per-model + combined ID-F1 vs OOD-TPR at m=7
$PY figures/idf1_m2.py ; $PY figures/idf1_m1.py
$PY figures/idf1_pooled.py             # pooled single-panel scatter (m=2 and m=7)
$PY figures/adaptive_k_scatter.py      # E2 adaptive-k distribution
$PY figures/diversity_effect_table.py  # extended diversity-effect LaTeX table (prints)
```

### 3.4 Everything at once

```bash
PSGREEN_ROOT=/home/max/training bash run/run_all.sh
```

---

## 4. What each experiment does (one line each)

| App | Question | Design |
|-----|----------|--------|
| `e1_null` | Is Green/High-card better than a random 35-feature set? | 10 splits; empirical p vs 300 random + 300 cardinality-matched null sets; Holm across models |
| `e2_selection` | Does a selection method beat Green? | 30 resamples; corrected resampled paired t-test; Holm×7 within model |
| `e2_all_extra` | Green vs the full 83-feature pool | same 30 E2 splits; adds "All" as an 8th comparison |
| `e3_diversity` | Does training on more attack families help, and which set wins? | 254 subsets × 4 seeds at fixed malicious budget B; Friedman + sign-flip |
| `e3_adaptive` | Diversity effect for MI/mRMR/RFE with adaptive-k | same E3 subsets, adaptive-k selection |
| `m{1,2,7}_idf1` | Does in-distribution F1 predict OOD TPR? | ID-F1 (seen families) vs OOD-TPR at m=1/2/7 |
| `e4_slope` / `slope_holm30` | Is the diversity gain significant? | per-family LS slope of TPR vs m; permutation test; Holm×5 (or ×30 pooled) |

---

## 5. Conventions & notes

- **Determinism:** every random choice derives from `hash(experiment | split | purpose)` (see
  `ps_core._rs` / `ps_core.rng`), so results are bit-identical across machines with the same data.
- **Operating point:** `ps_core.op_point` solves for the score threshold `s*` and tie fraction `γ`
  giving exactly FPR=0.02 on the benign holdout; `tpr_gamma` applies the same `γ` to the attack side.
- **Caching:** experiments write Parquet/CSV to `cache/`; analysis/figures only read it. Delete a
  cache subfolder to force recomputation of that stage. (Score caches are stored as float64 — float32
  flips borderline flows at the 2% threshold.)
- **Config:** `config/decisions.yaml` freezes the design (flow-level units, α=0.02, TPR metric,
  7 E2 comparisons, …); `ps_core.config_hash()` must print `dd552b643c5abf11`.
- **Scope:** this package covers the final PS/Green study (E1–E4 + ID-F1 + figures). The `core/`
  modules keep their original command-line drivers from the earlier exploratory phase, but those are
  not part of this study and are not needed here.
```
