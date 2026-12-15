# Results — PS / "Green" feature-set study (up-to-date snapshot)

Every table, figure, and computed dataset here is derived from the **current cache**
(the experiments re-run 2026-11-21 on the expanded 46,824-flow dataset, plus the
ID-F1 / adaptive-k / Green-vs-All computations added afterward). Nothing in this
folder is stale, and **nothing needs to be recomputed** — see §4.

**Label convention:** `PS` = the curated non-leaky Green 35-feature set; `MLP` = the torch DNN.
**Metric:** out-of-distribution **TPR** on the held-out attack family (higher is better), at a
fixed benign **FPR = 0.02** operating point.

The code that produces all of this is the sibling package `~/replication/`
(run `bash ~/replication/run/run_all.sh` to regenerate from raw data/cache).

---

## 1. `figures/` — publication figures (PDF + PNG, 15 each)

| File | Shows |
|------|-------|
| `F1_null` | E1 null test: Green(PS)/High-card TPR vs 300 random + 300 cardinality-matched null sets, per model (2×3) |
| `F2_perfamily_d` | E3 per-family PS − set TPR differences, per model (2×3) |
| `F3_tpr_vs_m` | E3 TPR vs number of training families m (1→7), 6 sets with IQR bands, per model (2×3) |
| `F4_PS_slopes` | E4 PS per-family diversity slopes β_h with mean β̄, per model (2×3) |
| `e2_adaptive_k_scatter` | E2 adaptive-k chosen per selector (MI/mRMR/RFE) across 30 splits |
| `idf1_vs_oodtpr_{RF,SVM,XGB,DT,MLP}` | In-distribution F1 vs OOD TPR at m=7, one panel per model (8 points/set) |
| `idf1_vs_oodtpr_ALL` | the above as a single 2×3 grid (m=7) |
| `idf1_vs_oodtpr_ALL_m1`, `_ALL_m2` | same 2×3 ID-F1-vs-OOD-TPR grid at m=1 and m=2 |
| `idf1_pooled_m7`, `idf1_pooled_m2` | ID-F1 vs OOD TPR pooling **all 5 models** into one panel (m=7, m=2) |

## 2. `tables/` — result tables

Regenerated fresh from the current cache (PS/MLP labels), each as `.csv`; `TABLES.md`
renders them all as readable markdown.

| File | Contents |
|------|----------|
| `tpr_per_model_m1.csv`, `tpr_per_model_m7.csv` | mean OOD TPR, 6 sets × 5 models, at m=1 / m=7 |
| `diversity_slope_k35.csv` | diversity slope per (set,model): β̄, 6β̄, TPR@m1/m7, β_h range, perm-p, **Holm×30** (6 sets k=35) |
| `diversity_effect_adaptive.csv` | the diversity-effect table: PS, All, and **adaptive-k** MI/mRMR/RFE, Holm×5 within set |
| `perfamily_slope_significance.csv` | β_h and exact permutation p for every (set, model, held-out family) — 240 rows |
| `friedman_stage1.csv` | stage-1 Friedman per model (6 sets, 8 family blocks), Holm×5 |
| `selection_vs_all.csv` | E2 selection comparison + All: PS vs 7 selection sets + All, corrected resampled t-test, Holm×8 |
| `summary_grand_means.csv` | grand means over all 6 sets × 5 models × 8 families (6β̄, TPR@m1/m7, gain, β_h range) |
| `canonical/T0…T7.{csv,tex}` | the frozen `make_outputs.py` tables (dataset, null, selection, adaptive-k dist, diversity summary, Friedman, sign-flip, diversity-effect, op-point). **These use the raw `green`/`DNN` labels** (= PS / MLP). |

## 3. `calculations/` and `data/`

- `calculations/SANITY.md` — spec sanity checks (operating point, budget, sign-flip, Holm, determinism) — all PASS.
- `calculations/SUMMARY.md` — run summary + config hash.
- `calculations/E4_slope.csv` — E4 Green diversity-slope test output.
- `calculations/idf1_m7_correlations.csv` — per-(model,set) Pearson r of ID-F1 vs OOD-TPR at m=7.
- `data/idf1_m{1,2,7}/rows_<model>.csv` — raw per-row ID-F1 and OOD-TPR used by the idf1 figures/tables.
- `data/E3_adaptive/rows_<model>.csv` — raw diversity rows for the adaptive-k MI/mRMR/RFE sets.
- `data/E2_all/all_<model>.csv` — per-split All-set TPR on the E2 splits (for `selection_vs_all`).

---

## 4. Freshness / recomputation

Nothing needs recomputation. For the record, the data lineage is:

- `cache/E1, E2, E3` — experiments, **2026-11-21** (post dataset-expansion). Current.
- `cache/selection` — includes the adaptive-k selection files (2026-11-23).
- The ID-F1 (m1/m2/m7), adaptive-k diversity (`E3_adaptive`), and Green-vs-All (`E2_all`) results
  had been computed into this session's **scratch only**; I persisted them into
  `~/training/cache/{idf1_m1,idf1_m2,idf1_m7,E3_adaptive,E2_all}` so they are now durable, and
  copied them here under `data/`. So every figure and table above is reproducible from the cache.

Two things that are intentionally **not** regenerated (not out-of-date, just editorial):
- `tables/canonical/*.tex` keep the original `green`/`DNN` labels; the paper's hand-edited LaTeX
  (with PS/MLP relabeling and annotations) lives in `~/tables.txt` on your other machine and is not
  mirrored here.
- `F1–F4` here are the PS/MLP 2×3 versions (the current figures), not the original 1×5 `make_outputs`
  renders.
