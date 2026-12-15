# PS-Green results summary

config_hash = `dd552b643c5abf11`

## Files
- `E4_slope.csv`
- `F1_null.pdf`
- `F1_null.png`
- `F2_perfamily_d.pdf`
- `F2_perfamily_d.png`
- `F3_tpr_vs_m.pdf`
- `F3_tpr_vs_m.png`
- `T0_dataset.csv`
- `T0_dataset.tex`
- `T1_null.csv`
- `T1_null.tex`
- `T2_selection.csv`
- `T2_selection.tex`
- `T2b_adaptive_k.csv`
- `T2b_adaptive_k.tex`
- `T3_diversity_summary.csv`
- `T3_diversity_summary.tex`
- `T4_friedman.csv`
- `T4_friedman.tex`
- `T5_signflip.csv`
- `T5_signflip.tex`
- `T6_diversity_effect.csv`
- `T6_diversity_effect.tex`
- `T7_opdiag.csv`
- `T7_opdiag.tex`

## Warnings / deviations
- none
- Spec says Friedman df=4 and 4 stage-2 comparisons, but lists 6 feature sets (line 89); used **6 sets -> df=5, 5 comparisons** (likely a spec typo).
- E2 uses 7 comparisons (spec) not 6 (paper), per user.
- D1 = flow-level (no interaction grouping; data has no native interaction id).
- code_version is sha256 of ps_green/*.py (env is not a git repo).
- All metrics reported as TPR (=1-FNR); higher is better (user pivot 2026-11-20).
