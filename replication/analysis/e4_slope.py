#!/usr/bin/env python3
"""E4 effect of diversity on Green (analysis only; reads cache/E3). Per model & held-out family h:
T_{h,m} = Green TPR on h at level m (mean over subsets S not containing h with |S|=m, and 4 seeds).
beta_h = LS slope of T_{h,m} vs m=1..7; beta_bar = mean over 8 families. Permutation test (R=100k,
fixed seed) permuting T_{h,1..7} within each h. Holm across 5 models. Writes results/E4_slope.{csv,tex}."""
import os, sys, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"), os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs")]
from statsmodels.stats.multitest import multipletests
ROOT = os.environ.get("PSGREEN_ROOT", "/home/max/training"); MODELS = ["RF", "SVM", "XGB", "DT", "DNN"]; R = 100_000


def slope(y):
    m = np.arange(1, 8); return np.polyfit(m, y, 1)[0]


def main():
    df = pd.concat([pd.read_parquet(f"{ROOT}/cache/E3/rows_{m}.parquet") for m in MODELS], ignore_index=True)
    g = df[df.set_kind == "green"]
    rows = []; pvals = []
    for model in MODELS:
        sub = g[g.model == model]
        fams = sorted(sub.held_out.unique())
        # T[h, m]
        T = {}
        for h in fams:
            T[h] = np.array([sub[(sub.held_out == h) & (sub.m == mm)].tpr.mean() for mm in range(1, 8)])
        betas = np.array([slope(T[h]) for h in fams])
        bbar = float(betas.mean())
        rng = np.random.default_rng(20261121)
        Tmat = np.vstack([T[h] for h in fams])                # (nfam, 7)
        cnt = 0
        for _ in range(R):
            perm = np.vstack([Tmat[i, rng.permutation(7)] for i in range(len(fams))])
            bstar = np.mean([slope(perm[i]) for i in range(len(fams))])
            if abs(bstar) >= abs(bbar) - 1e-15:
                cnt += 1
        p = (1 + cnt) / (R + 1)
        pvals.append(p)
        tpr_m1 = float(np.mean([T[h][0] for h in fams])); tpr_m7 = float(np.mean([T[h][6] for h in fams]))
        rows.append(dict(model=model, beta_bar=round(bbar, 5), six_beta_bar=round(6 * bbar, 4),
                         green_tpr_m1=round(tpr_m1, 4), green_tpr_m7=round(tpr_m7, 4),
                         beta_min=round(float(betas.min()), 5), beta_max=round(float(betas.max()), 5), p=p))
    hol = multipletests(pvals, method="holm")[1]
    for r, q in zip(rows, hol):
        r["p_holm"] = round(float(q), 5); r["sig"] = bool(q < 0.05)
    out = pd.DataFrame(rows); out.to_csv(f"{ROOT}/results/E4_slope.csv", index=False)
    print(out.to_string(index=False))
    print("E4_DONE")


if __name__ == "__main__":
    main()
