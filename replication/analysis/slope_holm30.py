#!/usr/bin/env python3
"""Diversity-slope significance:
 (A) aggregate per (set,model): beta_bar, 6*beta_bar, TPR@m1, TPR@m7, beta_h range,
     permutation p (R=100k, permute 7 levels within each family), Holm over ALL 30 tests.
 (B) per-family: slope beta_h for each held-out family + EXACT permutation p (5040 orderings)."""
import os, sys, itertools, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"), os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs")]
import pyarrow.parquet as pq
from statsmodels.stats.multitest import multipletests
ROOT = os.environ.get("PSGREEN_ROOT", "/home/max/training"); MODELS = ["RF", "SVM", "XGB", "DT", "DNN"]
MLAB = {"RF": "RF", "SVM": "SVM", "XGB": "XGB", "DT": "DT", "DNN": "MLP"}
SETS = [("green", "PS"), ("all", "All"), ("MI", "MI (k=35)"), ("mRMR", "mRMR (k=35)"),
        ("RFE", "RFE (k=35)"), ("highcard", "High-card")]
R = 100_000; SEED = 20261121; W = np.arange(1, 8) - 4.0; DEN = float((W**2).sum())
PERMS7 = np.array(list(itertools.permutations(range(7))))      # 5040 x 7, exact

df = pd.concat([pd.DataFrame(pq.read_table(f"{ROOT}/cache/E3/rows_{m}.parquet").to_pydict())
                [["model", "set_kind", "held_out", "m", "tpr"]] for m in MODELS], ignore_index=True)

def agg_p(Tmat):
    rng = np.random.default_rng(SEED); F = Tmat.shape[0]
    bbar = float(np.mean([W @ Tmat[i] / DEN for i in range(F)]))
    acc = np.zeros(R)
    for i in range(F):
        acc += Tmat[i][np.argsort(rng.random((R, 7)), axis=1)] @ W
    bstar = acc / (DEN * F)
    return bbar, (1 + int(np.sum(np.abs(bstar) >= abs(bbar) - 1e-15))) / (R + 1)

def fam_p(y):                                                   # exact per-family slope test
    obs = W @ y / DEN
    slopes = (y[PERMS7] @ W) / DEN
    return obs, float(np.mean(np.abs(slopes) >= abs(obs) - 1e-15))

agg = []; perfam = {}
for skey, slab in SETS:
    for model in MODELS:
        sub = df[(df.set_kind == skey) & (df.model == model)]
        fams = sorted(sub.held_out.unique())
        T = np.vstack([[sub[(sub.held_out == h) & (sub.m == mm)].tpr.mean() for mm in range(1, 8)] for h in fams])
        betas = np.array([W @ T[i] / DEN for i in range(len(fams))])
        bbar, p = agg_p(T)
        agg.append(dict(Set=slab, Model=MLAB[model], beta_bar=round(bbar, 4), six=round(6*bbar, 3),
                        tpr_m1=round(float(T[:, 0].mean()), 3), tpr_m7=round(float(T[:, 6].mean()), 3),
                        bmin=round(float(betas.min()), 4), bmax=round(float(betas.max()), 4), p_raw=p))
        perfam[(slab, MLAB[model])] = {fams[i]: fam_p(T[i]) for i in range(len(fams))}

A = pd.DataFrame(agg)
A["p_holm30"] = multipletests(A.p_raw.values, method="holm")[1]
A["sig"] = A.p_holm30 < 0.05
pd.set_option("display.width", 250)
print("===== (A) AGGREGATE per (set,model), Holm x30 =====")
print(A.assign(p_raw=A.p_raw.round(6), p_holm30=A.p_holm30.round(5)).to_string(index=False))
print("\nsignificant after Holm x30:", int(A.sig.sum()), "of 30")
print("NOT significant:", [(r.Set, r.Model, round(r.p_holm30, 4)) for _, r in A[~A.sig].iterrows()])

print("\n===== (B) PER-FAMILY slope significance (beta_h; * = exact p<0.05 uncorrected) =====")
fams = sorted(df.held_out.unique())
for skey, slab in SETS:
    print(f"\n--- {slab} ---  (rows=model, cells=beta_h, * if per-family p<0.05)")
    hdr = "model  " + "  ".join(f"{h[:8]:>9}" for h in fams)
    print(hdr)
    for model in MODELS:
        d = perfam[(slab, MLAB[model])]
        cells = []
        for h in fams:
            b, p = d[h]
            cells.append(f"{b:+.4f}{'*' if p < 0.05 else ' '}")
        print(f"{MLAB[model]:<5}  " + "  ".join(f"{c:>9}" for c in cells))
