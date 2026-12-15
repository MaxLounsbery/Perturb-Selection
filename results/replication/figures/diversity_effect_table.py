#!/usr/bin/env python3
"""Diversity-effect table for Green, All, and adaptive-k MI/mRMR/RFE.
T[h,m] = mean set-TPR over subsets |S|=m with h not in S (and 4 seeds). beta_h = LS slope of
T[h,.] vs m=1..7 = (w . T[h])/28, w=m-4. beta_bar = mean over families. Permutation test R=100k
(permute the 7 level-values within each family). Holm x5 across models within each set.
Torch-free; reads E3 parquet via pyarrow directly (pandas arrow-patch is broken here)."""
import sys, json, numpy as np, pandas as pd
import os
_DATA = os.environ.get("PSGREEN_ROOT", "/home/max/training")
_FIG = os.environ.get("PSGREEN_FIGDIR", os.path.join(_DATA, "figures"))
os.makedirs(_FIG, exist_ok=True)
sys.path.insert(0, os.path.join(_DATA, "pylibs"))
import pyarrow.parquet as pq
from statsmodels.stats.multitest import multipletests
ROOT = _DATA; MODELS = ["RF", "SVM", "XGB", "DT", "DNN"]
TMP = os.path.join(_DATA, "cache", "E3_adaptive")
R = 100_000; SEED = 20261121
W = np.arange(1, 8) - 4.0; DEN = float((W**2).sum())   # 28

def rp(path):
    return pd.DataFrame(pq.read_table(path).to_pydict())

# cache E3 (green, all) + new adaptive-k rows
base = pd.concat([rp(f"{ROOT}/cache/E3/rows_{m}.parquet")[["m","seed","set_kind","model","held_out","tpr"]]
                  for m in MODELS], ignore_index=True)
adk = pd.concat([pd.read_csv(f"{TMP}/rows_{m}.csv") for m in MODELS], ignore_index=True)
df = pd.concat([base[base.set_kind.isin(["green","all"])], adk], ignore_index=True)

SETS = [("green","Green"), ("all","All"), ("MIad","MI (adaptive $k$)"),
        ("mRMRad","mRMR (adaptive $k$)"), ("RFEad","RFE (adaptive $k$)")]

def slope(y): return float(W @ y / DEN)

def perm_p(Tmat):
    rng = np.random.default_rng(SEED); F = Tmat.shape[0]
    bbar = float(np.mean([slope(Tmat[i]) for i in range(F)]))
    acc = np.zeros(R)
    for i in range(F):
        perms = np.argsort(rng.random((R, 7)), axis=1)
        acc += Tmat[i][perms] @ W
    bstar = acc / (DEN * F)
    p = (1 + int(np.sum(np.abs(bstar) >= abs(bbar) - 1e-15))) / (R + 1)
    return bbar, p

results = {}
for setkey, _label in SETS:
    rows = []; praw = []
    for model in MODELS:
        sub = df[(df.set_kind == setkey) & (df.model == model)]
        fams = sorted(sub.held_out.unique())
        T = {h: np.array([sub[(sub.held_out == h) & (sub.m == mm)].tpr.mean() for mm in range(1, 8)]) for h in fams}
        Tmat = np.vstack([T[h] for h in fams])
        betas = np.array([slope(T[h]) for h in fams])
        bbar, p = perm_p(Tmat)
        praw.append(p)
        rows.append(dict(model=model, bbar=bbar, six=6*bbar,
                         t1=float(np.mean([T[h][0] for h in fams])), t7=float(np.mean([T[h][6] for h in fams])),
                         bmin=float(betas.min()), bmax=float(betas.max()), p=p))
    hol = multipletests(praw, method="holm")[1]
    for r, q in zip(rows, hol): r["ph"] = float(q)
    results[setkey] = rows

MLAB = {"RF":"RF","SVM":"SVM","XGB":"XGB","DT":"DT","DNN":"MLP"}
def fp(p):
    if p < 0.001: return r"\textbf{$<$0.001}"
    if p < 0.05: return r"\textbf{%.3f}" % p
    return "%.3f" % p

print(r"\begin{table*}[t]")
print(r"\centering")
print(r"\footnotesize")
print(r"\setlength{\tabcolsep}{4pt}")
print(r"\caption{Effect of training diversity on each feature set, at a fixed malicious training")
print(r"budget $B$. $\bar\beta$ is the mean, over held-out families, of the slope of the set's TPR")
print(r"against the number of training families $m$; $6\bar\beta$ is the implied change from $m{=}1$")
print(r"to $m{=}7$. TPR at $m{=}1$ and $m{=}7$ are the set's mean TPR at those levels. The smallest")
print(r"and largest per-family slope $\beta_h$ are also shown. MI/mRMR/RFE use an adaptive $k$")
print(r"(selected per training set). $p$-values: permutation test ($R{=}10^5$), Holm-corrected across")
print(r"the five models within each set. Bold: $p<0.05$.}")
print(r"\label{tab:diversity-effect}")
print(r"\begin{tabular}{lrrrrrrr}")
print(r"\toprule")
print(r"Model & $\bar\beta$ & $6\bar\beta$ & TPR ($m{=}1$) & TPR ($m{=}7$) & Smallest $\beta_h$ & Largest $\beta_h$ & $p$ (Holm) \\")
for setkey, label in SETS:
    print(r"\midrule")
    print(r"\multicolumn{8}{l}{\emph{%s}} \\" % label)
    print(r"\midrule")
    for r in results[setkey]:
        print("%s & %.4f & %.3f & %.3f & %.3f & %s%.4f & %.4f & %s \\\\" % (
            MLAB[r["model"]], r["bbar"], r["six"], r["t1"], r["t7"],
            ("" if r["bmin"] < 0 else r"\phantom{$-$}"), r["bmin"], r["bmax"], fp(r["ph"])) )
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table*}")

# also dump a plain numeric summary for the chat note
print("\n# numeric (set, model, bbar, six, t1, t7, bmin, bmax, p_holm):")
for setkey, label in SETS:
    for r in results[setkey]:
        print(f"{setkey:7s} {MLAB[r['model']]:3s} {r['bbar']:.4f} {r['six']:.3f} {r['t1']:.3f} {r['t7']:.3f} {r['bmin']:+.4f} {r['bmax']:.4f} {r['ph']:.4g}")
