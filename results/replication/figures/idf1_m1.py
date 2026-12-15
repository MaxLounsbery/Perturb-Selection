#!/usr/bin/env python3
"""m=1 ID-F1 vs OOD-TPR, 2x3 ALL (RF,SVM,XGB / DT,MLP,key). One point per (training family,
held-out family) pair: y = in-distribution F1 of the trained family, x = OOD TPR on that held-out
family (mean over 4 seeds). PS label; readable fonts for width=\\textwidth."""
import sys, numpy as np, pandas as pd
import os
_DATA = os.environ.get("PSGREEN_ROOT", "/home/max/training")
_FIG = os.environ.get("PSGREEN_FIGDIR", os.path.join(_DATA, "figures"))
os.makedirs(_FIG, exist_ok=True)
sys.path.insert(0, os.path.join(_DATA, "pylibs"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TMP = os.path.join(_DATA, "cache", "idf1_m1"); OUT = _FIG
import os; os.makedirs(OUT, exist_ok=True)
MODELS = ["RF", "SVM", "XGB", "DT", "DNN"]
MLAB = {"RF": "RF", "SVM": "SVM", "XGB": "XGB", "DT": "DT", "DNN": "MLP"}
PLACE = {(0, 0): "RF", (0, 1): "SVM", (0, 2): "XGB", (1, 0): "DT", (1, 1): "DNN"}
BOTTOM = {"XGB", "DT", "DNN"}; LEFT = {"RF", "DT"}
SETS = [("green", "PS", "#009E73", "o"), ("all", "All", "#0072B2", "s"),
        ("MI", "MI ($k$=35)", "#E69F00", "^"), ("mRMR", "mRMR ($k$=35)", "#CC79A7", "D"),
        ("RFE", "RFE ($k$=35)", "#D55E00", "v"), ("highcard", "High-card", "#56B4E9", "P")]

df = pd.concat([pd.read_csv(f"{TMP}/rows_{m}.csv") for m in MODELS], ignore_index=True)
df = df.dropna(subset=["id_f1"])          # drop the min-size training family (no in-dist test)
pts = df.groupby(["model", "set_kind", "train_family", "held_out"]).agg(
    ood_tpr=("ood_tpr", "mean"), id_f1=("id_f1", "mean")).reset_index()
print("points per (model,set):")
print(pts.groupby(["model", "set_kind"]).size().groupby("set_kind").max())

plt.rcParams.update({"font.size": 13, "axes.titlesize": 16, "axes.labelsize": 13.5,
                     "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.fontsize": 13})

def axrng(v, floor_pad=0.01):
    v = np.asarray(v); lo, hi = float(v.min()), float(v.max()); span = hi - lo
    pad = max(span * 0.06, floor_pad); return lo - pad, min(1.0 + 0.2 * pad, hi + pad)

fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.6))
for (r, c), ax in np.ndenumerate(axes):
    model = PLACE.get((r, c))
    if model is None: continue
    sub = pts[pts.model == model]; xall, yall = [], []
    for key, lab, col, mk in SETS:
        s = sub[sub.set_kind == key]; x = s.ood_tpr.values; y = s.id_f1.values
        xall += list(x); yall += list(y)
        ax.scatter(x, y, s=26, c=col, marker=mk, edgecolors="white", linewidths=0.3, alpha=0.75, zorder=3)
    ax.set_xlim(*axrng(xall)); ax.set_ylim(*axrng(yall))
    ax.set_title(MLAB[model], pad=4)
    ax.grid(True, color="#ECECEC", lw=0.6, zorder=0); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if model in BOTTOM: ax.set_xlabel("Out-of-distribution TPR")
    if model in LEFT: ax.set_ylabel("In-distribution F1")

legax = axes[1, 2]; legax.axis("off")
handles = [Line2D([0], [0], marker=mk, color=col, lw=0, markeredgecolor="white",
                  markersize=10, label=lab) for key, lab, col, mk in SETS]
leg = legax.legend(handles=handles, loc="center", frameon=True, edgecolor="#BBBBBB",
                   title="Feature set", title_fontsize=15, handletextpad=0.6,
                   labelspacing=0.9, borderpad=1.1)
leg._legend_box.align = "left"
fig.suptitle("In-distribution F1 vs OOD TPR at $m{=}1$  (point = train-family × held-out-family)", y=1.015, fontsize=14)
fig.tight_layout(w_pad=1.1, h_pad=1.3)
fig.savefig(f"{OUT}/idf1_vs_oodtpr_ALL_m1.pdf", bbox_inches="tight")
fig.savefig(f"{OUT}/idf1_vs_oodtpr_ALL_m1.png", bbox_inches="tight", dpi=200)
print("saved idf1_vs_oodtpr_ALL_m1.(pdf|png)")
