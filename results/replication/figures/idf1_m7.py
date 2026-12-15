#!/usr/bin/env python3
"""Regenerate ALL idf1 figures with 'PS' (not 'Green'): the 5 per-model panels (original style)
and the combined 2x3 ALL (key in bottom-right). Readable fonts for width=\\textwidth."""
import sys, numpy as np, pandas as pd
import os
_DATA = os.environ.get("PSGREEN_ROOT", "/home/max/training")
_FIG = os.environ.get("PSGREEN_FIGDIR", os.path.join(_DATA, "figures"))
os.makedirs(_FIG, exist_ok=True)
sys.path.insert(0, os.path.join(_DATA, "pylibs"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import pearsonr

TMP = os.path.join(_DATA, "cache", "idf1_m7"); OUT = _FIG
import os; os.makedirs(OUT, exist_ok=True)
MODELS = ["RF", "SVM", "XGB", "DT", "DNN"]
MLAB = {"RF": "RF", "SVM": "SVM", "XGB": "XGB", "DT": "DT", "DNN": "MLP"}
# 'PS' instead of 'Green'; same colors/markers as before
SETS = [("green", "PS", "#009E73", "o"), ("all", "All", "#0072B2", "s"),
        ("MI", "MI ($k$=35)", "#E69F00", "^"), ("mRMR", "mRMR ($k$=35)", "#CC79A7", "D"),
        ("RFE", "RFE ($k$=35)", "#D55E00", "v"), ("highcard", "High-card", "#56B4E9", "P")]

df = pd.concat([pd.read_csv(f"{TMP}/rows_{m}.csv") for m in MODELS], ignore_index=True)
pts = df.groupby(["model", "set_kind", "held_out"]).agg(
    ood_tpr=("ood_tpr", "mean"), id_f1=("id_f1", "mean")).reset_index()

def axrng(v, floor_pad=0.01):
    v = np.asarray(v); lo, hi = float(v.min()), float(v.max()); span = hi - lo
    pad = max(span * 0.08, floor_pad); return lo - pad, min(1.0 + 0.2 * pad, hi + pad)

# ---------------- per-model (original single-panel style, with r in legend) ----------------
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "legend.fontsize": 8.5,
                     "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10})
for model in MODELS:
    sub = pts[pts.model == model]
    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    xall, yall = [], []
    for key, lab, col, mk in SETS:
        s = sub[sub.set_kind == key]; x = s.ood_tpr.values; y = s.id_f1.values
        xall += list(x); yall += list(y)
        r = pearsonr(x, y)[0] if (np.std(x) > 1e-9 and np.std(y) > 1e-9) else float("nan")
        ax.scatter(x, y, s=46, c=col, marker=mk, edgecolors="white", linewidths=0.6,
                   alpha=0.95, label=f"{lab}  ($r$={r:+.2f})", zorder=3)
    ax.set_xlim(*axrng(xall)); ax.set_ylim(*axrng(yall))
    ax.grid(True, color="#DDDDDD", linewidth=0.6, zorder=0); ax.set_axisbelow(True)
    ax.set_title(f"{MLAB[model]}  ($m{{=}}7$)")
    ax.set_xlabel("Out-of-distribution TPR (held-out family)")
    ax.set_ylabel("In-distribution F1")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="#CCCCCC",
              handletextpad=0.3, borderpad=0.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/idf1_vs_oodtpr_{MLAB[model]}.png", bbox_inches="tight", dpi=200)
    fig.savefig(f"{OUT}/idf1_vs_oodtpr_{MLAB[model]}.pdf", bbox_inches="tight")
    plt.close(fig)

# ---------------- combined 2x3 (key bottom-right) ----------------
plt.rcParams.update({"font.size": 13, "axes.titlesize": 16, "axes.labelsize": 13.5,
                     "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.fontsize": 13})
PLACE = {(0, 0): "RF", (0, 1): "SVM", (0, 2): "XGB", (1, 0): "DT", (1, 1): "DNN"}
BOTTOM = {"XGB", "DT", "DNN"}; LEFT = {"RF", "DT"}
fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.6))
for (r, c), ax in np.ndenumerate(axes):
    model = PLACE.get((r, c))
    if model is None: continue
    sub = pts[pts.model == model]; xall, yall = [], []
    for key, lab, col, mk in SETS:
        s = sub[sub.set_kind == key]; x = s.ood_tpr.values; y = s.id_f1.values
        xall += list(x); yall += list(y)
        ax.scatter(x, y, s=50, c=col, marker=mk, edgecolors="white", linewidths=0.6, alpha=0.95, zorder=3)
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
fig.tight_layout(w_pad=1.1, h_pad=1.3)
fig.savefig(f"{OUT}/idf1_vs_oodtpr_ALL.pdf", bbox_inches="tight")
fig.savefig(f"{OUT}/idf1_vs_oodtpr_ALL.png", bbox_inches="tight", dpi=200)
plt.close(fig)
print("regenerated 5 per-model + ALL idf1 figures with PS")
