#!/usr/bin/env python3
"""Single-panel ID-F1 vs OOD-TPR scatter pooling ALL model types, colored by feature set.
One figure at m=7 and one at m=2. Large fonts, exactly 4 uniform ticks/labels per axis, side key."""
import sys, math, numpy as np, pandas as pd
import os
_DATA = os.environ.get("PSGREEN_ROOT", "/home/max/training")
_FIG = os.environ.get("PSGREEN_FIGDIR", os.path.join(_DATA, "figures"))
os.makedirs(_FIG, exist_ok=True)
sys.path.insert(0, os.path.join(_DATA, "pylibs"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

OUT = _FIG; import os; os.makedirs(OUT, exist_ok=True)
MODELS = ["RF", "SVM", "XGB", "DT", "DNN"]
SETS = [("green", "PS", "#009E73", "o"), ("all", "All", "#0072B2", "s"),
        ("MI", "MI ($k$=35)", "#E69F00", "^"), ("mRMR", "mRMR ($k$=35)", "#CC79A7", "D"),
        ("RFE", "RFE ($k$=35)", "#D55E00", "v"), ("highcard", "High-card", "#56B4E9", "P")]

def four_ticks(ax, which, dmin, dmax):
    rng = dmax - dmin
    if rng <= 0: rng = abs(dmax) or 1.0
    raw = rng / 3.0
    base = math.floor(math.log10(raw))
    # candidate 4-tick sets bracketing the data; positions always match their labels.
    opts = []
    for mexp in (base - 1, base, base + 1, base + 2):        # exact round-step grids (always uniform)
        mag = 10.0 ** mexp
        for mult in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5):
            step = mult * mag
            if 3 * step < rng - 1e-12: continue
            lo = math.floor(dmin / step + 1e-9) * step
            if lo + 3 * step < dmax - 1e-9: continue
            dec = next(k for k in range(0, 9) if abs(round(step, k) - step) < 1e-12)
            opts.append(((lo + 3 * step - dmax) + (dmin - lo), [round(lo + i * step, dec) for i in range(4)], dec))
    g = 10.0 ** math.floor(math.log10(rng))                 # data-fitted fallback, only if it stays ~uniform
    flo = math.floor(dmin / g) * g; fhi = math.ceil(dmax / g) * g
    raw_t = np.linspace(flo, fhi, 4)
    dec = next((k for k in range(0, 6) if len({round(t, k) for t in raw_t}) == 4), 5)
    ft = [round(t, dec) for t in raw_t]
    diffs = [ft[i + 1] - ft[i] for i in range(3)]; md = sum(diffs) / 3.0
    if md > 0 and all(abs(x - md) <= 0.20 * md for x in diffs):   # near-uniform rounded labels
        opts.append(((fhi - dmax) + (dmin - flo), ft, dec))
    opts.sort(key=lambda o: o[0])
    _, ticks, d = opts[0]
    pad = (ticks[-1] - ticks[0]) / 3.0 * 0.10
    (ax.set_xticks if which == "x" else ax.set_yticks)(ticks)
    (ax.set_xlim if which == "x" else ax.set_ylim)(ticks[0] - pad, ticks[-1] + pad)
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_formatter(mticker.FuncFormatter(lambda v, p, dd=d: f"{v:.{dd}f}"))

def make(m, tmp, groupkeys, s, alpha):
    df = pd.concat([pd.read_csv(f"{tmp}/rows_{mm}.csv") for mm in MODELS], ignore_index=True)
    df = df.dropna(subset=["id_f1"])
    pts = df.groupby(groupkeys).agg(ood_tpr=("ood_tpr", "mean"), id_f1=("id_f1", "mean")).reset_index()
    plt.rcParams.update({"font.size": 17, "axes.labelsize": 20, "xtick.labelsize": 17,
                         "ytick.labelsize": 17, "legend.fontsize": 17})
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    xall, yall = [], []
    for key, lab, col, mk in SETS:
        d = pts[pts.set_kind == key]
        ax.scatter(d.ood_tpr, d.id_f1, s=s, c=col, marker=mk, edgecolors="none",
                   alpha=alpha, zorder=3, label=lab)
        xall += list(d.ood_tpr); yall += list(d.id_f1)
    ax.set_xlabel("Out-of-distribution TPR"); ax.set_ylabel("In-distribution F1")
    four_ticks(ax, "x", min(xall), max(xall))
    four_ticks(ax, "y", min(yall), max(yall))
    ax.grid(True, color="#E6E6E6", lw=0.7, zorder=0); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    handles = [Line2D([0], [0], marker=mk, color=col, lw=0, markersize=13, label=lab)
               for key, lab, col, mk in SETS]
    ax.legend(handles=handles, title="Feature set", title_fontsize=18, loc="center left",
              bbox_to_anchor=(1.02, 0.5), frameon=True, edgecolor="#BBBBBB",
              handletextpad=0.5, labelspacing=0.9, borderpad=1.0)
    fig.tight_layout()
    fig.savefig(f"{OUT}/idf1_pooled_m{m}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/idf1_pooled_m{m}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"m={m}: {pts.groupby('set_kind').size().max()} points/set  -> idf1_pooled_m{m}.(pdf|png)")

make(7, os.path.join(_DATA, "cache", "idf1_m7"), ["model", "set_kind", "held_out"], s=55, alpha=0.55)
make(2, os.path.join(_DATA, "cache", "idf1_m2"), ["model", "set_kind", "S", "held_out"], s=12, alpha=0.35)
