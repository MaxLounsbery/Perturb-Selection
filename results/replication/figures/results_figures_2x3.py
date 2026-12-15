#!/usr/bin/env python3
"""F1, F2, F3, F4 all in the clean 2x3 treatment (RF,SVM,XGB / DT,MLP,legend), large legible
fonts + a dedicated key box, sized for LaTeX width=\\textwidth. Labels: Green->PS, DNN->MLP.
Writes PDF+PNG to $PSGREEN_FIGDIR (default: $PSGREEN_ROOT/figures)."""
import sys, numpy as np, pandas as pd
import os
_DATA = os.environ.get("PSGREEN_ROOT", "/home/max/training")
_FIG = os.environ.get("PSGREEN_FIGDIR", os.path.join(_DATA, "figures"))
os.makedirs(_FIG, exist_ok=True)
sys.path.insert(0, os.path.join(_DATA, "pylibs"))
import pyarrow.parquet as pq
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = _DATA; OUT = _FIG
import os; os.makedirs(OUT, exist_ok=True)
MODELS = ["RF", "SVM", "XGB", "DT", "DNN"]
MLAB = {"RF": "RF", "SVM": "SVM", "XGB": "XGB", "DT": "DT", "DNN": "MLP"}
PLACE = {(0, 0): "RF", (0, 1): "SVM", (0, 2): "XGB", (1, 0): "DT", (1, 1): "DNN"}
BOTTOM = {"XGB", "DT", "DNN"}; LEFT = {"RF", "DT"}
# shared feature-set colors (same as F3's tab10 sampling)
SETS = ["green", "all", "MI", "mRMR", "RFE", "highcard"]
SETLAB = {"green": "PS", "all": "All", "MI": "MI", "mRMR": "mRMR", "RFE": "RFE", "highcard": "High-card"}
CMAP = {s: c for s, c in zip(SETS, plt.cm.tab10(np.linspace(0, 1, len(SETS))))}

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 16, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 13,
    "axes.linewidth": 0.9,
})

def rp(p): return pd.DataFrame(pq.read_table(p).to_pydict())

def new_grid(sharey):
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.6), sharey=sharey)
    return fig, axes

def legend_cell(axes, handles, title):
    ax = axes[1, 2]; ax.axis("off")
    leg = ax.legend(handles=handles, loc="center", frameon=True, edgecolor="#BBBBBB",
                    title=title, title_fontsize=15, handletextpad=0.6, labelspacing=0.9,
                    borderpad=1.1, markerscale=1.1)
    leg._legend_box.align = "left"

def finish(fig, name):
    fig.tight_layout(w_pad=1.1, h_pad=1.3)
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig); print(name, "done")

# ----------------------------- F1 null -----------------------------
def f1():
    df = pd.concat([rp(f"{ROOT}/cache/E1/rows_{m}.parquet") for m in MODELS], ignore_index=True)
    stpr = df.groupby(["model", "set_kind", "set_i", "split"]).tpr.mean().reset_index()
    T = stpr.groupby(["model", "set_kind", "set_i"]).tpr.mean().reset_index()
    fig, axes = new_grid(sharey=True)
    for (r, c), ax in np.ndenumerate(axes):
        model = PLACE.get((r, c))
        if model is None: continue
        rnd = T[(T.model == model) & (T.set_kind == "random")].tpr.values
        card = T[(T.model == model) & (T.set_kind == "cardinality")].tpr.values
        tg = float(T[(T.model == model) & (T.set_kind == "green")].tpr.iloc[0])
        th = float(T[(T.model == model) & (T.set_kind == "highcard")].tpr.iloc[0])
        ax.hist(rnd, bins=28, alpha=0.55, color="#4C78A8")
        ax.hist(card, bins=28, alpha=0.55, color="#F58518")
        ax.axvline(tg, color="#2CA02C", lw=2.6)
        ax.axvline(th, color="#D62728", lw=2.4, ls="--")
        ax.set_title(MLAB[model], pad=4)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        if model in BOTTOM: ax.set_xlabel("mean TPR")
        if model in LEFT: ax.set_ylabel("count")
    handles = [Patch(facecolor="#4C78A8", alpha=0.55, label="Random nulls"),
               Patch(facecolor="#F58518", alpha=0.55, label="Cardinality nulls"),
               Line2D([0], [0], color="#2CA02C", lw=2.6, label="PS"),
               Line2D([0], [0], color="#D62728", lw=2.4, ls="--", label="High-card")]
    legend_cell(axes, handles, "Null test (E1)")
    finish(fig, "F1_null")

# ----------------------------- F2 per-family d -----------------------------
def f2():
    df = pd.concat([rp(f"{ROOT}/cache/E3/rows_{m}.parquet")[["model","set_kind","held_out","m","tpr"]]
                    for m in MODELS], ignore_index=True)
    lvl = df.groupby(["model", "set_kind", "held_out", "m"]).tpr.mean().reset_index()
    summ = lvl.groupby(["model", "set_kind", "held_out"]).tpr.mean().reset_index()
    FAM = sorted(df.held_out.unique()); others = [s for s in SETS if s != "green"]
    rng = np.random.default_rng(0)
    fig, axes = new_grid(sharey=False)
    for (r, c), ax in np.ndenumerate(axes):
        model = PLACE.get((r, c))
        if model is None: continue
        piv = summ[summ.model == model].pivot_table(index="held_out", columns="set_kind", values="tpr").loc[FAM, SETS]
        for j, s in enumerate(others):
            d = piv["green"].values - piv[s].values
            x = j + (rng.random(len(d)) - 0.5) * 0.3
            ax.scatter(x, d, s=42, color=CMAP[s], edgecolors="white", linewidths=0.5, alpha=0.9, zorder=3)
        ax.axhline(0, color="k", lw=1.0, zorder=2)
        ax.set_title(MLAB[model], pad=4)
        ax.set_xticks(range(len(others))); ax.set_xticklabels([SETLAB[s] for s in others], rotation=35, ha="right")
        ax.grid(True, axis="y", color="#ECECEC", lw=0.6, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        if model in LEFT: ax.set_ylabel("PS $-$ set  (per family)")
    handles = [Line2D([0], [0], marker="o", lw=0, markersize=9, markeredgecolor="white",
                      color=CMAP[s], label=SETLAB[s]) for s in others]
    legend_cell(axes, handles, "PS $-$ set (per family)")
    finish(fig, "F2_perfamily_d")

# ----------------------------- F3 TPR vs m -----------------------------
def f3():
    df = pd.concat([rp(f"{ROOT}/cache/E3/rows_{m}.parquet")[["model","set_kind","held_out","m","tpr"]]
                    for m in MODELS], ignore_index=True)
    fig, axes = new_grid(sharey=True)
    for (r, c), ax in np.ndenumerate(axes):
        model = PLACE.get((r, c))
        if model is None: continue
        for s in SETS:
            sub = df[(df.model == model) & (df.set_kind == s)]
            perfam = sub.groupby(["held_out", "m"]).tpr.mean().reset_index()
            means = perfam.groupby("m").tpr.mean(); q1 = perfam.groupby("m").tpr.quantile(0.25); q3 = perfam.groupby("m").tpr.quantile(0.75)
            ax.plot(means.index, means.values, marker="o", ms=3.4, lw=1.7, color=CMAP[s], zorder=3)
            ax.fill_between(means.index, q1.values, q3.values, color=CMAP[s], alpha=0.12, zorder=1)
        ax.set_title(MLAB[model], pad=4); ax.set_xticks(range(1, 8))
        ax.grid(True, color="#ECECEC", lw=0.6, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        if model in BOTTOM: ax.set_xlabel("$m$ (training families)")
        if model in LEFT: ax.set_ylabel("TPR on held-out family")
    handles = [Line2D([0], [0], color=CMAP[s], marker="o", ms=6, lw=2.2, label=SETLAB[s]) for s in SETS]
    handles.append(Patch(facecolor="gray", alpha=0.25, label="IQR over\n8 families"))
    legend_cell(axes, handles, "Feature set")
    finish(fig, "F3_tpr_vs_m")

# ----------------------------- F4 PS per-family slopes -----------------------------
def f4():
    df = pd.concat([rp(f"{ROOT}/cache/E3/rows_{m}.parquet")[["model","set_kind","held_out","m","tpr"]]
                    for m in MODELS], ignore_index=True)
    g = df[df.set_kind == "green"]; mgrid = np.arange(1, 8); PS_C = CMAP["green"]
    fig, axes = new_grid(sharey=True)
    for (r, c), ax in np.ndenumerate(axes):
        model = PLACE.get((r, c))
        if model is None: continue
        sub = g[g.model == model]; fams = sorted(sub.held_out.unique())
        betas = np.array([np.polyfit(mgrid, np.array([sub[(sub.held_out == h) & (sub.m == mm)].tpr.mean() for mm in mgrid]), 1)[0] for h in fams])
        bbar = float(betas.mean())
        ax.scatter(range(len(fams)), betas, s=60, color=PS_C, edgecolors="white", linewidths=0.6, zorder=3)
        ax.axhline(bbar, color="k", ls="--", lw=1.6, zorder=2)
        ax.text(0.03, 0.93, rf"$\bar\beta$={bbar:.4f}", transform=ax.transAxes, va="top", fontsize=12.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC"))
        ax.set_title(MLAB[model], pad=4)
        ax.set_xticks(range(len(fams))); ax.set_xticklabels(fams, rotation=40, ha="right", fontsize=10.5)
        ax.grid(True, axis="y", color="#ECECEC", lw=0.6, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        if model in LEFT: ax.set_ylabel(r"PS slope $\beta_h$ (TPR vs $m$)")
    handles = [Line2D([0], [0], marker="o", lw=0, markersize=10, markeredgecolor="white", color=PS_C,
                      label=r"per-family $\beta_h$"),
               Line2D([0], [0], color="k", ls="--", lw=1.6, label=r"$\bar\beta$ (panel mean)")]
    legend_cell(axes, handles, "Diversity slope")
    finish(fig, "F4_PS_slopes")

f1(); f2(); f3(); f4()
# remove the now-obsolete 1x5 / old 2x3-dup files so F3 is unambiguously the 2x3
for stale in ["F3_tpr_vs_m_2x3.png", "F3_tpr_vs_m_2x3.pdf"]:
    p = f"{OUT}/{stale}"
    if os.path.exists(p): os.remove(p); print("removed", stale)
print("ALL_DONE")
