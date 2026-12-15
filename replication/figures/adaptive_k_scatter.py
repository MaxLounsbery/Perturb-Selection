#!/usr/bin/env python3
"""Scatter (jittered strip) of the adaptive k chosen per selector across the 30 E2 splits.
Source: cache/E2/adaptive_k.parquet. One point per (split, selector); k in {10,20,30,40,50}."""
import sys, numpy as np, pandas as pd
import os
_DATA = os.environ.get("PSGREEN_ROOT", "/home/max/training")
_FIG = os.environ.get("PSGREEN_FIGDIR", os.path.join(_DATA, "figures"))
os.makedirs(_FIG, exist_ok=True)
sys.path.insert(0, os.path.join(_DATA, "pylibs"))
import pyarrow.parquet as pq
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.DataFrame(pq.read_table(os.path.join(_DATA, "cache", "E2", "adaptive_k.parquet")).to_pydict())
OUTDIR = _FIG; import os; os.makedirs(OUTDIR, exist_ok=True)

# fixed order + colors/markers consistent with the m=7 figure
SELS = [("MI", "MI", "#E69F00", "^"), ("mRMR", "mRMR", "#CC79A7", "D"), ("RFE", "RFE", "#D55E00", "v")]
plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "legend.fontsize": 10})
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(7.2, 5.2))
for i, (key, lab, col, mk) in enumerate(SELS):
    k = d[d.selector == key].k.values
    x = i + (rng.random(len(k)) - 0.5) * 0.34      # horizontal jitter
    ax.scatter(x, k, s=60, c=col, marker=mk, edgecolors="white", linewidths=0.7,
               alpha=0.85, zorder=3, label=f"{lab}  (median {int(np.median(k))})")
    med = float(np.median(k))
    ax.plot([i - 0.25, i + 0.25], [med, med], color=col, lw=2.6, zorder=4)  # median bar
    ax.scatter([i], [k.mean()], marker="x", s=70, c="black", zorder=5)       # mean (x)

ax.set_xticks(range(len(SELS))); ax.set_xticklabels([s[1] for s in SELS])
ax.set_yticks([10, 20, 30, 40, 50]); ax.set_ylim(5, 55)
ax.set_xlim(-0.6, len(SELS) - 0.4)
ax.set_xlabel("Selection method (feature set)")
ax.set_ylabel("Adaptive $k$ (features selected)")
ax.set_title("Adaptive $k$ per selector across the 30 selection-comparison splits")
ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.6, zorder=0); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
# single legend in the empty lower-left region
from matplotlib.lines import Line2D
handles = [Line2D([0],[0], marker=mk, color=col, lw=0, markeredgecolor="white",
                  markersize=9, label=f"{lab}  (median {int(d[d.selector==key].k.median())})")
           for key, lab, col, mk in SELS]
handles += [Line2D([0],[0], color="gray", lw=2.6, label="median"),
            Line2D([0],[0], marker="x", color="black", lw=0, label="mean")]
ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.95,
          edgecolor="#CCCCCC", handletextpad=0.4)
fig.tight_layout()
fig.savefig(f"{OUTDIR}/e2_adaptive_k_scatter.png", bbox_inches="tight", dpi=150)
fig.savefig(f"{OUTDIR}/e2_adaptive_k_scatter.pdf", bbox_inches="tight")
print("saved", f"{OUTDIR}/e2_adaptive_k_scatter.png")
print(d.groupby("selector").k.agg(["median","mean","min","max"]).round(2).to_string())
