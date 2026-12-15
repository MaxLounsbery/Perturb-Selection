#!/usr/bin/env python3
"""Produce all E1-E4 tables (CSV + LaTeX booktabs) and figures (PDF+PNG) from cache/ only.
No training here. All metrics in TPR (higher=better). Flags spec df=4 / 4-comparisons vs the
6-set list (uses 6 sets -> Friedman df=5, 5 stage-2 comparisons). Writes results/SUMMARY.md."""
import os, sys, json, itertools, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"), os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs")]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, t as tdist
from statsmodels.stats.multitest import multipletests
ROOT = os.environ.get("PSGREEN_ROOT", "/home/max/training"); RES = f"{ROOT}/results"; os.makedirs(RES, exist_ok=True)
os.makedirs(f"{RES}/exploratory", exist_ok=True)
MODELS = ["RF", "SVM", "XGB", "DT", "DNN"]
CFG = json.load(open(f"{ROOT}/cache/E1/rows_RF.parquet.meta", "r")) if os.path.exists(f"{ROOT}/cache/E1/rows_RF.parquet.meta") else None
WARN = []


def cfg_hash():
    for e in ("E1", "E2", "E3"):
        f = f"{ROOT}/cache/{e}/rows_RF.parquet"
        if os.path.exists(f):
            return pd.read_parquet(f, columns=["config_hash"]).config_hash.iloc[0]
    return "NA"


def booktabs(df, caption, label, fmt=None):
    cols = list(df.columns); fmt = fmt or {}
    s = ["% config_hash=" + cfg_hash(), "\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}",
         f"\\label{{{label}}}", "\\begin{tabular}{" + "l" + "r" * (len(cols) - 1) + "}", "\\toprule",
         " & ".join(str(c) for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        s.append(" & ".join(fmt.get(c, str)(r[c]) if c in fmt else str(r[c]) for c in cols) + " \\\\")
    s += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(s)


def save(df, name, caption, label, fmt=None):
    df.to_csv(f"{RES}/{name}.csv", index=False)
    open(f"{RES}/{name}.tex", "w").write(booktabs(df, caption, label, fmt))
    print(f"[out] {name}: {len(df)} rows")


# ----------------------------- dataset / design -----------------------------
def dataset_table():
    e2 = f"{ROOT}/cache/E2/rbar.json"; rbar = json.load(open(e2))["r_bar"] if os.path.exists(e2) else float("nan")
    per = {"hydra": 1717, "medusa": 3038, "metasploit": 3235, "ncrack": 7752, "nmap": 2366, "paramiko": 3254, "patator": 6153, "sshpass": 2341}
    rows = [dict(item=f, value=v) for f, v in per.items()]
    rows += [dict(item="benign", value=16968), dict(item="B (budget)", value=1717), dict(item="r_bar (E2)", value=round(rbar, 4))]
    save(pd.DataFrame(rows), "T0_dataset", "Dataset and design. Flows per family, benign count, budget B, and $\\bar r$ (mean $n_{te}/n_{tr}$ from E2).", "tab:dataset")


# ----------------------------- E1 null -----------------------------
def e1_tables():
    try:
        df = pd.concat([pd.read_parquet(f"{ROOT}/cache/E1/rows_{m}.parquet") for m in MODELS], ignore_index=True)
    except Exception as e:
        WARN.append(f"E1 not available: {e}"); return
    # split TPR then T per (model,set_kind,set_i)
    stpr = df.groupby(["model", "set_kind", "set_i", "split"]).tpr.mean().reset_index()
    T = stpr.groupby(["model", "set_kind", "set_i"]).tpr.mean().reset_index()
    rows = []
    comp_p = {"green_vs_random": [], "green_vs_card": [], "highcard_vs_random": []}
    for m in MODELS:
        tg = float(T[(T.model == m) & (T.set_kind == "green")].tpr.iloc[0])
        th = float(T[(T.model == m) & (T.set_kind == "highcard")].tpr.iloc[0])
        rnd = T[(T.model == m) & (T.set_kind == "random")].tpr.values
        card = T[(T.model == m) & (T.set_kind == "cardinality")].tpr.values
        # higher TPR = better: green beats a null set if tg > T_i. one-sided p = (1+#{T_i>=tg})/301
        p_gr = (1 + int((rnd >= tg).sum())) / (len(rnd) + 1)
        p_gc = (1 + int((card >= tg).sum())) / (len(card) + 1)
        pg_le = (1 + int((rnd <= th).sum())) / (len(rnd) + 1); pg_ge = (1 + int((rnd >= th).sum())) / (len(rnd) + 1)
        p_hr = min(1.0, 2 * min(pg_le, pg_ge))
        comp_p["green_vs_random"].append(p_gr); comp_p["green_vs_card"].append(p_gc); comp_p["highcard_vs_random"].append(p_hr)
        rows.append(dict(model=m, green_TPR=round(tg, 4), rnd_mean=round(rnd.mean(), 4),
                         rnd_p5=round(np.percentile(rnd, 5), 4), rnd_p50=round(np.percentile(rnd, 50), 4),
                         rnd_p95=round(np.percentile(rnd, 95), 4), green_beats_rnd_pct=round(100 * (tg > rnd).mean(), 1),
                         p_gr=p_gr, card_mean=round(card.mean(), 4), green_beats_card_pct=round(100 * (tg > card).mean(), 1),
                         p_gc=p_gc, highcard_TPR=round(th, 4), p_hr=p_hr))
    out = pd.DataFrame(rows)
    out["p_gr_holm"] = multipletests(comp_p["green_vs_random"], method="holm")[1]
    out["p_gc_holm"] = multipletests(comp_p["green_vs_card"], method="holm")[1]
    out["p_hr_holm"] = multipletests(comp_p["highcard_vs_random"], method="holm")[1]
    for c in ["p_gr_holm", "p_gc_holm", "p_hr_holm"]:
        out[c] = out[c].round(4)
    save(out, "T1_null", "E1 null test (TPR). Green and High-cardinality vs 300 Random / 300 Cardinality-matched null sets; per-comparison Holm across models.", "tab:e1")
    # F1 figure
    fig, axes = plt.subplots(1, 5, figsize=(22, 4), sharey=True)
    for ax, m in zip(axes, MODELS):
        rnd = T[(T.model == m) & (T.set_kind == "random")].tpr.values
        card = T[(T.model == m) & (T.set_kind == "cardinality")].tpr.values
        tg = float(T[(T.model == m) & (T.set_kind == "green")].tpr.iloc[0]); th = float(T[(T.model == m) & (T.set_kind == "highcard")].tpr.iloc[0])
        ax.hist(rnd, bins=30, alpha=0.5, label="Random", color="tab:blue")
        ax.hist(card, bins=30, alpha=0.5, label="Cardinality", color="tab:orange")
        ax.axvline(tg, color="green", lw=2, label="Green"); ax.axvline(th, color="red", lw=2, ls="--", label="High-card")
        ax.set_title(m); ax.set_xlabel("mean TPR")
    axes[0].set_ylabel("count"); axes[-1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{RES}/F1_null.png", dpi=130); fig.savefig(f"{RES}/F1_null.pdf"); plt.close(fig)
    print("[fig] F1_null")


# ----------------------------- E2 selection -----------------------------
def e2_tables():
    try:
        df = pd.concat([pd.read_parquet(f"{ROOT}/cache/E2/rows_{m}.parquet") for m in MODELS], ignore_index=True)
        rbar = json.load(open(f"{ROOT}/cache/E2/rbar.json"))["r_bar"]
    except Exception as e:
        WARN.append(f"E2 not available: {e}"); return
    stpr = df.groupby(["model", "set_kind", "split"]).tpr.mean().reset_index()
    comps = ["MI35", "mRMR35", "RFE35", "MIad", "mRMRad", "RFEad", "highcard"]
    rows = []; pmat = {m: [] for m in MODELS}
    for m in MODELS:
        g = stpr[(stpr.model == m) & (stpr.set_kind == "green")].set_index("split").tpr
        for c in comps:
            o = stpr[(stpr.model == m) & (stpr.set_kind == c)].set_index("split").tpr
            d = (g - o).values; K = len(d); md = float(d.mean()); v = float(d.var(ddof=1))
            if v == 0:
                tval, p = 0.0, 1.0
            else:
                tval = md / np.sqrt((1 / K + rbar) * v); p = float(2 * tdist.sf(abs(tval), df=K - 1))
            pmat[m].append(p)
            rows.append(dict(model=m, vs=c, green_TPR=round(float(g.mean()), 4), set_TPR=round(float(o.mean()), 4),
                             mean_d=round(md, 4), t=round(tval, 3), p=round(p, 4)))
    out = pd.DataFrame(rows)
    hol = {m: multipletests(pmat[m], method="holm")[1] for m in MODELS}
    out["p_holm"] = [round(float(hol[r.model][comps.index(r.vs)]), 4) for _, r in out.iterrows()]
    out["sig"] = out.p_holm < 0.05
    save(out, "T2_selection", "E2 selection-method comparison (TPR). Green vs each set; corrected resampled $t$-test (K=30), Holm $\\times$7 within model. mean\\_d = Green$-$set (positive = Green better).", "tab:e2")
    ak = pd.read_parquet(f"{ROOT}/cache/E2/adaptive_k.parquet")
    adist = ak.groupby("selector").k.agg(["median", "min", "max"]).reset_index()
    save(adist, "T2b_adaptive_k", "E2 adaptive-$k$ distribution per selector (median and range over 30 splits).", "tab:adaptivek")


# ----------------------------- E3 diversity + Friedman + sign-flip -----------------------------
def friedman_midrank(mat):
    # mat: blocks x treatments; returns chi2, p, avg ranks, n_tied_blocks, df
    b, k = mat.shape
    ranks = np.vstack([pd.Series(mat[i]).rank(method="average").values for i in range(b)])
    n_tied = int(sum(len(np.unique(mat[i])) < k for i in range(b)))
    Rj = ranks.sum(axis=0)
    chi2 = 12.0 / (b * k * (k + 1)) * np.sum(Rj ** 2) - 3 * b * (k + 1)
    # tie correction
    C = 0.0
    for i in range(b):
        _, cnts = np.unique(mat[i], return_counts=True); C += np.sum(cnts ** 3 - cnts)
    denom = 1 - C / (b * (k ** 3 - k)) if (b * (k ** 3 - k)) else 1
    chi2 = chi2 / denom if denom else chi2
    from scipy.stats import chi2 as chi2d
    p = float(chi2d.sf(chi2, k - 1))
    return chi2, p, ranks.mean(axis=0), n_tied, k - 1


def signflip(d):
    n = len(d); obs = abs(np.mean(d))
    cnt = sum(1 for s in itertools.product([-1, 1], repeat=n) if abs(np.dot(s, d) / n) >= obs - 1e-15)
    return cnt / (2 ** n)


def e3_tables():
    try:
        df = pd.concat([pd.read_parquet(f"{ROOT}/cache/E3/rows_{m}.parquet") for m in MODELS], ignore_index=True)
    except Exception as e:
        WARN.append(f"E3 not available: {e}"); return
    SETS = ["green", "all", "MI", "mRMR", "RFE", "highcard"]
    # summary per (model,set,h): mean over m of [mean TPR over S,seeds at level m]
    lvl = df.groupby(["model", "set_kind", "held_out", "m"]).tpr.mean().reset_index()
    summ = lvl.groupby(["model", "set_kind", "held_out"]).tpr.mean().reset_index()
    FAM = sorted(df.held_out.unique())
    # T3 mean summary TPR model x set + avg Friedman ranks
    mean_tpr = summ.pivot_table(index="model", columns="set_kind", values="tpr").loc[MODELS, SETS]
    save(mean_tpr.round(4).reset_index(), "T3_diversity_summary", "E3 diversity: mean summary TPR per model $\\times$ feature set (mean over 8 held-out families).", "tab:e3summary")
    fr = []; pvals = []; pivs = {}
    for m in MODELS:
        piv = summ[summ.model == m].pivot_table(index="held_out", columns="set_kind", values="tpr").loc[FAM, SETS]
        pivs[m] = piv
        chi2, p, ranks, ntie, dfree = friedman_midrank(piv.values)   # ranks on TPR: higher TPR -> higher rank
        pvals.append(p)
        fr.append(dict(model=m, chi2=round(chi2, 2), df=dfree, p=p, n_tied_blocks=ntie,
                       **{f"rank_{s}": round(ranks[i], 2) for i, s in enumerate(SETS)}))
    frdf = pd.DataFrame(fr); frdf["p_holm"] = multipletests(pvals, method="holm")[1].round(5); frdf["sig"] = frdf.p_holm < 0.05
    save(frdf, "T4_friedman", "E3 stage-1 Friedman per model (6 feature sets, 8 held-out family blocks, mid-ranks w/ tie correction; Holm $\\times$5). NOTE: spec said df=4/4-comparisons but lists 6 sets, so df=5 / 5 comparisons used. Ranks on TPR (higher rank = higher TPR = better).", "tab:friedman")
    # avg-rank-only companion already inside T4
    # Stage 2 sign-flip for significant models
    sig_models = [r.model for _, r in frdf.iterrows() if r.sig]
    srows = []
    for m in sig_models:
        piv = pivs[m]
        for s in [x for x in SETS if x != "green"]:
            d = (piv["green"].values - piv[s].values)   # positive = green higher TPR
            p = signflip(d); nwin = int((d > 0).sum())
            srows.append(dict(model=m, vs=s, mean_d=round(float(d.mean()), 4), green_higher=f"{nwin}/8",
                              d_min=round(float(d.min()), 4), d_max=round(float(d.max()), 4), p=round(p, 5)))
    if srows:
        sdf = pd.DataFrame(srows)
        sdf["p_holm"] = np.concatenate([multipletests(sdf[sdf.model == m].p.values, method="holm")[1] for m in sig_models]).round(5)
        sdf["sig"] = sdf.p_holm < 0.05
        save(sdf, "T5_signflip", "E3 stage-2 sign-flip (Green vs each set over 8 families; exact; Holm within model). mean\\_d = Green$-$set (positive = Green higher TPR).", "tab:signflip")
    # F3 TPR vs m
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.2), sharey=True)
    cols = plt.cm.tab10(np.linspace(0, 1, len(SETS)))
    for ax, m in zip(axes, MODELS):
        for s, c in zip(SETS, cols):
            # per m: mean over families of (mean tpr over S,seeds at level m), IQR across families
            sub = df[(df.model == m) & (df.set_kind == s)]
            perfam = sub.groupby(["held_out", "m"]).tpr.mean().reset_index()
            means = perfam.groupby("m").tpr.mean(); q1 = perfam.groupby("m").tpr.quantile(0.25); q3 = perfam.groupby("m").tpr.quantile(0.75)
            ax.plot(means.index, means.values, marker="o", ms=3, color=c, label=s)
            ax.fill_between(means.index, q1.values, q3.values, color=c, alpha=0.12)
        ax.set_title(m); ax.set_xlabel("m"); ax.set_xticks(range(1, 8))
    axes[0].set_ylabel("TPR on held-out family"); axes[-1].legend(fontsize=7)
    fig.suptitle("F3: TPR vs m (fixed budget). m=7 has one training subset per held-out family.", y=1.02)
    fig.tight_layout(); fig.savefig(f"{RES}/F3_tpr_vs_m.png", dpi=130); fig.savefig(f"{RES}/F3_tpr_vs_m.pdf", bbox_inches="tight"); plt.close(fig)
    print("[fig] F3_tpr_vs_m")
    # F2 per-family d dot plots for significant models
    if sig_models:
        fig, axes = plt.subplots(1, len(sig_models), figsize=(5 * len(sig_models), 4), squeeze=False)
        for ax, m in zip(axes[0], sig_models):
            piv = pivs[m]
            for j, s in enumerate([x for x in SETS if x != "green"]):
                d = piv["green"].values - piv[s].values
                ax.scatter([j] * len(d), d, alpha=0.6)
            ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(5)); ax.set_xticklabels([x for x in SETS if x != "green"], rotation=45, fontsize=7)
            ax.set_title(m); ax.set_ylabel("Green - set (per family)")
        fig.tight_layout(); fig.savefig(f"{RES}/F2_perfamily_d.png", dpi=130); fig.savefig(f"{RES}/F2_perfamily_d.pdf"); plt.close(fig)
        print("[fig] F2_perfamily_d")


# ----------------------------- E4 table + figure -----------------------------
def e4_outputs():
    f = f"{RES}/E4_slope.csv"
    if not os.path.exists(f):
        WARN.append("E4_slope.csv missing (run analysis/e4_slope.py)"); return
    e4 = pd.read_csv(f)
    save(e4, "T6_diversity_effect", "E4 effect of diversity on Green (TPR). $\\bar\\beta$ = mean per-family slope of TPR vs $m$; permutation test (R=100k), Holm $\\times$5.", "tab:e4")


# ----------------------------- op-point diagnostics -----------------------------
def opdiag():
    rows = []
    for e in ("E1", "E2", "E3"):
        for m in MODELS:
            fp = f"{ROOT}/cache/{e}/rows_{m}.parquet"
            if not os.path.exists(fp): continue
            d = pd.read_parquet(fp)
            u = d.drop_duplicates([c for c in ["split", "S", "seed", "set_kind", "set_i"] if c in d.columns])
            rows.append(dict(experiment=e, model=m, pct_tie_adjusted=round(100 * u.tie_adjusted.mean(), 1),
                             mean_fpr_hard=round(float(u.fpr_hard.mean()), 4), max_fpr_hard=round(float(u.fpr_hard.max()), 4)))
    if rows:
        save(pd.DataFrame(rows), "T7_opdiag", "Operating-point diagnostics per experiment $\\times$ model: \\% runs needing tie-adjustment; mean/max hard-threshold FPR.", "tab:opdiag")


def summary():
    files = sorted(os.listdir(RES))
    md = ["# PS-Green results summary", f"\nconfig_hash = `{cfg_hash()}`\n", "## Files"]
    md += [f"- `{f}`" for f in files if f.endswith((".csv", ".tex", ".png", ".pdf"))]
    md += ["\n## Warnings / deviations"]
    md += [f"- {w}" for w in WARN] if WARN else ["- none"]
    md += ["- Spec says Friedman df=4 and 4 stage-2 comparisons, but lists 6 feature sets (line 89); used **6 sets -> df=5, 5 comparisons** (likely a spec typo).",
           "- E2 uses 7 comparisons (spec) not 6 (paper), per user.",
           "- D1 = flow-level (no interaction grouping; data has no native interaction id).",
           "- code_version is sha256 of ps_green/*.py (env is not a git repo).",
           "- All metrics reported as TPR (=1-FNR); higher is better (user pivot 2026-11-20)."]
    open(f"{RES}/SUMMARY.md", "w").write("\n".join(md) + "\n")
    print("[out] SUMMARY.md")


if __name__ == "__main__":
    dataset_table(); e1_tables(); e2_tables(); e3_tables(); e4_outputs(); opdiag(); summary()
    print("MAKE_OUTPUTS_DONE")
