#!/usr/bin/env python3
"""Extra E2 comparison: Green vs All (full 83-feature pool) on the SAME 30 E2 random splits.
Mirrors e2_selection._work with kind='all'. Writes per-split All TPR to a temp parquet, then
computes the corrected resampled paired t-test (K=30, r-bar from E2) and Holm-across-8, and
prints a combined table matching the pasted selection table."""
import os, sys, json, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"), os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import concurrent.futures as cf, multiprocessing as mp
import ps_core as C, splits as SP
import cached_experiments as CE
from scipy.stats import t as tdist
from statsmodels.stats.multitest import multipletests

NSPLITS = 30
ROOT = C.ROOT
OUT = f"{C.ROOT}/cache/E2_all"
os.makedirs(OUT, exist_ok=True)

_G = None
def _init(model):
    if model == "DNN":
        import dnn_experiment  # noqa
    else:
        try:
            from threadpoolctl import threadpool_limits; threadpool_limits(1)
        except Exception:
            pass
    fam_df = SP.load_fam_df()
    spl = {s: SP.random_split(fam_df, "E2", s) for s in range(NSPLITS)}
    global _G; _G = (fam_df, spl, model)

def _work(split):
    fam_df, spl, model = _G
    seen, unseen, train, ben_ho = spl[split]
    cols = C.feat_all()
    rs = C._rs("E2", f"{split}|all", model)
    sc = C.scorer(model, C.Xm(train, cols), train["label"].astype(int).values, rs)
    ben = np.asarray(sc(C.Xm(ben_ho, cols)), float)
    sstar, gamma, _, _ = C.op_point(ben)
    tprs = []
    for h in unseen:
        fs = np.asarray(sc(C.Xm(fam_df[h], cols)), float)
        tpr, _, _ = C.tpr_gamma(fs, sstar, gamma)
        tprs.append(tpr)
    return split, float(np.mean(tprs))

def run_model(model):
    out = f"{OUT}/all_{model}.csv"
    if os.path.exists(out):
        return pd.read_csv(out)
    sm = CE._start_method(model); nj = CE._default_jobs(model)
    print(f"[All {model}] 30 splits (start={sm} jobs={nj})", flush=True)
    rows = []
    with cf.ProcessPoolExecutor(max_workers=nj, mp_context=mp.get_context(sm), initializer=_init, initargs=(model,)) as ex:
        for split, tpr in ex.map(_work, range(NSPLITS)):
            rows.append(dict(model=model, split=split, tpr=tpr))
    d = pd.DataFrame(rows); d.to_csv(out, index=False)
    print(f"[All {model}] done", flush=True)
    return d

def main():
    models = C.MODELS
    allp = pd.concat([run_model(m) for m in models], ignore_index=True)
    allp = allp.rename(columns={"tpr": "all_tpr"})
    rbar = json.load(open(f"{ROOT}/cache/E2/rbar.json"))["r_bar"]
    # Green per-split TPR from E2 cache
    gdf = pd.concat([pd.read_parquet(f"{ROOT}/cache/E2/rows_{m}.parquet") for m in models], ignore_index=True)
    gstpr = gdf[gdf.set_kind == "green"].groupby(["model", "split"]).tpr.mean().reset_index()
    # also recompute the 7 existing comparisons' raw p to feed Holm-across-8
    comps = ["MI35", "mRMR35", "RFE35", "MIad", "mRMRad", "RFEad", "highcard"]
    sstpr = gdf.groupby(["model", "set_kind", "split"]).tpr.mean().reset_index()
    rows = []
    for m in models:
        g = gstpr[gstpr.model == m].set_index("split").tpr
        praw = []
        # existing 7
        for c in comps:
            o = sstpr[(sstpr.model == m) & (sstpr.set_kind == c)].set_index("split").tpr
            dd = (g - o).values; K = len(dd); md = dd.mean(); v = dd.var(ddof=1)
            tval = 0.0 if v == 0 else md / np.sqrt((1/K + rbar) * v)
            p = 1.0 if v == 0 else float(2 * tdist.sf(abs(tval), df=K-1))
            praw.append(p)
        # All
        o = allp[allp.model == m].set_index("split").all_tpr.reindex(g.index)
        dd = (g - o).values; K = len(dd); md = float(dd.mean()); v = float(dd.var(ddof=1))
        tval = 0.0 if v == 0 else md / np.sqrt((1/K + rbar) * v)
        p = 1.0 if v == 0 else float(2 * tdist.sf(abs(tval), df=K-1))
        praw.append(p)
        holm8 = multipletests(praw, method="holm")[1]
        rows.append(dict(model=m, green=float(g.mean()), all=float(o.mean()),
                         d=md, t=tval, p=p, p_holm8=float(holm8[-1])))
    res = pd.DataFrame(rows)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print("\n=== Green vs All (E2 setting, K=30) ===")
    print(res.to_string(index=False))
    print("\nr_bar =", rbar)
    print("ALL_DONE")

if __name__ == "__main__":
    main()
