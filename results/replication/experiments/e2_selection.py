#!/usr/bin/env python3
"""E2 selection-method comparison. Splits 0-29 (drawn as E1). Compare Green vs
MI@35, mRMR@35, RFE@35, MI@adaptive, mRMR@adaptive, RFE@adaptive, High-card@35 (7 comparisons).
Selection rankings + adaptive-k computed once per split. Fit per (split,set,model), score held-out
families; split TPR = unweighted mean over held-out families. Rows -> cache/E2/rows_<model>.parquet;
adaptive-k -> cache/E2/adaptive_k.parquet. r-bar (n_te/n_tr) stored per split."""
import os, sys, json, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"), os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import concurrent.futures as cf, multiprocessing as mp
import ps_core as C, splits as SP
import cached_experiments as CE

NSPLITS = 30
SETS = ["green", "highcard", "MI35", "mRMR35", "RFE35", "MIad", "mRMRad", "RFEad"]
CDIR = f"{C.ROOT}/cache/E2"; SELDIR = f"{C.ROOT}/cache/selection"; os.makedirs(CDIR, exist_ok=True)
CFG, CODE = C.config_hash(), C.code_version()


def _selpath(split):
    return f"{SELDIR}/E2_split{split}.json"


def _initsel():
    try:
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception:
        pass
    global _FD; _FD = SP.load_fam_df()


def _selworker(split):
    if os.path.exists(_selpath(split)):
        return split
    seen, unseen, train, ben_ho = SP.random_split(_FD, "E2", split)
    rk = C.selector_rankings(train, C._rs("E2", split, "sel"))
    ad = {}
    for name, order in rk.items():
        k, curve = C.adaptive_k(order, train, C._rs("E2", split, f"ad_{name}"))
        ad[name] = {"k": int(k), "curve": curve}
    out = {"rank": {k: v[:50] for k, v in rk.items()}, "adaptive": ad,
           "n_tr": int(len(train)), "n_te": int(len(ben_ho) + sum(len(_FD[h]) for h in unseen))}
    tmp = _selpath(split) + ".tmp"; json.dump(out, open(tmp, "w")); os.replace(tmp, _selpath(split))
    return split


def precompute_selection(n_jobs=8):
    todo = [s for s in range(NSPLITS) if not os.path.exists(_selpath(s))]
    if not todo:
        print("[E2 sel] all cached", flush=True); return
    print(f"[E2 sel] computing {len(todo)} split selections", flush=True)
    with cf.ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("fork"), initializer=_initsel) as ex:
        for _ in ex.map(_selworker, todo):
            pass


def set_cols(kind, split, train):
    if kind == "green": return C.feat_green()
    if kind == "highcard": return C.high_cardinality(train)
    d = json.load(open(_selpath(split)))
    base = {"MI35": ("MI", 35), "mRMR35": ("mRMR", 35), "RFE35": ("RFE", 35),
            "MIad": ("MI", None), "mRMRad": ("mRMR", None), "RFEad": ("RFE", None)}[kind]
    name, k = base
    if k is None:
        k = d["adaptive"][name]["k"]
    return d["rank"][name][:k]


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


def _work(arg):
    split, kind = arg
    fam_df, spl, model = _G
    seen, unseen, train, ben_ho = spl[split]
    cols = set_cols(kind, split, train)
    rs = C._rs("E2", f"{split}|{kind}", model)
    sc = C.scorer(model, C.Xm(train, cols), train["label"].astype(int).values, rs)
    ben = np.asarray(sc(C.Xm(ben_ho, cols)), float)
    sstar, gamma, _, _ = C.op_point(ben)
    ba = int((ben > sstar).sum()); bt = int((ben == sstar).sum())
    rows = []
    for h in unseen:
        fs = np.asarray(sc(C.Xm(fam_df[h], cols)), float)
        tpr, na, nt = C.tpr_gamma(fs, sstar, gamma)
        rows.append(dict(experiment="E2", split=split, set_kind=kind, model=model, held_out=h,
                         n_flows_F=len(fs), n_above=na, n_tied=nt, gamma=gamma, tpr=tpr,
                         tpr_hard=C.tpr_hard(fs, sstar), threshold=sstar, benign_n=len(ben),
                         benign_above=ba, benign_tied=bt, fpr_hard=ba / len(ben),
                         tie_adjusted=bool(0.0 < gamma < 1.0), k=len(cols),
                         config_hash=CFG, code_version=CODE))
    return rows


def run_model(model, n_jobs=None):
    out = f"{CDIR}/rows_{model}.parquet"
    if os.path.exists(out):
        print(f"[E2 {model}] cached", flush=True); return
    work = [(s, k) for s in range(NSPLITS) for k in SETS]
    sm = CE._start_method(model); nj = n_jobs or CE._default_jobs(model)
    print(f"[E2 {model}] {len(work)} units", flush=True)
    rows = []
    with cf.ProcessPoolExecutor(max_workers=nj, mp_context=mp.get_context(sm), initializer=_init, initargs=(model,)) as ex:
        for rr in ex.map(_work, work, chunksize=2):
            rows.extend(rr)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"[E2 {model}] wrote {len(rows)} rows", flush=True)


def dump_adaptive():
    rows = []
    for s in range(NSPLITS):
        d = json.load(open(_selpath(s)))
        for name in ("MI", "mRMR", "RFE"):
            rows.append(dict(split=s, selector=name, k=d["adaptive"][name]["k"]))
    pd.DataFrame(rows).to_parquet(f"{CDIR}/adaptive_k.parquet", index=False)
    # r-bar
    nt = np.array([json.load(open(_selpath(s)))["n_te"] / json.load(open(_selpath(s)))["n_tr"] for s in range(NSPLITS)])
    json.dump({"r_bar": float(nt.mean())}, open(f"{CDIR}/rbar.json", "w"))
    print(f"[E2] r_bar={nt.mean():.4f}", flush=True)


if __name__ == "__main__":
    models = sys.argv[1].split(",") if len(sys.argv) > 1 else C.MODELS
    precompute_selection(8)
    dump_adaptive()
    for m in models:
        run_model(m)
    print("E2_DONE")
