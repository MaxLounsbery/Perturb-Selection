#!/usr/bin/env python3
"""E3 training-diversity. 254 subsets (non-empty proper, |S|<=7) x 4 seeds. Budget B=smallest family.
Feature sets: Green, All, MI@35, mRMR@35, RFE@35, High-cardinality. Selection computed once per
(S,seed) and cached. Fit once per (S,seed,set,model); score every family h not in S.
Rows -> cache/E3/rows_<model>.parquet."""
import os, sys, json, itertools, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"), os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import concurrent.futures as cf, multiprocessing as mp
import ps_core as C, splits as SP
import cached_experiments as CE

NSEEDS = 4; SETS = ["green", "all", "MI", "mRMR", "RFE", "highcard"]
CDIR = f"{C.ROOT}/cache/E3"; SELDIR = f"{C.ROOT}/cache/selection"
os.makedirs(CDIR, exist_ok=True); os.makedirs(SELDIR, exist_ok=True)
CFG, CODE = C.config_hash(), C.code_version()
SUBSETS = [tuple(sorted(c)) for m in range(1, 8) for c in itertools.combinations(C.FAMILIES, m)]  # 254


def _selpath(S, seed):
    return f"{SELDIR}/E3_{'+'.join(S)}__{seed}.json"


def set_cols(kind, S, seed, train):
    if kind == "green": return C.feat_green()
    if kind == "all": return C.feat_all()
    if kind == "highcard": return C.high_cardinality(train)
    d = json.load(open(_selpath(S, seed)))            # MI/mRMR/RFE rankings (precomputed)
    return d[kind][:35]


# ----------------------------- selection precompute -----------------------------
_FD = None
def _initsel():
    try:
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception:
        pass
    global _FD; _FD = (SP.load_fam_df(), min(len(SP.load_fam_df()[f]) for f in C.FAMILIES))


def _selworker(arg):
    Si, seed = arg; S = SUBSETS[Si]
    if os.path.exists(_selpath(S, seed)):
        return Si, seed
    fam_df, B = _FD
    train, _, _ = SP.diversity_train(fam_df, S, seed, B)
    rk = C.selector_rankings(train, C._rs("E3", f"{'+'.join(S)}|{seed}", "sel"))
    tmp = _selpath(S, seed) + ".tmp"; json.dump({k: v[:50] for k, v in rk.items()}, open(tmp, "w"))
    os.replace(tmp, _selpath(S, seed))
    return Si, seed


def precompute_selection(n_jobs=8):
    todo = [(Si, sd) for Si in range(len(SUBSETS)) for sd in range(NSEEDS) if not os.path.exists(_selpath(SUBSETS[Si], sd))]
    if not todo:
        print("[E3 sel] all cached", flush=True); return
    print(f"[E3 sel] computing {len(todo)} selections", flush=True)
    with cf.ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("fork"), initializer=_initsel) as ex:
        done = 0
        for _ in ex.map(_selworker, todo, chunksize=4):
            done += 1
            if done % 200 == 0: print(f"[E3 sel] {done}/{len(todo)}", flush=True)


# ----------------------------- scoring -----------------------------
_G = None
def _init(model):
    if model == "DNN":
        import dnn_experiment  # noqa
    else:
        try:
            from threadpoolctl import threadpool_limits; threadpool_limits(1)
        except Exception:
            pass
    fam_df = SP.load_fam_df(); B = min(len(fam_df[f]) for f in C.FAMILIES)
    global _G; _G = (fam_df, B, model)


def _work(arg):
    Si, seed, kind = arg; S = SUBSETS[Si]
    fam_df, B, model = _G
    train, ben_ho, _ = SP.diversity_train(fam_df, S, seed, B)
    cols = set_cols(kind, S, seed, train)
    rs = C._rs("E3", f"{'+'.join(S)}|{seed}", model)
    sc = C.scorer(model, C.Xm(train, cols), train["label"].astype(int).values, rs)
    ben = np.asarray(sc(C.Xm(ben_ho, cols)), float)
    sstar, gamma, _, _ = C.op_point(ben)
    ba = int((ben > sstar).sum()); bt = int((ben == sstar).sum())
    rows = []
    for h in [f for f in C.FAMILIES if f not in S]:
        fs = np.asarray(sc(C.Xm(fam_df[h], cols)), float)
        tpr, na, nt = C.tpr_gamma(fs, sstar, gamma)
        rows.append(dict(experiment="E3", S="+".join(S), m=len(S), seed=seed, set_kind=kind, model=model,
                         held_out=h, n_flows_F=len(fs), n_above=na, n_tied=nt, gamma=gamma, tpr=tpr,
                         tpr_hard=C.tpr_hard(fs, sstar), threshold=sstar, benign_n=len(ben),
                         benign_above=ba, benign_tied=bt, fpr_hard=ba / len(ben),
                         tie_adjusted=bool(0.0 < gamma < 1.0),
                         n_train_benign=int((train.label == 0).sum()), n_train_mal=int((train.label == 1).sum()),
                         n_test_benign=len(ben), n_test_mal=len(fs), k=len(cols),
                         config_hash=CFG, code_version=CODE))
    return rows


def run_model(model, n_jobs=None):
    out = f"{CDIR}/rows_{model}.parquet"
    if os.path.exists(out):
        print(f"[E3 {model}] cached", flush=True); return
    work = [(Si, sd, k) for Si in range(len(SUBSETS)) for sd in range(NSEEDS) for k in SETS]
    sm = CE._start_method(model); nj = n_jobs or CE._default_jobs(model)
    print(f"[E3 {model}] {len(work)} units (start={sm} jobs={nj})", flush=True)
    rows = []
    with cf.ProcessPoolExecutor(max_workers=nj, mp_context=mp.get_context(sm), initializer=_init, initargs=(model,)) as ex:
        done = 0
        for rr in ex.map(_work, work, chunksize=4):
            rows.extend(rr); done += 1
            if done % 1000 == 0: print(f"[E3 {model}] {done}/{len(work)}", flush=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"[E3 {model}] wrote {len(rows)} rows -> {out}", flush=True)


if __name__ == "__main__":
    models = sys.argv[1].split(",") if len(sys.argv) > 1 else C.MODELS
    precompute_selection(8)
    for m in models:
        run_model(m)
    print("E3_DONE")
