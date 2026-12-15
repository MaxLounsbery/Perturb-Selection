#!/usr/bin/env python3
"""E3 diversity run for adaptive-k MI/mRMR/RFE (not in original E3 cache, which used k=35).
Phase A: adaptive-k per (subset,seed,selector) from the cached E3 rankings -> JSON cache.
Phase B: fit per (subset,seed,selector,model), score held-out families -> CSV rows.
Mirrors e3_diversity.py exactly (same splits, budget B, op-point, tpr_gamma). CSV out (parquet
write is broken by a pandas/pyarrow patch clash in this venv)."""
import os, sys, json, itertools, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"), os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import concurrent.futures as cf, multiprocessing as mp
import ps_core as C, splits as SP
import cached_experiments as CE

NSEEDS = 4
SELSETS = {"MIad": "MI", "mRMRad": "mRMR", "RFEad": "RFE"}
SELDIR = f"{C.ROOT}/cache/selection"
ADKDIR = f"{SELDIR}"                         # adaptive-k json cached here as E3adk_*.json
OUT = f"{C.ROOT}/cache/E3_adaptive"
os.makedirs(OUT, exist_ok=True)
SUBSETS = [tuple(sorted(c)) for m in range(1, 8) for c in itertools.combinations(C.FAMILIES, m)]  # 254


def _selpath(S, seed):
    return f"{SELDIR}/E3_{'+'.join(S)}__{seed}.json"


def _adkpath(S, seed):
    return f"{ADKDIR}/E3adk_{'+'.join(S)}__{seed}.json"


# ----------------------------- Phase A: adaptive-k -----------------------------
_FD = None
def _initadk():
    try:
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception:
        pass
    global _FD
    fam_df = SP.load_fam_df(); B = min(len(fam_df[f]) for f in C.FAMILIES)
    _FD = (fam_df, B)


def _adkworker(arg):
    Si, seed = arg; S = SUBSETS[Si]
    if os.path.exists(_adkpath(S, seed)):
        return Si, seed
    fam_df, B = _FD
    train, _, _ = SP.diversity_train(fam_df, S, seed, B)
    rk = json.load(open(_selpath(S, seed)))
    out = {}
    for name in ("MI", "mRMR", "RFE"):
        k, _curve = C.adaptive_k(rk[name], train, C._rs("E3", f"{'+'.join(S)}|{seed}", f"adk_{name}"))
        out[name] = int(k)
    tmp = _adkpath(S, seed) + ".tmp"; json.dump(out, open(tmp, "w")); os.replace(tmp, _adkpath(S, seed))
    return Si, seed


def precompute_adk(n_jobs=8):
    todo = [(Si, sd) for Si in range(len(SUBSETS)) for sd in range(NSEEDS) if not os.path.exists(_adkpath(SUBSETS[Si], sd))]
    if not todo:
        print("[adk] all cached", flush=True); return
    print(f"[adk] computing {len(todo)} adaptive-k sets", flush=True)
    with cf.ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("fork"), initializer=_initadk) as ex:
        done = 0
        for _ in ex.map(_adkworker, todo, chunksize=4):
            done += 1
            if done % 200 == 0: print(f"[adk] {done}/{len(todo)}", flush=True)


# ----------------------------- Phase B: score -----------------------------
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
    Si, seed, setkey = arg; S = SUBSETS[Si]; name = SELSETS[setkey]
    fam_df, B, model = _G
    train, ben_ho, _ = SP.diversity_train(fam_df, S, seed, B)
    k = json.load(open(_adkpath(S, seed)))[name]
    cols = json.load(open(_selpath(S, seed)))[name][:k]
    rs = C._rs("E3", f"{'+'.join(S)}|{seed}", model)
    sc = C.scorer(model, C.Xm(train, cols), train["label"].astype(int).values, rs)
    ben = np.asarray(sc(C.Xm(ben_ho, cols)), float)
    sstar, gamma, _, _ = C.op_point(ben)
    rows = []
    for h in [f for f in C.FAMILIES if f not in S]:
        fs = np.asarray(sc(C.Xm(fam_df[h], cols)), float)
        tpr, na, nt = C.tpr_gamma(fs, sstar, gamma)
        rows.append(dict(m=len(S), seed=seed, set_kind=setkey, model=model, held_out=h,
                         tpr=tpr, k=len(cols)))
    return rows


def run_model(model):
    out = f"{OUT}/rows_{model}.csv"
    if os.path.exists(out):
        print(f"[{model}] cached", flush=True); return
    work = [(Si, sd, k) for Si in range(len(SUBSETS)) for sd in range(NSEEDS) for k in SELSETS]
    sm = CE._start_method(model); nj = CE._default_jobs(model)
    print(f"[{model}] {len(work)} units (start={sm} jobs={nj})", flush=True)
    rows = []
    with cf.ProcessPoolExecutor(max_workers=nj, mp_context=mp.get_context(sm), initializer=_init, initargs=(model,)) as ex:
        done = 0
        for rr in ex.map(_work, work, chunksize=4):
            rows.extend(rr); done += 1
            if done % 1000 == 0: print(f"[{model}] {done}/{len(work)}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[{model}] wrote {len(rows)} rows -> {out}", flush=True)


if __name__ == "__main__":
    models = sys.argv[1].split(",") if len(sys.argv) > 1 else C.MODELS
    precompute_adk(8)
    for m in models:
        run_model(m)
    print("E3ADK_DONE")
