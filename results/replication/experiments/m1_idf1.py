#!/usr/bin/env python3
"""m=1 analog of m7_idf1: train on ONE family, hold out the other 7. Per single-family training
set S={f}: in-distribution F1 on f's held-out flows + benign (op-point FPR=0.02), and OOD TPR
averaged over the 7 unseen families. 6 E3 feature sets. CSV out."""
import os, sys, json, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"), os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import concurrent.futures as cf, multiprocessing as mp
import ps_core as C, splits as SP
import cached_experiments as CE

NSEEDS = 4
SETS = ["green", "all", "MI", "mRMR", "RFE", "highcard"]
SELDIR = f"{C.ROOT}/cache/selection"
OUT = f"{C.ROOT}/cache/idf1_m1"
os.makedirs(OUT, exist_ok=True)


def _selpath(S, seed): return f"{SELDIR}/E3_{'+'.join(S)}__{seed}.json"


def set_cols(kind, S, seed, train):
    if kind == "green": return C.feat_green()
    if kind == "all": return C.feat_all()
    if kind == "highcard": return C.high_cardinality(train)
    return json.load(open(_selpath(S, seed)))[{"MI": "MI", "mRMR": "mRMR", "RFE": "RFE"}[kind]][:35]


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


def _counts(s, sstar): return int((s > sstar).sum()), int((s == sstar).sum())


def _work(arg):
    f, seed, kind = arg; S = (f,)
    fam_df, B, model = _G
    train, ben_ho, seen_ho = SP.diversity_train(fam_df, S, seed, B)
    cols = set_cols(kind, S, seed, train)
    rs = C._rs("E3", f"{'+'.join(S)}|{seed}", model)
    sc = C.scorer(model, C.Xm(train, cols), train["label"].astype(int).values, rs)
    ben = np.asarray(sc(C.Xm(ben_ho, cols)), float)
    sstar, gamma, _, _ = C.op_point(ben)
    ba, bt = _counts(ben, sstar)
    # in-distribution F1 on family f's held-out flows (may be empty if f is the min-size family)
    if len(seen_ho) == 0:
        f1 = float("nan"); nmal = 0
    else:
        mal = np.asarray(sc(C.Xm(seen_ho, cols)), float); nmal = len(mal)
        ma, mt = _counts(mal, sstar)
        TP = ma + gamma * mt; FP = ba + gamma * bt; FN = nmal - TP
        prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        rec = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    # one row per held-out family h (OOD), sharing f's in-distribution F1
    rows = []
    for h in [x for x in C.FAMILIES if x != f]:
        fs = np.asarray(sc(C.Xm(fam_df[h], cols)), float)
        rows.append(dict(train_family=f, held_out=h, seed=seed, set_kind=kind, model=model,
                         id_f1=float(f1), ood_tpr=float(C.tpr_gamma(fs, sstar, gamma)[0]),
                         n_id_mal=nmal, k=len(cols)))
    return rows


def run_model(model):
    out = f"{OUT}/rows_{model}.csv"
    if os.path.exists(out):
        print(f"[{model}] cached", flush=True); return
    work = [(f, sd, k) for f in C.FAMILIES for sd in range(NSEEDS) for k in SETS]
    sm = CE._start_method(model); nj = CE._default_jobs(model)
    print(f"[{model}] {len(work)} units (start={sm} jobs={nj})", flush=True)
    rows = []
    with cf.ProcessPoolExecutor(max_workers=nj, mp_context=mp.get_context(sm), initializer=_init, initargs=(model,)) as ex:
        for rr in ex.map(_work, work, chunksize=2):
            rows.extend(rr)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[{model}] wrote {len(rows)} rows -> {out}", flush=True)


if __name__ == "__main__":
    for m in C.MODELS:
        run_model(m)
    print("M1IDF1_DONE")
