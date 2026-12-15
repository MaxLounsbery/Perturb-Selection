#!/usr/bin/env python3
"""plan.txt: at m=7, in-distribution F1 vs out-of-distribution TPR, per feature set.
For each held-out family h, S = the other 7 families (one subset), 4 seeds. Fit as in E3,
operating point FPR=0.02 on benign holdout (same s*,gamma). In-distribution test = benign
holdout (neg) + seen_ho = held-out flows of the 7 TRAINING families (pos). F1 at s* (gamma-adjusted).
6 E3 feature sets. CSV out."""
import os, sys, json, itertools, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"), os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import concurrent.futures as cf, multiprocessing as mp
import ps_core as C, splits as SP
import cached_experiments as CE

NSEEDS = 4
SETS = ["green", "all", "MI", "mRMR", "RFE", "highcard"]
SELDIR = f"{C.ROOT}/cache/selection"
OUT = f"{C.ROOT}/cache/idf1_m7"
os.makedirs(OUT, exist_ok=True)
# m=7 subsets: one per held-out family (the complement)
M7 = [(h, tuple(sorted(f for f in C.FAMILIES if f != h))) for h in C.FAMILIES]


def _selpath(S, seed):
    return f"{SELDIR}/E3_{'+'.join(S)}__{seed}.json"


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


def _counts(scores, sstar):
    a = int((scores > sstar).sum()); t = int((scores == sstar).sum()); return a, t


def _work(arg):
    h, seed, kind = arg
    S = tuple(sorted(f for f in C.FAMILIES if f != h))
    fam_df, B, model = _G
    train, ben_ho, seen_ho = SP.diversity_train(fam_df, S, seed, B)
    cols = set_cols(kind, S, seed, train)
    rs = C._rs("E3", f"{'+'.join(S)}|{seed}", model)
    sc = C.scorer(model, C.Xm(train, cols), train["label"].astype(int).values, rs)
    ben = np.asarray(sc(C.Xm(ben_ho, cols)), float)
    sstar, gamma, _, _ = C.op_point(ben)
    # in-distribution malicious test = seen_ho (leftover flows of the 7 training families)
    mal = np.asarray(sc(C.Xm(seen_ho, cols)), float)
    ba, bt = _counts(ben, sstar); ma, mt = _counts(mal, sstar)
    TP = ma + gamma * mt; FP = ba + gamma * bt
    FN = len(mal) - TP
    prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    rec = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    # OOD TPR on the held-out family h (same config), gamma-adjusted -> cross-check vs cache
    fs = np.asarray(sc(C.Xm(fam_df[h], cols)), float)
    ood_tpr, _, _ = C.tpr_gamma(fs, sstar, gamma)
    return dict(held_out=h, seed=seed, set_kind=kind, model=model,
                id_f1=float(f1), id_prec=float(prec), id_rec=float(rec),
                ood_tpr=float(ood_tpr), n_id_mal=len(mal), n_ben=len(ben), k=len(cols))


def run_model(model):
    out = f"{OUT}/rows_{model}.csv"
    if os.path.exists(out):
        print(f"[{model}] cached", flush=True); return
    work = [(h, sd, k) for h in C.FAMILIES for sd in range(NSEEDS) for k in SETS]
    sm = CE._start_method(model); nj = CE._default_jobs(model)
    print(f"[{model}] {len(work)} units (start={sm} jobs={nj})", flush=True)
    rows = []
    with cf.ProcessPoolExecutor(max_workers=nj, mp_context=mp.get_context(sm), initializer=_init, initargs=(model,)) as ex:
        for r in ex.map(_work, work, chunksize=2):
            rows.append(r)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[{model}] wrote {len(rows)} rows -> {out}", flush=True)


if __name__ == "__main__":
    models = sys.argv[1].split(",") if len(sys.argv) > 1 else C.MODELS
    for m in models:
        run_model(m)
    print("M7IDF1_DONE")
