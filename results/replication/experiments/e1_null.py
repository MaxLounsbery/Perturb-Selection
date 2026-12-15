#!/usr/bin/env python3
"""E1 null test. Splits 0-9: n_train~U{2,3,4} training families, hold out the rest; benign 80/20.
Feature sets: Green, High-cardinality, 300 Random, 300 Cardinality-matched (Random/Cardinality
drawn PER SPLIT -> approach='per_split'). One fit per (split, set, model); score every held-out
family. Writes one row per (split,set,model,held-out family) to cache/E1/rows_<model>.parquet."""
import os, sys, json, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"), os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import concurrent.futures as cf, multiprocessing as mp
import ps_core as C, splits as SP
import cached_experiments as CE

NSPLITS = 10; NNULL = 300
CDIR = f"{C.ROOT}/cache/E1"; os.makedirs(CDIR, exist_ok=True)
CFG, CODE = C.config_hash(), C.code_version()


def set_cols(kind, i, train, split):
    if kind == "green": return C.feat_green()
    if kind == "highcard": return C.high_cardinality(train)
    if kind == "random": return C.random_set(C.rng("E1", split, f"random_{i}"))
    if kind == "cardinality": return C.cardinality_matched(train, C._rs("E1", split, f"card_{i}"))
    raise ValueError(kind)


def units():
    u = [("green", -1), ("highcard", -1)]
    u += [("random", i) for i in range(NNULL)] + [("cardinality", i) for i in range(NNULL)]
    return u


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
    # precompute the 10 splits (seen/unseen/train/ben_ho) once per worker
    spl = {}
    for s in range(NSPLITS):
        spl[s] = SP.random_split(fam_df, "E1", s)
    global _G; _G = (fam_df, spl, model)


def _work(arg):
    split, kind, i = arg
    fam_df, spl, model = _G
    seen, unseen, train, ben_ho = spl[split]
    cols = set_cols(kind, i, train, split)
    rs = C._rs("E1", f"{split}|{kind}|{i}", model)
    sc = C.scorer(model, C.Xm(train, cols), train["label"].astype(int).values, rs)
    ben = np.asarray(sc(C.Xm(ben_ho, cols)), float)
    sstar, gamma, nab, neq = C.op_point(ben)
    benign_above = int((ben > sstar).sum()); benign_tied = int((ben == sstar).sum())
    fpr_hard = benign_above / len(ben)
    rows = []
    for h in unseen:
        fs = np.asarray(sc(C.Xm(fam_df[h], cols)), float)
        tpr, na, nt = C.tpr_gamma(fs, sstar, gamma)
        rows.append(dict(experiment="E1", split=split, set_kind=kind, set_i=i, model=model, held_out=h,
                         n_flows_F=len(fs), n_above=na, n_tied=nt, gamma=gamma,
                         tpr=tpr, tpr_hard=C.tpr_hard(fs, sstar), threshold=sstar,
                         benign_n=len(ben), benign_above=benign_above, benign_tied=benign_tied,
                         fpr_hard=fpr_hard, tie_adjusted=bool(0.0 < gamma < 1.0),
                         n_train_benign=int((train.label == 0).sum()), n_train_mal=int((train.label == 1).sum()),
                         n_test_benign=len(ben), n_test_mal=len(fs),
                         k=len(cols), config_hash=CFG, code_version=CODE))
    return rows


def run_model(model, n_jobs=None):
    out = f"{CDIR}/rows_{model}.parquet"
    if os.path.exists(out):
        print(f"[E1 {model}] cached", flush=True); return
    work = [(s, k, i) for s in range(NSPLITS) for (k, i) in units()]
    sm = CE._start_method(model); nj = n_jobs or CE._default_jobs(model)
    print(f"[E1 {model}] {len(work)} units (start={sm} jobs={nj})", flush=True)
    rows = []
    with cf.ProcessPoolExecutor(max_workers=nj, mp_context=mp.get_context(sm),
                                initializer=_init, initargs=(model,)) as ex:
        done = 0
        for rr in ex.map(_work, work, chunksize=4):
            rows.extend(rr); done += 1
            if done % 500 == 0: print(f"[E1 {model}] {done}/{len(work)}", flush=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"[E1 {model}] wrote {len(rows)} rows -> {out}", flush=True)


if __name__ == "__main__":
    models = sys.argv[1].split(",") if len(sys.argv) > 1 else C.MODELS
    for m in models:
        run_model(m)
    print("E1_DONE")
