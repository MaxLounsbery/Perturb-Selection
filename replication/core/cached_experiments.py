#!/usr/bin/env python3
"""
cached_experiments.py — re-run the null + cross-set t-tests at a configurable fixed FPR,
PARALLEL and one model family at a time, while CACHING every per-flow score so that any
FUTURE FPR is a sub-second re-threshold (no retraining ever again).

Why: a model fit depends only on (train, cols, seed) -- NOT on the FPR. Only the threshold
(quantile of benign-holdout scores) and the miss-count depend on FPR. So we fit once, cache
the raw scores, and evaluate at any operating point.

Correctness (paramount):
  * Resamples built from the SAME seeds as the serial engine
      null : 3000 .. 3000+Kn-1      ttest: 2000 .. 2000+K-1
    via E.make_resample  => identical seen/unseen partition, identical 705-flow benign
    holdout, identical 80/20 row splits.
  * Null random subsets drawn from the SAME rng(777) sequence, same order, same k=|green_live|.
  * All feature-sets within an experiment share the identical resamples (fully PAIRED).
  * fnr_at() uses the exact same rule as ood_experiment.eval_set:
        thr = quantile(benign_scores, 1-fpr);  missed = score < thr;  macro over families.
  * Every score array is finite-checked at fit time; null/ttest reducers range/length-check.
  * BUILT-IN PROOF: re-thresholding the cache at fpr=0.05 must reproduce the original stored
    revamped/null_fpr05 and revamped/ood_fpr05 results bit-for-bit (see --validate).

Parallel safety:
  * DNN -> spawn start-method + its own CUDA context per worker (CUDA cannot fork); the
    parallel entry points live under `if __name__ == "__main__"` (spawn re-imports this module).
  * CPU models -> fork + inner threads pinned to 1.
  * Each worker writes its OWN npz cache file (distinct path) and returns only small FNR
    vectors, so no giant arrays cross the IPC boundary.

Layout (single umbrella dir):
  revamped/cache/scores/<model>/<exp>/<set>.npz    # raw per-flow scores
       keys: meta__seeds, meta__cols, r{r}__ben, r{r}__fam__{family}
  revamped/cache/results/fpr{pct}/null/<model>_null.csv (+ _dist)
  revamped/cache/results/fpr{pct}/ood/<model>/significance_all.csv (+ per-pair)
  revamped/cache/results/fpr{pct}/family/<model>_<set>.csv

Usage (guarded for spawn):
  PYTHONPATH=/home/max/training/pylibs python cached_experiments.py <MODEL> null  [N] [Kn]
  PYTHONPATH=/home/max/training/pylibs python cached_experiments.py <MODEL> ttest [K]
  PYTHONPATH=/home/max/training/pylibs python cached_experiments.py <MODEL> both  [N] [Kn] [K]
  PYTHONPATH=/home/max/training/pylibs python cached_experiments.py <MODEL> validate   # cache@0.05 vs stored
  FPRS env (comma list) overrides the evaluated FPRs (default "0.02,0.05").
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import concurrent.futures as cf
import multiprocessing as mp
import ood_experiment as E

CACHE_DIR   = os.path.join(E.HERE, "cache")
SCORES_ROOT = os.path.join(CACHE_DIR, "scores")
RESULTS_ROOT = os.path.join(CACHE_DIR, "results")
DEFAULT_FPRS = [float(x) for x in os.environ.get("FPRS", "0.02,0.05").split(",")]


def _start_method(model):
    return "spawn" if model == "DNN" else "fork"   # CUDA cannot be inherited across fork


def _default_jobs(model):
    if "NJOBS" in os.environ:
        return int(os.environ["NJOBS"])
    return 6 if model == "DNN" else min(8, (os.cpu_count() or 8))


def _fpr_tag(fpr):
    return f"{round(fpr*100):02d}"   # 0.02 -> "02", 0.05 -> "05"


# ----------------------------- scoring / FNR -----------------------------
def compute_scores(model, cols, resample, seed):
    """Fit model on the resample's train with `cols`; return (ben_scores, {family: scores}).
    Raises on any non-finite score (error-catching)."""
    seen, unseen, train, ben_ho, held = resample
    Xtr = E.Xm(train, cols)
    ytr = train["label"].astype(int).values
    sc, _ = E.scorer(model, Xtr, ytr, seed)
    ben = np.asarray(sc(E.Xm(ben_ho, cols)), dtype=np.float64)
    if not np.isfinite(ben).all():
        raise ValueError(f"non-finite benign scores (model={model}, seed={seed})")
    fam = {}
    for f, g in held.items():
        s = np.asarray(sc(E.Xm(g, cols)), dtype=np.float64)
        if not np.isfinite(s).all():
            raise ValueError(f"non-finite scores (family={f}, model={model}, seed={seed})")
        fam[f] = s
    return ben, fam


def fnr_at(ben, fam, fpr):
    """Macro FNR over unseen families at operating point FPR=fpr. EXACT match to
    ood_experiment.eval_set: thr = quantile(benign, 1-fpr); missed = score < thr."""
    thr = float(np.quantile(ben, 1.0 - fpr))
    return float(np.mean([float((np.asarray(s) < thr).mean()) for s in fam.values()]))


def family_counts_at(ben, fam, fpr):
    """Per-family (n, missed) at FPR=fpr for the missed-flow tables."""
    thr = float(np.quantile(ben, 1.0 - fpr))
    return {f: (len(s), int((np.asarray(s) < thr).sum())) for f, s in fam.items()}


# ----------------------------- cache io -----------------------------
def _npz_path(model, exp, setid):
    d = os.path.join(SCORES_ROOT, model, exp)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{setid}.npz")


def save_cache(model, exp, setid, cols, seeds, per_res):
    # float64, NOT float32: SVM decision_function / XGB+DNN sigmoid probs are continuous,
    # and float32 rounding near the quantile threshold can flip a borderline flow (one flow
    # in a small family like nmap ~= 0.6% FNR). The cache must preserve the exact scores so
    # that re-thresholding at ANY future FPR reproduces the true float64 computation.
    arrs = {"meta__seeds": np.asarray(list(seeds), dtype=np.int64),
            "meta__cols":  np.asarray(list(cols))}   # unicode dtype -> no pickle
    for r, (ben, fam) in enumerate(per_res):
        arrs[f"r{r}__ben"] = np.asarray(ben, dtype=np.float64)
        for f, s in fam.items():
            arrs[f"r{r}__fam__{f}"] = np.asarray(s, dtype=np.float64)
    tmp = _npz_path(model, exp, setid) + ".tmp.npz"
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, _npz_path(model, exp, setid))   # atomic: no half-written cache files


def load_cache(model, exp, setid):
    z = np.load(_npz_path(model, exp, setid))
    seeds = z["meta__seeds"]
    per_res = []
    r = 0
    while f"r{r}__ben" in z.files:
        ben = z[f"r{r}__ben"]
        pre = f"r{r}__fam__"
        fam = {k[len(pre):]: z[k] for k in z.files if k.startswith(pre)}
        per_res.append((ben, fam))
        r += 1
    return seeds, per_res


# ----------------------------- parallel worker -----------------------------
_G = None
def _init(seeds, model, exp, fprs):
    if model == "DNN":
        import dnn_experiment  # noqa: F401  (patches E.scorer to torch/GPU; builds worker CUDA ctx)
    else:
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(1)
        except Exception:
            pass
    df = E.load_all()
    fam_df = {f: df[df.family == f].reset_index(drop=True) for f in E.FAMILIES + ["benign"]}
    resamps = [E.make_resample(fam_df, s) for s in seeds]
    global _G
    _G = (resamps, list(seeds), model, exp, list(fprs))


def _work(arg):
    """Fit+score every resample for one feature-set, cache to disk, return per-resample
    FNR vectors at each FPR (vectors so the paired t-test can use them)."""
    setid, cols = arg
    resamps, seeds, model, exp, fprs = _G
    per_res = None
    if os.path.exists(_npz_path(model, exp, setid)):            # cache-aware: resume, don't refit
        try:
            cs, per_res = load_cache(model, exp, setid)
            if len(per_res) != len(seeds) or list(cs) != list(seeds):
                per_res = None                                  # shape/seed mismatch -> recompute
        except Exception:
            per_res = None
    if per_res is None:
        per_res = [compute_scores(model, list(cols), res, seed) for res, seed in zip(resamps, seeds)]
        save_cache(model, exp, setid, cols, seeds, per_res)
    out = {fpr: [fnr_at(ben, fam, fpr) for (ben, fam) in per_res] for fpr in fprs}
    return setid, out


# ----------------------------- result writers -----------------------------
def _write_null_result(model, fpr, g_fnr, nf, N):
    out = os.path.join(RESULTS_ROOT, f"fpr{_fpr_tag(fpr)}", "null")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame({"subset": range(N), "FNR": nf}).to_csv(os.path.join(out, f"{model}_null_dist.csv"), index=False)
    p_fnr = (np.sum(nf <= g_fnr) + 1) / (N + 1)
    pct = float(np.mean(nf > g_fnr) * 100)
    summ = [{"metric": f"FNR@FPR{fpr:g}", "green": round(g_fnr, 4), "null_mean": round(nf.mean(), 4),
             "null_sd": round(nf.std(ddof=1), 4), "null_p05": round(np.percentile(nf, 5), 4),
             "null_p50": round(np.percentile(nf, 50), 4), "null_p95": round(np.percentile(nf, 95), 4),
             "green_beats_pct": round(pct, 1), "empirical_p": round(p_fnr, 4),
             "green_sig_better": ("yes" if p_fnr < 0.05 else "no")}]
    pd.DataFrame(summ).to_csv(os.path.join(out, f"{model}_null.csv"), index=False)
    return summ[0]


def _write_ttest_result(model, fpr, perset, K):
    out = os.path.join(RESULTS_ROOT, f"fpr{_fpr_tag(fpr)}", "ood", model)
    os.makedirs(out, exist_ok=True)
    PAIRS = [("green", "all"), ("green", "green+yellow"), ("green+yellow", "all")]
    rows_raw = []
    for a, b in PAIRS:
        A, B = np.array(perset[a]), np.array(perset[b])
        md, t, p = E.ctest(A - B)
        rows_raw.append((a, b, A, B, md, t, p))
    p_holm = E.holm([r[6] for r in rows_raw])
    rows = []
    for (a, b, A, B, md, t, p), ph in zip(rows_raw, p_holm):
        row = {"set1": a, "set2": b, "metric": f"FNR@FPR{fpr:g}", "K": K,
               "set1_mean": round(A.mean(), 4), "set1_sd": round(A.std(ddof=1), 4),
               "set2_mean": round(B.mean(), 4), "set2_sd": round(B.std(ddof=1), 4),
               "diff": round(md, 4), "t": (round(t, 3) if np.isfinite(t) else t),
               "p": round(p, 4), "p_holm": round(float(ph), 4), "sig": ("yes" if ph < 0.05 else "no")}
        rows.append(row)
        pd.DataFrame([row]).to_csv(os.path.join(out, f"significance_{a}_{b}.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out, "significance_all.csv"), index=False)
    return rows


def _write_family_table(model, fpr, setid="green", exp="null"):
    """Per-family missed-flow table at FPR=fpr, summed over the cached resamples of `setid`."""
    seeds, per_res = load_cache(model, exp, setid)
    agg = {}
    for ben, fam in per_res:
        for f, (n, missed) in family_counts_at(ben, fam, fpr).items():
            tu, fl, ms = agg.get(f, (0, 0, 0))
            agg[f] = (tu + 1, fl + n, ms + missed)
    rows = [{"family": f, "times_unseen": tu, "flows": fl, "missed": ms,
             "miss_rate": (ms / fl if fl else 0.0), "model": model, "set": setid}
            for f, (tu, fl, ms) in agg.items()]
    R = pd.DataFrame(rows).sort_values("missed", ascending=False)
    out = os.path.join(RESULTS_ROOT, f"fpr{_fpr_tag(fpr)}", "family")
    os.makedirs(out, exist_ok=True)
    R.to_csv(os.path.join(out, f"{model}_{setid.replace('+', '_')}.csv"), index=False)
    macro = float(np.mean([fnr_at(ben, fam, fpr) for ben, fam in per_res]))
    return R, macro


# ----------------------------- drivers -----------------------------
def run_null_cached(model, fprs=None, N=300, Kn=10, n_jobs=None):
    fprs = list(fprs or DEFAULT_FPRS)
    n_jobs = n_jobs or _default_jobs(model)
    df = E.load_all()
    allf = E.read_set("all"); green = E.read_set("green")
    const = [f for f in allf if pd.to_numeric(df[f], errors="coerce").nunique(dropna=True) <= 1]
    live = [f for f in allf if f not in const]
    green_live = [f for f in green if f not in const]
    k = len(green_live)
    seeds = list(range(3000, 3000 + Kn))
    rng = np.random.default_rng(777)
    subsets = [("green", list(green))] + \
              [(f"{i:04d}", list(rng.choice(live, k, replace=False))) for i in range(N)]
    sm = _start_method(model); ctx = mp.get_context(sm)
    print(f"[{model} null-cache] const={len(const)} live={len(live)} green_live={k} "
          f"N={N} Kn={Kn} jobs={n_jobs} start={sm} fprs={fprs}", flush=True)
    with cf.ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx,
                                initializer=_init, initargs=(seeds, model, "null", fprs)) as ex:
        res = dict(ex.map(_work, subsets, chunksize=2))
    assert "green" in res and all(f"{i:04d}" in res for i in range(N)), "missing subset results"
    for fpr in fprs:
        g = float(np.mean(res["green"][fpr]))
        nf = np.array([float(np.mean(res[f"{i:04d}"][fpr])) for i in range(N)])
        assert len(nf) == N and np.isfinite(nf).all() and (nf >= 0).all() and (nf <= 1).all(), "null vector invalid"
        s = _write_null_result(model, fpr, g, nf, N)
        print(f"[{model} null-cache] FPR={fpr:g}  green={g:.4f}  empirical_p={s['empirical_p']}", flush=True)
    return res


def run_ttests_cached(model, fprs=None, K=20, n_jobs=None):
    fprs = list(fprs or DEFAULT_FPRS)
    n_jobs = n_jobs or _default_jobs(model)
    SETS = ["green", "green+yellow", "all"]
    cols = {s: E.read_set(s) for s in SETS}
    seeds = list(range(2000, 2000 + K))
    subsets = [(s, list(cols[s])) for s in SETS]
    sm = _start_method(model); ctx = mp.get_context(sm)
    print(f"[{model} ttest-cache] K={K} jobs={min(n_jobs,3)} start={sm} fprs={fprs}", flush=True)
    with cf.ProcessPoolExecutor(max_workers=min(n_jobs, 3), mp_context=ctx,
                                initializer=_init, initargs=(seeds, model, "ttest", fprs)) as ex:
        res = dict(ex.map(_work, subsets, chunksize=1))
    assert all(s in res for s in SETS), "missing set results"
    for fpr in fprs:
        perset = {s: res[s][fpr] for s in SETS}
        for s in SETS:
            v = np.array(perset[s])
            assert len(v) == K and np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all(), f"bad ttest vec {s}"
        rows = _write_ttest_result(model, fpr, perset, K)
        print(f"[{model} ttest-cache] FPR={fpr:g}  " +
              "  ".join(f"{r['set1']}-{r['set2']}:p_holm={r['p_holm']}" for r in rows), flush=True)
    return res


# ----------------------------- validation (cache@0.05 vs stored) -----------------------------
def validate_against_stored(model):
    """Re-threshold the cache at FPR=0.05 and diff against the original serial results."""
    ok = True
    # null
    try:
        seeds = None
        d = os.path.join(SCORES_ROOT, model, "null")
        ids = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npz"))
        randoms = [i for i in ids if i != "green"]
        g_vec = load_cache(model, "null", "green")[1]
        g = float(np.mean([fnr_at(b, fm, 0.05) for b, fm in g_vec]))
        nf = []
        for i in randoms:
            per = load_cache(model, "null", i)[1]
            nf.append(float(np.mean([fnr_at(b, fm, 0.05) for b, fm in per])))
        nf = np.array(nf)
        stored = pd.read_csv(os.path.join(E.HERE, "null_fpr05", f"{model}_null_dist.csv"))["FNR"].values
        md = float(np.max(np.abs(nf - stored))) if len(stored) == len(nf) else float("nan")
        gs = float(pd.read_csv(os.path.join(E.HERE, "null_fpr05", f"{model}_null.csv")).iloc[0]["green"])
        nok = (md < 1e-6) and (abs(round(g, 4) - gs) < 1e-6)
        ok &= nok
        print(f"[VALIDATE {model} null ] cache@0.05 green={g:.4f} (stored {gs}) | "
              f"dist max|cache-stored|={md:.2e} | {'OK' if nok else 'MISMATCH'}")
    except Exception as e:
        ok = False; print(f"[VALIDATE {model} null ] ERROR {e!r}")
    # ttest
    try:
        SETS = ["green", "green+yellow", "all"]
        perset = {s: [fnr_at(b, fm, 0.05) for b, fm in load_cache(model, "ttest", s)[1]] for s in SETS}
        stored = pd.read_csv(os.path.join(E.HERE, "ood_fpr05", model, "significance_all.csv"))
        mine = {(r["set1"], r["set2"]): r for _, r in
                pd.DataFrame(_ttest_rows(perset, len(perset["green"]))).iterrows()}
        worst = 0.0
        for _, sr in stored.iterrows():
            mr = mine[(sr["set1"], sr["set2"])]
            worst = max(worst, abs(mr["diff"] - sr["diff"]), abs(mr["p"] - sr["p"]))
        tok = worst < 5e-4
        ok &= tok
        print(f"[VALIDATE {model} ttest] cache@0.05 vs stored significance | "
              f"max|diff,p err|={worst:.2e} | {'OK' if tok else 'MISMATCH'}")
    except Exception as e:
        ok = False; print(f"[VALIDATE {model} ttest] ERROR {e!r}")
    return ok


def _ttest_rows(perset, K):
    PAIRS = [("green", "all"), ("green", "green+yellow"), ("green+yellow", "all")]
    rows = []
    for a, b in PAIRS:
        A, B = np.array(perset[a]), np.array(perset[b])
        md, t, p = E.ctest(A - B)
        rows.append({"set1": a, "set2": b, "diff": round(md, 4), "t": t, "p": round(p, 4)})
    return rows


# ----------------------------- CLI (guarded for spawn) -----------------------------
def main():
    model = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "both"
    pos = [a for a in sys.argv[3:] if not a.startswith("--")]
    if mode == "validate":
        validate_against_stored(model); return
    if mode in ("null", "both"):
        N = int(pos[0]) if len(pos) > 0 else 300
        Kn = int(pos[1]) if len(pos) > 1 else 10
        run_null_cached(model, N=N, Kn=Kn)
        for fpr in DEFAULT_FPRS:
            R, macro = _write_family_table(model, fpr, "green", "null")
            print(f"[{model} family FPR={fpr:g}] macro={macro:.4f}\n{R.to_string(index=False)}", flush=True)
    if mode in ("ttest", "both"):
        K = int(pos[-1]) if (mode == "ttest" and pos) else 20
        run_ttests_cached(model, K=K)
    print(f"[{model}] {mode} DONE", flush=True)


if __name__ == "__main__":   # REQUIRED: spawn re-imports this module in each DNN worker
    main()
