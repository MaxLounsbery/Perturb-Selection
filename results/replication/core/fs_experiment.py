#!/usr/bin/env python3
"""
Feature-set experiments over 100 train/test splits (seeds 3000..3099), PARALLEL within
each test, one model family at a time, CACHING every per-flow score (float64) so any FPR
is a re-threshold. Reuses cached_experiments (CE) for scoring, fnr_at, start-method.

Sets (built PER SPLIT from that split's TRAINING data only; data-dependent):
  green            : fixed curated set (35), reused everywhere
  perturbable      : top-k highest train-cardinality features from the pool, k=|green|=35
  semiperturbable  : top-floor(k*3/4)=26
  superperturbable : top-floor(k*1.5)=52
  cardinality      : match green's per-bin cardinality histogram; V variations/split,
                     per-split FNR = mean over variations (spread reported)
  random<sz>       : size-matched random subset of the pool (chance baseline)

Cardinality bins (training cardinality c): constant c<=1, binary c==2, low 3-10,
  medium 11-255, high >=256.

Metric: macro FNR on UNSEEN families at the fixed FPR (0.02 primary; 0.05 also cached).
Comparisons: corrected resampled PAIRED t-test (Nadeau-Bengio, rho=0.25, K=100) across the
  100 splits, Holm-corrected across all (model x comparison) cells WITHIN a test.

Per-unit score cache: cache/scores/<model>/fs/<setkind>/<r>[_v<j>].npz  (ben, fam, cols)
FNR vectors (reused across tests): cache/results/fs/fnr/<model>__<setkind>.json
Significance: cache/results/fs/<test>_significance.csv

Usage (guarded for spawn):
  PYTHONPATH=/home/max/training/pylibs python fs_experiment.py <test> [MODELS csv]
  test in {cardinality,perturbable,semiperturbable,superperturbable}
"""
import os, sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import concurrent.futures as cf
import multiprocessing as mp
import ood_experiment as E
import cached_experiments as CE

NSPLITS = int(os.environ.get("NSPLITS", "100"))
SEEDS = list(range(3000, 3000 + NSPLITS))       # splits (default 100; set NSPLITS to extend)
FPRS = [0.02, 0.05]
V_CARD = 8                                       # cardinality variations per split
KSIZE = {"perturbable": 35, "semiperturbable": 26, "superperturbable": 52}   # |green|=35
BINS = ["constant", "binary", "low", "medium", "high"]
FS_DIR = os.path.join(CE.RESULTS_ROOT, "fs")
FNR_DIR = os.path.join(FS_DIR, "fnr")

TESTS = {
    "cardinality":      {"new": ["green", "cardinality", "random35"],
                         "compare": [("cardinality", "green"), ("cardinality", "random35")]},
    "perturbable":      {"new": ["perturbable", "random35"],
                         "compare": [("perturbable", "green"), ("perturbable", "random35")]},
    "semiperturbable":  {"new": ["semiperturbable", "random26"],
                         "compare": [("semiperturbable", "green"), ("semiperturbable", "random26"),
                                     ("semiperturbable", "perturbable")]},
    "superperturbable": {"new": ["superperturbable", "random52"],
                         "compare": [("superperturbable", "green"), ("superperturbable", "random52"),
                                     ("superperturbable", "perturbable"), ("superperturbable", "semiperturbable")]},
    # perturbable-family head-to-head (run at higher K to resolve the monotone ordering)
    "perturbable_family": {"new": ["perturbable", "semiperturbable", "superperturbable"],
                           "compare": [("perturbable", "semiperturbable"),
                                       ("perturbable", "superperturbable"),
                                       ("semiperturbable", "superperturbable")]},
    # each perturbable-family set vs the curated green and the full 'all' set
    "family_vs_refs": {"new": ["green", "all"],
                       "compare": [("perturbable", "green"), ("perturbable", "all"),
                                   ("semiperturbable", "green"), ("semiperturbable", "all"),
                                   ("superperturbable", "green"), ("superperturbable", "all")]},
    # ---- augmented-data final battery (rerun on the expanded flow collection) ----
    "green_vs_all": {"new": ["green", "all"],
                     "compare": [("green", "all")]},
    "tiers": {"new": ["green", "green_yellow", "all"],
              "compare": [("green", "green_yellow"), ("green", "all"), ("green_yellow", "all")]},
    "green_pert_semi_card": {"new": ["green", "perturbable", "semiperturbable", "cardinality"],
                             "compare": [("green", "perturbable"), ("green", "semiperturbable"),
                                         ("green", "cardinality"), ("perturbable", "semiperturbable"),
                                         ("perturbable", "cardinality"), ("semiperturbable", "cardinality")]},
    # ---- MI / mRMR / RFE selection sets (k=35 and 1-SE k=opt), vs green & all, plus k35-vs-kopt ----
    "selection": {"new": ["green", "all", "mi35", "mrmr35", "rfe35", "miopt", "mrmropt", "rfeopt"],
                  "compare": [("mi35", "green"), ("mi35", "all"),
                              ("mrmr35", "green"), ("mrmr35", "all"),
                              ("rfe35", "green"), ("rfe35", "all"),
                              ("miopt", "green"), ("miopt", "all"),
                              ("mrmropt", "green"), ("mrmropt", "all"),
                              ("rfeopt", "green"), ("rfeopt", "all"),
                              ("mi35", "miopt"), ("mrmr35", "mrmropt"), ("rfe35", "rfeopt")]},
}
RANDOM_SIZE = {"random35": 35, "random26": 26, "random52": 52}
SELECT_SETS = ["mi35", "mrmr35", "rfe35", "miopt", "mrmropt", "rfeopt"]   # data-dependent, train-only


# ----------------------------- set construction (data-dependent, per split) -----------------------------
def bin_of(c):
    if c <= 1: return "constant"
    if c == 2: return "binary"
    if c <= 10: return "low"
    if c <= 255: return "medium"
    return "high"


def _card(train, feats):
    return {f: int(train[f].nunique(dropna=True)) for f in feats}


def top_k(train, pool, k):
    c = _card(train, pool)
    return sorted(pool, key=lambda f: (-c[f], f))[:k]


def cardinality_sets(train, pool, green, V, seed):
    """V variations, each matching green's per-bin feature counts (overlap allowed)."""
    c = _card(train, pool)
    gbin, pbin = {b: [] for b in BINS}, {b: [] for b in BINS}
    for f in green: gbin[bin_of(c[f])].append(f)
    for f in pool:  pbin[bin_of(c[f])].append(f)
    rng = np.random.default_rng(seed * 100003 + 11)       # cardinality stream
    out, seen = [], set()
    tries = 0
    while len(out) < V and tries < V * 50:
        tries += 1
        sel = []
        for b in BINS:
            need = len(gbin[b])
            if need == 0:
                continue
            avail = sorted(pbin[b])                        # fixed base order -> reproducible
            pick = rng.permutation(len(avail))[:need]
            sel.extend(avail[i] for i in pick)
        key = tuple(sorted(sel))
        if key in seen:
            continue
        seen.add(key); out.append(sorted(sel))
    return out                                             # list of <=V feature lists (each size |green|)


def random_subset(pool, size, seed):
    rng = np.random.default_rng(seed * 100003 + 7000 + size)   # random stream, distinct per (seed,size)
    return sorted(rng.choice(pool, size, replace=False).tolist())


def build_cols(setkind, train, pool, green, seed, j):
    """Return the feature list for one (setkind, split, variation-index j)."""
    if setkind == "green":
        return list(green)
    if setkind == "all":
        return list(pool)                          # full unleaky 83-feature pool
    if setkind == "green_yellow":
        return E.read_set("green+yellow")          # curated green+yellow (54, unleaky)
    if setkind in SELECT_SETS:
        import fs_select as SEL
        return SEL.cols_for(setkind, seed)          # train-only MI/mRMR/RFE prefix (k=35 or k=opt)
    if setkind in KSIZE:
        return top_k(train, pool, KSIZE[setkind])
    if setkind in RANDOM_SIZE:
        return random_subset(pool, RANDOM_SIZE[setkind], seed)
    if setkind == "cardinality":
        return cardinality_sets(train, pool, green, V_CARD, seed)[j]
    raise ValueError(f"unknown setkind {setkind}")


def units_for(setkind):
    """Work units (r, j) for a setkind over the 100 splits."""
    if setkind == "cardinality":
        return [(r, j) for r in range(len(SEEDS)) for j in range(V_CARD)]
    return [(r, 0) for r in range(len(SEEDS))]


# ----------------------------- parallel worker -----------------------------
_G = None
def _init(model):
    if model == "DNN":
        import dnn_experiment  # noqa: F401
    else:
        try:
            from threadpoolctl import threadpool_limits; threadpool_limits(1)
        except Exception:
            pass
    df = E.load_all()
    fam_df = {f: df[df.family == f].reset_index(drop=True) for f in E.FAMILIES + ["benign"]}
    pool = E.read_set("all"); green = E.read_set("green")
    global _G
    _G = (fam_df, pool, green, model)


def _unit_path(model, setkind, r, j):
    d = os.path.join(CE.SCORES_ROOT, model, "fs", setkind)
    os.makedirs(d, exist_ok=True)
    tag = f"{r:03d}" if setkind != "cardinality" else f"{r:03d}_v{j}"
    return os.path.join(d, f"{tag}.npz")


def make_resample_full(fam_df, seed):
    """E.make_resample with the SAME rng sequence, additionally returning the seen-family
    20% holdout (in-distribution positives) that make_resample discards. `train`, `ben_ho`
    and `held` are byte-identical to E.make_resample (verified: refit reproduces cache @0.0)."""
    rng = np.random.default_rng(seed)
    kseen = int(rng.integers(2, 5))
    seen = list(rng.choice(E.FAMILIES, kseen, replace=False))
    unseen = [f for f in E.FAMILIES if f not in seen]
    ben = fam_df["benign"]; bi = rng.permutation(len(ben)); bc = int(round(len(ben) * 0.8))
    ben_tr, ben_ho = ben.iloc[bi[:bc]], ben.iloc[bi[bc:]]
    train_parts, seen_ho_parts = [ben_tr], []
    for f in seen:
        g = fam_df[f]; idx = rng.permutation(len(g)); c = int(round(len(g) * 0.8))
        train_parts.append(g.iloc[idx[:c]]); seen_ho_parts.append(g.iloc[idx[c:]])
    train = pd.concat(train_parts, ignore_index=True)
    seen_ho = pd.concat(seen_ho_parts, ignore_index=True)
    return seen, unseen, train, ben_ho, {f: fam_df[f] for f in unseen}, seen_ho


def _score_full(model, cols, train, ben_ho, held, seen_ho, seed):
    """Fit once; score benign holdout (in-dist negatives), each unseen family (OOD positives),
    and the seen-family holdout (in-dist positives). All float64."""
    sc, _ = E.scorer(model, E.Xm(train, cols), train["label"].astype(int).values, seed)
    ben = np.asarray(sc(E.Xm(ben_ho, cols)), dtype=np.float64)
    pos = np.asarray(sc(E.Xm(seen_ho, cols)), dtype=np.float64)
    fam = {f: np.asarray(sc(E.Xm(g, cols)), dtype=np.float64) for f, g in held.items()}
    if not (np.isfinite(ben).all() and np.isfinite(pos).all()
            and all(np.isfinite(s).all() for s in fam.values())):
        raise ValueError(f"non-finite scores (model={model}, seed={seed}, set cols={len(cols)})")
    return ben, fam, pos


def f1_at(ben, pos, fpr):
    """In-distribution F1 at the fixed-FPR operating point: thr = quantile(ben, 1-fpr),
    predict positive iff score >= thr. pos = seen-family holdout, ben = benign holdout (negatives)."""
    thr = float(np.quantile(ben, 1.0 - fpr))
    tp = float((pos >= thr).sum()); fn = float((pos < thr).sum()); fp = float((ben >= thr).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0


def _work(arg):
    setkind, r, j = arg
    fam_df, pool, green, model = _G
    seed = SEEDS[r]
    seen, unseen, train, ben_ho, held, seen_ho = make_resample_full(fam_df, seed)
    cols = build_cols(setkind, train, pool, green, seed, j)
    ben, fam, pos = _score_full(model, cols, train, ben_ho, held, seen_ho, seed)
    # cache per-unit (float64): ben + unseen families (OOD FNR) + pos (in-dist F1), re-thresholdable
    arrs = {"meta__cols": np.asarray(list(cols)), "meta__seed": np.asarray([seed]),
            "ben": ben, "pos": pos}
    for f, s in fam.items():
        arrs[f"fam__{f}"] = s
    p = _unit_path(model, setkind, r, j)
    tmp = p + ".tmp.npz"; np.savez_compressed(tmp, **arrs); os.replace(tmp, p)
    fnr = {fpr: CE.fnr_at(ben, fam, fpr) for fpr in FPRS}
    f1 = {fpr: f1_at(ben, pos, fpr) for fpr in FPRS}
    return setkind, r, j, fnr, f1


# ----------------------------- FNR vector assembly (per model x setkind) -----------------------------
def _fnr_json_path(model, setkind):
    os.makedirs(FNR_DIR, exist_ok=True)
    return os.path.join(FNR_DIR, f"{model}__{setkind}.json")


def _read_unit(model, setkind, r, j):
    z = np.load(_unit_path(model, setkind, r, j))
    ben = z["ben"]
    fam = {k[len("fam__"):]: z[k] for k in z.files if k.startswith("fam__")}
    return ben, fam


def _read_unit_full(model, setkind, r, j):
    """(ben, fam, pos) where pos is the in-dist positives (None for legacy units without it)."""
    z = np.load(_unit_path(model, setkind, r, j))
    ben = z["ben"]
    fam = {k[len("fam__"):]: z[k] for k in z.files if k.startswith("fam__")}
    pos = z["pos"] if "pos" in z.files else None
    return ben, fam, pos


def _unit_complete(model, setkind, r, j):
    """A unit counts as done only if it carries BOTH OOD scores and the in-dist positives,
    so re-running a test backfills `pos` (reproducing ben/fam exactly) for legacy units."""
    p = _unit_path(model, setkind, r, j)
    if not os.path.exists(p):
        return False
    try:
        with np.load(p) as z:
            return "pos" in z.files and "ben" in z.files
    except Exception:
        return False


def _rebuild_fnr(model, setkind):
    """(Re)build the FNR vector for a setkind from its full per-unit score cache (all SEEDS)."""
    R = len(SEEDS)
    out = {"model": model, "setkind": setkind, "seeds": SEEDS, "V": (V_CARD if setkind == "cardinality" else 1)}
    for fpr in FPRS:
        tag = CE._fpr_tag(fpr)
        if setkind == "cardinality":
            per_split, spread, f1_split = [], [], []
            for r in range(R):
                fn, f1 = [], []
                for j in range(V_CARD):
                    ben, fam, pos = _read_unit_full(model, setkind, r, j)
                    fn.append(CE.fnr_at(ben, fam, fpr))
                    if pos is not None:
                        f1.append(f1_at(ben, pos, fpr))
                per_split.append(float(np.mean(fn))); spread.append(float(np.std(fn, ddof=1)) if len(fn) > 1 else 0.0)
                if len(f1) == V_CARD:
                    f1_split.append(float(np.mean(f1)))
            out[f"fnr_{tag}"] = per_split; out[f"spread_{tag}"] = spread
            if len(f1_split) == R:
                out[f"f1_{tag}"] = f1_split
        else:
            fn, f1 = [], []
            for r in range(R):
                ben, fam, pos = _read_unit_full(model, setkind, r, 0)
                fn.append(CE.fnr_at(ben, fam, fpr))
                if pos is not None:
                    f1.append(f1_at(ben, pos, fpr))
            out[f"fnr_{tag}"] = fn
            if len(f1) == R:
                out[f"f1_{tag}"] = f1
    assert all(len(out[f"fnr_{CE._fpr_tag(f)}"]) == R for f in FPRS), f"bad vector {model}/{setkind}"
    json.dump(out, open(_fnr_json_path(model, setkind), "w"))


def compute_setkinds(model, setkinds, n_jobs=None):
    """Cache-aware: score only the per-unit score files that are missing (so extending the
    split count recomputes only new splits), then rebuild each FNR vector from the full cache."""
    work = [(sk, r, j) for sk in setkinds for (r, j) in units_for(sk)
            if not _unit_complete(model, sk, r, j)]
    if work:
        n_jobs = n_jobs or CE._default_jobs(model)
        sm = CE._start_method(model); ctx = mp.get_context(sm)
        print(f"[{model}] scoring {len(work)} missing units (of {sum(len(units_for(sk)) for sk in setkinds)}) "
              f"jobs={n_jobs} start={sm}", flush=True)
        with cf.ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx,
                                    initializer=_init, initargs=(model,)) as ex:
            done = 0
            for _ in ex.map(_work, work, chunksize=4):
                done += 1
                if done % 200 == 0:
                    print(f"[{model}] {done}/{len(work)} new units", flush=True)
    else:
        print(f"[{model}] all units cached for {setkinds} ({len(SEEDS)} splits)", flush=True)
    for sk in setkinds:
        _rebuild_fnr(model, sk)
        print(f"[{model}] FNR vector rebuilt for {sk} ({len(SEEDS)} splits)", flush=True)


def load_fnr(model, setkind, fpr):
    d = json.load(open(_fnr_json_path(model, setkind)))
    return np.array(d[f"fnr_{CE._fpr_tag(fpr)}"], float)


def load_f1(model, setkind, fpr):
    """In-distribution F1 vector (per resample), or None if units predate pos-saving."""
    d = json.load(open(_fnr_json_path(model, setkind)))
    key = f"f1_{CE._fpr_tag(fpr)}"
    return np.array(d[key], float) if key in d else None


# ----------------------------- validation: green overlap vs the cached null -----------------------------
def validate_green_overlap(model):
    """green on splits 3000-3009 (first 10) must match the cached null green FNR@0.05."""
    try:
        v = load_fnr(model, "green", 0.05)[:10]
        seeds, per = CE.load_cache(model, "null", "green")        # null used seeds 3000..3009
        ref = np.array([CE.fnr_at(b, fm, 0.05) for b, fm in per])
        md = float(np.max(np.abs(v - ref)))
        print(f"[VALIDATE {model} green-overlap] max|fs - null-cache|@0.05 = {md:.2e} | {'OK' if md < 1e-9 else 'MISMATCH'}")
        return md < 1e-9
    except Exception as e:
        print(f"[VALIDATE {model} green-overlap] skipped ({e!r})"); return None


# ----------------------------- significance table for a test -----------------------------
def run_test(test, models):
    spec = TESTS[test]
    needed = set(spec["new"])
    for a, b in spec["compare"]:
        needed.add(a); needed.add(b)
    if needed & set(SELECT_SETS):               # MI/mRMR/RFE rankings are train-only, model-agnostic
        import fs_select as SEL
        SEL.precompute(SEEDS, n_jobs=8)          # compute+cache one ranking per split before scoring
    for model in models:
        compute_setkinds(model, sorted(needed))
        validate_green_overlap(model)
    # paired t-tests + Holm across all (model x comparison) cells, per FPR
    os.makedirs(FS_DIR, exist_ok=True)
    allrows = []
    for fpr in FPRS:
        cells = []
        for model in models:
            for a, b in spec["compare"]:
                A, B = load_fnr(model, a, fpr), load_fnr(model, b, fpr)
                md, t, p = E.ctest(A - B)
                cells.append(dict(test=test, fpr=fpr, model=model, set=a, vs=b, K=len(A),
                                  mean_set=round(float(A.mean()), 4), mean_vs=round(float(B.mean()), 4),
                                  diff=round(md, 4), t=(round(t, 3) if np.isfinite(t) else t), p=round(p, 4)))
        ph = E.holm([c["p"] for c in cells])
        for c, q in zip(cells, ph):
            c["p_holm"] = round(float(q), 4); c["sig"] = "YES" if q < 0.05 else "no"
        allrows.extend(cells)
    df = pd.DataFrame(allrows)
    df.to_csv(os.path.join(FS_DIR, f"{test}_significance.csv"), index=False)
    print(f"[{test}] significance written ({len(df)} cells)", flush=True)
    # per (model x set x fpr) metrics: in-dist F1 saved ALONGSIDE OOD FNR
    mrows = []
    for model in models:
        for sk in sorted(needed):
            for fpr in FPRS:
                fnrv = load_fnr(model, sk, fpr); f1v = load_f1(model, sk, fpr)
                mrows.append(dict(test=test, model=model, setkind=sk, fpr=fpr, K=len(fnrv),
                                  ood_fnr=round(float(fnrv.mean()), 4),
                                  indist_f1=(round(float(f1v.mean()), 4) if f1v is not None else None)))
    pd.DataFrame(mrows).to_csv(os.path.join(FS_DIR, f"{test}_metrics.csv"), index=False)
    print(f"[{test}] metrics (OOD FNR + in-dist F1) written ({len(mrows)} rows)", flush=True)
    return df


if __name__ == "__main__":        # REQUIRED for spawn
    test = sys.argv[1]
    models = (sys.argv[2].split(",") if len(sys.argv) > 2 else ["RF", "SVM", "XGB", "DT", "DNN"])
    df = run_test(test, models)
    print(df.to_string(index=False))
    print(f"\n{test}_DONE")
