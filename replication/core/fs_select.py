#!/usr/bin/env python3
"""Data-dependent feature selection (MI / mRMR / RFE), computed from the resample's
TRAINING split ONLY (never the OOD test families or benign holdout). Model-agnostic:
one ranking per split, cached and reused by all 5 eval models.

Methods (each yields a full ordering -> any top-k is a prefix):
  MI    : mutual_info_classif(train) descending.
  mRMR  : MIQ (quotient). relevance = ANOVA F-stat vs label; redundancy = mean
          |Spearman rho| to already-selected; greedy argmax(rel/redundancy),
          first pick = max relevance.
  RFE   : linear SVM (LinearSVC) recursive elimination, full ranking_.

Two k regimes per method:
  k=35   : fixed, emulating |green|.
  k=opt  : 1-SE rule over k in {10,20,30,40,50}. A single linear-SVM SURROGATE,
           5-fold stratified CV on train, F1 at the FPR=0.02 operating point
           (threshold = 98th pct of each val fold's benign scores). Pick the
           SMALLEST k whose mean CV-F1 >= (best mean CV-F1) - (std of the best k).
           The ranking is computed once on the full train split; CV only refits the
           surrogate on the fixed top-k (k-hyperparameter selection stays inside train).

Cache (per split, model-agnostic): cache/feat/<seed>.json
"""
import os, sys, json, warnings, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import concurrent.futures as cf
import multiprocessing as mp
from scipy.stats import rankdata
from sklearn.feature_selection import mutual_info_classif, f_classif, RFE
from sklearn.svm import LinearSVC
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import ood_experiment as E
import cached_experiments as CE

warnings.filterwarnings("ignore")
KGRID = [10, 20, 30, 40, 50]
KFIX = 35
FPR_SEL = 0.02
FEAT_DIR = os.path.join(E.HERE, "cache", "feat")
METHODS = ["mi", "mrmr", "rfe"]


def _imp(train, pool):
    X = E.Xm(train, pool)
    Xi = SimpleImputer(strategy="median").fit_transform(X)
    return pd.DataFrame(Xi, columns=pool), train["label"].astype(int).values


# ----------------------------- rankings (train only) -----------------------------
def mi_rank(Xi, y, pool, seed):
    mi = mutual_info_classif(Xi.values, y, random_state=seed)
    return [pool[i] for i in np.argsort(-mi, kind="stable")]


def mrmr_rank(Xi, y, pool, kmax=50):
    F, _ = f_classif(Xi.values, y)
    rel = np.nan_to_num(F, nan=0.0)
    R = np.column_stack([rankdata(Xi.values[:, j]) for j in range(Xi.shape[1])])
    with np.errstate(invalid="ignore"):
        C = np.abs(np.nan_to_num(np.corrcoef(R, rowvar=False), nan=0.0))   # |Spearman| matrix
    p = len(pool); remaining = set(range(p)); order = []
    first = int(np.argmax(rel)); order.append(first); remaining.discard(first)
    while remaining and len(order) < kmax:
        best, best_sc = None, -np.inf
        for f in remaining:
            red = max(float(np.mean([C[f, s] for s in order])), 1e-6)
            sc = rel[f] / red                                              # MIQ quotient
            if sc > best_sc:
                best_sc, best = sc, f
        order.append(best); remaining.discard(best)
    # append any leftovers by relevance so the ordering is complete (for k up to 50 only needed)
    order += [i for i in np.argsort(-rel, kind="stable") if i not in set(order)]
    return [pool[i] for i in order]


def rfe_rank(Xi, y, pool, seed):
    Xs = StandardScaler().fit_transform(Xi.values)
    est = LinearSVC(class_weight="balanced", random_state=seed, max_iter=5000, dual="auto")
    rfe = RFE(est, n_features_to_select=1, step=0.1).fit(Xs, y)
    return [pool[i] for i in np.argsort(rfe.ranking_, kind="stable")]


# ----------------------------- 1-SE k selection (surrogate, FPR=0.02) -----------------------------
def _surrogate(seed):
    return Pipeline([("s", StandardScaler()),
                     ("c", LinearSVC(class_weight="balanced", max_iter=5000, dual="auto",
                                     random_state=seed))])


def kopt_for(order, Xi, y, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    means, stds = [], []
    for k in KGRID:
        feats = order[:k]
        f1s = []
        for tr, va in skf.split(Xi, y):
            clf = _surrogate(seed).fit(Xi.iloc[tr][feats], y[tr])
            s = clf.decision_function(Xi.iloc[va][feats])
            yva = y[va]; bs = s[yva == 0]
            thr = float(np.quantile(bs, 1.0 - FPR_SEL)) if len(bs) else 0.0
            f1s.append(f1_score(yva, (s >= thr).astype(int), zero_division=0))
        means.append(float(np.mean(f1s))); stds.append(float(np.std(f1s, ddof=1)))
    b = int(np.argmax(means)); cut = means[b] - stds[b] / np.sqrt(5)   # 1 standard ERROR (5-fold)
    kopt = min(k for k, m in zip(KGRID, means) if m >= cut)
    return kopt, {"k": KGRID, "mean": [round(m, 4) for m in means], "std": [round(s, 4) for s in stds]}


# ----------------------------- per-split compute + cache -----------------------------
def _path(seed):
    os.makedirs(FEAT_DIR, exist_ok=True)
    return os.path.join(FEAT_DIR, f"{seed}.json")


def compute_one(seed):
    fam_df = _G
    seen, unseen, train, ben_ho, held = E.make_resample(fam_df, seed)
    pool = E.read_set("all")
    Xi, y = _imp(train, pool)
    orders = {"mi": mi_rank(Xi, y, pool, seed),
              "mrmr": mrmr_rank(Xi, y, pool),
              "rfe": rfe_rank(Xi, y, pool, seed)}
    kopt, curves = {}, {}
    for m in METHODS:
        kopt[m], curves[m] = kopt_for(orders[m], Xi, y, seed)
    out = {"seed": int(seed), "order": orders, "kopt": kopt, "curve": curves, "pool_n": len(pool)}
    tmp = _path(seed) + ".tmp"; json.dump(out, open(tmp, "w")); os.replace(tmp, _path(seed))
    return seed, kopt


_G = None
def _init():
    try:
        from threadpoolctl import threadpool_limits; threadpool_limits(1)
    except Exception:
        pass
    df = E.load_all()
    global _G
    _G = {f: df[df.family == f].reset_index(drop=True) for f in E.FAMILIES + ["benign"]}


def precompute(seeds, n_jobs=8):
    todo = [s for s in seeds if not os.path.exists(_path(s))]
    if not todo:
        print(f"[select] all {len(seeds)} splits cached", flush=True); return
    ctx = mp.get_context("fork")
    print(f"[select] computing {len(todo)} splits jobs={n_jobs}", flush=True)
    with cf.ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx, initializer=_init) as ex:
        for seed, kopt in ex.map(compute_one, todo):
            print(f"[select] seed={seed} kopt={kopt}", flush=True)


# ----------------------------- accessor used by fs_experiment.build_cols -----------------------------
_CACHE = {}
def _load(seed):
    if seed not in _CACHE:
        _CACHE[seed] = json.load(open(_path(seed)))
    return _CACHE[seed]


def cols_for(setkind, seed):
    """setkind in {mi35,mrmr35,rfe35,miopt,mrmropt,rfeopt}."""
    method = setkind[:-2] if setkind.endswith("35") else setkind[:-3]
    d = _load(seed)
    k = KFIX if setkind.endswith("35") else d["kopt"][method]
    return list(d["order"][method][:k])


if __name__ == "__main__":
    NS = int(os.environ.get("NSPLITS", "30"))
    seeds = list(range(3000, 3000 + NS))
    precompute(seeds, n_jobs=int(os.environ.get("JOBS", "8")))
    # report chosen kopt distribution
    rows = []
    for s in seeds:
        d = _load(s)
        rows.append({m: d["kopt"][m] for m in METHODS})
    kdf = pd.DataFrame(rows)
    print("\n=== kopt distribution over splits ===")
    for m in METHODS:
        vc = kdf[m].value_counts().sort_index()
        print(f"{m:5s} mean={kdf[m].mean():.1f}  dist={dict(vc)}")
    print("SELECT_PRECOMPUTE_DONE")
