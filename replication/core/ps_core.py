#!/usr/bin/env python3
"""PS-Green core: spec-compliant operating point, models, selectors, splits, caching.
Source of truth: ~/nextplan.txt. Decisions: config/decisions.yaml (D1=flow-level, alpha=0.02, TPR).
Reuses fs_select (MI/mRMR/RFE rankings + adaptive-k) and fs_experiment (cardinality bins / high-card)
and dnn_experiment (torch DNN) which already match the spec's definitions."""
import os, sys, json, hashlib, glob, numpy as np, pandas as pd
ROOT = os.environ.get("PSGREEN_ROOT", "/home/max/training")
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(ROOT, "pylibs")]
import ood_experiment as E
import fs_select as SEL
import fs_experiment as FS
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

ALPHA = 0.02
LEAKY = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Timestamp"]
POOL = E.read_set("all")            # 83 unleaky features
GREEN = E.read_set("green")         # 35
FAMILIES = list(E.FAMILIES)         # 8 malicious families
MODELS = ["RF", "SVM", "XGB", "DT", "DNN"]
CACHE = f"{ROOT}/cache"; RESULTS = f"{ROOT}/results"
for d in (CACHE, RESULTS, f"{ROOT}/cache/selection"):
    os.makedirs(d, exist_ok=True)


# ----------------------------- provenance -----------------------------
def config_hash():
    return hashlib.sha256(open(f"{ROOT}/config/decisions.yaml", "rb").read()).hexdigest()[:16]


def code_version():
    h = hashlib.sha256()
    for f in sorted(glob.glob(f"{ROOT}/ps_green/*.py")):
        h.update(open(f, "rb").read())
    return "sha256:" + h.hexdigest()[:12]            # git-SHA fallback (env is not a git repo)


def rng(experiment, key, purpose):
    """Deterministic RNG from (experiment, split_or_seed, purpose) — fixed hashing scheme."""
    hb = hashlib.sha256(f"{experiment}|{key}|{purpose}".encode()).digest()
    return np.random.default_rng(int.from_bytes(hb[:8], "little"))


def _rs(experiment, key, purpose):
    hb = hashlib.sha256(f"{experiment}|{key}|{purpose}".encode()).digest()
    return int.from_bytes(hb[:4], "little") % (2**31)


# ----------------------------- operating point (alpha, gamma tie-break) -----------------------------
def op_point(benign, alpha=ALPHA):
    """Return (s*, gamma, n_above, n_eq) with #(ben>s*)<=c<#(ben>=s*), gamma=(c-#>)/#=, c=alpha*n_b."""
    b = np.asarray(benign, float); nb = len(b); c = alpha * nb
    above = 0
    for v in np.unique(b)[::-1]:                       # descending
        eq = int((b == v).sum())
        if above <= c < above + eq:
            return float(v), float((c - above) / eq), int(above), int(eq)
        above += eq
    return float(np.min(b)) - 1.0, 0.0, nb, 0          # alpha>=1 edge: flag all


def tpr_gamma(scores, sstar, gamma):
    s = np.asarray(scores, float); n = len(s)
    above = int((s > sstar).sum()); eq = int((s == sstar).sum())
    return (above + gamma * eq) / n, above, eq


def tpr_hard(scores, sstar):
    s = np.asarray(scores, float); return int((s > sstar).sum()) / len(s)


# ----------------------------- models (spec-exact) -----------------------------
def _build(model, seed):
    if model == "RF":
        return Pipeline([("i", SimpleImputer(strategy="median")),
                         ("c", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                      random_state=seed, n_jobs=-1))])
    if model == "DT":
        return Pipeline([("i", SimpleImputer(strategy="median")),
                         ("c", DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=seed))])
    if model == "SVM":
        return Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                         ("c", SVC(kernel="rbf", class_weight="balanced", probability=False, random_state=seed))])
    if model == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                             eval_metric="logloss", random_state=seed, n_jobs=-1)
    raise ValueError(model)


def scorer(model, Xtr, ytr, seed):
    """Fit on training data only; return score_fn(X)->continuous scores (higher=more malicious)."""
    if model == "DNN":
        import dnn_experiment  # noqa: patches E.scorer with torch MLP (impute->quantile->128->64->1)
        return E.scorer("DNN", Xtr, ytr, seed)[0]
    clf = _build(model, seed).fit(Xtr, ytr.astype(int))
    if model == "SVM":
        return lambda Xe: clf.decision_function(Xe)
    return lambda Xe: clf.predict_proba(Xe)[:, 1]


def Xm(df, cols):
    return E.Xm(df, cols)


# ----------------------------- feature sets -----------------------------
def feat_green():
    return list(GREEN)


def feat_all():
    return list(POOL)


def high_cardinality(train, k=35):
    return FS.top_k(train, POOL, k)                    # top-k by distinct values, ties by name


def cardinality_matched(train, seed_int):
    return FS.cardinality_sets(train, POOL, GREEN, 1, seed_int)[0]   # 1 bin-matched draw (size |green|)


def random_set(rng_obj, k=35):
    return sorted(rng_obj.choice(POOL, k, replace=False).tolist())


def selector_rankings(train, rs):
    """Full MI / mRMR(FCQ,Spearman) / RFE(LinearSVC) rankings on training data only."""
    Xi, y = SEL._imp(train, POOL)
    return {"MI": SEL.mi_rank(Xi, y, POOL, rs),
            "mRMR": SEL.mrmr_rank(Xi, y, POOL, kmax=50),
            "RFE": SEL.rfe_rank(Xi, y, POOL, rs)}


def adaptive_k(order, train, rs):
    """Smallest k in {10,20,30,40,50} with 5-fold CV-F1 (linear SVM, per-fold 2% thr) within 1 SE of best."""
    Xi, y = SEL._imp(train, POOL)
    k, curve = SEL.kopt_for(order, Xi, y, rs)          # fs_select uses SE (edited earlier)
    return k, curve


if __name__ == "__main__":
    print("config_hash:", config_hash(), "code_version:", code_version())
    print("pool:", len(POOL), "green:", len(GREEN), "families:", FAMILIES)
    # operating-point self-check: gamma-adjusted FPR == alpha exactly
    rg = rng("selftest", 0, "benign")
    ben = rg.random(1000)
    s, g, na, ne = op_point(ben, 0.02)
    fp = (ben > s).sum() + g * (ben == s).sum()
    print(f"op_point self-check: realized FP={fp:.6f} target={0.02*1000:.6f} gamma={g:.4f}")
    print("PS_CORE_OK")
