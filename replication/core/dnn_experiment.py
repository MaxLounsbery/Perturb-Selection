#!/usr/bin/env python3
"""
DNN (torch, GPU) null + cross-set t-tests, slotted into ood_experiment's EXACT
paired framework. We import ood_experiment and monkeypatch its `scorer` so that
model=="DNN" returns a torch MLP scorer; everything else (make_resample, the
FPR=0.05 eval_set, run_null's 300-subset generation with rng(777), run_ttests'
corrected resampled paired t-test, seeds 3000-3009 / 2000-2019) is reused
UNCHANGED. => DNN results are paired and directly comparable to RF/SVM/XGB/DT.

Architecture mirrors the agreed sklearn MLP: median impute -> QuantileTransformer
(normal) -> 128->64 ReLU -> 1 logit, Adam(lr=1e-3, weight_decay=1e-3),
BCEWithLogits, batch=256, max 200 epochs, early stop (patience 15) on a 10%
stratified val split. SINGLE init per resample, torch seed = resample seed
(deterministic, reproducible, paired).

Usage: PYTHONPATH=/home/max/training/pylibs python dnn_experiment.py <null|ttests> [N] [Kn]
Out: revamped/null_fpr05/DNN_null.csv (+ _dist), revamped/ood_fpr05/DNN/significance_*.csv
"""
import os, sys, warnings, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ood_experiment as E
import torch, torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)

def make_dnn_scorer(Xtr_df, ytr, seed):
    """Fit impute+quantile+torch-MLP on train; return (score_fn -> P(attack), 0.5).
    Deterministic given seed. Raises on non-finite scores (error-catching)."""
    X = np.asarray(Xtr_df.values, dtype=np.float64)
    imp = SimpleImputer(strategy="median").fit(X)
    Xi = np.nan_to_num(imp.transform(X), nan=0.0, posinf=0.0, neginf=0.0)
    nq = int(min(1000, max(10, Xi.shape[0])))   # cap to avoid n_quantiles>n warning; matches prior MLP defaults otherwise
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=nq,
                             random_state=seed).fit(Xi)
    Xs = qt.transform(Xi).astype(np.float32)
    y = np.asarray(ytr, dtype=np.float32)
    strat = y if (y.sum() >= 2 and (len(y) - y.sum()) >= 2) else None
    Xtr2, Xval, ytr2, yval = train_test_split(Xs, y, test_size=0.1, random_state=seed, stratify=strat)

    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = MLP(Xs.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    Xtr_t = torch.tensor(Xtr2, device=DEVICE); ytr_t = torch.tensor(ytr2, device=DEVICE)
    Xval_t = torch.tensor(Xval, device=DEVICE); yval_t = torch.tensor(yval, device=DEVICE)
    n = Xtr_t.shape[0]; bs = 256
    best = float("inf"); best_state = None; bad = 0; patience = 15
    for epoch in range(200):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(lossf(model(Xval_t), yval_t).item())
        if vl < best - 1e-4:
            best = vl; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    def score_fn(Xe_df):
        Xe = np.nan_to_num(imp.transform(np.asarray(Xe_df.values, dtype=np.float64)),
                           nan=0.0, posinf=0.0, neginf=0.0)
        Xe = qt.transform(Xe).astype(np.float32)
        with torch.no_grad():
            s = torch.sigmoid(model(torch.tensor(Xe, device=DEVICE))).cpu().numpy()
        if not np.isfinite(s).all():
            raise ValueError(f"non-finite DNN scores (seed={seed}, n={len(s)})")
        return s
    return score_fn, 0.5

# ---- monkeypatch: route DNN through torch, everything else unchanged ----
_orig_scorer = E.scorer
def scorer_with_dnn(model, Xtr, ytr, seed):
    if model == "DNN":
        return make_dnn_scorer(Xtr, ytr, seed)
    return _orig_scorer(model, Xtr, ytr, seed)
E.scorer = scorer_with_dnn

if __name__ == "__main__":
    mode = sys.argv[1]
    print(f"[DNN] device={DEVICE} torch={torch.__version__} "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}", flush=True)
    if mode == "null":
        N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
        Kn = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        E.run_null("DNN", N=N, Kn=Kn)
    elif mode == "ttests":
        E.run_ttests("DNN", K=int(sys.argv[2]) if len(sys.argv) > 2 else 20)
    else:
        raise SystemExit("mode must be null|ttests")
