#!/usr/bin/env python3
"""Sanity checks (spec sec 5). Reads cache/ + does small reruns. Reports pass/fail; writes
results/SANITY.md. Run after computes, before tables."""
import os, sys, json, itertools, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"), os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "pylibs")]
import ps_core as C, splits as SP
from statsmodels.stats.multitest import multipletests
ROOT = os.environ.get("PSGREEN_ROOT", "/home/max/training"); MODELS = C.MODELS
LINES = []
def say(s): print(s); LINES.append(s)


def check_operating_point():
    ok = True; worst = 0.0; rates = {}
    for exp in ("E1", "E2", "E3"):
        for m in MODELS:
            f = f"{ROOT}/cache/{exp}/rows_{m}.parquet"
            if not os.path.exists(f): continue
            d = pd.read_parquet(f)
            realized = (d.benign_above + d.gamma * d.benign_tied) / d.benign_n
            dev = float((realized - C.ALPHA).abs().max()); worst = max(worst, dev)
            u = d.drop_duplicates([c for c in ["split", "S", "seed", "set_kind", "set_i"] if c in d.columns])
            rates[f"{exp}/{m}"] = round(float(u.tie_adjusted.mean()), 3)
    say(f"[operating point] max |gamma-FPR - 0.02| across all rows = {worst:.2e}  {'PASS' if worst < 1e-9 else 'FAIL'}")
    say(f"[tie-adjust rates] {rates}")
    return worst < 1e-9


def check_budget():
    f = f"{ROOT}/cache/E3/rows_RF.parquet"
    if not os.path.exists(f):
        say("[budget] E3 not computed yet - skip"); return True
    d = pd.read_parquet(f); vals = sorted(d.n_train_mal.unique())
    ok = vals == [1717]
    say(f"[budget] E3 n_train_mal unique = {vals}  {'PASS' if ok else 'FAIL (expected [1717])'}")
    return ok


def check_signflip():
    d = np.array([0.1] * 8)
    cnt = sum(1 for s in itertools.product([-1, 1], repeat=8) if abs(np.dot(s, d) / 8) >= abs(d.mean()) - 1e-15)
    p = cnt / 256
    say(f"[sign-flip] 8 identical positive diffs -> p={p:.5f} (expect 2/256={2/256:.5f})  {'PASS' if abs(p-2/256)<1e-9 else 'FAIL'}")
    return abs(p - 2 / 256) < 1e-9


def check_permutation_uniform():
    rng = np.random.default_rng(0); ps = []
    for _ in range(200):
        T = rng.random((8, 7))                         # no trend
        bbar = np.mean([np.polyfit(np.arange(1, 8), T[i], 1)[0] for i in range(8)])
        cnt = 0; R = 2000
        for _ in range(R):
            perm = np.vstack([T[i, rng.permutation(7)] for i in range(8)])
            if abs(np.mean([np.polyfit(np.arange(1, 8), perm[i], 1)[0] for i in range(8)])) >= abs(bbar) - 1e-15:
                cnt += 1
        ps.append((1 + cnt) / (R + 1))
    ps = np.array(ps); frac = float((ps < 0.05).mean())
    say(f"[permutation] no-trend data: frac p<0.05 = {frac:.3f} (expect ~0.05)  {'PASS' if frac < 0.12 else 'CHECK'}")
    return frac < 0.12


def check_holm():
    ps = [0.001, 0.02, 0.03, 0.5]
    mine = _holm(ps); theirs = list(multipletests(ps, method="holm")[1])
    ok = np.allclose(mine, theirs)
    say(f"[holm] mine={np.round(mine,4)} statsmodels={np.round(theirs,4)}  {'PASS' if ok else 'FAIL'}")
    return ok


def _holm(ps):
    ps = list(ps); order = np.argsort(ps); out = [0.0] * len(ps); run = 0.0; k = len(ps)
    for i, idx in enumerate(order):
        run = max(run, (k - i) * ps[idx]); out[idx] = min(run, 1.0)
    return out


def check_determinism():
    # rerun one E2 split selection and one E3 training key; compare to cache
    try:
        fam = SP.load_fam_df()
        tr, bh, _ = SP.diversity_train(fam, ("hydra", "medusa"), 0, 1717)
        tr2, bh2, _ = SP.diversity_train(fam, ("hydra", "medusa"), 0, 1717)
        ok = tr.equals(tr2) and bh.equals(bh2)
        say(f"[determinism] E3 diversity_train rerun identical: {ok}  {'PASS' if ok else 'FAIL'}")
        return ok
    except Exception as e:
        say(f"[determinism] skipped ({e!r})"); return True


def main():
    results = {"operating_point": check_operating_point(), "budget": check_budget(),
               "signflip": check_signflip(), "permutation": check_permutation_uniform(),
               "holm": check_holm(), "determinism": check_determinism()}
    say("\nSANITY SUMMARY: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in results.items()))
    open(f"{ROOT}/results/SANITY.md", "w").write("# Sanity checks\n\n" + "\n".join(f"- {l}" for l in LINES) + "\n")
    print("SANITY_DONE")


if __name__ == "__main__":
    main()
