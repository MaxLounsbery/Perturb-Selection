#!/usr/bin/env python3
"""Shared split builders for E1/E2 (random family splits) and E3 (diversity subsets).
Flow-level (D1). Train = all flows of the training families + benign 80%; test = held-out
families (all flows) + benign 20%. All randomness from rng(experiment, split, purpose)."""
import numpy as np, pandas as pd
import ps_core as C


def load_fam_df():
    df = C.E.load_all()
    return {f: df[df.family == f].reset_index(drop=True) for f in C.FAMILIES + ["benign"]}


def benign_split(fam_df, experiment, key):
    nb = len(fam_df["benign"]); perm = C.rng(experiment, key, "benign").permutation(nb)
    c = int(round(nb * 0.8))
    return fam_df["benign"].iloc[perm[:c]], fam_df["benign"].iloc[perm[c:]].reset_index(drop=True)


def random_split(fam_df, experiment, split):
    """E1/E2: n_train~U{2,3,4} training families (all their flows), rest held out; benign 80/20."""
    rg = C.rng(experiment, split, "families")
    n_train = int(rg.integers(2, 5))
    seen = sorted(rg.choice(C.FAMILIES, n_train, replace=False).tolist())
    unseen = [f for f in C.FAMILIES if f not in seen]
    ben_tr, ben_ho = benign_split(fam_df, experiment, split)
    train = pd.concat([ben_tr] + [fam_df[f] for f in seen], ignore_index=True)
    return seen, unseen, train, ben_ho


def diversity_train(fam_df, S, seed, B):
    """E3: each family in S contributes floor(B/m); the B mod m remainder goes one-each to random
    families in S (D7). Flows from the front of a fixed per-(family,seed) permutation. Asserts total=B."""
    m = len(S); base = B // m; rem = B - base * m
    extra = set()
    if rem:
        extra = set(C.rng("E3", f"{'+'.join(sorted(S))}|{seed}", "remainder").choice(
            sorted(S), rem, replace=False).tolist())
    parts = []; seen_ho = []
    for f in sorted(S):
        take = base + (1 if f in extra else 0)
        perm = C.rng("E3", f"{f}|{seed}", "famperm").permutation(len(fam_df[f]))
        parts.append(fam_df[f].iloc[perm[:take]])
        seen_ho.append(fam_df[f].iloc[perm[take:]])
    ben_tr, ben_ho = benign_split(fam_df, "E3", seed)
    train = pd.concat([ben_tr] + parts, ignore_index=True)
    n_mal = sum(len(p) for p in parts)
    assert n_mal == B, f"budget {n_mal} != {B} for S={S} seed={seed}"
    return train, ben_ho, (pd.concat(seen_ho, ignore_index=True) if seen_ho else None)
