#!/usr/bin/env python3
"""
OOD-varied corrected-resampled-t-tests + 300-subset null.

Each resample: pick 2-4 random SEEN attack families (benign always seen), the rest
are UNSEEN. Train on 80% rows of each seen family + 80% benign; eval on all flows of
each unseen family, with 20% benign holdout as negatives. Per-resample metric =
macro over unseen families of {FNR (lower=better), ROC-AUC (higher=better)}.

Modes:
  ttests  -> curated sets green/green+yellow/all, 3 pairwise corrected t-tests,
             reporting BOTH FNR and AUC. Out: revamped/ood/<MODEL>/significance_<a>_<b>.csv
  null    -> green vs N=300 random subsets drawn from the NON-CONSTANT pool at
             green's live-feature count; empirical p for FNR and AUC.
             Out: revamped/null/<MODEL>_null.csv (+ _dist.csv)

Usage: PYTHONPATH=/home/max/training/pylibs python ood_experiment.py <RF|SVM|XGB|DT> <ttests|null> [N] [Kn]
"""
import os, sys, glob, warnings, itertools, numpy as np, pandas as pd
ROOT=os.environ.get("PSGREEN_ROOT", "/home/max/training"); sys.path.insert(0, os.path.join(ROOT,"pylibs")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
HERE=os.path.dirname(os.path.abspath(__file__))
FAMILIES=["hydra","medusa","metasploit","ncrack","nmap","paramiko","patator","sshpass"]
RHO=0.25
warnings.filterwarnings("ignore", message="X has feature names")

def famof(b):
    for f in FAMILIES:
        if b.startswith(f): return f
    return "unknown"
def load_all():
    parts=[]
    for f in glob.glob(f"{ROOT}/CIC-malicious/*.csv"):
        d=pd.read_csv(f,low_memory=False); d["family"]=famof(os.path.basename(f)); d["label"]=1; parts.append(d)
    for f in glob.glob(f"{ROOT}/CIC-benign/*.csv"):
        d=pd.read_csv(f,low_memory=False); d["family"]="benign"; d["label"]=0; parts.append(d)
    return pd.concat(parts, ignore_index=True)
def read_set(name): return [l.strip() for l in open(os.path.join(HERE,name+".txt")) if l.strip()]
def Xm(df, cols): return df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf], np.nan)

def build(model, seed):
    if model=="RF": return Pipeline([("i",SimpleImputer(strategy="median")),
        ("c",RandomForestClassifier(n_estimators=300,class_weight="balanced_subsample",random_state=seed,n_jobs=-1))])
    if model=="DT": return Pipeline([("i",SimpleImputer(strategy="median")),
        ("c",DecisionTreeClassifier(max_depth=10,min_samples_leaf=20,random_state=seed))])
    if model=="SVM": return Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),
        ("c",SVC(kernel="rbf",class_weight="balanced",random_state=seed))])
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=400,learning_rate=0.05,max_depth=6,min_child_weight=5,
        subsample=0.8,colsample_bytree=0.8,reg_lambda=2.0,gamma=0.0,tree_method="hist",
        eval_metric="logloss",random_state=seed,n_jobs=-1)
def scorer(model, Xtr, ytr, seed):
    if model=="SVM":
        c=build("SVM",seed).fit(Xtr,ytr); return (lambda Xe: c.decision_function(Xe)), 0.0
    c=build(model,seed).fit(Xtr,ytr); return (lambda Xe: c.predict_proba(Xe)[:,1]), 0.5

def make_resample(fam_df, seed):
    rng=np.random.default_rng(seed)
    kseen=int(rng.integers(2,5))                    # 2,3,4
    seen=list(rng.choice(FAMILIES, kseen, replace=False))
    unseen=[f for f in FAMILIES if f not in seen]
    ben=fam_df["benign"]; bi=rng.permutation(len(ben)); bc=int(round(len(ben)*0.8))
    ben_tr, ben_ho = ben.iloc[bi[:bc]], ben.iloc[bi[bc:]]
    parts=[ben_tr]
    for f in seen:
        g=fam_df[f]; idx=rng.permutation(len(g)); c=int(round(len(g)*0.8)); parts.append(g.iloc[idx[:c]])
    train=pd.concat(parts, ignore_index=True)
    return seen, unseen, train, ben_ho, {f:fam_df[f] for f in unseen}

TARGET_FPR=0.05
def eval_set(model, train, cols, ben_ho, unseen_held, seed):
    """Threshold fixed so benign FPR ~= TARGET_FPR (95th pct of benign-holdout scores).
    Returns macro FNR over unseen families at that operating point (AUC dropped)."""
    Xtr=Xm(train,cols); ytr=train["label"].astype(int).values
    sc,_=scorer(model,Xtr,ytr,seed)
    sb=sc(Xm(ben_ho,cols))
    thr=float(np.quantile(sb, 1.0-TARGET_FPR))      # 5% of benign above thr -> FPR~0.05
    fnrs=[1-float((sc(Xm(g,cols))>=thr).mean()) for f,g in unseen_held.items()]
    return float(np.mean(fnrs))

def ctest(d):
    d=np.asarray(d); K=len(d); md=d.mean(); vd=d.var(ddof=1); corr=1.0/K+RHO
    if vd>0: t=md/np.sqrt(corr*vd); p=float(2*stats.t.sf(abs(t),df=K-1))
    elif md==0: t,p=0.0,1.0
    else: t,p=np.sign(md)*np.inf,0.0
    return md,t,p

def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values, aligned to input order."""
    m=len(pvals); order=np.argsort(pvals); adj=np.empty(m); run=0.0
    for rank,idx in enumerate(order):
        val=min((m-rank)*pvals[idx], 1.0); run=max(run, val); adj[idx]=run
    return adj

def run_ttests(model, K=20):
    out=os.path.join(HERE,"ood_fpr05",model); os.makedirs(out,exist_ok=True)
    df=load_all(); fam_df={f:df[df.family==f].reset_index(drop=True) for f in FAMILIES+["benign"]}
    SETS=["green","green+yellow","all"]; cols={s:read_set(s) for s in SETS}
    FNR={s:[] for s in SETS}
    for si,seed in enumerate(range(2000,2000+K)):
        seen,unseen,train,ben_ho,held=make_resample(fam_df,seed)
        for s in SETS:
            FNR[s].append(eval_set(model,train,cols[s],ben_ho,held,seed))
        print(f"[{model} ttests] resample {si+1}/{K}  seen={seen}", flush=True)
    PAIRS=[("green","all"),("green","green+yellow"),("green+yellow","all")]
    stats_rows=[]
    for a,b in PAIRS:
        A,B=np.array(FNR[a]),np.array(FNR[b]); md,t,p=ctest(A-B)
        stats_rows.append((a,b,A,B,md,t,p))
    p_holm=holm([r[6] for r in stats_rows])                 # Holm over the 3 pairs (per model)
    rows=[]
    for (a,b,A,B,md,t,p),ph in zip(stats_rows,p_holm):
        row={"set1":a,"set2":b,"metric":"FNR@FPR0.05","K":K,
             "set1_mean":round(A.mean(),4),"set1_sd":round(A.std(ddof=1),4),
             "set2_mean":round(B.mean(),4),"set2_sd":round(B.std(ddof=1),4),
             "diff":round(md,4),"t":(round(t,3) if np.isfinite(t) else t),
             "p":round(p,4),"p_holm":round(float(ph),4),"sig":("yes" if ph<0.05 else "no")}
        rows.append(row)
        pd.DataFrame([row]).to_csv(os.path.join(out,f"significance_{a}_{b}.csv"),index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out,"significance_all.csv"),index=False)
    print(f"[{model} ttests] DONE  K={K}  wrote 3 pair CSVs + significance_all.csv (FNR@FPR0.05, Holm)", flush=True)

def run_null(model, N=300, Kn=10):
    out=os.path.join(HERE,"null_fpr05"); os.makedirs(out,exist_ok=True)
    df=load_all(); fam_df={f:df[df.family==f].reset_index(drop=True) for f in FAMILIES+["benign"]}
    allf=read_set("all"); green=read_set("green")
    const=[f for f in allf if pd.to_numeric(df[f],errors="coerce").nunique(dropna=True)<=1]
    live=[f for f in allf if f not in const]; green_live=[f for f in green if f not in const]
    k=len(green_live)
    print(f"[{model} null] constants={len(const)} live_pool={len(live)} green_live={k}", flush=True)
    resamps=[make_resample(fam_df,seed) for seed in range(3000,3000+Kn)]
    def mean_fnr(cols):
        return float(np.mean([eval_set(model,train,cols,ben_ho,held,seed)
                              for (seen,unseen,train,ben_ho,held),seed in zip(resamps,range(3000,3000+Kn))]))
    g_fnr=mean_fnr(green)
    rng=np.random.default_rng(777); vals=[]
    for i in range(N):
        vals.append(mean_fnr(list(rng.choice(live,k,replace=False))))
        if (i+1)%25==0: print(f"[{model} null] subset {i+1}/{N}", flush=True)
    nf=np.array(vals)
    pd.DataFrame({"subset":range(N),"FNR":nf}).to_csv(os.path.join(out,f"{model}_null_dist.csv"),index=False)
    p_fnr=(np.sum(nf<=g_fnr)+1)/(N+1)          # green better = lower FNR
    pct=float(np.mean(nf>g_fnr)*100)
    summ=[{"metric":"FNR@FPR0.05","green":round(g_fnr,4),"null_mean":round(nf.mean(),4),"null_sd":round(nf.std(ddof=1),4),
           "null_p05":round(np.percentile(nf,5),4),"null_p50":round(np.percentile(nf,50),4),"null_p95":round(np.percentile(nf,95),4),
           "green_beats_pct":round(pct,1),"empirical_p":round(p_fnr,4),"green_sig_better":("yes" if p_fnr<0.05 else "no")}]
    pd.DataFrame(summ).to_csv(os.path.join(out,f"{model}_null.csv"),index=False)
    print(f"[{model} null] DONE  FNR@FPR0.05 green={g_fnr:.4f}  empirical_p={p_fnr:.4f}", flush=True)

if __name__=="__main__":
    model=sys.argv[1]; mode=sys.argv[2]
    if mode=="ttests": run_ttests(model)
    else: run_null(model, N=int(sys.argv[3]) if len(sys.argv)>3 else 300, Kn=int(sys.argv[4]) if len(sys.argv)>4 else 10)
