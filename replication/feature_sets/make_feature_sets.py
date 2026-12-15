#!/usr/bin/env python3
"""
Feature-set definitions from FEATURES.jpg (user-corrected green/yellow/red),
EXACT rustiflow-cic column names. Leaky features removed from EVERY set.
Writes: green.txt, green+yellow.txt, all.txt, randomA.txt, randomB.txt, randomC.txt
randomA/B/C = random |green|-sized subsets of all (seeds 1/2/3).
"""
import os, random, glob, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))

# (exact CIC column, tier) in image order. tier g/y/r.
FEATURES = [
    ("Flow ID","g"),("Src IP","r"),("Src Port","r"),("Dst IP","g"),("Dst Port","g"),("Protocol","g"),
    ("Timestamp","r"),("Flow Duration","r"),("Total Fwd Packet","r"),("Total Bwd packets","y"),
    ("Total Length of Fwd Packet","r"),("Total Length of Bwd Packet","y"),
    ("Fwd Packet Length Max","r"),("Fwd Packet Length Min","r"),("Fwd Packet Length Mean","y"),("Fwd Packet Length Std","y"),
    ("Bwd Packet Length Max","g"),("Bwd Packet Length Min","g"),("Bwd Packet Length Mean","g"),("Bwd Packet Length Std","g"),
    ("Flow Bytes/s","y"),("Flow Packets/s","y"),("Flow IAT Mean","g"),("Flow IAT Std","g"),
    ("Flow IAT Max","g"),("Flow IAT Min","g"),("Fwd IAT Total","r"),("Fwd IAT Mean","y"),("Fwd IAT Std","y"),("Fwd IAT Max","r"),
    ("Fwd IAT Min","r"),("Bwd IAT Total","g"),("Bwd IAT Mean","g"),("Bwd IAT Std","g"),("Bwd IAT Max","g"),("Bwd IAT Min","g"),
    ("Fwd PSH Flags","r"),("Bwd PSH Flags","r"),("Fwd URG Flags","y"),("Bwd URG Flags","g"),("Fwd RST Flags","y"),("Bwd RST Flags","g"),
    ("Fwd Header Length","r"),("Bwd Header Length","g"),("Fwd Packets/s","r"),("Bwd Packets/s","g"),
    ("Packet Length Min","r"),("Packet Length Max","r"),("Packet Length Mean","y"),("Packet Length Std","y"),("Packet Length Variance","r"),
    ("FIN Flag Count","r"),("SYN Flag Count","r"),("RST Flag Count","r"),("PSH Flag Count","r"),("ACK Flag Count","r"),
    ("URG Flag Count","r"),("CWR Flag Count","r"),("ECE Flag Count","r"),("Down/Up Ratio","y"),
    ("Average Packet Size","y"),("Fwd Segment Size Avg","y"),("Bwd Segment Size Avg","y"),
    ("Fwd Bytes/Bulk Avg","y"),("Fwd Packet/Bulk Avg","y"),("Fwd Bulk Rate Avg","r"),
    ("Bwd Bytes/Bulk Avg","g"),("Bwd Packet/Bulk Avg","g"),("Bwd Bulk Rate Avg","g"),
    ("Subflow Fwd Packets","r"),("Subflow Fwd Bytes","r"),("Subflow Bwd Packets","g"),("Subflow Bwd Bytes","g"),
    ("FWD Init Win Bytes","r"),("Bwd Init Win Bytes","g"),("Fwd Act Data Pkts","r"),("Fwd Seg Size Min","y"),
    ("Active Mean","g"),("Active Std","g"),("Active Max","g"),("Active Min","g"),
    ("Idle Mean","g"),("Idle Std","g"),("Idle Max","g"),("Idle Min","g"),
    ("ICMP Code","g"),("ICMP Type","g"),("Total Connection Flow Time","r"),
]
LEAKY = {"Flow ID","Src IP","Src Port","Dst IP","Timestamp"}

def main():
    names=[n for n,_ in FEATURES]
    assert len(names)==len(set(names))==88, f"expected 88 unique, got {len(names)}/{len(set(names))}"
    hdr=set(pd.read_csv(glob.glob(os.path.join(os.environ.get("PSGREEN_ROOT", "/home/max/training"), "CIC-malicious", "*.csv"))[0],nrows=0).columns)
    miss=[n for n in names if n not in hdr]; assert not miss, f"not columns: {miss}"

    green=[n for n,t in FEATURES if t=="g" and n not in LEAKY]
    yellow=[n for n,t in FEATURES if t=="y" and n not in LEAKY]
    gy=green+yellow
    allf=[n for n,t in FEATURES if n not in LEAKY]
    idx={n:i for i,n in enumerate(names)}
    def w(fn,lst): open(os.path.join(HERE,fn),"w").write("\n".join(lst)+"\n")
    w("green.txt",green); w("green+yellow.txt",gy); w("all.txt",allf)
    for nm,sd in [("randomA",1),("randomB",2),("randomC",3)]:
        w(f"{nm}.txt", sorted(random.Random(sd).sample(allf,len(green)), key=idx.get))
    # remove stale standalone yellow.txt if present
    yp=os.path.join(HERE,"yellow.txt")
    if os.path.exists(yp): os.remove(yp)
    tiers={t:sum(1 for _,x in FEATURES if x==t) for t in "gyr"}
    print(f"image tiers: green={tiers['g']} yellow={tiers['y']} red={tiers['r']} (total {sum(tiers.values())})")
    print(f"leaky removed everywhere: {sorted(LEAKY)}")
    print(f"green.txt={len(green)}  green+yellow.txt={len(gy)}  all.txt={len(allf)}  randomA/B/C={len(green)} each")

if __name__=="__main__": main()
