import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
import sys, os, time
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd, model_core as M
OUT=str(ROOT / "results/paper2")
rng=np.random.default_rng(707)
AF=5.0
LO={"D_O2":1e-9*3600,"mu_max":0.4,"X":5000.,"Y_xO2":0.6,"S_O2":0.15,"k_rev":0.02,"k_A":0.48,"EC50_dorm":50.,"K_O2":0.02}
HI={"D_O2":2e-9*3600,"mu_max":1.6,"X":20000.,"Y_xO2":1.0,"S_O2":0.60,"k_rev":0.20,"k_A":2.4,"EC50_dorm":500.,"K_O2":0.20}
rows=[]
for R in [10,25,50,100]:
    vals=[]
    for _ in range(300):
        d={k:LO[k]+rng.random()*(HI[k]-LO[k]) for k in LO}; d["O2_star"]=0.02*d["S_O2"]; d["A_bulk"]=AF
        t,_=M.simulate(R,d); vals.append(t if np.isfinite(t) else 1100.)
    v=np.array(vals); p=np.mean(v>=1100); n=len(v); se=np.sqrt(p*(1-p)/n)
    rows.append({"R_um":R,"n":n,"median":float(np.median(v)),"clear":float(1-p),
                 "ci_lo":float(1-p-1.96*se),"ci_hi":float(1-p+1.96*se)})
    print(R,rows[-1],flush=True)
pd.DataFrame(rows).to_csv(OUT+r"\mc300_free.csv",index=False)
# free D_A x EC50
DA=[1e-11,2e-11,5e-11,1e-10,2e-10,5e-10,1e-9]; EC=[1.,3.,10.,30.,100.,300.,1000.]
rows=[]
for R in [50,100]:
    for da in DA:
        for ec in EC:
            t,_=M.simulate(R,{"D_A":da*3600,"EC50_dorm":ec,"k_bind":0.05,"A_bulk":AF})
            rows.append({"R_um":R,"D_A":da,"EC50_dorm":ec,"t99":t if np.isfinite(t) else 1100.})
pd.DataFrame(rows).to_csv(OUT+r"\scan_DA_EC50_free.csv",index=False)
print("DONE")
