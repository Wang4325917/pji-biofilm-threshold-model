import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
import sys,os,time
sys.path.insert(0,str(ROOT / "scripts"))
import numpy as np, pandas as pd, model_core as M
from scipy.stats import norm
OUT=str(ROOT / "results/paper2"); rng=np.random.default_rng(909); AF=5.0
LO={"D_O2":1e-9*3600,"X":5000.,"Y_xO2":0.6,"S_O2":0.15,"k_rev":0.02,"k_A":0.48,"EC50_dorm":50.,"K_O2":0.02}
HI={"D_O2":2e-9*3600,"X":20000.,"Y_xO2":1.0,"S_O2":0.60,"k_rev":0.20,"k_A":2.4,"EC50_dorm":500.,"K_O2":0.20}
rows=[]
for R in [10,50,100]:
    for rho in [0.0,-0.3,-0.5,-0.7]:
        vals=[]
        for _ in range(200):
            d={k:LO[k]+rng.random()*(HI[k]-LO[k]) for k in LO}
            if rho==0.0: d["mu_max"]=0.4+rng.random()*1.2
            else:
                z1=rng.standard_normal(); z2=rho*z1+np.sqrt(1-rho**2)*rng.standard_normal()
                d["k_A"]=LO["k_A"]+norm.cdf(z1)*(HI["k_A"]-LO["k_A"])
                d["mu_max"]=0.4+norm.cdf(z2)*1.2
            d["O2_star"]=0.02*d["S_O2"]; d["A_bulk"]=AF
            t,_=M.simulate(R,d); vals.append(t if np.isfinite(t) else 1100.)
        v=np.array(vals)
        rows.append({"R_um":R,"rho":rho,"median":float(np.median(v)),"clear":float(np.mean(v<1100))})
        print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(OUT+r"\copula3.csv",index=False)
