import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
import sys,os,time
sys.path.insert(0,str(ROOT / "scripts"))
import numpy as np, pandas as pd, model_core as M
from SALib.sample import saltelli
from SALib.analyze import sobol
OUT=str(ROOT / "results/paper2")
t0=time.time(); rng=np.random.default_rng(99)
# R=10 prior MC n=300
LO={"D_O2":1e-9*3600,"mu_max":0.4,"X":5000.,"Y_xO2":0.6,"S_O2":0.15,"k_rev":0.02,"k_A":0.3,"EC50_dorm":50.,"K_O2":0.02}
HI={"D_O2":2e-9*3600,"mu_max":1.6,"X":20000.,"Y_xO2":1.0,"S_O2":0.60,"k_rev":0.20,"k_A":2.4,"EC50_dorm":500.,"K_O2":0.20}
for R in [10,50]:
    vals=[]
    for _ in range(300):
        d={k:LO[k]+rng.random()*(HI[k]-LO[k]) for k in LO}; d["O2_star"]=0.02*d["S_O2"]
        t,_=M.simulate(R,d); vals.append(t if np.isfinite(t) else 1100.)
    v=np.array(vals); n=len(v); p=np.mean(v>=1100)
    se=np.sqrt(p*(1-p)/n)
    pd.Series({"R_um":R,"n":n,"median":np.median(v),"p_clear":1-p,"ci_lo":1-p-1.96*se,"ci_hi":1-p+1.96*se}).to_csv(os.path.join(OUT, "mc300_R%d.csv" % R))
    print(R,"n",n,"median %.1f"%np.median(v),"clear %.2f CI %.2f-%.2f"%(1-p,1-p-1.96*se,1-p+1.96*se),flush=True)
# Sobol with K_O2
prob={"num_vars":9,"names":["mu_max","k_rev","k_A","X","EC50_dorm","D_A","S_O2","D_O2","K_O2"],
 "bounds":[[0.4,1.6],[0.02,0.20],[0.3,2.4],[5000.,20000.],[50.,500.],
           [1e-11*3600,1e-9*3600],[0.15,0.60],[1e-9*3600,2e-9*3600],[0.02,0.20]]}
N=256; X=saltelli.sample(prob,N,calc_second_order=False); Rr=np.empty(len(X))
for i,row in enumerate(X):
    d=dict(zip(prob["names"],row)); d["O2_star"]=0.02*d["S_O2"]; d.update(t_max=72.,early_stop=False,k_bind=0.05)
    Rr[i]=M.simulate(50.,d)[1]
rows=[]
for nm,y in [("raw fraction",Rr),("log10(r+1e-3)",np.log10(Rr+1e-3))]:
    Si=sobol.analyze(prob,y,calc_second_order=False,print_to_console=False)
    for j,pn in enumerate(prob["names"]):
        rows.append({"transform":nm,"parameter":pn,"S1":Si["S1"][j],"ST":Si["ST"][j],"ST_conf":Si["ST_conf"][j]})
df=pd.DataFrame(rows); df.to_csv(OUT+r"\sobol_bone_KO2.csv",index=False)
print(df.pivot(index="parameter",columns="transform",values="ST").round(3).to_string())
print("DONE %.0fs"%(time.time()-t0))
