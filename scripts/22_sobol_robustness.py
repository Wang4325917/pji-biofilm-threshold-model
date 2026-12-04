import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
import sys, os, json
sys.path.insert(0,str(ROOT / "scripts"))
import numpy as np, pandas as pd, model_core as M
from SALib.sample import saltelli
from SALib.analyze import sobol
OUT=str(ROOT / "results/paper2")
prob={"num_vars":7,"names":["mu_max","k_rev","k_A","X","EC50_dorm","D_A","D_O2"],
 "bounds":[[0.4,1.6],[0.02,0.20],[0.6,2.4],[5000.,20000.],[50.,500.],[1e-11*3600,1e-9*3600],[1e-9*3600,2e-9*3600]]}
N=1024
X=saltelli.sample(prob,N,calc_second_order=False)
R=np.empty(len(X))
for i,row in enumerate(X):
    d=dict(zip(prob["names"],row)); d.update(t_max=72.,early_stop=False,k_bind=0.05)
    R[i]=M.simulate(200.,d)[1]
np.save(os.path.join(OUT,"resid72_raw.npy"),R)
out=[]
for name,tr in [("log10(r+1e-9)",lambda r:np.log10(np.maximum(r,1e-9))),
                ("log10(r+1e-2)",lambda r:np.log10(r+1e-2)),
                ("log10(r+1e-1)",lambda r:np.log10(r+1e-1))]:
    Si=sobol.analyze(prob,tr(R),calc_second_order=False,print_to_console=False)
    for j,nm in enumerate(prob["names"]):
        out.append({"transform":name,"parameter":nm,"S1":Si["S1"][j],"ST":Si["ST"][j],"ST_conf":Si["ST_conf"][j]})
df=pd.DataFrame(out); df.to_csv(os.path.join(OUT,"sobol_robustness_transform.csv"),index=False)
print(df.pivot(index="parameter",columns="transform",values="ST").round(3).to_string())
print("frac resid<1e-6: %.3f"%np.mean(R<1e-6))
