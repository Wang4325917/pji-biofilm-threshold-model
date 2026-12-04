import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
import sys, os
sys.path.insert(0,str(ROOT / "scripts"))
import numpy as np, pandas as pd, model_core as M
from SALib.sample import saltelli
from SALib.analyze import sobol
OUT=str(ROOT / "results/paper2")
prob={"num_vars":8,"names":["mu_max","k_rev","k_A","X","EC50_dorm","D_A","S_O2","D_O2"],
 "bounds":[[0.4,1.6],[0.02,0.20],[0.3,2.4],[5000.,20000.],[50.,500.],
           [1e-11*3600,1e-9*3600],[0.15,0.60],[1e-9*3600,2e-9*3600]]}
N=256
X=saltelli.sample(prob,N,calc_second_order=False)
R=np.empty(len(X))
for i,row in enumerate(X):
    d=dict(zip(prob["names"],row)); d["O2_star"]=0.02*d["S_O2"]
    d.update(t_max=72.,early_stop=False,k_bind=0.05)
    R[i]=M.simulate(50.,d)[1]
np.save(os.path.join(OUT,"resid72_bone.npy"),R)
rows=[]
for name,y in [("raw fraction",R),("log10(r+1e-3)",np.log10(R+1e-3))]:
    Si=sobol.analyze(prob,y,calc_second_order=False,print_to_console=False)
    for j,nm in enumerate(prob["names"]):
        rows.append({"transform":name,"parameter":nm,"S1":Si["S1"][j],"ST":Si["ST"][j]})
df=pd.DataFrame(rows); df.to_csv(os.path.join(OUT,"sobol_bone.csv"),index=False)
print(df.pivot(index="parameter",columns="transform",values="ST").round(3).to_string())
