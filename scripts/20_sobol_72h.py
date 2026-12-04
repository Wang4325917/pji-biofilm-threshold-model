import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M
from SALib.sample import saltelli
from SALib.analyze import sobol
OUT = str(ROOT / "results/paper2")
prob = {"num_vars": 6,
        "names": ["mu_max","k_A","EC50","EC50_dorm","X","D_A"],
        "bounds": [[0.4,1.6],[0.6,2.0],[0.5,2.0],[50.0,500.0],[5000.0,20000.0],[1e-11*3600,1e-9*3600]]}
N = 256
Xs = saltelli.sample(prob, N, calc_second_order=False)
Y = np.empty(len(Xs))
for i,row in enumerate(Xs):
    _, res = M.simulate(125.0, dict(zip(prob["names"], row), t_max=72.0, early_stop=False))
    Y[i] = np.log10(res + 1e-8)
Si = sobol.analyze(prob, Y, calc_second_order=False, print_to_console=False)
df = pd.DataFrame({"parameter":prob["names"],"S1":Si["S1"],"S1_conf":Si["S1_conf"],
                   "ST":Si["ST"],"ST_conf":Si["ST_conf"]}).sort_values("ST",ascending=False)
df.to_csv(os.path.join(OUT,"sobol_72h_R125.csv"), index=False)
print(df.round(3).to_string(index=False))
print("residual range: %.4f - %.4f"%(10**Y.min(),10**Y.max()))
