import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""
Step 24 — 72-h residual Sobol at the converged time step (dt = 0.03125 h).

Same design as step 21 section 4.3 but with the temporal discretisation fixed,
so the indices are not contaminated by Euler/splitting error.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M
from SALib.sample import saltelli
from SALib.analyze import sobol

OUT = str(ROOT / "results/paper2")
prob = {
    "num_vars": 7,
    "names": ["mu_max", "k_rev", "k_A", "X", "EC50_dorm", "D_A", "D_O2"],
    "bounds": [[0.4, 1.6], [0.02, 0.20], [0.6, 2.4], [5000.0, 20000.0],
               [50.0, 500.0], [1e-11 * 3600, 1e-9 * 3600], [1.0e-9 * 3600, 2.0e-9 * 3600]],
}
N = int(os.environ.get("N_RES", 1024))
X = saltelli.sample(prob, N, calc_second_order=False)
R = np.empty(len(X))
t0 = time.time()
for i, row in enumerate(X):
    d = dict(zip(prob["names"], row))
    d.update(t_max=72.0, early_stop=False, k_bind=0.05)
    R[i] = M.simulate(200.0, d)[1]
    if i % 2000 == 0:
        print("%d/%d  %.0fs" % (i, len(X), time.time() - t0), flush=True)
np.save(os.path.join(OUT, "resid72_fine_dt.npy"), R)

rows = []
for name, y in [("raw fraction", R),
                ("log10(r+1e-3)", np.log10(R + 1e-3)),
                ("log10(r+1e-9)", np.log10(np.maximum(R, 1e-9)))]:
    Si = sobol.analyze(prob, y, calc_second_order=False, print_to_console=False)
    for j, nm in enumerate(prob["names"]):
        rows.append({"transform": name, "parameter": nm, "S1": Si["S1"][j],
                     "ST": Si["ST"][j], "ST_conf": Si["ST_conf"][j]})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "sobol_residual_fine_dt.csv"), index=False)
print(df.pivot(index="parameter", columns="transform", values="ST").round(3).to_string())
print("DONE %.0fs" % (time.time() - t0))
