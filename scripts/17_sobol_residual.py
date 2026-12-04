import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""
Step 17 — Sobol on residual biomass at 6 weeks.

t99 is censored in ~48% of parameter draws at R = 150 um, which makes it a poor
Sobol target. The residual fraction at 6 weeks is continuous and interpretable.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M
from SALib.sample import saltelli
from SALib.analyze import sobol

OUT = str(ROOT / "results/paper2")
os.makedirs(OUT, exist_ok=True)

prob = {
    "num_vars": 6,
    "names": ["D_O2", "mu_max", "X", "k_dorm", "EC50_dorm", "D_A"],
    "bounds": [[1.0e-9 * 3600, 2.0e-9 * 3600],
               [0.4, 1.6],
               [5000.0, 20000.0],
               [0.25, 1.0],
               [50.0, 500.0],
               [1e-11 * 3600, 1e-9 * 3600]],
}
N = 128
Xs = saltelli.sample(prob, N, calc_second_order=False)
Y = np.empty(len(Xs))
for i, row in enumerate(Xs):
    _, resid = M.simulate(150.0, dict(zip(prob["names"], row), t_max=336.0, early_stop=False))
    Y[i] = np.log10(resid + 1e-6)

Si = sobol.analyze(prob, Y, calc_second_order=False, print_to_console=False)
df = pd.DataFrame({"parameter": prob["names"], "S1": Si["S1"], "S1_conf": Si["S1_conf"],
                   "ST": Si["ST"], "ST_conf": Si["ST_conf"]}).sort_values("ST", ascending=False)
df.to_csv(os.path.join(OUT, "sobol_residual.csv"), index=False)
print("=== Sobol, log residual biomass at 2 weeks (R = 150 um, fixed horizon) ===")
print(df.round(3).to_string(index=False))
print("\nresidual range: %.5f - %.5f" % (10 ** Y.min(), 10 ** Y.max()))

json.dump({"top": df.iloc[0].to_dict(), "n_runs": int(len(Xs))},
          open(os.path.join(OUT, "sobol_residual_summary.json"), "w"), indent=2, default=str)
print("DONE")
