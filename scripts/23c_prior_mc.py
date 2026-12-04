import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""Step 23c — prior Monte Carlo of t99 (k_rev propagated) at converged settings."""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M

OUT = str(ROOT / "results/paper2")
LO = {"D_O2": 1e-9 * 3600, "mu_max": 0.4, "X": 5000.0, "Y_xO2": 0.6,
      "S_O2": 4.0, "O2_star": 0.06, "k_rev": 0.02, "k_A": 0.6, "EC50_dorm": 50.0}
HI = {"D_O2": 2e-9 * 3600, "mu_max": 1.6, "X": 20000.0, "Y_xO2": 1.0,
      "S_O2": 8.0, "O2_star": 0.30, "k_rev": 0.20, "k_A": 2.4, "EC50_dorm": 500.0}
rng = np.random.default_rng(20261203)
NDRAW = int(os.environ.get("NDRAW", 200))
rows = []
for R in [50, 100, 150, 200, 300]:
    t0 = time.time()
    vals = []
    for i in range(NDRAW):
        d = {k: LO[k] + rng.random() * (HI[k] - LO[k]) for k in LO}
        t, _ = M.simulate(R, d)
        vals.append(t if np.isfinite(t) else 1100.0)
    vals = np.array(vals)
    rows.append({"R_um": R, "n": NDRAW, "p5": np.percentile(vals, 5),
                 "p25": np.percentile(vals, 25), "median": np.median(vals),
                 "p75": np.percentile(vals, 75), "p95": np.percentile(vals, 95),
                 "frac_censored_6wk": float(np.mean(vals >= 1100))})
    print("R=%d done in %.0fs (cens %.2f)" % (R, time.time() - t0, np.mean(vals >= 1100)), flush=True)
mc = pd.DataFrame(rows)
mc.to_csv(os.path.join(OUT, "t99_prior_mc.csv"), index=False)
print(mc.round(1).to_string(index=False))

rows = []
for R in [150, 200, 300]:
    vals = []
    for kr in rng.uniform(0.02, 0.20, 200):
        t, _ = M.simulate(R, {"k_rev": kr})
        vals.append(t if np.isfinite(t) else 1100.0)
    vals = np.array(vals)
    rows.append({"R_um": R, "p5": np.percentile(vals, 5), "median": np.median(vals),
                 "p95": np.percentile(vals, 95)})
krev = pd.DataFrame(rows)
krev.to_csv(os.path.join(OUT, "t99_krev_propagation.csv"), index=False)
print(krev.round(1).to_string(index=False))
print("DONE")
