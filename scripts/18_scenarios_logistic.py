import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""
Step 18 — Scenarios and negative control with logistic growth (carrying capacity X).
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M

OUT = str(ROOT / "results/paper2")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.linewidth": 0.8})

SCEN = {
    "S0 standard vancomycin": dict(A_bulk=10.0),
    "S1 high-dose vancomycin": dict(A_bulk=100.0),
    "S2 hyperbaric oxygen": dict(A_bulk=10.0, o2_scale=2.0),
    "S3 immune restoration": dict(A_bulk=10.0, k_H=0.5),
    "S4 S2 + S3": dict(A_bulk=10.0, o2_scale=2.0, k_H=0.5),
}
Rs = [5, 25, 50, 75, 100, 125, 150, 200, 300, 400]
rows = []
for name, p in SCEN.items():
    for R in Rs:
        t99, resid = M.simulate(R, p)
        rows.append({"scenario": name, "R_um": R, "t99_h": t99, "residual": resid,
                     "failed": bool(not np.isfinite(t99))})
sc = pd.DataFrame(rows)
sc.to_csv(os.path.join(OUT, "scenarios_logistic.csv"), index=False)
print(sc.pivot(index="R_um", columns="scenario", values="t99_h").round(1).to_string())

neg = []
for R in Rs:
    t99, _ = M.simulate(R, {"k_dorm": 0.0, "A_bulk": 10.0})
    neg.append({"R_um": R, "t99_no_dormancy": t99})
neg = pd.DataFrame(neg)
neg.to_csv(os.path.join(OUT, "negative_control_logistic.csv"), index=False)
print("\nnegative control:")
print(neg.round(2).to_string(index=False))

fig, ax = plt.subplots(figsize=(4.0, 3.0))
for name in SCEN:
    s = sc[sc.scenario == name]
    ax.plot(s.R_um, s.t99_h.fillna(1100), marker="o", ms=3, label=name)
ax.axvspan(5, 50, color="grey", alpha=0.15)
ax.set_xlabel("Aggregate radius R (um)")
ax.set_ylabel("Time to 99% clearance (h)")
ax.set_yscale("log"); ax.legend(fontsize=6, frameon=False)
ax.set_title("Intervention scenarios", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "scenarios_logistic.png"), dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.0, 2.6))
ax.plot(neg.R_um, neg.t99_no_dormancy, "o-", label="k_dorm = 0")
s0 = sc[sc.scenario == "S0 standard vancomycin"]
ax.plot(s0.R_um, s0.t99_h, "s-", label="k_dorm = 0.5")
ax.axvspan(5, 50, color="grey", alpha=0.15)
ax.set_xlabel("Aggregate radius R (um)")
ax.set_ylabel("Time to 99% clearance (h)")
ax.set_yscale("log"); ax.legend(frameon=False, fontsize=7)
ax.set_title("Internal control: dormancy switch off", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "negative_control_logistic.png"), dpi=300); plt.close()

json.dump({"rstar_analytic": M.r_core_um()},
          open(os.path.join(OUT, "scenarios_logistic_summary.json"), "w"), indent=2)
print("\nDONE")
