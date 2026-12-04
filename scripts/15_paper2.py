import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""
Step 15 — Paper 2 analyses.

A. Sobol global sensitivity of R* (analytic) and of t99 at R = 150 um
B. Intervention scenarios S0-S4 across aggregate radius
C. Identifiability: R* depends on one lumped parameter
D. Negative control: k_dorm = 0 removes the ceiling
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

from SALib.sample import saltelli
from SALib.analyze import sobol

OUT = str(ROOT / "results/paper2")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.linewidth": 0.8})

# ---------------------------------------------------------------- A1. Sobol on R*
prob_r = {
    "num_vars": 6,
    "names": ["D_O2", "mu_max", "X", "Y_xO2", "S_O2", "O2_star"],
    "bounds": [[1.0e-9 * 3600, 2.0e-9 * 3600],
               [0.4, 1.6],
               [5000.0, 20000.0],
               [0.6, 1.0],
               [4.0, 8.0],
               [0.06, 0.30]],
}
N_R = 512
Xr = saltelli.sample(prob_r, N_R, calc_second_order=False)
Yr = np.array([M.r_core_um(dict(zip(prob_r["names"], row))) for row in Xr])
Si_r = sobol.analyze(prob_r, Yr, calc_second_order=False, print_to_console=False)
df_r = pd.DataFrame({"parameter": prob_r["names"],
                     "S1": Si_r["S1"], "S1_conf": Si_r["S1_conf"],
                     "ST": Si_r["ST"], "ST_conf": Si_r["ST_conf"]})
df_r.sort_values("ST", ascending=False).to_csv(os.path.join(OUT, "sobol_Rstar.csv"), index=False)
print("=== Sobol, R* ===")
print(df_r.sort_values("ST", ascending=False).round(3).to_string(index=False))

# ---------------------------------------------------------------- A2. Sobol on t99 at R=150
prob_t = {
    "num_vars": 6,
    "names": ["D_O2", "mu_max", "X", "k_dorm", "EC50_dorm", "D_A"],
    "bounds": [[1.0e-9 * 3600, 2.0e-9 * 3600],
               [0.4, 1.6],
               [5000.0, 20000.0],
               [0.25, 1.0],
               [50.0, 500.0],
               [1e-11 * 3600, 1e-9 * 3600]],
}
N_T = 128
Xt = saltelli.sample(prob_t, N_T, calc_second_order=False)
Yt = np.empty(len(Xt))
for i, row in enumerate(Xt):
    t99, resid = M.simulate(150.0, dict(zip(prob_t["names"], row)))
    Yt[i] = t99 if np.isfinite(t99) else 1008.0      # censored at 6 weeks
cens = float(np.mean(~np.isfinite(Yt))) if False else float(np.mean(Yt >= 1008.0))
Si_t = sobol.analyze(prob_t, Yt, calc_second_order=False, print_to_console=False)
df_t = pd.DataFrame({"parameter": prob_t["names"],
                     "S1": Si_t["S1"], "S1_conf": Si_t["S1_conf"],
                     "ST": Si_t["ST"], "ST_conf": Si_t["ST_conf"]})
df_t.sort_values("ST", ascending=False).to_csv(os.path.join(OUT, "sobol_t99.csv"), index=False)
print("\n=== Sobol, t99 at R=150 um (censored fraction %.2f) ===" % cens)
print(df_t.sort_values("ST", ascending=False).round(3).to_string(index=False))

# ---------------------------------------------------------------- B. scenarios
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
        rows.append({"scenario": name, "R_um": R,
                     "t99_h": t99, "residual": resid,
                     "failed": bool(not np.isfinite(t99))})
sc = pd.DataFrame(rows)
sc.to_csv(os.path.join(OUT, "scenarios.csv"), index=False)
print("\n=== scenarios ===")
print(sc.pivot(index="R_um", columns="scenario", values="t99_h").round(1).to_string())

# ---------------------------------------------------------------- C. identifiability
rng = np.random.default_rng(0)
n = 2000
D = rng.uniform(1e-9 * 3600, 2e-9 * 3600, n)
mu = rng.uniform(0.4, 1.6, n)
Xs = rng.uniform(5000, 20000, n)
Ys = rng.uniform(0.6, 1.0, n)
So = rng.uniform(4, 8, n)
Os = rng.uniform(0.06, 0.30, n)
theta = D * (So - Os) * Ys / (mu * Xs)
Rstar = np.sqrt(6 * theta) * 1e6
corr = np.corrcoef(np.log(theta), np.log(Rstar))[0, 1]
ident = pd.DataFrame({"theta": theta, "Rstar_um": Rstar})
ident.to_csv(os.path.join(OUT, "identifiability_lumped.csv"), index=False)
print(f"\n=== identifiability: R* is a function of theta only (Pearson r on log scale = {corr:.6f}) ===")

# ---------------------------------------------------------------- D. negative control
neg = []
for R in Rs:
    t99, _ = M.simulate(R, {"k_dorm": 0.0, "A_bulk": 10.0})
    neg.append({"R_um": R, "t99_no_dormancy": t99})
neg = pd.DataFrame(neg)
neg.to_csv(os.path.join(OUT, "negative_control.csv"), index=False)
print("\n=== negative control (k_dorm = 0) ===")
print(neg.round(2).to_string(index=False))

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(4.2, 2.6))
d1 = df_r.sort_values("ST")
ax.barh(d1.parameter, d1.ST, xerr=d1.ST_conf, color="#7f8c8d", height=0.6, capsize=2)
ax.set_xlabel("Total-order Sobol index for R*")
ax.set_title("Parameter importance for the critical radius", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "sobol_Rstar.png"), dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.0, 3.0))
for name in SCEN:
    s = sc[sc.scenario == name]
    ax.plot(s.R_um, s.t99_h.fillna(1100), marker="o", ms=3, label=name)
ax.axvspan(5, 50, color="grey", alpha=0.15)
ax.set_xlabel("Aggregate radius R (um)")
ax.set_ylabel("Time to 99% clearance (h)")
ax.set_yscale("log")
ax.legend(fontsize=6, frameon=False)
ax.set_title("Intervention scenarios", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "scenarios.png"), dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.0, 2.6))
ax.plot(neg.R_um, neg.t99_no_dormancy, "o-", label="k_dorm = 0")
s0 = sc[sc.scenario == "S0 standard vancomycin"]
ax.plot(s0.R_um, s0.t99_h, "s-", label="k_dorm = 0.5")
ax.axvspan(5, 50, color="grey", alpha=0.15)
ax.set_xlabel("Aggregate radius R (um)")
ax.set_ylabel("Time to 99% clearance (h)")
ax.set_yscale("log"); ax.legend(frameon=False, fontsize=7)
ax.set_title("Internal control: dormancy switch off", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "negative_control.png"), dpi=300); plt.close()

json.dump({
    "sobol_Rstar_top": df_r.sort_values("ST", ascending=False).iloc[0].to_dict(),
    "sobol_t99_top": df_t.sort_values("ST", ascending=False).iloc[0].to_dict(),
    "rstar_s0": float(M.r_core_um()),
    "identifiability_corr": float(corr),
    "censored_fraction_t99": cens,
}, open(os.path.join(OUT, "summary.json"), "w"), indent=2, default=str)
print("\nDONE ->", OUT)
