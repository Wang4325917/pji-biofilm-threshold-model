import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""Step 31 — round 6: free-drug main model, intermittent PK, regrowth,
external O2, k_A-mu correlation, dimensionless (Da_k, phi) phase map."""
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M

OUT = str(ROOT / "results/paper2")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.linewidth": 0.8})
T0 = time.time()
def stamp(m): print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)
rng = np.random.default_rng(606)

AF = 5.0  # free vancomycin (total 10 mg/L, 50% bound)

# ---------------------------------------------------------------- A. free-drug model
stamp("A free drug")
SCEN = {"S0": dict(A_bulk=AF), "S1": dict(A_bulk=10 * AF),
        "S2": dict(A_bulk=AF, o2_scale=2.0), "S3": dict(A_bulk=AF, k_H=0.5),
        "S4": dict(A_bulk=AF, o2_scale=2.0, k_H=0.5)}
Rs = [5, 10, 20, 30, 50, 100, 150]
rows = []
for nm, p in SCEN.items():
    for R in Rs:
        rows.append({"scenario": nm, "R_um": R, "t99": M.simulate(R, p)[0]})
sc = pd.DataFrame(rows)
sc.to_csv(os.path.join(OUT, "scenarios_free.csv"), index=False)
print(sc.pivot(index="R_um", columns="scenario", values="t99").round(1).to_string())

rows = []
for A in [1.5, 2.5, 5.0, 15.0, 50.0, 150.0, 1500.0]:
    rows.append({"A_free": A, "t99_R30": M.simulate(30, {"A_bulk": A})[0],
                 "t99_R50": M.simulate(50, {"A_bulk": A})[0],
                 "t99_R100": M.simulate(100, {"A_bulk": A})[0]})
dose = pd.DataFrame(rows)
dose.to_csv(os.path.join(OUT, "dose_free.csv"), index=False)
print(dose.round(1).to_string(index=False))

# free-drug phase diagram
RG = [5, 10, 20, 30, 50, 75, 100, 150, 200]
KAG = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6, 2.4]
rows = []
for R in RG:
    for ka in KAG:
        t, _ = M.simulate(R, {"k_A": ka, "A_bulk": AF})
        rows.append({"R_um": R, "k_A": ka, "t99": t if np.isfinite(t) else np.nan})
phf = pd.DataFrame(rows)
phf.to_csv(os.path.join(OUT, "phase_free.csv"), index=False)

# ---------------------------------------------------------------- B. intermittent PK
stamp("B PK")
rows = []
for R in [30, 50, 100]:
    const5 = M.simulate(R, {"A_bulk": 5.0})[0]
    pk_lo = M.simulate(R, {"pk_interval": 12, "pk_peak": 10, "pk_trough": 2.5})[0]
    pk_hi = M.simulate(R, {"pk_interval": 12, "pk_peak": 20, "pk_trough": 5})[0]
    pk_wide = M.simulate(R, {"pk_interval": 12, "pk_peak": 30, "pk_trough": 1})[0]
    rows.append({"R_um": R, "const5": const5, "pk_10_2.5": pk_lo,
                 "pk_20_5": pk_hi, "pk_30_1": pk_wide})
pk = pd.DataFrame(rows)
pk.to_csv(os.path.join(OUT, "pk_intermittent.csv"), index=False)
print(pk.round(1).to_string(index=False))

# ---------------------------------------------------------------- C. regrowth
stamp("C regrowth")
rows = []
for R in [30, 50, 100]:
    base = M.simulate(R, {"A_bulk": AF})
    t99 = base[0]
    for stop in [round(t99, 1), 99.2, 137.7, 336.0, 504.0, 1008.0]:
        r = M.simulate(R, {"A_bulk": AF, "t_max": stop + 48, "early_stop": False,
                           "drug_off_at": stop, "return_final": True})
        rows.append({"R_um": R, "stop_h": stop, "final_fraction": r[2]})
reg = pd.DataFrame(rows)
reg.to_csv(os.path.join(OUT, "regrowth.csv"), index=False)
print(reg.pivot(index="stop_h", columns="R_um", values="final_fraction").map(
    lambda v: "%.2g" % v).to_string())

# ---------------------------------------------------------------- D. external O2
stamp("D external O2")
rows = []
for k in [None, 10.0, 1.0, 0.1, 0.03, 0.01]:
    p = {"A_bulk": AF}
    if k is not None:
        p["k_ext"] = k
    rows.append({"k_ext_m_h": "Dirichlet" if k is None else k,
                 "t30": M.simulate(30, p)[0], "t50": M.simulate(50, p)[0]})
ke = pd.DataFrame(rows)
ke.to_csv(os.path.join(OUT, "k_ext_scan.csv"), index=False)
print(ke.round(1).to_string(index=False))

rows = []
for f in [0.3, 0.5, 0.7, 1.0]:
    S = 0.30 * f
    p = {"S_O2": S, "O2_star": 0.02 * S, "A_bulk": AF}
    rows.append({"surface_fraction": f, "R_star": M.r_core_um(p),
                 "t30": M.simulate(30, p)[0], "t50": M.simulate(50, p)[0]})
be = pd.DataFrame(rows)
be.to_csv(os.path.join(OUT, "boundary_fraction.csv"), index=False)
print(be.round(1).to_string(index=False))

# ---------------------------------------------------------------- E. kA-mu correlation
stamp("E kA-mu")
LO = {"D_O2": 1e-9 * 3600, "X": 5000.0, "Y_xO2": 0.6, "S_O2": 0.15,
      "k_rev": 0.02, "k_A": 0.48, "EC50_dorm": 50.0, "K_O2": 0.02}
HI = {"D_O2": 2e-9 * 3600, "X": 20000.0, "Y_xO2": 1.0, "S_O2": 0.60,
      "k_rev": 0.20, "k_A": 2.4, "EC50_dorm": 500.0, "K_O2": 0.20}
from scipy.stats import norm
rows = []
for R in [10, 50, 100]:
    for mode in ["independent", "copula"]:
        vals = []
        for _ in range(300):
            d = {k: LO[k] + rng.random() * (HI[k] - LO[k]) for k in LO}
            if mode == "copula":
                z1 = rng.standard_normal(); z2 = -0.5 * z1 + np.sqrt(0.75) * rng.standard_normal()
                d["k_A"] = LO["k_A"] + norm.cdf(z1) * (HI["k_A"] - LO["k_A"])
                d["mu_max"] = 0.4 + norm.cdf(z2) * 1.2
            else:
                d["mu_max"] = 0.4 + rng.random() * 1.2
            d["O2_star"] = 0.02 * d["S_O2"]
            t, _ = M.simulate(R, d)
            vals.append(t if np.isfinite(t) else 1100.0)
        v = np.array(vals)
        rows.append({"R_um": R, "mode": mode, "median": np.median(v),
                     "clear": float(np.mean(v < 1100))})
corr = pd.DataFrame(rows)
corr.to_csv(os.path.join(OUT, "kA_mu_correlation.csv"), index=False)
print(corr.round(3).to_string(index=False))

# ---------------------------------------------------------------- F. Da_k - phi map
stamp("F dimensionless")
rows = []
for R in [10, 20, 30, 50, 75, 100, 150, 300, 500, 1000]:
    for ka in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6, 2.4]:
        t, _ = M.simulate(R, {"k_A": ka, "A_bulk": AF})
        gmu = 0.827
        kill = ka * (0.0476 + 0.786 * gmu)
        Dak = kill / 0.48
        phi = R * 1e-6 * np.sqrt((ka / 3600) / 1e-10)
        rows.append({"R_um": R, "k_A": ka, "Da_k": Dak, "phi": phi,
                     "t99": t if np.isfinite(t) else 1100.0})
dim = pd.DataFrame(rows)
dim.to_csv(os.path.join(OUT, "dak_phi.csv"), index=False)

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for nm, g in sc.groupby("scenario"):
    ax.plot(g.R_um, g.t99, "o-", ms=3, label=nm)
ax.set_xlabel("R (um)"); ax.set_ylabel("t99 (h)"); ax.set_yscale("log")
ax.legend(fontsize=6, frameon=False); ax.set_title("Free-drug scenarios", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_scenarios_free.png"), dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.6, 3.0))
for R in [30, 50, 100]:
    g = reg[reg.R_um == R]
    ax.plot(g.stop_h, g.final_fraction, "o-", ms=3, label="R = %d um" % R)
ax.axhline(0.01, color="grey", ls="--", lw=0.7)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Drug stopped at t (h)"); ax.set_ylabel("Biomass 48 h later / initial")
ax.legend(fontsize=6, frameon=False); ax.set_title("Regrowth after stopping", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_regrowth.png"), dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.8, 3.3))
sc2 = ax.scatter(dim.phi, dim.Da_k, c=np.log10(dim.t99), s=26, cmap="viridis")
ax.set_xscale("log"); ax.set_yscale("log")
ax.axvline(1.0, color="w", ls="--", lw=1)
ax.axhline(1.0, color="w", ls="--", lw=1)
ax.set_xlabel("Thiele modulus phi = R sqrt(k_A/D_A)")
ax.set_ylabel("Da_k = kill_eff / mu_shell")
plt.colorbar(sc2, ax=ax, label="log10 t99 (h); 3.04 = not cleared")
ax.set_title("Dimensionless clearance map", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_dak_phi.png"), dpi=300); plt.close()

stamp("DONE")
