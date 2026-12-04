import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
#!/usr/bin/env python
"""
Step 09 — Geometric ceiling R* with literature-derived parameters.

Spherical biofilm aggregate, 1-D radial finite volume.
O2 and glucose solved at quasi-steady state; biomass, dormancy and antibiotic
kill integrated explicitly.

Parameters are taken from the D9 corpus (see D9_参数表_原文提取_v2.md):
  D_O2   = 1.5e-9 m2/s        Stewart 2003 (De/Daq 0.57 x water)
  S_O2   = 6 g/m3             Stewart 2003 (air-saturated, 37 C)
  mu_max = 0.8 /h             Stewart 2003
  Y_xO2  = 0.85 g/g           Stewart 2003
  X      = 12,000 g/m3        Stewart 2003 (12 mg/cm3)
  O2*    = 2% of saturation   Jiang 1996 (HIF response starts 1.5-2%)
  MIC    = 1 g/m3             Ceri 1999 (vancomycin, S. aureus)
  MBEC   ~ 1024 g/m3          Ceri 1999
  D_A    = 1e-10 m2/s         Jefferson 2005 / Singh 2010 (range 1e-11..1e-9)
  pH effect on vancomycin EC50: none or slightly protective -> modelled as none
                              Konig 1993 (ratio 0.5)

Output: t99(R, dose), R*, sensitivity to D_A and to O2 consumption.
"""
import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = str(ROOT / "results/rstar")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- parameters
P = dict(
    D_O2=1.5e-9 * 3600,      # m2/h
    D_S=1.7e-10 * 3600,      # m2/h (glucose in biofilm, Stewart 2003)
    D_A=1e-10 * 3600,        # m2/h (vancomycin, mid of 1e-11..1e-9)
    S_O2=6.0,                # g/m3
    S_S=800.0,               # g/m3 (0.8 g/L)
    X=12000.0,               # g/m3
    mu_max=0.8,              # /h
    Y_xO2=0.85,              # g biomass / g O2
    Y_xs=0.5,                # g biomass / g glucose
    K_O2=0.2,                # g/m3 half-saturation
    K_S=1.0,                 # g/m3
    O2_star=0.02 * 6.0,      # g/m3 (2% of saturation)
    O2_width=0.05,           # g/m3 logistic width
    k_dorm=0.5,              # /h
    k_rev=0.05,              # /h
    k_decay=0.01,            # /h dormant decay
    k_A=1.2,                 # /h max antibiotic kill
    EC50=1.0,                # g/m3 (MIC, actively growing cells; Ceri 1999)
    EC50_dorm=100.0,         # g/m3 (dormant cells need far more; MBEC/MIC >1000)
    mu_ref=0.1,              # /h, growth-rate scaling for kill
    A_std=10.0,              # g/m3 = 10 mg/L (standard vancomycin)
    A_high=100.0,            # g/m3 = 100 mg/L (10x)
    t_max=1008.0,            # h (6 weeks)
    dt=0.2,                  # h
    N=50,
)

def geom(R, N):
    """finite-volume geometry for a sphere of radius R (m)."""
    rf = np.linspace(0, R, N + 1)          # faces
    rc = 0.5 * (rf[:-1] + rf[1:])          # centres
    dr = R / N
    r2f = rf ** 2
    vol = (rf[1:] ** 3 - rf[:-1] ** 3) / 3.0
    return rc, rf, dr, r2f, vol

def steady(C_bulk, q, D, R, N, geom_cache):
    """solve D*laplacian(C) = q with C(R)=C_bulk, dC/dr(0)=0 (finite volume)."""
    rc, rf, dr, r2f, vol = geom_cache
    A = np.zeros((N, N)); b = np.zeros(N)
    for i in range(N - 1):
        v = vol[i]
        if i == 0:
            # inner face has zero area
            A[i, i] += -D * r2f[i + 1] / dr / v
            A[i, i + 1] += D * r2f[i + 1] / dr / v
        else:
            A[i, i - 1] += D * r2f[i] / dr / v
            A[i, i] += -D * (r2f[i] + r2f[i + 1]) / dr / v
            A[i, i + 1] += D * r2f[i + 1] / dr / v
        b[i] = q[i]
    # Dirichlet at outer boundary: fold into RHS, drop last row
    b[-1] = C_bulk
    A[-1, :] = 0; A[-1, -1] = 1
    C = np.linalg.solve(A, b)
    return np.clip(C, 0, None)

def simulate(R_um, A_bulk, p=P, o2_scale=1.0):
    R = R_um * 1e-6
    N = p["N"]
    g = geom(R, N)
    rc = g[0]
    B_a = np.full(N, p["X"])           # mature biofilm at t=0 (established infection)
    B_d = np.zeros(N)
    t = 0.0
    hist = []
    while t < p["t_max"]:
        # O2 consumption: growth-associated + maintenance
        mu = p["mu_max"] * (B_a > 0)
        qO2 = (mu * B_a / p["Y_xO2"]) * o2_scale + 0.02 * B_a
        O2 = steady(p["S_O2"], qO2, p["D_O2"], R, N, g)
        qS = mu * B_a / p["Y_xs"]
        S = steady(p["S_S"], qS, p["D_S"], R, N, g)
        # antibiotic steady state with binding/degradation by biomass
        qA = 0.05 * B_a * A_bulk / (A_bulk + p["EC50"]) * 0.0  # no depletion by default
        A = steady(A_bulk, qA, p["D_A"], R, N, g)

        mu_eff = p["mu_max"] * (S / (S + p["K_S"])) * (O2 / (O2 + p["K_O2"]))
        dorm = p["k_dorm"] / (1.0 + np.exp((O2 - p["O2_star"]) / p["O2_width"]))
        g_mu = mu_eff / (mu_eff + p["mu_ref"])
        # two-population kill: growing cells at MIC, dormant cells only at MBEC-like doses
        kill = p["k_A"] * (g_mu * A / (A + p["EC50"]) +
                           (1.0 - g_mu) * A / (A + p["EC50_dorm"]))

        dB_a = mu_eff * B_a - dorm * B_a + p["k_rev"] * B_d - kill * B_a
        dB_d = dorm * B_a - p["k_rev"] * B_d - p["k_decay"] * B_d

        B_a = np.clip(B_a + p["dt"] * dB_a, 0, None)
        B_d = np.clip(B_d + p["dt"] * dB_d, 0, None)
        t += p["dt"]
        tot = float((B_a + B_d).sum() * g[4].sum())
        hist.append((t, tot, float(O2.min()), float(dorm.mean())))
        if tot < 1e-3 * (p["X"] * g[4].sum() * 0.1):
            break
    return t, pd.DataFrame(hist, columns=["t", "biomass", "O2_min", "dorm_frac"])

def t99(R_um, A_bulk, **kw):
    t_end, h = simulate(R_um, A_bulk, **kw)
    if len(h) == 0:
        return np.nan, np.nan, h
    b0 = h["biomass"].iloc[0]; target = 0.01 * b0
    below = h[h["biomass"] <= target]
    tt = float(below["t"].iloc[0]) if len(below) else np.nan
    resid = float(h["biomass"].iloc[-1] / b0)
    return tt, resid, h

# ---------------------------------------------------------------- sweep
Rs = [5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 400]
rows = []
for R in Rs:
    t_std, r_std, h = t99(R, P["A_std"])
    t_hi, r_hi, _ = t99(R, P["A_high"])
    rows.append({"R_um": R, "t99_std_h": t_std, "t99_high_h": t_hi,
                 "resid_std": r_std, "resid_high": r_hi,
                 "ratio": (t_std / t_hi) if (t_std and t_hi and not np.isnan(t_std) and not np.isnan(t_hi)) else np.nan,
                 "std_fails": bool(np.isnan(t_std))})
    print(f"R={R:4d} um  t99_std={t_std}  t99_high={t_hi}")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "rstar_sweep.csv"), index=False)

# R* = smallest R where std fails but high succeeds, else where ratio > 5
Rstar = None
for _, r in df.iterrows():
    if (r["std_fails"] or (not np.isnan(r["ratio"]) and r["ratio"] > 5)) and not np.isnan(r["t99_high_h"]):
        Rstar = r["R_um"]; break
print("\nR* (std fails or t99 ratio>5):", Rstar, "um")

# analytic hypoxic-core threshold
q0 = P["mu_max"] * P["X"] / P["Y_xO2"]
R_core = np.sqrt(6 * P["D_O2"] * (P["S_O2"] - P["O2_star"]) / q0) * 1e6
print(f"analytic radius for a core at 2% O2: {R_core:.0f} um")

# ---------------------------------------------------------------- sensitivity
sens = []
for D_A in [1e-11 * 3600, 1e-10 * 3600, 1e-9 * 3600]:
    for R in [50, 100, 150, 200]:
        p2 = dict(P); p2["D_A"] = D_A
        ts, _, _ = t99(R, P["A_std"], p=p2)
        th, _, _ = t99(R, P["A_high"], p=p2)
        sens.append({"D_A_m2_s": D_A / 3600, "R_um": R, "t99_std": ts, "t99_high": th})
pd.DataFrame(sens).to_csv(os.path.join(OUT, "sensitivity_DA.csv"), index=False)
print("\nD_A sensitivity:")
print(pd.DataFrame(sens).to_string(index=False))

# figure
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(df["R_um"], df["t99_std_h"], "o-", label="standard dose (10 mg/L)")
ax.plot(df["R_um"], df["t99_high_h"], "s-", label="10x dose (100 mg/L)")
if Rstar:
    ax.axvline(Rstar, ls="--", c="r", label=f"R* = {Rstar} um")
ax.axvspan(5, 50, color="grey", alpha=0.2, label="in vivo aggregates (5-50 um)")
ax.set_xlabel("aggregate radius R (um)"); ax.set_ylabel("time to 99% clearance (h)")
ax.set_yscale("log"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "rstar.png"), dpi=170)

json.dump({"Rstar_um": Rstar, "R_core_analytic_um": float(R_core),
           "params": {k: (v if not isinstance(v, np.ndarray) else None) for k, v in P.items()}},
          open(os.path.join(OUT, "summary.json"), "w"), indent=2, default=str)
print("\nDONE ->", OUT)
