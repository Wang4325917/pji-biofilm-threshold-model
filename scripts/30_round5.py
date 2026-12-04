import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""Step 30 — round-5: k_A truncation, partial correlation, k_H/S2/lactate scans,
initial biomass, dimensionless numbers, consistent MC n=300."""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from scipy.optimize import minimize

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M

OUT = str(ROOT / "results/paper2")
T0 = time.time()
def stamp(m): print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)
rng = np.random.default_rng(505)

LO = {"D_O2": 1e-9 * 3600, "mu_max": 0.4, "X": 5000.0, "Y_xO2": 0.6,
      "S_O2": 0.15, "k_rev": 0.02, "k_A": 0.48, "EC50_dorm": 50.0, "K_O2": 0.02}
HI = {"D_O2": 2e-9 * 3600, "mu_max": 1.6, "X": 20000.0, "Y_xO2": 1.0,
      "S_O2": 0.60, "k_rev": 0.20, "k_A": 2.4, "EC50_dorm": 500.0, "K_O2": 0.20}

# ---------------------------------------------------------------- A/H. MC n=300 all radii
stamp("A/H MC300")
rows = []
for R in [10, 25, 50, 100]:
    vals = []
    for _ in range(300):
        d = {k: LO[k] + rng.random() * (HI[k] - LO[k]) for k in LO}
        d["O2_star"] = 0.02 * d["S_O2"]
        t, _ = M.simulate(R, d)
        vals.append(t if np.isfinite(t) else 1100.0)
    v = np.array(vals); p = np.mean(v >= 1100); n = len(v)
    se = np.sqrt(p * (1 - p) / n)
    rows.append({"R_um": R, "n": n, "median": float(np.median(v)),
                 "clear": float(1 - p), "ci_lo": float(1 - p - 1.96 * se),
                 "ci_hi": float(1 - p + 1.96 * se)})
    stamp("  R=%d done" % R)
mc = pd.DataFrame(rows)
mc.to_csv(os.path.join(OUT, "mc300_all.csv"), index=False)
print(mc.round(3).to_string(index=False))

# ---------------------------------------------------------------- B. partial rho + logistic
stamp("B partial rho")
j = pd.read_csv(os.path.join(OUT, "joint_Rstar_t99_bone.csv"))
j["fail"] = (~j.cleared).astype(int)
cols = ["R_star_um", "t99_R50", "mu_max", "X", "k_A", "S_O2"]
sub = j.dropna(subset=["t99_R50"]).copy()


def partial_spearman(df, x, y, controls):
    Z = np.column_stack([rankdata(df[c]) for c in controls])
    Z = np.column_stack([np.ones(len(df)), Z])
    rx = rankdata(df[x]); ry = rankdata(df[y])
    bx = np.linalg.lstsq(Z, rx, rcond=None)[0]
    by = np.linalg.lstsq(Z, ry, rcond=None)[0]
    return spearmanr(rx - Z @ bx, ry - Z @ by).correlation


pr = partial_spearman(sub, "R_star_um", "t99_R50", ["mu_max", "X", "k_A"])
pr2 = partial_spearman(sub, "R_star_um", "t99_R50", ["mu_max", "X", "k_A", "S_O2"])

# logistic: fail ~ k_A + mu_max + X + S_O2 (standardised)
Xs = sub[["k_A", "mu_max", "X", "S_O2"]].values
Xs = (Xs - Xs.mean(0)) / Xs.std(0)
y = sub.fail.values


def nll(b):
    z = b[0] + Xs @ b[1:]
    p = 1 / (1 + np.exp(-z))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


res = minimize(nll, np.zeros(Xs.shape[1] + 1), method="BFGS")
pd.Series({"partial_rho_muXkA": pr, "partial_rho_muXkAS": pr2,
           **{"logit_" + c: v for c, v in zip(["k_A", "mu_max", "X", "S_O2"], res.x[1:])}}
          ).to_csv(os.path.join(OUT, "partial_rho_logit.csv"))
print("partial rho (mu,X,k_A)=%.3f  (+S)=%.3f" % (pr, pr2))

# ---------------------------------------------------------------- C/D/E scans
stamp("C k_H")
rows = []
for kh in [0.1, 0.25, 0.5, 1.0]:
    for R in [30, 50, 100]:
        rows.append({"k_H": kh, "R_um": R, "t99": M.simulate(R, {"k_H": kh})[0]})
kh = pd.DataFrame(rows); kh.to_csv(os.path.join(OUT, "scan_kH.csv"), index=False)
print(kh.pivot(index="R_um", columns="k_H", values="t99").round(1).to_string())

stamp("D S2 scale")
rows = []
for sc in [2.0, 3.0]:
    for R in [30, 50, 100]:
        rows.append({"o2_scale": sc, "R_um": R, "t99": M.simulate(R, {"o2_scale": sc})[0]})
s2 = pd.DataFrame(rows); s2.to_csv(os.path.join(OUT, "scan_S2.csv"), index=False)
print(s2.pivot(index="R_um", columns="o2_scale", values="t99").round(1).to_string())

stamp("E lactate")
rows = []
for lh in [2.0, 5.0, 10.0]:
    for R in [30, 50, 100]:
        t, _ = M.simulate(R, {"k_H": 0.5, "lactate_on": True, "L_host": lh * 90.0, "L50": 100.0})
        rows.append({"L_host_mM": lh, "R_um": R, "t99": t})
lac = pd.DataFrame(rows); lac.to_csv(os.path.join(OUT, "scan_Lhost.csv"), index=False)
print(lac.pivot(index="R_um", columns="L_host_mM", values="t99").round(1).to_string())

# ---------------------------------------------------------------- F. initial biomass
rows = []
for R in [10, 20, 30, 50, 100, 150]:
    V = 4 / 3 * np.pi * (R * 1e-6) ** 3
    rows.append({"R_um": R, "volume_m3": V, "biomass_g": M.BASE["X"] * V,
                 "cells_approx": M.BASE["X"] * V / 1e-12,
                 "one_percent_cells": 0.01 * M.BASE["X"] * V / 1e-12})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "initial_biomass.csv"), index=False)

# ---------------------------------------------------------------- G. dimensionless
rows = []
for R in [150, 500, 1000]:
    for ka in [1.2]:
        phi = R * 1e-6 * np.sqrt((ka / 3600) / 1e-10)
        rows.append({"R_um": R, "k_A": ka, "phi": phi})
Dak = {"mu_shell": 0.48, "R30": 0.77 * 1.2 / 0.48, "R50": 0.77 * 1.2 / 0.48}
pd.DataFrame(rows).to_csv(os.path.join(OUT, "thiele.csv"), index=False)
pd.Series(Dak).to_csv(os.path.join(OUT, "dak.csv"))
stamp("DONE")
