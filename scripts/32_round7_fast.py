import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""Step 32 — round 7 fast: AUC-matched PK, regrowth composition, phi(kill_eff),
partial correlation with correct controls, binary logistic, core fraction."""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.optimize import minimize

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M

OUT = str(ROOT / "results/paper2")
T0 = time.time()
def stamp(m): print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)
rng = np.random.default_rng(808)
AF = 5.0

# ---------------------------------------------------------------- A. AUC-matched PK
stamp("A AUC PK")
rows = []
for ratio in [0.5, 0.25, 0.10]:
    ke = np.log(1 / ratio) / 12.0
    cmax = 120.0 * ke / (1 - ratio)
    ctrough = cmax * ratio
    for R in [30, 50, 100]:
        t, _ = M.simulate(R, {"A_bulk": AF, "pk_interval": 12,
                              "pk_peak": cmax, "pk_trough": ctrough})
        rows.append({"ratio": ratio, "Cmax": cmax, "Ctrough": ctrough,
                     "AUC24": 120.0, "R_um": R, "t99": t})
# original (unmatched) profiles for comparison
for pk, cmax, ctr in [("10/2.5", 10, 2.5), ("20/5", 20, 5), ("30/1", 30, 1)]:
    ke = np.log(cmax / ctr) / 12.0
    auc = 2 * (cmax - ctr) / ke
    for R in [30, 50, 100]:
        t, _ = M.simulate(R, {"A_bulk": AF, "pk_interval": 12,
                              "pk_peak": cmax, "pk_trough": ctr})
        rows.append({"ratio": np.nan, "Cmax": cmax, "Ctrough": ctr,
                     "AUC24": auc, "R_um": R, "t99": t})
pk = pd.DataFrame(rows)
pk.to_csv(os.path.join(OUT, "pk_auc_matched.csv"), index=False)
print(pk.round(1).to_string(index=False))
const = {R: M.simulate(R, {"A_bulk": AF})[0] for R in [30, 50, 100]}
print("constant 5:", const)

# ---------------------------------------------------------------- B. regrowth composition
stamp("B regrowth composition")
tlev = {}
for R in [30, 50, 100]:
    tlev[R] = {e: M.simulate(R, {"A_bulk": AF, "endpoint": e})[0]
               for e in [0.01, 0.001, 0.0001]}
init_cells = {10: 50.3, 20: 402, 30: 1357, 50: 6283, 100: 50265, 150: 169646}
rows = []
for R in [30, 50, 100]:
    for lab, e in [("2log", 0.01), ("3log", 0.001), ("4log", 0.0001)]:
        stop = tlev[R][e]
        _, _, f = M.simulate(R, {"A_bulk": AF, "t_max": stop + 1, "early_stop": False,
                                 "snapshot_at": stop})
        Ba = (f["B_a"] * np.gradient(f["r"] ** 3 / 3)).sum()
        Bd = (f["B_d"] * np.gradient(f["r"] ** 3 / 3)).sum()
        frac_a = Ba / (Ba + Bd)
        r = M.simulate(R, {"A_bulk": AF, "t_max": stop + 48, "early_stop": False,
                           "drug_off_at": stop, "return_final": True})
        rows.append({"R_um": R, "endpoint": lab, "stop_h": stop,
                     "frac_active_at_stop": frac_a, "final_fraction": r[2],
                     "final_cells": r[2] * init_cells[R]})
rg = pd.DataFrame(rows)
rg.to_csv(os.path.join(OUT, "regrowth_composition.csv"), index=False)
print(rg.round(3).to_string(index=False))

# ---------------------------------------------------------------- D. phi with kill_eff
stamp("D phi")
rows = []
for R in [150, 500, 1000]:
    kill = 0.70 * 1.2
    phi = R * 1e-6 * np.sqrt((kill / 3600) / 1e-10)
    rows.append({"R_um": R, "phi_kill": phi})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "phi_kill.csv"), index=False)
# binding Damkohler
rows = []
for R in [150, 500, 1000]:
    for kb in [0.05, 0.20]:
        Da_b = kb * 12000 * (R * 1e-6) ** 2 / (3.6e-7 * AF)
        rows.append({"R_um": R, "k_bind": kb, "Da_bind": Da_b})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "da_bind.csv"), index=False)
print(pd.DataFrame(rows).round(2).to_string(index=False))

# ---------------------------------------------------------------- E. partial correlation, correct controls
stamp("E partial")
j = pd.read_csv(os.path.join(OUT, "joint_Rstar_t99_bone.csv"))
sub = j.dropna(subset=["t99_R50"]).copy()


def partial(df, x, y, ctrl):
    Z = np.column_stack([np.ones(len(df))] + [rankdata(df[c]) for c in ctrl])
    rx = rankdata(df[x]); ry = rankdata(df[y])
    bx = np.linalg.lstsq(Z, rx, rcond=None)[0]
    by = np.linalg.lstsq(Z, ry, rcond=None)[0]
    return spearmanr(rx - Z @ bx, ry - Z @ by).correlation


vals = {
    "S_mu_X": partial(sub, "R_star_um", "t99_R50", ["S_O2", "mu_max", "X"]),
    "S_mu_X_kA": partial(sub, "R_star_um", "t99_R50", ["S_O2", "mu_max", "X", "k_A"]),
    "mu_X_kA": partial(sub, "R_star_um", "t99_R50", ["mu_max", "X", "k_A"]),
}
pd.Series(vals).to_csv(os.path.join(OUT, "partial_rho_v2.csv"))
print(vals)

# ---------------------------------------------------------------- F. binary logistic
stamp("F logistic")
LO = {"k_A": 0.48, "K_O2": 0.02, "mu_max": 0.4, "S_O2": 0.15, "X": 5000.0,
      "k_rev": 0.02, "EC50_dorm": 50.0}
HI = {"k_A": 2.4, "K_O2": 0.20, "mu_max": 1.6, "S_O2": 0.60, "X": 20000.0,
      "k_rev": 0.20, "EC50_dorm": 500.0}
rows = []
for _ in range(400):
    d = {k: LO[k] + rng.random() * (HI[k] - LO[k]) for k in LO}
    d["O2_star"] = 0.02 * d["S_O2"]; d["A_bulk"] = AF
    t, _ = M.simulate(50, d)
    rows.append({**d, "fail": int(not np.isfinite(t))})
lg = pd.DataFrame(rows)
lg.to_csv(os.path.join(OUT, "logistic_data.csv"), index=False)
Xs = lg[["k_A", "K_O2", "mu_max", "S_O2", "X"]].values
Xs = (Xs - Xs.mean(0)) / Xs.std(0)
y = lg.fail.values


def nll(b):
    p = 1 / (1 + np.exp(-(b[0] + Xs @ b[1:])))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


res = minimize(nll, np.zeros(Xs.shape[1] + 1), method="BFGS")
pd.Series({"const": res.x[0], **dict(zip(["k_A", "K_O2", "mu_max", "S_O2", "X"], res.x[1:]))}
          ).to_csv(os.path.join(OUT, "logistic_coef.csv"))
print("logistic", res.x.round(3), "fail rate", y.mean())

# ---------------------------------------------------------------- G. core fraction vs surface O2
stamp("G core")
rows = []
for f in [0.3, 0.5, 0.7, 1.0]:
    S = 0.30 * f
    rc, rf, dr, r2f, vol = M._geom(50e-6, M.BASE["N"])
    N = M.BASE["N"]
    A = np.zeros((N, N))
    for i in range(N - 1):
        v = vol[i]
        if i == 0:
            A[i, i] += -M.BASE["D_O2"] * r2f[1] / dr / v
            A[i, i + 1] += M.BASE["D_O2"] * r2f[1] / dr / v
        else:
            A[i, i - 1] += M.BASE["D_O2"] * r2f[i] / dr / v
            A[i, i] += -M.BASE["D_O2"] * (r2f[i] + r2f[i + 1]) / dr / v
            A[i, i + 1] += M.BASE["D_O2"] * r2f[i + 1] / dr / v
    B = np.full(N, M.BASE["X"])
    O2 = M._steady(S, M.BASE["mu_max"] * B / M.BASE["Y_xO2"] + 0.02 * B,
                   M.BASE["D_O2"], M.BASE["D_O2"], A, vol, N)
    core = B[O2 < 0.02 * S].sum() * vol[O2 < 0.02 * S].sum() / (B.sum() * vol.sum())
    rows.append({"surface_frac": f, "core_biomass_frac": float(core), "O2_centre": float(O2[0])})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "core_fraction.csv"), index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
stamp("DONE")
