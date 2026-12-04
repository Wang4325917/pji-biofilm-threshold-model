import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""
Step 26 — Paper 2 v4: re-based to bone-level oxygen (5% of air saturation).

Sections
A. O2 sensitivity band: 2.5 / 5 / 10 / 100% -> R*, t99 at R=50 and 150
B. R* prediction band with S_O2 ~ U(0.15, 0.60)
C. t99 definition (total vs active)
D. Scenarios S0-S4 at bone O2
E. Negative control
F. Dose/PD at bone O2 + bone-adjusted PK/PD mapping
G. D_A x EC50_dorm scan at R = 50 and 100
H. Failure map against k_A / mu_eff (the structural criterion)
I. Joint propagation of R* and t99 at bone O2
J. Prior Monte Carlo including S_O2
K. Lactate module at bone O2
L. Critical scenario: k_A = 0.5 (below mu_eff)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M

OUT = str(ROOT / "results/paper2")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.linewidth": 0.8})
T0 = time.time()
def stamp(m): print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)
rng = np.random.default_rng(20261204)


def mu_eff(R_um, p=None):
    """Biomass-weighted effective growth rate at t=0."""
    q = dict(M.BASE)
    if p:
        q.update(p)
    R = R_um * 1e-6
    N = q["N"]
    rc, rf, dr, r2f, vol = M._geom(R, N)
    A = np.zeros((N, N))
    for i in range(N - 1):
        v = vol[i]
        if i == 0:
            A[i, i] += -q["D_O2"] * r2f[1] / dr / v
            A[i, i + 1] += q["D_O2"] * r2f[1] / dr / v
        else:
            A[i, i - 1] += q["D_O2"] * r2f[i] / dr / v
            A[i, i] += -q["D_O2"] * (r2f[i] + r2f[i + 1]) / dr / v
            A[i, i + 1] += q["D_O2"] * r2f[i + 1] / dr / v
    B = np.full(N, q["X"])
    O2 = M._steady(q["S_O2"], q["mu_max"] * B / q["Y_xO2"] + 0.02 * B, q["D_O2"], q["D_O2"], A, vol, N)
    S = M._steady(q["S_S"], q["mu_max"] * B / q["Y_xs"], q["D_S"], q["D_O2"], A, vol, N)
    mu = q["mu_max"] * (S / (S + q["K_S"])) * (O2 / (O2 + q["K_O2"]))
    return float(np.average(mu, weights=B * vol))


# ---------------------------------------------------------------- A. O2 band
stamp("A O2 band")
rows = []
for frac in [0.025, 0.05, 0.10, 1.00]:
    S = 6.0 * frac
    p = {"S_O2": S, "O2_star": 0.02 * S}
    rows.append({"O2_frac": frac, "S_O2": S, "R_star": M.r_core_um(p),
                 "mu_eff_R50": mu_eff(50, p),
                 "t99_R50": M.simulate(50, p)[0], "t99_R150": M.simulate(150, p)[0]})
o2tab = pd.DataFrame(rows)
o2tab.to_csv(os.path.join(OUT, "o2_band_bone.csv"), index=False)
print(o2tab.round(2).to_string(index=False))

# ---------------------------------------------------------------- B. R* band
stamp("B R* band")
N_DRAW = 200_000
u = rng.random((N_DRAW, 6))
draw = {"D_O2": 1e-9 * 3600 + u[:, 0] * 1e-9 * 3600,
        "mu_max": 0.4 + u[:, 1] * 1.2, "X": 5000 + u[:, 2] * 15000,
        "Y_xO2": 0.6 + u[:, 3] * 0.4, "S_O2": 0.15 + u[:, 4] * 0.45,
        "O2_star": 0.02 * (0.15 + u[:, 4] * 0.45)}
Rb = np.array([M.r_core_um({k: draw[k][i] for k in draw}) for i in range(N_DRAW)])
band = {f"p{q}": float(np.percentile(Rb, q)) for q in [1, 5, 25, 50, 75, 95, 99]}
band.update({"mean": float(Rb.mean()), "P_lt_30": float(np.mean(Rb < 30)),
             "P_lt_50": float(np.mean(Rb < 50)), "P_gt_100": float(np.mean(Rb > 100))})
pd.Series(band).to_csv(os.path.join(OUT, "rstar_band_bone.csv"))
print(band)

# ---------------------------------------------------------------- C. t99 definition
stamp("C t99 definition")
rows = []
for R in [5, 10, 20, 30, 40, 50, 75, 100, 150]:
    tt, _ = M.simulate(R, {})
    ta, _ = M.simulate(R, {"count_active_only": True})
    rows.append({"R_um": R, "t99_total": tt, "t99_active": ta, "ratio": ta / tt})
defn = pd.DataFrame(rows)
defn.to_csv(os.path.join(OUT, "t99_definition_bone.csv"), index=False)
print(defn.round(2).to_string(index=False))

# ---------------------------------------------------------------- D. scenarios
stamp("D scenarios")
SCEN = {"S0": dict(A_bulk=10.0), "S1": dict(A_bulk=100.0),
        "S2": dict(A_bulk=10.0, o2_scale=2.0), "S3": dict(A_bulk=10.0, k_H=0.5),
        "S4": dict(A_bulk=10.0, o2_scale=2.0, k_H=0.5)}
Rs = [5, 10, 20, 30, 50, 75, 100, 150]
rows = []
for nm, p in SCEN.items():
    for R in Rs:
        t, _ = M.simulate(R, p)
        rows.append({"scenario": nm, "R_um": R, "t99": t})
sc = pd.DataFrame(rows)
sc.to_csv(os.path.join(OUT, "scenarios_bone.csv"), index=False)
print(sc.pivot(index="R_um", columns="scenario", values="t99").round(1).to_string())

# ---------------------------------------------------------------- E. negative control
neg = pd.DataFrame([{"R_um": R, "t99_no_dormancy": M.simulate(R, {"k_dorm": 0.0})[0]} for R in Rs])
neg.to_csv(os.path.join(OUT, "negative_control_bone.csv"), index=False)

# ---------------------------------------------------------------- F. dose + PK/PD
stamp("F dose/PKPD")
rows = []
for A in [3, 5, 10, 30, 100, 300, 1000, 3000]:
    rows.append({"A_bulk_mg_L": A, "xMIC": A / M.BASE["EC50"], "AUC24_MIC": A * 24.0,
                 "t99_R50": M.simulate(50, {"A_bulk": A})[0],
                 "t99_R100": M.simulate(100, {"A_bulk": A})[0]})
dose = pd.DataFrame(rows)
dose.to_csv(os.path.join(OUT, "dose_bone.csv"), index=False)
print(dose.round(2).to_string(index=False))

# ---------------------------------------------------------------- G. D_A x EC50
stamp("G DAxEC50")
DA_list = np.array([1e-11, 2e-11, 5e-11, 1e-10, 2e-10, 5e-10, 1e-9])
EC_list = np.array([1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0])
rows = []
for R in [50, 100]:
    for DA in DA_list:
        for ec in EC_list:
            t, _ = M.simulate(R, {"D_A": DA * 3600, "EC50_dorm": ec, "k_bind": 0.05})
            rows.append({"R_um": R, "D_A_m2_s": DA, "EC50_dorm": ec,
                         "t99": t if np.isfinite(t) else 1100.0})
g2 = pd.DataFrame(rows)
g2.to_csv(os.path.join(OUT, "scan_DA_EC50_bone.csv"), index=False)

# ---------------------------------------------------------------- H. failure vs kA/mu_eff
stamp("H failure map")
KA = [0.2, 0.35, 0.5, 0.8, 1.2, 2.4]
KR = [0.02, 0.035, 0.05, 0.08, 0.12, 0.20]
ND = 4
other = {"mu_max": (0.4, 1.6), "X": (5000.0, 20000.0), "Y_xO2": (0.6, 1.0),
         "S_O2": (0.15, 0.60), "EC50_dorm": (50.0, 500.0)}
rows = []
for R in [30, 50, 100]:
    for ka in KA:
        for kr in KR:
            fails = 0
            ratios = []
            mes = []
            for _ in range(ND):
                d = {"k_A": ka, "k_rev": kr}
                d.update({k: lo + rng.random() * (hi - lo) for k, (lo, hi) in other.items()})
                d["O2_star"] = 0.02 * d["S_O2"]
                me = mu_eff(R, d)
                t, _ = M.simulate(R, d)
                fails += int(not np.isfinite(t))
                ratios.append(ka / me)
                mes.append(me)
            rows.append({"R_um": R, "k_A": ka, "k_rev": kr,
                         "mu_eff": float(np.mean(mes)), "ratio": float(np.mean(ratios)),
                         "frac_not_cleared": fails / ND})
    stamp("  R=%d done" % R)
fm = pd.DataFrame(rows)
fm.to_csv(os.path.join(OUT, "failure_map_bone.csv"), index=False)

# ---------------------------------------------------------------- I. joint propagation
stamp("I joint")
PRI = {"D_O2": (1e-9 * 3600, 2e-9 * 3600), "mu_max": (0.4, 1.6), "X": (5000.0, 20000.0),
       "Y_xO2": (0.6, 1.0), "S_O2": (0.15, 0.60), "k_A": (0.3, 2.4),
       "k_rev": (0.02, 0.20), "EC50_dorm": (50.0, 500.0)}
rows = []
for i in range(300):
    d = {k: lo + rng.random() * (hi - lo) for k, (lo, hi) in PRI.items()}
    d["O2_star"] = 0.02 * d["S_O2"]
    rs = M.r_core_um(d)
    t, _ = M.simulate(50.0, d)
    rows.append({"R_star_um": rs, "t99_R50": t if np.isfinite(t) else np.nan,
                 "cleared": bool(np.isfinite(t)), **d})
joint = pd.DataFrame(rows)
joint.to_csv(os.path.join(OUT, "joint_Rstar_t99_bone.csv"), index=False)
ok = joint.dropna(subset=["t99_R50"])
rho, pv = spearmanr(ok.R_star_um, ok.t99_R50)
print("joint n=%d cleared=%d rho=%.3f p=%.2g" % (len(joint), len(ok), rho, pv))

# ---------------------------------------------------------------- J. prior MC
stamp("J prior MC")
LO = {"D_O2": 1e-9 * 3600, "mu_max": 0.4, "X": 5000.0, "Y_xO2": 0.6,
      "S_O2": 0.15, "k_rev": 0.02, "k_A": 0.3, "EC50_dorm": 50.0}
HI = {"D_O2": 2e-9 * 3600, "mu_max": 1.6, "X": 20000.0, "Y_xO2": 1.0,
      "S_O2": 0.60, "k_rev": 0.20, "k_A": 2.4, "EC50_dorm": 500.0}
rows = []
for R in [10, 25, 50, 100]:
    vals = []
    for _ in range(150):
        d = {k: LO[k] + rng.random() * (HI[k] - LO[k]) for k in LO}
        d["O2_star"] = 0.02 * d["S_O2"]
        t, _ = M.simulate(R, d)
        vals.append(t if np.isfinite(t) else 1100.0)
    vals = np.array(vals)
    rows.append({"R_um": R, "n": 150, "p5": np.percentile(vals, 5),
                 "median": np.median(vals), "p75": np.percentile(vals, 75),
                 "frac_censored_6wk": float(np.mean(vals >= 1100))})
    stamp("  R=%d done" % R)
mc = pd.DataFrame(rows)
mc.to_csv(os.path.join(OUT, "prior_mc_bone.csv"), index=False)
print(mc.round(1).to_string(index=False))

# ---------------------------------------------------------------- K. lactate
stamp("K lactate")
rows = []
for R in [30, 50, 100]:
    for L50 in [10.0, 25.0, 100.0]:
        tL, _ = M.simulate(R, {"k_H": 0.5, "lactate_on": True, "L50": L50})
        t0_, _ = M.simulate(R, {"k_H": 0.5})
        rows.append({"R_um": R, "L50": L50, "t99_lactate": tL, "t99_no_lactate": t0_,
                     "pct_delta": 100 * (tL - t0_) / t0_ if np.isfinite(t0_) else np.nan})
lac = pd.DataFrame(rows)
lac.to_csv(os.path.join(OUT, "lactate_bone.csv"), index=False)
print(lac.round(2).to_string(index=False))

# ---------------------------------------------------------------- L. critical scenario
stamp("L critical kA=0.5")
rows = []
for nm in ["S0", "S1", "S2", "S3", "S4"]:
    for R in [20, 50, 100]:
        t, _ = M.simulate(R, dict(SCEN[nm], k_A=0.5))
        rows.append({"scenario": nm, "R_um": R, "t99": t})
crit = pd.DataFrame(rows)
crit.to_csv(os.path.join(OUT, "critical_kA05_bone.csv"), index=False)
print(crit.pivot(index="R_um", columns="scenario", values="t99").round(1).to_string())

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(4.4, 2.8))
ax.hist(Rb, bins=100, color="#5d6d7e")
for q in [5, 50, 95]:
    ax.axvline(np.percentile(Rb, q), color="k", ls="--" if q != 50 else "-", lw=0.9)
ax.set_xlabel("Predicted R* (um), bone O2 2.5-10%"); ax.set_ylabel("Draws")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_rstar_band_bone.png"), dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.4, 2.9))
for nm, g in sc.groupby("scenario"):
    ax.plot(g.R_um, g.t99, "o-", ms=3, label=nm)
ax.set_xlabel("R (um)"); ax.set_ylabel("t99 (h)"); ax.set_yscale("log")
ax.legend(fontsize=6, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_scenarios_bone.png"), dpi=300); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
for ax, R in zip(axes, [50, 100]):
    g = g2[g2.R_um == R].pivot(index="EC50_dorm", columns="D_A_m2_s", values="t99")
    im = ax.imshow(g.values, aspect="auto", origin="lower", cmap="viridis",
                   extent=[np.log10(DA_list[0]), np.log10(DA_list[-1]), -0.5, len(EC_list) - 0.5])
    ax.set_yticks(range(len(EC_list))); ax.set_yticklabels(["%g" % e for e in EC_list])
    ax.set_xticks(np.log10(DA_list))
    ax.set_xticklabels(["1e-11", "", "5e-11", "1e-10", "", "5e-10", "1e-9"], fontsize=6)
    ax.axvspan(np.log10(1e-10), np.log10(1e-9), color="w", alpha=0.15)
    ax.set_xlabel("D_A (m2/s)"); ax.set_ylabel("EC50_dorm (g/m3)")
    ax.set_title("R = %d um" % R, fontsize=8)
    plt.colorbar(im, ax=ax, label="t99 (h)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_2d_DA_EC50_bone.png"), dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.6, 3.1))
sc2 = fm[fm.R_um == 50]
ax.scatter(sc2.ratio, sc2.frac_not_cleared, s=18, c="tab:red", alpha=0.6)
ax.axvline(1.0, color="k", ls="--", lw=1)
ax.set_xscale("log"); ax.set_xlabel("k_A / mu_eff"); ax.set_ylabel("Fraction not cleared")
ax.set_title("Structural threshold at k_A/mu_eff = 1 (R = 50 um)", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_failure_vs_ratio.png"), dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.4, 3.0))
ax.scatter(ok.R_star_um, ok.t99_R50, s=6, alpha=0.45)
ax.set_xlabel("Predicted R* (um)"); ax.set_ylabel("t99 at R = 50 um (h)")
ax.set_title("Joint propagation, rho = %.2f" % rho, fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_joint_bone.png"), dpi=300); plt.close()

stamp("DONE")
