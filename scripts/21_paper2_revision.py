import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""
Step 21 — Paper 2 revision per expert review (P0-1 .. P0-5 + lactate module).

A. R* prediction band from parameter priors (replaces the point estimate).
B. Analytic variance decomposition of log R* + Sobol convergence (N = 128..1024).
C. 72-h residual Sobol at R = 200 um *with antibiotic binding* and k_rev included.
D. D_A sweep with binding: R* flat, t99 changes only far below measured D_A.
E. O2 penetration depth vs literature microelectrode range (Stewart 2003).
F. Negative control promoted to main figure.
G. Lactate/immune module (falsification of the lactate hypothesis).
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import qmc

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M
from SALib.sample import saltelli
from SALib.analyze import sobol

OUT = str(ROOT / "results/paper2")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.linewidth": 0.8})

PRIOR = {
    "D_O2":    (1.0e-9 * 3600, 2.0e-9 * 3600),
    "mu_max":  (0.4, 1.6),
    "X":       (5000.0, 20000.0),
    "Y_xO2":   (0.6, 1.0),
    "S_O2":    (4.0, 8.0),
    "O2_star": (0.06, 0.30),
}
NAMES = list(PRIOR)
LO = np.array([PRIOR[k][0] for k in NAMES])
HI = np.array([PRIOR[k][1] for k in NAMES])

# ---------------------------------------------------------------- A. prediction band
rng = np.random.default_rng(20261203)
n = 200_000
U = rng.random((n, len(NAMES)))
draws = LO + U * (HI - LO)
Rstar = np.array([M.r_core_um(dict(zip(NAMES, row))) for row in draws])

qs = [1, 5, 25, 50, 75, 95, 99]
band = {f"p{q}": float(np.percentile(Rstar, q)) for q in qs}
band.update({
    "mean": float(Rstar.mean()),
    "sd": float(Rstar.std(ddof=1)),
    "P_R_lt_50": float(np.mean(Rstar < 50)),
    "P_R_lt_80": float(np.mean(Rstar < 80)),
    "P_R_gt_200": float(np.mean(Rstar > 200)),
    "n_draws": n,
    "analytic_base": M.r_core_um(),
})
json.dump(band, open(os.path.join(OUT, "rstar_prediction_band.json"), "w"), indent=2)
print("=== A. R* prediction band (um) ===")
print({k: round(v, 3) if isinstance(v, float) else v for k, v in band.items()})

# ---------------------------------------------------------------- B. variance decomposition
# log R* = 0.5 [log 6 + log D_O2 + log(S_O2 - O2*) + log Y - log mu_max - log X]
def terms(U):
    """Independent uniform draws -> additive terms of log R*."""
    d = LO + U * (HI - LO)
    i = {k: j for j, k in enumerate(NAMES)}
    return np.column_stack([
        np.log(d[:, i["D_O2"]]),
        np.log(np.maximum(d[:, i["S_O2"]] - d[:, i["O2_star"]], 1e-9)),
        np.log(d[:, i["Y_xO2"]]),
        -np.log(d[:, i["mu_max"]]),
        -np.log(d[:, i["X"]]),
    ])

samp = qmc.Sobol(d=len(NAMES), scramble=True, seed=7).random_base2(21)  # 2,097,152
T = terms(samp)
V = T.var(axis=0, ddof=1)
shares = V / V.sum()
ana = pd.DataFrame({
    "term": ["D_O2", "S_O2 - O2*", "Y_xO2", "mu_max", "X"],
    "variance_share_S1_ST": shares,
}).sort_values("variance_share_S1_ST", ascending=False)
ana.to_csv(os.path.join(OUT, "analytic_variance_Rstar.csv"), index=False)
print("\n=== B1. analytic variance shares of log R* (S1 = ST, additive) ===")
print(ana.round(4).to_string(index=False))

prob_r = {"num_vars": 6, "names": NAMES,
          "bounds": [[PRIOR[k][0], PRIOR[k][1]] for k in NAMES]}
conv_rows = []
for N in [128, 256, 512, 1024, 2048]:
    Xs = saltelli.sample(prob_r, N, calc_second_order=False)
    Y = np.array([M.r_core_um(dict(zip(NAMES, row))) for row in Xs])
    Si = sobol.analyze(prob_r, Y, calc_second_order=False, print_to_console=False)
    for j, nm in enumerate(NAMES):
        conv_rows.append({"N": N, "parameter": nm, "S1": Si["S1"][j],
                          "S1_conf": Si["S1_conf"][j], "ST": Si["ST"][j],
                          "ST_conf": Si["ST_conf"][j]})
conv = pd.DataFrame(conv_rows)
conv.to_csv(os.path.join(OUT, "sobol_Rstar_convergence.csv"), index=False)
print("\n=== B2. Sobol convergence, ST ===")
print(conv.pivot(index="parameter", columns="N", values="ST").round(3).to_string())

# ---------------------------------------------------------------- C. 72-h residual Sobol
prob_res = {
    "num_vars": 7,
    "names": ["mu_max", "k_rev", "k_A", "X", "EC50_dorm", "D_A", "D_O2"],
    "bounds": [[0.4, 1.6], [0.02, 0.20], [0.6, 2.4], [5000.0, 20000.0],
               [50.0, 500.0], [1e-11 * 3600, 1e-9 * 3600], [1.0e-9 * 3600, 2.0e-9 * 3600]],
}
N_RES = int(os.environ.get("N_RES", 1024))
Xr = saltelli.sample(prob_res, N_RES, calc_second_order=False)
Yr = np.empty(len(Xr))
for i, row in enumerate(Xr):
    d = dict(zip(prob_res["names"], row))
    d.update(t_max=72.0, early_stop=False, k_bind=0.05)
    _, resid = M.simulate(200.0, d)
    Yr[i] = np.log10(max(resid, 1e-9))
Si = sobol.analyze(prob_res, Yr, calc_second_order=False, print_to_console=False)
df_res = pd.DataFrame({"parameter": prob_res["names"], "S1": Si["S1"], "S1_conf": Si["S1_conf"],
                       "ST": Si["ST"], "ST_conf": Si["ST_conf"]}).sort_values("ST", ascending=False)
df_res.to_csv(os.path.join(OUT, "sobol_residual_72h_binding.csv"), index=False)
print("\n=== C. Sobol, log residual at 72 h, R = 200 um, binding on (N=%d) ===" % N_RES)
print(df_res.round(3).to_string(index=False))
print("residual range %.4f - %.4f" % (10 ** Yr.min(), 10 ** Yr.max()))

# ---------------------------------------------------------------- D. D_A sweep with binding
DA_LIST = [1e-12, 2e-12, 5e-12, 1e-11, 2e-11, 5e-11, 1e-10, 2e-10, 5e-10, 1e-9, 2e-9]
rows = []
for DA in DA_LIST:
    for R in [150, 250, 350]:
        t99, _ = M.simulate(R, {"k_bind": 0.05, "D_A": DA * 3600})
        rows.append({"D_A_m2_s": DA, "R_um": R, "t99_h": t99})
da = pd.DataFrame(rows)
da.to_csv(os.path.join(OUT, "sweep_DA_binding.csv"), index=False)
print("\n=== D. D_A sweep (k_bind = 0.05) ===")
print(da.pivot(index="D_A_m2_s", columns="R_um", values="t99_h").round(1).to_string())

# A_center fraction at t=0 for the same sweep
def a_center(R_um, DA, kb=0.05):
    q = dict(M.BASE); q.update({"k_bind": kb, "D_A": DA * 3600})
    R = R_um * 1e-6; N = q["N"]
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
    B = np.full(N, q["X"]); Am = np.full(N, q["A_bulk"])
    for _ in range(200):
        qA = q["k_bind"] * B * Am / (Am + q["K_A"])
        new = M._steady(q["A_bulk"], qA, q["D_A"], q["D_O2"], A, vol, N)
        if np.max(np.abs(new - Am)) < 1e-9:
            Am = new; break
        Am = 0.5 * Am + 0.5 * new
    return float(Am[0] / q["A_bulk"])

ac = [{"D_A_m2_s": d, "R_um": R, "A_center_fraction": a_center(R, d)}
      for d in DA_LIST for R in [150, 250, 350]]
pd.DataFrame(ac).to_csv(os.path.join(OUT, "sweep_DA_Acenter.csv"), index=False)

# ---------------------------------------------------------------- E. O2 profiles
def o2_profile(R_um, params=None):
    q = dict(M.BASE)
    if params:
        q.update(params)
    R = R_um * 1e-6; N = q["N"]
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
    qO2 = q["mu_max"] * B / q["Y_xO2"] + 0.02 * B
    return rc * 1e6, rf * 1e6, M._steady(q["S_O2"], qO2, q["D_O2"], q["D_O2"], A, vol, N)

pen = []
prof = {}
for R in [50, 100, 150, 200, 300]:
    rc, rf, O2 = o2_profile(R)
    prof[R] = (rc, O2)
    below = np.where(O2 < M.BASE["O2_star"])[0]
    if len(below):
        j = below[0]
        r_star = 0.5 * (rc[j] + rc[j - 1]) if j > 0 else 0.0
        depth = R - r_star
    else:
        depth = np.nan
    pen.append({"R_um": R, "O2_center": float(O2[0]), "penetration_depth_um": float(depth),
                "center_fraction_of_R": float(r_star / R) if len(below) else np.nan})
pen = pd.DataFrame(pen)
pen.to_csv(os.path.join(OUT, "o2_penetration_depth.csv"), index=False)
print("\n=== E. O2 penetration depth (Stewart 2003 reference: 77 um; range 20-100 um) ===")
print(pen.round(2).to_string(index=False))

# ---------------------------------------------------------------- F. negative control
neg_rows = []
for R in [5, 25, 50, 75, 100, 125, 150, 175, 200, 250, 300, 400]:
    t_on, _ = M.simulate(R, {})
    t_off, _ = M.simulate(R, {"k_dorm": 0.0})
    neg_rows.append({"R_um": R, "t99_dorm_on": t_on, "t99_dorm_off": t_off})
neg = pd.DataFrame(neg_rows)
neg.to_csv(os.path.join(OUT, "negative_control_main.csv"), index=False)

# ---------------------------------------------------------------- G. lactate module
lac_rows = []
for R in [50, 100, 150, 200, 300, 400]:
    base = {"k_H": 0.5}
    t_no, _ = M.simulate(R, base)
    t_lac, _ = M.simulate(R, dict(base, lactate_on=True))
    t_buf, _ = M.simulate(R, dict(base, lactate_on=True, buffer_L=True))
    # lactate at centre, t=0
    q = dict(M.BASE); q.update({"lactate_on": True, "k_H": 0.5})
    Rm = R * 1e-6; N = q["N"]
    rc, rf, dr, r2f, vol = M._geom(Rm, N)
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
    Lct = M._steady(0.0, -q["y_L"] * mu * B, q["D_L"], q["D_O2"], A, vol, N)
    lac_rows.append({"R_um": R, "L_center_g_m3": float(Lct[0]),
                     "fL_center": float(1 / (1 + (Lct[0] / q["L50"]) ** 2)),
                     "t99_immune": t_no, "t99_immune_lactate": t_lac,
                     "t99_immune_lactate_buffered": t_buf})
lac = pd.DataFrame(lac_rows)
lac.to_csv(os.path.join(OUT, "lactate_module.csv"), index=False)
print("\n=== G. lactate module ===")
print(lac.round(2).to_string(index=False))

json.dump({"rstar_band": band}, open(os.path.join(OUT, "revision_summary.json"), "w"), indent=2)

# ---------------------------------------------------------------- figures
# Fig A: prediction band
fig, ax = plt.subplots(figsize=(4.2, 2.6))
ax.hist(Rstar, bins=120, color="#5d6d7e", alpha=0.85)
for q, ls in [(5, "--"), (50, "-"), (95, "--")]:
    ax.axvline(np.percentile(Rstar, q), color="k", lw=0.9, ls=ls)
ax.axvspan(np.percentile(Rstar, 5), np.percentile(Rstar, 95), color="k", alpha=0.08)
ax.set_xlabel("Predicted ceiling radius R* (um)")
ax.set_ylabel("Draws")
ax.set_title("R* prediction band (N = 200,000)", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_rstar_band.png"), dpi=300); plt.close()

# Fig B: convergence
fig, ax = plt.subplots(figsize=(4.2, 2.8))
ANAMAP = dict(zip(ana.term, ana.variance_share_S1_ST))
for nm in ["X", "mu_max", "S_O2", "D_O2", "Y_xO2"]:
    s = conv[conv.parameter == nm].sort_values("N")
    ax.plot(s.N, s.ST, "o-", ms=3, label=nm)
    key = "S_O2 - O2*" if nm == "S_O2" else nm
    ax.axhline(ANAMAP.get(key, np.nan), color="grey", lw=0.5, ls=":")
ax.set_xscale("log", base=2); ax.set_xlabel("Saltelli base sample N")
ax.set_ylabel("Total-order index ST")
ax.legend(fontsize=6, frameon=False, ncol=2)
ax.set_title("Sobol convergence vs analytic shares (dotted)", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_sobol_convergence.png"), dpi=300); plt.close()

# Fig C: D_A sweep
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
acdf = pd.DataFrame(ac)
for R in [150, 250, 350]:
    s = acdf[acdf.R_um == R]
    axes[0].plot(s.D_A_m2_s, s.A_center_fraction, "o-", ms=3, label=f"R = {R} um")
axes[0].axvspan(1e-10, 1e-9, color="tab:green", alpha=0.15, label="measured D_A")
axes[0].set_xscale("log"); axes[0].set_xlabel("D_A (m2/s)")
axes[0].set_ylabel("Centre / bulk vancomycin")
axes[0].legend(fontsize=6, frameon=False)
for R in [150, 250, 350]:
    s = da[da.R_um == R]
    axes[1].plot(s.D_A_m2_s, s.t99_h, "o-", ms=3, label=f"R = {R} um")
axes[1].axvspan(1e-10, 1e-9, color="tab:green", alpha=0.15)
axes[1].set_xscale("log"); axes[1].set_xlabel("D_A (m2/s)")
axes[1].set_ylabel("Time to 99% clearance (h)")
axes[1].legend(fontsize=6, frameon=False)
fig.suptitle("Diffusion is not rate-limiting even with matrix binding (k_bind = 0.05)", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_DA_sweep.png"), dpi=300); plt.close()

# Fig D: O2 profiles
fig, ax = plt.subplots(figsize=(4.2, 2.9))
for R, (rc, O2) in prof.items():
    ax.plot(rc / R, O2 / M.BASE["S_O2"], lw=1.1, label=f"R = {R} um")
ax.axhline(M.BASE["O2_star"] / M.BASE["S_O2"], color="k", ls="--", lw=0.7)
ax.set_xlabel("Normalised radius r/R")
ax.set_ylabel("O2 / saturation")
ax.set_ylim(-0.02, 1.02)
ax.legend(fontsize=6, frameon=False)
ax.set_title("O2 profiles; dashed = dormancy threshold (2%)", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_o2_profiles.png"), dpi=300); plt.close()

# Fig E: negative control (main)
fig, ax = plt.subplots(figsize=(4.2, 2.8))
ax.plot(neg.R_um, neg.t99_dorm_on, "o-", ms=4, label="dormancy on (k_dorm = 0.5)")
ax.plot(neg.R_um, neg.t99_dorm_off, "s-", ms=4, label="dormancy off (k_dorm = 0)")
ax.set_yscale("log"); ax.set_xlabel("Aggregate radius R (um)")
ax.set_ylabel("Time to 99% clearance (h)")
ax.legend(fontsize=7, frameon=False)
ax.set_title("Negative control: the ceiling requires dormancy", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_negative_control_main.png"), dpi=300); plt.close()

# Fig F: lactate
fig, ax = plt.subplots(figsize=(4.2, 2.7))
ax.plot(lac.R_um, lac.L_center_g_m3, "o-", ms=4, label="lactate at centre")
ax.axhline(100, color="r", ls="--", lw=0.8, label="L50 = 100 g/m3")
ax.set_xlabel("Aggregate radius R (um)"); ax.set_ylabel("Lactate at centre (g/m3)")
ax.legend(fontsize=7, frameon=False)
ax.set_title("Lactate stays far below the immunosuppressive range", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_lactate.png"), dpi=300); plt.close()

print("\nDONE ->", OUT)
