import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""
Step 23 — Paper 2 v3: temporal-convergence-corrected results + expert round 2.

Sections
A. Grid / time-step convergence (N = 40/80/160; dt = 0.25 -> 0.015625)
B. t99 definition: total biomass vs active biomass only
C. Prior Monte Carlo of t99 (k_rev propagated), median and 5-95% band
D. 2-D scan D_A x EC50_dorm (t99 heat map), R = 150 and 200
E. k_bind sweep 0.005-0.2
F. L50 sweep 10-200
G. Radial profiles: O2, lactate, f_L, immune killing, active biomass
H. mu_max - Y_xO2 negative correlation vs independent sampling
I. k_A sweep
J. Scenarios, negative control, dose scan at converged dt
"""
import os
import sys
import json
import time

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
T0 = time.time()

def stamp(msg):
    print("[%6.1fs] %s" % (time.time() - T0, msg), flush=True)

# ---------------------------------------------------------------- A. convergence
stamp("A convergence")
rows = []
for N in [40, 80, 160, 320]:
    for dt in [0.25, 0.125, 0.0625, 0.03125]:
        t, _ = M.simulate(150.0, {"N": N, "dt": dt})
        rows.append({"N": N, "dt": dt, "t99": t})
conv = pd.DataFrame(rows)
conv.to_csv(os.path.join(OUT, "convergence_grid_dt.csv"), index=False)
ref = conv[(conv.N == 40) & (conv.dt == conv.dt.min())].t99.iloc[0]
conv["pct_vs_finest_dt"] = 100 * (conv.t99 - ref) / ref
print(conv.pivot(index="N", columns="dt", values="t99").round(2).to_string())
print("reference t99 (N=40, finest dt) = %.2f h" % ref)

# ---------------------------------------------------------------- B. t99 definition
stamp("B t99 definition")
rows = []
for R in [5, 25, 50, 75, 100, 125, 140, 150, 175, 200, 250, 300, 400]:
    tt, _ = M.simulate(R, {})
    ta, _ = M.simulate(R, {"count_active_only": True})
    rows.append({"R_um": R, "t99_total": tt, "t99_active": ta,
                 "ratio": ta / tt if np.isfinite(tt) else np.nan})
defn = pd.DataFrame(rows)
defn.to_csv(os.path.join(OUT, "t99_definition.csv"), index=False)
print(defn.round(2).to_string(index=False))

# ---------------------------------------------------------------- J. scenarios at converged dt
stamp("J scenarios")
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
        t, resid = M.simulate(R, p)
        rows.append({"scenario": name, "R_um": R, "t99_h": t, "residual": resid})
sc = pd.DataFrame(rows)
sc.to_csv(os.path.join(OUT, "scenarios_v3.csv"), index=False)
print(sc.pivot(index="R_um", columns="scenario", values="t99_h").round(1).to_string())

neg = []
for R in [5, 25, 50, 75, 100, 125, 140, 150, 175, 200, 250, 300, 400]:
    t, _ = M.simulate(R, {"k_dorm": 0.0})
    neg.append({"R_um": R, "t99_no_dormancy": t})
neg = pd.DataFrame(neg)
neg.to_csv(os.path.join(OUT, "negative_control_v3.csv"), index=False)
print(neg.round(2).to_string(index=False))

# ---------------------------------------------------------------- C. prior MC of t99
stamp("C prior MC")
LO = {"D_O2": 1e-9 * 3600, "mu_max": 0.4, "X": 5000.0, "Y_xO2": 0.6,
      "S_O2": 4.0, "O2_star": 0.06, "k_rev": 0.02, "k_A": 0.6, "EC50_dorm": 50.0}
HI = {"D_O2": 2e-9 * 3600, "mu_max": 1.6, "X": 20000.0, "Y_xO2": 1.0,
      "S_O2": 8.0, "O2_star": 0.30, "k_rev": 0.20, "k_A": 2.4, "EC50_dorm": 500.0}
rng = np.random.default_rng(20261203)
NDRAW = 500
mc_rows = []
for R in [50, 100, 150, 200, 300, 400]:
    draws = {k: LO[k] + rng.random(NDRAW) * (HI[k] - LO[k]) for k in LO}
    vals = []
    for i in range(NDRAW):
        d = {k: draws[k][i] for k in LO}
        t, _ = M.simulate(R, d)
        vals.append(t if np.isfinite(t) else 1100.0)
    vals = np.array(vals)
    cens = float(np.mean(vals >= 1100))
    mc_rows.append({"R_um": R, "n": NDRAW, "p5": np.percentile(vals, 5),
                    "p25": np.percentile(vals, 25), "median": np.median(vals),
                    "p75": np.percentile(vals, 75), "p95": np.percentile(vals, 95),
                    "frac_censored_6wk": cens})
    stamp("  R=%d done (cens %.2f)" % (R, cens))
mc = pd.DataFrame(mc_rows)
mc.to_csv(os.path.join(OUT, "t99_prior_mc.csv"), index=False)
print(mc.round(1).to_string(index=False))

# k_rev-only propagation (others fixed) for direct comparison
krev_rows = []
for R in [150, 200, 300]:
    vals = []
    for kr in rng.uniform(0.02, 0.20, 200):
        t, _ = M.simulate(R, {"k_rev": kr})
        vals.append(t if np.isfinite(t) else 1100.0)
    vals = np.array(vals)
    krev_rows.append({"R_um": R, "p5": np.percentile(vals, 5), "median": np.median(vals),
                      "p95": np.percentile(vals, 95)})
krev = pd.DataFrame(krev_rows)
krev.to_csv(os.path.join(OUT, "t99_krev_propagation.csv"), index=False)
print(krev.round(1).to_string(index=False))

# ---------------------------------------------------------------- D. 2-D scan
stamp("D 2D scan")
DA_list = np.array([1e-11, 2e-11, 5e-11, 1e-10, 2e-10, 5e-10, 1e-9])
EC_list = np.array([1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0])
rows = []
for R in [150, 200]:
    for DA in DA_list:
        for ec in EC_list:
            t, _ = M.simulate(R, {"D_A": DA * 3600, "EC50_dorm": ec, "k_bind": 0.05})
            rows.append({"R_um": R, "D_A_m2_s": DA, "EC50_dorm": ec,
                         "t99": t if np.isfinite(t) else 1100.0})
grid2d = pd.DataFrame(rows)
grid2d.to_csv(os.path.join(OUT, "scan_DA_EC50dorm.csv"), index=False)
print(grid2d.pivot_table(index="EC50_dorm", columns="D_A_m2_s", values="t99").round(1).to_string())

# ---------------------------------------------------------------- E. k_bind sweep
stamp("E k_bind")
rows = []
for kb in [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]:
    for R in [150, 250]:
        t, _ = M.simulate(R, {"k_bind": kb})
        rows.append({"k_bind": kb, "R_um": R, "t99": t})
kbdf = pd.DataFrame(rows)
kbdf.to_csv(os.path.join(OUT, "sweep_kbind.csv"), index=False)
print(kbdf.pivot(index="k_bind", columns="R_um", values="t99").round(2).to_string())

# ---------------------------------------------------------------- F. L50 sweep
stamp("F L50")
rows = []
for L50 in [10.0, 25.0, 50.0, 100.0, 200.0]:
    for R in [150, 200, 300]:
        t, _ = M.simulate(R, {"k_H": 0.5, "lactate_on": True, "L50": L50})
        t0_, _ = M.simulate(R, {"k_H": 0.5})
        rows.append({"L50": L50, "R_um": R, "t99_lactate": t, "t99_no_lactate": t0_,
                     "pct_delta": 100 * (t - t0_) / t0_ if np.isfinite(t0_) else np.nan})
l50 = pd.DataFrame(rows)
l50.to_csv(os.path.join(OUT, "sweep_L50.csv"), index=False)
print(l50.pivot(index="L50", columns="R_um", values="pct_delta").round(2).to_string())

# ---------------------------------------------------------------- G. profiles
stamp("G profiles")
prof_store = {}
for R in [150, 300]:
    _, _, f = M.simulate(R, {"lactate_on": True, "k_H": 0.5, "snapshot_at": 1.0})
    prof_store[R] = f
    print("R=%d  Lmax=%.1f  fLmin=%.3f  immune max=%.3f  Ba centre=%.0f  Ba surf=%.0f"
          % (R, f["L"].max(), f["fL"].min(), f["immune"].max(), f["B_a"][0], f["B_a"][-1]))
np.save(os.path.join(OUT, "profiles.npy"), prof_store, allow_pickle=True)

# ---------------------------------------------------------------- H. mu-Y correlation
stamp("H mu-Y correlation")
n = 200_000
u = rng.random((n, 6))
# independent baseline
d = {"D_O2": 1e-9 * 3600 + u[:, 0] * (1e-9 * 3600),
     "mu_max": 0.4 + u[:, 1] * 1.2,
     "X": 5000 + u[:, 2] * 15000,
     "Y_xO2": 0.6 + u[:, 3] * 0.4,
     "S_O2": 4 + u[:, 4] * 4,
     "O2_star": 0.06 + u[:, 5] * 0.24}
R_ind = np.array([M.r_core_um({k: d[k][i] for k in d}) for i in range(n)])
# Gaussian copula with rho = -0.5 between mu_max and Y
rho = -0.5
z1 = rng.standard_normal(n)
z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
from scipy.stats import norm
u_mu = norm.cdf(z1); u_y = norm.cdf(z2)
d2 = dict(d)
d2["mu_max"] = 0.4 + u_mu * 1.2
d2["Y_xO2"] = 0.6 + u_y * 0.4
R_cor = np.array([M.r_core_um({k: d2[k][i] for k in d2}) for i in range(n)])
corr = pd.DataFrame([
    {"sampling": "independent", "p5": np.percentile(R_ind, 5), "median": np.percentile(R_ind, 50),
     "p95": np.percentile(R_ind, 95), "P_lt_80": np.mean(R_ind < 80)},
    {"sampling": "mu-Y rho=-0.5", "p5": np.percentile(R_cor, 5), "median": np.percentile(R_cor, 50),
     "p95": np.percentile(R_cor, 95), "P_lt_80": np.mean(R_cor < 80)},
])
corr.to_csv(os.path.join(OUT, "rstar_muY_correlation.csv"), index=False)
print(corr.round(1).to_string(index=False))

# ---------------------------------------------------------------- I. k_A sweep
stamp("I k_A")
rows = []
for ka in [0.3, 0.6, 1.2, 2.4, 5.0]:
    for R in [150, 300]:
        t, _ = M.simulate(R, {"k_A": ka})
        rows.append({"k_A": ka, "R_um": R, "t99": t})
kadf = pd.DataFrame(rows)
kadf.to_csv(os.path.join(OUT, "sweep_kA.csv"), index=False)
print(kadf.pivot(index="k_A", columns="R_um", values="t99").round(2).to_string())

# ---------------------------------------------------------------- dose scan
stamp("dose")
rows = []
for A in [3, 10, 30, 100, 300, 1000, 3000]:
    for R in [150, 300]:
        t, _ = M.simulate(R, {"A_bulk": A})
        rows.append({"A_bulk_mg_L": A, "R_um": R, "t99": t})
dose = pd.DataFrame(rows)
dose.to_csv(os.path.join(OUT, "dose_saturation_v3.csv"), index=False)
print(dose.pivot(index="A_bulk_mg_L", columns="R_um", values="t99").round(2).to_string())

# ---------------------------------------------------------------- figures
# convergence
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
for N in [40, 80, 160]:
    s = conv[conv.N == N].sort_values("dt")
    axes[0].plot(s.dt, s.t99, "o-", ms=3, label="N = %d" % N)
axes[0].set_xscale("log"); axes[0].invert_xaxis()
axes[0].set_xlabel("time step dt (h)"); axes[0].set_ylabel("t99 at R = 150 um (h)")
axes[0].legend(fontsize=7, frameon=False)
axes[1].plot(defn.R_um, defn.t99_total, "o-", ms=3, label="total biomass")
axes[1].plot(defn.R_um, defn.t99_active, "s-", ms=3, label="active cells only")
axes[1].set_xlabel("Aggregate radius R (um)"); axes[1].set_ylabel("t99 (h)")
axes[1].set_yscale("log"); axes[1].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_convergence_definition.png"), dpi=300); plt.close()

# prior MC band
fig, ax = plt.subplots(figsize=(4.4, 2.8))
ax.fill_between(mc.R_um, mc.p5, mc.p95, color="tab:blue", alpha=0.2, label="5-95%")
ax.fill_between(mc.R_um, mc.p25, mc.p75, color="tab:blue", alpha=0.3, label="25-75%")
ax.plot(mc.R_um, mc["median"], "o-", color="tab:blue", ms=3, label="median")
ax.set_xlabel("Aggregate radius R (um)"); ax.set_ylabel("t99 (h)")
ax.set_yscale("log"); ax.legend(fontsize=7, frameon=False)
ax.set_title("Prior propagation of t99 (k_rev 0.02-0.20 h-1)", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_t99_prior_band.png"), dpi=300); plt.close()

# 2D heatmap
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
for ax, R in zip(axes, [150, 200]):
    g = grid2d[grid2d.R_um == R].pivot(index="EC50_dorm", columns="D_A_m2_s", values="t99")
    im = ax.imshow(g.values, aspect="auto", origin="lower", cmap="viridis",
                   extent=[np.log10(DA_list[0]), np.log10(DA_list[-1]), -0.5, len(EC_list) - 0.5])
    ax.set_yticks(range(len(EC_list))); ax.set_yticklabels(["%g" % e for e in EC_list])
    ax.set_xticks(np.log10(DA_list)); ax.set_xticklabels(["1e-11", "", "5e-11", "1e-10", "", "5e-10", "1e-9"], fontsize=6)
    ax.axvspan(np.log10(1e-10), np.log10(1e-9), color="w", alpha=0.15)
    ax.set_xlabel("D_A (m2/s)"); ax.set_ylabel("EC50_dorm (g/m3)")
    ax.set_title("R = %d um" % R, fontsize=8)
    plt.colorbar(im, ax=ax, label="t99 (h)")
fig.suptitle("t99 across drug diffusion and dormant-cell tolerance", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_2d_DA_EC50.png"), dpi=300); plt.close()

# profiles
fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.4))
for R, f in prof_store.items():
    x = f["r"] / (R * 1e-6)
    axes[0, 0].plot(x, f["L"], lw=1.1, label="R = %d um" % R)
    axes[0, 1].plot(x, f["fL"], lw=1.1, label="R = %d um" % R)
    axes[1, 0].plot(x, f["immune"], lw=1.1, label="R = %d um" % R)
    axes[1, 1].plot(x, f["B_a"] / M.BASE["X"], lw=1.1, label="R = %d um" % R)
axes[0, 0].axhline(100, color="r", ls="--", lw=0.7); axes[0, 0].set_ylabel("Lactate (g/m3)")
axes[0, 1].set_ylabel("f_L (immune suppression)")
axes[1, 0].set_ylabel("Immune kill rate (1/h)")
axes[1, 1].set_ylabel("B_a / X")
for ax in axes.flat:
    ax.set_xlabel("Normalised radius r/R"); ax.legend(fontsize=6, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_radial_profiles.png"), dpi=300); plt.close()

# L50 and k_bind
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
for R in [150, 200, 300]:
    s = l50[l50.R_um == R]
    axes[0].plot(s.L50, s.pct_delta, "o-", ms=3, label="R = %d um" % R)
axes[0].axhline(0, color="k", lw=0.7); axes[0].set_xlabel("L50 (g/m3)")
axes[0].set_ylabel("t99 change vs no lactate (%)"); axes[0].legend(fontsize=6, frameon=False)
for R in [150, 250]:
    s = kbdf[kbdf.R_um == R]
    axes[1].plot(s.k_bind, s.t99, "o-", ms=3, label="R = %d um" % R)
axes[1].set_xlabel("k_bind (g/g/h)"); axes[1].set_ylabel("t99 (h)")
axes[1].legend(fontsize=6, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_L50_kbind.png"), dpi=300); plt.close()

json.dump({"t99_reference": float(ref), "runtime_s": time.time() - T0},
          open(os.path.join(OUT, "v3_summary.json"), "w"), indent=2)
stamp("DONE")
