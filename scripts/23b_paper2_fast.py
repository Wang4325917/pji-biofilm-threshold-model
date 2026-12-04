import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""Step 23b — fast sections D-I of the v3 analysis (converged dt, N=80)."""
import os
import sys
import json
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M

OUT = str(ROOT / "results/paper2")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.linewidth": 0.8})
T0 = time.time()
def stamp(m): print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)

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
g2 = pd.DataFrame(rows)
g2.to_csv(os.path.join(OUT, "scan_DA_EC50dorm.csv"), index=False)
print(g2.pivot_table(index="EC50_dorm", columns="D_A_m2_s", values="t99").round(1).to_string())

# ---------------------------------------------------------------- E. k_bind
stamp("E k_bind")
rows = []
for kb in [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]:
    for R in [150, 250]:
        t, _ = M.simulate(R, {"k_bind": kb})
        rows.append({"k_bind": kb, "R_um": R, "t99": t})
kbdf = pd.DataFrame(rows)
kbdf.to_csv(os.path.join(OUT, "sweep_kbind.csv"), index=False)
print(kbdf.pivot(index="k_bind", columns="R_um", values="t99").round(2).to_string())

# ---------------------------------------------------------------- F. L50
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
    print("R=%d Lmax=%.1f fLmin=%.3f imm_max=%.3f Ba_c=%.0f Ba_s=%.0f"
          % (R, f["L"].max(), f["fL"].min(), f["immune"].max(), f["B_a"][0], f["B_a"][-1]))
np.save(os.path.join(OUT, "profiles.npy"), prof_store, allow_pickle=True)

# ---------------------------------------------------------------- H. mu-Y correlation
stamp("H mu-Y")
rng = np.random.default_rng(7)
n = 100_000
u = rng.random((n, 6))
base = {"D_O2": 1e-9 * 3600 + u[:, 0] * 1e-9 * 3600,
        "mu_max": 0.4 + u[:, 1] * 1.2, "X": 5000 + u[:, 2] * 15000,
        "Y_xO2": 0.6 + u[:, 3] * 0.4, "S_O2": 4 + u[:, 4] * 4,
        "O2_star": 0.06 + u[:, 5] * 0.24}
R_ind = np.array([M.r_core_um({k: base[k][i] for k in base}) for i in range(n)])
rho = -0.5
z1 = rng.standard_normal(n); z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
base2 = dict(base); base2["mu_max"] = 0.4 + norm.cdf(z1) * 1.2; base2["Y_xO2"] = 0.6 + norm.cdf(z2) * 0.4
R_cor = np.array([M.r_core_um({k: base2[k][i] for k in base2}) for i in range(n)])
corr = pd.DataFrame([
    {"sampling": "independent", "p5": np.percentile(R_ind, 5), "median": np.percentile(R_ind, 50),
     "p95": np.percentile(R_ind, 95), "P_lt_80": np.mean(R_ind < 80)},
    {"sampling": "mu-Y rho=-0.5", "p5": np.percentile(R_cor, 5), "median": np.percentile(R_cor, 50),
     "p95": np.percentile(R_cor, 95), "P_lt_80": np.mean(R_cor < 80)}])
corr.to_csv(os.path.join(OUT, "rstar_muY_correlation.csv"), index=False)
print(corr.round(1).to_string(index=False))

# ---------------------------------------------------------------- I. k_A
stamp("I k_A")
rows = []
for ka in [0.3, 0.6, 1.2, 2.4, 5.0]:
    for R in [150, 300]:
        t, _ = M.simulate(R, {"k_A": ka})
        rows.append({"k_A": ka, "R_um": R, "t99": t})
kadf = pd.DataFrame(rows)
kadf.to_csv(os.path.join(OUT, "sweep_kA.csv"), index=False)
print(kadf.pivot(index="k_A", columns="R_um", values="t99").round(2).to_string())

# ---------------------------------------------------------------- dose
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
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
for ax, R in zip(axes, [150, 200]):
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
fig.suptitle("t99 across drug diffusion and dormant-cell tolerance", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_2d_DA_EC50.png"), dpi=300); plt.close()

fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.4))
for R, f in prof_store.items():
    x = f["r"] / (R * 1e-6)
    axes[0, 0].plot(x, f["L"], lw=1.1, label="R = %d um" % R)
    axes[0, 1].plot(x, f["fL"], lw=1.1, label="R = %d um" % R)
    axes[1, 0].plot(x, f["immune"], lw=1.1, label="R = %d um" % R)
    axes[1, 1].plot(x, f["B_a"] / M.BASE["X"], lw=1.1, label="R = %d um" % R)
axes[0, 0].axhline(100, color="r", ls="--", lw=0.7); axes[0, 0].set_ylabel("Lactate (g/m3)")
axes[0, 1].set_ylabel("f_L"); axes[1, 0].set_ylabel("Immune kill (1/h)"); axes[1, 1].set_ylabel("B_a / X")
for ax in axes.flat:
    ax.set_xlabel("Normalised radius r/R"); ax.legend(fontsize=6, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_radial_profiles.png"), dpi=300); plt.close()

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
stamp("DONE")
