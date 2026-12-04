import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""Step 28 — round-4 expert checks: K_O2, negative control, phase diagram, censoring,
free drug, EC50_active, large R, t99.9, slab analytic."""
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
rng = np.random.default_rng(404)


def mu_shell(K, S=0.30):
    return 0.8 * S / (S + K)


# ---------------------------------------------------------------- A. K_O2
stamp("A K_O2")
rows = []
for K in [0.02, 0.05, 0.20]:
    for R in [20, 30, 50, 100]:
        rows.append({"K_O2": K, "mu_shell": mu_shell(K), "R_um": R,
                     "t99": M.simulate(R, {"K_O2": K})[0]})
ko = pd.DataFrame(rows)
ko.to_csv(os.path.join(OUT, "sensitivity_KO2.csv"), index=False)
print(ko.pivot(index="R_um", columns="K_O2", values="t99").round(1).to_string())

fail_rows = []
for K in [0.02, 0.05, 0.20]:
    for ka in [0.5, 1.2]:
        fails = 0
        N = 8
        for _ in range(N):
            d = {"K_O2": K, "k_A": ka, "S_O2": rng.uniform(0.15, 0.6),
                 "mu_max": rng.uniform(0.4, 1.6), "X": rng.uniform(5000, 20000),
                 "Y_xO2": rng.uniform(0.6, 1.0), "EC50_dorm": rng.uniform(50, 500)}
            d["O2_star"] = 0.02 * d["S_O2"]
            t, _ = M.simulate(50, d)
            fails += int(not np.isfinite(t))
        fail_rows.append({"K_O2": K, "k_A": ka, "frac_fail": fails / N})
kof = pd.DataFrame(fail_rows)
kof.to_csv(os.path.join(OUT, "sensitivity_KO2_failure.csv"), index=False)
print(kof.pivot(index="K_O2", columns="k_A", values="frac_fail").to_string())

# ---------------------------------------------------------------- B. negative control fine
stamp("B negative control")
rows = []
for R in [5, 10, 15, 20, 25, 30, 35, 40, 50, 60]:
    rows.append({"R_um": R, "dorm_on": M.simulate(R, {})[0],
                 "dorm_off": M.simulate(R, {"k_dorm": 0.0})[0],
                 "no_kill": M.simulate(R, {"k_A": 0.0})[0]})
neg = pd.DataFrame(rows)
neg.to_csv(os.path.join(OUT, "negative_control_fine.csv"), index=False)
print(neg.round(1).to_string(index=False))

# ---------------------------------------------------------------- C. phase diagram
stamp("C phase diagram")
RG = [5, 10, 20, 30, 50, 75, 100, 150, 200]
KAG = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6, 2.4]
rows = []
for R in RG:
    for ka in KAG:
        t, _ = M.simulate(R, {"k_A": ka, "t_max": 1008.0})
        rows.append({"R_um": R, "k_A": ka, "t99": t if np.isfinite(t) else np.nan})
ph = pd.DataFrame(rows)
ph.to_csv(os.path.join(OUT, "phase_diagram.csv"), index=False)

# ---------------------------------------------------------------- D. censored rho
stamp("D censored rho")
j = pd.read_csv(os.path.join(OUT, "joint_Rstar_t99_bone.csv"))
j["t99c"] = j.t99_R50.fillna(1100.0)
rho_all, p_all = spearmanr(j.R_star_um, j.t99c)
ok = j.dropna(subset=["t99_R50"])
rho_ok, p_ok = spearmanr(ok.R_star_um, ok.t99_R50)
boot = []
for _ in range(2000):
    s = j.sample(len(j), replace=True, random_state=None)
    boot.append(spearmanr(s.R_star_um, s.t99c).correlation)
ci = (np.percentile(boot, 2.5), np.percentile(boot, 97.5))
pd.Series({"rho_all": rho_all, "p_all": p_all, "rho_cleared": rho_ok, "p_cleared": p_ok,
           "boot_lo": ci[0], "boot_hi": ci[1]}).to_csv(os.path.join(OUT, "rho_censored.csv"))
print("rho_all=%.3f (CI %.3f, %.3f)  rho_cleared=%.3f" % (rho_all, ci[0], ci[1], rho_ok))

# ---------------------------------------------------------------- E. free drug / EC50_active
stamp("E free drug / EC50")
rows = []
for A in [1.5, 2.5, 5.0, 15.0]:
    rows.append({"A_bulk": A, "t99_R50": M.simulate(50, {"A_bulk": A})[0]})
free = pd.DataFrame(rows)
free.to_csv(os.path.join(OUT, "free_drug.csv"), index=False)
print(free.round(1).to_string(index=False))

rows = []
for ec in [1.0, 2.0, 4.0]:
    for R in [30, 50, 100]:
        rows.append({"EC50_active": ec, "R_um": R,
                     "t99": M.simulate(R, {"EC50": ec})[0]})
eca = pd.DataFrame(rows)
eca.to_csv(os.path.join(OUT, "ec50_active.csv"), index=False)
print(eca.pivot(index="R_um", columns="EC50_active", values="t99").round(1).to_string())

# ---------------------------------------------------------------- F. large R / k_bind
stamp("F large R / k_bind")
rows = []
for R in [300, 500, 1000]:
    for kb in [0.0, 0.05, 0.2]:
        rows.append({"R_um": R, "k_bind": kb,
                     "t99": M.simulate(R, {"k_bind": kb})[0],
                     "resid": M.simulate(R, {"k_bind": kb, "early_stop": False, "t_max": 336.0})[1]})
big = pd.DataFrame(rows)
big.to_csv(os.path.join(OUT, "large_R_kbind.csv"), index=False)
print(big.round(2).to_string(index=False))

# ---------------------------------------------------------------- G. t99 vs t99.9
stamp("G t999")
rows = []
for R in [20, 30, 50, 100]:
    rows.append({"R_um": R, "t99": M.simulate(R, {"endpoint": 0.01})[0],
                 "t999": M.simulate(R, {"endpoint": 0.001})[0],
                 "t9999": M.simulate(R, {"endpoint": 0.0001})[0]})
t9 = pd.DataFrame(rows)
t9.to_csv(os.path.join(OUT, "t99_levels.csv"), index=False)
print(t9.round(1).to_string(index=False))

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(4.4, 2.9))
for K in [0.02, 0.05, 0.2]:
    s = ko[ko.K_O2 == K]
    ax.plot(s.R_um, s.t99, "o-", ms=3, label="K_O2 = %.2f g/m3" % K)
ax.set_xlabel("R (um)"); ax.set_ylabel("t99 (h)"); ax.set_yscale("log")
ax.legend(fontsize=6, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_KO2.png"), dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.4, 2.9))
ax.plot(neg.R_um, neg.dorm_on, "o-", ms=3, label="dormancy on")
ax.plot(neg.R_um, neg.dorm_off, "s-", ms=3, label="dormancy off")
ax.plot(neg.R_um, neg.no_kill, "^-", ms=3, label="no killing (k_A=0)")
ax.set_xlabel("R (um)"); ax.set_ylabel("t99 (h)")
ax.legend(fontsize=6, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_negative_fine.png"), dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.8, 3.2))
g = ph.pivot(index="k_A", columns="R_um", values="t99")
im = ax.imshow(g.values, aspect="auto", origin="lower", cmap="viridis",
               extent=[np.log10(RG[0]), np.log10(RG[-1]), -0.5, len(KAG) - 0.5])
ax.set_yticks(range(len(KAG))); ax.set_yticklabels(["%g" % k for k in KAG])
ax.set_xticks(np.log10(RG)); ax.set_xticklabels(["%g" % r for r in RG], fontsize=6)
ax.axhline(np.searchsorted(KAG, 0.48) - 0.5, color="w", ls="--", lw=1)
ax.axhline(np.searchsorted(KAG, 0.80) - 0.5, color="w", ls=":", lw=1)
ax.axvline(np.log10(29.0), color="w", ls="-", lw=1)
ax.set_xlabel("R (um)"); ax.set_ylabel("k_A (1/h)")
ax.set_title("Phase diagram: horizontal = kinetic, vertical = geometric", fontsize=7)
plt.colorbar(im, ax=ax, label="t99 (h, 1100 = not cleared)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_phase_diagram.png"), dpi=300); plt.close()

# ---------------------------------------------------------------- H. slab analytic
S = 0.30
O = 0.006
D = M.BASE["D_O2"]
q0 = M.BASE["mu_max"] * M.BASE["X"] / M.BASE["Y_xO2"] + 0.02 * M.BASE["X"]
L_single = np.sqrt(2 * D * (S - O) / q0) * 1e6       # one-sided slab
L_double = np.sqrt(4 * D * (S - O) / q0) * 1e6       # two-sided slab
R_sphere = np.sqrt(6 * D * (S - O) / q0) * 1e6
pd.Series({"R_sphere_um": R_sphere, "L_single_um": L_single, "L_double_um": L_double,
           "ratio_single": L_single / R_sphere, "ratio_double": L_double / R_sphere}).to_csv(
    os.path.join(OUT, "slab_analytic.csv"))
print("sphere R*=%.1f  slab L*=%.1f (single) %.1f (double)" % (R_sphere, L_single, L_double))
stamp("DONE")
