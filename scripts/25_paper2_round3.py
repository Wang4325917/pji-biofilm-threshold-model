import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""
Step 25 — Paper 2 round-3 expert increments.

A. Failure decomposition: k_A x k_rev -> fraction not cleared at 6 weeks.
B. Joint propagation of R* and t99 from the same parameter draws (decoupling).
C. Literature-anchored k_A = 0.5 h-1: scenarios, dose, negative control.
D. PK/PD mapping table for the dose scan.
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

# ---------------------------------------------------------------- A. failure map
stamp("A failure map")
KA = [0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 1.8, 2.4]
KR = [0.02, 0.03, 0.05, 0.08, 0.12, 0.20]
ND = 5
rng = np.random.default_rng(101)
other = {"mu_max": (0.4, 1.6), "X": (5000.0, 20000.0), "Y_xO2": (0.6, 1.0),
         "S_O2": (4.0, 8.0), "O2_star": (0.06, 0.30), "EC50_dorm": (50.0, 500.0)}
rows = []
for R in [50, 150, 300]:
    for ka in KA:
        for kr in KR:
            fails = 0
            for _ in range(ND):
                d = {"k_A": ka, "k_rev": kr}
                d.update({k: lo + rng.random() * (hi - lo) for k, (lo, hi) in other.items()})
                t, _ = M.simulate(R, d)
                fails += int(not np.isfinite(t))
            rows.append({"R_um": R, "k_A": ka, "k_rev": kr, "frac_not_cleared": fails / ND})
    stamp("  R=%d done" % R)
fm = pd.DataFrame(rows)
fm.to_csv(os.path.join(OUT, "failure_map.csv"), index=False)

# ---------------------------------------------------------------- B. joint R*-t99
stamp("B joint propagation")
PRI = {"D_O2": (1e-9 * 3600, 2e-9 * 3600), "mu_max": (0.4, 1.6), "X": (5000.0, 20000.0),
       "Y_xO2": (0.6, 1.0), "S_O2": (4.0, 8.0), "O2_star": (0.06, 0.30),
       "k_A": (0.3, 2.4), "k_rev": (0.02, 0.20), "EC50_dorm": (50.0, 500.0)}
NG = 300
rows = []
for i in range(NG):
    d = {k: lo + rng.random() * (hi - lo) for k, (lo, hi) in PRI.items()}
    rs = M.r_core_um(d)
    t, _ = M.simulate(150.0, d)
    rows.append({"R_star_um": rs, "t99_h": t if np.isfinite(t) else np.nan,
                 "cleared": bool(np.isfinite(t)), **{k: d[k] for k in d}})
joint = pd.DataFrame(rows)
joint.to_csv(os.path.join(OUT, "joint_Rstar_t99.csv"), index=False)
ok = joint.dropna(subset=["t99_h"])
rho, p = spearmanr(ok.R_star_um, ok.t99_h)
print("joint: n=%d cleared=%d  Spearman rho=%.3f p=%.3g" % (len(joint), len(ok), rho, p))

# ---------------------------------------------------------------- C. k_A = 0.5
stamp("C k_A=0.5")
SCEN = {"S0": dict(A_bulk=10.0), "S1": dict(A_bulk=100.0),
        "S2": dict(A_bulk=10.0, o2_scale=2.0), "S3": dict(A_bulk=10.0, k_H=0.5),
        "S4": dict(A_bulk=10.0, o2_scale=2.0, k_H=0.5)}
rows = []
for nm, p in SCEN.items():
    for R in [50, 100, 150, 200, 300]:
        t, _ = M.simulate(R, dict(p, k_A=0.5))
        rows.append({"scenario": nm, "R_um": R, "t99": t})
sc05 = pd.DataFrame(rows)
sc05.to_csv(os.path.join(OUT, "scenarios_kA05.csv"), index=False)
print(sc05.pivot(index="R_um", columns="scenario", values="t99").round(1).to_string())

rows = []
for A in [10, 30, 100, 300, 1000, 3000]:
    for R in [150, 300]:
        t, _ = M.simulate(R, {"A_bulk": A, "k_A": 0.5})
        rows.append({"A_bulk_mg_L": A, "R_um": R, "t99": t})
d05 = pd.DataFrame(rows)
d05.to_csv(os.path.join(OUT, "dose_kA05.csv"), index=False)
print(d05.pivot(index="A_bulk_mg_L", columns="R_um", values="t99").round(1).to_string())

rows = []
for R in [50, 150, 300]:
    t, _ = M.simulate(R, {"k_A": 0.5, "k_dorm": 0.0})
    rows.append({"R_um": R, "t99_no_dormancy": t})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "negative_control_kA05.csv"), index=False)

# ---------------------------------------------------------------- D. PK/PD table
rows = []
for A in [10, 30, 100, 300, 1000, 3000]:
    t150, _ = M.simulate(150.0, {"A_bulk": A})
    rows.append({"A_bulk_mg_L": A, "xMIC": A / M.BASE["EC50"], "AUC24_MIC_if_trough": A * 24,
                 "t99_R150": t150})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "pkpd_mapping.csv"), index=False)

# ---------------------------------------------------------------- figures
fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9))
for ax, R in zip(axes, [50, 150, 300]):
    g = fm[fm.R_um == R].pivot(index="k_rev", columns="k_A", values="frac_not_cleared")
    im = ax.imshow(g.values, aspect="auto", origin="lower", cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(len(KA))); ax.set_xticklabels(["%g" % k for k in KA], fontsize=6)
    ax.set_yticks(range(len(KR))); ax.set_yticklabels(["%g" % k for k in KR], fontsize=6)
    ax.set_xlabel("k_A (1/h)"); ax.set_ylabel("k_rev (1/h)")
    ax.set_title("R = %d um" % R, fontsize=8)
fig.suptitle("Fraction of parameter sets not cleared at 6 weeks", fontsize=8)
fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
plt.savefig(os.path.join(OUT, "fig_failure_map.png"), dpi=300, bbox_inches="tight"); plt.close()

fig, ax = plt.subplots(figsize=(4.4, 3.0))
ax.scatter(ok.R_star_um, ok.t99_h, s=6, alpha=0.45, color="tab:blue", label="cleared")
ax.set_xlabel("Predicted R* (um)"); ax.set_ylabel("t99 at R = 150 um (h)")
ax.set_title("Joint propagation: Spearman rho = %.2f" % rho, fontsize=8)
ax.legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_joint_Rstar_t99.png"), dpi=300); plt.close()

# 2D scan with literature EC50 band
g2 = pd.read_csv(os.path.join(OUT, "scan_DA_EC50dorm.csv"))
fig, ax = plt.subplots(figsize=(4.6, 3.0))
g = g2[g2.R_um == 150].pivot(index="EC50_dorm", columns="D_A_m2_s", values="t99")
DA = g.columns.values; EC = g.index.values
im = ax.imshow(g.values, aspect="auto", origin="lower", cmap="viridis",
               extent=[np.log10(DA[0]), np.log10(DA[-1]), -0.5, len(EC) - 0.5])
ax.set_yticks(range(len(EC))); ax.set_yticklabels(["%g" % e for e in EC])
ax.set_xticks(np.log10(DA)); ax.set_xticklabels(["1e-11", "", "5e-11", "1e-10", "", "5e-10", "1e-9"], fontsize=6)
ax.axvspan(np.log10(1e-10), np.log10(1e-9), color="w", alpha=0.15)
# literature biofilm MBC band: 250-600x planktonic MIC (Jefferson 2005)
lo, hi = np.searchsorted(EC, 250), np.searchsorted(EC, 600)
ax.axhspan(lo - 0.5, hi - 0.5, facecolor="none", edgecolor="w", lw=1.2, ls="--")
ax.text(np.log10(1e-9) - 0.05, (lo + hi) / 2 - 0.5, "reported biofilm\nMBC range", color="w",
        fontsize=6, ha="right", va="center")
ax.set_xlabel("D_A (m2/s)"); ax.set_ylabel("EC50_dorm (g/m3)")
ax.set_title("R = 150 um; white band = measured D_A", fontsize=8)
plt.colorbar(im, ax=ax, label="t99 (h)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_2d_DA_EC50_annot.png"), dpi=300); plt.close()

stamp("DONE")
