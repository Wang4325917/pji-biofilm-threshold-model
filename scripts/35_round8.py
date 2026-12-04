import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""Step 35 — round 8: correct AUC24=120 PK, phi(kill_eff), copula both signs,
logistic bootstrap/AUC, S2 core fraction, endpoint O2, absolute cells."""
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, rankdata
from scipy.optimize import minimize

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M

OUT = str(ROOT / "results/paper2")
T0 = time.time()
def stamp(m): print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)
rng = np.random.default_rng(1111)
AF = 5.0

# ---------------------------------------------------------------- A. correct AUC24=120
stamp("A AUC24")
rows = []
for ratio in [0.5, 0.25, 0.10]:
    ke = np.log(1 / ratio) / 12.0
    cmax = 60.0 * ke / (1 - ratio)      # AUC12 = 60 -> AUC24 = 120
    cmin = cmax * ratio
    auc24 = 2 * (cmax - cmin) / ke
    for R in [30, 50, 100]:
        t, _ = M.simulate(R, {"A_bulk": AF, "pk_interval": 12,
                              "pk_peak": cmax, "pk_trough": cmin})
        rows.append({"ratio": ratio, "Cmax": cmax, "Cmin": cmin, "AUC24": auc24,
                     "R_um": R, "t99": t})
pk = pd.DataFrame(rows)
pk.to_csv(os.path.join(OUT, "pk_auc24_120.csv"), index=False)
print(pk.round(2).to_string(index=False))
print("constant 5:", {R: M.simulate(R, {"A_bulk": AF})[0] for R in [30, 50, 100]})

# ---------------------------------------------------------------- B. phi(kill_eff)
stamp("B phi")
rows = []
for R in [10, 20, 30, 50, 75, 100, 150, 300, 500, 1000]:
    for ka in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6, 2.4]:
        t, _ = M.simulate(R, {"k_A": ka, "A_bulk": AF})
        kill = 0.70 * ka
        mu_s = 0.48
        Dak = kill / mu_s
        phi = R * 1e-6 * np.sqrt((kill / 3600) / 1e-10)
        rows.append({"R_um": R, "k_A": ka, "Da_k": Dak, "phi_kill": phi,
                     "t99": t if np.isfinite(t) else 1100.0})
dim = pd.DataFrame(rows)
dim.to_csv(os.path.join(OUT, "dak_phi_kill.csv"), index=False)

# ---------------------------------------------------------------- C. copula both signs
stamp("C copula analytic")
rows = []
n = 200000
for rho in [-0.7, -0.5, -0.3, 0.0, 0.3, 0.5, 0.7]:
    z1 = rng.standard_normal(n)
    z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    kA = 0.48 + norm.cdf(z1) * (2.4 - 0.48)
    mu = 0.4 + norm.cdf(z2) * 1.2
    ms = mu * 0.6
    ratio = 0.70 * kA / ms
    rows.append({"rho": rho, "median_ratio": float(np.median(ratio)),
                 "P_ratio_lt1": float(np.mean(ratio < 1))})
cop = pd.DataFrame(rows)
cop.to_csv(os.path.join(OUT, "copula_both_signs.csv"), index=False)
print(cop.round(3).to_string(index=False))

# ---------------------------------------------------------------- D. logistic bootstrap/AUC
stamp("D logistic")
d = pd.read_csv(os.path.join(OUT, "logistic_data.csv"))
cols = ["k_A", "K_O2", "mu_max", "S_O2", "X"]
Xs = d[cols].values
Xs = (Xs - Xs.mean(0)) / Xs.std(0)
y = d.fail.values


def fit(Xs, y, lam=2.0):
    def nll(b):
        p = 1 / (1 + np.exp(-(b[0] + Xs @ b[1:])))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + lam * np.sum(b[1:] ** 2)
    return minimize(nll, np.zeros(Xs.shape[1] + 1), method="BFGS").x


b0 = fit(Xs, y)


def auc(y, score):
    pos = score[y == 1]; neg = score[y == 0]
    return np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]) if len(pos) and len(neg) else np.nan


score = Xs @ b0[1:] + b0[0]
auc0 = auc(y, score)
boots = []
for _ in range(1000):
    idx = rng.integers(0, len(d), len(d))
    if len(np.unique(y[idx])) < 2:
        continue
    boots.append(fit(Xs[idx], y[idx]))
boots = np.array(boots)
rows = []
for j, c in enumerate(cols):
    rows.append({"var": c, "coef": b0[j + 1],
                 "ci_lo": np.percentile(boots[:, j + 1], 2.5),
                 "ci_hi": np.percentile(boots[:, j + 1], 97.5)})
lg = pd.DataFrame(rows)
lg.to_csv(os.path.join(OUT, "logistic_boot.csv"), index=False)
print(lg.round(2).to_string(index=False), "AUC=%.3f" % auc0)

# ---------------------------------------------------------------- E. S2 core + endpoint O2
stamp("E core")
rows = []
for R in [30, 50, 100]:
    for sc in [1.0, 2.0]:
        S = 0.30 * sc
        rc, rf, dr, r2f, vol = M._geom(R * 1e-6, M.BASE["N"])
        N = M.BASE["N"]
        A = np.zeros((N, N))
        D = M.BASE["D_O2"]
        for i in range(N - 1):
            v = vol[i]
            if i == 0:
                A[i, i] += -D * r2f[1] / dr / v; A[i, i + 1] += D * r2f[1] / dr / v
            else:
                A[i, i - 1] += D * r2f[i] / dr / v
                A[i, i] += -D * (r2f[i] + r2f[i + 1]) / dr / v
                A[i, i + 1] += D * r2f[i + 1] / dr / v
        B = np.full(N, M.BASE["X"])
        O2 = M._steady(S, M.BASE["mu_max"] * B / M.BASE["Y_xO2"] + 0.02 * B,
                       D, D, A, vol, N)
        core = B[O2 < 0.02 * S].sum() * vol[O2 < 0.02 * S].sum() / (B.sum() * vol.sum())
        rows.append({"R_um": R, "o2_scale": sc, "core_frac": float(core)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "core_by_S2.csv"), index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(4.8, 3.3))
sc = ax.scatter(dim.phi_kill, dim.Da_k, c=np.log10(dim.t99), s=26, cmap="viridis")
ax.set_xscale("log"); ax.set_yscale("log")
ax.axvline(1.0, color="w", ls="--", lw=1); ax.axhline(1.0, color="w", ls="--", lw=1)
ax.set_xlabel("phi = R sqrt(kill_eff/D_A)")
ax.set_ylabel("Da_k = kill_eff / mu_shell")
plt.colorbar(sc, ax=ax, label="log10 t99 (h)")
ax.set_title("Dimensionless clearance map (phi uses kill_eff)", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_dak_phi.png"), dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.plot(cop.rho, cop.P_ratio_lt1 * 100, "o-", ms=4)
ax.set_xlabel("correlation rho between k_A and mu_max")
ax.set_ylabel("P(kill_eff/mu_shell < 1), %")
ax.set_title("Copula sensitivity: both signs", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_copula.png"), dpi=300); plt.close()
stamp("DONE")
