import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
#!/usr/bin/env python
"""
Step 10 — Robustness of R* (reviewer round 4).

(1) Global sensitivity of the hypoxic-core radius over q_O2 (mu_max), biomass
    density X and the dormancy O2 threshold, by Latin hypercube (n=2000).
(2) Immune killing on/off, to show R* is not an artefact of the immune term.

Analytic core radius:  R_core = sqrt(6 * D_O2 * (S_O2 - O2*) / q0),
with q0 = mu_max * X / Y_xO2  (zero-order O2 consumption, Stewart 2003).
"""
import os, json, sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT / "scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location("m", str(ROOT / "scripts/09_rstar_model.py"))

OUT = str(ROOT / "results/rstar_robust")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)

D_O2 = 1.5e-9 * 3600     # m2/h
S_O2 = 6.0               # g/m3
Y = 0.85

def rcore(mu, X, o2star):
    q0 = mu * X / Y
    return np.sqrt(6 * D_O2 * np.maximum(S_O2 - o2star, 1e-9) / q0) * 1e6  # um

def lhs(n, d, rng):
    u = np.empty((n, d))
    for j in range(d):
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return u

N = 2000
u = lhs(N, 3, rng)
mu = 0.4 + u[:, 0] * (1.6 - 0.4)          # 0.4 - 1.6 /h
X = 5000 + u[:, 1] * (20000 - 5000)       # 5,000 - 20,000 g/m3
o2s = (0.01 + u[:, 2] * (0.05 - 0.01)) * S_O2   # 1% - 5% of saturation

R = rcore(mu, X, o2s)
q = np.quantile(R, [0.05, 0.25, 0.5, 0.75, 0.95])
print("R_core distribution (um): p5=%.0f p25=%.0f median=%.0f p75=%.0f p95=%.0f" % tuple(q))
print("fraction of draws with R_core < 50 um: %.3f" % (R < 50).mean())
print("fraction of draws with R_core < 100 um: %.3f" % (R < 100).mean())

# partial rank correlation (sensitivity)
from scipy.stats import rankdata
Xm = np.column_stack([rankdata(mu), rankdata(X), rankdata(o2s), rankdata(R)])
prcc = [np.corrcoef(Xm[:, i], Xm[:, 3])[0, 1] for i in range(3)]
print("PRCC vs R*: mu=%.2f  X=%.2f  O2*=%.2f" % tuple(prcc))

pd.DataFrame({"mu_max": mu, "X": X, "O2_star": o2s, "R_core_um": R}).to_csv(
    os.path.join(OUT, "lhs_rcore.csv"), index=False)

# ---------------- immune on/off ----------------
# re-implement the ODE loop with an explicit immune killing term
P = dict(D_O2=1.5e-9*3600, D_S=1.7e-10*3600, D_A=1e-10*3600,
         S_O2=6.0, S_S=800.0, X=12000.0, mu_max=0.8, Y_xO2=0.85, Y_xs=0.5,
         K_O2=0.2, K_S=1.0, O2_star=0.12, O2_width=0.05,
         k_dorm=0.5, k_rev=0.05, k_decay=0.01, k_A=1.2,
         EC50=1.0, EC50_dorm=100.0, mu_ref=0.1, A_std=10.0, A_high=100.0,
         t_max=1008.0, dt=0.2, N=50)

def sim(R_um, A_bulk, k_H=0.0, p=P):
    R = R_um*1e-6; N=p["N"]
    rf = np.linspace(0, R, N+1); rc = 0.5*(rf[:-1]+rf[1:]); dr = R/N
    r2f = rf**2; vol = (rf[1:]**3 - rf[:-1]**3)/3
    A = np.zeros((N, N)); b = np.zeros(N)
    for i in range(N-1):
        v = vol[i]
        if i == 0:
            A[i, i] += -p["D_O2"]*r2f[1]/dr/v; A[i, i+1] += p["D_O2"]*r2f[1]/dr/v
        else:
            A[i, i-1] += p["D_O2"]*r2f[i]/dr/v
            A[i, i] += -p["D_O2"]*(r2f[i]+r2f[i+1])/dr/v
            A[i, i+1] += p["D_O2"]*r2f[i+1]/dr/v
    def solve(q, Cb, D):
        Aa = A*D/p["D_O2"]
        bb = b.copy(); bb[:N-1] = q[:N-1]
        bb[-1] = Cb; Aa[-1, :] = 0; Aa[-1, -1] = 1
        return np.clip(np.linalg.solve(Aa, bb), 0, None)
    B_a = np.full(N, p["X"]); B_d = np.zeros(N); t = 0.0
    while t < p["t_max"]:
        qO2 = p["mu_max"]*B_a/p["Y_xO2"] + 0.02*B_a
        O2 = solve(qO2, p["S_O2"], p["D_O2"])
        S = solve(p["mu_max"]*B_a/p["Y_xs"], p["S_S"], p["D_S"])
        Amat = solve(np.zeros(N), A_bulk, p["D_A"])
        mu = p["mu_max"]*(S/(S+p["K_S"]))*(O2/(O2+p["K_O2"]))
        dorm = p["k_dorm"]/(1+np.exp((O2-p["O2_star"])/p["O2_width"]))
        gmu = mu/(mu+p["mu_ref"])
        kill = p["k_A"]*(gmu*Amat/(Amat+p["EC50"]) + (1-gmu)*Amat/(Amat+p["EC50_dorm"]))
        kill_H = k_H*(O2/(O2+0.2))          # immune cells inactive in hypoxia
        B_a = np.clip(B_a + p["dt"]*(mu*B_a - dorm*B_a + p["k_rev"]*B_d - kill*B_a - kill_H*B_a), 0, None)
        B_d = np.clip(B_d + p["dt"]*(dorm*B_a - p["k_rev"]*B_d - p["k_decay"]*B_d), 0, None)
        t += p["dt"]
        tot = float((B_a+B_d).sum()*vol.sum())
        if t == p["dt"]:
            b0 = tot
        if tot < 0.01*b0:
            return t
    return np.nan

rows = []
for kH in [0.0, 0.5]:
    for Rt in [75, 125, 150, 200]:
        ts = sim(Rt, P["A_std"], kH); th = sim(Rt, P["A_high"], kH)
        rows.append({"k_immune": kH, "R_um": Rt, "t99_std": ts, "t99_high": th,
                     "dose_benefit": (ts/th) if ts and th and not np.isnan(ts) and not np.isnan(th) else np.nan})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "immune_onoff.csv"), index=False)
print("\n=== immune on/off ===")
print(df.to_string(index=False))

json.dump({"rcore_p5": float(q[0]), "rcore_median": float(q[2]), "rcore_p95": float(q[4]),
           "frac_below_50um": float((R < 50).mean()),
           "prcc": {"mu_max": float(prcc[0]), "X": float(prcc[1]), "O2_star": float(prcc[2])}},
          open(os.path.join(OUT, "summary.json"), "w"), indent=2)
print("\nDONE ->", OUT)
