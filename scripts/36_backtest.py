import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""Step 36 — literature back-test of k_A; K_O2 n=200; regrowth with immunity."""
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import lognorm

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M

OUT = str(ROOT / "results/paper2")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.linewidth": 0.8})
T0 = time.time()
def stamp(m): print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)
rng = np.random.default_rng(1212)

# ---------------------------------------------------------------- A. planktonic time-kill (PMC105929, Table 1)
stamp("A backtest")
# log10 reduction at 3 h and 9 h, vancomycin 8x MIC
data = [("S. aureus ATCC 29213", 0.5, 1.2),
        ("S. aureus Colindale 1841", 1.2, 2.9),
        ("S. aureus 352-3028", 0.4, 2.7),
        ("S. aureus 344-1011", 0.5, 2.0),
        ("S. epidermidis ATCC 29886", 1.1, 3.3),
        ("S. epidermidis ATCC 29887", 0.9, 3.3),
        ("S. epidermidis 931-5028", 0.2, 2.2),
        ("S. epidermidis 928-6002", 0.7, 3.4)]
rows = []
for name, l3, l9 in data:
    k03 = 2.302585 * l3 / 3.0
    k39 = 2.302585 * (l9 - l3) / 6.0
    rows.append({"strain": name, "logred_3h": l3, "logred_9h": l9,
                 "k_0_3h": k03, "k_3_9h": k39})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "backtest_planktonic.csv"), index=False)
print(df.round(3).to_string(index=False))

for col in ["k_0_3h", "k_3_9h"]:
    x = df[col].values
    s, loc, scale = lognorm.fit(x, floc=0)
    p69 = lognorm.cdf(0.69, s, loc=0, scale=scale)
    print("%s: median %.2f  geomSD %.2f  95%% %.2f-%.2f  percentile(0.69)=%.2f"
          % (col, np.median(x), np.exp(s), lognorm.ppf(0.025, s, scale=scale),
             lognorm.ppf(0.975, s, scale=scale), p69))
    pd.Series({"col": col, "median": np.median(x), "geom_sd": np.exp(s),
               "p2.5": lognorm.ppf(0.025, s, scale=scale),
               "p97.5": lognorm.ppf(0.975, s, scale=scale),
               "pct_069": p69}).to_csv(os.path.join(OUT, "backtest_fit_%s.csv" % col), index=False)

# biofilm literature points / upper bounds
bio = pd.DataFrame([
    {"study": "JAC 2009 low-biofilm", "k": 0.29, "type": "point"},
    {"study": "JAC 2009 high-biofilm", "k": 0.12, "type": "point"},
    {"study": "AAC 2010 VAN+/-RIF 72h", "k": 0.09, "type": "upper"},
    {"study": "AAC 2020 CF biofilm 24h", "k": 0.29, "type": "upper"},
    {"study": "Ceri 1999 MBEC>1024", "k": 0.48, "type": "upper"},
])
bio.to_csv(os.path.join(OUT, "backtest_biofilm.csv"), index=False)
print(bio.to_string(index=False))

# ---------------------------------------------------------------- B. K_O2 n=200
stamp("B K_O2 n200")
LO = {"mu_max": 0.4, "X": 5000.0, "Y_xO2": 0.6, "S_O2": 0.15, "k_rev": 0.02,
      "EC50_dorm": 50.0}
HI = {"mu_max": 1.6, "X": 20000.0, "Y_xO2": 1.0, "S_O2": 0.60, "k_rev": 0.20,
      "EC50_dorm": 500.0}
rows = []
for K in [0.02, 0.05, 0.20]:
    fails = 0
    N = 200
    for _ in range(N):
        d = {k: LO[k] + rng.random() * (HI[k] - LO[k]) for k in LO}
        d["k_A"] = 1.2; d["K_O2"] = K; d["A_bulk"] = 5.0
        d["O2_star"] = 0.02 * d["S_O2"]
        t, _ = M.simulate(50, d)
        fails += int(not np.isfinite(t))
    p = fails / N
    z = 1.96
    den = 1 + z * z / N
    centre = (p + z * z / (2 * N)) / den
    half = z * np.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / den
    rows.append({"K_O2": K, "n": N, "fail": fails, "p": p,
                 "ci_lo": max(0, centre - half), "ci_hi": min(1, centre + half)})
ko = pd.DataFrame(rows)
ko.to_csv(os.path.join(OUT, "KO2_n200.csv"), index=False)
print(ko.round(3).to_string(index=False))

# ---------------------------------------------------------------- C. regrowth with immunity
stamp("C regrowth immunity")
rows = []
for R in [30, 50, 100]:
    t99 = M.simulate(R, {"A_bulk": 5.0})[0]
    for kh in [0.0, 0.5]:
        r = M.simulate(R, {"A_bulk": 5.0, "k_H": kh, "t_max": t99 + 48,
                           "early_stop": False, "drug_off_at": t99, "return_final": True})
        rows.append({"R_um": R, "k_H": kh, "stop_h": t99, "final_fraction": r[2]})
rg = pd.DataFrame(rows)
rg.to_csv(os.path.join(OUT, "regrowth_immunity.csv"), index=False)
print(rg.round(3).to_string(index=False))

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=(5.0, 3.0))
x = np.linspace(0.02, 3.0, 400)
s, loc, scale = lognorm.fit(df.k_3_9h.values, floc=0)
ax.plot(x, lognorm.pdf(x, s, scale=scale), color="tab:blue", label="planktonic fit (3-9 h)")
ax.hist(df.k_3_9h, bins=np.linspace(0.05, 1.2, 13), density=True, color="tab:blue", alpha=0.25)
ax.axvline(0.69, color="k", ls="--", lw=1.2, label="threshold k_A = 0.69")
ax.axvspan(0.12, 0.48, color="tab:red", alpha=0.12, label="biofilm net kill range")
ax.axvspan(0.48, 2.4, color="grey", alpha=0.10, label="model prior")
ax.set_xlabel("k_A (h^-1)"); ax.set_ylabel("density")
ax.legend(fontsize=6, frameon=False)
ax.set_title("Literature back-test of the kinetic threshold", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_backtest.png"), dpi=300); plt.close()
stamp("DONE")
