import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""Step 37 — round 9: MLE median, model net rates vs literature, A-kA boundary,
treatment-window map."""
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

sys.path.insert(0, str(ROOT / "scripts"))
import model_core as M

OUT = str(ROOT / "results/paper2")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.linewidth": 0.8})
T0 = time.time()
def stamp(m): print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)

# ---------------------------------------------------------------- A. correct MLE stats
stamp("A MLE")
k = np.array([0.269, 0.652, 0.883, 0.576, 0.844, 0.921, 0.768, 1.036])
lnk = np.log(k)
mle_med = float(np.exp(lnk.mean()))
s = float(lnk.std(ddof=1))
pd.Series({"sample_median": float(np.median(k)), "mle_median": mle_med,
           "geom_sd": float(np.exp(s)),
           "p2.5": float(np.exp(lnk.mean() - 1.96 * s)),
           "p97.5": float(np.exp(lnk.mean() + 1.96 * s)),
           "z_069": float((np.log(0.69) - lnk.mean()) / s)}).to_csv(
    os.path.join(OUT, "backtest_mle.csv"))
print("sample median %.3f  MLE median %.3f  95%% %.3f-%.3f"
      % (np.median(k), mle_med, np.exp(lnk.mean() - 1.96 * s), np.exp(lnk.mean() + 1.96 * s)))

# ---------------------------------------------------------------- B. model net rates
stamp("B net rates")
rows = []
for R in [30, 50, 100]:
    t99 = M.simulate(R, {"A_bulk": 5.0})[0]
    rows.append({"R_um": R, "t99": t99, "net_rate_per_h": 2.302585 * 2 / t99})
net = pd.DataFrame(rows)
net.to_csv(os.path.join(OUT, "model_net_rates.csv"), index=False)
print(net.round(3).to_string(index=False))

# ---------------------------------------------------------------- C. boundary vs A
stamp("C boundary")
gmu = 0.827
rows = []
for A in [1.0, 1.5, 2.5, 5.0, 10.0, 50.0, 1500.0]:
    kill_frac = gmu * A / (A + 1.0) + (1 - gmu) * A / (A + 100.0)
    rows.append({"A_free": A, "kill_frac": kill_frac, "kA_boundary": 0.48 / kill_frac,
                 "kA_fast": 2 * 0.48 / kill_frac})
bd = pd.DataFrame(rows)
bd.to_csv(os.path.join(OUT, "boundary_vs_A.csv"), index=False)
print(bd.round(3).to_string(index=False))

# ---------------------------------------------------------------- D. treatment window map
stamp("D window")
AG = [1.0, 2.5, 5.0, 10.0, 50.0, 150.0, 1500.0]
KG = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6, 2.4, 4.0, 6.0]
rows = []
for A in AG:
    for ka in KG:
        t, _ = M.simulate(50, {"A_bulk": A, "k_A": ka, "endpoint": 0.001})
        rows.append({"A_free": A, "k_A": ka,
                     "t999": t if np.isfinite(t) else 1100.0})
win = pd.DataFrame(rows)
win.to_csv(os.path.join(OUT, "treatment_window.csv"), index=False)

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=(5.2, 3.5))
Z = win.pivot(index="A_free", columns="k_A", values="t999")
cmap = plt.cm.viridis.copy(); cmap.set_over("darkred")
norm = BoundaryNorm([0, 24, 72, 168, 336, 504, 1008, 1100], 256)
pc = ax.pcolormesh(Z.columns.values, Z.index.values, Z.values, cmap=cmap, norm=norm,
                   shading="nearest")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("k_A (1/h)"); ax.set_ylabel("free vancomycin A (mg/L)")
# boundary curves
kk = np.linspace(0.2, 6, 200)
for lab, mult, ls in [("kill_eff = mu_shell", 1, "--"), ("kill_eff = 2 mu_shell", 2, ":")]:
    aa = []
    for kx in kk:
        target = mult * 0.48 / kx
        # solve kill_frac(A)=target numerically
        Afit = np.nan
        for A in np.logspace(0, 3.3, 400):
            kf = gmu * A / (A + 1.0) + (1 - gmu) * A / (A + 100.0)
            if kf <= target:
                Afit = A; break
        aa.append(Afit)
    ax.plot(kk, aa, "w" + ls, lw=1.2, label=lab)
pts = [("standard 5", 1.2, 5.0), ("low bone 1.5", 1.2, 1.5),
       ("local 1500", 1.2, 1500.0), ("rifampicin x3", 3.6, 5.0),
       ("local+rifampicin", 6.0, 1500.0)]
for lab, kx, A in pts:
    ax.plot(kx, A, "o", ms=5, mfc="none", mec="w", mew=1.2)
    ax.annotate(lab, (kx, A), textcoords="offset points", xytext=(4, 4),
                color="w", fontsize=5.5)
ax.set_ylim(0.9, 2000)
ax.legend(fontsize=6, frameon=False, loc="lower left")
plt.colorbar(pc, ax=ax, label="t99.9 (h); 1100 = not reached")
ax.set_title("Treatment window at R = 50 um (free drug, bone O2)", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_treatment_window.png"), dpi=300); plt.close()
stamp("DONE")
