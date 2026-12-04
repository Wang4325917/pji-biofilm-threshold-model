import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""
Step 16 — Directional calibration against GSE166522 (mouse IAOM, day 3 vs day 14).

The model predicts that the early phase is inflammation-dominated and the chronic
phase shifts toward hypoxia / metabolic and bone-resorption programs. This is a
direction-only check, not a fit.
"""
import os
import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

SRC = str(ROOT / "data/gse166522")
OUT = str(ROOT / "results/paper2")
os.makedirs(OUT, exist_ok=True)

files = sorted(glob.glob(os.path.join(SRC, "*.xlsx")))
print("files:", len(files))

cols = {}
for f in files:
    name = os.path.basename(f).replace(".xlsx", "")
    # GSMxxxx_<label>.xlsx  -> label (Ctrl1_3D / IAOM2_14D)
    label = name.split("_", 1)[1]
    d = pd.read_excel(f)
    fpkm_col = [c for c in d.columns if str(c).lower().endswith("_fpkm")][0]
    d = d[["gene_name", fpkm_col]].rename(columns={fpkm_col: "fpkm"})
    d = d.drop_duplicates("gene_name").set_index("gene_name")["fpkm"]
    cols[label] = d
mat = pd.DataFrame(cols)
print("matrix:", mat.shape)
mat.to_csv(os.path.join(OUT, "gse166522_fpkm.csv"))

def group(day):
    return [c for c in mat.columns if c.endswith(day) and c.startswith("IAOM")]

g3, g14 = group("3D"), group("14D")
print("day3:", g3, "\nday14:", g14)

lfc = np.log2((mat[g14].mean(1) + 1) / (mat[g3].mean(1) + 1))

PROG = {
    "early inflammation": ["S100a8", "S100a9", "Il1b", "Cxcl1", "Cxcl2", "Mpo", "Elane", "Ngp", "Lcn2"],
    "hypoxia / glycolysis": ["Hif1a", "Vegfa", "Ldha", "Slc2a1", "Pdk1", "Hk2", "Bnip3", "Pgk1"],
    "bone resorption": ["Acp5", "Ctsk", "Mmp9", "Nfatc1", "Tnfrsf11a"],
}
rows = []
for name, genes in PROG.items():
    present = [g for g in genes if g in lfc.index]
    vals = lfc.loc[present].values
    p = mannwhitneyu(vals, lfc.values, alternative="two-sided").pvalue
    rows.append({"program": name, "n_genes": len(present),
                 "mean_log2FC_14D_vs_3D": float(np.mean(vals)),
                 "genes": "; ".join(f"{g}:{v:+.2f}" for g, v in zip(present, vals)),
                 "p_vs_all_genes": float(p)})
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "validation_programs.csv"), index=False)
print("\n=== direction check (log2FC day14 vs day3) ===")
print(res.round(3).to_string(index=False))

# figure
fig, ax = plt.subplots(figsize=(4.2, 2.4))
colors = ["#2471a3" if v < 0 else "#b03a2e" for v in res.mean_log2FC_14D_vs_3D]
ax.barh(res.program, res.mean_log2FC_14D_vs_3D, color=colors, height=0.55)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Mean log2 fold change (day 14 vs day 3, infected femurs)")
ax.set_title("Directional calibration (GSE166522)", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "validation_gse166522.png"), dpi=300); plt.close()

print("\nDONE ->", OUT)
