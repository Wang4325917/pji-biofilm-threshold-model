# A killing-to-growth threshold for staphylococcal aggregates in bone

Code for the manuscript *"Standard vancomycin sits at the edge of a killing-to-growth
threshold in bone: a mechanistic model of biofilm persistence in periprosthetic joint
infection"* (Kang X).

The model is a spherically symmetric reaction-diffusion biofilm with quasi-steady oxygen,
glucose and free vancomycin, explicit active and dormant biomass, growth-dependent killing
and logistic growth. The repository reproduces every number, table and figure in the paper.

## Model in brief

For radius `R` and `N` finite volumes:

- Oxygen, glucose and vancomycin are solved as quasi-steady diffusion-reaction problems with
  a Dirichlet boundary at the aggregate surface; vancomycin additionally binds saturably to
  matrix (`k_bind`).
- Active biomass grows with `mu = mu_max * S/(S+K_S) * O2/(O2+K_O2)` and a logistic cap `X`.
- Oxygen below 2% of the boundary value drives active cells into a dormant state
  (`k_dorm = 0.5 /h`, reversion `k_rev = 0.05 /h`, decay `k_decay = 0.01 /h`).
- Killing is growth-dependent: the active-pathway fraction is `gmu = mu/(mu+0.1)`, with
  `EC50 = 1 mg/L` for active and `100 mg/L` for dormant cells.
- The biomass step uses an exact 2x2 matrix exponential. Production settings: `dt = 0.03125 h`,
  `N = 80`.

Two thresholds are derived:

- geometric: `R* = sqrt(6 * D_O2 * (S_O2 - O2*) * Y / (mu_max * X))`
- kinetic: `kill_eff / mu_shell = 1` (failure) and `2` (rapid clearance), where
  `mu_shell = mu_max * S_O2 / (S_O2 + K_O2)`.

## Data

Only one external dataset is used: **GSE166522** (mouse implant-associated osteomyelitis,
day 3 vs day 14), for the directional validation in step 16. All other analyses are
simulation-based. Place the series matrix under `data/gse166522/` or set `PJI_DATA_DIR`.

## Environment

Python 3.12; numpy, pandas, scipy, matplotlib, SALib (Sobol), python-docx (optional).

```
python -m venv .venv
. .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On machines with multithreaded BLAS, set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and
`MKL_NUM_THREADS=1`; the many small linear solves are much faster single-threaded.

## Layout

```
scripts/
  config.py          # ROOT and DATA_DIR
  model_core.py      # the model (single source of truth for all analyses)
  09-10              # analytic R* and its robustness
  15-25b             # first Sobol rounds, lactate module, time-step correction, failure maps
  26-37              # bone-oxygen rebase, free-drug main model, copula, back-test, window
results/paper2/      # derived CSV tables (all figures are built from these)
figures/             # final Figures 1-5 and Figure S1
```

## Reproducing the manuscript

Scripts are numbered in the order the analyses were performed. Later numbers supersede
earlier ones where they overlap; the table below says which script produces each final result.

| Manuscript result | Script(s) |
|---|---|
| Baseline t99, convergence | 23, 26 |
| R* prediction band, oxygen sensitivity (Fig. 1, Table 2) | 26 |
| Phase diagram (Fig. 2) | 26, 31 |
| Kinetic boundaries and phase diagram | 31, 37 |
| Failure versus kill/growth ratio (Fig. 3) | 25b, 26 |
| Scenarios S0-S4 (Table 4) | 26, 28 |
| Dose response, intermittent PK | 28, 31 |
| Regrowth after stopping (Fig. 4) | 31, 36 |
| Treatment window (Fig. 5, Table 3) | 37 |
| K_O2 sensitivity, n = 200 | 29, 36 |
| Sobol indices (11 parameters) | 33 (free drug); 24 (fine-dt residual) |
| Gaussian copula | 34 |
| Partial correlation, logistic model | 32, 35 |
| Dimensionless (Da_k, phi) map | 31 |
| External oxygen transfer | 31 |
| Literature back-test (Fig. S1) | 36, 37 |
| GSE166522 directional check | 16 |

A minimal end-to-end run for the main text is:

```bash
python scripts/26_paper2_boneO2.py
python scripts/28_round4.py
python scripts/29_KO2_sobol_mc.py
python scripts/31_round6.py
python scripts/33_sobol_free.py
python scripts/34_copula3.py
python scripts/35_round8.py
python scripts/36_backtest.py
python scripts/37_round9.py
```

Runtime is dominated by Sobol and Monte Carlo steps (tens of minutes each on a laptop CPU);
the deterministic scans in 26-28 take a few minutes.

## Parameters

Defaults live in `model_core.BASE` and are listed in Table 1 of the manuscript. The most
influential are `k_A` (0.48-2.4 /h), `mu_max` (0.4-1.6 /h), `K_O2` (0.02-0.20 g/m3) and
`S_O2` (0.15-0.60 g/m3, i.e. 2.5-10% of air saturation).

## Caveats

- The model is single-species and spherical; a slab geometry is provided only as an analytic
  comparison.
- Rifampicin, debridement, local delivery and immune killing are scenario assumptions, not
  calibrated clinical interventions.
- The literature back-test uses one planktonic time-kill dataset and biofilm rates that are
  mostly upper bounds.

## Citation and licence

Please cite the manuscript (citation to be added on publication). No licence has been applied
yet; add one (e.g. MIT) before publishing if you wish to permit reuse.
