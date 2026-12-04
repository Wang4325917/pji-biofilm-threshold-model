import os  # noqa: F401
from config import ROOT, DATA_DIR  # noqa: F401
"""
model_core.py — shared spherical biofilm model for Paper 2.

Quasi-steady O2 / glucose / vancomycin; explicit biomass, dormancy and kill.
Parameters from the D9 corpus (see D9_参数表_原文提取_v2.md).
"""
import numpy as np

BASE = dict(
    D_O2=1.5e-9 * 3600,      # m2/h  (Stewart 2003)
    D_S=1.7e-10 * 3600,      # m2/h  (glucose in biofilm)
    D_A=1e-10 * 3600,        # m2/h  (vancomycin; Jefferson 2005 / Singh 2010)
    S_O2=0.30,               # g/m3  = 5% of air saturation (infected bone pO2 ~8-21 mmHg)
    S_S=800.0,               # g/m3
    X=12000.0,               # g/m3
    mu_max=0.8,              # /h
    Y_xO2=0.85,              # g/g
    Y_xs=0.5,                # g/g
    K_O2=0.2,                # g/m3
    K_S=1.0,                 # g/m3
    O2_star=0.006,           # g/m3 (2% of 0.30 saturation; Jiang 1996)
    O2_width=0.05,           # g/m3
    k_dorm=0.5,              # /h
    k_rev=0.05,              # /h
    k_decay=0.01,            # /h
    k_A=1.2,                 # /h
    EC50=1.0,                # g/m3 (MIC; Ceri 1999)
    EC50_dorm=100.0,         # g/m3 (dormant cells)
    mu_ref=0.1,              # /h
    A_bulk=10.0,             # g/m3 = 10 mg/L
    k_H=0.0,                 # immune killing (/h); off by default
    o2_scale=1.0,            # multiplier on S_O2 (hyperbaric oxygen scenario)
    t_max=1008.0,            # h (6 weeks)
    dt=0.03125,              # h (temporal convergence: <2% vs dt/2)
    N=80,                   # spatial convergence: N=80 -> 160 changes t99 by 1.5%
    early_stop=True,
    logistic=True,          # cap growth at the carrying capacity X
    # --- antibiotic binding (reaction-diffusion) ---
    k_bind=0.0,             # g drug per g biomass per h; 0 = pure diffusion
    K_A=1.0,                # g/m3 half-saturation for binding
    # --- lactate / immune-inactivation module (off by default) ---
    lactate_on=False,
    D_L=1.7e-10 * 3600,     # m2/h
    y_L=1.8,                # g lactate per g biomass grown
    c_L=0.0,                # /h lactate clearance
    L50=100.0,              # g/m3 lactate at half-maximal immune suppression
    buffer_L=False,         # lactate buffering scenario
    L_host=0.0,             # g/m3 host-derived (immune-cell) lactate background
    a_every=64,             # recompute antibiotic profile every N steps (~2 h)
    a_iter=60,              # damped fixed-point iterations
    count_active_only=False,  # t99 on active biomass only (exclude dormant)
    endpoint=0.01,          # clearance endpoint as fraction of initial biomass
    # --- intermittent PK ---
    pk_interval=0.0,        # h; 0 = constant concentration
    pk_peak=0.0,            # mg/L at start of each interval
    pk_trough=0.0,          # mg/L at end of each interval
    drug_off_at=None,       # h; after this time antibiotic is withdrawn
    return_final=False,     # also return final biomass fraction
    # --- external mass transfer (tissue side) ---
    k_ext=None,             # m/h; None = Dirichlet at S_O2
    exact_step=True,        # exact 2x2 matrix-exponential update of (B_a, B_d)
    snapshot_at=None,       # if set, return fields at the first t >= snapshot_at
)


def _geom(R, N):
    rf = np.linspace(0, R, N + 1)
    rc = 0.5 * (rf[:-1] + rf[1:])
    dr = R / N
    r2f = rf ** 2
    vol = (rf[1:] ** 3 - rf[:-1] ** 3) / 3.0
    return rc, rf, dr, r2f, vol


def _steady(C_bulk, q, D, D_ref, A_mat, vol, N):
    """solve D*laplacian(C) = q ; A_mat built with D_ref."""
    Aa = A_mat * (D / D_ref)
    b = np.empty(N)
    b[:N - 1] = q[:N - 1]
    b[-1] = C_bulk
    Aa[-1, :] = 0.0
    Aa[-1, -1] = 1.0
    return np.clip(np.linalg.solve(Aa, b), 0.0, None)


def simulate(R_um, p=None, return_hist=False):
    """Return (t99_h or nan, residual_fraction).

    With snapshot_at set, returns (t99, residual, fields_dict) where fields are
    captured at the first step with t >= snapshot_at.
    """
    q = dict(BASE)
    if p:
        q.update(p)
    R = R_um * 1e-6
    N = q["N"]
    rc, rf, dr, r2f, vol = _geom(R, N)

    # geometry matrix built with D_ref = D_O2
    A = np.zeros((N, N))
    for i in range(N - 1):
        v = vol[i]
        if i == 0:
            A[i, i] += -q["D_O2"] * r2f[1] / dr / v
            A[i, i + 1] += q["D_O2"] * r2f[1] / dr / v
        else:
            A[i, i - 1] += q["D_O2"] * r2f[i] / dr / v
            A[i, i] += -q["D_O2"] * (r2f[i] + r2f[i + 1]) / dr / v
            A[i, i + 1] += q["D_O2"] * r2f[i + 1] / dr / v

    S_O2 = q["S_O2"] * q["o2_scale"]
    B_a = np.full(N, q["X"])
    B_d = np.zeros(N)
    t = 0.0
    b0 = None
    hist = []
    Amat = None
    step = 0
    snap = None

    A_now = q["A_bulk"]
    ke = 0.0
    if q["pk_interval"] > 0 and q["pk_trough"] > 0 and q["pk_peak"] > q["pk_trough"]:
        ke = np.log(q["pk_peak"] / q["pk_trough"]) / q["pk_interval"]

    while t < q["t_max"]:
        qO2 = q["mu_max"] * B_a / q["Y_xO2"] + 0.02 * B_a
        if q["k_ext"] is None:
            O2 = _steady(S_O2, qO2, q["D_O2"], q["D_O2"], A, vol, N)
        else:
            S_eff = S_O2
            for _ in range(8):
                O2 = _steady(S_eff, qO2, q["D_O2"], q["D_O2"], A, vol, N)
                J = q["D_O2"] * (S_eff - O2[-2]) / dr
                S_new = S_O2 - J / q["k_ext"]
                S_eff = 0.5 * S_eff + 0.5 * max(S_new, 0.0)
        S = _steady(q["S_S"], q["mu_max"] * B_a / q["Y_xs"], q["D_S"], q["D_O2"], A, vol, N)
        if q["k_bind"] <= 0.0:
            Amat = np.full(N, A_now)
        else:
            if Amat is None or (step % q["a_every"] == 0):
                Am_old = np.full(N, A_now) if Amat is None else Amat
                for _ in range(q["a_iter"]):
                    qA = q["k_bind"] * B_a * Am_old / (Am_old + q["K_A"])
                    new = _steady(A_now, qA, q["D_A"], q["D_O2"], A, vol, N)
                    conv = float(np.max(np.abs(new - Am_old)))
                    Am_old = 0.5 * Am_old + 0.5 * new
                    if conv < 1e-7:
                        break
                Amat = Am_old

        mu = q["mu_max"] * (S / (S + q["K_S"])) * (O2 / (O2 + q["K_O2"]))
        dorm = q["k_dorm"] / (1.0 + np.exp((O2 - q["O2_star"]) / q["O2_width"]))
        gmu = mu / (mu + q["mu_ref"])
        kill = q["k_A"] * (gmu * Amat / (Amat + q["EC50"]) +
                           (1.0 - gmu) * Amat / (Amat + q["EC50_dorm"]))
        # lactate produced by growing biomass; suppresses immune killing
        if q["lactate_on"]:
            # production: opposite sign to consumption (lactate leaves at C(R)=0)
            Lct = _steady(0.0, -q["y_L"] * mu * B_a, q["D_L"], q["D_O2"], A, vol, N)
            fL = 1.0 / (1.0 + ((Lct + q["L_host"]) / q["L50"]) ** 2)
        else:
            Lct = np.zeros(N)
            fL = np.ones(N)
        if q["buffer_L"]:
            fL = np.ones(N)
        immune = q["k_H"] * (0.3 + 0.7 * O2 / (O2 + 0.2)) * fL

        if q["logistic"]:
            cap = np.clip(1.0 - (B_a + B_d) / q["X"], 0.0, 1.0)
        else:
            cap = 1.0
        if q["exact_step"]:
            # d/dt [B_a, B_d] = M [B_a, B_d], coefficients frozen over the step
            g = mu * cap - dorm - kill - immune
            a, b = g, q["k_rev"]
            c, d = dorm, -(q["k_rev"] + q["k_decay"])
            tr = a + d
            m = 0.5 * tr
            qq = np.sqrt(np.maximum(0.25 * (a - d) ** 2 + b * c, 0.0))
            em = np.exp(m * q["dt"])
            ch = np.cosh(qq * q["dt"])
            sh_over_q = np.where(qq > 1e-12, np.sinh(qq * q["dt"]) / np.where(qq > 1e-12, qq, 1.0), q["dt"])
            E00 = em * (ch + sh_over_q * (a - m))
            E01 = em * sh_over_q * b
            E10 = em * sh_over_q * c
            E11 = em * (ch + sh_over_q * (d - m))
            Ba_new = E00 * B_a + E01 * B_d
            Bd_new = E10 * B_a + E11 * B_d
            B_a = np.clip(Ba_new, 0.0, None)
            B_d = np.clip(Bd_new, 0.0, None)
        else:
            B_a = np.clip(B_a + q["dt"] * (mu * cap * B_a - dorm * B_a + q["k_rev"] * B_d
                                           - kill * B_a - immune * B_a), 0.0, None)
            B_d = np.clip(B_d + q["dt"] * (dorm * B_a - q["k_rev"] * B_d - q["k_decay"] * B_d),
                          0.0, None)
        t += q["dt"]
        step += 1
        if q["drug_off_at"] is not None and t >= q["drug_off_at"]:
            A_now = 0.0
        elif q["pk_interval"] > 0:
            A_now = q["pk_peak"] * np.exp(-ke * (t % q["pk_interval"]))
        if q["snapshot_at"] is not None and snap is None and t >= q["snapshot_at"]:
            snap = dict(t=t, r=rc.copy(), O2=O2.copy(), S=S.copy(), A=Amat.copy(),
                        B_a=B_a.copy(), B_d=B_d.copy(), L=Lct.copy(), fL=fL.copy(),
                        immune=immune.copy(), mu=mu.copy())
        tot = float((B_a if q["count_active_only"] else B_a + B_d).sum() * vol.sum())
        if b0 is None:
            b0 = tot
        if return_hist:
            hist.append((t, tot, float(O2.min()), float(dorm.mean())))
        if q["early_stop"] and tot < q["endpoint"] * b0:
            resid = tot / b0
            out = (t, resid)
            if q["return_final"]:
                return out + (resid,)
            if q["snapshot_at"] is not None:
                return out + (snap,)
            return out + (hist,) if return_hist else out

    resid = float(((B_a if q["count_active_only"] else B_a + B_d).sum() * vol.sum()) / b0)
    out = (np.nan, resid)
    if q["return_final"]:
        return out + (resid,)
    if q["snapshot_at"] is not None:
        return out + (snap,)
    return out + (hist,) if return_hist else out


def r_core_um(p=None):
    """Analytic radius at which the centre reaches the dormancy O2 threshold."""
    q = dict(BASE)
    if p:
        q.update(p)
    S_O2 = q["S_O2"] * q["o2_scale"]
    q0 = q["mu_max"] * q["X"] / q["Y_xO2"]
    return float(np.sqrt(6 * q["D_O2"] * max(S_O2 - q["O2_star"], 1e-9) / q0) * 1e6)
