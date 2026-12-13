#!/usr/bin/env python3
"""Biophysical extension of the passive spine model (CPU only, same geometry code).

Adds, on top of spine_neck.py (which is left untouched as the passive control):
  1. synaptic CONDUCTANCES in the head instead of a current source:
     AMPA-like double exponential + NMDA-like double exponential with a voltage-dependent
     Mg2+ block  B(V) = 1 / (1 + [Mg]/K * exp(-V/Vs))   (functional form of Jahr & Stevens 1990);
     so neck resistance acts through driving-force loss and Mg unblock (non-linear).
  2. calcium: a fraction of the NMDA current enters as Ca2+, is bound by a fast buffer
     (rapid-buffer approximation, capacity kappa, optionally a mobile part), is extruded by a
     first-order surface pump, and diffuses through the neck:
         (1 + kappa) vol dc/dt = -(D_ca + kappa_mob D_buf) Kgeo c - gamma area c + J(t).

ALL parameter values are hypothetical round numbers (see BioParams); none is taken from a measurement.
Still absent: voltage-gated Na/K/Ca channels, receptor kinetics/desensitisation, stores, buffer
saturation/kinetics, electrodiffusion, 3-D fields, temperature dependence.

    python3 spine_biophys.py run --out results/script/biophys
    python3 spine_biophys.py replay results/script/biophys/trace_biophys.json
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, time
from dataclasses import dataclass, asdict, replace
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import optimize
import spine_neck as sn

FARADAY = 96485.33212  # C/mol (CODATA exact value)


@dataclass(frozen=True)
class BioParams:
    V_rest: float = -70e-3      # V   resting potential (hypothetical)
    E_syn: float = 0.0          # V   reversal of both conductances (hypothetical)
    g_ampa: float = 0.5e-9      # S   peak AMPA-like conductance (hypothetical)
    tau_r_ampa: float = 0.2e-3  # s
    tau_d_ampa: float = 2.0e-3  # s
    g_nmda: float = 0.2e-9      # S   peak NMDA-like conductance before Mg block (hypothetical)
    tau_r_nmda: float = 2.0e-3  # s
    tau_d_nmda: float = 50e-3   # s
    mg: float = 1.0             # mM  extracellular Mg2+ (hypothetical)
    mg_K: float = 3.57          # mM  } constants of the Jahr-Stevens block expression as commonly
    mg_Vs: float = 1.0 / 62.0   # V   } quoted (exp(-0.062 V/mV)); not re-read from the paper here
    mg_block: bool = True       # False -> block frozen at its resting value (control)
    t_on: float = 2e-3          # s   synapse onset
    t_end: float = 150e-3       # s
    dt: float = 25e-6           # s
    f_ca: float = 0.10          # fraction of NMDA current carried by Ca2+ (hypothetical)
    D_ca: float = 2.2e-10       # m^2/s free Ca2+ diffusion coefficient (hypothetical order of magnitude)
    kappa: float = 20.0         # immobile + mobile buffer capacity (bound/free), hypothetical
    kappa_mob: float = 0.0      # mobile part of kappa
    D_buf: float = 2.0e-11      # m^2/s mobile buffer diffusion (hypothetical)
    gamma: float = 1.0e-5       # m/s surface pump "velocity": flux = gamma * area * [Ca]free (hypothetical)
    ca_t_end: float = 3.0       # s
    ca_dt: float = 0.5e-3       # s


def _dexp(t, tr, td):
    """Double exponential normalised to peak 1, zero for t <= 0."""
    tp = tr * td / (td - tr) * math.log(td / tr)
    norm = math.exp(-tp / td) - math.exp(-tp / tr)
    t = np.asarray(t, float)
    return np.where(t > 0, (np.exp(-np.clip(t, 0, None) / td) - np.exp(-np.clip(t, 0, None) / tr)) / norm, 0.0)


def mg_unblock(b: BioParams, V_abs):
    return 1.0 / (1.0 + b.mg / b.mg_K * np.exp(-np.asarray(V_abs, float) / b.mg_Vs))


def synaptic(p: sn.Params, b: BioParams, ds, d_mid, dt=None, mode="conductance", keep_trace=False, const_g=None):
    """Head/dendrite voltage for a conductance synapse on the head.  BE first step, then BDF2; the only
    non-linearity sits on node 0, so each step is one sparse solve + one scalar root (fully implicit).

    mode="current": the same waveform is injected as a current g(t)*(E_syn-V_rest) with Mg block frozen
    at rest - the linear, infinitely-stiff-driving-force reference.
    const_g: constant AMPA conductance from t = 0 (for the analytic steady-state test)."""
    dt = b.dt if dt is None else dt
    Kgeo, area, vol, jn, q = sn.assemble(ds, d_mid, p.head_diam, p.dend_diam, p.dend_len_e, p.n_dend_e)
    G = (Kgeo / p.rho + sp.diags(area / p.Rm)).tocsc()
    C = area * p.Cm; N = len(C)
    nsteps = int(round(b.t_end / dt))
    t = np.arange(nsteps + 1) * dt
    if const_g is None:
        gA = b.g_ampa * _dexp(t - b.t_on, b.tau_r_ampa, b.tau_d_ampa)
        gN = b.g_nmda * _dexp(t - b.t_on, b.tau_r_nmda, b.tau_d_nmda)
    else:
        gA = np.full(len(t), const_g); gN = np.zeros(len(t))
    Ed = b.E_syn - b.V_rest
    B_rest = float(mg_unblock(b, b.V_rest))
    blk = (lambda v: float(mg_unblock(b, b.V_rest + v))) if (b.mg_block and mode == "conductance") else (lambda v: B_rest)
    e0 = np.zeros(N); e0[0] = 1.0
    lus = {}
    for a in (1.0, 1.5):
        lu = spla.splu((sp.diags(a * C / dt) + G).tocsc()); lus[a] = (lu, lu.solve(e0))
    V = np.zeros(N); Vp = V
    Vh = np.zeros(nsteps + 1); Vd = np.zeros(nsteps + 1); IA = np.zeros(nsteps + 1); IN = np.zeros(nsteps + 1)
    leak = np.zeros(nsteps + 1); glk = area / p.Rm
    for k in range(nsteps):
        a = 1.0 if k == 0 else 1.5
        lu, w = lus[a]; w0 = w[0]
        rhs = C / dt * V if k == 0 else C / dt * (2 * V - 0.5 * Vp)
        y = lu.solve(rhs)
        ga, gn = gA[k + 1], gN[k + 1]
        if ga == 0.0 and gn == 0.0:
            s = 0.0; v0 = y[0]
        elif mode == "current":
            s = (ga + gn * B_rest) * Ed; v0 = y[0] + w0 * s
        else:
            cur = lambda v: (ga + gn * blk(v)) * (Ed - v)
            v0 = y[0]
            for _ in range(50):                       # scalar fixed point v = y0 + w0*cur(v); contraction since w0*g << 1
                v1 = y[0] + w0 * cur(v0)
                if abs(v1 - v0) <= 1e-15 + 1e-14 * abs(v1):
                    v0 = v1; break
                v0 = v1
            else:
                v0 = optimize.brentq(lambda v: v - y[0] - w0 * cur(v), min(y[0], Ed) - 1e-12, Ed + 1e-12, xtol=1e-15, rtol=1e-15)
            s = cur(v0)
        Vn = y + s * w if s != 0.0 else y
        Vp, V = V, Vn
        Vh[k + 1] = V[0]; Vd[k + 1] = V[jn]; leak[k + 1] = float(glk @ V)
        if mode == "current":
            IA[k + 1] = ga * Ed; IN[k + 1] = gn * B_rest * Ed
        else:
            IA[k + 1] = ga * (Ed - V[0]); IN[k + 1] = gn * blk(V[0]) * (Ed - V[0])
    tz = np.trapz if hasattr(np, "trapz") else np.trapezoid
    QA, QN = float(tz(IA, t)), float(tz(IN, t))
    QA_clamp = float(tz(gA, t) * Ed); QN_clamp = float(tz(gN, t) * B_rest * Ed)
    m = dict(Vh_epsp=float(Vh.max()), Vd_epsp=float(Vd.max()), epsp_head_over_dend=float(Vh.max() / Vd.max()) if Vd.max() > 0 else float("nan"),
             Q_ampa=QA, Q_nmda=QN, Q_ampa_clamped=QA_clamp, Q_nmda_rest_block=QN_clamp,
             ampa_drive_loss=1 - QA / QA_clamp if QA_clamp else 0.0,
             nmda_gain=QN / QN_clamp if QN_clamp else float("nan"),
             charge_balance_rel=float((QA + QN - float(C @ V) - tz(leak, t)) / (QA + QN)) if (QA + QN) else 0.0,
             Vh_end=float(Vh[-1]), syn_dt=float(dt), R_in_head=float(spla.spsolve(G, e0)[0]))
    if keep_trace:
        m.update(_t=t, _Vh=Vh, _Vd=Vd, _IA=IA, _IN=IN)
    return m


def calcium(p: sn.Params, b: BioParams, ds, d_mid, t_syn=None, I_nmda=None, pulse=False, dt=None, keep_trace=False):
    """Free Ca2+ (mol/m^3 = mM) with fast buffer, pump and diffusion.  Source: f_ca * I_nmda / (2F) into the
    head (charge-conserving resampling onto the Ca time grid), or pulse=True: 1 unit of free Ca in the head at t=0."""
    dt = b.ca_dt if dt is None else dt
    Kgeo, area, vol, jn, q = sn.assemble(ds, d_mid, p.head_diam, p.dend_diam, p.dend_len_d, p.n_dend_d)
    n = len(ds); N = len(vol)
    M = (1 + b.kappa) * vol
    Deff = b.D_ca + b.kappa_mob * b.D_buf
    pump = b.gamma * area
    K = (Deff * Kgeo + sp.diags(pump)).tocsc()
    nsteps = int(round(b.ca_t_end / dt)); t = np.arange(nsteps + 1) * dt
    src = np.zeros(nsteps + 1)             # mol entering during step ending at index k
    c = np.zeros(N)
    if pulse:
        c[0] = 1.0; injected_total = M[0]
    else:
        cumQ = np.concatenate([[0.0], np.cumsum(0.5 * (I_nmda[1:] + I_nmda[:-1]) * np.diff(t_syn))])
        cq = np.interp(t, t_syn, cumQ)     # flat after the synaptic run ends (current has decayed)
        src[1:] = b.f_ca * np.diff(cq) / (2 * FARADAY)
        injected_total = float(src.sum())
    lus = {a: spla.splu((sp.diags(a * M / dt) + K).tocsc()) for a in (1.0, 1.5)}
    cp = c; ch = np.zeros(nsteps + 1); cd = np.zeros(nsteps + 1); ch[0] = c[0]; cd[0] = c[jn]
    pumped = np.zeros(N); total = np.zeros(nsteps + 1); total[0] = float(M @ c)
    e0 = np.zeros(N); e0[0] = 1.0
    for k in range(nsteps):
        bvec = e0 * (src[k + 1] / dt)
        if k == 0:
            cn = lus[1.0].solve(M / dt * c + bvec)
        else:
            cn = lus[1.5].solve(M / dt * (2 * c - 0.5 * cp) + bvec)
        pumped += 0.5 * dt * pump * (c + cn)
        cp, c = c, cn
        ch[k + 1] = c[0]; cd[k + 1] = c[jn]; total[k + 1] = float(M @ c)
    left = M * c
    spine = slice(0, n + 1)
    escaped = injected_total - pumped[spine].sum() - left[spine].sum()
    ipk = int(np.argmax(ch)); peak = float(ch[ipk])
    t_e = sn._first_crossing(t[ipk:], ch[ipk:], peak / math.e) if peak > 0 else float("nan")
    k_neck = Deff / (q * M[0]); k_pump = pump[0] / M[0]
    m = dict(ca_head_peak=peak, ca_t_peak=float(t[ipk]), ca_decay_1e=(t_e - t[ipk]) if t_e == t_e else float("nan"),
             ca_dend_peak=float(cd.max()), ca_injected_mol=float(injected_total),
             ca_frac_escaped=float(escaped / injected_total) if injected_total else float("nan"),
             ca_frac_pumped_head=float(pumped[0] / injected_total) if injected_total else float("nan"),
             ca_frac_pumped_neck=float(pumped[1:n + 1].sum() / injected_total) if injected_total else float("nan"),
             ca_frac_left_in_spine=float(left[spine].sum() / injected_total) if injected_total else float("nan"),
             ca_budget_rel_err=float((pumped.sum() + left.sum() - injected_total) / injected_total) if injected_total else 0.0,
             lumped_k_neck=float(k_neck), lumped_k_pump=float(k_pump), lumped_tau=float(1 / (k_neck + k_pump)),
             lumped_frac_escaped=float(k_neck / (k_neck + k_pump)), pump_over_neck=float(k_pump / k_neck),
             ca_min=float(min(ch.min(), cd.min())), ca_dt=float(dt))
    if keep_trace:
        m.update(_tc=t, _ch=ch, _cd=cd, _total=total)
    return m


def uniform_escape_analytic(p, b: BioParams, neck):
    """Time-integrated escape fraction for a UNIFORM neck whose dendritic end is treated as a perfect sink.
    The neck is a leaky cable for Ca2+: lambda = sqrt(D_eff r / (2 gamma)).  Integrating the linear equations
    over all time removes storage, so this is exact up to dendritic back-pressure."""
    r = neck.d0 / 2; A = math.pi * r * r; L = neck.L
    Deff = b.D_ca + b.kappa_mob * b.D_buf
    if b.gamma == 0:
        return 1.0, float("inf")
    lam = math.sqrt(Deff * r / (2 * b.gamma)); x = L / lam
    g_in = Deff * A / lam / math.tanh(x); g_tr = Deff * A / lam / math.sinh(x)
    return g_tr / (b.gamma * math.pi * p.head_diam ** 2 + g_in), lam


def run_bio(p, b, neck, ds=None, d_mid=None, keep_trace=False):
    if ds is None:
        ds, d_mid = neck.discretize(p.n_neck)
    s = synaptic(p, b, ds, d_mid, keep_trace=True)
    c = calcium(p, b, ds, d_mid, s["_t"], s["_IN"], keep_trace=keep_trace)
    out = dict(label=neck.label, L=neck.L, sep=neck.sep, tort=neck.tort, d0=neck.d0, dmin=neck.dmin, sigma=neck.sigma,
               R_neck_analytic=neck.R_analytic(p.rho))
    out.update({k: v for k, v in s.items() if keep_trace or not k.startswith("_")}); out.update(c)
    out["ca_head_peak_uM"] = out["ca_head_peak"] * 1e3
    return out


public = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}

# ------------------------------------------------------------------ experiments
G_SWEEP = [0.1e-9, 0.25e-9, 0.5e-9, 1e-9, 2e-9, 5e-9]
GAMMA_SWEEP = [0.0, 1e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4]
STRAIGHT = replace(sn.BASE, tort=1.0, label="straight (tort 1, 100 nm)")
HELD_FIXED = {
    "bA": "as passive experiment A; synapse, buffer and pump parameters fixed (BioParams defaults)",
    "bB": "as passive experiment B (same 1.2 um arc length, 100 nm): negative control must still hold",
    "bC": "as passive experiment C dmin sweep",
    "pair": "passive bottleneck pair (curly-uniform vs straight-pinched)",
    "g_sweep": "three necks (straight / curly / pinched); only peak AMPA conductance varied; NMDA and Ca as default",
    "gamma_sweep": "experiment A necks; only pump velocity gamma varied",
    "iso_R": "uniform necks with IDENTICAL resistance 229 MOhm (d scaled as sqrt(L)); arc length and diameter co-vary",
    "mg_control": "experiment A necks with the Mg block frozen at rest: isolates voltage-dependent NMDA gain",
}


def exp_bA(p, b, keep_trace=False):
    return [run_bio(p, b, replace(sn.BASE, tort=t, label=f"bA tort={t:g}"), keep_trace=keep_trace) for t in sn.TORTS_A]


def exp_bB(p, b, L=1.2e-6, diam=100e-9):
    rows = []
    for kind, tort, seed in sn.SHAPES_B:
        c = sn.make_curve(kind, tort, L=L, seed=seed)
        ds, dm, _ = sn.curve_discretize(c, p.n_neck, diam)
        r = run_bio(p, b, sn.Neck(sep=c.sep, tort=c.tort, d0=diam, dmin=diam, label=f"bB {kind} tort={tort:g}"), ds=ds, d_mid=dm)
        r.update(shape=kind, arc_length=c.L); rows.append(r)
    return rows


def exp_bC(p, b):
    return [run_bio(p, b, replace(sn.BASE, dmin=d, label=f"bC dmin={d*1e9:g}nm")) for d in sn.DMINS_C]


def exp_pair(p, b):
    return [run_bio(p, b, nk, keep_trace=True) for nk in (sn.CURLY, sn.PINCHED)]


def exp_g_sweep(p, b):
    rows = []
    for nk in (STRAIGHT, sn.CURLY, sn.PINCHED):
        for g in G_SWEEP:
            r = run_bio(p, replace(b, g_ampa=g), nk); r["g_ampa_nS"] = g * 1e9
            r["Vd_epsp_per_nS"] = r["Vd_epsp"] / (g * 1e9); rows.append(r)
    return rows


def exp_gamma_sweep(p, b):
    rows = []
    for t in sn.TORTS_A:
        nk = replace(sn.BASE, tort=t, label=f"gamma tort={t:g}")
        ds, dm = nk.discretize(p.n_neck)
        s = synaptic(p, b, ds, dm, keep_trace=True)          # voltage side does not depend on gamma
        for g in GAMMA_SWEEP:
            bb = replace(b, gamma=g, ca_t_end=b.ca_t_end if g > 0 else 4 * b.ca_t_end)
            r = dict(label=nk.label, tort=t, gamma=g, R_neck_analytic=nk.R_analytic(p.rho))
            r.update(calcium(p, bb, ds, dm, s["_t"], s["_IN"])); rows.append(r)
    return rows


ISO_R_TORTS = [1.0, 1.5, 2.0, 3.0]


def exp_iso_R(p, b):
    """Same int ds/A (so the same passive resistance), different arc length: does anything still change?"""
    rows = []
    for t in ISO_R_TORTS:
        d = sn.BASE.d0 * math.sqrt(t / sn.BASE.tort)
        nk = sn.Neck(tort=t, d0=d, dmin=d, label=f"isoR tort={t:g} d={d*1e9:.1f}nm")
        r = run_bio(p, b, nk); pas = sn.run_spine(p, nk)
        r["analytic_escape"], r["ca_lambda"] = uniform_escape_analytic(p, b, nk)
        r["L_over_lambda"] = nk.L / r["ca_lambda"]; r["passive_Vh_peak"] = pas["Vh_peak"]; r["passive_t_e"] = pas["t_e"]
        rows.append(r)
    return rows


def exp_mg_control(p, b):
    return [run_bio(p, replace(b, mg_block=False), replace(sn.BASE, tort=t, label=f"noMg-dep tort={t:g}")) for t in sn.TORTS_A]


def exp_convergence(p, b):
    ds, dm = sn.PINCHED.discretize(p.n_neck)
    rows = []
    ref = synaptic(p, b, ds, dm, dt=b.dt / 16)
    for f in (4, 2, 1, 0.5, 0.25):
        r = synaptic(p, b, ds, dm, dt=b.dt * f)
        rows.append(dict(study="syn_dt", h=b.dt * f, Vh_epsp=r["Vh_epsp"], Q_nmda=r["Q_nmda"],
                         err_Vh=abs(r["Vh_epsp"] / ref["Vh_epsp"] - 1), err_Qn=abs(r["Q_nmda"] / ref["Q_nmda"] - 1)))
    s = synaptic(p, b, ds, dm, keep_trace=True)
    refc = calcium(p, b, ds, dm, s["_t"], s["_IN"], dt=b.ca_dt / 16)
    for f in (4, 2, 1, 0.5, 0.25):
        r = calcium(p, b, ds, dm, s["_t"], s["_IN"], dt=b.ca_dt * f)
        rows.append(dict(study="ca_dt", h=b.ca_dt * f, ca_head_peak=r["ca_head_peak"], ca_frac_escaped=r["ca_frac_escaped"],
                         err_peak=abs(r["ca_head_peak"] / refc["ca_head_peak"] - 1),
                         err_esc=abs(r["ca_frac_escaped"] / refc["ca_frac_escaped"] - 1)))
    for n in (30, 60, 120, 240):
        d2, m2 = sn.PINCHED.discretize(n)
        r = run_bio(p, b, sn.PINCHED, ds=d2, d_mid=m2)
        rows.append(dict(study="neck_mesh", h=sn.PINCHED.L / n, Vh_epsp=r["Vh_epsp"], ca_head_peak=r["ca_head_peak"], ca_frac_escaped=r["ca_frac_escaped"]))
    return rows


def exp_montecarlo(p, b, seeds=sn.MC_SEEDS, n=sn.MC_N):
    """Same seeded hypothetical spines as the passive Monte Carlo (same RNG stream)."""
    from scipy import stats
    bm = replace(b, dt=2 * b.dt, ca_dt=2 * b.ca_dt)     # doubled steps for speed; error < 1e-3 (see convergence.csv)
    per_spine, per_seed = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed); rows = []
        for i in range(n):
            tort = rng.uniform(1.0, 3.0); sep = rng.uniform(0.3e-6, 1.2e-6); d0 = rng.uniform(80e-9, 200e-9)
            has_c = rng.random() < 0.5
            dmin = d0 * (rng.uniform(0.3, 1.0) if has_c else 1.0); sigma = rng.uniform(30e-9, 100e-9)
            nk = sn.Neck(sep=sep, tort=tort, d0=d0, dmin=dmin, sigma=sigma, s0_frac=rng.uniform(0.2, 0.8), label=f"mc s{seed} #{i}")
            r = run_bio(p, bm, nk); r.update(seed=seed, idx=i); rows.append(r)
        per_spine.extend(rows)
        g = lambda k: np.array([r[k] for r in rows]); sr = lambda x, y: float(stats.spearmanr(x, y)[0])
        per_seed.append(dict(seed=seed, n=n, spearman_tort_ca_peak=sr(g("tort"), g("ca_head_peak")),
                             spearman_R_ca_peak=sr(g("R_neck_analytic"), g("ca_head_peak")),
                             spearman_tort_escape=sr(g("tort"), g("ca_frac_escaped")),
                             spearman_R_escape=sr(g("R_neck_analytic"), g("ca_frac_escaped")),
                             spearman_R_Vd_epsp=sr(g("R_neck_analytic"), g("Vd_epsp")),
                             spearman_R_nmda_gain=sr(g("R_neck_analytic"), g("nmda_gain")),
                             max_abs_budget_err=float(np.abs(g("ca_budget_rel_err")).max()),
                             max_abs_charge_err=float(np.abs(g("charge_balance_rel")).max())))
    return per_spine, per_seed


def validate(p, b, res):
    checks = []

    def chk(name, value, tol, passed=None, note=""):
        ok = bool(abs(value) <= tol) if passed is None else bool(passed)
        checks.append(dict(check=name, value=float(value), tolerance=tol, passed=ok, note=note))

    ds, dm = sn.BASE.discretize(p.n_neck)
    # 1. tiny conductance -> identical to the linear current-source model
    tiny = replace(b, g_ampa=1e-15, g_nmda=0.0)
    a = synaptic(p, tiny, ds, dm); c = synaptic(p, tiny, ds, dm, mode="current")
    chk("small_g_limit: conductance vs current source, Vh rel", a["Vh_epsp"] / c["Vh_epsp"] - 1, 1e-5)
    # 2. constant conductance steady state: V = Ed * g R_in / (1 + g R_in)
    bb = replace(b, t_end=2.0, dt=1e-3, g_nmda=0.0)
    r = synaptic(p, bb, ds, dm, const_g=1e-9)
    Ed = b.E_syn - b.V_rest; x = 1e-9 * r["R_in_head"]
    chk("constant_g_steady_state vs Ed*gR/(1+gR) rel", r["Vh_end"] / (Ed * x / (1 + x)) - 1, 1e-3, note="2 s of constant 1 nS; residual = not yet at steady state")
    # 3. Mg expression at fixed points
    chk("mg_unblock(V -> +inf) - 1", float(mg_unblock(b, 1.0)) - 1, 1e-12)
    chk("mg_unblock(0 mV) - 1/(1+Mg/K)", float(mg_unblock(b, 0.0)) - 1 / (1 + b.mg / b.mg_K), 1e-15)
    chk("mg_block_frozen: nmda_gain == 1 when block is voltage-independent", max(abs(r["nmda_gain"] - 1) for r in res["mg_control"]) - 0, 0.2,
        note="not exactly 1: driving force still falls as the head depolarises; must be <= 1", passed=all(r["nmda_gain"] <= 1 for r in res["mg_control"]))
    for r in res["bA"] + res["bC"] + res["pair"]:
        chk(f"charge_balance [{r['label']}] rel", r["charge_balance_rel"], 2e-3, note="synaptic charge = membrane leak + stored charge (trapezoid)")
        chk(f"ca_budget [{r['label']}] rel", r["ca_budget_rel_err"], 2e-3, note="injected = pumped + remaining")
        chk(f"ca_non_negative [{r['label']}]", min(r["ca_min"], 0.0), 1e-9 * r["ca_head_peak"])
    # 4. buffering is an exact time rescale when nothing else is present
    b0 = replace(b, gamma=0.0, ca_t_end=6.0, ca_dt=1e-3)
    cal = calcium(p, b0, ds, dm, pulse=True)
    pas = sn.diffusion(p, ds, dm)
    chk("buffer_time_rescale: Ca pulse 1/e vs passive t_e*(1+kappa)*D/D_ca rel",
        cal["ca_decay_1e"] / (pas["t_e"] * (1 + b.kappa) * p.D / b.D_ca) - 1, 5e-3)
    tot = calcium(p, b0, ds, dm, pulse=True, keep_trace=True)["_total"]
    chk("ca_mass_conservation without pumps rel", float(np.max(np.abs(tot / tot[0] - 1))), 1e-10)
    # 5. analytic leaky-cable escape fraction for uniform necks (the two-rate lumped model is NOT a check:
    #    it ignores neck pumps and is off by up to 0.15 absolute; both are in gamma_sweep.csv)
    for r in res["gamma_sweep"]:
        if r["gamma"] in (1e-6, 1e-5, 1e-4) and r["tort"] in (1.0, 1.5, 3.0):
            an, _ = uniform_escape_analytic(p, replace(b, gamma=r["gamma"]), replace(sn.BASE, tort=r["tort"]))
            chk(f"leaky_cable_escape_fraction [{r['label']} gamma={r['gamma']:g}] rel", r["ca_frac_escaped"] / an - 1, 0.05,
                note=f"analytic {an:.4g}, simulated {r['ca_frac_escaped']:.4g}; residual = Ca left at run end + dendritic back-pressure")
    v = np.array([r["R_neck_analytic"] for r in res["iso_R"]])
    chk("iso_R: resistances identical, max/min - 1", v.max() / v.min() - 1, 1e-12)
    for r in res["iso_R"]:
        chk(f"iso_R leaky_cable_escape [{r['label']}] rel", r["ca_frac_escaped"] / r["analytic_escape"] - 1, 0.05)
    e = [r["ca_frac_escaped"] for r in res["iso_R"]]
    chk("iso_R: escape fraction still falls with arc length at fixed resistance", e[-1] / e[0], 1, passed=all(np.diff(e) < 0),
        note="value = escape(tort 3)/escape(tort 1)")
    # 6. negative control still holds with all the non-linear machinery
    for k in ("Vh_epsp", "Vd_epsp", "Q_nmda", "ca_head_peak", "ca_frac_escaped", "ca_decay_1e"):
        v = np.array([r[k] for r in res["bB"]])
        chk(f"negative_control_biophys {k}: max/min - 1", v.max() / v.min() - 1, 1e-8)
    # 7. convergence
    cv = res["convergence"]
    for study, key in (("syn_dt", "err_Vh"), ("syn_dt", "err_Qn"), ("ca_dt", "err_peak"), ("ca_dt", "err_esc")):
        e = [r[key] for r in cv if r["study"] == study]
        chk(f"{study} default-step error {key}", e[2], 2e-3)
        chk(f"{study} error decreases under refinement {key}", e[-1] - e[0], 0, passed=e[-1] < e[0], note="errors coarse->fine: " + ", ".join(f"{x:.2e}" for x in e))
    nm = [r for r in cv if r["study"] == "neck_mesh"]
    for k in ("Vh_epsp", "ca_head_peak", "ca_frac_escaped"):
        chk(f"neck_mesh 120 vs 240 {k} rel", nm[2][k] / nm[3][k] - 1, 1e-3)
    # 8. expected physics (qualitative, recorded)
    A = res["bA"]
    chk("bA: head EPSP rises with arc length", 0, 0, passed=all(np.diff([r["Vh_epsp"] for r in A]) > 0))
    chk("bA: dendritic EPSP falls with arc length (driving-force loss)", 0, 0, passed=all(np.diff([r["Vd_epsp"] for r in A]) < 0))
    chk("bA: NMDA gain rises with arc length (Mg unblock)", 0, 0, passed=all(np.diff([r["nmda_gain"] for r in A]) > 0))
    chk("bA: escape fraction falls with arc length", 0, 0, passed=all(np.diff([r["ca_frac_escaped"] for r in A]) < 0))
    pr = res["pair"]
    chk("pair: pinched (tort 1.05) has larger Ca peak than curly (tort 2.5)", pr[1]["ca_head_peak"] - pr[0]["ca_head_peak"], 0,
        passed=pr[1]["ca_head_peak"] > pr[0]["ca_head_peak"])
    chk("pair: escape ordering is OPPOSITE to resistance ordering (pinched, higher R, lets MORE Ca out)",
        pr[1]["ca_frac_escaped"] - pr[0]["ca_frac_escaped"], 0, passed=pr[1]["ca_frac_escaped"] > pr[0]["ca_frac_escaped"],
        note="first draft expected the opposite and failed: the long neck's membrane pumps remove Ca in transit")
    return checks


def trace_payload(p, b, neck, stride=20, stride_c=10):
    r = run_bio(p, b, neck, keep_trace=True)
    arrays = dict(t=r["_t"][::stride], V_head=r["_Vh"][::stride], V_dend=r["_Vd"][::stride], I_ampa=r["_IA"][::stride],
                  I_nmda=r["_IN"][::stride], t_ca=r["_tc"][::stride_c], ca_head=r["_ch"][::stride_c], ca_dend=r["_cd"][::stride_c])
    arrays = {k: [float(x) for x in v] for k, v in arrays.items()}
    return dict(description="Replayable biophysics trace: `python3 spine_biophys.py replay <this file>`.",
                units=dict(t="s", V="V relative to rest", I="A", ca="mol/m^3 free Ca2+ above rest"),
                params=asdict(p), bio=asdict(b), neck=asdict(neck), stride=stride, stride_c=stride_c,
                metrics=public(r), arrays=arrays, sha256_arrays=hashlib.sha256(json.dumps(arrays, sort_keys=True).encode()).hexdigest())


def replay(path, rtol=1e-9):
    old = json.load(open(path))
    new = trace_payload(sn.Params(**old["params"]), BioParams(**old["bio"]), sn.Neck(**old["neck"]), old["stride"], old["stride_c"])
    worst = 0.0
    for k, v in old["arrays"].items():
        a, c = np.array(v), np.array(new["arrays"][k])
        if a.shape != c.shape:
            return dict(ok=False, reason=f"shape mismatch in {k}")
        worst = max(worst, float(np.max(np.abs(a - c)) / max(np.max(np.abs(a)), 1e-300)))
    return dict(ok=bool(worst <= rtol), max_rel_diff=worst, bit_identical=new["sha256_arrays"] == old["sha256_arrays"],
                sha256_saved=old["sha256_arrays"], sha256_replayed=new["sha256_arrays"])


def run_all(out, p=None, b=None, log=print, producer="companion script (spine_biophys.py run)"):
    p = p or sn.Params(); b = b or BioParams()
    os.makedirs(out, exist_ok=True)
    res, timing = {}, {}
    runlog = open(os.path.join(out, "run_log.jsonl"), "w")

    def stage(name, fn):
        t0 = time.perf_counter(); status, err = "ok", None
        try:
            val = fn()
        except Exception as ex:
            status, err, val = "error", repr(ex), None
        timing[name] = time.perf_counter() - t0
        runlog.write(json.dumps(dict(stage=name, status=status, error=err, wall_s=round(timing[name], 3))) + "\n"); runlog.flush()
        log(f"[{status}] {name:14s} {timing[name]:6.2f} s")
        if err: raise RuntimeError(f"{name}: {err}")
        return val

    res["bA"] = stage("bA", lambda: exp_bA(p, b, keep_trace=True))
    res["bB"] = stage("bB", lambda: exp_bB(p, b))
    res["bC"] = stage("bC", lambda: exp_bC(p, b))
    res["pair"] = stage("pair", lambda: exp_pair(p, b))
    res["g_sweep"] = stage("g_sweep", lambda: exp_g_sweep(p, b))
    res["gamma_sweep"] = stage("gamma_sweep", lambda: exp_gamma_sweep(p, b))
    res["iso_R"] = stage("iso_R", lambda: exp_iso_R(p, b))
    res["mg_control"] = stage("mg_control", lambda: exp_mg_control(p, b))
    res["convergence"] = stage("convergence", lambda: exp_convergence(p, b))
    res["mc_spine"], res["mc_seed"] = stage("montecarlo", lambda: exp_montecarlo(p, b))
    res["checks"] = stage("validate", lambda: validate(p, b, res))
    for name in ("bA", "bB", "bC", "pair", "g_sweep", "gamma_sweep", "iso_R", "mg_control", "convergence", "mc_seed", "checks"):
        sn.write_csv(os.path.join(out, f"{name}.csv"), [public(r) for r in res[name]])
    os.makedirs(os.path.join(out, "per_seed"), exist_ok=True)
    for s in sorted({r["seed"] for r in res["mc_spine"]}):
        sn.write_csv(os.path.join(out, "per_seed", f"seed_{s:02d}.csv"), [r for r in res["mc_spine"] if r["seed"] == s])
    json.dump(trace_payload(p, b, sn.BASE), open(os.path.join(out, "trace_biophys.json"), "w"))
    nfail = sum(not c["passed"] for c in res["checks"])
    meta = dict(producer=producer, params=asdict(p), bio=asdict(b), held_fixed=HELD_FIXED, timing_s=timing, total_s=sum(timing.values()),
                n_checks=len(res["checks"]), n_failed_checks=nfail, failed_checks=[c for c in res["checks"] if not c["passed"]])
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    runlog.close(); res["meta"] = meta
    log(f"checks: {len(res['checks']) - nfail}/{len(res['checks'])} passed; total {meta['total_s']:.1f} s; outputs in {out}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--out", default="results/script/biophys"); r.add_argument("--no-figures", action="store_true")
    q = sub.add_parser("replay"); q.add_argument("trace")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        res = run_all(a.out)
        if not a.no_figures:
            import matplotlib; matplotlib.use("Agg")
            import spine_plots
            spine_plots.biophys_figures(res, os.path.join(a.out, "figures"), stamp="companion script")
        return 0
    out = replay(a.trace); print(json.dumps(out, indent=1)); return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
