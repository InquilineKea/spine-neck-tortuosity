#!/usr/bin/env python3
"""Passive head-neck-dendrite cable and 1-D diffusion model of a dendritic spine.

Companion script to spine_neck_tortuosity.ipynb.  All dimensions are HYPOTHETICAL
illustrative values (see README.md); nothing here is a measured biological value
and nothing here is a disease-specific result.

SI units internally.  CPU only, deterministic, numpy/scipy/matplotlib only.

    python3 spine_neck.py run --out results/script      # all experiments + figures
    python3 spine_neck.py replay results/script/trace_baseline.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import integrate, linalg, optimize, stats

# --------------------------------------------------------------------------
# Parameters (hypothetical unless marked "source")
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Params:
    rho: float = 1.5            # ohm m   cytoplasmic resistivity      (source section 5.2)
    Rm: float = 2.0             # ohm m^2 specific membrane resistance (hypothetical; 20 kOhm cm^2)
    Cm: float = 1.0e-2          # F/m^2   specific capacitance         (hypothetical; 1 uF/cm^2)
    head_diam: float = 0.5e-6   # m       spherical, isopotential, well-mixed head (hypothetical)
    dend_diam: float = 1.0e-6   # m       dendrite diameter (hypothetical)
    dend_len_e: float = 1000e-6  # m      dendrite length for the cable model, sealed ends
    n_dend_e: int = 201         # odd -> spine attaches at the centre compartment
    dend_len_d: float = 60e-6   # m       dendrite length for the diffusion model, sealed ends
    n_dend_d: int = 301
    n_neck: int = 120           # neck compartments
    D: float = 1.0e-10          # m^2/s   diffusion coefficient (hypothetical; 100 um^2/s)
    I_amp: float = 10e-12       # A       standardized current pulse into the head
    t_on: float = 1e-3          # s
    t_dur: float = 5e-3         # s
    t_end_e: float = 30e-3      # s
    dt_e: float = 10e-6         # s
    diff_t_end_over_tau: float = 6.0   # diffusion run length in units of V_head*int(ds/A)/D
    diff_steps: int = 1200
    g_syn: float = 1e-9         # S       optional conductance step (hypothetical)
    E_syn: float = 60e-3        # V       driving force relative to rest (hypothetical)


@dataclass(frozen=True)
class Neck:
    """Neck described only by arc-length quantities (what 1-D cable theory sees).

    diameter(s) = d0 - (d0 - dmin) * exp(-(s - s0)^2 / (2 sigma^2));  dmin == d0 -> uniform.
    """
    sep: float = 0.8e-6         # endpoint (head-dendrite) separation, m
    tort: float = 1.5           # tortuosity = arc length / endpoint separation
    d0: float = 100e-9          # baseline diameter, m
    dmin: float = 100e-9        # minimum diameter in the constriction, m
    sigma: float = 50e-9        # constriction half-width (gaussian sigma), m
    s0_frac: float = 0.5        # constriction centre as a fraction of arc length
    label: str = "baseline"

    @property
    def L(self) -> float:
        return self.sep * self.tort

    def diam(self, s):
        s = np.asarray(s, dtype=float)
        if self.dmin == self.d0:
            return np.full_like(s, self.d0)
        return self.d0 - (self.d0 - self.dmin) * np.exp(-(s - self.s0_frac * self.L) ** 2 / (2 * self.sigma ** 2))

    def discretize(self, n):
        edges = np.linspace(0.0, self.L, n + 1)
        return np.diff(edges), self.diam(0.5 * (edges[1:] + edges[:-1]))

    def int_ds_over_A(self) -> float:
        """Analytic integral  int_0^L ds / A(s)  (adaptive quadrature; closed form if uniform)."""
        if self.dmin == self.d0:
            return self.L / (math.pi * (self.d0 / 2) ** 2)
        f = lambda s: 1.0 / (math.pi * (float(self.diam(s)) / 2) ** 2)
        s0 = self.s0_frac * self.L
        pts = sorted({min(max(s0 + k * self.sigma, 0.0), self.L) for k in (-3, -1, 0, 1, 3)})
        val, err = integrate.quad(f, 0.0, self.L, points=pts, epsabs=0, epsrel=1e-12, limit=400)
        return val

    def R_analytic(self, rho) -> float:
        return rho * self.int_ds_over_A()

    def volume(self) -> float:
        if self.dmin == self.d0:
            return math.pi * (self.d0 / 2) ** 2 * self.L
        return integrate.quad(lambda s: math.pi * (float(self.diam(s)) / 2) ** 2, 0, self.L, epsrel=1e-12)[0]


def ideal_cylinder_R(rho, L, d):
    return rho * L / (math.pi * (d / 2) ** 2)


# --------------------------------------------------------------------------
# 3-D centre-line shapes (used to show what tortuosity looks like and for the
# equal-length / equal-area curvature negative control)
# --------------------------------------------------------------------------

def _polyline_len(P):
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))


def _tort_of(P):
    return _polyline_len(P) / float(np.linalg.norm(P[-1] - P[0]))


def curve_points(kind, tort, M=20001, seed=0, turns=2):
    """Unit-free centre line with the requested tortuosity (not yet scaled)."""
    t = np.linspace(0.0, 1.0, M)
    z = np.zeros_like(t)
    if kind == "straight" or tort <= 1.0 + 1e-12:
        return np.c_[t, z, z]
    if kind == "arc":            # circular arc, half-angle h: tort = h / sin h
        h = optimize.brentq(lambda h: h / math.sin(h) - tort, 1e-6, math.pi - 1e-6)
        a = -h + 2 * h * t
        return np.c_[np.sin(a), np.cos(a), z]
    if kind == "sine":           # planar sinusoid, one period
        f = lambda amp: _tort_of(np.c_[t, amp * np.sin(2 * math.pi * t), z]) - tort
        amp = optimize.brentq(f, 1e-6, 50.0)
        return np.c_[t, amp * np.sin(2 * math.pi * t), z]
    if kind == "helix":          # tort = sqrt(1 + (2 pi k a)^2) for unit pitch length
        a = math.sqrt(tort ** 2 - 1) / (2 * math.pi * turns)
        return np.c_[t, a * np.cos(2 * math.pi * turns * t), a * np.sin(2 * math.pi * turns * t)]
    if kind == "random":         # seeded smooth 3-D wiggle; amplitude solved for tortuosity
        rng = np.random.default_rng(seed)
        co = rng.normal(size=(2, 4))                 # sine modes vanish at both ends
        base = [sum(co[j, k] * np.sin((k + 1) * math.pi * t) / (k + 1) for k in range(4)) for j in range(2)]
        f = lambda amp: _tort_of(np.c_[t, amp * base[0], amp * base[1]]) - tort
        amp = optimize.brentq(f, 1e-6, 50.0)
        return np.c_[t, amp * base[0], amp * base[1]]
    raise ValueError(kind)


@dataclass
class Curve:
    kind: str
    P: np.ndarray               # (M,3) points in metres
    L: float
    sep: float
    tort: float
    min_Rc: float               # minimum radius of curvature, m
    kappa: np.ndarray           # curvature at the dense points, 1/m
    S: np.ndarray               # cumulative arc length at the dense points


def make_curve(kind, tort, L=None, sep=None, seed=0, M=20001):
    """Scale a shape so that EITHER arc length L OR endpoint separation sep is exact."""
    P = curve_points(kind, tort, M=M, seed=seed)
    scale = (L / _polyline_len(P)) if L is not None else (sep / float(np.linalg.norm(P[-1] - P[0])))
    P = P * scale
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    S = np.r_[0.0, np.cumsum(seg)]
    T = np.gradient(P, S, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    kappa = np.linalg.norm(np.gradient(T, S, axis=0), axis=1)
    kappa[:2] = kappa[2]; kappa[-2:] = kappa[-3]          # one-sided end stencils are noisy
    kmax = float(kappa.max())
    return Curve(kind, P, float(S[-1]), float(np.linalg.norm(P[-1] - P[0])), _tort_of(P),
                 (1.0 / kmax) if kmax > 0 else math.inf, kappa, S)


def curve_discretize(c: Curve, n, diam):
    """Arc-length compartments taken from the 3-D polyline (plus the chord lengths for reference)."""
    s_edges = np.linspace(0.0, c.S[-1], n + 1)
    ds = np.diff(s_edges)
    nodes = np.c_[[np.interp(s_edges, c.S, c.P[:, k]) for k in range(3)]].T
    chord = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    return ds, np.full(n, diam), chord


def torus_factor(a, Rc):
    """R_bent / R_straight for azimuthal current in a torus sector with circular cross-section.

    Exact solution of Laplace's equation (potential linear in the azimuth):
        G = (sigma/theta) * iint dA / r = (sigma/theta) * 2 pi (Rc - sqrt(Rc^2 - a^2))
    so  R_bent / R_straight = a^2 / (2 Rc (Rc - sqrt(Rc^2 - a^2)))  ~  1 - a^2 / (4 Rc^2).
    Valid for Rc > a.  Own derivation, checked by quadrature in the tests; not from the source.
    """
    Rc = np.asarray(Rc, dtype=float)
    out = np.full(Rc.shape, np.nan)
    ok = Rc > a
    big = Rc > 1e4 * a
    out[ok & big] = 1.0
    m = ok & ~big
    out[m] = a ** 2 / (2 * Rc[m] * (Rc[m] - np.sqrt(Rc[m] ** 2 - a ** 2)))
    return out


def local_torus_estimate(c: Curve, diam):
    """Arc-length average of the local torus factor: an ESTIMATE of the 3-D curvature
    correction that 1-D cable theory omits (ignores torsion and curvature gradients)."""
    a = diam / 2
    with np.errstate(divide="ignore"):
        Rc = np.where(c.kappa > 0, 1.0 / np.maximum(c.kappa, 1e-300), np.inf)
    f = torus_factor(a, np.where(np.isinf(Rc), 1e9, Rc))
    if np.any(np.isnan(f)):
        return float("nan")      # tube would self-intersect (Rc <= a): estimate undefined
    return float(integrate.trapezoid(f, c.S) / c.S[-1])


# --------------------------------------------------------------------------
# Compartmental assembly (shared by cable and diffusion: same Laplacian)
# --------------------------------------------------------------------------

def assemble(ds, d_mid, head_diam, dend_diam, dend_len, n_dend):
    """Node 0 = head, 1..n = neck, n+1..n+n_dend = dendrite (spine at centre node).

    Returns the geometric link matrix Kgeo (units m: sum of A/ds 'conductances'),
    membrane areas, volumes and the junction index.  Electrical axial conductance
    matrix = Kgeo / rho ; diffusive exchange matrix = D * Kgeo.
    Head and dendrite are treated as radially isopotential / well mixed.
    """
    n = len(ds)
    if n_dend % 2 == 0:
        raise ValueError("n_dend must be odd so the spine sits on a compartment centre")
    A = math.pi * (np.asarray(d_mid) / 2) ** 2
    q = np.asarray(ds) / A                              # per-compartment int ds/A
    dx = dend_len / n_dend
    Ad = math.pi * (dend_diam / 2) ** 2
    N = 1 + n + n_dend
    jn = 1 + n + n_dend // 2
    rows, cols, vals = [], [], []

    def link(i, j, g):
        rows.extend([i, j, i, j]); cols.extend([i, j, j, i]); vals.extend([g, g, -g, -g])

    link(0, 1, 1.0 / (q[0] / 2))
    for i in range(1, n):
        link(i, i + 1, 1.0 / (q[i - 1] / 2 + q[i] / 2))
    link(n, jn, 1.0 / (q[-1] / 2))
    for k in range(n_dend - 1):
        link(1 + n + k, 2 + n + k, Ad / dx)
    Kgeo = sp.csc_matrix((vals, (rows, cols)), shape=(N, N))
    area = np.r_[math.pi * head_diam ** 2, math.pi * np.asarray(d_mid) * np.asarray(ds), np.full(n_dend, math.pi * dend_diam * dx)]
    vol = np.r_[math.pi * head_diam ** 3 / 6, A * np.asarray(ds), np.full(n_dend, Ad * dx)]
    return Kgeo, area, vol, jn, float(q.sum())


def integrate_linear(Mdiag, K, segments, u0, dt, rec):
    """M du/dt = -K u + b, piecewise-constant b.  Backward Euler restart at the start of each
    forcing segment, BDF2 afterwards (L-stable start, 2nd order in smooth stretches)."""
    Md = sp.diags(Mdiag / dt)
    lu1 = spla.splu((Md + K).tocsc())
    lu2 = spla.splu((1.5 * Md + K).tocsc())
    m_dt = Mdiag / dt
    u = u0.astype(float).copy()
    ts = [segments[0][0]]; out = [u[rec].copy()]; tot = [float(Mdiag @ u)]
    for (t0, t1, b) in segments:
        ns = (t1 - t0) / dt
        if abs(ns - round(ns)) > 1e-6:
            raise ValueError(f"segment [{t0},{t1}] is not a whole number of steps of {dt}")
        ns = int(round(ns))
        up = u
        for k in range(ns):
            if k == 0:
                un = lu1.solve(m_dt * u + b)
            else:
                un = lu2.solve(m_dt * (2 * u - 0.5 * up) + b)
            up, u = u, un
            ts.append(t0 + (k + 1) * dt); out.append(u[rec].copy()); tot.append(float(Mdiag @ u))
    return np.array(ts), np.array(out), np.array(tot)


def exact_linear(Mdiag, K, segments, u0, times, rec):
    """Exact solution of the semi-discrete system via the generalized eigenproblem K v = lam M v."""
    lam, V = linalg.eigh(K.toarray(), np.diag(Mdiag))
    lam = np.clip(lam, 0.0, None)
    a = V.T @ (Mdiag * u0)
    times = np.asarray(times); out = np.zeros((len(times), len(rec)))
    filled = np.zeros(len(times), bool)
    for (t0, t1, b) in segments:
        f = V.T @ b
        def modal(tau):
            e = np.exp(-lam * tau)
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.where(lam * tau > 1e-12, -np.expm1(-lam * tau) / np.where(lam > 0, lam, 1.0), tau)
            return a * e + f * g
        sel = (~filled) & (times <= t1 + 1e-15)
        for i in np.where(sel)[0]:
            out[i] = V[rec] @ modal(times[i] - t0)
        filled |= sel
        a = modal(t1 - t0)
    return out


# --------------------------------------------------------------------------
# Experiments on one spine
# --------------------------------------------------------------------------

def _first_crossing(t, y, level):
    idx = np.where(y <= level)[0]
    if len(idx) == 0 or idx[0] == 0:
        return float("nan")
    i = idx[0]
    return float(t[i - 1] + (y[i - 1] - level) * (t[i] - t[i - 1]) / (y[i - 1] - y[i]))


def electrical(p: Params, ds, d_mid, dt=None, exact=False, keep_trace=False):
    """Voltage response (relative to rest) to the standardized current pulse into the head."""
    dt = p.dt_e if dt is None else dt
    Kgeo, area, vol, jn, q = assemble(ds, d_mid, p.head_diam, p.dend_diam, p.dend_len_e, p.n_dend_e)
    G = (Kgeo / p.rho + sp.diags(area / p.Rm)).tocsc()
    C = area * p.Cm
    N = len(C)
    b_on = np.zeros(N); b_on[0] = p.I_amp
    b0 = np.zeros(N)
    segs = [(0.0, p.t_on, b0), (p.t_on, p.t_on + p.t_dur, b_on), (p.t_on + p.t_dur, p.t_end_e, b0)]
    rec = [0, jn]
    if exact:
        t = np.arange(0, round(p.t_end_e / dt) + 1) * dt
        V = exact_linear(C, G, segs, np.zeros(N), t, rec)
    else:
        t, V, _ = integrate_linear(C, G, segs, np.zeros(N), dt, rec)
    i_end = int(round((p.t_on + p.t_dur) / dt))
    # DC quantities from one sparse solve each
    lu = spla.splu(G)
    v_h = lu.solve(b_on / p.I_amp)                     # unit current into head
    e_j = np.zeros(N); e_j[jn] = 1.0
    v_j = lu.solve(e_j)
    R_in_head, R_tr, R_dend_in = float(v_h[0]), float(v_h[jn]), float(v_j[jn])
    gs = p.g_syn
    Vh_syn = gs * p.E_syn * R_in_head / (1 + gs * R_in_head)       # DC conductance step
    m = dict(
        R_neck_discrete=p.rho * q,
        Vh_peak=float(V[:, 0].max()), Vd_peak=float(V[:, 1].max()),
        Vh_end=float(V[i_end, 0]), Vd_end=float(V[i_end, 1]),
        drop_end_over_I=float((V[i_end, 0] - V[i_end, 1]) / p.I_amp),
        head_dend_peak_ratio=float(V[:, 0].max() / V[:, 1].max()),
        R_in_head_DC=R_in_head, R_transfer_DC=R_tr, R_dend_in_DC=R_dend_in,
        dc_drop_over_I=R_in_head - R_tr,
        Vh_syn_DC=float(Vh_syn), Vd_syn_DC=float(Vh_syn * R_tr / R_in_head),
        syn_current_fraction=float(1 / (1 + gs * R_in_head)),
    )
    if keep_trace:
        m["_t"] = t; m["_Vh"] = V[:, 0]; m["_Vd"] = V[:, 1]
    return m


def diffusion(p: Params, ds, d_mid, dt=None, t_end=None, exact=False, keep_trace=False):
    """Equilibration after a unit concentration pulse confined to the head at t = 0."""
    Kgeo, area, vol, jn, q = assemble(ds, d_mid, p.head_diam, p.dend_diam, p.dend_len_d, p.n_dend_d)
    K = (p.D * Kgeo).tocsc()
    tau_int = vol[0] * q / p.D
    if t_end is None:
        t_end = p.diff_t_end_over_tau * tau_int
    if dt is None:
        dt = t_end / p.diff_steps
    N = len(vol)
    u0 = np.zeros(N); u0[0] = 1.0
    segs = [(0.0, t_end, np.zeros(N))]
    rec = [0, jn]
    if exact:
        t = np.arange(0, round(t_end / dt) + 1) * dt
        c = exact_linear(vol, K, segs, u0, t, rec)
        mass = np.full(len(t), vol[0])
    else:
        t, c, mass = integrate_linear(vol, K, segs, u0, dt, rec)
    c_inf = vol[0] / vol.sum()
    y = (c[:, 0] - c_inf) / (1 - c_inf)
    t_half = _first_crossing(t, y, 0.5); t_e = _first_crossing(t, y, math.exp(-1))
    sel = (y < 0.8) & (y > 0.2)
    tau_fit = float(-1.0 / np.polyfit(t[sel], np.log(y[sel]), 1)[0]) if sel.sum() >= 3 else float("nan")
    m = dict(
        tau_int=float(tau_int), t_half=t_half, t_e=t_e, tau_fit=tau_fit,
        t_e_over_tau_int=t_e / tau_int, c_inf=float(c_inf),
        c_dend_peak=float(c[:, 1].max()),
        mass0=float(mass[0]), mass_max_rel_err=float(np.max(np.abs(mass - mass[0])) / mass[0]),
        min_conc=float(c.min()), diff_dt=float(dt), diff_t_end=float(t_end),
        head_frac_at_end=float(y[-1]),
    )
    if keep_trace:
        m["_t"] = t; m["_ch"] = c[:, 0]; m["_cd"] = c[:, 1]
    return m


def run_spine(p: Params, neck: Neck, keep_trace=False, ds=None, d_mid=None):
    if ds is None:
        ds, d_mid = neck.discretize(p.n_neck)
    e = electrical(p, ds, d_mid, keep_trace=keep_trace)
    d = diffusion(p, ds, d_mid, keep_trace=keep_trace)
    out = dict(label=neck.label, L=neck.L, sep=neck.sep, tort=neck.tort, d0=neck.d0, dmin=neck.dmin,
               sigma=neck.sigma, s0_frac=neck.s0_frac,
               R_neck_analytic=neck.R_analytic(p.rho),
               tau_simple_VL_DA=math.pi * p.head_diam ** 3 / 6 * neck.L / (p.D * math.pi * (neck.d0 / 2) ** 2))
    out.update({k: v for k, v in e.items()}); out.update({("d" + k if k.startswith("_") else k): v for k, v in d.items()})
    return out


def public(row):
    return {k: v for k, v in row.items() if not k.startswith("_") and not k.startswith("d_")}


# --------------------------------------------------------------------------
# Experiment drivers
# --------------------------------------------------------------------------

BASE = Neck()
TORTS_A = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
DMINS_C = [100e-9, 80e-9, 60e-9, 50e-9, 40e-9, 30e-9, 20e-9]
SHAPES_B = [("straight", 1.0, 0), ("arc", 1.2, 0), ("arc", 1.5, 0), ("sine", 1.5, 0), ("helix", 1.5, 0),
            ("helix", 2.0, 0), ("helix", 3.0, 0), ("random", 1.5, 1), ("random", 2.0, 2), ("random", 2.5, 3)]
HELD_FIXED = {
    "A_arc_length_at_fixed_separation": dict(
        varied="tortuosity -> arc length L = tort * 0.8 um",
        held_fixed="endpoint separation 0.8 um; uniform 100 nm diameter; head; dendrite; rho, Rm, Cm, D; pulse",
        co_varies="neck membrane area and neck volume grow with L (not compensated)"),
    "B_bend_at_fixed_arc_length": dict(
        varied="3-D centre-line shape and tortuosity (1.0-3.0); endpoint separation = 1.2 um / tort",
        held_fixed="arc length 1.2 um; uniform 100 nm diameter (so area, volume, membrane area); everything else",
        co_varies="endpoint separation shrinks as the neck is bent (unavoidable at fixed L)"),
    "C_localized_constriction": dict(
        varied="minimum diameter of a gaussian constriction (sigma 50 nm) at mid-neck; also its width and position",
        held_fixed="arc length 1.2 um; tortuosity 1.5; endpoint separation 0.8 um; 100 nm diameter elsewhere; everything else",
        co_varies="neck volume and membrane area fall slightly inside the constriction"),
}


def exp_reproduce(p):
    R0 = ideal_cylinder_R(p.rho, 0.8e-6 * 1.5, 100e-9)
    rows = [dict(case="source 5.2: rho 1.5 ohm m, sep 0.8 um, tort 1.5, d 100 nm", L_um=1.2, d_nm=100, R_MOhm=R0 / 1e6, ratio=1.0, source_value="~229 MOhm"),
            dict(case="double length", L_um=2.4, d_nm=100, R_MOhm=ideal_cylinder_R(p.rho, 2.4e-6, 100e-9) / 1e6, ratio=ideal_cylinder_R(p.rho, 2.4e-6, 100e-9) / R0, source_value="2x"),
            dict(case="halve diameter", L_um=1.2, d_nm=50, R_MOhm=ideal_cylinder_R(p.rho, 1.2e-6, 50e-9) / 1e6, ratio=ideal_cylinder_R(p.rho, 1.2e-6, 50e-9) / R0, source_value="4x"),
            dict(case="both", L_um=2.4, d_nm=50, R_MOhm=ideal_cylinder_R(p.rho, 2.4e-6, 50e-9) / 1e6, ratio=ideal_cylinder_R(p.rho, 2.4e-6, 50e-9) / R0, source_value="8x")]
    return rows


def exp_A(p, keep_trace=False):
    return [run_spine(p, replace(BASE, tort=t, label=f"A tort={t:g}"), keep_trace=keep_trace) for t in TORTS_A]


def exp_B(p, L=1.2e-6, diam=100e-9):
    """Negative control (fixed arc length) and positive control (same shapes, fixed separation)."""
    rows = []
    for kind, tort, seed in SHAPES_B:
        for mode in ("fixed_arc_length", "fixed_separation"):
            c = make_curve(kind, tort, L=L, seed=seed) if mode == "fixed_arc_length" else make_curve(kind, tort, sep=0.8e-6, seed=seed)
            ds, dm, chord = curve_discretize(c, p.n_neck, diam)
            nk = Neck(sep=c.sep, tort=c.tort, d0=diam, dmin=diam, label=f"B {kind} tort={tort:g} {mode}")
            r = run_spine(p, nk, ds=ds, d_mid=dm)
            r.update(shape=kind, shape_seed=seed, mode=mode, arc_length=c.L, min_Rc=c.min_Rc,
                     tube_valid=bool(c.min_Rc > diam / 2), chord_sum_over_L=float(chord.sum() / c.L),
                     local_torus_factor=local_torus_estimate(c, diam))
            rows.append(r)
    return rows


def exp_C(p):
    rows = [run_spine(p, replace(BASE, dmin=d, label=f"C dmin={d*1e9:g}nm")) for d in DMINS_C]
    for r in rows: r["sweep"] = "dmin"
    for sg in (25e-9, 100e-9, 200e-9):
        r = run_spine(p, replace(BASE, dmin=40e-9, sigma=sg, label=f"C dmin=40nm sigma={sg*1e9:g}nm")); r["sweep"] = "width"; rows.append(r)
    for fr in (0.2, 0.8):
        r = run_spine(p, replace(BASE, dmin=40e-9, s0_frac=fr, label=f"C dmin=40nm at {fr:g}L")); r["sweep"] = "position"; rows.append(r)
    return rows


CURLY = Neck(tort=2.5, label="curly-uniform (tort 2.5, 100 nm)")
PINCHED = Neck(tort=1.05, dmin=30e-9, sigma=100e-9, label="straight-pinched (tort 1.05, 30 nm pinch)")


def exp_overwhelm(p, keep_trace=False):
    pair = [run_spine(p, CURLY, keep_trace=keep_trace), run_spine(p, PINCHED, keep_trace=keep_trace)]
    torts = np.linspace(1.0, 3.0, 41); dmins = np.linspace(20e-9, 100e-9, 41)
    grid = np.array([[replace(BASE, tort=t, dmin=d, sigma=PINCHED.sigma).R_analytic(p.rho) for t in torts] for d in dmins])
    return pair, dict(torts=torts, dmins=dmins, R=grid)


SENS_PARAMS = ["rho", "neck_L", "neck_d", "head_diam", "dend_diam", "Rm", "Cm", "D", "I_amp"]
SENS_OUTS = ["R_neck_discrete", "Vh_peak", "Vd_peak", "drop_end_over_I", "head_dend_peak_ratio", "Vd_syn_DC", "t_e"]


def _perturbed(p, neck, name, f):
    if name == "neck_L":
        return p, replace(neck, tort=neck.tort * f)       # separation fixed
    if name == "neck_d":
        return p, replace(neck, d0=neck.d0 * f, dmin=neck.dmin * f)
    return replace(p, **{name: getattr(p, name) * f}), neck


def exp_sensitivity(p, neck=BASE, h=0.05):
    """Elasticities d ln(output) / d ln(parameter), central differences at +-5 %."""
    rows = []
    for name in SENS_PARAMS:
        up = run_spine(*_perturbed(p, neck, name, 1 + h)); dn = run_spine(*_perturbed(p, neck, name, 1 - h))
        row = dict(parameter=name)
        for o in SENS_OUTS:
            row[o] = (math.log(up[o]) - math.log(dn[o])) / (math.log(1 + h) - math.log(1 - h))
        rows.append(row)
    return rows


def exp_convergence(p):
    """Mesh refinement (neck, dendrite) and time-step refinement against the exact semi-discrete solution."""
    neck = replace(BASE, dmin=40e-9, label="conv")       # non-uniform so the mesh matters
    rows = []
    Ra = neck.R_analytic(p.rho)
    for n in (15, 30, 60, 120, 240, 480):
        ds, dm = neck.discretize(n)
        e = electrical(p, ds, dm); d = diffusion(p, ds, dm, t_end=1.2, dt=1e-3)
        rows.append(dict(study="neck_mesh", h=neck.L / n, n=n, R_neck=e["R_neck_discrete"], R_rel_err_vs_quad=abs(e["R_neck_discrete"] - Ra) / Ra,
                         Vh_end=e["Vh_end"], Vd_peak=e["Vd_peak"], t_e=d["t_e"], mass_err=d["mass_max_rel_err"]))
    ds, dm = neck.discretize(p.n_neck)
    for nd in (25, 51, 101, 201, 401, 801):
        e = electrical(replace(p, n_dend_e=nd), ds, dm)
        rows.append(dict(study="dend_mesh_cable", h=p.dend_len_e / nd, n=nd, Vh_end=e["Vh_end"], Vd_peak=e["Vd_peak"]))
    for nd in (37, 75, 151, 301, 601, 1201):
        d = diffusion(replace(p, n_dend_d=nd), ds, dm, t_end=1.2, dt=1e-3)
        rows.append(dict(study="dend_mesh_diffusion", h=p.dend_len_d / nd, n=nd, t_e=d["t_e"], c_dend_peak=d["c_dend_peak"], mass_err=d["mass_max_rel_err"]))
    ex = electrical(p, ds, dm, exact=True)
    for dt in (50e-6, 25e-6, 12.5e-6, 6.25e-6, 3.125e-6):
        e = electrical(p, ds, dm, dt=dt)
        rows.append(dict(study="dt_cable", h=dt, Vh_end=e["Vh_end"], Vd_peak=e["Vd_peak"],
                         err_Vh_end=abs(e["Vh_end"] - ex["Vh_end"]) / ex["Vh_end"], err_Vd_peak=abs(e["Vd_peak"] - ex["Vd_peak"]) / ex["Vd_peak"]))
    dx = diffusion(p, ds, dm, t_end=1.2, dt=0.5e-3, exact=True)
    for dt in (16e-3, 8e-3, 4e-3, 2e-3, 1e-3, 0.5e-3):
        d = diffusion(p, ds, dm, t_end=1.2, dt=dt)
        rows.append(dict(study="dt_diffusion", h=dt, t_e=d["t_e"], err_t_e=abs(d["t_e"] - dx["t_e"]) / dx["t_e"], mass_err=d["mass_max_rel_err"]))
    # observed order between successive refinements (factor 2)
    for study, key in (("neck_mesh", "R_neck"), ("neck_mesh", "Vh_end"), ("neck_mesh", "t_e"), ("dend_mesh_cable", "Vd_peak"),
                       ("dend_mesh_diffusion", "t_e"), ("dt_cable", "Vd_peak"), ("dt_diffusion", "t_e")):
        sub = [r for r in rows if r["study"] == study]
        q = [r[key] for r in sub]
        for i in range(2, len(sub)):
            a, b = abs(q[i - 2] - q[i - 1]), abs(q[i - 1] - q[i])
            sub[i]["order_" + key] = math.log2(a / b) if a > 0 and b > 0 else float("nan")
            sub[i]["delta_" + key] = b / abs(q[i])
    return rows


MC_SEEDS = list(range(8)); MC_N = 40


def exp_montecarlo(p, seeds=MC_SEEDS, n=MC_N):
    """Seeded populations of HYPOTHETICAL spines (ranges are arbitrary, not a biological prior)."""
    per_spine, per_seed = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(n):
            tort = rng.uniform(1.0, 3.0); sep = rng.uniform(0.3e-6, 1.2e-6); d0 = rng.uniform(80e-9, 200e-9)
            has_c = rng.random() < 0.5
            dmin = d0 * (rng.uniform(0.3, 1.0) if has_c else 1.0); sigma = rng.uniform(30e-9, 100e-9)
            nk = Neck(sep=sep, tort=tort, d0=d0, dmin=dmin, sigma=sigma, s0_frac=rng.uniform(0.2, 0.8), label=f"mc s{seed} #{i}")
            r = public(run_spine(p, nk)); r.update(seed=seed, idx=i, has_constriction=bool(has_c)); rows.append(r)
        per_spine.extend(rows)
        g = lambda k: np.array([r[k] for r in rows])
        R = g("R_neck_analytic")
        sr = lambda x, y: float(stats.spearmanr(x, y)[0])
        per_seed.append(dict(seed=seed, n=n,
                             spearman_tort_R=sr(g("tort"), R), spearman_dmin_R=sr(g("dmin"), R), spearman_L_R=sr(g("L"), R),
                             spearman_tort_Vh_peak=sr(g("tort"), g("Vh_peak")), spearman_tort_t_e=sr(g("tort"), g("t_e")),
                             spearman_R_t_e=sr(R, g("t_e")), spearman_R_drop=sr(R, g("drop_end_over_I")),
                             r2_logR_on_logtort=float(np.corrcoef(np.log(g("tort")), np.log(R))[0, 1] ** 2),
                             r2_logR_on_logdmin=float(np.corrcoef(np.log(g("dmin")), np.log(R))[0, 1] ** 2),
                             median_R_MOhm=float(np.median(R) / 1e6), max_mass_err=float(g("mass_max_rel_err").max()),
                             max_abs_Vd_peak_dev=float(np.max(np.abs(g("Vd_peak") / np.median(g("Vd_peak")) - 1)))))
    return per_spine, per_seed


# --------------------------------------------------------------------------
# Validation checks (every check is recorded, pass or fail)
# --------------------------------------------------------------------------

def validate(p, res):
    checks = []

    def chk(name, value, tol, passed=None, note=""):
        ok = bool(abs(value) <= tol) if passed is None else bool(passed)
        checks.append(dict(check=name, value=float(value), tolerance=tol, passed=ok, note=note))

    R0 = res["reproduce"][0]["R_MOhm"]
    chk("reproduce_229_MOhm: |R - 229| MOhm", R0 - 229.0, 0.5, note=f"R = {R0:.4f} MOhm")
    for r, x in zip(res["reproduce"][1:], (2, 4, 8)):
        chk(f"scaling_table_{x}x: |ratio - {x}|", r["ratio"] - x, 1e-12)
    for r in res["A"] + res["C"]:
        chk(f"dc_R_discrete_vs_quad [{r['label']}] rel", r["R_neck_discrete"] / r["R_neck_analytic"] - 1, 2e-3)
        chk(f"dc_sim_drop_vs_analytic [{r['label']}] rel", r["dc_drop_over_I"] / r["R_neck_analytic"] - 1, 2e-3,
            note="simulated (V_head - V_dend)/I at DC; residual = neck membrane leak + mesh")
        chk(f"mass_conservation [{r['label']}] rel", r["mass_max_rel_err"], 1e-10)
    # closed form for a step constriction (independent of quad)
    L, d0, d1, w = 1.2e-6, 100e-9, 40e-9, 0.2e-6
    Rstep = p.rho * ((L - w) / (math.pi * (d0 / 2) ** 2) + w / (math.pi * (d1 / 2) ** 2))
    n = 120; edges = np.linspace(0, L, n + 1); mid = 0.5 * (edges[1:] + edges[:-1])
    dm = np.where((mid > 0.5e-6) & (mid < 0.7e-6), d1, d0)
    e = electrical(p, np.diff(edges), dm)
    chk("dc_step_constriction_closed_form rel", e["R_neck_discrete"] / Rstep - 1, 1e-12, note=f"R = {Rstep/1e6:.3f} MOhm")
    chk("dc_step_constriction_sim_drop rel", e["dc_drop_over_I"] / Rstep - 1, 2e-3)
    # negative control
    fixedL = [r for r in res["B"] if r["mode"] == "fixed_arc_length"]; fixedS = [r for r in res["B"] if r["mode"] == "fixed_separation"]
    for k in ("R_neck_discrete", "Vh_peak", "Vd_peak", "t_e", "drop_end_over_I"):
        v = np.array([r[k] for r in fixedL]); spread = float(v.max() / v.min() - 1)
        chk(f"negative_control_fixed_arc_length spread[{k}]", spread, 1e-9, note="10 shapes, tortuosity 1.0-3.0")
        v = np.array([r[k] for r in fixedS]); spread = float(v.max() / v.min() - 1)
        if k != "Vd_peak":
            chk(f"positive_control_fixed_separation spread[{k}] > 0.5", spread, 0.5, passed=spread > 0.5, note="same shapes must differ when arc length is allowed to change")
    # convergence
    cv = res["convergence"]
    last = lambda study, key: [r for r in cv if r["study"] == study and key in r][-1][key]
    o = [r["order_R_neck"] for r in cv if r["study"] == "neck_mesh" and "order_R_neck" in r and r["R_rel_err_vs_quad"] > 1e-12]
    chk("neck_mesh_order_R >= 2 (midpoint rule; smooth gaussian profile converges faster)", min(o), 0, passed=min(o) >= 1.8,
        note="first draft of this check expected ~2 and failed at 5-10: the expectation, not the solver, was wrong")
    chk("neck_mesh_R_rel_err_at_default_n", [r for r in cv if r["study"] == "neck_mesh" and r["n"] == p.n_neck][0]["R_rel_err_vs_quad"], 1e-9)
    chk("neck_mesh_last_delta_Vh_end", last("neck_mesh", "delta_Vh_end"), 1e-4)
    chk("neck_mesh_last_delta_t_e", last("neck_mesh", "delta_t_e"), 1e-3)
    chk("dend_mesh_cable_last_delta_Vd_peak", last("dend_mesh_cable", "delta_Vd_peak"), 1e-3)
    chk("dend_mesh_diffusion_last_delta_t_e", last("dend_mesh_diffusion", "delta_t_e"), 1e-3)
    d10 = [r for r in cv if r["study"] == "dt_cable"]
    chk("dt_cable_err_Vd_peak_at_finest", d10[-1]["err_Vd_peak"], 1e-4)
    chk("dt_cable_err_Vh_end_at_finest", d10[-1]["err_Vh_end"], 1e-4)
    chk("dt_cable_errors_decrease", 0, 0, passed=all(d10[i]["err_Vd_peak"] > d10[i + 1]["err_Vd_peak"] for i in range(len(d10) - 1)))
    dd = [r for r in cv if r["study"] == "dt_diffusion"]
    chk("dt_diffusion_err_t_e_at_finest", dd[-1]["err_t_e"], 1e-3)
    chk("dt_diffusion_errors_decrease", 0, 0, passed=all(dd[i]["err_t_e"] > dd[i + 1]["err_t_e"] for i in range(len(dd) - 1)))
    chk("montecarlo_mass_conservation", max(s["max_mass_err"] for s in res["mc_seed"]), 1e-10)
    chk("no_negative_concentration (min over A,C)", -min(r["min_conc"] for r in res["A"] + res["C"]), 1e-9)
    # source formula tau ~ V L / (D A): recorded as an approximation check (10 % band)
    for r in res["A"]:
        chk(f"source_tau_VL_DA_vs_sim [{r['label']}] rel", r["t_e"] / r["tau_simple_VL_DA"] - 1, 0.10,
            note="source 5.4 lumped estimate vs simulated 1/e time; expected to drift for short/wide necks")
    pair = res["overwhelm_pair"]
    chk("overwhelm: pinched (tort 1.05) R > curly (tort 2.5) R", 0, 0, passed=pair[1]["R_neck_analytic"] > pair[0]["R_neck_analytic"],
        note=f"{pair[1]['R_neck_analytic']/1e6:.1f} vs {pair[0]['R_neck_analytic']/1e6:.1f} MOhm")
    return checks


# --------------------------------------------------------------------------
# I/O helpers, trace replay
# --------------------------------------------------------------------------

def write_csv(path, rows):
    rows = [public(r) for r in rows]
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k: (repr(float(v)) if isinstance(v, float) else v) for k, v in r.items()})


def trace_payload(p, neck, stride_e=10, stride_d=4):
    r = run_spine(p, neck, keep_trace=True)
    arrays = dict(t_e=r["_t"][::stride_e], V_head=r["_Vh"][::stride_e], V_dend=r["_Vd"][::stride_e],
                  t_d=r["d_t"][::stride_d], c_head=r["d_ch"][::stride_d], c_dend=r["d_cd"][::stride_d])
    arrays = {k: [float(x) for x in v] for k, v in arrays.items()}
    digest = hashlib.sha256(json.dumps(arrays, sort_keys=True).encode()).hexdigest()
    return dict(description="Directly replayable trace: `python3 spine_neck.py replay <this file>` recomputes it from params+neck.",
                units=dict(t="s", V="V relative to rest", c="fraction of initial head concentration"),
                params=asdict(p), neck=asdict(neck), stride_e=stride_e, stride_d=stride_d,
                metrics={k: v for k, v in public(r).items()}, arrays=arrays, sha256_arrays=digest)


def replay(path, rtol=1e-9):
    old = json.load(open(path))
    new = trace_payload(Params(**old["params"]), Neck(**old["neck"]), old["stride_e"], old["stride_d"])
    worst = 0.0
    for k, v in old["arrays"].items():
        a, b = np.array(v), np.array(new["arrays"][k])
        if a.shape != b.shape:
            return dict(ok=False, reason=f"shape mismatch in {k}")
        worst = max(worst, float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-300)))
    return dict(ok=bool(worst <= rtol), max_rel_diff=worst, bit_identical=new["sha256_arrays"] == old["sha256_arrays"],
                sha256_saved=old["sha256_arrays"], sha256_replayed=new["sha256_arrays"])


def run_all(out, p=None, log=print, producer="companion script (spine_neck.py run)"):
    """Run every experiment, write per-experiment CSV/JSON into `out`, return results dict."""
    p = p or Params()
    os.makedirs(out, exist_ok=True)
    res, timing = {}, {}
    runlog = open(os.path.join(out, "run_log.jsonl"), "w")

    def stage(name, fn):
        t0 = time.perf_counter(); status, err = "ok", None
        try:
            val = fn()
        except Exception as ex:                       # failures are recorded, then re-raised
            status, err, val = "error", repr(ex), None
        timing[name] = time.perf_counter() - t0
        runlog.write(json.dumps(dict(stage=name, status=status, error=err, wall_s=round(timing[name], 3))) + "\n"); runlog.flush()
        log(f"[{status}] {name:14s} {timing[name]:6.2f} s")
        if err: raise RuntimeError(f"{name}: {err}")
        return val

    res["reproduce"] = stage("reproduce", lambda: exp_reproduce(p))
    res["A"] = stage("A", lambda: exp_A(p, keep_trace=True))
    res["B"] = stage("B", lambda: exp_B(p))
    res["C"] = stage("C", lambda: exp_C(p))
    res["overwhelm_pair"], res["overwhelm_grid"] = stage("overwhelm", lambda: exp_overwhelm(p, keep_trace=True))
    res["sensitivity"] = stage("sensitivity", lambda: exp_sensitivity(p))
    res["convergence"] = stage("convergence", lambda: exp_convergence(p))
    res["mc_spine"], res["mc_seed"] = stage("montecarlo", lambda: exp_montecarlo(p))
    res["checks"] = stage("validate", lambda: validate(p, res))
    for name in ("reproduce", "A", "B", "C", "overwhelm_pair", "sensitivity", "convergence", "mc_seed", "checks"):
        write_csv(os.path.join(out, f"{name}.csv"), res[name])
    os.makedirs(os.path.join(out, "per_seed"), exist_ok=True)
    for s in sorted({r["seed"] for r in res["mc_spine"]}):
        write_csv(os.path.join(out, "per_seed", f"seed_{s:02d}.csv"), [r for r in res["mc_spine"] if r["seed"] == s])
    g = res["overwhelm_grid"]
    table = np.vstack([np.r_[np.nan, g["torts"]], np.c_[g["dmins"] * 1e9, g["R"] / 1e6]])
    np.savetxt(os.path.join(out, "overwhelm_grid_R_MOhm.csv"), table, delimiter=",",
               header="first row = tortuosity, first column = dmin (nm), body = R_neck (MOhm)")
    json.dump(trace_payload(p, BASE), open(os.path.join(out, "trace_baseline.json"), "w"))
    nfail = sum(not c["passed"] for c in res["checks"])
    meta = dict(producer=producer, params=asdict(p), held_fixed=HELD_FIXED, timing_s=timing, total_s=sum(timing.values()),
                n_checks=len(res["checks"]), n_failed_checks=nfail, failed_checks=[c for c in res["checks"] if not c["passed"]],
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=__import__("scipy").__version__),
                mc_seeds=MC_SEEDS, mc_n_per_seed=MC_N)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    runlog.close()
    res["meta"] = meta
    log(f"checks: {len(res['checks']) - nfail}/{len(res['checks'])} passed; total {meta['total_s']:.1f} s; outputs in {out}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--out", default="results/script"); r.add_argument("--no-figures", action="store_true")
    q = sub.add_parser("replay"); q.add_argument("trace")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        res = run_all(a.out)
        if not a.no_figures:
            import matplotlib; matplotlib.use("Agg")
            import spine_plots
            spine_plots.all_figures(res, os.path.join(a.out, "figures"), stamp="companion script")
        return 0
    out = replay(a.trace); print(json.dumps(out, indent=1)); return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
