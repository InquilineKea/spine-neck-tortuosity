#!/usr/bin/env python3
"""Geometry decomposition for spine necks: which geometric factor moves which signal?

Five factors describe a neck (all computed along arc length s):
  L     path (arc) length                       [alternative parametrisation: end-to-end distance c = L / tort]
  dbar  mean diameter
  beta  bottleneck depth  = minimum diameter / mean diameter      (bottleneck diameter = beta * dbar)
  cv    diameter variability = SD of diameter / mean diameter     (diameter variance = (cv * dbar)^2)
  tort  tortuosity = L / end-to-end distance

Matched synthetic neck: d(x) = d_min + h |x|^k on x in [-1, 1] (a centred pinch).  Its mean, minimum and SD are
  mean = d_min + h/(k+1),  SD = h k / ((k+1) sqrt(2k+1)),  so  k = r^2 + r sqrt(r^2+1) with r = SD/(mean - d_min),  h = (mean - d_min)(k+1).
Any (L, dbar, beta < 1, cv > 0) is therefore reachable, and tortuosity only sets the end-to-end distance: in a 1-D model it
cannot change anything at fixed L (kept as a factor so that this is shown, not assumed).

Outputs (steady-state / time-integrated, each from one tridiagonal solve; see quick()):
  electrical  R_neck, v_drop = 1 - V_dend/V_head for current into the head, Rin_head = head depolarisation per unit current
  diffusive   ca_retention = fraction of a Ca2+ load pumped out inside the spine (1 - fraction reaching the dendrite),
              ca_escape = 1 - ca_retention, ca_dwell = time-integrated head Ca2+ per unit load x buffered head volume (s)
All electrical / buffer / pump parameters are the hypothetical values of spine_neck.Params and spine_biophys.BioParams.
"""
import argparse, csv, itertools, json, math, os, sys, time
from dataclasses import asdict, replace
import numpy as np
from scipy import integrate
from scipy.linalg import solve_banded

import spine_neck as sn, spine_biophys as sb

P = sn.Params()
B = sb.BioParams()
N_NECK = 201           # odd, so one compartment midpoint sits exactly on the pinch
FACTORS = ("L", "dbar", "beta", "cv", "tort")
LABEL = dict(L="path length", c="end-to-end distance", dbar="mean diameter", beta="bottleneck depth (d_min / d_mean)", cv="diameter variability (SD / mean)", tort="tortuosity")
ELEC = ("R_neck", "v_drop", "Rin_head")
DIFF = ("ca_retention", "ca_escape", "ca_dwell")
OUTS = ELEC + DIFF
KIND = {**{k: "electrical" for k in ELEC}, **{k: "diffusive" for k in DIFF}}
N_BOOT = 2000


# ------------------------------------------------------------------ synthetic matched neck
def shape_k(beta, cv):
    r = cv / (1.0 - beta)
    return r * r + r * math.sqrt(r * r + 1.0)


def profile(L, dbar, beta, cv, n=N_NECK):
    """Midpoint-discretised matched neck: ds [m], d [m] (symmetric, so head -> dendrite order does not matter)."""
    ds = np.full(n, L / n)
    if beta >= 1.0 or cv <= 0.0:
        return ds, np.full(n, dbar)
    k = shape_k(beta, cv); dmin = beta * dbar; h = (dbar - dmin) * (k + 1.0)
    x = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    return ds, dmin + h * np.abs(x) ** k


def profile_R_exact(rho, L, dbar, beta, cv):
    """rho * int ds / A for the continuous matched neck (adaptive quadrature)."""
    if beta >= 1.0 or cv <= 0.0:
        return 4 * rho * L / (math.pi * dbar ** 2)
    k = shape_k(beta, cv); dmin = beta * dbar; h = (dbar - dmin) * (k + 1.0)
    val, _ = integrate.quad(lambda x: 1.0 / (dmin + h * x ** k) ** 2, 0.0, 1.0, epsabs=0, epsrel=1e-12, limit=400, points=[1e-6, 1e-3, 0.05])
    return 4 * rho * L / math.pi * val


def descriptors(ds, d, tort):
    L = float(ds.sum()); dbar = float((d * ds).sum() / L); sd = math.sqrt(float(((d - dbar) ** 2 * ds).sum() / L))
    return dict(L=L, dbar=dbar, beta=float(d.min()) / dbar, cv=sd / dbar, tort=float(tort))


# ------------------------------------------------------------------ fast steady-state solver
def _dend_load(dend_diam, dend_len, n_dend, k_axial, k_leak):
    """Input conductance of the discrete sealed-end dendrite seen from its centre compartment (same discretisation as sn.assemble)."""
    dx = dend_len / n_dend; g = k_axial * math.pi * dend_diam ** 2 / 4 / dx; lk = k_leak * math.pi * dend_diam * dx
    ab = np.zeros((3, n_dend)); ab[0, 1:] = -g; ab[2, :-1] = -g
    ab[1, :] = lk + 2 * g; ab[1, 0] -= g; ab[1, -1] -= g
    e = np.zeros(n_dend); e[n_dend // 2] = 1.0
    return 1.0 / solve_banded((1, 1), ab, e)[n_dend // 2]


_LOADS = {}
def loads(p, b):
    key = (p.dend_diam, p.dend_len_e, p.n_dend_e, p.rho, p.Rm, p.dend_len_d, p.n_dend_d, b.D_ca, b.kappa_mob, b.D_buf, b.gamma)
    if key not in _LOADS:
        Deff = b.D_ca + b.kappa_mob * b.D_buf
        _LOADS[key] = (_dend_load(p.dend_diam, p.dend_len_e, p.n_dend_e, 1 / p.rho, 1 / p.Rm), _dend_load(p.dend_diam, p.dend_len_d, p.n_dend_d, Deff, b.gamma))
    return _LOADS[key]


def _ladder(q, area_neck, head_area, k_axial, k_leak, G_load):
    """Head + neck + junction ladder with unit input at the head.  Returns potentials x (head, neck..., junction) and leak conductances."""
    n = len(q)
    g = np.empty(n + 1); g[0] = 1.0 / (q[0] / 2); g[1:n] = 2.0 / (q[:-1] + q[1:]); g[n] = 1.0 / (q[-1] / 2); g *= k_axial
    leak = np.r_[k_leak * head_area, k_leak * area_neck, G_load]
    ab = np.zeros((3, n + 2)); ab[0, 1:] = -g; ab[2, :-1] = -g
    ab[1, :] = leak; ab[1, :-1] += g; ab[1, 1:] += g
    e = np.zeros(n + 2); e[0] = 1.0
    return solve_banded((1, 1), ab, e), leak


def quick(ds, d, p=P, b=B):
    A = math.pi * d ** 2 / 4; q = ds / A; an = math.pi * d * ds; ha = math.pi * p.head_diam ** 2
    Ge, Gc = loads(p, b)
    x, _ = _ladder(q, an, ha, 1 / p.rho, 1 / p.Rm, Ge)
    Deff = b.D_ca + b.kappa_mob * b.D_buf
    c, leak = _ladder(q, an, ha, Deff, b.gamma, Gc)
    esc = float(leak[-1] * c[-1]); ret = float((leak[:-1] * c[:-1]).sum())
    return dict(R_neck=p.rho * float(q.sum()), v_drop=float(1 - x[-1] / x[0]), Rin_head=float(x[0]), R_transfer=float(x[-1]),
                ca_retention=ret, ca_escape=esc, ca_dwell=float((1 + b.kappa) * math.pi * p.head_diam ** 3 / 6 * c[0]), ca_balance=ret + esc - 1.0)


def cylinder_analytic(L, d, p=P, b=B):
    """Closed-form steady-state solutions for a uniform cylindrical neck between the lumped head and the continuous sealed-end dendrite."""
    out = {}
    ha = math.pi * p.head_diam ** 2; A = math.pi * d ** 2 / 4
    for tag, ka, kl, dl in (("e", 1 / p.rho, 1 / p.Rm, p.dend_len_e), ("c", b.D_ca + b.kappa_mob * b.D_buf, b.gamma, p.dend_len_d)):
        lam = math.sqrt(ka * d / (4 * kl)); X = L / lam; Ginf = ka * A / lam
        lamd = math.sqrt(ka * p.dend_diam / (4 * kl)); GL = 2 * ka * math.pi * p.dend_diam ** 2 / 4 / lamd * math.tanh(dl / 2 / lamd)
        att = 1.0 / (math.cosh(X) + GL / Ginf * math.sinh(X))                       # junction / head
        Gin = Ginf * (GL + Ginf * math.tanh(X)) / (Ginf + GL * math.tanh(X))        # neck input conductance seen from the head
        x0 = 1.0 / (kl * ha + Gin)
        if tag == "e":
            out.update(R_neck=4 * p.rho * L / (math.pi * d ** 2), v_drop=1 - att, Rin_head=x0, R_transfer=x0 * att)
        else:
            esc = GL * att * x0
            out.update(ca_escape=esc, ca_retention=1 - esc, ca_dwell=(1 + b.kappa) * math.pi * p.head_diam ** 3 / 6 * x0)
    return out


def at(f, n=N_NECK, p=P, b=B):
    return quick(*profile(f["L"], f["dbar"], f["beta"], f["cv"], n), p, b)


def to_L(f, param):
    """param 'L': factors are (L, dbar, beta, cv, tort).  param 'c': first factor is the end-to-end distance, L = c * tort."""
    return f if param == "L" else {**f, "L": f["c"] * f["tort"]}


# ------------------------------------------------------------------ 2^5 factorial
def factorial(lo, hi, param="L", evaluate=None):
    names = [("c" if (k == "L" and param == "c") else k) for k in FACTORS]
    evaluate = evaluate or (lambda f: at(to_L(f, param)))
    runs = []
    for bits in itertools.product((0, 1), repeat=5):
        f = {k: (hi[k] if s else lo[k]) for k, s in zip(names, bits)}
        runs.append(dict(param=param, **{"lvl_" + k: s for k, s in zip(names, bits)}, **f, **{k: v for k, v in evaluate(f).items() if k in OUTS or k in ("Vh_epsp", "Vd_epsp", "epsp_drop", "ca_frac_escaped", "ca_frac_retained_t", "t_e")}))
    return names, runs


def effects(names, runs, outs):
    """Yates effects on ln(output): effect of a term = mean(ln y | product of signs = +) - mean(ln y | = -).  Also sum-of-squares shares."""
    S = np.array([[2 * r["lvl_" + k] - 1 for k in names] for r in runs], float)
    rows = []
    for o in outs:
        y = np.log(np.array([r[o] for r in runs])); tot = float(((y - y.mean()) ** 2).sum()); recon = np.full(len(y), y.mean())
        for order in range(1, 6):
            for combo in itertools.combinations(range(5), order):
                sgn = S[:, combo].prod(1); eff = float((sgn * y).mean() * 2)
                recon += eff / 2 * sgn
                rows.append(dict(param=runs[0]["param"], output=o, kind=KIND.get(o, "transient"), term=" x ".join(names[i] for i in combo), order=order,
                                 effect_ln=eff, fold=math.exp(eff), ss_share=float(len(y) * (eff / 2) ** 2 / tot) if tot > 0 else 0.0))
        rows.append(dict(param=runs[0]["param"], output=o, kind=KIND.get(o, "transient"), term="(reconstruction max abs error)", order=0, effect_ln=float(np.abs(recon - y).max()), fold=float("nan"), ss_share=float("nan")))
    return rows


# ------------------------------------------------------------------ per-spine Shapley attribution
_SUBSETS = list(itertools.product((0, 1), repeat=5))
_W = np.zeros((5, 32, 2))
for _j in range(5):
    for _i, _s in enumerate(_SUBSETS):
        if _s[_j] == 0:
            _k = sum(_s); _w = math.factorial(_k) * math.factorial(4 - _k) / math.factorial(5)
            _W[_j, _i, 0] = -_w; _W[_j, _SUBSETS.index(tuple(1 if t == _j else v for t, v in enumerate(_s))), 1] = _w


def shapley(spine, ref, param="L", n=N_NECK):
    """Attribution of ln(y_spine / y_ref) to the five factors, exact (all 32 hybrids between the reference neck and the spine)."""
    names = [("c" if (k == "L" and param == "c") else k) for k in FACTORS]
    V = np.empty((32, len(OUTS)))
    for i, s in enumerate(_SUBSETS):
        r = at(to_L({k: (spine[k] if t else ref[k]) for k, t in zip(names, s)}, param), n)
        V[i] = [math.log(r[o]) for o in OUTS]
    phi = np.einsum("ji,io->jo", _W[:, :, 0] + _W[:, :, 1], V)                 # [factor, output]
    one = np.array([V[_SUBSETS.index(tuple(int(t == j) for t in range(5)))] - V[0] for j in range(5)])   # one-at-a-time from the reference
    return names, phi, V[-1] - V[0], one


def spine_factors(sp_):
    rows = []
    for r in sp_:
        f = descriptors(r["_ds"], r["_d"], r["tort"]); f["c"] = f["L"] / f["tort"]; f.update(cand_id=r["cand_id"], cell=r["cell"])
        rows.append(f)
    return rows


def attribute(fac, param="L", n=N_NECK):
    names = [("c" if (k == "L" and param == "c") else k) for k in FACTORS]
    ref = {k: float(np.median([f[k] for f in fac])) for k in names}
    out = [shapley(f, ref, param, n) for f in fac]
    return dict(names=names, ref=ref, phi=np.array([o[1] for o in out]), total=np.array([o[2] for o in out]), one=np.array([o[3] for o in out]))


def shares(phi, total):
    """Share of Var(ln y) carried by each factor: Cov(phi_f, total) / Var(total).  Sums to 1 because sum_f phi_f = total."""
    t = total - total.mean(0); v = (t ** 2).mean(0)
    return ((phi - phi.mean(0)) * t[:, None, :]).mean(0) / v


def boot_shares(phi, total, cells, rng, n_boot=N_BOOT):
    n = len(total); cl = sorted(set(cells)); idx = {c: np.flatnonzero(np.array(cells) == c) for c in cl}
    a = np.empty((n_boot,) + phi.shape[1:]); c_ = np.empty_like(a)
    for b in range(n_boot):
        i = rng.integers(0, n, n); a[b] = shares(phi[i], total[i])
        j = np.concatenate([idx[cl[k]] for k in rng.integers(0, len(cl), len(cl))]); c_[b] = shares(phi[j], total[j])
    return a, c_


def measurement_model(phantoms):
    """Multiplicative error model (measured / true) per descriptor, from the synthetic-phantom table of the H01 measurement."""
    ok = [r for r in phantoms if r["status"] == "ok"]
    g = lambda k: np.array([float(r[k]) for r in ok])
    rL, rI, rm, rt = g("ratio_L"), g("ratio_I"), g("ratio_dmin"), g("ratio_tort")
    rd = np.sqrt(rL / rI)                                    # int ds/A ~ L / d^2  ->  implied ratio for the calibre
    st = lambda x: (float(np.log(x).mean()), float(np.log(x).std()))
    return dict(L=st(rL), dbar=st(rd), dmin=st(rm), tort=st(rt), n_phantoms=len(ok))


def perturb(fac, mm, rng):
    """One draw of 'true' descriptors given measured ones: divide by a random measured/true ratio (independent per spine and descriptor)."""
    out = []
    for f in fac:
        z = {k: math.exp(rng.normal(*mm[k])) for k in ("L", "dbar", "dmin", "tort")}
        L = f["L"] / z["L"]; dbar = f["dbar"] / z["dbar"]; dmin = f["beta"] * f["dbar"] / z["dmin"]; tort = max(1.0, f["tort"] / z["tort"])
        out.append(dict(f, L=L, dbar=dbar, beta=min(dmin / dbar, 0.98), tort=tort, c=L / tort))
    return out


# ------------------------------------------------------------------ checks
NS = (25, 51, 101, 201, 401, 801)


def convergence(p=P, b=B):
    rows = []
    cases = [("cylinder L=600nm d=150nm", dict(L=600e-9, dbar=150e-9, beta=1.0, cv=0.0)), ("cylinder L=1200nm d=100nm (source example)", dict(L=1.2e-6, dbar=100e-9, beta=1.0, cv=0.0)),
             ("cylinder L=2000nm d=60nm", dict(L=2e-6, dbar=60e-9, beta=1.0, cv=0.0)),
             ("pinched L=600nm d=220nm beta=0.65 cv=0.2", dict(L=600e-9, dbar=220e-9, beta=0.65, cv=0.2)), ("pinched L=900nm d=200nm beta=0.4 cv=0.3", dict(L=900e-9, dbar=200e-9, beta=0.4, cv=0.3))]
    for label, f in cases:
        cyl = f["beta"] >= 1.0
        # reference: closed form for cylinders (continuous neck AND continuous dendrite); for pinched necks a 16x finer neck mesh and exact quadrature for R
        for dend in ("default dendrite mesh", "8x finer dendrite mesh"):
            pp = p if dend.startswith("default") else replace(p, n_dend_e=8 * (p.n_dend_e - 1) + 1, n_dend_d=8 * (p.n_dend_d - 1) + 1)
            ref = cylinder_analytic(f["L"], f["dbar"], pp, b) if cyl else {**at(f, 12801, pp, b), "R_neck": profile_R_exact(pp.rho, f["L"], f["dbar"], f["beta"], f["cv"])}
            for n in NS:
                r = at(f, n, pp, b)
                rows.append(dict(case=label, reference="analytic cylinder" if cyl else "n=12801 (R: quadrature)", dendrite=dend, n_neck=n, **{"err_" + o: r[o] / ref[o] - 1 for o in OUTS}, ca_balance=r["ca_balance"], **{"val_" + o: r[o] for o in OUTS}))
    # dendrite-mesh refinement at a fine neck mesh, cylinders only, against the closed form
    for label, f in cases[:3]:
        for mult in (1, 2, 4, 8, 16):
            pp = replace(p, n_dend_e=mult * (p.n_dend_e - 1) + 1, n_dend_d=mult * (p.n_dend_d - 1) + 1)
            ref = cylinder_analytic(f["L"], f["dbar"], pp, b); r = at(f, 3201, pp, b)
            rows.append(dict(case=label, reference="analytic cylinder", dendrite=f"dendrite mesh x{mult} (neck n=3201)", n_neck=3201, dend_mult=mult,
                             **{"err_" + o: r[o] / ref[o] - 1 for o in OUTS}, ca_balance=r["ca_balance"], **{"val_" + o: r[o] for o in OUTS}))
    return rows


def transient_check(fac, sp_, rng, n_sub=40, p=P, b=None):
    """Time-domain runs (pulse / synapse, 3 s Ca run) against the steady-state solver on a random subset of measured necks."""
    import h01_model as hm
    b = hm.B if b is None else b
    rows = []
    for i in sorted(rng.choice(len(sp_), min(n_sub, len(sp_)), replace=False)):
        r = sp_[i]; ds, d = r["_ds"], r["_d"]
        e = sn.electrical(p, ds, d); s = sb.synaptic(p, b, ds, d, keep_trace=True); c = sb.calcium(p, b, ds, d, s["_t"], s["_IN"]); qk = quick(ds, d, p, b)
        rows.append(dict(cand_id=r["cand_id"], Rin_quick=qk["Rin_head"], Rin_full_DC=e["R_in_head_DC"], Rtr_quick=qk["R_transfer"], Rtr_full_DC=e["R_transfer_DC"],
                         v_drop_quick=qk["v_drop"], v_drop_pulse_end=1 - e["Vd_end"] / e["Vh_end"], epsp_drop_peak=1 - s["Vd_epsp"] / s["Vh_epsp"],
                         ca_escape_quick=qk["ca_escape"], ca_escape_transient=c["ca_frac_escaped"], ca_left_in_spine_at_end=c["ca_frac_left_in_spine"]))
    return rows


def transient_eval(f, param):
    """Full time-domain model on a matched synthetic neck (used for the 2^5 design only)."""
    import h01_model as hm
    g = to_L(f, param); ds, d = profile(g["L"], g["dbar"], g["beta"], g["cv"], P.n_neck)
    m = hm.model(ds, d)
    return dict(epsp_drop=1 - m["Vd_epsp"] / m["Vh_epsp"], Vh_epsp=m["Vh_epsp"], Vd_epsp=m["Vd_epsp"], ca_frac_escaped=m["ca_frac_escaped"], ca_frac_retained_t=1 - m["ca_frac_escaped"], t_e=m["t_e"])


def _teval(a):
    return transient_eval(*a)


def write(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys and not k.startswith("_")]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


# ------------------------------------------------------------------ driver
def run(data, out, phantoms=None, log=print, producer="companion script (geom_decomp.py run)", procs=8, seed=0):
    import h01_model as hm
    from multiprocessing import Pool
    os.makedirs(out, exist_ok=True); t0 = time.time(); rng = np.random.default_rng(seed)
    cand, sp_ = hm.load(data)
    dataset = json.load(open(os.path.join(data, "fetch_meta.json"))).get("dataset", "h01")
    if isinstance(phantoms, str):
        phantoms = list(csv.DictReader(open(phantoms)))
    fac = spine_factors(sp_); cells = [f["cell"] for f in fac]
    qt = lambda k, q: float(np.percentile([f[k] for f in fac], q))
    lo = {k: qt(k, 25) for k in FACTORS + ("c",)}; hi = {k: qt(k, 75) for k in FACTORS + ("c",)}
    checks = []
    def chk(name, value, tol, passed=None, note=""):
        checks.append(dict(check=name, value=float(value), tolerance=tol, passed=bool(abs(value) <= tol) if passed is None else bool(passed), note=note))

    # 1. matched synthetic counterfactuals: does the 4-number description reproduce the measured neck?
    match = []
    for r, f in zip(sp_, fac):
        qm = quick(r["_ds"], r["_d"]); qs = at(f); ds, d = profile(f["L"], f["dbar"], f["beta"], f["cv"]); g = descriptors(ds, d, f["tort"])
        match.append(dict(cand_id=f["cand_id"], cell=f["cell"], **{k: f[k] for k in FACTORS}, shape_k=shape_k(f["beta"], f["cv"]),
                          **{"measured_" + o: qm[o] for o in OUTS}, **{"synthetic_" + o: qs[o] for o in OUTS}, **{"ln_ratio_" + o: math.log(qs[o] / qm[o]) for o in OUTS},
                          **{"descr_err_" + k: g[k] / f[k] - 1 for k in ("L", "dbar", "beta", "cv")}))
    mg = lambda k: np.array([m[k] for m in match])
    fid = [dict(output=o, kind=KIND[o], median_ln_ratio=float(np.median(mg("ln_ratio_" + o))), rms_ln_ratio=float(np.sqrt((mg("ln_ratio_" + o) ** 2).mean())),
                p95_abs_ln_ratio=float(np.percentile(np.abs(mg("ln_ratio_" + o)), 95)), sd_ln_measured=float(np.log(mg("measured_" + o)).std()),
                r2_ln=float(1 - ((mg("ln_ratio_" + o)) ** 2).sum() / ((np.log(mg("measured_" + o)) - np.log(mg("measured_" + o)).mean()) ** 2).sum())) for o in OUTS]

    # 2. factorial designs (steady-state solver; and the time-domain model on the same 32 necks)
    fact_runs, fact_eff = [], []
    with Pool(procs) as pool:
        for param in ("L", "c"):
            names, runs = factorial(lo, hi, param)
            tr = pool.map(_teval, [({k: r[k] for k in names}, param) for r in runs])
            for r, t in zip(runs, tr):
                r.update(t)
            fact_runs += runs
            fact_eff += effects(names, runs, OUTS + ("epsp_drop", "Vh_epsp", "ca_frac_escaped", "ca_frac_retained_t", "t_e"))
    recon = max(r["effect_ln"] for r in fact_eff if r["order"] == 0)

    # 3. Shapley attribution on the measured sample, with uncertainty
    att = {param: attribute(fac, param) for param in ("L", "c")}
    share_rows, spine_rows = [], []
    boots = {}
    for param, a in att.items():
        sh = shares(a["phi"], a["total"]); bs, bc = boot_shares(a["phi"], a["total"], cells, rng); boots[param] = (bs, bc)
        inter = a["total"] - a["one"].sum(1)                                   # what one-at-a-time changes from the reference miss
        for j, k in enumerate(a["names"]):
            for io, o in enumerate(OUTS):
                share_rows.append(dict(param=param, output=o, kind=KIND[o], factor=k, share=float(sh[j, io]),
                                       spine_ci_lo=float(np.percentile(bs[:, j, io], 2.5)), spine_ci_hi=float(np.percentile(bs[:, j, io], 97.5)),
                                       cell_ci_lo=float(np.percentile(bc[:, j, io], 2.5)), cell_ci_hi=float(np.percentile(bc[:, j, io], 97.5)),
                                       mean_abs_phi=float(np.abs(a["phi"][:, j, io]).mean()), median_fold_q25_to_q75=float(math.exp(np.percentile(a["phi"][:, j, io], 75) - np.percentile(a["phi"][:, j, io], 25)))))
        for io, o in enumerate(OUTS):
            share_rows.append(dict(param=param, output=o, kind=KIND[o], factor="(interaction: total - sum of one-at-a-time effects)", share=float("nan"),
                                   mean_abs_phi=float(np.abs(inter[:, io]).mean()), rms_over_rms_total=float(np.sqrt((inter[:, io] ** 2).mean() / (a["total"][:, io] ** 2).mean()))))
        for i, f in enumerate(fac):
            spine_rows.append(dict(param=param, cand_id=f["cand_id"], cell=f["cell"], **{k: f[k] for k in a["names"]},
                                   **{f"phi_{k}.{o}": float(a["phi"][i, j, io]) for j, k in enumerate(a["names"]) for io, o in enumerate(OUTS)},
                                   **{f"total.{o}": float(a["total"][i, io]) for io, o in enumerate(OUTS)}, **{f"interaction.{o}": float(inter[i, io]) for io, o in enumerate(OUTS)}))

    # 4. measurement-error propagation (phantom-derived) on the shares
    mm = measurement_model(phantoms) if phantoms else None
    me_rows = []
    if mm:
        draws = {param: [] for param in att}
        for _ in range(40):
            pf = perturb(fac, mm, rng)
            for param in att:
                a = attribute(pf, param, n=101); draws[param].append(shares(a["phi"], a["total"]))
        for param in att:
            D = np.array(draws[param])
            for j, k in enumerate(att[param]["names"]):
                for io, o in enumerate(OUTS):
                    me_rows.append(dict(param=param, output=o, kind=KIND[o], factor=k, share_measured=float(shares(att[param]["phi"], att[param]["total"])[j, io]),
                                        share_error_model_median=float(np.median(D[:, j, io])), lo=float(np.percentile(D[:, j, io], 2.5)), hi=float(np.percentile(D[:, j, io], 97.5))))

    # 5. checks
    conv = convergence()
    cv_ = lambda sel, o: np.array([abs(r["err_" + o]) for r in conv if sel(r)])
    cyl = lambda n, dend: (lambda r: r["reference"] == "analytic cylinder" and r["n_neck"] == n and r["dendrite"].startswith(dend))
    chk("cylinder R_neck vs 4 rho L / (pi d^2), max rel (n=201)", cv_(cyl(N_NECK, "default"), "R_neck").max(), 1e-12)
    for o in OUTS[1:]:
        chk(f"cylinder {o} vs closed form, default meshes, max rel", cv_(cyl(N_NECK, "default"), o).max(), 5e-3, note="includes the dendrite-mesh error of the shared model")
        chk(f"cylinder {o} vs closed form, 16x finer dendrite mesh and neck n=3201, max rel", cv_(lambda r: r.get("dend_mult") == 16, o).max(), 2e-5)
    # observed orders from successive differences (no reference needed): neck mesh 51 -> 101 -> 201, dendrite mesh x1 -> x2 -> x4
    orders = []
    for case in dict.fromkeys(r["case"] for r in conv):
        for o in OUTS:
            v = {r["n_neck"]: r["val_" + o] for r in conv if r["case"] == case and r["dendrite"].startswith("default")}
            d1, d2 = abs(v[51] - v[101]), abs(v[101] - v[201])
            if d2 > 1e-8 * abs(v[201]):                      # below this the change is round-off (electrical outputs of a cylinder barely depend on the neck mesh)
                orders.append(dict(case=case, output=o, kind=KIND[o], mesh="neck", rel_change_coarse=d1 / abs(v[201]), rel_change_fine=d2 / abs(v[201]), order=math.log(d1 / d2) / math.log(101 / 51)))
            w = {r["dend_mult"]: r["val_" + o] for r in conv if r["case"] == case and "dend_mult" in r}
            if w:
                d1, d2 = abs(w[1] - w[2]), abs(w[2] - w[4])
                if d2 > 1e-13 * abs(w[4]):
                    orders.append(dict(case=case, output=o, kind=KIND[o], mesh="dendrite", rel_change_coarse=d1 / abs(w[4]), rel_change_fine=d2 / abs(w[4]), order=math.log2(d1 / d2)))
    for mesh in ("neck", "dendrite"):
        sm = [r["order"] for r in orders if r["case"].startswith("cylinder") and r["mesh"] == mesh]
        chk(f"{mesh}-mesh convergence order on cylinders (expect 2), min", min(sm), 1.8, passed=min(sm) > 1.8 and max(sm) < 2.2, note=f"max {max(sm):.2f}; {len(sm)} output x case pairs with a change above round-off")
    pm = [r["order"] for r in orders if not r["case"].startswith("cylinder")]
    chk("neck-mesh convergence order on pinched necks, min", min(pm), 1.5, passed=min(pm) > 1.5, note="the |x|^k cusp lowers the order below 2 for small k")
    pin = lambda r: r["reference"] != "analytic cylinder" and r["n_neck"] == N_NECK and r["dendrite"].startswith("default")
    chk(f"pinched necks: neck-mesh error at n={N_NECK}, max rel over outputs", max(cv_(pin, o).max() for o in OUTS), 5e-3, note="cusp of the |x|^k profile lowers the order; see convergence.csv")
    chk("Ca budget: retention + escape - 1, max abs (all runs)", max(max(abs(r["ca_balance"]) for r in conv), max(abs(quick(r["_ds"], r["_d"])["ca_balance"]) for r in sp_)), 1e-8)
    tc = transient_check(fac, sp_, rng)
    tg = lambda k: np.array([r[k] for r in tc])
    chk("fast solver vs full sparse model: head input resistance, max rel", np.abs(tg("Rin_quick") / tg("Rin_full_DC") - 1).max(), 1e-9)
    chk("fast solver vs full sparse model: transfer resistance, max rel", np.abs(tg("Rtr_quick") / tg("Rtr_full_DC") - 1).max(), 1e-9)
    chk("steady-state Ca escape vs 3 s time-domain run + Ca still in spine, max abs", np.abs(tg("ca_escape_quick") - tg("ca_escape_transient")).max(), 0.02,
        note="time-domain run stops at 3 s; remaining difference is Ca not yet cleared and the time step")
    chk("matched synthetic neck reproduces descriptors, max rel (L, mean, min/mean, SD/mean)", max(np.abs(mg("descr_err_" + k)).max() for k in ("L", "dbar", "beta", "cv")), 0.05, note="midpoint sampling of the pinch")
    chk("factorial: effects reconstruct all 32 responses, max abs ln error", recon, 1e-9)
    tz = max(abs(r["effect_ln"]) for r in fact_eff if r["param"] == "L" and r["order"] >= 1 and "tort" in r["term"].split(" x "))
    chk("negative control: every effect containing tortuosity at fixed path length", tz, 1e-12)
    for param, a in att.items():
        chk(f"Shapley efficiency [{param}]: sum of attributions = ln(spine / reference), max abs", np.abs(a["phi"].sum(1) - a["total"]).max(), 1e-9)
        chk(f"variance shares sum to 1 [{param}], max abs", np.abs(shares(a["phi"], a["total"]).sum(0) - 1).max(), 1e-9)
    chk("negative control: Shapley attribution to tortuosity at fixed path length, max abs", np.abs(att["L"]["phi"][:, 4, :]).max(), 1e-12)
    chk("matched synthetic vs measured neck: R_neck r^2 (ln)", [f["r2_ln"] for f in fid if f["output"] == "R_neck"][0], 0.9, passed=[f["r2_ln"] for f in fid if f["output"] == "R_neck"][0] > 0.9,
        note="how much of the measured-profile behaviour the five descriptors keep")

    write(os.path.join(out, "factors.csv"), fac); write(os.path.join(out, "matched.csv"), match); write(os.path.join(out, "match_fidelity.csv"), fid)
    write(os.path.join(out, "factorial_runs.csv"), fact_runs); write(os.path.join(out, "factorial_effects.csv"), fact_eff)
    write(os.path.join(out, "shapley_shares.csv"), share_rows); write(os.path.join(out, "shapley_spines.csv"), spine_rows)
    write(os.path.join(out, "convergence.csv"), conv); write(os.path.join(out, "convergence_orders.csv"), orders); write(os.path.join(out, "transient_check.csv"), tc)
    write(os.path.join(out, "checks.csv"), checks)
    if me_rows:
        write(os.path.join(out, "measurement_error_shares.csv"), me_rows)
    os.makedirs(os.path.join(out, "per_cell"), exist_ok=True)
    for c in sorted(set(cells)):
        write(os.path.join(out, "per_cell", f"cell_{c}.csv"), [r for r in spine_rows if r["cell"] == c])
    failed = [c["check"] for c in checks if not c["passed"]]
    meta = dict(producer=producer, n_spines=len(fac), n_cells=len(set(cells)), levels_lo=lo, levels_hi=hi, reference={p_: a["ref"] for p_, a in att.items()},
                n_neck=N_NECK, n_boot=N_BOOT, seed=seed, measurement_model=mm, params=asdict(P), bio_params=asdict(B),
                n_checks=len(checks), n_failed_checks=len(failed), failed_checks=failed, wall_s=round(time.time() - t0, 1),
                dataset=dataset,
                note=f"geometry descriptors from {hm.SOURCES[dataset][0]} measured necks; all electrical / buffer / pump parameters hypothetical; steady-state and time-integrated outputs")
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    log(f"decomposition: {len(fac)} spines; checks {len(checks) - len(failed)}/{len(checks)} passed; {meta['wall_s']} s; outputs in {out}")
    return dict(factors=fac, matched=match, fidelity=fid, factorial_runs=fact_runs, factorial_effects=fact_eff, shares=share_rows, spines=spine_rows,
                convergence=conv, orders=orders, transient=tc, checks=checks, me=me_rows, meta=meta, att=att, boots=boots)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run"); a.add_argument("--data", default="h01_data"); a.add_argument("--out", default="results/script/decomp")
    a.add_argument("--phantoms", default="results/script/h01/phantoms.csv"); a.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    res = run(args.data, args.out, phantoms=args.phantoms if os.path.exists(args.phantoms) else None)
    if not args.no_figures:
        import spine_plots
        spine_plots.decomp_figures(res, os.path.join(args.out, "figures"), stamp="companion script")
    sys.exit(1 if res["meta"]["n_failed_checks"] else 0)
