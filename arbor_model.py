#!/usr/bin/env python3
"""Measured spine necks on reconstructed dendritic arbors (offline).

    python3 -W ignore arbor_model.py run --arbors arbor_data --out results/script/arbor

Sections 2-15 attach every neck to one hypothetical straight dendrite (1 um diameter, sealed ends).  Here that dendrite is replaced by real
arbors: SWC reconstructions from the Allen Cell Types Database (human middle temporal gyrus, mouse primary visual cortex; arbor_fetch.py).
Each SWC segment is one compartment of a passive tree with the same hypothetical membrane, cytoplasm, buffer and pump parameters as before.
At sampled dendritic sites the tree gives two loads, electrical input conductance and steady-state Ca sink conductance, which replace the
straight-dendrite loads in geom_decomp's head + neck ladder; the tree also gives the transfer from each site to the soma.
Measured: arbor shape and reconstructed diameters (light microscopy; spines not included), neck geometry (H01 / MICrONS).  Hypothetical: everything else.
"""
import argparse, csv, json, math, os, sys, time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

import geom_decomp as gd, h01_model as hm

P, B = gd.P, gd.B
N_SITES = 40
H_MAX = 0.25e-6          # SWC segments (about 1 um) are split to this length: the Ca length constant on a thin dendrite is only 1-2 um
NECKS = dict(human_MTG="h01_data", mouse_VISp="microns_data")
E_OUT, D_OUT = ("v_drop", "Rin_head", "att_soma"), ("ca_retention", "ca_dwell")


def read_swc(path):
    """Soma and dendrites (SWC types 1, 3, 4) as arrays indexed 0..n-1 with parent index (-1 at the root).  Axon (type 2) is dropped."""
    raw = [ln.split() for ln in open(path) if ln.strip() and not ln.startswith("#")]
    rec = {int(r[0]): (int(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), int(r[6])) for r in raw}
    keep = [i for i, r in rec.items() if r[0] in (1, 3, 4)]; ix = {i: k for k, i in enumerate(keep)}
    typ = np.array([rec[i][0] for i in keep]); xyz = np.array([rec[i][1:4] for i in keep]) * 1e-6; rad = np.array([rec[i][4] for i in keep]) * 1e-6
    par = np.array([ix.get(rec[i][5], -1) for i in keep])
    return dict(typ=typ, xyz=xyz, rad=rad, par=par, n_axon_dropped=len(rec) - len(keep), n_orphans=int(((par < 0) & (typ != 1)).sum()))


def refine(t, hmax):
    """Split every segment into pieces no longer than hmax (linear interpolation of position and radius).  Original nodes keep their indices."""
    typ, xyz, rad, par = (list(t[key]) for key in ("typ", "xyz", "rad", "par"))
    for i in range(len(t["par"])):
        p = t["par"][i]
        if p < 0:
            continue
        k = int(math.ceil(np.linalg.norm(t["xyz"][i] - t["xyz"][p]) / hmax)); prev = p
        r0 = t["rad"][p] if t["typ"][p] != 1 else t["rad"][i]
        for j in range(1, k):
            f = j / k
            typ.append(t["typ"][i]); xyz.append(t["xyz"][p] * (1 - f) + t["xyz"][i] * f); rad.append(r0 * (1 - f) + t["rad"][i] * f)
            par.append(prev); prev = len(typ) - 1
        par[i] = prev
    return dict(t, typ=np.array(typ), xyz=np.array(xyz), rad=np.array(rad), par=np.array(par))


def segments(t, dscale=1.0):
    """Per non-root node: length to parent, mean radius of the segment (the soma radius is not used for a segment leaving the soma)."""
    c = np.flatnonzero(t["par"] >= 0); p = t["par"][c]
    ln = np.maximum(np.linalg.norm(t["xyz"][c] - t["xyz"][p], axis=1), 1e-9)
    r = np.where((t["typ"][p] == 1) & (t["typ"][c] != 1), t["rad"][c], 0.5 * (t["rad"][c] + t["rad"][p])) * dscale
    return c, p, ln, r


def tree_matrix(t, k_axial, k_leak, dscale=1.0):
    """Sparse steady-state operator: axial conductance k_axial * area / length between nodes, leak k_leak * membrane area (half of each adjacent segment;
    a soma node adds its sphere)."""
    n = len(t["par"]); c, p, ln, r = segments(t, dscale)
    g = k_axial * math.pi * r ** 2 / ln; half = 0.5 * k_leak * 2 * math.pi * r * ln
    leak = np.zeros(n); np.add.at(leak, c, half); np.add.at(leak, p, half)
    soma = np.flatnonzero(t["typ"] == 1); leak[soma] += k_leak * 4 * math.pi * t["rad"][soma] ** 2
    diag = leak.copy(); np.add.at(diag, c, g); np.add.at(diag, p, g)
    return sparse.csc_matrix((np.r_[diag, -g, -g], (np.r_[np.arange(n), c, p], np.r_[np.arange(n), p, c])), shape=(n, n))


def path_to_root(t):
    d = np.zeros(len(t["par"])); c, p, ln, _ = segments(t)
    seg = dict(zip(c, ln)); order = np.argsort(c)            # parents may follow children after refine(): walk explicitly
    for i in range(len(d)):
        j, s = i, 0.0
        while t["par"][j] >= 0:
            s += seg[j]; j = t["par"][j]
        d[i] = s
    return d


def site_loads(t, sites, p=P, b=B, dscale=1.0):
    """Electrical and Ca loads seen by a spine at each site, and the electrical transfer ratio from the site to the soma."""
    soma = int(np.flatnonzero(t["typ"] == 1)[0]) if (t["typ"] == 1).any() else int(np.flatnonzero(t["par"] < 0)[0])
    out = {}
    for tag, ka, kl in (("e", 1 / p.rho, 1 / p.Rm), ("c", b.D_ca + b.kappa_mob * b.D_buf, b.gamma)):
        lu = splu(tree_matrix(t, ka, kl, dscale)); z = np.zeros((len(sites), 2))
        for k, s in enumerate(sites):
            e = np.zeros(len(t["par"])); e[s] = 1.0; x = lu.solve(e); z[k] = x[s], x[soma]
        out["G" + tag] = 1.0 / z[:, 0]; out["k_soma_" + tag] = z[:, 1] / z[:, 0]; out["Z_soma_" + tag] = z[:, 1]
    return out


def on_site(ds, d, Ge, Gc, k_soma, p=P, b=B):
    """gd.quick with the straight-dendrite loads replaced by (Ge, Gc), plus attenuation from the head to the soma."""
    A = math.pi * d ** 2 / 4; q = ds / A; an = math.pi * d * ds; ha = math.pi * p.head_diam ** 2
    x, _ = gd._ladder(q, an, ha, 1 / p.rho, 1 / p.Rm, Ge)
    c, leak = gd._ladder(q, an, ha, b.D_ca + b.kappa_mob * b.D_buf, b.gamma, Gc)
    return dict(v_drop=float(1 - x[-1] / x[0]), Rin_head=float(x[0]), att_soma=float(1 - x[-1] * k_soma / x[0]), v_soma_per_A=float(x[-1] * k_soma),
                ca_retention=float((leak[:-1] * c[:-1]).sum()), ca_dwell=float((1 + b.kappa) * math.pi * p.head_diam ** 3 / 6 * c[0]))


def cable_swc(L, d, n, branch=None):
    """Synthetic trees for the analytic checks: an unbranched cylinder, or a parent that splits into two daughters obeying Rall's 3/2 rule."""
    typ, xyz, rad, par = [3], [(0.0, 0.0, 0.0)], [d / 2], [-1]
    for i in range(1, n + 1):
        typ.append(3); xyz.append((L * i / n, 0.0, 0.0)); rad.append(d / 2); par.append(i - 1)
    if branch:
        Ld, dd = branch; tip = n
        for sgn in (1, -1):
            prev = tip
            for i in range(1, n + 1):
                typ.append(3); xyz.append((L, sgn * Ld * i / n, 0.0)); rad.append(dd / 2); par.append(prev); prev = len(typ) - 1
    return dict(typ=np.array(typ), xyz=np.array(xyz), rad=np.array(rad), par=np.array(par))


def two_way(y):
    """Shares of var(y) from rows (necks), columns (sites) and their interaction, for a complete necks x sites table."""
    m = y.mean(); r = y.mean(1, keepdims=True) - m; c = y.mean(0, keepdims=True) - m; tot = ((y - m) ** 2).mean()
    return float((r ** 2).mean() / tot), float((c ** 2).mean() / tot), float(((y - m - r - c) ** 2).mean() / tot)


def run(arbors, out, log=print, producer="companion script (arbor_model.py run)", seed=0, necks=NECKS):
    os.makedirs(out, exist_ok=True); t0 = time.time(); rng = np.random.default_rng(seed)
    cells = list(csv.DictReader(open(os.path.join(arbors, "cells.csv")))); fmeta = json.load(open(os.path.join(arbors, "fetch_meta.json")))
    Ge0, Gc0 = gd.loads(P, B)
    neck = {g: [(r["cand_id"], r["_ds"], r["_d"]) for r in hm.load(d)[1]] for g, d in necks.items()}
    site_rows, cell_rows, pair = [], [], {g: [] for g in necks}; trees, raw = {}, {}
    for c in cells:
        t = read_swc(os.path.join(arbors, "swc", c["swc"])); raw[c["specimen__id"]] = t
        cidx, pidx, ln, r = segments(t); dend = np.isin(t["typ"][cidx], (3, 4))
        sites = np.sort(rng.choice(cidx[dend], N_SITES, replace=False, p=ln[dend] / ln[dend].sum()))          # uniform per unit dendritic length
        dist = path_to_root(t); rseg = dict(zip(cidx, r)); n_raw = len(t["par"])
        t = refine(t, H_MAX); trees[c["specimen__id"]] = t; L = site_loads(t, sites)
        for k, s in enumerate(sites):
            site_rows.append(dict(group=c["group"], cell=c["specimen__id"], node=int(s), swc_type=int(t["typ"][s]), path_to_soma_um=dist[s] * 1e6, diam_um=2 * rseg[s] * 1e6,
                                  Rin_site_MOhm=1e-6 / L["Ge"][k], Ge_over_straight=L["Ge"][k] / Ge0, Gc_over_straight=L["Gc"][k] / Gc0, k_soma=L["k_soma_e"][k]))
        cell_rows.append(dict(group=c["group"], cell=c["specimen__id"], layer=c["structure__layer"], n_nodes=n_raw, n_nodes_refined=len(t["par"]), median_segment_um=float(np.median(ln) * 1e6), max_segment_um=float(ln.max() * 1e6), n_axon_nodes_dropped=t["n_axon_dropped"], n_orphans=t["n_orphans"],
                              dendritic_length_um=float(ln[dend].sum() * 1e6), median_diam_um=float(np.median(2 * r[dend]) * 1e6), soma_radius_um=float(t["rad"][t["typ"] == 1].max() * 1e6),
                              Rin_soma_MOhm=1e-6 * float(site_loads(t, [int(np.flatnonzero(t["typ"] == 1)[0])])["Z_soma_e"][0]),
                              median_Rin_site_MOhm=float(np.median(1e-6 / L["Ge"])), median_Gc_over_straight=float(np.median(L["Gc"] / Gc0))))
        for cid, ds, d in neck[c["group"]]:
            for k in range(N_SITES):
                pair[c["group"]].append((cid, c["specimen__id"], k, on_site(ds, d, L["Ge"][k], L["Gc"][k], L["k_soma_e"][k])))
    straight = {g: {cid: gd.quick(ds, d) for cid, ds, d in neck[g]} for g in necks}

    summ, parts = [], []
    for g in necks:
        nn = len(neck[g]); ns = sum(c["group"] == g for c in cells) * N_SITES
        for o in E_OUT + D_OUT:
            y = np.array([x[3][o] for x in pair[g]]).reshape(ns // N_SITES, nn, N_SITES).transpose(1, 0, 2).reshape(nn, ns)        # necks x sites
            row = dict(group=g, output=o, kind="electrical" if o in E_OUT else "diffusive", n_necks=nn, n_sites=ns, median_on_arbor=float(np.median(y)), p05=float(np.percentile(y, 5)), p95=float(np.percentile(y, 95)))
            if o != "att_soma":
                y0 = np.array([straight[g][cid][o] for cid, _, _ in neck[g]])[:, None]; rr = y / y0
                row.update(median_on_straight=float(np.median(y0)), ratio_median=float(np.median(rr)), ratio_p05=float(np.percentile(rr, 5)), ratio_p95=float(np.percentile(rr, 95)))
            summ.append(row)
            a, b_, ab = two_way(np.log(y))
            parts.append(dict(group=g, output=o, kind=row["kind"], share_neck=a, share_site=b_, share_interaction=ab, sum=a + b_ + ab))

    # sensitivity of the loads to the reconstructed diameters (light microscopy; all diameters scaled together)
    sens = []
    for c in cells[::5]:
        t = trees[c["specimen__id"]]; sites = [r["node"] for r in site_rows if r["cell"] == c["specimen__id"]]; base = site_loads(t, sites)
        for sc in (0.75, 1.5):
            L = site_loads(t, sites, dscale=sc)
            sens.append(dict(cell=c["specimen__id"], group=c["group"], diameter_scale=sc, Ge_ratio_median=float(np.median(L["Ge"] / base["Ge"])), Gc_ratio_median=float(np.median(L["Gc"] / base["Gc"]))))

    checks = []
    def chk(name, value, tol, passed=None, note=""):
        checks.append(dict(check=name, value=float(value), tolerance=tol, passed=bool(abs(value) <= tol) if passed is None else bool(passed), note=note))
    for tag, ka, kl in (("electrical", 1 / P.rho, 1 / P.Rm), ("Ca", B.D_ca + B.kappa_mob * B.D_buf, B.gamma)):
        d, lam_ = 1e-6, None; lam = math.sqrt(ka * d / (4 * kl)); L = 1.5 * lam; Ginf = ka * math.pi * d ** 2 / 4 / lam
        key = "Ge" if tag == "electrical" else "Gc"
        errs = [abs(site_loads(cable_swc(L, d, n), [0])[key][0] / (Ginf * math.tanh(L / lam)) - 1) for n in (100, 200, 400)]
        chk(f"sealed cylinder input conductance vs analytic [{tag}], n=400", errs[2], 1e-4)
        chk(f"tree-mesh convergence order on the cylinder (expect 2) [{tag}]", math.log2(errs[0] / errs[1]) - 2, 0.2)
        # Rall: parent d, daughters d * 2^(-2/3), all sealed -> one cylinder of electrotonic length Lp/lam + Ld/lam_d.
        # The first daughter segment averages the parent and daughter radii (as for any SWC segment), so this converges at first order.
        dd = d * 2 ** (-2 / 3); lamd = math.sqrt(ka * dd / (4 * kl)); Lp, Ld = 0.6 * lam, 0.5 * lamd; ref = Ginf * math.tanh(Lp / lam + Ld / lamd)
        er = [abs(site_loads(cable_swc(Lp, d, n, branch=(Ld, dd)), [0])[key][0] / ref - 1) for n in (400, 800)]
        chk(f"Rall 3/2 branch = equivalent cylinder [{tag}], n=800", er[1], 3e-4)
        chk(f"Rall branch error halves when the mesh is halved (first order at the radius step) [{tag}]", er[0] / er[1] - 2, 0.3)
    t = cable_swc(P.dend_len_e, P.dend_diam, P.n_dend_e); mid = [P.n_dend_e // 2]
    chk("straight dendrite as a tree reproduces the electrical load of sections 2-15", site_loads(t, mid)["Ge"][0] / Ge0 - 1, 2e-2, note="node-centred tree vs compartment-centred cable")
    t = cable_swc(P.dend_len_d, P.dend_diam, P.n_dend_d)
    chk("straight dendrite as a tree reproduces the Ca load of sections 2-15", site_loads(t, [P.n_dend_d // 2])["Gc"][0] / Gc0 - 1, 2e-2, note="node-centred tree vs compartment-centred cable")
    t = trees[cells[0]["specimen__id"]]; s2 = [r["node"] for r in site_rows if r["cell"] == cells[0]["specimen__id"]][:2]
    lu = splu(tree_matrix(t, 1 / P.rho, 1 / P.Rm)); e = np.zeros((2, len(t["par"]))); e[0, s2[0]] = e[1, s2[1]] = 1; x = [lu.solve(v) for v in e]
    chk("reciprocity of transfer resistance on a real arbor, rel", x[0][s2[1]] / x[1][s2[0]] - 1, 1e-9)
    worst = {"Ge": 0.0, "Gc": 0.0}; coarse = {"Ge": 0.0, "Gc": 0.0}
    for c in cells[::5]:
        sites = [r["node"] for r in site_rows if r["cell"] == c["specimen__id"]]
        a = site_loads(trees[c["specimen__id"]], sites); b_ = site_loads(refine(raw[c["specimen__id"]], H_MAX / 2), sites); c_ = site_loads(raw[c["specimen__id"]], sites)
        for k in worst:
            worst[k] = max(worst[k], float(np.abs(b_[k] / a[k] - 1).max())); coarse[k] = max(coarse[k], float(np.abs(c_[k] / a[k] - 1).max()))
    chk("real arbors: electrical load changes when the 0.25 um mesh is halved, max rel", worst["Ge"], 1e-3)
    chk("real arbors: Ca load changes when the 0.25 um mesh is halved, max rel", worst["Gc"], 2e-2)
    chk("real arbors: Ca load error if SWC segments are used unsplit, max rel (reported, not a pass criterion)", coarse["Gc"], float("inf"), passed=True,
        note="why the trees are refined: the first run used raw segments")
    chk("variance partition sums to 1, max abs", max(abs(r["sum"] - 1) for r in parts), 1e-9)
    chk("orphan dendrite fragments in the reconstructions", sum(r["n_orphans"] for r in cell_rows), 0)
    chk("site-to-soma voltage ratio within [0, 1]", max(max(r["k_soma"] for r in site_rows) - 1, -min(r["k_soma"] for r in site_rows)), 0, passed=all(0 <= r["k_soma"] <= 1 + 1e-12 for r in site_rows))
    n0 = neck["human_MTG"][0] if "human_MTG" in neck else next(iter(neck.values()))[0]
    q0 = gd.quick(n0[1], n0[2]); q1 = on_site(n0[1], n0[2], Ge0, Gc0, 1.0)
    chk("ladder with the straight loads reproduces geom_decomp.quick, max rel", max(abs(q1[k] / q0[k] - 1) for k in ("v_drop", "Rin_head", "ca_retention", "ca_dwell")), 1e-12)

    for f, rows in (("sites", site_rows), ("cells", cell_rows), ("summary", summ), ("variance_partition", parts), ("diameter_sensitivity", sens), ("checks", checks)):
        gd.write(os.path.join(out, f + ".csv"), rows)
    failed = [c["check"] for c in checks if not c["passed"]]
    meta = dict(producer=producer, source=fmeta["source"], citation=fmeta["citation"], license=fmeta["license"], n_cells=len(cells), n_sites_per_cell=N_SITES,
                necks={g: dict(data=d, n=len(neck[g])) for g, d in necks.items()}, straight_Rin_MOhm=1e-6 / Ge0, seed=seed,
                n_checks=len(checks), n_failed_checks=len(failed), failed_checks=failed, wall_s=round(time.time() - t0, 1),
                note="arbor shape and diameters measured (Allen Cell Types reconstructions); neck geometry measured (H01, MICrONS); membrane, cytoplasm, buffer and pump parameters hypothetical; steady state")
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    log(f"arbors: {len(cells)} cells, {len(site_rows)} sites; checks {len(checks) - len(failed)}/{len(checks)} passed; {meta['wall_s']} s; outputs in {out}")
    return dict(sites=site_rows, cells=cell_rows, summary=summ, parts=parts, sens=sens, checks=checks, meta=meta, trees=trees)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run"); a.add_argument("--arbors", default="arbor_data"); a.add_argument("--out", default="results/script/arbor"); a.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(); res = run(args.arbors, args.out)
    if not args.no_figures:
        import spine_plots
        spine_plots.arbor_figures(res, os.path.join(args.out, "figures"), stamp="companion script")
    sys.exit(1 if res["meta"]["n_failed_checks"] else 0)
