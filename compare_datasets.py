#!/usr/bin/env python3
"""Mouse (MICrONS) against human (H01) spine necks, measured by the same code and run through the same models (offline).

    python3 -W ignore compare_datasets.py run --a h01_data --b microns_data --out results/script/compare

What is compared: neck descriptors, and steady-state electrical / time-integrated diffusive outputs of each measured neck with identical
hypothetical head, dendrite, membrane, buffer and pump (geom_decomp.quick), so differences come from neck geometry only.
The two volumes differ in section thickness (33 vs 40 nm), cell selection and proofreading, so a difference between them is a difference
between two samples, not established as a species difference.
"""
import argparse, csv, json, math, os, sys, time
import numpy as np
from scipy import stats

import geom_decomp as gd, h01_model as hm

QUANT = (("L", 1e9, "path length (nm)"), ("c", 1e9, "end-to-end distance (nm)"), ("dbar", 1e9, "mean diameter (nm)"), ("dmin", 1e9, "minimum diameter (nm)"),
         ("beta", 1, "bottleneck depth (min / mean)"), ("cv", 1, "diameter variability (SD / mean)"), ("tort", 1, "tortuosity"), ("head_diam", 1e9, "head equivalent diameter (nm)"),
         ("R_neck", 1e-6, "neck resistance (MOhm)"), ("v_drop", 1, "voltage drop head->dendrite"), ("ca_retention", 1, "Ca retained in spine"), ("ca_dwell", 1e3, "head Ca dwell (ms)"))
KIND = dict(R_neck="electrical", v_drop="electrical", ca_retention="diffusive", ca_dwell="diffusive")
N_BOOT = 2000


def load(data):
    cand, sp_ = hm.load(data); meta = json.load(open(os.path.join(data, "fetch_meta.json")))
    rows = []
    for r, f in zip(sp_, gd.spine_factors(sp_)):
        q = gd.quick(r["_ds"], r["_d"])
        rows.append(dict(f, dmin=f["beta"] * f["dbar"], head_diam=r["head_diam_eq_nm"] * 1e-9, **{k: q[k] for k in gd.OUTS}))
    return dict(name=hm.SOURCES[meta.get("dataset", "h01")][0], species=hm.SOURCES[meta.get("dataset", "h01")][1], meta=meta, rows=rows, n_candidates=len(cand))


def phantom_bias(path):
    """Median measured / true ratios of the synthetic phantoms at this dataset's voxel size."""
    ok = [r for r in csv.DictReader(open(path)) if r["status"] == "ok"]
    g = lambda k: np.array([float(r[k]) for r in ok])
    return dict(L=float(np.median(g("ratio_L"))), dmin=float(np.median(g("ratio_dmin"))), tort=float(np.median(g("ratio_tort"))),
                dbar=float(np.median(np.sqrt(g("ratio_L") / g("ratio_I")))), R_neck=float(np.median(g("ratio_I"))), n=len(ok))


def _cluster_idx(cells, rng):
    cl = sorted(set(cells)); idx = {c: np.flatnonzero(np.array(cells) == c) for c in cl}
    return np.concatenate([idx[cl[k]] for k in rng.integers(0, len(cl), len(cl))])


def species_shapley(med_a, med_b):
    """ln(output of B's median neck / output of A's median neck) split among the five factors (fixed end-to-end distance convention)."""
    names, phi, total, _ = gd.shapley(med_b, med_a, "c")
    return names, phi, total


def run(a_dir, b_dir, out, phantoms_a=None, phantoms_b=None, log=print, producer="companion script (compare_datasets.py run)", seed=0):
    os.makedirs(out, exist_ok=True); t0 = time.time(); rng = np.random.default_rng(seed)
    A, B = load(a_dir), load(b_dir)
    col = lambda D, k: np.array([r[k] for r in D["rows"]]); cells = lambda D: [r["cell"] for r in D["rows"]]
    bias = {D["name"]: phantom_bias(p) for D, p in ((A, phantoms_a), (B, phantoms_b)) if p and os.path.exists(p)}
    summ = []
    for k, sc, lab in QUANT:
        x, y = col(A, k), col(B, k); ratio = float(np.median(y) / np.median(x))
        bs = np.array([np.median(y[rng.integers(0, len(y), len(y))]) / np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)])
        bc = np.array([np.median(y[_cluster_idx(cells(B), rng)]) / np.median(x[_cluster_idx(cells(A), rng)]) for _ in range(N_BOOT)])
        u = stats.mannwhitneyu(y, x, alternative="two-sided")
        row = dict(quantity=lab, kind=KIND.get(k, "geometry"), **{f"median_{A['name']}": float(np.median(x)) * sc, f"median_{B['name']}": float(np.median(y)) * sc},
                   ratio_B_over_A=ratio, spine_ci_lo=float(np.percentile(bs, 2.5)), spine_ci_hi=float(np.percentile(bs, 97.5)),
                   cell_ci_lo=float(np.percentile(bc, 2.5)), cell_ci_hi=float(np.percentile(bc, 97.5)),
                   prob_B_greater=float(u.statistic / (len(x) * len(y))), mannwhitney_p=float(u.pvalue))
        if len(bias) == 2 and k in bias[A["name"]]:
            row["ratio_after_phantom_bias_correction"] = ratio * bias[A["name"]][k] / bias[B["name"]][k]
        summ.append(row)

    # which factor carries the difference between the two median necks, and its uncertainty
    names = ["c", "dbar", "beta", "cv", "tort"]
    med = lambda D, idx=None: {k: float(np.median(col(D, k) if idx is None else col(D, k)[idx])) for k in names}
    _, phi, total = species_shapley(med(A), med(B))
    boots = []
    for _ in range(400):
        _, p_, t_ = species_shapley(med(A, _cluster_idx(cells(A), rng)), med(B, _cluster_idx(cells(B), rng))); boots.append(np.vstack([p_, t_[None]]))
    boots = np.array(boots)
    sh = []
    for io, o in enumerate(gd.OUTS):
        for j, k in enumerate(names + ["(all factors)"]):
            v = total[io] if j == 5 else phi[j, io]
            sh.append(dict(output=o, kind=gd.KIND[o], factor=gd.LABEL.get(k, k), ln_ratio=float(v), fold=math.exp(v),
                           cell_ci_lo=math.exp(np.percentile(boots[:, j, io], 2.5)), cell_ci_hi=math.exp(np.percentile(boots[:, j, io], 97.5))))

    # within-dataset variance shares, side by side
    side = []
    for D in (A, B):
        at = gd.attribute(D["rows"], "c"); s = gd.shares(at["phi"], at["total"]); bs, bc = gd.boot_shares(at["phi"], at["total"], cells(D), rng, 1000)
        for j, k in enumerate(at["names"]):
            for io, o in enumerate(gd.OUTS):
                side.append(dict(dataset=D["name"], output=o, kind=gd.KIND[o], factor=gd.LABEL[k], share=float(s[j, io]),
                                 cell_ci_lo=float(np.percentile(bc[:, j, io], 2.5)), cell_ci_hi=float(np.percentile(bc[:, j, io], 97.5))))
        D["_share_sum"] = float(np.abs(s.sum(0) - 1).max())

    checks = []
    def chk(name, value, tol, passed=None, note=""):
        checks.append(dict(check=name, value=float(value), tolerance=tol, passed=bool(abs(value) <= tol) if passed is None else bool(passed), note=note))
    chk("median-neck Shapley: attributions sum to ln(B / A), max abs", np.abs(phi.sum(0) - total).max(), 1e-10)
    for D in (A, B):
        chk(f"variance shares sum to 1 [{D['name']}]", D["_share_sum"], 1e-9)
        chk(f"analysed spines [{D['name']}] >= 200", len(D["rows"]), 200, passed=len(D["rows"]) >= 200)
        chk(f"cells contributing [{D['name']}] >= 8", len(set(cells(D))), 8, passed=len(set(cells(D))) >= 8)
    chk("same in-plane voxel size in both datasets (nm), difference", abs(A["meta"]["voxel_nm"][0] - B["meta"]["voxel_nm"][0]), 0)
    chk("section thickness differs (nm): recorded, not a failure", abs(A["meta"]["voxel_nm"][2] - B["meta"]["voxel_nm"][2]), 0, passed=True,
        note="measurement bias differs with section thickness; see the phantom-corrected ratios")
    for f, rows in (("summary", summ), ("median_neck_shapley", sh), ("variance_shares", side), ("checks", checks)):
        gd.write(os.path.join(out, f + ".csv"), rows)
    for D in (A, B):
        gd.write(os.path.join(out, f"necks_{D['name']}.csv"), D["rows"])
    failed = [c["check"] for c in checks if not c["passed"]]
    meta = dict(producer=producer, A=dict(name=A["name"], species=A["species"], n_spines=len(A["rows"]), n_cells=len(set(cells(A))), n_candidates=A["n_candidates"], voxel_nm=A["meta"]["voxel_nm"]),
                B=dict(name=B["name"], species=B["species"], n_spines=len(B["rows"]), n_cells=len(set(cells(B))), n_candidates=B["n_candidates"], voxel_nm=B["meta"]["voxel_nm"]),
                phantom_bias=bias, n_boot=N_BOOT, seed=seed, n_checks=len(checks), n_failed_checks=len(failed), failed_checks=failed, wall_s=round(time.time() - t0, 1),
                note="two samples measured by the same code; differences are not established as species differences (selection, proofreading and section thickness differ)")
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    log(f"compare: {A['name']} {len(A['rows'])} vs {B['name']} {len(B['rows'])} necks; checks {len(checks) - len(failed)}/{len(checks)} passed; {meta['wall_s']} s; outputs in {out}")
    return dict(A=A, B=B, summary=summ, shapley=sh, shares=side, checks=checks, meta=meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run"); a.add_argument("--a", default="h01_data"); a.add_argument("--b", default="microns_data"); a.add_argument("--out", default="results/script/compare")
    a.add_argument("--phantoms-a", default="results/script/h01/phantoms.csv"); a.add_argument("--phantoms-b", default="results/script/microns/phantoms.csv")
    a.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    res = run(args.a, args.b, args.out, args.phantoms_a, args.phantoms_b)
    if not args.no_figures:
        import spine_plots
        spine_plots.compare_figures(res, os.path.join(args.out, "figures"), stamp="companion script")
    sys.exit(1 if res["meta"]["n_failed_checks"] else 0)
