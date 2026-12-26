#!/usr/bin/env python3
"""Spine density (spines per um of dendrite) from the H01 and MICrONS segmentations.

    python3 -W ignore spine_density.py fetch --data h01_data        # NETWORK (anonymous HTTPS): download dendrite stretches and count; already run
    python3 -W ignore spine_density.py run --out results/script/density   # offline: phantoms, per-cell densities, uncertainty, checks

Sampling.  The neck cutouts are centred on a synapse, so counting spines in them would be biased upward (every box holds at least one).
Each stretch here is a new box displaced along the dendrite: from a neck cutout whose dendrite runs through the box, take the point where
the shaft leaves the box and move one box half-width further along the shaft direction.  The new box does not contain the source synapse.
Stretches closer than 4 um to an earlier one on the same cell are dropped.

Definitions (declared, not standard):
  shaft      = as in h01_spines: opening of the cell mask with a ball of radius r_open, keeping the largest opened component that crosses the box
               (touches the box boundary in exactly two places).  r_open is the largest of 220 ... 100 nm for which such a component exists.
  centreline = cheapest centre-seeking path through the opened core between its two boundary contacts, smoothed (150 nm); its length is the stretch length.
  protrusion = connected component of (cell minus shaft) that touches the shaft.
  spine      = protrusion that reaches at least MIN_LEN nm from the shaft surface and has at least MIN_VOL um^3, with its base (centroid of its contact
               with the shaft, projected on the centreline) at least MARGIN nm from both ends of the stretch.  Stubby bumps shorter than MIN_LEN are not counted.
  density    = spines / (stretch length - 2 * MARGIN).
Not counted by construction: spines that the segmentation left detached from the cell.  The result is a lower bound on the anatomical density.
"""
import argparse, csv, json, math, os, sys, time, traceback
import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

import h01_spines as hs, h01_reader as hr

S26 = np.ones((3, 3, 3), bool)
MIN_LEN, MIN_VOL, MARGIN = 300.0, 0.004, 300.0      # nm, um^3, nm
LEN_GRID = (200.0, 300.0, 400.0, 500.0)             # the count is also recorded at these length thresholds
HALF_NM = 2200.0                                    # stretch box half-width
MIN_SPAN = 2500.0                                   # nm of centreline needed
SMOOTH = 150.0
R0 = 60.0
MIN_PATCH = 4                                       # voxels (16 x 16 x section nm) for a contact patch to count as its own neck


def _fail(status, **kw):
    return dict(status=status, **kw)


def _path(core, edt, res):
    """Centre-seeking path through `core` between its two boundary contacts.  Returns (points in nm, n boundary contacts)."""
    shell = np.zeros(core.shape, bool)
    for ax in range(3):
        for sl in (0, -1):
            idx = [slice(None)] * 3; idx[ax] = sl; shell[tuple(idx)] = True
    lab, n = ndi.label(core & shell, S26)
    if n != 2:
        return None, n
    vox = np.argwhere(core); idx = -np.ones(core.shape, np.int64); idx[tuple(vox.T)] = np.arange(len(vox)); e = edt[tuple(vox.T)]
    rows, cols, w = [], [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                off = np.array((dx, dy, dz))
                if tuple(off) <= (0, 0, 0):
                    continue
                nb = vox + off; ok = np.all((nb >= 0) & (nb < core.shape), axis=1)
                j = np.full(len(vox), -1); j[ok] = idx[tuple(nb[ok].T)]; sel = j >= 0
                rows.append(np.nonzero(sel)[0]); cols.append(j[sel]); w.append(np.linalg.norm(off * res) * (1.0 + (R0 / (0.5 * (e[sel] + e[j[sel]]))) ** 2))
    g = sparse.csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(len(vox),) * 2)
    ends = []
    for k in (1, 2):
        v = np.argwhere(lab == k); ends.append(v[np.argmax(edt[tuple(v.T)])])
    s, t = idx[tuple(ends[0])], idx[tuple(ends[1])]
    dist, pred = csgraph.dijkstra(g, directed=False, indices=s, return_predecessors=True)
    if not np.isfinite(dist[t]):
        return None, n
    p = [t]
    while p[-1] != s:
        p.append(pred[p[-1]])
    pts = hs._resample(vox[p] * res, 16.0)
    if len(pts) > 5:
        pts = np.stack([ndi.gaussian_filter1d(pts[:, d], SMOOTH / 16.0, mode="nearest") for d in range(3)], 1)
    return pts, n


def count(mask, res=None, near=None, near_tol=1500.0, keep_masks=False):
    """mask: bool [x, y, z] box of one cell with a dendrite running through it.  Returns status, stretch length, spines and their descriptors."""
    res = np.array(hs.RES if res is None else res, float) * [2, 2, 1]
    m = mask[::2, ::2, :]
    if not m.any():
        return _fail("empty_box")
    edt = ndi.distance_transform_edt(m, sampling=res)
    last = _fail("no_shaft_through_box")
    for r_open in hs.R_OPEN:
        lab, n = ndi.label(edt >= r_open, S26)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        for k in np.argsort(sizes)[::-1][:3] + 1:
            core = lab == k
            pts, nc = _path(core, edt, res)
            if pts is None:
                if nc > 2 and last["status"] == "no_shaft_through_box":
                    last = _fail("branch_in_box", r_open_nm=r_open)
                continue
            if near is not None and np.linalg.norm(pts - near, axis=1).min() > near_tol:
                last = _fail("shaft_not_continuous", r_open_nm=r_open); continue      # a process crosses the box, but not the dendrite we were following
            L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            if L < MIN_SPAN:
                last = _fail("shaft_too_short", r_open_nm=r_open, length_nm=L); continue
            sh = (ndi.distance_transform_edt(~core, sampling=res) <= r_open + hs.SKIN) & m
            dsh = ndi.distance_transform_edt(~sh, sampling=res)
            plab, npro = ndi.label(m & ~sh, S26)
            s_arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]; tree = cKDTree(pts)
            touch = float(np.linalg.norm(res)) + 1e-6; spines = []
            for j, sl in enumerate(ndi.find_objects(plab), 1):
                sub = plab[sl] == j; d = dsh[sl][sub]
                if d.min() > touch:
                    continue                                    # not attached to this shaft (another process of the same cell)
                edge = any(s.start == 0 or s.stop == n_ for s, n_ in zip(sl, m.shape))
                clab, nct = ndi.label(sub & (dsh[sl] <= touch), S26)       # separate contact patches = separate necks of touching spines
                big = [c for c in range(1, nct + 1) if (clab == c).sum() >= MIN_PATCH] or [int(np.argmax(np.bincount(clab.ravel())[1:])) + 1]
                for q, c in enumerate(big):
                    base = (np.argwhere(clab == c) + [s.start for s in sl]).mean(0) * res; _, i = tree.query(base)
                    spines.append(dict(len_nm=float(d.max()), vol_um3=float(sub.sum() * res.prod() / 1e9) / len(big), s_nm=float(s_arc[i]), touches_box=bool(edge), first=q == 0))
            inner = [s for s in spines if MARGIN <= s["s_nm"] <= L - MARGIN and s["vol_um3"] >= MIN_VOL]
            out = dict(status="ok", r_open_nm=r_open, length_nm=L, counted_length_nm=L - 2 * MARGIN, shaft_diam_nm=float(2 * np.median(edt[core]) + 2 * r_open) if False else float(2 * edt[core].max()),
                       n_protrusions=len(spines), n_components=sum(s["len_nm"] >= MIN_LEN and s["first"] for s in inner), n_spines=sum(s["len_nm"] >= MIN_LEN for s in inner), n_touching_box=sum(s["touches_box"] and s["len_nm"] >= MIN_LEN for s in inner),
                       exit_a=pts[0], exit_b=pts[-1], dir_a=pts[0] - pts[min(20, len(pts) - 1)], dir_b=pts[-1] - pts[-min(21, len(pts))],
                       spine_len_nm=np.array([s["len_nm"] for s in inner]), spine_vol_um3=np.array([s["vol_um3"] for s in inner]), spine_s_nm=np.array([s["s_nm"] for s in inner]))
            if keep_masks:                                       # for pictures: [x/2, y/2, z] arrays; 1 = shaft, 2 = counted spine, 3 = other cell voxels
                cm = np.zeros(m.shape, np.uint8); cm[m] = 3; cm[sh] = 1
                for j, sl in enumerate(ndi.find_objects(plab), 1):
                    sub = plab[sl] == j; d = dsh[sl][sub]
                    if d.min() <= touch and d.max() >= MIN_LEN and sub.sum() * res.prod() / 1e9 >= MIN_VOL:
                        cm[sl][sub] = 2
                out["classes"] = cm; out["centreline_nm"] = pts
            for t in LEN_GRID:
                out[f"n_len{int(t)}"] = sum(s["len_nm"] >= t for s in inner)
            out["density_per_um"] = out["n_spines"] / (out["counted_length_nm"] / 1000.0)
            return out
    return last


def phantom(n_spines=8, shaft_r=350.0, seed=0, res=None, half_nm=HALF_NM, neck_len=(300.0, 1200.0), neck_d=(90.0, 220.0), head_r=(150.0, 320.0), stubby=0, bend=0.0):
    """Dendrite (cylinder, optionally gently bent) through the box with n_spines spines at random positions and angles, plus `stubby` bumps shorter than
    MIN_LEN that must not be counted.  Returns mask and truth (spines whose base lies in the counted part of the stretch)."""
    res = np.array(hs.RES if res is None else res, float); rng = np.random.default_rng(seed)
    full = tuple(int(2 * half_nm / r) + 1 for r in res)
    res = res * [2, 2, 1]; shape = ((full[0] + 1) // 2, (full[1] + 1) // 2, full[2])       # built on the 16 nm in-plane grid that count() uses, then repeated
    c0 = np.array(shape) * res / 2
    ax = rng.normal(size=3); ax[2] *= 0.5; ax /= np.linalg.norm(ax)
    u = np.cross(ax, [0, 0, 1.0]); u /= np.linalg.norm(u); v = np.cross(ax, u)
    t = np.linspace(-2.5 * half_nm, 2.5 * half_nm, 801); cl = c0 + np.outer(t, ax) + np.outer(bend * (t / half_nm) ** 2, u) + rng.uniform(-150, 150, 3)
    grid = np.stack(np.meshgrid(*[np.arange(n) * r for n, r in zip(shape, res)], indexing="ij"), -1).reshape(-1, 3)
    tree = cKDTree(cl); d, i = tree.query(grid); m = d <= shaft_r
    inside = np.all((cl >= 0) & (cl <= (np.array(shape) - 1) * res), axis=1); arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))]
    a0, a1 = arc[inside].min(), arc[inside].max(); n_true = 0
    for k in range(n_spines + stubby):
        s = rng.uniform(a0, a1); j = int(np.argmin(abs(arc - s))); phi = rng.uniform(0, 2 * math.pi); tilt = rng.uniform(-0.4, 0.4)
        nrm = math.cos(phi) * u + math.sin(phi) * v; nrm = nrm + tilt * ax; nrm /= np.linalg.norm(nrm)
        if k < n_spines:
            Ln, dn, rh = rng.uniform(*neck_len), rng.uniform(*neck_d), rng.uniform(*head_r)
        else:
            Ln, dn, rh = rng.uniform(40, 120), 200.0, 0.0
        root = cl[j]; tip = root + nrm * (shaft_r + Ln)
        seg = np.linspace(0, 1, 60)[:, None] * (tip - root) + root
        near = np.nonzero(np.linalg.norm(grid - 0.5 * (root + tip), axis=1) <= 0.5 * (shaft_r + Ln) + dn + rh * 2 + 50)[0]
        dd, _ = cKDTree(seg).query(grid[near]); m[near[dd <= dn / 2]] = True
        if rh:
            m[near[np.linalg.norm(grid[near] - (tip + nrm * rh), axis=1) <= rh]] = True
        if k < n_spines and a0 + MARGIN <= s <= a1 - MARGIN:
            n_true += 1
    m = np.repeat(np.repeat(m.reshape(shape), 2, 0), 2, 1)[:full[0], :full[1]]
    return m, dict(n_true=n_true, length_nm=float(a1 - a0), density_per_um=n_true / ((a1 - a0 - 2 * MARGIN) / 1000.0), shaft_r=shaft_r, n_placed=n_spines, stubby=stubby)


# ---------------------------------------------------------------- acquisition (network)
N_SRC, N_STEP, STEP_F, SEED = 10, 2, 1.5, 0
DS = dict(h01_data=("h01", (8.0, 8.0, 33.0)), microns_data=("microns", (8.0, 8.0, 40.0)))
COLS = ["stretch_id", "cell", "seg_id", "source_cand", "step", "cx", "cy", "cz", "status", "r_open_nm", "length_nm", "counted_length_nm", "shaft_diam_nm", "n_protrusions", "n_components",
        "n_spines", "n_touching_box", "n_len200", "n_len300", "n_len400", "n_len500", "density_per_um", "contains_source_synapse", "error"]


def _save(path, mask, lo):
    np.savez_compressed(path, bits=np.packbits(mask), shape=np.array(mask.shape), lo=np.asarray(lo))


def _load(path):
    z = np.load(path); shp = tuple(z["shape"])
    return np.unpackbits(z["bits"])[:int(np.prod(shp))].reshape(shp).astype(bool), z["lo"]


def _row(base, r):
    row = {**base, **{k: v for k, v in r.items() if k in COLS and not isinstance(v, np.ndarray)}}
    return {k: row.get(k, "") for k in COLS}


def chain(job):
    """One source neck cutout -> up to N_STEP displaced stretches walking away from the source synapse along the dendrite."""
    data, cand, seed = job
    name, res = DS[data]; res = np.array(res); hr.use(name); hs.set_res(res)
    import h01_fetch as hf
    rng = np.random.default_rng(seed); rows = []; half = np.ceil(HALF_NM / res).astype(int)
    seg = int(cand.get("seg_id") or cand["cell"]); post = np.array([int(cand[k]) for k in ("postx", "posty", "postz")])
    base = dict(cell=cand["cell"], seg_id=seg, source_cand=cand["cand_id"])
    try:
        mask, lo, _ = hf.load_cutout(os.path.join(data, "cutouts", cand["cand_id"] + ".npz"))
        r = count(mask)
    except Exception as e:
        r = _fail("error", error=repr(e))
    if r["status"] != "ok":
        return [_row({**base, "stretch_id": cand["cand_id"] + "_src", "step": 0}, _fail("source_" + r["status"], error=r.get("error", "")))]
    k = "ab"[rng.integers(2)]; exit_nm, d = r["exit_" + k], r["dir_" + k]
    for step in range(1, N_STEP + 1):
        d = d / np.linalg.norm(d); exit_abs = lo * res + exit_nm                       # nm in the volume
        c = np.round((exit_abs + STEP_F * HALF_NM * d) / res).astype(int); sid = f"{cand['cand_id']}_s{step}"
        b = {**base, "stretch_id": sid, "step": step, "cx": c[0], "cy": c[1], "cz": c[2]}
        try:
            f = os.path.join(data, "stretches", sid + ".npz")
            if os.path.exists(f):
                mask, lo = _load(f)
            else:
                mask, lo = hr.cutout_mask(c - half, c + half + 1, seg); _save(f, mask, lo)
            r = count(mask, near=exit_abs - lo * res)
        except Exception as e:
            r = _fail("error", error=repr(e) + " " + traceback.format_exc()[-300:])
        b["contains_source_synapse"] = int(np.all((post >= lo) & (post < lo + np.array(mask.shape)))) if r["status"] != "error" else ""
        rows.append(_row(b, r))
        if r["status"] != "ok":
            break
        np.savez_compressed(os.path.join(data, "stretch_spines", sid + ".npz"), len_nm=r["spine_len_nm"], vol_um3=r["spine_vol_um3"], s_nm=r["spine_s_nm"])
        ends = [(r["exit_a"], r["dir_a"]), (r["exit_b"], r["dir_b"])]                    # keep walking: leave by the end further from where we came in
        exit_nm, d = max(ends, key=lambda e: np.linalg.norm(e[0] - (exit_abs - lo * res)))
    return rows


def fetch(data, procs=8):
    from multiprocessing import Pool
    for d in ("stretches", "stretch_spines"):
        os.makedirs(os.path.join(data, d), exist_ok=True)
    cands = [c for c in csv.DictReader(open(os.path.join(data, "candidates.csv"))) if os.path.exists(os.path.join(data, "cutouts", c["cand_id"] + ".npz"))]
    rng = np.random.default_rng(SEED); jobs = []; cells = sorted({c["cell"] for c in cands})
    for cell in cells:                                   # a random order of this cell's neck cutouts; sources are tried in that order until N_SRC succeed
        cc = sorted((c for c in cands if c["cell"] == cell), key=lambda c: c["cand_id"]); order = rng.permutation(len(cc))
        jobs.append([(data, cc[i], int(rng.integers(2 ** 31))) for i in order])
    rows = []; t0 = time.time()
    with Pool(procs) as pool:
        pos = [0] * len(cells); good = [0] * len(cells)
        while any(g < N_SRC and p < len(j) for g, p, j in zip(good, pos, jobs)):
            batch = []
            for i, j in enumerate(jobs):
                need = N_SRC - good[i]; take = j[pos[i]:pos[i] + need]; pos[i] += len(take); batch += [(i, t) for t in take]
            for (i, _), rr in zip(batch, pool.map(chain, [t for _, t in batch], chunksize=1)):
                rows += rr; good[i] += any(r["step"] == 1 and r["status"] == "ok" for r in rr)
            print(f"{data}: {len(rows)} rows, sources ok per cell {good}, {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(data, "stretches.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
    json.dump(dict(dataset=DS[data][0], seed=SEED, n_sources_per_cell=N_SRC, n_steps=N_STEP, step_factor=STEP_F, half_nm=HALF_NM, n_rows=len(rows), wall_s=round(time.time() - t0, 1),
                   fetched_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(os.path.join(data, "stretches_meta.json"), "w"), indent=1)

# ---------------------------------------------------------------- analysis (offline)
PH_CASES = ((0, 350.0, 0, 0.0), (4, 350.0, 0, 0.0), (10, 350.0, 4, 300.0), (20, 250.0, 0, 0.0), (10, 150.0, 0, 0.0), (30, 400.0, 6, 0.0), (15, 600.0, 5, 200.0))   # n spines, shaft radius, stubby bumps, bend
DEDUP_NM = 3000.0
N_BOOT = 2000


def _phantom_job(a):
    res, n, sr, st, bend, seed = a; hs.set_res(res)
    m, tr = phantom(n, sr, seed, stubby=st, bend=bend); r = count(m)
    return dict(section_nm=res[2], n_placed=n, shaft_r_nm=sr, n_stubby=st, bend_nm=bend, seed=seed, status=r["status"], n_true=tr["n_true"], n_counted=r.get("n_spines", ""),
                n_components=r.get("n_components", ""), true_length_nm=tr["length_nm"], length_nm=r.get("length_nm", ""), true_density_per_um=tr["density_per_um"], density_per_um=r.get("density_per_um", ""))


def phantoms(procs=8):
    from multiprocessing import Pool
    jobs = [(res, *c, seed) for res in ((8.0, 8.0, 33.0), (8.0, 8.0, 40.0)) for c in PH_CASES for seed in range(3)]
    with Pool(procs) as p:
        return p.map(_phantom_job, jobs, chunksize=1)


def load(data):
    data = data.rstrip('/')
    """Stretch table with numbers parsed and duplicates (centre within DEDUP_NM of an earlier accepted stretch of the same cell) marked."""
    res = np.array(DS[os.path.basename(data)][1]); rows = []; kept = {}
    for r in csv.DictReader(open(os.path.join(data, "stretches.csv"))):
        for k in COLS[4:8] + COLS[9:23]:
            r[k] = float(r[k]) if r[k] not in ("", None) else float("nan")
        if r["status"] == "ok":
            c = np.array([r["cx"], r["cy"], r["cz"]]) * res; prev = kept.setdefault(r["cell"], [])
            if any(np.linalg.norm(c - p) < DEDUP_NM for p in prev):
                r["status"] = "duplicate_of_earlier_stretch"
            else:
                prev.append(c)
        rows.append(r)
    return rows


def _dens(rows, key="n_spines"):
    L = sum(r["counted_length_nm"] for r in rows) / 1000.0
    return sum(r[key] for r in rows) / L if L else float("nan")


def summarise(rows, rng, n_boot=N_BOOT, key="n_spines"):
    """Density per cell (spines / counted length over that cell's stretches), the mean over cells, and a two-level bootstrap (cells, then stretches)."""
    ok = [r for r in rows if r["status"] == "ok"]; cells = sorted({r["cell"] for r in ok}); by = {c: [r for r in ok if r["cell"] == c] for c in cells}
    per = np.array([_dens(by[c], key) for c in cells]); boot = np.empty(n_boot); bpool = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(len(cells), size=len(cells)); rs = [[by[cells[i]][j] for j in rng.integers(len(by[cells[i]]), size=len(by[cells[i]]))] for i in pick]
        boot[b] = np.mean([_dens(x, key) for x in rs]); bpool[b] = _dens([r for x in rs for r in x], key)
    return dict(n_cells=len(cells), n_stretches=len(ok), length_um=sum(r["counted_length_nm"] for r in ok) / 1000.0, n_spines=int(sum(r[key] for r in ok)),
                mean_of_cells=float(per.mean()), ci_lo=float(np.percentile(boot, 2.5)), ci_hi=float(np.percentile(boot, 97.5)), pooled=_dens(ok, key),
                pooled_ci_lo=float(np.percentile(bpool, 2.5)), pooled_ci_hi=float(np.percentile(bpool, 97.5)), cell_min=float(per.min()), cell_median=float(np.median(per)), cell_max=float(per.max()),
                between_cell_sd=float(per.std(ddof=1)) if len(per) > 1 else float("nan"))


def run(out, datasets=("h01_data", "microns_data"), figures=True, producer="companion script (spine_density.py)", ph=None, log=print):
    t0 = time.time(); os.makedirs(out, exist_ok=True); rng = np.random.default_rng(SEED)
    ph = phantoms() if ph is None else ph
    checks = []
    def chk(name, value, tol, passed=None, note=""):
        checks.append(dict(check=name, value=float(value), tolerance=tol, passed=bool(abs(value) <= tol) if passed is None else bool(passed), note=note))
    rec = {}
    for sec in sorted({p["section_nm"] for p in ph}):
        pp = [p for p in ph if p["section_nm"] == sec]; tag = f"{int(sec)} nm sections"
        chk(f"phantoms {tag}: every stretch measured", sum(p["status"] != "ok" for p in pp), 0)
        chk(f"phantoms {tag}: bare dendrites give zero spines", sum(p["n_counted"] for p in pp if p["n_placed"] == 0), 0)
        chk(f"phantoms {tag}: stretch length error (worst, fraction)", max(abs(p["length_nm"] / p["true_length_nm"] - 1) for p in pp), 0.05)
        sp_ = [p for p in pp if p["n_true"] > 0]; ratio = sum(p["n_counted"] for p in sp_) / sum(p["n_true"] for p in sp_); rec[sec] = ratio
        chk(f"phantoms {tag}: counted / true spines, all cases pooled", ratio - 1, 0.15, note="negative = undercount (touching spines merge)")
        lowd = [p for p in sp_ if p["true_density_per_um"] <= 2.6]
        chk(f"phantoms {tag}: worst count error at <= 2.6 spines/um (spines)", max(abs(p["n_counted"] - p["n_true"]) for p in lowd), 2)
        chk(f"phantoms {tag}: stubby bumps not counted (overcount, spines)", max(p["n_counted"] - p["n_true"] for p in pp), 1)
    stretches, cells, summ, sens, steps, status = [], [], [], [], [], []
    for data in datasets:
        name, res = DS[data]; rows = load(data); ok = [r for r in rows if r["status"] == "ok"]
        for r in rows:
            stretches.append(dict(dataset=name, **r))
        for st in sorted({r["status"] for r in rows}):
            status.append(dict(dataset=name, status=st, n=sum(r["status"] == st for r in rows)))
        for c in sorted({r["cell"] for r in rows}):
            cr = [r for r in ok if r["cell"] == c]
            cells.append(dict(dataset=name, cell=c, n_rows=sum(r["cell"] == c for r in rows), n_stretches=len(cr), length_um=sum(r["counted_length_nm"] for r in cr) / 1000.0, n_spines=int(sum(r["n_spines"] for r in cr)),
                              density_per_um=_dens(cr), median_shaft_diam_nm=float(np.median([r["shaft_diam_nm"] for r in cr])) if cr else float("nan")))
        s = summarise(rows, rng); s_corr = {k: s[k] / rec[res[2]] for k in ("mean_of_cells", "ci_lo", "ci_hi")}
        summ.append(dict(dataset=name, **s, phantom_recovery=rec[res[2]], mean_of_cells_phantom_corrected=s_corr["mean_of_cells"], corrected_ci_lo=s_corr["ci_lo"], corrected_ci_hi=s_corr["ci_hi"]))
        for t in LEN_GRID:
            q = summarise(rows, rng, 400, f"n_len{int(t)}"); sens.append(dict(dataset=name, variant=f"protrusion length >= {int(t)} nm", density=q["mean_of_cells"], ci_lo=q["ci_lo"], ci_hi=q["ci_hi"]))
        q = summarise(rows, rng, 400, "n_components"); sens.append(dict(dataset=name, variant="touching spines counted once (components)", density=q["mean_of_cells"], ci_lo=q["ci_lo"], ci_hi=q["ci_hi"]))
        q = summarise([{**r, "n_uncut": r["n_spines"] - r["n_touching_box"]} for r in rows], rng, 400, "n_uncut"); sens.append(dict(dataset=name, variant="without protrusions cut by the box (may be branches)", density=q["mean_of_cells"], ci_lo=q["ci_lo"], ci_hi=q["ci_hi"]))
        for stp in sorted({r["step"] for r in ok}):
            q = summarise([r for r in rows if r["step"] == stp], rng, 400); steps.append(dict(dataset=name, step=int(stp), n_stretches=q["n_stretches"], density=q["mean_of_cells"], ci_lo=q["ci_lo"], ci_hi=q["ci_hi"]))
        chk(f"{name}: all sampled cells have a measured stretch", len({r["cell"] for r in rows}) - s["n_cells"], 0)
        chk(f"{name}: no stretch contains its source synapse", sum(r["contains_source_synapse"] == 1 for r in ok), 0)
        chk(f"{name}: every row has a status; none silently dropped", sum(not r["status"] for r in rows), 0)
        chk(f"{name}: no download or measurement errors", sum(r["status"] == "error" for r in rows), 0)
        chk(f"{name}: at least 100 um of dendrite counted", s["length_um"], 100, passed=s["length_um"] >= 100)
        chk(f"{name}: spines counted equals sum of per-cell counts", s["n_spines"] - sum(c["n_spines"] for c in cells if c["dataset"] == name), 0)
        chk(f"{name}: density positive and below 10 per um", s["mean_of_cells"], 10, passed=0 < s["mean_of_cells"] < 10)
        chk(f"{name}: walking a second box further does not change density (step 2 - step 1, relative)", (steps[-1]["density"] - steps[-2]["density"]) / s["mean_of_cells"] if len(steps) >= 2 and steps[-1]["dataset"] == steps[-2]["dataset"] == name else 0, 0.35,
            note="a large positive or negative value would mean the box next to the source synapse is not representative")
    for f, rows in (("stretches", stretches), ("cells", cells), ("summary", summ), ("sensitivity", sens), ("by_step", steps), ("status_counts", status), ("phantoms", ph), ("checks", checks)):
        with open(os.path.join(out, f + ".csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    failed = [c["check"] for c in checks if not c["passed"]]
    meta = dict(producer=producer, seed=SEED, n_boot=N_BOOT, min_len_nm=MIN_LEN, min_vol_um3=MIN_VOL, margin_nm=MARGIN, half_nm=HALF_NM, dedup_nm=DEDUP_NM, n_checks=len(checks), n_failed_checks=len(failed),
                failed_checks=failed, wall_s=round(time.time() - t0, 1))
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    res = dict(stretches=stretches, cells=cells, summary=summ, sens=sens, steps=steps, status=status, phantoms=ph, checks=checks, meta=meta)
    if figures:
        import spine_plots as sp
        sp.density_figures(res, os.path.join(out, "figures"), stamp=producer)
    for s in summ:
        log(f"{s['dataset']}: {s['mean_of_cells']:.2f} spines/um (95% {s['ci_lo']:.2f}-{s['ci_hi']:.2f}), {s['n_spines']} spines on {s['length_um']:.0f} um, {s['n_stretches']} stretches, {s['n_cells']} cells")
    log(f"density: checks {len(checks) - len(failed)}/{len(checks)} passed; {meta['wall_s']} s; outputs in {out}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fetch"); a.add_argument("--data", required=True); a.add_argument("--procs", type=int, default=8)
    a = sub.add_parser("run"); a.add_argument("--out", default="results/script/density"); a.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    if args.cmd == "fetch":
        fetch(args.data, args.procs)
    else:
        res = run(args.out, figures=not args.no_figures); sys.exit(1 if res["meta"]["n_failed_checks"] else 0)
