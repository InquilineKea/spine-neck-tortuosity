"""Measure dendritic-spine neck geometry from voxel segmentations (H01 proofread cells, 8 x 8 x 33 nm voxels).

Pure numpy/scipy.  `measure()` works on any boolean cutout, so the same code is run on synthetic phantoms of
known geometry (`phantom()`), which is how its bias and noise at this voxel size are quantified.

Definitions (declared, not standard):
  shaft   = morphological opening of the cell mask with a ball of radius r_open, keeping only opened components that touch
            the cutout boundary (the dendrite runs through the box; a head does not).  r_open is the largest of
            220, 180, 150, 125, 100 nm for which the spine is a closed object attached to the shaft.
  spine   = connected component of (cell minus shaft) nearest to the annotated postsynaptic point.
  path    = cheapest path through the spine from the synapse to the shaft, cost-weighted towards the centre.
  A(s)    = volume of a 66 nm thick slab perpendicular to the smoothed path, connected to the path, divided by 66 nm.
  neck    = path from the shaft surface (s = 0) to the first point past the narrowest section where the equivalent
            diameter exceeds the geometric mean of the narrowest and the widest (head) diameters.
  tortuosity = neck arc length / straight distance between the neck's two ends.
"""
import math
import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

RES = np.array([8.0, 8.0, 33.0])
VOX = float(RES.prod())


def set_res(res):
    """Voxel size in nm for all functions here (module-level; H01 is the default).  The cross-section slab stays two sections thick."""
    global RES, VOX, SLAB
    RES = np.array(res, float); VOX = float(RES.prod()); SLAB = 2.0 * float(RES[2])

S26 = np.ones((3, 3, 3), bool)
SLAB = 66.0          # nm
STEP = 16.0          # nm between stations
SMOOTH = 40.0        # nm gaussian smoothing of the centreline
R0 = 60.0            # nm centring-penalty scale
MIN_NECK = 150.0     # nm
MIN_RATIO = 1.5      # head / narrowest diameter
D_FLOOR = 16.0       # nm


def _fail(status, **kw):
    return dict(status=status, **kw)


SKIN = 48.0          # nm: surface residue of the opening thinner than this is assigned to the shaft
R_OPEN = (220.0, 180.0, 150.0, 125.0, 100.0)     # nm, tried in this order; the first radius that isolates a spine is used


def shaft_levels(mask):
    """Yield (r_open, shaft mask or None) for decreasing opening radii."""
    m = mask[::2, ::2, :]
    res = RES * [2, 2, 1]
    edt = ndi.distance_transform_edt(m, sampling=res)
    for r_open in R_OPEN:
        core = edt >= r_open
        keep = None
        if core.any():
            lab, n = ndi.label(core, S26)
            edge = np.zeros(n + 1, bool)
            for ax in range(3):
                for sl in (0, -1):
                    edge[np.unique(np.take(lab, sl, axis=ax))] = True
            edge[0] = False
            keep = edge[lab]
        if keep is None or not keep.any():
            yield r_open, None
            continue
        sh = (ndi.distance_transform_edt(~keep, sampling=res) <= r_open + SKIN) & m
        sh = np.repeat(np.repeat(sh, 2, 0), 2, 1)[:mask.shape[0], :mask.shape[1]]
        yield r_open, sh & mask


def _centreline(comp, edt, start, targets):
    """Cheapest centre-seeking path from voxel `start` to the nearest voxel of `targets` (both inside comp)."""
    idx = -np.ones(comp.shape, np.int64)
    vox = np.argwhere(comp)
    idx[tuple(vox.T)] = np.arange(len(vox))
    e = edt[tuple(vox.T)]
    rows, cols, w = [], [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                off = np.array((dx, dy, dz))
                if tuple(off) <= (0, 0, 0):
                    continue
                nb = vox + off
                ok = np.all((nb >= 0) & (nb < comp.shape), axis=1)
                j = np.full(len(vox), -1); j[ok] = idx[tuple(nb[ok].T)]
                sel = j >= 0
                em = 0.5 * (e[sel] + e[j[sel]])
                rows.append(np.nonzero(sel)[0]); cols.append(j[sel])
                w.append(np.linalg.norm(off * RES) * (1.0 + (R0 / em) ** 2))
    g = sparse.csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(len(vox),) * 2)
    s = idx[tuple(start)]
    dist, pred = csgraph.dijkstra(g, directed=False, indices=s, return_predecessors=True)
    t = idx[tuple(targets.T)]
    t = t[np.isfinite(dist[t])]
    if len(t) == 0:
        return None
    k = t[np.argmin(dist[t])]
    path = [k]
    while path[-1] != s:
        path.append(pred[path[-1]])
    return vox[path[::-1]]                     # synapse -> shaft


def _resample(pts, step):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    u = np.arange(0, s[-1] + 1e-9, step)
    return np.stack([np.interp(u, s, pts[:, d]) for d in range(3)], 1)


def measure(mask, post, keep_profile=True):
    """mask: bool [x, y, z] cutout of one cell; post: postsynaptic point in cutout voxel coordinates."""
    if not mask.any():
        return _fail("empty_cutout")
    cellvox = np.argwhere(mask)
    d, i = cKDTree(cellvox * RES).query(np.asarray(post) * RES)
    if d > 150.0:
        return _fail("synapse_off_cell", dist_nm=float(d))
    start = cellvox[i]
    last = _fail("no_shaft_through_box")
    for r_open, shaft in shaft_levels(mask):
        if shaft is None:
            continue
        if shaft[tuple(start)]:
            return _fail("shaft_synapse", r_open_nm=r_open)
        lab, _ = ndi.label(mask & ~shaft, S26)
        comp = lab == lab[tuple(start)]
        bb = np.argwhere(comp); b0, b1 = bb.min(0), bb.max(0)
        if (b0 == 0).any() or (b1 == np.array(mask.shape) - 1).any():
            last = _fail("spine_touches_box", r_open_nm=r_open)
            continue
        if not (comp & ndi.binary_dilation(shaft, S26)).any():
            last = _fail("spine_not_attached_in_box", r_open_nm=r_open)
            continue
        break
    else:
        return last
    vol = comp.sum() * VOX
    if vol < 2e6:                                   # 0.002 um^3
        return _fail("fragment_too_small", vol_um3=vol / 1e9, r_open_nm=r_open)
    pad = np.array([80, 80, 20])
    c0, c1 = np.maximum(b0 - pad, 0), np.minimum(b1 + pad + 1, mask.shape)
    sl = tuple(slice(a, b) for a, b in zip(c0, c1))
    mk, cp, sh = mask[sl], comp[sl], shaft[sl]
    base = cp & ndi.binary_dilation(sh, S26)
    if not base.any():
        return _fail("spine_not_attached_in_box")
    edt = ndi.distance_transform_edt(mk, sampling=RES)
    path = _centreline(cp, edt, start - c0, np.argwhere(base))
    if path is None or len(path) < 4:
        return _fail("no_path")
    pts = _resample(path * RES, 8.0)
    if len(pts) < 8:
        return _fail("path_too_short", path_nm=float(len(pts) * 8))
    sm = np.stack([ndi.gaussian_filter1d(pts[:, d], SMOOTH / 8.0, mode="nearest") for d in range(3)], 1)
    sm = _resample(sm, STEP)[::-1]                  # shaft (s = 0) -> synapse
    if len(sm) < 6:
        return _fail("path_too_short", path_nm=float(len(sm) * STEP))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sm, axis=0), axis=1))]
    k = 3
    tan = np.empty_like(sm)
    for j in range(len(sm)):
        a, b = max(j - k, 0), min(j + k, len(sm) - 1)
        tan[j] = (sm[b] - sm[a]) / np.linalg.norm(sm[b] - sm[a])
    P = np.argwhere(mk); Pn = P * RES
    tree = cKDTree(Pn)
    A = np.empty(len(sm))
    for j in range(len(sm)):
        near = np.array(tree.query_ball_point(sm[j], 600.0))
        u = (Pn[near] - sm[j]) @ tan[j]
        tau = float(np.abs(tan[j]) @ RES)
        wgt = np.clip((SLAB / 2 - np.abs(u)) / tau + 0.5, 0.0, 1.0)
        on = wgt > 0
        q = P[near[on]]; q0 = q.min(0)
        sub = np.zeros(q.max(0) - q0 + 1, bool); sub[tuple((q - q0).T)] = True
        l2, _ = ndi.label(sub, S26)
        seed = q[np.argmin(np.linalg.norm(Pn[near[on]] - sm[j], axis=1))] - q0
        same = l2[tuple((q - q0).T)] == l2[tuple(seed)]
        A[j] = wgt[on][same].sum() * VOX / SLAB
    dq = np.maximum(np.sqrt(4 * A / math.pi), D_FLOOR)
    n = len(dq)
    i_head = int(np.argmax(np.where(s > 0.4 * s[-1], dq, -1)))
    i_min = int(np.argmin(dq[:i_head + 1]))
    d_head, d_min = float(dq[i_head]), float(dq[i_min])
    prof = dict(s=s, d=dq, xyz=sm + c0 * RES) if keep_profile else {}
    if d_head / d_min < MIN_RATIO:
        return _fail("no_distinct_head", d_head_nm=d_head, d_min_nm=d_min, path_nm=float(s[-1]), **prof)
    thr = math.sqrt(d_head * d_min)
    i_h = i_min + int(np.argmax(dq[i_min:i_head + 1] >= thr))
    L = float(s[i_h])
    if L < MIN_NECK:
        return _fail("neck_too_short", L_nm=L, d_head_nm=d_head, d_min_nm=d_min, **prof)
    ds = np.diff(s[:i_h + 1]); Am = 0.5 * (A[:i_h] + A[1:i_h + 1])
    Am = np.maximum(Am, math.pi * D_FLOOR ** 2 / 4)
    chord = float(np.linalg.norm(sm[i_h] - sm[0]))
    I = float((ds / Am).sum())                                     # nm^-1
    _, near_st = cKDTree(sm).query(np.argwhere(cp) * RES)
    v_head = float((near_st >= i_h).sum() * VOX)
    return dict(status="ok", L_nm=L, chord_nm=chord, tort=L / chord, d_mean_nm=float(math.sqrt(4 * (Am * ds).sum() / L / math.pi)),
                d_min_nm=d_min, d_head_nm=d_head, d_harm_nm=float(math.sqrt(4 * L / (math.pi * I))), int_ds_over_A_per_nm=I,
                bottleneck_factor=float(I / (L / ((Am * ds).sum() / L))), s_min_frac=float(s[i_min] / L),
                head_vol_um3=v_head / 1e9, head_diam_eq_nm=float((6 * v_head / math.pi) ** (1 / 3)), spine_vol_um3=vol / 1e9,
                neck_vol_um3=float((Am * ds).sum() / 1e9), r_open_nm=r_open, n_stations=int(i_h),
                neck_ds_nm=ds[::-1].copy(), neck_d_nm=np.sqrt(4 * Am / math.pi)[::-1].copy(), **prof)   # neck arrays: head -> dendrite


# ------------------------------------------------------------------ synthetic phantoms
def phantom(L=800.0, d=100.0, tort=1.0, dmin=None, sigma=60.0, head_r=280.0, shaft_r=380.0, seed=0, shape=(500, 500, 110)):
    """Voxelised shaft + neck + spherical head of known geometry, random orientation.  Lengths in nm.
    Neck centreline: planar sine with arc length L and chord L / tort between shaft surface and head surface."""
    rng = np.random.default_rng(seed)
    chord = L / tort
    u = np.linspace(0, 1, 4001)
    def curve(a):
        return np.stack([chord * u, a * np.sin(2 * math.pi * u), 0 * u], 1)
    length = lambda a: np.linalg.norm(np.diff(curve(a), axis=0), axis=1).sum()
    if tort > 1.0005:
        lo_, hi_ = 0.0, 5 * L
        for _ in range(80):
            mid = 0.5 * (lo_ + hi_)
            lo_, hi_ = (mid, hi_) if length(mid) < L else (lo_, mid)
        amp = 0.5 * (lo_ + hi_)
    else:
        amp = 0.0
    c = curve(amp)
    sarc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    rad = np.full(len(c), d / 2)
    if dmin is not None:
        rad = (d - (d - dmin) * np.exp(-(sarc - 0.5 * L) ** 2 / (2 * sigma ** 2))) / 2
    true_I = float(np.sum(np.diff(sarc) / (math.pi * (0.5 * (rad[1:] + rad[:-1])) ** 2)))
    # local frame: neck starts at shaft surface (origin), leaves along +x; shaft axis along y through (-shaft_r, 0, 0)
    t_end = (c[-1] - c[-2]) / np.linalg.norm(c[-1] - c[-2])
    head_c = c[-1] + t_end * head_r
    ext = np.stack([np.linspace(-shaft_r, 0, 50), np.zeros(50), np.zeros(50)], 1)      # neck root inside shaft
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    centre = np.array(shape) * RES / 2
    shift = centre - (Q @ (0.5 * (head_c + np.array([-shaft_r, 0, 0])))) + rng.uniform(-4, 4, 3)
    W = lambda x: x @ Q.T + shift
    grid = np.stack(np.meshgrid(*[np.arange(n) * r for n, r in zip(shape, RES)], indexing="ij"), -1).reshape(-1, 3)
    loc = (grid - shift) @ Q                                    # world -> local
    m = np.hypot(loc[:, 0] + shaft_r, loc[:, 2]) <= shaft_r     # shaft: infinite cylinder along local y
    m |= np.linalg.norm(loc - head_c, axis=1) <= head_r
    cand = np.nonzero((loc[:, 0] > -shaft_r) & (loc[:, 0] < chord + 50) & (np.abs(loc[:, 1]) < amp + d) & (np.abs(loc[:, 2]) < d))[0]
    cl = np.r_[ext, c]; rr = np.r_[np.full(50, rad[0]), rad]
    dd, ii = cKDTree(cl).query(loc[cand])
    m[cand[dd <= rr[ii]]] = True
    post = W(head_c + t_end * head_r) / RES
    truth = dict(L_nm=L, chord_nm=chord, tort=tort, d_nm=d, d_min_nm=dmin if dmin is not None else d, int_ds_over_A_per_nm=true_I,
                 head_vol_um3=4 / 3 * math.pi * head_r ** 3 / 1e9, axis_z=float(abs(Q[2, 0])))
    return m.reshape(shape), post, truth
