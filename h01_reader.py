"""Minimal read-only client for the public H01 'proofread_104' segmentation (Neuroglancer precomputed, sharded,
compressed_segmentation). Written for this project so that no third-party reader has to be installed.

Source  : gs://h01-release/data/20210601/proofread_104  (Shapson-Coe et al., Science 384, eadk4858 (2024); CC BY 4.0)
Format  : https://github.com/google/neuroglancer/tree/master/src/datasource/precomputed  (volume.md, sharded.md)
Network : anonymous HTTPS GET with Range headers to storage.googleapis.com only; no credentials are sent.
"""
import gzip, os, threading
import numpy as np
import requests

DATASETS = {
    # H01 human temporal cortex, 104 proofread cells (Shapson-Coe et al., Science, doi:10.1126/science.adk4858; CC BY 4.0)
    "h01": dict(base="https://storage.googleapis.com/h01-release/data/20210601/proofread_104", key="8.0x8.0x33.0", res=(8.0, 8.0, 33.0),
                size=(515892, 356400, 5293), offset=(0, 0, 0), block=(16, 16, 4), shard_bits=17),
    # MICrONS mouse visual cortex "minnie65", flat segmentation of materialisation 1300 (MICrONS Consortium, Nature 640:435, doi:10.1038/s41586-025-08790-w)
    "microns": dict(base="https://storage.googleapis.com/iarpa_microns/minnie/minnie65/seg_m1300", key="8.0x8.0x40.0", res=(8.0, 8.0, 40.0),
                    size=(218809, 161359, 27858), offset=(0, 0, 0), block=(16, 16, 2), shard_bits=17),
}
CHUNK = np.array([128, 128, 32])
PRESHIFT, MINI_BITS = 9, 6
_shard_index, _mini_index = {}, {}


def use(name):
    """Select the dataset all functions in this module read from (module-level state; call before starting worker processes)."""
    global NAME, BASE, KEY, RES, SIZE, OFFSET, BLOCK, SHARD_BITS, GRID, BITS
    d = DATASETS[name]
    NAME, BASE, KEY, BLOCK, SHARD_BITS = name, d["base"], d["key"], tuple(d["block"]), d["shard_bits"]
    RES = np.array(d["res"], float)             # nm per voxel (x, y, z)
    SIZE = np.array(d["size"]); OFFSET = np.array(d["offset"])   # voxel coordinates passed to this module are absolute; OFFSET is subtracted internally
    GRID = -(-SIZE // CHUNK)
    BITS = [int(np.ceil(np.log2(g))) for g in GRID]
    _shard_index.clear(); _mini_index.clear()


use("h01")

_tls = threading.local()
_lock = threading.Lock()
stats = {"requests": 0, "bytes": 0}


def _get(url, lo, hi):
    """bytes [lo, hi) of url, or None if the object does not exist."""
    s = getattr(_tls, "s", None)
    if s is None:
        s = _tls.s = requests.Session()
    for attempt in range(5):
        try:
            r = s.get(url, headers={"Range": f"bytes={lo}-{hi - 1}"}, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            with _lock:
                stats["requests"] += 1; stats["bytes"] += len(r.content)
            return r.content
        except requests.RequestException:
            if attempt == 4:
                raise


def morton(g):
    """Compressed Morton code of chunk grid coordinates (x, y, z)."""
    code, j = 0, 0
    for i in range(max(BITS)):
        for d in range(3):
            if i < BITS[d]:
                code |= ((int(g[d]) >> i) & 1) << j; j += 1
    return code


def _locate(cid):
    """(url, start, end) of the gzip'd chunk in its shard file, or None if the chunk is absent (all background)."""
    sh = cid >> PRESHIFT
    mini, shard = sh & ((1 << MINI_BITS) - 1), (sh >> MINI_BITS) & ((1 << SHARD_BITS) - 1)
    url = f"{BASE}/{KEY}/{shard:0{-(-SHARD_BITS // 4)}x}.shard"
    n_idx = 16 << MINI_BITS
    if shard not in _shard_index:
        raw = _get(url, 0, n_idx)
        _shard_index[shard] = None if raw is None else np.frombuffer(raw, "<u8").reshape(-1, 2)
    idx = _shard_index[shard]
    if idx is None:
        return None
    a, b = (int(v) for v in idx[mini])
    if a == b:
        return None
    if (shard, mini) not in _mini_index:
        m = np.frombuffer(gzip.decompress(_get(url, n_idx + a, n_idx + b)), "<u8").reshape(3, -1)
        ids = np.cumsum(m[0]); size = m[2]
        start = np.cumsum(m[1]) + np.concatenate([[0], np.cumsum(size[:-1])])
        _mini_index[(shard, mini)] = {int(i): (int(s), int(z)) for i, s, z in zip(ids, start, size)}
    hit = _mini_index[(shard, mini)].get(cid)
    if hit is None:
        return None
    return url, n_idx + hit[0], n_idx + hit[0] + hit[1]


def decode_compressed_segmentation(buf, shape, block=None):
    block = BLOCK if block is None else block
    """Decode one single-channel compressed_segmentation chunk (uint64) to an array indexed [x, y, z]."""
    w = np.frombuffer(buf, "<u4")
    ch = w[int(w[0]):]
    out = np.zeros(shape, np.uint64)
    gx, gy, gz = (-(-shape[d] // block[d]) for d in range(3))
    nvox = block[0] * block[1] * block[2]
    pos = np.arange(nvox)
    for bz in range(gz):
        for by in range(gy):
            for bx in range(gx):
                h = 2 * (bx + gx * (by + gy * bz))
                bits, toff, voff = int(ch[h]) >> 24, int(ch[h]) & 0xFFFFFF, int(ch[h + 1])
                if bits == 0:
                    idx = np.zeros(nvox, np.int64)
                else:
                    nw = -(-nvox * bits // 32)
                    words = ch[voff:voff + nw].astype(np.uint64)
                    p = pos * bits
                    idx = ((words[p // 32] >> (p % 32).astype(np.uint64)) & np.uint64((1 << bits) - 1)).astype(np.int64)
                tab = ch[toff:toff + 2 * (int(idx.max()) + 1)].astype(np.uint64)
                vals = (tab[0::2] | (tab[1::2] << np.uint64(32)))[idx].reshape(block[2], block[1], block[0]).transpose(2, 1, 0)
                x0, y0, z0 = bx * block[0], by * block[1], bz * block[2]
                sx, sy, sz = (min(block[d], shape[d] - o) for d, o in enumerate((x0, y0, z0)))
                out[x0:x0 + sx, y0:y0 + sy, z0:z0 + sz] = vals[:sx, :sy, :sz]
    return out


def chunk(g, cache_dir=None):
    """Segment ids of chunk at grid coords g, array [x, y, z]; None if the chunk is absent."""
    f = cache_dir and os.path.join(cache_dir, "chunk_%d_%d_%d.npz" % tuple(g))
    if f and os.path.exists(f):
        a = np.load(f)["a"]
        return a if a.size else None
    loc = _locate(morton(g))
    a = None
    if loc is not None:
        lo = np.array(g) * CHUNK
        a = decode_compressed_segmentation(gzip.decompress(_get(*loc)), tuple(np.minimum(CHUNK, SIZE - lo)))
    if f:
        np.savez_compressed(f + ".tmp.npz", a=a if a is not None else np.zeros(0, np.uint64)); os.replace(f + ".tmp.npz", f)
    return a


def cutout_mask(lo, hi, seg_id, cache_dir=None):
    """Boolean mask [x, y, z] of voxels equal to seg_id in the half-open voxel box [lo, hi)."""
    lo, hi = np.maximum(np.asarray(lo) - OFFSET, 0), np.minimum(np.asarray(hi) - OFFSET, SIZE)
    out = np.zeros(hi - lo, bool)
    g0, g1 = lo // CHUNK, (hi - 1) // CHUNK
    for gx in range(g0[0], g1[0] + 1):
        for gy in range(g0[1], g1[1] + 1):
            for gz in range(g0[2], g1[2] + 1):
                a = chunk((gx, gy, gz), cache_dir)
                if a is None:
                    continue
                c0 = np.array((gx, gy, gz)) * CHUNK
                s0, s1 = np.maximum(lo, c0), np.minimum(hi, c0 + a.shape)
                sl_o = tuple(slice(s0[d] - lo[d], s1[d] - lo[d]) for d in range(3))
                sl_a = tuple(slice(s0[d] - c0[d], s1[d] - c0[d]) for d in range(3))
                out[sl_o] = a[sl_a] == np.uint64(seg_id)
    return out, lo + OFFSET


def seg_id_at(p, cache_dir=None):
    """Segment id at absolute voxel coordinate p (0 = background or outside the volume)."""
    q = np.asarray(p) - OFFSET
    if (q < 0).any() or (q >= SIZE).any():
        return 0
    a = chunk(tuple(q // CHUNK), cache_dir)
    return 0 if a is None else int(a[tuple(q % CHUNK)])
