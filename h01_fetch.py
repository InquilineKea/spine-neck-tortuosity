"""Step 1 (needs network): sample postsynaptic sites on H01 proofread cells, download a cutout around each, measure the spine.

    python3 h01_fetch.py --cells 12 --per-cell 130 --seed 0 --out h01_data

Writes h01_data/candidates.csv (every candidate, with status / rejection reason), h01_data/cutouts/<id>.npz (bit-packed
cell mask, so step 2 can be replayed offline) and h01_data/fetch_meta.json.  Anonymous HTTPS GETs to storage.googleapis.com only.
"""
import argparse, csv, hashlib, json, os, sys, time, traceback
from multiprocessing import Pool
import numpy as np
import h01_reader as hr, h01_spines as hs

HALF = np.array([250, 250, 55])        # +-2.0 um in x, y; +-1.8 um in z
CSV_URL = hr.BASE + "/synapse_locations.csv"
OUT = "h01_data"


def save_cutout(path, mask, lo, post):
    np.savez_compressed(path, bits=np.packbits(mask), shape=np.array(mask.shape), lo=lo, post=post)


def load_cutout(path):
    z = np.load(path)
    shape = tuple(z["shape"])
    return np.unpackbits(z["bits"])[:int(np.prod(shape))].reshape(shape).astype(bool), z["lo"], z["post"]


def scalars(r):
    return {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}


def work(c):
    cid = c["cand_id"]
    f = os.path.join(OUT, "cutouts", cid + ".npz")
    try:
        p = np.array([c["postx"], c["posty"], c["postz"]])
        if os.path.exists(f):
            mask, lo, _ = load_cutout(f)
        else:
            mask, lo = hr.cutout_mask(p - HALF, p + HALF + 1, c["cell"])
            save_cutout(f, mask, lo, p)
        r = hs.measure(mask, p - lo)
    except Exception as e:                                      # recorded, not hidden
        r = dict(status="error", error=repr(e), tb=traceback.format_exc()[-400:])
    if r["status"] == "ok" or "s" in r:
        np.savez_compressed(os.path.join(OUT, "profiles", cid + ".npz"), **{k: v for k, v in r.items() if isinstance(v, np.ndarray)})
    return {**c, **scalars(r)}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=12); ap.add_argument("--per-cell", type=int, default=130)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="h01_data"); ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(); OUT = a.out
    for d in ("cutouts", "profiles"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    src = os.path.join(OUT, "synapse_locations.csv")
    if not os.path.exists(src):
        import requests
        open(src, "wb").write(requests.get(CSV_URL, timeout=300).content)
    sha = hashlib.sha256(open(src, "rb").read()).hexdigest()
    rows = [r for r in csv.DictReader(open(src)) if r["prepost"] == "post"]
    by = {}
    for r in rows:
        by.setdefault(r["104"], []).append(r)
    cells = sorted(by, key=lambda k: (-len(by[k]), k))[:a.cells]
    rng = np.random.default_rng(a.seed)
    cands = []
    for cell in cells:
        for j in sorted(rng.choice(len(by[cell]), min(a.per_cell, len(by[cell])), replace=False)):
            r = by[cell][j]
            cands.append(dict(cand_id=f"{cell}_{j:05d}", cell=int(cell), n_post_on_cell=len(by[cell]),
                              postx=int(r["postx"]), posty=int(r["posty"]), postz=int(r["postz"])))
    t0 = time.time(); out = []
    with Pool(a.procs) as pool:
        for k, r in enumerate(pool.imap_unordered(work, cands), 1):
            out.append(r)
            if k % 50 == 0:
                print(f"{k}/{len(cands)} {time.time() - t0:.0f}s ok={sum(x['status'] == 'ok' for x in out)}", flush=True)
    out.sort(key=lambda r: r["cand_id"])
    keys = []
    for r in out:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(OUT, "candidates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(out)
    st = {}
    for r in out:
        st[r["status"]] = st.get(r["status"], 0) + 1
    meta = dict(source=hr.BASE, synapse_csv=CSV_URL, synapse_csv_sha256=sha, license="CC BY 4.0",
                citation="Shapson-Coe et al., Science, https://doi.org/10.1126/science.adk4858 (linked from https://h01-release.storage.googleapis.com/landing.html)",
                selection=f"{a.cells} proofread cells with the most annotated postsynaptic sites; {a.per_cell} sites per cell drawn without replacement, numpy default_rng({a.seed})",
                cells=cells, cutout_half_size_vox=HALF.tolist(), voxel_nm=hr.RES.tolist(), n_candidates=len(out), status_counts=st,
                wall_s=round(time.time() - t0, 1), fetched_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(meta, open(os.path.join(OUT, "fetch_meta.json"), "w"), indent=1)
    print(json.dumps(st, indent=1), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
