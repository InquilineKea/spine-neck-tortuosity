#!/usr/bin/env python3
"""Sample postsynaptic sites on MICrONS (mouse visual cortex, 'minnie65') neurons, download segmentation cutouts and measure spine necks
with the same rules as H01.  THE ONLY MICrONS STEP THAT USES THE NETWORK (anonymous HTTPS to storage.googleapis.com; no credentials).

Public inputs (bucket gs://iarpa_microns/minnie/minnie65):
  nucleus_neuron_classification/nucleus_neuron_svm.csv   nucleus id, valid, supervoxel, root id, x, y, z (4 x 4 x 40 nm), system, neuron / not-neuron
  synapse_graph/synapses_pni_2.csv (51 GB, no header)     id, valid, pre x y z, pre supervoxel, pre root, post x y z, post supervoxel, post root, centre x y z, size
  seg_m1300 (8 x 8 x 40 nm)                               flat segmentation, read with h01_reader

Selection.  Root ids in the two tables are from an older state of the segmentation than seg_m1300, so they are used only to group synapses by
cell and to require that the cell holds exactly one nucleus, classified as a neuron.  The object that is measured is whatever seg_m1300 has at
the postsynaptic point.  The synapse table is not downloaded whole: N_SCAN byte ranges at seeded offsets are streamed and filtered.
"""
import argparse, csv, hashlib, io, json, os, sys, time, traceback
from multiprocessing import Pool
import numpy as np
import requests

import h01_reader as hr, h01_spines as hs, h01_fetch as hf

BUCKET = "https://storage.googleapis.com/iarpa_microns/minnie/minnie65"
NUC_URL = BUCKET + "/nucleus_neuron_classification/nucleus_neuron_svm.csv"
SYN_URL = BUCKET + "/synapse_graph/synapses_pni_2.csv"
HALF = np.array([250, 250, 45])        # +-2.0 um in x, y; +-1.8 um in z (same physical box as H01)
OUT = "microns_data"


def neuron_roots(path):
    """Root ids that carry exactly one nucleus in the table, and that nucleus is a neuron."""
    n_all, n_neu = {}, {}
    for r in csv.reader(open(path)):
        if len(r) < 9 or r[1] != "t" or r[3] in ("0", ""):
            continue
        n_all[r[3]] = n_all.get(r[3], 0) + 1
        if r[8] == "neuron":
            n_neu[r[3]] = n_neu.get(r[3], 0) + 1
    return {k for k, v in n_neu.items() if v == 1 and n_all[k] == 1}, len(n_all)


def scan(offsets, nbytes, keep):
    """Stream byte ranges of the synapse table; return valid rows whose postsynaptic root is in keep."""
    rows, n_seen, total = [], 0, 0
    for off in offsets:
        with requests.get(SYN_URL, headers={"Range": f"bytes={off}-{off + nbytes - 1}"}, stream=True, timeout=300) as r:
            r.raise_for_status()
            first = True; tail = b""
            for block in r.iter_content(1 << 22):
                total += len(block)
                lines = (tail + block).split(b"\n"); tail = lines.pop()
                if first:
                    lines = lines[1:]; first = False                 # drop the partial first line of the range
                for ln in lines:
                    f = ln.split(b",")
                    if len(f) != 16 or f[1] != b"t":
                        continue
                    n_seen += 1
                    root = f[11].decode()
                    if root in keep:
                        rows.append([x.decode() for x in f])
    return rows, n_seen, total


def work(c):
    cid = c["cand_id"]
    f = os.path.join(OUT, "cutouts", cid + ".npz")
    try:
        p = np.array([c["postx"], c["posty"], c["postz"]])
        if os.path.exists(f):
            mask, lo, _ = hf.load_cutout(f); seg = c.get("seg_id", 0)
        else:
            seg = hr.seg_id_at(p)
            if seg == 0:
                return {**c, "seg_id": 0, "status": "no_segment_at_synapse"}
            mask, lo = hr.cutout_mask(p - HALF, p + HALF + 1, seg)
            hf.save_cutout(f, mask, lo, p)
        r = hs.measure(mask, p - lo)
    except Exception as e:                                      # recorded, not hidden
        r = dict(status="error", error=repr(e), tb=traceback.format_exc()[-400:]); seg = c.get("seg_id", 0)
    if r["status"] == "ok" or "s" in r:
        np.savez_compressed(os.path.join(OUT, "profiles", cid + ".npz"), **{k: v for k, v in r.items() if isinstance(v, np.ndarray)})
    return {**c, "seg_id": seg, **hf.scalars(r)}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=12); ap.add_argument("--per-cell", type=int, default=130); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scan-ranges", type=int, default=8); ap.add_argument("--scan-mb", type=int, default=200)
    ap.add_argument("--out", default="microns_data"); ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(); OUT = a.out
    for d in ("cutouts", "profiles"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    hr.use("microns"); hs.set_res(hr.RES)
    t0 = time.time(); rng = np.random.default_rng(a.seed)
    nuc = os.path.join(OUT, "nucleus_neuron_svm.csv")
    if not os.path.exists(nuc):
        open(nuc, "wb").write(requests.get(NUC_URL, timeout=300).content)
    keep, n_roots = neuron_roots(nuc)
    sel = os.path.join(OUT, "synapses_sampled.csv"); scan_meta = os.path.join(OUT, "scan_meta.json")
    if not os.path.exists(sel):
        size = int(requests.head(SYN_URL, timeout=60).headers["Content-Length"]); nb = a.scan_mb << 20
        offsets = sorted(int(x) for x in rng.integers(0, size - nb, a.scan_ranges))
        rows, n_seen, total = scan(offsets, nb, keep)
        by = {}
        for r in rows:
            by.setdefault(r[11], []).append(r)
        elig = sorted(k for k, v in by.items() if len(v) >= a.per_cell)
        cells = sorted(rng.choice(elig, min(a.cells, len(elig)), replace=False).tolist())
        with open(sel, "w", newline="") as f:
            w = csv.writer(f); w.writerow("id,valid,prex,prey,prez,pre_supervoxel,pre_root,postx,posty,postz,post_supervoxel,post_root,ctrx,ctry,ctrz,size".split(","))
            for c in cells:
                w.writerows(by[c])
        json.dump(dict(synapse_table=SYN_URL, table_bytes=size, scan_offsets=offsets, scan_bytes_each=nb, bytes_read=total, valid_rows_seen=n_seen,
                       rows_on_single_nucleus_neurons=len(rows), neurons_seen=len(by), neurons_with_enough_rows=len(elig), cells=cells,
                       roots_in_nucleus_table=n_roots, single_nucleus_neuron_roots=len(keep), scan_s=round(time.time() - t0, 1)), open(scan_meta, "w"), indent=1)
        print(f"scan: {n_seen} rows, {len(rows)} on single-nucleus neurons, {len(elig)} neurons with >= {a.per_cell}; {time.time() - t0:.0f}s", flush=True)
    sm = json.load(open(scan_meta)); cells = sm["cells"]
    by = {}
    for r in csv.DictReader(open(sel)):
        by.setdefault(r["post_root"], []).append(r)
    rng = np.random.default_rng(a.seed + 1)
    cands = []
    for cell in cells:
        for j in sorted(rng.choice(len(by[cell]), min(a.per_cell, len(by[cell])), replace=False)):
            r = by[cell][j]                                     # table coordinates are 4 x 4 x 40 nm voxels; the segmentation is 8 x 8 x 40
            cands.append(dict(cand_id=f"{cell}_{j:05d}", cell=int(cell), n_post_on_cell=len(by[cell]), synapse_id=int(r["id"]),
                              postx=int(r["postx"]) // 2, posty=int(r["posty"]) // 2, postz=int(r["postz"])))
    prev = os.path.join(OUT, "candidates.csv")                     # keep segment ids when re-measuring cached cutouts
    if os.path.exists(prev):
        seg = {r["cand_id"]: int(r["seg_id"]) for r in csv.DictReader(open(prev))}
        for c in cands:
            c["seg_id"] = seg.get(c["cand_id"], 0)
    t1 = time.time(); out = []
    with Pool(a.procs) as pool:
        for k, r in enumerate(pool.imap_unordered(work, cands), 1):
            out.append(r)
            if k % 50 == 0:
                print(f"{k}/{len(cands)} {time.time() - t1:.0f}s ok={sum(x['status'] == 'ok' for x in out)}", flush=True)
    out.sort(key=lambda r: r["cand_id"])
    keys = []
    for r in out:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(OUT, "candidates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(out)
    st = {}
    for r in out:
        st[r["status"]] = st.get(r["status"], 0) + 1
    meta = dict(dataset="microns", source=hr.BASE, synapse_csv=SYN_URL, nucleus_csv=NUC_URL,
                synapse_csv_sha256=hashlib.sha256(open(sel, "rb").read()).hexdigest(), sha256_is_of="synapses_sampled.csv (the rows kept from the scan), not the 51 GB table",
                nucleus_csv_sha256=hashlib.sha256(open(nuc, "rb").read()).hexdigest(),
                license="no redistribution licence found; citation policy at https://www.microns-explorer.org/citation-policy",
                citation="MICrONS Consortium et al., Nature 640:435-447 (2025), https://doi.org/10.1038/s41586-025-08790-w (https://www.microns-explorer.org/cortical-mm3)",
                selection=f"{len(cells)} neurons drawn (numpy default_rng({a.seed})) from those with exactly one nucleus (classified neuron) and >= {a.per_cell} postsynaptic rows "
                          f"in {sm['bytes_read'] / 1e9:.2f} GB of the synapse table read at seeded offsets; {a.per_cell} rows per neuron, default_rng({a.seed + 1}); "
                          "cell grouping uses the table's root ids, the measured object is the seg_m1300 segment at the postsynaptic point",
                cells=cells, scan=sm, cutout_half_size_vox=HALF.tolist(), voxel_nm=hr.RES.tolist(), n_candidates=len(out), status_counts=st,
                wall_s=round(time.time() - t0, 1), fetched_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(meta, open(os.path.join(OUT, "fetch_meta.json"), "w"), indent=1)
    print(json.dumps(st, indent=1), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
