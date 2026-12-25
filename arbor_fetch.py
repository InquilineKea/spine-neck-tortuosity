#!/usr/bin/env python3
"""Download reconstructed dendritic arbors (SWC) from the Allen Cell Types Database.  THE ONLY ARBOR STEP THAT USES THE NETWORK
(anonymous HTTPS to api.brain-map.org; no credentials).  Already run; not part of reproduce.sh.

Selection: spiny neurons with a full reconstruction and an intact apical dendrite, human middle temporal gyrus (the H01 sample is human temporal
cortex) and mouse primary visual cortex (the MICrONS sample is mouse visual cortex); N per species drawn with numpy default_rng(seed) from the
specimens sorted by id.  Allen Institute Terms of Use (https://alleninstitute.org/terms-of-use/): research / noncommercial use, copying and
distribution permitted with citation.  Citation: (c) 2015 Allen Institute for Brain Science. Allen Cell Types Database. Available from: celltypes.brain-map.org
"""
import argparse, csv, hashlib, json, os, time
import numpy as np
import requests

API = "https://api.brain-map.org"
QUERY = (API + "/api/v2/data/query.json?criteria=model::ApiCellTypesSpecimenDetail,rma::criteria,"
         "[nr__reconstruction_type$eq'full'][tag__dendrite_type$eq'spiny'][tag__apical$eq'intact'],rma::options[num_rows$eq2000]")
GROUPS = (("human_MTG", "Homo Sapiens", "MTG"), ("mouse_VISp", "Mus musculus", "VISp"))
KEEP = ("specimen__id", "specimen__name", "donor__species", "structure__acronym", "structure_parent__acronym", "structure__layer", "tag__apical",
        "tag__dendrite_type", "nrwkf__id", "nr__reconstruction_type", "nr__max_euclidean_distance", "nr__number_stems", "nr__number_bifurcations", "csl__normalized_depth")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--per-group", type=int, default=10); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="arbor_data")
    a = ap.parse_args(); os.makedirs(os.path.join(a.out, "swc"), exist_ok=True); t0 = time.time()
    msg = requests.get(QUERY, timeout=120).json()["msg"]
    rng = np.random.default_rng(a.seed); rows = []
    for group, species, area in GROUPS:
        elig = sorted((r for r in msg if r["donor__species"] == species and r["structure_parent__acronym"] == area and r["nrwkf__id"]), key=lambda r: r["specimen__id"])
        for j in sorted(rng.choice(len(elig), min(a.per_group, len(elig)), replace=False)):
            r = elig[j]; f = os.path.join(a.out, "swc", f"{r['specimen__id']}.swc")
            if not os.path.exists(f):
                x = requests.get(f"{API}/api/v2/well_known_file_download/{r['nrwkf__id']}", timeout=120); x.raise_for_status(); open(f, "wb").write(x.content)
            rows.append(dict(group=group, n_eligible=len(elig), **{k: r[k] for k in KEEP}, swc=os.path.basename(f), bytes=os.path.getsize(f), sha256=hashlib.sha256(open(f, "rb").read()).hexdigest()))
    with open(os.path.join(a.out, "cells.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(source=API, query=QUERY, n_specimens_returned=len(msg), per_group=a.per_group, seed=a.seed, groups=[list(g) for g in GROUPS],
                   citation="(c) 2015 Allen Institute for Brain Science. Allen Cell Types Database. Available from: celltypes.brain-map.org",
                   license="Allen Institute Terms of Use, https://alleninstitute.org/terms-of-use/ (research / noncommercial use; citation required)",
                   n_cells=len(rows), wall_s=round(time.time() - t0, 1), fetched_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(os.path.join(a.out, "fetch_meta.json"), "w"), indent=1)
    print(f"{len(rows)} arbors in {a.out}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
