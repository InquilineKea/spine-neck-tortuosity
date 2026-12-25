"""Tests for the dataset-parametrised reader, the MICrONS sampling helpers and the two-dataset comparison (stdlib unittest, offline)."""
import csv, json, os, sys, tempfile, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import h01_reader as hr, h01_spines as hs, h01_model as hm, microns_fetch as mf
from test_h01 import encode_compressed_segmentation


class Dataset(unittest.TestCase):
    def tearDown(self):
        hr.use("h01"); hs.set_res((8.0, 8.0, 33.0))

    def test_selector(self):
        hr.use("microns")
        self.assertEqual(list(hr.RES), [8.0, 8.0, 40.0]); self.assertEqual(hr.BLOCK, (16, 16, 2)); self.assertEqual(hr.BITS, [11, 11, 10])
        self.assertIn("iarpa_microns", hr.BASE); self.assertEqual(list(hr.OFFSET), [0, 0, 0])
        hr.use("h01")
        self.assertEqual(list(hr.RES), [8.0, 8.0, 33.0]); self.assertEqual(hr.BLOCK, (16, 16, 4)); self.assertEqual(hr.BITS, [12, 12, 8])

    def test_morton_microns(self):
        hr.use("microns")
        self.assertEqual(hr.morton((1, 0, 0)), 1); self.assertEqual(hr.morton((0, 1, 0)), 2); self.assertEqual(hr.morton((0, 0, 1)), 4)
        self.assertEqual(hr.morton((0, 0, 512)), 1 << 29)          # z has 10 bits
        self.assertEqual(hr.morton((1024, 0, 0)), 1 << 30)         # above z's range x and y alternate
        self.assertEqual(hr.morton((0, 1024, 0)), 1 << 31)

    def test_decoder_microns_block(self):
        hr.use("microns")
        rng = np.random.default_rng(3); a = np.zeros((128, 128, 32), np.uint64)
        a[8:100, 30:90, 5:20] = 864691135501715266
        a[rng.integers(0, 128, 200), rng.integers(0, 128, 200), rng.integers(0, 32, 200)] = rng.integers(1, 2 ** 62, 200).astype(np.uint64)
        out = hr.decode_compressed_segmentation(encode_compressed_segmentation(a, block=(16, 16, 2)), a.shape)     # block defaults to the active dataset's
        self.assertTrue(np.array_equal(out, a))

    def test_out_of_bounds_is_background(self):
        hr.use("microns")
        self.assertEqual(hr.seg_id_at((-1, 5, 5)), 0); self.assertEqual(hr.seg_id_at(tuple(hr.SIZE)), 0)

    def test_set_res(self):
        hs.set_res((8.0, 8.0, 40.0))
        self.assertEqual(hs.SLAB, 80.0); self.assertEqual(hs.VOX, 2560.0)
        hs.set_res((8.0, 8.0, 33.0))
        self.assertEqual(hs.SLAB, 66.0)

    def test_phantom_recovery_at_40nm(self):
        hs.set_res((8.0, 8.0, 40.0))
        m, post, tr = hs.phantom(L=800.0, d=100.0, seed=5)
        r = hs.measure(m, post, keep_profile=False)
        self.assertEqual(r["status"], "ok")
        self.assertLess(abs(r["L_nm"] / tr["L_nm"] - 1), 0.2); self.assertLess(r["tort"], 1.05)
        self.assertLess(abs(r["d_min_nm"] / 100 - 1), 0.15)


class Sampling(unittest.TestCase):
    def test_neuron_roots(self):
        rows = ["1,t,10,100,1,1,1,x,neuron", "2,t,11,100,1,1,1,x,neuron",        # two nuclei on one root: merged cells, excluded
                "3,t,12,200,1,1,1,x,neuron", "4,t,13,300,1,1,1,x,not-neuron",
                "5,f,14,400,1,1,1,x,neuron", "6,t,15,0,1,1,1,x,neuron",           # invalid row; no root
                "7,t,16,500,1,1,1,x,neuron", "8,t,17,500,1,1,1,x,not-neuron"]     # neuron merged with a non-neuron
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write("\n".join(rows) + "\n")
        keep, n = mf.neuron_roots(f.name); os.remove(f.name)
        self.assertEqual(keep, {"200"}); self.assertEqual(n, 4)

    def test_scan_parses_ranges(self):
        good = lambda i, root: f"{i},t,1,2,3,9,77,400,600,50,8,{root},5,6,7,123".encode()
        body = b"\n".join([b"tial,first,line", good(1, 200), good(2, 999), b"3,f,1,2,3,9,77,400,600,50,8,200,5,6,7,1", b"4,t,short", good(5, 200), b"6,t,1,2,3,9,77,400,600,50,8,200,5"])

        class Resp:
            def __enter__(s): return s
            def __exit__(s, *a): return False
            def raise_for_status(s): pass
            def iter_content(s, n): return iter([body[:37], body[37:90], body[90:]])       # lines split across blocks
        old = mf.requests.get; mf.requests.get = lambda *a, **k: Resp()
        try:
            rows, n_seen, total = mf.scan([0], len(body), {"200"})
        finally:
            mf.requests.get = old
        self.assertEqual([r[0] for r in rows], ["1", "5"]); self.assertEqual(n_seen, 3); self.assertEqual(total, len(body))


class Recorded(unittest.TestCase):
    def tearDown(self):
        hr.use("h01"); hs.set_res((8.0, 8.0, 33.0))

    def test_candidates_table(self):
        f = os.path.join(ROOT, "microns_data", "candidates.csv")
        if not os.path.exists(f):
            self.skipTest("no MICrONS data")
        rows = list(csv.DictReader(open(f))); meta = json.load(open(os.path.join(ROOT, "microns_data", "fetch_meta.json")))
        self.assertEqual(len(rows), meta["n_candidates"]); self.assertEqual(meta["voxel_nm"], [8.0, 8.0, 40.0]); self.assertEqual(meta["dataset"], "microns")
        self.assertEqual(sum(meta["status_counts"].values()), len(rows))
        self.assertEqual(len({r["cand_id"] for r in rows}), len(rows))
        for r in rows:
            if r["status"] == "ok":
                self.assertNotEqual(int(r["seg_id"]), 0)
                self.assertTrue(os.path.exists(os.path.join(ROOT, "microns_data", "profiles", r["cand_id"] + ".npz")))

    def test_cutouts_remeasure(self):
        data = os.path.join(ROOT, "microns_data")
        if not os.path.isdir(os.path.join(data, "cutouts")) or not os.path.exists(os.path.join(data, "candidates.csv")):
            self.skipTest("MICrONS cutouts are not redistributed; run microns_fetch.py to download them")
        r = hm.remeasure(data, limit=24)
        self.assertTrue(r["ok"], r)

    def test_recorded_runs(self):
        for who in ("script", "notebook"):
            for sub, key in (("microns", "n_spines"), ("microns_decomp", "n_spines"), ("compare", None)):
                f = os.path.join(ROOT, "results", who, sub, "meta.json")
                if not os.path.exists(f):
                    self.skipTest("run the MICrONS stages first")
                meta = json.load(open(f))
                self.assertEqual(meta["n_failed_checks"], 0, (who, sub, meta["failed_checks"]))
                if key:
                    self.assertGreaterEqual(meta[key], 200)

    def test_compare_tables_agree(self):
        a, b = (os.path.join(ROOT, "results", w, "compare", "summary.csv") for w in ("script", "notebook"))
        if not (os.path.exists(a) and os.path.exists(b)):
            self.skipTest("need both result sets")
        ra, rb = (list(csv.DictReader(open(f))) for f in (a, b))
        self.assertEqual(len(ra), len(rb))
        for x, y in zip(ra, rb):
            for k in x:
                try: fx, fy = float(x[k]), float(y[k])
                except ValueError:
                    self.assertEqual(x[k], y[k]); continue
                self.assertLessEqual(abs(fx - fy), 1e-9 * max(abs(fx), abs(fy), 1e-300), (k, fx, fy))


if __name__ == "__main__":
    unittest.main(verbosity=2)
