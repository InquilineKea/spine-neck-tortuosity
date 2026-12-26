"""Tests for the spine-density extension (stdlib unittest, offline)."""
import csv, json, os, sys, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import spine_density as sd, h01_spines as hs

SMALL = dict(half_nm=1600.0)


class Counter(unittest.TestCase):
    def tearDown(self):
        hs.set_res((8.0, 8.0, 33.0))

    def _run(self, res, **kw):
        hs.set_res(res); m, tr = sd.phantom(res=res, **SMALL, **kw); return sd.count(m), tr

    def test_bare_dendrite_has_no_spines_and_right_length(self):
        for res in ((8.0, 8.0, 33.0), (8.0, 8.0, 40.0)):
            r, tr = self._run(res, n_spines=0, seed=1)
            self.assertEqual(r["status"], "ok"); self.assertEqual(r["n_spines"], 0); self.assertLess(abs(r["length_nm"] / tr["length_nm"] - 1), 0.05)

    def test_known_count_recovered(self):
        for res in ((8.0, 8.0, 33.0), (8.0, 8.0, 40.0)):
            r, tr = self._run(res, n_spines=4, seed=2)
            self.assertEqual(r["status"], "ok"); self.assertLessEqual(abs(r["n_spines"] - tr["n_true"]), 1)
            self.assertAlmostEqual(r["density_per_um"], r["n_spines"] / ((r["length_nm"] - 2 * sd.MARGIN) / 1000.0))

    def test_stubby_bumps_not_counted(self):
        r, tr = self._run((8.0, 8.0, 33.0), n_spines=0, stubby=5, seed=3)
        self.assertEqual(r["n_spines"], 0)

    def test_length_threshold_counts_are_monotone(self):
        r, _ = self._run((8.0, 8.0, 33.0), n_spines=6, seed=4)
        n = [r[f"n_len{int(t)}"] for t in sd.LEN_GRID]; self.assertEqual(n, sorted(n, reverse=True)); self.assertEqual(r["n_len300"], r["n_spines"])

    def test_empty_and_blob_boxes_are_rejected_not_zero(self):
        self.assertEqual(sd.count(np.zeros((60, 60, 20), bool))["status"], "empty_box")
        m = np.zeros((200, 200, 50), bool); m[80:120, 80:120, 20:30] = True
        self.assertNotEqual(sd.count(m)["status"], "ok")

    def test_near_rejects_a_different_process(self):
        hs.set_res((8.0, 8.0, 33.0)); m, _ = sd.phantom(n_spines=0, seed=1, **SMALL)
        self.assertEqual(sd.count(m, near=np.array([1e5, 1e5, 1e5]))["status"], "shaft_not_continuous")


class Estimator(unittest.TestCase):
    def test_ratio_estimator_and_bootstrap(self):
        rows = [dict(cell=c, status="ok", n_spines=n, counted_length_nm=L) for c, n, L in (("a", 2, 2000.0), ("a", 4, 4000.0), ("b", 0, 3000.0), ("b", 6, 3000.0))]
        rows.append(dict(cell="c", status="branch_in_box", n_spines=99, counted_length_nm=1.0))
        s = sd.summarise(rows, np.random.default_rng(0), 200)
        self.assertEqual(s["n_cells"], 2); self.assertEqual(s["n_spines"], 12); self.assertAlmostEqual(s["mean_of_cells"], 1.0); self.assertAlmostEqual(s["pooled"], 1.0)
        self.assertLessEqual(s["ci_lo"], 1.0); self.assertGreaterEqual(s["ci_hi"], 1.0)


class Saved(unittest.TestCase):
    def test_tables_keep_every_row_and_duplicates_are_marked(self):
        for data in ("h01_data", "microns_data"):
            raw = list(csv.DictReader(open(os.path.join(ROOT, data, "stretches.csv")))); rows = sd.load(os.path.join(ROOT, data))
            self.assertEqual(len(raw), len(rows)); self.assertTrue(all(r["status"] for r in rows))
            self.assertGreaterEqual(sum(r["status"] == "ok" for r in raw), sum(r["status"] == "ok" for r in rows))
            self.assertEqual(len({r["stretch_id"] for r in rows}), len(rows))

    def test_script_results(self):
        d = os.path.join(ROOT, "results", "script", "density")
        if not os.path.exists(os.path.join(d, "meta.json")):
            self.skipTest("run spine_density.py run first")
        self.assertEqual(json.load(open(os.path.join(d, "meta.json")))["n_failed_checks"], 0)
        for s in csv.DictReader(open(os.path.join(d, "summary.csv"))):
            self.assertLessEqual(float(s["ci_lo"]), float(s["mean_of_cells"])); self.assertLessEqual(float(s["mean_of_cells"]), float(s["ci_hi"]))


if __name__ == "__main__":
    unittest.main()
