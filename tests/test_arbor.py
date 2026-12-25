"""Tests for the real-arbor extension (stdlib unittest, offline)."""
import csv, hashlib, json, math, os, sys, tempfile, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import arbor_model as am, geom_decomp as gd

P, B = gd.P, gd.B
SWC = """# comment
1 1 0 0 0 5 -1
2 3 10 0 0 0.5 1
3 3 20 0 0 0.5 2
4 2 0 10 0 0.2 1
5 2 0 20 0 0.2 4
6 4 0 0 10 1.0 1
"""


class Swc(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.f = os.path.join(self.d, "a.swc"); open(self.f, "w").write(SWC)

    def test_reader_drops_axon_and_reindexes(self):
        t = am.read_swc(self.f)
        self.assertEqual(list(t["typ"]), [1, 3, 3, 4]); self.assertEqual(list(t["par"]), [-1, 0, 1, 0]); self.assertEqual(t["n_axon_dropped"], 2); self.assertEqual(t["n_orphans"], 0)
        self.assertAlmostEqual(t["rad"][1], 0.5e-6); self.assertAlmostEqual(t["xyz"][2, 0], 20e-6)

    def test_segment_leaving_soma_uses_child_radius(self):
        c, p, ln, r = am.segments(am.read_swc(self.f))
        self.assertTrue(np.allclose(r, [0.5e-6, 0.5e-6, 1.0e-6])); self.assertTrue(np.allclose(ln, 10e-6))

    def test_refine_keeps_indices_length_and_bound(self):
        t = am.read_swc(self.f); u = am.refine(t, 0.7e-6)
        self.assertTrue(np.array_equal(u["xyz"][:4], t["xyz"]))
        self.assertAlmostEqual(am.segments(u)[2].sum(), am.segments(t)[2].sum(), places=12); self.assertLessEqual(am.segments(u)[2].max(), 0.7e-6 + 1e-12)
        self.assertEqual(int((u["par"] < 0).sum()), 1)


class Tree(unittest.TestCase):
    def test_cylinder_matches_analytic_for_both_problems(self):
        for key, ka, kl in (("Ge", 1 / P.rho, 1 / P.Rm), ("Gc", B.D_ca + B.kappa_mob * B.D_buf, B.gamma)):
            d = 0.8e-6; lam = math.sqrt(ka * d / (4 * kl)); L = 2 * lam
            got = am.site_loads(am.cable_swc(L, d, 400), [0])[key][0]
            self.assertLess(abs(got / (ka * math.pi * d ** 2 / 4 / lam * math.tanh(L / lam)) - 1), 1e-4)

    def test_midpoint_of_cylinder_is_two_half_cables(self):
        ka, kl, d = 1 / P.rho, 1 / P.Rm, 1e-6; lam = math.sqrt(ka * d / (4 * kl)); L = lam
        got = am.site_loads(am.cable_swc(L, d, 400), [200])["Ge"][0]
        self.assertLess(abs(got / (2 * ka * math.pi * d ** 2 / 4 / lam * math.tanh(L / 2 / lam)) - 1), 1e-4)

    def test_transfer_to_far_end_of_sealed_cable(self):
        ka, kl, d = 1 / P.rho, 1 / P.Rm, 1e-6; lam = math.sqrt(ka * d / (4 * kl)); L = lam
        t = am.cable_swc(L, d, 400); t["typ"][0] = 1; t["rad"][0] = d / 2                 # mark node 0 as the 'soma' the transfer is taken to
        k = am.site_loads(t, [400])["k_soma_e"][0]
        self.assertLess(abs(k - 1 / math.cosh(L / lam)), 2e-3)                            # the small sphere at node 0 adds a little leak

    def test_load_scales_with_diameter_to_the_three_halves_on_a_long_cable(self):
        t = am.cable_swc(20e-3, 1e-6, 2000)
        a = am.site_loads(t, [0])["Ge"][0]; b = am.site_loads(t, [0], dscale=2.0)["Ge"][0]
        self.assertLess(abs(b / a - 2 ** 1.5), 2e-2)

    def test_on_site_with_straight_loads_equals_quick(self):
        ds, d = gd.profile(0.9e-6, 0.15e-6, 0.6, 0.2); Ge, Gc = gd.loads(P, B)
        a = am.on_site(ds, d, Ge, Gc, 1.0); q = gd.quick(ds, d)
        for k in ("v_drop", "Rin_head", "ca_retention", "ca_dwell"):
            self.assertAlmostEqual(a[k], q[k], places=12)
        self.assertAlmostEqual(a["att_soma"], a["v_drop"], places=12)

    def test_stiffer_dendrite_raises_voltage_drop_and_lowers_ca_retention(self):
        ds, d = gd.profile(0.9e-6, 0.15e-6, 0.6, 0.2); Ge, Gc = gd.loads(P, B)
        a = am.on_site(ds, d, Ge, Gc, 1.0); b = am.on_site(ds, d, 10 * Ge, 10 * Gc, 1.0)
        self.assertGreater(b["v_drop"], a["v_drop"]); self.assertLess(b["Rin_head"], a["Rin_head"]); self.assertLess(b["ca_retention"], a["ca_retention"])

    def test_two_way_partition(self):
        r = np.arange(5.0)[:, None]; c = np.arange(7.0)[None, :]
        a, b, ab = am.two_way(r + 0 * c); self.assertAlmostEqual(a, 1); self.assertAlmostEqual(b, 0); self.assertAlmostEqual(ab, 0)
        a, b, ab = am.two_way(r + c); self.assertAlmostEqual(a + b, 1); self.assertAlmostEqual(ab, 0)
        a, b, ab = am.two_way(r * c); self.assertGreater(ab, 0.01); self.assertAlmostEqual(a + b + ab, 1)


class Data(unittest.TestCase):
    def test_bundled_swc_match_recorded_hashes(self):
        rows = list(csv.DictReader(open(os.path.join(ROOT, "arbor_data", "cells.csv"))))
        self.assertEqual(len(rows), 20); self.assertEqual({r["group"] for r in rows}, {"human_MTG", "mouse_VISp"})
        for r in rows:
            self.assertEqual(hashlib.sha256(open(os.path.join(ROOT, "arbor_data", "swc", r["swc"]), "rb").read()).hexdigest(), r["sha256"])
            self.assertEqual(r["tag__dendrite_type"], "spiny"); self.assertEqual(r["tag__apical"], "intact")

    def test_every_arbor_is_one_tree_with_one_soma_node(self):
        for r in csv.DictReader(open(os.path.join(ROOT, "arbor_data", "cells.csv"))):
            t = am.read_swc(os.path.join(ROOT, "arbor_data", "swc", r["swc"]))
            self.assertEqual(int((t["par"] < 0).sum()), 1); self.assertEqual(int((t["typ"] == 1).sum()), 1); self.assertTrue((t["rad"] > 0).all())

    def test_script_and_notebook_outputs_agree(self):
        a, b = (os.path.join(ROOT, "results", w, "arbor", "summary.csv") for w in ("script", "notebook"))
        if not (os.path.exists(a) and os.path.exists(b)):
            self.skipTest("results not generated yet")
        for x, y in zip(csv.DictReader(open(a)), csv.DictReader(open(b))):
            self.assertEqual(x, y)
        for w in ("script", "notebook"):
            self.assertEqual(json.load(open(os.path.join(ROOT, "results", w, "arbor", "meta.json")))["n_failed_checks"], 0)


if __name__ == "__main__":
    unittest.main()
