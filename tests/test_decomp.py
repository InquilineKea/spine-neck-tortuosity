"""Tests for the geometry decomposition (stdlib unittest, offline)."""
import csv, json, math, os, sys, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import geom_decomp as gd, spine_neck as sn, spine_biophys as sb


class Profile(unittest.TestCase):
    def test_descriptors_recovered(self):
        for f in (dict(L=600e-9, dbar=220e-9, beta=0.65, cv=0.2), dict(L=1.5e-6, dbar=120e-9, beta=0.3, cv=0.5), dict(L=300e-9, dbar=300e-9, beta=0.9, cv=0.09)):
            ds, d = gd.profile(n=4001, **f); g = gd.descriptors(ds, d, 1.0)
            for k in f:
                self.assertAlmostEqual(g[k] / f[k], 1.0, places=3, msg=k)

    def test_uniform_limit_and_exact_R(self):
        ds, d = gd.profile(1.2e-6, 100e-9, 1.0, 0.0)
        self.assertTrue(np.all(d == 100e-9))
        self.assertAlmostEqual(gd.profile_R_exact(1.5, 1.2e-6, 100e-9, 1.0, 0.0) / 229.183118e6, 1.0, places=8)
        f = dict(L=900e-9, dbar=200e-9, beta=0.4, cv=0.3); ds, d = gd.profile(n=6401, **f)
        self.assertAlmostEqual(1.5 * float((ds / (math.pi * d ** 2 / 4)).sum()) / gd.profile_R_exact(1.5, **f), 1.0, places=5)

    def test_pinch_raises_resistance_at_fixed_mean(self):
        a = gd.at(dict(L=800e-9, dbar=200e-9, beta=1.0, cv=0.0)); b = gd.at(dict(L=800e-9, dbar=200e-9, beta=0.5, cv=0.3))
        self.assertGreater(b["R_neck"], a["R_neck"]); self.assertGreater(b["ca_retention"], a["ca_retention"])


class Solver(unittest.TestCase):
    def test_cylinder_closed_form(self):
        p = gd.replace(gd.P, n_dend_e=16 * 200 + 1, n_dend_d=16 * 300 + 1)
        for L, d in ((600e-9, 150e-9), (2e-6, 60e-9)):
            an = gd.cylinder_analytic(L, d, p); q = gd.at(dict(L=L, dbar=d, beta=1.0, cv=0.0), 1601, p)
            for k in gd.OUTS:
                self.assertLess(abs(q[k] / an[k] - 1), 2e-5, k)

    def test_matches_full_sparse_model(self):
        ds, d = gd.profile(900e-9, 180e-9, 0.6, 0.25, 120); e = sn.electrical(gd.P, ds, d); q = gd.quick(ds, d)
        self.assertAlmostEqual(q["Rin_head"] / e["R_in_head_DC"], 1.0, places=9); self.assertAlmostEqual(q["R_transfer"] / e["R_transfer_DC"], 1.0, places=9)
        self.assertAlmostEqual(q["R_neck"] / e["R_neck_discrete"], 1.0, places=12)

    def test_matches_time_domain_calcium(self):
        ds, d = gd.profile(900e-9, 180e-9, 0.6, 0.25, 120)
        c = sb.calcium(gd.P, gd.B, ds, d, pulse=True); q = gd.quick(ds, d)
        self.assertLess(abs(q["ca_escape"] - c["ca_frac_escaped"]), 0.01 + c["ca_frac_left_in_spine"])
        self.assertLess(abs(q["ca_balance"]), 1e-10)

    def test_weak_pump_limit_is_membrane_area_share(self):
        # as pumping -> 0 the Ca2+ spreads evenly before it is removed, so the spine keeps its share of the pumping membrane, whatever the neck shape
        b = gd.replace(gd.B, gamma=1e-12); f = dict(L=1e-6, dbar=150e-9, beta=0.5, cv=0.3)
        ds, d = gd.profile(**f); spine = math.pi * gd.P.head_diam ** 2 + float((math.pi * d * ds).sum())
        share = spine / (spine + math.pi * gd.P.dend_diam * gd.P.dend_len_d)
        self.assertAlmostEqual(gd.at(f, b=b)["ca_retention"] / share, 1.0, places=3)


class Decomposition(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.fac = [dict(L=float(rng.uniform(3e-7, 1.2e-6)), dbar=float(rng.uniform(1.2e-7, 3e-7)), beta=float(rng.uniform(0.4, 0.9)), cv=float(rng.uniform(0.1, 0.4)),
                         tort=float(rng.uniform(1.0, 1.3))) for _ in range(12)]
        for f in self.fac:
            f["c"] = f["L"] / f["tort"]

    def test_shapley_efficiency_and_null_tortuosity(self):
        a = gd.attribute(self.fac, "L", n=51)
        self.assertLess(np.abs(a["phi"].sum(1) - a["total"]).max(), 1e-10)
        self.assertEqual(float(np.abs(a["phi"][:, 4, :]).max()), 0.0)
        c = gd.attribute(self.fac, "c", n=51)
        self.assertGreater(float(np.abs(c["phi"][:, 4, 0]).max()), 0.0)
        self.assertLess(np.abs(gd.shares(c["phi"], c["total"]).sum(0) - 1).max(), 1e-10)

    def test_shapley_exact_for_power_law(self):
        # R_neck of a cylinder family is L * dbar^-2: attribution must be ln(L/L0) and -2 ln(d/d0) exactly
        fac = [dict(f, beta=1.0, cv=0.0) for f in self.fac]
        a = gd.attribute(fac, "L", n=51); ref = a["ref"]
        for i, f in enumerate(fac):
            self.assertAlmostEqual(a["phi"][i, 0, 0], math.log(f["L"] / ref["L"]), places=10)
            self.assertAlmostEqual(a["phi"][i, 1, 0], -2 * math.log(f["dbar"] / ref["dbar"]), places=10)

    def test_factorial_effects_reconstruct(self):
        lo = dict(L=4e-7, dbar=1.7e-7, beta=0.62, cv=0.17, tort=1.02, c=3.8e-7); hi = dict(L=8.5e-7, dbar=2.6e-7, beta=0.79, cv=0.28, tort=1.06, c=7.9e-7)
        names, runs = gd.factorial(lo, hi, "c"); eff = gd.effects(names, runs, gd.OUTS)
        self.assertLess(max(r["effect_ln"] for r in eff if r["order"] == 0), 1e-10)
        main = {r["term"]: r["effect_ln"] for r in eff if r["output"] == "R_neck" and r["order"] == 1}
        self.assertAlmostEqual(main["c"], math.log(hi["c"] / lo["c"]), places=10); self.assertAlmostEqual(main["dbar"], -2 * math.log(hi["dbar"] / lo["dbar"]), places=10)
        self.assertAlmostEqual(main["tort"], math.log(hi["tort"] / lo["tort"]), places=10)

    def test_recorded_runs(self):
        for who in ("script", "notebook"):
            f = os.path.join(ROOT, "results", who, "decomp", "meta.json")
            if not os.path.exists(f):
                self.skipTest("run geom_decomp.py first")
            m = json.load(open(f)); self.assertEqual(m["n_failed_checks"], 0, m["failed_checks"])

    def test_notebook_and_script_agree(self):
        a, b = (os.path.join(ROOT, "results", w, "decomp", "shapley_shares.csv") for w in ("script", "notebook"))
        if not (os.path.exists(a) and os.path.exists(b)):
            self.skipTest("need both result sets")
        for x, y in zip(csv.DictReader(open(a)), csv.DictReader(open(b))):
            for k in x:
                try: fx, fy = float(x[k]), float(y[k])
                except ValueError:
                    self.assertEqual(x[k], y[k]); continue
                if fx == fx:
                    self.assertLessEqual(abs(fx - fy), 1e-9 + 1e-9 * abs(fx), (k, fx, fy))


if __name__ == "__main__":
    unittest.main(verbosity=2)
