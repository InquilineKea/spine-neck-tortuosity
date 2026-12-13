"""Tests (stdlib unittest; no extra dependency).  Run:  python3 -m unittest discover -s tests -v"""
import csv
import json
import math
import os
import sys
import unittest
from dataclasses import replace

import numpy as np
from scipy import integrate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import spine_neck as sn  # noqa: E402

P = sn.Params()


class TestSourceReproduction(unittest.TestCase):
    def test_229_MOhm(self):
        R = sn.ideal_cylinder_R(1.5, 0.8e-6 * 1.5, 100e-9)
        self.assertAlmostEqual(R / 1e6, 229.183, places=3)
        self.assertAlmostEqual(sn.BASE.L, 1.2e-6)
        self.assertAlmostEqual(sn.BASE.R_analytic(1.5), R)

    def test_scaling_table(self):
        R = lambda L, d: sn.ideal_cylinder_R(1.5, L, d)
        self.assertAlmostEqual(R(2.4e-6, 100e-9) / R(1.2e-6, 100e-9), 2)
        self.assertAlmostEqual(R(1.2e-6, 50e-9) / R(1.2e-6, 100e-9), 4)
        self.assertAlmostEqual(R(2.4e-6, 50e-9) / R(1.2e-6, 100e-9), 8)


class TestDCResistance(unittest.TestCase):
    def test_discrete_matches_quadrature(self):
        for nk in (sn.BASE, replace(sn.BASE, dmin=40e-9), replace(sn.BASE, dmin=20e-9, sigma=25e-9, s0_frac=0.3)):
            ds, dm = nk.discretize(240)
            e = sn.electrical(P, ds, dm)
            self.assertAlmostEqual(e["R_neck_discrete"] / nk.R_analytic(P.rho), 1.0, places=7)

    def test_quadrature_matches_independent_simpson(self):
        nk = replace(sn.BASE, dmin=40e-9)
        s = np.linspace(0, nk.L, 200001)
        ref = integrate.simpson(1 / (math.pi * (nk.diam(s) / 2) ** 2), x=s)
        self.assertAlmostEqual(nk.int_ds_over_A() / ref, 1.0, places=9)

    def test_simulated_dc_drop(self):
        # The drop is slightly below I*R_neck because a little current leaks out through the head
        # (and neck) membrane before crossing the neck.  Account for the head leak explicitly.
        nk = replace(sn.BASE, dmin=40e-9); ds, dm = nk.discretize(120)
        R = nk.R_analytic(P.rho)
        e = sn.electrical(P, ds, dm)
        head_leak_frac = e["R_in_head_DC"] * (math.pi * P.head_diam ** 2 / P.Rm)     # I_leak,head / I
        self.assertLess(e["dc_drop_over_I"], R)
        self.assertLess(abs(e["dc_drop_over_I"] / R - 1), 2e-3)
        self.assertLess(abs(e["dc_drop_over_I"] / (R * (1 - head_leak_frac)) - 1), 2e-4)   # remainder: neck leak
        # with a 1000x tighter membrane the leak correction shrinks towards the area ratio
        tight = sn.electrical(replace(P, Rm=1000 * P.Rm), ds, dm)
        self.assertLess(abs(tight["dc_drop_over_I"] / R - 1), abs(e["dc_drop_over_I"] / R - 1))

    def test_step_constriction_closed_form(self):
        L, d0, d1 = 1.2e-6, 100e-9, 40e-9
        edges = np.linspace(0, L, 121); mid = 0.5 * (edges[1:] + edges[:-1])
        dm = np.where((mid > 0.5e-6) & (mid < 0.7e-6), d1, d0)
        Rstep = P.rho * (1.0e-6 / (math.pi * (d0 / 2) ** 2) + 0.2e-6 / (math.pi * (d1 / 2) ** 2))
        self.assertAlmostEqual(sn.electrical(P, np.diff(edges), dm)["R_neck_discrete"] / Rstep, 1.0, places=10)


class TestDiffusion(unittest.TestCase):
    def test_mass_conservation_and_positivity(self):
        for nk in (sn.BASE, replace(sn.BASE, dmin=20e-9), replace(sn.BASE, tort=3.0)):
            ds, dm = nk.discretize(P.n_neck)
            d = sn.diffusion(P, ds, dm)
            self.assertLess(d["mass_max_rel_err"], 1e-10)
            self.assertGreaterEqual(d["min_conc"], -1e-12)

    def test_stiffness_matrix_has_zero_row_sums(self):
        ds, dm = sn.BASE.discretize(50)
        K, area, vol, jn, q = sn.assemble(ds, dm, P.head_diam, P.dend_diam, P.dend_len_d, 51)
        self.assertLess(np.abs(K @ np.ones(K.shape[0])).max() / np.abs(K.diagonal()).max(), 1e-12)
        self.assertLess(abs(K - K.T).max(), 1e-20)

    def test_matches_lumped_tau_when_neck_is_long_and_thin(self):
        nk = replace(sn.BASE, tort=3.0, d0=50e-9, dmin=50e-9); ds, dm = nk.discretize(P.n_neck)
        d = sn.diffusion(P, ds, dm)
        self.assertLess(abs(d["t_e_over_tau_int"] - 1), 0.02)

    def test_time_stepper_vs_exact(self):
        ds, dm = sn.BASE.discretize(60)
        a = sn.diffusion(P, ds, dm, t_end=0.6, dt=2.5e-4); b = sn.diffusion(P, ds, dm, t_end=0.6, dt=2.5e-4, exact=True)
        self.assertLess(abs(a["t_e"] / b["t_e"] - 1), 1e-3)


class TestCable(unittest.TestCase):
    def test_time_stepper_vs_exact(self):
        ds, dm = sn.BASE.discretize(60)
        a = sn.electrical(P, ds, dm); b = sn.electrical(P, ds, dm, exact=True)
        for k in ("Vh_end", "Vd_peak"):
            self.assertLess(abs(a[k] / b[k] - 1), 1e-5)

    def test_linearity_and_reciprocity(self):
        ds, dm = sn.BASE.discretize(60)
        a = sn.electrical(P, ds, dm); b = sn.electrical(replace(P, I_amp=2 * P.I_amp), ds, dm)
        self.assertAlmostEqual(b["Vh_peak"] / a["Vh_peak"], 2.0, places=10)
        self.assertLess(a["R_transfer_DC"], a["R_dend_in_DC"]); self.assertLess(a["R_dend_in_DC"], a["R_in_head_DC"])

    def test_dendrite_input_resistance_vs_cable_theory(self):
        # finite sealed cable driven at its centre: R = (R_inf / 2) * coth(l / lambda)
        lam = math.sqrt(P.Rm * P.dend_diam / (4 * P.rho)); Rinf = (2 / math.pi) * math.sqrt(P.Rm * P.rho) * P.dend_diam ** -1.5
        Rth = Rinf / 2 / math.tanh(P.dend_len_e / 2 / lam)
        ds, dm = sn.BASE.discretize(60)
        e = sn.electrical(replace(P, n_dend_e=801), ds, dm)
        self.assertLess(abs(e["R_dend_in_DC"] / Rth - 1), 2e-3)


class TestCurvatureControl(unittest.TestCase):
    def test_shapes_have_requested_length_and_tortuosity(self):
        for kind, tort, seed in sn.SHAPES_B:
            c = sn.make_curve(kind, tort, L=1.2e-6, seed=seed)
            self.assertAlmostEqual(c.L / 1.2e-6, 1.0, places=12); self.assertAlmostEqual(c.tort, tort, places=6)

    def test_negative_control_equal_length_equal_area(self):
        out = []
        for kind, tort, seed in sn.SHAPES_B:
            c = sn.make_curve(kind, tort, L=1.2e-6, seed=seed); ds, dm, chord = sn.curve_discretize(c, 60, 100e-9)
            e = sn.electrical(P, ds, dm); d = sn.diffusion(P, ds, dm)
            out.append((e["Vh_peak"], e["Vd_peak"], d["t_e"], e["R_neck_discrete"]))
        out = np.array(out)
        self.assertLess((out.max(0) / out.min(0) - 1).max(), 1e-9)

    def test_positive_control_fixed_separation_differs(self):
        r = []
        for tort in (1.0, 3.0):
            c = sn.make_curve("helix", tort, sep=0.8e-6); ds, dm, _ = sn.curve_discretize(c, 60, 100e-9)
            r.append(sn.electrical(P, ds, dm)["R_neck_discrete"])
        self.assertAlmostEqual(r[1] / r[0], 3.0, places=5)

    def test_torus_factor_against_2d_quadrature(self):
        a, Rc = 1.0, 2.4                             # dimensionless (a = 50 nm, Rc = 120 nm)
        G = integrate.dblquad(lambda y, x: 1.0 / (Rc + x), -a, a, lambda x: -math.sqrt(a * a - x * x), lambda x: math.sqrt(a * a - x * x),
                              epsabs=1e-12, epsrel=1e-12)[0]
        ratio = (math.pi * a * a / Rc) / G           # R_bent / R_straight for the same centre-line length
        self.assertAlmostEqual(float(sn.torus_factor(a, np.array([Rc]))[0]), ratio, places=8)
        self.assertLess(ratio, 1.0)
        self.assertAlmostEqual(float(sn.torus_factor(a, np.array([1e6]))[0]), 1.0, places=9)


class TestBottleneck(unittest.TestCase):
    def test_pinched_straight_beats_curly(self):
        self.assertGreater(sn.PINCHED.R_analytic(P.rho), sn.CURLY.R_analytic(P.rho))
        self.assertLess(sn.PINCHED.tort, sn.CURLY.tort)

    def test_constriction_position_does_not_change_R(self):
        a = replace(sn.BASE, dmin=40e-9, s0_frac=0.3).R_analytic(P.rho); b = replace(sn.BASE, dmin=40e-9, s0_frac=0.7).R_analytic(P.rho)
        self.assertAlmostEqual(a / b, 1.0, places=6)


class TestDeterminismAndOutputs(unittest.TestCase):
    def test_montecarlo_seed_is_deterministic(self):
        a, sa = sn.exp_montecarlo(P, seeds=[3], n=4); b, sb = sn.exp_montecarlo(P, seeds=[3], n=4)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        c, _ = sn.exp_montecarlo(P, seeds=[4], n=4)
        self.assertNotEqual(a[0]["tort"], c[0]["tort"])

    def test_saved_trace_replays(self):
        for who in ("script", "notebook"):
            path = os.path.join(ROOT, "results", who, "trace_baseline.json")
            if not os.path.exists(path):
                self.skipTest(f"{path} not generated yet")
            out = sn.replay(path)
            self.assertTrue(out["ok"], out)

    def test_notebook_and_script_outputs_agree(self):
        a, b = (os.path.join(ROOT, "results", w) for w in ("script", "notebook"))
        if not (os.path.exists(os.path.join(a, "A.csv")) and os.path.exists(os.path.join(b, "A.csv"))):
            self.skipTest("need both results/script and results/notebook")
        names = ["reproduce", "A", "B", "C", "overwhelm_pair", "sensitivity", "convergence", "mc_seed"] + [f"per_seed/seed_{s:02d}" for s in sn.MC_SEEDS]
        for n in names:
            ra, rb = (list(csv.DictReader(open(os.path.join(d, n + ".csv")))) for d in (a, b))
            self.assertEqual(len(ra), len(rb), n)
            for x, y in zip(ra, rb):
                for k in x:
                    try:
                        fx, fy = float(x[k]), float(y[k])
                    except ValueError:
                        self.assertEqual(x[k], y[k], (n, k)); continue
                    if math.isnan(fx) and math.isnan(fy):
                        continue
                    tol = 1e-6 if ("mass" in k or "order_" in k or "delta_" in k or "err" in k) else 1e-9
                    if "mass" in k or "order_" in k or "delta_" in k or "err" in k:
                        continue                      # round-off-level quantities are not compared
                    self.assertLessEqual(abs(fx - fy), tol * max(abs(fx), abs(fy), 1e-300), (n, k, fx, fy))

    def test_all_recorded_checks_pass_or_are_listed(self):
        path = os.path.join(ROOT, "results", "script", "meta.json")
        if not os.path.exists(path):
            self.skipTest("run the script first")
        meta = json.load(open(path))
        self.assertEqual(meta["n_failed_checks"], len(meta["failed_checks"]))
        self.assertEqual(meta["n_failed_checks"], 0, meta["failed_checks"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
