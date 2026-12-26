"""Tests for the biophysical extension (stdlib unittest): python3 -W ignore -m unittest discover -s tests -v"""
import csv, json, math, os, sys, unittest
from dataclasses import replace
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import spine_neck as sn
import spine_biophys as sb

P = sn.Params(); B = sb.BioParams()
DS, DM = sn.BASE.discretize(P.n_neck)
FAST = replace(B, dt=1e-4, t_end=60e-3, ca_dt=2e-3, ca_t_end=2.0)


class Synapse(unittest.TestCase):
    def test_waveform_peak_is_one_and_causal(self):
        t = np.linspace(-1e-3, 30e-3, 300001)
        g = sb._dexp(t, B.tau_r_ampa, B.tau_d_ampa)
        self.assertAlmostEqual(g.max(), 1.0, places=8); self.assertEqual(g[t <= 0].max(), 0.0)

    def test_mg_unblock_monotone_and_bounded(self):
        v = np.linspace(-0.1, 0.05, 200); u = sb.mg_unblock(B, v)
        self.assertTrue(np.all(np.diff(u) > 0) and u.min() > 0 and u.max() < 1)
        self.assertEqual(float(sb.mg_unblock(replace(B, mg=0.0), -0.07)), 1.0)

    def test_small_conductance_equals_current_source(self):
        b = replace(FAST, g_ampa=1e-15, g_nmda=0.0)
        a = sb.synaptic(P, b, DS, DM); c = sb.synaptic(P, b, DS, DM, mode="current")
        self.assertAlmostEqual(a["Vh_epsp"] / c["Vh_epsp"], 1.0, places=5)

    def test_constant_conductance_steady_state(self):
        r = sb.synaptic(P, replace(B, t_end=2.0, dt=1e-3, g_nmda=0.0), DS, DM, const_g=2e-9)
        x = 2e-9 * r["R_in_head"]; Ed = B.E_syn - B.V_rest
        self.assertAlmostEqual(r["Vh_end"] / (Ed * x / (1 + x)), 1.0, places=6)

    def test_head_voltage_never_exceeds_reversal(self):
        r = sb.synaptic(P, replace(FAST, g_ampa=200e-9, g_nmda=50e-9), DS, DM)
        self.assertLess(r["Vh_epsp"], B.E_syn - B.V_rest)

    def test_conductance_response_is_sublinear_current_is_linear(self):
        f = lambda g, m: sb.synaptic(P, replace(FAST, g_ampa=g, g_nmda=0.0), DS, DM, mode=m)["Vd_epsp"]
        self.assertAlmostEqual(f(2e-9, "current") / f(1e-9, "current"), 2.0, places=9)
        self.assertLess(f(2e-9, "conductance") / f(1e-9, "conductance"), 1.95)

    def test_charge_balance(self):
        r = sb.synaptic(P, FAST, DS, DM)
        self.assertLess(abs(r["charge_balance_rel"]), 2e-3)

    def test_frozen_block_gives_no_nmda_gain(self):
        r = sb.synaptic(P, replace(FAST, mg_block=False), DS, DM)
        self.assertLessEqual(r["nmda_gain"], 1.0)
        self.assertGreater(sb.synaptic(P, FAST, DS, DM)["nmda_gain"], r["nmda_gain"])


class Calcium(unittest.TestCase):
    def test_mass_conserved_without_pump(self):
        r = sb.calcium(P, replace(FAST, gamma=0.0), DS, DM, pulse=True, keep_trace=True)
        self.assertLess(np.max(np.abs(r["_total"] / r["_total"][0] - 1)), 1e-10)
        self.assertGreaterEqual(r["ca_min"], -1e-12)

    def test_budget_closes_with_pump(self):
        s = sb.synaptic(P, FAST, DS, DM, keep_trace=True)
        r = sb.calcium(P, FAST, DS, DM, s["_t"], s["_IN"])
        self.assertLess(abs(r["ca_budget_rel_err"]), 2e-3)
        self.assertAlmostEqual(r["ca_injected_mol"], B.f_ca * s["Q_nmda"] / (2 * sb.FARADAY), delta=1e-9 * r["ca_injected_mol"])

    def test_buffer_is_a_time_rescale(self):
        f = lambda k: sb.calcium(P, replace(B, gamma=0.0, kappa=k, ca_t_end=0.5 * (1 + k), ca_dt=2.5e-4 * (1 + k)), DS, DM, pulse=True)["ca_decay_1e"]
        self.assertAlmostEqual(f(20.0) / f(0.0), 21.0, places=9)

    def test_leaky_cable_formula(self):
        for tort in (1.0, 3.0):
            nk = replace(sn.BASE, tort=tort); ds, dm = nk.discretize(P.n_neck)
            r = sb.calcium(P, B, ds, dm, pulse=True)
            an, lam = sb.uniform_escape_analytic(P, B, nk)
            self.assertLess(abs(r["ca_frac_escaped"] / an - 1), 0.05)

    def test_equal_resistance_necks_differ_only_in_calcium(self):
        rows = sb.exp_iso_R(P, FAST)
        R = [r["R_neck_analytic"] for r in rows]; self.assertLess(max(R) / min(R) - 1, 1e-12)
        V = [r["Vd_epsp"] for r in rows]; self.assertLess(max(V) / min(V) - 1, 2e-3)
        e = [r["ca_frac_escaped"] for r in rows]; self.assertGreater(e[0] / e[-1], 2.0)

    def test_no_pump_restores_passive_ordering(self):
        """Without pumps the iso-resistance necks pass (almost) all Ca: the arc-length effect needs neck pumps."""
        rows = sb.exp_iso_R(P, replace(FAST, gamma=0.0, ca_t_end=12.0, ca_dt=4e-3))
        e = [r["ca_frac_escaped"] for r in rows]
        self.assertGreater(min(e), 0.97)


class Controls(unittest.TestCase):
    def test_bending_negative_control(self):
        rows = sb.exp_bB(P, FAST)
        for k in ("Vh_epsp", "Vd_epsp", "Q_nmda", "ca_head_peak", "ca_frac_escaped"):
            v = np.array([r[k] for r in rows]); self.assertLess(v.max() / v.min() - 1, 1e-8, k)

    def test_replay_and_recorded_checks(self):
        for who in ("script", "notebook"):
            d = os.path.join(ROOT, "results", who, "biophys")
            if not os.path.exists(os.path.join(d, "trace_biophys.json")):
                self.skipTest("run spine_biophys.py first")
            out = sb.replay(os.path.join(d, "trace_biophys.json")); self.assertTrue(out["ok"], out)
            # Bit-identity is reported, not asserted: it holds only on the BLAS
            # build the trace was written on. The passive replay test in
            # test_spine_neck.py checks the same tolerance and no more.
            if not out["bit_identical"]:
                print("replay matched to %.1e but is not bit-identical on this build" % out["max_rel_diff"])
            meta = json.load(open(os.path.join(d, "meta.json"))); self.assertEqual(meta["n_failed_checks"], 0, meta["failed_checks"])

    def test_notebook_and_script_agree(self):
        a, b = (os.path.join(ROOT, "results", w, "biophys") for w in ("script", "notebook"))
        if not (os.path.exists(os.path.join(a, "bA.csv")) and os.path.exists(os.path.join(b, "bA.csv"))):
            self.skipTest("need both result sets")
        for n in ["bA", "bB", "bC", "pair", "iso_R", "g_sweep", "gamma_sweep", "mg_control"] + [f"per_seed/seed_{s:02d}" for s in sn.MC_SEEDS]:
            ra, rb = (list(csv.DictReader(open(os.path.join(d, n + ".csv")))) for d in (a, b))
            self.assertEqual(len(ra), len(rb), n)
            for x, y in zip(ra, rb):
                for k in x:
                    if "err" in k or "balance" in k or "left" in k or "min" in k: continue
                    try: fx, fy = float(x[k]), float(y[k])
                    except ValueError:
                        self.assertEqual(x[k], y[k], (n, k)); continue
                    if math.isnan(fx) and math.isnan(fy): continue
                    self.assertLessEqual(abs(fx - fy), 1e-9 * max(abs(fx), abs(fy), 1e-300), (n, k, fx, fy))


if __name__ == "__main__":
    unittest.main(verbosity=2)
