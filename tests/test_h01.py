"""Tests for the H01 reader, the spine measurement and the measured-neck model run (stdlib unittest, offline)."""
import csv, json, math, os, sys, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import h01_reader as hr, h01_spines as hs, h01_model as hm, h01_fetch as hf, spine_neck as sn


def encode_compressed_segmentation(a, block=hr.BLOCK):
    """Independent reference encoder (single channel, uint64, array [x, y, z]) used only to test the decoder."""
    gx, gy, gz = (-(-a.shape[d] // block[d]) for d in range(3))
    headers = np.zeros(2 * gx * gy * gz, np.uint32); body = []; off = len(headers)
    for bz in range(gz):
        for by in range(gy):
            for bx in range(gx):
                blk = np.zeros(block, np.uint64)
                sub = a[bx * block[0]:(bx + 1) * block[0], by * block[1]:(by + 1) * block[1], bz * block[2]:(bz + 1) * block[2]]
                blk[:sub.shape[0], :sub.shape[1], :sub.shape[2]] = sub
                vals, inv = np.unique(blk.transpose(2, 1, 0).ravel(), return_inverse=True)
                bits = next(b for b in (0, 1, 2, 4, 8, 16, 32) if (1 << b) >= len(vals))
                words = np.zeros(-(-len(inv) * bits // 32), np.uint32)
                for i, v in enumerate(inv):
                    if bits:
                        words[i * bits // 32] |= np.uint32(int(v) << (i * bits % 32))
                tab = np.zeros(2 * len(vals), np.uint32); tab[0::2] = vals & np.uint64(0xFFFFFFFF); tab[1::2] = vals >> np.uint64(32)
                h = 2 * (bx + gx * (by + gy * bz))
                headers[h] = (bits << 24) | (off + len(words)); headers[h + 1] = off
                body += [words, tab]; off += len(words) + len(tab)
    return np.concatenate([np.array([1], np.uint32), headers] + body).tobytes()


class Reader(unittest.TestCase):
    def test_morton_bit_allocation(self):
        self.assertEqual(hr.BITS, [12, 12, 8])
        self.assertEqual(hr.morton((1, 0, 0)), 1); self.assertEqual(hr.morton((0, 1, 0)), 2); self.assertEqual(hr.morton((0, 0, 1)), 4)
        self.assertEqual(hr.morton((0, 0, 128)), 1 << 23)          # z has 8 bits: its top bit is the 24th interleaved bit
        self.assertEqual(hr.morton((256, 0, 0)), 1 << 24)          # above z's range only x and y alternate
        self.assertEqual(hr.morton((0, 256, 0)), 1 << 25)
        seen = {hr.morton((x, y, z)) for x in (0, 3, 900, 4030) for y in (0, 7, 2784) for z in (0, 5, 165)}
        self.assertEqual(len(seen), 36)

    def test_decoder_roundtrip(self):
        rng = np.random.default_rng(0)
        for shape in ((128, 128, 32), (37, 128, 13)):
            a = np.zeros(shape, np.uint64)
            a[10:90, 20:70, 3:11] = 4873639924; a[5:30, 60:128, :] = 2 ** 40 + 7
            a[rng.integers(0, shape[0], 300), rng.integers(0, shape[1], 300), rng.integers(0, shape[2], 300)] = rng.integers(1, 2 ** 62, 300).astype(np.uint64)
            out = hr.decode_compressed_segmentation(encode_compressed_segmentation(a), shape)
            self.assertTrue(np.array_equal(out, a))

    def test_cutout_save_load(self):
        m = np.random.default_rng(1).random((31, 17, 9)) > 0.5
        f = os.path.join(ROOT, "results", "_tmp_cut.npz"); os.makedirs(os.path.dirname(f), exist_ok=True)
        hf.save_cutout(f, m, np.array([1, 2, 3]), np.array([4, 5, 6])); m2, lo, post = hf.load_cutout(f); os.remove(f)
        self.assertTrue(np.array_equal(m, m2)); self.assertEqual(list(lo), [1, 2, 3])


class Measurement(unittest.TestCase):
    def test_phantom_recovery(self):
        m, post, tr = hs.phantom(L=800.0, d=100.0, seed=5)
        r = hs.measure(m, post, keep_profile=False)
        self.assertEqual(r["status"], "ok")
        self.assertLess(abs(r["L_nm"] / tr["L_nm"] - 1), 0.12); self.assertLess(r["tort"], 1.03)
        self.assertLess(abs(r["d_min_nm"] / 100 - 1), 0.12); self.assertLess(abs(r["int_ds_over_A_per_nm"] / tr["int_ds_over_A_per_nm"] - 1), 0.2)
        self.assertLess(abs(r["head_vol_um3"] / tr["head_vol_um3"] - 1), 0.08)
        self.assertGreaterEqual(r["bottleneck_factor"], 1.0)

    def test_phantom_pinch_is_seen(self):
        a = hs.measure(*hs.phantom(seed=6)[:2], keep_profile=False); b = hs.measure(*hs.phantom(seed=6, dmin=40.0, sigma=60.0)[:2], keep_profile=False)
        self.assertLess(b["d_min_nm"], 0.55 * a["d_min_nm"]); self.assertGreater(b["bottleneck_factor"], a["bottleneck_factor"] + 0.2)

    def test_shaft_synapse_rejected(self):
        m, post, tr = hs.phantom(seed=7)
        from scipy import ndimage as ndi
        centre = np.unravel_index(np.argmax(ndi.distance_transform_edt(m, sampling=hs.RES)), m.shape)     # deepest point of the shaft
        self.assertEqual(hs.measure(m, centre)["status"], "shaft_synapse")

    def test_empty_and_off_cell(self):
        z = np.zeros((40, 40, 10), bool)
        self.assertEqual(hs.measure(z, (5, 5, 5))["status"], "empty_cutout")
        z[0:3, 0:3, 0:2] = True
        self.assertEqual(hs.measure(z, (39, 39, 9))["status"], "synapse_off_cell")


class Model(unittest.TestCase):
    def test_variants(self):
        ds = np.full(30, 20e-9); d = np.linspace(80e-9, 160e-9, 30)
        v = hm.variants(ds, d, 1.25, 0.6e-6)
        q = lambda x, y: float((x / (math.pi * y ** 2 / 4)).sum())
        self.assertAlmostEqual(q(*v["straightened"][:2]) / q(ds, d), 1 / 1.25, places=12)
        self.assertLess(q(*v["uniform"][:2]), q(ds, d))
        self.assertAlmostEqual(float((math.pi * v["uniform"][1] ** 2 / 4 * ds).sum()), float((math.pi * d ** 2 / 4 * ds).sum()), delta=1e-30)
        self.assertEqual(v["measured_head"][2].head_diam, 0.6e-6)

    def test_recorded_runs(self):
        for who in ("script", "notebook"):
            d = os.path.join(ROOT, "results", who, "h01")
            if not os.path.exists(os.path.join(d, "meta.json")):
                self.skipTest("run h01_model.py first")
            meta = json.load(open(os.path.join(d, "meta.json")))
            self.assertEqual(meta["n_failed_checks"], 0, meta["failed_checks"]); self.assertGreaterEqual(meta["n_spines"], 200)

    def test_notebook_and_script_agree(self):
        a, b = (os.path.join(ROOT, "results", w, "h01", "spines.csv") for w in ("script", "notebook"))
        if not (os.path.exists(a) and os.path.exists(b)):
            self.skipTest("need both result sets")
        ra, rb = (list(csv.DictReader(open(f))) for f in (a, b))
        self.assertEqual(len(ra), len(rb))
        for x, y in zip(ra, rb):
            for k in x:
                if "err" in k or "balance" in k: continue
                try: fx, fy = float(x[k]), float(y[k])
                except ValueError:
                    self.assertEqual(x[k], y[k]); continue
                self.assertLessEqual(abs(fx - fy), 1e-9 * max(abs(fx), abs(fy), 1e-300), (k, fx, fy))

    def test_bundled_cutouts_remeasure(self):
        data = os.path.join(ROOT, "h01_data")
        if not os.path.exists(os.path.join(data, "candidates.csv")):
            self.skipTest("no H01 data")
        r = hm.remeasure(data, limit=24)
        self.assertTrue(r["ok"], r)


if __name__ == "__main__":
    unittest.main(verbosity=2)
