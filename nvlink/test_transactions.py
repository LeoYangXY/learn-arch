"""Offline regression and accounting invariants for the H20 warp model."""

import json
import unittest
from statistics import median
from unittest.mock import patch

from . import transactions as t
from .records import DATA, quantile, rows


class WarpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = json.loads(json.dumps(t.calibrate(DATA), allow_nan=False))

    def run_case(self, **kw):
        q = {
            "actor": 0,
            "peer": 1,
            "op": "load",
            "lanes": 32,
            "rows": 131072,
            "pitch_words": 1,
            "stride_bytes": 256,
            "iterations": 1,
            "offset_bytes": 0,
            "blocks": 312,
            "ilp": 4,
        }
        q.update(kw)
        return t.predict(self.params, q)

    def test_no_holdout_dependency(self):
        samples = list(rows(DATA, "access"))
        self.assertEqual(len(samples), 372)
        self.assertEqual(self.params["training_records"], 282)
        for x in samples:
            if t._held(x):
                del x["us"], x["kib"]
        with patch.object(t, "rows", return_value=iter(samples)):
            self.assertEqual(t.calibrate(DATA), self.params)

    def test_counter_units(self):
        x = {
            "actor": 1,
            "us": [10] * 9,
            "kib": {"1": {"tx": [5, 4], "rx": [18], "wire_tx": [27], "wire_rx": [36]}},
        }
        self.assertEqual(
            t._counts(x),
            {"tx_bytes": 1024, "rx_bytes": 2048, "raw_tx_bytes": 3072, "raw_rx_bytes": 4096},
        )

    def test_lane_masks(self):
        for n, load, write, raw in [
            (1, 32, 16, 48),
            (2, 32, 16, 32),
            (3, 32, 32, 64),
            (4, 32, 16, 32),
            (8, 32, 32, 48),
            (9, 64, 64, 96),
            (32, 128, 128, 144),
        ]:
            mask = (1 << n) - 1
            self.assertEqual(t._charge("load", mask), (load, load + 16))
            self.assertEqual(t._charge("store", mask), (write, raw))
            self.assertEqual(t._charge("atomic", mask), (write, raw + 16))

    def test_phase_cycle_and_boundaries(self):
        # Row starts at 0, 64, 0 (mod 128): four lines, twelve sectors.
        r = self.run_case(rows=3, stride_bytes=192, iterations=5)
        self.assertEqual(r["lines_per_pass"], 4)
        self.assertEqual(r["tx_bytes"], 0)
        self.assertEqual(r["rx_bytes"], 3 * 128 * 5)
        for offset, data, lines in [(0, 128, 1), (4, 160, 2), (32, 128, 2), (64, 128, 2), (128, 128, 1)]:
            r = self.run_case(offset_bytes=offset, rows=1)
            self.assertEqual((r["rx_bytes"], r["lines_per_pass"]), (data, lines))
        self.assertGreater(
            self.run_case(offset_bytes=32)["raw_rx_bytes"], self.run_case()["raw_rx_bytes"]
        )

    def test_pitch_and_repetition(self):
        p = self.run_case(rows=1, pitch_words=9, stride_bytes=1152)
        self.assertTrue(p["sector_holes"])
        self.assertEqual(p["rx_bytes"], 34 * 32)
        for op in ("load", "store", "atomic"):
            p = self.run_case(op=op, rows=1, pitch_words=32, stride_bytes=4096)
            self.assertEqual(p["tx_bytes"], 0 if op == "load" else 512)
            self.assertEqual(p["rx_bytes"], {"load": 1024, "atomic": 512, "store": 0}[op])
        args = {"rows": 1024, "stride_bytes": 131072, "iterations": 128}
        self.assertTrue(0.4 < self.run_case(op="store", **args)["store_fraction"] < 0.5)
        a = self.run_case(op="atomic", **args)
        self.assertEqual(a["rx_bytes"], 128 * 1024 * 128)
        self.assertEqual(a["tx_bytes"], a["rx_bytes"])

    def test_window(self):
        small = self.run_case(blocks=4, ilp=1)
        wider = self.run_case(blocks=4, ilp=8)
        busy = self.run_case()
        self.assertEqual(small["rx_bytes"], busy["rx_bytes"])
        self.assertGreater(small["raw_rx_bytes"], busy["raw_rx_bytes"])
        self.assertGreater(small["us"], 5 * wider["us"])
        self.assertGreater(wider["us"], busy["us"])
        with self.assertRaises(ValueError):
            self.run_case(stride_bytes=124)
        with self.assertRaises(ValueError):
            self.run_case(ilp=3)

    def test_validation(self):
        result = t.validate(self.params, DATA)
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result), 90)
        self.assertEqual(len({x["label"] for x in result}), 90)
        self.assertTrue(all(x["family"].startswith("warp_") and t._held(x["query"]) for x in result))
        errors = [abs(x["pred_us"] / x["actual_us"] - 1) for x in result]
        self.assertLess(median(errors), 0.05)
        self.assertLess(quantile(errors, 0.9), 0.12)


if __name__ == "__main__":
    unittest.main()
