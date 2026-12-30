"""Read-only checks against the recorded H20 auxiliary run."""

import csv
import itertools
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from . import primitives as p

DATA = Path(__file__).parent / "data" / "h20"
CHAINS = ("chase_hot", "chase_large", "atomic_add_system", "pingpong_rtt")
LAUNCHES = ("multicast_store", "ld_reduce_add")


class PrimitiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = json.loads(json.dumps(p.calibrate(DATA), allow_nan=False))

    def test_capture(self):
        run = json.loads((DATA / "aux-run.json").read_text())
        self.assertTrue(run["verified"])
        self.assertEqual((run["stage"], run["trials"]), ("aux", 9))
        self.assertFalse(
            any(v for gpu in run["error_delta"].values() for values in gpu.values() for v in values)
        )
        topology = json.loads((DATA / "topology.json").read_text())
        self.assertEqual(topology["gpu"], "NVIDIA H20")
        self.assertEqual([len(d["links"]) for d in topology["devices"]], [18] * 8)
        ports = [Counter(link["switch"] for link in d["links"]) for d in topology["devices"]]
        self.assertEqual(sorted(ports[0].values()), [4, 4, 5, 5])
        self.assertTrue(all(counts == ports[0] for counts in ports))

    def test_train_excludes_entire_holdout(self):
        reader = csv.DictReader

        def masked(stream):
            for row in reader(stream):
                if "dst" in row:
                    held = int(row["dst"]) == (int(row["src"]) + 3) % 8
                else:
                    b = int(row["bytes"])
                    held = b != 2 ** (b.bit_length() - 1)
                if held:
                    row.update(elapsed_ns="masked", ns_per_op="masked", us="masked")
                yield row

        with patch.object(csv, "DictReader", masked):
            self.assertEqual(p.calibrate(DATA), self.params)

    def test_roles_and_units(self):
        def latency(kind, src, dst, steps=1):
            result = p.predict(self.params, {"kind": kind, "src": src, "dst": dst, "steps": steps})
            self.assertAlmostEqual(result["us"] * 1000, steps * result["ns_per_op"])
            return result["us"]

        self.assertEqual(self.params["slow_remote_actors"], [4])
        for kind in CHAINS[:3]:
            self.assertGreater(latency(kind, 4, 0), latency(kind, 0, 4))
            self.assertEqual(latency(kind, 0, 4), latency(kind, 0, 1))
            self.assertGreater(latency(kind, 0, 4), latency(kind, 0, 0))
        self.assertLess(latency("atomic_add_system", 4, 4), latency("atomic_add_system", 0, 0))
        self.assertAlmostEqual(latency("pingpong_rtt", 0, 1, 2048), 2048 * latency("pingpong_rtt", 1, 0))
        self.assertTrue(2.5 < latency("pingpong_rtt", 0, 1) < 2.8)

    def test_launch_and_counters(self):
        sizes = defaultdict(list)
        with (DATA / "multicast.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if int(row["trial"]) == 0:
                    sizes[row["kind"], int(row["group"])].append(int(row["bytes"]))
        counters = json.loads((DATA / "multicast-counters.json").read_text())
        self.assertEqual(len(counters), 6)
        for sweep in counters:
            kind, group = sweep["kind"], sweep["group"]
            lengths = sizes[kind, group]
            self.assertEqual(len(lengths), 23)
            self.assertEqual(sweep["input_bytes"], (5 + 9) * sum(lengths))
            unit = sweep["input_bytes"] / 1024
            store = kind == "multicast_store"
            for gpu, counts in sweep["kib"].items():
                member = int(gpu) < group
                tx = member and (not store or gpu == "0")
                rx = member and (store or gpu == "0")
                for direction, expected in (("tx", tx), ("rx", rx)):
                    data = sum(counts[direction])
                    self.assertAlmostEqual(data / unit, int(expected), delta=1e-5)
                    self.assertGreater(sum(counts["wire_" + direction]), data)
            us = []
            for b in sorted(lengths + [2**21 - 16, 2**21 + 16]):
                result = p.predict(self.params, {"kind": kind, "src": 0, "group": group, "bytes": b})
                self.assertEqual(result["effective_bytes"], b)
                self.assertEqual(result["data_tx_bytes"], b if store else group * b)
                self.assertEqual(result["data_rx_bytes"], group * b if store else b)
                us.append(result["us"])
            self.assertTrue(all(a < b for a, b in itertools.pairwise(us)))

    def test_invalid_queries(self):
        for query in (
            {"kind": "chase_hot", "src": 0, "dst": 8, "steps": 3},
            {"kind": "atomic_add_system", "src": 0, "dst": 1, "steps": 0},
            {"kind": "pingpong_rtt", "src": 2, "dst": 2, "steps": 1},
            {"kind": "ld_reduce_add", "src": 1, "group": 2, "bytes": 4096},
            {"kind": "multicast_store", "src": 0, "group": 3, "bytes": 4096},
            {"kind": "multicast_store", "src": 0, "group": 4, "bytes": 4097},
        ):
            with self.assertRaises(ValueError):
                p.predict(self.params, query)

    def test_validation(self):
        before = json.dumps(self.params, sort_keys=True)
        rows = p.validate(self.params, DATA)
        self.assertEqual(before, json.dumps(self.params, sort_keys=True))
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        self.assertEqual(
            Counter(r["family"] for r in rows), {k: 8 if k in CHAINS else 24 for k in CHAINS + LAUNCHES}
        )
        actual = {(r["family"], r["label"]): r["actual_us"] for r in rows}
        self.assertEqual(len(actual), 80)
        self.assertEqual(actual["atomic_add_system", "4->7 steps=4096"], 3690.208)
        self.assertEqual(actual["ld_reduce_add", "src=0 group=8 bytes=393216"], 12.288)
        for kind in CHAINS + LAUNCHES:
            errors = [abs(r["pred_us"] / r["actual_us"] - 1) for r in rows if r["family"] == kind]
            self.assertLess(mean(errors), 0.01, kind)
            self.assertLess(max(errors), 0.05, kind)


if __name__ == "__main__":
    unittest.main()
