"""Conservation, ordering, and held-out checks. No CUDA imports or devices."""

import json
import subprocess
import sys
import unittest
from collections import Counter
from itertools import permutations

from . import addressing, fabric, model, replay, striping
from .records import DATA, health, read_json, rows
from .workloads import GPU, MODES, PAIRS, M, bulk_cases, flow


class Machine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = model.load()
        cls.layout = cls.p["fabric"]["layout"]

    def predict(self, q, **options):
        return model.simulate(self.p, q, **options)

    def example(self, name):
        return read_json(DATA.parent.parent / "examples", name)

    def test_profile_and_splits(self):
        self.assertEqual(model.fit(DATA), self.p)
        seen = {model.key(c) for s in model.TRAIN for c in bulk_cases(s)}
        for stage, n in (("test", 998), ("stress", 113)):
            cases = model.checked_cases(DATA, stage)
            keys = set(map(model.key, cases))
            self.assertEqual(len(keys), n)
            self.assertTrue(keys.isdisjoint(seen))
            seen.update(keys)
            self.assertNotIn(stage + ".jsonl.gz", self.p["evidence_sha256"])
            for folder in (DATA, DATA / "repeat"):
                run = health(folder, stage)
                self.assertLess(run["forecast"]["frozen_utc"], run["start_utc"])
                self.assertEqual(run["forecast"]["profile_sha256"], model.digest(model.PROFILE))

    def test_real_ports_and_permutations(self):
        layout = self.layout
        ports = {(link["switch"], link["port"]) for g in layout["devices"] for link in g["links"]}
        self.assertEqual(len(ports), 144)
        for a, b in PAIRS:
            fwd = fabric.path_map(layout, a, b)
            rev = fabric.path_map(layout, b, a)
            self.assertEqual(sorted(fwd), list(range(18)))
            self.assertEqual([rev[i] for i in fwd], list(range(18)))
        for a, b, c in permutations(GPU, 3):
            first = fabric.path_map(layout, a, b)
            second = fabric.path_map(layout, b, c)
            self.assertEqual([second[i] for i in first], fabric.path_map(layout, a, c))
        entry = self.predict({"kind": "path", "src": 0, "dst": 1, "link": 0})
        self.assertEqual((entry["switch_in"], entry["switch_out"], entry["rx_link"]), (47, 58, 4))
        checks = fabric.audit_paths(layout, DATA)
        self.assertEqual((checks["tested_chunks"], checks["tested_volumes"]), (4520, 4032))
        self.assertEqual((checks["wrong_chunks"], checks["wrong_volumes"]), (0, 0))

    def test_unseen_pages(self):
        anchors = addressing.discover(DATA)
        self.assertEqual(anchors, [8, 12, 13, 0, 3])
        page = addressing.Page.fit(anchors)
        self.assertEqual([page.link(i) for i in range(4)], [8, 9, 16, 17])
        self.assertEqual(
            self.p["striping"]["alias_matches"],
            {"alias": [320, 320], "repeat": [320, 320], "replace": [31, 320]},
        )
        # Reconstruct without any data from the random checks.
        n = 0
        for c in rows(DATA, "colors"):
            page = addressing.Page.fit(striping.decode(c["anchors"]["rx"], 5))
            for check in c["checks"]:
                self.assertFalse(set(check["indices"]) & set(addressing.SEEDS))
                expected = [page.link(i) for i in check["indices"]]
                self.assertEqual(expected, striping.decode(check["rx"], len(expected)))
                n += len(expected)
        self.assertEqual(n, 20480)
        with self.assertRaises(ValueError):
            addressing.Page.fit([0] * 5)
        with self.assertRaises(ValueError):
            striping.decode([0] * 18, 5)
        with self.assertRaises(ValueError):
            striping.decode([8, 8] + [0] * 16, 1)

    def test_address_to_trace(self):
        q = self.example("address")
        r = self.predict(q)
        self.assertEqual([i for i, b in enumerate(r["rx_bytes"]) if b], [8, 9, 16, 17])
        self.assertEqual([i for i, b in enumerate(r["tx_bytes"]) if b], [2, 3, 10, 15])
        f = {
            "src": 1,
            "dst": 0,
            "bytes": 1024,
            "mode": "sm_pull",
            "page": {"anchors": q["anchors"], "offset_bytes": 0},
        }
        trace = self.predict({"flows": [f], "count": 4}, trace=True)
        self.assertEqual(trace["traffic"]["tx_bytes"][1], [4 * x for x in r["tx_bytes"]])
        self.assertEqual(trace["traffic"]["rx_bytes"][0], [4 * x for x in r["rx_bytes"]])
        self.assertEqual(sum(trace["traffic"]["switch_bytes"].values()), 4096)
        self.assertGreater(trace["traffic"]["raw_rx_bytes"][1], 0)

    def test_indexed_blind_replay(self):
        q = self.example("indexed")
        original = next(x for x in rows(DATA, "replay") if x["seq"] == 3)
        self.assertEqual(q, original["query"])
        r = self.predict(q)
        self.assertAlmostEqual(r["us"], 736.89333, places=4)
        checks, counters = replay.validate(self.p, DATA, model.digest(model.PROFILE))
        self.assertEqual(len(checks), 96)
        self.assertEqual((counters["n"], counters["wrong"]), (14040, 0))

    def test_same_switch_vs_same_port(self):
        q = self.example("ports")
        hot = self.predict(q)
        self.assertEqual(hot["bottlenecks"], [{"gpu": 0, "link": 0}])
        self.assertEqual(hot["rx_bytes"][0][0], 4 * 7077888)
        for col, f in zip((0, 1, 4, 5), q["flows"]):
            f["link"] = self.layout["ports"][f["src"]][col]
        spread = self.predict(q)
        self.assertGreater(hot["us"] / spread["us"], 3.9)
        self.assertEqual(sum(spread["rx_bytes"][0]), sum(hot["rx_bytes"][0]))
        for col, f in zip((0, 2, 6, 8), q["flows"]):
            f["link"] = self.layout["ports"][f["src"]][col]
        self.assertEqual(self.predict(q)["us"], spread["us"])

    def test_service_and_duplex(self):
        def service(*flows):
            return self.predict({"timing": "service", "flows": list(flows)})["us"]

        a = flow(0, 1, 32 * M)
        base = service(a)
        self.assertAlmostEqual(base, 32 * M / (1000 * self.p["fabric"]["modes"]["ce_push"]["gbps"]))
        self.assertAlmostEqual(service(a, flow(2, 3, 32 * M)), base)
        self.assertAlmostEqual(service(a, flow(0, 2, 32 * M)), 2 * base)
        self.assertAlmostEqual(service(dict(a, tx_weights=[1] + [0] * 17)), 18 * base)
        self.assertAlmostEqual(service(dict(a, tx_weights=[1] * 18)), base)
        duplex = service(a, flow(1, 0, 32 * M))
        self.assertLess(base, duplex)
        self.assertLess(duplex, 1.2 * base)

    def test_later_work_cannot_change_an_earlier_launch(self):
        for mode in MODES:
            first = flow(0, 1, M, mode)
            alone = self.predict({"flows": [first]})["flows"][0]
            later = flow(2, 3, M, mode, 200)
            combined = self.predict({"flows": [first, later]})
            self.assertEqual(alone, combined["flows"][0], mode)

    def test_clock_credit_is_bounded_by_actual_wait(self):
        gate = self.p["fabric"]["gate_us"]
        for mode in MODES:
            start = self.predict({"flows": [flow(0, 1, M, mode)]})["us"]
            for delay in (0, 0.001, 1, 3, gate, 4, 16, 100):
                with self.subTest(mode=mode, delay=delay):
                    f = flow(0, 1, M, mode, delay)
                    q = {"flows": [f]}
                    self.assertAlmostEqual(self.predict(q)["us"], start + max(0, delay - gate))
                    service = self.predict(dict(q, timing="service"))["us"]
                    self.assertAlmostEqual(
                        service, delay + start - self.p["fabric"]["modes"][mode]["launch_us"]
                    )
        first = dict(flow(0, 1, M), id="a")
        second = dict(flow(2, 3, M), after=["a"])
        baseline = self.predict({"flows": [first, second]})
        second["release_us"] = 1  # already satisfied when the predecessor finishes
        self.assertEqual(self.predict({"flows": [first, second]})["us"], baseline["us"])

    def test_extrapolation_warnings(self):
        a = dict(flow(0, 1, M, "ce_pull"), id="a")
        b = dict(flow(0, 2, M, "ce_pull"), after=["a"])
        self.assertIn("ordered ce_pull", " ".join(self.predict({"flows": [a, b]})["warnings"]))
        self.assertIn("shared-source", " ".join(self.predict(self.example("side"))["warnings"]))

    def test_gather_efficiency_and_scope(self):
        for c in rows(DATA, "gather"):
            if c["split"] == "cal" and c["label"].startswith("spread"):
                from statistics import median

                r = striping.predict(self.p["striping"], c)
                self.assertLess(abs(r["us"] / median(c["us"]) - 1), 0.012, c["label"])
                self.assertFalse(r["extrapolated_launch"])
                other = striping.predict(self.p["striping"], dict(c, passes=1))
                self.assertTrue(other["extrapolated_launch"])
                self.assertEqual(other["us"], max(other["hottest_us"], other["endpoint_us"]))

    def test_stagger_and_dependencies(self):
        for q in (
            self.example("side"),
            {
                "flows": [
                    {"id": "a", "src": 0, "dst": 1, "bytes": M},
                    {"id": "b", "src": 1, "dst": 2, "bytes": 2 * M, "after": ["a"]},
                    {"id": "c", "src": 5, "dst": 2, "bytes": 3 * M, "release_us": 120, "after": ["b"]},
                ]
            },
        ):
            r = self.predict(q, trace=True)
            bytes_by_id = Counter()
            for span in r["intervals"]:
                self.assertGreater(span["end_us"], span["start_us"])
                for k, v in span["gbps"].items():
                    bytes_by_id[k] += 1000 * v * (span["end_us"] - span["start_us"])
            times = {x["id"]: x["finish_us"] for x in r["flows"]}
            for f, event in zip(q["flows"], r["flows"], strict=True):
                self.assertAlmostEqual(bytes_by_id[f["id"]], f["bytes"], places=3)
                self.assertGreaterEqual(event["issue_us"], f.get("release_us", 0))
                self.assertTrue(all(event["ready_us"] >= times[k] for k in f.get("after", [])))
            self.assertEqual(r["us"], max(times.values()))
        self.assertEqual(r["flows"][-1]["ready_us"], 120)

    def test_coupling_and_schedules(self):
        q = self.example("side")
        shared = self.predict(q)
        q["flows"][-1]["src"] = 4
        independent = self.predict(q)
        self.assertGreater(shared["flows"][-1]["finish_us"], 6 * independent["flows"][-1]["finish_us"])
        q = self.example("alltoall")
        rotate = self.predict(q)
        self.assertEqual(len(rotate["flows"]), 56)
        self.assertGreater(self.predict(dict(q, schedule="column"))["us"], 3 * rotate["us"])
        q.update(schedule="unordered", gpus=[3, 5, 0, 7])
        a = self.predict(q, seed=42, samples=9)
        self.assertEqual(a, self.predict(q, seed=42, samples=9))
        self.assertEqual(a["order_samples"], 9)
        self.assertLessEqual(a["order_p10_us"], a["us"])
        self.assertLessEqual(a["us"], a["order_p90_us"])

    def test_reject_invalid(self):
        a = flow(0, 1, M)
        for q in (
            {"flows": []},
            {"flows": [dict(a, after=["0"])]},
            {"flows": [dict(a, id="x", after=["y"]), dict(a, id="y", after=["x"])]},
            {"flows": [dict(a, id=0), dict(a, id="0")]},
            {"flows": [dict(a, after=["missing"])]},
            {"flows": [dict(a, dst=True)]},
            {"flows": [dict(a, release_us=float("nan"))]},
            {"flows": [dict(a, tx_weights=[0] * 18)]},
            {"flows": [dict(a, tx_weights=[1] * 17)]},
            {"flows": [dict(a, tx_weights=[float("inf")] * 18)]},
            {"flows": [a], "magic": 1},
            {"flows": [a, a], "count": 3},
            {"kind": "alltoall", "bytes": M, "gpus": [2, 2]},
            dict(self.example("address"), offset_bytes=2 * M - 256),
            {"kind": "path", "src": 2, "dst": 1, "link": 18},
        ):
            with self.subTest(q=q), self.assertRaises(ValueError):
                self.predict(q)

    def test_extensions(self):
        q = {"kind": "tma_pull", "src": 1, "dst": 0, "tile": 16384, "bytes": 11 * M}
        r = self.predict(q)
        self.assertEqual(r["tiles"], 704)
        self.assertFalse(r["extrapolated_pair"])
        self.assertTrue(35 < r["us"] < 40)
        hot = {"kind": "hotspot", "op": "atom", "layout": "hot", "initiators": 1}
        self.assertGreater(
            self.predict(dict(hot, layout="dense"))["gops"], 100 * self.predict(hot)["gops"]
        )
        for bad in (dict(q, tile=512), dict(q, src=0), dict(hot, initiators=8), dict(hot, dst=2)):
            with self.assertRaises(ValueError):
                self.predict(bad)

    def test_offline_cli(self):
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-m", "nvlink", "simulate", "-"],
            cwd=DATA.parents[2],
            input=json.dumps(self.example("ports")),
            capture_output=True,
            check=True,
            text=True,
        )
        self.assertAlmostEqual(json.loads(result.stdout)["us"], 1355.210667, places=4)
