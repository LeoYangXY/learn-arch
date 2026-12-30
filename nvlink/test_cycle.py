"""Architectural contracts and CPU-only replays for the clocked candidate."""

import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from random import Random

from . import cycle, model
from .cycle import cli, validation, window
from .cycle.configuration import compile_request
from .records import DATA, health, read_json, table


def read(**kwargs):
    return dict({"op": "read", "src": 1, "dst": 0, "link": 4, "bytes": 128}, **kwargs)


class RecordedClock(unittest.TestCase):
    def test_frozen_forecasts(self):
        p = model.load()
        folder = DATA.parent / "h20-cycle"
        for where, count in ((folder, 96), (folder / "confirm", 160)):
            with self.subTest(folder=where):
                results = window.validate(where, p, model.digest(model.PROFILE), recompute=False)
                self.assertEqual(len(results), count)
                self.assertEqual(sum(x["nonmatching_counters"] for x in results), 0)
        fit = window.fit_return(p, folder)
        self.assertEqual(fit, health(folder / "confirm", "window")["forecast"]["cohort_fit"])
        groups, entries = validation.placement(folder / "confirm", fit)
        self.assertEqual(sum(x["complete"] for x in groups.values()), 8 * 78)
        self.assertEqual(sum(x["consistent"] for x in groups.values()), 1872)
        self.assertEqual(
            validation.endpoint_profile(model.digest(model.PROFILE), fit, entries),
            read_json(folder / "validation", "endpoint"),
        )

    def test_invalid_resources(self):
        p = model.load()
        for q in (
            {"flows": [read(src=0)]},
            {"flows": [read(after=["0"])]},
            {"flows": [read(link=-1)]},
            {"flows": [read(txn_bytes=96)]},
            {"flows": [read(chains=32, steps=4)]},
            {"flows": [read(op="atomic", txn_bytes=128)]},
            {"flows": [read(release_cycle=4, release_us=1)]},
            {"flows": [read(foo=True)]},
            {"flows": [read(link=0, tx_links=[0, 1])]},
            {"workload": {"kind": "multicast_store", "group": 8, "bytes": 256}},
            {"workload": {"kind": "bulk", "flows": [read()], "count": 2}},
            {"preset": "unknown", "flows": [read()]},
        ):
            with self.subTest(q=q), self.assertRaises(ValueError):
                compile_request(p, q)
        for config in (
            {"vcs": 1},
            {"vc_mode": "voq", "vcs": 4},
            {"credit_delay": 0},
            {"flit_bytes": 17},
            {"tags": True},
            {"arbiter": "random"},
            {"link_period": 8, "link_delay": 2},
            {"output_flits": 0},
            {"mystery": 1},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                compile_request(p, {"flows": [read()], "config": config})


@unittest.skipUnless(cycle.ENGINE.is_file(), "make -C nvlink cycle to run native tests")
class TickTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = model.load()

    def sim(self, *flows, config=None, **kwargs):
        return model.simulate(
            self.p,
            {
                "kind": "cycle",
                "flows": list(flows or (read(),)),
                "check": True,
                "config": config or {},
                **kwargs,
            },
        )

    def test_one_read_hand_schedule(self):
        # Independent hand counts. No inferred latency or hardware measurements
        # in this test: one head path 1+12+1+1+1+1+12+1=30; 8 tail slots.
        r = self.sim(read(service_cycles=5), trace={"cycles": 120})
        self.assertEqual((r["transactions"], r["packets"], r["flits"]), (1, 2, 10))
        self.assertEqual(r["cycles"], 30 + 5 + 30 + 8 + 2)
        self.assertEqual(r["drain_cycle"], 30 + 5 + 30 + 8 + 16)
        events = r["trace"]["events"]
        heads = {(e["event"], e["kind"]): e["cycle"] for e in events if e["flit"] == 0}
        expected = {
            "issue": 0,
            "gpu_tx": 1,
            "switch_in": 13,
            "route": 14,
            "vc_alloc": 14,
            "grant": 15,
            "traverse": 16,
            "switch_out": 17,
            "switch_tx": 17,
            "gpu_in": 29,
            "memory_begin": 30,
            "up_credit": 31,
            "down_credit": 46,
            "memory_done": 35,
        }
        for name, tick in expected.items():
            self.assertEqual(heads[name, "read_req"], tick, name)
        self.assertEqual(heads["response", "read_data"], 35)
        self.assertEqual(
            [e["cycle"] for e in events if e["event"] == "gpu_tx" and e["kind"] == "read_data"],
            list(range(36, 45)),
        )
        self.assertEqual(
            [(e["from_port"], e["to_port"]) for e in events if e["event"] == "grant" and e["flit"] == 0],
            [("0:0", "1:4"), ("1:4", "0:0")],
        )
        self.assertEqual(r["ports"][0]["rx_data_bytes"], 128)
        self.assertEqual(r["ports"][0]["tx_data_bytes"], 0)

    def test_serialization_and_stage_latency(self):
        base = self.sim(read(service_cycles=5))["cycles"]
        for knob, n in (
            ("link_delay", 4),
            ("crossbar_cycles", 2),
            ("arb_cycles", 2),
            ("route_cycles", 2),
            ("alloc_cycles", 2),
            ("retire_cycles", 1),
        ):
            old = cycle.configuration.BASE[knob]
            t = self.sim(read(service_cycles=5), config={knob: old + 1})["cycles"]
            self.assertEqual(t - base, n, knob)
        self.assertEqual(
            self.sim(read(service_cycles=5), config={"link_period": 4})["cycles"] - base, 24
        )
        # Halving bytes per flit doubles data slots and splits the request as well.
        self.assertEqual(self.sim(config={"flit_bytes": 8})["flits"], 20)

    def test_split_transactions_and_nonmonotone_masks(self):
        r = self.sim(read(bytes=268, txn_bytes=256, packet_bytes=64, window=1), trace={"cycles": 3500})
        a = r["flows"][0]
        self.assertEqual((a["issued"], a["retired"], a["packets"]), (2, 2, 10))
        self.assertEqual(a["response_data_bytes"], 256 + 32)
        done = [e for e in r["trace"]["events"] if e["event"] == "fragment_done"]
        self.assertEqual(Counter(e["txn"] for e in done), {1: 4, 2: 1})
        for n, data in [(4, 16), (8, 16), (12, 32), (16, 16)]:
            a = self.sim(read(op="write", bytes=n))["flows"][0]
            self.assertEqual((a["request_data_bytes"], a["response_data_bytes"]), (data, 0))
        self.assertEqual(self.sim(read(op="posted"))["packets"], 1)
        self.assertEqual(self.sim(read(op="write"))["packets"], 2)

    def test_reassembly_out_of_order_and_tag_reuse(self):
        r = self.sim(
            read(id="slow", service_cycles=100),
            read(id="fast", service_cycles=1),
            read(id="third", service_cycles=5),
            config={"tags": 2},
            trace={},
        )
        log = r["trace"]["events"]
        issued = [e for e in log if e["event"] == "issue"]
        retired = [e for e in log if e["event"] == "retire"]
        self.assertEqual(len({e["txn"] for e in issued}), 3)
        self.assertEqual(retired[0]["flow"], "fast")
        self.assertEqual(retired[0]["tag"], issued[-1]["tag"])
        self.assertGreaterEqual(issued[-1]["cycle"], retired[0]["cycle"])
        self.assertEqual(r["gpus"][0]["peak_tags"], 2)
        self.assertGreater(sum(f["tag_wait"] for f in r["flows"]), 0)

    def test_credit_conservation_and_backpressure(self):
        q = read(bytes=1024, service_cycles=5)
        conf = {"ingress_flits": 2, "receiver_flits": 1, "output_flits": 1, "rx_period": 7}
        a = self.sim(q, config=conf, trace={"cycles": 5000, "limit": 50000})
        self.assertGreater(a["cycles"], self.sim(q)["cycles"])
        self.assertGreater(sum(p["downstream_credit_stalls"] for p in a["ports"]), 0)
        self.assertGreater(sum(p["upstream_credit_stalls"] for p in a["ports"]), 0)
        self.assertFalse(a["trace"]["truncated"])
        for s in a["trace"]["cycles"]:
            self.assertEqual(
                s["up_credit"] + s["up_flight"] + s["switch_input"] + s["up_credit_return"], 8
            )
            self.assertEqual(
                s["down_credit"] + s["down_flight"] + s["gpu_input"] + s["down_credit_return"], 4
            )
        self.assertEqual(a["trace"]["cycles"][-1]["down_credit"], 4)
        self.assertIn("no_down_credit", {e["event"] for e in a["trace"]["events"]})

    def test_dependencies_tags_and_burst_pacing(self):
        a = read(id="a", bytes=384, issue_gap=3, burst=2, pause_cycles=9, release_cycle=5)
        b = read(id="b", after=["a"], startup_cycles=7)
        c = read(id="c", after=["a", "b"], release_cycle=4100)
        r = self.sim(a, b, c, trace={"cycles": 5500})
        self.assertEqual(
            [e["cycle"] for e in r["trace"]["events"] if e["event"] == "issue" and e["flow"] == "a"],
            [5, 8, 18],
        )
        x, y, z = r["flows"]
        self.assertEqual(y["first_issue_cycle"], x["finish_cycle"] + 7)
        self.assertEqual(z["first_issue_cycle"], 4100)
        self.assertEqual(x["finish_cycle"], self.sim(a)["cycles"])
        with self.assertRaisesRegex(ValueError, "max_cycles"):
            self.sim(max_cycles=4)

    def test_vc_liveness_counterexample(self):
        cfg = {
            "vc_mode": "shared",
            "vcs": 1,
            "receiver_flits": 1,
            "ingress_flits": 1,
            "output_flits": 1,
            "inject_packets": 1,
            "service_slots": 1,
            "tags": 32,
            "credit_delay": 8,
        }
        pair = [
            read(bytes=128 * 15, service_cycles=1),
            read(src=0, dst=1, link=0, bytes=128 * 15, service_cycles=1),
        ]
        with self.assertRaisesRegex(ValueError, "no forward progress"):
            self.sim(*pair, config=cfg)
        split = self.sim(*pair, config=dict(cfg, vcs=2, vc_mode="split"))
        self.assertEqual(split["transactions"], 30)

    def test_atomic_and_remote_limits(self):
        load = read(op="atomic", service_cycles=32, bytes=512)
        independent = self.sim(load, config={"atomic_gap": 16})
        hot = self.sim(dict(load, atomic_word=0), config={"atomic_gap": 16})
        self.assertGreater(hot["cycles"], independent["cycles"] * 2)
        self.assertGreater(hot["gpus"][0]["atomic_rejections"], 0)
        self.assertEqual(hot["ports"][0]["tx_data_bytes"], 16 * 128)
        self.assertEqual(hot["ports"][0]["rx_data_bytes"], 16 * 128)
        blocked = self.sim(read(bytes=1024), config={"service_slots": 1})
        self.assertGreater(blocked["gpus"][1]["target_rejections"], 0)
        self.assertEqual(blocked["gpus"][1]["peak_service_slots"], 1)

    def test_input_output_exclusion_and_candidate_difference(self):
        paths = self.p["fabric"]["layout"]["ports"]
        jobs = [
            read(src=s, dst=d, link=paths[s][0], op="write", bytes=8192, service_cycles=30)
            for s, d in [(0, 7), (0, 5), (2, 5), (2, 6), (1, 6), (4, 7), (3, 7), (0, 6)]
        ]
        finishes = set()
        for rule in ("rr", "oldest", "islip"):
            r = self.sim(*jobs, config={"arbiter": rule}, trace={"cycles": 128, "limit": 100000})
            finishes.add(tuple(f["finish_cycle"] for f in r["flows"]))
            grants = [e for e in r["trace"]["events"] if e["event"] == "grant"]
            for key in ("from_port", "to_port"):
                self.assertEqual(len(grants), len({(e["cycle"], e[key]) for e in grants}))
        self.assertGreater(len(finishes), 1)
        capped = self.sim(*jobs, config={"switch_grants": 1})
        self.assertGreater(sum(x["limit_rejections"] for x in capped["switches"].values()), 0)
        self.assertGreaterEqual(capped["cycles"], capped["flits"])

    def test_address_and_direction(self):
        q = read_json(DATA.parents[1] / "examples", "address")
        expected = model.simulate(self.p, q)
        q.pop("kind")
        r = self.sim(q)
        for p in r["ports"]:
            if p["gpu"] == 1:
                self.assertEqual(p["tx_data_bytes"], expected["tx_bytes"][p["link"]])
            else:
                self.assertEqual(p["rx_data_bytes"], expected["rx_bytes"][p["link"]])
        self.assertEqual(sum(expected["tx_bytes"]), r["useful_bytes"])
        direct = cycle.simulate(
            self.p,
            {"workload": {"kind": "alltoall", "bytes": 4096, "gpus": [0, 2, 3], "mode": "sm_push"}},
        )
        self.assertEqual(len(direct["flows"]), 6)
        self.assertEqual(direct["useful_bytes"], 6 * 4096)

    def test_indistinguishable_serial_different_internal_state(self):
        case = {"reader": 0, "memory": 1, "warps": 1, "width": 128, "steps": 1, "links": 1}

        def run(name):
            return cycle.simulate(self.p, window.query(self.p, case, name), trace=True)

        a, b = run("base"), run("moved_delay")
        self.assertEqual(a["cycles"], b["cycles"])

        def arrival(r):
            return next(e["cycle"] for e in r["trace"]["events"] if e["event"] == "memory_begin")

        self.assertEqual(arrival(b) - arrival(a), 2)
        case.update(links=18, warps=512, steps=10)
        times = [cycle.simulate(self.p, window.query(self.p, case, k))["cycles"] for k in window.DESIGNS]
        self.assertGreater(times[1], 2 * times[0])

    def test_sm_conditioned_window(self):
        def assigned(reader, sm):
            q = {
                "op": "read",
                "src": 1,
                "dst": reader,
                "link": 4,
                "chains": 1,
                "steps": 8,
                "return_model": "warp",
                "sm_ids": [sm],
            }
            return self.sim(q)["cycles"]

        self.assertEqual(assigned(4, 64) - assigned(0, 64), 74 * 8)
        self.assertEqual(assigned(0, 6), assigned(4, 64))
        with self.assertRaisesRegex(ValueError, "SM id"):
            assigned(0, 96)

    def test_published_teaching_traces(self):
        root = DATA.parents[1]
        for trace, example in (
            ("read", "read"),
            ("overtake", "overtake"),
            ("credits", "credits"),
            ("match-1", "match"),
            ("match-2", "match"),
        ):
            with self.subTest(trace=trace):
                q = read_json(root / "examples", "cycle-" + example)
                if example == "credits":
                    q["trace"].update(start=1164, cycles=50)
                if trace == "match-1":
                    q["config"]["iterations"] = 1
                r = model.simulate(self.p, q, trace=True)
                self.assertFalse(r["trace"]["truncated"])
                expected = list(table(root / "guide" / "traces", trace))
                self.assertEqual(len(expected), r["events_written"])
                for row, event in zip(expected, r["trace"]["events"], strict=True):
                    self.assertEqual(row, {k: str(v) for k, v in event.items()})

    def test_vcd_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csvfile, vcd = Path(tmp) / "events.csv", Path(tmp) / "signals.vcd"
            r = self.sim(trace={})
            export = {"events": csvfile, "vcd": vcd}
            cli.export(r["trace"], r["config"]["tick_ns"], **export)
            with csvfile.open(newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), r["events_written"])
            signals = [line.split() for line in vcd.read_text().splitlines() if line.startswith("$var")]
            self.assertEqual(len(signals), len({s[4] for s in signals}))
            self.assertIn(["$var", "wire", "32", "s6", "up_credit", "$end"], signals)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                cli.export(r["trace"], r["config"]["tick_ns"], **export)
            with self.assertRaisesRegex(ValueError, "trace limit"):
                cli.export(self.sim(trace={"limit": 2})["trace"], 1, **export)

    def test_random_cycle_invariants(self):
        rand = Random(8471)
        for _ in range(18):
            flows = []
            for _ in range(8):
                s, d = rand.sample(range(8), 2)
                flows.append(
                    read(
                        src=s,
                        dst=d,
                        bytes=4 * rand.randrange(1, 64),
                        link=self.p["fabric"]["layout"]["ports"][s][rand.randrange(3)],
                        op=rand.choice(("read", "posted", "write", "atomic")),
                        release_cycle=rand.randrange(24),
                        service_cycles=rand.randrange(1, 50),
                    )
                )
            r = self.sim(
                *flows,
                config={
                    "tags": rand.randrange(2, 24),
                    "vcs": rand.choice((2, 4, 8)),
                    "arbiter": rand.choice(("islip", "rr", "oldest")),
                    "receiver_flits": rand.randrange(1, 8),
                    "ingress_flits": rand.randrange(1, 8),
                    "output_flits": rand.randrange(1, 5),
                    "rx_period": rand.randrange(1, 5),
                    "bank_gap": rand.randrange(1, 8),
                },
            )
            self.assertEqual(r["flits"], r["received_flits"])
            self.assertEqual(r["cycles"], max(f["finish_cycle"] for f in r["flows"]))
