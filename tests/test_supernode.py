import unittest

from labs.supernode import (
    DRIFT, TRAIN, Chip, Workload, demand, designs, schedule, service, traffic,
)


class Supernode(unittest.TestCase):
    def test_same_load_distinct_cuts(self):
        _, local, uniform = TRAIN
        for shift in range(8):
            row = traffic(uniform, shift)[0]
            self.assertEqual(sum(row), 8 * 2**20)
            self.assertEqual(sum(x > 0 for x in row), 16)
            self.assertEqual(demand(uniform, shift).group_b, 56 * 2**20)
            self.assertEqual(demand(local, shift).group_b, (0 if shift == 1 else 64 * 2**20))
        with self.assertRaises(ValueError):
            traffic(Workload("bad", 7, None, 10), 0)

    def test_window_limit(self):
        self.assertEqual(Chip().port_gbs, 200)
        self.assertAlmostEqual(Chip("E").port_gbs, 218.45333, places=4)
        self.assertEqual(Chip("EQ").port_gbs, 400)
        for bad in ("QQ", "Z"):
            with self.assertRaises(ValueError):
                Chip(bad)

    def test_nominal_and_stress(self):
        hits = list(designs(4))
        self.assertEqual(len(hits), 1)
        chip, shift, times = hits[0]
        self.assertEqual((chip, shift), (Chip("AH"), 1))
        self.assertEqual([round(t, 3) for t in times], [67.349, 275.138, 338.053])
        self.assertEqual(list(designs(4, link_eff=.95)), [])
        self.assertEqual(list(designs(5, (*TRAIN, DRIFT))), [])
        hits = list(designs(6, (*TRAIN, DRIFT), .95))
        self.assertEqual({(c.options, s) for c, s, _ in hits}, {("AHF", i) for i in range(8)})

    def test_resource_and_buffer_exclusion(self):
        for work in (*TRAIN, DRIFT):
            for parts in (1, 2, 4, 8):
                cost = service(Chip("AH"), work, 1, parts)
                events = schedule(cost, parts)
                index = {(e.stage, e.wave): e for e in events}
                self.assertEqual(len(index), 3 * parts)
                for engine in ("DC", "G"):
                    used = [e for e in events if e.stage in engine]
                    for a, b in zip(used, used[1:]):
                        self.assertLessEqual(a.end, b.start)
                for i in range(1, parts + 1):
                    d, g, c = (index[stage, i] for stage in "DGC")
                    self.assertGreaterEqual(g.start, d.end + 1)
                    self.assertGreaterEqual(c.start, g.end + 1)
                    if i > 2:
                        self.assertGreaterEqual(d.start, index["C", i - 2].end)
                if parts == 1:
                    self.assertAlmostEqual(events[-1].end, cost.serial)

    def test_pipeline_counterexample(self):
        for efficiency, expected in [(1, 275.138), (.7, 353.675)]:
            cost = service(Chip("AH"), DRIFT, 1, 2, efficiency)
            self.assertEqual(round(schedule(cost, 2)[-1].end, 3), expected)
        for w in (*TRAIN, DRIFT):
            parts = 1 if w.name == "D" else 2
            cost = service(Chip("AH", .95), w, 1, parts, .8)
            self.assertLessEqual(schedule(cost, parts)[-1].end, w.deadline_us)


if __name__ == "__main__":
    unittest.main()
