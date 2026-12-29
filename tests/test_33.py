"""从课程根目录运行：python3 -m unittest discover -s tests -p 'test_33.py'。"""

import importlib
import math
import unittest
from collections import Counter

lab = importlib.import_module("labs.33")


class SerializationTests(unittest.TestCase):
    def test_code_rate_and_rounding(self):
        self.assertAlmostEqual(lab.pcs_GBps(), 50)
        self.assertAlmostEqual(lab.pcs_GBps(lanes=16, bits_per_symbol=1), 50)
        self.assertEqual(lab.frames_B(0), [])
        self.assertEqual(lab.frames_B(24), [64])
        self.assertEqual(lab.frames_B(25), [128])
        self.assertEqual(lab.frames_B(4097), [1088] * 4 + [64])

    def test_one_link_has_no_relay(self):
        self.assertEqual(lab.transfer_ns(0), 0)
        for threshold in (None, 64):
            self.assertAlmostEqual(lab.transfer_ns(4097, 1, threshold_B=threshold),
                                   30 + 4416 / 50)

    def test_forwarding_and_pipeline(self):
        self.assertAlmostEqual(lab.transfer_ns(1024), 122.32)
        self.assertAlmostEqual(lab.transfer_ns(1024, threshold_B=None), 163.28)
        self.assertAlmostEqual(lab.transfer_ns(4096), 187.60)
        self.assertAlmostEqual(lab.transfer_ns(4096, threshold_B=None), 228.56)
        # 尾巴很短，但不能越过前一个大包。
        self.assertAlmostEqual(lab.transfer_ns(4097, threshold_B=None), 229.84)
        self.assertAlmostEqual(lab.transfer_ns(4097), 188.88)
        self.assertAlmostEqual(lab.transfer_ns(64, rate_GBps=100), 100.56)

    def test_prefix_cannot_exceed_packet(self):
        self.assertAlmostEqual(lab.transfer_ns(1), lab.transfer_ns(1, threshold_B=None))
        with self.assertRaises(ValueError):
            lab.transfer_ns(64, hops=0)
        with self.assertRaises(ValueError):
            lab.frames_B(-1)


class DirectedGraphTests(unittest.TestCase):
    def test_ring_distance_and_congestion(self):
        g = lab.Fabric({(u, v): 25 for u, v in ("AB", "BC", "CD", "DA", "BA", "CB", "DC", "AD")})
        demand = {(u, v): 1_000_000 for u, v in ("AC", "BD", "CA", "DB")}
        self.assertEqual(g.hops("A"), {"A": 0, "B": 1, "C": 2, "D": 1})
        cuts = list(g.cuts(demand))
        self.assertEqual(len(cuts), 14)
        self.assertEqual(min(len(c.outgoing) for c in cuts), 2)
        self.assertEqual(sorted(c.capacity_GBps for c in cuts if len(c.side) == 2),
                         [50, 50, 50, 50, 100, 100])
        self.assertEqual(g.work_bound_ns(demand), 40_000)
        fixed = tuple((tuple(p), 1_000_000) for p in ("ABC", "BCD", "CDA", "DAB"))
        self.assertEqual(g.max_link_ns(fixed), 80_000)
        self.assertEqual(sum(g.loads_B(fixed).values()), 8_000_000)
        self.assertEqual(min(map(g.max_link_ns, g.allocations(demand))), 40_000)

    def test_distinct_ports_and_no_local_charge(self):
        g = lab.Fabric({(0, 2): 25, (1, 2): 25})
        demand = {(0, 2): 500_000, (1, 2): 500_000, (2, 2): 8_000_000}
        self.assertEqual(g.port_bound_ns(demand, {0: 40, 1: 40}, {2: 10}), 100_000)
        self.assertEqual(g.port_bound_ns(demand, {0: 40, 1: 40}, {2: 40}), 25_000)
        self.assertEqual(g.work_bound_ns(demand), 20_000)
        self.assertEqual(list(g.allocations({(2, 2): 1})), [()])

    def test_asymmetric_and_disconnected(self):
        g = lab.Fabric({(0, 1): 5}, nodes=[2])
        self.assertEqual(g.hops(1)[0], math.inf)
        self.assertEqual(g.hops(0)[2], math.inf)
        demand = {(0, 1): 100, (1, 0): 10}
        cuts = {c.side: c.bound_ns for c in g.cuts(demand)}
        self.assertEqual(cuts[frozenset({0})], 20)
        self.assertEqual(cuts[frozenset({1})], math.inf)
        self.assertEqual(cuts[frozenset({2})], 0)
        self.assertEqual(g.work_bound_ns(demand), math.inf)
        with self.assertRaises(ValueError):
            list(g.allocations(demand))

    def test_moe_same_margins_different_cuts(self):
        g = lab.Fabric({("A", "B"): 40, ("B", "A"): 40, ("B", "C"): 10,
                        ("C", "B"): 20, ("C", "D"): 40, ("D", "C"): 40})
        for x, worst_us in [(0, 20), (80, 20), (400, 80), (800, 160)]:
            with self.subTest(x=x):
                demand = lab.moe_B(x)
                for v in "ABCD":
                    for col in (0, 1):
                        self.assertEqual(sum(b for e, b in demand.items() if e[col] == v), 800_000)
                times = {c.side: c.bound_ns for c in g.cuts(demand)}
                self.assertEqual(times[frozenset("AB")], 200 * x)
                self.assertEqual(times[frozenset("CD")], 100 * x)
                self.assertEqual(max(times.values()), worst_us * 1000)
                self.assertEqual(g.max_link_ns(next(g.allocations(demand))), max(times.values()))

    def test_even_all_cuts_can_be_loose(self):
        g = lab.Fabric({("A", "B"): 10, ("B", "C"): 10, ("C", "A"): 10})
        demand = {("A", "C"): 100_000, ("B", "A"): 100_000, ("C", "B"): 100_000}
        self.assertEqual([c.bound_ns for c in g.cuts(demand)], [10_000] * 6)
        self.assertEqual(g.work_bound_ns(demand), 20_000)
        self.assertEqual(min(map(g.max_link_ns, g.allocations(demand, 2))), 20_000)


class AssignmentTests(unittest.TestCase):
    def setUp(self):
        self.g = lab.Fabric({("S", "X"): 10, ("X", "T"): 10,
                             ("S", "Y"): 10, ("Y", "T"): 10})
        self.demand = {("S", "T"): 300_000}

    def test_split_and_labeled_hash_choices(self):
        self.assertEqual(max(c.bound_ns for c in self.g.cuts(self.demand)), 15_000)
        for parts, best in [(1, 30_000), (2, 15_000), (3, 20_000), (6, 15_000)]:
            plans = self.g.allocations(self.demand, parts)
            self.assertEqual(min(map(self.g.max_link_ns, plans)), best)
        outcomes = Counter(map(self.g.max_link_ns, self.g.allocations(self.demand, 3)))
        self.assertEqual(outcomes, {30_000: 2, 20_000: 6})

    def test_nonminimal_alternative_and_cycle(self):
        g = lab.Fabric({("S", "X"): 10, ("X", "T"): 10, ("X", "S"): 10,
                        ("S", "Y"): 10, ("Y", "Z"): 10, ("Z", "T"): 10})
        self.assertEqual(set(g.paths("S", "T")), {tuple("SXT"), tuple("SYZT")})
        shortest = g.allocations(self.demand, 2, shortest_only=True)
        self.assertEqual(min(map(g.max_link_ns, shortest)), 30_000)
        best = min(g.allocations(self.demand, 2), key=g.max_link_ns)
        self.assertEqual(g.max_link_ns(best), 15_000)
        self.assertEqual(sum(g.loads_B(best).values()), 750_000)

    def test_capacity_normalization(self):
        g = lab.Fabric({("S", "X"): 10, ("X", "T"): 10,
                        ("S", "Y"): 20, ("Y", "T"): 20})
        self.assertEqual(min(map(g.max_link_ns, g.allocations(self.demand, 3))), 10_000)

    def test_all_plans_obey_cuts(self):
        g = lab.Fabric({(0, 1): 2, (0, 2): 5, (1, 2): 3, (2, 1): 1, (1, 3): 7, (2, 3): 3})
        demand = {(0, 3): 36, (1, 3): 14}
        lower = max(c.bound_ns for c in g.cuts(demand))
        plans = list(g.allocations(demand, 2))
        self.assertEqual(len(plans), (4 * 2) ** 2)
        for p in plans:
            self.assertGreaterEqual(g.max_link_ns(p), lower)

    def test_tail_is_not_max_link_time(self):
        self.assertEqual(lab.two_path_tail_ns(60_000, 0), 7000)
        self.assertEqual(lab.two_path_tail_ns(300_000, 150_000), 24_000)
        self.assertEqual(min((lab.two_path_tail_ns(300_000, b), b)
                             for b in range(0, 300_001, 10_000)), (20_000, 110_000))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            lab.Fabric({("S", "T"): 0})
        for demand, parts in [({("S", "T"): -1}, 1), ({("S", "Q"): 1}, 1),
                              (self.demand, 0), (self.demand, 7)]:
            with self.assertRaises(ValueError):
                list(self.g.allocations(demand, parts))


if __name__ == "__main__":
    unittest.main()
