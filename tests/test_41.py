"""从课程根目录运行 python3 -m unittest discover -s tests -p 'test_41.py'。"""

import importlib
import unittest
from collections import Counter
from itertools import pairwise, permutations, product

lab = importlib.import_module("labs.41")


class ClosTests(unittest.TestCase):
    def test_port_budget_and_tiebreak(self):
        self.assertEqual(lab.leaf_plans(16, 16)[0], (8, 8, 128, 128))
        self.assertEqual(lab.leaf_plans(16, 16, strict=True)[0], (5, 9, 80, 144))
        self.assertEqual(lab.leaf_plans(16, 16, 1)[0], (7, 8, 112, 128))
        self.assertEqual(lab.leaf_plans(24, 20, 1, True)[0], (8, 16, 160, 320))
        self.assertEqual(lab.leaf_plans(2, 2, 1), [])
        with self.assertRaises(ValueError):
            lab.leaf_plans(16, 17)

    def test_locked_vs_rearranged(self):
        flows = [(0, 2), (2, 1), (0, 1)]
        self.assertIsNone(lab.color_flows(2, flows, (0, 1)))
        self.assertEqual(lab.color_flows(2, flows), (0, 0, 1))
        self.assertEqual(lab.color_flows(3, flows, (0, 1)), (0, 1, 2))
        self.assertIsNone(lab.color_flows(1, [(0, 1), (0, 1)]))

    def test_every_permutation_of_six_endpoints(self):
        # 独立于端口不等式，尝试三叶、每叶两口的全部 6! 个端点置换。
        for perm in permutations(range(6)):
            flows = [(s // 2, d // 2) for s, d in enumerate(perm) if s // 2 != d // 2]
            colors = lab.color_flows(2, flows)
            self.assertIsNotNone(colors, perm)
            for side in (0, 1):
                used = {(flow[side], c) for flow, c in zip(flows, colors)}
                self.assertEqual(len(used), len(flows))


class DirectNetworkTests(unittest.TestCase):
    def test_ports_and_diameters(self):
        for route, degree, diameter in (
            (lambda s, d: lab.torus_path(s, d, 1), 4, 6),
            (lambda s, d: lab.torus_path(s, d, -1, True), 5, 5),
            (lab.dragon_path, 5, 3),
        ):
            edges, longest = set(), 0
            for s, d in product(range(36), repeat=2):
                path = route(s, d)
                self.assertEqual((path[0], path[-1]), (s, d))
                self.assertEqual(len(path), len(set(path)))
                edges.update(pairwise(path))
                longest = max(longest, len(path) - 1)
            self.assertEqual(longest, diameter)
            self.assertEqual(edges, {(b, a) for a, b in edges})
            self.assertEqual(Counter(a for a, _ in edges), {a: degree for a in range(36)})

    def test_torus_equal_length_direction_and_chord(self):
        self.assertEqual(max(lab.edge_loads("positive", "opposite_y").values()), 6)
        self.assertEqual(max(lab.edge_loads("torus", "opposite_y").values()), 3)
        self.assertEqual(max(lab.edge_loads("chord", "opposite_y").values()), 3)
        self.assertEqual(max(lab.edge_loads("chord", "opposite_x").values()), 2)
        self.assertEqual(max(lab.edge_loads("torus", "neighbor_y").values()), 1)

    def test_relay_trades_total_hops_for_peak_load(self):
        direct = lab.edge_loads("dragon", "shift8")
        relay = lab.edge_loads("relay", "shift8")
        self.assertEqual((direct.total(), max(direct.values())), (180, 8))
        self.assertEqual((relay.total(), max(relay.values())), (198, 2))
        global_load = Counter(n for (a, b), n in relay.items() if a // 4 != b // 4)
        self.assertEqual(global_load, {1: 9, 2: 63})
        with self.assertRaises(ValueError):
            lab.edge_loads("relay", "neighbor_y")


class BandwidthTests(unittest.TestCase):
    def test_asymmetric_read_and_local_only(self):
        self.assertEqual(lab.read_ceilings(0, 1, 0, 0),
                         {"A→B": 1800, "B→A": 200, "HBM-B": 800})
        self.assertEqual(lab.read_ceilings(1, 0, 0, 1), {"HBM-A": 1600, "HBM-B": 1600})
        self.assertEqual(min(lab.read_ceilings(0, 1, 0, 1).values()), 400)

    def test_remote_fraction_and_useful_bytes(self):
        self.assertEqual(min(lab.read_ceilings(1, 1, 1, 1).values()), 720)
        self.assertEqual(min(lab.read_ceilings(1, 1, 1, 1, 32).values()), 180)
        self.assertEqual(min(lab.read_ceilings(4, 1, 1, 4).values()), 1600)
        self.assertAlmostEqual(min(lab.read_ceilings(5, 1, 3, 7, 64).values()), 3600 / 7)
        with self.assertRaises(ValueError):
            lab.read_ceilings(0, 0, 0, 0)

    def test_endpoint_count_and_directions(self):
        self.assertEqual(lab.rack_book(72, 18, 18, 72, 50),
                         (1296, 900, 64800, 129600, 32400))
        self.assertEqual(lab.rack_book(72, 16, 16, 72, 50).half_tx_GBs, 28800)
        with self.assertRaises(ValueError):
            lab.rack_book(72, 18, 17, 72, 50)


if __name__ == "__main__":
    unittest.main()
