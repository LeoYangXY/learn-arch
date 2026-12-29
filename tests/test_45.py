"""从课程根目录执行 python3 -m unittest discover -s tests -p 'test_45.py'。"""

import importlib
import unittest
from itertools import permutations

lab = importlib.import_module('labs.45')
MB = 1_000_000


def run_plan(kind, p=8, size=8 * MB, **options):
    return lab.replay(p, size, lab.plan(kind, p), **options)


class CollectiveTest(unittest.TestCase):
    def test_item_rounding_and_fan_in_are_separate(self):
        self.assertEqual(lab.bounds(6, 5), (200, 36, 3))
        self.assertEqual(lab.bounds(6, 5, ports=2), (200, 36, 2))
        self.assertEqual(lab.bounds(8, 2_000_000), (112 * MB, 14 * MB, 3))
        self.assertEqual(lab.bounds(9, 1, ports=2).rounds, 2)
        self.assertEqual(lab.bounds(10, 1, ports=2).rounds, 3)

    def test_ring_and_tree_on_odd_and_even_sizes(self):
        for p in (2, 3, 4, 5, 6, 8, 13):
            with self.subTest(p=p):
                ring = run_plan("ring", p, p * 128)
                tree = run_plan("tree", p, p * 128)
                self.assertEqual(ring.rounds, 2 * (p - 1))
                self.assertEqual(ring.tx_B, (2 * (p - 1) * 128,) * p)
                self.assertEqual(ring.reduced_B, ((p - 1) * 128,) * p)
                self.assertEqual(sum(tree.tx_B), sum(ring.tx_B))
                self.assertEqual(tree.rounds, 2 * (p - 1).bit_length())

    def test_traffic_and_time_are_different_objectives(self):
        # 轮数、全网发送 MB、最忙发送 MB、最忙规约 MB、时间 µs。
        expected = {"rd": (3, 192, 24, 24, 726),
                    "tree": (6, 112, 24, 24, 1212),
                    "ring": (14, 112, 14, 7, 378),
                    "rhd": (6, 112, 14, 7, 362),
                    "hier": (5, 112, 14, 8, 370)}
        for kind, row in expected.items():
            with self.subTest(kind=kind):
                r = run_plan(kind)
                self.assertEqual((r.rounds, sum(r.tx_B) / MB, max(r.tx_B) / MB,
                                  max(r.reduced_B) / MB, r.time_us), row)

    def test_crossover_and_pipeline(self):
        for size in (32_000, 128_000):
            self.assertLess(run_plan("rd", size=size).time_us,
                            run_plan("rhd", size=size).time_us)
        self.assertGreater(run_plan("rd", size=132_000).time_us,
                           run_plan("rhd", size=132_000).time_us)
        self.assertAlmostEqual(run_plan("ring", tiles=4).time_us, 325.5)
        # 反过来让规约成为慢段，仍须计入首片传输。
        r = run_plan("rd", p=2, size=MB, tiles=4, reduce_GBps=25)
        self.assertAlmostEqual(r.time_us, 2 + 40 + 5)

    def test_permuting_ranks_reverses_preference(self):
        for kind, layout, per_direction, time_us in (
            ("ring", "AAAABBBB", 14, 658), ("ring", "ABABABAB", 56, 2338),
            ("rhd", "AAAABBBB", 32, 1482), ("rhd", "ABABABAB", 8, 642),
            ("hier", "AAAABBBB", 8, 650), ("hier", "ABABABAB", 16, 930),
        ):
            with self.subTest(kind=kind, layout=layout):
                result = run_plan(kind, placement=layout)
                self.assertEqual(result.cross_B, (per_direction * MB,) * 2)
                self.assertEqual(result.time_us, time_us)

    def test_tree_tracks_direction_not_duplex_sum(self):
        # 4 rank：0 和 2 在 A。第一轮两条 B→A，末轮两条 A→B。
        r = run_plan("tree", p=4, size=MB, placement="ABAB")
        self.assertEqual(r.cross_B, (2 * MB, 2 * MB))
        self.assertEqual(r.time_us, 4 * 2 + 2 * 80 + 2 * 20 + 2 * 10)

    def test_replay_rejects_same_round_forwarding_and_bad_merges(self):
        # 同轮对发是合法的；若用原地顺序更新，第二个发送者会重复贡献。
        exchange = [lab.Move(0, 1, range(2), True), lab.Move(1, 0, range(2), True)]
        self.assertEqual(lab.replay(2, 8, [exchange]).rounds, 1)
        with self.assertRaisesRegex(ValueError, "重复规约"):
            lab.replay(2, 8, [exchange, exchange])
        with self.assertRaisesRegex(ValueError, "尚未齐全"):
            lab.replay(2, 8, [[lab.Move(0, 1, range(2), False)]])
        with self.assertRaisesRegex(ValueError, "未完成"):
            lab.replay(2, 8, [exchange[:1]])
        with self.assertRaisesRegex(ValueError, "单发单收"):
            lab.replay(2, 8, [exchange * 2])

    def test_rejects_out_of_model_parameters(self):
        with self.assertRaises(ValueError):
            lab.bounds(4, 1, ports=0)
        with self.assertRaises(ValueError):
            run_plan("rhd", p=6, size=48)
        with self.assertRaises(ValueError):
            run_plan("ring", size=17)
        with self.assertRaises(ValueError):
            run_plan("ring", placement="AB")
        with self.assertRaises(ValueError):
            run_plan("ring", port_GBps=0)

    def test_whole_chunks_and_shared_upstream(self):
        self.assertEqual(lab.stripe(8 * MB, 2 * MB), (240, 6 * MB, 2 * MB))
        self.assertEqual(lab.stripe(8 * MB, MB), (200, 5 * MB, 3 * MB))
        self.assertEqual(lab.stripe(8 * MB, MB, shared_GBps=32)[0], 250)
        with self.assertRaises(ValueError):
            lab.stripe(8 * MB, 3 * MB)


class SlotTest(unittest.TestCase):
    def test_all_arrival_orders_ignore_duplicates(self):
        values = [2, 5, 11]
        for a, b, c in permutations(range(3)):
            s = lab.Slot(3)
            self.assertEqual(s.push(a, 0, values[a]), ("wait", None))
            self.assertEqual(s.push(b, 0, values[b]), ("wait", None))
            self.assertEqual(s.push(a, 0, values[a]), ("duplicate", None))
            self.assertEqual(s.push(c, 0, values[c]), ("multicast", 18))

    def test_lost_reply_during_next_epoch(self):
        s = lab.Slot(3)
        for rank, value in enumerate((2, 5, 11)):
            s.push(rank, 0, value)
        s.push(0, 1, 3)
        s.push(2, 1, 9)
        self.assertEqual(s.push(1, 0, 5), ("unicast", 18))
        self.assertEqual(s.push(1, 1, 4), ("multicast", 16))
        with self.assertRaisesRegex(ValueError, "重放窗口"):
            s.push(1, 0, 5)

    def test_zero_is_a_valid_cached_result(self):
        s = lab.Slot(2)
        with self.assertRaises(ValueError):
            s.push(0, 1, 1)
        s.push(0, 0, -1)
        self.assertEqual(s.push(1, 0, 1), ("multicast", 0))
        self.assertEqual(s.push(1, 0, 1), ("unicast", 0))


if __name__ == "__main__":
    unittest.main()
