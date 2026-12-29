"""在 learn-arch 根目录运行 python3 -m unittest discover -s tests -p 'test_21.py'。"""

import importlib
import math
import unittest


lab = importlib.import_module('labs.21')
KiB = 1024
MiB = KiB * KiB


class DramTests(unittest.TestCase):
    def setUp(self):
        self.requests = [lab.Access(0, 7, 0), lab.Access(0, 9, 0),
                         lab.Access(0, 7, 1), lab.Access(1, 4, 0)]

    def test_fifo_timeline(self):
        commands = lab.schedule(self.requests)
        self.assertEqual([(c.cycle, c.op) for c in commands],
                         [(0, "ACT"), (3, "RD"), (6, "PRE"), (9, "ACT"), (12, "RD"),
                          (15, "PRE"), (18, "ACT"), (21, "RD"), (22, "ACT"), (25, "RD")])
        self.assertEqual([c.data_cycles for c in commands if c.op == "RD"],
                         [(6, 8), (15, 17), (24, 26), (28, 30)])

    def test_column_wins_over_precharge(self):
        commands = lab.schedule(self.requests, "open")
        self.assertEqual([(c.cycle, c.op, c.request) for c in commands],
                         [(0, "ACT", 0), (2, "ACT", 3), (3, "RD", 0), (5, "RD", 2),
                          (7, "RD", 3), (8, "PRE", 1), (11, "ACT", 1), (14, "RD", 1)])
        self.assertEqual(commands[5].row, 7)  # 关闭旧行，不是即将打开的行
        self.assertEqual([c.data_cycles for c in commands if c.op == "RD"],
                         [(6, 8), (8, 10), (10, 12), (17, 19)])

    def test_write_recovery_starts_after_data(self):
        commands = lab.schedule([lab.Access(0, 1, 0, True), lab.Access(0, 2, 0)])
        self.assertEqual(commands[1].data_cycles, (5, 7))
        self.assertEqual(commands[2].cycle, 10)
        self.assertEqual(commands[-1].data_cycles, (19, 21))

    def test_turnaround_is_a_data_bus_constraint(self):
        commands = lab.schedule([lab.Access(0, 1, j, j == 1) for j in range(3)])
        self.assertEqual([c.data_cycles for c in commands if c.data_cycles],
                         [(6, 8), (10, 12), (14, 16)])

    def test_four_activate_window(self):
        commands = lab.schedule([lab.Access(i, 1, 0) for i in range(5)], "open",
                                lab.Timing(rcd=20, ras=20))
        self.assertEqual([c.cycle for c in commands if c.op == "ACT"], [0, 2, 4, 6, 10])

    def test_scope(self):
        self.assertEqual(lab.schedule([]), [])
        with self.assertRaises(ValueError):
            lab.schedule([lab.Access(0, 1, 0, True), lab.Access(0, 1, 0)])
        with self.assertRaises(ValueError):
            lab.schedule(self.requests, "bad")


class HbmTests(unittest.TestCase):
    def test_stripe_aliasing(self):
        self.assertEqual(lab.hbm_budget(544).counts, (2,) * 16)
        self.assertEqual(lab.hbm_budget(256).counts, ((16,) + (0,) * 7) * 2)
        self.assertEqual(lab.hbm_budget(512).counts, (32,) + (0,) * 15)
        self.assertAlmostEqual(lab.hbm_budget(512).payload_GBps, 13.44)

    def test_period_wrap_and_refresh(self):
        self.assertAlmostEqual(lab.hbm_budget(32, refresh_busy_ns=0).payload_GBps, 230.4)
        self.assertAlmostEqual(lab.hbm_budget(32, "RW").payload_GBps, 107.52)
        batch = lab.hbm_budget(32, "RRRRWWWW")
        self.assertEqual(batch.turns_per_period, 2)
        self.assertAlmostEqual(batch.payload_GBps, 172.032)
        hot = lab.hbm_budget(32, "RRRRWWWW", refresh_interval_ns=1950)
        self.assertAlmostEqual(hot.payload_GBps, 159.744)

    def test_invalid_stream(self):
        with self.assertRaises(ValueError):
            lab.hbm_budget(33)
        with self.assertRaises(ValueError):
            lab.hbm_budget(32, "")
        with self.assertRaises(ValueError):
            lab.hbm_budget(32, refresh_interval_ns=260)


class GemmTests(unittest.TestCase):
    def test_separate_boundaries(self):
        g = lab.gemm()
        self.assertEqual(g.flops, 33554432)
        self.assertEqual(g.compulsory_B, 512 * KiB)
        self.assertEqual(g.global_B, 1280 * KiB)
        self.assertEqual(g.smem_writes_B, MiB)
        self.assertEqual(g.smem_reads_B, 2 * MiB)
        self.assertEqual(g.staged_per_cta_B, 16 * KiB)
        self.assertEqual(g.accum_per_cta_B, 16 * KiB)

    def test_panel_lru_threshold(self):
        for capacity, expected in ((0, 1280), (60, 1280), (64, 896), (256, 512)):
            with self.subTest(capacity=capacity):
                self.assertEqual(lab.gemm(l2_B=capacity * KiB).hbm_B, expected * KiB)

    def test_deeper_k_is_not_more_operand_reuse(self):
        base = lab.gemm()
        deep = lab.gemm(tile=(64, 64, 64))
        self.assertEqual(base.global_B, deep.global_B)
        self.assertEqual(base.smem_reads_B, deep.smem_reads_B)
        self.assertEqual(base.staged_per_cta_B * 2, deep.staged_per_cta_B)

    def test_rectangular_warp_reuse_and_read_c(self):
        g = lab.gemm(32, 64, 16, (32, 64, 16), (16, 16), read_c=True)
        self.assertEqual(g.smem_reads_B, 4 * 1024 + 2 * 2048)
        self.assertEqual(g.global_B, 3072 + 2 * 8192)
        self.assertEqual(g.hbm_B, g.compulsory_B)
        with self.assertRaises(ValueError):
            lab.gemm(m=257)


class AttentionTests(unittest.TestCase):
    def test_hand_example(self):
        states = list(lab.online_row([0, math.log(2), math.log(4), -math.inf],
                                     [(2,), (5,), (10,), (99,)]))
        self.assertEqual(states[0].output(), (4.0,))
        self.assertAlmostEqual(states[-1].mass, 1.75)
        self.assertAlmostEqual(states[-1].numerator[0], 13.0)
        self.assertAlmostEqual(states[-1].output()[0], 52 / 7)

    def test_large_scores_masked_blocks_and_tail(self):
        scores = [-math.inf, -math.inf, 1000, 1001, -900, 999, 1003]
        values = [(i, 7 - 2 * i) for i in range(len(scores))]
        weights = [math.exp(s - max(scores)) for s in scores]
        expected = [sum(w * v[d] for w, v in zip(weights, values)) / sum(weights)
                    for d in (0, 1)]
        for width in (1, 2, 3, 7, 8):
            result = list(lab.online_row(scores, values, width))[-1]
            for actual, want in zip(result.output(), expected):
                self.assertAlmostEqual(actual, want)

    def test_empty_row_and_reordered_merge(self):
        empty = next(lab.online_row([-math.inf], [(9,)]))
        with self.assertRaises(ValueError):
            empty.output()
        a, b, c = [lab.State(x, 1, (value,)) for x, value in [(3, 0), (1, 7), (6, -2)]]
        self.assertEqual(lab.merge(empty, a), a)
        left = lab.merge(a, lab.merge(b, c))
        right = lab.merge(lab.merge(c, a), b)
        self.assertAlmostEqual(left.output()[0], right.output()[0])

    def test_io_and_resource_tradeoff(self):
        base = lab.attention()
        self.assertEqual(base.materialized_B, 130 * MiB)
        self.assertEqual(base.streamed_B, 65 * MiB)
        self.assertEqual(base.smem_per_cta_B, 40 * KiB)
        self.assertEqual(base.registers_per_cta_B, 33280)
        self.assertGreater(lab.attention(br=16).streamed_B, base.materialized_B)
        self.assertEqual(lab.attention(br=128).streamed_B, 33 * MiB)
        self.assertEqual(lab.attention(bc=128).streamed_B, base.streamed_B)
        self.assertEqual(lab.attention(n=5, d=3, br=2, bc=3).streamed_B, 240)


if __name__ == "__main__":
    unittest.main()
