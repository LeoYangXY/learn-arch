"""在 learn-arch 根目录执行 python3 -m unittest discover -s tests -p 'test_57.py'。"""

import importlib
import unittest


lab = importlib.import_module("labs.57")


class LinearTests(unittest.TestCase):
    def test_rectangular_and_incomplete_weight_group(self):
        op = lab.gemm(2, 5, 3, w8_group=4)
        self.assertEqual(op.flops, 60)
        self.assertEqual(op.weight_bytes, 15 + 6 * 4)
        self.assertEqual(op.activation_bytes, (10 + 6) * 2)
        self.assertEqual(lab.gemm(32, w8_group=128).traffic_bytes, 17 * 2**20)

    def test_crossover_and_units(self):
        self.assertLess(lab.gemm(221).intensity, 200)
        self.assertGreater(lab.gemm(222).intensity, 200)
        small, large = lab.gemm(32), lab.gemm(2048)
        self.assertEqual(small.traffic_bytes, 32.5 * 2**20)
        self.assertAlmostEqual(small.lower_us(), 11.35957333)
        self.assertEqual(small.lower_us(), small.lower_us(1200, 3))
        self.assertAlmostEqual(large.lower_us(), 114.53246123)
        self.assertEqual(large.lower_us(), large.lower_us(600, 6))
        with self.assertRaises(ValueError):
            large.lower_us(600, 0)

    def test_causal_pairs_are_per_request(self):
        # 分块同一条序列不改变有用配对；两条独立序列不能相互看见。
        whole = lab.causal_pairs([(0, 6)])
        self.assertEqual(whole, 21)
        self.assertEqual(lab.causal_pairs([(0, 4), (4, 2)]), whole)
        self.assertEqual(lab.causal_pairs([(0, 4), (0, 2)]), 13)
        self.assertEqual(lab.causal_pairs([(8192, 1)] * 32), 262176)
        with self.assertRaises(ValueError):
            lab.causal_pairs([(-1, 1)])

    def test_scale_and_accumulate(self):
        x, w = [1, 1, 1270, 1270], [1, 1, 1, -1]
        self.assertEqual(lab.grouped_dot(x, w, 4), 0)
        self.assertAlmostEqual(lab.grouped_dot(x, w, 2), 2)
        self.assertAlmostEqual(lab.grouped_dot([0, 0, 3], [9, 4, -7], 2), -21)
        with self.assertRaises(ValueError):
            lab.grouped_dot(x, w, 0)


class CacheTests(unittest.TestCase):
    def test_gqa_and_mla_are_different_layouts(self):
        self.assertEqual(lab.GQA_BYTES, 131072)
        self.assertEqual(lab.MLA_BYTES, 70272)
        self.assertEqual(8192 * lab.MLA_BYTES, 549 * 2**20)

    def test_paging_and_sharing(self):
        lengths = [17, 31, 33]
        self.assertEqual(lab.pages(lengths, 16), lab.Pages(7, 7, 112, 31, 81))
        self.assertEqual(lab.pages(lengths, 16, 16), lab.Pages(7, 5, 80, 31, 81))
        # 16 个相同位置不够共享 32 槽的完整块。
        self.assertEqual(lab.pages(lengths, 32, 16), lab.pages(lengths, 32))
        self.assertEqual(lab.pages([0, 8, 16], 8).tail_slots, 0)
        with self.assertRaises(ValueError):
            lab.pages(lengths, 16, 18)

    def test_weights_once_and_one_write_per_sequence(self):
        self.assertEqual(lab.DENSE_PARAMS, 5_670_699_008)
        self.assertEqual(lab.decode_bytes([2, 5]) - lab.decode_bytes([2]), 6 * 131072)
        self.assertLess(lab.decode_bytes([8192] * 17), 3e12 * 0.010)
        self.assertGreater(lab.decode_bytes([8192] * 18), 3e12 * 0.010)


class ServingTests(unittest.TestCase):
    def setUp(self):
        self.jobs = [lab.Request("A", 0, 4, 5), lab.Request("B", 6, 12, 3)]

    def test_large_budget_hides_one_stall_in_the_mean(self):
        result = lab.replay(self.jobs, 16)
        self.assertEqual(result["A"].tokens_ms, (6, 21, 25, 29, 32))
        self.assertEqual(result["A"].itl_ms, (15, 4, 4, 3))
        self.assertEqual(result["A"].tpot_ms, 6.5)
        self.assertFalse(result["A"].meets(22, 7, 8))
        self.assertTrue(result["B"].meets(22, 7, 8))

    def test_chunking_exchanges_ttft_for_itl(self):
        result = lab.replay(self.jobs, 5)
        self.assertEqual(result["A"].tokens_ms, (6, 13, 20, 27, 31))
        self.assertEqual(result["B"].tokens_ms, (27, 31, 34))
        self.assertEqual(result["B"].ttft_ms, 21)
        self.assertTrue(all(s.meets(22, 7, 8) for s in result.values()))
        self.assertFalse(result["B"].meets(18, 7, 8))

    def test_arrival_inside_iteration_and_one_token(self):
        jobs = [lab.Request("B", 4, 1, 1), lab.Request("A", 2, 3, 1)]
        result = lab.replay(jobs, 8)
        self.assertEqual(result["A"].tokens_ms, (7,))
        self.assertEqual(result["B"].tokens_ms, (10,))
        self.assertIsNone(result["B"].tpot_ms)
        self.assertTrue(result["B"].meets(6, 0, 0))
        self.assertFalse(result["B"].meets(5, 0, 0))

    def test_budget_one_and_invalid_inputs(self):
        self.assertEqual(lab.replay([lab.Request("A", 0, 2, 2)], 1)["A"].tokens_ms, (6, 9))
        self.assertEqual(lab.replay([], 1), {})
        with self.assertRaises(ValueError):
            lab.replay(self.jobs, 0)
        with self.assertRaises(ValueError):
            lab.replay(self.jobs * 2, 8)

    def test_fcfs_on_single_egress(self):
        payload = 512 * 2**20
        finish = lab.link_finish_ms([(0, payload), (0, payload), (100, payload)], 25)
        self.assertAlmostEqual(finish[0], 21.47483648)
        self.assertAlmostEqual(finish[1], 42.94967296)
        self.assertAlmostEqual(finish[2], 121.47483648)
        with self.assertRaises(ValueError):
            lab.link_finish_ms([(1, 0), (0, 1)], 25)


class ExpertTests(unittest.TestCase):
    def test_active_is_not_resident(self):
        self.assertEqual(lab.EXPERT_PARAMS, 42 * 2**20)
        self.assertEqual(58 * 257 * lab.EXPERT_PARAMS, 656_463_101_952)
        self.assertEqual(58 * 9 * lab.EXPERT_PARAMS, 22_988_980_224)

    def test_coverage_counts_distinct_experts(self):
        self.assertEqual(lab.touched(0), 0)
        self.assertEqual(lab.touched(1), 8)
        # 两行各选一位，共 AA、AB、BA、BB 四种，触达数依次是 1、2、2、1。
        self.assertEqual(lab.touched(2, experts=2, top_k=1), 1.5)
        self.assertAlmostEqual(lab.touched(32), 163.31384595)
        with self.assertRaises(ValueError):
            lab.touched(1, experts=4, top_k=8)

    def test_dispatch_and_combine_have_different_widths(self):
        self.assertEqual(lab.train_payload(1024, 3), (21 * 2**20, 42 * 2**20))
        self.assertEqual(lab.train_payload(1024, 0), (0, 0))


if __name__ == "__main__":
    unittest.main()
