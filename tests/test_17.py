"""从 learn-arch 根目录运行 python3 -m unittest discover -s tests -p test_17.py。"""

import importlib
import unittest


lab = importlib.import_module('labs.17')


class CacheTest(unittest.TestCase):
    def test_address_and_line_boundary(self):
        self.assertEqual(lab.split_address(0x13A4, 64, 64), (1, 14, 36))
        self.assertEqual(lab.split_address(0x23A4, 64, 64), (2, 14, 36))
        reads = [("R", i) for i in (0, 4, 60, 64)]
        self.assertEqual(lab.cache(reads), lab.CacheStats(2, 2, 128, 0))

    def test_constant_capacity(self):
        conflict = [("R", 0x13A4 + i * 4096) for i in range(3)] * 4
        padded = [("R", 0x13A4 + i * 4160) for i in range(3)] * 4
        self.assertEqual(lab.cache(conflict), lab.CacheStats(0, 12, 768, 0))
        expected = lab.CacheStats(9, 3, 192, 0)
        self.assertEqual(lab.cache(padded), expected)
        self.assertEqual(lab.cache(conflict, ways=4, sets=32), expected)
        self.assertEqual(lab.cache(conflict, ways=128, sets=1), expected)

    def test_lru_and_fifo_can_each_win(self):
        for last, lru_hits, fifo_hits in ((0, 2, 1), (1, 1, 2)):
            trace = [("R", line * 64) for line in (0, 1, 0, 2, last)]
            self.assertEqual(lab.cache(trace, sets=1).hits, lru_hits)
            self.assertEqual(lab.cache(trace, sets=1, policy="FIFO").hits, fifo_hits)

    def test_twenty_stores(self):
        trace = [("W", 0)] * 20
        self.assertEqual(lab.cache(trace), lab.CacheStats(19, 1, 64, 64))
        self.assertEqual(lab.cache(trace, write_back=False), lab.CacheStats(19, 1, 64, 80))
        bypass = lab.cache(trace, write_back=False, write_allocate=False)
        self.assertEqual(bypass, lab.CacheStats(0, 20, 0, 80))

    def test_no_allocate_still_updates_hits(self):
        trace = [("W", 0), ("R", 0), ("W", 4), ("R", 64), ("W", 64)]
        result = lab.cache(trace, sets=1, ways=1, write_allocate=False)
        # 首写绕行 4 B；第 0 行脏淘汰，第 1 行在末尾写回。
        self.assertEqual(result, lab.CacheStats(2, 3, 128, 132))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            lab.cache([("R", 62)])
        with self.assertRaises(ValueError):
            lab.cache([], ways=0)
        with self.assertRaises(ValueError):
            lab.read_window([0], mshrs=0)
        with self.assertRaises(ValueError):
            lab.bank_rounds([1], ports=0)


class WindowTest(unittest.TestCase):
    def test_merge_when_full_and_block_at_head(self):
        result = lab.read_window(
            [0, 0, 1, 0, 2, 0], mshrs=2, latency_ns=10, issue_gap_ns=1, reply_gap_ns=1
        )
        self.assertEqual(result, lab.ReadRun(3, 2, 1, 6, 0, 20))

    def test_fill_precedes_lookup_at_same_time(self):
        result = lab.read_window([5, 5], mshrs=1, latency_ns=10)
        self.assertEqual(result, lab.ReadRun(1, 0, 1, 0, 0, 11))

    def test_equal_latency_different_batch_time(self):
        self.assertEqual(lab.read_window(range(8), mshrs=1).elapsed_ns, 960)
        self.assertEqual(lab.read_window(range(8), mshrs=8).elapsed_ns, 190)

    def test_bandwidth_plateau_and_queue_location(self):
        batch = [lab.read_window(range(120), mshrs=n) for n in (1, 4, 8, 12, 24)]
        self.assertEqual([run.elapsed_ns for run in batch], [14400, 3630, 1870, 1310, 1310])
        small = lab.read_window(range(120), mshrs=12, issue_gap_ns=2)
        large = lab.read_window(range(120), mshrs=24, issue_gap_ns=2)
        self.assertEqual(small.elapsed_ns, large.elapsed_ns)
        self.assertLess(large.blocked_ns, small.blocked_ns)
        self.assertGreater(large.reply_queue_ns, small.reply_queue_ns)
        # 三个最早时刻 10、11、12 ns 被串成 10、14、18 ns，累计多等 9 ns。
        short = lab.read_window(range(3), mshrs=3, latency_ns=10, issue_gap_ns=1, reply_gap_ns=4)
        self.assertEqual(short, lab.ReadRun(3, 0, 0, 0, 9, 18))


class LayoutAndTranslationTest(unittest.TestCase):
    def test_segments_count_distinct_intersections(self):
        self.assertEqual(lab.global_segments(reversed(range(32))), 4)
        self.assertEqual(lab.global_segments(range(1, 33)), 5)
        self.assertEqual(lab.global_segments(32 * i for i in range(32)), 32)
        self.assertEqual(lab.global_segments([0] * 32), 1)

    def test_broadcast_is_not_a_strided_read(self):
        self.assertEqual(lab.bank_rounds([0] * 32), 1)
        self.assertEqual(lab.bank_rounds([0, 32, 64, 0], ports=2), 2)
        self.assertEqual(lab.bank_rounds([]), 0)

    def test_layout_preserves_elements_but_changes_conflicts(self):
        for layout, col, diag in (("plain", 32, 1), ("pad", 1, 2), ("xor", 1, 32)):
            with self.subTest(layout=layout):
                tile = [[lab.tile_word(i, j, layout) for j in range(32)] for i in range(32)]
                self.assertEqual(len({word for row in tile for word in row}), 1024)
                self.assertTrue(all(lab.bank_rounds(row) == 1 for row in tile))
                self.assertTrue(all(lab.bank_rounds(column) == col for column in zip(*tile)))
                self.assertEqual(lab.bank_rounds(tile[i][i] for i in range(32)), diag)

    def test_tlb_capacity_and_sparse_huge_pages(self):
        dense = [4096 * i for i in range(65)] * 4
        sparse = [2**21 * i for i in range(65)] * 4
        self.assertEqual(lab.tlb_misses(dense, 4096, 64), 260)
        self.assertEqual(lab.tlb_misses(dense, 4096, 65), 65)
        self.assertEqual(lab.tlb_misses(dense, 2**21, 64), 1)
        self.assertEqual(lab.tlb_misses(sparse, 2**21, 64), 260)


if __name__ == "__main__":
    unittest.main()
