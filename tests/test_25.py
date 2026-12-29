"""从 learn-arch 根目录运行：python3 -m unittest discover -s tests -p test_25.py"""

import importlib
import unittest
from collections import Counter


lab = importlib.import_module("labs.25")
ALL = [(0, 0), (0, 1), (1, 0), (1, 1)]


class OrderTests(unittest.TestCase):
    def test_sb_sc_multiplicity_and_per_location(self):
        runs = list(lab.ordered_runs(lab.SB))
        self.assertEqual(Counter(r.values for r in runs), {(0, 1): 1, (1, 0): 1, (1, 1): 4})
        self.assertEqual(lab.outcomes(lab.ordered_runs(lab.SB, set())), ALL)

    def test_same_word_may_skip_but_not_go_back(self):
        expected = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        self.assertEqual(lab.outcomes(lab.ordered_runs(lab.CO, set())), expected)
        self.assertEqual(lab.outcomes(lab.tso_runs(lab.CO)), expected)

    def test_iriw_needs_cross_address_constraints(self):
        result = (1, 0, 1, 0)
        self.assertIn(result, lab.outcomes(lab.ordered_runs(lab.IRIW, set())))
        self.assertNotIn(result, lab.outcomes(lab.ordered_runs(lab.IRIW)))
        self.assertNotIn(result, lab.outcomes(lab.tso_runs(lab.IRIW)))

    def test_mp_needs_both_edges(self):
        for keep in ((), (0,), (1,)):
            with self.subTest(keep=keep):
                self.assertEqual(lab.outcomes(lab.ordered_runs(lab.MP, keep)), ALL)
        expected = [(0, 0), (0, 1), (1, 1)]
        self.assertEqual(lab.outcomes(lab.ordered_runs(lab.MP, (0, 1))), expected)
        self.assertEqual(lab.outcomes(lab.tso_runs(lab.MP)), expected)

    def test_sb_one_fence_is_insufficient(self):
        for threads in ((), (0,), (1,)):
            self.assertEqual(lab.outcomes(lab.tso_runs(lab.fenced_sb(*threads))), ALL)
        self.assertEqual(lab.outcomes(lab.tso_runs(lab.fenced_sb(0, 1))), ALL[1:])

    def test_fifo_forwards_newest_matching_store_and_drains(self):
        program = ((lab.W("x", 1), lab.W("x", 2), lab.W("y", 3), lab.R("x")),)
        runs = list(lab.tso_runs(program))
        self.assertEqual(lab.outcomes(runs), [(2,)])
        self.assertTrue(any("P0 转发 x=2" in run.trace for run in runs))
        for run in runs:
            sent = [step for step in run.trace if "传播" in step]
            self.assertEqual(sent, ["P0 传播 x=1", "P0 传播 x=2", "P0 传播 y=3"])


class CoherenceTests(unittest.TestCase):
    def test_mesi_eliminates_first_private_upgrade_only(self):
        trace = [(0, "R", 0), (0, "W", 0), (1, "R", 0), (1, "W", 0)]
        msi = list(lab.snoop(trace, mesi=False))
        mesi = list(lab.snoop(trace))
        self.assertEqual([s.request for s in msi], ["GetS", "Upgrade", "GetS", "Upgrade"])
        self.assertEqual([s.request for s in mesi], ["GetS", "-", "GetS", "Upgrade"])
        self.assertEqual([s.after for s in mesi], [
            ((0, "E"),), ((0, "M"),), ((0, "S"), (1, "S")), ((1, "M"),),
        ])
        self.assertEqual(mesi[2].dirty_from, 0)
        self.assertEqual(mesi[3].invalidated, 1)

    def test_false_sharing_controls(self):
        for stride, batch, requests, moves in (
            (8, 1, 16, 15), (64, 1, 2, 0), (8, 4, 4, 3), (0, 1, 16, 15),
        ):
            with self.subTest(stride=stride, batch=batch):
                bus = list(lab.snoop(lab.counter_writes(stride, batch)))
                self.assertEqual(len(bus), 16)
                self.assertEqual(sum(s.request == "GetM" for s in bus), requests)
                self.assertEqual(sum(s.dirty_from is not None for s in bus), moves)
                self.assertEqual(sum(s.invalidated for s in bus), moves)

    def test_line_boundary_and_read_only_sharing(self):
        trace = [(0, "R", 56), (1, "R", 64), (2, "R", 0), (3, "W", 8)]
        bus = list(lab.snoop(trace))
        self.assertEqual([s.line for s in bus], [0, 1, 0, 0])
        self.assertEqual([s.invalidated for s in bus], [0, 0, 0, 2])
        self.assertEqual(bus[2].after, ((0, "S"), (2, "S")))

    def test_directory_storage_counts_bits_before_rounding(self):
        gib = 1 << 30
        self.assertEqual(lab.directory_bytes(1 << 40, 64), 144 * gib)
        self.assertEqual(lab.directory_bytes(1 << 40, 64, group=8), 32 * gib)
        # 5 个代理，2 个一组：2 位状态 + 3 位 owner + 3 组；两行。
        self.assertEqual(lab.directory_bytes(128, 5, group=2), 2)
        self.assertEqual(lab.directory_bytes(128, 5), 3)

    def test_directory_waits_for_data_and_last_ack(self):
        self.assertEqual(lab.getm_cost([]), lab.GetMCost(3, 112, 50, 70))
        self.assertEqual(lab.getm_cost([10]), lab.GetMCost(5, 144, 50, 70))
        self.assertEqual(lab.getm_cost([40, 60, 110]), lab.GetMCost(9, 208, 130, 150))
        self.assertEqual(lab.getm_cost([40] * 24), lab.GetMCost(51, 880, 60, 80))

    def test_invalid_units_do_not_silently_round(self):
        with self.assertRaises(ValueError):
            list(lab.snoop([(0, "R", 3)]))
        with self.assertRaises(ValueError):
            lab.directory_bytes(65, 8)
        with self.assertRaises(ValueError):
            lab.getm_cost([-1])


if __name__ == "__main__":
    unittest.main()
