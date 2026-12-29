"""从仓库根目录运行 python3 -m unittest discover -s tests -p 'test_13.py'。"""

import importlib
import unittest
from itertools import product


lab = importlib.import_module('labs.13')


class MaskTests(unittest.TestCase):
    def test_paths_and_incomplete_warp(self):
        self.assertEqual(lab.branch_masks("HL" * 4), [255] + [85] * 4 + [170] * 2 + [255])
        self.assertEqual(lab.branch_masks("HLL"), [7, 1, 1, 1, 1, 6, 6, 7])
        self.assertEqual(lab.branch_masks(""), [])

    def test_permutation_changes_issues_not_work(self):
        for length in range(8):
            for labels in product("HL", repeat=length):
                path = "".join(labels)
                masks = lab.branch_masks(path, 4)
                self.assertEqual(sum(x.bit_count() for x in masks),
                                 6 * path.count("H") + 4 * path.count("L"))
        self.assertEqual(len(lab.branch_masks("HL" * 8)), 16)
        self.assertEqual(len(lab.branch_masks("H" * 8 + "L" * 8)), 10)

    def test_reject_unknown_path(self):
        with self.assertRaises(ValueError):
            lab.branch_masks("HX")


class SchedulerTests(unittest.TestCase):
    def test_register_rounding_and_other_limits(self):
        self.assertEqual([lab.resident_blocks(128, r) for r in (32, 33, 40, 41)],
                         [16, 12, 12, 10])
        self.assertEqual(lab.resident_blocks(129, 32), 12)
        self.assertEqual(lab.resident_blocks(1, 1), 32)
        self.assertEqual(lab.resident_blocks(128, 37, 20 * 1024), 4)
        self.assertEqual(lab.resident_blocks(128, 37, 97 * 1024), 0)

    def test_partition_is_a_distinct_assumption(self):
        self.assertEqual([lab.resident_blocks(128, 37, pools=p) for p in (1, 4)], [12, 12])
        self.assertEqual([lab.resident_blocks(320, 37, pools=p) for p in (1, 4)], [5, 4])

    def test_round_robin_and_same_chain_deadline(self):
        trace = lab.issue_trace(2, "A", cycles=8)
        self.assertEqual([s.eligible for s in trace[:4]], [(0, 1), (1,), (), ()])
        self.assertEqual([s.issued for s in trace], ["0A", "1A", "-", "-"] * 2)

    def test_instruction_order_and_structural_limit(self):
        def issued(warps, pattern, gap=1):
            return sum(s.issued != "-" for s in lab.issue_trace(warps, pattern, gap=gap))

        self.assertEqual(issued(4, "A"), 12)
        self.assertEqual(issued(2, "AB"), 12)
        self.assertEqual(issued(2, "AABB"), 8)
        self.assertEqual(issued(8, "AB", gap=2), 6)

    def test_latency_is_not_a_fixed_magic_number(self):
        trace = lab.issue_trace(1, "AB", latency=5, cycles=6)
        self.assertEqual([s.issued for s in trace], ["0A", "0B", "-", "-", "-", "0A"])
        with self.assertRaises(ValueError):
            lab.issue_trace(1, "")


class CollectorTests(unittest.TestCase):
    def test_more_slots_only_help_if_ports_are_available(self):
        cold = [(0, 1 + 4 * i, 2 + 4 * i) for i in range(4)]
        hot = [(0, 4 + 8 * i, 8 + 8 * i) for i in range(4)]
        self.assertEqual([len(lab.collect(cold, s)) for s in (1, 2, 3)], [12, 7, 6])
        self.assertEqual([len(lab.collect(hot, s)) for s in (1, 2, 3)], [12, 12, 12])
        reuse = [hot[0]] + [row[1:] for row in hot[1:]]
        self.assertEqual(len(lab.collect(reuse)), 9)

    def test_write_priority_bypass_and_one_dispatch(self):
        steps = lab.collect([[0, 1], [2]], writes=(0,))
        self.assertEqual([s.reads for s in steps], [((0, 1),), ((0, 0), (1, 2)), ()])
        self.assertEqual([s.sent for s in steps], [None, 0, 1])
        self.assertEqual(lab.collect([[]]), [lab.Collection((), 0)])

    def test_conservation_and_port_constraints(self):
        instructions = [[1, 1, 2], [2, 5], [1, 6, 0], [], [8, 9]]
        expected = [(i, r) for i, regs in enumerate(instructions) for r in regs]
        trace = lab.collect(instructions, slots=3, banks=2)
        self.assertCountEqual([pair for s in trace for pair in s.reads], expected)
        self.assertCountEqual([s.sent for s in trace if s.sent is not None], range(5))
        for step in trace:
            self.assertEqual(len({r % 2 for _, r in step.reads}), len(step.reads))
            self.assertEqual(len({i for i, _ in step.reads}), len(step.reads))


class ArrayTests(unittest.TestCase):
    def test_wavefront_and_result(self):
        for flow in ("OS", "WS"):
            result, active = lab.systolic([[1, 2, 3], [4, 5, 6]], [[1, 2], [3, 4], [5, 6]], flow)
            self.assertEqual(result, [[22, 28], [49, 64]])
            self.assertEqual(active, [1, 3, 4, 3, 1])

    def test_both_mappings_against_scalar_matmul(self):
        for m, n, k in product(range(1, 5), repeat=3):
            a = [[2 * i - t for t in range(k)] for i in range(m)]
            b = [[t + j - 2 for j in range(n)] for t in range(k)]
            reference = [[sum(x * y for x, y in zip(row, col))
                          for col in zip(*b)] for row in a]
            for flow in ("OS", "WS"):
                result, active = lab.systolic(a, b, flow)
                self.assertEqual(result, reference)
                self.assertEqual(sum(active), m * k * n)
                self.assertEqual(len(active), m + n + k - 2)
                self.assertEqual((active[0], active[-1]), (1, 1))

    def test_shape_order_can_reverse(self):
        def cycles(m, k, overlap):
            return [lab.os_cycles(m, 32, k, r, c, overlap) for r, c in ((8, 8), (2, 32))]

        self.assertEqual(cycles(2, 64, False), [312, 96])
        self.assertEqual(cycles(8, 64, False), [312, 384])
        self.assertEqual(cycles(2, 4, False), [72, 36])
        self.assertEqual(cycles(2, 4, True), [30, 36])
        self.assertEqual(lab.os_cycles(3, 5, 4, 2, 4), 4 * 8)

    def test_bad_shapes(self):
        with self.assertRaises(ValueError):
            lab.systolic([[1]], [[1], [2]])
        with self.assertRaises(ValueError):
            lab.systolic([[1]], [[1]], "unknown")
        with self.assertRaises(ValueError):
            lab.os_cycles(1, 1, 1, 0, 1)


if __name__ == "__main__":
    unittest.main()
