"""在课程根目录运行 python3 -m unittest discover -s tests -p 'test_37.py'。"""

import importlib
import unittest


lab = importlib.import_module("labs.37")


class PipelineTests(unittest.TestCase):
    def test_bypass_cost_is_not_more_link_bandwidth(self):
        by_flit = lab.router()
        locked = lab.router(hold_output=True)
        self.assertEqual([(p.flit, p.sa_cycle) for p in by_flit],
                         [("A0", 2), ("A1", 3), ("B0", 4), ("A2", 8), ("A3", 9)])
        self.assertEqual(locked[-1].flit, "B0")
        self.assertEqual(locked[-1].arrival_cycle, 13)
        self.assertEqual([p for p in by_flit if p.flit.startswith("A")], locked[:-1])
        for trace in (by_flit, locked):
            self.assertEqual(len({p.lt_cycle for p in trace}), len(trace))
            for p in trace:
                self.assertEqual(p[1:], tuple(range(p.sa_cycle, p.sa_cycle + 4)))

    def test_more_credit_does_not_remove_real_contention(self):
        trace = lab.router(depth=6)
        self.assertEqual([p.sa_cycle for p in trace], [2, 3, 4, 5, 6])
        self.assertEqual([p.flit for p in trace], ["A0", "A1", "B0", "A2", "A3"])


class CreditTests(unittest.TestCase):
    def test_slot_accounting_and_same_cycle_reuse(self):
        path = lab.credit_path((3,), 10)
        self.assertEqual([t for t, row in enumerate(path) if row[0].sent], [0, 1, 2, 5, 6, 7])
        self.assertEqual(path[2][0], lab.Hop(True, False, 0, 2, 1, 0))
        self.assertEqual(path[5][0], lab.Hop(True, True, 0, 1, 0, 2))
        self.assertTrue(all(row[0].sent for row in lab.credit_path((5,), 30)))

    def test_two_hop_stop_propagates_backwards(self):
        path = lab.credit_path((5, 5), 25, stop_cycles=range(9, 15))
        self.assertEqual([t for t, row in enumerate(path) if not row[0].sent], list(range(13, 19)))
        self.assertEqual([t for t, row in enumerate(path) if t >= 3 and not row[1].sent],
                         list(range(11, 17)))
        for a, b in path:
            self.assertEqual(a.freed, b.sent)

    def test_conservation_during_sustained_backpressure(self):
        depths = (4, 2, 3)
        path = lab.credit_path(depths, 100, forward_cycles=1, hold_cycles=0,
                               back_cycles=3, stop_cycles=range(8, 70))
        outstanding = 0
        for row in path:
            outstanding += row[0].sent - row[-1].freed
            self.assertEqual(outstanding, sum(h.forward + h.queued for h in row))
            for h, depth in zip(row, depths):
                self.assertEqual(sum(h[2:]), depth)
                self.assertGreaterEqual(min(h[2:]), 0)
        self.assertFalse(path[50][0].sent)
        self.assertTrue(any(row[-1].freed for row in path[70:]))

    def test_incast_same_finish_different_peak(self):
        burst = lab.incast((0, 0, 0, 0), 4)
        stagger = lab.incast((0, 4, 8, 12), 4)
        self.assertEqual(burst, [3, 6, 9, 12] + list(range(11, -1, -1)))
        self.assertEqual(stagger, [0] * 16)


class SchedulingTests(unittest.TestCase):
    def test_hol_and_maximal_but_not_maximum(self):
        self.assertEqual(lab.Matcher(2).step([{0}, {0}]), [(0, 0)])
        self.assertEqual(lab.Matcher(2).step([{0}, {0, 1}]), [(0, 0), (1, 1)])
        self.assertEqual(lab.Matcher(2).step([{0, 1}, {0}], rounds=2), [(0, 0)])

    def test_only_first_iteration_updates_pointers(self):
        # 两拍均为满匹配，错误地更新补配指针会改变第二拍的连接而不改变总数。
        m = lab.Matcher(3)
        wants = [{0, 1, 2}, {0, 1}, {1, 2}]
        self.assertEqual(m.step(wants, rounds=2), [(0, 0), (1, 1), (2, 2)])
        self.assertEqual(m.grant, [1, 0, 0])
        self.assertEqual(m.accept, [1, 0, 0])
        self.assertEqual(m.step(wants, rounds=2), [(0, 1), (1, 0), (2, 2)])
        self.assertEqual(m.grant, [2, 1, 0])
        self.assertEqual(m.accept, [2, 1, 0])

    def test_sync_control(self):
        wants = [set(range(4)) for _ in range(4)]
        islip, rrm = lab.Matcher(4), lab.Matcher(4, rrm=True)
        self.assertEqual([len(islip.step(wants)) for _ in range(6)], [1, 2, 3, 4, 4, 4])
        self.assertEqual([len(rrm.step(wants)) for _ in range(6)], [1] * 6)

    def test_finite_switch_not_large_n_limit(self):
        u, m2 = lab.saturated_fifo(2)
        self.assertAlmostEqual(u, 0.75, delta=0.015)
        self.assertAlmostEqual(m2, 0.625, delta=0.02)
        u, m2 = lab.saturated_fifo(32, slots=4000)
        self.assertTrue(0.58 < u < 0.61)
        self.assertAlmostEqual(4*u - m2 - u/32, 2, delta=0.015)


class DependencyTests(unittest.TestCase):
    def test_ring_routes_and_strict_order(self):
        self.assertFalse(lab.cycle(lab.ring_dependencies(2, False)))
        self.assertEqual(lab.cycle(lab.ring_dependencies(4, False)),
                         ["C0.0", "C1.0", "C2.0", "C3.0", "C0.0"])
        for n in range(3, 9):
            split = lab.ring_dependencies(n, True)
            self.assertEqual(split[f"C{n - 1}.0"], {"C0.1"})
            self.assertFalse(lab.cycle(split))

    def test_possible_cycle_versus_closed_wait(self):
        waits = {"A": {"B", "E"}, "B": {"A"}, "Z": {"B"}}
        self.assertTrue(lab.cycle(waits))
        self.assertEqual(lab.closed_wait(waits), set())
        waits["E"] = {"B"}
        self.assertEqual(lab.closed_wait(waits), set(waits))
        waits["E"] = set()
        self.assertEqual(lab.closed_wait(waits), set())


if __name__ == "__main__":
    unittest.main()
