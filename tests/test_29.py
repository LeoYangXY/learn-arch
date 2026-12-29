"""从 learn-arch 根运行：python3 -m unittest discover -s tests -p test_29.py"""

import importlib
import itertools
import unittest
from collections import Counter

lab = importlib.import_module("labs.29")


class PublicationTest(unittest.TestCase):
    def test_publication_and_reuse_are_independent(self):
        self.assertEqual(set(lab.handoffs()), {(1, 1)})
        self.assertEqual(set(lab.handoffs("")), set(itertools.product([0, 1], repeat=2)))
        self.assertEqual(set(lab.handoffs(ack=False)), {(1, 1), (1, 2), (2, 2)})
        trace = lab.handoffs(ack=False)[1, 2]
        self.assertLess(trace.index("x"), trace.index("U"))
        self.assertLess(trace.index("U"), trace.index("y"))

    def test_signal_only_covers_its_payload(self):
        self.assertEqual(set(lab.handoffs("Y")), {(0, 1), (1, 1)})
        self.assertEqual(set(lab.handoffs("X")), {(1, 0), (1, 1)})
        with self.assertRaises(ValueError):
            lab.handoffs("Z")


class CopyTest(unittest.TestCase):
    def test_phase_can_receive_completion_before_arrival(self):
        self.assertEqual(lab.phase(8192, "KAV").balances,
                         ((1, 0), (1, -4096), (0, 4096), (0, 0)))
        for events in itertools.permutations("AKV"):
            result = lab.phase(8192, "".join(events))
            self.assertEqual(result.outcome, "ready")
            self.assertNotIn((0, 0), result.balances[:-1])
            self.assertEqual(result.balances[-1], (0, 0))

    def test_wrong_byte_count(self):
        outcomes = Counter(lab.phase(4096, "".join(e)).outcome
                           for e in itertools.permutations("AKV"))
        self.assertEqual(outcomes, {"early": 4, "stuck": 2})
        self.assertEqual(lab.phase(4096, "KVA").balances[-1], (0, -4096))
        self.assertEqual(lab.phase(12288, "AKV").balances[-1], (0, 4096))
        with self.assertRaises(ValueError):
            lab.phase(8192, "KKA")

    def test_pipeline_fill_drain_and_bottleneck(self):
        for n, load, compute in itertools.product(range(1, 7), [6, 9], [6, 9]):
            self.assertEqual(lab.pipeline_cycles(n, 1, load, compute), n * (load + compute))
            expected = load + compute + (n - 1) * max(load, compute)
            for slots in (2, 3):
                self.assertEqual(lab.pipeline_cycles(n, slots, load, compute), expected)
        self.assertEqual(lab.pipeline_cycles(0, 2, 6, 9), 0)
        with self.assertRaises(ValueError):
            lab.pipeline_cycles(3, 0, 6, 9)


class VisibilityTest(unittest.TestCase):
    def test_transport_completion_is_a_prerequisite(self):
        self.assertEqual(lab.rdma_path(at_bar=False, native=200, scope=100, host_flush=True),
                         "wait_transport")

    def test_observer_and_flush_capability(self):
        for native, scope, host, result in [
            (0, 100, False, "fallback"), (0, 100, True, "host_flush"),
            (100, 100, False, "native"), (100, 200, True, "host_flush"),
            (100, 200, False, "fallback"), (200, 100, True, "native"),
        ]:
            self.assertEqual(lab.rdma_path(at_bar=True, native=native, scope=scope,
                                           host_flush=host), result)
        with self.assertRaises(ValueError):
            lab.rdma_path(at_bar=True, native=100, scope=0, host_flush=True)


class ProgressTest(unittest.TestCase):
    def test_every_maximal_path_drains_with_independent_acks(self):
        for total, slots in itertools.product(range(7), range(1, 5)):
            for batch in range(1, slots + 1):
                terminals = lab.ring_terminals(total, slots, batch)
                self.assertEqual(set(terminals), {(total,) * 4})
                trace = terminals[(total,) * 4]
                self.assertEqual(trace.count("A"), (total + batch - 1) // batch)

    def test_too_large_batch_and_missing_tail_differ(self):
        self.assertEqual(set(lab.ring_terminals(5, 2, 3)), {(2, 2, 2, 0)})
        self.assertEqual(set(lab.ring_terminals(5, 2, 2, flush_tail=False)), {(5, 5, 5, 4)})
        # 总数已知且小于窗口时，最后一批可直接收尾。
        self.assertEqual(set(lab.ring_terminals(1, 2, 3)), {(1, 1, 1, 1)})

    def test_ack_using_data_slot_can_pass_or_deadlock(self):
        terminals = lab.ring_terminals(3, 2, ack_needs_slot=True)
        self.assertEqual(set(terminals), {(2, 2, 2, 0), (3, 3, 3, 1), (3, 3, 3, 3)})
        for end, trace in terminals.items():
            p = d = c = a = 0
            for event in trace:
                if event in "PA":
                    self.assertLess(p - a, 2)
                p += event == "P"
                d += event == "D"
                c += event == "C"
                a += event == "A"
                self.assertTrue(0 <= a <= c <= d <= p <= 3 and p - a <= 2)
            self.assertEqual((p, d, c, a), end)

    def test_invalid_inputs(self):
        for args in [(-1, 2, 1), (1, 0, 1), (2, 2, 0)]:
            with self.assertRaises(ValueError):
                lab.ring_terminals(*args)


if __name__ == "__main__":
    unittest.main()
