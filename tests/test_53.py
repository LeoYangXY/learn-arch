"""从 learn-arch 根目录运行：python3 -m unittest discover -s tests -p 'test_53.py'。"""

import importlib
import math
import unittest


lab = importlib.import_module('labs.53')


class TensorParallelTests(unittest.TestCase):
    x = (2, 1)
    a = ((1, -1, 2, 0), (1, 1, -1, 2))
    b = ((1, 2), (2, 1), (-1, 1), (1, 0))
    dy = (1, 2)

    def test_partial_sums_and_weight_gradients(self):
        result = lab.tp_mlp(self.x, self.a, self.b, self.dy, 2)
        self.assertEqual(result.partial_y, ((3, 6), (-1, 3)))
        self.assertEqual(result.partial_dx, ((5, 5), (2, 1)))
        self.assertEqual(result.y, (2, 9))
        self.assertEqual(result.dx, (7, 6))
        self.assertEqual(result.da, ((10, 0, 2, 2), (5, 0, 1, 1)))
        self.assertEqual(result.db, ((3, 6), (0, 0), (3, 6), (2, 4)))
        for tp in (1, 4):
            self.assertEqual(lab.tp_mlp(self.x, self.a, self.b, self.dy, tp)[:4], result[:4])

    def test_dx_from_a_change_in_loss(self):
        def loss(x):
            y = lab.tp_mlp(x, self.a, self.b, self.dy, 1).y
            return y[0] + 2 * y[1]

        dx = lab.tp_mlp(self.x, self.a, self.b, self.dy, 2).dx
        for i in range(2):
            changed = list(self.x)
            changed[i] += 0.01
            self.assertAlmostEqual((loss(changed) - loss(self.x)) / 0.01, dx[i])

    def test_tp_network_and_crossover(self):
        self.assertEqual(8 * lab.phase_bytes(32 * lab.MiB, 4), 192 * lab.MiB)
        self.assertEqual(lab.mlp_us(4, 2, 8, 1, 1, 1, 1)[1], 0)
        local = sum(lab.mlp_us(4096, 4096, 16384, 4, 200, 200, 1))
        self.assertAlmostEqual(local, 1632.04777472)
        self.assertGreater(sum(lab.mlp_us(4096, 4096, 16384, 8, 200, 63, 1)), local)
        self.assertLess(sum(lab.mlp_us(4096, 4096, 16384, 8, 200, 64, 1)), local)

    def test_reject_inexact_splits(self):
        with self.assertRaises(ValueError):
            lab.tp_mlp(self.x, self.a, self.b, self.dy, 3)
        with self.assertRaises(ValueError):
            lab.phase_bytes(10, 3)


class DataParallelTests(unittest.TestCase):
    def test_bucket_order_and_latency(self):
        mb = 1_000_000
        small = [(n, 8 * mb) for n in (100, 200, 300, 400)]
        paired = [(200, 16 * mb), (400, 16 * mb)]
        self.assertEqual(lab.bucket_ends_us(small, 2, 100, 80), (260, 420, 580, 740))
        self.assertEqual(lab.bucket_ends_us(paired, 2, 100, 80), (440, 680))
        self.assertEqual(lab.bucket_ends_us(reversed(paired), 2, 100, 80), (640, 880))
        self.assertEqual(lab.bucket_ends_us([(400, 32 * mb)], 2, 100, 80), (800,))
        self.assertEqual(lab.bucket_ends_us(small, 2, 100, 10)[-1], 490)
        self.assertEqual(lab.bucket_ends_us(small, 1, 100, 80)[-1], 400)

    def test_sharded_state_and_precision(self):
        self.assertEqual(lab.state_bytes(8, 8), (128, 44, 30, 16))
        self.assertEqual(lab.state_bytes(8, 8, 4), (144, 60, 32, 18))
        self.assertEqual(lab.state_bytes(8, 1), (128,) * 4)
        with self.assertRaises(ValueError):
            lab.state_bytes(7, 4)

    def test_simultaneous_release_and_prefetch(self):
        # 每单位 256 MiB，前一笔在 80 us 释放，不与同刻的分配重叠。
        spans = [(0, 100, 4), (20, 70, 2), (40, 80, 2), (40, 60, 1)]
        self.assertEqual(lab.peak_bytes(8, spans + [(80, 130, 2)]), (17, 40))
        self.assertEqual(lab.peak_bytes(8, spans + [(50, 100, 2)]), (19, 50))
        self.assertEqual(lab.peak_bytes(0, [(1, 3, 4), (3, 5, 7)]), (7, 3))
        self.assertEqual(lab.peak_bytes(10, []), (10, 0))


class PipelineTests(unittest.TestCase):
    def test_lifetimes_differ_but_ideal_bubbles_match(self):
        args = ([100] * 4, [200] * 4, 8)
        self.assertEqual(lab.pipeline(*args, "gpipe")[:2], (3300, (8, 8, 8, 8)))
        self.assertEqual(lab.pipeline(*args, "1f1b")[:2], (3300, (4, 3, 2, 1)))
        self.assertEqual(lab.pipeline([1] * 4, [1] * 4, 2)[:2], (10, (2, 2, 2, 1)))
        self.assertEqual(lab.pipeline([1], [2], 4)[:2], (12, (1,)))

    def test_uneven_stages_and_hops_respect_dependencies(self):
        f, b, m, hop = (7, 11, 5), (9, 12, 8), 5, 3
        for schedule in ("gpipe", "1f1b"):
            total, _, done = lab.pipeline(f, b, m, schedule, hop)
            self.assertEqual(len(done), len(f) * m * 2)
            self.assertEqual(total, max(done.values()))
            for s in range(len(f)):
                spans = []
                for j in range(m):
                    start_f = done[s, "F", j] - f[s]
                    start_b = done[s, "B", j] - b[s]
                    self.assertGreaterEqual(start_b, done[s, "F", j])
                    if s:
                        self.assertGreaterEqual(start_f, done[s - 1, "F", j] + hop)
                    if s + 1 < len(f):
                        self.assertGreaterEqual(start_b, done[s + 1, "B", j] + hop)
                    spans.extend([(start_f, start_f + f[s]), (start_b, start_b + b[s])])
                spans.sort()
                for left, right in zip(spans, spans[1:]):
                    self.assertLessEqual(left[1], right[0])

    def test_slow_stage_breaks_balance_assumption(self):
        total, _, _ = lab.pipeline([100, 150, 100, 100], [200, 300, 200, 200], 8)
        self.assertGreaterEqual(total, 8 * 450)
        with self.assertRaises(ValueError):
            lab.pipeline([1], [1, 1], 4)


def dense_attention(q, k, v, causal):
    out = []
    for i, query in enumerate(q):
        scores = [query * key for key in (k[:i + 1] if causal else k)]
        weights = [math.exp(s - max(scores)) for s in scores]
        out.append(sum(w * value for w, value in zip(weights, v)) / sum(weights))
    return out


class ContextParallelTests(unittest.TestCase):
    def test_online_normalization_and_mask(self):
        for cp in (1, 2, 4):
            for causal in (True, False):
                for shift in (0, 1000, -1000):
                    q = [1.0] * 4
                    k = [shift, shift, shift + math.log(2), shift + math.log(2)]
                    v = [2, 4, 8, 10]
                    y = lab.ring_attention(q, k, v, [1] * 4, cp, causal)[0]
                    for got, expected in zip(y, dense_attention(q, k, v, causal)):
                        self.assertAlmostEqual(got, expected)
                    self.assertAlmostEqual(y[-1], 7)
                    self.assertAlmostEqual(y[0], 2 if causal else 7)

    def test_gradients_against_dense_loss(self):
        tensors = [[1, -0.5, 2, 0.25], [0, 1, 2, -2], [1, -1, 3, 7]]
        dout = [2, 3, -1, 4]
        eps = 1e-5
        for causal in (True, False):
            _, *grads = lab.ring_attention(*tensors, dout, 2, causal)
            for values, grad in zip(tensors, grads):
                for i, old in enumerate(values):
                    losses = []
                    for delta in (eps, -eps):
                        values[i] = old + delta
                        y = dense_attention(*tensors, causal)
                        losses.append(sum(a * b for a, b in zip(y, dout)))
                    values[i] = old
                    self.assertAlmostEqual(grad[i], (losses[0] - losses[1]) / (2 * eps), places=7)

    def test_protocol_and_directed_cuts(self):
        self.assertEqual(lab.cp_sent_bytes(4096, 512, 1), (0, 0))
        self.assertEqual(lab.cp_sent_bytes(4096, 512, 4), (24 * lab.MiB, 88 * lab.MiB))
        self.assertEqual(lab.island_bytes("A"), ((0, lab.GiB),) * 4)
        self.assertEqual(lab.island_bytes("B"), ((14 * lab.GiB, 0),) * 4)
        self.assertEqual(lab.island_bytes("B", 1, 1)[0], (448 * lab.MiB, 0))
        with self.assertRaises(ValueError):
            lab.ring_attention([1] * 3, [2] * 3, [3] * 3, [4] * 3, 2)


if __name__ == "__main__":
    unittest.main()
