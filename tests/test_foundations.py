"""第 01–08 讲手算值、反例和输入边界。无需 GPU。"""

import importlib
import io
import math
import unittest


design, window, pipe, moe, roof, queue, fitting, gpu = (
    importlib.import_module(f"labs.{n:02}") for n in range(1, 9)
)


class Foundations(unittest.TestCase):
    def test_same_baseline_different_counterfactual(self):
        self.assertEqual(design.serial_us(40, 60), design.fork_join_us(40, 60))
        self.assertEqual(design.serial_us(40, 60, 4), 70)
        self.assertEqual(design.fork_join_us(40, 60, 4), 100)
        self.assertEqual(design.required_speedup(40, 64, 80), 2.5)
        self.assertTrue(math.isinf(design.required_speedup(40, 64, 64)))
        self.assertEqual(design.required_speedup(0, 64, 64), 1)

    def test_boundary_accounting(self):
        occupied = [(0, 4), (1, 3), (3, 6)]
        self.assertEqual(window.window_occupancy(occupied, 0, 6), 1.5)
        self.assertEqual(window.window_occupancy(occupied, 2, 5), 5 / 3)

    def test_finite_window(self):
        times = list(window.issues(151, 64, 300, 2))
        self.assertEqual(times[63:65], [126, 300])
        self.assertEqual(list(window.issues(301, 150, 300, 2)), list(range(0, 602, 2)))
        with self.assertRaises(ValueError):
            list(window.issues(10, 0, 300, 2))

    def test_pipeline_stalls(self):
        self.assertEqual(pipe.split(4, 2)[2], (23, 33, 36, 49))
        self.assertEqual(pipe.split(4, 1)[-1].gemm_end, 92)
        self.assertEqual(pipe.split(4, 2)[-1].gemm_end, 62)
        self.assertAlmostEqual(pipe.split(6, 2)[-1].gemm_end, 61 + 1 / 3)
        for buffers, answer in ((2, 69), (3, 66)):
            steps = pipe.schedule([10, 10, 20, 10], [13] * 4, buffers)
            self.assertEqual(steps[-1].gemm_end, answer)

    def test_mapping_keeps_margins(self):
        for name, cross in zip("ABC", [32, 16, 0]):
            d = moe.traffic(moe.PLACEMENTS[name])
            tx, rx, lr, rl = moe.loads(d, range(4))
            self.assertEqual(tx, [8_000_000] * 8)
            self.assertEqual(rx, tx)
            self.assertEqual((lr, rl), (cross * 1_000_000,) * 2)
            self.assertEqual(moe.bounds_us(d, range(4), 200, 200, 400),
                             (40, 40, 2.5 * cross, 2.5 * cross))

    def test_local_and_deduplicated_traffic(self):
        args = ((0, 0), [(0, 1), (0, 1)], 1, 4000)
        self.assertEqual(moe.traffic(*args), [[8000, 0], [8000, 0]])
        d = moe.traffic(*args, dedup=True)
        self.assertEqual(moe.loads(d, {0}), ([0, 4000], [4000, 0], 0, 4000))
        with self.assertRaises(ValueError):
            moe.bounds_us(d, {0}, 200, 100, 0)

    def test_roofline_is_interface_specific(self):
        self.assertEqual(roof.gemm(100), (3_200_000_000, 33_600_000))
        self.assertEqual(roof.gemm(100, weight_passes=2)[1], 65_600_000)
        self.assertEqual(roof.min_rows(200, 2, 1), 106)
        self.assertEqual(roof.min_rows(400, 2, 1), 223)
        self.assertTrue(math.isinf(roof.min_rows(4000, 2, 1)))
        self.assertEqual(roof.local_input_bytes(100, 4000, 4000, 25, 50), 192_000_000)
        self.assertEqual(roof.local_input_bytes(100, 4000, 4000, 50, 100), 96_000_000)

    def test_queue_and_fanout(self):
        self.assertEqual(queue.fifo([0] * 8, [1] * 8), list(range(1, 9)))
        self.assertEqual(queue.percentile([1] * 99 + [1000], .99), 1)
        self.assertAlmostEqual(queue.independent_tail(64, .01), .4744, places=4)
        self.assertEqual(queue.late_rounds(64, 100, True), 1)
        self.assertEqual(queue.late_rounds(64, 100, False), 64)

    def test_separate_regimes(self):
        d = fitting.SYNTHETIC
        self.assertEqual(fitting.fit(d[1], d[3]), (6, 5))
        self.assertEqual(fitting.fit(d[5], d[7]), (-6, 8))
        self.assertEqual(6 + 5 * d[-1][0] - d[-1][1], -36)

    def test_measurement_contract(self):
        plan = list(gpu.plan([16, 64, 256], 3))
        self.assertEqual(plan, list(gpu.plan([16, 64, 256], 3)))
        for trial in range(3):
            self.assertEqual(sorted(n for i, n in plan if i == trial), [16384, 65536, 262144])
        csv = ("src,dst,payload_B,copies,trial,elapsed_us\n"
               "0,1,1048576,8,0,9\n0,1,1048576,8,1,13\n")
        self.assertEqual(fitting.load_trials(io.StringIO(csv)), [(1.048576, 11)])
        with self.assertRaises(ValueError):
            fitting.load_trials(io.StringIO(csv + "1,0,1048576,8,2,14\n"))


if __name__ == "__main__":
    unittest.main()
