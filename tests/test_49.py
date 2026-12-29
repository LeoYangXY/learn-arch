"""在 learn-arch 运行 python3 -m unittest discover -s tests -p 'test_49.py'。"""

import importlib
import unittest

lab = importlib.import_module("labs.49")


class DataPathTests(unittest.TestCase):
    def test_units_and_staging(self):
        self.assertAlmostEqual(lab.latency_us(4000, (50, 40, 50), 2), 2.26)
        self.assertAlmostEqual(lab.latency_us(4000, (40,), 0.8), 0.9)
        self.assertAlmostEqual(lab.latency_us(4_000_000, (40,), 2), 102)

    def test_setup_break_even(self):
        relay = lab.latency_us(4000, (50, 40, 50), 2)

        def direct(k):
            return lab.latency_us(4000, (40,), 2, setup_us=24, reuse=k)

        self.assertGreater(direct(149), relay)
        self.assertAlmostEqual(direct(150), relay)
        self.assertLess(direct(151), relay)

    def test_invalid_path(self):
        for path in ((), (0,), (10, -1)):
            with self.assertRaises(ValueError):
                lab.latency_us(100, path, 1)
        with self.assertRaises(ValueError):
            lab.latency_us(100, (10,), 1, reuse=0)


class EndpointTests(unittest.TestCase):
    def test_local_and_remote_credits_are_distinct(self):
        e = lab.endpoint(2000, 256)
        self.assertEqual((e.request_Mps, e.doorbell_Mps, e.completion_Mps), (40, 10, 5))
        self.assertEqual((e.min_sq_slots, e.min_remote_slots), (127, 320))
        self.assertEqual(e.ceiling_GBps, 64)
        self.assertEqual(lab.endpoint(2000, 320, sq_slots=127).ceiling_GBps, 80)
        self.assertLess(lab.endpoint(2000, 320, sq_slots=126).ceiling_GBps, 80)

    def test_small_messages_and_rounding_up(self):
        short = lab.endpoint(256, 512)
        self.assertAlmostEqual(short.ceiling_GBps, 12.288)
        self.assertEqual((short.min_sq_slots, short.min_remote_slots), (945, 2500))
        packed = lab.endpoint(2048, 512)
        self.assertEqual((packed.min_sq_slots, packed.min_remote_slots), (125, 313))
        self.assertEqual(packed.ceiling_GBps, 80)

    def test_no_complete_group(self):
        with self.assertRaises(ValueError):
            lab.endpoint(2000, 512, sq_slots=7)


class PipelineTests(unittest.TestCase):
    def test_two_slots_wait_for_consumers(self):
        p = lab.pipeline(4, 2)
        self.assertEqual([t.ready_us for t in p.tiles], [22, 44, 98, 120])
        self.assertEqual([t.done_us for t in p.tiles], [76, 92, 114, 136])
        self.assertEqual((p.buffer_MB, p.traffic_MB, p.hbm_floor_us), (4, 88, 110))
        self.assertAlmostEqual(p.elapsed_us, 136 + 32 * ((750 + 4000 / 22) / 800 - 1))

    def test_budget_and_weight_reuse_reverse_choice(self):
        coarse, middle, fine = (lab.pipeline(n, n // 2) for n in (2, 4, 8))
        self.assertAlmostEqual(coarse.elapsed_us, 164)
        self.assertAlmostEqual(fine.elapsed_us, 170)
        self.assertLess(middle.elapsed_us, min(coarse.elapsed_us, fine.elapsed_us))
        warm = lab.pipeline(8, 4, reload_weights=False)
        self.assertEqual((warm.elapsed_us, warm.traffic_MB), (128, 56))
        self.assertLess(warm.elapsed_us, middle.elapsed_us)
        self.assertEqual(lab.pipeline(4, 2, sm_tax=0.25).elapsed_us, 159)

    def test_no_overwrite_or_read_before_ready(self):
        for n in (1, 2, 4, 8, 16):
            for slots in range(1, n + 1):
                p = lab.pipeline(n, slots, hbm_GBps=500)
                self.assertGreaterEqual(p.elapsed_us + 1e-8, p.hbm_floor_us)
                self.assertGreaterEqual(p.elapsed_us, p.tiles[-1].done_us)
                for i, tile in enumerate(p.tiles):
                    self.assertGreaterEqual(tile.gemm_start_us, tile.ready_us)
                    if i >= slots:
                        self.assertGreaterEqual(tile.copy_start_us, p.tiles[i - slots].done_us)

    def test_invalid_partition(self):
        for n, slots in ((0, 1), (3, 2), (4, 0)):
            with self.assertRaises(ValueError):
                lab.pipeline(n, slots)


class ExpertTests(unittest.TestCase):
    def test_dispatch_dedup_does_not_merge_outputs(self):
        raw = lab.moe(dedup=False, partial_sum=False)
        dispatch_only = lab.moe(partial_sum=False)
        both = lab.moe()
        self.assertEqual((raw.dispatch_B, raw.combine_B), (60_000_000, 120_000_000))
        self.assertEqual((dispatch_only.dispatch_B, dispatch_only.combine_B), (44_000_000, 120_000_000))
        self.assertEqual((both.dispatch_B, both.combine_B), (44_000_000, 88_000_000))
        self.assertEqual((raw.serial_us, both.serial_us), (3200, 2720))
        self.assertEqual(raw.outputs, both.outputs)
        self.assertEqual(both.outputs[0], 4)

    def test_same_peak_different_domain_load(self):
        good, bad = lab.moe((4, 5)), lab.moe((0, 1))
        self.assertEqual(good.gpu_rows, bad.gpu_rows)
        self.assertEqual(good.domain_rows, {"X": 6, "Y": 3})
        self.assertEqual(bad.domain_rows, {"X": 8, "Y": 5})
        self.assertEqual((good.serial_us, bad.serial_us), (2080, 2560))
        self.assertEqual(lab.moe(swap_ac=True).serial_us, 3080)

    def test_every_replica_choice_preserves_routing(self):
        raw = lab.moe(dedup=False, partial_sum=False)
        for mask in range(128):
            plan = lab.moe(i for i in range(7) if mask & (1 << i))
            self.assertEqual(sum(plan.gpu_rows.values()), 16)
            self.assertEqual(plan.outputs, raw.outputs)
            self.assertLessEqual(plan.dispatch_B, raw.dispatch_B)
        with self.assertRaises(ValueError):
            lab.moe((7,))


if __name__ == "__main__":
    unittest.main()
