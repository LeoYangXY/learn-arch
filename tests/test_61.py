"""在 learn-arch 根目录运行：python3 -m unittest discover -s tests -p 'test_61.py'"""

import importlib
import math
import unittest


lab = importlib.import_module("labs.61")


class PowerBudgetTest(unittest.TestCase):
    def test_bandwidth_and_heat_bind_different_designs(self):
        dense = lab.step_budget("D")
        reuse = lab.step_budget("R")
        self.assertEqual(dense.steady_ms, 6)
        self.assertAlmostEqual(dense.step_j, 2.864)
        self.assertAlmostEqual(reuse.free_ms, 160 / 36)
        self.assertAlmostEqual(reuse.free_w, 580.8)
        self.assertAlmostEqual(reuse.steady_ms, 2048 / 380)
        self.assertAlmostEqual(reuse.junction_c, 85)
        self.assertAlmostEqual(reuse.step_j, reuse.steady_w * reuse.steady_ms / 1000)

    def test_frequency_alone_can_increase_energy(self):
        fast = lab.step_budget("R")
        slow = lab.step_budget("R", ghz=1.6)
        dvfs = lab.step_budget("R", ghz=1.6, volts=.72)
        self.assertGreater(slow.step_j, fast.step_j)
        self.assertLess(dvfs.step_j, fast.step_j)
        self.assertAlmostEqual(dvfs.steady_w, 433.92)
        self.assertLess(dvfs.steady_ms, 5.6)
        self.assertGreater(lab.step_budget("R", ghz=1.6, volts=.72, inlet_c=42).steady_ms, 5.6)

    def test_reuse_failure_and_thermal_lag(self):
        self.assertAlmostEqual(lab.step_budget("R", saved_gb=0).step_j, 2.928)
        self.assertLess(lab.temperature_c(580.8, 6), 85)
        self.assertGreater(lab.temperature_c(580.8, 7), 85)
        self.assertAlmostEqual(lab.temperature_c(580.8, 100), 93.08)
        with self.assertRaises(ValueError):
            lab.step_budget("D", inlet_c=73)


class PackageTest(unittest.TestCase):
    def test_geometry_and_known_good_dies(self):
        mono, quad = lab.package_cost("M"), lab.package_cost("Q")
        self.assertEqual((mono.gross, quad.gross), (94, 366))
        self.assertAlmostEqual(quad.die_set_u, 4 * 18_000 * 1.169**2 / 366)
        self.assertAlmostEqual(quad.good_u * .94, quad.die_set_u + 580)
        self.assertEqual(lab.package_cost("M", density_per_cm2=0).die_yield, 1)

    def test_power_limits_ports_and_cost_ranking_flips(self):
        mono, quad = lab.package_cost("M"), lab.package_cost("Q")
        self.assertEqual((mono.port_limit, quad.port_limit), (7, 4))
        self.assertEqual((mono.board_w, quad.board_w), (600, 640))
        self.assertLess(quad.build_u, mono.build_u)
        self.assertGreater(quad.tco_u, mono.tco_u)
        self.assertAlmostEqual((quad.tco_u - mono.tco_u) - (quad.build_u - mono.build_u), 96)

    def test_assembly_break_even(self):
        mono = lab.package_cost("M")
        threshold = lab.package_cost("Q").attempt_u / mono.good_u
        self.assertAlmostEqual(lab.package_cost("Q", assembly_yield=threshold).good_u, mono.good_u)
        self.assertGreater(lab.package_cost("Q", assembly_yield=.84).good_u, mono.good_u)
        with self.assertRaises(ValueError):
            lab.package_cost("Q", assembly_yield=0)


class RecoveryTest(unittest.TestCase):
    def test_series_and_no_failure(self):
        self.assertEqual(lab.job_mttf_h(1), 2000)
        self.assertEqual(lab.job_mttf_h(100), 20)
        for ratio in lab.checkpoint_overhead(120, up_s=math.inf):
            self.assertAlmostEqual(ratio, .25)

    def test_failure_in_save_also_restarts(self):
        # 工作 1 s，提交 1 s；连续两次抛到正面的期望是 6 次，净工作只有 1 s。
        _, extra = lab.checkpoint_overhead(1, save_s=1, repair_s=0, up_s=2)
        self.assertEqual(extra, 5)
        with self.assertRaises(ValueError):
            lab.checkpoint_overhead(10, up_s=1)

    def test_interval_search_and_approximation_limit(self):
        grid = {t: lab.checkpoint_overhead(t * 60) for t in range(1, 121)}
        self.assertEqual(min(grid, key=lambda t: grid[t][0]), 35)
        self.assertEqual(min(grid, key=lambda t: grid[t][1]), 34)
        self.assertAlmostEqual(grid[34][1], .04230833)
        approx, exact = lab.checkpoint_overhead(3600, up_s=3600)
        self.assertLess(approx, 1)
        self.assertGreater(exact, 1)


class SimulationTest(unittest.TestCase):
    def test_nonpreemptive_and_exact_tie(self):
        line, end = lab.port_schedule(lab.example_trace())
        self.assertEqual(line, [("B1", 0, 6000), ("A", 6000, 8000)])
        self.assertEqual(end, 14_000)
        line, end = lab.port_schedule(lab.example_trace(3))
        self.assertEqual(line[1], ("A", 2000, 4000))
        self.assertEqual(end, 10_000)
        self.assertEqual(sum(stop - start for _, start, stop in line), 8000)

    def test_one_microsecond_changes_ranking(self):
        for ready, expected in ((2200, 10_400), (2201, 12_600), (2300, 12_600)):
            _, end = lab.port_schedule(lab.example_trace(3, ready), startup_us=200)
            self.assertEqual(end, expected)
        _, upgraded = lab.port_schedule(lab.example_trace(1, 2300), rate_gb_s=200, startup_us=200)
        self.assertEqual(upgraded, 10_400)

    def test_idle_gap_rounding_and_final_barrier(self):
        trace = [lab.Transfer("late", 1000, 1), lab.Transfer("early", 0, 1, tail_us=20)]
        line, end = lab.port_schedule(trace, rate_gb_s=3)
        self.assertEqual(line, [("early", 0, 334), ("late", 1000, 1334)])
        self.assertEqual(end, 1334)
        self.assertEqual(lab.port_schedule([]), ([], 0))
        with self.assertRaises(ValueError):
            lab.port_schedule(trace, rate_gb_s=0)

    def test_cycle_model_against_closed_form(self):
        # 每 8 拍最多发一组；最后一组发完即可，不再等待最后一次信用返回。
        for credits in (1, 4, 7, 8, 12):
            width = min(credits, 8)
            for n in range(1, 41):
                groups, offset = divmod(n - 1, width)
                self.assertEqual(lab.issue_cycles(n, credits), groups * 8 + offset + 1)
        self.assertEqual(lab.issue_cycles(0, 4), 0)
        with self.assertRaises(ValueError):
            lab.issue_cycles(1, 0)


if __name__ == "__main__":
    unittest.main()
