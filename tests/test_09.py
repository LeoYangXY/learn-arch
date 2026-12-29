"""从仓库根执行：python3 -m unittest discover -s tests -p 'test_09.py'"""

import importlib
import unittest


lab = importlib.import_module("labs.09")


class PipelineTests(unittest.TestCase):
    def test_load_use_and_drain(self):
        five = lab.pipeline(5, 0, blocks=1)
        six = lab.pipeline(6, 0, blocks=1)
        self.assertEqual(five.ex_cycles, (3, 5, 6, 7))
        self.assertEqual(six.ex_cycles, (3, 6, 7, 8))
        self.assertEqual((five.total_cycles, six.total_cycles), (9, 11))
        self.assertEqual((five.stalls_cycles, six.stalls_cycles), (1, 2))

    def test_timing_reversal_after_scheduling(self):
        for gap, expected in enumerate(((45920, 47280), (36960, 39600), (36960, 31920))):
            with self.subTest(gap=gap):
                self.assertEqual(tuple(lab.pipeline(d, gap).elapsed_ps for d in (5, 6)), expected)
        self.assertEqual(lab.pipeline(5, 0).cpi, 164 / 128)

    def test_no_bypass_includes_cross_block_cursor(self):
        run = lab.pipeline(5, 0, blocks=2, bypass=False)
        self.assertEqual(run.ex_cycles, (3, 6, 7, 8, 10, 13, 14, 15))


class SchedulingTests(unittest.TestCase):
    def test_raw_war_waw(self):
        slots = lab.schedule(rename=False)
        self.assertEqual(
            [(s.admit_cycle, s.read_cycle, s.write_cycle) for s in slots],
            [(1, 2, 8), (2, 9, 11), (3, 4, 10), (9, 10, 12), (10, 13, 15)],
        )

    def test_rename_preserves_the_two_read_versions(self):
        slots = lab.schedule(rename=True)
        self.assertEqual(slots[1].producers, (0, None))  # A 读 L 和旧 x7
        self.assertEqual(slots[4].producers, (3, 2))     # D 读 C 和 B
        self.assertEqual(
            [(s.admit_cycle, s.read_cycle, s.write_cycle) for s in slots],
            [(1, 2, 8), (2, 9, 11), (3, 4, 6), (4, 5, 7), (5, 8, 10)],
        )

    def test_read_modify_write_captures_old_tag(self):
        inc = lab.Op("inc", "r", ("r",))
        first, second = lab.schedule((inc, inc), rename=True)
        self.assertEqual((first.producers, second.producers), ((None,), (0,)))
        self.assertEqual(second.read_cycle, first.write_cycle + 1)

    def test_single_result_bus_breaks_tie_in_age_order(self):
        ops = (lab.Op("slow", "r", (), 2), lab.Op("fast", "s", ()))
        self.assertEqual([s.write_cycle for s in lab.schedule(ops, rename=True)], [5, 6])

    def test_rob_backpressure_and_ordered_commit(self):
        for size, last in enumerate((29, 20, 17, 15, 15), start=1):
            slots = lab.schedule(rename=True, rob_entries=size)
            commits = [s.commit_cycle for s in slots]
            self.assertEqual(commits[-1], last)
            self.assertEqual(commits, sorted(set(commits)))
            for i, s in enumerate(slots):
                self.assertGreater(s.commit_cycle, s.write_cycle)
                if i >= size:
                    self.assertGreater(s.admit_cycle, commits[i - size])
        self.assertEqual(commits, [9, 12, 13, 14, 15])


class MemoryTests(unittest.TestCase):
    def test_early_value_is_not_validation(self):
        stores = (lab.Store(120, 77, 6, 8),)
        reads, checked = lab.load_word(stores, 212, 9, speculate=True)
        self.assertEqual(reads, [lab.Attempt(2, None, 9)])
        self.assertEqual(checked, 6)
        reads, _ = lab.load_word(stores, 212, 9, speculate=False)
        self.assertEqual(reads, [lab.Attempt(6, None, 9)])

    def test_alias_requires_replay_or_wait(self):
        stores = (lab.Store(120, 77, 6, 8),)
        reads, checked = lab.load_word(stores, 120, 9, speculate=True)
        self.assertEqual(reads, [lab.Attempt(2, None, 9), lab.Attempt(9, 0, 77)])
        self.assertEqual(checked, 9)
        reads, checked = lab.load_word(stores, 120, 9, speculate=False)
        self.assertEqual((reads, checked), ([lab.Attempt(8, 0, 77)], 8))

    def test_newest_matching_store_even_if_data_late(self):
        stores = (lab.Store(120, 31, 1, 1), lab.Store(120, 42, 2, 7))
        reads, _ = lab.load_word(stores, 120, 9, speculate=True)
        self.assertEqual(reads, [lab.Attempt(7, 1, 42)])
        masked = (lab.Store(120, 31, 12, 12), stores[1])
        self.assertEqual(lab.load_word(masked, 120, 9, speculate=False), (reads, 7))

    def test_second_alias_can_invalidate_a_forwarded_value(self):
        stores = (lab.Store(120, 1, 4, 1), lab.Store(120, 2, 9, 1))
        reads, checked = lab.load_word(stores, 120, 0, speculate=True, restart_cycles=2)
        self.assertEqual([(a.cycle, a.value) for a in reads], [(2, 0), (6, 1), (11, 2)])
        self.assertEqual(checked, 11)


class PredictionTests(unittest.TestCase):
    def test_counter_saturates_and_predicts_before_update(self):
        self.assertEqual(lab.predict("TTTNNNN"), ("TTTTTNN", (2, 3, 3, 3, 2, 1, 0, 0)))
        self.assertEqual(lab.predict("NT" * 4)[0], "TN" * 4)

    def test_direction_errors_drive_transfer_cost(self):
        trace = "TTTN" * 4
        for bits, errors, cost in ((1, 7, (138, 1472)), (2, 4, (120, 1280))):
            guesses, _ = lab.predict(trace, bits)
            self.assertEqual(sum(g != a for g, a in zip(guesses, trace)), errors)
            self.assertEqual(lab.prefetch(trace, guesses), cost)
        self.assertEqual(lab.prefetch(trace, None), (160, 1024))

    def test_decision_can_be_slower_than_the_read(self):
        self.assertEqual(lab.prefetch("TN", "TT", decision_cycles=8), (22, 192))

    def test_reject_out_of_model_inputs(self):
        with self.assertRaises(ValueError):
            lab.pipeline(5, 3)
        with self.assertRaises(ValueError):
            lab.schedule(rename=True, rob_entries=0)
        with self.assertRaises(ValueError):
            lab.load_word((), 121, 0, speculate=False)
        with self.assertRaises(ValueError):
            lab.predict("TX")
        with self.assertRaises(ValueError):
            lab.prefetch("TT", "T")


if __name__ == "__main__":
    unittest.main()
