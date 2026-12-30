"""Failure injection for the capture controller. No driver or GPUs needed."""

import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import capture, model, striping
from .records import health, rows


class FakeBoard:
    def __init__(self, failure=None):
        self.failure = failure
        self.error_reads = self.data_reads = 0

    def check(self, allowed=()):
        pass

    def status(self):
        return []

    def topology(self):
        return {"gpu": "test"}

    def errors(self):
        self.error_reads += 1
        counters = {i: {k: [0] * 18 for k in ("crc", "recovery", "replay")} for i in range(8)}
        if self.failure == "crc" and self.error_reads == 2:
            counters[3]["crc"][14] = 1
        return counters

    def counters(self):
        self.data_reads += 1
        traffic = {i: {"tx": [0], "rx": [0]} for i in range(8)}
        if self.failure == "idle" and self.data_reads == 2:
            traffic[0]["tx"][0] = 1
        return traffic


class StagePublication(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def acquire(self, watch, args):
        with capture.records(args.out, "pages") as write:
            write({"probe": 1})
        self.assertFalse((self.out / "pages.jsonl.gz").exists())
        with capture.records(args.out, "gather") as write:
            if watch.board.failure == "interrupted":
                raise RuntimeError("lost device")
            write({"us": [1.0]})

    def run_stage(self, failure=None):
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["capture", str(self.out), "--stage", "stripe"]),
            patch.object(capture, "Board", return_value=FakeBoard(failure)),
            patch.object(capture, "version", return_value="test"),
            patch.object(striping, "acquire", self.acquire),
            redirect_stderr(output),
            redirect_stdout(output),
        ):
            if failure:
                with self.assertRaises(SystemExit) as error:
                    capture.main()
                self.assertEqual(error.exception.code, 2)
            else:
                capture.main()
        return output.getvalue()

    def test_failed_stage_is_retryable_without_touching_previous_results(self):
        existing = self.out / "train.jsonl.gz"
        existing.write_bytes(b"other stage")
        for failure, message in (
            ("interrupted", "lost device"),
            ("crc", "NVLink errors"),
            ("idle", "idle Data traffic"),
        ):
            self.assertIn(message, self.run_stage(failure))
            self.assertEqual(list(self.out.iterdir()), [existing])
        self.run_stage()
        self.assertTrue(health(self.out, "stripe")["verified"])
        self.assertEqual(list(rows(self.out, "pages")), [{"probe": 1}])
        self.assertEqual(list(rows(self.out, "gather")), [{"us": [1.0]}])
        self.assertEqual(existing.read_bytes(), b"other stage")
        self.assertIn("refusing to overwrite", self.run_stage("duplicate"))

    def test_manifest_last_and_rollback_on_publish_error(self):
        capture.save(self.out / "topology.json", FakeBoard().topology())
        linked = []
        original = Path.hardlink_to

        def fail_last(path, source):
            linked.append(path.name)
            if path.name == "stripe-run.json":
                raise OSError("simulated failure")
            original(path, source)

        with patch.object(Path, "hardlink_to", fail_last):
            self.assertIn("simulated failure", self.run_stage("publish"))
        self.assertEqual(linked, ["pages.jsonl.gz", "gather.jsonl.gz", "stripe-run.json"])
        self.assertEqual(list(self.out.iterdir()), [self.out / "topology.json"])
        self.run_stage()
        self.assertTrue(health(self.out, "stripe")["verified"])

    def test_new_forecast_uses_bounded_clock(self):
        def fake_traffic(_transport, _watch, args):
            with capture.records(args.out, "test") as write:
                write({"us": [[1.0]]})

        with (
            patch.object(
                sys,
                "argv",
                ["capture", str(self.out), "--stage", "test", "--profile", str(model.PROFILE)],
            ),
            patch.object(capture, "Board", return_value=FakeBoard()),
            patch.object(capture, "Transport"),
            patch.object(capture, "traffic", fake_traffic),
            patch.object(capture, "version", return_value="test"),
            patch.object(model, "forecasts", return_value=({}, "test-signature")),
            redirect_stdout(io.StringIO()),
        ):
            capture.Transport.return_value.info = []
            capture.main()
        forecast = health(self.out, "test")["forecast"]
        self.assertEqual(forecast["clock_revision"], model.CLOCK_REVISION)
        self.assertEqual(forecast["predictions_sha256"], "test-signature")
