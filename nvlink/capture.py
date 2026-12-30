"""Collect controller inputs and per-trial measurements on a quiescent H20 node."""

import argparse
import csv
import gzip
import io
import json
import random
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from .board import BUILD, COUNTERS, LINKS, Board, Transport, delta
from .records import check_counters, health
from .workloads import MODES, PAIRS, M, accesses, batch, bulk_cases, flow, tags

TRAFFIC = ("train", "test", "stress", "schedule", "pressure")
OUTPUTS = {
    **{s: (s + ".jsonl.gz",) for s in (*TRAFFIC, "switches", "routes")},
    **{s: (s + ".csv", s + "-counters.json") for s in ("async_copy", "hotspot")},
    "aux": ("latency.csv", "multicast.csv", "multicast-counters.json"),
    "micro": ("access.jsonl.gz", "tags.jsonl.gz"),
    "stripe": ("pages.jsonl.gz", "gather.jsonl.gz"),
    "collision": ("sectors.jsonl.gz", "collision.jsonl.gz"),
    "address": ("colors.jsonl.gz", "address_routes.jsonl.gz"),
    "replay": ("replay_anchors.jsonl.gz", "replay.jsonl.gz"),
    "window": ("window-forecast.json", "window-labels.json", "window.jsonl.gz"),
}
OUTPUTS["quick"] = ("quick.jsonl.gz", *OUTPUTS["aux"], *OUTPUTS["routes"], *OUTPUTS["micro"])


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


@contextmanager
def staged_run(out, stage):
    """Publish a complete stage, with its verified manifest as the last file."""
    out.mkdir(exist_ok=True, parents=True)
    marker = stage + "-run.json"
    names = [*OUTPUTS[stage], marker]
    if (stage == "quick" and any(out.iterdir())) or (out / "quick-run.json").exists():
        raise FileExistsError("quick and calibrated runs require separate directories")
    for name in names:
        if (out / name).exists():
            raise FileExistsError(f"refusing to overwrite {out / name}")
    with TemporaryDirectory(dir=out, prefix=f".{stage}-") as work:
        tmp = Path(work)
        if stage == "collision":
            health(out, "switches")
            (tmp / "switches.jsonl.gz").hardlink_to(out / "switches.jsonl.gz")
        yield tmp
        health(tmp, stage)
        if (out / "topology.json").exists():
            if json.loads((out / "topology.json").read_text()) != json.loads(
                (tmp / "topology.json").read_text()
            ):
                raise ValueError("device topology changed during acquisition")
        else:
            names.insert(0, "topology.json")
        if any(not (tmp / name).stat().st_size for name in names):
            raise ValueError(f"{stage}: empty capture output")
        # Hard links publish fully closed files on the same filesystem and
        # fail atomically on name collisions. Roll back only our own links.
        published = []
        try:
            for name in names:
                (out / name).hardlink_to(tmp / name)
                published.append(name)
        except BaseException:
            for name in reversed(published):
                target = out / name
                if target.exists() and target.samefile(tmp / name):
                    target.unlink()
            raise


@contextmanager
def records(out, name):
    target = out / (name + ".jsonl.gz")
    if target.exists():
        raise FileExistsError(target)
    temporary = out / (name + ".partial")
    with gzip.open(temporary, "wt", compresslevel=6) as f:

        def emit(row):
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

        yield emit
    temporary.rename(target)


class Watch:
    def __init__(self, board):
        self.board = board
        self.log = []
        self.last = 0
        self.started = time.monotonic()

    def poll(self, where, allowed=(), force=False):
        now = time.monotonic()
        if force or now - self.last >= 2:
            self.board.check(allowed)
            self.log.append(
                {"wall_s": round(now - self.started, 3), "case": where, "cards": self.board.status()}
            )
            self.last = now

    def child(self, command, timeout=150):
        self.poll(command[0].name, force=True)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        start = time.monotonic()
        try:
            while True:
                try:
                    out, log = process.communicate(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    self.poll(command[0].name, [process.pid])
                    if time.monotonic() - start > timeout:
                        raise RuntimeError(f"{command[0]} exceeded {timeout}s watchdog")
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
        if process.returncode == 77 and command[0].name == "multicast":
            return None, log
        if process.returncode != 0:
            raise RuntimeError(log)
        return out, log


def warm(t):
    t.prepare([flow(i, (i + 1) % 8, 32 * M, "sm_push") for i in range(8)])
    for _ in range(12):
        t.run(8)
    t.verify()


def traffic(t, watch, args):
    cases = list(bulk_cases(args.stage))
    rng = random.Random(args.seed)
    rng.shuffle(cases)
    warm(t)
    with records(args.out, args.stage) as write:
        # An empty GPU event pair quantifies the floor, but it is NOT blindly subtracted.
        for i, case in enumerate([batch("empty", [flow(0, 1, 0)])] + cases):
            watch.poll(i)
            flows, count, ordered = case["flows"], case["count"], case.get("ordered", False)
            t.prepare(flows)
            for _ in range(3):
                t.run(min(count, 8), ordered)
            timings, wall = [], []
            for _ in range(args.trials):
                t.prepare(flows)  # fresh pattern, clear destination; outside both timers
                times, host = t.run(count, ordered)
                t.verify()  # all output words, after every batch
                timings.append(times)
                wall.append(host)
            write(dict(case, seq=i, us=timings, wall_us=wall))
            if i % 250 == 0:
                print(f"{args.stage} {i}/{len(cases)}", flush=True)


def routing(t, watch, args):
    quick = args.stage == "quick"
    with records(args.out, "routes") as write:
        for mode in MODES:
            for a, b in PAIRS[:1] if quick else PAIRS:
                watch.poll(f"{mode}:{a}>{b}")
                t.prepare([flow(a, b, 64 * M, mode)])
                t.run(2)
                first = t.board.counters([a, b], links=range(LINKS))
                t.prepare([flow(a, b, 64 * M, mode)])
                times, _ = t.run(4)
                t.verify()
                last = t.board.counters([a, b], links=range(LINKS))
                write(
                    {
                        "src": a,
                        "dst": b,
                        "mode": mode,
                        "bytes": 64 * M,
                        "count": 4,
                        "us": times[0],
                        "kib": delta(first, last),
                    }
                )
                if b == 7:
                    print(f"{mode}: source {a} captured", flush=True)
            print(f"link counters: {mode}", flush=True)


def micro(t, watch, args):
    """Counters and timing are deliberately separate for the bulk route sweep."""
    cases = list(accesses(args.stage == "quick"))
    random.Random(args.seed).shuffle(cases)
    warm(t)
    with records(args.out, "access") as write:
        for i, (family, geometry) in enumerate(cases):
            watch.poll(f"access:{i}")
            config = dict({"offset_bytes": 0, "blocks": 312, "ilp": 4, "iterations": 1}, **geometry)
            for _ in range(3):
                t.access(**config)
            pair = [config["actor"], config["peer"]]
            first = t.board.counters(pair)
            times = [t.access(**config) for _ in range(args.trials)]
            last = t.board.counters(pair)
            write(dict(config, seq=i, family=family, us=times, kib=delta(first, last)))
    print(f"warp transactions: {len(cases)}", flush=True)


def mapping(t, watch, args):
    with records(args.out, "tags") as write:
        previous, before = None, None
        for n, (op, a, b, offset) in enumerate(tags(args.stage == "quick")):
            watch.poll(f"tag:{n}")
            name = "tx" if op == "store" else "rx"

            def snap(a=a, name=name):
                return t.board.counters([a], {name: COUNTERS[name]}, range(LINKS))

            if previous != (a, b, op):
                before = snap()
                previous = a, b, op
            # One warp, one 32 B sector, 8192 issued accesses to exactly that address.
            us = t.access(op, a, b, 1, 8, 1, 32, offset, 1, 1, 8192)
            after = snap()
            write(
                {
                    "seq": n,
                    "actor": a,
                    "peer": b,
                    "op": op,
                    "offset": offset,
                    "iterations": 8192,
                    "us": us,
                    "kib": delta(before, after)[a][name],
                }
            )
            before = after
    print("per-address mapping done", flush=True)


def auxiliary(watch, args):
    quick = args.stage == "quick"
    common = ["--trials", str(args.trials)] + (["--quick"] if quick else [])
    rows, _ = watch.child([BUILD / "latency", *common])
    with (args.out / "latency.csv").open("x") as f:
        f.write(rows)
    print(f"dependent operations: {len(rows.splitlines()) - 1}", flush=True)
    # Separate runs prevent classifying NVLS data by a CUDA event on a different GPU.
    # The extra counts include setup, warmup and teardown (not only the timed launches).
    log, output = [], []
    for group in [2] if quick else [2, 4, 8]:
        for kind in ["multicast_store", "ld_reduce_add"]:
            first = watch.board.counters(range(8))
            result, messages = watch.child(
                [BUILD / "multicast", *common, "--only-group", str(group), "--only-kind", kind]
            )
            last = watch.board.counters(range(8))
            if result is None:
                raise RuntimeError(f"incomplete NVLS sweep: group={group} {kind}: {messages.strip()}")
            samples = list(csv.DictReader(io.StringIO(result)))
            units = sum(int(row["bytes"]) for row in samples if int(row["trial"]) == 0)
            log.append(
                {
                    "group": group,
                    "kind": kind,
                    "kib": delta(first, last),
                    "input_bytes": units * (args.trials + (2 if quick else 5)),
                    "markers": messages.splitlines(),
                }
            )
            output.extend(samples)
    if output:
        with (args.out / "multicast.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(output)
    save(args.out / "multicast-counters.json", log)
    print(f"NVLS: {len(output)}", flush=True)


def extension(watch, args):
    name = args.stage
    before = watch.board.counters()
    data, log = watch.child([BUILD / name, "--trials", str(args.trials)], timeout=240)
    after = watch.board.counters()
    with (args.out / (name + ".csv")).open("x") as f:
        f.write(data)
    samples = list(csv.DictReader(io.StringIO(data)))
    save(
        args.out / (name + "-counters.json"), {"kib": delta(before, after), "markers": log.splitlines()}
    )
    print(f"{name}: {len(samples)} trials", flush=True)


def collect(args, root):
    """Write only into the private stage directory; root holds published inputs."""
    forecast = None
    if args.stage == "window":
        from .cycle import window

        forecast, planned = window.freeze(args)
    if args.stage in ("test", "stress"):
        from .model import CLOCK_REVISION, digest, forecasts, load

        path = args.profile
        results, signature = forecasts(load(path), args.stage)
        forecast = {
            "clock_revision": CLOCK_REVISION,
            "predictions_sha256": signature,
            "profile_sha256": digest(path),
            "cases": len(results),
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
        }
        print(f"forecast: {len(results)} cases, {signature}", flush=True)
    board = Board()
    watch = Watch(board)
    watch.poll("start", force=True)
    start = datetime.now(timezone.utc).isoformat()
    topology = board.topology()
    if args.stage == "window":
        from .model import load

        if topology["devices"] != load(args.profile)["fabric"]["layout"]["devices"]:
            raise RuntimeError("window profile and local GPU wiring do not match")
    path = root / "topology.json"
    if path.exists() and json.loads(path.read_text()) != topology:
        raise RuntimeError("topology changed; collect to a fresh directory")
    save(args.out / "topology.json", topology)
    errors = board.errors()
    first = board.counters()
    idle = delta(first, board.counters())
    devices = None
    if args.stage in ("aux", "quick"):
        auxiliary(watch, args)
    if args.stage == "window":
        window.acquire(watch, args, planned)
    elif args.stage in ("async_copy", "hotspot"):
        extension(watch, args)
    elif args.stage in ("stripe", "switches"):
        from .striping import acquire, scan_pairs

        (acquire if args.stage == "stripe" else scan_pairs)(watch, args)
    elif args.stage != "aux":
        board.check()
        t = Transport(board)
        devices = t.info
        try:
            if args.stage == "replay":
                from .replay import acquire

                forecast = acquire(t, watch, args)
            elif args.stage == "address":
                from .addressing import acquire

                acquire(t, watch, args)
            elif args.stage == "collision":
                from .collision import acquire

                acquire(t, watch, args)
            if args.stage in (*TRAFFIC, "quick"):
                traffic(t, watch, args)
            if args.stage in ("routes", "quick"):
                routing(t, watch, args)
            if args.stage in ("micro", "quick"):
                micro(t, watch, args)
                mapping(t, watch, args)
        finally:
            t.close()
    watch.poll("end", force=True)
    changes = delta(errors, board.errors())
    check_counters(args.stage, changes, idle)
    save(
        args.out / (args.stage + "-run.json"),
        {
            "start_utc": start,
            "seconds": round(time.monotonic() - watch.started, 3),
            "trials": args.trials,
            "seed": args.seed,
            "devices": devices,
            "stage": args.stage,
            "nvml_py": version("nvidia-ml-py"),
            "idle_kib": idle,
            "error_delta": changes,
            "samples": watch.log,
            "forecast": forecast,
            "verified": True,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new or incomplete collection directory")
    parser.add_argument("--stage", choices=tuple(OUTPUTS), default="quick")
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--seed", type=int, default=4820)
    parser.add_argument(
        "--window-fit",
        type=Path,
        help="window only: freeze a second experiment using a previous window run",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        help="frozen profile for test/stress/replay/window (default OUT/profile.json)",
    )
    args = parser.parse_args()
    if args.window_fit and args.stage != "window":
        parser.error("--window-fit is only for the window stage")
    if not 3 <= args.trials <= 31:
        parser.error("use 3..31 trials")
    root = args.out
    args.profile = args.profile or root / "profile.json"
    if args.stage in ("test", "stress", "replay", "window") and not args.profile.is_file():
        parser.error("fit a profile before capturing held-out measurements")
    try:
        with staged_run(root, args.stage) as work:
            args.out = work
            collect(args, root)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"{args.stage}: data checked; hardware error increments = 0", flush=True)


if __name__ == "__main__":
    main()
