"""Closed-loop chain experiment. Commit predictions before opening a CUDA context."""

import ctypes as ct
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from random import Random
from statistics import median

from ..addressing import SEEDS, Page
from ..records import health, read_json, rows
from ..striping import CHUNKS, decode
from . import simulate
from .configuration import BASE, _service, path_ticks, reference_tick

DESIGNS = ("base", "small_tags", "moved_delay")
CONFIRM = ("base", "uniform", "cohorts", "cohorts_moved")


def cases():
    # Fixed geometry, independent of the allocation and measured durations.
    for reader, memory in ((0, 1), (4, 7)):
        for width in (128, 256):
            for links in (1, 4, 18):
                if reader == 4:
                    windows = [1, 64, 128, 256]
                elif links == 1:
                    windows = [1, 4, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 256, 384, 512]
                else:
                    windows = [1, 32, 64, 128, 192, 256, 384, 512, 768, 1024]
                for warps in windows:
                    yield {
                        "reader": reader,
                        "memory": memory,
                        "width": width,
                        "links": links,
                        "warps": warps,
                        "steps": 288 if warps == 1 else 144,
                    }


def confirmation():
    # Different allocations, directions and concurrency. Low-load counterfactual:
    # change only the memory GPU for the same reader and look at its SM IDs.
    for reader in range(8):
        for distance in (1, 4):
            for width in (128, 256):
                for warps in (1, 78, 312):
                    yield {
                        "reader": reader,
                        "memory": (reader + distance) % 8,
                        "width": width,
                        "links": 18,
                        "warps": warps,
                        "steps": 288 if warps == 1 else 144,
                    }
        if reader in (2, 5):
            for width in (128, 256):
                for links in (1, 2, 6, 18):
                    for warps in (96, 176, 384, 960):
                        yield {
                            "reader": reader,
                            "memory": (reader + 4) % 8,
                            "width": width,
                            "links": links,
                            "warps": warps,
                            "steps": 144,
                        }


def fit_return(p, folder):
    """Four training geometries only. No SM IDs or measurements from confirmation."""
    health(folder, "window")
    tick = reference_tick(p)
    result = {}
    for width in (128, 256):
        samples = []
        for r in rows(folder, "window"):
            c = r["case"]
            if c["links"] != 18 or c["warps"] != 128 or c["width"] != width:
                continue
            for trial in r["trials"]:
                samples.extend(
                    (end - start) / c["steps"]
                    for start, end in zip(trial["start_ns"], trial["end_ns"], strict=True)
                )
        lo, hi = min(samples), max(samples)
        for _ in range(10):
            split = (lo + hi) / 2
            lo = median(x for x in samples if x <= split)
            hi = median(x for x in samples if x > split)
        # No-contention read: two head paths and one or two 9-flit data packets.
        other = 2 * path_ticks(BASE) + BASE["retire_cycles"] + 9 * (width // 128) - 1
        result[str(width)] = {
            "fast_ns": lo,
            "slow_ns": hi,
            "service": round(lo / tick) - other,
            "return_extra": round((hi - lo) / tick),
            "samples": len(samples),
        }
    return result


def columns(n):
    return {1: [0], 2: [0, 8], 4: [0, 2, 6, 8], 6: [0, 2, 6, 8, 12, 14], 18: list(range(18))}[n]


def query(p, case, design="base", labels=None, fit=None):
    """The memory-facing delay is an unobserved residual, not an HBM timing."""
    reader, memory = case["reader"], case["memory"]
    f = {
        "op": "read",
        "src": memory,
        "dst": reader,
        "chains": case["warps"],
        "steps": case["steps"],
        "txn_bytes": case["width"],
        "window": 4096,
    }
    if labels is None:
        f["tx_links"] = [p["fabric"]["layout"]["ports"][memory][j] for j in columns(case["links"])]
    else:
        f["indices"] = labels["order"][str(case["links"])]
        f["anchors"] = decode(labels["rx"], len(SEEDS))
    conf = {}
    if design == "small_tags":
        conf["tags"] = 192
    elif design == "moved_delay":
        # Four more cycles on a round trip, four fewer in the endpoint.
        conf["crossbar_cycles"] = 3
        f["service_cycles"] = _service(p, reader, "read", "hot") - 4
    elif design in CONFIRM[1:]:
        pair = fit[str(case["width"])]
        f["service_cycles"] = pair["service"]
        if design == "uniform":
            f["service_cycles"] += round(pair["return_extra"] / 2)
        else:
            # A predictable 50/50 mixture, not access to CTA placement.
            delays = [0, pair["return_extra"]]
            if reader in p["primitives"]["slow_remote_actors"]:
                delays.reverse()
            f["return_extra"] = delays[: case["warps"]]
            if design == "cohorts_moved":
                conf["crossbar_cycles"] = 3
                f["service_cycles"] -= 4
    elif design != "base":
        raise ValueError(f"unknown experiment {design}")
    # The physical runs were forecast with the original target traversal.
    return {"kind": "cycle", "preset": "initial", "config": conf, "flows": [f]}


def _forecast(p, case, labels=None, fit=None):
    stats = {}
    for design in CONFIRM if fit else DESIGNS:
        r = simulate(p, query(p, case, design, labels, fit))
        stats[design] = {
            "cycles": r["cycles"],
            "us": round(r["us"], 8),
            "flits": r["flits"],
            "tx": {str(x["link"]): x["tx_data_bytes"] for x in r["ports"] if x["tx_data_bytes"]},
            "rx": {str(x["link"]): x["rx_data_bytes"] for x in r["ports"] if x["rx_data_bytes"]},
            "peak_tags": r["gpus"][case["reader"]]["peak_tags"],
        }
    return {"case": case, "pred": stats}


def _signature(predictions):
    return hashlib.sha256(
        json.dumps(predictions, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def freeze(args):
    from ..model import digest, load

    p = load(args.profile)
    fit = fit_return(p, args.window_fit) if args.window_fit else None
    with ThreadPoolExecutor(max_workers=6) as pool:
        predicted = list(
            pool.map(lambda shape: _forecast(p, shape, fit=fit), confirmation() if fit else cases())
        )
    result = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "cases": len(predicted),
        "predictions_sha256": _signature(predicted),
        "profile_sha256": digest(args.profile),
    }
    if fit:
        result.update(cohort_fit=fit, training_sha256=digest(args.window_fit / "window.jsonl.gz"))
    print(f"window forecast: {result}", flush=True)
    return result, predicted


class Probe:
    def __init__(self):
        from ..board import BUILD

        self.lib = ct.CDLL(str(BUILD / "window.so"))
        u64 = ct.POINTER(ct.c_ulonglong)
        for name, types in {
            "open": [ct.c_int, ct.c_int],
            "close": [],
            "label": [],
            "plan": [ct.POINTER(ct.c_uint), ct.c_int, ct.c_int, ct.c_int, ct.c_int],
            "run": [ct.POINTER(ct.c_float), u64, u64],
            "sms": [ct.POINTER(ct.c_uint), ct.c_int],
        }.items():
            op = getattr(self.lib, "window_" + name)
            op.restype = ct.c_char_p
            op.argtypes = types

    def call(self, op, *args):
        message = getattr(self.lib, "window_" + op)(*args)
        if message:
            raise RuntimeError(message.decode())

    def run(self, n):
        first, last = (ct.c_ulonglong * n)(), (ct.c_ulonglong * n)()
        event = ct.c_float()
        self.call("run", ct.byref(event), first, last)
        sm = (ct.c_uint * n)()
        self.call("sms", sm, n)
        zero = min(first)
        if any(b <= a for a, b in zip(first, last)):
            raise ValueError("invalid dependent chain timing")
        return {
            "start_ns": [v - zero for v in first],
            "end_ns": [v - zero for v in last],
            "event_us": round(event.value, 5),
            "sm": list(sm),
        }


def _label(probe, watch, p, reader, rng):
    from ..board import delta

    probe.call("label")
    before = watch.board.counters([reader], {"rx": 139}, range(18))
    probe.call("label")
    after = watch.board.counters([reader], {"rx": 139}, range(18))
    values = delta(before, after)[reader]["rx"]
    page = Page.fit(decode(values, len(SEEDS)))
    mapping = p["fabric"]["layout"]["ports"][reader]
    pool = [[] for _ in range(18)]
    for i in range(CHUNKS):
        if i not in SEEDS:
            pool[page.link(i)].append(i)
    for group in pool:
        rng.shuffle(group)
    orders = {}
    for width in (1, 2, 4, 6, 18):
        lanes = [mapping[j] for j in columns(width)]
        orders[str(width)] = [pool[lanes[j % width]][j // width] for j in range(288)]
    return {"rx": values, "order": orders}


def acquire(watch, args, forecast):
    from ..board import delta
    from ..capture import records, save
    from ..model import load

    p = load(args.profile)
    probe = Probe()
    labels = {}
    rng = Random(args.seed + 207)
    save(args.out / "window-forecast.json", forecast)
    with records(args.out, "window") as emit:
        for reader, memory in dict.fromkeys(
            (f["case"]["reader"], f["case"]["memory"]) for f in forecast
        ):
            watch.poll(f"label:{reader}", force=True)
            probe.call("open", reader, memory)
            try:
                tag = _label(probe, watch, p, reader, rng)
                labels[f"{reader}:{memory}" if args.window_fit else str(reader)] = tag
                work = [
                    i
                    for i, r in enumerate(forecast)
                    if (r["case"]["reader"], r["case"]["memory"]) == (reader, memory)
                ]
                rng.shuffle(work)
                for index in work:
                    watch.poll(f"window:{index}")
                    q = forecast[index]["case"]
                    n = q["warps"]
                    order = tag["order"][str(q["links"])]
                    data = (ct.c_uint * len(order))(*order)
                    probe.call("plan", data, len(order), q["width"], n, q["steps"])
                    for _ in range(3):
                        probe.run(n)
                    before = watch.board.counters([reader, memory], {"tx": 138, "rx": 139}, range(18))
                    trials = [probe.run(n) for _ in range(args.trials)]
                    after = watch.board.counters([reader, memory], {"tx": 138, "rx": 139}, range(18))
                    emit({"index": index, "case": q, "trials": trials, "kib": delta(before, after)})
                print(f"GPU{reader} read GPU{memory}: {len(work)} chain geometries verified", flush=True)
            finally:
                probe.call("close")
    save(args.out / "window-labels.json", labels)


def validate(folder, p, profile_sha256, recompute=True):
    """Always verify frozen output, and optionally reconstruct from actual addresses."""
    meta = health(folder, "window")
    frozen = meta["forecast"]
    forecasts = read_json(folder, "window-forecast")
    labels = read_json(folder, "window-labels")
    fit = frozen.get("cohort_fit")
    shapes = list(confirmation() if fit else cases())
    if (
        frozen["profile_sha256"] != profile_sha256
        or frozen["frozen_utc"] >= meta["start_utc"]
        or frozen["cases"] != len(forecasts)
        or _signature(forecasts) != frozen["predictions_sha256"]
        or [f["case"] for f in forecasts] != shapes
    ):
        raise ValueError("window workload or forecast changed since hardware acquisition")
    if recompute:

        def run(shape):
            key = f"{shape['reader']}:{shape['memory']}" if fit else str(shape["reader"])
            return _forecast(p, shape, labels[key], fit)

        with ThreadPoolExecutor(max_workers=6) as pool:
            if list(pool.map(run, shapes)) != forecasts:
                raise ValueError("actual address replay differs from the pre-hardware forecast")
    measurements = sorted(rows(folder, "window"), key=lambda x: x["index"])
    answers = []
    for i, (r, f) in enumerate(zip(measurements, forecasts, strict=True)):
        q = r["case"]
        trials = r["trials"]
        if (
            r["index"] != i
            or q != f["case"]
            or len(trials) != meta["trials"]
            or any(len(t["start_ns"]) != q["warps"] or len(t["end_ns"]) != q["warps"] for t in trials)
        ):
            raise ValueError("incomplete or inconsistent window capture")
        times = [(max(t["end_ns"]) - min(t["start_ns"])) / 1000 for t in trials]
        elapsed = median(times)
        payload = q["width"] * q["warps"] * q["steps"]
        counters = []
        for g, kib in r["kib"].items():
            for side, values in kib.items():
                active = int(g) == (q["memory"] if side == "tx" else q["reader"])
                expected = f["pred"]["base"][side] if active else {}
                if len(values) != 18:
                    raise ValueError("missing NVLink counter")
                counters.extend(
                    abs(k * 1024 - expected.get(str(l), 0) * len(trials)) for l, k in enumerate(values)
                )
        answers.append(
            {
                "index": i,
                **q,
                "actual_us": elapsed,
                "event_us": median(t["event_us"] for t in trials),
                "launch_skew_ns": median(max(t["start_ns"]) for t in trials),
                "actual_gbps": payload / (1000 * elapsed),
                "trial_mad_pct": 100 * median(abs(t - elapsed) for t in times) / elapsed,
                "max_counter_error_bytes": max(counters),
                "nonmatching_counters": sum(x > 0 for x in counters),
                **{name + "_us": m["us"] for name, m in f["pred"].items()},
            }
        )
    return answers
