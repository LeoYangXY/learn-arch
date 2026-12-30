"""Fit and run the complete H20 model. This path has no device dependencies."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random

from . import (
    addressing,
    collision,
    extensions,
    fabric,
    primitives,
    replay,
    striping,
    transactions,
)
from .records import DATA, health, read_json, rows, table
from .workloads import GPU, MODES, bulk_cases, flow, ordered_case

SCHEMA = "h20-nvlink-1"
# The fitted parameters did not change; clock revision 2 bounds the
# epoch-to-event credit. Older acquisition manifests predate this field.
CLOCK_REVISION = 2
PROFILE = DATA / "profile.json"
TRAIN = ("train", "schedule", "pressure")
HOLDOUT = ("test", "stress")
STAGES = TRAIN + (
    "aux",
    "micro",
    "routes",
    "stripe",
    "switches",
    "async_copy",
    "hotspot",
    "collision",
    "address",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request(c):
    """Only features that an offline user could have supplied."""
    return {"flows": c["flows"], "count": c["count"]}


def key(c):
    return json.dumps(request(c), sort_keys=True, separators=(",", ":"))


def checked_cases(folder, stage):
    meta = health(folder, stage)
    expected = Counter(key(c) for c in bulk_cases(stage))
    measured = list(rows(folder, stage))
    valid = [c for c in measured if c["family"] != "empty"]
    if (
        len(valid) + 1 != len(measured)
        or Counter(map(key, valid)) != expected
        or any(
            len(c["us"]) != meta["trials"]
            or any(len(t) != len(c["flows"]) or min(t) <= 0 for t in c["us"])
            for c in measured
        )
    ):
        raise ValueError(f"{stage}: incorrect workload set or trial count")
    return valid


def fit(folder):
    """Reject incomplete or unhealthy runs. Never open a held-out traffic file."""
    logs = {stage: health(folder, stage) for stage in STAGES}
    platform = read_json(folder, "topology")
    if platform["gpu"] != "NVIDIA H20":
        raise ValueError("not an H20 measurement")
    cases = {s: len(checked_cases(folder, s)) for s in TRAIN}
    for stem, stage, n in [
        ("latency", "aux", 248),
        ("multicast", "aux", 138),
        ("async_copy", "async_copy", 396),
        ("hotspot", "hotspot", 96),
    ]:
        if sum(1 for _ in table(folder, stem)) != n * logs[stage]["trials"]:
            raise ValueError(f"{stem}: incomplete sweep")
    expected = {
        "access": 372,
        "tags": 848,
        "routes": 224,
        "gather": 44,
        "collision": 316,
        "colors": 16 * addressing.PAGES,
        "address_routes": 896,
    }
    for stem, n in expected.items():
        if sum(1 for _ in rows(folder, stem)) != n:
            raise ValueError(f"{stem}: expected {n} measurements")
    files = ["topology.json"] + [s + "-run.json" for s in STAGES]
    files += [s + ".jsonl.gz" for s in (*TRAIN, *expected, "pages", "switches", "sectors")]
    files += [s + ".csv" for s in ("latency", "multicast", "async_copy", "hotspot")]
    files += [s + "-counters.json" for s in ("multicast", "async_copy", "hotspot")]
    profile = {
        "schema": SCHEMA,
        "gpu": platform["gpu"],
        "driver": platform["driver"],
        "runs": {s: {"trials": v["trials"], "start_utc": v["start_utc"]} for s, v in logs.items()},
        "bulk_cases": cases,
        "evidence_sha256": {f: digest(folder / f) for f in files},
    }
    params = fabric.calibrate(folder)
    profile.update(
        fabric=params,
        striping=striping.calibrate(folder),
        addressing=addressing.calibrate(params["layout"], folder),
        collision=collision.calibrate(folder),
        primitives=primitives.calibrate(folder),
        transactions=transactions.calibrate(folder),
        extensions=extensions.calibrate(folder),
    )
    # No non-finite coefficients or tuples that change type after serialization.
    return json.loads(json.dumps(profile, allow_nan=False))


def load(path=PROFILE):
    result = json.loads(Path(path).read_text())
    if not isinstance(result, dict) or result.get("schema") != SCHEMA:
        raise ValueError(f"expected {SCHEMA} profile")
    return result


def _path(layout, q):
    s, d, x = q["src"], q["dst"], q["link"]
    if (
        any(type(g) is not int or g not in GPU for g in (s, d))
        or s == d
        or type(x) is not int
        or x not in range(18)
    ):
        raise ValueError("path expects distinct GPUs and a physical source link in 0..17")
    y = fabric.path_map(layout, s, d)[x]
    a, b = layout["devices"][s], layout["devices"][d]
    tx, rx = a["links"][x], b["links"][y]
    return {
        "src": s,
        "src_bdf": a["bdf"],
        "tx_link": x,
        "switch": tx["switch"],
        "switch_in": tx["port"],
        "switch_out": rx["port"],
        "rx_link": y,
        "dst": d,
        "dst_bdf": b["bdf"],
    }


def _fields(q, fields):
    extras = set(q) - {"kind"} - set(fields.split())
    if extras:
        raise ValueError(f"unmodeled fields: {sorted(extras)}")


def _bulk(p, q):
    _fields(q, "flows count arbitration timing")
    if not isinstance(q.get("flows"), list):
        raise TypeError("bulk requires a flows array")
    flows = []
    for item in q["flows"]:
        if not isinstance(item, dict):
            raise TypeError("each flow must be an object")
        f = item.copy()
        if "page" in f:
            a = f.pop("page")
            if not isinstance(a, dict) or set(a) != {"anchors", "offset_bytes"} or "tx_weights" in f:
                raise ValueError("page requires anchors and offset_bytes instead of tx_weights")
            loads = addressing.predict(
                p["fabric"]["layout"],
                p["addressing"],
                dict(a, src=f["src"], dst=f["dst"], bytes=f["bytes"], mode=f.get("mode", "ce_push")),
            )
            f["tx_weights"] = loads["tx_bytes"]
        flows.append(f)
    return dict(q, flows=flows)


def _alltoall(q, seed):
    _fields(q, "gpus mode bytes schedule timing arbitration")
    order = q.get("gpus", list(GPU))
    if (
        not isinstance(order, list)
        or not 2 <= len(order) <= 8
        or any(type(g) is not int or g not in GPU for g in order)
        or len(set(order)) != len(order)
    ):
        raise ValueError("alltoall requires 2..8 distinct GPU ordinals")
    mode = q.get("mode", "ce_push")
    n = q["bytes"]
    schedule = q.get("schedule", "rotate")
    if mode not in MODES or schedule not in ("rotate", "column", "shuffle", "unordered"):
        raise ValueError("bad alltoall mode or schedule")
    if schedule == "unordered":
        flows = [
            flow(gpu, order[(i + step) % len(order)], n, mode)
            for step in range(1, len(order))
            for i, gpu in enumerate(order)
        ]
    elif mode == "ce_pull":
        raise ValueError("ce_pull is calibrated only for unordered alltoall")
    else:
        flows = ordered_case(mode, n, order, schedule, Random(seed))["flows"]
    return {
        "flows": flows,
        "timing": q.get("timing", "events"),
        "arbitration": q.get("arbitration", "ensemble"),
    }


def simulate(p, q, *, trace=False, samples=25, seed=4820):
    if not isinstance(q, dict):
        raise TypeError("request must be a JSON object")
    kind = q.get("kind", "bulk")
    layout = p["fabric"]["layout"]
    if kind == "cycle":
        from .cycle import simulate as simulate_cycles

        return simulate_cycles(p, q, trace=trace, seed=seed)
    if kind == "alltoall":
        return fabric.simulate(p["fabric"], _alltoall(q, seed), trace=trace, samples=samples, seed=seed)
    if kind == "bulk":
        return fabric.simulate(p["fabric"], _bulk(p, q), trace=trace, samples=samples, seed=seed)
    if trace:
        raise ValueError("event traces are available for bulk, alltoall and cycle only")
    if kind == "path":
        _fields(q, "src dst link")
        return _path(layout, q)
    if kind == "address":
        _fields(q, "src dst mode offset_bytes bytes anchors")
        return addressing.predict(layout, p["addressing"], q)
    if kind == "ports":
        _fields(q, "flows")
        return collision.predict(layout, p["collision"], q["flows"])
    if kind == "indexed":
        _fields(q, "flows passes")
        return replay.predict(p, q)
    if kind == "gather":
        _fields(q, "indices passes")
        return striping.predict(p["striping"], q)
    if kind == "warp":
        _fields(
            q, "op actor peer rows lanes pitch_words stride_bytes offset_bytes blocks ilp iterations"
        )
        return transactions.predict(
            p["transactions"], dict({"offset_bytes": 0, "blocks": 312, "ilp": 4, "iterations": 1}, **q)
        )
    if kind in ("chase_hot", "chase_large", "atomic_add_system", "pingpong_rtt"):
        _fields(q, "src dst steps")
        return primitives.predict(p["primitives"], q)
    if kind in ("multicast_store", "ld_reduce_add"):
        _fields(q, "src group bytes")
        return primitives.predict(p["primitives"], q)
    if kind in ("tma_push", "tma_pull", "hotspot"):
        _fields(q, "op layout initiators dst" if kind == "hotspot" else "src dst bytes tile")
        return extensions.predict(p["extensions"], q)
    raise ValueError(f"unknown request kind: {kind}")


def forecasts(p, stage, *, clock_revision=CLOCK_REVISION):
    """Commit to joint and marginal timing predictions before using any hardware."""
    if stage not in HOLDOUT:
        raise ValueError(f"expected a holdout in {HOLDOUT}")
    if type(clock_revision) is not int or clock_revision not in (1, CLOCK_REVISION):
        raise ValueError(f"unsupported forecast clock revision: {clock_revision}")
    predictions = {}
    fingerprint = hashlib.sha256()
    for c in bulk_cases(stage):
        k = key(c)
        if k in predictions:
            raise ValueError("duplicate holdout request")
        if clock_revision == 1:
            # Historical validation only. Never use the old clock for new captures.
            result = fabric.simulate(p["fabric"], request(c), _legacy_gate=True)
        else:
            result = simulate(p, request(c))
        predictions[k] = result
        # Normalize sub-nanosecond rounding for CPU-only replay across machines.
        times = [result["us"]] + [x["median_finish_us"] for x in result["flows"]]
        fingerprint.update(json.dumps([k, [round(v, 5) for v in times]]).encode())
    return predictions, fingerprint.hexdigest()
