"""Offline H20 dependent-operation and single-issuer multimem models."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

_ONE_ACTOR = ("chase_hot", "chase_large", "atomic_add_system")
_RTT = "pingpong_rtt"
_NVLS = ("multicast_store", "ld_reduce_add")
_GROUPS = (2, 4, 8)
_GPUS = range(8)
_MIB = 1 << 20
_KNEE = 2 * _MIB


def _cases(folder, held_out):
    """Split before reading any timing value, then reduce trials to one case."""
    chains = defaultdict(list)
    with (folder / "latency.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            src, dst = int(row["src"]), int(row["dst"])
            if ((dst - src) % 8 == 3) != held_out:
                continue
            key = row["kind"], src, dst, int(row["steps"])
            chains[key].append(int(row["elapsed_ns"]) / 1000)
    for (kind, src, dst, steps), times in sorted(chains.items()):
        yield {"kind": kind, "src": src, "dst": dst, "steps": steps}, median(times)

    launches = defaultdict(list)
    with (folder / "multicast.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            size = int(row["bytes"])
            if bool(size & (size - 1)) != held_out:
                continue
            key = row["kind"], int(row["src"]), int(row["group"]), size
            launches[key].append(float(row["us"]))
    for (kind, src, group, size), times in sorted(launches.items()):
        yield {"kind": kind, "src": src, "group": group, "bytes": size}, median(times)


def _actor_outliers(remote):
    """Require a common high-latency actor across independent operations."""
    shared = set(_GPUS)
    for kind in _ONE_ACTOR:
        by_actor = [median(remote[kind][gpu]) for gpu in _GPUS]
        center = median(by_actor)
        mad = median(abs(ns - center) for ns in by_actor)
        cutoff = center + max(6 * mad, 0.01 * center)
        shared.intersection_update(gpu for gpu, ns in enumerate(by_actor) if ns > cutoff)
    return sorted(shared)


def _fit_launch(points):
    # One intercept, two rates, no discontinuity or per-size parameters.
    small = [(b, us) for b, us in points if b <= _KNEE]
    x = sum(b for b, _ in small) / len(small)
    y = sum(us for _, us in small) / len(small)
    first = sum((b - x) * (us - y) for b, us in small) / sum((b - x) ** 2 for b, _ in small)
    start = y - first * x
    at_knee = start + first * _KNEE
    large = [(b - _KNEE, us - at_knee) for b, us in points if b > _KNEE]
    steady = sum(b * us for b, us in large) / sum(b * b for b, _ in large)
    return {"start_us": start, "first_us_per_byte": first, "steady_us_per_byte": steady}


def calibrate(folder: Path) -> dict:
    """Fit only the non-held-out cases. Whole-sweep counters are not features."""
    local = defaultdict(list)
    remote = defaultdict(lambda: defaultdict(list))
    rtt = []
    launches = defaultdict(list)
    for query, us in _cases(folder, held_out=False):
        kind, src = query["kind"], query["src"]
        if kind in _NVLS:
            if src != 0:
                raise ValueError("expected GPU0 as the sole multimem issuer")
            launches[kind, query["group"]].append((query["bytes"], us))
        else:
            ns = us * 1000 / query["steps"]
            if kind == _RTT:
                rtt.append(ns)
            elif src == query["dst"]:
                local[kind].append((src, ns))
            else:
                remote[kind][src].append(ns)

    outliers = _actor_outliers(remote)
    classes = {}
    for name, members in (("common", set(_GPUS) - set(outliers)), ("slow_remote", outliers)):
        if not members:
            continue
        classes[name] = {
            kind: {
                "local": median(ns for src, ns in local[kind] if src in members),
                "remote": median(ns for src in members for ns in remote[kind][src]),
            }
            for kind in _ONE_ACTOR
        }
    return {
        "slow_remote_actors": outliers,
        "chain_ns": classes,
        "rtt_ns": median(rtt),
        "knee_bytes": _KNEE,
        "launch": {kind: {str(g): _fit_launch(launches[kind, g]) for g in _GROUPS} for kind in _NVLS},
    }


def _integer(query, name):
    value = query.get(name)
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def predict(params: dict, query: dict) -> dict:
    """Microseconds for the measured chain (excluding warmup) or one launch."""
    kind = query["kind"]
    src = _integer(query, "src")
    if kind in _NVLS:
        group, size = _integer(query, "group"), _integer(query, "bytes")
        if src != 0 or group not in _GROUPS:
            raise ValueError("multimem requires src=0 and group=2, 4 or 8")
        if not 4096 <= size <= 64 * _MIB or size % 16:
            raise ValueError("expected whole float4 vectors in [4 KiB, 64 MiB]")
        fit = params["launch"][kind][str(group)]
        initial = min(size, params["knee_bytes"])
        us = (
            fit["start_us"]
            + initial * fit["first_us_per_byte"]
            + (size - initial) * fit["steady_us_per_byte"]
        )
        # Ideal NVML Data totals over participating GPU endpoints, not Raw.
        store = kind == "multicast_store"
        return {
            "us": us,
            "effective_bytes": size,
            "data_tx_bytes": size if store else group * size,
            "data_rx_bytes": group * size if store else size,
        }

    dst, steps = _integer(query, "dst"), _integer(query, "steps")
    if src not in _GPUS or dst not in _GPUS or steps <= 0:
        raise ValueError("expected GPU ordinals 0..7 and positive steps")
    if kind == _RTT:
        if src == dst:
            raise ValueError("pingpong requires two GPUs")
        ns = params["rtt_ns"]
    elif kind in _ONE_ACTOR:
        role = "slow_remote" if src in params["slow_remote_actors"] else "common"
        ns = params["chain_ns"][role][kind]["local" if src == dst else "remote"]
    else:
        raise ValueError(f"unknown primitive: {kind}")
    return {"us": steps * ns / 1000, "ns_per_op": ns}


def validate(params: dict, folder: Path) -> list[dict]:
    """One trial-median observation per held-out directed pair or launch size."""
    results = []
    for query, actual in _cases(folder, held_out=True):
        if "group" in query:
            label = f"src=0 group={query['group']} bytes={query['bytes']}"
        else:
            label = f"{query['src']}->{query['dst']} steps={query['steps']}"
        results.append(
            {
                "family": query["kind"],
                "label": label,
                "actual_us": actual,
                "pred_us": predict(params, query)["us"],
            }
        )
    return results
