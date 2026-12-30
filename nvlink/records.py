"""Read the evidence without importing any CUDA or NVML bindings."""

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "h20"


def read_json(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def rows(folder, name):
    with gzip.open(folder / (name + ".jsonl.gz"), "rt") as f:
        yield from map(json.loads, f)


def table(folder, name):
    with (folder / (name + ".csv")).open(newline="") as f:
        yield from csv.DictReader(f)


def check_counters(stage, errors, idle):
    """Apply the same checks in memory before publication and on later reads."""
    devices = {str(i) for i in range(8)}
    if set(map(str, errors)) != devices or any(
        set(gpu) != {"crc", "replay", "recovery"} or any(len(v) != 18 or any(v) for v in gpu.values())
        for gpu in errors.values()
    ):
        raise ValueError(f"{stage}: missing counters or NVLink errors")
    if set(map(str, idle)) != devices or any(
        gpu.get(side) != [0] for gpu in idle.values() for side in ("tx", "rx")
    ):
        raise ValueError(f"{stage}: missing counters or unexpected idle Data traffic")


def health(folder, stage):
    record = read_json(folder, stage + "-run")
    if record.get("verified") is not True or record.get("stage") != stage:
        raise ValueError(f"{stage}: unverified samples")
    check_counters(stage, record["error_delta"], record["idle_kib"])
    return record


def quantile(samples, q):
    """Nearest rank, including both end points."""
    seq = sorted(samples)
    return seq[max(0, math.ceil(q * len(seq)) - 1)]


def groupby(items, key):
    out = defaultdict(list)
    for x in items:
        out[key(x)].append(x)
    return out


def time_us(case):
    return median(max(row) for row in case["us"])


def trial_times(case):
    return [median(flow) for flow in zip(*case["us"])]


def useful_bytes(case):
    return sum(f["bytes"] for f in case["flows"]) * case["count"]


def gbps(case):
    return useful_bytes(case) / (1000 * time_us(case))
