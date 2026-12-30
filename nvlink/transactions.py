"""Offline H20 warp traffic and kernel duration model. See transactions.md."""

from collections import Counter
from itertools import combinations
from math import exp, gcd, log, log2
from pathlib import Path
from statistics import median

from .records import rows


def _held(q):
    """Fixed before fitting. Use geometry only, never family, seq or results."""
    return (
        q["lanes"] in (5, 12, 25, 31)
        or q["offset_bytes"] in (12, 48, 80, 124, 192)
        or q["pitch_words"] in (3, 6, 12, 24)
        or q["blocks"] in (12, 48, 156, 468)
        or q["stride_bytes"] in (384, 2048, 16384, 65536)
    )


def _check(q):
    for name in (
        "actor",
        "peer",
        "lanes",
        "pitch_words",
        "stride_bytes",
        "offset_bytes",
        "blocks",
        "ilp",
        "rows",
        "iterations",
    ):
        if type(q.get(name)) is not int:
            raise ValueError(f"{name} must be an integer")
    width = 4 * ((q["lanes"] - 1) * q["pitch_words"] + 1)
    if not (
        q["op"] in ("load", "store", "atomic")
        and q["actor"] != q["peer"]
        and 0 <= q["actor"] < 8
        and 0 <= q["peer"] < 8
        and 1 <= q["lanes"] <= 32
        and 1 <= q["pitch_words"] <= 1024
        and q["stride_bytes"] >= width
        and not q["stride_bytes"] % 4
        and q["offset_bytes"] >= 0
        and not q["offset_bytes"] % 4
        and 1 <= q["blocks"] <= 65535
        and q["ilp"] in (1, 4, 8)
        and q["rows"] > 0
        and 1 <= q["iterations"] <= 65536
    ):
        raise ValueError("invalid warp access geometry")


def _patterns(q):
    """128 B word masks and multiplicities for ONE traversal (no row fusion)."""
    stride = q["stride_bytes"] // 4
    period = 32 // gcd(stride, 32)
    whole, tail = divmod(q["rows"], period)
    masks = Counter()
    for r in range(min(q["rows"], period)):
        start = (q["offset_bytes"] // 4 + r * stride) % 32
        lines = {}
        for lane in range(q["lanes"]):
            line, word = divmod(start + lane * q["pitch_words"], 32)
            lines[line] = lines.get(line, 0) | (1 << word)
        for mask in lines.values():
            masks[mask] += whole + (r < tail)
    return masks


def _charge(op, mask):
    """Data on the busy side, and its saturated Raw equivalent, in B."""
    lo = (mask & -mask).bit_length() - 1
    hi = mask.bit_length() - 1
    span = hi // 8 - lo // 8 + 1
    if op == "load":
        return 32 * span, 32 * span + 16

    width = hi - lo + 1
    dense = mask == ((1 << width) - 1) << lo
    compact = dense and width in (1, 2, 4) and lo % width == 0
    data = 16 if compact else 32 * span
    full = dense and lo % 8 == 0 and width % 8 == 0
    # The short, aligned 8/16 B cases are *cheaper* than a single word.
    masked = not full and not (compact and width > 1)
    extra = 16 * (1 + masked + (op == "atomic"))
    if op == "store" and compact and lo % 4:
        extra += 16  # high-end fragments, a hypothesis outside the sweep
    return data, data + extra


def _counts(x):
    k = x["kib"][str(x["actor"])]
    return {
        name.replace("wire", "raw") + "_bytes": sum(k[name]) * 1024 / len(x["us"])
        for name in ("tx", "rx", "wire_tx", "wire_rx")
    }


def _waves(q):
    window = 8 * q["blocks"] * q["ilp"]
    return ((q["rows"] + window - 1) // window) * q["iterations"]


def _crossover(a, b, power):
    high, low = max(a, b), min(a, b)
    return high * (1 + (low / high) ** power) ** (1 / power)


def _issue(q, step, small_grid):
    # Never expose more independent requests than the loop can issue.
    count = min(q["ilp"], (q["rows"] - 1) // (8 * q["blocks"]) + 1)
    lo, hi = (1, 4) if count <= 4 else (4, 8)
    cost = step[str(lo)] + (step[str(hi)] - step[str(lo)]) * (count - lo) / (hi - lo)
    return _waves(q) * cost * (small_grid if q["blocks"] <= 2 else 1)


def _fit_repeats(train):
    # Estimate a smooth delivered fraction from repeated full-line stores.
    # x is the unique working set in lines, y the log odds of a delivered write.
    points = []
    for x in train:
        if x["family"] == "stride" and x["op"] == "store" and x["iterations"] > 1:
            fraction = _counts(x)["tx_bytes"] / (128 * x["rows"] * x["iterations"])
            if 0.01 < fraction < 0.99:
                points.append((log(x["rows"]), log(fraction / (1 - fraction))))
    if len({x for x, _ in points}) < 2:
        return None
    slope = _slope(points)
    if slope <= 0:
        return None
    return {"power": slope, "half_lines": exp(median(a - b / slope for a, b in points))}


def _slope(points):
    return median((y2 - y1) / (x2 - x1) for (x1, y1), (x2, y2) in combinations(points, 2) if x1 != x2)


def _fit_op(op, train):
    # Single-line saturated reverse Raw counters, not assumed protocol sizes.
    reverse = {}
    groups = {}
    for x in train:
        if x["family"] == "lanes":
            data, raw = _charge(op, next(iter(_patterns(x))))
            side = "raw_tx_bytes" if op == "load" else "raw_rx_bytes"
            groups.setdefault(f"{data}:{raw}", []).append(
                _counts(x)[side] / (x["rows"] * x["iterations"])
            )
    for size, values in groups.items():
        reverse[size] = median(values)

    # Separate within-sweep slopes: launches within each sweep have equal
    # iteration count. This avoids fitting fixed costs as a bandwidth penalty.
    slopes = []
    dense = []
    for family in ("lanes", "align", "pitch"):
        points = []
        for x in train:
            if x["family"] == family:
                raw = sum(n * _charge(op, m)[1] for m, n in _patterns(x).items())
                points.append((raw * x["iterations"], median(x["us"])))
                if family != "pitch":
                    dense.append((*points[-1], x["iterations"]))
        slopes.append(_slope(points))
    rate = 1 / median(slopes)
    window = [x for x in train if x["family"] == "window"]
    line = _charge(op, 0xFFFFFFFF)[1]
    floor = median(
        median(x["us"]) - x["rows"] * line / rate for x in window if x["blocks"] >= 128 and x["ilp"] >= 4
    )
    step = {}
    for ilp in (1, 4, 8):
        samples = [
            x
            for x in window
            if x["ilp"] == ilp and (x["blocks"] <= 8 if op == "store" else 4 <= x["blocks"] <= 32)
        ]
        step[str(ilp)] = median((median(x["us"]) - floor) / _waves(x) for x in samples)
    small = median((median(x["us"]) - floor) / _issue(x, step, 1) for x in window if x["blocks"] <= 2)

    # Raw changes even at identical Data; fit curvature with fixed endpoints.
    # Use normalized offered traffic as a proxy for concurrency / packing.
    sparse = {"load": [96, 192], "store": [192, 144], "atomic": [240, 288]}[op]
    busy = [line, reverse[f"128:{line}"]]
    if op == "load":
        busy.reverse()
    curve = []
    for i, name in enumerate(("raw_tx_bytes", "raw_rx_bytes")):
        xy = xx = 0
        for x in window:
            transfer = x["rows"] * line / rate
            u = transfer / _crossover(transfer, _issue(x, step, small), 8)
            y = (_counts(x)[name] / x["rows"] - sparse[i]) / (busy[i] - sparse[i])
            xy += u * (1 - u) * (y - u)
            xx += (u * (1 - u)) ** 2
        curve.append(max(-1.0, min(1.0, xy / xx)))

    # Compare short and long row gaps, excluding underfilled grids.
    near = max(0.0, median((y - floor - count / rate) / log2(it) for count, y, it in dense))
    tails = []
    for x in train:
        if x["family"] == "stride" and x["iterations"] > 1 and x["rows"] >= 8 * x["blocks"]:
            total = x["rows"] * x["iterations"]
            if op == "store":
                total = _counts(x)["tx_bytes"] / 128
            tails.append((median(x["us"]) - floor - total * line / rate) / log2(x["iterations"]))
    return {
        "reverse": reverse,
        "bytes_per_us": rate,
        "floor_us": floor,
        "step_us": step,
        "small_grid": small,
        "sparse": sparse,
        "curve": curve,
        "near_us": near,
        "far_us": median(tails),
    }


def calibrate(folder: Path) -> dict:
    """Fit on the training geometries only; return a JSON-safe profile."""
    train = [x for x in rows(folder, "access") if not _held(x)]
    return {
        "training_records": len(train),
        "repeat": _fit_repeats(train),
        "ops": {
            op: _fit_op(op, [x for x in train if x["op"] == op]) for op in ("load", "store", "atomic")
        },
    }


def predict(params: dict, query: dict) -> dict:
    """Predict one warp_access launch at the actor, including all iterations."""
    q = query
    _check(q)
    op = q["op"]
    p = params["ops"][op]
    it = q["iterations"]
    masks = _patterns(q)
    lines = sum(masks.values())
    data = active = reverse = 0.0
    holes = False
    short = wide = 0
    for mask, n in masks.items():
        d, a = _charge(op, mask)
        data += d * n
        active += a * n
        # No isolated high-end masked singleton in the lanes sweep.
        reverse += n * p["reverse"].get(f"{d}:{a}", 0.75 * a)
        sectors = [j for j in range(4) if mask & (255 << (8 * j))]
        holes |= len(sectors) < sectors[-1] - sectors[0] + 1
        short += n * (len(sectors) == 1)
        wide += n * (len(sectors) == 4)

    # Reverse counters are not additive when a full span and a short
    # fragment share a warp. Approximate the deficit seen in alignment runs.
    if q["pitch_words"] == 1 and op != "atomic":
        reverse -= 13 * min(short, wide)
    if op == "load" and q["pitch_words"] > 1:
        reverse -= 5 * wide

    fraction = 1.0
    if op == "store" and it > 1 and lines < 16384:
        fit = params["repeat"]
        if fit is None:
            raise ValueError("this capture cannot identify a repeated-store curve")
        fraction = max(1 / it, 1 / (1 + (fit["half_lines"] / lines) ** fit["power"]))
    factor = fraction * it
    transfer = active * factor / p["bytes_per_us"]
    issue = _issue(q, p["step_us"], p["small_grid"])
    full = _charge(op, 0xFFFFFFFF)[1]
    pressure = max(transfer, q["rows"] * full * factor / p["bytes_per_us"])
    u = pressure / _crossover(pressure, issue, 8)
    busy = [active, reverse] if op != "load" else [reverse, active]
    raw = []
    for b, low, c in zip(busy, p["sparse"], p["curve"]):
        mix = u + c * u * (1 - u)
        raw.append((mix * b + (1 - mix) * lines * low) * factor)

    # The window sweep only exercises full warps. Narrow accesses can
    # have less return-path work, especially for short atomic instructions.
    width = min(1.0, active / (q["rows"] * full))
    if op != "store":
        issue *= 0.8 + 0.2 * width
    body = _crossover(transfer, issue, 12)
    gap = q["stride_bytes"] / (128 * lines / q["rows"])
    far = min(1.0, max(0.0, log2(gap / 8) / 2))
    tail = ((1 - far) * p["near_us"] + far * p["far_us"]) * log2(it) * fraction
    us = p["floor_us"] + body + tail
    return {
        "us": us,
        "tx_bytes": 0 if op == "load" else data * factor,
        "rx_bytes": 0 if op == "store" else data * factor,
        "raw_tx_bytes": raw[0],
        "raw_rx_bytes": raw[1],
        "lines_per_pass": lines,
        "store_fraction": fraction,
        "sector_holes": holes,
        "issue_us": issue,
        "transfer_us": transfer,
        "extrapolated_pair": (q["actor"], q["peer"]) != (0, 1),
    }


def validate(params: dict, folder: Path) -> list[dict]:
    """Return one record per held geometry with actor-side, per-launch bytes."""
    results = []
    seen = set()
    for x in rows(folder, "access"):
        if not _held(x):
            continue
        q = {k: v for k, v in x.items() if k not in ("us", "kib", "seq", "family")}
        key = tuple(sorted(q.items()))
        if key in seen:
            continue
        seen.add(key)
        pred = predict(params, q)
        label = (
            "{op} lanes={lanes} pitch={pitch_words} offset={offset_bytes} "
            "stride={stride_bytes} blocks={blocks} ilp={ilp}"
        ).format(**q)
        row = {
            "family": "warp_" + x["family"],
            "label": label,
            "query": q,
            "actual_us": median(x["us"]),
            "pred_us": pred["us"],
        }
        for name, value in _counts(x).items():
            row["actual_" + name] = value
            row["pred_" + name] = pred[name]
        results.append(row)
    return results
