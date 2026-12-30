"""Models of two bounded experiments: linear TMA and remote atomic contention."""

from collections import defaultdict
from itertools import combinations
from statistics import median

from .records import table
from .workloads import M

TILES = (4096, 16384, 32768)
ATOMIC_OPS = 65536 * 112
# Equal address histograms need not be equal loads. With 32 lanes targeting
# one word per warp, a densely packed 128 B window behaves like a hot word.
CLASSES = {
    "hot": "hot",
    "warp_line32": "hot",
    "sector8": "sector8",
    "line32": "line32",
    "lines32": "lines32",
    "warp_lines32": "lines32",
    "dense": "dense",
    "sparse": "sparse",
}


def _tma(folder, held):
    for r in table(folder, "async_copy"):
        size = int(r["bytes"])
        if bool(size & (size - 1)) == held and r["src"] != r["dst"]:
            yield (r["mode"], int(r["tile"]), size, int(r["src"]), int(r["dst"])), float(r["us"])


def _atomics(folder, held):
    for r in table(folder, "hotspot"):
        n = int(r["initiators"])
        if r["path"] == "local" or (n == 4 or r["path"] == "peer") != held:
            continue
        if int(r["total_ops"]) != ATOMIC_OPS:
            raise ValueError("hotspot uses the full fixed operation count, not quick mode")
        yield (r["op"], r["layout"], n, int(r["dst"])), float(r["max_us"])


def calibrate(folder):
    curves = defaultdict(lambda: defaultdict(list))
    for (kind, tile, b, _, _), us in _tma(folder, False):
        curves[f"{kind}:{tile}"][b].append(us)
    tma = {}
    for key, groups in curves.items():
        points = [(x, median(ys)) for x, ys in groups.items()]
        beta = median(
            (v - u) / (y - x) for (x, u), (y, v) in combinations(points, 2) if abs(x - y) >= 16 * M
        )
        tma[key] = {"launch_us": median(y - beta * x for x, y in points), "gbps": 1 / (1000 * beta)}
    times = defaultdict(list)
    for (op, layout, n, _), us in _atomics(folder, False):
        times[(op, CLASSES[layout], n)].append(us)
    hotspot = {}
    for op in ("atom", "red"):
        for layout in sorted(set(CLASSES.values())):
            one, two, seven = (median(times[op, layout, n]) for n in (1, 2, 7))
            hotspot[f"{op}:{layout}"] = {"one_us": one, "two_us": two, "seven_us": seven}
    return {"tma": tma, "hotspot": hotspot}


def predict(params, query):
    kind = query["kind"]
    if kind in ("tma_push", "tma_pull"):
        src, dst, b, tile = (query[x] for x in ("src", "dst", "bytes", "tile"))
        if any(type(x) is not int for x in (src, dst, b, tile)) or tile not in TILES:
            raise ValueError(f"expected integer ordinals, bytes and tile in {TILES}")
        if not M <= b <= 128 * M or b % 16 or not (0 <= src < 8 and 0 <= dst < 8 and src != dst):
            raise ValueError("TMA needs distinct H20s and aligned 1..128 MiB payload")
        p = params["tma"][f"{kind}:{tile}"]
        us = p["launch_us"] + b / (1000 * p["gbps"])
        return {
            "us": us,
            "gbps": b / (1000 * us),
            "tiles": (b + tile - 1) // tile,
            "extrapolated_pair": sorted((src, dst)) not in ([0, 1], [0, 4]),
        }
    if kind != "hotspot":
        raise ValueError(f"unknown kind: {kind}")
    n = query["initiators"]
    if (
        type(n) is not int
        or not 1 <= n <= 7
        or query["op"] not in ("atom", "red")
        or query["layout"] not in CLASSES
    ):
        raise ValueError("expected 1..7 initiators, atom/red and a measured address layout")
    dst = query.get("dst", 7)
    if type(dst) is not int or not (dst == 7 or (dst == 1 and n == 1)):
        raise ValueError("the hotspot contract uses GPU7, or a one-source control to GPU1")
    p = params["hotspot"][f"{query['op']}:{CLASSES[query['layout']]}"]
    # Single-source case separated from the saturated multi-source regime.
    # Interpolate elapsed time, not rates, against work per issuer (1/n).
    weight = (1 / 2 - 1 / n) / (1 / 2 - 1 / 7)
    us = p["one_us"] if n == 1 else p["two_us"] + (p["seven_us"] - p["two_us"]) * weight
    return {"us": us, "total_ops": ATOMIC_OPS, "gops": ATOMIC_OPS / (1000 * us), "dst": dst}


def validate(params, folder):
    tma, atom = defaultdict(list), defaultdict(list)
    for key, t in _tma(folder, True):
        tma[key].append(t)
    for key, t in _atomics(folder, True):
        atom[key].append(t)
    for (kind, tile, b, src, dst), samples in tma.items():
        q = {"kind": kind, "tile": tile, "bytes": b, "src": src, "dst": dst}
        yield {
            "family": kind,
            "label": f"{src}>{dst}:{tile}:{b}",
            "actual_us": median(samples),
            "pred_us": predict(params, q)["us"],
        }
    for (op, layout, n, dst), samples in atom.items():
        q = {"kind": "hotspot", "op": op, "layout": layout, "initiators": n, "dst": dst}
        yield {
            "family": "hotspot_" + op,
            "label": f"{n}>{dst}:{layout}",
            "actual_us": median(samples),
            "pred_us": predict(params, q)["us"],
        }
