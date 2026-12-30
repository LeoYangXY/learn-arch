"""Calibrate an allocation-local path map and measure controlled hot-link gathers."""

import ctypes as ct
from collections import Counter
from random import Random
from statistics import median

from .records import read_json, rows

WIDTH = 256
CHUNKS = (2 << 20) // WIDTH
UNIT_KIB = 8


def decode(increments, count):
    """Decode a volume-weighted probe, rejecting dropped or ambiguous labels."""
    if len(increments) != 18 or not 1 <= count <= 10 or min(increments) < 0:
        raise ValueError("bad port or label count")
    labels = [round(x / UNIT_KIB) for x in increments]
    if any(abs(x - w * UNIT_KIB) > 1 for x, w in zip(increments, labels)):
        raise ValueError("link volumes are not multiples of label units")
    out = []
    for bit in range(count):
        paths = [i for i, w in enumerate(labels) if w & (1 << bit)]
        if len(paths) != 1:
            raise ValueError("a chunk was missing or split across ports")
        out.append(paths[0])
    if sum(labels) != (1 << count) - 1:
        raise ValueError("unexpected NVLink traffic in label interval")
    return out


def port_map(folder):
    """Return (GPU1 Tx, GPU0 Rx) for each 256 B chunk of this allocation only."""
    dev = read_json(folder, "topology")["devices"]
    mapping, aliases = {}, {}
    for b in rows(folder, "pages"):
        ids = b["indices"]
        tx = decode(b["tx"], len(ids))
        rx = decode(b["rx"], len(ids))
        group = mapping if b["phase"] == "original" else aliases.setdefault(b["phase"], {})
        for i, x, y in zip(ids, tx, rx):
            if dev[1]["links"][x]["switch"] != dev[0]["links"][y]["switch"] or i in group:
                raise ValueError("invalid path or duplicate chunk")
            group[i] = (x, y)
    if set(mapping) != set(range(CHUNKS)):
        raise ValueError("incomplete allocation path map")
    return [mapping[i] for i in range(CHUNKS)], aliases


def _probe(board, src, dst):
    from .board import BUILD, LINKS

    lib = ct.CDLL(str(BUILD / "stripe.so"))

    def call(name, *values):
        op = getattr(lib, "stripe_" + name)
        op.restype = ct.c_char_p
        err = op(*values)
        if err:
            raise RuntimeError(err.decode())

    def run(indices, repeat, *, alias=False, label=False):
        idx = (ct.c_uint * len(indices))(*indices)
        dt = ct.c_float()
        call("run", int(alias), int(label), idx, len(indices), repeat, ct.byref(dt))
        return round(dt.value, 5)

    def snap():
        return {
            **board.counters([dst], {"rx": 139}, range(LINKS)),
            **board.counters([src], {"tx": 138}, range(LINKS)),
        }

    call("open", dst, src)
    return call, run, snap


def scan_pairs(watch, args):
    from .board import delta
    from .capture import records
    from .workloads import PAIRS

    # Select random offsets; stop only after all Tx ports are identified plus
    # two independent batches, which are checked but not used to fit the map.
    rng = Random(args.seed + 17)
    with records(args.out, "switches") as emit:
        for src, dst in PAIRS:
            watch.poll(f"path:{src}>{dst}")
            call, run, snap = _probe(watch.board, src, dst)
            try:
                run([0], 128)
                before = snap()
                observed = {}
                checks = 0
                for batch in range(50):
                    held = len(observed) == 18
                    idx = rng.sample(range(CHUNKS), 10)
                    run(idx, UNIT_KIB * 1024 // WIDTH, label=True)
                    after = snap()
                    diff = delta(before, after)
                    tx, rx = diff[src]["tx"], diff[dst]["rx"]
                    for x, y in zip(decode(tx, len(idx)), decode(rx, len(idx))):
                        if x in observed and observed[x] != y:
                            raise RuntimeError(f"path changed for {src}:{x} -> {dst}")
                        observed[x] = y
                    emit({"src": src, "dst": dst, "indices": idx, "tx": tx, "rx": rx, "held": held})
                    before = after
                    checks += int(held)
                    if checks == 2:
                        break
                if checks != 2 or len(set(observed.values())) != 18:
                    raise RuntimeError(f"no complete bijection for {src} -> {dst}")
            finally:
                call("close")
            if dst == 7:
                print(f"path identification: GPU {src} done", flush=True)


def acquire(watch, args):
    from .board import delta
    from .capture import records

    call, run, snap = _probe(watch.board, 1, 0)
    try:
        rng = Random(args.seed)
        shuffled = list(range(CHUNKS))
        rng.shuffle(shuffled)
        control = rng.sample(shuffled, 320)
        run([0], 256)
        with records(args.out, "pages") as emit:
            for phase, targets in [
                ("original", shuffled),
                ("repeat", control),
                ("alias", control),
                ("replace", control),
            ]:
                if phase == "replace":
                    call("remap")
                before = snap()
                for pos in range(0, len(targets), 10):
                    watch.poll(f"{phase}:{pos}")
                    idx = targets[pos : pos + 10]
                    us = run(
                        idx, UNIT_KIB * 1024 // WIDTH, alias=phase in ("alias", "replace"), label=True
                    )
                    after = snap()
                    diff = delta(before, after)
                    tx, rx = diff[1]["tx"], diff[0]["rx"]
                    decode(tx, len(idx))
                    decode(rx, len(idx))
                    emit({"phase": phase, "indices": idx, "tx": tx, "rx": rx, "us": us})
                    before = after
                print(f"{phase}: {len(targets)} chunks decoded on both GPUs", flush=True)

        paths, _ = port_map(args.out)
        pool = [[i for i, (_, rx) in enumerate(paths) if rx == l] for l in range(18)]
        trials = []
        for l in range(18):
            trials.append(("cal", f"link{l}", rng.sample(pool[l], 288)))
        for width in range(2, 19):
            links = rng.sample(range(18), width)
            idx = [pool[links[i % width]][i // width] for i in range(288)]
            trials.append(("cal" if width in (2, 4, 9, 18) else "hold", f"spread{width}", idx))
        for percent in (15, 25, 40, 60, 80):
            n = round(288 * percent / 100)
            idx = rng.sample(pool[0], n) + rng.sample([i for l in pool[1:] for i in l], 288 - n)
            rng.shuffle(idx)
            trials.append(("hold", f"share{percent}", idx))
        for begin in (0, 1024, 2048, 4096):
            trials.append(("hold", f"contiguous{begin}", list(range(begin, begin + 288))))
        rng.shuffle(trials)
        with records(args.out, "gather") as emit:
            for split, label, idx in trials:
                watch.poll(label)
                passes = 512
                for _ in range(4):
                    run(idx, passes)
                before = snap()
                times = [run(idx, passes) for _ in range(args.trials)]
                diff = delta(before, snap())
                for gpu, key in [(1, "tx"), (0, "rx")]:
                    expected = Counter(paths[i][1 - gpu] for i in idx)
                    for link, kib in enumerate(diff[gpu][key]):
                        if abs(kib - expected[link] * passes * args.trials * WIDTH // 1024) > 2:
                            raise RuntimeError(
                                f"gather path prediction failed: {label}, GPU{gpu}, link {link}"
                            )
                emit(
                    {
                        "split": split,
                        "label": label,
                        "indices": idx,
                        "passes": passes,
                        "us": times,
                        "tx": diff[1]["tx"],
                        "rx": diff[0]["rx"],
                    }
                )
        print(f"gather: {len(trials)} patterns; link volumes checked", flush=True)
    finally:
        call("close")


def demands(params, indices, passes):
    from .addressing import Page

    if not isinstance(indices, list) or not indices or type(passes) is not int or passes <= 0:
        raise ValueError("expected non-empty indices and positive passes")
    page = Page.fit(params["anchors"])
    tx, rx = [0] * 18, [0] * 18
    for i in indices:
        y = page.link(i)
        x = params["tx_by_rx"][y]
        tx[x] += WIDTH * passes
        rx[y] += WIDTH * passes
    return tx, rx


def calibrate(folder):
    from .addressing import SEEDS, Page

    paths, aliases = port_map(folder)
    anchors = [paths[i][1] for i in SEEDS]
    page = Page.fit(anchors)
    inverse = {y: x for x, y in paths}
    if len(set(inverse.values())) != 18 or any(
        (inverse[page.link(i)], page.link(i)) != pair for i, pair in enumerate(paths)
    ):
        raise ValueError("the compressed address model does not match this allocation")
    calibration = [c for c in rows(folder, "gather") if c["split"] == "cal"]
    speeds = [
        len(c["indices"]) * WIDTH * c["passes"] / (1000 * median(c["us"]))
        for c in calibration
        if c["label"].startswith("link")
    ]
    if len(speeds) != 18:
        raise ValueError("need a calibration for each physical link")
    # A second constraint is the gather kernel itself at full spread.
    spread = next(c for c in calibration if c["label"] == "spread18")
    aggregate = len(spread["indices"]) * WIDTH * spread["passes"] / (1000 * median(spread["us"]))
    return {
        "anchors": anchors,
        "tx_by_rx": [inverse[y] for y in range(18)],
        "link_gbps": median(speeds),
        "aggregate_gbps": aggregate,
        "alias_matches": {
            k: [sum(paths[i] == pair for i, pair in x.items()), len(x)] for k, x in aliases.items()
        },
    }


def predict(params, query):
    # Only the known allocation, not an inferred physical-address bit function.
    tx, rx = demands(params, query["indices"], query["passes"])
    peak = max(max(tx), max(rx))
    hot = peak / (params["link_gbps"] * 1000)
    endpoint = sum(tx) / (params["aggregate_gbps"] * 1000)
    measured_shape = len(query["indices"]) == 288 and query["passes"] == 512
    # Interpolate per-port efficiency, not bandwidth. Uneven distributions
    # have fewer effective saturated links than nonempty bins. The 2/4/9
    # spread controls independently check this two-endpoint approximation.
    width = sum(tx) / peak
    full_efficiency = min(1.0, params["aggregate_gbps"] / (18 * params["link_gbps"]))
    efficiency = 1.0 - (1.0 - full_efficiency) * (width - 1.0) / 17 if measured_shape else 1.0
    return {
        "tx_bytes": tx,
        "rx_bytes": rx,
        "us": max(hot / efficiency, endpoint),
        "hottest_us": hot,
        "endpoint_us": endpoint,
        "effective_links": width,
        "link_efficiency": efficiency,
        "extrapolated_launch": not measured_shape,
        "range_note": "GPU 1 to GPU 0, allocation-specific saturating remote gather",
    }


def validate(params, folder):
    for c in rows(folder, "gather"):
        if c["split"] == "hold":
            result = predict(params, c)
            yield {
                "family": "gather",
                "label": c["label"],
                "actual_us": median(c["us"]),
                "pred_us": result["us"],
                "two_bound_us": max(result["hottest_us"], result["endpoint_us"]),
            }
