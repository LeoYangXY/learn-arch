"""Select real GPU Tx/Rx ports and test for sharing of a port vs a switch."""

from collections import defaultdict
from random import Random
from statistics import median

from . import fabric
from .records import groupby, rows
from .striping import CHUNKS, UNIT_KIB, WIDTH, decode

N = 72  # requests per peer per pass
SEPARATE = [(0, 1), (2, 3), (4, 5), (6, 7)]
PAIRS = [(0, d) for d in range(1, 8)] + [(s, 0) for s in range(1, 8)] + SEPARATE[1:]


def _select(transport, watch, args, layout, rng):
    """Keep the backing stores alive from label decoding to the last trial."""
    from .board import delta
    from .capture import records

    pool = defaultdict(list)
    offsets = rng.sample(range(CHUNKS), 1500)
    with records(args.out, "sectors") as emit:
        for src, dst in PAIRS:
            watch.poll(f"address:{src}>{dst}")

            def snap(src=src, dst=dst):
                return {
                    **watch.board.counters([src], {"tx": 138}, range(18)),
                    **watch.board.counters([dst], {"rx": 139}, range(18)),
                }

            transport.probe([(src, dst, 0)], 128)
            path = fabric.path_map(layout, src, dst)
            before = snap()
            for start in range(0, len(offsets), 10):
                watch.poll(f"address:{src}>{dst}:{start}")
                indices = offsets[start : start + 10]
                transport.probe([(src, dst, k) for k in indices], UNIT_KIB * 1024 // WIDTH, True)
                after = snap()
                change = delta(before, after)
                tx, rx = change[src]["tx"], change[dst]["rx"]
                for idx, x, y in zip(indices, decode(tx, 10), decode(rx, 10)):
                    if path[x] != y:
                        raise RuntimeError("pairing changed in the new allocation")
                    pool[src, dst, x].append(idx)
                emit({"src": src, "dst": dst, "indices": indices, "tx": tx, "rx": rx})
                before = after
                if start >= 390 and min(len(pool[src, dst, x]) for x in range(18)) >= 8:
                    break
            else:
                raise RuntimeError("not enough chunks per port")
    return pool


def _cases(layout):
    # A column is a GPU0 port number. Different GPU ordinals can name the
    # same switch-side bundle by *different* local link numbers.
    def case(family, pattern, pairs, columns, passes, fit=False):
        flows = [
            {"src": s, "dst": d, "link": layout["ports"][s][col], "bytes": N * WIDTH * passes}
            for (s, d), col in zip(pairs, columns)
        ]
        return {"family": family, "pattern": pattern, "flows": flows, "passes": passes, "fit": fit}

    for k in range(18):
        for p in (128, 512):
            yield case("solo", "single", [(0, 1)], [k], p, True)
    bundles = list(groupby(range(18), lambda l: layout["switches"][l]).values())
    for i, group in enumerate(bundles):
        reverse = [(0, 1), (1, 0)]
        for p in (128, 512):
            yield case("duplex", "same_link", reverse, [group[0]] * 2, p, True)
        for j in range(2):
            local = group[j:] + group[:j]
            spread = [bundles[(i + r) % 4][j] for r in range(4)]
            for n in (2, 3, 4):
                roles = [("fanout", PAIRS[:n]), ("incast", PAIRS[7 : 7 + n]), ("separate", SEPARATE[:n])]
                if n == 2:
                    roles.append(("duplex", reverse))
                for family, pairs in roles:
                    # "same_column" for separate pairs does NOT mean a common port.
                    for name, cols in [
                        ("same_column", [local[0]] * n),
                        ("same_switch", local),
                        ("across_switches", spread),
                    ]:
                        yield case(family, name, pairs, cols[:n], 384)
        for n in (5, 7):
            for family, pairs in [("fanout", PAIRS[:n]), ("incast", PAIRS[7 : 7 + n])]:
                for name, cols in [
                    ("same_column", [group[0]] * n),
                    ("across_switches", [bundles[(i + r) % 4][r // 4] for r in range(n)]),
                ]:
                    yield case(family, name, pairs, cols, 256)


def demands(layout, flows):
    tx, rx = {}, {}
    for f in flows:
        s, d, n, x = (f[k] for k in ("src", "dst", "bytes", "link"))
        if (
            any(type(v) is not int for v in (s, d, n, x))
            or s not in range(8)
            or d not in range(8)
            or s == d
            or n <= 0
            or n % WIDTH
            or x not in range(18)
        ):
            raise ValueError("expected distinct GPU ordinals, link 0..17 and whole 256 B chunks")
        y = fabric.path_map(layout, s, d)[x]
        tx.setdefault(s, [0] * 18)[x] += n
        rx.setdefault(d, [0] * 18)[y] += n
    return tx, rx


def acquire(transport, watch, args):
    from .board import delta
    from .capture import records

    layout = fabric.wiring(args.out)
    rng = Random(args.seed + 91)
    transport.probe_init()
    pool = _select(transport, watch, args, layout, rng)
    cases = list(_cases(layout))
    rng.shuffle(cases)
    with records(args.out, "collision") as emit:
        for i, c in enumerate(cases):
            watch.poll(f"ports:{i}")
            per_flow = []
            for f in c["flows"]:
                s, d = f["src"], f["dst"]
                choices = pool[s, d, f["link"]]
                rng.shuffle(choices)
                per_flow.append([(s, d, choices[j % len(choices)]) for j in range(N)])
            # Interleave addresses in the grid, never issue the peers serially.
            requests = [r for step in zip(*per_flow) for r in step]
            tx, rx = demands(layout, c["flows"])

            def snap(tx=tx, rx=rx):
                return {
                    name: watch.board.counters(cards, {name: field}, range(18))
                    for name, cards, field in [("tx", tx, 138), ("rx", rx, 139)]
                }

            for _ in range(3):
                transport.probe(requests, c["passes"])
            before = snap()
            samples = [transport.probe(requests, c["passes"]) for _ in range(args.trials)]
            after = snap()
            volumes = {}
            for name, demands_by_gpu in [("tx", tx), ("rx", rx)]:
                diff = delta(before[name], after[name])
                volumes[name] = {g: diff[g][name] for g in diff}
                for g, expected in demands_by_gpu.items():
                    if any(
                        abs(x * 1024 - y * args.trials) > 2048 for x, y in zip(diff[g][name], expected)
                    ):
                        raise RuntimeError(f"port demand mismatch: {name} GPU{g} case {i}")
            emit(
                dict(
                    c, seq=i, us=samples, kib=volumes, indices=[[r[2] for r in seq] for seq in per_flow]
                )
            )
            if i % 80 == 0:
                print(f"ports {i}/{len(cases)}", flush=True)


def completion(c):
    return median(max(r.values()) for r in c["us"])


def calibrate(folder):
    controls = [c for c in rows(folder, "collision") if c["fit"]]

    def fit(family):
        times = [
            median(completion(c) for c in controls if c["family"] == family and c["passes"] == n)
            for n in (128, 512)
        ]
        beta = (times[1] - times[0]) / (N * WIDTH * (512 - 128))
        return max(0, times[0] - beta * N * WIDTH * 128), 1 / (1000 * beta)

    startup, link = fit("solo")
    _, duplex = fit("duplex")
    return {"launch_us": startup, "link_gbps": link, "opposite_cost": max(0, link / duplex - 1)}


def predict(layout, params, flows):
    """Simultaneous, interleaved gathers; one grid per reading GPU."""
    if (
        not isinstance(flows, list)
        or not flows
        or any(not isinstance(f, dict) or set(f) != {"src", "dst", "link", "bytes"} for f in flows)
    ):
        raise ValueError("ports needs flows of {src,dst,link,bytes}")
    tx, rx = demands(layout, flows)

    # Opposite directions run in parallel; charge only their overlapping bytes.
    def cost(g, x):
        a, b = tx.get(g, [0] * 18)[x], rx.get(g, [0] * 18)[x]
        return max(a, b) + params["opposite_cost"] * min(a, b)

    ports = [(cost(g, x), g, x) for g in sorted(set(tx) | set(rx)) for x in range(18)]
    demand = max(t[0] for t in ports)
    hot = [{"gpu": g, "link": x} for n, g, x in ports if n == demand]
    duration = params["launch_us"] + demand / (1000 * params["link_gbps"])
    return {
        "us": duration,
        "tx_bytes": tx,
        "rx_bytes": rx,
        "bottlenecks": hot,
        "range_note": "simultaneous hot-link gathers; validated on 1..7 same-size paths",
    }


def validate(layout, params, folder):
    for c in rows(folder, "collision"):
        if not c["fit"]:
            yield {
                "family": "ports_" + c["family"],
                "label": f"{c['seq']}:{c['pattern']}:{len(c['flows'])}",
                "actual_us": completion(c),
                "pred_us": predict(layout, params, c["flows"])["us"],
            }
