"""Observable H20/NVSwitch model: physical lanes, queues and a fluid event clock.

There are no workload names in the predictor. Times are in microseconds;
rates in the allocation loop are useful B/us, not NVML Raw or wire rates.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite, log
from random import Random
from statistics import median

from .records import groupby, quantile, read_json, rows, time_us, trial_times
from .striping import decode
from .workloads import GPU, MODES, M

LINKS = 18
TOL = 1e-8


def wiring(folder):
    """Fit ONLY 0->g. Column j is the path named by GPU0's local link j."""
    devices = read_json(folder, "topology")["devices"]
    if len(devices) != 8 or any(len(d["links"]) != LINKS for d in devices):
        raise ValueError("expected eight 18-link GPUs")
    ports = [[-1] * LINKS for _ in GPU]
    ports[0] = list(range(LINKS))
    for b in rows(folder, "switches"):
        if b["src"] != 0 or b["held"]:
            continue
        g = b["dst"]
        for x, y in zip(decode(b["tx"], len(b["indices"])), decode(b["rx"], len(b["indices"]))):
            if ports[g][x] not in (-1, y):
                raise ValueError("unstable switch pairing")
            ports[g][x] = y
    switches = [l["switch"] for l in devices[0]["links"]]
    if sorted(Counter(switches).values()) != [4, 4, 5, 5]:
        raise ValueError("not the measured four-switch wiring")
    for g, links in enumerate(ports):
        if sorted(links) != list(range(LINKS)):
            raise ValueError("not a permutation")
        if [devices[g]["links"][i]["switch"] for i in links] != switches:
            raise ValueError("link pairing contradicts NVML remote addresses")
    return {"ports": ports, "switches": switches, "devices": devices}


def path_map(layout, src, dst):
    """Source physical link -> destination physical link."""
    out = [-1] * LINKS
    for x, y in zip(layout["ports"][src], layout["ports"][dst]):
        out[x] = y
    return out


def audit_paths(layout, folder):
    counts = Counter()
    for b in rows(folder, "switches"):
        mapping = path_map(layout, b["src"], b["dst"])
        n = len(b["indices"])
        if b["src"] != 0 or b["held"]:
            for x, y in zip(decode(b["tx"], n), decode(b["rx"], n)):
                counts["tested_chunks"] += 1
                counts["wrong_chunks"] += int(mapping[x] != y)
    for r in rows(folder, "routes"):
        s, d = r["src"], r["dst"]
        tx, rx = r["kib"][str(s)]["tx"], r["kib"][str(d)]["rx"]
        counts["bulk_checks"] += 1
        counts["max_total_byte_error"] = max(
            counts["max_total_byte_error"],
            *[abs(sum(v) * 1024 - r["count"] * r["bytes"]) for v in (tx, rx)],
        )
        for i, j in enumerate(path_map(layout, s, d)):
            counts["tested_volumes"] += 1
            counts["wrong_volumes"] += int(tx[i] != rx[j])
            counts["max_link_kib_error"] = max(counts["max_link_kib_error"], abs(tx[i] - rx[j]))
    return dict(counts)


def raw_ratios(r):
    """Normalize each endpoint separately; no assumption of Raw conservation."""
    return [
        sum(r["kib"][str(g)]["wire_" + way]) * 1024 / (r["count"] * r["bytes"])
        for g in (r["src"], r["dst"])
        for way in ("tx", "rx")
    ]


def calibrate(folder):
    """Robust low-dimensional fit, independent of test case names and sizes."""
    training = list(rows(folder, "train"))
    ordered = list(rows(folder, "schedule"))
    pressure = list(rows(folder, "pressure"))
    controls = [r for r in rows(folder, "routes") if r["src"] == 0 and r["dst"] in (1, 4)]
    floor = time_us(next(c for c in training if c["family"] == "empty"))

    def size(c):
        return c["flows"][0]["bytes"]

    def mode(c):
        return c["flows"][0]["mode"]

    profiles = {}
    for name in MODES:
        data = [c for c in training if mode(c) == name]
        single = [c for c in data if c["family"] == "single"]
        pairs = groupby(single, lambda r: (r["flows"][0]["src"], r["flows"][0]["dst"]))
        slopes = []
        for group in pairs.values():
            t = {size(c): time_us(c) for c in group}
            slopes.append((t[128 * M] - t[4 * M]) / (124 * M))
        beta = median(slopes)
        alpha = median(time_us(c) - size(c) * beta for c in single if size(c) <= 65536)
        streams = [c for c in data if c["family"] == "train_stream" and size(c) <= M]
        gap = median(
            (time_us(c) - alpha - c["count"] * size(c) * beta) / (c["count"] - 1) for c in streams
        )
        # Simultaneous egress and ingress have a *measured* coupling. Do not
        # deduct the full reverse Raw traffic from duplex capacity a second time.
        both = [c for c in data if c["family"] in ("ring", "duplex")]
        rates = []
        for g in groupby(both, lambda c: (c["family"], len(c["flows"]))).values():
            t = {size(c): time_us(c) for c in g}
            rates.append((t[32 * M] - t[4 * M]) / (28 * M))
        rho = max(0, median(rates) / beta - 1)
        multi = max(
            0, median(time_us(c) - alpha - size(c) * beta * (1 + rho) for c in both if size(c) <= M)
        )
        two = max(
            0,
            median(
                time_us(c) - alpha - size(c) * beta * (1 + rho)
                for c in data
                if c["family"] in ("duplex", "parallel") and len(c["flows"]) == 2 and size(c) <= M
            ),
        )
        # Multiple independent producers can fill in one another's bubbles.
        # Measure a separate service ceiling at the shared memory-facing end.
        ingress = "fanout" if name == "sm_pull" else "incast"
        pool = []
        for n, group in groupby(
            [c for c in data if c["family"] == ingress], lambda c: len(c["flows"])
        ).items():
            t = {size(c): time_us(c) for c in group}
            slope = (t[32 * M] - t[4 * M]) / (28 * M * n)
            pool.append((slope, t[4 * M] - 4 * M * n * slope))
        pooled_beta = min(beta, median(slope for slope, _ in pool))
        pooled_launch = max(0, median(v for _, v in pool))
        # What does a second simultaneously posted stream cost at this issuer?
        same = "incast" if name == "sm_pull" else "fanout"
        qcost = []
        two_stream_fractions = []
        for c in data:
            if c["family"] != same:
                continue
            n = len(c["flows"])
            if size(c) <= 4 * M:
                qcost.append((time_us(c) - alpha - size(c) * beta * n) / (n - 1))
            if n == 2 and size(c) >= 16 * M:
                two_stream_fractions.extend(min(t) / max(t) for t in c["us"])
        # One effective DMA queue versus up to two concurrent 312-CTA grids:
        # compare the first completion with 1/2 (serial) and 1 (overlap).
        slots = 2 if name.startswith("sm") and median(two_stream_fractions) > 0.75 else 1
        chain = []
        for c in ordered:
            if c["family"] == "ordered_rotate" and mode(c) == name and size(c) <= 2 * M:
                n = len({x["src"] for x in c["flows"]}) - 1
                chain.append((time_us(c) - alpha - multi - size(c) * beta * n * (1 + rho)) / (n - 1))
        profiles[name] = {
            "gbps": 1 / (1000 * beta),
            "launch_us": alpha,
            "stream_gap_us": max(0, gap),
            "slots": slots,
            "raw_ratios": [
                median(values) for values in zip(*(raw_ratios(r) for r in controls if r["mode"] == name))
            ],
            "pooled_gbps": 1 / (1000 * pooled_beta),
            "pooled_launch_us": pooled_launch,
            "parallel_us": multi,
            "two_us": two,
            "opposite_cost": rho,
            "queued_us": max(0, median(qcost)),
            "chain_us": max(0, median(chain) if chain else gap),
        }
    # The side flow completes while the four CE flows are still active.
    # Ratio = side progress / per-sender progress, not a guess at credit depth.
    ratios = []
    for c in ordered:
        if c["family"] == "coupled_delay" and c["flows"][-1].get("release_us", 0) == 0:
            times = trial_times(c)
            slow = (median(times[:-1]) - profiles["ce_push"]["launch_us"]) / size(c)
            side = (times[-1] - profiles["sm_push"]["launch_us"]) / c["flows"][-1]["bytes"]
            ratios.append(slow / side)
    # For a pair of SM grids, measure how well the second grid progresses
    # when the first is backpressured. Fit the quarter-size probe relative
    # to unit coupling at equal sizes. This is not a count of hardware VCs.
    for name in ("sm_push", "sm_pull"):
        exponents = []
        for c in pressure:
            if (
                c["family"] != "sm_coupled"
                or mode(c) != name
                or size(c) < 16 * M
                or len(c["flows"]) < 3
                or c["flows"][-1]["bytes"] == size(c)
            ):
                continue
            times = trial_times(c)
            ratio = c["flows"][-1]["bytes"] / size(c)
            base = profiles[name]["launch_us"]
            speed_ratio = ratio * (times[0] - base) / (times[-1] - base)
            exponents.append(log(speed_ratio) / log(ratio))
        profiles[name]["side_power"] = max(0, min(1, median(exponents)))
    return {"layout": wiring(folder), "modes": profiles, "gate_us": floor, "side_ratio": median(ratios)}


@dataclass(frozen=True)
class Transfer:
    name: str
    src: int
    dst: int
    mode: str
    size: int
    release: float
    after: tuple
    fractions: tuple

    @property
    def issuer(self):
        return self.dst if self.mode == "sm_pull" else self.src

    @property
    def engine(self):
        # A copy enqueued on a destination stream still showed source-side
        # serialization in the CE fanout and source-side Tx histogram controls.
        return self.mode[:2], self.issuer

    @property
    def shared_end(self):
        return self.src if self.mode == "sm_pull" else self.dst


def parse_request(request):
    if (
        not isinstance(request, dict)
        or not isinstance(request.get("flows"), list)
        or not request["flows"]
    ):
        raise ValueError("expected a nonempty list of flows")
    count = request.get("count", 1)
    if type(count) is not int or not 1 <= count <= 256:
        raise ValueError("count must be in 1..256")
    if count != 1 and len(request["flows"]) != 1:
        raise ValueError("stream repetitions are calibrated only for a single flow")
    result = []
    for i, f in enumerate(request["flows"]):
        if not isinstance(f, dict):
            raise TypeError("a flow must be an object")
        allowed = {"src", "dst", "bytes", "id", "after", "mode", "release_us", "tx_weights"}
        if set(f) - allowed:
            raise ValueError(f"unmodeled flow fields: {sorted(set(f) - allowed)}")
        if not {"src", "dst", "bytes"} <= f.keys():
            raise ValueError("each flow requires src, dst and bytes")
        s, d, n = f["src"], f["dst"], f["bytes"]
        if any(type(g) is not int or g not in GPU for g in (s, d)) or s == d:
            raise ValueError("expected distinct integer GPU ordinals 0..7")
        if type(n) is not int or not 1 <= n <= 2**48:
            raise ValueError("expected a positive integer byte count")
        m = f.get("mode", "ce_push")
        if m not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        release = f.get("release_us", 0)
        if type(release) not in (int, float) or not 0 <= release <= 1e12:
            raise ValueError("bad release_us")
        after = f.get("after", [])
        if not isinstance(after, list) or any(type(k) not in (str, int) for k in after):
            raise ValueError("after must be a list of flow ids")
        if "id" in f and type(f["id"]) not in (str, int):
            raise ValueError("id must be a string or integer")
        fractions = ()
        if "tx_weights" in f:
            w = f["tx_weights"]
            if (
                not isinstance(w, list)
                or len(w) != LINKS
                or any(type(x) not in (int, float) or x < 0 or not isfinite(x) for x in w)
            ):
                raise ValueError("tx_weights needs 18 finite nonnegative values")
            total = sum(w)
            if not 0 < total or not isfinite(total):
                raise ValueError("invalid tx_weights sum")
            fractions = tuple(x / total for x in w)
        result.append(
            Transfer(str(f.get("id", i)), s, d, m, n, release, tuple(map(str, after)), fractions)
        )
    keys = {f.name for f in result}
    if len(keys) != len(result) or any(set(f.after) - keys for f in result):
        raise ValueError("duplicate id or unknown predecessor")
    return result, count


def _resources(params, f, detailed):
    """The two directions of every *port* have distinct service constraints.

    First allocate payload against its own direction. A flow receiving acks
    must not count as a payload contender at the opposite direction's fair
    queue. Equal striping folds 18 identical inequalities into one.
    """
    mode = params["modes"][f.mode]
    cost = 1 / (1000 * mode["gbps"])
    pooled = 1 / (1000 * mode["pooled_gbps"])
    if detailed:
        tx = range(LINKS)
        rx = path_map(params["layout"], f.src, f.dst)
        weights = f.fractions or (1 / LINKS,) * LINKS
    else:
        tx = rx = (0,)
        weights = (1 / LINKS,)
    coeff = {}
    for i, j, k in zip(tx, rx, weights):
        if k == 0:
            continue
        a, b = f.src * LINKS + i, f.dst * LINKS + j
        send, receive = (pooled, cost) if f.mode == "sm_pull" else (cost, pooled)
        coeff[2 * a], coeff[2 * b + 1] = send * k * LINKS, receive * k * LINKS
    return coeff


def _share(users, coeff):
    """Progressively fill useful rates; reassign slack only on nonsaturated ports."""
    rates = {i: 0.0 for i in users}
    pending = set(users)
    budget = defaultdict(lambda: 1.0)
    while pending:
        demand = defaultdict(float)
        for i in pending:
            for port, c in coeff[i].items():
                demand[port] += c
        step = min(budget[port] / c for port, c in demand.items())
        for port, c in demand.items():
            budget[port] = max(0.0, budget[port] - c * step)
        for i in pending:
            rates[i] += step
        pending = {i for i in pending if all(budget[p] > 1e-10 for p in coeff[i])}
    return rates


def _couple(params, tasks, rates, coeff):
    """Charge measured duplex slowdown and shared-source backpressure."""
    load = defaultdict(float)
    for i, rate in rates.items():
        for k, c in coeff[i].items():
            load[k] += rate * c
    for i in rates:
        reverse = max(load[k ^ 1] for k in coeff[i])
        rates[i] /= 1 + params["modes"][tasks[i].mode]["opposite_cost"] * reverse
    # Separate destinations on a common SM issuer do not behave like
    # independent output queues when a remote endpoint is oversubscribed.
    grids = defaultdict(list)
    for i in rates:
        if tasks[i].mode.startswith("sm"):
            grids[tasks[i].engine].append(i)
    for members in grids.values():
        if len(members) == 2:
            slow, fast = sorted(members, key=rates.get)
            a, b = tasks[slow], tasks[fast]
            if a.mode == b.mode and rates[fast] > rates[slow] * 1.05:
                power = params["modes"][a.mode]["side_power"]
                rates[fast] = min(rates[fast], rates[slow] * min(1.0, (b.size / a.size) ** power))
    primary = {tasks[i].src: i for i in rates if tasks[i].mode == "ce_push"}
    if len(primary) < 2:
        return
    targets = Counter(tasks[i].dst for i in primary.values())
    for i in rates:
        f = tasks[i]
        if f.mode == "sm_push" and f.src in primary:
            j = primary[f.src]
            if f.dst != tasks[j].dst and targets[tasks[j].dst] > 1:
                rates[i] = min(rates[i], params["side_ratio"] * rates[j])


def _replay(params, tasks, count, coeff, priority, timing, log, legacy_gate):
    """Schedule at releases, predecessor completions, startup ends and last bytes."""
    now = 0.0
    left = [t.size * count for t in tasks]
    pending = set(range(len(tasks)))
    finish = {}
    issued = {}
    engines = defaultdict(set)
    active = set()
    until = {}
    queued = {}
    intervals = []
    tail = {}
    while pending or active:
        eligible = defaultdict(list)
        next_at = float("inf")
        for i in pending:
            f = tasks[i]
            if not all(p in finish for p in f.after):
                continue
            ready = max([f.release] + [finish[p] for p in f.after])
            if ready > now + TOL:
                next_at = min(next_at, ready)
            else:
                eligible[f.engine].append((ready, priority[i], i))
        # A later, non-overlapping release must not increase launch cost of
        # the first transfer. Count only co-ready, independent engines here.
        concurrent = defaultdict(set)
        shared = defaultdict(set)
        for key, waiting in eligible.items():
            for ready, _, i in waiting:
                f = tasks[i]
                concurrent[ready].add(f.issuer)
                shared[ready, f.mode, f.shared_end].add(key)
        for key, waiting in eligible.items():
            running = engines[key]
            for ready, _, i in sorted(waiting):
                f = tasks[i]
                p = params["modes"][f.mode]
                # For short transfers the command interval consumes the
                # overlap opportunity before two grids can share the port.
                short = timing and f.size / (1000 * p["gbps"]) < 2 * p["queued_us"]
                if len(running) >= (1 if short else p["slots"]):
                    break
                ramp = p["launch_us"]
                num_issuers = len(concurrent[ready])
                if num_issuers > 1:
                    ramp += p["two_us"] if num_issuers == 2 else p["parallel_us"]
                degree = len(shared[ready, f.mode, f.shared_end])
                if degree > 1 and not f.after:
                    # A short group pays the parallel launch floor. A longer
                    # group starts draining the port before the last arrival.
                    overlap = (degree - 1) * f.size / (1000 * p["pooled_gbps"])
                    ramp = max(p["pooled_launch_us"], ramp - overlap)
                if f.release:
                    # stagger() measures from the gate epoch, while begin is
                    # recorded later. The empty event time is only a proxy:
                    # it cannot hide more than the actual wait after dependencies.
                    credit = params["gate_us"]
                    if not legacy_gate:
                        predecessor = max((finish[k] for k in f.after), default=0.0)
                        credit = min(credit, max(0.0, f.release - predecessor))
                    ramp = max(0.0, ramp - credit)
                if key in tail and tail[key][0] >= now - TOL:
                    ramp = p["chain_us"] if tail[key][1] in f.after else p["queued_us"]
                if running:
                    ramp = max(0.0, max(until[j] for j in running) - now) + p["queued_us"]
                ramp += (count - 1) * p["stream_gap_us"]
                queued[i] = ready
                issued[i] = now
                until[i] = now + (ramp if timing else 0.0)
                running.add(i)
                active.add(i)
                pending.remove(i)
        live = []
        for i in active:
            if until[i] > now + TOL:
                next_at = min(next_at, until[i])
            else:
                live.append(i)
        rates = _share(live, coeff)
        _couple(params, tasks, rates, coeff)
        if live:
            next_at = min(next_at, now + min(left[i] / rates[i] for i in live))
        if not isfinite(next_at):
            raise ValueError("cyclic dependencies")
        if next_at <= now:
            raise ValueError("release time too large to resolve transfer")
        if log and rates:
            intervals.append(
                {
                    "start_us": now,
                    "end_us": next_at,
                    "gbps": {tasks[i].name: v / 1000 for i, v in rates.items()},
                }
            )
        for i in live:
            f = tasks[i]
            left[i] -= rates[i] * (next_at - now)
            if left[i] <= max(1e-5, rates[i] * TOL):
                finish[f.name] = next_at
                engines[f.engine].remove(i)
                active.remove(i)
                tail[f.engine] = (next_at, f.name)
        now = next_at
    events = [
        {
            "id": f.name,
            "ready_us": queued[i],
            "issue_us": issued[i],
            "data_us": until[i],
            "finish_us": finish[f.name],
        }
        for i, f in enumerate(tasks)
    ]
    return now, events, intervals


def volumes(params, tasks, count):
    layout = params["layout"]
    tx = [[0.0] * LINKS for _ in GPU]
    rx = [[0.0] * LINKS for _ in GPU]
    raw_tx = [0.0] * len(GPU)
    raw_rx = [0.0] * len(GPU)
    switches = Counter()
    for f in tasks:
        a, b, c, d = params["modes"][f.mode]["raw_ratios"]
        raw_tx[f.src] += a * f.size * count
        raw_rx[f.src] += b * f.size * count
        raw_tx[f.dst] += c * f.size * count
        raw_rx[f.dst] += d * f.size * count
        dst = path_map(layout, f.src, f.dst)
        for l, p in enumerate(f.fractions or (1 / LINKS,) * LINKS):
            amount = f.size * p * count
            tx[f.src][l] += amount
            rx[f.dst][dst[l]] += amount
            switches[layout["devices"][f.src]["links"][l]["switch"]] += amount
    return {
        "tx_bytes": tx,
        "rx_bytes": rx,
        "switch_bytes": dict(switches),
        "raw_tx_bytes": raw_tx,
        "raw_rx_bytes": raw_rx,
        "raw_note": "GPU totals extrapolated from isolated 4 x 64 MiB sweeps; not PHY bytes",
    }


def simulate(params, request, *, samples=25, seed=4820, trace=False, _legacy_gate=False):
    """Return a jointly attainable median-ranked replay, not a sum of per-flow medians."""
    tasks, count = parse_request(request)
    if type(samples) is not int or not 1 <= samples <= 1000:
        raise ValueError("samples must be in 1..1000")
    policy = request.get("arbitration", "ensemble")
    clock = request.get("timing", "events")
    if policy not in ("ensemble", "listed") or clock not in ("events", "service"):
        raise ValueError("bad arbitration or timing")
    detailed = any(f.fractions for f in tasks)
    coeff = [_resources(params, f, detailed) for f in tasks]
    lengths = Counter((f.engine, f.release, f.after) for f in tasks)

    def arbitrary(f):
        # In the two-stream CE control the first posted command consistently
        # finished first. Deeper queues and concurrent kernels did not.
        depth = lengths[f.engine, f.release, f.after]
        return depth > 1 and f.mode != "ce_pull" and not (f.mode == "ce_push" and depth == 2)

    random_order = policy == "ensemble" and any(map(arbitrary, tasks))
    rng = Random(seed)
    worlds = []
    for _ in range(samples if random_order else 1):
        order = [
            i
            if policy == "listed"
            else (f.dst + i * 1e-6 if f.mode == "ce_pull" else rng.random() if arbitrary(f) else i)
            for i, f in enumerate(tasks)
        ]
        worlds.append(
            _replay(params, tasks, count, coeff, order, clock == "events", trace, _legacy_gate)
        )
    worlds.sort(key=lambda w: w[0])
    times = [w[0] for w in worlds]
    final, events, intervals = worlds[len(worlds) // 2]
    for i, e in enumerate(events):
        f = tasks[i]
        e.update(src=f.src, dst=f.dst, mode=f.mode, bytes=f.size * count)
        ends = [w[1][i]["finish_us"] for w in worlds]
        e.update(
            median_finish_us=median(ends),
            order_p10_us=quantile(ends, 0.1),
            order_p90_us=quantile(ends, 0.9),
        )
    warnings = []
    modes = {f.mode for f in tasks}
    if clock == "events" and any(0 < f.release < 16 for f in tasks):
        warnings.append("release below 16 us: gate offset is extrapolated from empty events")
    if "ce_pull" in modes:
        warnings.append(
            "destination-stream peer copy; the effective source order and short-copy timing can vary"
        )
        if any(f.mode == "ce_pull" and f.after for f in tasks):
            warnings.append("ordered ce_pull was not measured; same-engine chains use the burst gap")
    if len(modes) > 1:
        warnings.append(
            "mixed engines: do not rely on individual finish order without explicit dependencies"
        )
        if {"ce_push", "sm_push"} <= modes:
            warnings.append(
                "shared-source coupling fitted only on four 32 MiB CE writers and one 8 MiB SM side flow"
            )
    if any(f.size < 16 or f.size % 16 or f.size > 256 * M for f in tasks):
        warnings.append("outside the aligned 16 B..256 MiB bulk sweep")
    if count != 1:
        warnings.append("burst: launch and gap time charged together; only final completion is modeled")
    if detailed:
        warnings.append(
            "tx_weights are normalized source-link loads; arbitrary layouts are extrapolations"
        )
    if clock == "service":
        warnings.append("startup-free effective service, not measured bare wire latency")
    if random_order:
        warnings.append(
            "issue order sampled; range is sensitivity to order, not a statistical confidence interval"
        )
    result = {
        "us": final,
        "goodput_gbps": sum(x.size for x in tasks) * count / (1000 * final),
        "order_samples": len(worlds),
        "order_p10_us": quantile(times, 0.1),
        "order_p90_us": quantile(times, 0.9),
        "flows": events,
        "warnings": warnings,
    }
    if trace:
        result.update(intervals=intervals, traffic=volumes(params, tasks, count))
        if any(not f.fractions for f in tasks):
            warnings.append("uniform striping assumed for flows without per-link loads or page anchors")
    return result
