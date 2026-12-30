"""End-to-end check: from page anchors and indices to port counts and timing."""

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from random import Random

from . import collision, fabric
from .addressing import SEEDS, Page
from .records import health, rows
from .striping import CHUNKS, UNIT_KIB, WIDTH, decode
from .workloads import GPU, PAIRS


def predict(p, q):
    passes = q["passes"]
    if type(passes) is not int or not 1 <= passes <= 4096 or not isinstance(q["flows"], list):
        raise ValueError("expected 1..4096 passes and an array of indexed gathers")
    layout = p["fabric"]["layout"]
    paths = []
    for f in q["flows"]:
        if not isinstance(f, dict) or set(f) != {"src", "dst", "anchors", "indices"}:
            raise ValueError("each indexed flow needs src, dst, anchors and indices")
        s, d, indices = f["src"], f["dst"], f["indices"]
        if (
            any(type(i) is not int or i not in GPU for i in (s, d))
            or s == d
            or not isinstance(indices, list)
            or not indices
        ):
            raise ValueError("expected distinct GPU ordinals and a nonempty list of indices")
        page = Page.fit(f["anchors"])
        inverse = fabric.path_map(layout, d, s)
        for y, n in Counter(page.link(i) for i in indices).items():
            paths.append({"src": s, "dst": d, "link": inverse[y], "bytes": n * WIDTH * passes})
    result = collision.predict(layout, p["collision"], paths)
    largest = max(sum(v) for side in ("tx_bytes", "rx_bytes") for v in result[side].values())
    result["endpoint_us"] = largest / (1000 * p["striping"]["aggregate_gbps"])
    result["port_us"] = result["us"] - p["collision"]["launch_us"]
    result["us"] = p["collision"]["launch_us"] + max(result["port_us"], result["endpoint_us"])
    result["range_note"] = (
        "interleaved remote reads, one grid per receiver; no launch-order or cache model"
    )
    return result


def _cases(layout, anchors, seed):
    rng = Random(seed)
    pool = {s: [[] for _ in range(18)] for s in GPU}
    for s in GPU:
        page = Page.fit(anchors[s])
        for i in range(CHUNKS):
            if i not in SEEDS:
                pool[s][page.link(i)].append(i)

    def stream(s, d, indices):
        return {"src": s, "dst": d, "anchors": anchors[s], "indices": indices}

    def batch(name, flows, passes=384):
        return name, {"kind": "indexed", "flows": flows, "passes": passes}

    # Natural and uneven traffic. None of the address calibration probes
    # are used for the timed requests.
    for stride in (1, 2, 3, 7, 16, 64, 127, 512):
        for s, d in rng.sample(PAIRS, 4):
            start = rng.randrange(65, CHUNKS)
            indices = [(start + stride * i) % CHUNKS for i in range(288)]
            indices = [i if i not in SEEDS else i + 128 for i in indices]
            yield batch("stride", [stream(s, d, indices)])
    for fraction in (0.13, 0.23, 0.38, 0.59, 0.83):
        for s, d in rng.sample(PAIRS, 4):
            hot = rng.randrange(18)
            n = round(fraction * 288)
            indices = rng.sample(pool[s][hot], n) + rng.sample(
                [i for y in range(18) if y != hot for i in pool[s][y]], 288 - n
            )
            rng.shuffle(indices)
            yield batch("biased", [stream(s, d, indices)])
    for n in (2, 3, 5, 7):
        for family in ("incast", "fanout"):
            for distinct in (1, 2, n):
                actor, *peers = rng.sample(list(GPU), n + 1)
                columns = rng.sample(range(18), distinct)
                flows = []
                for j, other in enumerate(peers):
                    s, d = (other, actor) if family == "incast" else (actor, other)
                    rx = layout["ports"][d][columns[j % distinct]]
                    flows.append(stream(s, d, rng.sample(pool[s][rx], rng.choice((48, 72, 108, 132)))))
                yield batch(family, flows)
    for n in (1, 2, 4, 7, 18):
        for trial in range(4):
            flows = []
            columns = rng.sample(range(18), n)
            for s, d in PAIRS:
                if n == 18:
                    indices = rng.sample(range(65, CHUNKS), 56)
                else:
                    # Same canonical path for the two opposite directions in
                    # even trials. Odd trials vary which opposite ports overlap.
                    col = columns[(s + d if trial % 2 == 0 else s + 2 * d) % n]
                    indices = rng.sample(pool[s][layout["ports"][d][col]], 56)
                flows.append(stream(s, d, indices))
            yield batch("full_random" if n == 18 else "full_pinned", flows, 256)


def _update(signature, q, result):
    values = [q, round(result["us"], 5), result["tx_bytes"], result["rx_bytes"]]
    signature.update(json.dumps(values, sort_keys=True, separators=(",", ":")).encode())


def acquire(t, watch, args):
    from .board import delta
    from .capture import records
    from .model import digest, load

    path = args.profile or args.out / "profile.json"
    p = load(path)
    rng = Random(args.seed + 83)
    pages = rng.sample(range(32), 8)
    t.probe_init(64)
    anchors = []
    with records(args.out, "replay_anchors") as emit:
        for s in GPU:
            d = (s + 3) % 8
            req = [(s, d, pages[s] * CHUNKS + i) for i in SEEDS]
            t.probe(req, 128)
            before = watch.board.counters([d], {"rx": 139}, range(18))
            t.probe(req, UNIT_KIB * 1024 // WIDTH, True)
            after = watch.board.counters([d], {"rx": 139}, range(18))
            rx = delta(before, after)[d]["rx"]
            anchors.append(decode(rx, len(SEEDS)))
            emit({"src": s, "dst": d, "page": pages[s], "rx": rx})
    cases = list(_cases(p["fabric"]["layout"], anchors, args.seed))
    rng.shuffle(cases)
    signature = hashlib.sha256()
    for _, q in cases:
        _update(signature, q, predict(p, q))
    forecast = {
        "profile_sha256": digest(path),
        "predictions_sha256": signature.hexdigest(),
        "cases": len(cases),
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(f"indexed forecast: {forecast}", flush=True)
    with records(args.out, "replay") as emit:
        for seq, (family, q) in enumerate(cases):
            watch.poll(f"trace:{seq}")
            # Interleave each destination grid by round; shorter streams drain first.
            flows = q["flows"]
            req = [
                (f["src"], f["dst"], pages[f["src"]] * CHUNKS + f["indices"][j])
                for j in range(max(len(f["indices"]) for f in flows))
                for f in flows
                if j < len(f["indices"])
            ]
            for _ in range(3):
                t.probe(req, q["passes"])
            gpus = {g for s, d, _ in req for g in (s, d)}
            before = watch.board.counters(gpus, {"tx": 138, "rx": 139}, range(18))
            times = [t.probe(req, q["passes"]) for _ in range(args.trials)]
            after = watch.board.counters(gpus, {"tx": 138, "rx": 139}, range(18))
            emit({"seq": seq, "family": family, "query": q, "us": times, "kib": delta(before, after)})
    return forecast


def validate(p, folder, profile_sha256):
    forecast = health(folder, "replay")["forecast"]
    signature = hashlib.sha256()
    anchors = {b["src"]: decode(b["rx"], len(SEEDS)) for b in rows(folder, "replay_anchors")}
    records, errors = [], []
    for c in rows(folder, "replay"):
        q = c["query"]
        if any(anchors[f["src"]] != f["anchors"] for f in q["flows"]):
            raise ValueError("replay does not use its recorded anchors")
        result = predict(p, q)
        _update(signature, q, result)
        for g, counts in c["kib"].items():
            for side in ("tx", "rx"):
                predicted = result[side + "_bytes"].get(int(g), [0] * 18)
                errors.extend(
                    abs(b * len(c["us"]) - k * 1024)
                    for b, k in zip(predicted, counts[side], strict=True)
                )
        records.append(
            {
                "family": "indexed_" + c["family"],
                "label": f"replay:{c['seq']}",
                "actual_us": collision.completion(c),
                "pred_us": result["us"],
            }
        )
    if (
        forecast["profile_sha256"] != profile_sha256
        or signature.hexdigest() != forecast["predictions_sha256"]
        or forecast["cases"] != len(records)
    ):
        raise ValueError("indexed forecast changed")
    return records, {
        "n": len(errors),
        "max_abs_bytes": max(errors),
        "wrong": sum(e != 0 for e in errors),
        "forecast": forecast,
    }
