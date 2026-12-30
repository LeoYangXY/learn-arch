"""Allocation-relative 256 B interleaving on the measured H20s.

The *local* ordinal is a binary digit and two ternary digits. Within a
2 MiB region the high bits of the backing allocation appear as a small
set of per-page constants, identified by five measured ordinal values.
No physical addresses, privileged interfaces or pointer values are used.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from random import Random

from . import fabric, striping
from .records import rows
from .striping import CHUNKS, UNIT_KIB, WIDTH, decode
from .workloads import GPU, MODES, PAIRS, M, flow

SEEDS = (0, 4, 8, 16, 64)  # 256 byte units, not byte offsets
HIGH = (0xED2, 0xC94, 0x558, 0x7A0)
MIDDLE = (0xBDA, 0x27D)
PARITY = 0x1A69
PAGES = 32
FIT_PAIRS = ((0, 1), (0, 4))


def _spectrum(values):
    """Coefficients of signed bit parities mod 3 on the 4096 sector pairs.

    The sum/difference transform is its own inverse here (4096 = 1 mod 3).
    A signed parity is 1 if the selected bits have even parity, else -1.
    """
    coeff = values[:]
    step = 1
    while step < len(coeff):
        for i in range(0, len(coeff), step * 2):
            for j in range(i, i + step):
                a, b = coeff[j], coeff[j + step]
                coeff[j], coeff[j + step] = (a + b) % 3, (a - b) % 3
        step *= 2
    return {mask: weight for mask, weight in enumerate(coeff) if weight and mask}


def derive(links):
    """Reproduce the masks from the *discovery* allocation only."""
    if len(links) != CHUNKS:
        raise ValueError("expected an entire 2 MiB region")
    parity = sum(1 << bit for bit in range(13) if (links[1 << bit] ^ links[0]) & 1)
    if any((links[i] ^ links[i + 1]) != 1 for i in range(0, CHUNKS, 2)):
        raise ValueError("observed ports do not form pairs")
    result = {"parity": parity}
    for name, radix in [("high", 6), ("middle", 2)]:
        terms = _spectrum([(x // radix) % 3 for x in links[::2]])
        plain = [m for m in terms if m.bit_count() == 1]
        # A numeric bit with value m contributes m mod 3. The other
        # terms fold several bits and the sign may change with backing.
        if any(terms[m] != m % 3 for m in plain):
            raise ValueError("linear part of the interleaving rule changed")
        result[name] = (sum(plain), sorted(set(terms) - set(plain)))
    return result


def _parity(x, mask):
    return (x & mask).bit_count() & 1


@dataclass(frozen=True)
class Page:
    base: int
    high: tuple
    middle: tuple

    @classmethod
    def fit(cls, values):
        if (
            not isinstance(values, (list, tuple))
            or len(values) != 5
            or any(type(v) is not int or not 0 <= v < 18 for v in values)
        ):
            raise ValueError("anchors must be five measured requester link ordinals in 0..17")
        h, m = values[0] // 6, values[0] // 2 % 3
        upper = tuple((v // 6 - h) % 3 for v in values[1:])
        lower = tuple((v // 2 - m - ((i >> 1) & 0xFFC)) % 3 for i, v in zip(SEEDS[1:3], values[1:3]))
        page = cls(values[0], upper, lower)
        if 0 in upper + lower or any(page.link(i) != v for i, v in zip(SEEDS, values)):
            raise ValueError("inconsistent anchors: check page alignment and requester side")
        return page

    def link(self, i):
        if type(i) is not int or i not in range(CHUNKS):
            raise ValueError("chunk must lie inside a single measured 2 MiB region")
        x = i >> 1
        h = self.base // 6 + (x & 0xF81) + sum(v * _parity(x, k) for v, k in zip(self.high, HIGH))
        m = (
            self.base // 2 % 3
            + (x & 0xFFC)
            + sum(v * _parity(x, k) for v, k in zip(self.middle, MIDDLE))
        )
        p = (self.base & 1) ^ _parity(i, PARITY)
        return 6 * (h % 3) + 2 * (m % 3) + p


def discover(folder):
    paths, _ = striping.port_map(folder)
    links = [r for _, r in paths]
    if derive(links) != {
        "parity": PARITY,
        "high": (0xF81, sorted(HIGH)),
        "middle": (0xFFC, sorted(MIDDLE)),
    }:
        raise ValueError("address selection differs from the measured H20s")
    anchors = [links[i] for i in SEEDS]
    page = Page.fit(anchors)
    if any(page.link(i) != v for i, v in enumerate(links)):
        raise ValueError("address rule does not reconstruct the discovery allocation")
    return anchors


def _colors(folder):
    for record in rows(folder, "colors"):
        yield (
            (record["buffer"], record["memory"], record["page"]),
            Page.fit(decode(record["anchors"]["rx"], len(SEEDS))),
        )


def _histogram(page, offset, size):
    if (
        any(type(x) is not int or x % WIDTH for x in (offset, size))
        or offset < 0
        or size <= 0
        or offset + size > 2 * M
    ):
        raise ValueError("expected whole 256 B chunks within one aligned 2 MiB page")
    counts = Counter(page.link(i) for i in range(offset // WIDTH, (offset + size) // WIDTH))
    return [WIDTH * counts[i] for i in range(18)]


def distribute(layout, bins, side, src, dst):
    """Given one end of a point-to-point transfer, reconstruct the other."""
    if any(type(g) is not int or g not in GPU for g in (src, dst)) or src == dst:
        raise ValueError("expected distinct GPU ordinals")
    other = [0] * 18
    for x, y in enumerate(fabric.path_map(layout, src, dst)):
        if side == "tx":
            other[y] = bins[x]
        else:
            other[x] = bins[y]
    return (bins, other) if side == "tx" else (other, bins)


def _candidates(layout, colors, c):
    for buf in ("input", "output"):
        g = c["src"] if buf == "input" else c["dst"]
        addr = c[buf + "_offset"]
        page = colors[buf, g, addr // (2 * M)]
        bins = _histogram(page, addr % (2 * M), c["bytes"])
        for side in ("tx", "rx"):
            tx, rx = distribute(layout, bins, side, c["src"], c["dst"])
            error = sum(
                abs(b * c["count"] - k * 1024)
                for values, name in ((tx, "tx"), (rx, "rx"))
                for b, k in zip(values, c[name])
            )
            yield (buf, side), error


def calibrate(layout, folder):
    # Four candidate selectors per mode. Keep the packet direction
    # separate from which buffer's physical placement predicts it.
    colors = dict(_colors(folder))
    errors = {m: Counter() for m in MODES}
    for c in rows(folder, "address_routes"):
        if (c["src"], c["dst"]) in FIT_PAIRS:
            errors[c["mode"]].update(dict(_candidates(layout, colors, c)))
    selectors = {}
    for mode, totals in errors.items():
        best, second, *_ = sorted(totals, key=totals.get)
        if totals[best] == totals[second]:
            raise ValueError(f"ambiguous address selector for {mode}")
        selectors[mode] = {"buffer": best[0], "side": best[1]}
    return {"anchors": discover(folder), "selectors": selectors}


def predict(layout, params, q):
    mode = q["mode"]
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    rule = params["selectors"][mode]
    page = Page.fit(q["anchors"])
    bins = _histogram(page, q["offset_bytes"], q.get("bytes", WIDTH))
    tx, rx = distribute(layout, bins, rule["side"], q["src"], q["dst"])
    return dict(**rule, tx_bytes=tx, rx_bytes=rx)


def audit(layout, params, folder):
    summary = Counter()
    colors = dict(_colors(folder))
    for c in rows(folder, "colors"):
        s, d = c["memory"], c["reader"]
        mapping = fabric.path_map(layout, d, s)
        key = c["buffer"], s, c["page"]
        page = colors[key]
        summary["pages"] += 1
        summary["anchor_chunks"] += len(SEEDS)
        for b in c["checks"]:
            n = len(b["indices"])
            for i, x, y in zip(b["indices"], decode(b["tx"], n), decode(b["rx"], n)):
                r = page.link(i)
                summary["tested_chunks"] += 1
                summary["wrong_chunks"] += int(y != r or x != mapping[r])
    modes = {m: Counter() for m in MODES}
    for c in rows(folder, "address_routes"):
        if (c["src"], c["dst"]) in FIT_PAIRS:
            continue
        selector = params["selectors"][c["mode"]]
        actual_error = dict(_candidates(layout, colors, c))[selector["buffer"], selector["side"]]
        m = modes[c["mode"]]
        m["batches"] += 1
        m["mismatches"] += int(actual_error != 0)
        m["sum_abs_bytes"] += actual_error
        m["total_both_ends_bytes"] += 2 * c["count"] * c["bytes"]
    return dict(summary, by_mode={k: dict(v) for k, v in modes.items()})


def acquire(t, watch, args):
    from .board import delta
    from .capture import records

    rng = Random(args.seed + 351)

    def snap(src, dst):
        return {
            **watch.board.counters([src], {"tx": 138}, range(18)),
            **watch.board.counters([dst], {"rx": 139}, range(18)),
        }

    # Do not use any of the 40 random offsets per page for fitting. Save both
    # ends and all measured counts, including any mismatch, for offline scoring.
    candidates = [i for i in range(CHUNKS) if i not in SEEDS]
    with records(args.out, "colors") as emit:
        for buf in ("input", "output"):
            t.probe_init(2 * PAGES, buf == "output")
            for src in GPU:
                dst = (src + 1) % 8
                t.probe([(src, dst, 0)], 128)
                before = snap(src, dst)
                for page in range(PAGES):
                    watch.poll(f"color:{buf}:{src}:{page}")
                    ids = rng.sample(candidates, 40)
                    batches = []
                    for indices in [SEEDS] + [ids[i : i + 10] for i in range(0, len(ids), 10)]:
                        t.probe(
                            [(src, dst, page * CHUNKS + i) for i in indices],
                            UNIT_KIB * 1024 // WIDTH,
                            True,
                        )
                        after = snap(src, dst)
                        diff = delta(before, after)
                        tx, rx = diff[src]["tx"], diff[dst]["rx"]
                        decode(tx, len(indices))
                        decode(rx, len(indices))
                        batches.append({"indices": indices, "tx": tx, "rx": rx})
                        before = after
                    emit(
                        {
                            "buffer": buf,
                            "memory": src,
                            "reader": dst,
                            "page": page,
                            "anchors": batches[0],
                            "checks": batches[1:],
                        }
                    )
                print(f"{buf}: GPU{src} {PAGES} pages", flush=True)
    t.probe_init(2, True)  # restore source/destination identities, no reallocation
    cases = list(product(PAIRS, (1, 11, 267, CHUNKS)))
    rng.shuffle(cases)
    with records(args.out, "address_routes") as emit:
        for i, ((s, d), chunks) in enumerate(cases):
            watch.poll(f"selector:{i}")
            a, b = [
                rng.randrange(PAGES) * 2 * M + rng.randrange(CHUNKS - chunks + 1) * WIDTH
                for _ in range(2)
            ]
            n = chunks * WIDTH
            count = 32 if chunks < CHUNKS else 4
            for mode in MODES:
                op = dict(flow(s, d, n, mode), src_offset=a, dst_offset=b)
                t.prepare([op])
                t.run(1)
                t.prepare([op])
                first = snap(s, d)
                us, _ = t.run(count)
                t.verify()
                diff = delta(first, snap(s, d))
                emit(
                    {
                        "src": s,
                        "dst": d,
                        "mode": mode,
                        "bytes": n,
                        "count": count,
                        "input_offset": a,
                        "output_offset": b,
                        "tx": diff[s]["tx"],
                        "rx": diff[d]["rx"],
                        "us": us[0],
                    }
                )
            if i % 48 == 0:
                print(f"address/copy {i}/{len(cases)}", flush=True)
