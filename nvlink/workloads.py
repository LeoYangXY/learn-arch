"""Reproducible H20 experiment matrix. Split by geometry, not by repetition."""

from itertools import product
from random import Random

K = 1024
M = K * K
GPU = range(8)
MODES = ("ce_push", "ce_pull", "sm_push", "sm_pull")
PAIRS = [(x, y) for x in GPU for y in GPU if x != y]
# A directed perfect matching held out from the isolated point-to-point timing fit.
UNSEEN = [(i, (i + 3) % 8) for i in GPU]
ANCHORS = [(0, 1), (1, 0), (0, 4), (4, 0), (6, 7)]


def flow(src, dst, size, mode="ce_push", delay=0):
    op = {"src": src, "dst": dst, "bytes": size, "mode": mode}
    if delay:
        op["release_us"] = delay
    return op


def batch(family, flows, count=1):
    return {"family": family, "flows": flows, "count": count}


def repeats(size):
    # A separate stream-throughput experiment, not N independent latency samples.
    return max(4, min(64, (32 * M) // size))


def regular(mode, size, holdout):
    groups = [3, 5, 6] if holdout else [2, 4, 7]
    order = [3, 6, 0, 5, 2, 7, 1, 4] if holdout else list(GPU)
    for degree in groups:
        pairs = [(order[j], order[-1]) for j in range(degree)]
        yield batch("incast", [flow(a, b, size, mode) for a, b in pairs])
        yield batch("fanout", [flow(b, a, size, mode) for a, b in pairs])
    n_pairs = [3] if holdout else [1, 2, 4]
    for n in n_pairs:
        pairs = [(order[j], order[j + 4]) for j in range(n)]
        if n > 1:
            yield batch("parallel", [flow(a, b, size, mode) for a, b in pairs])
        yield batch("duplex", [flow(a, b, size, mode) for x, y in pairs for a, b in [(x, y), (y, x)]])
    for n in [5, 7] if holdout else [3, 4, 8]:
        yield batch("ring", [flow(order[j], order[(j + 1) % n], size, mode) for j in range(n)])
    for n in [5, 7] if holdout else [3, 4, 8]:
        yield batch(
            "alltoall",
            [
                flow(order[j], order[(j + step) % n], size, mode)
                for step in range(1, n)
                for j in range(n)
            ],
        )


def interference(holdout):
    # Congested sink and a side path: sharing an initiator vs not sharing one.
    shared, sink, side = (2, 4, 7) if holdout else (5, 7, 6)
    extras = [i for i in GPU if i not in (shared, sink, side)]
    for size, degree in product(
        ([12 * M, 48 * M] if holdout else [8 * M, 32 * M]), ([3, 5] if holdout else [1, 2, 4, 6])
    ):
        primary = [flow(g, sink, size) for g in [shared] + extras[: degree - 1]]
        yield batch("shared_side", primary + [flow(shared, side, size, "sm_push")])
        if degree <= len(extras):
            yield batch("independent_side", primary + [flow(extras[-1], side, size, "sm_push")])
    for mode, size in product(MODES, ([6 * M, 24 * M] if holdout else [4 * M, 16 * M])):
        for degree in [3, 5] if holdout else [2, 4, 6]:
            actors = [shared] + extras[: degree - 1]
            sizes = [size * (1 + (j * 3 % 5)) / 2 for j in range(degree)]
            pairs = [flow(x, sink, int(s), mode) for x, s in zip(actors, sizes)]
            yield batch("skew", pairs)
            yield batch("skew_out", [flow(sink, x, int(s), mode) for x, s in zip(actors, sizes)])
            yield batch(
                "stagger",
                [flow(x, sink, size, mode, 20 * j if holdout else 16 * j) for j, x in enumerate(actors)],
            )


def ordered_case(mode, size, order, schedule, rng):
    """Same permutations/bytes, different actor-local command order."""
    work = []
    for i, actor in enumerate(order):
        peers = order[i + 1 :] + order[:i]
        if schedule == "column":
            peers.sort()
        elif schedule == "shuffle":
            rng.shuffle(peers)
        for j, peer in enumerate(peers):
            a, b = (peer, actor) if mode.endswith("pull") else (actor, peer)
            item = flow(a, b, size, mode)
            item["id"] = str(len(work))
            if j:
                item["after"] = [str(len(work) - 1)]
            work.append(item)
    return dict(batch("ordered_" + schedule, work), ordered=True)


def schedules(holdout):
    rng = Random(912 if holdout else 821)
    order = [7, 0, 5, 2, 6, 4, 1, 3] if holdout else list(GPU)
    for mode, n, size in product(
        ("ce_push", "sm_push", "sm_pull"),
        (5, 7) if holdout else (3, 4, 8),
        (384 * K, 3 * M, 12 * M, 24 * M) if holdout else (256 * K, 2 * M, 16 * M, 32 * M),
    ):
        for schedule in ("rotate", "column", "shuffle"):
            yield ordered_case(mode, size, order[:n], schedule, rng)
    for side in (0, 1):
        for delay in [32, 124, 300] if holdout else [0, 40, 120, 240, 480, 700]:
            size = 24 * M if holdout else 32 * M
            primary = [flow(i, 7, size) for i in [0, 1, 2, 5]]
            extra = flow(5 if side else 4, 6, 8 * M, "sm_push", delay)
            yield batch("coupled_delay" if side else "control_delay", primary + [extra])


def pressure(holdout):
    # Two *different* destinations share one SM issuer. Reverse all arrows
    # for pull, so the contended resource becomes the memory-side TX port.
    source, sink, other = (3, 6, 0) if holdout else (5, 7, 6)
    remaining = [g for g in GPU if g not in (source, sink, other)]
    for mode in ("sm_push", "sm_pull"):

        def emit(i, j, n, mode=mode):
            return flow(i, j, n, mode) if mode == "sm_push" else flow(j, i, n, mode)

        for degree in (3, 5) if holdout else (1, 2, 4, 6):
            for size in (
                (3 * M, 12 * M, 24 * M) if holdout else (256 * K, M, 2 * M, 4 * M, 16 * M, 32 * M)
            ):
                primary = [emit(i, sink, size) for i in [source] + remaining[: degree - 1]]
                for fraction in (1, 4):
                    side = emit(source, other, size // fraction)
                    yield batch("sm_coupled", primary + [side])
                    if degree <= 5:
                        yield batch(
                            "sm_control", primary + [emit(remaining[-1], other, size // fraction)]
                        )


def stress():
    """All eight GPUs, all 56 directed transfers, never used for calibration."""
    rng = Random(38181)
    order = [5, 1, 6, 3, 0, 7, 4, 2]
    for size in (160 * K, 1536 * K, 7 * M, 19 * M, 28 * M):
        for mode in MODES:
            peers = [(a, order[(j + step) % 8]) for step in range(1, 8) for j, a in enumerate(order)]
            yield batch("full_unordered", [flow(a, b, size, mode) for a, b in peers])
            if mode != "ce_pull":
                for schedule in ("rotate", "column", "shuffle"):
                    yield ordered_case(mode, size, order, schedule, rng)
    # Ramp-up and highly uneven sizes; no two-way dependency barriers.
    for n in range(12):
        pairs = rng.sample(PAIRS, len(PAIRS))
        sizes = [rng.choice([128 * K, 512 * K, M, 4 * M, 6 * M, 11 * M, 23 * M]) for _ in pairs]
        delays = [rng.randrange(0, 125) for _ in GPU]
        for mode in ("ce_push", "sm_push", "sm_pull", "mixed"):
            modes = [rng.choice(MODES) if mode == "mixed" else mode for _ in pairs]
            flows = [
                flow(a, b, s, m, delays[b if m.endswith("pull") else a] if n % 2 else 0)
                for (a, b), s, m in zip(pairs, sizes, modes)
            ]
            yield batch("full_delayed" if n % 2 else "full_uneven", flows)


def bulk_cases(stage):
    if stage == "quick":
        for m in MODES:
            yield batch("single", [flow(0, 1, 256 * K, m)])
            yield batch("duplex", [flow(0, 1, 8 * M, m), flow(1, 0, 8 * M, m)])
            yield batch("alltoall", [flow(i, j, M, m) for i, j in PAIRS])
        return
    if stage == "train":
        for mode in MODES:
            for a, b in PAIRS:
                if (a, b) in UNSEEN:
                    continue
                sizes = [4 * K, 256 * K, 4 * M, 32 * M, 128 * M]
                if (a, b) in ANCHORS:
                    sizes = [1 << i for i in range(4, 29)]
                for size in sizes:
                    yield batch("single", [flow(a, b, size, mode)])
                    if (a, b) in ANCHORS:
                        yield batch("train_stream", [flow(a, b, size, mode)], repeats(size))
            for size in (64 * K, M, 4 * M, 16 * M, 32 * M):
                yield from regular(mode, size, False)
        yield from interference(False)
    elif stage == "schedule":
        yield from schedules(False)
    elif stage == "pressure":
        yield from pressure(False)
    elif stage == "stress":
        yield from stress()
    elif stage == "test":
        for mode in MODES:
            for a, b in UNSEEN:
                for size in (
                    48,
                    768,
                    6 * K,
                    96 * K,
                    384 * K,
                    1536 * K,
                    6 * M,
                    12 * M,
                    48 * M,
                    96 * M,
                    192 * M,
                ):
                    yield batch("unseen_pair", [flow(a, b, size, mode)])
                    if a in (1, 3, 4, 7):
                        yield batch("test_stream", [flow(a, b, size, mode)], repeats(size))
            for size in (192 * K, 768 * K, 3 * M, 12 * M, 24 * M):
                yield from regular(mode, size, True)
        yield from interference(True)
        yield from schedules(True)
        yield from pressure(True)
        # Simultaneous irregular matrices, with no symmetry or equal-share assumption.
        rng = Random(4108)
        for mode in MODES:
            for n in (5, 11, 17, 27):
                for _ in range(3):
                    pairs = rng.sample(PAIRS, n)
                    yield batch(
                        "matrix", [flow(i, j, rng.choice([3, 5, 8, 13, 21]) * M, mode) for i, j in pairs]
                    )
    else:
        raise ValueError(stage)


def accesses(quick=False):
    """One row = one warp. Stride and lane pitch vary independently."""
    for op in ("load", "store", "atomic"):
        for lanes in (
            [1, 32] if quick else [1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 20, 24, 25, 28, 31, 32]
        ):
            yield (
                "lanes",
                {
                    "op": op,
                    "actor": 0,
                    "peer": 1,
                    "rows": 131072,
                    "lanes": lanes,
                    "stride_bytes": 256,
                    "pitch_words": 1,
                    "iterations": 2,
                },
            )
        if quick:
            continue
        for gap in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32]:
            yield (
                "pitch",
                {
                    "op": op,
                    "actor": 0,
                    "peer": 1,
                    "rows": 32768,
                    "lanes": 32,
                    "stride_bytes": 128 * gap,
                    "pitch_words": gap,
                    "iterations": 4,
                },
            )
        for offset in [
            0,
            4,
            8,
            12,
            16,
            20,
            24,
            28,
            32,
            48,
            60,
            64,
            80,
            96,
            112,
            120,
            124,
            128,
            192,
            224,
            252,
            256,
        ]:
            yield (
                "align",
                {
                    "op": op,
                    "actor": 0,
                    "peer": 1,
                    "rows": 65536,
                    "lanes": 32,
                    "stride_bytes": 256,
                    "pitch_words": 1,
                    "offset_bytes": offset,
                    "iterations": 4,
                },
            )
        for blocks, ilp in product(
            [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 78, 96, 128, 156, 234, 312, 468, 624, 1024], [1, 4, 8]
        ):
            yield (
                "window",
                {
                    "op": op,
                    "actor": 0,
                    "peer": 1,
                    "rows": 131072,
                    "lanes": 32,
                    "stride_bytes": 128,
                    "pitch_words": 1,
                    "blocks": blocks,
                    "ilp": ilp,
                },
            )
        for stride in [
            128,
            256,
            384,
            512,
            640,
            768,
            1024,
            2048,
            4096,
            8192,
            16384,
            32768,
            65536,
            131072,
        ]:
            rows = min(131072, (128 * M) // stride)
            yield (
                "stride",
                {
                    "op": op,
                    "actor": 0,
                    "peer": 1,
                    "rows": rows,
                    "lanes": 32,
                    "stride_bytes": stride,
                    "pitch_words": 1,
                    "iterations": 131072 // rows,
                },
            )


def tags(quick=False):
    # Kept within one allocation: CUDA does not expose the physical frame hash.
    if quick:
        for op in ("store", "load"):
            for offset in (0, 32, 128, 224, 256, 512, 768):
                yield op, 0, 1, offset
        return
    for op in ("store", "load"):
        for offset in range(0, 4096, 32):
            yield op, 0, 1, offset
        for page in (1, 2, 5, 17):
            for offset in range(0, 4096, 256):
                yield op, 0, 1, 2 * M * page + offset
    for offset in range(4096, 64 * K, 256):
        yield "store", 0, 1, offset
    for page in range(64):
        yield "store", 0, 1, 2 * M * page
    for i, j in [(1, 0), (0, 4), (4, 0), (2, 1)]:
        for pos in range(0, 8192, 256):
            yield "store", i, j, pos
    for offset in range(0, 8192, 256):
        yield "store", 0, 1, offset  # late repeat, same buffer
