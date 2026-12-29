"""第 45–48 讲：追踪每块包含的贡献、争用的方向和重传的归属。

从课程根目录运行 python3 labs/45.py。纯模型，不分配张量，不测机器。
_B 是载荷字节，_us 是微秒，_GBps 是十进制 GB/s（1 GB/s = 1000 B/µs）。
"""

from collections.abc import Iterable, Iterator
from typing import NamedTuple

MB = 1_000_000


class Bounds(NamedTuple):
    total_tx_B: int
    busiest_tx_B: int
    rounds: int


def bounds(p: int, elements: int, item_B: int = 4, ports: int = 1) -> Bounds:
    """逐元素、等宽、端点单播。ports 是每轮可接收的不同来源数。"""
    if p < 2 or min(elements, item_B, ports) < 1:
        raise ValueError("至少两个 rank，元素数、宽度、端口数均为正")
    items = 2 * (p - 1) * elements
    covered, depth = 1, 0
    while covered < p:
        covered *= ports + 1
        depth += 1
    return Bounds(items * item_B, ((items + p - 1) // p) * item_B, depth)


class Move(NamedTuple):
    src: int
    dst: int
    blocks: range
    reduce: bool  # True 合并互不相交的贡献，False 复制完整结果


def plan(kind: str, p: int) -> Iterator[list[Move]]:
    """每次产出一轮。每个 rank 起初持有全部 p 个等长块的本地贡献。"""
    if p < 2:
        raise ValueError("至少两个 rank")
    if kind == "ring":
        for reduce, start in ((True, 1), (False, 0)):
            for step in range(start, start + p - 1):
                moves = []
                for r in range(p):
                    block = (r - step) % p
                    moves.append(Move(r, (r + 1) % p, range(block, block + 1), reduce))
                yield moves
        return

    strides = [1 << i for i in range((p - 1).bit_length())]
    if kind == "tree":
        for d in strides:
            yield [Move(r + d, r, range(p), True) for r in range(0, p - d, 2 * d)]
        for d in reversed(strides):
            yield [Move(r, r + d, range(p), False) for r in range(0, p - d, 2 * d)]
        return
    if kind not in ("rd", "rhd", "hier") or p & (p - 1):
        raise ValueError("rd、rhd、hier 要求 rank 数是二的幂；另可选 ring、tree")
    if kind == "rd":
        for d in strides:
            yield [Move(r, r ^ d, range(p), True) for r in range(p)]
        return

    # rhd 在全体上折半；hier 在两个连续半组内折半，每人保留两块。
    width = 2 if kind == "hier" else 1
    group = p // width
    local = [d for d in strides if d < group]

    def owned(rank: int, d: int) -> range:
        lo = (rank % group // d) * d * width
        return range(lo, lo + d * width)

    for d in reversed(local):
        yield [Move(r, r ^ d, owned(r ^ d, d), True) for r in range(p)]
    if kind == "hier":
        yield [Move(r, r ^ group, owned(r, 1), True) for r in range(p)]
    for d in local:
        yield [Move(r, r ^ d, owned(r, d), False) for r in range(p)]


class Report(NamedTuple):
    rounds: int
    tx_B: tuple[int, ...]
    reduced_B: tuple[int, ...]
    cross_B: tuple[int, int]  # A→B，B→A
    time_us: float


def replay(
    p: int,
    tensor_B: int,
    rounds: Iterable[list[Move]],
    *,
    alpha_us: float = 2,
    port_GBps: float = 50,
    reduce_GBps: float = 100,
    placement: str | None = None,
    cut_GBps: float = 25,
    tiles: int = 1,
) -> Report:
    """单发单收、全双工、轮间同步；每轮等长消息共用一次启动。

    每个块用位图表示贡献者。时间是假设轮内流体共享、传输与规约
    各有一套资源的估计；没有指定 placement 时不设跨岛限速。
    """
    if p < 2 or tiles < 1 or tensor_B <= 0 or tensor_B % (p * tiles):
        raise ValueError("须能按 rank 和流水片等分正整数字节")
    if alpha_us < 0 or min(port_GBps, reduce_GBps, cut_GBps) <= 0:
        raise ValueError("启动时间不能为负，带宽必须为正")
    if placement is not None and (len(placement) != p or set(placement) != {"A", "B"}):
        raise ValueError("placement 要为每个 rank 指定 A 或 B，且两岛均非空")
    full = (1 << p) - 1
    state = [[1 << r] * p for r in range(p)]
    tx, reduced, cross = [0] * p, [0] * p, [0, 0]
    time_us = 0.0
    count = 0
    for count, moves in enumerate(rounds, 1):
        if not moves or len({(len(m.blocks), m.reduce) for m in moves}) != 1:
            raise ValueError("一轮只能有同类等长消息，且不能为空")
        size_B = len(moves[0].blocks) * (tensor_B // p)
        sent, received = set(), set()
        load = [0, 0]
        after = [row.copy() for row in state]  # 本轮刚收到的结果不能本轮再发
        for src, dst, blocks, reduce in moves:
            if not (0 <= src < p and 0 <= dst < p) or src == dst or not blocks:
                raise ValueError("无效的点对点传输")
            if src in sent or dst in received:
                raise ValueError("违反单发单收")
            sent.add(src)
            received.add(dst)
            for b in blocks:
                if not 0 <= b < p:
                    raise ValueError("块号越界")
                incoming, old = state[src][b], state[dst][b]
                if reduce and incoming & old:
                    raise ValueError("重复规约同一贡献")
                if not reduce and incoming != full:
                    raise ValueError("复制的结果尚未齐全")
                after[dst][b] = incoming | old if reduce else incoming
            tx[src] += size_B
            if reduce:
                reduced[dst] += size_B
            if placement and placement[src] != placement[dst]:
                load[0 if placement[src] == "A" else 1] += size_B
        state = after
        cross[0] += load[0]
        cross[1] += load[1]
        net_us = max(size_B / port_GBps, max(load) / cut_GBps) / 1000
        add_us = size_B / (1000 * reduce_GBps) if moves[0].reduce else 0
        time_us += alpha_us + max(net_us, add_us) + min(net_us, add_us) / tiles
    if any(mask != full for row in state for mask in row):
        raise ValueError("未完成 AllReduce")
    return Report(count, tuple(tx), tuple(reduced), tuple(cross), time_us)


def stripe(
    total_B: int, chunk_B: int, fast_GBps: float = 25, slow_GBps: float = 15,
    shared_GBps: float = float("inf"),
) -> tuple[float, int, int]:
    """枚举整块分配，返回最小的单向容量下界 (µs, 快轨 B, 慢轨 B)。"""
    if min(total_B, chunk_B, fast_GBps, slow_GBps, shared_GBps) <= 0 or total_B % chunk_B:
        raise ValueError("带宽和块长必须为正，载荷必须能整分")
    return min(
        (max(x / fast_GBps, (total_B - x) / slow_GBps, total_B / shared_GBps) / 1000,
         x, total_B - x)
        for x in range(0, total_B + 1, chunk_B)
    )


class Slot:
    """一个整数聚合槽。教学版使用完整代号，只保留上一代结果。"""

    def __init__(self, workers: int):
        if workers < 2:
            raise ValueError("至少两个参与者")
        self.workers = workers
        self.epoch = self.seen = self.total = 0
        self.previous: int | None = None

    def push(self, rank: int, epoch: int, value: int) -> tuple[str, int | None]:
        if not 0 <= rank < self.workers or epoch < 0:
            raise ValueError("无效身份或代号")
        if epoch == self.epoch - 1:
            return "unicast", self.previous
        if epoch != self.epoch:
            raise ValueError("超出重放窗口")
        if self.seen & (1 << rank):
            return "duplicate", None
        self.seen |= 1 << rank
        self.total += value
        if self.seen != (1 << self.workers) - 1:
            return "wait", None
        self.previous = self.total
        self.epoch += 1
        self.seen = self.total = 0
        return "multicast", self.previous


def main() -> None:
    print("模型：单向 50 GB/s，规约 100 GB/s，启动 2 µs，跨岛每方向 25 GB/s")
    print("45 | 8 rank，8 MB：", bounds(8, 2_000_000))
    for size in (32_000, 8 * MB):
        for kind in ("rd", "tree", "ring", "rhd"):
            r = replay(8, size, plan(kind, 8))
            print(f"46 | {size} B {kind:4} {r.rounds:2} 轮，总发送 {sum(r.tx_B)} B，"
                  f"最忙发送 {max(r.tx_B)} B，{r.time_us:.2f} µs")
    piped = replay(8, 8 * MB, plan("ring", 8), tiles=4)
    print(f"46 | 环每步分四片：{piped.time_us:.2f} µs")
    for layout in ("AAAABBBB", "ABABABAB"):
        for kind in ("ring", "rhd", "hier"):
            r = replay(8, 8 * MB, plan(kind, 8), placement=layout)
            print(f"47 | {layout} {kind:4} A→B/B→A {r.cross_B} B，{r.time_us:.2f} µs")
    for chunk, shared in ((2, float("inf")), (1, float("inf")), (1, 32)):
        t, a, b = stripe(8 * MB, chunk * MB, shared_GBps=shared)
        print(f"47 | 块 {chunk} MB，共享 {shared} GB/s，快/慢 {a}/{b} B，下界 {t:.2f} µs")
    slot = Slot(3)
    for packet in ((0, 0, 2), (1, 0, 5), (0, 0, 2), (2, 0, 11),
                   (0, 1, 3), (2, 1, 9), (1, 0, 5), (1, 1, 4)):
        print("48 | (rank, 代, 值)", packet, "→", slot.push(*packet))


if __name__ == "__main__":
    main()
