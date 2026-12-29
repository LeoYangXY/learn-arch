"""第 29–32 讲：枚举交接协议的反例。Python 3.10+，不调用 CUDA。

枚举的是抽象观察点或协议步骤，不是指令执行顺序。输出的反例条数没有
概率含义；模型没有定义 C++ 数据竞争、非法 PTX 或真实网络的行为。
"""

from collections import Counter, deque
from itertools import permutations
from typing import NamedTuple


def handoffs(covered: str = "XY", *, ack: bool = True) -> dict[tuple[int, int], str]:
    """每个读数保留一个证据串。两字段初值 0，发布版本 1，复用写入版本 2。

    X/Y：对应字段的版本 1 对读者可见；B：读者认出本轮门铃；
    x/y：读者依次取样；U：两个字段同时被下一轮覆盖（简化）。
    covered 是协议保证在 B 处已可见的字段集合，ack 禁止过早覆盖。
    """
    if not set(covered) <= {"X", "Y"}:
        raise ValueError("covered 只能含 X、Y")
    witnesses = {}
    for events in permutations("BxyXYU"):
        pos = {event: i for i, event in enumerate(events)}
        if not pos["B"] < pos["x"] < pos["y"]:
            continue
        if any(pos[part] > pos["B"] for part in covered):
            continue
        # 即使删掉 ACK，也让下一版等第一版写完、门铃被看见后才覆盖。
        if max(pos["X"], pos["Y"], pos["B"]) > pos["U"]:
            continue
        if ack and pos["y"] > pos["U"]:
            continue

        def sample(read: str) -> int:
            if pos["U"] < pos[read]:
                return 2
            return int(pos[read.upper()] < pos[read])

        witnesses.setdefault((sample("x"), sample("y")), "".join(events))
    return witnesses


TILE_BYTES = 4096


class Phase(NamedTuple):
    balances: tuple[tuple[int, int], ...]  # 初值及每一步的 (待到人数, tx 字节余额)
    outcome: str


def phase(expected_bytes: int, events: str) -> Phase:
    """两笔搬运都已发出。A 是 arrive.expect_tx，K/V 是各自的完成回报。

    只记到首次满足翻相条件；错账只用于诊断，不模拟非法用法的硬件后果。
    """
    if sorted(events) != ["A", "K", "V"] or not 1 <= expected_bytes < 2**20:
        raise ValueError("需要 A、K、V 各一次，且预期字节数在本模型范围内")
    pending, tx = 1, 0
    balances = [(pending, tx)]
    for step, event in enumerate(events, start=1):
        if event == "A":
            tx += expected_bytes
            pending -= 1
        else:
            tx -= TILE_BYTES
        balances.append((pending, tx))
        if pending == tx == 0:
            return Phase(tuple(balances), "ready" if step == len(events) else "early")
    return Phase(tuple(balances), "stuck")


def pipeline_cycles(tiles: int, slots: int, load: int, compute: int) -> int:
    """单搬运器、单计算器，耗时和返回值均为周期数；按序使用环形槽。"""
    if tiles < 0 or min(slots, load, compute) <= 0:
        raise ValueError("块数须非负，槽数与耗时须为正")
    free = [0] * slots
    loaded = done = 0
    for i in range(tiles):
        slot = i % slots
        loaded = max(loaded, free[slot]) + load
        done = max(loaded, done) + compute
        free[slot] = done
    return done


# CUDA Runtime 13.0 的写入排序与 flush 范围枚举值；不是延迟或带宽。
OWNER, ALL_DEVICES = 100, 200


def rdma_path(*, at_bar: bool, native: int, scope: int, host_flush: bool) -> str:
    """已正确注册的入站 GPUDirect RDMA；随后由接收 CPU 提交依赖工作。

    at_bar 表示传输层已向该 CPU 证明本轮写到达 BAR，不是仅已提交。
    只考虑原生排序和 host flush；fallback 表示本方案不能直接放行。
    """
    if native not in (0, OWNER, ALL_DEVICES) or scope not in (OWNER, ALL_DEVICES):
        raise ValueError("未知的排序能力或观察范围")
    if not at_bar:
        return "wait_transport"
    if native >= scope:
        return "native"
    return "host_flush" if host_flush else "fallback"


Counts = tuple[int, int, int, int]  # 已投递、已可读、已消费、已获确认的条数


def ring_terminals(
    total: int,
    slots: int,
    batch: int = 1,
    *,
    flush_tail: bool = True,
    ack_needs_slot: bool = False,
) -> dict[Counts, str]:
    """广度优先枚举有序、无丢失、有限输入的单生产者单消费者队列。

    P/D/C 各推进一条，A 返回一批信用。每个不可再推进的计数状态保留一条
    路径。忽略空转，假设有可行步骤就终将执行某一步；不证明调度公平性。
    """
    if total < 0 or min(slots, batch) <= 0:
        raise ValueError("总条数须非负，窗口与确认批量须为正")
    start = (0, 0, 0, 0)
    queue = deque([(start, "")])
    seen = {start}
    terminals = {}
    while queue:
        state, trace = queue.popleft()
        p, d, c, a = state
        spare = p - a < slots
        moves = []
        if p < total and spare:
            moves.append(("P", (p + 1, d, c, a)))
        if d < p:
            moves.append(("D", (p, d + 1, c, a)))
        if c < d:
            moves.append(("C", (p, d, c + 1, a)))
        if not ack_needs_slot or spare:
            if c - a >= batch:
                moves.append(("A", (p, d, c, a + batch)))
            elif flush_tail and c == total and a < c:
                moves.append(("A", (p, d, c, c)))

        if not moves:
            terminals[state] = trace
        for label, nxt in moves:
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, trace + label))
    return terminals


def main() -> None:
    print("29 两个字段的读数 → 一条证据串")
    for covered, ack in [("XY", True), ("", True), ("XY", False)]:
        print(f"  {covered=}, {ack=}:", handoffs(covered, ack=ack))

    print("30 单相账本 (待到人数, tx 字节余额)")
    for size in (8192, 4096, 12288):
        results = Counter(phase(size, "".join(e)).outcome for e in permutations("AKV"))
        print(f"  预期 {size} B：{dict(results)}；KAV：{phase(size, 'KAV').balances}")
    print("  4 块、搬 6 周期、算 9 周期；槽数 → 总周期：",
          {s: pipeline_cycles(4, s, 6, 9) for s in (1, 2, 3)})

    print("31 仅 Y 随门铃交付：", handoffs("Y"))
    for arrived, scope, supported in [
        (False, OWNER, True), (True, OWNER, True),
        (True, ALL_DEVICES, True), (True, ALL_DEVICES, False),
    ]:
        path = rdma_path(at_bar=arrived, native=OWNER, scope=scope, host_flush=supported)
        print(f"  native=100, at_bar={arrived}, {scope=}, host_flush={supported}：{path}")

    print("32 终态 (投递, 可读, 消费, 确认) → 一条路径")
    print("  正常：", ring_terminals(5, 2, 2))
    print("  批量超过窗口：", ring_terminals(5, 2, 3))
    print("  漏尾批：", ring_terminals(5, 2, 2, flush_tail=False))
    print("  确认也借数据槽：", ring_terminals(3, 2, 1, ack_needs_slot=True))


if __name__ == "__main__":
    main()
