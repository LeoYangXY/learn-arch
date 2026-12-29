"""第 25–28 讲的四个纸上模型。Python 3.10+，无随机输入，不测机器速度。

读写都是对独立整字的操作，初值为 0，写常数，无分支。枚举只适合几条指令。
顺序、权限、流量分别建模；不是完整 ISA、C++ 实现或周期精确模拟器。
"""

from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, permutations


@dataclass(frozen=True)
class W:
    addr: str
    value: int = 1


@dataclass(frozen=True)
class R:
    addr: str


@dataclass(frozen=True)
class Fence:
    """只用于下方的 FIFO 机器：本线程队列为空才通过。"""


SB = ((W("x"), R("y")), (W("y"), R("x")))
MP = ((W("data"), W("ready")), (R("ready"), R("data")))
CO = ((W("x"), W("x", 2)), (R("x"), R("x")))
IRIW = ((W("x"),), (W("y"),), (R("x"), R("y")), (R("y"), R("x")))


@dataclass(frozen=True)
class Run:
    values: tuple[int, ...]  # 按线程号、线程内读指令的程序序排列，不按执行先后
    trace: tuple[str, ...]


def ordered_runs(
    program: Sequence[Sequence[R | W]], ordered_threads: Collection[int] | None = None
) -> Iterator[Run]:
    """枚举读写的总排列。默认 SC；传空集只保留各线程同址顺序。

    指定的线程保留全部程序序。只在 MP 中用此开关分别增加 W→W、R→R。
    不同地址独立的排列可能只是同一个逐地址解释的不同拼法。
    """
    events = {(t, i): op for t, ops in enumerate(program) for i, op in enumerate(ops)}
    edges = []
    for a, b in combinations(events, 2):
        if a[0] != b[0]:
            continue
        if ordered_threads is None or a[0] in ordered_threads or events[a].addr == events[b].addr:
            edges.append((a, b))
    for order in permutations(events):
        pos = {event: i for i, event in enumerate(order)}
        if any(pos[a] > pos[b] for a, b in edges):
            continue
        memory = {}
        reads = {}
        for event in order:
            op = events[event]
            if isinstance(op, W):
                memory[op.addr] = op.value
            else:
                reads[event] = memory.get(op.addr, 0)
        yield Run(tuple(reads[e] for e in sorted(reads)), tuple(f"{t}.{i}" for t, i in order))


def fenced_sb(*threads: int):
    """只在指定线程的 SB 写和读之间放一道全栅栏。"""
    return tuple((w, Fence(), r) if t in threads else (w, r) for t, (w, r) in enumerate(SB))


@dataclass(frozen=True)
class Core:
    todo: tuple[W | R | Fence, ...]
    fifo: tuple[W, ...] = ()
    reads: tuple[int, ...] = ()


def steps(core: Core, memory: dict[str, int]) -> Iterator[tuple[Core, dict[str, int], str]]:
    """一步可以是执行下一条指令，也可以是让队首写传播。两种选择都要试。"""
    if core.todo:
        op = core.todo[0]
        rest = replace(core, todo=core.todo[1:])
        if isinstance(op, W):
            yield replace(rest, fifo=core.fifo + (op,)), memory, f"入队 {op.addr}={op.value}"
        elif isinstance(op, R):
            local = next((w for w in reversed(core.fifo) if w.addr == op.addr), None)
            value = local.value if local else memory.get(op.addr, 0)
            source = "转发" if local else "共享读"
            yield replace(rest, reads=core.reads + (value,)), memory, f"{source} {op.addr}={value}"
        elif not core.fifo:
            yield rest, memory, "通过栅栏"
    if core.fifo:
        w = core.fifo[0]
        new_memory = memory | {w.addr: w.value}
        yield replace(core, fifo=core.fifo[1:]), new_memory, f"传播 {w.addr}={w.value}"


def tso_runs(program: Sequence[Sequence[R | W | Fence]]) -> Iterator[Run]:
    """每条路径执行完所有指令且排空所有队列。分支间不共享可变写入。"""
    def visit(cores, memory, trace):
        if all(not c.todo and not c.fifo for c in cores):
            yield Run(tuple(v for c in cores for v in c.reads), trace)
            return
        for t, core in enumerate(cores):
            for updated, mem, event in steps(core, memory):
                new_cores = cores[:t] + (updated,) + cores[t + 1:]
                yield from visit(new_cores, mem, trace + (f"P{t} {event}",))

    yield from visit(tuple(Core(tuple(ops)) for ops in program), {}, ())


@dataclass(frozen=True)
class BusStep:
    line: int
    request: str  # "-" 表示没有总线请求
    dirty_from: int | None
    invalidated: int
    after: tuple[tuple[int, str], ...]  # 仅列出该行非 I 的副本


def snoop(
    trace: Iterable[tuple[int, str, int]], *, mesi: bool = True, line_bytes: int = 64
) -> Iterator[BusStep]:
    """(核号, R/W, 字节地址)；8 B 对齐，写分配、无驱逐、同一行事务串行。

    只跟踪权限与脏数据来源，不模拟数据值、瞬态、处理器乱序或网络。
    """
    if line_bytes <= 0 or line_bytes % 8:
        raise ValueError("行长须为 8 B 的正整数倍")
    lines: dict[int, dict[int, str]] = {}
    for core, op, addr in trace:
        if addr < 0 or addr % 8 or op not in ("R", "W"):
            raise ValueError("只接受 8 B 对齐的非负地址及 R/W")
        line = addr // line_bytes
        copies = lines.setdefault(line, {})
        state = copies.get(core, "I")
        dirty = next((c for c, s in copies.items() if c != core and s == "M"), None)
        request = "-"
        invalidated = 0
        if op == "R" and state == "I":
            request = "GetS"
            exclusive = mesi and not copies
            for peer in copies:
                copies[peer] = "S"
            copies[core] = "E" if exclusive else "S"
        elif op == "W":
            if state == "I":
                request = "GetM"
            elif state == "S":
                request = "Upgrade"
            invalidated = len(copies) - int(core in copies)
            copies.clear()
            copies[core] = "M"
        yield BusStep(line, request, dirty, invalidated, tuple(sorted(copies.items())))


def counter_writes(stride_bytes: int, batch: int = 1, writes_per_core: int = 8):
    """两核轮流写各自的槽。stride_bytes=0 是故意写同一个字的对照。"""
    if batch <= 0 or writes_per_core <= 0:
        raise ValueError("写次数和批量必须为正")
    for start in range(0, writes_per_core, batch):
        for core in (0, 1):
            for _ in range(min(batch, writes_per_core - start)):
                yield core, "W", core * stride_bytes


def directory_bytes(memory_bytes: int, agents: int, group: int = 1, line_bytes: int = 64) -> int:
    """全覆盖，位紧排：2 位稳态 + 独立 owner 字段 + 每组一位。无标签或纠错。"""
    if min(memory_bytes, agents, group, line_bytes) <= 0 or memory_bytes % line_bytes:
        raise ValueError("参数必须为正，容量必须是整行")
    groups = (agents + group - 1) // group
    bits_per_line = 2 + (agents - 1).bit_length() + groups
    return ((memory_bytes // line_bytes) * bits_per_line + 7) // 8


@dataclass(frozen=True)
class GetMCost:
    packets: int
    injected_bytes: int
    grant_ns: int
    home_free_ns: int


def getm_cost(ack_paths_ns: Sequence[int]) -> GetMCost:
    """I→M，home 数据新，请求者不在名单内。一次单播一包，结束另发 Done。

    自 R 发请求算时；H 收到后并发回数据、发失效。参数为各 H→副本→R
    路径耗时（ns），包含处理。无争用、重试、丢包，身份和代次已正确匹配。
    """
    if any(delay < 0 for delay in ack_paths_ns):
        raise ValueError("路径时延不能为负")
    packets = 3 + 2 * len(ack_paths_ns)  # GetM、Data、Done，以及每个目标的 Inv、Ack
    grant_ns = 20 + max(30, max(ack_paths_ns, default=0))
    return GetMCost(packets, 16 * packets + 64, grant_ns, grant_ns + 20)


def outcomes(runs: Iterable[Run]) -> list[tuple[int, ...]]:
    return sorted({run.values for run in runs})


def main():
    print("25 | SB 的 SC 排列数：", sorted(Counter(r.values for r in ordered_runs(SB)).items()))
    print("SB 逐地址：", outcomes(ordered_runs(SB, set())))
    print("CO 逐地址：", outcomes(ordered_runs(CO, set())))
    for name, mode in (("逐地址", set()), ("SC", None)):
        print(f"IRIW {name} 能否得到 (1,0,1,0)：", (1, 0, 1, 0) in outcomes(ordered_runs(IRIW, mode)))

    print("26 | FIFO 机器")
    for fences in ((), (0,), (1,), (0, 1)):
        runs = list(tso_runs(fenced_sb(*fences)))
        print(f"SB 栅栏线程 {fences}：", outcomes(runs))
        if not fences:
            print("双零见证：", " → ".join(next(r.trace for r in runs if r.values == (0, 0))))
    print("MP FIFO：", outcomes(tso_runs(MP)))
    for keep in ((), (0,), (1,), (0, 1)):
        print(f"MP 保序线程 {keep}：", outcomes(ordered_runs(MP, keep)))

    print("27 | 只写两槽，每核 8 次")
    for stride, batch in ((8, 1), (64, 1), (8, 4), (0, 1)):
        bus = list(snoop(counter_writes(stride, batch)))
        moves = sum(s.dirty_from is not None for s in bus)
        requests = sum(s.request == "GetM" for s in bus)
        print(f"间距 {stride} B，批量 {batch}：GetM {requests}，脏行换核 {moves}")

    print("28 | 覆盖 1 TiB，64 个代理")
    for group in (1, 8):
        print(f"每 {group} 个代理一位：{directory_bytes(1 << 40, 64, group) // (1 << 30)} GiB")
    for delays in ([], [40, 60, 110], [40] * 24):
        print(f"失效目标 {len(delays)}：", getm_cost(delays))


if __name__ == "__main__":
    main()
