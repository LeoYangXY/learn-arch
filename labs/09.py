"""第 09–12 讲：同一类稀疏描述符的四个局部实验。运行：python3 labs/09.py

周期从 1 编号。各实验的时钟、起点不同，不能把它们的耗时加在一起。
这是确定性教学模型，不解码机器码，也不模拟某款处理器的实际时序。
"""

from dataclasses import dataclass


# 09：表中是各级组合逻辑的最坏延迟；每条寄存器到寄存器路径另付 40 ps。
LOGIC_PS = {5: (150, 160, 200, 240, 80), 6: (150, 160, 200, 120, 120, 80)}
REGISTER_PS = 40


@dataclass(frozen=True)
class PipeRun:
    ex_cycles: tuple[int, ...]
    stalls_cycles: int
    total_cycles: int
    period_ps: int

    @property
    def elapsed_ps(self) -> int:
        return self.total_cycles * self.period_ps

    @property
    def cpi(self) -> float:
        return self.total_cycles / len(self.ex_cycles)


def pipeline(depth: int, gap: int, blocks: int = 32, *, bypass: bool = True) -> PipeRun:
    """单发射、顺序、取指和数据端口分离。gap 是 L 和 A 之间的独立指令数。"""
    if depth not in LOGIC_PS or gap not in (0, 1, 2) or blocks < 1:
        raise ValueError("depth 取 5/6，gap 取 0/1/2，blocks 必须为正")
    # (目的寄存器, 源寄存器, 是否为 load)；B、C 分别更新两个游标。
    load = ("x5", ("x10",), True)
    add = ("x6", ("x6", "x5"), False)
    steps = [("x10", ("x10",), False), ("x12", ("x12",), False)]
    body = [load, *steps[:gap], add, *steps[gap:]]
    ready = {}  # 每个名字的最新版本最早可被哪一拍的 EX 使用
    ex_cycles = []
    next_ex = 3
    for _ in range(blocks):
        for dst, src, is_load in body:
            ex = max(next_ex, *(ready.get(reg, 1) for reg in src))
            ex_cycles.append(ex)
            if bypass:
                ready[dst] = ex + (depth - 3 if is_load else 1)
            else:
                # WB 同拍先写后读；读出后下一拍才进入 EX。
                ready[dst] = ex + depth - 2
            next_ex = ex + 1
    total = ex_cycles[-1] + depth - 3
    stalls = total - (len(ex_cycles) + depth - 1)
    return PipeRun(tuple(ex_cycles), stalls, total, max(LOGIC_PS[depth]) + REGISTER_PS)


# 10、11：分配 I、取齐操作数 R、执行 X、结果总线 W；可选顺序提交 K。
@dataclass(frozen=True)
class Op:
    name: str
    dst: str
    src: tuple[str, ...]
    execute_cycles: int = 1


PROGRAM = (
    Op("L", "x5", ("x10",), 5),
    Op("A", "x6", ("x5", "x7")),
    Op("B", "x7", ("x8", "x9")),
    Op("C", "x5", ("x11", "x12")),
    Op("D", "x13", ("x5", "x7")),
)


@dataclass
class Slot:
    op: Op
    # 生产者是本次动态指令的下标；None 表示输入初值。仅跟踪依赖，不算数值。
    producers: tuple[int | None, ...]
    admit_cycle: int
    read_cycle: int = 0  # 0 = 尚未发生
    write_cycle: int = 0
    commit_cycle: int = 0


def schedule(
    program: tuple[Op, ...] = PROGRAM, *, rename: bool, rob_entries: int | None = None
) -> list[Slot]:
    """每拍至多分配、广播、提交各一条。读口与执行槽充足，所有决策只看拍初。"""
    if any(op.execute_cycles < 1 for op in program):
        raise ValueError("执行至少一拍")
    if rob_entries is not None and (not rename or rob_entries < 1):
        raise ValueError("本实验仅给重命名机配置正数个 ROB 项")
    slots: list[Slot] = []
    latest: dict[str, int] = {}
    cycle = writes = head = 0
    while (writes if rob_entries is None else head) < len(program):
        cycle += 1
        # 先决定本拍的事件，再统一更新。释放的项与广播的值下拍才可用。
        admit = len(slots) < len(program)
        if admit and not rename:
            dst = program[len(slots)].dst
            admit = dst not in latest or bool(slots[latest[dst]].write_cycle)  # WAW
        if rob_entries is not None:
            admit = admit and len(slots) - head < rob_entries
        reading = [
            s for s in slots if not s.read_cycle
            and all(p is None or slots[p].write_cycle for p in s.producers)  # RAW
        ]
        writer = None
        for i, s in enumerate(slots):
            if s.write_cycle or not s.read_cycle or cycle <= s.read_cycle + s.op.execute_cycles:
                continue
            if not rename and any(
                not older.read_cycle and s.op.dst in older.op.src for older in slots[:i]
            ):
                continue  # WAR：老指令尚未把旧值读走
            writer = s  # 一条总线，合格者中最老的获胜
            break
        if rob_entries is not None and head < len(slots) and slots[head].write_cycle:
            slots[head].commit_cycle = cycle
            head += 1
        if writer is not None:
            writer.write_cycle = cycle
            writes += 1
        for s in reading:
            s.read_cycle = cycle
        if admit:
            op = program[len(slots)]
            sources = tuple(latest.get(src) for src in op.src)  # 先查源，再改目的
            latest[op.dst] = len(slots)
            slots.append(Slot(op, sources, cycle))
    return slots


# 11：局部存储队列。只处理单线程、对齐、完整覆盖的 4 字节普通读写。
@dataclass(frozen=True)
class Store:
    address: int
    value: int
    address_cycle: int  # 从本拍开始可知
    data_cycle: int


@dataclass(frozen=True)
class Attempt:
    cycle: int
    source: int | None  # 从 0 起的 store 下标，None 为内存
    value: int


def load_word(
    stores: tuple[Store, ...], address: int, memory_value: int, *,
    speculate: bool, start_cycle: int = 2, restart_cycles: int = 3,
) -> tuple[list[Attempt], int]:
    """stores 从老到新排列。返回各次取值及最终验证拍；出错只重放这次读。"""
    if address % 4 or any(s.address % 4 for s in stores):
        raise ValueError("只支持对齐的整字访问")
    if min(start_cycle, restart_cycles) < 1 or any(
        min(s.address_cycle, s.data_cycle) < 1 for s in stores
    ):
        raise ValueError("时间参数必须是正整数拍")
    attempts = []
    cycle = start_cycle
    while True:
        # 只看地址已知者。较新的整字匹配会遮住更老的写，哪怕它们地址还未知。
        source = max(
            (i for i, s in enumerate(stores)
             if s.address_cycle <= cycle and s.address == address),
            default=-1,
        )
        pending = [s for s in stores[source + 1:] if s.address_cycle > cycle]
        if (pending and not speculate) or (source >= 0 and stores[source].data_cycle > cycle):
            cycle += 1
            continue
        value = memory_value if source == -1 else stores[source].value
        attempts.append(Attempt(cycle, None if source == -1 else source, value))
        # 读已发出，再按地址揭晓顺序验证。冲突拍 + 恢复开销 = 最早重试拍。
        for store in sorted(pending, key=lambda s: s.address_cycle):
            cycle = store.address_cycle
            if store.address == address:
                cycle += restart_cycles
                break
        else:
            return attempts, cycle


# 12：一个方向表项，预测完立刻以真实结果训练；T 为跳转，N 为顺序。
def predict(outcomes: str, bits: int = 2) -> tuple[str, tuple[int, ...]]:
    """返回预测串、初态和每次更新后的状态。一个或两个比特，初始偏 T。"""
    if bits not in (1, 2) or set(outcomes) - {"T", "N"}:
        raise ValueError("bits 取 1/2，方向只能为 T 或 N")
    threshold = 1 << (bits - 1)
    state = threshold
    history = [state]
    guesses = []
    for actual in outcomes:
        guesses.append("T" if state >= threshold else "N")
        state = min(2 * threshold - 1, max(0, state + (1 if actual == "T" else -1)))
        history.append(state)
    return "".join(guesses), tuple(history)


def prefetch(
    outcomes: str, guesses: str | None, *, decision_cycles: int = 4,
    service_cycles: int = 6, block_bytes: int = 64,
) -> tuple[int, int]:
    """串行处理描述符。两候选地址均合法、读不可取消。返回总拍数、传输字节数。"""
    if min(decision_cycles, service_cycles, block_bytes) < 1:
        raise ValueError("延迟与块大小必须为正")
    if set(outcomes) - {"T", "N"} or (guesses is not None and set(guesses) - {"T", "N"}):
        raise ValueError("方向只能为 T 或 N")
    if guesses is None:
        return len(outcomes) * (decision_cycles + service_cycles), len(outcomes) * block_bytes
    cycles = requests = 0
    for actual, guess in zip(outcomes, guesses, strict=True):
        cycles += max(decision_cycles, service_cycles)
        requests += 1
        if guess != actual:
            cycles += service_cycles
            requests += 1
    return cycles, requests * block_bytes


def main() -> None:
    print("09  深度 间隔  停顿(拍) 总拍数  CPI   周期(ps) 总时间(ps)")
    for gap in range(3):
        for depth in (5, 6):
            p = pipeline(depth, gap)
            print(f"    {depth:3} {gap:4} {p.stalls_cycles:7} {p.total_cycles:6}"
                  f" {p.cpi:7.4f} {p.period_ps:7} {p.elapsed_ps:9}")

    print("10  指令:分配/取齐/广播（拍号）")
    for rename in (False, True):
        print("重命名" if rename else "记分牌",
              *(f"{s.op.name}:{s.admit_cycle}/{s.read_cycle}/{s.write_cycle}"
                for s in schedule(rename=rename)))

    print("11  ROB 项数 -> 按程序顺序的提交拍号")
    for size in range(1, 6):
        print(size, "->", [s.commit_cycle for s in schedule(rename=True, rob_entries=size)])
    for address in (212, 120):
        for guess in (False, True):
            reads, valid = load_word((Store(120, 77, 6, 8),), address, 9, speculate=guess)
            print(f"地址={address} 推测={guess} (拍号,值)={[(r.cycle, r.value) for r in reads]}"
                  f" 验证拍={valid}")

    print("12  串行预取成本单位：(拍, 字节)；分支另算，基准 84 拍，每错一次多 3 拍")
    trace = "TTTN" * 4
    print("等判定", prefetch(trace, None))
    for bits in (1, 2):
        guesses, _ = predict(trace, bits)
        misses = sum(a != b for a, b in zip(trace, guesses, strict=True))
        print(f"{bits} 位 预测={guesses} 错={misses} 分支实验总拍数={84 + 3 * misses}"
              f" 预取={prefetch(trace, guesses)}")


if __name__ == "__main__":
    main()
