"""第 21–24 讲：四个可拆开核对的模型。仓库根目录：python3 labs/21.py

DRAM 拍数不是器件时序；HBM 是稳态预算；GEMM 缓存按整块替换；
attention 用 Python 浮点验证等式，字节数另按指定的数据类型计算。
"""

from collections import OrderedDict, deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Access:
    bank: int
    row: int
    col: int
    write: bool = False


@dataclass(frozen=True)
class Timing:
    """所有参数单位均为命令时钟周期。turn 是两个异向数据窗口间的空拍。"""

    rcd: int = 3
    ras: int = 6
    rp: int = 3
    rtp: int = 2
    wr: int = 3
    cl: int = 3
    cwl: int = 2
    ccd: int = 2
    burst: int = 2
    turn: int = 2
    rrd: int = 2
    faw: int = 10


@dataclass
class Bank:
    row: int | None = None
    act_at: int = 0
    col_at: int = 0
    pre_at: int = 0


@dataclass(frozen=True)
class Command:
    cycle: int
    op: str
    request: int
    bank: int
    row: int
    data_cycles: tuple[int, int] | None = None  # 左闭右开


def schedule(requests, policy="fifo", timing=Timing()):
    """单通道、单命令槽、所有独立请求在拍 0 到达；返回实际发出的命令。"""
    if policy not in ("fifo", "open"):
        raise ValueError("policy 应为 fifo 或 open")
    if any(not isinstance(v, int) or v < 0 for v in vars(timing).values()) or not timing.burst:
        raise ValueError("时序应为非负整数拍，burst 必须大于零")
    requests = list(requests)
    addresses = {(r.bank, r.row, r.col) for r in requests}
    if len(addresses) != len(requests) or any(min(a) < 0 for a in addresses):
        raise ValueError("仅模拟地址互异、非负的独立请求")
    banks = {r.bank: Bank() for r in requests}
    pending = list(range(len(requests)))
    trace = []
    acts = deque(maxlen=4)
    now = col_free = dq_free = 0
    last_write = None
    while pending:
        wanted = {(requests[i].bank, requests[i].row) for i in pending}
        ready = []
        for i in (pending[:1] if policy == "fifo" else pending):
            r = requests[i]
            bank = banks[r.bank]
            if bank.row is None:
                if now < bank.act_at or (acts and now < acts[-1] + timing.rrd):
                    continue
                if len(acts) == 4 and now < acts[0] + timing.faw:
                    continue
                ready.append((1, i, "ACT"))
            elif bank.row != r.row:
                if policy == "open" and (r.bank, bank.row) in wanted:
                    continue  # 连尚未到可发时刻的命中也保护
                if now >= bank.pre_at:
                    ready.append((1, i, "PRE"))
            else:
                start = now + (timing.cwl if r.write else timing.cl)
                switch = last_write is not None and last_write != r.write
                if now >= max(bank.col_at, col_free) and start >= dq_free + switch * timing.turn:
                    ready.append((0, i, "WR" if r.write else "RD"))
        if not ready:
            now += 1
            continue

        _, i, op = min(ready)  # 先列命令，同级先老请求
        r = requests[i]
        bank = banks[r.bank]
        if op == "ACT":
            bank.row = r.row
            bank.col_at = now + timing.rcd
            bank.pre_at = now + timing.ras
            acts.append(now)
            trace.append(Command(now, op, i, r.bank, r.row))
        elif op == "PRE":
            trace.append(Command(now, op, i, r.bank, bank.row))
            bank.row = None
            bank.act_at = now + timing.rp
        else:
            start = now + (timing.cwl if r.write else timing.cl)
            dq_free = start + timing.burst
            col_free = now + timing.ccd
            last_write = r.write
            recovery = dq_free + timing.wr if r.write else now + timing.rtp
            bank.pre_at = max(bank.pre_at, recovery)
            trace.append(Command(now, op, i, r.bank, r.row, (start, dq_free)))
            pending.remove(i)
        now += 1
    return trace


@dataclass(frozen=True)
class HbmBudget:
    counts: tuple[int, ...]
    turns_per_period: int
    payload_GBps: float


def hbm_budget(stride_B, pattern="R", requests=32, refresh_interval_ns=3900,
               refresh_busy_ns=260, turn_cycles=2):
    """从地址 0 起，32 B 交织到 16 路。各路重复同一读写周期，刷新独占时间。"""
    if stride_B <= 0 or stride_B % 32 or requests <= 0:
        raise ValueError("步长须为 32 B 的正整数倍，请求数须为正")
    if not pattern or set(pattern) - {"R", "W"} or turn_cycles < 0:
        raise ValueError("读写周期只允许 R/W，换向空拍不能为负")
    if not 0 <= refresh_busy_ns < refresh_interval_ns:
        raise ValueError("刷新忙时间须小于刷新间隔")
    counts = [0] * 16
    for i in range(requests):
        counts[(i * stride_B // 32) % 16] += 1
    balance = requests / (16 * max(counts))
    turns = sum(pattern[i] != pattern[i - 1] for i in range(len(pattern)))
    busy_cycles = 2 * len(pattern)
    data_fraction = busy_cycles / (busy_cycles + turn_cycles * turns)
    peak_GBps = 1024 * 1.8 / 8
    rate = peak_GBps * balance * data_fraction * (1 - refresh_busy_ns / refresh_interval_ns)
    return HbmBudget(tuple(counts), turns, rate)


@dataclass(frozen=True)
class GemmLedger:
    flops: int
    compulsory_B: int
    global_B: int
    hbm_B: int
    smem_writes_B: int
    smem_reads_B: int
    staged_per_cta_B: int
    accum_per_cta_B: int


def gemm(m=256, n=256, k=256, tile=(64, 64, 32), warp=(32, 32),
         stages=2, l2_B=65536, read_c=False):
    """A/B 各 2 B，C 与累加均 4 B；只接收整块。L2 仅缓存 A/B，初始为空。"""
    x, y, z = tile
    u, v = warp
    if min(m, n, k, x, y, z, u, v, stages) <= 0 or l2_B < 0:
        raise ValueError("维度及级数须为正，缓存字节数须非负")
    if m % x or n % y or k % z or x % u or y % v:
        raise ValueError("矩阵须能整分 CTA 块，CTA 输出须能整分 warp 块")

    # 按 CTA 的行、列、归约块串行回放。每个缓存项是整块面板，不是 cache line。
    cache = OrderedDict()
    resident = missed = 0
    a_B, b_B = 2 * x * z, 2 * z * y
    for i in range(m // x):
        for j in range(n // y):
            for p in range(k // z):
                for key, size in ((("A", i, p), a_B), (("B", p, j), b_B)):
                    if key in cache:
                        cache.move_to_end(key)
                    else:
                        missed += size
                        if size > l2_B:
                            continue
                        while resident + size > l2_B:
                            resident -= cache.popitem(last=False)[1]
                        cache[key] = size
                        resident += size

    steps = (m // x) * (n // y) * (k // z)
    inputs = steps * (a_B + b_B)
    c_B = 4 * m * n * (2 if read_c else 1)
    return GemmLedger(
        flops=2 * m * n * k,  # 只数乘加主循环
        compulsory_B=2 * (m * k + k * n) + c_B,
        global_B=inputs + c_B,
        hbm_B=missed + c_B,
        smem_writes_B=inputs,
        smem_reads_B=steps * (a_B * (y // v) + b_B * (x // u)),
        staged_per_cta_B=stages * (a_B + b_B),
        accum_per_cta_B=4 * x * y,
    )


@dataclass(frozen=True)
class State:
    maximum: float
    mass: float
    numerator: tuple[float, ...]

    def output(self):
        if not self.mass:
            raise ValueError("整行被遮蔽，须由调用方规定输出")
        return tuple(x / self.mass for x in self.numerator)


def merge(left, right):
    """合并两组互不相交的键；先处理空块，避免 -inf - (-inf)。"""
    if len(left.numerator) != len(right.numerator):
        raise ValueError("值向量维度不一致")
    if not left.mass:
        return right
    if not right.mass:
        return left
    m = max(left.maximum, right.maximum)
    a = math.exp(left.maximum - m)
    b = math.exp(right.maximum - m)
    return State(m, a * left.mass + b * right.mass,
                 tuple(a * x + b * y for x, y in zip(left.numerator, right.numerator)))


def online_row(scores, values, block=2):
    """一行给定分数，-inf 表示遮蔽；每处理一个键块就交出一次累计状态。"""
    if block <= 0 or not scores or len(scores) != len(values):
        raise ValueError("块长须为正，分数与值列表非空且等长")
    d = len(values[0])
    if not d or any(len(v) != d for v in values):
        raise ValueError("每个值须为同维的非空向量")
    if any(not math.isfinite(s) and s != -math.inf for s in scores):
        raise ValueError("分数必须有限或为 -inf")
    running = State(-math.inf, 0.0, (0.0,) * d)
    for start in range(0, len(scores), block):
        part = scores[start:start + block]
        m = max(part)
        if m != -math.inf:
            weights = [math.exp(s - m) for s in part]
            u = tuple(sum(w * values[start + j][k] for j, w in enumerate(weights))
                      for k in range(d))
            running = merge(running, State(m, sum(weights), u))
        yield running


@dataclass(frozen=True)
class AttentionLedger:
    materialized_B: int
    streamed_B: int
    smem_per_cta_B: int
    registers_per_cta_B: int


def attention(n=4096, d=64, br=64, bc=64, stages=2):
    """稠密单头前向，不存 LSE、跨 CTA 不复用。尾块只搬有效输入，按整块留空间。"""
    if min(n, d, br, bc, stages) <= 0:
        raise ValueError("维度和级数须为正")
    passes = (n + br - 1) // br
    return AttentionLedger(
        materialized_B=8 * n * d + 8 * n * n,
        streamed_B=4 * n * d * (1 + passes),
        smem_per_cta_B=2 * br * d + stages * 4 * bc * d,
        registers_per_cta_B=4 * br * (d + bc + 2),
    )


def main():
    requests = [Access(0, 7, 0), Access(0, 9, 0), Access(0, 7, 1), Access(1, 4, 0)]
    for policy in ("fifo", "open"):
        print(f"21  {policy}：命令拍，数据窗口 [开始拍,结束拍)")
        for cmd in schedule(requests, policy):
            tag = "ABCD"[cmd.request]
            window = ""
            if cmd.data_cycles:
                a, b = cmd.data_cycles
                window = f" c{requests[cmd.request].col} [{a},{b})"
            print(f"{cmd.cycle:2}  {cmd.op:3} {tag} b{cmd.bank} r{cmd.row}{window}")
    for stride, pattern in ((32, "R"), (256, "R"), (512, "R"), (544, "R"),
                            (32, "RW"), (32, "RRRRWWWW")):
        h = hbm_budget(stride, pattern)
        print(f"22  {stride:3} B {pattern:8} 负载={h.counts} 预算={h.payload_GBps:.3f} GB/s")
    for kib in (0, 60, 64, 256):
        print(f"23  L2={kib} KiB", gemm(l2_B=kib * 1024))
    for state in online_row([0, math.log(2), math.log(4), -math.inf], [(2,), (5,), (10,), (99,)]):
        print("24 ", state, "输出", state.output())
    for br, bc in ((16, 64), (64, 64), (128, 64), (64, 128)):
        print(f"24  Br={br} Bc={bc}", attention(br=br, bc=bc))


if __name__ == "__main__":
    main()
