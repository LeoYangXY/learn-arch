"""第 61–64 讲共用的四个纸上模型。仓库根目录：python3 labs/61.py

全为假设数据。MB、GB、TB 和 GB/s 均用十进制字节，bit 用小写 b。
时间后缀 _h、_s、_ms、_us 分别为小时、秒、毫秒、微秒；周期另标。
成本单位 u 为虚构币种。实验只用 Python 标准库，不访问硬件。
"""

from collections import deque
from dataclasses import dataclass
from math import floor, pi, sqrt


# 61：固定工作量；每个工作点的电压/频率组合须另经时序验证。
@dataclass(frozen=True)
class Step:
    free_ms: float       # 尚未加功率约束的时间下界
    free_w: float
    steady_ms: float     # 允许理想地摊平活动，仍然只是下界
    steady_w: float
    step_j: float
    junction_c: float


def step_budget(layout: str, *, ghz=2.0, volts=0.80, inlet_c=35.0,
                saved_gb=4.0) -> Step:
    """D 放 20 簇；R 用两簇的面积换 SRAM，只有 R 能省 saved_gb 的 HBM 流量。"""
    if layout not in ("D", "R") or ghz <= 0 or volts <= 0 or not 0 <= saved_gb <= 12:
        raise ValueError("检查布局、工作点和 HBM 节省量")
    clusters, hbm_gb, extra_sram_gb = (20, 12, 0) if layout == "D" else (18, 12 - saved_gb, 8)
    # 160 百万簇周期；HBM 2 GB/ms，外发 0.2 GB/ms。三种服务可完全重叠。
    free_ms = max(160 / (clusters * ghz), hbm_gb / 2, 0.8 / 0.2)
    # GB × 8 × pJ/bit × 10^-3 = J。这里的各项不重复包括背景功率。
    move_j = (hbm_gb * 5 + extra_sram_gb * 1 + 0.8 * 10) * 8e-3
    active_j = 1.6 * (volts / 0.80) ** 2 + move_j
    base_w = 120
    cap_w = min(600, (85 - inlet_c) / 0.10)
    if cap_w <= base_w:
        raise ValueError("连背景功耗都没有足够的散热余量")
    free_w = base_w + 1000 * active_j / free_ms
    steady_ms = max(free_ms, 1000 * active_j / (cap_w - base_w))
    steady_w = base_w + 1000 * active_j / steady_ms
    return Step(free_ms, free_w, steady_ms, steady_w,
                active_j + base_w * steady_ms / 1000, inlet_c + 0.10 * steady_w)


def temperature_c(power_w: float, intervals: int, inlet_c=35.0) -> float:
    """忽略保护器，从入口温度冷启动；每段 10 s 走完剩余温差的 1/4。"""
    if power_w < 0 or intervals < 0:
        raise ValueError("功率和段数不能为负")
    temp_c = inlet_c
    for _ in range(intervals):
        temp_c += (inlet_c + 0.10 * power_w - temp_c) / 4
    return temp_c


# 62：每张晶圆先筛合格裸片，再组装；失败时不回收本次投入。
@dataclass(frozen=True)
class Package:
    gross: int
    die_yield: float
    die_set_u: float
    attempt_u: float
    good_u: float
    port_limit: int
    board_w: float
    build_u: float
    tco_u: float


def package_cost(layout: str, *, density_per_cm2=0.20, assembly_yield=None,
                 volume=100_000, price_per_kwh=0.10) -> Package:
    """M 单片，Q 四片。两者都装四个满负荷双工端口，另算最多可开几个。"""
    if layout == "M":
        count, area_mm2, assembly_u, nominal_yield = 1, 576, 80, 0.98
        nre_u, crossing_w = 8_000_000, 0
        edge_ports = 4 * ((24 - 4 - 10) // 5)
    elif layout == "Q":
        count, area_mm2, assembly_u, nominal_yield = 4, 169, 180, 0.94
        nre_u, crossing_w = 12_000_000, 40
        # 每片的两条外边不能拼成一条；一条放 HBM，另一条放串行端口。
        edge_ports = 4 * ((13 - 2 - 10) // 5 + (13 - 2) // 5)
    else:
        raise ValueError("布局只能是 M 或 Q")
    y = nominal_yield if assembly_yield is None else assembly_yield
    if density_per_cm2 < 0 or not 0 < y <= 1 or volume <= 0 or price_per_kwh < 0:
        raise ValueError("检查缺陷密度、合封良率、出货量和电价")

    gross = floor(pi * 150**2 / area_mm2 - pi * 300 / sqrt(2 * area_mm2))
    die_yield = (1 + density_per_cm2 * (area_mm2 / 100) / 2) ** -2
    die_set_u = count * 18_000 / (gross * die_yield)
    attempt_u = die_set_u + 4 * 100 + assembly_u
    good_u = attempt_u / y
    build_u = good_u + 250 + nre_u / volume
    fixed_w = 440 + 4 * 24 + crossing_w
    port_w = 3.2 + 2 * 8 * 100e9 * 8e-12
    port_limit = min(edge_ports, floor((650 - fixed_w) / port_w))
    board_w = fixed_w + 4 * port_w
    tco_u = build_u + board_w / 1000 * 20_000 * 1.2 * price_per_kwh
    return Package(gross, die_yield, die_set_u, attempt_u, good_u,
                   port_limit, board_w, build_u, tco_u)


# 63：所有超节点必须同时工作，失效源独立、恒定失效率。
def job_mttf_h(nodes: int) -> float:
    if nodes <= 0:
        raise ValueError("至少一个超节点")
    fit_per_node = 64 * 5000 + 8 * 10_000 + 100_000
    return 1e9 / (nodes * fit_per_node)


def checkpoint_overhead(work_s: int, *, save_s=30, repair_s=900,
                        up_s=job_mttf_h(100) * 3600) -> tuple[float, float]:
    """每段净计算 work_s 秒，再阻塞写 save_s 秒。返回一阶和逐秒模型的额外时间/净时间。"""
    if work_s <= 0 or save_s < 0 or repair_s < 0 or up_s <= 1:
        raise ValueError("检查时长；每秒失效概率必须小于 1")
    approx = save_s / work_s + (work_s / 2 + repair_s) / up_s
    # 每秒末先判失效再提交；读回和维修期间不会再失效。
    p = 1 / up_s
    expected_s = 0.0
    for _ in range(work_s + save_s):
        expected_s = (expected_s + 1 + p * repair_s) / (1 - p)
    return approx, expected_s / work_s - 1


# 64：每条消息共用一个不可抢占的出口；消息发完后的计算有独立资源。
@dataclass(frozen=True)
class Transfer:
    name: str
    ready_us: int
    size_mb: int
    priority: int = 1    # 越小越优先；同级按到达时间、输入顺序
    tail_us: int = 0


def example_trace(chunks=1, ready_us=2000) -> list[Transfer]:
    """将 B 的 600 MB 均分；A 发完后还有 6 ms 计算。"""
    if chunks <= 0 or 600 % chunks:
        raise ValueError("分块数必须整除 600")
    background = [Transfer(f"B{i + 1}", 0, 600 // chunks) for i in range(chunks)]
    return background + [Transfer("A", ready_us, 200, priority=0, tail_us=6000)]


def port_schedule(trace: list[Transfer], *, rate_gb_s=100, startup_us=0
                  ) -> tuple[list[tuple[str, int, int]], int]:
    """速率为整数 GB/s。返回 [(名字, 占用起点 us, 释放时刻 us), ...] 和整步结束 us。"""
    if rate_gb_s <= 0 or startup_us < 0:
        raise ValueError("速率须为正，启动时间不能为负")
    pending = list(trace)
    if any(m.ready_us < 0 or m.size_mb <= 0 or m.tail_us < 0 for m in pending):
        raise ValueError("检查消息大小及就绪、尾部时间")
    timeline = []
    now_us = step_us = 0
    while pending:
        # 端口空闲时直接跳到下次到达；同刻到达者参与本轮仲裁。
        now_us = max(now_us, min(m.ready_us for m in pending))
        ready = (m for m in pending if m.ready_us <= now_us)
        msg = min(ready, key=lambda m: (m.priority, m.ready_us))
        pending.remove(msg)
        payload_us = (msg.size_mb * 1000 + rate_gb_s - 1) // rate_gb_s
        end_us = now_us + startup_us + payload_us
        timeline.append((msg.name, now_us, end_us))
        step_us = max(step_us, end_us + msg.tail_us)
        now_us = end_us
    return timeline, step_us


def issue_cycles(flits: int, credits: int, return_cycles=8) -> int:
    """逐周期运行：先收回信用，再至多发一个传输单元；计至最后发射周期末。"""
    if flits < 0 or credits <= 0 or return_cycles <= 0:
        raise ValueError("传输数非负，信用和返回延迟为正")
    returns = deque()
    cycle = issued = 0
    while issued < flits:
        if returns and returns[0] == cycle:
            returns.popleft()
        if len(returns) < credits:
            issued += 1
            returns.append(cycle + return_cycles)
        cycle += 1
    return cycle


def main() -> None:
    print("61 | 布局 GHz V 入口°C | 自由 ms / W | 稳态下界 ms / W / J / °C")
    for layout, ghz, volts, inlet in (
        ("D", 2, .80, 35), ("D", 1.6, .72, 35), ("R", 2, .80, 35),
        ("R", 1.6, .80, 35), ("R", 1.6, .72, 35), ("R", 1.6, .72, 42),
    ):
        s = step_budget(layout, ghz=ghz, volts=volts, inlet_c=inlet)
        print(f"{layout} {ghz:.1f} {volts:.2f} {inlet} | {s.free_ms:.3f} / {s.free_w:.2f}"
              f" | {s.steady_ms:.3f} / {s.steady_w:.2f} / {s.step_j:.4f} / {s.junction_c:.2f}")
    hot_w = step_budget("R").free_w
    print(f"R 不限频 60/70 s：{temperature_c(hot_w, 6):.2f}/{temperature_c(hot_w, 7):.2f} °C；"
          f"无复用高档：{step_budget('R', saved_gb=0).step_j:.3f} J")

    print("\n62 | 毛片数 良率 一套裸片u 每次合封u 合格封装u 端口上限 四口W 制造含摊销u TCOu")
    for layout in ("M", "Q"):
        b = package_cost(layout)
        print(f"{layout} | {b.gross} {b.die_yield:.4f} {b.die_set_u:.2f} {b.attempt_u:.2f}"
              f" {b.good_u:.2f} {b.port_limit} {b.board_w:.0f} {b.build_u:.2f} {b.tco_u:.2f}")
    print(f"Q 合封良率 84% 时：{package_cost('Q', assembly_yield=.84).good_u:.2f} u/合格封装")

    up_h = job_mttf_h(100)
    print(f"\n63 | 作业 MTTF {up_h:.1f} h；可用性 {up_h / (up_h + .25):.4%}；"
          f"连续 24 h 无故障（逐秒）{(1 - 1 / (up_h * 3600)) ** 86400:.4%}")
    grid = {t: checkpoint_overhead(t * 60) for t in range(1, 121)}
    for t in (10, 30, 34, 35, 60, 120):
        approx, exact = grid[t]
        print(f"净计算 {t:3} min：额外时间/净时间 一阶 {approx:.5%}，逐秒 {exact:.5%}")
    print("逐秒模型最优整数分钟（1…120）：", min(grid, key=lambda t: grid[t][1]))

    print("\n64 | GB/s 分块 启动us A就绪us | 出口时间线(us) | 整步us")
    for rate, chunks, startup, ready in (
        (100, 1, 0, 2000), (200, 1, 0, 2000), (100, 3, 0, 2000),
        (100, 3, 200, 2000), (100, 3, 200, 2300), (200, 1, 200, 2300),
    ):
        line, end_us = port_schedule(example_trace(chunks, ready),
                                     rate_gb_s=rate, startup_us=startup)
        print(f"{rate} {chunks} {startup} {ready} | {line} | {end_us}")
    print(f"发 16 个单元，4/8 个信用：{issue_cycles(16, 4)}/{issue_cycles(16, 8)} 周期")


if __name__ == "__main__":
    main()
