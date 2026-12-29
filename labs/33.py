"""第 33–36 讲：分包流水线、方向割、按块枚举路由。运行 python3 labs/33.py。

_B 是字节，_ns 是纳秒，_GBps 是十进制 GB/s，数值等于 B/ns。
33 的速率在编码、纠错之后、分包之前；34–36 的边容量已折算到有效载荷层。
只用小图。枚举结果是服务时间下界，不模拟排队、仲裁、重传或 CUDA 执行。
"""

from collections import Counter, deque
from dataclasses import dataclass
from itertools import combinations, product
from math import inf, isfinite
from typing import Hashable

Node = Hashable
Edge = tuple[Node, Node]
Path = tuple[Node, ...]
Plan = tuple[tuple[Path, int], ...]  # 每项是 (节点序列, 该块字节数)


def pcs_GBps(lanes=8, baud_GBd=26.5625, bits_per_symbol=2):
    """本讲的 256/257 转码、RS(544,514) 连续流模型，单方向。"""
    raw_Gbps = lanes * baud_GBd * bits_per_symbol
    return raw_Gbps * (256 / 257) * (514 / 544) / 8


def frames_B(message_B: int) -> list[int]:
    """每包最多 1024 B 载荷，首尾 32+8 B，整包补齐至 64 B 倍数。"""
    if message_B < 0:
        raise ValueError("消息不能为负")
    sizes = []
    for offset in range(0, message_B, 1024):
        used = min(1024, message_B - offset) + 32 + 8
        sizes.append((used + 63) // 64 * 64)
    return sizes


def transfer_ns(message_B: int, hops=3, *, threshold_B=64, rate_GBps=pcs_GBps(),
                link_ns=30, relay_ns=4) -> float:
    """等速、无其他流。threshold_B=None 表示存转；否则收足前缀即可发起转发。"""
    if hops < 1 or rate_GBps <= 0 or min(link_ns, relay_ns) < 0:
        raise ValueError("需要正跳数、正速率和非负延迟")
    if threshold_B is not None and threshold_B <= 0:
        raise ValueError("直通门槛必须为正")
    free_ns = [0.0] * hops  # 每条链路最早可开始发送下一包的时间
    for size_B in frames_B(message_B):
        prefix_B = size_B if threshold_B is None else min(threshold_B, size_B)
        ready_ns = 0.0
        for i in range(hops):
            start_ns = max(ready_ns, free_ns[i])
            free_ns[i] = start_ns + size_B / rate_GBps
            ready_ns = start_ns + link_ns + prefix_B / rate_GBps + relay_ns
    return free_ns[-1] + link_ns if message_B else 0.0


@dataclass(frozen=True)
class Cut:
    side: frozenset[Node]
    outgoing: tuple[Edge, ...]
    capacity_GBps: float
    demand_B: int

    @property
    def bound_ns(self):
        if not self.demand_B:
            return 0.0
        return self.demand_B / self.capacity_GBps if self.capacity_GBps else inf


class Fabric:
    """任意小型有向图；端点可兼作转发点。独立并行边可先合并容量。

    capacity_GBps 和 demand_B 都用 (源, 目的) 作键。nodes 可补充孤立点。
    反向边须另列；不允许转发的端点可拆成只发和只收两个顶点。
    """

    def __init__(self, capacity_GBps: dict[Edge, float], nodes=()):
        self.capacity_GBps = dict(capacity_GBps)
        self.adj = {v: [] for v in nodes}
        for (u, v), rate in self.capacity_GBps.items():
            if not isfinite(rate) or rate <= 0:
                raise ValueError("边容量须为有限正数；断链请删除该边")
            self.adj.setdefault(u, []).append(v)
            self.adj.setdefault(v, [])

    def _traffic(self, demand_B):
        for (s, t), size in demand_B.items():
            if s not in self.adj or t not in self.adj:
                raise ValueError(f"未知端点 {(s, t)}")
            if not isinstance(size, int) or size < 0:
                raise ValueError("需求须为非负整数字节")
            if s != t and size:
                yield s, t, size

    def hops(self, source):
        """沿有向边广度优先搜索；不可达点保留 inf。"""
        dist = dict.fromkeys(self.adj, inf)
        dist[source] = 0
        queue = deque([source])
        while queue:
            u = queue.popleft()
            for v in self.adj[u]:
                if dist[v] == inf:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        return dist

    def port_bound_ns(self, demand_B, inject_GBps, eject_GBps):
        """独立全双工端口，两个速率字典按端点索引。"""
        sent, received = Counter(), Counter()
        for u, v, size in self._traffic(demand_B):
            sent[u] += size
            received[v] += size
        bound_ns = 0.0
        for loads, rates in ((sent, inject_GBps), (received, eject_GBps)):
            for v, size in loads.items():
                rate = rates[v]
                if not isfinite(rate) or rate < 0:
                    raise ValueError("端口速率须为有限非负数")
                bound_ns = max(bound_ns, size / rate if rate else inf)
        return bound_ns

    def work_bound_ns(self, demand_B):
        work = sum(size * self.hops(s)[t] for s, t, size in self._traffic(demand_B))
        if not work:
            return 0.0
        total_GBps = sum(self.capacity_GBps.values())
        return work / total_GBps if total_GBps else inf

    def cuts(self, demand_B):
        """枚举 2**|V|-2 个非平凡有向割。补集也要算，不能除以二。"""
        traffic = list(self._traffic(demand_B))
        for k in range(1, len(self.adj)):
            for left in combinations(self.adj, k):
                side = frozenset(left)
                edges = tuple((u, v) for u, v in self.capacity_GBps
                              if u in side and v not in side)
                rate = sum(self.capacity_GBps[e] for e in edges)
                size = sum(b for u, v, b in traffic if u in side and v not in side)
                yield Cut(side, edges, rate, size)

    def paths(self, source, target):
        """深度优先枚举简单路径；只优化非负边负载时不必绕圈。"""
        def walk(path):
            u = path[-1]
            if u == target:
                yield path
                return
            for v in self.adj[u]:
                if v not in path:
                    yield from walk(path + (v,))

        yield from walk((source,))

    def allocations(self, demand_B, parts=1, *, shortest_only=False):
        """每个非零源宿对分成 parts 个有编号等大块，枚举各块路径的笛卡尔积。

        parts=1 即每对不可拆。取更多块只是在离散网格上搜索，不是连续流求解器。
        若每对分别有 m、n 条路径，就有 (m*n)**parts 个方案。
        """
        if not isinstance(parts, int) or parts < 1:
            raise ValueError("块数须为正整数")
        choices = []
        for s, t, size in self._traffic(demand_B):
            if size % parts:
                raise ValueError("每对字节数须能被块数整除")
            paths = list(self.paths(s, t))
            if not paths:
                raise ValueError(f"不可达：{s} -> {t}")
            if shortest_only:
                length = min(map(len, paths))
                paths = [p for p in paths if len(p) == length]
            choices_per_block = [(p, size // parts) for p in paths]
            choices.extend([choices_per_block] * parts)
        yield from product(*choices)

    def loads_B(self, plan: Plan):
        loads = dict.fromkeys(self.capacity_GBps, 0)
        for path, size in plan:
            for edge in zip(path, path[1:]):
                loads[edge] += size
        return loads

    def max_link_ns(self, plan: Plan):
        return max((size / self.capacity_GBps[e] for e, size in self.loads_B(plan).items()),
                   default=0.0)


def moe_B(x_kB):
    """四个端点每个送 800 kB，跨组 x kB；1 kB = 1000 B。"""
    if not 0 <= x_kB <= 800:
        raise ValueError("跨组字节超出行和")
    near, far = (800 - x_kB) * 1000, x_kB * 1000
    return {("A", "B"): near, ("A", "C"): far,
            ("B", "A"): near, ("B", "D"): far,
            ("C", "D"): near, ("C", "A"): far,
            ("D", "C"): near, ("D", "B"): far}


def two_path_tail_ns(total_B, slow_B):
    """两条独立 10 GB/s 通道，固定延迟分别 1、9 µs；空通道不交启动费。"""
    if not 0 <= slow_B <= total_B:
        raise ValueError("慢路字节越界")
    fast_B = total_B - slow_B
    return max(1000 + fast_B / 10 if fast_B else 0,
               9000 + slow_B / 10 if slow_B else 0)


def main():
    print("33 | 单向 PCS GB/s:", pcs_GBps())
    for size in (64, 1024, 4096, 4097):
        print(f"消息 {size} B，包长 {frames_B(size)} B，"
              f"直通 {transfer_ns(size):.2f} ns，存转 {transfer_ns(size, threshold_B=None):.2f} ns")

    ring = Fabric({(u, v): 25 for u, v in ("AB", "BC", "CD", "DA", "BA", "CB", "DC", "AD")})
    opposite = {(u, v): 1_000_000 for u, v in ("AC", "BD", "CA", "DB")}
    clockwise = tuple((tuple(p), 1_000_000) for p in ("ABC", "BCD", "CDA", "DAB"))
    rates = dict.fromkeys("ABCD", 40)
    cuts = list(ring.cuts(opposite))
    print("34 | A 出发最少跳数:", ring.hops("A"))
    print("边连通度:", min(len(c.outgoing) for c in cuts),
          "单向二分 GB/s:", min(c.capacity_GBps for c in cuts if len(c.side) == 2))
    print("端口、总工作、固定顺时针、最优不可拆分配的下界 (µs):",
          ring.port_bound_ns(opposite, rates, rates) / 1000,
          ring.work_bound_ns(opposite) / 1000, ring.max_link_ns(clockwise) / 1000,
          min(map(ring.max_link_ns, ring.allocations(opposite))) / 1000)

    line = Fabric({("A", "B"): 40, ("B", "A"): 40, ("B", "C"): 10,
                   ("C", "B"): 20, ("C", "D"): 40, ("D", "C"): 40})
    print("35 | 每行跨组量，左右两个方向割与全部割的最大时间")
    for x in (0, 80, 400, 800):
        times_us = {c.side: c.bound_ns / 1000 for c in line.cuts(moe_B(x))}
        print(f"x={x} kB，左出 {times_us[frozenset('AB')]:g} µs，"
              f"右出 {times_us[frozenset('CD')]:g} µs，最大 {max(times_us.values()):g} µs")
    cycle = Fabric({("A", "B"): 10, ("B", "C"): 10, ("C", "A"): 10})
    reverse = {("A", "C"): 100_000, ("B", "A"): 100_000, ("C", "B"): 100_000}
    print("单向三环：割、总工作、最优路由下界 (µs):",
          max(c.bound_ns for c in cycle.cuts(reverse)) / 1000,
          cycle.work_bound_ns(reverse) / 1000,
          min(map(cycle.max_link_ns, cycle.allocations(reverse))) / 1000)

    diamond = Fabric({("S", "X"): 10, ("X", "T"): 10, ("S", "Y"): 10, ("Y", "T"): 10})
    demand = {("S", "T"): 300_000}
    print("36 | 双路图最强割 (µs):", max(c.bound_ns for c in diamond.cuts(demand)) / 1000)
    for q in (1, 2, 3, 6):
        times_us = Counter(diamond.max_link_ns(p) / 1000 for p in diamond.allocations(demand, q))
        print(f"{q} 块，最小 {min(times_us):g} µs，最大链路服务时间 (µs) -> 方案数:", dict(times_us))
    best_B = min(range(0, 300_001, 10_000), key=lambda b: two_path_tail_ns(300_000, b))
    for slow_B in (0, 150_000, best_B):
        print(f"慢路 {slow_B / 1000:g} kB，末包 {two_path_tail_ns(300_000, slow_B) / 1000:g} µs")


if __name__ == "__main__":
    main()
