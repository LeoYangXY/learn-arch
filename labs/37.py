"""第 37–40 讲：一次只改一个条件。时间从 0 起算，单位见字段名。

四个小模型各有自己的边界；不是把单跳、单级交换和整网的数字相乘。
从课程根目录运行 python3 labs/37.py；导入时不启动实验。
"""

from collections import deque
from itertools import count
from random import Random
from typing import NamedTuple


class Passage(NamedTuple):
    flit: str
    sa_cycle: int
    st_cycle: int
    lt_cycle: int
    arrival_cycle: int


def router(hold_output=False, depth=2, rtt_cycles=6):
    """两输入、一个输出、两个独立下游 VC。RC、VA 各一拍且不争用。

    A 的四片从第 0 拍起连续到达，B 仅一片，第 2 拍到达。
    固定从 SA 扣账到返还的周期数；hold_output 只改变物理口持有策略。
    """
    if depth < 1 or rtt_cycles < 4:
        raise ValueError("每个 VC 至少一格；SA 后三拍到达，回信至少一拍")
    packets = [deque(("A0", "A1", "A2", "A3")), deque(("B0",))]
    first_sa = (2, 4)
    refunds = [deque(), deque()]
    owner = None
    priority = 0
    trace = []
    for t in count():
        for due in refunds:
            if due and due[0] == t:
                due.popleft()
        candidates = (owner,) if owner is not None else (priority, 1 - priority)
        for i in candidates:
            if not packets[i] or t < first_sa[i] or len(refunds[i]) == depth:
                continue
            trace.append(Passage(packets[i].popleft(), t, t + 1, t + 2, t + 3))
            refunds[i].append(t + rtt_cycles)
            priority = 1 - i
            owner = i if hold_output and packets[i] else None
            break
        if not any(packets):
            return trace


class Hop(NamedTuple):
    """一拍结束时的账本。前两项是本拍事件，后四项的单位均为 flit 槽。"""

    sent: bool
    freed: bool
    credit: int
    forward: int
    queued: int
    returning: int


def credit_path(depths, cycles, *, forward_cycles=2, hold_cycles=1, back_cycles=2,
                stop_cycles=()):
    """饱和源、每跳每拍至多一片。各跳信用独立，末端仅在 stop_cycles 停收。

    输出 [周期][跳号]。三组队列存事件可见的最早周期，不存载荷。
    """
    if not depths or min(depths) < 1 or min(cycles, forward_cycles, back_cycles) < 1:
        raise ValueError("跳数、深度、观测周期和双向传播周期必须为正")
    if hold_cycles < 0:
        raise ValueError("停留周期不能为负")
    stops = set(stop_cycles)
    ports = range(len(depths))
    credits = list(depths)
    forward = [deque() for _ in ports]
    queued = [deque() for _ in ports]
    returning = [deque() for _ in ports]
    rows = []
    for t in range(cycles):
        for i in ports:
            if returning[i] and returning[i][0] == t:
                returning[i].popleft()
                credits[i] += 1
            if forward[i] and forward[i][0] == t:
                forward[i].popleft()
                queued[i].append(t + hold_cycles)

        # 先从同一快照决策，再同时提交，不能在 Python 循环中一拍穿过多跳。
        ready = [bool(q) and q[0] <= t for q in queued]
        send = [credits[i] > 0 and (i == 0 or ready[i - 1]) for i in ports]
        free = send[1:] + [ready[-1] and t not in stops]
        row = []
        for i in ports:
            if free[i]:
                queued[i].popleft()
                returning[i].append(t + back_cycles)
            if send[i]:
                credits[i] -= 1
                forward[i].append(t + forward_cycles)
            row.append(Hop(send[i], free[i], credits[i], len(forward[i]),
                           len(queued[i]), len(returning[i])))
        rows.append(tuple(row))
    return rows


def incast(start_cycles, flits):
    """各源依次发 flits 片，每拍一片；返回无界汇合队列每拍服务一片后的积压。"""
    if not start_cycles or min(start_cycles) < 0 or flits < 1:
        raise ValueError("需要非负起始拍和正的突发长度")
    end = max(start_cycles) + flits
    backlog = []
    q = 0
    for t in count():
        q += sum(s <= t < s + flits for s in start_cycles)
        q = max(0, q - 1)
        backlog.append(q)
        if t + 1 >= end and not q:
            return backlog


class Matcher:
    """同一个对象跨时隙保留指针。rrm=True 是发出 grant 即推进的单轮对照组。"""

    def __init__(self, ports, *, rrm=False):
        if ports < 1:
            raise ValueError("至少一个端口")
        self.n = ports
        self.rrm = rrm
        self.grant = [0] * ports
        self.accept = [0] * ports

    def _choose(self, choices, start):
        return min(choices, key=lambda x: (x - start) % self.n, default=None)

    def step(self, wants, rounds=1):
        """wants[i] 是输入 i 可发送的输出集合。调用一次只过去一个时隙。"""
        if len(wants) != self.n or any(j not in range(self.n) for row in wants for j in row):
            raise ValueError("请求矩阵与端口数不符")
        if rounds < 1 or (self.rrm and rounds != 1):
            raise ValueError("轮数为正；RRM 对照组只做一轮")
        inputs = set(range(self.n))
        outputs = set(range(self.n))
        matches = []
        for k in range(rounds):
            grants = [[] for _ in range(self.n)]
            for j in outputs:
                i = self._choose((i for i in inputs if j in wants[i]), self.grant[j])
                if i is not None:
                    grants[i].append(j)
                    if self.rrm:
                        self.grant[j] = (i + 1) % self.n
            if not any(grants):
                break
            for i, offers in enumerate(grants):
                if offers:
                    j = self._choose(offers, self.accept[i])
                    matches.append((i, j))
                    inputs.remove(i)
                    outputs.remove(j)
                    if k == 0:  # 只有首轮成交才改变 iSLIP 的跨时隙状态
                        self.grant[j] = (i + 1) % self.n
                        self.accept[i] = (j + 1) % self.n
        return matches


def saturated_fifo(ports, slots=10000, seed=37):
    """满载单 FIFO，等长信元、独立均匀目的、随机解冲突。只替换胜者。

    预热 256 槽后返回 x=成交数/端口数 的均值和 x² 的均值。
    """
    if min(ports, slots) < 1:
        raise ValueError("端口数和时隙数必须为正")
    rng = Random(seed)
    heads = [rng.randrange(ports) for _ in range(ports)]
    total = squares = 0
    for t in range(-256, slots):
        requests = {}
        for i, j in enumerate(heads):
            requests.setdefault(j, []).append(i)
        for contenders in requests.values():
            heads[rng.choice(contenders)] = rng.randrange(ports)
        if t >= 0:
            total += len(requests)
            squares += len(requests) ** 2
    return total / (slots * ports), squares / (slots * ports**2)


def ring_dependencies(n, split):
    """枚举单向环所有源、所有非自身目的。跨过 n-1→0 后的下一跳才换类。"""
    if n < 2:
        raise ValueError("至少两个节点")
    edges = {}
    for src in range(n):
        for hops in range(1, n):
            path = [f"C{k % n}.{k // n if split else 0}" for k in range(src, src + hops)]
            for resource in path:
                edges.setdefault(resource, set())
            for u, v in zip(path, path[1:]):
                edges[u].add(v)
    return edges


def cycle(graph):
    """静态图：反复删除没有剩余后继的点。有环则返回一个首尾相接的见证。"""
    live = set(graph)
    while live:
        keep = {u for u in live if graph[u] & live}
        if keep == live:
            path = []
            u = min(live)
            while u not in path:
                path.append(u)
                u = min(graph[u] & live)
            return path[path.index(u):] + [u]
        live = keep
    return []


def closed_wait(waits):
    """快照：每份独占资源的持有者只需任选一个后继；空集合表示能本地完成。

    不在键中的资源可用。假定无新注入，完成后释放旧资源且不增加依赖。
    返回连同受困上游在内、仍无法清退的集合；不是一般网络的活性判定器。
    """
    stuck = set(waits)
    while True:
        keep = {u for u in stuck if waits[u] and waits[u] <= stuck}
        if keep == stuck:
            return stuck
        stuck = keep


def main():
    for lock in (False, True):
        print(f"37 hold={lock} flit:SA→arrival (cycle)",
              " ".join(f"{p.flit}:{p.sa_cycle}→{p.arrival_cycle}" for p in router(lock)))
    for depths, stops in [((3,), ()), ((5,), ()), ((5, 5), range(9, 15))]:
        rows = credit_path(depths, 25, stop_cycles=stops)
        for i, d in enumerate(depths):
            trace = "".join("1" if r[i].sent else "." for r in rows)
            print(f"38 depths={depths} hop={i} D={d} flit  cycle 0..24: {trace}")
    for starts in ((0, 0, 0, 0), (0, 4, 8, 12)):
        q = incast(starts, 4)
        print(f"38 start_cycles={starts} peak={max(q)} flit finish={len(q)} cycles")
    for rrm in (True, False):
        matcher = Matcher(4, rrm=rrm)
        counts = [len(matcher.step([set(range(4))] * 4)) for _ in range(6)]
        print("39", "RRM" if rrm else "iSLIP", "cells/slot", counts)
    for n in (2, 4, 64):
        u, m2 = saturated_fifo(n)
        print(f"39 FIFO N={n} u={u:.4f} cells/(output·slot) "
              f"mean(x²)={m2:.4f} residual={4*u-m2-u/n-2:+.5f}")
    for split in (False, True):
        print(f"40 split={split} CDG cycle:", cycle(ring_dependencies(4, split)))
    for choices in ({"B"}, {"B", "E"}):
        waits = {"A": choices, "B": {"A"}}
        print(f"40 A options={sorted(choices)} cycle={cycle(waits)} stuck={sorted(closed_wait(waits))}")


if __name__ == "__main__":
    main()
