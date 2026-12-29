"""第 49–52 讲的纸上机器。运行 python3 labs/49.py，无需 CUDA。

B、MB、GB/s 全用十进制；us 表示微秒，Mps 表示每秒百万次（即每微秒次数）。
所有数值都是教学假设。端点是稳态上限，流水是指定调度，MoE 是三段串行。
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import ceil


def latency_us(
    payload_B: int, stages_GBps: Sequence[float], fixed_us: float,
    *, setup_us: float = 0, reuse: int = 1,
) -> float:
    """单个消息依次走完各段。一次性建立费用由 reuse 个消息平摊。"""
    if payload_B < 0 or fixed_us < 0 or setup_us < 0 or reuse < 1:
        raise ValueError("字节和时间不能为负，复用次数至少为 1")
    if not stages_GBps or min(stages_GBps) <= 0:
        raise ValueError("至少需要一段正带宽的路径")
    return setup_us / reuse + fixed_us + sum(payload_B / (1000 * b) for b in stages_GBps)


@dataclass(frozen=True)
class Endpoint:
    request_Mps: float
    doorbell_Mps: float
    completion_Mps: float
    min_sq_slots: int
    min_remote_slots: int
    ceiling_GBps: float


def endpoint(
    payload_B: int, remote_slots: int, *, sq_slots: int = 256,
    link_GBps: float = 80, retire_us: float = 3, credit_us: float = 8,
) -> Endpoint:
    """匀速提交；每 4 项敲门，每 8 项回收一次，组尾对齐门铃。"""
    if min(payload_B, remote_slots, link_GBps, retire_us, credit_us) <= 0 or sq_slots < 8:
        raise ValueError("参数须为正，发送队列至少容纳一整组")
    rate = 1000 * link_GBps / payload_B
    # 50 M项/s 发射，12 M门铃/s，6 M完成/s。最早入组者多等 7 个间隔。
    max_Mps = min(50, 12 * 4, 6 * 8, (sq_slots - 7) / retire_us, remote_slots / credit_us)
    # 搬运器 96 GB/s，转发每字节一写一读，剩余 HBM 带宽 192 GB/s。
    ceiling = min(link_GBps, 96, 192 / 2, max_Mps * payload_B / 1000)
    return Endpoint(rate, rate / 4, rate / 8, ceil(rate * retire_us) + 7,
                    ceil(rate * credit_us), ceiling)


@dataclass(frozen=True)
class Tile:
    """未计 HBM 争用的逻辑时钟；槽位在 done_us 才能复用。"""
    copy_start_us: float
    ready_us: float
    gemm_start_us: float
    done_us: float


@dataclass(frozen=True)
class Pipeline:
    tiles: tuple[Tile, ...]
    buffer_MB: float
    traffic_MB: float
    hbm_floor_us: float
    elapsed_us: float


def pipeline(
    chunks: int, slots: int, *, hbm_GBps: float = 800,
    reload_weights: bool = True, sm_tax: float = 0,
) -> Pipeline:
    """对称两卡 AG+GEMM。先排无争用时序，再按共享 HBM 等比例放慢。

    逻辑时间轴上，每段工作均匀消耗带宽。超限时所有活动阶段同比减速，
    所以相对进度和事件顺序不变。sm_tax 是独立于 HBM 的计算耗时增幅。
    """
    if chunks < 1 or 2000 % chunks or slots < 1 or hbm_GBps <= 0 or sm_tax < 0:
        raise ValueError("分块数须整除 2000，槽位和带宽须为正，计算税不能为负")
    copy_us = 2 + 80 / chunks
    gemm_us = (1 + 60 / chunks) * (1 + sm_tax)
    local_us = 60 * (1 + sm_tax)
    remote_MB = 16 / chunks + (8 if reload_weights else 0)
    tiles: list[Tile] = []
    # 每个事件记录需求变化，单位 GB/s；完成时减去该阶段占用。
    changes: dict[float, float] = defaultdict(float)

    def demand(start_us: float, end_us: float, work_MB: float) -> None:
        rate = 1000 * work_MB / (end_us - start_us)
        changes[start_us] += rate
        changes[end_us] -= rate

    demand(0, local_us, 24)
    for i in range(chunks):
        free = tiles[i - slots].done_us if i >= slots else 0
        start = max(tiles[-1].ready_us if tiles else 0, free)
        ready = start + copy_us
        compute = max(tiles[-1].done_us if tiles else local_us, ready)
        done = compute + gemm_us
        tiles.append(Tile(start, ready, compute, done))
        demand(start, ready, 16 / chunks)  # 本卡同时发、收
        demand(compute, done, remote_MB)

    last_us = rate = elapsed_us = 0.0
    for now_us in sorted(changes):
        elapsed_us += (now_us - last_us) * max(1, rate / hbm_GBps)
        rate += changes[now_us]
        last_us = now_us
    total_MB = 24 + 16 + chunks * remote_MB
    return Pipeline(tuple(tiles), min(slots, chunks) * 8 / chunks, total_MB,
                    1000 * total_MB / hbm_GBps, elapsed_us)


# 每一对是一个 token 已经选定的逻辑专家，位置决定权重 3/4 和 1/4。
ROUTES = (("A", "B"),) * 4 + (("A", "C"),) * 2 + (("A", "L"), ("B", "C"))
OUTPUT = {"A": 2, "B": 10, "C": 6, "L": 4}  # 用一个坐标检查加权结果


@dataclass(frozen=True)
class MoE:
    gpu_rows: dict[str, int]     # 每组 8 个 token 的分配数
    domain_rows: dict[str, int]  # 每组、每个远端域的不同 token 数
    outputs: tuple[float, ...]
    dispatch_B: int             # 以下均为整个批次
    combine_B: int
    expert_us: float
    serial_us: float


def moe(
    replica_rows: Iterable[int] = (), *, groups: int = 1000,
    dedup: bool = True, partial_sum: bool = True, swap_ac: bool = False,
) -> MoE:
    """所有 token 来自 S0；GPU 名首字母表示域。只改 A 的服务位置，不改路由。"""
    moved = set(replica_rows)
    valid = {i for i, pair in enumerate(ROUTES) if "A" in pair}
    if groups < 1 or not moved <= valid:
        raise ValueError("批次数量须为正，只有选中 A 的 token 能迁往 A 的副本")
    home = {"A": "X0", "B": "X1", "C": "Y0", "L": "S0"}
    if swap_ac:
        home["A"], home["C"] = home["C"], home["A"]
    gpu_rows, domain_rows = Counter(), Counter()
    outputs = []
    remote_pairs = 0
    for i, pair in enumerate(ROUTES):
        partials = defaultdict(float)
        destinations = set()
        for expert, weight in zip(pair, (0.75, 0.25)):
            gpu = "Y1" if expert == "A" and i in moved else home[expert]
            domain = gpu[0]
            gpu_rows[gpu] += 1
            if domain != "S":
                remote_pairs += 1
                destinations.add(domain)
            partials[domain if partial_sum else gpu] += weight * OUTPUT[expert]
        domain_rows.update(sorted(destinations))
        outputs.append(sum(partials.values()))
    contacts = sum(domain_rows.values())
    dispatch_B = groups * 4000 * (contacts if dedup else remote_pairs)
    combine_B = groups * 8000 * (contacts if partial_sum else remote_pairs)
    expert_us = groups * max(gpu_rows.values()) / 5
    serial_us = dispatch_B / 100_000 + expert_us + combine_B / 100_000
    return MoE(dict(gpu_rows), dict(domain_rows), tuple(outputs),
               dispatch_B, combine_B, expert_us, serial_us)


def main() -> None:
    print("49 单消息 us：主机暂存 / 主机直通 / GPU 直提 / 主机直通含建表摊销")
    for size in (4000, 4_000_000):
        print(f"{size} B: {latency_us(size, [50, 40, 50], 2):.3f} / "
              f"{latency_us(size, [40], 2):.3f} / {latency_us(size, [40], 0.8):.3f} / "
              f"{latency_us(size, [40], 2, setup_us=24, reuse=200):.3f}")
    print("50 满速所需请求、门铃、完成（百万次/s），最小槽数与实际配置上限")
    for size, slots in ((2000, 256), (2000, 512), (256, 512), (2048, 512)):
        e = endpoint(size, slots)
        print(f"{size} B, 远端 {slots} 槽: {e.request_Mps:g}, {e.doorbell_Mps:g}, "
              f"{e.completion_Mps:g}; SQ≥{e.min_sq_slots}, 远端≥{e.min_remote_slots}; "
              f"≤{e.ceiling_GBps:g} GB/s")
    print("51 分块/槽数：缓冲 MB，HBM 流量 MB，逻辑完成 / HBM 下界 / 模型完成 us")
    for n, slots in ((1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (4, 4), (8, 4)):
        p = pipeline(n, slots)
        print(f"{n}/{slots}: {p.buffer_MB:g}, {p.traffic_MB:g}, "
              f"{p.tiles[-1].done_us:g} / {p.hbm_floor_us:g} / {p.elapsed_us:.3f}")
    print(f"8/4 权重复用 {pipeline(8, 4, reload_weights=False).elapsed_us:g} us；"
          f"4/2 计算税 25% {pipeline(4, 2, sm_tax=0.25).elapsed_us:g} us")
    print("52 每组 GPU/域计数，整批发回 MB，专家/串行完成 us")
    for name, m in (
        ("逐专家", moe(dedup=False, partial_sum=False)), ("按域", moe()),
        ("换位", moe(swap_ac=True)), ("迁 4,5", moe((4, 5))), ("迁 0,1", moe((0, 1))),
    ):
        print(f"{name}: {m.gpu_rows}, {m.domain_rows}, {m.dispatch_B / 1e6:g}/"
              f"{m.combine_B / 1e6:g} MB, {m.expert_us:g}/{m.serial_us:g} us")


if __name__ == "__main__":
    main()
