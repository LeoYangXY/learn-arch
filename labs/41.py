"""第 41–44 讲：数端口、逐有向边数流、逐资源数字节。均为上界，非实测。

从课程根目录运行 python3 labs/41.py。带宽一律是十进制 GB/s；
除明确写作 TX+RX 外，每个方向独立计费。只用 Python 3.10+ 标准库。
"""

from collections import Counter
from itertools import pairwise, product
from typing import NamedTuple


class Plan(NamedTuple):
    down: int         # 每叶接端点的口数
    up: int           # 每叶安装的上行数，也就是脊数
    endpoints: int
    trunks: int       # 叶脊链路，不含端点线


def leaf_plans(radix: int, leaves: int, failed: int = 0, strict: bool = False) -> list[Plan]:
    """完整叶脊网；失去整台脊后重新接纳连接。先最大端点数，再最少线。"""
    if not 2 <= leaves <= radix or failed < 0:
        raise ValueError("叶数须在 2 到 radix 之间，失效脊数不能为负")
    plans = []
    for down in range(radix - 1, 0, -1):
        needed = 2 * down - 1 if strict else down
        for up in range(1, radix - down + 1):  # 允许留空口
            if up - failed >= needed:
                plans.append(Plan(down, up, leaves * down, leaves * up))
    return plans


def color_flows(spines: int, flows: list[tuple[int, int]], pinned: tuple[int, ...] = ()):
    """小网穷举：每对为源叶、目的叶；锁住前几条已有流的脊号。无解返回 None。"""
    if spines < 1 or len(pinned) > len(flows) or any(not 0 <= c < spines for c in pinned):
        raise ValueError("锁定的流数或脊号无效")
    if any(src == dst for src, dst in flows):
        raise ValueError("同叶流在叶内完成，不进此模型")
    for rest in product(range(spines), repeat=len(flows) - len(pinned)):
        colors = pinned + rest
        # 同一条全双工线的两个方向独立。重复的叶对不能合并。
        tx = {(src, c) for (src, _), c in zip(flows, colors)}
        rx = {(dst, c) for (_, dst), c in zip(flows, colors)}
        if len(tx) == len(rx) == len(flows):
            return colors
    return None


def torus_path(src: int, dst: int, tie: int, chord: bool = False) -> list[int]:
    """6×6 行优先编号。先 x 后 y，等长按 tie 取 ±1；弦只跨 x 的对点。"""
    if src not in range(36) or dst not in range(36) or tie not in (-1, 1):
        raise ValueError("路由器号应为 0–35，等长方向取 ±1")
    path = [src]
    for stride in (1, 6):
        here, target = src // stride % 6, dst // stride % 6
        delta = (target - here) % 6
        step = tie if delta == 3 else (1 if delta < 3 else -1)
        if chord and stride == 1 and delta == 3:
            step = 3
        while here != target:
            nxt = (here + step) % 6
            path.append(path[-1] + stride * (nxt - here))
            here = nxt
    return path


def dragon_path(src: int, dst: int, via: int | None = None) -> list[int]:
    """9 组，每组 4 台；距离 1、2 的出口在组内 0 号，3、4 在 1 号，依次类推。"""
    if src not in range(36) or dst not in range(36) or (via is not None and via not in range(9)):
        raise ValueError("路由器号应为 0–35，中转组号应为 0–8")

    def gateway(group, peer):
        return 4 * group + ((peer - group) % 9 - 1) // 2

    path = [src]
    for group in (via, dst // 4):
        current = path[-1] // 4
        if group is None or current == group:
            continue
        out = gateway(current, group)
        if path[-1] != out:
            path.append(out)
        path.append(gateway(group, current))
    if path[-1] != dst:
        path.append(dst)
    return path


def edge_loads(topology: str, pattern: str) -> Counter[tuple[int, int]]:
    """72 个端点各发一条等速流，目的端点保留奇偶号。返回每条有向边承载的流数。"""
    if topology not in ("torus", "positive", "chord", "dragon", "relay"):
        raise ValueError("未知的拓扑或选路")
    if topology == "relay" and pattern != "shift8":
        raise ValueError("这套中转表只为下一组置换设计")
    loads = Counter()
    for e in range(72):
        src = e // 2
        sign = 1 if e % 2 == 0 else -1
        dst = {
            "shift8": (src + 4) % 36,
            "opposite_y": (src + 18) % 36,
            "opposite_x": src // 6 * 6 + (src % 6 + 3) % 6,
            "neighbor_y": (src + sign * 6) % 36,
        }[pattern]
        if topology in ("dragon", "relay"):
            via = None
            if topology == "relay" and e % 8:
                via = (src // 4 + 1 + e % 8) % 9
            path = dragon_path(src, dst, via)
        else:
            path = torus_path(src, dst, 1 if topology == "positive" else sign, topology == "chord")
        loads.update(pairwise(path))
    return loads


def read_ceilings(aa: int, ab: int, ba: int, bb: int, useful_bytes: int = 128) -> dict[str, float]:
    """AB 表示 A 读 B 的次数。返回各忙碌资源限定的全系统有用读带宽（GB/s）。"""
    reads = aa + ab + ba + bb
    if min(aa, ab, ba, bb) < 0 or not reads or not 1 <= useful_bytes <= 128:
        raise ValueError("需要非空、非负的行请求计数，每行用 1–128 B")
    # (单向服务能力 GB/s, 每批实际服务字节)。250 × 90% 已扣一次物理开销。
    resources = {
        "A→B": (225, 16 * ab + 144 * ba),
        "B→A": (225, 16 * ba + 144 * ab),
        "HBM-A": (800, 128 * (aa + ba)),
        "HBM-B": (800, 128 * (ab + bb)),
    }
    return {name: rate * reads * useful_bytes / size
            for name, (rate, size) in resources.items() if size}


class RackBook(NamedTuple):
    links: int
    gpu_tx_GBs: int
    all_tx_GBs: int
    all_tx_rx_GBs: int
    half_tx_GBs: int


def rack_book(gpus: int, links: int, switches: int, ports: int, link_tx_GBs: int) -> RackBook:
    """全部端口只接 GPU 与交换芯片。配平插口不证明连通性或无阻塞。"""
    if min(gpus, links, switches, ports, link_tx_GBs) <= 0 or gpus * links != switches * ports:
        raise ValueError("须为正数且端点侧与交换侧端口配平")
    tx = links * link_tx_GBs
    return RackBook(gpus * links, tx, gpus * tx, 2 * gpus * tx, (gpus // 2) * tx)


def main():
    print("41  最大端点设计（down、up、端点数、叶脊链路数）")
    for failed, strict in product((0, 1), (False, True)):
        print(f"失效脊={failed} 严格={strict}", leaf_plans(16, 16, failed, strict)[0])
    flows = [(0, 2), (2, 1), (0, 1)]
    print("锁两条 / 可重排 / 多一脊仍锁两条：",
          color_flows(2, flows, (0, 1)), color_flows(2, flows), color_flows(3, flows, (0, 1)))

    print("\n42  固定置换、固定路径，每方向 50 GB/s，等速单流上界")
    for pattern in ("shift8", "opposite_y", "opposite_x", "neighbor_y"):
        for topology in ("torus", "positive", "chord", "dragon", "relay"):
            if topology == "relay" and pattern != "shift8":
                continue
            loads = edge_loads(topology, pattern)
            peak = max(loads.values())
            print(f"{pattern:11} {topology:8} 总跳={loads.total():3} 最忙边={peak} "
                  f"上界={50 / peak:.2f} GB/s")

    print("\n43  AA、AB、BA、BB 读次数，每行有用字节；全系统上界")
    for batch in ((1, 1, 1, 1, 128), (3, 1, 1, 3, 128), (4, 1, 1, 4, 128),
                  (0, 1, 0, 1, 128), (1, 1, 1, 1, 32), (5, 1, 3, 7, 64)):
        bounds = read_ceilings(*batch)
        cap = min(bounds.values())
        print(batch, f"{cap:.2f} GB/s", [name for name, rate in bounds.items() if rate == cap])

    print("\n44  对称端口账（GB/s）；第二行为假设移除两平面")
    for planes in (18, 16):
        print(rack_book(72, planes, planes, 72, 50))


if __name__ == "__main__":
    main()
