"""第 13–16 讲：四台可以手推的机器。仓库根目录运行 python3 labs/13.py。

时间一律为各自模型的时钟周期（拍），从第 0 拍开始；容量用 B 或 32 位寄存器数。
几个模型不是串接的流水级，不能拿它们的利用率相乘来预测某款 GPU。
"""

from collections.abc import Sequence
from typing import NamedTuple


def _ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def branch_masks(labels: str, width: int = 8) -> list[int]:
    """每组依次执行公共入口、H 的四条、L 的两条、公共出口；空路径跳过。"""
    if width <= 0 or set(labels) - {"H", "L"}:
        raise ValueError("组宽须为正，路径只能是 H 或 L")
    masks = []
    for start in range(0, len(labels), width):
        group = labels[start : start + width]
        live = (1 << len(group)) - 1
        heavy = sum(1 << lane for lane, tag in enumerate(group) if tag == "H")
        light = live ^ heavy
        masks.append(live)
        if heavy:
            masks.extend([heavy] * 4)
        if light:
            masks.extend([light] * 2)
        masks.append(live)
    return masks


def resident_blocks(threads: int, regs: int, smem_bytes: int = 0, pools: int = 1) -> int:
    """整块准入上界。每 warp 按 256 个寄存器取整；共享内存传入已计费的 B/块。

    pools=4 是把寄存器等分、warp 不跨池的假想装箱规则，不含实际分配器的放置限制。
    """
    if not (1 <= threads <= 1024 and 1 <= regs <= 255):
        raise ValueError("线程数或每线程寄存器数超出模型范围")
    if smem_bytes < 0 or pools not in (1, 4):
        raise ValueError("共享内存不能为负，寄存器只比较单池与四池")
    warps = _ceil_div(threads, 32)
    per_warp = _ceil_div(regs * 32, 256) * 256
    rf_warps = (65536 // pools // per_warp) * pools
    limits = [32, 64 // warps, rf_warps // warps]
    if smem_bytes:
        limits.append((96 * 1024) // smem_bytes)
    return min(limits)


class Issue(NamedTuple):
    eligible: tuple[int, ...]  # 符合资格的 warp，按轮转优先级排列
    issued: str               # 例如 1B 表示 warp 1 更新累加器 B；- 为空拍


def issue_trace(warps: int, pattern: str, latency: int = 4,
                cycles: int = 12, gap: int = 1) -> list[Issue]:
    """一个单发射调度器。各 warp 顺序重复 pattern，同一字母表示同一条递推链。

    latency 是同链两次发射的最小拍距；gap 是整条执行管线的最小接收拍距。
    统计固定窗口内的发射，不等待最后一条指令写回。
    """
    if min(warps, latency, cycles, gap) <= 0 or not pattern:
        raise ValueError("并行度、拍数和指令序列必须非空")
    ready = [{} for _ in range(warps)]
    pc = [0] * warps
    first = pipe_ready = 0
    trace = []
    for t in range(cycles):
        order = ((first + d) % warps for d in range(warps))
        eligible = tuple(w for w in order if t >= pipe_ready
                         and t >= ready[w].get(pattern[pc[w]], 0))
        if not eligible:
            trace.append(Issue((), "-"))
            continue
        w = eligible[0]
        chain = pattern[pc[w]]
        ready[w][chain] = t + latency
        pc[w] = (pc[w] + 1) % len(pattern)
        first, pipe_ready = (w + 1) % warps, t + gap
        trace.append(Issue(eligible, f"{w}{chain}"))
    return trace


class Collection(NamedTuple):
    reads: tuple[tuple[int, int], ...]  # (指令序号, 源寄存器号)
    sent: int | None                     # 拍末送到执行端的指令，最多一条


def collect(sources: Sequence[Sequence[int]], slots: int = 3, banks: int = 4,
            writes: Sequence[int | None] = ()) -> list[Collection]:
    """已就绪、彼此独立的指令；sources 是扣掉转发/重用后仍须读取的源。

    拍初至多入队一条。每 bank 单端口；writes[t] 可指定优先占用的写回 bank。
    每槽每拍最多收一个源，老指令优先，槽内挑第一个可读源。拍末可直接送出。
    """
    if min(slots, banks) <= 0 or any(r < 0 for row in sources for r in row):
        raise ValueError("槽数和 bank 数须为正，寄存器号不能为负")
    if any(b is not None and not 0 <= b < banks for b in writes):
        raise ValueError("写回 bank 超出范围")
    live: dict[int, list[int]] = {}
    trace = []
    next_id = 0
    while live or next_id < len(sources):
        if next_id < len(sources) and len(live) < slots:
            live[next_id] = list(sources[next_id])
            next_id += 1
        t = len(trace)
        busy = set()
        if t < len(writes) and writes[t] is not None:
            busy.add(writes[t])
        reads = []
        for index, pending in live.items():
            for pos, reg in enumerate(pending):
                if reg % banks not in busy:
                    busy.add(reg % banks)
                    reads.append((index, pending.pop(pos)))
                    break
        sent = next((i for i, pending in live.items() if not pending), None)
        if sent is not None:
            del live[sent]
        trace.append(Collection(tuple(reads), sent))
    return trace


def systolic(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]],
             flow: str = "OS") -> tuple[list[list[int]], list[int]]:
    """整数矩阵单 tile：结果矩阵、每拍有效 MAC 数。WS 已装权重，不计移出结果。

    OS 的行、列、流分别是 M、N、K；WS 是 K、N、M。None 是气泡，0 是有效数。
    """
    if flow not in ("OS", "WS") or not a or not b or not b[0]:
        raise ValueError("需要 OS 或 WS 和非空矩阵")
    m, k, n = len(a), len(b), len(b[0])
    if any(len(row) != k for row in a) or any(len(row) != n for row in b):
        raise ValueError("矩阵不规整或内维不匹配")
    rows, steps = (m, k) if flow == "OS" else (k, m)
    east = [[None] * n for _ in range(rows)]
    south = [[None] * n for _ in range(rows)]
    result = [[0] * n for _ in range(m)]
    active = []
    for t in range(steps + rows + n - 2):
        macs = 0
        # 从右下往左上更新，读到的左邻和上邻仍是上一拍的值。
        for r in reversed(range(rows)):
            for c in reversed(range(n)):
                if c:
                    x = east[r][c - 1]
                elif 0 <= t - r < steps:
                    x = a[r][t - r] if flow == "OS" else a[t - r][r]
                else:
                    x = None
                if r:
                    y = south[r - 1][c]
                elif 0 <= t - c < steps:
                    y = b[t - c][c] if flow == "OS" else 0
                else:
                    y = None
                assert (x is None) == (y is None), "两条输入流未对齐"
                east[r][c], south[r][c] = x, y
                if x is None:
                    continue
                macs += 1
                if flow == "OS":
                    result[r][c] += x * y
                else:
                    south[r][c] = y + x * b[r][c]
                    if r == rows - 1:
                        result[t - r - c][c] = south[r][c]
        active.append(macs)
    return result, active


def os_cycles(m: int, n: int, k: int, rows: int, cols: int,
              overlap: bool = False) -> int:
    """固定物理矩形、尾块补齐。overlap 要求每个 PE 能无气泡交接相邻 tile。"""
    if min(m, n, k, rows, cols) <= 0:
        raise ValueError("矩阵和阵列维度必须为正")
    tiles = _ceil_div(m, rows) * _ceil_div(n, cols)
    wave = rows + cols - 2
    return tiles * k + (wave if overlap else tiles * wave)


def main() -> None:
    print("13 | 8 路，一条组指令占一拍；掩码最低位是 lane 0")
    for labels in ("HL" * 8, "H" * 8 + "L" * 8):
        masks = branch_masks(labels)
        useful = sum(mask.bit_count() for mask in masks)
        print(labels, f"{len(masks)} 拍，{useful}/{8 * len(masks)} 有效槽",
              " ".join(f"{mask:02x}" for mask in masks))

    print("14 | 每线程 37 个寄存器；每 SM 驻留块数上界（单池、四池）")
    for threads in (128, 320):
        print(f"{threads} 线程/块", [resident_blocks(threads, 37, pools=p) for p in (1, 4)])
    for warps, pattern in ((2, "A"), (2, "AB"), (2, "AABB"), (4, "A")):
        trace = issue_trace(warps, pattern)
        issued = sum(s.issued != "-" for s in trace)
        print(f"{warps} warp × {pattern}，{issued}/{len(trace)} 拍发射",
              " ".join(s.issued for s in trace))

    print("15 | 四条三源指令，拍末送出序号（- 为空拍）")
    hot = [(0, 4 + 8 * i, 8 + 8 * i) for i in range(4)]
    balanced = [(0, 1 + 4 * i, 2 + 4 * i) for i in range(4)]
    reused = [hot[0]] + [row[1:] for row in hot[1:]]
    for name, sources, slots in (("热 bank", hot, 3), ("热 bank 重用", reused, 3),
                                  ("分散", balanced, 2), ("分散", balanced, 3)):
        steps = collect(sources, slots)
        print(f"{name}，{slots} 槽，{len(steps)} 拍",
              " ".join("-" if s.sent is None else str(s.sent) for s in steps))

    print("16 | 逐跳传递；每拍有效 MAC 数与结果")
    for flow in ("OS", "WS"):
        result, macs = systolic([[1, 2, 3], [4, 5, 6]], [[1, 2], [3, 4], [5, 6]], flow)
        print(flow, macs, result)
    for m, k in ((2, 64), (8, 64), (2, 4)):
        for overlap in (False, True):
            times = [os_cycles(m, 32, k, r, c, overlap) for r, c in ((8, 8), (2, 32))]
            print(f"M={m}, N=32, K={k}, 接续={overlap}，8×8、2×32 拍数", times)


if __name__ == "__main__":
    main()
