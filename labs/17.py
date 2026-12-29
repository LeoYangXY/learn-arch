"""第 17–20 讲：四个独立的反事实实验。只用标准库，不探测本机硬件。

从 learn-arch 根目录运行 python3 labs/17.py。地址以 B 计，时间以 ns 计。
不要把不同实验的计数相加：它们分别隔离放置、并发、访存布局和翻译。
"""

from collections import Counter, OrderedDict, deque
from collections.abc import Iterable
from dataclasses import dataclass


def split_address(address: int, line_bytes: int, sets: int) -> tuple[int, int, int]:
    """按整行交错放置，返回 (tag, set, offset_bytes)。"""
    if address < 0 or min(line_bytes, sets) <= 0:
        raise ValueError("地址非负，行长和组数为正")
    line, offset = divmod(address, line_bytes)
    tag, index = divmod(line, sets)
    return tag, index, offset


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    fill_bytes: int = 0
    write_bytes: int = 0


def cache(
    trace: Iterable[tuple[str, int]],
    *,
    sets: int = 64,
    ways: int = 2,
    line_bytes: int = 64,
    policy: str = "LRU",
    write_back: bool = True,
    write_allocate: bool = True,
) -> CacheStats:
    """串行、冷启动、对齐的 4 B 操作。计下一级载荷，含末尾脏行写回。"""
    if min(sets, ways, line_bytes) <= 0 or line_bytes % 4:
        raise ValueError("组数和路数为正，行长是 4 B 的正整数倍")
    if policy not in ("LRU", "FIFO"):
        raise ValueError("替换策略仅支持 LRU、FIFO")
    # 每组按淘汰优先级排列，最左边先离开；值是脏位。
    groups = [OrderedDict() for _ in range(sets)]
    stats = CacheStats()
    for op, address in trace:
        if op not in ("R", "W") or address % 4:
            raise ValueError("操作为 R 或 W，地址必须按 4 B 对齐")
        tag, index, _ = split_address(address, line_bytes, sets)
        group = groups[index]
        if tag in group:
            stats.hits += 1
            if policy == "LRU":
                group.move_to_end(tag)
        else:
            stats.misses += 1
            if op == "W" and not write_allocate:
                stats.write_bytes += 4
                continue
            if len(group) == ways:
                _, dirty = group.popitem(last=False)
                if dirty:
                    stats.write_bytes += line_bytes
            stats.fill_bytes += line_bytes
            group[tag] = False
        if op == "W":
            if write_back:
                group[tag] = True
            else:
                stats.write_bytes += 4
    stats.write_bytes += line_bytes * sum(sum(g.values()) for g in groups)
    return stats


@dataclass
class ReadRun:
    fills: int = 0
    merges: int = 0
    hits: int = 0
    blocked_ns: int = 0
    reply_queue_ns: int = 0
    elapsed_ns: int = 0


def read_window(
    lines: Iterable[int],
    *,
    mshrs: int,
    latency_ns: int = 120,
    issue_gap_ns: int = 10,
    reply_gap_ns: int = 10,
) -> ReadRun:
    """按行号给出独立读，顺序接纳。无替换，合并目标不限，命中另走 1 ns 通道。

    新行最早在 latency_ns 后交付，回包间隔至少 reply_gap_ns。
    先交付再接纳。满表只挡住队首的新行，所占用的槽直到整行交付才释放。
    """
    if min(mshrs, latency_ns, issue_gap_ns, reply_gap_ns) <= 0:
        raise ValueError("槽数和各时间参数必须为正")
    filled_at = {}
    releases = deque()  # 所有新行基础延迟相同，故释放时刻有序
    now = next_reply = 0
    run = ReadRun()
    for line in lines:
        if line < 0:
            raise ValueError("行号必须非负")
        if line in filled_at:
            if filled_at[line] > now:
                run.merges += 1
                done = filled_at[line]
            else:
                run.hits += 1
                done = now + 1
        else:
            while releases and releases[0] <= now:
                releases.popleft()
            if len(releases) == mshrs:
                free_at = releases.popleft()
                run.blocked_ns += free_at - now
                now = free_at
            earliest = now + latency_ns
            done = max(earliest, next_reply)
            run.reply_queue_ns += done - earliest
            next_reply = done + reply_gap_ns
            filled_at[line] = done
            releases.append(done)
            run.fills += 1
        run.elapsed_ns = max(run.elapsed_ns, done)
        now += issue_gap_ns
    return run


def global_segments(words: Iterable[int]) -> int:
    """同一条标量指令：4 B 字号覆盖了多少个对齐的 32 B 段？"""
    return len({word // 8 for word in words})


def bank_rounds(words: Iterable[int], ports: int = 1) -> int:
    """一次读，32 个 bank，各有 ports 个读口；同一 4 B 字广播。"""
    if ports <= 0:
        raise ValueError("读口数必须为正")
    loads = Counter(word % 32 for word in set(words))
    busiest = max(loads.values(), default=0)
    return (busiest + ports - 1) // ports


def tile_word(row: int, col: int, layout: str) -> int:
    """32×32 逻辑块的物理字号。xor 是标量教学排列，不是 TMA 编码。"""
    if not (0 <= row < 32 and 0 <= col < 32):
        raise ValueError("行列号超出 32×32 块")
    if layout == "plain":
        return 32 * row + col
    if layout == "pad":
        return 33 * row + col
    if layout == "xor":
        return 32 * row + (col ^ row)
    raise ValueError("未知排布")


def tlb_misses(addresses: Iterable[int], page_bytes: int, entries: int) -> int:
    """单地址空间、全相联 LRU。只复用标签查找，未命中不表示搬页。"""
    reads = (("R", addr) for addr in addresses)
    return cache(reads, sets=1, ways=entries, line_bytes=page_bytes).misses


def main() -> None:
    print("[17] 冷启动，串行查找；流量单位 B，含末尾写回")
    for stride, ways in ((4096, 2), (4160, 2), (4096, 4)):
        trace = [("R", 0x13A4 + i * stride) for i in range(3)] * 4
        result = cache(trace, sets=128 // ways, ways=ways)
        print(f"stride_B={stride}, ways={ways}: {result}")
    stores = [("W", 0)] * 20
    for wb, wa in ((True, True), (False, True), (False, False)):
        result = cache(stores, write_back=wb, write_allocate=wa)
        print(f"write_back={wb}, write_allocate={wa}: {result}")

    print("[18] 时间单位 ns；reply_queue_ns 为各行累计排队，非墙钟时间")
    demo = read_window([0, 0, 1, 0, 2, 0], mshrs=2, latency_ns=10,
                       issue_gap_ns=1, reply_gap_ns=1)
    print("A A B A C A:", demo)
    for gap, slots in ((10, 1), (10, 4), (10, 8), (10, 12), (10, 24), (2, 12), (2, 24)):
        run = read_window(range(120), mshrs=slots, issue_gap_ns=gap)
        print(f"issue_gap_ns={gap}, mshrs={slots}: {run}")

    print("[19] 单条指令：全局段数、共享 SRAM 读服务轮数")
    print("连续、偏一字、跨 32 字的段数:",
          [global_segments(i * step + off for i in range(32))
           for step, off in ((1, 0), (1, 1), (32, 0))])
    for layout in ("plain", "pad", "xor"):
        column = bank_rounds(tile_word(i, 0, layout) for i in range(32))
        diagonal = bank_rounds(tile_word(i, i, layout) for i in range(32))
        print(f"{layout}: column={column}, diagonal={diagonal}")

    print("[20] 同一批 65 个字按序读四轮；只计 TLB 未命中")
    for step, page, entries in ((4096, 4096, 64), (4096, 4096, 65),
                                (4096, 2**21, 64), (2**21, 2**21, 64)):
        addresses = [i * step for i in range(65)] * 4
        count = tlb_misses(addresses, page, entries)
        print(f"stride_B={step}, page_B={page}, entries={entries}: misses={count}")


if __name__ == "__main__":
    main()
