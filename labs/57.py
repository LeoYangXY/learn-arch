"""第 57–60 讲的纸上机器。python3 labs/57.py；不读时钟，不模拟 GPU。

容量以 B 计，MiB、GiB 用二进制；GB/s、TB/s、TFLOP/s 用十进制。
第 57、58 讲算资源下界；第 59 讲故意换成能手算的假想服务时间。
"""

from collections import deque
from dataclasses import dataclass
from math import ceil


MiB, GiB = 2**20, 2**30

# 32 个相同主干块，无 embedding、末端词表投影、偏置和归一化。
DENSE_PARAMS = 32 * (2 * 4096**2 + 2 * 4096 * 1024 + 3 * 4096 * 11008)


@dataclass(frozen=True)
class Linear:
    flops: int
    weight_bytes: int  # 包含可选的缩放因子
    activation_bytes: int  # 一次读 X、一次写 Y；不是峰值活跃集

    @property
    def traffic_bytes(self) -> int:
        return self.weight_bytes + self.activation_bytes

    @property
    def intensity(self) -> float:
        return self.flops / self.traffic_bytes

    def lower_us(self, tflops: float = 600, hbm_tb_s: float = 3) -> float:
        """冷权重、无重读、计算与搬运可完全重叠的微秒下界。"""
        if min(tflops, hbm_tb_s) <= 0:
            raise ValueError("资源速率须为正")
        return max(self.flops / (tflops * 1e6), self.traffic_bytes / (hbm_tb_s * 1e6))


def gemm(m: int, k: int = 4096, n: int = 4096, *, w8_group: int = 0) -> Linear:
    """X、Y 均为 BF16；正的 w8_group 表示每列沿 K 分组的 W8，组存 FP32 尺度。"""
    if min(m, k, n) <= 0 or w8_group < 0:
        raise ValueError("维度须为正，组长不能为负")
    weights = 2 * k * n
    if w8_group:
        weights = k * n + 4 * n * ceil(k / w8_group)
    return Linear(2 * m * k * n, weights, 2 * m * (k + n))


def causal_pairs(chunks: list[tuple[int, int]]) -> int:
    """每对是同一条序列的 (已有位置数, 本轮连续的新位置数)，含对角线。"""
    pairs = 0
    for history, rows in chunks:
        if history < 0 or rows <= 0:
            raise ValueError("历史非负，本轮至少一行")
        pairs += history * rows + rows * (rows + 1) // 2
    return pairs


def grouped_dot(x: list[float], w: list[float], group: int) -> float:
    """对称 INT8 教具；每组独立量化，整数局部和，反缩放后用 Python float 加。"""
    if group <= 0 or not x or len(x) != len(w):
        raise ValueError("两向量须等长非空，组长须为正")

    def quantize(values):
        scale = max(map(abs, values)) / 127 or 1.0  # 全零组
        return [round(v / scale) for v in values], scale

    result = 0.0
    for start in range(0, len(x), group):
        a, sx = quantize(x[start:start + group])
        b, sw = quantize(w[start:start + group])
        result += sum(u * v for u, v in zip(a, b)) * sx * sw
    return result


# 以下均为一条序列跨所有层的逻辑槽，不计 TP 复制、元数据、对齐。
GQA_BYTES = 32 * 8 * (128 + 128) * 2
MLA_BYTES = 61 * (512 + 64) * 2


@dataclass(frozen=True)
class Pages:
    mappings: int
    physical_blocks: int
    allocated_slots: int
    tail_slots: int
    logical_reads: int  # 各请求各扫一遍，未假定共享块在 HBM 上也只读一次


def pages(lengths: list[int], block: int, shared_prefix: int = 0) -> Pages:
    """所有序列共享同一段完整前缀块，余下各自独占，不模拟 COW 瞬态。"""
    if block <= 0 or not lengths or not 0 <= shared_prefix <= min(lengths):
        raise ValueError("检查块长、序列长度和公共前缀")
    mappings = sum(ceil(length / block) for length in lengths)
    saved = (len(lengths) - 1) * (shared_prefix // block)
    physical = mappings - saved
    tail = mappings * block - sum(lengths)
    return Pages(mappings, physical, physical * block, tail, sum(lengths))


def decode_bytes(lengths: list[int]) -> int:
    """示例主干：读一次 BF16 权重，扫旧 GQA，写每条的新槽；省略其他激活。"""
    if not lengths or min(lengths) < 0:
        raise ValueError("需非空批，已有长度不能为负")
    return DENSE_PARAMS * 2 + (sum(lengths) + len(lengths)) * GQA_BYTES


@dataclass(frozen=True)
class Request:
    name: str
    arrival_ms: int
    prompt: int
    outputs: int  # 回放终止条件；调度器不按未来长度排序

    def __post_init__(self):
        if self.arrival_ms < 0 or min(self.prompt, self.outputs) <= 0:
            raise ValueError("到达时间非负，输入和输出至少各一枚")


@dataclass(frozen=True)
class Stream:
    arrival_ms: int
    tokens_ms: tuple[int, ...]

    @property
    def ttft_ms(self) -> int:
        return self.tokens_ms[0] - self.arrival_ms

    @property
    def itl_ms(self) -> tuple[int, ...]:
        return tuple(b - a for a, b in zip(self.tokens_ms, self.tokens_ms[1:]))

    @property
    def tpot_ms(self) -> float | None:
        gaps = self.itl_ms
        return sum(gaps) / len(gaps) if gaps else None

    def meets(self, ttft_ms: int, tpot_ms: float, max_itl_ms: int) -> bool:
        if self.ttft_ms > ttft_ms:
            return False
        mean = self.tpot_ms
        return mean is None or (mean <= tpot_ms and max(self.itl_ms) <= max_itl_ms)


def replay(requests: list[Request], budget: int) -> dict[str, Stream]:
    """迭代边界决策；先续所有 D，余量按到达顺序分给 P。假定 KV 足够。

    本轮用时 = 2 ms + 每个输入行 1 ms；所有输出在轮末交付。最后一段
    prefill 给出首枚输出，不在同一轮再解一次。相同时刻保持输入顺序。
    """
    if budget <= 0 or len({r.name for r in requests}) != len(requests):
        raise ValueError("预算须为正，名字不能重复")
    prefills = deque(sorted(requests, key=lambda r: r.arrival_ms))
    remaining = {r.name: r.prompt for r in requests}
    times = {r.name: [] for r in requests}
    decodes = []
    now_ms = 0
    while prefills or decodes:
        if not decodes:
            now_ms = max(now_ms, prefills[0].arrival_ms)
        free = budget - len(decodes)
        emit = decodes.copy()
        while free and prefills and prefills[0].arrival_ms <= now_ms:
            r = prefills[0]
            take = min(free, remaining[r.name])
            free -= take
            remaining[r.name] -= take
            if remaining[r.name] == 0:
                emit.append(prefills.popleft())
        now_ms += 2 + budget - free
        decodes = []
        for r in emit:
            times[r.name].append(now_ms)
            if len(times[r.name]) < r.outputs:
                decodes.append(r)
    return {r.name: Stream(r.arrival_ms, tuple(times[r.name])) for r in requests}


def link_finish_ms(jobs: list[tuple[float, int]], gb_s: float) -> list[float]:
    """单向、非抢占、无启动开销。按就绪次序输入 (就绪 ms, 有效载荷 B)。"""
    if gb_s <= 0:
        raise ValueError("单向有效 GB/s 须为正")
    ready_prev = free_ms = 0.0
    finishes = []
    for ready_ms, size in jobs:
        if ready_ms < ready_prev or size < 0:
            raise ValueError("时间非负且有序，字节数非负")
        free_ms = max(ready_ms, free_ms) + size / (gb_s * 1e6)
        finishes.append(free_ms)
        ready_prev = ready_ms
    return finishes


EXPERT_PARAMS = 3 * 7168 * 2048


def touched(tokens: int, experts: int = 256, top_k: int = 8) -> float:
    """每行均匀选 top_k 个不同专家，各行独立；返回不同路由专家数的均值。"""
    if tokens < 0 or not 1 <= top_k <= experts:
        raise ValueError("检查 token 数和路由参数")
    return experts * (1 - (1 - top_k / experts) ** tokens)


def train_payload(tokens: int, remote_nodes: int) -> tuple[int, int]:
    """假设每个远端节点只收一份 FP8、局部合并后只回一份 BF16；不计头和尺度。"""
    if min(tokens, remote_nodes) < 0:
        raise ValueError("位置数和远端数不能为负")
    dispatch = tokens * remote_nodes * 7168
    return dispatch, 2 * dispatch


def main():
    print("57  单个投影；三列下界单位 µs，配置为 TFLOP/s 与 TB/s")
    for rows in (1, 32, 221, 222, 2048):
        op = gemm(rows)
        print(f"M={rows:4}  {op.intensity:7.2f} FLOP/B  600/3={op.lower_us():7.2f}"
              f"  1200/3={op.lower_us(1200, 3):6.2f}  600/6={op.lower_us(600, 6):7.2f}")
    print("因果位置对 P/D:", causal_pairs([(0, 2048)]), causal_pairs([(8192, 1)] * 32))
    print("W8A16 M=32 流量 MiB:", gemm(32, w8_group=128).traffic_bytes / MiB)
    x, w = [1, 1, 1270, 1270], [1, 1, 1, -1]
    print("INT8 点积，组长 4/2:", grouped_dot(x, w, 4), grouped_dot(x, w, 2))

    print("58  块长、公共前缀、映射数、物理槽、尾空槽、逻辑读槽")
    for block in (8, 16, 32):
        for prefix in (0, 16):
            p = pages([17, 31, 33], block, prefix)
            print(block, prefix, p.mappings, p.allocated_slots, p.tail_slots, p.logical_reads)
    for batch in (17, 18, 32):
        traffic = decode_bytes([8192] * batch)
        print(f"批 {batch}: {traffic/GiB:.4f} GiB/步，3 TB/s 下界 {traffic/3e9:.3f} ms")
    print("MLA 8192 位置 MiB:", 8192 * MLA_BYTES / MiB)

    print("59  轮预算、到达与每枚输出时间（ms），同批回放至排空")
    jobs = [Request("A", 0, 4, 5), Request("B", 6, 12, 3)]
    for budget in (16, 5):
        result = replay(jobs, budget)
        for name, s in result.items():
            print(budget, name, s.arrival_ms, s.tokens_ms, "TTFT/TPOT/最大 ITL (ms):",
                  s.ttft_ms, s.tpot_ms, max(s.itl_ms))
        elapsed_s = max(s.tokens_ms[-1] for s in result.values()) / 1000
        good = sum(s.meets(22, 7, 8) for s in result.values())
        print(f"{good}/2 达标，{good/elapsed_s:.2f} 达标请求/s")
    print("25 GB/s，共享出口完成时刻 ms:", link_finish_ms([(0, 4096 * GQA_BYTES)] * 3, 25))

    print("60  V3 专家参数量：常驻、单位置用到（不含其他层）")
    print(58 * 257 * EXPERT_PARAMS, 58 * 9 * EXPERT_PARAMS)
    for tokens in (1, 32, 128, 1024):
        print(f"{tokens} 行：平均触达 {touched(tokens):.2f} 个路由专家")
    out, back = train_payload(1024, 3)
    print("训练示例，发/回 MiB:", out / MiB, back / MiB)
    for hourly, good_s in ((704, 20), (844.8, 22), (844.8, 26)):
        print(f"{hourly} 元/h，{good_s} 达标请求/s：{hourly/(3600*good_s):.6f} 元/达标请求")


if __name__ == "__main__":
    main()
