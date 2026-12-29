"""第 53–56 讲：纸笔模型的标准库复算。us 是微秒，GB/s、TFLOP/s 均为十进制。

所有通信量只数发送端的有效载荷。这里没有设备计时，改变参数即可检验假设。
"""

from collections import defaultdict, deque
from itertools import product
from math import exp, log
from typing import NamedTuple


MiB = 2**20
GiB = 2**30


class MLPResult(NamedTuple):
    y: tuple
    dx: tuple
    da: tuple
    db: tuple
    partial_y: tuple
    partial_dx: tuple


def tp_mlp(x, a, b, dy, tp):
    """单行 x，右乘 a、ReLU、右乘 b。仅为核对结果才拼接各片参数梯度。"""
    h, inner, out = len(x), len(b), len(dy)
    if min(h, inner, out, tp) <= 0 or inner % tp:
        raise ValueError("非空张量，且中间维必须能按 TP 均分")
    if len(a) != h or any(len(row) != inner for row in a) or any(len(row) != out for row in b):
        raise ValueError("矩阵形状不匹配")
    partial_y, partial_dx = [], []
    da, db = [[] for _ in x], []
    width = inner // tp
    for rank in range(tp):
        y, dx = [0] * out, [0] * h
        for j in range(rank * width, (rank + 1) * width):
            u = sum(x[i] * a[i][j] for i in range(h))
            z = max(0, u)
            for k in range(out):
                y[k] += z * b[j][k]
            db.append(tuple(z * g for g in dy))
            du = sum(dy[k] * b[j][k] for k in range(out)) if u > 0 else 0
            for i in range(h):
                da[i].append(x[i] * du)
                dx[i] += a[i][j] * du
        partial_y.append(tuple(y))
        partial_dx.append(tuple(dx))
    return MLPResult(tuple(map(sum, zip(*partial_y))), tuple(map(sum, zip(*partial_dx))),
                     tuple(map(tuple, da)), tuple(db), tuple(partial_y), tuple(partial_dx))


def phase_bytes(full_bytes, ranks):
    """等片环上一次 RS 或 AG 的每秩发送量；full_bytes 是完整张量的字节数。"""
    if ranks < 1 or full_bytes < 0 or full_bytes % ranks:
        raise ValueError("要求正组长、非负字节数和等长整字节分块")
    return full_bytes // ranks * (ranks - 1)


def mlp_us(tokens, hidden, inner, tp, tflops, link_GBps, hop_us):
    """16 位、两次 GEMM + 一次环形 AllReduce，返回前向计算与通信时间（us）。"""
    if min(tokens, hidden, inner, tp, tflops, link_GBps) <= 0 or inner % tp or hop_us < 0:
        raise ValueError("检查形状、并行度和速率")
    compute = 4 * tokens * hidden * inner / (tp * tflops * 1e6)
    sent = 2 * phase_bytes(2 * tokens * hidden, tp)
    return compute, 2 * (tp - 1) * hop_us + sent / (link_GBps * 1000)


def bucket_ends_us(buckets, dp, link_GBps, setup_us):
    """按统一桶号串行服务。每项是（最晚就绪时刻 us，逻辑字节数）。"""
    if dp < 1 or link_GBps <= 0 or setup_us < 0:
        raise ValueError("无效组长或通信参数")
    end, result = 0, []
    for ready_us, size in buckets:
        if ready_us < 0 or size <= 0:
            raise ValueError("桶不能为空或在反向开始前就绪")
        sent = 2 * phase_bytes(size, dp)
        end = max(end, ready_us) + (setup_us if dp > 1 else 0) + sent / (link_GBps * 1000)
        result.append(end)
    return tuple(result)


def state_bytes(params, dp, grad_bytes=2):
    """DDP、ZeRO-1/2/3 的模型状态，按每参数 2 + grad_bytes + 12 B 算。"""
    if min(params, dp, grad_bytes) < 1 or params % dp:
        raise ValueError("参数须能均分，数量和字节数须为正")
    shard = params // dp
    return ((14 + grad_bytes) * params, (2 + grad_bytes) * params + 12 * shard,
            2 * params + (12 + grad_bytes) * shard, (14 + grad_bytes) * shard)


def peak_bytes(base_bytes, spans):
    """每项（起始 us，结束 us，额外字节）；独占分配，寿命左闭右开。"""
    if base_bytes < 0:
        raise ValueError("基线不能为负")
    delta = defaultdict(int)
    for start, end, size in spans:
        if not 0 <= start < end or size < 0:
            raise ValueError("无效分配区间或字节数")
        delta[start] += size
        delta[end] -= size
    live = peak = base_bytes
    first_us = 0
    for time_us in sorted(delta):
        live += delta[time_us]
        if live > peak:
            peak, first_us = live, time_us
    return peak, first_us


def pipeline(forward_us, backward_us, microbatches, schedule="1f1b", hop_us=0):
    """回放各段的局部队列及跨段依赖。单计算槽，链路只计延迟，不模拟争用。

    返回整步 us、各段峰值存活份数、(段号, F/B, 微批号) -> 结束时刻 us。
    """
    p, m = len(forward_us), microbatches
    if p == 0 or p != len(backward_us) or m < 1 or schedule not in ("gpipe", "1f1b"):
        raise ValueError("检查段数、微批数与调度名")
    if min(*forward_us, *backward_us) <= 0 or hop_us < 0:
        raise ValueError("计算耗时须为正，传输延迟须非负")
    queues = []
    for s in range(p):
        warm = m if schedule == "gpipe" else min(p - 1 - s, m)
        queue = deque(("F", j) for j in range(warm))
        for j in range(m - warm):
            queue.extend([("F", j + warm), ("B", j)])
        queue.extend(("B", j) for j in range(m - warm, m))
        queues.append(queue)

    done = {}
    clock, live, peak = [0] * p, [0] * p, [0] * p
    while any(queues):
        advanced = False
        for s, queue in enumerate(queues):
            if not queue:
                continue
            op, j = queue[0]
            prev = s - 1 if op == "F" else s + 1
            start = clock[s]
            if 0 <= prev < p:
                key = (prev, op, j)
                if key not in done:
                    continue
                start = max(start, done[key] + hop_us)
            # 由局部队列保证同一微批先 F 后 B，且本段操作不重叠。
            clock[s] = start + (forward_us[s] if op == "F" else backward_us[s])
            done[s, op, j] = clock[s]
            live[s] += 1 if op == "F" else -1
            peak[s] = max(peak[s], live[s])
            queue.popleft()
            advanced = True
        if not advanced:
            raise RuntimeError("调度存在循环等待")
    return max(clock), tuple(peak), done


def ring_attention(q, k, v, dout, cp, causal=False):
    """一头、头宽 1、无 dropout。按环到达次序更新每行，反向按原位置归账。"""
    n = len(q)
    if not n or cp < 1 or n % cp or not len(k) == len(v) == len(dout) == n:
        raise ValueError("Q、K、V、dO 必须等长且能按 CP 均分")
    width = n // cp

    def blocks(i):
        for hop in range(cp):
            start = ((i // width - hop) % cp) * width
            stop = min(start + width, i + 1 if causal else n)
            if stop > start:  # 整块被遮住就不做 -inf - (-inf)
                yield range(start, stop)

    output = []
    dq, dk, dv = [0.0] * n, [0.0] * n, [0.0] * n
    for i in range(n):
        top, den, num = -float("inf"), 0.0, 0.0
        for block in blocks(i):
            new_top = max(top, max(q[i] * k[j] for j in block))
            scale = exp(top - new_top)
            den, num = scale * den, scale * num
            for j in block:
                weight = exp(q[i] * k[j] - new_top)
                den += weight
                num += weight * v[j]
            top = new_top
        output.append(num / den)
        # 不保留 n×n 概率阵。直接对相同下标累加，等价于梯度块归还原主。
        for block in blocks(i):
            for j in block:
                prob = exp(q[i] * k[j] - top) / den
                ds = prob * dout[i] * (v[j] - output[i])
                dq[i] += ds * k[j]
                dk[j] += ds * q[i]
                dv[j] += prob * dout[i]
    return tuple(output), tuple(dq), tuple(dk), tuple(dv)


def cp_sent_bytes(tokens, kv_width, cp, grad_bytes=4):
    """每秩每层。16 位 KV 不回原主；dKV 从原主起累加，最后单独送回。"""
    if min(tokens, kv_width, cp, grad_bytes) < 1:
        raise ValueError("形状和并行度须为正")
    elements = 2 * tokens * kv_width
    forward = (cp - 1) * elements * 2
    backward = forward + (cp * elements * grad_bytes if cp > 1 else 0)
    return forward, backward


def island_bytes(layout, layers=4, microbatches=8):
    """第 56 讲固定 T2 C4 P2 D2；枚举每个源秩的跨岛边，返回各岛 (CP, PP)。

    不含参数梯度同步，它需要独立选择归约树。PP 边界保留 SP 布局。
    """
    if layout not in ("A", "B") or min(layers, microbatches) < 1:
        raise ValueError("布局为 A 或 B，层数与微批数须为正")

    def island(d, p, c):
        return 2 * d + (p if layout == "A" else c // 2)

    cp_bytes = sum(cp_sent_bytes(4096, 512, 4))
    pp_bytes = 4096 * 4096 * 2 // 2
    sent = [[0, 0] for _ in range(4)]
    for d, p, c, _t in product(range(2), range(2), range(4), range(2)):
        source = island(d, p, c)
        if source != island(d, p, (c + 1) % 4):
            sent[source][0] += cp_bytes * layers * microbatches
        if source != island(d, 1 - p, c):  # p=0 发激活，p=1 发激活梯度
            sent[source][1] += pp_bytes * microbatches
    return tuple(map(tuple, sent))


def main():
    print("纸笔模型，非实测。带宽 GB/s 为十进制；MiB、GiB 为二进制。")
    a = ((1, -1, 2, 0), (1, 1, -1, 2))
    b = ((1, 2), (2, 1), (-1, 1), (1, 0))
    print("53 TP2:", tp_mlp((2, 1), a, b, (1, 2), 2))
    for tp, rate in [(4, 200), (8, 25), (8, 200)]:
        compute, comm = mlp_us(4096, 4096, 16384, tp, 200, rate, 1)
        print(f"   TP{tp} {rate} GB/s: {compute:.2f} + {comm:.2f} = {compute + comm:.2f} us")

    print("54 DDP/ZeRO-1/2/3 (GiB):", [n / GiB for n in state_bytes(2**30, 8)])
    for group in (1, 2, 4):
        buckets = [(j * 100, group * 8_000_000) for j in range(group, 5, group)]
        ends = bucket_ends_us(buckets, 2, 100, 80)
        print(f"   每桶 {group} 片: 完成 {ends} us，尾部 {ends[-1] - 400:g} us")
    spans = [(0, 100, GiB), (20, 70, GiB // 2), (40, 80, GiB // 2), (40, 60, GiB // 4)]
    for start in (80, 50):
        size, time = peak_bytes(2 * GiB, spans + [(start, start + 50, GiB // 2)])
        print(f"   下组从 {start} us 驻留: 峰值 {size / GiB} GiB，首次在 {time} us")

    for name in ("gpipe", "1f1b"):
        step, peak, _ = pipeline([100] * 4, [200] * 4, 8, name)
        print(f"55 {name}: {step} us，峰值份数 {peak}")
    print("56 两块注意力 (O, dQ, dK, dV):",
          ring_attention([1] * 4, [0, 0, log(2), log(2)], [2, 4, 8, 10], [1] * 4, 2))
    print("   CP 每秩前/反向 (MiB):", [n / MiB for n in cp_sent_bytes(4096, 512, 4)])
    for layout in ("A", "B"):
        cp, pp = island_bytes(layout)[0]
        print(f"   布局 {layout} 岛 0 出向：CP {cp / GiB:g} GiB，PP {pp / GiB:g} GiB（另计梯度同步）")


if __name__ == "__main__":
    main()
