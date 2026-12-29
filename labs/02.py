"""用发射与槽归还事件推导有限批吞吐。1 B/ns = 1 GB/s。"""

import argparse
from collections import deque


def issues(count, slots, latency_ns, interval_ns):
    """按序、定长、固定槽寿命；允许在归还的同一时刻重用。"""
    if min(count, slots, latency_ns, interval_ns) < 1:
        raise ValueError("所有参数都应是正整数")
    free_at = deque()
    ready = 0
    for _ in range(count):
        if len(free_at) == slots:
            ready = max(ready, free_at.popleft())
        free_at.append(ready + latency_ns)
        yield ready
        ready += interval_ns


def window_occupancy(intervals, start, end):
    """只统计落入 [start, end) 的占用，时间单位自选但必须一致。"""
    if end <= start:
        raise ValueError("窗口不能为空")
    area = sum(max(0, min(t1, end) - max(t0, start)) for t0, t1 in intervals)
    return area / (end - start)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=positive, default=30000)
    parser.add_argument("--slots", type=positive, nargs="+", default=[1, 64, 149, 150, 256])
    parser.add_argument("--latency-ns", type=positive, default=300)
    parser.add_argument("--interval-ns", type=positive, default=2)
    parser.add_argument("--payload", type=positive, default=256, help="每请求有效字节")
    args = parser.parse_args()
    sample = [(0, 4), (1, 3), (3, 6)]
    print(f"平均占用 [0,6)={window_occupancy(sample, 0, 6):.3f}，"
          f"[2,5)={window_occupancy(sample, 2, 5):.3f}")
    for q in args.slots:
        last = previous = 0
        first_gap = None
        for last in issues(args.requests, q, args.latency_ns, args.interval_ns):
            if first_gap is None and last > previous + args.interval_ns:
                first_gap = (previous + args.interval_ns, last)
            previous = last
        total_ns = last + args.latency_ns
        rate = args.requests * args.payload / total_ns
        limit = args.payload * min(1 / args.interval_ns, q / args.latency_ns)
        print(f"Q={q:4d}  首个额外空洞(ns)={first_gap}  整批={rate:.3f} GB/s  "
              f"持续上界={limit:.3f} GB/s  平均在途={args.requests * args.latency_ns / total_ns:.2f}")


if __name__ == "__main__":
    main()
