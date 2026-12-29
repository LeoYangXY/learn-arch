"""同一张服务台的确定性排队实验，以及多卡同步的相关性反例。"""

import argparse
from math import ceil
from statistics import mean


def fifo(arrivals, service):
    if len(arrivals) != len(service) or not arrivals:
        raise ValueError("到达与服务时间应等长且非空")
    if sorted(arrivals) != list(arrivals) or arrivals[0] < 0 or min(service) <= 0:
        raise ValueError("到达时间必须非负递增，服务时间必须为正")
    finish = 0
    latencies = []
    for a, duration in zip(arrivals, service):
        finish = max(finish, a) + duration
        latencies.append(finish - a)
    return latencies


def percentile(values, p):
    if not values or not 0 < p <= 1:
        raise ValueError("需要样本以及 0 < p <= 1")
    return sorted(values)[ceil(p * len(values)) - 1]


def independent_tail(ranks, p):
    if ranks < 1 or not 0 <= p <= 1:
        raise ValueError("检查参与者个数和单卡概率")
    return 1 - (1 - p) ** ranks


def late_rounds(ranks, rounds, together):
    """每个 rank 在 rounds 轮内恰超时一次，其余均准时。"""
    return len({0 if together else i % rounds for i in range(ranks)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, default=64)
    parser.add_argument("--slow-prob", type=float, default=0.01)
    args = parser.parse_args()
    if args.ranks < 1 or not 0 <= args.slow_prob <= 1:
        parser.error("请给出正整数卡数、0 到 1 之间的概率")
    for name, offsets in [("分散", range(8)), ("突发", [0] * 8)]:
        arrivals = [10 * r + x for r in range(100) for x in offsets]
        response = fifo(arrivals, [1] * len(arrivals))
        print(f"{name}：平均 {mean(response):g} μs，p99 {percentile(response, 0.99)} μs，"
              f"最后完成时刻 {arrivals[-1] + response[-1]} μs")
    print(f"相互独立：至少一张超时概率 {independent_tail(args.ranks, args.slow_prob):.4%}")
    for together in (True, False):
        print(f"固定每张卡 100 轮慢一次，同轮={together}："
              f"整机 {late_rounds(args.ranks, 100, together)} 轮超时")


if __name__ == "__main__":
    main()
