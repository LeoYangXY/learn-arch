"""同样的忙碌时间，两张依赖图。所有时间均为 μs。"""

import argparse
import math


def serial_us(comm_us, compute_us, speedup=1, overhead_us=0):
    return comm_us / speedup + compute_us + overhead_us


def fork_join_us(comm_us, compute_us, speedup=1, overhead_us=0, tail_us=40):
    # 新增的提交/清理在并行区之外，这是本实验的假设。
    return max(comm_us / speedup, compute_us) + tail_us + overhead_us


def required_speedup(work_us, fixed_us, target_us):
    """仅加速一段串行工作。inf 表示任何有限倍数都不够。"""
    if min(work_us, fixed_us, target_us) < 0:
        raise ValueError("时间不能为负")
    if fixed_us + work_us <= target_us:
        return 1.0
    budget_us = target_us - fixed_us
    return work_us / budget_us if budget_us > 0 else math.inf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-us", type=float, default=80)
    parser.add_argument("--overhead-us", type=float, default=0,
                        help="只有甲引入这笔额外开销")
    args = parser.parse_args()
    if not all(math.isfinite(x) and x >= 0 for x in vars(args).values()):
        parser.error("时间必须是非负有限数")
    for name, model in (("S", serial_us), ("P", fork_join_us)):
        for change, duration in (
            ("旧", model(40, 60)),
            ("甲", model(40, 60, 4, args.overhead_us)),
            ("乙", model(40, 48)),
        ):
            status = "通过" if duration <= args.target_us else "未通过"
            print(f"{name} {change}: {duration:.2f} μs，{status}")
    # P 的并行支路原本就短于计算支路，不存在靠加速通信再缩短的空间。
    s = required_speedup(40, 60 + args.overhead_us, args.target_us)
    p = 1.0 if fork_join_us(40, 60, 1, args.overhead_us) <= args.target_us else math.inf
    for name, factor in (("S", s), ("P", p)):
        answer = "无有限解" if math.isinf(factor) else f"{factor:.3f}×"
        print(f"{name} 仅加速通信所需的最小倍数（含甲的额外开销）：{answer}")


if __name__ == "__main__":
    main()
