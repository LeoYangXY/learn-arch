"""两个串行引擎按块交接，时间单位 μs；不模拟共享 HBM 仲裁。"""

import argparse
from typing import NamedTuple


class Step(NamedTuple):
    copy_start: float
    copy_end: float
    gemm_start: float
    gemm_end: float


def schedule(copy, gemm, buffers):
    """第 i 块要等第 i-buffers 块释放，先搬完才能算。"""
    if not copy or len(copy) != len(gemm) or buffers < 1:
        raise ValueError("需要等长非空的搬运/计算时间，以及至少一块缓冲")
    steps = []
    for i, (d, g) in enumerate(zip(copy, gemm)):
        if min(d, g) < 0:
            raise ValueError("阶段耗时不能为负")
        release = steps[i - buffers].gemm_end if i >= buffers else 0
        ds = max(release, steps[-1].copy_end if steps else 0)
        gs = max(ds + d, steps[-1].gemm_end if steps else 0)
        steps.append(Step(ds, ds + d, gs, gs + g))
    return steps


def split(n, buffers):
    return schedule([32 / n + 2] * n, [48 / n + 1] * n, buffers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=int, default=4, help="要展开的块数")
    p.add_argument("--buffers", type=int, default=2)
    args = p.parse_args()
    if args.buffers < 1 or args.trace < 1:
        p.error("块数与缓冲数必须为正")
    for n in (1, 2, 4, 6, 8, 16, 32):
        print(f"{n:2d} 块，独立引擎总时间 {split(n, args.buffers)[-1].gemm_end:.3f} μs")
    for i, (ds, de, gs, ge) in enumerate(split(args.trace, args.buffers), start=1):
        print(f"{i}: D=[{ds:.2f}, {de:.2f})  G=[{gs:.2f}, {ge:.2f})")
    uneven = schedule([10, 10, 20, 10], [13] * 4, args.buffers)
    print(f"迁移题：非均匀四块，时间 {uneven[-1].gemm_end} μs")
    print(f"另加共享 HBM 的四块算例：仅 HBM 下界 {4 * (9 + 10) / 1:.0f} μs")


if __name__ == "__main__":
    main()
