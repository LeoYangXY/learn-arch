"""用两点校准，逐点检查。默认是教学合成值，--csv 可读第 08 讲的输出。"""

import argparse
import csv
import math
from collections import defaultdict
from statistics import median


SYNTHETIC = [(0.25, 7.25), (1, 11), (2, 16), (3, 21), (4, 26),
             (6, 42), (8, 58), (12, 90), (16, 122)]


def fit(first, second):
    """输入 (十进制 MB, μs)，返回 (截距 μs, 斜率 μs/MB)。"""
    x1, t1 = first
    x2, t2 = second
    if x1 == x2:
        raise ValueError("两点的消息量必须不同")
    beta = (t2 - t1) / (x2 - x1)
    return t1 - beta * x1, beta


def load_trials(file):
    times = defaultdict(list)
    conditions = set()
    for row in csv.DictReader(file):
        conditions.add((row["src"], row["dst"], row["copies"]))
        size = int(row["payload_B"])
        t = float(row["elapsed_us"])
        if size <= 0 or not (math.isfinite(t) and t > 0):
            raise ValueError("样本大小和时间必须为正且有限")
        times[size].append(t)
    if len(conditions) != 1:
        raise ValueError("请只输入同方向、同批次数的非空数据")
    return [(b / 1e6, median(ts)) for b, ts in sorted(times.items())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", help="labs/08.py 输出的 CSV，取每个大小的中位时间")
    p.add_argument("--fit", type=int, nargs=2, default=[1, 3], metavar=("I", "J"),
                   help="按消息大小排序、从 0 编号，选两个校准点")
    args = p.parse_args()
    points = SYNTHETIC
    if args.csv:
        try:
            with open(args.csv, encoding="utf-8", newline="") as file:
                points = load_trials(file)
        except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
            p.error(f"读取失败：{exc}")
    i, j = args.fit
    if i == j or not (0 <= i < len(points) and 0 <= j < len(points)):
        p.error(f"请选择两个不同的点，编号范围 0..{len(points) - 1}")
    a, b = fit(points[i], points[j])
    print("来源：", args.csv or "教学合成")
    print(f"T(μs) = {a:.4f} {'+' if b >= 0 else '−'} {abs(b):.4f} × MB")
    if b > 0:
        print(f"拟合区间增量带宽 {1000/b:.3f} GB/s")
    else:
        print("非正斜率：不能解释成有限的正带宽，检查噪声与分段。")
    for k, (x, observed) in enumerate(points):
        predicted = a + b * x
        tag = "校准" if k in args.fit else "对照"
        print(f"{k} {tag} {x:.6g} MB  观察 {observed:.3f} μs  "
              f"预测 {predicted:.3f} μs  误差 {(predicted-observed)/observed:+.2%}")


if __name__ == "__main__":
    main()
