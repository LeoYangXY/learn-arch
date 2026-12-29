"""两级数据流的 Roofline 算例。输入、权重、输出均按 2 B/元素。"""

import argparse
import math


def gemm(m, k=4000, n=4000, weight_passes=1.0):
    if min(m, k, n) <= 0 or weight_passes < 1:
        raise ValueError("维度必须为正，冷启动权重至少读一遍")
    return 2 * m * n * k, 2 * (m * k + k * n * weight_passes + m * n)


def local_input_bytes(m, k, n, tm, tn):
    if min(m, k, n, tm, tn) <= 0 or m % tm or n % tn:
        raise ValueError("该算例只接受可整除的 tile")
    return (m // tm) * (n // tn) * (tm + tn) * k * 2


def min_rows(peak_tflops, hbm_tbs, weight_passes, k=4000, n=4000):
    ridge = peak_tflops / hbm_tbs
    surplus = 2 * k * n - ridge * 2 * (k + n)
    if surplus <= 0:
        return math.inf
    return math.ceil(ridge * 2 * k * n * weight_passes / surplus)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", nargs="+", type=int, default=[16, 100, 106, 128, 256])
    p.add_argument("--weight-passes", type=float, default=1)
    p.add_argument("--peak-tflops", type=float, default=200)
    p.add_argument("--hbm-tbs", type=float, default=2)
    args = p.parse_args()
    if (min(args.rows) < 1 or args.weight_passes < 1
            or not all(x > 0 and math.isfinite(x)
                       for x in (args.peak_tflops, args.hbm_tbs, args.weight_passes))):
        p.error("检查正整数行数、正有限的峰值和带宽，以及至少一遍的权重读取")
    print(f"分界 {args.peak_tflops / args.hbm_tbs:g} FLOP/B；"
          f"达到分界所需最小行数 {min_rows(args.peak_tflops, args.hbm_tbs, args.weight_passes)}")
    for m in args.rows:
        ops, size = gemm(m, weight_passes=args.weight_passes)
        compute = ops / (args.peak_tflops * 1e6)
        hbm = size / (args.hbm_tbs * 1e6)
        print(f"M={m:4}  {ops/size:7.2f} FLOP/B  计算≥{compute:.3f} μs  "
              f"HBM≥{hbm:.3f} μs  两约束合计下界={max(compute, hbm):.3f} μs")
    for tm, tn in [(25, 50), (50, 100)]:
        local_mb = local_input_bytes(100, 4000, 4000, tm, tn) / 1e6
        print(f"另例 M=100，tile={tm}×{tn}  片上输入 {local_mb:g} MB，"
              f"按 8 TB/s 至少 {local_mb / 8:g} μs")


if __name__ == "__main__":
    main()
