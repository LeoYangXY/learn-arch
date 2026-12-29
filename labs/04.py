"""从 top-k 路由重建流量矩阵，比较端点与一个指定切面的时间下界。"""

import argparse
import math


PLACEMENTS = {
    "A": (0, 1, 2, 3, 4, 5, 6, 7),
    "B": (6, 1, 4, 3, 2, 5, 0, 7),
    "C": (6, 7, 4, 5, 2, 3, 0, 1),  # 组内但不在源设备
}
ROUTES = ((4, 5), (4, 5), (6, 7), (6, 7), (0, 1), (0, 1), (2, 3), (2, 3))


def traffic(placement, routes=ROUTES, tokens=1000, payload_b=4000, dedup=False):
    """每个源的 tokens 个 token 在本算例中有相同的路由。保留本地项。"""
    n = len(routes)
    if (not n or min(tokens, payload_b) < 0
            or any(not 0 <= rank < n for rank in placement)):
        raise ValueError("检查 rank、token 数和载荷")
    matrix = [[0] * n for _ in range(n)]
    for src, experts in enumerate(routes):
        if any(not 0 <= e < len(placement) for e in experts):
            raise ValueError("缺少专家放置")
        destinations = [placement[e] for e in experts]
        for dst in set(destinations) if dedup else destinations:
            matrix[src][dst] += tokens * payload_b
    return matrix


def loads(matrix, left):
    n = len(matrix)
    if not n or any(len(row) != n or any(x < 0 for x in row) for row in matrix):
        raise ValueError("需要非空、非负的方阵")
    left = set(left)
    if not left or not left < set(range(n)):
        raise ValueError("切面两侧都要有设备，且编号有效")
    tx = [sum(row) - row[i] for i, row in enumerate(matrix)]
    rx = [sum(col) - col[j] for j, col in enumerate(zip(*matrix))]
    lr = sum(x for i, row in enumerate(matrix) for j, x in enumerate(row)
             if i in left and j not in left)
    rl = sum(x for i, row in enumerate(matrix) for j, x in enumerate(row)
             if i not in left and j in left)
    return tx, rx, lr, rl


def bounds_us(matrix, left, tx_gbs, rx_gbs, cut_gbs):
    if not all(math.isfinite(x) and x > 0 for x in (tx_gbs, rx_gbs, cut_gbs)):
        raise ValueError("需要正的有限带宽")
    tx, rx, lr, rl = loads(matrix, left)
    return (max(tx) / (tx_gbs * 1000), max(rx) / (rx_gbs * 1000),
            lr / (cut_gbs * 1000), rl / (cut_gbs * 1000))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix", action="store_true")
    p.add_argument("--tx-gbs", type=float, default=200)
    p.add_argument("--rx-gbs", type=float, default=200)
    p.add_argument("--cut-gbs", type=float, default=400, help="每方向的总有效带宽")
    args = p.parse_args()
    for name, placement in PLACEMENTS.items():
        matrix = traffic(placement)
        print(f"放置 {name}：{placement}")
        if args.matrix:
            for row in matrix:
                print(" ".join(f"{b/1e6:4g}" for b in row), "MB")
        try:
            bounds = bounds_us(matrix, range(4), args.tx_gbs, args.rx_gbs, args.cut_gbs)
        except ValueError as exc:
            p.error(str(exc))
        print("  发、收、左→右、右→左下界(μs)：",
              *(f"{t:.2f}" for t in bounds), f" 总下界 ≥ {max(bounds):.2f} μs")


if __name__ == "__main__":
    main()
