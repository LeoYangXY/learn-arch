"""第 68 讲：在同一款 AH 芯片和同一个专家放置上，尝试双槽分波。"""

import argparse

from supernode import DRIFT, TRAIN, Chip, schedule, service


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--link-eff", type=float, default=1)
    p.add_argument("--tile-eff", type=float, default=1, help="仅在多波时缩放矩阵服务率")
    p.add_argument("--trace", choices=["D", "L", "U", "V"], default="V")
    p.add_argument("--parts", type=int, choices=[1, 2, 4, 8], default=2)
    args = p.parse_args()
    if not (0 < args.tile_eff <= 1 and 0 < args.link_eff <= 1):
        p.error("效率应在 (0,1] 内")
    chip = Chip("AH", args.link_eff)
    for work in (*TRAIN, DRIFT):
        times = {}
        for parts in (1, 2, 4, 8):
            cost = service(chip, work, 1, parts, args.tile_eff)
            events = schedule(cost, parts)
            times[parts] = max(event.end for event in events)
            if (work.name, parts) == (args.trace, args.parts):
                print(f"  {work.name} 分 {parts} 波，网络与矩阵两个引擎的时间线：")
                for e in events:
                    print(f"  {e.stage}{e.wave} [{e.start:.3f}, {e.end:.3f}) μs")
        # 固定部署策略只看批规模，不偷看完成时间选最优。
        choice = 1 if work.tokens == 32 else 2
        result = "通过" if times[choice] <= work.deadline_us else "未通过"
        print(work.name, " / ".join(f"{n} 波 {t:.3f}" for n, t in times.items()),
              f"μs；固定策略 {choice} 波，期限 {work.deadline_us} μs：{result}")


if __name__ == "__main__":
    main()
