"""64 卡评审，打印资源项与串行模型中达标的硬件/放置。"""

import argparse

from supernode import COST, DRIFT, TRAIN, Chip, demand, designs, service


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budget", type=int, default=4)
    p.add_argument("--stress", action="store_true", help="把漂移流量 V 也加入验收")
    p.add_argument("--eff", type=float, default=1, help="端口与上行的载荷效率")
    p.add_argument("--show", default="AH", help="另行展开的硬件，如 AH，base 代表原型")
    p.add_argument("--shift", type=int, default=1, choices=range(8))
    a = p.parse_args()
    if a.budget < 0:
        p.error("预算必须非负")
    try:
        chip = Chip("" if a.show == "base" else a.show, a.eff)
    except ValueError as exc:
        p.error(str(exc))
    print(f"单独查看 {a.show}，成本 {chip.cost}，放置 s={a.shift}，"
          f"端点 {chip.port_gbs:.3f} GB/s，组上行 {chip.fabric_gbs:.3f} GB/s")
    for w in (*TRAIN, DRIFT):
        d = demand(w, a.shift)
        t = service(chip, w, a.shift)
        print(f"{w.name}: 每卡 {d.port_b} B，每组出 {d.group_b} B，"
              f"每专家 {d.assignments} 份；端点/上行/搬运HBM/矩阵/专家HBM (μs) = "
              f"{t.port:.3f}/{t.fabric:.3f}/{t.network_hbm:.3f}/{t.array:.3f}/{t.expert_hbm:.3f}；"
              f"串行模型 {t.serial:.3f} μs，期限 {w.deadline_us} μs")
    profiles = (*TRAIN, DRIFT) if a.stress else TRAIN
    print(f"选项与预算点 {COST}；在 {a.budget} 点内搜索，"
          f"验收 {','.join(w.name for w in profiles)}，η={a.eff:g}")
    hits = sorted(designs(a.budget, profiles, a.eff), key=lambda x: x[0].cost)
    for design, shift, times in hits:
        print(f"  {design.options or 'base'} 成本 {design.cost}，s={shift}，"
              f"时间(μs) {' / '.join(f'{t:.3f}' for t in times)}")
    print(f"通过串行模型的组合：{len(hits)}。这不是实机验收。")


if __name__ == "__main__":
    main()
