"""可选双卡数据拷贝。默认仅显示计划；--run 才加载 PyTorch、访问显卡。"""

import argparse
import csv
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns


def plan(sizes_kib, trials):
    """在每轮内打乱顺序，避免所有大包都在最后；返回值为 (轮次, B)。"""
    rng = random.Random(8)
    order = list(sizes_kib)
    for trial in range(trials):
        rng.shuffle(order)
        for kib in order:
            yield trial, kib * 1024


def measure(torch, args):
    def sync():
        torch.cuda.synchronize(args.src)
        torch.cuda.synchronize(args.dst)

    gen = torch.Generator(device="cpu").manual_seed(8)
    host = torch.randint(0, 256, (max(args.sizes_kib) * 1024,),
                         dtype=torch.uint8, generator=gen)
    src = host.to(f"cuda:{args.src}")
    dst = torch.empty_like(src, device=f"cuda:{args.dst}")
    # 上下文创建、预热和正确性校验不在计时区内。
    for kib in args.sizes_kib:
        n = kib * 1024
        dst[:n].copy_(src[:n])
    sync()

    rows = []
    for trial, n in plan(args.sizes_kib, args.trials):
        x, y = src[:n], dst[:n]
        y.zero_()
        sync()
        start = perf_counter_ns()
        for _ in range(args.copies):
            y.copy_(x)
        sync()
        us = (perf_counter_ns() - start) / 1000 / args.copies
        if not torch.equal(y.cpu(), host[:n]):
            raise RuntimeError(f"{n} B 第 {trial} 轮数据不一致，停止采样")
        rows.append((args.src, args.dst, n, args.copies, trial, us))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=int, default=0)
    p.add_argument("--dst", type=int, default=1)
    p.add_argument("--sizes-kib", nargs="+", type=int, default=[4, 16, 64, 256, 1024, 4096, 16384])
    p.add_argument("--trials", type=int, default=9)
    p.add_argument("--copies", type=int, default=8, help="每批连续复制次数")
    p.add_argument("--run", action="store_true")
    p.add_argument("--csv", type=Path, help="仅在实测成功后新建，不覆盖已有文件")
    args = p.parse_args()
    if args.src == args.dst or min(args.src, args.dst) < 0:
        p.error("请选择两张不同的可见 GPU")
    if (min(args.sizes_kib) <= 0 or max(args.sizes_kib) > 65536
            or len(set(args.sizes_kib)) != len(args.sizes_kib)
            or min(args.trials, args.copies) < 1):
        p.error("每个大小须唯一且在 1–65536 KiB 之间，轮次和批次数须为正")
    total_mib = sum(args.sizes_kib) * args.copies * args.trials / 1024
    print(f"逻辑设备 {args.src} → {args.dst}，大小 {args.sizes_kib} KiB，"
          f"计时区载荷共 {total_mib:g} MiB，不含预热与校验")
    if not args.run:
        print("计划模式，未访问 GPU。确认机器负载、显存和使用权限后用 --run。")
        return
    if args.csv and args.csv.exists():
        p.error("CSV 已存在，请改用新文件名")
    try:
        import torch
    except ImportError:
        p.error("实机实验需要支持 CUDA 的 PyTorch，CPU 实验无需安装它")
    if max(args.src, args.dst) >= torch.cuda.device_count():
        p.error("指定卡不可见，请检查逻辑设备编号")
    if not (torch.cuda.can_device_access_peer(args.src, args.dst)
            and torch.cuda.can_device_access_peer(args.dst, args.src)):
        p.error("未检测到双向 peer access 能力；本实验不自动改走主机绕行")
    print(f"PyTorch {torch.__version__}，CUDA {torch.version.cuda}，"
          f"{torch.cuda.get_device_name(args.src)} → {torch.cuda.get_device_name(args.dst)}")
    rows = measure(torch, args)
    for kib in sorted(args.sizes_kib):
        ts = [row[-1] for row in rows if row[2] == kib * 1024]
        print(f"{kib:6d} KiB: 每次摊销中位 {median(ts):.3f} μs，"
              f"范围 [{min(ts):.3f}, {max(ts):.3f}] μs，按载荷 {kib*1024/median(ts)/1000:.3f} GB/s")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("src", "dst", "payload_B", "copies", "trial", "elapsed_us"))
            writer.writerows(rows)
    print("每批最终结果已逐字节校验。时间含主机提交、同步与可能的竞争，不等于物理链路延迟。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as error:
        sys.exit(f"实验未完成：{error}")
