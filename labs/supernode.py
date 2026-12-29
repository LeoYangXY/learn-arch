"""第 65–68 讲共用的 64 卡教学模型。只描述固定形状、均衡流量和声明的调度。"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

GROUPS, LANES = 8, 8
DEVICES = GROUPS * LANES
HIDDEN, INNER = 4096, 8192
PAYLOAD_B = 2 * HIDDEN
WEIGHTS_B = 2 * HIDDEN * INNER * 2
FLOP_PER_ASSIGNMENT = 4 * HIDDEN * INNER
COST = {"A": 2, "H": 2, "E": 2, "F": 2, "Q": 1}


@dataclass(frozen=True)
class Workload:
    name: str
    tokens: int  # 每源设备，top-2 之前
    offset: int | None  # None：均匀覆盖八个逻辑专家组
    deadline_us: int


TRAIN = (Workload("D", 32, 1, 70), Workload("L", 512, 1, 300),
         Workload("U", 512, None, 345))
DRIFT = Workload("V", 512, 2, 345)


@dataclass(frozen=True)
class Demand:
    port_b: int  # 每卡每方向的字节
    group_b: int  # 每叶交换机每方向的上行字节
    assignments: int  # 每专家收到的向量数


@dataclass(frozen=True)
class Chip:
    options: str = ""
    link_eff: float = 1.0

    def __post_init__(self):
        if not 0 < self.link_eff <= 1:
            raise ValueError("链路效率必须在 (0,1] 内")
        if len(set(self.options)) != len(self.options) or set(self.options) - COST.keys():
            raise ValueError(f"硬件选项从 {list(COST)} 中选择，不得重复")

    @property
    def cost(self):
        return sum(COST[x] for x in self.options)

    @property
    def tflops(self):
        return 750 if "A" in self.options else 600

    @property
    def hbm_tbs(self):
        return 2.5 if "H" in self.options else 2.0

    @property
    def window_gbs(self):
        slots = 512 if "Q" in self.options else 256
        return slots * 256 / 300  # 槽数 × B/请求 ÷ ns/请求

    @property
    def port_gbs(self):
        physical = 400 if "E" in self.options else 200
        return min(physical * self.link_eff, self.window_gbs)

    @property
    def fabric_gbs(self):
        return (1600 if "F" in self.options else 800) * self.link_eff


def traffic(work, shift, parts=1):
    """固定一次门控，按物理放置构造单波 Dispatch 矩阵；每个 token 选两个专家。"""
    if not 0 <= shift < GROUPS or parts < 1 or work.tokens < 1:
        raise ValueError("检查放置、分波数和 token 数")
    offsets = range(GROUPS) if work.offset is None else [work.offset]
    count, remainder = divmod(work.tokens, parts * len(offsets))
    if remainder:
        raise ValueError("每波、每个逻辑目标组的 token 数须为整数")
    matrix = [[0] * DEVICES for _ in range(DEVICES)]
    for src, row in enumerate(matrix):
        group, lane = divmod(src, LANES)
        for offset in offsets:
            target = (group + offset - shift) % GROUPS
            for delta in (1, 2):
                dst = target * LANES + (lane + delta) % LANES
                row[dst] += count * PAYLOAD_B
    return matrix


@lru_cache(maxsize=256)
def demand(work, shift, parts=1):
    """验证对称性后才可用每卡、每组一个数，同时代表转置的 Combine。"""
    matrix = traffic(work, shift, parts)
    send, receive = set(), set()
    egress, ingress = [0] * GROUPS, [0] * GROUPS
    for i, row in enumerate(matrix):
        if row[i]:
            raise ValueError("本模型假定没有本卡命中")
        send.add(sum(row))
        receive.add(sum(r[i] for r in matrix))
        for j, size in enumerate(row):
            if i // LANES != j // LANES:
                egress[i // LANES] += size
                ingress[j // LANES] += size
    per_chip = 2 * work.tokens // parts
    if send != receive or send != {per_chip * PAYLOAD_B} or len(set(egress + ingress)) != 1:
        raise ValueError("失去对称性，请改为逐卡、逐方向建模")
    return Demand(per_chip * PAYLOAD_B, egress[0], per_chip)


@dataclass(frozen=True)
class Service:
    """每波资源服务时间，单位 μs。端点和上行的两个方向均可并发。"""

    port: float
    fabric: float
    network_hbm: float
    array: float
    expert_hbm: float

    @property
    def transfer(self):
        return 3 + max(self.port, self.fabric, self.network_hbm)

    @property
    def expert(self):
        return max(self.array, self.expert_hbm)

    @property
    def serial(self):
        return 2 * self.transfer + 2 + self.expert


def service(chip, work, shift, parts=1, small_tile_eff=1.0):
    """多波保留独立的网络 HBM 预算；每波都重新读完整权重。"""
    if not 0 < small_tile_eff <= 1:
        raise ValueError("分波后的计算效率必须在 (0,1] 内")
    d = demand(work, shift, parts)
    network_tbs = 2 * chip.port_gbs / 1000 if parts > 1 else chip.hbm_tbs
    expert_tbs = chip.hbm_tbs - network_tbs if parts > 1 else chip.hbm_tbs
    if expert_tbs <= 0:
        raise ValueError("预留后没有可用的专家带宽")
    rate = chip.tflops * (small_tile_eff if parts > 1 else 1)
    return Service(
        d.port_b / (chip.port_gbs * 1000),
        d.group_b / (chip.fabric_gbs * 1000),
        2 * d.port_b / (network_tbs * 1e6),
        d.assignments * FLOP_PER_ASSIGNMENT / (rate * 1e6),
        (WEIGHTS_B + 2 * d.assignments * PAYLOAD_B) / (expert_tbs * 1e6),
    )


def designs(budget, workloads=TRAIN, link_eff=1.0):
    """对每种硬件重新枚举八个静态放置；不允许事后按请求选放置。"""
    for count in range(len(COST) + 1):
        for selected in combinations(COST, count):
            chip = Chip("".join(selected), link_eff)
            if chip.cost > budget:
                continue
            for shift in range(GROUPS):
                times = [service(chip, w, shift).serial for w in workloads]
                if all(t <= w.deadline_us for t, w in zip(times, workloads)):
                    yield chip, shift, times


@dataclass(frozen=True)
class Event:
    stage: str
    wave: int
    start: float
    end: float


def schedule(s, parts):
    """两槽，网络 D/C 共用，顺序为 D1 D2 C1 D3 C2 ...；每条跨引擎边 1 μs。"""
    if parts < 1:
        raise ValueError("至少一波")
    events, gemm_ends = [], []
    net, compute = 0.0, 0.0

    def combine(i, available):
        start = max(available, gemm_ends[i] + 1)
        end = start + s.transfer
        events.append(Event("C", i + 1, start, end))
        return end

    for i in range(parts):
        if i >= 2:
            net = combine(i - 2, net)  # 先消费旧槽，才允许 D 覆盖
        events.append(Event("D", i + 1, net, net + s.transfer))
        net += s.transfer
        start = max(compute, net + 1)
        compute = start + s.expert
        events.append(Event("G", i + 1, start, compute))
        gemm_ends.append(compute)
    for i in range(max(0, parts - 2), parts):
        net = combine(i, net)
    return sorted(events, key=lambda e: e.start)
