# 8×H20：周期模型能被哪些证据约束？

核对至 2026-12-30。拓扑、端点计数单位、CUDA 语义见[前篇](h20-nvlink.md)。这里的“周期”是候选状态机的时间步，不是已测的 NVSwitch 时钟。**能排除与观测冲突的机制组合，不等于能唯一恢复内部实现。**

## 按新研读课反查

- [01 事务计费](../nvlink/guide/01-transactions.md)与 [02 物理选口](../nvlink/guide/02-ports.md)：以本机 `access`、`pages`、`colors` 和 `address_routes` 的端点差值为依据。每 warp 的 Raw 为批次差值除以指令数，不是逐包抓取。与厂商指标示例的联系仅是计费粒度假说。
- [03 独立读链](../nvlink/guide/03-window.md)：[窗口探针](../nvlink/window.cu)与[第二轮记录](../nvlink/data/h20-cycle/confirm/window.jsonl.gz)。在 CUDA 12.4、SM90 最终二进制上用 `cuobjdump --dump-sass nvlink/build/window.so` 复核，两个 `chase` 循环体每步分别为一条 `LDG.E.STRONG.GPU`、`LDG.E.64.STRONG.GPU`，宽模式另有 `SHFL.BFLY` 跨半 warp 交换。读起点的本地加载在计时前；两者的 `SR_VIRTUALSMID` 均在结束时间戳之后。只核定本次机器码和观测编号，不据此推出一条 LDG 对应一包或一个物理 GPC。
- [04 架构决策](../nvlink/guide/04-decisions.md)：同一份 [history.csv](../nvlink/data/h20-cycle/validation/history.csv) 的 `actual_us、behavior_us、cycle_us`，分别按 `dataset` 组内等权，取中位和最近秩 P95。初始端口扫描策略另列 `initial_us`，不得与 `cycle_us` 事后混选。
- [05 标签与信用](../nvlink/guide/05-tags-credits.md)和 [06 交换与仲裁](../nvlink/guide/06-switch.md)：下述原始材料用来约束可讨论的机制。[五份逐拍表](../nvlink/guide/traces/)是模型日志；其中标签复用时刻、VC 数和授权选择不是 NVIDIA 硬件观测。

## NVIDIA 公开到哪一层

- **板级与端口。** [Fabric Manager](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html) 的 `Supported Platforms`、表 11 后注把 HGX H20 对应到第三代 NVSwitch、H100 同拓扑。按本机映射建四颗独立交换芯片；每卡接入数 4/5/5/4，对应每颗 32/40/40/32 个 GPU 侧端口，不能把同一芯片上的平行路径当成互不竞争的交换芯片。[Hopper 架构](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) `Fourth-generation NVLink and NVLink Network` 的 25 GB/s 是 H100 单 link 单方向有效预算，不是 H20 每周期可发多少个内部数据单元。
- **框图。** [Hot Chips 34 原稿](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf) PDF 第 13–14 页的分层与 `NVLINK4 NVSWITCH BLOCK DIAGRAM` 把 PHY、DL、TL 与端口的路由、分类/包变换、事务跟踪、64×64 XBAR 分开；[NVIDIA 图 4 及下文](https://developer.nvidia.com/blog/?p=53977) 还列 SHARP 控制器、ALU、SRAM，最多并行管理 128 个 SHARP **组**。组数不是在途事务数；框图的方框不是流水级。不能据此指定每拍匹配次数、组播复制时点或归约表深度。
- **虚通道（VC）有比框图更强的证据。** NVIDIA 公开驱动 580.82.07 的 [LS10 能力函数](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/580.82.07/src/common/nvswitch/kernel/ls10/ls10.c#L4740-L4748) 返回 NVLink 4.0。[ls10.h](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/580.82.07/src/common/nvswitch/kernel/inc/ls10/ls10.h#L455-L481) 定义 8 个 VC 编号槽；[端口时延统计](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/580.82.07/src/common/nvswitch/kernel/ls10/ls10.c#L1334-L1395) 对 **access link 只选 CREQ0(0)、RSP0(5)**，trunk 才另选 CREQ1(6)、RSP1(7)，分低、中、高、panic 桶和包数。可优先试请求/响应分队；统计筛选既不证明只有两条物理队列，也不支持八条同权 VC 平分 P2P。代码存在不表示本机已取得这些桶。
- **信用字段不是容量。** [LS10 出口定义](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/580.82.07/src/common/inc/swref/published/nvswitch/ls10/dev_egress_ip.h#L79-L101) 的 `NCISOC_CREDIT0…7_NUM` 字段宽 10 位；Fabric Manager 表 22–23 有 egress credit、DST-VC credit 溢出/下溢等诊断。不能把字段上限当初始信用，也不能由诊断名推出每 flit 还是每包扣减、逐跳还是端到端返还。
- **包长证据较弱。** [NVIDIA 论坛 Greg，2025-02-17，示例 1–2](https://forums.developer.nvidia.com/t/nvlink-gpu-metrics-breakdown/323733/6) 解释 Nsight 的请求/响应指标按 16 B/flit 换算，写确认可合并；对协议与数据合并后的归类明确存疑。可把 16 B 当候选计费粒度，不能当作 NVML RAW 的定义。本次未找到 H20 线上头长、最大负载、填充、信用编码或逐级延迟的公开规范。地址选路的 256 B、warp 的 128 B 分段、流控单元和线上包是四件事。

## 他人的实现提供哪些对照

1. [BookSim 2.0 手册源码](https://github.com/booksim/booksim2/blob/master/doc/manual.tex#L424-L597) `Flow control`、`The input-queued router`、`Request-reply traffic`：每 VC 深度以 flit 计；`credit_delay` 只算处理，不含回线。尾 flit 离开后再复用 VC 是可选约束。路由、VC 分配、交换分配可分拍；推测分配允许后两者并行。读写各有请求与回复长度，回复注入优先是该流量生成器的策略。
2. [gem5 Garnet 2.0](https://www.gem5.org/documentation/general_docs/ruby/garnet-2/) `Router Microarchitecture`、`Lifecycle of a Network Traversal`：默认同拍写缓冲、算路、仲裁、选 VC、过交叉开关，下一拍走链路。各输入先选一个合格 VC，各输出再选一个输入；头需空闲下游 VC，体/尾需该 VC 有信用。弹出后返槽，尾部另带释放标志。多拍路由器在仲裁前多等 `latency−1` 拍，并非每个逻辑动作各占一拍。其组播在网络接口拆成单播，不可直接验证 SHARP。
3. [McKeown，iSLIP，§VI、图 15](https://www.cs.cmu.edu/~dga/15-744/S07/papers/islip-ton.pdf)：按输出分队（VOQ）时，未匹配输入向所有有货的未匹配输出请求；输出轮转授权，输入轮转接受一个，余下端口再迭代。**只为首轮接受的配对推进两侧指针**；每轮都更新可致饥饿。收敛是极大匹配，不保证最大。区别于上面的输入先选一条；多轮可在同一时隙内完成，不能自动换算为多拍。若改成整包锁端口，须另测长短包公平性。
4. [GPGPU-Sim 的 `memory_sub_partition::cache_cycle`](https://github.com/gpgpu-sim/gpgpu-sim_distribution/blob/dev/src/gpgpu-sim/l2cache.cc#L488-L699) 分互连→L2、L2→DRAM、DRAM→L2、L2→互连四个队列，返回队列满可阻止就绪结果送出。借此构造有界目标端：请求到达、接纳、命中或下层服务、响应入队、返程、本地消费依次有因果约束。写确认、信用归还、对端程序看见写入是不同事件。这是片内模拟器的启发，不是对 H20 远端缓存路径的确认。

两项多 GPU 工作说明为什么要做反证。[Zhang 等，CAIS §IV-A、§V-E 图 18](https://arxiv.org/html/2605.05628v1) 的 DGX-H100 拓扑模拟用 16 B flit、单 flit 头、合并至 128 B、每输入 8 VC 深 256、轮转、GPU↔交换机每段 250 ns。1–16 GB 五个尺寸的 NCCL All-Reduce 平均误差 3.87%，验证的是集合性能。若把 250 ns 解释为本机每段不可重叠的首位传播下界，单次依赖读来回四段至少 1000 ns，已超过[普通类远端热环 811.63 ns/步](../nvlink/primitives.md)。在每步确实跨卡的前提下，这种移植无需再调队列就能排除。[Zhu 等，ProtoBridge §III-C、§V-A/B](https://arxiv.org/html/2611.30191v1) 则按 VC 每包扣一次，交付后反向端到端返信用；用实测校准峰值和启动项后 H200 集合平均 MAPE 仍为 17.76%。两文负载不同，不能据此给仲裁器排名。

## 用现有记录筛选，再做区分实验

- **先验算状态机。** 固定同拍事件顺序和时间单位；无加速单播每拍每输入、输出各至多一个获配。逐跳定额槽模型每拍核对 `发送端可用 + 前向在途 + 下游占用 + 待返及返程在途 = 初始槽数`；VC 所有权另记。单包验首尾到达，堵住下游再释放验无丢重、无信用泄漏。按 [BookSim `Simulation parameters`](https://github.com/booksim/booksim2/blob/master/doc/manual.tex#L626-L652) 区分稳态吞吐与排空后的延迟；有限批次另对齐硬件计时终点。
- **先反证包化，再拟合时钟。** [warp 写](../nvlink/transactions.md) 从 3 到 4 个活跃 lane，发端 Data/Raw 从 32/64.34 降到 16/32.62 B 每 warp。单调按有用字节加固定头已失败。按掩码、跨段、操作留出，先比四向计数，再比时间；不能让链路时钟补偿错包数。热环到大环本地增加约 202 ns、远端约 154 ns，也不支持给所有本地读统一加固定往返常数。
- **用瞬态分离窗口和仲裁。** 单一饱和窗口若有 `C` 份信用、每份 `b` 字节、最早 `R` 拍可复用，长期速率至多 `min(链路字节/拍, Cb/R)`；只测平台值不能分别解出三者。先重放[同口、同芯片异口、跨芯片及旁流对照](../nvlink/VALIDATION.md)，再固定各口总量，把相同索引改成突发或交织，扫突发长度、空隙和独立读链数。观察短旁流停顿、恢复点及完成次序；只给目标卡加本地访存压力，检验拐点是否跟随存储侧移动。
- **冻结后分项评分。** [现有回放](../nvlink/VALIDATION.md) 14,040 个端口方向 Data 计数全对，`replay:41` 却预测 123.414 µs、实测 150.304 µs。对同一留出集分别报逐流尾误差、整批、端口残差和跨进程漂移；已用于选机制的反例只算事后检查。若多组深度、归还延迟和仲裁策略仍落在重复波动内，报告可行范围，不选一个点冒充芯片参数。
