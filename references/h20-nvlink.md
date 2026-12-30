# 8×H20 的 NVLink：公开证据与可证伪的建模假设

资料核对至 **2026-12-30**。正文区分规格、API 契约、他机实验与可操作的对照；对照建议不表示每个变体都已测过。未标发布日期的在线手册以该日为查阅日；论文页码按链接 PDF 从 1 起算。GB/s、TB/s 用十进制，KiB、MiB 用二进制；引用论文时保留作者的 MB/GB 写法。

## 本机实测与文献的对应关系

第 44、49–51 讲的延伸：[中文讲义](../nvlink/README.md)、[页内选址推导](../nvlink/addressing.md)、[验收与反例](../nvlink/VALIDATION.md)。原始资料为本机测量，不把公开论文的 H100、H200、B200 数值填入 H20 参数。

- Fabric Manager 给出参考底板的连接数。实际编号来自 [NVML 拓扑](../nvlink/data/h20/topology.json)，逐对对应关系来自 [有向标签](../nvlink/data/h20/switches.jsonl.gz) 和 [四种大块拷贝的端口差值](../nvlink/data/h20/routes.jsonl.gz)。后两项测的是端口对应和计数，不能单凭 PCI 证明交换芯片永远采用某一内部路由。
- 受 Stan 等的分链路与重映射实验启发，本机分别做了同 backing 换虚拟别名、同虚拟别名换 backing。**两个模 3 数字、一个奇偶位的掩码和五锚点方法是本机拟合结果，不是原论文或 NVIDIA 公开的地址规则。** 依据是[发现页](../nvlink/data/h20/pages.jsonl.gz)、[新页标签](../nvlink/data/h20/colors.jsonl.gz)、[独立改变两端偏移](../nvlink/data/h20/address_routes.jsonl.gz)。在这些拷贝上，选口跟随哪个地址由对照决定：SM 拉取的输入页预测接收号，两类 API 提交和 SM 推送的输出页预测发送号。不能把他机改变源分配后的时间相关性直接当作本机发送口的选择公式。
- 交换芯片框图和反压论文只提供候选机制。将[同口、同芯片不同口、跨芯片](../nvlink/data/h20/collision.jsonl.gz)分开，再做[同端和独立发起对照](../nvlink/data/h20/pressure.jsonl.gz)。不把等效共享系数命名为协议信用数。新页的[索引回放](../nvlink/data/h20/replay.jsonl.gz)独立验证端口分布与时间。
- PTX 和 CUDA 界定程序语义。依赖链与组播分别见[原始时长](../nvlink/data/h20/latency.csv)、[单发起者计时](../nvlink/data/h20/multicast.csv)和[组播端点计数](../nvlink/data/h20/multicast-counters.json)。无需推测 NCCL 当时用了哪种算法，因为这些探针没有调用 NCCL。
- [冻结参数](../nvlink/data/h20/profile.json)保存拟合证据摘要；[验收汇总](../nvlink/data/h20/validation/report.json)分开普通流量、八卡压力、地址回放、同批形状留出和重复实验。没有直接观察到包头、精确信用数、逐跳时钟或实际仲裁状态。

## 先确定建模对象

- **有直接 H20 依据的是参考板拓扑。** NVIDIA [Fabric Manager User Guide](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html)（修订表 v2.3，2025-03-04），`Supported Platforms → NVIDIA Server Architectures` 明列 HGX H20 用第三代 NVSwitch；`The NVIDIA HGX H100 GPU Baseboard` 表 11 后的注明确 HGX H20 与 H100 的 NVLink 拓扑相同。表中每个 GPU 到交换芯片 1、2、3、4 分别是 **4、5、5、4** 条，共 18 条。例如模块 1 到交换芯片 1 用 GPU link 2、3、12、13，不能把连续 link ID 等分成四组。表的 GPU 编号是 **module ID**，不是 CUDA ordinal。另见表 13：MGX H20 NVL16 是不同底板，不能只凭 `H20` 字样套表 11。
- **本机核验条件。** 把 UUID、PCI BDF、module ID、进程内 ordinal 关联；逐条记录存在、激活、速度、远端类型及可得的远端 PCI/端口，按实际交换芯片聚合；另记虚拟化/分区与 fabric 状态。`LINK_COUNT` 只是存在数。若只知 `NV18`、同一 fabric 或 P2P 可达，不能断言链路全速、每对专有 18 条、端口固定配对或请求按某个哈希分布。无法识别交换芯片时保留“未知”，先模拟可观察的端点容量。
- **交换结构与拥塞不矛盾。** Ishii、Wells [Hot Chips 34，2022-08，NVLINK4 NVSWITCH BLOCK DIAGRAM](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf) 展示 64×64 XBAR、每端口路由与事务跟踪、SHARP 控制器/ALU/SRAM。NVIDIA [第三代 NVSwitch，2022-08-23](https://developer.nvidia.com/blog/?p=53977) 的 `Double the bandwidth`、`SHARP collectives and multicast support` 给出 64 端口合计全双工 3.2 TB/s。那不是一张 GPU 的速率，也不是每个端口都接入本机 GPU 的证明。非阻塞交换结构仍受限于同一输出端口、同一 GPU 的注入/接收，以及两端内存系统。框图未给出可直接模拟的队列深度或仲裁权重。

## 26.562、25、450、900 分别是什么

1. NVIDIA [Health Validation，NVLink Bandwidth, Count, and Speed](https://docs.nvidia.com/health-validation/reference/checks/nvlink)（v0.4.0）把 **H100** 的健康检查下限列为 `26562 MB/s`/link，即 **26.562 GB/s**；表中没有 H20 的专用阈值。[nvidia-smi 手册](https://docs.nvidia.com/deploy/nvidia-smi/index.html) `nvlink --status` 展示活动链路的带宽，`--getthroughput` 才是另一个计数接口。若本机状态也显示该值，按原值保存为速率元数据，不能拿来充当应用吞吐。
2. NVIDIA [Hopper Architecture In-Depth，2022-03-22](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) `Fourth-generation NVLink and NVLink Network`：H100 的一条 NVLink 4 每方向两对高速差分线，每方向有效 **25 GB/s**。再对照 [Hopper Tuning Guide 13.1，2026-01-08，§4.3](https://docs.nvidia.com/cuda/archive/13.1.1/pdf/Hopper_Tuning_Guide.pdf)：每 link 双向合计 50 GB/s，18 条对应单卡 **450 GB/s/方向、900 GB/s 双向和**。这是满配参考预算；在 H20 上须先核对平台与活动链路。八卡同时发送的单播载荷只按发端计一次，参考上界 `8×450=3600 GB/s`；再加收端就重复计了相同数据。
3. `2×106.25 Gbit/s ÷ 8 = 26.5625 GB/s`、`25/26.5625 = 16/17` 是算术相容性，**不是编码、包头大小或 FEC 占比的证明**。上述 NVSwitch 资料按每差分对 50 Gbaud PAM4、100 Gbit/s 介绍；健康阈值并未给出这两层的换算规则。尤其不能据此再扣一次 `1/17`，也不能把后文的 256 B 条带等同于 256 B 包、16 B 头或一次内存事务。标称有效速率、FI 的 RAW、应用 goodput 要分别命名和校准。

## 计数器怎样进入模型

依据 NVIDIA [NVML API R620，2026-11-11](https://docs.nvidia.com/deploy/nvml-api/620/pdf/NVML_API_Reference_Guide.pdf) 的 [NvLink Methods](https://docs.nvidia.com/deploy/nvml-api/620/api/group__NvLink.html)、[Field Value Enums](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlFieldValueEnums.html)、[Field Value Queries](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlFieldValueQueries.html) 与 [`nvmlFieldValue_t`](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlFieldValue__t.html)。本机驱动与头文件未必等于该版本。

- 逐 link 的状态、版本和远端有 `nvmlDeviceGetNvLinkState`、`…Version`、`…RemoteDeviceType`、`…RemotePciInfo_v2`；FI 还列 `NVML_FI_DEV_NVLINK_REMOTE_NVLINK_ID` 与 `…SPEED_MBPS_COMMON`（活动链路公共速度，**MB/s**）。不假设远端 PCI 信息一定可见，也不要从 `SPEED_MBPS_L0…L11` 名字推出只有 12 条。
- `NVML_FI_DEV_NVLINK_THROUGHPUT_{DATA,RAW}_{TX,RX}` 是从**被查询 GPU**看的计数，`scopeId=linkId`，`UINT_MAX` 是该字段全链路和。DATA 单位 **KiB**，RAW 是数据加协议开销的 **KiB**，都不是瞬时 KiB/s；`nvidia-smi nvlink -gt d/r` 说明相同。不要混用标为 NVLink 5 的 `COUNT_XMIT_BYTES`、`COUNT_RCV_BYTES`。RAW 不保证覆盖线上全部物理编码；DATA 不保证等于程序有用字节。
- `nvmlDeviceGetFieldValues` 总返回成功只说明至少一个字段成功；逐项看 `nvmlReturn`、`valueType`，失败记缺失。`timestamp` 是 CPU 自 Unix epoch 起的微秒，`latencyUsec` 是 NVML 更新该值的耗时，不是互连时延。批量调用不保证跨字段或跨 GPU 原子快照。先用空闲与已知字节数的多种重复次数确认单调累积、更新节奏和线性；时间戳不前进、计数回退、复位或背景异常的窗口不拟合，不需要清计数器。
- 对同一字段相邻有效样本，`速率[GB/s] = ΔKiB × 1024 / (Δt_us × 1000)`。在相同时长空窗估计背景，在足够长的稳定段比较逐 link 和与聚合值、单播发端 TX 与收端 RX；允许量化与采样错位，勿同时把二者相加。应用另算 `有用字节 / 完成时间`；多流总吞吐用**共同时间窗**内字节和除以窗长，不把各自峰值相加。
- 协议开销的可观测量是同端、同向、同窗的 `ΔRAW−ΔDATA` 与 `ΔDATA/ΔRAW`（分母显著大于噪声）。另报反向 `ΔRAW / 正向有用字节`。改变长度、对齐、合并程度、读写和是否取回原子旧值，比较斜率与阶跃；若比值随模式变，拒绝“固定协议效率”。只用 DATA 级拟合的服务率时不得再乘这项效率。只有 RAW 级预算经过独立校准时，才用 RAW 字节作为服务需求。缺失 RAW 时，时间差不能唯一分解为包头、空泡与排队。

## 两篇容易混淆的 2026 年论文

**Stan 等，[Scale-up networking research: the next frontier](https://djapg7v42ea9q.cloudfront.net/pdf/hotnets26-final29.pdf)，[HotNets ’26](https://doi.org/10.1145/3847290.3859937)，2026-11-16 至 17。** 图 7 明标 DGX H100；以下是作者在其环境下的观测与归因。

- pp. 2–4，§§2.1–2.2、图 3–6：按 NVML 分链路观察，重复写中 256 B 块稳定落在同一条作者称为 *lane* 的路径；2 MB 页重映射、不同页同偏移的对照支持作者对源物理页及页内偏移都参与选择的解释。这里的 18 路对应可计数的 **link**，不是差分对。2 MB CE 写随源缓冲区变化，作者报告吞吐差异最高约 10%；图 4 是相关性，不给出通用映射算法。图 6 的单路 gather 与等量连续拷贝还改变了访存形态。
- **H20 对照：** 固定操作和总有用字节，在自有分配内扫 32/64/128/256/512 B 边界、步长和起始偏移；用成批重复放大到远超 KiB 量化，先验证每次确有流量。固定一端轮换另一端，分 CE 写、SM 写、SM 读并交换 GPU；可用 VMM 在不同虚拟地址映射同一分配，再对比不同分配的同偏移。只观察分配间差异不能断言物理位函数。记录 `p_l=ΔDATA_l/ΣΔDATA`、有效链路数 `1/Σp_l²` 和最忙链路占比。若同分配的分布不稳定，或加入本地同形 gather 对照后最忙链路不能预测留出样本的耗时，就不固化 256 B 静态条带模型。
- p. 4，§2.3、图 7–8；pp. 6–7，图 10–11：多个 CE 流汇入 GPU 7，GPU 5 还向另一目的地发送 SM 流。重叠期后者也变慢，汇聚结束后恢复；作者将其解释为反压造成的队头阻塞，并用分块调速做对照。同源 CE 串行是其设置中选用 SM 旁流的原因，不是 CUDA 保证。p. 5 §3.1 的“32 MB 在 3.2 Tb/s 用 8 µs”与量纲不符：十进制应为 **80 µs**。该页的事件差值也不是通用校正常数。
- **H20 对照：** 先测同源双流发往不同目的地；再保持源、旁流和该源主流不变，仅增加其他源到主目的地的汇聚。配上端点全分离、仅共目的、仅本地内存压力，以及把额外流分散到多个目的地的对照。比较重叠前/中/后每流速率，并以主流实际占用匹配同源基线。若旁流损失超出同源带宽分摊，且随远端汇聚出现、限速后恢复，才有理由在模拟器添加跨目的耦合项；仍不能仅靠端点 FI 定位交换机内部 FIFO 或信用数。

**Huang、Wu，[FabricPerf](https://doi.org/10.1145/3789240.3829172)，SIGCOMM ’26，2026-08-11 在线发表，pp. 642–656。** §5 对象是 H100 NVL8 与 GB200 NVL72 中的 **16 张卡**，NCCL 2.28.9、Ring。不是 H20，也不是全 72 卡同时测量。

- §§3.1–3.2、图 6–7、§5 表 3–4：用内核协议的接收就绪、发送方观察就绪、发送、fence 后、接收方观察到达五个时间点和轮询次数拆分延迟；首次轮询已经就绪会丢失真实到达时刻。GPTP 三角一致性平均误差 106.45 ns、最大 364.6 ns，是其时钟校验结果，并非单向时延或绝对精度保证。软件时间点不是链路抓包。
- §6.2、图 12–13：H100 的尾部 channel 延迟约为典型中位数的两倍；作者明确 **channel 是核/内存流水线粒度，不是 PHY 端口**。不能拿它独立证明 HotNets 的 256 B 映射。§6.3、图 14–15 的高负载网络缓冲区近零 LLC 命中是 **GB200** 案例，排除了始终缓存的外部写流。H20 可固定地址分布而改变 CTA 数、通道数和缓冲区复用距离，再固定 CTA 数轮换分配。若尾延迟随 CTA/复用变化而 link 分布稳定，应先检验端点与同步瓶颈。

## 如何把 API 与独立研究变成可检查的实验

### 可达性、发起方、反向流

NVIDIA [CUDA C Programming Guide 12.9.1](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html) §§6.2.9.3–5 与 [Runtime API：Peer Device Memory Access](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__PEER.html)：普通 `cudaMalloc` 内存先按有向设备对检查 `cudaDeviceCanAccessPeer`，在访问者上 `cudaDeviceEnablePeerAccess`，反向另开。8 卡共有 56 个有向对。隐式 NULL 流的跨卡复制有两侧排序约束；异步复制可重叠，不保证实际并行。能力与 API 成功都不替代链路流量证据。

- 同为 A→B 的有用数据，**push** 是 A 读本地、写 B；**pull** 是 B 向 A 发读请求、A 返回数据。SM 读只在寄存器消费与读后再写本地 HBM 是两个负载。CE 按实际 stream 所属设备、源/目的指针、调用方式与时间线分类，不能只看指针顺序认定执行引擎。按 A-TX、A-RX、B-TX、B-RX 四个方向分别核计；将 A→B 分别与 B→A、A→C、C→B、C→D 叠加，区分反向需求、共发送、共接收与无共享端点。在共同窗口检查并发，避免把串行当公平共享。
- NVIDIA [NVbandwidth，2026-04-14](https://developer.nvidia.com/blog/nvidia-nvbandwidth-your-essential-tool-for-measuring-gpu-interconnect-and-memory-performance/) `Multiple copy methods`、`Measurement details`、`Bidirectional bandwidth tests`：CE 用异步复制，SM 用自定义内核；先以自旋门控预排开始事件、重复复制、停止事件，再放行。文中双向示例是 CE 测一条流、另一条反向施压，SM 为交替 warp；**不能据此把每个版本的 D2D 矩阵值都当双向和**。对照时保存版本、完整测试名、方向、每次实际字节、循环数、输出标题与单位。NVIDIA [DCGM NVBandwidth Plugin，2026-11-12，Behavior](https://docs.nvidia.com/datacenter/dcgm/latest/reference/diagnostics/plugins/nvbandwidth.html) 还说明可跳过不可达路径，诊断不判定是否达到预期性能。
- [ParallelKittens，2025-11-17，§3.1.2 表 1、图 2–3](https://arxiv.org/html/2511.13940v1)：1 GB 传输的 H100 列中 CE、TMA、寄存器路径分别为 368.82、350.01、342.68 GB/s。图 2 改变的是总量内的粒度。H20 要分开扫总消息、每次提交粒度、并发 CTA 和向量宽度；不能将某个拐点直接当 CE 固定启动开销。
- Ma 等，[Demystifying NVSHMEM，2026-06-04，§VII-A/B 图 4](https://arxiv.org/html/2606.05951v1)：同节点 H200 NVLink 4、NVSHMEM 3.3.9、32 CTA×256 线程，bulk put/get 分别达到 313/141 GB/s，标量 g 低于 9 GB/s。包含库与工作划分成本。H20 可固定有效字节、从单条依赖链扫至多条独立读链，再增加活跃 warp；若读写差随在途数缩小，不能把低并发读速率设为物理链路上限。

### 计时、单边加载与原子

- [CUDA Runtime：Event Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html) `cudaEventElapsedTime` 与上引 12.9.1 §6.2.9.3：同设备成对计时，事件和记录流也须同设备；跨设备可以 `cudaStreamWaitEvent`，不能跨卡直接求事件差。返回 **ms**、分辨率约 **0.5 µs**，其他流可能插入。用同流重复批次、空批对照和不同重复数的时间斜率，并把 CPU 端到端时间分列；多设备总窗须有共同起止依赖。分别记录提交、设备完成、对端观察三个终点。
- 12.9.1 §§10.5、10.13–14：`clock64()` 是每 SM 周期计数，包含调度等待；同一线程做地址依赖的远端指针追逐，末值必须参与可检查结果，检查生成指令、测本地同形链、改变工作集与步长，报告 cycles/load 和频率依据。**单边发起的 load 仍是请求、远端服务、响应及本地消费的往返依赖延迟**，不能除二称单程。单向写可见性若无跨 GPU 时钟校准与误差界，只报同源计时的发布—观察—确认往返；单测 store 发射或 fence 返回不等同于对端看见数据。
- [CUDA C++ Memory Model §5.8.1–3](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html) 和 [Runtime Device Management：P2P 属性及原子能力](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html)：跨 GPU 并发访问设备内存的同步标志，保守要求各访问 GPU 到驻留 GPU 的 `cudaDevP2PAttrNativeAtomicSupported=1`；部分支持时另查版本提供的 `cudaDeviceGetP2PAtomicCapabilities` 操作/宽度掩码，未满足内存模型条件就跳过。用正确对齐的 system-scope 原子，生产者完成数据写后 release 发布序号，接收者 acquire 观察该序号后读数据；复用前确认，多个写线程须先汇合。`volatile`、单独 `__threadfence_system()`、默认 device-scope `atomicAdd` 或 relaxed 的 `atomicAdd_system` 均不能单独替代上述协议。
- 原子另报 ops/s、ns/op 和双向 FI 字节/op。对比本地/远端、同址热点/独立地址、旧值形成依赖/无需返回，检查生成的是取回旧值的原子还是无返回归约，核对最终计数和必要的旧值。失败的能力检查不能当零速率；热点串行化不等于网络饱和。

### 竞争、同步与 NVLS

- Zheng 等，[Understanding Contention in GPU Scale-Up Domains，HotNets ’26，2026-11-16 至 17，§§3.1–3.2 图 2–3](https://djapg7v42ea9q.cloudfront.net/pdf/hotnets26-final216.pdf)：核对 8 页原文的第 4 页实验设置和第 5 页图 2–3。同质大块与异质 CE/SM/TMA 的共享差异在 **B200** 上测，入向/出向 CE 与注意力访存竞争在 **B300** 上测。对 H20 只借鉴控制变量：相同/不同块长、固定端点异引擎、只在源或目的加本地读写流，观察每流相对独跑速率；不要预置 CE 优先级。
- Devraj 等，[The Cost of Synchronization in GPU Scale-Up Domains，2026-11-18 v2，§3 图 2](https://arxiv.org/html/2608.22503v2)：A100/H100/H200 训练轨迹显示各 rank 到达时间差可占显著比例。对 H20 分别验证同步放行、已知偏移放行和自然到达，分开建模等待与实际传输；不要用集合通信慢尾直接拟合 NVSwitch 延迟。
- **NVLS 是 NVLink SHARP，不是普通 P2P，也不是 NVLSM。** [CUDA Driver：Multicast Object Management §§6.30.1–2](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MULTICAST.html) 要求先查 `CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED`，再区分创建、加入、绑定、映射权限与实际操作。[PTX ISA 9.5 §§8.2.3、9.7.10.15](https://docs.nvidia.com/cuda/pdf/ptx_isa_9.5.pdf) 区分 `multimem.st` 广播写、`multimem.ld_reduce` 多位置加载归约返回、`multimem.red` 对各位置做归约；普通 `ld/st` 不能访问 multicast 地址。
- [NCCL 环境变量：NCCL_NVLS_ENABLE、NCCL_ALGO、NCCL_DEBUG_SUBSYS](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)（NVLS 开关自 2.17）：`0` 禁用，`1` 启用、`2` 默认；无支持时初始化成功仍可能未使用，2.27–2.28 与 2.29 的资源分配失败行为也不同。对照同一组 2/4/8 ranks、相同 dtype/操作/消息及注册条件下禁用、默认、明确选择 NVLS 的运行；须用实际算法/内核轨迹及日志确认每个尺寸的路径并验证结果。把应用字节、集合算法归一化 bus bandwidth、FI 端口字节分列。交换机复制或归约时，发送与接收端数据量不必像单播一样守恒；不应把集合带宽再当点对点容量。

**模型取舍：** 先以有向端点容量、各路径启动成本和实测单流曲线作基线。分配、GPU 对、消息尺寸、并发模式按组留出；在同一留出集比较完成时间、每流速率、尾分位与逐 link 残差。只有独立对照支持且改善超出重复波动时，才加入条带、反向服务需求、内存竞争或跨目的耦合。没有对应观测时保留等效参数和适用范围，不把拟合值称作硬件内部常数。
