# GPU 跨代分块题｜核读记录与适用边界

核对日：2026-12-30。对应 `topics/current-gpu.md`。只讨论超节点内一个专家落到本 GPU 后的矩阵更新。课程衔接：第 13 讲独立线程调度与集体操作，第 14 讲驻留取整及就绪，第 15 讲寄存器边界与部分和，第 16 讲权重复用、接续和最后交付，第 19 讲共享布局及双缓冲，第 22 讲接口峰值，第 30 讲跨代理交接与 WGMMA。未改写第 24 讲的注意力案例或第 44 讲的机柜资料。

以下为实际查到的官方网页正文、表格和分节摘录。长篇 PTX 网页的抓取文本在后半部截断，后半部按条款检索核读原文摘录，未把检索摘要当规范，也未声称通读全部 ISA、核查生成的机器码或上机测量。滚动页保留核对时所见版本，历史页注明归档号。

## 驻留上限和缓存划分

- NVIDIA [Volta Tuning Guide 12.9，CUDA 12.9.1 归档](https://docs.nvidia.com/cuda/archive/12.9.1/volta-tuning-guide/index.html)，§1.4.1.2–3、§1.4.2、§1.4.3.2。核读独立线程调度、同步注意事项、64 个 warp、64 K 个 32 位寄存器、32 个块、warp 级矩阵接口，以及 96 KB 最大共享划分和超过 48 KB 的选择要求。用于“先过共享内存，再过寄存器”。16×16 的接口不是物理乘法阵列尺寸。旧型号取单独归档，不向当前指南未列出的 7.0 倒推。
- NVIDIA [Hopper Tuning Guide 13.5](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)，§1.4.1.1–3、§1.4.2.4；[Blackwell Tuning Guide 13.5](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)，§1.4.1.1–2、§1.4.2.3。对照 H100（9.0）与 B200（10.0）的寄存器、warp、块、共享内存、簇和分布式共享内存。二者均按每 SM 228 KB、每块可申请 227 KB、CUDA 每块保留 1 KB 处理；簇驻留须另按具体配置核定。落在“先过共享内存”“搬走部分和”和结对排程。只取 10.0 列，不能将 B200 的数据或指令覆盖范围移给所有 Blackwell 产品。
- NVIDIA [CUDA Programming Guide 13.5，§5.1 Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)，核读架构专用与家族目标、功能表及表 33–35 和脚注。10.7 列：每 SM 最多 16 块、32 个 warp、1024 线程、64 K 个 32 位寄存器；统一数据缓存 336 KB，共享划分有 228 和 328 KB 两档大容量选项，每块申请上限 327 KB。该节 KB、K 以 1024 计，主文分别写 KiB 和整数。10.7 与 10.0 同为 32 线程一束，不能把每 SM 驻留束数当成束宽。
- NVIDIA [CUDA Tile IR 13.5，Optimization Guide §12.1–12.2](https://docs.nvidia.com/cuda/tile-ir/13.5/sections/optimization_guide.html)。核读 Rubin Shared-Memory Configuration 和优化提示的性质。默认预算与超大配置有别；使用 328 KB 档还需允许 oversized 模式，L1 限于 8 KB，驱动选择实际划分。这里用它交叉核对上一条的表 35 脚注，不把 Tile 编译器的默认预算泛化到任意 CUDA 内核。“Rubin”一节分开写动态大块申请、超大模式许可、实际划分和实际驻留。

## 从搬入到读出，什么事件能作证

NVIDIA [CUDA Programming Guide 13.5，§4.13 Asynchronous Data Copies](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)，核读 §4.13.2 及其一维、二维以上搬运说明，重点为 async proxy、搬运方向对应的完成机制、共享屏障阶段和预期字节数。结合 [Parallel Thread Execution ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) 中 `cp.async.bulk`、`cp.async.bulk.tensor` 的簇内多播、Overriding tensor property value 与 Target ISA Notes：多播复制到目标 CTA 各自的共享位置；原地修改描述符与指令内覆盖属性不同。`.override::global_address` 从 PTX 9.4 引入，目标为 `sm_107f` 或家族内后继；新址有 16 B 对齐及地址范围可访问等要求。只取布局相同、基址合法的例子，不把任意维数和步长当作独立可改的字段。主文选择按字节跟踪的搬入协议，不声称所有 TMA 模式都只能这样等待。

同一份 PTX ISA 9.5，按下列条款核读，分别落在 Hopper 的寄存器推导、双 CTA 几何、“一槽有三种完成”及迁移题：

- §9.7.17、§9.7.17.1–2、§9.7.17.5.1：对照 WGMMA 组员构成、稠密 FP16 的 `m64n128k16`、输入位置、寄存器片段和成组提交、等待。按第 30 讲的 `sm_90a` 路径，不从 TMA 可用推出 WGMMA 可用。两组各算半片，64 个 FP32 部分和是均分的有效载荷，80 个其他状态另设。
- §9.7.18.1、§9.7.18.2.1、§9.7.18.10：核读 TMEM 行列组织、稠密 `kind::f16` 非 `.ws` 形状及 A、B、D 的可选位置。单 CTA 取 128×128，双 CTA 取合计 256×128，K 步长 16；题中 96 和 80 都是多次更新，不是擅加指令形状。B 在共享区，A 本可在 TMEM，但本题选共享区。
- §9.7.18.5 与表 55、CTA Pair 和 Peer CTA：同簇编号只差最低位；乘加和提交由一个线程发起，双块分配、归还需双方各一束，TMEM 读写有本地 warp 访问范围。与 `tcgen05.mma`、`tcgen05.commit` 的组别一致性要求合读。双 CTA 不是对任意两个已驻留的块临时拼组，也不是两个 warpgroup 各发一次同一更新。
- §9.7.18.7.1、表 58 及 Exclusive Allocation：非独占单次按 32 至 512 中的二次幂，独占按 32 的整倍数，`sm_107f` 上界 576。独占需唯一存活并匹配释放；非独占也可能阻塞，连续申请还有列数不增约束。采用本条细分规则，不把 §9.7.18.1 对早期目标的概述或某个封装的静态校验当全部规则。迁移题的 288 列是 **一次** 所需的列数，非 288 KiB；不是对任意拆分的不可行性证明。
- §9.7.18.6.2.1、§9.7.18.8.5、§9.7.18.11.1、§9.7.18.12.1：核读按发令线程跟踪的 `tcgen05.commit`、相应组别的屏障通知、跨线程同步前后的排序以及 `tcgen05.wait::ld` 的作用。`.sync_restrict::shared::read::mma::a` 是 PTX 9.4 引入、要求 `sm_107f` 或家族内后继的受限通知，只证明所跟踪的 MMA 读完共享 A，不证明 B 或累加结束。主文按最后使用者回收，不以这个通知代替完整完成、跨代理排序或跨卡发布。

## 当代硬件与软件证据

- NVIDIA [Inside NVIDIA Rubin GPU Architecture: Powering the Era of Agentic AI](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)，2026-07-21，核读架构概览、Accelerating rack-scale MoE weight and token movement（图 3 说明）及内存子系统段。取同布局专家的 TMA 基址覆盖和单 GPU HBM4 最高 22 TB/s。内联字段的具体合法条件回到 PTX；未把整机、低精度或其他算子的宣传倍数代入 FP16 题。
- NVIDIA [CUDA 13.5 Brings NVIDIA Vera Rubin GA Support](https://developer.nvidia.com/blog/nvidia-cuda-13-5-brings-nvidia-vera-rubin-ga-support/)，2026-11-04，核读开篇 GA 范围；[CUDA Toolkit 13.5.0 Release Notes](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-toolkit-release-notes/index.html) 的 10.7 支持条目和 [13.5 Update 1 Release Notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/) 的导言、§3.1.1 中 Rubin 库更新。区分先期预览和正式软件支持；不从库版本推出某地有货、具体设备部署、特定内核能生成某条指令或获得库报告的加速比。
- NVIDIA CUTLASS [更新记录](https://docs.nvidia.com/cutlass/latest/CHANGELOG.html) 核对到 4.9.1（2026-12-22），取 4.8.0 的 SM107 容量及 4.9.0 的 A 提前释放条目，与 [Rubin Feature Support](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/rubin_support.html) 支持矩阵互核。该表明确区分每 SM 的 TMEM 256/288 KB、共享内存 228/328 KB。又核读 [tcgen05 MMA Programming Guide](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/tcgen05_programming.html) 的单、双 CTA 分块示例和 [Primitives](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/primitives.html) 的 TMEM 分配参数。示例双块总宽为 256，本题依 ISA 允许的形状改为 128；按 M 切 A 和输出，按 N 切 B 的**搬入**，每方消费完整 B。封装允许的静态参数集合比 ISA 窄，正文不据此承诺任意封装接受 288 列独占申请。

## 题设和复算

每块 256 线程、80 个非累加寄存器、4 KiB 额外空间和 1 KiB 保留或预算余量均用于同题比较。H100、B200 的 1 KiB 有明确文档依据；在其他目标上按题设占位，不外推为统一的 CUDA 保留规则。假定合法布局、地址和取整开销能落入给定预算，TMEM 结果可分批读出。未反推实际寄存器分配、溢出、共享布局或可同时调度的簇数。

每条任务间隔 20 格，整槽持有 44 格，两条交错要求每 SM 每 10 格一片的一段。单块独算每段 48 KiB，两个三槽块 298 KiB；双块合算每方 36 KiB，每 SM 两个三槽块 226 KiB，须两 SM 同时推进两对。结对前后对齐有用工作量；这是容量筛选及给定服务条件下的理想排程，不是实测周期。35、41 格是两种 A 最后读完的假设。改成每段 80 项，整槽 250 KiB，拆成两份 A、三份 B 为 210 KiB；原来每段 96 项即使拆开仍需 250 KiB。

四段冷读、零初值和一次写回时，独立与结对分别为 512、416 KiB，每微秒 50 对对应十进制 26.2144、21.2992 TB/s。多播只按源端逻辑数据与目标落地分别记账，不推断物理事务。二级命中的反例改变的是 HBM 账，不会替共享区释放空间。时间格排程与整卡带宽题没有规定换算关系，均非厂商实测。
