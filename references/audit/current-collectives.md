# 双岛分发与规约设计题｜证据、版本边界与推导

核对日：2026-12-30。对应[八张卡都收齐了，为什么用户还在等？给两个互连岛设计通信栈](../../topics/current-collectives.md)。下列为本次实际查阅的公开页面、PDF 文本中的指定段落及其落点。采用出版者、页面标题、归档编号、相对路径和章名定位；不是整本手册通读记录，也未在机器上验证这些路径。

## 版本如何定

NVIDIA，NVIDIA Collective Communication Library (NCCL), Release Notes。核读发布说明首页和 [NCCL Release 2.32.7](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2327/release-notes/rel_2-32-7.html) 单页，首页所列版本与单页标题都为 2.32.7；这是此次可核到的最新发布说明，不代表各发行渠道或现场二进制已同步。另查 NVIDIA NCCL Archives 的 [nccl_2327 归档发布说明](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2327/pdf/NCCL-Release-Notes.pdf)，December 2026。PDF 封面和页脚仍标 RN-08645-000_v2.29.7，目录、章名和条目则包含 2.32.7；按章名和独立发布页交叉识别，不按页脚判定软件版本。

同日在线 User Guide 首页和 nccl_2327 归档下实际打开的多份 user-guide/docs 页面页题标为 **NCCL 2.32.3 documentation**。以下按这个页题记录接口语义；不把归档目录号当作每页都更新到 2.32.7 的证明。后续增量用发布说明限定，尤其是对端指针范围、GIN 回退和实验内核。正文的版本数是能力边界，非测试环境。

发布说明 PDF 的核读切片与正文对应如下：

- 第 14、13 章，2.28.3、2.28.7 的 Key Features and Enhancements：设备端接口、三项新增主机集合、域内复制引擎路径；GIN 作为公开设备端能力的引入，及多播人数和对等距离判断的变化。落在“先验货”和三种方案。新集合是库接口的新增，不是说这些通信图此前不能用点对点组成。
- 第 11、9 章，2.29.2、2.29.7：主机单边操作、混合对称 AllGather 与 ReduceScatter、设备端复制及规约构件、GIN 多上下文和无跨轨连接场景。落在“把发令、搬运和叫醒消费者分给谁”。只记已有实现与条件，不从发布条目推定每次选路。
- 第 8、6、5 章，2.30.3、2.30.7、2.31.2：远程读与非阻塞排空早期后端限制；分层零 SM、信号强弱、屏障完成范围、窗口大小可以不同；CFT、主机单边多上下文、分层路径改进。指南把跨网零通信线程块起点写为 2.30.6，把强弱信号起点写为 2.30.5；2.30.7 是本次核到集中列出二者的发布说明，不反推两者首次出现在同一补丁。正文只用支持读操作时的排空语义，不断言任一 GIN 后端都能读。
- 第 4、3、2 章，2.32.3、2.32.6、2.32.7：CFT 计数写与等待、套接字 GIN、仅用于 GIN 的窗口、启动完成事件；随后新增实验 Flow、默认不编入的 GENK、可选低延迟对称 AlltoAll、按名单建连、本地可读写对端查询扩展、逻辑端点分组和 GDAKI 能力验证；最后一版含对称 GIN 暂存上限、Vera Rubin 上的 AllGather 与 ReduceScatter 调优及文档修订。落在“先画出卡 2 能碰到的地址”和方案丙。未把调优说明当吞吐数据，未把仅用于 GIN 的窗口当作也能在岛内直接读写的混合窗口。

## 接口契约与生效条件

以下相对位置均在 NVIDIA NCCL Archives 的 nccl_2327 / user-guide/docs 下，例如 [Device-Initiated Communication](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2327/user-guide/docs/usage/deviceapi.html)。重点读了列出的定义、限制与示例说明，非逐行审查示例程序。

- usage/collectives.html，Collective Operations；api/colls.html，Collective Communication Functions 中的 ReduceScatter、AlltoAll、Gather、Scatter 和逐调用配置段。落在“先验货”、迁移题：每对的元素计数、来源和目的片位置、根为通信器编号、全体一致、AlltoAll 不支持原地操作。usage/streams.html，CUDA Stream Semantics 及多流组调用段：普通流调用成功入队、异步完成和组内多流相互约束。正文不把这条普通入队描述推广为所有非阻塞组调用的返回保证。
- usage/bufferreg.html，User Buffer Registration 的开头、NVLink Sharp 与 IB Sharp 注册、Memory Allocator、Window Registration、Zero-CTA Optimization；api/comms.html 的窗口登记与注销；api/flags.html 的 Window Registration Flags 和 NCCL Communicator CTA Policy Flags。落在“给货架编号”和方案乙：2.27 窗口、虚拟内存分配资格、分别相等的窗口内偏移、异长窗口的逐成员越界检查、全体登记和本地注销、驱动与策略以及域内四种和跨网两种集合。这里讲显式选择的条件，不排除特定版本调优器自动选择复制引擎。普通用户缓冲注册、NVLS 用户缓冲注册和设备端对称窗口并非同一功能；IB Sharp 注册小节的每节点一人限定不外推到所有网内集合。
- usage/deviceapi.html，Device-Initiated Communication 的 Device API、Requirements、Cross-Version Compatibility、Host-Side Setup、Simple LSA Kernel、Multimem Device Kernel、Thread Groups、Teams、Segment Types、Host-Accessible Device Pointer Functions。落在三种组、窗口、设备端方案和末节归约。GIN 一般编译门槛与具体后端分列：通用段列 CUDA 12.2、Volta 及以上、GPU 驱动至少 510.40.3，多段物理分配另需 DMA-BUF；GDAKI 段列 CX4 及以上、rdma-core 至少 44.0，其 DMA-BUF 路径列 Linux 至少 6.1。其他内存注册方式、虚拟化和驱动包另有要求，不能把一条组合当充分条件。CFT 段列 CUDA 13.3、Blackwell 及以上、驱动至少 610.43.02。兼容性段对普通预编译 GIN 内核要求升级重编；不将 2.31.2 的即时编译兼容改进外推给所有预编译内核。
- api/device_setup.html，Device API – Host-Side Setup 的设备通信器需求、通信器属性、GIN 后端与连接类型；api/device_memory.html，Device API – Memory and LSA 的屏障、对端指针和多播指针。落在“先画出卡 2 能碰到的地址”和方案丙：申请的资源与协商能力不同，后端须全员支持，明确要求不支持的后端会失败，同轨连接限制目标。内存页在全组编号查询上仍写 LSA 组外返回空；2.32.6 明确扩至可读写的本地伙伴，故正文只在题设给定的两岛拓扑内推导可达性。多播指针不支持含主机内存段的区域。
- usage/p2p.html，Point-to-point communication 的 One-sided communication：主机单边写、目标预登记、等待、同对端同上下文与跨上下文的区别。api/device_gin.html，Device API – GIN 的上下文、写、读、排空、Signals and Counters、网络和混合屏障：本地输入消耗与远端可见分开，强弱信号的覆盖集、协作线程、全部上下文和带读写完成保证的屏障。落在“卡 6 看到两个完成”。两段各自带通知、接收者按代次等待、用完再回信用是题设协议；不是库自动维护下游读者的承诺。
- api/device_reducecopy.html，Device API – Remote Reduce and Copy: Building Blocks for Custom Communication Kernels 的开篇、编译条件、ReduceSum、Copy、ReduceSumCopy 和 Multimem 相关段落。落在“换一道工序”：同一区域一个发起成员、协作线程参加、远端访问前后同步、不会隐式跨 GIN；非完全原地的部分重叠不合法。普通构件的推荐对齐和特定变体的硬性对齐不能混用，低精度、多播、块长与编译选项仍需逐组合核定。正文没有假定任意形状都能运行。
- env.html，Environment Variables 中 CollNet、NVLS、MNNVL 和对称 GIN 内核的启用说明。落在域边界和网内规约：跨主机 NVLink 依赖虚拟内存与运行正常的 IMEX 域；NVLS 要看系统能力与资源分配，不能从 GPU 代际直接推断。普通通信器的自动检测、资源分配失败与自定义设备通信器硬性请求不是同一种失败语义。

## 独立的一手交叉核对

- NVIDIA Technical Blog，Elena Agostini、Simon Schwitanski、Pak Markthub，How DOCA GPUNetIO Unifies GPU-Initiated Networking Across the NVIDIA Software Stack，2026-10-06。核读 NCCL Device API for GIN 中主机初始化、设备准备工作项、通知与轮询段。落在方案丙的直驱分工。文中提及的后端集成年代不替代公开设备接口发布记录；未用性能图给题设赋值。
- NVIDIA Technical Blog，Stephen Sachs 等，Solve NCCL Communication Issues Faster with Runtime Diagnostics，2026-12-09。核读 What’s new in NCCL 2.32 中主动诊断和 RAS 诊断新增项，尤其实际传输类型和涉及成员。落在末尾验收；路径检测不能替代包级计数或消费者时间戳。
- NVIDIA，Scalable Hierarchical Aggregation and Reduction Protocol (SHARP) Rev 3.14.0。核读 Using NVIDIA SHARP with NVIDIA NCCL 网页的 Requirements、Control Flags、Cluster Topology for Using NVIDIA SHARP SAT with NCCL；对照同版本 PDF 的 NVIDIA Hardware Capabilities and Limitations 表及流式聚合资源说明。落在“换一道工序”：这条 InfiniBand 插件路径列 ConnectX-6 HDR 及以上、Quantum HDR 及以上、DOCA-Host、GPUDirect RDMA、插件和相应拓扑。Quantum 和 Quantum-2 流式树并发限制不同，不能拿子网树总数当同一端口并发数。未推断本题四轨已经安装或选中插件。
- NVIDIA，nccl-tests，master 分支 doc/PERFORMANCE.md，核对日可见文本，非固定提交。读 Time、Algorithm bandwidth、Bus bandwidth、AllReduce 和 Summary 中的 AlltoAll 等折算系数。落在“把 80 GB/s 和 200 GB/s 放回各自的分母”与题二。系数是点对点等效口径，未用作网内卸载或多播下的物理端口计数。

## 教学构造与验算边界

沿用第 45–47 讲的交货、割边和映射口径，第 48 讲的多播与归约区别，第 49–50 讲的完成权限与进展条件，第 51 讲的分块依赖和固定计算基准。八卡接线、容量、数据排布、各时间点和所有对照数值均为新构造。四批版本假定有批次连续布局或已计入重排时间，不从一次主机集合内部猜出四个应用可见的完成点。

单向桥载荷 16 MB；每包至多 4000 字节、另计 64 字节是假设的封包层，4000 包和 4032 包相差 2048 字节，不包含控制包、重传和物理编码。计时复算：整单 180 微秒；四批复制引擎 142 微秒；融合 163 微秒；保持每 27 微秒交一批，单批算 28.75 微秒时与复制引擎方案打平。两种迁移分别改变流量矩阵和输出归属。所有带宽均由这些设定推算，未声称获取过真实抓包、生产轨迹、硬件计数器或端到端尾延迟。
