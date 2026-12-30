# 教材核读范围与课程落点

核对日：2026-12-30。这是编校索引，不是学生的必读书单。[课程目录](../../README.md)按知识依赖组织；这里反过来按**版次 → 分册 → 物理页 → 讲次或专题小节**定位。同一道理在几本书里出现，正文可以只推一次，再换一个约束重新判断。

**“逐页”采用什么口径？** 每份原件从第一张 PDF 页起算，核读逐页可辨的文字、论证、题意、公式、表项和图注。相邻页共同完成一件事时合并记录，正文之外的目录、书目、索引、空白、占位页也明确登记。关键图和表的版面复核范围在各档另列。登记页数只用于发现漏页或重号，不表示逐像素验证、复做全部题目、逐条核实所引文献或验证过所有硬件。课堂采用独立算例，不把原书图表或题库搬进仓库。

五套材料的本轮校本合计 **4,152 个物理页位**：1,563＋877＋296＋581＋835。这个数包括初稿、附篇和非技术页，不能当成“4,152 页正式版正文”。有两处重要例外：**第 7 版附录 L 没有取得技术正文；Culler 等的逐页底稿是公开初稿，不是正式印本。** 各分册入口如下。

## Computer Architecture: A Quantitative Approach

Hennessy、Patterson、Kozyrakis，第 7 版，ISBN 9780443154065。[出版方书目](https://shop.elsevier.com/books/computer-architecture/hennessy/978-0-443-15406-5) · [出版方配套目录](https://shop.elsevier.com/books/book-companion/9780443154065) · [分页校本](https://caaqa.bmukou.org/)。第 5 版样章只保留旧算例的原始定位；没有将其余旧版章节算作第 7 版证据。分册边界处可能夹有下一章的分目或空白页。

**第 1–7 章，共 650 页。**

- [第 1 章，92 页](ca01.md)：技术、功耗、成本、可靠性、度量与误判 → [从跨平台基准到整柜成本](../../topics/quantitative-design.md)。
- [第 2 章，82 页](ca02.md)：存储技术、十类优化、保护与具体处理器 → [存储控制器](../../topics/memory-design.md)。
- [第 3 章，112 页](ca03.md)：编译、预测、改名、相关性、动态调度和多线程 → [宽核与选择性等待](../../topics/wide-core.md)。
- [第 4 章，92 页](ca04.md)：向量、SIMD、GPU、循环相关与实际利用率 → [循环向量化](../../topics/vectorization.md)。
- [第 5 章，90 页](ca05.md)：共享内存、多核、同步与扩展 → [多核吞吐](../../topics/multicore.md)。
- [第 6 章，116 页](ca06.md)：公用计算、硬件虚拟化、高性能 I/O、设施与定制硅片 → [仓库级系统](../../topics/warehouse.md)。
- [第 7 章，66 页；附录 E，28 页](ca07-e.md)：领域专用设计、不同 DNN 平台、嵌入式与 DSP → [端侧和机房的不同约束](../../topics/domain-chips.md)。

**附录和前后页。** A–C 的分册共 206 页；D–M 共 602 页位，含上列 E 和下列 L 的两页；其余 105 页单列。

- [A 56 页、K 78 页](ca-a-k.md)：ISA 与机器家族 → [指令集选择](../../topics/isa-design.md)。
- [B 70 页、L 的两个页位](ca-b-l.md)：基本缓存、保护、地址转换 → [缓存与翻译](../../topics/cache-translation.md)。
- [C 80 页、H 46 页](ca-c-h.md)：流水线实现、多周期、VLIW、EPIC → [静态排程](../../topics/static-scheduling.md)。
- [D 70 页](ca-d.md)：阵列、故障和排队 → [检查点与 KV 争用](../../topics/storage-queues.md)。
- [F 122 页](ca-f.md)：互连分层与商用实现 → [跨柜异构网](../../topics/fabric-integration.md)。
- [G 36 页、I 48 页](ca-g-i.md)：向量处理机、大规模并行和科学负载 → [科学计算](../../topics/scientific-parallelism.md)。
- [J 76 页](ca-j.md)：定点、浮点、快速加乘除与误差 → [算术部件](../../topics/arithmetic.md)。
- [M 96 页](ca-m.md)：历代技术与设计取舍 → [架构演进](../../topics/architecture-history.md)。
- [封面、书名、目录、致谢、书目和索引 105 页](ca-index.md)：反查易混概念与版面差异，不把检索命中当成教学覆盖。

**附录 L 的核读缺口。** 分页校本第 1 页仅为在线提示，第 2 页已是 M 目录。[出版社提供的 L 入口](https://brand.elsevier.com/share/fgweCHQS1h3RTZEEjjbB)未返回可读取的正文；[Yale 的另一版同名文件](https://zoo.cs.yale.edu/classes/cs323/CAAQA6E/Appendix_L_online.pdf)也是两页提示，且属于第 6 版。不能把题名、空白、旧版或检索摘要当作第 7 版技术内容。[第 20 讲](../../02-memory-hierarchy/20.md)、[缓存与翻译](../../topics/cache-translation.md)、[虚拟机的两套地址](../../topics/os-allocation.md)、[仓库级系统](../../topics/warehouse.md)已分别推导共享翻译、聚合、多页尺寸、嵌套遍历、撤销与在途写。仍需第 7 版实际在线正文才能逐项确认与该附录的差集。

## Parallel Computer Architecture: A Hardware/Software Approach

Culler、Singh、Gupta。[作者目录](https://people.eecs.berkeley.edu/~culler/book.alpha/) · [1997 年公开初稿](https://cdn.prexams.com/6709/book%20aproach.pdf) · [出版社第 1 版分节目录](https://shop.elsevier.com/books/parallel-computer-architecture/culler/978-1-55860-343-1)。校本 877 页，前置材料有合页，按实际物理页连续登记，不能把初稿页码写成正式版页码。第 4、12 章与附录 A 共用一档，分两个区间。

- [1–127，前置材料和第 1–2 章](pca01-02.md) → [分解、分配、编排、映射](../../topics/parallel-models.md)。
- [128–191，第 3 章](pca03.md) → [工作集和额外通信](../../topics/parallel-performance.md)。
- [192–255，第 4 章；846–877，第 12 章及附录 A](pca04-12.md) → [如何扩问题、如何扩机器](../../topics/workload-scaling.md)。
- [256–351，第 5 章](pca05.md) → [更新与失效的实际代价](../../topics/sharing-cost.md)。
- [352–419，第 6 章](pca06.md) → [嗅探整机实现](../../topics/snoop-system.md)。
- [420–509，第 7 章](pca07.md) → [节点与通信抽象](../../topics/node-interface.md)。
- [510–609，第 8 章](pca08.md) → [分布式目录](../../topics/directory-scale.md)。
- [610–671，第 9 章](pca09.md) → [软硬件协议分工](../../topics/protocol-placement.md)。
- [672–747，第 10 章](pca10.md) → [整机与网络联立](../../topics/system-network.md)。
- [748–845，第 11 章](pca11.md) → [延迟容忍](../../topics/latency-tolerance.md)。

**目录差异核查。** 对照出版社列出的编号小节，初稿第 8 章把 SGI Origin 单列为 8.6，NUMA-Q 位于 8.7；出版方网页把 Origin2000 概览列在 8.5.3，NUMA-Q 从 8.6 开始。正文分别讲 Origin、NUMA-Q、IQ-Link、HAL S1 及层次目录。第 10 章网页的 Myricom 为 10.8.4，初稿在它之前另列 SGI Origin 网络，两者都保留。第 11 章网页把显式消息的同线程越过等待与换线程列为 11.3.4、11.3.5，初稿同列为 11.3.4，专题分别推导。这种核对能发现编号和主题差异，**不能排除正式印本正文、题目和图表还有其他增删**。

## A Primer on Memory Consistency and Cache Coherence

Nagarajan、Sorin、Hill、Wood，[第 2 版作者公开 PDF](https://pages.cs.wisc.edu/~markhill/papers/primer2020_2nd_edition.pdf)，2020，296 页。

- [1–112，前置材料和第 1–5 章](primer01-05.md) → [内存模型](../../topics/ordering.md)。
- [113–232，第 6–9 章](primer06-09.md) → [控制器、瞬态与活性](../../topics/coherence-machines.md)。
- [233–296，第 10–11 章和卷末](primer10-11.md) → [异构一致性与验证](../../topics/heterogeneous-memory.md)。

## Principles and Practices of Interconnection Networks

Dally、Towles，2004，[出版社书目](https://shop.elsevier.com/books/principles-and-practices-of-interconnection-networks/dally/978-0-12-200751-4)，ISBN 0-12-200751-4。按 581 页 PDF 校本登记，第 28 张是印刷页 1。

- [1–115，前置材料和第 1–4 章](ppin01-04.md) → [物理约束、容量和蝶形网络](../../topics/network-capacity.md)。
- [116–247，第 5–11 章](ppin05-11.md) → [拓扑与选路](../../topics/topology-routing.md)。
- [248–331，第 12–15 章](ppin12-15.md) → [流控、活性和服务保证](../../topics/network-qos.md)。
- [332–415，第 16–19 章](ppin16-19.md) → [路由器数据通路与分配器](../../topics/switch-datapath.md)。
- [416–475，第 20–22 章](ppin20-22.md) → [端点、差错与总线](../../topics/reliable-endpoints.md)。
- [476–581，第 23–25 章、A–C、书目和卷末](ppin23-25.md) → [网络评估与模拟](../../topics/network-evaluation.md)。

## Operating Systems: Three Easy Pieces

Arpaci-Dusseau 与 Arpaci-Dusseau，[作者公开站](https://pages.cs.wisc.edu/~remzi/OSTEP/)。按可下载的 68 份独立文件计 835 页。首页版本为 1.10；前言、第 9、32 章等分册页脚已有 1.20，不能按首页重写全部版次。E–H 的 22 页只抽取概念，没有恢复操作任务。

- [前置页、1–11 章](os01-11.md) → [进程与调度](../../topics/os-scheduling.md)。
- [12–17 章、虚拟机附篇](os12-17.md) → [地址、分配和映射](../../topics/os-allocation.md)。
- [18–24 章](os18-24.md) → [分页与置换](../../topics/os-paging.md)。
- [25–34 章、管程附篇](os25-34.md) → [并发协议](../../topics/os-concurrency.md)。
- [35–41 章](os35-41.md) → [设备、文件与布局](../../topics/os-io.md)。
- [42–46 章](os42-46.md) → [持久化、日志与闪存](../../topics/os-persistence.md)。
- [47–51 章](os47-51.md) → [分布式接口与重试](../../topics/os-distributed.md)。
- [52–57 章](os52-57.md) → [多租户防护边界](../../topics/os-isolation.md)，限防御性系统设计。
- [附篇 E–H](os-appendices.md) → [入门衔接](../../00-foundations/math.md)和上述操作系统专题；命令、评分和实现练习不进入课程。

## 当前技术的原始证据

- [DeepSeek-V4.1-Flash，51 页及 1214 版配置](flash41.md) → [第 60 讲](../../06-scale-up/60.md)与[长会话案例](../../case-studies/deepseek-v4.1-flash.md)。
- [MoonBright，20 页](address-current.md) → [第 20 讲](../../02-memory-hierarchy/20.md)的 GPU 页表建立、失效与回收。作为当代研究独立取证，不用来冲抵附录 L。
- [FlashAttention-4，20 页](attention4.md) → [第 24 讲](../../02-memory-hierarchy/24.md)。
- [GPU 代际与执行边界](current-gpu.md) → [从 Volta 到 Rubin](../../topics/current-gpu.md)。
- [集合通信与设备端接口](current-collectives.md) → [双岛通信栈](../../topics/current-collectives.md)。
- [第八代 TPU 的结构、产品状态和历史证据](tpu-current.md) → [TPU 案例](../../case-studies/tpu-v4.md)。
- [HBM4、SPHBM4 与样品口径](../21-24.md) · [Vera Rubin NVL72 和 UALink 的不同公开口径](../41-44.md)。

这三篇报告与论文的 91 页不在教材页数内；手册、博客和厂商产品资料采用各自记录所列的核读范围，不因课程更新就声称历代规范全部读完。返回[分讲档案](../README.md)。
