# 从工作负载到 AI 超节点：定量计算机体系结构

**一道贯穿全书的问题**：一层 MoE 的 All-to-All 慢了。你手上有一次改专家放置的机会，也能给下一代芯片增加请求槽、注入带宽或交换端口。什么证据能让你排除其中两项？如果换成另一批 token，结论还成立吗？

把自己当成能决定指令、芯片和整柜接线的架构师。你要给出两份东西：一套能按时交付的机器，以及一个会让你撤回提案的反例。全课分七个阶段，**68 讲讲主线，44 篇专题展开机制，4 个案例做完整决策**。数字从硬件动作一步步推出来，不要求预修微积分。

[入门与数学随查](00-foundations/math.md) · [从第 01 讲开始](00-foundations/01.md) · [闭卷关卡](exercises/checkpoints.md) · [设计评审模板](exercises/design-review.md)

## 怎么学

若位、地址、线程和设备还对不上，先用[入门衔接](00-foundations/math.md)手算一次进位、一次加载和一次跨卡交接。有算子、编译或通信经验可以直接进第 01 讲。

**完整路线**：每四讲为一组。读到组末，点页底的“完整路线”进入专题和案例，最后一篇会带回下一组。按讲号直跳则只读主线。每组用一到三周，按两周一组约 34 周。第一遍跟着算，第二遍遮住答案，改变一个条件，先预测结论会不会翻转。每阶段末做一道[闭卷关卡](exercises/checkpoints.md)。所有输入、推导、例题和答案都在本地 Markdown 里，包括第 08 讲的双卡计时记录。

**超节点诊断路线**：用 [DeepSeek-V4.1-Flash 的一条请求](06-scale-up/60.md)试试能回答几层问题。派工如何变成[方向矩阵](00-foundations/04.md)？[槽位和通知](03-memory-model/31.md)够不够？[割面](04-interconnection/35.md)和[双岛通信栈](topics/current-collectives.md)怎样共同决定完成时间？[复制谁](05-communication/52.md)能让[冷热交接](case-studies/deepseek-v4.1-flash.md)按时？最后做[四轮评审](06-scale-up/65.md)。短线用于找薄弱环节，不替代完整路线。

**必须会推**：谁生产、谁消费、谁占资源、每条边至少有多少工作、最后一项何时完成、哪种错误会推翻结果。**可以查**：具体代际的容量、指令编码、协议字段、产品状态和历史机器参数。讲义给出算例需要的值，真实设计要换成自己交付版本的条件。

## 第一阶段 · 定量分析

**过关**：拿到一段通算重叠的时间线，能给出性能下界，反推硬件规格，并构造一个让原归因失效的纸上对照。

### 从时间线到资源需求

- [01 要不要给下一代芯片加一个通信处理器？](00-foundations/01.md)
- [02 128 GB/s 的通路为什么 64 个在途请求不够？](00-foundations/02.md)
- [03 两条流都在忙，为什么层延迟不是两者取大？](00-foundations/03.md)
- [04 把 MoE 路由结果变成一张硬件需求单](00-foundations/04.md)

专题：[同一张网格，三种并行编排](topics/parallel-models.md) · [划分、局部性与多余工作](topics/parallel-performance.md)

### 从模型到可以签字的证据

- [05 明明是 GEMM，为什么矩阵峰值翻倍几乎没用？](00-foundations/05.md)
- [06 利用率只有 80%，为什么还会有人等八倍时间？](00-foundations/06.md)
- [07 还没有下一代芯片，怎么知道模型不是在自说自话？](00-foundations/07.md)
- [08 一份应该拒绝签字的双卡带宽报告](00-foundations/08.md)

专题：[技术趋势、成本与测量口径](topics/quantitative-design.md) · [固定规模、时间还是内存](topics/workload-scaling.md) · [宿主调度与进程切换](topics/os-scheduling.md)

案例：[一柜 AI 超节点，贵 8 万元的那台值得买吗？](case-studies/quantitative-design.md)

## 第二阶段 · 处理器微架构与并行执行

**过关**：能逐拍解释指令为什么不能发射，把依赖、资源、供数和执行阵列利用率分开，比较不同硬件投入。

### 一条指令从发射到提交

- [09 流水线再切一级，芯片就更快吗？](01-microarchitecture/09.md)
- [10 谁在等谁：从静态排程、记分牌到 Tomasulo](01-microarchitecture/10.md)
- [11 乱序执行，按序负责：窗口、ROB、LSQ 与精确异常](01-microarchitecture/11.md)
- [12 分支预测、推测恢复与指令级并行的上限](01-microarchitecture/12.md)

专题：[指令集、编码与编译器](topics/isa-design.md) · [多周期流水、VLIW 与 EPIC](topics/static-scheduling.md) · [宽发射、动态消歧与 SMT](topics/wide-core.md)

案例：[Tomasulo：没有寄存器肯收的 12，为什么还要上总线？](case-studies/tomasulo.md)

### 从并行线程到矩阵阵列

- [13 从向量机、SIMD 到 SIMT：一条指令带谁走](01-microarchitecture/13.md)
- [14 从驻留到发射：多少个 warp 才能藏住等待](01-microarchitecture/14.md)
- [15 寄存器文件怎么供数：端口、分 bank 与操作数收集](01-microarchitecture/15.md)
- [16 空间阵列与脉动阵列：把哪一维铺在硅上](01-microarchitecture/16.md)

专题：[整数、浮点与累加电路](topics/arithmetic.md) · [循环依赖与向量化](topics/vectorization.md) · [从向量机到科学计算](topics/scientific-parallelism.md) · [从实时 DSP 到领域专用芯片](topics/domain-chips.md)

## 第三阶段 · 存储层次与数据流

**过关**：能为同一个算子分别算逻辑数据、各级实际事务和最低搬运量，判断改布局、扩大 SRAM、增加在途数与加 HBM 的收益何时翻转。

### 从一个地址到一次实际访问

- [17 8 KiB 的 cache 为什么留不住三行数据？](02-memory-hierarchy/17.md)
- [18 未命中还没回来，缓存能接多少新活？](02-memory-hierarchy/18.md)
- [19 把转置搬进 SRAM，为什么还在排队？](02-memory-hierarchy/19.md)
- [20 同一个指针到了另一台设备，谁来翻译、谁来撤销？](02-memory-hierarchy/20.md)

专题：[分配器、地址空间与虚拟机](topics/os-allocation.md) · [分页、置换与抖动](topics/os-paging.md) · [缓存优化与两阶段翻译](topics/cache-translation.md) · [多级存储控制器](topics/memory-design.md)

### 从 DRAM 命令到算法通信下界

- [21 从一位电荷到四笔读：行缓冲、命令时序与调度](02-memory-hierarchy/21.md)
- [22 HBM 的带宽是怎样凑出来的？](02-memory-hierarchy/22.md)
- [23 矩阵乘法的一份数据要搬几次？](02-memory-hierarchy/23.md)
- [24 不把注意力矩阵写出去：在线 softmax 与 FlashAttention](02-memory-hierarchy/24.md)

专题：[设备、文件与阵列读写](topics/os-io.md) · [整条路径的延迟容忍](topics/latency-tolerance.md)

## 第四阶段 · 内存语义、同步与进展

**过关**：能画出一条“标志已到，数据仍不可读”的错误执行；给出正确协议，并说明为什么各个参与者最终能运行、槽位能被安全回收。

### 从程序可观察的值到缓存行权限

- [25 Coherence ≠ Consistency：两颗核为什么都以为自己赢了](03-memory-model/25.md)
- [26 写已经退休，谁还没看见？从 store buffer 到发布与获取](03-memory-model/26.md)
- [27 从 SWMR 到嗅探式 MSI、MESI：两个独立计数器为什么互相拖慢](03-memory-model/27.md)
- [28 目录一致性：少问了谁，多等了哪一跳](03-memory-model/28.md)

专题：[多核吞吐为何饱和](topics/multicore.md) · [弱序与语言契约](topics/ordering.md) · [更新还是失效](topics/sharing-cost.md) · [总线、嗅探与在途请求](topics/snoop-system.md)

继续追一个写者：[协议瞬态与活性](topics/coherence-machines.md) · [分布式目录与多级组织](topics/directory-scale.md)

### GPU、DMA 与跨卡交接

- [29 GPU 上的发布协议：谁可以宣布这一页写完了？](03-memory-model/29.md)
- [30 异步搬运与双缓冲：一块共享内存何时可以改写？](03-memory-model/30.md)
- [31 跨卡门铃响了：哪一端可以读，哪一端可以重用？](03-memory-model/31.md)
- [32 等通知的人占满了机器，谁来送通知？](03-memory-model/32.md)

专题：[线程、锁、条件变量与管程](topics/os-concurrency.md) · [一致性协议放在哪一层](topics/protocol-placement.md) · [异构一致性与形式验证](topics/heterogeneous-memory.md) · [多租户隔离和显存移交](topics/os-isolation.md)

跨代推演：[从 Volta、Hopper 到 Blackwell、Rubin，哪些片上资源不能互借？](topics/current-gpu.md)

## 第五阶段 · 互连网络与交换芯片

**过关**：能从方向矩阵、物理拓扑和路由重建每条边的负载，解释为什么所有割都通过仍可能达不到吞吐，并给出可实现的端口、缓冲和流控方案。

### 链路、流量与路径

- [33 从 SerDes 的一个符号到最后一个有效字节](04-interconnection/33.md)
- [34 把超节点画成有向图：谁在注入，哪条边在搬字节](04-interconnection/34.md)
- [35 专家都很忙，为什么一根线更忙：逐面算下界](04-interconnection/35.md)
- [36 同一张网怎样选路：最忙的链路与最后到的包](04-interconnection/36.md)

专题：[从板线预算到蝶形网络容量](topics/network-capacity.md) · [拓扑变换、静态与自适应选路](topics/topology-routing.md)

### 一个包穿过交换机的过程

- [37 从输入寄存器到输出线：路由器内部流水](04-interconnection/37.md)
- [38 一格缓冲要走多远：信用、往返时延与多跳反压](04-interconnection/38.md)
- [39 明明有空输出，为何不发：队头阻塞、VOQ 与 iSLIP](04-interconnection/39.md)
- [40 等谁先松手：从通道依赖图到整机死锁](04-interconnection/40.md)

专题：[交换数据通路与匹配电路](topics/switch-datapath.md) · [拥塞、服务保证和混部隔离](topics/network-qos.md) · [端点差错恢复和重放](topics/reliable-endpoints.md)

### 从片内到机柜的拓扑选择

- [41 一颗交换芯片有多少口，能向作业承诺什么](04-interconnection/41.md)
- [42 五个邻居口怎么花：全互连、环面与 Dragonfly](04-interconnection/42.md)
- [43 从片上环、网格到两块裸片：一次读究竟走了几段](04-interconnection/43.md)
- [44 从 130 到 260 TB/s：两代 NVL72 和 UALink 的口径](04-interconnection/44.md)

专题：[节点和网络如何反过来限制彼此](topics/system-network.md) · [跨柜异构网与交付边界](topics/fabric-integration.md) · [网络分析、模拟与验收](topics/network-evaluation.md)

案例：[TPU 8t、8i、8tx 与 8i Max：下一枚词元在等谁？](case-studies/tpu-v4.md)

## 第六阶段 · 集合通信与软硬件协同

**过关**：能说明给定算法在哪个模型下最优，比较通用核、自治通信引擎和网内规约，并算出训练与推理并行组的实际字节与等待。

### 先问语义，再选算法

- [45 一次 AllReduce 到底必须搬多少数据](05-communication/45.md)
- [46 环、树与递归交换：端口应该为谁并行](05-communication/46.md)
- [47 把集合算法放回物理拓扑：分层、映射与多轨](05-communication/47.md)
- [48 让交换机复制和求和：省下的流量换来了什么状态](05-communication/48.md)

专题：[节点之间该传地址、发消息，还是把操作发过去？](topics/node-interface.md)

### 端点设计、通算融合和 MoE

- [49 一行激活怎样到达另一张卡：数据路径、地址与发起权](05-communication/49.md)
- [50 给超节点的通信端点定规格：搬运、发令与进展](05-communication/50.md)
- [51 跨卡流水的真实节拍：AllGather 没结束，矩阵乘法能算什么](05-communication/51.md)
- [52 MoE 的两本账：一行数据跨几个域，最忙的专家算多少行](05-communication/52.md)

专题：[给两个互连岛选 NCCL 通信路径，谁发令、谁推进、谁收尾？](topics/current-collectives.md)

**NVLink 微架构研读课**：[从实测和模拟器学 NVLink](nvlink/guide/README.md)。优化现有 H20，先读 01–04：事务量、选口、在途窗口和八卡调度；自己设计通信硬件，再读 05–06：标签回配、信用、反压和交换仲裁。可直接在 GitHub 看逐拍记录，不要求有 GPU。

本机实测：[8×H20 的 NVLink：从地址选口到 56 条并发流](nvlink/README.md) · [模拟器与复测说明](nvlink/USAGE.md) · [独立验收和失败案例](nvlink/VALIDATION.md)

逐拍推演：[一次远端读的 1204 拍：分包、虚通道、仲裁与信用回传](nvlink/cycle/README.md) · [八卡实测：哪些内部假设能被反证，哪些仍不能区分](nvlink/cycle/VALIDATION.md)

### 训练时谁和谁通信

- [53 从 Transformer 算图切出张量并行域](05-communication/53.md)
- [54 数据并行的两本账：梯度何时到齐，显存何时最高](05-communication/54.md)
- [55 把模型排成流水线：一份激活要等多久](05-communication/55.md)
- [56 长序列放在哪里：从 SP、CP 到环形注意力与整机布线](05-communication/56.md)

专题：[分布式文件、重试和重复贡献](topics/os-distributed.md) · [崩溃一致性、日志与 SSD](topics/os-persistence.md)

## 第七阶段 · 从系统需求到整机评审

**过关**：提交一份在工作负载变化、成本和故障约束下仍可检验的 64 卡设计。要能解释哪项收益属于映射，哪项需要改变硬件，哪项证据还缺失。

### 从模型到在线服务

- [57 从一轮推理的形状算到乘法器和 HBM 的配比](06-scale-up/57.md)
- [58 KV 缓存有三笔账：存得下、读得完、分得出去](06-scale-up/58.md)
- [59 在线服务的时钟：动态批、排队和预填充解码分离](06-scale-up/59.md)
- [60 DeepSeek-V4.1-Flash：从 890 B/token 到超节点边界](06-scale-up/60.md)

专题：[检查点和 KV 共用存储时的队列预算](topics/storage-queues.md)

案例：[DeepSeek-V4.1-Flash 与 1214：一份长会话回来时，应该把钱花在显存、主机还是网络？](case-studies/deepseek-v4.1-flash.md)

### 面积、功耗、可靠性与验证

- [61 PPA：在同一块冷板下，算力和复用谁更值钱？](06-scale-up/61.md)
- [62 单片还是 Chiplet：从一张晶圆算到一个可交付端口](06-scale-up/62.md)
- [63 超节点 RAS：一张卡掉线，究竟丢了多少训练进度？](06-scale-up/63.md)
- [64 从带宽除法到周期模拟：一条预测值多少钱？](06-scale-up/64.md)

专题：[从一个柜到整座机房：虚拟化、供电、冷却与交付成本](topics/warehouse.md) · [复盘历代机器：哪些成本变化让旧选择重新成立？](topics/architecture-history.md)

### 毕业设计：一份 64 卡设计，四轮评审

- [65 冻结可复现的交通、语义和物理端口合同](06-scale-up/65.md)
- [66 用五笔资源账解释同一层的三个瓶颈](06-scale-up/66.md)
- [67 唯一通过的方案，为什么仍不值得直接流片？](06-scale-up/67.md)
- [68 把“应该加端口”变成一次可以否决的实验](06-scale-up/68.md)

合上讲义，先交[自己的评审意见](exercises/design-review.md)，再用[最后一关](exercises/checkpoints.md)检查：从可穷举的两路教学模型换回六路真实形状时，哪些参数、依赖和结论必须作废？
