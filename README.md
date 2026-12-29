# 从工作负载到 AI 超节点：定量计算机体系结构

**一道贯穿全书的问题**：一层 MoE 的 All-to-All 慢了。你手上有一次改专家放置的机会，也能给下一代芯片增加请求槽、注入带宽或交换端口。什么证据能让你排除其中两项？如果换成另一批 token，结论还成立吗？

这是一套面向有算子、编译或通信经验的工程师的中文自学讲义。目标是能独立提出并评审从执行核心、存储和同步协议到整个 scale-up 域的设计。**68 讲，7 个阶段，24 个实验入口，17 组研读记录，4 份原文伴读。** 主线从数字和硬件动作推到公式，不要求预修微积分。

[从第 01 讲开始](00-foundations/01.md) · [数学随查](00-foundations/math.md) · [闭卷关卡](exercises/checkpoints.md) · [设计评审模板](exercises/design-review.md) · [如何核对资料](references/README.md)

## 怎么学

第一次先按顺序读 01–08。每讲先遮住解答，在纸上预测哪项改动会有效，写出单位与一个会推翻自己的结果，再运行实验。每四讲为一个学习单元；每阶段结束做一道[迁移题](exercises/checkpoints.md)。一周一个单元可走 17 周，遇到协议或证明可以拆成两周。不要把看懂算式和能独立重建模型混在一起。

如果想先判断这门课是否切中自己的问题，用这条短线做一次诊断：[04 从 token 建矩阵](00-foundations/04.md) → [35 切面能否解释](04-interconnection/35.md) → [52 复制哪个专家](05-communication/52.md) → [67 为什么方案会翻转](06-scale-up/67.md) → [68 用分波挑战加端口](06-scale-up/68.md)。然后回到主线补齐它依赖的机制。

所有命令在仓库根目录运行。常规实验只需要 Python 3.10+ 标准库，不需要 GPU。每个实验文件内有可改的输入或命令行参数。第 08 讲提供真实双卡样本供离线回放，只有显式指定 `--run` 才需要支持 CUDA 的 PyTorch 和两张可用的卡。

```bash
python3 labs/01.py
python3 labs/04.py --matrix
python3 labs/07.py --csv labs/data/pair-c2.csv --fit 2 4
python3 labs/65.py --stress
python3 labs/68.py --link-eff 0.95 --tile-eff 0.80
python3 -m unittest discover -s tests
```

**主干与查阅的分界**：先掌握每讲的因果关系、必要条件和反例。具体 GPU 代际的调度限制、协议瞬态表、DRAM 时序常数、SerDes 编码字段、厂商版本差异，在需要验证这些前提时再查。研读记录标注了具体页段和外推边界，讲义不是对所有教材和手册的逐页翻译。文中的合成规格、文献报告值与本仓库实测按来源区分。

## 第一阶段 · 定量分析

**过关**：拿到一段通算重叠的时间线，能给出性能下界，反推硬件规格，并构造一个让原归因失效的对照实验。

### 从时间线到资源需求

- [01 要不要给下一代芯片加一个通信处理器？](00-foundations/01.md) · [局部加速与反事实](labs/01.py)
- [02 128 GB/s 的通路为什么 64 个在途请求不够？](00-foundations/02.md) · [Little 定律与有限窗口](labs/02.py)
- [03 两条流都在忙，为什么层延迟不是两者取大？](00-foundations/03.md) · [依赖图与双缓冲](labs/03.py)
- [04 把 MoE 路由结果变成一张硬件需求单](00-foundations/04.md) · [保持行列和，改变切面流量](labs/04.py)

[研读 01–04](references/01-04.md) · [伴读：Hennessy 与 Patterson《计算机体系结构：量化研究方法》第 5 版第 1 章](case-studies/quantitative-design.md)

### 从模型到可以签字的证据

- [05 明明是 GEMM，为什么矩阵峰值翻倍几乎没用？](00-foundations/05.md) · [多级 Roofline](labs/05.py)
- [06 利用率只有 80%，为什么还会有人等八倍时间？](00-foundations/06.md) · [排队与同步尾部](labs/06.py)
- [07 还没有下一代芯片，怎么知道模型不是在自说自话？](00-foundations/07.md) · [校准与留出检验](labs/07.py)
- [08 一份应该拒绝签字的双卡带宽报告](00-foundations/08.md) · [可选实机实验](labs/08.py)

[研读 05–08](references/05-08.md) · [两次拷贝一批的原始样本](labs/data/pair-c2.csv) · [八次一批的样本](labs/data/pair-c8.csv)

## 第二阶段 · 处理器微架构与并行执行

**过关**：能逐拍解释指令为什么不能发射，把依赖、资源、供数和执行阵列利用率分开，比较不同硬件投入。

### 一条指令从发射到提交

- [09 流水线再切一级，芯片就更快吗？](01-microarchitecture/09.md)
- [10 谁在等谁：从静态排程、记分牌到 Tomasulo](01-microarchitecture/10.md)
- [11 乱序执行，按序负责：窗口、ROB、LSQ 与精确异常](01-microarchitecture/11.md)
- [12 分支预测、推测恢复与指令级并行的上限](01-microarchitecture/12.md)

[实验 09：指令时序与重放](labs/09.py) · [研读 09–12](references/09-12.md) · [伴读：Tomasulo 1967 原论文](case-studies/tomasulo.md)

### 从并行线程到矩阵阵列

- [13 从向量机、SIMD 到 SIMT：一条指令带谁走](01-microarchitecture/13.md)
- [14 从驻留到发射：多少个 warp 才能藏住等待](01-microarchitecture/14.md)
- [15 寄存器文件怎么供数：端口、分 bank 与操作数收集](01-microarchitecture/15.md)
- [16 空间阵列与脉动阵列：把哪一维铺在硅上](01-microarchitecture/16.md)

[实验 13：执行掩码、调度与阵列形状](labs/13.py) · [研读 13–16](references/13-16.md)

## 第三阶段 · 存储层次与数据流

**过关**：能为同一个算子分别算逻辑数据、各级实际事务和最低搬运量，判断改布局、扩大 SRAM、增加在途数与加 HBM 的收益何时翻转。

### 从一个地址到一次实际访问

- [17 8 KiB 的 cache 为什么留不住三行数据？](02-memory-hierarchy/17.md)
- [18 未命中还没回来，缓存能接多少新活？](02-memory-hierarchy/18.md)
- [19 把转置搬进 SRAM，为什么还在排队？](02-memory-hierarchy/19.md)
- [20 同一个指针到了另一台设备，谁来翻译、谁来撤销？](02-memory-hierarchy/20.md)

[实验 17：缓存、MSHR、bank 和地址翻译](labs/17.py) · [研读 17–20](references/17-20.md)

### 从 DRAM 命令到算法通信下界

- [21 从一位电荷到四笔读：行缓冲、命令时序与调度](02-memory-hierarchy/21.md)
- [22 HBM 的带宽是怎样凑出来的？](02-memory-hierarchy/22.md)
- [23 矩阵乘法的一份数据要搬几次？](02-memory-hierarchy/23.md)
- [24 不把注意力矩阵写出去：在线 softmax 与 FlashAttention](02-memory-hierarchy/24.md)

[实验 21：DRAM 时间线、矩阵分块和在线归约](labs/21.py) · [研读 21–24](references/21-24.md)

## 第四阶段 · 内存语义、同步与进展

**过关**：能画出一条“标志已到，数据仍不可读”的错误执行；给出正确协议，并说明为什么各个参与者最终能运行、槽位能被安全回收。

### 从程序可观察的值到缓存行权限

- [25 Coherence ≠ Consistency：两颗核为什么都以为自己赢了](03-memory-model/25.md)
- [26 写已经退休，谁还没看见？从 store buffer 到发布与获取](03-memory-model/26.md)
- [27 从 SWMR 到嗅探式 MSI、MESI：两个独立计数器为什么互相拖慢](03-memory-model/27.md)
- [28 目录一致性：少问了谁，多等了哪一跳](03-memory-model/28.md)

[实验 25：枚举读值和状态转移](labs/25.py) · [研读 25–28](references/25-28.md)

### GPU、DMA 与跨卡交接

- [29 GPU 上的发布协议：谁可以宣布这一页写完了？](03-memory-model/29.md)
- [30 异步搬运与双缓冲：一块共享内存何时可以改写？](03-memory-model/30.md)
- [31 跨卡门铃响了：哪一端可以读，哪一端可以重用？](03-memory-model/31.md)
- [32 等通知的人占满了机器，谁来送通知？](03-memory-model/32.md)

[实验 29：发布、复用与有界进展反例](labs/29.py) · [研读 29–32](references/29-32.md)

## 第五阶段 · 互连网络与交换芯片

**过关**：能从方向矩阵、物理拓扑和路由重建每条边的负载，解释为什么所有割都通过仍可能达不到吞吐，并给出可实现的端口、缓冲和流控方案。

### 链路、流量与路径

- [33 从 SerDes 的一个符号到最后一个有效字节](04-interconnection/33.md)
- [34 把超节点画成有向图：谁在注入，哪条边在搬字节](04-interconnection/34.md)
- [35 专家都很忙，为什么一根线更忙：逐面算下界](04-interconnection/35.md)
- [36 同一张网怎样选路：最忙的链路与最后到的包](04-interconnection/36.md)

[实验 33：包、方向割与路由分配](labs/33.py) · [研读 33–36](references/33-36.md)

### 一个包穿过交换机的过程

- [37 从输入寄存器到输出线：路由器内部流水](04-interconnection/37.md)
- [38 一格缓冲要走多远：信用、往返时延与多跳反压](04-interconnection/38.md)
- [39 明明有空输出，为何不发：队头阻塞、VOQ 与 iSLIP](04-interconnection/39.md)
- [40 等谁先松手：从通道依赖图到整机死锁](04-interconnection/40.md)

[实验 37：逐拍流控、匹配与循环等待](labs/37.py) · [研读 37–40](references/37-40.md)

### 从片内到机柜的拓扑选择

- [41 一颗交换芯片有多少口，能向作业承诺什么](04-interconnection/41.md)
- [42 五个邻居口怎么花：全互连、环面与 Dragonfly](04-interconnection/42.md)
- [43 从片上环、网格到两块裸片：一次读究竟走了几段](04-interconnection/43.md)
- [44 把 130 TB/s 拆回端口：NVLink、NVSwitch 与 UALink 的口径](04-interconnection/44.md)

[实验 41：端口、路径与多芯粒边界](labs/41.py) · [研读 41–44](references/41-44.md) · [伴读：TPU v4 物理设计与系统证据](case-studies/tpu-v4.md)

## 第六阶段 · 集合通信与软硬件协同

**过关**：能说明给定算法在哪个模型下最优，比较通用核、自治通信引擎和网内规约，并算出训练与推理并行组的实际字节与等待。

### 先问语义，再选算法

- [45 一次 AllReduce 到底必须搬多少数据](05-communication/45.md)
- [46 环、树与递归交换：端口应该为谁并行](05-communication/46.md)
- [47 把集合算法放回物理拓扑：分层、映射与多轨](05-communication/47.md)
- [48 让交换机复制和求和：省下的流量换来了什么状态](05-communication/48.md)

[实验 45：逐轮回放与网内状态](labs/45.py) · [研读 45–48](references/45-48.md)

### 端点设计、通算融合和 MoE

- [49 一行激活怎样到达另一张卡：数据路径、地址与发起权](05-communication/49.md)
- [50 给超节点的通信端点定规格：搬运、发令与进展](05-communication/50.md)
- [51 跨卡流水的真实节拍：AllGather 没结束，矩阵乘法能算什么](05-communication/51.md)
- [52 MoE 的两本账：一行数据跨几个域，最忙的专家算多少行](05-communication/52.md)

[实验 49：零拷贝、通信核、流水和专家副本](labs/49.py) · [研读 49–52](references/49-52.md)

### 训练时谁和谁通信

- [53 从 Transformer 算图切出张量并行域](05-communication/53.md)
- [54 数据并行的两本账：梯度何时到齐，显存何时最高](05-communication/54.md)
- [55 把模型排成流水线：一份激活要等多久](05-communication/55.md)
- [56 长序列放在哪里：从 SP、CP 到环形注意力与整机布线](05-communication/56.md)

[实验 53：分片正确性、梯度、流水与环形注意力](labs/53.py) · [研读 53–56](references/53-56.md)

## 第七阶段 · 从系统需求到整机评审

**过关**：提交一份在工作负载变化、成本和故障约束下仍可检验的 64 卡设计。要能解释哪项收益属于映射，哪项需要改变硬件，哪项证据还缺失。

### 从模型到在线服务

- [57 从一轮推理的形状算到乘法器和 HBM 的配比](06-scale-up/57.md)
- [58 KV 缓存有三笔账：存得下、读得完、分得出去](06-scale-up/58.md)
- [59 在线服务的时钟：动态批、排队和预填充解码分离](06-scale-up/59.md)
- [60 拆开 DeepSeek-V3，反推超节点该包住谁](06-scale-up/60.md)

[实验 57：精度、KV、在线批和 MoE](labs/57.py) · [研读 57–60](references/57-60.md) · [伴读：DeepSeek-V3 技术报告](case-studies/deepseek-v3.md)

### 面积、功耗、可靠性与验证

- [61 PPA：在同一块冷板下，算力和复用谁更值钱？](06-scale-up/61.md)
- [62 单片还是 Chiplet：从一张晶圆算到一个可交付端口](06-scale-up/62.md)
- [63 超节点 RAS：一张卡掉线，究竟丢了多少训练进度？](06-scale-up/63.md)
- [64 从带宽除法到周期模拟：一条预测值多少钱？](06-scale-up/64.md)

[实验 61：功耗、良率、恢复与模型精度](labs/61.py) · [研读 61–64](references/61-64.md)

### 毕业设计：一份 64 卡设计，四轮评审

- [65 冻结可复现的交通、语义和物理端口合同](06-scale-up/65.md)
- [66 用五笔资源账解释同一层的三个瓶颈](06-scale-up/66.md)
- [67 唯一通过的方案，为什么仍不值得直接流片？](06-scale-up/67.md)
- [68 把“应该加端口”变成一次可以否决的实验](06-scale-up/68.md)

[实验 65：预算穷举](labs/65.py) · [实验 68：分波与同步](labs/68.py) · [共用模型](labs/supernode.py) · [研读 65–68](references/65-68.md) · [交付模板](exercises/design-review.md)
