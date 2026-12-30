# 第八代 TPU 案例｜依据、研读范围与推论边界

核对日：2026-12-30。对应 `case-studies/tpu-v4.md`，保留原路径。教材题目：《架构决策示范｜TPU 8t、8i、8tx 与 8i Max：下一枚词元在等谁？》。

## 4 月的两种芯片与互连

Google Cloud，Diwakar Gupta、Sabastian Mugazambi，[Inside the eighth-generation TPU: An architecture deep dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)，2026-04-22。研读已抓取的网页正文、图注、对照表和代际宣传口径，重点是 TPU 8t、TPU 8i、Boardfly vs. torus math、At a glance。未把图注当成完整端口图，也未假定可重放厂商试验。

- **“先画出这一轮必须等完的事”**：8t 的 SparseCore 处理嵌入散读并分担数据相关的全收集等操作；8i 有两个 TC、一个位于 chiplet die 的 CAE。替换四个 SC 的比较对象是 Ironwood，不是说公开了 8t 的 SC 数量，也不是 CAE 与 SC 的等价吞吐换算。片内集合延迟改善的倍数只作用于指定环节。
- **“从 1024 片反推接线”**：8t 的单 superpod 9600 片、3D torus 与外层 Virgo/DCN 分层；8i 的图 5 图注及正文区分每板 4 片、每组 8 板、36 组、最多连接 1152 片和最多 1024 活跃片。图 6 图注及直径小节给出 1024 片口径下普通 8×8×16 环面 16 跳对 Boardfly 7 跳。3＋1＋3 是在组间直达且两侧组内各至多三跳条件下的教学路径，不是抓包或布线实录。
- **端口约束**：同一页还写每板 12 个外连、8 个用于组内、4 个去 OCS。若每个外连只能同时直达一个别组，则每组 8×4＝32 个出口，不能直接解释 36 组每组同时直连其余 35 组。不能凭 1024÷32＝32 就指定活跃组布局。正文只用公布的层次、活跃上限和直径，不据此恢复全部连接矩阵、备用策略、拥塞路径或对分带宽。
- **“从前文长度反推内存”**：按对照表原单位，8t / 8i 每片片内 SRAM（Vmem）为 128 / 384 MB，HBM 为 216 / 288 GB、6528 / 8601 GB/s。算例用十进制，不与 v4 的 GiB 混用。物理总量不是用户可分配量，更不意味着可跨片等速访问。表中 3 倍是 8i 与 8t 的 Vmem 数值比；文中另有相对上一代的口径，不把两个基线混同。

Google Cloud，Amin Vahdat 等，[What’s next in Google AI infrastructure: Scaling for the agentic era](https://cloud.google.com/blog/products/compute/ai-infrastructure-at-next26)，2026-04-22。核读第八代系统发布段：8t 的 9600 片和约 2 PB（9600×216 GB＝2.0736 PB，合计量级吻合）；8i 的 384 MB、288 GB 和片内延迟改善 **up to** 5 倍。落在开篇和 CAE 的条件算例。发布中的最高收益、通信密集负载延迟改善及相对 Ironwood 的性价比，均不作同一请求的实测加速比，也不相乘。

## 11 月的系统变体与年末状态

Google，Amin Vahdat，[Our newest TPUs: 8tx and 8i Max, built for the agentic era](https://blog.google/innovation-and-ai/infrastructure-and-cloud/global-network/tpu-8i-max-and-8tx/)，2026-11-09。核读正文 Building the computer around the chip、Specializing for secure, high-context AI、TPU 8tx、TPU 8i Max 和后续软件发布段，未用页首自动摘要代替正文。

- **8tx**：同 8t 计算硅片、第五代 AMD EPYC 主机、Boardfly；面向机密推理、私有微调等。与 4 月的 Axion 主机基线合读，落在“从 1024 片反推接线”末及最终评审。宣称相对 8t 的最高延迟改善、近零额外开销，不等于固定主机和保护路径后的单因素对照；没有据此写入 8i 的 Pod 规模、CAE 数、端口配置或安全认证结论。
- **8i Max**：两颗 8i 同封装，计算能力、SRAM、HBM 带宽相对 8i 翻倍，另有机柜密度目标。落在“双颗”算例及最终评审。768 MB、约 17.2 TB/s 来自 2×384 MB、2×8601 GB/s 的标称合计，未假定跨裸片一致性、远端访问成本、单流可用带宽或容量翻倍。

Google Cloud，[What’s new in AI infrastructure and orchestration in December](https://cloud.google.com/blog/topics/ai-infrastructure/whats-new-in-ai-infrastructure-this-month)，页面日期 2026-12-21。核读 November 2026 → Product, technology, and tools updates → New TPUs 及相邻基准条目。该段确认双裸片封装，写有 “384 GB HBM at 17.2 TB/s”，同一句还带有 “per rack”。11 月首发文未给等同口径的可分配容量表，因此不将该短句硬定为每裸片、每封装或整柜可分配容量，不把 384 **GB HBM** 与 8i 的 384 **MB SRAM** 混用。邻近的 Ironwood 训练基准也不是第八代实测。

Google Cloud，[Tensor Processing Units (TPUs)](https://cloud.google.com/tpu)，核读 TPU versions。核对日所见 8t、8i、8tx、8i Max 均为 “Coming soon”，Ironwood 另列 “Generally available”。用于开篇的状态限定；只说明该页公开列示，不排除内部部署或限定预览。11 月文中 Cloud Pathways、GKE dynamic slicing 的一般可用状态不能移给硬件。

## 历史对照的范围

N. P. Jouppi 等，[TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings](https://arxiv.org/pdf/2304.01433)，2023。沿用原课定量章节，回查论文公开文本的摘要、表 1 说明、第 2 节及图 4–6、第 3.5–3.6 节和图 8–9、第 4 节与表 3、功耗表相关行、第 7.2–7.5 节、运行碳排估算及结论。重点核查的是配置、对照对象与指标，未重新数字化图中各柱、复现内部仿真或重新取得生产轨迹。

- 从“历史案例开始”至“历史案例到此结束”保留查表语义、SC 并发、端点与切口、光口守恒、调度可用性、交叉对照和跨平台核算。v4 自 2020 年部署；2022 年 10 月的资源占比、2023 年的回顾不得移作当代负载分布。
- 128 片 DLRM0 的 5–7 倍是对主机内存或外部参数服务器路径；扭转环面 1.63 / 1.31 倍是特定形状、4 KiB DMA、大总量稳态全互连吞吐。采用文中明确数值，不把读图近似当额外数据点。模型切分与拓扑联合搜索、PaLM 长期平均、跨平台功耗各有不同分母。混合 ICI/IB 和碳排情景属于投影。

## 教学推导与验收

500 轮、片内时间分解、假设的逐跳与排队时间、32 层 8 组键值的缓存模型、百万词元重读、7∶1 分工、12 毫秒门限、专家热点翻转题均为课程构造。历史区内的孤岛、在途数、切口几何和四配置交互差也不是厂商实测。12 毫秒题按 131.072 GB、9 毫秒读窗口求最低有效带宽，再与双颗合计标称值相比；只否决违反必要条件的方案，不从均值或单轮理想时间推断尾分位达标。

最终评审分别要求训练同质量交付、解码分阶段等待、保护条件等价、同封装与分开部署的对照。原始材料不是四系统同负载、同软件、同成本、同服务目标的横评；不据此给出速度排名、采购价或上线保证。
