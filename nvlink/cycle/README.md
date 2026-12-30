# 逐拍运行一台候选 NVLink / NVSwitch：究竟是哪一拍卡住了？

这是一台可以改结构、跑事务、逐拍看状态的**单播互连模拟器**。接线和地址选路来自这台 8×H20 的实测；包格式、信用返回、仲裁和内部流水是明确写出的候选设计。它能精确回答“这份设计在第几拍做了什么”，不能把这个拍号当成 NVIDIA 芯片的内部采样。

旧的[行为模型](../README.md)保留。估整批拷贝、快速比较几百种顺序时用它；要解释队列、查丢失的发令机会、改变硬件资源时用这里的逐拍引擎。两者**不是**把同一条耗时曲线换成两种时间单位。逐拍引擎不调用原有的带宽公平分配器。吞吐由能发出去、过得了交换机、被远端接纳、最终能回配的事务数决定。

**先看轨迹，再看源码。** [六节研读课](../guide/README.md)从真卡事务开始；[标签与信用](../guide/05-tags-credits.md)逐行读三个请求的乱序回配和上、下行停顿；[交换与仲裁](../guide/06-switch.md)对照第 261 拍的一轮、两轮匹配。五份 CSV 都可在 GitHub 直接查看。

## 先跑一条读

从 `learn-arch/` 执行。离线只需 Python 3.10+、Make 和支持 C++17 的编译器，不需要 CUDA、NVML 或第三方 Python 库。

```bash
make -C nvlink cycle
python3 -B -S -m nvlink cycle nvlink/examples/cycle-read.json
python3 -B -S -m nvlink cycle nvlink/examples/cycle-read.json \
  --events nvlink/runs/read.csv --vcd nvlink/runs/read.vcd
```

两个输出路径要是新文件。CSV 能逐行看请求、响应、仲裁、阻塞和信用。VCD 可用 GTKWave 等波形查看器打开。也可以用 `--full` 看完整 JSON；`python3 -B -m nvlink simulate nvlink/examples/cycle-read.json --trace` 走同一台引擎。

本例是 GPU0 读 GPU1 的 128 B。`src=1,dst=0` 表示**数据**方向。`link=4` 是显存卡 GPU1 的发送口；反向读请求从 GPU0 的口 0 出发，经 NVSwitch `4A` 的 47→58 号口到 GPU1 的口 4。返回数据走相反方向。匹配数据端口有硬件证据；控制请求走逆向同列是模型假设。

按随附的参数，得到 **1 个逻辑事务、2 个包、每跳合计 10 个 flit、第 1204 拍完成、第 1218 拍排空**。

### 亲手推一遍

一个 flit 是此模型里一次能发送和扣信用的单位，默认 16 B。一个读请求占 1 个 flit。响应有 16 B 候选头和 128 B 数据，共 9 个 flit。链路可以流水传输：一个 flit 过一段要 12 拍，但空闲时每拍都能再发一个。不能把这两个时间相乘。

1. 第 0 拍，GPU0 拿到事务标签，登记返回去向；第 1 拍发请求，扣一个上行信用。
2. 第 13 拍，请求到交换机输入 VC。第 14 拍路由就绪，取得下游 VC。第 15 拍交换匹配成功，取走输入 flit、预留下游缓冲位置，并发回上行信用。第 16 拍进交叉开关。第 17 拍到交换机输出，发往 GPU1，扣下行信用。
3. 第 29 拍到 GPU1，第 30 拍接纳请求。上行信用第 31 拍回到 GPU0，下行信用第 46 拍回到交换机。**此时读还远未完成，两个信用却都归还了。** 它们表示缓冲空位，不等于事务号，更不是程序已看到数据。
4. 第 1164 拍，目标端等效服务结束，生成回复。第 1165–1173 拍逐个发出 9 个响应 flit。头 flit 在第 1179 拍获交换授权，第 1181 拍出交换机，第 1193 拍抵达 GPU0。后续 flit 沿已分配 VC 通过。
5. 第 1202 拍，GPU0 消费尾 flit；第 1204 拍，所有片段回配成功，标签可复用。最后一个下行信用到第 1218 拍才回来。`cycles` 给最后完成的时刻，`drain_cycle` 给内部状态排空的时刻。起点为第 0 拍。

无竞争时，头部走一程的拍数为 `1 + 12 + 1 + 1 + 1 + 1 + 12 + 1 = 30`，依次为注入、上行、路由、VC 分配、交换授权、穿越、下行、接收。整次读为 `30 + 1134 + 30 + 8 + 2 = 1204`。其中 8 是头后面的 8 个 flit，2 是回配。实际执行时每个阶段都可能等。

### 这 1134 拍是不是 HBM 的延迟？

不是。先固定一个候选包化方式，再用两条已测事实定尺度：

- 单路饱和读约 20.9862 GB/s。规定 128 B 响应占 9 个槽，则一个等效拍是 `128/(9×20.9862) ≈ 0.677694 ns`。这不是测得的 NVSwitch、SM 或 PHY 频率。若把一个 flit 改成 8 B，不会自动重定时以维持旧带宽。
- 旧探针的普通发起者热环一次读 4 B，约 811.625 ns。按 32 B 数据扇区加 16 B 头，响应 3 个 flit。以热环换算的拍数扣掉往返头部、响应尾和回配，剩 `round(811.625/0.677694) − 60 − 2 − 2 = 1134`。这个数包含未分开的发起、端点、内存、依赖指令和测量开销。128 B 读比这个 4 B 控制多 6 个尾 flit。

现在做一个反例：

```bash
python3 -B -m nvlink cycle - --set crossbar_cycles=3 --events nvlink/runs/moved.csv <<'JSON'
{"kind":"cycle","flows":[{"id":"demand","op":"read","src":1,"dst":0,"link":4,"bytes":128,"service_cycles":1130}]}
JSON
```

交叉开关每次多 2 拍，往返共多 4 拍；端点少 4 拍。`memory_begin` 从 30 变成 32，`memory_done` 从 1164 变成 1162，但读依旧第 **1204** 拍完成。两条不同的内部轨迹给出相同的外部结果。只拿一条 RTT，无论计时分辨率多高，都不能解出这两段各耗几拍。

## 五个可以改动的实验

### 1. 在途事务数和链路信用不是一回事

```bash
python3 -B -m nvlink cycle nvlink/examples/cycle-window.json --sweep tags=32,64,128,192,256,512,4096
python3 -B -m nvlink cycle nvlink/examples/cycle-credits.json \
  --events nvlink/runs/credit.csv --vcd nvlink/runs/credit.vcd
```

第一条是 312 个独立 warp，各走 144 次依赖读。每个 warp 必须等自己的整笔回复，其他 warp 可以继续。`tags` 是一个发起 GPU 所有流共用的逻辑事务表。标签用完，连下一笔事务都不能登记。每个流还可以用 `window` 单独限流。

第二条把交换机输入和 GPU 接收缓冲分别缩为每 VC 4、2 个 flit，观察回程。`no_up_credit` 表示 GPU 无法往交换机发；`no_down_credit` 表示交换机无法往 GPU 发。`output_full` 表示交换机已经找到了目标，但没有可预留的位置。三个现象发生在不同层，不宜把它们合并成一个“链路空闲”指标。

### 2. 共用一个发起口，不同目的地也会受影响

```bash
python3 -B -m nvlink cycle nvlink/examples/cycle-backpressure.json --sweep preset=h20,fifo,voq,long_credit
python3 -B -m nvlink cycle nvlink/examples/cycle-backpressure.json --sweep arbiter=rr,oldest,islip
```

四路各写 128 KiB 给 GPU7，同时从 GPU0 同一发送口写 32 KiB 给 GPU6。比较 `finish_cycles.side` 和整批 `cycles`。本例 `h20` 与 `voq` 整批都是 38059 拍，旁流却分别在 15640、6690 拍完成。VOQ 是按目的地分队；这里把 4 个 VC 的容量重新切成 16 份，总输入、输出和接收槽数不变。它并非总能加速：单一路径若只能用一个小分队，可见信用反而减少。

### 3. 让一个候选架构失去进展

```bash
python3 -B -m nvlink cycle nvlink/examples/cycle-progress.json
python3 -B -m nvlink cycle nvlink/examples/cycle-progress.json --set vcs=1 --set vc_mode=shared
```

第二条**预期报错** `no forward progress`。两个方向同时读，每处仅有一个槽。请求堵住接收队列，服务槽在等回复注入，回复又排在新的请求后面。拆分请求与回复后，原示例 30 个事务可在 2877 拍内完成。这个极小反例用于验证状态机和进展检查，不是 H20 存在同样问题的证据。

### 4. 加入前驱、分包、原子热点和具体 SM

```bash
python3 -B -m nvlink cycle nvlink/examples/cycle-handoff.json --full
```

`send` 每个事务 256 B，拆成两个 128 B 包，必须收齐两份确认。`signal` 等到 `send` 全部回配，然后与 `competitor` 竞争目标 GPU 的同一个模型字。`consume` 再发两条分别指定 SM0、SM6 的读链。`after` 是明确的完成依赖，**不是** CUDA 内存模型证明；模拟器不执行用户内核、真实读写数据或隐式插入 fence。

### 5. 把原先的输入送进逐拍引擎

```bash
python3 -B -m nvlink cycle nvlink/examples/ports.json
python3 -B -m nvlink cycle nvlink/examples/indexed.json
python3 -B -m nvlink cycle nvlink/examples/side.json
python3 -B -m nvlink cycle - <<'JSON'
{"kind":"alltoall","mode":"ce_push","bytes":163840,"schedule":"rotate"}
JSON
```

`cycle` 子命令自动包装原来的 `ports、indexed、bulk、alltoall` 请求。Python 可用 `nvlink.model.simulate(p, {"kind":"cycle","workload":原请求})`。这是逐笔展开，不是查询一级模型的结果。原来 56 路每路 32 MiB 的案例会产生上亿个 flit；先用小尺寸看状态。没有人为按比例缩小传输或采样跳拍。

## 时钟内的实现顺序

主循环在 [engine.cpp](engine.cpp)，状态在 [network.hpp](network.hpp)，参数及地址编译在 [configuration.py](configuration.py)。所有连接按实测 GPU 本地编号映射到 18 个规范列。同一列允许在该列所连的 GPU 之间交叉；四颗芯片各有独立匹配预算，默认不再附加整芯片吞吐上限。不同列不动态换路。

每一个整数拍依次：

1. 推进固定深度的延迟流水。到期的上行、下行 flit 抵达，信用回到发送者，目标服务及事务回配到期。延迟轮只保存尚未抵达的对象，**主时钟仍逐拍推进**。
2. 让已完成的目标服务尝试注入回复，失败则继续占服务槽。各 GPU 接收端消费就绪 flit；请求尾只有拿到服务槽、接纳带宽、bank 和可选原子资源才可离队。
3. 按 GPU 分别轮转尝试发起事务，检查依赖、放行时间、引擎准入、流窗口、可用标签、链依赖及注入描述符容量。若一笔需分多包，先为同一注入 VC 预留所有描述符。
4. 每个物理端口的上行、下行各自选择可发 VC。每次只发一个 flit，扣占用方向的一个信用。控制请求和回复同样占线，正反方向不共用一个总吞吐计数。
5. 交换机输入头部完成路由计算，竞争下游 VC。获得者持有该 VC 到尾 flit 获交换授权。体 flit 不重复申请；中途缺信用时不会把另一个包插入同一 VC。不同 VC 可以交织。
6. 就绪的输入请求输出，输出给候选授权，输入至多接受一个。`islip` 在同拍对剩余端口再次匹配，只更新首轮成功的轮转指针。`oldest` 在各级优先选较早生成的包；`rr` 为一轮轮转。任一拍每个物理输入、输出至多传一个 flit。授权时直接预留下游缓冲，输入信用开始返程，之后经过授权延迟和交叉开关流水，抵达时不会溢出。
7. 记录拍末状态。`--check` 在两跳的每个 VC 上核验 `可用信用 + 前向飞行 + 接收队列占用 + 返途信用 = 初始容量`，检查包内顺序及未归还标签数。结束时即使没开 `--check` 也需排空并核对事务、包、flit、载荷与授权数。

## 输入字段与硬件旋钮

直接输入 `kind:"cycle"`，在 `flows` 和 `workload` 中二选一。`config` 覆盖 `preset` 中的字段。默认 `max_cycles=10000000`，超过即失败，不会返回伪完成时间。所有拍数都是候选时钟；`release_us` 例外。

**单条流：**

- `src、dst` 为数据方向，`link` 是 src 的本地口。`op` 取 `read`（默认）、`write`（等显式 ACK）、`posted`（目标服务完成即终点，不造 ACK）、`atomic`（32 位加，返回旧值）。单播只支持不同 GPU。`atomic_word` 相同表示在同一个目标 GPU 上竞争同一个字；不提供时只看共享的服务和 bank。
- 也可给 `mode` 替代 `op`。`sm_pull` 当成读，`sm_push、ce_push、ce_pull` 当成写，依据本机的地址方向和 CE 串行化观测。`mode` 受 `ce_slots、sm_slots` 限制；直接 `op` 从事务接口开始。嵌套旧拷贝请求时，`events` 用测过的启动项扣除参考往返，`service` 仅去掉命令启动，不省略任何物理阶段。`count` 只能为 1，重复流用 `after` 显式表达。
- `bytes` 是 4 B 整数倍。`txn_bytes` 是一个事务号跟踪的上限，默认读写 128、CE 256、原子 4；须整除 256。`packet_bytes` 是一个片段的载荷上限，须整除 `txn_bytes`。末笔、末包可短，读向上对齐至 32 B，写的 4、8、16 B 紧凑段按 16 B Data，其他按 32 B 倍数。候选掩码费和原子操作码另计。不接受任意 warp 掩码。
- `id、after、release_cycle` 指定身份、依赖及最早周期；可用 `release_us` 代替拍号，向上取整。`startup_cycles` 是获得准入后的准备期；`issue_gap` 是同流两笔间的最少拍数，0 允许同拍发多笔。每 `burst` 笔后空 `pause_cycles` 拍。`window` 为本流未完成上限，不能突破共享 `tags`。
- 闭环用 `chains、steps` 代替 `bytes`，每条链同一时刻最多有一个未完成事务，所有分包都返回后经过 `think_cycles` 才能发下一步。`return_extra` 是轮流分给各链的额外回配延迟列表。`service_cycles` 可显式替代由热环或 `memory:"large"` 推算的等效服务。
- 专门模拟 `window.cu` 的读链时，可选 `return_model:"warp"`，支持 128/256 B、128 B 分包。加载独立校准的两类有效延迟；默认交替分组，不知道真实放置。可传 `sm_ids`，每链一个本机已观测编号，使用后验分类，不是 CUDA 放置控制。只支持随附 H20 参数。见[验收](VALIDATION.md)。
- 选路可给 `link`、`tx_links` 周期序列、或实测 `anchors` 加 `indices`（页内 256 B 块号）。普通流每 256 B 取一项；索引流由 `passes` 决定遍数；闭环第 w 条链第 j 步取第 `(w+j) mod 序列长度` 项。五点页标签也能配 `offset_bytes` 用于页内连续整块。原子不套用未验证的地址规则。未给选路时按源端 18 个口均摊轮转，输出标注 `synthetic-uniform`，不是物理地址预测。

**硬件结构与时序：**

- `flit_bytes=16`、`header_bytes=16`、`request_bytes=16`、`ack_bytes=16`。有载荷包分片独立向上取整至整 flit。`link_period=1` 控制串行化间隔，`link_delay=12` 控制一段传播流水，`credit_delay=16` 控制从空出槽位到上游可重用的总拍数。返信用走独立控制流水，不假装知道真实编码。
- `vcs=4`，`vc_mode=split` 给请求与回复各一半；`shared` 允许共用；`voq` 需要 16 个 VC，注入端按网络类别和目标卡分队。每 VC `inject_packets=192` 以描述符计，`ingress_flits=48、output_flits=12、receiver_flits=48` 以 flit 计。`output_flits` 包含已授权、仍在穿越的预留位置。
- `route_cycles、alloc_cycles、arb_cycles、crossbar_cycles、injection_cycles、receive_cycles` 默认各 1，`retire_cycles=2`。`arbiter=islip`、`iterations=3`。`switch_grants=0` 表示除输入输出互斥外不加芯片级限制；正值为每颗芯片每拍授权上限。
- `tags=4096` 每发起 GPU 共用；`issue_width=4` 每拍最多发起四笔；`ce_slots=1、sm_slots=2` 为等效的并发命令槽，不是物理引擎个数。`service_slots=8192、service_width=4` 分别限制目标端在途片段及每拍接纳数。`rx_period=1` 为每端口接收间隔。`service_banks=32、bank_gap=0、atomic_gap=4`，默认不限制普通 bank 重用，给定热点字才串行化原子。bank 取逻辑 128 B 行号模 bank 数，不是 HBM 地址解码。
- `target_arbiter=local_rr` 在每张 GPU 上从上一次成功接纳的请求口后轮转；`sweep` 是最初候选的全局端口扫描。预设 `initial` 保留该方案；`h20` 取本地轮转；`tight`、`long_credit`、`fifo`、`voq` 用于控制变量。`tick_ns` 仅改拍到时间的换算；不自动校准其他字段。

**读输出：** `flits` 是每跳通过的模型 flit 总数，含两方向的控制和数据，不能与 NVML Raw 直接等同。`ports[].sent_by_kind` 按类型数发端 flit；`tx_data_bytes、rx_data_bytes` 不含模型包头。`*_stalls` 是相应端口阻塞拍数，`*_denials` 是候选 VC 被拒的机会数，可同拍累加；跨端口求和可超过墙钟。`flows[].p95_cycles` 是本次仿真中各事务从分配标签到回配的延迟分位数，不是预测误差。`trace.gpu、link、start、cycles、limit` 指定波形观察口、起拍、跨度和事件上限，CSV 仍记该窗口内全网事件。默认前 2048 拍、最多 12000 个事件；截断时拒绝导出不完整波形。

**现在还没有的机制**：真实 PHY 编解码、差错重传、未公开的包压缩和确认合并、动态换路、跨异步时钟域细节、完整 SM/L2/HBM 数据通路、NCCL 内核排程、NVLS 复制规约树。原来的 TMA、NVLS 和 warp 形状分析仍走各自的经验模型，不会在后台冒充周期仿真。
