# H20 NVLink 模拟器：离线使用和复测

从仓库的 `learn-arch/` 目录运行。**行为模型只需 Python 3.10+ 标准库**。默认读取随附的 `nvlink/data/h20/profile.json`，模拟时不访问硬件，也不需要加载训练、测试记录。只有实际重新采集才会使用 GPU。

要看具体事务、有限队列、交叉开关和信用时序，先 `make -C nvlink cycle` 编译 CPU 引擎，再运行 `python3 -B -m nvlink cycle nvlink/examples/cycle-read.json`。这条路径还需要 C++17；显式选择 `return_model:"warp"` 时会加载本机的 SM 回程参数。见[逐拍模拟和波形导出](cycle/README.md)、[新硬件验收](cycle/VALIDATION.md)。普通 `simulate` 不会自动切换精度层次。

## 先重放一个真实的地址序列

```bash
python3 -B -m nvlink simulate nvlink/examples/indexed.json
```

这是 `replay` 第 3 号原始请求，文件中只有两组源地址索引、各自的五个页标签、方向和遍数。输出应为 GPU6 Tx 13 搬 4718592 B、GPU1 Tx 3 搬 10616832 B，同到 **GPU5 Rx 17**，预测 736.893 µs。原始测量的九次中位数为 736.736 µs。改动 `indices` 就能比较相同字节数的不同布局。

再试这三个入口：

```bash
python3 -B -m nvlink simulate nvlink/examples/ports.json
python3 -B -m nvlink simulate nvlink/examples/side.json --trace
python3 -B -m nvlink simulate nvlink/examples/alltoall.json
```

- `ports`：四路同一接收口，预测 1355.211 µs。把各流 `link` 改为 `[4,4,13,8]`，依次对应 GPU0 的 Rx `[0,1,4,5]`，同在 `4A`，预测约 343.4 µs。这里输入的是**每个发送 GPU 自己的物理 link 编号**。
- `side`：看 `flows` 中 `id=side` 的 `finish_us`。改最后一条的 `src` 从 5 到 4，预测从 181.80 变到 28.87 µs；整批近似不变。把旁流 `release_us` 设为 480，两种来源都约在 505.39 µs 完成。
- `alltoall`：按卡轮转的八卡 56 流，预测 661.469 µs。把 `schedule` 改为 `column`，相同字节预测约 2492.995 µs。若只关心总时间，可用下面的 Python 接口，不必看 56 项事件。

```python
from nvlink.model import load, simulate

p = load()
for schedule in ("rotate", "column", "shuffle", "unordered"):
    r = simulate(p, {"kind": "alltoall", "mode": "ce_push", "schedule": schedule, "bytes": 32 * 1024**2})
    print(schedule, round(r["us"], 2), round(r["goodput_gbps"], 2))
```

所有命令都支持 `--help`。`simulate` 的位置参数是 JSON 文件路径，写 `-` 则从标准输入读一个对象。时间为微秒，另标 `ns_per_op` 的量是纳秒；`gbps`、`goodput_gbps` 这里都指十进制 **GB/s**，不是 Gbit/s。`bytes` 一律为字节。卡号按本机 PCI 顺序 0–7，不是系统里任意进程的可见卡号。

## 自定义并发与前后依赖

```bash
python3 -B -m nvlink simulate - --trace <<'JSON'
{
  "kind": "bulk",
  "flows": [
    {"id":"a","src":0,"dst":7,"bytes":16777216},
    {"id":"b","src":1,"dst":7,"bytes":8388608,"release_us":12},
    {"id":"c","src":7,"dst":2,"bytes":8388608,"after":["a","b"],"mode":"sm_push"}
  ]
}
JSON
```

`kind` 缺省为 `bulk`。每条流必须有 `src、dst、bytes`，方向是**有用数据**的方向。`mode` 默认 `ce_push`，也可选 `ce_pull、sm_push、sm_pull`。前两种分别把 `cudaMemcpyPeerAsync` 排到源、目标设备的流；后两种由源、目标 SM 执行向量拷贝。校准以 16 B 对齐、16 B–256 MiB 为主；范围外给警告。没有同卡拷贝、PCIe 回退或跨节点网络。

- `id` 默认是从 0 开始的流序号，按字符串比较。`after` 是必须全部完成的流 ID 列表，`release_us` 是相对同一个起点的最早放行时刻。两者同时给出时取较晚者。任意跨卡 DAG 是模型扩展；真正测过的依赖是同一发起者流内有序、无全局轮间屏障。
- 硬件错峰计时从门控内的 `epoch` 算起，事件 `begin` 稍晚，两者的间隔没有直接量到。时钟修订 2 用空事件时长当上限，启动抵扣不超过 `min(gate_us, max(0, release_us − 最晚前驱完成时刻))`，无前驱时取 0。孤立流延后 1 µs 不再提前完成；被依赖完全遮住的延迟也不抵扣。校准集最小正延迟为 16 µs，更短的输入会标出外推。
- 顶层 `count` 默认为 1。2–256 仅用于单流重复提交，按整串启动、命令间隙和总数据量建模；不提供串内每次完成时刻。需要逐次依赖时应分成多条流。
- `timing:"events"` 默认含发令和启动。`"service"` 去掉启动、命令间隙，保留依赖、发起端并发限制和等效端口服务。**这不是测得的裸链路时间。**
- `arbitration:"ensemble"` 对同一发起端的可变次序做采样，默认 `--samples 25 --seed 4820`，样本数 1–1000。无歧义或按已观察到的特定顺序服务时只回放一次。`"listed"` 用输入顺序打破同刻就绪的竞争，不会自动产生 `after` 依赖。
- 可给单条流加 `tx_weights`，长度 18 的非负相对负载，至少一项为正。或者给 `page:{"anchors":[8,12,13,0,3],"offset_bytes":0}`，由对齐的单页完整块计算权重；两者互斥。都不给时假设均匀条带。`page` 决定的是流量分布，时间仍用大块拷贝的服务曲线。专门考察热点读时改用 `ports` 或 `indexed`。

输出 `us` 为按整批完成时间排序后居中的**一次完整回放**。`goodput_gbps` 用所有有效字节之和除以该时间，含主动等待。`ready_us、issue_us、data_us、finish_us` 分别为依赖满足且已放行、得到发令位置、有效服务开始、最后完成的模型时刻。`median_finish_us` 是同一流跨回放的中位数。`order_p10_us、order_p90_us` 只反映模型中改变发令顺序的敏感性，不覆盖时钟、驱动或系统抖动。

`warnings` 还会标明两种证据不足的情况：`ce_pull` 没有显式有序链的实测，同引擎相邻前驱的间隙用重复提交的间隔近似；CE 写与 SM 写共源的反压比例只由四路各 32 MiB 汇聚、一路 8 MiB 旁流且同时放行的对照定标，其他组合是外推。

`--trace` 给出每个非空服务区间及流速率，按 `GB/s × 1000 × µs` 积分可还原每流字节数。`traffic.tx_bytes` 和 `rx_bytes` 是 `[GPU][link]` 的载荷矩阵；`switch_bytes` 按交换芯片计入一次。`raw_tx_bytes、raw_rx_bytes` 是 **GPU 级**估计，用隔离的 `4×64 MiB` 计数比例外推，不能解释短包或精确反向报文。

### 八卡互发快捷入口

`kind:"alltoall"` 等价于生成 `bulk` 流和依赖。`gpus` 默认 `[0,1,2,3,4,5,6,7]`，可以给 2–8 个不重复的 GPU 号，顺序会影响轮转。`bytes` 是每个有向对的大小，不是每卡总和。`rotate` 按给定队列循环找下一个伙伴；`column` 按伙伴号从小到大；`shuffle` 每个发起者用种子独立打乱；前三种每个发起者一条链。`unordered` 同时提交独立流。`ce_pull` 在这个入口只支持 `unordered`。`sm_pull` 的发起者是读卡，故有序策略排序的是它要读的源，而不是写目标。要精确复现某一轮随机实验，用原记录的 `flows`，不要仅取一次新打乱。

## 地址与物理端口

```bash
python3 -B -m nvlink simulate nvlink/examples/address.json
python3 -B -m nvlink simulate - <<'JSON'
{"kind":"path","src":0,"dst":1,"link":0}
JSON
```

- `path`：给 `src、dst、link`，返回两端 GPU 的 PCI BDF、本地 link 号、NVSwitch PCI BDF 和交换芯片入、出端口。此例为 `GPU0 Tx0 → 4A:47→58 → GPU1 Rx4`。预测单播的数据方向。
- `address`：给 `src、dst、mode、anchors、offset_bytes` 和可选 `bytes`（默认 256）。只接受 256 B 的整数倍、整段落在一个对齐 2 MiB 区间内。标签是该页偏移 0、1024、2048、4096、16384 B 的请求端 link 号。`sm_pull` 用输入页；其他三种用输出页。返回一遍的两端 18 项字节直方图和选用的规则。**示例的标签不能给新分配复用**。[位公式与标注方法](addressing.md)。
- `ports`：`flows` 的每项恰为 `src、dst、link、bytes`，表示一条单口远读路径。一次共同放行，每个读取者一个交错网格。算每个双向口 `max(T,R)+ρ×min(T,R)` 的服务时间，报告限制端口。测过的范围为 1–7 路近饱和有向路径，不是任意规模下无限可叠加的端口。
- `indexed`：顶层 `passes` 取 1–4096；每条流 `src、dst、anchors、indices`。`src` 是被读显存，`dst` 是读卡，`indices` 是一个页内的 256 B 块号列表，范围 0–8191，重复项重复计费。先还原双端流量，再取端口时间和聚合端点时间的较大者，加一次启动。时间假设不同来源按轮交错，没有逐指令排队模型。测量器每次支持最多 4096 个索引，模拟器不执行 GPU 操作。
- `gather`：仅重放发现页 GPU1→0 的那套向量读核。给 `indices、passes`。在 288 个索引、512 遍的固定形状下，按 `effective_links = 总字节 / 最忙口字节` 在单口与满铺的每口效率之间插值，输出 `link_efficiency`。其他形状保留原有的端口和端点双下界并标记外推。这个核和 `indexed` 的指针表、启动方式不同。

## 事务和原语

每次模拟一种原语，不能把下列 kernel 当成 `bulk` 中可以任意混排的独立链路事件。示例可逐行选一个作为 JSON 输入。

```json
{"kind":"warp","op":"load","actor":0,"peer":1,"lanes":32,"rows":32768,"stride_bytes":1152,"pitch_words":9,"iterations":4}
```

`op` 为 `load、store、atomic`，每个活动 lane 一个 32 位字。`actor` 发指令，`peer` 持有数据。`lanes` 为从 0 起连续活动的线程数，`rows` 为每遍 warp 访问数，`stride_bytes` 为相邻行首距离，`pitch_words` 为 lane 间距。缺省 `offset_bytes=0、blocks=312、ilp=4、iterations=1`，ILP 支持 1、4、8。输出为一次 launch 的时间、发起侧 Data 及 Raw 双向计数。其他卡对按 GPU0 访问 GPU1 外推。[掩码与窗口的推导](transactions.md)。

```json
{"kind":"chase_hot","src":4,"dst":7,"steps":8192}
```

依赖链的 `src` 是发指令的 GPU，不是读响应的数据源。`chase_hot` 为 128 KiB，`chase_large` 为 256 MiB，`atomic_add_system` 是旧值决定下次加数的单字链，`pingpong_rtt` 为跨卡两端门铃往返。可给本地对照（RTT 除外）。`steps` 是去掉预热后的步数，线性外推只适用于稳态。

```json
{"kind":"ld_reduce_add","src":0,"group":8,"bytes":67108864}
```

`multicast_store` 或 `ld_reduce_add`，单一发起者 GPU0，组为从 GPU0 开始的 2、4、8 张，4 KiB–64 MiB，16 B 对齐。计时为一个向量化内核，不含建立组。返回的 `data_tx_bytes、data_rx_bytes` 是组内所有 GPU 的 Data 期望总量。[依赖链、门铃与 NVLS](primitives.md)。

```json
{"kind":"tma_pull","src":1,"dst":0,"bytes":11534336,"tile":16384}
```

`tma_push` 或 `tma_pull`，`tile` 是 4096、16384 或 32768 B，1–128 MiB、16 B 对齐。实测 0↔1 和 0↔4，其余卡对标注外推。使用一维 `cp.async.bulk`、每个 CTA 一个共享内存槽。

```json
{"kind":"hotspot","op":"atom","initiators":4,"dst":7,"layout":"line32"}
```

总操作固定为 `256 blocks × 256 threads × 112 = 7340032` 次加，多个源均分；`atom` 取回旧值，`red` 不取。`initiators` 表示从 0 起的源卡数，目标为 7，另有单源到 1 的对照。1、2、7 源用于拟合，4 源单独验收；3、5、6 仅为按每源工作量的连续插值，未测，固定总量也不能被它们全部整除。布局：

- `hot`：一个字；`sector8`：连续八字。
- `line32、lines32`：32 字，分别间隔 4、128 B。`warp_line32、warp_lines32` 把选字改为同一个 warp 内所有 lane 选同一字。
- `dense、sparse`：65536 个字，间距 4、128 B。预测的是所有发起者中最晚的完成时长和十亿次加/秒，不是链路包速率。

## 拟合、验收、查一条失败记录

```bash
python3 -B -S -m unittest discover -s nvlink -t .
python3 -B -S -m nvlink fit --output nvlink/runs/check/profile.json
python3 -B -S -m nvlink validate --profile nvlink/runs/check/profile.json --out nvlink/runs/check/validation
```

`fit` 默认用 `nvlink/data/h20`，默认写该目录下的 `profile.json`；若已有不同内容会拒绝覆盖。`validate` 不拟合，核对证据摘要和上机前固化的预测摘要。默认同时检查 `test、stress`，可用 `--stage test` 或 `--stage stress` 单独检查。有 `replay` 和 `repeat` 时附加相应报告。`--out` 写入指定目录，能覆盖其中同名的**生成报告**；不提供则直接输出 JSON。`simulate --profile PATH` 切换模型。

新采集在 `forecast.clock_revision` 中记录时钟版本。历史清单没有这个字段，验收时按修订 1 核对摘要，`cases.csv` 和 `flows.csv` 保留当时的预测；`report.json` 中的 `retrospective_clock` 单列修订 2 的事后回放。日常 `simulate` 始终用修订 2。

`validation/cases.csv` 的 `seq` 与对应 `.jsonl.gz` 中的 `seq` 相同。`flows.csv` 的标签再加一个流 ID。例：把误差较大的第 558 号请求送回模型，只传可在运行前知道的信息：

```python
from nvlink.model import load, request, simulate
from nvlink.records import DATA, rows, time_us, trial_times

c = next(x for x in rows(DATA, "test") if x["seq"] == 558)
r = simulate(load(), request(c), trace=True)
print(time_us(c), r["us"])
print(c["flows"][24], trial_times(c)[24], r["flows"][24])
```

## 仅在独占的八卡 H20 节点重新采集

这一步会实际占用全部 GPU 并制造持续 P2P 流量。**不要在有训练、推理或他人任务的机器上跑**。本机采集使用驱动 580.82.07、CUDA Toolkit 12.4、SM90、Python 3.10、`nvidia-ml-py` 13.615.71。默认编译器路径为 `/usr/local/cuda-12.4/bin/nvcc`，可通过 `make` 的 `NVCC=...` 指定同等能力的工具链。主流量进程每卡有两块 256 MiB 缓冲区，另有上下文和辅助分配。要求八卡都可见、未设置 `CUDA_VISIBLE_DEVICES`、`CUDA_LAUNCH_BLOCKING` 不为 1。

```bash
make -C nvlink -j3
python3 -B -m nvlink.capture nvlink/runs/smoke --stage quick --trials 3
```

`quick` 只检查核心 P2P、读写原子、依赖链和组播路径，不能用来拟合。完整采集另用全新目录，按顺序运行，不能并发；先采 `switches` 再采 `collision`。`test、stress` 在启动 GPU 前固定流量和预测摘要。`replay` 的地址事先未知，先测八个新页各五个标签，再固定预测，之后才跑定时流量。

```bash
set -e
d=nvlink/runs/fresh
for stage in train schedule pressure aux micro routes stripe switches async_copy hotspot collision address; do
  python3 -B -m nvlink.capture "$d" --stage "$stage"
done
python3 -B -m nvlink fit --data "$d"
for stage in test stress replay; do
  python3 -B -m nvlink.capture "$d" --stage "$stage"
done
for stage in test stress aux; do
  python3 -B -m nvlink.capture "$d/repeat" --stage "$stage" --profile "$d/profile.json" --seed 12091
done
python3 -B -m nvlink validate --data "$d" --out "$d/validation"
```

采集检查温度、空闲显存、是否出现其他计算进程、链路状态和错误计数。轮询不提供独占锁；遇到占用会报错，不结束别人的进程。计数器只读，按字段拆成不超过 18 项查询。早期一次较大的批查询在本机出现进程异常，异常轮没有进入资料；保留分批方式。

每个阶段先写到输出目录下的私有临时目录。全部输出关闭、设备数据校验、空闲 Data 与错误增量检查通过后，才用同文件系统硬链接发布文件，最后发布 `阶段名-run.json`。常规异常会回滚本次已发布的链接，修复原因后可在原目录重试该阶段；已完成的阶段不会被覆盖。若进程被强制终止或原目录已有同名残片而无成功清单，不要混用，改用新目录。无组播、缺字段、部分 P2P 或不符合本机布局时，不能把缺失值当零来拟合这份完整模型。
