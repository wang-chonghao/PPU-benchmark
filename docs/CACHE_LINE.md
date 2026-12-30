# PPU 1.5 缓存行实验

前一轮 [读填充实验](CACHE_PROBE.md) 已经观察到 64 B 的冷读填充边界。本实验把 64 B 固定为一个 Sector，分别探测缓存槽位的分配粒度和相邻 Sector 是否共享替换状态。两个实验都不能直接读出物理 Tag 宽度，也不测最大请求合并宽度。

## 交给内网 Agent

在单卡 PPU 1.5 上使用既有的 SDK 2.2.2-eda543 环境，Python 3.9+、Bash、hgcc、hgobjdump、ppu-smi，复核需要 acu。建议装 g++ 运行 CPU 地址链测试。保持设备空闲、记录设备和实际频率，优先沿用 1300 MHz 锁频设置。程序不会改频率、联网或上传数据。默认最大单次主机数组约 640 MiB，另需设备端该数组和 256 MiB 清理缓冲区。

在仓库根目录设置好目标卡后执行以下命令。使用同一个输出目录重跑会跳过已完成点。更换源码、设备、环境或实验参数请使用新目录。

```bash
set -eu
out=results-cache-line
bash cache_line_board.sh "$out" scan
```

脚本编译一次，测试 KVD、L1.5、LLC，各层先跑 10 个冒烟点，再依次对种子 17、947 做容量和驱逐扫描。每层每个种子 144 个容量点、168 个驱逐点，默认每点 5 次。完整扫描 1902 点，包含 30 个冒烟点。LLC 串行链较长，可先执行以下任意一条。ACU 冒烟独立运行，每点采集两份报告，不能单独定参。

```bash
bash cache_line_board.sh results-cache-line smoke
bash cache_line_board.sh results-cache-line acu-smoke
```

如果构建失败，查看 build/build.log、probe.pasm 和 resources.txt。预期打印 PASM OK，三条路径均为向量读，两处时间戳前必须等待依赖读完成，栈为 0。采集失败先看失败点的 run-*/event.log、acu.log 或 raw.csv，修复环境后原命令续跑。若构建未完成且缺 build.json，请用新输出目录重新构建。

## 两个实验的设计

每次仅一个 CTA、一个有效 lane，依赖读取本身给出下一地址。没有额外的全局索引数组。CPU 先验证链并核对设备最终返回值。两次 clock64 之间只复读目标地址。ticks_per_load 是探测阶段每次读取的计时器刻度中位数，包含循环开销，mad 是中位绝对偏差。不要把它直接当作无开销的 CU 时延。event_us 还包括准备链和施压阶段，不能用来判断 B 的命中情况。每次启动前写入独立 256 MiB 数组，不能保证绝对冷态。

| 层级 | 读策略 | 名义容量，仅用于选择扫描范围 | 下游 metric | 归一化单位 |
|---|---|---:|---|---:|
| kvd | ca | 64 KiB/CU | l2__transactions_pipe_l1_mem_global_op_ld.sum | 1 笔 |
| l15 | cr | 1536 KiB/CE | llc__bytes_load_pipe_fabric.sum | 64 B |
| llc | bl | 32768 KiB/卡 | dram__bytes_read.sum | 64 B |

### 实验一　容量拐点

固定步长 64、128、256、512、1024 B。regular 每个等宽区间取第一个 Sector，jitter 在每个区间随机抽一个 Sector，避免低地址位固定造成假拐点。两者都打乱遍历顺序，先走一圈再计时两圈。扫描的点数是名义容量除以 64 B 的 1/32 至 40/32。种子 17 用 1024 B 对齐基址，947 加 64 B 偏移。

在共享 Tag 且完整行固定占槽的理想模型下，容量 C、步长 S、行长 L 均以字节计，最大热读点数约为 C / min(S,L)。例如 C=64 KiB、L=256 B 时，五个步长对应 1024、512、256、256、256 点。只在随机偏移、多个种子和 ACU 复核相符时，才将平台作为候选。固定步长可能只打到部分组，地址翻译开销也会影响时延。

capacity.csv 的 below_points 和 above_points 夹住第一次稳定跨越阈值的区间。计时用首尾各两点中位数的中点，ACU 用 0.5 下游访问/次。bracket_only 仅表示得到区间。动态范围过小、未覆盖冷热两端或多次跨越分别保留 insufficient 或 ambiguous。检查 points.csv 原始曲线，必要时调整 --kib 或 --point-pct。

### 实验二　关联驱逐与刷新保护

直接定向驱逐某个地址需要已知缓存组映射。这里用两个等量地址集合做对照，测重读 A 后，与它相邻的 B 能否一起保留。地址以 1024 B 对齐区域为单位，能容纳时随机使用其中一个 512 B 半区。下表偏移按候选边界归一。

1. 交替预读测试组和对照组的 A、B。每组有 名义 KiB 数 / 4 对地址。
2. 用独立数据施加一半压力。按 512 B 组随机遍历，每组读满 8 个 Sector，前后两轮不重叠。
3. refresh=1 重读测试组 A，refresh=0 重读对照组 A，两种情况负载相同。
4. 加剩余一半压力。总压力为名义容量的 0%、75%、100%、125%、150%、250%。
5. 单独启动四次，分别在两种刷新条件下只测测试组 A 或只测测试组 B。A 与 B 不在同一轮复读，避免 A 的探测重新带入 B。

| A、B 偏移（B） | 如果为 128 B 行 | 256 B 行 | 512 B 行 |
|---|---|---|---|
| 0、64 | 同行 | 同行 | 同行 |
| 64、128 | 跨行 | 同行 | 同行 |
| 192、256 | 跨行 | 跨行 | 同行 |
| 448、512 | 跨行 | 跨行 | 跨行 |

另有 0→128、0→256、0→512 三组距离对照。eviction.csv 中 A_delta、B_delta 都是对照减刷新后的每次读取刻度。先确认零压力没有系统偏差，再找 A_delta 明显为正的中间压力。脚本筛选阈值取两组 MAD 之和的三倍与对照值 5% 中的较大者，仅供初筛。

- no_anchor_contrast 表示连 A 都未形成有效对照。压力太小或太大都可能发生。
- peer_signal 表示刷新 A 时 B 也有可见收益。B_over_A 仅为相对效应量，不能当成概率。
- peer_unresolved 表示未测出稳定联动。不能据此认定 64 B 行。
- 例如 0→64、64→128 有保护，192→256、448→512 保护消失，同时容量实验在 256 B 出现平台，才支持 256 B 共享分配/替换粒度。独立 Sector 分配、非 LRU 替换、预取、冲突或不同层耦合可能使结果不唯一。

## ACU 定点复核

完整 scan 使用设备内计时，不全量执行昂贵的 ACU 回放。请针对容量拐点两侧以及 A 对照清晰的压力补采。下面示例检查 KVD 在 256 B 步长下的 192、256、320、384 个点，以及总压力为名义容量 100% 的七组边界。层级可改为 l15 或 llc。若拐点不同请相应修改数字，--point-pct 是点数占名义容量 / 64 B 的百分比。第二轮切换 --seed 947 并为容量实验添加 --offset 64。

```bash
out=results-cache-line
python3 cache_line.py run "$out/check-cap-kvd" --build "$out/build" --level kvd --suite capacity --seed 17 --stride 256 --point-pct 18.75 25 31.25 37.5 --acu
python3 cache_line.py run "$out/check-ev-kvd" --build "$out/build" --level kvd --suite evict --seed 17 --pressure-pct 100 --acu
```

单独 run 断点续跑需追加 --resume。可用 python3 cache_line.py plan --level kvd --suite evict 查看计划，或 python3 cache_line.py summarize results-cache-line/check-ev-kvd 重算表格。

每个 ACU 点采集相同前缀的两个独立启动，prefix 只准备状态，whole 再执行探测。downstream_per_load = (whole − prefix) / 归一化单位 / 探测读取次数。禁止直接将全程命中率当作探测命中率。独立采集可能存在噪声，尤其是短探测减去大前缀。counter_check 标出异常范围和大于 50 MHz 的频差，原值不裁剪，缺失目标计数器则报错。A_downstream_delta 和 B_downstream_delta 为下游访问量的对照差，方向应与计时相符。

## 交付

先核对各目录 coverage.json 的 missing 为空。请回传 build/build.json、各目录的 points.csv、capacity.csv、eviction.csv、coverage.json、设备与频率记录。保留原始报告在内网。如果只传文字，请给三层各步长拐点区间、固定和随机两组差异、两种子下同一压力的四个 64 B 间距对照的 A_delta、B_delta、下游差值和异常点。证据冲突时标为未定，不将猜测的行长写入 GTSim。
