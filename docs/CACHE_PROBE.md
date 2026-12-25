# PPU 1.5 读填充与离散访存实卡测试

目标是复核 GTSim Tile calibrated 中 KVD、CE L2（L1.5）、LLC 的三个默认 64 B 读填充参数，同时测普通 load 的两档预取、跨界和 warp 内离散访问。实验观察一次冷读之后，相邻数据能否直接复用。即使测到 64 B 的边界，也不能断言物理 tag 覆盖范围一定是 64 B。

## 1. 内网执行

在既有 SDK 容器中进入仓库根目录或独立压缩包解压目录。选一张空闲的 PPU 1.5，保持同一设备和时钟策略。只需 Python 3.9+ 标准库、hgcc、hgobjdump、ppu-smi 和 acu。使用仓库已有的 gemm_calibration/native_common.cuh。无需联网、模型权重、DeepGEMM、TileLang 或改驱动。命令不会改频率，不上传报告。

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0   # 根据分配的空闲设备调整
for tool in hgcc hgobjdump ppu-smi acu; do command -v "$tool"; done
python3 -m unittest -v test_cache_probe
out="results-cache-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
echo "$out"
python3 cache_probe.py build "$out/build"
python3 cache_probe.py run "$out/smoke" --build "$out/build" --suite smoke --acu
cat "$out/smoke/coverage.json"
```

先验收冒烟，再跑全套。以下 4 项全部满足才继续。

1. 构建打印 `PASM OK: 12 kernels`。确认 `resources.txt` 中目标 kernel 没有栈溢出和私有访存。双读内循环每轮恰有两条向量 load，第一条返回寄存器经掩码参与第二条寻址，第二条返回值右移 9 位后控制下一次访问。对照 `probe.pasm`。核对控制流，不能只数文本命中。
2. `coverage.json` 显示 16/16。每个测试执行 CPU 与每个活动 lane 的校验和比对。校验失败、PASM 不符、ACU 不是单次目标 kernel 均停止排查。
3. 查看 `summary.csv` 的 absent 列。ca 要有 l2_tx，cr 要有 llc_B，bl 和预取组要有 dram_B。尤其检查 cp_bl_pair 的 d0、d64、d512 三行。d0 应显著少于 d512 的 HBM 读字节。烟测只有少数偏移，候选表显示 inconclusive 属正常。
4. 查看同一次 profile 的缓存命中率、请求数和下游读量，确认缓存策略改变了实际复用。ba 不应出现与 bl 一样的近邻命中优势。若 ba 全部计数消失，先确认旁路是否改变统计端口。不要把空白视为 0。

```bash
# 全套去重后 240 个配置，随机顺序，默认每点 4096 组、7 个非 ACU 样本和 1 次 ACU 采集
python3 cache_probe.py run "$out/full" --build "$out/build" --suite all --acu
cat "$out/full/fill_candidates.csv"
# 独立随机顺序复测三个缓存的边界，改变组数以检查污染
python3 cache_probe.py run "$out/verify" --build "$out/build" --suite fill --seed 947 --groups 8192 --acu
cat "$out/verify/fill_candidates.csv"
```

时间有限时可先执行 `--suite fill`（108 点），再跑 `prefetch`（60）、`alignment`（40）、`warp`（44），不同套件有交集，各自使用新目录。可用 `python3 cache_probe.py plan fill` 预览。默认全量 ACU 回放次数多，确保有足够磁盘空间。不要同时在同一张卡上运行多个测试。

- 仅计时可省略 `--acu`，这类结果不能自动定参。
- 中断后保留原命令及参数，末尾加 `--resume`。只跳过有 ok.json 的点，每次重试保留新日志。若源文件、编译产物或运行计划已改变，请新建目录。累计 3 个失败会停止本轮。检查 run-N 下的 event.log、acu.log、export.log，处理后续跑。
- 重新生成部分或完整汇总可执行 `python3 cache_probe.py summarize "$out/full"`。缺点时返回非零，缺失 ID 见 coverage.json。每次采集需独立目录，不能混用冒烟和正式报告。
- ACU 格式沿用仓库 bm_bw.py 的原始宽表。若列名或单位不同，检查 raw.csv 后再调整 METRICS。只读同一次 kernel 的 .sum 绝对字节和事务，禁止把 .per_second 当绝对字节或把多次 replay 相加。若 ACU 版本没有同义指标，该层只报证据不足。

## 2. 设计和对照

每次 launch 仅 1 CTA × 32 线程。链式填充组只开 1 lane，每次访问 4 B。主机生成无重复随机环，每组占独立 4 KiB 区域，组内基址以 512 B 对齐并轮换低地址位。第一次读 x，第二次依据 x 的低 9 位在同组内读 y，y 决定下一组。单读组仅取 x。每组只走一次，不额外读取地址表。各次计时前执行 256 MiB 独立写入驱逐，ACU 另用 cache-control all。驱逐、校验、输出复制均在计时外。缓存冷态仍须用对照组确认。

| 标识 | TIX | 本机 SDK 2.2.2-eda543 PASM | 用途及判据 |
|---|---|---|---|
| ca | ld.global.ca | vmem.ld.b32 | 允许各级缓存。观察流向 L2 的 l2_tx，辅助看 KVD 命中率 |
| cr | ld.global.cr | kp1 | 请求不在 KVD 留存。观察 llc_B，辅助看 L2 命中率 |
| bl | ld.global.bl | kp6 | 请求绕过 KVD 和 CE L2。观察 dram_B，辅助看 LLC 命中率 |
| ba | ld.global.ba | kp7 | 请求绕过所有缓存，作为同址和远址对照 |
| p128 / p256 | ld.global.bl.L2::128B / 256B | pref128.kp6 / pref256.kp6 | 仅第一条带预取提示，第二条与 bl 相同。比较 LLC 和 HBM 计数 |

TIX 的 L2:: 是本次编译器接受的提示拼写，不能仅凭后缀推断填充到了哪个物理层级。本轮只覆盖普通全局读，不外推到 AIU、写分配或写回。参考 [TIX 缓存操作符](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1042&projectId=39&versionId=98) 和 [HGGC 小粒度访问与预取](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1041&projectId=39&versionId=98)。

## 3. 如何从数据求参数

### 三层读填充

先取 `lanes=1`、`start_B=0` 的同策略 pair 点。每组下游量 D(d) 用上表对应计数除以 groups，d 为第二次读的相对字节偏移。看列 l2_tx_per_group、llc_B_per_group 或 dram_B_per_group，单位分别为笔、B、B。

```text
extra_fraction(d) = (D(d) − D(0)) / (D(512) − D(0))
```

同址 d=0 和远址 d=512 都执行两条 load，消除了部分循环差异。若 D(0) 缺失、为零或 D(512) < 1.4 × D(0)，脚本拒绝判断。归一化值接近 0（±0.2）支持已带回，接近 1（±0.2）支持额外访问。其他点记 mixed。阈值是实验筛选规则，可直接复查原值。

举例，若 bl 的 HBM 读量在 d=0、60、64、512 分别为每组 64、64、128、128 B，支持 64 B 边界。再比较 start=56 → 60 和 60 → 64，两者只相距 4 B，仅后者跨界。若也由 near_same 跳到 near_far，证据更强。此处数字仅示例。

`fill_candidates.csv` 仅在所有扫描点都符合单一阶跃、边界前后都有样本且上述错位对照通过时，才给出 16/32/64/128/256 B 候选。自动判定仅使用单 lane 的 ca/cr/bl，不能代替人工检查。建议逐层确认：

1. full 与 verify 得到同一候选，校验完整，观察多个 seed 和组数时每组绝对量是否接近。
2. 对应层的命中率、下游请求量、同址和远址时间趋势一致。无预取 one 组每组量应与 pair d=0 接近。检查 ba 和上游旁路，排除请求合并、压缩、热点、预取或统计端口切换。
3. 若发现多级台阶、无明显拐点、上一级仍然命中或对照不成立，只报告曲线。满足条件再分别建议 kvd_fill_bytes、l2_fill_bytes、llc_fill_bytes，不要把一层结果套到另外两层。

### 预取、跨界和 warp 合并

- **预取**。按 lanes=1/16/32 分层，每条逻辑读宽为 4/64/128 B。比较 bl、p128、p256 的 one 组 dram_B_per_group，估计预取放大。再看同宽 pair 的 d=64/128/192/256/512，确认哪些后续访问真的节省 HBM 流量。略去与第一次读取部分重叠的偏移。关注 16 lane 的 d=64 和 32 lane 的 d=128。只有首读放大且后续读额外流量下降，才支持有用预取。提示可能被忽略，预取也可能还没完成。
- **跨界**。固定 32 lane 连续读 128 B，改变 start_B。各 lane 均按 4 B 自然对齐。若按 64 B 计，偏移 0、4、64 分别跨 2、3、2 个块。比较每层真实事务与读字节放大倍数，不要直接按耗时比例推断包数。
- **warp 离散访问**。stride_words=1/2/4/8/16 表示 4～64 B 步长。99 表示将同一连续集合按 lane×13 mod 32 打乱。unique=1/2/4/8/16/32 控制 32 个线程共享几个地址。对比不同地址集合、相同集合不同顺序，以及重复读对事务量的影响。blocks_32B 等只表示一条指令的地址集合覆盖多少块。它们是理论对照，不能直接充当 ACU 数据。比较 `实际下游字节/组 ÷ unique_B` 与 `实际下游字节/组 ÷ (lanes × 4)`，区分散布放大与重复请求合并。只评价整个路径的有效流量，不能由 HBM 计数单独定位合并发生在哪一级。

## 4. 内网总结模板

请只回传允许分享的汇总数，原始日志、PASM 和报告留在内网。

```text
设备 / SDK / ACU / 两轮完成点数 / PASM 与校验和状态
ca、cr、bl、ba 各自 D(0/28/32/60/64/124/128/252/256/512)，单位和对应命中率
每级的候选值，错位跨界对照，第二轮是否复现，是否有反例
bl、p128、p256 在 16/32 lane 的 one 和 pair d=128/256 每组 HBM 读量
跨界 start=0/4/64 的各层每组流量，warp 连续/打乱/64 B 步长/同址的每组流量
异常点、缺失指标、是否建议调整 GTSim 参数
```

时间单位为 μs，ns_per_group 包含循环、依赖、地址计算和等待。它是对照指标，不是单条加载的纯延迟或峰值带宽。若 duration 单位确认为 ns，可用同次 cu__cycles_elapsed.avg × 1000 / ppu__time_duration.sum 核对 MHz。不能套用假设的 1300 MHz，也不能用 ACU 周期除以另一次 event 时间。
