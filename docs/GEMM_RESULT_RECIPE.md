# 给内网 agent 的结果判读配方（按顺序执行，不自行跳步）

目标：把本轮原始数据变成“可复核的参数候选”和“GEMM 时间/MFU”，不是自动证明硬件物理结构。数据不需要外传。遇到下述未满足条件时，填写缺项和待补实验，不猜一个数。

## A. 先生成本地报告

所有路径按实际目录替换，以下操作只读测试结果，输出到新的目录：

```bash
python gemm_calibration/native.py analyze results-gemm-matrix
python gemm_calibration/native.py analyze results-gemm-contention
python gemm_calibration/report.py final-gemm-review \
  --native results-gemm-matrix results-gemm-contention \
  --gemm results-gemm-4096 results-gemm-fp16
```

打开：

1. `final-gemm-review/REPORT.md`：GEMM 对比表。
2. `gemm-mfu.csv`：所有成功/失败用例，热态与写扫后各一行。
3. `parameter-candidates.csv`：每个原生测试点的 B/cycle、范围、筛选状态及原因。
4. `report.json`：同内容的机器可读版本。
5. 原生目录 `matched_controls.json`：已按完全相同配置匹配的同地址/不同地址、纯读/AIU/混合对照。

若文件缺失：检查 `manifest.json` 的 `fatal_error`、各 case `status`，然后看对应 stderr。失败和超时不是0耗时，不能填0参与平均。

## B. 每个测试点先过五道检查

| 检查 | 到哪里看 | 通过标准 | 不通过怎么办 |
|---|---|---|---|
| 正确性 | native 每个 `.stdout` 的 check；GEMM result.json | native=passed；GEMM整数全域精确且随机全域通过 | 标失败，不算可用参数，不放宽容差 |
| 实际频率 | 同次 dmon、ppu-smi | 核心频率稳定，和 manifest.clock_mhz 一致 | 重新固定/记录频率；不要用显存频率；仅保留μs/GB/s |
| 编译保留 | 本次二进制对应 PASM | 指令类型和动态计数正确，循环/展开/调用范围已核实 | 标“需PASM”；源码工作量不能直接定参 |
| spill | native stdout local_bytes、寄存器、PASM spill读写 | 无 spill；local_bytes>0需分清stack和spill | 排除该点作为峰值，减slots/warp后重测 |
| 稳定 | 七样本、r²、独立重复 | r²≥0.99；独立重复差异≤5%；无其他任务竞争 | 记录噪声/重测，不挑最快单个样本 |

`REVIEW_CANDIDATE` 只是分析脚本已找到展开/并发平台，**不代替以上人工证据**。`LOWER_BOUND_OR_RETEST` 必须逐项处理 reasons；不一定是失败，例如没有slots平台仅说明不能定峰值。

## C. 提取矩阵 TSM 读服务率

### C1. 筛选

在 `parameter-candidates.csv` 中筛 `parameter=matrix_tsm_read`、`scope=single_CU`、`same=0`。先看 U=64、slots=16、warps=16，再找配对的小参数点，不直接选全表最大数字。

分别比较，其他字段完全不变：

- U=16 与64：`abs(rate64/rate16-1) ≤ 5%`。
- slots=4 与16：同样≤5%，证明增加独立寄存器槽已不再明显提高吞吐。
- warps=8 与16：同样≤5%，说明该单 CTA 的额外warp没有明显提高吞吐。

脚本逐点检测这些平台（不存在配对点也会标缺项）。三个条件均通过，再完成 B 节检查，得到**单 CU 矩阵读取有效带宽候选**。这仍是本访问模式的服务率，不保证任意bank冲突模式相同。若单 CTA未饱和，可以增加同CU驻留CTA，但不能把未绑定的多block全卡结果直接当单CU。

### C2. 计算（以下只是演算例，不是实测）

假设 blocks=1、warps=8、U=16、slots=4，拟合 slope=1.6 μs/step，核心1300 MHz：

```text
每步读取 = 1×8×16×4×512 = 262144 B
每步周期 = 1.6×1300 = 2080 cycle
读服务率 = 262144/2080 = 126.03 B/cycle/CU
等效带宽 = 262144/1.6/1000 = 163.84 GB/s/CU
```

**不要再除以32、乘FMA的2，或把512当512个数。** 512的单位就是每条warp片段读取的字节。

### C3. 如何登记/映射模型

写 `matrix_tsm_read_B_per_cycle_per_CU = 候选值`，同时记录 opcode=`tc02.ldmatrix.swzl`、same=0、swizzle宽度、warp/slots/U、频率和证据。

暂时不要直接覆盖 GTSim `shared_bytes_per_cycle`：它还被普通TSM读、写和AIU落地共享。只有确认这些通路采用同一有效预算时才能统一；否则应新增矩阵取数路径参数，并在模型里区分资源。字段名先用本配方的语义名，不假装已经存在对应配置键。

## D. 判断重复读取该算几份

在 `matched_controls.json` 找 `kind=same_vs_distinct`：

```text
same_over_distinct = 同地址斜率 / 不同地址斜率
```

步骤：

1. 先验单warp时same=0/1基本相同；否则实验本身有地址或代码差异。
2. 多warp时，确认PASM指令数相同，无spill/降频/驻留变化。
3. 若ratio≈1（差≤5%）：登记“该模式未观察到复用收益”；按各warp的逻辑读取量保留建模。
4. 若ratio明显<1：登记“重复地址有性能收益”，再核对TSM实际事务和bank分布。
5. 只有事务口径和服务路径证实共享读取减少，才在模型中引入相应范围的复用。不能根据ratio=0.25就直接写“全硬件4倍广播”。

带宽与复用只能采用一种一致计量：

- **逐warp逻辑字节 / 对应模式的有效带宽**；或
- **合并后的物理服务字节 / 物理端口带宽**。

不能既把读量除4，又把带宽乘4，这会重复获得16倍收益。

## E. AIU 写入与矩阵读取是否共用预算

取 `kind=read_write_contention` 的四个匹配 case，读取 slope：T0(empty)、Tr(read)、Tw(AIU)、Tm(mixed)。先检查四个case都通过B节且r²合格，不能只看脚本给出的ratio。

1. 检查 `T0 < 0.1×min(Tr,Tw)`。不满足就增大每批工作或展开，先不判端口。
2. 检查纯AIU不被HBM/LLC等待限制：根据ACU的各层流量、hit/miss、wait和活跃情况确认。1 MiB工作集不自动等于L2命中。
3. 若 `abs(Tr/Tw)` 差很多（例如超过4倍），一边完全占优，混合测试难区分拓扑；调U/slots或height/copies，让两边耗时接近。
4. 比较 `Tm/max(Tr,Tw)` 和 `Tm/(Tr+Tw-T0)`；10%内只算“接近”，不是硬件判决阈值。
5. 至少三个读写比例、两次独立运行、PASM中不存在意外串行wait，才登记共享/独立预算的**建模候选**。

| 结果 | 可写结论 | 仍需核查 |
|---|---|---|
| Tm≈max，且两边均有大量服务 | 可重叠，有效合并耗时更接近max | 可能仍有共同上限，不能称物理完全独立 |
| Tm≈Tr+Tw−T0 | 与共享预算相容 | 排除发射或wait导致的串行 |
| 两式都不近 | 当前实验无法分类 | 查上游等待、队列、bank、barrier |
| 一式接近但T0占比大/两边不均衡 | 证据不足 | 增工作量/调整比例 |

暂存 `matrix_aiu_contention_policy=overlappable/shared/undetermined` 和完整证据；`undetermined` 不改模型。

## F. AIU 路径带宽和上游缓存参数

筛 `parameter=aiu_path_effective_rate`。本测试测到的是 global→TSM 的端到端有效吞吐，不是已经分离的“L2→TSM物理峰值”。

```text
AIU每步字节 = blocks×copies×height×64×2×U
AIU有效B/cycle = 每步字节/(slope_us×MHz)
```

逐个固定工作集、height、block数，比较copies=1/4/8。只有合法TSM容量内出现并发平台，且没有上游瓶颈，才可登记TSM落地路径候选。没有平台填写“达到的下界”，不要把它改成限制性配置。block数增加但带宽不增也要先核对实际CU分布。

需要从 ACU 提取字节时，登记原始计数器名、单位、instance聚合方式和计时窗口：

- 计数器已经是bytes：直接用，不能再乘sector大小。
- 计数器是transactions/sectors：只有文档或独立对账证明粒度后才乘字节数。不能在64B和128B之间凭感觉选。
- per-instance avg 转全卡：必须有实例数及avg/sum关系证据。
- 吞吐GB/s = bytes / window_us /1000；B/cycle = bytes /(window_us×MHz)。两者窗口必须一致。
- `实测吞吐 / (pct/100)` 反推的是 profiler 标定的峰值分母，不是独立测到的饱和带宽；利用率很低时更不能直接定参。
- LLC、L2、HBM可能计同一条数据经过不同层，不能把跨层bytes相加当总输入量。

HBM总池、LLC总池、每CE服务率分别保留作用域。新增AIU测试不能推导各层容量，也不能从吞吐倒推单次load latency。

## G. GEMM MFU：照这个顺序算

1. 确认 `result.json.status=passed`，整数和随机正确性通过。
2. 确认 shape、输入dtype、FP32输出、是否split-K、所有kernel范围。官方NT与TileLang NN分别标注。
3. 热态用 `hot_us` 的中位数；写扫后用 `after_scrub_us` 的中位数，分别计算，绝不混合。
4. 从同次实际核心频率和实际CU数确定峰值；脚本检查运行时CU数与分母一致。
5. 使用以下公式；`gemm_calibration/report.py` 会独立从原始数组重算，而非照抄已有MFU字段。

```text
F = 2*M*N*K
peak_TFLOPS = CU_count × FLOP_per_CU_per_cycle × core_MHz / 1e6
achieved_TFLOPS = F / median_us / 1e6
MFU_percent = achieved_TFLOPS / peak_TFLOPS × 100
```

39 CU、1300 MHz、每CU每周期8192 FLOP时，峰值415.3344 TFLOPS。4096³ F=137438953472 FLOP。

**演算例（不是本次实测）：** median=402.5004377 μs → achieved≈341.46 TFLOPS → MFU≈82.21%。若时间500 μs → achieved≈274.878 TFLOPS → MFU≈66.18%。

如果MFU>100%，不要截断到100%；查时钟、单卡/单核分母、FMA是否重复乘2、shape以及是否漏了kernel。MFU不是Cube活跃周期占比，不用ACU active来替代公式。

### G1. 用ACU kernel时间再算一张表

event计时和ACU计时分别保留。对每次完整调用，把目标算子的所有kernel duration相加；排除编译、初始化、预热、正确性校验和写扫。多pass报告必须按工具的单次调用计时口径导出，不把每个pass再相加。

手工整理UTF-8 CSV（下面数值仅作格式示例）：

```csv
result_path,sample_id,call_us,thermal,complete_call_verified,evidence
results-gemm-profile-run/result.json,1,500.0,cold,true,acu-run1.acurep中完整调用包含的kernel列表另存scope1.txt
results-gemm-profile-run/result.json,2,502.0,cold,true,acu-run2.acurep中完整调用包含的kernel列表另存scope2.txt
results-gemm-profile-run/result.json,3,499.0,cold,true,acu-run3.acurep中完整调用包含的kernel列表另存scope3.txt
```

`result_path` 相对CSV所在目录；每行是一个**完整调用**，不是一条kernel。同一个result_path不得混用热冷样本；分别建CSV/报告。必须先核实完整调用才能填true；不清楚就停在“待范围核验”，不能为了通过脚本填true。

```bash
python gemm_calibration/report.py final-acu-review \
  --gemm results-gemm-4096 --acu-times acu-complete-calls.csv
```

少于3次ACU完整调用只列REVIEW；重复sample_id、未核验范围、缺正确性会拒绝。原生代码与TileLang代码的设备汇编也应与这次计时对应。

## H. 给开发端的最终登记表（只在内网保存）

为每个参数填写一行：

```text
参数语义：
值及单位：
作用域（CU/CE/全卡）：
适用路径/指令/dtype/地址模式：
候选或下界或已核验：
源case ID、源文件和二进制SHA256：
核心频率和记录文件：
r²、U平台、slots/copies平台、warp平台：
PASM计数和spill核查文件：
ACU实例/流量/缓存状态证据：
独立重复的两次数值及差异：
映射到GTSim哪个路径，是否需新增参数：
未解决事项：
```

若暂时无法全部完成，优先提交内网报告中的：矩阵读服务率候选、same/distinct配对、四种读写模式配对、官方与TileLang GEMM时间/MFU。保留缺项，不自行把普通TSM128 B/cycle替换成一个未经分离的AIU端到端值。

**特别禁止：** 用数据量/带宽算出来的周期再命名为依赖延迟；用单block吞吐乘39就当实测全卡；由同地址快直接断言共享SRAM；只因GEMM预测贴近实测就接受某个参数。
