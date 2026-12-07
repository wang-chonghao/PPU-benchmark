# TSM 矩阵读取校准：v2 测试方案与验收

当前代码已扩展到 [v3补测](CRITICAL_PARAMETER_FOLLOWUP.md)。本页保留v2实验的历史口径；新运行按v3的动态TSM、read_batches和协议名执行，PASM审核原则继续适用。

## 目的与旧数据处理

旧版 386 点中，源码重复读取被 SDK 合并，逻辑字节分子不成立。不要用这些点设置矩阵读峰值、广播收益或 AIU/矩阵读独立端口。4096³ GEMM 的实卡端到端耗时与 MFU 不依赖这个分子，继续保留。

v2 的 `native.cu` 使用官方 tc02/AIU 包装器、原有 hgcc 编译和 hggc 事件计时。只改变测试负载与验收流程，不修改 SDK、驱动、全局环境。容器仍用已有 nerdctl/SDK 环境。

## 1. 三个实验分别回答什么

| 实验 | 地址与数据 | 扫描 | 可用于什么 |
|---|---|---|---|
| A：矩阵读有效吞吐 | 每 warp 独立 8 KiB，16 个不同 512B 片段；轮换起点，每批 Slots 个不同片段 | blocks=1，warps=1/4/8/16，slots=1/4/16 | 得到编译器实际生成路径的有效吞吐；到平台后再讨论峰值候选 |
| B：跨 warp 同址对照 | same=1 时各 warp 使用第一个 8 KiB 区域；warp 内仍读不同片段 | 与 A 同配置，same=0/1 配对 | 判断同址是否影响吞吐；不能单靠时间证明硬件广播 |
| C：AIU 写与矩阵读混合 | 读取区与 AIU 写区完全分开；AIU 由 warp0 发出，warp0 也参与读 | mode=0/1/3/4；AIU height/copies、源工作集扫描 | 测实际内核重叠；结合 PASM、ACU 才能推断资源争用 |

普通 TSM 读是 mode=2：相同逻辑字节、不同连续片段；每个线程读 4 个 32 位数。其布局与矩阵 swizzle 路径不同，不把差值全归为端口宽度。

## 2. 新版循环与字节数

每个 warp 的片段编号为 `(batch_index + slot) % 16`，slots 最大 16，同一批不会重复地址。same=0 时 warp 之间分区；same=1 只改变跨 warp 的区域选择。

所有读取结果先存入各自片段寄存器，然后加进每个 slot 的校验和。校验和最终写回并逐元素检查。读取区各 warp 使用不同填充值；AIU 写区初始化为零，结束后检查**全部 copies 的完整目标区域**，避免“目标本来就是正确值”掩盖没有搬运。

`--unroll` 是兼容旧命令的名字，v2 中表示 **每 step 的运行时 batch 数 U**，不再表示编译期同地址展开。总 batch 数为 `steps * U`。每批只有 Slots 展开；五个 mode 单独编译。禁止把 v1/v2 的同名配置混用。

每个 thread 的逻辑读取为 4×4B，每 warp 为 32×16B=512B。

```text
read_bytes_per_step = blocks × warps × Slots × U × 512
AIU_bytes_per_step  = blocks × copies × height × 64 × 2 × U
```

注意 AIU 字节也乘 U。mode1/2 只有读，mode3 只有 AIU，mode4 两项都有。对 steps=[32,128,512] 的中位时间拟合 `time_us = intercept + slope * steps`：

```text
有效 GB/s    = bytes_per_step / slope_us / 1000
有效 B/cycle = bytes_per_step / (slope_us × 同次实测核心频率 MHz)
```

初始化与最终校验搬运属于固定开销，由截距吸收。校验和的 VALU 加法、地址运算和必要等待在循环内，属于**有效路径成本**；不声称结果就是纯端口峰值。mode0 可以被编译器简化，不能机械扣除它来“消除全部循环开销”。

固定 TSM 分配 160 KiB/CTA：128 KiB 读区 + 32 KiB AIU 写区，保证所有测试 footprint 一致；这可能限制到一 CTA/CU。多 block 不是同 CU 多 CTA 扩展测试，不据此推断队列深度。warps=1 也分配相同空间。

## 3. 先编译审计，不用卡

沿用 GEMM_CALIBRATION.md 中的 SDK 环境及固定 DeepGEMM 提交。仓库根目录执行：

```bash
python gemm_calibration/native.py build results-tsm-v2-build \
  --deepgemm-root "$DEEPGEMM_ROOT" --compiler hgcc --arch ppu_15
python gemm_calibration/audit_pasm.py results-tsm-v2-build
```

保留 `compiler/*.s`、`pasm.stdout`（最终可执行文件的反汇编）、`resources.stdout`、build/compiler 日志、manifest 和哈希。`pasm-inventory.json` 只是自动计数清单，**不自动批准定参**。

内网 agent 按每个实际使用的 U/Slots/H/mode 检查：

1. mode1/4 的机器 batch 循环里，swzl 条数恰好为 Slots；外层循环执行 steps×U 次。不要把整个函数静态总条数当动态次数。
2. mode2 的循环里每 slot 有四个32位读取（若向量化则按实际宽度核算）；mode3/4 的 AIU 循环每 batch 执行 copies 次。
3. 地址随 batch/slot 改变，落在合法读区；same 仅改变 warp 间区域。实际 swizzle 地址/布局由官方包装器定义，不能把标量路径地址直接当矩阵 lane 映射。
4. 每条读取的目标寄存器进入校验和，无只取最后一次、无意外全局/局部栈搬运。查看资源报告及 PASM 中 spill/私有内存指令。
5. 记录首次 `s.wait tsmcnt(...)` 之前有几条独立读取。Slots=1 测的是短单流；Slots>1 若仍逐条读+全等待，只能报告串行有效路径，不能定峰值。
6. 检查混合模式的 AIU 发射、commit 和 wait **实际顺序**。编译器可以改变它，不能只看源码。若 commit/wait 导致没有重叠，该样本不能用来判断物理端口共享。
7. 最终反汇编与 `.s` 对应；记录所有可疑条件分支、尾部校验读取，区分循环体和循环外。

SDK 版本不同就重新审计，旧版编译通过记录不是新版审计凭据。

本地 SDK 2.2.0-663c22、ppu_15 的初次检查：180 个模板完成编译和链接；mode1/4 的每批 swzl 数量分别等于 Slots=1/4/16，最终二进制反汇编与保留 `.s` 的数量一致。纯读首次等待前的读取数为1/4/4，混合模式为1/2/3：**源码 slots=16 不等于机器码先发出16条才等待**。这是编译器调度的实际结果，仍需观察实卡吞吐平台；不能据此推断硬件队列深度。验证记录见 `gemm_calibration/build-verification.json`。

## 4. 内网先小范围，验收后再扩展

```bash
python gemm_calibration/native.py collect results-tsm-v2-smoke \
  --deepgemm-root "$DEEPGEMM_ROOT" --suite smoke \
  --clock-mhz 1300 --clock-note '填本次实际锁频/监控依据'
python gemm_calibration/audit_pasm.py results-tsm-v2-smoke
```

collect 会重新编译，因此需要审计**该目录**的最终二进制。每个配置先逐元素正确性检查，失败不会继续当作有效样本。无卡的外网只验证编译/PASM，不能替代这一步。

审核通过后，内网 agent 在结果目录手工保存 `pasm-review.json`：

```json
{
  "protocol": "tsm-stream-v2",
  "binary_sha256": "从本目录 manifest.json 逐字复制",
  "approved_case_ids": ["从 plan.json 选择实际完成上述审计的 id"],
  "evidence": "本地审核记录路径，包含各模式循环位置/数量/地址/等待/资源检查"
}
```

```bash
python gemm_calibration/native.py analyze results-tsm-v2-smoke
```

没有匹配二进制的审计记录，分析器仅保留计时与待审计标记，带宽为 null，不输出混合/同址结论。旧协议也不能靠补一个批准文件放行。

通过 smoke 后分别跑 `--suite matrix` 与 `--suite contention`，输出到新目录。每个目录都重新检查哈希与 PASM。使用 `plan --suite ...`、`collect --case ID` 可先只跑关键点，避免立即重跑全部扫描。ACU 采集加 `--acu`，同时保存逐实例指标与实际核心频率。

## 5. 参数判定顺序（不要跳步）

1. 先通过读数量、地址、正确性与无 spill 验收，再计算吞吐；高 r² 不能替代上述验收。
2. 单 CU 用 blocks=1。先增加 slots，再增加 warps；连续两档吞吐接近且独立重复一致，才得到平台候选。没有平台就标“有效吞吐，峰值未定”。
3. blocks=39/156 只报告整卡速率。ACU 证实分布后才讨论单 CU 平均，不能直接把任何全卡数除39当单 CU 峰值。
4. 同址对照核对读动态次数一致及 TSM 服务计数；时间无变化只表示本测试未见收益，不等于物理上没有广播。
5. 混合对照核对纯读与混合的读服务量、纯写与混合的写服务量相同。扫描至少三个读/写比例，检查真实重叠。接近 max 只是相容证据，不单凭一个0.93比值确认独立端口。
6. AIU 可能受源缓存/HBM限制。1/64/512MiB 配合 ACU 源流量/命中，不能把端到端吞吐直接赋给 TSM 写口。
7. 如果增加 slots/warps 仍没有平台，或 VALU/地址/等待主导，保留原配置为未校准，设计下一轮，禁止拿最大观测值自动覆盖 GTSim。

最终回报：SDK/源码/二进制哈希；每组配置；PASM动态读写数与等待批宽；寄存器/spill/TSM；实测频率；slope/r²；单CU或整卡口径；有效带宽；是否到平台；能支持/不能支持的结论。原始文件全部留内网。
