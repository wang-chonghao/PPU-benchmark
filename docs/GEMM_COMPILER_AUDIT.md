# 4096³ GEMM 候选：离线编译对照（2026-12-07）

## 结论

当前 TileLang 候选并不是手写 DSL 最优流水的逐项实现。BK=16 触发 A 搬运路径回退；`num_stages=8` 只形成了 TSM 软件流水，并未实现 DSL 明确建出的八级寄存器操作数预取。不能把实卡排名反转全归为 SDK 编译器“把同一套优化改坏”。实现映射和模型假设需要先对齐。

## 编译口径与范围

- 同源文件：本仓 `gemm_calibration/gemm.py` 的 `tile_definition`，4096×4096×4096，默认 BF16 输入、FP32 累加和输出，AIU 开启。
- TileLang checkout：`cd65f13dbffffef1d72fed6620c74886cb1ab877`，目标 `ppu_15`，`tl.disable_aiu_lower=False`、`tl.disable_ldmat_swzl=False`。
- 已有 host-only 构建运行 PPU lowering 和源码 emitter，无设备执行。SDK 使用本地 hgcc 2.2.0-663c22。
- 按该 TileLang `contrib/hgcc.py` 默认参数使用 `-hgbin -O3 -lineinfo -std=c++20 -arch=ppu_15 -DPPU_DEFAULT`，四个候选均成功编译。copy.h、ldsm.h、instruction/mma.h 的哈希与远程 emitter 对应头文件一致。
- 这是同源离线复编的证据；内网实测的完整版本、flags 和二进制哈希尚未提供，不能声称与内网机器码逐字节相同。内网若改变 dtype/threads/AIU 开关也需重比。
- DSL 探索为 FP16 输入；本 benchmark 默认 BF16。两者采用16位输入峰值近似，但并非逐位相同数值负载。本次优先解释该 BF16 benchmark 内部三候选的排序。

## 三候选的事实对照

三个候选均为 BM=BN=256、512线程、256 CTA、128 KiB 动态 TSM。

| 项目 | BK16 / stage8 | BK32 / stage4 | BK64 / stage2 |
|---|---:|---:|---:|
| 内网报告热态时间 μs | 1690.3 | 854.0 | 613.4 |
| 总 K tile 数（含尾段） | 256 | 128 | 64 |
| 设备主循环迭代次数（另有序言/尾段） | 249 | 125 | 63 |
| A 的 global→TSM 路径 | 普通 load→寄存器→TSM store | AIU | AIU |
| A 的 TSM→寄存器指令 | tsm.ld.mat | tsm.ld.swzl | tsm.ld.swzl |
| B 的两段路径 | AIU + swzl | AIU + swzl | AIU + swzl |
| 每 CTA 同步轮数（含序言尾段，PASM blksyn） | 767 | 253 | 127 |
| 每 warp 全 kernel MMA 指令数 | 4096 | 4096 | 4096 |
| 每 warp 全 kernel 矩阵读取指令数 | 2048 | 2048 | 2048 |
| vreg 数/线程（编译报告） | 176 | 248 | 240 |
| 栈大小 / private_en | 0 / 0 | 0 / 0 | 0 / 0 |
| 主循环第一条 MMA 前的矩阵读数 | 8 | 15 | 15 |
| 主循环第一条 MMA 后仍发出的矩阵读数 | 0 | 1 | 17 |

同步数不是所有 warp 数量相加，也不等于可直接乘固定 latency 的总耗时。寄存器报告不包含全部硬件分配粒度，不能只据此计算精确 occupancy。当前没有 spill 是这次复编的观察结果。

## 差异 1：小 BK 改变了 A 的搬运路径

`src/ppu/op/copy.cc` 的 AIU lowering 对 `kSwizzle32` 明确返回：`AIU does not support 32B swizzle layouts`。BK16 的16位 A 行宽是32B；设备源码已生成 uint4 全局读取和共享存储。最终 PASM 保留 `vmem.ld.b32x4`、`tsm.st.b32x4`、相关 vldcnt/TSM 等待以及 CTA 同步。

BK32/64 的 A 行宽为64B/128B，设备源码和 PASM 均走 AIU。这里是当前编译器路径选择的限制，不等于已经证明硬件绝不支持其他32B搬运实现。

原始 DSL 将 A/B 都建成 AIU 读入 L2 后写TSM，没有这一形状依赖的回退。BK16 的普通载入对当前消费者线程/同步的影响也未对应建入。

## 差异 2：TSM stage 数不等于寄存器 stage 数

DSL 显式配置8个TSM槽、8个完整寄存器操作数槽，允许 `read(k+1)` 与 `Cube(k)` 重叠。benchmark 仅写 `T.Pipelined(..., num_stages=8)` 加 `T.gemm(a,b,c)`，没有显式构造8个寄存器预取槽。

导出的代码保留8级TSM缓冲，但每个 GEMM 子步使用 `A_local[32]`、`B_local[32]`（每线程 BF16），重复使用局部操作数。BK16 的主循环中8条矩阵读取在所有16条MMA之前；下一轮回到全局读取/同步路径，没有DSL的跨K tile八级寄存器预取。

BK64 中内部K16子步被 SDK 展开并重排，第一条MMA之后还有17条后续矩阵读取。这说明SDK在较大BK内确实实现了一定交错调度；不能描述为“编译器只会破坏流水”。

## 差异 3：同步摊销与读取工作量

每warp总MMA和矩阵读数相同，但BK16要经过更多外层K循环，并额外承担普通A搬运同步。这里已经有明确的编译证据支持较大BK的优势方向，尚不能把总时间差精确分解成各项占比。

此外，矩阵读的逻辑寄存器交付量为每warp `2048 × 32线程 × 4寄存器 × 4B = 1 MiB`；16warp/CTA、256CTA总计4GiB。DSL按唯一A/B tile计费时只有1GiB。这是4倍**逻辑读取量**差异，不等于物理TSM服务一定4倍：广播/合并和真实矩阵端口成本仍需v2测试校准。不得用已经失效的386点来裁定它。

## 下一步

1. 先保留原始实测和DSL结果，停止将该TileLang实现称作8级寄存器预取DSL的精确复现。
2. 用这批编译路径与依赖构造对齐版本DSL：BK16普通A搬运、实际同步边界、实际寄存器预取范围，分别观察对排序的影响。
3. 如要验证原DSL的算法潜力，另写显式寄存器预取的TileLang/C++候选，编译确认形成目标流水后再上卡。
4. 真实矩阵TSM带宽与跨warp复用由新测试补齐。没有实卡对照，不能给出“编译器占X%、模型占Y%”的定量归因。

机器统计与源码哈希见 `gemm_calibration/compiler-audit/comparison.json` 和 `provenance.json`。
