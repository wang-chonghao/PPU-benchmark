# GEMM 暴露的 PPU 1.5 参数缺口：内网实卡测试手册

**2026-12-07 更新：原生 TSM 测试已改为 v2 地址流。旧 386 点的源码计数被 PASM 否定，不能定参。请优先执行 [TSM_STREAM_V2.md](TSM_STREAM_V2.md)，其中的地址、计数、审计和批准步骤替代本页原生测试的旧口径；GEMM 实卡耗时与 MFU 流程继续有效。**

本轮入口是 `gemm_calibration/`，面向单卡 PPU 1.5（预期 39 CU、device capability 8.9）。所有运行、编译、依赖安装都在现有 SDK 容器内进行。宿主使用已有 `nerdctl`，不要安装 Docker、改驱动或全局环境。所有结果、PASM、ACU 报告只留内网；运行器不上传数据，不设置频率。

## 1. 这次优先回答什么

此前 4096³ GEMM：手写 DSL 约 402.50 μs、MFU 82.21%；官方 BF16 GEMM 手写复现约 965.45 μs、MFU 34.28%。两者不构成实卡性能排名：官方复现按 warp 统计 4 GiB TSM 读取，旧 DSL 只计 1 GiB 唯一操作数；并且官方 NT 与旧 DSL NN 的 B 布局不同。

| 优先级 | 未知量 | 实验与目的 | 不能直接下的结论 |
|---|---|---|---|
| P0 | tc02.ldmatrix.swzl 有效吞吐 | native matrix：独立读取、U/slots/warp/block 扫描，与普通 scalar TSM 读对照 | 普通 TSM 101 B/cycle 不能直接套到矩阵路径 |
| P0 | 跨 warp 重复读取是否降低实际服务量 | same=1 与 same=0，其他参数相同；核对 TSM 计数器 | 同地址更快不等于证明物理广播，也可能是 bank 分布不同 |
| P0 | AIU 写 TSM 与 ldmatrix 读是否共享瓶颈 | empty/read/AIU/mixed 四组配对；读写不同区域，无数据因果依赖 | 单组 mixed 时间接近纯读不能独立证明同口或异口 |
| P1 | AIU 本地/全卡服务上限与并发深度 | height=16/64/256；copies=1/4/8（容量合法时）；1/39/156 blocks；1/64/512 MiB 源工作集 | 浅队列、未达平台的有效吞吐只能给下界 |
| P1 | 矩阵流水真实资源开销 | TileLang 候选和官方 GEMM 的寄存器、spill、TSM、CTA 驻留、MMA/ldmatrix 数 | 源码 num_stages 不保证后端生成同样的寄存器流水 |
| P1 | 整算子时间和 MFU | 1024³ 冒烟后 4096³ 完整 BF16/FP16→FP32 | 不要用 BF16 输出时间与 FP32 输出仿真直接比较 |

HBM/LLC/CE-L2 的流量瓶颈同时从 AIU 与 GEMM 的 ACU 报告对账；若需要独立流式峰值，复用 README 的 `bm-bw`/`bm-ramp`，不要再写一份不同计数口径的 HBM benchmark。无 CU 绑定时，39 个 block 不保证各占一个 CU；由 ACU 每实例统计检查实际铺开程度。

## 2. 外网准备与内网环境

在可联网机器准备官方仓（本仓不自动下载、不安装）：

```bash
git clone https://github.com/t-head/DeepGEMM-for-sail.git
cd DeepGEMM-for-sail
git checkout 5876d9b77cc134bf9fe399d72f7b4c6cba707d23
git submodule update --init --recursive
```

将整个目录（包括子模块和 .git）通过批准的方式带入容器。原生测试使用官方 `deep_gemm/include/.../ppu_tc02_copy.cuh` 包装器，包含实际 `ppu.tc02.ldmatrix.swzl...` 与 `ppu.cp.async.aiu...` 指令，不用兼容 PTX MMA 片段数去猜硬件工作量。依赖 `third-party/actlize_v1.0.0/include`。许可证遵循官方仓；本仓通过 include 引用，不复制改造官方内核。

沿用原有 SDK 容器，不改驱动或全局环境。旧 `run.py` / `supplement.py` 仍用 `nvcc + sm_89`；TileLang 仍用 `tilelang.ppu.language + ppu_15 + tvm_ffi`。新增原生矩阵测试因官方头文件依赖 `hggc_bf16.h` 与 PPU ISA，必须用 **SDK 2.2+ 的 `hgcc -arch=ppu_15 -x hg`**，不能直接套用旧 CUDA 兼容命令。其事件计时、预热、结果格式与旧测试保持一致。

容器内检查：

```bash
export CUDA_VISIBLE_DEVICES=0
export DEEPGEMM_ROOT=/home/wch/DeepGEMM-for-sail  # 换成容器中的实际路径
python -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_capability(0))"
python -c "import tilelang; import tilelang.ppu.language; print(tilelang.__file__)"
nvcc --version     # 旧 probe/supplement 的兼容入口
hgcc --version     # 新 native 矩阵路径需要 SDK 2.2+ 原生入口
ppu-smi -q
```

官方 Python 库必须按该提交的 README 在这个容器环境构建/安装；若已有安装，核对它确实来自此提交。脚本记录已安装模块和 .so 的位置、哈希，**checkout 的 SHA 本身不能证明已安装二进制来源**。有修改必须保存 patch，不要只报版本号。外部 LUT、DG_* 调优环境变量要清理或明确记录；官方对照使用默认 auto 选择。

由管理员确认当前频率是否锁在 1300 MHz。脚本不会锁频。`--clock-mhz` 填同次运行观察到的核心频率，不是显存频率；若明显波动，先保留 GB/s、μs，不能用一个 1300 猜值给出精确 B/cycle。另开容器终端保存 `ppu-smi dmon -i <物理卡号> -s pucv`，运行前后保存 `ppu-smi -q`。可见设备 0 与物理卡号不一定相同。

## 3. 先冒烟，再扩展原生路径测试

以下均从 PPU-benchmark 根目录执行，输出目录必须不存在：

```bash
python gemm_calibration/native.py build results-gemm-build \
  --deepgemm-root "$DEEPGEMM_ROOT" --compiler hgcc --arch ppu_15
# build 不查询设备、不运行内核；通过后再 collect。
python gemm_calibration/native.py plan --suite smoke --cus 39
python gemm_calibration/native.py collect results-gemm-native-smoke \
  --deepgemm-root "$DEEPGEMM_ROOT" --suite smoke --clock-mhz 1300 \
  --clock-note '管理员确认锁频1300MHz；dmon另存'
python gemm_calibration/native.py analyze results-gemm-native-smoke
```

通过后：

```bash
python gemm_calibration/native.py collect results-gemm-matrix \
  --deepgemm-root "$DEEPGEMM_ROOT" --suite matrix --clock-mhz 1300 --clock-note '见同次dmon'
python gemm_calibration/native.py analyze results-gemm-matrix
python gemm_calibration/native.py collect results-gemm-contention \
  --deepgemm-root "$DEEPGEMM_ROOT" --suite contention --clock-mhz 1300 --clock-note '见同次dmon'
python gemm_calibration/native.py analyze results-gemm-contention
```

完整扫描点较多，不建议对所有点直接 ACU full。先普通计时选稳定平台，再用 `plan` 的 case id 和 `--case ID --acu` 对该点重测到新的目录；suite/cus 必须与产生 ID 时一致，可多次传 `--case`。ACU 命令参考现有仓的用法，SDK CLI 若不同请留存 `acu --help` 并只修改命令适配，不改测试内核。

```bash
python gemm_calibration/native.py collect results-gemm-acu \
  --deepgemm-root "$DEEPGEMM_ROOT" --suite matrix --case <plan中的id> \
  --clock-mhz 1300 --clock-note '见同次dmon' --acu --acu-cache none
```

`manifest.json` 保留失败、compiler/inventory、二进制哈希；每个 case 在 steps=32/128/512 下各取七次样本，每样本五次 launch。固定初始化、输出、launch 开销用斜率剥离。当前v3把初始化/最终同步放在循环外；U只延长运行，slots与warp扫描用于检验并发供给，read_batches独立改变读写比例。

## 4. 原生实验怎么解释

模式：0 empty，1 矩阵读取，2 普通 shared 标量读取，3 AIU，4 AIU+矩阵读取。全体 warp 做读取，warp 0 发 AIU；读区域和写区域分开，末尾 wait 保证本批搬运完成。copies 是一批中发往不同 TSM 槽的 AIU 命令数，全部在 wait 前发出；最大值受写区 32 KiB 限制。

这是**有限批次读写竞争测试**，不是无限深队列的全流水 GEMM。增大 copies、U、slots 后达到的平台才有定参价值。若仍受每批 wait/barrier 限制，只能登记已达到的吞吐下界，不能拿它当物理上限。

每个外循环步的计数：

```text
ldmatrix 逻辑读字节 = blocks × warps × U × slots × read_batches × 512
scalar 逻辑读字节   = blocks × warps × U × slots × 32 × 16
AIU 写入 TSM 字节   = blocks × copies × height × 64 × 2 × U
```

512 B = 一个 warp 的 32 lanes × 每 lane 4 个32位寄存器。same=1 时多个 warp 读同一片段，**逻辑字节仍按每条指令计算**，不要先除以 warp 数把待验证的广播当结论。scalar 与 ldmatrix 的地址布局不同，二者差异也包含 bank/swizzle 影响。

`analysis.json` 对每点先取七次中位数，再拟合 `us = intercept + slope × steps`：

```text
逻辑 GB/s = 每步字节 / slope_us / 1000
逻辑 B/cycle = 每步字节 / (slope_us × core_MHz)
```

单 block 的结果是单 CU 的已达到吞吐；多 block 的结果是全卡合计，**不可默认除以39当每 CU 峰值**。用 ACU 活跃 CU、实例计数与驻留证明分布，再计算平均。

建议验收：r²≥0.99、U=16/64 单位工作时间相差≤5%、slots 增大出现平台、无 spill/异常降频，至少两次独立运行复现。即使通过，也先登记“有效服务率候选”；没有平台时继续增加并发/检查发射与 wait。

### 4.1 重复读取

固定 blocks、warps、U、slots、height、工作集，对比 same=0/1 的斜率与 ACU TSM load 事务：

- PASM 指令数相同而 same=1 更快，且物理服务事务下降：支持复用/合并，继续检查 bank 布局；不要直接宣称全场景广播。
- 时间相同：未观察到复用收益，不证明硬件任何情况下都不能复用。
- 事务不同但时间相同：可能非此资源瓶颈。

单 warp 情况应基本一致，是检查实验自身的控制点。uniform BF16=1 输入验证搬运输出位模式；它不验证完整 lane 重排，所以最终仍需官方 GEMM 数值检查与 PASM 佐证。

### 4.2 读写竞争

按相同 (blocks,warps,U,slots,height,copies,mib) 匹配 empty、read、AIU、mixed 的斜率 T0/Tr/Tw/Tm：

- 首先要求 T0 明显小于 Tr/Tw；否则增大每步工作，不能盲目相减。
- Tm 接近 max(Tr,Tw)：支持存在重叠，不足以单独证明两个独立 SRAM 口。
- Tm 接近 Tr+Tw−T0：与共享服务瓶颈相容，但也可能是 wait/发射串行。
- 扫描读写比例（read_batches/slots/height/copies；U同时放大两侧，不能调比例），结合 AIU/TSM 事务与 PASM wait 排除串行原因后，再决定模型用共享预算还是分别的带宽约束。

AIU 从 global 取数也受上游缓存限制。1/64/512 MiB 只是工作集配置，不能直接命名为 L2/LLC/HBM 命中实验。用本次 ACU 各层 miss/bytes 证明热状态；优先比较下游 TSM 不被上游卡住的点，再研究上游路径。

### 4.3 必须做的 PASM 核查

使用 ACU GUI/CLI 导出该二进制的 PASM（SDK 工具版本不同，沿用本环境已验证的导出方式），本测试不猜反汇编命令。核对：

1. mode=1 的循环内是 native tc02 ldmatrix 对应的机器指令；每 warp 每步 U×slots 次逻辑加载，若机器拆分/合并，记录展开比例。
2. mode=2 的每线程 U×slots×4 次32位读取是否向量化；按最终指令覆盖的有效字节计量。
3. mode=3/4 每 CTA 每步 copies 次 height×64×2B 搬运（可能拆为多个机器事务），只有 warp 0 发出。
4. 保留真实循环及 wait/barrier 数；确认结果没有被消除、没有额外 spill slot 读写。记录寄存器、local memory、TSM。
5. ACU 多 pass 不意味着计数直接乘 pass 数；先查报告归约口径，不可擅自除以100。逻辑 load 节点数也不能与 sector 数直接比较。

## 5. 官方 GEMM 与优化方案反写

```bash
# 先小 shape，检查编译、接口和正确性
python gemm_calibration/sweep.py results-gemm-1024 --shape 1024 1024 1024 \
  --deepgemm-root "$DEEPGEMM_ROOT" --clock-mhz 1300 --clock-note '见同次dmon'
# 正式 BF16 同契约比较
python gemm_calibration/sweep.py results-gemm-4096 --shape 4096 4096 4096 \
  --deepgemm-root "$DEEPGEMM_ROOT" --clock-mhz 1300 --clock-note '见同次dmon'
# 与原 FP16 DSL 对齐的候选；DeepGEMM 此入口不支持 FP16，不自动替换dtype
python gemm_calibration/sweep.py results-gemm-fp16 --dtype float16 \
  --cases tl-base128 tl-k32s4 tl-k16s8 tl-k64s2 \
  --deepgemm-root "$DEEPGEMM_ROOT" --clock-mhz 1300 --clock-note '见同次dmon'
```

| 用例 | 实现 | 意义 |
|---|---|---|
| dg-auto | 官方 native C++ JIT `bf16_gemm_nt` | 固定官方提交、默认自动分块；无量化、FP32 输出 |
| tl-base128 | TileLang 128×128×32，3 stages，128线程 | 普通基线，结构参考官方 TileLang GEMM，但本文件为本仓实现 |
| tl-k32s4 | TileLang 256×256×32，4 stages，512线程 | GTSim 第一轮高复用/流水候选 |
| tl-k16s8 | TileLang 256×256×16，8 stages，512线程 | GTSim 1.5 当前优选分块 |
| tl-k64s2 | TileLang 256×256×64，2 stages，512线程 | 大 K、浅流水对照 |

每个 case 先用小整数做全部输出精确核验，再用实际 BF16/FP16 量化后的随机输入对 CPU FP32 参考做全域核验（rtol=atol=1e-3）。失败不计性能，不能自行放宽容差。默认七组热态 event 时间，每组20次；另七组512 MiB 写扫后单次时间。写扫是驱逐尝试，**不是已证明的全层冷缓存**。

官方 B 是 [N,K] 的 NT 布局，TileLang 是 [K,N] 的 NN 布局。两者使用同一数学矩阵，转置/布局准备不计时；缓存流量不必相同。不得把其差异全部归到流水调度。

**反写边界：** TileLang 保留了分块、AIU 开关、TSM 预取 stage 和 FP32 输出，但寄存器双缓冲与 lane 分配由编译器决定。256×256 FP32 累加器有256 KiB，我们使用512线程（16 warp）分担；之前性能 DSL 的总寄存器预算不能证明128线程实现不会 spill。不是把 DSL 的8个寄存器 tile 槽一比一强制到实际硬件。要比较真实实现，请将导出的 `device.json`/`input.tir` 重新送入 GTSim，再与同次实卡结果对应。

AIU 开关对照单独运行：

```bash
python gemm_calibration/gemm.py tl-k32s4 results-gemm-aiu-off --aiu-off \
  --clock-mhz 1300 --clock-note '见同次dmon'
```

对选定 GEMM 采一次 ACU 调用，普通计时与 profiler 数据分开：

```bash
acu --clock-control none --cache-control all --profile-from-start off --set=full \
  --target-processes all -o results-gemm-profile \
  python gemm_calibration/gemm.py tl-k16s8 results-gemm-profile-run \
  --profile-one --clock-mhz 1300 --clock-note '见同次dmon'
# 官方同样操作，将 case 换为 dg-auto，补 --deepgemm-root "$DEEPGEMM_ROOT"
```

只在 profiler start/stop 内执行一次完整目标调用。若官方调用包含多个 kernel，应求这次调用的所有目标 kernel 时间之和，不能只挑最快的一个。event 可能包含 host 提交空隙，MFU 定稿优先使用同口径的 ACU kernel 时间，热态/冷态分别列。

## 6. MFU 与参数登记

```text
useful_FLOP = 2*M*N*K（FMA记2 FLOP）
peak_TFLOPS = CU数 × 8192 FLOP/CU/cycle × 实际核心MHz / 1e6
achieved_TFLOPS = useful_FLOP / time_us / 1e6
MFU = achieved_TFLOPS / peak_TFLOPS
```

39 CU、1300 MHz 时分母为415.3344 TFLOPS；4096³ 是137438953472 FLOP。脚本允许覆盖单 CU 峰值。MFU 不等于 ACU active/busy；大于100%先查分母、计数、频率和调用范围，不能直接报硬件超峰值。

每个参数最终登记以下字段，原始记录保留在内网：

| 字段 | 必填内容 |
|---|---|
| parameter | matrix_tsm_read_B_per_cycle / shared_contention_policy / repeated_fragment_effect / aiu_effective_rate 等 |
| scope | 单 CU、每 CE、全卡；没有证据时不得缩小范围 |
| evidence | case id、源/二进制/PASM哈希、设备/SDK、实际频率、原始样本、ACU文件 |
| result | 拟合斜率、r²、展开平台、单位工作计数、达到的吞吐 |
| limitations | spill、未饱和、发射限制、bank冲突、缓存命中、写扫状态、调用范围 |
| decision | 可用候选 / 只有下界 / 需PASM核验 / 实验失败；不得仅凭时间贴近GTSim定参 |

主输出：`summary.csv/json`（整算子）、每例 `result.json`、TileLang IR和源码、native `manifest.json/analysis.json`、ACU与PASM。失败日志单独保留。没有真实设备的环境只可运行 `python test_gemm_calibration.py` 做 CPU 侧计划/单位/公式检查，不能声称内核已通过 SDK 编译或实卡验收。


详细结果判读与参数登记步骤见 [结果判读配方](GEMM_RESULT_RECIPE.md)。`gemm_calibration/report.py` 在内网生成参数候选与 GEMM MFU 表，不需要上传原始数据。

## 10. 实际编译验证记录（2026-12-07）

新增 native 测试已在 WSL 使用现有离线 **hgcc 2.2.0-663c22 / runtime API v3 / ppu_15** 完成设备编译、汇编和主机链接；无卡 `build` 命令也通过。具体源码、上游头文件和二进制哈希见 `gemm_calibration/build-verification.json`。这不是 SDK 容器实卡验收；TileLang 生成内核和官方 DeepGEMM Python 扩展尚未完成 SDK 编译验证。CPU 测试不能代替这些检查。旧 benchmark 文件和编译入口未改动。
