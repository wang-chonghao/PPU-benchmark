# 关键参数补测 v3：矩阵读峰值、读写竞争、AIU 深度与 GEMM 路径

离线验收：hgcc 2.2.0-663c22 / ppu_15 已编译240个原生模板，矩阵读数量与最终PASM一致；12组GEMM都已从TileLang导出并通过SDK机器码编译；12项CPU回归通过。记录见 `gemm_calibration/build-verification-v3.json`、`pasm-validation-v3.json` 和 `routing-build-verification.json`。没有实卡，尚未验证运行时动态TSM/线程数上限、数值结果和时延。

## 不是只测了一个参数

| 参数/机制 | 现有证据 | 这次动作 | 可否直接改峰值 |
|---|---|---|---|
| 矩阵 TSM 读 | 单CTA、16warp已有218 B/cycle；仍随并发增长 | 加密warp扫描，增加20/24/28/32warp探测，增加slots=8 | 否，先找平台 |
| AIU写与矩阵读竞争 | 旧配对全写占优，无法判端口 | 独立改变读批数，覆盖读占优/平衡/写占优 | 否，需平衡配对与PASM |
| AIU路径有效带宽与批深度 | 已有height/copies扫描，但尚缺饱和/缓存归因 | 补copies=2，保留多工作集和单CTA/整卡扫描 | 不能把端到端速率直接当TSM写口 |
| 同址复用/广播 | 新72对未见稳定收益，无事务证据 | 复用same=0/1测试，补ACU事务计数 | 暂按无收益，勿宣称不存在广播 |
| 普通搬运与AIU路径选择 | BK16的A回退普通搬运已由编译确认 | 12个同源GEMM对照，AIU开关与stage数分离 | 属于实现映射，不是单一带宽常数 |
| 同步、寄存器预取与流水成本 | 原DSL八级寄存器预取未被源码完整表达 | 固定BK比较stage，再固定stage比较BK，保存IR/PASM | 不把time差直接当barrier latency |
| HBM/LLC/CE-L2带宽与并发 | 已有ACU归一化与BM读写测试；部分端口含义待确认 | 复用bm-bw/bm-ramp并采逐实例ACU | 必须区分总池和每CE端口 |
| KVD/L2/LLC/HBM latency | KVD约91为依赖路径；更远层的400平台未分层证实 | 复用global-chain，加缓存命中/流量证据 | 不能把链总延迟逐层相加 |
| ALU/MMA/SHFL依赖延迟 | 展开核查已有约3.8/10/5.9cycle候选 | 本轮不重复全量；SDK变化时抽查 | 不替代吞吐/II |
| cast等转换代价 | 部分仍为fallback，量化算子重要，纯BF16 GEMM不是本轮核心 | 保留后续独立PASM对齐的转换测试 | 当前未校准 |

## 1. 新入口和内存约束

`native.py` 协议为 `tsm-stream-v3`。旧v2数据继续作为旧实验保留，不伪装为v3审计通过。

- `matrix-saturation`：blocks固定1；warp=1～16逐档，以及20/24/28/32；slots=4/8/16；U=16/64。共120配置。
- `balanced-contention`：warp/slots=(8,16)/(16,16)/(24,16)，独立读批数R=1/2/4/8/16；(height,copies)=(16,1)/(64,1)/(64,4)；每组mode=0/1/3/4。共180配置。
- `aiu-depth`：height=16/64，copies=1/2/4/8（容量合法时），工作集1/64/512MiB，blocks=1/39/156。共63配置（cus=39）。

这些配置是探索点，不是硬件能力声明。支持的最大线程数/单CTA共享内存需由当前SDK和设备确认。失败必须保留，不能把失败点当零带宽，也不能悄悄减线程。

为了让更多warp仍访问不同片段，TSM改成动态分配。warp≤16保留v2的160KiB footprint；20/24/28warp分别192/224/256KiB。32warp仅允许纯读/空控制，使用256KiB读区，没有AIU写区。每warp仍独立8KiB，不靠warp间地址重叠来凑并发。

运行器通过 `hggcFuncSetAttribute` 请求动态TSM，并记录动态+静态总量和对应occupancy。若设备上限不足，报失败后继续其他配置。改变footprint可能影响行为，跨footprint点必须在报告中标明；blocks=1减少驻留干扰，但不证明物理缓存划分不变。

## 2. 读写比例终于可以独立改变

新增 `--read_batches R`。每个运行时batch先发出原有AIU copies，再执行R批独立矩阵读，最后等待AIU。各读批轮换地址，结果全部参与校验。

```text
读字节/step = blocks × warps × Slots × U × R × 512
写字节/step = blocks × copies × height × 64 × 2 × U
```

增加R只增加读量，不增加写量；增加U仍同时放大读写，不能用于调读写比。纯读与混合必须使用相同R，纯写与混合必须使用相同height/copies/U。

新增脚本分类：Tr/Tw在[0.8,1.25]为`balanced`，高于1.25为`read_dominant`，低于0.8为`write_dominant`。这是筛选阈值，不是物理定律。**没有平衡点就不下端口结论**，选更高R或更小copies继续测。R运行器允许1～64，默认计划覆盖至16。

注意：warp0同时发AIU和读，编译器可能改变commit/wait位置；需要用PASM确认有重叠机会。即使Tm接近max，也只能在排除上游瓶颈、观察多种比例后支持独立服务预算的近似，不能证明物理独立端口。

## 3. 内网运行顺序

环境沿用已有SDK容器和固定DeepGEMM源码；不要改全局环境、不要安装Docker。先执行：

```bash
python gemm_calibration/native.py build v3-build --deepgemm-root "$DEEPGEMM_ROOT"
python gemm_calibration/audit_pasm.py v3-build
python gemm_calibration/native.py collect v3-smoke --deepgemm-root "$DEEPGEMM_ROOT" \
  --suite smoke --clock-mhz 1300 --clock-note '替换为本次实际频率依据'
python gemm_calibration/audit_pasm.py v3-smoke
```

再依次运行，先小规模再ACU，不要同时占满八张卡：

```bash
python gemm_calibration/native.py collect v3-matrix --deepgemm-root "$DEEPGEMM_ROOT" \
  --suite matrix-saturation --clock-mhz 1300 --clock-note '本次频率依据'
python gemm_calibration/native.py collect v3-balance --deepgemm-root "$DEEPGEMM_ROOT" \
  --suite balanced-contention --clock-mhz 1300 --clock-note '本次频率依据'
python gemm_calibration/native.py collect v3-aiu --deepgemm-root "$DEEPGEMM_ROOT" \
  --suite aiu-depth --clock-mhz 1300 --clock-note '本次频率依据'
```

每个目录先运行audit_pasm，再按TSM_STREAM_V2.md的审核流程保存 `pasm-review.json`，协议名必须改为 `tsm-stream-v3`，二进制哈希取当前目录。只批准实际核查的case IDs。v3循环为steps×U，矩阵读内循环还乘R：必须确认嵌套循环边界、实际读指令数量、等待、无spill和输出校验。

```bash
python gemm_calibration/native.py analyze v3-matrix
python gemm_calibration/native.py analyze v3-balance
python gemm_calibration/native.py analyze v3-aiu
```

原始计时只在内网保存。对矩阵最高三个有效点、三个不同读写比的配对、AIU深度平台前后点，用 `plan --suite ...` 找ID，再以 `collect --suite ... --case ID --acu ...` 输出到新的目录复测。保留源码和SDK哈希，ACU可能重放，不把其事务跨pass简单相加。

## 4. 如何从结果得到参数

### 矩阵读取

按固定slots画warp数→B/cycle，另按固定warp画slots→B/cycle。相邻多个配置连续趋平、独立重复一致、且没有spill/资源不支持，才是有效饱和平台候选。两次同配置结果一致只说明重复性。若最大可启动配置仍上涨，报告最高有效速率与“峰值未测出”，不强行填峰值。

warp加密扫描用于判断是否存在阶梯；没有中间点，不推断双簇或发射结构。纯读每步包含校验和与地址工作，平台也可能来自这些开销；用ACU区分是否TSM服务受限。普通TSM与矩阵读仍分开记账。

### 读写竞争

先查看 `matched_controls.json` 中 `balance_class`。至少有一组平衡点，以及读占优/写占优点。对每组记录T0、Tr、Tw、Tm、Tr/Tw、Tm/max、Tm/(Tr+Tw)，注明T0可能被优化，不能直接机械扣除。确认三组的真正指令工作量及上游缓存流量。没有这些证据，`shared_contention_policy`保持未定。

### AIU

固定工作集、height、block数，比较copies=1/2/4/8。平台需重复验证，指令数必须跟copies成比例。工作集变化用于区分缓存/上游供给，不是直接命中层标签。blocks>1保留整卡口径，ACU确认实际分布前不除CU数。copies阈值不是硬件队列深度，因为搬运大小、commit/wait、源带宽都可能改变平台。

## 5. 与GEMM排名反转直接相关的12组实现对照

新增固定BK的stage对照：BK16的stage2/4/8，BK32的stage2/4，BK64的stage2；每个均有AIU开启/关闭。

```bash
python gemm_calibration/sweep.py v3-gemm-routing --suite routing \
  --shape 4096 4096 4096 --dtype bfloat16 --deepgemm-root "$DEEPGEMM_ROOT" \
  --clock-mhz 1300 --clock-note '本次频率依据'
```

先保留精确数值检查，再比较热态与after_scrub耗时。MFU仍为 `2*M*N*K/(time_us*1e6*peak_TFLOPS)`，415.3344 TFLOPS仅在39CU、1300MHz、8192FLOP/CU/cycle口径下成立。

每个case已保存 `input.tir`、`device.tir`、`kernel.ppu.cc`、配置和源码哈希。对实际源码编译PASM，检查A/B各走哪条路径、寄存器、spill、矩阵读取数、MMA、同步轮数以及跨K预取。固定BK改stage用于判断额外缓冲是否兑现收益；固定stage改BK仍会同时改变指令路径和循环次数，必须结合PASM解释。

这些GEMM时间**不能直接当TSM带宽或barrier latency**。它们用于判断DSL实现是否映射正确，避免用调硬件参数掩盖错误实现。

## 6. 其他参数的补充入口与限制

- HBM/LLC/CE-L2：`python run.py board v3-bw --suite bm-bw --acu --smi-id 0`，以及 `python run.py board v3-ramp --suite bm-ramp --bm-blocks 2 16 32 64 128 256 --acu --smi-id 0`。该ramp是大工作集全卡压力测试，不是直接的CE链路测试。结合逐CE ACU活跃/流量后才能核对共享带宽池，禁止把block数当活跃CE数。
- 访存延迟：沿用supplement的global-chain，但之前的远端400cycle平台未证明LLC和HBM各自延迟；必须核对PASM依赖链、循环开销、每步地址和ACU命中。此轮没有新增已验证的bypass路径，不能承诺它能分离所有层。
- 普通shared读写/依赖：已有supplement的TSM混合与链测试；普通共享端口候选不自动适用于矩阵读/AIU。
- cast/SFU复合lowering：仍需要独立工作量审计，当前新增套件不声称覆盖它。优先完成与纯GEMM误差直接相关的前三项和12组实现对照，再处理量化算子的转换成本。

回报时区分：已测且可定参、只有有效速率下界、有测试但证据不足、尚未实现隔离测试。不要把所有项笼统写成“已校准”。
