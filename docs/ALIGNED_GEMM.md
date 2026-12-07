# 对齐手写 DSL 与实机 GEMM：显式寄存器预取版

## 结论与使用范围

本版增加 `gemm_calibration/aligned_gemm.cu`，直接使用 PPU C++/TileLang 的底层模板。
它是可编译的 **新对照实现**，不是把旧 DSL 的性能数字直接对应到原有 TileLang kernel。
旧方案的 256×256×16、8 TSM stage、8 register stage 不能只用 `num_stages=8` 表达。
在当前 16 warp、4×4 分工下，旧 DSL 还漏算了跨 warp 重复持有的操作数：

- 每 CTA 累加器 256 KiB。
- 每 K16：唯一 A+B 16 KiB，但 16 warp 的实际矩阵寄存器片段合计 64 KiB。
- 8 级操作数寄存器需 512 KiB，加累加器至少 768 KiB，超过 512 KiB/CU。
- 原 400 KiB 预算因此不能证明旧方案可由该线程布局实现。它不证明任何可能的 warp 分工都不可行。

本版保留完整矩阵计算，调整为下面可容纳的结构：

| 项目 | native 实现与新 DSL |
|---|---|
| shape | 默认 M=N=K=4096；无 split-K |
| 数据 | 分别编译 FP16 和 BF16 输入，FP32 累加/输出，row-major NN |
| CTA | 256×256；512 线程、16 warp，warp 4×4 分工 |
| Global→TSM | A/B 均 AIU；物理 K64，每次共 64 KiB |
| TSM | 两份 K64 tile，共 128 KiB |
| TSM→register→Cube | K16 microstep；显式两份寄存器片段，K64 内预取 |
| 跨 K64 | 保留 AIU completion 和 CTA barrier；没有宣称跨 K64 寄存器预取 |
| 编译资源 | 本地 hgcc 2.2.0-663c22：200 vector registers/thread，即 400 KiB/CTA；private_en=0 |

原纯 GEMM DSL 是 FP16；原 TileLang 实卡套件用 BF16。两者本版分别提供，不能把 dtype 未标注的结果混在一起。

## 内网运行（容器内，沿用已有 SDK）

不要安装 Docker、替换 SDK 或修改全局环境。使用已有 nerdctl 容器，按旧套件方法 source SDK envsetup。
`TILELANG_SOURCE` 必须指向本次实际使用的 TileLang 源码目录，含 `src/tl_templates/ppu` 和 `3rdparty/actlize/include`。

```bash
# PPU-benchmark 仓根目录；OUT 指向一个尚不存在的目录
python gemm_calibration/aligned.py --tilelang "$TILELANG_SOURCE" --out runs/aligned-gemm-v1

# 先数值校验，再计时；失败立即退出，不输出通过结果。
set -o pipefail
runs/aligned-gemm-v1/fp16/gemm 4096 | tee runs/aligned-gemm-v1/fp16/run.jsonl
runs/aligned-gemm-v1/bf16/gemm 4096 | tee runs/aligned-gemm-v1/bf16/run.jsonl
```

默认两个源码调度各运行：256×256×64/192 随机整数完整校验，4096³ 周期整数完整输出校验，
以及 4096³ 随机整数的 4096 个分散输出点和 CTA 边界点校验。每个采样输出仍计算完整 K 参考值。
输入整数、乘积与累加范围可精确表示，因此使用逐值相等，不用宽松误差掩盖错误。
大 shape 随机检查是抽样而非全量；完整检查由周期整数样本承担。本地无卡，不能声称数值校验已在硬件通过。

每个样本预热5次，7组，每组10次（小形状1次），event 计时取组均值的中位数。
当前仅提供 **热态**，没有伪装成冷态结果。计时之外的 CPU 校验不计入 kernel 时间。
记录同次运行设备信息、锁频状态、SDK/编译器版本；不要把不同频率结果合并。

## PASM 验收与对账

`aligned.py` 输出 kernel.pasm、resources.txt、compile.log、audit.json，保存源码和 binary SHA256。
自动要求每个 kernel 静态 K64 循环体包含 32 次矩阵读、64 次 MMA，两版工作量一致。
对当前实现，这个循环运行 K/64 次，每 warp 动态计数为：

- 矩阵读：32×64=2048；每条逻辑512B。
- MMA：64×64=4096；m16n16k16，FP16/BF16→FP32。
- 全卡逻辑矩阵读取：2048×512×16 warp×256 CTA=4 GiB。
- Global A+B 逻辑读：256 CTA×64 K-block×64 KiB=1 GiB；TSM 写也是1 GiB。
- 输出64 MiB；Cube FLOP=2×4096³=137438953472。

这里的 4 GiB 是指令投递的逻辑字节，不能冒充已经测出的物理 SRAM 事务量；广播实验尚未证明有可用收益。
新 DSL 暂按逻辑字节全额收费，同时保留既有端口配置，不据此修改硬件峰值。

人工继续确认：矩阵读目的寄存器是否由后续 K16 的 MMA 消费；无 private spill；A/B 都走 AIU；barrier/等待位置；
实际动态循环次数。自动计数只能排除删除/数量变化，不能代替全部依赖审计。

**关键观察：源码 `Prefetch=false` 不是“机器码无预取”。** 本地编译器也对该版本提前安排下一组矩阵读。
两版首次 MMA 前分别有9和11条矩阵读，均超过当前 microstep 所需8条。
因此实测必须称“显式预取源码”和“编译器调度源码”对照，不能提前保证显式版更快。
两版汇编调度不同，但相同的编译寄存器数并不意味着完全同一指令序列。

## 与 GTSim 配对

GTSim 仓的新 builder 为 `tests/cases/microarchitecture/ce_l2_gemm/aligned_native.py`。
指定同一 dtype，200 vregs 仅适用于当前已审计编译结果。更换 SDK 后要读取新 resource report。
该 DSL 是 tile 级近似：保留物理 K64 搬运、K16 消费、两级缓冲复用、累加依赖及 CTA 边界；
它不逐条重放 PASM，完整 K16 read completion 仍可能比编译器的 fragment 级交错保守。
不要把 DSL 与 PASM 宣称为周期级一一对应。

```bash
# GTSim 仓根目录；输出需是新文件
python tests/cases/microarchitecture/ce_l2_gemm/aligned_native.py \
  --output build/aligned-gemm/fp16.region.json --dtype float16 --vregs 200 --simulate
```

最终对照必须是上述新 native 代码、新 DSL、同一 dtype/shape。旧 k16s8 实测与旧优化 DSL 只保留为历史。
MFU = (2×M×N×K)/(hot_median_us×10^-6)/(415×10^12)，输出已按415 TFLOP/s计算百分比。
若确认同次频率对应峰值不同，使用该峰值重新计算，不修改 kernel 耗时。
