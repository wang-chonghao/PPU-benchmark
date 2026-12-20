# 单卡校准 · 不导出内网数据

使用同目录 README 指定的镜像、驱动、设备和 20261218 种子。不要混用旧版 7afffeb 的入口和哈希。先在容器内按 README 完成独立热态计时和数值校验。下面的采集只为获得执行路径和编译证据，不能把 ACU 时间填进热态列。无须上传任何输入、日志、二进制或汇编。

## 先只试一个 GEMM

从含 model_suite 的目录运行。替换路径和可见设备号，目录必须是本次任务专用的新目录。

```bash
set -eu
command -v acu
command -v hgobjdump
python3 model_suite/test_suite.py -v
python3 model_suite/run.py check --device 0
python3 model_suite/capture.py --case glm__dense_down__bf16__t1 --device 0 --out audit-test --dry-run
python3 model_suite/capture.py --case glm__dense_down__bf16__t1 --device 0 --out audit-test
cat audit-test/glm__dense_down__bf16__t1/evidence.json
```

查看 profile_ok、reports 和 extracted。预热和实际调用沿用同一 run.py，profile_one 在预热后只圈定一次调用。独立工作目录只对采集子进程设置缓存。不要把文件名中含有目标 shape 当成选择证据。ACU 文件中需看到实际 kernel 名、顺序、grid、block 和动态共享内存。若 profile_ok=false 或报告为空，先检查 acu.log 和 run/<case>/result.json。若 extracted=0，可能走了预编译库、JIT 缓存未落盘、二进制被压缩或缓存路径未生效，先按下节处理，不能宣称已校准。

## 实际命中哪个 kernel

1. 在内网用与设备一致的 ACU 打开 trace 报告。逐次记录完整 kernel 符号，保留模板实参、grid、block、动态 TSM、寄存器和私有存储用量、实际 CU 周期。按 launch 顺序记录所有 kernel，包括清零、分片归并和临时布局转换。不要计入预热和 profiler replay 重复项。核对执行频率用同份报告的 cycles_elapsed.avg 除以 duration。
2. 查 acu.log 的编译命令和运行配置。BF16 的默认配置与 MXFP4 的 None 都需要查实际 native 分派。FP8 还需要检查型号对应的 LUT 是否命中。保留缓存中生成的源文件、编译选项、二进制与资源报告。将实际命中符号逐字匹配到 pasm/<哈希>/kernel.pasm 和 resources.txt。仅找到候选不能置 verified=true。
3. 对预编译库，用容器内 importlib.util.find_spec 定位 .so。对未压缩的 PPU 1.5 ELF 可在 model_suite 目录执行下面命令，参数换成真实库路径。压缩包或没有嵌套 PPU ELF 的情况需从 SDK 的编译或加载记录定位实际对象，严禁拿同名其他版本替代。

```bash
python3 -c 'import sys,json;from pathlib import Path;from device_artifacts import collect;print(json.dumps(collect(Path(sys.argv[1]),Path(sys.argv[2]))))' /path/to/library.so /path/to/audit-test/pasm > local-library-index.json
```

4. 检查 MXFP4 的实际特化、FP8 的缩放和分块、Sparse 的 indices/lengths 与补齐、GQA 的 split 与 combine、mHC pre 的完整 kernel 列表。注意是否启用 fast math、除法异常路径、标量读、私有空间与寄存器溢出。ACU 的分支计数与实际 PASM 不能对应时保留未校准状态。
5. 在内网运行同版本 gtsim-tile-audit，按证据包内的说明对绑定的具体 DSL 核查。采集器只输出候选，不自动认可 DSL。无需把机器数据传到外网。

## 批量采集与对照

仓库自带 [sdk_pending.csv](sdk_pending.csv)，含 380 个未绑定内核的用例和 34 个只有条件估计的用例。只做采集时直接用这份清单，不需要仿真时间表。可先加 --op bf16 等选项缩小范围。全量采集可能占较多磁盘空间，安排独占的已分配卡，按 0/8 到 7/8 分片。默认至少预留 12 GiB，每个 case 独立缓存。运行中断后已完成的 profile 会跳过，失败的条目换新目录重试。

```bash
python3 model_suite/capture.py --from-table model_suite/sdk_pending.csv --out audit0 --device 0 --shard 0/8 --dry-run
python3 model_suite/capture.py --from-table model_suite/sdk_pending.csv --out audit0 --device 0 --shard 0/8
```

如需做精度对照，再将 GTSim 结果中的 predictions.csv 放入当前目录。

```bash
python3 model_suite/compare.py results-models/card0/full --sim predictions.csv --require-all --out joined.csv
```

最后一条适用于全部用例在一张卡执行且预测行有合格热态时间的情况。分片时将所有 full 文件夹逐个作为位置参数传入。仅对基础检查器直接支持的归一化用例做对比可改用 strict.csv。失败用例不要填 0，先按 case 与 case_sha256 筛出同时有有效实测和预测的行，另存为新 CSV，保留排除清单。脚本会拒绝混用形状、源码、种子或硬件设置。
