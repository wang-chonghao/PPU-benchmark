# PPU 1.5 · CE 级 L2（L1.5）旁路对照

两个独立运行的 TileLang 用例共用 [tile_definition](../gemm_calibration/gemm.py)，在 [AIU 编译步骤](../gemm_calibration/aiu_l2.py) 区分策略。固定 4096³ NN，A/B FP16、累加和 C FP32，256×256×128，2 stages，512 threads，16×16 CTA，无 split-K。

| 用例 | A / B 的最终指令 | 目的 |
|---|---|---|
| tl-l2-kp1 | vmem.aiu.ld.tsm…kp1.pref128 | 默认缓存策略对照 |
| tl-bypass-kp6 | vmem.aiu.ld.tsm…kp6.pref128 | 请求旁路，需用 ACU 确认效果 |

SDK 在预取接口将 kp6 标为 LLC_bypass_L1L2。AIU 的同名策略是否绕过 CE L2、是否同时改变其他层级，需用计数器验证。即使验证通过，结论也仅覆盖本 GEMM 的 A/B 读，C 写策略没有改变。

## 运行

沿用 [GEMM 校准环境](GEMM_CALIBRATION.md)，在已配置内网 PPU 容器的仓库根目录执行。使用同一张空闲卡和同一频率。下例假设已由 dmon 确认 1300 MHz，参数本身不锁频。每次使用新目录。

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0
out="results-l2-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
for c in tl-l2-kp1 tl-bypass-kp6; do
  python gemm_calibration/gemm.py "$c" "$out/$c" --dtype float16 \
    --clock-mhz 1300 --clock-note 'dmon 1300 MHz' --samples 7 --repeats 20
done
python - "$out" <<'PY'
import json, sys
from pathlib import Path
a,b=[json.loads((Path(sys.argv[1])/c/'result.json').read_text()) for c in ('tl-l2-kp1','tl-bypass-kp6')]
if [x['status'] for x in (a,b)] != ['passed','passed'] or [x['selected_policy'] for x in (a,b)] != ['kp1','kp6']:
    raise SystemExit('invalid pair')
if a['pair_audit']['source_sha256'] != b['pair_audit']['source_sha256']:
    raise SystemExit('source mismatch')
if a['pair_audit']['normalized_pasm_sha256'] != b['pair_audit']['normalized_pasm_sha256']:
    raise SystemExit('PASM mismatch')
for key in ('hot','after_scrub'):
    x,y=a[key],b[key]
    print(key, 'kp1 / kp6 us',x['median_us'],y['median_us'],'MFU %',100*x['mfu'],100*y['mfu'],
          'kp1 time reduction %',100*(1-x['median_us']/y['median_us']))
PY
```

先检查两次 result.json 的 integer_check 和 random_check。after_scrub 为写过 512 MiB 后的单次计时，不保证完全冷缓存。至少再反序跑一组排除温度漂移。不要用 ACU 回放时间替代无 profiler 的计时。

## 单独采集 ACU

```bash
for c in tl-l2-kp1 tl-bypass-kp6; do
  acu --clock-control none --cache-control all --profile-from-start off --set=full \
    --target-processes all -o "$out/$c-acu" \
    python gemm_calibration/gemm.py "$c" "$out/$c-profile" --dtype float16 \
    --profile-one --clock-mhz 1300 --clock-note 'dmon 1300 MHz'
done
```

1. 只看 profiler 区间内的单次 GEMM。核对 grid、block、MMA 数和 AIU → TSM 有效量一致。逻辑读量 A+B 为 256 CTA × 32 轮 × 2 × 256 × 128 × 2 B = 1024 MiB，C 写为 64 MiB。实际端口事务可能不同。
2. 对比同口径的 L2 请求、读命中量、填充量、LLC fabric 读字节、HBM 读字节和 KVD 活动。优先用字节计数，事务数须先核实粒度。不要把多次 replay 相加。
3. 若 kp1 有明显 L2 命中，kp6 的 L2 命中服务显著减少且 LLC 读量增加，支持旁路有效。L2 入口仍可能计数。若只见填充减少，需区分不分配与完全旁路。若 KVD 等也改变，不能将耗时差全归于 L2。计数无差异时仅报告策略对照，不判定 L2 无价值。

## 编译审计

TileLang 版本 cd65f13 的 T.copy 不暴露 AIU kp。脚本仅在本进程编译期间接管 hgcc.compile_ppu，用同一份 SDK 优化 IR 分别生成 kp1 和 kp6，再将所选 hgbin 返回给 TileLang。没有修改系统头文件或全局 SDK。需要 SDK 自带 hgcc、llvm-dis、llc、lld、llvm-objdump 和 ACTLIZE。若后端接口、指令格式或站点数变化，停止并检查，不回退为两个默认版本。

每次保存 aiu/ 下的 kernel.hg、两份 LLVM IR、hgbin、PASM 和 audit.json。先后两轮必须使用相同设备源码。比较两个运行目录下选中的 kp1.pasm 和 kp6.pasm 时，忽略文件名与机器编码后仅允许四条 AIU 指令的 kp 字段变化。不要拿原始 original.hgbin 直接对比 kp6，LLVM 文本往返可能改变寄存器分配。

离线验证使用 TileLang cd65f13 导出设备代码、PPU SDK 2.2.0-663c22 编译。源码 SHA-256 为 8c29c9b4dad3861ab4372e5c6f98031139fa4886b992eaafd05eb2758bb361ef，两版各 530 条反汇编指令，4 处 AIU 策略不同。未实卡运行。
