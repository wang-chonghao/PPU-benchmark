# PPU 1.5 · Sparse Decode 历史 KV 读取布局 A/B

目标是隔离历史 Gather。AoS 每个 token 紧接 256 B KV 与 32 B Scale，SoA 在 16,384 行的池内先放连续 KV，再放连续 Scale。按 FlashMLA hs64 压缩历史读取方式，每 CTA 512 个线程处理 128 行，每行 4 个线程分担，每线程 8 次 8 B KV 和 8 次 1 B Scale。输入是相同的确定性字节，输出是每线程 64 位校验值。两种布局对同一 CPU 参考逐线程检查。不计重排、量化、反量化、窗口、QK、PV、合并核或真实写入 KV Cache 的开销。此包仅验证读取，不能当作完整 Attention 时间。

## 在内网运行

使用空闲 PPU 1.5 单卡，沿用之前 1300 MHz 锁频环境，记录实际频率。需要 SDK 2.2.2-eda543 的 hgcc、hgobjdump、运行库，以及 Bash 和 Python 3.8+。不需要 NumPy 或模型权重。从仓库根目录运行默认测试

```bash
cd sparse_decode_layout
python3 run.py --out results
```

默认重新编译并核对两边访存指令、偏移、顺序、寄存器和栈。已在无卡 SDK 容器通过 python3 run.py --check-only。参考编译结果为 40 VReg、96 SReg、栈 0，每线程 1 次索引读取、8 次 b32x2 读取、8 次 b8 读取和 1 次 b32x2 写。若检查失败，请保留 build 下的版本、资源、汇编文件。

默认用 TopK=512、均匀随机与集中分布 σ=32、三个种子、两档池数、两种计时，共 24 组。每组 31 次配对，交替先测 A 或 B。每个独立池 4.5 MiB，使用相同索引、不同地址。pools=1 对应单请求的历史读取，pools=64 放大并行度，不代表原始单请求。hot 先预热再用单张 Graph 连跑 100 次取单次均值。scrub 在 event 前写 256 MiB 后只跑一次，可能含明显启动噪声，不保证绝对冷态。输出目录必须是新目录。

如需覆盖所有 75 组索引，在 sparse_decode_layout 目录执行

```bash
python3 run.py --full --out results_full
```

请回传 results/summary.csv、audit.json 及实际频率。aos_us 和 soa_us 为各自中位数，saving_pct 为 100 × (1 − SoA/AoS)，正值表示 SoA 更快。paired_delta_us 是配对差的中位数，paired_mad_us 是差值的中位绝对偏差。差值小于波动或换种子后方向不稳时，保留原始日志，先不下加速结论。

## ACU 复核

单独采集，不把 profiler 时间混入 Graph 计时。以下为单池、种子 17，profile_a 与 profile_s 仅在采集窗口内执行一次对应布局。切换到 64 池时修改 512 后面的 1 并更换输出文件名。

```bash
set -eu
for sigma in uniform 32; do
  for mode in profile_a profile_s; do
    out="acu_${sigma}_${mode}"
    acu --clock-control none --cache-control all --profile-from-start off --set=full --target-processes all -o "$out" ./build/gather "indices/k512_${sigma}_17.bin" 512 1 1 1 "$mode"
    acu -i "$out.acurep" --page raw --csv --csv-file "$out.csv"
  done
done
```

关注实际 cycles、KVD 读取请求/事务、L1.5 来自 KVD 的读事务、LLC 和 HBM 读取字节。索引也会贡献读流量。重点对比同条件下两边差值，区分读请求减少和 HBM 字节减少。ACU 的实际频率由同次 elapsed cycles 除以 duration 得到。
