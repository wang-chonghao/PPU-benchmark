# DeepSeek V4 Pro Sparse Prefill 单卡对照

在 PPU 1.5 上分别检验增加可驻留 CTA 数的收益、消除 KV 二次读取的收益。onebank 和 carry 都是基于平头哥 FlashMLA-for-sail 改写的专用内核。 对照组直接调用原镜像里的 SGLang `flash_mla_sparse_fwd`，不替换镜像中的库，不安装新 wheel。

## 内网运行

在之前跑五模型套件的同一容器内，进入仓库根目录，使用空闲的 PPU 1.5 单卡。使用逻辑设备编号，保持与原测试相同的频率、设备可见性和电源设置。测试时关闭 profiler。输出目录必须是新目录。

```bash
git pull --ff-only origin main
bash sparse_prefill/board.sh results_sparse_02 0
```

第二条命令在仓库更新后可以完全离线执行。脚本分别编译两个动态库，先跑 128 行，再跑 1024 行。每档先校验再计时。若 Graph 捕获不受支持，可以单独用新目录执行以下命令，四组一起改用 event，不要和 Graph 数据混报。

```bash
bash sparse_prefill/board.sh results_sparse_event_02 0 event
```

- 环境沿用 [model_suite/sources.json](../model_suite/sources.json) 中的 `inference-xpu-pytorch-opt:v1.0.0_dev_177be136_20261218_141118`，要求容器内可用 PyTorch、SGLang 1.0.0、FlashMLA、hgcc 2.2.2-eda543、hgobjdump 和宿主 C++17 编译器。
- 脚本核对输入生成代码、用例哈希、SGLang 入口源码和实验内核的机器指令。入口源码哈希不能验证完整的镜像，请使用锁定镜像。
- [build.sh](build.sh) 解包离线头文件，生成 `onebank.so` 和 `carry.so`，直接对两个库反汇编。[audit.py](audit.py) 核对指令字节、192 / 240 VReg、零栈及矩阵、搬运等静态指令数。若失败，先检查 `build/compiler.txt`、`build/*.build.log` 和 `build/audit.json`。不要跳过检查或修改期望哈希。
- 需要排查单个用例时可独立执行，输出文件不能已经存在。

```bash
python3 sparse_prefill/bench.py --device 0 --rows 1024 \
  --build results_sparse_02/build --out results_sparse_02/recheck.json
```

## 四组对照

| 报告字段 | 每 CTA 申请 TSM | 预计最大 CTA/CU | 每 CTA 逻辑 KV 读取 |
| --- | ---: | ---: | ---: |
| official | 由镜像决定 | 未查询 | 官方入口 |
| onebank | 88 KiB | 2 | 256 KiB |
| onebank160 | 160 KiB | 1 | 256 KiB |
| carry | 120 KiB | 2 | 128 KiB |

**驻留对照**　onebank 和 onebank160 使用同一份 onebank.so、同一设备函数、同一组输入输出地址和 256 线程。函数动态 TSM 上限统一设为 160 KiB，启动时只改变动态申请量。160 KiB 档额外的 72 KiB 不参与读写。SDK 查询也传入相应申请量。若首轮 88 KiB 耗时明显偏离之前的 61.0 / 358.7 µs，先核查频率、卡负载和计时模式。

**KV 复用版本**　[carry.cu](carry.cu) 用 96 KiB 放置两块各 64 KiB 的 KV，第二块写入前先把第一块将被覆盖的后 32 KiB 分片读入寄存器。随后直接用保留的分片和 TSM 中的 KV 做 PV。其余 24 KiB 用于概率、行状态及对齐。与 onebank 比较时还改变了寄存器压力和执行顺序，不能把全部差值归因于 KV 流量。表中逻辑读取量与 HBM 实际流量有区别。

## 负载

用例为 `v4__attention__sparse__q1024_kv8192_r0`，短用例仅把 Q 的序列长度改为 128。直接复用 [model_suite/operators.py](../model_suite/operators.py) 的输入生成器和官方入口，同一批输入分别交给四组实现。随机种子为 20261218。

| 张量 | 形状 | 类型 |
| --- | --- | --- |
| Q、输出 Y | [S, 128, 512] | BF16 |
| 共用的 KV | [8192, 1, 512] | BF16 |
| 每行 KV 索引 | [S, 1, 128] | int32 |
| 有效长度 | [S]，全部为 128 | int32 |
| 注意力 sink | [128] | FP32 |
| 最大分数和 logsumexp | 各 [S, 128] | FP32 |

每行选择 128 个有效的滑窗位置，缩放系数为 1/√512。仅支持这两档 r0，禁止无效索引、变长、额外压缩池或 FP8。实验内核利用长度恒定的条件省去动态长度分支。

[onebank.cu](onebank.cu) 每个 CTA 处理一个位置的 64 个 Q 头，256 线程，动态 TSM 88 KiB。Q 从 TSM 读入寄存器后，原来的 64 KiB 空间循环用于两个 KV 分块。先做两次 QK 和在线 Softmax，将概率保存在 TSM，随后为 PV 重新读取两块 KV。这里用额外 KV 读取换取更低的 TSM 占用。1024 行共 2048 个 CTA。不能仅凭占用下降就判定加速。

## 精度与计时

- [bench.py](bench.py) 用 CPU FP32 分批计算全部输出。每行得分为 Q × Kᵀ / √512，输出按拼接 sink 后的 Softmax 前 128 项乘 V。行最大值与 logsumexp 均不含 sink。
- 与原五模型套件一致，官方接口以 Y 为对照。官方 Y 对 CPU、实验 Y 对 CPU、实验 Y 对官方 Y 均逐元素检查，绝对容差 0.003、相对容差 0.025。onebank160 的三项输出须与 onebank 完全相等。onebank 和 carry 的两项辅助输出另与 CPU 比较，绝对和相对容差均为 0.0001。遇到非有限值或超差立即停止，保留失败记录。
- 默认各预热 5 次，每个 Graph 录制 50 次调用，收集 11 个 event 样本，每个样本除以 50，报告中位数。Graph 回放前将输出置为 NaN，检查回放与最终输出和计时前的结果完全一致。编译、准备输入、图捕获和 CPU 校验均在计时区间外。
- 可在仅安装 PyTorch 的机器上运行 `python3 sparse_prefill/test_cpu.py`，验证参考计算和错误检出逻辑。该测试不执行设备内核。

## 返回结果

查看 `q128.json` 和 **`q1024.json`**。只需回传各自的以下汇总项，无需上传原始输入或机器环境日志。

| 字段 | 含义 |
| --- | --- |
| status、timing、case_sha256 | 是否通过、计时方式、用例标识 |
| accuracy、carry_accuracy、control_equal | 两套精度检查和两档 onebank 输出一致性 |
| official、onebank、onebank160、carry 下的 hot_median_us | 四组热态中位耗时，单位 µs |
| onebank_max_ctas_per_cu、onebank160_max_ctas_per_cu、carry_max_ctas_per_cu | SDK 查询的最大可驻留 CTA 数，实际同时运行数量需要另行采集 |
| control_valid、speedup_1_to_2 | 仅当两档输出一致、88 / 160 KiB 上限分别为 2 / 1 时，给出 T160 ÷ T88。否则为 false 和 null |
| speedup_carry_vs_onebank | T88 ÷ Tcarry |
| 各实验组的 vs_official | T官方 ÷ T实验。保留原 speedup 字段对应 onebank |

比值大于 1 表示有收益。优先比较同轮 Q1024 的 speedup_1_to_2 与 GTSim 预测约 1.78 倍的差距。若明显偏低，可进一步采集实际活跃 CTA、Warp 和等待计数。单独看 carry 能否同时超过 onebank 和官方版本。

若 status 为 failed，回传 error、accuracy、carry_accuracy 或出错的编译日志末尾。脚本会尝试另一档 Q 并以非零状态退出。失败记录不计入整体比较。若 status 为 ok 但 control_valid 为 false，仅报告耗时，不推断驻留收益。

## ACU 单次调用采集

在仓库根目录使用 [profile_sparse.sh](../profile_sparse.sh)，沿用上一次四组精度检查通过的容器、逻辑设备编号及 build 目录。以下示例用逻辑设备 0，最后两个参数为 Q 行数和独立采集轮数。每次指定新输出目录。

```bash
bash profile_sparse.sh results_sparse_02/build 0 acu_sparse_q1024 1024 2
bash profile_sparse.sh results_sparse_02/build 0 acu_sparse_q128 128 2
```

脚本复核两份库的审计记录，四组分别预热 20 次，仅在 profiler start/stop 之间调用一次。每档默认得到 8 份 .acurep、对应的原始 CSV 和日志。检查报告中的目标 kernel、动态 TSM 和实际频率。不要累加 ACU replay 的多个 pass。性能基准仍使用 board.sh 的 Graph 热态中位数。若缺少 build 目录或只有旧版 onebank.so，请先按上文执行 board.sh。

## 来源

- [平头哥 FlashMLA-for-sail WIPC 源码](https://github.com/t-head/FlashMLA-for-sail/blob/eb08e66f535d2bf0c44630a9692e75cbecc59cfc/csrc/ppu/prefill/sparse/sparse_prefill_wipc.cuh) 提供 QK、Softmax、PV 和存储辅助函数。上游公开实现与镜像内的二进制可能不同，所以官方计时直接使用镜像。
- [actlize](https://github.com/t-head/actlize/tree/0146d9e9462e38da4f455df1f71eae96465c45ff) 提供矩阵和布局模板。
- `headers.zip` 仅收录编译所需的开源头文件、许可证和最小宿主声明。许可证位于包内的 `flash/LICENSE` 和 `act/LICENSE.txt`，各文件原有的版权声明保留。未打包 SDK、镜像或预编译设备库。
