# DeepSeek V4 Pro Sparse Prefill 单卡对照

目标是复测 PPU 1.5 上缩小 TSM 占用的实验实现。**onebank 是基于平头哥 FlashMLA-for-sail 改写的专用内核，未在实卡验证。** 对照组直接调用原镜像里的 SGLang `flash_mla_sparse_fwd`，不替换镜像中的库，不安装新 wheel。

## 内网运行

在之前跑五模型套件的同一容器内，进入仓库根目录，使用空闲的 PPU 1.5 单卡。使用逻辑设备编号，保持与原测试相同的频率、设备可见性和电源设置。测试时关闭 profiler。输出目录必须是新目录。

```bash
git pull --ff-only origin main
bash sparse_prefill/board.sh results_sparse_01 0
```

第二条命令在仓库更新后可以完全离线执行。脚本只编译一次，先跑 128 行，再跑 1024 行。每档先校验再计时。若 Graph 捕获不受支持，可以单独用新目录执行以下命令，两种实现一起改用 event，不要和 Graph 数据混报。

```bash
bash sparse_prefill/board.sh results_sparse_event_01 0 event
```

- 环境沿用 [model_suite/sources.json](../model_suite/sources.json) 中的 `inference-xpu-pytorch-opt:v1.0.0_dev_177be136_20261218_141118`，要求容器内可用 PyTorch、SGLang 1.0.0、FlashMLA、hgcc 2.2.2-eda543、hgobjdump 和宿主 C++17 编译器。
- 脚本核对输入生成代码、用例哈希、SGLang 入口源码和实验内核的机器指令。入口源码哈希不能验证完整的镜像，请使用锁定镜像。
- [build.sh](build.sh) 解包离线头文件，生成独立的 `onebank.so`，直接对该库反汇编。[audit.py](audit.py) 核对指令字节、192 VReg、零栈及矩阵、搬运等静态指令数。若失败，先检查 `build/compiler.txt`、`build/build.log` 和 `build/audit.json`。不要跳过检查或修改期望哈希。
- 需要排查单个用例时可独立执行，输出文件不能已经存在。

```bash
python3 sparse_prefill/bench.py --device 0 --rows 1024 \
  --build results_sparse_01/build --out results_sparse_01/recheck.json
```

## 两组算什么

用例为 `v4__attention__sparse__q1024_kv8192_r0`，短用例仅把 Q 的序列长度改为 128。直接复用 [model_suite/operators.py](../model_suite/operators.py) 的输入生成器和官方入口，同一批输入分别交给两个实现。随机种子为 20261218。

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
- 与原五模型套件一致，官方接口以 Y 为对照。官方 Y 对 CPU、实验 Y 对 CPU、实验 Y 对官方 Y 均逐元素检查，绝对容差 0.003、相对容差 0.025。实验内核的两项辅助输出另与 CPU 比较，绝对和相对容差均为 0.0001。遇到非有限值或超差立即停止，保留失败记录。
- 默认各预热 5 次，每个 Graph 录制 50 次调用，收集 11 个 event 样本，每个样本除以 50，报告中位数。Graph 回放前将输出置为 NaN，检查回放与最终输出和计时前的结果完全一致。编译、准备输入、图捕获和 CPU 校验均在计时区间外。
- 可在仅安装 PyTorch 的机器上运行 `python3 sparse_prefill/test_cpu.py`，验证参考计算和错误检出逻辑。该测试不执行设备内核。

## 返回结果

查看 `q128.json` 和 **`q1024.json`**。只需回传各自的以下汇总项，无需上传原始输入或机器环境日志。

| 字段 | 含义 |
| --- | --- |
| status、timing、case_sha256 | 是否通过、计时方式、用例标识 |
| accuracy | 每组比较的元素总数、最大绝对误差、超差数、非有限值数 |
| official.hot_median_us、onebank.hot_median_us | 同一张卡的官方与实验热态时间，单位 µs |
| speedup | 官方耗时 ÷ 实验耗时，大于 1 表示实验版更快 |
| onebank_max_ctas_per_cu | SDK 查询的最大可驻留 CTA 数，实际同时运行的数量需要另行采集 |

如果出现失败，返回当前档位的 error、accuracy 或编译失败日志末尾即可。失败结果不能计入加速比。

## 来源

- [平头哥 FlashMLA-for-sail WIPC 源码](https://github.com/t-head/FlashMLA-for-sail/blob/eb08e66f535d2bf0c44630a9692e75cbecc59cfc/csrc/ppu/prefill/sparse/sparse_prefill_wipc.cuh) 提供 QK、Softmax、PV 和存储辅助函数。上游公开实现与镜像内的二进制可能不同，所以官方计时直接使用镜像。
- [actlize](https://github.com/t-head/actlize/tree/0146d9e9462e38da4f455df1f71eae96465c45ff) 提供矩阵和布局模板。
- `headers.zip` 仅收录编译所需的开源头文件、许可证和最小宿主声明。许可证位于包内的 `flash/LICENSE` 和 `act/LICENSE.txt`，各文件原有的版权声明保留。未打包 SDK、镜像或预编译设备库。
