# PPU 1.5 单卡算子基准 · 五模型

目标是在同一镜像内测量一次算子调用的热态时间，再按同一输入、同一实现与 GTSim-tile 对照。每个用例独立运行，不下载权重。这里只覆盖文本模型的部分热点算子，不能把测试时间相加作为整模型推理时间。

- [shapes.csv](shapes.csv) 有 486 行用例。每行给出模型、算子、场景、镜像内函数、所有输入和主输出形状、dtype、关键参数。计数含不同形状、精度和同形状跨模型复测。
- [sources.json](sources.json) 锁定镜像、模型配置 revision、配置哈希、维度和 28 个源码文件的 SHA-256。内网直接使用镜像自带的 SGLang、扩展和编译器。
- [operators.py](operators.py) 是可执行的单卡调用和独立参考计算。[catalog.py](catalog.py) 产生测试清单。实测调用镜像里的原函数。原模型类、算子实现与关联配置由脚本从容器导出到本地日志，避免跨镜像复制同名模块导致版本错配。

[SDK 汇编校准与内核采集](SDK_CAPTURE.md) 单独执行，不混入热态计时。

## 给内网执行人员

使用已分配的 PPU 1.5 真武 M890P 单卡容器，39 CU，144 GiB 级，torch.cuda 兼容能力 (8,9)。SDK 2.2.2-eda543，SGLang 1.0.0，DeepGEMM 1.1.0+v1.2.0.ppu2.2.2，sglang-kernel 0.4.11。最终层覆盖了中间层的 0.5.23，Attention 入口在 srt/hardware_backend/sail 下。固定 2026-12-18 查到的开发镜像。

```text
egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun-tmp/inference-xpu-pytorch-opt:v1.0.0_dev_177be136_20261218_141118
sha256:766ff20a472f5eb7b830934cea112d8c5f0f768e4a1b0cb55030d75aeb6d74bf
```

1. 请平台按上面的 manifest digest 核对或同步镜像。沿用平台的 nerdctl、驱动和设备映射，所有测试都在容器内执行。不要安装 Docker、覆盖镜像里的包或改公共机器频率。镜像可以在内网重命名，记录实际引用和 digest。脚本校验 Python 源码和 SGLang 版本，无法在容器内独立验证整个镜像 digest。[阿里云环境说明](https://help.aliyun.com/zh/document_detail/3173705.html) 可参考部署方式，具体版本以本页锁定值为准。
2. 只需将本目录完整带入容器，进入它的上一级，确保结果目录和编译缓存可写。执行 `ppu-smi`，核对分配到的物理卡和容器逻辑编号。以下假定两者都是 0。如果分配到物理卡 5 且容器内仅可见这张卡，就用 `5 0`。
3. 运行下面的命令。默认走一张卡、一个进程、顺序执行。结束后检查 summary 和 clocks.log，保持原始结果在内网。

```bash
python3 model_suite/test_suite.py -v
bash model_suite/board.sh results-models/card0 0 0
python3 model_suite/compare.py results-models/card0/full --require-all --out results-models/all.csv
```

board.sh 会采集环境和时钟，核对源文件，先跑覆盖五模型全部入口的 18 项冒烟，再独立跑 486 项。若冒烟全部失败，检查版本和设备后再跑。部分失败会继续测试，最终返回非零。检查 `full/summary.csv` 的 status、error 和各项 result.json 内的 trace。中断后用同一命令重试，已成功的用例不会重跑。若修改代码、镜像或参数，换新目录。若后端导致进程崩溃，单独隔离对应 op，保留 started 状态和日志，切勿把失败记成 0 µs。

有八张**已分配**的空卡时，可分别在每张卡的容器里运行一条分片命令。最后一个参数从 0/8 到 7/8，第二、三个参数依照各容器映射填写。每个进程只测单卡，输出写到独立子目录。下例在卡 0 和卡 1 的单卡容器分别执行，卡 2 至 7 同理，待八份 full 目录都齐后再合并。不要把 smoke 和 full 混在一起。

```bash
bash model_suite/board.sh results-eight/card0 0 0 0/8
bash model_suite/board.sh results-eight/card1 1 0 1/8
python3 model_suite/compare.py results-eight/card*/full --require-all --out results-eight/all.csv
```

### 单卡复测 18 项

在原来的单卡容器中执行。先列出清单，再用新的输出目录运行。最后一个参数是容器内的逻辑设备号，默认 0。

```bash
bash model_suite/retry18.sh --list
bash model_suite/retry18.sh results-models/retry18 0
```

- V4 Pro 和 V4.1 Flash 各跑 4 个 mHC Pre、4 个 mHC Post 和 1 个 hidden FP8 量化（t1024）。脚本沿用原 Graph 计时参数。查看新目录下的 `summary.csv` 和各用例的 `result.json`。
- mHC 调用期间将 TP 和 Attention CP 设为 1，给对称内存分配器提供单卡组的大小。退出时恢复原上下文，不模拟多卡通信。
- 对这两个 FP8 用例，原校验失败后只复核接近舍入中点、差值恰为 2⁻⁹ 的小值。用输入独立重算 `amax × (1/448)`，要求相应组的 scale 完全一致，且同一种计算路径能解释所有失败点。随后重新执行完整输出和 scale 校验。通过复核的点在 `check`、`graph_check` 或 `final_check` 下记录 `fp8_boundary_review`，便于与原本直接通过的样本区分。
- 用例哈希和输入生成规则保持不变。运行器代码已更新，不能在旧目录上使用 `--resume`，也不能把复测目录当作旧结果的另一个分片。用用例名和 `case_sha256` 核对，只补充原失败且本次状态为 `ok` 的记录。

### 单独核对实现或复测

```bash
python3 model_suite/run.py list --model v41 --op sparse
python3 model_suite/run.py check --export-sources evidence/sglang-source
python3 model_suite/run.py run --suite smoke --out evidence/smoke
python3 model_suite/run.py run --case v41__q_b__fp8__t256 --out evidence/one
python3 model_suite/run.py run --model kimi --op mx4 --out evidence/kimi-mx4
```

导出目录需尚未创建。打开 `evidence/sglang-source/index.json` 查询函数文件和行号，在 `sglang/srt/models/` 查看原模型。自动脚本将同样的内容保存在 `log-*/sources/`。只在内网使用这些文件。无卡离线核对可用 `python3 model_suite/run.py check --source-root evidence/sglang-source/sglang`，只查哈希和符号，跳过设备检查。

## 单卡形状与实现范围

模型维度取自下列固定 revision 的 config.json。配置通过镜像站获取，仓库、revision 和原配置哈希见 sources.json。T、上下文和路由负载由本套件选择。统一 TP=1，不把维度除以 8。T 选 1、32、256、1024，表示一次投影的有效 token 行数。MoE 的 M 取同样四档，表示已路由给一个本地专家的行数，G=1，不包含 dispatch、combine 或专家间通信。线性层记为 X[M,K] × W[N,K]ᵀ → Y[M,N]。权重采用固定种子的合成数据。

| 模型与配置 | 编号 | 实现入口（sglang/srt/models/） | 单卡示例，K → N | 用例 |
|---|---|---|---|---:|
| [DeepSeek V4 Pro 0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/blob/72e1d3230f6c080a530b0a1d46f8eb4602340597/config.json) | v4 | deepseek_v4.py | Q up 1536 → 65536，专家 gate+up 7168 → 6144 | 121 |
| [DeepSeek V4.1 Flash 1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json) | v41 | deepseek_v4.py，配置转换见 srt/configs/deepseek_v41.py | Q up 1280 → 32768，专家 gate+up 5120 → 4608 | 121 |
| [Qwen3.5 397B A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/8472618112abcbd45acbcdc58436aff4233c23f7/config.json) | qwen | qwen3_5.py | 含门控 QKV 4096 → 17408，GDN QKVZ 4096 → 20480 | 96 |
| [GLM-4 32B 0414](https://huggingface.co/zai-org/GLM-4-32B-0414/blob/077b5c2f5c43bd3239fd605a0600229e8facbd4a/config.json) | glm | glm4.py | QKV 6144 → 6656，FFN gate+up 6144 → 46080 | 28 |
| [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/config.json) | kimi | kimi_k3.py | KDA QKVG 7168 → 49152，latent 专家 gate+up 3584 → 6144 | 120 |

### 哪些数字可以直接对照

- **线性层**。直接调用镜像中的 DeepGEMM 入口。180 个 BF16、132 个 FP8、32 个 MXFP4 用例。FP8 用 E4M3 和 FP32 缩放，X 每行沿 K 每 128 个数一个 scale，W 每 128×128 块一个 scale。MXFP4 将两个 E2M1 数打包成一个字节，32 个数共享 E8M0 缩放，两个 scale 打包为 uint16。输入准备和离线权重排布不计时。BF16 专家用单次 dense GEMM，MXFP4 专家用 grouped nopad。独立投影、合并投影、不同精度属于对照方案，各自单列。服务端可能选择其他融合、量化或通信路径，不能据此声称每条路径都是 checkpoint 的默认执行结果。
- **DeepSeek**。覆盖 mHC Pre、Post、Sinkhorn、量化、稀疏 prefill 等。mHC 为 4 路，执行 20 次 Sinkhorn 迭代。稀疏注意力取长度 8192 上下文末尾的 128 或 1024 行。Pro 用 128 个 Q 头，Flash 用 64 个，D=512，共享 KV。滑窗 128，压缩比 Pro 为 0/4/128，Flash 为 0/1/2。合成索引取最近的有效压缩位置，尾部填 -1，另传有效长度。这个测试从索引已经给定处开始，不包括压缩器、选 TopK 和 paged decode。可用 catalog.indices(case) 复现逐行地址顺序。
- **Qwen 与 GLM**。GQA 调用 varlen causal FlashAttention，B=1，Q/KV 长度为 1/8192、128/128、1024/1024、256/8192。Qwen 为 32/2 头、D=256，GLM 为 48/2 头、D=128。Q=1 用连续 KV，不包含页表调度。Qwen 的 GDN 和 Kimi 的 KDA、MLA 只测相关投影、归一化等，未覆盖完整递归状态更新或 MLA 核心。
- **验证边界**。独立 FP32 参考对 GEMM 取首、中、尾等最多 4×4 个输出，注意力取最多 4 行所有头，其他项目比对全部主输出。检查主输出尺寸、类型、浮点有限性和误差，容差见 operators.validate。稀疏注意力只比对 O。API 内部产生的额外输出和多次 kernel 发射都在计时范围内。源码签名只能确认入口版本，做 GTSim 对照前仍要核对实际 kernel、布局、数据类型和发射次数。

## 计时与精度比对

默认启用 SGLANG_ENABLE_JIT_DEEPGEMM=1，关闭一次性预编所有 M，仍按实际形状预热。每项先在侧流调用并检查，预热 5 次，捕获 50 次相同调用，预回放一次。每个样本用设备 event 计量一轮 Graph replay，再除以 50。取 11 个样本中位数 hot_median_us，最后再次验算。warmup 和正确性检查都在计时外。时间代表热态一次 API 调用，可含多个 kernel 和设备调度开销，不代表冷态单发或单条指令。若 Graph 不支持，可以指定 `--timing event` 另存目录复测，含主机发射间隔，不与 Graph 混合。脚本不会在失败时自行切换后端或计时方式。

- 查看各卡 `full/run.json`、`full/用例名/case.json`、`result.json` 与 `summary.csv`。JSON 记录样本、输入 stride、输出精度、误差或异常。记录实际卡频率。若 clocks.log 缺失、降频、混跑，或 mad_pct（中位绝对偏差/中位数）超过 5%，单独复测，保留两次结果。不要把所有 ACU 时间统一乘 900/1300。
- 拷贝 all.csv 为 predictions.csv。只为已经核过实现的行填入 gtsim_tile_us。一个调用中有多个串行 kernel 时填总时长，有重叠时填对应时间跨度。保留 case 与 case_sha256。缺预测留空。键包含 shape、dtype、镜像、输入生成和种子，防止不同版本误拼。尚未提供 GTSim 预测值。
- `python3 model_suite/compare.py results-models/card0/full --require-all --sim predictions.csv --out results-models/paired.csv`。程序按用例校验并合并，另写 paired-stats.csv，按模型和 op 给出有效配对数量、MAPE、中位绝对百分比误差和平均有符号误差。误差 = (仿真/实测 − 1) × 100%，精度 = 100% − |误差|，不截断。分母为验证通过的热态中位数。全量检查覆盖 486 项硬件清单，配对数另计。同形状不同模型也各计一次。推荐优先看分组结果。
- 对误差大的项单独采集 ACU。以下只采预热后的单次 API 调用，另写结果，不作为热态时长。用同一报告的 elapsed cycles / duration 判断实际频率，并核对真实 kernel 符号、grid、读写事务和 SDK 汇编。没有 ACU 可先跳过这步。

```bash
mkdir -p evidence
acu --clock-control none --cache-control none --profile-from-start off --set=full --target-processes all -o evidence/q_b \
  python3 model_suite/run.py run --profile-one --case v41__q_b__fp8__t256 --out evidence/profile-q_b
acu -i evidence/q_b.acurep --page raw --csv --csv-file evidence/q_b.csv
```
