# llm-roofline-bound 实施计划

## 定位

给定 **模型 × 硬件 × 部署参数 × 负载**，输出可证明的**理论下界**，以及（可选的）**估算值**：估算值等于下界除以用户提供的效率系数。

首个支持的组合是 GLM-5.3 × NVIDIA H20-3e。要支持其他组合，只需新增"模型结构组件"或"硬件规格文件"，不改核心代码。

## 两条设计原则

1. **能通过理论计算精确确定的值，都尽量算进来。**
2. **估算值和需要用户提供的值都明确标注，不给出容易误解的结果。**

### 确定性级别

每个输出都是一个 `Quantity`，同时携带数值、单位、级别、界的方向、区间和来源。

| 级别 | 含义 | 例子 |
|---|---|---|
| EXACT | 只做算术，输入是 config 和规格，不含任何假设 | 参数量、KV/token、FLOPs、通信字节数 |
| EXPECTED | 在明确的统计假设下取精确期望，同时给出上下界 | MoE 被触及的专家数、MTP 期望接受长度 |
| BOUND | 在已声明的假设下可证明成立的不等式，带方向 | `TTFT ≥ x`、`吞吐 ≤ y` |
| ASSUMED | 理论推不出、必须由用户提供的建模输入 | 引擎预留显存、激活值 workspace |
| ESTIMATE | 下界乘以用户提供的效率系数 | `TPOT ≈ 18 ms` |

以下规则由代码强制执行，不靠使用者自觉：

- 运算结果的级别等于输入中最弱的那个，无法人为调高。
- 界的方向按代数规则传递。方向无法确定的组合会直接报错，例如 `lower − lower`、`lower + upper`。
- ESTIMATE 不能带界的方向，因为它是一个猜测，不是界。
- JSON 输出里不允许出现裸数字。
- 显示的有效数字随级别递减：EXACT 保留完整精度，BOUND 保留 3 位，ESTIMATE 保留 2 位。
- 每个输入都记录来源和可信度（Trust）：
  - DEFINITION（定义常数）
  - PUBLIC_CONFIG（公开的模型配置）
  - OFFICIAL（厂商官方规格）
  - THIRD_PARTY（第三方来源）
  - USER（用户提供）
- ASSUMED 和 ESTIMATE 类输入**默认为空**。用户没有提供时，依赖它们的输出不计算，只提示需要哪个参数。
- 不支持的结构或参数一律报错，不做近似；传入但没有生效的参数会给出警告。

## 架构

```
ModelSpec + 部署参数 + 阶段(prefill chunk / decode batch / ctx / MTP)
        │  arch 组件(attention: MLA/DSA/GQA; ffn: dense/MoE; MTP)生成算子
        ▼
OpGraph = [Op, ...]      ← 核心中间表示(IR)，每个算子有 FLOPs、读写字节数、计算精度、形状
        ├─ memory  显存：权重、KV、KV 池、最大并发
        ├─ bounds  Σ max(flops/peak, bytes/BW) → TTFT_min / TPOT_min / 吞吐上限 / 最少卡数
        ├─ estimate 按算子类别分别设效率系数（由用户提供）
        ├─ report  文本 / JSON，按级别分区
        └─ plot    roofline 图，每个算子一个点
```

- **模型侧**：HF config 由 parser 按 `architectures` 字段分发，再拼装结构组件。新增一个模型 = 写一个 parser，必要时补结构组件。
- **硬件侧**：纯数据驱动（TOML），每个字段都要附来源；精度回退顺序为 fp4 → fp8 → bf16。
- **引擎侧**：`EngineProfile` 描述显存语义和权重吸收方式。第一版只提供通用默认值。

## 计算范围

**EXACT**
- 逐张量的参数量，和 safetensors header 逐张量对齐；fp8 block scale 的精确字节数
- 按 TP、PP、EP 切分到每张卡的分片，被复制到每张卡的张量单独列出；vocab 按 TP 对齐后的 padding
- KV/token，分项列出：主 KV、DSA indexer key、MTP 层 KV、KV scale；按分页 block 取整后的实际占用
- 拓扑合法性检查：`heads % TP`、`experts % EP`、PP 分层
- 逐算子的 FLOPs 和字节数；attention pairs 做离散精确求和（`S(S+1)/2`），分块 prefill 逐块累加
- 算术强度、各精度的 ridge point、临界 batch B*（decode 从访存受限转为计算受限的点）
- 通信字节数：TP all-reduce、EP all-to-all、PP 激活传递；PP 气泡比例

**EXPECTED**
- MoE 被触及的专家数：期望 `E(1-(1-k/E)^B)`，上下界 `[ceil(kB/E), min(E, kB)]`
- MTP 期望接受长度：`1 + Σ Π p_j`

**BOUND**
- TTFT_min、TPOT_min（含 MTP 和不含 MTP 两组），单副本吞吐上限，QPS 上限
- 给定 SLA 时可行的 batch、上下文、并发区间；所需最少卡数；成本下界（需要用户提供单价）

**不算 EXACT 的，必须由用户提供（ASSUMED）**：引擎预留显存、CUDA graph 占用、激活值 workspace、碎片、通信延迟项、kernel launch 开销。

**下界依赖的假设**，写入 `assumptions.md`：
- 使用峰值算力和峰值带宽
- 计算和访存完全重叠
- 算子融合、launch 开销、tile 量化损失都计为 0
- 不考虑排队

## 里程碑

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | `Quantity`（级别、方向、区间、来源）；硬件规格及其校验；CLI 骨架；CI；合规扫描 | ✅ |
| P1 | GLM-5.3 config 解析；结构组件 MLA、DSA、MoE、MTP；显存 EXACT 项和界；safetensors 逐张量对齐 | ✅ |
| P2 | OpGraph（从 P1 移到这里）；decode、prefill、MTP 下界；临界 batch；精确 pairs；MoE 和 MTP 期望；`docs/assumptions.md` | ✅ |
| P3 | 按引擎建模 KV 布局（SGLang DSA fp8）；解析 SGLang 启动命令；running-request 上限；持续吞吐和 QPS 上界；SLA 可行区间；最少卡数；成本下界；中英文报告（`--lang zh`） | ✅ |
| P4 | roofline HTML 图（`--roofline-out`）；`calibrate` 和 `bounds --estimate`（校准数据只存在用户本地） | ✅ |
| P5 | 文档（formulas、assumptions、sources）；README；发布前合规扫描 → 仓库改为公开 | ✅ 2026-11-01 公开 |
| P6 | 第二个组合：Qwen3-32B（GQA 稠密）× H100 SXM，验证扩展性 | ✅ 见下文“P6 结论” |
| P7 | 第三个组合：Kimi-K3（KDA+MLA 混合、latent MoE、MXFP4、视觉）× B300；Kimi-K3.1 权重发布后跟进 | ✅ 见下文“P7 结论”；Kimi-K3.1-Pro 见“P7.1” |
| P9 | 理论 → 压测 → 瓶颈分析 → 调优建议的闭环。A：`ingest` 读压测结果，与界对照；B：瓶颈归因；C：压测编排；D：调优建议 | A ✅、B 第一版 ✅、D 前三条规则 ✅ 见下文“P9” |

## 测试

- EXACT 和 EXPECTED 的值做精确断言，不留容差。
- BOUND 测公式本身和性质（单调性、守恒性）。
- 级别和方向的传递规则做穷举测试。
- 报告和 JSON 做快照测试：每个数字都必须带级别标签。

## 合规

- 只使用公开数据，每个数值都附公开来源。不包含任何组织内部的测量值、地址、凭据或名称。
- `scripts/compliance_scan.py`：通用规则（私网 IP、凭据、密钥）写在仓库里；组织相关的规则放在本地被 git 忽略的 `.compliance-patterns.local` 中，不进仓库。
- 校准数据只保存在用户本地，不进仓库。

## P6 结论：扩展性检验

新增 Qwen3-32B × H100 SXM 时，**只靠新增文件就能完成的部分**：
- `spec/parsers/qwen3.py`
- `GQA` 组件
- `h100-sxm.toml`
- 模型 TOML、config 和 LICENSE
- 测试 fixture

张量清单第一次运行就和 checkpoint 逐张量一致（707 个张量）。

**不得不改的核心代码**，也就是 P6 暴露出来的、写死为 MLA 的地方：
1. **分片规则**：新增 `Shard.KV_HEAD`。GQA 的 k/v 投影按 KV head 切分，TP 大于 KV head 数时每卡保留 1 个 head。
2. **KV 字节数**：`KVLayout.main_bytes(attn, tp)` 改为按注意力类型分派。MLA 每卡复制，GQA 按 head 切分。
3. **算子图**：`GraphBuilder.layer` 按注意力类型分派到 `mla()` 或 `gqa()`；norm 算子不再写死 MLA 才有的模块名。
4. **SGLang 解析**：支持非 DSA 的 MHA/GQA 布局（`sglang_mha`）。
5. **量化解析**：block fp8 的解析逻辑抽成 `parsers/common.py`，供多个 parser 复用。

这几处改完以后，再加一个 GQA 或 MLA 结构的组合，应该只需要新增文件。还没有覆盖的结构：
- sliding window；
- attention bias；
- 非 block-fp8 的量化格式（AWQ、GPTQ、NVFP4）；
- 线性注意力或混合注意力。

遇到这些结构时，工具会直接报错，不会给出近似结果。

## P7 结论：Kimi-K3 × B300

原本要做的是 Kimi-K3.1。但它在 2026-11-01 时**只开放了 API，权重计划 11 月 4 日发布**，因此先用已公开的上一版 Kimi-K3 完成建模。K3.1 发布后，如果结构不变，只需新增它的模型 TOML、config 和测试 fixture。

这一阶段覆盖了 P6 结论里列为"还没有覆盖"的线性注意力，以及一种非 block-fp8 的量化格式。

**只需新增文件的部分**：
- `KDA` 组件；
- MoonViT3d 视觉编码器；
- `kimi_k3` parser；
- B300 规格文件；
- `sglang_mla` 布局。

**核心代码的修改**：
1. **每序列固定状态**：
   - `KVLayout.state_bytes`；
   - 显存报告中的并发数改为按"KV 加状态"计算；
   - decode 每步读写状态；
   - 容量计算里补上 decode 的状态流量。
2. **MXFP4**：
   - `Quantization.kind` 新增 `mxfp4`，可以只对指定组件做量化；
   - `TensorSpec.per_item` 区分参数个数和存储元素个数。
3. **命名**：
   - 张量名可以带前缀（`root`）；
   - MoE 的模块名和专家权重名可配置；
   - 加入 attention residual；
   - 视觉张量通过 `extra_first` / `extra_last` 加入。
4. **峰值算力查询**：原来只查 bf16 和 fp8 两种精度，这次补上 fp4。这个漏洞是中文翻译覆盖测试发现的：容量计算遇到 fp4 算子时会崩溃。

497,220 个张量第一次运行就和 checkpoint 逐张量一致。

还没有覆盖的结构：
- sliding window；
- attention bias；
- AWQ / GPTQ / NVFP4 等其他量化格式；
- 带 MTP 的持续容量计算。

## P8：DP attention 的显存布局

依据 SGLang @ e3718813ec5f 源码：
- attention TP = tp / attn_dp；attention 投影和词嵌入按 attention TP 切分；FFN、专家和 lm_head 按完整 TP 切分（`--enable-dp-lm-head` 时 lm_head 按 attention TP）；
- 每个 DP 组只缓存自己的请求：token 数和并发数先按单组取整，再乘以组数；
- 启动命令支持 `--attn-dp-size` 和旧写法 `--dp N --enable-dp-attention`；`--attn-cp-size`、`--moe-dp-size` > 1、`--moe-dense-tp-size` ≠ tp、all-to-all MoE 后端会直接报错。

还没有覆盖的部分：
- DP attention 下的延迟和吞吐界（bounds 遇到会报错）；
- Kimi-K3 / K3.1-Pro（KDA、shared expert 的切分组还要单独核对）。

## P7.1：Kimi-K3.1-Pro

权重于 2026-11-04 发布（`moonshotai/Kimi-K3.1-Pro` @ `d9e99b07`）。和 Kimi-K3 相比，config 只多了 `dsa_config`：24 个 MLA 层每层加一个 DSA indexer（32 头 × 128，top-2048），模型卡称为 Gated DSA。

- **只需新增文件**：模型 TOML、config、LICENSE、测试 fixture。
- **parser**：`kimi_k3` 支持 `kimi_k31`，读 `dsa_config`；DSA 层必须正好是 MLA 层，`index_topk_freq` 必须为 1，否则报错。
- **SGLang**（`kimi-k3.1-day-0` 分支）：KV 强制 fp8_e4m3；prefill 和 decode 必须用同一 DSA 后端，`flashmla_kv`（带 scale）为默认，`trtllm` / `prims_ts` 为 raw fp8；DSA 池与 KDA 状态池同时存在。
- 497,340 个张量第一次运行就和 checkpoint 逐张量一致；KV 18,912 B/token，与 SGLang cookbook 的 "约 18.9 KB" 一致；激活参数 104.8B，与模型卡的约 104B 一致。

## P9：理论 → 压测 → 瓶颈分析 → 调优建议

目标是闭环：界给出"不可能更好"的位置，压测给出实际位置，两者的差距由瓶颈分析解释，调优建议写成启动参数的改动，改动后先用理论重算界，再压测验证。

定位：**不自己做压测发压器**，这个方向已有 vllm bench serve、AIPerf、guidellm 等工具；差异化在"带可证明上界的分析"。只读入它们的结果文件，核心保持零运行时依赖。

| 阶段 | 内容 | 状态 |
|---|---|---|
| A | `ingest`：读 `vllm bench serve --save-result` 结果（JSON / JSONL / 目录），逐压测点给出吞吐、TTFT、TPOT 的界和效率，以及受限资源；并发 1 的点可存为校准 | ✅ |
| B | 瓶颈归因：`scrape` 采样 SGLang `/metrics`，`ingest --metrics` 按压测窗口给出实测 batch、排队、KV、缓存命中、撤回、CUDA graph、调度循环；TPOT 对照实测 batch 下的界 | 第一版 ✅（仅 SGLang v0.5.23） |
| C | 压测编排：场景矩阵、自适应并发；用 `memory` 的 KV 上限跳过不可行的并发点；底层调用外部压测工具 | |
| D | 调优建议：表达为启动参数改动，附改动后的界，再回到 C 验证 | 前三条规则 ✅ |

### A：`ingest`

一次压测（`N` 个完成的请求，最多 `C` 个同时在途，时长 `T`）的时长下界取以下各项的最大值：
- 每类资源：所有完成请求的最少工作量之和 / 每卡速率（与 `capacity` 的逐请求工作量相同；decode 权重读取最多由 `min(最短 prompt 下 KV 可容纳的并发, 引擎上限, C)` 个序列分摊）；
- 并发：`Σ 单请求延迟下界 / C`，因为 `Σ 延迟 ≤ C × T`；单请求延迟下界 = TTFT 界 + (输出 − 1) × batch 1 的 decode 步界。

吞吐的界 = `N / T_min`，效率 = 实测 / 界；最大的那一项就是受限资源。TTFT、TPOT 与 prompt 中位数下单请求的界对照。

设计取舍：
- **实测值不进入 `Quantity` 的级别体系**：它们不是对模型的推导，显示为"实测"，JSON 里写明来源字段，不给裸数字。
- **逐请求数据优先**：有 `--save-detailed` 时逐请求精确求和；没有时按平均长度计算，结果标为 ASSUMED（`P·O` 项是双线性的，平均长度既不是上界也不是下界）。
- **比界还快不报错**：与 `calibrate` 不同，`ingest` 一次读很多点，单点矛盾作为提示列出（prefix 缓存命中、投机解码、规格或启动命令不符），该点不给效率。
- **拒绝 MTP 和 attention DP**：界假设每步 decode 产出一个 token；DP attention 的延迟界还没建模。
- **不含 TPOT 的 batch-C 对照**：实际 decode batch 未知（可能有请求在 prefill 或排队），按 C 算不是下界。需要服务端的运行中请求数，放到 B 阶段。

只用公开的结果格式（vLLM 写出的字段名），测试用合成数据。

### B：服务端指标（第一版）

只针对 SGLang v0.5.23 的指标（`python/sglang/srt/observability/metrics_collector.py`），老版本暂不考虑：缺的指标会列出，不做猜测。

- `rooflinebound scrape URL --out FILE`：只用标准库轮询 `/metrics`，每次采样写一行 JSON；只保留用到的指标族，按 rank 的指标只取 rank 0（各 rank 相同）。
- `ingest --metrics FILE`：用结果里的 `benchmark_start_time_unix` / `benchmark_end_time_unix` 切窗口。累计值取窗口前最后一个采样与窗口后第一个采样之差，瞬时值在窗口内统计。
- 平均 decode batch = (`generation_tokens_total` 增量 − `num_requests_total` 增量) ÷ decode 步数（`cuda_graph_passes_total` 的 `decode_cuda_graph` + `decode_none`）。不用 `realtime_tokens`：它按日志周期更新，有滞后。
- TPOT 对照实测平均 batch 下单步 decode 的界，标为 ASSUMED：batch 在变化，按平均值算出的不是严格下界。
- `scheduler_stage_seconds_total` 只作为调度循环 CPU 时间的占比报告：开了 overlap 调度时 `run_batch` 不等于 GPU 前向时间，不据此推断。
- 提示：没走 CUDA graph 的 decode 步（→ `--cuda-graph-max-bs`，留给 D）、prefix 缓存命中、撤回请求、压测期间的其他流量（服务端完成的请求数多于压测）。

还没做：按算子类别解释与界的差距（需要 profiler）；vLLM 的指标；多副本 / DP attention。

### D：调优建议（前三条规则）

每条建议 = 依据（实测信号）+ 改动（启动参数或压测负载）+ 预测（改动前后的界）。预测的做法：修改启动命令、重新解析、重算，和原始结果走同一套模型。触发规则是经验判断，标为 HEURISTIC；算不出预测就不给建议。

1. **提高负载**：受限于并发，batch 上限来自客户端并发，服务端无排队且 KV < 90% → 压测并发翻倍（不超过 KV / 引擎上限），预测吞吐的界。同一场景已压过更高并发时不给。
2. **调大 `--max-running-requests`**：引擎上限 < 客户端并发且 < KV 可容纳数（按 prompt + output 长度），有指标时还要求峰值运行数达到上限 → 调到 KV 可容纳数（不超过客户端并发），预测吞吐的界。
3. **给 KV 更多空间**：KV 占用峰值 ≥ 95% 或有撤回 → fp8 KV（当前为 auto/bf16 时）、`--mem-fraction-static` + 0.02（≤ 0.95），预测 KV 可容纳请求数和吞吐的界。

还没做：`--cuda-graph-max-bs`（已作为提示给出，但没有可算的预测）、TP/PP 布局调整、MTP、多副本扩容。
