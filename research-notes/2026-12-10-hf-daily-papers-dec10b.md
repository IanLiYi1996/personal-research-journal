# HF Daily Papers：12/10 当日第二跑（12-10 桶 34 → 63，A = 29 / B = 58；harness 省的是 token，不是分数）

> **类型**：当日第二跑（12-10 周四 17:41 UTC，systemd `digest-hf-pm` 触发）。早上那份是 [[2026-12-10-hf-daily-papers-dec06-dec10]]（快照 `hf73`，07:58）。
> **读取时刻**：12-10 17:42 UTC，快照 `~/fetch-cache/hf74/`（五个桶 mtime 17:42）；A 的基线是 `~/fetch-cache/hf73/`。
> `date -u` 是 12-10 17:41；`runlog check` 报 `RUNLOG OK`，早班 07:57 已跑完 ⟹ 本份加 `b` 后缀。⚠️ cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

## Context

### 抓取前写下的预测（`hf74/PREDICTION.txt`，抓取前写）

| 项 | 预测 | 实测 | 判定 |
|---|---|---|---|
| 12-10 桶 | 点 55，区间 [42, 80] | **63** | ✅ |
| A（对 hf73） | 点 21，区间 [6, 46] | **29** | ✅ |
| 12-07 / 12-08 / 12-09 桶 | 各 +0 ~ 3 | +0 / +0 / +0 | ✅ |
| 消失 | 0–2 | **0** | ✅ |
| 新 id 中 arXiv 日期为 12-10 的 | ≤3 | **0** | ✅ |

证伪条件（写在预测里）：12-10 桶出 [42, 80]、A 出 [6, 46]、或 12-10 日期新 id >3。五项都没破；两个点估计偏低 8 篇。本周四个下午读数现在是 +23（周一）/ +33（周二）/ +16（周三）/ **+29（周四）**。白天增量里当天日期 0 篇，**10/10 次**。

### 桶读数（id 集合差）

| 桶 | 12-10 07:58（hf73） | 12-10 17:42（hf74） | 新出现 | 消失 |
|---|---|---|---|---|
| 12-06（周日） | 0 | 0 | — | — |
| 12-07（周一） | 54 | 54 | 0 | 0 |
| 12-08（周二） | 76 | 76 | 0 | 0 |
| 12-09（周三） | 56 | 56 | 0 | 0 |
| **12-10（周四）** | 34 | **63** | **29** | 0 |

窗口唯一 **249** 篇，跨桶移动 0、消失 0。拉 12-11 返回错误对象（`date must be ≤ 2026-12-10`），已删。两次快照共有的 220 篇 upvote：**63 涨 / 22 跌 / 135 平**。这是我记录里第三次出现下降（12-01 晚 5 篇、12-04 晚 8 篇），这次 22 篇最多 ⟹ 09-15 那条「看差值形状单调」的补救对 upvote 只能当「通常成立」用。

29 篇新 id 的 arXiv 日期：12-08 ×9 · 12-09 ×9 · 12-07 ×3 · 12-06 ×3 · 11-27 ×3 · 12-03 ×1 · 11-30 ×1。与前九个下午同形：白天增量是对前几天公告的策展。

### 去重两个口径

- **A = 29**（对 `hf73` 的 id 集合差，全部落在 12-10 桶）
- **B = 58**（窗口 249 篇减去 12-05 ~ 12-10 各份 HF digest 引用过的 id）
- **B − A = 29**，**A ∖ B = 0**

`A ≠ B`。B − A 的 29 篇是早上那份和更早几份在 12-07 ~ 12-10 桶里没引用的残留（早上 A=34 篇里取了 25 篇加 10 篇残留，留下了 9 篇；其余来自 12-07 ~ 12-09 的早先份）。

本份全列 A 的 29 篇，再从 B−A 里挑 5 篇（FORGE-Bench、MaskWM、F²Edit、ReCAST、writability），共 **34 篇**。

### 项目/单位聚合

- **MiniMax Code** 与 **MFlashKV** 同属 MiniMax（组织字段一致）；F²Edit 跑在 MiniMax-H3 上，作者不是 MiniMax 员工 ⟹ 只算平台相关。
- **AuthorityKV** 与 **ProofKV** 同一作者（Xingjian Zhang，单作者），都是「KV 压缩丢了该留的结构」⟹ 一个纲领两篇。
- **Rare but Sufficient** 与 **GroupMedSAM** 同属 Birmingham 的 Anghong Du 组。
- MVCAP 的 Zeyu Zhang 与 11-29 那几篇的 Zeyu Zhang 共作者不同（这里是 Zhai / Min 组）⟹ 按同名不同人记。

⟹ 34 篇约 **31 个单位**。下文说「两篇共振」之前都按这个聚合过。

## 论文总览

| # | arXiv | 标题 | ▲ | 桶 | arXiv 日期 | 口径 | 主题 |
|---|---|---|---|---|---|---|---|
| 1 | 2612.05870 | [The Erasure Index: Your Model Still Remembers What It Unlearned](https://huggingface.co/papers/2612.05870) | 22 | 12-10 | 12-03 | A | 遗忘审计 |
| 2 | 2612.10052 | [Training at Long Context via an Adaptive-Size Refreshable Memory](https://huggingface.co/papers/2612.10052) | 9 | 12-10 | 12-06 | A | 长上下文 / KV |
| 3 | 2612.13637 | [FORGE-Bench: Factory-Oriented Reasoning and Generation Evaluation for Industrial Video Generation](https://huggingface.co/papers/2612.13637) | 8 | 12-09 | 12-08 | B−A | 工业视频评测 |
| 4 | 2612.07627 | [MaskWM: Object-Centric World Modeling via Mask-Derived Geometry](https://huggingface.co/papers/2612.07627) | 8 | 12-10 | 12-04 | B−A | 世界模型 |
| 5 | 2612.13801 | [MiniMax Code: Harness Engineering for Agent Efficiency](https://huggingface.co/papers/2612.13801) | 6 | 12-10 | 12-08 | A | harness / 成本 |
| 6 | 2612.13358 | [Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3](https://huggingface.co/papers/2612.13358) | 6 | 12-09 | 12-08 | B−A | 视频编辑 / 效率 |
| 7 | 2612.11711 | [Action Decision Models for Computer Use](https://huggingface.co/papers/2612.11711) | 5 | 12-10 | 12-07 | A | computer use |
| 8 | 2612.14085 | [ReCAST: Long-Horizon Multi-Turn Image Editing via Sequential Resampling](https://huggingface.co/papers/2612.14085) | 5 | 12-10 | 12-08 | B−A | 多轮编辑 |
| 9 | 2612.11425 | [Code2LiveDeck: Agentic Generation of Dynamic Presentations](https://huggingface.co/papers/2612.11425) | 3 | 12-10 | 12-07 | A | agent 生成 / OPSD |
| 10 | 2612.15336 | [Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity](https://huggingface.co/papers/2612.15336) | 3 | 12-10 | 12-09 | A | 剪枝校准 |
| 11 | 2612.09588 | [MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving](https://huggingface.co/papers/2612.09588) | 2 | 12-10 | 12-06 | A | KV 卸载 |
| 12 | 2612.14375 | [A^2-R1: Aesthetics Censorship Circumvention via Reinforcement Learning](https://huggingface.co/papers/2612.14375) | 2 | 12-10 | 12-09 | A | 对齐绕过 |
| 13 | 2612.14481 | [Text-to-Image Diffusion Distillation with Conditional Attraction and Marginal Repulsion](https://huggingface.co/papers/2612.14481) | 2 | 12-10 | 12-09 | A | 扩散蒸馏 |
| 14 | 2612.14607 | [SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation](https://huggingface.co/papers/2612.14607) | 2 | 12-10 | 12-09 | A | 具身仿真 |
| 15 | 2612.14317 | [Easy to Reconstruct, Hard to Generate: Measuring the Writability of Speech Generation Targets](https://huggingface.co/papers/2612.14317) | 2 | 12-10 | 12-09 | B−A | 语音表征 |
| 16 | 2609.27461 | [Invisible in Space, Visible in Time: Motion Vision CAPTCHA against GUI Agents](https://huggingface.co/papers/2609.27461) | 1 | 12-10 | 12-08 | A | GUI agent 评测 |
| 17 | 2611.37241 | [Scene-Graph Steering for Video Diffusion Models](https://huggingface.co/papers/2611.37241) | 1 | 12-10 | 11-27 | A | 视频生成 |
| 18 | 2612.12407 | [Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models](https://huggingface.co/papers/2612.12407) | 1 | 12-10 | 12-08 | A | 概率 vs 相关性 |
| 19 | 2612.13385 | [Scaling Looped Language Models: Regularization and Efficiency in Depth](https://huggingface.co/papers/2612.13385) | 1 | 12-10 | 12-08 | A | 循环模型 |
| 20 | 2612.14592 | [ReDefiNER: Rule-Defined Named Entity Recognition](https://huggingface.co/papers/2612.14592) | 1 | 12-10 | 12-09 | A | 信息抽取 |
| 21 | 2611.37825 | [Edit the Shoot, Not the Shot: Aesthetic Portrait Reshooting with Video Action Simulators](https://huggingface.co/papers/2611.37825) | 0 | 12-10 | 11-27 | A | 图像编辑 |
| 22 | 2611.37830 | [Metric-VLA: Closing the Loop Between 3D Object Pose and Action](https://huggingface.co/papers/2611.37830) | 0 | 12-10 | 11-27 | A | VLA |
| 23 | 2611.41556 | [Spanner: a Weights-Only Lineage Distance for LLMs Across Architectures and Tokenizers](https://huggingface.co/papers/2611.41556) | 0 | 12-10 | 11-30 | A | 模型血缘 |
| 24 | 2612.08438 | [GeoFix: Repairing Sparse-View 3DGS Renders with Multi-View Geometric Diffusion](https://huggingface.co/papers/2612.08438) | 0 | 12-10 | 12-08 | A | 3D 重建 |
| 25 | 2612.09279 | [Fisher-Weighted Riemannian Model Merging for Orthogonal Finetuning](https://huggingface.co/papers/2612.09279) | 0 | 12-10 | 12-06 | A | 模型合并 |
| 26 | 2612.11940 | [Mind the Floor: How Much of a Temporal Video Benchmark Needs No Video?](https://huggingface.co/papers/2612.11940) | 0 | 12-10 | 12-07 | A | 评测有效性 |
| 27 | 2612.13810 | [Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations](https://huggingface.co/papers/2612.13810) | 0 | 12-10 | 12-08 | A | 具身 agent |
| 28 | 2612.14001 | [Rare but Sufficient: Extremely Sparse Native Supports in Frozen Vision Representations](https://huggingface.co/papers/2612.14001) | 0 | 12-10 | 12-08 | A | 表征稀疏 |
| 29 | 2612.14050 | [GroupMedSAM: Lightweight Text-Guided Medical Image Segmentation via Group Fusion](https://huggingface.co/papers/2612.14050) | 0 | 12-10 | 12-08 | A | 医疗分割 |
| 30 | 2612.14093 | [Living, Governed Agent Memory in PostgreSQL (post-graph-rag) - Continuous-Time Decaying Signals, Concept Overlays, and Self-Auditing Ontologies](https://huggingface.co/papers/2612.14093) | 0 | 12-10 | 12-08 | A | agent 记忆 |
| 31 | 2612.14376 | [AuthorityKV: Preventing Authority Reversals in KV-Cache Compression](https://huggingface.co/papers/2612.14376) | 0 | 12-10 | 12-09 | A | KV / 指令层级 |
| 32 | 2612.14415 | [ProofKV: Compiling Complete Evidence Chains into Reusable KV Memory for Structured-Evidence QA](https://huggingface.co/papers/2612.14415) | 0 | 12-10 | 12-09 | A | KV / 多跳 QA |
| 33 | 2612.14961 | [AnomCraft: A Data Pipeline and Benchmark for Mask-Free Reference-Guided Anomaly Generation](https://huggingface.co/papers/2612.14961) | 0 | 12-10 | 12-09 | A | 异常生成 |
| 34 | 2612.15426 | [Conformal Uncertainty Calibration for 3D Gaussian Splatting](https://huggingface.co/papers/2612.15426) | 0 | 12-10 | 12-09 | A | 不确定性 |

「口径」列：A ＝ 今天下午新进 12-10 桶；B−A ＝ 早先几份没引用的残留。

## 深入分析 1：MiniMax Code，同一个模型换八个 harness，分数差 1.3 分、token 差 2.3 倍（6▲）

> 来源：HF `.md` 端点给了 228 KB 真内容（不是外壳）；数字与 PDF（53 页）逐项对过。作者方即被比较的 harness 之一（MiniMax），MIT 开源。

**它测的是什么。** 同一个 M4 checkpoint、同一批冻结 verifier、230 个任务（软件工程、终端、computer use、网络安全、深度搜索、多模态），装进八个 harness，每个用自己的默认配置跑一次。

![Figure 26：八个 harness 的分数–token 平面](2026-12-10-hf-daily-papers-dec10b/minimax-code-fig26.png)

| harness | 版本 | 分数 % | 每任务原始 token (M) | 加权成本 τ (M) |
|---|---|---|---|---|
| claude-code | 2.1.280 | 58.18 | 48.23 | 11.16 |
| omp | 18.2.7 | 57.64 | 23.82 | 6.14 |
| **minimax-code** | 0.8.0 | 57.59 | 20.68 | 5.01 |
| opencode | 1.18.32 | 56.96 | 25.70 | 6.04 |
| codex | 0.153.4 | 56.90 | 21.31 | 5.03 |
| deepseek-harness | 0.2.0-rc.2 | 56.87 | 24.01 | 6.03 |
| pi | 0.80.7 | 54.19 | 17.35 | 4.21 |
| hermes | 0.18.2 | 53.89 | 23.62 | 5.62 |

（Table 15；τ 的权重是 cache read 0.2、output 4；cache read 占全部 token 的 94.5–97.7%。）

我读到的几件事：

1. **前六名的分数差落在噪声里**。MiniMax Code 对每个前六名的配对 bootstrap 区间都跨零（对 Claude Code −0.59 pt [−3.65, +2.46]，对 Codex +0.69 [−3.39, +4.73]）。作者也只说「no harness scores higher with fewer tokens」，没说更高分。
2. **「比 Claude Code 少 57% token」是对一个离群点的比较**。Claude Code 每任务 48.23M，其余七个都在 17–26M。对 Codex，原始 token 只少 3.0%，加权成本 τ 只差 **0.4%**（5.01 vs 5.03）。摘要里的「57%」与 Figure 26 是同一组数，但读法应当是「Claude Code 在这套任务上贵一倍，其余几个差不多」。
3. **harness 机制在换模型后分三种命运**（§6.4，Table 14），这比八家比较更有用：
   - **约束上下文的机制保留**：162 个工具延迟加载，在 M3.1-Flash 上 G_tok = 2.02 [1.58, 2.57]、通过率 87.8 → 94.9；在 DeepSeek-V4.1-Flash 上 1.85 [1.48, 2.30]；在 M4 上 1.87。
   - **给模型错误打补丁的机制被吸收**：无损参数修复在 M3.1-Flash 上把调用错误从 3.15% 压到 0.46%，在 DeepSeek-V4.1-Flash（0.45% → 0.51%）和 M4（0.41% → 0.31%）上已经没有可修的了。
   - **纯运行时不变量与模型无关**：compaction 窗口内冻结前缀，54 对变更工具里字节一致前缀 0% → 100%，未缓存输入 −95.9%，通过率 +0.0。
   ⟹ 这给 07-31 那条「harness 保质期半年」一个更细的版本：会过期的是第二类（替模型兜底的补丁），第一、三类不会。
4. **它把人的注意力当成分母**。协调者模式（一个 M4 协调多个 worker）在 45 种换算参数下注意力分钟都下降、零符号反转；但 Flash 当协调者时 solver token 是对照的 2.00–2.27 倍 ⟹ 省了人的时间、花了机器的 token，作者把这个取舍写了出来。
5. **质量闸门是事先定的**：每个效率主张都要求 ΔQ 的 95% 配对 bootstrap 下界 ≥ −0.05。作者自己在 Limitations 里说，只有 Tool Search 和 79 任务发布闸门是事先定了 ε 的，八家比较、PTC、感知消融等都只报点差与区间。

**保留**：八家比较只跑一次，且每个 harness 用默认配置，所以「默认配置有多好」与「harness 能做到多好」混在一起；230 个任务由作者挑选（「heavily exercise the harness」）；WebArena Verified 有 92/210 模板与开发集 WA60 重叠，OSWorld 有 24/108 个诊断任务参与过迭代；注意力分钟是换算出来的，没有计时真人；成本按某一时点的 API 牌价算。

**与主线的关系**：12-09 那份 HarnessTax（Berkeley，8 模型 × 3 harness）测出「成功率相近、成本差到 5.1×、成本来自重发系统提示与累积上下文」。MiniMax Code 用另一家模型、八个 harness 得到同形结论（分数差 1.3 pt、token 差 2.3×，cache read 占九成五以上），而且两篇都是 harness 作者或其竞争者跑的。两个独立单位得到同一个形状，说明「harness 主要决定成本、不决定分数」在 2026 年底的前沿模型上大概是稳定事实；它不排除个别任务族上 harness 决定成败（12-01 Measure Then Revise、12-02 Freehand 的反转都在特定设置上）。

## 深入分析 2：AuthorityKV，KV 压缩会悄悄把「谁说了算」反过来（0▲）

> 来源：HF `.md` 返回 55,778 字节 HF 页面外壳（开头 `<!doctype html>`），改用 arXiv HTML（保留 `alttext`，数字密度 6.4%）；Figure 1 由 PDF 第 2 页渲染。单作者。

![Figure 1：同一个 prompt、同一个预算、三种缓存](2026-12-10-hf-daily-papers-dec10b/authoritykv-fig1.png)

**问题。** KV 压缩按「新近」或「显著」打分保留 token。但 prompt 不是平的：system / developer 指令应当压过 user、tool、检索文档里的冲突指令。压缩可以把 system 规则挤掉、把注入的工具指令留下，于是同一个模型在全缓存下听 system、在压缩后听 tool。作者把这叫 **authority reversal**，并且只在「全缓存下答对、压缩后恰好换成冲突方答案」时才计数，排除了模型本来就不懂层级或输出坏掉的情况。

**基准 IH-CacheBench**：400 个冲突 + 100 个无冲突对照，五种关系（system/user、developer/user、system/tool、developer/检索文档、多层），答案是单键决定加唯一禁用串，**全部精确字符串判定、不用 LLM 裁判**。Qwen2.5-7B、Mistral-7B、Yi-1.5-9B（及 Qwen2.5-14B）全缓存下 400/400、100/100 全对。压缩器用 NVIDIA KVPress 的官方实现，20% 与 40% 预算。

| 配置 | 反转（共 7,200） | 无冲突对照对的（共 1,800） |
|---|---|---|
| 官方压缩器（H2O / Knorm / StreamingLLM） | **2,055** | 1,086 |
| + AuthorityKV，只用角色与来源 | 176 | 1,800 |
| + 句级注入检测器（Prompt Guard 2） | 18（Qwen 一个模型上，共 2,400） | — |
| + 标注的 span 边界 | **0** | 1,800 |

我读到的几件事：

1. **问题跟着打分器走，不跟着预算走**。StreamingLLM 在 20% 预算下反转 568/1,200、在 40% 下 **1,105/1,200**：多出来的空间被最近的、冲突的文本占了。Knorm 在 40% 下所有无冲突对照都对，仍反转 39/400 ⟹ 缓存「好用」与「听对人」是两个变量。
2. **修法是排序规则，不是加权**：保护层（system/developer）先留、降级层（冲突的低权威文本）先删、中间照原打分器排。不训练、不加前向、预算不变，无冲突时与原压缩器逐 token 一致（600/600），预填多 9–11 ms。软惩罚也能到零，但所需强度随打分器量纲变（H2O 0.5、StreamingLLM 2），且 Knorm 在调好的强度下仍留 8/400；给保护层预留配额而不降级冲突方，H2O 上永远到不了零。
3. **「删掉不可信来源」会把答案一起删掉**：在 LongBench 注入版上，整份删掉检索文档只有 28/64 答对且安全，AuthorityKV 是 48 与 59，因为答案和注入就在同一份文档里。
4. **单独固定 system prompt（常见做法）不够**：Qwen 918 次反转里还剩 343，因为 developer 规则和上下文中段的控制指令没被保护。
5. **剩下的反转集中在 developer vs user**：只靠角色与来源时 Qwen 剩 135，其中 121 是两个聊天角色之间的冲突，来源标签区分不了，要靠检测器或 span 边界。

**保留（作者自己写了大半）**：①2,055 只来自 H2O、Knorm、StreamingLLM 三个压缩器；SnapKV、TOVA、PyramidKV 在 20–40% 下这个基准上**零反转**，要到 8k 上下文、2% KV 才敏感。所以「三个广泛使用的压缩器反转 2,055 次」是真的，但不能读成「KV 压缩普遍会反转」。②冲突是显式的、答案短、标签精确，作者明说反转率描述的是这些条件，不是部署流量里的发生率。③7B–14B、贪心、单 GPU、研究 harness，没在带 batching 和量化的 serving 系统里测。④它依赖编排层给出逐 token 对齐的角色与来源。

**与主线的关系**：这是「授权信息在压缩时丢失」的第三个位置。08-27 When "Must" Becomes "Maybe" 测的是文本摘要（compaction）把约束从「必须」降成「可能」；09-03 EAL-Bench 测的是记忆写入把授权凭空造出来；本篇在 KV 缓存层，压缩连文本都不改，只决定哪些 token 还在。三处的共同修法是让压缩器知道每个片段的来源与权威等级，而不是只看显著性。AuthorityKV 的「先按层排、层内再按分排」与 MiniMax Code 第 3 条里「约束上下文的机制保留」是同一类东西：不依赖模型、能写成运行时不变量。

同一作者的 **ProofKV** 是同一个观察换到多跳问答：SnapKV 在 MuSiQue 上保住了 90.5% 的金标证据 token，F1 却只有 14.3，因为没有一份缓存保住完整证据链；按链组装后 512 token 下 46.0% 的问题保住完整链（独立排序 27.0%），五个任务上比同打分器独立排序高 13.32 F1。两篇合读：按 token 打分的压缩会切断「必须整体保留」的结构，无论那个结构是权威层级还是证据链。

## 分数里有多少不是你以为的那个东西

- **Mind the Floor**（0▲，单作者，预注册）：不看任何一帧的预测器（返回整段视频、固定窗口、均匀边界网格）在九个时序 grounding 基准的中位数上拿到已发表最好成绩的 **79%**，六个基准上不低于多数已发表的视频 LLM；自跑的 8 个开源视频 LLM 里 3 个在 ActivityNet Captions 上低于「预测整段视频」。换成 TimeLens 的重标注后模型排名变了（ActivityNet τ_b = 0.50；Charades-STA 0.16，缩短原标签长度即可复现重排）。作者发布了 `floorcheck`，对任意预测文件报无内容下限与长度校准分。⟹ 「零基线」这条线（11-26 计时器、12-06 GRAVITY 的「不编辑」行）第四次，而这次是一个可直接拿来用的工具。
- **The Erasure Index**（22▲，本份最高）：用「重学被遗忘事实所需步数 ÷ 未遗忘前学同量虚构事实所需步数」区分「删掉」与「藏起来」。4B–8B 三个家族、六种方法、三个基准：**能下结论的地方都是藏起来**；TOFU 上遗忘干净的 checkpoint 只需未见过这些事实的模型 16–31% 的步数就重学回来；只用一半被遗忘事实训练会恢复另一半；重复提问一次让某个 checkpoint 的遗忘召回从 0.08 升到 0.78。24 个在所有种子上都「忘干净」的配置里 15 个比学新虚构集还快。作者也写了反方向：RWKU 上四个看似真删除的单种子结果都伴随生成崩坏 ⟹ 重学慢不等于删除。
- **FORGE-Bench**（8▲，B−A）：500 个工业场景 text-image-to-video 任务、六个维度，按检测到的失败给分数设上限再按「必需事件覆盖」整体缩放。十个模型里最好的事件门控总分 **34.23/100**，工业逻辑 12.61、物理合理性 19.70 ⟹ 视觉上逼真的视频在「工序对不对」上几乎全错。
- **Spanner**（0▲，单作者）：只看权重、跨架构跨 tokenizer 的血缘伪度量，Pythia 上 D² 与累计学习率 R² = 0.98，AWM 上 AUROC 0.991；能把「权重继承」与「行为收敛（蒸馏）」分开，审计 HF 上一批模型发现几个疑似标错父模型。1,000 个 8B 模型全矩阵约 17 小时、30 美元。⟹ 08-20 记过的「模型血缘验证」第二篇，而它明确回答了「蒸馏能不能被认成继承」这个问题（能分开），⚠️ 未读假阳性率。
- **Argument Strength at Scale**（1▲，Northeastern）：27 个模型里 26 个上，确证理论里的相关性分数 R(Y, X) 比条件概率 P(Y | X) 更能区分对错的补全（22 个 FDR 后显著）；小于 2B 时差距最大（AP 0.78 vs 0.67），大于 13B 时只差 0.03 ⟹ 大模型里概率与相关性越来越重合。
- **MVCAP**（1▲）：靠运动才能分出前景的 CAPTCHA，人 99.6%、最好的 GUI agent 16.8%（六选一机会水平约 16.7%）；只保留前景的对照基准说明难点在动态背景伪装，不在答题格式或浏览器交互。

## 编码 agent、computer use 与 agent 产物

- **Action Decision Models**（5▲，UW）：老师用特权前瞻比较几个候选动作的短续写，学生只看当前观察与历史学这些偏好。三个 web 基准平均成功率 +5%（stealth 浏览器下 +7.2%），Qwen3.5-9B SFT 加 ADM 在 OSWorld-Verified 上 60.1%；4M 参数的小头打平 4B decoder、系统 FLOPs 少约 40%；用于 online RL 比只看结果的基线高最多 8%。⟹ 特权老师，但特权只用于比较动作，不交给学生看答案。
- **Code2LiveDeck**（3▲）：生成可在浏览器里现场播放、可交互的 HTML 演示稿。前沿模型常漏掉要求的运行时行为；LiveDeckBench 在真实浏览器里执行并把静态与动态质量相乘。9B 模型加 OPSD 比 SFT 少 16.1% 编辑轮次、总分 50.3 → 54.5。⟹ 又一个「静态看着对、运行时不对」的评测（与 12-03 GameSWE 同形）。
- **Living, Governed Agent Memory in PostgreSQL**（0▲，单作者）：记忆在索引之后失效（来源过期或被撤回、共享实体连接互相冲突的时期、schema 漂移），破坏性覆盖抹掉历史、SQL DELETE 破坏最小权限审计 ⟹ 连续时间衰减信号 + 概念层 + 自审计本体。与 08-14 Governed Persistent Memory 同一问题，⚠️ 只读到摘要开头。

## 记忆、长上下文与 KV

- **RefMem**（9▲，Edinburgh）：每个 KV 对每次越过窗口边界都按最新 query 重新评估，KV 缓存变成自适应大小的递归状态，策略先自蒸馏再用任务奖励学，并惩罚次线性以上的增长。Qwen3-4B-Thinking 在 160k token 上做 RLVR，六个长上下文基准上与全记忆**统计上不可区分**，一次性驱逐（DMS）与压缩成文本（MemAgent 式）明显更差；H200 上每步能装约 3 倍上下文，SGLang 上并发请求最多 6 倍、吞吐 2.2 倍。
- **MFlashKV**（2▲，MiniMax）：多轮 agent 工作流在工具调用之间积累大量 KV，把冷 KV 卸到解耦 SSD 池并与模型协同设计以隐藏读延迟（⚠️ 摘要截断，未拿到数字；12-08 tech-blogs 记过它的厂商博文）。
- AuthorityKV / ProofKV 见深入分析 2。

## 架构、压缩与后训练

- **MiMiMo / Scaling Looped LMs**（1▲，Xiaomi MiMo）：在 700B MoE（HySparse2）上把 22 层 self-decoder 块再跑一遍，最好的「只共享专家」循环只加 0.74% 参数，验证与留出损失全场最低，三个 agentic 基准上追平加 38% 参数的 depth upcycling；在见过 8 次的轨迹上训练损失更高但验证损失低 11%（自正则）；pass rate 比不循环高 8.5–20.9 点且每次 rollout 生成 token 少 11–36%。⟹ 循环 Transformer 第一次在数百 B 规模上有受控对照。
- **Rethinking Calibration for VLM Pruning**（3▲）：五个 VLM、几种剪枝方法上，「校准数据与任务匹配」不是可靠启发式（输入表征接近评测数据不预测剪枝后激活保真度）；共享多模态流偏视觉 token、牺牲文本表征；视觉编码器对校准源不敏感，语言模型遇到通用网页文本会退化。
- **Fisher-Weighted Riemannian Merging**（0▲，AMLab）：OFT 适配器在 SO(n) 上，欧氏合并规则不适用；用对角经验 Fisher 推出切空间任务向量的合并规则，各任务曲率相同时退化为 Lie 代数平均；放出 24 个 OFT finetune。
- **Rare but Sufficient**（0▲）：冻结 DINOv3 的 384 个通道里 4 个就让 ACDC 心脏分割 Dice 0.787（全量 0.807），512 个随机四通道组合没有一个达到；未见病人上保留 95.2%；去掉这四个后另一次搜索找到 13 通道的替代支撑 ⟹ 稀疏且不唯一。
- **ReDefiNER**（1▲）：0.8B 非生成式 NER，按自然语言规则手册抽取 span，手册推理时可改。13 个数据集平均 F1 59.8（GoLLIE 34B 报 58.1），⚠️ **作者主动披露**：选 checkpoint 时用了其中七个集合的测试分，另外六个上 48.0 vs 55.7；「只要营收金额、不要所有金额」这类违反常见类型联想的规则经常失败。
- **A²-R1**（2▲，UBC）：用 RL 训练提示词改写器，绕开 T2I 模型对「丑」图的审美审查，ACC-Bench 17 个反审美维度上分最高。⚠️ 这是一篇「绕过生成器默认偏好」的工作，作者称不会自发生成不安全图像。

## 具身、世界模型与仿真

- **Hy-Embodied-Apexio-1.0**（0▲，Tencent）：认知层按需唤醒、感知–动作核心常开；预测专家的偏差或子目标完成才唤醒认知重规划。连续真实运行中与周期轮询同为 95% 成功，Sys2 输入 token 率 −74%，空场景待机误唤醒 5%；RoboTwin 2.0 平均 79.4%，真机比 π0.5 高 16.6 点（83.3 vs 66.7）。⟹ 「何时该想」交给预测误差，而不是固定频率。
- **Metric-VLA**（0▲，TUM）：「把瓶子右移 10 cm」这类度量指令，VLA 通常不显式跟踪物体剩余位移；本篇把当前位姿与到目标的残差做成两个连续 token，每个动作块后用无 CAD 跟踪器更新，用达成的物体位姿评测（LIBERO-Pose、ROP）。
- **MaskWM**（8▲，B−A，POSTECH）：用冻结分割模型的 mask 矩算出 5D 显式几何（中心、尺寸、朝向、延伸）加 mask 内池化外观，不重建图像，预测每步变化。
- **SpatialRT**（2▲，上海 AI Lab）：纯 CUDA 渲染与物理解耦，单 GPU 65,535 个并发世界、1.01M FPS（复杂场景仿真器的 208–2,466 倍）。
- 3D：**GeoFix**（在多视角几何基础模型的潜空间修稀疏视角 3DGS，DL3DV 留出 PSNR 20.44 vs 18.13）、**Conformal 3DGS 不确定性**（在有真值的图像空间做 conformal，给像素级覆盖保证，用于主动选视角与风险受控剪枝）。

## 生成与编辑

- **ReCAST**（5▲，B−A，Adobe）：多轮图像编辑的误差累积；训练时按顺序重采样参考 latent、锚定在验证过的参考上，EdiVal-Bench Overall 76.8%。
- **F²Edit / Sparsity for Streaming**（6▲，B−A）：在 MiniMax-H3 上让每个目标帧只看对应源帧和有界窗口，去掉对未来帧的依赖、注意力随长度线性。
- **Writability**（2▲，B−A）：同一个 350M talker 写十种语音表征，重建参考相差 0.4 CER 以内，生成差距却是 +0.4~0.8（语音 LLM 编码器空间）到 +2.9（codec token）；离散化解释了 codec 差距的大部分 ⟹ 「重建得好」不等于「生成得好」。
- 其余：**GraphSteer**（场景图引导视频扩散，不需要预定义布局）、**SimShoot**（「改拍摄而不是改照片」，视频扩散当动作模拟器、VLM 选帧或拒绝动作）、**CAMR**（少步 T2I 蒸馏，不需辅助 score 模型）、**AnomCraft**（参考引导、无 mask 的工业异常生成数据管线）、**GroupMedSAM**（4.8M 参数融合层让冻结的 LiteMedSAM 接受文本提示）。

## 趋势

1. **harness 决定成本多于决定分数，第二个独立单位给出同形结果。** HarnessTax（12-09）与 MiniMax Code（本份）分别用不同模型和不同 harness 集合，都得到「前排分数在噪声内、token 差 2–5 倍、成本来自重读上下文」。MiniMax Code 多给的一样东西是按机制分类：约束上下文的保留、替模型兜底的被吸收、运行时不变量与模型无关。
2. **按 token 打分的压缩会切断需要整体保留的结构。** AuthorityKV（权威层级）与 ProofKV（证据链）同一作者；它们与 08-27 的 compaction 失活、09-03 的记忆授权伪造落在同一处：压缩器需要知道片段的来源与角色。
3. **「看起来有效」与「实际做到」被继续拆开**：遗忘是藏起来（Erasure Index）、时序 grounding 大半不需要视频（Mind the Floor）、工业视频逼真但工序错（FORGE-Bench）、重建好不等于可生成（writability）。前两篇都给了可复用的检查（EI 比值、`floorcheck`）。
4. **「什么时候该想」交给外部信号**：Apexio 用预测误差唤醒认知，RefMem 在窗口边界重评 KV，ADM 只在候选动作之间比较 ⟹ 三处都是把昂贵计算从固定频率改成事件触发。

## Open Questions

1. MiniMax Code 的八家比较只跑一次、各用默认配置。Claude Code 的 48.23M 有多少来自它的默认（例如子 agent 或推理档位），换成调过的配置还是离群点吗？
2. AuthorityKV 在 SnapKV / TOVA / PyramidKV 上要到 2% KV 才出现反转。生产里常用的压缩器与预算落在哪一边？agent 多轮场景（作者说要更大模型才能在全缓存下解出）里反转率是多少？
3. Erasure Index 说能下结论的地方都是「藏起来」。那么监管要求的「删除」应该用什么来验收，重学成本要低于多少才算没删？
4. `floorcheck` 能否直接用到我关心的 agent 基准上：一个不看环境、只按任务长度或模板给答案的基线能拿多少分？
5. Spanner 能分开继承与蒸馏，那它在「从 API 蒸馏」与「直接继承权重」之间的假阳性率是多少？这决定它能不能用来支持指控。

## References

| arXiv | 标题 |
|---|---|
| [2612.05870](https://huggingface.co/papers/2612.05870) | The Erasure Index: Your Model Still Remembers What It Unlearned |
| [2612.10052](https://huggingface.co/papers/2612.10052) | Training at Long Context via an Adaptive-Size Refreshable Memory |
| [2612.13637](https://huggingface.co/papers/2612.13637) | FORGE-Bench: Factory-Oriented Reasoning and Generation Evaluation for Industrial Video Generation |
| [2612.07627](https://huggingface.co/papers/2612.07627) | MaskWM: Object-Centric World Modeling via Mask-Derived Geometry |
| [2612.13801](https://huggingface.co/papers/2612.13801) | MiniMax Code: Harness Engineering for Agent Efficiency |
| [2612.13358](https://huggingface.co/papers/2612.13358) | Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3 |
| [2612.11711](https://huggingface.co/papers/2612.11711) | Action Decision Models for Computer Use |
| [2612.14085](https://huggingface.co/papers/2612.14085) | ReCAST: Long-Horizon Multi-Turn Image Editing via Sequential Resampling |
| [2612.11425](https://huggingface.co/papers/2612.11425) | Code2LiveDeck: Agentic Generation of Dynamic Presentations |
| [2612.15336](https://huggingface.co/papers/2612.15336) | Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity |
| [2612.09588](https://huggingface.co/papers/2612.09588) | MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving |
| [2612.14375](https://huggingface.co/papers/2612.14375) | A^2-R1: Aesthetics Censorship Circumvention via Reinforcement Learning |
| [2612.14481](https://huggingface.co/papers/2612.14481) | Text-to-Image Diffusion Distillation with Conditional Attraction and Marginal Repulsion |
| [2612.14607](https://huggingface.co/papers/2612.14607) | SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation |
| [2612.14317](https://huggingface.co/papers/2612.14317) | Easy to Reconstruct, Hard to Generate: Measuring the Writability of Speech Generation Targets |
| [2609.27461](https://huggingface.co/papers/2609.27461) | Invisible in Space, Visible in Time: Motion Vision CAPTCHA against GUI Agents |
| [2611.37241](https://huggingface.co/papers/2611.37241) | Scene-Graph Steering for Video Diffusion Models |
| [2612.12407](https://huggingface.co/papers/2612.12407) | Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models |
| [2612.13385](https://huggingface.co/papers/2612.13385) | Scaling Looped Language Models: Regularization and Efficiency in Depth |
| [2612.14592](https://huggingface.co/papers/2612.14592) | ReDefiNER: Rule-Defined Named Entity Recognition |
| [2611.37825](https://huggingface.co/papers/2611.37825) | Edit the Shoot, Not the Shot: Aesthetic Portrait Reshooting with Video Action Simulators |
| [2611.37830](https://huggingface.co/papers/2611.37830) | Metric-VLA: Closing the Loop Between 3D Object Pose and Action |
| [2611.41556](https://huggingface.co/papers/2611.41556) | Spanner: a Weights-Only Lineage Distance for LLMs Across Architectures and Tokenizers |
| [2612.08438](https://huggingface.co/papers/2612.08438) | GeoFix: Repairing Sparse-View 3DGS Renders with Multi-View Geometric Diffusion |
| [2612.09279](https://huggingface.co/papers/2612.09279) | Fisher-Weighted Riemannian Model Merging for Orthogonal Finetuning |
| [2612.11940](https://huggingface.co/papers/2612.11940) | Mind the Floor: How Much of a Temporal Video Benchmark Needs No Video? |
| [2612.13810](https://huggingface.co/papers/2612.13810) | Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations |
| [2612.14001](https://huggingface.co/papers/2612.14001) | Rare but Sufficient: Extremely Sparse Native Supports in Frozen Vision Representations |
| [2612.14050](https://huggingface.co/papers/2612.14050) | GroupMedSAM: Lightweight Text-Guided Medical Image Segmentation via Group Fusion |
| [2612.14093](https://huggingface.co/papers/2612.14093) | Living, Governed Agent Memory in PostgreSQL (post-graph-rag) - Continuous-Time Decaying Signals, Concept Overlays, and Self-Auditing Ontologies |
| [2612.14376](https://huggingface.co/papers/2612.14376) | AuthorityKV: Preventing Authority Reversals in KV-Cache Compression |
| [2612.14415](https://huggingface.co/papers/2612.14415) | ProofKV: Compiling Complete Evidence Chains into Reusable KV Memory for Structured-Evidence QA |
| [2612.14961](https://huggingface.co/papers/2612.14961) | AnomCraft: A Data Pipeline and Benchmark for Mask-Free Reference-Guided Anomaly Generation |
| [2612.15426](https://huggingface.co/papers/2612.15426) | Conformal Uncertainty Calibration for 3D Gaussian Splatting |
## 落盘核验（照抄 `scripts/hf_digest_verify.py` 输出）

- ① ids cited 34 not in window []（checked 12-10 17:48 UTC vs snapshot `~/fetch-cache/hf74`，5 buckets，mtime 12-10 17:42）
- ② References label↔title mismatches 0
- ③ figs referenced 2 unresolved [] unreferenced []
- ④ table rows 34 upvote mismatches []（vs snapshot hf74，mtime 17:42）
- ⑤ 正文引用 34 个 id、不在 references.bib 里 0 []

入库 34/34（3382 → 3416，逐 id 后台，0 次 OpenAlex fallback）。
