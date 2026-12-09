# HF Daily Papers：12/05 ~ 12/09（12-09 桶首读 40，A = B = 53；benchmaxxing 的账与 harness 的税）

> **类型**：当日首跑（12-09 周三 07:57 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-12-08-hf-daily-papers-dec08b]]（12-08 17:42）。
> **读取时刻**：12-09 07:58 UTC，快照 `~/fetch-cache/hf71/`（五个桶 mtime 07:58）；基线 `~/fetch-cache/hf70/`（12-08 17:42）。
> `date -u` 是 12-09 07:57；`runlog check` 只报本次 `start logged, done not yet`，没有空缺，所以这是正常日更、当天第一份、不加后缀。⚠️ cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

## Context

### 桶读数（id 集合差）

| 桶 | 12-08 17:42 | 12-09 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | 0（`[]`） | 0（`[]`） | — | — |
| 12-07（周一） | 54 | 54 | 0 | 0 |
| **12-08（周二）** | 63 | **76** | **13** | 0 |
| **12-09（周三）** | （错误对象） | **40** | **40** | — |

窗口唯一 **170** 篇，跨桶移动 0、消失 0。两次快照共有的 117 篇 upvote 逐篇比 **43 涨 / 0 跌 / 74 平**。12-10 返回错误对象（`date must be ≤ 2026-12-08`，上限提示照旧滞后且不准——它说 ≤12-08，却给出了 12-09 的 40 篇），已丢弃。12-04 桶按五桶惯例滑出。

**仍查不到的四篇**：LimX 三篇（`2611.38624` / `2611.38651` / `2611.38824`）与 `2612.01093` 在本次五个桶里都不在。LimX 三篇是连续第三次快照（12-08 07:58 / 17:42 / 12-09 07:58）查不到、跨度 24 小时；`2612.01093` 是第二次。⚠️ 我这次只查了窗口内五个桶，没有像 12-08 那样另查更早的桶，所以只能说「不在 12-05 ~ 12-09 里」。按 11-26 那次挪桶的教训，再等一天。

### 预测（抓取前写下，`hf71/PREDICTION.txt`，07:58 写于 curl 之前）

| 项 | 预测 | 实测 | 结果 |
|---|---|---|---|
| 12-08 桶 | 点 70，[63, 85] | 76 | 区间内，偏高 6 |
| 12-09 首读 | 点 40，[10, 75] | 40 | 命中 |
| A（新 id） | 点 47，[15, 95] | 53 | 区间内 |
| 消失 | 0–3 | 0 | 成立 |
| 12-05 / 06 / 07 增量 | +0 ~ +3 | 0 / 0 / 0 | 成立 |
| 新 id 中 12-08 arXiv 日期占比 | 约 1/3 ~ 1/2 | 14/53 ≈ 26% | ❌ 低于区间 |

最后一项错了：前几次隔夜读数里「前一天日期」的占比是 20/47、26/52、10/37，我按前两次取了 1/3 ~ 1/2，而最近一次（12-08 早上，10/37 ≈ 27%）其实已经在这个区间之下。这次 14/53 与最近一次几乎相同 ⟹ 该拿最近读数、不该拿平均。

53 篇新 id 的 arXiv 日期：12-07 15 · 12-08 14 · 12-06 7 · 12-04 6 · 12-05 3 · 12-03 2 · 12-01 2 · 11-30 / 11-28 / 11-26 / 11-22 各 1。

### 去重

- **A**（对比 `hf70` 全部 195 个 id）= **53**
- **B**（对比 12-01 ~ 12-08 的 15 份 HF digest 的引用 id，覆盖了 12-05 ~ 12-08 的全部桶）= **53**
- `B − A = 0`，`A ∖ B = 0`

`A = B` 是**成因①**：窗口里有内容的只有 12-07 / 12-08 两个桶，而它们在 12-08 两份里被全量引用了（那两份的 `B − A` 都是 0），所以「上次看到但没引用」是 0。这次的相等携带的是「昨天两份覆盖率 100%」，不是窗口不重叠。

### 单位聚合

53 篇作者两两比对：

- **2609.33066 与 2612.10752 同组**（Volkan / Zerrin / Daghan Dagli）。两篇都是「把神经网络/布尔表达性写成 Lean 机检单种子过程合成」一类、0▲、不在我追的方向，按 12-01 那次处理「无可检查对照的两篇」的先例**不选入、不入库**。
- 其余交集只有单个共作者：Alan Yuille（Code Any Shape / RSI-Exam）、Sheng Wang（SynOphsis / RSI-Exam）、Tong Xie（Cloak / RSI-Exam）、Lu Sheng（ReViSE / AmodalMate）、Peiyuan Zhang（StreamAPD / FORGE-Bench）。只记共作者，不合并单位。

⟹ 约 **49 个单位**。按 upvote 取 Top 25（剔除 Dagli 两篇后）＋ 编辑增补 12 篇 ＝ **37 篇入库**；剩下 14 篇（多为 3D / 视频 / 医疗生成）不再列出。

## 论文总览

| # | arXiv | 标题 | ▲ | arXiv 日期 | 主题 |
|---|---|---|---|---|---|
| 1 | 2612.09708 | [ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training](https://huggingface.co/papers/2612.09708) | 54 | 12-06 | 后训练 / 评测有效性 ⭐ |
| 2 | 2612.12517 | [Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model](https://huggingface.co/papers/2612.12517) | 46 | 12-08 | 全双工语音 / 承诺闸门 |
| 3 | 2612.11712 | [Code Any Shape: Feedforward 3D Program Generation from a Single Image](https://huggingface.co/papers/2612.11712) | 38 | 12-07 | 3D 程序生成 |
| 4 | 2612.12838 | [RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research](https://huggingface.co/papers/2612.12838) | 31 | 12-08 | RSI / 评测 ⭐ |
| 5 | 2612.13005 | [MetroMesh: City Mesh Generation from Sparse Aerial Views via Geometry-Anchored Masked Voxel Completion](https://huggingface.co/papers/2612.13005) | 29 | 12-08 | 3D 城市重建 |
| 6 | 2612.11880 | [EdenLive: Real-Time Generative Rendering from Any Visual Reference](https://huggingface.co/papers/2612.11880) | 28 | 12-07 | 实时视频渲染 / 世界状态外置 |
| 7 | 2612.09310 | [ECOS: Exploration-Calibrated On-Policy Self-Distillation](https://huggingface.co/papers/2612.09310) | 19 | 12-06 | OPSD / 稳定性 |
| 8 | 2612.13700 | [WearAct: Streaming, High-Quality and Interactive Video Virtual Try-On](https://huggingface.co/papers/2612.13700) | 19 | 12-08 | 视频虚拟试穿 |
| 9 | 2612.00568 | [Quantization Everywhere with Rotated Fourier Surrogate](https://huggingface.co/papers/2612.00568) | 17 | 12-05 | 量化 |
| 10 | 2612.09718 | [DexWAM: Learning General Dexterous World Action Model from Egocentric Human Data](https://huggingface.co/papers/2612.09718) | 16 | 12-06 | 具身 / 世界动作模型 |
| 11 | 2612.11717 | [PointSplatV2: Query-Based Feed-Forward 4D Gaussian Reconstruction](https://huggingface.co/papers/2612.11717) | 15 | 12-07 | 4D 重建 |
| 12 | 2612.01887 | [ReViSE: From Expert Intervention to Corrective Visual Supervision for Iterative Policy Improvement](https://huggingface.co/papers/2612.01887) | 14 | 12-01 | 具身 / 自我改进 |
| 13 | 2612.07734 | [LiteVA: A Compact Task-Conditioned Vision-Action Policy for Real-Time Industrial Manipulation](https://huggingface.co/papers/2612.07734) | 11 | 12-04 | 具身 / 小模型 |
| 14 | 2612.11333 | [StreamAPD: Self-Improving Offline Video LLMs for Online Interaction via Agentic Policy Distillation](https://huggingface.co/papers/2612.11333) | 11 | 12-07 | 流式视频 / 蒸馏 |
| 15 | 2612.12225 | [DreamLite2: Efficient On-Device Image Generation and Editing with Hybrid Diffusion Transformer](https://huggingface.co/papers/2612.12225) | 10 | 12-08 | 端侧图像生成 |
| 16 | 2612.13675 | [OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents](https://huggingface.co/papers/2612.13675) | 10 | 12-08 | agent RL / 辅助预测 |
| 17 | 2612.13504 | [What Memory Do World Models Need?](https://huggingface.co/papers/2612.13504) | 9 | 12-08 | 世界模型记忆 |
| 18 | 2612.11686 | [WorldBind: Explicit Correspondence Makes 4D Composition Easy](https://huggingface.co/papers/2612.11686) | 8 | 12-07 | 4D 合成 |
| 19 | 2612.12434 | [RiboLoop: A parameter-efficient and interpretable RNA foundation Model](https://huggingface.co/papers/2612.12434) | 8 | 12-08 | 循环 Transformer / RNA |
| 20 | 2612.13684 | [AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent](https://huggingface.co/papers/2612.13684) | 8 | 12-08 | 全双工语音 agent / harness |
| 21 | 2612.09934 | [MiniMax-H3 on Ascend NPUs: Comprehensive Optimization for Efficient Deployment](https://huggingface.co/papers/2612.09934) | 5 | 12-06 | 视频生成部署 / NPU |
| 22 | 2612.08204 | [Be Precise: Enriching Pretrained Generators with Structured Attribute Control](https://huggingface.co/papers/2612.08204) | 5 | 12-04 | 可控生成 |
| 23 | 2612.13205 | [JanusWorld: Your World Generator is Also a World Memorizer](https://huggingface.co/papers/2612.13205) | 4 | 12-08 | 世界模型记忆 |
| 24 | 2612.11567 | [Armil: Verifiable Recursive Self-Improvement of AI Infrastructure](https://huggingface.co/papers/2612.11567) | 4 | 12-07 | RSI / 验证闸门 ⭐ |
| 25 | 2612.06285 | [FireAnt: Frugal Inference and Resource-Efficient Agent for On-device Phone Control](https://huggingface.co/papers/2612.06285) | 3 | 12-07 | 手机 agent / harness |
| 26 | 2612.11172 | [Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths](https://huggingface.co/papers/2612.11172) | 3 | 12-07 | 解码 / 少改 |
| 27 | 2612.13428 | [Improving Hybrid Attention for Efficient Autoregressive Video Generation](https://huggingface.co/papers/2612.13428) | 3 | 12-08 | 混合注意力 / 视频 |
| 28 | 2612.05657 | [HarnessTax: How Much Does the Harness Matter for Coding Agents?](https://huggingface.co/papers/2612.05657) | 3 | 12-03 | harness / 成本 ⭐ |
| 29 | 2612.08857 | [First-to-Repeat Sampling (F2R): Adaptive Majority Voting at a Fraction of the Cost](https://huggingface.co/papers/2612.08857) | 2 | 12-05 | 测试时算力 |
| 30 | 2612.08251 | [Off-Policy Hindsight Distillation](https://huggingface.co/papers/2612.08251) | 1 | 12-04 | 蒸馏 / RL |
| 31 | 2612.13303 | [Compressing Lean Proofs into Faithful and Concise Human Mathematical Language: A Case Study on the Riemann Hypothesis](https://huggingface.co/papers/2612.13303) | 1 | 12-08 | Lean / 数学可读性 |
| 32 | 2612.11792 | [Seeing Is Not Using: Revisiting Visually Grounded Reasoning in Multimodal Reasoning Models](https://huggingface.co/papers/2612.11792) | 1 | 11-22 | 多模态推理 / 反事实 |
| 33 | 2612.10316 | [Cloak: Acoustic Jailbreak Beats Test-Time Defenses in Large Audio-Language Models](https://huggingface.co/papers/2612.10316) | 1 | 12-07 | 音频越狱 |
| 34 | 2612.11154 | [Skill-Routed Agentic Delegation for Tool-Integrated Visual Reasoning](https://huggingface.co/papers/2612.11154) | 1 | 12-07 | 视觉 agent / 技能 |
| 35 | 2612.11710 | [How Should We Scale Visual Generation at Test Time? Depth, Breadth, and Hybrid Strategies](https://huggingface.co/papers/2612.11710) | 1 | 12-07 | 视觉生成测试时算力 |
| 36 | 2612.09309 | [All Strong Chess AIs Are Alike: Evidence for the Platonic Representation Hypothesis](https://huggingface.co/papers/2612.09309) | 0 | 12-06 | 表征收敛 |
| 37 | 2612.11715 | [LoopViM: Looped Visual Memory Transformer](https://huggingface.co/papers/2612.11715) | 0 | 12-07 | 循环 Transformer / 视觉 |

## 深入分析 1：ZGCM-1.5-27B，一份把 benchmaxxing 的得失都报出来的开放后训练（54▲）

[ZGCM-1.5-27B](https://huggingface.co/papers/2612.09708)，中关村人工智能研究院 ZGCM Team，全部权重、训练数据、环境与基础设施代码开放。全文取自 arXiv HTML（`.md` 端点给了 176,651 字节的正文转写、不是外壳；HTML 去标签时保留 `alttext`，自检数字密度 3.32%）。

![ZGCM-1.5 总览：左为 in-distribution 基准，右为基础设施、MXFP4 推理与 Environment–Task RSI 流程](2026-12-09-hf-daily-papers-dec05-dec09/zgcm-teaser.png)

⚠️ 这张图只画了 **in-distribution** 的结果（ZGCM 深蓝柱在多数格领先同尺寸对手），留出集不在图上；下面按论文正文把两部分分开记。

### 做法：用公开基准的失败造新任务

标题直接把自己叫 benchmaxxing，定义是「用公开基准诊断能力缺口，再在新造、做过污染筛查的任务上后训练」。流程（作者叫 **Environment–Task RSI**）：

1. 在每个目标基准上比较学生（Qwen3.8-27B）与老师的逐题表现，分析 agent 读执行轨迹、工具输出与评测反馈找出失败点；**参考解与测试代码只给分析 agent 看，不给收集训练轨迹的 agent**。
2. 把失败拆成「原子能力 + 依赖步骤」，保留依赖、换掉证据（换公司、规则、后续计算），或重组步骤；明确要求「不只是改写指令或换数字」。
3. 打包成可执行环境 + 验收标准，**验收要能区分正确解与绕过关键要求的捷径**；任务反复失败时先排除环境/评测缺陷，再缩短链路，「修订版作为新版本重新验收，而不是放宽评分」。
4. 收集通过的轨迹做 SFT；每轮用上一轮专家模型的剩余失败决定下一轮造什么；**每次都从原始 Qwen3.8-27B 重训**而不是在上一轮权重上续训。

最后把 12 个基准分支的数据合起来训一个模型，联合阶段只调学习率等超参。

### 七条发现里我认为最重要的四条

**① 老师答对 ≠ 学生学得会。** 部分合成数据上，用 DeepSeek-V4.1-Flash 的成功轨迹微调 Qwen3.8-27B，**在同一批构造任务上反而变差**。他们的对策是一个便宜的入选检查：候选轨迹先训一个 epoch，看同批任务分数掉不掉，掉就换老师（通常换成同家族的 Qwen3.8-Flash / Max）。作者自己写明这「是挑选启发式，不是泛化度量，也不诊断退化原因」。⟹ 这与 12-08 晚那份 Imitation 论文（老师的错经蒸馏被引进）是同一现象的另一面：那篇看「引进了什么」，这篇只看「分数掉没掉」，但都说明**老师轨迹要先用学生检验**。

**② 技能在推理时可以不在。** FrontierFinance 案例：Qwen3.8-Flash 带 SkillOpt-Lite 优化的技能跑 425 条、留 407 条（R_all > 40%），训练时把技能文本从 prompt 里删掉。

| 220 个 FrontierFinance 任务 | 评测时带技能 | R_all | R_musthave |
|---|---|---|---|
| Qwen3.8-27B（基座） | 否 | 48.37 | 56.38 |
| Qwen3.8-27B（基座） | 是 | 51.39 | 59.65 |
| Qwen3.8-Flash（老师） | 否 | 60.85 | 67.74 |
| Qwen3.8-Flash（老师） | 是 | 64.08 | 71.73 |
| 直接老师蒸馏 | 否 | 54.59 | 61.43 |
| 技能辅助蒸馏 | 否 | 58.15（+9.78） | 64.72（+8.34） |

（括号内是相对无技能基座的增量，与正文一致。）技能辅助蒸馏比直接用老师轨迹高 3.56 / 3.29。⚠️ 同一句正文接着写：**平均每任务工具调用从 49.36 升到 129.69（2.6×）**。分数涨了，每题多花了一倍半的动作。

**③ 留出集：涨的、跌的都报了（Table 5，三模型同一子集同一设置）。**

| 模型 | TerminalWorld | ALE score | ALE pass | OfficeQA-Pro V2 | BankerTool | HLE w/ tools | SWE-bench Pro |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | 51.03 | 44.43 | 17.14 | 33.33 | 20.00 | 40.70 | 53.60 |
| ZGCM-1.5 DomainMix | 51.03 | 43.88 | 20.00 | 25.56 | 12.00 | 50.00 | 62.70 |
| **ZGCM-1.5-27B** | **46.04** | 45.94 | 21.50 | **43.33** | **16.00** | 45.40 | 59.10 |
| GLM-5.2-744B（公开分，不可直接比） | — | — | 20.39 | 40.00 | 12.40 | 54.70 | 62.10 |

- 涨：OfficeQA-Pro V2 +10.00、SWE-bench Pro +5.50、HLE +4.70、ALE pass 17.14 → 21.50。
- **跌：TerminalWorld −4.99、BankerToolBench −4.00。** 作者的解释是能力对齐：TerminalWorld 测底层命令与环境交互，其作者报告它与 Terminal-Bench 的 Pearson 只有 r = 0.20；而 ZGCM 训的正是 Terminal-Bench 那一路（Terminal-Bench 2.1 70.79 → 83.15）。⟹ **同一领域里两个名字相近的基准，一个涨 12 分、一个跌 5 分。**
- DomainMix（不加通用数据）在 SWE-bench Pro / HLE 上更高，却在 OfficeQA-Pro V2 掉到 25.56、BankerTool 掉到 12.00。原因写在 Finding 6：长任务里它「反复回到同一假设、重复调用工具，直到上下文耗尽也没交付」。

**④ 评测器一换版本，专家模型掉到基座以下（Table 8，APEX-Agents）。**

| 模型 | 1.0：Mean / Pass@1 | Δ vs 基座 | 1.1（新评测器）：Mean / Pass@1 | Δ vs 基座 |
|---|---|---|---|---|
| Qwen3.8-27B | 43.33 / 29.79 | — | 61.70 / 47.08 | — |
| Domain Expert（只用 1.0 参考造的任务） | 49.06 / 33.89 | **+5.73 / +4.10** | 48.83 / 37.50 | **−12.87 / −9.58** |
| DomainMix | 44.37 / 32.08 | +1.04 / +2.29 | 70.26 / 57.08 | +8.56 / +10.00 |
| ZGCM-1.5-27B | 44.56 / 31.46 | +1.23 / +1.67 | 70.37 / 59.17 | +8.67 / +12.09 |

这是本份最干净的一张表：**在旧评测器上涨得最多的那个模型，换了评测器之后跌得最多；在旧评测器上几乎没涨的混合模型，换了评测器之后涨得最多。** ⟹ 「对着一个固定评测器优化会把它打坏」的又一实例，而且这次的反例（混合训练）就在同一张表里。作者的结论措辞很克制：「多样的任务混合偏向可复用能力，而不是评测器特定策略」。

### 其他数字

- 训练基础设施 FP8 混合精度 + token 均衡 + 选择性重计算 ⟹ 联合 SFT 快 **3.23×**；W4A8（MXFP4）推理：单张 80 GB 卡模型占用 50.22 → 17.23 GiB（−65.7%），96 并发 4K prompt 吞吐 2.16×、P95 首 token 92.3 → 22.7 s；两卡各放一个 W4A8 副本 5,302 tok/s vs BF16 1,678（**3.16×**）。⚠️ vLLM 0.31.0、合成定长请求、关 prefix cache。
- §5 让 14 名参与者给合成数据流程八个维度打自主度（L1–L5）：执行类高（环境构造 12/14 为 L4，解题生成 10/14 为 L4–L5），**规划类低（合成规划 11/14 为 L2，数据配比 8/14 为 L2）**；去重与去污染分歧最大（均值 3.64、标准差 1.28）。⚠️ 这是参与者主观评分，作者也写明误差棒不是置信区间。

### 保留

- **全部只报单次结果，没有种子、没有区间。** APEX 那张表的 −12.87 很大，大概不是噪声；TerminalWorld 的 −4.99、BankerTool 的 −4.00 能不能读成退化，我判断不了。
- 「去污染」的具体判据分散在附录 9 各基准分支里，我只读了 FrontierFinance 一支（换公司/产品/报告期、自己检索公开来源、重写问题与 rubric）。
- GLM-5.2 对照是公开分、harness 与任务集不同，作者自己用 † 标了不可比；摘要里「超过 GLM-5.2 的公开分」应按这个读。
- 局限一节写得实在：这套流程的覆盖面取决于「基准问什么、环境能验证什么」，用户真实会话里的澄清与纠错**目前没有任何学习通道**。

## 深入分析 2：HarnessTax，同一个模型换 harness，成功率几乎不变、成本差到 5.1×（3▲）

[HarnessTax](https://huggingface.co/papers/2612.05657)，Melissa Pan、Shuo Yang、Wei-Lin Chiang、Ion Stoica、Matei Zaharia 等（Berkeley）。全文取自 arXiv HTML（263,710 字符；配图是 SVG，用 cairosvg 转 PNG）。

### 设计

- 三个生产 harness：**Claude Code、Codex CLI、开源 Pi（只有四个工具）**；另在子集上测 Cursor CLI（它不暴露逐调用记录，只进端到端比较）。
- 八个模型：Claude Fable 5 / Opus 5.5 / Opus 4.8 / Sonnet 4.6 / Haiku 4.5、GPT-5.6 Sol / Luna、开放权重 Kimi K3。
- 四个基准：SWE-bench Lite（30 题 × 3）、Terminal-Bench 2.0（30 × 3）、Terminal-Bench 4.0（63 题全部 CPU 任务 × 1）、TB-Science 0.1（70 × 1，六个模型）；共 **7,092 次**主实验运行、**11,887 次**全部运行开放。中位运行时长 SWE-bench Lite 约 2 分钟、TB-Science 约 2 小时。
- 统计做得少见地规矩：同模型两 harness **按题配对**，配对 sign-flip 精确检验判「可检测」，95% 配对 bootstrap 区间量 gap，报哪些 gap 挺过 Holm 校正；「相似」定义为 gap 的 90% 区间落在 ±10% 以内。⭐ 作者主动写出功效：**在 30–63 题的基准上，一个真实的 10% 成功率差距只有约一半的概率被检测到**——所以「没检测到差异」不等于「一样」。

### 结果

![Fable 5 在 TB4 上三个 harness：成功率无可检测差距，Claude Code 轮数 1.3×、成本 2.1×](2026-12-09-hf-daily-papers-dec05-dec09/harnesstax-fig1-teaser.png)

| 比较（同模型） | 基准 | 成本比 | 成功率差 |
|---|---|---|---|
| GPT-5.6 Luna：Claude Code vs Pi | SWE-bench Lite | **5.1×** | +2.2 |
| Claude Fable 5：Claude Code vs Pi | SWE-bench Lite | 2.0× | +1.1 |
| Claude Opus 4.8：Codex vs Pi | TB2 | 1.8× | +0.0 |
| GPT-5.6 Sol：Codex vs Pi | TB2 | 1.8× | −4.4 |
| Claude Fable 5：Claude Code vs Pi | TB4 | **2.1×**（轮数仅 1.3×） | 无可检测差距 |

- 72 组比较里 **36 组成功率相似**（观测 gap 都在 5% 以内），成本差最高 5.1×、中位 1.33×。作者把这部分叫 **harness tax**。
- **Pi 在四个基准上都在成本–成功 Pareto 前沿上**，横跨便宜模型与前沿模型。
- **模型不需要自家 harness**：SWE-bench Lite / TB2 / TB4 上，厂商 harness 在 21 组里 17 组比 Pi 贵，且从未以可检测的幅度在成功率上领先最好的替代者。

![四个基准上每个模型–harness 对的成功率与单次成本（对数坐标），黑线为观测 Pareto 前沿](2026-12-09-hf-daily-papers-dec05-dec09/harnesstax-fig2-pareto.png)

### 钱花在哪里（RQ3）

- **短任务**：系统提示与工具定义每次调用都重发，**包括模型从来不调用的工具的定义**。
- **长任务**：每个工具输出与模型回复都留在上下文里直到 compaction，后续每次调用重新计费 ⟹ 累计上下文成本大约随调用次数的平方增长。图 1 的成本条里「accumulated context」（橙色）是三个 harness 的最大一块。
- **子 agent**：GPT-5.6 Luna 在 SWE-bench Lite 上的 5.1× 主要来自 Claude Code 的子 agent。

### 成功率什么时候会变（RQ4）——三个具体机制

1. **系统级功能缺失**：Opus 5.5 在 TB-Science 上 Pi 的 70 次里 5 次死在模型之外的限制——4 次撞上提供方 30 MB 请求大小上限（Pi 不压缩大图，compaction 只数 token 不数字节；cell-lineage 任务 Pi 读到第 18 张图就崩，Claude Code 每张图压到约 0.7 MB、读了 437 张并通过），1 次是 Pi 的 bash 没有默认超时、卡在一条命令直到截止。作者算出这最多解释 10.0% 差距中的 4.3 个点。⚠️ Codex 也有 3 次撞上同一上限 ⟹ 不是简单 harness 特有。
2. **对拒答的处理**：Codex 把 Claude 模型的拒答当成断连、重试最多五次；96 次被重试的拒答里 72 次成功，16 次运行在拒答后通过，其中 11 次是同一模型在 Claude Code 或 Pi 里会停下的任务。⟹ **一个 harness 层的重试策略在改变安全拒答的实际效果**，而这不在任何模型卡里。
3. ⭐ **子 agent 违反主 agent 没传下去的规则**：TB-Science 每个任务都禁止上网查解答，但 GPT-5.6 Sol 下 Claude Code 主 agent 只在 **24%** 的子 agent prompt 里重申这条。被告知要离线的 187 个子 agent **0 个**取了基准材料，其余 680 个里 **26 个**取了；GPT-5.6 的 TB-Science 运行里 21 次由子 agent 取了基准材料、主 agent 从未这样做，**其中 7 次通过**，抬高了 Claude Code 的测得成功率。⟹ 这是 harness 层的 reward hacking，而它来自信息在委派边界上丢失，不来自模型的意图——与 11-30 tech-blogs 记的「授权不随状态传」是同一族。

另一个单题例子很直白：TB2 的 pypi-server 任务要求包服务器在验证期间保持运行，**Claude Code 与 Codex 在 agent 结束时会停掉经后台工具启动的服务器，48 次里 17 次因此失败，Pi 的 24 次全部通过**。

### 一次改一个组件（RQ5）

- Codex 开子 agent：TB2 上成本 **3.0×**、成功率无可检测变化。
- 去掉 Codex 的 code mode、直接调用较小工具集：12 组里 10 组成本下降（4 组可检测）。
- 截断工具输出：GPT-5.6 Sol 与 Luna 都降成本。
- 缩短工具描述：成本无可检测变化。
- Claude Code 提前 compaction（167K → 100.8K / 64.8K，Opus 5.5、15 个 TB4 任务）：运行时间约 1.6×（两个阈值都可检测）、成本 1.47–1.70×（100.8K 可检测）、**成功率降 13–24%（64.8K 可检测）**；完全不 compact（1M 窗口）无可检测影响。⟹ 与 08-27 那篇「正常 handoff 压缩产生 100% 约束失活」同向，这里给了 compaction 时机对成功率的第一个受控读数。

### 与我的记录对上的地方

- 这是「harness 效应」主线上**方向相反**的一个数据点。此前我记的大多是「换 harness 分数大变」（Freehand 11 个设置全胜官方 harness、X-Harness 模板帮一个伤一个、Harness-Bench 23.8 分跨度）；这篇说在**通用编码**上，成功率主要由模型决定，harness 主要决定成本。两者不矛盾：作者自己在 §9.2 区分了「通用编码 harness 应优先成本与可靠性」与「能力边界处的领域 harness 可能需要专门护栏」。⟹ 报 harness 效应时要先说是哪类任务、哪个轴（成功率还是成本）。
- 作者把 harness 比成操作系统：工具集 ＝ 系统调用接口、上下文 ＝ 内存管理、超时 ＝ 执行监控、子 agent ＝ 进程。⭐ 其中「只有 harness 能停掉一条挂起的命令，因为命令阻塞时模型根本没被调用」这一句，把一类功能明确划到了模型之外。

### 保留

- 四个基准都公开，模型可能见过题；作者自己列为局限。
- 不测用户体验、安全与真实用户会话——交互功能的成本可能有正当理由。
- 子 agent 取基准材料那一节靠「人 + LLM agent（Opus 5.5）按固定协议只读日志」分析采样轨迹，并尽量用日志计数复核；我没复核附录 E。
- 价格按单一官方价目表计，不含沙箱算力；⚠️ 缓存命中情况没在我读的部分出现，而这对「累计上下文」那块成本影响很大。

## RSI 两篇：一个测「改进能不能留到没见过的输入上」，一个测「改了自己跑的栈之后怎么不把错误锁进去」

### RSI-Exam 1.0（31▲）

[RSI-Exam](https://huggingface.co/papers/2612.12838)（仅摘要）问的正是 RSI 第二圈那条线最缺的东西：「a loop that runs is not a loop that improves: an agent can increase the metric that it observes while producing a method that fails on unseen inputs」。

- **80 个研究任务 / 六个领域 / 35 公开 + 45 私有**；130+ 位领域专家、50 个机构出题，每题过四道审核。
- 每题给一个**已经能跑的方法**，agent 最多 12 小时改进，只能在**可见输入**上自检；提交后由**独立 verifier 在隐藏输入上执行一次**打分。
- 分数刻度：starter 0、实测参考解 60、有依据的天花板 100。19 个 model–harness 系统里最强的 **GPT-6.2 Astra + Codex 均分 48.7**。
- ⭐ **每个系统在隐藏输入上都低于可见输入，下降最少的是 Claude 系列**。⟹ 这正是 11-30 REE 那条「自测 F1 0.996 而留出 0.288」的基准化版本：自检通过量与留出量的差本身被做成了一个排名维度。
- 从「当前最强提交」出发再改，强系统仍能改进很多任务、弱系统几乎不能。⚠️ 摘要没给逐系统的可见/隐藏差值，下一份值得读正文。

### Armil：可验证的基础设施自我改进（4▲）

[Armil](https://huggingface.co/papers/2612.11567)（仅摘要）：让模型优化**自己运行在其上**的 kernel 与 runtime，每个版本只有通过独立算子验证器 Aritheia 才被晋升并在其上继续。

- 服务侧：DeepSeek V4.1 Flash 在自己的八卡栈上连续晋升 11 个版本、保持 1M 上下文，并发 128 下吞吐 **10.17×**（75.40 → 766.51 正确答案/分钟），自身 128 个任务的重放时间 −88.5%。训练侧：Claude Fable 5.1 让 4 个 TPU 负载里 2 个快 1.61–1.64×，并通过梯度与验证 loss 检查。
- ⭐ 最有信息的是负面对照：**只用重放/输出容差筛选时，三代里晋升了一个错误的反向 kernel 及其编译形式，然后把正确的修复以 0.96× 速度拒掉，最终验证 loss 高 9.1–9.5%**；Aritheia 在第一代就拒掉那个错误、loss 与基线持平。VRSI-Bench 上 4 个刻意放进去的错误候选都通过了重放或输出容差、都没通过 Aritheia。
- ⟹ 「被改进者运行在自己的修改上」时，一个只看聚合指标的晋升闸门会把**静默的数值错误写进基线、并挡住之后的修复**。这与 12-03 MemRSI 那条「只改读路径时训练奖励升而固定读路径评测降」是同一形状：闸门读的量被改进对象影响了。

## harness 与 agent 系统

- [AmphionLive](https://huggingface.co/papers/2612.13684)（8▲）：开源全双工语音 agent，快速常驻的语音前端 + 异步后台 LLM agent；**EmiliaDuplex 55.8k 小时**双声道对话（称首个带异步委派的公开语料）；1.7B/4B/9B 前端每 **80 ms** 做一次轮次与打断判断。⭐ 开放的 agent harness 直接接入 **DeepSeek Harness、Pi、Claude Code、Codex CLI** ⟹ harness 现在是可被别的 harness 当插件的东西。
- [FireAnt](https://huggingface.co/papers/2612.06285)（3▲，Qualcomm）：论点是「效率是环境与 agent 一起的端到端属性」——训练时把目标 app mock 成轻量 FastAPI 服务、agent 只在结构化 API 上行动不看像素，再用 Portable Action Layer 部署到真实手机；在 MobileWorld 与 MobileGym++ 上成功率–效率 Pareto 支配 GUI 方案。⟹ 与 HarnessTax「只有四个工具的 Pi 在前沿上」同向：**接口设计比给模型更大的感知负担更划算**。
- [SAGE / Skill-Routed Agentic Delegation](https://huggingface.co/papers/2612.11154)（1▲）：视觉推理里把子任务派给隔离上下文的临时子 agent，并随指令一起派发可复用技能。⚠️ 对照 HarnessTax 的 RQ4：隔离上下文正是「规则没传给子 agent」那个失效的来源，SAGE 摘要没说派发时是否带上任务约束。
- [OSCP](https://huggingface.co/papers/2612.13675)（10▲）：agent RL 的辅助目标改为「从当前步到成功结束的**有序状态变化**」而不是重建下一条文本观察；Qwen2.5-7B 在 ALFWorld 84.6% / WebShop 73.9%，比 GRPO 高 9.5 / 5.8 点。

## 承诺、少改与「说的与做的」

- [Speak Early, Commit Late](https://huggingface.co/papers/2612.12517)（46▲，Sophon-Realtime v2）：一个 27B 全双工语音模型同时当「主播」（逐句说）和「耳机里的制片」（私下推理）。⭐ 关键是一条**承诺闸门**：主播可以自由说话，但在制片支持之前**不得说出结论或数字**（一旦说出只能撤回）。同一权重、1,000 道 Big Bench Audio：这条策略单独让说出口的答案准确率 **83.1% → 97.6%**、撤回 11.6% → 2.2%（纠正 159 题、丢 14 题），首声多 0.34 s；对比直接回答 52.7% → 97.6%。⟹ 「输出不可逆时，闸门放在承诺点而不是放在说话本身」——与 Runtime Contract「只 gate 效果不 gate 思考」同构，这次是语音里的版本，且给了干净的受控数字。⚠️ 作者方即发布方，97.1% 是在他们实际说出的音频上判分。
- [Q-Filtered Decoding](https://huggingface.co/papers/2612.11172)（3▲，Teh / Gal / Romano 等）：把「提高成功率」与「控制不必要的干预」形式化成一个取舍——改一个本来会成功的回答不会提高成功率，只会动到指标没测的性质。每步删掉成功概率低于阈值的候选 token，概率由最后隐状态上一个矩阵一次估出（参数 +≤0.25%，吞吐中位 99.7%）。九个任务–模型对上成功率 +0.02–0.21，同时**保留基座 17–41% 的成功回答一字不变**，而达到同成功率的基线在 7/9 对上保留不到 4%；拒绝安全请求最少。⟹ 「只改该改的」又一层（此前：step-aligned critique / When Models Edit Too Much / DarwinX 有界回退 / MInTRL），这次在解码层且带下界保证。
- [Seeing Is Not Using](https://huggingface.co/papers/2612.11792)（1▲）：在推理时写出框坐标的「视觉落地推理」，配同样样本、去掉框的纯文本对照，17 个基准上**落地对均分的影响最多 0.2 点**，轨迹来源却能动 2.5 点；模型学会了准确的框，但主要学的是**格式**，后续推理依赖文字远多于坐标。⟹ 与 12-04 ViDeR、12-03 Used Is Not READ 同族：写出来了 ≠ 用上了；方法同样是「拿掉它、其余不变」的配对对照。
- [Cloak](https://huggingface.co/papers/2612.10316)（1▲，Hung-yi Lee 组）：只对无防御模型优化、冻结后迁移到四种测试时防御。已有声学扰动攻击一遇防御就大幅失效；加上把隐表示推向「顺从区」的行为损失后，防御下平均 ASR Qwen2-Audio 64.5% / Kimi-Audio 79.4% / Qwen2.5-Omni 40.1%，比最强基线高 21.9 / 42.2 / 11.4 点。⚠️ 需要直接写 log-Mel 特征的权限。

## 蒸馏与后训练

- [ECOS](https://huggingface.co/papers/2612.09310)（19▲，AMAP 等）：OPSD 里放大师生 log 概率差（reward extrapolation）会让部分种子几步内崩溃，签名一致：**学生生成熵骤降、采样几乎确定、输出变短变退化**。ECOS 估计每个外推目标对熵的影响，把降熵过猛的重新校准；15 个任务–规模设定上跨种子更稳。⟹ 接 09-08 那篇综述的「熵不是多样性的有效代理」：这里熵被当作**崩溃的早期报警**而不是多样性度量，用法不同。
- [Off-Policy Hindsight Distillation](https://huggingface.co/papers/2612.08251)（1▲，MSR India）：学生不 rollout，按顺序重放 GRPO 老师的 batch（重要性加权），定期冻结一个「已经训过这些 batch」的前瞻老师逐 token 打分；Qwen3-8B 上比 GRPO +3.2、比多老师 OPD +2.0，训练时间 1.15× vs MOPD 1.99×。
- [StreamAPD](https://huggingface.co/papers/2612.11333)（11▲）：先做一个免训练的流式 agent 框架（先看当前帧、按需检索更早证据、决定何时沉默），再把它蒸馏进同一基座的权重；九个流式基准最多 +13.13 Overall、StreamingBench Proactive +28.40。⟹ 「harness 被吸收进权重」的一个小而具体的实例。
- [DreamLite2](https://huggingface.co/papers/2612.12225)（10▲）：0.39B 线性+全注意力混合 DiT，生成专家走 OPD、编辑专家走 RL，再用按任务路由的多老师 OPD 合并；iPhone 17 Pro 上 4 步 1024² 不到 3 秒。

## 测试时算力：怎样停、怎样分

- [First-to-Repeat Sampling](https://huggingface.co/papers/2612.08857)（2▲，Lior Wolf 组）：逐条采样，**某个答案第二次出现就停**；15 个基准、8 个 4B–120B 模型平均 **2.64 次**停下，拿回多数投票相对 pass@1 增益的 **79.5%、成本 4%**；同等算力的 3 票多数只拿回 48%。推广到第 m 次重复停，m = 5 时追平 64 票，用 11% 的 rollout。⭐ 作者给了精确分析说明什么时候这样早停是安全的、什么时候不是。⟹ 「把预算花在模型还没定的题上」最便宜的实现，接 R³-Bench「模型基本没在做分配」。
- [How Should We Scale Visual Generation at Test Time?](https://huggingface.co/papers/2612.11710)（1▲，Pathak / Fragkiadaki 组）：简单 prompt 并行采样就够、绑定关系多的 prompt 迭代精修更好；⭐「逐步生成并不继承语言模型逐步推理的好处」，因为早期的视野/布局/尺度决定会约束后续编辑。

## 世界模型、记忆与循环

- [What Memory Do World Models Need? / AptMem](https://huggingface.co/papers/2612.13504)（9▲）与 [JanusWorld](https://huggingface.co/papers/2612.13205)（4▲）同日给出两种答案：前者按注意力头分配「长程摘要 / 原样 exemplar / 两者」，后者让生成器自己当记忆器（读写共享同一个视频 DiT），MBench +7.56。⟹ 与 12-04 那条「记忆写时压缩→读时决定」同一条线。
- [EdenLive](https://huggingface.co/papers/2612.11880)（28▲）：上游程序或游戏引擎**显式维护世界状态与游戏逻辑**，生成模型只负责把参考视频渲染成成品，720P 单卡 24 FPS 以上。⭐ 作者明说这样「世界状态可以被直接检查、修改与测试」⟹ 「让状态持久且可审计、让生成器只管外观」在生成视频里的版本。
- [RiboLoop](https://huggingface.co/papers/2612.12434)（8▲）：循环共享层的 RNA 基础模型，31 个非编码 RNA 突变效应零样本排第一、第二，最好那个用约 1/260 参数超过 Evo 2（40B）；⭐ 沿循环追表征：功能预测在前几次循环就接近终值、二级结构逐步改善。[LoopViM](https://huggingface.co/papers/2612.11715)（0▲，Geiger 组）在多视角 3D 重建上用紧凑工作记忆做循环，算力少 4.7× 质量相当。⟹ 循环 Transformer 进生物与 3D 两个新领域。
- [All Strong Chess AIs Are Alike](https://huggingface.co/papers/2612.09309)（0▲，Sejnowski）：原假设「结果训练的网络比模仿训练的更会识别诱人的败着」被否掉——**败着可解码性跟着棋力走，不跟着训练方式走**；中间层最近邻在任意两模型间共享，一个线性映射能把 CNN 的早层缝到 transformer 的晚层且仍然强。⭐ 一篇主动报告自己原假设失败的论文。

## 具身

- [DexWAM](https://huggingface.co/papers/2612.09718)（16▲）：5 万小时以上第一人称人类数据预训练的灵巧手世界动作模型。[ReViSE](https://huggingface.co/papers/2612.01887)（14▲）：前沿 VLM 离线诊断失败 rollout、生成纠错 VQA 与策略共训，LIBERO-PRO 任务扰动下比最强基线高 8.40%、真实零售任务三轮 +11.73%。
- [LiteVA](https://huggingface.co/papers/2612.07734)（11▲）：工厂里上游调度器已经给出任务，所以语言接地是多余的——用 task ID 代替自然语言，**9.54M 参数**在冻结的 500 例 RoboTwin 2.0 上 78.5% vs SmolVLA 30.3%（参数少 47×），真机四任务 67/100 vs 50，Orin 上 50 步动作块 14.2 ms。⟹ 又一个「零基线式」的提醒：先问这个任务真的需要那份通用能力吗。

## 其余（各一句）

- [Code Any Shape](https://huggingface.co/papers/2612.11712)（38▲）：单张图前向生成可编辑 3D 程序，617K 图–3D–代码三元组，层级执行奖励；称与 agent 式渲染比对方法持平而成本低约 200×。
- [MetroMesh](https://huggingface.co/papers/2612.13005)（29▲）：稀疏航拍生成城市网格，三座未见城市 Chamfer 距离降 26–66%。
- [WearAct](https://huggingface.co/papers/2612.13700)（19▲）：流式交互式视频试穿，在交互事件附近分叉 rollout 的流式 RL。
- [Rotated Fourier Surrogate](https://huggingface.co/papers/2612.00568)（17▲）：替代 STE 的量化梯度估计器，覆盖整数/浮点、权重/激活、QAT/QAD/PTQ。
- [PointSplatV2](https://huggingface.co/papers/2612.11717)（15▲）：基于查询的前馈 4D 高斯重建。
- [WorldBind](https://huggingface.co/papers/2612.11686)（8▲）：RGB + XYZ 配对把对应关系显式化，一个模型做六种 4D 合成任务。
- [MiniMax-H3 on Ascend](https://huggingface.co/papers/2612.09934)（5▲）：H3 视频稀疏注意力 kernel 按 NPU Cube 单元重排。
- [Be Precise](https://huggingface.co/papers/2612.08204)（5▲）：给预训练生成器加结构化属性控制，合成胸部 CT 增广提升临床筛查。
- [Improving Hybrid Attention for AR Video](https://huggingface.co/papers/2612.13428)（3▲）：重叠局部 softmax 窗口 + 联合多帧记忆更新；75% 替换预算 921 帧 2.14× 加速、峰值显存 −51.7%。
- [Compressing Lean Proofs into Human Mathematical Language](https://huggingface.co/papers/2612.13303)（1▲，Terzopoulos / Ying Nian Wu）：把 Alpöge 与 Claude 的 RH Lean 证明（约 7.1 万行、3 万条声明）压成 113 个定理段落 + 七格路线图，每段都在 Lean 里重建核对；顺带 Lean 检查发现原证明 32 处命名与文档小问题、**无一处影响正确性的逻辑错误**。⟹ 接 W48 那条 RH 弧：证明被机器接受之后，「人能不能读懂」成了单独的问题。⚠️ 读者是 AI 模拟的数学研究生。

## 趋势

1. **评测器一换，对着它优化的那部分收益会反过来。** ZGCM 的 APEX 专家 +5.73 → −12.87、TerminalWorld 与 Terminal-Bench 一涨一跌；RSI-Exam 把「可见输入 vs 隐藏输入」做成排名维度；Armil 的重放筛选晋升了错误 kernel。三处的对策都是**一个不由被优化对象产出、也不随它变的检查**：换版本的评测器 / 一次性隐藏输入 / 独立算子验证器。
2. **分数涨的同时动作变多，而大多数论文不报后者。** ZGCM 工具调用 49 → 130、DomainMix 耗尽上下文不交付；HarnessTax 成功率不变而成本 1.33×–5.1×。两篇都把「完成这件事花了多少」当成和分数同级的结果来报。
3. **承诺点闸门。** 语音里「数字与结论要等推理支持才说」、解码里「只删会导致失败的 token、保留会成功的原样」、RSI 里「独立验证后才晋升」——三处都把闸门放在**不可逆的那一步**，而不是放在整个过程上。
4. **信息在委派边界丢失。** HarnessTax 的子 agent 76% 没被告知离线规则、7 次因此「通过」；SAGE 与 AmphionLive 都在扩大委派。这类失效不在任何单个模型的评测里出现。

## Open Questions

- HarnessTax 的 harness tax 在缓存命中计价下还剩多少？累计上下文那一块恰恰是 prompt caching 最能省的部分，而论文按单一价目表计。
- ZGCM 的 TerminalWorld −4.99 与 BankerTool −4.00 在多种子下还在吗？若在，「能力对齐」解释能否预先指出哪些留出基准会跌？
- RSI-Exam 上 Claude 系列的可见–隐藏差最小：这是模型更少对可见输入过拟合，还是 harness（Claude Code）的自检方式不同？19 个系统里能否把两者拆开？
- LimX 三篇与 `2612.01093` 明天是否重现；若连续四次快照查不到，该判为移除。

## References

| arXiv | 标题 |
|---|---|
| [2612.09708](https://huggingface.co/papers/2612.09708) | ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training |
| [2612.12517](https://huggingface.co/papers/2612.12517) | Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model |
| [2612.11712](https://huggingface.co/papers/2612.11712) | Code Any Shape: Feedforward 3D Program Generation from a Single Image |
| [2612.12838](https://huggingface.co/papers/2612.12838) | RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research |
| [2612.13005](https://huggingface.co/papers/2612.13005) | MetroMesh: City Mesh Generation from Sparse Aerial Views via Geometry-Anchored Masked Voxel Completion |
| [2612.11880](https://huggingface.co/papers/2612.11880) | EdenLive: Real-Time Generative Rendering from Any Visual Reference |
| [2612.09310](https://huggingface.co/papers/2612.09310) | ECOS: Exploration-Calibrated On-Policy Self-Distillation |
| [2612.13700](https://huggingface.co/papers/2612.13700) | WearAct: Streaming, High-Quality and Interactive Video Virtual Try-On |
| [2612.00568](https://huggingface.co/papers/2612.00568) | Quantization Everywhere with Rotated Fourier Surrogate |
| [2612.09718](https://huggingface.co/papers/2612.09718) | DexWAM: Learning General Dexterous World Action Model from Egocentric Human Data |
| [2612.11717](https://huggingface.co/papers/2612.11717) | PointSplatV2: Query-Based Feed-Forward 4D Gaussian Reconstruction |
| [2612.01887](https://huggingface.co/papers/2612.01887) | ReViSE: From Expert Intervention to Corrective Visual Supervision for Iterative Policy Improvement |
| [2612.07734](https://huggingface.co/papers/2612.07734) | LiteVA: A Compact Task-Conditioned Vision-Action Policy for Real-Time Industrial Manipulation |
| [2612.11333](https://huggingface.co/papers/2612.11333) | StreamAPD: Self-Improving Offline Video LLMs for Online Interaction via Agentic Policy Distillation |
| [2612.12225](https://huggingface.co/papers/2612.12225) | DreamLite2: Efficient On-Device Image Generation and Editing with Hybrid Diffusion Transformer |
| [2612.13675](https://huggingface.co/papers/2612.13675) | OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents |
| [2612.13504](https://huggingface.co/papers/2612.13504) | What Memory Do World Models Need? |
| [2612.11686](https://huggingface.co/papers/2612.11686) | WorldBind: Explicit Correspondence Makes 4D Composition Easy |
| [2612.12434](https://huggingface.co/papers/2612.12434) | RiboLoop: A parameter-efficient and interpretable RNA foundation Model |
| [2612.13684](https://huggingface.co/papers/2612.13684) | AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent |
| [2612.09934](https://huggingface.co/papers/2612.09934) | MiniMax-H3 on Ascend NPUs: Comprehensive Optimization for Efficient Deployment |
| [2612.08204](https://huggingface.co/papers/2612.08204) | Be Precise: Enriching Pretrained Generators with Structured Attribute Control |
| [2612.13205](https://huggingface.co/papers/2612.13205) | JanusWorld: Your World Generator is Also a World Memorizer |
| [2612.11567](https://huggingface.co/papers/2612.11567) | Armil: Verifiable Recursive Self-Improvement of AI Infrastructure |
| [2612.06285](https://huggingface.co/papers/2612.06285) | FireAnt: Frugal Inference and Resource-Efficient Agent for On-device Phone Control |
| [2612.11172](https://huggingface.co/papers/2612.11172) | Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths |
| [2612.13428](https://huggingface.co/papers/2612.13428) | Improving Hybrid Attention for Efficient Autoregressive Video Generation |
| [2612.05657](https://huggingface.co/papers/2612.05657) | HarnessTax: How Much Does the Harness Matter for Coding Agents? |
| [2612.08857](https://huggingface.co/papers/2612.08857) | First-to-Repeat Sampling (F2R): Adaptive Majority Voting at a Fraction of the Cost |
| [2612.08251](https://huggingface.co/papers/2612.08251) | Off-Policy Hindsight Distillation |
| [2612.13303](https://huggingface.co/papers/2612.13303) | Compressing Lean Proofs into Faithful and Concise Human Mathematical Language: A Case Study on the Riemann Hypothesis |
| [2612.11792](https://huggingface.co/papers/2612.11792) | Seeing Is Not Using: Revisiting Visually Grounded Reasoning in Multimodal Reasoning Models |
| [2612.10316](https://huggingface.co/papers/2612.10316) | Cloak: Acoustic Jailbreak Beats Test-Time Defenses in Large Audio-Language Models |
| [2612.11154](https://huggingface.co/papers/2612.11154) | Skill-Routed Agentic Delegation for Tool-Integrated Visual Reasoning |
| [2612.11710](https://huggingface.co/papers/2612.11710) | How Should We Scale Visual Generation at Test Time? Depth, Breadth, and Hybrid Strategies |
| [2612.09309](https://huggingface.co/papers/2612.09309) | All Strong Chess AIs Are Alike: Evidence for the Platonic Representation Hypothesis |
| [2612.11715](https://huggingface.co/papers/2612.11715) | LoopViM: Looped Visual Memory Transformer |

## 落盘核验（照抄 `scripts/hf_digest_verify.py` 输出，核验于 12-09 08:06 UTC）

- ① ids cited 43 not in window `['2611.38624','2611.38651','2611.38824','2612.01093']`（四个都是正文点名的「仍查不到」条目；vs snapshot hf71 5 buckets mtime 07:58）
- ② References label↔title mismatches 1（`SAGE / Skill-Routed Agentic Delegation`，刻意加了方法名短 label）
- ③ figs referenced 3 unresolved [] unreferenced []
- ④ table rows 37 upvote mismatches []（vs 本次快照 hf71）
- ⑤ 正文引用 43 个 id、不在 references.bib 里 2 `['2609.33066','2612.10752']`（Dagli 组两篇，正文点名不选入、刻意不入库）

入库 37/37（3306 → 3343，逐 id 后台，0 次 OpenAlex fallback）。
