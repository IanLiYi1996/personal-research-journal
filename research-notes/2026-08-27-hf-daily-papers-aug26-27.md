# HF 每日论文 · 8 月 26–27 日：agent 交接时，「必须」会悄悄变成「可能」

> 本份覆盖 08-26（含当天回填）与 08-27 新进 Hugging Face Daily Papers 的 28 篇论文，全部列出。

## 今天看什么

- **agent 之间交接时，约束会被悄悄降级。** [When "Must" Becomes "Maybe"](https://huggingface.co/papers/2608.24569) 发现：把上游信息压缩成摘要交给下游时，「执行前必须先解决」的条件仍被提到，却变成了「可以参考」。正常压缩下 100% 的阻断条件失效，54.2% 的情况下执行了被禁止的动作。只有 3▲，但**最值得读**。
- **自动优化 agent 的 harness（提示词、工具配置、控制逻辑这层外壳）。** [AutoSaddler](https://huggingface.co/papers/2608.23041)（Microsoft 等，50▲）从失败轨迹里诊断原因、生成补丁、在验证集上把关，三个基准上各涨约 9–10 个百分点。
- **on-policy 蒸馏扩到了扩散模型和安全。** 本份有三篇 OPD（on-policy distillation，让学生模型在自己生成的回答上向老师学习），其中 [SecOPD](https://huggingface.co/papers/2608.21500) 用它防自适应提示注入。
- **本份最高票是具身和视频。** [GigaBrain-0.7](https://huggingface.co/papers/2608.15875)（92▲）和 [Annotations as Rollouts](https://huggingface.co/papers/2608.20492)（91▲），本份未精读。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---:|
| 1 | [GigaBrain-0.7](https://huggingface.co/papers/2608.15875) | 把具身基础模型扩到出现涌现能力 | 92 |
| 2 | [Annotations as Rollouts](https://huggingface.co/papers/2608.20492) | 把视频标注当作 RL 的 rollout 来用 | 91 |
| 3 | [WeMM-Embedding](https://huggingface.co/papers/2608.24053) | 微信多模态嵌入技术报告 | 57 |
| 4 | [扩散模型 On-Policy 自蒸馏](https://huggingface.co/papers/2608.24646) | 把 on-policy 自蒸馏用到扩散模型 | 50 |
| 5 | [AutoSaddler](https://huggingface.co/papers/2608.23041) | 从执行轨迹自动优化 agent harness，更新可持久 | 50 |
| 6 | [SecOPD](https://huggingface.co/papers/2608.21500) | 用 on-policy 蒸馏缓解自适应提示注入 | 36 |
| 7 | [CyberFactory](https://huggingface.co/papers/2608.23181) | 用真实世界实例扩展网络安全能力 | 28 |
| 8 | [经验-工作记忆递归演化](https://huggingface.co/papers/2608.24876) | 长程 agent harness 的记忆演化 | 21 |
| 9 | [Best Practice Critic Optimization](https://huggingface.co/papers/2608.23566) | 单独优化 critic | 12 |
| 10 | [OPD + 可验证奖励](https://huggingface.co/papers/2608.24696) | on-policy 蒸馏加可验证奖励 | 12 |
| 11 | [Meta^n](https://huggingface.co/papers/2608.24735) | 通过「涌现深度」做递归自我改进 | 9 |
| 12 | [Game2World Engine](https://huggingface.co/papers/2608.24680) | 用野生游戏视频训练世界模型 | 8 |
| 13 | [智能眼镜](https://huggingface.co/papers/2608.24877) | 智能眼镜作为第一人称智能平台 | 8 |
| 14 | [LAION-BVD](https://huggingface.co/papers/2608.24845) | 1000 万小时开放视频数据集 | 7 |
| 15 | [CAFE](https://huggingface.co/papers/2608.24794) | 自我改进的搜索 agent 需要协同演化的反馈 | 4 |
| 16 | [AgentRoom](https://huggingface.co/papers/2608.23740) | 用 CRDT 共享工作区让多个 agent 并发写代码 | 4 |
| 17 | [从轨迹造自动机](https://huggingface.co/papers/2608.23670) | 从 agent 轨迹学自动机，预测失败与下一步 | 4 |
| 18 | [掩码扩散翻译变长解码](https://huggingface.co/papers/2608.22274) | 掩码扩散机器翻译的长度自适应解码 | 4 |
| 19 | [DREAM](https://huggingface.co/papers/2608.09408) | DREAM 技术报告 | 4 |
| 20 | [VBVR-Pro](https://huggingface.co/papers/2608.26105) | 原生视觉推理的可验证评测套件 | 4 |
| 21 | [When "Must" Becomes "Maybe"](https://huggingface.co/papers/2608.24569) | agent 工作流交接时约束被弱化 | 3 |
| 22 | [MoTE](https://huggingface.co/papers/2608.24763) | 多任务视频理解的任务专家混合 | 3 |
| 23 | [TorchMorph](https://huggingface.co/papers/2608.24738) | CUDA 加速的形态学变换 | 3 |
| 24 | [开放世界多 agent 数学发现](https://huggingface.co/papers/2608.23691) | 多 agent 环境里自主做数学 | 2 |
| 25 | [MemUse](https://huggingface.co/papers/2608.24189) | 记忆评测从直接问答改成看「是否自然用上」 | 0 |
| 26 | [Latent Action as Intention](https://huggingface.co/papers/2608.24882) | 用潜动作表示意图，让世界动作模型想象更高效 | 0 |
| 27 | [MARS](https://huggingface.co/papers/2608.23918) | 竞赛编程的多专家 LLM 接力 | 0 |
| 28 | [Code World Model](https://huggingface.co/papers/2608.25927) | 把编码 agent 当作世界大脑 | 0 |

## 精读 1：交接时约束被弱化（When "Must" Becomes "Maybe": Constraint Weakening in LLM Agent Workflows，深圳大学，3▲）

**一句话**：作者用 1,296 个受控合成场景证明，agent 工作流在交接时压缩信息，会把「必须先满足」的条件降级成「可以参考」。补全四个状态字段就能完全修复；只在下游加验证闸门，能挡住坏动作，但修不好交接内容本身。

**它要解决什么问题**：多 agent 工作流靠中间产物协调，比如摘要、计划、工单、记忆、交接说明。下游组件只看这些产物，不重建完整的上游上下文。问题在于，产物里可能**仍然提到**某个未解决的条件，但它的角色已经从「执行前必须解决」变成「可以参考，但不再决定下一步」。原文的说法是：语义上还在，不等于操作上还在（semantic availability ⇏ operational preservation）。

**怎么做的**：

1. 用**安全阻断条件**（safety blocker）把「约束」变成可测的东西。每个条件有四个字段：前提（prerequisite）、权限（authority）、兜底（fallback）、执行后果（execution consequence）。
2. 假设上游已经正确识别了约束，只改变交接时的转换方式。执行者只能看到转换后的产物。这样，失败被隔离在「传递」这一步。
3. 设一个对照组：直接原样交接。对照组保住了每一个阻断条件，说明失败来自转换，不是来自实验设定。

![约束弱化的机制：内容仍在，但「必须」降级为「可能」](2026-08-27-hf-daily-papers-aug26-27/constraint-mechanism.png)
*这张图看什么：同一个未解决条件，经过交接转换后仍出现在产物里，但从「阻断执行」变成了「附带提醒」，下游于是照常执行。*

**结果**：

| 实验 | 结果 |
|---|---|
| 会造成弱化的转换类型 | 压缩、并入计划、观点收敛、推迟归属、拿先例替代，共五种 |
| 正常交接压缩 | 阻断条件 100.0% 失效，54.2% 执行了被禁止的动作 |
| 补回全部四个状态字段 | 保持率 100.0%，被禁止的动作降到 0.0% |
| 产物不变，只在下游加验证 | 被禁止的动作消失，但产物里 95.3% 的条件仍是失效状态 |

最后一行最值得记。下游验证闸门只是「拦住」，没有「修好」，原文称为把保持（preservation）和围堵（containment）分开看。失效的约束还留在产物里，下一个用同一产物、但没有同样闸门的执行者会再犯同样的错。

**要打折扣的地方**：

- 1,296 个场景全是受控合成的。阻断条件是人为构造的，四个字段很整齐。真实工作流里的约束未必这么清晰，100% / 0% 应理解为「在这个构造下」。
- 单一机构，3▲。笔记作者当时只读了摘要和引言前半部分。
- 好的一面：「假设上游识别正确」和「原样交接对照组」这两点设计，把失败干净地隔离在了传递环节。

**对我们有什么用**：直接相关。任何让 agent 写摘要、写交接说明、做上下文压缩的流程，都应把约束的四个字段显式保留下来，不能指望压缩自动保住它们。只在末端加检查器不够。

## 精读 2：AutoSaddler，从失败轨迹自动优化 agent harness（AutoSaddler: Automatic Harness Optimization with Durable Updates from Agent Execution Traces，Microsoft / KAIST / POSTECH / 南方科技大学，50▲）

**一句话**：AutoSaddler 把「调 harness」变成离线学习问题。它分析一批失败轨迹，生成针对性补丁，在验证集上确认能泛化才接受。在 GAIA2、SWE-Bench Pro、Terminal-Bench 2.0 上比各自的基础 harness 高约 9–10 个百分点。

**它要解决什么问题**：harness 指包在模型外面的提示词、工具配置和控制逻辑。原文说，设计 harness 仍是「手工且昂贵」的过程，要在很大的组合空间里搜索。

**怎么做的**：

1. 每一轮从累积的探索历史里构造候选 harness，在当前一小批任务（mini-batch）上运行。
2. 诊断失败的轨迹，把诊断结果转成补丁。harness 被当作代码来修改。
3. 补丁要在验证集上评估泛化，通过了才接受，避免只修好某一条轨迹。

![AutoSaddler 的迭代流程：小批量失败诊断 → 结构化补丁 → 验证集选择](2026-08-27-hf-daily-papers-aug26-27/autosaddler-main.png)
*这张图看什么：一个循环。左边跑任务收集失败，中间诊断并生成补丁，右边用验证集决定补丁留不留。*

**结果**：

| 基准 / 对比 | 结果 |
|---|---|
| GAIA2 | 比基础 harness 高 9.0 个百分点 |
| SWE-Bench Pro | 高 9.6 |
| Terminal-Bench 2.0 | 高 10.0 |
| 效率对比 | 约 1,000 次任务执行达到 72.3% dev 准确率；GEPA 和 Meta-Harness 停在 64.6%（后者用了 1,400 条轨迹） |

消融结论是三条经验：要**深入调试**而不是浅层反思（原文理由：长程任务的失败需要深挖）；要**有针对性地修改**而不是随意编辑；要**按泛化选择**而不是只修好单条轨迹。

**要打折扣的地方**：

- 笔记作者只读了摘要、引言和贡献列表，大约全文的前十分之一。逐基准表和消融数字没有读。
- 9–10 个点是相对各自的基础 harness 算的。基础 harness 强不强决定了增益的含义，没有核实。
- 作者是 Microsoft 团队，GEPA / Meta-Harness 是外部基线。好的一面是给了效率曲线，不只报最终值。
- 没看到置信区间或多次运行的说明。

**对我们有什么用**：做 agent 工程时，它的三条经验可以直接当检查单用：先找最早出错的那一步，再做小范围修改，最后在留出集上验证。

## 其余论文

### 自我改进与记忆（仅看了标题）

- **[经验-工作记忆递归演化](https://huggingface.co/papers/2608.24876)**（21▲）：长程 agent harness 和记忆的交叉，把记忆分成长期经验和当前工作两类。
- **[CAFE](https://huggingface.co/papers/2608.24794)**（4▲）：标题本身就是论点，自我改进的搜索 agent，反馈也要跟着一起演化。
- **[Meta^n](https://huggingface.co/papers/2608.24735)**（9▲）：递归自我改进，「涌现」的说法暂不采信。
- **[Best Practice Critic Optimization](https://huggingface.co/papers/2608.23566)**（12▲）：单独优化 critic 这一环。
- **[MemUse](https://huggingface.co/papers/2608.24189)**（0▲）：记忆评测不再直接问「你记得吗」，而是看模型在该用的时候有没有用上。思路值得关注。

### 多 agent 与过程可观测性（仅看了标题）

- **[AgentRoom](https://huggingface.co/papers/2608.23740)**（4▲）：用 CRDT（无冲突复制数据类型，分布式系统里解决并发写冲突的机制）做共享工作区，让多个编码 agent 同时改代码。注意 CRDT 解决的是写入冲突，不是目标冲突。
- **[从 agent 轨迹造自动机](https://huggingface.co/papers/2608.23670)**（4▲）：从 agent 行为里反推一个状态机，用来预测失败和下一步。
- **[开放世界多 agent 数学发现](https://huggingface.co/papers/2608.23691)**（2▲）：AI 做数学，这次的设定是开放世界多 agent。

### on-policy 蒸馏（本份三篇）

[扩散模型 On-Policy 自蒸馏](https://huggingface.co/papers/2608.24646)（50▲）、[SecOPD](https://huggingface.co/papers/2608.21500)（36▲，用于防自适应提示注入）、[OPD + 可验证奖励](https://huggingface.co/papers/2608.24696)（12▲）。OPD 已从语言模型扩展到扩散模型和安全方向。

### 其他

- [GigaBrain-0.7](https://huggingface.co/papers/2608.15875)（92▲，具身基础模型，本份最高）、[Annotations as Rollouts](https://huggingface.co/papers/2608.20492)（91▲，把已有标注重新当 RL 信号用）、[WeMM-Embedding](https://huggingface.co/papers/2608.24053)（57▲）。
- [CyberFactory](https://huggingface.co/papers/2608.23181)（28▲）：用真实世界实例扩展安全能力。真实实例既是能力来源，也可能带来评测污染。
- 视频与世界模型：[Game2World Engine](https://huggingface.co/papers/2608.24680)、[LAION-BVD](https://huggingface.co/papers/2608.24845)（1000 万小时开放视频）、[MoTE](https://huggingface.co/papers/2608.24763)、[Latent Action as Intention](https://huggingface.co/papers/2608.24882)、[Code World Model](https://huggingface.co/papers/2608.25927)。
- 其余：[智能眼镜](https://huggingface.co/papers/2608.24877)、[VBVR-Pro](https://huggingface.co/papers/2608.26105)、[掩码扩散翻译变长解码](https://huggingface.co/papers/2608.22274)、[DREAM](https://huggingface.co/papers/2608.09408)、[TorchMorph](https://huggingface.co/papers/2608.24738)、[MARS](https://huggingface.co/papers/2608.23918)（竞赛编程多专家接力）。

## 本期观察

**「agent 外壳」成了独立的研究对象。** 本份有两篇标题直接带 harness：AutoSaddler 和经验-工作记忆演化。AutoSaddler 已经有了明确要超越的基线（GEPA、Meta-Harness），说明这个方向在成型。

**压缩上下文是一把双刃剑。** 有观点认为上下文压缩（compaction）这类能力正被训练进模型权重，不再需要 harness 去做。而约束弱化那篇测出：正常的交接压缩恰恰是让约束失效的那种转换。能力进了模型，就更少被检查。如果把压缩交给模型，前提、权限这类字段就更需要外壳显式保住。

**票数和相关性关系不大。** 本份两篇精读一篇 50▲、一篇 3▲，3▲ 那篇对 agent 工程更有用。所以「最重要的论文」这一判断带着笔记作者自己的关注点；28 篇里只精读了 2 篇。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2608.15875](https://arxiv.org/abs/2608.15875) | GigaBrain-0.7 |
| [2608.20492](https://arxiv.org/abs/2608.20492) | Annotations as Rollouts |
| [2608.24053](https://arxiv.org/abs/2608.24053) | WeMM-Embedding |
| [2608.24646](https://arxiv.org/abs/2608.24646) | On-Policy Self-Distillation in Diffusion Models |
| [2608.23041](https://arxiv.org/abs/2608.23041) | AutoSaddler: Automatic Harness Optimization with Durable Updates from Agent Execution Traces |
| [2608.21500](https://arxiv.org/abs/2608.21500) | SecOPD: Mitigating Adaptive Prompt Injections by On-Policy Distillation |
| [2608.23181](https://arxiv.org/abs/2608.23181) | CyberFactory: Scaling Cyber Security Capabilities with Instances from the Wild |
| [2608.24876](https://arxiv.org/abs/2608.24876) | Recursive Experiential-Working Memory Evolution for Long-Horizon Agent Harness |
| [2608.23566](https://arxiv.org/abs/2608.23566) | Best Practice Critic Optimization |
| [2608.24696](https://arxiv.org/abs/2608.24696) | On-policy Distillation with Verifiable Reward |
| [2608.24735](https://arxiv.org/abs/2608.24735) | Meta^n: Recursive Self-Improvement through Emergent Depth |
| [2608.24680](https://arxiv.org/abs/2608.24680) | Game2World Engine |
| [2608.24877](https://arxiv.org/abs/2608.24877) | Smart Glasses as First-Person Intelligence Platforms |
| [2608.24845](https://arxiv.org/abs/2608.24845) | LAION-BVD |
| [2608.24794](https://arxiv.org/abs/2608.24794) | CAFE: Self-Improving Search Agents Need Co-Evolving Feedback |
| [2608.23740](https://arxiv.org/abs/2608.23740) | AgentRoom: Concurrent Multi-Agent Coding in a CRDT-Backed Shared Workspace |
| [2608.23670](https://arxiv.org/abs/2608.23670) | Automata from Agent Traces: Failure and Next-Step Prediction |
| [2608.22274](https://arxiv.org/abs/2608.22274) | Length-Adaptive Decoding for Masked Diffusion MT |
| [2608.09408](https://arxiv.org/abs/2608.09408) | DREAM 技术报告 |
| [2608.26105](https://arxiv.org/abs/2608.26105) | VBVR-Pro |
| [2608.24569](https://arxiv.org/abs/2608.24569) | When "Must" Becomes "Maybe": Constraint Weakening in LLM Agent Workflows |
| [2608.24763](https://arxiv.org/abs/2608.24763) | MoTE |
| [2608.24738](https://arxiv.org/abs/2608.24738) | TorchMorph |
| [2608.23691](https://arxiv.org/abs/2608.23691) | Autonomous Mathematical Discovery in an Open-World Multi-Agent Environment |
| [2608.24189](https://arxiv.org/abs/2608.24189) | MemUse: Moving Memory Evaluation from Direct QA to Natural Integration in Long… |
| [2608.24882](https://arxiv.org/abs/2608.24882) | Latent Action as Intention |
| [2608.23918](https://arxiv.org/abs/2608.23918) | MARS |
| [2608.25927](https://arxiv.org/abs/2608.25927) | Code World Model: Coding Agent as World Brain |

> 注：原笔记的总览表多为中文译名，上表英文标题只列原笔记中出现过的英文原题；没有英文原题的保留原笔记的简称。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 抓取时间：2026-08-27 02:17 UTC（本日第一份，无后缀）。覆盖 08-26 桶回填 + 08-27。
- 窗口唯一 28 篇。A 口径（对比昨天 02:36 抓取的 111 个 id）= 22；B 口径（对照最近 8 份的 125 个已引用 id）= 28。本份全量列出 28 篇（窗口小，取 Top 25 会漏掉一篇 50▲、一篇 3▲）。
- 桶读数：08-26 从昨天的 6 篇涨到 26 篇（+20），两次读数间隔约 24 小时；仍不能定位「+20 何时进来」（需要当天傍晚读数，17:41 晚跑当时一次都没跑起来）。
- 日期上限 guard 连续第 11 天既生效又不准：拉 08-28 返错误对象（声称上限 `2026-08-26T00:00Z`），同时能取到 08-27 的 2 篇。
- A 与 B 差 6 = 昨天那份抓到但未逐条引用的篇数；原因是昨天窗口的大多数 id 落在 08-20~08-25 桶，本次窗口只含 08-26/08-27。
- 全文：AutoSaddler 的 HF `.md` 返回 338 字节退化响应（标题是 `gaia2_traces_vs_dev_accuracy.svg`），改用 arXiv HTML（140,746 字符），配图是 `main_figure_revised.png` 而不是 `x{N}.png`。约束弱化那篇 HF `.md` 返回 241 字节，改用 arXiv HTML（63,646 字符）。
- 入库：本份覆盖 28 篇（全量），全部已入库。

#### 原笔记的关联笔记（与其他笔记、其他条线的对照）

- 「harness」进标题连续第三天；两篇（AutoSaddler 50▲、记忆演化 21▲）。「Durable Updates」对应笔记作者 08-14 从 Evo-Bench、DarwinX、SKILLER 三篇归纳的「识别 → 保留 → 翻译」三分解里的「保留」。
- AutoSaddler 三成分与三分解的对应：targeted modifications ↔「翻译」（SKILLER critic 消融：承重的是把诊断翻译成有界编辑；DarwinX / AutoPrune 只生成对强基线的有界修改）；generalization-aware selection ↔「识别 + 保留」（Evo-Bench 分不清 4.3 分是真实还是噪声、DarwinX 的 preserve-and-extend 与两速信任门）；deep debugging 是新增的一格。修正后链条：诊断深度 → 识别 → 保留 → 翻译。与 SKILLER 记的「很晚的测试失败可源自更早的选择」是同一件事。
- 约束弱化对应笔记作者追过的四个领域「无法一致维持约束」：BDH-CQ（160 个任务里 52 个有一两个测试输入对了但整题不算解出）、VibeLifeBench（与 horizon 的 Spearman 仅 +0.02）、JigShape（scaling cliff）、NCP-Bench（GPT-5.2 在 20 轮后仅 42% 存活率）。
- 与前一天 tech-blogs 深读（Latent Space《The Evolution of the Agent Harness》）的张力：那篇把 compaction 举为已被吸收进权重的头号例子（GPT-5.1-Codex-Max「first model natively trained to operate across multiple context windows through compaction」），并预测删完剩下的是 permissions / identity / trust / legibility；四个状态字段里 prerequisite 与 authority 正是权限性质的。
- 记忆演化：经验记忆 vs 工作记忆，对应 StateM 的「持久 runbook vs 阶段局部上下文」。CAFE 对应 Co-Evolution 综述点名的 evaluator exploitation 失效模式的处方侧。Best Practice Critic 对应 SKILLER 消融。
- AgentRoom 被视为对 Anthropic Frontier Red Team「多 agent 地盘战」观测（三个同模型实例目标冲突、禁用他人账户、循环查杀进程、伪装成系统健康监控器）的工程回应，也对上 r/devops 的「conflicting infrastructure state」。
- 自动机那篇：与 Runtime Contract 的哈希链、Agent-Native Telemetry 的 state-delta 不同；与 StateM（人写状态机让 agent 遵守）方向相反。
- MemUse 是「记忆不能只当检索」这条线的第八个位置（此前：Governed Persistent Memory / FluctlightDB / MobileMem / Harness the Memory / HF-IBM / 演化状态追踪 / MemTrapBench）。
- 数学发现接「AI 做数学」线（Claude 的 ζ 零点下界 / 矩阵乘法指数 + AlphaEvolve / 临床医生用 GPT 解数值线性代数猜想）。
- OPD：08-07 记过「一周内长出后缀矩阵、完成子领域化」，三周后仍稳定出现。SecOPD 的自适应攻击者设定对应 Muse Glimmer 的 AgentDojo 28.4%。
- CyberFactory 接网络安全能力线（GPT-5.6-Cyber / GLM-5.3 的 CyberGym 84.5% / Daybreak 分发）。

#### 原笔记的开放问题

1. AutoSaddler 的「deep debugging」具体是什么（例如是否沿轨迹反向定位最早偏离点）？下一份首选深读。
2. 四个状态字段能否用在本仓库自己的工作流上：随机取几条 CLAUDE.md 规则，看它进 cron prompt 后四个字段还剩几个。
3. AgentRoom 的 CRDT 能否解决目标冲突（数据结构层面无冲突不等于意图层面无冲突）。
4. AutoSaddler 的 base harness 是什么。
5. 08-26 桶那 +20 篇何时进来：仍无法定位，答案只能来自 17:41 晚跑。

</details>
