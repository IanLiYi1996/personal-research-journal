# HF 每日论文 · 08-01 ~ 08-03：记忆开始被做进模型本体，35B 模型在 ML 工程上逼近 2.8T

- **Date:** 2026-08-03
- **Tags:** #hf-daily-papers #digest #memory #rsi #gui-agent #world-model #ai-for-science

## 今天看什么

- **Metis 提出「记忆基础模型」**：不再给 agent 外挂检索式记忆，而是把一个持续演化的记忆状态放进模型内部，可以端到端训练。同期还有 4 篇记忆论文，从「训进权重」到「当文件系统用」都有。（[Metis](https://huggingface.co/papers/2607.26760)）
- **Frontis-MA1 把「AI 改进 AI」做成了可复现的系统**：35B 模型在 ML 工程基准 MLE-Bench Lite 上从 39% 提到 71%，逼近 2.8T 参数的 Kimi K3，而且是在单张 RTX 4090 上跑的。权重和全套系统已开源。（[Frontis-MA1](https://huggingface.co/papers/2607.28568)）
- **两个反直觉结果值得点开**：BM25 Wins at Scale 发现规模大了以后传统关键词检索 BM25 反而胜出；See2Think 质疑多模态模型是否真的在用中间视觉状态。
- **榜首 AskChem 和 Qwen-UI-Agent**：前者把化学文献里「可追溯的论断」当基本单位做综合，后者是通义的 GUI agent 基座模型技术报告。

## 论文总览表

本期总量小，收录全部 46 篇，按 HF 点赞数（▲）排序。

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [AskChem](https://huggingface.co/papers/2607.28618) | 以「论断」为中心的化学文献综合基础设施 | 292 |
| 2 | [Qwen-UI-Agent](https://huggingface.co/papers/2607.28227) | 面向真实世界的下一代 GUI agent 基座技术报告 | 286 |
| 3 | [Metis](https://huggingface.co/papers/2607.26760) | 记忆基础模型，把记忆做进 backbone | 258 |
| 4 | [Frontis-MA1](https://huggingface.co/papers/2607.28568) | 面向 ML 工程递归自我改进的 AI4AI 模型 | 168 |
| 5 | [PhiZero](https://huggingface.co/papers/2607.28624) | 围绕「物理语言」构建的世界模型 | 160 |
| 6 | [VideoCoCo](https://huggingface.co/papers/2607.27380) | 用代码当思维链，生成物理一致的视频 | 65 |
| 7 | [Memory Decoder at Scale](https://huggingface.co/papers/2607.27919) | 预训练的参数化长期记忆 | 49 |
| 8 | [Beacon](https://huggingface.co/papers/2607.28595) | 判断何时、以及如何做 agentic 视觉推理 | 48 |
| 9 | [BM25 Wins at Scale](https://huggingface.co/papers/2607.26497) | RAG 范式的规模化研究，BM25 在大规模下胜出 | 46 |
| 10 | [Flux-OPD](https://huggingface.co/papers/2607.28022) | 带演化上下文的 on-policy 蒸馏 | 41 |
| 11 | [MPIE-Bench](https://huggingface.co/papers/2607.27616) | 解剖学上合理的多人交互图像编辑基准 | 37 |
| 12 | [ACE-Data-0](https://huggingface.co/papers/2607.28625) | 以人为中心的环境采集，作为具身数据引擎 | 36 |
| 13 | [Beyond Borrowed Histories](https://huggingface.co/papers/2607.27816) | 人物对齐的用户模拟，用于角色扮演评测 | 31 |
| 14 | [RefCaptioner](https://huggingface.co/papers/2607.28509) | 以多张参考图为依据的视频描述 | 25 |
| 15 | [See2Think](https://huggingface.co/papers/2607.26769) | 多模态模型真的用了中间视觉状态吗 | 22 |
| 16 | [SpatialCLI](https://huggingface.co/papers/2607.27703) | 先用空间工具学推理，再脱离工具 | 21 |
| 17 | [β-OPSD](https://huggingface.co/papers/2607.28582) | 用策略优化推导、用自蒸馏训练 | 20 |
| 18 | [Chimera](https://huggingface.co/papers/2607.28611) | 混合视觉扩散 Transformer 的设计与 Chinchilla 式扩展 | 17 |
| 19 | [ShadowDancer](https://huggingface.co/papers/2607.28362) | 从「视频及其影子」学统一的动力学表示 | 17 |
| 20 | [AISPA](https://huggingface.co/papers/2607.28617) | 以用户为中心的系统提示审计 | 15 |
| 21 | [LLM 能执行母单吗](https://huggingface.co/papers/2607.28410) | 测大模型能否执行金融里的母单（大额拆分订单） | 15 |
| 22 | [MemHarness](https://huggingface.co/papers/2607.28272) | 记忆是被重构的，而不是被重放的 | 14 |
| 23 | [Explorative Modeling](https://huggingface.co/papers/2607.27372) | 声称解锁预训练的第三条扩展轴 | 13 |
| 24 | [INTACT](https://huggingface.co/papers/2607.26056) | 免搜索世界模型的同构意图-动作学习 | 13 |
| 25 | [Σ-Mem](https://huggingface.co/papers/2607.27958) | 面向多 agent 系统的在线可靠性记忆 | 12 |
| 26 | [LEDGERMIND](https://huggingface.co/papers/2607.28374) | 受溯源约束的多模态 agentic 推理 | 10 |
| 27 | [QQWorld](https://huggingface.co/papers/2607.28415) | 用分位数-分位数匹配给世界模型做正则化 | 9 |
| 28 | [Echoverse](https://huggingface.co/papers/2607.28074) | 训练 computer-use agent 的深度演化环境 | 9 |
| 29 | [Multi-Head Attention Residuals](https://huggingface.co/papers/2607.27230) | Attention Residuals 的多头推广 | 8 |
| 30 | [文件系统式记忆](https://huggingface.co/papers/2607.26637) | 把 LLM agent 的记忆组织成文件系统并让它演化 | 7 |
| 31 | [N₀-VTLA](https://huggingface.co/papers/2607.23782) | 视觉-触觉-语言-动作模型的规模化 | 5 |
| 32 | [ReToken](https://huggingface.co/papers/2607.28627) | 加一个 token 改善视觉语言模型的检索 | 5 |
| 33 | [从 RLVR 到 RLSVR](https://huggingface.co/papers/2607.23802) | 通过任务变换让奖励可以自我验证 | 4 |
| 34 | [重思投机解码的有损验证](https://huggingface.co/papers/2607.26627) | 投机解码里有损验证的机制、取舍与失效模式 | 4 |
| 35 | [Harness-G](https://huggingface.co/papers/2607.27652) | 面向搜索 agent 的图结构 harness | 3 |
| 36 | [OmniScope](https://huggingface.co/papers/2607.23193) | 全模态模型的模态解耦 token 压缩 | 3 |
| 37 | [AI Tour Meeting](https://huggingface.co/papers/2607.18806) | LLM agent 做团队旅行规划 | 3 |
| 38 | [文本条件的 scaling](https://huggingface.co/papers/2607.29679) | 视觉生成中文本条件的扩展性质 | 2 |
| 39 | [超越几何互补性](https://huggingface.co/papers/2607.28308) | 稀疏 MoE 路由中的相干重叠 | 2 |
| 40 | [Fairness Pruning](https://huggingface.co/papers/2607.28319) | 在 GLU-MLP 层里定位人群偏见 | 2 |
| 41 | [Deep Research 可靠吗](https://huggingface.co/papers/2607.20891) | 误导性知识会诱发错误结论 | 2 |
| 42 | [ExtractBench](https://huggingface.co/papers/2607.29677) | schema 引导的企业文档抽取基准 | 1 |
| 43 | [Meshy T2](https://huggingface.co/papers/2607.28675) | 用 flow matching 快速生成原生网格 | 1 |
| 44 | [评估-验证奖励](https://huggingface.co/papers/2607.29025) | 面向多参考一致性的评估-验证奖励 | 0 |
| 45 | [AMRD](https://huggingface.co/papers/2607.25289) | 轻量化的自适应多教师关系蒸馏 | 0 |
| 46 | [Pedestrian Archetypes Extension](https://huggingface.co/papers/2607.16922) | 为自动驾驶安全测试扩充行人模型 | 0 |

## 精读：Metis，把记忆做进模型本体（Metis: Memory Foundation Model，MemTensor 上海 / 人大 / NUS / 上交 / 同济，▲258）

[arXiv:2607.26760](https://huggingface.co/papers/2607.26760)

**一句话**：Metis 把一个持续演化的记忆状态和读写过程放进 Transformer 内部，解决外挂记忆无法端到端训练、又要额外串行开销的问题，提出「记忆基础模型」这个新范畴。

**它要解决什么问题**：这几年 agent 的很多能力都被「内化」进了基座模型，多模态基座、大推理模型都是这样来的。但 agent 的记忆至今主要靠外部模块：先把历史存进向量库，用的时候检索、重排、拼进提示词。原生的记忆能力基本没人研究。

**怎么做的**：论文把「原生记忆」定义为两件事：

1. backbone 内部有一个**持久且动态演化的记忆状态**；
2. **原生记忆过程**：记忆的读写由模型自己完成，而不是由外部程序编排。

![图 1：外部记忆与原生记忆的三重对比（arXiv:2607.26760）](2026-08-03-hf-daily-papers-aug01-03/metis-x1.png)
*这张图看什么：三个层面对比外挂记忆和原生记忆。架构上，外部记忆和推理是分开的，原生记忆并入 Transformer block；优化上，外部方案的梯度在检索处被阻断（Blocked），原生方案引入 Hyper Memory Parameter，可以端到端求梯度；效率上，外部方案要串行付出准备与适应的额外时间，原生方案可以和原始注意力并行。*

这张图把外挂记忆的三处硬伤讲清楚了：

- **架构**：记忆和推理分开，记忆没法参与表示学习；
- **优化**：检索是不可微的操作，梯度传不过去，记忆模块没法和模型一起训练；
- **效率**：准备（embedding、匹配、重排、拼接）和适应（抽取、摘要）都是串行的额外开销。

Metis 的对策一一对应：把记忆并入 backbone；引入 Hyper Memory Parameter 让它可微；让记忆注意力和原始注意力并行计算。

**结果**：本笔记原文没有摘录 Metis 的具体评测数字，这里不补。论文附录有「Roadmap for Memory Foundation Models」和「Transfer to a Llama Backbone」两节。

**要打折扣的地方**：

- **能否迁移到别家模型**是关键。附录有迁移到 Llama 的一节，但如果只在自家 backbone 上成立，影响有限。
- 和成熟的外挂记忆框架（Mem0、MemGPT 一类）相比的具体收益，需要看原文实验。

**对我们有什么用**：和 agent 工程直接相关。[长程 agent 整理](/research-notes/2026-07-20-long-horizon-agents.md) 里有一条判断：harness 里显式实现的能力，后续会被内化进模型。记忆是这条判断最典型的待验证项，Metis 正是在做这件事。再结合 Boris Cherny「harness 保质期只有半年」的说法（[深读](/research-notes/2026-07-31-blog-harness-shelf-life.md)）：如果原生记忆成立，今天的外挂记忆框架都有被替代的风险，搭 agent 时记忆层不宜做得太重。

## 精读：Frontis-MA1，把「AI 改进 AI」做成可执行的测试床（Frontis-MA1，▲168）

[arXiv:2607.28568](https://huggingface.co/papers/2607.28568)

**一句话**：Frontis-MA1 用「四个程序演化算子 + 执行反馈的 RL + 长程搜索」训练一个 35B 的 ML 工程 agent，在单张 RTX 4090 上把 MLE-Bench Lite 奖牌率从 39% 提到 71%，逼近 2.8T 的 Kimi K3。

**它要解决什么问题**：递归自我改进（RSI，recursive self-improvement）要求 AI 能改进「造 AI 的过程」，也叫 AI4AI。这个话题常年停留在概念或玩具设定。作者认为机器学习工程（MLE）是一个具体、可执行的测试床：任务能跑、能自动打分，有明确的执行反馈。

**怎么做的**：

1. 开源全栈系统 **OpenMLE**，分三层：OpenMLE-Gym（带执行反馈的可验证任务环境）、OpenMLE-RL（学习算子）、OpenMLE-Evo（长程搜索）。
2. 把后训练和推理统一到**四个原子算子**上：Draft（起草方案）、Improve（改进）、Debug（修错）、Crossover（把两个方案交叉组合）。
3. 先用执行反馈的 SFT + RL 训练这些算子（训练数据对所有评测基准做过去重），再把算子组合成长程搜索。学习和进化在同一个循环里。

![图 2：MLE-Bench Lite 结果（arXiv:2607.28568 Fig.1，从 PDF 渲染）](2026-08-03-hf-daily-papers-aug01-03/frontis-fig1.png)
*这张图看什么：左边是所有模型在所有 harness 下的 Medal avg@3，Frontis-MA1-35B（橙色）71.2，排第三，仅次于 Kimi K3 和 GPT-5.6 Sol（都是 72.7），高于 GPT-5.5（68.2）、GLM-5.2、Kimi K2.6、MiniMax M3；右边是模型规模与分数的散点图（横轴对数），35B 的 Frontis 在左上角的 Pareto 前沿上，和 1T–10T 级模型同档。*

**结果**（MLE-Bench Lite，单张 RTX 4090 限 12GB 显存，每任务 12 小时）：

| 配置 | 奖牌率（Medal Average） |
|---|---|
| 基座模型 | 39.39% |
| + OpenMLE-Evo 搜索 | 60.61% |
| + OpenMLE-Evo-Max（与基准无关的经验先验 + 异步搜索） | **71.21%** |

奖牌率指在 Kaggle 式任务上拿到奖牌的比例。71% 超过 GPT-5.5 + Codex，逼近 GPT-5.6 Sol 和 2.8T 的 Kimi K3。

最有说服力的是**双向消融**（在没参与训练的 NatureBench Lite 上）：框架固定、换上训练后的模型，Match-SOTA 从 50% 到 70%；模型固定、换上 OpenMLE-Evo，从 20% 到 50%。说明模型和搜索框架**各自独立有效**，不是只有组合起来才好看。很多「框架 + 模型」的工作只报整体提升，分不清功劳在谁。

**要打折扣的地方**：

- MLE-Bench 本质是 Kaggle 式竞赛，调参和特征工程不等于提出新方法，离「AI 改进 AI 的科研过程」还有距离。
- 对比的闭源模型配置（harness、预算）是否完全对齐，要看原文细节。

**对我们有什么用**：和 agent 工程、LLM 实践都相关。Draft/Improve/Debug/Crossover 这套算子拆法可以直接借鉴到自动化实验 agent 上；「35B 加搜索逼近万亿级模型」也说明，在有执行反馈的任务上，花在搜索和算子设计上的复杂度可以替代参数量。

## 其余论文

**记忆**（与 Metis 同期的另外 4 篇）

- **Memory Decoder at Scale**（▲49）：预训练一个参数化的长期记忆，记忆不再靠检索，而是训进参数里。
- **MemHarness**（▲14）：标题就是论点，「记忆是被重构的，而不是被重放的」，直指当前存-取式记忆和人类认知的错位。
- **Σ-Mem**（▲12）：给多 agent 系统用的在线可靠性记忆。
- **文件系统式记忆**（▲7）：另一条路，把记忆组织成文件系统并让它演化。

**自我改进与蒸馏**

- **Flux-OPD**（▲41）：OPD（on-policy distillation，让学生在自己生成的回答上向老师学）加上随训练演化的上下文。
- **β-OPSD**（▲20）：用策略优化的框架推导、用自蒸馏的方式训练。
- **从 RLVR 到 RLSVR**（▲4）：RLVR 指用可验证奖励做强化学习。这篇不依赖外部验证器，而是把任务改写成模型自己能验证的形式。思路很巧，正好回应 Cherny 说的「自我验证是新瓶颈」（见 [harness 保质期深读](/research-notes/2026-07-31-blog-harness-shelf-life.md)）。
- **Explorative Modeling**（▲13）：声称找到了预训练的第三条扩展轴。
- **AMRD**：轻量的自适应多教师关系蒸馏。

**Agent 与 harness 工程**

- **Qwen-UI-Agent 技术报告**（▲286）：面向真实世界的 GUI agent 基座模型，排第 2，说明 GUI agent 已经进入「做基座」阶段。
- **Echoverse**（▲9）：训练 computer-use agent 的深度演化环境。它此前已以 MSR 博客形式出现在 [Tech Blogs W31h](/tech-blogs/2026-W31h.md)，现在论文也发了。
- **Harness-G**（▲3）：给搜索 agent 设计图结构的 harness，harness 开始有专门的结构设计论文。
- **Beacon**（▲48）：让模型判断「什么时候」该做视觉推理，以及怎么做；「什么时候」这个维度常被忽略。
- **SpatialCLI**（▲21）：先借空间工具学推理，再脱离工具。工具是训练时的脚手架，不是永久依赖。
- **AISPA**（▲15）：从用户角度审计 LLM 应用的系统提示，和同期社区里的 agent 破坏事故讨论相呼应。
- **LEDGERMIND**（▲10）：用结构化证据账本约束多模态 agent 的推理来源。
- **Deep Research 可靠吗？**（▲2）：误导性知识会让 deep research 类产品得出错误结论。
- **AI Tour Meeting**：LLM agent 做团队旅行规划。

**世界模型、具身与视频**

- **PhiZero**（▲160）：围绕「物理语言」构建世界模型，排第 5。
- **VideoCoCo**（▲65）：用代码当思维链（Code-as-CoT）来生成物理一致的视频，很有意思的一招。
- **ShadowDancer**（▲17）：从「视频及其影子」学统一的动力学表示，让视频世界模型能执行任意动作。
- **QQWorld**（▲9）：用分位数-分位数匹配给世界模型做正则化。
- **INTACT**（▲13）：免搜索世界模型的同构意图-动作学习。
- **ACE-Data-0**（▲36）：以人为中心的环境采集作为具身数据引擎。同期博客里有「物理 AI 从采数据到造世界」（World Labs 收购 SceniX）的另一条路线，两条路线并行。
- **N₀-VTLA**（▲5）：把触觉加进视觉-语言-动作模型并扩大规模，触觉模态少见。
- **Meshy T2**：用 flow matching 生成原生网格。

**检索与评测**

- **BM25 Wins at Scale**（▲46）：RAG 范式的规模化研究，结论是规模大了 BM25 胜出。稠密检索并非在所有规模下都占优；如果成立，很多 RAG 系统的技术选型需要重估，值得独立复核。
- **See2Think**（▲22）：多模态模型真的用了中间视觉状态吗？如果答案是否，一大批「视觉思维链」工作的机制解释需要修正。
- **MPIE-Bench**（▲37）：测多人交互图像编辑在解剖学上是否合理。
- **Beyond Borrowed Histories**（▲31）：用与人物对齐的用户模拟来评测角色扮演。
- **ExtractBench**：企业文档抽取基准。

**科学与垂直领域**

- **AskChem**（▲292，本期第一）：以「论断（claim）」为中心的化学文献综合基础设施。不是做检索或摘要，而是把可追溯的论断当基本单位，和 [OpenAI 十项数学进展深读](/research-notes/2026-08-03-blog-openai-ten-math-advances.md) 里强调的可验证性同一个方向。
- **LLM 能执行母单吗？**（▲15）：金融交易执行类任务，测大模型能否执行大额拆分订单。
- **Fairness Pruning**：在 GLU-MLP 层里定位人群偏见。

**架构与效率**

- **Multi-Head Attention Residuals**（▲8）：[Kimi K3 技术报告](/research-notes/2026-07-27-kimi-k3-report.md) 里 Attention Residuals（AttnRes，沿深度方向做注意力的残差连接）的多头推广。K3 报告引用的 AttnRes 是其参考文献 [57]，这篇是后续工作，值得单独追。
- **Chimera**（▲17）：混合视觉扩散 Transformer 的 Chinchilla 式扩展研究。
- **重思投机解码中的有损验证**（▲4）、**OmniScope**（token 压缩）、**ReToken**：效率类工作。

## 本期观察

**记忆正在从 harness 内化进模型。** 5 篇记忆论文同期出现，Memory Decoder 训进权重，文件系统式记忆当文件用，MemHarness 和 Σ-Mem 在中间。Metis 明确提出「记忆基础模型」这个范畴，是结构上最有意义的一步。这和同周博客里 Cherny「harness 保质期半年」的说法互相印证：外挂能力一旦能被训进模型，外挂层就会过期。

**「AI 改进 AI」从表态走向可复现。** 前一周有五家实验室同时公开表态要做递归自我改进（见 [W31 cross-digest](/weekly/2026-W31.md)）；这周 Frontis-MA1 直接给出开源全栈、权重和双向消融。它「35B 在单张 4090 上逼近 2.8T」的结果，和上一期 TurboVLA「0.2B 打平 8.3B」是同一种思路：把复杂度从参数量转移到别处，一个转到架构精简，一个转到搜索和算子设计。

**自我验证和可溯源成了研究对象。** RLSVR 让任务变得可自验证，Beacon 让模型判断何时该推理，β-OPSD 用自蒸馏；AskChem 以论断为中心，LEDGERMIND 做溯源约束，Deep Research 可靠性研究戳穿误导性知识。它们和同周 OpenAI 用 Lean 4 形式化、Google Science One 用 Chain-of-Evidence 是同一趋势的研究侧：AI 做科研，验证机制要内建，而不是事后补。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2607.28618](https://huggingface.co/papers/2607.28618) | AskChem: Claim-Centered Infrastructure for Chemistry Literature Synthesis |
| [2607.28227](https://huggingface.co/papers/2607.28227) | Qwen-UI-Agent Technical Report: Toward Next-Generation Real-World Centric Foundation GUI Agents |
| [2607.26760](https://huggingface.co/papers/2607.26760) | Metis: Memory Foundation Model |
| [2607.28568](https://huggingface.co/papers/2607.28568) | Frontis-MA1: Training an AI4AI Model towards Recursive Self-Improvement in Machine Learning Engineering |
| [2607.28624](https://huggingface.co/papers/2607.28624) | PhiZero: A World Model Built Around Physical Language |
| [2607.27380](https://huggingface.co/papers/2607.27380) | VideoCoCo: Code-as-CoT for Physically-Consistent Video Generation via an Agentic Dual-Engine System |
| [2607.27919](https://huggingface.co/papers/2607.27919) | Memory Decoder at Scale: A Pretrained, Parametric Long-Term Memory |
| [2607.28595](https://huggingface.co/papers/2607.28595) | Beacon: Knowing When and How to Perform Agentic Visual Reasoning |
| [2607.26497](https://huggingface.co/papers/2607.26497) | BM25 Wins at Scale: A Scaling Study of Retrieval-Augmented Generation Paradigms |
| [2607.28022](https://huggingface.co/papers/2607.28022) | Flux-OPD: On-Policy Distillation with Evolving Contexts |
| [2607.27616](https://huggingface.co/papers/2607.27616) | MPIE-Bench: Benchmarking Anatomically Plausible Multi-Person Interaction Editing |
| [2607.28625](https://huggingface.co/papers/2607.28625) | ACE-Data-0: Human-Centric Ambient Capture as Embodied Data Engine |
| [2607.27816](https://huggingface.co/papers/2607.27816) | Beyond Borrowed Histories: Person-Aligned User Simulation for Interactive Role-Playing Evaluation |
| [2607.28509](https://huggingface.co/papers/2607.28509) | RefCaptioner: Multi-Reference Image-Grounded Video Captioning |
| [2607.26769](https://huggingface.co/papers/2607.26769) | See2Think: Do Multimodal Models Really Use Intermediate Visual States? |
| [2607.27703](https://huggingface.co/papers/2607.27703) | SpatialCLI: Learning to Reason With Spatial Tools, Then Without Them |
| [2607.28582](https://huggingface.co/papers/2607.28582) | $β$-OPSD: Deriving with Policy Optimization, Training with Self-Distillation |
| [2607.28611](https://huggingface.co/papers/2607.28611) | Chimera: Designing and Chinchilla-Scaling Hybrid Visual Diffusion Transformers |
| [2607.28362](https://huggingface.co/papers/2607.28362) | ShadowDancer: Teaching Video World Models Any Action by Learning Unified Dynamics Representations from a Video and Its Shadow |
| [2607.28617](https://huggingface.co/papers/2607.28617) | AISPA: User-Centric System Prompt Auditing for Large Language Model Applications |
| [2607.28410](https://huggingface.co/papers/2607.28410) | Can Large Language Models Execute Parent Orders? |
| [2607.28272](https://huggingface.co/papers/2607.28272) | MemHarness: Memory Is Reconstructed, Not Replayed |
| [2607.27372](https://huggingface.co/papers/2607.27372) | Explorative Modeling: Unlocking a Third Pretraining Axis and End-to-End Generation |
| [2607.26056](https://huggingface.co/papers/2607.26056) | INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models |
| [2607.27958](https://huggingface.co/papers/2607.27958) | $Σ$-Mem: An Online Reliability Memory for LLM-based Multi-Agent Systems |
| [2607.28374](https://huggingface.co/papers/2607.28374) | LEDGERMIND: Provenance-Constrained Multimodal Agentic Reasoning with a Structured Evidence Ledger |
| [2607.28415](https://huggingface.co/papers/2607.28415) | QQWorld: Quantile-Quantile Matching for World Model Regularization |
| [2607.28074](https://huggingface.co/papers/2607.28074) | Echoverse: Deep, Evolving Environments for Training Computer-Use Agents at Scale |
| [2607.27230](https://huggingface.co/papers/2607.27230) | Multi-Head Attention Residuals |
| [2607.26637](https://huggingface.co/papers/2607.26637) | Filesystem-Based Memory for LLM Agents: Organization, Evolution, and Sustainability |
| [2607.23782](https://huggingface.co/papers/2607.23782) | $N_0$-VTLA: Scaling Vision-Tactile-Language-Action Model with Latent Tactile Tokens |
| [2607.28627](https://huggingface.co/papers/2607.28627) | ReToken: One Token to Improve Vision-Language Models for Visual Retrieval |
| [2607.23802](https://huggingface.co/papers/2607.23802) | From RLVR to RLSVR: Task Transformation Induces Self-Verifiable Rewards for Open-Ended LLM Self-Improvement |
| [2607.26627](https://huggingface.co/papers/2607.26627) | Revisiting Lossy Verification in Speculative Decoding: Mechanisms, Trade-offs, and Failure Modes |
| [2607.27652](https://huggingface.co/papers/2607.27652) | Harness-G: A Graph-Structured Harness for Search Agents |
| [2607.23193](https://huggingface.co/papers/2607.23193) | OmniScope: Modality-Decoupled Token Compression for Omnimodal Large Language Models |
| [2607.18806](https://huggingface.co/papers/2607.18806) | AI Tour Meeting: Group Travel Planning by LLM Agents |
| [2607.29679](https://huggingface.co/papers/2607.29679) | Scaling Properties of Text Conditioning in Visual Generation |
| [2607.28308](https://huggingface.co/papers/2607.28308) | Beyond Geometric Complementarity: Coherent Overlap in Sparse Mixture-of-Experts Routing |
| [2607.28319](https://huggingface.co/papers/2607.28319) | Fairness Pruning: Locating Demographic Bias in GLU-MLP Layers via Differential Activations |
| [2607.20891](https://huggingface.co/papers/2607.20891) | Is Deep Research Reliable? Misleading Knowledge Induces False Conclusions |
| [2607.29677](https://huggingface.co/papers/2607.29677) | ExtractBench: A Benchmark for Schema-Guided Enterprise Document Extraction |
| [2607.28675](https://huggingface.co/papers/2607.28675) | Meshy T2: Fast Native Mesh Generation with Flow Matching |
| [2607.29025](https://huggingface.co/papers/2607.29025) | Evaluation-Verification Reward for Consistent Multi-Reference Image Editing |
| [2607.25289](https://huggingface.co/papers/2607.25289) | AMRD: Adaptive Multi-Teacher Relational Distillation for Lightweight Speech Emotion Recognition |
| [2607.16922](https://huggingface.co/papers/2607.16922) | Pedestrian Archetypes Extension -- More Pedestrian Models for Autonomous Vehicle Safety Testing |

<details><summary>运行记录（抓取与核验）</summary>

#### 覆盖范围

- 08/01–08/03 抓取窗口（上一份 digest 覆盖至 07/31）。08/01–02 为周末投稿空档（各 0 篇），08/03 仅 8 篇；复查 07/31 桶发现涨到 38 篇（迟到条目），所以本份实际是「周末空档 + 前两日迟到补录」（08/03 新增 + 07/30–31 迟到补录）。
- 逐日调用 HF `daily_papers` API。

#### 去重

延续上期修正后的做法：对照最近 9 份 HF digest 累计 266 个 arXiv id 去重（HF 日期桶会回溯包含旧论文）。窗口唯一 46 篇，去重后新增 46 篇，全部此前未覆盖；因总量小，收录全部 46 篇而非取 Top 25。

#### 主题分布

记忆 5 篇、RSI/AI4AI 与自蒸馏 6 篇、Agent 与 harness 工程 9 篇（篇数最多）、世界模型/具身/视频 8 篇。

#### 入库

本期新增 46 篇，已全部入 `references.bib`（库 1870 条；过程中遇 arXiv 429，靠退避重试 + OpenAlex fallback 分三批完成）。

#### 配图

Metis 配图取自其 arXiv HTML 版；Frontis-MA1 无 HTML 版（图片式 PDF），配图为从 PDF 首页渲染并裁剪。

#### 改写说明

- 原文「Open Questions」五条已并入正文：Metis 迁移性、MLE-Bench 与真实研究的距离进精读「要打折扣」，BM25、See2Think、Multi-Head AttnRes 进「其余论文」对应条目。
- 参考文献表英文原题取自 `references/references.bib`。
- 本期无 `~/fetch-cache/hfNN` 快照，未跑 `hf_digest_verify.py`。

</details>
