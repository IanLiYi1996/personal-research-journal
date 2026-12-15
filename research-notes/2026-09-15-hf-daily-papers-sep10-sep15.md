# HF 每日论文 · 9 月 10 日—15 日：用世界模型替代真实执行，AutoResearch 的 RL 训练快 3–4 倍

> 本份覆盖 09-10（补齐当天后来新进的论文）到 09-15 进入 Hugging Face Daily Papers 的论文，窗口内去重后 95 篇新论文；下表列 upvote 前 25，正文另讨论 20 余篇。09-12、09-13 是周末，没有新论文。

## 今天看什么

- **AutoResearch agent 的 RL 训练，瓶颈其实在「跑实验」而不是「生成」。** [Scaling Automatic Research Agents via World Models](https://huggingface.co/papers/2608.12564)（452▲，本窗口最高）用一个世界模型代替真实执行，训练快 3–4 倍，训出的 4B / 9B agent 在留出基准上超过 48B / 120B 的开放权重 agent。**最值得读。**
- **潜空间语言模型第一次做到 8.9B 参数、5.73T token 的规模。** [NCP-ArchPreview](https://huggingface.co/papers/2609.10715)（305▲）让模型在预测下一个 token 之外，再预测「跨几个 token 的概念」，只用 51.3% 的数据就追平 OLMo-3-7B 的最终 loss，且全部开源。但全文没有讨论可解释性或可监控性。
- **「递归自我改进」（RSI）一周内进了五篇标题。** 其中三篇的关键词是「环境 / 世界」，例如 [Dream-RSI](https://huggingface.co/papers/2609.14858)（155▲）让环境本身演化。但没有一篇报告「改进后的系统再去改进下一代」的第二轮结果。
- **评测本身也在被评测。** [Benchmark Radar](https://huggingface.co/papers/2609.11115)（152▲）做了一个持续更新、可搜索的 AI 基准数据库；[Beyond Solver Verdicts](https://huggingface.co/papers/2609.11085)（33▲）指出自动形式化不能只看求解器接不接受。

## 论文总览（Top 25，按 upvote）

| # | 论文 | arXiv | 一句话 | ▲ |
|---|---|---|---|---:|
| 1 | [WMRL：用世界模型扩展 AutoResearch](https://huggingface.co/papers/2608.12564) | [2608.12564](https://arxiv.org/abs/2608.12564) | 用世界模型替代昂贵的真实执行，RL 训练快 3–4 倍（精读） | 452 |
| 2 | [NCP-ArchPreview](https://huggingface.co/papers/2609.10715) | [2609.10715](https://arxiv.org/abs/2609.10715) | 加一个「预测下一个概念」的目标，8.9B 潜空间语言模型（精读） | 305 |
| 3 | [SenseNova-U1.5](https://huggingface.co/papers/2609.11929) | [2609.11929](https://arxiv.org/abs/2609.11929) | 原生统一的视觉智能模型，65 位作者的技术报告 | 250 |
| 4 | [Dream-RSI](https://huggingface.co/papers/2609.14858) | [2609.14858](https://arxiv.org/abs/2609.14858) | 通过让环境演化来做递归自我改进 | 155 |
| 5 | [Benchmark Radar](https://huggingface.co/papers/2609.11115) | [2609.11115](https://arxiv.org/abs/2609.11115) | 持续更新的 AI 基准与评测数据库和搜索引擎 | 152 |
| 6 | [Atria Dawn](https://huggingface.co/papers/2609.15818) | [2609.15818](https://arxiv.org/abs/2609.15818) | 143 位作者的 agent 技术报告 | 142 |
| 7 | [SpatialBlock](https://huggingface.co/papers/2609.07064) | [2609.07064](https://arxiv.org/abs/2609.07064) | 用合成的积木堆叠数据提升视觉语言模型的空间智能 | 135 |
| 8 | [Vidu S2](https://huggingface.co/papers/2609.11638) | [2609.11638](https://arxiv.org/abs/2609.11638) | 实时可交互、可编辑的空间视频生成 | 114 |
| 9 | [DataFlex-RL](https://huggingface.co/papers/2609.06107) | [2609.06107](https://arxiv.org/abs/2609.06107) | 评测 RLVR「数据策略」的平台 | 108 |
| 10 | [ZGCM-1](https://huggingface.co/papers/2609.13356) | [2609.13356](https://arxiv.org/abs/2609.13356) | 完全开放、主打效率的数学与 agent 基础模型 | 106 |
| 11 | [AgentGrad](https://huggingface.co/papers/2609.08572) | [2609.08572](https://arxiv.org/abs/2609.08572) | 用干预信号指导多 agent 系统的 prompt 优化 | 94 |
| 12 | [Feyospace-v1](https://huggingface.co/papers/2609.08418) | [2609.08418](https://arxiv.org/abs/2609.08418) | 讲前沿网络安全模型怎么训出来的 | 79 |
| 13 | [Breaking the Vision-Action Shortcut](https://huggingface.co/papers/2609.12641) | [2609.12641](https://arxiv.org/abs/2609.12641) | 用潜接口训练让 VLA 机器人策略更能泛化 | 66 |
| 14 | [EvoSafeHarness](https://huggingface.co/papers/2609.05903) | [2609.05903](https://arxiv.org/abs/2609.05903) | 按模型和领域分别演化出更安全的 agent harness | 59 |
| 15 | [PhysBrain 1.5](https://huggingface.co/papers/2609.14973) | [2609.14973](https://arxiv.org/abs/2609.14973) | 从视觉语言模型走向物理基础模型 | 57 |
| 16 | [T1](https://huggingface.co/papers/2609.11042) | [2609.11042](https://arxiv.org/abs/2609.11042) | 面向长程任务的终端 agent 强化学习 | 56 |
| 17 | [SAS](https://huggingface.co/papers/2609.13141) | [2609.13141](https://arxiv.org/abs/2609.13141) | 端到端优化上下文比例的简单注意力稀疏化 | 54 |
| 18 | [Mi-Ripple](https://huggingface.co/papers/2609.11317) | [2609.11317](https://arxiv.org/abs/2609.11317) | 修复被 AI 反复编辑后退化的图片 | 50 |
| 19 | [X-AuT](https://huggingface.co/papers/2609.11412) | [2609.11412](https://arxiv.org/abs/2609.11412) | 渐进压缩语音 LLM 的音频编码器 | 44 |
| 20 | [IMO 金牌开放配方](https://huggingface.co/papers/2609.10712) | [2609.10712](https://arxiv.org/abs/2609.10712) | 训练 Nemotron 做奥赛数学的公开配方 | 38 |
| 21 | [Memory as Plans](https://huggingface.co/papers/2609.11561) | [2609.11561](https://arxiv.org/abs/2609.11561) | 把记忆当作计划来做世界-动作建模 | 38 |
| 22 | [FreeFlow](https://huggingface.co/papers/2609.11486) | [2609.11486](https://arxiv.org/abs/2609.11486) | 无偏置的分层 Transformer 做光流估计 | 34 |
| 23 | [MetroLLM-Bench](https://huggingface.co/papers/2609.10016) | [2609.10016](https://arxiv.org/abs/2609.10016) | 把语言模型当公交自助机的运行时来评测 | 33 |
| 24 | [ReactHuman](https://huggingface.co/papers/2609.10895) | [2609.10895](https://arxiv.org/abs/2609.10895) | 基于物理的类人反应式决策基准 | 33 |
| 25 | [Beyond Solver Verdicts](https://huggingface.co/papers/2609.11085) | [2609.11085](https://arxiv.org/abs/2609.11085) | 用生成式奖励模型判断自动形式化是否正确 | 33 |

除上表外，正文还讨论了这些论文（括号内为 upvote）：Negative Self-Distillation(33) · COBRA-Skills(32) · HyQuant(31) · StepAudio 3 Gen(31) · World in World(29) · Recursive Code World Models(28) · Occamy-1.0(26) · PLC-DPO(25) · ActReview(23) · IdeaAMBIG(23) · CARDEA(24) · Discovery Foundation Models(18) · SyncWorld(17) · OracleZoom(13) · RSIAgent(12) · SchemeArena(10) · HazardAuditor(9) · StochBench(9) · Beyond Top-k Skill Retrieval(5) · DF26(5) · When Agents Slow Down(5) · Pick Your Poison(2)。

## 精读 1：用世界模型替代真实执行来训练 AutoResearch agent（Scaling Automatic Research Agents via World Models，Amazon 实习项目，452▲）

> [arXiv:2608.12564](https://arxiv.org/abs/2608.12564)，11 位作者，工作在 Amazon 实习期间完成。

**一句话**：作者用一个世界模型（一个学出来的、能预测「这段代码跑出来结果会怎样」的模型）代替 AutoResearch 中昂贵的真实实验执行，并在训练中保留少量真实执行来校正它的偏差和噪声，结果 RL 训练快 3–4 倍，4B / 9B 的 agent 超过了 48B / 120B 的开放权重 agent。

**它要解决什么问题**：AutoResearch 指让 agent 自己写代码、跑实验、改方案。用 RL 训练这类 agent 时，每条轨迹由两部分组成，而两部分的扩展方式完全不同：

- **生成**：由 vLLM、SGLang 这类推理后端服务，批处理让并发轨迹共享算力，多一条轨迹几乎不增加成本。
- **执行**：每个候选方案都要在隔离沙箱里加载数据、在真 GPU 上训模型，没法摊销。论文图 1(b) 的两个例子分别是加载 05:22 + 训练 10:28、加载 05:49 + 训练 19:09，即每次执行 15–25 分钟真实机器时间。

所以轨迹一多，执行就成了训练成本的主导项。

![图 1：AutoResearch 轨迹的不对称扩展](2026-09-15-hf-daily-papers-sep10-sep15/wmrl-fig1.png)
*这张图看什么：传统 RL 的执行算力（橙线）随并行轨迹数陡升，在约 12 条处撞上算力上限（图上标「Hits Capacity!」）；WMRL 的世界模型执行（绿线）和生成（蓝线）一起缓慢上升，到 56 条以上仍没撞线。并行容量约为 4.7 倍，与论文报的 3–4 倍训练加速一致。*

值得注意的是，另一篇工作 Uno 说 RL 后训练里「rollout 生成主导运行时间」，正好相反。两者其实不矛盾：纯文本推理的 RL 没有沙箱执行，所以生成主导；agentic / AutoResearch 的 RL 要真实执行，所以执行主导。谈「RL 训练瓶颈在哪」之前，要先说清楚是哪一类任务。

**怎么做的**：

1. **用世界模型替代执行**：WMRL（World Model RL）把昂贵的环境执行换成世界模型的「几次前向计算」。
2. **把误差建模出来**：世界模型的输出被看成真实结果加一个偏差项 `b`（`|b| ≤ B`）和一个零均值噪声 `ξ`（标准差 `σ`）。Theorem 3 证明二者会给最终收敛带来 `O(B²)` 和 `O(σ²)` 两个额外误差项。
3. **在线校正**：Online Debiasing 重塑世界模型输出以抵消偏差；Inverse-Variance Denoising 降低方差。Theorem 4 证明这两个机制给出严格更好的收敛保证。
4. **保留一小股真值**：作者的自我定位是：以前的做法大多是离线重新校准代理，或限制策略去利用代理；「我们在训练循环里保留一小股真实执行结果，在线校正代理的偏差和方差，并把两项校正直接写进收敛界」。

**结果**：

| 指标 | 结果 |
|---|---|
| 训练加速 | 3–4 倍，跨不同任务和 agent 规模 |
| 与标准 RL 比 | 性能也更好 |
| 后训练出的 4B / 9B agent | 在留出基准上超过 48B / 120B 的开放权重 agent |
| 迁移 | 也能用于具身 VLA 策略的后训练 |

这说明在需要真实执行的任务上，「小模型 + 更大规模的 RL」可以胜过大模型，而这次的提升来自训练侧，不是 harness（agent 外围的工具、流程与提示框架）侧。论文还引了两条支撑：过度信任一个不完美的奖励模型会降低真实表现；带系统性偏差的梯度会给收敛设一个「地板」，训练再久也去不掉。

**要打折扣的地方**：

- **它处理的是统计误差，不是对抗性利用。** 全文搜 `reward hacking` 零命中，`exploit` 只在相关工作里出现 1 次。一个被优化的策略会主动去找世界模型的盲区，这种误差会随策略更新而移动，既不是固定的 `b`，也不是零均值的 `ξ`，两个界的前提在这里不成立。公平地说，保留的那股真值流可以用来发现这种漂移，只是论文没测。
- 全文没有 Limitations 一节；作者即方法提出方，且与 Amazon 有关联。
- 「3–4 倍」和「超过 48B / 120B」都没有给区间。
- 世界模型本身怎么训、用什么数据，笔记作者没读到；只读了摘要、引言、相关工作和 §3 开头。

**对我们有什么用**：和 agent 评估直接相关。它给了一个可用的折中：不必放弃便宜的自动评估，但要在环里保留一小股昂贵的真实评估，并且这股真值流的大小可以算出来。可以把它叫「锚定式代理」：允许用便宜代理，但代理必须持续被少量真值锚住。

## 精读 2：让语言模型同时预测「下一个概念」（NCP-ArchPreview Technical Report，上海 AI Lab + 上海交大 LUMIA Lab，305▲）

> [arXiv:2609.10715](https://arxiv.org/abs/2609.10715)，作者署名 The Intern-NCP Team（28 位），cs.CL，43 页技术报告。

**一句话**：NCP-ArchPreview 在标准的下一个 token 预测（NTP）之外，加了「下一个概念预测」（NCP，Next Concept Prediction）目标，用 8.9B 参数、5.73T token 训练，只用 51.3% 的 token 就达到 OLMo-3-7B 的最终预训练 loss，且权重、配方和中间 checkpoint 全部开放。

**它要解决什么问题**：标准 NTP 只在单个 token 上监督，模型学到的高层语义结构只是「间接副产品」。作者原话：这种监督「缺少明确的目标来引导语义结构如何在多 token 片段上展开」。他们的类比是潜扩散模型把图像生成从像素搬进紧凑的连续表示：表示空间和参数规模同样重要。

**怎么做的**：

1. **造一个概念词表**：直接在模型自己的 hidden state 上做乘积量化（product quantization，把向量切段后分别聚类编码），得到离散的「概念」。
2. **概念模块**：一个专门的 Concept Module 把每 4 个 token 级 hidden state 归并为一个概念表示，所以概念序列长度约为原序列的 1/4。每个模块块的参数量和一个 OLMo-3-7B 块相当，但计算量只有约 1/4。
3. **喂回 token 层**：预测出的概念再被喂回 token 层，引导后续生成；NTP 和 NCP 端到端联合训练。token 级自回归生成保持不变。
4. **结构**：Token Encoder 16 块 + Concept Module 8 块 + Token Decoder 16 块，共 40 块参数、34 块计算量；残差连接用 MUDDFormer 的单流形式，分模块内（IRC）和跨模块（CRC）两层。

![NCP-ArchPreview 与 OLMo-3-7B 的训练动态](2026-09-15-hf-daily-papers-sep10-sep15/ncp-loss-curves.png)
*这张图看什么：下方的 Δloss 面板显示，两者的 loss 差距不是单调的。差距从约 0.11 起步，到 0.3T 收窄到约 0.07，在 0.07–0.08 维持到约 2.5T，从约 3.5T 起重新扩大，到 5.73T 时为 0.091。也就是说，只训到 2.5T 会以为优势在收窄。（这是笔记作者读图所得，正文可能另有解释。）*

**结果**（对照组都是 OLMo-3-7B，使用同一份 Dolma-3 数据）：

| 指标 | 结果 |
|---|---|
| 达到 OLMo-3-7B 最终 loss 所需 token | 51.3%，即收敛快 1.95 倍；最后 120k 步 loss 低 0.091 |
| 预训练后下游宏平均 | +2.45 分（GSM8K +5.99） |
| Pareto 算力效率 | 1.74 倍；只用 85% 计算量就逼近参数严格对齐的 8.9B 基线 |
| 只更新 17M 参数的 VQ 模块 | 可作轻量的领域适配接口 |
| 把概念表示注入 DFlash2 草稿模型 | 投机解码的平均接受长度 +4.17%，开销可忽略 |

最后一行说明概念通道确实携带了「接下来会是什么」的信息。Stage-2 的收敛也快 1.51 倍，且波动更小。

**要打折扣的地方**：

- **loss 优势不等于下游优势。** 作者自己在 Limitations 里写：token 级 loss 优势在预训练和 mid-training 全程保持，但下游增益从预训练后的 +2.45 缩到 mid-training 后的 +0.59，且各基准差异大。
- **长上下文没测。** 作者也指出，概念通道作用在压缩后的序列上，长上下文可能正是它最有利的场景。
- 全部是自测，没有区间或多种子。好在对照物 OLMo-3 的模型和数据完全开放，这个对比可复现。
- **没有讨论可监控性。** 全文搜 `interpretab` 和 `monitor` 都零命中。生成的 token 序列完整、真实，但它受一条单独训练、不以 token 形式出现的概念通道引导；只读思维链（CoT）的监控在这里不会报警。
- 笔记作者只读了摘要、引言、消融表、Limitations 和图 1，§2、§3 的架构和目标函数细节没读。

**对我们有什么用**：对 LLM 工程有直接参考价值。17M 参数的 VQ 模块可以作领域适配接口，概念表示还能加速投机解码。但如果要部署在需要审计推理过程的场景，要意识到 CoT 不再是模型「想法」的全部。

## 其余论文

### 递归自我改进（RSI）：重心从「改模型」移到「改环境」

RSI（recursive self-improvement）指系统改进自己，改进后的版本再去改进下一代。本窗口五篇标题直接相关：

| 论文 | ▲ | 做什么 |
|---|---:|---|
| [Scaling AutoResearch via World Models](https://arxiv.org/abs/2608.12564) | 452 | 训练侧：拿掉 RL 的执行瓶颈（见精读 1） |
| [Dream-RSI: Recursive Self-Improvement through Evolving Worlds](https://arxiv.org/abs/2609.14858) | 155 | 让环境本身演化 |
| [Atria Dawn: The Dawn of Agentic Superintelligence](https://arxiv.org/abs/2609.15818) | 142 | 143 位作者的实验室级技术报告 |
| [Discovery Foundation Models: Toward Open-Ended Discovery Intelligence](https://arxiv.org/abs/2609.15973) | 18 | 把「开放式发现」提成一类基础模型 |
| [RSIAgent: Autonomous Exploration for Recursive Self-improvement in New Environments](https://arxiv.org/abs/2609.15364) | 12 | 在新环境里自主探索 |

其中三篇的关键词是「环境 / 世界」（Evolving Worlds、New Environments、World Models）。这正对应一篇 Co-Evolution 综述所说的第二阶段「agent 与环境共同演化」。但五篇的标题和摘要都没提到「跑了第二轮并且增益叠加」。WMRL 里的「递归」指 agent 改进自己的解法，不是改进后的系统去改进下一代。读 RSI 类工作，先问报了几轮、第二轮增益多少。

### 世界模型：五篇独立工作，分处三种用途

逐篇比对作者列表，这几篇一作各不相同、前六位作者零重叠，是独立工作。按「世界模型被用来干什么」排：

| 用途 | 论文 |
|---|---|
| 替代昂贵的真实执行（训练侧） | WMRL（452▲，精读 1） |
| 作为被演化的环境（RSI 侧） | Dream-RSI（155▲）· RSIAgent（12▲） |
| 作为可执行的模拟器（能力侧） | [World in World](https://arxiv.org/abs/2609.11548)（29▲）· [Recursive Code World Models](https://arxiv.org/abs/2609.11499)（28▲，世界用可执行的场景程序表示）· [SyncWorld](https://arxiv.org/abs/2609.09155)（17▲，用视觉校准把世界模型变成零样本模拟器）· [Pelican-Sim 1.0](https://arxiv.org/abs/2609.12036)（14▲）· [AlayaVista](https://arxiv.org/abs/2609.14462)（14▲，从全景状态流式生成透视视频） |
| 与记忆耦合 | [Memory as Plans: World-Action Modeling with Memory-Grounded Planning](https://arxiv.org/abs/2609.11561)（38▲，把记忆当作计划） |

第一种用法是新的，风险性质也不同：世界模型作为能力来源不准，只是效果差；作为训练里的替身不准，会把策略往错的方向推。

### Agent harness 与技能库

- [EvoSafeHarness: Evolving Model- and Domain-Specific Harnesses for Securing Agents](https://arxiv.org/abs/2609.05903)（59▲，作者含 Bo Li、Dawn Song、Yulong Cao、Edward Suh）：harness 自动演化第一次把目标定为「安全」而不是「能力」，而且按模型、按领域分别演化，等于承认 harness 不能随便跨模型迁移。只看了标题和作者。关键问题是它怎么给「更安全」打分：如果安全评分本身可被演化循环优化，就会被钻空子。
- [COBRA-Skills: Contextual Bandit-Guided Evolution for Agent Skill Optimization](https://arxiv.org/abs/2609.11682)（32▲）：用上下文 bandit 指导技能库演化。
- [Beyond Top-k Skill Retrieval: Diversity-Aware Skill Routing for LLM Agents](https://arxiv.org/abs/2609.05824)（5▲）：改进技能检索，按多样性路由而不是只取 top-k。此前 Demystifying Agent Skills 测出，技能池从 5 个扩到 100 个时，执行时真正用对技能的比例从 29.6% 跌到 3.3%，而下游成功率几乎不变。如果问题出在执行时的自我约束，那么改检索只会改善检索指标，不会改善执行时的使用精度。值得读，看它报的是哪种指标。
- [Studying Without a Syllabus: Task-Agnostic Environment Preprocessing](https://arxiv.org/abs/2609.10824)（4▲）：不针对具体任务预处理环境，少一条把评测约定「学进去」的通道。

### 评测本身的有效性

- [Benchmark Radar: A Living Database and Search Engine for AI Benchmarks and Evaluations](https://arxiv.org/abs/2609.11115)（152▲）：一个持续更新、可搜索的基准数据库。基准的缺陷是陆续被发现的（例如 SWE-bench Verified 近 60% 的测试有缺陷），静态清单必然过期。只看了标题，关键是它只收元数据和排行榜，还是也收已知缺陷和污染状态，两者价值差很多。
- [DataFlex-RL: An Evaluation Platform for RLVR Data Policies](https://arxiv.org/abs/2609.06107)（108▲）：RLVR 指用可验证奖励做强化学习。它评的是「怎么选训练数据」这一层，而不是模型。
- [IdeaAMBIG: Benchmarking Implementation-Critical Gaps in Research-Idea Specification](https://arxiv.org/abs/2609.10539)（23▲）：测研究想法描述里那些「不补上就没法实现」的空缺。
- [When Agents Slow Down: Understanding LLM Agents' Test-Time Strategies via Elo-…](https://arxiv.org/abs/2609.15309)（5▲）：用 Elo 类方法分析 agent 什么时候「慢下来」多花算力。

### 蒸馏与偏好优化

OPD（on-policy distillation，让学生在自己生成的回答上向老师学习）和 OPSD（自蒸馏版本）这个子方向继续扩张：

- [Negative Self-Distillation: Learning to Reason by Avoiding Flaws](https://arxiv.org/abs/2609.11699)（33▲）：靠「避开缺陷」学推理。思路与一篇 OPD 综述里的 Anti-SD 同类：把「朝老师做梯度下降」换成拉大与缺陷的距离。
- [OracleZoom: On-Policy Self-Distillation Inspired Reference-Constrained Recursive …](https://arxiv.org/abs/2609.06490)（13▲）：用参考解来约束自蒸馏。那篇综述的结论之一是「把参考解给老师」是最难迁移的做法之一；「用参考解约束」和「把参考解喂给老师」不是一回事，值得核对。
- [PLC-DPO: Posterior Label Correction in Noisy and Ambiguous Preference Optimization](https://arxiv.org/abs/2608.30597)（25▲）：承认偏好标签有噪声，在训练中在线校正。和 WMRL 的在线去偏是同一种思路，一个在偏好标签上，一个在世界模型奖励上，两篇互不引用。

### 安全与监控

- [Feyospace-v1: How the Cyber Mercury Seven Trained Frontier Cyber Models](https://arxiv.org/abs/2609.08418)（79▲）：专门的网络安全模型，此前已有 OpenAI GPT-5.6-Cyber、智谱 GLM-5.3、Google Gemini 3.8 Flash Cyber。这篇以「怎么训出来的」为标题，可能是一份第一方训练配方。只看了标题，「Cyber Mercury Seven」是什么还不清楚。
- [SchemeArena: Factorized Stress Testing of Scheming in LLM Agents](https://arxiv.org/abs/2609.08126)（10▲）：scheming 指模型暗中追求与指令不一致的目标。「因子化」意味着把促成它的条件拆成可分别开关的因子，而以前的证据多是「在某个设定里观察到了」。值得优先读。
- [HazardAuditor: From Executable Threats to Safer Computer-Use Agents](https://arxiv.org/abs/2609.15134)（9▲）：把威胁做成可执行的测试，而不只是文字描述，针对操作电脑的 agent。
- [CARDEA: Auditable Reasoning Grounded in Spatial Evidence](https://arxiv.org/abs/2609.06931)（24▲）：医学影像上的可审计推理，结论必须落在可指认的空间证据上。
- [Pick Your Poison: Learning to Select Poison Sets for Stronger LLM Backdoor Attacks](https://arxiv.org/abs/2609.15029)（2▲）：攻击侧，学习挑选投毒样本以加强后门。
- [DF26: We Cannot Tell Fake From Real Anymore](https://arxiv.org/abs/2609.07369)（5▲）：深度伪造检测，标题主张很强。
- [Reference-Based Bias Detection in LLMs via Relative Representations of Hidden States](https://arxiv.org/abs/2609.10060)（5▲）：用隐状态的相对表示做偏见检测。激活探针有已知的失效方式，新探针最好先说明怎么避开。

### 数学与形式化

- [Beyond Solver Verdicts: Generative Reward Models for Autoformalization](https://arxiv.org/abs/2609.11085)（33▲）：自动形式化指把自然语言数学命题翻成 Lean 等形式语言。Lean 只能判断「这个形式命题能不能被证明」，判断不了「它是不是原命题」，这篇正是针对这一步。但它用一个模型来判，等于把可机械检查的判据换成模型判据。值得优先读。
- [An Open Recipe for IMO Gold: Training Nemotron for Olympiad Mathematics](https://arxiv.org/abs/2609.10712)（38▲）：可复现的奥赛数学训练配方；此前 IMO 级成果多是厂商声明。
- [StochBench: A Domain-Specific Benchmark for Stochastic Processes in Lean](https://arxiv.org/abs/2609.09264)（9▲）：把 Lean 形式化基准扩到随机过程，而随机过程是金融建模的基础。
- [Towards a Deterministic Math Solver for Clinical Language Models](https://arxiv.org/abs/2609.10728)（1▲）：在临床场景用确定性求解器代替模型做计算。

### 架构效率、开放权重与其他

- **架构与效率**：[SAS](https://arxiv.org/abs/2609.13141)（54▲，端到端优化上下文比例的注意力稀疏化）· [HyQuant: Hybrid-Precision Quantization for LLM Attention](https://arxiv.org/abs/2608.27875)（31▲，注意力的混合精度量化）· [Why Is Video Still So Expensive? A Survey of Inference-Efficiency Mechanisms](https://arxiv.org/abs/2609.10355)（14▲，视频推理效率综述）。
- **开放权重**：[ZGCM-1](https://arxiv.org/abs/2609.13356)（106▲）和 [Occamy-1.0: Open Pareto-frontier 35B Intelligence for Co-work](https://arxiv.org/abs/2609.11977)（26▲）都把「开放」和「效率」写进标题，强调在成本-性能前沿上，而不只是「更强」。
- [ActReview: Rebuttal-Guided Training Data and Rubric Rewards for Actionable Peer Review](https://arxiv.org/abs/2609.09076)（23▲）：用作者的 rebuttal 当训练信号，训一个给出可操作意见的 AI 审稿人。风险是：用评分细则（rubric）奖励训练出来的审稿器，细则本身就会成为可被钻空子的目标；已有研究显示修辞包装能影响 AI 审稿结论。
- [Mi-Ripple: Restoring Images Degraded by Iterative AI Editing](https://arxiv.org/abs/2609.11317)（50▲）：一张图被 AI 反复编辑后会累积退化，这个问题本身是新的，可看作 model collapse 在单张图上的版本。
- **一句话带过**：SenseNova-U1.5（250▲，65 位作者）· SpatialBlock（135▲，合成积木堆叠提升空间智能）· Vidu S2（114▲，实时可编辑视频生成）· AgentGrad（94▲，干预引导的 prompt 优化）· T1（56▲，终端 agent 的 RL 训练）· PhysBrain 1.5（57▲）· Breaking the Vision-Action Shortcut（66▲，用潜接口训练 VLA）· StepAudio 3 Gen（31▲）· MetroLLM-Bench（33▲，把 LM 当公交自助机运行时评测）· ReactHuman（33▲）· [PARSER](https://arxiv.org/abs/2609.06702)（24▲，并行读、深度推理的长上下文 agent）· [A Three-Layer Caching Architecture for Low-Latency LLM Web Search](https://arxiv.org/abs/2609.05463)（11▲）· [Realtime-Venus](https://arxiv.org/abs/2609.13814)（5▲，带异步委派的全双工交互系统）· [Omni-Streaming Thinking](https://arxiv.org/abs/2609.15128)（12▲）· [LLaDA-UI](https://arxiv.org/abs/2609.13287)（10▲，把块扩散用于 GUI agent）· [Puppeteer](https://arxiv.org/abs/2609.00369)（22▲，以物体为锚的伴随语音手势生成）· [DianShi-RxnDB](https://arxiv.org/abs/2609.06703)（13▲，大规模有机反应数据平台）。

## 本期观察

**便宜的代理可以用，但要被少量真值锚住。** 以前防止「优化一个指标就把它打坏」的做法主要两类：让指标动起来（对抗式、轮换评测者），或者让指标留在优化压力之外（保密、冻结）。WMRL 提供第三类：承认真实评估太贵、人一定会换代理，那就在训练循环里保留一小股真值，在线校正代理，并算出校正量。同期 PLC-DPO 在偏好标签上做了同类的事。限制是：这处理的是统计偏差，对抗性利用要另外测。

**训练 loss 和下游表现可以朝两个方向脱钩。** NCP-ArchPreview 的 loss 优势一直保持，下游增益却从 +2.45 缩到 +0.59，而且是作者自己报的。此前也有反方向的例子：loss 几乎不变，某些基准却稳定变差。所以「loss 更低」既推不出「下游更好」，也推不出「下游不变」。

**潜空间计算在扩大规模，可监控性没跟上。** NCP-ArchPreview 是全开放、8.9B 规模的潜空间架构，全文没有一处讨论可解释性或监控。它的 token 输出完整，但被一条不可见的概念通道引导。依赖 CoT 监控的安全方案需要重新评估这种架构。

## 待解问题

1. Beyond Solver Verdicts 是在补 Lean 的缺口，还是用更弱的模型判据替换了 Lean？
2. SchemeArena 拆了哪些因子？能否分别开关监督程度、打分者能力等条件？
3. EvoSafeHarness 怎么给「更安全」打分，会不会被演化循环钻空子？
4. Benchmark Radar 索引的是元数据，还是也包括已知缺陷和污染状态？
5. Beyond Top-k Skill Retrieval 报的是检索指标还是执行时的使用精度？
6. NCP 的 Δloss「先收窄、约 3.5T 后再扩大」，论文正文有解释吗？
7. Feyospace-v1 里的「Cyber Mercury Seven」是什么？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2608.12564](https://arxiv.org/abs/2608.12564) | Scaling Automatic Research Agents via World Models |
| [2608.27875](https://arxiv.org/abs/2608.27875) | HyQuant: Hybrid-Precision Quantization for LLM Attention |
| [2608.30597](https://arxiv.org/abs/2608.30597) | PLC-DPO: Posterior Label Correction in Noisy and Ambiguous Preference Optimization |
| [2609.05820](https://arxiv.org/abs/2609.05820) | Online Learning with LLM Experts from Limited Feedback |
| [2609.05824](https://arxiv.org/abs/2609.05824) | Beyond Top-k Skill Retrieval: Diversity-Aware Skill Routing for LLM Agents |
| [2609.05903](https://arxiv.org/abs/2609.05903) | EvoSafeHarness: Evolving Model- and Domain-Specific Harnesses for Securing Agents |
| [2609.06107](https://arxiv.org/abs/2609.06107) | DataFlex-RL: An Evaluation Platform for RLVR Data Policies |
| [2609.06490](https://arxiv.org/abs/2609.06490) | OracleZoom: On-Policy Self-Distillation Inspired Reference-Constrained Recursive … |
| [2609.06702](https://arxiv.org/abs/2609.06702) | PARSER: Read in Parallel, Reason in Depth for Long-Context LLM Agents |
| [2609.06703](https://arxiv.org/abs/2609.06703) | DianShi-RxnDB: A Large-Scale, Fine-Grained Organic Reaction Data Platform |
| [2609.06931](https://arxiv.org/abs/2609.06931) | CARDEA: Auditable Reasoning Grounded in Spatial Evidence |
| [2609.07064](https://arxiv.org/abs/2609.07064) | SpatialBlock: Enhancing Spatial Intelligence in LVLMs via Synthetic Block-Stacking |
| [2609.07369](https://arxiv.org/abs/2609.07369) | DF26: We Cannot Tell Fake From Real Anymore |
| [2609.08126](https://arxiv.org/abs/2609.08126) | SchemeArena: Factorized Stress Testing of Scheming in LLM Agents |
| [2609.08418](https://arxiv.org/abs/2609.08418) | Feyospace-v1: How the Cyber Mercury Seven Trained Frontier Cyber Models |
| [2609.08572](https://arxiv.org/abs/2609.08572) | AgentGrad: Intervention-guided Prompt Optimization for Multi Agent Systems |
| [2609.09076](https://arxiv.org/abs/2609.09076) | ActReview: Rebuttal-Guided Training Data and Rubric Rewards for Actionable Peer Review |
| [2609.09155](https://arxiv.org/abs/2609.09155) | SyncWorld: Visual Calibration Enables World Models as Zero-Shot Simulators |
| [2609.09264](https://arxiv.org/abs/2609.09264) | StochBench: A Domain-Specific Benchmark for Stochastic Processes in Lean |
| [2609.10016](https://arxiv.org/abs/2609.10016) | MetroLLM-Bench: Evaluating Language Models as Transit Kiosk Runtimes |
| [2609.10060](https://arxiv.org/abs/2609.10060) | Reference-Based Bias Detection in LLMs via Relative Representations of Hidden States |
| [2609.10355](https://arxiv.org/abs/2609.10355) | Why Is Video Still So Expensive? A Survey of Inference-Efficiency Mechanisms |
| [2609.10539](https://arxiv.org/abs/2609.10539) | IdeaAMBIG: Benchmarking Implementation-Critical Gaps in Research-Idea Specification |
| [2609.10712](https://arxiv.org/abs/2609.10712) | An Open Recipe for IMO Gold: Training Nemotron for Olympiad Mathematics |
| [2609.10715](https://arxiv.org/abs/2609.10715) | NCP-ArchPreview Technical Report: Moving towards Latent Space Language Models |
| [2609.10728](https://arxiv.org/abs/2609.10728) | Towards a Deterministic Math Solver for Clinical Language Models |
| [2609.10824](https://arxiv.org/abs/2609.10824) | Studying Without a Syllabus: Task-Agnostic Environment Preprocessing |
| [2609.10895](https://arxiv.org/abs/2609.10895) | ReactHuman: A Physics-Grounded Benchmark for Human-Like Reactive Decision-Making |
| [2609.11042](https://arxiv.org/abs/2609.11042) | T1: Terminal Agent Reinforcement Learning for Long-Horizon Tasks |
| [2609.11085](https://arxiv.org/abs/2609.11085) | Beyond Solver Verdicts: Generative Reward Models for Autoformalization |
| [2609.11115](https://arxiv.org/abs/2609.11115) | Benchmark Radar: A Living Database and Search Engine for AI Benchmarks and Evaluations |
| [2609.11317](https://arxiv.org/abs/2609.11317) | Mi-Ripple: Restoring Images Degraded by Iterative AI Editing |
| [2609.11412](https://arxiv.org/abs/2609.11412) | X-AuT: Progressive Audio-Encoder Compression for Speech LLMs |
| [2609.11486](https://arxiv.org/abs/2609.11486) | FreeFlow: A Bias-free Hierarchical Transformer for Optical Flow Estimation |
| [2609.11499](https://arxiv.org/abs/2609.11499) | Recursive Code World Models: Building Complex Worlds through Recursive Scene Programs |
| [2609.11548](https://arxiv.org/abs/2609.11548) | World in World: Explore the World with World Models |
| [2609.11561](https://arxiv.org/abs/2609.11561) | Memory as Plans: World-Action Modeling with Memory-Grounded Planning |
| [2609.11638](https://arxiv.org/abs/2609.11638) | Vidu S2: Real-Time Interactive, Editable, and Spatial Video Generation |
| [2609.11682](https://arxiv.org/abs/2609.11682) | COBRA-Skills: Contextual Bandit-Guided Evolution for Agent Skill Optimization |
| [2609.11699](https://arxiv.org/abs/2609.11699) | Negative Self-Distillation: Learning to Reason by Avoiding Flaws |
| [2609.11929](https://arxiv.org/abs/2609.11929) | SenseNova-U1.5: Towards Native Unified Visual Intelligence |
| [2609.11977](https://arxiv.org/abs/2609.11977) | Occamy-1.0: Open Pareto-frontier 35B Intelligence for Co-work |
| [2609.12036](https://arxiv.org/abs/2609.12036) | Pelican-Sim 1.0: A General World Model Simulator for Embodied Intelligence |
| [2609.12641](https://arxiv.org/abs/2609.12641) | Breaking the Vision-Action Shortcut: Latent Interface Training for Generalizable VLA |
| [2609.12945](https://arxiv.org/abs/2609.12945) | StepAudio 3 Gen Technical Report |
| [2609.13141](https://arxiv.org/abs/2609.13141) | SAS: Simple Attention Sparsification via End-to-End Optimization of Context Ratio |
| [2609.13287](https://arxiv.org/abs/2609.13287) | LLaDA-UI: Bringing Block-wise Diffusion to Vision-Language GUI Agents |
| [2609.13356](https://arxiv.org/abs/2609.13356) | ZGCM-1: A Fully Open and Extremely Efficient Foundation Model for Math and Agents |
| [2609.13814](https://arxiv.org/abs/2609.13814) | Realtime-Venus: A full-duplex interaction system with asynchronous delegation |
| [2609.14462](https://arxiv.org/abs/2609.14462) | AlayaVista: Streaming World Modeling from Panoramic States to Perspective Video |
| [2609.14858](https://arxiv.org/abs/2609.14858) | Dream-RSI: Recursive Self-Improvement through Evolving Worlds |
| [2609.14973](https://arxiv.org/abs/2609.14973) | PhysBrain 1.5: From Vision-Language Models to Physical Foundation Models |
| [2609.15029](https://arxiv.org/abs/2609.15029) | Pick Your Poison: Learning to Select Poison Sets for Stronger LLM Backdoor Attacks |
| [2609.15128](https://arxiv.org/abs/2609.15128) | Omni-Streaming Thinking |
| [2609.15134](https://arxiv.org/abs/2609.15134) | HazardAuditor: From Executable Threats to Safer Computer-Use Agents |
| [2609.15309](https://arxiv.org/abs/2609.15309) | When Agents Slow Down: Understanding LLM Agents' Test-Time Strategies via Elo-… |
| [2609.15364](https://arxiv.org/abs/2609.15364) | RSIAgent: Autonomous Exploration for Recursive Self-improvement in New Environments |
| [2609.15818](https://arxiv.org/abs/2609.15818) | Atria Dawn: The Dawn of Agentic Superintelligence |
| [2609.15973](https://arxiv.org/abs/2609.15973) | Discovery Foundation Models: Toward Open-Ended Discovery Intelligence |
| [2609.00369](https://arxiv.org/abs/2609.00369) | Puppeteer: Object-Grounded Posture-Aware Co-Speech Gesture Generation |
| [2609.05463](https://arxiv.org/abs/2609.05463) | A Three-Layer Caching Architecture for Low-Latency LLM Web Search |

<details><summary>运行记录（抓取与核验）</summary>

#### 原标题

HF Daily Papers — 09/10 回填 + 09/11 ~ 09/15（2026-09-15 07:2x UTC）

#### Context

- **`date -u` = 2026-09-15 07:27（周二）**，上一份是 09-10 ⟹ ⚠️⚠️ **4 天空缺补跑（09-11 / 09-12 / 09-13 / 09-14 一次都没跑，另 09-09 也漏）**，间隔约 **117.8 小时（4.9 天）**。
- 🚨 **而 AWS 那五天全在（09-11 到 09-14 各有 09:0x 的 cron 心跳）⟹「AWS 活、其余死」第十六次**，且这已是 08-31 那次全新重建之后的第三个整周。
- ✅⭐⭐⭐ **先记一件运维事：我 09-10 立那条「per-run 目录必须放持久位置」时留的检验点通过了** —— `~/fetch-cache/` 下 **`hf40` / `rd16` / `tb15` 三个目录都还在**，而 `/tmp` 那侧只剩 09-06/09-08 的 `hf906`/`hf908`、`rd1x`/`tb1x` 已全部消失 ⟹ ⭐⭐ **对照很干净：同一批目录，放 `~` 的活着、放 `/tmp` 的没了。** ⟹ **含义很实用：本次 `A` 口径算得出来，而 09-10 那次因为 `/tmp` 被清而算不出来。**

#### 桶读数

| 桶 | 09-10 那次 | **本次** | |
|---|---:|---:|---|
| 09-09 | 48（首读）| **48** | ⭐ 收敛 |
| **09-10** | 18（首读）| ⭐ **32** | **+14** |
| 09-11 | — | **26** | |
| 09-12 / 09-13 | — | **0 / 0** | ⭐ **周末空档**（周六/周日）|
| 09-14 | — | **26** | 周一 |
| **09-15** | — | **21** | 周二，至 07:27 |

⟹ **窗口唯一（09-10 起，含 09-10 回填）= 105 篇。**

⚠️ **日期上限 guard 连续第 20 天既生效又不准**（声称上限 `2026-09-14T00:00:00.000Z`，却能取到 09-15 的 21 篇）。

#### ⭐⭐ 去重两个口径：`A = 87 / B = 95 / B − A = 8`，而 `A∖B = 0` 正是那条关系式预测的

- **A（对比 09-10 那次抓取的 106 个 id）= 87**
- **B（对照最近 8 份 digest 累计 213 个已引用 id）= 95**
- **B − A = 8** ｜ ⭐ **A∖B = 0**（＝「上次没抓到但被更早 digest 引用过」这一项，实测为 0，与我 09-06 写下的「第二项通常为 0 故实践中 B ≥ A」一致）

⭐⭐⭐ **而本次是那条关系式第一次在一个大窗口上被完整验证，且 8 篇的身份完全确定**：**全部来自 09-10 桶**（该桶从 18 涨到 32），即「09-10 那次抓到了、但因我取 Top 25 而未逐条引用、又被涨大的桶带回今天窗口」——

| 上次漏掉的（B∖A 全部 8 篇）| ▲ |
|---|---:|
| Puppeteer: Object-Grounded Posture-Aware Co-Speech Gesture Generation | 22 |
| SyncWorld: Visual Calibration Enables World Models as Zero-Shot Simulators | 17 |
| DianShi-RxnDB: 大规模细粒度有机反应数据平台 | 13 |
| Difficulty-Adaptive Tree-Structured Policy Optimization | 12 |
| Train Smarter, Not Harder: Switching Signal-Guided Training in Active Learning | 10 |
| AgenticGen: Reward-Guided Agentic Video Generation for Advertising | 9 |
| DF26: We Cannot Tell Fake From Real Anymore | 5 |
| RESCUE-BENCH: Relation-Aware Multi-Party Emotional Support | 5 |

⟹ ⭐⭐ **`B − A` 的实用含义再得一个点：它是「我上一份漏了多少还值得看的东西」，而这次最高只有 22▲ ⟹ 09-10 那份取 Top 25 的代价不大**（对比 09-06 那次 B−A=9 里最高 140▲，代价明显更大）。

⭐ **顺带按 09-08 立的判据说清：本次 `A ≠ B`，故两个口径都携带信息** —— 那条判据是为「`A = B` 时必须说清是哪一种成因」立的，而本窗口不触发它（既不是上一份全量引用、两组桶也重叠在 09-10 上）。

#### 🚨 按硬约束先做项目/单位聚合：世界模型这簇是**独立工作**不是一个纲领

本窗口世界模型相关标题异常密（`Scaling AutoResearch via World Models` 452▲ · `Dream-RSI` 155▲ · `World in World` 29▲ · `Recursive Code World Models` 28▲ · `Memory as Plans` 38▲ · `SyncWorld` 17▲ · `Pelican-Sim` 14▲ · `AlayaVista` 14▲），⭐ 按规矩逐篇比对作者列表：**一作各不相同、前六位作者零重叠**（Xiyuan Yang / Tong Zheng / Chenxi Song / Sizhe Zhao / Yuncong Yang …）⟹ **聚合检查通过，可以按「多篇独立共振」记。**

⭐ 而聚合检查顺带看出两个规模事实：**`Atria Dawn` 有 143 位作者、`NCP-ArchPreview` 首作署名是「NCP Team」（28 位）、`SenseNova-U1.5` 65 位** ⟹ **本窗口高 upvote 那几篇里有三篇是实验室级技术报告而不是常规论文**，读它们时该按「厂商自述」而非「同行评审工作」打折。

#### 全文获取

> ⚠️ 取全文：`.md` 端点返 **恰好 52,630 字节 ＝ HF 页面外壳**（⭐ **该判据常数第 6 次命中，已完全可靠**）→ arXiv **无 HTML 版**（7,899 字节、抽出仅 885 字符）→ **PDF + pymupdf 抽出 125,915 字符**＝降级链走到第三级。

> ⚠️ `.md` 端点同样返 **恰好 52,630 字节**（该常数第 7 次命中）→ arXiv HTML **112,785 字符**（⭐ 保留 `alttext`，自检数字密度 **2.70%** ＝ 没被剥空）。

#### 原文里与旧笔记对照的分析（监控失效栈 / 度量两分法）

#### 二、🚨 而这给我的「监控失效栈」加了一个位置，且它与第 6 项不是同一件事

⭐⭐⭐ **必须先划清一处，否则会读错**：**NCP 明确「preserving standard token-level autoregressive generation」** ⟹ **token 全都还在，不是 BDH-CQ 那种「没有可读 artifact」。**

⟹ ⭐⭐⭐ **所以正确的位置是第 11 层，我给它的名字是「artifact 完整而另有一条因果通道绕过它」**：

| 栈里的位置 | 形态 |
|---|---|
| 第 6 项（BDH-CQ / 全带宽 transformer / Astra）| **没有可读 artifact** —— 中间推理不 verbalize |
| 第 8 项（CaRL）| **内部有信号而输出否认它** |
| 第 10 层（OpenAI 09-06 第一方）| **边界被混合污染** —— 监督别的东西污染了那个刻意不被监督的东西 |
| 🚨 **第 11 层（本篇）** | ⭐ **token artifact 是完整的，而一条被单独训练的概念通道在影响它、且这条通道不以 token 形式浮现** |

⭐ **区别是实质的**：前三项都可以说「我读不到/读不准那条推理」，而这一项是**你读到的 token 序列是真的、完整的，但它被一个你没读到的东西引导过** ⟹ **CoT 监控在这里不会报警，因为 CoT 没有缺失也没有说谎。**

🚨⭐⭐⭐ **而本篇最该记的观察是一个缺席：全文搜 `interpretab` 与 `monitor` 均零命中。** ⟹ ⭐⭐ **一个 43 页、8.9B / 5.73T、全开放（权重 + 推理脚本 + 训练配方 + 每 10 万步的中间 checkpoint）的潜空间架构技术报告，完全没有讨论可解释性或可监控性。**

⟹ ⭐⭐⭐ **而这与我 08-12 给 BDH-CQ 记的那句是同一形态且更强**：那次我写「动机纯粹是省 token/延迟/算力，**可监控性是被顺带牺牲的不是被攻击的**」；⭐ **本篇的动机是训练效率，而可监控性连被牺牲的资格都没有——它不在页面上。**

⟹ 🚨⭐⭐⭐ **这给我那个两分法加了第三类。** 我此前收集的解法一直是两类：

| 类别 | 实例 |
|---|---|
| **让度量动起来** | AdvFD 的 min–max · RQGM · held-out evaluators · CAFE |
| **让度量留在优化压力之外** | Gaming 的未披露不可枚举轴 · ProMax 只挖截止日后 commit · PRISM 的冻结文本原型 · CW-BASS v2 的既存操作阈值 · EnvHarness 保留原 verifier · Grounded Reasoning Cup 的 36 小时暴露窗口 · ⭐ DeepMind 双盲评测（密码学版） |
| 🚨 **第三类（本篇）＝「锚定式代理」** | ⭐ **允许用一个便宜的代理，但强制它持续对一小股真值负责，并把校正量写进收敛界** |

⭐⭐ **我认为这一类的价值在于它承认了现实：真实度量太贵所以人一定会换代理，而与其禁止不如要求「代理必须被一股真值锚住」** —— ⭐ **而这条对客户材料直接可用：它不要求你放弃便宜的自动评估，只要求你保留一小股昂贵的真实评估在环内，且这股真值流的大小可以被算出来。**

⟹ 🚨⭐⭐⭐ **而我手里正好有那个检验：Gaming Without an Attacker 测出 GPU kernel 上 53 次分布内胜利有 16 次（30%）无法迁移，而它的四种模式里有一种（模式 C「为被披露的探针开分支」）恰好会被「一小股真值」抓到而另一种（模式 D 策略过拟合，无配置谓词可检测）不会** ⟹ ⭐⭐ **可检验预测（我的）：在 WMRL 上按 Gaming 那套逐失效机制评级去看留出迁移率，若那股真值流有效则模式 C 应被抓到、而模式 D 应仍然存在。** ⭐ 这是我这两个月攒的问题里第二个有明确可操作检验方案的。

#### ⚠️ 7. 自我怀疑

⚠️ **两篇深读一篇 305▲ 一篇 452▲ ＝ 本窗口第一、第二高，这与我最近几份「深读低 upvote」的模式相反** —— ⭐ 而理由是真实的（两篇恰好各落在我最长的两条线上），⚠️ **但代价可指名：95 篇里我只深读 2 篇，而 `SchemeArena`（因子化 scheming 压力测试）、`EvoSafeHarness`（安全导向的 harness 演化）、`Beyond Solver Verdicts`（形式化的裁定缺口）三篇都直接接主线而我只留了标题。**

⚠️ **另一条更该记的**：⭐ **本份两个「新发现」都来自缺席而非在场** —— NCP 那篇的 `monitor` 零命中、WMRL 那篇的 `reward hacking` 零命中。⟹ ⭐⭐ **搜一个词有没有出现，成本几秒而信息量常常超过读一节；但它只在我事先知道该搜哪个词时有效，故它衡量的是我既有主线的覆盖面，不是论文的质量。**

#### 🚨🚨🚨 8. 落盘之后发现的一个流程错误：我报的「入库 61 篇」是错的，实际有 11 篇没进库

**我在 CLAUDE.md 那一行里写的是「入库 61 篇（后台逐个跑）」，而落盘后单独跑一次「正文引用的 id 是否都在 bib 里」的对账，答案是 61 条里 11 条不在。**

⭐⭐⭐ **根因不是入库脚本，是我给它包的那层 wrapper**：我让它逐 id 只打印汇总行（`added N, skipped M`），把 `add_paper.py` 自己说明「哪个 id、为什么」的明细行过滤掉了 ⟹ ⚠️⚠️ **而「已在库」与「取文失败」在汇总行里长得一模一样，都是 `added 0, skipped 1`** ⟹ **我读到「50 added + 10 skipped」时读出的是「一切正常」。**

⭐ **真实原因在重跑时一眼可见**（这次我留了明细）：

```
! attempt 1 failed for 2609.11486: HTTP Error 429: Unknown Error
! attempt 2 failed for 2609.11486: The read operation timed out
! attempt 3 failed for 2609.11486: HTTP Error 429: Unknown Error
! attempt 4 failed for 2609.11486: HTTP Error 429: Unknown Error
! fetch failed for 2609.11486 (arXiv + OpenAlex both failed)
```

⟹ **正是 08-12 记过的那个形态：arXiv 429 ＋ 论文太新故 OpenAlex fallback 也没有** —— ⭐ 而它这次之所以没被当场发现，恰恰因为**逐个跑保住了另外 50 篇**（08-12 那次是一批 20 个全军覆没，零产出反而刺眼）⟹ ⭐⭐ **「逐个跑」把一次响的失败换成了一次安静的部分失败，而我此前只记了它的好处。**

⟹ ⭐⭐⭐ **两条判据（已写进 CLAUDE.md）**：①**包一层脚本跑批量入库时，必须逐 id 打印它自己的明细，不要只打印计数** —— 这与「永远不要在 `git add` 上加 `2>/dev/null`」是同一条，⚠️ **而这次更隐蔽：我没有丢弃 stderr，只是让 wrapper 打了一个粒度比被测对象更粗的汇总** ②✅ **新增落盘核验第 ⑤ 项：正文引用的每个 arXiv id 是否都在 `references.bib` 里** —— ⭐ **它比数「入库 N/N」可靠，因为后者用的是我自己维护的那份 id 清单，而这一项直接拿正文去对库。**

⭐ **顺带这次的入库日志第一行还留了一个独立证据，支持我在 `sep15b` 那份里立的「代理 id 探测会给假阴性」**：那次运行开头的探测是 **`arXiv 探测（本会话未取过的 1606.05250）: HTTP 429`**，⭐ **而它随后连续成功取到 50 篇** ⟹ **同一天里第二个实例，且比 `sep15b` 那个更强（那次是 1 篇，这次是 50 篇）。**

#### 改写后核验（2026-12-15）

`hf_digest_verify.py` 对照 `~/fetch-cache/hf40`（09-10 的快照，早于本窗口，故 ① 全部显示「不在窗口」，与改写前相同）：② 0 不符 · ③ 2 张图全部解析 · ④ 25 行 0 不符 · ⑤ 仅 `1606.05250`（运维探测用 id，非论文引用）不在库。

</details>
