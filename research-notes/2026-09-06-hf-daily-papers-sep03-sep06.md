# HF 每日论文 · 09-03 至 09-06：模型自己造 agent 框架时，几乎从不造「存档」

> 本份覆盖 09-03（补回之后新进的论文）和 09-04 进入 Hugging Face Daily Papers 的论文，09-05、09-06 是周末，HF 没有新论文。取 ▲（点赞数）前 25 篇，另外编辑增补 3 篇。

## 今天看什么

- **让大模型自己从零搭一个 agent 框架（harness），它会写循环、工具和验证，但几乎不写「保存进度」。** [HarnessDev](https://huggingface.co/papers/2609.01437)（240▲）：18 个生成的代码框架里只有 1 个做了周期性存档，26,679 条运行记录里一次存档都没有。换一个模型去用这个框架，效果可能腰斩。**最值得读。**
- **框架和模型权重应该一起调，而不是只调一边。** [WHALE](https://huggingface.co/papers/2609.00196)（30▲）让「训模型」和「改框架」交替进行，在搜索问答、数学和象棋残局上比只调一边高 4–24 个百分点。它还指出一个难点：每一轮要跑够久才能分清真进步和噪声，又不能跑太久，否则会对着另一边过拟合。
- **一个训练样例就够做 on-policy 蒸馏。** [Rethinking OPD II](https://huggingface.co/papers/2609.04172)（75▲）：只用 1 个问题训练，就能拿回全量数据的大部分收益；用 16 个问题就追平全量。作者的结论是：这类方法「数据喂多了，算法却跟不上」。
- **agent 评测可以提前喊停省钱。** [EarlyEval](https://huggingface.co/papers/2609.02783)（113▲）根据运行中途的行为预测这次会成功还是失败，最多省 44% 输入 token。但它用到了参考答案，只能用在评测里，不能直接搬到线上监控。
- **读「同一周 N 篇共振」之前要先看作者。** HarnessDev、[Aspire](https://huggingface.co/papers/2608.31111)、[S³Gym](https://huggingface.co/papers/2608.31100) 三篇来自同一个项目（同一批单位、同一个项目页），本周的「自我改进」热度其实是一个项目加三篇独立工作。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Repo-To-Skill](https://huggingface.co/papers/2609.02749) | 把 1,000 个 ML 仓库蒸馏成 5,000+ 条经过验证的 agent 技能 | 520 |
| 2 | [Compile by Training](https://huggingface.co/papers/2609.04199) | 把自然语言写的规格「编译」成本地运行的小神经网络函数 | 314 |
| 3 | [Terminal-Universe](https://huggingface.co/papers/2609.04148) | 把 agent 跑出来的轨迹反过来做成可扩展的终端训练环境 | 268 |
| 4 | [HarnessDev](https://huggingface.co/papers/2609.01437) | 测大模型能不能自己搭建并迭代改进 agent 框架（精读 1） | 240 |
| 5 | [LLaDA-Image](https://huggingface.co/papers/2609.03796) | 用完全公开的训练配方做强图像生成器 | 226 |
| 6 | [Aspire](https://huggingface.co/papers/2608.31111) | 模型能否从含糊的目标出发自我演化 | 210 |
| 7 | [Random Attention](https://huggingface.co/papers/2609.03430) | 重新思考推理时 KV cache 该丢掉哪些 | 161 |
| 8 | [知道何时不要复用（BCIT）](https://huggingface.co/papers/2608.26730) | 自动后训练里，过去有效的经验要先核对适用条件再复用 | 149 |
| 9 | [SolarWM](https://huggingface.co/papers/2609.02886) | 长时程视频世界模型的开放数据和训练方案 | 140 |
| 10 | [EarlyEval](https://huggingface.co/papers/2609.02783) | 用中途行为预测 agent 成败，提前终止省评测成本 | 113 |
| 11 | [RoboTok](https://huggingface.co/papers/2609.03199) | 互联网规模的人类演示检索数据引擎，用于灵巧操作 | 108 |
| 12 | [LatentPress](https://huggingface.co/papers/2609.01507) | 超越文本和视觉的上下文压缩 | 108 |
| 13 | [Rethinking OPD II](https://huggingface.co/papers/2609.04172) | 只用一个训练样例做 on-policy 蒸馏 | 75 |
| 14 | [Gated DeltaNet 4-bit](https://huggingface.co/papers/2609.04098) | 混合架构里循环那一半为什么能扛住 4-bit 量化 | 73 |
| 15 | [It Takes Two to Match](https://huggingface.co/papers/2609.00638) | 用强化学习让生成式检索器和另一方协同演化 | 70 |
| 16 | [Puffin-World](https://huggingface.co/papers/2609.04196) | 给统一多模态模型加上原生 3D 世界状态 | 66 |
| 17 | [模型控制自己的注意力](https://huggingface.co/papers/2609.02737) | 语言模型可以控制自己的注意力 | 62 |
| 18 | [Scal3R](https://huggingface.co/papers/2609.04201) | 可扩展的在线 3D 重建 | 45 |
| 19 | [Editable Visual Design](https://huggingface.co/papers/2609.04034) | 可编辑的视觉设计生成 | 41 |
| 20 | [The Missing Temporal Link](https://huggingface.co/papers/2609.02367) | 脚本驱动的音视频生成里怎么传递时间上下文 | 33 |
| 21 | [像素文本表示](https://huggingface.co/papers/2609.01147) | 把文本当像素来学表示的设计原则 | 32 |
| 22 | [S³Gym](https://huggingface.co/papers/2608.31100) | 模型能否把自我测试、自我评判变成自我改进 | 32 |
| 23 | [WHALE](https://huggingface.co/papers/2609.00196) | 交替优化模型权重和 agent 框架（精读 2） | 30 |
| 24 | [渐进式潜记忆](https://huggingface.co/papers/2609.04131) | 流式视频理解里让记忆逐步演化而不是单纯检索 | 29 |
| 25 | [Last Translation Benchmark](https://huggingface.co/papers/2609.04173) | 翻译评测基准 | 27 |

编辑增补（不在前 25，但和本仓库关注方向相关）：

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 26 | [RealSWE](https://huggingface.co/papers/2608.27831) | 用真实用户请求组合测编码 agent | 25 |
| 27 | [实体对齐检索](https://huggingface.co/papers/2608.21450) | 知识型视觉问答里按实体而不是按画面相似度检索 | 26 |
| 28 | [CORE](https://huggingface.co/papers/2609.04083) | 用重排器蒸馏提升多模态嵌入的组合推理 | 24 |

## 精读 1：大模型能自己搭 agent 框架吗？（HarnessDev: Can LLMs Create and Evolve Their Own Agent Harness?，ByteDance Seed 等，240▲）

> arXiv：[2609.01437](https://arxiv.org/abs/2609.01437)｜ByteDance Seed · Singapore University of Technology and Design · Georgia Tech · M-A-P · TokenWave.AI｜项目页 `self-developing-agents.github.io`

**一句话**：HarnessDev 让六个前沿模型从一个空壳出发，自己写出完整的 agent 框架再迭代改进。结果是模型会写循环、工具和验证，但几乎不写持久状态和存档；框架换给另一个模型用时，效果常常大幅下降。

**它要解决什么问题**：agent 框架（harness）指包在模型外面的那层代码：循环怎么跑、能调哪些工具、上下文怎么管、什么时候停。现在这层多是人写的。如果让模型自己写、自己改，它改的其实是「自己赖以行动的那层基底」。作者原话：普通改代码时目标是外部给定的、能局部验证；改自己的框架时，「这次改动会影响模型以后在所有任务里怎么观察、规划和恢复」。以往的评测只看任务答案，看不出框架本身好不好。

**怎么做的**：

1. **评测单位换成「能跑的框架」**：不再看某道题答对没有，而是看模型造出的执行系统是否耐用、可检查、可复用。
2. **从一个刻意做弱的空壳（seed）开始**。空壳只负责解析任务、暴露底层工具、写出日志，没有 agent 循环、任务分解、工具策略、上下文管理、持久任务状态、验证器、重试恢复、停止规则这八样东西。原样运行在所有下游基准上都是 0 分，所以任何得分都来自模型自己加的逻辑。
3. **两个阶段**：Creation（从空壳造出完整框架）和 Evolution（用下游执行反馈反复修改自己造的框架）。
4. **两种评法并列**：Self-Eval 让造框架的模型自己去用它；Unified-Eval 让所有框架都交给同一个固定模型（Gemini 3.1 Pro）去用。两者对比能把「框架好不好」和「框架和模型合不合」分开。
5. **防作弊写进评分路径**：框架自己报告的「成功」从不计分，SWE-Pro 只看仓库里真实留下的改动，Terminal-Bench 只看最终环境状态。作者审计了每一次运行，没有发现靠违规路径得分的情况。

![HarnessDev 架构覆盖度：六个造框架的模型（行）在六类组件（列）上的实现证据密度](2026-09-06-hf-daily-papers-sep03-sep06/harnessdev-architecture-coverage.png)
*这张图看什么：颜色越深表示这类组件实现得越充分。「State & memory」这一列在所有模型上都是最浅的；执行循环、工具策略和生命周期控制普遍较深。*

**结果**：

| 检查项 | 结果 |
|---|---|
| 18 个代码类框架里实现了执行循环 | 18/18；结果验证 15/18；工具 13/18 |
| 状态与存档 | 11 个定义了 State 类，但只有 1 个能保存状态、1 个做周期存档；26,679 条记录里 0 次存档 |
| 自我测试次数 vs 修订次数对下游分数的相关 | 测试次数 0.13–0.26（不显著）；有针对性的修订 0.57（p ≤ .0005） |
| Opus 造的框架换给 Gemini 用 | SWE-Pro 69.3 → 33.0；Search 框架的重复查询率 10.1% → 88.2% |
| 最好成绩 vs 人工参考（Self-Eval） | Opus 4.8 得 67.8，所选成熟开源系统 86.2 |

这些数字说明三件事。第一，**模型造框架时偏重「这一次怎么做完」，不管「下次从哪里接着做」**，持久状态几乎是空白。第二，**有用的不是测了多少次，而是测完后读懂失败、做一次针对性修改并重新验证**。第三，**框架会贴合造它的模型**：Opus 的搜索框架里的去重、复核、终止规则是按 Opus 调的，换个模型就疯狂重复查询；还有一个框架把 120 步上限写死在原模型周围，换模型后几乎崩溃。作者的结论是：只有提示词、工具协议、预算和停止规则都兼容时，能力才能跟着框架迁移。

其他值得记的：

- **很多机制写了但从没执行过**。代码框架的 108 个组件实例里，72 个真实触发过，18 个从没观察到，而且没被观察到的全是状态与记忆相关；写作类 587 个特性里有 124 个是死代码。审计框架时，「写了」和「跑了」要分开计分。
- **数据类任务里，77.8% 的失败要归因于框架缺陷**，不只是模型能力不够。2,325 个数据任务里有 441 个（约 19%）交出了退化的结果，没有一个框架检测到。
- **代码改得多不代表效果好**：18 个代码框架共加了 17,111 行，Gemini 加得最少（1,006 行），却拿到最好的 Terminal-Bench 分数（68.8）。
- **迭代改进只在看得见的反馈集上稳定**：五个模型在反馈集上都变好了，但在没见过的任务上收益缩水，Opus 4.8 最多也只多 4.44 分；用固定的 Gemini 当执行者时，只有 Opus 在没见过的任务上变好，另外三家都退步。
- **按领域差异很大**：写作接近人工参考，MLE-bench 上 Opus 4.8 和 Gemini 3.1 Pro 的奖牌率（32.9 / 32.4）甚至超过所选参考，搜索差距最大，代码仍明显落后。MLE-bench 上各框架的 token 花费相差约 19 倍，但花得多并不稳定地换来高分。

**要打折扣的地方**：

- 人工参考不是同一执行者下的受控对照，而是公开的成熟系统成绩。作者自己说超过 100% 的意思是超过那个外部参考，不是超过人类。所以 67.8 vs 86.2 只能读成「模型 vs 所选的几个开源系统」。
- 主实验报的是每组三次的平均（avg@3），比只跑一次好，但没有报置信区间。
- Evolution 阶段目前只覆盖代码类框架；Seed 2.0 Pro 没有 Evolution 轨迹。
- 笔记只核对了正文引用的数字，附录里的逐格数字没有读。

**对我们有什么用**：如果我们要让 agent 自动改进自己的框架，**验证和持久状态（含存档）应该由人先固定下来**，因为这正是自动演化最不容易长出来的部分。评分时不要信框架的自我报告，只看外部可检查的终态。换底座模型时，预算、步数上限、去重和停止规则要重新调。

## 精读 2：框架和权重交替调（WHALE: A Simple Recipe for Joint Harness-Weight Optimization，KRAFTON AI，30▲）

> arXiv：[2609.00196](https://arxiv.org/abs/2609.00196)｜KRAFTON AI｜代码 `github.com/krafton-ai/WHALE`

**一句话**：WHALE 让「在当前框架下训模型」和「在新模型下搜更好的框架」两步交替进行，在 Qwen3.5-2B/4B 上比只调一边的做法高 4.15–24.38 个百分点。

**它要解决什么问题**：agent 的表现同时取决于模型权重和外面那层框架代码。只调一边，会被冻住的另一边卡住：权重变了，原来最好的框架可能就不是最好的了；框架变了，模型能发挥出的能力也变了。以往的「联合调优」只同时调权重和提示词，框架的其他部分（上下文管理、控制流）不动。作者强调：调提示词不等于调框架。

**怎么做的**：

1. **权重这一步**：在当前框架下做在线拒绝采样微调（RSFT，rejection-sampling fine-tuning：让模型多跑几遍，只拿成功的轨迹来微调）。
2. **框架这一步**：用现成的 Meta-Harness（Lee et al., 2026）在更新后的模型下搜索更好的框架代码。
3. **什么时候切换**：这是论文的核心问题。每一步要跑够久，才能分清真进步和噪声；又要及时停下，避免对着冻住的另一边过度优化。作者给两种办法：固定每段时长，或者用「耐心规则」（跑满最短时长后，训练信号不再改善就切换）。

![WHALE 图 1：(a) 只调权重、只调框架与交替调的搜索路径；(b) 三个任务上各方法的测试准确率](2026-09-06-hf-daily-papers-sep03-sep06/whale-fig1-overview.png)
*这张图看什么：左图里只调一边会停在一条线上，交替调（绿色阶梯）才能走向两者的共同最优。右图绿柱是 WHALE。数学任务上只调框架几乎是 0（0.4%），说明这个任务必须先动权重；SearchQA 上只调框架和只调权重打平（都是 38.3%）。*

**结果**：

| 检查项 | 结果 |
|---|---|
| 对比只调权重 / 只调框架 / Fast–Slow Training | 最好的 mean@8（每题 8 次的平均）高 4.15–24.38 个百分点 |
| 哪一边是瓶颈 | SearchQA：只搜框架就能用少得多的 rollout 追平权重训练的峰值；数学：先更新权重之后框架才有用 |
| 小步交替 vs 先训权重再搜框架 | 小步交替在准确率和 rollout 成本上都更好 |
| 自适应切换 vs 最好的手调时间表 | 实际每段中位 0.24 / 0.29 个 epoch、每轮 7 次框架搜索；比最好手调低 1.87 点（28.33%），比 (0.6,6) 时间表好且少用 4% rollout |

这些数字说明：**先调框架还是先训模型，答案随任务而变**。搜索类任务框架更关键，数学类任务权重更关键。自适应切换的好处是「不用手调」，并没有比手调更好。

**要打折扣的地方**：

- 模型最大只到 4B；三个任务里数学和象棋都有清晰的可验证奖励，能否推广到大模型和难以自动判对错的任务未知。
- 框架搜索用的是现成的 Meta-Harness，本文贡献在「怎么调度」，框架一侧的上限受它约束。
- 4.15–24.38 跨度很大，笔记没有核对每个数对应哪个任务和基线组合；只读了摘要、引言和第 6 节的一部分。

**对我们有什么用**：如果同时在做微调和框架迭代，不要分两个阶段各做各的，小步交替更省。先用一个小实验判断自己的任务瓶颈在框架还是权重。「多跑几轮再判断」在这种设定下是有代价的：跑太久会对另一边过拟合。

## 其余论文

### 技能库、经验复用与自我改进

- **[Repo-To-Skill](https://huggingface.co/papers/2609.02749)（520▲，本期最高）**：作者认为 agent 缺的是「操作性知识」（知道一个方法和真正把它跑通之间的那部分诀窍）。这些知识其实都写在仓库和论文里，只是写给人看、体量太大，任务中途装不进上下文。他们的 DisCo 做两种蒸馏：把常用仓库压成通用技能，以及为具体任务现产技能。产出 AREX-Skill Library：5,000+ 条经验证技能，来自 1,000 个 ML 仓库，分成 20 个领域、178 个能力族。笔记只读了摘要。值得追的问题是：技能池这么大，agent 用错技能的比例会不会暴涨（另一篇研究测到池子从 5 涨到 100 时，执行时用对的精度从 29.6% 掉到 3.3%）；178 个能力族的分层也许就是答案。
- **[知道何时不要复用（BCIT）](https://huggingface.co/papers/2608.26730)（149▲）**：在自动后训练里，一次更新的效果取决于它的父模型、数据和训练阶段。把过去的成功当成「无条件许可」会浪费算力，被采纳后还可能带坏后续训练。BCIT 在动权重之前先「授权」经验复用：把观察到的效果绑定到当时的上下文，检查适用条件，否决有明确硬冲突的候选，不确定时花有限成本做一次小训练试验。实验规模和效应量在摘要里被截断，不清楚。
- **[Aspire](https://huggingface.co/papers/2608.31111)（210▲）** 和 **[S³Gym](https://huggingface.co/papers/2608.31100)（32▲）**：与 HarnessDev 同一个项目。Aspire 研究广泛的部署需求怎么变成能力增长，并在同一环境里同时支持权重演化和框架演化。S³Gym 用七个带可执行验证器的文字游戏，测自我测试、自我评判、自我改进三种能力，把宽松的探索和严格的留出评测分开。它给出一个有用的条件：经验能总结成可复用的策略规则时，摘要有帮助；成功依赖精确细节时，摘要常常不如原始历史。
- **[Terminal-Universe](https://huggingface.co/papers/2609.04148)（268▲）**：把 agent 的运行轨迹反过来做成可扩展的终端环境，相当于把执行记录回收成训练场。仅看了标题和摘要。

### 蒸馏与评测

- **[Rethinking OPD II: One Training Example](https://huggingface.co/papers/2609.04172)（75▲）**：OPD（on-policy distillation，让学生模型在自己生成的回答上向老师学）只用一个问题训练。一个问题就能覆盖全量训练访问过的状态的 71.5%，大部分在前 100 步内达到；16 个语义不同的问题覆盖 98.9% 并追平全量。一个样例的版本能持续改进几百步，在多个任务领域和模型家族上拿回全量的大部分收益。作者的结论：OPD「数据喂多了，算法却饿着」，rollout 很快就暴露了足够的监督信号，是学生吸收得越来越慢。
- **[EarlyEval](https://huggingface.co/papers/2609.02783)（113▲）**：前沿模型跑一遍 agent 基准要花几百到几千美元，而且开发中要反复跑。已有的「基准蒸馏」只减任务数，不减每个任务的执行成本。EarlyEval 观察到 agent 的最终结果往往在跑完之前就能从中途行为看出来，于是训练一对 LightGBM 分类器（特征来自行为、文本和参考答案），任一方超过置信阈值就终止。在 SWE-bench Verified、TerminalBench、Toolathlon 上省掉 13%–26% 步数、最多 44.1% 输入 token 和 29.4% 输出 token，预测准确率 89%–97%。两点要注意：特征里有参考答案，只能用于评测；它对各 agent 解决率的扰动有多大，摘要被截断了，而这恰恰决定方法能不能被接受。
- **[RealSWE](https://huggingface.co/papers/2608.27831)（25▲，增补）**：用真实用户请求组合测编码 agent。SWE-bench 家族的新变体，读之前先看它的测试质量和防数据污染措施。
- **[Last Translation Benchmark](https://huggingface.co/papers/2609.04173)（27▲）**：翻译评测，仅标题。

### 架构与效率

- **[Compile by Training](https://huggingface.co/papers/2609.04199)（314▲）**：把自然语言规格「编译」成本地神经函数。仅标题。
- **[Random Attention](https://huggingface.co/papers/2609.03430)（161▲）**：重新思考推理时 KV cache 的丢弃策略。
- **[LatentPress](https://huggingface.co/papers/2609.01507)（108▲）**：超越文本与视觉的上下文压缩。对任何压缩方法都该先问：它会不会把「必须先确认再行动」这类硬约束压丢。
- **[Gated DeltaNet 4-bit](https://huggingface.co/papers/2609.04098)（73▲）**：NVFP4 W4A4（权重和激活都用 4 bit）用在混合模型的循环那一半上。如果成立，混合架构多了一条理由：线性/循环部分更耐低比特量化。相关专题见 [[2026-08-12-topic-softmax-linearization-and-k3]]。仅标题。
- **[语言模型可以控制自己的注意力](https://huggingface.co/papers/2609.02737)（62▲）**：把原本外部的旋钮交给模型自己。仅标题，暂不下结论。
- **[像素文本表示](https://huggingface.co/papers/2609.01147)（32▲）**：把文本渲染成像素来学表示的设计原则。

### 世界模型、具身、生成与检索

- 世界模型：[SolarWM](https://huggingface.co/papers/2609.02886)（140▲，长时程视频世界模型的开放数据与训练）、[Puffin-World](https://huggingface.co/papers/2609.04196)（66▲，给统一多模态模型加原生 3D 世界状态）。
- 具身：[RoboTok](https://huggingface.co/papers/2609.03199)（108▲），用互联网规模的人类演示检索来解决机器人演示数据昂贵、难扩展的问题。
- 3D 与生成：[Scal3R](https://huggingface.co/papers/2609.04201)（45▲）、[LLaDA-Image](https://huggingface.co/papers/2609.03796)（226▲）、[Editable Visual Design](https://huggingface.co/papers/2609.04034)（41▲）、[The Missing Temporal Link](https://huggingface.co/papers/2609.02367)（33▲）、[渐进式潜记忆](https://huggingface.co/papers/2609.04131)（29▲，流式视频理解）。
- 检索与嵌入：[It Takes Two to Match](https://huggingface.co/papers/2609.00638)（70▲）、[实体对齐检索](https://huggingface.co/papers/2608.21450)（26▲）、[CORE](https://huggingface.co/papers/2609.04083)（24▲）。

## 本期观察

**自动演化最难长出来的是「验证」和「持久状态」。** HarnessDev 里模型造的框架几乎没有存档，未被执行的组件也全是状态与记忆相关。此前一份读 57 个 agent 脚手架代码的研究（AI4AI）发现验证/仲裁只占 12%。两者合起来的实用结论是：这两样应该由人先固定，别指望模型自己长出来。

**「先调什么」没有统一答案，取决于任务。** WHALE 在搜索问答上只调框架就够，数学上必须先动权重；HarnessDev 里写作接近人工参考、搜索差距最大。同一个改进动作在不同领域收益差很多，评估时要按领域拆开看。

**OPD 的收益不来自老师、也不来自数据量。** 上一期的 Does OPD Really Distill? 发现老师信号可以换成固定的负 advantage，IDA-OPD 发现 pass@1 涨而 pass@k 不涨（多样性没传下去），本期一个样例就够。三篇互不引用，合起来指向同一件事：OPD 的作用是在学生自己走过的状态上重新分配概率，瓶颈在学得慢。

## 值得追的问题

1. 一个 5,000+ 技能的库怎么避免技能用错率暴涨？178 个能力族的分层是不是充分的答案？
2. WHALE 的切换时机有没有原则性的解？「跑够久压过噪声」和「及时停下免得过拟合」方向相反，耐心规则只是启发式，而且比最好手调低 1.87 点。
3. HarnessDev 里 0 次存档是能力问题还是激励问题？基准主要看留出集成功率和 token 成本，不奖励可恢复性。如果换一个奖励可恢复性的基准，模型会不会造存档？
4. S³Gym 的「什么经验能压缩」的条件，能否预测压缩会丢掉哪些硬约束？如果条件是「能否写成可复用策略规则」，授权类约束应该系统性地落在「不可压缩」一侧，这可以测。
5. EarlyEval 去掉参考答案特征后还剩多少准确率？这决定它能不能用于线上的早期失败检测。
6. Gated DeltaNet 的量化鲁棒性，是否给「为什么要做混合架构」加了一条新理由？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2609.01437](https://huggingface.co/papers/2609.01437) | HarnessDev: Can LLMs Create and Evolve Their Own Agent Harness? |
| [2609.00196](https://huggingface.co/papers/2609.00196) | WHALE: A Simple Recipe for Joint Harness-Weight Optimization |
| [2609.02749](https://huggingface.co/papers/2609.02749) | Repo-To-Skill |
| [2608.31111](https://huggingface.co/papers/2608.31111) | Aspire |
| [2608.26730](https://huggingface.co/papers/2608.26730) | Knowing When Not to Reuse (BCIT) |
| [2608.31100](https://huggingface.co/papers/2608.31100) | S³Gym |
| [2609.04148](https://huggingface.co/papers/2609.04148) | Terminal-Universe |
| [2609.02783](https://huggingface.co/papers/2609.02783) | EarlyEval |
| [2609.04172](https://huggingface.co/papers/2609.04172) | Rethinking On-Policy Distillation II: One Training Example |
| [2608.27831](https://huggingface.co/papers/2608.27831) | RealSWE |
| [2609.04173](https://huggingface.co/papers/2609.04173) | Last Translation Benchmark |
| [2609.04199](https://huggingface.co/papers/2609.04199) | Compile by Training |
| [2609.03430](https://huggingface.co/papers/2609.03430) | Random Attention |
| [2609.01507](https://huggingface.co/papers/2609.01507) | LatentPress |
| [2609.04098](https://huggingface.co/papers/2609.04098) | Why Gated DeltaNet Survives 4-Bit Quantization |
| [2609.02737](https://huggingface.co/papers/2609.02737) | Language Models Can Control Their Own Attention |
| [2609.01147](https://huggingface.co/papers/2609.01147) | Pixel Text Representation Learning |
| [2609.02886](https://huggingface.co/papers/2609.02886) | SolarWM |
| [2609.03199](https://huggingface.co/papers/2609.03199) | RoboTok |
| [2609.04196](https://huggingface.co/papers/2609.04196) | Puffin-World |
| [2609.03796](https://huggingface.co/papers/2609.03796) | LLaDA-Image |
| [2609.04201](https://huggingface.co/papers/2609.04201) | Scal3R |
| [2609.04034](https://huggingface.co/papers/2609.04034) | Editable Visual Design |
| [2609.02367](https://huggingface.co/papers/2609.02367) | The Missing Temporal Link |
| [2609.04131](https://huggingface.co/papers/2609.04131) | Progressive Latent Memory Evolution |
| [2609.00638](https://huggingface.co/papers/2609.00638) | It Takes Two to Match |
| [2608.21450](https://huggingface.co/papers/2608.21450) | Entity-Aligned Retrieval for KB-VQA |
| [2609.04083](https://huggingface.co/papers/2609.04083) | CORE |

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取时刻与覆盖

- 抓取时刻：2026-09-06 09:5x UTC（以 `date -u` 为准：09-06 周日，W36），当日第一份，按日期命名不加后缀。
- 2 天空缺补跑：HF / Reddit / tech-blogs 上一次跑都是 09-03，09-04（周五）与 09-05（周六）都没跑；AWS 09-04 / 09-05 / 09-06 三份都在。prompt 里的「晚间/第二跑」框架不适用，覆盖范围往前拉到 09-03。

| 日期桶 | 本次读数 | 说明 |
|---|---:|---|
| 09-03 | 36 | 09-03 那次读到 10 篇，+26 |
| 09-04（周五）| 31 | 首读 |
| 09-05（周六）| 0 | 周末空档 |
| 09-06（周日）| 0 | 周末空档 |
| 窗口唯一 | 67 | |

- 09-05 与 09-06 返回的是正常空数组，不是错误对象。
- 日期上限 guard：拉 09-07 返回错误对象 `✖ "date" must be less than or equal to "2026-09-04T00:00:00.000Z"`（`isinstance` guard 生效），但它声称上限是 09-04，实际能取到 09-05 与 09-06 的空数组。实用结论：每天都拉、靠 guard 兜住，不用它的提示判断哪天有数据。

#### 去重口径

| 口径 | 值 | 含义 |
|---|---:|---|
| A（对比 09-03 那次抓取的 110 个 id）| 56 | feed 里新出现了什么 |
| B（对照最近 8 份 digest 的 193 个已引用 id）| 65 | 还没写过什么 |
| B − A | 9 | |

- 那 9 篇在 09-03 那次抓取里就在窗口内，但那份取 Top 25 + 增补后没有逐条引用；09-03 桶从 10 涨到 36 又把它们带回本窗口。包括 SolarWM（140▲）、It Takes Two（70▲）、Pixel Text Representation（32▲）、Gold-Medal Post-Training（9▲）、MULTI3IR（8▲）、PaperCompiler（6▲）等。
- 两个口径的关系：B − A ＝（上次抓到但未引用、且仍在今天窗口里的篇数）−（上次没抓到、但被更早的 digest 引用过的篇数）。第二项通常为 0，所以实践中 B ≥ A，差值就是上一份的未引用残留（本次最高 140▲）。
- 本份取 Top 25 ＋ 编辑增补，入库口径沿用 09-03 放宽后的做法（正文与 References 里逐条引用过的全部 id）。

#### 全文获取

- HarnessDev：`.md` 端点给了真内容（146,746 字节）。
- WHALE：`.md` 端点返回 52,630 字节（HF 页面外壳，此前 ClawGym II / Agentic Transaction、StateM、EnvHarness 也是如此）→ arXiv HTML 716,378 字节 → 抽出 67,445 字符；去标签时把 `<math>` 替换成 `alttext` 再剥，数字字符 2,333 个，未被剥空。
- 改写时（2026-12-15）从 arXiv HTML 取 WHALE 的 Figure 1 SVG（`2609.00196v1/hero_overview_v2.svg`）渲染为 `whale-fig1-overview.png`。原笔记的配图是 PDF 首页截取，主要是摘要文字，保留如下：

![WHALE 概览：单轴优化 vs 交替协同适配](2026-09-06-hf-daily-papers-sep03-sep06/whale-overview.png)

#### 项目聚合（读法更正）

- HarnessDev（240▲）、Aspire（210▲）、S³Gym（32▲）共享单位（ByteDance Seed / M-A-P / TokenWave 等）与项目页 `self-developing-agents.github.io`，已核实。HarnessDev 第 2 节原话：「Whereas Aspire studies how broad deployment needs become capability growth and S³Gym studies whether interaction experience can be judged and reused, HarnessDev isolates how models build and maintain the systems that carry them.」
- 所以「本窗口六篇自我改进/harness」在证据上是「一个研究纲领（三篇）＋ 三篇独立工作（WHALE / Repo-To-Skill / BCIT）」。这与 AWS 侧「按事件聚合，不按条目计数」是同一条纪律。检查成本很低（grep 单位与项目页 URL）；发现线索是论文自己主动和谁比较。
- 此前只读摘要就归为「N 篇独立共振」的窗口，可能也有同样问题；从下一份起对每条「N 篇共振」都先查一次。
- 当时注记：HarnessDev 的 240▲ 是此前见过 upvote 最高的 harness 论文（此前 StarHarness 39▲、LoopArena 100▲ 是「loop」）。

#### 与此前笔记的对照（原文保留）

- Repo-To-Skill vs 08-20 深读 Demystifying Agent Skills：那篇测出技能池 5→100 时执行期使用精度 29.6%→3.3%（recall 仍有 54–74%），结论是「塌掉的是执行期的自我约束，不是检索器能修的」；本篇池子 5,000+，是那个实验最大池子的 50 倍。此前 SkillZip（压缩）、CaSKG（检索）、StateM（「experience must be filtered」）都没有规模数字。
- BCIT vs 08-27 起的「谁授权了这个动作」主线：与 EAL-Bench 的「a record with a valid, authoritative source can still carry the wrong scope, validity, or revocation state」（来源过滤后仍有 5.5% 形成率）同构——光有来源不够，必须带适用条件；BCIT 多了「具名硬冲突否决」与「有界试验取当前状态证据」。BCIT 的「only observed events extend memory」与 StateM §4.7 同向。
- OPD 三篇对照：Does OPD Really Distill?（09-03 深读，127▲，教师噪声随规模升 30.6%→50.6%，固定负 advantage 可匹配）· IDA-OPD（09-03，4▲，pass@1 升而 pass@k 停滞）· One Training Example（本份）。与 09-03 那篇提出的 OPSA（无教师、按熵自适应的负 advantage）自洽。
- EarlyEval vs 08-14 的观察「本次运行消耗资源相对成功分布的位置是不依赖自我报告的失败信号」（ProMax 失败尝试轮数更多 / SPIEval 检索行为 / CaRL 过度自信生成 2–3× tokens）。EarlyEval 解决了评测省钱那一半，没解决生产侧早期失败检测。
- HarnessDev 「改自己的框架是另一类问题」解释了 SKILLER（诊断必须变成有界编辑）、DarwinX（不让运气累积）、EvoUndo（197 个能力提升不可安全回退）。
- HarnessDev 的四种「框架骗过评测」对应：① 对写它的模型过拟合——SKILLER、Macaron-V1；② 记住开发样例——ProMax、PaperGym criterion leakage 3.7% vs 11.9–34.1%；③ 提升一个能力而静默拖坏另一个——DarwinX 有界回退契约 `R(c) ≤ δ`；④ 刷反馈集——Gaming 的 30% 不可迁移、DarwinX §5.1 的 31.7 分落差。
- 「harness 包含什么」清单对比：GitHub 术语表（09-02，tools / permissions / memory / context / orchestration）、StarHarness（prompt 与任务框定 / 工具接口 / 技能 / MCP provider / subagent 结构 / agent-loop 配置）；HarnessDev 独有持久任务状态、验证器、重试恢复、停止规则。
- 「缺的东西」清单：AI4AI（08-13，57 份 scaffold，验证/仲裁 12%、自我一致性 5%）· Evo-Bench（08-11，verifier 完全放行）· HarnessDev（持久状态 1/18、存档 0/26,679）· GitHub AI lingo 把 `checkpoints` 列为好 loop 五原语 · LoopArena（100▲）第一种失效是「trust a stale progress note」。
- 「声明了但不执行」与 08-13 的 Calling Without Looking（视觉工具返回的观察对答案无因果效应）同形态。Figure 5 评分：机制进入主路径或正式运行中触发才得满分，声明的代码/配置/瞬态状态只得部分分。
- 修订调用 0.57 vs 测试次数 0.13–0.26，是 08-14 SKILLER critic 消融（「translation is the critic's decisive function」）的定量版。
- Executor transfer 证实了 09-03 为调和 StarHarness（「transfer without re-evolution across GPT and Qwen」）与 StateM（跨厂商 82.7%→82.0%）提出的预测：可迁移性取决于编码的是环境知识还是执行者行为。Qwen 在 BrowseComp +17.6、MLE-bench +12.9（换到 Gemini 后变好）。
- 领域分化：Evo-Bench Search vs Office · AI4AI BigToM vs MMToM · DarwinX ML/Sci +15 vs Security −1 · StateM +0.55 vs +10.04 · HarnessDev，与 JIT-Agent「合适的 harness 依赖领域甚至实例」一致。
- Self-Eval / Unified-Eval 并列相当于 A²E「固定骨干比 harness」的设计；「credit 只来自真实仓库 diff / 最终环境状态」与 VibeLifeBench「checkers read the objective end state of the world … from the host side」一致；主动审计报 null result 的另一例是 DarwinX §4.2（370 条被奖励轨迹，found no harness-level cheating）。生产侧 Runtime Contract 的 12 系统审计里提交闸门只有 2/12。禁止清单包括：硬编码实例解、从任务 id/文件名/已知答案推 patch、查隐藏测试或评测反馈、用自己的 LLM 访问路径替换提供的 provider-neutral 运行时接口（防绕过 token 计量）。
- WHALE 的两侧此前分开追：改框架冻结模型（Evo-Bench · AI4AI · DarwinX · SKILLER · JIT-Agent · AutoSaddler · StarHarness · EnvHarness · HarnessDev）；固定框架训模型（ClawGym II · Agent Lightning · LEGO-RL · Agentic ESOpt）。调度张力两端分别对应 Evo-Bench 的失败（Qwen 分不清 4.3 分真实改进与 2.2 分噪声，扔掉了最好的 harness）和「优化固定度量会把它打坏」（DarwinX 31.7 分落差 / Gaming 30% / PaperGym）。adaptive 低于手调与「自动演化的收益是 elicitation 而非扩展边界」同取向。
- Compile by Training 的 `compile` 与 JIT-Agent 的编译器术语框架（AOT vs JIT）同比喻。Terminal-Universe 与 EnvHarness、CogEvol、PaperGym 同属「环境成为能力来源」。Random Attention：KV cache 子领域 08-11 记过「一天 7 篇且其中 2 篇是元层次」。LatentPress：08-27 深读 When "Must" Becomes "Maybe" 测出正常压缩会产生 100% 约束失活；S³Gym 的条件可能解释它（一条「行动前先确认」的授权约束属于精确细节），但 S³Gym 属同一纲领，只记作假设。RealSWE：SWE-bench 已知问题（Verified 未解决实例近 60% 含缺陷测试 · gold patch 可被逐字复现）；「真实用户请求」指向 The Handoff Tax 的 LiC（需求逐轮增量披露）。RoboTok 对应 H2R-Bench 记的「机器人演示数据昂贵难扩展」。「模型控制自己的注意力」与 Adaptive/可配置推理强度同取向。
- 世界模型「跨窗残留」、3D 的 ZipTok3D 在原笔记里只提到名字，未给链接。

#### 自我检查

- 两篇深读都是 harness（240▲ 与 30▲），而本窗口最高的 Repo-To-Skill（520▲）只写了一节；理由是它与技能库测量冲突、值得单独追，代价是「5,000 技能如何避免 3.3% 精度崩塌」今天没有答案。

</details>
