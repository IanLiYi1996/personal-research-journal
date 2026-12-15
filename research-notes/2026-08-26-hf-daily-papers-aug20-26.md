# HF 每日论文 · 8 月 20–26 日：harness 的思路用到了环境上，而换 harness 对最终成绩影响不大

> 本份覆盖 08-20（补齐当天后进的论文）、08-21、08-24、08-25、08-26 的 Hugging Face Daily Papers（08-22、08-23 周末没有新论文），去重后 102 篇新论文，选点赞最多的 25 篇，外加正文讨论到的 FlowEvo。

先解释一个贯穿本期的词：**harness**（套在模型外面的运行框架，包括技能、记忆、工具、状态管理和检查规则；模型权重不变）。

## 今天看什么

- **不只能给 agent 套 harness，也能给环境套。** [EnvHarness](https://huggingface.co/papers/2608.19880)（本期最高 263▲）不改原环境和打分器，只用插件改初始状态、交互接口、把几个环境串成复合任务，按 agent 的弱点定制训练环境。留出实例上最多涨 9 分，环境数量越多效果越好，而真实环境和其他生成环境会饱和。**最值得读。**
- **换 harness，最终成绩变化落在噪声里；变化在过程里。** [Prime Agent](https://huggingface.co/papers/2608.23552) 在 nanoGPT 速通实验里发现，harness 对最终纪录的影响比实验噪声还小；但同一个 DeepSeek V4 Pro，在 Prime Agent 下每 100 次训练会在训练脚本外另做 7.6 次实验，在 Claude Code 下只有 1.2 次。
- **一手论文推翻了一篇中文报道的归因。** 量子位曾以「Kimi K3 靠 Harness 逼近 Opus 5」报道相关结果；论文原文说 harness 对最终纪录的作用小于噪声，报道里的「18 个模型」和各家步数在论文里也找不到。
- **Prime Agent 在 ARC-AGI-3 上从 30% 涨到 95.5%**，并且在表注里明说「加粗不代表统计显著，没有不确定性区间」，这种坦白值得学。
- 其余值得留意：[Apodex 1.1](https://huggingface.co/papers/2608.23283)（173▲）、[MemTrapBench](https://huggingface.co/papers/2608.20202)（记忆会误导 agent 的「认知陷阱」基准）、[SWE-bench Science](https://huggingface.co/papers/2608.19799)（科学工程任务版 SWE-bench）。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---:|
| 1 | [EnvHarness](https://huggingface.co/papers/2608.19880) | 唤醒静态世界以供 agent 学习：给环境加插件 | 263 |
| 2 | [Apodex 1.1](https://huggingface.co/papers/2608.23283) | 为复杂工作扩展 agentic 智能 | 173 |
| 3 | [FACET](https://huggingface.co/papers/2608.18580) | 合成终端任务时保住源意图与可执行状态 | 119 |
| 4 | [4DAnyone](https://huggingface.co/papers/2608.20335) | 从随手拍的单目视频造出任何人的 4D 模型 | 76 |
| 5 | [EchoWM](https://huggingface.co/papers/2608.23189) | 开放且可「进入」的全模态世界模型 | 64 |
| 6 | [SWE-bench Science](https://huggingface.co/papers/2608.19799) | 编码 agent 能否解决科学工程任务 | 63 |
| 7 | [TLive-Omni](https://huggingface.co/papers/2608.20958) | 电商直播的全模态理解模型 | 55 |
| 8 | [LLM Agent 时代的图工程](https://huggingface.co/papers/2608.21156) | 从个体智能到系统智能 | 47 |
| 9 | [概念扩展与稠密监督做图像编辑](https://huggingface.co/papers/2608.16812) | 靠概念扩展与稠密监督提升图像编辑 | 46 |
| 10 | [WithEveryone](https://huggingface.co/papers/2608.20336) | 群体图像生成的统一规划与身份对应 | 41 |
| 11 | [Let's Scale Step by Step](https://huggingface.co/papers/2608.20061) | 大规模 MoE 的算力高效超参数迁移 | 39 |
| 12 | [InfinityEdit](https://huggingface.co/papers/2608.20910) | 用轻量适配器做无限长视频编辑 | 35 |
| 13 | [MobilePA-Bench](https://huggingface.co/papers/2608.23035) | 在复杂真实任务上评测手机端规划 agent | 34 |
| 14 | [化学合理性 · 单步逆合成](https://huggingface.co/papers/2608.18940) | 训练懂化学合理性的 LLM 做单步逆合成 | 33 |
| 15 | [ParaTempo](https://huggingface.co/papers/2608.16425) | 用时序置信度做高效并行推理 | 33 |
| 16 | [MemTrapBench](https://huggingface.co/papers/2608.20202) | 评测 LLM 使用记忆时的认知陷阱 | 32 |
| 17 | [Prime Agent](https://huggingface.co/papers/2608.23552) | 一个自我改进的 RLM harness | 32 |
| 18 | [SkillEvo](https://huggingface.co/papers/2608.13120) | 从多轮交互反馈中自我更新的演化梯度 | 31 |
| 19 | [Beyond Correctness](https://huggingface.co/papers/2608.12781) | 混合思维多模态模型的响应行为评测与对齐 | 30 |
| 20 | [The Mask Is Not the Model](https://huggingface.co/papers/2608.22876) | 审计注意力 / 状态空间 / 混合架构的前缀不变性 | 29 |
| 21 | [OmniAssistBench](https://huggingface.co/papers/2608.21360) | 全模态 LLM 的助手式交互基准 | 28 |
| 22 | [Block3D](https://huggingface.co/papers/2608.19567) | 分块扩散做高效文生 3D | 27 |
| 23 | [ForgeWM](https://huggingface.co/papers/2608.14022) | 少步、动作条件视频世界模型的渐进因果训练 | 24 |
| 24 | [RISE](https://huggingface.co/papers/2608.20430) | 世界动作模型的自适应想象 | 24 |
| 25 | [Densing Law · 用户表示学习](https://huggingface.co/papers/2608.23392) | 面向十亿级容量用户表示学习的 Densing Law | 22 |

## 精读 1：给环境也套一层 harness（EnvHarness，Google Cloud AI Research / UNC Chapel Hill / 圣路易斯华盛顿大学，263▲）

论文：[EnvHarness: Awakening Static Worlds for Agent Learning](https://arxiv.org/abs/2608.19880)。论文自述代码在 `github.com/google-research/envharness`（未访问核实）。

**一句话**：EnvHarness 借用 agent harness「插件式改造、不动底层」的做法，在不改原环境、不改原打分器的前提下，按 agent 的弱点自动定制训练环境；留出实例上最多涨 9 分，且环境越多效果越好。

**它要解决什么问题**：agent 靠和环境交互来学，但环境是人手搭的、静态的。原文说它们「看不见 agent 的弱点，agent 一进步就落后了」。已有的「自动生成环境」方法有三个问题：需要领域专用流水线；依赖昂贵或不可靠的验证器；生成出来的仍是静态环境。

**怎么做的**：

1. **把环境当成冻结的「模型」，外面加插件**。三类插件分别改：环境的初始状态（Stage）、agent 与环境的交互接口（Contract）、把不同环境串成复合任务（Chain）。用途是隔离某项技能、拉长任务步数或调整难度。
2. **原环境的任务和验证器一律不动**。每个改造后的环境都保留原来的验证器（打分器）。也就是说，能变的是环境的行为，打分的东西不在优化范围内。
3. **EnvRigger 自动生成插件**：把目标策略当黑盒，只看它的执行轨迹，诊断出缺陷，合成针对这个缺陷的插件，再用新的 rollout（重新跑一遍）确认插件确实起作用，不行就继续改。

![EnvHarness 把 agent harness 的「插件式改造、不动底层」用到环境侧](2026-08-26-hf-daily-papers-aug20-26/envh-Harness.jpg)
*这张图看什么：上半是熟悉的 agent harness，冻结的 LLM 加上技能、记忆、工具；下半是 EnvHarness，冻结的环境加上 Stage（改初始状态）、Contract（改交互）、Chain（串联多个环境）。两边结构对称，雪花表示底层不动。*

**结果**：

| 项 | 数字 |
|---|---|
| 范围 | 5 个基准、4 个领域（SWE-bench Verified、OfficeQA、SpreadsheetBench 等） |
| 对比对象 | 原始环境，以及领域专用的环境生成流水线 |
| 留出实例上的提升 | 最多 +9.0 分 |
| 效率 | 执行步数少 9.8% |
| 随环境数量扩展 | SWE-bench Verified 上，同样的环境预算下 EnvHarness 持续变好，真实环境和生成环境趋于平缓 |

最后一行比 +9.0 更有意思：它说的不是「更高」，而是「不饱和」。另一半贡献是强化学习：作者说它提供了更好的优化信号，让策略和环境能持续、有针对性地「一起演化」。

**要打折扣的地方**：

- 「最多 +9.0 分」是上限措辞，没看逐基准表，应理解为最好情况而不是典型值。
- 训练环境按策略弱点定制后，留出集上的提升会不会部分来自「留出集和定制环境分布相近」？论文说是留出实例，但没核实留出集怎么构造。
- 只读了摘要、引言和贡献列表（约全文前 1/5），方法细节和「环境越多越好」那张图的具体数值没读。
- 不改验证器封住了「改写打分器」这条路，但封不住「学会打分器没说出口的偏好」。EnvRigger 用新 rollout 是否成功来接受插件，本身就是一个反馈循环，论文没讨论这一点。

**对我们有什么用**：做 agent 评估或训练时，可以把「环境」也当成可插件化的部分，而不是只调 agent。「改什么都行，打分器不动」是一条值得照搬的设计约束。

## 精读 2：换 harness，变的是过程而不是成绩（Prime Agent，普林斯顿 / Prime Intellect / MIT，32▲）

论文：[Prime Agent: A Self-Improving RLM Harness](https://arxiv.org/abs/2608.23552)，Seth Karten、Alex L. Zhang 等。首发 2026-08-05，当前版本 08-24。

**一句话**：Prime Agent 给模型一个持久的 REPL（可交互的代码执行环境）、递归子 agent 和磁盘记忆，在 ARC-AGI-3 上把成绩从 30% 提到 95.5%；但在 nanoGPT 速通上，作者发现换 harness 对最终纪录的影响比实验噪声还小，真正的差别出现在模型「怎么做实验」上。

**它要解决什么问题**：一个 harness 好不好，通常看最终分数。作者想让 harness 不再把自己的缺陷变成「模型的失败」，并测出模型真实的能力上限。原文说法是：一个低摩擦、表达力强的 harness，可以「防止 harness 的失败变成模型的失败」。

**怎么做的**：

1. **把状态分四层**（图 2）：L0 模型权重、L1 当前上下文、L2 持久 REPL 和递归子 agent、L3 磁盘上的历史、产物、记忆、技能。L1 和 L2 之间是「模型上下文边界」：上面的东西不占 token，由程序显式管理。作者说这让系统「更像冯·诺依曼机」，模型可以读写当前生成之外的可寻址状态。
2. **强调「表达力」而不是固定流程**：harness 不编码某一种工作流，而是提供原语，让模型在推理时自己搭程序、子 agent 和反馈循环。
3. **在多个基准上和原生 / 流行 harness 对比**：Pi、Claude Code、Codex，部分基准上还有 Hermes Agent、OpenCode、Kimi-Code。基准包括 ARC-AGI-3、长上下文编码、GPU kernel 生成（PMPP-Hard）、模拟器构建（EmulatorBench）和 nanoGPT 速通。

![图 2：Prime Agent 的四层状态，L1 与 L2 之间是模型上下文边界](2026-08-26-hf-daily-papers-aug20-26/prime-fig2.png)
*这张图看什么：从下往上是权重、上下文、REPL 与子 agent、磁盘状态，右列是每层各自的维护方式（微调、压缩、「agent 自己做垃圾回收」、精炼）。中间那条红线以下是模型直接「看见」的东西，以上是 harness 替它管的。*

**结果**：

- **ARC-AGI-3**：RHAE Best@1 从 30% 到 95.5%（摘要写 95.5%，引言写 95%，略有不一致）。
- **其他基准**：「持平或超过」对比的 harness；按 token 算，Prime Agent 用更少的 token 达到和 Codex、Kimi-Code 一样的效果。
- **nanoGPT 速通**：持续跑了 85.5 小时，产生 19 条经过验证的纪录（每条按 8 个随机种子的平均验证）。三个模型（Kimi K3、DeepSeek V4 Pro、GLM 5.3）分别和另一个 harness 对比后，作者的结论是：**「与实验噪声相比，harness 的选择对最终纪录影响很小。但模型的行为不同。」**

行为上的差别见图 6：

![图 6：每 100 次训练运行中，模型在训练脚本之外另做的实验数](2026-08-26-hf-daily-papers-aug20-26/prime-fig6.png)
*这张图看什么：橙色是 Prime Agent，灰色是其他 harness。DeepSeek V4 Pro 在 Prime Agent 下每 100 次训练另做 7.6 次实验，在 Claude Code 下只有 1.2 次，约 6 倍；GLM 5.3 和 Kimi K3 也是 Prime Agent 更高，但差距小得多。计数是作者从完整轨迹手工分类的。*

| 观察 | 数字 |
|---|---|
| DeepSeek V4 Pro 训练脚本外的实验：Prime Agent vs Claude Code | 约 6 倍（7.6 vs 1.2 / 每 100 次训练） |
| Kimi K3 自己写的一个探测函数 | 用它跑了约 90 次筛选实验，19 条验证纪录全部经过它 |
| 同一个模型在它自家 CLI 下 | 「所有操作都是直接改文件，没有搭任何这样的设施」 |

这些实验包括：在合成梯度上模拟候选优化器、在启动训练前数值优化更新规则的系数。附录里还写到 Kimi K3 用全局优化器重新推导了 Newton–Schulz 迭代的系数，并逐位检查了 bf16 舍入。

这说明：**最终指标（步数纪录）看不出 harness 的作用，过程指标（训练脚本外的实验数）看出了 6 倍差异。** 作者对「为什么 DeepSeek 收益最大」给了一个假说：DeepSeek 自家的 agent harness 有类似的代码执行模式，所以 REPL 正好匹配它训练时见过的工作流。

**拿一手来源核对二手报道**。8 月 21 日量子位有一篇《闭源RSI的严父：18个Agent自主科研，Kimi K3 靠 Harness 逼近 Opus 5》。对照论文：

| 报道里的说法 | 论文里的情况 |
|---|---|
| 18 个前沿模型参加 nanoGPT 速通 | 论文的 nanoGPT 实验只有三个模型（Kimi K3、DeepSeek V4 Pro、GLM 5.3） |
| Kimi K3 2930 步、Opus 5 2920、GPT-5.6 Sol 3042、基线 3290、人类纪录 2600 | 论文里没有这些数字；报道自己说这些来自「原始结果页」，不是这篇论文 |
| Kimi K3 自己写实验函数、搭小型数值实验来验证 Newton-Schulz | 论文证实，而且写得更具体 |
| 全程沙箱、彻底断网 | 论文写的是「文件系统、网络和凭据权限遵循运行环境」；EmulatorBench 上写明「在沙箱中、不提供参考实现」；没找到「断网」的说法 |
| 标题：Kimi K3「靠 Harness」逼近 Opus 5 | 论文说 harness 对最终纪录的影响小于噪声，这个归因不成立 |

当时读报道就该打折：报道自己提到「同一个种子重复跑，loss 也会因 GPU 非确定性变化」，那么 2930 和 2920 差 10 步，在没有区间的情况下很可能是噪声。论文现在用一句话确认了这一点。

**要打折扣的地方**：

- Prime Intellect 既是作者又是厂商：自家 harness 在自选基准上胜出，多基准和同模型对照能缓解，但不等于独立复现。
- 「持平或超过」包含打平；表 1 明说没有区间，不应读成「更好」。
- 第 4 节之后的完整表格和 Factorio、MazeBench 部分没读。
- 好的一面：表 1 注明「加粗只表示点估计更高，不代表统计显著，没有不确定性区间」；图 6 区分了审计过的分母和从启动命令估计的分母。

**对我们有什么用**：评估一个 harness 或工作流改动时，最终分数没动不等于没用，要看它改变了哪个过程量（比如 agent 自己做了多少验证实验）。另外，harness 的收益可能取决于它是否匹配模型训练时见过的工作流，挑选「模型 + harness」组合时值得一起考虑。

## 其余论文

### 自我改进与协同演化

- **[Apodex 1.1](https://arxiv.org/abs/2608.23283)**（173▲）：Apodex Discovery 的后续版本，标题改成「为复杂工作扩展 agentic 智能」。上一版的六维评分明确独立于最终任务成功率；1.1 是否保留，未读，下一份优先读。
- **[SkillEvo](https://arxiv.org/abs/2608.13120)**（31▲）：从多轮交互反馈中自我更新的「演化梯度」。仅看了标题。
- **[FlowEvo](https://arxiv.org/abs/2607.21596)**（19▲，Top 25 之外，[HF](https://huggingface.co/papers/2607.21596)）：让工作流和执行者同时演化，而不是只改其中一边。仅看了标题。
- **[Beyond the Stability-Exploration Dilemma: Environmental Regularization](https://arxiv.org/abs/2608.23311)**（15▲，Top 25 之外，未入库）：「环境正则化」和 EnvHarness 同样是从环境侧下手。仅看了标题。

### 评测与失效诊断

- **[MemTrapBench](https://arxiv.org/abs/2608.20202)**（32▲）：把「记忆会主动误导 agent」做成基准（认知陷阱）。仅看了标题。
- **[SWE-bench Science](https://arxiv.org/abs/2608.19799)**（63▲）：把 SWE-bench 搬到科学工程任务上。SWE-bench 系列有两条老问题（Verified 里未解决实例近 60% 含有缺陷测试、前沿模型能逐字复现标准补丁），这个新版本最该先问测试质量和污染控制。未读。
- **[FACET](https://arxiv.org/abs/2608.18580)**（119▲）：合成终端任务时，不只保住文字描述，还保住源意图和可执行状态。仅看了标题。
- **[MobilePA-Bench](https://arxiv.org/abs/2608.23035)**（34▲）、**[OmniAssistBench](https://arxiv.org/abs/2608.21360)**（28▲）：手机端规划 agent 和全模态助手交互的基准。
- **[Beyond Correctness](https://arxiv.org/abs/2608.12781)**（30▲）：混合思维多模态模型，除了答对，还评测和对齐「响应行为」。

### 架构与推理

- **[The Mask Is Not the Model](https://arxiv.org/abs/2608.22876)**（29▲）：审计注意力、状态空间和混合架构的「前缀不变性」。标题的意思是：因果掩码只是表示自回归的方式，不等于模型实际怎么计算。仅看了标题，列为待读；相关背景见 [[2026-08-12-topic-softmax-linearization-and-k3]]。
- **[ParaTempo](https://arxiv.org/abs/2608.16425)**（33▲）：根据置信度随时间的变化来分配并行推理的算力。
- **[Let's Scale Step by Step](https://arxiv.org/abs/2608.20061)**（39▲）：大规模 MoE 的算力高效超参数迁移。**[FlashPrefill V2](https://arxiv.org/abs/2608.19758)**（17▲，Top 25 之外）。
- **[Graph Engineering in the Era of LLM Agents](https://arxiv.org/abs/2608.21156)**（47▲）：副标题「从个体智能到系统智能」，从图工程角度讲 agent 系统。

### 世界模型与视觉

- 世界模型：**[EchoWM](https://arxiv.org/abs/2608.23189)**（64▲，开放、可进入的全模态世界模型）、**[ForgeWM](https://arxiv.org/abs/2608.14022)**（24▲，渐进因果训练）、**[RISE](https://arxiv.org/abs/2608.20430)**（24▲，自适应想象）、**[Decision-Metric Alignment in Latent World Models](https://arxiv.org/abs/2608.18746)**（16▲，Top 25 之外，潜空间世界模型的决策指标对齐）。
- 生成与编辑：**[4DAnyone](https://arxiv.org/abs/2608.20335)**（76▲）、**[TLive-Omni](https://arxiv.org/abs/2608.20958)**（55▲）、**[概念扩展与稠密监督做图像编辑](https://arxiv.org/abs/2608.16812)**（46▲）、**[WithEveryone](https://arxiv.org/abs/2608.20336)**（41▲）、**[InfinityEdit](https://arxiv.org/abs/2608.20910)**（35▲）、**[Block3D](https://arxiv.org/abs/2608.19567)**（27▲）。

### AI for Science 与其他

- **[训练具化学合理性意识的 LLM 做单步逆合成](https://arxiv.org/abs/2608.18940)**（33▲）：用化学合理性作为生成器之外的有效性检查。
- **[Densing Law for User Representation Learning](https://arxiv.org/abs/2608.23392)**（22▲）：十亿级用户表示学习的「密度定律」。

## 本期观察

**harness 的思路已经不限于 agent 一侧。** 此前的 harness 工作都在 agent 那边：改框架冻结模型（如 StateM）、固定框架训练模型（如 Agent Lightning、LEGO-RL）、评测框架和技能本身（如 Demystifying Agent Skills）。EnvHarness 把同样的「插件改造、核心不动」用到环境上，并且明确不碰验证器。这个模式可以概括为：任何一侧都可以加插件，而不动它的核心。

**最终指标不动，不代表改动没用。** Prime Agent 的 nanoGPT 结果是个干净的例子：最终纪录看不出 harness 差异，训练脚本外的实验数却差 6 倍。上周 Demystifying Agent Skills 也发现「用对技能的精度」和任务成功率互相独立。两者合起来的实践含义是：一个改动没有移动最终指标时，下一步该问的是「它改变了哪个过程量」，而 Prime Agent 给了一个做法：数行为。

**harness 的收益取决于它和模型的匹配程度。** Prime Agent 认为 DeepSeek 收益最大，是因为 REPL 匹配了它训练时见过的工作流。这是一个可以检验的预测：harness 的收益应当和「它提供的原语是否出现在该模型训练分布里」相关。

## 值得继续追的问题

1. EnvRigger 用「新 rollout 成功」来接受插件，这是一个反馈循环，会不会把验证器的隐含偏好编码进插件？
2. 量子位引用的 nanoGPT 步数榜单到底来自哪个页面？按论文自己的说法，那个榜单的名次本身就该打折。
3. Apodex 1.1 是否保留了「独立于最终成功率」的评分设计？
4. SWE-bench Science 怎么处理测试质量和污染？不交代这两点，分数就没法读。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2608.19880](https://arxiv.org/abs/2608.19880) | EnvHarness |
| [2608.23283](https://arxiv.org/abs/2608.23283) | Apodex 1.1 |
| [2608.18580](https://arxiv.org/abs/2608.18580) | FACET |
| [2608.20335](https://arxiv.org/abs/2608.20335) | 4DAnyone |
| [2608.23189](https://arxiv.org/abs/2608.23189) | EchoWM |
| [2608.19799](https://arxiv.org/abs/2608.19799) | SWE-bench Science |
| [2608.20958](https://arxiv.org/abs/2608.20958) | TLive-Omni |
| [2608.21156](https://arxiv.org/abs/2608.21156) | Graph Engineering in the Era of LLM Agents |
| [2608.16812](https://arxiv.org/abs/2608.16812) | 概念扩展与稠密监督做图像编辑 |
| [2608.20336](https://arxiv.org/abs/2608.20336) | WithEveryone |
| [2608.20061](https://arxiv.org/abs/2608.20061) | Let's Scale Step by Step |
| [2608.20910](https://arxiv.org/abs/2608.20910) | InfinityEdit |
| [2608.23035](https://arxiv.org/abs/2608.23035) | MobilePA-Bench |
| [2608.18940](https://arxiv.org/abs/2608.18940) | 化学合理性意识 · 单步逆合成 |
| [2608.16425](https://arxiv.org/abs/2608.16425) | ParaTempo |
| [2608.20202](https://arxiv.org/abs/2608.20202) | MemTrapBench |
| [2608.23552](https://arxiv.org/abs/2608.23552) | Prime Agent |
| [2608.13120](https://arxiv.org/abs/2608.13120) | SkillEvo |
| [2608.12781](https://arxiv.org/abs/2608.12781) | Beyond Correctness |
| [2608.22876](https://arxiv.org/abs/2608.22876) | The Mask Is Not the Model |
| [2608.21360](https://arxiv.org/abs/2608.21360) | OmniAssistBench |
| [2608.19567](https://arxiv.org/abs/2608.19567) | Block3D |
| [2608.14022](https://arxiv.org/abs/2608.14022) | ForgeWM |
| [2608.20430](https://arxiv.org/abs/2608.20430) | RISE |
| [2608.23392](https://arxiv.org/abs/2608.23392) | Densing Law · 用户表示学习 |
| [2607.21596](https://arxiv.org/abs/2607.21596) | FlowEvo |

本份 26 篇（Top 25 + FlowEvo）已全部入库（`references/references.bib`：2264 → 2290，0 次 OpenAlex 回退）。HF 页面链接见上方总览表。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取概况

- **抓取时间**：2026-08-26 02:36 UTC（本日第一份，无后缀）
- **覆盖**：08-20 桶回填 + 08-21 + 08-24 + 08-25 + 08-26（⚠️ **08-22/08-23 双双 0 篇**）
- **窗口唯一**：**111 篇** ｜ 对照最近 8 份 digest 的 114 个已引用 id 去重后 **新增 102 篇**，取 **Top 25**
- **数据源**：HF `GET /api/daily_papers?date=YYYY-MM-DD&limit=100&sort=publishedAt`

> ⚠️⚠️ **本份是 5 天空缺补跑（08-21~08-25 HF 一次都没跑）**，而 `runlog.py check` 在开头就把它报出来了：
> ```
> 2026-08-25 hf: NO RUN    2026-08-24 hf: NO RUN    2026-08-23 hf: NO RUN
> 2026-08-22 hf: NO RUN    2026-08-21 hf: NO RUN
> 2026-08-25 reddit: NO RUN … (4 天)    2026-08-25 tech-blogs: NO RUN … (4 天)
> ```
> 🚨⭐⭐⭐ **而 AWS 08-21~08-25 五天全在** ⟹ **「AWS 活、其余死」这个不对称形态第六次出现，且这次发生在 08-24 那次全新重建之后** —— 直接印证了我重建时写下的那句：**「重建 cron」与「会话跑不起来」是两件独立的事，重建只解决到期消失这一种。**
>
> ⭐ **HF 是四个源里唯一能完整补回的**（日期桶按日期索引、不随时间滑走），所以本份内容没有损失；⚠️ 而 tech-blogs 那 4 天里最浅的几个 feed（arXiv cs.AI / LessWrong / 量子位）已经追不回来了。

#### 桶读数

| 桶 | 本次（08-26 02:36）| 上次读数 | 变化 |
|---|---:|---|---|
| **08-20** | **22** | 13（08-20 05:24 首读）| **+9** |
| **08-21** | 26 | — | 首读 |
| **08-22（周六）** | **0** | — | ⚠️ 空档 |
| **08-23（周日）** | **0** | — | ⚠️ 空档 |
| **08-24** | 22 | — | 首读 |
| **08-25** | 35 | — | 首读 |
| **08-26** | 6 | — | 首读（02:36 凌晨） |

⭐ **08-22/08-23 双双 0 篇＝周末空档第四次确认**（此前 08-08/09、08-15/16、08-22/23）。
⚠️ **日期上限 guard 连续第 10 天既生效又不准**：拉 08-27 返回错误对象（声称上限 `2026-08-25T00:00:00.000Z`），**而它同时能取到 08-26 的 6 篇** ⟹ 上限提示本身滞后，实用结论不变：每天都拉、靠 `isinstance` 兜住。

#### 编辑选择与各篇所在桶

⭐ **本次边界清晰无需编辑替换**：第 25 名 22▲、第 26 名 19▲。⚠️ 但第 26 名 **FlowEvo**（工作流与执行者协同演化）正中主线，已在正文讨论并**一并入库**。

桶：08-20 = 化学逆合成；08-21 = EnvHarness、FACET、4DAnyone、SWE-bench Science、WithEveryone、MemTrapBench、SkillEvo、ForgeWM；08-24 = 图工程、Let's Scale Step by Step、InfinityEdit、ParaTempo、Beyond Correctness、OmniAssistBench；08-25 = Apodex 1.1、EchoWM、TLive-Omni、图像编辑、MobilePA-Bench、Prime Agent、The Mask Is Not the Model、Block3D、RISE、Densing Law。

原「harness 进标题」统计：

| arXiv | 标题里的 harness | ▲ |
|---|---|---:|
| 2608.19880 | **EnvHarness**: Awakening Static Worlds for Agent Learning | **263** |
| 2608.23552 | Prime Agent: A Self-Improving RLM **Harness** | 32 |

⟹ ⭐⭐ W34 cross-digest 我记的是「六篇论文标题含 harness，跨四个子领域」，本份继续（263▲ 是本份最高分）。**而 EnvHarness 的新意不在用词而在方向：它把 harness 那套「插件式改造、不动底层」的做法用到了环境上，而不是 agent 上。**

#### 取全文与配图

> ⚠️ 取全文：HF `.md` 返 **52,630 字节**的 HF 页面外壳 —— ⭐⭐ **这个常数第三次命中，现在完全可以当判据用**（前两次是 08-18 的 ClawGym II / Agentic Transaction 与 08-20 的 StateM）→ arXiv HTML 96,523 字符。⭐ 配图又不是 `x{N}.png` 而是 `figures/*.jpg`（连续第四次）。

> ⚠️ HF `.md` 返 **223 字节**退化响应（标题是 `pmpp-hard.svg`）→ arXiv HTML 38,159 字符，**该 HTML 无可用配图**。

> 改写时（2026-12-15）补图：Prime Agent 的图 2、图 6 由 arXiv PDF 用 pymupdf 渲染（`prime-fig2.png`、`prime-fig6.png`）。

#### 与旧笔记的关联（原文摘录）

⟹ ⭐⭐⭐ **这给我追了一个月的 harness 主线加了第四个方向。** 此前三个都在 agent 那一侧：

| 方向 | 代表 |
|---|---|
| 改 harness、冻结模型 | StateM / Evo-Bench / DarwinX / AI4AI / SKILLER |
| 固定 harness、训模型去用好它 | ClawGym II / Agent Lightning / LEGO-RL |
| 测 harness 与技能本身 | A²E / Demystifying Agent Skills / Grounded Reasoning Cup |
| ⭐ **改环境、冻结环境逻辑** | **EnvHarness（本篇）** |

⟹ ⭐⭐⭐ **改造被限制在「环境的行为」上，而「打分的那个东西」明确不动** —— 这正是我这两周归纳的两类解法里的第二类：**让度量留在优化压力之外。**

⭐⭐ **而它恰好回避了 StateM §4.7 机制 2 警告的那个通道**：那边的问题是「harness 通过反复的验证器反馈，把评测者未言明的约定吸收成自己的持久规则」；本篇因为**结构上不允许动 verifier**，所以那条通道被封住了。⚠️ 但这只封住了「改写 verifier」这一种，**「学会 verifier 的未言明偏好」这一种仍然可能** —— 论文没有讨论这一点，我列为 Open Question。

⟹ ⭐⭐ **「用新 rollout 复验才算成功」与 DarwinX 的 preserve-and-extend（保留下来的胜利必须在更高保真度下重验）是同一手法** —— 而这是我归纳过的「起作用的不是更好的度量，而是对被保留的收益做重复验证」。

⟹ ⭐⭐⭐ **最后那条形态比 +9.0 分更有意思**：它说的不是「更高」而是「**不饱和**」。⭐ 而这与我此前记的「收益极不均衡」是不同的量——那些讲的是**在哪类任务上有收益**，这条讲的是**收益随环境数量增长会不会停**。⚠️ 我只看到 Figure 1 的描述、未读该图的具体数值。

⭐ 另一半是 RL：「provides a **superior optimization signal** for reinforcement learning, enabling continuous, targeted **co-evolution of the policy and its environment**」⟹ ⭐⭐ **而「policy 与 environment 协同演化」按 Co-Evolution 综述（08-12 深读）的定义正是它的 **Stage 2**（Agent–Environment）**，我此前记过该综述自陈 Stage 3 几乎是空的。**本篇是 Stage 2 上一个有具体机制与数字的实例。**

我在 [[tech-blogs/2026-W34d]]（08-21）深读过量子位那篇《闭源RSI的严父：18个Agent自主科研，**Kimi K3 靠 Harness 逼近 Opus 5**》，并记下了一整套数字。现在论文出来了，逐条核对：

⭐⭐ **而这不是「谁错了」**：量子位原文写的是「在**原始结果页**中跑出了 2930 步的成绩」—— 它报的是 Prime Intellect 的一个**结果页/榜单**，不是本篇论文。⟹ ⭐⭐⭐ **正确的处理是：那些步数与「18 个模型」仍然单源于量子位对一个结果页的阅读，我不应该把它们当作论文结论引用。** 我在 08-21 那份里没有说清这一点，现在补上。

我 08-21 写过：

> ⚠️⚠️ 「我要给这个『10 步』打一个折，而理由来自文章自己：正文写『甚至有模型发现，**同一个 seed 重复跑，loss 也会因为 GPU 非确定性发生变化**』⟹ 既然被测者自己都发现了运行间噪声，那么 2930 vs 2920 这 10 步（占 690 步空间的 1.4%）在没有区间的情况下很可能落在噪声里。」

⟹ ⭐⭐⭐ **一手来源明确说 harness 对最终记录的影响相对实验噪声很小。** 而量子位的标题是「**Kimi K3 靠 Harness 逼近 Opus 5**」—— 把成绩归因给 harness，**正是论文说不成立的那个归因。**

⭐⭐ **这是我这条「二手压缩会系统性丢掉限定条件、且丢的方向总是让主张变强」纪律迄今最干净的一个案例**，因为三件事同时成立：①二手报道给出了一个强归因 ②我当时凭「它自己提到了噪声」独立打了折 ③一手来源用一句话确认了那个折。⟹ ⭐ **而值得记的是我打折的依据不是怀疑动机，而是「报道自己提供了一个与结论冲突的事实」——这个动作可以复用。**

⟹ ⭐⭐⭐ **这是我要的那个对照：同一个模型，换掉 harness，它就不再自己搭实验设施。** 量子位那篇有「Kimi K3 搭小型数值实验室」这个观察，但**没有这个同模型对照，所以无法把它归因于 harness**；论文补上了这一半。

⭐⭐⭐ **合起来是一条我认为比任何单篇都重要的归纳**：

> **最终指标（nanoGPT 步数）看不出 harness 的作用（作者说落在噪声里），而过程指标（训练脚本之外的实验数）看出 6 倍差异。**
>
> ⟹ ⭐⭐⭐ **这是「只报最终成功率等于没报」的第三个独立机制，而三个的方向各不相同**：**A²E** 是「单轮任务上九个 harness 分数完全相同，分化只在多轮」（分辨率问题）· **Demystifying Agent Skills** 是「检索精度与下游成功率是两个独立的测量，不是一条流水线的两级」（脱钩问题）· **本篇是「最终指标平、过程指标 6 倍」**（作用位置问题）。

⭐⭐ 而它还给「为什么 harness 收益因模型而异」提了一个机制假说：**「This may be due to the fact that DeepSeek's own agent harness provides a similar code-execution mode, so the REPL matches a workflow the model was likely trained on.」** ⟹ ⭐⭐⭐ **这是「model–harness 配对」论点的第四个独立版本**（SKILLER 的技能-执行者配对 / ClawGym II 的模型对 harness 过拟合 / Macaron-V1 的带版本配对 / **本篇：harness 收益取决于它是否匹配模型训练时见过的工作流**）。

⭐⭐⭐ **一句直接对上 ClawGym II 的设计目标**：「This low-friction, expressive membrane **prevents harness failures from becoming model failures** and pushes measurement toward the model's true maximal underlying capability.」⟹ 我 08-18 记 ClawGym II 时把「harness 层缺陷被误记为模型失败」当作一个被发现的问题（那里是流式解析器过早终止工具调用），**本篇把它当成设计目标写出来**。

⟹ ⭐⭐⭐ **这是我这两周反复抱怨「不报区间」之后见到的最诚实的一种处理**：它没有区间，**但它明确说了自己没有区间、且加粗不代表显著**。⭐ 对比 StateM（BusinessBench 每臂一条轨迹、未讨论噪声）与 Evo-Bench（只跑一次），本篇的姿态明显更好。

- ⭐⭐ **[Apodex 1.1](https://arxiv.org/abs/2608.23283)**（**173▲，本份第二高**）—— ⭐ **它是 08-18 那份里 Apodex Discovery（31▲）的后继版本**，而标题从 "Discovery" 换成 "**Scaling** Agentic Intelligence for Complex Work"。⭐⭐ 我 08-18 记过它的 **HDS6 六维评分明确写「independently of final-task success」** —— 若 1.1 保留了这个设计并扩大规模，它就是「只报最终成功率等于没报」这条线上少见的**连续两个版本**的证据。⚠️ 仅标题与 upvote，未读。**列为下一份首选深读。**
- ⭐⭐ **[SkillEvo](https://arxiv.org/abs/2608.13120)**（31▲，*Self-Renewing Evolution Gradients from Multi-Turn Interaction Feedback*）—— ⭐ 「自我更新的演化梯度」+「多轮交互反馈」⟹ 落在我那个三分解（**识别 → 保留 → 翻译**）的「保留」一步上。⚠️ 仅标题。
- ⭐⭐ **[FlowEvo](https://arxiv.org/abs/2607.21596)**（19▲，*Self-Evolving Agents through the **Co-Evolution of Workflows and Executors***，Top 25 外但已入库）—— ⟹ ⭐⭐⭐ **「工作流与执行者协同演化」正是我这条线上一直缺的那个组合**：此前是「改 harness 冻结模型」或「固定 harness 训模型」，**本篇让两者同时变**。⭐ 而按 Co-Evolution 综述（08-12 深读）的严格定义，「两者都变仍只算一个演化体」故它大概仍属 self-evolution 而非 co-evolution —— ⚠️ 但**术语上的靠近本身就是那篇综述说「Stage 3 几乎是空的」之后的一个信号**。⚠️ 仅标题。
- ⭐ **[Beyond the Stability-Exploration Dilemma: Environmental Regularization](https://arxiv.org/abs/2608.23311)**（15▲，Top 25 外未入库，仅记标题）—— ⭐ 「**环境正则化**」这个提法与 EnvHarness 是同一侧（改环境），值得一起追。

#### ⭐⭐ 评测与失效诊断

- ⭐⭐⭐ **[MemTrapBench](https://arxiv.org/abs/2608.20202)**（32▲，*Benchmarking **Cognitive Traps** in LLM Memory Use*）—— ⟹ ⭐⭐⭐ **「记忆不能只当检索」这条线的第七个位置，而且它是第一个把「记忆会主动误导」做成基准的**（此前六个位置是：治理面 Governed Persistent Memory / 数据模型面 FluctlightDB / 内容面 MobileMem / 基底评测 Harness the Memory / 容量问题 HF-IBM 那篇 / 演化状态追踪 arXiv 那篇）。⭐ 而「cognitive trap」这个措辞正对上我 08-18 记 Beyond Final Scores 时那句「experience reuse that can help or **mislead** subsequent decisions」—— **那句是顺带一提，本篇把它做成了测量对象。** ⚠️ 仅标题。
- ⭐⭐ **[SWE-bench Science](https://arxiv.org/abs/2608.19799)**（63▲）—— ⭐ 把 SWE-bench 那套搬到**科学工程任务**上。⟹ ⭐⭐ 与 08-20 记的 **How Do Agents Fail on AutoResearch**（100 个真实前沿研究任务的端到端诊断）同周同向，⭐ **而 SWE-bench 系列的历史教训（Verified 未解决实例近 60% 含缺陷测试、gold patch 可被逐字复现）意味着这个新变体最该先问的是「测试质量」与「污染控制」** —— ⚠️ 我未读，不知它是否处理了这两点。列为待查。
- ⭐⭐ **[FACET](https://arxiv.org/abs/2608.18580)**（119▲，*Preserving Source Intent and **Executable State** in Terminal Task Synthesis*）—— ⭐⭐ 「保住源意图与**可执行状态**」⟹ **正是 StateM 的「状态即上下文与契约的边界」与 Agentic Transaction 的「semantic durability」在**任务合成**这一侧的对应物**：合成任务时要保住的不只是文本描述，而是可执行的状态。⚠️ 仅标题。
- ⭐ **[MobilePA-Bench](https://arxiv.org/abs/2608.23035)**（34▲）· **[OmniAssistBench](https://arxiv.org/abs/2608.21360)**（28▲）· ⭐⭐ **[Beyond Correctness: Benchmarking and Aligning **Response Behaviors** in Hybrid-Thinking MLLMs](https://arxiv.org/abs/2608.12781)**（30▲）—— ⭐ 最后这条的「Beyond Correctness / 响应**行为**」是本窗口第二次出现「正确性之外还要测行为」的框架（第一次是 Apodex 的 HDS6）。

#### ⭐⭐ 架构与推理

- ⭐⭐⭐ **[The Mask Is Not the Model: Auditing **Prefix Invariance** in Attention, State-Space, and Hybrid Architectures](https://arxiv.org/abs/2608.22876)**（29▲）—— ⟹ ⭐⭐ **直接接 [[2026-08-12-topic-softmax-linearization-and-k3]] 那份专题**（softmax 线性化路线与 K3 的混合取舍）与 08-14 记的「混合线性注意力里的大激活」。⭐ **「掩码不是模型」这个标题说的是一件方法学的事：我们用因果掩码来*表示*自回归，但掩码与模型的实际计算不是一回事** —— ⚠️ 仅标题，但这个提法与我那份专题的核心结论（「能把 A 近似成 B 不等于 B 是 A 的子集」）是同一类区分。**列为待读。**
- ⭐ **[ParaTempo](https://arxiv.org/abs/2608.16425)**（33▲，用**时序置信度**做并行推理）⟹ ⭐ 接「算力分配」那条线（现有五个位置），⭐ 而它是靠「置信度随时间的变化」来决定分配，与 08-21 记的 *Learning When to Think* 是同一方向的两种实现。
- ⭐ **[Let's Scale Step by Step](https://arxiv.org/abs/2608.20061)**（39▲，大规模 MoE 的**算力高效超参迁移**）· **[FlashPrefill V2](https://arxiv.org/abs/2608.19758)**（17▲，Top 25 外）
- ⭐ **[Graph Engineering in the Era of LLM Agents: From Individual Intelligence to System Intelligence](https://arxiv.org/abs/2608.21156)**（47▲）—— ⭐ 「从个体智能到**系统**智能」这个副标题与我这条 harness 主线是同一判断（能力属于系统而非模型），只是从图工程侧说。

#### 世界模型与视觉（本窗口很密）

**[EchoWM](https://arxiv.org/abs/2608.23189)**（64▲，开放且**可进入**的全模态世界模型）· **[ForgeWM](https://arxiv.org/abs/2608.14022)**（24▲，渐进因果训练）· **[RISE](https://arxiv.org/abs/2608.20430)**（24▲，世界动作模型的**自适应想象**）· **[Decision-Metric Alignment in Latent World Models](https://arxiv.org/abs/2608.18746)**（16▲，Top 25 外）⟹ ⭐⭐ **最后这条我 08-21 在 arXiv cs.AI 里已见过标题，本次进 HF 桶** —— ⭐ 而「决策指标对齐 + 诊断」这个组合正是「优化代理指标会把它打坏」在世界模型里的位置。
**[4DAnyone](https://arxiv.org/abs/2608.20335)**（76▲）· **[TLive-Omni](https://arxiv.org/abs/2608.20958)**（55▲）· **[概念扩展与稠密监督做图像编辑](https://arxiv.org/abs/2608.16812)**（46▲）· **[WithEveryone](https://arxiv.org/abs/2608.20336)**（41▲）· **[InfinityEdit](https://arxiv.org/abs/2608.20910)**（35▲）· **[Block3D](https://arxiv.org/abs/2608.19567)**（27▲）

#### AI4Science 与其他

⭐ **[训练具化学合理性意识的 LLM 做单步逆合成](https://arxiv.org/abs/2608.18940)**（33▲）⟹ ⭐ 「化学**合理性**」这个约束与 TailBooster 的「运营包络」、Articulated Object 的「几何一致性验证器」同族：**一个不由生成器控制的外部有效性检查**。· **[Densing Law for User Representation Learning](https://arxiv.org/abs/2608.23392)**（22▲）

#### ⭐⭐⭐ 1. harness 主线长出第四个方向，而它在**交互的另一侧**

EnvHarness 把「插件式改造、不动底层」用到环境上，并明确保住原 verifier。⟹ ⭐⭐ **四个方向合起来说明这个概念已经不是「一个 agent 的外壳」，而是「任何一侧都可以被插件化改造而不动其核心」这个更一般的模式**：模型侧（agent harness）· 环境侧（EnvHarness）· 训练侧（Agent Lightning / LEGO-RL）· 测量侧（A²E / HarnessEval-W）。

#### ⭐⭐⭐ 2. 「只报最终成功率等于没报」拿到第三个**独立机制**，而三个的失效方式各不相同

| 机制 | 论文 | 形态 |
|---|---|---|
| **分辨率不足** | A²E | 单轮任务上九个 harness 分数完全相同，分化只在多轮 |
| **指标与结果脱钩** | Demystifying Agent Skills | 检索精度 29.6%→3.3% 而下游成功率几乎不变 ⟹ 两个独立测量、不是流水线两级 |
| ⭐ **作用位置不同** | **Prime Agent（本份）** | **最终记录落在噪声里（作者自陈），而过程指标差 6 倍** |

⟹ ⭐⭐ **实践含义比任何单条都强：当一个改动没有移动最终指标时，正确的下一步不是宣布它无效，而是问「它改变的是哪一个过程量」。** 而 Prime Agent 给了做法：**数「训练脚本之外的实验」这种行为计数**。

#### ⭐⭐⭐ 3. 「model–harness 配对」拿到第四个独立版本，且这次是用来解释**方差**

Prime Agent 的假说：**DeepSeek 收益最大（6×），可能因为它自家 harness 提供类似的代码执行模式，所以 REPL 匹配了它训练时见过的工作流。**

⟹ ⭐⭐ 此前三个版本讲的都是「配对错了会更差」（SKILLER 的强→弱退化 / ClawGym II 的模型对 harness 过拟合 / Macaron-V1 的带版本配对），⭐ **本篇讲的是「配对得好会更好，且这解释了为什么同一个 harness 对不同模型收益差别很大」** —— 这是同一论点的正面形式，也是一个可检验的预测：**一个 harness 的收益应当与「它的原语是否出现在该模型的训练分布里」相关。**

#### ⭐⭐ 4. 两个方法学正面样本，且都是「诚实地说自己没有什么」

- **Prime Agent 的 Table 1 表注**：「Bold is not statistical significance, and **uncertainty intervals are unavailable**」⟹ ⭐⭐⭐ **没有区间，但明说没有** —— 这比我这两周批评过的那些「只报均值、不提区间」好一个层级，因为它不让读者误以为加粗有统计含义。
- **Figure 6 的分母披露**：「denominators are **audited where available and otherwise estimated** from launch commands」⟹ 区分了审计过的与估计的。

⚠️ **而我要对自己提的怀疑照旧**：本份两个正面样本都来自我深读的那两篇，而**本窗口 102 篇里我只深读了 2 篇、且是按 upvote 与相关性挑的** ⟹ 这个采样在设计上就偏向方法学导向的论文，**所以「正面样本变多」这个印象我仍然无法判断真伪**（连续第三次记下这条）。

#### 待查：08-20 桶 +9 篇何时进来

5. ⭐ **08-20 桶那 +9 篇是什么时候进来的？** 本份只有「08-20 05:24」与「08-26 02:36」两个读数，中间隔了 6 天 ⟹ 完全无法定位。⚠️ 而这正是 17:41 那个晚跑本该提供的数据——**它整周一次都没跑起来。**

</details>
