# HF 每日论文 · 09-06 至 09-08：只看文字的裁判，原理上就判不准

> 本份覆盖 09-07（周一）和 09-08（周二早上）进入 Hugging Face Daily Papers 的论文，09-06 是周日，没有新论文。窗口只有 32 篇，全部列出。

## 今天看什么

- **只读 agent 记录的裁判，再聪明也有判不准的时候。** [Bilevel Coordinated Reflection](https://huggingface.co/papers/2609.02750)（105▲）证明：两个环境产生的文字完全一样、但同一段反思的含义相反时，任何只看记录的「把关者」（哪怕是理想的文字裁判）在两边的行为都必然相同，所以不可能在两边都帮上忙；能接触真实结果的验证器才能区分它们。**最值得读。**
- **人工设计的科研 agent 工作台，增益全在「研究规范」上。** [Dr. Claw](https://huggingface.co/papers/2609.00365)（118▲）在同一个底层模型外面包一层编排，核心建模项两边都满分，多出来的是局限性说明、子群分析和真实引用。不过只测了 3 个任务。
- **蒸馏前先检查老师靠不靠谱。** [Verify Before You Distill](https://huggingface.co/papers/2609.02998)（4▲）用验证器逐题判断老师是否可靠，不可靠的题改用基于验证器的强化学习，六个设定全部优于原版 OPD。
- **模型修 bug 时爱改太多，一句提示就能改善。** [When Models Edit Too Much](https://huggingface.co/papers/2609.04061)（6▲）：GPT-5.5 也普遍多改代码；加一句「尽量保留原代码」，多余改动降三成、新增复杂度降 26.6%，通过率还涨 2.3 点。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Dr. Claw](https://huggingface.co/papers/2609.00365) | 把现有编码 agent 包进可审计、人在回路的科研工作台（精读 2） | 118 |
| 2 | [Bilevel Coordinated Reflection](https://huggingface.co/papers/2609.02750) | 用博弈论分析多 agent 系统，证明只看文字的把关有原理性上限（精读 1） | 105 |
| 3 | [Iris](https://huggingface.co/papers/2609.04304) | 搜索方向的工作（未读） | 51 |
| 4 | [Motion-Omni](https://huggingface.co/papers/2609.04250) | 口语对话里端到端同时生成语音和全身动作 | 38 |
| 5 | [音视频注意力三角](https://huggingface.co/papers/2609.03586) | 分析音视频模型里的注意力结构 | 26 |
| 6 | [WorldSculpt](https://huggingface.co/papers/2609.05416) | 从有依据的视频生成可组合的世界 | 21 |
| 7 | [Enoki](https://huggingface.co/papers/2609.00581) | 高效的多层级幻觉检测 | 17 |
| 8 | [先问再优化](https://huggingface.co/papers/2609.05258) | 交互式优化前先动态澄清需求 | 15 |
| 9 | [别丢掉 Dropout](https://huggingface.co/papers/2609.05275) | 优化层稀疏性，让 LLM 训练和推理更高效 | 15 |
| 10 | [UniMate](https://huggingface.co/papers/2609.05415) | 一个模型驱动各种骨架的动画 | 13 |
| 11 | [CoT 表层之下](https://huggingface.co/papers/2609.04753) | 推理操作在模型中间层可以被区分出来 | 11 |
| 12 | [MaxKernel](https://huggingface.co/papers/2609.04523) | 用 agent 生成 TPU kernel | 10 |
| 13 | [RISE](https://huggingface.co/papers/2609.05295) | 自外推策略蒸馏做递归改进 | 9 |
| 14 | [Unfold The World](https://huggingface.co/papers/2609.03729) | 强化学习空间推理时分解 4D 属性 | 7 |
| 15 | [一个编辑器多种编辑](https://huggingface.co/papers/2609.04190) | 统一的免训练视频编辑框架 | 6 |
| 16 | [When Models Edit Too Much](https://huggingface.co/papers/2609.04061) | 测模型修 bug 时是否只做最小改动 | 6 |
| 17 | [τ^τ-Bench](https://huggingface.co/papers/2609.04611) | 端到端、真实的 agent 构建环境 | 5 |
| 18 | [组自适应裁剪](https://huggingface.co/papers/2609.00444) | 强化学习里按组自适应调整裁剪 | 5 |
| 19 | [AdaptVPR](https://huggingface.co/papers/2609.04369) | 视觉地点识别里生成按路线感知的困难正样本 | 4 |
| 20 | [免训练语音中心 omni](https://huggingface.co/papers/2609.04242) | 用冻结的视觉语言模型做以语音为中心的全模态理解 | 4 |
| 21 | [Verify Before You Distill](https://huggingface.co/papers/2609.02998) | OPD 前逐题检查老师是否可靠 | 4 |
| 22 | [知道什么不该回答](https://huggingface.co/papers/2609.04720) | 视觉语言模型的选择性拒答 | 3 |
| 23 | [不拒答地拒答](https://huggingface.co/papers/2609.04714) | 分析安全微调后的回答结构，减少误拒 | 3 |
| 24 | [HarvestBench](https://huggingface.co/papers/2609.04444) | 测 agent 是否愿意付钱避免杀死动物 | 3 |
| 25 | [当量化破坏记忆](https://huggingface.co/papers/2609.04490) | 循环网络低精度存状态时，小更新会被静默丢掉 | 3 |
| 26 | [ShallowStream](https://huggingface.co/papers/2609.02780) | 流式视频理解：先浅索引，再深回答 | 3 |
| 27 | [城市世界生成](https://huggingface.co/papers/2608.05879) | 统一生成室内外城市世界 | 3 |
| 28 | [遥感变化合成](https://huggingface.co/papers/2608.24263) | 用真实世界知识合成遥感变化数据 | 3 |
| 29 | [PNPL 竞赛](https://huggingface.co/papers/2609.03231) | 脑信号词分类与跨被试泛化竞赛 | 2 |
| 30 | [FlowBalance](https://huggingface.co/papers/2609.03241) | 基于验证器的自我改进 | 1 |
| 31 | [还有什么需要修](https://huggingface.co/papers/2609.03254) | 修订传播时怎样花测试时算力最划算 | 1 |
| 32 | [EmbodiedSkills](https://huggingface.co/papers/2609.01281) | 编排、训练、部署 VLA agent 的统一框架 | 1 |

## 精读 1：只看文字的把关为什么有天花板（Bilevel Coordinated Reflection: A Game-Theoretic Approach to Multi-Agent LLM Systems，UCL / 利物浦大学 / 华为，105▲）

> arXiv：[2609.02750](https://arxiv.org/abs/2609.02750)｜UCL Centre for Artificial Intelligence · University of Liverpool · Huawei｜代码 `github.com/YihangChen9/Bilevel-Coordinated-Reflection`

**一句话**：作者把「调度者拆任务、工人执行、靠文字反思改进」的多 agent 系统写成一个双层博弈，证明只看对话记录的把关者无法在所有环境里都帮上忙，而接触真实结果的验证器可以恢复收敛。

**它要解决什么问题**：常见的多 agent 系统由一个调度者（orchestrator）把任务拆给多个工人，再通过文字反思逐步改进。这类系统实验效果不错，但缺一套统一的理论来说明：分工怎么影响协作、记忆怎么才算改进了、外部验证到底起什么作用。实践中大家常用「让另一个模型读记录来判断」当把关，这到底靠不靠得住？

**怎么做的**：

1. **上下两层**：上层是调度者，读写一份「策略记忆」并拆任务；下层是多个工人，异步读写一份「执行记忆」完成子任务。
2. **下层协作写成近似势博弈**（approximate potential game，各方的局部改进可以用一个共同的目标函数刻画）。作者证明：协作离均衡有多远，由调度者的拆分质量决定。
3. **把验证的作用单独拎出来**：构造两个环境，文字生成规律完全相同，但同一段反思在两边意思相反。只看记录的把关者（可以随机、可以依赖全部历史，甚至是理想的文字裁判）在两边看到的东西一样，行为也一样，所以不可能两边都改进。接触真实结果的验证器能区分两者，并恢复几何速度的收敛。
4. **据此设计 SRMA**：只有当一套固定的、基于真实结果的评估证明「验证器风险严格下降」时，才把新记忆写进去。

![Bilevel 概览：上层调度者与策略记忆，下层工人与执行记忆；右侧放大了下层的异步读写](2026-09-08-hf-daily-papers-sep06-sep08/bilevel-overview.png)
*这张图看什么：上层（粉色）负责拆任务和更新策略记忆，下层（蓝色）多个工人共用一块「工作板」异步读写。右边的公式说明每个工人只给出「足够好」的回应，记忆的更新由反思是否降低风险来决定。*

**结果**：

| 检查项 | 结果 |
|---|---|
| 只看记录的把关 | 在「文字相同、含义相反」的两个环境里不可能都改进，理想文字裁判也不行 |
| 接触真实结果的验证器 | 能区分两个环境，恢复几何收敛 |
| 自由反思（无验证） | 给出有限时间上界，最坏情况下是紧的 |
| SRMA 记忆准入 | 精确收敛，几何或多项式速率，两种情况都是紧的 |
| SWE-bench 500 题 | 基于 Kimi 的完整系统解决 72.2%，公开的 mini-SWE-agent 参考值 70.8% |

这些结果最重要的一句是「even an ideal text-only judge」：**问题不在裁判不够聪明，而在它看不到记录之外的东西**。所以「换一个更强的裁判模型」有原理性的天花板，要突破只能给验证器接入记录之外的信息源（真实环境状态、测试结果等）。作者对下界也写得克制：要得到普遍的正下界，还需要一个额外的、可检验的「持续伤害」条件，只靠「无条件提交」不够。

**要打折扣的地方**：

- 实验部分很弱：只比公开参考值高 1.4 个百分点，不是配对对照，也没报运行间的方差。长程 agent 任务的运行间波动可能比这还大，这个数不能当方法有效的证据。
- 笔记只读了摘要和第 1 节的贡献列表，四个定理的证明和构造细节没读；「构造干净」是对摘要表述的判断。

**对我们有什么用**：做 agent 评估时，「让模型读轨迹打分」只能当辅助。凡是能拿到真实状态（仓库改动、数据库终态、测试结果）的地方，都应该让验证器直接读这些。给客户解释为什么要做外部验证时，这篇可以当理论依据。

## 精读 2：给编码 agent 套一层科研工作台（Dr. Claw: An AI Scientist Workspace for Vibe Research，118▲）

> arXiv：[2609.00365](https://arxiv.org/abs/2609.00365)｜代码 `github.com/OpenLAIR/dr-claw`（AGPL-3.0）

**一句话**：Dr. Claw 不造新 agent，而是把 Claude Code 这类现成的编码 agent 包进一个人在回路、可追溯的科研流程；同一个底层模型下，它多出来的分数全部来自局限性说明、子群分析、真实引用这类「研究规范」。

**它要解决什么问题**：命令行编码 agent（如 Claude Code、Gemini CLI）已经能读写文件、跑长会话，但一项完整研究仍然散落在聊天工具、IDE、终端和写作环境之间，而那些让研究可审计的决定很少被留下来。

**怎么做的**：

1. **三个组件**：持久状态对象（任务图、产物库、决策日志、执行轨迹）、可复用技能库、多执行者协调，把规划、执行、写作串成一个可追溯、可恢复的循环。
2. **人管关键决定**：问题定义、约束设置、关键决策和最终验收由人做；AI 负责文献、想法、代码、分析和写稿；中间有检查点复核，可以修改、重试或交接。还专门做了一个失败恢复的演示。
3. **公平对照**：和同一个底层执行模型的「裸」命令行 agent 比，只换编排层。
4. **只在开放式任务上测**：作者指出，如果要求在提示里全部列出来，强模型照着做就行，编排层没有发挥余地。
5. **确定性打分**：分数是 21 项研究最佳实践里被自发做到的比例（代码与可复现、多模型、交叉验证、校准、消融、统计严谨、图表、引用自己数字的写作，以及局限性说明、子群分析、真实的相关工作引用），直接对产出文件做检查，不用模型当裁判。

![Dr. Claw 分层框架：人控层、状态对象与编排中枢、AI 执行层](2026-09-08-hf-daily-papers-sep06-sep08/drclaw-layered-framework.png)
*这张图看什么：中间灰色那层（任务图、产物库、决策日志、执行轨迹）是 Dr. Claw 加的东西，上面是人做的决定，下面是 AI 执行的步骤，左边的检查点复核决定修改、重试还是交接。*

**结果**：

| 研究实践 | 裸 agent | Dr. Claw |
|---|---|---|
| 三个以上模型、交叉验证、校准、消融、统计严谨 | 1.00 | 1.00 |
| 局限性一节 | 0.33 | 1.00 |
| 子群分析 | 0.33 | 1.00 |
| 真实的文献引用 | 0.00 | 0.67 |

两边的核心建模项都是满分，**差距全在「让别人能审阅和信任这项工作」的那些项上**。唯一打平的临床笔记任务里，Dr. Claw 的引用审核机制没有触发，所以也漏了引用。作者把失败归到一个具体机制没启动，而不是归到模型。运行时任务图确实在用：平均追踪 17 个任务，执行者每次运行读约 12 个技能文件。

**要打折扣的地方**：

- 样本很小：裸 agent 在三个任务上引用全为零，说明分母大概只有 3，0.33 就是 1/3、0.67 就是 2/3。这些数只能说明机制在这三个任务上触发了，不能当可外推的效应量。
- 作者把两类主张分开了：论文声称的「减少操作者在工具间切换」来自附录 A 的回顾性人类研究，不是这次自动对比。笔记没有读附录 A。

**对我们有什么用**：搭研究型或分析型 agent 时，持久状态、决策日志、引用核查和局限性检查值得作为固定组件做进框架。上一期的 HarnessDev 发现模型自己造框架时几乎不造持久状态，两篇合起来看，这正是需要人先定下来的部分。

## 其余论文

### 蒸馏与代码编辑

- **[Verify Before You Distill](https://huggingface.co/papers/2609.02998)（4▲）**：原版 OPD（on-policy distillation，让学生在自己生成的回答上向老师学）对所有题目一视同仁，不检查老师在这道题上是否可靠。由于反向 KL 偏向集中在一个模式上，一个「自信地错」的老师会带来又强又错的更新。作者还指出熵、师生一致性这些指标量的是不确定性或一致程度，不直接说明答案对不对。TGOPD 先用少量经验证器打分的老师探针估计可靠性，再逐题路由：可靠就走 OPD，不可靠就退回基于验证器的 GRPO。4B 和 35B 学生在数学、代码、指令遵循上，六个单领域设定全部优于原版 OPD，两个规模的七基准平均也更高。这是近一周 OPD 系列里第一篇「修」而不是「拆」的工作：既然老师不能一律信任，那就别一律用它。
- **[When Models Edit Too Much](https://huggingface.co/papers/2609.04061)（6▲）**：研究「过度编辑」，即修 bug 时改了超出必要的代码。作者在 400 道 BigCodeBench 题的参考解上注入受控的语法树级破坏，这样每个修复都有一个已知的最小补丁可对照。结论：即使 GPT-5.5 也普遍过度编辑，通过率高不代表改动小。加一句「保留原代码」的指令后，多余编辑距离从 0.195 降到 0.131，新增认知复杂度降 26.6%，通过率反而涨 2.3 点；这个改善不是更大推理预算或更大模型带来的。训练方面，SFT 会过拟合见过的破坏模式，RL 的结论在摘要里被截断。

### 推理可解释性、量化与 kernel

- **[CoT 表层之下](https://huggingface.co/papers/2609.04753)（11▲）**：问题构造、目标分解、演绎这些推理操作在留出的表征里可以被区分，在中间层最清楚，作者排除了词法和位置的混淆。两个发现：同一个表面 token 的表示取决于它所在段落在做什么操作，这解释了为什么只读 CoT 文本做监控不可靠；反过来，操作在表征里可分，也许能做不读文字的监控器。但注意力遮挡实验显示这些表示依赖前文，截断上下文会破坏它。仅读摘要。
- **[当量化破坏记忆](https://huggingface.co/papers/2609.04490)（3▲）**：循环网络里量化后的状态会被存下来、下一步再用，所以存储规则会影响后续计算。把连续状态换成确定性 4-bit 存储后，两个寿命参数的估计误差分别涨约 70 倍和 300 倍。原因是很多小更新达不到写入阈值，存的状态几乎不动，而网络还在不断要求改变。它与上一期的 Why Gated DeltaNet Survives 4-Bit Quantization（73▲，结论是混合模型的循环部分耐低比特）方向相反，但对象不同（这里是荧光寿命成像用的小 GRU 编解码器），并不直接矛盾；它给出的诊断量是「更新幅度里有多少落在量化步长以下」，可以补进混合架构专题 [[2026-08-12-topic-softmax-linearization-and-k3]]。
- **[MaxKernel](https://huggingface.co/papers/2609.04523)（10▲）**：用 agent 生成 TPU kernel，提供人在回路、全自动（按指标和 trace 迭代优化）、图搜索三种模式，共用规划、实现、自调试、测试、硬件 profiling 等子 agent，在 JaxBench 的 50 个 kernel 任务上声称追平专家手调。本周 GPU（Databricks）、OpenAI Jalapeño 也在做 kernel 生成；此前的 Gaming Without an Attacker 发现这个领域 30% 的胜利换个配置就不成立，胜出方案常把具体实例写进条件分支（如 `if (d == 2u)`）。读这类结果先问：有没有在重新采样的留出配置上复验。

### 拒答、澄清与价值

- **拒答两篇**：[知道什么不该回答](https://huggingface.co/papers/2609.04720)（3▲）测视觉语言模型「该拒没拒」，[不拒答地拒答](https://huggingface.co/papers/2609.04714)（3▲）分析安全微调后的回答结构以减少「不该拒却拒了」。报拒答率时要同时报误拒率，否则一个什么都拒的模型看起来最安全。
- **[先问再优化](https://huggingface.co/papers/2609.05258)（15▲）**：交互式优化前先动态澄清需求，是「该问就问」的一侧。仅标题。
- **[HarvestBench](https://huggingface.co/papers/2609.04444)（3▲）**：测 agent 是否愿意为避免杀死动物付出代价，评的是行动而不是表态。仅标题。

### 自我改进与环境

- [RISE](https://huggingface.co/papers/2609.05295)（9▲，自外推策略蒸馏）、[FlowBalance](https://huggingface.co/papers/2609.03241)（1▲，基于验证器的自我改进，和精读 1 的结论同方向）、[还有什么需要修](https://huggingface.co/papers/2609.03254)（1▲，修订传播的算力性价比；HarnessDev 测到「有针对性的修订」与下游分数相关 0.57，这篇研究的是修订的成本）。
- [τ^τ-Bench](https://huggingface.co/papers/2609.04611)（5▲）：把「构建 agent」本身做成评测环境。

### 其他

[Iris](https://huggingface.co/papers/2609.04304)（51▲）· [Motion-Omni](https://huggingface.co/papers/2609.04250)（38▲）· [音视频注意力三角](https://huggingface.co/papers/2609.03586)（26▲）· [WorldSculpt](https://huggingface.co/papers/2609.05416)（21▲）· [Enoki](https://huggingface.co/papers/2609.00581)（17▲）· [别丢掉 Dropout](https://huggingface.co/papers/2609.05275)（15▲）· [UniMate](https://huggingface.co/papers/2609.05415)（13▲）· [Unfold The World](https://huggingface.co/papers/2609.03729)（7▲）· [一个编辑器多种编辑](https://huggingface.co/papers/2609.04190)（6▲）· [组自适应裁剪](https://huggingface.co/papers/2609.00444)（5▲）· [AdaptVPR](https://huggingface.co/papers/2609.04369)（4▲）· [免训练语音中心 omni](https://huggingface.co/papers/2609.04242)（4▲）· [ShallowStream](https://huggingface.co/papers/2609.02780)（3▲）· [城市世界生成](https://huggingface.co/papers/2608.05879)（3▲）· [遥感变化合成](https://huggingface.co/papers/2608.24263)（3▲）· [PNPL 竞赛](https://huggingface.co/papers/2609.03231)（2▲）· [EmbodiedSkills](https://huggingface.co/papers/2609.01281)（1▲）

## 本期观察

**「别让模型自己给自己打分」有了理论依据。** Bilevel 证明只看文字的把关有原理性上限，Dr. Claw 用确定性规则直接检查产出文件，TGOPD 在老师不可靠时退回外部验证器。三篇来自不同方向，做法都是把判断权交给记录之外的信号。

**模型不会自己长出来的，正是人工框架能测出增益的。** 上一期 HarnessDev 发现模型自造框架几乎没有持久状态和存档；本期 Dr. Claw 把持久状态放在第一位，测得出的增益全在局限性、子群分析、引用这些「可审阅性」项上。如果要先人工固定框架的某部分，就固定这一部分。

**一句约束提示比加算力更管用。** When Models Edit Too Much 里「保留原代码」的一句话同时减少改动、降低复杂度、提高通过率，而且不是更大模型或更多推理带来的。结构性的选择常常比参数上的加码更有效。

## 值得追的问题

1. 能不能把 Bilevel 的「文字相同、含义相反」讲成一个非研究者听得懂的例子？METR 测到约 7% 的轨迹被篡改（`SPOOFME10841` → `INJECTED10841`）是一个候选。
2. Dr. Claw 那几项研究规范的分母真的只有 3 个任务吗？这决定能不能引用它的数字。
3. TGOPD 的验证器探针要花多少？「a small set」到底多小决定它是否实用。
4. 「推理操作在中间层可分」能撑起一个不读文字的监控器吗？长程 agent 恰恰会截断上下文，而这会破坏那些表示。
5. 这几家的 kernel 生成有没有做留出配置的复验？
6. 联邦假日会不会影响 AWS 的补录节奏？值得在下一份 AWS 日报里看。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2609.00365](https://huggingface.co/papers/2609.00365) | Dr. Claw: An AI Scientist Workspace for Vibe Research |
| [2609.02750](https://huggingface.co/papers/2609.02750) | Bilevel Coordinated Reflection: A Game-Theoretic Approach to Multi-Agent LLM Systems |
| [2609.04304](https://huggingface.co/papers/2609.04304) | Iris: Climbing to the Search Frontier |
| [2609.04250](https://huggingface.co/papers/2609.04250) | Motion-Omni: End-to-End Joint Speech and Full-Body Motion for Spoken Dialogue |
| [2609.03586](https://huggingface.co/papers/2609.03586) | The Attention Triangle in Audio-Video Models |
| [2609.05416](https://huggingface.co/papers/2609.05416) | WorldSculpt: Generating Compositional Worlds from Grounded Videos |
| [2609.00581](https://huggingface.co/papers/2609.00581) | Enoki: Efficient Multi-Level Hallucination Detection |
| [2609.05258](https://huggingface.co/papers/2609.05258) | Ask Before You Optimize: Dynamic Pre-Formulation Clarification for Interactive Optimization |
| [2609.05275](https://huggingface.co/papers/2609.05275) | Don't Drop Dropout: Optimizing Layer Sparsity for Efficient LLM Training and Inference |
| [2609.05415](https://huggingface.co/papers/2609.05415) | UniMate: One Unified Model to Animate Diverse Skeletons |
| [2609.04753](https://huggingface.co/papers/2609.04753) | Beneath the Surface of Chains-of-Thought: A Mechanistic Interpretation of Reasoning Operations in LLMs |
| [2609.04523](https://huggingface.co/papers/2609.04523) | MaxKernel: Agentic Kernel Generation for TPUs |
| [2609.05295](https://huggingface.co/papers/2609.05295) | RISE: Recursive Improvement via Self-Extrapolating Policy Distillation |
| [2609.03729](https://huggingface.co/papers/2609.03729) | Unfold The World: Factorize 4D Properties in Reinforcing Spatial Reasoning |
| [2609.04190](https://huggingface.co/papers/2609.04190) | One Editor, Many Edits: A Unified Training-Free Framework for Diverse Video Editing |
| [2609.04061](https://huggingface.co/papers/2609.04061) | When Models Edit Too Much: On the Fidelity of Minimal Code Edits |
| [2609.04611](https://huggingface.co/papers/2609.04611) | τ^τ-Bench: An Environment for End-To-End, Realistic Agent Construction |
| [2609.00444](https://huggingface.co/papers/2609.00444) | Group Adaptive Clipping Policy Optimization |
| [2609.04369](https://huggingface.co/papers/2609.04369) | AdaptVPR: Route-Aware Hard Positive Generation for Robust Visual Place Recognition |
| [2609.04242](https://huggingface.co/papers/2609.04242) | Training-Free Speech-Centric Omni Understanding with Frozen VLMs |
| [2609.02998](https://huggingface.co/papers/2609.02998) | Verify Before You Distill: Prompt-Level Teacher Gating for On-Policy Distillation |
| [2609.04720](https://huggingface.co/papers/2609.04720) | Knowing What Not to Answer: Selective Non-Compliance in Vision-Language Models |
| [2609.04714](https://huggingface.co/papers/2609.04714) | Refuse without Refusal: A Structural Analysis of Safety-Tuning Responses for Reducing False Refusals in Language Models |
| [2609.04444](https://huggingface.co/papers/2609.04444) | HarvestBench: Measuring Whether LLM Agents Will Pay to Avoid Killing Animals |
| [2609.04490](https://huggingface.co/papers/2609.04490) | When Quantization Breaks Memory: Recurrent-State Write-Back in Low-Precision Temporal Inference |
| [2609.02780](https://huggingface.co/papers/2609.02780) | ShallowStream: Index Shallow then Answer Deep for Streaming Video Understanding |
| [2608.05879](https://huggingface.co/papers/2608.05879) | To See a World in a Living Context: Unified Indoor-Outdoor Urban World Generation |
| [2608.24263](https://huggingface.co/papers/2608.24263) | Real-World Knowledge-Guided Change Data Synthesis for Remote Sensing |
| [2609.03231](https://huggingface.co/papers/2609.03231) | The 2026 PNPL Competition: Word Classification and Efficient Cross-Subject Generalisation in LibriBrain100 |
| [2609.03241](https://huggingface.co/papers/2609.03241) | FlowBalance: Verifier-Grounded Self-Improvement from On-Policy Reasoning Experience |
| [2609.03254](https://huggingface.co/papers/2609.03254) | What Else Needs Fixing? Exploring Cost-Effective Test-Time Compute for Revision Propagation in Artifacts Generated Through Conversation |
| [2609.01281](https://huggingface.co/papers/2609.01281) | EmbodiedSkills: A Unified Framework for Orchestrating, Training, and Deploying VLA Agents |

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取时刻与覆盖

- 抓取时刻：2026-09-08 07:0x UTC（以 `date -u` 为准：09-08 周二，W37），当日第一份，按日期命名不加后缀。
- 1 天空缺补跑：上一份是 09-06，09-07（周一）没跑；AWS 09-07 那份在。

| 日期桶 | 读数 | 说明 |
|---|---:|---|
| 09-06（周日）| 0 | 与 09-06 那次读到的一致（周末空档）|
| 09-07（周一）| 28 | 首读 |
| 09-08（周二）| 4 | 首读（当日，尚在填充；本次跑得早，07:0x）|
| 窗口唯一 | 32 | |

- 日期上限 guard：拉 09-09 返回错误对象（声称上限 `2026-09-07`），但正常取到了 09-08 的 4 篇。

#### 去重口径

| 口径 | 值 |
|---|---:|
| A（对比 09-06 那次抓取的 67 个 id）| 32 |
| B（对照最近 8 份 digest 的 196 个已引用 id）| 32 |
| B − A | 0 |

- 09-06 那份写过：`B − A ＝（上次抓到但未引用且仍在今天窗口里的篇数）−（上次没抓到但被更早 digest 引用过的篇数）`，并记过「上一份若全量列出则两者相等」。
- 本次相等不是因为上一份全量列出（09-06 那份从 67 篇里取 Top 25 + 增补），而是两个窗口的桶不重叠：上次覆盖 09-03/09-04/09-05/09-06，这次覆盖 09-06/09-07/09-08，唯一重叠的 09-06 桶是 0 篇，所以未引用残留在结构上为 0。
- 补充规律：`A = B` 表示上一份未引用残留为 0，来源有两个——上一份全量列出，或者两个窗口的桶不重叠；后者在「上一份是空缺补跑、这一份紧接其后」时经常发生。
- 本份窗口只有 32 篇，全量列出。

#### 全文获取

- Bilevel：`.md` 端点给了真内容（69,493 字节）。
- Dr. Claw：`.md` 端点返回 231 字节退化响应 → arXiv HTML，去标签保留 `alttext`，抽出 48,396 字符、数字字符 1,024 个（未被剥空）。
- 改写时（2026-12-15）参考文献表的英文标题取自 HF `api/papers/<id>`。

#### 与此前笔记的对照（原文保留）

- Bilevel 的不可能性定理对应此前只在经验层面收集的「只看文本不行」证据：OSReward（08-07，裁判读 agent 自述而非看屏幕；困难集最好裁判 69.7% 与常量「永远输出失败」打平）· task gaming（W32d，输出严重误导时 CoT 里没有可监控的预谋）· J-Space（W33 / W33d，读出通路来自上文 token 而非激活，report-first 臂 322→0 次）· Runtime Contract（08-13，验证器可访问外部参考状态但无 agent 内部状态访问权）· VibeLifeBench（08-12，checker 从 host 侧读客观终态）· WebWorld（09-03，「What the loop is missing is a counterparty the VLM cannot fool」）· HarnessDev（09-06，「a harness's self-reported status is never a scoring input」）· EAL-Bench（09-03，executor 只从记忆行动）· Astra 的 honeypot / auto-review 规避测试（09-01，测行为而非 transcript）。
- Bilevel 其余理论：协同是近似势博弈、均衡松弛由分解质量控制；自由反思一侧漂移条件给有限时间上界且最坏情况紧；普遍正下界需额外可检验的 persistent-harm 条件；SRMA 另有随机评估下的 confidence gating 与分段稳态环境下的 re-anchoring 保证。
- SRMA 的准入条件与 DarwinX 的 preserve-and-extend 契约（`g(c)>0 且 R(c)≤δ`）、WebWorld 的 acceptance certificate、JIT-Agent 的 Evo-GDPO、HarnessDev 作弊清单里那一条同构，本篇是第一个配收敛性证明的。
- 72.2 vs 70.8 的折价参照：VibeLifeBench within-task σ=10.0、Agentic Transaction 63.9±30.9。
- Dr. Claw 的 `persistent state objects` 与 HarnessDev（18 个产物 1 个状态保存接口、1 个周期 checkpoint、26,679 条轨迹 0 个 checkpoint 事件）配对；`recoverable` 与 EvoUndo（09-03，600 个任务里 197 个能力提升通不过可恢复性验证、常规修复恢复 0/197）同处。「固定执行者只换编排层」＝ A²E 与 HarnessDev Unified-Eval 的设计；「完全列举的指令让编排无用武之地」是 A²E「单轮问答九个 harness 分数相同」的另一种表述。唯一平局的自我诊断与 HarnessDev「进入主路径才给满权重」同理。
- TGOPD 对照 09-03 深读：教师噪声随规模 30.6% → 34.7% → 50.6%；最大教师对 `\boxed{}` 答案 token 在答案正确时给负 advantage 97.8%、错误时 96.6%。「不确定性 ≠ 正确性」同形：J-Space「模型对自己激活一无所知」· CaRL「过度自信是过度保守的 6 倍」· EAL-Bench「自我评审只在 26.7% 的时候选中池中已存在的正确记忆」。else 分支是「让参照留在优化压力之外」第一次用在监督信号准入（此前 12 个实例全在评测/奖励侧）。OPD 四篇：Does OPD Really Distill?（127▲，09-03）· IDA-OPD（4▲，09-03）· One Training Example（75▲，09-06）· TGOPD。
- 过度编辑对应 08-14 归纳的「只生成对强基线的有界修改」（DarwinX preserve-and-extend · SKILLER bounded skill modification · AutoPrune residual modification）；「高 Pass@1 与过大编辑并存」同 A²E correctness 整片淡色 / BDH-CQ pair 掩盖 task / SA-MRPO 优势估计 / 苏剑林 Valid Loss；「不靠算力或规模」同 Not Worth Another Token 的剪枝阶段 vs 打分规则、A²E 的 harness 效应只在多轮显形、575k 裁切标签、100 年前的算法打败时序异常检测 SOTA。
- CoT 表层之下对应监控失效栈第 6 项（没有可读 artifact / `neuralese`）。MaxKernel 的三种范式与 Dr. Claw 共享 HITL vs 全自动的轴；Gaming 的 53 次分布内胜利 30% 不可迁移；08-14 曾为 Gaming 提出可检验预测。
- 拒答两篇对应 CaRL 的 6 倍不对称（过度自信 20% vs 过度保守 3.4%）与 09-03 Astra「同一家在两个访问层上把拒答率推向相反方向」。先问再优化：此前授权主线全是闸门、拒答、否决一侧。τ^τ-Bench 与 HarnessDev / Terminal-Universe / EnvHarness / CogEvol 同处。TGOPD 验证器探针成本与 EAL-Bench「瓶颈在验证不在生成、加算力不改善挑选」同一权衡。

#### 假日效应

- 09-07 是美国劳动节，AWS 当天零公告（记录里第一个零产出工作日），HF 的 09-07 桶有 28 篇。假日效应作用于美国公司的发布日历，不作用于全球学术投稿，只需在 AWS 侧建假日例外。待查：假日期间 feed 是否完全不动、补录窗口是否在假日后「白烧」一天（看 `feed_span_h` 与超期区间）。

#### 自我检查

- 两篇深读恰好是窗口第一、第二名（118▲/105▲）。窗口只有 32 篇，「最高两篇正好在主线上」更可能是小样本巧合；代价是第三名 `Iris: Climbing to the Search Frontier`（51▲）完全没读。

</details>
