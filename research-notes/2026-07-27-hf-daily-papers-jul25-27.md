# HF 每日论文 · 7 月 25–27 日：自我进化靠「技能库」才跑得起来

- **Date:** 2026-07-27
- **Tags:** HF-Daily-Papers, Agent, self-play, 强化学习, RL框架, 多模态, 数据工程, digest
- **覆盖范围:** 2026-07-25 ~ 07-27。周末两天没有论文，全部 14 篇来自周一 07-27，全部收录。

> 本期只有一天的论文，点赞数（▲）还在累积，最高只有 16，所以精读按技术含量而不是票数挑选。

## 今天看什么

- **让模型自己出题自己练，要有「技能」引导才有效。** [Skill Self-Play](https://hf.co/papers/2607.22529)（Qwen Applications）在 Ministral-3-8B 上，没有引导的自博弈只涨 0.1 分，用技能库引导后涨了 42.9 分。**最值得读。**
- **8,600 行代码的 agentic RL 训练框架。** NVIDIA 的 [Molt](https://hf.co/papers/2607.21653) 代码量约为 verl 的七分之一，作者称吞吐和主流 Megatron 方案统计上相当。
- **生成模型的「第四条路」。** [Three-Body Scattering](https://hf.co/papers/2607.18198) 主张不用对抗训练、不用预设加噪路径，直接从分布能量得到一步生成器的监督信号。
- **扩散模型的训练-推理偏差，方向会变。** [Spectral Prior](https://hf.co/papers/2607.22091) 发现这个偏差在不同模型、不同时间步方向不同，所以固定的修正规则没法通用。

## 论文总览（全部 14 篇）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Skill Self-Play](https://hf.co/papers/2607.22529) | 用协同进化的技能库引导自博弈，推高 LLM 能力上限 | 16 |
| 2 | [DataPrep-Bench](https://hf.co/papers/2607.20465) | 评测 LLM 当「训练数据准备者」的能力 | 14 |
| 3 | [Molt](https://hf.co/papers/2607.21653) | 精简、PyTorch 原生的 agentic RL 训练框架 | 10 |
| 4 | [Scaling Native Multimodal Pre-Training From Scratch](https://hf.co/papers/2607.22043) | 从零做原生多模态预训练的规模研究 | 9 |
| 5 | [LAMAR](https://hf.co/papers/2607.22042) | 开放的多语言对齐重排序模型 | 6 |
| 6 | [Agentic Context Management](https://hf.co/papers/2607.21503) | 把 agent 的记忆问题和成本问题当同一个问题解 | 5 |
| 7 | [Multi-Head Latent Control](https://hf.co/papers/2607.14277) | LLM agent 决策的统一接口 | 4 |
| 8 | [SceneActBench](https://hf.co/papers/2607.22393) | agent 能否对看到的 3D 场景采取行动 | 3 |
| 9 | [IDEAgent](https://hf.co/papers/2607.22375) | 用质量-多样性搜索生成研究想法 | 3 |
| 10 | [Closing the Loop](https://hf.co/papers/2607.21848) | 不训练，让自回归生成回看时保持一致 | 2 |
| 11 | [VisCo](https://hf.co/papers/2607.12756) | 让 LLM 自己当视觉 token 的编码器 | 1 |
| 12 | [Three-Body Scattering](https://hf.co/papers/2607.18198) | 用分布能量直接监督一步生成器 | 8 |
| 13 | [Spectral Prior](https://hf.co/papers/2607.22091) | 从频域诊断并自适应修正扩散模型的 exposure bias | 3 |
| 14 | [多模态说话人验证 vs 语音匿名化](https://hf.co/papers/2607.19636) | 多句语音累积后，现有匿名化可能失效 | 0 |

## 精读 1：Skill Self-Play——用技能库解开自我进化的两难（Qwen Applications，▲16）

[arXiv:2607.22529](https://arxiv.org/abs/2607.22529) · [代码](https://github.com/Qwen-Applications/skill-self-play)

**一句话**：Skill-SP 让模型以「技能」为单位自己出题、自己解题、自己维护技能库，结果在工具调用上最高涨 42.9 分，逻辑推理上最高涨 12.0 分，而且不需要更强的外部老师。

**它要解决什么问题**：自我进化（模型自己生成训练任务来提升自己）有个两难。绑定在固定环境里，答案能可靠验证，但题目领域很窄；放开让模型随便出题，领域够广，但很多题的奖励不可靠，会污染训练。作者认为 agent 技能正好在中间：每个技能在自己的场景里能被可验证地执行，而在不同技能之间切换又保住了题目多样性。

**怎么做的**：三个角色组成循环。

1. **出题者（Proposer）**：从技能库里采样一个技能，据此合成难度正好在解题者能力边缘的任务。每个任务是一对 $(x, c)$：$x$ 是解题者能看到的题面，$c$ 是隐藏的、机器可读的验证契约（单元测试或参考答案），只由环境用来打分，返回 0 到 1 之间的奖励。
2. **解题者（Solver）**：搜索候选解，扩展自己的能力边界。
3. **技能进化控制器**：根据执行反馈对技能做精炼、剪枝和归纳，让技能库持续增长又不膨胀。

训练跑 5 轮，用 GRPO（一种按组内相对表现打分的强化学习方法）优化，每题 4 次出题采样、5 次解题采样。工具调用每轮 8,000 个任务；推理领域 1,920 个任务，用确定性程序判分。成绩报 avg@8（每题 8 次的平均）。技能的精炼和归纳只靠模型自己，不用更强的老师。

![Skill Self-Play 总览（论文 Fig 3）](2026-07-27-hf-daily-papers-jul25-27/skillsp-fig3-overview.png)
*这张图看什么：技能库把出题指导交给出题者，生成的候选任务先过有效性检查，再按「是否在解题者能力边缘」排序成课程；验证失败、新样本和任务统计又反过来触发技能的精炼、剪枝和归纳。*

**结果**（工具调用，avg@8）：

| 模型 | 基线 | 无引导自博弈 | Skill-SP |
|---|---|---|---|
| Qwen3-4B-Instruct | 60.2 | 64.1（+3.9） | 66.7（+6.5） |
| Qwen3-8B | 69.4 | 71.0（+1.6） | 72.2（+2.8） |
| Ministral-3-8B | 20.7 | 20.8（+0.1） | 63.6（+42.9） |
| Ministral-3-14B | 22.2 | 59.0（+36.8） | 64.5（+42.3） |
| Granite-4.1-3B | 57.2 | 58.2（+1.0） | 62.5（+5.3） |

最关键的是 Ministral-3-8B 这一行：无引导自博弈几乎没用（+0.1），加了技能引导涨了 42.9 分，说明收益来自技能引导而不是自博弈本身。论文称这是对「初始未对齐模型的惊人翻转」。基础已经强的 Qwen3 涨幅较小。另外，无引导出题在复杂任务（如合成有效的逻辑谜题）上根本起不来，所以推理领域只评了 Skill-SP。

**要打折扣的地方**：

- 初始技能库 $S^{(0)}$ 仍要人工给种子，不是完全从零开始。
- 实验只覆盖 3B 到 14B 的模型。
- 大涨幅集中在基线只有约 20 分的 Ministral 上；基线已经较高的 Qwen3 和 Granite 只涨 3 到 7 分。
- 技能库长期运行是否会漂移或退化，论文没有回答。

**对我们有什么用**：和 agent 训练直接相关。如果要让 agent 自己生成训练任务，「按技能组织、技能内部可验证」是一个可借鉴的结构。

## 精读 2：Molt——8,600 行代码的 agentic RL 框架（NVIDIA NeMo，▲10）

[arXiv:2607.21653](https://arxiv.org/abs/2607.21653) · [代码](https://github.com/NVIDIA-NeMo/labs-molt)

**一句话**：Molt 用一个一个人能读完、AI 编程助手也能整体读完的小代码库来做 agentic RL 训练，作者称在同样的全异步设置下，吞吐和主流 Megatron 方案统计上相当。

**它要解决什么问题**：做 agentic RL 研究，真正的成本是不停改算法。改一次估计器、流水线或 rollout 方案，要在训练器、分布式后端、rollout 管道三处同步改。框架越大，这件事越慢。

**怎么做的**：

1. **agent 就是普通 Python 程序**：继承 `Env` 或 `ChatAgent` 写一个文件，返回 `Result(reward=...)` 就能训练，没有环境 DSL，也没有注册表。
2. **一个异步循环**：同时支持多模态和 MoE（混合专家）策略。vLLM 负责生成，单个 FSDP2 策略进程负责训练，两者通过 Ray 异步队列连接。
3. **正确性约束**：「永远不在不是自己生成的 token 上训练」，在 token、策略版本、模型语义三个层面保持一致。
4. **组合而非复制上游**：直接组合 vLLM 而不是 fork，上游优化「当天就能以开关形式用上」。

![Molt 系统图（论文 Fig 1）](2026-07-27-hf-daily-papers-jul25-27/molt-fig1-system.png)
*这张图看什么：左边是用纯 Python 写的用户 agent，中间是请求路由后的 vLLM 生成引擎，右边是跑在 NeMo AutoModel 上的单个 FSDP2 训练进程；它们围绕一个 Ray 异步队列工作，轨迹按原始 token 流入训练，新权重经 NCCL 直接推回生成引擎。*

**结果**（论文 Table 1，按 import 图统计 RL 相关代码）：

| 框架 | RL 代码行数 | 设计重点 |
|---|---|---|
| Molt | 约 8.6K | 可读、便于做 agentic 研究 |
| OpenRLHF | 约 7.2K | RLHF 覆盖面 |
| verl | 约 62K | 生产级广度 |
| slime | 约 25K | Megatron 吞吐 |

Molt 的代码量和 OpenRLHF 相近，是 verl 的约七分之一、slime 的约三分之一。性能上，测试配置是 Qwen3.6-35B-A3B（多模态 MoE）加 32K 长度的多轮工具调用任务，2 个节点（8 张训练 GPU + 8 张生成 GPU）。三个框架可以理解为三种取向：verl 求广，slime 求吞吐，Molt 求好改。

**要打折扣的地方**：

- 摘要和正文对性能只给了「统计上可比」的定性说法，没有绝对吞吐数字。
- 只测到 2 个节点 16 张 GPU，千卡级或万亿参数下是否仍成立未知。
- 「永不在非自己生成的 token 上训练」和部分 rollout、旧策略数据带来的效率之间怎么权衡，没有展开。

**对我们有什么用**：如果要做 agent 的 RL 实验，一个小到能让 AI 编程助手整体读完的框架，改算法的成本会低很多。这条设计目标在今天很实际。

## 其余论文

### Agent 自我进化与决策

- **IDEAgent**（▲3）：用质量-多样性搜索生成研究想法，既要好，也要彼此不同。
- **Multi-Head Latent Control**（▲4）：给 LLM agent 的决策做统一接口，名字明显借自 MLA（Multi-head Latent Attention）。

### Agent 记忆与上下文

- **Agentic Context Management**（▲5）：把记忆和成本当同一个问题处理。长程 agent 的上下文越来越长，既限制能力也推高账单，这个视角实用。

### 多模态

- **Scaling Native Multimodal Pre-Training From Scratch**（▲9）：从零开始做原生多模态预训练的规模研究，走「不要独立视觉编码器」的路线。
- **VisCo**（▲1）：让 LLM 本身充当视觉 token 的编码器，也是去掉独立视觉编码器的尝试。

### 数据工程与评测

- **DataPrep-Bench**（▲14）：评测 LLM 作为训练数据准备者的能力，说明数据管线正在交给 agent 做。
- **SceneActBench**（▲3）：测 agent 看到 3D 场景后能否真正采取行动，即从感知到行动的落差。
- **LAMAR**（▲6）：开放的多语言对齐重排序模型（reranker）。

### 生成模型

- **Three-Body Scattering for Generative Modeling**（▲8）：现有生成模型基本走三条路之一：对抗判别器（GAN）、预设的噪声到数据路径（扩散 / flow matching）、自回归分解。这篇提出第四条：证明合适的分布能量（distributional energy）能诱导出样本级的运动，从而直接给一步生成器提供回归监督。具体做法 TBSM 把 energy distance 转化为每个「投射物」的常数规模相互作用，名字来自物理中的三体散射。它质疑的是「要不要预设噪声路径」这个前提。票数低、刚发布、没有第三方复现，当作方向信号看。
- **Spectral Prior**（▲3）：扩散模型迭代采样时误差会累积，即 exposure bias（训练时看真实数据，推理时看自己的输出）。论文发现训练和推理之间有系统性的、和频率相关的差异，可理解为按频率不同的信噪比误差；而且这个偏差的方向在不同模型、不同时间步之间会变，所以固定的修正规则没法通用，这也解释了已有修正方法效果不稳定。方法上提出 Spectral Prior 做自适应修正。诊断部分比方法本身更有参考价值。
- **Closing the Loop**（▲2）：不需要训练，让自回归生成在回看已生成内容时保持一致。

### 语音与隐私

- **多模态说话人验证对语音匿名化的威胁**（▲0）：多数说话人验证系统只看一句话，但真实交互是多句累积。句子越多，声学、韵律、语言三类线索越丰富，主要针对嗓音特征的匿名化方法就可能失效。启示是：评估匿名化要考虑攻击者能累积多少上下文，单轮安全不等于多轮安全。

## 本期观察

**agentic RL 的竞争从算法延伸到框架。** Molt 主打的是框架好不好改（8.6K 行），而不是新的信用分配算法。后训练基础设施已经是明确的竞争点：GLM 有 slime，NVIDIA 有 Molt。

**自我进化需要结构化引导。** Skill-SP 用技能这个粒度同时拿到可验证性和多样性。Ministral 上 +0.1 对 +42.9 的对照说明，自博弈要起作用，引导结构是必需的。

**数据准备开始有基准了。** DataPrep-Bench 把「让 agent 准备训练数据」从工程实践变成了可以打分比较的任务。

## 值得继续追的问题

- Skill-SP 的技能库能否完全从零冷启动？长期运行会不会漂移？
- Molt 的精简设计在千卡、万亿参数规模下还成立吗？
- Agentic Context Management 的统一框架能否吸收上下文压缩类的 RL 方法（如 CompactionRL）？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2607.22529](https://hf.co/papers/2607.22529) | Skill Self-Play |
| [2607.20465](https://hf.co/papers/2607.20465) | DataPrep-Bench |
| [2607.21653](https://hf.co/papers/2607.21653) | Molt |
| [2607.22043](https://hf.co/papers/2607.22043) | Scaling Native Multimodal Pre-Training From Scratch |
| [2607.22042](https://hf.co/papers/2607.22042) | LAMAR |
| [2607.21503](https://hf.co/papers/2607.21503) | Agentic Context Management |
| [2607.14277](https://hf.co/papers/2607.14277) | Multi-Head Latent Control |
| [2607.22393](https://hf.co/papers/2607.22393) | SceneActBench |
| [2607.22375](https://hf.co/papers/2607.22375) | IDEAgent |
| [2607.21848](https://hf.co/papers/2607.21848) | Closing the Loop |
| [2607.12756](https://hf.co/papers/2607.12756) | VisCo |
| [2607.18198](https://hf.co/papers/2607.18198) | Three-Body Scattering for Generative Modeling |
| [2607.22091](https://hf.co/papers/2607.22091) | Spectral Prior for Reducing Exposure Bias in Diffusion Models |
| [2607.19636](https://hf.co/papers/2607.19636) | Multimodal Speaker Verification as a Threat to Speaker Anonymization |

以上均为 HF Daily Papers 真实链接；两篇精读的方法与数字引自各自 arXiv PDF 全文，配图从 PDF 渲染。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- HF `daily_papers` API 逐日抓取。07-25（周六）、07-26（周日）均为 0 篇，07-27（周一）首次抓取 11 篇。
- 去重：对照上一份 digest（[[2026-07-24-hf-daily-papers-jul21-24]]）的 25 个 arXiv ID，11 篇全部为新增。
- 二次抓取补录：当日稍晚 HF 该日桶从 11 篇增至 14 篇，新增 #12–#14 三篇补入总览表并写了解读；同一日期窗口不另开新文件。全期 14 篇全部收录，不做 Top 25 截取。
- 周一论文 upvotes 仍在累积（最高 16▲，上期最高 203▲），不宜与往期票数横向比较。
- 原总览表「主题」列：#1 Agent 自进化、#2 数据工程 / 评测、#3 RL 系统、#4 原生多模态预训练、#5 多语 / 检索、#6 Agent 上下文、#7 Agent 决策、#8 具身 / 评测、#9 科研 Agent、#10 生成一致性、#11 多模态、#12 生成模型理论、#13 扩散模型、#14 语音 / 隐私。

#### 原文中的交叉引用

- Molt 延续 [[2026-07-17-agentic-rl-credit-and-unified-multimodal]] 的异步 RL 主线（SAO / TRACE / TRIAGE），「从算法卷到框架」。
- Three-Body Scattering 与同周精读的 [[2026-07-24-flux-3-self-flow]]（Self-Flow）对照：后者在 flow matching 内部改加噪方式，TBSM 质疑预设噪声路径本身。
- Agentic Context Management 呼应上期 CompactionRL；Scaling Native Multimodal 与 VisCo 延续上期 Inkling / Tuna-2 的 encoder-free 路线；DataPrep-Bench 呼应 tech-blogs 周报里的 DataFlow-Harness。
- 说话人验证一篇与同周 Opus 5 系统卡里「多轮 vs 单轮评估差异」在方法论上同构。
- Molt 的「永不在自己没生成的 token 上训练」与上周 Stale-but-Stable 的陈旧策略问题相关。

#### 核验

- 本期无 `~/fetch-cache/` 快照，未跑 `hf_digest_verify.py`。

</details>
