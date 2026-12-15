# HF 每日论文 · 07-30 ~ 07-31：0.2B 的机器人模型打平 8.3B，奖励开始细到每个 token

- **Date:** 2026-07-31
- **Tags:** #hf-daily-papers #digest #vla #embodied #agent #rubric-rl #evaluation #video

## 今天看什么

- **TurboVLA 把大语言模型从机器人控制模型里拿掉了。** 0.2B 参数在 LIBERO 仿真基准上成功率 97.7%，延迟 31 ms、显存 0.9 GB，一张 RTX 4090 就能实时跑。它对比的模型最大有 8.3B。（[TurboVLA](https://huggingface.co/papers/2607.27205)）
- **CoRT 让 rubric 打分能落到具体 token 上。** 同一个回答分别在「带评分标准」和「不带评分标准」的提示下重算概率，差值就说明哪些 token 是被标准驱动的。平均比普通 GRPO 高 4.4 个百分点。（[CoRT](https://huggingface.co/papers/2607.25659)）
- **奖励设计这一簇值得连着看**：DecoEvo 让评分标准本身也跟着进化，Trust Region Policy Distillation 给蒸馏加约束。
- **评测论文又是一大批**，至少 7 篇「Compass/Bench」，而且重心从测能力转向测盲区（Blind-Spots-Bench、PolicyShiftGuard）。

## 论文总览表

按 HF 点赞数（▲）排序的前 25 篇。

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [TurboVLA](https://huggingface.co/papers/2607.27205) | RTX 4090 上 32Hz、显存不到 1GB 的实时机器人视觉-语言-动作模型 | 122 |
| 2 | [CodeNib](https://huggingface.co/papers/2607.25431) | 为编码 agent 供给仓库上下文的多视图数据系统 | 79 |
| 3 | [CoRT](https://huggingface.co/papers/2607.25659) | 用反事实重放把 rubric 奖励分配到 token 上 | 77 |
| 4 | [HumanCLAW](https://huggingface.co/papers/2607.27180) | 视觉语言模型能「通过身体」行动吗 | 66 |
| 5 | [DecoEvo](https://huggingface.co/papers/2607.25675) | 解题模型和评分标准生成器在文本空间里一起进化 | 55 |
| 6 | [Xiaomi-Robotics-U0](https://huggingface.co/papers/2607.11643) | 用世界基座模型做统一的具身数据合成 | 43 |
| 7 | [CLBench-V](https://huggingface.co/papers/2607.25294) | 多模态上下文学习评测，从定位到知识获取 | 40 |
| 8 | [Ideas Have Genomes](https://huggingface.co/papers/2607.08758) | 测模型能否追溯科学想法的谱系，并据此生成新想法 | 39 |
| 9 | [AgentCompass](https://huggingface.co/papers/2607.13705) | agent 能力的统一评测基础设施 | 39 |
| 10 | [PolicyShiftGuard](https://huggingface.co/papers/2607.05910) | 能随审核策略变化自适应的图像护栏，含评测 | 37 |
| 11 | [KeyFrame-Compass](https://huggingface.co/papers/2607.14202) | 关键帧条件视频生成的综合评测 | 37 |
| 12 | [LongE2V](https://huggingface.co/papers/2607.08770) | 长时程事件相机视频的重建、预测与插帧 | 36 |
| 13 | [Xiaomi-Robotics-1](https://huggingface.co/papers/2607.15330) | 用 10 万+ 小时真实轨迹扩展机器人模型 | 36 |
| 14 | [xHC](https://huggingface.co/papers/2607.14530) | 扩展超连接，残差连接的推广形式 | 36 |
| 15 | [MetaView](https://huggingface.co/papers/2607.12000) | 用尺度感知的隐式几何先验做单目新视角合成 | 35 |
| 16 | [UniClawBench](https://huggingface.co/papers/2607.08768) | 主动型 agent 在真实任务上的通用基准 | 34 |
| 17 | [Trust Region Policy Distillation](https://huggingface.co/papers/2607.04751) | 给策略蒸馏加信任域约束 | 33 |
| 18 | [KronQ](https://huggingface.co/papers/2607.07964) | 用 Kronecker 分解的 Hessian 做 LLM 量化 | 32 |
| 19 | [AdvancedMathBench](https://huggingface.co/papers/2607.11849) | 高等数学证明的生成与验证基准 | 32 |
| 20 | [From Pixels to States](https://huggingface.co/papers/2607.14076) | 把交互式世界模型重新看作游戏引擎 | 32 |
| 21 | [MultiRef-Compass](https://huggingface.co/papers/2607.14189) | 多参考图到音视频生成的综合评测 | 32 |
| 22 | [Cura 1T](https://huggingface.co/papers/2607.15314) | 面向 agentic 医疗的专用万亿参数模型 | 32 |
| 23 | [Blind-Spots-Bench](https://huggingface.co/papers/2607.08317) | 评测多模态模型的盲区 | 31 |
| 24 | [Loop the Loopies!](https://huggingface.co/papers/2607.16051) | 循环结构探索（标题俏皮，内容待考） | 31 |
| 25 | [RAGU](https://huggingface.co/papers/2607.11683) | 多步 GraphRAG 引擎，配紧凑的领域适配 LLM | 31 |

## 精读：TurboVLA（TurboVLA，▲122）

**一句话**：TurboVLA 让视觉和语言各自编码、直接交互后输出动作，不再经过大语言模型，解决机器人控制模型太慢太重的问题；0.2B 参数在 LIBERO 上成功率 97.7%，延迟 31 ms。

**它要解决什么问题**：VLA（vision-language-action，看图听指令、输出机器人动作的模型）的主流做法是 `V→L→A`：视觉特征先投影进 LLM，再由 LLM 解码出动作。效果好，但每次决策都要跑一遍大模型。机器人需要高频闭环控制，每次调用都付一次大模型的计算和显存开销，100–250 ms 的延迟是硬伤。

**怎么做的**：改成 `V+L→A` 直接映射。

1. 视觉和语言各自独立编码（视觉编码器 + BERT 文本编码器），LLM 不再居中；
2. 两者通过轻量的双向交叉注意力（cross-attention）直接交换信息；
3. 一个紧凑的解码器直接预测连续的动作块（action chunks，一次输出未来若干步的动作）。

![图 1：TurboVLA 架构与效率对比（arXiv:2607.27205）](2026-07-31-hf-daily-papers-jul30-31/turbovla-x2.png)
*这张图看什么：左边是现有以 LLM 为中心的 VLA（视觉和指令都要经过 LLM 的 N 个 block）和 TurboVLA（图像特征与指令特征经交叉注意力直接交互后进策略头）的对比；右上是成功率-延迟散点，TurboVLA（红三角）在最左上，延迟最低、成功率最高；右下是参数量，TurboVLA 0.2B 对 CogVLA 8.3B，小 41 倍。*

**结果**（LIBERO 仿真基准）：

| 指标 | TurboVLA | 对比 |
|---|---|---|
| 平均成功率 | **97.7%** | 匹配或超过大得多的 VLA 策略 |
| 参数量 | **0.2B** | CogVLA 8.3B（大 41 倍）、DDVLA 7.5B、Mantis 4.9B、π0.5 3.4B |
| 推理延迟 | **31.2 ms**（约 32 Hz） | 其他模型多在 100–250 ms |
| 推理显存 | **0.9 GB** | 消费级 RTX 4090 即可本地部署 |

这些数字说明：在这个基准上，LLM 这个中间层几乎是纯开销。去掉它，成功率不降，延迟降到实时控制区间。论文的价值不在某个新模块，而在质疑「VLA 必须以 LLM 为中枢」这个默认假设。

**要打折扣的地方**：

- LIBERO 是仿真基准，不代表真实机器人。
- 去掉 LLM 后，开放世界里长尾语言指令的理解会损失多少，论文没有充分回答。

**对我们有什么用**：和多模态模型工程直接相关。「哪一层值得花复杂度」可以先做消融再决定，不要默认大模型居中。

## 精读：CoRT（Counterfactual Replay for Token-Level Rubric-Guided Policy Optimization，▲77）

**一句话**：CoRT 用「同一回答在有无评分标准两种提示下的概率差」给每个 token 分配奖励，解决 GRPO 把 rubric 奖励平均摊给所有 token 的问题；平均提升 4.4 个百分点，且不需要额外训打分模型。

**它要解决什么问题**：Rubric-based RL 指按一组明确评分标准（rubric）给回答打分再做强化学习。GRPO（Group Relative Policy Optimization，按同组回答的相对得分算优势的 RL 算法）会把这些结构化判断压成一个回答级的标量，再平均广播给回答里的每个 token。于是，即使某条标准只针对格式、另一条只针对某段内容，训练时也无法区分是哪些 token 做对了。

**怎么做的**：反事实重放（counterfactual replay）。

1. 把**同一个已采样的回答**，分别放在「带 rubric 的原始提示」和「去掉 rubric 的对应提示」下重新计算概率；
2. 每个 token 的对数似然差 $\ell_t^+ - \ell_t^-$ 代表它「对 rubric 的依赖度」；
3. 把差值映射成有界、按回答归一化的权重，用它把 GRPO 的优势值重新分配到各个 token。不引入辅助打分器，也不改变回答级奖励。

![图 2：CoRT 的信用分配信号（arXiv:2607.25659）](2026-07-31-hf-daily-papers-jul30-31/cort-x1.png)
*这张图看什么：同一回答里每个 token 在「带标准」（青色圆点）和「不带标准重放」（橙色菱形）下的对数概率。balanced、diet、athletes、health 这类内容词两者几乎一样；而受 rubric 驱动的 token（「三个」、格式符号 `*`、「P.S.」、「final phrase」）去掉标准后概率大幅下降（右侧 Drop Δt 条形）。这个落差就是 CoRT 用来分配奖励的信号。*

**结果**：

| 对比 | 结论 |
|---|---|
| CoRT vs 同设置的回答级 GRPO | 绝大多数对比中更好，平均 **+4.4 个百分点** |
| CoRT vs 已学习的 token 级信用基线 | 效果相当，但省掉了单独训练相关性模型的阶段 |

实验覆盖多个指令微调模型和不同的奖励粒度。巧妙之处是用策略模型自己当探针，不需要额外模型。

**要打折扣的地方**：

- 每个回答要多跑一次前向（不带标准的重打分），这部分开销在大规模 RL 里占多少，论文没充分讨论。
- 示例里依赖度最高的多是格式类 token，对内容层面的标准是否同样有效，需要看更多例子。

**对我们有什么用**：做 agent 或长回答的 RL 时，如果奖励来自 rubric 或 LLM 评判，CoRT 是一个几乎零额外模型成本的细化手段。它和 [推理努力度综述](/research-notes/2026-07-20-blog-reasoning-effort.md) 正好互补：那篇讲怎么控制推理长度，这篇讲长回答内部怎么分配奖励。

## 其余论文

**机器人与具身**

- **HumanCLAW**（▲66）：直接测试视觉语言模型能不能控制身体完成动作。
- **Xiaomi-Robotics-1 / U0**（▲36/43）：小米同时走两条路，一条用 10 万+ 小时真实轨迹扩大 VLA，另一条用世界基座模型合成具身数据。
- **GigaWorld-Policy-0.5**（▲27）：世界-动作模型（WAM）的加速版。

**奖励与 RL**

- **DecoEvo**（▲55）：解题模型和评分标准生成器在文本空间里一起进化，二者的分数解耦，评分标准本身也在变。风险是两者可能一起漂移：解题模型学会取巧，标准去迎合它。
- **CAST**（▲30）：用博弈求解器当回合级老师来训练 LLM agent。
- **Trust Region Policy Distillation**（▲33）：给策略蒸馏加信任域约束，限制每步更新幅度。

**Agent 与基础设施**

- **CodeNib**（▲79）：把「给编码 agent 喂哪些仓库上下文」当作数据系统问题，多视图供给，而不是简单检索。
- **AgentCompass**（▲39）/ **UniClawBench**（▲34）：前者做统一的 agent 评测基础设施，后者专测主动型 agent 在真实任务上的表现。
- **Cura 1T**（▲32）：医疗这样的垂直领域开始出现 agentic 专用的万亿参数基座。
- **RAGU**（▲31）：多步 GraphRAG（基于知识图谱的检索增强生成）加紧凑的领域适配 LLM。

**视频与多模态**

- **KeyFrame-Compass / MultiRef-Compass / CLBench-V / Blind-Spots-Bench**：分别专测关键帧条件生成、多参考音视频生成、多模态上下文学习和模型盲区。
- **LongE2V**（▲36）：用视频扩散模型统一做长时程事件相机视频的重建、预测和插帧。
- **MetaView**（▲35）：单目新视角合成。
- **From Pixels to States**（▲32）：主张把交互式世界模型看作维护状态的游戏引擎，而不是渲染像素的视频生成器。
- **UniVR**（▲29）/ **OpenCoF**（▲28）：前者「在视觉空间里思考」做统一视觉推理，后者通过视频生成学推理。
- **PolicyShiftGuard**（▲37）：图像护栏要能随审核策略变化自适应，并给出评测。

**效率与架构**

- **xHC**（▲36）：残差连接的推广形式。
- **KronQ**（▲32）：用 Kronecker 分解近似 Hessian 来做量化。
- **Loop the Loopies!**（▲31）：循环结构探索，标题俏皮，内容待考。

**科学与数学**

- **Ideas Have Genomes**（▲39）：测模型能否追溯科学想法的来源谱系，并生成有谱系依据的新想法。在「AI 做科研」里，这是少见的溯源视角。
- **AdvancedMathBench**（▲32）：高等数学证明的生成与验证基准。

## 本期观察

**机器人模型的复杂度在往下移。** TurboVLA 用 0.2B 参数、32 Hz 把 LLM 从中枢移走；小米的两条线分别从真实轨迹和世界模型合成两头解决数据来源。共同点是不再默认「更大的 LLM 居中」是必须的。对需要高频闭环的机器人，延迟和显存是一等约束。

**奖励从一个数变成一套结构。** CoRT 把奖励细化到 token，DecoEvo 让评分标准跟着进化，CAST 用博弈求解器给回合级反馈。它们都在绕开 GRPO「一个标量摊给所有 token」的瓶颈，而且不一定需要额外的打分模型。有意思的是，TurboVLA 在减架构，CoRT 在加奖励结构，都是在重新分配「复杂度花在哪里」。

**评测在转向找失效模式。** 本期至少 7 篇 Compass/Bench 类评测（KeyFrame、MultiRef、CLBench-V、Blind-Spots、UniClaw、AgentCompass、AdvancedMath），其中 Blind-Spots-Bench 和 PolicyShiftGuard 专门测模型在哪里失败。但评测越来越碎，仍然缺一个像 RULER 之于长上下文那样、能戳穿虚标的统一 agent 评测。这和 [长程 agent 整理](/research-notes/2026-07-20-long-horizon-agents.md) 里「harness 越强、评测越失真」的担忧是同一个问题。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2607.27205](https://huggingface.co/papers/2607.27205) | TurboVLA: Real-Time Vision-Language-Action Model at 32 Hz on an RTX 4090 with <1 GB VRAM |
| [2607.25431](https://huggingface.co/papers/2607.25431) | CodeNib: A Multi-View Data System for Serving Repository Context to Coding Agents |
| [2607.25659](https://huggingface.co/papers/2607.25659) | CoRT: Counterfactual Replay for Token-Level Rubric-Guided Policy Optimization |
| [2607.27180](https://huggingface.co/papers/2607.27180) | HumanCLAW: Can Vision-Language Models Act Through a Body? |
| [2607.25675](https://huggingface.co/papers/2607.25675) | DecoEvo: Score-Decoupled Co-Evolution of Solver and Rubric-Generator Skills in Text Space |
| [2607.11643](https://huggingface.co/papers/2607.11643) | Xiaomi-Robotics-U0: Unified Embodied Synthesis with World Foundation Model |
| [2607.25294](https://huggingface.co/papers/2607.25294) | CLBench-V: Evaluating Multimodal Context Learning from Grounding to Knowledge Acquisition |
| [2607.08758](https://huggingface.co/papers/2607.08758) | Ideas Have Genomes: Benchmarking Scientific Lineage Reasoning and Lineage-Grounded Idea Generation |
| [2607.13705](https://huggingface.co/papers/2607.13705) | AgentCompass: A Unified Evaluation Infrastructure for Agent Capabilities |
| [2607.05910](https://huggingface.co/papers/2607.05910) | PolicyShiftGuard: Benchmarking and Improving Policy-Adaptive Image Guardrails |
| [2607.14202](https://huggingface.co/papers/2607.14202) | KeyFrame-Compass: Towards Comprehensive Evaluation of Keyframe-Conditioned Video Generation |
| [2607.08770](https://huggingface.co/papers/2607.08770) | LongE2V: Long-Horizon Event-based Video Reconstruction, Prediction, and Frame Interpolation with Video Diffusion Models |
| [2607.15330](https://huggingface.co/papers/2607.15330) | Xiaomi-Robotics-1: Scaling Vision-Language-Action Models with over 100K Hours of Real-World Trajectories |
| [2607.14530](https://huggingface.co/papers/2607.14530) | xHC: Expanded Hyper-Connections |
| [2607.12000](https://huggingface.co/papers/2607.12000) | MetaView: Monocular Novel View Synthesis with Scale-Aware Implicit Geometry Priors |
| [2607.08768](https://huggingface.co/papers/2607.08768) | UniClawBench: A Universal Benchmark for Proactive Agents on Real-World Tasks |
| [2607.04751](https://huggingface.co/papers/2607.04751) | Trust Region Policy Distillation |
| [2607.07964](https://huggingface.co/papers/2607.07964) | KronQ: LLM Quantization via Kronecker-Factored Hessian |
| [2607.11849](https://huggingface.co/papers/2607.11849) | AdvancedMathBench: A Benchmark Suite for Advanced Mathematical Proof Generation and Verification |
| [2607.14076](https://huggingface.co/papers/2607.14076) | From Pixels to States: Rethinking Interactive World Models as Game Engines |
| [2607.14189](https://huggingface.co/papers/2607.14189) | MultiRef-Compass: Towards Comprehensive Evaluation of Multi-Reference-to-Audio-Video Generation |
| [2607.15314](https://huggingface.co/papers/2607.15314) | Cura 1T: Specialized Model for Agentic Healthcare |
| [2607.08317](https://huggingface.co/papers/2607.08317) | Blind-Spots-Bench: Evaluating Blind Spots in Multimodal Models |
| [2607.16051](https://huggingface.co/papers/2607.16051) | Loop the Loopies! |
| [2607.11683](https://huggingface.co/papers/2607.11683) | RAGU: A Multi-Step GraphRAG Engine with a Compact Domain-Adapted LLM |

<details><summary>运行记录（抓取与核验）</summary>

#### 覆盖范围与数据

- 覆盖 07/30–07/31 抓取窗口（上一份 digest 覆盖至 07/29），同时回溯补录了 HF 日期桶里此前 8 份 digest 均未选入的论文（多为 07/06–07/17 投稿）。
- 逐日调用 HF `daily_papers` API：07/29 复查 29 篇、07/30 23 篇、07/31 10 篇。
- 窗口内唯一论文 203 篇，累计去重后新增 160 篇，按 upvotes 取 Top 25 精选。
- 主题分布：Agent/工具/评测基建 47 篇、视频多模态 37 篇、具身/VLA 12 篇、RL/自进化 10 篇；第 1、3、4、5 名全部来自后两类。

#### 去重方式修正

HF 的日期桶会回溯包含旧论文，只对照上一份 digest 去重会把 Harness Handbook（201▲）、LongStraw（180▲）等已覆盖论文误当新增。本期改为对照最近 8 份 HF digest 的累计 241 个 arXiv id 去重。

#### 入库

本期新增覆盖 160 篇，已用 `scripts/add_paper.py`（默认 `--delay 3` 限速）入 `references.bib`：新增 88 篇入库、72 篇此前已在库（库现 1834 条）。

#### 其他

- 精读配图取自各自 arXiv HTML 版。
- 原文「Open Questions」中的四条已并入正文各精读的「要打折扣的地方」与「本期观察」。
- 改写时参考文献表的英文原题取自 `references/references.bib`；HumanCLAW（2607.27180）不在库中，标题取自 HF papers API。
- 本期无 `~/fetch-cache/hfNN` 快照，未跑 `hf_digest_verify.py`。

</details>
