# HF 每日论文 · 4 月 13–14 日：「统一」多模态模型其实没统一，以及 Transformer 为什么总盯着第一个 token

- **Date:** 2026-04-14
- **Tags:** #hf-daily-papers #digest #multimodal #agents #attention #rl

> 本期覆盖 4 月 13–14 日 Hugging Face Daily Papers，共 26 篇新论文。

## 今天看什么

- **号称「统一」的多模态模型，内部其实是两套各走各的。** [Pseudo-Unification](https://huggingface.co/papers/2604.10949)（港科大）用信息熵探测 10 个统一多模态模型，发现看图和读字的信息流从编码到输出都没融合。**最值得读。**
- **一篇讲清「注意力汇聚」的综述。** [Attention Sink Survey](https://huggingface.co/papers/2604.10098) 整理了 180 多篇论文：模型会把大量注意力倒在句首这类没信息的 token 上，这件事和长上下文、量化、幻觉都有关。
- **Agent 工具链在快速补齐。** 本期 6 篇讲 agent 的训练、评测、调试：[ClawGUI](https://huggingface.co/papers/2604.11784) 给手机 GUI agent 做了训练到部署的全套框架；[CocoaBench](https://huggingface.co/papers/2604.11201) 要求一个任务里同时用视觉、搜索、写代码，最好的系统也只成功 45.1%。
- **分布式后训练有新的后门风险。** [Backdoor Attacks on Decentralised Post-Training](https://huggingface.co/papers/2604.02372)：只控制流水线中间一段，就把模型对齐度从 80% 打到 6%。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Pseudo-Unification](https://huggingface.co/papers/2604.10949) | 统一多模态模型的视觉和语言信息流其实是分开的 | 30 |
| 2 | [Attention Sink Survey](https://huggingface.co/papers/2604.10098) | 注意力汇聚现象综述，180+ 篇论文 | 30 |
| 3 | [SATO](https://huggingface.co/papers/2604.09132) | 用三角条带当 token 自回归生成美术级网格 | 27 |
| 4 | [OmniShow](https://huggingface.co/papers/2604.11804) | 文字、参考图、音频、姿态共同驱动人-物交互视频 | 23 |
| 5 | [Multi-User LLM Agents](https://huggingface.co/papers/2604.08567) | 一个 agent 同时服务多个用户时的指令、隐私、协调问题 | 18 |
| 6 | [ClawGUI](https://huggingface.co/papers/2604.11784) | GUI agent 的训练、评测、部署全栈开源框架 | 18 |
| 7 | [ECHO](https://huggingface.co/papers/2604.09450) | 扩散模型一步生成胸片报告，提速 8 倍 | 17 |
| 8 | [CocoaBench](https://huggingface.co/papers/2604.11201) | 考「统一数字 agent」的长程综合任务基准 | 16 |
| 9 | [CodeTracer](https://huggingface.co/papers/2604.11641) | 给代码 agent 建追踪树，定位故障起点 | 14 |
| 10 | [AgentSwing](https://huggingface.co/papers/2603.27490) | 长程 web agent 的自适应并行上下文管理 | 13 |
| 11 | [Backdoor Attacks on Decentralised Post-Training](https://huggingface.co/papers/2604.02372) | 流水线并行后训练里的后门攻击 | 10 |
| 12 | Introspective Diffusion Language Models | 扩散语言模型的内省一致性 | 9 |
| 13 | Tracing the Roots: Data Lineage in Post-Training LLMs | 用多 agent 框架追踪后训练数据的来源 | 9 |
| 14 | [VisionFoundry](https://huggingface.co/papers/2604.09531) | 用合成图教 VLM 视觉感知 | 7 |
| 15 | Structured Causal Video Reasoning | 视频因果推理，多目标强化学习 | 7 |
| 16 | [Prompt Relay](https://huggingface.co/papers/2604.10030) | 推理时控制多事件视频的先后顺序 | 6 |
| 17 | ScheMatiQ: Interactive Schema Discovery | 自动从文本里发现 schema 建结构化库 | 6 |
| 18 | Envisioning the Future, One Step at a Time | 自动驾驶轨迹预测，自回归扩散 | 6 |
| 19 | [Credit Assignment in RL for LLMs](https://huggingface.co/papers/2604.09459) | 综述 LLM 强化学习里的信用分配 | 5 |
| 20 | [Audio Flamingo Next](https://huggingface.co/papers/2604.10905) | 新一代语音/声音/音乐统一理解模型 | 4 |
| 21 | [General365](https://huggingface.co/papers/2604.11778) | 365 种 K-12 难度任务考通用推理 | 4 |
| 22 | [LLMs Generate Harmful Content via Unified Mechanism](https://huggingface.co/papers/2604.09544) | 有害内容生成有一个独立的统一内部机制 | 4 |
| 23 | p1: Better Prompt Optimization with Fewer Prompts | 筛掉一部分用户提示，系统提示词优化更好 | 4 |
| 24 | [Physics Olympiad via RL](https://huggingface.co/papers/2604.11805) | 在物理模拟器上做 RL，零样本迁移到物理竞赛题 | 3 |
| 25 | [MedSSR](https://huggingface.co/papers/2604.11547) | 知识增强的半监督 RL 做医学推理 | 3 |
| 26 | [Low-rank RLVR Acceleration](https://huggingface.co/papers/2604.11446) | 外推 LoRA 参数轨迹，加速 RLVR 训练 | 2 |

---

## 精读 1：「伪统一」——统一多模态模型并没有真的统一（Pseudo-Unification，港科大 MMLab，30▲）

**一句话**：Songlin Yang、Xianghao Kong、Anyi Rao 等人用信息熵探测 10 个统一多模态模型，发现它们只是共享参数，看图和读字的信息流在编码和生成两端都分道扬镳。

**它要解决什么问题**：统一多模态模型（UMM）指一个模型既能看懂图文、又能生成图片。这类模型的实际表现常常不如分开训练的专家模型。参数都共享了，为什么效果还差？作者想从模型内部找原因。

**怎么做的**：

1. 设计一个信息论探测框架，逐层测量模型内部表示的熵（可理解为「信息有多分散、多不确定」）。
2. 对 10 个代表性 UMM 分别看两件事：输入是图还是文字时，熵怎么随层数变化（编码端）；输出是文字还是图片时，熵是什么状态（解码端）。

![图 1：伪统一概念图](2026-04-14-hf-daily-papers-apr13-14/fig1-pseudo-unification.png)
*这张图看什么：同一个模型里，视觉和语言两路信息看似走同一套参数，实际流向并不重合。*

![图 2：探测框架与编码端熵轨迹](2026-04-14-hf-daily-papers-apr13-14/fig2-pseudo-unification-framework.png)
*这张图看什么：语言输入的熵逐层下降（被逐步压缩），视觉输入走的是另一条轨迹，两条线没有汇合。*

**结果**：两种「分歧」。

| 位置 | 现象 | 含义 |
|---|---|---|
| 编码端 | 模态不对称编码 | 语言逐层压缩、熵递减；视觉路径不同，两者没融合 |
| 解码端 | 模式分裂响应 | 生成文字是高熵的「发散创作」，生成图片是低熵的「严格还原」，两种需求对立 |

![图 3：不同 UMM 的伪统一程度对比](2026-04-14-hf-daily-papers-apr13-14/fig3-pseudo-unification-results.png)
*这张图看什么：不同模型的统一程度差别很大，靠「上下文预测」把两侧统一起来的模型更接近真正统一。*

作者的结论：只靠共享参数不够，用「上下文预测」统一两侧的模型才更接近真统一，这类模型即使参数更少，基于推理的文生图也更强。

**要打折扣的地方**：

- 熵只是一个间接指标，「熵轨迹不同」和「效果差」之间是相关，原笔记没有记录因果验证。
- 原笔记没有给出各模型的具体数值，只有定性结论。

**对我们有什么用**：多模态方向。评估一个「统一」模型时，不要只看架构图，可以看内部表示是否真的融合。

---

## 精读 2：注意力汇聚综述——为什么 Transformer 总盯着没用的 token（Attention Sink in Transformers: A Survey，清华 / 港大 / 美团 LongCat，30▲）

**一句话**：Zunhai Su、Hengyuan Zhang、Wei Wu 等人把 180 多篇论文按「怎么利用、为什么出现、怎么消除」三个阶段整理，讲清楚注意力汇聚是什么、在各种架构里长什么样、为什么重要。

**它要解决什么问题**：注意力汇聚（attention sink）是指模型把大量注意力分给少数没信息的 token，比如句首 token、[CLS]、[BOS]。在 LLaMA-2 里，第一个 token 在 98% 的注意力头中都拿到最高注意力。这个现象影响长上下文、量化、幻觉，但相关研究分散。

**怎么做的**：按时间把研究分成三个阶段。

![图 4：综述概览](2026-04-14-hf-daily-papers-apr13-14/fig5-attention-sink-overview.png)
*这张图看什么：研究从「把它当工具用」到「解释它为何出现」再到「设法去掉它」，三条线逐年展开。*

![图 5：三个研究阶段](2026-04-14-hf-daily-papers-apr13-14/fig6-attention-sink-phases.png)
*这张图看什么：每个阶段的代表方法和核心问题。*

| 阶段 | 时间 | 核心问题 | 代表方法 |
|------|------|---------|---------|
| 利用 | 2023 起 | 怎么利用 | StreamingLLM（长文本只保留汇聚 token 和最近窗口）、H2O（按累积注意力挑 token）、Register Tokens |
| 解释 | 2024 起 | 为什么出现 | Softmax 必须和为 1；汇聚 token 的值向量接近零，相当于「空操作」；异常激活电路 |
| 缓解 | 2025 起 | 能否消除 | 门控注意力、改 Softmax（Softpick）、可学习注意力偏置 |

**最被接受的解释**：Softmax 要求注意力加起来等于 1。即使没有相关的 key，注意力也必须分出去。模型就学会把多余的注意力倒进一个「垃圾桶」token，同时让它的值向量接近零，不影响输出。

**结果：在不同架构里的表现**

| 架构 | 汇聚位置 | 特点 |
|------|----------|------|
| BERT 类 | [CLS]、[SEP] | 固定在特殊 token |
| LLaMA、GPT 类 | 第一个 token | 越深越严重，训练收敛时形成 |
| MoE | 少数「超级专家」 | 极少专家集中处理汇聚 token |
| 多模态 LLM | 文本侧 [BOS] + 视觉背景 patch | 两处汇聚 |
| ViT | 低信息背景 patch | 不限于开头 |
| Diffusion Transformer | 持久上下文锚点 | 长程生成的稳定锚 |

为什么重要：KV Cache 压缩靠它做长上下文；汇聚 token 的异常激活会放大量化误差；多模态里它干扰语义注意力、引发幻觉；它还能被用来做后门攻击或异常检测。

**要打折扣的地方**：

- 综述本身不提供新实验。
- 「能否完全消除而不伤性能」仍是开放问题。

**对我们有什么用**：LLM 工程实践。做长上下文推理、KV cache 压缩或量化时，汇聚 token 是必须特殊处理的对象。

---

## 其余论文

**Agent 训练、评测与调试**

- **ClawGUI**：GUI agent 全栈框架，包括 RL 训练（ClawGUI-RL，首个开源 GUI agent RL 基础设施，支持并行虚拟环境和真实设备）、跨 6 个基准的标准化评测（ClawGUI-Eval）、Android / HarmonyOS / iOS 部署（ClawGUI-Agent）。ClawGUI-2B 在 MobileWorld GUI-Only 上成功率 17.1%，比同规模基线高 6%。

![图 6：ClawGUI 训练-评测-部署框架](2026-04-14-hf-daily-papers-apr13-14/fig8-clawgui.png)
*这张图看什么：训练、评测、部署三个模块共用同一套环境接口。*

- **CocoaBench**：第一个考「统一数字 agent」的基准，一个任务里要组合视觉、搜索和编程。最好系统成功率只有 45.1%，短板在推理规划、工具使用和视觉定位。

![图 7：CocoaBench 任务示例](2026-04-14-hf-daily-papers-apr13-14/fig9-cocoabench.png)
*这张图看什么：单个任务需要 agent 在多种能力间切换。*

- **CodeTracer**：代码 agent 并行调用工具、多阶段运行时，状态变化和错误传播很难看清。它用层级追踪树重建完整状态历史，找到故障从哪开始、波及到哪。

![图 8：CodeTracer 追踪架构](2026-04-14-hf-daily-papers-apr13-14/fig10-codetracer.png)
*这张图看什么：agent 的每一步被记成树上的节点，出错时可沿树回溯到源头。*

- **AgentSwing**：长程 web agent 的上下文管理，通过分支和前瞻路由在多个上下文之间高效切换。
- **Multi-User LLM Agents**：首个系统研究「一个 agent 服务多个用户」的工作，在指令遵循、隐私保护和用户协调上都有明显差距。
- **Credit Assignment in RL for LLMs**：综述 LLM 强化学习的信用分配（把最终奖励分摊给每一步），区分推理场景和 agent 场景。

**多模态与视频**

- **Audio Flamingo Next**：新一代音频语言模型，统一理解语音、声音、音乐，支持更长音频和时序推理。
- **TorchUMM**（[2604.10784](https://arxiv.org/abs/2604.10784)）：统一多模态模型代码库，支持评测、分析和后训练。
- **OmniShow**：人-物交互视频生成，同时接受文本、参考图、音频、姿态条件；用统一的按通道注入条件，并用门控局部上下文注意力做音画同步。

![图 9：OmniShow 多条件融合](2026-04-14-hf-daily-papers-apr13-14/fig7-omnishow.png)
*这张图看什么：多种条件被拼到同一组通道里送入生成模型。*

- **SATO**：用三角条带（triangle strips）给网格排 token 顺序，自回归生成时保住边的走向和语义布局。
- **Prompt Relay**：推理时对 cross-attention 加惩罚，让多事件视频按指定顺序发生。
- **VisionFoundry**：用任务感知的合成数据训练 VLM 视觉感知，MMVP 提升 7%，CV-Bench-3D 提升 10%。

**RL 与推理**

- **Physics Olympiad via RL**：用物理模拟器生成合成数据做 RL，零样本迁移到真实物理基准。
- **MedSSR**：知识增强的半监督 RL 提升医学推理，罕见病任务上表现突出。
- **Low-rank RLVR Acceleration**：对 LoRA 训练中秩 1 的参数轨迹做非线性外推，加速 RLVR（用可验证奖励的强化学习）。

**基准与安全**

- **General365**：365 种 K-12 难度任务，结论是模型领域内强，但通用推理仍然有限。
- **Backdoor Attacks on Decentralised Post-Training**：首次在流水线并行场景实现后门攻击，只控制中间阶段就把对齐度从 80% 降到 6%。
- **LLMs Generate Harmful Content via Unified Mechanism**：通过权重剪枝发现，生成有害内容的内部机制独立于正常能力，而且是统一的。

## 本期观察

**Agent 正在从「能跑」走向「能工程化」。** 26 篇里有 6 篇直接做 agent 基础设施：ClawGUI 管训练到部署，CodeTracer 管调试，CocoaBench 管评测。它们各自独立，还没有一个统一平台。

**「统一」不等于「融合」。** Pseudo-Unification 说明参数共享不代表信息流一致，真统一可能需要新的架构设计。

**社区越来越关心模型内部。** Attention Sink 综述和「有害内容有统一机制」这两篇都在拆模型内部。这类理解是提升推理效率、安全性和减少幻觉的前提。

**值得继续跟的问题**：Pseudo-Unification 的诊断能否指导下一代 UMM 设计？注意力汇聚能否完全去掉而不伤性能？代码 agent 越来越复杂后，CodeTracer 这类追踪工具会不会成为标配？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2604.10949](https://arxiv.org/abs/2604.10949) | Pseudo-Unification: Entropy Probing Reveals Divergent Information Patterns in Unified Multimodal Models |
| [2604.10098](https://arxiv.org/abs/2604.10098) | Attention Sink in Transformers: A Survey on Utilization, Interpretation, and Mitigation |
| [2604.11804](https://arxiv.org/abs/2604.11804) | OmniShow: Unifying Multimodal Conditions for Human-Object Interaction Video Generation |
| [2604.11784](https://arxiv.org/abs/2604.11784) | ClawGUI: A Unified Framework for Training, Evaluating, and Deploying GUI Agents |
| [2604.11201](https://arxiv.org/abs/2604.11201) | CocoaBench: Evaluating Unified Digital Agents in the Wild |
| [2604.11641](https://arxiv.org/abs/2604.11641) | CodeTracer: Towards Traceable Agent States |
| [2604.09132](https://arxiv.org/abs/2604.09132) | Strips as Tokens: Artist Mesh Generation with Native UV Segmentation |
| [2604.08567](https://arxiv.org/abs/2604.08567) | Multi-User Large Language Model Agents |
| [2604.09450](https://arxiv.org/abs/2604.09450) | ECHO: Efficient Chest X-ray Report Generation with One-step Block Diffusion |
| [2603.27490](https://arxiv.org/abs/2603.27490) | AgentSwing: Adaptive Parallel Context Management Routing for Long-Horizon Web Agents |

<details><summary>运行记录（抓取与核验）</summary>

- 覆盖 04-13 ~ 04-14，去重后 26 篇新论文；精读 Pseudo-Unification 与 Attention Sink Survey。
- 早期格式，无 `~/fetch-cache` 快照，未跑 `hf_digest_verify.py`。
- 改写时：总览表 ▲ 取自原表 Upvotes 列；原表中无 arXiv id 的 6 篇（#12、13、15、17、18、23）未加链接；参考文献英文标题取自 `references/references.bib`，只列原文 References 里的 10 篇。
- 原文趋势段曾写「这与 Harness 工程的趋势完全一致」，改写时略去对其他笔记的引用。

</details>
