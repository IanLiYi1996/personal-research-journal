# HF 每日论文 · 4 月 14–24 日：扩散语言模型统一看图与画图，NVIDIA 把 120B MoE 做到只激活 12B

- **Date:** 2026-04-24
- **Tags:** #daily-papers #huggingface #diffusion-LLM #MoE #video-generation #agent-training #omni-model #3D-generation #RL-for-LLM #AI-agent-systems

> 本期覆盖 4 月 14–24 日，约 300 篇论文。数量太多，只挑高影响力的按主题介绍，精读 2 篇。

## 今天看什么

- **扩散语言模型第一次在一个框架里把「看懂图」和「生成图」都做到专用模型水平。** [LLaDA2.0-Uni](https://huggingface.co/papers/2604.20796)（inclusionAI，218▲）用离散扩散而不是逐 token 自回归，解码可以并行，速度快。**最值得读。**
- **NVIDIA 开源 120B 参数、只激活 12.7B 的 MoE 模型。** [Nemotron 3 Super](https://huggingface.co/papers/2604.12374) 准确率和 GPT-OSS-120B、Qwen3.5-122B 持平，吞吐分别高 2.2 倍和 7.5 倍，权重、数据、配方全开源。
- **视频生成开始带声音。** 字节 [Seedance 2.0](https://huggingface.co/papers/2604.14148)（151▲）直接生成 4–15 秒带音频的视频，可同时参考最多 3 段视频、9 张图、3 段音频。
- **Agent 训练环境开始「自己长」。** [Agent-World](https://huggingface.co/papers/2604.18292) 从 1978 个真实环境主题自动造出 19822 个可执行工具，训练出的 8B/14B 模型在 23 个 agent 基准上超过强专有模型。
- **有人把 Claude Code 的公开源码拆了一遍。** [Dive into Claude Code](https://huggingface.co/papers/2604.14228)：核心只是一个「调模型 → 执行工具 → 再调模型」的循环，复杂度都在外围的权限、上下文压缩和扩展机制。

## 论文总览（Top 20）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Tstars-Tryon 1.0](https://huggingface.co/papers/2604.19748) | 鲁棒、逼真的虚拟试穿，支持多种服饰 | 242 |
| 2 | [LLaDA2.0-Uni](https://huggingface.co/papers/2604.20796) | 扩散 LLM 统一多模态理解与生成 | 218 |
| 3 | [AgentSPEX](https://huggingface.co/papers/2604.13346) | 形式化描述 agent 行为的规范与执行语言 | 153 |
| 4 | [Seedance 2.0](https://huggingface.co/papers/2604.14148) | 字节新一代音视频联合生成 | 151 |
| 5 | [ClawGUI](https://huggingface.co/papers/2604.11784) | GUI agent 训练、评测、部署统一框架 | 141 |
| 6 | [Memory-Enhanced Reward Shaping](https://huggingface.co/papers/2604.11297) | 用记忆做动态奖励塑造 | 137 |
| 7 | [QuanBench+](https://huggingface.co/papers/2604.08570) | 量子代码生成基准 | 124 |
| 8 | [GameWorld](https://huggingface.co/papers/2604.07429) | 多模态游戏 agent | 114 |
| 9 | [HY-World 2.0](https://huggingface.co/papers/2604.14268) | 腾讯 3D 世界重建 / 生成 / 仿真三合一 | 110 |
| 10 | [RationalRewards](https://huggingface.co/papers/2604.11626) | 推理型奖励模型同时改善视觉生成的训练和推理 | 100 |
| 11 | [KnowRL](https://huggingface.co/papers/2604.12627) | 用「最小充分知识」引导 RL | 98 |
| 12 | [OneVL](https://huggingface.co/papers/2604.18486) | 一次前向完成视觉-语言推理与规划 | 83 |
| 13 | [Extending One-Step Image Gen](https://huggingface.co/papers/2604.18168) | 单步图像生成 | 94 |
| 14 | [Rethinking On-Policy Distillation](https://huggingface.co/papers/2604.13016) | 系统重审在线策略蒸馏 | 85 |
| 15 | [CoInteract](https://huggingface.co/papers/2604.19636) | 人物交互视频生成 | 81 |
| 16 | [Agent-World](https://huggingface.co/papers/2604.18292) | 自进化的 agent 训练环境 | 77 |
| 17 | [DiPO](https://huggingface.co/papers/2604.13902) | 解耦困惑度的策略优化，细调探索与利用 | 59 |
| 18 | [Qwen3.5-Omni](https://huggingface.co/papers/2604.15804) | 阿里全模态理解与生成 | 52 |
| 19 | [Nemotron 3 Super](https://huggingface.co/papers/2604.12374) | LatentMoE + Mamba/注意力混合，120B 激活 12B | 36 |
| 20 | [Lyra 2.0](https://huggingface.co/papers/2604.13036) | NVIDIA 可长距离探索的生成式 3D 世界 | 38 |

各日论文数：04/14 49 篇、04/15 41、04/16 34、04/17 27、04/18–19 0、04/20 28、04/21 41、04/22 32、04/23 28、04/24 16。

---

## 精读 1：LLaDA2.0-Uni，用扩散语言模型统一看图和画图（LLaDA2.0-Uni，inclusionAI，218▲）

**一句话**：LLaDA2.0-Uni 把图像变成语义离散 token，和文字一起交给一个 MoE 结构的离散扩散语言模型处理，理解能力追平专用 VLM，同时能高质量生成和编辑图片。

**它要解决什么问题**：统一多模态模型一直有矛盾——自回归 LLM 理解强、但生成图像质量有限且逐 token 慢；扩散模型生成好、但理解弱。目前几条路线：自回归统一（Chameleon、Emu3，把图像也当 token 序列逐个生成）、扩散统一（LLaDA、Transfusion）、分离式（CLIP 编码 + 扩散解码）。作者想证明离散扩散路线可以两头都好。

**怎么做的**：

1. **语义级离散化（SigLIP-VQ）**：用 SigLIP 编码图像，再做向量量化（VQ，把连续特征映射到有限码本里的编号）。选语义级而不是像素级，是因为 SigLIP 特征本身带高层语义，同一套 token 既能用于生成，也能直接用于理解。
2. **按块做掩码扩散**：把 token 序列切块，每次遮住 / 还原整块，而不是逐个 token。块数远少于 token 数，扩散步数随之减少，块内也更连贯。
3. **MoE 骨干**：理解和生成是两种很不同的计算，MoE（混合专家，每个 token 只激活少数专家）让不同专家自然分工。
4. **扩散解码器 + 加速**：把视觉 token 还原成高清图，解码器做少步蒸馏；骨干做前缀感知优化，减少重复计算。

![图 1：LLaDA2.0-Uni 架构](2026-04-24-hf-daily-papers-apr14-24/llada2-fig1.png)
*这张图看什么：底部三类任务（编辑、看图问答、文生图）共用中间同一个扩散 MoE 骨干。文字走文本分词器，图像走 SigLIP-VQ；灰色虚线框是被遮住、待模型填出的 token。填完后，文字交给文本解码，图像交给扩散解码器还原成图。*

**结果**：

| 维度 | LLaDA2.0-Uni | 自回归统一（Chameleon/Emu3） | 分离式（CLIP+SD） |
|------|-------------|----------------|------------------|
| 生成质量 | 高 | 中-高 | 高 |
| 生成速度 | 快（并行解码） | 慢（逐 token） | 中 |
| 理解能力 | 匹配专用 VLM | 较好 | 依赖编码器 |
| 图文交错生成 | 原生支持 | 原生支持 | 需额外设计 |

论文报告：理解上匹配 LLaVA 等专用 VLM；GenEval、DPG-Bench 生成基准表现优异；支持按指令编辑图片和图文交错的生成与推理。

**要打折扣的地方**：

- 上面对比表是笔者定性归纳，不是论文的统一数值对比；原笔记没有记录具体分数。
- 离散化可能损失视觉细节。
- 是否能扩展到视频等更长序列、和 RL/RLHF 是否兼容，都还没答案。

**对我们有什么用**：多模态方向。如果扩散路线成立，并行解码带来的速度优势在部署时很实际。

---

## 精读 2：Nemotron 3 Super，从硬件瓶颈倒推 MoE 设计（Nemotron 3 Super，NVIDIA，36▲）

**一句话**：NVIDIA 发现常见 MoE 只优化「每单位计算的准确率」，却忽视实际部署卡在内存带宽和通信上；于是把 token 先压到小维度再路由给专家（LatentMoE），配合 Mamba 为主的混合结构，做出 120.6B 总参、12.7B 激活、吞吐大幅领先的开源模型。

**它要解决什么问题**：MoE 已是主流（DeepSeek V3、Qwen3 等），但部署时真正的瓶颈是：低延迟场景下读专家权重的内存带宽，高吞吐场景下专家间 all-to-all 路由的通信量。这两者都和隐藏维度 $d$ 成正比，而现有设计没有针对它们优化。

**怎么做的**：

1. **五条设计原则**（论文最有价值的部分）：
   - 低延迟受制于读专家权重的带宽（$d \times m$）；
   - 高吞吐受制于路由通信量（$d \times K$）；
   - 模型质量取决于有效非线性预算 $K \cdot m$，应保持不变；
   - 任务所需的有效特征秩 $r_{\text{eff}}$ 给 $d$ 的压缩设了下限；
   - 增加专家总数 $N$ 和激活数 $K$，专家组合空间指数级变大，质量随之提升。
   
   结论是：**隐藏维度 $d$ 最值得压缩**。
2. **LatentMoE**：把 token 从 $d$ 维投影到更小的 $\ell$ 维，在小空间里路由和计算；省下的开销用来把专家总数和激活数都放大 $d/\ell$ 倍。本模型 $\ell=1024$、$d=4096$（压缩 4 倍），每层 512 个专家、激活 22 个。
3. **Mamba 为主、注意力为辅**：88 层大部分是 Mamba-2 块（线性时间、状态大小固定、不需要 KV cache），只放少量注意力层做「全局锚点」负责长距离信息。上下文最长 100 万 token。
4. **训练**：全程用 NVFP4（4 位浮点）预训练 25T token；2 层共享权重的多 token 预测头（MTP），直接支持投机解码；大规模 RL 环境训练多步工具使用。

![图 2：LatentMoE 架构](2026-04-24-hf-daily-papers-apr14-24/latentmoe-fig3.png)
*这张图看什么：token 先经降维投影进入小的潜空间，路由和专家计算都在这里完成，再投影回原维度；因为每个专家变小了，可以放更多专家。*

![图 3：Nemotron 3 Super 层结构](2026-04-24-hf-daily-papers-apr14-24/nemotron3-fig2.png)
*这张图看什么：88 层里 Mamba-2 和 LatentMoE 交替堆叠，注意力层只零星出现。*

**结果**：

| 指标 | 数值 | 含义 |
|---|---|---|
| 总参 / 激活 | 120.6B / 12.7B | 每个 token 只用约 10.5% 的参数 |
| 准确率 | 与 GPT-OSS-120B、Qwen3.5-122B 持平 | 没有因省算力而掉点 |
| 推理吞吐 | 比 GPT-OSS-120B 高 2.2 倍，比 Qwen3.5-122B 高 7.5 倍 | 同等准确率下快得多 |
| 投机解码平均接受长度 | 3.45（DeepSeek-R1 为 2.70） | 一次草稿平均能被接受更多 token |

![图 4：Nemotron 3 Super 性能](2026-04-24-hf-daily-papers-apr14-24/nemotron3-fig1.png)
*这张图看什么：左边 7 个基准上，绿色（Nemotron）和灰色（GPT-OSS）、蓝色（Qwen3.5）互有高低，整体持平；右边相对吞吐，NVFP4 版本是 GPT-OSS 的 2.2 倍，Qwen3.5 只有 0.3。*

两个工程细节：

- **4 位训练为什么没崩**：NVFP4 会让一些小梯度下溢成零。但作者发现 BF16 训练到 10T token 后也会出现类似的零梯度模式，FP4 只是让它来得更早（大约 1T FP4 相当于 10T BF16），不影响最终质量。
- **共享权重的 MTP 头**：DeepSeek V3 每个偏移位置用独立的预测头，训练时只见过固定偏移，自回归起草时会有分布偏移。共享一个头并做跨偏移正则化，可以反复用同一个头起草更长的草稿。

**要打折扣的地方**：

- 吞吐倍数是 NVIDIA 在自家硬件上的测量。
- 压缩比 $d/\ell$ 是否有通用规律、不同任务是否需要不同压缩比，论文未回答。
- FP4 训练在更大规模、更复杂任务上是否会累积精度损失，仍未知。

**对我们有什么用**：LLM 工程实践。「先找部署瓶颈，再倒推架构」的思路，比单纯堆参数更值得借鉴；1M 上下文 + 低 KV cache 对长文档 agent 很实用。

---

## 其余论文

**统一多模态**

- **Qwen3.5-Omni**（阿里 Qwen，2604.15804）：统一理解和生成文本、图像、音频、视频的全模态模型，比前代在多模态协同生成上明显提升。

![图 5：Qwen3.5-Omni 概览](2026-04-24-hf-daily-papers-apr14-24/qwen35-omni-fig1.png)
*这张图看什么：模型支持的输入输出模态总览。*

![图 6：Qwen3.5-Omni 架构](2026-04-24-hf-daily-papers-apr14-24/qwen35-omni-fig2.png)
*这张图看什么：各模态编码器如何接入同一个主干。*

- **OneVL**（2604.18486）：把多模态推理和规划压进一次前向传播，效率很高。
- **PersonaVLM**（2604.13074，45▲）：给多模态模型加长期个性化记忆，记住用户偏好。

**视频与 3D 世界**

- **Seedance 2.0**（字节，[项目页](https://seed.bytedance.com/en/seedance2_0)）：原生音视频联合生成，接受文本、图像、音频、视频四种输入（最多 3 段视频 + 9 张图 + 3 段音频），输出 4–15 秒、480p/720p 带声视频；另有低延迟的 Seedance 2.0 Fast。此前大多数视频模型只出无声视频。
- **Lyra 2.0**（NVIDIA）：视频转 3D 在长镜头轨迹下有两种退化——走远了忘掉之前的空间（空间遗忘）、画面越来越偏（时间漂移）。它保存逐帧 3D 几何，用来检索相关历史帧并建立密集对应；训练时让模型看自己过去生成的结果，学会纠正累积误差；最后用前馈 3D 高斯泼溅实时渲染。

![图 7：Lyra 2.0 架构](2026-04-24-hf-daily-papers-apr14-24/lyra2-fig1.png)
*这张图看什么：生成视频的同时维护一份 3D 几何，供后续帧检索历史。*

![图 8：Lyra 2.0 方法](2026-04-24-hf-daily-papers-apr14-24/lyra2-fig2.png)
*这张图看什么：空间遗忘和时间漂移各自对应的解决模块。*

- **HY-World 2.0**（腾讯混元）：3D 世界重建、生成、仿真三合一。
- **RationalRewards**（2604.11626）：用会推理的奖励模型，同时改善视觉生成的训练和测试时优化。
- **WorldMark**（2604.21686，27▲，04/24）：交互式视频世界模型的统一评测基准。

**Agent 系统与训练**

- **Agent-World**：两部分。一是自动发现环境和任务：从 1978 个真实环境主题（MCP Server 规范、工具文档、工业 PRD）出发，用深度研究 agent 从网上挖对应数据库，生成 19822 个可执行工具，用图结构和程序两种方式合成任务，并在沙箱里执行验证。二是持续自进化训练：多环境 RL，自动找出能力缺口、生成新任务、针对性学习，agent 和环境一起进化。

![图 9：Agent-World 概览](2026-04-24-hf-daily-papers-apr14-24/agent-world-fig1.png)
*这张图看什么：左边是环境与任务的自动合成，右边是根据能力缺口不断补任务的训练闭环。*

- **Dive into Claude Code**（MBZUAI VILA Lab / UCL）：分析 Claude Code 公开的 TypeScript 源码，归纳出 5 条以人为本的价值原则（人类决策权、安全、可靠执行、能力放大、情境适应）和 13 条设计原则。核心是简单 while 循环，外围是 7 种模式的权限系统 + 机器学习分类器、5 层上下文压缩管道、4 种扩展机制（MCP / plugins / skills / hooks），并与开源的 OpenClaw 对比。

![图 10：Claude Code 架构分析](2026-04-24-hf-daily-papers-apr14-24/claude-code-fig1.png)
*这张图看什么：中心的 agent 循环很简单，周围包着权限、压缩、扩展等子系统。*

- **AgentSPEX**（153▲）：一种描述和执行 agent 行为的形式化语言，高票反映出社区对 agent 标准化的需求。
- **ClawGUI**：统一 GUI agent 的训练、评测和部署流程。
- **OccuBench**（2604.10866）：用语言世界模型评估 agent 在真实职业任务上的表现。
- **SpatialEvo**（2604.14144）：在确定性几何环境里让空间智能自我进化。
- **Memory Transfer Learning**（2604.14004）：研究编码 agent 的记忆能否跨领域迁移。

**LLM 训练：RL、蒸馏与推理**

| 论文 | ▲ | 做了什么 |
|------|------|----------|
| Memory-Enhanced Dynamic Reward Shaping（2604.11297） | 137 | 用记忆做动态奖励塑造 |
| KnowRL（2604.12627） | 98 | 用最小充分知识引导 RL |
| Near-Future Policy Optimization（2604.20733） | 61 | 近未来策略优化 |
| DiPO（2604.13902） | 59 | 解耦困惑度，细粒度平衡探索与利用 |
| RAD-2（2604.15308） | 28 | 生成器-判别器式 RL 框架 |

| 论文 | ▲ | 做了什么 |
|------|------|----------|
| Rethinking On-Policy Distillation（2604.13016） | 85 | 系统梳理在线策略蒸馏的现象、机制和配方 |
| DR-Venus（2604.19859） | 43 | 只用 1 万条开放数据训练的端侧深度研究 agent |
| TEMPO（2604.19295） | 32 | 用测试时训练扩展大推理模型 |
| SPPO（2604.08865） | 29 | 序列级 PPO，用于长程推理 |

**其他**

- **Tstars-Tryon 1.0**（242▲，本期最高）：鲁棒、逼真的虚拟试穿系统，支持多种服饰。
- **Attention Sink Survey**（2604.10098，75▲）：Transformer 注意力汇聚现象综述（第一个 token 吸走不成比例的注意力），涵盖利用、解释和缓解。
- **Maximal Brain Damage Without Data**（2502.07408）：只翻转符号位、不用数据也不用优化，就能破坏神经网络。
- **Toward Autonomous Long-Horizon Engineering for ML Research**（2604.13018）：探索让 AI 自主完成 ML 研究中的长程工程。
- **Reward Hacking in the Era of Large Models**（2604.13602）：系统分析大模型时代的奖励作弊，包括机制、涌现的目标错位和挑战。

## 本期观察

**扩散路线在统一多模态上站住了一脚。** LLaDA2.0-Uni 的离散扩散 + MoE + 语义 tokenizer 组合拿到 218 票，可能会有更多团队跟进。但自回归在思维链推理上仍有天然优势，两条路线谁胜出还没定。

**MoE 设计开始从硬件约束倒推。** Nemotron 3 Super 先分析低延迟和高吞吐两种场景的真实瓶颈，再决定压缩哪个维度。它把 4 位训练、LatentMoE、投机解码、Mamba 混合放在一起，全栈效率优化可能比任何单项创新都更有价值。

**Agent 训练和 3D 生成都在追「持续」。** Agent-World 让环境和 agent 一起进化，像棋类自对弈；Lyra 2.0、HY-World 2.0 不再只生成一段视频，而是要一个可以反复探索的持久世界。前者要担心是否收敛、是否出现奖励作弊；后者需要新的评测标准，单纯 FID/FVD 衡量不了时空一致性。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2604.20796](https://arxiv.org/abs/2604.20796) | LLaDA2.0-Uni: Unifying Multimodal Understanding and Generation with Diffusion Large Language Model |
| [2604.14148](https://arxiv.org/abs/2604.14148) | Seedance 2.0: Advancing Video Generation for World Complexity |
| [2604.12374](https://arxiv.org/abs/2604.12374) | Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning |
| [2604.13036](https://arxiv.org/abs/2604.13036) | Lyra 2.0: Explorable Generative 3D Worlds |
| [2604.18292](https://arxiv.org/abs/2604.18292) | Agent-World: Scaling Real-World Environment Synthesis for Evolving General Agent Intelligence |
| [2604.14228](https://arxiv.org/abs/2604.14228) | Dive into Claude Code: The Design Space of Today's and Future AI Agent Systems |
| [2604.13346](https://arxiv.org/abs/2604.13346) | AgentSPEX: An Agent SPecification and EXecution Language |
| [2604.11784](https://arxiv.org/abs/2604.11784) | ClawGUI: A Unified Framework for Training, Evaluating, and Deploying GUI Agents |
| [2604.15804](https://arxiv.org/abs/2604.15804) | Qwen3.5-Omni Technical Report |
| [2604.13016](https://arxiv.org/abs/2604.13016) | Rethinking On-Policy Distillation of Large Language Models |
| [2604.14268](https://arxiv.org/abs/2604.14268) | HY-World 2.0: A Multi-Modal World Model for Reconstructing, Generating, and Simulating 3D Worlds |
| [2604.11626](https://arxiv.org/abs/2604.11626) | RationalRewards: Reasoning Rewards Scale Visual Generation Both Training and Test Time |
| [2604.13902](https://arxiv.org/abs/2604.13902) | DiPO: Disentangled Perplexity Policy Optimization |
| [2604.19748](https://arxiv.org/abs/2604.19748) | Tstars-Tryon 1.0: Robust and Realistic Virtual Try-On |
| [2604.11297](https://arxiv.org/abs/2604.11297) | The Past Is Not Past: Memory-Enhanced Dynamic Reward Shaping |

代码与项目：[LLaDA2.0-Uni](https://github.com/inclusionAI/LLaDA2.0-Uni) · [Nemotron](https://github.com/NVIDIA-NeMo/Nemotron) · [Seedance 2.0](https://seed.bytedance.com/en/seedance2_0)

<details><summary>运行记录（抓取与核验）</summary>

- 覆盖 04-14 ~ 04-24，9 个有效日期（04/18 无论文，04/19 并入 04/20），约 300+ 篇，采用精选模式。
- 各日最高票：04/14 Memory-Enhanced Dynamic Reward Shaping (137)；04/15 ClawGUI (141)；04/16 Seedance 2.0 (151)；04/17 HY-World 2.0 (110)；04/20 DiPO (72)；04/21 Tstars-Tryon 1.0 (242) / Agent-World (77)；04/22 Tstars-Tryon 1.0 (242)；04/23 LLaDA2.0-Uni (218)；04/24 WorldMark (27)。
- 原 Top 20 表中 DiPO 记为「59 (04/20)」，与日表 72 不一致，总览按原 Top 20 表取 59；OneVL (83) 与 Extending One-Step Image Gen (94) 的排序沿用原表。日期列：Tstars-Tryon 04/22、LLaDA2.0-Uni 04/23、AgentSPEX 04/22、Seedance 2.0 04/16、ClawGUI 04/15、Memory-Enhanced 04/14、QuanBench+ 04/14、GameWorld 04/16、HY-World 2.0 04/17、RationalRewards 04/16、KnowRL 04/15、OneVL 04/21、Extending One-Step 04/21、Rethinking OPD 04/15、CoInteract 04/22、Agent-World 04/21、DiPO 04/20、Qwen3.5-Omni 04/20、Nemotron 3 Super 04/15、Lyra 2.0 04/15。
- 早期格式，无 `~/fetch-cache` 快照，未跑 `hf_digest_verify.py`。
- 改写时补看了 Nemotron 3 Super 两张图与 LLaDA2.0-Uni、LatentMoE 架构图以写图注；其余图注按原文描述写，较概括。

</details>
