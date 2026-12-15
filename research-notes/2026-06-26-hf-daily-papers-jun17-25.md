# HF 每日论文 · 6 月 17–25 日：「世界模型」进入 agent 主线，1B 循环模型在环境模拟上赢过 Opus

> 覆盖 06-17 至 06-25 共 9 天（06-20、06-21 周末无新论文），新论文 234 篇，这里精选票数前 25，精读 2 篇。

## 这周看什么

- **一个 1B 参数的「循环」世界模型，在预测环境变化上赢过 Claude Opus 4.6-max。** [Looped World Models](https://huggingface.co/papers/2606.18208)（LoopWM）让同一个 Transformer 块反复迭代、按难度决定想几遍，ScienceWorld 上精确匹配率平均高 21.2%。本周票数第一（461）。
- **Qwen 发布两个专门「预测环境会怎么回应」的语言世界模型。** [Qwen-AgentWorld](https://huggingface.co/papers/2606.24597) 覆盖终端、搜索、SWE、安卓、网页等 7 类 agent 环境。拿它当模拟器训 agent，搜索任务上甚至超过了用真实搜索引擎训练。**最值得读。**
- **「循环几遍」正在成为新的扩展维度，但不是越多越好。** [LoopCoder-v2](https://huggingface.co/papers/2606.18023) 发现代码任务上循环两遍最好，再多反而变差。
- **agent 基准换代：真实办公室任务、真实游戏引擎、真实 Nature 论文。** 例如 [EnterpriseClawBench](https://huggingface.co/papers/2606.23654) 有 852 个从真实办公会话复现的任务；[NatureBench](https://huggingface.co/papers/2606.24530) 的结论是编码 agent 目前主要在做「方法翻译」，不是真正的发现。
- **现有 agent 记忆库离生产可用还远。** [Are We Ready For An Agent-Native Memory System?](https://huggingface.co/papers/2606.24775) 把 Mem0、MemGPT、Letta 等当作数据管理系统来压测。

## 论文总览（票数前 25）

| # | 日期 | 论文 | 主题 | 一句话 | ▲ |
|---|---|---|---|---|---|
| 1 | 06-17 | [Looped World Models](https://huggingface.co/papers/2606.18208) | 世界模型 / 循环计算 | 1B 循环 Transformer 做环境模拟，赢过 Opus 4.6-max | 461 |
| 2 | 06-17 | [LoopCoder-v2](https://huggingface.co/papers/2606.18023) | 代码 / 循环计算 | 代码模型循环两遍最优，再多反而退化 | 204 |
| 3 | 06-19 | [Moebius](https://huggingface.co/papers/2606.19195) | 视觉 / 蒸馏 | 0.2B 的图像修复模型达到 10B 级效果 | 135 |
| 4 | 06-24 | [Qwen-AgentWorld](https://huggingface.co/papers/2606.24597) | Agent / 语言世界模型 | 7 类 agent 环境的统一世界模型，可当模拟器也可当预热训练 | 116 |
| 5 | 06-22 | [MemSlides](https://huggingface.co/papers/2606.17162) | Agent / 记忆 | 分层记忆的幻灯片生成 agent | 115 |
| 6 | 06-23 | [PlanBench-XL](https://huggingface.co/papers/2606.22388) | 基准 / Agent | 大工具生态下的长流程规划 | 90 |
| 7 | 06-25 | [Agent-Native Memory System?](https://huggingface.co/papers/2606.24775) | 记忆 / 基准 | 压测现有 agent 记忆库，结论是远未到生产可用 | 90 |
| 8 | 06-23 | [EnterpriseClawBench](https://huggingface.co/papers/2606.23654) | 基准 / Agent | 852 个从真实办公会话复现的任务 | 76 |
| 9 | 06-17 | [d-OPSD](https://huggingface.co/papers/2606.18195) | 扩散语言模型 | 扩散语言模型的在线自蒸馏 | 74 |
| 10 | 06-23 | [OpenRath](https://huggingface.co/papers/2606.19409) | Agent / 运行时 | 以「会话」为核心的 agent 运行时，支持分叉、合并、回放 | 73 |
| 11 | 06-19 | [DragMesh-2](https://huggingface.co/papers/2606.15133) | 机器人 | 物理上可信的灵巧手–物体交互 | 72 |
| 12 | 06-23 | [DataClaw0](https://huggingface.co/papers/2606.21337) | 数据 / Agent | agent 从原始数据流里裁剪多模态训练数据 | 70 |
| 13 | 06-23 | [Grouped Query Experts](https://huggingface.co/papers/2606.20945) | 架构 / MoE | 按内容选择性激活 query head，保留 GQA 的显存优势 | 64 |
| 14 | 06-17 | [ZPPO](https://huggingface.co/papers/2606.18216) | 强化学习 / 蒸馏 | 老师不进梯度，而是通过改写 prompt 来教学生 | 61 |
| 15 | 06-22 | [PerceptionDLM](https://huggingface.co/papers/2606.19534) | 多模态扩散 | 扩散语言模型并行描述图像多个区域，更快且质量不降 | 61 |
| 16 | 06-19 | [Multi-LCB](https://huggingface.co/papers/2606.20517) | 基准 / 代码 | LiveCodeBench 扩展到 12 种编程语言 | 58 |
| 17 | 06-17 | [GameCraft-Bench](https://huggingface.co/papers/2606.17861) | 基准 / Agent | agent 在真实游戏引擎里从一句话做出可玩游戏 | 55 |
| 18 | 06-24 | [NatureBench](https://huggingface.co/papers/2606.24530) | 基准 / 科研 | 90 个 Nature 级科研任务，区分「复现」与「发现」 | 55 |
| 19 | 06-25 | [DomainShuttle](https://huggingface.co/papers/2606.26058) | 视频生成 | 指定主体的开放域文生视频 | 55 |
| 20 | 06-23 | [World Action Models: A Survey](https://huggingface.co/papers/2606.20781) | 世界模型 / 综述 | 统一梳理「预测未来状态来做决策」的模型 | 51 |
| 21 | 06-18 | [MolmoMotion](https://huggingface.co/papers/2606.18558) | 机器人 / 多模态 | 按语言指令预测 3D 点的运动轨迹 | 50 |
| 22 | 06-17 | [ACE-Ego-0](https://huggingface.co/papers/2606.17200) | 机器人 / VLA | 把第一人称人类视频和机器人数据合起来预训练 | 49 |
| 23 | 06-19 | [Playful Agentic Robot Learning](https://huggingface.co/papers/2606.19419) | 机器人 | 机器人靠自主「玩耍」学可复用技能 | 48 |
| 24 | 06-24 | [EDV](https://huggingface.co/papers/2606.24428) | Agent / 自我改进 | 执行–蒸馏–验证三步，打破「自我确认陷阱」 | 48 |
| 25 | 06-18 | [RNG-Bench](https://huggingface.co/papers/2606.19338) | 多模态 / 记忆 | 在可控的非马尔可夫游戏里测多模态模型的记忆与决策 | 46 |

## 精读 1：让模型「多想几遍」来模拟环境（Looped World Models，461▲）

> arXiv: [2606.18208](https://arxiv.org/abs/2606.18208) · HF: [papers/2606.18208](https://huggingface.co/papers/2606.18208)

**一句话**：LoopWM 让同一个参数共享的 Transformer 块在潜空间里反复迭代，按每一步的预测难度决定迭代次数，最后才解码成观测；1B 参数的模型在 ScienceWorld 环境模拟上比 Claude Opus 4.6-max 平均高 21.2%。

**它要解决什么问题**：世界模型（预测「做了某个动作后环境会变成什么样」的模型）有个根本矛盾：长时间模拟需要很深的计算，但更深的模型部署贵，误差也会一步步累积。靠更大模型、更多数据来解决，收益在递减。

**怎么做的**：

1. **循环深度**：每个动作步里，让同一个 Transformer 块多次迭代、逐步细化对环境状态的内部表示。这相当于一种可变的「潜在深度」，难的步多想几遍，简单的步少想几遍。参数共享带来参数效率，作者也把「谱稳定性」列为设计动机。
2. **推迟解码**（deferred decoding）：中间步骤都留在潜空间里推演，不重新编码观测、也不每步调用奖励或价值头，只在最后一步才解码到观测空间。这把「在脑子里推演动态」和「对齐到真实观测」彻底分开。
3. 这是把语言推理里的 ETD（encode-think-decode，先编码、再循环思考、最后解码）思路第一次系统地搬到世界模型上。

![图 1：LoopWM 整体架构](2026-06-26-hf-daily-papers-jun17-25/loopwm-fig1-framework.png)
*这张图看什么：同一个块在潜空间里循环细化，直到要预测下一观测时才解码。这两点是它和 Dreamer、MuZero 的关键区别。*

和已有方法的对比：

| 方法 | 中间重新编码观测 | 每步用奖励/价值头 | 动态部分的深度 |
|---|---|---|---|
| Dreamer | 否 | 是 | 固定 |
| MuZero | 否 | 是 | 固定 |
| ETD（语言推理） | 不适用 | — | 循环 |
| **LoopWM** | **否** | **否** | **循环且自适应** |

**结果**（ScienceWorld，5 个动作步的世界建模）：

![图 2：LoopWM（1B）与 claude-opus-4-6-max 在 ScienceWorld 上的对比](2026-06-26-hf-daily-papers-jun17-25/loopwm-fig3-benchmark.png)
*这张图看什么：按任务对比精确匹配率（EM，预测和真实观测完全一致的比例），LoopWM 平均高 21.2%；最极端的 Lifespan 任务从 0% 到 100%。*

| 对比 | 结果 |
|---|---|
| ScienceWorld 平均 EM vs. claude-opus-4-6-max | **+21.2%**（对比还有 qwen-3.5-flash、gemini-3-flash-preview） |
| Lifespan 任务 | 0% → 100% |
| AlfWorld | BLEU 最高，EM 和 Token F1 第二，实体相关分数偏低 |
| 参数量 | 约 1B，对手约大 100 倍（原笔记表述） |

这些数字说明：在世界建模这类任务上，「多想几遍」比「模型更宽」更划算；Lifespan 从 0 到 100 说明迭代深度对某些难预测的步骤是「能不能做」的问题，而不只是「做得更好」。作者据此提出，迭代的潜在深度是和参数规模、数据量并列的第三个扩展维度。

![图 3：自适应深度示意](2026-06-26-hf-daily-papers-jun17-25/loopwm-fig2-scaling.png)
*这张图看什么：难的步分到更多内循环次数，简单的步更少，总计算量随难度自动分配。*

**要打折扣的地方**：

- AlfWorld 上 EM 和 Token F1 只排第二，实体维度偏弱，说明自然语言层面的表达仍有差距。
- 「第三个扩展维度」只在世界建模任务上验证过，能否推广到聊天或通用推理还不知道。
- 原笔记写作时论文未公开模型和代码，HF 页面只有摘要。

**对我们有什么用**：和 agent 方向相关。如果要给 agent 配一个轻量的「环境预测器」，这说明小模型加循环深度可能比调用大 API 更合适。

## 精读 2：Qwen 把「世界模型」做成训练 agent 的基础（Qwen-AgentWorld，116▲）

> arXiv: [2606.24597](https://arxiv.org/abs/2606.24597) · HF: [papers/2606.24597](https://huggingface.co/papers/2606.24597)

**一句话**：Qwen 团队训练了两个语言世界模型（LWM，输入当前状态和动作、用文字预测环境的下一步反馈），覆盖 7 类 agent 环境；把它当模拟器来训 agent，或者先用它做预热训练，都能明显提升 agent 在真实任务上的表现。

**它要解决什么问题**：现在的 LLM agent 研究几乎都在做「策略」这一侧（看到状态 → 选动作），「世界模型」这一侧（状态 + 动作 → 下一个状态）几乎空白。作者引用 Richens et al. 2025 的证明：任何能在足够广的任务上泛化的 agent，内部一定学到了某种世界模型。所以语言世界模型是通用 agent 缺的一块。

**怎么做的**：

1. **两个规模**：Qwen-AgentWorld-35B-A3B（MoE，总参数 35B、激活 3B）和 Qwen-AgentWorld-397B-A17B（总参数 397B、激活 17B）。
2. **7 类环境统一成一种文本格式**：MCP、搜索、终端、SWE、安卓、网页、操作系统。图形界面的三类用无障碍树或 UI 层级结构表示，不用像素截图。
3. **三阶段训练**：继续预训练（注入状态转移规律和专业语料里的世界知识）→ 监督微调（激活「预测下一状态」的思考方式）→ 强化学习（用「评分细则 + 规则」混合奖励提高模拟的逼真度）。训练数据是 1000 多万条真实环境交互轨迹，来自 5 个前沿 agent（Claude Opus 4.6、DeepSeek-v4-Pro 和 3 个 Qwen 模型）在 9 个基准上的执行记录。
4. **评测套件 AgentWorldBench**：从格式、事实性、一致性、逼真度、质量 5 个维度打分，外加规则检查；所有题目来自真实环境执行，和训练数据严格不相交。

![图 4：Qwen-AgentWorld 总览](2026-06-26-hf-daily-papers-jun17-25/qwen-agentworld-fig1-overview.png)
*这张图看什么：一个模型覆盖 7 类环境；下游有两种用法：Decouple（把世界模型当独立的环境模拟器）和 Unify（把世界模型训练当作 agent 的预热）。*

![图 5：7 类 agent 环境统一在一个世界模型里](2026-06-26-hf-daily-papers-jun17-25/qwen-agentworld-fig2-domains.png)
*这张图看什么：各环境的动作和观测五花八门，但都被写成统一的「动作, 观测」文本格式。*

![图 6：三阶段训练流程](2026-06-26-hf-daily-papers-jun17-25/qwen-agentworld-fig3-pipeline.png)
*这张图看什么：继续预训练 → 监督微调 → 强化学习，每一阶段解决模拟质量的一个方面。*

![图 7：AgentWorldBench 主结果](2026-06-26-hf-daily-papers-jun17-25/qwen-agentworld-fig4-results.png)
*这张图看什么：397B 版在五个维度的平均分最高，文本类环境优势明显，图形界面类有竞争力但不突出。*

**结果一：当模拟器训 agent（Decouple）**

| 设置 | 结果 |
|---|---|
| 在 4k 个 OpenClaw 模拟环境上做模拟 RL（底座 Qwen3.5-35B-A3B） | Claw-Eval 65.4 → **69.7**，QwenClawBench 47.9 → **55.0**；换用 Qwen3.6-Plus 当模拟器几乎没提升（66.7 / 47.8） |
| 不加控制的模拟 RL | Tool Decathlon 32.4 → 31.5，反而下降 |
| 可控模拟 RL（模拟器主动注入部分、隐藏或错误的响应） | Tool Decathlon **+3.7**，MCPMark **+12.3** |
| 搜索任务 WideSearch | 可控模拟 RL **50.3%**，超过用真实搜索引擎训练的 45.6%；按条目 F1 **+16.3** |

最关键的发现是：**可控比逼真更重要。** 只是「像真的」模拟器几乎没用；能故意给 agent 制造部分失败、隐藏信息、错误响应的模拟器，才带来明显提升。

**结果二：先做世界模型训练，再直接测 agent 任务（Unify）**

只用「单轮、不调工具」的下一状态预测做 RL 预热，不再额外微调，直接测多轮 agent 任务：

| 基准 | 预热前 | 预热后 | 变化 |
|---|---|---|---|
| Terminal-Bench 2.0 | 33.25 | 39.55 | +6.30 |
| SWE-Bench Pro | 42.2 | 47.4 | +5.2 |
| WideSearch（按条目 F1） | 33.38 | 46.17 | +12.79 |
| Claw-Eval（训练中没出现过的领域） | 53.6 | 64.9 | +11.3 |
| QwenClawBench（同上） | 39.8 | 49.4 | +9.7 |
| BFCL v4（同上） | 62.3 | 71.3 | +9.0 |

SWE-Bench Verified 也从 64.5 涨到 67.9（+3.4）。这些数字说明两点：只练单轮预测，也能迁移到多轮调工具的任务；训练里完全没有的领域（Claw、函数调用）也涨了 9–11 分。作者的解释是，世界模型训练让 agent 学会了「动手前先在脑子里模拟环境会怎么回应」。论文引用 Richens et al. 2025 的话："An agent capable of predicting environment feedback prior to committing to an action can in principle perform no worse than its counterpart lacking such capacity."

**要打折扣的地方**：

- 图形界面类环境的模拟质量仍低于文本类（原文图 7）；像素截图不在格式里，对真正看屏幕的视觉 agent 还是缺口。
- Tool Decathlon 只涨 3.7，远低于 MCPMark 的 12.3，说明工具调用密集的任务上可控性还不够。
- 「模拟训练超过真实环境训练」只在搜索一类任务上展示，是否推广到其他复杂环境未知。
- 原笔记写作时论文没有说明何时发布模型权重，HF 页面也没有挂 checkpoint。

**对我们有什么用**：和 agent 训练与评测直接相关。论文给了一套完整配方（继续预训练数据格式、监督微调数据与拒绝采样、混合奖励设计、按轮次屏蔽损失）；「可控模拟器」这个思路也可以直接用来造 agent 的压力测试环境。

## 其余论文

**世界模型**

- **World Action Models: A Survey**：把「预测未来状态来辅助决策」这类模型统一叫作 World Action Models，以「表示有多丰富」与「计算约束」为分类轴。
- **[Kairos](https://huggingface.co/papers/2606.16533)**：面向物理 AI 的原生世界模型栈，用混合时间注意力维持持久状态，强调能在不同硬件上高效部署。
- 相关的还有 DragMesh-2（物理可信的手–物体交互）、MolmoMotion（按语言预测 3D 点轨迹，机器人和视频生成可共用）、RNG-Bench（观测不足、需要记忆时多模态模型怎么做决策）。

**Agent 运行时与记忆**

- **OpenRath**：把「会话」（Session）作为多 agent 系统的核心运行时抽象，类比 PyTorch 里的 Tensor，支持显式的分叉、合并、回放，并记录完整执行状态。可以看作 agent 基础设施借鉴深度学习框架「动态图」思路的一次尝试。
- **[AOHP](https://huggingface.co/papers/2606.23449)**：安卓系统级的 agent 运行框架，把 agent 当作系统的一等公民，优化任务完成率和成本。
- **[MemGUI-Agent](https://huggingface.co/papers/2606.19926)**：把「管理上下文」本身当作一种动作（Context-as-Action），在长流程手机界面任务里避免丢信息。
- **[OPD-Evolver](https://huggingface.co/papers/2606.17628)**：快慢两套系统共同演化，加在线自蒸馏，让 agent 的记忆管理和策略学习同时进步。
- **Are We Ready For An Agent-Native Memory System?**：把 Mem0 / MemGPT / Letta 等当作复杂数据管理系统，跨模块、跨负载测性能，结论是远未达到生产可用。
- **MemSlides**：三层记忆（长期用户画像 + 会话内工作记忆 + 可复用的工具执行经验），解决个性化幻灯片生成里前后不一致的问题。

**Agent 基准换代**

- **EnterpriseClawBench**：852 个从真实办公会话复现的任务，强调多维评分而不是单一分数。
- **PlanBench-XL**：在工具很多、信息只能部分看到、环境会动态变化的条件下测长流程规划。
- **[Beyond Static Leaderboards](https://huggingface.co/papers/2606.19704)**：理论批评文章。单一汇总分数缺乏预测效度（排名不稳定，和部署相关的维度测不到），呼吁基于分布外准则的新评测方式。
- **GameCraft-Bench**：agent 在真实游戏引擎里从一句自然语言端到端做出可玩游戏，从引擎落地、产物完整性、交互验证三个方面打分。
- **NatureBench**：90 个 Nature 系列论文级的科研任务，区分「复现」和「发现」；结论是当前编码 agent 主要在做方法翻译，而不是真正的发现。
- **Multi-LCB**：把 LiveCodeBench 扩展到 12 种编程语言，保留防数据污染的设计。

**循环计算与推理算力**

- **LoopCoder-v2**：在代码任务上验证循环 Transformer：两遍最好，再多反而退化，因为位置错配的代价超过了表示细化的收益。
- **[EfficientRollout](https://huggingface.co/papers/2606.18967)**：RL 采样阶段的自投机解码，起草模型跟着策略一起更新。
- 趋势判断：训练时砸算力越来越贵，推理时如何分配算力（测试时计算、迭代细化）在成为新的扩展方式。

**多模态与扩散语言模型**

- **PerceptionDLM**：多模态扩散语言模型用结构化注意力掩码并行描述多个图像区域，描述质量不降，推理更快。
- **[Improved Large Language Diffusion Models](https://huggingface.co/papers/2606.25331)**：全双向的掩码扩散语言模型在多个基准上已经超过同规模的自回归模型。
- **d-OPSD**：扩散语言模型的在线自蒸馏，「自己当老师」的构造方式适配了非自回归生成。
- **Grouped Query Experts**：把 MoE 和 GQA（分组查询注意力）结合，按 token 内容选择性激活 query head，同时保留 GQA 节省 KV cache 的优势。
- 视频生成三篇：DomainShuttle（指定主体的文生视频）、[Wan-Streamer](https://huggingface.co/papers/2606.25041)（实时交互生成）、[MVTrack4Gen](https://huggingface.co/papers/2606.26087)（用几何监督的多视点跟踪）。

**机器人与具身**

- **ACE-Ego-0**：把第一人称人类视频和机器人轨迹合起来做 VLA 预训练，训练时考虑数据可靠性，抗住异构噪声。
- **Playful Agentic Robot Learning**：机器人通过自主玩耍学可复用技能，再零样本用到下游任务。
- **[Guava](https://huggingface.co/papers/2606.18363)**：具身操作的通用运行框架，小模型加外部模块。
- **[MobileForge](https://huggingface.co/papers/2606.19930)**：手机界面 agent 的无标注自适应训练，用真实 App 交互给出分层反馈来做策略优化。

**自我改进、蒸馏与数据**

- **EDV（Execute-Distill-Verify）**：多个异构 agent 协作，分执行、蒸馏、验证三步构造经验，专门打破「自我确认陷阱」，即 agent 自学时把自己生成的错误当成正例。
- **ZPPO**：一种新的知识蒸馏方式，老师不出现在梯度里，而是通过改写 prompt，让学生同时从对的和错的答案里学。
- **DataClaw0**：agent 从多模态原始数据流里「裁剪」训练数据，用 SFT + GRPO 训出的 9B 模型在新基准上对齐效果强。
- **[OpenThoughts-Agent](https://huggingface.co/papers/2606.24855)**：开源的 agent 训练数据整理流程，强调系统化实验。
- **[EvoEmbedding](https://huggingface.co/papers/2606.21649)**：可持续演化的嵌入模型，维护一份不断更新的潜在记忆，服务长上下文检索和 agent 记忆。

## 本周观察

**「世界模型」从视频生成走进 agent 主线。** 过去几个月这个词主要被视频扩散圈使用；本周的 LoopWM、Qwen-AgentWorld、Kairos 和 World Action Models 综述，把它定义为「agent 的环境模拟器 + 内部预测模块」。值得追踪开源社区会不会按 Qwen-AgentWorld 的配方复现 35B-A3B 量级的模型。

**循环计算可能是新的扩展维度，但有边界。** LoopWM（世界模型）、LoopCoder-v2（代码）和此前的 ETD（语言推理）三条独立路线都说明，参数共享的循环块是使用测试时算力的高效方式。LoopCoder-v2 给出了边界：两遍最优，多了反而变差。

**agent 评测在追求「部署效度」。** 本周五个新基准加一篇方法论批评有共同方向：任务来源从合成换成真实工作流、真实游戏引擎、真实论文；评分从单一分数换成多维和分布外；难度从单轮换成长流程和端到端交付。

**agent 基础设施开始像机器学习基础设施一样讨论抽象。** OpenRath 的会话抽象、AOHP 的系统级框架、MemGUI-Agent 的上下文即动作，加上记忆系统压测，可能预示下一代 agent 框架会围绕会话、分叉、回放来设计，而不是简单的链式调用。

**自我改进的一个老问题有了名字。** EDV 明确提出「自我确认陷阱」；ZPPO 则把蒸馏的老师移到 prompt 里。两者都提示，自蒸馏和 RLHF 的下一步改进可能不在损失函数，而在数据怎么流动。

**扩散语言模型在追平。** Improved Large Language Diffusion Models 给出「掩码扩散模型超过同规模自回归模型」的证据，d-OPSD 解决了在线蒸馏的难题，PerceptionDLM 做到并行区域感知。

## 待解答的问题

1. LoopWM 的迭代潜在深度能否迁移到通用语言模型？如果在聊天和推理任务上也有效，可能和思维链加预算控制形成新组合。
2. Qwen-AgentWorld 会开源吗？如果开源，会是第一个生产级的多领域语言世界模型。
3. 「可控模拟训练超过真实环境训练」有多稳健？是否只是 RL 过拟合真实环境的问题？
4. agent 记忆的「原生」到底指什么？是否需要模型内部结构（如检索增强注意力），而不只是外部存储？
5. NatureBench 的「复现 vs. 发现」能否成为科研 agent 的核心评测框架？
6. 循环 Transformer 的训练稳定性和谱性质，需要更多独立复现和消融。
7. EnterpriseClawBench 的 852 个真实办公任务，会不会成为大厂 agent 模型的隐性标尺？

## 参考文献

**票数前 25**

| arXiv | 标题 | HF |
|---|---|---|
| [2606.18208](https://arxiv.org/abs/2606.18208) | Looped World Models | [HF](https://huggingface.co/papers/2606.18208) |
| [2606.18023](https://arxiv.org/abs/2606.18023) | LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation Scaling | [HF](https://huggingface.co/papers/2606.18023) |
| [2606.19195](https://arxiv.org/abs/2606.19195) | Moebius: 0.2B Lightweight Image Inpainting w/ 10B-Level Perf. | [HF](https://huggingface.co/papers/2606.19195) |
| [2606.24597](https://arxiv.org/abs/2606.24597) | Qwen-AgentWorld: Language World Models for General Agents | [HF](https://huggingface.co/papers/2606.24597) |
| [2606.17162](https://arxiv.org/abs/2606.17162) | MemSlides: Hierarchical-Memory Agent for Slide Generation | [HF](https://huggingface.co/papers/2606.17162) |
| [2606.22388](https://arxiv.org/abs/2606.22388) | PlanBench-XL: Long-Horizon Planning in Large Tool Ecosystems | [HF](https://huggingface.co/papers/2606.22388) |
| [2606.24775](https://arxiv.org/abs/2606.24775) | Are We Ready For An Agent-Native Memory System? | [HF](https://huggingface.co/papers/2606.24775) |
| [2606.23654](https://arxiv.org/abs/2606.23654) | EnterpriseClawBench: Benchmarking Agents from Real Workplace Sessions | [HF](https://huggingface.co/papers/2606.23654) |
| [2606.18195](https://arxiv.org/abs/2606.18195) | Learning from the Self-future: On-policy Self-distillation for dLLMs | [HF](https://huggingface.co/papers/2606.18195) |
| [2606.19409](https://arxiv.org/abs/2606.19409) | OpenRath: Session-Centered Runtime State for Agent Systems | [HF](https://huggingface.co/papers/2606.19409) |
| [2606.15133](https://arxiv.org/abs/2606.15133) | DragMesh-2: Plausible Dexterous Hand-Object Interaction | [HF](https://huggingface.co/papers/2606.15133) |
| [2606.21337](https://arxiv.org/abs/2606.21337) | DataClaw0: Agentic Tailoring Multimodal Data from Raw Streams | [HF](https://huggingface.co/papers/2606.21337) |
| [2606.20945](https://arxiv.org/abs/2606.20945) | Grouped Query Experts: MoE on GQA Self-Attention | [HF](https://huggingface.co/papers/2606.20945) |
| [2606.18216](https://arxiv.org/abs/2606.18216) | Zone of Proximal Policy Optimization (ZPPO) | [HF](https://huggingface.co/papers/2606.18216) |
| [2606.19534](https://arxiv.org/abs/2606.19534) | PerceptionDLM: Parallel Region Perception w/ Multimodal Diff. LM | [HF](https://huggingface.co/papers/2606.19534) |
| [2606.20517](https://arxiv.org/abs/2606.20517) | Multi-LCB: Multi-Lang LiveCodeBench | [HF](https://huggingface.co/papers/2606.20517) |
| [2606.17861](https://arxiv.org/abs/2606.17861) | GameCraft-Bench: Agents Building Playable Games End-to-End | [HF](https://huggingface.co/papers/2606.17861) |
| [2606.24530](https://arxiv.org/abs/2606.24530) | NatureBench: Coding Agents vs. Nature-Family SOTA | [HF](https://huggingface.co/papers/2606.24530) |
| [2606.26058](https://arxiv.org/abs/2606.26058) | DomainShuttle: Subject-driven Open-Domain T2V | [HF](https://huggingface.co/papers/2606.26058) |
| [2606.20781](https://arxiv.org/abs/2606.20781) | World Action Models: A Survey | [HF](https://huggingface.co/papers/2606.20781) |
| [2606.18558](https://arxiv.org/abs/2606.18558) | MolmoMotion: Forecasting 3D Point Trajectories w/ Language | [HF](https://huggingface.co/papers/2606.18558) |
| [2606.17200](https://arxiv.org/abs/2606.17200) | ACE-Ego-0: Unifying Egocentric & Robotic Data for VLA | [HF](https://huggingface.co/papers/2606.17200) |
| [2606.19419](https://arxiv.org/abs/2606.19419) | Playful Agentic Robot Learning | [HF](https://huggingface.co/papers/2606.19419) |
| [2606.24428](https://arxiv.org/abs/2606.24428) | Escaping Self-Confirmation Trap: Execute-Distill-Verify (EDV) | [HF](https://huggingface.co/papers/2606.24428) |
| [2606.19338](https://arxiv.org/abs/2606.19338) | RNG-Bench: MLLMs in Controllable Non-Markov Games | [HF](https://huggingface.co/papers/2606.19338) |

**其他引用**

- HF Daily Papers feed：<https://huggingface.co/papers>
- 评测方法论批评：[Beyond Static Leaderboards (2606.19704)](https://arxiv.org/abs/2606.19704)
- World Action Models Survey：[2606.20781](https://arxiv.org/abs/2606.20781)

<details><summary>运行记录（抓取与核验）</summary>

- 覆盖：2026-06-17 ~ 2026-06-25 共 9 天（06-20、06-21 周末无新增）。
- 数据来源：Hugging Face `GET /api/daily_papers?date=...&limit=100`。9 天合计 234 篇新论文，已剔除上一份 06-13–16 digest（2026-06-16-hf-daily-papers-jun13-16.md）覆盖的 51 篇 arXiv ID；总览表为新增票数前 25。
- 排序口径：按 HF Daily Papers `numUpvotes` 截至 06-26 01:35 UTC 的快照；同一篇论文若多日上榜，取首次出现日期与最高票数。
- 选题重点：世界模型、agent 系统与记忆/会话运行时、扩散语言模型与循环计算、agent / 编码基准。
- HF 已索引但未上 daily papers 的论文未纳入；06-26 当日因抓取窗口未结束未纳入。
- 原笔记正文中引用的 #26 RNG-Bench、#27 Wan-Streamer、#30、#32 Kairos、#34、#36、#37、#39、#41、#44、#46、#47、#48 等编号与总览表序号不一致（多数论文不在前 25 内），改写时已去掉。
- 本期没有本地快照，未跑 `hf_digest_verify.py`。

</details>
