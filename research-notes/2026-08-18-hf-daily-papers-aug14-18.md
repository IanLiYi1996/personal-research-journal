# HF 每日论文 · 2026-08-14 → 08-18：训练模型去适配 harness，以及把数据库事务搬进 agent

这一份覆盖 08-14（周五）到 08-18（周二）四天，周末两天 HF 没有新论文，实际来自 08-14、08-17、08-18 三天。新增 65 篇，选 25 篇。

## 今天看什么

- **ClawGym II 换了个方向优化 agent。** 以前常见的做法是模型不动、改 harness（模型外面那层运行框架：系统提示、工具接口、上下文管理、重试逻辑）。它反过来，harness 不动，用强化学习训练模型去用好它。同一模型穿过不同 harness 训练，收益差了近一半。[ClawGym II](https://huggingface.co/papers/2608.16798)
- **Agentic Transaction 把数据库的 ACID 事务语义搬进 agent。** 核心原则是只约束「提交出去的结果」，不要求执行过程每次一样。最值得记的数字是方差：Claude Code 三次运行的得分是 63.9 ± 30.9，标准差接近均值的一半。[Agentic Transaction](https://huggingface.co/papers/2608.13900)
- **三篇论文都在说「只看最终分数不够」**，并各给了一份可以直接借用的过程评估维度清单：[Beyond Final Scores](https://huggingface.co/papers/2608.13417)、[Apodex Discovery](https://huggingface.co/papers/2608.11341)、[PRM-as-a-Judge 1.5](https://huggingface.co/papers/2608.14284)。
- **R³-Bench 测出模型几乎不会在多道题之间分配算力。** 共享预算下，连「平均分给每道题」这种最笨的策略，都在 6 个模型里的 4 个上赢过模型自己的分配。[R³-Bench](https://huggingface.co/papers/2608.16033)
- **本期最高赞（262▲）的 RA-Bench 结论是负面的**：针对战争、灾难等真实危机的 AI 生成视频，现有三类检测器没有一类能稳定泛化。[RA-Bench](https://huggingface.co/papers/2608.14391)

## 论文总览

| # | 论文 | arXiv | 一句话 | ▲ |
|---:|---|---|---|---:|
| 1 | [RA-Bench：AI 生成危机视频的检测](https://huggingface.co/papers/2608.14391) | [2608.14391](https://arxiv.org/abs/2608.14391) | 17,886 个视频的基准，三类检测器都不能稳定泛化 | 262 |
| 2 | [自监督视觉 on-policy 蒸馏](https://huggingface.co/papers/2608.14144) | [2608.14144](https://arxiv.org/abs/2608.14144) | 把 OPD 用到视觉模型上 | 153 |
| 3 | [Beyond Final Scores](https://huggingface.co/papers/2608.13417) | [2608.13417](https://arxiv.org/abs/2608.13417) | 7 个模型 × 36 个长程科研任务，按过程维度拆解 agent 表现 | 45 |
| 4 | [VibeWorlding](https://huggingface.co/papers/2608.15265) | [2608.15265](https://arxiv.org/abs/2608.15265) | 多模态 agent 能否端到端造出 3D 开放世界 | 35 |
| 5 | [Intern-S2-Mobius](https://huggingface.co/papers/2608.14290) | [2608.14290](https://arxiv.org/abs/2608.14290) | 知识与推理解耦的基础模型 | 31 |
| 6 | [Apodex Discovery](https://huggingface.co/papers/2608.11341) | [2608.11341](https://arxiv.org/abs/2608.11341) | 真实问题基准，六个过程维度独立于最终成败打分 | 31 |
| 7 | [HarnessEval-W](https://huggingface.co/papers/2608.16859) | [2608.16859](https://arxiv.org/abs/2608.16859) | 用 agent 评测世界模型，每次评测留下一棵证据树 | 31 |
| 8 | [SimpleOPD](https://huggingface.co/papers/2608.14277) | [2608.14277](https://arxiv.org/abs/2608.14277) | 与 tokenizer 无关的长上下文 on-policy 蒸馏 | 28 |
| 9 | [ClawGym II（精读）](https://huggingface.co/papers/2608.16798) | [2608.16798](https://arxiv.org/abs/2608.16798) | 固定黑盒 harness，用 RL 训练模型去适配它 | 28 |
| 10 | [Marionette](https://huggingface.co/papers/2608.14530) | [2608.14530](https://arxiv.org/abs/2608.14530) | 预测世界状态、渲染几何、绘制外观 | 24 |
| 11 | [UI-Mate](https://huggingface.co/papers/2608.15930) | [2608.15930](https://arxiv.org/abs/2608.15930) | 用上下文内演示提升开放权重 GUI agent | 23 |
| 12 | [DFM Mimir v1](https://huggingface.co/papers/2608.13517) | [2608.13517](https://arxiv.org/abs/2608.13517) | 1B 参数、只用可许可数据，丹麦语达到新 SOTA | 21 |
| 13 | [MobileMem](https://huggingface.co/papers/2608.13606) | [2608.13606](https://arxiv.org/abs/2608.13606) | 基于一年手机使用经验的长期记忆基准 | 20 |
| 14 | [Agentic Transaction（精读）](https://huggingface.co/papers/2608.13900) | [2608.13900](https://arxiv.org/abs/2608.13900) | 给 agent 定义 ACID 式语义保证，并做了一个数据 agent | 18 |
| 15 | [潜空间 on-policy 自蒸馏](https://huggingface.co/papers/2608.13040) | [2608.13040](https://arxiv.org/abs/2608.13040) | 在潜空间里做自蒸馏 | 17 |
| 16 | [HumanTracker](https://huggingface.co/papers/2608.13555) | [2608.13555](https://arxiv.org/abs/2608.13555) | 与人对齐的运动追踪基准 | 15 |
| 17 | [GenRouter](https://huggingface.co/papers/2608.16721) | [2608.16721](https://arxiv.org/abs/2608.16721) | 在图像生成工作流之间路由，执行成本降 95% 以上 | 15 |
| 18 | [上下文匹配蒸馏](https://huggingface.co/papers/2608.13391) | [2608.13391](https://arxiv.org/abs/2608.13391) | 自回归视频蒸馏里的教师因果性 | 14 |
| 19 | [思维级 beam search](https://huggingface.co/papers/2608.08020) | [2608.08020](https://arxiv.org/abs/2608.08020) | 以「一步思考」为单位做 beam search | 14 |
| 20 | [Maglev](https://huggingface.co/papers/2608.02870) | [2608.02870](https://arxiv.org/abs/2608.02870) | 滑动循环记忆（仅标题） | 14 |
| 21 | [CPI-Bench](https://huggingface.co/papers/2608.14546) | [2608.14546](https://arxiv.org/abs/2608.14546) | 真实世界图像编辑基准 | 13 |
| 22 | [PRM-as-a-Judge 1.5](https://huggingface.co/papers/2608.14284) | [2608.14284](https://arxiv.org/abs/2608.14284) | 把机器人 rollout 视频变成进度曲线来评估过程 | 12 |
| 23 | [LLM 中涌现的模块化认知架构](https://huggingface.co/papers/2608.13567) | [2608.13567](https://arxiv.org/abs/2608.13567) | 人脑同一网络负责的任务，在 LLM 里也用重叠的神经元 | 12 |
| 24 | [agentic AI 的认知诱发风险](https://huggingface.co/papers/2608.15304) | [2608.15304](https://arxiv.org/abs/2608.15304) | 按 agent 认知范围分三层的风险框架 | 12 |
| 25 | [R³-Bench](https://huggingface.co/papers/2608.16033) | [2608.16033](https://arxiv.org/abs/2608.16033) | 共享预算下，模型的算力分配不如平均分配 | 11 |

---

## 精读：ClawGym II，在黑盒 harness 上做强化学习（ClawGym II: Exploring Black-Box RL on Agent Harness，28▲）

[arXiv:2608.16798](https://arxiv.org/abs/2608.16798)（Huatong Song, Fei Bai, Ming Yang 等），cs.CL，08-17。

**一句话**：ClawGym II 把 OpenClaw、Claude Code 这类 harness 当成不可修改的黑盒，只在「模型输入/输出」这一层记录调用，再拼回完整轨迹做 RL 训练。结果是 Qwen3-30A3B 穿过 OpenClaw 训练提升 9.98 分，穿过 Claude Code 提升 14.81 分。

**它要解决什么问题**：harness 指 agent 系统的运行层，论文的定义是把系统提示、工具接口、上下文管理、工作流编排、重试与恢复机制整合进一个统一运行时。最近不少工作都是「模型不动，改 harness」。但作者指出另一半问题：

> 「Even a strong model may perform poorly within a capable harness if it has not been suitably trained.」

也就是说，harness 再好，模型没被训练去用它，照样发挥不出来。难点在于商用 harness 是黑盒：它对外暴露的是一堆零碎、分叉、经常重复的模型调用，而不是一条完整轨迹。论文的研究问题是：怎样穿过 harness 做黑盒 RL，并稳定地优化通用 agent。

**怎么做的**：

1. **在模型边界录下所有调用。** harness 和工作区跑在沙箱里，中间放一个 Proxy，记录每次模型调用的输入 $x_i$ 和输出 $y_i$。
2. **拼成前缀树。** 树根是初始任务提示。每次调用挂到「累积历史恰好是它输入最长前缀」的那个节点下面。上下文压缩（compaction）和子 agent 会从缩短或另起的上下文开始，所以树会分叉。
3. **反推 harness 中间塞进来的内容。** 拿子调用的输入，减去父节点历史和父节点回复，剩下的就是 harness 注入的东西：工具输出、环境反馈等。这意味着 harness 完全不配合也能重建它做了什么。
4. **过滤脏轨迹。** 训练-推理一致性靠 token-in-token-out 机制加 token 级重要性采样修正。

![ClawGym II 框架总览](2026-08-18-hf-daily-papers-aug14-18/cg2-fig1.png)
*这张图看什么：左上是推理阶段，沙箱里的黑盒 harness（OpenClaw / ClaudeCode）通过 Proxy 与模型交互，Proxy 记录全部调用。右上是前缀树，从虚拟根分出主线、子 agent、压缩后三支，空心圈是丢弃的节点。右下是三种要过滤的情形。（PDF 第 6 页渲染）*

三种过滤情形，每一种都是「harness 内部行为污染训练数据」的具体样子：

| 情形 | 是什么，怎么处理 |
|---|---|
| Dead Leaves（死叶） | 推理服务重试、或 harness 重新生成无效回复（OpenClaw 遇到格式错误的工具调用就会这样），被取代的尝试留在树上。按上下文压缩点切段，每段只留有效延续最长的叶子 |
| Over-Branching（分叉过多） | 叶子太多通常说明 rollout 陷入重复或失败生成，整条 rollout 丢弃 |
| Aux Trajectories（辅助轨迹） | 来自故障处理、上下文管理或子 agent 的叶子，不属于主任务求解过程 |

**结果**：主结果是 Qwen3-30A3B 在 ClawGym-Bench 上的 Pass@1，穿过 OpenClaw 训练 +9.98，穿过 Claude Code +14.81。作者称 200–400 步内训练稳定，在更难的 JobBench、OfficeQA 上也有一致增益。

更有信息量的是 §4.6 的交叉表（Table 2，ClawGym-Bench 平均分）：

| 模型 | 在白盒 AgentLoop 上测 | 在 OpenClaw 上测 |
|---|---:|---:|
| Qwen3-32B（未训练，dense） | 26.43 | 40.32 |
| Qwen3-30A3B（基线） | 41.69 | 45.11 |
| ClawII-OC-30A3B（在 OpenClaw 上黑盒 RL） | 51.37 | **62.62** |
| WhiteBox-30A3B（在白盒 agentloop 上训练） | **59.90** | 50.33 |

- **每个模型都在自己训练用的那个 harness 上最强。** 白盒训练的模型在本地涨了 18.21 分，换到 OpenClaw 只涨 5.22 分，大约只保留了 29%。OpenClaw 训练的模型换到白盒，保留约 55%（+17.51 本地，+9.68 迁移）。
- 作者的解释是：不同 harness 共享一部分底层 agent 能力，所以能迁移；但 harness 特有的交互模式也真实存在，简单的白盒训练学不全。
- 同一模型、同一基准，只换训练时穿过的 harness，收益就差近 50%。这说明 harness 不只影响推理时的表现，也影响训练能拿到多少收益。

**混合 harness 训练**：只在一个 harness 上训练，策略可能专门适配它的工具约定和上下文管理方式，换个 harness 就不灵。论文用 OpenClaw + Claude Code 一起做 GRPO（从 Qwen3-30A3B 起，无 cold-start），一个可复用的细节是：**按（任务, harness）分组算相对优势**，而不是只按任务分组，因为不同 harness 的奖励分布不同，混在一起会扭曲优势估计。结论是混合模型在两个 harness 上都「matches or slightly outperforms」单 harness 模型，也没有出现训练不稳定。原本担心的「联合训练要在各自上掉分」没有发生。

**§3.4 的三条工程守卫**，是这篇最能直接拿来用的部分：

| 守卫 | 做法 |
|---|---|
| 沙箱执行与故障处理 | 超时、断连、平台瞬时错误这类基础设施故障「与策略模型本身无关」。长程任务到墙钟超时强制终止；明确的沙箱失败（HTTP 错误、初始化失败）直接丢弃，不进优势估计 |
| 缓冲式伪流式解析 | 增量解析可能因解析错误提前截断工具调用，**哪怕模型生成的回答是对的**。做法是先缓冲输出 token，持续发合成 SSE 保持连接，整轮结束后用非流式解析器一次性解析 |
| 等稳定再收轨迹 | 黑盒 harness 异步执行，可能在后台重试，所以「请求完成」不等于「记录都写完了」。组装轨迹前等记录数在几次检查间不变且没有 pending，再用固定超时兜底 |

第二条很能说明问题：模型答对了，只因为解析器实现细节，分数就被记成错。第三条则是一个通用模式，任何异步系统的「完成信号」都不等于「数据齐了」。

**要打折扣的地方**：

- 所有实验只用了 Qwen3-30A3B 一个模型（Qwen3-32B 只作未训练参照），换模型是否成立没测。
- 主结果和交叉表都只报单个数字，没有区间或多次运行。下面一篇精读恰好测出这类任务上单次运行的波动非常大。
- 混合训练的具体数字只在 Figure 4 里，原笔记没有取到；混合训练无 cold-start，单 harness 运行是否用了 cold-start 不确定，两者可能不完全可比。
- 「训练过的 30A3B 远超未训练的 32B」看起来很亮眼，但一个是 dense、一个是 MoE（3B 激活），架构不同，只能当量级参照。
- 论文没有单独的 Limitations 一节。

**对我们有什么用**：两点可以直接用。一是在模型调用边界做差分，就能还原黑盒 harness 注入了什么，这是一条不依赖厂商配合的可观测性通道。二是评 agent 时要把 harness 写清楚：同一模型换 harness，训练收益和测试分数都会变，连解析器细节都会影响分数。

---

## 精读：Agentic Transaction，让 agent 系统满足 ACID（Agentic Transaction: Towards ACID-Compliant Agent Systems，Guoliang Li 等，18▲）

[arXiv:2608.13900](https://arxiv.org/abs/2608.13900)（Zhaoyan Sun, Xiaoxiao Wang, Guoliang Li，数据库方向），08-14。

**一句话**：作者把「LLM agent 在持久环境上跑多步工作流」称为 agentic transaction，借数据库的 ACID 给它定义四条语义保证，并做了一个按此设计的数据 agent。结果在 KramaBench 上比 Claude Code 高 10.6 分，三次运行的波动也明显更小。

**它要解决什么问题**：agent 跑多步任务时，中途失败会留下改了一半的工作区、重复执行的外部动作，以及「没有完成执行支撑的输出」，也就是 agent 声称做完了但其实没做完。作者认为，agent 和数据库本质不同，但面对的是类似的难题：可靠执行、结果一致、并发安全、状态持久。数据库在这些问题上已经积累了几十年的方法。

论文最关键的一句设计原则写在 Table 1 表头：

> 「The proposed semantics constrain committed effects rather than requiring deterministic execution traces.」

意思是：LLM 每次怎么想、走哪条路可以不一样，但最终「提交出去的效果」必须满足约束。

**怎么做的**：四条语义保证，各配一组技术。

| 属性 | 含义 | 对应技术 |
|---|---|---|
| 语义原子性 | 一组相互依赖的模型调用、工具调用、文档修改、外部动作当作一个单元：所有必要操作和后置条件都成功，效果才可见，否则回滚或补偿 | 把每个「探索-执行-验证」循环当作事务单元，commit-or-retry，只提交验证过的效果 |
| 语义一致性 | 执行过程可以不确定，但提交的结果必须满足前置条件、后置条件和证据义务。计划可能「语法上能跑、语义上是错的」，原因包括选错工具、无依据的断言、过时的观察 | 基于置信度的验证（执行错误 + 决策/代码置信度分歧 + LLM 反思） |
| 语义隔离性 | 并发的 agent 事务不能互相产生无效干扰。冲突不只在读写，还在提示、记忆、中间产物、工具预算、外部副作用上；而且 agent 是在执行中动态发现资源的，冲突往往无法事先识别 | 依赖感知的隔离策略、隔离环境、带版本的工作区 |
| 语义持久性 | 提交后，效果、证据和恢复元数据要能扛住故障，并且**可以脱离临时的 LLM 上下文独立重建和审计** | 事务感知记忆、只追加的工作区、来源追踪（provenance tracing）、按版本恢复 |

![ACID-Compliant Data Agent 的一个例子](2026-08-18-hf-daily-papers-aug14-18/at-example.png)
*这张图看什么：论文用这个例子对比普通编程 agent（如 Claude Code）会把中间决策直接传播下去，而 ACID-Agent 先验证再提交。（arXiv HTML v1，`example.png`）*

![ACID-Agent 系统架构](2026-08-18-hf-daily-papers-aug14-18/at-data-agent-v2.png)
*这张图看什么：ACID-Compliant Data Agent 的整体系统架构，可对照上面四条语义保证的「对应技术」一栏看各模块。（arXiv HTML v1，`data-agent-v2.png`）*

一个便宜但有效的实现细节：置信度估计用的是本地的 Qwen3-0.6B，因为 API 模型不给 token 概率。0.6B 的小模型给 397B 的主干做一致性验证，起作用的不是它更强，而是它提供了主干拿不到的信号。

**结果**：主结果（KramaBench，Table 2）：

| Harness | 主干模型 | 得分 | 代码步数 | Token(K) | 成本($) |
|---|---|---:|---:|---:|---:|
| Claude Code | Qwen3.5-397B-A17B | 64.0 | 9.4 | 405 | 0.08 |
| Claude Code | GLM-5.2 | 74.2 | 8.8 | 289 | 0.12 |
| ACID-Agent | Qwen3.5-397B-A17B | 74.6 | 22.8 | 348 | 0.10 |
| ACID-Agent | GLM-5.2 | 77.4 | 22.5 | 367 | 0.61 |

- 摘要说的「10.6% improvement」就是 Qwen 主干下 64.0 到 74.6。这是 10.6 个绝对分，相对提升约 16.6%，摘要措辞有歧义。
- ACID-Agent 的代码步数是 Claude Code 的 2.4 倍，token 反而少 14%。多出来的是短步骤（验证、重试），不是更长的生成。
- GLM 那行成本 0.61 美元，是 Claude Code 的 5 倍，但 token 只多 27%，论文没有解释。

一致性实验（Table 3，KramaBench 的 Environment 单个域，Qwen 主干，三次独立运行）更值得记：

| Agent | 得分 | 代码步数 | Token(K) | 成本($) |
|---|---|---|---|---|
| Claude Code | 63.9 ± 30.9 | 8.5 ± 2.9 | 372 ± 161 | 0.07 ± 0.03 |
| ACID-Agent | 88.9 ± 18.6 | 25.1 ± 9.8 | 421 ± 200 | 0.13 ± 0.06 |

Claude Code 的标准差 30.9，接近均值 63.9 的一半。也就是说，在这类长程 agent 任务上跑一次的分数几乎说明不了什么，比较两个系统前必须先看运行间的波动。ACID-Agent 均值更高、波动更小，作者归功于置信度引导的探索和验证。

**要打折扣的地方**：

- 只在 KramaBench（数据科学）一个基准上测，一致性实验只用了其中一个域，且只有 3 次运行，标准差本身的估计也很粗。这里只采纳「波动接近均值一半」这个量级。
- 作者说「Qwen 主干的 ACID-Agent 超过了 GLM 主干的 Claude Code，说明 harness 设计比模型 scaling 更有效」，但两者只差 0.4 分（74.6 vs 74.2），撑不起这个结论。
- 对比对象是 Claude Code，没有和其他专门的数据科学 agent 比。消融里有 DA-Agent（去掉 ACID 设计的 ReAct 式变体），ACID-Agent 更好，但 Failed Step Isolation 那条消融原笔记没读完。
- 这是「提案 + 系统」，作者自己说是打开一个研究议程。价值主要在那套词汇和检查表，不在 10.6 这个数。

**对我们有什么用**：做 agent 可靠性和评估时，这四条可以直接当检查表用：失败时有没有回滚？输出有没有对应的执行证据？并发 agent 会不会互相踩？状态能不能脱离对话上下文审计？另外，评长程 agent 一定要多跑几次报方差。

附：可作调参参照的参数。最多 20 个语义单元、保留 15 个历史单元、每单元最多重试 2 次；探索预算 1–4 轮自适应（每两个单元减一轮），置信度分歧 > 0.45 提前终止；决策置信度分歧 < 0.25 或代码片段最大置信度分歧 < 0.50 时触发重试。

---

## 其余论文

### 评估：只看最终分数不够

- **[Beyond Final Scores](https://arxiv.org/abs/2608.13417)（45▲）**：用 7 个前沿模型跑 36 个长程 AI 研发任务，用规则化指标从三个维度看过程：问题框定（Solution Framing）、执行（Execution）、反馈控制（Feedback Control），另外对比任务内与跨任务的经验复用。结论是现在的 agent 更像「工程优化者」而不是自主研究者：能做出实用方案，但多次运行之间差异很大，最好的方案主要是改造或组合已有技术，真正的方法新意很少。还发现最终分数相近的运行，背后的瓶颈各不相同；复用经验有时帮忙、有时误导。仅读摘要，但这是本期第三值得看的一篇。
- **[Apodex Discovery](https://arxiv.org/abs/2608.11341)（31▲）**：开篇用阿波罗登月作比：登月成功不是因为工程师会解难题，而是把遥远目标变成了「明确目标、仿真、验证、反复纠正」的任务架构。作者认为前沿模型在问题、工具、成功标准都给定时能解难题，但真实世界的问题很少以可执行、可验证的形式出现。他们把「重型求解器」定义为基础模型 + harness + 工具 + 控制策略；从 561 个行业、16 个部门里收集 423 个真实问题，首发 20 个。评估维度 HDS6 有六项：工具、修复、备选方案、连贯性、证据、范围，**明确独立于最终任务成败**。仅读摘要。
- **[PRM-as-a-Judge 1.5](https://arxiv.org/abs/2608.14284)（12▲）**：机器人评估要超越二元成功率和规则化过程分。它把 rollout 视频变成密集的进度曲线，导出三个指标：失败一侧的进展、回撤后的恢复、成功一侧的执行质量。同时发布 RoboPulse++，用来评估过程奖励模型（PRM）本身靠不靠谱，也就是「评估评估者」。仅读摘要。

三篇领域完全不同（AI 研发、真实世界发现、机器人），做的是同一件事：把一个标量分数拆成过程维度。

### 资源分配

- **[R³-Bench](https://arxiv.org/abs/2608.16033)（11▲）**：多数推理和 agent 基准给每道题单独的预算；已有的共享预算研究，也没拿模型「单题能力」来校准它在整套题上的表现。R³-Bench 用六题套件、共享预算，覆盖数学、竞赛编程、抽象推理，分无工具和 agentic 两种设定，再用每道题的单题响应曲线算出一个离线最优分配（oracle）。两个硬数字：6 个模型共 72 格里，oracle 在 71 格严格更高；中等压力的无工具设定下，「平均分配」在 6 个模型里的 4 个上打败了模型自己的分配。轨迹分析还显示模型很少更新策略。强 agentic 压力下的表述较弱：至少一个固定调度器在九格中的六格超过模型自己。仅读摘要。

### 来源检测

- **[RA-Bench](https://arxiv.org/abs/2608.14391)（262▲，本期最高）**：视频生成器已经能伪造逼真的战争、灾难、公共紧急事件画面。RA-Bench 有 17,886 个视频：1,830 个真实视频作锚点（10 类社会风险），加 16,056 个生成片段（4 个开源 + 5 个闭源生成器）。测了 7 个传统检测器、10 个零样本多模态模型、2 个专门微调的 MLLM，还看了检测在社交传播后是否仍可靠。结论：三类检测器没有一类能在所有实例上稳定泛化。这对「要求输出可被检测」的监管思路（如 EU AI Act）是一个实质性的技术难度证据。仅读摘要，没看具体检测率。

### 路由

- **[GenRouter](https://arxiv.org/abs/2608.16721)（15▲）**：现有 agentic 图像生成工作流各自孤立、拓扑固定，简单请求也被塞进重型流水线，算力严重错配。GenRouter 先用 GenCanvas 把各种流水线标准化成通用原语和可执行模板，再按三步路由：需求画像、经验匹配、帕累托筛选。结果是执行成本降 95% 以上、延迟降 65%，视觉对齐还更好。这比在模型之间路由的常见数字（成本低 30% 左右）大得多，可能是因为工作流层面的浪费本来就更大；但基准不同，不能直接比。仅读摘要。

### 记忆

- **[MobileMem](https://arxiv.org/abs/2608.13606)（20▲）**：面向长期个人助理的端上记忆基准，基于一年尺度的手机使用经验，用知识接地的合成流水线把用户-应用会话构造成时序一致的长程轨迹，覆盖多跳与时序推理、知识更新、隐式偏好推断。立场是「建模经验而不是孤立事实」，让记忆超越信息检索。仅读摘要。
- **[Maglev](https://arxiv.org/abs/2608.02870)（14▲，08-05 发布）**：滑动循环记忆，架构侧的记忆机制。仅标题。

### 蒸馏 / OPD（4 篇）

OPD（on-policy distillation，让学生模型在自己生成的回答上向老师学习）这个方向还在扩张，本期四篇分别是：视觉模态的 [自监督视觉 on-policy 蒸馏](https://arxiv.org/abs/2608.14144)（153▲，本期第二高）、与 tokenizer 无关的 [SimpleOPD](https://arxiv.org/abs/2608.14277)（28▲）、[潜空间 on-policy 自蒸馏](https://arxiv.org/abs/2608.13040)（17▲）、视频里讨论教师因果性的 [上下文匹配蒸馏](https://arxiv.org/abs/2608.13391)（14▲）。SimpleOPD 主打「与 tokenizer 无关」，暗示以前跨厂商模型之间蒸馏会卡在 tokenizer 不一致上，未读正文确认。四篇都只看了标题或摘要首句。

### 评测 agent 化

- **[HarnessEval-W](https://arxiv.org/abs/2608.16859)（31▲）**：开篇一句：「A benchmark should deliver more than a scalar score: what makes an evaluation trustworthy is the reasoning that justifies the score.」现有指标是暴力计算出来的，没有可检查的推理链。它明确说要把 LLM 生态的 harness 范式搬到世界模型评测上：不套固定评分标准，而是先理解每个评测案例的上下文，把评测问题拆成可测的子问题，给每个子问题派一个带定制上下文和诊断工具的子 agent，父 agent 再核验收集到的证据、汇总裁定。每次评测都变成一棵透明的证据树。应用于 18 个世界模型、330 个评测案例。用 agent 当评委本来有被「修辞操控」的风险，证据树可检查，或许能缩小这个空间；但这是推断，论文没这么说，「可检查」也不等于真有人去查。仅读摘要。

### 其他

- **[LLM 中涌现的模块化认知架构](https://arxiv.org/abs/2608.13567)（12▲，06-27 发布，Jacob Andreas、Evelina Fedorenko 等）**：问人脑的功能模块化是智能系统的基本原则，还是生物演化的偶然。用电路分析跨 46 个任务、4 个认知域（语言、形式推理、社会推理、物理推理）测，发现人脑里用同一网络的任务在 LLM 里也用重叠的神经元，用不同网络的任务用不同神经元。作者据此认为模块化「可能是智能系统的基本属性」，但两类系统的收敛推不出必然性，这里只记观察。仅读摘要。
- **[agentic AI 的认知诱发风险](https://arxiv.org/abs/2608.15304)（12▲）**：按 agent 的认知范围分三层：物理认知、社会认知、自指认知，分别对应对人的能动性、自主性、控制能力的风险。分类轴和常见的「按失效环节」分法不同。立场/综述类，无实验，仅读摘要。
- **[DFM Mimir v1](https://arxiv.org/abs/2608.13517)（21▲）**：基于 HRM（Hierarchical Reasoning Model）架构从零训练的 1B 模型，后训练只用可许可的数据（161 个数据集混合）。英语有竞争力，丹麦语达到新 SOTA，在 20 个基准上和 Qwen 3.5 4B、Gemma 4 E2B 相当。证明了只用合规数据也能做到有竞争力，但规模离前沿还远。
- **世界模型与视觉（仅标题）**：[VibeWorlding](https://arxiv.org/abs/2608.15265)（35▲，多模态 agent 能否端到端造 3D 开放世界）· [Marionette](https://arxiv.org/abs/2608.14530)（24▲）· [UI-Mate](https://arxiv.org/abs/2608.15930)（23▲，GUI agent）· [HumanTracker](https://arxiv.org/abs/2608.13555)（15▲）· [CPI-Bench](https://arxiv.org/abs/2608.14546)（13▲）。
- **架构与推理（仅标题）**：[Intern-S2-Mobius](https://arxiv.org/abs/2608.14290)（31▲，与 08-14 出现过的 Intern-S2-Preview 同系列）· [思维级 beam search](https://arxiv.org/abs/2608.08020)（14▲）。

---

## 本期观察

**harness 优化有了第二个方向。** 之前看到的一批 harness 工作几乎都是冻结模型、改 harness。本期三篇各走一个新方向：ClawGym II 动的是模型，训练它适配固定 harness；HarnessEval-W 把 harness 用到评测过程本身；Apodex Discovery 把 harness 列为求解系统的一等组件。ClawGym II 还提示了一个对称风险：不只是为强模型写的技能会让弱模型变差，模型也会对单一 harness 过拟合，所以混合 harness 训练、按（任务, harness）分组归一化值得借鉴。

**评估在从一个分数走向一组过程维度，而且得报方差。** Beyond Final Scores、Apodex Discovery、PRM-as-a-Judge 1.5 各给了一套维度清单，三个领域互不相干。同时，Agentic Transaction 测出 Claude Code 三次运行是 63.9 ± 30.9，而同期的 ClawGym II 只报单个数字。在长程 agent 任务上，任何单次运行的分数差异，都要先和运行间波动比一比。

**模型不会给自己分配算力。** R³-Bench 显示，共享预算下平均分配都能赢过模型自己，这说明模型基本没在做分配，而不只是分配得不好。它借用了认知科学的「资源理性」（resource rationality）这个词来描述这类问题。

**让状态可审计的做法在收敛。** Agentic Transaction 的只追加工作区和来源追踪、HarnessEval-W 的证据树，加上前一周看到的几篇（哈希链轨迹、按来源加权的记忆），都指向同一个工程直觉：想让 agent 的状态可审计，就让它只追加、带来源，并把对外主张卡在能机械检查的产物上。Agentic Transaction「只约束提交的效果，不约束执行过程」这条原则，也和一篇 AI 安全立场论文的「契约只管效果不管思考」不谋而合，两者来自完全不同的社群、互不引用。这是原笔记的归纳。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2608.14391](https://arxiv.org/abs/2608.14391) | Can We Defend Against AI-Generated Video Attacks on Real-World Crisis Events? A Systematic Evaluation of Detectors, Generators and Social Dissemination |
| [2608.14144](https://arxiv.org/abs/2608.14144) | Self-Supervised Visual On-Policy Distillation |
| [2608.13417](https://arxiv.org/abs/2608.13417) | Beyond Final Scores: A Systematic Evaluation of Agents for Long-Horizon AI Research and Development |
| [2608.15265](https://arxiv.org/abs/2608.15265) | VibeWorlding: Can Multimodal Agents Construct 3D Open Worlds End-to-End? |
| [2608.14290](https://arxiv.org/abs/2608.14290) | Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning |
| [2608.11341](https://arxiv.org/abs/2608.11341) | Apodex Discovery: Reality Benchmarks and Environments for Evaluating and Building Discoverative Artificial Intelligence |
| [2608.16859](https://arxiv.org/abs/2608.16859) | HarnessEval-W: Agentifying the Evaluation of Visual Worlds |
| [2608.14277](https://arxiv.org/abs/2608.14277) | SimpleOPD: Simple Tokenizer-Agnostic On-Policy Distillation for Long-Context Reasoning |
| [2608.16798](https://arxiv.org/abs/2608.16798) | ClawGym II: Exploring Black-Box RL on Agent Harness |
| [2608.14530](https://arxiv.org/abs/2608.14530) | Marionette: Predicting World States, Rendering Geometry, Painting Appearance |
| [2608.15930](https://arxiv.org/abs/2608.15930) | UI-Mate: Advancing Open-Weight Foundation GUI Agents with In-Context Demonstrations |
| [2608.13517](https://arxiv.org/abs/2608.13517) | DFM Mimir v1: An Open HRM Delivering Frontier Performance at 1B Parameters Using Only Permissible Post-Training Data |
| [2608.13606](https://arxiv.org/abs/2608.13606) | MobileMem: Learning from a Year of Mobile Experiences |
| [2608.13900](https://arxiv.org/abs/2608.13900) | Agentic Transaction: Towards ACID-Compliant Agent Systems |
| [2608.13040](https://arxiv.org/abs/2608.13040) | Latent On-Policy Self-Distillation |
| [2608.13555](https://arxiv.org/abs/2608.13555) | HumanTracker: Towards Comprehensive and Human-Aligned Motion Tracking Benchmark |
| [2608.16721](https://arxiv.org/abs/2608.16721) | GenRouter: Unified Workflow Routing for Agentic Image Generation |
| [2608.13391](https://arxiv.org/abs/2608.13391) | Context-Matched Distillation: Teacher Causality for Autoregressive Video Distillation |
| [2608.08020](https://arxiv.org/abs/2608.08020) | Thought-Level Beam Search for Reasoning |
| [2608.02870](https://arxiv.org/abs/2608.02870) | Maglev: Sliding Recurrent Memory |
| [2608.14546](https://arxiv.org/abs/2608.14546) | CPI-Bench: A Comprehensive,Practical and Intelligent Benchmark for Real-World Image Editing |
| [2608.14284](https://arxiv.org/abs/2608.14284) | PRM-as-a-Judge 1.5: A Toolkit for Robot Process Assessment |
| [2608.13567](https://arxiv.org/abs/2608.13567) | Modular Cognitive Architecture Emerges in Large Language Models |
| [2608.15304](https://arxiv.org/abs/2608.15304) | Understanding Cognition-Induced Risks in Agentic AI Systems |
| [2608.16033](https://arxiv.org/abs/2608.16033) | $R^3$-Bench: LLMs Struggle with Resource-Rational Reasoning under Shared Budgets |
| [2608.16887](https://arxiv.org/abs/2608.16887) | An Empirical Study of Training Pixel-Space Text-to-Image Diffusion Models（未进入 Top 25，见运行记录） |

<details><summary>运行记录（抓取与核验）</summary>

#### 运行时间与窗口

- **Date:** 2026-08-18 06:3x UTC（周二）· ⚠️⚠️ **距上一份 HF digest（[[2026-08-14-hf-daily-papers-aug14d]]，08-14 10:50）已 4 天** —— 这是一次**空缺补跑**，不是正常节奏
- **窗口:** 08-14 回填 + 08-15（周六）+ 08-16（周日）+ 08-17（周一）+ 08-18（周二）

#### ⚠️⚠️ Context 0：先记一件运维层面的事

**08-15 到 08-17 三天里，只有 AWS 日报有产出，HF / Reddit / tech-blogs 三个 digest 连续三天空缺。**

| 日期 | AWS | HF | Reddit | tech-blogs |
|---|:-:|:-:|:-:|:-:|
| 08-15（周六） | ✅ | ❌ | ❌ | ❌ |
| 08-16（周日） | ✅ | ❌ | ❌ | ❌ |
| 08-17（周一） | ✅ | ❌ | ❌ | ❌ |

> ⭐ **`CronList` 显示 6 个任务都还在**（未到期），所以这不是 CLAUDE.md 记的那个「到期即静默停跑」。⚠️ **但我从这里无法区分「触发了而会话没完成」与「没触发」** —— 两者在产出上完全一样，而这正是那条教训的核心：**静默失败在事后不可区分。**
> ⭐⭐ **可诊断的一点:AWS 那条（09:04）活着而 HF（07:57 / 17:41）、Reddit（08:13）、tech-blogs（08:22）三条都没产出** —— 四条 cron 时刻不同、AWS 是最晚的那条。⚠️ 我不知道这是否相关，记下来供后续观察。
> ⚠️⚠️ **代价:Reddit 与 tech-blogs 的 08-15～08-17 窗口已经不可完整补回** —— Reddit 的 top-of-week 榜单已经滚动（按我实测的节律，40 小时就换 74 帖），tech-blogs 的 RSS 窗口也已滑过。⭐ **HF 这一份能补回来，因为日期桶是按日期索引的、不随时间滑走** —— ⭐⭐ **这是三个数据源之间一个此前我没注意到的重要差别：HF 可回溯补抓，Reddit 与 tech-blogs 不可。**

#### Context 1：桶读数与去重

| 日期桶 | 篇数 | 备注 |
|---|---:|---|
| **08-14（周五）** | ⭐ **31** | ⭐⭐ **第四个读数：3(02:05) → 11(03:19) → 24(10:50) → 31（四天后）** |
| **08-15（周六）** | ⭐ **0** | 空数组，非抓取失败 |
| **08-16（周日）** | ⭐ **0** | 空数组，非抓取失败 |
| **08-17（周一）** | **32** | |
| **08-18（周二）** | **25** | |

> ⭐⭐ **08-14 桶的第四个读数把回填曲线补完了:3 → 11 → 24 → 31。** 前三个读数都在 08-14 当天（凌晨速率 6.4 篇/h、白天 1.7 篇/h），⭐ **而「当天之后又涨了 7 篇」说明桶在自己那天结束后仍会继续填充**，与 08-11 桶（14→20→38→38 收敛）、08-12 桶（0→20→23→23 收敛）的形态一致。⭐ **粗略地说：当日拿到约 3/4，剩下 1/4 在之后几天补上。**
> ⭐⭐ **08-15/08-16 双双 0 篇 ＝ 周末空档第三次确认**（前两次是 08-08/08-09、08-09 前后）。⭐ **这条现在很稳，可以当作规律用。**
- ⚠️ **日期上限 guard 连续第六天既生效又不准**：拉 08-19 返回错误对象、声称上限 `2026-08-18T00:00Z`，却能取到 08-18 的 25 篇。**实用结论不变：每次都拉、靠 `isinstance(d, list)` 兜住。**

**去重:** 窗口唯一 **88 篇** / 对照最近 8 份 digest 的 **80 个已引用 id** → ⭐ **新增 65 篇**（08-14 桶 8 + 08-17 桶 32 + 08-18 桶 25）。
⭐ 因量大（65 篇），按工作流取 **Top 25 精选**，另在趋势一节提及若干未进 Top 25 但值得记的。

#### Top 25 选取说明

> ⭐⭐ **两个结构观察:**
> ① ⭐ **本份 upvote 与相关性的关系比前几份正常** —— 最接主线的三篇分别是 45▲/31▲/28▲，都在中上部（前七份里连续出现「最重要那篇 0–4▲」）。⭐ **不过第 14 名的 Agentic Transaction 只有 18▲ 而我认为它是本份第二重要的。**
> ② ⭐⭐ **`2608.13567` 的 pub 日期是 06-27** —— 两个月前的论文回溯进 08-17 桶，是我见过跨度最大的一次回溯。⭐ 这再次说明「日期桶会回溯含旧论文」这条去重规则不是理论风险。
>
> ⚠️ **一处我要交代的编辑选择:严格按 upvote 排序的第 25 名是 [An Empirical Study of Training Pixel-Space Text-to-Image Diffusion Models](https://arxiv.org/abs/2608.16887)（12▲），而我把它换成了第 26 名的 R³-Bench（11▲）。** ⭐ 理由是工作流的选取判据是「upvotes × novelty × technical depth」而非纯 upvote，而 R³-Bench 直接回答我一条追踪中的主线（见趋势 §3）。⭐ **12▲ 那一档有 6 篇并列，所以第 25/26 名之间本来就没有实质区分度。** ⭐ 两篇都已入库。

#### 全文抓取

- ClawGym II：⚠️ **抓取说明:** HF `.md` 端点返回 **HF 页面 HTML** —— ⭐ **而这次征兆极清楚：`2608.16798` 与 `2608.13900` 两个完全不同的 id 拿到了完全相同的 52,630 字节**，正是 CLAUDE.md 记的那条判据。→ 改用 arXiv HTML（71,009 字符）。⚠️ **而 arXiv HTML 里一张图都没有**（`img src` 全为空），故 Figure 1 是**从 PDF 第 6 页渲染的**（降级链的第四级）。
- Agentic Transaction：⚠️ HF `.md` 端点同样返 HF 页面 HTML（与 ClawGym II 字节数相同）→ arXiv HTML（38,231 字符），配图 2 张正常。
- HarnessEval-W：  ⚠️ **抓取说明:这篇的 HF `.md` 返回 217 字节退化响应**（标题是 `deltas.svg`）⟹ **本份三篇 harness 论文里有两篇踩到 `.md` 退化**，而我只对深读的那篇走了完整降级链，本篇仅用摘要。

#### 覆盖清单（含 HF 链接与日期桶）

**本份覆盖 Top 25**（全部来自 08-14 / 08-17 / 08-18 三个桶；08-15 与 08-16 为周末空档、0 篇）：

| arXiv | HF | ▲ | 桶 |
|---|---|---:|---|
| [2608.14391](https://arxiv.org/abs/2608.14391) | [papers/2608.14391](https://huggingface.co/papers/2608.14391) | 262 | 08-17 |
| [2608.14144](https://arxiv.org/abs/2608.14144) | [papers/2608.14144](https://huggingface.co/papers/2608.14144) | 153 | 08-17 |
| [2608.13417](https://arxiv.org/abs/2608.13417) | [papers/2608.13417](https://huggingface.co/papers/2608.13417) | 45 | 08-17 |
| [2608.15265](https://arxiv.org/abs/2608.15265) | [papers/2608.15265](https://huggingface.co/papers/2608.15265) | 35 | 08-18 |
| [2608.14290](https://arxiv.org/abs/2608.14290) | [papers/2608.14290](https://huggingface.co/papers/2608.14290) | 31 | 08-17 |
| [2608.11341](https://arxiv.org/abs/2608.11341) | [papers/2608.11341](https://huggingface.co/papers/2608.11341) | 31 | 08-17 |
| [2608.16859](https://arxiv.org/abs/2608.16859) | [papers/2608.16859](https://huggingface.co/papers/2608.16859) | 31 | 08-18 |
| [2608.14277](https://arxiv.org/abs/2608.14277) | [papers/2608.14277](https://huggingface.co/papers/2608.14277) | 28 | 08-17 |
| [2608.16798](https://arxiv.org/abs/2608.16798) | [papers/2608.16798](https://huggingface.co/papers/2608.16798) | 28 | 08-18 |
| [2608.14530](https://arxiv.org/abs/2608.14530) | [papers/2608.14530](https://huggingface.co/papers/2608.14530) | 24 | 08-17 |
| [2608.15930](https://arxiv.org/abs/2608.15930) | [papers/2608.15930](https://huggingface.co/papers/2608.15930) | 23 | 08-18 |
| [2608.13517](https://arxiv.org/abs/2608.13517) | [papers/2608.13517](https://huggingface.co/papers/2608.13517) | 21 | 08-17 |
| [2608.13606](https://arxiv.org/abs/2608.13606) | [papers/2608.13606](https://huggingface.co/papers/2608.13606) | 20 | 08-17 |
| [2608.13900](https://arxiv.org/abs/2608.13900) | [papers/2608.13900](https://huggingface.co/papers/2608.13900) | 18 | 08-18 |
| [2608.13040](https://arxiv.org/abs/2608.13040) | [papers/2608.13040](https://huggingface.co/papers/2608.13040) | 17 | 08-17 |
| [2608.13555](https://arxiv.org/abs/2608.13555) | [papers/2608.13555](https://huggingface.co/papers/2608.13555) | 15 | 08-17 |
| [2608.16721](https://arxiv.org/abs/2608.16721) | [papers/2608.16721](https://huggingface.co/papers/2608.16721) | 15 | 08-18 |
| [2608.13391](https://arxiv.org/abs/2608.13391) | [papers/2608.13391](https://huggingface.co/papers/2608.13391) | 14 | 08-14 |
| [2608.08020](https://arxiv.org/abs/2608.08020) | [papers/2608.08020](https://huggingface.co/papers/2608.08020) | 14 | 08-14 |
| [2608.02870](https://arxiv.org/abs/2608.02870) | [papers/2608.02870](https://huggingface.co/papers/2608.02870) | 14 | 08-14 |
| [2608.14546](https://arxiv.org/abs/2608.14546) | [papers/2608.14546](https://huggingface.co/papers/2608.14546) | 13 | 08-17 |
| [2608.14284](https://arxiv.org/abs/2608.14284) | [papers/2608.14284](https://huggingface.co/papers/2608.14284) | 12 | 08-17 |
| [2608.13567](https://arxiv.org/abs/2608.13567) | [papers/2608.13567](https://huggingface.co/papers/2608.13567) | 12 | 08-17 |
| [2608.15304](https://arxiv.org/abs/2608.15304) | [papers/2608.15304](https://huggingface.co/papers/2608.15304) | 12 | 08-18 |
| [2608.16033](https://arxiv.org/abs/2608.16033) | [papers/2608.16033](https://huggingface.co/papers/2608.16033) | 11 | 08-18 |

⚠️ **需注明的核实局限:**

1. ⭐ **深读程度分级:** **ClawGym II** 取 arXiv HTML 全文 71,009 字符，读了摘要/引言/§3.2.1/§3.2.2/§3.3/§3.4/§4.3/§4.6/§5（⚠️ **未读** §2 背景、§3.2.3–3.2.4 的公式、§4.1 完整表格、§4.2、§4.4、§4.5、附录 A）；**Agentic Transaction** 取 arXiv HTML 38,231 字符，读了摘要/引言/Table 1/§3.1–3.3（⚠️ 未读完整形式化与 Table 4）。⚠️ **其余 23 篇仅读 HF API 摘要。**
2. ⚠️⚠️ **`.md` 端点退化连续第六天，且本份征兆最清楚:`2608.16798` 与 `2608.13900` 两个不同 id 拿到完全相同的 52,630 字节（HF 页面 HTML），`2608.16859` 返 217 字节（标题是 `deltas.svg`）。** ⭐ **只有 `2608.13417` 拿到了真 markdown。**
3. ⚠️ **ClawGym II 的 arXiv HTML 里一张图都没有**（`img src` 全空），故图 1 是**从 PDF 第 6 页渲染**的（降级链第四级）。⭐ 图中「Main SP / Subagent SP / Compaction SP」的 **SP 我未在正文找到展开定义**，⭐ 但正文明确说「Context compaction or subagent execution may start a new segment」，与图上三支分叉对应 —— **我在正文只描述分支类型，不断言 SP 的缩写含义。**
4. ⭐⭐ **本份明确标为「我的推断/归纳」的地方:** 「ClawGym II 与 SKILLER 构成对称互补（两个方向的过拟合）」；「路由的三个层次与收益随层次上移」；「五篇收敛到 append-only + provenance 这个工程直觉」；「HarnessEval-W 的 evidence tree 可抵抗修辞操控」；「异步系统的完成信号不等于数据完整是一般模式」；「模型基本没有在做算力分配」。
5. ⚠️ **两处我明确不采纳原文推论:** ① Modular Cognitive Architecture 的「modularity may be a fundamental property of intelligent systems」—— **两类系统的收敛不足以推出必然性**，我只记观察 ② Agentic Transaction 的「74.6 vs 74.2 证明 harness 设计胜过模型 scaling」—— **0.4 分的差距太薄。**
6. ⚠️ **AWS/Reddit/tech-blogs 的三天空缺我只诊断到「六个 cron 都还在」这一层**，未进一步排查（那需要看 cron 执行日志，超出本任务范围）。
7. **图片 3 张:** ClawGym II 的 Figure 1（PDF 第 6 页渲染）+ Agentic Transaction 的 `example.png` 与 `data-agent-v2.png`（arXiv HTML v1）。
8. ⚠️ **入库状态见 commit message。**

#### 与本仓库 AWS 抓取问题的类比（原笔记趋势 §5）

> ⭐⭐⭐ **ClawGym II §3.4 的「Complete Trajectory Capture via Settling」与我这周在 AWS 那边刚踩的「回填」完全同构:**
>
> | | 我的 AWS 案例 | ⭐ **ClawGym II** |
> |---|---|---|
> | 现象 | feed 会补发旧时间戳条目 | harness 异步执行、后台重试，**请求完成不等于记录写完** |
> | 后果 | 固定 24h 窗口 → **16.8% 的公告从未进过任何 digest** | 立即收集 → **不完整轨迹进训练** |
> | 对策 | 24h 主窗口 + 96h 补录 + 按 link 去重 | ⭐ **等记录数在若干次检查间不变且无 pending，靠固定超时兜底** |
>
> ⭐⭐⭐ **含义：那不是我的抓取脚本特有的问题，而是「异步系统的完成信号不等于数据完整」这个一般模式。** ⭐⭐ **而 ClawGym II 的对策（等状态稳定）比我的（放宽回看窗口）更主动 —— 我的做法是「事后多捞几天」，它的做法是「当场等到稳定」。⭐ 前者适用于我不控制上游的情形，后者适用于我能观测 pending 状态的情形。**
- ⭐⭐ **另外 §3.4 的 Buffered Pseudo-Streaming Parsing 给我的 harness 主线加了一个最微观的实例：增量解析器会在模型答对的情况下提前截断工具调用** ⟹ ⭐ **连解析器的实现细节都会污染模型评分，这是「报模型分数不写 harness 等于没报」目前最小粒度的证据。**

#### 原笔记的 Open Questions

1. ⭐⭐⭐ **HF/Reddit/tech-blogs 三个 digest 在 08-15～08-17 空缺的原因是什么？** ⭐ `CronList` 显示六个任务都在，AWS 那条（09:04）活着而另外三条（07:57/17:41/08:13/08:22）都没产出。⚠️ **我无法从产出区分「触发了而会话没完成」与「没触发」。** ⭐⭐ **而这条最值得做的动作是:给每个 digest 的 cron 加一个「即便无内容也写一行心跳」的产物**，让「没跑」与「跑了但没内容」在事后可区分 —— **这正是我这周刚写进 CLAUDE.md 的那条判据（会静默的失败必须变成硬失败）在 cron 层的应用，而我此前只把它应用在了抓取层。**
2. ⭐⭐⭐ **ClawGym II 的「white→black 只保留约 29% 增益」这个比例在其他 harness 对上是多少？** ⭐ 它只测了 white-box AgentLoop → OpenClaw 一个方向的一对。⭐⭐ **若这个比例稳定在 30% 左右，那它就是「harness 特有交互模式占比」的一个可用估计，对「该为哪个 harness 训模型」这类决策直接有用。**
3. ⭐⭐ **mix-harness training 的具体数字是多少？** ⭐ 论文只给了定性表述（「matches or slightly outperforms」）+ Figure 4，而我没拿到图里的数值。⚠️ **且 mix-harness 从无 cold-start 起而单 harness 那些可能用了 cold-start ⟹ 这个对比是否匹配我不确定。**
4. ⭐⭐ **Agentic Transaction 的 GLM 行为什么成本是 $0.61 而 Claude Code 只有 $0.12（5×），但 token 数只差 1.27×？** ⚠️ 论文未解释，我也没有解释。⭐ **这类未解释的成本异常正落在我这两周那条「成本口径」主线上（现有三个维度：自算 vs 报价 / 单价比值 vs 实测 / 缓存命中 50×），而这可能是第四个。**
5. ⭐⭐ **HarnessEval-W 的 evidence tree 真的能抵抗「修辞操控评审」吗？** ⭐ 我在正文提出这个推断，⚠️ **但论文没有把 evidence tree 说成抗操控机制，而「可检查」不等于「有人真的去检查」。** ⭐ **可检验的做法：对 evidence tree 做一次 08-14 那篇「修辞如何 reward-hack AI 评审」式的双向改写实验。**
6. ⭐ **R³-Bench 的「equal-allocation 打败模型自己的分配」在 agentic 设定下也成立吗？** ⭐ 摘要说那是「moderate tool-free pressure」下的结果，而强 agentic 压力下的结论是「至少一个固定调度器在九格里的六格超过 contest mean」—— ⭐ 措辞更弱，⚠️ 我需要读正文才能判断差别有多大。
7. ⭐ **08-14 桶的 31 篇是最终值吗？** ⭐ 它的四个读数是 3 → 11 → 24 → 31（第四个在四天后）。⚠️ **按我这周刚写进 CLAUDE.md 的判据（关于某一天完整性的断言必须隔天复核），31 也只是「截至 08-18 的观测」。**

</details>
