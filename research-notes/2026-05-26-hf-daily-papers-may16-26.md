# HF 每日论文 · 5 月 16 日–26 日：把 agent 的「技能文档」当模型来训练

- **Date:** 2026-05-26
- **Tags:** #hf-daily-papers #weekly-digest #agent-harness #skill-optimization #rlvr #autoresearch #unified-multimodal #linear-attention

> 本份覆盖 2026-05-16 至 05-26 进入 Hugging Face Daily Papers 的论文，从中挑出 24 篇按主题整理，精读 2 篇（SkillOpt、Code as Agent Harness），另有 RLVR 机制三篇和 AutoResearchClaw 写得更细。

## 今天看什么

- **给 agent 写的技能说明书，可以像训练模型一样迭代优化。** [SkillOpt](https://huggingface.co/papers/2605.23904)（162▲）给技能编辑加上「学习率」「验证集把关」「动量」，在 52 个模型×基准×运行环境组合上全部最好或并列最好。GPT-5.5 做表格任务从 41.8 分涨到 80.7 分。**最值得读。**
- **「agent harness」有了第一篇系统综述。** [Code as Agent Harness](https://huggingface.co/papers/2605.18747)（109▲）把模型外面那层工具、沙箱、记忆、校验、权限的软件统称为 harness，并整理出三层框架和 7 个开放问题。
- **三篇论文同时拆开了 RLVR 的内部机制。** [DelTA](https://huggingface.co/papers/2605.21467)（200▲）、[AntiSD](https://huggingface.co/papers/2605.11609)（191▲）、[Rank-1](https://huggingface.co/papers/2605.21468)（48▲）分别从 token 梯度、自蒸馏偏差、权重轨迹三个角度解释 RLVR 为什么有效、哪里会失效。
- **文档问答「答对但引错」很普遍。** [CiteVQA](https://huggingface.co/papers/2605.12882)（266▲，本期最高）量化了这个问题：最强系统引用正确率 76.0，最强开源系统只有 22.5。
- **很多多模态模型的「听懂声音」其实是看画面猜的。** [When Vision Speaks for Sound](https://huggingface.co/papers/2605.16403)（147▲）用改音轨的反事实测试戳穿了这一点，1 万条样本的对齐数据能修复 28 个百分点。

## 论文总览（精选 24 篇）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Code as Agent Harness](https://huggingface.co/papers/2605.18747)（2605.18747） | 60 多页综述，把代码当作 agent 的底座，三层框架 + 7 个开放问题 | 109 |
| 2 | [SkillOpt](https://huggingface.co/papers/2605.23904)（2605.23904） | 把技能文档编辑当训练，52/52 组合最好；GPT-5.5 表格任务 41.8→80.7 | 162 |
| 3 | [DelTA](https://huggingface.co/papers/2605.21467)（2605.21467） | RLVR 更新等价于 token 梯度上的线性判别器；数学平均分 +3.26 / +2.62 | 200 |
| 4 | [AutoResearchClaw](https://huggingface.co/papers/2605.20025)（2605.20025） | 多 agent 辩论 + 失败自愈的自动科研系统，比 AI Scientist v2 高 54.7% | 182 |
| 5 | [AntiSD](https://huggingface.co/papers/2605.11609)（2605.11609） | 解释自蒸馏为何在数学上失败，反向做后少用 2–10 倍步数，最多 +11.5 分 | 191 |
| 6 | [SkillsVote](https://huggingface.co/papers/2605.18401)（2605.18401） | 管理百万级开源技能的采集、推荐、演化；Terminal-Bench 2.0 +7.9pp | 125 |
| 7 | [Rank-1 RLVR Extrapolation](https://huggingface.co/papers/2605.21468)（2605.21468） | RLVR 的权重变化基本是秩 1，可提前外推 | 48 |
| 8 | [Video2GUI / WildGUI](https://huggingface.co/papers/2605.14747)（2605.14747） | 从 5 亿条视频元数据里挖出 1200 万条 GUI 操作轨迹 | 143 |
| 9 | [RTPurbo](https://huggingface.co/papers/2605.16928)（2605.16928） | 只有少数注意力头需要全长上下文，几百步训练即可稀疏化 | 89 |
| 10 | [ACC](https://huggingface.co/papers/2605.21850)（2605.21850） | 把 agent 轨迹直接编成长上下文问答训练数据 | 57 |
| 11 | [When Vision Speaks for Sound](https://huggingface.co/papers/2605.16403)（2605.16403） | 多模态模型靠画面猜声音；1 万样本修复 +28pp | 147 |
| 12 | [CHI-Bench](https://huggingface.co/papers/2605.16679)（2605.16679） | 长流程、规则密集的医疗工作流基准，前沿模型在长程合规上崩 | 52 |
| 13 | [HarnessAudit](https://huggingface.co/papers/2605.14271)（2605.14271） | 按轨迹审计 harness 安全，210 个任务、8 个领域 | 54 |
| 14 | [CiteVQA / SAA](https://huggingface.co/papers/2605.12882)（2605.12882） | 文档问答「答对但引错」，最强 76.0、开源最强 22.5 | 266 |
| 15 | [LongLive-2.0](https://huggingface.co/papers/2605.18739)（2605.18739） | 原生 NVFP4 的长视频训练和推理栈 | 109 |
| 16 | [MIGA](https://huggingface.co/papers/2605.18233)（2605.18233） | 免训练长视频生成，修正 FIFO-diffusion 训练/推理不一致 | 89 |
| 17 | [Lens](https://huggingface.co/papers/2605.21573)（2605.21573） | 3.8B 文生图模型，用 Z-Image 19.3% 的算力达到相当水平 | 90 |
| 18 | [Lance](https://huggingface.co/papers/2605.18678)（2605.18678） | 轻量统一多模态模型，图像和视频的理解、生成、编辑 | 74 |
| 19 | [LatentOmni](https://huggingface.co/papers/2605.22012)（2605.22012） | 用潜空间思维链代替文字思维链做视听推理 | 43 |
| 20 | [Toto 2.0](https://huggingface.co/papers/2605.20119)（2605.20119） | 4M 到 2.5B 同一配方的时序基础模型，三个基准最好 | 36 |
| 21 | [Gated DeltaNet-2](https://huggingface.co/papers/2605.22791)（2605.22791） | 线性注意力里把「擦除」和「写入」分开按通道控制 | 25 |
| 22 | [HRM-Text](https://huggingface.co/papers/2605.20613)（2605.20613） | 用分层循环模型替代 Transformer 做预训练 | 50 |
| 23 | [AI Reviewer Limits](https://huggingface.co/papers/2605.20668)（2605.20668） | 45 位专家审阅 AI 给 Nature 系论文写的评审 | 11 |
| 24 | [PhysBrain 1.0](https://huggingface.co/papers/2605.15298)（2605.15298） | 把第一人称视频转成物理常识问答，给机器人当先验 | 141 |

## 精读 1：把技能文档当模型来训练（SkillOpt，2605.23904，162▲）

**一句话**：SkillOpt 把「改 agent 的技能说明文档」变成一个有学习率、验证集、负样本和动量的训练过程，在 6 个基准、7 个模型、3 种运行环境的 52 个组合上全部最好或并列最好。

**它要解决什么问题**：技能（skill）是给 agent 的一份操作说明，相当于它的「适配层」。闭源前沿模型改不了权重，开源模型改权重又贵；手写或让模型一次性写出的技能文档又很脆弱。作者的想法是：既然技能文档决定了 agent 的表现，那它本身就该是一个可以被训练的对象。

**怎么做的**：

1. 目标模型带着当前技能文档去做任务，留下轨迹。
2. 一个前沿「优化器模型」读这些轨迹，提出增、删、改的编辑。
3. 留出的验证集当门卫：只有能提高验证分的编辑才被接受；被拒绝的编辑存进一个缓冲区，作为「别这么改」的反面证据。
4. 每轮之间再做一次慢速汇总（类似动量），累积稳定的改进方向。最终产物是一个 300–2000 token 的 `best_skill.md`。

![图 1：SkillOpt 的主循环](2026-05-26-hf-daily-papers-may16-26/skillopt-fig2.png)
*这张图看什么：左边是目标模型执行任务，中间是优化器把轨迹变成编辑，右边的验证门只放行能涨分的编辑，被拒的编辑回流成负反馈（来源：arXiv 2605.23904 Fig. 1）。*

深度学习的概念在这里是真的被「搬」过来用，不只是比喻：

| 深度学习概念 | 在 SkillOpt 里对应什么 |
|---|---|
| 批大小 | 每次编辑参考多少条轨迹，控制证据的噪声 |
| 学习率 | 一次编辑允许离上一版多远（文字改动预算），按轮次调度 |
| 验证集 | 留出的选择集，决定编辑是否被接受 |
| 负样本 / 动量 | 被拒编辑缓冲区 / 跨轮次的慢速汇总 |

**结果**（GPT-5.5，直接对话模式，无技能 → SkillOpt）：

| 基准 | 无技能 | SkillOpt |
|---|---|---|
| SpreadsheetBench（表格操作） | 41.8 | 80.7 |
| OfficeQA（办公文档问答） | 33.1 | 72.1 |
| LiveMathematicianBench（数学） | 37.6 | 66.9 |
| SearchQA（搜索问答） | 77.7 | 87.3 |
| ALFWorld（文字版家务任务） | 83.6 | 95.5 |

这五项加上 DocVQA（78.8→91.2），平均提升 23.5 分。更有说服力的是和其他技能优化方法比：比每个组合里最强的基线（人写的、一次性生成的、Trace2Skill、TextGrad、GEPA、EvoSkill）平均还高 5.4 分。在 Codex 环境里比无技能高 24.8、比 EvoSkill 高 14.0；在 Claude Code 环境里比无技能高 19.1、比 EvoSkill 高 3.2。

技能还能迁移：在 GPT-5.4 上训的表格技能，所有更小的 GPT 版本都受益；在 Codex 里训的表格技能拿到 Claude Code 里用，涨了 59.7 分；OlympiadBench 上训的技能对 Omni-MATH 也有正收益。

![图 2：SkillOpt 的消融实验](2026-05-26-hf-daily-papers-may16-26/skillopt-fig3.png)
*这张图看什么：限制每次改动幅度比放任重写好；验证门挡住了有害编辑的累积；被拒编辑变成负反馈有用；慢速汇总不会让技能文档越写越长（来源：arXiv 2605.23904 Fig. 3）。*

**要打折扣的地方**：

- 优化器本身是前沿模型，训练一份技能的调用成本原笔记没有记录。
- 「学习率」目前要手动调，作者没有给出自适应方案。
- 验证集和测试集来自同一基准，技能是否会过拟合到基准的出题方式，需要看迁移实验之外的证据。

**对我们有什么用**：我们自己维护的 agent 技能和提示词可以照这个思路管：留一份验证集，每次修改都要过验证门，被否决的修改记下来。产物是一份可审计、可版本控制的 markdown 文件，和 Anthropic 的 Skills 框架思路一致。

同期的 [SkillsVote](https://huggingface.co/papers/2605.18401)（2605.18401）是互补的另一半：SkillOpt 解决「怎么训好一个技能」，SkillsVote 解决「怎么管理百万级开源技能」（采集、推荐、演化）。离线演化让 GPT-5.2 在 Terminal-Bench 2.0 上涨 7.9 个百分点，在线方式在 SWE-Bench Pro 上涨 2.6 个百分点。

## 精读 2：agent 外面那层软件，第一次有了系统综述（Code as Agent Harness，伊利诺伊 / Meta / 斯坦福，2605.18747，109▲）

**一句话**：这篇 60 多页、30 多位作者的综述把「围绕大模型的工具、API、沙箱、记忆、校验器、权限边界、执行循环、反馈通道」统称为 agent harness，认为代码是这一层的底座，并整理出三层框架和 7 个开放问题。

**它要解决什么问题**：在长时间运行的 agent 系统里，瓶颈不只是模型会不会推理，还在于能不能可靠地把模型输出接到长期动作和持久状态上。过去一年关于 agent skills、agent loop、上下文压缩、工具注册、harness 审计的论文和工程文档很分散。作者引用了 Anthropic、OpenAI、LangChain 等同期的 harness 工程文档（如 lee2026metaharness、lou2026autoharness、anthropic2025longrunning、lopopolo2026harnessengineering、openai2026harnessengineering、langchainanatomyharness2026），把它们放进同一个坐标系。

**怎么做的**：按三层组织。

1. **接口层（第 2 节）**：代码是模型和环境之间最小的接口。代码可以用来推理（把推理交给程序、形式化验证），用来行动（选技能、生成程序化策略、终身积累代码技能），也可以用来描述环境（结构化世界表示、执行轨迹、可验证的评测环境）。
2. **机制层（第 3 节）**：保证长任务可靠的几类机制：规划（线性拆解、基于结构、基于搜索、基于编排）；记忆与上下文工程（工作记忆、经验记忆、长期记忆、上下文压缩和状态外置）；工具使用；「计划-执行-验证」循环（沙箱执行、确定性检查器）；以及 harness 的自适应优化（深度遥测、演化 agent、受控修改）。
3. **扩展层（第 4 节）**：从单 agent 到多 agent：角色分工（经理、规划、编码、审查、测试），协作方式（结对、修复、辩论、红队），工作流拓扑（集中式、分布式、流式）。

![图 3：三层分类法总览](2026-05-26-hf-daily-papers-may16-26/code-as-harness-fig1.png)
*这张图看什么：从内到外依次是接口（推理/行动/环境）、机制（规划/记忆/工具/控制/优化）、扩展（多 agent），全文按这个顺序展开（来源：arXiv 2605.18747 Fig. 1）。*

![图 4：harness 接口做什么](2026-05-26-hf-daily-papers-may16-26/code-as-harness-fig2.png)
*这张图看什么：模型的输出经过 harness 被转换成可执行程序、工具调用、状态记录和反馈轨迹，再回到模型（来源：arXiv 2605.18747 Fig. 2）。*

![图 5：接口三种角色的时间线](2026-05-26-hf-daily-papers-may16-26/code-as-harness-fig3.png)
*这张图看什么：按时间排开的代表工作，2025–2026 年可以看到从「程序是工具」到「程序是底座」的转变（来源：arXiv 2605.18747 Fig. 3）。*

**结果**（综述的 7 个开放问题，第 5.2 节）：

| 开放问题 | 要点 |
|---|---|
| harness 级评估 | 只看最终成功率不够，需要按轨迹评估 |
| 超越可执行反馈的语义验证 | 编译通过、测试通过不等于语义正确 |
| 不退步的自我演化 | harness 改自己时必须有回归保护 |
| 多 agent 共享状态 | 需要类似数据库事务的语义和冲突解决 |
| 人在回路 / 多模态 / harness 工程方法论 | 人工监督应作为一等状态；视觉音频如何接入；harness 工程需要自己的科学方法 |

本期好几篇论文正好对上这些问题：[HarnessAudit](https://huggingface.co/papers/2605.14271)（2605.14271）对应按轨迹评估；[EnvFactory](https://huggingface.co/papers/2605.18703)（2605.18703）对应自适应优化；[ACC](https://huggingface.co/papers/2605.21850)（2605.21850）对应「把轨迹当训练数据」；SkillOpt、SkillsVote 对应演化 agent；上一期的 AstraFlow（2605.15565）对应多 agent 编排。

**要打折扣的地方**：

- 这是综述，没有新实验；分类法本身是作者的组织方式，不是共识。
- 大量引用的是工程博客和文档，不是同行评审工作。

**对我们有什么用**：做 agent 评估和工程时，可以拿这套三层框架当检查清单，尤其是第 1、3 个开放问题（按轨迹评估、改 harness 时防退步）。论文配套的论文列表：[Github](https://github.com/YennNing/Awesome-Code-as-Agent-Harness-Papers)。

## 另外值得细看

### RLVR 为什么有效：三篇从三个角度拆机制

RLVR（reinforcement learning with verifiable rewards，用可自动判对错的奖励做强化学习）是这一年推理模型的主力训练方法，但一直是「有效但说不清为什么」。这一期有三篇同时去拆它。

**[DelTA](https://huggingface.co/papers/2605.21467)（2605.21467，200▲）**：作者证明，标准的序列级 RLVR 更新实际上隐含了一个 token 级的决策规则：一个候选 token 的概率升还是降，取决于它的梯度更接近「正样本中心」还是「负样本中心」。也就是说，RLVR 更新是 token 梯度空间里的一个隐式线性判别器。问题在于这两个中心被高频的共享 token（格式符号、连接词）主导，真正有区分力的方向被稀释。DelTA 给每个 token 梯度估一个权重，放大区分力强的方向、压低共享方向。

![图 6：DelTA 方法示意](2026-05-26-hf-daily-papers-may16-26/delta-fig2.png)
*这张图看什么：从左到右四步：收集每个 token 的梯度；按正负回答算出两个中心，中间重叠的灰色区域就是共享 token；给远离对侧中心的 token 高权重、重叠区的低权重；反复迭代，让两个中心只由有区分力的 token 决定（来源：arXiv 2605.21467 Fig. 2）。*

原笔记记录的训练过程是：DAPO 的奖励到顶后开始下滑，DelTA 持续上升；DelTA 的回答一直保持较长、熵更低。在 7 个数学基准上，Qwen3-8B-Base 的平均分从最强基线的 25.14 涨到 28.40（+3.26），Qwen3-14B-Base 涨 2.62。在代码生成、Olmo3-7B-Base 和领域外任务上同样有效。DAPO 训练会让回答变短、熵变高，DelTA 则在没有长度奖励的情况下也保持了长推理行为。

**[AntiSD](https://huggingface.co/papers/2605.11609)（2605.11609，191▲）**：在线自蒸馏的做法是让学生模型向「看到了额外提示（比如已验证的解或反馈）的自己」学习。作者用 PMI（点互信息）分析发现，在数学上，额外提示让教师对「已经被答案蕴含的 token」（结构连接词、可验证的结论）更有把握，却对推动多步探索的「犹豫 token」（Wait、Let、Maybe）更没把握。结果是自蒸馏把模型的探索行为抹掉了。AntiSD 反其道而行：增大而不是缩小师生差异，并在教师熵塌掉后用一个门把这一项关掉。可以直接替换默认的自蒸馏。

![图 7：AntiSD 的思路](2026-05-26-hf-daily-papers-may16-26/asd-fig1.png)
*这张图看什么：带特权上下文的教师在 Wait / Let / Maybe 这类词上反而降低了置信度，普通自蒸馏会把这个偏差传给学生，AntiSD 反向操作来纠正（来源：arXiv 2605.11609 Fig. 1）。*

在 4B 到 30B 的 5 个模型上，达到 GRPO 基线准确率所需的训练步数少 2–10 倍，最终准确率最多高 11.5 分。

**[Rank-1 RLVR Extrapolation](https://huggingface.co/papers/2605.21468)（2605.21468，48▲）**：RLVR 训练中权重的变化轨迹基本由一个秩 1 方向主导，而且很好预测。下游性能的大部分增益能被参数变化的秩 1 近似抓住，因此可以用很少的训练步外推出完整训练后的位置。

三篇合起来看：DelTA 讲更新方向（token 梯度空间），AntiSD 讲自蒸馏的置信偏差（PMI），Rank-1 讲参数轨迹（权重空间）。RLVR 正在从「能用但说不清」走向「能解释、能干预、能外推」。

### AutoResearchClaw：自动科研系统，比 AI Scientist v2 高 54.7%（2605.20025，182▲）

**一句话**：AutoResearchClaw 用五个机制把线性的自动写论文流程改成可迭代的研究系统，在 25 个主题的 ARC-Bench 实验阶段上比 AI Scientist v2 高 54.7%。

AI Scientist v2 是 2025 年能自动写完整论文的代表工作，但它是一条直线：单 agent、一失败就终止、不跨次运行积累经验。AutoResearchClaw 加了五样东西：

1. 结构化的多 agent 辩论，用于提出假设和分析结果，减少单 agent 偏见；
2. 能自我修复的执行器，加上「转向/精修」决策环，把实验失败变成信息而不是终点；
3. 可核验的结果报告，防止编造数字和幻觉引用（这是 AI Scientist v2 最受批评的地方）；
4. 7 种人在回路的介入模式，从完全自治到逐步监督；
5. 跨运行的演化，把过去的错误变成以后的防护。

最有意思的发现来自人在回路的消融：**在少数关键决策点精准介入，稳定好于完全自治，也好于全程逐步监督。** 同期相关工作：[AI for Auto-Research 路线图](https://huggingface.co/papers/2605.18661)（2605.18661）警告前沿模型仍会编造结果、漏掉错误、误判新颖性；[SciAtlas](https://huggingface.co/papers/2605.22878)（2605.22878）是大规模科学知识图谱；[AutoResearch AI](https://huggingface.co/papers/2605.23204)（2605.23204）是另一个端到端系统；[AI Reviewer Limits](https://huggingface.co/papers/2605.20668)（2605.20668）请 45 位专家审阅 AI 给 Nature 系论文写的评审，是第一份大规模的 AI 审稿实证研究。

## 其余论文

### 多模态与视频

- **[When Vision Speaks for Sound](https://huggingface.co/papers/2605.16403)**（2605.16403，147▲）：能看视频的多模态大模型（包括闭源的 GPT / Gemini 和开源全模态模型）所谓「听懂音频」，常常只是从画面推断声音，作者称为「视听版聪明的汉斯效应」（Clever Hans 是一匹靠观察人的表情「算数」的马）。他们的 Thud 测试框架用三种反事实改音轨来戳穿：Shift（错开时间，测同步）、Mute（静音，测有没有声音）、Swap（换音轨，测音画一致）。修复方法分两步：先用干预得到的偏好对教模型真正核对音频，再用事件级的普通视频偏好数据防过拟合。1 万条样本让三个维度平均涨 28 个百分点，普通视频和视听问答基准也略有提升。

  ![图 8：视听版「聪明的汉斯」](2026-05-26-hf-daily-papers-may16-26/vision-sound-fig1.png)
  *这张图看什么：模型看起来「理解了声音」，但改掉音轨后答案不变，说明它是在看画面猜（来源：arXiv 2605.16403 Fig. 1）。*

- **[CiteVQA / SAA](https://huggingface.co/papers/2605.12882)**（2605.12882，266▲，本期最高）：第一次系统量化文档智能里的「归因幻觉」，即答案对了但引用的出处错了。最强系统 SAA 的得分只有 76.0，最强开源系统只有 22.5。
- **[Video2GUI / WildGUI](https://huggingface.co/papers/2605.14747)**（2605.14747，143▲）：从 5 亿条视频元数据中自动提取软件操作教程，构建了 1200 万条 GUI 操作轨迹，覆盖 1500 多个应用。用它预训练 Qwen2.5-VL、Mimo-VL 提升 5–20%，缓解了 GUI agent 的数据稀缺。
- **[PhysBrain 1.0](https://huggingface.co/papers/2605.15298)**（2605.15298，141▲）：把人类第一人称视频转成结构化的物理常识问答，作为机器人适应新任务前的先验。
- **[Lance](https://huggingface.co/papers/2605.18678)**（2605.18678）：双流 MoT（按模态分流的 Transformer）结构的轻量统一模型，覆盖图像和视频的理解、生成、编辑。
- **[LatentOmni](https://huggingface.co/papers/2605.22012)**（2605.22012）：文字思维链会把连续的视听信号压扁，改在潜空间里做思维链，恢复对时间点的定位。
- **[LongLive-2.0](https://huggingface.co/papers/2605.18739)**（2605.18739）：原生 NVFP4（4 位浮点）的长视频训练和推理全栈，用均衡的序列并行和 W4A4 推理，不再依赖 ODE 初始化加 DMD 蒸馏。
- **[MIGA](https://huggingface.co/papers/2605.18233)**（2605.18233）：免训练的长视频生成，修正 FIFO-diffusion 训练和推理不一致的问题，并用自我反思和长程引导两种方式增强一致性。
- **[Lens](https://huggingface.co/papers/2605.21573)**（2605.21573）：3.8B 文生图模型，通过提高数据信息密度和设计训练曲线，只用 Z-Image 19.3% 的算力达到相当或更好的效果。

### agent 安全、医疗与训练数据

- **[HarnessAudit](https://huggingface.co/papers/2605.14271)**（2605.14271）：按轨迹审计 harness 的边界合规、执行保真和系统稳定性。210 个任务、8 个领域、10 种配置，漏洞集中在多 agent 配置上。
- **[CHI-Bench](https://huggingface.co/papers/2605.16679)**（2605.16679）：端到端、长流程、规则密集的医疗工作流基准，前沿模型在长程合规上大面积失败。
- **[ACC](https://huggingface.co/papers/2605.21850)**（2605.21850）：把 agent 轨迹直接「编译」成长上下文问答对。普通 SFT 不会监督工具返回的内容，ACC 补上了这块盲区。

### 效率与架构

- **[RTPurbo](https://huggingface.co/papers/2605.16928)**（2605.16928）：全注意力模型本身就是稀疏的，只有少数「检索头」需要完整的 KV 缓存，其余头用 16 维的索引器加动态 top-p 选择。只要几百步训练就能完成转换。
- **[Gated DeltaNet-2](https://huggingface.co/papers/2605.22791)**（2605.22791）：线性注意力里，「擦除旧信息」和「写入新信息」应该分开控制，一个标量门不够，需要每个通道单独的擦除门和写入门。
- **[HRM-Text](https://huggingface.co/papers/2605.20613)**（2605.20613）：受大脑额顶环路多时间尺度处理启发，用分层循环模型替代标准 Transformer 做预训练。
- **[Toto 2.0](https://huggingface.co/papers/2605.20119)**（2605.20119）：从 4M 到 2.5B 参数用同一套配方训练的时序基础模型，在 BOOM、GIFT-Eval、TIME 三个基准上最好。对金融时序预测值得关注。

## 本期观察

**「agent = 模型 + harness + 技能」的分层正在固定下来。** 综述给了框架，HarnessAudit 管安全，ACC 把轨迹变成训练数据，SkillOpt 和 SkillsVote 把技能当训练对象，EnvFactory 自动合成可执行环境。综述同时引用了 Anthropic、OpenAI、LangChain、Codex、Claude Code 的工程文档，说明这件事学术界和工业界在同步推进。

**多模态评测开始「打假」。** CiteVQA 发现答对但引错，When Vision Speaks for Sound 发现靠画面猜声音，HarnessAudit 发现多 agent 配置的隐性安全问题。三篇的共同点是只看最终答案对不对会高估能力，下一步的评测要看轨迹、看出处、做反事实干预。

**RLVR 有了机制层面的解释。** DelTA、AntiSD、Rank-1 各自给出了可以动手的干预点（重新加权 token 梯度、反转自蒸馏方向、秩 1 外推）。这和当年 DPO/RLHF 经历的「理论补课」相似，后续很可能出现基于这些发现的新训练方法。

## 值得追的问题

1. 综述提出的「不退步的自我演化」怎么落地？SkillOpt 用验证门和被拒缓冲区做了技能级的回归保护，但整个 harness（工具注册、权限、沙箱）的回归保护还没有标准做法。
2. DelTA、AntiSD、Rank-1 分别作用在 token、回答、参数三个粒度，理论上互不冲突，能否合成一个统一的 RLVR 改进方法？
3. SkillOpt 的「文字学习率」能否像 AdamW 那样自适应？
4. 「靠一种模态猜另一种模态」是否也存在于文本-视觉、文本-代码的对齐里？
5. AutoResearchClaw 的 7 种介入模式里，哪几个决策点最关键？论文给了消融，但还没有通用配方。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2605.18747](https://arxiv.org/abs/2605.18747) | Code as Agent Harness |
| [2605.23904](https://arxiv.org/abs/2605.23904) | SkillOpt |
| [2605.21467](https://arxiv.org/abs/2605.21467) | DelTA |
| [2605.11609](https://arxiv.org/abs/2605.11609) | AntiSD (Anti-Self-Distillation) |
| [2605.20025](https://arxiv.org/abs/2605.20025) | AutoResearchClaw |
| [2605.18401](https://arxiv.org/abs/2605.18401) | SkillsVote |
| [2605.14271](https://arxiv.org/abs/2605.14271) | HarnessAudit |
| [2605.12882](https://arxiv.org/abs/2605.12882) | CiteVQA |
| [2605.16403](https://arxiv.org/abs/2605.16403) | When Vision Speaks for Sound |
| [2605.14747](https://arxiv.org/abs/2605.14747) | Video2GUI |
| [2605.18678](https://arxiv.org/abs/2605.18678) | Lance |
| [2605.20119](https://arxiv.org/abs/2605.20119) | Toto 2.0 |
| [2605.22791](https://arxiv.org/abs/2605.22791) | Gated DeltaNet-2 |
| [2605.18739](https://arxiv.org/abs/2605.18739) | LongLive-2.0 |
| [2605.20668](https://arxiv.org/abs/2605.20668) | AI Reviewer Limits |

其余论文的 arXiv id 见总览表。数据来源：[HF Daily Papers (recent)](https://huggingface.co/papers)。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取范围

- 覆盖 2026-05-16 至 05-26 共 11 天的 HF Daily Papers feed；5/16、5/17、5/23、5/24 周末未返回新条目，实际有效日期 7 天。
- 按 `submittedOnDailyAt` 去重统计共 270 余篇，精选 24 篇按 6 个主题归类；原版对 Code as Agent Harness、SkillOpt、DelTA / AntiSD、AutoResearchClaw 四组做了深度解读。
- 与上一期 `2026-05-15-hf-daily-papers-may8-15.md` 衔接，已剔除重复论文。
- 本份没有保存抓取快照，无法跑 `hf_digest_verify.py`；改写后用保留性检查确认链接、图片、arXiv id 未丢失。

#### 改写说明（2026-12-15）

- 按 WRITING_GUIDE 改写：结论先行，总览表改为 `| # | 论文 | 一句话 | ▲ |`（▲ 沿用原表 Upvotes 列），精读收为 SkillOpt 与 Code as Agent Harness 两篇，RLVR 三篇与 AutoResearchClaw 放进「另外值得细看」。
- 原文的推断性说法已删或改弱：「2026 年第一篇」把 harness 作为子领域的综述、「52/52 几乎宣告技能优化是默认配置」、「6–12 个月内会出现下一代 RL 方法」、「半自治优于全自治是经验定律」。
- DelTA 表中 Qwen3-14B 原文只有增量 +2.62，没有基线和绝对分，正文只写增量。
- `delta-fig2.png` 原图注写的是「训练动力学」，打开图片核对后它其实是方法示意图（Fig. 2 四步流程），已改正图注；训练动力学的描述保留在正文。
- 原文目录里的 `skillopt-fig1.png` 只有约 6.6KB，原文未引用，改写后也未引用。

</details>
