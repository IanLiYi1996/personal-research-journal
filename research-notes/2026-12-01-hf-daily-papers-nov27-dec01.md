# HF 每日论文 · 11/27–12/01：好几个「头条提升」拆开一看，原因都不是方法名说的那个

> **Date**: 2026-12-01 · **Tags**: #hf-daily-papers #harness #on-policy-distillation #RSI #world-model #evaluation
>
> 本份覆盖 11-27 到 12-01 新进 Hugging Face Daily Papers 的论文，选 34 篇。

## 今天看什么

- **「特权教师」蒸馏的提升，可能只是把模型的「思考开关」拨开了。** [Privileged Teachers Were Never About Teaching Knowledge](https://huggingface.co/papers/2611.38946) 发现：给教师一份**随便抄来的无关解答**，效果和给真解答差不多。真正被改变的是 wait / but / check 这类「想一想」的词。**最值得读。**
- **改进 agent 框架时，难点不在「修好更多题」，而在「别弄坏原来会的题」。** [TransHarness](https://huggingface.co/papers/2611.33757) 把净提升拆成「修好的」和「弄坏的」：四种方法修好的比例几乎一样，差别全在弄坏了多少。
- **「直接改另一个模型的权重让它变聪明」这件事，两篇论文独立审计后都打了折扣。** [Steering Out of the Loop](https://huggingface.co/papers/2611.38097) 发现单纯关掉 thinking 模式就能拿回 93% 的提升；[Edits Without Abilities](https://huggingface.co/papers/2611.39858) 发现编辑只能改「怎么写」，补不了模型本来不会的技能。
- **循环复用参数的 MoE，复用本身几乎没带来好处。** [LoopTitan](https://huggingface.co/papers/2611.34821) 用严格对照证明：提升来自网络形状和优化器设置，而且预注册了预测、公开了 17 个模型。
- **换 harness 平均起来没差别，但具体到某个模型差别很大。** [MultiVerse](https://huggingface.co/papers/2611.37957)（Google DeepMind）测了 12 个模型 × 5 个 harness。

> 术语：**harness** 指包在模型外面的那一层执行框架（提示词、工具调用、循环与重试逻辑），比如 OpenCode、Mini-SWE。**OPD**（on-policy distillation）指让学生模型在自己生成的回答上向教师学习。

## 论文总览

1–25 按 upvote 排序，26–34 是因主题相关而补选的低 upvote 论文。

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Eidetic Code World Model](https://huggingface.co/papers/2611.28878) | 世界模型离开视野 60 秒再回来，场景还能保持一致 | 65 |
| 2 | [Native Scalable Memory Models with Transformers](https://huggingface.co/papers/2611.37432) | 视觉 Transformer 里加有界的循环记忆，记忆容量单独可调 | 65 |
| 3 | [MarrBench](https://huggingface.co/papers/2611.38006) | 多模态 agent 做经典视觉任务：认得出，但描不准 | 51 |
| 4 | [LoopTitan](https://huggingface.co/papers/2611.34821) | 循环 MoE 的「参数复用」本身几乎不带来提升 | 50 |
| 5 | [EmbodiedExploreGym](https://huggingface.co/papers/2611.36464) | 307 个需要探索和记忆的具身任务 | 49 |
| 6 | [Skill-Venus](https://huggingface.co/papers/2611.38132) | agent 在执行中途自己按当前步骤检索技能 | 47 |
| 7 | [Mundo](https://huggingface.co/papers/2611.37932) | 把场景写成可编辑、可执行的程序 | 38 |
| 8 | [AAAWorld](https://huggingface.co/papers/2611.38800) | 一句话生成游戏：先玩再评，1,001 个游戏 | 29 |
| 9 | [Bowerbird](https://huggingface.co/papers/2611.37943) | 长程网站生成，按步奖励新通过的检查、惩罚回退 | 27 |
| 10 | [ZETA](https://huggingface.co/papers/2611.36517) | 双系统游戏 agent，自报通关 GTA V 主线 | 27 |
| 11 | [DriveStreamBench](https://huggingface.co/papers/2611.40972) | 流式驾驶视频里「条件满足时提醒用户」 | 22 |
| 12 | [LiT](https://huggingface.co/papers/2611.41224) | 只训练随机抽出的一小部分权重，同预算胜 LoRA | 20 |
| 13 | [EmbodiedBrain](https://huggingface.co/papers/2611.39655) | 给具身 agent 的「3D 视觉 harness」 | 18 |
| 14 | [PAN 2](https://huggingface.co/papers/2611.38268) | 世界模型同时预测「概念状态」和「感知状态」 | 17 |
| 15 | [Youtu-VL 2.0](https://huggingface.co/papers/2611.40926) | 32B 总参、4B 激活的原生多模态 MoE | 15 |
| 16 | [RoboRecast](https://huggingface.co/papers/2611.32622) | 先诊断再优化的机器人演示数据增强 | 14 |
| 17 | [Mining and Simulating Engineer Workflows for Agentic CAD Modeling](https://huggingface.co/papers/2611.38444) | CAD agent 的动作换成工程师级工作流 | 12 |
| 18 | [ThinkerBell](https://huggingface.co/papers/2611.40295) | 视频运动编辑：先理解轨迹再生成 | 12 |
| 19 | [Verifying Visual Claims Step by Step for On-Policy Distillation](https://huggingface.co/papers/2611.35321) | 蒸馏前逐步核验教师推理里的视觉说法 | 12 |
| 20 | [Edits Without Abilities](https://huggingface.co/papers/2611.39858) | 直接改权重能改「怎么写」，补不了缺的技能 | 11 |
| 21 | [Real2Worlds2Real](https://huggingface.co/papers/2611.31098) | 自动构建机器人操作仿真世界 | 11 |
| 22 | [FrontierVideo](https://huggingface.co/papers/2611.39988) | 100 个专业视频制作任务，评分方案事先固定 | 10 |
| 23 | [IrisMix](https://huggingface.co/papers/2611.35956) | 分层扩散做妆容迁移与编辑 | 9 |
| 24 | [Kiln](https://huggingface.co/papers/2611.37349) | 网格生成时只更新需要改的顶点 | 9 |
| 25 | [EnRealWorld](https://huggingface.co/papers/2611.36327) | 把 4D 世界构建当成多角色 agent 工程 | 9 |
| 26 | [Pushing the Error Frontier](https://huggingface.co/papers/2611.40408) | 在 agent「会与不会」的分界点做局部自蒸馏 | 6 |
| 27 | [Progress-Aware On-Policy Distillation for Multimodal Agents](https://huggingface.co/papers/2611.40952) | 识别「一直调工具但没进展」，换一种蒸馏目标 | 4 |
| 28 | [TOUMAII](https://huggingface.co/papers/2611.26722) | 450 万对已验证的工具调用偏好数据 | 4 |
| 29 | [TransHarness](https://huggingface.co/papers/2611.33757) | 让 harness 改进能迁移到新基准，关键是少弄坏 | 3 |
| 30 | [Privileged Teachers Were Never About Teaching Knowledge](https://huggingface.co/papers/2611.38946) | 特权教师蒸馏其实是在拨「思考开关」 | 2 |
| 31 | [MultiVerse](https://huggingface.co/papers/2611.37957) | 多 harness 工具使用基准：平均无差，逐配对差很大 | 2 |
| 32 | [Streaming Tax](https://huggingface.co/papers/2611.33474) | 流式 VLM 能否替代离线母模型 | 1 |
| 33 | [Steering Out of the Loop](https://huggingface.co/papers/2611.38097) | 审计「直接改权重」：关 thinking 就恢复 93% | 0 |
| 34 | [Metacognitive Unison Self-Evolution](https://huggingface.co/papers/2611.38731) | agent 自我演化的五阶段分类 | 0 |

两篇精读都在 upvote 排名后段：upvote 高低和与我们方向的相关性关系不大。

## 精读 1：harness 改进为什么换个基准就失效？（TransHarness，华科视觉实验室 / 联通数据智能 / 厦大 / 北交，3▲）

[TransHarness: From Benchmark Overfitting to Transferable Harness Evolution](https://huggingface.co/papers/2611.33757)

**一句话**：TransHarness 从同一道题的成功和失败轨迹对比里，学出「什么时候提醒 agent 回头检查」的干预规则。它在 DeepSWE 上净提升 +3.2 个点，而其他方法在 −4.1 到 +0.3 之间；关键不是修好更多题，而是弄坏更少题。

**它要解决什么问题**：现在有不少方法让 AI 自动改进自己的 harness（SICA、Meta-Harness、Self-Harness 等）。问题是它们都在某个基准上搜索、又在同一个基准上评分，**分不清是学到了通用改进，还是记住了这个基准的特点**。作者复现 Meta-Harness：在独立的演化集上 +2.0，换到 DeepSWE v1.1 上却 −4.1。

**怎么做的**：

1. **先换一个看问题的角度：把净提升拆成两部分。** 「恢复」是原来失败、现在成功的题；「回退」是原来成功、现在失败的题。基线越强，剩下能修的题越少、能弄坏的题越多，所以在强 agent 上要有正收益，回退必须压得很低。
2. **学干预规则，而不是学具体修法。** 每条规则 = 一个**触发条件**（基于执行中可观察到的情况）+ 一段**诊断性提示**（让 agent 回到当前任务的需求和证据重新评估，而不是直接告诉它怎么改）。
3. **两道筛选。** 用存档轨迹回放检查触发条件是否太宽；再由一个独立的 LLM 审查诊断是否有依据、提示是否偷偷依赖源任务的答案。
4. **演化集和测试集刻意拉开。** 自建 100 题演化集，与 DeepSWE 的 91 个仓库零重合；领域分布距离从 0.13 拉到 0.70（DeepSWE）、0.18 到 0.64（Terminal-Bench）。每个配置只用 300 条源轨迹（100 题 × 3 次）。

![图 1：(a) Meta-Harness 在演化集 +2.0、在测试集 −4.1；(b) 自动演化过的简单 harness 仍落后成熟 harness；(c) 四种方法的回退、恢复与净值](2026-12-01-hf-daily-papers-nov27-dec01/transharness-fig1.png)
*这张图看什么：重点看右边 (c)。绿色的「恢复」四种方法都在 +11.5 到 +13.3 之间，几乎一样长；决定净值正负的是红色的「回退」有多长。*

**结果**（DeepSWE v1.1，起点都是 DeepSeek V4.1 Flash + Mini-SWE）：

| 方法 | 回退 | 恢复 | 净提升 |
|---|---|---|---|
| Meta-Harness | −16.8 | +12.7 | **−4.1** |
| Self-Harness | −13.0 | +13.3 | +0.3 |
| RRSI | −11.2 | +11.5 | +0.3 |
| **TransHarness** | **−9.7** | +13.0 | **+3.2** |

**恢复不是瓶颈，回退才是。** 消融实验也说明了这一点：

| 变体 | 成功率 | 恢复 | 回退 |
|---|---|---|---|
| TransHarness（7 条审过的规则） | 76.4 | 13.0 | 9.7 |
| 同样的提示，但第一次能触发就给（不学时机） | 72.6 | 12.7 | 13.3 |
| 保留触发条件，但换成直接给修法 | 65.5 | 8.8 | 16.5 |
| 14 条没经过审查的规则 | 67.3 | — | — |

- **学「什么时候提醒」几乎不影响修好多少题（13.0 vs 12.7），只减少弄坏的题（9.7 vs 13.3）。**
- **直接给修法两头都伤**：修好的变少，弄坏的变多。提示要有边界，但不能把答案写死，否则在新任务上就是旧任务的答案。
- 演化预算也一样：只用 25 或 50 道题建的 harness 低于基线；50 题版修好的题甚至比 100 题版多，但回退损失 17.1 vs 9.7。**100 题更好是因为弄坏得少。**
- 成本：演化用了 1.327 亿 token，是对比方法里最低的，因为用存档回放代替重新执行（Meta-Harness / Self-Harness 99% 以上的 token 花在新执行上）。

**要打折扣的地方**：

- **头条提升在统计上不确定**（论文自己写的）：DeepSWE 76.4%、Terminal-Bench 95.5% 相对各自基线的配对 95% 置信区间是 [−2.4, 8.8] 和 [−1.1, 12.4]，都跨零。每题只跑 3 次，题量 113 / 89。作者主动报了区间，这点值得肯定。
- 「超过 GPT-6 Astra 2.4 / 5.6 个点」是拿自测分数比公开榜单，harness 和运行次数口径不同。
- RRSI 那行：作者说 RRSI 没有候选通过它自己的接受规则，表里评的是源成功率最高的候选，不是 RRSI 自己会选的版本。
- 三个模型都是国产 Flash 档（DeepSeek V4.1 Flash / GLM-5.3 Flash / Qwen3.8-Flash-Next），配各自原生 harness，闭源前沿模型上没测；做审查的 LLM 本身的偏好也没评估。

**对我们有什么用**：以后看任何「harness / skill 自动演化提升 N 分」的说法，先问两件事：**回退率是多少？演化集和测试集离得多远？** 后者这篇给了一个可复用的量法：领域分布的 total variation 距离，加上随机划分的分位数做参照。

## 精读 2：特权教师教的不是知识，而是「多想一会儿」（Privileged Teachers Were Never About Teaching Knowledge，南京大学，2▲）

[Privileged Teachers Were Never About Teaching Knowledge: They Were Thinking Switches All Along](https://huggingface.co/papers/2611.38946)

**一句话**：作者发现「让看过答案的教师指导学生」这种蒸馏，起作用的方向其实是让学生**远离**教师、多说 wait / check；据此反过来设计目标函数 TRA，Qwen3-4B 在 7 个数学基准上平均从 47.6 涨到 74.7。

**它要解决什么问题**：一种流行做法叫 OPSD（on-policy self-distillation）：同一个模型当教师时额外看到标准解答（这就是「特权信息」），当学生时看不到，让学生向教师靠拢。大家默认它有效是因为教师把解题知识传给了学生。作者问：真的是知识在起作用吗？

**怎么做的**（三步论证）：

1. **老老实实地让学生靠近教师**（最小化 forward KL，即让学生的输出分布贴近教师）：两者差距一路缩小，但**推理能力和回答长度一起下降**。
2. **看 OPSD 实际用的带截断的版本**：效果上升，但学生和教师的差距**反而变大**。也就是说，真正有效的方向是「离开教师」。
3. **干脆显式地推离教师**：提出 TRA（Teacher Reversal Alignment），目标分布正比于 `p²/q`（p 是学生、q 是特权教师）。

![图 2：靠近特权教师，学生想得更少；远离教师，学生想得更多](2026-12-01-hf-daily-papers-nov27-dec01/tra-fig2.png)
*这张图看什么：作者的核心说法。看过答案的教师「不需要想」，所以靠近它会压掉学生的 wait / but / let me check；把方向反过来，就是在鼓励学生多想。*

**结果**（7 个基准平均，Avg@16 即每题采样 16 次取平均，non-thinking 模式）：

| 模型 | 原始 | OPSD | TRA | TRA 提升 |
|---|---|---|---|---|
| Qwen3-1.7B | 35.6 | 36.7 | 53.3 | +17.7 |
| Qwen3-4B | 47.6 | 51.7 | 74.7 | +27.0 |
| Qwen3-8B | 49.7 | 62.2 | 76.4 | +26.7 |

AIME24 单项：4B 从 23.1 到 67.1，8B 从 27.1 到 73.8。

**最有说服力的对照**：给教师一份**完全无关的解答**（随机拿训练集里另一道题的解），TRA 的表现和给真解答「相似」。两种情况下，每个 token 的概率偏移方向高度一致，偏移最大的几乎都是控制推理的词：

| token | 给解答（相对无特权的 log 概率变化） | 只给答案·与学生一致 | 只给答案·与学生不一致 |
|---|---|---|---|
| wait | −1.039 | −0.338 | −0.257 |
| check | −0.250 | −0.087 | −0.073 |
| EOS（结束） | −0.110 | **+0.026** | **−0.230** |

这张表说明：给解答主要是在压低 wait / check，也就是改变推理方式；只给答案主要是在调节**什么时候结束**（答案对得上就早点停，对不上就晚点停）。所以只给答案的 TRA 在 AIME24 上只涨 1.9（解答版涨 25.2），「多想」也不一定更好。另一个细节：不用 TRA、只在普通 OPD（4B-Instruct 教 1.7B）里加上特权解答，7 个基准均值反而从 53.6 降到 51.2。

**要打折扣的地方**：

- **三个模型全是 Qwen3，评测都在 non-thinking 模式。** Qwen3 本身带一个 thinking 开关。一个让模型多说 wait / check、回答变长的训练目标，在关掉 thinking 的评测下几乎必然显得大幅提升。论文没做最便宜的检验：**打开 thinking 模式后，TRA 还剩多少提升？** 也没在 Llama / OLMo 上复现。我的判断是标题那句「思考开关」大概率对，但被拨动的可能就是 Qwen3 自带的那个开关。
- 每 10 步在 AIME24 上评一次、报告的是表现最好的 checkpoint，AIME24（30 题）同时用来挑模型和报分，这一列偏乐观。
- 单种子、没有置信区间；用 LoRA rank 64 训练。

**对我们有什么用**：评审交易 agent（秋艳那份）或任何「用蒸馏让小模型变强」的方案时，加两条追问：**打开和关掉 thinking 模式时提升分别是多少？用无关的特权信息做对照，还剩多少？**

## 其余论文

**harness 评测**

- **MultiVerse**（Google DeepMind）：35 个模拟服务、809 个工具的沙箱，任务带行为约束，还有「沉默用户」（需要 agent 主动问才给信息）。测了 9 个闭源 + 3 个开放模型，配 1 个最简单的循环 harness 和 4 个真实用户在用的 harness（含 Hermes / OpenClaw）。最强组合 70.0%，开放模型最好 52.4%；多轮任务里 29.5% 的尝试没问用户要必要信息就结束了。**最值得记的一句**：没有哪个 harness 一直最好，平均下来终端用户 harness 和最简单的循环几乎一样，但具体某个模型配某个 harness 时差别很大。也就是说，「换 harness 提升 N 分」不写是哪个模型就没有意义。另一个值得借鉴的设计：明确区分 agent 自己的失败和基础设施、harness 集成、用户模拟器、判分器引入的错误。
- **AAAWorld**：1,001 个游戏、15 大类 42 小类，**先玩再评**（同步录屏、录输入、人类打分），11,794 条有效评测、979 个可玩版本、8 个模型 × 5 个 harness。GPT-6 Astra 在 OpenCode 上三档难度都最高，而且在自动检查清单分数更低的情况下，Easy / Medium 上胜过 Opus 5.5，说明自动清单和人的实际体验排序不一致。另一结论：用玩家反馈驱动的自我改进，胜过用自动报告驱动的。
- **EmbodiedBrain**（沈春华组）：「3D 视觉 harness」= 模型自己管理的记忆库 + 在鸟瞰图上指点的动作空间 + 可插拔的任务接口，覆盖视觉语言导航、物体导航等多个具身任务。

**自我改进与自动构建世界**

- **Pushing the Error Frontier（FrontierSD，人大 NLPIR）**：在 agent 自己的轨迹上找「已掌握的前半段 / 没掌握的后半段」的分界点，只在这里提炼规则、做局部自蒸馏，配合整条轨迹的 GRPO 强化学习。Qwen3-4B 在 WebShop 78.0%、ALFWorld 93.6%，比最强基线高 4.3 / 10.8；去掉局部蒸馏，ALFWorld 掉 9.5。**但**标题说「递归自我改进」，所谓「一轮」其实就是 150 次 RL 更新里的一批，没有逐轮的改进读数；规则提取器还先用 GLM-5.3 的标签做了 SFT 初始化。
- **Bowerbird**：长程网站生成。每一步按「新通过了哪些功能 / 视觉检查」给奖励，惩罚把已通过的弄坏，并计入轮数和 token 成本；再据此演化策略并内化进模型。它的出发点是：即使成功的轨迹也有很多冗余、回退和验证不足。
- **Metacognitive Unison Self-Evolution**（上交 + Wooldridge）：把 agent 演化分成五个阶段（从人工维护到递归元演化）和三条轴；原型 MUSE 在第 4 阶段，由「元认知门控」决定**什么时候**演化。只看了摘要。
- **Real2Worlds2Real / RoboRecast / EnRealWorld**：三篇都把「造可运行的仿真世界」做成 agent 工程。EnRealWorld 的分工值得记：Manager 维护可测试、与实现无关的规格，Engineer 建造，**Researcher 独立选择观察和干预去找隐藏的失效**。它开篇就说：画面真实、演示能回放，不代表持续交互或外部干预下行为可靠。

**On-policy 蒸馏：只在该教的地方教**

- **Progress-Aware OPD（Δ-OPD）**：小模型 agent 常常「一直搜索、一直调工具，答案却没动」，作者叫它低进展续写。用「离给出答案还有多远」的逐步变化衡量进展：有进展的步骤用 reverse KL，没进展的换 forward KL；已验证成功的轨迹上学生超过参考就不再约束。OmniGAIA 上 Qwen3.5-4B 从 40.8% 到 45.4%，预算耗尽率从 15.3% 降到 9.8%。
- **Verifying Visual Claims Step by Step for OPD**：教师看错图，错误会变成学生中间步骤的学习目标。作者逐步核验教师推理里的视觉说法，构造正确 / 错误对比对。数学推理 +6.86、通用多模态 +4.37，步级视觉证据错误分别降 3.34 / 2.34。

**「直接改权重」的两份独立审计**

WSP（weight-space programming）指让一个前沿模型直接编辑另一个网络的权重，此前有头条结果说这样能提升推理能力。两篇论文互不引用，同一周分别审计了它：

- **Steering Out of the Loop**：被审计的编辑只改了 Qwen3.5-0.8B 0.016% 的权重，MATH-500 报告 +40.2。但**单纯关掉 thinking 就恢复了可复现提升的 93%**，编辑后答对的题，几乎都在未编辑模型换 8 种解码设置能答对的范围内。作者提出「超出可达范围检验」：在把功劳记给权重编辑之前，先数一数它有多少正确答案是换解码拿不到的。
- **Edits Without Abilities**：换到小 VLM 的六个文档和推理任务，固定计算预算，跑 12 次。确实找到了真实有效的编辑（末层读出修正、按位置的 rank-1 更新、手搭的门控神经元），英文 OCR 字符错误率最多降 46%、阿拉伯语手写降 20%。但**编辑改的是「怎么写」，不是「读到了什么」**：模型本来读不懂阿拉伯语手写的地方，没有编辑能补上。其他问题：数学题在 256 token 上限下 agent 优化了代理指标、私有测试集反而变差；teacher-forced 检查高估编辑质量；开发集上的提升到留出集会缩水；agent 很早就押定一两类编辑。作者主张 WSP 需要人在环。

**架构与效率**

- **LoopTitan**（上海 AI Lab）：循环 MoE 里「同一组参数多用几次」到底值多少？**用匹配的不复用对照，几乎为零。** 提升来自网络形状，其余来自残差缩放；而残差缩放被证明等价于给复用层更低的学习率，所以在 AdamW 下有用、在 Muon 优化器下消失（Muon 让各层步长几乎相同）。同参数同算力的更深标准 MoE 在 Muon 下能拿到它 90.2% 的效果。方法上值得学：**预测预注册、完整探索过程以 GitHub issue 公开、放出 17 个模型（含对照）。**
- **Native Scalable Memory Models（MeT，华科）**：视觉 Transformer 里的分层循环记忆，**记忆容量由一个独立的隐状态宽度控制，和骨干网络的宽度深度解耦，状态大小有上限**。同尺寸 ViT 上 THUMOS14 mAP +6.69、SSv2 Top-1 +26.91；比 TRecViT-Large 少 92.7% 的持久状态，逐帧推理快约 3 倍。
- **LiT**：不做低秩分解，**直接训练随机均匀抽出的一小部分权重**，同样可训练参数下胜过 LoRA：顺序学习基准 TRACE 最多 +18.95，合并多个独立更新时的退化少 58.2%，RL 六个设定里都胜过 LoRA 和全量微调。「随机子集胜过全量 RL」很反直觉，只看了摘要，不知道是否同算力比较。
- **Youtu-VL 2.0**：32B 总参、4B 激活的原生多模态 MoE，KDA 线性注意力与 gated DSA 稀疏注意力按 3:1 交错，是「线性 + 稀疏混合注意力」的又一个工业实例（见 [[2026-08-12-topic-softmax-linearization-and-k3]]）。

**世界模型与评测**

- **Eidetic Code World Model（Paintress，中科院自动化所）**：用可执行的几何代理 + 独立的 3D Gaussian 外观记忆，**写入和读取分开**（新画面在置信门控下更新原始记忆，读取用副本精修）。新基准 Expedition-33（10 个系统共 1,650 段视频）上，ROI-LPIPS 0.1220 vs CWM 0.2731（越低越好），细节保留 52.12% vs 10.91%；**离开 60 秒后的差异仍低于对手离开 15 秒的。**
- **Mundo**：把物体和物理属性写成可编辑、可执行的场景程序，视觉语言 agent 恢复布局，再经自动视觉核验和数值拟合精修。
- **PAN 2**：LLM 预测结构化、带时间的「概念状态」，从头训练的扩散模型预测「感知状态」，强调预测要能拿去和真实观测对照。
- **MarrBench**：**评分方式值得借鉴**：图像只进模型的视觉编码器，结果图必须由 agent 写的程序画出，并在没有图像的条件下重跑，对隐藏标准答案打分，这样工具没法替 agent「看」。54 个任务 8 类；Gemini 4 Argon 65.2，Opus 5.5 与 GPT-6.1 Sol 各 60.2；**每个模型在同一任务上粗粒度得分都比像素级高 14.0–36.4 分**，认得出不等于描得准。
- **FrontierVideo**：100 个专业视频制作任务，**评分方案在评任何 agent 之前就固定并用对照验证过**；执行提交的工程，按公开的对象规范核对。最强 60.9/100，Motion Fusion 赛道没有一个超过 26.4，两条赛道排名不同。
- **Skill-Venus**（inclusionAI）：技能检索不只看最初请求，agent 在执行中按当前步骤自己发起检索；用约 10 万个可执行任务训练检索器。三个 agent 模型端到端 +6.3%、检索次数降 26.4%。但它只报了端到端分数，执行时「技能用对了没」的精度没在摘要里。
- **Streaming Tax**：流式 VLM 能否替代离线母模型？离线理解能力大致保住，但可信行为被改变了。安全方面，流式模型常常对有害和正当请求都**不回应**，而不是真的拒答，拒答率指标会把「没反应」算成「安全」。
- **TOUMAII**：从开放数据集 Toucan-1.5M（apache-2.0）派生约 450 万对已验证的工具调用偏好数据，动机是 SFT 从来不让模型对比「正确调用」和「看似合理的错误调用」。
- **ZETA**（邱锡鹏组）：双系统游戏 agent（System 1 快速反应 / System 2 推理与记忆），自报完成 GTA V 主线 20 小时，并在直播中泛化到 GTA VI。「20 小时通关」是作者自报。
- 一句话带过：**EmbodiedExploreGym**（307 个任务，Gemini-4-Argon 67.43%）· **DriveStreamBench**（流式驾驶视频里「条件满足时提醒」的四级能力）· **Workflow-CAD**（动作空间换成从特征树挖出的工程师工作流）· **ThinkerBell**（190 万道轨迹理解问答，先理解再生成）· **IrisMix**（妆容显式分层）· **Kiln**（异步 flow matching，只更新目标顶点）。

## 本期观察

**这一窗口至少五篇论文在「拆开头条提升」，拆出来的原因都不是方法名承诺的那个。** LoopTitan 拆出来，循环复用几乎不值钱，提升来自形状和优化器；两篇 WSP 审计拆出来，改权重的效果大部分等于关掉 thinking；TRA 拆出来，特权解答像一个思考开关，随机解答也行；TransHarness 拆出来，方法之间的差别不在修好多少，而在弄坏多少。其中三篇（两篇 WSP 审计和 TRA）指向同一个混淆因素：**Qwen3 自带的 thinking 开关。** 以后看到在 Qwen3 这类混合思考模型上报的提升，第一个问题应该是：只关掉或打开 thinking、换一下解码，能拿回多少？

**harness 的影响是「搭配效应」，不是「主效应」。** MultiVerse 显示平均下来 harness 几乎没差，但某个模型配某个 harness 时差别很大；TransHarness 也只在三个 Flash 模型和各自原生 harness 上测过。所以任何「换 harness 提升 N 分」的结论，都必须连同模型一起读。

**评分方式本身成了论文贡献。** MarrBench 要求结果必须由程序在看不到图的情况下重画；FrontierVideo 在评任何 agent 之前就把评分方案固定；AAAWorld 先玩再评；EnRealWorld 设了一个独立的 Researcher 专门找隐藏失效；MultiVerse 把基础设施错误和 agent 失败分开记。做 agent 评估时，这几种设计都可以直接借鉴。

## 留给后续的问题

1. TRA 在打开 thinking 模式、以及在非 Qwen 模型上，还剩多少提升？
2. TransHarness 在基线更高的闭源前沿模型上，回退会不会压过恢复？按它自己的分析，基线越高越难。
3. MultiVerse 里那些大的逐配对差异，是不是集中在模型训练分布和 harness 正好匹配的组合上？
4. Skill-Venus 在执行时用对技能的精度是多少？
5. LiT 在 RL 上胜过全量微调，是同算力比较吗？
6. FrontierSD 如果真跑多代（用第 r 代自己写的规则训第 r+1 代），逐代提升是单调的吗？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2611.28878](https://huggingface.co/papers/2611.28878) | Eidetic Code World Model |
| [2611.37432](https://huggingface.co/papers/2611.37432) | Native Scalable Memory Models with Transformers |
| [2611.38006](https://huggingface.co/papers/2611.38006) | MarrBench: Can Multimodal Agents Solve Classic Vision Tasks? |
| [2611.34821](https://huggingface.co/papers/2611.34821) | LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts? |
| [2611.36464](https://huggingface.co/papers/2611.36464) | EmbodiedExploreGym: Completing Embodied Tasks through Exploration, Interaction, and Memory |
| [2611.38132](https://huggingface.co/papers/2611.38132) | Skill-Venus: Towards Agent-Oriented Skill Search |
| [2611.37932](https://huggingface.co/papers/2611.37932) | Mundo: Towards Customizable World Models |
| [2611.38800](https://huggingface.co/papers/2611.38800) | AAAWorld: How Far Are We From Generating AAA Games With a Single Prompt? |
| [2611.37943](https://huggingface.co/papers/2611.37943) | Bowerbird: Evolving and Internalizing Behavioral Strategies for Long-Horizon Visual Coding |
| [2611.36517](https://huggingface.co/papers/2611.36517) | ZETA: Towards Real-time AGI in the Frontier AAA Game with Zeroth Embodied Task Agent |
| [2611.40972](https://huggingface.co/papers/2611.40972) | DriveStreamBench: Evaluating User-Conditioned Watch-and-Notify in Streaming Driving Video |
| [2611.41224](https://huggingface.co/papers/2611.41224) | LiT: Towards Efficient Training for Continual Learning Intelligence |
| [2611.39655](https://huggingface.co/papers/2611.39655) | EmbodiedBrain: 3D Visual Harness for Embodied Agents |
| [2611.38268](https://huggingface.co/papers/2611.38268) | PAN 2: Joint Conceptual and Perceptual Modeling Enables World Simulation and Simulative Reasoning |
| [2611.40926](https://huggingface.co/papers/2611.40926) | Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory |
| [2611.32622](https://huggingface.co/papers/2611.32622) | RoboRecast: Intent-Preserving Demonstration Augmentation via Diagnosis-Driven Optimization |
| [2611.38444](https://huggingface.co/papers/2611.38444) | Mining and Simulating Engineer Workflows for Agentic CAD Modeling |
| [2611.40295](https://huggingface.co/papers/2611.40295) | ThinkerBell: Understanding Before Generation for Track-Conditioned Video Motion Editing |
| [2611.35321](https://huggingface.co/papers/2611.35321) | Verifying Visual Claims Step by Step for On-Policy Distillation |
| [2611.39858](https://huggingface.co/papers/2611.39858) | Edits Without Abilities: Weight-Space Programming on a Small Vision-Language Model |
| [2611.31098](https://huggingface.co/papers/2611.31098) | Real2Worlds2Real: Scaling Self-Improving Agentic Real2Sim2Real for Robot Manipulation |
| [2611.39988](https://huggingface.co/papers/2611.39988) | FrontierVideo: Benchmarking Coding Agents for Professional Video Production |
| [2611.35956](https://huggingface.co/papers/2611.35956) | IrisMix: Compositional Makeup Transfer and Editing with Layered Diffusion |
| [2611.37349](https://huggingface.co/papers/2611.37349) | Kiln: Asynchronous Flow for Artist Mesh Generation, Editing, and Refinement |
| [2611.36327](https://huggingface.co/papers/2611.36327) | EnRealWorld: 4D World Creation as Agentic Engineering |
| [2611.40408](https://huggingface.co/papers/2611.40408) | Pushing the Error Frontier: Recursive Self-Improvement of Long-Horizon Agents via Frontier-Aligned Self-Distillation |
| [2611.40952](https://huggingface.co/papers/2611.40952) | Progress-Aware On-Policy Distillation for Multimodal Agents |
| [2611.26722](https://huggingface.co/papers/2611.26722) | TOUMAII: A 4.5M-Pair Tool-Calling Preference Dataset and Its Source-Agnostic Generator |
| [2611.33757](https://huggingface.co/papers/2611.33757) | TransHarness: From Benchmark Overfitting to Transferable Harness Evolution |
| [2611.38946](https://huggingface.co/papers/2611.38946) | Privileged Teachers Were Never About Teaching Knowledge:They Were Thinking Switches All Along |
| [2611.37957](https://huggingface.co/papers/2611.37957) | MultiVerse: A Trustworthy Tool-Use Benchmark for Real-World Task Delegation under Harnesses |
| [2611.33474](https://huggingface.co/papers/2611.33474) | Streaming Tax: Can Streaming VLMs Replace Their Offline Parents? |
| [2611.38097](https://huggingface.co/papers/2611.38097) | Steering Out of the Loop: Does Weight-Space Programming Add Reasoning Ability? |
| [2611.38731](https://huggingface.co/papers/2611.38731) | Metacognitive Unison Self-Evolution |

相关笔记：[[2026-11-25-hf-daily-papers-sep15-nov25]]（RRSI / Thinking Leakage / Teacher Is a Direction）· [[2026-09-08-hf-daily-papers-sep08b]]（OPD 综述 *One Symptom, Three Levers*）· [[2026-08-12-topic-softmax-linearization-and-k3]]

<details><summary>运行记录（抓取与核验）</summary>

#### 运行

- **运行**：12-01 07:57 UTC systemd `digest-hf-am` 触发（周二当日首跑）。cron prompt 写的「上一份 09-15 `sep15d`、空缺十周」已过时：`runlog.py check` 无空缺报出，上一份是 11-30 晚跑 `nov30b`（快照 `hf54`，17:42），本份按正常日更处理。
- **读取时刻与快照**：5 个桶（11-27 ~ 12-01）读取于 **12-01 07:58 UTC**，快照 `~/fetch-cache/hf55/`；基线 `hf54`（11-30 17:42）。11-26 桶按五桶惯例滑出。
- **桶读数**：11-27 22→22 · 11-28 `[]` · 11-29 `[]` · **11-30 61→74（隔夜 +13）** · **12-01 首读 49** · 消失 0、跨桶移动 0。
- **抓取前预测（写在 `hf55/PREDICTION.txt`，07:58 写下、早于抓取）**：

| 量 | 预测 | 实测 | 判定 |
|---|---|---|---|
| 11-30 桶 | 点 66，[61,80] | 74 | 区间内，点估计偏低 |
| 12-01 桶首读 | 点 20，[3,45] | **49** | 落在区间外（但未到「>50 即错」那条线） |
| A（新 id） | 点 26，[8,55] | **62** | 被证伪 |
| 消失 | 0–2 | 0 | 成立 |
| 12-01 桶 arXiv 日期 | 多数 ≤11-28 | 30/49 ≤11-28、**0 篇是 12-01** | 成立 |
| 11-27~29 桶 | 不变 ±1 | 不变 | 成立 |

  - 两个被证伪的量同一方向（偏低），原因可指名：我拿的参照是 11-30 周一早上的 33 与感恩节周的小增量，而**周二早上的桶装的是周一下午到夜里的整批策展**（12-01 桶 49 篇里 14 篇 arXiv 日期 11-30、9 篇 11-27、8 篇 11-28，一篇都不是 12-01），又一次「拿受上游行为影响的量去推下一个读数」。
  - 隔夜增量记一笔：11-30 桶 17:42 → 07:58（14.3h）+13。
- **去重**：窗口唯一 **145**；**A = 62 / B = 62 / B − A = 0 / A∖B = 0**。`A = B` 是**成因①**：昨天两份 digest 已把 11-27 与 11-30 桶的 82+61 篇逐条引用完（B 的对照集按「覆盖过窗口内哪些桶」选：11-25 ~ 11-30 全部 hf digest），故这个相等携带「上一份覆盖率 100%」的信息，不是由构造决定的。A 的来源：11-30 桶新增 13 + 12-01 桶 49。
- **选取**：62 篇里取 upvote Top 25 ＋ 编辑增补 9（主线相关、upvote 低：RSI / harness 迁移 / OPD 三篇 / 多 harness 评测 / 权重空间编程审计 / 流式 VLM / agent 演化综述 / 工具调用偏好数据）＝ **34 篇入库**。总览表 ▲ 为 07:58 快照值。

#### 项目 / 单位聚合

grep 作者列表，排除 Xin Li / Chi Zhang 这类高频同名：

- **HUST Vision Lab（Wenyu Liu + Xinggang Wang）两篇**：MeT（65▲，本窗口并列第一）与 TransHarness（3▲，精读 1），同一实验室、方向完全不同（视觉记忆架构 vs coding-agent harness）。
- **Chunhua Shen 组两篇**：EmbodiedBrain（3D 视觉 harness）与 Sharing Corrections（机器人动作编辑），另与 11-24 桶的 `2611.32016` 共作者。
- **Xipeng Qiu 组**：ZETA（GTA V 游戏 agent）与 RxnPFN（化学反应性质）。
- **Chen Change Loy 组**：Mundo，与已覆盖的 `2611.35690` 共作者。
- **Sony（Mitsufuji）**：ThinkerBell，与已覆盖 `2611.35465` 共作者。
- 本窗口「harness」进标题 4 篇（TransHarness / EmbodiedBrain / MultiVerse / AAAWorld 比较五个 harness）来自 **4 个独立单位**。

#### 全文与配图来源

- TransHarness：全文取自 HF `.md` 105,740 字节（真内容非外壳）；配图从 PDF 第 2 页渲染，arXiv HTML 里没有嵌入位图。
- Privileged Teachers：全文 HF `.md` 62,762 字节；表格数字从 arXiv HTML 抽取并保留 `alttext`；配图从 PDF 第 2 页渲染。
- TRA 正文表格中省略的行：Table 1 里 but（−0.347 / −0.196 / −0.065）、so（−0.431 / −0.088 / −0.069）；Pass@16 均值 4B 69.0 → 89.2、8B 72.9 → 90.4。

#### 与旧笔记的对照（原稿中的交叉引用，移出正文）

- MultiVerse：与 A²E（08-11）「单轮九个 harness 分数全同」不同，这里是多轮任务，平均差为零但逐配对差很大；与 SKILLER / Prime Agent 的 model–harness 配对一致。
- EmbodiedBrain：harness 进具身的第四篇（SHAPER / Zetta ζ / Embo-Harness 之后）。
- AAAWorld：自动清单与人类体验排序不一致；「player feedback outperforms Reward-driven Self-Improvement (RSI) guided by Auto reports」与 11-25 False Frontiers「反馈来源比标签质量重要」同向。
- FrontierSD：11-26 ELITE 与 11-25 False Frontiers 那种逐代读数这篇没有；「教学位置跟着 frontier 推进」与 11-26 SWE-Gym 审计、Δ-OPD 同一判断（均匀监督会把预算花在已掌握的部分，SA-MRPO 那条线）。
- Bowerbird：诊断与 Beyond Final Scores 同族。
- MUSE：五阶段与 08-12 Co-Evolution 综述的三阶段轴不同，两套坐标系怎么对齐没有答案。
- EnRealWorld：生成者之外的独立评审（11-27 那条趋势）在世界构建上的版本。
- Δ-OPD：「过早放弃」（11-30 三篇）的反面「该停不停」在 OPD 侧的修法，与 CaRL 同一问题的另一位置。VV-OPD：「教师被污染」的视觉版。
- WSP 两篇审计 + TRA：与 11-25「NO-THINK GRPO 的增益多半是重新激活 THINK 模式」（Thinking Leakage）是同一个机制在三个干预位置（RL / OPD / 直接改权重）。
- LoopTitan：与 11-26 Mixture-of-Loops、09-10 LW「KV 跨轮共享」那条循环 Transformer 线并读，「循环」的收益至少一部分是优化器与形状的混淆。
- MeT：「有界状态」与 08-14 三篇流式生成（有界缓存 ＋ 检索）同一结构答案，这次在理解侧。
- Youtu-VL 2.0：K3 是 KDA+MLA，这里是 KDA+DSA。
- Eidetic Code World Model：Alaya-EVOKE（08-14）「局部合理 ≠ 全局一致」的量化版。Mundo：「可执行的世界表示」（Code as Worlds、Programmable World Model）第三例。
- Skill-Venus：正面回应 08-20 Demystifying Agent Skills「池 5→100 时执行期使用精度 29.6%→3.3%」。
- Streaming Tax：拒答率指标把「没有回应」算成「安全」的又一实例。
- Workflow-CAD：「结构性选择 > 参数性选择」；Kiln：「只改该改的」在网格生成上。
- TransHarness：与 DarwinX「有界回退 `R(c) ≤ δ`」、SKILLER 的 preserve、RRSI 本身的正则同一判断；「诊断性指引 > 处方式修复」是 SKILLER critic 消融「诊断必须变成有界编辑」的反面补充。
- TRA：把 09-08 OPD 综述的 PMI 机制（教师条件在解上会惩罚 "wait/let/maybe"，Kim et al. 的 suppression of epistemic verbalization）做成可测、可反转的量；做了综述「严格读法」里的「对照 null 或随机的特权信息」，结论是增益不来自特权信息携带的知识，与 09-03 *Does OPD Really Distill?*、11-25 *Teacher Is a Direction* 收敛到同一处；同时踩在综述的「模型家族特异性」警告上（在 Qwen 上连随机训练信号都能涨分，在 Llama/OLMo 上不会）。
- 趋势 1：Omega-S（08-12）「一个名字承诺一件事、而其梯度在做另一件事的方法，应该把这件事说出来」第一次在同一个窗口里成批出现。
- 趋势 4（原稿）：「只教该教的地方」在 OPD 侧有三个位置：FrontierSD（error frontier）· Δ-OPD（低进展交互换 forward KL）· VV-OPD（逐步核验教师的视觉主张），与 SA-MRPO / step-aligned critique 同族。
- Open Question 4 原文：Skill-Venus 报的是端到端 +6.3%，而 08-20 那篇说两者是独立测量。Open Question 3 原文：Prime Agent 那条可检验预测。

#### 核验

2026-12-15 按 WRITING_GUIDE 改写后，`hf_digest_verify.py <本文> ~/fetch-cache/hf55`：

```
① ids cited 37 not in window []
② References label↔title mismatches 0
③ figs referenced 2 unresolved [] unreferenced []
④ table rows 34 upvote mismatches []
⑤ 正文引用 37 个 id、不在 references.bib 里 0 []
```

改写前原稿结果相同（①②④⑤ 全过）。参考文献表标题取自 `hf55` 快照。

</details>
