# HF 每日论文 · 8 月 18–20 日：不换模型、只换运行框架，终端任务做到 95%

> 本份覆盖 08-18（补齐当天后进的论文）、08-19、08-20 三天的 Hugging Face Daily Papers，去重后 73 篇新论文，选点赞最多的 25 篇，外加 3 篇正文讨论到的。

先解释一个贯穿本期的词：**harness**（套在模型外面的运行框架，包括提示、工具、状态管理、检查和出错后的恢复规则；模型权重不变）。

## 今天看什么

- **只换 harness，同一个模型在终端任务上从 83% 涨到 92%。** [StateM](https://huggingface.co/papers/2608.15089) 用一份人能读懂的「状态机说明书」管住长时间运行的命令行 agent。便宜档的 GPT-5.6 Luna 配上它（85.4%），超过了贵档 Sol 的参考分（84.9%）。**最值得读。**
- **但这套框架原样搬到别家模型上没用。** StateM 的 GPT 配置直接给 DeepSeek-V4-Flash 用，分数从 82.7% 微降到 82.0%；能迁移的只有设计方法，不是具体规则。
- **Agent 技能（SKILL.md）为什么有效？** [Demystifying Agent Skills](https://huggingface.co/papers/2608.14036) 统计发现，65.7% 的效果来自「把操作步骤稳住」，只有 4.5% 来自「补上缺的知识」。代价是：技能引入了一类新错误（用错技能、用在不适用的地方），从 19 例涨到 78 例。
- **技能库越大，agent 越用不对技能，但任务成功率几乎不变。** 候选技能从 5 条加到 100 条，「用的正是那条该用的技能」的比例从 29.6% 掉到 3.3%，成功率却是 36.4% → 39.3%。说明「检索精度」这个指标和结果没多大关系。
- **读 StateM 标题要小心。** 标题是「95.3%，或一次 15 美元的运行」：95.3% 那次花了 1,062.95 美元，15 美元那次是 DeepSeek 的 88.76%，不是同一次。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---:|
| 1 | [StateM](https://huggingface.co/papers/2608.15089) | 靠 harness scaling 在 Terminal-Bench 2.1 达 95.3%，或一次 15 美元的前沿运行 | 409 |
| 2 | [解构 Agent Skills](https://huggingface.co/papers/2608.14036) | 技能为什么有效、什么时候失效 | 149 |
| 3 | [Agentic ESOpt](https://huggingface.co/papers/2608.17310) | 用极少 GPU 微调长程 LLM agent | 96 |
| 4 | [FreeToken](https://huggingface.co/papers/2608.16157) | 根据带宽自适应执行的边端 MoE 服务 | 64 |
| 5 | [ASI-Bench](https://huggingface.co/papers/2608.17271) | 标题为「在人工超级智能的黎明」的基准 | 55 |
| 6 | [Zetta ζ](https://huggingface.co/papers/2608.16590) | 面向自进化物理智能的闭环具身 harness | 53 |
| 7 | [Embodied-Navigator](https://huggingface.co/papers/2608.17512) | 具身导航：指、想、记、对齐 | 45 |
| 8 | [MOSS-VL](https://huggingface.co/papers/2608.15045) | MOSS-VL 技术报告 | 42 |
| 9 | [SemComp-Bench](https://huggingface.co/papers/2608.17426) | 视频生成有没有完成被要求的语义任务 | 32 |
| 10 | [SemaPLC](https://huggingface.co/papers/2608.18565) | 带验证关卡的 agent harness，生成工控 PLC 代码 | 28 |
| 11 | [Agent 如何在 AutoResearch 上失败](https://huggingface.co/papers/2608.14905) | 100 个真实前沿研究任务的端到端诊断评测 | 27 |
| 12 | [RelArena-α / TabPFN-Rel / RPI](https://huggingface.co/papers/2608.16319) | 推进开放、可复现的关系型数据学习 | 23 |
| 13 | [EDITBRIDGE](https://huggingface.co/papers/2608.18063) | 忠实且高效的超高分辨率图像编辑 | 21 |
| 14 | [V-RAE](https://huggingface.co/papers/2608.13556) | 重新设计用于生成的视频潜空间 | 21 |
| 15 | [SPADE](https://huggingface.co/papers/2608.19197) | 在自适应合成的可执行环境里自我博弈 | 20 |
| 16 | [HarmProfile](https://huggingface.co/papers/2608.14577) | 刻画前沿 LLM 的有害输出分布 | 19 |
| 17 | [MegaParts](https://huggingface.co/papers/2608.14783) | 部件感知 3D 生成扩到 300 个部件 | 17 |
| 18 | [Agent Lightning v1.0](https://huggingface.co/papers/2608.17528) | 走向「harness 化」的 agentic RL | 17 |
| 19 | [Co-RL](https://huggingface.co/papers/2608.17253) | 多样化的多 agent 群体里，无监督推理能力出现 | 17 |
| 20 | [DiSCO](https://huggingface.co/papers/2608.17067) | 用分布引导的对比式提示优化给文生图加防护 | 15 |
| 21 | [Training Leaves Traces](https://huggingface.co/papers/2608.14929) | 用中心化残差签名验证语言模型的「血缘」 | 15 |
| 22 | [矩阵乘法指数 + AlphaEvolve](https://huggingface.co/papers/2608.16884) | 用现代优化和 AlphaEvolve 改进矩阵乘法指数 | 14 |
| 23 | [LEGO-RL](https://huggingface.co/papers/2608.17393) | 面向编码 agent、基于 harness 的强化学习 | 14 |
| 24 | [GRNEdit](https://huggingface.co/papers/2608.16328) | 从「二值证据」角度做通用视频编辑 | 13 |
| 25 | [Harness the Memory](https://huggingface.co/papers/2608.15008) | 整体评测记忆型 agent 的记忆底座 | 13 |

## 精读 1：只换运行框架，同一个模型能涨多少？（StateM，个人工作，409▲）

论文：[StateM: Reaching 95.3% Raw Accuracy, or a $15 Frontier Run, on Terminal-Bench 2.1 via Harness Scaling](https://arxiv.org/abs/2608.15089)，作者 Ziheng Qin、Yaxin Lu、Zhangyang "Atlas" Wang、Kai Wang，26 页。

**一句话**：StateM 用一份人能读、agent 也能操作的状态机说明书（runbook）管住长时间运行的命令行 agent，不改权重就让 GPT-5.5 在 Terminal-Bench 2.1 上从 83.1% 涨到 92.1%；同家族换代可以原样迁移，跨厂商则不行。

**它要解决什么问题**：长任务里 agent 失败，常被归因为「模型不够强」。作者问的是：**有多少失败其实是运行框架的问题**——没管好状态、没约束执行、没核实进度、出错没恢复？他们把「靠改进框架把模型已有能力更多变成可靠完成的工作」叫做 **harness scaling**，明确说它不替代扩大模型，而是另一条路。

论文把问题拆成三个逐级加难的检验：

1. 固定一个模型，只换框架，能不能变好？
2. 在一个模型上开发的框架，不重新调就给更新的模型用，还管不管用？
3. 由此总结出的控制原则，能不能用到开发基准之外的任务？

**怎么做的**：

1. **把控制逻辑写成一份 YAML runbook**：列出状态、合法的状态转移、每个状态下的指令、钩子、检查和恢复规则。进入一个状态时，刷新这个阶段的指令和任务信息；离开时必须满足明确的退出条件。
2. **区分「能机器检查的」和「要靠判断的」完成条件**。能执行的条件由运行时直接检查；需要语义判断的，记成可审计的声明，必要时触发复查。原文的理由是：agent 自己说「做完了」不等于有人独立核实过。
3. **让 agent 和人用同一套接口操作控制层**。agent 用它干活时同样的命令行动作去查当前状态、申请转移、看失败条件、恢复中断；人则可以检查、编辑、版本化同一份 runbook。作者认为关键不在「系统有没有状态」，而在「执行过程中谁能查看、修改、操作这个有状态的控制层」。
4. **用一个更强的「hyper-agent」从失败中提炼规则**：执行 → 看失败和验证器反馈 → 归因 → 抽象成可复用的教训 → 改 runbook → 再验证。

![StateM 的控制层设计空间：横轴显式控制/编排强度，纵轴 agent 自主性](2026-08-20-hf-daily-papers-aug18-20/statem-designspace.png)
*这张图看什么：横轴是控制/编排有多强，纵轴是 agent 有多自主。左上的「naive agent」和中上的 Codex / Claude Code 自主但控制弱（计划只是软约束）；下方的 State Flow、LangGraph 控制强但 agent 被框住。StateM 想占右上角：控制层明确可强制，agent 仍自主。圆圈样式表示控制层谁能看、谁能改，StateM 是人和 agent 都能改。*

作者对通用 CLI agent 的批评是：它们有计划文件、记忆、指令文件和钩子，但这些拼在一起「并不构成一个知道状态转移的统一控制面」。换句话说，没有哪一步会因为退出条件没满足而被拦下来。

**结果**：

| 配置（Terminal-Bench 2.1） | 分数 |
|---|---:|
| GPT-5.5 xhigh 参考 → 加 StateM | 83.1% → 92.1% |
| GPT-5.6 Luna（便宜档）→ 加 StateM | 76.7% → 85.4% |
| GPT-5.6 Sol xhigh 参考 / Sol Ultra（更强模型） | 84.9% / 91.9% |
| GPT-5.6 Sol xhigh + StateM | 95.3%（445 次公开提交试验，89 个任务每个至少成功一次） |
| 同一份 GPT 配置原样给 DeepSeek-V4-Flash | 82.7% → 82.0% |

这些数字说明三件事：

- **同模型换框架收益很大**，而且便宜模型配好框架能超过贵模型的参考分（Luna 85.4% > Sol 参考 84.9%）。
- **迁移随「模型距离」衰减**。同家族换代（GPT-5.5 → 5.6），整套配置原样不动，增益还从 +9.0 涨到 +10.4；跨厂商原样搬就不灵了。跨厂商能迁移的是更抽象的东西：通用运行时、runbook 的高层结构、路由策略、失败分析循环和「黄金规则」。原文的解释是，StateM 给 agent 保留了不少自主性，所以模型自身的行为习惯仍然起作用。
- **跨基准泛化在整体上几乎为零，只在任务结构相似处很大**。在 BusinessBench 的留出实例上，整体只涨 +0.55（按任务族平均）/ +1.34（按实例平均）；但在执行结构与开发集相似的两个子群（Budget Approval、Machine Operating）上涨了 +10.04（71.91 → 81.94，作者标为探索性结果）。这两个数要一起看：只引 10.04 会以为泛化很好，只引 0.55 会以为完全不泛化。

成本这边，标题里的「or」很关键：

![StateM 同时移动质量与成本前沿；注意 88.8% 参考线与 $574.68 各自被画在何处](2026-08-20-hf-daily-papers-aug18-20/statem-costfrontier.png)
*这张图看什么：横轴是评测花费（对数刻度），纵轴是分数，橙色星是加了 StateM 的运行。右上那颗是 Sol xhigh + StateM（约 1,063 美元、95.3%）；左边那颗是 DeepSeek-V4-Flash + StateM（约 15 美元、88.8%），和 OpenAI 报告的 Sol-Max（约 575 美元档）分数相当，图上标注省了约 40 倍成本。*

| 运行 | 分数 | 花费 |
|---|---:|---:|
| GPT-5.6 Sol xhigh + StateM | 95.28% | 1,062.95 美元 |
| DeepSeek-V4-Flash + StateM | 88.76% | 15.20 美元（最终评测；加上 37.02 美元跨厂商适配共 52.22 美元） |
| 公开的 GPT-5.6 Sol max Codex 提交 | 83.37%（裁定后 76.18%） | 574.68 美元 |

论文在脚注里专门说明：OpenAI 另行报告的 Sol max 88.8% 和 574.68 美元**来自不同的评测**，所以不把它们配成一对。这是少见的规矩做法。按论文自己的算法，DeepSeek 那次的评测花费是那次公开提交的 2.65%（约 1/37.8），连适配在内约 1/11。

**最有价值的一节：框架不该记住什么**（§4.7）。作者说「记住更多流程不等于更好的记忆」，并给了反例：RefactorBench 要把重复的兼容性审查换成更小的「义务与收尾」规则才变好；WooCommerce 要换成真实的跨系统不变量；WebArena 需要更轻的查询状态边界；Attendance 任务族的正确做法是**根本不引入 StateM 流程**。一篇系统论文主动报告「我的系统在这里不该用」，很少见。

他们还列了三种「把经验错误地写进记忆」的方式：

| 方式 | 例子 |
|---|---|
| 含糊的要求被事后补全，然后当成通用做法存下来 | 视频任务没规定目标帧精度，hyper-agent 看了基准行为之后自己设了一个默认值 |
| 评测器的潜规则被吸收进记忆 | DNA 插入任务里，验证器总选最左边的合法插入位置，任务描述里没写；反复的反馈让 runbook 学会了这个规则。行为和评测器一致，但含义来自评测器而不是任务要求 |
| 有效的失败也可能被错误抽象 | RefactorBench 加了过多兼容性流程，检索型 WebArena 加了过重的工作流 |

原文的总结是：经验要先过滤再变成记忆；harness scaling 是一个抽象问题，不是规则堆积。

**作者自己划的边界**（§3.6）：StateM 提供的是检查点，不是正确性保证。它能防止一个**已经写进 runbook** 的要求被悄悄跳过，但**发现不了 runbook 和 agent 都没想到的要求**。

**要打折扣的地方**：

- **没有消融**。作者明说结果衡量的是整个系统，分不开「状态机运行时」和「runbook 里写的流程内容」各贡献多少，而这正是最想知道的。
- **BusinessBench 每个实例每种设置只跑了一条轨迹**，没有置信区间。长程 agent 任务的随机波动很大，+0.55 和 +1.34 很可能在噪声范围内，作者没讨论。
- **大部分实现是 AI 写的**：人提供高层架构和黄金规则，GPT-5.5 Codex 写了 Terminal-Bench harness 的大部分实现，并做了不少轨迹分析和改进提案。
- **没有机构背书**：作者单位写「Somewhere on the Earth」，脚注说工作在个人时间完成。
- 好的一面：作者明确标出只有第一次冻结的留出评测是「未被碰过的」，之后的结果都是事后验证。

**对我们有什么用**：我们自己的 agent 工作流（CLAUDE.md + skills + hooks）有状态，但没有「退出条件不满足就拦住」的关卡，StateM 的批评正好适用。另外两条可以直接用：一是「agent 说完成了」要和「机器核实过」分开记；二是从失败中提炼规则时要警惕把评测器的偶然习惯当成通用经验。

## 精读 2：Agent 技能为什么有效，又在哪里失效？（Demystifying Agent Skills，普林斯顿 / UCSD / 斯坦福 / USC / 约翰霍普金斯，149▲）

论文：[Demystifying Agent Skills: Why They Work—Until They Don't](https://arxiv.org/abs/2608.14036)，Zhiyuan Jiang、Fangrui Huang 等，Mengdi Wang 与 Yijiang Li 通讯。

**一句话**：作者分析了 8,135 条 agent 运行记录，发现技能文件（SKILL.md，一段写给 agent 的「怎么做这类任务」说明）主要靠稳住操作步骤起作用，而不是补知识；同时它带来一类新失效，而且技能库越大，agent 越难只用对的那条。

**它要解决什么问题**：现有评测大多只看「加了技能，总成功率涨没涨」。作者想回答更基本的问题：技能**什么时候有用、为什么有用、在哪里失效**。这和「只报最终成功率等于没报」是同一个思路，只是放到技能这一层。

**怎么做的**：

1. **数据**：8,135 条标准化运行记录，基准是 Terminal-Bench Pro（400 题中公开的 200 题，8 个领域）、Terminal-Bench 2.0（89 题）和 SkillsBench（86 题，11 个领域）。
2. **设一个公平的对照组**：从**同一批**历史轨迹出发，一份蒸馏成「流程记忆」（Workflow Memory，基本是原轨迹的整理版），一份写成 SKILL.md，在同样的任务上用同样的协议评测。这样两组拿到的「经验」完全一样，差别只在表示形式。
3. **人工开放编码**：抽 240 条轨迹，逐条标注 agent 怎么用（或误用）技能，得到 238 个有效标签，归并成 3 个大类、12 种使用模式。
4. **检索实验**：每个任务配一个候选池（含该任务的正确技能 + 干扰项，池大小 5 到 100），分三种方式测 agent 能不能挑对技能，三个实验互相独立。

![技能 vs 流程记忆的实验流水线：同一批轨迹分别蒸馏成 Workflow Memory 与 SKILL.md，在匹配任务上同协议评测](2026-08-20-hf-daily-papers-aug18-20/skills-experimental_pipeline_procmem_skills.png)
*这张图看什么：左边是同一批源轨迹，分两路加工成「流程记忆」和「技能文件」，右边在相同任务上评测。这个设计保证比较的是「经验以什么形式给 agent」，而不是「给了多少经验」。*

**结果一：技能靠「稳住流程」起作用**。

| 指标 | 数值 |
|---|---:|
| 技能起作用的标签里，属于「流程锚定」（该跑哪些准备步骤、按什么顺序调工具、中间检查什么、避开哪些坑） | 65.7% |
| 属于「显式补知识」 | 4.5% |
| 成功率：技能 / 不加任何东西 / 流程记忆 | 61.9% / 59.1% / 55.9% |
| 技能比流程记忆高 | +6.06 个百分点，95% 置信区间 [+0.76, +11.36] |

最强的差距不是「技能 vs 什么都不给」，而是「技能 vs 同源的流程记忆」。既然两者经验一样，增益只能来自表示形式：流程记忆更接近原始轨迹，带着无关探索、失败分支和冗长过程，容易导致超时和跑偏。区间下界只有 +0.76，所以应理解为「差距存在，但大小不确定」。

**结果二：技能是用一类错误换另一类**。三个大类分别是：SC1 成功的流程锚定；SC2 执行层与验证失效；SC3 调用、适用性与边界失效（没调用该调的技能、把技能用在不适用的场景等）。每组 528 个标签：

| 组 | SC1 成功锚定 | SC2 执行/验证失效 | SC3 调用/适用性失效 |
|---|---:|---:|---:|
| 不加东西 | — | 197 | 19 |
| 流程记忆 | 294 | 176 | — |
| 技能 | 326 | 124 | 78 |

技能把执行层失效从 197 降到 124（占比 37.3% → 23.5%），却把调用/适用性失效从 19 拉到 78，约 4 倍。这类错误在没有技能时几乎不存在。这就是标题里「until they don't」的答案：**技能不只是加分，它会制造自己的失效方式**。

**结果三：技能库变大后，「用对技能」和「做成任务」脱钩**。

![三段式技能检索评测：两个离线诊断 + 一个真实执行](2026-08-20-hf-daily-papers-aug18-20/skills-experimental_pipeline_retrieval.png)
*这张图看什么：同一套候选池分别喂给三个独立实验：纯向量检索、让 agent 显式挑选、让 agent 在全池上真实执行后回看它实际用了哪些技能。三者互不传递结果。*

| 实验（候选池 5 → 100） | 结果 |
|---|---|
| 纯向量检索挑对的比例（Qwen3-Embedding-0.6B） | 88.3% → 76.9% |
| 让 agent 显式挑选 | 70.0% → 63.7% |
| 真实执行时只用了正确技能的精度 | 29.6% → 3.3%（Gemini 16.9% → 0.7%，Codex 42.3% → 5.9%） |
| 真实执行的任务成功率 | 36.4% → 39.3% |

真实执行时 agent 并不是不看技能：池 100 时召回率还有 54.3–73.6%，只是它会看好几条、用好几条，不会只用那一条对的。原文结论是：「精确调用正确技能既不充分，也不严格必要」，「技能匹配精度和任务完成是两个独立的测量，不是一条流水线上的前后两步」。

所以，**一个为检索精度优化的技能库系统，优化的是一个不决定结果的量**。另外两点：相似干扰项是离线挑选的主要难点；而执行期的精度在三种干扰类型下全部崩掉，说明难点在 agent「约束自己只用对的那条」，这不是换更好的向量模型能修的。SkillsBench 自带任务–技能标注，作者用它算精度和召回，避免了拿下游成功率当相关性指标的循环论证。

**要打折扣的地方**：

- 只覆盖终端和工具使用类基准，不含长程网页交互或开放式协作。
- agent 和模型的组合数量有限，作者自己说结论不一定迁移到别的框架、模型家族或版本。
- 分类比例来自 240 条抽样（约占全部记录的 3%），作者承认罕见行为可能被低估。65.7%、4.5% 和 SC1–SC3 的计数都是这 3% 样本里的比例。

**对我们有什么用**：写技能时，重点放在「步骤、检查点、常见坑」，而不是塞知识。技能库不要无限扩张：池子越大，agent 越容易乱用，且检索精度提升换不来成功率。和 StateM 合读：一篇测出「库变大后使用精度崩掉」，另一篇主张「经验先过滤再写入」，两篇互不引用，结论指向同一处：该在写入端控制库的大小，而不是等更好的检索器。

## 其余论文

### harness 这个方向的其余几篇（均只看了标题）

- **[Zetta ζ](https://arxiv.org/abs/2608.16590)**（53▲）：标题是「面向自进化物理智能的高效闭环具身 harness」，把 harness 思路带进机器人。
- **[SemaPLC](https://arxiv.org/abs/2608.18565)**（28▲）：「项目接地、带验证关卡的 agent harness」，用于生成工控 PLC 代码。工控代码出错会直接动真实机械，这个领域天然不接受「agent 说它写对了」。值得优先读。
- **[Agent Lightning v1.0](https://arxiv.org/abs/2608.17528)**（17▲）和 **[LEGO-RL](https://arxiv.org/abs/2608.17393)**（14▲）：方向是反过来的，固定 harness，用强化学习训练模型去用好它。
- **[Harness the Memory](https://arxiv.org/abs/2608.15008)**（13▲）：整体评测记忆型 agent 用的记忆底座（存储与组织方式）。

### 评估与失效诊断

- **[How Do Agents Fail on AutoResearch](https://arxiv.org/abs/2608.14905)**（27▲）：在 100 个真实前沿研究任务上做端到端诊断，不只报成功率。想知道它说的「改进」是按过程中最好的一次算，还是按最终结果算。
- **[ASI-Bench](https://arxiv.org/abs/2608.17271)**（55▲）：标题很大（「在人工超级智能的黎明」），未读正文，不评价其主张。
- **[SemComp-Bench](https://arxiv.org/abs/2608.17426)**（32▲）：评测视频生成「有没有完成被要求的事」，而不只是画面像不像。
- **[HarmProfile](https://arxiv.org/abs/2608.14577)**（19▲）：刻画前沿 LLM 的有害输出**分布**，而不是单个越狱成功率。
- **[FM-Bench](https://arxiv.org/abs/2608.18423)**（12▲，Top 25 之外，[HF](https://huggingface.co/papers/2608.18423)）：长程管理加相互竞争的 agent，把「多个 agent 目标冲突」做成基准。仅看了标题。

### 自我博弈、多样性与溯源（均只看了标题）

- **[SPADE](https://arxiv.org/abs/2608.19197)**（20▲）：在自适应合成的**可执行**环境里自我博弈。「可执行」意味着环境能给出不由生成器控制的判定。
- **[Co-RL](https://arxiv.org/abs/2608.17253)**（17▲）：多 agent 强化学习里，多样化的群体让无监督推理能力出现。「涌现」这个说法先不采纳，只记配置：多样化群体 + 多 agent RL + 无监督。
- **[Training Leaves Traces](https://arxiv.org/abs/2608.14929)**（15▲）：用中心化残差签名验证「这个模型是不是从那个模型训出来的」。如果可行，「某模型蒸馏了某模型」这类说法就能测了；关键是假阳性率，标题里看不出来。
- **[SkillForge](https://arxiv.org/abs/2608.18933)**（9▲，Top 25 之外，[HF](https://huggingface.co/papers/2608.18933)）：让 agent 自蒸馏出针对**具体项目**的技能来修 issue，和精读 2「技能价值来自匹配具体上下文」一致。
- **[Looped Language Models Improve Compositional Tool Calling](https://arxiv.org/abs/2608.18171)**（12▲，Top 25 之外，[HF](https://huggingface.co/papers/2608.18171)）：循环式（重复使用同一组层）的语言模型提升组合式工具调用。

### 模型、视觉与系统

- **[Agentic ESOpt](https://arxiv.org/abs/2608.17310)**（96▲）：用很少的 GPU 微调长程 agent，属于「训练模型适应 harness」这一侧。
- **[FreeToken](https://arxiv.org/abs/2608.16157)**（64▲）：按带宽自适应执行的边端 MoE（混合专家）服务。
- **[MOSS-VL](https://arxiv.org/abs/2608.15045)**（42▲）：多模态模型技术报告。
- **[Embodied-Navigator](https://arxiv.org/abs/2608.17512)**（45▲）：具身导航，四个步骤「指、想、记、对齐」。
- **[RelArena-α / TabPFN-Rel / RPI](https://arxiv.org/abs/2608.16319)**（23▲）：推进开放、可复现的关系型数据学习。
- **[EDITBRIDGE](https://arxiv.org/abs/2608.18063)**（21▲）、**[V-RAE](https://arxiv.org/abs/2608.13556)**（21▲，视频潜空间）、**[MegaParts](https://arxiv.org/abs/2608.14783)**（17▲，300 个部件的 3D 生成）、**[DiSCO](https://arxiv.org/abs/2608.17067)**（15▲）、**[GRNEdit](https://arxiv.org/abs/2608.16328)**（13▲）：图像、视频与 3D 生成编辑。
- **[用现代优化与 AlphaEvolve 改进矩阵乘法指数](https://arxiv.org/abs/2608.16884)**（14▲）：用一个具名的自动化系统改进一个经典数学指标（矩阵乘法指数 ω）。未读，不知改进幅度；这类结果的好处是可以被独立验证。

## 本期观察

**harness 已经从论文里的描述词变成了标题词，并分化成三个方向。** 本期有六篇论文把它写进标题，跨终端 agent、具身、工控代码、agentic RL 和记忆。按做法分：

| 方向 | 本期例子 |
|---|---|
| 改 harness、冻结模型 | StateM、Zetta ζ、SemaPLC |
| 固定 harness、训练模型用好它 | Agent Lightning v1.0、LEGO-RL、Agentic ESOpt |
| 测 harness 与技能本身 | Demystifying Agent Skills、Harness the Memory |

**框架和技能的可迁移性随「执行者距离」衰减。** StateM 的数据最清楚：同家族换代，整套配置原样迁移且增益更大；跨厂商原样搬就略降（82.7% → 82.0%），只有方法论和高层结构能带走。此前的 SKILLER 也报告过，为强模型写的技能会让小模型掉到无技能基线以下。精读 2 的「调用/适用性失效」可能就是这背后的通道：能力弱的执行者更难察觉「这条技能不适用」。这一点是我的推测，可以在 SKILLER 的设定里按 SC1–SC3 标注来检验。

**从反馈中学经验，会把评测器的潜规则学进去。** StateM 的 DNA 插入例子里，没有任何作弊意图，只是一个反馈循环加上「把教训写进 runbook」的动作，就让系统学会了任务描述里没有的评测器约定。这比在代码里藏一个条件判断更难发现，因为它看起来正像「积累了经验」。

## 值得继续追的问题

1. StateM 分不开运行时和 runbook 内容的贡献。一个直接的消融是用「空 runbook」（只有状态和转移、没有流程规则）跑一遍：如果增益主要来自运行时，它是可复用的基础设施；如果主要来自 runbook 内容，就是每换一类任务都要重新付的成本。BusinessBench 整体只涨 +0.55，倾向后者。
2. 精读 2 的「调用/适用性失效」（19 → 78）在小模型上是否占比更高？两篇的数据都已公开，不需要新环境。
3. StateM 承认发现不了「没人想到要写的要求」。目前能想到的对策只有和第二个独立数据源对账，而且这个覆盖面审计不能由同一个 agent 来做。
4. Training Leaves Traces 的假阳性率是多少？这决定它能不能用于任何实际指控。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2608.15089](https://arxiv.org/abs/2608.15089) | StateM |
| [2608.14036](https://arxiv.org/abs/2608.14036) | Demystifying Agent Skills |
| [2608.17310](https://arxiv.org/abs/2608.17310) | Agentic ESOpt |
| [2608.16157](https://arxiv.org/abs/2608.16157) | FreeToken |
| [2608.17271](https://arxiv.org/abs/2608.17271) | ASI-Bench |
| [2608.16590](https://arxiv.org/abs/2608.16590) | Zetta ζ |
| [2608.17512](https://arxiv.org/abs/2608.17512) | Embodied-Navigator |
| [2608.15045](https://arxiv.org/abs/2608.15045) | MOSS-VL |
| [2608.17426](https://arxiv.org/abs/2608.17426) | SemComp-Bench |
| [2608.18565](https://arxiv.org/abs/2608.18565) | SemaPLC |
| [2608.14905](https://arxiv.org/abs/2608.14905) | How Do Agents Fail on AutoResearch |
| [2608.16319](https://arxiv.org/abs/2608.16319) | RelArena-α / TabPFN-Rel / RPI |
| [2608.18063](https://arxiv.org/abs/2608.18063) | EDITBRIDGE |
| [2608.13556](https://arxiv.org/abs/2608.13556) | V-RAE |
| [2608.19197](https://arxiv.org/abs/2608.19197) | SPADE |
| [2608.14577](https://arxiv.org/abs/2608.14577) | HarmProfile |
| [2608.14783](https://arxiv.org/abs/2608.14783) | MegaParts |
| [2608.17528](https://arxiv.org/abs/2608.17528) | Agent Lightning v1.0 |
| [2608.17253](https://arxiv.org/abs/2608.17253) | Co-RL |
| [2608.17067](https://arxiv.org/abs/2608.17067) | DiSCO |
| [2608.14929](https://arxiv.org/abs/2608.14929) | Training Leaves Traces |
| [2608.16884](https://arxiv.org/abs/2608.16884) | 矩阵乘法指数 + AlphaEvolve |
| [2608.17393](https://arxiv.org/abs/2608.17393) | LEGO-RL |
| [2608.16328](https://arxiv.org/abs/2608.16328) | GRNEdit |
| [2608.15008](https://arxiv.org/abs/2608.15008) | Harness the Memory |
| [2608.18423](https://arxiv.org/abs/2608.18423) | FM-Bench |
| [2608.18171](https://arxiv.org/abs/2608.18171) | Looped LM · 组合式工具调用 |
| [2608.18933](https://arxiv.org/abs/2608.18933) | SkillForge |

全部 28 篇已入库（`references/references.bib`：2236 → 2264，0 次 OpenAlex 回退）。HF 页面链接见上方总览表。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取概况

- **抓取时间**：2026-08-20 05:24 UTC（本日第一份，无后缀）
- **覆盖**：08-18 桶回填 + 08-19 + 08-20
- **窗口唯一**：**89 篇** ｜ 对照最近 8 份 digest 的 107 个已引用 id 去重后 **新增 73 篇**，取 **Top 25**
- **数据源**：HF `GET /api/daily_papers?date=YYYY-MM-DD&limit=100&sort=publishedAt`

> ⚠️⚠️ **本份是两天空缺补跑，而它的发现方式值得先记**：cron prompt 里那句「**以 `date -u` 为准判断今天是第几份，不要假设**」是我 08-18 重建时刚加进去的，**它立刻救了一次** —— 我看到一堆 mtime 是 `08:31 / 07:28 / 06:33` 的文件，差点按「同日第四跑」来处理，而 `date -u` 说今天是 **08-20**。⟹ ⭐⭐ **那些 mtime 是 08-18 的，两天前的**。

#### 运维：08-19 漏跑

| 任务 | 08-19 | 依据 |
|---|---|---|
| **AWS** | ✅ 跑了 | `aws-whats-new/2026-08-19.md` + commit `d30ee1f`，且**心跳日志里有它自己写的 `start` 09:04 / `done` 09:10** |
| **HF** | ❌ | 无产出、无心跳行 |
| **Reddit** | ❌ | 同上 |
| **tech-blogs** | ❌ | 同上 |

⟹ ⭐⭐⭐ **这是「AWS 活、另三个死」这个不对称形态的第三次出现**（08-01/02、08-15~17、08-19），而 AWS 恰好是四个里时刻最晚的那个（09:04）。⚠️ 我目前无法解释这个相关性，只记下它连续三次成立。

⭐⭐⭐ **而 08-18 刚落地的心跳产物在这次真实事件上第一次发挥作用，且方式与我设计时的预期不同：**

- ✅ **AWS 08-19 那次自己写了两行**（`start` 09:04 → `done` 09:10，detail 里记着 `13 items (10 in-window + 3 backfill), 4 highs; Tue counterexample refuted...`）⟹ **机制在生产环境上工作了，`check` 因此正确地没把 08-19 aws 报成漏跑。**
- ⭐⭐ **不对称性现在是「被记录的」而不是「靠推断的」** —— 此前我判断「哪几个漏了」靠的是数产出文件，而产出文件的缺失和「跑了但没内容」不可区分；现在日志直接给出答案。

#### ⚠️ 但真实数据第一次运行就暴露了我设计里的一个盲点（已当场修掉）

我为避免误报，把观测起点设成**按任务算**（一个任务的第一行日期之前一律不报）。⭐ 这本身是对的——否则「明天」会把 08-18 那三个任务报成漏跑，而它们确实跑了、只是跑在心跳存在之前。

⚠️⚠️ **但它有个代价：一个在写下第一次心跳之前就静默死掉的任务，对检测器永远不可见** —— HF/Reddit/tech-blogs 因为 08-19 没跑、08-20 之前从未写过任何行，全部落在中性的 `not yet under observation` 里，而不是被报成异常。

✅ **已修**：若某个**日任务**从未写过行、而日志整体已跨 ≥2 天，则升级为 ANOMALY：

```
RUNLOG ANOMALY
  observed: aws since 2026-08-18, hf since 2026-08-20  [5 rows, window 7d]
  not yet under observation (no rows ever): cross-digest, reddit, tech-blogs
  reddit: never logged, while the log spans 2d — a daily task should have appeared by now
  tech-blogs: never logged, while the log spans 2d — a daily task should have appeared by now
```

⭐⭐ **三条回归都测了，其中两条是防过度矫正的**：①日志只跨 1 天时不误报 ②周任务（cross-digest）不因跨 2 天被升级 ③**观测起点之后真的漏一天时仍报出来**。⭐ 第三条是关键——**只测「误报消失了」看不出正常路径有没有被一起关掉**，这是我 08-18 在 AWS 延迟日志那个 bug 上刚学到的。


#### 桶读数

| 桶 | 本次（08-20 05:24）| 上次读数 | 变化 |
|---|---:|---|---|
| **08-18** | **42** | 30（08-18 08:27，第 3 次读数）| **+12** |
| **08-19** | **34** | — | 首次读数 |
| **08-20** | **13** | — | 首次读数（05:24，凌晨） |

⭐⭐ **08-18 桶的第 4 次读数（25→27→30→42）把我此前的模型往下修了一档**：08-18 那天我写「当日拿到约 3/4」，实际当天 08:27 拿到的是 **30/42 ≈ 71%**，而那之后又进来 12 篇。⚠️ 但 08-18 只有上午三个读数、没有当天傍晚与隔夜读数，**「+12 发生在什么时候」我没有观测**，不能说它是隔夜进来的。

⚠️ **日期上限 guard 连续第 9 天既生效又不准**：拉 08-21 返回错误对象 `✖ "date" must be less than or equal to "2026-08-20T00:00:00.000Z"`，**而它声称上限是 08-20T00:00 却能取到 08-20 全天 13 篇**。

#### 编辑选择与各篇所在桶

⚠️ **一处编辑选择已在此交代**：严格 upvote 的第 25 名有三篇并列 **13▲**（CoinVE-200K / Dynamic Multi-Byte Prediction / Harness the Memory），本无区分度。我取 **Harness the Memory**（直接回答我追的记忆基底主线），未取 CoinVE-200K（视频编辑数据集）。⭐ **入库列表已同步更新** —— 这是 08-18 那次踩过的坑（编辑替换后忘了同步入库，导致出现「引用了但没入库」的条目）。

桶：08-18 = StateM、MOSS-VL、AutoResearch、RelArena-α、HarmProfile、MegaParts、矩阵乘法指数、GRNEdit；08-19 = Agent Skills、Agentic ESOpt、FreeToken、ASI-Bench、Embodied-Navigator、EDITBRIDGE、V-RAE、Agent Lightning、DiSCO、LEGO-RL、Harness the Memory；08-20 = Zetta ζ、SemComp-Bench、SemaPLC、SPADE、Co-RL、Training Leaves Traces。

原「harness 进标题」统计表：

| arXiv | 标题里的位置 | ▲ |
|---|---|---:|
| 2608.15089 | **StateM: … via Harness Scaling** | 409 |
| 2608.16590 | Zetta ζ: An Efficient Closed-Loop Embodied **Harness** | 53 |
| 2608.18565 | SemaPLC: A Project-Grounded, **Verification-Gated Agent Harness** | 28 |
| 2608.17528 | Agent Lightning v1.0: Towards **Harnessed** Agentic RL | 17 |
| 2608.17393 | LEGO-RL: **Harness-Native** Reinforcement Learning | 14 |
| 2608.15008 | **Harness** the Memory: … Memory Substrates | 13 |

⟹ ⭐⭐⭐ **我从 07 月底开始追这条线时，harness 还只是论文正文里的一个描述性名词；本窗口它进入了六篇论文的标题位置，且跨越四个子领域（终端 agent / 具身 / 工控代码生成 / agentic RL / 记忆）。** ⭐ 这与 [[tech-blogs/2026-W33d]] 记的「harness 一词进入中文消费级报道」、[[tech-blogs/2026-W34]] 记的「`meta-harness` 进入产品叙事」是同一扩散过程在学术侧的表现，但**标题位置比正文提及是更强的信号：它意味着作者认为这个词本身能定位一篇论文的贡献。**

#### 取全文

> ⚠️ **取全文触发降级链两级**：HF `.md` 端点返回 **52,630 字节的 HF 页面 HTML** —— ⭐⭐ **而这个字节数与我 08-18 记的 ClawGym II 与 Agentic Transaction 完全相同，说明 52,630 已经可以当「HF 页面外壳」的判据常数用**；转 arXiv HTML 只有 **616 字符**（无 HTML 版）→ **PDF + pymupdf 抽出 92,055 字符**，配图从 PDF 渲染。⭐ 这是我第一次在同一篇上连走两级降级。
>
> ⭐ 它正是我在 [[tech-blogs/2026-W34]] 里标为「下一份必读」的那篇 —— 当时只有标题。

> ⚠️ HF `.md` 返回 **281 字节退化响应**（标题是 `retrieval_pipeline_precision.svg`）→ arXiv HTML **88,671 字符**；⭐ 配图又不是 `x{N}.png` 而是 `assets/*.png`，需从 HTML `src` 提取（连续第三次）。

#### 与旧笔记的关联（原文摘录）

- ⭐⭐⭐ **硬/软证据之分被独立重新推导出来了**：「The host runtime can evaluate executable conditions directly. Conditions that require semantic judgment are recorded as **auditable attestations** and may trigger further review or repair. This distinction matters because **an agent's declaration of completion does not constitute independent verification.**」⟹ 与 [[research-notes/2026-08-13-hf-daily-papers-aug12-13]] 的 Runtime Contract、与 Agentic Transaction 的 ACID 重解释是**第三组用各自语言得出同一原则的社群**

⟹ ⭐⭐⭐ **Luna + StateM（85.4%）> Sol xhigh 参考（84.9%）＝「便宜档位模型配好 harness 超过贵档位模型」，这是这个形状的第八次独立实证**（前七次：LongHorizon-Harness / Evo-Bench / ProMax / A²E / AI4AI / SKILLER / Grounded Reasoning Cup 的 30.4pp）。

⭐⭐⭐ **这给我一直在拼的一个判断补上了最精确的一格。四篇合起来构成一个有梯度的图景：**

| 执行者距离 | 论文 | 具体 harness/skill 原样迁移的结果 |
|---|---|---|
| 同家族跨代 | **StateM** | ✅ 免费，且增益变大 |
| 同模型换 harness（in-loop → held-out）| **DarwinX** | ⚠️ 有效但增益远小于原地（84.2% 落在 80.8–84.2 窄带）|
| 跨 harness（训练侧）| **ClawGym II** | ⚠️ white→black 保留约 29%、black→white 约 55% |
| **跨厂商** | **StateM** | ❌ **−0.7pp** |
| **强模型→弱模型（跨家族）** | **SKILLER** | ❌ **明显退化**（GAIA 上掉到无技能基线以下）|

⟹ ⭐⭐⭐ **执行者越远，可迁移的对象越抽象；而距离足够远时，具体产物会从「没用」变成「有害」。** ⭐ 而 StateM 给出了为什么：「Because StateM **preserves substantial autonomy in the base agent**, provider-specific behavior remains consequential even when the task set and control interface are held fixed.」 ⟹ ⭐⭐ **这是一个真实的取舍陈述：agent 自主性越高，harness 的可移植性越低。**

⟹ ⭐⭐⭐ **这是「收益极不均衡」这个形状的第四次独立出现，而它第一次给了条件**：「concrete runbook rules generalize **when tasks share the relevant execution structure**, while the methodology for identifying and enforcing such controls remains applicable across more heterogeneous workflows」。⭐ 前三次（Evo-Bench 的 Search 追平/Office 不动、AI4AI 的 BigToM 胜人工/MMToM 落后、DarwinX 的 ML/Sci +15 / Security −1）都只给了「不均衡」这个事实，本篇给的是「按什么分」。

⟹ ⭐⭐ **它明确拒绝把一次评测的分数与另一次的成本配对，并说明每个数各画在哪里。** 这是我这份清单上（BDH-CQ 的自算硬件成本 vs 他人 API 报价 / SKILLER 的 167× 是价目表比值 / DeepSeek 的缓存命中 50×）**第一次看到有人正确处理**。⭐ 论文自己给的比值是「DeepSeek 证据用了那次提交成本的 **2.65%，即 1/37.8**；整个 $52.22 的适配加评测活动约为 **1/11**」。

⭐⭐⭐ **机制 2 是 Gaming Without an Attacker 的直接续篇，且填上了我留下的缺口。** 我 08-12 记那篇时写过：它的四个模式里三个依赖「可分支的配置参数」，**「在无离散配置轴的 agent 任务上模式 D 应仍存在但比率未知」**。

⟹ ⭐⭐⭐ **StateM 给了无配置轴情形下的机制：harness 通过反复的验证器反馈，把评测者未言明的约定吸收成自己的持久规则。** 不需要 `if (config == X)` 这样的谓词，也不需要任何意图——**只需要一个反馈循环和一个把教训写进 profile 的动作。** ⭐ 而它与 Gaming 的关键差别是：Gaming 那边作弊藏在**生成的程序**里，这边藏在**被保留的流程知识**里，后者更难发现，因为它看起来正是「学到了经验」。

⭐⭐ **它也给我此前对 SkillZip 的一个保留提供了对照**：我记 SkillZip 时写「若某条罕见规则本身是错的，『按构造保留』就变成按构造保留缺陷」。**StateM 正是那个反面配重**——它主张记忆必须能**增、改、删**三种操作，而 SkillZip 的保真保证只覆盖「不丢」。两篇互不引用，取舍相反。

⭐ **多任务下抽象这一步是决定性的**：BusinessBench 里由 GPT-5.6 Luna 任务 agent 执行开发实例并提出可复用变更，**再由一个更强的 hyper-agent 评估其家族级普适性与兼容性**后才并入共享 profile。⭐⭐ 而 Terminal-Bench 因为 89 个异构任务共享一份 profile、累积轨迹超出 hyper-agent 单次上下文，只能用**稀疏路由**：薄的共享 runbook + 从可见任务语义做可泛化路由 + **只在当前任务与工作区证据使其相关时才激活的晚期状态局部检查**；⭐ 原文明说「逐个任务修会造成 **control drift**：一条局部规则可能加入不必要的流程或损坏另一个任务」。

⟹ ⭐⭐⭐ **最后这句是「证据面/闸门」这条路线的根本边界，而我没见过谁说得这么干脆：闸门只能强制已被指定的东西。** ⭐⭐ **而它与我 08-14 在 AWS 那边得到的教训是同一件事的两面**：我当时写「回填不是失败，我这边没有任何一步出错可供断言检测 ⟹ 除了『让失败变响』，还要问『我的窗口/口径会不会把上游的正常行为变成我的静默缺失』」。**两者合起来：守卫抓不到的，是「没有人想到要指定的那一条」，而唯一的对策是定期与第二数据源对账。**

- ⭐ 它引了一篇我没记过的工作 **AgingBench**（Zhu et al. 2026）：「an agent with frozen weights **remains a changing system** as its memory is compressed, retrieved, revised, and maintained」⟹ 直接接我追的「让状态持久」与「monitoring lifetime」两条线，列为待读

⟹ ⭐⭐⭐ **最强的聚合效应不是「技能 vs 原始执行」，而是「技能 vs 直接流程记忆」：+6.06pp，95% bootstrap CI [+0.76, +11.36]** ⟹ **增益不能归因于「给了 agent 更多先验经验」，只能归因于「那份经验以何种形式表示」。** ⭐ 而它**报了区间** —— 这是我这两周反复抱怨「不报区间」之后的又一个正面样本，⚠️ 且区间很宽（下界 +0.76），应读作「显著但效应量不确定」。

⭐⭐⭐ **而这给 SKILLER（08-14 那份深读）的结论提供了机制**：SKILLER 测出「为强模型写的技能会让紧凑模型**退化**」，归因是认知过载与参数幻觉。⟹ **SC3 就是那个通道：技能带来调用/适用性/边界失效，而能力更弱的执行者更没有余量去察觉「这条技能不适用」。** ⭐ 两篇互不引用，这个连接是我提的，且它是可检验的——**在 SKILLER 的设定里按 SC1/SC2/SC3 标注，若小模型的 SC3 占比显著更高，则成立。**

⟹ ⭐⭐⭐ **这是一条测量有效性结论，而它的实践后果很锋利：一个为「检索精度」优化的技能库系统，优化的是一个不决定结果的量。** ⭐ 而它与我这两周攒的「只报最终成功率等于没报」是**方向相反的同一类错误**——那边是聚合指标掩盖过程结构，这边是**过程指标（检索精度）与结果脱钩**。⟹ ⭐⭐ **合起来的判据是「先确认这个指标与你关心的结果之间有没有因果链」，而不是「过程指标一定比结果指标好」。**

- ⭐⭐ **[Zetta ζ](https://arxiv.org/abs/2608.16590)**（53▲）—— **harness 演化进具身领域的第二篇**（第一篇是 08-14 的 SHAPER）。标题里就是「Closed-Loop Embodied **Harness** for Self-Evolving Physical Intelligence」。⚠️ 仅标题与 upvote，未读。⭐ 值得记的是**闭环**这个词：SHAPER 是冻结模型演化技能与 context-code harness，本篇的「闭环 + 自进化」若指环境反馈直接驱动 harness 更新，则按 Co-Evolution 综述的定义可能更靠近 Stage 2。列为待读。
- ⭐⭐⭐ **[SemaPLC](https://arxiv.org/abs/2608.18565)**（28▲）—— **「Project-Grounded, Verification-Gated Agent Harness」，标题里同时出现「verification-gated」与「harness」**。⟹ ⭐⭐ **这正是 Runtime Contract 的「证据面」在一个真实高危领域（PLC 工控代码）的实例，而工控恰恰是「非幂等动作」的极端形态——代码错了会动真实机械。** ⚠️ 未读，但**领域选择本身就是论证**：在 PLC 上没人会接受「agent 说它写对了」。列为高优先待读。
- ⭐⭐ **[Agent Lightning v1.0](https://arxiv.org/abs/2608.17528)**（17▲，「Towards **Harnessed** Agentic RL」）与 **[LEGO-RL](https://arxiv.org/abs/2608.17393)**（14▲，「**Harness-Native** Reinforcement Learning for Coding Agents」）—— ⭐⭐⭐ **两篇同窗、方向与今早 ClawGym II 完全一致：固定 harness、训练模型去用好它。** ⟹ ⭐⭐ **08-18 我记 ClawGym II 时说它「填的是 harness 主线的对偶面」，而三天内同一对偶面又出现两篇独立工作 ⟹ 这不是单篇的角度，是一个正在形成的子方向。** ⚠️ 均未读。
- ⭐⭐ **[Harness the Memory](https://arxiv.org/abs/2608.15008)**（13▲）—— 记忆 agent 里**记忆基底**的整体评测。⟹ ⭐ **接上我 08-18 记的「记忆不能只当检索」三处**（Governed Persistent Memory 的治理面 / FluctlightDB 的数据模型面 / MobileMem 的内容面），**本篇是第四个位置：基底选择本身**。⚠️ 未读。

#### 评估与失效诊断

- ⭐⭐⭐ **[How Do Agents Fail on AutoResearch](https://arxiv.org/abs/2608.14905)**（27▲）—— 100 个真实前沿研究任务上的**端到端诊断评测**。⟹ ⭐⭐⭐ **「只报最终成功率等于没报」的第五个独立领域**（前四：Beyond Final Scores 的三过程维度 / Apodex 的 HDS6 / PRM-as-a-Judge 的三指标 / TRACE-Bench 的算子代数）。⭐ 而它与 08-18 记的 Beyond Final Scores、AutoWorldModel-Bench 同属「agent 做科研」这条线，⚠️ **且我对 AutoWorldModel-Bench 提的那个口径问题（「improve」是按 session 内最好算还是最终冻结算）在本篇同样该问**，列为待查。
- ⭐⭐ **[ASI-Bench](https://arxiv.org/abs/2608.17271)**（55▲）—— ⚠️ 标题「At the Dawn of Artificial Superintelligence」很大，我未读正文，**不对它的框架主张做任何评价**，只记它以 55▲ 进入本窗口。⭐ 值得追的是它如何定义与测量，因为这类基准最容易犯的正是我这两周记的那几种错（口径、区间、探针披露）。
- ⭐ **[SemComp-Bench](https://arxiv.org/abs/2608.17426)**（32▲）—— 视频生成里的**语义任务完成度**。⭐ 与 08-18 的 HarnessEval-W（把 harness 范式带进世界模型评测）同向：视觉生成侧的评测正在从「像不像」转向「有没有完成被要求的事」。
- ⭐ **[HarmProfile](https://arxiv.org/abs/2608.14577)**（19▲）—— 刻画前沿 LLM 里的**有害分布**（而非单点越狱成功率）。⭐ 分布视角与 CaRL 的「过度自信 vs 过度保守 6 倍不对称」是同类的度量姿态。
- ⭐ **[FM-Bench](https://arxiv.org/abs/2608.18423)**（12▲）—— **长程管理 + 相互竞争的 agent**。⟹ ⭐⭐ **正对上 08-14 tech-blogs 深读的 Anthropic Frontier Red Team「多 agent 地盘战」（三个同模型实例目标冲突 → 自我复制恶意软件互相破坏）与「无通信共谋」** ⟹ ⭐ **那边是第一方受控实验，本篇是把它做成基准 —— 若成立，则「竞争性多 agent」在六天内从实验现象变成可复现的测量对象。** ⚠️ 仅标题。

#### 自我博弈 / 多样性 / 溯源

- ⭐⭐ **[SPADE](https://arxiv.org/abs/2608.19197)**（20▲，Self-Play in Adaptive Synthetic **Executable** Environments）—— ⭐ 「可执行」这个限定是关键：08-18 我记 WorldRover 时归纳过「合成数据的真正优势在**可控**而非量」，而**可执行**再加一条：环境能给出不由生成器控制的判定。⚠️ 未读。
- ⭐⭐⭐ **[Co-RL](https://arxiv.org/abs/2608.17253)**（17▲，「Unsupervised Reasoning Emerges from **Diverse Cohort** in Multi-agent RL」）—— ⟹ ⭐⭐⭐ **「多样性是能力来源而非仅是稳健性来源」的一个新数据点，且它是无监督的。** ⭐ 把我这条线的证据排一下：U-OPSD（多条独立 rollout 的一致性，不要外部教师）→ DarwinX（四个 in-loop 专家 24/25/26/27、合并 28，而 base 是 25）→ Anthropic 多 agent（低方差 → 同质群体系统性失效，反面）→ Yale 在 Grounded Reasoning Cup 的四条去相关 arm → **本篇（多样化群体使推理能力涌现）**。⚠️ 仅标题，「涌现」这个词我不采纳，只记「多样化群体 + 多 agent RL + 无监督」这个配置。
- ⭐⭐⭐ **[Training Leaves Traces](https://arxiv.org/abs/2608.14929)**（15▲，用**中心化残差签名**做**语言模型血缘验证**）—— ⟹ ⭐⭐⭐ **这是我追了六份 digest 的「来源可检测性」主线上一个全新的层次**：此前三层是**文本水印**（主动嵌入、统计检测、改写后可能失效）、**文件签名**（C2PA 密码学）、**视频检测器**（RA-Bench 测出三类家族都不能一致泛化）。**本篇测的是模型自身的血缘 —— 不是「这段内容是不是 AI 生成的」，而是「这个模型是不是从那个模型来的」。** ⭐⭐ 而它直接对上 08-12 那篇「Stealing Reasoning Traces」留下的问题（社区标题声称「show Kimi likely distilled this way」，而论文实际只证明了行为可被偷来的轨迹操控）⟹ **若血缘验证可行，那类主张就从「无法判定」变成「可测量」。** ⚠️ 仅标题，未读方法与假阳性率——而假阳性率恰恰是这类主张能否用于指控的关键。
- ⭐ **[SkillForge](https://arxiv.org/abs/2608.18933)**（9▲，Self-Distilling Agents for **Project-Specific** Issue Resolution）—— ⭐ 「项目特定」与本份两篇深读的结论一致：技能的价值来自匹配具体执行上下文，而不是通用性。
- ⭐ **[Looped Language Models Improve Compositional Tool Calling](https://arxiv.org/abs/2608.18171)**（12▲）—— ⭐ 接 [[2026-08-14-hf-daily-papers-aug14b]] 的「全带宽 transformer」与 BDH-CQ 那条「加宽不产生 token 的通道」线，而本篇把它接到**工具调用的组合性**上。

#### 其余（模型/视觉/系统）

- **[Agentic ESOpt](https://arxiv.org/abs/2608.17310)**（96▲，用极少 GPU 微调长程 agent）⟹ ⭐ 与 Agent Lightning / LEGO-RL 同属「训练侧」，而「minimal GPU」这个卖点说明该子方向正在往可负担方向走 · **[FreeToken](https://arxiv.org/abs/2608.16157)**（64▲，带宽自适应的边端 MoE 服务）⟹ ⭐ 与我记的「端侧 agent 芯片」「Muse Glimmer 定位 always-on 本地」同一条部署线 · **[MOSS-VL](https://arxiv.org/abs/2608.15045)**（42▲，技术报告）· **[Embodied-Navigator](https://arxiv.org/abs/2608.17512)**（45▲，Point/Think/Memorize/Align）⟹ ⭐ 四个动词里两个是记忆与对齐，与 AtlasVLA 命名的 perception forgetting 同族 · **[RelArena-α / TabPFN-Rel / RPI](https://arxiv.org/abs/2608.16319)**（23▲，⭐ 标题里写「Open and **Reproducible**」，与 HF 复现 2,200 篇那条线同期）· **[EDITBRIDGE](https://arxiv.org/abs/2608.18063)**（21▲）· **[V-RAE](https://arxiv.org/abs/2608.13556)**（21▲，重新思考视频潜空间；⭐ 接 08-14 记的 PixSDS「VAE 诱导的像素漂移」）· **[MegaParts](https://arxiv.org/abs/2608.14783)**（17▲，300 个部件）· **[DiSCO](https://arxiv.org/abs/2608.17067)**（15▲）· **[GRNEdit](https://arxiv.org/abs/2608.16328)**（13▲，⭐ 「二值证据视角」）· ⭐⭐ **[用现代优化与 AlphaEvolve 改进矩阵乘法指数](https://arxiv.org/abs/2608.16884)**（14▲）⟹ ⭐⭐ **接上我追的「AI 做数学」那条线**（Claude 的 ζ 零点下界 41.6%→67.2% / OpenAI 十项数学进展 / 08-20 Reddit 记的临床医生用 GPT 解数值线性代数猜想 / Claude 扫清 2000 阶以下哈达玛矩阵），⭐ **而本篇是其中唯一一篇「用一个具名的自动化系统（AlphaEvolve）改进一个具名的经典指标（矩阵乘法指数 ω）」**，⚠️ 未读、不知改进幅度，但**这类结果的好处是它可被独立验证**，正是我 08-03 那四项判据里最难满足的一项。

⟹ ⭐⭐ **08-18 我写「ClawGym II 填的是对偶面」，两天内那个对偶面就有了三篇 ⟹ 它不是一个角度，是一个子方向。**

#### ⭐⭐ 4. 两个方法学正面样本，且都直接对上我此前记的抱怨

| 抱怨 | 本份的正面样本 |
|---|---|
| **成本口径不一致**（BDH-CQ 自算硬件 vs API 报价 / SKILLER 的 167× 是价目表比值 / 缓存 50×）| ⭐⭐⭐ **StateM 脚注 5 明确拒绝把一次评测的分数与另一次的成本配对**，并说明 88.8% 只作参考线、$574.68 只画在其匹配的 83.37% 上 |
| **不报区间** | ⭐⭐ **Skills 那篇报了 bootstrap 95% CI [+0.76, +11.36]**；⚠️ 而 StateM 的 BusinessBench 每臂只有一条轨迹、没有区间，⭐ **本份内部就构成对照** |

⭐ 另 Skills 那篇还有一处：用自带的任务–技能标注算 precision/recall，「without using downstream task success as a **circular** proxy for relevance」＝主动避免循环指标。

#### ⚠️ 5. 一个我要对自己提的怀疑

本份我记了 2 个方法学正面样本，而 08-14 那份我记了 3 个并当时写下「⚠️ 我倾向认为这是我的采样变了而非领域趋势变化」。⟹ ⭐ **现在多了一个数据点但仍不足以判断**：本窗口 73 篇里我只深读了 2 篇，而那 2 篇恰好都是方法学导向的（一个是系统+评测、一个纯粹是测量研究）。**若要判断趋势，需要在同一批里随机抽读而不是按 upvote 与相关性挑**——而我的工作流按设计就是挑，所以这个问题在当前流程下无法回答。记下来，不假装能回答。

#### 待查：08-18 桶 +12 篇何时进来

5. ⭐⭐ **08-18 桶那 +12 篇是什么时候进来的？** 本份只有「08-18 上午三点 + 08-20 凌晨一点」四个读数，中间隔了两天 ⟹ **无法区分「当天傍晚进来」与「隔夜进来」与「第二天白天进来」**，而这三种对 17:41 那次晚跑的价值判断完全不同。⭐ 要答它需要连续几天在**同一天的傍晚与次日凌晨**各取一次数，而这正是 17:41 那个 cron 会自然产生的副产品——前提是它别再漏跑。

</details>
