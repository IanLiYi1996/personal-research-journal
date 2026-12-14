# HF Daily Papers：12/10 ~ 12/14（周一首跑，A = B = 24，周末积压的策展批）

> **类型**：当日首跑（12-14 周一 07:58 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-12-13-hf-daily-papers-dec13b]]（12-13 17:41）。
> **读取时刻**：12-14 07:58 UTC，快照 `~/fetch-cache/hf81/`；基线 `~/fetch-cache/hf80/`（mtime 12-13 17:42）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。`date -u` 是 12-14 07:57，`runlog check` 只报今天这一班「start logged, done not yet」，没有空缺，所以这是 12-14 的第一份，不加后缀。

## Context

### 桶读数（id 集合差）

按五桶惯例，窗口从 12-10 起，12-09 桶滑出。

| 桶 | 12-13 17:42 | 12-14 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-10（周四） | 68 | 68 | 0 | 0 |
| 12-11（周五） | 50 | 50 | 0 | 0 |
| 12-12（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-13（周日） | 0（`[]`） | 0（`[]`） | — | — |
| **12-14（周一）** | — | **24** | 24 | — |

窗口唯一 **142** 篇，跨桶移动 0，消失 0。两次快照共有的 118 篇 upvote 逐篇比 **59 涨 / 0 跌 / 59 平**。

### 抓取前的预测（`hf81/PREDICTION.txt`，07:58 写，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-10 / 12-11 桶 | +0–3 | +0 / +0 | 成立 |
| 12-12 / 12-13 桶 | [0,5]，点 0 | 0 / 0 | 成立 |
| 12-14 首读 | 点 30，[10,55] | **24** | 成立（偏低 6） |
| A | 点 30，[10,58] | **24** | 成立 |
| 消失 | 0–2 | 0 | 成立 |
| 12-14 新 id 里 12-11（周五）日期 | 点 7，[1,15] | **9** | 成立 |
| 新 id 里 12-12 / 12-13 日期 | 0 | 0 | 成立 |

24 篇的 arXiv 日期：

| arXiv 日期 | 篇数 |
|---|---|
| 12-11（周五） | **9** |
| 12-10 | 6 |
| 12-09 | 3 |
| 12-08 | 3 |
| 12-07 | 1 |
| 12-06（周日） | 1 |
| 12-02 | 1 |
| 12-12 / 12-13 | 0 |

⭐ 12-07 那份把检验点修成「周一早上的隔夜增量里会有周五日期的论文（arXiv 周日晚公告），只有周六、周日早上没有上一个提交日的日期」。**这次是第二个读数，周五日期 9/24（12-07 是 7/27），成立**（n=2）。周一首读三次：33（11-30）· 27（12-07）· 24（12-14）。

⚠️ 那一篇 12-06 日期的（SiliconCoder）是周日提交。arXiv 周日也收稿，所以「12-06 是周日 ⟹ 不该有」不是一个规则；我预测里只写了 12-12/13 为 0，没写其他周末日期。

### 去重

- **A**（相对 `hf80` 新出现的 id）＝ **24**
- **B**（不在覆盖过 12-10 ~ 12-14 桶的 8 份 HF digest 已引用 id 里，`dec06-dec10` 到 `dec13b`）＝ **24**
- **B − A ＝ 0**，A∖B ＝ 0

**`A = B` 是成因①**：12-10 / 12-11 两桶的残留在 12-12 那两份已经写空（12-12 晚那份 B=0），所以两个口径只剩今天新出现的 24 篇。窗口与基线重叠四个桶，不是成因②。

### 项目 / 单位聚合

- **Robota-RSI 与 Frame Attention** 共 Song Han、Han Cai（NVIDIA / MIT HAN Lab），记一个单位。
- **Vibrics 与 AnyTool-Agent** 共 7 位作者（Haowen Gao、Shasha Guo、Haoran Chen、Liang Pang、Zhaoyang Liu、Xueqi Cheng、Huawei Shen，中科院计算所），记一个单位。
- 其余作者零交集 ⟹ 24 篇约 **22 个单位**。标题里以名词用 harness 的只有 Robota-RSI 一篇（IRD 标题里的 *Harnessing* 是动词）。

## 论文总览

全列 24 篇（▲ 为 07:58 快照读数）。

| # | arXiv | 标题 | ▲ | arXiv 日期 | 主题 |
|---|---|---|---|---|---|
| 1 | 2612.18627 | [Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces](https://huggingface.co/papers/2612.18627) | 45 | 12-11 | 具身 / 接口 |
| 2 | 2612.16318 | [LingSante-3.1-flash: Pushing the Frontier of Medical Intelligence](https://huggingface.co/papers/2612.16318) | 39 | 12-10 | 医疗 / OPD |
| 3 | 2612.17072 | [From My Robot to Yours: Turning Local Experience into Transferable Robot Skills](https://huggingface.co/papers/2612.17072) | 35 | 12-11 | 具身 / 技能迁移 ⭐ |
| 4 | 2612.17541 | [Benchmarking and Improving Robot Policies under Timing Shifts of Uncontrolled Partners](https://huggingface.co/papers/2612.17541) | 32 | 12-10 | 具身 / 评测 ⭐ |
| 5 | 2612.18985 | [Action-Conditioned Video World Model as a Generalist Robotic Data Platform](https://huggingface.co/papers/2612.18985) | 24 | 12-11 | 世界模型 / 数据 |
| 6 | 2612.15490 | [StreamJIT: Duplex inference for Timely Proactive Video Interaction](https://huggingface.co/papers/2612.15490) | 20 | 12-09 | 流式视频 |
| 7 | 2612.10413 | [SuperArt: Articulated Object Decomposition with Consistent Superquadrics](https://huggingface.co/papers/2612.10413) | 19 | 12-07 | 3D |
| 8 | 2612.18324 | [WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models](https://huggingface.co/papers/2612.18324) | 10 | 12-11 | 语音 / 蒸馏 |
| 9 | 2612.18226 | [CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information](https://huggingface.co/papers/2612.18226) | 8 | 12-11 | 世界模型 / agent ⭐ |
| 10 | 2612.13193 | [Robota-RSI: Toward Unified Harness Pre-Training, Consolidation, and Post-Training for Robot-Use Agents](https://huggingface.co/papers/2612.13193) | 8 | 12-08 | harness RSI ⭐⭐ |
| 11 | 2612.16368 | [ResiSight: Adapting Decoders to Visual Token Compression via On-Policy Self-Distillation](https://huggingface.co/papers/2612.16368) | 7 | 12-10 | OPSD / 压缩 |
| 12 | 2612.18943 | [Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model](https://huggingface.co/papers/2612.18943) | 7 | 12-11 | 图像生成 |
| 13 | 2612.09384 | [SiliconCoder: Learning to Code Professionally across the Semiconductor Design Flow](https://huggingface.co/papers/2612.09384) | 6 | 12-06 | 代码 / 半导体 |
| 14 | 2612.12662 | [Vibrics: Evaluating, Diagnosing, and Refining Video Generation Pipelines](https://huggingface.co/papers/2612.12662) | 6 | 12-08 | 评测 / rubric ⭐ |
| 15 | 2612.03282 | [Harnessing Intact Semantic Representation for Discrete Visual Generation](https://huggingface.co/papers/2612.03282) | 6 | 12-02 | 图像生成 |
| 16 | 2612.16349 | [Frame Attention: Frame-Aware Sparse Attention for Efficient Video Diffusion](https://huggingface.co/papers/2612.16349) | 5 | 12-10 | 视频 / 稀疏注意力 |
| 17 | 2612.12533 | [AnyTool-Agent: API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization](https://huggingface.co/papers/2612.12533) | 4 | 12-08 | 工具 RL |
| 18 | 2612.18631 | [Can We Linearize Transformers without Training? An Analysis of Random Feature Approximation for Attention Maps](https://huggingface.co/papers/2612.18631) | 3 | 12-11 | 线性注意力 |
| 19 | 2612.18043 | [Practice to Recover, Learn to Practice: Recursive Self-Improvement of Assembly Recovery through Real-to-Sim Practice](https://huggingface.co/papers/2612.18043) | 2 | 12-11 | 具身 / RSI |
| 20 | 2612.18167 | [MolParser-2-Evolving: A Self-Evolving OCSR System without Human Annotation](https://huggingface.co/papers/2612.18167) | 2 | 12-11 | 化学 / 自进化 |
| 21 | 2612.17741 | [SwingState: Benchmarking How AI Forecasters Search, Revise and Commit to Decisions](https://huggingface.co/papers/2612.17741) | 1 | 12-10 | 预测 agent / 评测 ⭐⭐ |
| 22 | 2612.14829 | [X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents](https://huggingface.co/papers/2612.14829) | 1 | 12-09 | 语音 agent |
| 23 | 2612.14598 | [VistaSpec: Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents](https://huggingface.co/papers/2612.14598) | 1 | 12-09 | 投机解码 / agent |
| 24 | 2612.17179 | [From Coverage to Checking: A Post-Training Recipe for SystemVerilog Testbench Stimulus and Checking](https://huggingface.co/papers/2612.17179) | 0 | 12-10 | 硬件验证 |

## 深入分析 1：Robota-RSI，把 harness 当作「预训练 → 合并 → 后训练」来改（8▲，NVIDIA）

**[Robota-RSI: Toward Unified Harness Pre-Training, Consolidation, and Post-Training for Robot-Use Agents](https://huggingface.co/papers/2612.13193)**（8▲，NVIDIA，含 Song Han、Han Cai）。全文取自 HF `.md`（64,954 字节真内容，不是 52,630 / 55,770 字节的页面外壳）。

![Robota-RSI 三阶段与模型训练的类比](2026-12-14-hf-daily-papers-dec10-dec14/robota-fig2-lifecycle.png)

*图：论文 Figure 2。上排把三个阶段与模型训练对照（虚线箭头是类比）；下排是 Opus 5.5 在源任务上的成功率、101 个双方都解出的 layout 上的执行时间、以及 RoboWild 30 次更新后的进度。*

### 做法

harness 记作 H = (P, L)：P 是策略（给控制器的指令），L 是可执行库（工具与技能）。模型权重全程不动，由一个 coding agent（Opus 5.5）读执行轨迹、改 P 和 L。

- **预训练**：27 个 RoboDojo 任务共用一个 H。reviser 拿共享 harness 的轨迹去对比「更早的任务专用 RSI 跑出的更强参考」，找出可复用的教训改进共享策略。有两道检查：策略里的工具引用必须存在、**拒绝出现任务专用名字**（防止共享 harness 偷偷变成按任务分支）。选版本看源任务集上的开发分与回退。
- **合并（consolidation）**：把反复出现的工具组合打包成技能，作为原生工具暴露（带名字、说明、JSON 参数）。目标写成约束优化：在成功率不低于预训练版的前提下最小化执行成本 C(H)，C 按未缓存输入 / 缓存输入 / 输出 token 分价计。技能是 ⟨(原语, 检查, 恢复)…⟩ 序列，每步失败最多恢复 R 次，恢复也失败就停下并返回失败的阶段和原因。
- **后训练**：给每个目标任务复制一份，只改策略 P，继承的工具库固定。

### 结果

| 设定 | 成功率 |
|---|---|
| Opus 5.5 无 harness | 31/340（9.1%） |
| ＋ 预训练 harness | 131/340（38.5%） |
| ＋ 合并后 Robota-Harness | 49.4% |
| PEAR（Qwen3.8-27B）无 → 预训练 → 合并（直接迁移） | 2.1% → 16.8% → 24.4% |
| GPT-6.2 Astra 无 → 预训练 → 合并（直接迁移） | 40.0% → 48.5% → 65.3% |
| Kimi K3.1 Pro 无 → 合并（直接迁移） | 5.6% → 25.3% |
| LIBERO-Long，Opus 5.5，新 adapter，未见初始状态 | 56% → 80% |

成本：101 个两版都解出的 layout 上，合并后完成时间 10.12 → 6.81 分钟、模型费用 $1.266 → $0.690（−45.5%）。机制是控制器不再写程序、改调原生工具，每次决策输出从约 2,840 token 降到 325；决策次数从 6.35 涨到 17.99、总 token 反而从 597K 涨到 783K，但输出 token（最贵的那部分）从 18,046 降到 5,846。⭐ **这是「token 更多但更便宜」的一个干净例子：只报总 token 会得出相反结论**，与 C(H) 分价计的设计一致。

### 读的时候要带上的四件事

**① RoboDojo 那组主数字是开发集上的。** 论文自己写「Both Opus 5.5 and the PEAR reference use layouts seen during development」，表 2 标题也是「across the development panel」。预训练和合并的选择都看源任务集上的开发分，评测又在同一批 340 个 layout 上 ⟹ **9.1% → 49.4% 是「在被优化的那批 layout 上」的读数，不是留出集**。真正的未见状态只有 LIBERO-Long（50 个配对 episode，56% → 80%，且作者写明工具参数是在 LIBERO 的开发初始状态上调的）。跨骨干那几行是另一种泛化（同 layout、换模型），不是换 layout。

**② 合并是一次改写，不是单调提升。** 合并让 67 个原本失败的 episode 成功，同时让 **30 个原本成功的变成失败**；净增 37 里有 17 来自两个任务（Make Kong 0→10、Tic Tac Toe 3→10），Build Tower 2→0，Generalization (random) 类别 37.1% → 35.7%。这与 12-01 TransHarness、12-05 Sharing Corrections 的「恢复 / 回退」拆分是同一个形状：**净增益是两股方向相反的流之差**，而论文自己报了两股（值得表扬）。

**③ RoboWild 的「最好开发进度」与最终测试差得很远。** 从 Robota-Harness 起步，30 次更新中最好的开发进度均值 0.682，按它选出的策略再跑 4 次的最终进度是 0.488；从零起步 0.412 → 0.293。⚠️ 两者都在同一个手工场景里重复执行（「All repeats use the same authored scene」），所以差值不是换场景造成的，而是「30 次里挑最好的一次」的选择乐观偏差。每个点只有 4 个 episode，原生成功率 6/40 vs 1/40。比较「三种起点谁更好」仍成立（同一套偏差作用在三者上），但 0.682 不能当能力读。

**④ 跨骨干迁移里，强模型吃掉的是同一批题。** GPT-6.2 Astra 用同一个 harness 解出 Kimi 86 个成功 episode 里的 81 个 ⟹ harness 迁移到弱骨干时，解出的大多是「强骨干也能解」的那批，不是新的能力边界。另外 PEAR 是 Qwen3.8-27B 的机器人后训练版，harness 由 Opus 演化而来；PEAR 只到 24.4%，⭐ 与 11-30 BaseRSI、12-09 HarnessTax 一致：**harness 能迁移，但到弱骨干时增益明显缩水**。

### 和这条线的关系

- RSI 多轮读数：这里的「递归」是 reviser 反复改 harness，模型权重固定、reviser 也固定 ⟹ 与 BaseRSI 相同，「改进后的东西再去提改进」没有发生。论文里的多轮是 RoboWild 30 次更新，给的是最好开发进度曲线（单调由构造决定，因为是 best-so-far），没有给每一步的实际进度。
- 设计上值得抄的两点：**拒绝任务专用名字**（共享 harness 的一个可机械检查的约束，防它退化成按任务分支）；**技能失败时返回失败阶段与原因**（诊断信息留在工具结果里，而不是靠模型事后自述哪里出了错）。
- ⚠️ 全文没有 Limitations 一节、没有种子或区间；每格 10 个 episode。

## 深入分析 2：SwingState，预测 agent 的「停下」决定几乎不携带信息（1▲，CMU 等）

**[SwingState: Benchmarking How AI Forecasters Search, Revise and Commit to Decisions](https://huggingface.co/papers/2612.17741)**（1▲，CMU，含 Chip Huyen、Niloofar Mireshghallah）。HF `.md` 返回 55,770 字节的页面外壳（以 `<!doctype html>` 开头），改取 arXiv HTML（736,390 字节，去标签时保留 `alttext`，正文 136,070 字符）。

![SwingState：保存并回放预测 agent 的中间状态](2026-12-14-hf-daily-papers-dec10-dec14/swingstate-fig1-teaser.png)

*图：论文 Figure 1。每周（T1–T5）保存每个 agent 的研究目标、搜索查询、市场报价和预测，之后可从任一保存点回放、只改一个因素。*

### 设定

7 个模型（Claude Haiku / Sonnet / Opus 5.5，GPT-6 Luna、GPT-6.1 Sol，Gemini 3.8 Flash、3.1 Pro）在 2026 美国中期选举前五周，每周预测 **506 场**选举结果，对照 Polymarket 价格；总共 121,236 条预测、23,465 条搜索记录公开。⭐ **前瞻收集**：预测都发生在结果揭晓之前，所以不存在回溯评测的时间泄漏（这正是我给交易 agent 评估提的第一条意见的做法）。回放时一次只改一个因素（证据、历史、市场价、来源署名、措辞、是否强制继续搜索等）。

### 结果

- **市场赢了每一个模型**：全部 506 场 Brier（×100）Polymarket 3.53 vs 模型 4.39–5.05；57 场竞争性选举 15.52 vs 19.88–23.26。**看到市场价之后仍然没赢**。
- **错在概率，不在排序**：模型挑对赢家的能力接近市场，但竞争性选举里概率系统性偏向共和党；把概率往市场价挪就能补上 87% 的差距。**所有模型的剩余分类错误都是「判共和党赢、实际民主党赢」** ⟹ 七个模型平均只把 Brier 降 0.05，因为错误是同向的（与 12-02 *Taught Alike, Graded Alike* 的「前沿模型错误相关 0.50」同一现象，这里落在预测上）。
- **搜索计划与查询脱节**：约 80% 的查询漏掉了研究目标里写明要查的东西；Opus 在 81% 的搜索里把「丑闻」列为目标，查询里只出现 1%。Opus 的查询保留计划内容 17%，GPT 两个是 60%。
- **证据是真的有用，不是「多了一段文字」**：回放 T5 状态，空证据包使 Brier +3.53 [2.10, 4.89]，换成离题搜索的「假证据包」+3.33 [1.93, 4.85]，两者差 −0.13 [−0.39, 0.12] ⟹ 假证据和没证据一样差，增益来自内容。⭐ 这是一个零基线做法：**拿一份长度相当的无关文本当对照**，与 11-26 换视频、12-01 删等长随机片段同族。
- **同一份民调，署名不同，移动幅度不同**：一份虚构的 48–44 民调署名领先方竞选团队 +2.3 点、无党派机构 +7.3、落后方竞选团队 +8.7。
- **加历史会变差**：证据 ＋ 市场价时 20.4，再加上前几周保存的历史变成 21.1，作者读作锚定在旧信念上。

### 「停下」那一节

允许最多五轮搜索、由模型自己决定是否继续。在 71 场里，回放「agent 已经选择停下」的状态、强制再搜一次：Brier 降 **0.90 [0.45, 1.43]**，与同一设计里 agent **自愿**多搜一次的增益（0.75）相当 ⟹ 论文原话「the agent's decision to stop searching is not highly informative about the expected value of the next search」。把这 0.92 拆开：新信息约 0.59，「给一次重新考虑的机会」约 0.33（用长度相当的假搜索作对照）。Claude Haiku 5.5 一轮后停下的比例 99.6%，强制多搜一次降 1.96。

⭐ **这与 11-30 晚那份的「过早放弃」三篇（Persist / Skeptic / Grok 4.7 纯文本收尾）是同一现象，而这里第一次有了可量化的对照**：被强制继续的增益 ≈ 自愿继续的增益 ⟹ 模型的「够了」判断与「下一步值多少」几乎无关。它也是「答对 ≠ 过程对」的一个实例，作者结论句就是「predictive accuracy can coexist with systematic weaknesses in the forecasting process」。

### 搜索与阅读能力分开

交叉实验让每个模型读其他模型的搜索结果：GPT-6 Luna 与 Haiku 搜到的结果让别的模型平均好 0.6；Opus 的搜索结果让别的模型变差 +0.7，但它读别人的结果收益最大。71 场最难的选举上，**Luna 搜、Opus 读 = 21.3**，单模型最好是 Sol 22.4、Opus 22.8。

⚠️ 这个 21.3 要打折：①是 49 个配对里**观察到的最好一个**（作者标 ★「best observed pairing」），没有对多重比较做校正，这一格也没报区间；②这 71 场单模型都在 22.4–24.3，离 50/50 猜测的 25 很近，差 1 分落在一个很窄的带里。可靠的是方向性的发现（搜索好与预测好分得开），不是那个最优组合。

### 读的时候要带上的

- 只有一次选举、一个国家、五周；条目之间高度相关（同一政党波）⟹ 506 不是 506 个独立样本。
- 「市场」本身是一个由人和其他模型共同定价的对象；agent 看到价格后只往价格挪约 27%（Gemini 约一半、Claude 约四分之一、GPT-6.1 Sol 几乎不动）。
- 搜索是实时的、不限发布日期（作者写明），所以「前瞻」只保证结果未揭晓，不保证检索到的报道质量一致。
- ⭐ 这套「保存中间状态 → 一次只改一个因素回放」的设计，可以直接搬到交易 agent 的评估上：对 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]] 补一条意见——**除了报收益，还要回放 agent 停止研究、下单的那个状态，强制多查一次，看结果变不变**。

## 其余 22 篇（仅摘要）

### 具身：失败原因被指到接口、时机与数据标签上

- **[Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces](https://huggingface.co/papers/2612.18627)**（45▲，RLinf）：把 VLM 与机器人之间的动作 / 反馈层叫 Agent-Robot Interface（ARI），报告一个偏差-方差取舍——缺原语或缺闭环反馈造成近似偏差，冗余 API 与无约束写代码放大有限数据下的方差 ⟹ 性能对 ARI 表达力呈倒 U，最优在「刚好够用」处（Min ARI）。Lento 基于 Qwen3.8-27B，只用 6.6k 条纯仿真闭环 SFT 轨迹、无 RL、无真机数据；自报不计网络的端到端延迟 0.89s、比 GPT-6 Astra 快 10 倍以上。⭐ 与 Robota-RSI 放在一起看：两篇都说接口设计是主变量，但方向相反——Robota 往接口里不断加技能（合并成原生工具），Lento 主张砍到最小完备。两者不矛盾（一个在冻结的大模型上、一个在要训练的 27B 上），但「接口越丰富越好」不能当通则。
- **[From My Robot to Yours: Turning Local Experience into Transferable Robot Skills](https://huggingface.co/papers/2612.17072)**（35▲）：OpenSauce 把「与平台无关的任务技能」和「绑定平台的环境 MCP」分开，让 coding agent 把开发经验蒸馏成显式技能、另一个 agent 在新机器人上适配。sim-to-real 成功率 30.0% → 89.4%，适配成本 0.88 vs VLA/WAM 的 192（自报）；⭐ 作者观察到「何时停、多任务联合、示例顺序」这些训练里的选择在技能蒸馏里同样影响成本与迁移 ⟹ harness 的「训练超参」开始被当成研究对象。
- **[Benchmarking and Improving Robot Policies under Timing Shifts of Uncontrolled Partners](https://huggingface.co/papers/2612.17541)**（32▲，maum-ai）：CollaParte 让学到的策略只控左臂、右臂当「伙伴」改节奏。伙伴在交接处长停顿时 π₀.₅ 成功率 46% → 10%，⭐ **而把左臂按住等伙伴就恢复到 46%** ⟹「策略知道做什么，不知道什么时候做」。根因被指到 action chunking 的**动作泄漏**：等待期间预测的动作块里已经包含等待之后的出发动作，于是学会「猜何时走」而不是「等伙伴」。三种修法（替换为保持姿态 / 从 loss 中 mask / 学一个等待检测器）各把长停顿下的成功率提到 27–34%；真机 8s 停顿 22% → 50%。⭐ 这是一个干净的「零基线」：**按住不动的策略**就能看出失败在时机而不在动作。
- **[Action-Conditioned Video World Model as a Generalist Robotic Data Platform](https://huggingface.co/papers/2612.18985)**（24▲，港大）：Echo-RoboWorld 生成的每个数据包都带原始指令动作与来源出处，**刻意不打「任务成功」标签**（原文「without assigning a task success label」）；用保持 / 反转指令轨迹生成反事实未来来检查动作跟随。RoboTwin 上替换 20% 仿真头部视角 +52 Elo，更大比例反而伤害干净分 ⟹ 合成数据有最优比例。
- **[Practice to Recover, Learn to Practice](https://huggingface.co/papers/2612.18043)**（2▲）：RePract 用激光检测出「看起来成功但没装到位」的几何偏差，挑能复现这些失败的仿真模型生成恢复练习，多个独立 coding agent 改恢复程序、**用留出的仿真状态选下一轮程序**。sim-to-sim 71.7% vs 最强基线 52.3%。⭐ 「视觉上看起来成功」与「实际装上了」由一个独立传感器（激光）区分，与 12-03 的「验收读的东西必须是被验收方改不动的」同一取向。
- [SuperArt](https://huggingface.co/papers/2612.10413)（19▲，首尔大学）：多状态点云联合恢复共享超二次曲面分解与铰接运动，跨状态变化更小。

### 评测与流程

- **[Vibrics: Evaluating, Diagnosing, and Refining Video Generation Pipelines](https://huggingface.co/papers/2612.12662)**（6▲，中科院计算所）：按请求构造 rubric，**在看候选之前冻结**；Judge Agent 跨改写后的 prompt、过程轨迹和视频收集证据，区分「需求在改写时丢了」与「需求留在 prompt 里但没在视频里实现」。120 个请求上与专家排序一致 74.7%；rubric 引导把重复打分的标准差从 0.48 降到 0.13。⭐ 先冻结评分标准再看候选，与 12-01 那份记的 FrontierVideo 预注册评分同取向。
- **[CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information](https://huggingface.co/papers/2612.18226)**（8▲）：世界模型不再学「复现下一个观察」，而是由 agent 的任务结果选择它该表达什么、用什么形式（文本或代码）；两者共享一个骨干，7B / 9B 胜过若干 API 模型。⭐ 「偏好的形式随任务变、跨骨干稳定」是作者给出的「任务结果确实在塑造它」的证据。⚠️ 世界模型的预测由 agent 成败选择 ⟹ 它被优化成「对 agent 有用」而非「对世界忠实」，这正是该设计的目的，但也意味着它的输出不能被当作环境的客观描述来审计。
- [AnyTool-Agent](https://huggingface.co/papers/2612.12533)（4▲，与 Vibrics 同组）：从 API 组合自下而上合成任务、只用在新沙箱里重放通过的 API 序列当 RL 参考；EGPO 按动作打分并保持轨迹内优势总和不变，AppWorld 上比 vanilla GRPO 高 2.53–6.60pp。
- **[From Coverage to Checking: A Post-Training Recipe for SystemVerilog Testbench Stimulus and Checking](https://huggingface.co/papers/2612.17179)**（0▲，BSC）：指出现有做法把测试平台生成当「刺激生成、优化覆盖率」，而功能检查需要一群**有缺陷的设计变体**才能区分对错 ⟹ 程序化生成隐藏的网表级变异体。27B 在 CVDP cid013 功能检查上 36.2% pass@1，比前沿与 RTL 专用基线高 12.8pp。⭐ **覆盖率高 ≠ 能抓出错**，与 12-03 *Green CI, Swallowed Errors* 同一结构，这里在硬件验证。
- **[SiliconCoder](https://huggingface.co/papers/2612.09384)**（6▲，Zhiman AI）：半导体流程 27B 代码模型，知识树驱动数据飞轮，平均 70.93% vs 基座 52.47%，与其蒸馏老师 Kimi K3 持平。⚠️ 飞轮按「留出的树锚定任务」上的缺口定向收集数据 ⟹ 留出集同时被用来引导数据收集，评测集是否独立于它未说明（仅摘要）。

### 训练与蒸馏

- **[LingSante-3.1-flash](https://huggingface.co/papers/2612.16318)**（39▲，inclusionAI）：560B-A25B 开放权重医疗 MoE，2.4T token 医疗语料；多教师 OPD（MOPD）之外加 **E-MOPD 保留「与教师偏好写法不同但有效」的学生解**。⭐ 与 12-08 *Imitation Imports a Teacher's Mistakes* 同一关切的反面：那篇说模仿会引进老师的错，这篇说模仿会删掉学生对的另解。
- **[ResiSight](https://huggingface.co/papers/2612.16368)**（7▲）：视觉 token 压缩后做 OPSD，教师看全图可能教学生幻觉 ⟹ 对同一前缀分别问「全视角」与「只看保留 token」的教师，**两者分歧即依赖了被删证据**，据此降权。1% 保留率下更少肯定不存在的物体。⭐ 与 12-10 *Not All Teachers Reachable* 同一问题（教师信息学生拿不到），这里给了可逐 token 计算的检测。
- [WaveRL](https://huggingface.co/papers/2612.18324)（10▲）：TTS 教师与音频 LLM 词表不兼容 ⟹ 用波形当公共接口，冻结 TTS 计算条件对数似然当奖励做 GRPO。
- [Qwen-Image-2.1](https://huggingface.co/papers/2612.18943)（7▲，Qwen）：RGB/RGBA 对齐 VAE、分离后训练再用 OPD 合并；文本 token 级因果、图像 chunk 级因果使参考图 KV 可静态缓存，8 张参考图下端到端 6.70×。
- [MolParser-2-Evolving](https://huggingface.co/papers/2612.18167)（2▲）：在文献上大规模推理找难例，同时演化表示（E-SMILES）、数据与模型，无人工标注。

### 推理效率

- **[VistaSpec](https://huggingface.co/papers/2612.14598)**（1▲）：现有投机解码 drafter 在长程多模态 agent 里**加速随轮次持续衰减**，根因被定位到未剪枝的 drafter 缓存带着 RoPE 位置空洞、以及旧图像造成的目标隐状态偏移；按轮次压缩 drafter 上下文 ＋ 视觉门控特征校正，贪心输出逐字不变，最高 5.79×。⭐ **一个只在长程设定下出现的退化**，短任务基准看不到。
- [Frame Attention](https://huggingface.co/papers/2612.16349)（5▲，与 Robota 同组）：视频 DiT 每头的帧内空间注意力有跨帧跨输入复用的模板，离线标定后用来重建未精算的块；约 10% 精确注意力，比 FlashAttention 快 5.3×、端到端 1.7×，扩到 33B MiniMax-H3。
- [Can We Linearize Transformers without Training?](https://huggingface.co/papers/2612.18631)（3▲）：证明无偏随机特征近似 softmax 指数核的误差在实际输入配置下指数增长，少数大误差近似就足以拖垮下游 ⟹ 接 [[2026-08-12-topic-softmax-linearization-and-k3]]：**能把 A 近似成 B 的条件很苛刻**，这次是一个负面结果。
- [StreamJIT](https://huggingface.co/papers/2612.15490)（20▲，港科大 MMLab）：把答案准备与通知分开、并行推进；新指标 RFR 同时约束覆盖、时机与通知次数（含「无事件时不通知」），38.96% vs 骨干 15.58%。
- [X-Live](https://huggingface.co/papers/2612.14829)（1▲）：语音 agent 前端用双分支同时生成对话与工具控制；AsyncVoiceBench Pass@1 0.470 vs 0.230。
- [IRD](https://huggingface.co/papers/2612.03282)（6▲，西安交大）：离散扩散联合生成语义表征与图像 latent，自条件复用未提交的预测；ImageNet 256 FID 1.17。

## 趋势

1. **「停在哪里」成了被测量的对象。** SwingState 测出「agent 自己说够了」时强制再搜一次的收益与自愿再搜相同；CollaParte 测出策略会在伙伴还没准备好时提前出发；StreamJIT 把「无事件时不通知」写进指标。三篇三个领域，共同点是**把「何时停 / 何时动」从行为里分离出来单独计分**，而不是只看最终成功。
2. **接口是主变量，但没有统一的方向。** Robota-RSI 往 harness 里加技能、Lento 把接口砍到最小完备、OpenSauce 把技能与平台 MCP 分开。三者都显示接口的效应量大于模型本身（Lento 的 27B 自报比 Astra 快 10 倍、OpenSauce 的适配成本比 VLA 低两个数量级），但「加」还是「减」取决于骨干是冻结的还是要训练的。
3. **零基线 / 等长对照继续扩散**：SwingState 的「长度相当的离题证据包」与「长度相当的假搜索」、CollaParte 的「按住不动」、Echo-RoboWorld 的「保持 / 反转指令轨迹」。
4. **评测标准先冻结再看候选**：Vibrics 的 rubric 冻结、RePract 用留出仿真状态选程序、SystemVerilog 那篇用隐藏变异体。反面是 Robota-RSI 的主数字在开发 layout 上，论文写明了，但标题里的「RSI」很容易被读成留出集上的提升。

## Open Questions

- Robota-RSI 在 RoboDojo 上换一批未见 layout 会剩多少？LIBERO-Long 的 56% → 80% 是目前唯一的未见状态读数。
- SwingState 的「强制多搜一次」效应在竞争性选举与一边倒选举里是否不同？摘要只给了 71 场的汇总。
- CollaParte 的动作泄漏在其他 action chunking 策略（ACT、扩散策略）上是否同样存在？作者只报了 π₀.₅ 的数字（仅摘要）。
- 周一首读三次 33 / 27 / 24，周五日期占比 7/27、9/24。下一检验点是 12-21 周一，以及圣诞周的假日形态。

## References

| arXiv | 标题 |
|---|---|
| [2612.18627](https://huggingface.co/papers/2612.18627) | Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces |
| [2612.16318](https://huggingface.co/papers/2612.16318) | LingSante-3.1-flash: Pushing the Frontier of Medical Intelligence |
| [2612.17072](https://huggingface.co/papers/2612.17072) | From My Robot to Yours: Turning Local Experience into Transferable Robot Skills |
| [2612.17541](https://huggingface.co/papers/2612.17541) | Benchmarking and Improving Robot Policies under Timing Shifts of Uncontrolled Partners |
| [2612.18985](https://huggingface.co/papers/2612.18985) | Action-Conditioned Video World Model as a Generalist Robotic Data Platform |
| [2612.15490](https://huggingface.co/papers/2612.15490) | StreamJIT: Duplex inference for Timely Proactive Video Interaction |
| [2612.10413](https://huggingface.co/papers/2612.10413) | SuperArt: Articulated Object Decomposition with Consistent Superquadrics |
| [2612.18324](https://huggingface.co/papers/2612.18324) | WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models |
| [2612.18226](https://huggingface.co/papers/2612.18226) | CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information |
| [2612.13193](https://huggingface.co/papers/2612.13193) | Robota-RSI: Toward Unified Harness Pre-Training, Consolidation, and Post-Training for Robot-Use Agents |
| [2612.16368](https://huggingface.co/papers/2612.16368) | ResiSight: Adapting Decoders to Visual Token Compression via On-Policy Self-Distillation |
| [2612.18943](https://huggingface.co/papers/2612.18943) | Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model |
| [2612.09384](https://huggingface.co/papers/2612.09384) | SiliconCoder: Learning to Code Professionally across the Semiconductor Design Flow |
| [2612.12662](https://huggingface.co/papers/2612.12662) | Vibrics: Evaluating, Diagnosing, and Refining Video Generation Pipelines |
| [2612.03282](https://huggingface.co/papers/2612.03282) | Harnessing Intact Semantic Representation for Discrete Visual Generation |
| [2612.16349](https://huggingface.co/papers/2612.16349) | Frame Attention: Frame-Aware Sparse Attention for Efficient Video Diffusion |
| [2612.12533](https://huggingface.co/papers/2612.12533) | AnyTool-Agent: API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization |
| [2612.18631](https://huggingface.co/papers/2612.18631) | Can We Linearize Transformers without Training? An Analysis of Random Feature Approximation for Attention Maps |
| [2612.18043](https://huggingface.co/papers/2612.18043) | Practice to Recover, Learn to Practice: Recursive Self-Improvement of Assembly Recovery through Real-to-Sim Practice |
| [2612.18167](https://huggingface.co/papers/2612.18167) | MolParser-2-Evolving: A Self-Evolving OCSR System without Human Annotation |
| [2612.17741](https://huggingface.co/papers/2612.17741) | SwingState: Benchmarking How AI Forecasters Search, Revise and Commit to Decisions |
| [2612.14829](https://huggingface.co/papers/2612.14829) | X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents |
| [2612.14598](https://huggingface.co/papers/2612.14598) | VistaSpec: Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents |
| [2612.17179](https://huggingface.co/papers/2612.17179) | From Coverage to Checking: A Post-Training Recipe for SystemVerilog Testbench Stimulus and Checking |

> 落盘核验（`scripts/hf_digest_verify.py`，核验于 12-14 08:04 UTC，对照 `hf81` 五个桶、mtime 07:58）：① 引用 24 个 id、不在窗口 0 · ② label↔标题不符 1（IRD 是刻意的方法名短 label）· ③ 图 2 张、未 resolve 0、未引用 0 · ④ 总览表 24 行 upvote 不符 0 · ⑤ 不在 `references.bib` 0。入库 24/24（3494 → 3518）。
