# HF 每日论文 · 12 月 14 日上午：AI 预测选举时，它说「查够了」的判断几乎不可信

> 本份覆盖 12-14（周一）上午新进 Hugging Face Daily Papers 的 24 篇论文，大多是上周四、周五提交、周末积压下来的。上一份见 [[2026-12-13-hf-daily-papers-dec13b]]，同日下午那份见 [[2026-12-14-hf-daily-papers-dec14b]]。

## 今天看什么

- **预测 agent 自己决定「不用再查了」，这个决定几乎不包含信息。** [SwingState](https://huggingface.co/papers/2612.17741) 让 7 个模型预测 2026 美国中期选举 506 场结果。在 agent 已经选择停下的地方强制它再搜一次，误差下降幅度和它自愿多搜一次差不多。所有模型都没赢过预测市场。**最值得读。**
- **不改模型，只改「外壳」，机器人任务成功率从 9% 到 49%。** [Robota-RSI](https://huggingface.co/papers/2612.13193)（NVIDIA）让一个 coding agent 反复改机器人 agent 的提示词和工具库。但这组主数字是在开发时见过的场景上测的，真正的未见场景只有一组：56% → 80%。
- **机器人和人协作时，失败常常是「时机不对」而不是「动作不对」。** [CollaParte](https://huggingface.co/papers/2612.17541)：伙伴停顿久一点，π₀.₅ 成功率从 46% 掉到 10%；让机械臂原地等伙伴，就回到 46%。
- **接口设计是机器人 agent 的主变量，但「加」还是「减」没有定论。** [Lento 1.0](https://huggingface.co/papers/2612.18627) 主张把接口砍到「刚好够用」；Robota-RSI 则往里不断加技能。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Lento 1.0](https://huggingface.co/papers/2612.18627) | 机器人 agent 的接口要「刚好够用」，27B 模型只用仿真 SFT | 45 |
| 2 | [LingSante-3.1-flash](https://huggingface.co/papers/2612.16318) | 560B 开放权重医疗 MoE，蒸馏时保留学生的有效另解 | 39 |
| 3 | [From My Robot to Yours](https://huggingface.co/papers/2612.17072) | 把机器人开发经验蒸馏成可迁移的技能，仿真到真机 30% → 89% | 35 |
| 4 | [CollaParte](https://huggingface.co/papers/2612.17541) | 伙伴节奏一变，机器人策略就失败；根因是动作块「提前出发」 | 32 |
| 5 | [Echo-RoboWorld](https://huggingface.co/papers/2612.18985) | 用动作条件视频世界模型给机器人造训练数据 | 24 |
| 6 | [StreamJIT](https://huggingface.co/papers/2612.15490) | 流式视频里「该说话时说话、没事不打扰」 | 20 |
| 7 | [SuperArt](https://huggingface.co/papers/2612.10413) | 从多个状态的点云恢复铰接物体的部件与运动 | 19 |
| 8 | [WaveRL](https://huggingface.co/papers/2612.18324) | 用波形当接口，把 TTS 的表现力蒸馏进音频 LLM | 10 |
| 9 | [CoWISE](https://huggingface.co/papers/2612.18226) | agent 与世界模型联合训练，世界模型学「对 agent 有用的信息」 | 8 |
| 10 | [Robota-RSI](https://huggingface.co/papers/2612.13193) | 把改 harness 拆成预训练、合并、后训练三步，模型权重不动 | 8 |
| 11 | [ResiSight](https://huggingface.co/papers/2612.16368) | 视觉 token 压缩后的自蒸馏，避免老师教学生幻觉 | 7 |
| 12 | [Qwen-Image-2.1](https://huggingface.co/papers/2612.18943) | Qwen 开放图像生成模型，多参考图时端到端快 6.7 倍 | 7 |
| 13 | [SiliconCoder](https://huggingface.co/papers/2612.09384) | 半导体设计全流程的 27B 代码模型 | 6 |
| 14 | [Vibrics](https://huggingface.co/papers/2612.12662) | 先冻结评分标准再评视频生成流水线 | 6 |
| 15 | [IRD](https://huggingface.co/papers/2612.03282) | 离散扩散同时生成语义表征和图像，ImageNet 256 FID 1.17 | 6 |
| 16 | [Frame Attention](https://huggingface.co/papers/2612.16349) | 视频扩散的稀疏注意力，比 FlashAttention 快 5.3 倍 | 5 |
| 17 | [AnyTool-Agent](https://huggingface.co/papers/2612.12533) | 数据稀缺生态里的工具调用 RL，用可重放的 API 序列当参考 | 4 |
| 18 | [Can We Linearize Transformers without Training?](https://huggingface.co/papers/2612.18631) | 证明不训练直接线性化注意力的误差会指数增长 | 3 |
| 19 | [RePract](https://huggingface.co/papers/2612.18043) | 装配失败后在仿真里练恢复，用留出状态挑程序 | 2 |
| 20 | [MolParser-2-Evolving](https://huggingface.co/papers/2612.18167) | 无人工标注、自我演化的化学结构识别 | 2 |
| 21 | [SwingState](https://huggingface.co/papers/2612.17741) | 回放预测 agent 的中间状态，测它怎么搜、怎么改、何时停 | 1 |
| 22 | [X-Live](https://huggingface.co/papers/2612.14829) | 语音 agent 边说话边调工具 | 1 |
| 23 | [VistaSpec](https://huggingface.co/papers/2612.14598) | 长程多模态 agent 里投机解码加速会逐轮衰减，给出修法 | 1 |
| 24 | [From Coverage to Checking](https://huggingface.co/papers/2612.17179) | 硬件测试平台不只追覆盖率，还要能抓出错误设计 | 0 |

## 精读 1：预测 agent 说「查够了」，可信吗？（SwingState，CMU 等，1▲）

**一句话**：SwingState 在 2026 美国中期选举前五周，每周保存 7 个模型预测 506 场选举的全部中间状态，再从任一状态回放、一次只改一个因素。结论是：模型都输给预测市场，而且它们「停止搜索」的决定几乎不反映下一次搜索还值多少。

**它要解决什么问题**：评估一个预测 agent，通常只看最后的预测准不准（用 Brier 分，即预测概率与真实结果之差的平方，越低越好）。但最终分数说不清它是哪里做得好、哪里做得差：搜得不对？读得不对？还是查得不够就停了？而且事后回测有「时间泄漏」，模型可能早就知道结果。作者想把过程拆开测。

**怎么做的**：

1. **前瞻收集**：7 个模型（Claude Haiku / Sonnet / Opus 5.5，GPT-6 Luna、GPT-6.1 Sol，Gemini 3.8 Flash、3.1 Pro）在选举前五周，每周对 506 场选举给出预测，对照 Polymarket 价格。预测都发生在结果揭晓之前，所以没有时间泄漏。总共 121,236 条预测、23,465 条搜索记录公开。
2. **保存中间状态**：每周保存每个 agent 的研究目标、搜索查询、看到的市场价和预测。
3. **一次只改一个因素回放**：从保存点重跑，只换证据、历史、市场价、来源署名、措辞，或者强制它继续搜索。

![图 1：SwingState 每周（T1–T5）保存每个 agent 的研究目标、搜索查询、市场报价和预测，之后可以从任一保存点回放](2026-12-14-hf-daily-papers-dec10-dec14/swingstate-fig1-teaser.png)
*这张图看什么：上排是 10 月 6 日到 11 月 3 日的五个保存点；左边是一次预测的流程（搜索前预测 → 搜索 → 搜索后预测 → 看市场价 → 最终预测）；右边三个框是可以替换的因素（搜索、修正、停止）。关键是能回到某一步、只改一处再跑，每个结论都有只差一个因素的对照。*

**结果**：

| 检查项 | 结果 |
|---|---|
| 全部 506 场的 Brier（×100） | 市场 3.53，模型 4.39–5.05；看到市场价后仍没赢 |
| 57 场竞争激烈的选举 | 市场 15.52，模型 19.88–23.26 |
| 在 agent 已停下处强制多搜一次 | Brier 降 0.90 [0.45, 1.43]，与自愿多搜一次（0.75）相当 |
| 证据换成「长度相当、但离题」的搜索结果 | 和完全没有证据一样差（差值 −0.13 [−0.39, 0.12]） |
| 同一份虚构民调，署名不同 | 领先方竞选团队 +2.3 点、无党派机构 +7.3、落后方竞选团队 +8.7 |

这些数字说明三件事：

- **「停下」的判断不可靠。** 论文原话：「the agent's decision to stop searching is not highly informative about the expected value of the next search」。强制多搜的 0.9 分里，约 0.59 来自新信息，约 0.33 只是「多给一次重新考虑的机会」（用长度相当的假搜索作对照测出）。Claude Haiku 5.5 搜一轮就停的比例是 99.6%，强制多搜一次能降 1.96。
- **错在概率，不在排序。** 模型挑赢家的能力接近市场，但在竞争激烈的选举里，概率系统性偏向共和党；把概率往市场价挪就能补上 87% 的差距。所有模型剩下的分错都是「判共和党赢、实际民主党赢」。因为错的方向一致，七个模型取平均只把 Brier 降了 0.05。
- **证据确实有用，不只是「多了一段文字」。** 离题的假证据和没有证据一样差，说明增益来自内容本身。

另外两个发现：搜索计划和实际查询对不上，约 80% 的查询漏掉了研究目标里写明要查的东西（Opus 在 81% 的搜索里把「丑闻」列为目标，查询里只出现 1%）；把前几周的历史也给模型看，分数反而从 20.4 变差到 21.1，作者认为是锚定在旧判断上。

**搜索和阅读是两种能力**：让每个模型读别的模型搜到的结果，GPT-6 Luna 和 Haiku 搜到的东西让别人平均好 0.6，Opus 搜到的让别人变差 0.7，但 Opus 读别人的结果收益最大。在最难的 71 场上，「Luna 搜、Opus 读」得 21.3，好于单模型最好的 Sol（22.4）和 Opus（22.8）。

**要打折扣的地方**：

- 只有一次选举、一个国家、五周；同一政党的选举结果高度相关，506 场不是 506 个独立样本。
- 「Luna 搜、Opus 读 = 21.3」是 49 种组合里观察到的最好一个，没做多重比较校正，也没报区间；而这 71 场的单模型分数都在 22.4–24.3，离瞎猜的 25 很近。可信的是「搜得好和预测得好是两回事」这个方向，不是那个最优组合。
- 搜索是实时的、不限发布日期。「前瞻」只保证结果未揭晓，不保证检索到的报道质量一致。
- 看到市场价后，模型只往价格挪了约 27%（Gemini 约一半、Claude 约四分之一、GPT-6.1 Sol 几乎不动）。

**对我们有什么用**：这套「保存中间状态、一次只改一个因素回放」的做法，可以直接用在交易 agent 的评估上（见 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]]）：除了报收益，还要回放 agent 停止研究、准备下单的那个状态，强制它多查一次，看结论变不变。另外，「拿一段长度相当的无关文本当对照」是一个便宜好用的基线，可以区分「内容有用」和「只是多了上下文」。

## 精读 2：不改模型，只改「外壳」，机器人 agent 能变强多少？（Robota-RSI，NVIDIA，8▲）

**一句话**：Robota-RSI 让一个 coding agent（Opus 5.5）反复读机器人 agent 的执行记录，改它的提示词和工具库，分「预训练、合并、后训练」三步，模型权重全程不动。在开发用的场景上，成功率从 9.1% 涨到 49.4%，费用降了 45.5%。

**它要解决什么问题**：用大模型控制机器人时，模型外面那层「harness」（给模型的指令、可调用的工具和技能）往往决定成败，但通常是按任务手写的。作者想把 harness 当成可以「训练」的东西：先学一个多任务共用的版本，再压缩得更高效，最后按目标任务微调，类比模型的训练流程。

**怎么做的**：harness 记作 H = (P, L)：P 是给控制器的策略指令，L 是可执行的工具与技能库。

1. **预训练**：27 个 RoboDojo 任务共用一个 H。改写者拿共享 harness 的执行记录，和此前按单任务优化得到的更强版本对比，找出可复用的教训。有两道机械检查：策略里引用的工具必须真实存在；**不允许出现任务专用的名字**，防止共享 harness 偷偷变成「按任务分支」。
2. **合并（consolidation）**：把反复出现的工具组合打包成技能，作为原生工具（带名字、说明、JSON 参数）给模型调用。目标是在成功率不低于预训练版的前提下压低执行成本，成本按未缓存输入、缓存输入、输出 token 分别计价。技能由「原语、检查、恢复」三元组串成，某步失败最多恢复 R 次，仍失败就停下并返回失败的阶段和原因。
3. **后训练**：给每个目标任务复制一份，只改策略 P，工具库固定。

![图 2：上排把 harness 的三个阶段与模型训练对照；下排是源任务成功率、执行时间和下游适配进度](2026-12-14-hf-daily-papers-dec10-dec14/robota-fig2-lifecycle.png)
*这张图看什么：中间一列是关键，「locate → pick → place → check」这类每次都要现写的程序被打包成一个原生工具 `carry(obj, dst)`。下排三张柱状图分别是：成功率 9.1 → 38.5 → 49.4，执行时间 10.12 → 6.81 分钟，下游适配进度 0.293 / 0.392 / 0.488。*

**结果**：

| 设定 | 无 harness → 预训练 → 合并后 |
|---|---|
| Opus 5.5（340 个开发场景） | 9.1% → 38.5% → 49.4% |
| GPT-6.2 Astra（直接迁移） | 40.0% → 48.5% → 65.3% |
| PEAR（Qwen3.8-27B，直接迁移） | 2.1% → 16.8% → 24.4% |
| Kimi K3.1 Pro（直接迁移） | 5.6% → 25.3%（合并后） |
| LIBERO-Long，未见初始状态 | 56% → 80% |

成本上，在 101 个两版都完成的场景里，完成时间从 10.12 降到 6.81 分钟，模型费用从 $1.266 降到 $0.690。原因是控制器不再每步写程序，而是直接调原生工具：每次决策的输出从约 2,840 token 降到 325。决策次数从 6.35 涨到 17.99，总 token 从 597K 涨到 783K，但最贵的输出 token 从 18,046 降到 5,846。**token 更多但更便宜**，只看总 token 会得出相反的结论。

**要打折扣的地方**：

- **主数字是在开发场景上测的。** 论文写明「Both Opus 5.5 and the PEAR reference use layouts seen during development」。9.1% → 49.4% 是在被优化的那批场景上的读数，不是留出集。真正的未见状态只有 LIBERO-Long（50 个配对 episode），而且工具参数是在 LIBERO 的开发初始状态上调的。
- **合并不是单调变好。** 它让 67 个原本失败的 episode 成功，同时让 30 个原本成功的变成失败；净增的 37 个里有 17 个来自两个任务（Make Kong 0→10、Tic Tac Toe 3→10），Build Tower 反而 2→0。论文把两个方向都报了，这一点值得肯定。
- **「最好开发进度」与最终测试差很多。** RoboWild 上 30 次更新里最好的开发进度是 0.682，按它选出的策略再跑 4 次只有 0.488。两者是同一个场景，差距来自「30 次里挑最好」的选择偏差，所以 0.682 不能当能力读。每个点只有 4 个 episode。
- **迁移到弱模型时增益缩水，而且解出的多是强模型也能解的题。** GPT-6.2 Astra 用同一个 harness 解出了 Kimi 86 个成功 episode 里的 81 个；PEAR 只到 24.4%。全文没有局限性一节，没有种子或区间，每格 10 个 episode。

**对我们有什么用**：两条设计可以直接抄到 agent 工程里。一是**禁止共享 harness 里出现任务专用名字**，这是一个能机械检查的约束，防止「通用」框架退化成按任务分支。二是**技能失败时返回失败阶段与原因**，诊断信息留在工具结果里，而不是靠模型事后回忆哪里出错。评估时也要注意：标题里的「自我改进」若只在开发集上测，不能当成泛化提升来读。

## 其余论文

**具身智能：失败被归到接口、时机和数据标签上**

- **[Lento 1.0](https://huggingface.co/papers/2612.18627)**（RLinf，45▲）：把视觉语言模型和机器人之间的动作与反馈层叫作 ARI（Agent-Robot Interface）。缺原语或缺闭环反馈会带来偏差，API 冗余、允许随意写代码会在数据少时放大方差，所以性能随接口丰富度呈倒 U 形，最优是「最小完备」。Lento 基于 Qwen3.8-27B，只用 6.6k 条仿真闭环 SFT 轨迹，无 RL、无真机数据；自报不计网络的端到端延迟 0.89 秒，比 GPT-6 Astra 快 10 倍以上。和 Robota-RSI 方向相反，但前者训练 27B 模型、后者冻结大模型，两者并不矛盾。
- **[From My Robot to Yours](https://huggingface.co/papers/2612.17072)**（35▲）：OpenSauce 把「与平台无关的任务技能」和「绑定具体机器人的环境 MCP」分开，让 coding agent 把开发经验蒸馏成显式技能，另一个 agent 在新机器人上适配。仿真到真机成功率 30.0% → 89.4%，适配成本 0.88，对比 VLA/WAM 的 192（自报）。作者还发现何时停、多任务联合、示例顺序这些选择同样影响技能蒸馏的成本与迁移。
- **[CollaParte](https://huggingface.co/papers/2612.17541)**（maum-ai，32▲）：策略只控左臂，右臂当「伙伴」改节奏。伙伴在交接处长停顿时，π₀.₅ 成功率 46% → 10%；而把左臂按住等伙伴，就回到 46%，说明**策略知道做什么，但不知道什么时候做**。根因是 action chunking（一次预测一段连续动作）的「动作泄漏」：等待期间预测的动作块里已经包含了出发动作，模型学会的是「猜何时走」而不是「等伙伴」。三种修法把长停顿下的成功率提到 27–34%，真机 8 秒停顿从 22% 提到 50%。
- **[Echo-RoboWorld](https://huggingface.co/papers/2612.18985)**（港大，24▲）：用动作条件视频世界模型生成机器人数据，每个数据包带原始指令动作和来源，**刻意不打「任务成功」标签**；用保持或反转指令轨迹生成反事实未来，检查画面是否真的跟随动作。RoboTwin 上替换 20% 仿真头部视角 +52 Elo，比例更大反而有害，合成数据存在最优比例。
- **[RePract](https://huggingface.co/papers/2612.18043)**（2▲）：用激光检测「看起来装上了、其实没到位」的几何偏差，挑能复现这些失败的仿真模型生成恢复练习；多个 coding agent 改恢复程序，用**留出的仿真状态**挑下一轮程序。仿真到仿真 71.7%，最强基线 52.3%。
- [SuperArt](https://huggingface.co/papers/2612.10413)（首尔大学，19▲）：从多个状态的点云联合恢复共享的超二次曲面分解与铰接运动，跨状态更一致。

**评测与流程**

- **[Vibrics](https://huggingface.co/papers/2612.12662)**（中科院计算所，6▲）：为每个请求构造评分细则（rubric），**在看到候选视频之前冻结**；评审 agent 跨改写后的 prompt、过程记录和视频找证据，区分「需求在改写时丢了」和「需求还在但视频没做到」。120 个请求上与专家排序一致 74.7%；有 rubric 引导时，重复打分的标准差从 0.48 降到 0.13。
- **[CoWISE](https://huggingface.co/papers/2612.18226)**（8▲）：世界模型不再学「复现下一帧观察」，而是由 agent 的任务结果决定它该表达什么信息、用文本还是代码；两者共享骨干，7B / 9B 胜过若干 API 模型。注意：它被优化成「对 agent 有用」而不是「对世界忠实」，输出不能当作环境的客观描述。
- [AnyTool-Agent](https://huggingface.co/papers/2612.12533)（与 Vibrics 同组，4▲）：从 API 组合自下而上合成任务，只把在新沙箱里重放通过的 API 序列当 RL 参考；EGPO 按动作打分，AppWorld 上比普通 GRPO 高 2.53–6.60 个百分点。
- **[From Coverage to Checking](https://huggingface.co/papers/2612.17179)**（BSC，0▲）：硬件测试平台通常只追求覆盖率，但要判断设计对错，需要一批**故意有缺陷的设计变体**来测。作者程序化生成隐藏的网表级变异体，27B 模型在 CVDP cid013 功能检查上 pass@1 36.2%，比前沿和 RTL 专用基线高 12.8 个百分点。覆盖率高不等于能抓出错。
- [SiliconCoder](https://huggingface.co/papers/2612.09384)（Zhiman AI，6▲）：半导体全流程 27B 代码模型，用知识树驱动数据飞轮，平均 70.93%（基座 52.47%），与蒸馏老师 Kimi K3 持平。飞轮按留出任务上的缺口定向收集数据，评测集是否独立未说明（只读了摘要）。

**训练与蒸馏**

- **[LingSante-3.1-flash](https://huggingface.co/papers/2612.16318)**（inclusionAI，39▲）：560B 总参数、25B 激活的开放权重医疗 MoE，2.4T token 医疗语料。在多教师 OPD（on-policy distillation，学生在自己生成的回答上向老师学）之外，E-MOPD **保留学生「和老师写法不同但正确」的解**，避免模仿把对的另解抹掉。
- **[ResiSight](https://huggingface.co/papers/2612.16368)**（7▲）：视觉 token 压缩后做自蒸馏，看全图的老师可能教学生「看见」已被删掉的东西。做法是对同一前缀分别问「看全图」和「只看保留 token」的老师，两者分歧的地方就是依赖了被删证据，据此降权。保留 1% token 时更少说出不存在的物体。
- [WaveRL](https://huggingface.co/papers/2612.18324)（10▲）：TTS 老师和音频 LLM 词表不兼容，于是用波形当公共接口，用冻结 TTS 算条件对数似然当奖励做 GRPO。
- [Qwen-Image-2.1](https://huggingface.co/papers/2612.18943)（Qwen，7▲）：RGB/RGBA 对齐的 VAE，分开后训练再用 OPD 合并；文本按 token、图像按块做因果，参考图的 KV 可以静态缓存，8 张参考图时端到端快 6.70 倍。
- [MolParser-2-Evolving](https://huggingface.co/papers/2612.18167)（2▲）：在文献上大规模推理找难例，同时演化分子表示（E-SMILES）、数据和模型，不用人工标注。

**推理效率与生成**

- **[VistaSpec](https://huggingface.co/papers/2612.14598)**（1▲）：投机解码（小模型先猜、大模型验证）在长程多模态 agent 里，加速会随轮次持续衰减。原因是没剪枝的 drafter 缓存带着 RoPE 位置空洞，旧图像也让目标隐状态偏移。按轮次压缩 drafter 上下文加视觉门控校正，输出逐字不变，最高快 5.79 倍。这种退化只在长程设定下出现，短任务基准看不到。
- [Frame Attention](https://huggingface.co/papers/2612.16349)（与 Robota-RSI 同组，5▲）：视频 DiT 每个注意力头的帧内空间注意力有可跨帧、跨输入复用的模板，离线标定后用来重建没精算的块；只算约 10% 精确注意力，比 FlashAttention 快 5.3 倍、端到端 1.7 倍，扩展到 33B 的 MiniMax-H3。
- [Can We Linearize Transformers without Training?](https://huggingface.co/papers/2612.18631)（3▲）：证明用无偏随机特征近似 softmax 指数核，误差在实际输入下指数增长，少数大误差就足以拖垮下游。一个负面结果，相关背景见 [[2026-08-12-topic-softmax-linearization-and-k3]]。
- [StreamJIT](https://huggingface.co/papers/2612.15490)（港科大 MMLab，20▲）：流式视频交互里把「准备答案」和「开口通知」分开并行；新指标 RFR 同时约束覆盖、时机和通知次数（包括没事时不打扰），38.96%，骨干 15.58%。
- [X-Live](https://huggingface.co/papers/2612.14829)（1▲）：语音 agent 前端用双分支同时生成对话和工具控制；AsyncVoiceBench Pass@1 0.470，基线 0.230。
- [IRD](https://huggingface.co/papers/2612.03282)（西安交大，6▲）：离散扩散同时生成语义表征和图像 latent，并复用尚未确定的预测做自条件；ImageNet 256 FID 1.17。

## 本期观察

**「什么时候停、什么时候动」开始被单独测量。** SwingState 发现 agent 说「够了」时强制再搜一次，收益和它自愿多搜一样大；CollaParte 发现机器人在伙伴还没准备好时就出发；StreamJIT 把「没事时不说话」写进指标。三个领域的共同点是把时机从最终成功率里拆出来单独打分。只看成功率的评测，会把「做对了但时机错了」和「根本不会做」混在一起。

**接口设计的影响比换模型还大，但没有统一方向。** Robota-RSI 往 harness 里加技能，Lento 把接口砍到最小完备，OpenSauce 把技能和平台相关部分拆开。它们报告的接口效应都很大，但该加还是该减，取决于模型是冻结的还是要训练的。

**好的对照越来越便宜。** SwingState 用「长度相当的离题证据」，CollaParte 用「按住不动」，Echo-RoboWorld 用「保持或反转指令轨迹」，Vibrics 先冻结评分标准再看候选。反过来，Robota-RSI 的主数字在开发场景上测，论文虽写明了，但标题里的「自我改进」容易被误读成泛化提升。

## 留给后续的问题

1. Robota-RSI 在 RoboDojo 上换一批没见过的场景，成功率还剩多少？
2. SwingState 的「强制多搜一次」在竞争激烈和一边倒的选举里效果是否不同？摘要只给了 71 场的汇总。
3. CollaParte 的动作泄漏在 ACT、扩散策略等其他 action chunking 策略上是否也存在？作者只报了 π₀.₅（只读了摘要）。

## 参考文献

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

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日首跑（12-14 周一 07:58 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-12-13-hf-daily-papers-dec13b]]（12-13 17:41）。
> **读取时刻**：12-14 07:58 UTC，快照 `~/fetch-cache/hf81/`；基线 `~/fetch-cache/hf80/`（mtime 12-13 17:42）。
> cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。`date -u` 是 12-14 07:57，`runlog check` 只报今天这一班「start logged, done not yet」，没有空缺，所以这是 12-14 的第一份，不加后缀。

#### Context

#### 桶读数（id 集合差）

按五桶惯例，窗口从 12-10 起，12-09 桶滑出。

| 桶 | 12-13 17:42 | 12-14 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-10（周四） | 68 | 68 | 0 | 0 |
| 12-11（周五） | 50 | 50 | 0 | 0 |
| 12-12（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-13（周日） | 0（`[]`） | 0（`[]`） | — | — |
| **12-14（周一）** | — | **24** | 24 | — |

窗口唯一 **142** 篇，跨桶移动 0，消失 0。两次快照共有的 118 篇 upvote 逐篇比 **59 涨 / 0 跌 / 59 平**。

#### 抓取前的预测（`hf81/PREDICTION.txt`，07:58 写，先于 `curl`）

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

12-07 那份把检验点修成「周一早上的隔夜增量里会有周五日期的论文（arXiv 周日晚公告），只有周六、周日早上没有上一个提交日的日期」。**这次是第二个读数，周五日期 9/24（12-07 是 7/27），成立**（n=2）。周一首读三次：33（11-30）· 27（12-07）· 24（12-14）。

那一篇 12-06 日期的（SiliconCoder）是周日提交。arXiv 周日也收稿，所以「12-06 是周日，所以不该有」不是一个规则；我预测里只写了 12-12/13 为 0，没写其他周末日期。

#### 去重

- **A**（相对 `hf80` 新出现的 id）＝ **24**
- **B**（不在覆盖过 12-10 ~ 12-14 桶的 8 份 HF digest 已引用 id 里，`dec06-dec10` 到 `dec13b`）＝ **24**
- **B − A ＝ 0**，A∖B ＝ 0

**`A = B` 是成因①**：12-10 / 12-11 两桶的残留在 12-12 那两份已经写空（12-12 晚那份 B=0），所以两个口径只剩今天新出现的 24 篇。窗口与基线重叠四个桶，不是成因②。

#### 项目 / 单位聚合

- **Robota-RSI 与 Frame Attention** 共 Song Han、Han Cai（NVIDIA / MIT HAN Lab），记一个单位。
- **Vibrics 与 AnyTool-Agent** 共 7 位作者（Haowen Gao、Shasha Guo、Haoran Chen、Liang Pang、Zhaoyang Liu、Xueqi Cheng、Huawei Shen，中科院计算所），记一个单位。
- 其余作者零交集，所以24 篇约 **22 个单位**。标题里以名词用 harness 的只有 Robota-RSI 一篇（IRD 标题里的 *Harnessing* 是动词）。

#### 全文获取

- Robota-RSI：全文取自 HF `.md`（64,954 字节真内容，不是 52,630 / 55,770 字节的页面外壳）。
- SwingState：HF `.md` 返回 55,770 字节的页面外壳（以 `<!doctype html>` 开头），改取 arXiv HTML（736,390 字节，去标签时保留 `alttext`，正文 136,070 字符）。作者含 Chip Huyen、Niloofar Mireshghallah。

#### 原文中与本仓库旧笔记的对照（从正文移出）

- Robota-RSI 合并的「恢复 / 回退」拆分与 12-01 TransHarness、12-05 Sharing Corrections 同形状；harness 迁移到弱骨干时增益缩水，与 11-30 BaseRSI、12-09 HarnessTax 一致。RSI 多轮：reviser 反复改 harness，模型权重和 reviser 都固定，与 BaseRSI 相同，「改进后的东西再去提改进」没有发生；RoboWild 30 次更新给的是 best-so-far 曲线（单调由构造决定），没有每一步的实际进度。
- SwingState 的同向错误与 12-02 *Taught Alike, Graded Alike*「前沿模型错误相关 0.50」同一现象；「长度相当的无关文本」对照与 11-26 换视频、12-01 删等长随机片段同族；「停下」一节与 11-30 晚那份的「过早放弃」三篇（Persist / Skeptic / Grok 4.7 纯文本收尾）是同一现象，这里第一次有可量化对照；也是「答对 ≠ 过程对」，作者结论句「predictive accuracy can coexist with systematic weaknesses in the forecasting process」。前瞻收集是给交易 agent 评估提的第一条意见的做法。
- RePract 的独立传感器验收与 12-03「验收读的东西必须是被验收方改不动的」同取向；Vibrics 先冻结 rubric 与 12-01 FrontierVideo 预注册评分同取向；From Coverage to Checking 与 12-03 *Green CI, Swallowed Errors* 同结构；LingSante E-MOPD 是 12-08 *Imitation Imports a Teacher's Mistakes* 的反面；ResiSight 与 12-10 *Not All Teachers Reachable* 同一问题。
- 原总览表另有「arXiv 日期」「主题」两列，arXiv 日期分布见上方表格。

#### Open Questions（运维）

- 周一首读三次 33 / 27 / 24，周五日期占比 7/27、9/24。下一检验点是 12-21 周一，以及圣诞周的假日形态。

#### 落盘核验

> 落盘核验（`scripts/hf_digest_verify.py`，核验于 12-14 08:04 UTC，对照 `hf81` 五个桶、mtime 07:58）：① 引用 24 个 id、不在窗口 0 · ② label↔标题不符 1（IRD 是刻意的方法名短 label）· ③ 图 2 张、未 resolve 0、未引用 0 · ④ 总览表 24 行 upvote 不符 0 · ⑤ 不在 `references.bib` 0。入库 24/24（3494 → 3518）。

</details>
