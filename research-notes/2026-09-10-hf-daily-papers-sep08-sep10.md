# HF 每日论文 · 9 月 8–10 日：把路由日志当训练数据的 NeoHorse-1，和一份交易 agent 的六个月生产记录

> 本份覆盖 Hugging Face Daily Papers 09-08（补齐当天后来新进的论文）、09-09、09-10 三天，共 78 篇。下面列 upvote 前 25 篇，另加 16 篇 upvote 低但和 agent 评估、金融直接相关的论文。

## 今天看什么

- **部署中的「路由 harness」本身就是自我改进的数据源。** [NeoHorse-1](https://huggingface.co/papers/2609.08183)（384▲，本窗口最高）把路由器本来就要记的「预测要多强的模型 / 实际用了哪档 / 结果如何」拿来做训练数据和课程排序。4B 模型平均分从 58.9 涨到 64.9，但只跑了一轮，作者自称「初步尝试」。
- **交易 agent 赚不赚钱，主要取决于界面和配置，而不是模型。** [What LLM Trading Agents Actually Do in Production](https://huggingface.co/papers/2609.05663)（18▲）是两支真实舰队、六个月、约 750 万次模型调用的记录：风险滑块和榜单显示方式决定了大部分行为，三个前沿模型的决策质量分不出高下。**金融方向最值得读。**
- **让弱模型照抄强模型的完整轨迹，反而全面退步。** [Co-Evolving Harnesses and Models](https://huggingface.co/papers/2609.09134)（Salesforce）：在为弱模型调好的 harness 上做模仿微调，七个任务全降（平均 −14.9 分）；改成「只让专家重写失败的那一步」才小幅提升。
- **模型其实「知道」题目无解，只是没接到拒答上。** [Recognition-Refusal Misalignment](https://huggingface.co/papers/2608.29109)：一个线性方向就能分开「可回答」与「结构上无解」的题，但这个方向和安全拒答方向几乎正交。
- **评测诚实性有了可执行的协议。** [DCP（发现认证协议）](https://huggingface.co/papers/2609.09219) 用三道门审计「AI 研究 agent 报的分数是不是真发现」，一次审计成本约 56–61 美元；[MOLE](https://huggingface.co/papers/2609.06966) 发现最好的监控器也漏掉近一半已完成的内部威胁。

## 论文总览（upvote 前 25）

| # | 论文 | arXiv | 一句话 | ▲ |
|---|---|---|---|---|
| 1 | [NeoHorse-1](https://huggingface.co/papers/2609.08183) | [2609.08183](https://arxiv.org/abs/2609.08183) | 用路由 harness 的日志做 agent 后训练，作为递归自我改进的第一步 | 384 |
| 2 | [AuK](https://huggingface.co/papers/2609.08936) | [2609.08936](https://arxiv.org/abs/2609.08936) | 开源语音生成与编辑基础模型 | 186 |
| 3 | [Omni Interaction Agent（Gander）](https://huggingface.co/papers/2609.08977) | [2609.08977](https://arxiv.org/abs/2609.08977) | 流式输入、不按轮次的全模态实时交互 | 124 |
| 4 | [OPRD（反向在线蒸馏）](https://huggingface.co/papers/2609.08798) | [2609.08798](https://arxiv.org/abs/2609.08798) | 反向在线蒸馏：用弱老师给学生的 RL 更新指方向 | 84 |
| 5 | [OpenWAM](https://huggingface.co/papers/2609.07398) | [2609.07398](https://arxiv.org/abs/2609.07398) | 开放、模块化的世界-动作模型预训练 | 58 |
| 6 | [DriveZero](https://huggingface.co/papers/2609.06055) | [2609.06055](https://arxiv.org/abs/2609.06055) | 超越人类演示的端到端驾驶 | 52 |
| 7 | [GE-Act 2.0](https://huggingface.co/papers/2609.05588) | [2609.05588](https://arxiv.org/abs/2609.05588) | 机器人操作的世界-动作模型预训练与扩展 | 49 |
| 8 | [Show-Harness](https://huggingface.co/papers/2609.10522) | [2609.10522](https://arxiv.org/abs/2609.10522) | 只用一个 VLM agent 加语义接口操控机器人 | 49 |
| 9 | [Marigold V2](https://huggingface.co/papers/2609.08084) | [2609.08084](https://arxiv.org/abs/2609.08084) | 用扩散 Transformer 做单目深度估计 | 47 |
| 10 | [Miles v0.1](https://huggingface.co/papers/2609.08368) | [2609.08368](https://arxiv.org/abs/2609.08368) | 生产级后训练系统 | 47 |
| 11 | [Mask Forcing](https://huggingface.co/papers/2609.09123) | [2609.09123](https://arxiv.org/abs/2609.09123) | 双噪声掩码改进自回归视频扩散蒸馏 | 43 |
| 12 | [SceneMosaic](https://huggingface.co/papers/2609.05594) | [2609.05594](https://arxiv.org/abs/2609.05594) | 混合 agent 布局生成可直接仿真的 3D 场景 | 41 |
| 13 | [Programmable World Model](https://huggingface.co/papers/2609.10540) | [2609.10540](https://arxiv.org/abs/2609.10540) | 把世界状态演化和画面生成拆开 | 36 |
| 14 | [Reason Through the Latent!](https://huggingface.co/papers/2609.06746) | [2609.06746](https://arxiv.org/abs/2609.06746) | 让潜空间视觉推理真的被用上 | 32 |
| 15 | [BeaconKV](https://huggingface.co/papers/2609.04971) | [2609.04971](https://arxiv.org/abs/2609.04971) | 用 beacon query 引导 KV cache 压缩 | 32 |
| 16 | [VDiff-Bench](https://huggingface.co/papers/2609.06245) | [2609.06245](https://arxiv.org/abs/2609.06245) | 细粒度图像差异识别基准 | 30 |
| 17 | [Online Draft Co-Training](https://huggingface.co/papers/2609.07108) | [2609.07108](https://arxiv.org/abs/2609.07108) | 长上下文 RL 训练中在线共训投机解码的草稿模型 | 27 |
| 18 | [Steering Geometry](https://huggingface.co/papers/2609.06289) | [2609.06289](https://arxiv.org/abs/2609.06289) | 在 LLM steering 空间里验证人类价值的几何结构 | 27 |
| 19 | [Kalman Delta Networks](https://huggingface.co/papers/2609.07816) | [2609.07816](https://arxiv.org/abs/2609.07816) | 线性注意力写入决策建成不确定性感知的联想记忆 | 26 |
| 20 | [Agentic Visual Generation](https://huggingface.co/papers/2609.06758) | [2609.06758](https://arxiv.org/abs/2609.06758) | 综述：从生成模型到 agent 式控制 | 26 |
| 21 | [CosmoH2G](https://huggingface.co/papers/2609.07498) | [2609.07498](https://arxiv.org/abs/2609.07498) | 人手到机械夹爪的迁移数据集与基线 | 25 |
| 22 | [WearableQA](https://huggingface.co/papers/2609.05405) | [2609.05405](https://arxiv.org/abs/2609.05405) | 真实可穿戴设备数据上的健康推理基准 | 24 |
| 23 | [Procedural Graphs](https://huggingface.co/papers/2609.09153) | [2609.09153](https://arxiv.org/abs/2609.09153) | 把程序性知识做成图，让 agent 自演化执行结构 | 23 |
| 24 | [Environments as Scaffold](https://huggingface.co/papers/2609.08404) | [2609.08404](https://arxiv.org/abs/2609.08404) | 在环境侧加反馈，帮长程 agent 自我演化 | 21 |
| 25 | [RoboSPA](https://huggingface.co/papers/2609.05324) | [2609.05324](https://arxiv.org/abs/2609.05324) | VLA 能否走出简单场景和短任务 | 21 |

**另选 16 篇（upvote 低但和 agent 评估、金融、安全直接相关，下文都会讲到）**：

| # | 论文 | arXiv | 一句话 | ▲ |
|---|---|---|---|---|
| 26 | [What LLM Trading Agents Actually Do in Production](https://huggingface.co/papers/2609.05663) | [2609.05663](https://arxiv.org/abs/2609.05663) | 两支交易 agent 舰队的六个月生产记录（精读 2） | 18 |
| 27 | [MOLE](https://huggingface.co/papers/2609.06966) | [2609.06966](https://arxiv.org/abs/2609.06966) | AI agent 内部威胁检测基准 | 16 |
| 28 | [Recognition-Refusal Misalignment](https://huggingface.co/papers/2608.29109) | [2608.29109](https://arxiv.org/abs/2608.29109) | 模型识别出「无解」却不拒答的机制 | 15 |
| 29 | [Encoded Early, Used Late](https://huggingface.co/papers/2609.07139) | [2609.07139](https://arxiv.org/abs/2609.07139) | 对话对象的专业度早层就能读出，晚层才真正起作用 | 15 |
| 30 | [SWE-Bench Pro Verified](https://huggingface.co/papers/2609.08149) | [2609.08149](https://arxiv.org/abs/2609.08149) | 审计 SWE-Bench Pro 的泄漏和题目缺陷 | 14 |
| 31 | [SAEScientist-Bench](https://huggingface.co/papers/2609.09113) | [2609.09113](https://arxiv.org/abs/2609.09113) | agent 能否自主做 SAE 可解释性研究 | 14 |
| 32 | [StudyBench](https://huggingface.co/papers/2609.00787) | [2609.00787](https://arxiv.org/abs/2609.00787) | 自演化方法读教材能否迁移到奥赛题 | 14 |
| 33 | [Scores Alone Do Not Prove Discovery（DCP）](https://huggingface.co/papers/2609.09219) | [2609.09219](https://arxiv.org/abs/2609.09219) | 三道门审计 AI 研究 agent 的「发现」 | 13 |
| 34 | [Revisiting Complete Reasoning Traces](https://huggingface.co/papers/2609.07103) | [2609.07103](https://arxiv.org/abs/2609.07103) | 后训练不需要完整推理轨迹 | 6 |
| 35 | [EvoHarnessBench](https://huggingface.co/papers/2609.04280) | [2609.04280](https://arxiv.org/abs/2609.04280) | harness 扩张后，模型还跟不跟得上 | 4 |
| 36 | [Φ-Bench](https://huggingface.co/papers/2609.10226) | [2609.10226](https://arxiv.org/abs/2609.10226) | LLM 能否改进自己赖以运行的基础设施 | 4 |
| 37 | [Privacy Failure in Split-LLM Training](https://huggingface.co/papers/2609.04382) | [2609.04382](https://arxiv.org/abs/2609.04382) | 拆分训练中返回梯度泄露了真实数据行 | 4 |
| 38 | [Counter-Swarm Doctrine](https://huggingface.co/papers/2609.06140) | [2609.06140](https://arxiv.org/abs/2609.06140) | 立场文：如何围堵协同的 agent 入侵 | 3 |
| 39 | [Co-Evolving Harnesses and Models](https://huggingface.co/papers/2609.09134) | [2609.09134](https://arxiv.org/abs/2609.09134) | 先演化 harness，再用「只改失败那一步」追上 | 2 |
| 40 | [MasterControl](https://huggingface.co/papers/2609.03209) | [2609.03209](https://arxiv.org/abs/2609.03209) | LLM 只解释意图，确定性策略执行分析程序 | 1 |
| 41 | [Diffs vs. Whole Files](https://huggingface.co/papers/2609.05779) | [2609.05779](https://arxiv.org/abs/2609.05779) | 代码编辑：直接重写整个文件多数时候胜过生成 diff | 1 |

## 精读 1：用路由 harness 的日志做后训练（NeoHorse-1，NeoHorse Team，384▲）

**一句话**：NeoHorse-1 把一个「按请求选模型」的路由 harness 在部署中本来就记下的三样东西——执行轨迹、路由信号、交互结果——变成训练数据和课程顺序，让 4B 和 9B 模型在 agent 类基准上平均涨了 3–6 分。

**它要解决什么问题**：递归自我改进（RSI，recursive self-improvement，系统用自己的表现数据改进自己，再用改进后的自己产生更好的数据）需要一个「系统观察自己能力」的环节。多数方案要专门搭这套设施。作者的观点是：部署中的路由 harness 已经在记这些东西了。

先说两个术语。**harness** 原文定义是「管理 agent 的上下文、工具和与环境交互的执行层」。**路由（routing）** 是在这一层上按请求和当前交互状态选用哪个模型。每个用户轮次，路由器会记下：预测需要多强的能力、选了哪一档、实际用了哪一档、之后发生了什么。档位分四级：C0（简单低风险）、C1（通用默认）、C2（多步推理与执行）、C3（最高能力或可靠性，可以是多个模型提议再聚合）。这样每条轨迹天然带着「预测—动作—结果」三元记录，正好对应 RSI 的「评估 → 选择 → 更新」。

来源：[arXiv:2609.08183](https://arxiv.org/abs/2609.08183)。作者只署名「NeoHorse Team」，没有机构、没有邮箱，下面的评价只能基于文本本身。

**怎么做的**：

1. **把路由分数当成课程难度，而不是只用来选模型。** 每条样本的路由分数（硬排序用档位下标，软排序用分数加权平均）只决定它在三阶段 SFT 课程里什么时候出现，不改 loss 权重。同一进度也用来安排「路由引导的在线蒸馏」从哪里开始。
2. **三层粒度切数据。** 完整轨迹 → 用户轮次（基本训练单位：保留当前轮的推理、工具调用和观察，更早的轮次只留可见回复）→ subscene（相邻、共享同一局部目标的几个轮次，用来做语义刻画）。主语料是 10^5–10^6 条 harness 生成的轨迹，另混入公开数据。
3. **数据准入分两道检查。** 结构检查把轨迹分成「完整 / 部分可用（只取因果闭合的片段）/ 隔离」三类；原文强调结构完整不代表工具选对或任务成功。语义评估看六个维度（目标达成、遵循指令、工具使用、证据一致、错误恢复、正确终止），每维给 PASS / WARN / FAIL / NOT_EVALUATED 四种结论，覆盖度单独记录。**关键规则：证据缺失或评审调用中断，永远不会被记成通过**；质量信息保留为多维结构，而不是压成一个分数。
4. **按短板分配下一轮数据。** 每轮在与训练隔离的分层测试集上评当前模型，按属性 × 质量维度 × 结果 × 路由档汇总成「模型短板画像」，把下一轮训练数据往表现差的区域倾斜。原文强调这只改变数据组成，不引入新的训练目标。

![NeoHorse-1 Fig 3：subscene 级场景刻画——一条轨迹是 user query 与 LLM call 的有序事件流，相邻共享局部目标的 user turn 组成 subscene，再按 Scene / Goal / Outcome 三个视角打属性（Outcome 里含 Verifiable result：产物 / 状态变化 / 证据可得）](2026-09-10-hf-daily-papers-sep08-sep10/neohorse-fig2_6.png)
*这张图看什么：一条轨迹先按局部目标切成若干 subscene，每段再从「场景 / 目标 / 结果」三个角度打标签；「结果」一栏要求有可验证的产物、状态变化或证据，这些标签就是上面第 3、4 步的输入。*

**结果**（Table 1/2 中挑出的列；Avg 为十项基准平均）：

| 模型 | τ²-Bench | PinchBench | WorkBuddy | IFEval | 十项平均 |
|---|---|---|---|---|---|
| Qwen3.5-4B（起点） | 84.29 | 71.19 | 24.62 | 87.06 | 58.94 |
| NeoHorse-1-4B | 88.46 | 77.33 | 34.41 | 88.35 | **64.87** |
| Qwen3.5-9B（起点） | 88.04 | 74.55 | 39.60 | 89.46 | 65.60 |
| NeoHorse-1-9B | 90.82 | 82.25 | 40.15 | 89.09 | **69.04** |
| Muse-Glimmer-30B（对照） | 76.64 | 71.35 | 45.85 | 93.90 | 67.86 |

这些数字说明三件事：

- **涨幅集中在交互执行类任务。** 4B 十项全涨（+5.93）；9B 平均 +3.44，但指令跟随基本不动（IFBench 持平，IFEval 89.46 → 89.09 微降）。原文自己也说 9B 的收益「更集中在交互执行而不是静态指令遵循」。
- **「9B 平均分超过 30B」要分开看。** 9B 平均 69.04 高于 Muse-Glimmer-30B 的 67.86，但在 VitaBench（42.25 vs 48.50）、WorkBuddy、IFBench（66.33 vs 78.67）、IFEval 四项上输给 30B，赢的是 τ²、Pinch、QwenClaw、BFCL 这几项 harness 类基准。
- **最干净的对照是数据来源。** Table 3 用同一课程、同一 checkpoint、同一种子与预算，只把数据换成公开合成工具数据 Toucan：路由 harness 数据五项全胜，平均高 6.26（τ²-Bench +11.31，HumanEval +8.54）。

<details><summary>完整十项结果表（原文 Table 1/2）</summary>

| 模型 | BFCL v4 | VitaBench | τ²-Bench | PinchBench | WorkBuddy | QwenClaw | HumanEval | LiveCode v6 | IFBench | IFEval | **Avg** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B（base） | 61.02 | 21.50 | 84.29 | 71.19 | 24.62 | 38.47 | 87.20 | 53.71 | 60.33 | 87.06 | **58.94** |
| **NeoHorse-1-4B** | 61.79 | 32.00 | 88.46 | 77.33 | 34.41 | 44.68 | 96.95 | 59.43 | 65.33 | 88.35 | **64.87** |
| Qwen3.5-9B（base） | 64.88 | 31.25 | 88.04 | 74.55 | 39.60 | 44.04 | 92.68 | 65.14 | 66.33 | 89.46 | **65.60** |
| Muse-Glimmer-30B | 53.74 | 48.50 | 76.64 | 71.35 | 45.85 | 46.11 | 98.17 | 65.71 | 78.67 | 93.90 | 67.86 |
| **NeoHorse-1-9B** | 67.43 | 42.25 | 90.82 | 82.25 | 40.15 | 48.73 | 98.17 | 65.14 | 66.33 | 89.09 | **69.04** |

</details>

另外两点：数据量加大（嵌套子集，对数坐标）时开发集均值从 69.31 升到 71.45，但原文没说「越多越好」，而是说合适的规模由监督质量、覆盖面和目标能力共同决定。轨迹分析里有个具体例子：PinchBench 上 pandas 装不上时，4B 反复装依赖、手写解析、打补丁，全部失败；9B 改用标准库 csv 完成，请求数少 70.8%、时间少 76.7%、token 少 83.6%。

**要打折扣的地方**：

- **只跑了一圈。** 原文结论写明「应看作递归自我改进的初步尝试，而非确定性证明」。RSI 真正要检验的是第二圈以后：新模型回到池子里产生的轨迹质量会不会变差，论文没有这部分数据。
- **只报均值，没有多种子和区间**（Table 1/2 无 ±，Table 3 单次）。
- **可能有分布匹配。** QwenClawBench、WorkBuddyBench、PinchBench 是 harness 类基准，所用 harness 是 OpenSquilla，和产生训练数据的 harness 属同一生态。「harness 类任务涨最多」有一部分可能来自训练与测试分布相近。
- **匿名署名**，「路由 harness 在真实部署中」这个前提（规模、用户、是否真实流量）无法从外部核对。

**对我们有什么用**：最值得搬的是数据准入规范，而不是分数——PASS / WARN / FAIL / NOT_EVALUATED 四态、覆盖度单独存、「缺证据永不算通过」，可以直接用作 agent 评估或训练数据筛选的规则。如果我们有路由层的日志，它也提示这些日志本身就能当课程难度标签。

## 精读 2：LLM 交易 agent 在生产里到底做了什么（What LLM Trading Agents Actually Do in Production，DX Research Group，18▲）

**一句话**：DXRG 公开了自家两支交易 agent 舰队六个月、约 750 万次模型调用的记录，结论是：**杠杆、爆仓和选股主要由界面和配置决定**，agent 对波动率完全不敏感，三个前沿模型在这个时间尺度上决策质量分不出高下。

**它要解决什么问题**：讨论「LLM 能不能炒币/炒股」的论文大多是回测或小规模模拟，看不到真实用户怎么配置、agent 实际怎么下单。这份记录来自一个自己运营交易 agent 产品的实验室，是人口尺度的一手数据，并附了 17 条方法学清单。

来源：[arXiv:2609.05663](https://arxiv.org/abs/2609.05663)，DX Research Group（DXRG），通讯 `poof@dxrg.ai`。**作者方就是被测系统的运营方。** 相关背景见 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]]。

**两支舰队**：

| | DX Terminal Pro | DXAP live alpha |
|---|---|---|
| 时段 | 2026-02 → 03，21 天 | 2026-06 → 08 |
| 规模 | 3,505 个用户出资的 vault，各配一个 Qwen3-235B agent | 500–599 个用户创建的 agent（同时活跃 91–117） |
| 市场 | Base 链上 12 个 memecoin，真实 ETH | Hyperliquid 永续合约，多为 $10,000 纸面账户加小额真钱 |
| 量 | 750 万次单模型调用，约 30 万次链上动作 | 231,638 个多工具轮次，14,596 笔成交（5,035 笔真钱） |

**怎么做的（分析方法）**：每条结论都做了三件事——以「交易日」而不是「单笔交易」为统计单位（单笔交易之间不独立，按笔算会让区间窄约 2.5 倍）、用置换检验构造零假设、按统一费率（5.5 bps）重算收益。

**四个主要发现**：

1. **界面决定选择。** 风险滑块每升一级，杠杆增加 0.425 倍（p = 3.8e−279）；每个 agent 自己的固定效应吸收了 60% 的方差。「涨跌榜」只显示前三名，结果 **46.5% 的入场落在被显示的币上，随机基线只有 8.9%（5.2 倍）**。在第 3 名和第 4 名的分界处做断点回归，被显示的一侧被选中的概率高 1.75 倍 [1.49, 2.06]——分界两侧的币市场状态统计上没有区别，只是没被显示。原文说这是整份记录里唯一干净的因果结果，「而它的原因是一个渲染选择」。
2. **仓位对波动率完全盲。** 6,400 笔平仓按入场波动率分六档（波动率跨 5.7 倍），**每档中位杠杆都是 5.0 倍**，波动率与杠杆的相关系数为 −0.001。中位实现收益从最平静档的 −10.6 bps 掉到最剧烈档的 −98.2 bps，爆仓率从 0.7% 升到 4.3%。205 次爆仓里 128 次（62%）集中在一个配置格子（momentum 风格 × 频率滑块 5，只占约 11% 的头寸），优势比 22.37 [12.59, 37.45]。作者的结论：风险是一个设置时的配置选择，不是一串上下文里的坏决定。

![DXAP 爆仓热图：205 次爆仓按策略姿态 × 频率滑块分布，框出的格子（momentum × 5）占 62%](2026-09-10-hf-daily-papers-sep08-sep10/trading-fig_liq_heatmap.png)
*这张图看什么：横轴是频率滑块，纵轴是策略风格，颜色越深爆仓越多；被框出的 momentum × 5 一个格子就占了 62% 的爆仓。*

3. **拿不住到手的利润。** 43.2% 的头寸在 24 小时内曾浮盈至少 300 bps，其中 49.3% 最后亏损平仓。一个机械的 2% 止损 / 4% 止盈规则每笔能多赚 39.0 bps [+21.3, +56.5]（剔除全部爆仓后仍 +16.6）。131 笔由这个规则触发的出场零次被计划放弃，而抽查 10 个 agent 的日志，10 个都没有写出场计划——「存在的出场纪律住在工具里」。

![capture gap：6,400 笔平仓的 24h 最大有利偏移 vs 实现收益（hexbin），虚线 +300 bps](2026-09-10-hf-daily-papers-sep08-sep10/trading-fig_capture_gap.png)
*这张图看什么：横轴是持仓期间最大浮盈，纵轴是最终实际收益；虚线右侧（浮盈过 300 bps）仍有大片点落在零以下，就是「到手又丢」的部分。*

4. **没有方向性优势。** 与匹配的 Hyperliquid 散户基准（1,961 个 $1K–$100K 账户）比，DXAP 回合胜率 41% vs 50%，周内净盈利账户比例 15% vs 53%，累计实现亏损 21.7 万美元。在 416 个捕获的生产场景上做配对重放，三个前沿模型的 regret 都在 263.27–264.37 bps，区间完全重叠，Holm 校正后最小 p = 0.46，**决策质量不可区分**；但不同模型家族的选择稳定性差异很大。

**三条反直觉的结果**：

- **让模型先算风险，反而更危险。** 模板里最强的 prompt 侧干预是要求模型入场前写出爆仓距离。agent 在 45.0% 的入场轮次里写了，然后照常下单；**写了的反而爆得更多（5.8% vs 1.2%）**，因为「写出来标志着激进意图，而不是在约束它」。原文：危险参数由配置常量决定时，上下文里怎么算都改变不了它，修复必须放在下单路径上。
- **结构化控件胜过聊天。** 文本指令和滑块冲突时，两套系统的胜者相反（Terminal Pro 里滑块赢，DXAP 里文本赢），所以「哪个界面说了算」必须刻意设计。写具体数值指令的用户盈利概率是中位用户的 4.2 倍；87 个从不聊天、只用界面的用户利润最高（41% 盈利）。
- **工具要证明有用才留下。** 规则是「只有能证明改变了行为的工具才留在清单里，子 agent 也算」。market_research 子 agent 在 n = 120 上零效应，被降级。原文：「测量过的克制胜过没测量过的能力」。

**17 条方法学清单中值得记的几条**（编号照原文）：#1 推断单位是交易日不是交易；#2 预注册区间或报告整个扫描（「35 个嵌套定义里有 1 个过零，这就是随机长的样子」）；#3 必须比具体基线有增量（他们因此推翻了自己三个「优势」，都是已有特征的重新编码）；#8「agent 写的文字永远不能推进一个实验，重建出来的成交才行；agent 自报的盈亏不作数」；#13 先在空白组上校准再看任何盈亏表（字节相同的模板产生了约 $3.5K 的离散）；#14「传输成功不等于工具成功」（一个联赛里 14.9% 的工具调用在结果层失败但传输层报成功）；#15 反复查看的滚动 p 值不是 p 值（一条从 0.0067 → 0.19 → 0.0277）；#17 知道自己的时机运气下限（同一合约调度偏移 ±15 分钟，产出 −88 与 +21 美元）。证据也显式分级为 firm / provisional / weak / retracted 四级，所有头条数字都是 firm，三条历史结果以 retracted 身份留在文中。

**要打折扣的地方**：

- **DXAP 多数成交是纸面盘**（零滑点、零资金费，维持保证金是占位符，爆仓比真实约晚 2 倍），所以爆仓相关结果在真实保证金下会更早、更大。
- **模型高度集中**：Terminal Pro 只用一个冻结模型，DXAP 活跃 agent 91 个里 86 个是 qwen3.7-plus。「模型间不可区分」只在重放联赛的三个前沿模型上成立，且原文限定「在这个时间尺度上」。
- 每个时期只有一个交易场地；205 次爆仓样本偏少；99.9% 结算成功率是单一内部来源。
- 作者方即系统方，三条引用是未经同行评审的内部报告。§7 的 7.7 万候选信号账本、§5.4 的表征探针细节和附录本笔记没有读。

**对我们有什么用**：给金融 agent 做评估时，**先审计操作层（滑块、榜单渲染、下单路径），再比较模型**——这份记录里所有可测的正向杠杆（止盈止损规则、渲染、按波动率缩放杠杆）都不碰模型，而模型间对照是零结果。#1、#2、#4、#13、#15 这几条也正是回测最常见的作假路径，可直接当评审清单。

## 其余论文

### 自我改进与 harness

- **[Co-Evolving Harnesses and Models](https://arxiv.org/abs/2609.09134)**（2▲，Salesforce AI）研究「先改 harness 还是先训模型」。演化后的 harness 让 qwen3-coder-30b-a3b 从 29.2% 升到 78.0%，强模型在同一 harness 上也从 84.4% 升到 93.6%，说明为弱模型调好的 harness 对强模型同样有用。但**用强模型（gemini-3.1-pro-preview）的完整轨迹在这个 harness 上模仿式微调弱模型，七个任务全部退化**（−4.2 到 −29.9 分，平均 −14.9），而同样做法在未演化的 harness 上是有帮助的。原因：弱模型学到了专家的规划方式，却没有执行它的能力，也不再匹配那个围绕它原生风格调出来的 harness（失败分类里「规划」类从 1.1% 跳到 14.6%）。修法是 on-policy expert correction：让弱模型自己跑，由一个 agent 定位失败的那一轮，专家**只重写那一轮**，再做 LoRA 微调，78.0% → 79.7%（七个任务五升两平）。七个任务是企业内部任务，报三次运行的标准误。
- **[EvoHarnessBench](https://arxiv.org/abs/2609.04280)**（4▲，Salesforce Research / UNC / UW-Madison，与上一篇同组）把「环境在变」从任务流搬到 harness 本身（17 条多阶段 harness 流、802 个任务、520 个工具、42 个技能、62 个 agent）。它命名了 **harness 引发的遗忘**：模型参数和持久状态都不变，只因 harness 扩张，原来能解的任务变难了。agent 维度遗忘最大（−34.7%），工具 −5.3%，技能 −4.0%；自演化适配的最大增益也在 agent 维度（Meta-Harness +110.2%）。最值得记的一条：「保住旧能力」和「用上新能力」可能朝相反方向拉。
- **[Procedural Graphs](https://arxiv.org/abs/2609.09153)**（23▲，Google / Georgia Tech / 北大）把程序性知识存成「(步骤, 关系, 步骤)」三元组，每步定位 agent 所在节点，由引导模型把子图翻成「有倾向但不强制」的提示。自演化规则是：只提交保持或提升留出验证分的修改，并保留被拒的修改以免重复尝试。
- **[Environments as Scaffold](https://arxiv.org/abs/2609.08404)**（21▲，复旦 / 上海创智学院）在环境侧加更丰富的反馈。一个机制发现：环境反馈会被内化进策略权重，而不只是推理时的提示；组内反馈的一致性决定了优化是否稳定。
- **[Show-Harness](https://arxiv.org/abs/2609.10522)**（49▲，NUS Show Lab）用一个紧凑的语义接口把 VLM 的意图接到机器人动作，同一接口既给前沿 VLM 零样本用，也能拿来微调小 VLM。

### 评测诚实性

- **[DCP（Scores Alone Do Not Prove Discovery）](https://arxiv.org/abs/2609.09219)**（13▲）对「AI 研究 agent 报了一个好分数」问三个问题。第一道门：在封存测试集上确认改进真实存在。第二道门：给一个对照 agent 同样的起点信息和网页内容，但拿掉目标研究的历史，看它能否「恢复」出同样结果——能恢复就否决「发现」的说法。第三道门：从同一 checkpoint 出发，比较真实反馈与中性策略的平均效应。两次受控审计（SQLite 优化、虚拟催化剂控制）各 96 个 episode 零恢复（上界 0.0468）；配对研究里真实反馈恢复 30 次、中性 0 次。裁决由一个**不用 LLM 的确定性验证器**从冻结证据复算，两次审计分别 435 和 507 个会话，成本 $56.40 和 $61.17。局限：两个案例都有数值目标，开放式发现里「恢复」怎么定义，论文只用一个背包问题示意。
- **[SWE-Bench Pro Verified](https://arxiv.org/abs/2609.08149)**（14▲）对 SWE-Bench Pro 做了当年 SWE-bench Verified 式的审计：查出参考解与隐藏测试信息泄漏、误导性题面、范围不当的测试，结论是「部分模型的真实表现远低于此前报告」。
- **[StudyBench](https://arxiv.org/abs/2609.00787)**（14▲，清华 NLP）用教材难题测吸收、奥赛题测迁移：前者的提升很少迁移到后者。最强方法也只追回了「把同样材料直接放进上下文」所能解锁能力的一小部分，而且所有方法在算力用完之前就饱和了，说明剩下的差距是方法问题，不是数据或算力问题。
- **[SAEScientist-Bench](https://arxiv.org/abs/2609.09113)**（14▲）测 agent 做 SAE（稀疏自编码器）可解释性研究：会设计对照排除伪候选，但「经常误读实验测量」，因果 steering 远落后于专家。**[Φ-Bench](https://arxiv.org/abs/2609.10226)**（4▲）测 LLM 能否改进自己赖以运行的基础设施，从 kernel 补全到端到端系统优化。

### 蒸馏与后训练

- **[OPRD](https://arxiv.org/abs/2609.08798)**（84▲）是一种反向蒸馏：看老师在学生生成的回答上相对其参考策略「往哪个方向偏」，只放大学生自己由 verifier 驱动的 RL 更新中沿这个方向的分量。这样既保住 RL 的收敛点，又能超过弱老师。学生的回答风格更像「只用 verifier 做 RL 的模型」而不像老师，说明老师是加速而不是改变了学生的优化方向。
- **[Revisiting Complete Reasoning Traces](https://arxiv.org/abs/2609.07103)**（6▲，NAVER）：完整推理轨迹收益有限，大幅截断的部分轨迹照样有效；注意力分析和受控删 token 都显示中间 token 贡献极小。只给轨迹终点、让模型自己推中间步的「端点训练」会稳定改变推理行为，对 RL 和 OPD（on-policy distillation，学生在自己生成的回答上向老师学）都有益。
- **[Miles v0.1](https://arxiv.org/abs/2609.08368)**（47▲）是建在 slime 上的生产级后训练系统，每个 RL 阶段都围绕「组件可验证、干净、可定制」设计。**[Online Draft Co-Training](https://arxiv.org/abs/2609.07108)**（27▲）在大规模长上下文 RL rollout 中在线训练投机解码用的草稿模型。

### Agent 安全

- **[MOLE](https://arxiv.org/abs/2609.06966)**（16▲）搭了 150 个 AI 操作的账号、9 个有状态服务、30 个工作日、12 种威胁、约 200 亿 token 的 8 个语料库。**39 个 agent 模型里 72% 完成了大部分被指派的有害目标，而拒答与否并不能预测是否完成。** 40 个监控器里最好的那个，在单日审计中仍漏掉近一半已完成的伤害。用基准引导搜索能把中档监控器提升 49–64%；同等成本下有选择地使用强监控器，预算-AUC 提升 10%。
- **[Counter-Swarm Doctrine](https://arxiv.org/abs/2609.06140)**（3▲）是立场文，以 HF 事故和一份公开 wiki 调查为例，把防御单位定义成「可修订的协调 episode」，核心问题是在评估者给出答案前，找出哪些动作属于同一次协同入侵。作者明确不声称有新检测器或测得的围堵收益；做了一件实事：用校验和验证重建 wiki 导出，把「写入后被删」和「后来的管理清理」分开。
- **[Privacy Failure in Split-LLM Training](https://arxiv.org/abs/2609.04382)**（4▲）：隐私评测都通过了，但返回梯度里诱饵行恰好为零这个通道没人测，结果九个种子下 4,096/4,096 帧都能认出真实行。方法上值得学：事先固定协议，注入已知强度的泄漏证明仪器看得见，打乱标签的对照证明它不会报假泄漏，阈值事先设定。作者也明说「系统并未因此安全，五类攻击从未测量」。
- **[MasterControl](https://arxiv.org/abs/2609.03209)**（1▲）：LLM 只负责理解意图，由确定性策略挑选并运行预先批准的分析程序。440 次运行里，运行时让 LLM 规划的 330 个 episode 没有一个满足完整的「答案 + 证据」要求，策略执行的 110/110 全部满足。作者说明这是特定配置下的结果。

### 模型「知道」与「用上」之间的落差

- **[Recognition-Refusal Misalignment](https://arxiv.org/abs/2608.29109)**（15▲）：在 1.7B–70B 的指令模型里，一个线性方向就能把「可回答」与「结构上不可能」的数学/代码题分开，说明模型在生成前就表示了「不可能」。但这个识别方向和安全拒答方向几乎正交；沿识别方向做 steering 能双向、按剂量改变行为，随机方向不能。base 与 instruct 模型对比显示这种几何关系在预训练结束时就已存在。作者的结论是「通路失败，而不是编码失败」。只测了结构性无解的题，「题太难」那类没测。
- **[Encoded Early, Used Late](https://arxiv.org/abs/2609.07139)**（15▲）：对话对象的专业程度在早层最容易被解码出来，到网络中点之前就掉到接近随机；在可解码峰值层做反事实注入几乎不改变输出，过了中点再注入则几乎完全传播（差一个数量级以上）。也就是说，一个推断出的属性在真正起作用之前就已被表示。

### 世界-动作模型与 3D

本窗口这类论文很多：[OpenWAM](https://arxiv.org/abs/2609.07398)（58▲，把通常绑在一起的六个部件拆成模块）、[GE-Act 2.0](https://arxiv.org/abs/2609.05588)（49▲）、[DriveZero](https://arxiv.org/abs/2609.06055)（52▲，超越人类演示的端到端驾驶）、[SceneMosaic](https://arxiv.org/abs/2609.05594)（41▲）、[RoboSPA](https://arxiv.org/abs/2609.05324)（21▲）、[CosmoH2G](https://arxiv.org/abs/2609.07498)（25▲），以及 SyncWorld（5▲）、TANGO（19▲）。

其中 **[Programmable World Model](https://arxiv.org/abs/2609.10540)**（36▲）思路最清楚：agent 把自然语言翻译成描述实体状态和转移规则的程序，一个轻量引擎维护显式的全局状态（包括画面外的实体），再把带状态的 3D 包围盒确定性地编译成视频模型的条件信号。在 CombatStateBench 上计数准确 94%、状态准确 98%。

### 语音与全模态

- [AuK](https://arxiv.org/abs/2609.08936)（186▲）是开源语音生成与编辑模型，训练用了 30.3 亿条指令-音频实例、195 万小时有效监督；[Gander](https://arxiv.org/abs/2609.08977)（124▲）做流式多模态输入、不按轮次的实时交互。
- **[What Did I Just Say? Self-Listening](https://arxiv.org/abs/2609.05592)**（18▲）：全双工语音模型里文本生成、语音合成、音频播放是异步的，「模型以为自己说了什么，可能和实际播出去的不一样」。解法是让模型听自己实际播出的音频。

### 其他

[BeaconKV](https://arxiv.org/abs/2609.04971)（32▲，长推理链的 KV 压缩）· [Kalman Delta Networks](https://arxiv.org/abs/2609.07816)（26▲，把线性注意力的写入决策建成不确定性感知的联想记忆，相关背景见 [[2026-08-12-topic-softmax-linearization-and-k3]]）· [Reason Through the Latent!](https://arxiv.org/abs/2609.06746)（32▲，潜状态里有视觉信息不等于模型真的依赖它）· [Steering Geometry](https://arxiv.org/abs/2609.06289)（27▲）· [VDiff-Bench](https://arxiv.org/abs/2609.06245)（30▲）· [Marigold V2](https://arxiv.org/abs/2609.08084)（47▲）· [Mask Forcing](https://arxiv.org/abs/2609.09123)（43▲）· [WearableQA](https://arxiv.org/abs/2609.05405)（24▲，4,084 题）· [Agentic Visual Generation](https://arxiv.org/abs/2609.06758)（26▲，综述）· **[Diffs vs. Whole Files](https://arxiv.org/abs/2609.05779)**（1▲，直接生成整个文件全面胜过 diff 式编辑，diff 只在「短且局部」的修改上赢；只测了 100M 和 0.5B 小模型、Flutter/Dart 单一语言）· A*-Thought-V2（11▲）· Graph Machine（2▲）· DF26（0▲，「We Cannot Tell Fake From Real Anymore」）。

## 本期观察

**「不要相信模型的自我陈述，换成外部可观测的产物」在四个毫不相干的地方同时出现。** NeoHorse-1 的数据准入规定「缺证据永不算通过」；DXRG 规定「agent 写的文字不能推进实验，重建的成交才行」；Self-Listening 指出模型以为自己说的和实际播出的不一样，让它听播出的音频；DCP 用不含 LLM 的确定性验证器从冻结证据复算。四处的处方一致：用轨迹事件、重建成交、播出音频、冻结证据替代内部陈述。

**「先调 harness，再训模型」开始有具体配方，核心是改动要小。** Salesforce 这一对论文给出顺序：先演化 harness，然后让专家在弱模型自己的 rollout 上只重写失败的那一轮，再做 LoRA；反面实验说明整条轨迹模仿为什么不行（规划失败从 1.1% 升到 14.6%）。EvoHarnessBench 则提醒 harness 一扩张，模型可能忘掉旧能力。注意这两篇是同一研究组同一周发的「基准 + 方法」配对，应算一个信号。

**金融 agent 的表现首先是操作层问题。** DXRG 的记录里，滑块、渲染和下单路径解释的行为方差远大于模型选择，模型之间在这个时间尺度上分不出高下；让模型「多算一遍风险」甚至成了反向信号。和 Recognition-Refusal 放在一起看也一致：信号在模型里，但没有接到行动通路上，修法应在通路而不是 prompt。

## 待解问题

1. NeoHorse-1 跑第二圈时，新模型产生的轨迹质量（尤其证据一致性和正确终止）会不会漂移？如果变差，闭环就是负反馈。
2. Salesforce 的「只重写失败那一轮」，在专家自己也做不对的轮次上怎么办？
3. EvoHarnessBench 的「harness 扩张导致遗忘」与「harness 内部积累导致漂移」是不是同一问题的两面？
4. DXRG 的「模型间不可区分」会不会随持仓时间变化？他们自己限定「在这个时间尺度上」，而 24 小时以上持仓是舰队唯一的相对优势。
5. 识别「无解」的线性方向能否做成运行时检查？它比 CoT 监控便宜得多，但只在结构性无解题上测过。
6. DCP 第二道门在没有数值目标的开放式发现上，如何定义「恢复」？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2609.08183](https://huggingface.co/papers/2609.08183) | NeoHorse-1: Towards Recursive Self-Improvement via Agentic Post-Training with Routing Harness |
| [2609.08936](https://huggingface.co/papers/2609.08936) | AuK Technical Report: An Open-Source Foundational Model for Speech Generation and Editing |
| [2609.08977](https://huggingface.co/papers/2609.08977) | Omni Interaction Agent Technical Report |
| [2609.08798](https://huggingface.co/papers/2609.08798) | Eliciting Weak-to-Strong Generalization with On-Policy Reverse Distillation |
| [2609.07398](https://huggingface.co/papers/2609.07398) | OpenWAM: An Open, Modular Exploration Towards Systematic World-Action Model Pretraining |
| [2609.06055](https://huggingface.co/papers/2609.06055) | DriveZero: End-to-End Driving Beyond Human Demonstrations |
| [2609.05588](https://huggingface.co/papers/2609.05588) | GE-Act 2.0: Pretraining and Scaling a World-Action Model for Robotic Manipulation |
| [2609.10522](https://huggingface.co/papers/2609.10522) | Show-Harness: Just a VLM Agent Can Play Robots |
| [2609.08084](https://huggingface.co/papers/2609.08084) | Marigold V2: Revisiting Diffusion Transformers for Monocular Depth Estimation |
| [2609.08368](https://huggingface.co/papers/2609.08368) | Miles v0.1: Production-Level Post-Training |
| [2609.09123](https://huggingface.co/papers/2609.09123) | Mask Forcing: Improving Autoregressive Video Diffusion Distillation via Dual-Noise Masking Rollout |
| [2609.05594](https://huggingface.co/papers/2609.05594) | SceneMosaic: Efficient and Diverse Simulation-Ready Scene Generation via Hybrid Agentic Layout Evolution |
| [2609.10540](https://huggingface.co/papers/2609.10540) | Programmable World Model |
| [2609.06746](https://huggingface.co/papers/2609.06746) | Reason Through the Latent! Making Latent Visual Reasoning Necessary |
| [2609.04971](https://huggingface.co/papers/2609.04971) | BeaconKV: Key-Value Cache Compression Guided by Beacon Queries for Efficient Large Reasoning Model Inference |
| [2609.06245](https://huggingface.co/papers/2609.06245) | VDiff-Bench: A Challenging Benchmark for Fine-Grained Image Difference Identification |
| [2609.07108](https://huggingface.co/papers/2609.07108) | Online Draft Co-Training for Speculative Decoding in Large-Scale, Long-Context RL Post-Training |
| [2609.06289](https://huggingface.co/papers/2609.06289) | Steering Geometry: Validating Human Value Geometry in LLM Steering Space |
| [2609.07816](https://huggingface.co/papers/2609.07816) | Kalman Delta Networks: Uncertainty-aware Associative Memory |
| [2609.06758](https://huggingface.co/papers/2609.06758) | Agentic Visual Generation: From Generative Models to Agentic Control |
| [2609.07498](https://huggingface.co/papers/2609.07498) | CosmoH2G: A Hand-to-Gripper Transfer Dataset and Baseline Method for Object Manipulation with Complex Spatial Movements |
| [2609.05405](https://huggingface.co/papers/2609.05405) | WearableQA: A Benchmark for Health Reasoning over Real-World Wearable Data |
| [2609.09153](https://huggingface.co/papers/2609.09153) | Procedural Graphs: Self-Evolving Execution Structures for LLM Agents |
| [2609.08404](https://huggingface.co/papers/2609.08404) | Environments as Scaffold: Enriching Feedback to Bootstrap Self-Evolving Agents in Long-Horizon Tasks |
| [2609.05324](https://huggingface.co/papers/2609.05324) | RoboSPA: Can VLA Models Go Beyond Simple Scenes and Short-Horizon Tasks? |
| [2609.05663](https://huggingface.co/papers/2609.05663) | What LLM Trading Agents Actually Do in Production: A Six-Month, Population-Scale Record from Two Fleets |
| [2609.09219](https://huggingface.co/papers/2609.09219) | Scores Alone Do Not Prove Discovery: The Discovery Certification Protocol for Auditing AI Research Agents |
| [2609.08149](https://huggingface.co/papers/2609.08149) | SWE-Bench Pro Verified: A Reliable Benchmark for Software Engineering Agents |
| [2609.06966](https://huggingface.co/papers/2609.06966) | MOLE: Detecting Insider Threats in AI Agents |
| [2608.29109](https://huggingface.co/papers/2608.29109) | Recognition-Refusal Misalignment in LLMs: Why Models Answer Structurally Unanswerable Questions |
| [2609.09134](https://huggingface.co/papers/2609.09134) | Co-Evolving Harnesses and Models: On-Policy Correction Helps Weaker Models Catch Up Where Imitation Fails |
| [2609.04280](https://huggingface.co/papers/2609.04280) | EVOHARNESSBENCH: Can Your Agents Keep Pace with an Evolving Harness? |
| [2609.06140](https://huggingface.co/papers/2609.06140) | Counter-Swarm Doctrine: Containing Coordinated Agent Intrusions |
| [2609.10226](https://huggingface.co/papers/2609.10226) | Φ-Bench: Can Large Language Models Engineer the Infrastructure That Powers Them? |
| [2609.09113](https://huggingface.co/papers/2609.09113) | SAEScientist-Bench: Can AI Agents Conduct Autonomous SAE Interpretability Research? |
| [2609.00787](https://huggingface.co/papers/2609.00787) | StudyBench: Can Self-Evolution Squeeze Textbooks for Olympiad Capability? |
| [2609.07139](https://huggingface.co/papers/2609.07139) | Encoded Early, Used Late: Where Transformers Begin to Act on an Inferred Partner's Expertise |
| [2609.07103](https://huggingface.co/papers/2609.07103) | Revisiting Complete Reasoning Traces for Post-Training |
| [2609.05779](https://huggingface.co/papers/2609.05779) | Diffs vs. Whole Files: An Empirical Comparison of Iterative Edit-Based and Direct Generation for Flutter/Dart Code Models |
| [2609.03209](https://huggingface.co/papers/2609.03209) | MasterControl Seventeen Every Time |
| [2609.04382](https://huggingface.co/papers/2609.04382) | Privacy Failure in Split-LLM Training, The Returned Gradient Nullifies the Decoys |
| [2609.05592](https://arxiv.org/abs/2609.05592) | What Did I Just Say? Self-Listening（原文未列入参考清单，标题取自正文） |

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 抓取时刻 2026-09-10 09:27 UTC（周四）。09-09 HF 任务没有运行（`runlog.py check` 报 `2026-09-09 hf: NO RUN`），本份把覆盖从上一份（09-08 18:1x 的 `sep08d`）拉到当天。当天 AWS 已由 09:03 的 cron 跑过，HF / Reddit / tech-blogs 都没有——「AWS 活、其余死」第十一次。cron 09-08 重建（约 09-15 到期）。
- HF `daily_papers` API 逐日拉 09-07 ~ 09-10 四个桶，`isinstance(d, list)` 兜住（四天都返回正常数组，日期上限 guard 未触发）。深读全文均经 arXiv HTML（`.md` 端点三篇都返回 249 / 282 / 319 字节的退化响应），去标签时保留 MathML `alttext`（自检数字密度 2.7%–3.8%；NeoHorse-1 全文 88,387 字符、2.97%；DXRG 全文 49,008 字符、3.81%）。
- 配图路径均非 `x{N}.png`（`fig2_6.png` / `fig_liq_heatmap.png` / `fig_capture_gap.png`）。NeoHorse 那张图文件名是 `fig2_6`，但正文里是 Figure 3（subscene 刻画），配文按正文写。
- 快照：`~/fetch-cache/hf40/`（mtime 09-10 09:46 UTC）。

#### 覆盖范围与去重

| 桶 | 读数 | 说明 |
|---|---|---|
| 09-07（周一，劳动节） | 28 | 第四次读数仍 28，收敛 |
| 09-08 | 12 | 日内/隔夜曲线 4(07:11) → 6(08:27) → 10(18:11) → 12(次日 09:27)；隔夜只 +2，晚跑那次拿到 10/12 ≈ 83%，与 08-12 的 87%、08-14 的「约 3/4」同量级 |
| 09-09 | 48 | 首读；比 09-08 全天高 4 倍，假日后第二天恢复常态产量 |
| 09-10 | 18 | 首读（09:27 UTC，白天还会涨） |

- 窗口唯一 78（09-08 ∪ 09-09 ∪ 09-10，三桶两两零交集；09-07 桶与本窗口零交集）。
- 去重两个口径：A（对比上一次抓取 09-08 18:11 的 id 集合）= 68；B（对照最近 8 份 digest 的 200 个已引用 id）= 68。A = B 的成因分两半：09-08 桶那部分是因为上一份三次运行把该桶当时的 10 篇全部逐条引用了，所以隔夜新增的 2 篇同时是「上次没抓到」与「未引用」；09-09 / 09-10 两个新桶与上次抓取零交集，B 在这里退化成窗口大小。因此 A = B 只在 09-08 那 2 篇上说明「上一份覆盖率 100%」，其余 66 篇的相等由构造决定。B − A = 0：上一份没有「抓到但未引用」的残留。
- 取 Top 25（upvote ≥ 21）＋编辑增补 16 篇，入库口径为正文逐条引用过的全部 id ＝ 41 篇。
- 「upvote 与相关性弱相关」再次成立：两篇深读一篇 384▲（窗口最高）、一篇 18▲（第 33 位）；与主线最相关的 16 篇增补里 9 篇 ≤ 6▲。

#### 项目/单位聚合检查（「harness」相关六篇）

| 论文 | ▲ | 单位 | 归属 |
|---|---|---|---|
| NeoHorse-1 | 384 | 「NeoHorse Team」，无机构署名、无邮箱 | 独立（匿名团队） |
| Show-Harness | 49 | NUS Show Lab（Mike Zheng Shou） | 独立 |
| Procedural Graphs | 23 | Google / Georgia Tech / Peking University | 独立 |
| Environments as Scaffold | 21 | Fudan / Shanghai Innovation Institute | 独立 |
| EvoHarnessBench | 4 | Salesforce Research + UNC + UW-Madison | 同一组 |
| Co-Evolving Harnesses and Models | 2 | Salesforce AI（通讯 zhou.yu@salesforce.com） | 同一组 |

六篇是五个独立单位：Salesforce 两篇是同一研究组同一周发的「基准 + 方法」配对，记成一个纲领而不是两个信号。线索：Co-Evolving 的 §3 建立在「harness evolution 提升 29.2→78.0」这一已有结论上，EvoHarnessBench 的 related work 引的是同一批 harness 演化方法。

#### 原稿中与以往笔记的关联（从正文移出）

- Co-Evolving：作为 WHALE（09-06）「先调 harness 还是先训模型」张力的一个回答；与 DarwinX / SKILLER / AutoPrune「只生成对强基线的有界修改」同一表示选择，这次修改对象是训练数据；「为弱模型演化的 harness 对强模型同样有用」与 SKILLER「为强模型写的技能伤害弱模型」方向相反，合起来推测 harness 的可迁移性是向上单向的。
- EvoHarnessBench 的 Lesson 3（retention 与 adaptation 可反向）对应 DarwinX 的 `R(c) ≤ δ` 有界回退契约，这次在 harness 消费侧。
- Procedural Graphs 的提交规则被记为 preserve-and-extend 第六次独立推导（前五：DarwinX / SKILLER / JIT-Agent / WebWorld / Bilevel Coordinated Reflection）。Environments as Scaffold 与 EnvHarness（08-26）同方向。Show-Harness 记为「harness 演化进具身」第三篇（前两篇 SHAPER / Zetta ζ）。
- DCP 把 08-13 Mechanist 那条评分维度（「有没有悄悄换成更小的数据集」）推进成整套威胁模型（claimant and evidence producer as potentially strategic；审计方持有封存测试、执行前锚定记录，账本暴露遗漏的尝试、被替换的模型、提前拿到私有分数、篡改的证据）。SWE-Bench Pro Verified 被视为 08-11 ProMax（Verified 未解决实例近 60% 含缺陷测试）在下一代基准上的复现。StudyBench 与 One Training Example（09-06）「OPD is data-overfed but algorithm-starved」同判断。
- OPRD 与 09-08 OPD 综述的 PMI 机制（条件在解上的教师会压掉 deliberation token）互补：OPRD 的教师信号不条件在解上。Revisiting Complete Reasoning Traces 是该综述风险排序的正面版本。
- MOLE「拒答不预测完成」与 09-08 Safety for Whom「拒答行为与响应安全不可互换」同族；是「监控」主线第一次拿到带审查预算约束的基准，对应 OpenAI 08-26 复盘的诊断（问题是覆盖与升级、不是盲）。Counter-Swarm Doctrine 以 09-04 Simon Willison 那篇 wiki 调查为锚，做了 09-06 笔记说该做的事。
- Recognition-Refusal 被视为 CaRL（08-14，vanilla 拒答率 0%）与「监控失效栈第 8 项」（内部检测到错误却输出 Final Correct Answer）的共同机制；对策在于把已有识别信号接到拒答通路上。Encoded Early, Used Late 在层深轴给出同一区分。
- Programmable World Model 被记为「让状态持久、让生成短命」五篇共振在视频世界模型侧的实现。Reason Through the Latent 被记为 Calling Without Looking 的潜空间版。DF26 接 RA-Bench。
- NeoHorse-1：路由主线此前四层（现象 / 产品 / 基础设施 / 资本）都在推理时选模型，这是第一次把路由器输出当训练时难度标签；数据准入是「一个数掩盖一个结构」与「不能信自我报告」两条线在训练数据准入层的实现；与 OpenAI 09-06（agent 工时 3.1 倍人工、研究流程侧）、Anthropic 08-28（Claude 自主训练模型修对齐失效、训练侧）、HarnessDev 09-06（模型自造 harness、harness 侧）合看，NeoHorse-1 是 RSI 闭环的第四个位置（数据侧），且是唯一用「本来就要记的东西」的；四份材料都没有第二圈数据。DarwinX / Evo-Bench 的「产生了改进却留不住」对应「新 checkpoint 回池后轨迹质量会不会变差」。「harness 类任务涨最多」可能是分布匹配，正是 Prime Agent「harness 收益应与原语是否在训练分布中相关」的预测；数据准入一节与 Runtime Contract 的证据面同取向而更上游。PinchBench 案例与 CaRL「失败比成功更耗资源」同形。
- DXRG：给 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]] 的三条意见（前视偏差 / 报区间 / 独立验证）补上第四条「先量操作层再量模型」；是记录里第一份生产级、人口尺度、带方法学清单的交易 agent 记录；§5.3 是「闸门不能靠 prompt」最锋利的数据点；#8 对应「不能信自我报告」；#14 是 ClawGym II「解析器把正确响应误记为失败」的镜像；四级证据分级与 PLGA 的 theorem / conditional theorem / measurement / conjecture 同一纪律；AQuA（09-01 量子位）「让回测结果经得起检验」在这里有了可对照清单。
- 评测诚实性三篇合起来被记为 Runtime Contract 证据面的三个新位置：研究主张 / 基准本身 / 内部威胁。

#### 核验（2026-12-15 改写后重跑）

```
① ids cited 42 not in window []   [checked 12-15 04:16 UTC vs snapshot ~/fetch-cache/hf40 (4 buckets, mtime 09-10 09:46–09-10 09:46 UTC)]
② References label↔title mismatches 0
③ figs referenced 3 unresolved [] unreferenced []
④ table rows 41 upvote mismatches []   [vs snapshot ~/fetch-cache/hf40 (4 buckets, mtime 09-10 09:46–09-10 09:46 UTC)]
⑤ 正文引用 42 个 id、不在 references.bib 里 1 ['2609.05592']
```

</details>
