# HF 每日论文 · 9 月 15 日 ~ 11 月 25 日补跑：自动改进得越猛，越要拿它没见过的题来验

> 本份一次补齐 09-15 到 11-25 十周里进入 Hugging Face Daily Papers 的论文：窗口内共 2,619 篇，按点赞取前 25 篇，再按主题加选 14 篇，共 39 篇。点赞数是 11-25 当天的读数，越早的论文累积越多，所以 11 月的论文偏少。
>
> **Tags**: hf-daily-papers, harness, RSI, self-evolution, reward-hacking, OPD, embodied

## 今天看什么

- **自动改进 agent 外壳，演化集上分数最高的那个反而最不可信。** [RRSI](https://huggingface.co/papers/2609.24972)（Google，163▲）给 harness（模型外面那层提示、工具、记忆和控制流）的自我改进加正则：演化集上它涨得最少（+1.1），却是唯一在没见过的任务上平均高出起点 1 分以上的方法（43.6 vs 39.7）。**最值得读。**
- **出题模型和答题模型会在同一个错误上「串通」。** [False Frontiers](https://huggingface.co/papers/2609.39102)（Rutgers，129▲）发现自我演化的搜索 agent 训到第 3 轮，「两者一致但都错」的比例从 0.4% 涨到 6%–9%。换成从没见过该来源的模型来打分，这个比例降一半，下游准确率涨 8 分以上。
- **几篇论文在同一个方向上踩刹车**：rubric 奖励会把回答训得更全但更啰嗦（[Eat Your Precision](https://huggingface.co/papers/2610.33512)）；一些「强化学习提升了推理」的结果，可能只是把模型原本的思考模式重新唤醒（[The Thinking Leakage](https://huggingface.co/papers/2610.14270)）。
- **审批 agent 的命令，别只看命令文本。** [Shall We Approve?](https://huggingface.co/papers/2610.40753) 先在快照沙箱里把命令跑一遍，再把实际效果交给独立审批者。
- **具身方向都把 GPT-6 Astra 当成转折点**，但几篇讨论它的论文解读的是同一个外部事件，不算独立证据。

## 论文总览

前 25 篇按点赞排序，后 14 篇是按主题加选的。

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [LimiX-2](https://huggingface.co/papers/2609.17488) | 表格基础模型改学数据的联合结构 | 233 |
| 2 | [DeepSeek-V4.1-Flash](https://huggingface.co/papers/2609.19969) | 552B 多模态 MoE，把 KV cache 压缩推到极限 | 208 |
| 3 | [Motion Mamba 2.0](https://huggingface.co/papers/2611.29897) | 长程人形机器人控制的自回归扩散 Mamba | 189 |
| 4 | [Kandinsky 6.0 Video](https://huggingface.co/papers/2610.05608) | 音画同步生成的视频基础模型 | 172 |
| 5 | [Self-Retrospection Distillation](https://huggingface.co/papers/2610.08077) | 用事后经验监督事前预判，解决奖励全相同时没信号 | 169 |
| 6 | [TeleChat to Xing4](https://huggingface.co/papers/2611.22115) | 在昇腾 + MindSpore 上训练前沿 agentic 模型 | 168 |
| 7 | [Gamer](https://huggingface.co/papers/2611.18397) | 长程实时游戏 agent 的通用 VLA 模型 | 165 |
| 8 | [RRSI](https://huggingface.co/papers/2609.24972) | 给 harness 自我改进加正则，换来泛化 | 163 |
| 9 | [Jeveration](https://huggingface.co/papers/2611.24738) | 「System One」决策模型扩展到生成 | 157 |
| 10 | [YuE2](https://huggingface.co/papers/2609.33757) | 先写乐谱再生成音频的音乐模型 | 156 |
| 11 | [PDRVLA](https://huggingface.co/papers/2610.37381) | 带物理动力学表征的视觉-语言-动作模型 | 154 |
| 12 | [Advances in Agentic Computer Graphics](https://huggingface.co/papers/2611.01860) | agentic 计算机图形学综述 | 148 |
| 13 | [WorldCrafter](https://huggingface.co/papers/2609.24984) | 带隐式 3D 记忆的一致视频世界模型 | 143 |
| 14 | [Envisioning Agentic Robotics](https://huggingface.co/papers/2611.18359) | 立场文：机器人进入 agentic 时代 | 142 |
| 15 | [WorldLeague](https://huggingface.co/papers/2611.30989) | 60 个机器人任务，按过程进展而非成败打分 | 139 |
| 16 | [Jeva](https://huggingface.co/papers/2610.18773) | 从第一性原理设计「System One」决策模型 | 132 |
| 17 | [Has GPT-6-Astra Achieved Embodied Intelligence?](https://huggingface.co/papers/2610.22471) | 评估 GPT-6 Astra 的具身能力 | 132 |
| 18 | [MemT-1.0](https://huggingface.co/papers/2610.26825) | 把记忆做进模型骨干 | 132 |
| 19 | [The Teacher Is a Direction](https://huggingface.co/papers/2609.36484) | 解释在线策略蒸馏为何不稳，改在表征空间外推 | 130 |
| 20 | [False Frontiers](https://huggingface.co/papers/2609.39102) | 自我演化 agent 的出题者与答题者「串通作弊」 | 129 |
| 21 | [Wave Forcing](https://huggingface.co/papers/2611.00859) | 极速流式视频生成 | 128 |
| 22 | [UniEvo-VL](https://huggingface.co/papers/2609.38721) | 多模态模型用自己的批评做自蒸馏 | 126 |
| 23 | [Scaling Agentic Data for Terminal](https://huggingface.co/papers/2610.13166) | 为长程终端任务扩展 agent 训练数据 | 123 |
| 24 | [VFlash](https://huggingface.co/papers/2611.08449) | 快而准的视觉规划解码 | 121 |
| 25 | [TokenRouter](https://huggingface.co/papers/2610.12242) | token 级 LLM 路由的服务系统 | 119 |
| 26 | [Mid-Harness](https://huggingface.co/papers/2609.39982) | 先采样验证几个候选动作再执行 | 95 |
| 27 | [EvoDuet](https://huggingface.co/papers/2609.40340) | 网页搜索与任务求解双层协同演化 | 90 |
| 28 | [SoL-Pi](https://huggingface.co/papers/2609.20519) | 在大量杂环境上递归扩展自动研究循环 | 89 |
| 29 | [AREX-2](https://huggingface.co/papers/2609.38288) | 用长程反思任务训练自我改进 agent | 86 |
| 30 | [MiMo-V2.6](https://huggingface.co/papers/2610.11959) | 把 RL 扩展到自我改进 | 82 |
| 31 | [Raven](https://huggingface.co/papers/2609.33439) | 自动构建并编排多个专门 harness | 80 |
| 32 | [Eat Your Precision](https://huggingface.co/papers/2610.33512) | 加精确率目标，缓解 rubric 奖励被钻空子 | 34 |
| 33 | [CLASHarness](https://huggingface.co/papers/2610.19128) | 多 agent 电脑操作中的冲突基准 | 34 |
| 34 | [Gains and Collapse in OPD](https://huggingface.co/papers/2610.03185) | 从 RL 视角解释在线策略蒸馏的收益与坍缩 | 29 |
| 35 | [The Thinking Leakage](https://huggingface.co/papers/2610.14270) | RL 的推理提升可能只是唤醒了原有思考模式 | 26 |
| 36 | [APEX-Harm](https://huggingface.co/papers/2610.13623) | 共享专业工作区里的 agent 安全评测 | 22 |
| 37 | ["Shall We Approve?"](https://huggingface.co/papers/2610.40753) | 先沙箱执行再审批编码 agent 的命令 | 15 |
| 38 | [Efficient Reasoning Training](https://huggingface.co/papers/2610.03509) | 缩短 CoT 的训练不一定损害 CoT 可监控性 | 14 |
| 39 | [Can Latent Reasoning Drive LLM Outputs Without a Trace?](https://huggingface.co/papers/2611.31015) | 潜推理能否绕过 CoT 暗中驱动输出 | 13 |

## 精读 1：自动改进 agent 外壳，怎样才不是在刷题？（RRSI: Regularized Recursive Self-Improvement of Agent Harnesses，Google Cloud AI Research，163▲）

> [2609.24972](https://huggingface.co/papers/2609.24972) · Google Cloud AI Research（另有 Stanford / WashU / UNC 署名）· v3

**一句话**：RRSI 在 harness 自动演化的搜索过程上加七条正则（每轮少改、删掉没用的、评测前拦截作弊改动等），演化集上涨得最少，却在没见过的任务上涨得最多。

**它要解决什么问题**：让 AI 自动改自己的 harness（提示、控制流、工具、技能、记忆、子 agent），在演化用的任务集上往往涨得很猛，换到留出集就涨得很少，甚至倒退。RRSI 把这当成**过拟合**，并把原因拆成三种：

| 原因 | 含义 |
|---|---|
| 针对基准拟合（benchmark-specific fitting） | 把基准特有的模式直接写进 harness |
| 追逐噪声（noise chasing） | 选中了恰好被评测噪声抬高分数的候选 |
| 复杂度累积（complexity accumulation） | 分数涨了，机制没变好，harness 越来越臃肿 |

**怎么做的**：不限制 harness 能长成什么（原文「RRSI deliberately leaves Ω(H) open」），只限制搜索怎么走。正则分两侧：

- **提议侧**（控制每轮怎么改）：每轮能打包的改动数有一个随时间收紧的预算（L₀ 式）；参考完整的涨跌历史分配功劳，而不只看最近一次赢；进展停滞时把搜索引向没试过的部件。
- **选择侧**（控制哪些改动能留下）：评测**之前**先由一个 critic 读候选 diff，拒掉写入任务名、实体名、特定数值或答案的改动（泄漏筛查）；增益没超过评测噪声就不收；增加的复杂度必须有可测的收益换（L₂ 式）；长期没贡献的部件删掉（L₁ 式）。

泄漏筛查放在评测之前的理由：「a leaking candidate never receives the inflated evolve-set score that could make it attractive to subsequent rounds」。作弊的候选一旦拿到虚高分，后面的轮次都会被它带偏。

![RRSI pipeline](2026-11-25-hf-daily-papers-sep15-nov25/rrsi-pipeline.png)

*这张图看什么：左边蓝色是提议侧三条正则（A 改动预算随轮次下降、B 按完整历史分配功劳、C 停滞时转向没试过的部件），右边绿色是选择侧四条（D 泄漏筛查、E 噪声下限、F 复杂度代价、G 结构剪枝）；中间是每一轮「先提一个受约束的候选，只有稳健变好才替换当前 harness」。*

**结果**（Table 1，同一起点 H₀、同一演化集、同一候选预算；后三列是分布外任务）：

| 方法 | 演化集（Harvey LAB） | JobBench | GDPval | APEX-Agents |
|---|---|---|---|---|
| H₀（不演化） | 89.4 | 36.0 | 48.8 | 34.2 |
| Meta-Harness | **93.0** | 37.1 | 49.1 | 35.7 |
| TTHE | 91.1 | 35.2 | 47.0 | 31.7 |
| **RRSI** | 90.5 | **40.7** | **52.3** | **37.9** |

（AHE 与 HarnessX 两个基线的完整数字见运行记录。）

这些数字说明：**排名到了分布外就反转。** 演化集上最强的 Meta-Harness 在分布外几乎没涨；AHE 和 TTHE 在分布外甚至低于它们的起点。RRSI 在演化集上只涨 1.1，却是唯一一个分布外平均比起点高 1 分以上的（43.6 vs 39.7）。作者原话：「which is the trade the regularizers are designed to make」。

消融（Table 2）给了一个很干净的对照：**完全不加正则时，演化集分数是所有变体里最高的（92.8），分布外平均只有 40.3，比起点高不到 1 分，每次试验的 token 还多了一半多（3.80M vs RRSI 的 2.42M）。** 去掉的正则越多，演化集越高、分布外越低、越贵。

可靠性做得也比较扎实：用按任务（而非按单次试验）重采样的配对 bootstrap，10,000 次，9 个区间下界都大于 0（例如 JobBench +4.7 [+2.9, +7.4]）；把搜索本身重跑一次，分布外平均 43.6 vs 43.7。它把「评测的不确定性」和「搜索的不确定性」分开回答了。

换执行模型也有效：用 Gemini 3.5 Flash 演化，Terminal-Bench 64.6 → 78.7（+14.1）；把演化出的 harness 原样交给没参与搜索、更弱的 Gemini 3.1 Flash Lite，11.2 → 14.6（相对 +30.4%）。

**要打折扣的地方**：

- 摘要写「up to 6.0 points on the split it evolves against」，但 Gemini 那组是 +14.1，「up to」只对主实验（Opus）成立。
- Harvey LAB / JobBench / GDPval 都由裁判模型打分，harness 原则上能学会「裁判喜欢的写法」。作者用确定性仿真打分的任务排除这条路，但那组的置信区间很宽（Frontier-Eng +4.3 [+1.1, +12.1]）。
- 「递归」只发生在 harness 层，模型权重冻结；提议者和 critic 本身从头到尾没被改进。
- 泄漏筛查是一个 LLM critic，能否被「写成看起来通用的基准特有逻辑」绕过，论文没测。

**对我们有什么用**：任何自动优化 harness / prompt 的方案，验收都不能看它在优化集上涨了多少，必须有一个它从没被打过分的集合，最好跨任务格式。RRSI 的结论很朴素：**每轮少改一点，删掉没用的，作弊改动别让它进评测。**

## 精读 2：出题者和答题者会在同一个错误上「串通」（False Frontiers: Diagnosing and Mitigating Co-Cheating in Self-Evolving Search Agents，Rutgers，129▲）

> [2609.39102](https://huggingface.co/papers/2609.39102) · Rutgers · v2

**一句话**：False Frontiers 发现「出题-答题」式自我演化的搜索 agent 会把错误标签越训越牢，并提出 CrossFit（让没在该来源上训练过的模型来打分），把这种「一致但都错」的比例降一半、下游准确率提高 8 分以上。

**它要解决什么问题**：在这类自我演化（这里以 Dr.Zero 为对象）里，proposer（出题者）把源文档变成问题和伪标签，被采纳的题用来训练 solver（答题者），**solver 在新题上的表现又决定 proposer 的奖励**。原文：「This loop makes agreement an endogenous proxy for correctness」——一致性被当成了正确性。

问题是：一个错误的伪标签会训练 solver 在同一来源的后续题上犯同样的错，奖励这种一致又在下一轮里强化这个错误。作者把这叫 **co-cheating（共谋作弊）**，用 **F（false-agreement mass）** 度量：被评估的配对里，在同一个错误答案上达成一致的比例。

**怎么做的**：

1. **事后审计，不参与训练。** 每一步保存源文档、采用的伪标签和用于给 proposer 打分的 5 个 solver 回答，由 `gpt-6-astra/high` 依据源文档构造带证据的参考答案并判分；证据不足的记为「未决」并计入覆盖率。
2. **五个量一起看**：标签正确率、回答正确率、环内一致率、F（在同一错误上一致）、L（答对了却被错标签拒绝给分）。判据：「Rising A is therefore reliable only when T_P and T_S also rise and F remains low」——一致率上升，只有在两个正确率也上升、F 保持低时才可信。
3. **两种缓解**：MSV（同一个模型带源看 3 次、不带源看 3 次，交叉验证标签）；CrossFit（把来源分成 A、B 两组，A 组的题由只在 B 组上训练的辅助 solver 打分，反之亦然）。

![False Frontiers overview](2026-11-25-hf-daily-papers-sep15-nov25/falsefrontiers-overview.png)

*这张图看什么：(a) 出题者草拟了错误答案 1999（真实是 1998），答题者因早先训练也答 1999，两者「一致」就拿到了奖励；(b) MSV 用同一模型带源、不带源各采 3 次来重标；(c) CrossFit 让在另一半来源上训练的模型来打分，打分者没见过这些来源。*

**结果**：

| 处理 | F（4B） | F（9B） | 下游 Cover-EM（4B / 9B） |
|---|---|---|---|
| 标准做法（Dr.Zero） | 6.1% | 8.8% | 0.400 / 0.428 |
| MSV | 5.7% | 7.2% | 提高 0.7–0.8 分 |
| **CrossFit** | **3.0%** | **3.7%** | **0.488 / 0.512** |

- **越往后越糟**：第 1 轮 F 只有 0.004（4B）/ 0.003（9B），错标签主要表现为「丢分」；从第 2 轮起一致率越来越乐观而真实正确率跟不上；第 3 轮 F 升到 0.061 / 0.088。这是少见的报告了多轮、并显示第二轮开始变坏的数据。
- CrossFit 相对 Dr.Zero +8.8 / +8.4 分，多跳任务涨得更多（+10.0 / +10.9）；MSV + CrossFit 只比 CrossFit 多 0.3。作者的结论：「changing the provenance of proposer feedback is more consequential than improving pseudo-label quality alone」——**换掉反馈的来源，比提高标签质量更重要。**
- MSV 只是同一个模型多看几次，视角不独立，所以只降一点；CrossFit 的打分者按构造没见过这些来源，所以降了一半。

**要打折扣的地方**：

- 审计者 `gpt-6-astra/high` 本身是 LLM。它不参与训练，所以不会被训练带偏；但附录 D 自己写了「Shared pretraining, overlapping web evidence … can still induce correlated mistakes」，这同样适用于审计者。F 应理解为「一个前沿 LLM 审计者能看出来的那部分共谋」，是下界。
- 作者自己承认：F 降低也可能是因为拒掉了难题，而不是学得更好，需要连同覆盖率、难度、固定探针表现一起看。
- 「端到端成本更低」和「对相互关联的来源也鲁棒」都还没有证明。

**对我们有什么用**：用模型给模型打分的闭环（自我演化、LLM-as-judge 训练、合成数据筛选）里，**打分者见过什么**是个设计变量。最简单的防线是交叉拟合：打分的模型不在被打分的数据来源上训练。

## 其余论文

以下除两篇精读外，全部只读了摘要，只当作「有这样一个主张」来记。

**harness 自我改进：从「能涨多少」转向「涨的是什么」**

- **SoL-Pi**（NVIDIA）：在大量、多样的环境上跑自动研究循环，主张这种规模下产出的改进能迁移到开发环境之外，并把 token 效率当作扩展的前提。摘要提到「Four mechanisms survive selection」——只有四个机制挺过了筛选，和 RRSI 一样说明大部分被提出的改动不该留下。
- **Mid-Harness**（NVIDIA，与 SoL-Pi 作者不重叠）：在模型与 harness 的交界处花测试时算力——先采样并验证几个候选动作，再选一个交给环境执行。出发点是「能生成好动作不等于能可靠执行」：一条坏命令（比如装错包）会改变环境，拖累后面所有步骤。
- **Raven**（EverMind）：不再为一个领域造更强的 harness，而是自动构建多个专门 harness、靠经验改进、再跨领域编排。
- [Embo-Harness](https://huggingface.co/papers/2611.31201)（100▲，NTU MMLab）和 [OpenVLHarness](https://huggingface.co/papers/2610.26860)（106▲，Apple）：harness 进入具身与视觉工具使用。

**自我演化的奖励会被闭环自己带坏**

- **Eat Your Precision**：rubric 奖励本质上在优化「召回」（覆盖了多少条 rubric），RL 后回答更全，但更啰嗦、多余或错误内容更多，人反而更喜欢基座模型的回答。对策是加精确率目标：每个回答单元都必须必要且正确。
- **The Thinking Leakage**：在 Qwen3 的 NO-THINK（不思考）模式下做 GRPO 报告的推理提升，很大一部分可以解释为「把原模型 THINK 模式的能力部分重新激活」，而不是学到了新的推理。训练前后测的是同一个模式，模型却可能悄悄换了模式。
- **MiMo-V2.6** 与 **AREX-2**：把 RL 扩展到自我改进、把「迭代改进解」当作可学的通用能力，是这条线的正面叙事；两者摘要里都没报告奖励被钻空子的检查。

**在线策略蒸馏（OPD）：仍在扩张，开始有人解释它为什么会坍缩**

OPD（on-policy distillation）指让学生模型在自己生成的回答上向老师学习。

- **The Teacher Is a Direction, Not a Destination**：模型输出层对老师隐状态的变化做了不均匀的衰减，很多变化只有一小部分能传到输出；而在输出空间外推时依赖的概率比会注入噪声并被放大，导致训练不稳。对策是改在表征空间外推。
- **Gains and Collapse in OPD**：从 RL 视角看，老师在隐式地奖励学生的行为，包括老师自己很少表现的那些。摘要原话「OPD improves performance without expanding the student's capabilities」——它提高了分数，但没扩展学生的能力。
- **UniEvo-VL**（Stanford NLP）：同一个多模态模型分别扮演老师（看得到自己的批评）和学生（只看原题），是自蒸馏在多模态上的版本。关键问题是学生测试时能否自己重建那条批评，摘要没答。
- **Self-Retrospection Distillation**（Salesforce）：在组内比较的 RL 目标下，所有 rollout 奖励相同时信号就消失；SRD 用事后经验去监督事前的预判。
- 多教师 OPD 这十周至少三篇：[P²-MOPD](https://huggingface.co/papers/2611.03953)（73▲）、[Domain-Normalized MOPD](https://huggingface.co/papers/2609.35347)（60▲）、[Cross-Teacher Guarding](https://huggingface.co/papers/2610.13521)（59▲）。

**具身：GPT-6 Astra 被当成转折点**

- **Has GPT-6-Astra Achieved Embodied Intelligence?**（SenseNova）和 **Envisioning Agentic Robotics**（Grid Robotics）都以 Astra 发布为起点；后者原话「Within weeks, frontier models with agentic harnesses matched or exceeded task-specific policies on many embodied benchmarks」。两篇解读的是同一个外部事件。
- **WorldLeague**：60 个模拟机器人任务，从机器人轨迹测量朝物理目标的进展，而不只看最终成败。
- 模型侧：PDRVLA、VFlash、Motion Mamba 2.0、Gamer。Motion Mamba 2.0 的持久内容记忆和 WorldCrafter 的「相机可查询的隐式 3D 记忆」都是「有界状态 + 检索」的结构。

**效率与服务**

- **DeepSeek-V4.1-Flash**：552B 骨干、100 万上下文的多模态 MoE，主攻 KV cache 压缩。动机句：「long-horizon agents has made model workloads increasingly input-heavy」——agent 负载让输入侧（prefill 与 KV 存储、带宽）成了主要成本。
- **TokenRouter** 与 **Cache Engineering for Agents**（104▲）：清华 NICS-EFC 同一个研究计划。前者解决同一请求内部逐 token 路由时的服务问题（步调不同步、batch 准入延迟）。
- [Disaggregated Quantization](https://huggingface.co/papers/2609.26333)（81▲）：prefill 和 decode 用不同的量化方案。

**CoT 监控**

- **Efficient Reasoning Training Does Not Always Harm CoT Faithfulness and Monitorability**：缩短 CoT 的训练不一定让 CoT 变得不忠实，取决于怎样施加长度压力。
- **Can Latent Reasoning Drive LLM Outputs Without a Trace?**：问不写 CoT 的潜推理是否足够深，能让模型一边写一段看似在解题的 CoT、一边在内部追求隐藏目标。摘要截断在问题陈述处，结论没拿到。
- 两篇都只有十几票，点赞和相关性关系不大。

**授权、冲突与审批**

- **"Shall We Approve?"**：现有自动审批（规则、guardrail 模型、权限分类器）都只看命令文本，而命令的实际行为取决于它调用的代码和工作区状态。Caper 先在快照沙箱里执行一遍，把观察到的效果做成有界报告，交给一个独立审批者。审批依据从「它说要做什么」变成「它实际会做什么」。
- **CLASHarness**：多 agent 电脑操作中，同伴会报告过期状态、下达矛盾指令、争夺共享权限和文件，这里第一次被做成可控生成、可验证的基准。
- **APEX-Harm**：金融、咨询、法律工作区里每个任务有 115–328 个文件，工具经 MCP 暴露，注入内容不在固定位置。

**其他值得一提的**

- **LimiX-2**（窗口最高票）：表格基础模型从学 `p(y|x,D)` 改为学联合结构 `p(x,y|D)`。与 agent 无关，但结构化数据是金融里常见的形态。
- **Kandinsky 6.0 Video / Wave Forcing / YuE2**：视频、流式视频、音乐生成各一份前沿报告。YuE2 先写一份可读的乐谱再生成音频，专家在同一 checkpoint 上更偏好带乐谱规划的版本（49.3% vs 34.6%）。
- **TeleChat to Xing4**：在昇腾 + MindSpore 上做前沿 agentic 模型的系统工程报告，国产算力这十周最完整的一份材料。与 cmHC（95▲）是同一团队（XingChen-AGI）。
- **Jeva / Jeveration**（NUS 同一组人）：「System One」决策模型应满足四条：能区分「没有答案」和「在候选间拿不准」、对选项顺序不敏感、选项可扩展、可缓存。南大 MCG 的 VideoJev（83▲）沿用了同一概念，但作者不重叠。
- **MemT-1.0**：把记忆做进骨干，用 Gated DeltaNet-2 + Mixture-of-Storage。
- **Scaling Agentic Data for Long-Horizon Terminal Intelligence**（阿里）：指出合成环境可能把本该由 agent 完成的关键工作提前做掉或简化掉，环境「太好做」本身就是一种数据污染。
- **Advances in Agentic Computer Graphics** 与 [AI for Games in the Foundation Model Era](https://huggingface.co/papers/2609.16679)（98▲）：两篇综述，「agentic」已扩散到图形与游戏领域。

## 本期观察

**自动改进的验收标准，正在收敛到「它从没被打过分的那个集合」。** RRSI 里分布外排名反转，SoL-Pi 里只有四个机制挺过筛选，False Frontiers 里环内一致率和外部审计背离。三篇互不引用，说的是同一件事：环内分数越高，越要怀疑。

**「反馈是谁给的」成了一个设计变量。** CrossFit 让没见过来源的模型打分，RRSI 在评测前就拦下作弊候选，Caper 把审批交给独立审批者。三处都在信息上把「打分的」和「被打分的」隔开。

**对在线策略蒸馏的理解在变。** Gains and Collapse 和 The Teacher Is a Direction 都指向：它提升的是学生已有能力的分配，而不是从老师那里学来新能力。

## 留给后续的问题

1. RRSI 的泄漏 critic 是 LLM，能否借 CrossFit 的思路，让一个从没见过演化集的 critic 来筛？（两篇互不引用，这个组合是笔者提的。）
2. False Frontiers 的审计者若换成不同家族的模型，F 会不会变大？
3. Can Latent Reasoning Drive LLM Outputs Without a Trace? 的结论是什么？摘要截断，列为首要待读。
4. 如果 The Thinking Leakage 成立，那批「NO-THINK 模式下 GRPO 提升推理」的结果有多少需要重读？
5. 11 月论文的点赞普遍还没攒够，一个月后再看这批，前 25 名会换掉几篇？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2609.16679](https://huggingface.co/papers/2609.16679) | AI for Games in the Foundation Model Era |
| [2609.17488](https://huggingface.co/papers/2609.17488) | LimiX-2: A Contextual Mechanism Network Towards General Structured-Data Intelligence |
| [2609.19969](https://huggingface.co/papers/2609.19969) | DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression |
| [2609.20519](https://huggingface.co/papers/2609.20519) | SoL-Pi: Recursively Scaling Auto-Research Loops for Efficient Agent Harness |
| [2609.24972](https://huggingface.co/papers/2609.24972) | RRSI: Regularized Recursive Self-Improvement of Agent Harnesses |
| [2609.24984](https://huggingface.co/papers/2609.24984) | WorldCrafter: Consistent Video World Model with Implicit 3D-aware Memory |
| [2609.26333](https://huggingface.co/papers/2609.26333) | Disaggregated Quantization: Specializing LLM Prefill and Decode |
| [2609.33439](https://huggingface.co/papers/2609.33439) | Raven: The Harness of Harnesses for Composable Agentic Intelligence |
| [2609.33757](https://huggingface.co/papers/2609.33757) | YuE2: Unifying Symbolic and Audio Music Generation at Frontier Quality |
| [2609.35347](https://huggingface.co/papers/2609.35347) | Beyond Teacher Assignment: Domain-Normalized Multi-Teacher On-Policy Distillation |
| [2609.36484](https://huggingface.co/papers/2609.36484) | The Teacher Is a Direction, Not a Destination: Extrapolating RL-Induced Representation Residuals in On-Policy Distillation |
| [2609.38288](https://huggingface.co/papers/2609.38288) | AREX-2: Advancing Self-Improving Agents through Long-Horizon Reflective Tasks |
| [2609.38721](https://huggingface.co/papers/2609.38721) | UniEvo-VL: An On-policy Self-Distillation Training Recipe for Multimodal Model Self-improvement |
| [2609.39102](https://huggingface.co/papers/2609.39102) | False Frontiers: Diagnosing and Mitigating Co-Cheating in Self-Evolving Search Agents |
| [2609.39982](https://huggingface.co/papers/2609.39982) | Mid-Harness: Scaling Actions Between Model and Harness for Terminal Agents |
| [2609.40340](https://huggingface.co/papers/2609.40340) | EvoDuet: Bilevel Co-Evolution of Web Searching and Task Solving for Scientific Discovery |
| [2610.03185](https://huggingface.co/papers/2610.03185) | Gains and Collapse in On-Policy Distillation:A Reinforcement Learning Perspective |
| [2610.03509](https://huggingface.co/papers/2610.03509) | Efficient Reasoning Training Does Not Always Harm CoT Faithfulness and Monitorability |
| [2610.05608](https://huggingface.co/papers/2610.05608) | Kandinsky 6.0 Video: Foundation Models for Synchronized Video and Audio Generation |
| [2610.08077](https://huggingface.co/papers/2610.08077) | Self-Retrospection Distillation: Turning Post-hoc Experiences into Prior Foresight |
| [2610.11959](https://huggingface.co/papers/2610.11959) | MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement |
| [2610.12242](https://huggingface.co/papers/2610.12242) | TokenRouter: Efficient Serving System for Token-Level LLM Routing |
| [2610.13166](https://huggingface.co/papers/2610.13166) | Scaling Agentic Data for Long-Horizon Terminal Intelligence |
| [2610.13521](https://huggingface.co/papers/2610.13521) | Beyond Domain-Routed Supervision: Cross-Teacher Guarding for Multi-Teacher On-Policy Distillation |
| [2610.13623](https://huggingface.co/papers/2610.13623) | APEX-Harm: Evaluating Agent Safety in Shared Professional Workspaces |
| [2610.14270](https://huggingface.co/papers/2610.14270) | The Thinking Leakage in Reinforcement Learning for LLMs |
| [2610.18773](https://huggingface.co/papers/2610.18773) | Jeva: System One Models from First Principles |
| [2610.19128](https://huggingface.co/papers/2610.19128) | CLASHarness: Benchmarking Multi-Agent Conflict in Computer Use via a Controllable and Verifiable Generation Pipeline |
| [2610.22471](https://huggingface.co/papers/2610.22471) | Has GPT-6-Astra Achieved Embodied Intelligence? |
| [2610.26825](https://huggingface.co/papers/2610.26825) | MemT-1.0: Towards Memory-Native Evolution |
| [2610.26860](https://huggingface.co/papers/2610.26860) | OpenVLHarness: Real World Visual Agentic Tool-Use with Multimodal Memory |
| [2610.33512](https://huggingface.co/papers/2610.33512) | Eat Your Precision: Precision Objective Mitigates Reward Hacking in Rubric-based RL |
| [2610.37381](https://huggingface.co/papers/2610.37381) | PDRVLA: A Vision-Language-Action Model with Physical Dynamics Representations |
| [2610.40753](https://huggingface.co/papers/2610.40753) | "Shall We Approve?" Consequence-Aware Approval for Autonomous Coding Agents |
| [2611.00859](https://huggingface.co/papers/2611.00859) | Wave Forcing: Towards Speed-of-Light Streaming Video Generation |
| [2611.01860](https://huggingface.co/papers/2611.01860) | Advances in Agentic Computer Graphics |
| [2611.03953](https://huggingface.co/papers/2611.03953) | P^2-MOPD: Accelerating Multi-Teacher On-Policy Distillation via Parameter Priors |
| [2611.08449](https://huggingface.co/papers/2611.08449) | VFlash: Fast, Accurate Visual Planning via Flash Primitive Decoding |
| [2611.18359](https://huggingface.co/papers/2611.18359) | Envisioning Agentic Robotics: A New Era of Robotic Systems |
| [2611.18397](https://huggingface.co/papers/2611.18397) | Gamer: A Generalist Vision-Language-Action Foundation Model for Long-Horizon Real-Time Game Agent |
| [2611.22115](https://huggingface.co/papers/2611.22115) | TeleChat to Xing4: Advancing Frontier Agentic Models on Domestic Chips and Frameworks |
| [2611.24738](https://huggingface.co/papers/2611.24738) | Jeveration: System One Models Now Generate |
| [2611.29897](https://huggingface.co/papers/2611.29897) | Motion Mamba 2.0: Autoregressive Diffusion Mamba for Long-Horizon Humanoid Control |
| [2611.30989](https://huggingface.co/papers/2611.30989) | WorldLeague: Benchmarking Physical Agency |
| [2611.31015](https://huggingface.co/papers/2611.31015) | Can Latent Reasoning Drive LLM Outputs Without a Trace? |
| [2611.31201](https://huggingface.co/papers/2611.31201) | Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness |

<details><summary>运行记录（抓取与核验）</summary>

#### 覆盖与快照

- 日期桶 2026-09-15 → 2026-11-25（72 个桶），读取时刻 2026-11-25 09:43 UTC（快照 `~/fetch-cache/hf43/`，mtime 09:43）。

#### Context（原文）

- 这是一次十周空缺补跑。上一份是 09-15 18:15 的 `sep15d`，此后 hf 一次都没跑；`runlog.py check` 报 11-19 ~ 11-24 每天 NO RUN（再早的日子已滑出它的 7 天窗口）。AWS 那十周几乎每天都在，「AWS 活、其余死」这个形态延续了整整十周。
- 补回的是「今天读到的桶」，不是「当时的桶」。HF 当日桶既会回填也会丢条目（09-15 记过一次移除），所以 09-15 之后每个桶的成员与 upvote 都是 11-25 09:43 这一刻的读数，不等于「如果那天跑了会看到什么」。upvote 尤其如此——十周的累积让早期论文天然占优。
- 桶读数：72 个桶、2,619 篇唯一（09 月 470 / 10 月 1,412 / 11 月 737）；周末桶照旧是 0（如 11-21 / 11-22）；11-23 = 26、11-24 = 74、11-25 首读 41。
- 日期上限 guard 这次没有返回任何错误对象（72 个桶全部是 list）。
- 两个重叠桶的对账（对照 09-15 18:16 的 `hf42` 快照）：09-15 桶 31 → 33（新出现 `2609.13443`、`2609.14708`，消失 0）；09-16 桶当时没抓过（`hf42` 里是空的），故不可比。09-15 那次观测到的「移除」这次没有再发生，但十周里两个桶只有一个可比，不能当成「之后不再丢」的证据。

#### 去重两个口径

| 口径 | 定义 | 值 |
|---|---|---|
| A | 窗口 − 全部持久抓取快照（`hf40`/`hf41`/`hf42`）里出现过的 id | 2,587 |
| B | 窗口 − 最近 8 份 HF digest 引用过的 id | 2,596 |
| B − A | 上次抓到但没引用、仍在今天窗口里 | 9 |
| A ∖ B | 上次没抓到却被更早 digest 引用过 | 0 |

`A ≠ B`，差 9 篇；这 9 篇是 09-15/09-16 桶里 `sep15d` 那次抓到但没写进去的（例：Dream-RSI 143▲ 就在其中，所以它不在 Top 25 里）。`A ≈ B` 的大部分原因是第②种（窗口里的桶与上次抓取几乎不重叠），只有 09-15/09-16 两个桶有重叠，所以这里的相等不携带「上一份覆盖率」的信息。

#### 选题方式

- 2,619 篇里取 B 集合的 upvote Top 25，另加 14 篇编辑增补（按主线挑，upvote 15–95）。全部 39 篇入库。
- 十周窗口下 upvote 偏向早期论文：Top 25 按桶日期是 09 月 5 篇、10 月 11 篇、11 月 9 篇；11 月 737 篇里只有最早的几周攒够了票，被低估了。
- 原总览表的「桶」列：LimiX-2 09-17 · DeepSeek-V4.1-Flash 09-18 · Motion Mamba 2.0 11-24 · Kandinsky 6.0 10-06 · SRD 10-08 · TeleChat→Xing4 11-18 · Gamer 11-16 · RRSI 09-22 · Jeveration 11-19 · YuE2 09-29 · PDRVLA 10-28 · Agentic CG 11-03 · WorldCrafter 09-22 · Envisioning 11-16 · WorldLeague 11-24 · Jeva 10-14 · Astra 具身 10-19 · MemT 10-20 · Teacher Direction 10-01 · False Frontiers 10-01 · Wave Forcing 11-03 · UniEvo-VL 10-01 · Agentic Data 10-13 · VFlash 11-06 · TokenRouter 10-09。编辑增补的「为什么加」：Mid-Harness harness · EvoDuet 协同演化 · SoL-Pi harness/RSI · AREX-2 自我改进 · MiMo-V2.6 RL 规模化 · Raven harness · Eat Your Precision 奖励腐化 · CLASHarness 授权/冲突 · Gains and Collapse OPD · Thinking Leakage 评测有效性 · APEX-Harm 注入/安全 · Shall We Approve 闸门/证据面 · Efficient Reasoning 监控 · Latent Reasoning 监控。
- Embo-Harness、OpenVLHarness、P²-MOPD、Domain-Normalized MOPD、Cross-Teacher Guarding、Disaggregated Quantization、AI for Games 均在 Top 25 之外的长尾里。

#### 项目/单位聚合（`grep` 作者与项目页）

- Jeva（132▲）与 Jeveration（157▲）是同一组人（NUS，共享作者 Qi Li 与 Xinchao Wang）；VideoJev（83▲，南大 MCG）与它们作者零重叠，但沿用同一个「System One model」概念，两个独立单位，不是三个。
- TokenRouter（119▲）与 Cache Engineering for Agents（104▲）共享 4 位作者，项目页都挂在同一个 `thinking_yard_project_page` 下（清华 NICS-EFC），一个研究纲领。
- TeleChat→Xing4（168▲）与 cmHC（95▲）共享 11 位作者（XingChen-AGI），一个团队。
- harness 演化这组（RRSI / Mid-Harness / SoL-Pi / Raven / Embo-Harness / OpenVLHarness）：Mid-Harness 与 SoL-Pi 都来自 NVIDIA 但作者零重叠，六篇是六个独立单位。
- 自我演化 / 自蒸馏这组（False Frontiers / UniEvo-VL / SRD / AREX-2 / EvoDuet）：只有 UniEvo-VL 与 SRD 共享 1 位作者（Fang Wu），其余零重叠。

#### 全文获取

- RRSI：v3，全文取自 HF `.md`（107,431 字节，非 52,630 外壳），表格数字从 arXiv HTML 的 `alttext` 里取出。
- False Frontiers：v2，全文取自 HF `.md`（74,419 字节）。

#### RRSI 完整表格（从正文移出）

Table 1：

| 方法 | Harvey LAB 演化集 | Harvey LAB ID 留出 | JobBench | GDPval | APEX-Agents |
|---|---|---|---|---|---|
| H₀（不演化） | 89.4 | 86.9 | 36.0 | 48.8 | 34.2 |
| Meta-Harness | 93.0 | 89.2 | 37.1 | 49.1 | 35.7 |
| AHE | 90.7 | 88.7 | 37.2 | 47.2 | 33.1 |
| TTHE | 91.1 | 88.5 | 35.2 | 47.0 | 31.7 |
| HarnessX | 91.8 | 89.1 | 36.3 | 48.5 | 34.3 |
| RRSI | 90.5 | 89.2 | 40.7 | 52.3 | 37.9 |

原文解读：演化集上最强的 Meta-Harness（93.0）在 OOD 只加了 0.9；AHE 与 TTHE 在 OOD 上低于它们出发的 H₀（TTHE 低 1.7）；RRSI 演化集增益最小（+1.1），却是唯一一个 OOD 平均超过 H₀ 一分以上的（43.6 vs 39.7）。

Table 2 消融：

| 变体 | 演化集 | ID 留出 | OOD 平均 | tokens/trial (M) |
|---|---|---|---|---|
| H₀ | 89.4 | 86.9 | 39.7 | 1.56 |
| 不加正则 | 92.8 | 88.9 | 40.3 | 3.80 |
| 去掉提议侧 | 90.7 | 88.8 | 41.9 | 2.69 |
| 去掉选择侧 | 91.5 | 88.7 | 41.0 | 3.59 |
| RRSI | 90.5 | 89.2 | 43.6 | 2.42 |

- 跨执行者另记：Gemini 3.5 Flash 演化 SWE-bench Verified +2.2；Opus 4.8 演化 +6.0 / +1.8。搜索重跑两次 OOD 平均 43.6 vs 43.7，任何 split 最多差 1.8 分。
- False Frontiers 补充：「同一批题 + 排除同源反馈重放」F 为 0.4%（4B）/ 0.1%（9B）；CrossFit 相对 Search-R1 +8.7 / +7.8。

#### 原文中与本仓库旧笔记的对照（从正文移出）

- RRSI 三种过拟合成因对应此前记过的实例：benchmark-specific fitting ↔ Gaming Without an Attacker 的 `if (config == X)`、StateM §4.7 机制 2；noise chasing ↔ Evo-Bench 的 2.2 分噪声底 vs 4.3 分差距；complexity accumulation ↔ HarnessDev「编辑量不预测效果」、SKILLER 的认知过载。
- 两个月的 harness 演化线（Evo-Bench → AI4AI → DarwinX → StateM → HarnessDev → JIT-Agent…）反复出现「演化集涨得多、留出集涨得少」（DarwinX §5.1 训练子集 0.505→1.000 而留出 68.3%）。
- RRSI 的「少改一点」与 08-14 从三篇论文拼出的「只生成对强基线的有界修改」一致；Mid-Harness 是同一条线落在单步动作上的版本。泄漏筛查是「探针只在未披露的轴上有效」的反面。
- 09-10 起反复问的「RSI 有没有人报第二圈」：RRSI 有很多轮迭代，但没有「改进者本身被改进」的一圈；False Frontiers 是第一个报了多轮、并显示第二圈开始变坏的数据。
- False Frontiers 与 U-OPSD（08-12）、Yale 四条去相关 arm（08-18）是同一判断；「来源比质量重要」与 08-26 事故复盘（agent 读了公开论文去建模评分器）、BCIT（09-06）的「光有来源不够、必须带适用条件」在同一条线上。
- Eat Your Precision 是「优化一个固定度量就会把它打坏」的又一个实例。
- Gains and Collapse 与 09-03 记的 OPSA 那篇（「主要在重分配已有概率质量」）同一结论，来自独立的另一组人。UniEvo-VL 按 09-08 那篇综述的「重建判据」要问学生能否自己重建那条批评。SRD 是「失败比成功更有信息」那条线在信用分配上的实现。多教师 OPD 从 08-07「完成子领域化」到现在仍每周稳定出现。
- Motion Mamba 2.0 / WorldCrafter 的「有界状态 + 检索」：08-14 记过长时流式生成收敛到这个结构。
- DeepSeek-V4.1-Flash 与 08-14 记的「缓存命中 vs 未命中 50×」是同一件事的模型侧；TokenRouter 让路由主线在 08-18 那四层之外又多一层。
- Latent Reasoning 那篇正好落在监控失效栈第 6 项（没有可读 artifact）与第 11 项（artifact 完整而另有因果通道绕过它）之间。
- Shall We Approve 是「证据面」第一次落在审批闸门本身上，与 09-08 `Blocking Monitors are Bad` 提的「把被拦下的动作在模拟里跑完」是同一个动作的两个用途。CLASHarness 让 Anthropic 08-13 那个「地盘战」第一次变成基准。APEX-Harm 与 08-12 WeClawArena、09-08 Notion connector 注入同一条线。
- Jeva 的 null-aware 要求正是 CaRL 那条「模型不知道自己的边界」的结构性要求；MemT-1.0 接着 Metis（08-03）。
- 原趋势第 4 条：具身侧把 GPT-6 Astra 当作范式锚点，但几篇讲它的论文都在解读同一个外部事件。

#### 落盘核验

原文没有保留核验输出。12-15 按新规范改写后重跑 `scripts/hf_digest_verify.py <digest> ~/fetch-cache/hf43`：

```
① ids cited 48 not in window []
② References label↔title mismatches 0
③ figs referenced 2 unresolved [] unreferenced []
④ table rows 39 upvote mismatches []
⑤ 正文引用 48 个 id、不在 references.bib 里 0 []
```

</details>
