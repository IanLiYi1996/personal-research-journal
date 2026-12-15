# HF 每日论文 · 11 月 25 日下午：agent 心里写着「还不确定」，手上却照样交答案

> 本份补齐 11-23 ~ 11-25 三天进入 Hugging Face Daily Papers、上午那份没覆盖到的 30 篇论文（20 篇是上午漏掉的高票论文，10 篇是下午新进来的）。同日上午那份见 [[2026-11-25-hf-daily-papers-sep15-nov25]]。
>
> **Tags**: hf-daily-papers, agent-metacognition, RLVB, harness, evaluation-validity, compaction

## 今天看什么

- **agent 早交答案，不是因为不知道自己不确定，而是知道了也不照做。** [RLVB](https://huggingface.co/papers/2611.32884)（NTU DeCLaRe Lab，86▲）发现：agent 自己写的「当前判断」里还列着好几个候选答案时，它仍有 3%–69% 的时候直接提交。用模拟器算出的精确后验给每一步打分训练后，这个比例降到 0.1%–10%，三个模型、三个基准上平均提高 17 分。**最值得读。**
- **「能说出规则」和「按规则做」是两回事。** [ICLWorld](https://huggingface.co/papers/2611.32649) 里 GPT-6 Astra 回答机器人规则问题 98% 正确，真去完成任务只有 20%；[Non-penetrating World Models](https://huggingface.co/papers/2611.27963) 发现视频世界模型内部早就知道「这个动作会穿模」，只是没用上。
- **agent 的外壳（harness）不只决定「看到什么」，还决定「什么时候看、什么时候动」。** [AutoPILOT](https://huggingface.co/papers/2611.28202) 让模型写一段控制器自己接着玩游戏，实时成功率 38% → 69%；[NightWatch](https://huggingface.co/papers/2611.28947) 挂一个 0.8B 小模型盯屏幕，电脑操作 agent 浪费的时间少一半。
- **「没测到泄露」不等于「没有泄露」。** [Separating Measurement Failures from Defence Failures](https://huggingface.co/papers/2611.31752) 重审拆分式 LLM 隐私评测：24 个必需的探针只有 4 个合格，而就这 4 个仍在 13 个配置里查出了泄露。
- **金融：** 蚂蚁国际的支付基础模型 [Antom 3-in-1](https://huggingface.co/papers/2611.25403)（97▲）四个月线上实验里，整体损失率比现有 XGBoost 线上模型低 37.88%（内部数据，无外部复核）。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Antom 3-in-1](https://huggingface.co/papers/2611.25403) | 蚂蚁国际支付基础模型，线上损失率 −37.88% | 97 |
| 2 | [cmHC](https://huggingface.co/papers/2611.27193) | 用几何收缩平衡 Hyper-Connections 的多路残差混合 | 94 |
| 3 | [RLVB](https://huggingface.co/papers/2611.32884) | 用可验证的后验逐步给奖励，教 agent 按自己的判断行动 | 86 |
| 4 | [Loom Attention](https://huggingface.co/papers/2611.30634) | 让 head 对更早 head 的输出做注意力，形成第二条残差流 | 83 |
| 5 | [NightWatch](https://huggingface.co/papers/2611.28947) | 0.8B 流式小模型盯屏幕，电脑操作 agent 少等少浪费 | 83 |
| 6 | [ACAP](https://huggingface.co/papers/2611.31205) | 一台机器人由一队异步 coding agent 分组控制 | 60 |
| 7 | [Non-penetrating World Models](https://huggingface.co/papers/2611.27963) | 用世界模型内部信号拦截穿模动作，违例率 74% → 16% | 60 |
| 8 | [3AGameFactory-Motion](https://huggingface.co/papers/2611.30013) | agent 给 3D 资产自动绑骨并生成复杂动作 | 59 |
| 9 | [Let the Fixer Decide](https://huggingface.co/papers/2611.12164) | 按修复模型的似然训练代码定位器，少读 27.5% 代码 | 59 |
| 10 | [nanoAstra](https://huggingface.co/papers/2611.29338) | 公开复现「VLM 当机器人操作基础模型」的训练 | 56 |
| 11 | [WeMM-Ecom](https://huggingface.co/papers/2611.30662) | 微信电商多模态内容理解模型 | 54 |
| 12 | [CUA-SEE](https://huggingface.co/papers/2611.30962) | 电脑操作 agent 的评测任务与判分器一起自动演化 | 45 |
| 13 | [Clover-35B-A3B](https://huggingface.co/papers/2611.24636) | MoE 扩散语言模型，自报 SWE-bench Verified 73.6 | 45 |
| 14 | [Video Foresight OPSD](https://huggingface.co/papers/2611.26954) | 无标注视频上用自蒸馏学「预见」推理 | 43 |
| 15 | [Innata-0](https://huggingface.co/papers/2611.30254) | 模型与 agent 协同设计的具身世界系统 | 42 |
| 16 | [S-Mind](https://huggingface.co/papers/2611.28649) | 把多视角几何内化进模型做空间推理 | 41 |
| 17 | [ViDecide](https://huggingface.co/papers/2611.26389) | 视频扩散模型按决策链逐步推理，并学会何时停 | 41 |
| 18 | [AutoPILOT](https://huggingface.co/papers/2611.28202) | 实时游戏 harness：模型可写闭环控制器自己接着玩 | 34 |
| 19 | [PartAgent](https://huggingface.co/papers/2611.32554) | 集成专家模型 + 闭环修正的 3D 部件分割 agent | 32 |
| 20 | [CSPD](https://huggingface.co/papers/2611.27376) | 把各个 RL 专家蒸馏成可拼接的 soft prompt | 32 |
| 21 | [ICLWorld](https://huggingface.co/papers/2611.32649) | 测 agent 从演示里学反直觉规则：会说不会做 | 17 |
| 22 | [Mega-MMDF](https://huggingface.co/papers/2510.22622) | 120 万条多模态深度伪造检测数据与基准 | 7 |
| 23 | [Nemotron VisualCreation](https://huggingface.co/papers/2611.31358) | 「像素即代码」的视觉创作 agent | 5 |
| 24 | [Measurement vs Defence Failures](https://huggingface.co/papers/2611.31752) | 把隐私评测结论拆成五种状态，「测不到」≠「没有」 | 4 |
| 25 | [Distill to Loop](https://huggingface.co/papers/2611.31977) | 把预训练 DiT 蒸馏成圈数可调的循环模型 | 3 |
| 26 | [SpatialArena](https://huggingface.co/papers/2611.32816) | 几何基础模型统一评测：对齐方式比模型差距还大 | 2 |
| 27 | [FFN 本征维度](https://huggingface.co/papers/2611.32782) | 用 PCA 测每层 FFN 实际用到的维度 | 2 |
| 28 | [InstructReplay](https://huggingface.co/papers/2611.32918) | 知识微调时回放模型自己的回答，通用能力几乎不掉 | 1 |
| 29 | [RECAP](https://huggingface.co/papers/2611.31258) | 上下文压缩与策略联合训练，长程 agent +4 分 | 1 |
| 30 | [FATCAT](https://huggingface.co/papers/2611.31129) | 电磁故障注入在边缘芯片上物理打穿模型对齐 | 1 |

## 精读：agent 为什么不照自己的判断行动？（Lazy Agents Answer Against Their Own Beliefs / RLVB，NTU DeCLaRe Lab，86▲）

> [2611.32884](https://huggingface.co/papers/2611.32884) · Richmond Sin Jing Xuan, Peilin Feng, Wenbin Wang, Soujanya Poria · DeCLaRe Lab, NTU · 11-24

**一句话**：RLVB（Reinforcement Learning with Verifiable Beliefs，用可验证的信念做强化学习）在规则已知的模拟器里给 agent 每一步算出精确后验并据此打分，教会 agent「证据不够就别交答案」，三个模型 × 三个基准平均比原模型高 17.1 分。

**它要解决什么问题**：长程 agent（要连续做很多步才能得出答案的 agent）常常证据不够就交答案，俗称「懒」。作者发现的情况更具体：让 agent 每一轮先写一行「belief 行」（我目前认为答案可能是哪几个），**它在 belief 行里还列着好几个候选时，仍有 3%–68% 的时候直接提交答案**。也就是说，它知道自己不确定，只是没照着做。

常见的 outcome reward（只在最后按答案对错给分）修不了这个问题：蒙对和有证据地答对拿一样的分，模型学不会「什么时候该停」。

**怎么做的**：

1. **每一步都算出「真实的不确定性」。** 训练用的模拟器知道规则和隐藏答案，所以每一步都能算出精确后验 $b_t$（在已看到的证据下，各候选答案的真实概率）。
2. **用一个「后验教师」给每个动作打分。** 教师 $\pi^*$ 拿着 $b_t$ 比较「现在作答」和「再取一次证据」哪个更值，每一轮的奖励是动作在教师下的对数概率（另有给 belief 行打分的变体）：

$$R(h,x)=\underbrace{\log\pi^*(u\mid b)}_{\text{action}}+\underbrace{S_{\text{dec}}+\eta(S+W)}_{\text{stated belief（变体）}}$$

3. **奖励故意不对称。** 证据不够就答，扣得很重（论文 Figure 1 的杯子例子是 −7.42）；证据够了还多走一步，只扣一点时间折扣。所以它主要教的是「别早答」。
4. **按 agent 自己的能力校准停止规则。** 教师只通过 $\hat\rho$（agent 自己测得的答题准确率）依赖 agent：agent 越不可靠，作答的价值越低，教师就越要它继续取证。

主版本 RLVB 只给动作打分、不直接给 belief 行打分；但因为更新的是整轮输出的似然，belief 行会跟着一起被训练。直接给 belief 行打分的变体 RLVB (EM) 并没有更准。

![RLVB vs GRPO / PPO 的信用分配](2026-11-25-hf-daily-papers-nov25b/rlvb-credit.png)

*这张图看什么（论文 Figure 2）：三种方法怎么把功劳分给每一步。GRPO 按整条轨迹给分；PPO 按步给分，但打分的是一个看得见隐藏答案的 LLM 裁判；RLVB 按步给分，依据是模拟器能验证的精确后验。*

**结果**（Table 1 中 Qwen3.5-4B 一行，均值来自 3 个采样种子；OOD＝训练时没见过的分布）：

| Qwen3.5-4B | HiddenGames | Pro-Worlds（OOD） | RoboQuest（OOD、无精确后验） |
|---|---|---|---|
| 原模型（带 belief 行） | 38.1 | 23.9 | 41.3 |
| GRPO（只按结果给分） | 32.5 | 15.1 | 36.9 |
| PPO（只按结果给分） | 22.9 | 11.6 | 12.6 |
| PPO（LLM 裁判给 belief + 动作打分） | 40.5 | 29.1 | **57.1** |
| **RLVB** | **48.5** | **32.1** | 54.0 |
| 后验教师（上限参考） | 97.5 | 100.0 | — |

（不带 belief 行的原模型三列分别是 26.5 / 20.2 / 39.6。）

这些数字说明三件事：

- **RLVB 在九个「模型 × 基准」组合里赢了 8 个**（含 RLVB (EM) 变体），相对原模型平均 +17.1。唯一输的一格是上表 RoboQuest：这个基准算不出精确后验，LLM 裁判版 57.1 高于 RLVB 的 54.0。
- **只按结果给分的训练反而有害**：GRPO 平均 −1.0、PPO 平均 −5.1，Qwen3.5-4B 在 RoboQuest 上 PPO 掉了 27 分。只优化最终成功率，会把「知道何时停」训坏。
- 作者主动报告了换设置重训的波动：HiddenGames 48.5–50.0、Pro-Worlds 28.3–32.1、RoboQuest 54.0–56.9，最多差约 4 分。所以 RoboQuest 上 RLVB 和裁判版的 3.1 分差距在波动范围内。

**它到底改变了什么**（论文 §4.6，作者列了三个解释，自己否掉两个）：

| 假说 | 怎么测 | 结论 |
|---|---|---|
| 证据读得更准 | belief 行完全正确的比例 | 不成立：有的设置反而下降（Qwen3-VL-4B HiddenGames 46.8 → 41.0）；但同一状态下 RLVB 的 belief 行更谨慎，少列「单一答案」 |
| 取证步骤更好 | 每一步把正确答案的后验抬高多少 | 不成立：第一步提升 15.6% / 14.9% / 14.8%（原模型 / 裁判版 / RLVB）几乎一样 |
| **照自己的 belief 行行动** | belief 行列多个答案时仍提交的比例 | **成立：原模型 3.2%–69.1% → RLVB 0.1%–10.0%** |

也就是说，**提升几乎全来自「看到自己不确定 → 不交答案」这一环**，而不是看得更准或查得更好。按作者的分解，准确率上升主要来自「在更充分的证据下才作答」，同一证据水平下的答题准确率几乎没变。

作者还试了一个更便宜的办法：在 harness 里加一道检查，第一次作答不收，让 agent 再确认一次证据够不够。它让原模型在 RoboQuest 上涨 6.1–11.3 分，在另两个基准上最多变化 1.9 分；在 Tabletop 任务上被问一次后继续取证的只有 2%–17%。作者原话：「Such a check cannot replace an agent that acts on its own belief.」靠 agent 自我评估的闸门，问的恰好是它刚答错过的那个问题。

**要打折扣的地方**（多数是作者在 Limitations 和 §4.6 自己写的）：

- **只适用于规则已知、能算精确后验的任务。** RoboQuest 没有精确后验，只能用「满足了多少需求」代替，恰恰在这里裁判版赢了。
- **学会了「别早答」，没学会「该交了」。** 在 MiniGrid / MineSweeper 上每一步只把后验抬高 ≤1%，RLVB 没有提升；MineSweeper 上它只在 3%–16% 的局里作答，Qwen3-VL-4B 的 81 个未作答局里有 44 个最后十步一点新证据都没拿到。不对称的奖励（早答 −7.42 vs 多走一步约 −0.2）把它推向了这一端。
- **证据已经足够时的错答从 2%–4% 涨到 10%–15%**（主要在 Tabletop）。
- belief 行只能写「候选答案集合」，表达不了概率大小。
- 九个组合里的模型全是 Qwen 家族（Qwen3-VL 与 Qwen3.5）。不过同一模型上只按结果训练的基线是负的，说明并非「什么信号都能涨分」。

**对我们有什么用**：做 agent 评估时，「模型能说出自己不确定」和「模型会因此停下」要分开测；只测前者会高估后者。如果要加「确认一下再交」的闸门，最好依赖独立于 agent 自述的硬证据，而不是再问它一次。

## 其余论文

以下除特别注明外，只读了摘要。

**agent 的外壳：什么时候看、什么时候动**

- **AutoPILOT**：作者认为模型玩实时游戏差，很大一部分差在 harness（决定模型看到什么、记住什么、输出怎样变成动作的那层外壳）。已有的 VISTA 每次调用最多发一个动作，agent 只能按自己「想」的速度行动；AutoPILOT 允许一次调用发原子动作、开环宏，或**写一段闭环控制器自己接着玩，直到把控制权交回**。120 个浏览器游戏的 AFK-Bench 上，同预算下 GPT-6.1 Sol 实时成功率 68.6% vs VISTA 38.3%；GameWorld 上 VISTA 从暂停模式的 84.1% 掉到实时的 42.9%，AutoPILOT 实时仍有 80.0%，并用约 1/5 的 API 成本达到 VISTA 的最终成功率。
- **NightWatch（Don't Sleep, Keep Watch）**：电脑操作 agent（CUA）按截图感知，而模型思考需要时间，动作执行时屏幕可能已经变了。作者挂一个 0.8B 的流式「快系统」监视屏幕，不改 agent 的模型、prompt 或动作空间：OSWorld 上非推理耗时 −33%、浪费时间 −53%，成功率不变；DynaCU-Bench 39.5% → 44.2%。作者的结论：「the timing of perception is as critical as its content」。
- **ACAP**：一台机器人被组织成一队常驻的 coding agent，每个管一组部件（手臂＋夹爪、躯干＋底盘），由一个上层 agent 协调它们之间的物理依赖。

**评测本身靠不靠得住**

- **Measurement vs Defence Failures**（本份最被低估的一篇）：重新分析拆分式 LLM（模型一部分在本地、一部分在服务器）隐私评测的已有证据，把每条结论归入五种状态之一：确认泄露 / 未检测到 / 覆盖不明 / 测量无效 / 超出范围的推断。关键是把「没测到泄露」和「测量覆盖不够、不知道有没有」分开。19 个配置里，24 个必需的探针只有 4 个合格，而这 4 个校准过的探针仍在 13 个配置里确认了泄露；1,522 项检查、122 个用 SHA-256 固定的产物，都能重跑。
- **SpatialArena**：几何基础模型（从图像估计深度、相机位姿等的模型）已发表的数字既不可比（采帧、分辨率、测试划分都不同），也不稳健：**在错误的坐标空间里对齐深度会让误差接近翻三倍，标准的轨迹对齐会把失败方法的误差低估最多 2.6 倍**，比模型之间的差距还大。
- **CUA-SEE（Self-Evolving Evaluation Environments）**：评测任务和可执行的判分器（verifier）从 agent 的运行记录里一起演化，包括把变化的需求翻译成基于状态的检查点并做对抗验证。风险在于评分者和被评者一起演化，可能被一起带偏；摘要没说判分器如何留在优化压力之外，需要读全文。
- **ICLWorld**：160 个规则反直觉的任务、30 个环境、630 段演示视频，测 agent 能否从演示中学会新规则。Claude Opus 5.5 / GPT-6 Astra 在电脑使用任务上 82% / 76%，在机器人任务上只有 27% / 26%；不给演示时最多 8%。**Astra 回答机器人规则问题 98% 正确，任务完成只有 20%**：能说出规则，不等于能按规则做。

**长程训练里怎么「不忘」**

- **RECAP**：长程 agent 需要把上下文压缩成摘要（compaction）。RECAP 把压缩和策略一起训练，原则是「**好摘要应当让后续行为和看完整历史时一样**」，用两种上下文下后续行为的差异做训练目标。Qwen3.5-4B 上 BrowseComp-plus +4.6、SWE-bench Verified +4.3。用「行为不变」而不是「内容不变」定义好摘要，原则上能抓到「必须遵守的约束在摘要里被弱化」这类问题，但摘要里没测。
- **InstructReplay**：给模型灌新知识的微调会让通用能力平均掉 35 分，回答长度至少减半。把初始模型自己对一组通用指令的回答混进训练，五个通用基准的平均下降从 28.1 分降到 2.4 分，新知识照样学会。作者用对照实验确认，关键是「回放模型自己的回答」而不是损失函数形式。
- **CSPD（Composable Soft-Prompt Distillation）**：冻结 RL 前的模型，把每个 RL 专家各自蒸馏成一段 soft prompt（可训练的提示向量），要组合时直接拼接。23 个设置里 22 个恢复 ≥90% 的专家增益，全组合 67.83 vs 基线 MOPD 67.79，吞吐与原模型相差 1.5% 以内。不动权重，就不会遗忘。

**世界模型与具身：信息已经在模型里**

- **Non-penetrating World Models**：开源交互式视频世界模型没有一个能可靠防止穿模，但 DiT 的隐状态里已经编码了「这个动作会不会穿模」。冻结 DiT、训一个小预测头，把不安全的动作换成最接近原意的安全动作：六个世界模型平均违例率 74% → 16%，并能零样本推广到开放场景、第三人称视角和移动障碍物。
- **nanoAstra（A Glimpse of Training VLMs as Foundation Models for Robotic Manipulation）**：作者明说 GPT-6 Astra 在机器人控制上泛化很强，但训练细节没公开，于是尝试复现，方法是语义动作原语 + 保住原有能力的 SFT。与 ICLWorld 有共同作者。
- 另有：Innata-0（模型与 agent 协同设计的具身系统）、S-Mind（把多视角几何内化成空间 token）、ViDecide（视频扩散模型按决策链训练，并学会何时停止）、3AGameFactory-Motion（3D 资产自动绑骨与动作生成）、PartAgent（3D 部件分割 agent）。

**安全**

- **FATCAT**：非侵入式电磁故障注入，用射频侧信道把注入时机同步到 prefill 阶段，**不需要任何软件权限或模型访问**，就在 Jetson Orin Nano / AGX Thor 上让 Llama 3.2 1B、Gemma 3 1B 稳定地执行本该拒绝的请求；在一台由 SmolVLA 控制的六自由度机械臂上让手臂突然猛冲，「in two instances the robotic arm attempted to pinch the paper author」。前提是物理接触设备，测的都是小模型，样本量未知。它说明「把安全检查放进硬件」的前提——硬件可信——在边缘设备上不一定成立。
- **Mega-MMDF / DeepfakeBench-MM**：120 万条伪造片段、22 条伪造流水线的多模态深度伪造检测数据集。论文是去年 10 月的，这次才进入 HF 列表。

**架构、效率与其他**

- **Loom Attention**：一个 head 除了对 token 做注意力，还对更早 head 的输出做「纵向」注意力，用归一化门控线性注意力存进每个 token 的矩阵记忆，相当于**第二条残差流**，让「控制」和「内容」走两条路。线性注意力的背景见 [[2026-08-12-topic-softmax-linearization-and-k3]]。cmHC 同样在研究残差流怎么多路化。
- **Clover-35B-A3B-Preview**：MoE 扩散语言模型，把 Gated DeltaNet 改造成块扩散。自报 SWE-bench Verified 73.6、Terminal-Bench 2.1 51.7，GB300 单卡 BF16 batch=1 下「reported」680 tok/s。扩散语言模型过去被认为明显落后自回归模型，若属实是个反例，等第三方复现。
- **Let the Fixer Decide（FGL）**：代码定位器不学「参考补丁改了哪些文件」，而学「冻结的修复模型读哪些代码最可能写出能通过验证的补丁」；找到 bug 的频率相同时少读 27.5% 代码。修复要读的代码不等于要改的代码。
- **Antom 3-in-1 Transformer**（金融）：约 7B 参数、每个任务路由激活约 1.7B 的支付基础模型，同时用序列、表格、图三种表示。跨业务迁移目标指标 +34.5%；四个月线上实验中，整体损失率比生产中的 XGB-Online 低 37.88%。全部是蚂蚁国际内部数据和线上实验，没有外部复核；但「线上 A/B 对比生产基线」在金融风控里是最硬的一种证据。
- **Distill to Loop（Dooop）**：把预训练的普通 DiT 蒸馏成循环模型，每一圈都向老师对齐，测试时圈数可调，循环 transformer 不必从头预训练。
- **FFN 逐层本征维度**：用 PCA 测每层 FFN 下投影输入的本征维度（实际用到的维度），结论是各层用同样宽度的 FFN 可能是浪费。
- 另有：WeMM-Ecom（微信电商多模态理解，用了在线策略蒸馏）、Video Foresight OPSD（无标注视频上的在线策略自蒸馏）、Nemotron-Labs-VisualCreation（「Pixel as Code」的视觉创作 agent）。

## 本期观察

**「模型知道」和「模型照着做」是两个可以分开测的量。** 同一天三篇互不相干的论文都测出了这道缝：RLVB 里 agent 的 belief 行写着不确定，仍有最多 69% 的时候提交；ICLWorld 里 Astra 能答对 98% 的规则问题，只完成 20% 的任务；Non-penetrating 里世界模型的隐状态能预测穿模，模型却照穿。只靠「问它」或「用探针读它」来证明能力，会系统性高估它实际会怎么做。评估方案里凡是用「模型能说出 X」作证据的，都应配一个「模型按 X 行动」的测量。

**harness 设计多了一条时间轴。** 过去讨论 harness 多是「给模型看什么、让它记住什么、能调哪些工具」。AutoPILOT 管的是动作什么时候发出，NightWatch 管的是感知什么时候发生，ACAP 管的是多个控制者之间怎么异步。同一个模型，在暂停模式和实时模式下成功率能差一倍。

**评测报告本身开始被当成研究对象。** Measurement vs Defence 把「没测到」和「没有」拆成不同状态，SpatialArena 发现对齐方式造成的差异比模型之间还大。两篇都在让数字更诚实；CUA-SEE 则让评测跟着 agent 一起演化，带来判分器被带偏的新风险。

## 留给后续的问题

1. RLVB 在算不出精确后验的任务上，能否用估计的后验替代？RoboQuest 上裁判版反超的那一格是否就是答案？
2. CUA-SEE 的判分器在演化中怎样避免被它评的 agent 带偏？（需读全文）
3. RECAP 的「行为不变」目标，能否抓到压缩时「必须」类约束被弱化成「可以」的情况？
4. 给 ICLWorld 里的模型加上 RLVB 式「照自己判断行动」的训练，「会说 98% / 会做 20%」的差距能缩小多少？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2611.25403](https://huggingface.co/papers/2611.25403) | Antom 3-in-1 Transformer: A Payment Foundation Model |
| [2611.27193](https://huggingface.co/papers/2611.27193) | cmHC: Balancing Stream Mixing in Hyper-Connections via Geometric Contraction |
| [2611.32884](https://huggingface.co/papers/2611.32884) | Lazy Agents Answer Against Their Own Beliefs: Reinforcement Learning with Verifiable Beliefs Teaches Them to Act on What They Believe |
| [2611.30634](https://huggingface.co/papers/2611.30634) | Rewirable Circuits in Transformers with Loom Attention |
| [2611.28947](https://huggingface.co/papers/2611.28947) | Don't Sleep, Keep Watch: Proactive Perception for Computer-Use Agents |
| [2611.31205](https://huggingface.co/papers/2611.31205) | ACAP: Asynchronous Coding Agents for Efficient Robot Control |
| [2611.27963](https://huggingface.co/papers/2611.27963) | Non-penetrating World Models |
| [2611.30013](https://huggingface.co/papers/2611.30013) | 3AGameFactory-Motion: Agentic Rigging and Reliable Complex Motion Generation for Diverse 3D Assets |
| [2611.12164](https://huggingface.co/papers/2611.12164) | Let the Fixer Decide: Training a Code Localizer from the Fixer's Likelihood |
| [2611.29338](https://huggingface.co/papers/2611.29338) | A Glimpse of Training VLMs as Foundation Models for Robotic Manipulation |
| [2611.30662](https://huggingface.co/papers/2611.30662) | WeMM-Ecom: Advancing Multimodal Content Understanding for WeChat E-Commerce |
| [2611.30962](https://huggingface.co/papers/2611.30962) | Self-Evolving Evaluation Environments for Computer-Use Agents |
| [2611.24636](https://huggingface.co/papers/2611.24636) | Clover-35B-A3B-Preview Technical Report |
| [2611.26954](https://huggingface.co/papers/2611.26954) | Learning Video Foresight Reasoning from Unlabeled Videos via On-Policy Self-Distillation |
| [2611.30254](https://huggingface.co/papers/2611.30254) | Innata-0: A Native Embodied World System with Model-Agent Co-Design |
| [2611.28649](https://huggingface.co/papers/2611.28649) | S-Mind: Internalizing Multi-View Geometry for Spatial Intelligence |
| [2611.26389](https://huggingface.co/papers/2611.26389) | ViDecide: Teaching Video Diffusion Models to Reason and Plan Step by Step |
| [2611.28202](https://huggingface.co/papers/2611.28202) | AutoPILOT: A Visual Agent Harness for Real-Time Gameplay |
| [2611.32554](https://huggingface.co/papers/2611.32554) | PartAgent: Agentic 3D Part Segmentation via Expert Integration and Closed-Loop Refinement |
| [2611.27376](https://huggingface.co/papers/2611.27376) | Composable Soft-Prompt Distillation of RL Experts: Toward Continual Post-Training |
| [2611.32649](https://huggingface.co/papers/2611.32649) | ICLWorld: Benchmarking In-Context Learning of Agents from Digital to Physical Worlds |
| [2510.22622](https://huggingface.co/papers/2510.22622) | Mega-MMDF and DeepfakeBench-MM: Benchmarking Multimodal Deepfake Detection Across Diverse Forgery Pipelines |
| [2611.31358](https://huggingface.co/papers/2611.31358) | Nemotron-Labs-VisualCreation: Pixel as Code for Agentic Visual Creation |
| [2611.31752](https://huggingface.co/papers/2611.31752) | Separating Measurement Failures from Defence Failures in Split Language-Model Privacy |
| [2611.31977](https://huggingface.co/papers/2611.31977) | Distill to Loop: Turning Pretrained Diffusion Transformers into Looped Models with Adjustable Depth |
| [2611.32816](https://huggingface.co/papers/2611.32816) | SpatialArena: Where Do Geometric Foundation Models Stand? |
| [2611.32782](https://huggingface.co/papers/2611.32782) | Measuring Layer-wise Intrinsic Dimensionality of FFNs in LLMs via PCA |
| [2611.32918](https://huggingface.co/papers/2611.32918) | InstructReplay: Replaying Assistant Turns to Preserve General Behavior During Factual Fine-Tuning |
| [2611.31258](https://huggingface.co/papers/2611.31258) | RECAP: Training Long-horizon LLM Agents with Context Compaction |
| [2611.31129](https://huggingface.co/papers/2611.31129) | FATCAT: Fault Injection Attacks Targeting Chip-level Alignment |

<details><summary>运行记录（抓取与核验）</summary>

#### 覆盖与快照

- 日期桶 11-23 / 11-24 / 11-25，读取时刻 2026-11-25 17:42 UTC（快照 `~/fetch-cache/hf44/`，mtime 17:42:16）。基线是今早 `sep15-nov25` 那份的快照 `~/fetch-cache/hf43/`（读取 09:43）。

#### Context（原文）

- 这是当日第二份（`date -u` = 11-25 17:41，今早 09:43 那份 `sep15-nov25` 已落盘），由新的 systemd `digest-hf-pm` timer 触发，是十周来第一次「晚班按时刻起跑」。
- 桶读数（09:43 → 17:42，间隔 8.0h）：11-23 26 → 26（不动）· 11-24 74 → 73（−1）· 11-25 41 → 51（+10）；拉 11-26 返回错误对象（上限 11-25，guard 生效）。
- 抓取前写下的预测（`_prediction.txt`，先于 curl）：A 点估计 16、区间 [3,35]；消失 0–2；证伪条件 A<3 或 A>35，或消失 ≥4。实测 A = 10（全部落在 11-25 桶），落在区间内、点估计偏高 37%；消失 1 条，落在 0–2 之内，两条预测都没被证伪。这是一个 8.0h 的长窗口读数，按 09-15 那条约定照记：折算 1.25 篇/h，不拿它外推。
- 当日桶又丢了一条：`2611.31237`（Let Vision-Language Models Generate Images through Their Representations，09:43 时 9▲）09:43 在 11-24 桶，17:42 不在 11-23 ~ 11-25 任何一个桶里。只重抓了这三个桶，所以只能说「它不在这三个桶里」，不能说它从 `daily_papers` 整个消失了。今早那份没引它，今早的核验结果不受影响。待查：它是被移到了别的桶，还是整个消失？（下一跑抓全窗口时查）
- 去重两个口径：窗口唯一 150 篇。A = 10（按 id 集合差，相对 09:43 快照）· B = 146（对最近 8 份 digest 的已引用 id）· B − A = 136 · A∖B = 0。A ≠ B，所以不存在「A = B 的两种成因」的问题；`B − A = 136` 全部是今早那份在这三个桶里的未引用残留。今早那份窗口 2,619 篇只按 id 引了 48 个，排序按十周累积的 upvote，新桶天然吃亏（只累积了 0–2 天）。所以本份的主要工作是给最近三个桶补覆盖，而不是追今晚新进来的 10 篇。
- `cmHC`（94▲）今早按名提过（XingChen 团队聚合那条）但没写 id，所以它算在 B 里。本份补上 id、正文不再展开。
- 选法：B−A 里按 upvote 取前 20 ＋ A 的全部 10 ＝ 30 篇，全部入库。原总览表的「桶 / 口径」两列：#1–#20 为上午残留（B−A），#21–#30 为 A（今晚新出现）；桶分布 11-23：cmHC、Non-penetrating、Clover、Video Foresight；11-24：3AGameFactory、Fixer、nanoAstra、WeMM-Ecom、Innata-0、ViDecide、AutoPILOT、CSPD；其余 11-25。
- 项目/单位聚合（对 30 篇的作者名逐对求交）：nanoAstra（56▲）与 ICLWorld（17▲）有两位共同作者（Meng-Hao Guo、Huan-ang Gao），记为同一组；ACAP 与 ViDecide 只有一位共同作者（Xingang Pan），记下来但不合并。其余两两零交集，约 29 个独立单位。
- 全文获取：RLVB 的 HF `.md` 端点给了 266,918 字节的真正文（不是 52,630 字节的外壳）。其余 29 篇除特别注明外只读了摘要。

#### 原文中与本仓库旧笔记的对照（从正文移出）

- RLVB「outcome reward 修不了」与 CaRL 那条「错答与拒答同为 0 分」是同一根因，在另一个位置上。
- 「内部状态与输出陈述的连接两个方向都不可靠」的第三个方向：CaRL §5.7 是「内部检测到错误，输出却说 Final Correct Answer」；J-Space 是「内部没有信号，输出却凭空报告」；RLVB 是「陈述说还不确定，动作却照样提交」——陈述与动作脱节，且可测量、可训练。
- 对「闸门」那条线的反例：只靠 agent 自评的闸门问的恰好是它已经答错过一次的问题；能起作用的闸门得独立于自述（Runtime Contract 的硬证据），或者把行为训进去。
- 与 OPD 综述「特权信息」框架对照：后验教师用了学生拿不到的东西，但给的不是答案，而是「此刻证据够不够」的判断；按综述 §2.3 的重建判据，学生能从自己看到的东西重建这个判断（它本来就写着 belief 行）。推测这是它没有塌缩成 oracle 蒸馏的原因（论文没有用这套语言）。OPD 综述指出的「Qwen 上随机信号也能涨分」在这里未被排除，但 outcome-RL 基线在同一模型上是负的，削弱了这种解释。
- AutoPILOT 是 harness 效应在「输出怎样随时间变成动作」这一轴上的数据点。
- Measurement vs Defence 的「non-detection vs undetermined coverage」对应 AWS 侧反复立的「不能把『测不了』写成『没问题』」，这里被做成了一套报告格式。
- CUA-SEE：评估者与被评者一起演化，正是 08-12 Co-Evolution 综述点名的风险（「evaluator exploitation 变成内生均衡」）。
- RECAP 是对 08-27 When "Must" Becomes "Maybe"（正常 handoff 压缩产生 100% 约束失活）的训练侧回应；可以直接拿那篇的 1,296 个合成 episode 测四个约束字段的失活。
- InstructReplay 与 OPD 综述那条重建判据同方向（用学生自己的分布当锚）。
- FATCAT 打在 08-14 那篇 GPU 证书提案的承重墙下面：那篇把安全检查放进驱动/硬件，前提是硬件本身可信。
- Mega-MMDF 是「来源可检测性」那条线的视频侧数据基础设施。
- Clover：09-08 Uno 那篇给过「纯 d-LLM 落后 AR 三倍以上」的数量级。
- FGL「fixer 要读的代码 ≠ 它要改的代码」与 SWE-Bench ProMax 那条「核心改对了、外围漏了」相邻。
- 趋势原文第 4 条：「保留」从推理侧走到训练侧——RECAP 用行为不变定义好摘要，InstructReplay 回放自己的回答，CSPD 干脆不动权重。

#### 入库

- 本份新增入库 30 篇（cmHC 此前只按名提及、未入库，本次补上）。入库 30/30（逐 id 后台跑，每个 id 都打了明细行；0 次 OpenAlex fallback；不先探测、直接取目标 id）。

#### 落盘核验（原始输出）

```
① ids cited 31 not in window ['2611.31237']   [checked 11-25 17:46 UTC vs snapshot ~/fetch-cache/hf44 (4 buckets, mtime 11-25 17:42–17:42 UTC)]
② References label↔title mismatches 0
③ figs referenced 1 unresolved [] unreferenced []
④ table rows 30 upvote mismatches []   [vs snapshot ~/fetch-cache/hf44, mtime 17:42]
⑤ 正文引用 31 个 id、不在 references.bib 里 1 ['2611.31237']
```

- ①⑤ 里唯一的命中是 `2611.31237`：上面有意引用的那条消失条目，不是本份覆盖的论文，所以没有入库。其余 30 个 id 都在窗口里、也都在 bib 里。

</details>
