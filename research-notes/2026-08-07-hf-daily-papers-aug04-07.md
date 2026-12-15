# HF 每日论文 · 8 月 4–7 日：长程 agent 的关键是「状态由谁核实」，蒸馏的坑是「老师看了学生看不到的东西」

- **Date:** 2026-08-07
- **Tags:** hf-daily-papers, digest, long-horizon-agent, harness, on-policy-distillation, 世界模型, 信用分配, RSI
- **覆盖:** 2026-08-03 → 08-07 进入 Hugging Face Daily Papers 的论文，本期新增 141 篇，下面精选 25 篇 + 2 篇精读。上一期见 [[2026-08-03-hf-daily-papers-aug01-03]]。

## 今天看什么

- **长程 agent 不是「跑得更久」，而是「状态怎么管」。** 阿里 [LongHorizon-Harness](https://huggingface.co/papers/2608.01964)（156▲，本期第一）把 agent 拆成「经理 / 执行者 / 审计员」三个角色，执行者说「做完了」不算数，只有审计员在环境里查过才算。同一个 Qwen 模型在 WeaveBench 上的通过率从 51.8% 涨到 80.7%。**最值得读。**
- **自蒸馏为什么会让模型「装作知道答案」？** [DAPD](https://huggingface.co/papers/2608.01735)（105▲）用一个干净的对照实验证明，根因是老师看到了参考答案而学生看不到，而不是老师水平不够。更重要的发现：常用的 OPSD 方法在 8B 以上模型上几乎没有收益。
- **同一个坑出现在三个领域。** DAPD（参考答案）、[When Teachers Mislead](https://huggingface.co/papers/2608.03632)（伪信号）、[Deferred Exposure](https://huggingface.co/papers/2608.01755)（自动驾驶标注时把真实未来轨迹给了老师），都是老师看了学生推理时看不到的信息，于是教出学生无法复现的行为。
- **on-policy distillation 一周 16 篇。** 变体已经按「异构 / 多老师 / 视觉 / 多语言 / agentic / 弱到强」排成矩阵，但只有 DAPD 报告了跨模型规模的结果。
- **自我改进的回路同时也是攻击面。** [SkillJack](https://huggingface.co/papers/2608.03509) 演示了在自进化 agent 的技能库里植入持久后门。

## 论文总览（按点赞排序前 25）

| # | 论文 | 一句话 | ▲ |
|---:|---|---|---:|
| 1 | [LongHorizon-Harness: Advancing Long-Horizon Agents for Real-World Tasks](https://huggingface.co/papers/2608.01964) | 长程 agent 改成「经理-执行-审计」三角色的状态管理（精读） | 156 |
| 2 | [SwanTale: 统一多说话人语音与音频生成（instruct + zero-shot）](https://huggingface.co/papers/2608.02023) | 一个模型同时做多人语音和音频生成 | 150 |
| 3 | [Deferred Exposure of Future Trajectories：自动驾驶 VLM 的可验证推理](https://huggingface.co/papers/2608.01755) | 标注推理链时别先给老师看真实结果 | 139 |
| 4 | [DAPD: Dual-Anchored Policy Distillation](https://huggingface.co/papers/2608.01735) | 解决自蒸馏里「学生装作知道答案」的问题（精读） | 105 |
| 5 | [Mental World Modeling](https://huggingface.co/papers/2607.27201) | 世界模型要追踪他人的信念和意图，不只是物理状态 | 102 |
| 6 | [MerchantBench：电商长期一致性 agent 基准](https://huggingface.co/papers/2607.28956) | 测 agent 在电商经营里长期行为是否前后一致 | 92 |
| 7 | [JoyAI-Video-Edit：自回归扩散的实时开放式视频编辑](https://huggingface.co/papers/2608.03974) | 实时视频编辑，用了蒸馏 | 81 |
| 8 | [Hunyuan3D-Buffalo 1.0：统一 3D 生成/理解/编辑](https://huggingface.co/papers/2608.02711) | 3D 生成、理解、编辑合一 | 79 |
| 9 | [AURORA-LM：连续隐空间扩散语言模型](https://huggingface.co/papers/2608.02602) | 让扩散模型直接学高容量文本隐向量 | 74 |
| 10 | [InfiniSplat：单图大基线视图合成的隐式高斯解码](https://huggingface.co/papers/2608.02437) | 单张图合成大视角变化的新视图（3DGS） | 60 |
| 11 | [Progressive Agent Skill Generation via RL（Skill-α）](https://huggingface.co/papers/2608.01678) | 用 RL 训练 agent 生成技能 | 58 |
| 12 | [ABSeeker：答案回溯信用分配训练长程搜索 agent](https://huggingface.co/papers/2608.05102) | 把最终对错拆成每一步的奖励 | 55 |
| 13 | [Weak-to-Strong On-Policy Distillation](https://huggingface.co/papers/2607.26246) | 老师比学生弱时怎么蒸馏 | 54 |
| 14 | [UEmbed：统一稀疏与稠密多模态嵌入](https://huggingface.co/papers/2608.02583) | 检索用的稀疏/稠密统一嵌入 | 49 |
| 15 | [ToolArtist：工具调用的统一多模态 agentic 图像生成](https://huggingface.co/papers/2608.04436) | 会调工具的图像生成 agent | 46 |
| 16 | [VAD：多模态 OPD 中的视觉证据归因](https://huggingface.co/papers/2607.28590) | 多模态蒸馏时追踪视觉证据 | 45 |
| 17 | [Video-DeepResearch：下一代多模态深度研究 agent](https://huggingface.co/papers/2608.03979) | 面向视频的深度研究 agent | 45 |
| 18 | [Knowledge-Geometry Decoupling：流式推荐的可刷新预训练迁移](https://huggingface.co/papers/2608.02738) | 流式推荐里可更新的预训练迁移 | 44 |
| 19 | [Towards Physics of Multimodal Pretraining：知识流/模态协同/早期统一](https://huggingface.co/papers/2608.05000) | 多模态预训练的机理分析 | 43 |
| 20 | [PCSD：agentic RL 的持续一致性自蒸馏](https://huggingface.co/papers/2608.01837) | agentic RL 里加自蒸馏 | 37 |
| 21 | [The Personalization Mirage：LLM 如何编造用户画像，以及自监控为何误导](https://huggingface.co/papers/2608.04570) | LLM 会编造用户画像，自检反而误导 | 37 |
| 22 | [N₀-TWAM：接触密集操作的触觉原生世界-动作模型](https://huggingface.co/papers/2607.23783) | 以触觉为核心的机器人世界-动作模型 | 36 |
| 23 | [CADENA：逐步 CAD 逆向工程](https://huggingface.co/papers/2608.00799) | 一步步还原 CAD 建模过程 | 35 |
| 24 | [SAF-OPD：OPD 的稳定优势融合](https://huggingface.co/papers/2607.29209) | 让 on-policy 蒸馏更稳 | 34 |
| 25 | [WorldExam：从表观外貌到内在反应性的世界模型基准](https://huggingface.co/papers/2608.02603) | 测世界模型能否预测物体「会怎么反应」 | 34 |

---

## 精读 1：把长程 agent 改成「状态管理」（LongHorizon-Harness，阿里 DreamX，156▲）

- **论文:** [LongHorizon-Harness: Advancing Long-Horizon Agents for Real-World Tasks](https://arxiv.org/abs/2608.01964)（arXiv:2608.01964，2026-08-04）
- **作者:** Hailang Huang, Shun Zou, Yong Wang, Shidong Yang, Yiming Hu, Fei Wei, Xiangxiang Chu（DreamX Team, Alibaba Group）

**一句话**：作者用「经理只管状态、执行者只管干活、审计员只读核查」的三角色循环，解决长程 agent 自己判断「做完了」时出错、错误又被当成事实往下传的问题；同一个 Qwen 3.7-Plus 模型在 WeaveBench 上通过率从 51.8% 涨到 80.7%。

**它要解决什么问题**：长程任务有三个老问题：误差累积与目标漂移、context rot（上下文越长，模型越抓不住重点）、任务状态丢失。作者进一步指出，现有 harness（Claude Code、Codex CLI、OpenClaw 这类包在模型外面的执行框架）虽然支持规划、分解和子 agent，仍有两个结构性缺陷：

1. **干活和记账用同一份上下文**：执行历史越来越长，状态越来越难追踪。
2. **干活的人自己判断完没完成**：一次错误的「完成了」会被写进任务状态，成为后续所有决策的前提。

第二点是要害：问题不在模型能力不够，而在**自评的错误会沿着轨迹传播并被当成事实**。

**怎么做的**：Manage-Execute-Audit（MEA）循环。

![图 1：LongHorizon-Harness 总览（论文 Fig 2）：manager 读任务状态 S_i 构造子任务契约 c_i（目标/验收标准/边界约束/相关先前证据），GUI 或 CLI executor 在全新且预算受限的上下文中执行并修改环境，read-only auditor 用只读工具独立检查结果环境产出审计报告 v_i，manager 用 v_i 更新任务状态后进入下一轮](2026-08-07-hf-daily-papers-aug04-07/lhh-mea-overview.png)
*这张图看什么：一轮循环从左到右走一遍。经理给出「子任务契约」，执行者在全新的短上下文里干活，审计员只读地检查环境，审计报告回到经理手里更新状态。只有审计报告跨轮保留。*

三个角色的权限边界是设计核心：

| 角色 | 能看到 | 能做什么 | 不能做什么 |
|---|---|---|---|
| Manager（经理） | 原任务、任务状态、全部审计报告 | 更新状态、写下一个子任务契约、决定继续/完成/卡住/求助 | 完全没有环境接口：不能看应用、查工作区、调工具 |
| Executor（执行者） | 任务、状态、契约、契约里引用的审计报告 | 唯一允许修改环境的角色 | 看不到之前轮次的原始轨迹；每轮结束后自己的轨迹和推理都被丢弃 |
| Auditor（审计员） | 任务、状态、契约、执行报告 | 只读检查环境，写审计报告 | 不能改环境；看不到执行者的原始轨迹和推理 |

几个关键机制：

- **任务状态是结构化记录**：需求、产出物、环境事实三类，每条标记为已完成 / 待做 / 卡住 / 不可信，并附上支撑它的审计证据。
- **执行者的话不能直接改状态**。原文：「a record is marked as completed only when supported by clean audit evidence」。执行报告只是未经核实的摘要，审计报告才算证据。
- **审计报告是唯一的跨轮记忆**（Fig 1 原话：audit reports are the only cross-round memory）。
- **审计报告记三类结论**：完成情况（complete/incomplete/blocked）、完整性（clean/suspect/violation）、有证据支撑的状态更新。harness 全程监控工作区，审计时只要发现环境被改动，就记为完整性违规，这份报告不能用来标记完成。
- **AgentAdapter**：保留现有后端的原生循环，三个角色都可以换后端（Claude Code / Codex CLI / OpenClaw / Hermes Agent），也可以换模型（Opus / GPT / Qwen）。
- **预算**：执行者每轮 1800 秒，经理和审计员各 300 秒，最多 25 轮。

**结果**：

![图 2：三个基准上的提升（论文 Fig 1 左）](2026-08-07-hf-daily-papers-aug04-07/lhh-benchmarks.png)
*这张图看什么：深蓝色柱是加了 LongHorizon-Harness 的结果。左上 WeaveBench 里同一个 Qwen 3.7+ 从 51.8 升到 80.7；右上 Terminal-Bench 2.1 是纯命令行任务，也从 69.7 升到 77.2；左下 OSWorld 2.0 绝对值都很低（Qwen 从 2.8 到 8.3）。*

WeaveBench（114 个 GUI + 命令行协同任务）：

| 模型 | Harness | 通过率 | 综合分 |
|---|---|---:|---:|
| Claude Opus 4.7 | Claude Code | 41.2 | 0.532 |
| Claude Opus 4.7 | OpenClaw | 35.1 | 0.482 |
| GPT-5.5 | Codex CLI | 35.1 | 0.499 |
| Qwen 3.7-Plus | Claude Code | 51.8 | 0.702 |
| **Qwen 3.7-Plus** | **LongHorizon-Harness (Claude Code)** | **80.7** | **0.835** |

OSWorld 2.0（108 个桌面任务，人类完成时间中位数约 1.6 小时）：

| 模型 | 模式 | 完全完成 | 部分完成 |
|---|---|---:|---:|
| Claude Opus 4.8 | Batched actions | 20.6 | 54.8 |
| Qwen 3.7-Plus | Single action | 2.8 | 21.5 |
| **Qwen 3.7-Plus** | **LongHorizon-Harness (hybrid)** | **8.3** | **35.2** |
| Claude Opus 4.7（34 任务子集） | Single action | 20.6 | 55.8 |
| **Claude Opus 4.7（同子集）** | **LongHorizon-Harness** | **35.3** | **66.9** |

Terminal-Bench 2.1：Qwen 3.7-Plus 从 69.7% 到 **77.2%**；换 Codex 后端 + GPT-5.6 Luna 达到 **83.1%**。

Terminal-Bench 这条最说明问题：它是纯命令行，不涉及视觉感知，也不涉及 GUI 与命令行之间的切换，所以收益不能归功于电脑操作特有的机制。显式维护状态、限制执行上下文、独立审计，对一般的长程执行同样有效。

**成本**（论文如实给出了不利数据）：

![图 3：按角色分解的 token 消耗（论文 Fig 5）：manager 只占 2.8%/2.0%/8.1%，auditor 占 19.4%/24.8%/38.1%](2026-08-07-hf-daily-papers-aug04-07/lhh-tokens-by-role.png)
*这张图看什么：经理几乎不花钱，额外开销主要在审计员身上，占总 token 的五分之一到三分之一以上。*

| 基准 | token 相对基线 |
|---|---|
| WeaveBench | 2.3 倍 |
| OSWorld 2.0 | 3.6 倍（输出 token） |
| Terminal-Bench 2.1 | 少 24%（且成功率更高） |

没有固定倍数，总成本取决于任务和底座模型需要多少轮「执行-恢复」。最有信息量的对照在 Table 4（WeaveBench Games 的 17 个任务）：Qwen 的消耗从 10.7M 涨到 34.3M，Opus 的消耗反而从 16.5M 降到 11.1M。**强模型用更少的审计-重规划轮次就能满足契约，弱模型要靠反复执行和恢复来补。**

**要打折扣的地方**：

- **WeaveBench 主表的对照条件不完全一致。** 作者标注他们的运行在虚拟机里用 root 权限，官方结果用普通用户账号，官方数字「仅作参考点」。真正干净的对照只有 Qwen 3.7-Plus 那两行（51.8 → 80.7）；「接近 Opus 4.7 官方最好成绩 41.2% 的两倍」这个说法跨越了权限差异。
- **收益高度依赖任务。** WeaveBench 的 Design（+60.0 点）和 Spatial/3D（+50.0 点）提升最大，已经到 83.3% 的 Desktop 只涨 5.6 点；Terminal-Bench 里若干短分析类任务出现回退。论文自己说：「独立审计能检测错误结果并启动恢复，但它无法提供模型本来不具备的能力」。瓶颈是视觉感知、数学、编码、算法设计这类单步能力时，帮助有限。
- **收益主要来自抬高失败下限**：Qwen 基线 ≤0.04 的六个任务全部恢复到 0.30–0.92。
- **审计员和执行者用的是同一个底座模型**，模型系统性出错时审计员可能跟着错，论文没检验这一点。

**对我们有什么用**：

- 「**审计报告是唯一的跨轮记忆**」是最值得借鉴的设计。多数 agent 记忆方案讨论「压缩什么、检索什么」，这篇的答案是只让经过独立核实的事实跨轮保留，把上下文管理变成了证据准入问题。摘要保真的是文本，审计保真的是环境状态。
- 「agent 能力是模型 + harness 这个系统的属性」有了硬数字：Qwen + LongHorizon-Harness 的 0.733 超过了 Opus + 原生 Claude Code 的 0.680，换 harness 的收益跨过了一个模型代差。但论文也说 harness 不给模型增加新能力，所以不是「harness 比模型重要」，而是两者在不同层面都起放大作用。
- 强模型用 harness 反而省 token，意味着 harness 的经济性可能随模型变强而改善，和「模型变强就该删掉 harness」的直觉相反；不过这只有 17 个任务的单一对照。

---

## 精读 2：自蒸馏里「学生装作知道答案」的根因（DAPD: Dual-Anchored Policy Distillation，105▲）

- **论文:** [DAPD: Dual-Anchored Policy Distillation](https://arxiv.org/abs/2608.01735)（arXiv:2608.01735）
- **代码:** https://github.com/uanu2002/DAPD

**一句话**：DAPD 用「多加一个和老师信息对称、又能训练的中间分布」的方法，解决 on-policy 自蒸馏里学生学会「像看过答案一样作答」的问题；结果是幻觉式错误断言大幅减少，且收益在 8B–32B 模型上依然稳定，而原方法在这些规模上几乎没有收益。

**它要解决什么问题**：OPSD（on-policy self-distillation，在线自蒸馏）的常规做法是：让当前模型自己生成回答，然后在每一步用「同一个模型、但额外看到参考答案 y*」的版本当老师，让学生向它靠拢。

- **None**（学生）：`p_θ(·|x, y_<t)`，没有参考答案，和推理时的条件一致。
- **Cross**（老师）：`p_θ(·|x, y_<t, y*)`，看到参考答案，不回传梯度。

$$\mathcal{L}_{\mathrm{OPSD}}=\mathbb{E}\Big[\tfrac{1}{|y|}\sum_t \mathrm{D}\big(\mathrm{sg}[p_{\mathrm{Cross}}]\,\|\,p_{\mathrm{None}}\big)\Big]$$

问题在于学生推理时看不到 y*，却学到了依赖 y* 的行为，表现得好像答案还在眼前：直接断言一个没有依据的答案，或者像知道结果一样往下推导。作者称之为 **privilege illusion（特权幻觉）**。

他们用一个行为探针量化它：把「断言一个无依据的答案并围绕它构造推导」记为 wrong claim。在 5 个规模的 Qwen3 上，OPSD 训练过程中 **wrong claims 从每万次生成 13.0 次升到 37.0 次**，同时平均 Avg@12 从 59.56 掉到 53.24，即越训越差。

![图 4：训练动态（论文 Fig 2）：(a) wrong claims，(b) Avg@12，对比 OPSD / Privileged Anchor / DAPD](2026-08-07-hf-daily-papers-aug04-07/dapd-dynamics.png)
*这张图看什么：左边是错误断言次数随训练步数的变化，OPSD 一路上升，DAPD 压得很低；右边是准确率，OPSD 后期下滑，DAPD 保持。*

**诊断：一个很干净的对照实验。** 老师完全不变，只把学生从 None 换成 **Self**：`p_θ(·|x, y_<t, y)`，即学生也能看到一个完整回答（它自己正在预测的那个）。这样老师和学生都各自看到一份完整回答，信息对称了。

结果：后期 wrong claims 减少 45%，平均 Avg@12 提升 6.22 点。所以**根因是信息不对称本身，而不只是老师质量**。原 OPSD 目标把「学生能复现的指导」和「依赖特权信息的行为」混在一次更新里，作者称之为 Entangled Distillation。这也解释了为什么已有的两类补救（直接用特权监督、过滤或重加权特权信号）效果有限：它们改的是老师信号，没有让双方的信息可得性对齐。

**怎么做的**：把 Self 当作「可训练的桥」。三个分布共享前缀，只在能看到哪份完整回答上不同（s ∈ {y, y*}，s̄ 为另一个）：

| 分布 | 定义 | 性质 |
|---|---|---|
| None | `p_θ(·|x, s_<t)` | 与推理时条件一致 |
| Cross | `p_θ(·|x, s_<t, s̄)` | 看到另一份回答，有特权 |
| Self | `p_θ(·|x, s_<t, s)` | 看到自己正在预测的那份回答 |

Self 的好处：比 Cross 多了「可训练」（共享参数），比 None 多了「和 Cross 信息匹配」，正好填上无特权学生与有特权老师之间的空位。三个目标：

$$\mathcal{L}_{\mathrm{ent}}^{s}=\mathbb{E}\big[\mathrm{D}(\mathrm{sg}[p_{\mathrm{Cross}}^{s}]\|p_{\mathrm{None}}^{s})\big] \quad\text{（原 OPSD 项）}$$
$$\mathcal{L}_{\mathrm{infer}}^{s}=\mathbb{E}\big[\mathrm{D}(\mathrm{sg}[p_{\mathrm{None}}^{s}]\|p_{\mathrm{Self}}^{s})\big] \quad\text{（Inference Anchor）}$$
$$\mathcal{L}_{\mathrm{priv}}^{s}=\mathbb{E}\big[\mathrm{D}(\mathrm{sg}[p_{\mathrm{Cross}}^{s}]\|p_{\mathrm{Self}}^{s})\big] \quad\text{（Privileged Anchor）}$$

![图 5：DAPD 总览（论文 Fig 3）：左 Dual-Source Anchoring 的两个引导方向；右 Dual-Path Anchoring 用 Self 作可训练桥，unconditioned path 把 Entangled Distillation 与 Inference Anchor 配对，privileged path 用 Privileged Anchor 对齐](2026-08-07-hf-daily-papers-aug04-07/dapd-overview.png)
*这张图看什么：右半边是核心，Self 位于中间，一条路径把原 OPSD 项和 Inference Anchor 配对，另一条路径用 Privileged Anchor 直接对齐；左半边表示「参考答案引导」和「自己 rollout 引导」两个方向都用。*

1. **Dual-Path Anchoring（双路径锚定）**：unconditioned 路径用 `L_infer^s̄ + L_ent^s`。由于 `p_Self^{y*}` 与 `p_Cross^y` 共享参数、分布相近（都近似 `p_θ(·|x, y*)`），它们充当代理桥，联合更新隐式地把 `p_None^y` 对齐到 `p_None^{y*}`（附录有在显式假设下的证明）。privileged 路径直接用 `L_priv^s`。
2. **Dual-Source Anchoring（双来源锚定）**：两个方向都用，

$$\mathcal{L}_{\textsc{DAPD}}=\lambda\,\mathcal{L}_{\mathrm{DPA}}^{y\rightarrow y^{*}}+(1-\lambda)\,\mathcal{L}_{\mathrm{DPA}}^{y^{*}\rightarrow y}$$

理由是：参考答案可靠，但可能超出当前模型能达到的范围；学生自己的 rollout 可达，但不一定对。两者互补。

**结果**：

![图 6：跨任务与跨规模的提升（论文 Fig 1）](2026-08-07-hf-daily-papers-aug04-07/dapd-gains.png)
*这张图看什么：下半部分最关键。灰线 OPSD 相对基座的提升从 1.7B 起一路下降，到 8B 以上贴近 0；绿线 DAPD 在每个规模上都保持在灰线之上。*

Qwen3-4B 六个基准（AIME24/25、HMMT25、LCB v5、BFCL v3、IFBench）平均：

| 方法 | 六任务平均 | DAPD 领先 |
|---|---:|---:|
| **DAPD** | **57.34** | — |
| OPSD | 55.34 | +2.00 |
| Purified OPSD | — | +1.09 |
| DOPD | — | +3.85 |

跨规模（AIME24/25 + HMMT25 的 Avg@12，相对各自基座）才是关键结果：

| 规模 | OPSD 增益 | DAPD 增益 |
|---|---:|---:|
| 1.7B | +5.19 | — |
| 4B | +1.39 | +2.69 |
| 8B–32B | **至多 +0.28** | **+2.41 / +2.13 / +3.06**（8B/14B/32B） |

**OPSD 的收益随规模基本消失，DAPD 保持稳定。** 论文的解释：模型变大后，自己的 rollout 里有更多有用推理和自我纠正，但 OPSD 的老师可以借参考答案跳过这些步骤，特权幻觉的代价变大，正好抵消了更好 rollout 带来的好处。

其他结果：

- 分布外（用推理数据训，在编码/指令遵循上测）：DAPD 平均最好 49.64，LCB v5 上 +4.82。
- 250–300 步区间，DAPD 比 OPSD 后期 wrong claims 少 73%。
- 消融：两条路径都需要（unconditioned 加 Inference Anchor 优于单独 Entangled，再加 Privileged Anchor 到 63.89 / 65.09）；双来源优于单来源（65.28）。
- 最优参考权重 λ 从 1.7B 的 0.5 降到 4B/8B/14B 的 0.2：**小模型更需要可靠参考，大模型可以更相信自己的 rollout。**
- **不用参考答案的变体**：用两个独立 rollout 代替参考答案，在 1.7B/4B/8B 上仍比 OPSD 高 +0.46/+2.41/+2.41；再加正确性验证器又多 +0.65/+1.11/+0.18。说明这套方法不依赖精心准备的参考数据。

**要打折扣的地方**：

- 全部实验用 **LoRA**，没验证全参微调下结论是否一样。
- 散度固定为 component-clipped 全词表 forward KL，没试其他选择。
- λ 和两个 anchor 的权重**按规模调过**（表 3c/3d），实际用要搜参；相比 OPSD 只需一个损失，这是额外成本，论文没量化。
- 规模趋势只在 Qwen3 一族上看到，是否普遍未知。

**对我们有什么用**：

- 方法论值得学：「老师不变，只把学生换成信息对称的版本，看幻觉是否消失」，一个改动就把「老师不够好」和「信息不对称」两种解释分开了。
- 读其他 OPD 论文时，默认追问「在多大的模型上验证过」。本期 16 篇 OPD 论文里只有这一篇报告了跨 5 个规模的趋势；如果 OPSD 在 8B 以上只剩 +0.28，很多只在小模型上验证的变体可能在测一个会随规模消失的效应。
- 任何「用看到更多信息的老师监督学生」的流程，都该先问一句：老师看到的东西，学生推理时看得到吗？

---

## 其余论文

### 长程 agent 与 harness：问题从「跑多久」变成「状态谁来管」

- [OneDayAgent](https://huggingface.co/papers/2608.05013)（28▲）：直接以「一天」为时间尺度设计 harness，和 LongHorizon-Harness 是同题的另一种方案。
- [MerchantBench](https://huggingface.co/papers/2607.28956)（92▲）：电商卖家场景的长期一致性基准。它要求一个持久环境：动作会约束未来的选择，反馈延迟不一，前后不一致会产生可量化的累积后果。等于把「长程」从按时长定义改成按因果定义。
- [Recursive Synthesis for Long-Horizon Terminal Tasks](https://huggingface.co/papers/2608.05466)（13▲）、[CalibForge](https://huggingface.co/papers/2608.06352)（3▲，用对抗式求解器校准来扩充可学习的终端任务）：长程任务的数据合成。
- [Toward Skill-Native LLMs: Skill Entropy](https://huggingface.co/papers/2608.05139)（21▲）：提出 skill entropy，既当基准又当训练信号。
- [HarnessOpt-Bench](https://huggingface.co/papers/2608.06301)（16▲）：评测 LLM 优化 harness 的能力，harness 从人写的脚手架变成了模型要优化的对象。
- [Model or Harness? An Interaction-Centric Taxonomy for Localizing Agent Failures](https://huggingface.co/papers/2607.28802)（9▲）：给「是模型的问题还是 harness 的问题」做了一套分类法。
- [ScrambleToolBench](https://huggingface.co/papers/2608.02358)（10▲）：发现就在标题里，即使 agent 自己的地图已经指向下一步，它仍然穷举式搜索。
- [FinanceHarness](https://huggingface.co/papers/2607.27853)（5▲）、[RecHarness](https://huggingface.co/papers/2607.29241)（10▲，用 bandit 路由的自进化推荐 harness）：harness 概念扩散到垂直领域。
- [Are the Financial Reasoning from LLMs Credible?](https://huggingface.co/papers/2607.28661)（11▲）：在长期财报状态下实测 LLM 金融推理的可信度，和金融方向相关。

### On-policy distillation：一周 16 篇

- [Weak-to-Strong OPD](https://huggingface.co/papers/2607.26246)（54▲）：打破「老师不能比学生弱」的前提，回答前沿模型找不到更大老师时怎么办。
- 按维度扩展的变体：[SAF-OPD](https://huggingface.co/papers/2607.29209)（34▲，稳定优势融合）、[Any-OPD](https://huggingface.co/papers/2608.03316)（24▲，flow-matching 的异构 OPD）、[Poly-OPD](https://huggingface.co/papers/2608.04349)（8▲，异构多老师、按能力选择）、[OPD-V](https://huggingface.co/papers/2608.05131)（8▲，视觉 OPD 的模态平衡）、[On-Policy Delta Distillation](https://huggingface.co/papers/2608.05802)（16▲，多语言数学）。
- 和 agent 结合（本期最活跃的交叉方向）：[AgentOPSD](https://huggingface.co/papers/2608.05987)（24▲，agentic RL 的递归自蒸馏）、[PCSD](https://huggingface.co/papers/2608.01837)（37▲，持续一致性自蒸馏）、[TurnSight](https://huggingface.co/papers/2608.04007)（17▲，按轮次的事后自蒸馏，用于工具集成推理）。
- [VAD](https://huggingface.co/papers/2607.28590)（45▲）：多模态 OPD 里的视觉证据归因。
- [When Teachers Mislead: Spurious-Signal-Aware OPD](https://huggingface.co/papers/2608.03632)（19▲）：老师把伪相关信号传给学生，和 DAPD 是同一问题的不同切法，值得并读。
- [Distill Where You Fail](https://huggingface.co/papers/2608.00782)（13▲）：从自适应采样里回收「全错组」的学习信号。
- [Enhancing Rubric-based RL via Self-Distillation](https://huggingface.co/papers/2607.18082)（25▲）、[SKILL-KD](https://huggingface.co/papers/2607.28048)（9▲，对比式技能蒸馏）。

### 世界模型：从「物理会怎样」到「别人在想什么」

- [Mental World Modeling](https://huggingface.co/papers/2607.27201)（102▲）：本期概念性最强的一篇。现有世界模型只回答物理问题，但人的行为由隐藏的心理状态（信念、欲望、意图、情绪、社会许可）驱动。原文：「追踪了物理场景却没追踪每个 agent 知道和相信什么的模型，会在看起来正确的场景里预测出错误的动作」。作者主张把心理变量做成世界模型的核心组件；但这些变量没有可观测的真值，怎么获得监督信号仍是开放问题。
- [WorldExam](https://huggingface.co/papers/2608.02603)（34▲）：基准从「外观」推进到「内在反应性」，与上一篇同方向。
- [Quo Vadis, World Modeling?](https://huggingface.co/papers/2608.02713)（31▲）：立场/综述文。
- [MiniWorld](https://huggingface.co/papers/2608.01127)（14▲，从零训练视频世界模型的低门槛方案）、[HelloWorld](https://huggingface.co/papers/2608.05070)（14▲，视频世界模型里的社交互动角色）、[ODEWorld](https://huggingface.co/papers/2607.27924)（14▲，按物理时间连续预测的架构）、[WorldCycle](https://huggingface.co/papers/2608.04964)（8▲，长视频世界模型的自验证 RL）。
- 具身方向：[N₀-TWAM](https://huggingface.co/papers/2607.23783)（36▲，触觉原生）、[WCM](https://huggingface.co/papers/2607.29613)（27▲，给 VLA 强化学习用的世界评论家模型）、[ST-WAM](https://huggingface.co/papers/2607.28993)、[SG-WAM](https://huggingface.co/papers/2608.01397)。

### 技能、自我改进与它的安全问题

- [Skill-α](https://huggingface.co/papers/2608.01678)（58▲）：用 RL 训练技能生成。难点讲得清楚：技能没有天然的监督信号，相关性、正确性都不适用，价值只能看它是否改善下游 agent 的行为。
- [SKT](https://huggingface.co/papers/2608.02287)（30▲，用经过验证的合成数据大规模训练技能使用）、[ContinualSkillBench](https://huggingface.co/papers/2608.03874)（11▲，问「LLM agent 真能进化自己的能力吗」）。
- [PAST-Bench](https://huggingface.co/papers/2608.04003)（28▲）：个人 agent 递归自我改进的基础能力基准。
- [GDPevo](https://huggingface.co/papers/2608.03764)（21▲，在真实业务任务上评估自进化）、[AgentStream](https://huggingface.co/papers/2608.00155)（12▲，流式任务下的自进化）、[Self-Evolving Coding Agents](https://huggingface.co/papers/2608.03392)（3▲）。
- [SkillJack: Persistent Skill Backdoors in Self-Evolving Agents](https://huggingface.co/papers/2608.03509)（20▲）：在自进化 agent 的技能库里植入持久后门。和 Redwood 的低样本后门研究（见 [[2026-08-04-blog-subliminal-backdoor]]）是同一类威胁的两条通路：一条走训练数据，一条走技能库。

### 信用分配：从整条轨迹一个分，到每一步各有分

- [ABSeeker](https://huggingface.co/papers/2608.05102)（55▲）：答案回溯信用分配（ABC），把稀疏的整条轨迹结果转成每一步的密集信号，针对「SFT 和 RL 都把轨迹里每一步同等对待」的问题。
- [GradCuit](https://huggingface.co/papers/2608.02585)（24▲，测试时隐空间推理中的信用分配梯度流）、[Not All Tokens Deserve Equal Credit](https://huggingface.co/papers/2607.27888)（8▲，按反事实敏感度重新分配功劳）、[Know When to Stop](https://huggingface.co/papers/2607.00482)（6▲，分段信用分配减少过度思考）。

### 其他值得一提

- [Deferred Exposure of Future Trajectories](https://huggingface.co/papers/2608.01755)（139▲）：我认为本期最被低估的方法论发现。现有自动驾驶 CoT 标注流程把真实的未来轨迹提前给老师模型看，导致「轨迹锚定偏差」：老师在为已知结果编理由，而不是根据场景证据推断决策，产出的推理链因果性更差、幻觉更多。
- [The Personalization Mirage](https://huggingface.co/papers/2608.04570)（37▲）：LLM 会编造用户画像，而且让它自我监控反而会误导。
- [AURORA-LM](https://huggingface.co/papers/2608.02602)（74▲）：不为迁就生成模型去简化表示，而是保留高容量、可解码的文本隐向量，让扩散模型直接学它的分布。
- 扩散语言模型继续放大：[LLaDA MoE v2](https://huggingface.co/papers/2608.03457)（28▲）、[DiffusionGemma Technical Report](https://huggingface.co/papers/2608.00146)（33▲）。
- 记忆：[GROVE](https://huggingface.co/papers/2608.02392)（14▲，流式视频经验的时间分层记忆）、[FocusMem](https://huggingface.co/papers/2608.04530)（10▲，把 GUI 隐空间记忆拆成内容/读出/信任三部分）、[Zero-Mem](https://huggingface.co/papers/2607.29377)（9▲，不占 token 的记忆操作）、[MemSFT](https://huggingface.co/papers/2607.25614)（23▲，用外部参数化记忆缓解对齐税）、[When Memory Lies](https://huggingface.co/papers/2608.04574)（12▲，实测 VLM agent 的空间记忆会过时）。
- 安全：[Agent Against Agent](https://huggingface.co/papers/2608.05108)（5▲，自动化 prompt injection 红队）、[Safeguards Based on Copyable Context Cannot Provide Reliable Safety](https://huggingface.co/papers/2607.27951)（6▲）、[What AI Red-Team Evaluations Can and Cannot Prove](https://huggingface.co/papers/2607.21735)（1▲）、[When Agents Learn to Be You](https://huggingface.co/papers/2608.03700)（8▲，隐私泄露与冒充风险）。

## 本期观察

**老师看了不该看的东西，是本期最强的跨论文共同点。** DAPD 里老师看到参考答案，学生学会断言无依据的答案（错误断言从每万次 13 次升到 37 次）；When Teachers Mislead 里老师把伪信号传给学生；Deferred Exposure 里标注用的老师模型提前看到真实未来轨迹，为已知结果编理由。三个不相干的领域，同一种失效。解法方向也一致：不是去过滤老师的信号，而是让老师和学生能看到的信息对齐。可迁移的检查问题是：老师看到的东西，学生推理时看得到吗？

**on-policy distillation 正在变成一个子领域，但规模证据很薄。** 一周 16 篇，变体已经按异构、多老师、视觉、多语言、agentic、弱到强排开。但只有 DAPD 报告了跨 5 个规模的趋势，结论是 OPSD 本身在 8B 以上几乎没有收益（≤+0.28）。一个快速长出变体的方法族，基线效应可能对规模很敏感。

**长程 agent 的研究对象变成了 harness 本身。** LongHorizon-Harness 把「是否完成」的判定从执行者手里拿走；MerchantBench 用因果关系定义「长程」；Model or Harness? 给失败归因做了分类；HarnessOpt-Bench 评测模型优化 harness 的能力。harness 已经从人写的脚手架变成可评测、可优化、可归因的研究对象。

**自我改进的每条回路都可能被污染。** SkillJack（技能库后门）、Redwood 的低样本训练数据后门、When Memory Lies（记忆会过时），分别指出技能、训练数据、记忆这三条自我改进赖以运转的回路可以被投毒或会自己腐坏。PAST-Bench、GDPevo、AgentStream 测的是「能不能进化」，SkillJack 测的是「能不能被投毒」，两类评测目前是分开的，一个合格的自进化 agent 应当两项都过。

## 还没回答的问题

- **OPSD 的规模衰减是普遍的吗？** 是 Qwen3 的特性、OpenThoughts 数据的特性，还是 OPSD 本身的性质？本期另外 15 篇 OPD 论文都回答不了。
- **审计员自己会出错吗？** LongHorizon-Harness 把审计员当可信裁判（只读 + 完整性监控），但它和执行者用同一个底座模型。模型在某方面系统性偏差时，审计员会不会「独立地」犯同一个错？34 任务子集实验换了模型，但没有单独换审计员的模型。
- **「延迟暴露」能否成为通用的老师构造原则？** 比如「老师的条件信息必须是学生推理时能重建的」，并配一个可检查的判据。
- **心理变量如何获得监督信号？** 信念、意图、社会许可没有可观测的真值。
- **harness 的成本优势会随模型变强而持续吗？** 目前只有 17 个任务的单一对照。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2608.01964](https://arxiv.org/abs/2608.01964) | LongHorizon-Harness: Advancing Long-Horizon Agents for Real-World Tasks |
| [2608.01735](https://arxiv.org/abs/2608.01735) | DAPD: Dual-Anchored Policy Distillation |

正文其余论文链接均为对应的 Hugging Face 论文页。

<details><summary>运行记录（抓取与核验）</summary>

#### 窗口与体量

- **覆盖窗口:** 2026-08-03 → 2026-08-07（承接 [[2026-08-03-hf-daily-papers-aug01-03]]）
- **体量:** 窗口内 149 篇唯一 / 对照最近 8 份 digest 的累计 165 个 arXiv id 去重后新增 141 篇；本文精选 Top 25 + 2 篇 deep dive
- **数据获取:** HF API `daily_papers?date=YYYY-MM-DD&limit=100&sort=publishedAt`，逐日抓取（08-03: 27 / 08-04: 40 / 08-05: 38 / 08-06: 34 / 08-07: 10）

#### 主题聚类计数（原文 Context 节）

| 聚类 | 命中篇数 | 占新增的比例 |
|---|:---:|:---:|
| long-horizon / harness | 18 | 12.8% |
| on-policy distillation (OPD/OPSD) / 自蒸馏 | 16 | 11.3% |
| 世界模型 | 9 | 6.4% |
| skill（技能生成/使用/评测） | 8 | 5.7% |
| RSI / 自进化 | 7 | 5.0% |
| 信用分配 | 5 | 3.5% |

两个聚类合计 34 篇，约为新增的四分之一。OPD 一族本周出现的命名：`DAPD`、`SAF-OPD`、`Any-OPD`、`Poly-OPD`、`OPD-V`、`AgentOPSD`、`PCSD`、`W2S-OPD`、`On-Policy Delta Distillation`、`TurnSight`（hindsight 自蒸馏）、`When Teachers Mislead`（spurious-signal-aware OPD）。原笔记判断：on-policy distillation 在一周之内从「一种后训练技巧」变成「一个有命名规范的子领域」。

#### 来源与引用核验

- Deep dive 全文来源：`huggingface.co/papers/2608.01964.md`（83008 字节）、`huggingface.co/papers/2608.01735.md`（80431 字节），均经完整精读；6 张配图取自 `arxiv.org/html/{id}v1/`（原始 PNG，超尺寸的两张缩放至 1600px）。
- 所有数字（PassRate 51.8→80.7、OSWorld 2.8→8.3、token 2.3×/3.6×/−24%、wrong claims 13→37、OPSD 8B+ ≤+0.28 等）均引自两篇论文正文；不利于论文的结果亦如实列出。
- 本份无 `~/fetch-cache/hfNN` 快照记录，未跑 hf_digest_verify。

#### 与本仓库其他笔记的关联（原笔记评述）

- OneDayAgent 与 LongHorizon-Harness 同期把 harness 当一等研究对象，与 [[2026-07-31-blog-harness-shelf-life]] 记的「harness 工程成显学」（Boris Cherny「harness 保质期只有半年」）形成论文侧印证。
- PAST-Bench 承接 [[2026-08-03-hf-daily-papers-aug01-03]] 里 Frontis-MA1 的 RSI 线。
- 信用分配与 [[2026-07-31-hf-daily-papers-jul30-31]] 的 CoRT（反事实重放做 token 级信用）连成一条线：从标量奖励走向结构化、从轨迹级走向步骤/token 级。记忆方向延续上期「记忆原生化」主线。
- LongHorizon-Harness 与 [[2026-08-04-blog-openai-gpt-live]] 是同一种架构直觉：后者「the voice must flow」把重活挪出实时路径，前者「the state must be verified」把状态挪出执行路径。[[2026-07-20-blog-inkling-moe]] 那条线关心模型本身，这篇站在互补面。
- 两篇 deep dive 都在做信息隔离：LongHorizon-Harness 不让执行者的未核实声明进入状态，DAPD 不让老师的特权依赖行为进入学生，「谁能看到什么」成为一等设计变量。

</details>
