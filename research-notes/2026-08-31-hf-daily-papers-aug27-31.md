# HF 每日论文 · 8 月 27–31 日：换模型接手时，丢掉推理、保住状态

> 本份覆盖 08-27（含回填）、08-28、08-31 新进 Hugging Face Daily Papers 的论文（08-29/30 周末无新论文）。窗口新增 58 篇，总览表列 Top 25，另把 13▲ 的 The Handoff Tax 提进来做精读。

## 今天看什么

- **编码 agent 中途换模型，「接着前一个模型的对话继续干」常常是最差的做法。** [The Handoff Tax](https://huggingface.co/papers/2608.24358)（AWS）发现：便宜模型卡住后换强模型（升档），只把前一个模型的推理丢掉、保留它改过的文件，GPT 这一对的质量恢复率就从 36% 跳到 84%。反方向（强换弱，降档）则必须保留推理。**最值得读。**
- **harness 不该提前调好，而该按每个任务现场生成。** [JIT-Agent](https://huggingface.co/papers/2608.25593)（110▲）训练模型为每个任务即时合成 harness（提示词、工具、记忆、规划这层外壳）。24 组跨模型对比全部优于 ReAct，平均高 7.6 分，而且在 6 个受控设定里全都更省钱。
- **本份票数最高的是「用 agent 开发游戏来造世界模型训练数据」。** [Agentic Game Development](https://huggingface.co/papers/2608.25518)（182▲），关键词是「可验证」：游戏规则本身就能判对错。
- **on-policy 蒸馏继续扩张。** 出现「无教师」的流匹配版本 [Self-OPD](https://huggingface.co/papers/2608.26872)，以及两篇多教师蒸馏。

## 论文总览（Top 25，按票数）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---:|
| 1 | [Agentic Game Development](https://huggingface.co/papers/2608.25518) | 用 agent 开发游戏，产出可验证轨迹来训练世界模型 | 182 |
| 2 | [VGI-Bench](https://huggingface.co/papers/2608.19583) | 探测视频生成模型里的视觉智能 | 174 |
| 3 | [VoiceMem](https://huggingface.co/papers/2608.26005) | 实时语音交互的流式「双脑」记忆 | 169 |
| 4 | [FrontierChallenge](https://huggingface.co/papers/2608.24979) | 评测科学工作流能否完整做完 | 142 |
| 5 | [WarpSAC](https://huggingface.co/papers/2608.24479) | 重新平衡探索与利用，做可扩展 off-policy RL | 138 |
| 6 | [PAWBench](https://huggingface.co/papers/2608.27345) | 世界模型的预测分布是否与真实概率对齐 | 136 |
| 7 | [JIT-Agent](https://huggingface.co/papers/2608.25593) | 为每个任务即时合成 harness | 110 |
| 8 | [UrbanGround](https://huggingface.co/papers/2608.27456) | 真实尺度城市里的空间行动能力 | 104 |
| 9 | [TTPO](https://huggingface.co/papers/2608.27448) | 测试时做策略优化 | 73 |
| 10 | [Self-OPD](https://huggingface.co/papers/2608.26872) | 流匹配模型的无教师 on-policy 蒸馏 | 71 |
| 11 | [什么是好的 agentic 数据](https://huggingface.co/papers/2608.27260) | 用 ACE 视角看 agent 训练数据的质量 | 63 |
| 12 | [TaoLive 数字人](https://huggingface.co/papers/2608.15763) | 训练 agent 与它的 harness 一起演化（淘宝直播） | 46 |
| 13 | [GameWAM](https://huggingface.co/papers/2608.26200) | 电子游戏的世界-动作模型 | 44 |
| 14 | [PILOT in the Loop](https://huggingface.co/papers/2608.26530) | 长程 agent 边跑边自我改进 | 30 |
| 15 | [Agent-G²](https://huggingface.co/papers/2608.23318) | 用高斯引导做 agentic RL | 26 |
| 16 | [D³-MOPD](https://huggingface.co/papers/2608.24987) | 多教师蒸馏的动态域调度 | 25 |
| 17 | [无 CoT 下 RL 与 SFT](https://huggingface.co/papers/2608.23256) | 下一块推理的 RL 真的比 SFT 好吗 | 21 |
| 18 | [Open-MOPD](https://huggingface.co/papers/2608.19098) | 诊断并修复多教师蒸馏的能力不平衡 | 20 |
| 19 | [长程音视频生成](https://huggingface.co/papers/2608.23383) | 面向持久故事与交互世界的音视频生成 | 19 |
| 20 | [WikiSkill](https://huggingface.co/papers/2608.27454) | 把 agent 经验编译成持久知识 | 19 |
| 21 | [Zero-WAM](https://huggingface.co/papers/2608.26103) | 从人类视频做上下文内世界-动作建模 | 19 |
| 22 | [StreamPI](https://huggingface.co/papers/2608.26067) | VLA 模型的流式多模态时序建模 | 18 |
| 23 | [Video-IFBench](https://huggingface.co/papers/2608.25529) | 视频理解场景下的指令遵循评测 | 16 |
| 24 | [演化策略做推理](https://huggingface.co/papers/2608.27351) | 演化策略比 GRPO 推理覆盖更宽 | 16 |
| 25 | [V-Rubrics](https://huggingface.co/papers/2608.25580) | 用 rubric 奖励做 RL，提升视觉忠实性 | 15 |

## 精读 1：中途换模型的代价（The Handoff Tax: Continuing Non-Native Trajectories in LLM Agents，AWS Agentic AI，13▲）

**一句话**：作者在 SWE-bench Verified 上系统测了「编码 agent 中途换模型」。结论是：升档时把前一个模型的推理丢掉、只留它改过的文件效果最好；降档时则必须保留强模型的推理。

**它要解决什么问题**：编码 agent 一个任务会调用模型几十到几百次，换模型于是成了经济决策。便宜模型（LC）卡住时可以**升档**到强模型（HC），强模型做完难的部分后可以**降档**回便宜模型省钱。Kiro、Codex、Claude Code 都已有 `/model` 命令，但几乎没人研究过它的成本和质量后果。难点在于，接手的模型要**续写别人的轨迹**，里面可能有它自己不会写的推理、不会犯的错。强模型可能被弱模型的错误方向带偏；弱模型可能借强模型的铺垫顺势完成，也可能在超出能力的地方崩掉。

**怎么做的**：沿三个维度做受控实验。

1. **方向**：LC→HC（升档）和 HC→LC（降档）。
2. **时机**：按任务难度校准，在不同进度点切换。
3. **交接方式**：完整轨迹（Raw）、压缩后交接（Compact）、删掉轨迹（Traj-drop）。三种都保留代码仓库的当前状态。

模型对是 Claude Haiku 4.5 / Opus 4.7 和 GPT-5.6 Luna / Sol。两个核心指标：QRec（质量恢复率，弱强两模型之间的质量差被找回了多少）和 CSRet（成本节省保留率，便宜模型的成本优势保住了多少）。

![The Handoff Tax：升档与降档两个方向，以及接手方继承了什么](2026-08-31-hf-daily-papers-aug27-31/handoff-teaser.png)
*这张图看什么：左右两个方向的切换，以及接手模型从前任那里继承的内容（对话轨迹、仓库修改），后者是本文要控制的变量。*

**结果**：

| 场景 | Claude | GPT |
|---|---|---|
| 升档，完整轨迹 | 质量恢复 47%，成本 $1.61，比直接用强模型（$0.72）贵一倍多 | 质量恢复 36% |
| 升档，删掉轨迹只留文件 | 质量恢复 64% | 质量恢复 84% |
| 降档，完整轨迹 | 质量恢复 50%，保住 80% 成本优势 | 质量恢复 79% |
| 降档，删掉轨迹 | 质量恢复 28%，最差也最贵 | 质量恢复 53% |
| 需求逐轮披露的任务（LiC），升档 | 质量恢复 86% | — |

三件事值得记：

- **对 Claude 这一对，卡住后直接接手不如作废重来。** 作者设了对照组：为弱模型的工作付了钱，但丢掉它的对话和改动，让强模型从头开始（$0.90 或 $1.12）。原文说，完整轨迹升档被「从头重启」严格支配，重启更便宜、解出更多。
- **偏好的交接方式随方向反转。** 升档时，弱模型的推理是噪声，删掉更好；降档时，强模型的推理是脚手架，必须留着。删掉轨迹在升档时质量最好，但成本上仍比直接用强模型贵（CSRet 为 −30% / −8%）。
- **任务信息的到达方式会改写结论。** 在 SWE-bench 里升档差、降档好；在需求逐轮披露的 LiC 任务上（535 例），升档 QRec 达到 86%，次序整个反过来。

原文结论：模型交接应被当作独立的推理问题，不只是路由的延伸。路由决定**哪个模型**接下来行动，交接方式决定它**继承什么**。

**要打折扣的地方**：

- 只有两个模型对，主实验只有一个基准（作者在局限部分写明）。
- 切换点是固定的，目的是把「交接后果」和「触发策略」分开；更好的触发策略可能改变结论。
- 笔记作者没读实验框架细节和附录，QRec / CSRet 的确切定义是从上下文推断的。
- 只测了单次交接；作者自己指出真实使用中会有多次交接。

**对我们有什么用**：直接相关。做模型路由或升降档时，「交接时带什么」应和「换哪个模型」一起设计。报告路由收益时，如果不写交接方式，数字没法比较：同一次切换，质量恢复率可以从 36% 到 84%。

## 精读 2：按任务即时生成 harness（JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution，LV-NUS Lab，110▲）

**一句话**：JIT-Agent 训练模型在固定的四模块框架内，为每个任务现场生成、修复和演化 harness。跨模型测试 24/24 全部优于 ReAct，平均高 7.6 分，同时在 6 个受控设定里花费都最少。

**它要解决什么问题**：已有方法大多是 AOT（Ahead-of-Time，借编译器术语，「提前编译」）：先在一批经验上把 harness 优化好，指望它对未来任务都适用。原文认为这在部署分布稳定、同质时有效，但合适的 harness 不仅取决于领域，**还取决于具体任务**。不同任务类型适合的 harness 先验如下：

| 任务类型 | 合适的 harness |
|---|---|
| 宽搜索 | 并行搜集证据 |
| 终端操作 | 精简的串行 ReAct 循环 |
| 深度研究 | 对检索到的证据做工作记忆 |
| 从零写代码仓库（NL2Repo） | 用文件系统存补丁、测试、日志、仓库状态 |

这也解释了一个常见现象：一个优化好的 harness，在不同任务上的收益很不均匀。

**怎么做的**：

1. 把 harness 定义为一个固定的四模块协议：记忆管理、规划策略、动作协议、工具与技能编排。
2. 分三个阶段训练模型：为当前任务定制 harness；修复 harness 使执行稳定；从不断扩张的历史 harness 档案里提炼性能信号，自我演化（只有推进档案前沿的 harness 才被保留）。

![JIT-Agent 方法总览：在四模块协议下即时合成 harness](2026-08-31-hf-daily-papers-aug27-31/jit-method.png)
*这张图看什么：模型接到任务后，在四个模块里各选各配，组成这次任务专用的 harness；执行反馈再回到档案里。*

**结果**：

| 项目 | 结果 |
|---|---|
| DeepSeek-V4-Flash 加 JIT 对比 GPT-5.6 | DeepSearchQA 高 9.1 分，OdysseyBench 高 4.3 分 |
| 本来就很强的 GLM-5.2 | 最多提升 20.2 分 |
| 跨模型迁移（24 组模型×基准） | 24 组全部优于 ReAct，平均 +7.6（DeepSeek V4 +10.2，Qwen 3.6 +4.0，Mimo 2.5 +8.6） |
| 与 OpenCode / Claude Code 对比（固定同一底座模型） | 性能相当 |
| 成本 | 6 个受控设定里 token 和 API 费用都最低，比最便宜的固定 harness 每例省 14.9%–54.1%，平均 36% |

成本一项最有说服力。例如 DeepSeek-V4-Flash 在 xBench-DS 上，token 从 527K 降到 212K，每例成本从 $0.075 降到 $0.039，分数从 78.0 升到 82.0。原文说，收益不是靠更长的轨迹，而是更短、更有选择的执行。

![JIT-Agent 的成本-性能 Pareto 前沿（DeepSearchQA 与 AgentIF）](2026-08-31-hf-daily-papers-aug27-31/jit-cost-pareto.png)
*这张图看什么：横轴成本、纵轴分数，JIT-Agent 的点在左上方，即同时更便宜、更好；DeepSearchQA 上相对最强固定 harness NanoBot，成本从 $0.131 降到 $0.066，分数高 4.7。*

另外两点：跨模型那组结果说明，可迁移的是「生成 harness 的能力」，不是某个具体 harness，原文的说法是它迁移的是能力，「而不是在补偿某个特定底座」。测试时持续演化（Streaming JIT）在三个任务流上最终都高于静态版本，作者特别说明收益不是靠更多交互预算换来的。

作者在展望里说，生产系统不必像本文这样整套即时重建，可以保留一个稳定内核，只让模型按需改部分组件；这些合成、修复、演化 harness 的能力，将来会越来越多地被基础模型自己内化。

**要打折扣的地方**：

- 基准用的是子集（DeepSearchQA 100 例，其余 50 例），没看到置信区间或重复次数。「24/24 全胜」这类结论在 50 例上尤其需要区间。
- 与 OpenCode / Claude Code 的比较固定了底座模型，不代表那两个产品在默认配置下的表现。
- 作者即方法提出方，没有第三方复现。
- 笔记作者读了摘要、引言、§6.3–6.6 和展望，方法细节（§3–§5）只看了小节标题。

**对我们有什么用**：如果任务类型杂，与其花力气调一个通用 harness，不如让模型按任务选择配置。它的四模块划分可以直接当作 harness 设计的检查清单。

## 其余论文

### harness 与自我改进（多数只看了标题）

- **[TaoLive 数字人技术报告](https://huggingface.co/papers/2608.15763)**（46▲）：不是冻结模型去改 harness，而是训练模型去用好 harness，并且是淘宝直播的真实产品报告。
- **[PILOT in the Loop](https://huggingface.co/papers/2608.26530)**（30▲）：长程 agent 在任务流中边跑边改，和 JIT-Agent 的测试时演化是同一取向。
- **[WikiSkill](https://huggingface.co/papers/2608.27454)**（19▲）：把 agent 经验编译成持久知识。值得看它有没有「删掉过时经验」的机制，而不只是累积。
- **[CaSKG](https://huggingface.co/papers/2608.25500)**（5▲）：用反事实因果技能图做技能检索。已有研究发现技能池从 5 个扩到 100 个时，执行时选对技能的精度从 29.6% 掉到 3.3%，而召回率仍有 54.3%–73.6%；问题可能不在检索。
- **[ContextPilot](https://huggingface.co/papers/2608.28476)**（3▲）：用细粒度 RL 教 agent 主动管理上下文。按 Handoff Tax 的结论，目标应是「丢对东西」，不只是「压得更小」。
- **[Skill Issue](https://huggingface.co/papers/2608.25832)**（4▲）：技能能否跨语言迁移。
- **[什么是好的 agentic 数据](https://huggingface.co/papers/2608.27260)**（63▲）：讨论 agent 训练数据的质量标准。

### 评测

- **[SWE Refactor Bench](https://huggingface.co/papers/2608.23564)**（14▲）：编码 agent 能否完成整仓库的技术栈迁移。这类任务需要跨大量文件保持一致。
- **[What Does an Evaluation License?](https://huggingface.co/papers/2608.19269)**（3▲）：标题问「一次评测到底能支持什么结论」，并把普查绑定到具体 commit。Inspect 是英国 AISI 的评测框架。仅看了标题。
- [AnTrap](https://huggingface.co/papers/2608.24099)（12▲，安卓 GUI agent 对运行时异常的鲁棒性）、[GUI-Primitives](https://huggingface.co/papers/2608.21832)（9▲，诊断 GUI 定位里的空间推理失败）、[FrontierChallenge](https://huggingface.co/papers/2608.24979)（142▲，科学工作流完成度；值得看它是只判终局还是也判过程）。

### on-policy 蒸馏

[Self-OPD](https://huggingface.co/papers/2608.26872)（71▲）在流匹配模型上做蒸馏，干脆不要外部教师。[D³-MOPD](https://huggingface.co/papers/2608.24987)（25▲）和 [Open-MOPD](https://huggingface.co/papers/2608.19098)（20▲）是多教师方向，后者专门处理不同教师能力不平衡的问题。OPD 现在已扩到扩散、安全、流匹配、多教师四个方向。

### 世界模型（本窗口六篇）

- **[Agentic Game Development](https://huggingface.co/papers/2608.25518)**（182▲，本份最高）：用 agent 开发游戏来产出世界模型训练数据。游戏规则提供了不由生成器控制的判定，数据因此可验证。仅看了标题。
- [PAWBench](https://huggingface.co/papers/2608.27345)（136▲，测的是概率分布而非单点预测）、[GameWAM](https://huggingface.co/papers/2608.26200)（44▲）、[Zero-WAM](https://huggingface.co/papers/2608.26103)（19▲）、[Magpie](https://huggingface.co/papers/2608.27168)（8▲，实时世界渲染器）、[Code as Worlds](https://huggingface.co/papers/2608.27549)（2▲，把世界表示写成可执行代码，便于检验）。

### 其他

- [VoiceMem](https://huggingface.co/papers/2608.26005)（169▲）：实时语音交互的记忆。
- [VGI-Bench](https://huggingface.co/papers/2608.19583)（174▲）、[WarpSAC](https://huggingface.co/papers/2608.24479)（138▲）、[UrbanGround](https://huggingface.co/papers/2608.27456)（104▲）。
- [TTPO](https://huggingface.co/papers/2608.27448)（73▲）：测试时改策略，与 JIT-Agent 测试时改 harness 是两个层次。
- [演化策略做推理](https://huggingface.co/papers/2608.27351)（16▲，推理覆盖比 GRPO 更宽）、[无 CoT 下 RL 与 SFT](https://huggingface.co/papers/2608.23256)（21▲，主动重审 RL 是否真比 SFT 好）、[Agent-G²](https://huggingface.co/papers/2608.23318)（26▲）。
- [长程音视频生成](https://huggingface.co/papers/2608.23383)（19▲）、[StreamPI](https://huggingface.co/papers/2608.26067)（18▲）、[Video-IFBench](https://huggingface.co/papers/2608.25529)（16▲）、[V-Rubrics](https://huggingface.co/papers/2608.25580)（15▲，用人写的 rubric 做 RL 奖励）。
- [CritICL](https://huggingface.co/papers/2608.27455)（9▲）：从小模型的失败模式里做弱到强泛化。它把弱模型的错误当作有用信号，看似与 Handoff Tax 相反；但两者可以同时成立：被分析时有用，被续写时有害。
- [Blind Men and the Elephant](https://huggingface.co/papers/2608.28478)（3▲）：长尾分歧知识下模型的认知短视。

## 本期观察

**harness 出现了两条路线。** 前一份精读的 AutoSaddler 是「离线优化、更新可持久」，JIT-Agent 则明确反对「提前编译一个通用 harness」。PILOT in the Loop 的「边跑边改」也站在 JIT 一侧。JIT-Agent 自己给了 AOT 适用的条件：任务分布稳定且同质。这是一个可检验的预测：同质任务流上 AOT 应追平 JIT，异质任务流上 JIT 领先。目前没人做过这个对照。

**交接时该带什么，两篇论文合起来给了答案。** 上一份的 When "Must" Becomes "Maybe" 说，交接压缩会毁掉「前提、权限」这类约束字段，应当显式保留；本份的 Handoff Tax 说，升档时应丢掉前任的推理轨迹，保留仓库状态。合起来是：**丢掉推理，保住状态和约束**。两篇都否定了两种默认做法：全部带过去，或对所有内容一律压缩。一律压缩会同时犯两个错，压掉了该留的约束，又留下了该丢的推理。

**可迁移的是能力，不是成品。** 已有多篇论文发现，一个具体的 harness 换了模型会掉效果，跨厂商时甚至变差。JIT-Agent 则发现「生成 harness 的能力」跨模型家族都有效（24/24）。两者不矛盾，被迁移的对象不同。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2608.25518](https://arxiv.org/abs/2608.25518) | Agentic Game Development as a Verifiable Trajectory Data Engine for Scaling World Models |
| [2608.19583](https://arxiv.org/abs/2608.19583) | VGI-Bench |
| [2608.26005](https://arxiv.org/abs/2608.26005) | VoiceMem: Streaming Dual-Brain Memory for Real-Time Interaction |
| [2608.24979](https://arxiv.org/abs/2608.24979) | FrontierChallenge: Evaluating Scientific Workflow Completion |
| [2608.24479](https://arxiv.org/abs/2608.24479) | WarpSAC |
| [2608.27345](https://arxiv.org/abs/2608.27345) | PAWBench |
| [2608.25593](https://arxiv.org/abs/2608.25593) | JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution |
| [2608.27456](https://arxiv.org/abs/2608.27456) | UrbanGround |
| [2608.27448](https://arxiv.org/abs/2608.27448) | TTPO: Test-Time Policy Optimization |
| [2608.26872](https://arxiv.org/abs/2608.26872) | Self-OPD: On-Policy Distillation for Flow Matching Models without Teacher |
| [2608.27260](https://arxiv.org/abs/2608.27260) | What Makes Good Agentic Data? An ACE Lens on Data Generation for LLM Agents |
| [2608.15763](https://arxiv.org/abs/2608.15763) | Training Agents to Evolve with Their Harness: TaoLive Digital Avatar Agent Technical Report |
| [2608.26200](https://arxiv.org/abs/2608.26200) | GameWAM |
| [2608.26530](https://arxiv.org/abs/2608.26530) | PILOT in the Loop: Live Self-Improvement for Long-Horizon Agents |
| [2608.23318](https://arxiv.org/abs/2608.23318) | Agent-G² |
| [2608.24987](https://arxiv.org/abs/2608.24987) | D³-MOPD |
| [2608.23256](https://arxiv.org/abs/2608.23256) | Is Next-Chunk Reasoning RL Really Better than SFT? |
| [2608.19098](https://arxiv.org/abs/2608.19098) | Open-MOPD |
| [2608.23383](https://arxiv.org/abs/2608.23383) | Long-Horizon Audio-Visual Generation for Persistent Stories and Interactive Worlds |
| [2608.27454](https://arxiv.org/abs/2608.27454) | WikiSkill: Compiling Agent Experience into Persistent Knowledge for Skill Evolution |
| [2608.26103](https://arxiv.org/abs/2608.26103) | Zero-WAM |
| [2608.26067](https://arxiv.org/abs/2608.26067) | StreamPI |
| [2608.25529](https://arxiv.org/abs/2608.25529) | Video-IFBench |
| [2608.27351](https://arxiv.org/abs/2608.27351) | Understanding Evolution Strategies for LLM Reasoning: Broader Reasoning Coverage than GRPO |
| [2608.25580](https://arxiv.org/abs/2608.25580) | V-Rubrics |
| [2608.24358](https://arxiv.org/abs/2608.24358) | The Handoff Tax: Continuing Non-Native Trajectories in LLM Agents |
| [2608.25500](https://arxiv.org/abs/2608.25500) | CaSKG: Counterfactual-Causal Skill Graphs for Scalable Agent Skill Retrieval |
| [2608.28476](https://arxiv.org/abs/2608.28476) | ContextPilot: Teaching Agents for Proactive Context Management via Fine-grained RL |
| [2608.25832](https://arxiv.org/abs/2608.25832) | Skill Issue: Are Skills Language-Invariant in LLMs? |
| [2608.23564](https://arxiv.org/abs/2608.23564) | SWE Refactor Bench: Can Coding Agents Complete a Long-Horizon, Whole-Repository Stack Migration? |
| [2608.19269](https://arxiv.org/abs/2608.19269) | What Does an Evaluation License? A Commit-Bound Census of Claim-Relative Inference in Inspect |
| [2608.24099](https://arxiv.org/abs/2608.24099) | AnTrap: Are Android GUI Agents Robust Against Runtime Anomalies? |
| [2608.21832](https://arxiv.org/abs/2608.21832) | GUI-Primitives: Diagnosing Spatial Reasoning Failures in Vision-Language GUI Grounding |
| [2608.27168](https://arxiv.org/abs/2608.27168) | Magpie |
| [2608.27549](https://arxiv.org/abs/2608.27549) | Code as Worlds: Agentic Discovery of Executable World Representations for Physical Reasoning |
| [2608.27455](https://arxiv.org/abs/2608.27455) | CritICL: Inference-Time Weak-to-Strong Generalization from Small Language Model Failure Modes |
| [2608.28478](https://arxiv.org/abs/2608.28478) | Blind Men and the Elephant: Probing the Epistemic Myopia of LLMs under Long-Tail Divergent Knowledge |

> 注：没有英文原题的条目保留原笔记中的简称。正文引用并入库 26 篇（Top 25 加 The Handoff Tax）。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 抓取时间：2026-08-31 01:57 UTC（周一，W36 第一份，无后缀）。覆盖 08-27 桶回填 + 08-28 + 08-31（08-29/08-30 周末双双 0 篇）。
- 窗口唯一 60 篇。A 口径（对比 08-27 那次抓取的 28 个 id）= 58；B 口径（对照最近 8 份的 137 个已引用 id）= 58。新增 58 篇，取 Top 25。
- 本份是 3 天空缺补跑：08-28 / 08-29 / 08-30 三天 HF / Reddit / tech-blogs 一次都没跑（`check` 开头报出）。AWS 那四天（08-27~08-30）全在，「AWS 活、其余死」第七次，且发生在 08-24 全新重建之后，印证「重建 cron 与会话跑不起来是两件独立的事」。HF 是四个源里唯一能完整补回的（日期桶按日期索引），本份内容无损失；tech-blogs 那三天最浅的几个 feed 已追不回。
- 桶读数：08-27 桶从 08-27 01:5x 读到的 2 篇涨到 33 篇（+31）；08-28 首读 23；08-29 / 08-30 双双 0 篇（周末空档第五次确认）；08-31 首读 4。
- 日期上限 guard 连续第 12 天既生效又不准：拉 09-01 返错误对象（声称上限 `2026-08-28T00:00Z`），同时能取到 08-31 的 4 篇。
- A 与 B 都是 58，因为 08-27 那份把 28 篇全量列出；对应 08-14 记过的「上一份全量引用时两个口径等价」，「差距 ≈ 上一份抓到但未逐条引用的篇数」再得一个印证点（差 0）。
- 编辑选择：The Handoff Tax（2608.24358，13▲，严格排名第 28）提进正文做精读，已一并入库（避免 08-18 踩过的「引用了但没入库」）。
- 全文：JIT-Agent 的 HF `.md` 返回 162 字节退化响应，改用 arXiv HTML（95,075 字符）。第一遍提取时把 `<math>` 标签一起剥掉，摘要数字全变空白（「gains up to points」）；保留 `alttext` 重新提取后数字回来（`+9.1` / `+4.3` / `+20.2`）。The Handoff Tax 的 HF `.md` 返回 183 字节，改用 arXiv HTML（77,398 字符）。
- JIT-Agent 作者信息：Project Lead Guibin Zhang；Corresponding Wangchunshu Zhou, Shuicheng Yan。The Handoff Tax 作者：Roy Ganz, Mor Shpigel Nacson, Adi Kalyanpur, Ron Litman。
- 入库：本份覆盖 60 篇（新增 58），正文引用并入库 26 篇。

#### 精读补充数字（原笔记）

- Handoff Tax 升档：相对 LC-only 成本 Claude 约 4.0×、GPT 约 6.1×；GPT 升档 $0.36 vs HC-only $0.47（仍更便宜）。原因：HC-only 对 LC-only 的成本比 GPT 约 8×、Claude 约 2×。Claude 两个控制臂：Abort + HC fresh $0.90、LC-full + HC-full $1.12。
- Compact-pre 升档：Claude QRec 60%（CSRet 从 −285% 到 −11%，接近 HC-only 成本平价），GPT QRec 40%（CSRet 26%→49%）。
- Raw 降档 Claude：pass 54.6% → 65.6%，成本 $0.41 → $0.51；GPT 只保住 LC 成本优势的 14%。Traj-drop 降档 Claude 只保住 59% 成本优势；Compact-pre 56%；GPT 两种压缩 72–75%。
- LiC（535 例、5 个任务族、Claude 平均，Raw）：LC-only 62.1 / 0.015；HC-only 76.9 / 0.080；Escalation 74.2 / 0.056 / QRec 86 / CSRet 36；Downshift 67.0 / 0.046 / QRec 31 / CSRet 53。原文「late-arriving requirements reverse the coding quality ordering」。BrowseComp 为第三种信息动态（问题前置、证据靠搜索累积）。
- JIT-Agent：DeepSearchQA 平均 +15.2（Mimo-V2.5-Pro +22.2、DeepSeek-V4-Flash +19.0）；Qwen3.6-Flash · AgentIF token 394K（固定 harness 至少 839K），$0.078 vs $0.170，分数 55.4 → 58.3；DeepSearchQA Pareto 点 $0.131 → $0.066（−49.6%），+4.7。Evo-GDPO 的目标「retains harnesses only when they advance the archive frontier」（§6.6）。展望中提到「verifiable runtime modification」与 model–harness co-design。

#### 原笔记与其他笔记的对照

- 「harness」进标题连续第四天：JIT-Agent（110▲）、TaoLive（46▲）；另有 PILOT（30▲）、WikiSkill（19▲）、Handoff Tax（13▲）、CaSKG（5▲）、ContextPilot（3▲）同属这条线。
- JIT 与 08-27 深读的 AutoSaddler（离线学习、`Durable Updates`）是同一分叉两端，各自把对方的核心承诺当作要拒绝的假设。JIT 的「修复 / 只在推进档案前沿时保留」对应四分解的「翻译 / 保留」，与 DarwinX 的 preserve-and-extend 是同一设计意图的第三个独立实现。
- 「收益极不均衡」四例：Evo-Bench（Search 追平人工、Office 几乎不动）、AI4AI（BigToM 1.00 胜人工、MMToM-QA 0.84 vs 0.98）、DarwinX（ML/Sci +15、Security −1）、StateM（family macro +0.55 vs 机制匹配子群 +10.04）。JIT 的「instance-dependent」把它变成一个预测。
- 迁移梯度（来自四篇）：同家族跨代原样迁移免费（StateM 参考差 +9.0→+10.4）→ 跨 harness 保留 29–55%（ClawGym II）→ 跨厂商 82.7%→82.0%（StateM）→ 强→弱明显退化（SKILLER）。JIT 区分了 artifact 与 generator。
- 成本：此前唯一「更便宜且更好」是 SKILLER 的 167×（价目表比值）；JIT 是实测每例成本。
- JIT 展望与 Latent Space《The Evolution of the Agent Harness》（08-26 深读）的预测相同（判据：能删掉多少 harness 保持同等能力；预测被吸收的是多 agent 编排/工具选择/记忆），两者都留「稳定内核」，但 Latent Space 说剩下的是 permissions / identity / trust / legibility，JIT 没说。「model–harness 配对」第五个版本（前四：Macaron-V1、SKILLER、ClawGym II、Prime Agent）。比较 OpenCode / Claude Code 要按 A²E 那条读（跨 harness 比较必须固定骨干）。
- Handoff Tax 的 Traj-drop 是「让状态持久、让 agent 短命」模式（08-13 记的五篇：Persistent Recursive Worlds / StateFlow / AtlasVLA / AutoWorldModel-Bench / Runtime Contract）的第一次受控量化验证。
- 路由四层（现象实测 → 产品 NVIDIA Switchyard / Databricks Smart Routing / GenRouter → 学术基础设施 LLMRouter → 资本 Stripe 收 OpenRouter）都在任务边界路由；Handoff Tax 说任务中途路由有一笔税。判据：报路由收益不写切换界面等于没报（与「报 agent 分数不写 scaffold 等于没报」同形）。
- TaoLive：ClawGym II「对偶面」（训模型去用好 harness）的第三篇（08-18、08-20 记录）。WikiSkill 对应 StateM §4.7 警告（「experience must be filtered before it becomes memory. Harness scaling is an abstraction problem, not rule accumulation」「remember the consequential boundary, not every failure trace」）。CaSKG 对应 Demystifying Agent Skills（当时判断「塌掉的是执行期的自我约束，不是检索器能修的」）。Skill Issue 是技能可迁移性的第三个轴（前两个：SKILLER 跨执行者规模、JIT 跨模型家族）。
- SWE Refactor Bench 的任务形态即 Anthropic Frontier Red Team 多 agent 地盘战实验（三个同模型实例各被要求把同一 Python 后端迁到不同语言，起初互不知情，后用自我复制的恶意软件互相破坏）。
- What Does an Evaluation License：对应 HF 复现 2,200 篇时抓到的失效之一（代码默认算 forward KL 而理论部分分析 reverse KL）。列为下一份首选。
- FrontierChallenge 接 Apodex / AutoResearch「AI 做科研」线。Self-OPD 对应 08-12 从 U-OPSD 归纳的「不要外部教师」；教师污染三种机制（DAPD 信息不对称 / SMRC-SD 状态错配 / 身份错配），Handoff Tax 的「续写非原生轨迹被锚定」是第四种。Open-MOPD 的能力不平衡与「收益极不均衡」同形。OPD 08-07 记过「一周内完成子领域化」。
- Agentic Game Development 属「让参照留在优化压力之外」一类。VoiceMem 是「记忆不能只当检索」第九个位置。演化策略那篇对应 DarwinX「保留多样档案而非单一 incumbent」。

#### 原笔记的开放问题

1. JIT-Agent 与 AutoSaddler 谁在什么条件下更好（同质流 vs 异质流）；另一个可检验方案是「在 Gaming 的循环里加入重验，30% 应下降」。
2. JIT 的「稳定内核」应含什么：`authority` 与 `prerequisite` 这类义务字段既是权限性质的、又是压缩会毁掉的，是候选。
3. CaSKG 改的是检索还是执行期约束。
4. What Does an Evaluation License 是否是对 Inspect 生态的真实普查。
5. 多次 handoff 会不会累积损害（锚定是机制则累积，一次性折扣则不会）。
6. WikiSkill 有没有「删」这个动作。
- 自我怀疑：两篇深读一篇 110▲、一篇 13▲，后者结论更可操作；「按相关性而非 upvote 挑选」连续第五次记，58 篇只深读 2 篇。

</details>
