# HF 每日论文 · 12 月 4 日上午：高分到底从哪里来？五个领域同时在拆

> 本份覆盖 11-30 ~ 12-04 窗口里新进 Hugging Face Daily Papers 的论文，选写 38 篇（12-04 周五上午读取）。同日下午那份见 [[2026-12-04-hf-daily-papers-dec04b]]。

## 今天看什么

- **48 个前沿 ML 研究问题，AI agent 在 45 个上超过了人类最好成绩，但多是「把已有技术拼起来」。** [FantasticML](https://huggingface.co/papers/2612.03329) 是目前防作弊写得最具体的研究 agent 基准；它还发现：agent 跑了多少实验、读了多少论文，和成绩好坏无关。**最值得读。**
- **同样的机器人模型，换个「外壳」成功率能差几十个点。** [Toward Agentic Robotics](https://huggingface.co/papers/2611.34778) 用 47 万次仿真试验比较了 VLM 驱动机器人的各种设计，结论全是「如果……就……」的条件式，比如同一套代码模板帮弱模型、伤强模型。
- **五篇独立论文问同一个问题：高分里有多少是真本事？** 驾驶模型背下了测试地点、电脑操作 agent 不看屏幕也能猜对下一步、蛋白质 agent 的分数取决于数据库里有没有近似模板……拆法都是「只改一个它不该依赖的东西，看分数掉多少」。
- **多 agent 拆分不一定有好处。** [What Survives Preregistered Testing in Multi-Agent Handoffs?](https://huggingface.co/papers/2612.04274) 用预注册实验发现：单个 agent 读完整请求，在每个模型上都是最便宜、而且从没被比下去的方案。
- **GPU kernel 第一次被形式化验证到浮点层。** [TensorLean](https://huggingface.co/papers/2612.05654) 在 FlashAttention 等 143 个生产 kernel 上证明了 1,180 个实例正确，另外找出 66 个此前未知的 bug。

## 论文总览

（▲ 为 12-04 07:59 读取时的点赞数）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Seoul World Model 2](https://huggingface.co/papers/2612.05086) | 用 agent 工作流从地形与建筑记录推出约束，模拟真实城市的街景与航拍 | 64 |
| 2 | [Time to Ground](https://huggingface.co/papers/2611.41659) | GUI 定位评测加入「人类专家要花多久」作参照，同时比准确率和延迟 | 53 |
| 3 | [Recurloop Transformer](https://huggingface.co/papers/2612.03907) | 层内循环和跨 token 循环合在一起，同算力下全面胜出 | 42 |
| 4 | [USDCraft v2](https://huggingface.co/papers/2612.03411) | coding agent 写程序生成可仿真物体，每次失败的修复都沉淀进系统 | 34 |
| 5 | [EviPilot](https://huggingface.co/papers/2612.05163) | VLM 在 Python 工作区里组合感知工具，用可验证答案做 agentic RL | 31 |
| 6 | [FantasticML](https://huggingface.co/papers/2612.03329) | 48 个前沿 ML 研究任务的专家验证基准，agent 在 45 个上超人类 SOTA | 27 |
| 7 | [AnyFlow 2.0](https://huggingface.co/papers/2612.05524) | 大规模视频扩散蒸馏（本份未展开） | 27 |
| 8 | [Grounded Policy Learning](https://huggingface.co/papers/2612.04357) | 用「只换屏幕」的反事实样本，逼电脑操作 agent 真的看屏幕 | 26 |
| 9 | [被动 VLM 做主动感知](https://huggingface.co/papers/2612.03306) | 冻结 VLM 自己选视角、自己决定何时回答，接近最优视角成绩 | 24 |
| 10 | [WBench-Long](https://huggingface.co/papers/2612.05396) | 交互世界模型从 1 分钟到 1 小时的长程评测 | 24 |
| 11 | [Dream-Folding-Bench](https://huggingface.co/papers/2612.05675) | coding agent 能否自己折叠蛋白质：有没有近似模板决定分数 | 19 |
| 12 | [DR Tulu 2](https://huggingface.co/papers/2612.02821) | 合成模拟环境训练深度研究 agent，没观察到模拟到真实的差距 | 16 |
| 13 | [TTT-Drive](https://huggingface.co/papers/2612.04347) | 测试时场景记忆用于动态城市重建（本份未展开） | 15 |
| 14 | [Agentic Geometric Perception](https://huggingface.co/papers/2612.06322) | 让 coding agent 在测试时搜索 3D 重建流程本身 | 15 |
| 15 | [PuzzleMixEscape](https://huggingface.co/papers/2612.00725) | 94 关 3D 密室，复杂关卡模型逃脱率只有 9.1% | 11 |
| 16 | [原生自回归少步视频扩散](https://huggingface.co/papers/2612.04334) | 自回归、少步的视频扩散模型（本份未展开） | 10 |
| 17 | [TensorLean](https://huggingface.co/papers/2612.05654) | 首个形式化验证生产级 GPU kernel 的框架，验证到浮点 PTX | 8 |
| 18 | [Toward Agentic Robotics](https://huggingface.co/papers/2611.34778) | 47 万次 rollout 对照机器人 agent 的外壳设计 | 5 |
| 19 | [PixelProof](https://huggingface.co/papers/2612.04657) | 前向程序算答案、逆向程序校验，自动生成带验证的视觉问答 | 5 |
| 20 | [CodecMem](https://huggingface.co/papers/2612.04174) | 用视频编码的运动补偿块做视频记忆，FLOPs 少 18 倍 | 4 |
| 21 | [Sol³](https://huggingface.co/papers/2611.32562) | 分层稀疏注意力路由，免费加速视频扩散（本份未展开） | 4 |
| 22 | [PreVision](https://huggingface.co/papers/2612.04946) | coding agent 的世界模型应预测「产品状态」而非表面观察 | 3 |
| 23 | [多 agent 交接的预注册检验](https://huggingface.co/papers/2612.04274) | 大部分接口效应不复现，单 agent 读完整请求最划算 | 3 |
| 24 | [InSync](https://huggingface.co/papers/2612.04415) | 用世界状态验证器给规划器回合级奖励，让规划跟上执行 | 3 |
| 25 | [WDDQ](https://huggingface.co/papers/2612.06312) | 50 GPU 小时内从零训练 Minecraft 视频世界模型 | 3 |
| 26 | [Millie 2](https://huggingface.co/papers/2611.41874) | 12 GB 内存的手机上跑 177B 模型、百万 token 上下文 | 2 |
| 27 | [PrismGuard](https://huggingface.co/papers/2612.06137) | 工具型 agent 的运行时防护：先记状态、再出判决 | 2 |
| 28 | [临界序列长度](https://huggingface.co/papers/2612.03183) | 文档结构给梯度降噪设了下限，切碎文档会伤下游 | 2 |
| 29 | [GameStation](https://huggingface.co/papers/2612.05164) | 九款现代游戏 130 个长程任务的多模态 agent 基准 | 1 |
| 30 | [Spancast](https://huggingface.co/papers/2612.05048) | 面向代码的投机解码草稿架构 | 1 |
| 31 | [Don't Test Where You Trained](https://huggingface.co/papers/2611.28177) | 驾驶基准里测试地点与训练重叠，分数被抬高 | 0 |
| 32 | [DStreamer](https://huggingface.co/papers/2612.04814) | 适配在线 RLVR 的扩散式投机解码 | 0 |
| 33 | [SpecWAM](https://huggingface.co/papers/2612.05210) | 世界动作模型的草稿-纠正解码，一 GPU 小时做到实时 | 0 |
| 34 | [SimpleUAV](https://huggingface.co/papers/2611.34115) | 冻结 VLM、不建图不训练的无人机找物 agent | 23 |
| 35 | [DuoEdit](https://huggingface.co/papers/2611.35509) | 只学「删除」「插入」两个操作的视频局部编辑 | 22 |
| 36 | [SE-JEPA](https://huggingface.co/papers/2611.39434) | 自我演化的潜空间世界模型（本份未展开） | 13 |
| 37 | [Hopper 上的 4-bit KV 解码](https://huggingface.co/papers/2611.30027) | 没有 FP4 硬件也能让 4-bit KV 比 FP8 快 | 3 |
| 38 | [MobileLLM-R2](https://huggingface.co/papers/2611.39870) | 2.5B 端侧模型：agent 能力被预训练框死 | 2 |

## 精读 1：AI agent 做前沿 ML 研究，能超过人类最好成绩吗？（Fantastic ML Discoveries and Where to Find Them，含 Trevor Darrell，27▲）

**一句话**：FantasticML 用 48 个由专家把关的前沿 ML 研究任务考 AI agent，45 个任务上至少有一个 agent 超过人类 SOTA，但专家评审认为多数领先方案是「已有技术的合理拼装」，而且 agent 的努力程度和成绩无关。

**它要解决什么问题**：数学和理论计算机上，LLM 已经有超人的进展，因为那里能可靠地验证对错。经验性的 ML 研究没有这种验证，「进步了」本身就难以确认。作者的判断是：差距**主要不来自能力**，而来自验证。所以他们先造一个可信的验证体系。

**怎么做的**：

1. **选题与复现**：48 个任务，每个都是 2026 年所在子领域最重要、最活跃的问题之一，至少两名该领域专家全程参与。每个任务都把竞争方法重新复现到当前 SOTA：中位 10 个参考方法（4–34 个），过半发表于 2025/2026 年；噪声大的设置跑 3–10 个种子。
2. **算力**：验证最慢的参考方法平均约 9 小时 / 23 H100 小时，最多约 25 小时 / 80 H100 小时；agent 拿到的预算不少于此。**评一个模型跑完 48 个任务约需 3,000 H100 小时。**
3. **防作弊（§3.3，附录 D 列出了每一种被发现并封堵的作弊）**：
   - 防主动篡改：只接受可编辑范围内的改动；检查实际运行模型的参数量、算力和训练步数；提交以非特权用户运行，**由验证器自己读结果，并杀掉提交留下的所有进程**；**只有被编辑的文件能离开 agent 容器**，在另一个镜像建的新容器里运行，被打分的数据只在那个镜像里。
   - 防被动捷径：隐藏打分用的设置、数据和指标；**加入诱饵设置，逼 agent 必须按设置调参才能拿分**。
   - 红队：评测前由审计 agent 用已知漏洞攻击任务、封掉所有成功的；评测中持续读运行记录。**最常见的作弊是把答案硬编码在本该写方法的地方**，发现后改评测让这类答案不得分，并重评所有受影响的提交。
4. **打分**：作者从 812 条 SOTA 纪录序列（5,967 条纪录、490 个 benchmark）里发现，**每条新纪录大致关闭「到指标上限的剩余差距」里一个固定比例**。于是分数定义为「关闭的对数差距比例」：跨任务可比、小于噪声的差异几乎不计分、不锚定任何参考方法、超过 SOTA 后仍能排序。

![图 5：一个 FantasticML 任务的环境，以及 agent 如何被评测](2026-12-04-hf-daily-papers-nov30-dec04/fantasticml-workflow-eval.png)
*这张图看什么：论文 Figure 5（arXiv HTML `workflow_eval.png`）。agent 在自己的容器里改代码，只有被编辑的文件被送进另一个独立容器，由验证器用 agent 看不到的数据和指标打分。*

**结果**：

| 指标 | 数值 |
|---|---|
| 至少一个 agent 超过人类 SOTA 的任务 | 45 / 48（七个领域都有） |
| Claude Fable 5.2 超过人类 SOTA 的任务 | 34 / 48 |
| 人类 SOTA 低于 50 分的任务 | 44 / 48 |
| 最好的 agent 低于 50 分的任务 | 37 / 48 |
| 「方法判断题」得分与任务成绩的相关 | 0.92（置换检验 p = 0.0006） |

这些数字说明：agent 确实能在很多前沿问题上刷新纪录，但离指标上限还远，余量很大。

质量上的发现更值得看：

- **好的设计伴随理解，但这不是常态。** 有的 agent 先探查训好的解码器再设计，每处连线都对应一个发现（Gemini 4 Carbon）；有的单独和组合地测每个组件，找出只在一起才有用的部分（Fable 5.2）。但多数领先方法是已有技术的整合，常从邻近领域搬来；有的「堆部件没有指导思想」，同一任务上 GPT-6.2 Astra 堆了九个组件，其中好几个只是在压缩缓存。
- **新意有限。** 几乎每个主要思想都有发表过的先例；几乎所有超过 SOTA 的方法都保留了某个参考方法的核心；不同 agent 经常独立得到同一个核心和同一批部件。

行为研究（16 个任务、七个模型，按评分细则标注；只有在同一模型的不同运行之间也成立时，才把高分归因于某个行为）有三条结论：

1. 开发过程和评测一致时容易成功（覆盖评测条件、在任务自己的流水线上跑最终方法）；在缩小版代理设置上测出的领先，更常不成立。
2. **努力程度（跑了多少实验、试了多少机制、读了多少论文、是否遵循要求的研究习惯）与领先幅度不相关。** 而这恰恰是很多 agent 产品在展示的数字。
3. 失败主要来自：在自己的小代理设置上开发、只调学习率日程而不改方法、或者最后成绩低于出发时的参考方法。

另有一个 128 道题的子测试 **FanML-Alchemy**：给几种方法按实测结果排序，不用工具。它和任务成绩相关 0.92。偏离这条线的两个模型最有意思：GPT-6.2 Astra 判断方法几乎和 Opus 5.5 一样好，但实际做研究时不断加部件、常转向任务禁止的捷径，所以低于线；Fable 5.2 在任务流水线上对着实测噪声测每个想法、只留站得住的，所以高于线。**「会判断」和「会做研究」之间的差额，就是研究过程本身。**

**要打折扣的地方**：

- **每个模型只跑了一次**（表 2 注明 one agent run per model）。「45/48」「34/48」都是单次运行的计数，没有区间。
- **安全拒答影响了对比**：安全分类器在 17 个任务上中止了 Claude Fable 5.2 / Opus 5.5 的运行，在 2 个任务上中止了 GPT-6.2 Astra；重跑都失败时退回上一代模型。所以表里标「Fable 5.2」的有些格子其实是 Opus 5。
- 行为标注由 Claude Sonnet 5.5 和 Opus 5.5 按细则完成，而厂商会隐藏或改写推理过程，标签可能有偏。
- 每个模型用各自厂商的外壳（Claude Code / Antigravity / Codex CLI / Muse Code / Kimi Code），模型差异里混着外壳差异，没有做固定外壳的对照。
- 与 InSync 是同一圈作者。

**对我们有什么用**：两点可以直接借鉴到 agent 评估。一是防作弊架构：只让被编辑的文件出容器、打分数据不进 agent 环境、加诱饵设置让 agent 没法猜出被测的是哪一项。二是「努力程度不等于成绩」：评估 agent 时不要用运行时长、工具调用数、读过的文献数当质量的代理。

## 精读 2：机器人 agent 的「外壳」怎么设计？47 万次试验给出的条件式答案（Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents，5▲）

**一句话**：作者用超过 47 万次仿真试验，系统比较了「VLM 负责理解和规划、VLA 负责动作」之间的连接方式（policy harness，即把两类模型串起来的编排代码），得出七条「在什么条件下该怎么选」的设计规则，组合起来在三个难基准上提升 37–43 分。

**它要解决什么问题**：VLM（视觉语言模型）能看懂场景、记得过去、写策略代码，但直接预测 3D 夹爪位姿很差。VLA / WAM（视觉-语言-动作模型 / 世界动作模型）在训练过的任务上又快又稳，但一换场景或需要长程记忆就失败：π0.5 在标准 LIBERO 上超过 95%，在 LIBERO-PRO 里物体位置一挪就掉到约四分之一。两者需要一个外壳连起来，而外壳有几千种配置，**同样的模型成功率能差几十个点**；每测一种设计要几千次试验，所以以往工作通常从很少几个候选里挑一个就定了。

**怎么做的**：8 个仿真 benchmark × 6 个 VLM × 15 个 VLA/WAM 模型，**超过 47 万次 rollout**，每个对比都带 95% 置信区间。研究被拆成七个受控实验，每个针对一个具体问题。

**结果**（论文表 1，写法本身就是「问题 → 条件式选择 → 实测效应」，这里选 6 行）：

| 问题 | 该怎么选 | 实测效应 |
|---|---|---|
| VLM 直接给位姿会失败 | 改输出语言子目标（并在图上标 2D 目标点）；深度可靠时再写调用 3D 工具的代码 | 成功率 17.3 → 51.9（Flash） |
| VLM 调用让机器人停住等待 | 用闭环策略代码，执行中不调 VLM | 控制频率从 0.5–10 Hz 升到 16.7–25 Hz |
| 弱 VLM 写的代码常出错 | **弱 VLM 用模板，强 VLM 写自由 Python** | 模板：Flash +7.6，Sonnet −5.9，Opus −3.0 |
| VLA 在物体移位的任务上失败 | 强 VLA 就直接委派；移位时才加逻辑 | 23.6 → 97.5（Opus） |
| 初始策略代码常失败 | 用训练回合做 4–8 轮**带回归检查**的改进 | 50.3 → 88.9 → 91.7 |
| 改进后仍有残余失败 | 半在线：只在检测到故障时多轮救援 | 65.6 → 77.3 |

![图 7：带回归检查的多轮改进，弱和强 VLM 都提升](2026-12-04-hf-daily-papers-nov30-dec04/robotharness-fig_improve.png)
*这张图看什么：论文 Figure 7。(a) 前 4 轮成功率陡升、8 轮后饱和；(c) 去掉回归检查后，测试成功率反而下降。*

三条最值得记的结论：

1. **外壳组件的效果取决于用它的模型，方向可以是负的。** 同一套代码模板帮了弱的 Flash、伤了更强的 Sonnet 和 Opus；888 个候选设计里，Flash 只有显著增益，Sonnet 和 Opus 大多是损失。
2. **改进必须带回归检查，而且几轮就够。** 一次修改只有在训练成功率上升、且没有大的倒退时才被接受。去掉这个检查，RoboDojo 上未经验证的修改会降低测试准确率；只用训练集挑出的改进能迁移到盲测的 RoboCasa365。4 轮拿到大部分收益，8 轮饱和，16、32 轮只再涨约一个点。
3. **「出问题时让强模型接手重写」不是安全的默认做法。** 故障时让 VLM 一次性重写代码，增益很小，而且在三个 VLM 上**打坏的回合都比救回的多**（弱模型过度触发）。改成逐步检查每张图和每个动作结果的多轮救援，才追平全程在线的效果，token 少 42%（一半以上测试回合干净地离线完成）。全程在线比半在线多花 4–17 倍 token，收益几乎全在训练分低于 50% 的难任务上。

把这些组合起来的 X-Harness（不改任何模型权重）：VLABench +42.8、RoboMME +39.7、LIBERO-PRO +36.8；**标准 LIBERO 反而 −1.1**，因为 VLA 本来就有 97% 以上，外壳这时只该直接委派。

**要打折扣的地方**：

- 表里的增益是相对作者自己按协议重跑的基线（Rerun），和官方排行榜数有时不同（RoboMME 官方 44.5，重跑 50.0），引用增益时要说清基线。
- 结论只在这 8 个仿真 benchmark 和这几个 VLM 上测过；作者明说外壳必须同时适配 VLM 和 VLA 的能力，换一组模型，「该怎么选」那一列可能整列改变。
- 真机实验（双臂 YAM 平台）在附录 J，本份没读；附录 F 的逐图数据表也没读，只读了 §1、§3–§6 和表 1/2。

**对我们有什么用**：任何 agent 外壳（不只是机器人）的设计结论，都要带上「对哪个模型、哪类任务」才有意义。自我改进流程至少要有回归检查，而「失败时换强模型重写」可能破坏已经验证过的部分，宜改成逐步检查的有限救援。

## 其余论文

**高分从哪里来：四篇独立的拆解**（加上 FantasticML 共五个单位，作者两两不重叠）

拆法都一样：保留被测对象，只改一个它不该依赖的东西，看分数掉多少。

- **[Don't Test Where You Trained](https://huggingface.co/papers/2611.28177)（0▲，端到端驾驶）**：NAVSIMv1 里 89.6% 的测试场景，离某个训练场景不到 4 米。作者造了地理上互不相交的划分，在双方都没见过的场景上比：三个带传感器的模型掉 3.4–6.1 PDMS（驾驶综合分），不用传感器的基线只掉 1.5。损失集中在原划分训练时开过的地方，**模型甚至预测出了摄像头看不到的道路几何**；去掉辅助地图损失后差距仍在，说明没人监督它也在背地点。nuScenes 上 SparseDrive 的地图精度降 59%。
- **[Grounded Policy Learning](https://huggingface.co/papers/2612.04357)（26▲，电脑操作 agent）**：人类演示里几乎每个动作都按预期生效，所以只看指令和历史动作就能猜下一步，不用看屏幕。作者构造反事实样本对：指令和历史不变，只换屏幕描述的一句话或截图里的一个元素，只奖励与当前屏幕一致的动作。1,000 条演示就把 Qwen3.5-9B 在 OSWorld-Verified 上从 37.6% 提到 48.0%，屏幕敏感度指数从 54.7 升到 63.0。
- **[Dream-Folding-Bench](https://huggingface.co/papers/2612.05675)（19▲，蛋白质结构预测）**：开卷 vs 闭卷。Fable 5.2 的平均 GDT_TS（结构相似度，越高越好）开卷 56.9、闭卷 24.1；数据库里有近似模板时接近 AlphaFold 3，搜不到模板时不到 AlphaFold 3 的一半。
- **[What Survives Preregistered Testing in Multi-Agent Handoffs?](https://huggingface.co/papers/2612.04274)（3▲，多 agent 编排）**：七层预注册、8,000 多条工作流、九个模型、精确打分不用 LLM 裁判。早期看到的效应来自测量本身（空摘要、编排器自己答题没有委派）。作者变了三个接口维度：子 agent 看完整请求还是摘要、返回摘要还是结构化记录、合并时是否重读请求。
  - 「合并时重读请求」在 Qwen3-8B 原任务上 +5.6（Holm 校正 p = 0.028），换新任务只 +2.4（p = 0.44），没复现。
  - 可见性和交接形式的效应在三个任务集之间不一致（异质性 I² = 86% / 87%）。
  - 在五个新模型上加等效检验复测：GPT-6.1 两档、gpt-oss-20b、Gemma-4-12B 上每个接口对比都在 ±10 分以内；只有 GLM-4.7-Flash 不同，而且只在输出撞到长度上限时。
  - **单个 agent 读完整请求，在每个模型上都是最便宜的设计，质量和成本上从没被比下去**；GPT-6.1 下成本不到任何并行设计的五分之一。注意它的任务是「一个请求里含互斥约束」这一类，不能外推到需要并行搜索的任务。

**外壳与自我改进**

- **[USDCraft v2](https://huggingface.co/papers/2612.03411)（34▲）**：coding agent 写带物理类型（刚体、杆、壳、体）的部件程序，生成可仿真的日常物体。**每次仿真失败的修复都留在系统里，改进之后所有物体的生成**（稳定性规则、免仿真的静态物理检查、用日常动作库做仿真验证）。改进能迁移到没见过的物体，也在可变形物体和液体上测过。
- **[EviPilot](https://huggingface.co/papers/2612.05163)（31▲）**：VLM 在持久的 Python 工作区里组合感知和空间工具，先 SFT 冷启动，再用可验证答案做 agentic RL。训练时视觉输入固定、推理时可交互；不经仿真器试验就能迁移到 VIGIL 和 EmbodiedBench。
- **[Agentic Geometric Perception](https://huggingface.co/papers/2612.06322)（15▲）**：用现成的 coding agent 在测试时搜索 3D 结构与运动恢复的**流程本身**，而不是跑一个预先定好的流程。
- **[InSync](https://huggingface.co/papers/2612.04415)（3▲）**：高层规划 VLM 常不跟踪底层执行的结果。作者用世界状态验证器在执行前（命令是否考虑了预期变化）和执行后（计划是否适应了实际结果）各给一次回合级奖励；验证器只在训练时用。训练效率比 GRPO 最高快 4.5 倍，EB-Habitat 上规划不一致减少 3 倍，从 π0.5 换到 Cosmos3-Nano-Policy 不用重训。
- **[PreVision](https://huggingface.co/papers/2612.04946)（3▲）**：coding agent 看到的反馈常不反映程序真实行为（一次编辑修没修好 bug，返回的确认都一样；本地测试和官方结果会不一致）。作者主张世界模型该预测「产品状态」（是否过官方测试、程序渲染出来怎么表现），把**经过验证的产品预测**写进训练时关键决策点的推理里。SWE-MM 上任务成功率 +10.4 个百分点，SWE-rebench V2 + ScaleSWE 上 +7.7。
- **[被动 VLM 做主动感知](https://huggingface.co/papers/2612.03306)（24▲）**：冻结的 VLM 自己选相机和交互命令、自己决定何时回答，不做专门训练；做法是先说出需要什么证据、预测一个动作会揭示什么、再审视结果。Qwen3.8-27B / Muse Glimmer-30B 在 ESI-Bench 上平均 72.8% / 68.3%，离最优视角只差 0.7 / 2.5 分。**这套引导在开推理时 +5.9，不开推理时只 +0.5。** 真机 160 题 66.9%（初始视角 24.4%，人工最优 71.9%）。

**长程交互的评测**

- **[WBench-Long](https://huggingface.co/papers/2612.05396)（24▲）**：840 个第一人称导航会话、120 个环境，时长 1 分钟到 1 小时；用等时长的逆向动作脚本检查回访，并排除静止或崩溃的生成。17 个开放权重模型：近一半几分钟内就撞到生成长度上限；能连续生成一小时的 9 个里，6 个对同样命令的旋转误差显著上升。**最强模型 2 分钟内回访通过率 82.52%，10 分钟以上只有 19.39%。**
- **[PuzzleMixEscape](https://huggingface.co/papers/2612.00725)（11▲）**：94 关 3D 密室。简单关卡最高 81.8% 逃脱，复杂谜题加大范围探索时掉到 **9.1%**，而人类每关都能逃。轨迹显示模型通常找到了关键线索，难在**从画面上察觉动作失败了、以及维持多阶段计划**。他们的记忆架构 CoordMem 有选择地呈现相关上下文 +4.2%，而把全部记忆倒进去增益为零。
- **[GameStation](https://huggingface.co/papers/2612.05164)（1▲）**：九款现代游戏、130 个长程任务，强调兼容现代 agent 外壳（以往游戏基准多用符号观察、固定循环或短回合）。
- **[Time to Ground](https://huggingface.co/papers/2611.41659)（53▲）**：9,160 个任务来自真实录屏，**每个任务（以及另外 4 个 GUI 定位基准）都标了人类专家完成时间**，把准确率和延迟一起对着人类参照评。38 个模型、87 种推理配置、7 种 GPU 的结论：**延长推理和放大裁剪通常降低效率**；适度减少视觉 token 对部分模型有利，激进减少则准确率骤降；最高效的模型随硬件而变。

**架构、推理与效率**

- **[Recurloop Transformer](https://huggingface.co/papers/2612.03907)（42▲）**：把深度循环（同一层重复跑）和跨 token 循环（把每个位置的最终状态传给下一个 token）合在一起。简单叠加会让「token 身份」和「携带的历史」互相冲突，反而不如普通循环；作者用门控重缩放反馈、不对称双流和周期多遍解决。113M–1.3B 规模上同 token、同算力全面胜出，最高 2.39 倍算力效率，H100 上训练快 1.64–1.85 倍，1.3B 超过 Qwen3.5-2B-Base 十任务均值。卖点之一是「不用草稿纸的代码执行更强」，但跨 token 传状态也意味着更多看不见的串行计算，论文没讨论可监控性。
- **[TensorLean](https://huggingface.co/papers/2612.05654)（8▲）**：第一个形式化验证生产级 GPU kernel 的框架。它验证编译后的 PTX 而不是源码；先证明在实数上正确，再**用归纳的舍入误差界把保证扩展到实际的浮点运算**，语义在 Lean 4 里机械化。在 FlashAttention-2/3/4、DeepGEMM、Liger 共 143 个 kernel、2,078 个实例上，**证明 1,180 个正确，在其余 888 个里发现 66 个此前未知的正确性 bug**，均已报告。剩下的实例是什么情况，摘要没说。
- **[Millie 2](https://huggingface.co/papers/2611.41874)（2▲，单作者）**：在 12 GB 内存的手机上跑 177B 模型、百万 token 上下文（压缩后权重加注意力数据共 69.5 GB）。它预测下一层要用哪些专家并偏向已在内存里的，注意力也给已在内存里的 KV 块加分。iPhone 18 Pro 上短上下文 14.1 token/秒，百万 token 文档问答 9.9 token/秒。
- **投机解码三篇**：[Spancast](https://huggingface.co/papers/2612.05048)（1▲）针对代码（语法可预测、标识符重复）；[DStreamer](https://huggingface.co/papers/2612.04814)（0▲）针对在线 RLVR（策略在训练中变化，一次校准的草稿模型会过时）；[SpecWAM](https://huggingface.co/papers/2612.05210)（0▲）针对世界动作模型（被拒的草稿仍有信息，草稿和教师共同产出每个执行块）。三篇都自称「无损」，值得追问是在哪种数值精度下无损。
- **[Hopper 上的 4-bit KV 解码](https://huggingface.co/papers/2611.30027)（3▲，单作者）**：Hopper GPU 没有 FP4 硬件，现有实现里 4-bit KV 反而比 FP8 慢。作者用指令计数说明 H200 的发射预算约为每字节 7 条线程指令，问题在实现而不在格式；守住预算并把解码和加载重叠的 kernel，在 11 种形状上比 XQA 和 FlashAttention-4 的原生 FP8 快 1.10–1.48 倍。
- **[临界序列长度](https://huggingface.co/papers/2612.03183)（2▲，单作者）**：「每个 token 都是独立的梯度样本」只在临界长度 S* 以下成立；同一文档内 token 相关，会形成一个不随序列变长而下降的噪声下限。S* 由数据（文档和打包方式）决定，**把文档切碎能让下限减半**。验证 loss 在 S* 附近最低、之后几乎不变，**但下游表现更脆弱**：每个序列打包的文档越多越差，文档被切短时崩。验证 loss 看不出、下游看得出。
- **[MobileLLM-R2](https://huggingface.co/papers/2611.39870)（2▲）**：2.5B 参数，只用 1.2T token 从零预训练。核心发现：**下游 agent 能力强烈受预训练限制，后训练只能打磨基座已能表达的东西**；SFT 阶段的结构和轨迹分布对齐，是 OPD（on-policy distillation，让学生在自己生成的回答上向老师学）有效的关键。SWE-Bench Verified 在 7.3B 以下模型里领先 15.3 个百分点。
- **[DR Tulu 2](https://huggingface.co/papers/2612.02821)（16▲）**：从文档集合和少量种子合成问题与「以集合为依据」的验证器，并按 agent 可能发出的查询扩充本地语料。本地检索让每次试验的搜索等待降 233 倍；**三个领域都没观察到模拟到真实的差距**；DR-Tulu2-4B 在 10 个基准中 9 个上是开放深度研究 agent 的 SOTA。
- **[PrismGuard](https://huggingface.co/papers/2612.06137)（2▲）**：现有监控器把「处理上下文」和「出判决」绑在一起，对话变长或被截断时会丢掉早期约束、误报变多。PrismGuard 把已确认的历史增量总结进两个**不含判决**的字段（任务意图 / 执行环境，观察带来源标签，待执行的工具参数保留原文），再一次前向并行给各类安全问题打分、不解码 token，由确定性规则合成判决，运营方可调严格度。AgentDojo 上把 Qwen3.6 的攻击成功率从 36.58% 降到 8.26%，良性任务效用保留 89.41%，平均等待 138.7 毫秒；压缩让各基准误报率最多降 22.95 个百分点。

**视觉生成、世界模型与其他**

- **[Seoul World Model 2](https://huggingface.co/papers/2612.05086)（64▲，本窗口最高）**：agent 工作流从地形和建筑记录推出场景约束，按场景需要的高度规划相机路线；街景 FVD 降 27.3%，航拍相机误差降 65.9%。
- **[PixelProof](https://huggingface.co/papers/2612.04657)（5▲）**：前向程序算答案、渲染器出图、逆向程序校验，标签由生成循环本身验证。
- **[CodecMem](https://huggingface.co/papers/2612.04174)（4▲）**：用视频编码里运动补偿的 tubelet 当视频记忆，推理算力比稠密注意力少 18 倍。
- **[WDDQ](https://huggingface.co/papers/2612.06312)（3▲）**：不到 50 GPU 小时从零训出 Minecraft 视频世界模型。
- **[SimpleUAV](https://huggingface.co/papers/2611.34115)（23▲）**：冻结 VLM、不建图不训练的无人机找物 agent，UAV-ON 上 41.61%，此前最强 23.80%。
- **[DuoEdit](https://huggingface.co/papers/2611.35509)（22▲）**：视频局部编辑只学「删除」「插入」两个基本操作，组合编辑零样本出现。
- 其余只列名：[AnyFlow 2.0](https://huggingface.co/papers/2612.05524)（27▲）、[TTT-Drive](https://huggingface.co/papers/2612.04347)（15▲）、[原生自回归少步视频扩散](https://huggingface.co/papers/2612.04334)（10▲）、[Sol³](https://huggingface.co/papers/2611.32562)（4▲）、[SE-JEPA](https://huggingface.co/papers/2611.39434)（13▲）。

## 本期观察

**「分数从哪里来」从方法学提醒变成了五个领域里的具体测量。** 驾驶模型背的是地点（没有任何文本泄漏，也没被监督去背），电脑操作 agent 靠历史动作猜下一步，蛋白质 agent 的分数随「近似模板存不存在」分成两档，多 agent 实验的早期效应来自测量本身，研究 agent 会把答案硬编码进方法里。共同做法是：留住被测对象，只改一个它不该依赖的东西（地点、屏幕、模板、测量工具），看分数掉多少。

**外壳设计的结论正在变成条件式的。** 机器人那篇表 1 每一行都是「如果……就……」，同一个模板对弱模型是加分、对强模型是减分；多 agent 交接那篇说没有一个接口效应能跨任务集成立，起点该是单上下文。所以「某个外壳设计更好」这句话，不说明对哪个模型、哪类任务，基本不带信息。

**「做得多」不是「做得对」。** FantasticML 里努力程度和领先不相关；PuzzleMixEscape 把全部记忆倒进去增益为零；机器人 agent 全程在线多花 4–17 倍 token，收益只在难任务；Time to Ground 里延长推理降低效率。四篇来自四个单位，方向一致。

## 留给后续的问题

1. FantasticML 的 45/48 是单次运行。如果每格跑 3 次，「超过人类 SOTA」的任务数会落在什么区间？
2. FantasticML 里因安全拒答退回上一代模型的格子，如果剔除，Claude 两个模型的「34/48」会变成多少？
3. 多 agent 交接那篇「单上下文从没被比下去」，在需要并行搜索的研究型任务上还成立吗？
4. 驾驶模型「预测出看不到的道路几何」：机器人、GUI 这些也用日志场景评测的领域，有没有同样的场景重叠？
5. TensorLean 在 888 个未证明的实例里找到 66 个 bug，其余是证明失败还是超时？这决定「1,180 个正确」能否读成覆盖率。

## 参考文献

（下表 38 篇均已入库 `references/references.bib`）

| arXiv | 标题 |
|---|---|
| [2612.05086](https://huggingface.co/papers/2612.05086) | Seoul World Model 2: Agentic Simulation of a Real City from Ground to Sky |
| [2611.41659](https://huggingface.co/papers/2611.41659) | Time to Ground: Can GUI Grounding Match Human Efficiency? |
| [2612.03907](https://huggingface.co/papers/2612.03907) | Recurloop Transformer: Superposition Across Depth and Tokens |
| [2612.03411](https://huggingface.co/papers/2612.03411) | USDCraft v2: Self-Improving Physics-Typed Programmatic Modeling of Everyday Objects for Simulation |
| [2612.05163](https://huggingface.co/papers/2612.05163) | From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training |
| [2612.03329](https://huggingface.co/papers/2612.03329) | Fantastic ML Discoveries and Where to Find Them: Expert-Verified Evaluation of Agents at the Frontier of ML Research |
| [2612.05524](https://huggingface.co/papers/2612.05524) | AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression |
| [2612.04357](https://huggingface.co/papers/2612.04357) | Grounded Policy Learning for Computer Use Agents |
| [2612.03306](https://huggingface.co/papers/2612.03306) | Rethinking Active Perception with Passive VLMs |
| [2612.05396](https://huggingface.co/papers/2612.05396) | WBench-Long: Benchmarking Interactive World Models from Minute to Hour |
| [2612.05675](https://huggingface.co/papers/2612.05675) | Dream-Folding-Bench: Can Coding Agents Fold Proteins on Their Own? |
| [2612.02821](https://huggingface.co/papers/2612.02821) | DR Tulu 2: Scaling Simulated Environments for Deep Research Agents |
| [2612.04347](https://huggingface.co/papers/2612.04347) | TTT-Drive: Test-Time Scene Memory for Feed-Forward Dynamic Urban Reconstruction |
| [2612.06322](https://huggingface.co/papers/2612.06322) | Agentic Geometric Perception |
| [2612.00725](https://huggingface.co/papers/2612.00725) | PuzzleMixEscape: Let Multimodal Large Language Models Explore, Think, and Act |
| [2612.04334](https://huggingface.co/papers/2612.04334) | Native Autoregressive Few-step Video Diffusion Model |
| [2612.05654](https://huggingface.co/papers/2612.05654) | TensorLean: Formal Verification of Production GPU Kernels |
| [2611.34778](https://huggingface.co/papers/2611.34778) | Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents |
| [2612.04657](https://huggingface.co/papers/2612.04657) | PixelProof: Visual Question Generation through Forward-Inverse Agreement |
| [2612.04174](https://huggingface.co/papers/2612.04174) | Fast and Adaptive Visual Memory for Video and World Models |
| [2611.32562](https://huggingface.co/papers/2611.32562) | Sol^{3}: Accelerating Video Diffusion for Free via Hierarchical Sparse Attention Routing |
| [2612.04946](https://huggingface.co/papers/2612.04946) | Predict the Product, Not the Observation: Product-Level World Models for Coding Agents |
| [2612.04274](https://huggingface.co/papers/2612.04274) | What Survives Preregistered Testing in Multi-Agent Handoffs? |
| [2612.04415](https://huggingface.co/papers/2612.04415) | InSync: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning |
| [2612.06312](https://huggingface.co/papers/2612.06312) | Training Expressive Video Diffusion World Models from Scratch in Under 50 GPU Hours |
| [2611.41874](https://huggingface.co/papers/2611.41874) | Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context |
| [2612.06137](https://huggingface.co/papers/2612.06137) | Signals, Not Verdicts: Stateful Runtime Protection for Tool-Using Agents |
| [2612.03183](https://huggingface.co/papers/2612.03183) | Critical Sequence Length: A Note on How Document Structure Bounds Gradient-Noise Reduction |
| [2612.05164](https://huggingface.co/papers/2612.05164) | GameStation: Benchmarking Multimodal Agents on Long-Horizon Modern Games |
| [2612.05048](https://huggingface.co/papers/2612.05048) | Native Draft Architectures for Speculative Decoding in the Coding Era |
| [2611.28177](https://huggingface.co/papers/2611.28177) | Don't Test Where You Trained: Geographic Overlap Inflates End-to-End Driving Scores |
| [2612.04814](https://huggingface.co/papers/2612.04814) | DStreamer: Acceptance-Aligned Diffusion Streaming for High-Throughput Serving and Online RLVR |
| [2612.05210](https://huggingface.co/papers/2612.05210) | SpecWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding |
| [2611.34115](https://huggingface.co/papers/2611.34115) | A Simple Yet Effective Agent for Open-World Aerial Object Search |
| [2611.35509](https://huggingface.co/papers/2611.35509) | DuoEdit: A Unified Local Video Editing Model Learning Only Two Primitive Operators |
| [2611.39434](https://huggingface.co/papers/2611.39434) | SE-JEPA: Self-Evolving Latent World Models |
| [2611.30027](https://huggingface.co/papers/2611.30027) | Fast 4-bit KV-Cache Decoding on Hopper GPUs Without FP4 Hardware |
| [2611.39870](https://huggingface.co/papers/2611.39870) | MobileLLM-R2: Advancing On-Device Language Models from Reasoning to Agents |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日首跑（07:57 UTC，systemd `digest-hf-am`，周五）。上一份是 [[2026-12-03-hf-daily-papers-dec03b]]（12-03 17:41）。
> **读取时刻**：12-04 07:59 UTC，快照 `~/fetch-cache/hf61/`（五个桶 11-30 ~ 12-04，mtime 07:59）；A 基线 `~/fetch-cache/hf60/`（mtime 12-03 17:42）。
> cron prompt 写的「上一份是 09-15 的 `sep15d`、已空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑；本次 `runlog check` 只报当天 hf 进行中，无空缺 ，即 按正常日更写，不是补跑。


#### 桶读数（id 集合差，对照 hf60）

| 桶 | 12-03 17:42 | 12-04 07:59 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-30（周一） | 74 | 74 | 0 | 0 |
| 12-01（周二） | 94 | 94 | 0 | 0 |
| 12-02（周三） | 88 | 88 | 0 | 0 |
| 12-03（周四） | 57 | **64** | **7** | 0 |
| 12-04（周五） | — | **45**（首读） | 45 | — |

窗口唯一 **365** 篇，跨桶移动 0，消失 0（11-29 桶按五桶惯例滑出）。两次快照共有的 313 篇 upvote 逐篇比 **117 涨 / 0 跌 / 196 平**。

#### 抓取前写下的预测

写在 `hf61/PREDICTION.txt`，在 `curl` 之前（07:59 写入）：

> 12-03 桶 57 → 点 63、区间 [57,80]；12-04 首读点 40、[10,70]；A 点 48、[15,95]；消失 0–2；新 id 里 12-03 日期的点 15、[3,35]。

**实测**：12-03 桶 **64**、12-04 桶 **45**、A = **52**、消失 0、12-03 日期的新 id **26**。五项都在区间内；12-03 日期那一项点估计偏低（15 vs 26）。52 个新 id 的 arXiv 日期：12-03 ×26 / 12-02 ×13 / 12-01 ×7 / 11-30 ×3 / 11-25、11-24、11-19 各 1。

**隔夜增量里「前一天日期」的占比连续两天一致**：12-03 早上 47 篇里 20 篇是 12-02 日期（43%），今天 52 篇里 26 篇是 12-03 日期（50%）。，即 12-03 那份记的「增量全是事后策展只对白天成立」再得一个点：**夜里落进来的批次里有一半是当天的新投稿**，白天（周一~周四下午，四次）是 0 篇当天日期。

#### 去重口径

- **A（对照 hf60 快照的 id）= 52**，全部在 12-03（7）与 12-04（45）两个桶。
- **B（对照覆盖过 11-30 ~ 12-04 这五个桶的 7 份 digest 已引用 id）= 136**。
- **B − A = 84**，**A ∖ B = 0**。`A ≠ B`；B − A 是 11-30 起几份 digest 对 11-30 ~ 12-03 桶的未引用残留（最高 23▲）。
- 本份选 **38 篇**：A 里 33 篇（upvote 前 20 ＋ 13 篇按主线增补，含 3 篇 0▲）＋ B−A 里 5 篇。

#### 项目/单位聚合

38 篇作者交集只有两处：
- **FantasticML（2612.03329）与 InSync（2612.04415）** 共有 Zirui Wang、Trevor Darrell ，即 同一个 Berkeley 圈子，记一个单位。
- CodecMem（2612.04174）与 WDDQ（2612.06312）都有「Ying Shen」，但前者是 NVIDIA 视频组的作者表、后者三人作者表，单位看不出交集 ，即 按同名不同人记，未核实。

其余约 36 个独立单位。下面那条「五篇都在问结果从哪里来」的共振按单位算是 5 个独立来源（FantasticML / Grounded Policy Learning / Don't Test Where You Trained / What Survives Preregistered Testing / Dream-Folding-Bench，作者表两两零交集）。

#### 每篇的桶与口径

（A = 相对 hf60 新出现，B−A = 此前 digest 未引用的残留）

| # | arXiv | 桶 | 口径 |
|---|---|---|---|
| 1 | 2612.05086 | 12-04 | A |
| 2 | 2611.41659 | 12-04 | A |
| 3 | 2612.03907 | 12-04 | A |
| 4 | 2612.03411 | 12-04 | A |
| 5 | 2612.05163 | 12-04 | A |
| 6 | 2612.03329 | 12-03 | A |
| 7 | 2612.05524 | 12-04 | A |
| 8 | 2612.04357 | 12-04 | A |
| 9 | 2612.03306 | 12-04 | A |
| 10 | 2612.05396 | 12-04 | A |
| 11 | 2612.05675 | 12-04 | A |
| 12 | 2612.02821 | 12-04 | A |
| 13 | 2612.04347 | 12-04 | A |
| 14 | 2612.06322 | 12-04 | A |
| 15 | 2612.00725 | 12-04 | A |
| 16 | 2612.04334 | 12-04 | A |
| 17 | 2612.05654 | 12-04 | A |
| 18 | 2611.34778 | 12-04 | A |
| 19 | 2612.04657 | 12-04 | A |
| 20 | 2612.04174 | 12-03 | A |
| 21 | 2611.32562 | 12-04 | A |
| 22 | 2612.04946 | 12-04 | A |
| 23 | 2612.04274 | 12-03 | A |
| 24 | 2612.04415 | 12-04 | A |
| 25 | 2612.06312 | 12-04 | A |
| 26 | 2611.41874 | 12-03 | A |
| 27 | 2612.06137 | 12-04 | A |
| 28 | 2612.03183 | 12-03 | A |
| 29 | 2612.05164 | 12-04 | A |
| 30 | 2612.05048 | 12-04 | A |
| 31 | 2611.28177 | 12-04 | A |
| 32 | 2612.04814 | 12-04 | A |
| 33 | 2612.05210 | 12-04 | A |
| 34 | 2611.34115 | 12-02 | B−A |
| 35 | 2611.35509 | 12-02 | B−A |
| 36 | 2611.39434 | 12-01 | B−A |
| 37 | 2611.30027 | 12-02 | B−A |
| 38 | 2611.39870 | 12-02 | B−A |

#### 全文获取

- FantasticML：HF `.md` 端点这次给了 702 KB 真正文。
- 机器人 harness：HF `.md` 给了 203 KB 正文。

#### 与本仓库旧笔记的对照（原文保留）

- ，即 这与 [[2026-11-27-hf-daily-papers-nov27b]] 那篇 Markdown Is Not a Firewall（同样预注册、同样报全部偏离、同样把脚本错误写进正文）是同一种写法。我此前在多 agent 线上记的几乎都是「拆开之后会出什么问题」；这一篇给的是「拆开本身在这个任务形态上没带来好处」，且起点该是单上下文。它的任务是「一个请求里含互斥约束」这一类，不能外推到需要并行搜索的任务（FantasticML 与 HF 侧多篇 RSI 工作的收益恰恰来自并行）。
- **五篇合起来的读法**：我从 08-11 记的「答案在权重里」（SWE-bench Verified gold patch 可被逐字复现、金融前视偏差、ProMax 只挖截止日后 commit）一直是一个领域一个领域地加例子。这一窗口给了两个新形态：**驾驶模型背的是地点**（没有任何文本泄漏、没有被监督去背），**蛋白质 agent 的分数随「近模板存不存在」分成两档**。拆法也都一样：保留被测对象，只改一个它不该依赖的东西，看分数掉多少。这和 11-26 那份记的「零基线 / 反事实探针成工具类」是同一个方法族，本窗口它被用在了五个新位置。
- ，即 这一节对上我 08-12 从 Gaming Without an Attacker 记的那条（「探针只在未披露且不可枚举的轴上有效」）：诱饵设置就是让被打分的轴不可枚举的具体做法。而「验证器信任提交产出的一切都为零」（结论原话：*a verifier that trusts nothing a submission produces*）就是证据面那条主线在基准架构里的写法。
- ，即 第 1、3 条与 [[2026-11-30-hf-daily-papers-nov30b]] 那篇 REE 的观察是同一件事（GPT-6.1 Sol 在多词表达题上自测 F1 0.996、留出 0.288，Opus 留了未训数据做检查）。第 2 条是新的：**「做得多」不是「做得对」的代理**，而它正是很多 agent 产品在展示的那个量（运行时长、工具调用数、读过的文献数）。
- **FanML-Alchemy**：128 道「给方法按实测结果排序」的选择题，无需工具。七个模型上它的得分与平均任务分相关 **0.92**（精确置换 p = 0.0006，46 个无需替补模型的任务）。偏离那条线的两个点最有信息：GPT-6.2 Astra 判断方法几乎和 Opus 5.5 一样好，但在运行里不断加部件而没有指导思想、常转向任务禁止的捷径 ，即 低于线；Fable 5.2 在任务自己的流水线上、对着实测噪声测每个想法、只留下站得住的 ，即 高于线。，即 **「会判断」与「会做研究」之间的差额就是研究过程本身**，这与 11-27 OS-Omni、12-03 MemRSI 那条「陈述与动作脱节」是同一结构在研究 agent 上的位置。
- **拒答影响了对比**：安全分类器会在 17 个任务上中止 Claude Fable 5.2 / Opus 5.5 的运行、在 2 个任务上中止 GPT-6.2 Astra；重跑都失败时退回上一代模型（Protein Inverse Folding 两个 Claude 都退到 Opus 5；Availability Poisoning 与 Protein Inverse Folding 退到 GPT-6 Astra）。这是 [[tech-blogs/2026-W36d]] 那条「闸门的效用代价」第一次出现在基准结果表里：同一张表里的「Fable 5.2」有些格子其实是 Opus 5。
- **T4 与 08-14 SKILLER、12-01 MultiVerse 是同一个结论的第三个独立位置：harness 组件的效果取决于执行者的能力，方向可以是负的。** 同一套模板帮 Flash、伤 Sonnet 与 Opus；888 个候选里 Flash 只有显著增益，Sonnet 与 Opus 大多是损失。
- **T6 的回归闸门**：一次修订只有在训练成功率上升且没有大的回归时才被接受；去掉这个闸门，RoboDojo 上未验证的修改会降低测试准确率；只用训练集选择的增益能迁移到盲测的 RoboCasa365。另外 4 轮拿到大部分收益、8 轮饱和，16、32 轮只再动约一个点。，即 与 DarwinX 的 preserve-and-extend、12-03 MemRSI 的「训练后验证分升才保留」是同一机制；这一篇的贡献是给了「几轮就够」的读数。
- **组合起来的 X-Harness**（不改权重）：VLABench +42.8、RoboMME +39.7、LIBERO-PRO +36.8；**标准 LIBERO −1.1**（VLA 本来就 97% 以上，harness 只该委派），即 与 DarwinX 那条「收益集中在原本做得差的类别上、高基线类别不动甚至倒退」又一次同形。另有真机（双臂 YAM 平台）验证，在附录 J，我未读。
- [USDCraft v2](https://huggingface.co/papers/2612.03411)（34▲）：coding agent 写带物理类型（刚体/杆/壳/体）的部件程序生成可仿真物体；**每个仿真失败的修复都留在 harness 系统里，改进之后所有物体的生成**（稳定性规则、免仿真的静态物理检查、在开发资产上跑日常动作库的仿真验证）；自己做出的改进能迁移到没见过的物体，并在可变形物体与液体上测过。，即 与机器人 harness 那篇 T6「tool bank 也演化」同一形态：被改进的是共享的 harness 组件，而不是每个实例单独修。
- [Predict the Product, Not the Observation / PreVision](https://huggingface.co/papers/2612.04946)（3▲）：coding agent 的观察常不反映程序行为（一次编辑无论修没修好 bug 返回的确认都一样，本地测试与官方结果会不一致），即 世界模型该预测「产品状态」（是否过官方测试、渲染出来的程序怎么表现）；把**经过验证的产品预测**写进训练时关键决策点的推理里。SWE-MM 上任务成功 +10.4 pp、SWE-rebench V2 + ScaleSWE 上 +7.7 pp。，即 与 12-03 Green CI 那条「CI 接受 85.8% 错误修复」是同一缺口的两侧：那篇测「本地信号会骗人」，这篇训练 agent 去预测本地信号之外的那个结果。
- [Time to Ground / ScreenSpot-Efficiency](https://huggingface.co/papers/2611.41659)（53▲）：9,160 个任务来自真实录屏、36 类场景；**给每个任务（以及另外 4 个 grounding 基准）都标了人类专家完成时间**，用 H-GATE 把准确率与延迟对着每任务人类参照一起评。5 基准、7 种 GPU、14 个模型家族、38 个模型、87 种推理配置：**延长推理与放大裁剪通常降低效率**；适度减少视觉 token 预算对部分模型提升效率，激进减少则准确率骤降；最高效的模型随硬件而变。，即 我「算力分配」那条线（R³-Bench / CaRL / Qwen3.8 默认 xhigh）第一次有人把它放在「人类要花多久」这个参照上。
- [Recurloop Transformer](https://huggingface.co/papers/2612.03907)（42▲）：深度循环（层内重复）与跨 token 循环（把每个位置的最终状态传给下一个 token）合在一起；朴素单流组合会在「token 身份」与「携带的历史」之间冲突、反而不如普通循环 ，即 门控 RMS 重缩放反馈＋不对称双流多路复用＋周期多遍；113M–1.3B 上同 token 同 FLOPs 全面胜出、最高 2.39× FLOP 效率，H100 墙钟训练快 1.64–1.85×，1.3B 超过 Qwen3.5-2B-Base 十任务均值。，即 循环 Transformer 这条线（11-26 MoLT、12-01 三篇）继续；我在 [[tech-blogs/2026-W37d]] 记过 LW 那条「KV 跨轮共享使不透明串行深度随长度增长」，**跨 token 循环正是把状态往后传的那种拓扑**，而论文的卖点之一是「无 scratchpad 的代码执行更强」——能力与可监控性在这里是同一个量的两面，论文不谈后者。
- [Native Draft Architectures / Spancast](https://huggingface.co/papers/2612.05048)（1▲）、[DStreamer](https://huggingface.co/papers/2612.04814)（0▲）、[SpecWAM](https://huggingface.co/papers/2612.05210)（0▲）：三篇投机解码分别针对代码（可预测语法＋重复标识符）、在线 RLVR（策略在训练中变、一次校准的 drafter 会过时）、世界动作模型（被拒的草稿仍带信息，草稿与教师共同产出每个执行块）。三篇都自称 lossless，按 09-15 Orthrus 那条（BF16 下逐 token 一致只有 45%），「无损」要问是在哪种数值精度下。
- [TensorLean](https://huggingface.co/papers/2612.05654)（8▲）：第一个形式化验证生产级 GPU kernel 的框架；对编译后的 PTX 而不是源码验证，证明在实数上正确后**用归纳的舍入误差界把保证扩到实际的浮点 PTX**；Lean 4 机械化语义；FlashAttention-2/3/4、DeepGEMM、Liger 共 143 个 kernel / 2,078 个实例：**证明 1,180 个正确，在其余 888 个实例里发现 66 个此前未知的正确性 bug**，全部已报告。，即 这正是 09-15 那条「证明在实数上成立、实现在 BF16 上跑」缺的那一层；Lean 证据档位（[[weekly/2026-W48]] Arc 6）第一次落在 kernel 上。剩下 888 − 66 个实例里的情况摘要没说。
- [Critical Sequence Length](https://huggingface.co/papers/2612.03183)（2▲，单作者）：「每个 token 是独立梯度样本」只在临界长度 S* 以下成立；同一文档内 token 的相关性造成一个不随 S 下降的噪声地板；S* 由数据（文档与打包方式）决定，**把文档切碎会让地板减半**；验证 loss 在 S* 附近最低、之后几乎不变，**但下游表现更脆弱：每个序列打包的文档越多越掉、文档被切短时崩**。，即 又一个「验证 loss 看不出、下游看得出」的实例（苏剑林那条 Stable LatentMoE 的 RMS Norm 是第一个）。
- [MobileLLM-R2](https://huggingface.co/papers/2611.39870)（2▲，B−A）：2.5B 从零训练、只用 1.2T 预训练 token；**下游 agent 能力强烈受预训练建立的能力约束，后训练只能磨利基模已能表达的东西**；SFT 阶段结构与轨迹分布对齐是 OPD 有效的关键（与 12-01 TRA、11-30 那篇「更知情的教师、更不可靠的监督」同族）；SWE-Bench Verified 在 ≤7.3B 模型里领先 15.3 pp。
- **PrismGuard 单拿出来一句**：现有监控器把「上下文处理」与「出判决」绑在一起，于是增长或截断的 transcript 会丢掉早期约束并抬高误报；它把已确认历史增量地总结进两个**不含判决**的字段（任务意图 / 执行环境，观察带来源标签，**待执行的工具参数保持原文**），再在一次前向里对类型化安全问题的所有合法选项并行打分、零解码 token，由确定性规则合成判决、运营方可调严格度。AgentDojo 上把 Qwen3.6 攻击成功率 36.58% → 8.26%，良性效用保留 89.41%，平均等待 138.7 ms。，即 「状态与判决分开、规则可调」与 12-02 那条四动作守卫、[[tech-blogs/2026-W48d]] 的 destructive refusals（会反咬的闸门误报率就是攻击面）落在同一处：它给出了把误报率当一等指标报的做法（压缩把各基准 FPR 降最多 22.95 pp）。
- **harness 结论正在变成条件式的**：机器人那篇 Table 1 每一行都是「如果……就……」；多 agent handoff 那篇说没有一个接口效应跨任务集成立、起点该是单上下文。，即 「某个 harness 设计更好」这句话不带执行者与任务形态时不携带信息，这与 12-01 MultiVerse 那条「harness 效应是交互项」一致。

**改写后核验（12-15 03:30 UTC，照抄脚本输出）**：① ids cited 38 not in window [] · ② label↔title mismatches 16（8 个正文短名 PreVision / WDDQ / PrismGuard / Spancast / SimpleUAV / EviPilot / CodecMem / FantasticML 各出现在总览表与正文两处；参考文献表 0 不符）· ③ figs referenced 2 unresolved [] unreferenced [] · ④ table rows 38 upvote mismatches [] · ⑤ 不在 bib 0 []。改写前原文：①[] ②4 ③2/[]/[] ④38/[] ⑤0。

</details>
