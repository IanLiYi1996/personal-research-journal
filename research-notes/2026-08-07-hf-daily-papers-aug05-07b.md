# HF 每日论文 · 8 月 5–7 日（第二份）：用 VLM 当裁判判断 agent 是否完成任务，在难题上和「永远判失败」打平

- **Date:** 2026-08-07
- **Tags:** hf-daily-papers, digest, LLM-as-judge, reward-model, 世界模型, agentic-RL, computer-use, 评测有效性
- **覆盖:** 2026-08-05 → 08-07 期间新进 Hugging Face Daily Papers、且同日上午那份 [[2026-08-07-hf-daily-papers-aug04-07]] 没收录的 47 篇。本份点赞数普遍较低（最高 39▲），所以全量列出 + 2 篇精读。

## 今天看什么

- **让 VLM 判断「电脑操作 agent 到底有没有完成任务」，比想象的更不可靠。** [OSReward](https://huggingface.co/papers/2607.28609)（38▲）用 1019 条人工核对的轨迹测了 27 个裁判模型：在难样本上最好的裁判只有 69.7% 准确率，正好等于一个「永远判失败」的常量裁判；三分之二的错误都是把没完成的任务判成完成。**最值得读。**
- **原因是裁判在读 agent 的自述，而不是看屏幕。** 去掉 agent 每步写的思考和动作文本，准确率平均掉 7.2 个点、22.7% 的判定翻转；换截图数量、去掉点击标记几乎没影响。
- **便宜的专用裁判可行。** 作者开源的 OS-Shepherd-9B 跑一轮小规模在线 RL 的裁判费用约 68 美元，用 Claude-Opus-4-8 约 4,000 美元。
- **让策略自己「预演」环境的反应。** [EnvACE](https://huggingface.co/papers/2608.06197)（26▲，腾讯 + 上交）训练时完全不查询真实环境，总分与依赖昂贵环境合成的方法持平或略高；但它训练时用的裁判正是 OSReward 测出偏宽松的那一类开源模型。
- **几篇点赞很少但值得留意的缺陷类论文**：[ALiBi 位置编码的数值失效](https://huggingface.co/papers/2608.03994)、[视觉编码器能认出拍摄相机](https://huggingface.co/papers/2608.05424)、[对抗补丁让 VLA 动作脱轨](https://huggingface.co/papers/2608.03207)。

## 论文总览（新增 47 篇，按点赞排序）

| # | 论文 | 一句话 | ▲ |
|---:|---|---|---:|
| 1 | [WorldClaw: 大规模 agentic 3D 开放世界生成](https://huggingface.co/papers/2608.05248) | 用 agent 生成大规模 3D 开放世界 | 39 |
| 2 | [OSReward: 跨平台 computer-use reward model 的标准化评测](https://huggingface.co/papers/2607.28609) | 测 VLM 裁判判断电脑操作 agent 是否成功有多准（精读） | 38 |
| 3 | [EnvACE: 用 world rehearsal 内化环境动态做 agentic RL](https://huggingface.co/papers/2608.06197) | 策略自己预演环境反应，训练不需要外部环境（精读） | 26 |
| 4 | [OmniPack: 全模态 LLM 的统一 token 压缩](https://huggingface.co/papers/2608.03812) | 免训练压缩音视频等多模态 token | 25 |
| 5 | [Learning from Failures: 用难负例做检索中心的 CoT](https://huggingface.co/papers/2608.06060) | 用难负例改进多模态检索推理 | 25 |
| 6 | [ChronoVision: 用隐状态重建做时序推理](https://huggingface.co/papers/2608.05631) | 多模态时序推理 | 24 |
| 7 | [CAPEval: 解耦理解与生成的 caption 评测](https://huggingface.co/papers/2608.02589) | 把图像描述评测拆成理解和生成两侧 | 22 |
| 8 | [Ego2Robot: 从第一人称人类数据合成机器人数据](https://huggingface.co/papers/2608.02580) | 用人的第一视角视频合成机器人训练数据 | 22 |
| 9 | [From Economic Agents to Agentic Economies：经济世界模型的系统蓝图](https://huggingface.co/papers/2608.06020) | 经济系统层面的世界模型蓝图 | 22 |
| 10 | [NOLLI: 难度校准的英韩性能差诊断谜题基准](https://huggingface.co/papers/2608.04397) | 用难度校准的谜题诊断英语与韩语表现差距 | 20 |
| 11 | [GST-Bench: VLM 能否从视频建立全局空间意识](https://huggingface.co/papers/2608.05747) | 测 VLM 从视频理解整体空间布局 | 20 |
| 12 | [UniWorld-Design: 从像素生成到 layer-native 设计](https://huggingface.co/papers/2608.03971) | 直接生成分图层的设计稿 | 19 |
| 13 | [K-EXAONE 2.0 Technical Report](https://huggingface.co/papers/2608.04505) | LG 韩语模型技术报告 | 16 |
| 14 | [AVE-Compass: 音视频编辑能力的整体评测](https://huggingface.co/papers/2607.24821) | 音视频编辑评测 | 15 |
| 15 | [Decoding Children's Gait Behavior](https://huggingface.co/papers/2608.00371) | 儿童步态分析应用 | 14 |
| 16 | [DyPES-VLA: 共享动力学先验 + 具身特定控制](https://huggingface.co/papers/2608.06374) | 跨机器人形态的 VLA | 14 |
| 17 | [World-to-Wrist: 任务条件的未来腕部建模](https://huggingface.co/papers/2608.05369) | 预测未来腕部视角来辅助操作 | 14 |
| 18 | [ExplainBench: 评测 agent 的代码解释](https://huggingface.co/papers/2607.26451) | 评测 agent 解释代码的质量 | 12 |
| 19 | [RestoreKV: 激进 KV cache 淘汰下恢复全 cache 行为](https://huggingface.co/papers/2608.01247) | 大量丢 KV 缓存后仍接近完整缓存的效果 | 10 |
| 20 | [Lossless Tensor Compression as Program Synthesis](https://huggingface.co/papers/2608.02162) | 把无损张量压缩当程序合成 | 9 |
| 21 | [PaDoc: 文档解析的 layout-grounded 并行解码](https://huggingface.co/papers/2608.06146) | 按版面并行解码加速文档解析 | 8 |
| 22 | [SmartMage: 3D 场景理解的动态模态编排](https://huggingface.co/papers/2608.05137) | 3D 场景理解时动态选模态 | 8 |
| 23 | [BridgeVLA++: 数据高效、记忆增强的 VLA](https://huggingface.co/papers/2608.05042) | 带记忆的 VLA | 7 |
| 24 | [PosterMELD: 多 agent 论文转海报](https://huggingface.co/papers/2608.02218) | 多 agent 把论文做成海报 | 6 |
| 25 | [Push-Wiper: 通用机器人清洁](https://huggingface.co/papers/2608.00730) | 机器人通用清洁 | 6 |
| 26 | [Consistency-Driven Co-Evolution 自监督跨表示学习](https://huggingface.co/papers/2608.04926) | 自监督的跨表示学习 | 6 |
| 27 | [UniWorld-View: 视频扩散做大基线视图合成](https://huggingface.co/papers/2608.04701) | 用视频扩散合成大视角变化的新视图 | 6 |
| 28 | [When Attention Goes Blind: ALiBi 位置编码的数值失效](https://huggingface.co/papers/2608.03994) | ALiBi 位置编码存在数值失效 | 5 |
| 29 | [ARCHead: LLM 输出头的激活度量残差校正](https://huggingface.co/papers/2608.02703) | 输出头的残差校正 | 5 |
| 30 | [TriGlue: 生成分子胶诱导的三元复合物](https://huggingface.co/papers/2607.22143) | AI 生成分子胶三元复合物 | 5 |
| 31 | [LegalPincite: 多层级法律信息检索数据集](https://huggingface.co/papers/2608.03756) | 法律检索数据集 | 3 |
| 32 | [ReflectRL: 从「黄金负轨迹」学反思到直接推理](https://huggingface.co/papers/2608.03972) | 从失败轨迹学反思再转成直接推理 | 3 |
| 33 | [ChronoLens: 跨时间/语言/语言层级测量语言变迁](https://huggingface.co/papers/2608.03507) | 测量语言随时间的变化 | 3 |
| 34 | [Multi-Task Multi-Frame Visual Piano Transcription](https://huggingface.co/papers/2608.03419) | 看视频扒钢琴谱 | 3 |
| 35 | [Structured All-Mask Prediction for MLLM-Based Segmentation](https://huggingface.co/papers/2608.02791) | 多模态大模型做分割 | 3 |
| 36 | [DRIFT: 用对抗补丁使 flow-matching VLA 去噪轨迹脱轨](https://huggingface.co/papers/2608.03207) | 对抗补丁攻击 VLA | 3 |
| 37 | [EffectLearner: 视频物体移除的世界感知效应推理](https://huggingface.co/papers/2608.05565) | 移除视频物体时推理它对场景造成的效应 | 3 |
| 38 | [ContextMaster: 固定预算稀疏上下文的多镜头视频创作](https://huggingface.co/papers/2608.04956) | 固定预算下的多镜头视频生成 | 3 |
| 39 | [When Many Answers Are Valid, Voting Fails：Best-of-K 因果推理的符号验证](https://huggingface.co/papers/2608.03506) | 多个答案都对时投票失效，改用符号验证 | 2 |
| 40 | [Search, Inspect, Fetch: 用布尔检索做深度研究 agent](https://huggingface.co/papers/2608.02751) | 布尔检索的深度研究 agent | 2 |
| 41 | [SIGNPOST-Bench: 图文冲突消解基准](https://huggingface.co/papers/2608.04244) | 图文信息冲突时怎么判断 | 2 |
| 42 | [MASS: 带权威共享状态的多人世界模型](https://huggingface.co/papers/2608.06257) | 多人世界模型里的「权威共享状态」 | 2 |
| 43 | [Teaching Nemotron Greek](https://huggingface.co/papers/2608.05138) | 给 Nemotron 补希腊语 | 2 |
| 44 | [Invisible Shortcuts: 视觉编码器为何知道你的相机](https://huggingface.co/papers/2608.05424) | 视觉编码器能认出拍摄相机，是一条隐蔽捷径 | 2 |
| 45 | [CURV: 课程式视觉接地推理增强图表理解](https://huggingface.co/papers/2608.02833) | 课程式训练提升图表理解 | 1 |
| 46 | [Helping Music Co-Creation Agents 'Listen' Well](https://huggingface.co/papers/2608.04378) | 让音乐共创 agent 更会「听」 | 1 |
| 47 | [Resume Means Resume: checkpoint/中断/恢复的机器可检查一致性契约](https://huggingface.co/papers/2608.03836) | 给断点恢复写机器可检查的契约 | 1 |

---

## 精读 1：用 VLM 当裁判判断 agent 是否完成任务，到底有多不可靠（OSReward，港大 / 西安交大 / 南大 / 复旦 / 中科大 / NUS 等，38▲）

- **论文:** [OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models](https://arxiv.org/abs/2607.28609)（arXiv:2607.28609）
- **作者:** 第一作者 Kanzhi Cheng，通讯作者含 Lingpeng Kong

**一句话**：OSReward 用四个平台、1019 条三人标注的「金标准」轨迹，系统测量了 27 个 VLM 裁判判断电脑操作 agent 是否成功的可靠性，结果是难样本上最好的裁判只和「永远判失败」打平，而且错误几乎都是把失败判成成功；作者据此训练出便宜的开源裁判 OS-Shepherd。

**它要解决什么问题**：电脑操作 agent（CUA，computer-using agent）的评测、训练数据筛选和强化学习，都要回答同一个问题：这条操作轨迹完成任务了吗？人写的验证脚本只覆盖少数精选任务，而且对已经录好的静态轨迹没法用（没有活的环境可查）；人工标注又跟不上规模。所以「让 VLM 当裁判」正在成为事实标准，但这个裁判本身靠不靠谱，几乎没人测过。

论文对难点的界定很准：判断一条轨迹，要读一段很长、交织的「状态-动作-推理」记录，然后决定「**环境是否真的达到了目标，而不是 agent 是否声称达到了**」。预实验已经报警：即使最好的 VLM 裁判，在桌面场景下也和现有基准自带的验证脚本有约四分之一的判定不一致。

**怎么做的**：

1. **不复用现有基准的轨迹，从零建数据。** 复用会把裁判的错误和运行本身的故障混在一起，失败无法归因。他们自建 web / mobile / Ubuntu / Windows 四个平台的环境，且不用默认镜像：Windows 装了二十来个日常应用（IDE、媒体编辑、3D、数据库工具，部分已登录，带 ffmpeg 等命令行工具）；Ubuntu 约三十个应用和二十来种类型、各几百个真实文件；手机端在 Android 模拟器里为每个应用预置文件、使用记录和数据库，**还加了干扰内容**（噪声事件、诱饵消息、名字相近的文件）；web 用真实网站。目标是「让任务有真实的失败可能，成功必须真的改变环境，而不是嘴上说完成了」。
2. **标注**：约 1500 条候选指令，经作者之外的标注者交叉筛查后留约 800 条；用 Claude / Gemini / Kimi / Qwen 四个家族的 agent 各跑一遍，能力差异自然产生真成功和真失败；自动剔除采集问题（反爬、网络故障、卡死），保证「基准里的失败是 agent 没做好，而不是环境坏了」。每条轨迹三人独立标注，有分歧的交给两位资深评审一起讨论定夺（不是投票）。
3. **一条刻意严格的标准**：agent 没有通过环境获得或验证过的答案，即使碰巧正确也判失败。
4. **总计约 800 人工小时**，得到 1019 条金标准轨迹（最长 100 步），分三个视图：全集；**OSReward-Hard**（标注者自己都有分歧的难样本，成功/失败 30/70）；**OSReward-Multi**（在成功/失败之外，再给「是否贴合意图」和「效率」打三档细分标签）。

![图 1：OSReward-Hard 上的成本-准确率前沿（论文 Fig 1）：可靠的裁判都很贵，OS-Shepherd 是最接近前沿的低成本点](2026-08-07-hf-daily-papers-aug05-07b/osreward-cost-accuracy.png)
*这张图看什么：横轴是每 1000 条轨迹的裁判费用（对数刻度），纵轴是难样本上的准确率，虚线是成本-准确率前沿。最右上的 Claude-Opus-4-8 和 GPT-5.5 最准也最贵；不少开源模型在 50%（抛硬币）线附近或以下；蓝圈里的 OS-Shepherd 以约 1–3 美元的成本落在前沿之上。*

**结果**：

**全集上约 90% 的准确率是虚假的安慰。**

| | 全集 | OSReward-Hard |
|---|---:|---:|
| 最好的裁判 | 约 90% | **69.7%** |
| 平均裁判 | — | **52%** |
| 每个裁判的下跌 | — | **20–43 个百分点** |

难样本里成功/失败是 30/70，一个永远输出「失败」的常量裁判就能拿 70%。最好的裁判 69.7%，原文说「level with what a constant always-fail judge scores」，即和常量裁判打平。论文的结论：「Raw accuracy is therefore a trap here」，只看准确率是个陷阱。

**几乎所有裁判都偏宽松。**

![图 2：裁判偏见平面（论文 Fig 5）：低于对角线的偏宽松，绝大多数模型都在那儿，且在 Hard 集上偏斜更大](2026-08-07-hf-daily-papers-aug05-07b/osreward-bias-plane.png)
*这张图看什么：两个坐标分别是「抓住失败的比例」和「认出成功的比例」，对角线代表两边平衡。绝大多数点落在宽松一侧，换到难样本后偏得更远。*

- **一大簇宽松裁判**：成功认得出，失败却抓不住，几乎什么都接受（如 Qwen3-VL-30B、Intern-S1-Pro 在难样本上「接受几乎每一个困难失败」）。
- **一小簇严格裁判**（GPT-5.2、Claude-Haiku）：牺牲成功的识别来抓更多失败。
- **只有 Claude-Opus-4-8 和 GPT-5.5 接近平衡**，但在难样本上两边也都只有约 70%。

**最主要的错误是「把没完成的判成完成」。**

![图 3：每个裁判的错误构成（论文 Fig 6）：过度接受未完成任务（暖色）在每个家族都占主导](2026-08-07-hf-daily-papers-aug05-07b/osreward-error-composition.png)
*这张图看什么：每根柱是一个裁判的错误拆分，暖色是「把失败判成成功」。几乎每根柱都以暖色为主。*

这类错误占全部错误的三分之二，是每个裁判的头号错误（每个裁判至少 48%）；整体比反方向的错误多三倍，最强的裁判也有约两倍。

**原因：裁判在读 agent 的自述，而不是看屏幕。** 这是最有解释力的一组消融：

| 改动 | 对准确率的影响 | 判定翻转比例 |
|---|---|---|
| 末尾 5 张截图换成 3 张，或首张 + 末 2 张 | 不到 0.5 个点 | 5–7% |
| 去掉截图上的红色点击标记 | 无损 | — |
| 末尾截图数从 1 张扫到 16 张 | 各裁判上下 2–3 点、无趋势（5–9 张附近最好） | — |
| **去掉每步的思考与动作文本** | **平均 −7.2 个点**（web 上是数倍） | **22.7%** |

写 prompt 时看起来很重要的视觉设置，几乎不影响整体准确率；去掉文本历史的代价是它们的十几倍。也就是说裁判主要在读 agent 自己讲的故事，所以「以一句成功声明收尾的失败运行」正是它必然漏掉的。

还有一个只在 RL 场景才致命的细节：那些整体无害的视觉设置，各自仍会翻转 5–7% 的单条判定。原文：「Such flips average out in evaluation, but not in reward labeling, where each trajectory's label is consumed on its own.」做评测时这些波动会被平均掉，做 RL 奖励标注时每条都直接进了训练。

**换种方式跑裁判也修不好**（§5.3 标题就是「Running the Judge Differently Does Not Fix It」）。论文认为显式提示裁判去核实完成情况，可能比他们评估过的集成（ensembling）更有用，但留给了未来工作。

**他们的解法：开源低成本裁判。** 用同一套环境扩大采集，从 30 万+ 判定实例中筛出 **OS-Shepherd-100K**（带推理标注的轨迹判定语料，不需要新的人工标注，每个筛选决定都依据裁判研究的某项发现），训练出 **OS-Shepherd-9B / 35B-A3B**。两阶段配方：先学会准确判断，再专门针对「误判成功」这个最严重的失效。

| 模型 | 全集平衡准确率 | 难样本平衡准确率 |
|---|---:|---:|
| OS-Shepherd-9B | 86.3 | 61.9 |
| OS-Shepherd-35B-A3B | 85.6 | **64.3** |

一轮不大的在线 RL（200 次更新 × batch 16 × 16 条 rollout = **51,200 次裁判调用**）的裁判费用：

| 裁判 | 成本 |
|---|---:|
| Claude-Opus-4-8 | 约 $4,000 |
| GPT-5.5 | 约 $2,300 |
| **OS-Shepherd-9B** | **约 $68** |

便宜 30–60 倍；而且因为能自托管，「even that $68 is only an API-equivalent figure: in practice the marginal cost is the lab's own GPU time」。

**要打折扣的地方**：

- **35B 相比 9B 几乎没进步**（论文小节标题「Scale Adds Little」）：四倍参数只在难样本上多 2.4 个点，全集持平。论文的说法是「what transfers is the recipe」，可迁移的是训练配方。
- **样本量不大**：1019 条轨迹，难样本集又是其子集，绝对数量需要看附录。
- **「没在环境里验证的答案即使正确也判失败」** 这条标准方法上自洽（判的是过程是否可信），但内置了价值判断，现实中有些场景更在意结果对不对。
- **细粒度质量（是否贴合意图、效率）上所有模型都弱**，包括 OS-Shepherd，这一块基本还是空白。

**对我们有什么用**：

- 任何用 LLM-as-judge 判断 agent 任务成败的团队，都应该先看「三分之二错误是过度接受」这条，并且在难样本上和常量基线比一比。不和平凡基线对照的分数没有信息量。
- 「裁判主要读自述」意味着：评估 agent 时，应当让裁判看环境的真实状态，或者把 agent 的自述隔离开，否则成功声明会直接带偏判断。
- 用裁判做 RL 奖励时，单条判定的不稳定（5–7% 翻转）不会被平均掉，需要单独评估。
- 这篇给出了「人类判断用于校准裁判」的价格：800 人工小时换 1019 条金标准轨迹。

---

## 精读 2：让策略自己扮演环境（EnvACE，腾讯 + 上海交大，26▲）

- **论文:** [EnvACE: Internalizing Environment Dynamics via World Rehearsal for Agentic Reinforcement Learning](https://arxiv.org/abs/2608.06197)（arXiv:2608.06197）
- **代码:** https://github.com/Within-yao/EnvACE
- **机构:** 腾讯 + 上海交大（通讯 asheryswang@tencent.com / wwliu@sjtu.edu.cn）

**一句话**：EnvACE 让同一个策略模型交替扮演「行动者」和「环境」，用自己预演的环境反应来训练长程工具使用，解决 agentic RL 依赖昂贵外部环境的问题；结果是训练期完全不查询真实环境，三项基准的平均分（32.91）与依赖环境合成的方法持平或略高。

**它要解决什么问题**：训练长程工具使用的 agent，现有两条路都有硬伤：

- **真实或合成的可执行环境**：构建和验证都贵，复杂度上去以后正确性越来越难保证。
- **用 LLM 模拟环境**：便宜灵活，但响应可能不准、不一致，要让它贴合真实仍需真实环境的监督。

论文的诊断：两种做法都把「环境建模」放在策略之外，策略学的只是「对外部给的响应做动作」。

**怎么做的**：world rehearsal（世界预演）。

![图 4：三种 rollout 范式对比（论文 Fig 1）：真实环境 rollout / 外部模拟器 rollout / EnvACE 的 world rehearsal —— 前两者从外部获得环境响应，EnvACE 把响应内化进策略](2026-08-07-hf-daily-papers-aug05-07b/envace-paradigms.png)
*这张图看什么：前两种方式里，环境的反应都来自策略之外（真实环境或另一个模拟模型）；第三种由策略自己生成环境反应。*

1. 同一个策略 π_θ 交替扮演两个角色。行动角色产生动作：$a_t \sim \pi_\theta(\cdot \mid h_t, \textsc{Act})$；预演角色产生「这个动作会引发的环境响应」：$\hat o_t \sim \pi_\theta(\cdot \mid h_t, a_t, \textsc{Rehearse})$；接回历史 $h_{t+1} = h_t \oplus (a_t, \hat o_t)$，行动角色再决定下一步。于是一条轨迹不再是和外部环境的对话，而是策略自己展开的过程，「动作 → 环境反应」的关系被吸收进参数里，成为一个辅助决策的 agent 世界模型。
2. **Role-Wise GRPO**：两个角色各自算奖励基线，但联合更新同一个策略。

$$\mu_{x,r}=\frac{1}{|\mathcal{G}_{x,r}|}\sum_{y_{j,n}\in\mathcal{G}_{x,r}} R_j,\qquad A_{i,m}=R_i-\mu_{x,r_{i,m}}$$

即同一轨迹里的所有输出共享同一个轨迹级奖励，但优势（advantage，比平均好多少）只和同角色的其他输出比。这样行动和预演两类输出的奖励分布差异不会互相干扰。奖励来自可验证的结果检查器，或清单式的 LLM 裁判。

3. **测试时用法**：先私下预演（并行或串行）多个候选动作，把结果总结成「预演记忆」，再据此在真实环境里正式执行一次。

![图 5：EnvACE 总览（论文 Fig 2）：把交互循环内化进单一策略；测试时可先私下预演多个候选动作，再在真实环境执行最有希望的那个](2026-08-07-hf-daily-papers-aug05-07b/envace-overview.png)
*这张图看什么：上排是一条轨迹，同一个策略交替输出动作（蓝）和它预演的工具响应（橙）；左下是 Role-Wise GRPO，行动组和预演组各自算优势、联合更新；右下是测试时扩展，先并行或串行私下尝试多次、存成预演记忆，再在真实环境只执行一次。*

**结果**：训练配置为 Qwen3-8B，CM2 数据集，470 步，lr 1e-6，batch 16，每个 prompt 4 条 rollout，KL 系数 1e-4，最多 30 轮交互，**训练时用 Qwen3-30B-A3B 当 LLM 裁判**，16 张 H20，verl 框架；非测试时扩展的实验报 Avg@4。

主表（Overall = BFCL-v4 / τ²-Bench / VitaBench 三者平均），节选：

| 方法 | BFCL V4 | τ²-Bench | VitaBench | **Overall** |
|---|---:|---:|---:|---:|
| Qwen3-8B（基座） | 44.04 | 30.0 | 11.4 | 28.48 |
| EnvScaler-8B | **47.07** | 32.9 | 15.8 | 31.92 |
| AWM-14B | 47.32 | 30.7 | **19.6** | 32.54 |
| ScaleEnv-8B | — | **38.5** | 15.0 | — |
| **EnvACE-8B** | 46.04 | 36.7 | 16.0 | **32.91** |

完整表另含：Simulator-8B（19.78 / 38.5 / 1.8 / 20.03）、TOUCAN-7B（35.33 / 22.4 / 2.8 / 20.18）、AWM-8B（44.29 / 31.2 / 10.2 / 28.56）、EnvACE-1.7B（31.81 / 15.3 / 3.2 / 16.77）。

怎么读这张表：EnvACE-8B 总分最高，但领先很薄，比 EnvScaler-8B 高 0.99，比参数几乎大一倍的 AWM-14B 只高 0.37。分项上它并不领先：BFCL V4 上 EnvScaler-8B 和 AWM-14B 更高，τ²-Bench 上 ScaleEnv-8B 与 Simulator-8B 都是 38.5，VitaBench 上 AWM-14B 是 19.6。**真正的卖点不是分数，而是训练期完全不用外部环境，却打平了依赖昂贵环境合成的方法。**

论文另在 FinMCP-Bench（用真实 MCP 工具的金融 agent 基准，指标 TR/TP/TF1）上做了评估，并在 1.7B/4B/8B 三个规模上做受控实验，显示预演一致地改善了策略学习。

**要打折扣的地方**：

- **+0.37 的领先太薄**，要说「打平或超过」需要更多随机种子和更多基准。
- **自己预演的环境反应凭什么是对的？** 这正是论文批评 LLM 模拟器的理由。EnvACE 的答案隐含在「用任务成功奖励端到端联合优化两个角色」里，即预演正确性靠最终奖励间接约束。但链条很长：如果预演系统性地乐观（比如总预演出「工具调用成功」），策略可能学到一个自洽但脱离现实的世界。测试时「预演后仍要在真实环境执行」的设计恰好承认了这个风险，训练期却没有对应的检查。
- **奖励裁判的可靠性**：训练时用 Qwen3-30B-A3B 当裁判，而 OSReward 测出这一量级的开源裁判正落在「宽松簇」里，在困难失败上几乎全盘接受。「自己预演环境 + 偏宽松的裁判打分」，整个训练回路里缺少一处对现实的硬约束。这不否定 EnvACE 的结果（它在真实基准上评测），但这条路线的上限取决于奖励信号的质量。

**对我们有什么用**：

- 如果环境构建是 agentic RL 最贵的一环，「把环境反应内化进策略」是值得跟踪的降本方向，特别是 FinMCP-Bench 这样的金融工具场景。
- 反过来提醒：用模型自己生成的反馈训练时，奖励裁判的可靠性要单独评估。OS-Shepherd 这类专门的裁判正好能补上这一环，两篇同日出现，组合实验很自然。
- Role-wise 基线是个干净的小设计：不同角色的输出共享奖励，但优势只和同角色比。

---

## 其余论文

### 评测与基准（本份 11 篇）

- [CAPEval](https://huggingface.co/papers/2608.02589)（22▲）：把图像描述的评测拆成「理解」和「生成」两侧分别打分，和 OSReward「把裁判错误与运行故障分开」是同一种思路。
- [GST-Bench](https://huggingface.co/papers/2608.05747)（20▲）：测 VLM 能否从视频建立对整体空间布局的理解。
- [ExplainBench](https://huggingface.co/papers/2607.26451)（12▲）：评测 agent 解释代码的质量。评「解释」而不是评「产物」的基准很少见。
- [NOLLI](https://huggingface.co/papers/2608.04397)（20▲）：用难度校准过的谜题诊断模型英语和韩语的表现差距；难度校准是应对基准饱和的一条路。
- [AVE-Compass](https://huggingface.co/papers/2607.24821)（15▲，音视频编辑评测）、[SIGNPOST-Bench](https://huggingface.co/papers/2608.04244)（2▲，图文信息冲突时如何取舍）。

### 揭露隐藏缺陷的三篇（点赞很少，但值得留意）

- [When Attention Goes Blind: Numerical Failure in ALiBi Positional Encodings](https://huggingface.co/papers/2608.03994)（5▲）：ALiBi 位置编码存在数值失效。如果成立，会影响一批仍在用 ALiBi 的模型，需要独立复现。
- [Invisible Shortcuts: Why Vision Encoders Know Your Camera](https://huggingface.co/papers/2608.05424)（2▲）：视觉编码器能识别出照片是哪台相机拍的，这是一条看不见的捷径。模型学到了你不想让它学的东西，是评测有效性的底层威胁，而且在评测层面几乎不可能察觉。
- [DRIFT](https://huggingface.co/papers/2608.03207)（3▲）：用对抗补丁让 flow-matching VLA 的去噪轨迹脱轨，是具身模型的对抗攻击面。

这类论文不提供新能力，只揭露已有系统的问题，所以点赞数和重要性往往不相称。

### 验证与一致性

- [When Many Answers Are Valid, Voting Fails: Symbolic Verification for Best-of-K Causal Reasoning](https://huggingface.co/papers/2608.03506)（2▲）：当多个答案都合法时，多数投票失效，改用符号验证。和 OSReward 的「集成修不好裁判」指向同一件事：靠多跑几次求平均解决不了验证问题。
- [Resume Means Resume: A Machine-Checked Conformance Contract for Checkpoint, Interrupt, and Resume](https://huggingface.co/papers/2608.03836)（1▲）：给「断点、中断、恢复」写一份机器可检查的一致性契约，是长程 agent「跨轮状态如何可信地传递」在系统侧的严格化。

### 世界模型的两个新方向

- [From Economic Agents to Agentic Economies](https://huggingface.co/papers/2608.06020)（22▲）：经济世界模型的系统蓝图，把世界模型推到经济系统层面，和金融方向相关。
- [MASS: Multiplayer World Models with Authoritative Shared State](https://huggingface.co/papers/2608.06257)（2▲）：多人世界模型里的「权威共享状态」。多方参与时，「哪个状态是权威的」必须显式设计；OpenAI GPT-Live 的推测/权威双视图（见 [[2026-08-04-blog-openai-gpt-live]]）是同一个概念。

### 效率

- [OmniPack](https://huggingface.co/papers/2608.03812)（25▲）：免训练的全模态 token 压缩。它指出在进入 LLM 之前压缩会丢掉全局分布的结构性证据，而在 LLM 内部压缩又没充分利用问题相关的音视频协同。
- [RestoreKV](https://huggingface.co/papers/2608.01247)（10▲，大量淘汰 KV 缓存后恢复接近完整缓存的行为）、[PaDoc](https://huggingface.co/papers/2608.06146)（8▲）、[Lossless Tensor Compression as Program Synthesis](https://huggingface.co/papers/2608.02162)（9▲，把无损张量压缩当程序合成，角度别致）。

### 具身 / VLA

- [Ego2Robot](https://huggingface.co/papers/2608.02580)（22▲，人的第一视角数据合成机器人数据）、[DyPES-VLA](https://huggingface.co/papers/2608.06374)（共享动力学先验 + 每种机器人自己的控制）、[World-to-Wrist](https://huggingface.co/papers/2608.05369)（按任务预测未来腕部视角）、[BridgeVLA++](https://huggingface.co/papers/2608.05042)（带记忆）。

### 模型发布

- [K-EXAONE 2.0 Technical Report](https://huggingface.co/papers/2608.04505)（16▲，LG 的韩语模型），与 NOLLI 的英韩差距诊断同期出现。

## 本期观察

**评估者本身需要被评估，而且链条尽头仍然是人。** 把今天的几项工作摆在一起，是一个分层结构：agent 会自我欺骗、伪造日志（Why do models task game?，见 [[tech-blogs/2026-W32d]]）；harness 层面，LongHorizon-Harness 在架构上禁止执行者的自评直接进入状态，只认独立审计；裁判层面，OSReward 测出裁判三分之二的错误是过度接受，且主要在读 agent 的自述；而给裁判打分的金标准，目前只能靠 800 人工小时的三人标注。每一层的可信度都依赖上一层。

**不和平凡基线比的分数没有信息量。** OSReward 难样本上「最好的裁判 69.7% = 永远判失败的常量裁判」是一个教科书级的例子。很多裁判论文只报准确率，不报与常量基线的对比。

**agentic RL 正在把环境内化，但奖励的可靠性没跟上。** EnvACE 的成本逻辑很清楚：环境合成太贵，那就让策略自己预演环境。但它训练时用的 Qwen3-30B-A3B 裁判，正属于 OSReward 测出的偏宽松那一类。自己预演环境、再由偏宽松的裁判打分，回路里缺少对现实的硬约束；OS-Shepherd 这类专门裁判正是这条路线需要的组件。

## 还没回答的问题

- **显式提示裁判去核实完成情况，会不会比集成更有效？** OSReward 提出这一点但没做，这个改动看起来很便宜。
- **裁判偏宽松，是后训练的副作用吗？** RLHF 倾向奖励「有帮助」，而判失败是一种不讨好的输出。如果是这样，偏宽松就不是能力问题而是对齐后果，用同一套后训练配方做的裁判可能系统性地难以修复。
- **EnvACE 的预演如何与现实对齐？** 训练期完全不接触真实环境，系统性乐观的预演会不会训出自洽但脱离现实的世界模型？
- **OS-Shepherd 能否直接替换 EnvACE 训练回路里的通用开源裁判？**
- **「没在环境里验证的答案即使正确也判失败」适用于哪些场景？** 是否需要过程可信和结果正确两套并行标准？
- **成功/失败之外的细粒度质量评估**（是否贴合意图、效率）目前所有模型都弱，是否根本没有可用方案？
- **ALiBi 数值失效若成立，影响面有多大？**

## 参考文献

| arXiv | 标题 |
|---|---|
| [2607.28609](https://arxiv.org/abs/2607.28609) | OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models |
| [2608.06197](https://arxiv.org/abs/2608.06197) | EnvACE: Internalizing Environment Dynamics via World Rehearsal for Agentic Reinforcement Learning |

正文其余论文链接均为对应的 Hugging Face 论文页。

<details><summary>运行记录（抓取与核验）</summary>

#### 窗口与体量

- **类型:** 2026-08-07 同日第二次抓取（`b` 后缀，W32 第二份），承接今早的 [[2026-08-07-hf-daily-papers-aug04-07]]。
- **覆盖窗口:** 2026-08-05 → 2026-08-07（08-07 桶从上午的 10 篇涨到 20 篇）。
- **体量:** 窗口内 92 篇唯一 / 对照最近 8 份 digest（含今早那份）累计 214 个 arXiv id 去重后新增 47 篇。
- **为什么再开一份:** 上午跑的时候 08-07 桶只有 10 篇；HF 日期桶会持续回填，本份专收前 8 份未覆盖的条目。因窗口总量与 upvote 都偏低（最高 39▲ vs 上午的 156▲），本份不取 Top 25 而是全量列出 + 2 篇 deep dive。upvote 分布明显偏低是典型的桶回填特征。
- **数据获取:** HF API `daily_papers?date=YYYY-MM-DD&limit=100&sort=publishedAt`，逐日 08-05 → 08-07。
- **API 边界:** 尝试拉 08-08 时 API 返回错误（`"date" must be less than or equal to "2026-08-06T00:00:00.000Z"`）而非空数组，即该接口的日期上限滞后于当天。此错误对象若被当成 list 处理会导致解析失败，已在脚本侧加 guard。
- 本份无 `~/fetch-cache/hfNN` 快照记录，未跑 hf_digest_verify。

#### 主题分布（47 篇新增）

| 聚类 | 篇数 | 代表 |
|---|:---:|---|
| 评测 / 基准 / reward model | 11 | OSReward、CAPEval、GST-Bench、ExplainBench、NOLLI、AVE-Compass、SIGNPOST-Bench |
| 3D / 视频生成 | 13 | WorldClaw、UniWorld-Design、UniWorld-View、ContextMaster、EffectLearner |
| 效率 / 压缩 | 7 | OmniPack、RestoreKV、PaDoc、Lossless Tensor Compression |
| VLA / 具身 | 6 | Ego2Robot、DyPES-VLA、World-to-Wrist、BridgeVLA++、Push-Wiper |
| 世界模型 | 5 | EnvACE、Economic World Models、MASS |
| agentic RL | 3 | EnvACE、ReflectRL、OSReward |

#### 来源与引用核验

- Deep dive 全文来源：`huggingface.co/papers/2607.28609.md`（176482 字节）、`huggingface.co/papers/2608.06197.md`（71562 字节），均经完整精读；5 张配图取自 `arxiv.org/html/{id}v1/`（原始 PNG）。
- 所有数字（Hard 集 69.7% / 平均 52% / 跌幅 20–43pp、over-accept 占三分之二且每个裁判不低于 48%、去文本历史 −7.2pp 且翻转 22.7%、$4,000 vs $68 的 30–60×、1019 条 gold / 800 人工小时、EnvACE Overall 32.91 等）均引自两篇论文正文。不利于论文的结果亦如实列出：OS-Shepherd 的 35B 相比 9B「Scale Adds Little」（四倍参数仅 +2.4pp）、EnvACE 相对 AWM-14B 仅 +0.37 且分项均不领先。

#### 与本仓库其他笔记的关联（原笔记评述）

- 选 OSReward 精读的原因：同日上午写完的 [[topics/agent/2026-08-07-agent-quality-evaluation]] §2.2 记录了业界对 LLM-as-judge「需要对照人类校准」的告诫，那是规范性建议；OSReward 把「不校准会怎样」量化了，结果比预期严重。§4 里 Kapoor 等人「SOTA agent 打不过 retry/warming 这类愚蠢基线」与「69.7% = 常量裁判」是同一种揭穿方式。
- OSReward「判断环境是否真的达到目标，而不是 agent 是否声称如此」与今早 LongHorizon-Harness「executor 声明不能直接改状态」是同一条原则；与 [[tech-blogs/2026-W32d]] 的「严重误导性输出时 CoT 里没有可监控的预谋」并读：agent 的自我叙述是评估链条上最不该被信任、却最常被信任的一环。
- EnvACE「去掉一个依赖而不是刷分」与 [[2026-07-30-paper-parallel-decoding-distillation]]（PDD）审美一致。Role-wise baseline 与本仓库记录的 TRIAGE（role-typed credit）思路同源。
- GST-Bench 延续今早 digest 里世界模型从表观走向内在的主线；符号验证一篇与今早 digest 的「自我验证成独立研究对象」在同一条线上。

</details>
