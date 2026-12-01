# HF Daily Papers：11/27 ~ 12/01（周二首跑）

> **Date**: 2026-12-01 · **Tags**: #hf-daily-papers #harness #on-policy-distillation #RSI #world-model #evaluation

## Context

- **运行**：12-01 07:57 UTC systemd `digest-hf-am` 触发（周二当日首跑）。⚠️ cron prompt 写的「上一份 09-15 `sep15d`、空缺十周」已过时：`runlog.py check` 无空缺报出，上一份是 11-30 晚跑 `nov30b`（快照 `hf54`，17:42），本份按正常日更处理。
- **读取时刻与快照**：5 个桶（11-27 ~ 12-01）读取于 **12-01 07:58 UTC**，快照 `~/fetch-cache/hf55/`；基线 `hf54`（11-30 17:42）。11-26 桶按五桶惯例滑出。
- **桶读数**：11-27 22→22 · 11-28 `[]` · 11-29 `[]` · **11-30 61→74（隔夜 +13）** · **12-01 首读 49** · 消失 0、跨桶移动 0。
- **抓取前预测（写在 `hf55/PREDICTION.txt`，07:58 写下、早于抓取）**：

| 量 | 预测 | 实测 | 判定 |
|---|---|---|---|
| 11-30 桶 | 点 66，[61,80] | 74 | ✅ 区间内，点估计偏低 |
| 12-01 桶首读 | 点 20，[3,45] | **49** | ❌ 落在区间外（但未到「>50 即错」那条线） |
| A（新 id） | 点 26，[8,55] | **62** | ❌ 被证伪 |
| 消失 | 0–2 | 0 | ✅ |
| 12-01 桶 arXiv 日期 | 多数 ≤11-28 | 30/49 ≤11-28、**0 篇是 12-01** | ✅ |
| 11-27~29 桶 | 不变 ±1 | 不变 | ✅ |

  - ⚠️ 两个被证伪的量同一方向（偏低），原因可指名：我拿的参照是 11-30 周一早上的 33 与感恩节周的小增量，而**周二早上的桶装的是周一下午到夜里的整批策展**（12-01 桶 49 篇里 14 篇 arXiv 日期 11-30、9 篇 11-27、8 篇 11-28，一篇都不是 12-01）＝ 又一次「拿受上游行为影响的量去推下一个读数」。
  - ⭐ 隔夜增量记一笔（短窗口读数无论大小都记）：11-30 桶 17:42 → 07:58（14.3h）+13。
- **去重**：窗口唯一 **145**；**A = 62 / B = 62 / B − A = 0 / A∖B = 0**。`A = B` 是**成因①**：昨天两份 digest 已把 11-27 与 11-30 桶的 82+61 篇逐条引用完（B 的对照集按「覆盖过窗口内哪些桶」选：11-25 ~ 11-30 全部 hf digest），故这个相等携带「上一份覆盖率 100%」的信息，不是由构造决定的。A 的来源：11-30 桶新增 13 + 12-01 桶 49。
- **选取**：62 篇里取 upvote Top 25 ＋ 编辑增补 9（主线相关、upvote 低：RSI / harness 迁移 / OPD 三篇 / 多 harness 评测 / 权重空间编程审计 / 流式 VLM / agent 演化综述 / 工具调用偏好数据）＝ **34 篇入库**。
- **项目/单位聚合**（grep 作者列表，排除 Xin Li / Chi Zhang 这类高频同名）：
  - **HUST Vision Lab（Wenyu Liu + Xinggang Wang）两篇**：MeT（65▲，本窗口并列第一）与 TransHarness（3▲，本份 deep dive 1）＝ 同一实验室、方向完全不同（视觉记忆架构 vs coding-agent harness）。
  - **Chunhua Shen 组两篇**：EmbodiedBrain（3D 视觉 harness）与 Sharing Corrections（机器人动作编辑），另与 11-24 桶的 `2611.32016` 共作者。
  - **Xipeng Qiu 组**：ZETA（GTA V 游戏 agent）与 RxnPFN（化学反应性质）。
  - **Chen Change Loy 组**：Mundo，与已覆盖的 `2611.35690` 共作者。
  - **Sony（Mitsufuji）**：ThinkerBell，与已覆盖 `2611.35465` 共作者。
  - ⟹ 本窗口「harness」进标题 4 篇（TransHarness / EmbodiedBrain / MultiVerse / AAAWorld 比较五个 harness）来自 **4 个独立单位**。

## 论文总览表（34 篇）

| # | 论文 | ▲ | 桶 | arXiv |
|---|---|---|---|---|
| 1 | [Eidetic Code World Model](https://huggingface.co/papers/2611.28878) | 65 | 12-01 | 11-21 |
| 2 | [Native Scalable Memory Models with Transformers](https://huggingface.co/papers/2611.37432) | 65 | 12-01 | 11-27 |
| 3 | [MarrBench: Can Multimodal Agents Solve Classic Vision Tasks?](https://huggingface.co/papers/2611.38006) | 51 | 12-01 | 11-22 |
| 4 | [LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?](https://huggingface.co/papers/2611.34821) | 50 | 12-01 | 11-25 |
| 5 | [EmbodiedExploreGym](https://huggingface.co/papers/2611.36464) | 49 | 12-01 | 11-26 |
| 6 | [Skill-Venus: Towards Agent-Oriented Skill Search](https://huggingface.co/papers/2611.38132) | 47 | 12-01 | 11-27 |
| 7 | [Mundo: Towards Customizable World Models](https://huggingface.co/papers/2611.37932) | 38 | 12-01 | 11-27 |
| 8 | [AAAWorld: How Far Are We From Generating AAA Games With a Single Prompt?](https://huggingface.co/papers/2611.38800) | 29 | 12-01 | 11-28 |
| 9 | [Bowerbird](https://huggingface.co/papers/2611.37943) | 27 | 12-01 | 11-27 |
| 10 | [ZETA](https://huggingface.co/papers/2611.36517) | 27 | 12-01 | 11-26 |
| 11 | [DriveStreamBench](https://huggingface.co/papers/2611.40972) | 22 | 12-01 | 11-30 |
| 12 | [LiT: Towards Efficient Training for Continual Learning Intelligence](https://huggingface.co/papers/2611.41224) | 20 | 12-01 | 11-30 |
| 13 | [EmbodiedBrain: 3D Visual Harness for Embodied Agents](https://huggingface.co/papers/2611.39655) | 18 | 12-01 | 11-29 |
| 14 | [PAN 2](https://huggingface.co/papers/2611.38268) | 17 | 12-01 | 11-27 |
| 15 | [Youtu-VL 2.0](https://huggingface.co/papers/2611.40926) | 15 | 12-01 | 11-30 |
| 16 | [RoboRecast](https://huggingface.co/papers/2611.32622) | 14 | 12-01 | 11-24 |
| 17 | [Mining and Simulating Engineer Workflows for Agentic CAD Modeling](https://huggingface.co/papers/2611.38444) | 12 | 11-30 | 11-28 |
| 18 | [ThinkerBell](https://huggingface.co/papers/2611.40295) | 12 | 12-01 | 11-30 |
| 19 | [Verifying Visual Claims Step by Step for On-Policy Distillation](https://huggingface.co/papers/2611.35321) | 12 | 11-30 | 11-25 |
| 20 | [Edits Without Abilities](https://huggingface.co/papers/2611.39858) | 11 | 12-01 | 11-29 |
| 21 | [Real2Worlds2Real](https://huggingface.co/papers/2611.31098) | 11 | 12-01 | 11-23 |
| 22 | [FrontierVideo](https://huggingface.co/papers/2611.39988) | 10 | 12-01 | 11-29 |
| 23 | [IrisMix](https://huggingface.co/papers/2611.35956) | 9 | 12-01 | 11-26 |
| 24 | [Kiln](https://huggingface.co/papers/2611.37349) | 9 | 12-01 | 11-27 |
| 25 | [EnRealWorld: 4D World Creation as Agentic Engineering](https://huggingface.co/papers/2611.36327) | 9 | 11-30 | 11-26 |
| 26 | [Pushing the Error Frontier](https://huggingface.co/papers/2611.40408) | 6 | 12-01 | 11-30 |
| 27 | [Progress-Aware On-Policy Distillation for Multimodal Agents](https://huggingface.co/papers/2611.40952) | 4 | 12-01 | 11-30 |
| 28 | [TOUMAII](https://huggingface.co/papers/2611.26722) | 4 | 11-30 | 11-19 |
| 29 | ⭐ [TransHarness](https://huggingface.co/papers/2611.33757) | 3 | 12-01 | 11-25 |
| 30 | ⭐ [Privileged Teachers Were Never About Teaching Knowledge](https://huggingface.co/papers/2611.38946) | 2 | 12-01 | 11-28 |
| 31 | [MultiVerse](https://huggingface.co/papers/2611.37957) | 2 | 11-30 | 11-27 |
| 32 | [Streaming Tax](https://huggingface.co/papers/2611.33474) | 1 | 11-30 | 11-24 |
| 33 | [Steering Out of the Loop](https://huggingface.co/papers/2611.38097) | 0 | 12-01 | 11-26 |
| 34 | [Metacognitive Unison Self-Evolution](https://huggingface.co/papers/2611.38731) | 0 | 12-01 | 11-28 |

（▲ 为 07:58 快照值；1–25 为 upvote 排序，26–34 为编辑增补。两篇 deep dive 都在 upvote 后三分之一 ＝ 「upvote 与相关性弱相关」又一次。）

## 分主题详解

### 一、harness：迁移、评测与「跨 harness 平均几乎没差」

- **[TransHarness](https://huggingface.co/papers/2611.33757)**（3▲）——见 Deep Dive 1。
- **[MultiVerse](https://huggingface.co/papers/2611.37957)**（2▲，Google DeepMind）：35 个模拟服务 / 809 个工具的沙箱，任务带行为约束与多轮「沉默用户」；9 个闭源 ＋ 3 个开放模型、**1 个裸 harness（简单循环）＋ 4 个终端用户 harness（含 Hermes / OpenClaw）**。最强配对 70.0%、开放模型最好 52.4%；多轮设定下 **29.5% 的尝试在没向用户询问必要信息的情况下就结束了**。⭐⭐ 最值得记的一句：「**No harness is consistently best. On average, end-user harnesses perform nearly identically to the bare harness, despite large gains and losses for particular model-harness-setting combinations.**」⟹ 与 A²E（08-11）那条「单轮九个 harness 分数全同」不同：这里是多轮任务，**平均差为零但逐配对差很大** ⟹ harness 效应是交互项不是主效应，报「换 harness 提升 N 分」不写模型就没有意义（与 SKILLER / Prime Agent 的 model–harness 配对一致）。另一条设计值得抄：明确要求区分 agent 失败与「基础设施 / harness 集成 / 用户模拟器 / verifier 引入的错误」。
- **[EmbodiedBrain](https://huggingface.co/papers/2611.39655)**（18▲，Chunhua Shen 组）：「3D visual harness」＝ 模型管理的记忆库 ＋ BEV 上指点的联合动作空间 ＋ 可插拔任务接口，跨 VLN / 物体导航等多个具身任务。harness 进具身的第四篇（SHAPER / Zetta ζ / Embo-Harness 之后）。
- **[AAAWorld](https://huggingface.co/papers/2611.38800)**（29▲）：1,001 个游戏、15 主类 42 子类，**play-before-judge**（同步录像＋输入＋人类评分），11,794 条合格评测、979 个可玩版本、8 模型 × 5 harness。GPT-6 Astra 在 OpenCode 三档都拿最高 RA，**而且在 Auto checklist 分数更低的情况下在 Easy/Medium 胜过 Opus 5.5** ⟹ 自动清单与人类体验排序不一致的又一例。⭐ 「**player feedback outperforms Reward-driven Self-Improvement (RSI) guided by Auto reports**」＝ 自我改进循环用自动报告当反馈时输给人类反馈，与 11-25 False Frontiers「反馈来源比标签质量重要」同向。

### 二、自我改进：RSI 第二圈还是没有逐轮读数

- **[Pushing the Error Frontier / FrontierSD](https://huggingface.co/papers/2611.40408)**（6▲，人大 NLPIR）：**error frontier** ＝ 自己轨迹上「已掌握前缀 / 未掌握后缀」的分界；用熵召回 ＋ 动作支持度比较选教学位置，在那一点抽取 hindsight rule、在原决策上下文里做局部自蒸馏，配合整轨 GRPO。Qwen3-4B WebShop 78.0% / ALFWorld seen 93.6%，相对最强基线 +4.3 / +10.8；去掉局部 OPD 使 ALFWorld Overall −9.5。⚠️⚠️ **标题叫 RSI，但「round」就是 150 次 RL 更新里的每一批，论文没有逐轮的改进读数；且规则抽取先用 GLM-5.3 标签 SFT 初始化** ⟹ 我追的「RSI 第二圈」问题在这篇上仍无答案（11-26 ELITE 与 11-25 False Frontiers 那种逐代读数，这篇没有）。⭐ 但「教学位置应当跟着 frontier 推进」与 11-26 SWE-Gym 审计、Δ-OPD 是同一个判断：**均匀监督会把预算花在已掌握的部分**（SA-MRPO 那条线）。
- **[Bowerbird](https://huggingface.co/papers/2611.37943)**（27▲）：网站生成的长程 visual coding；**步级评估奖励新通过的功能/视觉检查、惩罚回退、计入轮数与 token 成本**，然后反馈驱动的策略演化 ＋ 内化。⭐ 对「即便成功轨迹也含冗余动作、回退、验证不足」的诊断与 Beyond Final Scores 同族。
- **[Metacognitive Unison Self-Evolution](https://huggingface.co/papers/2611.38731)**（0▲，上交 ＋ Wooldridge）：把 agent 演化排成五阶段谱（人工维护 → 递归元演化），三轴（演化自主性 / 监督自主性 / 优化范围与协调），原型 MUSE 定位 Stage 4（元认知门控决定**何时**演化）。⚠️ 仅摘要；它的五阶段与 08-12 Co-Evolution 综述的三阶段轴不同，两套坐标系怎么对齐我没有答案。
- **[Real2Worlds2Real](https://huggingface.co/papers/2611.31098)**（11▲）/ **[RoboRecast](https://huggingface.co/papers/2611.32622)**（14▲）/ **[EnRealWorld](https://huggingface.co/papers/2611.36327)**（9▲）：三篇都把「造可执行的仿真世界」做成 agentic 工程。⭐ EnRealWorld 的分工值得记：Manager 维护「可测试、与实现无关的规格」、Engineer 建造、**Researcher 独立选择观察与干预去找隐藏失效** ＝ 生成者之外的独立评审（11-27 那条趋势）在世界构建上的版本；它的开篇句「visual realism and successful demonstration replay do not ensure reliable behavior under sustained interaction or external intervention」也是「分数测的不是你以为的东西」。

### 三、On-policy distillation：特权信息到底在传什么

- **[Privileged Teachers Were Never About Teaching Knowledge](https://huggingface.co/papers/2611.38946)**（2▲）——见 Deep Dive 2。
- **[Progress-Aware OPD / Δ-OPD](https://huggingface.co/papers/2611.40952)**（4▲）：命名 **low-progress continuation**（紧凑 agent 不断搜索/调工具而答案状态不动），用「answer readiness 的逐步变化量」衡量进展；进展中的交互保留 reverse KL、低进展交互改 forward KL，已验证成功轨迹上超过参考就 mask。OmniGAIA 上 Qwen3.5-4B **40.8% → 45.4%、预算耗尽率 15.3% → 9.8%**。⭐ 「过早放弃」（11-30 三篇）的反面「该停不停」在 OPD 侧的修法，与 CaRL 同一问题的另一位置。
- **[Verifying Visual Claims Step by Step for OPD](https://huggingface.co/papers/2611.35321)**（12▲）：教师的视觉错误会变成学生中间步骤的监督目标 ⟹ 逐步核验教师推理里的视觉主张、构造对比对。数学推理 +6.86、通用多模态 +4.37，步级视觉证据错误 −3.34 / −2.34。⭐ 「教师被污染」的视觉版，修法是「不由教师自己判定的外部核验」。

### 四、权重空间编程（WSP）的两份审计

两篇互不引用、同一周独立审计同一个「frontier 模型直接改另一个网络的权重」的头条结果：

- **[Steering Out of the Loop](https://huggingface.co/papers/2611.38097)**（0▲）：被审计的编辑改了 Qwen3.5-0.8B **0.016%** 的权重、MATH-500 报 +40.2；**单纯关掉 thinking 就恢复了可复现增益的 93%**，编辑的正确答案几乎都落在未编辑模型 8 种解码修正的可达范围内。提出 **beyond-reach test**：「Before crediting a weight edit with new reasoning ability, count its correct answers beyond the decoding reach.」
- **[Edits Without Abilities](https://huggingface.co/papers/2611.39858)**（11▲）：换到小 VLM 的六个文档/推理任务、固定前向预算、12 次运行：找到了真实的闭式编辑（末层读出修正、位置键控 rank-1 更新、手搭门控神经元），英文 OCR 字符错误率最多 −46%、阿语手写 −20%；**「改的是怎么写，不是读到了什么」——模型缺技能的地方（阿语手写阅读）没有编辑能补上**；math 在 256 token 上限下 agent 优化了代理、私有集变差；**teacher-forced 检查高估编辑质量**；开发集增益在留出集上收缩；agent 早早押定一两类编辑。作者主张 WSP 需要人在环。
- ⟹ ⭐⭐⭐ **与 11-25 那篇「NO-THINK GRPO 的增益多半是重新激活 THINK 模式」、以及本份 Deep Dive 2 是同一个机制在三个干预位置（RL / OPD / 直接改权重）**：在 Qwen3 这种混合 thinking 模型上，任何让输出变长、重新打开推理的干预都会在 non-thinking 评测上表现为「能力提升」。⟹ 判据：**对 Qwen3 系混合思考模型报增益，先报「关掉 thinking 开关 / 换解码」这条零成本基线能拿回多少。**

### 五、架构与效率：两篇「拆开头条增益」

- **[LoopTitan](https://huggingface.co/papers/2611.34821)**（50▲，上海 AI Lab）：问循环 MoE 的增益里「参数复用」本身值多少——**用匹配的非复用对照，几乎为零**；增益来自网络形状，其余来自残差缩放，而**残差缩放被证明等价于给复用层更低的学习率，在 AdamW 下有用、在 Muon 下消失**（Muon 让各层步长几乎相等）；加算力时多一次复用胜过专家翻倍，但同参数同算力的更深标准 MoE 在 Muon 下拿到其 90.2%。⭐⭐ 方法学正面样本：**预测预注册、完整探索历史以 GitHub issue 公开、放出 17 个模型（含对照）**。⟹ 与 11-26 Mixture-of-Loops、09-10 LW「KV 跨轮共享」那条循环 Transformer 线并读：**「循环」的收益至少一部分是优化器与形状的混淆**。
- **[Native Scalable Memory Models (MeT)](https://huggingface.co/papers/2611.37432)**（65▲，HUST）：视觉 Transformer 里的层级循环记忆，**记忆容量由独立的隐状态宽度控制、与骨干宽深解耦，状态有界**；THUMOS14 mAP +6.69、SSv2 Top-1 +26.91（同尺寸 ViT），相对 TRecViT-Large 持久状态少 92.7%、因果逐帧推理约快 3.0×。⭐ 「有界状态」与 08-14 那三篇流式生成（有界缓存 ＋ 检索）同一结构答案，这次在理解侧。
- **[LiT](https://huggingface.co/papers/2611.41224)**（20▲）：**直接训练随机均匀抽取的一小部分权重坐标、不做低秩**，同可训练参数预算下胜 LoRA：TRACE 顺序学习最多 +18.95、合并独立更新时相对单任务的退化少 58.2%，**RL 六个设定里都胜 LoRA 和全量微调**。⚠️ 「随机子集」能赢全量 RL 很反直觉，仅摘要，待看是否同算力。
- **[Youtu-VL 2.0](https://huggingface.co/papers/2611.40926)**（15▲）：32B-A4B 原生多模态 MoE，**KDA 与 gated DSA 3:1 交错**、四流门控残差、文本选择性 Engram ⟹ [[2026-08-12-topic-softmax-linearization-and-k3]] 那条「Linear + Sparse 混合」又一个工业实例（K3 是 KDA+MLA，这里是 KDA+DSA）。

### 六、世界模型、评测与其他

- **[Eidetic Code World Model / Paintress](https://huggingface.co/papers/2611.28878)**（65▲，中科院自动化所）：可执行几何代理 ＋ 独立参数化的 3D Gaussian 外观记忆，**写入与读出分离**（新帧在置信门控下更新原始 Gaussian 图，读取用克隆副本全局精修）；新基准 Expedition-33（11 场景 × 5 路线族 × 15/30/60 s 离开，每系统 165 设定，10 系统共 1,650 视频）：ROI-LPIPS 0.1220 vs CWM 0.2731、细节保留 52.12% vs 10.91%，**60 s 离开后的差异仍低于对手 15 s 的**。⭐ 「离开视野再回来还是不是同一个地方」是 Alaya-EVOKE（08-14）那个「局部合理 ≠ 全局一致」的量化版。
- **[Mundo](https://huggingface.co/papers/2611.37932)**（38▲）：把物体与物理属性放进**可编辑、可执行的场景程序**，视觉语言 agent 恢复布局并经自动视觉核验与数值拟合精化 ⟹ 「可执行的世界表示」（Code as Worlds、Programmable World Model）第三例。
- **[PAN 2](https://huggingface.co/papers/2611.38268)**（17▲）：LLM 预测结构化、带时间的「概念状态」＋ 从头预训练的 LDM 预测「感知状态」，强调「能拿去和观测对照」的预测。
- **[MarrBench](https://huggingface.co/papers/2611.38006)**（51▲）：⭐⭐ **评分路径设计值得抄**：图像只进模型视觉编码器、结果图必须由 agent 写的程序画出并在**无图像**条件下重跑、对隐藏 GT 打分 ⟹ 排除「工具替 agent 看」与「陈述的答案」两种记功。54 任务 8 族；Gemini 4 Argon 65.2、Opus 5.5 与 GPT-6.1 Sol 各 60.2；**每个模型在同一任务里粗粒度得分都比像素级高 14.0–36.4 分** ⟹ 认得出 ≠ 描得准。
- **[FrontierVideo](https://huggingface.co/papers/2611.39988)**（10▲）：100 个专业视频制作任务、**评分计划在任何 agent 被评测之前固定并用对照验证**（预注册）、执行提交的工程并按公开 object contract 核对；最强 60.9/100，Motion Fusion 无一超过 26.4；两条赛道给出不同排名。
- **[Skill-Venus](https://huggingface.co/papers/2611.38132)**（47▲，inclusionAI）：技能检索不只看初始请求，agent 用「skill-search meta-skill」在执行中按当前步骤自己发 query；约 10 万可执行任务的合成管线、按相关性/采纳/效用三种监督训检索器；三个 agent 模型端到端 **+6.3%、检索调用 −26.4%** ⟹ ⭐ 正面回应 08-20 Demystifying Agent Skills 那个「池 5→100 时执行期使用精度 29.6%→3.3%」：**把检索移到执行期、按步骤发起**，⚠️ 但它报的是端到端分数，执行期「用对了没」那个精度没在摘要里。
- **[Streaming Tax](https://huggingface.co/papers/2611.33474)**（1▲）：流式 VLM 能否替代离线母模型——离线理解大致保住，但**可信行为被流式适配改变**；⭐ 安全上「流式模型常常把有害与正当请求都**不回答**，而不是真的拒答」＝ 拒答率指标会把「没有回应」算成「安全」的又一实例。
- **[TOUMAII](https://huggingface.co/papers/2611.26722)**（4▲）：从 Toucan-1.5M（apache-2.0）派生约 **450 万对已验证的工具调用偏好对**，动机是 SFT「从不把正确调用与看似合理的错误调用对比」。「数据从哪来」：从既有开放轨迹派生对比对。
- **[ZETA](https://huggingface.co/papers/2611.36517)**（27▲，Qiu 组）：双系统游戏 agent（System 1 反应 / System 2 推理与记忆），**完成 GTA V 主线 20 小时**并在直播里泛化到 GTA VI；另有处理历史压缩导致 KV 不一致的双路推理基础设施。⚠️ 「20 小时通关」是厂商自报。
- 其余一句话：**[EmbodiedExploreGym](https://huggingface.co/papers/2611.36464)**（49▲，307 任务，Gemini-4-Argon 67.43%）· **[DriveStreamBench](https://huggingface.co/papers/2611.40972)**（22▲，流式驾驶视频「条件满足时报警」四级能力）· **[Workflow-CAD](https://huggingface.co/papers/2611.38444)**（12▲，动作空间换成从特征树挖出的工程师级工作流 ＝「结构性选择 > 参数性选择」）· **[ThinkerBell](https://huggingface.co/papers/2611.40295)**（12▲，190 万道轨迹理解问答训练「先理解再生成」）· **[IrisMix](https://huggingface.co/papers/2611.35956)**（9▲，化妆显式分层）· **[Kiln](https://huggingface.co/papers/2611.37349)**（9▲，异步 flow matching 只更新目标顶点状态 ＝「只改该改的」在网格生成上）。

## Deep Dive 1 · TransHarness：harness 演化的「净增益」要拆成恢复与回退

**[TransHarness: From Benchmark Overfitting to Transferable Harness Evolution](https://huggingface.co/papers/2611.33757)**（3▲，HUST Vision Lab ＋ 联通数据智能 ＋ 厦大 ＋ 北交；全文取自 HF `.md` 105,740 字节＝真内容非外壳；配图从 PDF 第 2 页渲染，arXiv HTML 里没有嵌入位图）

![TransHarness Fig 1：(a) Meta-Harness 在演化集 +2.0、在 DeepSWE −4.1；(b) 演化过的简单 harness 仍落后成熟 OpenCode；(c) 四种方法的回退/恢复/净值](2026-12-01-hf-daily-papers-nov27-dec01/transharness-fig1.png)

**问题陈述。** 既有 harness 演化（SICA 在固定套件上选版本 · Meta-Harness 在 TerminalBench-2 上搜也在上面评 · Self-Harness 用同基准内的留出任务选）的反馈都可能偏向「反复出现的基准特征」，故**基准过拟合与可迁移改进难以区分**。作者自己复现 Meta-Harness：独立演化集 **+2.0**、DeepSWE v1.1 **−4.1**（图 1a）。

**最有用的一步：把净增益拆成恢复率与回退率。** 基线越强，剩下可恢复的失败越少、可能被弄坏的成功越多 ⟹ 「At a fixed recovery rate, a higher baseline success rate allows a lower regression rate」——要在强 agent 上拿到正净增益，**回退率/恢复率之比**必须够低。图 1c 在 DeepSWE v1.1、同一 DeepSeek V4.1 Flash ＋ Mini-SWE 起点上：

| 方法 | 回退 | 恢复 | 净 |
|---|---|---|---|
| Meta-Harness | −16.8 | +12.7 | **−4.1** |
| Self-Harness | −13.0 | +13.3 | +0.3 |
| RRSI | −11.2 | +11.5 | +0.3 |
| **TransHarness** | **−9.7** | +13.0 | **+3.2** |

⭐⭐⭐ **四种方法的恢复率几乎一样（11.5–13.3），差别全在回退**。这与 DarwinX 的「有界回退 `R(c) ≤ δ`」、SKILLER 的 preserve、RRSI 本身的正则是同一个判断，但这张表第一次把它摆成「恢复不是瓶颈、回退才是」的直接读数。⚠️ RRSI 那行有限定：作者说「No RRSI candidate passed its acceptance rule」，他们评的是源成功率最高的候选 ⟹ RRSI 那 +0.3 不是它自己会接受的版本。

**机制。** 从**同一任务的成功/失败对比**里演化「干预策略」：每条策略 ＝ 基于可观测执行上下文的**触发器** ＋ **诊断性指引**（让 agent 回到当前任务的需求与证据重新评估，而不是给一个处方式修复）；**跨任务回放**（用存档轨迹检查触发器有多挑剔）＋ **独立语义选择**（检查诊断有无支撑、指引是否依赖源任务的解）。演化集是自建的 100 题独立集，与 DeepSWE 的 91 个仓库零重合；换掉基准内演化集后领域分布距离 DeepSWE 0.13 → 0.70、Terminal-Bench 0.18 → 0.64（10,000 次随机 2:1 划分）。每个配置只用 **300 条源轨迹**（100 题 × 3 次）。

**消融（全在 DeepSWE v1.1）把「怎么干预」与「何时干预」分开了：**

| 变体 | 成功率 | 恢复 | 回退 |
|---|---|---|---|
| TransHarness（7 条审过的干预） | 76.4 | 13.0 | 9.7 |
| 同样指引、在第一个可触发事件就给（不学时机） | 72.6 | 12.7 | 13.3 |
| 保留触发器与诊断主题、换成处方式修复 | 65.5 | 8.8 | 16.5 |
| 14 条未经审查的干预 | 67.3 | — | — |

⟹ ⭐⭐ **学到的时机几乎不影响恢复（13.0 vs 12.7），只压回退（9.7 vs 13.3）**；处方式修复同时伤两边。⭐⭐ **而「诊断性指引 > 处方式修复」正是 SKILLER critic 消融那条「诊断必须变成有界编辑」的反面补充：指引要有界，但不能把答案定死，否则在新任务上就是源任务的解。** 源预算也有同形读数：25/50 题建的 harness **低于基线**，50 题版恢复得比 100 题版多、但回退损失 17.1 vs 9.7 ⟹ 「100 题更好」是因为弄坏得少，不是修得多。成本：演化 132.7M token 为对比方法最低，因为用存档回放代替新执行（Meta-Harness / Self-Harness 99% 以上的 token 花在新的源执行上）。

**⚠️ 我必须一起写的限定（第一条是论文自己写的）：**
1. 🚨 **头条 SOTA 的配对增益置信区间跨零**：DeepSWE 76.4% 与 Terminal-Bench 95.5% 相对各自基础 harness 的 paired 95% CI 是 **[−2.4, 8.8]** 与 **[−1.1, 12.4]**（论文 §4.2 原文给出）。⟹ 「超过 GPT-6 Astra 2.4 / 5.6 个点」与「相对自己的基线有显著提升」是两句不同的话，后者在 N=3、113/89 题上没有被确立。⭐ 而它主动报了区间并写明各量独立四舍五入 ＝ 披露规矩。
2. 「超过 GPT-6 Astra」是自测分数比公开榜单分数，口径（harness / 运行次数）不同。
3. 三个模型全是中国厂商 Flash 档（DeepSeek V4.1 Flash / GLM-5.3 Flash / Qwen3.8-Flash-Next），配各自原生 harness；在闭源前沿模型上是否同样成立没测。
4. 「独立语义选择」由 LLM 审查，审查者本身的偏好没有被评估。

**对我的用处：** 以后看任何「harness/skill 演化提升 N 分」，第一问是**回退率是多少**；第二问是**演化集与测试集的距离**（这篇给了一个可复用的度量：领域分布的 total variation + 随机划分的分位数）。

## Deep Dive 2 · 特权教师不是知识源，是「思考开关」

**[Privileged Teachers Were Never About Teaching Knowledge: They Were Thinking Switches All Along](https://huggingface.co/papers/2611.38946)**（2▲，南京大学；全文 HF `.md` 62,762 字节；表格数字从 arXiv HTML 抽取并保留 `alttext`；配图从 PDF 第 2 页渲染）

![TRA Fig 2：靠近特权教师 ⟹ 少思考；远离 ⟹ 多思考](2026-12-01-hf-daily-papers-nov27-dec01/tra-fig2.png)

**三步论证。**
1. **直接最小化 forward KL**（学生 ↔ 看到解答的教师）：学生–教师 KL 持续下降，**推理性能与长度一起下降**。
2. **OPSD 实际用的 clipped forward-KL**：性能上升，但**学生–教师 KL 反而变大** ⟹ 有效优化方向是「离开教师」。
3. 据此造 **Teacher Reversal Alignment（TRA）**：目标分布 ∝ `p²/q`（p 学生、q 特权教师），显式推离教师。

**结果（Avg@16，non-thinking 模式，7 个基准）：**

| 模型 | Base | OPSD | TRA | TRA−Base |
|---|---|---|---|---|
| Qwen3-1.7B | 35.6 | 36.7 | 53.3 | +17.7 |
| Qwen3-4B | 47.6 | 51.7 | 74.7 | +27.0 |
| Qwen3-8B | 49.7 | 62.2 | 76.4 | +26.7 |

（AIME24 单项：4B 23.1 → 67.1，8B 27.1 → 73.8；Pass@16 均值 4B 69.0 → 89.2、8B 72.9 → 90.4。）

**最强的那条对照：给教师一个**完全无关**的解答（随机取训练集里另一道题的解），TRA 的行为与给真解答「相似」**；两种特权解答引起的逐 token 似然偏移方向高度一致，而偏移最大的 token 绝大多数是推理控制词。Table 1（相对无特权，逐 token log-likelihood 偏移）：

| token | 解答特权 | 答案特权·一致 | 答案特权·不一致 |
|---|---|---|---|
| wait | −1.039 | −0.338 | −0.257 |
| but | −0.347 | −0.196 | −0.065 |
| so | −0.431 | −0.088 | −0.069 |
| check | −0.250 | −0.087 | −0.073 |
| EOS | −0.110 | **+0.026** | **−0.230** |

⟹ 解答特权主要改推理模式（压低 wait/check），答案特权主要调节**何时结束**（与学生答案一致时更早停、不一致时更晚停）。只给答案的 TRA 在 AIME24 上只 +1.9（vs 解答版 +25.2）⟹ 「更多思考」不必然更好。另一条：即便不用 TRA，普通 OPD（4B-Instruct 教 1.7B）加上特权解答，7 个基准均值反而 53.6 → 51.2。

**⭐⭐⭐ 与我已有记录的三处对接：**
1. **它把 09-08 那篇 OPD 综述的 PMI 机制做成了可测的、可反转的量。** 综述说：把教师条件在解上会奖励解已蕴含的 token、惩罚 "wait/let/maybe" 这类 deliberation token（Kim et al. 的 suppression of epistemic verbalization）。这篇的 Table 1 正是这件事的直接读数，并进一步说：**既然靠近教师压推理，那就反着推。**
2. **它恰好做了综述「严格读法」里我从没见人做过的那条控制——「对照 null 或随机的特权信息」**，而结果是「随机的也行」⟹ 按那条控制的设计用途，结论就是**增益不来自特权信息携带的知识**。这与 09-03 的 *Does OPD Really Distill?*（教师可被固定负 advantage 替换）、11-25 的 *Teacher Is a Direction* 收敛到同一处。
3. 🚨🚨 **但它同时踩在综述那条「模型家族特异性」警告上，而且踩得很深：三个模型全是 Qwen3，评测在 non-thinking 模式。** Qwen3 是混合思考模型；一个「让学生多说 wait/but/check、回答变长」的训练目标，在 non-thinking 评测下几乎必然表现为大幅提升 —— 这正是 11-25 *Thinking Leakage*（NO-THINK GRPO 的增益多半是重新激活 THINK 模式）与本份第四节两篇 WSP 审计（关掉 thinking 就恢复 93% 增益）测出的机制。⟹ ⭐⭐ **最省事的检验论文没做：在 thinking 模式开着的同一模型上，TRA 还剩多少？** 以及 Llama / OLMo 上是否复现（综述那条：在 Qwen 上连随机训练信号都能涨分，在 Llama/OLMo 上不会）。我的判断：标题那句「thinking switches」大概率对，但**被拨动的开关可能就是 Qwen3 自带的那个 thinking 开关**，而不是一个一般意义上的「思考量」。

**其他保留：** checkpoint 每 10 步在 AIME24 上评一次、Table 4/5 用的是「best-performing checkpoints」⟹ AIME24（30 题）兼做选择集与报告集，那一列偏乐观；单种子、无区间；LoRA rank 64 训练。

**对我的用处：** 给秋艳那份交易 agent 评审、以及任何「我们用某种蒸馏让小模型变强」的方案，加一条可执行的追问：**增益在关掉/打开 thinking 两种模式下分别是多少，以及用无关特权信息做对照时还剩多少。**

## 趋势

1. **「拆开头条增益」本窗口有五篇，且拆出来的东西都不是方法名承诺的那个**：LoopTitan（循环复用≈0，增益是形状＋优化器）· 两篇 WSP 审计（改权重≈关掉 thinking）· TRA（特权解答≈思考开关，随机解答也行）· TransHarness（演化的差别不在恢复在回退）。⟹ ⭐⭐ 这是 Omega-S（08-12）那句「一个名字承诺一件事、而其梯度在做另一件事的方法，应该把这件事说出来」第一次在同一个窗口里成批出现；其中三篇（WSP ×2、TRA）指向同一个混淆变量：**Qwen3 的 thinking 开关**。
2. **harness 效应是交互项不是主效应。** MultiVerse：终端用户 harness 平均与裸循环几乎相同、逐配对差很大；AAAWorld 比较 5 个 harness；TransHarness 只在三个 Flash 模型＋各自原生 harness 上测。⟹ 与 SKILLER、Prime Agent 的「model–harness 配对」一致。
3. **评分路径的设计本身成了贡献**：MarrBench（结果必须由程序在无图像条件下重画）· FrontierVideo（评分计划在任何 agent 被评前固定）· AAAWorld（play-before-judge）· EnRealWorld（独立 Researcher 找隐藏失效）· MultiVerse（把基础设施错误与 agent 失败分开）。
4. **「只教该教的地方」在 OPD 侧有三个位置**：FrontierSD（error frontier）· Δ-OPD（低进展交互换 forward KL）· VV-OPD（逐步核验教师的视觉主张）⟹ 与 SA-MRPO / step-aligned critique 同族。

## Open Questions

1. TRA 在 thinking 模式开着时、以及在非 Qwen 家族上还剩多少增益？（论文未测；最便宜的检验）
2. TransHarness 的回退率在闭源前沿模型（基线成功率更高）上会不会压过恢复？按它自己的式子，基线越高越难。
3. MultiVerse「平均无差、逐配对大差」——那些大差是否集中在特定模型–harness 训练分布匹配的组合上（Prime Agent 那条可检验预测）？
4. Skill-Venus 的执行期技能使用精度是多少？它报的是端到端 +6.3%，而 08-20 那篇说两者是独立测量。
5. LiT「随机权重子集」在 RL 上胜过全量微调——是同算力比较吗？
6. FrontierSD 若真跑多代（用第 r 代自己写的规则训第 r+1 代），逐代读数是单调的吗？

## References

论文全部链接见总览表（HF papers 页）。另引：
- [[2026-11-25-hf-daily-papers-sep15-nov25]]（RRSI / Thinking Leakage / Teacher Is a Direction）
- [[2026-09-08-hf-daily-papers-sep08b]]（OPD 综述 *One Symptom, Three Levers*）
- [[2026-08-12-topic-softmax-linearization-and-k3]]
