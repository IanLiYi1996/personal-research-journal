# HF 每日论文 · 8 月 8–9 日：规则文件和技能库算不算「持续学习」？一篇综述说功能上算一半、机制上不算

> 本份覆盖 2026-08-06 → 08-09。周末两天 Hugging Face Daily Papers 没有新论文，这里的 10 篇都是 8 月 7 日那批里后来补进来的。量小、点赞低（最高 59▲），但有两篇和「agent 的能力放在哪里」直接相关。

- **Date:** 2026-08-09（周日）
- **Tags:** hf-daily-papers, digest, continual-learning, agent-memory, harness, 数据agent

## 今天看什么

- **给「模型 + 外部工程（harness）」画了一张坐标图。** [Continual Learning in Transition](https://huggingface.co/papers/2608.06216) 用「何时 / 在哪 / 怎么更新」三条轴重新整理持续学习。最有用的一句：规则文件、技能库这类外部能力绑定在具体项目上，换个上下文就难迁移。**最值得读。**
- **不用模型也能做好 agent 记忆。** [Activity Frames](https://huggingface.co/papers/2608.05784) 用纯规则把一天的屏幕操作压缩 86 倍，agent 读压缩结果答题准确率 98.4%，而让 LLM 做摘要只有 66–80%。不过只有一位用户的数据。
- **数据分析 agent 的新基准。** [DataSpace](https://huggingface.co/papers/2608.03451) 有 410 个任务、覆盖 CSV 到视频，要求输出可逐格核对的表格。
- **机器人领域也在问同一个问题。** [Weights or Skills?](https://huggingface.co/papers/2608.01851) 把机器人学习方法按「能力烧进权重」还是「机器人自己写技能代码」来排。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---:|---|---|---:|
| 1 | [MEG 语音解码](https://huggingface.co/papers/2608.01481) | 从脑磁图解码听到的语音，改用头盔三维几何，结果更可解释 | 59 |
| 2 | [DataSpace](https://huggingface.co/papers/2608.03451) | 异构工作区上、结果可验证的数据 agent 基准 | 26 |
| 3 | [Activity Frames](https://huggingface.co/papers/2608.05784) | 不用模型，把屏幕活动编译成 agent 记忆，可重放（精读） | 18 |
| 4 | [KVAE](https://huggingface.co/papers/2608.05798) | 一族音频 / 视频 / 图像 tokenizer | 15 |
| 5 | [MameLoshnLM](https://huggingface.co/papers/2608.05850) | 首个专为意第绪语训练的开源 8B 模型和基准 | 14 |
| 6 | [Continual Learning in Transition](https://huggingface.co/papers/2608.06216) | 持续学习综述：三轴框架，能力从参数扩展到外部组件（精读） | 14 |
| 7 | [Weights or Skills?](https://huggingface.co/papers/2608.01851) | 机器人学习综述：权重 vs 自己写技能 | 6 |
| 8 | [FactorJEPA](https://huggingface.co/papers/2608.01049) | 全球南方拥挤城市场景的世界模型和 1,000 小时数据 | 6 |
| 9 | [Task-Conditional Flow Matching](https://huggingface.co/papers/2608.05785) | 多语言嵌入适配，不同任务用不同训练目标 | 5 |
| 10 | [GaussianSelector](https://huggingface.co/papers/2608.01492) | 3D 高斯场景里，靠少量涂画选中物体，无需训练 | 4 |

---

## 精读 1：持续学习的新地图（Continual Learning in Transition，14▲）

- **论文：** [Continual Learning in Transition](https://arxiv.org/abs/2608.06216)（arXiv:2608.06216）

**一句话**：这篇综述把持续学习（continual learning，模型在任务陆续到来时不断学新东西、又不忘旧东西）重新划成三条轴，并指出 LLM 时代能力不只存在参数里，还存在记忆、技能库这些外部组件里。

**它要解决什么问题**：经典持续学习假设数据按任务顺序到来、旧数据拿不回来，核心难题是**灾难性遗忘**（学了新任务就忘了旧任务），要在「可塑性」和「稳定性」之间取舍。但 LLM 出来后有三件事改变了这个设定：

| 变化 | 意味着什么 |
|---|---|
| on-policy learning（模型在自己生成的数据上学） | 更新方式变多了 |
| test-time training（推理时也更新） | 学习从训练阶段延伸到使用阶段 |
| 外部 harness 组件（记忆、技能库、交互协议） | 能力可以存在参数之外 |

论文的结论是：持续学习正「从参数中心的学习转向系统级的适应」。

**怎么做的**：用三条轴给已有工作定位。

| 轴 | 问的问题 | 取值 |
|---|---|---|
| When（何时） | 能力在生命周期哪个阶段变化 | 预训练 / 后训练 / 推理时 |
| Where（在哪） | 能力存在哪里 | 模型参数 vs 外部结构 |
| How（怎么更新） | 用什么机制更新 | off-policy / on-policy / 不靠梯度 |

![三轴框架（论文 Fig 1）](2026-08-09-hf-daily-papers-aug08-09/cl-tri-axial.png)
*这张图看什么：三条轴两两组合就是一个方法的「坐标」，例如「推理时 + 外部记忆 + 不靠梯度」就是今天大多数 agent 记忆方案的位置。*

![Where 维度（论文 Fig 5）：经典 CL 几乎只把能力承载在模型参数里（左）；LLM 时代能力分布在参数与 harness 组件（记忆/技能/协议）之间（右）](2026-08-09-hf-daily-papers-aug08-09/cl-where-dimension.png)
*这张图看什么：左边只有参数一个格子，右边多了记忆、技能、协议三个外部格子，这是全文最核心的变化。*

论文说这些外部载体是「显式的、可编辑的、可检索的、可调用的」，所以持续学习可以不靠改权重，而靠不断积累和修订的持久对象来完成。参数这一侧的变化则是改得更细：全量微调太贵又容易互相干扰，于是转向 LoRA 一类的小模块（例如 O-LoRA 用正交约束减少任务之间互相覆盖）。

**结果（论文的核心论断，§4.2）**：编码助手里的规则文件、agent 框架里不断改的 system prompt、越来越大的工具库，这些工程进展算不算持续学习？论文的回答是**功能上做到了一部分，机制上没有取代它**，理由三条：

| 理由 | 说明 |
|---|---|
| 可编辑 ≠ 自己积累 | 规则文件被反复改得更好，但改的人是人，不是系统从经验里自己学的 |
| 真正自己改的方法还不成熟 | Promptbreeder、Voyager、AgentEvolver 能自己更新外部能力，但靠进化搜索或 RL，评测、稳定性、可复现性都不够 |
| 外部能力难迁移 | 为一个项目写的规则文件、为一个框架攒的技能库，换个上下文就难无损搬走；参数里的能力迁移性更好 |

其余几节的标题本身也说明了方向：从更长上下文到持久能力（4.1）、记忆 / 技能 / 协议 / 参数四种载体怎么协调（4.3，论文说今天基本靠手工）、长程 agent 是真正的试验场（4.4）、持续学习是通往 AGI 的优先事项（4.5）。

**要打折扣的地方**：

- 这是综述，不是实验，三条轴的边界会有争议。例如 test-time training 算「何时」的新阶段还是「怎么」的新机制？论文在 §3.5 用「跨维度画像」回避了这个问题。
- 框架的价值在于整理文献，不是给出能判定的分类规则。

**对我们有什么用**：做 agent 工程时，可以用这三条轴给方法定位：长程 agent 的状态记录是「外部结构 + 不靠梯度」，on-policy 蒸馏是「后训练 + on-policy」，技能库被污染则是外部载体的安全问题。「外部能力难迁移」也解释了为什么 CLAUDE.md、skills 这类东西需要定期重写：不是它们会坏，而是它们本来就绑定在某个上下文上。

---

## 精读 2：不用模型的 agent 记忆（Activity Frames，18▲）

- **论文：** [Activity Frames: Deterministic Screen-Activity Compilation for Agent Memory and Replay](https://arxiv.org/abs/2608.05784)（arXiv:2608.05784）

**一句话**：Activity Frames 用一套纯规则的编译流程，把用户的屏幕操作切成一段段带证据的「活动帧」，压缩 86 倍后放进 prompt，agent 回答「用户做过什么」的准确率 98.4%，比让 LLM 摘要高 18–32 个百分点。

**它要解决什么问题**：电脑操作类 agent 今天的记忆记的是「用户说了什么」，不是「用户做了什么」。于是用户已经做过很多遍的常规操作，agent 每次都要付出完整的前沿模型推理成本重新摸索一遍。

**怎么做的**：

1. **分段**：把本地被动采集的屏幕活动流切成有类型的「活动帧」，每帧是一个有边界的片段，记录应用、网站、时间、输入量，并带一个指回原始记录行的证据指针。
2. **全程不用模型**：因为没有模型参与，同样的输入总是得到逐字节相同的输出，可以缓存，也可以机械地审计。
3. **压成 prompt 片段**：最后生成一个很短的「context block」，可以直接放进 system prompt。
4. **确定性重放**：编译出来的常规操作可以直接重放，不需要模型；论文演示了一次规则匹配命中后零模型 token 的重放。

![一天数据在三种表示下的 token 成本（论文 Fig 4，从 PDF 渲染）：raw rows 126,812 → frames JSON 34,815 → context block 1,469，即 86× 压缩且零推理成本](2026-08-09-hf-daily-papers-aug08-09/af-token-cost.png)
*这张图看什么：同一天的数据，原始记录 12.7 万 token，压成 context block 后只剩约 1,500 token，小到每次对话都能带上。*

**结果**（数据来自一位专业人士 51 个活跃日、共 128,756 帧）：

| 指标 | 数值 | 含义 |
|---|---|---|
| 一天数据的 token | 126,812 → 34,815 → 1,469 | 原始 → 帧 JSON → context block，压缩 86 倍，耗时 68 ms |
| agent 读 context block 答题 | 98.4%（95% 置信区间 91.7–99.7%） | 对照独立标准答案 |
| LLM 对同一数据做摘要再答题 | 66–80% | 结构化编译反而更准 |
| 常规操作的额外开销倍数 R | 60–343 倍（建模上界） | agent 重新推导一件用户做过的事，成本是直接重放的几十到几百倍 |
| 可委派的常规复现率 h | 样本内 9.0% / 样本外 7.7% | 由此推出全队 token 可省上限约 8% |

这些数字说明两点。第一，在记忆这一环，**表示的质量比模型的强度更重要**：论文还发现中档模型读 context block 能和前沿模型打平。第二，作者把编译器当成测量工具，从「交给 agent 之前」的人类活动里测出两个成本参数。据作者所说，agent 成本模型一直假设有这两个参数，但从没人测过。Schema、编译器和评测 harness 都已开源。

**要打折扣的地方**：

- **只有一个用户**。12.8 万帧都来自一个人的 51 天，常规操作的分布非常个人化，R 和 h 能不能推广不知道。论文自己也说这是「mechanism, not a user study」。
- 98.4% 的置信区间下界是 91.7%，样本不大；66–80% 的区间也较宽。
- **隐私**：被动采集全屏活动，在企业里合规门槛比技术门槛高。证据指针方便审计，但也意味着原始数据必须留着。
- 只适合能被明确切段的活动流；对话、创作、探索式研究这类没有清楚边界的活动是否适用，还没回答。

**对我们有什么用**：和 agent 评估直接相关。大多数记忆方案都用模型处理记忆，可信度要靠另一个模型或裁判来保证。这篇换了个思路：链路上没有模型，也就不存在「模型输出可不可信」的问题。R 和 h 两个数是自下而上估计「agent 能省多少钱」的依据，前提是多用户能复现。

---

## 其余论文

**评测**

- [DataSpace](https://huggingface.co/papers/2608.03451)（26▲）：数据分析 agent 基准，410 个跨语言任务、7,439 个文件、共 15.01 GB，格式从 CSV / JSON / SQLite / Markdown / PDF 到视频。它要求输出可验证的表格，用确定性方式打分，把结构化查询、检索、开放式分析三类任务统一起来。适合做「验收断言」式评测的参考；原文还提到它被某项官方评测采用，摘要在此处被截断。

**具身与世界模型**

- [Weights or Skills?](https://huggingface.co/papers/2608.01851)（6▲）：机器人学习综述。一边是把能力烧进冻结权重的 VLA（视觉-语言-动作模型），一边是自己写代码技能并不断改进的 agent。它按「自我改进程度」排列 code-as-policy 方法：零样本写程序 → 闭环自修复 → 持久技能记忆 → 执行反馈 + 技能记忆 + 进化搜索合成的开放循环；最后一格只有 ASPIRE、ENPIRE 等极少数系统。
- [FactorJEPA](https://huggingface.co/papers/2608.01049)（6▲）：面向全球南方拥挤混乱城市（论文称 DENSEWORLD）的世界模型，那里边界模糊、参与者五花八门、遮挡频繁、混合交通靠临场协商。提供首个该场景的大规模数据集（1,000 小时驾驶数据）。值得记的是它指出：现有评测几乎都是低密度、有车道的场景。

**tokenizer 与模型发布**

- [KVAE](https://huggingface.co/papers/2608.05798)（15▲）：一族 tokenizer。音频版是连续全频带 48 kHz（50 Hz latent / 64 通道）；视频版有两个因果 tokenizer（4×16×16 与 4×8×8 压缩）；图像版 8 倍压缩 / 32 通道。论文认为 tokenizer 本身就是生成过程的一部分，影响学习速度和样本质量。
- [MameLoshnLM](https://huggingface.co/papers/2608.05850)（14▲）：首个专为意第绪语构建的开源 8B 模型，配 Oytser 预训练语料和 Kashes 多任务基准。它批评现有多语言语料「往往是该语言的糟糕代理，含大量噪声、机器翻译、错误分类的文本」，这是低资源语言评测的普遍问题。

**其他**

- [Interpretable MEG Decoding](https://huggingface.co/papers/2608.01481)（59▲，本份最高）：从非侵入式脑磁图（MEG）解码听到的语音。两处改动：把空间注意力从「展平的传感器布局」换成定义在三维头盔几何上的球谐函数；被试专属分支从 270 个减到 25 个。卖点是权重能对应到电生理量，便于解释。
- [Task-Conditional Flow Matching](https://huggingface.co/papers/2608.05785)（5▲）：只在翻译任务上用 Flow Matching，检索、分类、句对分类各用更合适的训练目标，在 Indic MTEB 上达到 SOTA。「不同任务要不同优化策略」这个观察比方法本身更有用。
- [GaussianSelector](https://huggingface.co/papers/2608.01492)（4▲）：3D 高斯泼溅（3DGS）场景里的交互式选物体，无需训练。用户在稀疏视角上随手涂几笔，系统把高斯点粗化成几何一致的超点，再在加权图上做优化。

---

## 本期观察

**「能力该放在参数里，还是放在外部可编辑的对象里」成了跨领域问题。** 同一批 10 篇里，LLM 领域的《Continual Learning in Transition》用「参数 vs harness」切持续学习，机器人领域的《Weights or Skills?》用「权重 vs 自己写的技能」切机器人学习。两篇互不相关，组织轴却是同一个。

**记忆方案出现一条反主流的路线。** 主流做法是用模型处理记忆；Activity Frames 则完全不用模型，换来可复现、可缓存、可审计，准确率还更高。适用范围有限（只适合能结构化的活动流），但方向值得单独记一笔。

**评测继续往「可机械核对的输出」靠。** DataSpace 要求表格结果加确定性打分，这样判分不依赖 LLM 裁判，也就不受裁判可不可靠的影响。

## 还没回答的问题

- 三轴框架能否变成可判定的分类工具，而不只是整理文献？
- 外部能力难迁移，是否意味着 harness 层的能力只能定期重写，没法长期积累？
- Activity Frames 的 R（60–343 倍）和 h（7.7–9.0%）在多用户上是否稳定？
- 不用模型的记忆，对没有明确片段边界的活动还成立吗？
- DataSpace 15.01 GB、含视频的工作区，410 个任务跑多次的算力开销是多少？
- FactorJEPA 指出的「评测被低密度场景主导」，在自动驾驶以外的领域有多普遍？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2608.06216](https://arxiv.org/abs/2608.06216) | Continual Learning in Transition |
| [2608.05784](https://arxiv.org/abs/2608.05784) | Activity Frames: Deterministic Screen-Activity Compilation for Agent Memory and Replay |
| [2608.03451](https://huggingface.co/papers/2608.03451) | DataSpace: Benchmarking Data Agents for Verifiable Analytics over Heterogeneous Workspaces |
| [2608.01481](https://huggingface.co/papers/2608.01481) | Interpretable MEG Decoding of Perceived Speech: Cortical Sources and the Stimulus Features That Drive Retrieval |
| [2608.05798](https://huggingface.co/papers/2608.05798) | KVAE: Family of Tokenizers for Multimodal Generative Models |
| [2608.05850](https://huggingface.co/papers/2608.05850) | MameLoshnLM: Yiddish Language Model and Evaluation Benchmark |
| [2608.01851](https://huggingface.co/papers/2608.01851) | Weights or Skills? A Survey of Robot-Learning Techniques: from Action-Predicting Weights to Robots that Write their Own Skills |
| [2608.01049](https://huggingface.co/papers/2608.01049) | FactorJEPA: Factorizing Monolithic Futures into Layout-Agent-Interaction Channels for Crowded and Chaotic Global South Urban Worlds |
| [2608.05785](https://huggingface.co/papers/2608.05785) | Task-Conditional Flow Matching for Balanced Multilingual Text Embedding Adaptation |
| [2608.01492](https://huggingface.co/papers/2608.01492) | GaussianSelector: Lightweight Human-Guided Object Selection in 3D Gaussian Splatting with Graph Optimization |

<details><summary>运行记录（抓取与核验）</summary>

#### 窗口与去重

- 覆盖窗口：2026-08-06 → 2026-08-09，承接 [[2026-08-07-hf-daily-papers-aug05-07b]]。
- 体量：窗口内 64 篇唯一；对照最近 8 份 digest 累计 221 个 arXiv id 去重后，新增 10 篇。
- 周末空档已核实：08-08 与 08-09 的 HF API 均返回空数组（非 error 对象、非抓取失败）。10 篇新增全部来自 08-07 桶的持续回填，该桶从首次抓取 10 篇 → 二次 20 篇 → 本次 30 篇。

| 特征 | 本份 | 对比：08-07 首份 |
|---|---|---|
| 新增篇数 | 10 | 141 |
| 最高 upvote | 59▲ | 156▲ |
| 主题集中度 | 分散（无聚类） | long-horizon 18 篇 + OPD 16 篇 |

#### 全文与配图来源

- 精读全文：`huggingface.co/papers/2608.06216.md`（80229 字节）、`huggingface.co/papers/2608.05784.md`（106112 字节），均完整读过。
- Continual Learning 两张图取自 `arxiv.org/html/2608.06216v1/` 的原始 PNG。
- Activity Frames 的 arXiv HTML 版无嵌入位图（Figure 4 是矢量图，`x{N}.png` 全部 404），改用 PDF + pymupdf 渲染页面区域取得。
- 所有数字（86× / 1,469 vs 126,812 token / 68 ms / 98.4% 与 Wilson CI 91.7–99.7% / 对照 66–80% / R 60–343× / h 9.0% 与 7.7% / 128,756 帧 51 天 / DataSpace 410 任务 7,439 artifact 15.01 GB / KVAE 各规格）均引自论文与摘要原文。
- 参考文献表的英文标题取自 `references/references.bib`（改写时补）。

#### 原笔记里与本仓库其他笔记的关联（改写时从正文移出）

- Continual Learning 三轴框架被用来定位同周笔记里的几条线：[[2026-08-07-hf-daily-papers-aug04-07]] 的 long-horizon/harness 18 篇聚类、[[weekly/2026-W32b]] Arc 3「agent 从函数变成有状态长期进程」。按三轴：LongHorizon-Harness = 外部结构 + 不靠梯度；DAPD / OPD 那 16 篇 = on-policy + 后训练；SkillJack / 技能污染 = 外部载体的安全问题。
- 「外部能力难迁移」对应 [[2026-07-31-blog-harness-shelf-life]] 里 Boris Cherny 的主张（harness 保质期约半年，应定期删掉重写 CLAUDE.md / skills / hooks）。
- 「修订的主体是人」与 RSI（递归自我改进）的区别，参见 [[2026-08-03-hf-daily-papers-aug01-03]] 里的 Frontis-MA1。
- Activity Frames 与同周其他记忆方案（Metis、CogniFold、FocusMem、Zero-Mem 都用模型处理记忆）对照；与 [[weekly/2026-W32b]] Arc 1 的四个环节（教师 / 自评 / harness 状态 / 裁判）都在处理「不依赖不可信的自我报告」。
- R 与 h 的成本估计与 [[topics/agent/2026-08-07-agent-eval-methods-appendix]] 的成本模型互补：那份算「跑一次多少钱」，这篇算「有多少活值得委派」。
- DataSpace 的可验证表格输出对应 [[topics/agent/2026-08-07-agent-eval-briefing-for-sharing]] §2.1 的「验收断言」；评测收敛方向还与同周 OSReward（评裁判本身）、AWS「成功断言按意图判定」相同。
- 原文另记：Continual Learning upvote 只有 14，社区关注度远低于它的组织价值。

</details>
