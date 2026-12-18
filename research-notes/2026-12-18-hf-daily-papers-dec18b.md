# HF 每日论文 · 12 月 18 日下午：语音深度伪造检测器换了训练数据，错误率降到三分之一

> 本份覆盖 12-18（周五）下午新进 Hugging Face Daily Papers 的 19 篇论文。同日上午那份见 [[2026-12-18-hf-daily-papers-dec18]]。

## 今天看什么

- **公开的语音伪造检测器，换个数据集就失灵，问题主要出在训练数据。** [AASIST4](https://huggingface.co/papers/2612.23279) 用 42 个语料库、2.6 万小时、40 多种语言训练检测器。在 9 个所有系统都没见过的测试集上，错误率 3.4%，最好的公开系统是 10.3%。同一个架构只换数据，错误率就从 18.9% 降到 7.3%。**最值得读。**
- **给 agent 一个抽象目标、让它在 3D 房间里自己摸索规则，最好的配置只做成 46%，人是 88%。** [ARC-AGI-3D](https://huggingface.co/papers/2612.28817) 在 12 个模拟场景里放了 48 个任务。同一个 GPT-6 Astra，换上带视觉记忆的 harness 后成功率从 18% 涨到 46%。突发事件（比如下雨要关窗）几乎没人处理得了。
- **让 AI 自己操作实验仪器，最常见的错是把坏数据当真。** [FEAL](https://huggingface.co/papers/2612.25628)（Scale AI）用真实实验室的测量记录搭了 90 个虚拟实验。12 个模型里最好的 GPT-6 Astra，也只在 15 个实验上全部实例都过。一半失败是读错测量值或证据不足就下结论。
- **长时间运行的 agent 评测，崩溃后能从断点续跑。** [Ageval](https://huggingface.co/papers/2612.28044) 把任务、harness、执行环境和模型拆开配置，并同步保存对话历史和文件快照。请求失败率 10% 时，完成率 75.6%，从头重跑只有 33%–38%。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [AASIST4](https://huggingface.co/papers/2612.23279) | 2.6 万小时多语种数据训练的语音伪造检测器，加 80 多个对照实验和公开排行榜 | 314 |
| 2 | [ARC-AGI-3D](https://huggingface.co/papers/2612.28817) | 3D 物理场景里按抽象目标做家务/物流任务，最好 agent 46%、人 88% | 43 |
| 3 | [ActAlign](https://huggingface.co/papers/2612.21677) | 用动作嵌入去对齐 VLM 表示，让 VLA 在换视角、换初始姿态时更稳 | 17 |
| 4 | [In-Context Learning as a Rehearsal of Recovery for Depth Pruning](https://huggingface.co/papers/2612.29360) | 用「删层后上下文学习还剩多少」挑要删的层，比现有准则修复后更好 | 9 |
| 5 | [Ageval](https://huggingface.co/papers/2612.28044) | 长时运行 agent 的可组合评测框架，支持断点续跑和分支重放 | 5 |
| 6 | [Rethinking Exploration in Online RL with Diffusion-Based Robot Policies](https://huggingface.co/papers/2612.17766) | 扩散机器人策略做 RL 时，只在输出端、分时间窗加持续扰动来探索 | 5 |
| 7 | [OctoPhys](https://huggingface.co/papers/2612.29445) | 视频里多个物理事件同时发生时，用正交约束防止效果「串」到别的物体上 | 4 |
| 8 | [A^2-JEPA](https://huggingface.co/papers/2612.28528) | 采数据时故意扰动专家动作，让 JEPA 世界模型学到「动作的后果」 | 3 |
| 9 | [Joint Discrete Diffusion](https://huggingface.co/papers/2612.29437) | 给离散扩散 LM 加一个小 CRF 头建模 token 联合分布，步数减半质量不降 | 3 |
| 10 | [What to Trust, What to Learn](https://huggingface.co/papers/2612.29446) | 自我进化的多模态模型用冻结检测器提供证据，替代多数投票当标签 | 3 |
| 11 | [FEAL](https://huggingface.co/papers/2612.25628) | 用真实实验记录搭的 90 个虚拟实验，考 agent 能否识别坏数据、及时停手 | 2 |
| 12 | [DangerWorld](https://huggingface.co/papers/2612.29367) | 能按要求生成「危险未来」的驾驶世界模型，用来训练更安全的驾驶策略 | 2 |
| 13 | [FaithProfile-Bench](https://huggingface.co/papers/2612.28814) | 检查 LLM 写的推荐用户画像有没有编造、有没有搞错兴趣变化顺序 | 2 |
| 14 | [PhyState](https://huggingface.co/papers/2612.28870) | 从单张 RGB 预测未来 3D 点轨迹、速度和碰撞的隐空间世界模型 | 2 |
| 15 | [ULoC](https://huggingface.co/papers/2612.27545) | 一个预训练网络同时做表格数据的预测、干预和反事实推断 | 2 |
| 16 | [Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation](https://huggingface.co/papers/2612.29327) | 测井解释的专家审核基准和领域模型，27B 模型接近 763B 开源模型 | 2 |
| 17 | [AMoMo](https://huggingface.co/papers/2612.29449) | 借视频扩散模型的注意力，从单图加指令预测 3D 运动轨迹 | 1 |
| 18 | [DECIDE](https://huggingface.co/papers/2612.28106) | 用 570 通真实客服电话做的基准，考音频模型能否直接从语音做决策 | 0 |
| 19 | [Rotation-Aware UAV Thermal Geo-localization](https://huggingface.co/papers/2612.23820) | 无人机热成像对卫星图定位，航向误差到 ±180° 也不丢失 | 0 |

## 精读 1：AASIST4（AASIST4: A Large-Scale Study of Speech Deepfake Detection across Foundation Models, Data and Benchmarks，BitmanagerAI Speech Lab，314▲）

**一句话**：作者用 W2V-BERT 2.0 语音编码器加一个加深加宽的图注意力分类头，在 2.6 万小时、40 多种语言的混合数据上训练语音伪造检测器。15 个公开测试集合并算，错误率 4.05%，是最好公开系统的四分之一。80 多个对照实验说明：差距主要来自训练数据，不是架构。

**它要解决什么问题**：声音克隆已经很便宜，几秒参考音频就能合成指定人的声音。检测器在论文里看起来很好：在最常用的 ASVspoof 2019 LA 上，排行榜中位数系统的等错误率约 1%。

这里的**等错误率**（EER，equal error rate）是把判定阈值调到「误放假音频的比例 = 误拒真音频的比例」时的那个比例。越低越好，50% 等于瞎猜。

问题是换一个数据集，同样的检测器就失灵。作者测了 9 个公开测试集，公开系统的合并 EER 在 10%–44% 之间。新的生成器、语言、录音信道，正是检测器真正要面对的场景。作者想回答两件事：

- 到底哪个设计选择决定了泛化？以往的新检测器往往同时换编码器、分类头、数据和数据增强，分不清功劳。
- 各家论文的测试划分和打分代码都不一样，很多模型没发布权重，数字无法横向比较。

**怎么做的**：

![AASIST4 架构](2026-12-18-hf-daily-papers-dec18b/aasist4_arch.png)

*这张图看什么*：(a) 是整条流水线。16 kHz 音频先进 W2V-BERT 2.0（24 层 Conformer 的自监督语音编码器），25 层的输出按可学权重加权求和。经过一个 MLP 和 6 个 ConvNeXt 卷积块后，分出「频率」和「时间」两组图节点。8 个并行的 HS-GAL 分支在两组节点之间做图注意力，最后汇总成一个分数。橙色是相对原版 AASIST 新加的部分。

1. **模型**：前端换成 W2V-BERT 2.0（约 6 亿参数）。后端沿用 AASIST 系列的图注意力结构，但加了 ConvNeXt 编码块，并把图加深加宽到 8 个分支、每支 3 层。
2. **数据**：42 个语料库合成训练集，共 26,222 小时、40 多种语言。除了公开的伪造语料，还有 ElevenLabs、Gemini 等商用语音和作者自建的多语种数据。
3. **数据增强**：训练时模拟电话编解码器（如 AMR-NB，会砍掉 4 kHz 以上频段）、加噪、变调、低通滤波，以及 RawBoost（一种在波形上加信道噪声的增强）。
4. **对照实验**：训练了 80 多个模型，每次只改一个因素：学习率、分类头、编码块、图结构、前端、层聚合方式、数据量、增强方式。
5. **公共评测**：建了 Speech Anti-Spoofing Arena 排行榜，把 76 个系统在 34 个数据集上统一重跑。另发布三个新测试集：LRLspoof（66 种低资源语言）、EchoOfDysarthria（构音障碍者的语音）、RuASD（真实信道下的俄语）。

**结果**：

![9 个共享测试集上的合并 EER](2026-12-18-hf-daily-papers-dec18b/aasist4_teaser.png)

*这张图看什么*：这 9 个测试集是所有系统都测过、且都没拿来训练的。蓝柱 AASIST4 合并 EER 3.4%，最好的公开系统 AntiDeepfake 2B NDA 是 10.3%，大多数公开系统在 15%–45%。

对照实验里最有信息量的几组数字（合并 EER，越低越好）：

| 对照 | 改之前 | 改之后 | 含义 |
|---|---|---|---|
| 同为 XLS-R 300M + AASIST，只换训练数据 | 18.93% | 7.31% | 数据带来的差距超过 10 个百分点 |
| 同后端同数据，前端 XLS-R 300M → W2V-BERT 2.0 | 6.09% | 4.05% | 前端是最重要的单项选择 |
| 图注意力后端 → 同规模 ECAPA-TDNN 后端 | 7.07% | 11.29% | 后端类型也重要，坏 60% |
| 关掉数据增强 | 基线 | 坏 59% | 增强必不可少 |
| AASIST4 vs 全部 15 集上最好的公开系统 XLSR-SLS | 16.29% | 4.05% | 约四倍差距 |

几条要点：

- **数据比架构重要**：AASIST 后端的各种变体之间只差约 2 个百分点。换训练数据能差 10 个百分点以上。
- **参数大不等于好**：1B–3B 参数的 XLS-R、OmniASR 编码器都在 5.7% 以上，不如 6 亿参数的 W2V-BERT。
- **见过哪类生成器最关键**：训练时故意拿掉某一类生成器，检测这类的错误率最多涨 40 个百分点。覆盖面比数据量更重要。
- **加噪和变速后依然领先**：最强的噪声或时间拉伸下，AASIST4 的 EER 最高 6.2%，仍低于所有公开系统在干净音频上的成绩。
- **开发集和测试集经常不一致**：12 种增强方案在开发集上的排名和测试集上几乎无关（Spearman 相关 0.15）。只看开发集选方案会选错。

**要打折扣的地方**：

- **最难的场景仍然难**：在 ASVspoof 5 上 EER 10.34%，不如只在这个集合上很强的 Nes2Net（7.47%）。其中专门针对 AASIST 类检测器优化过的对抗滤波攻击，平均 EER 10.8%。拼接真人录音片段的老式「单元选择」合成是最难的单项攻击（16.3%）。
- **商用语音最难抓**：VoiceWukong 英文部分里，OpenAI（13.8%）、Voicemaker（11.9%）、ElevenLabs（9.5%）的语音最难识别。这类语音在公开训练语料里少，而且常有后处理。
- **EER 掩盖了阈值问题**：EER 是每个测试集各自调阈值算出来的。实际部署只有一个固定阈值。固定后，ASVspoof 5 上每 6 段真语音就有 1 段被误拒（17.0%），ADD 2022 上 10.5% 的假音频被放过。上线前要用本地真语音重新校准。
- **比较对象的复现有出入**：Res2TCNGuard、ResCapsGuard 和公开的 AASIST3 在作者的复现里接近瞎猜，作者自己也说可能是预处理不一致。图里没画 AASIST3。
- **评测集由作者挑选**：15 个测试集是作者选的；合并 EER 主要受最大的两个集合（ASVspoof 5、VoiceWukong）影响。只判断整段音频真假，不覆盖部分篡改、歌声、重放攻击。

**对我们有什么用**：

- **做任何「检测生成内容」的分类器，先补数据覆盖面。** 这篇用 80 多个对照实验说明了一件常被忽视的事：换架构的收益远小于换数据。按生成器「家族」去补训练数据，比单纯堆量有效。
- **自监督编码器选型看下游泛化，不看参数量。** 6 亿参数的 W2V-BERT 胜过 1B–3B 的编码器。在金融语音风控（如电话银行的声纹防伪）场景里，这个结论可以直接参考。
- **开发集和测试集排名对不上，是评测设计要警惕的信号。** 我们做 agent 或 LLM 评测时也会遇到同样情况：只在内部开发集上挑方案，可能在真实分布上选错。

## 精读 2：ARC-AGI-3D（ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments，InfRec / Cardinal AI Lab，43▲）

**一句话**：作者在 12 个物理模拟的 3D 场景里设计了 48 个任务，每个任务配一条「写清楚步骤」和一条「只给抽象目标」的指令。10 种模型加 harness 组合里，最好的只完成 45.8%，20 名普通志愿者第一次尝试就完成 88.1%。

**它要解决什么问题**：现实里的指令常常很模糊。比如「有些包裹放太久了，有些放错了，把驿站整理好」。agent 要自己去看规则板、查日期、找错位的包裹，才知道具体该做什么。

现有基准多半二选一。一类只考「出计划」，没有边看边改的闭环。另一类考底层机械臂控制，推理错误和手抖混在一起分不清。作者想把两件事拆开：

- **指令抽象程度**：同一个任务、同一个初始状态，分「标准」和「抽象」两种说法。人工标注显示，抽象版平均省略了 66% 的关键信息（动作、对象、目的地、数量、规则等）。
- **控制层级**：High-Level 赛道只给「移动、转身、切相机、交互」这类离散动作，专门考决策。Native 赛道开放关节、底盘、夹爪的完整控制，留给端到端机器人策略。

注意：这篇不是 ARC Prize 基金会的官方作品。论文把基金会的 2D 版 ARC-AGI-3 列为相关工作，名字是借用。

**怎么做的**：

![ARC-AGI-3D 执行流程](2026-12-18-hf-daily-papers-dec18b/arc3d_pic_2.png)

*这张图看什么*：以「包裹驿站」为例。左边是抽象指令（「有些放太久了，有些放错了，把驿站整理好」），以及完成任务必需的 6 个阶段。中间是 agent 每轮拿到画面、最多下 5 个动作的循环：读规则板、查取件日期、把过期包裹搬去退货区……右边是三个评分：任务是否完成、第一轮就说出了几个必要阶段、体力（energy）剩多少。

1. **四个难度级别**：L1 直接执行；L2 要先观察才能发现场景规则（比如书按颜色归架）；L3 是更长的流程，需要规划和记忆；L4 在 L2 中途插入定时突发事件（比如下雨要关窗）。
2. **体力预算**：每局 100 单位。走 1 米扣 1，卡住每秒扣 2，无效交互扣 5，首次达成里程碑回 3。体力归零即失败。这让「乱逛乱试」有成本。
3. **被测对象**：6 个基座模型用最简 harness（只看当前画面、1,500 字笔记、最近 40 步）。另有 Claude Code（Opus 5.5）、Codex CLI（GPT-6 Astra），以及固定用 GPT-6 Astra 的两种 harness：VISTA（结构化视觉记忆）和 Continual Harness（在线积累技能和子 agent）。
4. **人类对照**：20 名团队外志愿者，10 人做标准版、10 人做抽象版，记第一次完成的结果。

**结果**（High-Level 赛道，96 个独立任务变体）：

| 配置 | 完成率 | 说明 |
|---|---|---|
| 人类（20 人，首次尝试） | 88.1% | L4 突发事件也有 80% |
| VISTA（GPT-6 Astra） | 45.8% | 最好的自动配置 |
| Codex CLI（GPT-6 Astra） | 40.6% | |
| Claude Code（Opus 5.5） | 25.0% | 同一模型最简 harness 只有 10.4% |
| 最简 harness（GPT-6 Astra） | 17.7% | 换 VISTA 后涨 28 个百分点 |
| Qwen3.5-27B / Qwen3.6-27B | 1.0% / 0% | 开源中等模型几乎做不了 |

几条要点：

- **harness 比基座模型差异更大**：同一个 GPT-6 Astra，从 17.7% 到 45.8%，只是换了记忆和工具结构。不过 VISTA 每局多用约 4.3 倍 token，不完全是同等预算比较。
- **抽象指令的劣势会在探索中缩小**：第一轮时，抽象指令让 agent 能说出的必要步骤少 17–28 个百分点。多看几轮场景后，GPT-6 Astra 和 Opus 5.5 的差距缩到 6–10 个百分点，DeepSeek 仍差 20 个百分点。
- **说出来不等于做得到**：VISTA 第一轮几乎不写计划（覆盖率 2%），最后完成的目标节点却最多。Codex CLI 和最简 harness 第一轮说得差不多，Codex CLI 实际完成的节点多近一倍。
- **突发事件几乎没解决**：231 次触发的突发事件里，agent 主动报告的只有 60 次，事件被处理掉的只有 19 次。10 个配置的 240 次 L4 任务，只成功 4 次。

**要打折扣的地方**：

- **每个任务只跑了一次**：1,200 局完整多模态运行成本太高，全部用同一个随机种子。单次结果的波动可能不小，配置之间几个百分点的差距不宜过度解读。
- **配置之间不是同等预算**：不同 harness 的提示、工具、记忆和 token 消耗都不同。比较的是整套系统，不是单一变量。
- **Native 赛道还没有 agent 成绩**：作者只用特权状态回放证明 48 个任务在物理上都能完成，没有任何端到端策略的测试结果。
- **部分指标靠 AI 辅助打分**：突发事件的「是否报告」「是否立即处理」由 AI 辅助审阅日志判定，没做人工一致性检验。完成率由模拟器判定，更可靠。

**对我们有什么用**：

- **agent 系统的提升空间在 harness。** 同一模型换 harness 涨近 30 个百分点，这和近期多篇 agent 论文的结论一致。评测自己的 agent 时，应把 harness 当作独立变量来报告。
- **「中途被打断」是值得单独测的能力。** 人类 80% 能处理突发事件，agent 不到 2%。如果我们的 agent 要跑长任务，应专门设计「插入意外事件」的测试用例。
- **抽象指令 + 体力预算的设计可以借鉴。** 给同一任务配两种说法、给探索设成本，可以拿来评测我们自己的 agent 能否从模糊需求里自己补全步骤。

## 其余论文

### Agent 评测与科学 agent

- [FEAL](https://huggingface.co/papers/2612.25628)（Scale AI）考的是 AI 自己操作实验仪器时，能否识别测量失败、及时停手。比如数细胞的 agent 面对一张空白显微图，应该先查染色是否成功，而不是报告「0 个」。12 个模型、9 个学科、90 个实验，最好的 GPT-6 Astra 只在 15 个实验上全部实例通过。一半的失败是读错测量值、把伪影当信号或证据太少就下结论；另一份抽查里 6.4% 的运行有安全违规。
- [Ageval](https://huggingface.co/papers/2612.28044) 是给跑几个小时的 agent 用的评测框架。它把任务逻辑、harness、执行环境和模型配置拆开，并同时保存交互日志和文件快照，所以中途崩溃能接着跑。请求失败率 10% 时，完成率 75.6%，两种从头重跑的方式只有 33.3% 和 37.8%；固定崩溃位置时 token 用量省 14.6%–42.8%。
- [DECIDE](https://huggingface.co/papers/2612.28106)（Tazo Labs）用 570 通真实的 AI–人类客服电话，切出 3–25 秒的片段，出了 4,867 道题。考的是音频模型能否直接从语音判断业务意图、路由、该调用哪个工具、何时插话。动机是现在的语音客服大多先转文字再决策，丢掉了语气等声学线索。

### 语言模型：压缩、解码与评测

- [In-Context Learning as a Rehearsal of Recovery for Depth Pruning](https://huggingface.co/papers/2612.29360)（HyperCLOVA X）研究删掉整层 Transformer 后再修复时，该删哪些层。思路是「上下文学习可看成隐式的权重更新」，所以删层后上下文学习能力还剩多少，能预测修复后的质量。1,600 多次删层加修复实验里，删 25% 层时它在五个模型上平均最好，成本只有逐个试的百分之几。
- [Joint Discrete Diffusion](https://huggingface.co/papers/2612.29437) 解决离散扩散语言模型「一步生成多个 token 时各自独立采样、步数少就崩」的问题。做法是在冻结的扩散模型上加一个约 10 万参数的线性链 CRF（条件随机场，建模相邻 token 依赖关系的结构）。在四个底座模型上，用一半步数就超过原生解码，吞吐 1.9 倍。
- [FaithProfile-Bench](https://huggingface.co/papers/2612.28814) 检查 LLM 给推荐系统写的自然语言用户画像，是否有交互记录支撑、是否把兴趣变化的先后顺序写对。1,021 份画像来自 10 个 LLM，按句子标了证据。现有评估器尤其抓不住时间顺序错误；作者提出把用户历史倒序后再生成画像，看描述是否跟着变。
- [Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation](https://huggingface.co/papers/2612.29327)（MBZUAI）发布石油测井解释基准 WellLogBench，1,075 道题经过 1,000 多小时专家审核。作者还写了一个把百万 token 量级的原始测井数据压成结构化上下文的 Python 库。后训练的 27B 模型得 66.9 分，接近 763B 的 DeepSeek V4.1 Flash；最好的是 GPT-5.6 Luna（71.4）。
- [ULoC](https://huggingface.co/papers/2612.27545) 是一个在合成因果模型和公开数据上预训练的表格模型。一个网络同时做三件事：观察性预测、「如果改变某变量会怎样」的干预，以及个体层面的反事实推断。摘要没给量化结果。

### 多模态与视觉

- [What to Trust, What to Learn](https://huggingface.co/papers/2612.29446)（MBZUAI）针对「多模态模型自己出题、自己答题、多数投票当标准答案」的自我进化训练。作者发现多数投票错误里 14.5%–76.7% 是所有回答一致犯错。改用冻结的目标检测器从图像里找证据当标签后，Qwen3.5-9B 在 11 个基准上的平均分从 75.58% 涨到 78.61%。
- [Rotation-Aware UAV Thermal Geo-localization](https://huggingface.co/papers/2612.23820)（纽约大学，方法名 RotSTHN）让无人机在没有 GPS 时，用热成像图匹配卫星图来定位。方法能容忍任意航向误差：把卫星图转到多个候选角度，选不确定性最低的匹配。航向误差 ±180° 时，平均误差比现有最好方法低 51%–93%。

### 机器人、世界模型与视频生成

- [ActAlign](https://huggingface.co/papers/2612.21677)（悉尼科技大学）认为 VLA（视觉-语言-动作模型）换个相机视角或机器人初始姿态就失灵，是因为 VLM 学的是「物体和语义」表示，不是「动作」表示。它用动作嵌入做密集监督去对齐 VLM 表示，不需要额外标注。仿真和真机上泛化都有提升，摘要没给具体数字。
- [Rethinking Exploration in Online RL with Diffusion-Based Robot Policies](https://huggingface.co/papers/2612.17766)（Inria）提出 PACE-GRPO，改进扩散机器人策略的 RL 探索。去噪过程保持确定，只在最终动作上加噪声；同一个偏移量贯穿整个动作块并延续到下一块；扰动只在每局的一小段时间窗内。在三个仿真基准和真机上都超过现有方法。
- [A^2-JEPA](https://huggingface.co/papers/2612.28528) 指出只用专家演示训练的 JEPA 世界模型学到的是「专家接下来会怎么做」，而不是「某个动作会造成什么后果」。做法是采数据时故意扰动专家指令，训练时再用逆动力学预测实际执行的动作。在 7 个 Meta-World 任务上，超出专家轨迹的目标成功率从 23.9% 提到 71.9%。
- [DangerWorld](https://huggingface.co/papers/2612.29367)（NVIDIA）是能按「安全 / 不安全」标签生成未来画面的驾驶世界模型。现有世界模型多用安全驾驶片段训练，即使历史画面已经很危险，也倾向生成平安的结局。用它生成的危险场景微调驾驶策略后，不安全行为减少近 80%。
- [PhyState](https://huggingface.co/papers/2612.28870)（Stability AI）从单张 RGB 图预测未来物体在 3D 空间里的位置、速度和碰撞，而不是预测像素。作者比较了五种预训练编码器，发现「感知好」不等于「预测好」，用 4D 监督比用 RGB 重建训出的隐空间更好。
- [AMoMo](https://huggingface.co/papers/2612.29449) 用单张图加一句语言指令预测接触点和后续的 3D 运动轨迹。它不生成未来画面，而是读出预训练视频扩散模型里「未来 token 关注当前画面哪里」的注意力。7 个测试集平均位移误差从 24.7 cm 降到 13.8 cm，每次预测 0.35 秒。
- [OctoPhys](https://huggingface.co/papers/2612.29445)（弗吉尼亚理工）解决视频生成里多个物理事件同时发生时互相「串」的问题，比如「香在冒烟、勺子在滴蜂蜜」被画成勺子冒烟。做法是加一个正交约束让各事件互不干扰，再加一个对齐约束让每个事件物理合理。同时发布了多事件物理基准 OctoPhysBench。

## 本期观察

**「换数据比换架构有用」今天在两个完全不同的领域出现。** AASIST4 用对照实验说明，同一架构只换训练数据，错误率从 18.9% 降到 7.3%，而各种后端变体之间只差约 2 个百分点。A^2-JEPA 的结论同构：世界模型泛化差，不是模型不够好，而是专家演示数据里动作和状态几乎一一对应，模型学不到「换个动作会怎样」。两篇的处方都是改数据的覆盖面，而不是改模型。

**agent 评测的重心在从「最终答对没有」转向「过程是否可靠」。** ARC-AGI-3D 单独计分突发事件的报告和处理，FEAL 专门考「识别测量失败、及时停手」，Ageval 保存过程快照以便重放失败原因。三篇的共同发现是：agent 最弱的不是常规步骤，而是意外——ARC-AGI-3D 里 231 次突发事件只处理掉 19 次，FEAL 里一半失败来自读错数据却继续往下做。

**世界模型今天有四篇，方向都是「少生成像素、多预测物理量」。** PhyState 预测 3D 点轨迹和碰撞，AMoMo 直接读视频模型的注意力而不生成画面，A^2-JEPA 在隐空间学动作后果，DangerWorld 则反过来专门生成危险的画面给下游策略用。前三篇都认为，下游控制要的是物理状态，不是好看的视频。

## 留给后续的问题

- AASIST4 在商用语音（OpenAI、ElevenLabs）上最弱。这些服务更新很快，检测器的有效期有多长？Arena 排行榜能否按生成器发布时间切片来回答这个问题？
- ARC-AGI-3D 里 VISTA 多用约 4.3 倍 token 换来近 30 个百分点。如果给最简 harness 同样的 token 预算（比如更长的历史窗口），差距还剩多少？
- FEAL 和 ARC-AGI-3D 都显示 agent 很少主动「停下来求助」。训练时如何奖励「正确地停手」，而不只奖励完成任务？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.23279](https://huggingface.co/papers/2612.23279) | AASIST4: A Large-Scale Study of Speech Deepfake Detection across Foundation Models, Data and Benchmarks |
| [2612.28817](https://huggingface.co/papers/2612.28817) | ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments |
| [2612.21677](https://huggingface.co/papers/2612.21677) | ActAlign: Action-Aware Representation Alignment for Generalizable Vision-Language-Action Models |
| [2612.29360](https://huggingface.co/papers/2612.29360) | In-Context Learning as a Rehearsal of Recovery for Depth Pruning |
| [2612.28044](https://huggingface.co/papers/2612.28044) | Ageval: Composable and Durable Framework for Evaluating Long-Running Agents |
| [2612.17766](https://huggingface.co/papers/2612.17766) | Rethinking Exploration in Online RL with Diffusion-Based Robot Policies |
| [2612.29445](https://huggingface.co/papers/2612.29445) | OctoPhys: Orthogonal Disentanglement of Concurrent Events for Physically Plausible Video Generation |
| [2612.28528](https://huggingface.co/papers/2612.28528) | A^2-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models |
| [2612.29437](https://huggingface.co/papers/2612.29437) | Joint Discrete Diffusion |
| [2612.29446](https://huggingface.co/papers/2612.29446) | What to Trust, What to Learn: A Grounded Learning Curriculum for Self-Evolving Large Multimodal Models |
| [2612.25628](https://huggingface.co/papers/2612.25628) | FEAL: The First Exam for Agentic Laboratories |
| [2612.29367](https://huggingface.co/papers/2612.29367) | DangerWorld for Safer Policy: Learning Safety-critical World Models for Safer Autonomous Driving Policies |
| [2612.28814](https://huggingface.co/papers/2612.28814) | FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation |
| [2612.28870](https://huggingface.co/papers/2612.28870) | PhyState: From RGB to Physics-Grounded 4D Latent World Models |
| [2612.27545](https://huggingface.co/papers/2612.27545) | ULoC: A Sparse Foundation Model for the Unified Ladder of Causation |
| [2612.29327](https://huggingface.co/papers/2612.29327) | Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation |
| [2612.29449](https://huggingface.co/papers/2612.29449) | AMoMo: The Future as a Query for World Motion Models |
| [2612.28106](https://huggingface.co/papers/2612.28106) | DECIDE Benchmark: Decision Evaluation in Calls |
| [2612.23820](https://huggingface.co/papers/2612.23820) | Rotation-Aware UAV Thermal Geo-localization with Uncertainty-Guided Heading Search |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-18 17:41 UTC（`date -u`）；`runlog check` 为 RUNLOG OK，早班（`hf89`，07:57）已跑，本份为当日第二份，后缀 `b`。
- 抓取目录 `hf90/`（先在 `/tmp/hf90`，结束后 `cp -a` 到 `~/fetch-cache/hf90`）。基线为早班快照 `hf89`。

#### 桶读数

| 桶 | hf89 | hf90（本次） | 新增 |
|---|---|---|---|
| 12-11 | 50 | 50 | 0 |
| 12-14 | 48 | 48 | 0 |
| 12-15 | 48 | 48 | 0 |
| 12-16 | 39 | 39 | 0 |
| 12-17 | 46 | 46 | 0 |
| 12-18 | 34 | 53 | 19 |
| 12-19 | — | 非列表 | — |

#### 抓取前的预测（`hf90/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-18 桶 | +10，[+3,+25] | +19 | 成立 |
| 12-17 桶 | +0–3 | +0 | 成立 |
| 12-16 / 12-15 / 12-14 / 12-11 桶 | +0–1 | +0 | 成立 |
| 12-19 桶 | 非列表 | 非列表 | 成立 |
| A | 点 11，[3,28] | 19 | 成立 |
| 消失 | 0–3 | 0 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf89` 新出现的 id | 19 |
| B | A 中没被任何 `research-notes/`、`tech-blogs/` 笔记引用过的 id（`grep -rl`） | 19 |
| B − A / A − B | | 0 / 0 |

全部 19 篇写入总览表与参考文献；早班那份未改动。

#### 全文与配图

- AASIST4（2612.23279）：HF `.md` 正常（521,605 字节）；Table 14、Table 19、§4.9、§5.3–5.5、Limitations 的数字从 `.md` 核对。图为 `<object data>` 引用的 SVG：`2612.23279v1/aasist4_arch.svg`（图 5）、`teaser.svg`（图 11），cairosvg 转 PNG（宽 1400，白底）。
- ARC-AGI-3D（2612.28817）：HF `.md` 正常（121,747 字节）；Table 2、Table 4、§4.3 数字从 `.md` 核对。原图 `2612.28817v1/pic_2.png`（图 2，文件名取自 HTML `<img src>`）。论文参考文献 [7] 为 ARC Prize Foundation 的 ARC-AGI-3，本文作者非该基金会。
- 其余 17 篇只依据 HF API 摘要写作；机构取自 API `organization` 字段，字段为空的不写机构。

---

**落盘核验（照抄脚本输出）**：① ids cited 19 not in window [] （checked 12-18 17:51 UTC vs snapshot ~/fetch-cache/hf90 7 buckets）· ② References label↔title mismatches 0（初查 6 处：PACE-GRPO / WellLogBench / RotSTHN 三个简称各出现两次，改为英文原题后为 0）· ③ figs referenced 3 unresolved [] unreferenced [] · ④ table rows 19 upvote mismatches [] · ⑤ 不在 bib 0 []。入库 19/19（3711 → 3730，逐 id 后台，0 重试）。

</details>
