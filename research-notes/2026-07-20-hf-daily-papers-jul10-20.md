# HF 每日论文 · 7 月 10–20 日：agent 的瓶颈从模型转到了 harness 代码本身

- **Date:** 2026-07-20
- **Tags:** #hf-daily-papers #digest #agent #multimodal #video #rl #distillation #long-horizon

> 本份覆盖 7 月 10 日到 20 日进入 Hugging Face Daily Papers 的 141 篇论文，按点赞数（▲）选出前 25 篇介绍。

## 今天看什么

- **改 agent 之前，先得找到「这个行为写在哪」。** 本期榜首 [Harness Handbook](https://huggingface.co/papers/2607.13285)（▲201）把 agent 的外围代码自动整理成一本「按行为组织」的手册，让改代码的 agent 能逐层找到要改的地方。**最值得读。**
- **大模型做 RL 太贵，可以在小模型上做完再「转交」。** [Direct-OPD](https://huggingface.co/papers/2607.05394)（▲131）只把小模型在 RL 中学到的「变化量」蒸馏给大模型，三个学生模型都超过了比它们弱的老师。
- **长上下文 RL 推到 200 万 token。** [LongStraw](https://huggingface.co/papers/2607.14952)（▲180）在固定 GPU 预算下做到这一点，另有单独深读（见文末链接）。
- **视频模型在往「实时交互」和「通用视觉基座」两头走。** [Vidu S1](https://huggingface.co/papers/2607.03118) 做实时交互式视频生成，[VideoChat3](https://huggingface.co/papers/2607.14935) 是全开源的视频理解模型。

本期主题分布：agent / harness 相关约 42 篇，视频与多模态约 38 篇，RL / 蒸馏 / 自进化约 16 篇。这里的 harness 指 agent 外面那层代码：拼 prompt、管状态、调工具、安排执行顺序。

## 论文总览（前 25，按 ▲）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Harness Handbook](https://huggingface.co/papers/2607.13285) | 把不断演化的 agent harness 整理成可读、可导航、可编辑的手册 | 201 |
| 2 | [LongStraw](https://huggingface.co/papers/2607.14952) | 固定 GPU 预算下把长上下文 RL 推到 2M token 以上 | 180 |
| 3 | [VideoChat3](https://huggingface.co/papers/2607.14935) | 全开源、高效的通用视频多模态大模型 | 151 |
| 4 | [Vidu S1](https://huggingface.co/papers/2607.03118) | 实时交互式视频生成模型 | 138 |
| 5 | [Weak-to-Strong via Direct-OPD](https://huggingface.co/papers/2607.05394) | 小模型做 RL，把「策略变化」蒸给大模型 | 131 |
| 6 | [Boogu-Image-0.1](https://huggingface.co/papers/2607.13125) | 开源的统一多模态理解与生成模型 | 127 |
| 7 | [Function-Aware FIM](https://huggingface.co/papers/2607.12463) | 按函数边界做「填中间」训练，给编码 agent 打底 | 105 |
| 8 | [ABot-N1](https://huggingface.co/papers/2607.10383) | 通用视觉语言导航基座模型 | 101 |
| 9 | [Ring-Zero](https://huggingface.co/papers/2607.12395) | 把 Zero-RL 扩到万亿参数以涌现推理 | 93 |
| 10 | [SEED](https://huggingface.co/papers/2607.14777) | 面向 agentic RL 的自进化 on-policy 蒸馏 | 93 |
| 11 | [Search Beyond What Can Be Taught](https://huggingface.co/papers/2607.05382) | 让视觉生成 agent 靠搜索扩展知识边界 | 86 |
| 12 | [ABot-AgentOS](https://huggingface.co/papers/2607.10350) | 带终身多模态记忆的机器人 agent 操作系统 | 84 |
| 13 | [Read It Back](https://huggingface.co/papers/2607.11886) | 预训练多模态模型可直接当文生图的奖励模型 | 82 |
| 14 | [视频生成模型是通用视觉学习器](https://huggingface.co/papers/2607.09024) | 论证视频生成模型可当通用视觉表征 | 81 |
| 15 | [Long-Horizon-Terminal-Bench](https://huggingface.co/papers/2607.08964) | 用分步奖励评测长程终端任务 | 74 |
| 16 | [SynthDocBench](https://huggingface.co/papers/2607.10400) | 长上下文视觉文档理解的可控基准 | 70 |
| 17 | [Video-Oasis](https://huggingface.co/papers/2603.29616) | 重新审视视频理解的评测方式 | 64 |
| 18 | [SearchOS-V1](https://huggingface.co/papers/2607.15257) | 开放域信息检索的多 agent 协作系统 | 62 |
| 19 | [KnowAct-GUIClaw](https://huggingface.co/papers/2607.12625) | 记忆和技能会自我进化的个人 GUI 助手 | 56 |
| 20 | [Scalable Visual Pretraining](https://huggingface.co/papers/2607.09657) | 用视觉预训练提升语言能力 | 55 |
| 21 | [Why Can't I Open My Drawer](https://huggingface.co/papers/2601.16211) | 缓解零样本组合动作识别中的「看物体猜动作」捷径 | 54 |
| 22 | [低重叠 4D 人-场景重建](https://huggingface.co/papers/2607.09125) | 拍摄视角重叠很少时重建人和场景的 4D 结构 | 53 |
| 23 | [OvisOCR2](https://huggingface.co/papers/2607.13639) | OCR 专项技术报告 | 53 |
| 24 | [BadWAM](https://huggingface.co/papers/2607.15207) | 世界-动作模型「想象对了，动作却错了」 | 49 |
| 25 | [LightMem-Ego](https://huggingface.co/papers/2607.11487) | 面向日常生活的轻量 AI 记忆 | 47 |

## 精读 1：Harness Handbook——给 agent 代码写一本「按行为查」的手册（Tencent HY LLM Frontier / Indiana / UMD / UGA / NUS，▲201）

[arXiv:2607.13285](https://huggingface.co/papers/2607.13285)

**一句话**：作者用静态程序分析加 LLM 把 agent harness 代码库自动整理成「按行为组织」的手册，再让 coding agent 按手册逐层下钻找代码，结果是修改请求的定位准确率和编辑计划质量都明显提高。

**它要解决什么问题**：agent 的能力不只取决于模型，也取决于 harness。harness 要随模型、API、环境和需求不停修改。改之前得先找到「实现某个行为的所有代码位置」，即行为定位（behavior localization）。难点在于：修改需求说的是「系统该做什么」，代码却按文件、函数、模块组织；生产级 harness 又大又耦合，一个行为常常散落在多个文件、执行阶段和状态转移里。

**怎么做的**：

1. **生成手册**：用静态分析加 LLM 辅助，从代码库自动合成一份以行为为中心的文档。每个行为条目写清目的、触发条件、输入、处理步骤、输出、异常，并链接到对应源码。
2. **渐进式披露（BGPD，Behavior-Guided Progressive Disclosure）**：coding agent 先看系统概览（L1），再看组件概览（L2），最后看具体单元（L3），逐层缩小范围。
3. **对照源码验证**：找到的候选位置要和当前源码核对，避免手册过时导致改错地方。

![Harness Handbook 结构与渐进式披露（arXiv:2607.13285 Fig.）](2026-07-20-hf-daily-papers-jul10-20/harness-handbook-x1.png)
*这张图看什么：左边是手册的分层目录（系统概览、执行阶段、状态与数据、组件），中间是一条「主循环」行为条目的写法，右边是 agent 从 L1 到 L3 逐层下钻时每层能看到的信息。*

**结果**：在两个开源 agent harness 的多种修改请求上，用手册辅助规划后，行为定位准确率和编辑计划质量都显著提升。原笔记没有记录具体数字。

**要打折扣的地方**：

- 只在两个开源 harness 上测试，生产代码库规模和耦合度可能更高。
- 手册是一次性生成的。harness 快速迭代时，手册能否自动保持同步，论文摘要里没有回答。
- 本质上是软件工程里的老问题 feature location（功能定位），新意在于 agent harness 的行为特别分散。

**对我们有什么用**：和长程 agent 工程直接相关。能力越来越多地写在 harness 里，harness 本身的可维护性就成了瓶颈；「按行为检索」而不是「按文件检索」，可以直接借鉴到我们维护 agent 代码的方式。相关整理见 [长程 agent 整理](/research-notes/2026-07-20-long-horizon-agents.md)。

## 精读 2：Direct-OPD——在小模型上做 RL，只把「变化量」交给大模型（Weak-to-Strong Generalization via Direct On-Policy Distillation，▲131）

[arXiv:2607.05394](https://huggingface.co/papers/2607.05394)

**一句话**：Direct-OPD 先在小模型上做 RL，再把「RL 前后小模型策略的差别」当作奖励教给大模型，结果三个学生模型的 AIME24 成绩都超过了这个较弱的老师。

**它要解决什么问题**：RLVR（reinforcement learning with verifiable rewards，用可自动判对错的奖励做强化学习）是提升推理的常用配方，但每换一个更大的模型都要重跑一遍，大模型生成大量 rollout（训练时的试答）非常贵。一个想法是在便宜的小模型上做 RL，再把成果迁移给大模型。问题是直接蒸馏「RL 后的小模型」，会把小模型自身的能力局限也一起教给大模型。

**怎么做的**：

1. 在小模型上跑 RL，得到 RL 前（pre-RL）和 RL 后（post-RL）两个版本。
2. 对学生模型生成的每个回答，计算这两个版本概率的对数比 log(π_post / π_pre)。它只反映「RL 到底改变了什么」，不包含小模型本身的水平。
3. 把这个对数比当作逐 token 的稠密奖励，用 OPD（on-policy distillation，让学生在自己生成的回答上向老师学习）训练大模型。

![Direct-OPD 与普通 OPD 的训练曲线对比，以及弱到强泛化结果（arXiv:2607.05394 Fig.）](2026-07-20-hf-daily-papers-jul10-20/w2s-opd-x1.png)
*这张图看什么：左图里 Direct-OPD（蓝）的 AIME24 avg@32 一路涨到约 0.63，普通 OPD（红）反而掉到 0.50 左右、低于老师，说明直接学 RL 后的小模型会连它的局限一起学；右图是三个学生用同一个弱老师（老师自身 28.5 分）训练后的提升。*

**结果**（AIME24 avg@32，即每题采样 32 次的平均正确率）：

| 学生模型 | 训练前 | Direct-OPD 后 | 提升 |
|---|---|---|---|
| Qwen3-1.7B | 约 48 | 约 62 | +14.1 |
| Qwen3-4B | 72.6 | 77.7 | +5.1 |
| R1-Distill-7B | 约 56 | 约 63 | +6.4 |

老师自己只有 28.5 分，三个学生训练后都远高于它。这说明迁移过去的是「RL 带来的改进方向」，而不是老师的能力上限。小模型收益最大，4B 模型基础已经高，涨幅较小。

**要打折扣的地方**：

- 只报告了数学（AIME24）。在 agent 长程任务、创意写作、多轮对话等没有可验证奖励的领域是否成立，未知。
- 方法的前提是老师的「策略变化」本身是有益的；没有可验证奖励时，这一点难以保证。
- 原笔记里部分数字只记到整数位（如 48.x），表中「约」字即此意。

**对我们有什么用**：大模型 RL 越来越贵，「小模型上做实验、把增量迁移到大模型」值得关注。本期 SEED（#10）的自进化蒸馏、Ring-Zero（#9）的万亿参数 Zero-RL 也在从不同角度降低后训练成本。相关背景见 [推理努力度综述](/research-notes/2026-07-20-blog-reasoning-effort.md)。

## 其余论文

### Agent 与长程任务

- **LongStraw**（#2，▲180）：固定 GPU 预算下用 GRPO 把长上下文 RL 推到 2M token 以上。单独深读见 [`2026-07-20-longstraw-longcontext-rl.md`](/research-notes/2026-07-20-longstraw-longcontext-rl.md)。
- **Long-Horizon-Terminal-Bench**（#15，▲74）：用分步的稠密奖励评测 agent 在长程终端任务上的表现。
- **SearchOS-V1**（#18，▲62）：多个 agent 协作做开放域信息检索。
- **KnowAct-GUIClaw**（#19，▲56）：个人桌面 GUI 助手，记忆和技能会在使用中自我积累。
- **AgentCompass**（▲39）：统一的 agent 能力评测基础设施。

### 视频理解与生成

- **VideoChat3**（#3，▲151）：全开源、高效的通用视频多模态大模型。
- **Vidu S1**（#4，▲138）：实时交互式视频生成，把视频生成从离线渲染推向交互。
- **视频生成模型是通用视觉学习器**（#14，▲81）：论证视频生成模型学到的表征可用于一般视觉任务。
- **Video-Oasis**（#17，▲64）与 **SynthDocBench**（#16，▲70）：前者重新审视视频理解评测，后者是可控的长上下文视觉文档理解基准。
- **低重叠 4D 人-场景重建**（#22，▲53）与 **MetaView**（▲35，单目新视角合成）：4D / 3D 视觉方向。

### 统一多模态理解与生成

- **Boogu-Image-0.1**（#6，▲127）：开源的统一多模态理解加生成模型。
- **Read It Back**（#13，▲82）：发现预训练多模态大模型可以直接当文生图的零样本奖励模型，省掉专门训练奖励模型。
- **Concurrent Image Understanding and Generation**（▲30）：理解和生成同时进行并自我纠错。
- **OvisOCR2**（#23，▲53）：OCR 专项技术报告。

### RL、蒸馏与训练

- **Ring-Zero**（#9，▲93）：把 Zero-RL（不经监督微调直接做 RL）扩到万亿参数，观察推理能力涌现。
- **SEED**（#10，▲93）：面向 agentic RL 的自进化 on-policy 蒸馏。
- **Search Beyond What Can Be Taught**（#11，▲86）：把自进化思路用到视觉生成 agent 上。
- **Function-Aware FIM**（#7，▲105）：FIM（fill-in-the-middle，给出前后文让模型补中间）按函数边界来做，用作编码 agent 基座的中期训练。

### 具身、机器人与世界模型

- **ABot-N1**（#8，▲101）：通用视觉语言导航基座模型。
- **ABot-AgentOS**（#12，▲84）：带终身多模态记忆的机器人 agent 操作系统，让机器人跨任务积累经验。
- **Xiaomi-Robotics-1 / U0**（▲36 / 43）：VLA（视觉-语言-动作）模型的规模化与统一具身数据合成。
- **BadWAM**（#24，▲49）：世界-动作模型的一种失效方式：模型对未来的想象是对的，执行的动作却是错的。

### 记忆、效率与其他

- **LightMem-Ego**（#25，▲47）：面向日常生活的轻量 AI 记忆。
- **RAGU**（▲31）：多步 GraphRAG 引擎，加紧凑的领域适配。
- **xHC**（Expanded Hyper-Connections，▲36）与 **KronQ**（▲32，用 Kronecker 分解近似 Hessian 做 LLM 量化）：架构和量化方面的效率工作。
- **Scalable Visual Pretraining for Language Intelligence**（#20，▲55）：用视觉预训练反过来提升语言能力。
- **Why Can't I Open My Drawer?**（#21，▲54）：零样本组合动作识别里，模型常靠「看到抽屉就猜开抽屉」走捷径，这篇想缓解它。
- **AdvancedMathBench**（▲32）：高等数学推理基准。
- **From Pixels to States**（▲32）：重新思考交互式世界模型该用什么状态表示。
- **KeyFrame-Compass / MultiRef-Compass / Blind-Spots-Bench**（▲37 / 32 / 31）：又一批多模态评测基准。
- **Cura 1T**（▲32）：面向医疗 agent 的万亿参数专用模型。
- **Loop the Loopies!**（▲31）：探索循环 / 迭代结构，原笔记只有标题，内容未读。

## 本期观察

**agent 的竞争点在往系统工程移。** 榜首两篇 Harness Handbook 和 LongStraw，加上 SEED、SearchOS、KnowAct、AgentCompass、Long-Horizon-Terminal-Bench，讲的都不是换更强的模型，而是 harness 好不好维护、长程 RL 训不训得动、长程能力测不测得出来。

**「小模型上做 RL，把增量迁到大模型」开始成为常见思路。** Direct-OPD 蒸馏策略变化，SEED 做自进化蒸馏，Ring-Zero 直接把 Zero-RL 推到万亿参数。三者都在回应同一个问题：大模型后训练太贵。

**评测基准越来越碎。** 本期 Compass / Bench 类论文很多，每个只测一小块能力。缺少一个像 RULER（检验长上下文模型实际有效长度的基准）那样能「戳穿虚标」的统一 agent 评测。

## 值得继续追的问题

1. Harness Handbook 的手册能否跟随代码自动更新？harness 快速迭代时定位准确率会不会下降？
2. Direct-OPD 在没有可验证奖励的领域（agent、创意、多轮对话）还成立吗？
3. 视频生成模型当通用视觉基座，在下游理解任务上和专门的视觉编码器相比性价比如何？

## 参考文献

本期 141 篇已入 `references.bib`（个别未上 arXiv 索引的除外）。下表列前 25 篇。

| arXiv | 标题 |
|---|---|
| [2607.13285](https://huggingface.co/papers/2607.13285) | Harness Handbook |
| [2607.14952](https://huggingface.co/papers/2607.14952) | LongStraw（另见本项目深读） |
| [2607.14935](https://huggingface.co/papers/2607.14935) | VideoChat3 |
| [2607.03118](https://huggingface.co/papers/2607.03118) | Vidu S1 |
| [2607.05394](https://huggingface.co/papers/2607.05394) | Weak-to-Strong Generalization via Direct On-Policy Distillation |
| [2607.13125](https://huggingface.co/papers/2607.13125) | Boogu-Image-0.1 |
| [2607.12463](https://huggingface.co/papers/2607.12463) | Function-Aware FIM |
| [2607.10383](https://huggingface.co/papers/2607.10383) | ABot-N1 |
| [2607.12395](https://huggingface.co/papers/2607.12395) | Ring-Zero |
| [2607.14777](https://huggingface.co/papers/2607.14777) | SEED |
| [2607.05382](https://huggingface.co/papers/2607.05382) | Search Beyond What Can Be Taught |
| [2607.10350](https://huggingface.co/papers/2607.10350) | ABot-AgentOS |
| [2607.11886](https://huggingface.co/papers/2607.11886) | Read It Back |
| [2607.09024](https://huggingface.co/papers/2607.09024) | Video Generation Models are General-Purpose Vision Learners |
| [2607.08964](https://huggingface.co/papers/2607.08964) | Long-Horizon-Terminal-Bench |
| [2607.10400](https://huggingface.co/papers/2607.10400) | SynthDocBench |
| [2603.29616](https://huggingface.co/papers/2603.29616) | Video-Oasis |
| [2607.15257](https://huggingface.co/papers/2607.15257) | SearchOS-V1 |
| [2607.12625](https://huggingface.co/papers/2607.12625) | KnowAct-GUIClaw |
| [2607.09657](https://huggingface.co/papers/2607.09657) | Scalable Visual Pretraining for Language Intelligence |
| [2601.16211](https://huggingface.co/papers/2601.16211) | Why Can't I Open My Drawer |
| [2607.09125](https://huggingface.co/papers/2607.09125) | 4D Human-Scene Reconstruction |
| [2607.13639](https://huggingface.co/papers/2607.13639) | OvisOCR2 |
| [2607.15207](https://huggingface.co/papers/2607.15207) | BadWAM |
| [2607.11487](https://huggingface.co/papers/2607.11487) | LightMem-Ego |

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 覆盖范围：2026-07-10 ~ 07-20（上一份 digest 覆盖至 07-09）。
- 逐日调用 HF `daily_papers` API（`limit=100&sort=publishedAt`）。07/11–12、07/18–19 为周末投稿空档（0 篇）。
- 合计 141 篇唯一论文，与上一份 digest 无重叠，按 upvotes 降序取 Top 25。
- 主题计数：Agent / Harness 42 篇，视频 / 多模态 38 篇，RL / 蒸馏 / 自进化 16 篇。

#### 入库与核验

- 所有引用为真实 HF / arXiv 链接；141 篇已经 `add_paper.py` 核验入 `references.bib`，个别未上 arXiv 索引的除外。
- 精读配图取自各自 arXiv HTML。
- 本期无 `~/fetch-cache/` 快照，未跑 `hf_digest_verify.py`。

</details>
