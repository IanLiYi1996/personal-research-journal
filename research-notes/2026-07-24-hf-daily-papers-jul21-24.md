# HF 每日论文 · 7 月 21–24 日：世界模型能在一张游戏显卡上实时跑了

- **Date:** 2026-07-24
- **Tags:** HF-Daily-Papers, 世界模型, 具身智能, 视频生成, Agent, 扩散模型, RL, digest
- **覆盖范围:** 2026-07-21 ~ 07-24，共 96 篇新论文，按点赞数（▲）选前 25 篇介绍。

## 今天看什么

- **交互式世界模型第一次能在消费级单卡上无限跑。** [ABot-World-0](https://hf.co/papers/2607.19191)（▲203）在一张 RTX 5090 上以 720P、最高 16 帧/秒生成可用键盘操控的虚拟世界，显存约 19 GiB。**最值得读。**
- **具身预训练让模型「越大空间推理越好」。** [RynnBrain 1.1](https://hf.co/papers/2607.17977)（▲191）发现，原版 Qwen3.5 在空间认知任务上越大越差（-39.2%），加了具身预训练后越大越好（+38.6%）。
- **本期前 10 里一半是世界模型或具身智能。** 除上面两篇，还有 EvolvingWorld、Open-AoE、Generative World Renderer。
- **视频「第几秒发生了什么」做成通用能力。** [TimeLens2](https://hf.co/papers/2607.17423)（▲162）让多模态大模型做通用的视频时序定位。

## 论文总览（前 25，按 ▲）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [ABot-World-0](https://hf.co/papers/2607.19191) | 单张桌面 GPU 上无限 rollout 的交互世界模型 | 203 |
| 2 | [RynnBrain 1.1](https://hf.co/papers/2607.17977) | 更强、跨多种机器人本体的具身基础模型 | 191 |
| 3 | [TimeLens2](https://hf.co/papers/2607.17423) | 多模态大模型做通用视频时序定位 | 162 |
| 4 | [DataFlow-Harness](https://hf.co/papers/2607.16617) | 用代码 agent 编辑 LLM 数据管线的平台 | 124 |
| 5 | [DeepSearch-World](https://hf.co/papers/2607.07820) | 在可验证环境里让深度搜索 agent 自蒸馏 | 87 |
| 6 | [EvolvingWorld](https://hf.co/papers/2607.17250) | 角色扮演 agent 与世界模型协同进化 | 86 |
| 7 | [SWE-Pruner Pro](https://hf.co/papers/2607.18213) | 用代码模型自身信号剪枝代码上下文 | 74 |
| 8 | [文本模板 token 是隐式语义寄存器](https://hf.co/papers/2607.19139) | 扩散 Transformer 里模板 token 暗中存语义 | 70 |
| 9 | [Generative World Renderer](https://hf.co/papers/2607.18703) | 「游玩速度」的生成式世界渲染器 | 67 |
| 10 | [Open-AoE](https://hf.co/papers/2607.14183) | 开放的第一人称操作数据集与工具链 | 64 |
| 11 | [Mage-Flow](https://hf.co/papers/2607.19064) | 高效原生分辨率图像生成与编辑基座 | 60 |
| 12 | [HOMIE](https://hf.co/papers/2607.18217) | 以人和物体为中心的视频个性化 | 54 |
| 13 | [SLAI T-Rex](https://hf.co/papers/2607.20145) | 在昇腾 SuperPOD 上对 DeepSeek-V4 全参后训练 | 54 |
| 14 | [AlayaWorld](https://hf.co/papers/2607.18367) | 交互式长时域世界建模完整技术报告 | 49 |
| 15 | [Apple-π](https://hf.co/papers/2607.16401) | 面向物理智能的「看视频思考」基准 | 41 |
| 16 | [AREX](https://hf.co/papers/2607.21461) | 递归自我改进的深度研究 agent | 37 |
| 17 | [Subliminal Clocks](https://hf.co/papers/2607.01774) | 扩散语言模型内部存在潜在的时间建模 | 36 |
| 18 | [FlowMimic](https://hf.co/papers/2607.18227) | 不需要掩码、用像素对扭曲流做在线视频编辑 | 35 |
| 19 | [GigaChat Audio](https://hf.co/papers/2607.10387) | 能感知时间的大音频语言模型 | 35 |
| 20 | [Stale but Stable](https://hf.co/papers/2607.18722) | 按数据陈旧程度自适应调整异步 RL 的信赖域 | 31 |
| 21 | [GigaAM Multilingual](https://hf.co/papers/2607.10371) | 面向低资源语言的语音基础模型 | 30 |
| 22 | [Self Gradient Forcing](https://hf.co/papers/2607.20368) | 原生长视频外推 | 29 |
| 23 | [Group Entropy-Controlled PO](https://hf.co/papers/2607.16850) | 控制组内熵的策略优化 | 28 |
| 24 | [ReflectWorld-MM](https://hf.co/papers/2607.09759) | 面向开放视频流、以实体为中心的多模态记忆 | 26 |
| 25 | [SeerGuard](https://hf.co/papers/2607.15550) | 用世界模型预测后果来保护手机 GUI agent | 24 |

## 精读 1：ABot-World-0——把无限交互世界塞进一张桌面显卡（▲203）

[arXiv:2607.19191](https://hf.co/papers/2607.19191)

**一句话**：ABot-World-0 把交互式世界模型当成系统工程来做，从数据、动作表示、训练到推理加速一起改，结果是 720P 的可操控世界能在单张 RTX 5090 上最高 16 帧/秒无限生成。

**它要解决什么问题**：交互式世界模型（玩家按键，模型实时生成下一帧画面）已经「能生成」，难点在四件互相牵连的事：训练数据从哪来、玩家意图怎么表示、长时间生成画面会漂移、怎样实时部署。

**怎么做的**（骨干是 Wan2.2 DiT，DiT 即扩散 Transformer）：

1. **数据引擎**：从 AAA 游戏、仿真、互联网视频三个来源，由 agent 自主采集，经过 6 个维度共 14 项检查过滤，再做结构化标注，和模型训练评估形成闭环（见下图）。
2. **动作就是键盘**：只用原始键盘输入当交互信号。每帧 8 维（WASD 移动 + IJKL 转向），4 帧打包成一个 32 维 token，与视频压缩的时间步对齐，加到图像块嵌入上。
3. **角色不走样**：把角色标准图编码成「身份 token」放进记忆模块，视频 token 可以看它、它不看视频 token。
4. **四段训练**：先训一个看全时段的双向老师 → 转成逐帧往后生成的因果学生 → 用 ODE 蒸馏压到少步生成 → 用 LongForcing（在长时段上对齐分布）抑制漂移。
5. **推理加速**：轻量解码器 LightVAE、FP8 低比特 DiT、SageAttention2、Fast-RoPE，以及**大小固定的局部 KV cache**（旧的滚动淘汰，显存不随生成时长增长）。

![ABot-World-0 的数据引擎](2026-07-24-hf-daily-papers-jul21-24/abot-world0-fig1.png)
*这张图看什么：三类数据源经 agent 自动采集、14 项质量检查、结构化标注后进入训练，评估结果再反馈回采集，形成闭环。*

**结果**（单卡 RTX 5090）：

| 配置 | 帧/秒 | 峰值显存 |
|---|---|---|
| 基础版 / 只加 SageAttention2 | 显存不够（OOM） | — |
| 加 LightVAE（第一个能跑的配置） | 9.1 | 20.5 GiB |
| 再加 FP8（DiT 单步 1191→845 ms） | 12.4 | 15.9 GiB |
| 再加 Fast-RoPE | 13.3 | 19.3 GiB |
| 全部打开 | 最高 16 | 约 19 GiB |

不做系统优化根本放不进一张卡，每一层优化都在提速。按键到首帧的延迟是 1.2 秒，分辨率 1280×704。在 WorldRoamBench 上和 Genie 3、HappyOyster、LingBot-World、HY-World 1.5 比，动作保真、轨迹跟随、物理、记忆各项得分都强。60 秒生成的后半段，LongForcing 的画质（HPSv3）和伪影指标明显好于 Causal-Forcing 基线。模型还表现出碰撞、水痕、雪地脚印、墙体阻挡等物理现象，可以连续生成小时级甚至天级。

**要打折扣的地方**：

- 对比基准 WorldRoamBench 上的具体分数原笔记没有记录，「各项都强」是概括。
- 作者自己承认：过度锚定会限制运动幅度；复杂、连续或语义层面的指令还不支持，目前只有键盘。
- 主要在游戏类场景验证，开放世界效果未知。

**对我们有什么用**：约 19 GiB 显存意味着消费级单卡能跑类 Genie 的能力。用世界模型给 agent 当训练或测试环境的成本在下降，这和 agent 评估相关。

## 精读 2：RynnBrain 1.1——跨机器人本体的具身基座（▲191）

[arXiv:2607.17977](https://hf.co/papers/2607.17977)

**一句话**：RynnBrain 1.1 在 Qwen3.5 上加入时空记忆和物理世界对齐的预训练，做出 2B 到 122B 的具身模型族，部署到三种真实机器人上，并让空间推理能力随模型变大而变好。

**它要解决什么问题**：具身智能（让模型控制真实机器人）需要感知、空间推理、定位、规划一起做，而且通常每种机器人要单独训。另一个问题是通用视觉语言模型的空间认知不一定随规模变好。

**怎么做的**：

1. **基座**：在 Qwen3.5 上做 decoder-only 视觉语言模型（视觉编码器 + 投影层 + LLM），三个规模（2B、9B、122B-A10B，后者指总参数 122B、每次激活 10B）共用架构，用 DeepStack 和 Interleaved MRoPE 做多模态融合与长时空位置编码。
2. **两条预训练原则**：时空记忆，以及物理世界对齐（grounding）。图像坐标映射成 0–1000 的整数当文本 token 预测；3D 定位预测 9 维框（中心、尺寸、朝向）。
3. **跨本体**：定义 81 维统一动作空间，每种机器人只用其中自己有的维度，部署到 Unitree G1、Astribot-S1、天玑无极。
4. **相比 1.0 的新东西**：接触点预测（中心加角度，替代旧的四角抓取框），以及 2B / 9B 的原生 3D 定位。

![RynnBrain VLA 架构与 81 维统一动作空间](2026-07-24-hf-daily-papers-jul21-24/rynnbrain-fig-arch.png)
*这张图看什么：左边是指令、观测、状态和带噪动作进入 RynnBrain 后去噪出动作；右边是 Franka、Aloha、无极手、Astribot 如何映射到同一个 81 维动作空间（手臂关节 14 + 末端 18 + 手 40 + 夹爪 2 + 躯干 4 + 头 3）。*

**结果**：

| 基准 | 成绩 |
|---|---|
| VSI-Bench / MMSI / RefSpatial（122B-A10B） | 75.0 / 52.0 / 79.1，作者称全面 SOTA |
| MindCube（9B） | 56.6 → 86.9 |
| RefSpatial 随规模 | 2B 58.5 → 9B 67.2 → 122B 79.1 |
| 3D 定位 SUN RGB-D（AP@15） | 2B 34.28 → 9B 41.12 |
| 真机成功率 | RynnBrain-VLA 86.67%，基于 Qwen 的 VLA 60.00%；通用版 91.67% |

最值得注意的是规模曲线：推理密集的认知任务上，具身预训练后的模型随规模提升 38.6%，原版 Qwen3.5 在同样任务上随规模下降 39.2%。也就是说，具身预训练改变了「变大是否变好」的方向。真机上比同基座的 VLA 高约 27 个百分点。

**要打折扣的地方**：

- 「扭转 scaling」只在 Qwen3.5 一个基座上验证，换基座、换任务分布是否成立未知。
- 真机成功率的任务数和试验次数原笔记未记录。
- SOTA 为作者自报。

**对我们有什么用**：和多模态模型的空间推理有关。「通用模型越大空间认知越差」这一现象，提醒我们评估多模态模型时不能默认规模越大越好。

## 其余论文

### 世界模型

- **EvolvingWorld**（▲86）：开放 schema 的框架，让角色扮演 agent 和世界模型在交互式文学世界里互相塑造。
- **Generative World Renderer at the Speed of Play**（▲67）：主打「游玩速度」的生成式渲染器，和 ABot 一样在攻实时性。
- **AlayaWorld**（▲49）：交互式长时域世界建模的完整技术报告，核心是长时间保持一致。
- **ReflectWorld-MM**（▲26）：面向开放视频流、以实体为中心的多模态记忆，针对世界模型长期记忆漂移。
- **SeerGuard**（▲24）：反过来用世界模型：先预测 GUI agent 某个动作的后果，再决定是否拦下，当安全护栏。

### 具身智能

- **Open-AoE**（▲64）：开放的第一人称（egocentric）操作数据集加工具链，补具身学习的数据缺口。
- **Apple-π**（▲41）：「看视频思考」基准，测模型对物理规律的理解。

### 视频理解与生成

- **TimeLens2**（▲162）：多模态大模型做通用视频时序定位（temporal grounding，回答「某件事在第几秒发生」）。
- **HOMIE**（▲54）：以人和物体为中心的视频个性化。
- **FlowMimic**（▲35）：不用掩码，用像素对的扭曲流场生成在线视频编辑数据。
- **Self Gradient Forcing**（▲29）：原生长视频外推，缓解逐帧生成时的画面漂移。

### Agent 与 RL

- **DataFlow-Harness**（▲124）：把 LLM 数据管线做成可由代码 agent 编辑的平台。
- **DeepSearch-World**（▲87）：在可验证环境里让深度搜索 agent 自我蒸馏。
- **AREX**（▲37）：能递归自我改进的深度研究 agent。
- **Stale but Stable**（▲31）与 **Group Entropy-Controlled PO**（▲28）：前者在异步 RL 中按样本陈旧程度调整信赖域，后者控制策略熵，都在解决 RL 训练稳定性。

### 扩散模型的机理发现

- **Text Template Tokens Are Implicit Semantic Registers**（▲70）：扩散 Transformer 里提示词模板的 token 在暗中充当语义寄存器。
- **Subliminal Clocks**（▲36）：扩散语言模型内部存在潜在的「时钟」，即对时间的隐式建模。

### 音频、训练系统与其他

- **GigaChat Audio**（▲35）与 **GigaAM Multilingual**（▲30）：Sber 的时间感知大音频模型和低资源语言语音基座。
- **SLAI T-Rex**（▲54）：在昇腾 SuperPOD 上对 DeepSeek-V4 家族做全参数后训练，是国产算力加国产模型的后训练实践。
- **Mage-Flow**（▲60）：高效的原生分辨率图像生成与编辑基座。
- **SWE-Pruner Pro**（▲74）：标题意为「代码模型早就知道该剪什么」，用模型自身信号裁剪代码上下文。

## 本期观察

**世界模型的焦点已经不在「能不能生成」。** 本期前 10 里一半是世界模型或具身，比的是实时（ABot 单卡 16 帧/秒、Generative World Renderer）、长时（AlayaWorld、Self Gradient Forcing）、记忆（ReflectWorld-MM）、协同进化（EvolvingWorld），甚至拿来当安全预判（SeerGuard）。

**具身预训练可能改变规模规律。** RynnBrain 的 +38.6% 对 -39.2% 是本期最重要的单个发现。加上 81 维统一动作空间覆盖三种机器人，具身方向在从「每台机器人单独训」走向「一个基座通用」。

**国产模型、算力和具身落地在形成闭环。** RynnBrain 建在 Qwen3.5 上，SLAI T-Rex 在昇腾上训 DeepSeek-V4，从基座到算力、后训练、具身部署都有国产方案。

## 值得继续追的问题

- ABot 的固定大小 KV cache 加 LongForcing，能否用到非游戏、开放世界以及连续或语义层面的控制？
- 具身预训练扭转规模曲线，换掉 Qwen3.5 基座还成立吗？
- 世界模型和具身基座什么时候合流，即用世界模型当具身 agent 的训练环境？SeerGuard 已经在用世界模型预测动作后果。
- 扩散 Transformer 的「隐式语义寄存器」「潜在时钟」这类发现，能否用来改进可控生成？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2607.19191](https://hf.co/papers/2607.19191) | ABot-World-0 |
| [2607.17977](https://hf.co/papers/2607.17977) | RynnBrain 1.1 |
| [2607.17423](https://hf.co/papers/2607.17423) | TimeLens2 |
| [2607.16617](https://hf.co/papers/2607.16617) | DataFlow-Harness |
| [2607.07820](https://hf.co/papers/2607.07820) | DeepSearch-World |
| [2607.17250](https://hf.co/papers/2607.17250) | EvolvingWorld |
| [2607.18213](https://hf.co/papers/2607.18213) | SWE-Pruner Pro |
| [2607.19139](https://hf.co/papers/2607.19139) | Text Template Tokens Are Implicit Semantic Registers |
| [2607.18703](https://hf.co/papers/2607.18703) | Generative World Renderer at the Speed of Play |
| [2607.14183](https://hf.co/papers/2607.14183) | Open-AoE |
| [2607.19064](https://hf.co/papers/2607.19064) | Mage-Flow |
| [2607.18217](https://hf.co/papers/2607.18217) | HOMIE |
| [2607.20145](https://hf.co/papers/2607.20145) | SLAI T-Rex |
| [2607.18367](https://hf.co/papers/2607.18367) | AlayaWorld |
| [2607.16401](https://hf.co/papers/2607.16401) | Apple-π |
| [2607.21461](https://hf.co/papers/2607.21461) | AREX |
| [2607.01774](https://hf.co/papers/2607.01774) | Subliminal Clocks |
| [2607.18227](https://hf.co/papers/2607.18227) | FlowMimic |
| [2607.10387](https://hf.co/papers/2607.10387) | GigaChat Audio |
| [2607.18722](https://hf.co/papers/2607.18722) | Stale but Stable |
| [2607.10371](https://hf.co/papers/2607.10371) | GigaAM Multilingual |
| [2607.20368](https://hf.co/papers/2607.20368) | Self Gradient Forcing |
| [2607.16850](https://hf.co/papers/2607.16850) | Group Entropy-Controlled Policy Optimization |
| [2607.09759](https://hf.co/papers/2607.09759) | ReflectWorld-MM |
| [2607.15550](https://hf.co/papers/2607.15550) | SeerGuard |

以上均为 HF Daily Papers 真实链接；精读数据引自各自 arXiv 全文。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- HF `daily_papers` API 逐日抓取，4 天共 96 篇新论文（07-21: 37 / 07-22: 25 / 07-23: 20 / 07-24: 14），已按 arXiv ID 对照上一份 digest 去重。
- 按 upvotes 降序取 Top 25。原总览表另有「日期」「主题」两列，按日期：07-21 为 #2、#3、#5、#6、#7、#10、#12、#15、#18、#19、#21、#23、#24、#25；07-22 为 #1、#4、#8、#9、#11、#14、#17、#20；07-23 为 #13、#22；07-24 为 #16。
- 世界模型类计 7 篇，具身 4 篇，视频 5 篇，Agent / RL 5 篇。

#### 相关笔记（原文中的交叉引用）

- 上一份：[[2026-07-20-hf-daily-papers-jul10-20]]。
- RynnBrain 基于 Qwen3.5，与同周架构横评 [[2026-07-21-raschka-llm-architecture-comparison]] 里补录的 Qwen3.5 呼应；原笔记判断「Qwen3.5 已是国产具身 / Agent 的默认基座」。SLAI T-Rex 与该笔记中的 DeepSeek-V4-Pro 呼应。
- DeepSearch-World 呼应 [[2026-07-17-agentic-rl-credit-and-unified-multimodal]] 的信用分配主线；Stale but Stable / Group Entropy-Controlled PO 延续 SAO 那条异步 RL 主线。
- ABot-World-0 的 reference-character 记忆模块使用固定负 temporal RoPE 索引 + 非对称注意力。

#### 核验

- 本期无 `~/fetch-cache/` 快照，未跑 `hf_digest_verify.py`。

</details>
