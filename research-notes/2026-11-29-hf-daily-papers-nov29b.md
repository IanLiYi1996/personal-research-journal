# HF 每日论文 · 11 月 29 日下午：OCR 错误率降了 2.7 倍，「不改学生错字」却几乎没进步

> 本份是 11-29（周日）下午的第二份。周末 Hugging Face 没有新论文进来，所以这里把 11-25 至 11-27 三天里早上那份 [[2026-11-29-hf-daily-papers-nov25-29]] 没挑到的 22 篇全部补完。这批论文大多是 3D、视频生成和机器人，离主线较远，下面按「对评测方法有没有可借的东西」来挑重点。

## 今天看什么

- **一个 1B 的手写 OCR 模型，字符错误率比 235B 的大模型低一半多，但它要解决的核心问题没解决。** [Escriba-OCR](https://huggingface.co/papers/2611.29874) 要求「学生写错的字原样转出来」。微调后错误率从 5.6% 降到 2.06%，可「保留错字」这一项和最强基线在统计上分不开，仍有约 60% 的错字被悄悄改对。**最值得读。**
- **评测用的「标准答案」自己有将近一半是错的。** 同一篇论文里，作者人工复核 89 个案例，发现 45% 是数据集的参考转录本身写错了。
- **把一个分数拆成两个，才看得见问题。** [EEGJev](https://huggingface.co/papers/2611.32100) 的脑电问答模型「听懂问题问什么」达到 99.70%，「答对」只有 62.04%。只报一个总准确率会把两件事混在一起。
- **「模型被已有上下文带着走」在视频里也出现了。** [Residual Guidance](https://huggingface.co/papers/2611.32820) 发现流式视频生成换了 prompt 后，画面还继续跟着旧 prompt 走。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [FoundSurface](https://huggingface.co/papers/2611.34128) | 不需要相机位姿，直接从图像前馈重建连续 3D 表面 | 18 |
| 2 | [Target-Part Preference Optimization](https://huggingface.co/papers/2611.30472) | 用 DPO 让部件级 3D 生成器用少量标注完成适配 | 17 |
| 3 | [LeadVLA](https://huggingface.co/papers/2611.30149) | 机器人给人领路：把「走路线」和「看跟随者反应」分开 | 12 |
| 4 | [RoomTokens](https://huggingface.co/papers/2611.30219) | 在结构化 token 上做掩码扩散来生成室内场景 | 11 |
| 5 | [iMFPO](https://huggingface.co/papers/2611.33922) | 一步 flow 策略在线 RL 时，修正动作分布漂移 | 11 |
| 6 | [Residual Guidance](https://huggingface.co/papers/2611.32820) | 流式视频换 prompt 后仍跟着旧 prompt 走的问题 | 10 |
| 7 | [PINE](https://huggingface.co/papers/2611.29389) | 一步扩散同时输出点图、法线和实例 | 7 |
| 8 | [Align the Pair, Not the Sample](https://huggingface.co/papers/2611.29547) | 一步生成器的表征对齐损失该加在哪条输入路径 | 3 |
| 9 | [Interpretable Prototype-Conditioned Adaptation](https://huggingface.co/papers/2611.25848) | 天气预报中用显式原型区分局地演化 | 3 |
| 10 | [LiveVAE](https://huggingface.co/papers/2611.34912) | 因果窗口注意力的流式视频 VAE，编码解码都加速 | 3 |
| 11 | [LookAnything](https://huggingface.co/papers/2611.32351) | 注视跟随（看人在看哪里）的基础模型 | 2 |
| 12 | [ReFocus](https://huggingface.co/papers/2611.32639) | 按任务进度把练习集中到长程操作的卡点 | 2 |
| 13 | [Escriba-OCR](https://huggingface.co/papers/2611.29874) | 手写作文照原样转录，不把学生的错字改对（精读） | 2 |
| 14 | [Change the Base, Change the Game](https://huggingface.co/papers/2611.32002) | 全色锐化改从清晰的全色图出发 | 2 |
| 15 | [SPARC](https://huggingface.co/papers/2611.34064) | 几何引导的注意力剪枝，兼做相机控制与场景记忆 | 2 |
| 16 | [OmniPersist](https://huggingface.co/papers/2611.32473) | 镜头转开再转回，视野外的运动物体仍保持一致 | 2 |
| 17 | [SIA](https://huggingface.co/papers/2611.33894) | 只迁移示范图对里用户选中的那部分编辑 | 2 |
| 18 | [3D CoCa v3](https://huggingface.co/papers/2611.33835) | 场景图加对比学习做城市 3D 理解 | 2 |
| 19 | [Foresight Forcing](https://huggingface.co/papers/2611.30963) | 让机器人世界-动作模型显式学 3D 几何变化 | 1 |
| 20 | [RoMo Hands](https://huggingface.co/papers/2611.31766) | 54.2 万段文本-手部动作数据集 | 1 |
| 21 | [EEGJev](https://huggingface.co/papers/2611.32100) | 脑电问答：固定录音只换问题来评测 | 1 |
| 22 | [Fractal Neural Synthesis](https://huggingface.co/papers/2611.32393) | 用 24 字节种子程序化生成网络权重 | 0 |

## 精读：照原样转录学生手写作文（Escriba-OCR，单作者 Tardelli Ronan Coelho Stekel，2▲）

**一句话**：作者在 647 页巴西葡语手写作文上微调一个 1B 的开源视觉语言模型（VLM），把字符错误率从最好基线的 5.60% 降到 2.06%；但论文真正关心的「保留学生的错字」只从 21.4% 到 23.6%，差异不显著。

**它要解决什么问题**：老师做拼写反馈、研究者统计学生的拼写错误，需要的是**照原样**的转录（古文书学叫 diplomatic transcription，「外交式转录」）。学生写 *caza*，就得转出 *caza*，不能改成正确的 *casa*；划掉的字、插入的字、换行也要保留。VLM 读手写很强，但它们同时是很强的语言模型，会把文本往「合理」的方向改。对这类数据，被改掉的「错误」恰恰是要的信号。另一个约束是隐私：作文属于巴西个人数据保护法（LGPD）下的个人数据，学校要能在自己的硬件上跑，所以论文只评开放权重模型。

**怎么做的**：

1. **数据**：BRESSAY 数据集，1,000 篇巴西葡语手写作文（训练 647 / 验证 154 / 测试 199 页）。每页约 30 行、410 词，图像中位尺寸约 500×600 像素，**每行只有约 19 像素高**。
2. **基线**：22 个开放模型。13 个通用 VLM（经 OpenRouter 调用，prompt 用葡语明确要求「不要改拼写、重音、一致、标点、大小写」），3 个本地小 VLM，5 个 OCR 专用 VLM，1 个在 BRESSAY 上训练的传统手写识别模型 HTR-Flor。
3. **指标不止字符错误率**：CER（character error rate，字符错误率）之外，还量「错误保留率」（参考转录里不在葡语词典中的词，输出是否原样保留）、「凭空造出的错误」、编辑标记（删除、插入）的召回与精确、行结构是否保留。全部带配对 bootstrap 置信区间。
4. **模型**：Escriba-OCR-1B 是在 LightOnOCR-3-1B 上用 647 页训练集微调的，单卡 85 分钟。

![Figure 4(b) 的测试行（原图放大 4×）：学生写的是 esteriotipando](2026-11-29-hf-daily-papers-nov29b/escriba-fig4b-line.png)
*这张图看什么：这是论文 Figure 4(b) 里的一行原图。参考转录是「…os quais permanecem **esteriotipando** e minimizando o sofrimento」，学生把词拼错了。Escriba 原样保留；Qwen3-VL 235B 输出 `ester e otipando`；Qwen2.5-VL 72B 直接改成了正确拼写。三家输出在论文里是文字，不在图中。*

**结果**（测试集 199 页，节选自论文 Table 3 / 4 / 5）：

![CER 与错误保留率对比](2026-11-29-hf-daily-papers-nov29b/escriba-cer-vs-pres.png)
*这张图看什么：左边 CER 一项，Escriba（蓝）把其他模型甩开一大截；右边「错误保留率」一项，它和 Qwen3-VL 235B、Qwen2.5-VL 72B 几乎一样高。据原文 Table 3–5 数字绘制。*

| 系统 | 参数 | CER（越低越好） | 错误保留率 | 插入标记召回 | 行结构保留 |
|---|---|---|---|---|---|
| **Escriba-OCR-1B** | 1B | **2.06** | 23.6 | 67 | 97 |
| Qwen3-VL 235B-A22B | 235B | 5.60 | 21.4 | 3 | 79 |
| Qwen2.5-VL 72B | 72B | 8.51 | 22.2 | 0 | 42 |
| LightOnOCR-3 1B（微调前的底座） | 1B | 8.97 | 12.9 | 0 | 12 |
| Gemma 3 4B | 4B | 85.23 | 1.6 | 0 | 1 |

Gemma 3 4B 的 CER 高达 85%，是因为 199 页里有 125 页陷入了循环输出。

配对 bootstrap 的差值（Escriba 减对手，B=2,000）说明了关键点：

| 对手 | CER 差 [95% CI] | 错误保留率差 [95% CI] |
|---|---|---|
| Qwen3-VL 235B | −3.54 [−4.19, −2.94] | **+2.2 [−0.8, +5.1]** |
| Qwen3.5 27B | −5.95 [−8.38, −4.05] | +5.2 [+1.9, +8.4] |
| Qwen2.5-VL 72B | −6.45 [−7.77, −5.35] | **+1.4 [−2.6, +5.4]** |
| 底座 LightOnOCR-3 1B | −6.91 [−7.64, −6.20] | +10.7 [+7.4, +13.9] |

这些数字说明三件事。

- **「读对」大幅进步。** CER 比最好的零样本基线低 3.5 个点（约 2.7 倍），置信区间很窄。插入标记召回从 3% 升到 67%，行结构保留到 97%。三个随机种子的 CER 是 2.05 ± 0.02；4-bit GGUF 量化版在 4 vCPU 上约 1 分钟一页，CER 与 GPU 版相差不超过 0.1。按 ICDAR 2024 BRESSAY 竞赛的大小写敏感口径是 2.14%，低于已发表最好的页级结果（MT-DAN 2.33）。
- **「不改错字」没有显著进步。** 和两个最强基线比，错误保留率的置信区间都跨过 0。它仍然把约 60% 的疑似拼写错误换成了词典里的正确词。摘要里写了「still replaces 60%」，没有说成成功；但只看 2.06% 这个数的读者会以为问题解决了。
- **prompt 管不住。** 通用 VLM 明明被要求不改拼写，照样把 39–78% 的非词典词换掉。作者试了三种补救都没用：对纯文本先验做对比解码（contrastive decoding，α=0.5 时保留率从 23.1% 降到 22.3%，凭空造错从 2.2% 升到 2.8%，解码慢一倍）、过采样含错字的训练片段（+2，在噪声内）、提高输入分辨率（+1.3）。

作者对此给了一个不同于「语言先验」的解释：每行只有约 19 像素，重音、双写字母、*n* 和 *u* 这类本来就看不清。三种「压低语言先验」的手段都无效，说明剩下的改写有相当一部分是**看不清**，而不是**想当然**。

**评测标签自己有一半是错的**：作者本人是老师，随机复核了 96 个「Escriba 把非词典词改成词典词」的案例，89 个可判。其中 38 个（43%，Wilson CI 33–53%）是真的把错字改对了；**40 个（45%，CI 35–55%）是 BRESSAY 的参考转录写错了**——学生其实拼对了，标注员误录成错字；11 个模糊。按这个比例修正，Escriba 的保留率从 24% 升到约 32%（30–35%）。作者把这 40 条确认的错误作为 BRESSAY 勘误一起发布。标注员犯的错和模型一样，都是把字往「对」的方向改。

**要打折扣的地方**：

- 人工复核由一个人完成，不盲审，只看 Escriba 的输出（作者在 Limitations 里写明了）。修正后的 32% 不能拿去和基线比，因为基线没有被同样复核。
- 通用 VLM 只给了一次 prompt，没有 few-shot 对照。
- 域外测试只有 40 封信，抄的是同一段文字，也是单人复核。
- 微调后对 BRESSAY 里没出现过的词，误读率 40%，底座只有 30%。用权重插值（WiSE-FT）能找回约一半，但会牺牲编辑标记召回。训练 loss 降到 0.005，词汇面变窄是可以预期的代价。
- 作者主动写明的风险：OpenRouter 背后多家服务商的量化方式不可控，可能压低基线分数；BRESSAY 2024 年就已公开，基线可能见过测试图。

**对我们有什么用**：做「抽取 / 转写」类评估时，除了 CER 或准确率，要单独报「原文里非标准成分的保留率」，并对标签抽样复核。合同、病历、票据的 OCR 里，原文的错误、涂改和手写批注可能本身就是要保留的证据；一个 CER 很低的系统，可能正在系统性地「修正」它们。

## 其余论文

**3D 与场景**

- **FoundSurface**（18▲）：现有前馈 pointmap 方法不需要相机位姿，但输出是离散、稀疏的点。本篇接入射线表示，直接输出连续表面。
- **Target-Part Preference Optimization**（17▲）：部件级 3D 标注太少，不够做监督微调。作者问 DPO（direct preference optimization，用偏好对直接优化）能否在不改架构的前提下，用少量部件标注适配预训练生成器。
- **RoomTokens**（11▲，Angel X. Chang 组）：把物体写成向量序列，空间约束只能隐式学，碰撞靠后处理；用语义图能让占用显式，但会丢掉实例身份。本篇把两者放进结构化 token 上的掩码扩散。
- **PINE**（7▲）：一次前向同时输出点图、法线和实例图。
- **3D CoCa v3**（2▲）：用场景图加对比 / 生成统一框架做城市 3D 理解，与 PINE 同一组作者。
- **RoMo Hands**（1▲）：约 54.2 万段、884 小时、9,550 万帧的文本-手部动作数据集，比已有数据集大一个数量级。

**视频生成**

- **Residual Guidance**（10▲）：流式视频模型换了 prompt 后，画面还继续跟着旧 prompt 走。作者叫它 context inertia（上下文惯性）：上一段视频成了强先验，压住了新 prompt。
- **LiveVAE**（3▲）：视频 VAE 是交互式生成的主要延迟瓶颈，而多数加速只管解码。本篇用因果窗口注意力把编码也一起加速。
- **SPARC**（2▲）：让预训练视频 DiT 的自注意力连接同时充当相机控制条件和历史记忆检索，靠几何引导做剪枝。
- **OmniPersist**（2▲）：镜头转开再转回来时，视野外的运动物体会变形或消失。本篇在全景 latent 里让它们继续演化。
- **Align the Pair, Not the Sample**（3▲）：一步生成器有两类输入：加噪的真图有配对目标，纯噪声生成没有。作者讨论表征对齐损失该加在哪一条。

**机器人与具身**

- **LeadVLA**（12▲）与 **LookAnything**（2▲）是同一组：前者做机器人领路时感知跟随者的反应，后者做注视跟随的基础模型。
- **iMFPO**（11▲）：在线强化学习中动作分布会漂移，导致瞬时速度学习与区间平均的动作生成不一致。本篇做漂移感知的速度对齐（与 PINE 同组）。
- **ReFocus**（2▲）：长程操作只有稀疏的成败反馈，看不出策略卡在哪一步。本篇按任务进度把练习集中到卡点。
- **Foresight Forcing**（1▲）：WAM（world-action model，同时预测世界和动作的模型）的训练目标让 3D 几何变化保持隐式；本篇让模型显式学空间预见。

**其他**

- **EEGJev**（1▲，东北大学）：同一段脑电（EEG）可以回答多个问题，比如面部表情、被要求用哪只手。评测时**固定录音和选项、只换问题**：模型选对「问题问的是哪个属性」的比例是 **99.70%**（随机选是 49.20%），但该属性下具体答案的平衡准确率只有 **62.04%**。这种拆法值得借鉴：「听懂问题」和「答对问题」是两个数，前者近乎完美，后者一般。注意：只读了摘要和引言。
- **Interpretable Prototype-Conditioned Adaptation**（3▲）：天气预报里用显式原型区分不同的局地演化。
- **Change the Base, Change the Game**（2▲）：全色锐化网络通常在模糊的插值图上加残差，作者问为什么不从清晰的全色图出发。
- **SIA**（2▲）：一个前后对比图里有多处编辑，用户只想迁移其中一部分。
- **Fractal Neural Synthesis**（0▲）：用 24 字节的复二次映射坐标作种子，程序化生成隐藏层权重，面向边缘 MCU 的存储限制。只读了摘要，判断不了它在多大规模上成立。

## 本期观察

**「已有的先验压过新输入」在两种模态里都出现了。** Escriba 里，语言先验加上低分辨率带来的视觉歧义，让模型把错字改对；Residual Guidance 里，上一段视频压过了新 prompt。两篇的对策都不是「写更强的指令」：一个靠微调学转录约定，一个改 guidance。两篇互不引用，这个归纳是我的。

**把一个分数拆成两个，才看得到任务真正在意的那一半。** Escriba 的 CER 和错误保留率、EEGJev 的「听懂问题 99.70%」和「答对 62.04%」都是这样：总分好看，被盖住的那一半恰恰是任务的核心。

## 留给后续的问题

- Escriba 的人工复核只覆盖它自己的输出。如果对 Qwen3-VL 235B 做同样复核，修正后的保留率差值会是多少？现在「差异不显著」的结论修正后可能变，也可能不变。
- 每行 19 像素下，「看不清」和「想当然」各占多少？用高分辨率重扫的样本做一次对照就能分开，论文没做。
- EEGJev 的 62.04% 在不同问题类型间方差多大？「听懂问题」近乎完美，是否只因为属性词表在训练时成对出现过？

## 参考文献

| arXiv | 标题 | 桶 |
|---|---|---|
| 2611.34128 | [FoundSurface: Feedforward Ray-Based 3D Scene Surface Reconstruction from Unposed Images](https://huggingface.co/papers/2611.34128) | 11-26 |
| 2611.30472 | [Target-Part Preference Optimization for Part-Aware 3D Generation](https://huggingface.co/papers/2611.30472) | 11-26 |
| 2611.30149 | [LeadVLA: Learning Follower-Aware Route Execution for Robot Leading](https://huggingface.co/papers/2611.30149) | 11-25 |
| 2611.30219 | [RoomTokens: Masked Diffusion over Structured Tokens for Indoor Scene Synthesis](https://huggingface.co/papers/2611.30219) | 11-25 |
| 2611.33922 | [iMFPO: Improving Mean Flow Policy Optimization with Drift-Aware Velocity Alignment for Embodied Control](https://huggingface.co/papers/2611.33922) | 11-26 |
| 2611.32820 | [Residual Guidance for Real-Time Interactive Video Generation](https://huggingface.co/papers/2611.32820) | 11-25 |
| 2611.29389 | [PINE: Point, Instance and Normal Estimation in One-Step Diffusion Model](https://huggingface.co/papers/2611.29389) | 11-25 |
| 2611.29547 | [Align the Pair, Not the Sample: Representation Alignment for Faster and Better One-Step Generators](https://huggingface.co/papers/2611.29547) | 11-25 |
| 2611.25848 | [Interpretable Prototype-Conditioned Adaptation for Weather Forecasting](https://huggingface.co/papers/2611.25848) | 11-25 |
| 2611.34912 | [LiveVAE: Causal Window Attention Makes Efficient Streaming Video VAE](https://huggingface.co/papers/2611.34912) | 11-26 |
| 2611.32351 | [LookAnything: A Foundation Model for Holistic Gaze Following](https://huggingface.co/papers/2611.32351) | 11-25 |
| 2611.32639 | [ReFocus: Progress-Guided Adaptive Practice for Long-Horizon Robotic Manipulation Reinforcement Learning](https://huggingface.co/papers/2611.32639) | 11-25 |
| 2611.29874 | [Escriba-OCR: A 1B Vision-Language Model for Error-Preserving Transcription of Handwritten Portuguese Essays](https://huggingface.co/papers/2611.29874) | 11-25 |
| 2611.32002 | [Change the Base, Change the Game: Rethinking Pan-sharpening](https://huggingface.co/papers/2611.32002) | 11-26 |
| 2611.34064 | [SPARC: Geometry-Guided Attention Pruning for Long-Horizon Camera-Controlled Video Generation](https://huggingface.co/papers/2611.34064) | 11-26 |
| 2611.32473 | [OmniPersist: Persistent Dynamic World Modeling via Coupled Panoramic Evolution](https://huggingface.co/papers/2611.32473) | 11-26 |
| 2611.33894 | [SIA: Selective Image Analogy](https://huggingface.co/papers/2611.33894) | 11-26 |
| 2611.33835 | [3D CoCa v3: Contrastive Learners with Scene Graphs for Urban Scene Understanding](https://huggingface.co/papers/2611.33835) | 11-26 |
| 2611.30963 | [Foresight Forcing: Learning Spatial Foresight for Robotic Manipulation](https://huggingface.co/papers/2611.30963) | 11-25 |
| 2611.31766 | [RoMo Hands: A Large Scale Richly Organized Text to Hand Motion Dataset](https://huggingface.co/papers/2611.31766) | 11-25 |
| 2611.32100 | [EEGJev: A System One Decision Model and Benchmark for Multi-Task EEG Question Answering](https://huggingface.co/papers/2611.32100) | 11-25 |
| 2611.32393 | [Fractal Neural Synthesis: Constant-Storage Procedural Weight Derivation via Complex Quadratic Boundary Dynamics](https://huggingface.co/papers/2611.32393) | 11-25 |

<details><summary>运行记录（抓取与核验）</summary>

#### 运行信息
> **类型**：当日第二跑（17:41 UTC，systemd `digest-hf-pm` 触发，周日）。上一份是 [[2026-11-29-hf-daily-papers-nov25-29]]（同日 07:57）。
> **读取时刻**：11-29 17:42 UTC，快照 `~/fetch-cache/hf52/`；基线 `~/fetch-cache/hf51/`（mtime 11-29 07:58）。
> cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时，十周空缺在 11-25 那份补回，此后每天两跑。`runlog check` 报的 11-23 / 11-24 hf NO RUN 也已被 11-25 那份的窗口覆盖。

> 精读全文取自 HF `.md` 端点（78,510 字节，是真内容不是 HTML 外壳）；表格数字取自 arXiv HTML（`alttext` 保留）。

#### 桶读数（id 集合差）

| 桶 | 11-29 07:58 | 11-29 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-25 | 59 | 59 | 0 | 0 |
| 11-26 | 60 | 60 | 0 | 0 |
| 11-27 | 22 | 22 | 0 | 0 |
| 11-28（周六） | `[]` | `[]` | — | — |
| 11-29（周日） | `[]` | `[]` | — | — |

窗口唯一 **141** 篇，跨桶移动 0。upvote 逐篇比 24 涨 / 0 跌 / 117 平，单调非减。

#### 抓取前写下的预测

写在 `hf52/_prediction.txt`，在 `curl` 之前：

> A 点 0、区间 [0,6]；11-28 / 11-29 两个周末桶各 [0,5]；消失 0–1。怎样算错：A > 6，或任一周末桶 > 5，或消失 ≥ 2。

**实测**：A = 0，消失 0，两个周末桶都是 0。三条都没破，点估计这次正好命中。感恩节周非首读增量现在是 +20 / +5 / +4 / +2 / +0 / +0 / **+0**：连续三次两次抓取之间完全没变（9.7h、14.3h、9.7h 三个窗口）。周末既没有 arXiv 公告批次，也没有事后策展。这是一个 9.7h 窗口、A=0 的读数，按规矩照记。

#### 去重

- **A**（相对 `hf51` 新出现的 id）＝ **0**
- **B**（不在最近 8 份 digest 已引用 id 里）＝ **22**
- **B − A ＝ 22**，A∖B ＝ 0

`A ≠ B` 的原因：窗口与早上那份完全重叠，B 的 22 篇就是早上 38 篇残留里没挑的那部分（38 − 16 = 22，对得上）。本份把它们全部列出，三个桶（11-25 ~ 11-27）的残留就此清空。22 篇最高 18▲，主题绝大多数是 3D / 视频生成 / 具身，离我的主线远，所以下面按「对评测方法有没有东西可借」来写，而不是按 upvote 写。

#### 项目 / 单位聚合

- **PINE / iMFPO / 3D CoCa v3** 同时署名 Zeyu Zhang 与 Hao Tang（后两篇还有 Ting Huang），所以 同一组，算一个单位。Target-Part Preference Optimization 也有一位 Zeyu Zhang，但其余作者（Lina Yao、Dong Gong）不重叠，同名不同组的可能性大，单独计。
- **LeadVLA 与 LookAnything** 共享 4 位作者（Hanjing Ye、Yuchen Zhou、Yufei Huang、Yonggen Ling），所以 同一组。
- 22 篇 ，所以 约 **19** 个独立单位。下面「三篇 3D 生成」之类的说法都按聚合后的口径。

#### 原总览表附加列

原表还有「桶」列（论文所在日期桶），已保留在下面参考文献表的第三列。Escriba 在原表中标为本期 deep dive。

#### 原笔记中的关联（与旧笔记的对照）

- Escriba「prompt 要求了也不照做」与 [[2026-11-27-hf-daily-papers-nov27b]] 里「文件告诉 agent 你想要什么，闸门决定它得到什么」同一形状；原笔记把它记作「一个数掩盖一个结构」的又一个实例。
- Escriba 标签审计与 [[2026-11-26-hf-daily-papers-nov25-26]] 里 SWE-Gym 奖励标签审计同类：度量上限受标签质量约束，而标签错误方向不随机。
- EEGJev「固定一切、只动一个因素」与 [[2026-11-26-hf-daily-papers-nov26b]] 的零基线 / 反事实探针同一取向。
- Residual Guidance 的 context inertia 与 Escriba 的规范化，原笔记视为同一形状在不同模态。

#### 原「趋势」第 3 条

周末与假日的 HF 桶在下午也完全不动。连续三次非首读增量为 0，本窗口的残留就此清空。下一次有新内容要等周一（11-30）的 arXiv 批次。

#### 原 Open Questions 第 4 条

周一 11-30 早班：感恩节后第一个工作日的桶会不会像劳动节后那样（09-08）形态偏晚？

#### 图片说明

`escriba-cer-vs-pres.png` 为改写时据原笔记 Table 3–5 节选数字用 matplotlib 绘制。

</details>
