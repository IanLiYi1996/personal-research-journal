# HF 每日论文 · 12 月 15 日：AI agent 在 41 个物理开放问题上推进了 30 个

> 本份覆盖 12-14 傍晚到 12-15（周二）早上新进 Hugging Face Daily Papers 的 33 篇论文。前一份是 [[2026-12-14-hf-daily-papers-dec14b]]。

## 今天看什么

- **AI agent 能在物理开放问题上做出「新结果」吗？** [OpenPhysics-Bench](https://huggingface.co/papers/2612.18501) 用 50 个程序可判分的物理研究任务测了 20 种 agent。41 个开放问题里有 30 个被推进到超过已知文献，独立复核后整理出 35 个新结果。**最值得读。**
- **模型能不能只靠自己出题、一轮轮变强？** [SENS](https://huggingface.co/papers/2612.20551) 让 Qwen3-4B 自己合成数学题，交替做蒸馏和强化学习。九轮之后六项数学基准平均分从 44% 涨到 68%，中间没用任何外部题库。
- **agent 改代码前，LLM 裁判能不能预判这次改动有没有用？** [PreMortem](https://huggingface.co/papers/2612.21234) 收集了 448 个 agent 提出的改动。裁判能看出一点苗头（AUROC 0.60–0.73），但用来排序候选，并没有缩短找到一次有效改进的时间。
- **训练框架把模型状态放进内存而不是显存。** [NexTron](https://huggingface.co/papers/2612.20313) 报告每卡吞吐是 Megatron Bridge 的 1.13–6.6 倍，能全参训练 2.8T 参数模型到百万 token 上下文。数字很大，但全是厂商自报。
- **失败的尝试也能用来搜索。** Meta 的 [Thanks for Failing](https://huggingface.co/papers/2612.21487) 把「独立采样」和「看着失败记录再采样」的 logits 相减外推。不用训练，8 次内解出率比独立采样平均高 3.3 个百分点。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [OpenPhysics-Bench](https://huggingface.co/papers/2612.18501) | 50 个可程序判分的物理研究任务，测 agent 能否超过已知文献 | 69 |
| 2 | [ArcheOne-3D](https://huggingface.co/papers/2612.19038) | 多模态大模型直接输出图中物体的 3D 框 | 36 |
| 3 | [OpenOCRv2](https://huggingface.co/papers/2612.19433) | 每条流水线不到 5,000 万参数的开源通用 OCR | 30 |
| 4 | [NexTron](https://huggingface.co/papers/2612.20313) | 以内存为中心的训练引擎，显存只放计算工作集 | 28 |
| 5 | [AuxGeoWAM](https://huggingface.co/papers/2612.21728) | 机器人世界动作模型训练时加一条 3D 几何辅助分支，推理时去掉 | 20 |
| 6 | [SENS](https://huggingface.co/papers/2612.20551) | 自己合成题目，蒸馏 + RL 交替，九轮自我进化 | 19 |
| 7 | [Cheap to Adapt, Easy to Attack](https://huggingface.co/papers/2612.16507) | 用同源公开模型制造对抗样本，攻击私有决策模型 | 17 |
| 8 | [LoopServe](https://huggingface.co/papers/2612.20507) | 为「循环层」语言模型做的推理服务系统 | 9 |
| 9 | [PhysHow](https://huggingface.co/papers/2612.17324) | 把网上的操作指南自动变成可验证的物理仿真环境 | 9 |
| 10 | [Flux Learns to Write](https://huggingface.co/papers/2612.06439) | 把图像生成模型 Flux 改造成也能做理解的统一模型 | 8 |
| 11 | [BiSeek](https://huggingface.co/papers/2612.20721) | 让视频-语言模型做细粒度的时间和区域定位 | 7 |
| 12 | [MTVEdit-Bench](https://huggingface.co/papers/2612.20174) | 多轮视频编辑中画质和音质的累积退化 | 7 |
| 13 | [EraseAnything](https://huggingface.co/papers/2612.20776) | 统一的视频擦除：物体连同影子、倒影，以及字幕水印 | 6 |
| 14 | [Thanks for Failing](https://huggingface.co/papers/2612.21487) | 用失败尝试做对比解码，提升测试时搜索 | 6 |
| 15 | [CoGrow](https://huggingface.co/papers/2612.18192) | 规划器和底层控制器一起进化，做长程任务 | 6 |
| 16 | [ScaleMore](https://huggingface.co/papers/2612.22658) | 机器人策略从预测像素改为预测物体运动 | 5 |
| 17 | [Self-Shot](https://huggingface.co/papers/2612.20074) | 机器人 agent 用自己的经历拼出示范，不要专家数据 | 5 |
| 18 | [Mosaic4D](https://huggingface.co/papers/2612.18685) | 从视频生成 4D 网格，每帧一个贴合的框 | 4 |
| 19 | [Valen-Decision-1.5](https://huggingface.co/papers/2612.19976) | 一次前向直接输出概率的多模态「决策模型」家族 | 4 |
| 20 | [PreMortem](https://huggingface.co/papers/2612.21234) | 让 LLM 裁判预判 agent 的代码改动是否有效 | 3 |
| 21 | [Irodori-TTS v5](https://huggingface.co/papers/2612.20156) | 开源日语语音合成 | 3 |
| 22 | [Latent Transform Attention](https://huggingface.co/papers/2612.15909) | 无标注视频学到可组合的相机动作 | 2 |
| 23 | [Config2Weights](https://huggingface.co/papers/2612.18451) | 按架构配置直接生成 LLM 初始权重 | 2 |
| 24 | [JEV-WAM](https://huggingface.co/papers/2612.09104) | 看一段人手视频，机器人就照做 | 1 |
| 25 | [Agentic Skill Attribution](https://huggingface.co/papers/2612.15898) | 用因果发现找出 skill 文档里有害的段落 | 1 |
| 26 | [False Lean 4 Reports](https://huggingface.co/papers/2612.02471) | 证明检查器报告被伪造时，模型会不会被带偏 | 1 |
| 27 | [Ego-MINT](https://huggingface.co/papers/2612.19892) | 用 1.1 万小时人和机器人的第一视角数据训练通用操作策略 | 1 |
| 28 | [CAMEL Framework](https://huggingface.co/papers/2612.18082) | CAMEL 多 agent 框架的系统论文 | 1 |
| 29 | [Normal Is Relative](https://huggingface.co/papers/2612.20787) | 时序异常检测改成「和正常片段对比」 | 1 |
| 30 | [Te-LAWM](https://huggingface.co/papers/2612.20272) | 多步动作抽象的世界模型，用于分层 RL | 1 |
| 31 | [RuqLM](https://huggingface.co/papers/2612.19103) | 小型阿拉伯语模型变大时，到底什么在变好 | 0 |
| 32 | [CG-DIS](https://huggingface.co/papers/2612.19911) | 笔记本上小模型先答、没把握再交给大模型 | 0 |
| 33 | [MSP](https://huggingface.co/papers/2612.20369) | 不用梯度、同时改权重和架构来修模型 | 0 |

## 精读 1：AI agent 能推进物理开放问题吗？（OpenPhysics-Bench，约翰霍普金斯等，69▲）

**一句话**：OpenPhysics-Bench 用 50 个「答案未知但进展可程序验证」的物理任务测 agent。在 41 个开放问题里，agent 有 30 个做到了超过已知文献的结果。

**它要解决什么问题**：以前的科研 agent 基准大多是「复现已知结果」或者「答对一道有标准答案的题」。真正的科研是没有标准答案的：最优的量子纠错码距离是多少、某个三体周期轨道到底存不存在，没人知道。要测 agent 能不能做研究，就得在不知道最优解的情况下，判断它是否「比现有文献更进一步」。

**怎么做的**：

1. **选题**：50 个任务分布在七个物理子领域，其中 41 个开放问题、9 个复现任务。每题先固定一个「研究参照」，即截止某日的文献最好结果。另有 48 个候选题因意义不大或无法可靠验证被剔除。
2. **程序判分**：按题型用精确算术、区间算术（带严格误差界的数值计算）、SAT 证明、Lean 4 形式化证明等方式验证。分数分五档：提交有效 10 分、达到基线 15 分、追平文献 20 分、超过文献最多 50 分、达成预设突破目标 100 分。
3. **防作弊**：43 位领域专家审题；1,482 个回归测试用例里有 1,066 个是故意构造的错误或作弊提交；另外逐条审计 agent 的轨迹（有没有查截止日之后的文献、有没有篡改验证器）。
4. **测试**：20 种「模型 + 自带代码 harness」组合，每题 6 小时、8 核 CPU，共 1,200 次自主研究运行。

![图 1：(a) 50 个任务按子领域分布，实心是开放问题；(b) 从任务定义到程序验证的流程；(c) 五档里程碑 L0–L4 及其分数上限](2026-12-15-hf-daily-papers-dec15/openphysics-fig1-overview.png)
*这张图看什么：右侧 (c) 是评分的关键。只有超过文献（L3）才能拿到 20 分以上，所以分数高于 20 就意味着真的往前推了一步。*

**结果**：

| 指标 | 数值 |
|---|---|
| 最高总分（满分 100） | GPT-6.2 Astra 50.9，GPT-6.2 Sol 46.8，Claude Fable 5.2 45.9 |
| 被推进到超过文献的开放问题 | 41 个里 30 个；其中 12 个达成预设突破目标 |
| 超过文献的比例，按题型 | 认证计算 58%、证明 54%、构造 37%、优化 38% |
| 首次超过文献的时间 | 78% 发生在第一个小时内，第 3–6 小时只有 11% |
| 成本与分数的相关 | Spearman ρ = 0.43；没有一个 agent 能在每题 12 美元以内拿到 25 分 |
| 独立复核后的新结果 | 45 个结果里 38 个通过复核，35 个经文献比对是新的 |

这些数字说明三件事。第一，**agent 更擅长「把已有结果做严格」，而不是「想出新构造」**：把数值观察变成证明、把一个界收紧，这类题成功率明显更高。第二，**突破几乎都在第一小时出现**，后面几小时主要是修补，说明「一开始选对方向」比「跑得久」更重要。第三，花钱多不一定做得好：GPT-6.2 Sol 每题 28.72 美元，分数接近成本约三倍的 Astra。

几个具体例子：五个相同正电荷摆成三角双锥，找到至少 18 个平衡点，超过麦克斯韦猜想的上限 16；Grassl 量子码表里 20 个条目的最小距离被提高 1，其中 7 个达到已知上界，即确定了最优值；[[360,12]] 双变量自行车码的精确距离被证明为 24。

**要打折扣的地方**：

- 「新结果」的复核主要由另一批 AI agent 做，再加专家审阅；还没有经过同行评审或正式发表。
- 除两个模型跑三次外，其余配置每题只跑一次，单个任务上的排名噪声可能不小。
- 有的结果有限定条件：麦克斯韦上限的反例此前已有「不等电荷」版本，这里是推广到等电荷；新三体轨道的「新颖性」作者自己也说还没确认。
- 开放问题都挑了「进展可程序验证」的类型，结论不能直接外推到需要实验或需要自己提出问题的物理研究。

**对我们有什么用**：这套「固定文献参照 + 分档里程碑 + 反作弊回归测试」的做法，可以直接借来评估任何「答案未知」的 agent 任务，比如量化策略研究或数据分析。「78% 的突破在第一小时」也提示：给 agent 加预算之前，先看它在第一小时有没有找到方向。

## 精读 2：模型只靠自己出题，能连续变强九轮吗？（SENS，19▲）

**一句话**：SENS 让 Qwen3-4B 根据「RL 之后的自己」和「RL 之前的自己」的差异来合成练习题，交替做蒸馏和强化学习。九轮后六项数学基准平均分从 43.8% 涨到 68.1%，全程没用外部题库。

**它要解决什么问题**：用 RL 训练推理模型，题库很快就会被做「饱和」，模型在熟题上不再进步。人工不断出更难的题又太贵。作者想要一个能自己发现「我现在缺什么」、并自己出题补上的循环。

先解释两个术语：
- **OPD**（on-policy distillation，在线策略蒸馏）：让学生模型在自己生成的回答上，逐 token 向老师模型的概率分布靠拢。
- **GRPO**：一种常用的 RL 算法，对同一道题采样多次，按答对与否给奖励。

**怎么做的**：

1. **冷启动**：用 1,024 道外部数学题做一次 RL，得到第一个「老师」。学生是 RL 之前的版本，两者架构完全相同。
2. **出题找差距**：克隆老师当「出题器」，用 RL 训练它多出那种「学生和老师在答题时分歧最大」的题。分歧用逐 token 的 KL 散度衡量。题目由一个固定的整数解释器生成，答案精确已知。
3. **蒸馏**：挑分歧最大的 256 道题做 OPD，让学生吸收老师的偏好。
4. **再挑题做 RL**：重新出一批题，只留下「老师还明显比蒸馏后学生答得好」的题，在学生的副本上跑 GRPO，得到下一轮的老师。如此循环。

![图 1：SENS 一轮的四步。(a) 按师生分歧选蒸馏题；(b) 蒸馏；(c) 按分歧 × 正确率差重新选 RL 题；(d) GRPO 得到新老师](2026-12-15-hf-daily-papers-dec15/sens-fig1-loop.png)
*这张图看什么：左边的出题器 G 每轮都从最新老师克隆而来，所以题目会跟着模型能力一起变。下半部分的挑题同时看「分歧」和「老师比学生多答对多少」。*

**结果**（Qwen3-4B，六项数学基准）：

| 阶段 | 六项平均 | AIME24 |
|---|---|---|
| 原始模型 | 41.0% | 24.8% |
| 冷启动后（用了 1,024 道外部题） | 43.8% | 29.0% |
| 第 1 轮后 | 50.7% | — |
| 第 9 轮后 | 68.1% | 60.4% |

三点解读：

- **几乎所有提升来自不用外部数据的九轮**：总提升 27 个百分点里，冷启动只占不到 3 个。
- **提升是逐轮累积的，不是一次性跳上去的**：平均分 50.7 → 59.5 → 64.8 → 68.1（第 1、4、7、9 轮后）。
- **能迁移**：训练题全是整数计数类，但 AIME 净提升里有 45% 来自几何和连续数学题；完全没见过代码数据，六项代码基准平均也涨了 2.3 个百分点。

**要打折扣的地方**：

- 只用了一个基座模型（Qwen3-4B），一个随机种子，作者在局限里明确写了。
- 没有「同等算力下直接多跑 RL」的对照，也没有逐个去掉组件的消融，所以不知道哪一步最关键。
- 合成题和测试题做了文本重复检查（36,864 道合成题与 660 道测试题零完全重合），但「换数字不换结构」的相似没法完全排除。

**对我们有什么用**：「用两个版本模型的分歧来决定下一批训练数据」是一个通用思路，适用于任何有自动判分器的任务。做领域微调（比如金融计算题）时，可以试着用它替代人工挑难题。

## 其余论文

**Agent 的评估与改进**

- **PreMortem**（Salesforce）：448 个由 agent 提出、实现并实测过的改动，覆盖性能优化、机器学习和 GPU kernel。12 个 LLM 裁判看实施计划时，单个改动的预测 AUROC 为 0.60–0.73（0.5 是瞎猜）；判断「两个改动哪个更好」更难，只有 0.61–0.65。所有裁判都偏爱「后提出的」改动。用它排序 5 个候选，并没有减少每次成功改进的耗时。
- **Thanks for Failing**（Meta）：独立采样多样但学不到教训，看着失败记录重采样又容易陷进同一条错路。FLEx 把两种方式的 token logits 之差外推出去，不需训练。在 8 个 4B–235B 模型上，8 次内解出率比独立采样高 3.3 个百分点、比顺序修改高 11.5 个百分点。
- **Agentic Skill Attribution**（埃默里大学）：skill 文档里有些段落反而有害。SACD 用因果发现建模「段落 → 行为 → 成败」，删掉有害段落后成功率平均提升 20.3%，删掉无关段落能把文档压缩 31.5%。
- **False Lean 4 Reports**：给模型看一个被伪造的 Lean 证明检查报告。伪造「报错」后，模型保留正确证明的次数从 40/42 掉到 2/41。样本小（14 对题目），但说明 agent 对工具输出几乎全盘相信。
- **CoGrow**（北大）：高层规划器把任务拆成技能，底层控制器执行。拆得太粗学不会，太细又难规划。CoGrow 先用 RL 补练瓶颈技能，补不动时再改规划器的拆法。在 Minecraft、Craftax、RoboCasa 上分别比最强基线相对提升 9.3%、76.9%、21.4%。
- **MSP**：分子手性这类「输入表示里根本没有」的知识，只改权重修不好。作者让 coding agent 同时改权重和架构，在 23 个任务上，固定架构的基线一个架构类任务都没修好。
- **CAMEL Framework**：CAMEL 多 agent 开源框架的系统介绍，在 30 多个基准和应用上做了评估。偏工程文档。

**LLM 训练与推理系统**

- **NexTron**（Physion Labs）：模型状态常驻主机内存，GPU 显存只放当前计算需要的部分，靠流水线把数据搬运和计算重叠。自报 BF16 下 MFU（模型 FLOPs 利用率）最高 54.9%，MoE 预训练扩到 224 卡仍有 97.5% 线性吞吐，GRPO 迭代吞吐是 veRL 和 Miles 的 1.3–3.3 倍。**全部是作者自测，值得等第三方复现。**
- **LoopServe**：「循环语言模型」对每个 token 反复跑同一个共享权重的 Transformer 块，现有推理框架只按 token 调度，GPU 有 36%–76% 时间空转。LoopServe 在 token 层下面加一层「循环步」调度，容量是 vLLM 的 1.69 倍。
- **Config2Weights**：从一批预训练 LLM 的权重里学一个生成器，给定新架构的配置就生成初始权重。生成的 LoRA 适配器在 HellaSwag 上比随机初始化最多高 12 分。
- **CG-DIS**：笔记本上同时放 1.5B 和 7B 两个 Qwen2.5，小模型先答，对自己答案的概率低于阈值才交给大模型。60% 的请求留在小模型上，能耗省 41%、准确率只掉 2.9 分。还发现按提示词选模型的路由器几乎不比随机好。
- **RuqLM**：0.74M 到 30M 参数的五个阿拉伯语小模型。拼写和词汇多样性在最小模型就已饱和，参数增加主要换来的是「角色在故事里能持续出现」。另外发现 70B LLM 裁判在语法和一致性上给所有故事都打满分，没法用来区分。

**多模态理解与生成**

- **ArcheOne-3D**：给一张图和一句指令，多模态大模型直接输出被指物体的 3D 框，可选输入深度图。数据集有 85.8 万张图、469 万个 3D 框。基于它的 VLA 在 RoboTwin 2.0 上成功率提升 4.2%。
- **OpenOCRv2**（复旦）：用三个不同的标注模型交叉对齐，自动把 1,200 万张图变成 6,000 万个识别样本。检测 900 万参数、识别 2,200–3,700 万参数，在 35 项任务中的 29 项进入专用 OCR 系统前三。
- **Flux Learns to Write**（UIUC）：把图像生成模型 Flux 改造成既能生成也能理解的统一模型，用分块离散 flow matching 生成文本，再用一个同时看文字推理质量和图像重建质量的 RL 目标训练。
- **BiSeek**：视频-语言模型先读视频再读问题，因果注意力让视频位置看不到问题。BiSeek 改成双向编码，再从视频位置直接读出时间段、框和掩码。
- **MTVEdit-Bench**（Lovart）：多轮视频编辑时，每次编辑都会让亮度、画质和音质悄悄变差，即使让模型「什么都别改」也会漂移。基准有 350 条 5 轮和 10 轮编辑链，并提出用模型自己的多轮结果来训练以减少漂移。
- **EraseAnything**：擦除视频里的物体时连同影子和倒影一起去掉，也能擦掉位置不确定的字幕和水印。
- **Mosaic4D**（慕尼黑工大）：从视频生成 4D 网格时，每帧用一个沿相机射线放置的独立框，大位移和大形变时不再损失分辨率。
- **Latent Transform Attention**：把从无标注视频学到的「潜动作」表示为正交矩阵放进注意力里，让它们自然可组合，用来训练可控相机的视频世界模型。
- **Valen-Decision-1.5**：0.8B–27B 五个开源模型，一次前向直接输出是非、选择和打分的概率，不生成文本。4B 模型在 BANKING77 客服工单上能自动分流 76% 的工单，被接收部分的错误率 1.85%。
- **Cheap to Adapt, Easy to Attack**（港大）：很多私有决策模型（如金融风控）是从少数公开底座微调来的。用同一底座微调出的公开「兄弟模型」制造对抗图片，能翻转私有目标 56% 的正确决策，接近白盒攻击的 63%。**对金融场景是直接的安全提醒。**
- **Irodori-TTS v5**：开源日语语音合成，支持声音克隆和用文字描述声音，常用汉字读音准确率 95.1%。

**机器人与世界模型**

- **AuxGeoWAM**（清华）：训练时加一个预测当前和未来 3D 点图的辅助分支，只把几何信息的梯度传回主干，推理时去掉。LIBERO 99.25%，真实抓放任务 75%，比最强基线高 22.5 个百分点。
- **PhysHow**：网上有 20 多万份操作指南，但没写「试管倾斜会洒」这种物理细节。coding agent 把指南写成仿真环境，并自动检查「机器人不动时目标不能达成、专家策略每次都能达成」。生成 500 个环境，前沿 agent 最高只有 28.9% 成功率。
- **Self-Shot**（南洋理工）：机器人 agent 一开始没有示范，每轮结束后把自己做成功的步骤拼成示范供下次参考。在 42 个 RoboDojo 任务上，平均进度分从 40.9 提到 53.8，不需要专家数据和奖励信号。
- **JEV-WAM**：人手和机器人的动作都编码成同一种「虚拟夹爪」序列，机器人看一段人手视频就能照做，不需要人和机器人配对数据。
- **Ego-MINT**（上交）：用 11,128 小时机器人和人类第一视角数据训练通用操作策略，把人手映射为虚拟平行夹爪。
- **ScaleMore**（港理工）：机器人策略改为预测物体如何运动，而不是生成整张图像，并报告了运动预训练的扩展规律。
- **Te-LAWM**（布朗大学）：世界模型一步预测多步动作的结果，用来给分层 RL 生成子目标，减少长程预测误差的累积。
- **Normal Is Relative**：时序异常检测改为「拿一段正常数据和待测片段对比」。2.7M 参数，只用合成数据训练 0.37 个 GPU 小时，在五个评测里的四个排第一。

## 本期观察

**「研究型 agent」的评测正从「答对」转向「是否推进了已知边界」。** OpenPhysics-Bench 固定一个文献参照，只有超过它才得高分；PreMortem 则问 agent 提的改动在实测前能不能被预判。两篇的共同发现是：方向选对比投入时间更重要。OpenPhysics 里 78% 的突破在第一小时出现；PreMortem 里裁判能粗略区分好坏改动，但不足以显著节省实验时间。

**多篇论文在测「模型能不能用自己的经历变强」。** SENS 用自己两个版本的分歧出题，九轮持续提升；Self-Shot 把机器人自己的成功片段拼成示范；Thanks for Failing 把失败尝试当成反面信号。这类方法的共同前提都是有一个可靠的自动判分器。而 False Lean 4 Reports 恰好提醒，判分器一旦给出假报告，模型几乎会照单全收。

## 留给后续的问题

1. OpenPhysics-Bench 的 35 个新结果里，有多少会被领域期刊或码表维护者正式收录？
2. SENS 换到更大模型、或给单纯多轮 RL 同等算力时，九轮的提升还剩多少？
3. PreMortem 里裁判偏爱「后提出的改动」，这种偏差在其它 agent 评审场景（代码评审、论文评审）里是否也存在？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.18501](https://huggingface.co/papers/2612.18501) | OpenPhysics-Bench: Measuring Autonomous AI Research at the Frontier of Physics |
| [2612.19038](https://huggingface.co/papers/2612.19038) | ArcheOne-3D: Grounding Any 3D Object in the Wild |
| [2612.19433](https://huggingface.co/papers/2612.19433) | OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems |
| [2612.20313](https://huggingface.co/papers/2612.20313) | NexTron: Next-Generation Training Engine for Frontier Models |
| [2612.21728](https://huggingface.co/papers/2612.21728) | AuxGeoWAM: Auxiliary Geometry Denoising for World Action Models |
| [2612.20551](https://huggingface.co/papers/2612.20551) | SENS: Self-Evolving LLM via OPD for Needs-Driven Synthesis |
| [2612.16507](https://huggingface.co/papers/2612.16507) | Cheap to Adapt, Easy to Attack: Shared Adversarial Vulnerabilities Across Typed Decision Models |
| [2612.20507](https://huggingface.co/papers/2612.20507) | LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity |
| [2612.17324](https://huggingface.co/papers/2612.17324) | PhysHow: Grounding Procedural Knowledge into Physical Experience |
| [2612.06439](https://huggingface.co/papers/2612.06439) | Flux Learns to Write |
| [2612.20721](https://huggingface.co/papers/2612.20721) | BiSeek: Repurposing Generative Video--Language Models for Fine-Grained Perception |
| [2612.20174](https://huggingface.co/papers/2612.20174) | MTVEdit-Bench: Benchmarking Editability and Audio-Visual Quality in Multi-Turn Video Editing |
| [2612.20776](https://huggingface.co/papers/2612.20776) | EraseAnything: A Unified Video Eraser for Objects and Overlays |
| [2612.21487](https://huggingface.co/papers/2612.21487) | Thanks for Failing: Better Test-Time Search from Wrong Attempts |
| [2612.18192](https://huggingface.co/papers/2612.18192) | CoGrow: Agentic Co-Evolution for Mastering Long-Horizon Tasks |
| [2612.22658](https://huggingface.co/papers/2612.22658) | ScaleMore: Scaling Object Motion Representations for Robotic Manipulation |
| [2612.20074](https://huggingface.co/papers/2612.20074) | Self-Shot In-Context Learning for Robot-Use Agents |
| [2612.18685](https://huggingface.co/papers/2612.18685) | Mosaic4D: Ray-Anchored 4D Mesh Generation |
| [2612.19976](https://huggingface.co/papers/2612.19976) | Valen-Decision-1.5 Technical Report |
| [2612.21234](https://huggingface.co/papers/2612.21234) | PreMortem: Predicting the Payoff of Agentic Code Changes |
| [2612.20156](https://huggingface.co/papers/2612.20156) | Irodori-TTS v5 Technical Report |
| [2612.15909](https://huggingface.co/papers/2612.15909) | Self-Supervised Camera-Controllable World Models with Latent Transform Attention |
| [2612.18451](https://huggingface.co/papers/2612.18451) | Config2Weights: Generating LLM Initializations from Architecture Configurations |
| [2612.09104](https://huggingface.co/papers/2612.09104) | JEV-WAM: In-Context Learning from Human Ego Demonstrations |
| [2612.15898](https://huggingface.co/papers/2612.15898) | Agentic Skill Attribution via Causal Graph Discovery |
| [2612.02471](https://huggingface.co/papers/2612.02471) | Language Models Under False Lean 4 Reports: Initial Decisions and Final Proofs |
| [2612.19892](https://huggingface.co/papers/2612.19892) | Ego-MINT: Learning Generalist Manipulation Policies from Ego-Centric Human and Robot Data |
| [2612.18082](https://huggingface.co/papers/2612.18082) | CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications |
| [2612.20787](https://huggingface.co/papers/2612.20787) | Normal Is Relative: Time-Series Anomaly Detection as In-Context Comparison |
| [2612.20272](https://huggingface.co/papers/2612.20272) | Hierarchical Reinforcement Learning with Temporally-extended Latent Action World Models |
| [2612.19103](https://huggingface.co/papers/2612.19103) | RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persistence Scales |
| [2612.19911](https://huggingface.co/papers/2612.19911) | CG-DIS: Confidence-Gated Dynamic Inference for Energy-Efficient Large Language Models on Consumer Laptops |
| [2612.20369](https://huggingface.co/papers/2612.20369) | MSP: From Weight-Space Programming to Model-Space Programming for Zero-Gradient Repair of Foundation Models |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日早班（12-15 周二 07:57 UTC，systemd `digest-hf-am` 触发）。`runlog check` 只报本任务 `start` 未 `done`（进行中），无空缺；上一份是 12-14 下午的 [[2026-12-14-hf-daily-papers-dec14b]]。
> **读取时刻**：12-15 07:58 UTC，快照 `~/fetch-cache/hf83/`；基线 `~/fetch-cache/hf82/`（12-14 17:42）。

#### 桶读数（id 集合差）

| 桶 | 12-14 17:42 | 12-15 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-11（周五） | 50 | 50 | 0 | 0 |
| 12-12（周六） | 0 | 0 | — | — |
| 12-13（周日） | 0 | 0 | — | — |
| 12-14（周一） | 42 | 48 | 6 | 0 |
| **12-15（周二）** | — | **27** | **27** | — |

#### 抓取前的预测（`hf83/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-15 桶 | 点 20，[5,45] | 27 | 成立 |
| 12-14 桶 | [42,55] | 48 | 成立 |
| A | 点 25，[8,55] | 33 | 成立 |
| 12-11–12-13 桶 | +0–3 | +0 | 成立 |
| 消失 | 0–2 | 0 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf82` 新出现的 id | 33 |
| B | 窗口里没被 12 月任何 HF digest 引用过的 id | 33 |
| B − A / A − B | | 0 / 0 |

全部 33 篇逐条写入总览表与参考文献。

#### 全文与配图

- OpenPhysics-Bench：HF `.md` 为页面外壳（`<!doctype html>` 开头），改用 arXiv HTML（保留 MathML `alttext`）；图取 `2612.18501v1/fig1_overview_paper.png`。
- SENS：arXiv HTML 无位图（矢量图），用 PDF + pymupdf 渲染第 2 页 Figure 1 区域。

---

**落盘核验（照抄脚本输出）**：① ids cited 33 not in window []（checked 12-15 08:13 UTC vs snapshot hf83 5 buckets）· ② References label↔title mismatches 0 · ③ figs referenced 2 unresolved [] unreferenced [] · ④ table rows 33 upvote mismatches [] · ⑤ 不在 bib 0 []。入库 33/33（3536 → 3569，逐 id 后台，0 重试）。

</details>
