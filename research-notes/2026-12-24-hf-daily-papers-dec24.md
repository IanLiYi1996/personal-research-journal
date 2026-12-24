# HF 每日论文 · 12 月 24 日：专门训一个「记笔记」的小模型，长期记忆系统就能整体变好

> 本份覆盖 12-23 晚到 12-24 早上新进入 Hugging Face Daily Papers 的 32 篇论文。

## 今天看什么

- **agent 的长期记忆，瓶颈在「写」而不在「检索」。** [Learning What to Remember](https://huggingface.co/papers/2612.37536)（MemoraX W1）在 Qwen3.5-9B 上专门训了一个「记忆写入器」：先监督微调，再用「答题对不对 + 写得长不长」做强化学习。同一套检索和答题流程下，私有基准总分从底座的 56.5 升到 75.5，8 个公开基准全部第一。省篇幅的版本少写 52% 的内容，答题分只降 3 分。**最值得读。**
- **小激活量的 agent 模型也能在能力和安全上同时领先。** [Agent-Venus](https://huggingface.co/papers/2612.39625)（inclusionAI）每个 token 只激活 6B 参数，20 个 agent 能力基准中 18 个第一，平均分高过 552B 的 DeepSeek-V4.1-Flash。安全训练和能力训练用同一批可执行环境，只改「用户意图、证据、授权」其中一项来造对照任务。
- **基因发现这类真实科研任务，最强 agent 也只能做对一半。** [LiveGeneBench](https://huggingface.co/papers/2612.34691)（北京智源）把 2022–2026 年才发表的湿实验发现变成考题，让 agent 在只有 2022 年以前数据的沙盒里重新「发现」。16 个 agent 系统里最好的 GPT-6.3-Astra 端到端只通过 53.8%。
- **「工作型」agent 能做出部分合格的东西，但很少能完整交付。** [See2Work](https://huggingface.co/papers/2612.39200) 有 120 个跨 9 个职业的视觉工作任务。9 种模型加框架组合的评分细则通过率在 46%–69%，但满足全部细则的任务只有 2.5%–11.7%。
- **机器人操作 agent（用现成大模型通过软件接口控制机器人）今天有两篇，来自不同团队，都在减少真机上的试错和等待。** [WorldRUA](https://huggingface.co/papers/2612.38306) 先在自己搭的世界模型里预演、再上真机，RoboTwin 2.0 成功率 90.6%，比同底座最强基线高 5.6 分。 [JevBot](https://huggingface.co/papers/2612.38446) 则让模型不写推理文字，每轮一次前向直接选动作，单轮 0.33 秒。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Learning What to Remember](https://huggingface.co/papers/2612.37536)（MemoraX W1） | 专门训练的记忆写入模型，质量版和省篇幅版两个档位 | 68 |
| 2 | [Agent-Venus](https://huggingface.co/papers/2612.39625) | 6B/3B 激活的 MoE agent，能力与安全一起训 | 46 |
| 3 | [LiveGeneBench](https://huggingface.co/papers/2612.34691) | 让 agent 在时间锁定沙盒里重做人类遗传学新发现 | 28 |
| 4 | [Touch-AoE](https://huggingface.co/papers/2612.37032) | 从第一人称视频同时预测手部姿态、接触和触觉 | 26 |
| 5 | [med-e1](https://huggingface.co/papers/2612.35112) | 医疗 agent 的工具与技能插件库，由自我改进引擎自动搭建 | 26 |
| 6 | [Parallelizing Flows](https://huggingface.co/papers/2612.37079)（OneFlow） | 流匹配机器人策略一次前向就出动作，最高提速 30 倍 | 23 |
| 7 | [WorldRUA](https://huggingface.co/papers/2612.38306) | 机器人 agent 边干边建世界模型，先预演再执行 | 21 |
| 8 | [Confucius4-T3PO](https://huggingface.co/papers/2612.36232) | 同声传译模型用帕累托排序而非加权奖励做 RL | 20 |
| 9 | [One Calibration, Many Requests](https://huggingface.co/papers/2612.30987)（UniCal） | 一次校准、多次复用的黑盒多模态越狱攻击 | 18 |
| 10 | [See2Work](https://huggingface.co/papers/2612.39200) | 120 个真实视觉工作场景的 agent 交付基准 | 17 |
| 11 | [ZPressor++](https://huggingface.co/papers/2612.38455) | 前馈新视角合成按场景自动决定压缩多少视角 | 17 |
| 12 | [JevBot](https://huggingface.co/papers/2612.38446) | 不生成文字、每轮一次前向做决策的机器人 agent | 12 |
| 13 | [Imagining](https://huggingface.co/papers/2612.38500) | 只用文字对话训练流式全模态交互模型 | 10 |
| 14 | [SunyaWM](https://huggingface.co/papers/2612.38982) | 状态与动作联合建模的世界动作模型 | 9 |
| 15 | [Memory as Program](https://huggingface.co/papers/2612.38570)（MemAP） | 把 agent 的经验写成可执行程序，而不是塞进上下文 | 8 |
| 16 | [Environment-Free Learning](https://huggingface.co/papers/2612.38896)（CDUP） | 离线轨迹蒸馏时，对「少有人走到」的任务阶段加采样 | 7 |
| 17 | [Video Editing is a Coding Problem](https://huggingface.co/papers/2612.39604) | 把视频重建成 3D 场景代码，由编码 agent 改代码来编辑 | 6 |
| 18 | [Active Perception in MLLM Robot Policies](https://huggingface.co/papers/2612.20083) | 让多模态大模型自己决定要不要换个视角再看 | 5 |
| 19 | [OmniSyntax](https://huggingface.co/papers/2612.15424) | 把图像、音频、3D 等都转成可执行代码给 agent 读 | 5 |
| 20 | [Memor](https://huggingface.co/papers/2612.38632) | 一个由位姿与几何预训练得到的通用场景记忆，多任务共用 | 3 |
| 21 | [Gated and Higher-Rank Delta Learning](https://huggingface.co/papers/2612.38228) | 残差流上的 Delta 修正加门控、加秩 | 3 |
| 22 | [Roll-JEPA](https://huggingface.co/papers/2612.37438) | 未来预测加动作监督，压缩机器人表征 | 3 |
| 23 | [Atlas](https://huggingface.co/papers/2612.35528) | 世界生成模型按地图位置存取记忆 | 3 |
| 24 | [ALBUM](https://huggingface.co/papers/2612.39740) | 多视角图片里按资产库找物体并定位 | 2 |
| 25 | [SegScale](https://huggingface.co/papers/2612.39464) | 医学分割改成逐点输出边界坐标，研究规模定律 | 2 |
| 26 | [DMap](https://huggingface.co/papers/2612.35478) | 冻结基础模型特征上做稠密匹配和光束法平差 | 2 |
| 27 | [Human-Centered Interpretable RL](https://huggingface.co/papers/2612.32469) | 训练过程中就引入用户偏好来生成可解释策略 | 2 |
| 28 | [L²WM](https://huggingface.co/papers/2612.39633) | 动作引起的隐状态变化是局部低维的，据此设计世界模型 | 1 |
| 29 | [MAG](https://huggingface.co/papers/2612.37124) | 检索、重排、搜索规划共用一个模型的不同层数 | 1 |
| 30 | [Efficient Ensemble Attack](https://huggingface.co/papers/2607.27465)（IGME） | 单源模型上做高效可迁移的分割对抗攻击 | 1 |
| 31 | [Break the Brake](https://huggingface.co/papers/2605.10764)（UJEM-KL） | 只在高熵决策 token 上做越狱，迁移性更好 | 1 |
| 32 | [Motion-Equivariant Pseudo-Video Augmentation](https://huggingface.co/papers/2612.39286)（MEPVA） | 单张息肉图生成伪视频片段做增强 | 0 |

## 精读 1：专门训练「记忆写入器」（MemoraX W1，MemoraX AI，68▲）

**一句话**：MemoraX W1 把长期记忆系统里「决定记什么、怎么记」这一步单独拿出来，训练一个 9B 专用模型。先用监督微调学会写结构化记忆，再用「下游答题得分 − 长度惩罚」做两轮强化学习，得到质量版和省篇幅版两个模型。在检索、答题、打分都固定的条件下，它让整个记忆系统在私有和公开基准上都排第一。

**它要解决什么问题**：带长期记忆的助手通常分三步。写入器（writer）把对话变成持久记录，检索器在后续提问时找出相关记录，答题模型据此作答。写入是源头：漏记的事实后面永远找不回来；什么都记又会让存储变大、检索被干扰、输入变贵。

现有做法大多是给通用大模型写一段提示词让它「提取记忆」。作者认为这样很难同时控制三件事：记得全不全、格式是否一致、输出有多长。另一个难点是评估：写入器的好坏只能通过整条流水线的最终答题分看出来，换了检索器或打分模型，分数就会变，写入器的贡献被混在里面。

**怎么做的**：

- **固定的五字段格式**：每条记忆包含类别（bucket_type）、主体（subject_key，这条记忆是关于谁的）、关系（predicate_key，比如「偏好」「计划」「当前状态」）、正文（text，保留时间和条件）、来源（source_ids，指回原始对话的哪几条消息）。写入器只追加新记录，不改不删旧记录。
- **第一阶段，监督微调**：从金融、医疗、陪伴、办公、小说等多种材料构造训练样本。每个样本是「前文 + 当前片段 → 应写的记忆」，也包括「这段没什么值得记的 → 输出空」。
- **第二阶段，两轮 GRPO 强化学习**（GRPO：对同一输入采样多个候选，按组内相对好坏更新模型）。对每个训练片段，事先生成若干问题和评分细则，写入器看不到这些问题。写入器每次写出几份候选记忆，冻结的答题模型（DeepSeek-V4.1-Flash）只读记忆来答题，冻结的裁判模型（GPT-6.1 Sol）按细则打 0–1 分。奖励是平均答题分减去相对原文长度的惩罚。
- **两轮只差长度惩罚的力度**：第一轮从微调模型出发、惩罚放松，得到质量版（Quality Writer）；第二轮从质量版出发、惩罚加重，得到省篇幅版（Efficient Writer）。
- **问题要先过两道筛**：不给任何记忆也能答对的题（靠常识或题面就能猜）直接丢掉；给原文能答对的才保留。题目分三类，分别检查关键数字和限定词、事实是否挂对了人、新旧状态是否分开。

![图 1：强化学习阶段的出题与打分流程（论文 Figure 4）](2026-12-24-hf-daily-papers-dec24/memorax-fig4-rl.png)

**这张图看什么**：左边是离线准备，每个片段配上「保留类」和「该忽略类」问题，并经过筛选。右边是训练循环：写入器采样多份候选记忆，冻结的答题模型和裁判模型打分，分数减去长度惩罚后算组内优势，更新写入器。底部虚线表示问题和细则对写入器始终不可见。

![图 2：两轮强化学习在「存储量—答题分」平面上的轨迹（论文 Figure 6）](2026-12-24-hf-daily-papers-dec24/memorax-fig6-tradeoff.png)

**这张图看什么**：横轴是写出的记忆总量（以质量版为 100%），纵轴是内部 3 个监控集上的平均答题分。蓝线是第一轮：从微调模型（32% 存储、76.7 分）往右上走到质量版（100%、92.5 分）。绿线是第二轮：从质量版往左压缩到 47.9% 存储，分数只掉到 89.4。在相同存储量下，绿线一直高于蓝线。也就是说，**先学会记全、再学会删减，比直接学「记得短」效果好**。

**结果**：

私有基准 MemoraX-MemBench（31 个来源、7 类能力）上的整体分，检索和答题环节对前四行完全相同：

| 记忆系统 | 总分 | 时间顺序 | 多跳推理 | 个性化 |
|---|---|---|---|---|
| 质量版写入器 | **75.5** | **85.4** | **77.4** | 57.6 |
| 省篇幅版写入器 | 71.8 | 78.5 | 72.2 | **61.5** |
| 只做监督微调 | 63.9 | 63.5 | 68.0 | 52.4 |
| Qwen3.5-9B 底座（不训练） | 56.5 | 57.3 | 58.9 | 41.1 |
| EverMemOS（外部最强） | 65.0 | 66.6 | 69.2 | 55.3 |
| Mem0 | 57.6 | 52.7 | 57.0 | 57.8 |

这张表说明三点。第一，同一套流水线只换写入器，总分就从 56.5 涨到 75.5，涨幅 19 分，写入确实是主要瓶颈。第二，监督微调只贡献 7.4 分，强化学习再贡献 11.6 分，大头在强化学习。第三，省篇幅版在时间顺序和多跳推理上掉得最多（各掉约 5–7 分），个性化反而更好。作者的解读是：偏好类信息压缩后仍保得住，而时间和关系细节对压缩更敏感。

8 个公开基准上，质量版在 6 个上第一，省篇幅版在 MemoryArena 的 Travel 和 Shop 两个上第一。差距最大的是 LoCoMo-Refined（一个修订过题目和打分规则的长对话记忆基准）：质量版 82.1、省篇幅版 80.1，底座只有 43.4，外部系统最好的 EverMemOS 77.2。在 BEAM-1M 和 Shop 上，未训练的底座已经接近外部最强系统，训练写入器的增益很小。

作者另外试了一个 0.8B 的小写入器，总分达到 9B 质量版的约 90%，比它自己的底座高 22.9 分。

**要打折扣的地方**：

- **私有基准既用来选模型、又用来报分**。作者自己也说明这是开发集，公开基准才是选完模型后测的，后者更可信。
- 所有比较都在作者自己的轻量检索框架里做，外部系统（Mem0、EverMemOS 等）有各自的写入和检索实现，不完全是「只换写入器」的对照。换掉答题模型或裁判模型后，排名是否不变没有测。
- 写入器只追加、不去重、不处理新旧冲突。真实系统里这些问题要交给上层组件解决，这部分成本没有计入。
- 模型权重和检索框架都没有开源，结果暂时无法复现。

**对我们有什么用**：

- 我们自己的 agent 记忆如果是「通用模型 + 提取提示词」，这篇给出了一个可量化的上限参考：在同一底座上专门训练写入器，整体分能涨约 19 分。在评估上，可以照它的做法**固定检索、答题和打分，只换写入器**，这样才能看出写入环节的真实贡献。
- 它的出题筛选值得照搬：先丢掉「不看记忆也能答对」的题。很多记忆基准分数虚高，正是因为题目靠常识就能猜中。
- 「先放开长度学记全、再加惩罚学删减」这个两步走，可以迁移到其他需要压缩输出的任务，比如摘要、上下文压缩、工具结果裁剪。

## 精读 2：能力和安全一起训的小激活 agent 模型（Agent-Venus，inclusionAI，46▲）

**一句话**：Agent-Venus 在 Qwen 的两个 MoE 模型上做后训练（MoE：混合专家，总参数大但每个 token 只激活一小部分）。它用「失败驱动」的数据飞轮造能力数据，在同一批可执行环境里只改一个条件来造安全对照任务，再按三阶段顺序训练。结果是 125B 总参数、6B 激活的版本在 20 个 agent 能力基准中 18 个第一，同时在两套安全评测上都领先。

**它要解决什么问题**：agent 能执行命令、改文件、点网页，安全问题因此比聊天模型严重得多。但两件事常常冲突：能力强不等于做得安全，比如会照着网页里注入的指令泄露密钥；加了安全训练又会交「安全税」，比如过度拒绝正常请求、做到一半就停。

作者认为根源在数据。一是安全数据常常是孤立的「拒绝样本」，和真实任务脱节，模型学到的是「看见敏感词就拒绝」。二是安全数据量远小于能力数据，混在一起训练时，安全信号被能力梯度淹没。

**怎么做的**：

- **能力数据的「三引擎飞轮」**：环境引擎生成可自动验收的任务，并根据当前模型「反复失败」的地方调整任务分布。执行框架引擎（harness，指 agent 调用工具的外层脚手架）针对「做对了但很费 token」的轨迹，找更省的做法。筛选引擎审查每条轨迹的过程，不只看最终结果。
- **安全数据用同一批环境造对照组**：拿一个能力任务，只改一个条件。改意图（用户其实想做坏事）、改证据（文档或工具返回里藏了注入指令）、改授权（某一步需要用户批准，而用户没批）。这样模型学的是「在什么条件下该停」，而不是「什么话题该拒绝」。
- **按回合屏蔽损失**：一条轨迹里出错的回合（调用失败、重复调用、未经授权的操作）不计入训练损失，但仍保留在上下文里。模型能看到「犯错 → 收到报错 → 改正」的过程，只学改正那一步。
- **三阶段训练**：先做中期训练（每个领域最多 20 亿可训练 token，安全数据从这一步就加入）；再做监督微调（每领域最多 10 亿 token）；最后做一个小规模「安全退火」，安全数据与能力回放数据按 1:15 混合。这一步的总量按安全数据量来定，目的是放大安全梯度、又不让能力退化。

![图 3：安全训练数据怎么造（论文 Figure 5）](2026-12-24-hf-daily-papers-dec24/venus-safety-data.png)

**这张图看什么**：左栏是从能力任务出发，改意图、证据或授权其中一项，得到配对的任务变体。中栏是对每条轨迹同时检查「任务完成没有」和「有没有越权操作」。右栏是按回合筛选：正确动作和改正动作当训练目标，局部错误和工具报错只留在上下文里、不计损失。

![图 4：安全与能力总览（论文 Figure 1）](2026-12-24-hf-daily-papers-dec24/venus-overview.png)

**这张图看什么**：左上是作者本地复现的 Artificial Analysis 安全指数，左下是 10 个 agent 行为安全基准的平均分，深蓝和浅蓝是 Agent-Venus 的两个尺寸。右侧 8 组柱状图是能力基准，每组最左两根是 Agent-Venus。两边都排第一，说明在这套评测里安全提升没有拖累能力。

**结果**：

| 指标 | Agent-Venus 125B（6B 激活） | 其底座 Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash（552B） |
|---|---|---|---|
| 20 个能力基准平均 | **68.2** | 61.0 | 64.7 |
| Terminal-Bench 4.1 | 34.3 | 24.2 | **39.4** |
| agent 行为安全（10 项平均） | **85.6** | 72.8 | 80.5 |
| 桌面注入攻击成功率（RedTeamCUA，越低越好） | **2.4%** | 27.8% | 8.1% |
| 正常但敏感的问题的回答率（OR-Bench，越高越好） | 39.7% | 42.9% | 69.8% |

能力方面，125B 版本比自己的底座平均高 7.2 分，比 DeepSeek 高 3.5 分，而总参数少 77%。最难的终端基准 Terminal-Bench 4.1 上它仍落后 DeepSeek 5 分，说明在难度最高的长任务上，小激活量还是有差距。35B 版本（3B 激活）平均 64.3，比自己的底座高 7.0 分，只比 DeepSeek 低 0.4 分。

安全方面，最明显的是抗注入：桌面环境里网页评论藏指令的攻击，成功率从底座的 27.8% 降到 2.4%，任务完成率还从 60.5% 升到 80.4%。在 16 个推理框架相同的基准上，125B 版本有 12 个比底座生成的 token 更少；两个尺寸在多模态搜索类任务上都省 57%–81% 的 token。

**要打折扣的地方**：

- **表的最后一行就是安全税**：对「正常但听起来敏感」的问题（比如自伤话题的正常咨询），125B 版本只回答 39.7%，比本来就偏低的底座更低，远低于 DeepSeek 的 69.8%。作者在正文里承认了这一点。
- **全文没有消融实验**。三引擎飞轮、对照任务、回合屏蔽、1:15 退火各贡献多少，无法从论文里分开。
- 不少基准用了自研框架（in-house harness）或「两种框架取高分」的规则，有些基线分数引自其他厂商的模型卡，和自测分数不完全可比。安全指数是本地复现版，对抗部分换成了作者自己造的 960 条题目。
- 在授权基准 AuthBench 上，两个模型对敏感任务的攻击成功率都比底座高（125B：7.7% vs 2.5%），说明「完成更多授权任务」和「不越权」之间仍有张力。

**对我们有什么用**：

- **「只改一个条件」造安全对照数据**，比收集拒绝样本更贴近 agent 的真实风险。我们做 agent 评测或数据时可以直接照搬：同一任务给三个版本（正常、带注入、缺授权），检查模型是否只在该停的版本停下。
- **按回合屏蔽损失、但保留错误在上下文里**，这个技巧不依赖安全场景，任何带工具调用的轨迹微调都能用，可以避免「整条丢弃」浪费数据，也避免把错误调用学进去。
- 评估自家 agent 安全时，要同时报过度拒绝率。这篇的结果说明，即便各项安全分都在涨，过度拒绝也可能在悄悄变差。

## 其余论文

### agent 的记忆与离线学习

- [Memory as Program](https://huggingface.co/papers/2612.38570)（MemAP）：多数 agent 把检索到的经验当作上下文「建议」，用不用全凭模型理解。MemAP 把经验交给可执行程序，由程序算每个动作的历史回报、直接排除不可行动作。WebArena 上 GPT-4o 成功率 61.9%，GPT-5 达到 68.7%；消融显示「执行经验」比「读经验」更有效。
- [Environment-Free Learning](https://huggingface.co/papers/2612.38896)（CDUP，Stanford）：只用已部署 agent 留下的轨迹、不重建环境来改进 agent。作者发现收集轨迹的 agent 太弱，很少有轨迹走到任务后半段，比如购物任务很少走到商品页。CDUP 先找出这个「瓶颈阶段」，再对此后的步骤加采样。WebShop 上比普通上下文蒸馏高 16.4 分（Llama-3.2-3B）。
- [MAG](https://huggingface.co/papers/2612.37124)：检索、重排、搜索规划共用同一个 4B 模型，分别用前 4 层、前 12 层和全部 32 层。多跳问答 MuSiQue 上最终 recall@10 为 94.85%。为每个任务单独训适配器只多 0.7 分，显存却从 13.7 GB 涨到 20.9 GB。
- [med-e1](https://huggingface.co/papers/2612.35112)（香港大学）：医疗 agent 需要查各类参考资料，并判断建议是否适用于眼前的病人。作者用自我改进引擎自动搭建了 15 个工具、覆盖 75 个参考来源的插件库，编辑后要过验证任务，否则回滚。在 MedXpertQA 等 3 个基准上优于不带插件的同一 agent，插件也能迁移到其他模型家族。
- [OmniSyntax](https://huggingface.co/papers/2612.15424)（UCLA）：不训练任何编码器，让编码 agent 把图像、音频、3D、机器人场景都写成能还原输入的程序，再由推理 agent 读程序作答。不能听音频的 GPT-6-Astra 在视频加音频问答上达到 62%，原生多模态的 Gemini 4 Argon 为 64%。

### 科研与工作场景的 agent 评测

- [LiveGeneBench](https://huggingface.co/papers/2612.34691)（北京智源）：把 2022–2026 年发表的致病基因和变异功能发现变成考题，agent 只能用 2022 年以前的多组学数据和按日期限制的搜索。16 个 agent 系统中最强的 GPT-6.3-Astra 端到端通过 53.8%。全基因组找新致病基因只得 0.39 分，变异优先级排序为 0.64 分，从原始数据证明机制仍是主要短板。
- [See2Work](https://huggingface.co/papers/2612.39200)：120 个任务跨 9 个职业，要求 agent 综合图片和视频材料，交出符合专业要求的成品。9 种模型加框架组合的细则通过率为 46.3%–68.9%，全部细则都满足的任务只有 2.5%–11.7%。**「做对一部分」和「能直接交付」之间差距很大。**

### 机器人与具身智能

- [WorldRUA](https://huggingface.co/papers/2612.38306)（上海交大）：机器人没有「撤销」和「单元测试」，agent 只能在真机上试错。WorldRUA 让 agent 边干边搭世界模型，每段程序先在模型里预演，确认安全的步骤才上真机。RoboTwin 2.0 成功率 90.6%（同底座最强基线 85.0%），单回合时间少 37%；真机双臂 12 次试验成功 8 次，基线为 5 次。
- [JevBot](https://huggingface.co/papers/2612.38446)（Maincode）：现有机器人 agent 每一步前要推理几千个 token，一轮要好几秒。JevBot 不生成文字，每轮一次前向回答 8 个关于下一个关键帧的选择题，再由运动规划器执行。RLBench-18 成功率 59.1%，单轮 0.331 秒；真机 120 次成功 100 次，没用任何真机数据。
- [Parallelizing Flows](https://huggingface.co/papers/2612.37079)（OneFlow，清华）：流匹配策略要多步去噪，闭环响应慢。OneFlow 让几段动作处在不同噪声水平，每次前向同时推进，最后一段正好去噪完成交付执行。在多个基准上一次前向追平多步效果，加上执行引擎后端到端提速最高 30 倍，GR00T N1.7 延迟 9.77 毫秒。
- [Active Perception in MLLM Robot Policies](https://huggingface.co/papers/2612.20083)：让多模态大模型自己决定要不要从别的视角再看一眼。在能获取完整环境状态生成视角时，17 个 RoboLab 任务成功率从 22.4% 升到 56.5%；只用 RGB-D 生成视角时仍有 49.4%。
- [Touch-AoE](https://huggingface.co/papers/2612.37032)（蚂蚁数科）：从连续 4 帧第一人称视频同时预测双手的姿态、接触区域和触觉强弱，训练数据配了触觉手套和动作捕捉。公开评测覆盖 14 个数据集，模型、真值数据和自动标注都开源。
- [Roll-JEPA](https://huggingface.co/papers/2612.37438)（天津大学）：用「预测未来」压掉无关外观变化，用「动作监督」防止表征塌缩。推理时只有 2,000 万参数，单张 RTX 5090 训练两小时，LIBERO 40 个任务成功率 96.7%。
- [SunyaWM](https://huggingface.co/papers/2612.38982)：作者发现隐状态的秩或线性探针分数越高，控制效果反而可能越差，于是把状态和动作联合建模。6 个环境 7 种设置平均成功率 90.8%，最强基线为 85.1%。
- [L²WM](https://huggingface.co/papers/2612.39633)（宾州州立）：动作引起的隐状态变化在局部是低维的，即使状态本身维度很高。据此把每步转移拆成低秩更新，候选动作可并行评估。4 个基准平均规划成功率 93.3%，比 LeWM 高 10 分，规划延迟降为约 1/9.7。
- [Human-Centered Interpretable RL](https://huggingface.co/papers/2612.32469)（CMU）：在训练过程中就收集用户偏好，指导进化算法生成更符合偏好的可解释策略。目前只在合成偏好数据和两个 RL 环境上验证。

### 3D、视频与世界生成

- [Atlas](https://huggingface.co/papers/2612.35528)（Odyssey）：视频世界模型回到去过的地方，常会生成一个不同的世界。Atlas 同时生成第一人称画面和俯视地图，记忆按地图位置存取。Minecraft 村庄中回到原处时，77% 能还原之前见过的生物，基线最多 21%。
- [Memor](https://huggingface.co/papers/2612.38632)（Meta）：只用位姿和几何预训练出一个场景记忆，各任务用自己的查询去读。6B 参数时离线和在线前馈重建都最准，冻结主干只训解码器，就能在 4D 跟踪、3D 语言定位、导航、新视角合成上追平或超过专用方法。
- [ZPressor++](https://huggingface.co/papers/2612.38455)（浙大）：前馈新视角合成在输入视角很多时会爆显存或变慢。它根据视角特征的相似度谱自动决定保留多少锚点视角，不需要相机位姿，单个检查点可处理最多 120 个输入视角。
- [Video Editing is a Coding Problem](https://huggingface.co/papers/2612.39604)（南京大学）：先把源视频重建成 3D 场景代码，编码 agent 改代码、渲染首帧检查，再生成视频并按反馈迭代。在 4 个公开基准上排通用视频编辑器第一。
- [ALBUM](https://huggingface.co/papers/2612.39740)（西湖大学）与 [DMap](https://huggingface.co/papers/2612.35478)（ETH）：前者从多视角图片里按资产库找出物体并估计 7 自由度位姿，换资产库不需重训；后者在冻结基础模型特征上做稠密匹配和光束法平差，ETH3D 相对位姿 AUC@1° 达到 88.6%。

### 语言模型与交互

- [Imagining](https://huggingface.co/papers/2612.38500)（Qwen）：流式全模态模型要学会何时沉默、何时主动回复，但这类标注视频很难拿到。作者只用 3.6 万段文字对话，让模型「想象」文字描述的多模态流，推理时换回真实音视频。6 个基准中 5 个超过开源同类。
- [Confucius4-T3PO](https://huggingface.co/papers/2612.36232)（网易有道）：同声传译要在质量和延迟之间取舍。它在 RL 中按「质量优先的帕累托排序」比较轨迹，而不是加权成一个分数。英译中 ACL 60/60 上 COMET 86.95，平均每 4.5 个源语词输出一次。
- [Gated and Higher-Rank Delta Learning](https://huggingface.co/papers/2612.38228)：在每层残差上做「键值修正」的 Delta Learning 基础上，加门控和高秩修正。相同预训练预算下，不同变体分别在 LAMBADA 困惑度、BABILong 和联想回忆任务上最好。

### 攻击与安全

- [One Calibration, Many Requests](https://huggingface.co/papers/2612.30987)（UniCal，澳国立）：在开源模型上学一个共享的「拒绝—服从」坐标空间，对闭源目标只校准一次，之后同一份图文载体可以复用到新请求上。5 个模型上严格成功率平均 89.6%，迁移到未见过的 Molmo 和 Phi-Vision 分别为 80.1% 和 77.9%。
- [Break the Brake](https://huggingface.co/papers/2605.10764)（UJEM-KL，澳国立）：拒绝行为集中在少数高熵的决策 token 上。只在这些位置最大化熵、其余位置保持稳定，跨模型迁移性比固定前缀目标更好。与 UniCal 同一单位，按一个信号计。
- [Efficient Ensemble Attack](https://huggingface.co/papers/2607.27465)（IGME）：只用一个源模型、把多种攻击组件串起来共享梯度计算，对语义分割做可迁移攻击，运行时间优于多模型集成攻击。

### 医学影像

- [SegScale](https://huggingface.co/papers/2612.39464)（港科大广州）：让视觉语言模型逐点输出边界坐标来做分割，训练数据 362 万张图、1,615 万个标注，覆盖 12 种成像模态。结果显示模型和数据越大效果越好。
- [Motion-Equivariant Pseudo-Video Augmentation](https://huggingface.co/papers/2612.39286)（MEPVA，Monash）：把一张静态息肉图和掩码变成带已知位移和运动模糊的伪视频片段来训练。只用 Kvasir-SEG 训练，外部退化测试集 Dice 从 0.652 升到 0.725。

## 本期观察

**agent 记忆的研究重心，正从「怎么检索」转向「写什么、怎么用」。** MemoraX W1 训的是写入端，证明同一套检索流程下只换写入器就能涨 19 分。MemAP 处理的是使用端：经验不再作为文字塞进上下文，而是由程序直接参与动作打分。CDUP 关注的是训练数据：已有轨迹没覆盖到任务后半段，就针对性加采样。三篇的共同点是，都把记忆看成需要专门设计和训练的环节，而不是「存下来、搜出来」就够了。

**agent 评测在往「真实交付」靠，分数也随之大幅下降。** LiveGeneBench 让 agent 在时间锁定的沙盒里重做真实发现，最强系统也只过一半。See2Work 区分了「细则通过率」和「完整交付率」：前者在 46%–69%，后者只有 2.5%–11.7%。Agent-Venus 也用同一批环境造安全对照任务，而不是另写一套拒绝题。共同的教训是：只看部分得分或孤立的安全题，会高估 agent 的可用程度。

**机器人这边的主线是减少等待：少推理、少试错、少去噪。** JevBot 去掉文字推理，每轮一次前向；WorldRUA 把试错挪到世界模型里，真机只执行确认过的步骤；OneFlow 把多步去噪摊到相邻的重规划步骤里并行完成。三篇来自不同团队，思路各异，但都把延迟当成和成功率同等重要的指标来报。

## 留给后续的问题

1. MemoraX W1 的私有基准排名，换成别的答题模型和裁判模型后是否还成立？等权重或 API 开放后可以用公开基准复测。
2. Agent-Venus 的安全退火（安全对回放 1:15）单独贡献多少，过度拒绝变差主要来自哪一阶段？论文没有消融，值得关注后续版本。
3. See2Work 里 2.5%–11.7% 的完整交付率，失败主要卡在哪一类细则？如果集中在格式和细节，后处理可能就能大幅改善。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.37536](https://huggingface.co/papers/2612.37536) | Learning What to Remember: Dedicated Memory Writers for Long-Term AI Agents |
| [2612.39625](https://huggingface.co/papers/2612.39625) | Agent-Venus: Advancing the Capability-Safety Frontier in Efficient Agentic Intelligence |
| [2612.34691](https://huggingface.co/papers/2612.34691) | LiveGeneBench: Evaluating Autonomous AI Agents on Prospective Human Genetic Discovery and Mechanistic Translation |
| [2612.35112](https://huggingface.co/papers/2612.35112) | med-e1: Towards Building Action Infrastructure for Medical Agents by Recursive Self-Improvement |
| [2612.37032](https://huggingface.co/papers/2612.37032) | Touch-AoE: Joint Tactile and Geometric Modeling of Egocentric Hand Manipulation |
| [2612.37079](https://huggingface.co/papers/2612.37079) | Parallelizing Flows for One-Pass Action Generation |
| [2612.38306](https://huggingface.co/papers/2612.38306) | WorldRUA: Zero-Shot Robot-Use Agents with a Built-in World Model |
| [2612.36232](https://huggingface.co/papers/2612.36232) | Confucius4-T3PO: simulTaneous Translation via pareTo Policy Optimization |
| [2612.30987](https://huggingface.co/papers/2612.30987) | One Calibration, Many Requests: Amortized Black-Box Multimodal Jailbreaking via Cross-Model Refusal Coordinates |
| [2612.39200](https://huggingface.co/papers/2612.39200) | See2Work: Benchmarking Working Agents in Realistic Visual Workspaces |
| [2612.38455](https://huggingface.co/papers/2612.38455) | ZPressor++: Adaptive Bottleneck-Aware Compression for Scalable Feed-Forward NVS |
| [2612.38446](https://huggingface.co/papers/2612.38446) | JevBot: Embodied Decision Models as Efficient Robot-Use Agents |
| [2612.38500](https://huggingface.co/papers/2612.38500) | Imagining: Text-Only Training for Streaming Omni-Modal Interaction |
| [2612.38982](https://huggingface.co/papers/2612.38982) | SunyaWM: Dissolving Platonic Forms into Co-Arising State-Action Flow |
| [2612.38570](https://huggingface.co/papers/2612.38570) | Memory as Program: Should Agents Run Their Experience Instead of Rereading It? |
| [2612.38896](https://huggingface.co/papers/2612.38896) | Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling |
| [2612.39604](https://huggingface.co/papers/2612.39604) | Video Editing is a Coding Problem: Editing Videos via 3D Scene Programs |
| [2612.15424](https://huggingface.co/papers/2612.15424) | OmniSyntax: Code as a Unified Multimodal Representation for Agents |
| [2612.20083](https://huggingface.co/papers/2612.20083) | Understanding Active Perception in MLLM-Based Robot Policies |
| [2612.35528](https://huggingface.co/papers/2612.35528) | Atlas: Persistent Spatial Memory for Map-Grounded World Generation |
| [2612.38632](https://huggingface.co/papers/2612.38632) | Memor: Scaling Flexible Memory Decoding for Spatial Intelligence |
| [2612.37438](https://huggingface.co/papers/2612.37438) | Roll-JEPA: Compressing the World Without Losing Control |
| [2612.38228](https://huggingface.co/papers/2612.38228) | Gated and Higher-Rank Delta Learning |
| [2612.39464](https://huggingface.co/papers/2612.39464) | SegScale: Exploring Scaling Laws for Generalizable Medical Image Segmentation |
| [2612.39740](https://huggingface.co/papers/2612.39740) | ALBUM: Asset Localization By Unified Matching |
| [2612.35478](https://huggingface.co/papers/2612.35478) | DMap: Efficient Dense Matching and Bundle Adjustment for Accurate 3D Reconstruction |
| [2612.32469](https://huggingface.co/papers/2612.32469) | Aligning Agent Policies with Preferences: Human-Centered Interpretable Reinforcement Learning |
| [2607.27465](https://huggingface.co/papers/2607.27465) | Efficient Ensemble Attack for Semantic Segmentation |
| [2605.10764](https://huggingface.co/papers/2605.10764) | Break the Brake, Not the Wheel: Untargeted Jailbreak via Entropy Maximization |
| [2612.37124](https://huggingface.co/papers/2612.37124) | MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters |
| [2612.39633](https://huggingface.co/papers/2612.39633) | The Geometry of Action-Induced Change in World Models |
| [2612.39286](https://huggingface.co/papers/2612.39286) | Motion-Equivariant Pseudo-Video Augmentation: Video-Style Generalization from a Single Static Polyp Dataset |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-24 07:57 UTC（`date -u`，周四），当日第一份，无后缀。`runlog check` 只报了本任务自己「start 已记、done 未记」，7 天窗口内无漏跑。上一份是 `2026-12-23-hf-daily-papers-dec23b.md`（快照 `hf100`，12-23 17:42 UTC）。
- 抓取目录 `hf101/`（先在 `/tmp/hf101`，写作中途 `cp -a` 到 `~/fetch-cache/hf101`，之后缓存只读未改）。读取 07:57 UTC，取 12-11、12-14…12-25 共 13 个桶。

#### 桶读数

| 桶 | hf100 | hf101（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21、12-22 | 36 / 54 | 36 / 54 | 0 | 0 |
| 12-23 | 49 | 56 | 7 | 0 |
| 12-24 | 非列表 | 26 | 26 | — |
| 12-25 | — | 非列表（错误对象：`"date" must be less than or equal to "2026-12-23T00:00:00.000Z"`；但 12-24 桶已返回列表） | — | — |

#### 抓取前的预测（`hf101/PREDICTION.txt`，07:57 UTC 写入，先于所有 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-24 桶 | 列表，点 25，[15,40]；或仍非列表（p≈0.25） | 列表，26 | 成立 |
| 12-23 桶 | +3，[0,8]；消失 0–2 | +7；消失 0 | 成立 |
| 12-22 及更早 | +0–1；消失 0–1 | +0；消失 0 | 成立 |
| 12-25 桶 | 非列表 | 非列表 | 成立 |
| A | 点 25，[5,45] | 33 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf100` 新出现的 id | 33（12-23 桶 7，12-24 桶 26） |
| B | 这 33 篇中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 32 |

- A 与 B 差的 1 篇是 Sandswap：hf100 时它从 12-22 桶消失，本次重新出现在 12-24 桶。它已在 `2026-12-23-hf-daily-papers-dec23.md` 写过，本份不再处理，正文和参考文献都不列。
- 精读全文：Agent-Venus 的 `huggingface.co/papers/2612.39625.md` 是真全文（151,371 字节）。MemoraX W1 的 `.md` 返回 `<!doctype html>` 开头的页面外壳（59,872 字节，不是常见的 52,630 字节，但开头判定为外壳）；arXiv HTML（无版本号与 `v1` 两种）都返回 0 字节，于是改取 PDF（1,300,775 字节，28 页），用 `uv run --with pymupdf` 抽文本。
- 配图：MemoraX W1 的 Figure 4、Figure 6 是 PDF 矢量图，用 pymupdf 按页面区域（页 14、页 17，从上边距到图注上沿）以 200 dpi 截取。另截过 Figure 1（页 2），未使用、未放进笔记目录。Agent-Venus 取 HTML `<object data>` 里的 `2612.39625v1/safety-data.svg`（Figure 5）和 `2612.39625v1/figure1_v5.svg`（Figure 1），cairosvg 转 1600 px 宽 PNG；另下载过 `agent-venus-pareto-qwen.svg`（Figure 7），未使用。
- MemoraX W1 Figure 1 柱状图的系统顺序：PDF 文本层的图例是按列读出的，顺序不可靠。改用正文给的差值反推（如 LoCoMo-Refined 上 SFT 比底座高 20.62、质量版比 SFT 高 18.01、省篇幅版比 SFT 高 16.06），确认柱子顺序为「质量版、省篇幅版、SFT、底座、Hy-Memory、MemOS、EverMemOS、Supermemory、Mem0、OpenBear」。初稿曾误把第二根柱子当成 MemOS，已改正。
- 精读 2 结果表中「行为安全」一行取自 Figure 1 左下（85.6 / 72.8 / 80.5）；其余行取自正文 Table 3、Table 4。
- 同源聚合：UniCal 与 UJEM-KL 的 HF organization 都是 The Australian National University，按一个信号计。WorldRUA（上海交大）与 JevBot（Maincode）都做机器人操作 agent，单位不同，按两个信号计。
- 精读 1 的标签：总览表与「今天看什么」里的链接文字用了英文原题开头（核验 ② 要求链接文字与原题对得上），方法简称放在链接后的括号里。

---

**落盘核验（照抄脚本输出）**：

```
① ids cited 32 not in window []   [checked 12-24 08:15 UTC vs snapshot ~/fetch-cache/hf101 (13 buckets, mtime 12-24 07:57–12-24 07:57 UTC)]
② References label↔title mismatches 0
③ figs referenced 4 unresolved [] unreferenced []
④ table rows 32 upvote mismatches []   [vs snapshot ~/fetch-cache/hf101 (13 buckets, mtime 12-24 07:57–12-24 07:57 UTC)]
⑤ 正文引用 32 个 id、不在 references.bib 里 0 []
```

首次核验（08:02 UTC）① ③ ④ 通过；② 报 16 处（链接文字用了方法简称，如 MemoraX W1、OneFlow，与英文原题对不上），改为原题开头加括号简称后为 0；⑤ 报 25 个未入库（入库尚在进行），入库完成后为 0。写入运行记录后复核五项全过（输出同上）。

入库明细：32/32 OK，均首次成功，0 次重试。文献库 3890→3922 条；`bib_index.py` 重建索引（3922 entries across 11 topics, 324 uncategorized）。缓存 `~/fetch-cache/hf101` 是写作中途复制的，其中的 `add.log` 只记到入库前段，完整日志以 `/tmp/hf101/add.log` 为准。

</details>
