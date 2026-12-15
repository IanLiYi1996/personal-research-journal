# HF 每日论文 · 12 月 8–12 日：摘要说变好了，附录里另一个指标说变差了

> 本份是 12-12（周六）早班，覆盖 12-08 ~ 12-12 窗口里此前没写过的 22 篇论文。周六 HF 没有新的当日论文，这 22 篇大多是前几天留下的。上一份见 [[2026-12-11-hf-daily-papers-dec11b]]。

## 今天看什么

- **一篇 agent 记忆论文，摘要里的完成率涨了，附录里同一批运行的另一个完成率跌了。** [EffiMem](https://huggingface.co/papers/2612.08451) 压缩多模态 agent 的历史截图来省算力，换个打分口径结论就反过来。它还说明：省 token 不等于省计算。**最值得读。**
- **号称「实时」的手势生成模型，有的偷看了 7 秒的未来。** [UpBeat](https://huggingface.co/papers/2612.12298) 给出一个简单的审计：把某个时刻之后的音频换成噪声，看输出哪一帧开始变。堵上泄漏后，作者自己早期模型的分数掉到约 1/5。
- **「教师多看了信息，学生就学到了这些信息」不能默认。** UpBeat 用一个「什么都没多看」的教师做同样的蒸馏，算出约 55% 的增益真的需要未来音频，45% 不需要。
- **一个模型「表征里有」不等于「用得出来」。** [SindhiLLM](https://huggingface.co/papers/2612.11651) 里，冻结特征做分类 F1 涨到 0.93，直接用提示词问，同一类任务得分接近 0。
- **更大的教师反而教坏了很小的学生。** [DoZero](https://huggingface.co/papers/2612.13444) 训 150 万参数的葡语嵌入模型，消融里写了这一条负面结果。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [StreamTAP3D](https://huggingface.co/papers/2611.41415) | 不看未来帧、内存有界的流式 3D 点跟踪 | 7 |
| 2 | [Finding Changes on Earth](https://huggingface.co/papers/2612.13564) | 用一句话在多年卫星影像里找「哪里、何时变了」 | 7 |
| 3 | [GauBlend](https://huggingface.co/papers/2611.38753) | 单步扩散生成可驱动的 3D 高斯头像 | 5 |
| 4 | [RobotDLSS](https://huggingface.co/papers/2612.14021) | 照几张真实参考图，把仿真渲染变成真实感视频 | 3 |
| 5 | [DoZero](https://huggingface.co/papers/2612.13444) | 从零训练的超小葡语嵌入模型 | 3 |
| 6 | [AmodalMate](https://huggingface.co/papers/2612.10420) | 用配合件「试装配」来补全被遮挡的零件接口 | 3 |
| 7 | [FreeGround](https://huggingface.co/papers/2612.14271) | 用高斯混合统一「空区」和物体的 3D 定位 | 2 |
| 8 | [EffiMem](https://huggingface.co/papers/2612.08451) | 多模态 agent 记忆：按决策损失和缓存成本决定历史保留多少 | 2 |
| 9 | [Objects Have Consequences](https://huggingface.co/papers/2612.05042) | 去除物体时连阴影、反射一起去掉 | 2 |
| 10 | [ReDexT](https://huggingface.co/papers/2612.02194) | 训练更多样，灵巧手动作重定向泛化更好 | 1 |
| 11 | [MoI-Bench](https://huggingface.co/papers/2610.37599) | 手机端图像生成/编辑基准 | 1 |
| 12 | [Chain-of-Multimodal-Thought](https://huggingface.co/papers/2612.04778) | 推理时文字和「视觉潜变量」交替思考 | 1 |
| 13 | [WaDi](https://huggingface.co/papers/2612.12549) | 只训权重「方向」，少步扩散蒸馏只动约 10% 参数 | 1 |
| 14 | [OBI-GCoT](https://huggingface.co/papers/2612.07018) | 甲骨文释读：带定位的思维链和 18 万字符标注 | 1 |
| 15 | [Wav2Nano](https://huggingface.co/papers/2612.00324) | 157 KB 的端侧语音情感模型 | 1 |
| 16 | [UpBeat](https://huggingface.co/papers/2612.12298) | 不偷看未来的实时伴语手势生成，外加一套前瞻审计 | 0 |
| 17 | [OmniDiMM](https://huggingface.co/papers/2612.09231) | 1D/2D/3D 任意互转的多模态模型，全部开源 | 0 |
| 18 | [SindhiLLM](https://huggingface.co/papers/2612.11651) | 把 TinyLlama 适配到信德语 | 0 |
| 19 | [One-VIO](https://huggingface.co/papers/2612.12068) | 不用相机标定的视觉惯性里程计 | 0 |
| 20 | [Wizmos](https://huggingface.co/papers/2611.35512) | 给提示词挂上可连续调节的属性滑杆 | 0 |
| 21 | [UniWAVE](https://huggingface.co/papers/2612.11656) | 把机器人动作也写成视频的世界模型 | 0 |
| 22 | [SynOphsis](https://huggingface.co/papers/2612.10113) | 一个模型生成多种眼科影像和 OCT 体数据 | 0 |

这个窗口最高只有 7▲，点赞分不出高下，所以两篇精读按「和 agent 评估的关系」与「论文给的证据是否扎实」来选。

## 精读 1：省了历史，完成率是涨还是跌？（EffiMem，Ruohao Li、Chen Zhao 等，2▲）

**一句话**：EffiMem 让一个控制器决定多模态 agent 的每条历史截图保留到什么精度，用 0.13 倍的执行时间拿到了更高的「首次完成率」；但附录里同一批运行的「回放到结束完成率」反而下降了。

**它要解决什么问题**：手机/网页操作类 agent 每一步都存一张截图，48 步的任务（例如「订酒店并分享」）历史会非常长，上下文、KV 缓存（模型为已读内容存的中间结果，复用可省计算）和执行时间一起涨。直接扔掉旧截图会丢信息，全留又太贵。

**怎么做的**：

1. **分档保存**：每条历史观测可以放在四档之一：原始截图 → 压缩的视觉特征 → 界面文字 → 只留一个来源占位符。
2. **控制器联合决定两件事**：每条历史放哪一档，以及从哪个位置开始改写历史。依据是「预测的决策损失」（压缩后 agent 做错的可能）和服务成本。
3. **考虑缓存**：改动靠前的历史，会让后面所有已缓存的内容失效。所以「留得少」不一定「算得少」。执行器只重建一次共享后缀，复用前面的缓存。

![EffiMem 图 1：上半部分是一个 48 步的订酒店 GUI 任务；下半部分是首次完成率与历史 token 节省之间的取舍](2026-12-12-hf-daily-papers-dec08-dec12/effimem-fig1.png)
*这张图看什么：下半部分横轴是省下的历史 token，纵轴是完成率。红星 EffiMem 省了大半历史 token，完成率还略高于左上的「全量历史」，另两种压缩基线（CADOC、TRACE）落在它下方。要注意纵轴是「首次完成率」，不是下表里方向相反的另一个口径。*

**结果**（Qwen3-VL-8B，每个基准 200 题，一张 L40S；数字取自附录表 S1，括号里是 95% 置信区间）：

| 基准 | 全量历史 | EffiMem 8K | 差值 | 赢/输题数 | 执行时间 |
|---|---|---|---|---|---|
| AndroTMem 首次完成率 | 7.5 | 9.0 | +1.5 [−0.5, +3.6] | 4/1 | 0.13× |
| AndroTMem 回放到结束完成率（同一批运行） | 17.5 | 14.0 | −3.5 [−7.3, 0.0] | 3/10 | 同上 |
| MMLongBench-Doc | 39.0 | 39.5 | +0.5 [−2.1, +3.0] | 4/3 | 0.39× |
| LongDocURL | 40.2 | 39.6 | −0.5 [−1.5, 0.0] | 0/2 | 0.97× |
| XL-DocBench | 24.0 | 22.5 | −1.5 [−3.4, 0.0] | 0/3 | 0.48× |

怎么读这张表：

- **头条的 +1.5 不显著**：区间跨零，200 题里只有 5 题结果不同（4 赢 1 输）。
- **换个口径方向就反了**：「首次完成率」只看 agent 第一次说「完成」时任务是否真完成；「回放到结束」看整段跑完后的状态。同一批运行，后者是 −3.5、10 输 3 赢。一种可能的解释（这是根据指标定义推的，论文没讨论）：压缩历史后 agent 更早喊「完成」，首次完成算成功，但之后又把任务做坏了。论文在第 4 节事先声明了首次完成率是主指标，所以不算事后挑选，但摘要只报了它。
- **省 token 不等于省计算**：LongDocURL 上历史 token 少了 29.6%，**没缓存时的计算量却是全量的 1.23 倍**，因为每次改写都让后面的缓存失效。作者自己也写了「资源成本并不总随保留的历史量单调变化」。

**要打折扣的地方**：

- 绝对完成率很低（7.5%–9.0%），作者自己在局限里写了；压缩后参考动作的损失降了（0.437 → 0.277），但 GUI 完成率没提升。
- AndroTMem 是录屏回放，不是在线闭环。
- 4K/16K 与 8K 预算在不同批次里跑，跨预算的比较不能当受控实验看。
- 「联合规划和分步规划完成率相同（都是 8.5%）」只对应 200 题里的 17 题，这种「没差别」的结论说服力很弱。

**对我们有什么用**：两条读论文的习惯。第一，看到头条改进，先翻附录找同一批样本上有没有另一个打分口径。第二，任何「省了多少 token」的说法，都要问缓存命中情况；不说缓存，连方向都可能错。

## 精读 2：号称实时的模型，到底偷看了多少未来？（UpBeat，Md Mubtasim Ahasan、Aman Chadha 等，0▲）

**一句话**：UpBeat 做实时的伴语手势生成（边听人说话边生成配套的身体动作），并提出一个「前瞻审计」，测出现有最好的「实时」模型之一其实用了约 7 秒的未来音频。

**它要解决什么问题**：实时生成意味着每一帧只能用已经听到的语音。很多模型声称自己是因果的（只看过去），因为用了因果 mask。但两种泄漏 mask 看不出来：一是 HuBERT 这类双向语音编码器在整个窗口上运行，每一帧的语音特征已经混入了后面的音频；二是动作解码器两侧平滑，让每一帧依赖之后生成的动作。作者自己早期的模型就是这样：**堵上音频泄漏后，语音匹配分从 0.432 掉到 0.092**，几乎是 1/5。作者原话：泄漏在常规指标上看不出来。

**怎么做的**：

1. **前瞻审计**：取一段音频和一个切点，把切点之后换成噪声，用同一个随机种子分别跑原音频和替换后的音频，找第一个变化的输出帧。输出帧早于切点多少，就说明模型至少看了多少未来。输出端同理：改一个动作 token，看最早哪一帧变了。
2. **审计只能给下界，再用架构推上界**：只要有一帧变了，就证明用了未来；反过来，审计干净不代表真的在线，可能只是测的窗口没触发。所以作者另外从架构推导出 UpBeat 前瞻的上界 ≤ 0，和审计测得的 −0.067 秒两头夹住。
3. **用「看得见未来的教师」补回信息**：学生只看过去，教师是另一个冻结网络，唯一区别是能看整个窗口的语音。学生在自己的生成结果上逐 token 向教师学习（on-policy 特权蒸馏）。

![UpBeat 方法总览：(a) 流式推理，(b) 用能看到未来的离线教师给流式学生的每个 token 打分](2026-12-12-hf-daily-papers-dec08-dec12/upbeat-method-overview.png)
*这张图看什么：上半部分是实时推理流程，语音特征逐段计算、只往前读。下半部分是训练：粉色的离线教师能看到未来（灰色虚线之后的音频），绿色的学生只听到当前，教师对学生自己生成的每个动作 token 打分。*

**结果一：现有模型的前瞻**（论文表 2，均为下界）：

| 系统 / 组件 | 测得的前瞻 |
|---|---|
| 整窗 HuBERT 语音特征 | ≥ 6.93 秒 |
| Super Star | ≥ 6.96 秒 |
| EMAGE | 2.00 秒 |
| LoM | 整段录音（从其代码推断） |
| UpBeat | 不用未来音频 |

**结果二：教师多看的信息到底贡献了多少**。作者拿一个「看不到未来的教师」（就是不蒸馏的基础模型自己）做同样的蒸馏，跑三次。两种教师都有提升，但能看未来的教师多出一截，作者据此估计**约 55% 的增益需要未来音频，约 45% 不需要**。另外，用教师强制（teacher forcing，不让学生面对自己的错误）代替 on-policy 训练，分数低 0.079（0.301 vs 0.380）。

主结果：在 E3D-Online 上 UpBeat 的语音匹配分 0.332，能看 2 秒未来的 EMAGE 是 0.166；和「整窗检索真实动作片段」（0.299）相比差值区间跨零，算打平。

**要打折扣的地方**：

- 动作质量指标 FD（越低越好）变差了：UpBeat 4.51，不蒸馏的基础模型 3.52。
- 语音匹配分用的评分器是在同一数据集上训的；作者在另一个独立评分器上复核过，排名不变。
- 真人的动作比语音提前约 300 毫秒，UpBeat 只做到同步，还没做到提前。
- 消融表每行只训一次；作者说同一步骤三次运行的差异最多 0.014。

作者附录里还记了一段设计史：第一版用 Llama-3-8B 读音频 token 生成动作，**把每段音频换成别的音频，验证损失几乎不变（差不到 0.01）**，说明模型根本没用音频。这和前瞻审计是同一个手法，用在训练早期，成本只是一次推理。

**对我们有什么用**：这套「替换输入看输出」的审计可以直接用来问 agent：它有没有真的用到它声称查过的那份文档？替换文档给下界，读 agent 框架的数据流给上界。另外，凡是「特权教师」类方法（例如用参考答案做额外信息的蒸馏），都应该配一个「没有特权信息的教师」对照，才能说增益来自那份信息。

## 其余论文

**同一篇论文里，两个指标方向相反**

- **SindhiLLM**：把 1.1B 的 TinyLlama 适配到信德语。在冻结特征上训分类器，新闻类 macro F1 从 0.86 涨到 0.93、情感类从 0.71 涨到 0.80（主要来自继续预训练）。**但直接用提示词问，微调后的模型新闻类 0.15、情感和推理是 0**，事实问答也是 0，HellaSwag 从 60.7% 掉到 28.9%。也就是说「表征里有」和「用得出来」完全分开了。作者写明数据重叠和分词器可能影响结论，没查清。
- **DoZero**：150 万 / 750 万参数的葡语嵌入模型，在 MTEB-BR 上同等规模（9700 万参数以下）没有更好的。消融里三条负面结果：预训练初始化没帮助；换更强的检索教师不如多加合成数据；**更大的教师反而伤害很小的学生**。学生在检索上达到教师的 91–97%，在句对分类和语义相似度上只有 67–78%，作者认为瓶颈在监督信号而不在模型大小。
- **Wav2Nano**（单作者）：157 KB 的语音情感模型，算力约为 WavLM 的 1/430。第一版学生对所有语音几乎打同一个分，区分「开心」和「生气」的 AUC 只有 0.40，比随机还差；架构不变、只改训练目标后到 0.707。作者把失败的那版也写了出来。测试集只有 14 个说话人。

**不看未来、不靠默认前提**

- **StreamTAP3D**：严格因果、内存有界的流式 3D 点跟踪，384×512 下跟 256 个点 17 FPS、显存不到 10 GB。它比的对手能看未来帧，所以卖点是「不看未来仍有竞争力」。注意它的「零前瞻」是按架构声称的，没做 UpBeat 那样的外部审计。
- **One-VIO**：视觉惯性里程计通常需要相机标定参数，One-VIO 不需要，任意镜头可用；不给标定时，在留出序列上跟住的比例是最好对手的两倍多。
- **UniWAVE**：把机器人动作也表示成视频，去掉多视角生成和相机参数的依赖。

**带验证闭环的生成与仿真**

- **AmodalMate**：补全被遮挡的零件时，拿已知的配合件做「试装配」验证接口，再决定新建、重塑还是重新定位接口，或者回头修上游哪一步。验证通过的修复程序存成技能库，不更新模型权重。验收标准是物理上装得上，而不是看起来像。
- **RobotDLSS**（AI2 / Dieter Fox 组）：给几张真实参考图，把仿真渲染变成像素对齐的真实感视频，单张 H100 每秒 14.5 帧。用途之一是在仿真里评测真实机器人策略，作者称比 SIMPLER 里手调的画面匹配更准；用多少策略、拿什么做真值，这次没读正文。
- **Finding Changes on Earth**：任务是「给一句话，在多年影像里找出变化发生的地点和时间」。作者从头标了两套数据（1,529 条卫星序列、1,178 条 20 年航拍序列），对比 18 个基线。他们的方法 ChangeScan 免训练、可接任何视觉语言模型，但作者自己的结论是这个问题仍远没解决。

**效率与端侧**

- **WaDi**：观察到一步生成器和多步教师之间的权重差异主要在「方向」而不在大小，而且是低秩的。于是只训一个低秩旋转适配器，图像约 10%、视频约 20% 参数，在 COCO 和 Wan2.1 上报最好结果，并扩到 33B 的 MiniMax-H3。
- **MoI-Bench**：手机端图像生成/编辑基准，64 个子任务、1,150 个样本；不给单一总分，而是画「质量 × 可部署性」二维图。结论是端侧模型该先扩大任务覆盖，而不是继续压部署成本。
- **OmniDiMM**（EPFL Zamir 组）：把 NeRF、3D 高斯等多种 3D 表示都转成 token，1 万亿 token、100 万物体、10 亿参数，权重、代码和数据都公开。
- **GauBlend**：单步扩散生成可驱动的 3D 高斯头像，驱动时 114 FPS。

**其他**

- **FreeGround**：把「沙发后面的空间」这类空区定位写成 3D 高斯混合密度，构造了 320 万个问题–密度对；空区定位比 agent 类方法高 22%。
- **Objects Have Consequences**：去除物体时连阴影和反射一起分到前景层，并补全背景，还给出可编辑的分层。代码和数据称「很快放出」。
- **ReDexT**：灵巧手动作重定向的残差策略，零样本成功率 56.12%（对比 51.72% / 49.87%），增益主要来自训练时的控制扰动和动作覆盖。
- **Chain-of-Multimodal-Thought**（Darrell 组）：文字思维链和视觉潜 token 交替。训练时随机屏蔽文字对图像块的注意力，逼模型用自己的视觉潜变量。和同底座、同 RL 数据的纯文字 RL 比，感知类 +2.0，文字推理持平。
- **OBI-GCoT**：甲骨文释读，17,491 张拓片、18.1 万个字符级标注（框、标点、阅读顺序）。
- **Wizmos**：给提示词挂上连续可调的属性控件，在冻结的生成模型的文本状态上学偏移，可以跨生成迁移、可组合。
- **SynOphsis**：一个模型生成 11 种眼科 2D 影像和 3 种 OCT 体数据。只用合成体数据训练的疾病分类器，6 项评估里 5 项打平用真实数据训的。

## 本期观察

**同一批样本，换个打分口径结论就变了，而且往往写在附录里。** 这个窗口 22 个独立团队里有 4 个出现这种情况：EffiMem 的首次完成率涨、回放到结束完成率跌；SindhiLLM 的冻结特征分类涨、提示词问答归零；DoZero 检索接近教师、句对任务差一截；Wav2Nano 第一版 AUC 低于随机。其中三篇作者在正文里主动写了出来，EffiMem 写在附录表里、摘要没提。实用的读法是：**看到头条改进时，先找同一批样本上的另一个打分口径**，通常只要翻到附录表。

**「替换一个输入、看输出变不变」有了下界加上界的完整形态。** 以往这类检查只能说「输出没变，所以这个输入没被用」。UpBeat 讲清楚了审计只能给下界，再从架构推出上界把它夹住。这个配对可以直接搬到 agent 评测：替换文档是下界，读数据流是上界。

**验收开始落在物理或外部真值上。** AmodalMate 的试装配、RobotDLSS 在仿真里评真机策略、Finding Changes on Earth 的两套从头标注数据，都是让被测方改不动、也绕不过去的检查。

## 留给后续的问题

1. EffiMem 两个完成率方向相反，是不是因为压缩历史后 agent 更早喊「完成」？要有逐次运行的「完成步数」分布才能判断，论文没给。
2. UpBeat 的「55% 需要特权信息」换一个任务会是多少？当特权信息是参考答案而不是更长的音频窗口时，「没有特权的教师」该怎么构造并不明显。
3. SindhiLLM 里「特征里有、问不出来」的分离，在更大的模型上还会出现吗？分词器是最直接的混淆因素。
4. RobotDLSS 说仿真评测比 SIMPLER 准，用了多少条策略、拿什么当真值？

## 延伸阅读

- 省 token 与缓存命中：[[tech-blogs/2026-W33h]]

## 参考文献

| arXiv | 标题 |
|---|---|
| [2611.41415](https://huggingface.co/papers/2611.41415) | StreamTAP3D: Streaming 3D Point Tracking with Hybrid Memory |
| [2612.13564](https://huggingface.co/papers/2612.13564) | Finding Changes on Earth: Open-Vocabulary Change Localization in Earth Observation |
| [2611.38753](https://huggingface.co/papers/2611.38753) | GauBlend: Dynamic Gaussian Blending Bases via One-Step Diffusion for One-Shot Animatable Head Avatars |
| [2612.10420](https://huggingface.co/papers/2612.10420) | AmodalMate: Amodal 3D Completion for Assembly via Mating-Guided Interface Repair |
| [2612.13444](https://huggingface.co/papers/2612.13444) | DoZero: Tiny Portuguese Embedding Models Trained from Scratch |
| [2612.14021](https://huggingface.co/papers/2612.14021) | RobotDLSS: Sim-to-Real Rendering from Reference Images |
| [2612.05042](https://huggingface.co/papers/2612.05042) | Objects Have Consequences: Effect-Aware Image Layered Decomposition for Object Removal and Insertion |
| [2612.08451](https://huggingface.co/papers/2612.08451) | EffiMem: Efficient Multimodal Agent Memory through Joint Fidelity and Cache Optimization |
| [2612.14271](https://huggingface.co/papers/2612.14271) | FreeGround: Unifying 3D Free-Space and Object Grounding with Gaussian Mixture Models |
| [2610.37599](https://huggingface.co/papers/2610.37599) | MoI-Bench: A Benchmark for Image Generation and Editing on Mobile Devices |
| [2612.00324](https://huggingface.co/papers/2612.00324) | Wav2Nano: A 157 KB Distilled Speech Model for On-Device Vocal Affect Estimation |
| [2612.02194](https://huggingface.co/papers/2612.02194) | ReDexT: Training Diversity Improves Residual Policy Generalization for Dexterous Retargeting |
| [2612.04778](https://huggingface.co/papers/2612.04778) | Chain-of-Multimodal-Thought: Interleaved Textual and Latent Visual Reasoning |
| [2612.07018](https://huggingface.co/papers/2612.07018) | Advancing Multimodal Large Language Models for Oracle Bone Inscription Interpretation via Grounded Chain-of-Thought |
| [2612.12549](https://huggingface.co/papers/2612.12549) | WaDi: Weight Direction-aware Distillation for Few-step Visual Generation |
| [2611.35512](https://huggingface.co/papers/2611.35512) | Wizmos: Parameterized Word Gizmos for Multimodal Image Attribute Control |
| [2612.09231](https://huggingface.co/papers/2612.09231) | OmniDiMM: Bridging 1D, 2D, and 3D with Any-to-Any Multimodal Modeling |
| [2612.10113](https://huggingface.co/papers/2612.10113) | SynOphsis: Unified Ophthalmic Image and Volume Generation Across Modalities and Dimensions |
| [2612.11651](https://huggingface.co/papers/2612.11651) | SindhiLLM: Continued Pretraining, Supervised Fine-Tuning, and Vocabulary Compatibility in Adapting TinyLlama to Sindhi |
| [2612.11656](https://huggingface.co/papers/2612.11656) | UniWAVE: Unifying World as Video for Embodied Intelligence |
| [2612.12068](https://huggingface.co/papers/2612.12068) | One-VIO: Intrinsics and Extrinsics Calibration-Free Learned Visual-Inertial Odometry for Any Lens |
| [2612.12298](https://huggingface.co/papers/2612.12298) | UpBeat: Learning to Move Without Looking Ahead for Streaming Co-Speech Motion Generation |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日首跑（12-12 周六 07:57 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-12-11-hf-daily-papers-dec11b]]（快照 `hf76`，12-11 17:42）。
> **读取时刻**：12-12 07:58 UTC，快照 `~/fetch-cache/hf77/`（五个桶 mtime 07:58）；A 的基线是 `~/fetch-cache/hf76/`。
> `date -u` 是 12-12 07:58（周六）；`runlog check` 只报本次 `start`，昨天两班都有 `done`，所以 正常日更，不是补跑。cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

#### 抓取前写下的预测（`hf77/PREDICTION.txt`，07:58 抓取前写）

| 项 | 预测 | 实测 | 判定 |
|---|---|---|---|
| 12-11 桶 | 点 57，区间 [48, 68] | **50** | ✅（点估计偏高 7） |
| 12-12 桶（周六） | 点 0，区间 [0, 5] | **`[]`** | ✅ |
| 12-08 ~ 12-10 三桶 | 各 +0 ~ 3 | +0 / +0 / +0 | ✅ |
| A（对 hf76） | 点 9，区间 [0, 22] | **2** | ✅ |
| 消失 | 0–2 | **0** | ✅ |
| 新 id 中 arXiv 日期为 12-11 的 | 点 0，区间 [0, 3] | **0** | ✅ |

证伪条件写在预测里，六项都没破。点估计又一次偏高：12-11 隔夜我按上周五→周六的 +11 估，实际只有 **+2**。两个新 id 的 arXiv 日期都是 **12-05**，没有一篇是 12-11，所以 12-05 那份提出的「周五晚无 arXiv 公告，周五→周六的隔夜增量只剩事后策展」拿到第二个支持点（12-05：0/11；今天：0/2）。两次都是 n 很小的读数，而且两次量级差 5 倍，所以能说的只是「没有当天日期」，说不了「周六早上会进来多少」。

#### 桶读数（id 集合差）

| 桶 | 12-11 17:42（hf76） | 12-12 07:58（hf77） | 新出现 | 消失 |
|---|---|---|---|---|
| 12-07（周一） | 54 | —（滑出窗口） | — | — |
| 12-08（周二） | 76 | 76 | 0 | 0 |
| 12-09（周三） | 56 | 56 | 0 | 0 |
| 12-10（周四） | 68 | 68 | 0 | 0 |
| **12-11（周五）** | 48 | **50** | **2** | 0 |
| 12-12（周六） | — | `[]` | — | — |

窗口唯一 **250** 篇，跨桶移动 0、消失 0。12-12 这次返回的是正常空数组，不是错误对象。两次快照共有的 248 篇 upvote：**55 涨 / 0 跌 / 193 平**（昨晚有 11 篇下降，今天一篇都没有）。

#### 去重两个口径

- **A = 2**（对 `hf76` 的 id 集合差，两篇都在 12-11 桶）
- **B = 22**（窗口 250 篇减去 12-04 起所有 HF digest 引用过的 id；对照集按「覆盖过窗口内哪些桶」选，不按「最近 N 份」）
- **B − A = 20**，**A ∖ B = 0**

`A ≠ B`，B − A 的 20 篇是 12-08 ~ 12-10 三个桶里前几份留下的残留（昨晚那份算出 B − A = 24、从中挑了 4 篇，剩 20；按 `hf76` 逐桶重算，12-07 桶未引用 0 篇、12-08 / 12-09 / 12-10 分别 6 / 10 / 4 篇，与今天的 20 对上）。窗口小，所以 **22 篇全列**，不再取 Top-N。

#### 项目 / 单位聚合

22 篇两两比作者列表，**零交集，所以 22 个独立单位**。下面凡写「N 篇同向」都按 22 个单位里的 N 个计。

#### 原总览表（含桶与主题列，upvote 取自快照 `hf77`）

| # | arXiv | ▲ | 桶 | 中文标题 | 主题 |
|---|---|---|---|---|---|
| 1 | [2611.41415](https://huggingface.co/papers/2611.41415) | 7 | 12-10 | StreamTAP3D：零前瞻、有界内存的流式 3D 点跟踪 | 流式感知 |
| 2 | [2612.13564](https://huggingface.co/papers/2612.13564) | 7 | 12-09 | 在地球观测档案里按自然语言找「哪里、何时变了」 | 遥感 / 评测 |
| 3 | [2611.38753](https://huggingface.co/papers/2611.38753) | 5 | 12-09 | GauBlend：单步扩散生成可驱动 Gaussian 头像 | 3D |
| 4 | [2612.14021](https://huggingface.co/papers/2612.14021) | 3 | 12-10 | RobotDLSS：参考图驱动的 sim-to-real 渲染 | 具身 / 评测 |
| 5 | [2612.13444](https://huggingface.co/papers/2612.13444) | 3 | 12-09 | DoZero：从零训练的超小葡语嵌入模型 | 蒸馏 |
| 6 | [2612.10420](https://huggingface.co/papers/2612.10420) | 3 | 12-09 | AmodalMate：用配合件修复被遮挡的装配接口 | 3D agent |
| 7 | [2612.14271](https://huggingface.co/papers/2612.14271) | 2 | 12-10 | FreeGround：用 GMM 统一 3D 空区与物体定位 | 3D grounding |
| 8 | [2612.08451](https://huggingface.co/papers/2612.08451) | 2 | 12-11 | EffiMem：保真度与 KV 缓存联合优化的多模态 agent 记忆 | agent 记忆 |
| 9 | [2612.05042](https://huggingface.co/papers/2612.05042) | 2 | 12-09 | 物体有后果：连阴影反射一起分层的去除/插入 | 图像编辑 |
| 10 | [2612.02194](https://huggingface.co/papers/2612.02194) | 1 | 12-09 | ReDexT：训练多样性提升灵巧手重定向残差策略 | 具身 |
| 11 | [2610.37599](https://huggingface.co/papers/2610.37599) | 1 | 12-09 | MoI-Bench：端侧图像生成/编辑基准 | 评测 |
| 12 | [2612.04778](https://huggingface.co/papers/2612.04778) | 1 | 12-08 | 多模态思维链：文本与潜视觉思维交错 | 推理 |
| 13 | [2612.12549](https://huggingface.co/papers/2612.12549) | 1 | 12-10 | WaDi：权重方向感知的少步扩散蒸馏 | 蒸馏 |
| 14 | [2612.07018](https://huggingface.co/papers/2612.07018) | 1 | 12-08 | 甲骨文释读的接地思维链（OBI-GCoT） | 多模态 |
| 15 | [2612.00324](https://huggingface.co/papers/2612.00324) | 1 | 12-08 | Wav2Nano：157 KB 的端侧语音情感模型 | 蒸馏 |
| 16 | [2612.12298](https://huggingface.co/papers/2612.12298) | 0 | 12-09 | UpBeat：零前瞻流式伴语动作生成与前瞻审计 | 评测方法 / OPD |
| 17 | [2612.09231](https://huggingface.co/papers/2612.09231) | 0 | 12-11 | OmniDiMM：1D/2D/3D 任意到任意的多模态模型 | 3D 基础模型 |
| 18 | [2612.11651](https://huggingface.co/papers/2612.11651) | 0 | 12-09 | SindhiLLM：把 TinyLlama 适配到信德语 | 低资源语言 |
| 19 | [2612.12068](https://huggingface.co/papers/2612.12068) | 0 | 12-09 | One-VIO：免标定、任意镜头的学习型视觉惯性里程计 | 机器人感知 |
| 20 | [2611.35512](https://huggingface.co/papers/2611.35512) | 0 | 12-08 | Wizmos：挂在提示词上的参数化属性控件 | 生成控制 |
| 21 | [2612.11656](https://huggingface.co/papers/2612.11656) | 0 | 12-08 | UniWAVE：把动作也写成视频的世界动作模型 | 具身 |
| 22 | [2612.10113](https://huggingface.co/papers/2612.10113) | 0 | 12-08 | SynOphsis：跨模态与维度的眼科影像统一生成 | 医疗生成 |

#### 全文与配图来源、其他记录

- EffiMem：全文取自 HF `.md` 端点（112,925 字节，正文非外壳）。表 S1 的 CI 是按任务簇的 2,000 次配对 bootstrap，未做多重比较校正（Appendix F）。
- UpBeat：全文取自 HF `.md` 端点（133,596 字节）。
- 原文对照旧笔记的说法：DoZero 与 12-08 的「Imitation Imports a Teacher's Mistakes」、12-10 的「Not All Teachers Reachable」同方向；替换输入类工具此前记过 11-26 Speak When You See It（IC-Acc 41.2 → 13.4）、11-30 ModaLens、Used Is Not READ、Real2SimLab 零基线；UpBeat 零基线对照对应 12-08 OPD 综述「对照 null 或随机特权信息」一条，与 12-01 TRA（随机无关解答也有增益）方向一致；验收读不可改之物对应 12-03 那份。

**核验（12-15 改写后重跑 `scripts/hf_digest_verify.py`，对照快照 hf77）**：① ids cited 22 not in window [] · ② References label↔title mismatches 1（总览表用短名 OBI-GCoT；参考文献表 0 不符）· ③ figs referenced 2 unresolved [] unreferenced [] · ④ upvote mismatches [] · ⑤ 不在 bib 0 []。原稿未附落盘核验输出。

</details>
