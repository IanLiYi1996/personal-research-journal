# HF 每日论文 · 11 月 25–29 日补漏：评测要能在 agent 不在场时重跑出来

> 本份是 11-29（周日）早上的一份。周末 Hugging Face Daily Papers 没有新论文，所以从 11-25 ~ 11-27 三天里此前没写过的 38 篇中挑了 16 篇，按与 agent、评测、多模态 LLM 的相关度挑。上一份见 [[2026-11-28-hf-daily-papers-nov28b]]。

## 今天看什么

- **评测 agent 交付的程序，要在 agent 离场后重新跑一遍再打分。** [Real2SimLab](https://huggingface.co/papers/2611.34849) 是一个「从真实视频写物理仿真程序」的统一评测平台：交付物冻结、离线重跑，再用各基准自己的官方打分器打分。它还意外查出两个公开基准共用了同一批 27 个测试视频。**最值得读。**
- **让模型自我改进，但不让它给自己出标签。** [VenusOCR2.0](https://huggingface.co/papers/2611.32617) 是腾讯的 1B 文档解析模型：模型只负责暴露自己哪里弱，标签由 4–7 个外部专家模型的共识给，留出集决定改进留不留。公式识别拿到最好成绩，但总分不是第一。
- **给了 3D 地图，模型其实没用上。** [Clinical3D-Bench](https://huggingface.co/papers/2611.32094)：把输入的地图换成另一段视频的地图，准确率几乎不变；答案先验就能拿 40.8%。
- **LLM 机械臂 agent 只写关键位姿，便宜 12 倍。** [SOLVE](https://huggingface.co/papers/2611.34750) 每次只写少数几个关键姿态，中间交给运动规划器，每个 episode 平均 1.7 美元，真机 88% 成功。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Real2SimLab](https://huggingface.co/papers/2611.34849) | 「视频→仿真程序」的统一评测平台，交付物冻结后重跑打分 | 19 |
| 2 | [VenusOCR2.0](https://huggingface.co/papers/2611.32617) | 1B 文档解析模型 + 边界清楚的自我改进数据引擎 | 10 |
| 3 | [AIRIS](https://huggingface.co/papers/2611.34347) | 第一人称流式视频里的社交智能基准，惩罚过早下结论 | 17 |
| 4 | [PhyCoVE](https://huggingface.co/papers/2611.29184) | 物理反事实视频编辑基准，最好的模型只复现约 1/7 的物理变化 | 15 |
| 5 | [On-Policy Codec Distillation](https://huggingface.co/papers/2611.31184) | 用视频编码器判断哪些条件 token 冗余，剪掉 66% | 13 |
| 6 | [LoopDVR](https://huggingface.co/papers/2611.32067) | 把预训练 ViT 改造成循环网络，参数少 28% | 11 |
| 7 | [LoopedWAM](https://huggingface.co/papers/2611.25595) | 循环世界动作模型，一个 checkpoint 覆盖多种推理深度 | 7 |
| 8 | [Loupe](https://huggingface.co/papers/2611.31895) | 知识密集视频生成 agent，用评分细则给中间步骤打分 | 9 |
| 9 | [AdProducer](https://huggingface.co/papers/2611.31466) | 自己查产品、写分镜的广告视频 agent | 5 |
| 10 | [Clinical3D-Bench](https://huggingface.co/papers/2611.32094) | 医院场景下多模态 LLM 的空间推理 | 4 |
| 11 | [Seeing Is Locating](https://huggingface.co/papers/2611.30564) | 决策模型的空间感知与地理偏差 | 1 |
| 12 | [Beyond Code and Pixels](https://huggingface.co/papers/2611.28010) | 多 agent 生成既好看又可编辑的 PPTX | 10 |
| 13 | [Factorized Context Attention](https://huggingface.co/papers/2611.32423) | 把「分片反复提问」做成原生块稀疏注意力，免训练 | 2 |
| 14 | [SOLVE](https://huggingface.co/papers/2611.34750) | LLM agent 写稀疏关键位姿控制机械臂 | 2 |
| 15 | [Point Dynamics as Proxy](https://huggingface.co/papers/2611.25946) | 机器人世界模型：先用 3D 点模拟动力学，再渲染视频 | 0 |
| 16 | [High-Fidelity Image Matting](https://huggingface.co/papers/2611.34929) | 像素空间 DiT 做抠图 | 21 |

## 精读 1：怎么公平地评测「从视频写仿真程序」的 agent？（Real2SimLab，北大通用人工智能国重 / 港大 / Ngoro Robotics，19▲）

**一句话**：Real2SimLab 让所有方法都交一个可运行程序，平台把程序冻结后离线重跑，再交给各基准的官方打分器，把「N 个方法 × M 个基准」的适配工作降到「N + M」，同时堵住会话里手工补救、数据污染等漏洞。

**它要解决什么问题**：coding agent 已经能看一段视频（比如往杯子里倒饮料），在模拟器里搭出杯子和液体、复现倾倒过程。这个方向已有六个基准，但每个的输入、交付物、打分方式都不同：Physics-IQ 给前 3 秒视频、对后 5 秒帧打分；Video2World 要一个含重建场景和机器人动作的仿真包；4DCodeBench 要一个构建 4D 世界的脚本；PhysCodeGym 要一个 Blender 场景。N 个方法要在 M 个基准上比，就得写 N×M 个适配器。

**怎么做的**：

![图 2：左边每一对「方法–基准」各需一个适配器；右边每个方法、每个基准只接一次平台](2026-11-29-hf-daily-papers-nov25-29/real2simlab-integrations.png)
*这张图看什么：右边中间的流水线是「构建 → 冻结 → 重跑 → 打分 → 报告」。`visible/` 目录给方法看，`hidden/` 只给打分器，方法碰不到隐藏数据。*

| 设计 | 做法 | 防的是什么 |
|---|---|---|
| 程序即接口 | 方法交可运行程序；基准保留官方打分器（6 个里 5 个直接用固定版本的官方代码） | 适配器数量 N×M |
| 冻结 + 重跑 | 交付物复制并打指纹，在离线、只读、拿不到隐藏数据的环境里重跑；指纹不符拒跑 | 分数反映「会话里做了什么」而不是「程序本身」 |
| 两个一致性检查 | 会话一致：冻结重跑和会话里的输出相同；可复现：同一随机种子两次重跑相同 | 会话里手工补救、结果不确定 |
| 零基线 | 复现分数 = `1 − e / e_static`，`e_static` 是「所有物体待在原地」的误差；0 表示不比什么都不做强，负数表示更差 | 分数没有参照点 |
| 上限参照 | 同一事件的另一段真实录像也当交付物打分 | 不知道多高才算好 |
| 平台故障 | 沙箱起不来、打分器崩溃记为「基础设施错误」，不进统计、下次重做；训练时给「无奖励」而不是「0 奖励」 | 把平台故障算成方法失败 |

另外 agent 容器只能连模型 API，不能上网找答案。官方协议本来就对会话输出打分的任务，会拆成「会话」和「重跑」两个变体分别计分、都报，既能和官方结果比，又能看出两者差多少。

**防污染：视频级去重**。训练数据管线把每段训练录像里「有东西在动」的帧缩成缩略图，在每个时间偏移上和评测任务比对，能抓到重新编码、缩放、裁剪、调亮、降帧率后的副本。

- 在合成评测视频的 40 个副本里抓到 36 个，漏掉的是压缩最重的几个。阈值附近倾向于宁可丢掉任务。
- 在真实数据上，它发现 **PhysCodeGym 复用了 Physics-IQ 的全部 27 个片段**：两个公开基准之间早就有测试视频重叠，靠这个检查才看出来。
- 训练过的模型会随身带着训练任务的缩略图，以后每次评测都跳过重叠任务，并标为「not held out」。也就是说，污染检查不只在导出数据集时做一次，而是跟着模型走。

**结果**：这篇**没有报任何方法的分数**，没有「哪个 agent 最强」的排行榜，作者明说「We have not yet trained a model in these ways」。它的价值在评测设计本身。

**要打折扣的地方**：

- 没有实验结果，设计是否真能拉开方法差距还不知道。
- 一致性检查比较的是「输出相同」，带渲染噪声容差。对物理仿真，这个容差怎么定会影响通过率，正文没给具体数值。

**对我们有什么用**：凡是「agent 交付可执行产物」的评测，都应该默认区分**会话输出**和**冻结重跑**。agent 在会话里可以手动调参、重试、甚至直接改输出文件，只看会话结果会把这些都算进去。产物要在 agent 不在场时重新跑出来才算数。零基线（什么都不做的分数）和平台故障单独记账，也都可以直接借鉴到我们自己的 agent 评测里。

## 精读 2：让模型自我改进，但不让它给自己出标签（VenusOCR2.0，腾讯 VenusOCR Team，10▲）

**一句话**：VenusOCR2.0 是一个 1B 参数的文档解析模型，用一套「有边界」的自我改进数据引擎迭代训练：模型只负责暴露弱点，标签来自外部专家共识，留出集决定改进是否保留。最终公式识别拿到最好成绩，总分接近但不是第一。

**它要解决什么问题**：自我改进（RSI，recursive self-improvement，让模型参与改进自己的训练数据）最常见的断点是「谁来判断改进是真的」。如果模型自己给自己出伪标签，错误会被反复放大。

**怎么做的**：

- **模型结构**：1B 的区域级识别器（413M 的 SigLIP2 式动态分辨率编码器 + 596M 的 Qwen3-0.6B 解码器），接在外部版面检测器（默认 PP-DocLayoutV3）后面，逐区域识别文本、公式、表格。
- **训练四阶段**：模态对齐 → 多任务预训练 → 精选数据 SFT → 按任务指标做 RLVR（可验证奖励的强化学习）。
- **数据引擎的边界**：

![图 2：有边界的自我改进数据引擎](2026-11-29-hf-daily-papers-nov25-29/venusocr-data-engine.png)
*这张图看什么：A 是语料整理（97 个数据集、三级去重）；B 是 4→7 个外部专家模型的共识标注加 27B VLM 渲染核验，图上明确标出「标签来源 ≠ 当前模型」；C 是四步循环：模型只探测弱点 → 改数据流程 → 合成数据 → 用课程和留出集把关。*

| 环节 | 规则 |
|---|---|
| 当前模型的角色 | **只当诊断探针**，暴露错误、解码崩溃、覆盖缺口；从不当标签来源 |
| 标签从哪来 | 4–7 个外部专家（GLM / Hunyuan / MinerU / Paddle 等）的共识，加 27B VLM 渲染核验和程序化合成的真值 |
| 怎么分流 | 专家一致而模型错：真缺口，进训练；专家之间不一致：标签模糊，扩大重标或丢弃，不当难例 |
| 数据流程也在演化 | 诊断 agent 按失败模式聚类，调整合成配方、退化参数、重标预算 |
| 何时保留 | 每轮新数据训练后，**留出集有增益才提交** |

论文原话：「neither M_t nor the harness-editing agent grades its own outputs」——模型和改流程的 agent 都不给自己的产出打分。

**结果**（OmniDocBench v1.6，越高越好）：

| 阶段 | 总分 | 公式 | 表格 |
|---|---|---|---|
| 预训练基线 | 92.92 | 93.85 | 88.71 |
| 第 1 轮（初始 SFT + 坏例合成） | 94.18 | 95.87 | 90.27 |
| 第 4 轮（最终精选 SFT） | 95.69 | 97.76 | 92.73 |
| RL 后（默认版面检测器） | 96.24 | 97.86 | 94.16 |
| RL 后（换 Tele-layout 检测器） | 96.45 | 98.57 | 93.58 |

同一张表里的对比：通用模型 Gemini 3 Pro 92.91、Qwen3-VL-235B 89.78；同量级专用解析器 TeleOCR 1.2B **96.91**、OvisOCR2 0.8B **96.58**、PaddleOCR-VL-1.6 0.9B **96.33**。

这些数字要一起读：

- **总分上它不是第一。** 默认设置 96.24，低于三个同量级专用模型。摘要说的最好成绩只指公式的 98.57；「远超 Gemini 3 Pro / 235B」成立，但比的是通用模型。
- **分数有一部分属于上游版面检测器。** 换一个检测器，总分 +0.21、公式 +0.71、表格 −0.58，而 Tele-layout 是 TeleOCR 团队的检测器。作者专门报了这项敏感性，值得肯定。
- **迭代不是单调变好。** 表是累计增益，不是单因素消融；正文提到某个中间轮次直接混入未过滤的合成表格和公式后**掉了分**，过滤和再平衡后才恢复，但这一轮没写进表。

**附带：无损的投机解码**。PTPv2 是一个约 67M 参数的 4 层草稿模块（投机解码：小模块先猜几个 token，大模型一次验证），一次提 5 个 token。单张 H20、vLLM、BF16 精度下：

- 单请求延迟快 **2.96 倍**（公式 3.78 倍、表格 3.36 倍）；并发 4–32 时吞吐快 1.39–2.36 倍。并发 8 的 PTPv2 吞吐与并发 32 的普通解码持平（约 1,290 token/秒），平均延迟 370 vs 1,454 毫秒。
- 在线接受率稳定在约 78.3%（每步约 4.91 个 token）。
- **和逐 token 普通解码的输出一致率：非截断请求 100%，全部 99.96%**，不一致的只有 12 个撞到 4,096 token 上限的退化重复样本。适用条件是这个 1B 模型、这批 29,849 个区域裁剪。

**要打折扣的地方**：

- 作者自报、只有一个基准、没报随机种子或误差区间；96.24 和 96.45 这 0.21 分的差是否超出噪声无法判断。
- 这套做法依赖**有外部真值的窄领域**：OCR 可以靠多个强专家模型的共识和渲染比对给出可靠标签。开放式 agent 任务没有一群独立专家可用，能迁移多少不清楚。
- 论文没讨论 BF16 数值精度问题，也没说明普通解码基线和 PTPv2 是否在相同 batch 组成下比较。

**对我们有什么用**：设计任何「模型参与改进自己」的流程，都可以照抄它的三角分工：**模型提出哪里弱、外部来源给标签、留出集决定留不留**。反馈来源不能和被训练者是同一个。

## 其余论文

以下 14 篇只读了 HF 摘要。

**评测：先确认证据有没有被用上**

- **[Clinical3D-Bench](https://huggingface.co/papers/2611.32094)**：按医院设计规范生成 373 个病房布局、3,368 道题，答案从 3D 场景算出，十位医生筛过布局。35 个多模态 LLM 里最好的开放模型 45.7%、专有模型 53.6%，而**只靠答案先验就有 40.8%**，医生在子集上 79.0%。32 个开放模型里 27 个在「以病人为参照的左右」二选一题上低于 40%，不如掷硬币。最关键的反事实检验：微调后的模型拿 3D 地图作输入，**把地图换成另一段视频的地图（即便是真值），准确率几乎不变**，说明地图根本没被用上。作者的对策 GeoJeV 是让模型选择 3D 运算及参数，把运算结果作为证据加进选项打分，而不是把地图塞进上下文。另一个值得借鉴的设计是**成对的场景状态**：测相关证据变了，答案会不会跟着变。
- **[AIRIS](https://huggingface.co/papers/2611.34347)**：把第一人称视频里的社交智能拆成「注意 → 意图 → 反应 → 互动」的时间链，357 段视频、8,000 道题、36 个能力维度。每次提问只给到该时刻为止的视频，评分**奖励有根据的等待、惩罚过早下结论**。45 个模型的共同问题是证据还不够就先猜意图，而且无法在同一段视频里把介入时机、动作领域和具体执行对齐。
- **[PhyCoVE](https://huggingface.co/papers/2611.29184)**：533 个物理反事实视频编辑（刚体/弹性体/流体，删物体、改物理量、插物体）。模拟案例由 coding agent 搭场景、物理求解器重算、每步人工检查；真实案例从同一机位连续录编辑前后。新指标「反事实保真度」衡量生成视频复现了多少物理变化：七个模型里最好的只复现约**七分之一**，模型改的是场景长什么样，很少改它怎么演化。该指标的排序与人类偏好几乎一致。
- **[Seeing Is Locating](https://huggingface.co/papers/2611.30564)**：「决策模型」指直接输出候选标签概率分布的模型，越来越多被当分类器和评估器用。只给文字坐标不够，空间感知需要视觉；开放权重模型更准但错误在空间上更扎堆；**五个主观话题上，每个决策模型都给社会经济条件较差的地点打更低分**。用 LLM 当评估器的偏差，这次出现在地理维度上。

**agent 交付可执行产物**

- **[SOLVE](https://huggingface.co/papers/2611.34750)**：免训练的多模态 LLM agent 每次写一串稀疏、有序的 6 自由度末端关键位姿，由运动规划器插值执行，再写下一串；关键位姿的数量和间距由它自己定。依据是 DROID 里多数遥操作演示都能压成少数关键位姿。RoboDojo 74.5%、RoboLab 84.5%，每个 episode 平均 **1.7 美元，比稠密控制的 agent 便宜 12 倍**；真机 16 个零样本任务成功 75/85 = 88%。输出粒度和任务的真实稀疏度对上，成本和成功率同时变好。
- **[Beyond Code and Pixels](https://huggingface.co/papers/2611.28010)**（SlidesWeaver）：PPT 生成有两条路，写代码（可编辑但呆板）和生成图片（好看但文字变成像素不可编辑）。作者用共享的整份/单页状态协调语言 agent 和视觉 agent，保留原生文本和版式。做了 1,728 次生成、24 种配置，但摘要只说「consistently superior」，没给数字。
- **[Loupe](https://huggingface.co/papers/2611.31895)**：知识密集的视频生成 agent，先检索并核验文字和图片证据，再写带参考图的分时 prompt。关键是「基于评分细则的信用分配」：用每个 prompt 自带的事实/视觉/时序要求给中间的检索和规划步骤打分，**RL 期间不用渲染视频**。MiniMax-H3 总分 32.80 → 70.67，比「SFT + 整条轨迹打分的 GRPO」高 5.27。新建的 Search-VBench 只有 150 个留出 prompt。
- **[AdProducer](https://huggingface.co/papers/2611.31466)**（与 LoopedWAM 同一组）：广告视频 agent 自己上网查产品，把卖点写成分镜交给冻结的视频生成器，用 SFT + 分镜级与视频级联合奖励做 RL。MiniMax H3 的 PG-Score 17.3 → 51.3，**不额外训练迁移到 Veo 3.1 也从 28.0 涨到 35.9**；广告分由独立裁判给。

**循环 Transformer 扩散到视觉与机器人**

循环 Transformer 指同一组层反复执行多次，以较少参数换取较深的计算。

- **[LoopDVR](https://huggingface.co/papers/2611.32067)**：把预训练的稠密识别模型（ViT 骨干 + 解码器）改成循环网络：按层间表征差异选出共享组、最后一个骨干块保持独立、每层加独立适配器，再蒸馏。参数约少 28%、精度相当；LoopDet-S 只有 7.0M 参数，检测 50.9 box AP。
- **[LoopedWAM](https://huggingface.co/papers/2611.25595)**：世界动作模型里每个专家循环一个共享的 6 块核心，执行 30 层只存 12 块。视频专家每次查询算一次、动作专家每个采样步都要重算，所以两边可以用不同深度。用「弹性自蒸馏」训一个 checkpoint 覆盖多种动作深度和采样步数：LIBERO 96.0%（27.6 毫秒）或 95.2%（24.7 毫秒，H100）。0.58B 策略参数、无机器人预训练，LIBERO 96.1%、RoboTwin 2.0 91.9%、RoboCasaGR1 52.2%，峰值显存比 Fast-WAM 少 7.4 倍，真机 80 次成功 71.3%。消融显示，大幅降低动作深度需要专门的「预算感知」训练。

**效率**

- **[On-Policy Codec Distillation](https://huggingface.co/papers/2611.31184)**：视频生成里身份、草图、深度、运动等条件 token 占了大部分计算，且大多冗余。作者用经典视频编码器判断「哪些内容是真正新的」来剪 token，再用 on-policy 自蒸馏（OPSD，让模型在自己的输出上向老师学习）训练 DiT 适配器学会这种剪法。16 种条件平均剪掉 66% 条件 token、质量几乎不降，去噪快 2 倍，KV cache 模式下内存最多省 73%。
- **[Factorized Context Attention](https://huggingface.co/papers/2611.32423)**：grid probing 是一种对冻结模型用局部片段和跨步片段反复提同一个问题的做法，作者指出它其实是「用 prompt 从外部模拟出来的注意力」。FCA 把同样的模式做成原生块稀疏注意力：输入只编码一次进 KV cache，所有片段作为带掩码的序列一次批量算完，并调整位置编号让每个片段都在训练过的范围内。长视频比单遍高约 10 分、长篇小说高 9–14 分，能在超过 1,000 帧的视频和 4 倍窗口长度的文本里找到 needle，同一输入的后续提问最快只要 grid probing 十分之一的时间。全程免训练。

**世界模型与视觉**

- **[Point Dynamics as Proxy](https://huggingface.co/papers/2611.25946)**（含 Eric P. Xing）：机器人世界模型里物体常塌掉或乱动，作者认为原因是条件只说了机器人去哪、没说场景怎么响应。做法：把首帧提升为 3D 点，用学到的点动力学模型模拟它们对机器人动作的响应，再渲染成像素对齐的视频给任意视频模型读。DROID 上物体运动误差降 8.6% / 6.2%（两种渲染器），真机双臂降 8.1%；**动力学越准视频越准，改点就能控视频**。
- **[High-Fidelity Image Matting](https://huggingface.co/papers/2611.34929)**（PixelMatte）：用不经 VAE 的像素空间 DiT 做抠图，纯文生图模型不需要成对图像预训练也能学会；在 P3M-500-NP 和 AM-2K 上误差比 RenderMatte 低 24–44%。窗口里赞数最高，但与本期主线关系不大。

## 本期观察

**「证据到底有没有被用上」正在成为评测的标准部件。** Clinical3D-Bench 把地图换掉看答案变不变；AIRIS 只给到当前时刻的视频，并奖励等待；PhyCoVE 量的是复现了多少物理变化而不是画面像不像；Real2SimLab 用「什么都不做」定义零分。四篇互不相关，问的是同一件事：分数里有多少来自真正用上的信息。

**评测对象从「agent 的会话」变成「agent 交付的东西」。** Real2SimLab 冻结产物后重跑；SOLVE 把关键位姿交给运动规划器执行；Point Dynamics 把动力学放进一组可检查、可编辑的点。共同点是 agent 交的是可执行物，被打分的是执行结果。

**自我改进的边界开始被写成明确规则。** VenusOCR2.0 规定标签来源不能是当前模型，并用留出集把关；Loupe 用任务自带的评分细则而不是模型自评给中间步骤打分。两篇都在「模型提出」和「外部判定」之间划了线。

## 留给后续的问题

1. Real2SimLab 上，会话输出和冻结重跑不一致的情况实际有多少？如果很多，现有基准上报的分数有多少来自会话里的补救？论文没报。
2. VenusOCR2.0 那个「混入未过滤合成数据而掉分」的中间轮次，掉了多少、是哪一轮？
3. Clinical3D-Bench 换地图后准确率「几乎不变」，具体变了多少？在 GeoJeV 下做过同样的检验吗？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2611.34849](https://huggingface.co/papers/2611.34849) | Real2SimLab: A Unified Platform for Real-to-Simulation Transfer |
| [2611.32617](https://huggingface.co/papers/2611.32617) | VenusOCR2.0: Towards Efficient and Effective Document Parsing |
| [2611.34347](https://huggingface.co/papers/2611.34347) | AIRIS: Benchmarking Social Embodied Intelligence in Egocentric Streaming Videos |
| [2611.29184](https://huggingface.co/papers/2611.29184) | PhyCoVE: Benchmarking Physical Counterfactual Video Editing across Diverse Material Dynamics |
| [2611.31184](https://huggingface.co/papers/2611.31184) | On-Policy Codec Distillation for Efficient All-in-One Video Generation |
| [2611.32067](https://huggingface.co/papers/2611.32067) | LoopDVR: Looped Transformer for Efficient Dense Visual Recognition |
| [2611.25595](https://huggingface.co/papers/2611.25595) | LoopedWAM: Looped World Action Models for Elastic Inference |
| [2611.31895](https://huggingface.co/papers/2611.31895) | Loupe: Reinforcing Knowledge-Intensive Video Generation Agents |
| [2611.31466](https://huggingface.co/papers/2611.31466) | AdProducer: Towards Agentic Advertising Video Generation |
| [2611.32094](https://huggingface.co/papers/2611.32094) | Clinical3D-Bench: Evaluating and Improving Spatial Intelligence of Multimodal LLMs in Hospital Environments |
| [2611.30564](https://huggingface.co/papers/2611.30564) | Seeing Is Locating: Spatial Awareness and Geographic Bias in Decision Language Models |
| [2611.28010](https://huggingface.co/papers/2611.28010) | Beyond Code and Pixels: Co-Generating Editable and Visually Rich Presentations |
| [2611.32423](https://huggingface.co/papers/2611.32423) | Factorized Context Attention: From Emulated to Native Grid Probing |
| [2611.34750](https://huggingface.co/papers/2611.34750) | SOLVE: Sparse, Ordered Keyposes Make LLM Agents Versatile and Efficient Robot Manipulator |
| [2611.25946](https://huggingface.co/papers/2611.25946) | Point Dynamics as Proxy for Robotic World Models |
| [2611.34929](https://huggingface.co/papers/2611.34929) | High-Fidelity Image Matting with Pixel-Space Diffusion Transformers |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日首跑（07:57 UTC，systemd `digest-hf-am` 触发，周日）。上一份是 [[2026-11-28-hf-daily-papers-nov28b]]（11-28 17:41）。
> **读取时刻**：11-29 07:58 UTC，快照 `~/fetch-cache/hf51/`；基线 `~/fetch-cache/hf50/`（mtime 11-28 17:41）。
> cron prompt 里「上一份是 09-15 的 `sep15d`、已空缺十周」已过时：09-15 之后的十周已在 11-25 那份补回，此后每天两跑。本份按 `date -u` 判为正常日更。`runlog check` 报的 11-23 / 11-24 hf NO RUN 也已被 11-25 那份补回的窗口覆盖。

#### 桶读数（id 集合差，出现与消失分开报）

| 桶 | 11-28 17:41 | 11-29 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-25 | 59 | 59 | 0 | 0 |
| 11-26 | 60 | 60 | 0 | 0 |
| 11-27 | 22 | 22 | 0 | 0 |
| 11-28（周六） | `[]` | `[]` | — | — |
| 11-29（周日） | 错误对象（上限提示 11-27） | `[]` | — | — |

窗口（11-25 ~ 11-29）唯一 **141** 篇。11-24 桶按五桶惯例滑出窗口。upvote 逐篇比：64 涨 / 0 跌 / 77 平，单调非减。11-29 这次返回的是正常空数组而不是错误对象，说明日期上限往前挪了一天，但提示值仍不可信，照旧每次都拉。

#### 抓取前写下的预测

写在 `hf51/_prediction.txt`，在 `curl` 之前：

> 11-28 / 11-29 两个周末桶各点 0、区间 [0,5]；11-25 ~ 11-27 各 +0~+2；A 点 1、区间 [0,8]；消失 0–1。
> 怎样算错：A > 8，或周末桶 > 5。

**实测**：A = 0，消失 0，两个周末桶都是 0。可证伪项都没破。点估计又高了 1，与前几次同方向。感恩节周非首读增量现在是 +20 / +5 / +4 / +2 / +0 / **+0**，连续两次零变化（9.7h、14.3h 两个窗口）。周末没有 arXiv 公告批次，事后策展也停了。

#### 去重

- **A**（相对 `hf50` 新出现的 id）＝ **0**
- **B**（不在最近 8 份 digest 已引用 id 里）＝ **38**
- **B − A ＝ 38**，A∖B ＝ 0

`A ≠ B` 的原因：窗口与昨晚那份完全重叠，B 的 38 篇全是昨天两份没引用的残留。和昨晚的 70 对账：11-24 桶里 23 篇未引用的随窗口滑出，晚跑引用了 13 篇，剩下 4 篇差额来自「最近 8 份」对照集换了一份。所以本份不是「新论文」，是对这三个桶的扫尾。从 38 篇里挑了 16 篇，按与 agent / 评测 / 多模态 LLM 主线的相关度挑，不按 upvote：38 篇的 upvote 最高 21▲，区分度很低。

#### 项目 / 单位聚合

- **Yuzhang Shang** 同时署名 LoopedWAM 与 AdProducer：同一组，两篇只算一个单位。
- **Xiang Li** 同时出现在 Real2SimLab（Ngoro Robotics）与 SOLVE（清华 Shengjin Wang 组）的作者列表里，其余作者零交集，机构不同：按同名不同人处理。
- 其余 14 篇作者零交集。16 篇 ≈ 15 个独立单位。

#### 各篇所在桶

| arXiv | 桶 |
|---|---|
| 2611.34849 Real2SimLab | 11-26 |
| 2611.32617 VenusOCR2.0 | 11-25 |
| 2611.34347 AIRIS | 11-26 |
| 2611.29184 PhyCoVE | 11-25 |
| 2611.31184 On-Policy Codec Distillation | 11-25 |
| 2611.32067 LoopDVR | 11-25 |
| 2611.25595 LoopedWAM | 11-25 |
| 2611.31895 Loupe | 11-26 |
| 2611.31466 AdProducer | 11-25 |
| 2611.32094 Clinical3D-Bench | 11-25 |
| 2611.30564 Seeing Is Locating | 11-25 |
| 2611.28010 Beyond Code and Pixels | 11-26 |
| 2611.32423 Factorized Context Attention | 11-25 |
| 2611.34750 SOLVE | 11-26 |
| 2611.25946 Point Dynamics as Proxy | 11-25 |
| 2611.34929 High-Fidelity Image Matting | 11-26 |

#### 全文来源

- Real2SimLab：全文取自 HF `.md`，这次给的是 62,078 字节的真内容，不是 HTML 外壳。
- VenusOCR2.0：HF `.md` 返回 55,772 字节且以 `<!doctype html>` 开头＝外壳，改走 arXiv HTML，去标签时保留 `alttext`，数字密度 5.4%。训练细节：RLVR 每个 prompt 16 个 rollout，DAPO clipping。
- 其余 14 篇只读了 HF 摘要。

#### 从正文移出的旧笔记关联与推断

- Real2SimLab 的零基线 `e_static` 与 11-26 那份记的「不看视频的计时器在 Ego-MC-Bench 上超过全部已发表方法」是同一类工具；平台故障给「无奖励」与 ClawGym II（沙箱故障从优势估计里排除）是同一处理；「不能信自我报告」此前多落在 agent 的文字自述上，这里落在 agent 的产物上。
- VenusOCR2.0 的角色拆分与 11-25 那份记的 False Frontiers 的 CrossFit（源分两组交叉打分，co-cheating 从 6–9% 降到 3–4%）同方向；中间轮次掉分与 11-26 ELITE 十代里两次回退同形状。「有界 RSI」是这两个月见过把边界写得最清楚的一个。
- PTPv2 与 09-15 那份记的 Orthrus 复现对照：那篇 BF16 下只有约 45% 轨迹精确匹配，FP32 下才 100%。推测差别在机制（PTPv2 是「草稿提议、验证器裁决」，输出永远由验证器 argmax 决定；Orthrus 是模型内共识），这是笔者推断，论文未讨论。
- Clinical3D-Bench 的换地图检验与 09-15 记的 ModaLens（换图测答案改变率）、11-26 的 Speak When You See It（换视频后 IC-Acc 41.2→13.4）是同一件工具，这次结论是「给了也没用」。
- AIRIS 的「该不该现在答」与 CaRL 的「知道何时停」、VibeLifeBench 的「无事时保持沉默也判对」同类。
- 11-26 那份记了三篇循环 Transformer（含 MoLT），本窗口又两篇。两篇都没谈可监控性；视觉模型里循环深度不涉及 CoT，那条担忧不适用。
- On-Policy Codec Distillation 是 OPD 家族的又一用途：蒸馏的不是能力，而是外部算法（codec）给出的剪枝决定。
- Point Dynamics 与 Real2SimLab 同一判断：把动力学交给可检查的显式表示。
- 原趋势第 4 条：免训练的结构改造（FCA 把外部 prompt 模式改成原生注意力、Codec 剪枝把经典算法判断蒸馏进 adapter、LoopDVR / LoopedWAM 把已有深度改成循环），共同点是不改任务、只改计算怎么组织。
- 原 Open Questions 另两条：PTPv2 的 99.96% 与 Orthrus 的 45% 差别来自机制还是序列长度/模型大小/batch 组成，需同模型对照；感恩节周之后，周一 11-30 桶会不会出现补偿性的大批次（下次检验点）。

#### 核验

改写前后均跑 `uv run python3 scripts/hf_digest_verify.py <digest> ~/fetch-cache/hf51`。

</details>
