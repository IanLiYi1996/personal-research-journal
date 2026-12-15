# HF 每日论文 · 11 月 30 日：不训练也能把「外挂流程」写进权重；给老师更多信息，反而教得更差

> 本份覆盖 11-30（周一）早上新进 Hugging Face Daily Papers 的 33 篇论文（它们的 arXiv 日期在 11-18 至 11-27 之间，是周末积压加周日晚的公告批次）。数量不多，全部列出。上一份是 [[2026-11-29-hf-daily-papers-nov29b]]。

## 今天看什么

- **不做反向传播，把 harness 带来的提升直接写进模型权重。** [BaseRSI](https://huggingface.co/papers/2611.24578)（64▲）让一个 27B 视觉语言模型自己提出「放大图像」「逐个计数」这类流程，再用前向传播加线性求解把它们写进权重。拿掉外挂之后，分布内平均分从 60.4 涨到 72.1，分布外从 64.5 涨到 70.7。**最值得读。**
- **给蒸馏老师看标准证据，学生反而学得更差。** [More Informed Teachers, Less Reliable Supervision](https://huggingface.co/papers/2611.36826)：老师能挑对回答，但它给回答里每个 token 打的分把正确答案也压下去了。论文给出一个「可达 → 投影 → 兼容」的三步排查法。
- **两个模型同时答错时，72% 选的是同一个错误选项。** [DecisionReplay](https://huggingface.co/papers/2611.34627) 回放 17 个商业模型在 35 个基准上的答案，发现「多个模型投票更可靠」的前提（错误互相独立）并不成立；每个基准挑一个好模型最难被打败。
- **多模态模型认不出摄像机的 Log 曲线，但几乎从不承认不知道。** [MediaStormBench-CameraLog](https://huggingface.co/papers/2611.32172)：11 个模型在真实素材上的准确率几乎不超过「永远猜最常见那条」；把正确选项拿掉后它们也几乎不弃权。
- **数据中心在美国地方层面遭遇大规模抵制。** [Data Center Constructions in the US](https://huggingface.co/papers/2611.35260)：截至 2026-10，445 个县通过了 603 项暂停令或限制；11 月 42 项相关投票提案全部被否决（单一来源）。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [EponaX](https://huggingface.co/papers/2611.35081) | 自动驾驶世界-动作模型的训练与部署配方 | 77 |
| 2 | [BaseRSI](https://huggingface.co/papers/2611.24578) | 不训练，把 harness 的增益写进权重（精读） | 64 |
| 3 | [LongWM-Bench](https://huggingface.co/papers/2611.36088) | 长程交互世界模型基准 | 48 |
| 4 | [MediaStormBench-CameraLog](https://huggingface.co/papers/2611.32172) | 多模态模型能否认出摄像机的 Log 曲线 | 36 |
| 5 | [LightDecision-1](https://huggingface.co/papers/2611.37375) | 单次前向给可变选项输出概率的决策模型 | 34 |
| 6 | [Maco-RL](https://huggingface.co/papers/2611.34703) | 多任务混合强化学习，平衡各领域梯度 | 26 |
| 7 | [SuperNav-1.5](https://huggingface.co/papers/2611.29912) | 导航 agent 的结构化空间记忆 | 22 |
| 8 | [LEAP](https://huggingface.co/papers/2611.36564) | 用 Lean 4 写出机器人的可行动作集再选 | 21 |
| 9 | [WISER-RL](https://huggingface.co/papers/2611.34043) | 单次演示的机器人强化学习 | 19 |
| 10 | [ALV](https://huggingface.co/papers/2611.37854) | 人形机器人先学动作、再语言、再视觉 | 13 |
| 11 | [MemoRenderer](https://huggingface.co/papers/2611.37359) | 代码驱动世界渲染的几何对齐记忆 | 13 |
| 12 | [Agent Learning from Single-Feedback Deployment Experience](https://huggingface.co/papers/2611.35765) | 部署时每个任务只有一次反馈，agent 怎么学 | 13 |
| 13 | [More Informed Teachers, Less Reliable Supervision](https://huggingface.co/papers/2611.36826) | 给老师加证据，蒸馏反而变差（精读） | 11 |
| 14 | [RoboHarness-RL](https://huggingface.co/papers/2611.32016) | 在工具化 harness 里对 VLM 做机器人强化学习 | 11 |
| 15 | [MeshAxiom](https://huggingface.co/papers/2611.36484) | 让 agent 能用代码检查和编辑的低面数 3D | 10 |
| 16 | [MaLiang](https://huggingface.co/papers/2611.35782) | 用整数图条件生成可玩的游戏视频 | 6 |
| 17 | [Endogenous and Exogenous Memory for WAMs](https://huggingface.co/papers/2611.35690) | 世界-动作模型的内生与外生双记忆 | 6 |
| 18 | [Intrinsic Layers](https://huggingface.co/papers/2611.37846) | 非模态分层与本征分解统一做物体编辑 | 4 |
| 19 | [VideoCoS](https://huggingface.co/papers/2611.35375) | 可执行的世界状态什么时候对视频有用 | 4 |
| 20 | [μ-Bench](https://huggingface.co/papers/2611.34920) | 多用户共享空间里的语音 agent 基准 | 4 |
| 21 | [FiatLux](https://huggingface.co/papers/2611.35735) | 视频重打光 | 3 |
| 22 | [Same Seed, Different Picture?](https://huggingface.co/papers/2611.30728) | 少步采样为何丢失种子一致性 | 3 |
| 23 | [DSArena](https://huggingface.co/papers/2611.36888) | 数据科学 agent 的人类偏好竞技场 | 2 |
| 24 | [RawMoment](https://huggingface.co/papers/2611.35700) | RAW 图像去模糊 | 2 |
| 25 | [TACO-Zero](https://huggingface.co/papers/2611.35430) | 零样本组合多条视频编辑 | 2 |
| 26 | [Measuring Answer-Gate Selection](https://huggingface.co/papers/2611.35051) | 自训练里「哪些答案能进训练集」这道门怎么测 | 2 |
| 27 | [LeanWAM](https://huggingface.co/papers/2611.31740) | 从冻结视频模型学潜空间世界-动作模型 | 2 |
| 28 | [EpiCompass](https://huggingface.co/papers/2611.25214) | 用认知状态树管住研究 agent 的乱下结论 | 2 |
| 29 | [StereoHand](https://huggingface.co/papers/2611.36203) | 第一视角立体视频的手部动作重建 | 1 |
| 30 | [CoSE](https://huggingface.co/papers/2611.35672) | 不破坏旧索引地适配检索编码器 | 1 |
| 31 | [Bathys](https://huggingface.co/papers/2611.32660) | 9B/27B 深度搜索 agent | 1 |
| 32 | [Data Center Constructions in the US](https://huggingface.co/papers/2611.35260) | 美国地方对数据中心的抵制数据 | 0 |
| 33 | [DecisionReplay](https://huggingface.co/papers/2611.34627) | 回放决策模型集成策略的离线模拟器 | 0 |

## 精读 1：不训练，把 harness 的本事写进权重（BaseRSI，64▲）

**一句话**：BaseRSI 让同一个基模型（Qwen3.8-27B）先自己提出「外挂流程」，再把「带外挂的自己」和「不带外挂的自己」每一层的激活差，用线性求解直接写进少量神经元。不做反向传播，拿掉外挂后分布内平均分 +11.7、分布外 +6.1。

**它要解决什么问题**：harness 指包在模型外面的提示、工具和流程（例如「先放大图像再数」）。RSI（recursive self-improvement，递归自我改进）现有三条路线，作者各挑了一个毛病：

1. **只演化 harness**（GEPA、Meta-Harness 一类）：增益留在请求里，每次都要多付上下文的钱，拿掉 harness 就没了。
2. **把 harness 蒸馏进模型**：只在输出端监督（轨迹、奖励、输出分布），信号要靠梯度穿过每一层，慢，还会把噪声一起学进去。
3. **直接编辑权重**（ROME / MEMIT 一类）：改哪里、改多强按预设规则定，命中率低，还会伤通用能力。

**怎么做的**：两层循环，所有角色都是同一个基模型。

1. **外循环：提出并筛选流程。** 基模型读自己在练习题上的失败，提出候选 harness 条目；在验证题上做符号翻转检验（按图像聚类），任一基准显著变差就拒绝。报告的那次跑了 8 代，**提出 269 个候选，只接受了 2 个**：「更细的视图」（放大图像）和「计数流程」。
2. **内循环：把流程写进权重（ReGap + ReKey）。** 带条目的模型当老师，不带条目的同一个模型当学生。同一段回答分别喂给两边，取**每个 transformer block 上条目造成的激活差**作监督目标，而不是只看输出。用岭回归把这个差写进每个 block 的几个 key–value 神经元（秩 64），再在留出的回答上线搜索定步长。
3. **写在哪里也是测出来的。** 把学生线性注意力层的输出换成老师的，看能消掉多少 KL 散度（两个输出分布的差距）。消得多就写进 MLP 神经元，消得少就写进 patch embedding（「更细的视图」最后落在这里）。
4. **重拟三轮。** 在老师回答上拟合的编辑，到学生自己生成时会丢一部分效果（模仿学习的分布漂移），所以在学生自己的回答上再拟合三轮。

整个内化过程只有前向传播加每个 block 一次线性求解，共 **45.5 GPU 小时**，没有 API 调用。「计数流程」那次编辑只改了 **0.23%** 的权重，其余一位不变。

![BaseRSI 框架：外循环演化 harness，内循环让带 harness 的模型教不带 harness 的自己](2026-11-30-hf-daily-papers-nov26-30/basersi-fig3.png)
*这张图看什么：上半部分是两层循环。左边提议者（Proposer）提出「Count Each」等条目，验收测试只放行有用的；右边老师（带条目）和学生（不带条目）比较每个 block 的差（ReGap），再写进少数神经元（ReKey）。底部一行显示条目一代代变成权重：「Finer View」进了 patch embedding，「Count Each」进了 MLP 神经元。*

**结果**（Table 1，三次运行均值 ± 标准差，每个测试集 128 题）：

| | 分布内（ID）均值 | 分布外（OOD）均值 |
|---|---|---|
| Qwen3.8-27B 基模型 | 60.4 ±1.3 | 64.5 ±0.5 |
| GRPO（同一批练习题上做强化学习） | 61.2 | 63.9 |
| **BaseRSI** | **72.1 ±0.4** | **70.7 ±0.4** |
| 提升 | **+11.7** | **+6.1** |

五个分布内基准（BabyVision / BLINK / CharXiv / VisuLogic / VLMs Are Biased）提供练习题；五个分布外基准（ChartQAPro / HallusionBench / PerceptionBench / SpatialViz / VisualPuzzles）不进任何循环。这些数字说明几件事：

- **提升集中在条目对口的基准上。** BabyVision +21.6、VLMs Are Biased +16.4，作者自己也说增益「在被内化条目的基准上最大」。
- **不是在拟合练习题。** SFT 和 GRPO 在同一批练习题上几乎不动（分布内差 0.8 以内）。
- **增益来自「逐层激活差」这个信号，而不是「只改很少参数」。** 用同一个老师在输出端蒸馏，哪怕只训练 BaseRSI 写入的那些神经元，增益也不到 ReGap 的一半；反过来，对这些神经元做朝向逐层差值的梯度训练，接近闭式解。差值取负、打乱或取自别的 block，都消不掉 KL；同神经元、同 key、同范数的空编辑，分布内均值不变。
- **写进权重的版本比「把 harness 放在请求里」还好。** 在条目覆盖范围内两者持平；多出的部分来自路由器判为「不适用」的题：请求里没有这个流程，学生却把它带在权重里，由一个读自身状态的 key 决定何时生效。编辑后的模型在范围内回答里引用该流程 32%，范围外只有 0.5%。
- 在 Gemma-4-31B、Qwen3.6-27B、Qwen3.5-9B 上从原始权重重跑整套循环，每个基准都涨（Figure 4e，具体数字没读到）。

**「递归」到了哪一步**：两次被接受的改进是按顺序叠加的（第 2 代的计数流程写在第 1 代视图编辑之上），叠加后超过两者之和（Figure 4b）。但附录 B 写明「The base model with its original weights is the proposer」：提出新条目的始终是未改过的原始模型。内循环的「三轮」是同一个编辑的重拟（Figure 4c 到第 7 轮收敛），不是能力复利。所以「改进后的模型更会改进」这一环没有被测。

**要打折扣的地方**：

- 每个测试集只有 **128 题**，一题等于 0.78 分。分布内 +11.7 远超这个粒度，分布外 +6.1 也高于三次运行的标准差，但 SpatialViz +3.4、BLINK +2.6 这类单项只有三四题。
- 269 个候选只接受 2 个，而且都是**视觉类通用技巧**（放大、计数），天然适合写进 patch embedding 和 MLP。换成需要多步工具调用的 agent harness 条目还行不行，没测。
- 闭源参照是 Claude Haiku 5.5 与 GPT-6 Luna（默认推理档），不是各家最强档，只能说明「27B 开放模型改进后到了什么档位」。
- 全部在 Qwen 家族内开发，Gemma-4-31B 那组是唯一跨家族的点，数字没读到。不过空编辑对照（同神经元随机 readout，分布内不变）正好排除了「Qwen 上随机信号也能涨分」这种可能。
- 没有 Limitations 一节。LLM 使用声明写明 Claude 用于润色与排版。

**对我们有什么用**：给出了「harness 增益可以被吸收进权重」的一个可测机制，而且被吸收的版本绕过了路由误差。做 agent 工程时，哪些流程该留在提示里、哪些值得固化进模型，可以参考它的验收门（269 选 2）和「写在哪一层」的判据。

## 精读 2：给老师更多特权信息，蒸馏反而更差（More Informed Teachers, Less Reliable Supervision，中科院自动化所 / 国科大，11▲）

**一句话**：作者在多跳检索问答上比较两种 OPD 老师，发现多给老师「标准证据」后，学生在 HotpotQA 上 F1 从 69.33 降到 67.28。原因不在老师判断错，而在它给每个 token 打的分把正确回答也压下去了。

**它要解决什么问题**：OPD（on-policy distillation，让学生在自己生成的回答上向老师学习）里，一个常见做法是给老师「特权信息」，比如标准答案或支撑证据，直觉上老师知道得越多，教得越好。这篇在 RAG（retrieval-augmented generation，先检索文档再回答）场景下检验这个直觉，并找出它在哪一步失效。

**怎么做的**：

1. **设定**：多跳 RAG 数据集 HotpotQA / 2Wiki / MuSiQue / QASC；学生是 Qwen3-14B + LoRA，最多生成 32 个新 token。
2. **只换老师的特权上下文**：一个只给标准答案（answer-only），另一个给标准答案加全部支撑证据（evidence-and-answer）。学生、检索文档、训练样本、更新预算全部一致。
3. **OPD 用采样 token 版**：老师对学生采样出的每个 token 打分（`log π_T − log π_S`，即老师和学生对这个 token 的对数概率差），裁剪后当权重。
4. **逐环节拆解**：分别检查老师「选回答」对不对、给 token 的权重对不对，再用三种干预各打一个环节。

![图 1：两个老师给同一段回答打分不同；加证据后 F1 在 HotpotQA / 2Wiki / MuSiQue 上变化 −2.05 / +0.13 / −2.72](2026-11-30-hf-daily-papers-nov26-30/privopd-fig1.png)
*这张图看什么：上半部分是同一段学生回答，两个老师给出的 token 正负号不同，导致更新方向不同。下半部分是三个数据集的 F1：蓝（只给答案）在 HotpotQA 和 MuSiQue 上三个种子都高于红（加证据），2Wiki 基本打平。*

**结果**：

| 检查项 | 数字 | 说明 |
|---|---|---|
| HotpotQA F1（三种子） | 只给答案 69.33 ±0.33，加证据 67.28 ±0.29 | 每个种子都是「只给答案」赢 |
| 老师挑对回答的比例 | 60.36%（随机 56.14%） | 差 4.22 点，95% CI [1.79, 6.65]：判断没坏 |
| 被挑中且答对的回答里，答案片段拿到负权重 | 57.63% | 正确答案本身被压下去 |
| 整段回答拿到负净权重 | 78.18% | 89.42% 的负权重落在答案之外的解释、证据复述上 |

这些数字说明：**老师「认对了」和「教对了」是两件事。** 它能挑出正确回答，但回答里的解释和证据复述被打了负分，连带整段回答被压下去。QASC 是反例（加证据那边领先约 4 F1），作者把它当作「封闭答案的边界情形」单独处理。

作者还做了几组对照：

- **和 SFT 的关系**：让 SFT 和 OPD 在同一个规范化的标准答案上打分，两者逐层梯度一致性的差距缩小 93.8–99.3%（四个数据集，36–37/37 层）。只截到相同 token 数能解释大部分数量上的收缩，但方向仍对不齐，必须共享答案内容才对齐。
- **奖励重标定**（标准化 token 权重）：两个老师都涨，但 15.06 点的老师差距不变，说明问题不在校准。
- **只做答案投影**（把回答换成抽出的短答案）：QASC +45.68，HotpotQA / 2Wiki 却 −12.28 / −13.76，强烈依赖数据集。
- **答案感知的 token 选择（ASA）**：和保留比例相同的随机门相比，HotpotQA / 2Wiki / MuSiQue 高 14.21 / 14.62 / 7.37 F1，QASC 低 1.65。作者因此只在三个开放答案数据集上主张门控有效。

由此得出一个可以直接拿来用的三步排查法：**可达**（学生的回答里有没有可用答案）→ **投影**（能不能把答案抽出来）→ **兼容**（token 权重是否支持这个答案）。三步有先后，前一步失败，后一步就无从谈起。

**要打折扣的地方**：

- 只有一个学生模型（Qwen3-14B），全部在 Qwen 家族内。
- 32 token 的生成上限很短。QASC 从 32 放到 128 token 时 F1 从 17.4 涨到 41.1，说明截断本身就是一个大变量。
- ASA 训练时有 21.5–32.3% 的样本回退到标准答案，这条路径本身就是 SFT。作者做了只回退的对照（ASA 四个数据集都更高），但两者的贡献是混在一起的。
- Limitations 一节只写了未来方向（长文本、开放语料、多语言），没有正面写局限。

**对我们有什么用**：做蒸馏或用 LLM 当打分器时，「裁判挑对了」不能代替「更新方向对了」，要分别量。遇到「给老师更多信息反而变差」，可以按「可达 → 投影 → 兼容」逐段查是哪一步断了。

## 其余论文

### 评测：分数测的不是你以为的东西

- **[MediaStormBench-CameraLog](https://huggingface.co/papers/2611.32172)**（36▲）：没有元数据时，让多模态模型认出一段素材用的是哪家厂商的 Log 曲线（摄像机记录画面的对数编码方式）。因为每条曲线都有公开的厂商公式，作者能造四种对照：分级负例、同场景合成帧、在上下文里给规格摘要、一个不用训练的公式基线。结果：11 个模型在真实素材上的准确率**几乎不超过「永远猜最常见那条」**；把正确选项拿掉后，模型**几乎从不弃权**，说明它们靠的是场景和品牌先验。给了厂商规格后，标定色卡上识别大幅提高，自然图像上几乎不动：「读懂规格」和「测量像素」是两种能力。「拿掉正确选项看它弃不弃权」这个探针很便宜，可以搬去测 agent「是不是真的查过」。
- **[DSArena](https://huggingface.co/papers/2611.36888)**（2▲）：数据科学 agent 的人类偏好竞技场。779 名用户提交自己的任务和数据，共 2,038 票，用 Bradley–Terry 模型排名：Claude Opus 5 第一，GPT-5.6 Sol 第二，DeepSeek V4.1 Flash 第三。更有用的是人和 LLM 裁判的差异：500 对样本上，人比三个裁判的平均多选「图更多」的报告 13.0%、「页数更多」的 11.3%；裁判更偏好工具调用多、生成文件多、强调验证和统计支撑的报告。人奖励「看起来完整」，裁判奖励「看起来严谨」，两者都不等于分析正确。2,038 票分给 12 个模型，每对比较的样本不大，名次的区间没读到。
- **[Measuring Answer-Gate Selection](https://huggingface.co/papers/2611.35051)**（2▲）：自训练里有一道「门」决定哪些模型生成的答案能进训练集。作者主张**门的质量和更新的效用要分开测**：一道门能挡掉错答案，同时也改变了哪些样本进来。固定提议者、学习者、更新配方和 48 例预算，在两个程序生成的计数任务上比较六种准入规则。用 InternVL-2B 当检查器，比自检在形状任务上 +6.6%（五个排序种子在 +2.2 到 +12.3 之间），颜色任务 +1.5%（−2.1 到 +8.1）；随机门比自检分别 +2.3 / −0.6，即**颜色任务上自检不比随机好**。把提议者的答案换成程序真值，自检 +18.4 / +8.6。作者只报「带符号的均值差 + 描述性区间」，明说区间只总结五个种子，样本小时不硬报 p 值，写法诚实。
- **[μ-Bench](https://huggingface.co/papers/2611.34920)**（4▲）：共享空间里的语音 agent 要同时满足多个用户，并守住**每个用户的权限、隐私和任务约束**。每个模拟参与者有隔离的目标、知识和权限档案，共 800 个用例。成功判据是 Joint Task Success（所有用户目标、隐私边界、终态同时成立），另有更严的 Pure JTS 额外禁止**未授权的工具调用**。13 个语音 agent 中，闭源最高 62.24%（无工具）/ 65.44%（有工具），开放权重都低于 20%；用户越多，联合成功率越低。它把「这次调用是替谁做的」变成了可打分的问题。
- **[LongWM-Bench](https://huggingface.co/papers/2611.36088)**（48▲）：300 个 60–180 秒的长程交互世界模型任务，测了 12 个模型。外观一致性相近的模型，在「转回去还在不在」上差很多；相机响应准确的模型，物理因果可能很差。单一指标看不出，拆开维度才看得出。

### 把 harness 当作训练对象

- **[RoboHarness-RL](https://huggingface.co/papers/2611.32016)**（11▲）：在一个带感知、规划、控制工具的 harness 里，对 Qwen3.5-9B 做多轮强化学习，不用 VLA 也不用世界-动作模型。RoboTwin 2.0 从 31.2% 到 44.0%，LIBERO-Pro 从 57.8% 到 73.3%，没见过的随机化 RoboTwin 场景从 26.4% 到 38.0%。过程指标也报了：**重复调用率最多降 4 倍**，成功执行变短，负反馈后恢复更好。附带 LiteHarness，用分层记忆压缩上下文。
- **[LEAP](https://huggingface.co/papers/2611.36564)**（21▲）：顺序反过来，**先写出所有可行动作，再选一个**。LLM agent 把任务的可行集写成一个 Lean 4 动作族（共享物理定律库，把目标、物理、本体约束和用户偏好分开），目标函数从中挑一个；机器人动之前，用精确区间算术（可选 Lean 内核）按同一份规格复核。作者自己写明「the check covers only what the family states」：检查只覆盖规格写到的部分。验证发生在执行**之前**。
- **[Maco-RL](https://huggingface.co/papers/2611.34703)**（26▲）：混合任务强化学习。用配额调度异步 rollout 平衡各领域的梯度，用 Tri-Buffer 按掌握程度分配算力。Qwen3.5-27B 总分从 43.6 到 54.2，继续扩充领域后到 60.1，追上 Qwen3.8-27B 并再高 5.7；用的策略更新算力比单任务强化学习还少。
- **[Agent Learning from Single-Feedback Deployment Experience](https://huggingface.co/papers/2611.35765)**（13▲）：部署后任务一个个来，用户不会对同一任务评多次，所以每个任务只有一条带反馈的轨迹。在 DEAL 测试床上发现单 rollout 强化学习有探索瓶颈。作者提出 SRE：从任务快照扩出额外轨迹，用真实反馈当锚给它们打分，并分析「扩展的收益什么时候大于自评误差」。它把「只改 harness 里的记忆和技能、参数不动」当作对照路线，和 BaseRSI 从相反方向问同一个问题。
- **[EpiCompass](https://huggingface.co/papers/2611.25214)**（2▲）：研究 agent 有三种失效：**提出观察不支持的主张、假设空间太窄、看到冲突证据仍不改信念**。作者用一棵连接假设、证据、信念和修订的认知状态树来管，按预期认知增益选下一步，最后对累积证据复核结论。
- **[Bathys](https://huggingface.co/papers/2611.32660)**（1▲）：9B / 27B 深度搜索 agent。合成可验证的题目（每条线索改写成需要独立检索的间接指代，并保留证据链确认线索唯一确定答案），再做 SFT、KTO 和上下文压缩下的在线强化学习。

### 路由与集成

- **[DecisionReplay](https://huggingface.co/papers/2611.34627)**（0▲）：公开了 17 个商业决策模型在 35 个基准上每题每选项的概率、token 数、计费成本和实测延迟，确定性模拟器能回放任何选择、组合或级联策略，不用重新调用模型。结果：**每个基准挑一个好模型很难被打败**；把所有模型池化反而低 2.7 分，堆叠只多 1.0 分却要 3.4 倍成本。**两个模型同时答错时，72% 选的是同一个错选项**：「多模型投票更可靠」的前提是错误独立，而这里错误高度相关。最好的路由器用 64% 的成本追平那个单模型；certified early exit 让堆叠集成省 43% 成本，且不改任何答案。
- **[LightDecision-1](https://huggingface.co/papers/2611.37375)**（34▲）：4B / 27B 的「System-1」决策模型，一次前向给可变的选项集输出概率分布；置换等变的注意力头保证换选项顺序不改概率。27B 在 GameWorld 41.33%，EmbodiedBench-Habitat 48.67%。和 DecisionReplay 同一天用「决策模型」这个词，一个造模型、一个造评测基础设施，作者不重叠。

### 世界模型与具身

- **[VideoCoS](https://huggingface.co/papers/2611.35375)**（4▲）：用 Blender 代码表示视频的世界状态，推理就是查询状态，生成就是编辑状态。三条结论：涉及显式 3D 几何操作时，可执行状态有用；需要合并多个有噪声的状态估计（如物体顺序）或需要物理真实感（手、流体、照片级）时不行；推理效果取决于**任务相关信息准不准，而不是画面多逼真**。
- **记忆三篇**：[SuperNav-1.5](https://huggingface.co/papers/2611.29912)（22▲，agent 自己维护分区占据图和地图锚定的记忆节点，可直接转成可执行路线）；[Endogenous and Exogenous Memory for WAMs](https://huggingface.co/papers/2611.35690)（6▲，目标驱动的内生记忆加捕捉意外事件的外生记忆，都用视频专家自身的信号，不加监督）；[MemoRenderer](https://huggingface.co/papers/2611.37359)（13▲，几何对齐的视觉记忆加按实例去重的持久记忆库，避免在越来越长的历史里搜索）。三篇都走「有界缓存 + 检索」的路子。
- **[EponaX](https://huggingface.co/papers/2611.35081)**（77▲，本期最高）：自动驾驶世界-动作模型，训练时预测外观、几何和语义，部署时只留轨迹通路。
- **[LeanWAM](https://huggingface.co/papers/2611.31740)**（2▲）：探针显示，未来表示可以压到几个 token，仍保留大部分动作解码性能。
- **[ALV](https://huggingface.co/papers/2611.37854)**（13▲）：人形机器人先学动作、再学语言、再学视觉。
- **[WISER-RL](https://huggingface.co/papers/2611.34043)**（19▲）：单次演示加「醒-睡」循环；扩散策略的动作分歧超过阈值时，交给冻结的 GPT 控制器。
- **[MeshAxiom](https://huggingface.co/papers/2611.36484)**（10▲）：用 60 万个 UE 低面数资产训练，按目标面数生成，让 agent 能用代码检查和编辑 3D 资产。
- **[MaLiang](https://huggingface.co/papers/2611.35782)**（6▲）：用逐像素整数图直接条件视频 DiT；游戏规则改整数图，模型负责渲染。
- **[StereoHand](https://huggingface.co/papers/2611.36203)**（1▲）：第一视角立体视频的手部动作重建。

### 生成与编辑

- **[Same Seed, Different Picture?](https://huggingface.co/papers/2611.30728)**（3▲）：少步采样丢失种子一致性，原因在采样最开始：噪声水平高于 0.9 时粗结构已经定了。做法是先在半分辨率决定构图，再在全分辨率渲染。
- **[TACO-Zero](https://huggingface.co/papers/2611.35430)**（2▲）：用冻结的单指令编辑器，零样本组合多条带参考图的视频编辑，靠交叉注意力分配目标区域。
- [FiatLux](https://huggingface.co/papers/2611.35735)（3▲，视频重打光）、[RawMoment](https://huggingface.co/papers/2611.35700)（2▲，RAW 去模糊）、[Intrinsic Layers](https://huggingface.co/papers/2611.37846)（4▲，物体编辑）：只记标题级信息。

### 与主线无关但值得一句

- **[CoSE](https://huggingface.co/papers/2611.35672)**（1▲）：适配已部署的检索编码器，同时不破坏旧索引。冻结原编码器的输出，追加一个互补通道；推理时用一个权重控制领域与通用的取舍，权重为 0 时所有旧分数原样保留。四个领域、三个种子，通用基准均值都在冻结版 4.8 个百分点以内。
- **[Data Center Constructions in the United States](https://huggingface.co/papers/2611.35260)**（0▲，单作者）：截至 2026-10，**445 个县通过了 603 项暂停令或限制**，多数在今年；**2026 年 11 月全美 42 项数据中心投票提案全部被否决**。作者收集了 2,191 个项目，与地方政策记录对齐。这些数字没有第二来源。

## 本期观察

**「增益该存在哪一层」同一天被从两个方向问。** BaseRSI 把 harness 的增益写进权重，而且被吸收的版本比原 harness 更好，因为绕过了路由误差。单次反馈部署学习那篇把「只改 harness」当对照，研究参数怎么从一条反馈里学。RoboHarness-RL 和 Maco-RL 则在固定 harness 里训练模型。三篇问的都不是「harness 重不重要」，而是「这份增益该放在哪、放进去会丢什么」。

**「判断对」和「做对」之间的缺口正在被量化。** 特权 OPD 的老师挑对回答 60.4%，但答案片段拿到正权重的只有 42.4%。CameraLog 里，给了规格后模型在标定图上会读、在自然图上不会测。答案门那篇说，门挡掉错答案不等于进来的东西有用。三处都是「上一步对了，下一步没跟着对」。

**集成只有在成员真的独立时才可靠。** DecisionReplay 里两个模型同错时 72% 选同一个错选项；DSArena 里人和 LLM 裁判各自偏好不同的表面特征。多个评估者或模型取交集，前提是它们的错误不相关，不同厂商的模型不会自动满足这一点。

## 留给后续的问题

1. BaseRSI 的外循环提议者如果换成**改进后的模型**，第三代、第四代还能提出被接受的条目吗？这才是递归自我改进的复利那一环，论文没测。
2. BaseRSI 用「线性注意力补丁消掉多少 KL」决定写入位置，在没有线性注意力层的纯 full-attention 模型上怎么用？Gemma-4-31B 那组的结果是关键，数字没读到。
3. 特权 OPD 的「可达 → 投影 → 兼容」三步，在 agent 的多步工具调用上，「答案片段」该怎么定义？
4. DecisionReplay 的「72% 同错」是在选择题上测的，开放生成任务上多模型错误的相关性有多高？
5. Data Center 那篇的「42 项投票全否」需要第二来源核实。

## 参考文献

| arXiv | 标题 |
|---|---|
| 2611.35081 | [EponaX: Recipes for Training and Deploying World-Action Models in the Real World](https://huggingface.co/papers/2611.35081) |
| 2611.24578 | [BaseRSI: Recursive Self-Improvement of a Base Vision-Language Model via Training-Free Harness Internalization](https://huggingface.co/papers/2611.24578) |
| 2611.36088 | [LongWM-Bench: Benchmarking Persistent and Navigable Worlds over Long-Horizon Interaction](https://huggingface.co/papers/2611.36088) |
| 2611.32172 | [MediaStormBench-CameraLog: Can Multimodal Models Identify a Camera's Log Curve?](https://huggingface.co/papers/2611.32172) |
| 2611.37375 | [LightDecision-1: An Open-Vocabulary Probabilistic Multimodal Decision Model](https://huggingface.co/papers/2611.37375) |
| 2611.34703 | [Maco-RL: Scaling Agent Capabilities with Mixed-Task Reinforcement Learning](https://huggingface.co/papers/2611.34703) |
| 2611.29912 | [SuperNav-1.5: Structured Spatial Memory For Agentic Navigation Systems](https://huggingface.co/papers/2611.29912) |
| 2611.36564 | [LEAP: Lean as Policy for Verifiable Robot Control](https://huggingface.co/papers/2611.36564) |
| 2611.34043 | [WISER-RL: A Wake-Sleep Learning Mechanism for Robot Reinforcement Learning from One Demonstration](https://huggingface.co/papers/2611.34043) |
| 2611.37854 | [ALV: Advancing Whole-Body Intelligence in Reverse, from Action to Language to Vision](https://huggingface.co/papers/2611.37854) |
| 2611.37359 | [MemoRenderer: Code-Driven Generative World Rendering with Geometry-Aligned Memory](https://huggingface.co/papers/2611.37359) |
| 2611.35765 | [Agent Learning from Single-Feedback Deployment Experience](https://huggingface.co/papers/2611.35765) |
| 2611.36826 | [More Informed Teachers, Less Reliable Supervision: An Empirical Analysis of Privileged On-Policy Distillation for Retrieval-Augmented Generation](https://huggingface.co/papers/2611.36826) |
| 2611.32016 | [RoboHarness-RL: Agentic Reinforcement Learning for VLM-Based Robot Manipulation](https://huggingface.co/papers/2611.32016) |
| 2611.36484 | [MeshAxiom: An Agent-Native 3D Foundation Stack for Programmable Worlds](https://huggingface.co/papers/2611.36484) |
| 2611.35782 | [MaLiang: Painting Playable Game Worlds from Numbers](https://huggingface.co/papers/2611.35782) |
| 2611.35690 | [Endogenous and Exogenous Memory for World Action Models](https://huggingface.co/papers/2611.35690) |
| 2611.37846 | [Intrinsic Layers: Unifying Amodal Layering and Intrinsic Decomposition for Object Editing and Cross-Scene Reinsertion](https://huggingface.co/papers/2611.37846) |
| 2611.35375 | [VideoCoS: When Do Executable World States Help Video Reasoning and Generation?](https://huggingface.co/papers/2611.35375) |
| 2611.34920 | [μ-Bench: Benchmarking Multi-User Task Completion in Shared Interaction Voice Agents](https://huggingface.co/papers/2611.34920) |
| 2611.35735 | [FiatLux: Video Relighting with Lightgrams and Reciprocal Illumination Learning](https://huggingface.co/papers/2611.35735) |
| 2611.30728 | [Same Seed, Different Picture? Deciding Early at Low Resolution for Seed-Faithful Few-Step Flow Sampling](https://huggingface.co/papers/2611.30728) |
| 2611.36888 | [DSArena: Evaluating LLMs as Data Science Agents through Human Preferences](https://huggingface.co/papers/2611.36888) |
| 2611.35700 | [RawMoment: Recovering the Sharp Moment via Generative RAW-to-RGB Deblurring](https://huggingface.co/papers/2611.35700) |
| 2611.35430 | [TACO-Zero: Zero-Shot Multi-Reference Compositional Video Editing](https://huggingface.co/papers/2611.35430) |
| 2611.35051 | [Measuring Answer-Gate Selection in Multimodal Self-Training: Held-Out Accuracy on Generated Counting Tasks](https://huggingface.co/papers/2611.35051) |
| 2611.31740 | [LeanWAM: Learning Latent World Action Models from Frozen Video Models](https://huggingface.co/papers/2611.31740) |
| 2611.25214 | [Steering Automated Scientific Discovery via Audited Epistemic Exploration](https://huggingface.co/papers/2611.25214) |
| 2611.36203 | [StereoHand: Geometry-Aware Hand Motion Reconstruction from Egocentric Stereo Videos](https://huggingface.co/papers/2611.36203) |
| 2611.35672 | [You CAN Teach an Old Model New Tricks: Domain Adaptation via Complementary Subspace Expansion](https://huggingface.co/papers/2611.35672) |
| 2611.32660 | [Bathys: Advancing Deep Search Agents](https://huggingface.co/papers/2611.32660) |
| 2611.35260 | [Data Center Constructions in the United States: When and How does Local Resistance Succeed?](https://huggingface.co/papers/2611.35260) |
| 2611.34627 | [DecisionReplay: A Corpus and Offline Simulator for Ensembling Decision Models](https://huggingface.co/papers/2611.34627) |

<details><summary>运行记录（抓取与核验）</summary>

#### 运行信息

> **类型**：当日首跑（07:57 UTC systemd `digest-hf-am`，周一）。上一份是 [[2026-11-29-hf-daily-papers-nov29b]]（11-29 17:41）。
> **读取时刻**：11-30 07:58 UTC，快照 `~/fetch-cache/hf53/`（五个桶 mtime 均 07:58）；基线 `~/fetch-cache/hf52/`（mtime 11-29 17:42）。
> cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。`runlog check` 报的 11-24 hf NO RUN 已被 11-25 那份的窗口覆盖。今天按正常日更处理。

#### 桶读数（id 集合差）

| 桶 | 11-29 17:42 | 11-30 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-26 | 60 | 60 | 0 | 0 |
| 11-27 | 22 | 22 | 0 | 0 |
| 11-28（周六） | `[]` | `[]` | — | — |
| 11-29（周日） | `[]` | `[]` | — | — |
| **11-30（周一）** | —（未取） | **33** | 33 | — |

11-25 桶按五桶惯例滑出窗口（没有重取，不算消失）。窗口唯一 **115** 篇，跨桶移动 0。共有的 82 篇 upvote 24 涨 / 0 跌 / 58 平，单调非减。拉 12-01 返回错误对象（声称上限是 11-29，却能取到 11-30 的 33 篇，上限提示照旧滞后）。

#### 抓取前写下的预测

写在 `hf53/_prediction.txt`，和 `curl` 在同一条 shell 命令里、排在它前面（文件 mtime 与快照相同，都是 07:58）：

> 11-30 桶点 12、区间 [2,40]；两个周末桶 [0,3]；A 点 13、区间 [2,45]；11-26~29 消失 0–1。怎样算错：11-30 >40 或 <2、任一周末桶 >3、A >45、消失 ≥2。

**实测**：11-30 桶 33、周末桶 0 / 0、A = 33、消失 0。可证伪的四条都没破，但两个点估计都偏低（12 vs 33）。我的点估计参照的是 09-08 那个周一 07:11 的 4 篇，而那天前一天是劳动节；周一早上这个时刻的历史读数太少，点估计没有依据，区间是对的。

33 篇的 arXiv 日期分布是 11-18 ~ 11-27，**没有一篇是 11-30 当天** —— 周一桶装的是周末两天积压的事后策展加上周日晚（美东）那批公告，不是「当天投稿」。与感恩节周那几次「增量全是事后策展」同形。

#### 去重

- **A**（相对 `hf52` 新出现的 id）＝ **33**
- **B**（不在最近 8 份 digest 已引用 id 里）＝ **33**
- **B − A ＝ 0**，A∖B ＝ 0

`A = B` 的成因是 **①**：两个窗口在 11-26 / 11-27 两个桶上重叠，而这两个桶的全部 82 篇已被之前几份逐条引用（昨晚那份把残留清空了）。所以这个相等确实携带「上一份覆盖率 100%」的信息，不是桶不重叠造成的。新增的 33 篇恰好就是周一桶。

因为总量只有 33 篇，本份**全部列出、全部入库**。

#### 项目 / 单位聚合

33 篇里作者交集只有两对：

- **LongWM-Bench 与 Maco-RL** 共享 Zhaoxiang Zhang；两篇主题与其余作者都不重叠，按一位共同作者记，不合并成一个项目。
- **MediaStormBench-CameraLog 与 Bathys** 共享 Ming Ma。CameraLog 是影视调色基准、Bathys 是深度搜索 agent，主题无关，同样只记共同作者。

其余 29 篇作者零交集。下面说「同窗 N 篇」时按约 31 个独立单位理解。

#### 原总览表的 arXiv 日期列

2611.35081 11-25；2611.24578 11-18；2611.36088 11-26；2611.32172 11-24；2611.37375 11-27；2611.34703 11-26；2611.29912 11-24；2611.36564 11-26；2611.34043 11-25；2611.37854 11-27；2611.37359 11-27；2611.35765 11-26；2611.36826 11-27；2611.32016 11-24；2611.36484 11-26；2611.35782 11-26；2611.35690 11-26；2611.37846 11-27；2611.35375 11-26；2611.34920 11-25；2611.35735 11-26；2611.30728 11-23；2611.36888 11-27；2611.35700 11-26；2611.35430 11-26；2611.35051 11-25；2611.31740 11-24；2611.25214 11-22；2611.36203 11-26；2611.35672 11-26；2611.32660 11-24；2611.35260 11-25；2611.34627 11-25

#### 全文来源

- BaseRSI：arXiv 11-18 提交，在 HF 挂了 12 天才进桶。全文取自 arXiv HTML（HF `.md` 端点返回的是 55,772 字节的 HTML 外壳；去标签时保留了 MathML `alttext`，数字密度 7.4%）。
- More Informed Teachers：HF `.md` 端点给了 108KB 真内容。

#### 原笔记中的关联（与旧笔记和其他来源的对照）

- BaseRSI「被吸收进权重的版本比原 harness 更好」被原笔记视为对「harness 被吸收进权重」（Latent Space 08-22 那篇的预测）的一个可测机制。
- BaseRSI 的「两步叠加」被原笔记记为「RSI 有没有人报第二圈」这条追踪了三个月的问题的一个两步读数，但「改进本身变得更会改进」一环没被测。
- BaseRSI 的空编辑对照对应 09-08 那篇 OPD 综述提醒的「Qwen 上随机信号也能涨分」。
- 特权 OPD 一篇接 09-08 综述 `One Symptom, Three Levers` 整理过的「特权信息让 OPD 变坏」：DAPD 的信息不对称、SMRC-SD 的状态错配、PMI 机制（老师条件在解上，就奖励解已蕴含的 token、惩罚 deliberation token）、ATESD 的老师侧曝光错配。本篇是 PMI 那一支在 RAG 上的实测。原笔记以前把这类失效都记成「教师被污染」。
- 「判断对了与更新对了」与 11-26 那份的 RLVB「陈述与动作脱节」同形。
- CameraLog「拿掉正确选项」与 11-26 的换视频、11-29 的 EEGJev 固定录音换问题同属反事实探针。
- Answer-Gate 与 BaseRSI 的验收测试是同一问题的两端（BaseRSI 门很严，269 选 2）。
- μ-Bench 接「谁授权了这个动作」那条线。
- RoboHarness-RL 与 ClawGym II（08-18）「固定 harness 训模型去用好它」同侧。
- LEAP 的「the check covers only what the family states」与 StateM 那条根本边界（闸门抓不到没人想到要写的那一条）同一句话；是「把主张卡在可机械检查的证据上」在机器人动作上的版本。
- Single-Feedback 一篇与 BaseRSI 同日从相反方向问增益住在 harness 还是权重里。
- EpiCompass 的第三个失效与 08-31 False Frontiers、11-26 RLVB 的「照自己的 belief 行动」同一族。
- LongWM-Bench：又一个「单指标看不出、拆维度才看得出」的基准。
- 记忆三篇：「有界缓存 + 检索」收敛方向又多三个实例。
- VideoCoS：「什么时候该用可执行表示」第一次有了按任务类型分的答案。
- DecisionReplay 是对「多个独立视角的交集比单一可优化标量可靠」的重要限定：视角必须真的独立。
- CoSE：「只做对强基线的有界修改」在检索侧的又一个实现，把「回退」做成了推理时参数。
- Data Center 一篇与 tech-blogs / Reddit 侧记的公众情绪转向、数据中心选址成为信息行动目标是同一件事的结构化数据。

#### 参考文献表格式

原表为 `| # | Label | arXiv |`，其中 EpiCompass 与 CoSE 两行 label 与真实标题不符（核验 ② 报 2）。改写时按快照 `hf53` 里的真实英文标题重建为 `| arXiv | 标题 |`。

</details>
