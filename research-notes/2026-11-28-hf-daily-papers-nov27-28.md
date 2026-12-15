# HF 每日论文 · 11 月 27–28 日：推理链里编了又收回的假事实，照样被训进了权重

> 本份覆盖 11-27 隔夜补进和 11-28（周六）窗口里的 18 篇论文：2 篇新进，16 篇是前几天窗口里还没写过、按主题补选的。上一份见 [[2026-11-27-hf-daily-papers-nov27b]]。

## 今天看什么

- **只看最终答案的强化学习，会把推理过程中编造的假事实一起奖励进模型。** [LLMs Memorize Their Own Hallucinations During Post-Training](https://huggingface.co/papers/2611.26863)（Cornell）在 6 个模型上都测到了；更麻烦的是，推理里「提出又收回」的假事实，被记住的程度和没收回的一样。**最值得读。**
- **超长视频问答，最简单的记忆反而最好。** [VideoJSON](https://huggingface.co/papers/2611.28167) 每分钟只存一条 JSON，让 coding agent 自己写程序搜索，胜过专门搭的多层图记忆；而且模型越强，优势越大。
- **agent 写对了诊断，不代表会改变行动。** [Measuring and Teaching Language Model Agents to Act on Delayed Consequences](https://huggingface.co/papers/2611.28158) 的 90 天批发经营模拟里，16 个前沿模型只有 3 个跑赢一条固定采购规则。
- **学出来的评估器也会「考试泄题」。** [Do learned image captioning metrics generalize?](https://huggingface.co/papers/2611.30488) 发现一个图像描述评分模型的训练集里，包含另一个基准约三分之二的测试样本。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [DAWIN](https://huggingface.co/papers/2611.30025) | 用阻尼波构造的连续时间神经元，可替换常规网络层 | 1 |
| 2 | [LayoutRecall](https://huggingface.co/papers/2611.33885) | 多轮 3D 布局编辑中保住物体外观 | 3 |
| 3 | [VideoJSON](https://huggingface.co/papers/2611.28167) | 每分钟一条 JSON + agent 自己写搜索，超长视频问答胜过图记忆 | 8 |
| 4 | [LLMs Memorize Their Own Hallucinations](https://huggingface.co/papers/2611.26863) | 结果奖励把推理链里的假事实训进权重 | 6 |
| 5 | [精确整数推理（tritify）](https://huggingface.co/papers/2611.13730) | 全程整数算术，跨硬件、跨机器输出逐位相同 | 3 |
| 6 | [Embodied-Harness](https://huggingface.co/papers/2611.27689) | 机器人 agent 不改参数，靠反思写出操作指引来自我改进 | 8 |
| 7 | [ReWeave](https://huggingface.co/papers/2611.31053) | 机器人 harness 与任务结构一起优化，从失败试验里找回进度 | 3 |
| 8 | [Feedback Shortcut](https://huggingface.co/papers/2611.28227) | 让「顶层状态回灌」类 Transformer 也能用投机解码 | 5 |
| 9 | [Attention Process Reward Model](https://huggingface.co/papers/2611.30627) | 读模型内部注意力给推理过程打分的奖励模型 | 5 |
| 10 | [LUCID](https://huggingface.co/papers/2611.31595) | 用少量专家标注校准 LLM 评分员的系统偏差 | 3 |
| 11 | [延迟后果（SMB Bench）](https://huggingface.co/papers/2611.28158) | 90 天经营模拟，测 agent 能否根据延迟后果调整行动 | 3 |
| 12 | [GUI 训练环境要多完整](https://huggingface.co/papers/2611.23946) | 拆开奖励、数据、功能三种覆盖分别测对 GUI agent 的影响 | 3 |
| 13 | [Can an Agent Trust Its Own Zoom?](https://huggingface.co/papers/2611.29150) | 病理切片上验证 agent 放大看到的图是否来自声称的位置 | 4 |
| 14 | [图像描述指标审计](https://huggingface.co/papers/2611.30488) | 学习型 captioning 指标的训练集与测试集大量重复 | 4 |
| 15 | [MORSE](https://huggingface.co/papers/2611.30011) | 自动研究流式视频的记忆设计 | 4 |
| 16 | [KernelShift](https://huggingface.co/papers/2611.29590) | 按 Arm 指令集代际测 agent 写高性能 kernel 的能力 | 4 |
| 17 | [Puzzling-Bench](https://huggingface.co/papers/2611.34331) | 23,777 道人写谜题，模型失败高度相关 | 4 |
| 18 | [Hindsight Twins](https://huggingface.co/papers/2611.31048) | 文生图自蒸馏只学「修正」，不学顺带的重写 | 5 |

## 精读 1：模型会记住自己编的假事实（LLMs Memorize Their Own Hallucinations During Post-Training，Cornell，6▲）

**一句话**：作者在 6 个模型上证明，只看最终答案的强化学习，会把推理链里出现的假事实一起强化进权重；即使推理里已经收回了那条假事实也一样。

**它要解决什么问题**：现在的推理型后训练配方是为数学和代码设计的：只按最终答案给奖励（结果奖励）、鼓励长推理链、鼓励「先提假设再回溯」。数「raspberry 里有几个 r」时，先错再改是有用的。但同一套配方被搬到知识问答上：问「最高的山是哪座」，推理链里可能先冒出「珠峰在亚利桑那，约 3000 米」，再改口，最后答对。GRPO（一种常用的组内比较强化学习算法）只看最终答案，这整条推理链都拿到正奖励。

![图 1：推理型训练配方把知识题推理链里的假事实奖励进权重](2026-11-28-hf-daily-papers-nov27-28/hallu-mem-fig1.png)
*这张图看什么：左边数字母时「先错再改」有用；右边同一个模板用在地理题上，推理链里的假事实（珠峰在亚利桑那）随正确答案一起被奖励，之后用选择题问模型，它更倾向选「位于亚利桑那」。*

**怎么做的**：

1. **抽出假事实。** 每道训练题随机取一条答对的推理，用 GPT-4.1-mini 从中抽出一条假事实（对照原文或检索网页判定）。这组叫 HalluSet-train。
2. **设对照组。** 从不参与训练的题上用同样方法抽一组（HalluSet-heldout），用来扣掉「训练让输出分布变尖」这类和奖励无关的影响。
3. **测记忆程度。** 每条假事实改写成四选一题（正确选项就是那条假事实），在强化学习过程中 8 个等距的检查点上测。记忆分数＝「这条假事实出现之后，模型平均多大概率选它」减去「出现之前的概率」。作者明确说选择题不等于自由生成时会说出来，所以只看变化量和与对照组的差。
4. **范围**：Qwen3-4B/8B/14B/30B-A3B、Olmo-3-7B-Think、OLMoE-1B-7B 共 6 个模型；QuALITY（闭卷阅读理解）和 TriviaQA（开放知识问答）两个数据集，各 3,609 道训练题，GRPO 训一个 epoch，默认不加 KL 约束。

**结果**（原文 Table 1 节选，记忆分数，越低越好）：

| 模型 | QuALITY 训练题 | QuALITY 对照 | TriviaQA 训练题 | TriviaQA 对照 |
|---|---|---|---|---|
| Qwen3-8B | 6.14 | 0.24 | 3.71 | −0.76 |
| Qwen3-30B-A3B | 4.44 | 0.56 | 3.77 | −0.23 |
| OLMoE-1B-7B | 6.88 | 0.55 | 5.58 | 0.14 |
| 6 个模型平均 | 5.66 | 0.47 | 4.01 | −0.13 |

训练题上的分数比对照组高 3.5–6.3 点，对照组接近 0，说明记住假事实确实是奖励造成的，而不是训练的一般副作用。另外几个数字：

- 推理句子里有 **25–55% 含假事实**（QuALITY 43.8–54.9%，TriviaQA 26.9–46.2%）。
- 假事实被强化后，模型选「以上都不是」的概率平均降 7.23%；Qwen3-30B-A3B 在 QuALITY 上从 41.59% 降到 23.95%。也就是模型更不愿意承认「这些都不对」。
- 加 KL 约束（系数 0.001）只让记忆分数平均降 0.52 点，帮助不大。
- **回溯不救**：TriviaQA 上「提出又收回」的假事实与「没收回」的，记忆分数只差 −0.18 到 +0.08 点。原文：「models memorize a hallucination just as strongly after retracting it as when they leave it uncorrected」。
- **越难的题越伤**：答对的推理越少，记忆分数越高。作者的解释是 GRPO 在组内归一化，答对的越少，每条答对推理的奖励权重越大，里面的假事实被强化得越狠。

**要打折扣的地方**：

- 抽假事实、判真假、出选择题干扰项都靠 GPT-4.1-mini，它的判错率没报，而记忆分数完全依赖这一步。
- 选择题测的不是自由生成；对数概率那条证据只在图里给了趋势，笔记没拿到具体数值。
- Table 1 只有单值，没看到种子数或置信区间。方向很稳定，但量级的不确定性不清楚。
- 最大只到 30B-A3B、只训一个 epoch。论文讨论了过程奖励和事实核查作为对策，但没做实验。

**对我们有什么用**：两点。第一，用推理型配方训知识类任务时，结果奖励会奖励答案以外的东西，需要额外检查推理链的事实性。第二，「看推理链里有没有自我纠正」不是可靠的监控手段：文本里已经纠正了，权重里还留着错误。

## 精读 2：VideoJSON，最简单的记忆赢过专门搭的记忆图（VideoJSON，UBC / 台中教育大学 / UCSD，8▲）

**一句话**：VideoJSON 把超长视频每 60 秒存成一条结构化 JSON，再让 coding agent 自己写程序去搜，在几个超长视频问答基准上胜过专门设计的多层图数据库记忆。

**它要解决什么问题**：问一段几周甚至一个月长的第一人称视频「我上周二在哪见过钥匙」，需要某种记忆。此前的方法（如 MAGIC-Video）建复杂的多层图：按不同时间粒度的片段、实体、语义三元组、视觉片段分别索引。问题是这种结构把「哪种搜索好写」提前定死了。

**怎么做的**：

1. **索引**：视觉语言模型 Qwen-3.8-Flash-Next 读每秒 1 帧和语音转写，把每 60 秒视频写成一条 JSON，字段有描述、事件、实体、地点、动作、关系、意外、转写、屏幕文字、情绪、解释。不建小时级或天级的层次，也不建实体表。
2. **查询**：只给两个工具。`exec` 跑程序返回输出；`exec_qa` 跑程序后把输出交给另一次问答调用、只返回答案。代码在只读挂载记录的 Docker 容器里跑，每题最多 30 次模型调用，默认不能看原始视频。

![图 1：VideoJSON 与 MAGIC-Video 的索引流水线与结构对比](2026-11-28-hf-daily-papers-nov27-28/videojson-fig1-index.png)
*这张图看什么：上半是 MAGIC-Video 的多阶段图数据库（多粒度片段、实体、三元组、视觉片段），下半是 VideoJSON 每分钟一条 JSON、查询时 agent 写 Python/Bash 去搜。对比的重点是下半部分的结构少了多少。*

**结果**（原文 Table 1 节选；EgoLifeQA 用 A1_JAKE 子集；Week/Day/Month 是不同时长的视频问答）：

| 方法 | 模型 | EgoLifeQA | Week | Day | Month |
|---|---|---|---|---|---|
| MAGIC-Video（作者重跑） | Qwen-3.5-Flash | 68.6 | 26.25 | – | – |
| VideoJSON | Qwen-3.5-Flash | 65.8 | 41.50 | 34.75 | 33.15 |
| MAGIC-Video（作者重跑） | DeepSeek V4.1 Flash | 70.4 | 35.00 | – | – |
| VideoJSON | DeepSeek V4.1 Flash | **77.4** | **59.75** | **64.75** | **48.39** |

几点解读：

- **换强模型后差距拉大。** 从 Qwen-3.5-Flash 换到 DeepSeek，VideoJSON 平均涨 11.58 分，MAGIC-Video 最多涨 5.50 分。但调高推理强度（从 low 到 max），VideoJSON 只在 1.6 分内变动。它吃的是模型写代码的能力，而不是想得更久，所以这类任务上推理档位可以压低省钱。
- **摘要说得略满。** 摘要和结论说「四个策略模型下都胜过 MAGIC-Video」，但上表里 Qwen-3.5-Flash 下，EgoLifeQA 是 65.8 低于 68.6。这句话对三数据集平均成立，逐个数据集并不都成立。
- **消融实验说明真正起作用的是两件事**（原文 Table 3，DeepSeek，每数据集 200 题）：一是 agent 自己写搜索。只给一个 BM25 关键词检索工具时，EgoLifeQA 从 79.00 掉到 64.50，每题成本还从 1.52 美分升到 2.61 美分。二是结构化字段。只留文字描述时，Week 掉 7.75 分。往上加小时级摘要、决策 API 都在 ±1.5 分内；加原始视频访问让 Month 涨 4.25 分，但成本翻倍多。用 MAGIC 的图索引配 VideoJSON 的 agent，Day 掉到 27.00。
- **成本取决于缓存。** 每题 1.52 美分，其中 89.7% 的 token 是缓存输入，这个价格假设前缀缓存完美命中。缓存失效时成本会高得多。

**要打折扣的地方**：

- MAGIC-Video 的 DeepSeek 结果是作者自己重跑的单次结果；而 VideoJSON 自己报了五次重跑（标准差最大 2.71）。
- Month 用的是验证集，没有测试集。
- 只测了问答对不对，没检查答案里引用的片段编号是否真的支撑答案。89.2% 的代码会读这个编号，正好可以做这项检查。
- SFT 实验里，Day 的提升 +3.25 的 95% 置信区间是 [−3.00, 9.50]，跨零，即不显著；摘要只写了「最高 8.25」。

**对我们有什么用**：设计 agent 记忆时，作者的原则可以直接参考：「put effort into what each record contains and let the model write the search」。与其预先搭复杂的索引结构，不如把每条记录的字段做好，让模型自己写检索；模型越强，这样做越划算。

## 其余论文

**agent 的「外挂」：harness 与记忆怎么组织**

harness 指包在模型外面的那层程序：工具、记忆、提示、流程控制。今天有三篇和 VideoJSON 讨论同一件事。

- **[MORSE](https://huggingface.co/papers/2611.30011)**：流式视频在固定帧预算下要当场决定留什么。它自动改进 harness 的方式是：把失败轨迹按原因聚类，再去论文、model card、代码里搜可借用的方法；新版本先比准确率、再在容差内比速度。OVO-Bench 上 Qwen3-VL-8B 平均 0.30 秒、75.1%，比同骨干次优方案高 3.1 个百分点。
- **[Embodied-Harness](https://huggingface.co/papers/2611.27689)**：机器人 agent 不改参数，执行者负责做，反思者把执行证据写成可复用的操作指引，存进分层记忆。RoboTwin 2.0 / RoboSPA / RMBench 分别 82.4% / 76.7% / 94.4%，真机三任务 96.7%。摘要没给基线对比和重复次数。
- **[ReWeave](https://huggingface.co/papers/2611.31053)**：把 harness 和「从交互中长出来的任务结构」一起优化；任务结构更新后，用新的理解重新评判旧试验，于是在 159 次失败试验里认出 89% 其实有保留进度。这说明简单的成功/失败标签会把大部分有用信号判成 0。LIBERO-PRO 留出集 89.00% → 98.75%，RoboDojo 25.50% → 58.25%。

**训练里的奖励与幻觉**

- **[Attention Process Reward Model](https://huggingface.co/papers/2611.30627)**：约 4,600 万参数的过程奖励模型，读模型的隐藏状态和注意力图（而不是文字）给推理过程打分，因为文字上一样好的推理，内部可能完全不同。接到现有 RL 方法上 pass@8 平均 +2.88%。需要注意：用内部信号当奖励，模型会被训练得去迎合它，这个信号以后就不再适合拿来做监控，摘要没讨论这一点。
- **[Hindsight Twins](https://huggingface.co/papers/2611.31048)**：文生图模型自我蒸馏时，评审改写的 prompt 往往重写整个场景，模型把「修正」和「顺带加的灯光布景」一起学了。HinT 把修订模板填两次（一次填意图、一次填观察到的错误），只学两者的差。12 轮自训练持续改进，而对比方法衰退。

**评测本身可不可信**

- **[Do learned image captioning metrics generalize?](https://huggingface.co/papers/2611.30488)**：逐像素比对后发现，Spica 训练集包含约三分之二的 Polaris 测试集，连人类评分都一模一样。重复样本带来的提升只出现在重复样本上；三个学习型指标在新测试集上排不出一致的顺序，在冻结特征上做个岭回归就能追平。作者建议：只用没见过测试样本的模型排名，并分开报「找出最差描述」和「给其余排序」两部分。
- **[LUCID](https://huggingface.co/papers/2611.31595)**：便宜的 LLM 评分员给推理步骤打分有系统偏差。用一小份专家标注把偏差总结成文字、提示评分员重评。GPT-5-mini 在 PRM800K 上原本偏严，校准误差 7.8 → 0.9 个百分点，误报减半，错误步骤检测 F1 +32%。作者主动说明边界：这只是移动了判断阈值，不提升区分能力，所以对已经校准好的评分员会跳过。
- **[Puzzling-Bench](https://huggingface.co/papers/2611.34331)**：Puzzling Stack Exchange 2014–2026 年的 23,777 道谜题，其中 254 题晚于多数模型的训练截止日，用来查污染。最好的 GPT-6.1 在共享 255 题上 74.8%。模型的失败高度相关：第二名在集成里只多贡献 1 题，但九个模型里只要有一个答对就算对的话能到 91%。
- **[How Complete Must an Environment Be to Train a Capable GUI Agent?](https://huggingface.co/papers/2611.23946)**：把 GUI 训练环境拆成奖励、数据、功能三种覆盖分别调。只奖励一条参考路径的验证器让成功率降 10.53 点。删掉任务用不到的功能看似从 51.61% 升到 56.13%，但作者自己查出这个提升全在没被改动的任务上，换成每个 episode 等权就反转了。原因是按长度加权时强化了绕远路的成功。真正要保住的是奖励和数据的完整覆盖。

**可验证、可复现的推理**

- **[精确整数推理（tritify）](https://huggingface.co/papers/2611.13730)**：整条推理路径用精确整数算术（浮点只留在离线量化和验证参照里），于是跨硬件输出逐位相同。GLM-4.5-Air（427 GB 整数码）拆到三台各自放不下它的机器上跑，结果和单机参照逐位相同。由此可做「可验证的分布式推理」：不受信的服务器负责跑，用开源程序重算并比对字节。作者明确不声称加速，也不保证对付不诚实的服务器；速度代价没报。
- **[Feedback Shortcut](https://huggingface.co/papers/2611.28227)**：把顶层隐藏状态回灌到下一位置输入的 Transformer，原本没法用投机解码（验证草稿需要前一位置的真实顶层状态）。作者用一个轻量投影做替身，并在下一次验证时顺带重评。135M / 780M 模型上解码快 2.4–2.8 倍，质量差距小于 10⁻⁴ bpb，训练算力只多 2%。规模只到 780M。

**agent 在时间上的失效**

- **[Measuring and Teaching Language Model Agents to Act on Delayed Consequences](https://huggingface.co/papers/2611.28158)**（SMB Bench）：90 天批发经营模拟器，18 个因果配对任务，859 条前沿模型轨迹。16 个前沿模型只有 3 个跑赢一条固定采购规则。模型常在笔记里写下正确诊断，却没及时调整采购，所以「诊断问题、改变行为、改善生意」是三件分开的事。用它训练 Qwen3.8-27B 后，更能信守对客户的承诺、严重亏损的季度变少，但利润提升仍不确定。对交易 agent 评估（见 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]]）的含义：笔记里写对了，不能当成策略会照做的证据。
- **[KernelShift](https://huggingface.co/papers/2611.29590)**：99 个来自 ncnn、llama.cpp、KleidiAI 等的真实 kernel，按 Arm 指令集 Neon → SVE → SVE2 → SME2 逐代测 agent 的优化能力。成熟指令集上 agent 比自动向量化快 2.4–19.8 倍，但只到 Arm 手写库 KleidiAI 的 0.70 倍；在 SME2 矩阵指令这种新编程模型上还不能可靠适应。按硬件代际排，等于把模型训练之后才出现的东西做成了测试维度。

**证据溯源**

- **[Can an Agent Trust Its Own Zoom?](https://huggingface.co/papers/2611.29150)**：病理全切片上，agent 放大看到的图不一定来自它声称的位置。作者做了 306 万例的基准 PyraFault 和验证器 ZoomTrace：先不看 agent 的说法、独立估计图来自哪里，再去比对。AUPRC 0.969，对比方法 0.789。接进 agent 后减少了被污染的观察，但下游准确率提升取决于具体 agent 和阈值。

**其他**

- **[DAWIN](https://huggingface.co/papers/2611.30025)**：一种连续时间神经元，可替换 MLP、Transformer、GNN 的层；11 个参数匹配任务里 9 个胜过 Neural CDE。一个便宜的检查值得借鉴：把时间间隔打乱后误差升 58–77%，说明模型确实用了时间信息。「最高 2,630 倍加速」是相对作者自己的串行实现。
- **[LayoutRecall](https://huggingface.co/papers/2611.33885)**：多轮 3D 布局编辑时，把物体外观存到 3D 框表面上，从新视角取回，保证改多轮后外观不变；配新基准 LayoutLoop。

## 本期观察

**「组件越多越好」被三篇从不同方向否掉。** VideoJSON 里加小时摘要、决策 API 都不加分，起作用的是结构化字段和让模型自己写搜索；GUI 环境那篇里，「删功能变好」其实是加权方式的副作用；ReWeave 把 72 个专家单元合并成 44 组共享 harness。共同的做法是先问哪个组件真正承重，而不是默认往上叠。

**学出来的评估器开始被当作模型来审计。** 图像描述指标被查出训练集和测试集重复了三分之二；LUCID 校准评分员时说清了「只移阈值、不提升区分能力」；Puzzling-Bench 检查了三个裁判之间的一致性。评估器本身是学出来的，就要像模型一样查污染、分项报告。

**「说对了」不等于「做对了」，今天在两个层面出现。** 经营模拟里，agent 在笔记里写对诊断却不改采购；幻觉记忆那篇里，推理文本已经收回假事实，权重里却记住了。一个在 agent 行为层，一个在训练层。

## 留给后续的问题

1. VideoJSON 答案里引用的片段，有多大比例真的支撑答案？这项检查不需要人工标注就能跑。
2. 幻觉记忆那篇的抽取裁判判错率是多少？如果给推理中「收回」的假事实也加惩罚，对数学有用的回溯习惯会不会一起被训没？
3. tritify 的速度代价是多少？这决定它是诊断工具还是能部署的方案。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2611.30025](https://huggingface.co/papers/2611.30025) | Damped Atomic Wave Integration Neurons (DAWIN): A Universal Primitive for Continuous-Time Spatiotemporal Learning |
| [2611.33885](https://huggingface.co/papers/2611.33885) | LayoutRecall: Preserving Appearance in Multi-Round 3D Layout-Controlled Image Editing |
| [2611.28167](https://huggingface.co/papers/2611.28167) | VideoJSON: A Minimal Harness Beats Purpose-Built Memory for Ultra-Long Video Understanding |
| [2611.26863](https://huggingface.co/papers/2611.26863) | LLMs Memorize Their Own Hallucinations During Post-Training |
| [2611.13730](https://huggingface.co/papers/2611.13730) | Deterministic, Reproducible Inference in Exact Integer Arithmetic, and Verifiable Distributed Inference as Its Consequence |
| [2611.27689](https://huggingface.co/papers/2611.27689) | Embodied-Harness: Towards Recursive Self-Improvement for Robotic Manipulation |
| [2611.31053](https://huggingface.co/papers/2611.31053) | ReWeave: Emergent Physical Task Topologies for Embodied Harness Optimization and Cross-Task Meta-Distillation |
| [2611.28227](https://huggingface.co/papers/2611.28227) | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers |
| [2611.30627](https://huggingface.co/papers/2611.30627) | From Rewarding What Models Say to How They Think: Attention Process Reward Model for LLM Reinforcement Learning |
| [2611.31595](https://huggingface.co/papers/2611.31595) | LUCID: Statistically Grounded Self-Correction for LLM Reasoning Evaluation |
| [2611.28158](https://huggingface.co/papers/2611.28158) | Measuring and Teaching Language Model Agents to Act on Delayed Consequences |
| [2611.23946](https://huggingface.co/papers/2611.23946) | How Complete Must an Environment Be to Train a Capable GUI Agent? |
| [2611.29150](https://huggingface.co/papers/2611.29150) | Can an Agent Trust Its Own Zoom? Cross-Magnification Provenance Verification for Whole-Slide Images |
| [2611.30488](https://huggingface.co/papers/2611.30488) | Do learned image captioning metrics generalize? Auditing duplicated samples in human-judgment benchmarks |
| [2611.30011](https://huggingface.co/papers/2611.30011) | MORSE: Optimizing Streaming Memory Design via Open-World Auto-Research |
| [2611.29590](https://huggingface.co/papers/2611.29590) | KernelShift: Benchmarking Kernel Optimization Across Evolving Hardware |
| [2611.34331](https://huggingface.co/papers/2611.34331) | Puzzling-Bench: Evaluating Language Models on 23,777 Human-Written Puzzles with Community-Verified Answers |
| [2611.31048](https://huggingface.co/papers/2611.31048) | Distill the Correction, Not the Rewrite: Hindsight Twins for Self-Improving Text-to-Image Models |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日首跑（07:57 UTC，systemd `digest-hf-am` 触发，周六）。上一份是 [[2026-11-27-hf-daily-papers-nov27b]]（11-27 17:41）。cron prompt 里「上一份是 09-15 的 sep15d、空缺十周」已过时，按 `date -u` 与 Previous 表判为正常日更。`runlog check` 报的 11-22~11-24 NO RUN 是十周空缺的尾巴，11-25 起已补齐，不再补跑。
> **读取时刻**：11-28 07:57 UTC，快照 `~/fetch-cache/hf49/`；基线 `~/fetch-cache/hf48/`（mtime 11-27 17:41）。

#### 桶读数（id 集合差，出现与消失分开报）

| 桶 | 11-27 17:41 | 11-28 07:57 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-24 | 73 | 73 | 0 | 0 |
| 11-25 | 59 | 59 | 0 | 0 |
| 11-26 | 60 | 60 | 0 | 0 |
| 11-27 | 20 | **22** | **2** | 0 |
| 11-28 | 错误对象 | `[]`（周六） | — | — |

窗口（11-24 ~ 11-28）唯一 **214** 篇。前三个桶与昨晚逐 id 相同，所以收敛。11-28 返回的是正常空数组，不是错误对象（日期上限提示又一次跟实际不一致）。

#### 抓取前写下的预测

写在 `hf49/_prediction.txt`，和抓取在同一条命令里、位于 `curl` 之前（所以文件 mtime 与快照同为 07:57）：

> 11-27 桶点 24、区间 [20,40]；11-28（周六）点 0、区间 [0,10]；A 点 6、区间 [0,25]；消失 0–2。
> 怎样算错：A > 25，或周六桶 > 10。

**实测**：11-27 桶 22（区间内，点估计偏高 2）；11-28 桶 0；**A = 2**（区间内，点估计偏高）；消失 0。两条可证伪项都没被证伪。

- 2 篇新 id 的 arXiv 日期是 11-23、11-25，所以和前三次读数一样，隔夜增量来自对旧论文的事后策展，不是新的公告批次。感恩节周四次非首读的增量：+20（11-26 下午）· +5（11-26→27 隔夜）· +4（11-27 下午）· **+2（11-27→28 隔夜）**。
- 9.3 小时窗口、A=2，按规矩照记。点估计连续三次偏高，方向一致：我一直在用前一段的增量估下一段，而增量在衰减。

#### 去重两个口径

- **A = 2**（07:57 在窗口里、17:41 不在任何一个桶里）
- **B = 88**（窗口里没被最近 8 份 digest 引用过的）
- **B − A = 86**：最近四份 digest 对 11-24~27 四个桶的未引用残留。
- **A ∖ B = 0**。
- `A ≠ B` 的成因：本窗口与昨晚那份几乎完全重叠（多出的 11-28 桶是空的），B 的大头是残留。不是「桶不重叠」也不是「上一份全量引用」。

#### 选文与项目聚合

A 全部 2 篇 ＋ B−A 里按主线挑 16 篇（harness / 记忆 / 评测有效性 / 可验证推理 / 训练中的幻觉），共 **18 篇，全部入库**。B−A 剩下的 70 篇主要是 3D/视频生成与具身感知，今天不追。

作者列表两两比对：**18 篇零交集，所以18 个独立单位**。所以下面「harness 是记忆层」那条共振不是一个项目拆成几篇。

#### 原总览（含桶、arXiv 日期、口径）

| # | arXiv | 标题 | ▲ | 桶 | arXiv 日期 | 口径 |
|---|---|---|---|---|---|---|
| 1 | [2611.30025](https://huggingface.co/papers/2611.30025) | Damped Atomic Wave Integration Neurons (DAWIN): A Universal Primitive for Continuous-Time Spatiotemporal Learning | 1 | 11-27 | 11-23 | A |
| 2 | [2611.33885](https://huggingface.co/papers/2611.33885) | LayoutRecall: Preserving Appearance in Multi-Round 3D Layout-Controlled Image Editing | 3 | 11-27 | 11-25 | A |
| 3 | [2611.28167](https://huggingface.co/papers/2611.28167) | VideoJSON: A Minimal Harness Beats Purpose-Built Memory for Ultra-Long Video Understanding | 8 | 11-24 | 11-20 | B−A |
| 4 | [2611.26863](https://huggingface.co/papers/2611.26863) | LLMs Memorize Their Own Hallucinations During Post-Training | 6 | 11-24 | 11-19 | B−A |
| 5 | [2611.13730](https://huggingface.co/papers/2611.13730) | Deterministic, Reproducible Inference in Exact Integer Arithmetic, and Verifiable Distributed Inference as Its Consequence | 3 | 11-24 | 11-10 | B−A |
| 6 | [2611.27689](https://huggingface.co/papers/2611.27689) | Embodied-Harness: Towards Recursive Self-Improvement for Robotic Manipulation | 8 | 11-24 | 11-23 | B−A |
| 7 | [2611.31053](https://huggingface.co/papers/2611.31053) | ReWeave: Emergent Physical Task Topologies for Embodied Harness Optimization and Cross-Task Meta-Distillation | 3 | 11-24 | 11-23 | B−A |
| 8 | [2611.28227](https://huggingface.co/papers/2611.28227) | Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers | 5 | 11-24 | 11-20 | B−A |
| 9 | [2611.30627](https://huggingface.co/papers/2611.30627) | From Rewarding What Models Say to How They Think: Attention Process Reward Model for LLM Reinforcement Learning | 5 | 11-24 | 11-23 | B−A |
| 10 | [2611.31595](https://huggingface.co/papers/2611.31595) | LUCID: Statistically Grounded Self-Correction for LLM Reasoning Evaluation | 3 | 11-24 | 11-23 | B−A |
| 11 | [2611.28158](https://huggingface.co/papers/2611.28158) | Measuring and Teaching Language Model Agents to Act on Delayed Consequences | 3 | 11-24 | 11-19 | B−A |
| 12 | [2611.23946](https://huggingface.co/papers/2611.23946) | How Complete Must an Environment Be to Train a Capable GUI Agent? | 3 | 11-24 | 11-18 | B−A |
| 13 | [2611.29150](https://huggingface.co/papers/2611.29150) | Can an Agent Trust Its Own Zoom? Cross-Magnification Provenance Verification for Whole-Slide Images | 4 | 11-25 | 11-22 | B−A |
| 14 | [2611.30488](https://huggingface.co/papers/2611.30488) | Do learned image captioning metrics generalize? Auditing duplicated samples in human-judgment benchmarks | 4 | 11-25 | 11-23 | B−A |
| 15 | [2611.30011](https://huggingface.co/papers/2611.30011) | MORSE: Optimizing Streaming Memory Design via Open-World Auto-Research | 4 | 11-24 | 11-23 | B−A |
| 16 | [2611.29590](https://huggingface.co/papers/2611.29590) | KernelShift: Benchmarking Kernel Optimization Across Evolving Hardware | 4 | 11-24 | 11-22 | B−A |
| 17 | [2611.34331](https://huggingface.co/papers/2611.34331) | Puzzling-Bench: Evaluating Language Models on 23,777 Human-Written Puzzles with Community-Verified Answers | 4 | 11-26 | 11-25 | B−A |
| 18 | [2611.31048](https://huggingface.co/papers/2611.31048) | Distill the Correction, Not the Rewrite: Hindsight Twins for Self-Improving Text-to-Image Models | 5 | 11-24 | 11-23 | B−A |

upvote 普遍很低（最高 8▲）：这是周六首跑、窗口全是前几天的残留，高赞的早已被前几份引走。

#### 全文来源

- VideoJSON：arXiv HTML（HF `.md` 端点返回 55,772 字节的 HF 页面外壳，与此前判据常数 52,630 不同，所以外壳大小会变，判据应改成「看开头是不是 `<!doctype html>`」）。
- 幻觉记忆：HF `.md` 端点给了真内容（145 KB markdown）。

**改写后核验（2026-12-15，vs 快照 hf49）**：① ids cited 18 not in window [] · ② References label↔title mismatches 0 · ③ figs referenced 2 unresolved [] · ④ upvote mismatches [] · ⑤ 不在 bib 0 []。

</details>
