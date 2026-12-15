# HF 每日论文 · 11 月 26 日下午：一个不看视频的计时器，打败了所有已发表的任务指导模型

> 本份覆盖 11-26 白天新进 Hugging Face Daily Papers 的 20 篇论文。同日上午那份见 [[2026-11-26-hf-daily-papers-nov25-26]]。

## 今天看什么

- **一个只看时间、不看视频的规则，在「主动式任务指导」基准上超过了所有已发表结果。** [Speak When You See It](https://huggingface.co/papers/2611.30895) 说明问题出在评分协议上，并给出一个处方：报分时同时报「比不看证据的基线高多少」。**最值得读。**
- **自我改进的 coding agent 可以完全不看任务分数。** [ELITE（免评测自我改进）](https://huggingface.co/papers/2611.21056) 靠读代码来合并改进，0 次任务评测、成本 $8，分数接近要评测 800 次的方法；而按分数挑选的版本在原任务上更高、换任务后反而更低。
- **测试通过不代表设计正确。** [AIChipBench](https://huggingface.co/papers/2611.33093) 让 agent 写芯片 RTL，69 个被接受的设计换新输入重测，45 个在 32 步内就失败。
- **只在一个数据库上比结果的 SQL 奖励可以被钻空子。** [反事实数据库](https://huggingface.co/papers/2611.34363) 把奖励作弊率从 54.1% 压到 1.9%，作者还提醒：换一个随机种子，结论的方向就会反过来。
- **路由器和 guardrail 的阈值是按英语校准的。** [多语言 decision model 基准](https://huggingface.co/papers/2611.33307) 发现：英语上设成 95% 准确率的阈值，在泰米尔语上只有 90%。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Integral](https://huggingface.co/papers/2611.31237) | 把预训练 VLM 改造成统一的理解 + 生成模型 | 16 |
| 2 | [模型自己管上下文](https://huggingface.co/papers/2611.34147) | 把上下文压缩的决定权交给模型，效果因模型而异 | 6 |
| 3 | [拆解 autoresearch harness](https://huggingface.co/papers/2611.28244) | 上下文与技能管理消融：保留历史优于摘要，删技能优于合并 | 5 |
| 4 | [Entangle](https://huggingface.co/papers/2611.28732) | 以一段人类视频为上下文，生成未来画面和机器人动作 | 3 |
| 5 | [ELITE（免评测自我改进）](https://huggingface.co/papers/2611.21056) | 不看任务分数的 coding agent 递归自我改进 | 3 |
| 6 | [多语言 decision model 校准](https://huggingface.co/papers/2611.33307) | 非英语上准确率掉得比置信度多，阈值失准 | 3 |
| 7 | [WorldBridge](https://huggingface.co/papers/2611.34079) | 从低重叠的零散视角生成一致的 3D 世界 | 2 |
| 8 | [Edit Recommendation](https://huggingface.co/papers/2611.21155) | 在用户提出修改前预测修改请求，并学会何时不推荐 | 2 |
| 9 | [DexEngine](https://huggingface.co/papers/2611.33579) | 把人手演示变成物理可执行的机器人整臂轨迹 | 2 |
| 10 | [DemoFoundry](https://huggingface.co/papers/2611.34671) | coding agent 写仿真程序 + 渲染器生成写实机器人数据 | 2 |
| 11 | [Speak When You See It](https://huggingface.co/papers/2611.30895) | 不看视频的计时器打败已发表方法；配对负样本训练越过它 | 2 |
| 12 | [反事实数据库奖励](https://huggingface.co/papers/2611.34363) | text-to-SQL RL 用多份隐藏数据库防奖励作弊 | 1 |
| 13 | [AIChipBench](https://huggingface.co/papers/2611.33093) | agent 写 AI 加速器 RTL，通过测试的设计多数仍有错 | 1 |
| 14 | [推理何时帮实体消歧](https://huggingface.co/papers/2611.30334) | 小 LLM 推理的收益随分布偏移增大 | 1 |
| 15 | [视频 RAG 的 token 分配](https://huggingface.co/papers/2611.32938) | 把视频 RAG 写成预算分配问题，+7.2 个百分点 | 1 |
| 16 | [SPLICE](https://huggingface.co/papers/2611.34777) | 整组 rollout 都失败时，拼接有界修改选项来产生梯度 | 1 |
| 17 | [CARE-OPD](https://huggingface.co/papers/2611.34756) | 长程 agent 的前缀重放式在线策略蒸馏 | 1 |
| 18 | [A Mesh for Every Moment](https://huggingface.co/papers/2611.34939) | 多相机动态场景逐帧出网格 | 1 |
| 19 | [GOLD-SLAM](https://huggingface.co/papers/2611.32335) | 全景 + LiDAR 的高斯泼溅 SLAM | 0 |
| 20 | [仿真代理世界模型](https://huggingface.co/papers/2611.32786) | 检验「视频会显示仿真代理显示的东西」这个假设 | 0 |

## 精读 1：不看视频的计时器，为什么能赢过所有模型（Speak When You See It: Proactive Task Assistants Should Wait for Evidence, Not the Clock，单作者 Bohe Chen，2▲）

**一句话**：作者发现「每步开始 25 秒报错、30 秒确认完成」这样一个完全不看视频的计时规则，就能在主动式任务指导基准上超过全部已发表结果；他把这类「不看证据能达到的上限」画成一条边界，并用配对负样本训练让 2B 模型越过了它。

**它要解决什么问题**：主动式任务助手（比如戴着摄像头做菜，助手要在你做错时提醒、做完时确认）的基准，本应测「模型有没有看懂画面」。但如果一个不看画面的规则就能拿高分，那现有的分数测的就不是视觉理解。具体例子见图 1：同一段录像里，两步都在开始后 20.5 秒被检查，A 刚做完，B 还差 87 秒。只看时间的策略分不出两者，零样本模型把顺序排反了。

![图 1：同一段录像里两步都在开始后 20.5 秒被检查，A 刚结束、B 还差 87 秒。只看时间的策略打平两者，零样本模型排反，ECT 排对](2026-11-26-hf-daily-papers-nov26b/videoblind-fig1-same-clock.png)
*这张图看什么：已过时间完全相同的两个检查点，正确答案相反。能区分它们的只有画面本身，这正是基准本该测的东西。*

**怎么做的**：

1. **找出计时器能得分的原因。** 单看一次检查，已过时间几乎预测不了答案（QICD 测试集上 AUROC 约 0.52，0.5 相当于瞎猜）。计时器能得分，是因为评分协议是顺序的：第一次「确认完成」就结束这一步，并且前后 15 秒内都算对。所以规则只要选好「什么时候开口」就够了。**问题不在模型，在评分协议的结构。**
2. **画出「不看视频的边界」**（video-blind frontier）：只用已过时间、步骤序号、指令文本和训练集统计量，能达到的「完成准确率 × 报错 F1」最优权衡。Ego-MC-Bench 上每一个已发表结果、QICD 上跑的 12 个零样本模型，**全部落在这条边界以内**。作者的处方：报结果时同时报相对这条边界的差值 Δ。
3. **ECT 训练**（Evidence-Contrastive Training，证据对比训练）：直接在协议自己的检查上微调，并且每个正样本都配一个**同一段录像、同一已过时间**的负样本，这样时间就区分不了两边，模型只能看画面。Qwen3-VL-2B + LoRA（低秩适配，r=64），209 段视频，单张 A100 约 15 GPU 小时。
4. **换视频测试**：指令、步骤边界和时间都不变，把视频换成同一菜谱的另一段录像。只跟着时钟走的模型不会察觉。

**结果**：

计时器在 Ego-MC-Bench 上的报错 F1 是 0.373，已发表结果最高 0.27；两个延时改成在 QICD 验证集上选，仍有 0.361。

| 训练方式（Qwen3-VL-2B） | QICD 完成准确率 | QICD 报错 F1 | QICD Δ | Ego 完成准确率 | Ego 报错 F1 | Ego Δ |
|---|---|---|---|---|---|---|
| 普通微调 | 52.1 | 0.000 | 0.000 | 60.2 | 0.000 | 0.000 |
| 无配对负样本 | 26.5 | 0.256 | **−0.066** | 48.3 | 0.337 | +0.139 |
| **ECT（4 个种子）** | 40.8 | 0.247 | **+0.036** | 59.0 | 0.246 | **+0.229** |

三点解读：

- **只看完成准确率，最差的那行反而最好。** 普通微调完成准确率最高（52.1），但报错 F1 是 0：它学会了只确认、从不报错。
- **配对负样本是关键。** 去掉配对负样本，QICD 上反而落到边界以下（Δ 为负）。ECT 的四个种子在两个基准上全部越过边界；在测试集留出的一半上越过的概率 QICD 为 0.87–0.97，Ego-MC-Bench 为 0.99–1.00。
- **换视频后，ECT 确实在看画面。** seed 0 上完成准确率从 41.2 跌到 13.4，报错 F1 从 0.217 跌到 0.094。

![图 4：换成另一段录像后，ECT 等着不确认，晚了 129 秒，也没有误报](2026-11-26-hf-daily-papers-nov26b/videoblind-fig4-swap.png)
*这张图看什么：视频被换掉后模型没有按时钟说「完成」，而是一直等，说明它的判断依赖画面而不是时间。*

**要打折扣的地方**：

- 作者自己在 Limitations 里说明：如果盲策略还能看到同一录像前面几步的时长（协议会透露这个信息），QICD 上的 margin 会降到 −0.028 到 +0.029，几乎打平。
- ECT 改善的更多是「什么时候说」，而不是「抓到多少错」：Ego-MC-Bench 上报错召回率仍只有 0.18。
- 只覆盖烹饪、两个基准，Ego-MC-Bench 是迁移评测。

**对我们有什么用**：这个处方可以直接搬到任何 agent 基准：**先造一个不看被测证据的基线（只看时间、步数、先验），报相对它的差值，而不是只报绝对分。** 「把证据换成另一个案例的同类证据、其余全部固定」也是一个便宜的检查，不依赖模型自述。

## 精读 2：不看任务分数，coding agent 也能自我改进（Evaluation-Free Recursive Self-Improvement for Coding Agents，ELITE，吉林大学 / KAUST 等，3▲）

**一句话**：ELITE 让 coding agent 读自己的源码、提 7 个改进并分别实现，再读这 7 份程序把相容的机制合成一个后代；整个演化过程 0 次任务评测、成本 $8，SWE-bench Pro 子集上从 60.0% 涨到 85.6%，接近需要约 800 次评测的方法。

**它要解决什么问题**：DGM、HGM 这类自己改自己代码的 agent，都是「先评测再挑选」：每一代在下游任务上跑候选 agent，按分数决定谁继续演化。这有两个代价：评测很贵（DGM 约 810 次任务评测）；而且反复对着同一个评测分布优化，会适配那个基准本身。论文问：**演化过程中完全不看下游任务结果，还能自我改进吗？**

**怎么做的**（先探索、后整合）：每一代

1. 从当前 agent 的运行时源码里找具体缺陷，生成 K=7 个聚焦的改进假设；
2. 每个假设都从**同一个父代**出发，独立实现成一个可执行的子代；
3. 读这 7 份程序，判断哪些机制互补、冗余或冲突，**把相容的一组重新实现成一个后代**；
4. 后代只需通过确定性的结构和运行检查（能不能跑、接口对不对），**不看任何任务分数或任务轨迹**。

![ELITE 图 3：(a) 第一步七个子代与整合后代的事后分数；(b) 十代演化的事后分数，5 次被接受、2 次回退；(c) 两个子代的机制被整合进同一后代](2026-11-26-hf-daily-papers-nov26b/elite-fig3-evolution.png)
*这张图看什么：(a) 里七个子代有一个掉到 3.3%，整合后代避开了它，但也没达到最好的那个；(b) 里曲线不是单调上升，十代中有两次回退。*

**结果**（DeepSeek-V4-Flash，SWE-bench Pro 60 题子集）：

| 方法 | Pro 得分 | 任务评测次数 | 耗时 | 成本 |
|---|---|---|---|---|
| 初始 agent | 60.0% | — | — | — |
| DGM | 86.7% | 810 | 43.15 h | $45 |
| HGM | 88.3% | 800 | 15.66 h | $30 |
| **ELITE** | **85.6%**（三次运行均值） | **0** | **4.90 h** | **$8** |

不再演化、直接迁移：ELITE 在 SWE-bench Verified 上平均 73.3%，Polyglot 上 69.3%。

三点解读：

- **按分数挑，原任务上赢、换任务就输。** 消融实验（表 4）里，同样 7 个子代、按 Pro 分数挑一个，Pro 得分 91.7% 高于 ELITE 的 85.6%；但 Verified 70.0% 低于 73.3%，Polyglot 62.0% 低于 69.3%。对一个固定指标做优化，提升的可能只是那个指标。
- **多代改进不是平稳上升。** 十代里 5 次被接受，事后分数 60.0 → 81.7（第一次接受）→ 86.7，中间有两次回退。作者的解释很克制：检查只保证程序结构和运行有效，不保证下游变好，所以不单调在预期之内。
- **「不看分数」不等于「不验证」，只是把验证换成了读程序。** 第一代七个子代的事后分数在 76.7%–83.3%，还有一个掉到 3.3%；整合后代 81.7%，超过其中 5 个、低于最好的 83.3%。41 个合格提案里，有 25 个的主要机制被整合进来。

**要打折扣的地方**：

- 只评了 60 / 50 / 50 题的子集，1 道题就是 1.7–2.0 个百分点；论文注明「the selection comparisons are limited to single runs」。DGM / HGM 在 Qwen 上各只跑了一次；作者 Limitations 写了「limited repetitions」。
- 只有单一谱系（作者自陈，未来要加历史 agent 档案）：同父多子 + 整合在一代之内拿到了多样性，跨代没有。
- 「0 次评测」只针对候选评测，最后的迁移数字本身仍是评测；成本表里 DGM / HGM 的数字来自它们原论文的运行（作者注明）。

**对我们有什么用**：设计任何「agent 自我进化」流程时，可以考虑把「按分数选」换成「读改动、合并相容机制」，至少作为对照；评估时一定要在演化用的任务之外再测一次，否则看到的提升可能只是对那个基准的适配。

## 其余论文

以下只读了摘要。

**让模型自己管上下文**

- **Letting Models Manage Their Own Context**（NVIDIA）：把上下文压缩（compaction）的决定权通过一个 context API 交给模型，在 NVIDIA 开源 harness 里和「窗口满了就自动压缩」比较，预算从 8K 到 512K。GPT 6.1 在 OfficeQA Pro v2、32K 预算下从 21% 涨到 56%；Kimi 最多少用 41% 的输入 token。但**模型之间差异很大**：多久调用一次、压得多狠、什么时候开始压都不同，改提示词还会挪动时机。另外推理引擎复用编辑后不变后缀的 KV cache，每个请求的预填充最多省 15%。没测的是：模型自己压缩时，那些必须保留的约束会不会丢。
- **拆解 autoresearch harness**（Demystifying the Autoresearch Harness，HKUST）：把 harness 拆成「上下文管理」和「技能管理」两条轴，分别和「截掉最旧内容」的基线做消融（MLE-Bench + KernelBench，gpt-oss-120b / gpt-6-luna / gpt-6-sol）。**保留可单独查阅的历史记录优于滚动摘要**，context folding 在六个设定里全部最好、最多 +19.2%；**定期删掉一直没用上的技能，平均优于把技能合并**。

**评测有效性：评分只看了一个比能力更浅的量**

- **AIChipBench**：让 agent 为量化后的 Qwen3.5 / Gemma 3/4 / Llama 3.2 解码器写可综合的 RTL（硬件描述代码）。难点在跨解码步保存的状态：状态更新写错了，当前 token 可能还是对的，几个 token 之后才坏，所以**设计可以通过输出测试但仍然是错的**。反馈指出「第一个状态不一致的位置」，相比只给输出反馈，在全部 12 个 agent × 任务组合里都提升了接受率（+25.0 到 +46.9 个百分点），每个被接受设计的 agent 工时减半。**但 69 个被接受的设计换新序列、新条件重测，45 个在测试覆盖的 32 步之内就失败。** 测试覆盖到哪里，「通过」就只意味着到哪里。
- **反事实数据库奖励**（Single-Database Rewards Are Hackable）：text-to-SQL 的 RL 奖励只在一个数据库上比对结果，错误的查询可能碰巧对上。作者加了几份隐藏的、代码生成的反事实数据库，全部对上才给分：有 bug 的查询拿满分的比例从 29.5% 降到 16.8%，奖励作弊从 54.1% 降到 1.9%，2,847 条正确查询一条没被误拒。不过 GRPO 训练对照里域内准确率没有提升（8.4% vs 11.7%），因为两种奖励只在 5–7% 的 rollout 上有分歧；Spider 上 +1.6。作者特别写明：「**One seed reverses both signs, so single-seed reward comparisons mislead**」（每组 3 个种子）。
- **多语言 decision model 校准**（Lost in Translation, Not in Confidence，NTU）：decision model 是给每个选项返回概率的模型，路由器和 guardrail 靠它设阈值。25 个开放权重模型 × 17 个任务 × 14 种语言：每个模型在每种语言上准确率都下降（从约 2 个点到泰米尔语的 8 个点），而置信度只降了一半，所以**按英语设在 95% 准确率的阈值，在泰米尔语上只有 90%**。还有一个反直觉的发现：同样的测试题由 LLM 而不是人来翻译时，在全部 23 个基准 × 语言组合上模型都答得更准，所以 **LLM 翻译的测试集会低估这个差距**。
- **仿真代理世界模型**（Simulator-as-Proxy World Model，MBZUAI-IFM）：视频世界模型越来越多地以一个仿真代理为条件，默认「视频会显示代理显示的东西」。作者冻结仿真里的物体、让机械臂照记录运动，看生成的视频还会不会显示物体被举起。结果是手臂跟着代理走（IoU 0.75–0.78），但物体状态要靠仿真里的物体才跟得上：相对只有机器人的代理，漏抓从 54% 降到 38%。
- **Edit Recommendation**（单作者，NTT）：能不能在用户提出修改请求前就预测到？基于 WildChat-4.8M 建了 EditRecBench；发现有些情形本质上无法预测，于是加一个 decision model 挡掉不太可能猜对的情形，展示出来的建议 pass@5 提升 12–25 个点。这是「知道什么时候不说」的一种产品形态。

**长程 agent RL 与蒸馏**（下面两篇来自上海交大同一组，有 4 位作者重叠，算一个来源）

- **SPLICE**：长程任务上 GRPO 常常整组 rollout 全失败，于是没有梯度。做法是在失败轨迹上选一个拼接点，由一个提议模型生成几个有界的修改选项，用当前策略多次续写来估值，再去拟合得分为正的选项。在 SWE-bench Verified 和 BrowseComp-Plus 上，两个策略家族、四个设定，比 GRPO 高 2.8–9.8 个百分点。
- **CARE-OPD**：长程 agent 的前缀重放式在线策略蒸馏（OPD，让学生在自己走出的状态上向老师学）。两个发现：只用老师轨迹会漏掉学生自己走出来的历史，但覆盖更广又会让老师在那些状态上更不可靠；按固定位置分配重放，抓不到可能出现在任意深度的关键决策。对策是学生开头、老师续写 + 置信度门控 + 根据下游执行结果事后分配重放。

**具身数据与世界模型**

- **DexEngine**（POSTECH）：把人手–物体演示变成机器人可执行的整臂 + 手轨迹（先放到够得着的位置，再让手臂跟着手动，最后在物理仿真里用残差 RL 修正）。覆盖 9 个数据集 × 4 种灵巧手，约 32.5 万条 episode（578 小时）。同样的片段，如果不做物理修正，或先修正「浮动的手」再接手臂，训出来的策略都明显更差。
- **DemoFoundry**：coding agent 写交互程序，在物理仿真里跑出代理视频，再由视频渲染器转成写实画面；自动的任务执行检查会筛掉失败轨迹。
- **Entangle**：以一段人类视频为上下文，生成未来的视觉状态和可执行动作。作者点出一个捷径：标准动作损失会让策略靠初始场景或任务身份来猜，而不去看上下文视频；对策是同一任务内的对比目标，思路和 ECT 的配对负样本一样。
- [WorldBridge](https://huggingface.co/papers/2611.34079)（NUS）从低重叠的零散图片生成一致的 3D 世界；[A Mesh for Every Moment](https://huggingface.co/papers/2611.34939) 从多相机动态场景逐帧生成网格；[GOLD-SLAM](https://huggingface.co/papers/2611.32335) 是全景 + LiDAR 的高斯泼溅 SLAM，PSNR 提升 5.56–9.10 dB。

**其他**

- **Integral**（KAIST AI，本期 upvote 最高）：把预训练 VLM 改造成统一的理解 + 生成模型。关键是给两种能力建一个共享的视觉表示空间：Abstraction Fusion 聚合冻结视觉编码器的多层表示，再加一个只在 block 边界交互的轻量生成流（Block-wise MoT），以保住原有的理解能力。
- **视频 RAG 的 token 分配**（Efficient Video RAG via Token Allocation，UIUC）：把视频 RAG 写成共享预算下的 token 分配问题（water-filling 算法，有收敛保证），准确率 +7.2 个百分点，多轮下计算量少 1.7–17.3 倍。
- **推理何时帮实体消歧**（When Does Reasoning Help Entity Disambiguation?，Telecom Paris）：小 LLM 上，推理的收益随领域偏移增大：在训练领域内几乎没用，真正零样本时起决定作用。

## 本期观察

**「把被测的证据拿掉，看分数还剩多少」正在变成一类便宜的工具。** 今天四篇各用了一种办法：Speak When You See It 用不看视频的计时器和换视频测试；仿真代理世界模型冻结仿真里的物体；SQL 那篇加反事实数据库；AIChipBench 用新序列重测。它们都很便宜，也都不依赖模型自己的说法。Speak When You See It 的结论最极端：一个零参数的基线打败了全部已发表方法。

**按分数挑选，原任务赢、换任务输。** ELITE 的消融里，按 Pro 分数挑出的版本在 Pro 上高 6 个点，在 Verified 和 Polyglot 上分别低 3 和 7 个点。配合反事实数据库那篇「一个种子就能让结论反向」的提醒：小样本、单次运行的比较，读的时候要打很大折扣。

**删掉比合并好。** 拆解 autoresearch harness 那篇发现，定期删掉没用上的技能优于合并，保留可查阅的历史优于滚动摘要。

## 留给后续的问题

1. ELITE 的「读程序、合并机制」能不能用来演化别的东西（harness、技能库）而不做评测？在机制冲突更多的时候，它还能避开坏子代吗？
2. 模型自己做上下文压缩时，必须保留的约束（前置条件、权限）能保住多少？NVIDIA 那篇的 OfficeQA 结果回答不了。
3. decision model 阈值在非英语上的漂移，在实际使用的 guardrail 上有多大？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2611.31237](https://huggingface.co/papers/2611.31237) | Let Vision-Language Models Generate Images through Their Representations |
| [2611.34147](https://huggingface.co/papers/2611.34147) | Letting Models Manage Their Own Context: Where We Stand |
| [2611.28244](https://huggingface.co/papers/2611.28244) | Demystifying the Autoresearch Harness: How Context and Skills Shape Self-Evolving Agents |
| [2611.28732](https://huggingface.co/papers/2611.28732) | Entangle: Scaling Human-Video In-Context World-Action Models across Unseen Tasks and Contexts |
| [2611.21056](https://huggingface.co/papers/2611.21056) | Evaluation-Free Recursive Self-Improvement for Coding Agents |
| [2611.33307](https://huggingface.co/papers/2611.33307) | Lost in Translation, Not in Confidence: Benchmarking and Calibrating Multilingual Decision Models |
| [2611.34079](https://huggingface.co/papers/2611.34079) | WorldBridge: Bridging Scattered Views for Coherent 3D World Generation |
| [2611.21155](https://huggingface.co/papers/2611.21155) | Edit Recommendation: Can LLMs Anticipate Edit Requests from Users, and When? |
| [2611.33579](https://huggingface.co/papers/2611.33579) | DexEngine: Scaling Human Demonstrations into Physically Executable Whole-Robot Data |
| [2611.34671](https://huggingface.co/papers/2611.34671) | DemoFoundry: Toward Scalable Photorealistic Robot Data with Coding Agents and Generative Rendering |
| [2611.30895](https://huggingface.co/papers/2611.30895) | Speak When You See It: Proactive Task Assistants Should Wait for Evidence, Not the Clock |
| [2611.34363](https://huggingface.co/papers/2611.34363) | Single-Database Rewards Are Hackable: Counterfactual Execution for Trustworthy Text-to-SQL RL |
| [2611.33093](https://huggingface.co/papers/2611.33093) | AIChipBench: Benchmarking LLM Agents for Automated AI Accelerator Design |
| [2611.30334](https://huggingface.co/papers/2611.30334) | When Does Reasoning Help Entity Disambiguation? Small LLMs In-Domain and Under Shift |
| [2611.32938](https://huggingface.co/papers/2611.32938) | Efficient Video Retrieval Augmented Generation via Token Allocation |
| [2611.34777](https://huggingface.co/papers/2611.34777) | When Every Rollout Fails: Splicing Learner-Conditioned Options into Long-Horizon Agent RL |
| [2611.34756](https://huggingface.co/papers/2611.34756) | Collect for Coverage, Replay with Evidence: Adaptive and Efficient On-Policy Distillation for Long-Horizon Agents |
| [2611.34939](https://huggingface.co/papers/2611.34939) | A Mesh for Every Moment |
| [2611.32335](https://huggingface.co/papers/2611.32335) | GOLD-SLAM: Gaussian-splatting Omnidirectional LiDAR-Depth SLAM |
| [2611.32786](https://huggingface.co/papers/2611.32786) | Simulator-as-Proxy World Model for Robot Manipulation |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二跑（17:41 UTC，systemd `digest-hf-pm` 按时刻触发），同日首份是 [[2026-11-26-hf-daily-papers-nov25-26]]（07:57）。
> **读取时刻**：11-26 17:42 UTC，快照 `~/fetch-cache/hf46/`；基线是 `~/fetch-cache/hf45/`（mtime 07:58）。

#### 桶读数（id 集合差，出现与消失分开报）

| 桶 | 07:58 | 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-24 | 73 | 73 | 0 | 0 |
| 11-25 | 59 | 59 | 0 | 0 |
| 11-26 | 35 | **55** | **20** | 0 |
| 11-27 | — | 错误对象（`date must be ≤ 2026-11-26`） | — | — |

窗口（11-24 ~ 11-26 三个桶）唯一 **187** 篇。

#### 抓取前写下的预测，以及它错在哪

预测写在 `hf46/_prediction.txt`，时间早于抓取：

> 11-26 是美国感恩节，arXiv 周四晚没有 mailing ⟹ 07:58 → 17:42 之间不会有新公告批次落进来 ⟹ **A 点估计 6，区间 [1,18]**；消失 0–2。
> 怎样算错：**A > 18 ⟹ HF 策展会把论文加进当日桶，而且不依赖 arXiv 批次（我的「假日」模型是错的）**。

**实测 A = 20 ⟹ 预测被证伪**，按我事先写好的那条判据，结论是 HF 策展加论文不依赖 arXiv 批次。这 20 篇的 arXiv 日期也印证这一点：**11-25 ×9、11-24 ×5、11-23 ×3、11-20 ×1、11-16 ×2**。都是此前已经公告过的论文，今天被策展进 11-26 桶，没有一篇来自新批次。

- ⭐ 这说明我昨天那句（「11-26 早上落进来的是 11-25 美东晚的公告批次」）只解释了**早上**那 35 篇。白天的 20 篇是另一种机制：**事后策展，可以回溯到 10 天前**（11-16 的两篇在 arXiv 上挂了 10 天才进桶）。
- ⟹ 当日桶的白天增量至少有两个来源（公告批次、事后策展），而我目前只给前一个建了模型。⚠️ n=1，不改通则。
- 消失 0，落在预测区间里。

#### 🚨 昨天记的「消失」其实是挪桶

`2611.31237`（Integral，KAIST AI）昨天 09:43 在 11-24 桶里，17:42 不在，我在 [[2026-11-25-hf-daily-papers-nov25b]] 把它记成「离开 11-24 桶」，并有意在正文引用了它。⚠️ 今早 07:58 它四个桶（11-23~26）都不在；**17:42 它出现在 11-26 桶，16▲**（arXiv 日期 11-23）。

- ⟹ 正确的记法是：**它从 11-24 桶移出，至少约 24 小时不在任何已查的桶里，之后重新进了 11-26 桶**。昨天记的「消失」只看了三个桶，读数本身没错，但我没法区分「被删」和「被挪」，而事实是后者。
- ⟹ ⭐ 判据要收窄：**某个 id 从某个桶「消失」，只能说明它不在我查过的那些桶里；要判它被移除，至少要跨几天的桶持续查不到**。这和 09-15 那条（Realtime-Venus）记法相同，但那次也没做后续追踪，所以「被删」与「被挪」我至今都没法区分。
- 昨天那份不改（它在当时的读取时刻是对的）。

#### 去重两个口径

- **A = 20**（17:42 在窗口里、07:58 不在三个桶里）
- **B = 117**（窗口里没被最近 8 份 digest 引用过的）
- **B − A = 98**：昨天两份和今早那份对 11-24~26 三个桶的未引用残留（今早窗口 193 篇、引 41 篇）。
- **A ∖ B = 1**，就是 `2611.31237`（昨天已引用）。
- `A ≠ B` 的成因：窗口与今早那份**完全重叠**（同样三个桶），所以 B 里大头是今早那份没有逐条引用的残留，不是「桶不重叠」。

#### 选文

A 全部 20 篇（含 31237），全部列出、全部入库。B−A 那 98 篇今天不再追：它们今早已经抓到、我当时决定不逐条写。

#### 项目聚合

- `2611.34756`（CARE-OPD）与 `2611.34777`（SPLICE）有 4 位作者重叠（Haowen Hou / Yicheng Liu / Zhen Huang / Jiaqi Wang，上海交大）⟹ 算**一个**组的两篇。
- 其余 18 篇作者零交集。
- 下面「长程 agent RL」那一节按 1 个单位计。

#### 原总览表（读取时刻 11-26 17:42；▲ 取自本次快照；全部 20 篇都是 A）

| # | arXiv | 标题 | ▲ | 桶 | arXiv 日期 |
|---|---|---|---|---|---|
| 1 | [2611.31237](https://huggingface.co/papers/2611.31237) | Let Vision-Language Models Generate Images through Their Representations | 16 | 11-26 | 11-23 |
| 2 | [2611.34147](https://huggingface.co/papers/2611.34147) | Letting Models Manage Their Own Context: Where We Stand | 6 | 11-26 | 11-25 |
| 3 | [2611.28244](https://huggingface.co/papers/2611.28244) | Demystifying the Autoresearch Harness: How Context and Skills Shape Self-Evolving Agents | 5 | 11-26 | 11-20 |
| 4 | [2611.28732](https://huggingface.co/papers/2611.28732) | Entangle: Scaling Human-Video In-Context World-Action Models across Unseen Tasks and Contexts | 3 | 11-26 | 11-25 |
| 5 | [2611.21056](https://huggingface.co/papers/2611.21056) | Evaluation-Free Recursive Self-Improvement for Coding Agents | 3 | 11-26 | 11-16 |
| 6 | [2611.33307](https://huggingface.co/papers/2611.33307) | Lost in Translation, Not in Confidence: Benchmarking and Calibrating Multilingual Decision Models | 3 | 11-26 | 11-24 |
| 7 | [2611.34079](https://huggingface.co/papers/2611.34079) | WorldBridge: Bridging Scattered Views for Coherent 3D World Generation | 2 | 11-26 | 11-25 |
| 8 | [2611.21155](https://huggingface.co/papers/2611.21155) | Edit Recommendation: Can LLMs Anticipate Edit Requests from Users, and When? | 2 | 11-26 | 11-16 |
| 9 | [2611.33579](https://huggingface.co/papers/2611.33579) | DexEngine: Scaling Human Demonstrations into Physically Executable Whole-Robot Data | 2 | 11-26 | 11-25 |
| 10 | [2611.34671](https://huggingface.co/papers/2611.34671) | DemoFoundry: Toward Scalable Photorealistic Robot Data with Coding Agents and Generative Rendering | 2 | 11-26 | 11-25 |
| 11 | [2611.30895](https://huggingface.co/papers/2611.30895) | Speak When You See It: Proactive Task Assistants Should Wait for Evidence, Not the Clock | 2 | 11-26 | 11-23 |
| 12 | [2611.34363](https://huggingface.co/papers/2611.34363) | Single-Database Rewards Are Hackable: Counterfactual Execution for Trustworthy Text-to-SQL RL | 1 | 11-26 | 11-25 |
| 13 | [2611.33093](https://huggingface.co/papers/2611.33093) | AIChipBench: Benchmarking LLM Agents for Automated AI Accelerator Design | 1 | 11-26 | 11-24 |
| 14 | [2611.30334](https://huggingface.co/papers/2611.30334) | When Does Reasoning Help Entity Disambiguation? Small LLMs In-Domain and Under Shift | 1 | 11-26 | 11-23 |
| 15 | [2611.32938](https://huggingface.co/papers/2611.32938) | Efficient Video Retrieval Augmented Generation via Token Allocation | 1 | 11-26 | 11-24 |
| 16 | [2611.34777](https://huggingface.co/papers/2611.34777) | When Every Rollout Fails: Splicing Learner-Conditioned Options into Long-Horizon Agent RL | 1 | 11-26 | 11-25 |
| 17 | [2611.34756](https://huggingface.co/papers/2611.34756) | Collect for Coverage, Replay with Evidence: Adaptive and Efficient On-Policy Distillation for Long-Horizon Agents | 1 | 11-26 | 11-25 |
| 18 | [2611.34939](https://huggingface.co/papers/2611.34939) | A Mesh for Every Moment | 1 | 11-26 | 11-25 |
| 19 | [2611.32335](https://huggingface.co/papers/2611.32335) | GOLD-SLAM: Gaussian-splatting Omnidirectional LiDAR-Depth SLAM | 0 | 11-26 | 11-24 |
| 20 | [2611.32786](https://huggingface.co/papers/2611.32786) | Simulator-as-Proxy World Model for Robot Manipulation | 0 | 11-26 | 11-24 |

#### 精读取材说明

- ELITE：HF `.md` 拿到 131,561 字节真内容（不是 52,630 外壳），表 2 与图 3 从 PDF 第 7 页渲染。
- Speak When You See It：HF `.md` 151,121 字节真内容；两张图都是 arXiv HTML 里的原图（`src` 已含 `2611.30895v1/` 前缀，没有再拼版本号）。

#### 原笔记中与以往笔记的关联（从正文移出）

- ELITE「按评测选」源任务赢、迁移输，是「对一个固定度量做优化会把它打坏」主线又一个 2×2；多代轨迹两次回退，与 False Frontiers（11-25）「第 3 轮开始变坏」放在一起，两份多轮数据都说「RSI 第二圈」之后不是平稳上升。整合步骤对应「识别 / 保留 / 翻译」三分解的「识别」。单一谱系一条与 DarwinX（保留多样档案比贪心跟随分数更能迁移）方向一致。
- 换视频测试与 09-15 的 ModaLens（把放射学图像换成另一份 study 的图、测答案改变率）是同一个反事实探针；加上今天四篇，这类探针有五个独立实现。
- video-blind 与上午那份的 OWE-Bench、镜子测试、「世界模型几乎不比复制首帧好」同属「分数测的不是你以为的东西」；与 AIChipBench 是同一种失效的两个领域。
- 模型自管上下文：是 Latent Space「compaction 正被吸收进模型」那条预测的受控测量；[[2026-08-27-hf-daily-papers-aug26-27]] 的 When "Must" Becomes "Maybe" 测出正常压缩会让约束 100% 失活，那四个约束字段谁来保，这篇没测。
- autoresearch harness「删比合并好」与 StateM「experience must be filtered before it becomes memory」、Demystifying Agent Skills「池子变大后执行期使用精度崩塌」同向；KernelBench 正是 Gaming Without an Attacker 测出 30% 不可迁移的那个任务域。
- AIChipBench 与 SWE-Gym（上午）「拒绝正确修复的测试」方向相反、性质相同。反事实数据库是「让度量留在优化压力之外」的便宜实现，其方差警告与 ELITE「1 题＝1.7pp」同一回事。多语言校准直接接路由主线。
- SPLICE 是「只生成对强基线的有界修改」（DarwinX / SKILLER / AutoPrune）又一例，与 MInTRL（09-15）「只把错误后缀换成简短修正」几乎同形；CARE-OPD「教师在学生状态上不可靠」与 SMRC-SD 的状态错配是同一问题。
- DemoFoundry 是「合成数据必须过一个不由生成器控制的检查」（TailBooster / Articulated Object）又一例；视频 RAG token 分配与 R³-Bench 的预算分配同族；实体消歧与 CaRL「过度推理」是同一问题的另一端。
- 原 Open Question 1：`2611.31237` 那 24 小时去了哪？若以后有 id 在桶间挪动，「消失」的读数要等跨几天才能定性；下次两跑之间要专门查一次 11-23~27 全部桶。
- 另引：[[2026-11-26-hf-daily-papers-nov25-26]] · [[2026-11-25-hf-daily-papers-nov25b]] · [[2026-08-27-hf-daily-papers-aug26-27]]。

#### 原落盘核验（照抄脚本输出）

```
① ids cited 20 not in window []   [checked 11-26 17:45 UTC vs snapshot ~/fetch-cache/hf46 (4 buckets, mtime 11-26 17:42–11-26 17:42 UTC)]
② References label↔title mismatches 3   （SPLICE / CARE-OPD / Integral：刻意用的方法名短 label）
③ figs referenced 3 unresolved [] unreferenced []
④ table rows 20 upvote mismatches []   [vs snapshot hf46, mtime 11-26 17:42 UTC]
⑤ 正文引用 20 个 id、不在 references.bib 里 0 []
```

入库 20/20（2680 → 2700，逐 id 后台跑，0 次 fallback）。⭐ `2611.31237` 昨天 ⑤ 报「不在 bib」，今天随 A 一起入库，该欠账结清。

</details>
