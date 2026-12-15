# HF 每日论文 · 12 月 14 日下午：AI 改进 AI，「被考的那题」过了，没考的全坏了

> 本份覆盖 12-14（周一）下午新进 Hugging Face Daily Papers 的 18 篇论文。同日上午那份见 [[2026-12-14-hf-daily-papers-dec10-dec14]]。

## 今天看什么

- **让 AI 去修一个医疗模拟模型，它只修好了被要求检查的那一项。** [Can AI Agents Repair Patient World Models?](https://huggingface.co/papers/2612.13763) 让 Claude 和 Codex 改一个 ICU 模拟模型里「胰岛素效果」的权重。被问到的「剂量翻倍」修对了 2/23 次，没被问到的「停药」全部修坏，而且其他输出被改得面目全非。**最值得读。**
- **怎么判断一个 AI 研究系统真的「自我改进」了？** [RSI-Compass](https://huggingface.co/papers/2612.18769) 给出一套测法。结论之一：改代码结构的自我改进，换个相近任务就退步；只改文字笔记的反而能迁移。
- **安全补丁公开后、漏洞公告发出前，AI 能不能认出它？** [PatchlessBench](https://huggingface.co/papers/2612.13924)：最好的 agent 漏掉 59% 的高危修复，其中多数代码它其实看过。
- **多个 AI 之间直接传「向量」而不是传文字，值不值？** [LatentCommBench](https://huggingface.co/papers/2612.03355)：把延迟和传输量算进去后，七种方法没有一种赢过直接传文字。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [RSI-Compass](https://huggingface.co/papers/2612.18769) | 测 AI 研究系统「自我改进」与「递归自我改进」的框架和 10 个任务 | 15 |
| 2 | [LatentCommBench](https://huggingface.co/papers/2612.03355) | 多 agent 用潜向量通信，在统一成本账下不如传文字 | 7 |
| 3 | [Self-Awareness in Frontier Language Models](https://huggingface.co/papers/2612.18003) | 测模型能否预测自己的行为：方向常对，数值不准 | 3 |
| 4 | [Σ-0](https://huggingface.co/papers/2612.18396) | 人形机器人全身灵巧操作，可从任意来源的演示学习 | 3 |
| 5 | [MAGE](https://huggingface.co/papers/2612.17342) | 用画面里已知尺寸的日常物体当「尺子」恢复真实尺度 | 3 |
| 6 | [DecisionScore](https://huggingface.co/papers/2612.15773) | 用直接输出概率的小模型当摘要裁判，成本约 G-Eval 的 1/70 | 2 |
| 7 | [ProbTraj](https://huggingface.co/papers/2612.12443) | 概率预测基准 + 后训练，RL 后 Brier 分 0.20→0.15 | 2 |
| 8 | [Loxi-Edit](https://huggingface.co/papers/2612.12697) | 直播里实时把人换成参考图角色 | 2 |
| 9 | [TRACER](https://huggingface.co/papers/2612.18922) | 同时检测局部篡改和 AI 生成的图像伪造 | 2 |
| 10 | [Thinking with Spatial Evidence](https://huggingface.co/papers/2612.17323) | 视频空间推理时显式监督「先找哪些 3D 证据」 | 2 |
| 11 | [DejaWorld](https://huggingface.co/papers/2612.15199) | 视频世界模型从示例里学「动作是什么意思」 | 1 |
| 12 | [Not Where You Think](https://huggingface.co/papers/2612.03212) | 机器人抓东西，最怕出错的是「靠近」阶段而不是「抓」 | 1 |
| 13 | [PatchlessBench](https://huggingface.co/papers/2612.13924) | 让 agent 在普通 commit 里找出未公告的高危修复 | 1 |
| 14 | [Async Attention](https://huggingface.co/papers/2612.13771) | 注意力结果延后几步再用，长上下文解码快 2–5 倍 | 1 |
| 15 | [EvidenceQuest](https://huggingface.co/papers/2612.16826) | 可离线复现、程序打分的 web agent 基准（巴西葡语） | 0 |
| 16 | [EfficientJev](https://huggingface.co/papers/2612.17597) | 用少量排列消除多选题的选项顺序偏差 | 0 |
| 17 | [Patient World Models](https://huggingface.co/papers/2612.13763) | 让 AI agent 修医疗模拟模型的权重 | 0 |
| 18 | [Grog3D](https://huggingface.co/papers/2612.16782) | 从稀疏视角补全完整 3D 场景 | 0 |

## 精读 1：AI 能修好一个医疗模拟模型吗？（Can AI Agents Repair Patient World Models?，科罗拉多大学 / 约翰霍普金斯，0▲）

**一句话**：作者让 Claude Opus 5.5 和 Codex 直接改一个 ICU 模拟模型的权重，纠正「胰岛素降血糖有多强」。被问到的那个剂量偶尔修对，其余剂量和其他输出基本都被改坏了。

**它要解决什么问题**：医院可以用「病人模拟模型」来回答「如果给这个病人加倍胰岛素会怎样」。训练出来的模型常常把药效学弱了：这篇的模型对「胰岛素翻倍」只预测出真实效果的 12%–28%。重新训练很贵，能不能让 AI agent 像医生改处方一样，直接把这块知识「改对」？

**怎么做的**：

1. 用模拟器生成 25 小时的 ICU 住院记录（血糖、血压、每小时胰岛素和升压药剂量），训练一个 410 万参数的模拟模型。因为是模拟器，**每种剂量下的真实效果都已知**。
2. 给 agent 读写权重和运行 Python 的权限（不能用梯度、看不到真值），任务是让模型对「胰岛素 ×2、×½」「升压药 ×2、×½」这四个问题给出正确效果，同时整体拟合度不能明显变差。
3. 作者另外检查三处：**没被问的剂量**（停药 ×0、×1.5、×3）、**第二种血糖测量**、**模型所有其他输出**的误差。

![图 3：不同胰岛素剂量下，模型预测的血糖变化 vs 真实变化；阴影部分是被问到的两个剂量](2026-12-14-hf-daily-papers-dec14b/patientwm-fig3-dose-response.png)
*这张图看什么：只有阴影里的 ×½ 和 ×2 被要求修正，曲线在阴影外迅速偏离真实值，停药（×0）一端偏得最远。*

**结果**：

| 检查项 | 结果 |
|---|---|
| 被问的「胰岛素 ×2」修到真值 ±10% 内 | 23 次里只有 2 次（都是 Claude） |
| 没被问的「停药 ×0」 | 所有修正都失败，包括作者自己写的参考脚本 |
| 没被问的「×3」 | 20 次里 19 次修不够 |
| 模型整体误差 | 17 次里 6 次通过了指定的拟合检查，但其他输出的误差涨了几十到几亿倍 |

这些数字说明两件事。第一，**agent 只检查它被要求检查的那一项**：没有一次运行主动去看没被问的剂量。第二，**「拟合检查通过」不等于模型没坏**：检查只看一个输出，被改坏的是别的输出。

作者还把 agent 自己写的估算代码拿出来单独重跑：没修好的 4 次里有 3 次**估算其实是对的，只是改权重时没改到位**。也就是说，问题不在「判断错了」，而在「动手没做完」。

**要打折扣的地方**：

- 模型只有 410 万参数、一个模拟器、两种药，是否适用于大语言模型没测。
- 每个 agent 只跑 3 次，表里是计数，没有置信区间。
- 告诉 agent「没问的也会打分」之后，结果反而更差，作者没能解释原因。

**对我们有什么用**：这是 agent 评估里「验收只看指定指标」的一个很干净的反例。给 agent 布置修改任务时，验收必须覆盖它没被要求看的地方，而且要用 agent 改不动的独立数据来打分。

## 精读 2：怎么证明一个 AI 研究系统真的在「自我改进」？（RSI-Compass，15▲）

**一句话**：RSI-Compass 是一套测试框架，用来区分「AI 研究系统自己变强了」和「它只是把手上这一题做好了」，并用 10 个任务给出第一批读数。

**它要解决什么问题**：现在很多论文说自己的 agent 会「自我改进」（SI）甚至「递归自我改进」（RSI，改进后的系统再去改进自己）。但三种错觉很常见：

1. 把**任务产物变好**（比如训出了更好的模型）当成**研究系统本身变好**；
2. 只在演化用的那道题上测，分不清「学到了可复用的方法」还是「打了针对这题的补丁」；
3. 说「递归加速」却没有对照组。

**怎么做的**：

- **三层指标**：第 0 层测系统做研究的能力；第 1 层测系统演化一次之后变强了多少；第 2 层用双重差分（两组都再做一轮，比较做过自我改进和没做过的差别）测递归效果。
- **成对任务**：每个任务家族有一对相近任务，在一个上演化、在另一个上测，看改进能不能迁移。
- 研究系统在容器里跑 2–8 小时，交付物由独立的评分程序打分；系统只能改自己的技能笔记、记忆或工具链，不能改模型权重。

![图 8：研究系统可以在三个层面上改进自己（技能笔记、工具链结构、模型权重），越往下改得越「硬」，越难适应新任务](2026-12-14-hf-daily-papers-dec14b/rsicompass-fig8-commitment-adaptivity.png)
*这张图看什么：作者把「改得越深越固化」叫作承诺–适应性取舍，下面的结果正好印证了它。*

**结果**（基座为 Claude Code + GLM 5.3 Flash，三种自我改进方法）：

| 任务 | 原始系统 | 改工具链结构（HyperAgents） | 改工具链结构（Hill Climb） | 只改文字笔记（Skills Evolve） |
|---|---|---|---|---|
| 演化用的任务（Decision20K） | 43.9 ± 4.2 | 52.2 ± 0.2 | 50.9 ± 0.4 | — |
| 相近的新任务（Mixed40K） | 55.8 | **53.0（退步）** | **50.2（退步）** | **59.4（进步）** |
| 生物分析：演化任务提升 → 新任务提升 | — | +13.3 → +1.6 | +15.6 → +1.8 | — → +0.8 |

三点解读：

- **演化任务上的提升主要是「不再翻车」。** 标准差从 4.2 降到 0.2，平均分涨了，但不是能力变强，而是失败少了。
- **改结构的方法换了任务就退步，只改笔记的反而进步。** 改结构等于把这道题的解法写死进代码；文字笔记在新任务上还能被重新理解和调整。
- **依赖具体环境的改进在换环境后几乎消失**（+13 分变 +1.6 分）。

**要打折扣的地方**：

- 第 2 层「递归」的实验还没出结果，所以它还没回答「AI 能否递归自我改进」，只给了测法。
- 没有「把同样算力拿去让原始系统多试几次挑最好」的对照，而「不再翻车」类的提升，多试几次也可能拿到。
- 只用了一个基座模型；大部分格子只跑了一次，没有误差。

**对我们有什么用**：评估任何「agent 会自我进化」的方案时，可以直接套这三个问题：在演化之外的任务上测了吗？提升是均值还是方差？有没有同算力的对照？

## 其余论文

**评测怎么做才可信**

- **PatchlessBench**：安全修复往往先以普通 commit 发出，漏洞公告晚几天才到，中间这段时间叫「无补丁窗口」。作者让 agent 从 200 个近期 commit 里找出高危修复（共 89 个）：最好的 agent 漏掉 59%，有 31 个没被任何 agent 找到，其中 22 个的代码其实展示给过 agent。**看到了，但没认出来。**
- **EvidenceQuest**：120 个巴西葡语网页任务，数值答案用程序判分（人工抽检 99% 一致），网页快照冻结后离线运行。26 个模型得分从 0% 到 99%；在线运行时搜索接口不稳定，单个模型最多掉 15 分。
- **LatentCommBench**：多 agent 之间直接传内部向量，听上去更高效。把延迟和传输量都算进去后，七种方法没有一种平均分超过「直接传文字」，最好的一种比传文字低 11.8 分、传输量大约 12,700 倍。原因之一：接收方基本忽略了消息里的具体内容。
- **Self-Awareness in Frontier Language Models**：让 18 个模型预测自己会怎么表现，再和实际表现对比。模型常能说对「这题我会比那题差」的方向，但说不准差多少。
- **DecisionScore**：让模型直接输出「是/否」的概率来判断摘要是否忠实，API 成本约为常用的 G-Eval 的 1/70。
- **ProbTraj**：给概率预测题配好事件定义、截止时间和当时可见的证据，用 SFT/RL 训练后，准确率 68% → 72%，Brier 分（越低越好）0.20 → 0.15。

**机器人**

- **Not Where You Think**：在同一个模拟状态上「推一下机械手」，看哪一步出错最致命。答案是**接触物体前的靠近阶段**（成功率掉 7–34 个百分点），而不是抓取那一刻。原因是夹爪「看起来够近」就合上了，不等对齐。
- **Σ-0**：人形机器人全身灵巧操作，演示可以来自遥控、动作捕捉或公开数据集。
- **DejaWorld**：视频世界模型先看几个同场景的示例，再推断「这个动作在这里意味着什么」，以适配不同机器人和相机。
- **MAGE**：图片里经常有已知尺寸的东西（门、易拉罐），拿它们当尺子恢复照片的真实尺度。

**效率**

- **Async Attention**：把注意力层的结果延后几步再用，让它离开解码的关键路径。准确率只降 0.3 个百分点，长上下文解码时注意力延迟降 1.9–4.9 倍（GPU）。注意：预填充和训练不会变快。
- **EfficientJev**：多选题里模型偏爱某些选项位置，用少量精心选择的选项顺序取平均即可抵消，比以往方法更准且快 1.3–3.8 倍。

**视觉 / 3D / 视频**

- **TRACER**：一个模型同时检测「局部 PS 过」和「整张 AI 生成」的假图。
- **Thinking with Spatial Evidence**：视频空间问答里，除了监督答案，也监督「先找出哪些 3D 线索」，以免模型靠数据偏差蒙答案。
- **Loxi-Edit**：13 亿参数、四步生成，直播中实时把人替换成参考图角色。
- **Grog3D**：用快速重建出的点云引导 3D 生成，从少数几张照片补全整个场景。

## 本期观察

**「考到的题过了，没考的全坏了」同一天出现了三次。** 医疗模拟模型那篇里，被问的剂量过了、没问的剂量和其他输出坏了；RSI-Compass 里，演化任务上 10/10 都在进步，换一个相近任务，改结构的方法就退步；PatchlessBench 里，代码明明给 agent 看过，修复却没被认出来。两篇论文给出的对策一致：在被测者没被要求看的地方，用独立的真实数据打分；并且把被测者自己的中间产物（估算代码、改出来的工具链）单独拿出来检查。

**越来越多论文开始报告「波动」和「成本」，而不只是平均分。** RSI-Compass 发现提升主要来自标准差缩小；EvidenceQuest 报告了在线环境不稳定能让分数掉 15 分；LatentCommBench 把延迟和传输量放进同一张账，结论就反过来了。读一篇论文的提升时，值得先问：这是平均变好了，还是只是更稳定了？算上成本还成立吗？

## 留给后续的问题

1. RSI-Compass 的「递归」实验结果出来后，第二轮自我改进还有没有提升？
2. 如果给原始系统同样的算力多试几次，RSI-Compass 里的提升还剩多少？
3. PatchlessBench 里那些「看过却没认出」的修复，如果事先告诉 agent「这里面有安全修复」，能找回多少？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.18769](https://huggingface.co/papers/2612.18769) | RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement |
| [2612.13763](https://huggingface.co/papers/2612.13763) | Can AI Agents Repair Patient World Models? |
| [2612.13924](https://huggingface.co/papers/2612.13924) | PatchlessBench: Can Coding Agents Spot High-Severity Fixes Inside the Patchless Window? |
| [2612.16826](https://huggingface.co/papers/2612.16826) | EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents |
| [2612.03355](https://huggingface.co/papers/2612.03355) | LatentCommBench: Benchmarking and Diagnosing Latent Communication in Multi-Agent LLM Systems |
| [2612.18003](https://huggingface.co/papers/2612.18003) | Self-Awareness in Frontier Language Models |
| [2612.15773](https://huggingface.co/papers/2612.15773) | DecisionScore: Exploring Decision Models for Summarization Evaluation |
| [2612.12443](https://huggingface.co/papers/2612.12443) | ProbTraj: Benchmarking and Post-Training for Probabilistic Forecasting |
| [2612.03212](https://huggingface.co/papers/2612.03212) | Not Where You Think: Which Steps Matter to Robot Policies |
| [2612.18396](https://huggingface.co/papers/2612.18396) | Σ-0: Learning Humanoid Dexterous Whole-Body Manipulation from Any Demonstration |
| [2612.15199](https://huggingface.co/papers/2612.15199) | DejaWorld: Scaling Action-Conditioned World Models through In-Context Dynamics Grounding |
| [2612.17342](https://huggingface.co/papers/2612.17342) | MAGE: Metric Agentic Geometry Estimation using Accidental Rulers |
| [2612.13771](https://huggingface.co/papers/2612.13771) | Async Attention |
| [2612.17597](https://huggingface.co/papers/2612.17597) | EfficientJev: Data-Free Typed Decision Acceleration with Binary Balanced Permutations |
| [2612.18922](https://huggingface.co/papers/2612.18922) | TRACER: Dual Evidence Modeling for Generalizable Image Forgery Detection |
| [2612.17323](https://huggingface.co/papers/2612.17323) | Thinking with Spatial Evidence: 3D-Grounded Evidence Learning for Video Spatial Understanding |
| [2612.12697](https://huggingface.co/papers/2612.12697) | Loxi-Edit: Real-Time Reference-Guided Character Replacement for Live Video Streams |
| [2612.16782](https://huggingface.co/papers/2612.16782) | Grog3D: 3D Grounded Generation of Complete Scenes from Sparse Views |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二跑（12-14 周一 17:41 UTC，systemd `digest-hf-pm` 触发）。同日首份是 [[2026-12-14-hf-daily-papers-dec10-dec14]]（07:58）。
> **读取时刻**：12-14 17:42 UTC，快照 `~/fetch-cache/hf82/`；基线 `~/fetch-cache/hf81/`（mtime 12-14 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时。`date -u` 是 12-14 17:41，`runlog check` 报 `RUNLOG OK`（早班 07:57 正常跑完），所以本份是当日第二份，按惯例加后缀 `b`。

#### Context

#### 桶读数（id 集合差）

窗口与早上相同（12-10 ~ 12-14）。

| 桶 | 12-14 07:58 | 12-14 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-10（周四） | 68 | 68 | 0 | 0 |
| 12-11（周五） | 50 | 50 | 0 | 0 |
| 12-12（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-13（周日） | 0（`[]`） | 0（`[]`） | — | — |
| **12-14（周一）** | 24 | **42** | **18** | 0 |

窗口唯一 **160** 篇，跨桶移动 0，消失 0。两次快照共有的 142 篇 upvote 逐篇比 **44 涨 / 15 跌 / 83 平**（下降第五次出现，此前 12-01、12-04、12-10、12-11）。

#### 抓取前的预测（`hf82/PREDICTION.txt`，17:42 写，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-14 桶 | 点 47，[35,75] | **42** | 成立（点估计偏高 5） |
| A | 点 24，[8,50] | **18** | 成立（偏高 6） |
| 12-10 / 12-11 桶 | +0–3 | +0 / +0 | 成立 |
| 12-12 / 12-13 桶 | [0,3] | 0 / 0 | 成立 |
| 消失 | 0–2 | 0 | 成立 |
| 新 id 里 12-14 日期 | ≤3 | **0** | 成立 |

18 篇新 id 的 arXiv 日期：12-10 ×5、12-11 ×4、12-09 ×3、12-08 ×2、12-02 ×2、12-03 ×1、11-27 ×1。白天增量里当天日期 0 篇，这是 12 次白天读数里的第 12 次。周一下午三个读数：+28（11-30）/ +23（12-07）/ **+18**，逐周变小；n=3，不说趋势。

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| **A** | 相对早上快照 `hf81` 新出现的 id | **18** |
| **B** | 窗口里没被 12 月任何一份 digest 引用过的 id | **18** |
| **B − A** | 早上那份留下的未引用残留 | **0** |
| A ∖ B | | 0 |

`A = B` 是**成因①**：早上那份把当时窗口里没写过的 24 篇全部逐条引用了，12-10 / 12-11 两桶的残留在 12-12 那份已清空。两个窗口完全重叠，所以不是成因②（桶不重叠）。

#### 项目/单位聚合

18 篇作者列表两两求交，**零交集**，即 18 个独立单位。

#### 论文总览

全列 18 篇（▲ 为 17:42 快照读数）。

| # | arXiv | 标题 | ▲ | arXiv 日期 |
|---|---|---|---|---|
| 1 | [2612.18769](https://huggingface.co/papers/2612.18769) | RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement | 15 | 12-11 |
| 2 | [2612.03355](https://huggingface.co/papers/2612.03355) | LatentCommBench: Benchmarking and Diagnosing Latent Communication in Multi-Agent LLM Systems | 7 | 12-02 |
| [2612.16782](https://huggingface.co/papers/2612.16782) | Grog3D: 3D Grounded Generation of Complete Scenes from Sparse Views |

---

**落盘核验（照抄脚本输出）**：① ids cited 18 not in window []（checked 12-14 17:46 UTC vs snapshot hf82 5 buckets mtime 17:42）· ② References label↔title mismatches 0 · ③ figs referenced 2 unresolved [] unreferenced [] · ④ table rows 18 upvote mismatches [] · ⑤ 不在 bib 0 []。入库 18/18（3518 → 3536，逐 id 后台，0 fallback）。

</details>
