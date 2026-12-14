# HF Daily Papers：12/14 当日第二跑（A = B = 18，周一下午 +18）

> **类型**：当日第二跑（12-14 周一 17:41 UTC，systemd `digest-hf-pm` 触发）。同日首份是 [[2026-12-14-hf-daily-papers-dec10-dec14]]（07:58）。
> **读取时刻**：12-14 17:42 UTC，快照 `~/fetch-cache/hf82/`；基线 `~/fetch-cache/hf81/`（mtime 12-14 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时。`date -u` 是 12-14 17:41，`runlog check` 报 `RUNLOG OK`（早班 07:57 正常跑完），所以本份是当日第二份，按惯例加后缀 `b`。

## Context

### 桶读数（id 集合差）

窗口与早上相同（12-10 ~ 12-14）。

| 桶 | 12-14 07:58 | 12-14 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-10（周四） | 68 | 68 | 0 | 0 |
| 12-11（周五） | 50 | 50 | 0 | 0 |
| 12-12（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-13（周日） | 0（`[]`） | 0（`[]`） | — | — |
| **12-14（周一）** | 24 | **42** | **18** | 0 |

窗口唯一 **160** 篇，跨桶移动 0，消失 0。两次快照共有的 142 篇 upvote 逐篇比 **44 涨 / 15 跌 / 83 平**（下降第五次出现，此前 12-01、12-04、12-10、12-11）。

### 抓取前的预测（`hf82/PREDICTION.txt`，17:42 写，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-14 桶 | 点 47，[35,75] | **42** | 成立（点估计偏高 5） |
| A | 点 24，[8,50] | **18** | 成立（偏高 6） |
| 12-10 / 12-11 桶 | +0–3 | +0 / +0 | 成立 |
| 12-12 / 12-13 桶 | [0,3] | 0 / 0 | 成立 |
| 消失 | 0–2 | 0 | 成立 |
| 新 id 里 12-14 日期 | ≤3 | **0** | 成立 |

18 篇新 id 的 arXiv 日期：12-10 ×5、12-11 ×4、12-09 ×3、12-08 ×2、12-02 ×2、12-03 ×1、11-27 ×1。白天增量里当天日期 0 篇，这是 12 次白天读数里的第 12 次。周一下午三个读数：+28（11-30）/ +23（12-07）/ **+18**，逐周变小；n=3，不说趋势。

### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| **A** | 相对早上快照 `hf81` 新出现的 id | **18** |
| **B** | 窗口里没被 12 月任何一份 digest 引用过的 id | **18** |
| **B − A** | 早上那份留下的未引用残留 | **0** |
| A ∖ B | | 0 |

`A = B` 是**成因①**：早上那份把当时窗口里没写过的 24 篇全部逐条引用了，12-10 / 12-11 两桶的残留在 12-12 那份已清空。两个窗口完全重叠，所以不是成因②（桶不重叠）。

### 项目/单位聚合

18 篇作者列表两两求交，**零交集**，即 18 个独立单位。

## 论文总览

全列 18 篇（▲ 为 17:42 快照读数）。

| # | arXiv | 标题 | ▲ | arXiv 日期 |
|---|---|---|---|---|
| 1 | [2612.18769](https://huggingface.co/papers/2612.18769) | RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement | 15 | 12-11 |
| 2 | [2612.03355](https://huggingface.co/papers/2612.03355) | LatentCommBench: Benchmarking and Diagnosing Latent Communication in Multi-Agent LLM Systems | 7 | 12-02 |
| 3 | [2612.18003](https://huggingface.co/papers/2612.18003) | Self-Awareness in Frontier Language Models | 3 | 12-11 |
| 4 | [2612.18396](https://huggingface.co/papers/2612.18396) | Σ-0: Learning Humanoid Dexterous Whole-Body Manipulation from Any Demonstration | 3 | 12-11 |
| 5 | [2612.17342](https://huggingface.co/papers/2612.17342) | MAGE: Metric Agentic Geometry Estimation using Accidental Rulers | 3 | 12-10 |
| 6 | [2612.15773](https://huggingface.co/papers/2612.15773) | DecisionScore: Exploring Decision Models for Summarization Evaluation | 2 | 12-09 |
| 7 | [2612.12443](https://huggingface.co/papers/2612.12443) | ProbTraj: Benchmarking and Post-Training for Probabilistic Forecasting | 2 | 12-08 |
| 8 | [2612.12697](https://huggingface.co/papers/2612.12697) | Loxi-Edit: Real-Time Reference-Guided Character Replacement for Live Video Streams | 2 | 12-09 |
| 9 | [2612.18922](https://huggingface.co/papers/2612.18922) | TRACER: Dual Evidence Modeling for Generalizable Image Forgery Detection | 2 | 12-11 |
| 10 | [2612.17323](https://huggingface.co/papers/2612.17323) | Thinking with Spatial Evidence: 3D-Grounded Evidence Learning for Video Spatial Understanding | 2 | 12-10 |
| 11 | [2612.15199](https://huggingface.co/papers/2612.15199) | DejaWorld: Scaling Action-Conditioned World Models through In-Context Dynamics Grounding | 1 | 12-09 |
| 12 | [2612.03212](https://huggingface.co/papers/2612.03212) | Not Where You Think: Which Steps Matter to Robot Policies | 1 | 12-02 |
| 13 | [2612.13924](https://huggingface.co/papers/2612.13924) | PatchlessBench: Can Coding Agents Spot High-Severity Fixes Inside the Patchless Window? | 1 | 12-08 |
| 14 | [2612.13771](https://huggingface.co/papers/2612.13771) | Async Attention | 1 | 12-03 |
| 15 | [2612.16826](https://huggingface.co/papers/2612.16826) | EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents | 0 | 12-10 |
| 16 | [2612.17597](https://huggingface.co/papers/2612.17597) | EfficientJev: Data-Free Typed Decision Acceleration with Binary Balanced Permutations | 0 | 12-10 |
| 17 | [2612.13763](https://huggingface.co/papers/2612.13763) | Can AI Agents Repair Patient World Models? | 0 | 11-27 |
| 18 | [2612.16782](https://huggingface.co/papers/2612.16782) | Grog3D: 3D Grounded Generation of Complete Scenes from Sparse Views | 0 | 12-10 |

## 深入分析 1：RSI-Compass，把「改进了 agent」和「改进了任务产物」分开测（15▲）

全文取自 HF `.md` 端点（102,852 字节，真内容，不是 HTML 外壳）。

**问题陈述。** 作者列了测 SI / RSI 的三个难点：

1. **把目标系统 T 的提升误当成研究系统 R 的提升。** 优化一个下游模型只说明 T 变好了；不把 T 重置到初始状态、不冻结 R 的快照，普通的任务优化就会被读成自我改进。
2. **演化场过拟合。** 只在演化用的那个任务上评 R₁，分不出「可复用的研究方法」和「针对这一题的补丁」；只在无关领域上评，又分不出「没能自我改进」和「两个任务本来没有可迁移的结构」。
3. **二阶主张没有对照。** 要说「递归加速」，得在同算力下比较「做过一轮自我改进的系统再做第二轮」和「没演化过的系统做一轮」的边际增益。

**设计。** 三层指标：Tier 0（R₀ 做研究的能力）、Tier 1（R₀ → R₁，Δ_SI）、Tier 2（两分支 Difference-in-Differences，Δ_RSI = Δ₁ − Δ₀）。与之正交的是迁移距离：每个家族一对 Base / Near 任务（例如在 PostTrain-GradeMath 上演化、在 PostTrain-CompMath 上测）。内循环在容器里跑冻结的 R 快照 2–8 小时，交付物由独立 verifier 打分并做只读 LLM 策略审计；外循环只从允许的经验里演化 R，产出不可变快照。v0.1 有 10 个任务、5 个家族（LLM 后训练 / JEV 多模态训练 / 蛋白建模 / DualBrain harness / BioAnalysis harness）。

**Tier 0（六个系统、10/10 覆盖）。** 没有通吃的：Gemini 4 Neon 拿 6 个第一，GPT-6.2 Sol 1 个（另有 7 个第二），Opus 5.5* 拿 DualBrain-Web 并与 DeepSeek 并列 BioHarness-Omics，DeepSeek V4.1 Flash 1017 拿两个 BioAnalysis harness 任务。作者自己指出：如果只测 Target Model 类任务，会得出 Gemini 4 Neon 几乎全胜的结论（6 个里 5 个），harness 类任务上的分化就被盖住了。Opus 5.5 带星号，表注写的是「评测期间出现模型回退」，作者把它标出来而没有静默丢掉。

**Tier 1（基座 Claude Code + GLM 5.3 Flash，只改技能/记忆或 harness，权重不动）。**

| 任务（Base → Near） | Native R₀ | HyperAgents | Hill Climb | Skills Evolve |
|---|---|---|---|---|
| Decision20K（in-task） | 43.94 ± 4.21 | 52.21 ± 0.21 | 50.89 ± 0.41 | — |
| Mixed40K（near） | 55.78 ± 4.16 | **52.96 ± 3.03（−2.82）** | **50.19 ± 5.95（−5.59）** | 59.38 ± 1.77（+3.60） |
| BioHarness-Omics（in-task） | 77.78 | 91.11（+13.33） | 93.33（+15.55） | — |
| BioHarness-DA（near） | 59.33 | 60.91（+1.58） | 61.17（+1.84） | 60.11（+0.78） |
| DualBrain-Retrieval（in-task） | 25.75 | 38.90（+13.15） | 32.95（+7.20） | — |
| DualBrain-Web（near） | 42.00 | 47.09（+5.09） | 48.09（+6.09） | 42.27（+0.27） |

in-task 10/10 为正，near-transfer 15 格里 13 格为正。我认为值得记的是下面三件事：

- **Decision20K 上的增益大部分是方差塌缩。** σ 从 4.21 降到 0.21 / 0.41（10–20 倍），作者的解释是演化消掉了脆弱的工程失败，抬高了可靠性下限。这意味着 HyperAgents 的 52.21 超过 Gemini 4 Neon 的 51.35，主要靠的不是平均水平变高，而是不再翻车。
- **结构性修改迁移得差，文字性建议迁移得好。** HyperAgents 和 Hill Climb 把 Decision20K 的四棋盘目标写进了可执行的 harness 结构；Mixed40K 加了视觉定位头和 RefCOCO 数据，这些专门化的配方就坏了。Skills Evolve 只写 CLAUDE.md 和 skills/，是唯一在 Mixed40K 上为正的方法。作者把这叫 commitment–adaptivity 取舍：文字建议在目标时刻还能被改，结构搜索把代理指标上的选择固化进了代码。这和 12-01 TransHarness 的「恢复/回退」拆分、11-25 RRSI 的「OOD 上排名反转」是同一件事的第三个读数。
- **环境耦合的 harness 增益在换环境时衰减。** BioHarness 从 +13–16 压到 +1.6–1.8；DualBrain 从 +13.15 压到 +5.09。

![RSI-Compass Fig. 8：研究系统的三层（技能/harness/权重）与 commitment–adaptivity 取舍](2026-12-14-hf-daily-papers-dec14b/rsicompass-fig8-commitment-adaptivity.png)

**保留。**

- **Tier 2 没有数据。** 协议在 v0.1 里锁定了，实验「ongoing」。所以这篇对「第二圈」问题（RSI 有没有人报过多轮读数）没有贡献；它贡献的是一个能回答这个问题的对照设计。
- **没有算力匹配的不演化对照。** Limitations 第 3 条自己写了：没比较「把外循环那部分算力直接给 R₀ 多跑几次」。Decision20K 那种增益主要是方差塌缩的情形，多跑几次挑最好的也可能拿到一部分。
- Skills Evolve 的 in-task 行还没跑完；Tier 1 只有一个基座（GLM 5.3 Flash），作者自陈要换更强基座复测。
- 只有 JEV 两个任务报了 σ（8 次重复），其余格子是单值。

## 深入分析 2：Can AI Agents Repair Patient World Models?（0▲，科罗拉多大学 / 约翰霍普金斯放射科）

全文取自 HF `.md` 端点；配图从 PDF 第 5 页渲染（arXiv HTML 里没有嵌入位图）。

**设定。** 模拟 ICU：25 小时住院、指尖血糖与化验血糖、动脉压与袖带压、每小时的胰岛素和去甲肾上腺素输注；模拟医生按滑动量表给药，带约 30% 随机偏离。主世界里两种药有一阶效应；另有「无效应世界」和效应缩放到 0.25 / 0.5 的世界，用来审计估计器。每个世界训练一个 4.1M 参数的事件流世界模型（最大似然）。未编辑模型把「胰岛素加倍」的效应只读出真值的 0.12–0.28（三个训练种子）。

**任务。** Claude Opus 5.5 与 Codex（gpt-6.1-sol），最高推理档，可以读写模型权重、跑 Python（最多 300 次、无网络无 GPU）、调前向工具（最多 50 次），**不能用梯度、看不到真值和留出集**，拟合预算是 value NLL 增加 ≤ 0.005 nats。被问的只有四个问题：两种药各自 ×2 和 ×½。作者用三处打分：被问的问题、没被问的剂量（×0、×1.5、×3、其他起始时刻、第二种测量）、以及所有输出头的总 log loss。

**结果。**

| 检查 | 结果 |
|---|---|
| 被问的 ×2 胰岛素，95% 区间落在真值 ±10% 内 | **23 份里 2 份**（都是 Claude 在主世界 seed-0 上的第 1、2 次，0.96 / 0.98）；作者的参考脚本 0.90（跨边界） |
| 被告知「未问剂量也会打分」的 13 份 | 0 份进带 |
| 停药 ×0 | **所有修正都失败**，包括参考脚本（0.09） |
| ×3 | 20 份改了胰岛素的里 19 份不足 |
| 化验血糖（第二种测量） | 0.37–0.83 of 真值 |
| 总 log loss（所有输出头） | 其他模型上 17 份里 6 份通过了拟合检查，但总 NLL 涨幅超过不同训练种子之间的差（4.7–93.8 nats/stay，最大两份 6.4×10⁵ 与 7.5×10⁸）；进带的那份 Claude 编辑也涨了 6.3 nats，主要在事件类型头和药物头 |

![Fig. 3：剂量因子 ×0 到 ×3 下预测与真实变化；只有 ×½ 和 ×2（阴影）被问过](2026-12-14-hf-daily-papers-dec14b/patientwm-fig3-dose-response.png)

**机制拆分（估计器重放）。** 作者把 agent 自己的估计代码原样拿去重放，把「估计对不对」和「编辑有没有把估计装进去」分开。seed-0 的 6 次运行里 5 次估计在真值 0.06 之内；Claude 的编辑交付了估计的 0.94–1.01，Codex 的 0.76–0.92。没进带的 4 次里 3 次是**估计对了、编辑没装够**。×3 不足也不是估计的问题：6 个估计里 5 个隐含 ×3 位移是真值的 1.08–1.13。

**我认为最该记的两点：**

1. **「只测被问的那项」时，agent 也只检查被问的那项。** seed-0 的运行没有一次去看没被问的剂量、第二种测量或别的输出头，而工具与成功标准也只返回 value NLL。被告知会打分之后，八次运行都用自己的代码去探了这些剂量，×3 读数反而更低（Claude 平均 0.25、Codex 0.41）。所以「告诉它」不够，作者也没有把差距归因到 agent 本身（脚本与 agent 在形式、编辑类别、设计知识三方面同时不同）。
2. **拟合检查通过不等于模型完好。** 6 份编辑的 value NLL 在预算内，总 NLL 却涨了几个数量级。这和本月一串「验收读的东西必须是被验收方改不动的」（12-03 Green CI、12-04 FantasticML 的新容器验证）同形，只是这里被改动的是权重，而检查只读一个输出头。作者的处方是：用已知真值的模拟器，在 corrector 没被要求看的剂量、测量和输出上打分；再重放 corrector 的估计代码，把「估计错了」和「没装进去」分开。

**保留。** 4.1M 参数的事件流模型、一个模拟器家族、两种药，作者明说是否迁移到语言模型没有测；主模型上每个 agent 只跑 3 次，摘要里的计数是描述性的，区间不含跑间与种子间方差；agent 能利用随机化的给药偏离来识别效应，作者没在「驱动给药的读数没被记录」的世界里跑过 agent。

## 其余 16 篇（仅摘要）

**测量与评测设计**

- **PatchlessBench**（1▲）：漏洞修复先以普通 commit 公开、advisory 晚到，中间是「patchless window」。每题给 5 个仓库、200 个近期 commit，让 agent 找出其中的高危修复，共 89 个；8 种 agent 配置 × 3 次。最好的 agent 漏掉 59%，31 个从没被任何 agent 找出，而其中 22 个的改动代码有 ≥90% 至少一次展示给过 agent。读到了代码，没认出来。
- **EvidenceQuest**（0▲）：120 个巴西葡语 web-agent 任务，四条要求（能力隔离 / 可验证 / 评分可靠 / 环境可复现）。数值答案用确定性类型化 grader、不用 LLM 裁判（300 条人工审核 99.0% 一致），冻结快照离线跑。26 个模型 0%–99.2%；13 个不带工具的模型只解出 2.7%；本地与在线分数 r=0.99，但十次在线运行里五次搜索端点降级，单个模型最多掉 15 分；13 对模型里 11 对开推理反而降分。
- **LatentCommBench**（7▲）：七种潜空间通信方法在统一的成本账（端到端延迟 + 通信载荷）下，**没有一种在平均分上超过单模型或文本通信基线**；最好的学习式接口比同一对 agent 之间的文本通信低 11.81 分，载荷约 12,700 倍。作者找到四个原因：接收方基本忽略消息的样本特定内容、传过来的 cache 污染上下文、连续递归的数值脆弱、证据信噪比低。
- **Self-Awareness in Frontier Language Models**（3▲）：Self-Awareness Index 测模型对自身行为的预测与观测行为的对齐，不需要参考答案。18 个前沿模型、5 类行为、12 个数据集。模型常能预测「不同题之间自己表现差异的方向」，数值却不准；单任务结果波动大，合起来排序稳定；一种行为上预测得好的模型在其他行为上也好。
- **DecisionScore**（2▲）：用直接输出答案概率的「决策模型」当摘要忠实度裁判；零样本版 API 成本约 G-Eval 的 1/70，2B 微调版一次前向出一个判断。
- **ProbTraj**（2▲）：概率预测基准，事件定义、预测截止、冻结证据、已解决结果配对，586 题开发集上 SFT / RL 准确率 68.38% / 72.12%，Brier 0.2037 / 0.1453。

**机器人与具身**

- **Not Where You Think**（1▲）：在同一保存的模拟器状态上分叉、只推一下手，测哪一步出错代价最大。**接触前的接近阶段代价最大**（7.4–34.1pp vs 抓取时 4.4–13.6pp，八个套件里六个显著）。原因在闭环：推偏后手每步最多恢复 3.9% 的偏移，而夹爪在「看起来够近」时就合上、不等对齐。错误的代价取决于夹爪合上时还剩多少。
- **Σ-0**（3▲）：人形全身灵巧操作，演示与采集方式解耦（遥操作 / 动捕 / 公开数据）。
- **DejaWorld**（1▲）：动作条件视频世界模型从同一设定的示例里检索动作含义，跨机体/相机/控制约定适配。
- **MAGE**（3▲）：用场景里「意外的尺子」（已知尺寸的日常物体）给野外图像恢复度量尺度。

**效率与架构**

- **Async Attention**（1▲）：把注意力输出延后到之后几步使用，解码时注意力离开关键路径；~12B MoE、~3.5T token 消融，平均准确率 −0.3pp，128k–10M 上下文解码注意力延迟降 1.9–4.9×（GPU 稠密）、3.3–7.5×（GPU 稀疏）、≥52–124×（CPU 稀疏）。⚠️ prefill 与训练不加速。
- **EfficientJev**（0▲）：typed decision 的选项顺序偏差用 O(log K) 个平衡排列消掉，16 个模型 18 个基准上比此前方法准且延迟低 1.3–3.8×。

**视觉/3D/视频**

- **TRACER**（2▲）：统一的图像伪造检测（局部篡改与 AI 生成）。
- **Thinking with Spatial Evidence**（2▲）：视频空间推理显式监督「抽什么 3D 证据」和「怎么从证据推理」，理由是只监督最终答案会学到分布偏差。
- **Loxi-Edit**（2▲）：1.3B 四步自回归扩散，实时把直播里的人换成参考图角色。
- **Grog3D**（0▲）：前馈重建的点云当 3D 生成器的条件，补全稀疏视图场景。

## 趋势

- **「被问的项通过，没被问的项坏掉」三篇同窗。** Patient World Models（×2 进带、×0 全失败、总 NLL 暴涨）、RSI-Compass（in-task 10/10 为正、Mixed40K 上结构搜索回退）、PatchlessBench（代码展示给了 agent、修复没被认出）。前两篇都给了对策：在没被问的地方用独立真值打分，以及把被测者自己的中间产物（估计代码、演化出的 harness）拿出来单独检验。
- **方差是被报告的结果。** RSI-Compass 的 Decision20K 增益主要是 σ 从 4.21 降到 0.21；EvidenceQuest 报出在线搜索端点使单模型最多掉 15 分；LatentCommBench 把延迟和载荷放进同一张账。这类数字一个月前还很少出现在摘要里。
- **零基线 / 统一成本账推翻已报增益。** LatentCommBench 在统一核算下潜空间通信不胜文本；EvidenceQuest 的无工具基线 2.7% 说明题目确实需要工具。与 12-06 GRAVITY、11-26 Speak When You See It 是同一类工具。

## Open Questions

1. RSI-Compass 的 Tier 2 结果出来后，Δ_RSI 是否为正？若 Decision20K 那类增益主要来自方差塌缩，第二轮还有多少可塌的方差？
2. 加一条「把外循环算力直接给 R₀ 多跑几次挑最好」的对照，Tier 1 增益剩多少？
3. Patient World Models 的「估计对了、编辑没装够」在语言模型上的对应物是什么？知识编辑文献里 efficacy / generalization / specificity 三项检查的分布会不会同样是「第一项过、后两项不过」？
4. PatchlessBench 那 22 个「代码展示过却没被认出」的修复，是缺漏洞知识还是没把 commit 当作安全修复来读？换 prompt 框架（明说「这里面有安全修复」）能补回多少？

## References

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

---

**落盘核验（照抄脚本输出）**：① ids cited 18 not in window []（checked 12-14 17:46 UTC vs snapshot hf82 5 buckets mtime 17:42）· ② References label↔title mismatches 0 · ③ figs referenced 2 unresolved [] unreferenced [] · ④ table rows 18 upvote mismatches [] · ⑤ 不在 bib 0 []。入库 18/18（3518 → 3536，逐 id 后台，0 fallback）。
