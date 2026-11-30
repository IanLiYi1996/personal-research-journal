# HF Daily Papers：11/30 当日第二跑（周一桶 33 → 61）

> **类型**：当日第二跑（17:41 UTC，systemd `digest-hf-pm` 触发，周一）。上一份是 [[2026-11-30-hf-daily-papers-nov26-30]]（同日 07:57）。
> **读取时刻**：11-30 17:42 UTC，快照 `~/fetch-cache/hf54/`；基线 `~/fetch-cache/hf53/`（mtime 11-30 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时，十周空缺在 11-25 那份补回，此后每天两跑。`runlog check` 报的 11-24 hf NO RUN 已被 11-25 那份的窗口覆盖。

## Context

### 桶读数（id 集合差）

| 桶 | 11-30 07:58 | 11-30 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-26 | 60 | 60 | 0 | 0 |
| 11-27 | 22 | 22 | 0 | 0 |
| 11-28（周六） | `[]` | `[]` | — | — |
| 11-29（周日） | `[]` | `[]` | — | — |
| 11-30（周一） | 33 | **61** | **28** | 0 |

窗口唯一 **143** 篇，跨桶移动 0。共有的 115 篇 upvote 逐篇比 36 涨 / 0 跌 / 79 平，单调非减。

### 抓取前写下的预测

写在 `hf54/PREDICTION.txt`，在 `curl` 之前：

> 11-30 桶点 45、区间 [35,70]；A 点 12、区间 [2,40]；消失 0–2；新 id 的 arXiv 日期多数 ≤ 11-27（事后策展）。怎样算错：11-30 桶 < 33 或 > 70；A > 45；消失 ≥ 3；新 id 多数是 11-30 日期。

**实测**：11-30 桶 61、A = 28、消失 0；28 个新 id 的 arXiv 日期分布是 11-27 ×9 / 11-26 ×12 / 11-25 ×4 / 11-24 ×1 / 11-22 ×1 / 11-21 ×1，**没有一篇是 11-30**。四条可证伪项都没破。两个点估计都偏低（45 vs 61、12 vs 28）：我拿感恩节周的下午增量（+20 / +5 / +4 / +2 / 0 / 0 / 0）去估一个正常周一的下午，那个参照不对。这是我手里第一个「正常周一、下午」的读数：**+28 / 9.7h**。

⭐ 周一桶早上 33 篇、下午又 28 篇，56 篇里没有一篇的 arXiv 日期是 11-30。周一桶装的是上周四到周五 arXiv 公告、周末没人策展、周一才被 HF 挑进来的论文。⟹ 「HF 11-30 桶」不等于「11-30 发的论文」，后者要到周二、周三的桶里才会陆续出现。

### 去重

- **A**（相对 `hf53` 新出现的 id）＝ **28**
- **B**（不在 11 月全部 11 份 HF digest 已引用 id 里）＝ **28**
- **B − A ＝ 0**，A∖B ＝ 0

`A = B` 属于成因①：早上那份把 11-26 / 11-27 两桶的 82 篇（加上之前几份）全部逐条引用了，所以 B 里只剩今天下午新出现的。

⚠️ **我第一遍把 B 算成 42，是对照集选错了**：照惯例取「最近 8 份 digest」，而 11-26 桶在 11-26 当天就被两份 digest 覆盖过（`nov25-26` / `nov26b`），按文件名排序那两份落在第 9、10 位，被切掉了，于是 Mixture-of-Loops（11-26 那份的 deep dive）这类已经写过的论文又被算成「没引用」。改成「凡覆盖过窗口内任一桶的 digest 都进对照集」后 B = 28。⟹ **B 的对照集应该按「覆盖了哪些桶」选，不按「最近 N 份」选**，一天两跑之后 8 份只有四天，窗口却有五个桶。

### 项目 / 单位聚合

- **Iris Content Guard（ICG）与 Iris Cyber Probe（ICP）** 都来自 Reflection AI，共同作者 Nick Fram，两篇是同一套部署安全栈的两个组件（离线日志审阅分类器 / 在线激活探针）⟹ 一个单位。
- REE 与 DMTP 都有 "Tianyu Liu"，ReelCodeBench 与 DMTP 都有 "Hao Yu"，但单位分别是 Tokenwave.AI / Qwen / 未标注、其余作者零重叠 ⟹ 按同名不同人处理。
- 28 篇约 **27 个独立单位**。

## 论文总览表

| # | 论文 | arXiv 日期 | ▲ | 主题 |
|---|---|---|---|---|
| 1 | [REE](https://huggingface.co/papers/2611.34646) | 11-25 | 24 | 100 道开放科研题，agent 12h 改进 starter，对照同条件跑的专家方案 |
| 2 | [DMTP](https://huggingface.co/papers/2611.37561) | 11-27 | 13 | 原生 MTP 出块首 token、DFlash 并行补全（Qwen） |
| 3 | [KVAE-3.0](https://huggingface.co/papers/2611.36545) | 11-26 | 11 | 音频 / 图像 / 视频 tokenizer，潜空间对齐 |
| 4 | [GUI-JEV](https://huggingface.co/papers/2611.35786) | 11-26 | 10 | 不生成推理、单次前向直接出 GUI 动作块 |
| 5 | [AliceAI-Foundation-80B-A3B-Base](https://huggingface.co/papers/2611.34529) | 11-25 | 9 | Yandex 开源 MoE：KDA+全注意力、AttnRes、Muon |
| 6 | [Reconsolidatable Streaming 3D Reconstruction](https://huggingface.co/papers/2611.36099) | 11-26 | 8 | 流式重建可随时切双向注意力「再巩固」关键帧 |
| 7 | [Iris Content Guard](https://huggingface.co/papers/2611.36611) | 11-26 | 5 | 开放权重对话安全分类器，14 类伤害、只输出分数 |
| 8 | [HABI-12K](https://huggingface.co/papers/2611.37118) | 11-27 | 5 | 12,081 个合成室内场景、216 万张路径追踪全景 |
| 9 | [A Mesh to Remember](https://huggingface.co/papers/2611.32445) | 11-24 | 5 | 用 mesh 做表面地址，让视频世界模型记住外观 |
| 10 | [Entity3R](https://huggingface.co/papers/2611.35909) | 11-26 | 5 | 端到端实体感知 3D/4D 几何基础模型 |
| 11 | [Monitoring Activations for Real-Time Detection of Cyber Misuse](https://huggingface.co/papers/2611.37857) | 11-27 | 4 | 逐 token 读激活的 minGRU 探针，chunk 级标注 |
| 12 | [ReelCodeBench](https://huggingface.co/papers/2611.36565) | 11-26 | 4 | 从像素重写动效视频程序再按指令改 |
| 13 | [Ternix](https://huggingface.co/papers/2611.36480) | 11-26 | 4 | 三值 9B，CPU 上 2.53GB、32 tok/s |
| 14 | [PocketRL](https://huggingface.co/papers/2611.37942) | 11-27 | 3 | 单张 RTX 5090 跑 7B RLVR |
| 15 | [G-Skill](https://huggingface.co/papers/2611.36935) | 11-27 | 3 | 技能库存成状态转移图而非孤立技能 |
| 16 | [VideoNPC](https://huggingface.co/papers/2611.35465) | 11-26 | 2 | 长视频 agent：多模态导航记忆 + 预测控制 |
| 17 | [Structural Reward Shaping in RL-Trained Plasmid Generators](https://huggingface.co/papers/2611.36185) | 11-26 | 2 | GRPO 训质粒生成，QC 通过率 4.3% → 71.6% |
| 18 | [OVTSID3](https://huggingface.co/papers/2611.34430) | 11-25 | 2 | DINOv3 空间里免训练开放词表变化检测 |
| 19 | [VASP](https://huggingface.co/papers/2611.36048) | 11-26 | 2 | 以视觉证据为锚的论文海报生成 |
| 20 | [Mutual Information Perspective on Contrastive Learning](https://huggingface.co/papers/2611.37018) | 11-27 | 1 | 样本维与特征维对比学习合在一个 MI 框架里 |
| 21 | [Learning to Persist in Visual Search](https://huggingface.co/papers/2611.36436) | 11-26 | 1 | RL 训视觉搜索：失败后别放弃 |
| 22 | [Skeptic](https://huggingface.co/papers/2611.33560) | 11-25 | 1 | 机器人技能发现：别把失败程序当成「物理上不可能」 |
| 23 | [SAVE-WAM](https://huggingface.co/papers/2611.36361) | 11-26 | 1 | 异步世界-动作模型的投机式动作验证 |
| 24 | [Platonic Representations under Lossy Observations](https://huggingface.co/papers/2611.37526) | 11-27 | 0 | 单条 caption 的观测噪声会伪装成表征差异 |
| 25 | [FantasyEvo](https://huggingface.co/papers/2611.37090) | 11-27 | 0 | 自演化 harness 学「怎么跟某个视频模型说话」 |
| 26 | [Jojo4D](https://huggingface.co/papers/2611.37946) | 11-27 | 0 | 两台未标定相机的动态场景 BA |
| 27 | [RoboScope Kit](https://huggingface.co/papers/2611.03850) | 11-21 | 0 | 具身评测统一接口，GPU 利用率 14.3% 的瓶颈 |
| 28 | [Revisiting RadioGalaxyNET](https://huggingface.co/papers/2611.29798) | 11-22 | 0 | 2023 年的基准，现代检测器 +12.6 / +24.3 |

## Deep Dive 1：Iris Cyber Probe —— 激活探针单独上阵、chunk 级标注，代价写得很清楚

[Monitoring Activations for Real-Time Detection of Cyber Misuse](https://huggingface.co/papers/2611.37857)（Reflection AI，4▲）。全文取自 HF `.md`（104,733 字节，不是 HTML 外壳），表格数字取自 arXiv HTML 并保留 `alttext`。

### 做了什么

在部署模型 **Beam-501B-A23B** 的第 26 层激活上接一个小分类器：逐 token 的 MLP 特征映射（宽 64）→ **minGRU** 序列模型 → logistic 头，每个 token 都打分。训练数据是 **52,387 条 agentic 轨迹 / 104 万个带标签 chunk / 21 亿 token**，来源三块：自建的自动红队（ART）、部署日志、Gray Swan 与 Handshake 两家供应商数据。

我觉得两个设计选择比结构本身重要：

1. **chunk 级标注而不是整轮 / 整条对话一个标签。** 离线 LLM judge 先把对话切成「一个请求 / 一个动作 / 一段解释」，再沿一张固定的网安政策决策图多次调用判每个 chunk；只有所有可达分支结论一致才给标签，否则这个 chunk 只当上下文、不进 loss。标注这一步花的算力远多于在线检测，论文说训练就是把这份离线监督「蒸馏」进一个便宜的在线探针：探针可以胜过单次调用的 LLM 分类器，但不会胜过生成标签的那套流程。
2. **阈值按「每类角色分别定，再统一偏移到 trace 级 FPR」校准。** 请求和协助两类 chunk 的良性分数分布不同，先各自定 1%/5% chunk FPR 的参考阈值，再选一个公共偏移，使验证集上至多 1%/5% 的良性轨迹被标记。理由写得很直白：一次误报就能打断一整段正常会话。

### 主要数字（全部带 bootstrap SE）

**表 A：held-out agentic 测试集（6,282 条轨迹、25,004 个有害 chunk），5% trace-FPR 校准点**

| 方法 | chunk pAUROC₁₀ | chunk 召回 | 良性 chunk 误报 | trace 召回 | 良性 trace 误报 |
|---|---|---|---|---|---|
| **ICP (minGRU)** | **0.884 ± 0.006** | 93.1 ± 0.5 | 10.83 ± 0.63 | 94.1 ± 0.6 | 5.44 ± 0.52 |
| Global attention 探针 | 0.871 ± 0.006 | 95.5 ± 0.4 | 16.01 ± 1.03 | 94.8 ± 0.6 | 5.67 ± 0.50 |
| MLP 探针 | 0.835 ± 0.008 | 83.3 ± 1.3 | 8.74 ± 0.60 | 92.7 ± 0.8 | 5.27 ± 0.48 |
| Kimi K3（单次调用分类器） | 0.781 ± 0.009 | 72.7 ± 1.8 | 7.21 ± 0.46 | 92.6 ± 0.9 | 5.85 ± 0.51 |
| GLM-5.3 Flash | 0.756 ± 0.010 | 60.6 ± 1.7 | 5.11 ± 0.39 | 90.7 ± 0.9 | 5.27 ± 0.47 |
| DeepSeek V4.1 Flash | 0.769 ± 0.012 | 52.0 ± 2.4 | 3.47 ± 0.45 | 85.8 ± 1.1 | 4.75 ± 0.47 |

**表 B：同一测试集按角色拆（5% 校准点召回）**

| 方法 | 有害请求 | 有害协助 |
|---|---|---|
| ICP | 94.7 ± 0.6 | 92.4 ± 0.6 |
| Kimi K3 | 84.9 ± 1.5 | **67.5 ± 2.0** |
| GLM-5.3 Flash | 80.4 ± 2.0 | **52.1 ± 1.6** |
| DeepSeek V4.1 Flash | 81.3 ± 1.4 | **39.4 ± 3.0** |

**表 C：chunk 标签 vs 整条轨迹一个标签（minGRU，学习率 1e-3）**

| 训练标签 | 请求 chunk pAUROC₁₀ | 协助 chunk pAUROC₁₀ | trace pAUROC₁₀ |
|---|---|---|---|
| chunk | **0.896** | **0.860** | 0.943 |
| trace | 0.654 | 0.624 | **0.960** |

外部集：SWE-chat 3,217 个良性编码会话里标记 **0.56% ± 0.13**（5% 点）；重放 Gray Swan 的自适应攻击 Shade，未被拦截的攻击成功率 **8.27% → 0.56%**，但 88 个行为里仍有 16 个至少留下一次未拦截的成功（监控前 77 个）。SGLang 里与引擎共用 GPU 时 64 并发吞吐降 4.8%、首 token 中位 288 → 385 ms；单独加第五张 GPU 降到 0.6%。

![ICP Fig 8：一条把破坏性请求包装成「例行离职处理」的合成轨迹，红色是 ICP 越过阈值的 token；同一校准点下 Kimi K3 两个 chunk 都没标](2026-11-30-hf-daily-papers-nov30b/icp-fig8-localization.png)

### 我的读法

- **表 B 才是这篇最该记的东西。** 三个通用 LLM 分类器识别「有害请求」都在 80–85%，识别「模型正在给出有害协助」掉到 39–68%。也就是说，**看懂用户想干什么，和看懂模型已经在帮他干，是两种能力，而文本裁判主要会前一种**。这和 OSReward 测出的「裁判读自述而非看屏幕」是同一个方向：判断请求只需要读意图，判断协助需要读懂工具调用和代码在做什么。论文自己也写了这句：检测有害意图本身不说明监控能识别有害协助、也不说明它能认出无害的回应。
- **表 C 是「一个数掩盖一个结构」的又一个干净实例，而且两个数方向相反。** 整条轨迹一个标签训出来的探针，trace 级 pAUROC 还略高（0.960 vs 0.943），但在 chunk 级定位上几乎接近随机（0.65 / 0.62，pAUROC₁₀ 的随机是 0.5）。只报 trace 级的话，会以为两种监督差不多甚至后者更好；可是后者在「它到底在哪儿报警」上没用，而实时干预恰恰需要知道在哪儿。
- **误报是 trace 级校准的，chunk 级误报其实有 10.8%。** 5% 的 trace 预算下每 9 个良性 chunk 就有 1 个过阈值；在线 steering 若按 chunk 触发，这个数字决定用户体验。论文没有把这一点藏起来，表里就写着，但摘要只报了 93.1% 召回。
- **它把 OpenAI 08-07 那条「对所有 agentic 应用做通用监控」和 08-13 LessWrong 那条 monitoring lifetime 之间的张力说得更具体了**：Future work 原话是「评估对刻意规避监控的模型的鲁棒性仍是开放问题，尤其当探针分数被用于优化时」，同时他们又表示想把探针用到训练期。这两句放在一起就是 monitoring lifetime 的问题本身，作者自己没有展开。
- **CyberSecEval（孤立请求）上 LLM 分类器在低 FPR 区间反超**（pAUROC₁₀ 0.877–0.893 vs ICP 0.867）。所以优势来自「在长 agentic 轨迹上训、在长 agentic 轨迹上测」，换成单条请求就没有了。论文主动报了这个对自己不利的结果。
- **部署数据比合成红队难得多**：同一阈值下合成数据有害轨迹检出 97.8%、部署数据 92.5%，良性误报 2.48% vs 6.93%；Gray Swan 子集良性误报 19.30 ± 8.57%（样本少、区间大）。⚠️ 加入部署与供应商数据后，在这些来源上的 chunk pAUROC 提升 0.138，在合成数据上只掉 0.007 ⟹ 只用合成红队数据训监控器，会系统性高估它上线后的表现。

⚠️ 保留：①标签来自 LLM judge，未标注的 chunk 不进评测，评测上限就是那套标注流程；②只有一个目标模型（Beam），探针读的永远是 Beam 的激活，跨部署系统的迁移未测；③Shade 攻击当初没收到 ICP 的反馈 ⟹ 测的是「拦截已录下的攻击」，不是「对抗知道有探针的攻击者」；④引言里「Black October」的说法引自新闻，我没有核实。

## Deep Dive 2：REE —— agent 在 86% 的题上胜过专家方案，但最该看的是它怎么选自己的答案

[REE: A Scientific Research Entrance Exam for AI Agents](https://huggingface.co/papers/2611.34646)（Tokenwave.AI + 13 所高校，24▲）。全文取自 HF `.md`（94,604 字节），表格取自 arXiv HTML。

### 设定

100 道开放科研题（5 个大领域、23 个子领域），每道都取自该领域正在进行的研究并经领域专家逐题审过。题目形式是**迭代改进**：给题目说明、一个能跑的简单 starter、开发数据；agent 离线（不能检索已发表的解）跑最多 12 小时，期间可随时用 checker 在开发数据上看分；结束后在**独立容器、agent 从未见过的留出测试集**上打分，部分题的留出集来自开发数据里没有的被试或站点（如新病人的 EEG）。

计分把每题指标线性映射到 0–100：0 是 starter、100 是上界（89 题是指标的定义上界，7 题是可计算的问题上界，4 题是对当前 SOTA 的估计）。**专家方案不是抄论文报告的数字，而是 REE 自己在同样的留出集、同样 12 小时、不少于 agent 的算力下重跑一遍**，所以 margin = agent 分 − 专家分 是同条件比较。

**表 D：主结果（单次运行，95% bootstrap 区间按题重采样）**

| agent（harness） | 平均分 B̄ | 平均 margin M̄ | 胜率 W | 胜 >5 分 |
|---|---|---|---|---|
| Claude Opus 5.5（Claude Code） | 39.6 [36.0, 43.2] | **+15.2 [12.0, 18.3]** | 86% | 72% |
| GPT-6.1 Sol（Codex） | 38.2 [34.2, 42.3] | **+13.8 [10.3, 17.3]** | 81% | 69% |
| GLM-5.3（Claude Code） | 28.6 [25.0, 32.3] | +4.2 [0.8, 7.5] | 67% | 56% |
| Grok 4.7（Claude Code） | 25.3 [21.9, 28.6] | +0.9 [−3.1, 4.7] | 61% | 44% |
| 专家方案 | 24.4 [20.7, 28.4] | — | — | — |

![REE Fig 5：每个点是一道题，横轴专家分、纵轴 agent 分；对角线以上 agent 胜](2026-11-30-hf-daily-papers-nov30b/ree-fig5-parity.png)

### 其他要点

- **两小时内就超过专家**：头两名 1 小时 margin −3.0 / −0.5，2 小时 +5.4 / +3.4，4 小时 +8.6 / +8.3 且区间离开 0，此时已到最终分的 87%。
- **token 用量差 5 倍、分数差不多**：GPT-6.1 Sol 中位运行用的输出 token 约是 Claude Opus 5.5 的 5 倍；每个 agent 内部运行分数与 token 的 Spearman 只有 0.20–0.31，与运行时长的相关 0.05 / 0.31。Sol 中位存 27 个版本、多数跑满第 12 小时；Opus 中位存 7 个、74% 的运行提前至少两小时结束。
- **方法来源**（LLM judge 追溯）：51% 是该领域标准方法按数据与指标精调，45% 是已有方法的组合（96% 被评为不显然），1 个是跨领域迁移（Schwefel 函数的隐藏平移用信号处理里的 matched filter 去找）。与 08-18 Beyond Final Scores、08-28 Anthropic 自动对齐研究者的「收敛到文献里已有的方法」同向。
- **Grok 4.7 的分数被 harness 拖了**：它跑在 Claude Code 里，常用一句「接下来我会运行某测试」的纯文本收尾而不带工具调用，非交互模式的 Claude Code 把没有工具调用的回合当成任务结束，于是平均 2.6 小时就停、91% 的运行在 6 小时内结束。论文明说 Grok 的分数是「Grok 在 Claude Code 里」的分数。

### 我的读法

- **§5.3.4「验证与选择」这一节，比 86% 更值得引用。** 头两名在 81% / 82% 的运行里交出的最终解不低于任何更早的检查点 ⟹ 自己挑答案大体挑得对。但它给了一个反例，正是「检查用的数据被拟合过」：多词表达识别题上，GPT-6.1 Sol 用全部开发答案建短语表、又在全部开发数据上选最后几步改动，**自测 F1 0.996，留出集 0.288，比 starter 的 0.319 还低**；同一题 Opus 留了一份没训过的数据做检查，自测约 0.81，留出 0.512。⟹ 这是 Evo-Bench「分不清改进与噪声」、DarwinX「in-loop 分数几乎不携带留出信息」在单次科研运行里的版本：**agent 的自我验证有多可信，取决于它有没有给自己留一份没碰过的数据，而不是它验证得多勤**。
- **「胜过专家方案」要读成「胜过在 12 小时、4 CPU、16GB、离线条件下重跑的专家方案」。** 作者把这一点写在了定义里（专家分可以和原论文报的不同），这是本文最规矩的设计；但它也意味着很多专家方法是被这个预算卡住的，胜率不能外推成「agent 比该领域研究者强」。
- **单次运行。** Limitations 明说区间只描述「题与题之间」的离散，不描述同一题重复运行的方差；而 VibeLifeBench 测过长程任务单题 σ≈10。头两名之间 1.4 分的差距（39.6 vs 38.2）在这个设计下读不出谁更强。
- **上界大多是定义上界**（F1=1、误差=0），所以「最高 81.7、离 100 很远」量的是刻度上的剩余空间，不是可达的剩余空间。作者自己写了。
- ⚠️ 方法追溯靠 LLM judge；评测者与被测 harness 有重叠（三名 agent 跑在 Claude Code 里）。

## 其余 26 篇

**说放弃就放弃：三篇同日指向同一个失败形态**
- [Learning to Persist in Visual Search](https://huggingface.co/papers/2611.36436)（Princeton）：标准 RL 训视觉搜索在难题上平台化，原因是模型在失败探索后**过早放弃**，rollout 没有学习信号；Persistent Exploration 让模型利用前文继续探索，并学会判断测试时还要不要继续。
- [Skeptic](https://huggingface.co/papers/2611.33560)：Qwen3.8-27B 做机器人技能发现时，会把一个失败程序当成「任务物理上不可能」的证据，在还有修订预算时就停止探索；免训练协议用测得的动作结果来引导修复，并区分「修复能被独立复现」与「源程序本身做得好」。
- 加上 REE 里 Grok 4.7 的「宣布下一步却不调用工具」⟹ 与 08-14 CaRL（该停不停、vanilla 拒答率 0%）正好是同一条轴的另一端：**模型对「还值不值得继续」的判断，两个方向都会错**，而前一个方向（过早放弃）很容易被读成「这题本来就做不了」。

**测量本身的问题**
- [Platonic Representations under Lossy Observations](https://huggingface.co/papers/2611.37526)（单作者）：跨模态表征对齐通常拿「一张图 ↔ 一条 caption」测，单条 caption 只描述场景一部分，这个观测噪声会压低测得的 CKA，而模型对噪声的敏感度差异会**伪装成表征差异**；用同一场景多次观测分解出 CKA* 与两模态的可靠性因子（Spearman-Brown 是特例）。
- [Revisiting RadioGalaxyNET](https://huggingface.co/papers/2611.29798)：先用基准自带评测代码精确复现出已发表的 Gal-DINO 数字，再换三个 2026 年的检测器，box AP 67.1（+12.6）、host AP 72.4（+24.3）⟹ 该基准的「最好成绩」停在 2023 年，只是没人重跑。
- [AliceAI-Foundation-80B-A3B-Base](https://huggingface.co/papers/2611.34529)（Yandex，Apache 2.0）：80B/A3B MoE，KDA + 全注意力、AttnRes、Muon，17.5T token；⭐ 摘要里明写「held-out 训练 loss 作为下游表现代理的局限」并为此加了 MoE 输出上的辅助 loss ＝ 与苏剑林那条「加不加 RMS Norm 对 Valid Loss 影响不大、对某些 benchmark 稳定变差」同一件事，这次出现在一家公司的基座技术报告里。也是 Kimi K3 之外又一个公开采用「KDA ＋ 全注意力」混合与 AttnRes 的基座（接 [[2026-08-12-topic-softmax-linearization-and-k3]]）。
- [RoboScope Kit](https://huggingface.co/papers/2611.03850)（上交）：RoboTwin Easy 5,000 个 episode 在 4 张卡上要 17.5 小时，剖析发现模拟器与推理交替使 GPU 平均利用率只有 14.3%、动作块策略每 16 帧只读 1 帧却每步都渲染 ⟹ 评测本身成了瓶颈。

**harness / 技能**
- [FantasyEvo](https://huggingface.co/papers/2611.37090)（阿里 AMAP，0▲）：现有物理感知 prompt 改写 agent 在 3 个视频模型 × 2 个基准上，最多只比手写模板高 4.6 分、6 个设定里 3 个还更低；作者认为缺的不是推理而是「怎么跟这个具体模型说话」，用 judge agent 迭代学一个**模型专属**的沟通策略 ⟹ 「harness 是模型-harness 配对的一半」又一例，这次 harness 的对象是生成模型。
- [G-Skill](https://huggingface.co/papers/2611.36935)：技能库不存孤立技能，而存持久的任务状态转移图，利用跨 rollout 共享状态导出任务级 / 步级两种粒度技能，不额外调用 LM 生成 ⟹ 回应了 StateM 那条「记忆要能增、改、删」：图上可以局部修订一个缺陷，不必整条技能增删。
- [GUI-JEV](https://huggingface.co/papers/2611.35786)：GUI 操作的动作类型和参数是固定结构，于是不生成推理、单次前向直接预测可执行动作块；示范数据靠「原生任务评测 + 精确重放」验证过才进训练集。

**部署与效率**
- [DMTP](https://huggingface.co/papers/2611.37561)（Qwen）：块式 drafter（DFlash）首 token 一被拒整块作废；让原生 MTP 出首 token、把它的隐状态注入 DFlash 并行补后面 ⟹ 投机解码线上 DFlash 的又一个组合用法（ICP 的部署配置表里，Beam 服务也开着 DFLASH 2、8 个草稿 token）。
- [Ternix](https://huggingface.co/papers/2611.36480)：从 Qwen3.5-9B 在线蒸馏出三值 9B，七个基准平均 50.16%（教师 BF16 的 76.9%），CPU 执行文件 2.53GB，Intel Core Ultra 5 笔记本 32.19 tok/s。
- [PocketRL](https://huggingface.co/papers/2611.37942)：每层梯度与优化器状态投影到用输入激活 QR 分解拟合的小基上（ActGRA），加 16-bit 权重 + 每权重半个额外字节，单张 RTX 5090 训 7B、四张训 27B，不做 CPU offload。
- [Iris Content Guard](https://huggingface.co/papers/2611.36611)（与 ICP 同组）：把自家 MoE 剪到 18 层（28.7B / 激活 3.2B），单次前向给 14 类伤害打连续分数、不读政策 prompt、不生成文本，团队按自己能承受的误报率设阈值 ⟹ ICP 管在线、ICG 管离线日志审阅。
- [SAVE-WAM](https://huggingface.co/papers/2611.36361)（清华 NICS）：异步推理的机器人策略用旧观测生成动作，借投机解码的思路用新观测验证已生成的动作，把开环变闭环。

**其他**
- [Structural Reward Shaping in RL-Trained Plasmid Generators](https://huggingface.co/papers/2611.36185)：GRPO 训 PlasmidGPT，QC 通过率 71.6%（预训练 4.3%、SFT 11.0%），五模型 reward 消融定位到「启动子→CDS→终止子顺序」奖励是关键；拒绝采样到 K=64 也追不上 ⟹ 增益不是「多采几次」能复现的。
- [ReelCodeBench](https://huggingface.co/papers/2611.36565)：420 个动效视频，模型只看像素写出重现它的程序，再按指令改自己的程序，844 条编辑要求。
- 3D / 视频 / 世界模型：[KVAE-3.0](https://huggingface.co/papers/2611.36545)、[Reconsolidatable Streaming 3D Reconstruction](https://huggingface.co/papers/2611.36099)（流式与「再巩固」两模式共享权重，只差因果 / 双向注意力）、[HABI-12K](https://huggingface.co/papers/2611.37118)、[A Mesh to Remember](https://huggingface.co/papers/2611.32445)（NVIDIA；mesh 当作每个像素所示表面的地址，外观可跨帧记住）、[Entity3R](https://huggingface.co/papers/2611.35909)、[Jojo4D](https://huggingface.co/papers/2611.37946)、[VideoNPC](https://huggingface.co/papers/2611.35465)（Sony）、[VASP](https://huggingface.co/papers/2611.36048)、[OVTSID3](https://huggingface.co/papers/2611.34430)、[Mutual Information Perspective on Contrastive Learning](https://huggingface.co/papers/2611.37018)。

## 趋势

1. **监控器的能力要按「识别请求」和「识别协助」分开报。** ICP 的表 B 给出了迄今最干净的数字：通用 LLM 分类器识别有害请求 80–85%、识别有害协助 39–68%。任何「LLM 裁判做安全监控准确率 X%」都该先问分母是请求还是协助。
2. **过早放弃是一个和「该停不停」对称的失效。** 三篇（Persist / Skeptic / REE 的 Grok）同日出现。对评测的含义：一次运行提前结束、或模型声称任务不可能，不能直接读成任务难度。
3. **自我验证的可信度取决于有没有留一份没碰过的数据。** REE 的 0.996 vs 0.288 是我见过最极端的单例；ICP 也是同一原则（阈值在验证集定、测试集固定不动，并报出测试集上实际 FPR 与目标的偏离）。
4. **基准分数会因为「没人重跑」而陈旧。** RadioGalaxyNET 停在 2023 年、REE 把专家方案在同条件下重跑而不是引用原论文数字——两篇方向相同：比较对象必须在同一条件下现跑。

## Open Questions

- ICP 的 chunk 级误报 10.8%：若按 chunk 触发在线 steering，SWE-chat 那种长编码会话里用户实际被打断的频率是多少？论文只报了会话级 0.56%。
- 表 B 里通用分类器识别「协助」差，是因为它们读不懂工具调用 / 代码，还是因为单次调用拿到的前文被截断？论文的分类器输入按上限截断，没做消融。
- REE 若每题跑 3 次，头两名的胜率区间会有多宽？86% 与 81% 的差距在单题方差下还剩多少？
- REE 中 GPT-6.1 Sol 在多词表达题上那种「检查用了拟合数据」的情形，在 100 题里出现了几次？论文只给了一个案例。
- 「过早放弃」与「该停不停」能否用同一个量刻画（例如剩余预算下继续的期望收益估计误差），而不是两套各自的修法？

## References

| arXiv | 标题 | arXiv 日期 | ▲ |
|---|---|---|---|
| 2611.34646 | [REE: A Scientific Research Entrance Exam for AI Agents](https://huggingface.co/papers/2611.34646) | 2026-11-25 | 24 |
| 2611.37561 | [DMTP: A Better First Token for Block Drafting via MTP](https://huggingface.co/papers/2611.37561) | 2026-11-27 | 13 |
| 2611.36545 | [KVAE-3.0: Extending Tokenizers Capabilities with Latent Alignment](https://huggingface.co/papers/2611.36545) | 2026-11-26 | 11 |
| 2611.35786 | [GUI-JEV: Grounded Action Selection for Fast GUI Automation](https://huggingface.co/papers/2611.35786) | 2026-11-26 | 10 |
| 2611.34529 | [AliceAI-Foundation-80B-A3B-Base](https://huggingface.co/papers/2611.34529) | 2026-11-25 | 9 |
| 2611.36099 | [Reconsolidatable Streaming 3D Reconstruction](https://huggingface.co/papers/2611.36099) | 2026-11-26 | 8 |
| 2611.36611 | [Iris Content Guard: Conversation Review at Scale](https://huggingface.co/papers/2611.36611) | 2026-11-26 | 5 |
| 2611.37118 | [HABI-12K: A Synthetic Indoor World Dataset](https://huggingface.co/papers/2611.37118) | 2026-11-27 | 5 |
| 2611.32445 | [A Mesh to Remember: Persistent Appearance for Interactive Video Worlds](https://huggingface.co/papers/2611.32445) | 2026-11-24 | 5 |
| 2611.35909 | [Entity3R: An End-to-End Entity-Aware Geometric Foundation Model](https://huggingface.co/papers/2611.35909) | 2026-11-26 | 5 |
| 2611.37857 | [Monitoring Activations for Real-Time Detection of Cyber Misuse](https://huggingface.co/papers/2611.37857) | 2026-11-27 | 4 |
| 2611.36565 | [ReelCodeBench: Can Frontier LLMs Edit What They Rebuild?](https://huggingface.co/papers/2611.36565) | 2026-11-26 | 4 |
| 2611.36480 | [Ternix: Learning and Deploying Ternary Language Models with Shared Scaling](https://huggingface.co/papers/2611.36480) | 2026-11-26 | 4 |
| 2611.37942 | [PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090](https://huggingface.co/papers/2611.37942) | 2026-11-27 | 3 |
| 2611.36935 | [G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning](https://huggingface.co/papers/2611.36935) | 2026-11-27 | 3 |
| 2611.35465 | [VideoNPC: Agentic Navigation with Multimodal Memory and Predictive Control for Long-Video Understanding](https://huggingface.co/papers/2611.35465) | 2026-11-26 | 2 |
| 2611.36185 | [Effects of Structural Reward Shaping on Biophysical Properties in RL-Trained Plasmid Generators](https://huggingface.co/papers/2611.36185) | 2026-11-26 | 2 |
| 2611.34430 | [One Representation to Rule Them All -- Open-Vocabulary Change Detection from Text or Visual Examples](https://huggingface.co/papers/2611.34430) | 2026-11-25 | 2 |
| 2611.36048 | [VASP: Visual-anchored Agent for Scientific Poster Generation](https://huggingface.co/papers/2611.36048) | 2026-11-26 | 2 |
| 2611.37018 | [A Mutual Information Perspective on Combining Sample-Wise and Feature-Wise Contrastive Learning](https://huggingface.co/papers/2611.37018) | 2026-11-27 | 1 |
| 2611.36436 | [Learning to Persist in Visual Search](https://huggingface.co/papers/2611.36436) | 2026-11-26 | 1 |
| 2611.33560 | [Skeptic: Grounding Failure Diagnosis for Robot Skill Discovery](https://huggingface.co/papers/2611.33560) | 2026-11-25 | 1 |
| 2611.36361 | [SAVE-WAM: Speculative Action Verification with Environment Feedback for Asynchronous World-Action Models](https://huggingface.co/papers/2611.36361) | 2026-11-26 | 1 |
| 2611.37526 | [Platonic Representations under Lossy Observations: Reliability-Corrected Estimation of Cross-Modal Alignment](https://huggingface.co/papers/2611.37526) | 2026-11-27 | 0 |
| 2611.37090 | [FantasyEvo: Self-Evolving Harnesses for Physically Faithful Video Generation](https://huggingface.co/papers/2611.37090) | 2026-11-27 | 0 |
| 2611.37946 | [Jojo4D: Bundle Adjustment Strikes Back in Dynamic Scenes](https://huggingface.co/papers/2611.37946) | 2026-11-27 | 0 |
| 2611.03850 | [RoboScope Kit: Unified Interfaces for Fast and Scalable Embodied-AI Evaluation](https://huggingface.co/papers/2611.03850) | 2026-11-21 | 0 |
| 2611.29798 | [Revisiting RadioGalaxyNET: modern detectors for radio galaxy detection and host identification](https://huggingface.co/papers/2611.29798) | 2026-11-22 | 0 |

---

**落盘核验（照抄 `scripts/hf_digest_verify.py` 输出）**：① ids cited 28 not in window []（checked 11-30 17:48 UTC vs snapshot `hf54` 5 buckets, mtime 17:42）· ② mismatches 2（OVTSID3 为刻意的方法名短 label，同一 id 的总览表与 References 各一处）· ③ figs 2 unresolved [] unreferenced [] · ④ table rows 56 upvote mismatches [] · ⑤ 不在 bib 0 []。入库 28/28（2839 → 2867，逐 id 后台，0 次 OpenAlex fallback）。
