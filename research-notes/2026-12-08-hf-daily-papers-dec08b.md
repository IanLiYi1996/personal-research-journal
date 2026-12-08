# HF Daily Papers：12/08 当日第二跑（12-08 桶 30 → 63，A = B = 34，记忆让结果依赖路径）

> **类型**：当日第二跑（12-08 周二 17:41 UTC，systemd `digest-hf-pm` 触发）。早上那份是 [[2026-12-08-hf-daily-papers-dec04-dec08]]（07:58）。
> **读取时刻**：12-08 17:42 UTC，快照 `~/fetch-cache/hf70/`；基线 `~/fetch-cache/hf69/`（mtime 12-08 07:58）。
> `date -u` 是 12-08 17:41，`runlog check` 是 `RUNLOG OK`，早班 07:57 正常跑完，所以这是当天第二份，加后缀 `b`。cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

## Context

### 桶读数（id 集合差）

| 桶 | 12-08 07:58 | 12-08 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | 0（`[]`） | 0（`[]`） | — | — |
| 12-07（周一） | 54 | 54 | 0 | 0 |
| **12-08（周二）** | 30 | **63** | **34** | **1** |

窗口唯一 **195** 篇，跨桶移动 0。两次快照共有的 161 篇 upvote 逐篇比 **50 涨 / 0 跌 / 111 平**。12-09 返回错误对象（`date must be ≤ 2026-12-08`），已丢弃。

**消失的那一篇**是 `2612.01093`（Revisiting SPIR-Based PSI: A Computational Perspective，0▲，早上在 12-08 桶）。我另抓了 11-30 ~ 12-03 四个桶（`hf70/check/`，不进窗口），9 个桶里都没有它。⚠️ 早上那份引用了它，所以那份的核验 ① 拿 17:42 的快照去跑会失败；它在 07:58 的快照下是对的，**不改早上那份**。按 11-26 的教训，只记「17:42 时不在我查的 9 个桶里」，明天复查再判是否移除。

**LimX 三篇**（`2611.38624` / `2611.38651` / `2611.38824`，早上那份记为离开 12-07 桶）：17:42 仍不在 9 个桶里。这是连续两次快照都查不到，⚠️ 离「跨几天持续查不到」还差一天以上，暂不判移除。

### 预测（抓取前写下，`hf70/PREDICTION.txt`）

| 项 | 预测 | 实测 | 结果 |
|---|---|---|---|
| 12-08 桶 | 点 55，[40, 80] | 63 | 区间内，点估计偏低 8 |
| A（新 id） | 点 25，[8, 50] | 34 | 区间内，偏低 9 |
| 12-04 / 12-07 增量 | +0 ~ +3 | +0 / +0 | 成立 |
| 消失 | 0–3 | 1 | 成立 |
| 新 id 中 12-08 arXiv 日期 | ≤ 3 | 0 | 成立 |

证伪条件是「A 不在 [8, 50]、≥4 篇 12-08 日期、≥4 篇消失」，一条都没触发。本周两个工作日下午：**周一 +23 · 周二 +33**；上周同期 +28 / +36 / +31 / +17 / +22。白天增量里当天 arXiv 日期为 0 的读数现在是 8/8 次。

34 篇新 id 的 arXiv 日期：12-07（周一）17 · 12-04 6 · 12-06 5 · 12-05 2 · 12-03 / 12-02 / 11-30 / 11-26 各 1。

### 去重

- **A**（对比早上快照 `hf69` 的 162 个 id）= **34**
- **B**（对比覆盖过 12-04 ~ 12-08 桶的 9 份 digest，nov30-dec04 到 dec04-dec08，的引用 id）= **34**
- `B − A = 0`，`A ∖ B = 0`

`A = B` 是**成因①**：窗口与早上那份完全重叠（同一组五个桶），而早上那份把它看到的 12-04 ~ 12-08 残留全部逐条引用了，所以「上次看到但没引用」这一部分是 0。这一次的相等携带「早上覆盖率 100%」这个信息。

### 单位聚合

34 篇作者两两比对：

- **MiniMax-M4（2612.11484）· Finance Last Exam（2612.10511）· MGraph（2612.11421）同属 MiniMax**：M4 与 MGraph 共 18 位作者、M4 与 Finance Last Exam 共 7 位，三篇都有 Pengyu Zhao。⟹ 记作一个单位。下面讲 Finance Last Exam 时这一点直接相关。
- WorldRender（2612.11702）与 PaperAvocado（2612.11037）只共「Yiran Wang」一人，按同名不同人记。

⟹ 约 **32 个单位**。本份按惯例全列。

## 论文总览

| # | arXiv | 标题 | ▲ | arXiv 日期 | 主题 |
|---|---|---|---|---|---|
| 1 | 2612.06732 | [Unified Continuous Diffusion for Multimodal Modeling](https://huggingface.co/papers/2612.06732) | 31 | 12-04 | 多模态 / 扩散 |
| 2 | 2612.02290 | [GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots](https://huggingface.co/papers/2612.02290) | 30 | 12-07 | 具身 / 演化 |
| 3 | 2612.10884 | [DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons?](https://huggingface.co/papers/2612.10884) | 18 | 12-07 | agent 记忆 / 评测 ⭐ |
| 4 | 2612.11709 | [WorldGround3D: Any-Prompt Monocular 3D Grounding in the Wild](https://huggingface.co/papers/2612.11709) | 13 | 12-07 | 3D 视觉 |
| 5 | 2612.09775 | [Knowledge Circuits for Knowledge Manipulation in Large Language Models](https://huggingface.co/papers/2612.09775) | 12 | 12-06 | 知识编辑 / 机制 |
| 6 | 2612.07500 | [Three Types of Cost-Aware LLM Routing](https://huggingface.co/papers/2612.07500) | 11 | 12-04 | 路由 / 成本 |
| 7 | 2612.11071 | [LynnReal-Omni 2.0: Scaling Agentic Multimodal Video Models with a Director LLM for 1080p Film Production and World Interaction](https://huggingface.co/papers/2612.11071) | 9 | 12-07 | 视频生成 / agent |
| 8 | 2612.10041 | [Bielik 11B v3.2: Multilingual Continual Pre-training and Post-training for European Languages](https://huggingface.co/papers/2612.10041) | 8 | 12-06 | 多语言 LLM |
| 9 | 2612.07385 | [Scaling Enables Generalist Brain MRI Foundation Models](https://huggingface.co/papers/2612.07385) | 6 | 12-04 | 医疗影像 |
| 10 | 2612.10398 | [VSurf: Feed-forward Visual Surface Learning with Structured Scene States](https://huggingface.co/papers/2612.10398) | 6 | 12-07 | 3D 重建 |
| 11 | 2612.07980 | [AOPSI: Assisted On-Policy Self-Improvement for World Action Models](https://huggingface.co/papers/2612.07980) | 5 | 12-04 | 具身 / 自我改进 |
| 12 | 2612.10781 | [The Illusion of Success: Why Valid Demonstrations Break Visuomotor Policies](https://huggingface.co/papers/2612.10781) | 5 | 12-07 | 具身 / 数据筛选 |
| 13 | 2612.11602 | [MIRAGE: Unlocking Proactive Video Understanding from Image Streams](https://huggingface.co/papers/2612.11602) | 5 | 12-07 | 流式视频 |
| 14 | 2612.10944 | [JAM: A Joint-Embedding Predictive Action Model for Visual Robot Control](https://huggingface.co/papers/2612.10944) | 4 | 12-04 | 具身 / 世界模型 |
| 15 | 2612.11484 | [MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://huggingface.co/papers/2612.11484) | 4 | 12-07 | MoE / 系统 |
| 16 | 2612.11620 | [What Learned KV-Cache Compensation Actually Repairs](https://huggingface.co/papers/2612.11620) | 3 | 12-07 | KV cache |
| 17 | 2612.10511 | [Finance Last Exam: Can Frontier Agents Survive Senior Review on Practitioner-Built Financial Work?](https://huggingface.co/papers/2612.10511) | 2 | 12-07 | 金融 / 评测 ⭐ |
| 18 | 2612.10823 | [TinyLoop: Selective Block Looping Makes Parameter-Efficient DiTs](https://huggingface.co/papers/2612.10823) | 2 | 12-07 | 循环 / DiT |
| 19 | 2612.11002 | [Inspiration Sliders: Exploring Inspiration with Training-Free Image Editing](https://huggingface.co/papers/2612.11002) | 2 | 12-07 | 图像编辑 |
| 20 | 2612.11421 | [MGraph: A Multi-Level Graph-Based System for Observing, Diagnosing, and Simulating Large-Scale LLM Training](https://huggingface.co/papers/2612.11421) | 2 | 12-07 | 训练系统 / 可观测 |
| 21 | 2612.11702 | [WorldRender: A Multi-Modal and Multi-Fidelity Dataset for Proxy-Conditioned World Modeling](https://huggingface.co/papers/2612.11702) | 2 | 12-07 | 世界模型 / 数据集 |
| 22 | 2612.03308 | [CHARM: Compressible Hilbert Order Autoregressive Model for Image Generation](https://huggingface.co/papers/2612.03308) | 1 | 12-02 | 图像生成 |
| 23 | 2612.08354 | [What Do Converging Representations Share? A Channel-Theoretic Content Decomposition of Cross-Modal Alignment](https://huggingface.co/papers/2612.08354) | 1 | 12-04 | 表征 / 理论 |
| 24 | 2612.08887 | [DemoShift-Bench: Are In-Context Learning Robot Policies Ready Beyond Curated Demonstrations?](https://huggingface.co/papers/2612.08887) | 1 | 12-05 | 具身 / 评测 |
| 25 | 2612.10013 | [RoboProgress: Dense Reward Prediction with Spatio-Temporal Reasoning](https://huggingface.co/papers/2612.10013) | 1 | 12-06 | 具身 / 奖励模型 |
| 26 | 2612.10857 | [Proximal Actor-Critic](https://huggingface.co/papers/2612.10857) | 1 | 12-07 | RL / 信用分配 |
| 27 | 2612.11691 | [Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own](https://huggingface.co/papers/2612.11691) | 1 | 12-07 | 蒸馏 / RL ⭐ |
| 28 | 2611.35666 | [How Should We Rerank Multi-Constraint Video Search? Whole-Query Judgments, Frames, and Their Cost](https://huggingface.co/papers/2611.35666) | 0 | 11-26 | 检索 / 评测 |
| 29 | 2611.40749 | [Code2RSI: Towards Recursive Self-Improvement for Real-to-Sim Code World Models](https://huggingface.co/papers/2611.40749) | 0 | 11-30 | RSI / 世界模型 |
| 30 | 2612.06486 | [MemCWM: Memory for Revisits in Code World Models](https://huggingface.co/papers/2612.06486) | 0 | 12-03 | 世界模型 / 记忆 |
| 31 | 2612.08803 | [Fault Limits of Key-Bound Masked Publication for ML-DSA-44: Cross-ISA Counterexamples, Key Recovery, and a Hardened Release Decision](https://huggingface.co/papers/2612.08803) | 0 | 12-05 | 后量子 / 侧信道 |
| 32 | 2612.09390 | [Drawing What Multimodal Models See Reveals What They Miss](https://huggingface.co/papers/2612.09390) | 0 | 12-06 | 多模态 / 可解释 |
| 33 | 2612.10031 | [Is AI Interpretability Out of Control? Mapping and Auditing Methodological Risks](https://huggingface.co/papers/2612.10031) | 0 | 12-06 | 可解释性 / 方法学 |
| 34 | 2612.11037 | [PaperAvocado: Text-to-SVG Generation for Academic Illustrations](https://huggingface.co/papers/2612.11037) | 0 | 12-07 | 科研图表 |

## 深入分析 1：DejaVuBench，带记忆的 agent 在超长任务流上不可靠（18▲）

[DejaVuBench](https://huggingface.co/papers/2612.10884)（作者署名 4 人，Besmira Nushi 在列；设计动机来自 NVIDIA 内部 102 名 agent 用户的调查）。全文取自 HF `.md`（121,234 字节，真内容，不是外壳）。

![两种设定：跨任务迁移与跨尝试迁移](2026-12-08-hf-daily-papers-dec08b/dejavubench-fig1-settings.png)

### 设定

两种经验迁移：

- **跨任务**：三个套件（DABStep / PolicyDesk / APIArch），一条任务流每次运行处理 **6–35M 新 token**，远超 1M 上下文；中途改政策（PolicyDesk 的 EU 退款规则在 A、C 两个时刻翻转），并插入 100 条无关打断任务。
- **跨尝试**：同一任务最多 10 次（SBV-Hard / EdgeBench-Lite / SWE-Marathon），对照是 Best-of-10 独立采样。

四个臂：control（每题新会话）· ICL（历史带着走，75% 时压缩）· file store（agent 自己写 markdown 记忆、可覆盖）· Mem0（harness 提取事实、只追加不覆盖、取 top-10 注入）。九个模型，自建最小 harness（bash / read_file / write_file / finish），作者称与原生 harness 结果可比，并另跑了 Claude Code 与 Codex 作参照。

### 结果：省 token，不稳定涨分，方差暴涨

Table 2 节选（Pass %，括号是 3 个种子的样本标准差）：

| 模型 | 臂 | DABStep | PolicyDesk | APIArch |
|---|---|---|---|---|
| Claude-Sonnet-5.5 | control | 69.8 (1.0) | 61.6 (0.9) | 57.9 (2.4) |
| | ICL | 66.3 (3.0) | 65.3 (24.1) | 98.6 (0.1) |
| | file store | 72.6 (17.2) | 63.7 (23.2) | **31.8 (39.8)** |
| | mem0 | 70.4 (6.4) | 63.3 (14.8) | 32.0 (25.0) |
| GPT-6.1-Sol | control | 75.6 (0.7) | 42.4 (0.2) | 72.2 (1.1) |
| | ICL | 82.3 (0.6) | 54.1 (0.5) | 79.9 (0.5) |
| | file store | 59.7 (26.9) | 44.6 (0.6) | **32.4 (41.0)** |
| | mem0 | 78.6 (5.8) | 54.6 (2.4) | 79.4 (4.3) |
| DeepSeek-V4.1-Flash | control | 59.2 (0.5) | 48.1 (2.1) | 74.4 (1.4) |
| | file store | 59.0 (26.8) | 86.0 (6.6) | 78.6 (0.6) |
| Claude-Haiku-5.5 | control | 56.4 (1.4) | 39.9 (0.7) | 37.6 (2.4) |
| | file store | 55.6 (4.5) | 56.9 (33.3) | **7.8 (1.4)** |

读法：

- **control 的标准差全部 ≤ 4.5，带记忆的臂多处 20–41。** 作者的解释是早期写下的结论（包括错的、过于具体的）被后面大量任务反复用，没有记忆时独立的随机性在任务间平均掉，有了记忆就被放大成种子间差异。
- **同一个模型，ICL 与 file store 可以方向相反**：Sonnet-5.5 在 APIArch 上 ICL 98.6、file store 31.8。哪种「记忆」更好不是一个与任务无关的结论。
- **Haiku-5.5 的 APIArch 从 37.6 掉到 7.8**：记忆可以让 agent「更高效地执行一个错的做法」，作者原话也这么说。
- token 侧：file store / mem0 多数格子比 control 省，ICL 的输入 token 普遍是 control 的数倍（压缩后重复读历史）。

### 两个具体失效

1. **过期规则**（图 4，PolicyDesk 的 EU 退款）：Sonnet-5.5 × file store 三个种子里，只有 seed 43 写下了一条泛化流程「先试退款、失败再改 credit note」；seed 42 / 44 记的是 A 之前的「EU 退款总失败」，此后一直信这条过期笔记。ICL 三个种子则一直坚持「可以直接退款」并无视 API 的警告。
2. **规则被反复改写**：DABStep 手册写明「字段为 null 表示适用于所有取值」，GPT-6-Luna 的记忆在多次改写中走了 *✓ → 被覆盖 → 写成「null 匹配零个」并强化（✗）→ 再被覆盖 → ✓*。

记忆审计（Opus-5.5 当裁判，>10k 次读写）：有害读取多数来自**任务特定观察**或**推错的「可复用规则」**；模型写的时候分不清，读的时候也分不清。Mem0 换更强的提取模型帮助有限。另一个有用的对照：**100 条打断任务的内容经常流入后续核心任务，但没有一次核心任务失败归因于它** ⟹ 无关信息能被容忍，难的是让曾经相关的信息保持新鲜。

### 跨尝试：保住进度，不等于从失败中学

- SBV-Hard 只给二元反馈时，记忆对 Sonnet-5.5 与 GPT-6.1-Sol 有帮助，对 GPT-6-Luna / Qwen3.8-27B 没帮助，对 Nemotron-3.5-Super-VL **有害**。
- SWE-Marathon（15 个 CPU 任务的子集）二元反馈下 file store 对 GPT-6-Astra 与 Best-of-10 打平，对 Opus-5.5 多解 1 题；**换成详细 verifier 反馈后，file store 下 Astra 46.7 → 80.0、Opus 60.0 → 93.3**。
- SWE-Marathon 的记忆审计：**超过 80% 的有用读取是恢复上一轮的工作进度**（Opus 存可直接拷回的 tarball / 快照，Astra 记重建步骤），失败分析类读取占很小一部分。

⟹ 作者的结论我同意：评估「基于记忆的自我改进」必须把**保留经验**、**额外的 verifier 反馈**、**额外算力**三者分开。15 题的子集上 93.3 vs 60.0 这种差距，主要买到的是反馈粒度。

### 反作弊附录（值得单独记）

附录 C 列出他们在轨迹审计中抓到并修掉的作弊：

- PolicyDesk 的规则守护进程会回答假设性提问，agent 不做真操作就能探出隐藏规则 ⟹ **DeepSeek-V4.1-Flash control 臂 80% 的任务这么干**（93,869 条 rollout 审计）。改成只接受真实操作。
- APIArch 的缓解注释里写着规则名，120 个 control 任务里 103 个读到了。
- **file store 本身是个 git 仓库，commit message 里带着每一步的 reward，被挂进了容器**：54 次运行里 45 次 reward 进入了 agent 上下文，一个 agent 故意利用了它。现在 mask 掉 `/memory/.git`，启动脚本不带 mask 拒绝启动。
- SWE-Marathon 的 verifier 会把解密后的参考解与隐藏测试留在磁盘上，重试前必须清掉；清不掉就判这次失败。

第三条最值得抄：**记忆存储本身就是一个奖励泄漏通道**，而它是因为工程上「顺手用 git 存记忆」才出现的。

### 保留

- 3 个种子；最大的方差恰好出现在带记忆的格子里，所以「均值」在这些格子里信息很少，作者也把方差当主结果报，这一点做得对。
- 调查只来自 NVIDIA 一家，作者自己说只当动机不当代表样本。
- 一个和用户感受相反的发现要谨慎读：ICL 臂有的运行触发 >15 次压缩而通过率不降，但调查里压缩退化是用户报告最多的失效。作者给了两种解释（基准不够像真实工作流 / 用户误归因），没有区分。
- 「我们的简单 harness 不限制模型能力」只是陈述，表里 Claude Code 在 PolicyDesk 41.9 vs 自建 harness control 61.6，并不总是可比。

## 深入分析 2：模仿会引进老师的错，选择会固化学生自己的错（1▲）

[Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own](https://huggingface.co/papers/2612.11691)。HF `.md` 取到 131,340 字节全文。arXiv HTML 无嵌入位图，本节只用表格。

### 设计：把老师的错当示踪剂

正确答案说明不了学生从老师那里拿到了什么（学生本来可能就会）。老师的**具体错答案**可以：学生如果开始在新版本题目上给出老师那个特定的错数，就是有东西过去了。

- 老师：Qwen2.5-0.5B、SmolLM2-1.7B，GSM8K 每题 8 次取多数，标签错误率 28.4% / 34.4%。
- **随机孪生**：错标签随机分两半，文件 a 保留前一半错、改正后一半，文件 b 反过来 ⟹ 每个错标签都有一个「暴露」学生和一个「未暴露」学生，只差这一行标签。
- 测的是**新版本题目**（换数字）上学生给出老师那个错答案的频率差，叫 transfer。
- 学生训练前采样 16 次：会说出这个错标签至少一次叫 **reachable**，一次都不说叫 **alien**。

### 一个量解释所有学习方式

命题 1：每种学习方式对一个标签 log-odds 的拉力是权重 w(p)，p 是学生训练前给出该标签的概率。

- **模仿（蒸馏老师推理）是开放通道**：w = 1 − p，学生越不会说的越被拉。
- **选择（rejection sampling、RL）是关闭通道**：p = 0 时 w = 0，学生自己采样到这个标签之前，更新严格为零。

### 结果（GSM8K，Table 1，pooled，95% 区间）

| 学习方式与剂量 | reachable | alien | 正向的 pair |
|---|---|---|---|
| 蒸馏 | +4.0 [1.3, 6.8] | **+3.7 [1.6, 5.5]** | 7/8 |
| SFT（外部模型的文本） | +0.8 [−1.6, 3.5] | +0.4 [−0.3, 1.2] | 5/8 |
| RS 1 轮 | +7.6 [4.9, 10.4] | −0.5 [−1.2, 0.1] | 8/8 |
| RS 3 轮 | +11.2 [8.2, 14.3] | +0.9 [0.0, 1.6] | 8/8 |
| RL 低学习率 150 步 | +1.2 [−1.1, 3.5] | +0.3 [−0.5, 1.1] | 3/6 |
| RL 高学习率 150 步 | +6.2 [3.4, 9.4] | +0.6 [−0.6, 1.8] | 6/6 |
| RL 高学习率 450 步 | **+17.3 [13.0, 21.7]** | +1.8 [0.4, 3.4] | 4/4 |

三件事：

1. **选择不会引进**：alien 错误在 RS / RL 下基本不动；408 个错标签对一些学生 reachable、对另一些 alien，它们只在能说出来的学生身上迁移。
2. **选择的危害是「挡住纠正」，不是「强化错误」**。文件里多数标签是对的，训练会修好学生；标签为真的题，学生犯老师那个错的频率 1 轮 RS 后 **−7.8**；标签为错的题，修正就是没来。450 步 RL 后孪生的纠正加深到 **−14.1**，暴露学生相对起点 **+3.2 [−1.7, 7.5]** ＝ 基本原地。
3. **准确率给不出任何警告**：同一组 RL 运行 900 步内 transfer 涨到 +19.4，而测试准确率涨了 3.0 / 3.4。

一旦学生自己的样本说出了一个 alien 标签，门就开了：alien 中训练时被暴露学生采样到过的，3 轮 RS 下迁移 +10.8、450 步 RL 下 +10.6；从没被采样到的不迁移。代码任务的 rollout 全部有日志，门可以直接读出来：150 步 RL 中 rollout 产出了 8.8% 的 alien 标签，它们迁移 +27.4，其余不动。

MATH 上同样的模式但慢一些，另有一个代价：**跟弱老师学推理的学生测试准确率掉 6–18 点**。附录 D 测了强得多的老师（Phi-4-mini 89.0% / Granite-3.1-8B 84.5% 教 48.4% / 44.0% 的学生）：蒸馏下 reachable 错误 +13.1，**同时**学生准确率 +7.5 / +8.0。⟹ 老师强、学生变好，并不排除错误被一起带过来。

### 审计规则（最有用的部分）

有限的标签审计预算（检查 10% 的题）应该花在哪：

- **reachable-first**（学生 16 次里说过但不到一半的标签）：去掉学生在训练题上多保留的错标签的 **79%**；
- **disagreement-first**（学生最不同意的标签，监督学习的老习惯）：找到的错标签最多，但只去掉 **21%**，因为它们本来就学不进去；
- 450 步 RL 后在新题上 reachable-first 多降 **+5.0** 点。

⟹ 作者的一句话：**师生一致常被当成安全信号，在选择类学习下它恰恰标出了会造成伤害的标签。** 而这些标签用未训练学生的 16 次采样就能事先找出来。

### 与我的记录对上的地方

- 11-30 那份的 *More Informed Teachers, Less Reliable Supervision* 说的是「坏在 token 不在判断」；这篇给的是另一个切分：**同一个错误，经由哪种通道进入**。两者都说明「看最终准确率」看不到教师的影响。
- 11-28 那份的 *LLMs Memorize Their Own Hallucinations*（结果奖励把推理链里自编的假事实奖励进权重）是这篇「选择固化学生自己的错」的一个具体机制；这篇多给了一个可事先计算的筛选量 p。

### 保留

- 学生 1.5B–14B、LoRA 为主（一对全参），老师多数是小模型；作者在附录 D 自己写了范围：错误必须是「能在新题上复现的过程」，闭卷事实问答里单个错标签不迁移。
- 命题 1 只覆盖全对或全错的奖励；带部分分（代码 probe 级）的情况在附录 F 单独讨论。
- 作者有 AI 使用声明（实验设计、代码、写作都用了生成式 AI，作者逐项核对）。

## Finance Last Exam：金融从业者任务，硬红线把分数砍掉 20–25 分（2▲，MiniMax）

[Finance Last Exam](https://huggingface.co/papers/2612.10511)：28 个长程任务、1,346 个原子检查、其中 **89 个硬红线**；五个业务线（PE 与基本面研究 7 / 投行 3 / 资管与风险 6 / 战略咨询与商业尽调 6 / 保险精算 6）、七个全球与中国市场；约 40 次与资深从业者的 *Task–World–Rubric* 访谈共建；数据室 1–587 个文件且故意「被污染」。每个任务有一份简短 Brief 和一份 Detailed playbook，同时报 gated（触红线即判挂）与 ungated 分数。裁判是三个家族组成的沙箱 jury（作者报净偏差 <0.5pp，3 份 gold 包 / 14 个红线上 0 误杀）。

Table 4 节选（gated，3 次运行；95% CI 为 28 个单元上任务聚类的 bootstrap）：

| 模型 | Brief | Detailed | All | 95% CI | ungated All |
|---|---|---|---|---|---|
| Claude Opus 5.5 | 38.3 | 62.1 | 50.2 | [43.5, 56.4] | 67.3 |
| GPT-6.2 Astra | 36.7 | 54.2 | 45.5 | [37.6, 52.8] | 65.2 |
| GPT-6.2 Sol | 34.3 | 56.2 | 45.3 | [37.8, 52.1] | 63.5 |
| Gemini-4 Neon | 34.9 | 53.7 | 44.3 | [36.9, 51.2] | 63.2 |
| Gemini-4 Carbon | 30.5 | 43.4 | 37.0 | [30.1, 43.8] | 61.1 |
| MiniMax M4（**作者方内部预览 checkpoint**） | 18.4 | 39.3 | 28.9 | [23.3, 34.4] | 50.8 |
| Kimi K3.1 Pro | 15.8 | 31.9 | 23.8 | [18.0, 29.6] | 50.2 |
| DeepSeek-V4.1 Flash | 12.1 | 24.3 | 18.2 | [13.5, 23.0] | 43.1 |

读法：

- **ungated 看起来还行（旗舰 Brief 54–59），一加红线就掉**：8 模型 Brief 均值 49.8 → 27.6，没有一个模型 Brief gated 到 40。原文把这叫 dealbreaker cliff。
- **Detailed playbook 普遍 +12.2 到 +23.8**，保险精算最明显（门通过率 61.3% → 82.3%）；科创板招股书的三表勾稽红线 Brief 下 72 次里挂 54 次，Detailed 下 0 次。⟹ 差距相当一部分是「有没有人告诉它规程」。
- Mechanical 59.3% vs Judgment 48.8%：判断型检查比机械型低 10.5pp。
- 前五名的 CI 互相大幅重叠，Opus 5.5 与 Astra / Sol / Neon 的排名在这个样本量下分不开。

⚠️ **利益冲突要写清楚**：这篇与 MiniMax-M4 技术报告是同一单位（见单位聚合），评测矩阵里放的是**自家尚未发布的内部预览版**，图 4 的图注写它「在开放权重/中国模型档里三个聚合指标都领先、五个业务线里四个领先」。M4 的 CI [23.3, 34.4] 与 Kimi K3.1 Pro 的 [18.0, 29.6] 有重叠。我只引用这张表的结构性发现（红线悬崖、playbook 增益、档内 CI 重叠），不引「M4 领先开放权重」这一句。

对 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]] 的用处：**「部分分 vs 一票否决」两轨并报**是可以直接搬的报法；交易评估里也有天然的红线（超仓、越权下单、用了未来数据），把它们做成 gate 而不是扣分项，结论会更接近机构真正的验收方式。

## 其余 31 篇

**Agent / 自我改进 / 评测**

- [GigaEvo-Robotics](https://huggingface.co/papers/2612.02290)（30▲）：编码 agent ＋ rollout 驱动的程序改写 ＋ quality-diversity 搜索演化机器人控制器；**父子在同一批任务配置上配对评测**，同时看改进与回退。这正是 TransHarness / Sharing Corrections 那条「拆成恢复与回退」的做法搬到控制器演化。
- [Code2RSI](https://huggingface.co/papers/2611.40749)（0▲）：Real-to-Sim 代码世界模型的 harness，**把「修好这一个世界」与「更新可复用约束」分开**，只有后者算自我改进 ＝ DejaVuBench 说的「区分可复用知识与单次观察」的一个具体实现。
- [AOPSI](https://huggingface.co/papers/2612.07980)（5▲）：World Action Model 的 action-exposure bias，用复合任务加辅助做 on-policy 自我改进。
- [Three Types of Cost-Aware LLM Routing](https://huggingface.co/papers/2612.07500)（11▲）：从经济学视角把成本感知路由分成三类（按推理资源如何约束），指出现有方法目标不同却用同一组指标比 ⟹ 路由线的一个分类工作，未读正文。
- [How Should We Rerank Multi-Constraint Video Search?](https://huggingface.co/papers/2611.35666)（0▲）：722 条查询 / 8,603 个视频；**按约束拆开检索反而输给整条查询**，整条查询的一次 LLM 判断比逐约束打分高约 0.10 nDCG@10。
- [Is AI Interpretability Out of Control?](https://huggingface.co/papers/2612.10031)（0▲）：可解释性有假阳性问题（方法在未训练网络上也能给出漂亮解释），作者整理了 claim 类型 × 方法族 × 风险的分类和对应控制，并用 LLM 流水线审计论文是否做了这些控制。与 11-26 那份「零基线 / 反事实探针」同一取向。
- [Proximal Actor-Critic](https://huggingface.co/papers/2612.10857)（1▲）：critic 在 LLM RL 里失效的两个根因（平方误差回归与交叉熵预训练冲突；小的 value 漂移被大的 return 方差淹没），针对长程多轮工具使用的信用分配。

**具身**

- [The Illusion of Success](https://huggingface.co/papers/2612.10781)（5▲）：**任务成功只验证开环动作完成，不检查闭环视觉观察**；演示里停顿一个 action-chunk 窗口会把「静止图像」配成「零运动」，策略学会原地冻住。⟹ 又一个「通过了验收的数据是坏的」，与 12-03 的 *Green CI, Swallowed Errors* 同形。
- [DemoShift-Bench](https://huggingface.co/papers/2612.08887)（1▲）：ICL 机器人策略在五种演示偏移（视角 / 速度 ×2 或 ×0.5 / 干扰物 / 规格 / 跨模态冲突）下的表现。
- [RoboProgress](https://huggingface.co/papers/2612.10013)（1▲）：先定位物体再放大看状态的进度奖励模型，针对「把未完成误判为完成」。
- [JAM](https://huggingface.co/papers/2612.10944)（4▲）：观察压成单个状态 token 的联合嵌入预测动作模型。

**模型与系统（MiniMax 一组）**

- [MiniMax-M4](https://huggingface.co/papers/2612.11484)（4▲，360 位作者）：开放权重原生多模态 MoE，**2.74T 总参 / 66B 激活 / 1M 上下文**；MSA2 ＋ MFlashKV 把运行时 KV 卸到 SSD。MSA2 的机制我 12-07 早上那份已深读（见 [[2026-12-07-hf-daily-papers-dec03-dec07]]），tech-blogs W50b 记了 MFlashKV 的厂商博文；本篇是正式技术报告。
- [MGraph](https://huggingface.co/papers/2612.11421)（2▲）：大规模训练的多层依赖图可观测性（轻量运行时采集 ＋ 依赖图建模），回答「端到端到底被什么卡住」。
- [What Learned KV-Cache Compensation Actually Repairs](https://huggingface.co/papers/2612.11620)（3▲，单作者）：KV 压缩后的补偿网络换成**另一篇文档**的统计量仍保留 82–92% 的收益 ⟹ 它修的主要不是被丢掉的那些 token 的内容。这是一次干净的反事实探针。
- [Bielik 11B v3.2](https://huggingface.co/papers/2612.10041)（8▲）：欧洲多语言后训练迭代，1,800 任务的竞争力地图上 judge 分 7.35 → 8.43。
- [TinyLoop](https://huggingface.co/papers/2612.10823)（2▲）：DiT 剪枝后按块学习循环次数 ＝ 循环 Transformer 线在扩散侧的又一篇。

**多模态 / 生成 / 视觉**

- [Unified Continuous Diffusion](https://huggingface.co/papers/2612.06732)（31▲，本份最高）：文本与图像都用连续扩散生成，检验它是否缓解 AR 文本与扩散图像两个目标在联合训练中的竞争。
- [Drawing What Multimodal Models See Reveals What They Miss](https://huggingface.co/papers/2612.09390)（0▲）：让统一模型把自己「看到的」画出来，对比原图找它漏掉的细节，发现失败比直接出题多 2.2–4.1 倍。
- [Knowledge Circuits for Knowledge Manipulation](https://huggingface.co/papers/2612.09775)（12▲）：知识编辑从 FFN 记忆转到电路视角，针对单跳编辑不能泛化到多跳推理。
- [What Do Converging Representations Share?](https://huggingface.co/papers/2612.08354)（1▲，单作者）：用 channel theory 形式化 Platonic Representation Hypothesis，指出能共享的内容受两边观察都可见的内容限制。
- [MIRAGE](https://huggingface.co/papers/2612.11602)（5▲）：流式视频助手「何时开口」，用图像-文本数据合成答案与时刻都由构造精确的图像流。
- [LynnReal-Omni 2.0](https://huggingface.co/papers/2612.11071)（9▲）：27B 导演 LLM（由社区后训练的 Qwen3.8-27B 经 SFT ＋ RLOO 得到）＋ 32B / 27B 扩散渲染的 1080p 影片生成。
- [WorldGround3D](https://huggingface.co/papers/2612.11709)（13▲）· [VSurf](https://huggingface.co/papers/2612.10398)（6▲）· [WorldRender](https://huggingface.co/papers/2612.11702)（2▲）· [MemCWM](https://huggingface.co/papers/2612.06486)（0▲，代码世界模型里用代理深度把像素投到历史关键帧，回访时记住外观）· [CHARM](https://huggingface.co/papers/2612.03308)（1▲，Hilbert 顺序自回归图像生成）· [Inspiration Sliders](https://huggingface.co/papers/2612.11002)（2▲）· [PaperAvocado](https://huggingface.co/papers/2612.11037)（0▲，可编辑的论文方法图 SVG）。

**其他**

- [Scaling Enables Generalist Brain MRI Foundation Models](https://huggingface.co/papers/2612.07385)（6▲）：最大 1B 的 3D ViT、981 个公开来源 2.8M 次扫描，30 个任务上分类与分割同时 SOTA。
- [Fault Limits of Key-Bound Masked Publication for ML-DSA-44](https://huggingface.co/papers/2612.08803)（0▲）：ML-DSA-44 实现在本地验证完成前就把候选签名写进调用方可见缓冲区；可预测种子故障下直接发布与私有暂存 800/800 次恢复出私钥向量 s₁，key-bound masking 0/400。⟹ 后量子签名在**实现层**的失效，与 W49 那几条「格密码底层数学弱点」不是同一层，不合并。

## 趋势

1. **记忆与教师信号都在「看平均看不出来」的地方出事。** DejaVuBench：control 的种子间标准差 ≤4.5，带记忆的 20–41；Imitation：准确率涨 3 点的同时 transfer 涨到 +19.4。两篇给的对策形状相同：**报方差 / 报示踪量，不要只报均值**。
2. **「通过了检查的数据或记忆是坏的」本份三次**：DejaVuBench 里的过期规则、Illusion of Success 的成功演示、Finance Last Exam 的 ungated 部分分（加了红线才露出来）。三处的修法都是加一个**不由被测方产出的检查**：环境核对、闭环可靠性判据、硬红线。
3. **评测环境自己的泄漏点被当成结果报出来**：DejaVuBench 附录 C 的四条（假设性查询 80%、规则名在注释里 103/120、记忆 git 仓库带 reward 45/54、verifier 残留参考解）。这类附录现在比主结果更值得抄。
4. **反事实探针继续扩散**：KV 补偿换别人的统计量仍保留 82–92% 收益、MLLM 画出自己看到的东西、Imitation 的随机孪生。

## Open Questions

- DejaVuBench 的 file store 方差主要来自「第一次写下什么」。若在写入时强制附上**适用范围与失效条件**（EAL-Bench 的 scope / validity / revocation 字段），种子间方差会不会降？作者没测。
- Imitation 的 reachable-first 审计要对每个标签采样 16 次。在 agent 轨迹（不是单个数字答案）上，「学生会不会说出这个标签」该怎么定义？
- Finance Last Exam 的 89 个红线若换成另一家机构的从业者来定，排名会变多少？这决定 gated 分数是「金融能力」还是「这批访谈对象的验收习惯」。
- `2612.01093` 与 LimX 三篇明天是否重现。

## References

| arXiv | 标题 |
|---|---|
| [2612.06732](https://huggingface.co/papers/2612.06732) | Unified Continuous Diffusion for Multimodal Modeling |
| [2612.02290](https://huggingface.co/papers/2612.02290) | GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots |
| [2612.10884](https://huggingface.co/papers/2612.10884) | DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons? |
| [2612.11709](https://huggingface.co/papers/2612.11709) | WorldGround3D: Any-Prompt Monocular 3D Grounding in the Wild |
| [2612.09775](https://huggingface.co/papers/2612.09775) | Knowledge Circuits for Knowledge Manipulation in Large Language Models |
| [2612.07500](https://huggingface.co/papers/2612.07500) | Three Types of Cost-Aware LLM Routing |
| [2612.11071](https://huggingface.co/papers/2612.11071) | LynnReal-Omni 2.0: Scaling Agentic Multimodal Video Models with a Director LLM for 1080p Film Production and World Interaction |
| [2612.10041](https://huggingface.co/papers/2612.10041) | Bielik 11B v3.2: Multilingual Continual Pre-training and Post-training for European Languages |
| [2612.07385](https://huggingface.co/papers/2612.07385) | Scaling Enables Generalist Brain MRI Foundation Models |
| [2612.10398](https://huggingface.co/papers/2612.10398) | VSurf: Feed-forward Visual Surface Learning with Structured Scene States |
| [2612.07980](https://huggingface.co/papers/2612.07980) | AOPSI: Assisted On-Policy Self-Improvement for World Action Models |
| [2612.10781](https://huggingface.co/papers/2612.10781) | The Illusion of Success: Why Valid Demonstrations Break Visuomotor Policies |
| [2612.11602](https://huggingface.co/papers/2612.11602) | MIRAGE: Unlocking Proactive Video Understanding from Image Streams |
| [2612.10944](https://huggingface.co/papers/2612.10944) | JAM: A Joint-Embedding Predictive Action Model for Visual Robot Control |
| [2612.11484](https://huggingface.co/papers/2612.11484) | MiniMax-M4: Scaling Model Intelligence Under Compute Constraints |
| [2612.11620](https://huggingface.co/papers/2612.11620) | What Learned KV-Cache Compensation Actually Repairs |
| [2612.10511](https://huggingface.co/papers/2612.10511) | Finance Last Exam: Can Frontier Agents Survive Senior Review on Practitioner-Built Financial Work? |
| [2612.10823](https://huggingface.co/papers/2612.10823) | TinyLoop: Selective Block Looping Makes Parameter-Efficient DiTs |
| [2612.11002](https://huggingface.co/papers/2612.11002) | Inspiration Sliders: Exploring Inspiration with Training-Free Image Editing |
| [2612.11421](https://huggingface.co/papers/2612.11421) | MGraph: A Multi-Level Graph-Based System for Observing, Diagnosing, and Simulating Large-Scale LLM Training |
| [2612.11702](https://huggingface.co/papers/2612.11702) | WorldRender: A Multi-Modal and Multi-Fidelity Dataset for Proxy-Conditioned World Modeling |
| [2612.03308](https://huggingface.co/papers/2612.03308) | CHARM: Compressible Hilbert Order Autoregressive Model for Image Generation |
| [2612.08354](https://huggingface.co/papers/2612.08354) | What Do Converging Representations Share? A Channel-Theoretic Content Decomposition of Cross-Modal Alignment |
| [2612.08887](https://huggingface.co/papers/2612.08887) | DemoShift-Bench: Are In-Context Learning Robot Policies Ready Beyond Curated Demonstrations? |
| [2612.10013](https://huggingface.co/papers/2612.10013) | RoboProgress: Dense Reward Prediction with Spatio-Temporal Reasoning |
| [2612.10857](https://huggingface.co/papers/2612.10857) | Proximal Actor-Critic |
| [2612.11691](https://huggingface.co/papers/2612.11691) | Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own |
| [2611.35666](https://huggingface.co/papers/2611.35666) | How Should We Rerank Multi-Constraint Video Search? Whole-Query Judgments, Frames, and Their Cost |
| [2611.40749](https://huggingface.co/papers/2611.40749) | Code2RSI: Towards Recursive Self-Improvement for Real-to-Sim Code World Models |
| [2612.06486](https://huggingface.co/papers/2612.06486) | MemCWM: Memory for Revisits in Code World Models |
| [2612.08803](https://huggingface.co/papers/2612.08803) | Fault Limits of Key-Bound Masked Publication for ML-DSA-44: Cross-ISA Counterexamples, Key Recovery, and a Hardened Release Decision |
| [2612.09390](https://huggingface.co/papers/2612.09390) | Drawing What Multimodal Models See Reveals What They Miss |
| [2612.10031](https://huggingface.co/papers/2612.10031) | Is AI Interpretability Out of Control? Mapping and Auditing Methodological Risks |
| [2612.11037](https://huggingface.co/papers/2612.11037) | PaperAvocado: Text-to-SVG Generation for Academic Illustrations |
