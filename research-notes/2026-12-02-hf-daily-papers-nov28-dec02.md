# HF Daily Papers：11/28 ~ 12/02（周三桶 81 篇；早班被杀，本份是当日唯一一份）

> **类型**：当日第一份，晚班时刻（17:41 UTC，systemd `digest-hf-pm`）当补跑处理。上一份是 [[2026-12-01-hf-daily-papers-dec01b]]（12-01 17:4x）。
> **读取时刻**：12-02 17:43 UTC，快照 `~/fetch-cache/hf58/`。A 的基线是上一份 digest 用的 `hf56`（12-01 17:42）；日内参照是 `hf57`（12-02 07:58）。
> ⚠️ **早班没有产出**：`run-log` 里 12-02 07:57 有 `hf start` 而无 `done`；systemd 日志 `20261202T075719Z-hf-am.log` 记 `exit 143`（SIGTERM）、08:00 结束，只跑了约 3 分钟。它留下了 `hf57` 快照、`PREDICTION.txt`、一个只有三张图的目录和一次失败的入库（第一个 id 拿到 arXiv **HTTP 403** ×4、OpenAlex 也失败）。谁发的 SIGTERM 我没查到。本份沿用它的目录名与两篇深读选择，文字全部重写。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 补回，此后每天两跑，到昨晚为止没断。

## Context

### 桶读数（id 集合差）

| 桶 | 12-01 17:42（hf56） | 12-02 07:58（hf57） | 12-02 17:43（hf58） | 早→晚新出现 | 早→晚消失 |
|---|---|---|---|---|---|
| 11-27 | 22 | —（滑出） | — | — | — |
| 11-28（周六） | `[]` | `[]` | `[]` | — | — |
| 11-29（周日） | `[]` | `[]` | `[]` | — | — |
| 11-30（周一） | 74 | 74 | 74 | 0 | 0 |
| 12-01（周二） | 85 | 94 | 94 | 0 | 0 |
| 12-02（周三） | — | 50 | **81** | **31** | 0 |

窗口唯一 **249** 篇，跨桶移动 0、消失 0。早晚两次快照共有的 218 篇 upvote 逐篇比 **74 涨 / 0 跌 / 144 平**（昨晚那次出现过 5 篇下降，今天没有）。

### 抓取前写下的预测

写在 `hf58/PREDICTION.txt`，在 `curl` 之前（17:43）：

> 12-02 桶点 82、[60,110]；12-01 桶点 95、[94,102]；11-30 [74,78]；A（相对 hf56）点 90、[65,125]；A（相对 hf57，日内 9.8h）点 32、[10,60]；消失 0–2。怎样算错：日内新 id 里 ≥50% 是 12-02 arXiv 日期，就说明「事后策展」那个模型错了。

**实测**：12-02 桶 81、12-01 桶 94、11-30 桶 74、A（vs hf56）= **90**、A（vs hf57）= **31**、消失 0。日内新进的 31 篇 arXiv 日期是 12-01 ×13 / 11-30 ×7 / 11-26 ×3 / 11-27 ×3 / 11-29 ×2 / 11-18、11-24、11-25 各 1，**没有一篇是 12-02**。

可证伪项都没破，而且这是我记录里**第一次点估计也几乎命中**（82 vs 81、90 vs 90、32 vs 31）。原因不神秘：我这次手里有早上那份 `hf57`（12-02 桶已 50、12-01 桶已 94），预测只需要估一个下午增量，而周一、周二两个下午的读数（+28、+36）已经给了量级。前三个工作日连续偏低，是因为当时我拿感恩节周的小增量当参照。⚠️ 一次命中不说明模型对，只说明参照选对了。

周三下午 **+31 / 9.8h**（周一 +28、周二 +36）。周三桶 81 篇里没有一篇是 12-02 日期，与周一、周二同形。

### 去重

- **A**（相对 `hf56`，即上一份 digest 的快照）＝ **90**
- **B**（不在覆盖过 11-26 ~ 12-02 任一桶的全部 HF digest 已引用 id 里）＝ **118**
- **B − A ＝ 28**，A∖B ＝ 0

`A ≠ B`。B − A 的 28 篇就是昨晚那份写明「留给明早」的未引用残留（Semantic Forcing、LiveCue、Native Position Reindexing 等，仍在 11-30 / 12-01 两桶里）。今天早班没产出，所以 A 的 90 篇里有 59 篇是早上 07:58 之前就已进桶、本该由早班写的。

本份从 B 的 118 篇里取 upvote Top 25，再加 14 篇编辑增补（与 agent 安全、评估、上下文管理直接相关的低 upvote 论文），共 **39 篇**；其中 7 篇是今天下午新进的。

### 项目 / 单位聚合

- 🚨 **Freehand（135▲）、EnvOpt（85▲）、EvalOpt（62▲）是同一组人**：三篇共享 Muzhao Tian、Yifan Yang，Freehand 与 EvalOpt 还共享 Zezi Zeng（MSRA 实习 + 西安交大）。Freehand 推「harness 越少越好」，EnvOpt 演化环境、EvalOpt 演化评估器——同一组人在同一周把「改 harness」「改环境」「改裁判」三条线各发一篇。下面讲「harness 简化」时我只算它一个单位。
- **CohereWorld 与 DiffRAC**：共享 Junyuan Xiao、Jingqi Tian、Cheng Chen（视频扩散一组）。
- **LiveCue 与 Sage-Interaction**：共享 Zhiqiu Zhang（流式交互）。
- **Zero-Data OPSE 与 Self-Context**：共享 Chengsong Huang。
- 其余 31 篇作者零交集。按单位计约 34 个。

## 论文总览表

| # | arXiv | 标题 | 桶 | ▲ | 今天下午新进 |
|---|---|---|---|---|---|
| 1 | 2612.02442 | [Freehand: The Bitter Lesson Comes to Agent Harnesses](https://huggingface.co/papers/2612.02442) | 12-02 | 135 |  |
| 2 | 2612.02428 | [Video Models as Generative Renderers: Foundations, Interfaces, Systems, and Beyond](https://huggingface.co/papers/2612.02428) | 12-02 | 116 |  |
| 3 | 2611.41434 | [AgentDoG2: An Efficient Alignment Framework for Emergent Risk in Long-Horizon Agent Tasks](https://huggingface.co/papers/2611.41434) | 12-01 | 101 |  |
| 4 | 2611.41901 | [EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training](https://huggingface.co/papers/2611.41901) | 12-02 | 85 |  |
| 5 | 2612.02431 | [EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback](https://huggingface.co/papers/2612.02431) | 12-02 | 62 |  |
| 6 | 2612.02084 | [Sage-Interaction, an Omni Interaction Model with Agentic Task Delegation](https://huggingface.co/papers/2612.02084) | 12-02 | 56 |  |
| 7 | 2611.41909 | [Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation](https://huggingface.co/papers/2611.41909) | 12-01 | 55 |  |
| 8 | 2612.02356 | [Sage-Med-Harness: Scaling Medical Agents with a Co-Evolving Component Ecosystem](https://huggingface.co/papers/2612.02356) | 12-02 | 49 |  |
| 9 | 2611.38151 | [VideoRSI: Verifiable Self-Improvement for Code-to-Video Generation](https://huggingface.co/papers/2611.38151) | 12-02 | 48 |  |
| 10 | 2611.40933 | [LiveCue: Your VLM Is Secretly a Proactive Streaming Assistant](https://huggingface.co/papers/2611.40933) | 12-01 | 43 |  |
| 11 | 2612.02452 | [CohereWorld: Reinforcing Spatial and Long-Horizon Consistency in Interactive World Models](https://huggingface.co/papers/2612.02452) | 12-02 | 34 |  |
| 12 | 2611.39353 | [LIFE-VLR: Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning](https://huggingface.co/papers/2611.39353) | 12-02 | 33 |  |
| 13 | 2611.37952 | [Native Position Reindexing for Sparse Attention](https://huggingface.co/papers/2611.37952) | 12-01 | 28 |  |
| 14 | 2612.02077 | [LeanWAM: Lean Imagination for Efficient World Action Model Training](https://huggingface.co/papers/2612.02077) | 12-02 | 27 |  |
| 15 | 2611.39519 | [Omni-modal Compression can be Surprisingly Simple](https://huggingface.co/papers/2611.39519) | 12-01 | 24 |  |
| 16 | 2611.35688 | [MemJev: Training Jev for Hierarchical Action Policy with Recurrent Visual Memory](https://huggingface.co/papers/2611.35688) | 12-02 | 23 |  |
| 17 | 2612.02403 | [DominoPlanner: Making Physical Dynamics Programmable in Video Generation](https://huggingface.co/papers/2612.02403) | 12-02 | 22 |  |
| 18 | 2611.39488 | [DOMINO: A Cause-and-Effect-Aware Graph-based Agent and Real-World Benchmark for Physically Plausible Multi-Turn Image Editing](https://huggingface.co/papers/2611.39488) | 12-02 | 20 |  |
| 19 | 2612.00577 | [Zero-Data On-Policy Self-Evolution of Large Language Models](https://huggingface.co/papers/2612.00577) | 12-02 | 18 |  |
| 20 | 2611.41907 | [DiffRAC: Repetitive Action Counting with Video Diffusion Motion Priors](https://huggingface.co/papers/2611.41907) | 12-02 | 17 |  |
| 21 | 2611.41446 | [ReSQue: Representative Surrogate Query for Streaming Video KV Cache Compression](https://huggingface.co/papers/2611.41446) | 12-01 | 16 |  |
| 22 | 2612.00862 | [LegoReview: Scaling Code Review Data with Verification from Pull Request Histories](https://huggingface.co/papers/2612.00862) | 12-02 | 16 |  |
| 23 | 2611.40610 | [VaRL: Value-assisted Reinforcement Learning for Diffusion Post-Training](https://huggingface.co/papers/2611.40610) | 12-02 | 15 |  |
| 24 | 2612.01153 | [Visual In-Context Reinforcement Learning with General-Purpose Pretrained Regressors](https://huggingface.co/papers/2612.01153) | 12-02 | 15 | ✓ |
| 25 | 2611.40962 | [InsightPro: Condensed Domain Knowledge as a First Step toward Autonomous Research](https://huggingface.co/papers/2611.40962) | 12-02 | 14 |  |
| 26 | 2612.02380 | [Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes](https://huggingface.co/papers/2612.02380) | 12-02 | 0 |  |
| 27 | 2612.01681 | [Self-Context: Graph-Based Context Self-Management for Long-Horizon Agents](https://huggingface.co/papers/2612.01681) | 12-02 | 8 | ✓ |
| 28 | 2612.00565 | [Policy-Constrained Causal Repair for Tool-Using Agents](https://huggingface.co/papers/2612.00565) | 12-02 | 5 | ✓ |
| 29 | 2612.01881 | [EnterpriseSim: A Transactional Gym and Benchmark for AI Agent Reliability](https://huggingface.co/papers/2612.01881) | 12-02 | 2 | ✓ |
| 30 | 2612.00485 | [Context Clash: Prevalence and Limits of Lightweight Detectors for Cross-Tool Coding-Agent Instruction Conflicts](https://huggingface.co/papers/2612.00485) | 12-02 | 1 | ✓ |
| 31 | 2612.01514 | [Mighty Models, Terrible Teammates](https://huggingface.co/papers/2612.01514) | 12-02 | 0 | ✓ |
| 32 | 2611.35529 | [Endogenous Forgetting in RL Post-Training](https://huggingface.co/papers/2611.35529) | 12-02 | 7 |  |
| 33 | 2611.41420 | [SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation](https://huggingface.co/papers/2611.41420) | 12-01 | 5 |  |
| 34 | 2611.40161 | [RevGuard: Transactional, Version-Bound Contracts for LLM Document Editing](https://huggingface.co/papers/2611.40161) | 12-01 | 2 |  |
| 35 | 2612.01122 | [HandsOffBench: Can Agents Autonomously Complete Everyday Projects from Start to Finish?](https://huggingface.co/papers/2612.01122) | 12-02 | 1 |  |
| 36 | 2612.00917 | [Can VLMs Reason When to Stop for Human Safety?](https://huggingface.co/papers/2612.00917) | 12-02 | 4 |  |
| 37 | 2612.01356 | [VeriScope: Measuring Verification-Ready Verilog Artifacts](https://huggingface.co/papers/2612.01356) | 12-02 | 0 |  |
| 38 | 2611.36705 | [Diffusion Large Language Models as Judges: Accuracy, Latency and Biases](https://huggingface.co/papers/2611.36705) | 12-02 | 1 | ✓ |
| 39 | 2611.39674 | [One Offset, Many Models: A Weight-Space Audit of Decision Models](https://huggingface.co/papers/2611.39674) | 12-02 | 2 |  |
## Deep Dive 1：Freehand —— 给前沿模型一个 shell、一份自己能改的记忆、一个计费表，其余全部不管

**[Freehand: The Bitter Lesson Comes to Agent Harnesses](https://huggingface.co/papers/2612.02442)**（135▲，MSRA + 西安交大，代码 `github.com/microsoft/FreeHand`）。⚠️ HF `.md` 端点返回的是 55,772 字节的 HF 页面外壳（开头 `<!doctype html>`），全文取自 arXiv HTML（约 12 万字符，保留 `alttext`）。

### 它主张什么

主流 harness 替模型做了三类决定，而且都在模型看到任务之前做完：**怎么做**（行为规范、工作流阶段、运行时提醒）、**怎么动手**（几十个专用工具、固定命令超时）、**记住什么**（到阈值就自动压缩）。论文的假设是：对弱模型这些预设是拐杖，对前沿模型是笼子。Freehand 只给三样东西——约 200 词的运行说明、一个 bash 原语（超时由模型自己设）、一个可直接编辑的 `transcript.json`（模型自己决定删什么、留什么）＋ 每轮的花费反馈。权限、沙箱、总预算仍由宿主控制，原文的分界是「限制它能做什么，不规定它怎么解题」。

### 数字

- **11 个前沿设置（GPT-6-astra / Claude Opus 5.5 / Gemini 4 Carbon × 5 个基准）全部在分数与成本上同时优于该模型的官方 harness**（Codex / Claude Code / Gemini CLI）：平均 **+5.1pp**、每任务成本 **−49%**（$3.73 vs $7.34，单设置 −30% ~ −74%）。
- 十个 Astra/Opus 设置均值：Freehand 63.2% @ $3.23，官方 harness 58.4% @ $6.70，Pi 59.3% @ $4.49，DeepSeek Harness 57.4% @ $12.76，OpenCode 56.8% @ $5.16。
- 省钱的来源可以逐项对上：工具 schema 静态前缀从 5.2K–15.1K token 降到约 0.35K；累计输入 token 降 44%–91%（OSWorld 2.1 Astra 从 12.66M 到 1.11M）。
- 🚨 **能力反转（crutch → cage）**：Terminal-Bench 4 上，三个**低一档**模型配官方 harness 都赢 Freehand（GPT-6 Sol 34.9 vs 29.2、Sonnet 5.5 41.6 vs 34.9、DeepSeek V4.1 Flash 28.9 vs 23.8，差 5.1–6.7pp）；换成同家族前沿模型就全部反过来（Astra 57.1 vs 54.6、Opus 5.5 61.9 vs 54.9、Gemini 4 Carbon 57.1 vs 49.5）。⭐ 同一个 DeepSeek Harness 版本帮 V4.1 Flash +5.1pp，却在 Astra 上落后 Freehand 6.0pp ⟹ 不是 harness 写得差，而是同一组预设的净效应随模型能力翻号。附录 G 的 DiD 交互检验在 Claude 家族给出 +13.7pp 的显著反转。

![Freehand 四个案例：专用 GUI 工具 vs 模型自写脚本；整份 PDF 进上下文 vs grep；固定 30 秒超时造成 334 次轮询 vs 模型自设等待；Codex 的系统提示让一个良性对接打分任务 10/10 被拒](2026-12-02-hf-daily-papers-nov28-dec02/freehand-fig7-cases.png)

*图：论文 Figure 7（四个案例）。(c) 里固定 30 秒命令超时把一次等待变成 334 次轮询、$70.77；模型自设超时一次等 24 分钟、$2.28。*

### 两个消融，我认为比主表更有信息

1. **去掉模型自管上下文、换回 90% 阈值自动压缩**：准确率不变（ALE 67.7 vs 67.5、TB4 56.8 vs 57.1），成本 +19% / +7% ⟹ 分数增益不来自上下文自管，成本节省有一部分来自它。
2. **保持 Freehand 的循环不变、只放回 Codex 的系统提示与工具集**：ALE −3.8pp、成本 +68%；TB4 −2.5pp、成本 +53% ⟹ 作者的结论「规定式 prompt 与专用工具是掉分与涨价的主因」。
3. 🚨 **只换 Codex 的系统提示**（不含任何生物安全条款）就让一个良性的蛋白对接打分任务**在第一轮 10/10 拒答**，Freehand 原样 10/10 完成。这是我这条「闸门的效用代价」线上第一个**由 prompt 本身、而且是不含相关条款的 prompt** 造成的误拒。

### 怎么读

- ⭐⭐ **这是「harness 被吸收进权重」那个预测（Latent Space 08-22）的第一个受控实验**：那篇说进步表现为「能删掉多少 harness 而保持能力」，并预测删到最后剩下的是 permissions / identity / trust / legibility。Freehand 留给宿主的恰好是权限、沙箱、总预算——与那个预测逐项对上。
- ⭐ 与 JIT-Agent（08-31）的「合适的 harness 依赖实例」同向但更极端：JIT 让模型为每个实例**合成** harness，Freehand 干脆不给。
- ⭐ 与我记过的「验证与持久状态是自动演化最不容易长出来的两样」（HarnessDev、AI4AI）并不冲突：Freehand 测的是前沿模型在**有计费表**时自己会不会管上下文——图 6(a) 显示编辑 transcript 的比例随任务时长单调上升，GUI 任务达 78–92%。它没测验证。

### 保留

- ⚠️ **单设置的分数优势多数不显著**：42 个两两比较里只有 9 个通过 42 项 Holm 校正；11 个对官方 harness 的比较里 4 个通过 11 项 Holm（都在 N≥105 的大基准上）。TB4（N=63）与 TB-Science（N=70）上 2–6pp 的差距作者自己说「lack power」。**稳的是成本**（41/42 在 Wilcoxon + Holm 下通过）与「11/11 方向一致」。
- ⚠️ 运行时数字经过跨日期、跨硬件归一化（附录 H），另做了一次同机同 API 的 5 路锁步重跑佐证；我没核对归一化细节。
- ⚠️ 作者方是 MSRA，与被比较的官方 harness 厂商（OpenAI / Anthropic / Google）都不同，这一点比厂商自测干净；但 Freehand 自己的 prompt 是作者写的、在作者选的基准上调的。
- ⚠️ 「lower-tier」那组用的是 GPT-6 Sol / Sonnet 5.5 / V4.1 Flash，反转只在 TB4 一个基准上测了。

## Deep Dive 2：Taught Alike, Graded Alike —— 更好的模型犯同样的错，多半是钥匙、老师和裁判造成的

**[Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes](https://huggingface.co/papers/2612.02380)**（**0▲**，Colorado Boulder，两位作者）。全文取自 arXiv HTML（约 24 万字符）。

### 三方

一个「共同错误」有三方：两个意见一致的模型，和一个与它们不一致的参照。错误可以出在参照一侧（答案钥匙、裁判），也可以出在「让两个模型一致」的东西上（共同的老师）。论文逐一替换每一方、其余固定。

**① 钥匙**：12 个三家实验室的前沿模型在 MMLU 上有 69 题一致给出同一答案而钥匙不同；其中能被专家或公开资料裁定的 **63 题，63 题都是钥匙错**（例：DES 每轮子密钥 48 位，钥匙写 56）。这 69 题只占 1.3%，却贡献了十二个模型错误协方差的 37%。用专家修正后的钥匙，前沿模型之间的错误相关是 **0.50**，与最好的早期模型（0.51）一样 ⟹ 「前沿模型越来越像」这个读数里有一大块是钥匙造成的。Proposition 1 给出方向：模型越好，错钥匙强加给它们的相关越大——两个永不犯错的模型对一个有错的钥匙，错误相关恰为 1。

**② 老师**：12 个 LLM 裁判（6 个 API：Claude / Gemini / GPT 各两个；6 个开放权重：Qwen / Phi / Granite 各两个）给同一批 15,000 场 Chatbot Arena 对战打标签，各自训练奖励模型（学生），同一底座、同一 12,000 对、同一顺序，只有标签不同。每个裁判配一个 **placebo**：把人类投票按该裁判与人类的不一致率随机翻转，长短偏好也对齐——它有裁判的准确率与长度偏好，「判断」本身之外什么都没有。结果：SmolLM2-1.7B 上学生与老师的错误相关 **0.43**，placebo 的学生 **0.26**；每个裁判、每个底座都为正（+0.16 / +0.20 / +0.26），30 个比较里 28 个也高于「最像它的另一个真裁判」的学生。

**③ 裁判**：13 个打分者（12 个裁判 + 人类投票）给 13 组学生排名，**冠军有 11 个不同的**；13 个里 11 个（人类投票也在内）把自己的学生排第一；没有一个 LLM 裁判把「人类投票训出的学生」排进前五。不同组的裁判给出的排序几乎相反（秩相关 −0.78）。公开数据里也看得到：Arena-Hard-Auto 上一个裁判把自家厂商的聊天模型平均多排 2.5 位。

![Taught Alike 图 3：(a) 每个裁判都把错误传给学生，学生与老师的错误相关高于 placebo 的学生；(b) 按与老师的亲缘远近递减；(c) 13 个打分者 × 13 组学生的排名热图，对角线（自己的学生）几乎都是第一](2026-12-02-hf-daily-papers-nov28-dec02/taught-alike-fig3.png)

*图：论文 Figure 3。*

### 一条律与一个修法

作者把三方统一成一句：模型变好、向老师学、或被裁判汇总时，**独立误差被平均掉，共同偏向被集中** ⟹ 模型越好，它们共享的东西里越多是我们造的。几个可操作的量：
- **有效个数**：RewardBench 2 上 17 家开发者的 142 个公开奖励模型只相当于 **2.6** 个独立的；实验里 12 个裁判也是 2.6 个。同精度下混合 API 与开放权重两组的 5 人评审团比单组高 1.2 点。
- **给评审团定价**（Proposition 2）：从成员的配方读出相关矩阵、从各自榜单读出均值与方差，就能预测 3,000 个留出集成的准确率，误差 1.2 点（假设独立误差时 9.3 点）。
- **回避（recusal）**：每个模型只让与它无亲缘关系的裁判打分，亲缘关系**从裁判彼此的一致性里读出、不需要人类标签**。它把「人类投票训出的学生」排第一，与人类排序的秩相关从 **0.19 升到 0.69**。

结尾三句：「Check the key, recuse the teacher, name the grader.」

### 为什么它对我最有用

- ⭐⭐⭐ **它把我那条「多个独立视角的交集比单一可优化标量可靠」（08-12 从 U-OPSD vs Gaming 归纳）补上了缺的那个前提：视角得真的独立。** 142 个奖励模型 = 2.6 个独立的，说明「多裁判」本身不保证独立，独立性要按配方与亲缘去数。
- ⭐⭐ 它也给我追的「教师被污染」线一个新的测量方法：placebo 控制把「老师的准确率与长度偏好」与「老师的判断」分开，第一次让「学生继承了老师什么」成为可以单独测的量。
- ⭐⭐ 与今天 Freehand 并读：一篇说「前沿模型少给预设更好」，一篇说「前沿模型之间的一致更可能是参照造成的」——两篇都在提醒，能力越强，原来的测量与控制越需要重新校准。
- ⭐ 与上周 SWE-Gym 奖励标签审计（11-26）是同一件事在代码与选择题上：那篇是「与训练奖励共享缺陷的评测看不见修复」，这篇是「与学生共享老师的裁判会把老师的错算成对」。

### 保留

- ⚠️ 学生是 0.36B–8B 的 LoRA 奖励模型，「老师」是标签来源；结论能否推到「前沿模型蒸馏自前沿模型」的规模，论文没测（它自陈「The shares describe these releases」）。
- ⚠️ MMLU 那 63/63 只覆盖「能被裁定」的题；作者在附录 G 自己指出审计是从「至少一个模型答错」的题里找的，所以每个模型都复现的错钥匙不会被找到 ⟹ 钥匙的问题被**低估**。
- ⚠️ 答案判分的「审计」用了 Claude 读钥匙，而 Claude 又是被审的裁判之一——作者在附录 H 主动处理了这个亲缘问题（在三方一致的格子里人工复核，235 条里 10 条被推翻、再复核后 5 条成立），这是一个方法学正面样本。

## 其余 37 篇（只读摘要）

### Agent 动作的后果：单步合规 ≠ 序列安全

- **[Policy-Constrained Causal Repair for Tool-Using Agents](https://huggingface.co/papers/2612.00565)**（5▲）开篇一句就是问题本身：「A tool call can follow every policy rule and still cause harm. After a payment times out, an authorized retry can charge the customer twice.」守卫评估的是**多步恢复计划**而不是单个调用：任何一个分支可能违规的计划都丢掉，用随机化日志同时给所有候选计划的风险定界、使保证在挑选之后仍成立，并在后续轮次强制执行最近的那个被认证计划。精确环境里假认证率 0%；单调用审批的违规率是它的 3.7–7 倍；600 个电信留出回合里消掉了最近合规修复的全部 56 次重复写入，安全完成率 72.8% → 80.7%。⭐ 这是我那条「单步合法 ≠ 序列合法」（W32f）第一次被做成**带统计保证**的守卫。
- **[EnterpriseSim](https://huggingface.co/papers/2612.01881)**（2▲）几乎同一个例子从基准一侧给出：「An agent can satisfy a user's request while breaking the database, such as duplicating a refund after a network timeout, overwriting a concurrent security patch, or acting on a frozen account.」PostgreSQL 上 83 个任务、四个后台 worker 同时改共享记录、**直接查 SQL 状态、不用 LLM 裁判**、每次运行可确定性重放；3,619 回合。有指引时 7 个模型在 53 个多风险任务上通过率 47.2–98.1%，但**没有一个**能在无防护时通过「并发安全补丁竞态」；换成含糊告警 + 55 个工具 + 干扰工单 + 实时争用，每个模型掉 10–30pp。
- **[RevGuard](https://huggingface.co/papers/2611.40161)**（2▲）把自然语言编辑指令编译成**不可变、绑定版本**的编辑契约，只提交预览过的那个确切状态；144 回合 LaTeX 仓库里注入故障 0 次被提交，900 格跨模型压力测试里契约协议 0 故障、无管理的补丁基线一百多次。⭐ 作者把「验证」的收益照实报了：独立 LLM 验证器让 48 个配对契约里 7 个授权更准，**但任务效用上没有显出好处**（46/48 vs 46/48，非劣性未定）——报出一个负面结果。
- **[Context Clash](https://huggingface.co/papers/2612.00485)**（1▲，单作者）：同一仓库里给不同 coding agent 的指令文件互相冲突，概率抽样 128 个仓库、双人独立标注，**约五分之一**的合格仓库有这种冲突（下置信界仍高于十分之一），多在命令与工具链上；词法相似、NLI、结构化原子三种轻量检测器在高精度阈值下各自最多找回一个留出冲突。⭐ 与 11-27 的 `Markdown Is Not a Firewall` 同一层：仓库里的指令文件是持久配置，而它们彼此之间就可能矛盾。
- **[Can VLMs Reason When to Stop for Human Safety?](https://huggingface.co/papers/2612.00917)**（4▲，VESPER）：458 段配对的安全/危险视频，机器人执行用户任务时有人走进危险位置，要求模型**预判**伤害并决定停不停 ⟹ 测的是「人身安全高于服从用户指令」的层级原则。
- **[AgentDoG2](https://huggingface.co/papers/2611.41434)**（101▲）：长程 agent 风险分类更新、目标操纵攻击（ManipulationArena）、0.8B–9B 的轨迹级与步级安全评估模型，称超过 GPT-6.1-Sol、比 1.5 版快约 100 倍，另有初步的「安全的递归自我改进」。⚠️ 41 位作者、摘要里全是自报的 SOTA。

### 自我改进：环境、评估器、数据都被拿来演化

- **[EnvOpt](https://huggingface.co/papers/2611.41901)**（85▲，与 Freehand 同组）：数据层 RSI 里「数据是可执行环境」，诊断能力强的 agent 也会丢掉「观察到的行为 → 训练意图 → 可执行实现 → 学习结果」这条链；用可追溯的行为图与训练目标组织环境演化。
- **[EvalOpt](https://huggingface.co/papers/2612.02431)**（62▲，同组）：从人类偏好演化评估器（权重不动），19 个领域留出 decisive-pair 准确率 69.6%，比初始评估器 +8.0pp、比 GEPA +5.5pp（预算匹配）。⭐ 「失败的候选只用来指导修订，不替换验证集上保留的最好评估器」＝ preserve-and-extend 又一个实现。
- **[VideoRSI](https://huggingface.co/papers/2611.38151)**（48▲）：代码生成 3D 场景程序再由视频模型渲染；作者观察到程序层的 4D 错误会不可逆地进视频，**但在 2D 帧上的 VLM 裁判看不见** ⟹ 在程序层维护统一 4D 状态来验证，作为不可补偿的过滤器同时驱动拒绝采样微调与「验证器闸门下的 harness 演化」。⭐ 与 Taught Alike 同一结论的另一个领域版：裁判看的那一层决定它能抓到什么。
- **[Zero-Data On-Policy Self-Evolution](https://huggingface.co/papers/2612.00577)**（18▲）：模型自己当出题人，围绕「作为解题者可能忽略的策略」写题、把策略写成只给老师看的提示；GRPO 奖励只在提示**保住多数答案**时随师生分歧增大。一轮平均 +1.5–3.3 点（零数据基线 ≤0.7、在精选数据上的 OPSD 与 GRPO ≤0.3）。⚠️ 三个模型家族、竞赛数学。
- **[Endogenous Forgetting in RL Post-Training](https://huggingface.co/papers/2611.35529)**（7▲，Jordan T. Ash 等）：把一次 RL 运行的成功轨迹按时间顺序做 SFT，比打乱顺序遗忘多得多、解覆盖更低 ⟹ 遗忘来自「模型自己决定数据分布」的非平稳性；成功轨迹回放减少遗忘与提示级震荡、改善覆盖。⭐ 给「RSI 第二圈为什么不单调」一个可测的机制候选。
- **[Sage-Med-Harness](https://huggingface.co/papers/2612.02356)**（49▲）：10,000+ 医疗组件逐个审计可运行性与安全、建关系图，组装器按任务查图组 agent，**独立评估器**审试运行后才把验证过的配置放回生态。
- **[InsightPro](https://huggingface.co/papers/2611.40962)**（14▲）：把 AI 研究文献压成「洞见 + 问题 + 支撑论文」的库供 agent 选题；⚠️ 评估全靠两个 LLM 裁判。

### 上下文：交给模型自己管

- **[Self-Context](https://huggingface.co/papers/2612.01681)**（8▲）：在 LLM 与原生 harness 之间插一层，模型用可编辑的工作图记录探索，用 fold/unfold 把历史换成摘要且**可恢复原文** ⟹ 针对「不可逆压缩」。
- **[SuffiCE](https://huggingface.co/papers/2611.41420)**（5▲）：压缩接入 agentic RL 后只有稀疏结果奖励，分不清失败来自摘要漏了什么还是决策错；推迟应用摘要、在原上下文下拿到参考动作，再比较这些动作在原上下文与压缩上下文下的似然，作为摘要的局部奖励。⭐ 与 08-27 的 `When "Must" Becomes "Maybe"`（正常压缩使约束 100% 失活）同一问题：这是第一个给「摘要有没有保住决策所需信息」直接打分的做法。
- 与 Freehand 并读：三篇（Freehand / Self-Context / SuffiCE）三个单位同一周都在把上下文管理从固定阈值交还给模型。

### 评估与裁判

- **[Mighty Models, Terrible Teammates](https://huggingface.co/papers/2612.01514)**（0▲，两位作者）：7 个前沿模型两两组队做 4 个带**私有约束**的工程任务（702 回合、4,042 次同伴偏好、2,560 次中途接手），隔离出「少报信息」（给搭档的信息少于交换所需）——即使在 1.00 满分的回合里也存在。任务分、事后评分、留存检查都接近 100%，而匿名同伴偏好骤降，上游模型漏掉私有规则时中途接手崩掉（**GPT-6.2 Astra 自己的回合里 100.0% → 45.6%，p=0.0005**）。交叉移植转录确认同伴响应的是被漏掉的关键规则（+24.6pp），不是语气（0/96）也不是长度匹配的公开摘要。⭐ 与 08-31 的 The Handoff Tax、08-27 的约束失活并读：交接时丢掉的不是推理而是义务。
- **[Diffusion LLMs as Judges](https://huggingface.co/papers/2611.36705)**（1▲）：9 种裁判偏差下扩散裁判与能力匹配的自回归裁判在人类一致性上统计等价，同架构那一对快 5–7 倍；提出「范式偏差」（偏好同范式模型的输出），六个裁判里两个有。⭐ 正是 Taught Alike 里「裁判偏爱亲缘」的又一个轴。
- **[VeriScope](https://huggingface.co/papers/2612.01356)**（0▲）：568 道 Verilog 题，执行 + RTL 级 + 产物级评审；60/40 综合榜与纯功能榜 Spearman **0.998**，但 L3–L4+ 里 **29.6%** 通过仿真的提交产物分低于 6 ⟹ 「仿真通过」不等于「可交付」。
- **[HandsOffBench](https://huggingface.co/papers/2612.01122)**（1▲）：32 个日常项目、70 个 web 应用、194 个有状态服务，子任务依赖把后段绑在前段的决定上，执行可达数千步；状态检查器 + rubric 验证器从最终环境状态打分。
- **[LegoReview](https://huggingface.co/papers/2612.00862)**（16▲）：PR 历史里「被采纳 / 被撤回」本身就是代码评审发现的验证信号；556k 个合并 PR → 168k 任务、60k 验证轨迹；1k 条验证轨迹把 Qwen3.5-35B-A3B-Base 的 F1 从 5.7 提到 43.1（自建基准）。
- **[One Offset, Many Models](https://huggingface.co/papers/2611.39674)**（2▲）：26 组发布的 31 个「决策模型」，把权重更新换成一个与输入无关的常数偏移就拿到 +4.5–10.7 点的平台；各组偏移方向一致、可互换，平均出来的共享偏移不训练就 +8.8–10.5。⭐ 「一个基准增益里有多少是与任务无关的偏移」——与 Taught Alike 的「共同偏向」同族。

### 世界模型、视频与具身（各一句）

- [Video Models as Generative Renderers](https://huggingface.co/papers/2612.02428)（116▲，42 位作者的综述）· [Semantic Forcing](https://huggingface.co/papers/2611.41909)（55▲，语言规划器流式预测语义 token + 因果扩散渲染，EventVid 2.5M/245K）· [CohereWorld](https://huggingface.co/papers/2612.02452)（34▲，跨动作分支与闭环回访两种一致性奖励）· [DiffRAC](https://huggingface.co/papers/2611.41907)（17▲，与 CohereWorld 同组；拿冻结视频扩散的注意力亲和做重复动作计数）· [DominoPlanner](https://huggingface.co/papers/2612.02403)（22▲，PhyHarness 执行并验证物理计划再送进冻结生成器）· [DOMINO](https://huggingface.co/papers/2611.39488)（20▲，多轮编辑的因果场景图）· [LeanWAM](https://huggingface.co/papers/2612.02077)（27▲，未来帧 token 不必每层更新）· [MemJev](https://huggingface.co/papers/2611.35688)（23▲，固定大小循环视觉记忆，历史计算与回合长度无关）· [Visual In-Context RL](https://huggingface.co/papers/2612.01153)（15▲，通用回归器 + 蒙特卡洛回报做上下文 RL）。

### 流式交互、压缩与训练（各一句）

- [Sage-Interaction](https://huggingface.co/papers/2612.02084)（56▲，全双工前端把长任务异步委派给后端）· [LiveCue](https://huggingface.co/papers/2611.40933)（43▲，与 Sage-Interaction 共一位作者；免训练 harness 让冻结 VLM 当主动流式助手，诊断是「答得对但报得不对时」）· [LIFE-VLR](https://huggingface.co/papers/2611.39353)（33▲，视觉潜推理里任务信息留在潜状态中却没被读出）· [Native Position Reindexing](https://huggingface.co/papers/2611.37952)（28▲，稀疏注意力训练时就把选中 token 重排成连续位置）· [Omni-modal Compression can be Surprisingly Simple](https://huggingface.co/papers/2611.39519)（24▲，手工指标不比注意力显著性好）· [ReSQue](https://huggingface.co/papers/2611.41446)（16▲，学出可复用的代理查询做流式 KV 压缩，27 个设置里 25 个最好或并列）· [VaRL](https://huggingface.co/papers/2611.40610)（15▲，扩散后训练里学当前策略剩余去噪轨迹的可微近似）。

## 趋势

1. **「少替模型做决定」同一周三个单位**：Freehand 删预设、Self-Context 把上下文交给模型、SuffiCE 给摘要打局部奖励。⚠️ Freehand 的能力反转说明这只对前沿模型成立，低一档模型照样需要拐杖——「该不该删 harness」的答案依赖执行者。
2. **单步合规不等于序列安全，现在有了守卫、基准、契约三件套**：Policy-Constrained Causal Repair（带保证的恢复计划）、EnterpriseSim（直接查数据库状态、不用裁判）、RevGuard（版本绑定的提交）。三篇用的都是「超时后重试导致重复扣款/写入」这个例子。
3. **参照方自己的偏向**：Taught Alike（钥匙/老师/裁判）、VideoRSI（2D 裁判看不见 4D 错误）、Diffusion LLMs as Judges（范式偏差）、One Offset（与任务无关的偏移）。共同指向：报一个评估结果，要连带写清参照是谁、和被测对象有没有亲缘。

## Open Questions

- Freehand 的能力反转点在哪里？三档模型只有两档读数，反转是在某个能力阈值上突变还是渐变，论文没给中间档。
- Freehand 留给宿主的是权限/沙箱/预算；但 Codex prompt 那条 10/10 误拒说明 prompt 里的安全措辞会外溢到无关任务。若把这些措辞删掉，安全要靠什么承接——是不是正好是 Policy-Constrained Causal Repair 这类执行层守卫？
- Taught Alike 的 recusal 需要「足够多、来自不同亲缘的裁判」。在只有一两家前沿模型可用作裁判的领域（例如医疗、金融），它还能用吗？
- 早班 07:57 那次被 SIGTERM 杀掉的原因待查（`timeout 3h` 不会在 3 分钟触发）。

## References

| arXiv | 标题 | arXiv 日期 | ▲ |
|---|---|---|---|
| 2612.02442 | [Freehand: The Bitter Lesson Comes to Agent Harnesses](https://huggingface.co/papers/2612.02442) | 2026-12-01 | 135 |
| 2612.02428 | [Video Models as Generative Renderers: Foundations, Interfaces, Systems, and Beyond](https://huggingface.co/papers/2612.02428) | 2026-12-01 | 116 |
| 2611.41434 | [AgentDoG2: An Efficient Alignment Framework for Emergent Risk in Long-Horizon Agent Tasks](https://huggingface.co/papers/2611.41434) | 2026-11-30 | 101 |
| 2611.41901 | [EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training](https://huggingface.co/papers/2611.41901) | 2026-11-30 | 85 |
| 2612.02431 | [EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback](https://huggingface.co/papers/2612.02431) | 2026-12-01 | 62 |
| 2612.02084 | [Sage-Interaction, an Omni Interaction Model with Agentic Task Delegation](https://huggingface.co/papers/2612.02084) | 2026-12-01 | 56 |
| 2611.41909 | [Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation](https://huggingface.co/papers/2611.41909) | 2026-11-30 | 55 |
| 2612.02356 | [Sage-Med-Harness: Scaling Medical Agents with a Co-Evolving Component Ecosystem](https://huggingface.co/papers/2612.02356) | 2026-12-01 | 49 |
| 2611.38151 | [VideoRSI: Verifiable Self-Improvement for Code-to-Video Generation](https://huggingface.co/papers/2611.38151) | 2026-11-27 | 48 |
| 2611.40933 | [LiveCue: Your VLM Is Secretly a Proactive Streaming Assistant](https://huggingface.co/papers/2611.40933) | 2026-11-30 | 43 |
| 2612.02452 | [CohereWorld: Reinforcing Spatial and Long-Horizon Consistency in Interactive World Models](https://huggingface.co/papers/2612.02452) | 2026-12-01 | 34 |
| 2611.39353 | [LIFE-VLR: Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning](https://huggingface.co/papers/2611.39353) | 2026-11-29 | 33 |
| 2611.37952 | [Native Position Reindexing for Sparse Attention](https://huggingface.co/papers/2611.37952) | 2026-11-27 | 28 |
| 2612.02077 | [LeanWAM: Lean Imagination for Efficient World Action Model Training](https://huggingface.co/papers/2612.02077) | 2026-12-01 | 27 |
| 2611.39519 | [Omni-modal Compression can be Surprisingly Simple](https://huggingface.co/papers/2611.39519) | 2026-11-29 | 24 |
| 2611.35688 | [MemJev: Training Jev for Hierarchical Action Policy with Recurrent Visual Memory](https://huggingface.co/papers/2611.35688) | 2026-11-26 | 23 |
| 2612.02403 | [DominoPlanner: Making Physical Dynamics Programmable in Video Generation](https://huggingface.co/papers/2612.02403) | 2026-12-01 | 22 |
| 2611.39488 | [DOMINO: A Cause-and-Effect-Aware Graph-based Agent and Real-World Benchmark for Physically Plausible Multi-Turn Image Editing](https://huggingface.co/papers/2611.39488) | 2026-11-29 | 20 |
| 2612.00577 | [Zero-Data On-Policy Self-Evolution of Large Language Models](https://huggingface.co/papers/2612.00577) | 2026-11-30 | 18 |
| 2611.41907 | [DiffRAC: Repetitive Action Counting with Video Diffusion Motion Priors](https://huggingface.co/papers/2611.41907) | 2026-11-30 | 17 |
| 2611.41446 | [ReSQue: Representative Surrogate Query for Streaming Video KV Cache Compression](https://huggingface.co/papers/2611.41446) | 2026-11-30 | 16 |
| 2612.00862 | [LegoReview: Scaling Code Review Data with Verification from Pull Request Histories](https://huggingface.co/papers/2612.00862) | 2026-12-01 | 16 |
| 2611.40610 | [VaRL: Value-assisted Reinforcement Learning for Diffusion Post-Training](https://huggingface.co/papers/2611.40610) | 2026-11-30 | 15 |
| 2612.01153 | [Visual In-Context Reinforcement Learning with General-Purpose Pretrained Regressors](https://huggingface.co/papers/2612.01153) | 2026-12-01 | 15 |
| 2611.40962 | [InsightPro: Condensed Domain Knowledge as a First Step toward Autonomous Research](https://huggingface.co/papers/2611.40962) | 2026-11-30 | 14 |
| 2612.02380 | [Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes](https://huggingface.co/papers/2612.02380) | 2026-12-01 | 0 |
| 2612.01681 | [Self-Context: Graph-Based Context Self-Management for Long-Horizon Agents](https://huggingface.co/papers/2612.01681) | 2026-12-01 | 8 |
| 2612.00565 | [Policy-Constrained Causal Repair for Tool-Using Agents](https://huggingface.co/papers/2612.00565) | 2026-11-30 | 5 |
| 2612.01881 | [EnterpriseSim: A Transactional Gym and Benchmark for AI Agent Reliability](https://huggingface.co/papers/2612.01881) | 2026-12-01 | 2 |
| 2612.00485 | [Context Clash: Prevalence and Limits of Lightweight Detectors for Cross-Tool Coding-Agent Instruction Conflicts](https://huggingface.co/papers/2612.00485) | 2026-11-30 | 1 |
| 2612.01514 | [Mighty Models, Terrible Teammates](https://huggingface.co/papers/2612.01514) | 2026-12-01 | 0 |
| 2611.35529 | [Endogenous Forgetting in RL Post-Training](https://huggingface.co/papers/2611.35529) | 2026-11-26 | 7 |
| 2611.41420 | [SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation](https://huggingface.co/papers/2611.41420) | 2026-11-30 | 5 |
| 2611.40161 | [RevGuard: Transactional, Version-Bound Contracts for LLM Document Editing](https://huggingface.co/papers/2611.40161) | 2026-11-29 | 2 |
| 2612.01122 | [HandsOffBench: Can Agents Autonomously Complete Everyday Projects from Start to Finish?](https://huggingface.co/papers/2612.01122) | 2026-12-01 | 1 |
| 2612.00917 | [Can VLMs Reason When to Stop for Human Safety?](https://huggingface.co/papers/2612.00917) | 2026-12-01 | 4 |
| 2612.01356 | [VeriScope: Measuring Verification-Ready Verilog Artifacts](https://huggingface.co/papers/2612.01356) | 2026-12-01 | 0 |
| 2611.36705 | [Diffusion Large Language Models as Judges: Accuracy, Latency and Biases](https://huggingface.co/papers/2611.36705) | 2026-11-26 | 1 |
| 2611.39674 | [One Offset, Many Models: A Weight-Space Audit of Decision Models](https://huggingface.co/papers/2611.39674) | 2026-11-29 | 2 |