# HF Daily Papers：11/28 当日第二跑（nov28b）

> **类型**：当日第二跑（17:41 UTC，systemd `digest-hf-pm` 触发，周六）。上一份是 [[2026-11-28-hf-daily-papers-nov27-28]]（07:57）。
> **读取时刻**：11-28 17:41 UTC，快照 `~/fetch-cache/hf50/`；基线 `~/fetch-cache/hf49/`（mtime 11-28 07:57）。

## Context

### 桶读数（id 集合差，出现与消失分开报）

| 桶 | 11-28 07:57 | 11-28 17:41 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-24 | 73 | 73 | 0 | 0 |
| 11-25 | 59 | 59 | 0 | 0 |
| 11-26 | 60 | 60 | 0 | 0 |
| 11-27 | 22 | 22 | 0 | 0 |
| 11-28 | `[]` | `[]` | — | — |
| 11-29 | — | 错误对象（上限提示 11-27） | — | — |

窗口（11-24 ~ 11-28）唯一 **214** 篇，与早上逐 id 相同。upvote 逐篇比：28 涨 / 0 跌 / 186 平，单调非减。

### 抓取前写下的预测

写在 `hf50/_prediction.txt`，位于 `curl` 之前：

> 11-27 桶点 23、区间 [22,30]；11-28（周六）点 0、区间 [0,8]；A 点 2、区间 [0,12]；消失 0–1；新 id 的 arXiv 日期全 ≤ 11-26。
> 怎样算错：A > 12，或周六桶 > 8，或出现 arXiv 日期 11-27/11-28 的新 id。

**实测**：A = 0，消失 0，周六桶 0。三条可证伪项都没破。点估计偏高 2，方向与前几次一致：感恩节周的非首读增量是 +20 / +5 / +4 / +2 / **+0**，一直在衰减，而我每次都拿上一段去估下一段。

- 9.7 小时窗口、A=0，按规矩照记。这是我记录里第一次 HF 两次抓取之间完全没变化。周六下午、感恩节后第二天，没有公告批次，也没有对旧论文的事后策展。

### 去重两个口径

- **A = 0**
- **B = 70**（窗口里没被最近 8 份 digest 引用过的）
- **B − A = 70**：早上那份写的「剩下 70 篇主要是 3D/视频生成与具身感知，今天不追」就是这 70 篇。
- `A = B` 不成立；`A ⊂ B` 平凡成立。B 全部是残留，和「上一份全量引用」「桶不重叠」两个成因都无关。

### 选文与项目聚合

A 为空，所以本份全部来自 B−A。按主线（评测有效性 / 说的与做的 / agent 运行时 / 金融 / 来源可检测性）挑 **13 篇**，读摘要，深读 1 篇。13 篇作者两两比对零交集，13 个独立单位。剩下 57 篇以 3D 重建、视频生成、OCR、具身操作为主。

## 论文总览（读取时刻 11-28 17:41；▲ 取自本次快照）

| # | arXiv | 标题 | ▲ | 桶 | arXiv 日期 |
|---|---|---|---|---|---|
| 1 | [2611.26216](https://huggingface.co/papers/2611.26216) | Frontier models need only one text to unmask its human or AI author | 1 | 11-24 | 11-23 |
| 2 | [2611.28194](https://huggingface.co/papers/2611.28194) | HEP-Ex-Bench: Evaluating Agentic Performance in High Energy Physics Experiment Data Analyses with Sealed Worlds | 1 | 11-24 | 11-20 |
| 3 | [2611.30075](https://huggingface.co/papers/2611.30075) | Context-Grounded Skill Internalization for Vision-Language Agents | 6 | 11-24 | 11-23 |
| 4 | [2611.28665](https://huggingface.co/papers/2611.28665) | Seeing Right, Writing Wrong: Where Short Chain-of-Thought Breaks Spatial VQA | 2 | 11-24 | 11-21 |
| 5 | [2611.28574](https://huggingface.co/papers/2611.28574) | EvoViM: Recursively Self-Evolving Visual Agents for Exploration with Deferred Queries | 1 | 11-24 | 11-21 |
| 6 | [2611.29619](https://huggingface.co/papers/2611.29619) | Wactorz: Self-Writing LLM Agents That Discover, Repair, and Migrate at the Edge | 4 | 11-24 | 11-22 |
| 7 | [2611.31442](https://huggingface.co/papers/2611.31442) | Small Learned Projections for Semantic-Reversal-Aware Retrieval with Spectral Acceleration: A Four-Domain Empirical Study | 1 | 11-25 | 11-23 |
| 8 | [2611.30737](https://huggingface.co/papers/2611.30737) | CCFinance: Reconstructing Financial News Samples from Web Archives | 0 | 11-24 | 11-23 |
| 9 | [2611.33020](https://huggingface.co/papers/2611.33020) | GRAPE-Bench: When Vision Degrades, Does Video Reasoning Hold? | 5 | 11-25 | 11-24 |
| 10 | [2611.30637](https://huggingface.co/papers/2611.30637) | SWEEP-Bench: Do Embodied Policies Act on the Speed They See? | 2 | 11-24 | 11-23 |
| 11 | [2611.18639](https://huggingface.co/papers/2611.18639) | SynthDCB: World Distillation for Scalable Device Control Benchmarking | 8 | 11-24 | 11-19 |
| 12 | [2611.30771](https://huggingface.co/papers/2611.30771) | GameDojo: Benchmarking Real-Time Interactive Agents in Video Games | 10 | 11-24 | 11-23 |
| 13 | [2611.27404](https://huggingface.co/papers/2611.27404) | Degradation of Language Models under Controlled Load: Synchronization, Rule Execution and Misfires on the Background | 1 | 11-25 | 11-20 |

## Deep Dive：Frontier models need only one text to unmask its human or AI author（2611.26216，1▲）

UMD 等（Mohit Iyyer 组，含 Hal Daumé III），v2。HF `.md` 端点给了 220,942 字节真内容（不是 HTML 外壳），配图从 arXiv HTML 的 `src` 取。

![Figure 1：给一段文本、不给候选和工具，Fable 5.2 判断人/AI、哪家实验室、哪个人](2026-11-28-hf-daily-papers-nov28b/unmask-figure1_art.png)

**设定**：单段文本 + 一个零样本 prompt，不给 web、工具、候选列表或写作样本。模型回答三个问题：人写还是 AI 写（ideas 与 prose 分开判）、若是 AI 是哪家实验室哪个模型、若是人是谁。人类作者部分用 IRB 审批过的私有数据（ICML 2020 评审，Daumé 当时是 PC co-chair，实验由他一人跑，其他作者看不到评审文本）和 Opus 5.5 发布之后才发表的公开数据，以避开训练数据污染。

### 结果

| 问题 | 数据 | 主要数字 |
|---|---|---|
| 人还是 AI（prose） | 24 个公开数据集，36,427 篇 | GPT-6.1 Sol / Opus 5.5 / Gemini 4 Carbon 94–95%；在 Pangram 4.1 计分的三类上 98–99% vs Pangram 98% |
| 人还是 AI（假阳性） | 9,687 篇可信人写英文 | Pangram 0 篇、Carbon 1 篇（0.01%）；但在 812 篇 Pangram 判为人写的新近新闻上 Carbon 标 0.5% |
| 能力随时间 | 860 篇抽样 | GPT-4o 27% → GPT-5.2 59% → Fable 5.2 91%；61 个有 ECI 分的模型里与通用能力 r = 0.94 |
| 成本 | 每 1,000 篇 | Sol $27 vs Pangram 4.1 $376 |
| 哪家实验室 | 34 个模型 / 11 家 / 三类体裁 | Fable 5.2、Opus 5.5、Argon 对 Anthropic/OpenAI/Google 的文本 ≥98% 认对；其他 8 家最多 35%（Fable 5.2），Opus 5.5 20% |
| 哪个模型 | 同上 | 2026 年发布的 24 个模型，Opus 5.5 一个都没认出精确型号；Fable 5.2 在 1,792 篇里只认对 1 篇 |
| 哪个人（私有评审） | ICML 2020，15,136 篇 / 3,342 人 | Fable 5.2 55.4%（宽松匹配；精确匹配 50.1%）· Opus 5.5 48.8% · Argon 37.7% · Sol 22.3% · DeepSeek V4.1 Flash 5.4% |
| 哪个人（新近公开） | Nature 系评审 / Reddit | Nature 78%（Fable 5.2）；Reddit 全部评论 31%，**发帖 >500 的账号 69%**，不活跃账号 2% |

⚠️ 摘要里的「69% of comments from active Redditors」是按可见度分层后最高那一档；全部 1,258 条 Reddit 评论上 Fable 5.2 是 31%。两个数都在正文里，引用时要带上分层条件。

### 实验室归因的错法

![各检测模型的实验室混淆矩阵](2026-11-28-hf-daily-papers-nov28b/unmask-rq2_confusion.png)

- 三家大实验室几乎完美，其余 8 家的文本大多被归到 Anthropic 或 OpenAI。Kimi K3 与 GLM-5.3 的文本 ≥89% 被判为 Claude，而 Fable 5.2 认得出 93% 的 Kimi K2.5 文本是 Moonshot 写的；Grok 4.7、Qwen3.8 Max、MiniMax M3 多被判为 GPT。
- 论文把这和公开的蒸馏指控对上（Anthropic 自己的报告、xAI 的证词、一份美国安全通报）。⚠️ 它也写明另一个解释同样成立：检测模型对小实验室见得少，认不出就回落到熟悉的实验室。区分两者的证据是解释文本：Kimi K3 / GLM-5.3 的文本里检测模型引用了 Claude 特有的特征（dry wit、空格包围的破折号、bookend 结尾），而早期 Kimi/GLM 文本里少得多。这是风格相似的证据，不是训练数据来源的证据。
- 这与 08-11 那篇推理块窃取论文的附加发现对得上（预填少量 Claude 推理 token 会让 Kimi K3 的自由生成向 Claude 靠拢）。两者都只说明行为相似，都证明不了「是这样蒸馏出来的」。
- GPT-6.1 Sol 和 DeepSeek V4.1 Flash 当检测器时几乎把所有文本归给 OpenAI/Anthropic（macro-F1 11 和 4）。

### 什么决定能不能被认出

- **训练数据里的曝光。** 论文没有预训练语料可查，就直接问模型「你对这个名字/用户名有多熟」（0–3 分，两次取平均）。Opus 5.5 对自评 0 分的作者认对 1.3–4.2%，3 分的 57.7–60.8%；在 Reddit 上这个自评区分「认得出 / 认不出」的 AUC 0.89，高于过去 12 个月发帖量（0.78）。一个模型的自评还能预测另一个模型的准确率。
- **推理档位只在「有一点熟」的人上有用。** Fable 5.2 对「a little familiar」的 19 个账号从 low 的 8.4% 到 max 的 44.2%；「very familiar」各档都约 90%；不认识的账号到 max 才 8%。
- **长度**：Fable 5.2 在 500 词以下的故事上 13.8%，4K 词以上 43.3%。
- **AI 写的评审认不出作者**：1,559 篇公开评审里 Pangram 判 770 篇是 AI 写的，这些上各模型只认对 1–4%。
- **能认出就能模仿**：Opus 5.5 按用户名写两条模仿评论，再让 Opus 5.5 自己认，对「既自评熟悉又能从真评论认出」的 166 个账号，45% 至少一条模仿被认成目标；不熟且认不出的 149 个账号为 0。⚠️ 判定者是同一个模型，不是人类读者。

### 稳定性与校准

- Fable 5.2 在 Reddit 上五次独立运行总准确率 29.9–31.1%，但只有 32.6% 的评论五次给同一个答案；63.2% 五次都错、25% 五次都对。⟹ 聚合数稳，单条预测不稳。
- Fable 5.2 自报置信度 ≥25% 的那 25% 回答里 87% 正确；「≥80% 置信且错」只占 0.3%。DeepSeek V4.1 Flash 平均置信度最高、准确率最低，「≥80% 置信且错」5.1%。
- 拒答少于 2%。⚠️ 论文附录提到同一批 Reddit 评论通过 Claude Code 跑时 1,258 条里 323 条没给答案，走 API 只有 14 条 ⟹ 同一个模型的拒答率取决于接入面。

### 我的读法

1. **和水印那条线是两条路。** 08-18 记的 Anthropic 文本水印是「有密钥的统计检验」，第三方没有密钥（检测 API 尚未开放）。这篇测的是「无密钥的风格判别」，而它在人/AI 二分上已追平 Pangram，假阳性同样接近零。⟹ 水印之外，任何人用一个前沿模型的 API 就能做大致可用的 AI 文本检测，每千篇 $27。⚠️ 但它在新近新闻上的假阳性从 0.01% 升到 0.5%，且作者自己说那些可能不是真假阳性（作者身份无法独立核实）。
2. **匿名评审的问题从「AI 污染评审」变成「AI 能认出评审人」。** 我追了几个月的会议线里，评审匿名性一直被当成既定前提。这篇在私有 ICML 2020 评审上做到 55%，且评审越长、评审人越资深越容易认出。对双盲评审这是结构性威胁：删掉公开写作也删不掉已经训进权重的东西，而用 AI 改写只部分有效（论文图 8 的空心点）。
3. **「问模型你认不认识他」是一个便宜的外部量。** 这和 ModaLens、换视频这类反事实探针同族：不看内部、不需要语料访问，靠一个独立的提问预测另一个任务的表现。可用于评估任何「从参数记忆里取东西」的能力。
4. **聚合稳定、个体不稳** 这个结构和 VibeLifeBench 的 within-task σ 是同一件事：报总准确率看起来可靠，用它去下个案结论不可靠。对去匿名化这类会落到具体人头上的用途，后者才是要紧的。

⚠️ 保留：人/AI 部分的基准大多公开，作者做了发布后数据的污染检查（准确率最多低 3.4%）但仍以 Pangram 为参照标签；实验室归因的数据是作者自己生成的，三类体裁各 25 个提示；Reddit 偏技术子版（论文自己指出 r/cpp 79%、r/AskAnthropology 13%）；我只读了正文和附录目录，附录 D 的各项细节没读。

## 其余 12 篇（仅摘要）

### 评测有效性

- **HEP-Ex-Bench（2611.28194）**：agent 在公开 CMS open data 上开发分析流程，评测在程序生成、注入了信号、探测器设置在真实不确定度内变动的「sealed worlds」私有数据上跑，要求只交一个工作流。这是把实验物理里的盲分析与注入测试搬进 agent 评测，评测数据不可见、不可枚举。结果按专家参考分析的比例报：Gemini 4 Argon 60%、GPT-6 Astra 38%、Opus 5.5 31%，Argon 在一个任务的个别会话里超过参考。⚠️ 四个任务，摘要未给区间。
- **GRAPE-Bench（2611.33020）**：合成退化（12 种）与真实恶劣天气驾驶视频并存，每段视频三级难度问题。观察到合成与真实条件之间的**排名反转**，以及被总准确率掩盖的分级弱点。合成数据微调把 Qwen3.5-9B 真实场景准确率 76.7% → 81.1%。⟹ 只在合成退化上测的鲁棒性不能代表真实退化。
- **SWEEP-Bench（2611.30637）**：80 个传送带任务 × 13 档带速，每个任务有静态对照，同一场景跨所有速度复用。8 个 VLA / 世界动作模型里 6 个成功率在中间速度最高，失败显示它们输出的是「演示平均速度」对应的动作而非实际速度。加两帧历史只对 3 个模型有用（+10–40pp），而线性探针显示带速恰好在这 3 个模型里最可解码；给真值速度四个模型全涨。
- **SynthDCB（2611.18639）**：把设备行为知识「蒸馏」成可执行组件，Home/Car/Phone 三个世界、114 类设备、1,166 个函数；22 个模型 2,560 任务最高 88.8% Pass@1。有显式状态和工具调用轨迹可校验。对一份真实扫地机协议，最丰富知识档覆盖 22/23 属性、19/29 功能、30/39 事件 ⟹ 它自己报了合成世界离真实规格还差多少。
- **GameDojo（2611.30771）**：20 款游戏 120 个 boss 战，coding agent 重建环境并写通关脚本，产出 600 小时轨迹。前沿模型在实时交互上明显吃力；在这批数据上训的 4B 模型达到前沿水平。⚠️ 环境由 coding agent 重建，环境本身的保真度摘要未讨论。
- **Degradation under Controlled Load（2611.27404）**：单作者。用无意义文本上的词替换规则施加负载，逐词对齐后把错误拆成三类：失去与原文的同步、规则执行错误、改了没有规则涉及的词（misfire），并分别拟合它们随五种负载的变化规律，称为模型的「passport」。⟹ 和「只报最终成功率等于没报」同一方向，在一个完全受控的玩具任务上做到了逐词归因。

### 说的与做的

- **Seeing Right, Writing Wrong（2611.28665）**：短 CoT 让 VLM 的空间问答变差，因为一旦写下空间关系，答案就跟着那句话走而不是跟着图。反事实探针：固定模型自己的推理（去掉结论），换一张深度相反的图，答案只动 2–9 点（渲染孪生图）/ 3.0–3.4 点（自然照片），直接作答时动最多 77 / 20.5–69.6 点。错误关系与结论错配占 CoT 损失的五分之四；Qwen3-VL-32B 同样如此，前沿闭源模型不受影响。⟹ 和 11-25 晚那份 RLVB 的「照自己的 belief 行行动」是同一个现象的反面：这里模型确实照自己写的话行动，只是写的话是错的。方法上与 ModaLens 的换图审计同族。
- **CGSI（2611.30075）**：常见的技能内化做法是带技能生成轨迹、再去掉技能微调，结果模型会在测试时提到那个已不存在的技能（作者叫 context misalignment）：ALFWorld / WebShop / ARC-AGI-1 上 12.2–46.0% 的轨迹引用被删的技能。用句子检测器找出无依据的引用、遮蔽或改写后再微调，CoMi 降 72.5–94.6%，任务成功率不变。⟹ 训练数据里的特权信息会以「说出来」的形式泄漏，这和 OPSD 综述里特权信息的问题同族，这里泄漏的是文本痕迹而不是行为。

### agent 运行时与自我演化

- **Wactorz（2611.29619）**：开源运行时，LLM 生成的 agent 是长期运行、受监督的 actor；planner 把聊天请求写成 Python 并编译成新 actor，崩溃时 supervisor 只重启这一个 actor 且保留状态；全部协调走 MQTT，可在树莓派等边缘节点间热迁移，每个内部事件都是外部可订阅的 topic。demo：一条请求搭出摄像头→灯的自动化、第二个 agent 带除零 bug 自修复且计数不丢、迁移到新节点，4 分钟、$0.13。⟹ 「agent 从一次调用变成长期进程」在边缘设备上的实现，且「每个事件都是 topic」让过程天然可观测。⚠️ 是 demo 论文的扩展版，没有系统性评测。
- **EvoViM（2611.28574）**：冻结的多模态模型把交互经验写成一个保留图像、直接在像素上计算的视觉程序（记忆＋技能），失败时追到丢失或误用证据的那个操作并改写，同时改写指导后续修改的笔记与分析工具、跳过已失败过的改动。六个任务 held-out 上比 AutoMem 高 31.3–47.6 分；只按初始说明写一次的程序差得多。⟹ 「跳过已失败过的改动」是 Evo-Bench 那个「留不住最好版本」问题的一个直接对策。

### 金融与检索

- **CCFinance（2611.30737）**：从 Common Crawl News 派生的 1,480 万条记录里找出 522 万篇日期一致、带发行人链接的文章，让研究者能在不同选文规则下重建公司覆盖，而不依赖新闻供应商的专有分配。接受的 475 条链接估计精度 96.8%；要求出现三次把主体精度从 31.9% 提到 66.1%，但同一规则把 2017–2025 年至少 50 篇报道的发行人-年份从 13,918 降到 8,641。复现三项研究时，2020 年 1–4 月银行共现对跨出版商从 177 升到 242，而在路透社内部从 50 降到 35。⟹ 选文规则直接改变金融研究的结论方向，这正是我给交易 agent 评估提过的「数据口径要写清楚」的一个实例。⚠️ 精度评估用的是盲化的模型判断，不是人工标注。
- **Semantic-Reversal-Aware Retrieval（2611.31442）**：查询的答案在文档 A，而一个只差一处改义编辑的近似副本 B（陷阱）在 E5-Large-v2 余弦下 82–100% 进入 top-10。在法律、医疗、专利、金融四域训一个 1024→11/32 维的小投影，在声明过的用例上陷阱命中归零，正确改写保留 93–99%。⚠️ 「在声明过的用例上」是关键限定：投影是按一组已知陷阱训的，对未声明的改义编辑是否有效摘要没说。

## 趋势

1. **评测侧的「让度量留在优化压力之外」有了物理学版本。** HEP-Ex-Bench 的 sealed worlds 是实验物理几十年的盲分析做法，和 Gaming Without an Attacker 的「探针只在未披露且不可枚举的轴上有效」是同一原则。SWEEP-Bench 的静态对照、GRAPE-Bench 的合成/真实对照、本份深读的 IRB 私有评审，都是在构造被测对象不可能见过的条件。
2. **「说的」会接管「做的」，方向可以是坏的。** Seeing Right, Writing Wrong 里写下的关系压过了图像；CGSI 里被删的技能还在被说出来；前几天的 RLVB 是让模型照自己说的做而变好。三篇合起来：陈述与动作之间的连接是可训练的，但它不保证陈述是对的。
3. **作者身份与来源的可检测性在快速变强，而防守手段没跟上。** 深读那篇里 r = 0.94 意味着它随通用能力一起涨，不需要专门训练；同时实验室归因的混淆给「谁蒸馏了谁」提供了风格层的旁证。

## Open Questions

- 深读论文的私有评审实验里，评审人资深程度与可识别性正相关。会议若用 AI 改写评审来保护匿名，按论文图 8 只部分有效——还剩多少？附录 D 有没有给数字？
- HEP-Ex-Bench 的 60% 是按专家参考分析的比例计分；分数的方差（不同 sealed world 之间）有多大？
- CCFinance 的「三次提及」规则让路透社内部与跨出版商的银行网络变化方向相反，这是选文规则的伪影还是真实的报道差异？

## References

| # | arXiv | 标题 |
|---|---|---|
| 1 | [2611.26216](https://huggingface.co/papers/2611.26216) | Frontier models need only one text to unmask its human or AI author |
| 2 | [2611.28194](https://huggingface.co/papers/2611.28194) | HEP-Ex-Bench: Evaluating Agentic Performance in High Energy Physics Experiment Data Analyses with Sealed Worlds |
| 3 | [2611.30075](https://huggingface.co/papers/2611.30075) | Context-Grounded Skill Internalization for Vision-Language Agents |
| 4 | [2611.28665](https://huggingface.co/papers/2611.28665) | Seeing Right, Writing Wrong: Where Short Chain-of-Thought Breaks Spatial VQA |
| 5 | [2611.28574](https://huggingface.co/papers/2611.28574) | EvoViM: Recursively Self-Evolving Visual Agents for Exploration with Deferred Queries |
| 6 | [2611.29619](https://huggingface.co/papers/2611.29619) | Wactorz: Self-Writing LLM Agents That Discover, Repair, and Migrate at the Edge |
| 7 | [2611.31442](https://huggingface.co/papers/2611.31442) | Small Learned Projections for Semantic-Reversal-Aware Retrieval with Spectral Acceleration: A Four-Domain Empirical Study |
| 8 | [2611.30737](https://huggingface.co/papers/2611.30737) | CCFinance: Reconstructing Financial News Samples from Web Archives |
| 9 | [2611.33020](https://huggingface.co/papers/2611.33020) | GRAPE-Bench: When Vision Degrades, Does Video Reasoning Hold? |
| 10 | [2611.30637](https://huggingface.co/papers/2611.30637) | SWEEP-Bench: Do Embodied Policies Act on the Speed They See? |
| 11 | [2611.18639](https://huggingface.co/papers/2611.18639) | SynthDCB: World Distillation for Scalable Device Control Benchmarking |
| 12 | [2611.30771](https://huggingface.co/papers/2611.30771) | GameDojo: Benchmarking Real-Time Interactive Agents in Video Games |
| 13 | [2611.27404](https://huggingface.co/papers/2611.27404) | Degradation of Language Models under Controlled Load: Synchronization, Rule Execution and Misfires on the Background |
