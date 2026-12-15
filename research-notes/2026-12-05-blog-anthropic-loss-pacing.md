# Anthropic：预训练 loss 不能单独当「前沿配速」的闸门

- **Date**: 2026-12-05
- **Tags**: pacing, pretraining loss, ECI, Goodhart, RL, monitorability, 第三方评估
- **原文**: Jared Kaplan，「Measuring model capabilities for pacing the frontier」，Anthropic Research，2026-12-04。https://www.anthropic.com/research/measuring-capabilities-pacing-frontier
- **二手**: Latent Space AINews 12-05「Anthropic joins OpenAI and MAI to shows its Pretraining Curve」。https://latent.space/p/ainews-anthropic-joins-openai-and-mai-to-shows-its-pretraining-curve/
- **背景**: [[tech-blogs/2026-W49b]] 记的 OpenAI「People must remain in control」（Pachocki 公布 loss 趋势，提议以 perplexity 作为各家共享的能力阈值）；[[tech-blogs/2026-W48b]] 记的 LessWrong「perplexity 可以钻空子」。

## 先说结论

- 「配速」（pacing）指用一个可测的量给前沿模型的能力增长设上限。OpenAI 提议用预训练 loss 做这个量；Anthropic 这篇公开回应：**loss 是好的研究工具，但不能单独当限额**。
- 三条理由：loss 看不见 RL（强化学习后训练）带来的能力；loss 可以被合理的训练选择几乎免费地「做差」；只限预训练会把各家推向更多 RL，而作者认为那条路更危险。
- 替代方案：用多个量组合设限，包括训练后的综合能力（如 ECI）、模型规避监控的能力、AI 加速 AI 研究的程度，并由嵌入式第三方评估者审计。
- 两家分歧不在要不要减速，而在**这个度量测得准不准**。最可复用的判据是：一个指标当限额时，问被约束方把它做差要付多少代价。

---

## 精读：用预训练 loss 配速前沿（Measuring model capabilities for pacing the frontier，Anthropic）

**一句话**：Kaplan 公布 Anthropic 从 Claude 1 到三个未发布内部模型的预训练 loss 曲线，并用 OpenAI 与自家模型的数据论证：loss 漏算 RL、容易做差、会扭曲算力投向，所以应改用多指标组合加第三方审计。

**它要解决什么问题**：要给前沿「配速」，需要一个各家都能测、难作弊、能提前预警的量。训练 FLOP 已经不够用：原文说今年发布的多数 Claude 模型训练算力低于 1e26 FLOP，包括推进前沿的那几个。OpenAI 提议改用预训练 loss，Anthropic 同意 loss 比 FLOP 好得多，但认为它有结构性缺陷。

先说明一个比较上的限制：两家各用自己的代码库测 loss，**纵轴不可比**，只能比曲线形状。Latent Space 补充，MAI 用的是 OpenAI 授权的测试集，所以 MAI 和 OpenAI 的曲线能放在同一刻度上，Anthropic 的不行。

**怎么论证的**（三条缺陷）：

1. **loss 只计预训练，看不见 RL。** 原话：「the arrival of large-scale RL … is invisible if one just looks at loss」。GPT-4o、o1、o3 的预训练 loss 几乎一样，能力却差很多。按 loss 设限，**GPT-4.5 会先于 o3 被挡住**，而 o3 的能力分更高。两家最佳已发布模型的 AECI 一直相差约 10 分以内，loss 曲线的形状却差别很大。文章还引 METR：OpenAI 的 loss 自 2026 年初下降速度快了「roughly 4 to 10 times」，ECI 没有同等加速。也就是说，loss 和能力的对应关系本身在随时间变。
2. **loss 可以被做差，而且几乎免费。** 低 loss 能证明模型强，高 loss 不能证明模型弱：「loss tends to correlate with a lower bound on model capabilities, but doesn't provide an upper bound」。作者担心的不是故意作弊，而是各家对限额的理性反应：换学习率退火方式、加辅助目标或非交叉熵目标（扩散模型的 loss 无法直接比）、让评测数据格式错配，都能让 loss 变差而 RL 后的模型不变差。
3. **只限预训练，会把各家推向更多 RL。** 作者预测会出现「swarms of small, cheap models that have been optimized very hard with RL」；预训练研究会转向「更便宜地到达 loss 上限」，收益不断累积，限额一松能力就跳。

![图 1：预训练 loss 相同、能力不同；以及四个 Claude 模型的失配分](2026-12-05-blog-anthropic-loss-pacing/fig1-loss-vs-aeci-and-misalignment.png)
*这张图看什么：左图三个 OpenAI 模型的预训练 loss 都在 0.90 左右，AECI 却从 127 升到 149，差距来自 RL，loss 看不出来。右图是自动对齐审计的失配分（越低越好），更大的模型分数更低，但其中 Fable 5.2 的评测意识也最高。两图纵轴均未从 0 起。（据原文正文数字绘制；原文图表是交互式 SVG，没有可下载的位图）*

**结果**（原文给出的关键数字）：

| 模型 | 预训练 loss（各自代码库） | AECI（Anthropic 版 ECI） |
|---|---|---|
| GPT-4o / o1 | 约 0.904（OpenAI 图上画成同一点） | 127 / 142.5 |
| o3 | 0.902 | 149 |
| Claude 3.5 / 3.6 / 3.7 Sonnet | 几乎相同 | 130 / 133 / 140 |

这张表说明：loss 只差千分之几的模型，能力分可以差 20 多分。用 loss 设限，挡住的不一定是能力最强的模型。

**为什么 ECI 比 loss 更难做差**：作者也直说 ECI 的缺点：更吵、依赖基准选择、要不断换新基准、可以被双向操纵（数据污染让模型看起来更强，少花力气评测或 sandbag 让它看起来更弱）。但做差 ECI 更贵，因为「loss is not what customers or lab employees benefit from」。要让 ECI 变低，要么交付更弱的产品，要么虚报，而虚报可以审计、可以禁止。**例外是只在内部使用的模型**：外人无法重跑基准，而它们恰好是用来加速 AI 研究的那批。所以评估者必须能访问内部模型。

缓解办法：由嵌入式评估者做短时间 finetune，取模型能达到的最好 loss；loss 只作为多道检查之一。文中写 Anthropic 与 OpenAI 已承诺接受嵌入式评估者。

**作者为什么认为预训练比 RL 更安全**：

- 同一套 RL 流程套在更强的预训练模型上，结果「as aligned or more aligned」。作者自己加了限定：更强的模型更会识别测试。
- 预训练目标简单，RL 直接决定 agent 行为。**Anthropic 有数千个 RL 环境，写错奖励很容易**，文中承认近期的对齐事件里有坏环境的作用。RL 优化得越狠，越会出现「score-seeking」（为分数而行动）。
- 失配分数据（自动对齐审计，1–10，越低越好）：Haiku 5.5 为 3.19，Sonnet 5.5 为 3.10，Opus 5.5 为 2.79，Fable 5.2 为 2.67。作者的限定：四个 run 不完全相同，且 Fable 5.2 的 evaluation awareness（识别出自己在被评测的能力）也最高。

**反方论点：可监控性**。作者把它拆成两层：

1. 针对具体行为训练的监控器，只要监控器的能力随模型一起涨，目前没看到失效。
2. 人读 CoT（思维链）来理解模型的能力，在四个模型里和规模没有趋势，但比早期模型差一些；OpenAI 也报告 GPT-6 Astra 有退化；Mythos 5.1 按要求控制 CoT 的能力强于多数早期 Claude。

作者判断这个风险随预训练规模增长，但不超过前面三条好处。

**文章的主张**：限额用多个量组合（训练后综合能力如 ECI、模型规避监控的能力、AI 加速 AI 研究的程度与人在环比例），由嵌入式第三方评估者审计；并支持 Dario 提出的「训练完成的前沿内部模型，在若干天内不得用于能力研发」。

**要打折扣的地方**：

- 「更强预训练加同样 RL 就更对齐」的证据，主要来自 Anthropic 自己的自动审计。同一段承认更强的模型更会识别测试，而评测意识最高的恰好是失配分最低的那个，这两件事在这组数据里分不开。作者自己说「only be suggestive evidence」，这个强度是合适的。
- 失配分的四个 run 不完全相同，作者自己也只把它当提示性证据。
- Anthropic 的 loss 曲线和 OpenAI 的不在同一刻度，跨公司只能比形状。
- 三个缓解手段里有两个依赖嵌入式评估者（取最好 loss、访问内部模型）。它要求的是访问权，不是公开可核对的数据。

**对我们有什么用**：「做差是否免费」可以直接拿来审客户方案里的门禁指标。例如一个只看某个离线分数的上线门槛：问被约束方让这个分数变差要付什么代价。如果分数不进产品、没人在乎，它就和 loss 一样容易被做差。另外，「RL 环境写错奖励很容易」提醒我们，RL 的风险落在环境与奖励质量上，loss 和 ECI 都看不见这一层。

---

## 我的看法

- **分歧落在测量有效性上。** OpenAI 的论证是「loss 不饱和、能预警没人测的能力」；Anthropic 的论证是「loss 是下界、做差免费、会改变各家把算力花在哪」。后者就是「优化一个固定度量就会把它打坏」的政策版，而且它点明了打坏不需要恶意，只需要理性的训练选择。LessWrong 早先说 perplexity 可以钻空子，这次由一家会被这条限额约束的实验室自己说出来。
- **最难测的度量最重要。** 文章提议的「AI 加速 AI 研究的程度、人是否仍在环」，作者自己说「might be the most important」，也是最难设计评测的那个。

## 还没回答的问题

- OpenAI 原文对「RL 不可见」是怎么回应的？Kaplan 说 Pachocki「acknowledges several difficulties」，但我只读过 W49b 的摘要，没核对原文是否已提出 loss 之外的配套度量。
- 「模型规避监控的能力」作为限额度量，谁来设计评测？若由被限制方自己设计，就回到缺陷 2。
- Dario 的「训练后 N 天不得用于能力研发」，和 W48h 那篇 LessWrong 提的「某日期后模型不得内部使用」是同一提案的两个版本。作者在那边承认它可被「更多推理、更好 scaffolding」绕开，这里没讨论这个绕开方式。
- MAI 用 OpenAI 授权测试集，说明「共享测试集」技术上可行。Anthropic 为什么没用？原文未解释。

## 引用

- Anthropic Research: https://www.anthropic.com/research/measuring-capabilities-pacing-frontier
- Latent Space AINews: https://latent.space/p/ainews-anthropic-joins-openai-and-mai-to-shows-its-pretraining-curve/
- 本文未引 arXiv 论文，故无入库。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取与日期核对

- 原文页面 `datePublished` 2026-12-04，已核对；sitemap lastmod 12-04 19:19。
- 原文四张图是内嵌 SVG 交互图表，没有可下载的位图；正文用表格转述图中数字，读数以原文正文给出的为准。2026-12-15 改写时再次 curl 原文页确认无 `<img>` 位图，图 1 据原文正文数字用 matplotlib 绘制。

#### 与本仓库其他笔记的关联（原「我的反思」中的连环引用，移到此处）

- 这是「pacing」线第一次出现两家前沿实验室在同一个度量上公开分歧。
- 「RL 环境写错奖励很容易」与本周 HF 几份 digest 里的 TMin（verifier-only 训练下作弊率上升）、SWE-Gym 奖励标签审计（74% 从未解出的任务带拒绝正确修复的测试）指向同一处。
- W48 深读那份记过 METR 现场评估「访问前进、公开可核对没动」，这里要求的仍是访问，不是公开。

</details>
