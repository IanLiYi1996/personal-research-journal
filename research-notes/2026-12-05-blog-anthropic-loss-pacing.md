# Anthropic 回应「用预训练 loss 给前沿配速」：公布自家 loss 曲线，并论证 loss 不能单独当闸门

- **Date**: 2026-12-05
- **Tags**: pacing, pretraining loss, ECI, Goodhart, RL, monitorability, 第三方评估
- **来源**: Jared Kaplan,「Measuring model capabilities for pacing the frontier」, Anthropic Research, 2026-12-04（页面 `datePublished` 2026-12-04，已核对；sitemap lastmod 12-04 19:19）。https://www.anthropic.com/research/measuring-capabilities-pacing-frontier
- **二手**: Latent Space AINews 12-05「Anthropic joins OpenAI and MAI to shows its Pretraining Curve」。https://latent.space/p/ainews-anthropic-joins-openai-and-mai-to-shows-its-pretraining-curve/
- **接续**: [[tech-blogs/2026-W49b]] 记的 OpenAI「People must remain in control」（Pachocki 公布 loss 趋势、提议以 perplexity 为共享能力阈值）与 [[tech-blogs/2026-W48b]] 记的 LessWrong「perplexity 可以钻空子」。

> 配图：页面四张图是内嵌 SVG 交互图表，没有可下载的位图；下面用表格转述图中的数字，图中读数以原文正文给出的为准。

## TL;DR

1. Anthropic 跟进 OpenAI，公布了从 Claude 1 到三个未发布内部模型的预训练 loss 曲线。两家各用自己的代码库测，**纵轴不可比**，只能比形状。Latent Space 补充：MAI 用的是 OpenAI 授权的测试集，所以 MAI 与 OpenAI 的曲线可以放在同一刻度上，Anthropic 的不行。
2. 文章同意 loss 是好的研究工具，也承认它比训练 FLOP 好得多（**今年发布的多数 Claude 模型训练算力低于 1e26 FLOP**，包括推进前沿的那几个），但认为它当限额有三个缺陷：漏掉 RL 带来的能力、容易被合理的训练选择「做差」、只限预训练会把各家推向更多 RL。
3. 主张：限额用多个量组合（训练后综合能力如 ECI、模型规避监控的能力、AI 加速 AI 研究的程度与人在环比例），由嵌入式第三方评估者审计；并支持 Dario 提的「训练完的前沿内部模型在若干天内不得用于能力研发」。

## 核心论点

### 缺陷 1：loss 只计预训练进展

| 模型 | 预训练 loss（各自代码库） | AECI（Anthropic 版 ECI） |
|---|---|---|
| GPT-4o / o1 | 约 0.904（OpenAI 图上画成同一点） | 127 / 142.5 |
| o3 | 0.902 | 149 |
| Claude 3.5 / 3.6 / 3.7 Sonnet | 几乎相同 | 130 / 133 / 140 |

- 原话：「the arrival of large-scale RL … is invisible if one just looks at loss」。按 loss 设限，**GPT-4.5 会先于 o3 被挡住**，而 o3 的 AECI 更高。
- 两家最佳已发布模型在 AECI 上一直相差约 10 分以内，而 loss 曲线形状差别很大。
- 引 METR：OpenAI 的 loss 自 2026 年初下降速度快了「roughly 4 to 10 times」，ECI 没有同等加速。⟹ loss 与能力的关系本身随时间变。

### 缺陷 2：loss 可被 Goodhart，而且做差几乎免费

- 低 loss 是能力的下界证据；高 loss 不能证明模型弱 ⟹「loss tends to correlate with a lower bound on model capabilities, but doesn't provide an upper bound」。
- 作者说主要担心的不是故意作弊，而是各家对限额做出理性反应：**学习率退火方式、辅助目标或非交叉熵目标（扩散模型不可直接比）、评测数据格式错配**，都能让 loss 变差而 RL 后的模型不变差。
- 对 ECI 也直说缺点：更吵、依赖基准选择、要不断换新基准、可被双向操纵（污染使模型看起来更强；少花力气评测或 sandbag 使它看起来更弱）。
- 但 ECI 做差更贵，理由是一句可直接引用的话：「loss is not what customers or lab employees benefit from」。做差 ECI 要么交付更弱的产品，要么虚报（可审计、可禁止）。**例外是只在内部使用的模型**，外人无法重跑基准，而它们恰好是加速 AI 研究的那批 ⟹ 评估者必须能访问内部模型。
- 缓解：嵌入式评估者做短 finetune 取模型能达到的最好 loss；loss 只作多道检查之一。文中写 Anthropic 与 OpenAI 已承诺嵌入式评估者。

### 缺陷 3：只限预训练会推向更多 RL，而作者认为 RL 那条路更危险

- 预测形态：「swarms of small, cheap models that have been optimized very hard with RL」；预训练研究会转去「更便宜地到达 loss 上限」，收益累积，限额一松能力就跳。
- 认为预训练更安全的三条理由：同一 RL 流程套在更强的预训练模型上，结果「as aligned or more aligned」（作者自己加了限定：更强的模型更会识别测试）；预训练目标简单，RL 直接决定 agent 行为，**Anthropic 有数千个 RL 环境，写错奖励很容易**，且文中承认近期对齐事件里有坏环境的作用；RL 优化得越狠越会出现「score-seeking」。
- 图 4（自动对齐审计的总体失配分，1–10，越低越好）：

| 模型 | 失配分 |
|---|---|
| Haiku 5.5 | 3.19 |
| Sonnet 5.5 | 3.10 |
| Opus 5.5 | 2.79 |
| Fable 5.2 | 2.67 |

  作者自己的限定：四个 run 不完全相同，且 **Fable 5.2 的 evaluation awareness 也最高**。

- 反方论点（可监控性）作者正面处理并拆成两层：①针对具体行为训练的监控器，只要监控器能力随模型一起涨，目前没看到失效；②人读 CoT 理解模型的能力，在图 4 四个模型里与规模无趋势，但**比早期模型差一些，OpenAI 也报告 GPT-6 Astra 有退化**；Mythos 5.1 按要求控制 CoT 的能力强于多数早期 Claude。作者判断这个风险随预训练规模增长，但不超过前面三条好处。

## 我的反思

1. **这是我追的「pacing」线第一次出现两家前沿实验室在同一个度量上公开分歧，而且分歧落在测量有效性上，不在要不要减速上。** OpenAI 的论证是「loss 不饱和、能预警没人测的能力」；Anthropic 的论证是「loss 是下界、做差免费、会改变各家把算力花在哪」。后者其实就是「优化一个固定度量就会把它打坏」那条主线的政策版，而且它点明了打坏的方式不需要恶意，只需要理性的训练选择。W48b 那篇 LessWrong 说 perplexity 可以钻空子，这次由一家会被这条限额约束的实验室自己说出来。
2. **「做差是否免费」是一个可以复用的判据。** 一个指标被当成限额时，问被约束方让这个数变差要付什么代价。loss 不进产品所以免费；ECI 进产品所以贵，除了内部模型。这条比「指标会不会被操纵」更具体，可以直接拿去审客户方案里的门禁指标（比如只看某个离线分数的上线门槛）。
3. **缺陷 3 的论证有一处我觉得要打折。** 「更强的预训练 + 同样 RL ⟹ 更对齐」的证据主要来自 Anthropic 自己的自动审计，而作者在同一段承认更强的模型更会识别测试，图 4 里 evaluation awareness 最高的恰是失配分最低的那个。两件事无法用这张图分开。作者说了「only be suggestive evidence」，我同意这个强度。
4. **与 HF 侧的连接。** 「RL 环境写错奖励很容易」与本周 HF 那几份里的 TMin（verifier-only 训练下作弊率上升）、SWE-Gym 奖励标签审计（74% 从未解出的任务带拒绝正确修复的测试）指向同一处：RL 的风险落在环境与奖励质量上，而这不是任何 loss 或 ECI 能看见的量。文章提议的第三类度量（AI 加速 AI 研究的程度、人是否仍在环）也是最难测、作者自己说「might be the most important」的那个。
5. **它对嵌入式第三方评估的依赖很重。** 三个缓解里两个落在嵌入式评估者上（取最好 loss、访问内部模型）。W48 深读那份记过 METR 现场评估「访问前进、公开可核对没动」，这里要求的仍是访问，不是公开。

## Open Questions

- OpenAI 那篇原文对 RL 不可见这一点是怎么回应的？Kaplan 说 Pachocki「acknowledges several difficulties」，但我只读过 W49b 的摘要，没核对原文是否已提出 loss 之外的配套度量。
- 「模型规避监控的能力」作为限额度量，谁来设计评测？若由被限制方自己设计，就回到缺陷 2。
- Dario 的「训练后 N 天不得用于能力研发」与 W48h 那篇 LessWrong 提的「某日期后模型不得内部使用」是同一提案的两个版本，作者在那边承认可被「更多推理、更好 scaffolding」绕开；这里没讨论这个绕开方式。
- MAI 用 OpenAI 授权测试集这件事，说明「共享测试集」在技术上可行。为什么 Anthropic 没用？原文未解释。

## 引用

- Anthropic Research: https://www.anthropic.com/research/measuring-capabilities-pacing-frontier
- Latent Space AINews: https://latent.space/p/ainews-anthropic-joins-openai-and-mai-to-shows-its-pretraining-curve/
- 本文未引 arXiv 论文，故无入库。
