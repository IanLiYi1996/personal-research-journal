# Anthropic 的研发加速，AI 本身占多少？一篇重算说「不到一半」，另一半是研发算力

> **Date**: 2026-11-28
> **Tags**: #RSI #第三方评估 #归因 #算力 #披露
>
> **原文**：
> - Karthik Tadepalli，[R&D compute explains much of Anthropic's acceleration](https://www.lesswrong.com/posts/Foq3GrbvKoLGbfxdc/r-and-d-compute-explains-much-of-anthropic-s-acceleration)，LessWrong，2026-11-28
> - Sam Hogg，[Good domestic politics vs bad state realpolitik](https://www.lesswrong.com/posts/sQWvX3irLhuoSxpXu/good-domestic-politics-vs-bad-state-realpolitik)，LessWrong，2026-11-28
> - 两篇评论的对象：METR 11-05 发布的 Anthropic AI 研发加速评估（我的读书笔记见 [[research-notes/2026-11-25-blog-embedded-assessments]]）

## 要点

- **METR 说 Anthropic 过去一年的研发加速里约 80% 来自 AI 本身。** Tadepalli 认为这里漏算了一件事：AI 让研究员想法变多，公司自然会多买做实验用的算力。
- **把这部分算进去，AI 自身的份额降到 50% 以下**，基线估计约 44%，另外约 36% 归于多出来的研发算力。
- **关键区别**：METR 排除的是「训练算力扩张」，没有排除「研发（实验）算力扩张」。这两个词很容易被读成一回事。
- **含义**：如果加速离不开研发算力，那「智能爆炸」原则上可以被研发算力卡住，这支持给研发算力设上限。
- **第二篇**：英国议会委员会要求 Anthropic 在 12-04 前交出 METR 报告的未涂黑全本。作者认为这在国内政治上是好事，在国际现实政治上是坏事。

## 精读 1：AI 加速的一半功劳，其实属于研发算力（Tadepalli，LessWrong）

**一句话**：Tadepalli 用一个「人力 × 算力」的研发生产函数重算 METR 的归因，发现只要公司随 AI 提效同步加研发算力，AI 本身只能解释约 44% 的加速，而不是 80%。

**它要解决什么问题**：METR 的报告给了几个公开数字：Anthropic 整体研发加速约 1.9 倍，其中 1.61 倍归于 AI，折合约 80%。常见读法是「AI 单独就能让能力加速」。但现实里，如果研究员效率变高，公司会顺手多给实验算力。这部分加速该算 AI 的，还是算力的？两种读法对政策的含义完全不同。

**怎么做的**：

1. **用一个生产函数描述研发。** 沿用 Ryan Greenblatt 的设定：软件进展 ∝（人力）^0.55 ×（研发算力）^0.45。指数 0.55 和 0.45 可以理解为人力和算力各自的「贡献权重」。
2. **假设公司会最优地配算力。** 人力效率提高 K 倍时，如果算力的边际成本不变，最优研发算力也扩 K 倍（原文脚注 1）。于是总加速 K = K^0.55 × K^0.45：55% 归 AI 提效，45% 归研发算力，而且与 K 多大无关。
3. **代入 METR 的数字。** 算力同步扩张时，只需 AI 把人力效率提 2.9 倍，就能解释 1.61 倍加速。作者之前的 explainer 里算力不动，需要 7 倍提效。反过来，7 倍提效配 7 倍算力会得到 2.3 倍，比 METR 量到的整体 1.9 倍还高。
4. **用 Shapley 分解分账**（一种按「谁单独贡献多少」公平分配的方法）。2.9 倍提效单独给 1.31 倍，2.9 倍算力单独给 1.24 倍，比例约 55/45。套到 METR 的 80%：0.8 × 0.55 = 44% 归 AI 提效，0.8 × 0.45 = 36% 归研发算力。

![图 1：两种读法下的功劳分配，以及「边际成本」假设怎样改变结论](2026-11-28-blog-metr-acceleration-attribution/attribution.png)

*这张图看什么：左边是 METR 的读法（80% 全给 AI）与本文读法（44% 给 AI、36% 给研发算力）的对比；右边是放宽「算力边际成本不变」后 AI 份额怎么变，要回到 80% 需要每翻一倍算力就贵约 2.5 倍。原文没有配图，此图据原文数字与公式绘制。*

**结果**：

| 情形 | AI 本身的份额 | 含义 |
|---|---|---|
| METR 的读法 | 约 80% | 多出来的研发算力也记在 AI 头上 |
| 本文基线（算力边际成本不变） | 约 44% | 另约 36% 归研发算力 |
| 算力每翻倍贵 2.5 倍（m ≈ 2.5） | 约 80% | 只有算力很贵时才回到 METR 的数字 |
| 人力与算力互补，且每翻倍贵 4 倍 | 低于 75% | 互补关系有员工访谈支持 |
| 公司调配很慢 | 80% | 需要一年内只做到最优调整的不到三分之一（s = 0.31） |

这张表说明：80% 不是不可能，但需要「算力很贵」或「公司反应很慢」这类较强的假设。作者认为最可能的解释是：METR 把「因为 AI 才值得追加的研发算力」也算给了 AI。这在因果上讲得通，但意思变了：加速**同时需要**研发算力跟上。

**作者回应的三个反驳**：

- **AI 会不会减少对实验的需求？** 结论对这一点不敏感。而且 METR 引的员工原话几乎都在说「能试更多东西」，例如「people can spam 10 ideas at [agent-scaffold]」「Now only bottlenecked on ideas & compute, no longer bottlenecked on code」。
- **人力份额是不是应该更大（比如 90/10）？** 公开可见的 AI 公司支出里，人员成本低于研发算力（Epoch 对 OpenAI、MiniMax、Z.ai 的估计）。
- **METR 怎么说研发算力？** 只有两句：排除了训练算力扩张；「未来 12 个月没看到算法进展、训练算力、实验算力或数据上的显著瓶颈」。后一句和「Anthropic 可以继续扩研发算力」并不矛盾。

**要打折扣的地方**：

- 0.55 / 0.45 这组指数作者自己说是「rough」的。
- 整个结论建立在「研发算力边际成本不变」上；放宽后数字会明显变化（见图 1 右）。
- 这是一篇分析文，没有新数据，用的全是 METR 公开的 1.61 倍、1.9 倍、80% 和员工引语。
- METR 涂黑的部分里如果有研发算力的时间序列，可以直接证实或推翻这篇。

**对我们有什么用**：两点。第一，读评估报告时要分清「排除了训练算力」和「排除了所有算力」，二手转述最容易丢这种限定词。第二，这是一个很好的例子：只用报告的公开部分，也能对它的核心归因做独立重算。

## 精读 2：英国议会要看 METR 报告全本（Hogg，LessWrong）

**一句话**：英国议会 BIST 委员会（科学、创新与技术特别委员会）要求 Anthropic 在 12-04 前提交 METR 报告的「full and unredacted version」，Hogg 认为这对国内问责是好事，对国家的现实利益是坏事。

**背景**：BIST 委员会已就 AI 安全与治理调查了几个月，听证过 Daniel Kokotajlo、UK AISI（英国 AI 安全研究所）领导层和 Anthropic。

**作者认为英国政府不会喜欢这件事的三条理由**：

1. 会打乱已有的后台渠道，需要知道的部门大概早就知道了。
2. 地缘因素：据称美国已出手阻止美国前沿公司向 UK AISI 分享未发布模型。
3. 影响招商。

**转引 Paradigm 3 newsletter 的分析**：

- 英国政府几乎没有强制手段。UK AISI 没有法定权力；特别委员会只能扣押已在英国境内的文件；National Security Act 要以刑事调查为前提；Cyber Security and Resilience Bill 还没成为法律。
- 预测结果：10% 直接交出、30% 拒绝、60% 给部分 AISI 人员「阅览室」式的一次性离线访问。作者本人也倾向于「阅览室」这个中间结果。
- 一条值得记的副作用：「this intervention punishes responsible labs: it raises the future cost to any lab of commissioning such an assessment from a third party」。也就是说，主动请第三方评估的公司反而会被追着要全本，以后就没人愿意请了。

**要打折扣的地方**：这是立场文；概率是第三方 newsletter 的估计，不是市场数据。

## 两篇放在一起看

两篇都落在「第三方评估的公开部分能被核对到什么程度」这个问题上。第一篇说明公开部分本身就足够重算归因；第二篇说明立法机构想要的恰恰是涂黑的那部分。而第一篇的结论（研发算力是另一半原因），正是涂黑部分最可能回答的问题之一。

## Open Questions

- METR 会不会回应「研发算力没有被排除」？如果涂黑部分里有研发算力的时序，它直接决定第一篇的结论。
- Anthropic 12-04 前会怎么回复 BIST：交、拒，还是阅览室？OpenAI 那份协议里「SSC 收全本」的结构会不会被拿来当先例？
- 如果「惩罚负责任的实验室」这条副作用真的发生，下一份第三方评估的访问范围会不会收缩？

## References

- [R&D compute explains much of Anthropic's acceleration](https://www.lesswrong.com/posts/Foq3GrbvKoLGbfxdc/r-and-d-compute-explains-much-of-anthropic-s-acceleration)
- [Good domestic politics vs bad state realpolitik](https://www.lesswrong.com/posts/sQWvX3irLhuoSxpXu/good-domestic-politics-vs-bad-state-realpolitik)
- METR 原报告（文中链接，我未重读）：`metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/`

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 两篇全文均取自 GreaterWrong 镜像，缓存在 `~/fetch-cache/tb20/ft/`（`rd.html` / `pol.html`）。原文无配图；图 1 用 matplotlib 据原文数字与公式绘制。

#### 对本仓库旧记录的更正

- W48 tech-blogs 那行写过「能力提升速度约 2×、AECI 1.9× [1.5–2.8]、排除算力解释」。深读笔记原文写的是「排除了『训练算力扩张加速』这个解释」，是对的；压到 CLAUDE.md Previous 表那一行时丢了「训练」两个字。这正是「二手压缩丢限定条件、且方向让主张变强」的情形，这次压缩的是我自己，已在本笔记更正。

#### 与旧笔记的关联

- 与 W48「第三方评估解决了访问、没解决公开可核对」那条相连：一篇说公开部分的归因可以被重算，一篇说立法机构在要涂黑的那部分。
- 与 09-08 OpenAI 那条「算力再分配吸收了 85%」是同一机制的两个方向：那边限制一类模型的算力，85% 被别处吸收、总量不变；这边 AI 提效，机构主动把算力挪向研发。两条都说明机构内部的算力分配会对任何干预做出反应，所以「算力上限」若只盖训练、不盖研发，会被这条通道绕过。

</details>
