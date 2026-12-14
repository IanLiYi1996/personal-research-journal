# 用开放权重模型当锚点，比较两家实验室的私有预训练分数

**Date:** 2026-12-14
**Tags:** pacing, pretraining loss, compression ratio, 评测有效性, 第三方核查
**Source:** [Comparing frontier pretraining without sharing held-out data or model weights](https://www.lesswrong.com/posts/957hbjHxiaKPHJpFf/comparing-frontier-pretraining-without-sharing-held-out-data)（LessWrong / AlignmentForum，2026-12-13 16:45 UTC）。⚠️ LessWrong 本站被 Vercel Checkpoint 拦、GreaterWrong 超时，正文经 `r.jina.ai` 取自 AlignmentForum 同 id 页面。

## TL;DR

OpenAI 与 Anthropic 都公布了自家模型在**自家私有**代码库上的预训练 eval loss，但单位不同、数据不同，两张图不能放一起比（Anthropic 自己的图注就写了「heights are not comparable」）。作者提议两步：

1. **统一度量为 compression ratio**：数据比特数 ÷ 数据负对数似然比特数 ＝ `8 / bits-per-byte`。
2. **用开放权重 base 模型当锚点**：每家在自己的私有 held-out 上同时给锚点模型打分并公布，用锚点拟合一条换算线，把 A 家的分数翻译到 B 家的数据上。

试点：PyTorch v1.13 当「A 家私有数据」、TensorFlow v2.11 当「B 家」（都早于 ChatGPT，各采 5 MB、每文件取前 4 KB）；52 个 0.1B–300B 开放 base 模型（剔除记住 >1% 文件的模型、只用 SFT/RL 之前的 checkpoint）。双对数线性拟合 `log CR(B) = −0.115 + 1.130·log CR(A)`，留一 RMS 误差 **3.4%**，52 个里 44 个（85%）落在 90% 预测带内（作者自注「a little under the 90% promised」）。作者自写的局限：两份数据不同，误差有不可约部分，**分数相差 <3.4% 的模型分不开**。

![Figure 2：52 个锚点模型在两份 held-out 上的 compression ratio、拟合线与 90% 预测带（上）；留一误差（下）](2026-12-14-blog-pretraining-anchor-models/fig2-anchor-fit.png)

## 放进已有的线里

这是 loss 配速这条线的第三步：

| 日期 | 来源 | 结论 |
|---|---|---|
| 12-01 | OpenAI「People must remain in control」 | 把 perplexity 定为共享能力阈值度量 |
| 12-05 | [[research-notes/2026-12-05-blog-anthropic-loss-pacing]]（Kaplan） | Anthropic 公布自家 loss 曲线；RL 增益在 loss 上不可见；做差几乎免费 |
| 12-06 | [[research-notes/2026-12-06-blog-metr-perplexity-trend-break]]（METR） | OpenAI log-ppl 断点没体现在 ECI/MCI 上；单用 loss 配速两个方向都会错 |
| **12-13** | **本文** | 不解决「loss 是不是对的度量」，只解决「两家的 loss 能不能放在同一张图上」 |

⭐ 所以它与前两篇是正交的：Kaplan 与 METR 质疑的是**度量本身**（RL 不可见、与能力指数脱钩），本文假设度量可用，修的是**可比性**。即便它完全成功，Kaplan 那条「RL 增益在 loss 上不可见」照样成立。

## 我的读法

1. **锚点覆盖不到要比的区间。** 从图上读：锚点最高约 28×（A 集）/ 40×（B 集），最上面是 seed-oss-36b、nemotron3-super-120b、qwen2.5-32b、kimi-linear-48b。要比的是前沿私有模型，按定义 compression ratio 会高于所有开放 base 模型 ⟹ **换算永远是外推**。而下图里留一误差最大的点恰在顶端（seed-oss-36b 约 +8%，在 90% 带外）。3.4% 是区间内的平均误差，不是对外推那一段的误差。⚠️ 作者在 Proposal 第 1 条写了「as close to the frontier as possible」，说明意识到了，但正文没有量外推误差。一个便宜的检验：只用较小的锚点拟合、预测最大的几个锚点，看误差涨多少。

2. **3.4% 与要检测的差距是什么量级。** 这个方案的用途是确认「两家差距小、不必再加速」。若两家前沿模型的真实差距本来就在几个百分点以内，3.4% 的分辨率正好够不着要回答的问题。论文没给「前沿两家典型相差多少 compression ratio」，这一步我也给不出——只记下这是能否用上的关键。

3. **锚点选择本身是一个可博弈的环节。** 第 1 步「两家商定锚点」。每家知道自己的私有数据像什么，就能挑那些在自家数据上恰好偏高或偏低的锚点去影响拟合斜率。52 个锚点时单个影响小，但商定的清单很可能远少于 52 个。这与我在评测线上反复记的「探针一旦可协商就不再在优化压力之外」同形。

4. **试点的两份数据太像。** PyTorch 与 TensorFlow 都是 Python 写的 ML 框架，作者说这是在模拟 OpenAI 与 Anthropic 的私有代码库。但两家私有库的语言构成、文件结构未知；数据差异越大，不可约误差越大。3.4% 应读作「两份相似数据的下界」。

5. **它把「公布 loss」变成了一个可核对的产物。** 这是我认为最有价值的一点：每家公布的是一组分数，其中锚点那部分**任何人都能在公开数据上复现形状**（不能复现绝对值，因为数据私有，但锚点之间的相对次序与斜率是可检查的）。若某家公布的锚点次序与其他所有人的测量不一致，就是一个信号。这比「请相信我们的 loss 曲线」强一档，又不要求交出数据或权重 ⟹ 与 DeepMind 双盲评测（W35）、METR 嵌入（W48）是三种不同的「部分披露」做法。

6. **只适用于预训练 base 模型。** 作者刻意只用 SFT/RL 之前的 checkpoint；而 RSI 风险与 Kaplan 指出的能力增量主要在后训练。所以这是对「预训练配速」的工具，不是对「能力配速」的工具——与 W49j 那条「只限预训练会推向重度 RL」合读，它的覆盖面正好是被认为最不够的那一半。

## Open Questions

- 用较小锚点拟合、外推到最大锚点时，误差是多少？（论文数据就能算）
- 商定锚点数降到 5–10 个时，留一误差与预测带怎么变？
- OpenAI 用 log-perplexity per token，Anthropic 单位未说明——两家现有的公开曲线能否先按本文换成 compression ratio？需要 tokenizer 每字节 token 数，私有。

## References

- 原文：https://www.lesswrong.com/posts/957hbjHxiaKPHJpFf/comparing-frontier-pretraining-without-sharing-held-out-data
- 原文引用的 Anthropic 图：https://www.anthropic.com/research/measuring-capabilities-pacing-frontier
- 无 arXiv 论文，未入库。
