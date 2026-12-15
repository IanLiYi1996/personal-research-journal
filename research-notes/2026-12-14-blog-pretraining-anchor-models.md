# 不交数据、不交权重，怎么比较两家实验室的预训练水平？用开放权重模型当「换算尺」

**Date:** 2026-12-14
**Tags:** pacing, pretraining loss, compression ratio, 评测有效性, 第三方核查

**原文：** [Comparing frontier pretraining without sharing held-out data or model weights](https://www.lesswrong.com/posts/957hbjHxiaKPHJpFf/comparing-frontier-pretraining-without-sharing-held-out-data)，LessWrong / AlignmentForum，2026-12-13。无 arXiv 论文。

## 先看结论

- **问题**：OpenAI 和 Anthropic 都公布了自家模型的预训练 loss，但用的是各自的私有数据、不同单位，两张图没法放一起比。
- **方法**：两家都在自己的私有数据上给同一批开放权重模型打分，用这批「锚点」拟合一条换算线，把 A 家的分数翻译到 B 家的数据上。
- **结果**：用 52 个开放模型做试点，换算平均误差 3.4%。也就是说，两家分数相差小于 3.4% 时分不出高下。
- **最大的隐患**：前沿私有模型一定比所有开放模型都强，所以换算永远是外推到锚点范围之外，而 3.4% 只是范围内的误差。

## 一句话

作者用「开放权重模型当共同锚点 + 线性换算」的方法，解决两家实验室私有预训练分数不可比的问题；在两份代码数据上的试点中，留一误差 3.4%，52 个锚点里 44 个落在 90% 预测带内。

## 它要解决什么问题

政策讨论里有人提议用预训练 loss 给前沿实验室「配速」（pacing）：如果两家差距很小，就没必要互相追赶加速。可现实是每家只在自己的私有代码库上测 loss，数据不同、单位也不同。Anthropic 自己的图注就写着「heights are not comparable」（高低不可比）。要比较，传统办法是交出数据或模型权重给第三方，而这两样实验室都不愿交。

## 怎么做的

**第一步：统一度量。** 改用 compression ratio（压缩比），即「数据本身的比特数 ÷ 模型编码这份数据所需的比特数」，等于 `8 / bits-per-byte`。数字越大，说明模型越能「猜中」数据。

**第二步：用开放模型当锚点。** 每家在自己的私有 held-out 数据（训练时没见过的测试数据）上，除了测自家模型，也测一批大家都能下载的开放权重 base 模型，并公布这些分数。

**第三步：拟合换算线。** 同一个锚点模型在 A、B 两份数据上各有一个分数，把它们画在一起拟合一条线。之后 A 家模型在 A 数据上的分数，就能通过这条线估算出「它在 B 数据上大概多少分」。

**试点设置。** 用 PyTorch v1.13 代码当「A 家私有数据」，TensorFlow v2.11 当「B 家」。两者都早于 ChatGPT，各取 5 MB，每个文件取前 4 KB。锚点是 52 个 0.1B–300B 参数的开放 base 模型：剔除了记住超过 1% 文件的模型，并且只用 SFT/RL 之前的 checkpoint。

![Figure 2：52 个锚点模型在两份 held-out 上的 compression ratio、拟合线与 90% 预测带（上）；留一误差（下）](2026-12-14-blog-pretraining-anchor-models/fig2-anchor-fit.png)
*这张图看什么：上图每个点是一个开放模型，横轴是它在 PyTorch 数据上的压缩比，纵轴是在 TensorFlow 数据上的压缩比，点基本沿一条直线排列，说明换算可行。下图是留一误差：误差最大的点 seed-oss-36b（约 +8%，在带外）恰好在最右端，也就是最接近前沿的位置。*

## 结果

| 指标 | 数值 | 含义 |
|---|---|---|
| 拟合式（双对数线性） | `log CR(B) = −0.115 + 1.130·log CR(A)` | A 数据上的分数换到 B 数据上的公式 |
| 留一 RMS 误差 | 3.4% | 每次拿掉一个模型再预测它，平均差 3.4% |
| 落在 90% 预测带内 | 44 / 52（85%） | 略低于应有的 90%，作者自注「a little under the 90% promised」 |
| 最大误差点 | seed-oss-36b 约 +8%（从图上读） | 在 90% 带外，而且恰在最顶端 |

这几个数说明：在开放模型覆盖的范围内，换算大体可靠，但精度只够区分相差 3.4% 以上的模型。作者自己也写了局限：两份数据本来就不同，误差有不可约的部分。

## 要打折扣的地方

- **换算永远是外推。** 从图上读，锚点最高约 28×（A 集）/ 40×（B 集），最上面是 seed-oss-36b、nemotron3-super-120b、qwen2.5-32b、kimi-linear-48b。前沿私有模型按定义会高于所有开放模型。作者在 Proposal 第 1 条写了锚点要「as close to the frontier as possible」，说明意识到了，但正文没有量外推误差。一个便宜的检验：只用较小锚点拟合，去预测最大的几个锚点，看误差涨多少。
- **3.4% 可能刚好够不着要回答的问题。** 方案的用途是确认「两家差距小」。如果前沿两家真实差距本来就只有几个百分点，这个分辨率就不够用。原文没给前沿两家典型相差多少，我也给不出。
- **锚点清单可以被博弈。** 锚点要两家商定。每家知道自己的私有数据长什么样，可以挑那些在自家数据上恰好偏高或偏低的锚点去影响斜率。52 个锚点时单个影响小，但商定的清单很可能远少于 52 个。
- **试点的两份数据太像。** PyTorch 与 TensorFlow 都是 Python 写的 ML 框架；两家真实私有库的语言构成、文件结构未知。数据差异越大，不可约误差越大，所以 3.4% 应读作「两份相似数据」情况下的下界。
- **只覆盖预训练。** 作者刻意只用 SFT/RL 之前的 checkpoint，而 RSI 风险与 Kaplan 指出的能力增量主要在后训练。所以这是「预训练配速」的工具，不是「能力配速」的工具。

## 和前几篇 loss 配速文章的关系

| 日期 | 来源 | 结论 |
|---|---|---|
| 12-01 | OpenAI「People must remain in control」 | 把 perplexity 定为共享能力阈值度量 |
| 12-05 | [[research-notes/2026-12-05-blog-anthropic-loss-pacing]]（Kaplan） | Anthropic 公布自家 loss 曲线；RL 增益在 loss 上不可见；做差几乎免费 |
| 12-06 | [[research-notes/2026-12-06-blog-metr-perplexity-trend-break]]（METR） | OpenAI log-ppl 断点没体现在 ECI/MCI 上；单用 loss 配速两个方向都会错 |
| 12-13 | 本文 | 不讨论「loss 是不是对的度量」，只解决「两家的 loss 能不能放在同一张图上」 |

前两篇质疑的是**度量本身**（RL 增益不可见、与能力指数脱钩）；本文假设度量可用，修的是**可比性**。即使它完全成功，「RL 增益在 loss 上不可见」照样成立。

## 对我们有什么用

和 LLM 评估实践直接相关。它给出一种「部分披露」做法：每家公布一组分数，其中锚点部分的相对次序和斜率任何人都能在公开数据上检查（绝对值不能复现，因为数据私有）。如果某家公布的锚点次序和其他所有人的测量对不上，就是一个信号。这比「请相信我们的 loss 曲线」强一档，又不要求交出数据或权重。我们比较不同来源、不同测试集上的模型分数时，也可以用同一批公开模型做锚点换算。

## 待解问题

- 用较小锚点拟合、外推到最大锚点时，误差是多少？（原文数据就能算）
- 商定锚点数降到 5–10 个时，留一误差与预测带怎么变？
- OpenAI 用 log-perplexity per token，Anthropic 单位未说明。两家现有的公开曲线能否先按本文换成 compression ratio？这需要 tokenizer 每字节 token 数，而它是私有的。

## References

- 原文：https://www.lesswrong.com/posts/957hbjHxiaKPHJpFf/comparing-frontier-pretraining-without-sharing-held-out-data
- 原文引用的 Anthropic 图：https://www.anthropic.com/research/measuring-capabilities-pacing-frontier
- 无 arXiv 论文，未入库。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 原文发布时间 2026-12-13 16:45 UTC。
- LessWrong 本站被 Vercel Checkpoint 拦、GreaterWrong 超时，正文经 `r.jina.ai` 取自 AlignmentForum 同 id 页面。

#### 与本仓库旧记录的对照（原「我的读法」中的交叉引用）

- 锚点可协商这一点，与我在评测线上反复记的「探针一旦可协商就不再在优化压力之外」同形。
- 锚点公布这种部分披露，与 DeepMind 双盲评测（W35）、METR 嵌入（W48）是三种不同的「部分披露」做法。
- 「只覆盖预训练」与 W49j 那条「只限预训练会推向重度 RL」合读：它的覆盖面正好是被认为最不够的那一半。
- 本文是 loss 配速这条线的第三步（前两步见正文对照表）。

</details>
