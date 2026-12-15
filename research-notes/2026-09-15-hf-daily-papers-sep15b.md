# HF 每日论文 · 9 月 15 日第二份：只存 value、按需重建 key 的 GVA，KV cache 省近一半

> 本份是 09-15 当天第二份，只覆盖距上一份约 15 分钟内新进 Hugging Face Daily Papers 的 2 篇论文。同日上午那份见 [[2026-09-15-hf-daily-papers-sep10-sep15]]。两篇都只读了摘要。

## 今天看什么

- **KV cache 可以只存 value，key 用时再算。** [Grouped Value Attention（GVA）](https://huggingface.co/papers/2609.13285)（18▲）用一个学出来的线性映射从 value 重建 key，推理时这个映射能并进 query，于是根本不用存 key。缓存比 GQA 小约 45–47%，350M 模型上准确率与 GQA 基本打平（44.18 vs 44.36）。但实际解码提速多少，作者自己还在测。
- **RL 训练里只改错的那一段。** [MInTRL](https://huggingface.co/papers/2609.12419)（1▲）在模型自己生成回答的过程中，让一个裁判定期检查，把错误的后半段换成简短修正，再把控制权交还给模型。摘要没有给任何效果数字，这里只记它的思路。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [GVA](https://arxiv.org/abs/2609.13285)（arXiv 2609.13285） | 只缓存分组 value，content key 按需线性重建，缓存比 GQA 小约 45–47% | 18 |
| 2 | [MInTRL](https://arxiv.org/abs/2609.12419)（arXiv 2609.12419） | 在 on-policy RL 采样中插入稀疏的裁判修正，扩大探索又不破坏可学性 | 1 |

## 精读：只存 value 的注意力（Grouped Value Attention: Efficient KV Caching via On-Demand Key Reconstruction，作者含 Vishesh Tripathi、Abhay Kumar，18▲）

**一句话**：GVA 用「只缓存分组 value、用线性映射从 value 重建 key」的办法压缩 KV cache，缓存比 GQA 小约 45–47%，小模型上准确率几乎不掉。

**它要解决什么问题**：Transformer 逐 token 生成时，要把之前每个 token 的 key 和 value 都存下来（KV cache），内存占用和每步读缓存的流量都随序列长度增长，是解码的主要瓶颈。GQA（grouped-query attention，多个 query head 共用一组 key/value head）已经能省一部分，但每一步仍然同时存 key 和 value。能不能干脆不存 key？

**怎么做的**：

1. **只存 value。** 每层只缓存分组后的 value，content key 用一个学出来的线性映射从 value 算出来（K = V·M）。
2. **把映射并进 query。** 推理时这个映射可以预先乘进 query 一侧，所以在解码路径上完全不需要真的算出 content key。这和 MLA（multi-head latent attention，DeepSeek 用的把 KV 压到潜空间的注意力）解码时「把矩阵吸收到另一侧、避免算出中间量」是同一类代数技巧。
3. **位置信息单独走一条小通道。** RoPE 位置编码由一个小的共享通道承担，单独缓存一个位置 key。

![图 1：八个 query head 下几种注意力的缓存方式对比（MHA / GQA / MQA / MLA / GVA）](2026-09-15-hf-daily-papers-sep15b/gva-fig1-caching-strategies.png)
*这张图看什么：右下角的 GVA 只保留四组 value（黄色），八个 key（红色）都由 value 重建而来，不进缓存；对比左边 GQA 要同时存四组 value 和四组 key。原图说明：图中的内容缓存是匹配 GQA 的一半（另有一条共享的位置通道）。（图取自 arXiv HTML 版 v2。）*

**结果**（摘要中的数字）：

| 指标 | GVA | GQA | MLA |
|---|---|---|---|
| 持久缓存标量数（相对 GQA） | 少约 45–47% | 基准 | — |
| 五个任务平均准确率（350M 参数，30B FineWeb-Edu token） | 44.18（16 维位置变体） | 44.36 | 43.88 |

这些数字说明：GVA 比 MLA 略好、比 GQA 略低 0.18 个百分点，缓存却小了近一半。作者的措辞也是「接近 GQA 的准确率、更紧凑的缓存」，是诚实的取舍，不是「全面更好」。

拿苏剑林给「比 MLA 更好的注意力」定的四条标准对照（效果不差于 MLA、训练与 Prefill 成本不超过 MLA、KV cache 更小、解码计算量更小，见 [[2026-08-12-topic-softmax-linearization-and-k3]]）：效果（44.18 > 43.88）和 KV cache 两条满足；「映射并进 query、不算出 key」指向解码计算量那一条，但没有实测数字；训练成本摘要没说。

**同组作者的上一篇**：同样由 Vishesh Tripathi 和 Abhay Kumar 参与的 [Grouped Query Experts（GQE）](http://arxiv.org/abs/2606.20945)（6 月）动的是另一边：

| 篇 | arXiv | 动了什么 | 明确不动什么 |
|---|---|---|---|
| Grouped Query Experts（GQE） | [2606.20945](http://arxiv.org/abs/2606.20945)（6 月） | 把 query head 的计算做成 MoE，每个 token 选 k 个专家；250M / 30B token 上只激活一半 query head，下游准确率与全激活的 GQA 打平 | 原文明说「所有 KV head 保持稠密不变，因此 GQE 保留 GQA 的 KV cache 优势，只减少激活的 query head 计算」 |
| Grouped Value Attention（GVA） | [2609.13285](http://arxiv.org/abs/2609.13285)（本篇，9 月） | 专门动 KV cache 本身（只存分组 value，重建 content key） | — |

三个月前这组作者把 KV cache 当作「不该动」的部分，这次专门去动它。两篇正好各占上面四条标准里的一格：GQE 占「解码计算量」，GVA 占「KV cache」。

**要打折扣的地方**：

- **缓存小不等于解码快。** 完整摘要写的是：已经写了定制解码 kernel，「正在评估端到端推理性能，开源版本即将发布」。缓存省 47% 要经过内存带宽和 kernel 效率才能变成速度，这一步作者列为尚未完成。
- **规模很小。** 350M 参数、30B token（GQE 是 250M / 30B）。GQA 与 MLA 的取舍在前沿规模上可能不同，同日上午那份里的 NCP-ArchPreview 就显示两种架构的 loss 差距「先收窄再扩大、转折约在 3.5T token」。
- **本笔记只读了摘要。**

**对我们有什么用**：做长上下文推理部署时，GVA 是值得跟进的 KV cache 压缩方案，但要等作者放出端到端吞吐数字再判断。读这类论文时也要分清「缓存小了 N%」和「解码快了 N 倍」是两件事。

## 另一篇：MInTRL（Off-policy Intervention can boost On-policy RL，1▲，仅摘要）

**一句话**：MInTRL 在 on-policy RL 的采样过程中，让一个裁判定期检查模型输出，把错误的后缀换成简短修正再交还给模型，想在不引入大分布偏移的前提下扩大探索。

**它要解决什么问题**：RLVR（reinforcement learning with verifiable rewards，用可自动验证的奖励做 RL）通常是 on-policy 的：训练数据都来自当前模型自己，分布稳定，但模型只能学到自己找得到的解法。SFT 这类 off-policy 方法能引入超出模型能力的外部知识，却会带来很大的分布偏移。摘要原话：「关键挑战是扩大探索而不牺牲可学性。」

**怎么做的**：Minimal Intervention RL——生成过程中，一个「裁判-干预」策略周期性检查当前输出，把错误的后缀替换为简短修正，然后立刻把控制权交还给模型；整条 rollout 仍然基本是 on-policy 的。训练用序列级的 advantage 回归目标，因此不需要重要性采样。

**结果**：摘要在「while preserving the overall on-policy nature」处截断，**没有任何效果数字**。

**要打折扣的地方**：

- 只读了摘要，没有效果数字，这里记的是机制和问题陈述，不是效果。
- 裁判是谁、有多可靠，摘要没说。这种做法成立的前提是裁判比被训练的模型更可靠；如果裁判就是同一个模型，它就退化成自我评估。

**对我们有什么用**：思路上和「只改错的那一步」一类方法一致（例如上一周的 step-aligned critique：critic 原样保留学生正确的步骤、只重写错误的步骤，比条件在参考解上的蒸馏高 5.27 分）。如果后续版本给出数字，可以作为 agent RL 训练里「专家稀疏纠偏」的参考。

## 本期观察

**「便宜的主流程 + 一小股可靠的锚」在同一天出现了三次。** 同日上午的 WMRL（452▲）用世界模型替代真实环境执行，但在训练循环里保留一小股真值；PLC-DPO（25▲）在带噪声、有歧义的偏好标签上做后验校正；MInTRL 让 rollout 基本 on-policy，只用稀疏的裁判干预纠偏。三篇范式不同、互不引用，结构一样：允许便宜的主体流程，但要用更可靠的东西持续把它拉住。这类方法成立的关键是「锚」真的比主体更可靠。

**「只改该改的」从代码编辑、训练信号延伸到了 RL 采样过程。** 此前见过的例子有：step-aligned critique（只重写错误步骤）、When Models Edit Too Much（减少多余修改后 Pass@1 反而 +2.3）、DarwinX 的有界回退约束。MInTRL 把同一思路放进了 RL 的采样环节：不从头重写，只对已有输出做有界修改。

## 待解问题

1. MInTRL 的裁判是谁？如果是同一个模型，「锚」就不比主体更可靠。
2. GVA 的 45–47% 缓存削减在前沿规模上还成立吗？换成实际吞吐是多少？
3. GVA 改变了「缓存里存什么」（存 value 和位置 key，不存 content key），这会不会影响 LessWrong 上那篇「Recurrent KV-cache sharing may undermine the bounded-depth argument」的论证？这只是推测，两篇互不相关。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2609.12419](https://arxiv.org/abs/2609.12419) | MInTRL: Off-policy Intervention can boost On-policy RL |
| [2609.13285](https://arxiv.org/abs/2609.13285) | Grouped Value Attention: Efficient KV Caching via On-Demand Key Reconstruction |

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- `date -u` = 2026-09-15 07:42，07:40 刚落盘一份（`2026-09-15-hf-daily-papers-sep10-sep15.md`），本份是当日第二跑，距上次抓取（07:27）仅 15 分钟——当时测过最短的 HF 窗口（此前最短是 08-18 的 51 分钟与 09-08 的 1.3 小时）。
- 桶读数：09-14 = 26（不动）；09-15 从 21 涨到 23（+2）。窗口（09-14 + 09-15 两桶）= 49 篇。
- 去重：A（相对 07:27 那次抓取）= 2；B（对照最近 8 份含今早那份的 246 个已引用 id）= 20。B 那 20 篇不是「新」而是「未被逐条引用」——今早那份窗口 105 篇、引了 61 个 id，剩下的低 upvote 长尾在这里（B 里最高 18▲、13 篇 ≤3▲）。两个口径差 10 倍，差值就是今早那份的未引用残留，与 09-08 那次差 18 倍同一机制。
- 原稿表格还有「桶」列：两篇都在 09-15 桶。
- 快照：原稿未写明；`~/fetch-cache/hf41/` 是本日上午那次（07:28）的快照，但 09-14 / 09-15 两个桶在 08:28 被重抓过，GVA 在其中已是 37▲（`hf42/` 晚班 18:16 为 57▲，MInTRL 5▲）。本份 ▲ 保留 07:42 抓取时的读数（18 / 1），因此总览表的论文链接保持指向 arXiv，避免核验脚本拿后来重抓的快照对照。
- GVA 配图：改写时（2026-12-15）从 arXiv HTML v2 取 Figure 1（`2609.13285v2/attention-variants.svg`），用 cairosvg 转成 PNG。原稿两篇都只读了摘要。

#### 抓取前的预测被否证：HF 当日桶是批次到达，不是平稳速率

抓取前写下的预测：「距 07:27 仅约 10 分钟。按 09-08 测的日内速率（早段约 1.5 篇/h），10 分钟的期望约 0.25 篇，预测 A = 0（最多 1）。」实测 A = 2，即 15 分钟 +2 篇，约 8 篇/h，是假设速率的 5 倍。

根因：拿一个受上游行为影响的量去推一个结构参数——那个 1.5 篇/h 来自 09-08 的一段单次读数（07:11→08:27，+2 篇），被当成了「早段速率」外推（与 09-08 W36 cross-digest 里归纳过的那族错误相同）。

| 段 | 跨度 | 新增 | 折算速率 |
|---|---:|---:|---:|
| 09-15 07:27 → 07:42 | 0.25h | +2 | 8.0 篇/h |
| 09-08 07:11 → 08:27 | 1.3h | +2 | 1.5 篇/h |
| 09-08 08:27 → 18:11 | 9.7h | +4 | 0.41 篇/h |

三段折算速率跨 20 倍，与「平稳速率」不相容、与「批次到达」相容：HF 当日桶的填充来自 arXiv 公告批次与 HF 策展动作，一个 15 分钟窗口要么落在一个批次里（+2），要么完全空（+0），「平均每小时几篇」在这个尺度上不存在。

- 新判据：「篇/h」不可外推；预测短窗口新增量，要问的是「这段里有没有一个批次落进来」，而这无法预知。
- 连带撤回 09-08 写的「速率随白天推移下降」：更简单且被今天支持的解释是批次到达——今天最早那段速率最高，恰好因为落进了一个批次。
- 方法学正面点：能当场发现预测错了，只是因为预测写在抓取之前。这是「抓取前下预测」第二次起作用（第一次是 09-08 tech-blogs，那次被证实；这次被证伪，更有价值）。

#### 入库时 arXiv 探测判据的另一半（假阴性）

- 08-12 立的判据：「探到 200 再继续」有盲点，必须用「本会话从未成功取过的 id」去探，否则会被 Varnish 缓存骗过（当时已取过的 3 个 id 全 200、从未取过的 3 个全 429，含 Attention 与 BERT 两篇无关老论文）。那条防的是假阳性。
- 这次遇到反面：GVA 在后台入库时 arXiv 与 OpenAlex 双双失败，按判据用本会话从未取过的无关老论文 `1512.03385` 去探，得到 429——照判据应该等。但直接请求目标 id `2609.13285` 返回 200 且含 1 个 entry，随后重跑入库一次成功。
- 补充：代理 id 只告诉你代理 id 的可取状态，不是目标 id 的。08-12 那条在回答「源站整体是否在限流」时仍然正确，但真正要回答的是「能不能拿到这一篇」，唯一可靠的探针就是请求那一篇本身。实用改法：不要先探再取，直接取目标 id，失败了再退避重试。与 AWS 侧「用比被测对象更粗的工具去测它」同族。
- 不声称机制：目标 id 返回 200 可能是（a）此前那次失败请求之后被缓存成 200，（b）限流按 id 粒度恰好对它解除——在这一端不可区分，只能断言「收到的响应」，不能断言源站状态。
- 入库时 cite key 冲突 `Tripathi2026Grouped` / `Tripathi2026Groupeda`，查下去发现是两篇不同论文（GQE 与 GVA），由此补出上文「同组作者的上一篇」。原稿第一版写「摘要在 `we have de…` 处截断，实际加速数字我没拿到」，入库拿到完整摘要后改为「那个数字目前不存在」。

#### 原稿中与以往笔记的关联（从正文移出）

- GVA 被用来对照 08-12 专题里苏剑林的四条判据；「把 key 的重建映射吸收进 query」与 08-12 记的「MLA 的 Decoding 形式就是 head_dims=512、K=V 的 MQA」是同一类代数变换（把一个矩阵吸收到另一侧以避免物化中间量），推测这类变换是 KV cache 这条线的主要工具。
- GVA 与 09-10 记的 LessWrong「Recurrent KV-cache sharing may undermine the bounded-depth argument」（递归 6 覆盖递归 1 的槽位、下一 token 的浅层读上一 token 该槽，于是每 token 递归有界而整条 rollout 的不透明串行深度随长度增长）落在同一套机制上：若该论证依赖 KV cache 的槽位结构，改变「缓存里存什么」的架构会改变它的适用性。纯属推断。
- MInTRL 与 09-08 深读的 OPSD 综述里的 step-aligned critique 几乎同一机制：critic 逐字复制学生推理中正确的步骤、只重写错误的、用学生自己的风格，比条件于参考解的 OPSD +5.27、比 GRPO +16.11；per-token advantage 分析显示「看到参考解时模型在每一个 token 上都修改行为，aligned critique 只改错误的」。
- 「只改该改的」四个层次：梯度层（step-aligned critique）/ 代码编辑层（When Models Edit Too Much，09-08：多余 Levenshtein 0.195→0.131、复杂度 −26.6%、Pass@1 +2.3）/ harness 演化层（DarwinX 有界回退契约 `g(c)>0 ∧ R(c)≤δ`）/ RL rollout 层（MInTRL）。共同形状即 08-14 从 DarwinX / SKILLER / AutoPrune 归纳的「不要从头生成，只生成对一个强基线的有界修改」。
- 「锚定式代理」是当天上午刚命名的类别（WMRL 一篇），本份使之成为一天内三个独立实例支撑的类别。08-12 立过的区分：多条独立 rollout 的一致性可靠，同一个被反复优化的标量会腐化。
- 原稿「自我怀疑」：两篇都只读了摘要，MInTRL 摘要在关键处截断；写进正文的理由是机制而非结果，若要对客户说「这个做法有效」则完全不够。

#### 核验（2026-12-15 改写后重跑）

```
① ids cited 4 not in window ['1512.03385', '2606.20945']   [checked 12-15 04:18 UTC vs snapshot ~/fetch-cache/hf41 (8 buckets, mtime 09-15 07:28–09-15 08:28 UTC)]
② References label↔title mismatches 0
③ figs referenced 1 unresolved [] unreferenced []
④ table rows 0 upvote mismatches []   [vs snapshot ~/fetch-cache/hf41 (8 buckets, mtime 09-15 07:28–09-15 08:28 UTC)]
⑤ 正文引用 4 个 id、不在 references.bib 里 1 ['1512.03385']
```

</details>
