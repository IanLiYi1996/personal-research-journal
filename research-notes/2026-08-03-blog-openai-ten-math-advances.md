# 精读：OpenAI 宣称十项数学进展，证据有多硬？

- **Date:** 2026-08-03
- **Tags:** #blog-deep-dive #ai-for-science #mathematics #verification #lean4 #openai
- **原文：** OpenAI 官方发布 [Ten advances in mathematics and theoretical computer science](https://openai.com/index/ten-advances-in-mathematics)（2026-08-01）；本篇主要依据 Simon Willison 当天的 [link blog 评述](https://simonwillison.net/2026/Aug/1/ten-advances-in-mathematics/)，他既肯定了透明度，也指出了缺口，是这周最有价值的第三方审视。

**一句话**：OpenAI 说内部未发布模型 Astra 解决了十道「主结果至少十年没有进展」的数学和理论计算机问题，每题成本不到 2000 美元，并公开了 Lean 4 形式化证明；结果很可能是真的，但「AI 独立做出研究级发现」这个更强的说法还缺三样证据。

要点：

- **最硬的证据是 Lean 4 形式化仓库**（`openai/ten-proofs`）。Lean 是一种证明助手，它的内核能机械地检查证明的每一步，比「LLM 说它证明了」强得多。
- **缺三样东西**：没有独立数学家的同行评审，没有公开 prompt，没有失败率。
- **没有失败率最要命**：如果 10 题全中是革命；如果是 200 题里中 10 题，就更像高成本的随机搜索。

## 它要解决什么问题

这周社区里流传「OpenAI 内部模型 Astra 声称 10 项数学重大进展」，当时只是未证实的说法（见 [Reddit W32 周报](/reddit-digests/2026-W32-reddit-hot.md)）。现在官方材料出来了，要回答的是：证据链到底有多硬，哪些部分可以信，哪些还不能。

## 怎么做的：逐项拆证据

OpenAI 公开的材料有：Lean 4 形式化仓库、描述解法的论文 PDF、一份「模型如何想出证明」的重构 PDF，以及每题成本（按 GPT-5.6 Sol 的 token 价格计算，不到 2000 美元）。

![图 1：各项证据的强度](2026-08-03-blog-openai-ten-math-advances/evidence-strength.png)
*这张图看什么：只有 Lean 4 形式化算强证据；论文和成本数字是中等；「模型怎么想的」重构是弱证据，因为那是 LLM 事后生成的；同行评审和 prompt 根本没有。据下表的定性评级绘制，不是量化数据。*

| 材料 | 强度 | 说明 |
|---|---|---|
| Lean 4 形式化（`openai/ten-proofs`） | **最强** | 形式化证明可以被机器检查，是这次最实质的验证 |
| 论文 PDF（描述解法） | 中 | 有内容可读，但没经过同行评审 |
| 「模型如何想出证明」的重构 PDF | 弱 | 由 LLM 生成的重构，因为 OpenAI 没公开真实的推理过程 |
| 成本数字（每题不到 2000 美元） | 中 | 可信，但没有分母：不知道失败了多少题 |
| 独立数学家评审 | 缺失 | 数学家只是作为评论者出现在报道里，不是审稿人 |
| prompt | 缺失 | Simon 明确说「我想看 prompt」 |

如果那个 Lean 仓库确实能通过编译，「结果为真」基本可以确认。剩下的争议只在「是不是模型独立想出来的」，而这恰恰是 prompt 和推理过程缺失所影响的部分。

## 结果：放到行业语境里看

**这是一次竞争性的亮肌肉。** Simon 指出，它发生在 Anthropic 用 Mythos Preview 发现后量子密码弱点（HAWK 事件，见 [W31d 周报](/tech-blogs/2026-W31d.md)）之后仅几天。Anthropic 那次烧了约 10 万美元的 token，prompt 里写着「我们要真正的研究、要找到真正困难的发现」。

| | Anthropic（HAWK 密码学） | OpenAI（十项数学） |
|---|---|---|
| 成本 | 约 100,000 美元 | 每题不到 2,000 美元 |
| 领域 | 后量子密码（NIST PQC 候选算法） | 数学 / 理论计算机 |
| 验证方式 | 专家评审对比（60 小时 vs 两年） | Lean 4 形式化 |
| 独立评议 | LessWrong 社区补充了官方没强调的背景 | 暂无 |

对比说明：能形式化验证的声明，争议空间小得多。HAWK 需要密码学专家来评，而 Lean 证明可以直接跑。

**数学界的两种反应。** Simon 引了两位数学家：

- **Kirwin Hampshire** 在文章《The Dark Night of Mathematics》里描述了由更早、更小的成果引发的「深刻的精神危机」（a profound spiritual crisis）。Simon 的判断是，数学界正在经历集体性的「Deep Blue 时刻」。
- **Terence Tao**（IEEE Spectrum，6 月）谈「big mathematics」，既不轻视也不恐惧：他把 AI 看作「学科根本性转变的催化剂」，设想去中心化的人机协作，人类负责创造性部分，AI 承担大部分技术性苦工。

同一批事实，可以读成存在危机，也可以读成分工重组。

## 要打折扣的地方

- **没有分母**：Simon 的原话是，没有消息说他们在多少道题上花了 2000 美元却没解出来。厂商只公布成功案例的成本、不公布分母，是当前 AI 做科研报道的普遍缺陷，和「单一分数已经没有信息量」是同一类问题。
- **没有同行评审**：结果的数学意义还没有被独立评估。
- **人类引导多少不清楚**：prompt 没公开。Anthropic 那次的 prompt 明确写了「要找真正困难的发现」，引导强度直接影响「AI 自主性」的可信度。
- **Lean 仓库是否有第三方独立编译过**，目前没看到。这是最容易做、也最该有人做的核实。
- 本篇依据的是 Simon 的二手评述，不是逐份读完 OpenAI 的论文。

## 对我们有什么用

- **可验证性要放在设计的开头**：当声明能被形式化验证时，争议会大幅收窄。同周 Google Research 的 [Science One Framework](/tech-blogs/2026-W31h.md) 用 Chain-of-Evidence 做可验证的自主科研，也是同一方向：可验证性正在成为 AI 做科研的核心设计目标，而不是事后补的信任机制。
- **读这类新闻时先找分母**：成功率、失败案例、prompt 是否公开，这三项决定了一条「AI 突破」新闻值多少。
- **能力上限和平均实践是两回事**：同一周 Nature 有一篇建模研究预测，用 LLM 的科学家会「做得更多、但做得更差」（[链接](https://www.nature.com/articles/d41586-026-02397-5)）。这和 OpenAI 的成果并不矛盾：前者是普通科学家日常用 LLM，后者是前沿实验室用未发布模型加大量算力攻坚。

## 还没想清楚的问题

1. 十道题的成功率分母是多少？没有它，就分不清是「能力」还是「算力彩票」。
2. 数学界会走 Hampshire 的「精神危机」路线，还是 Tao 的「分工重组」路线？这决定了未来几年数学研究怎么组织。
3. 能力上限和平均实践之间的差距会缩小吗？两条曲线什么时候会合并？

## 延伸阅读

- 当周博客周报 [`tech-blogs/2026-W32.md`](/tech-blogs/2026-W32.md)
- [Reddit W32 周报](/reddit-digests/2026-W32-reddit-hot.md)：最早出现「Astra 声称 10 项进展」的地方
- [W31d 周报](/tech-blogs/2026-W31d.md)：Anthropic HAWK 密码学发现，对照案例
- [W31h 周报](/tech-blogs/2026-W31h.md)：Google Science One Framework，可验证的自主科研
- [长程 agent 研究路径](/research-notes/2026-07-20-long-horizon-agents.md)：「自主科研」属于其中自进化那一类

<details><summary>运行记录（抓取与核验）</summary>

- 本篇是当周 tech-blogs 周报 `tech-blogs/2026-W32.md` 的深读候选。
- 写作动机：Reddit W32 周报把这条标为「未证实声明」并列入 Open Questions（#3）；本篇的结论是「部分证实」：有官方材料和 Lean 4 形式化，不能再算纯声明；但同行评审、prompt、失败率三项缺失，也不能算已确立的数学成果。
- 本篇无 arXiv 引用（官方博客加 link blog 评述，非论文），未向 `references.bib` 入库。OpenAI 的论文 PDF 与 Lean 仓库是官方材料，不是 arXiv 标识。
- 图 1 为改写时据原笔记证据表的定性评级绘制；OpenAI 页面与 Simon 的博客均无可用的正文配图。

</details>
