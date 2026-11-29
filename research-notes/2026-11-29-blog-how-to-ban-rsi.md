# 怎样「禁止 RSI」：三种写法和一条配套规定

> **Date**: 2026-11-29
> **Tags**: #RSI #policy #third-party-audit #internal-logs
> **Source**: Karthik Tadepalli, [How could we ban RSI?](https://www.lesswrong.com/posts/qcrzFfckWmYLkrvDR/how-could-we-ban-rsi)（LessWrong，2026-11-29 04:30 UTC，4 分钟）；全文取自 GreaterWrong 镜像（LessWrong 原站有 Vercel Checkpoint）

## TL;DR

作者不讨论该不该禁止 RSI，只讨论怎么写成规则。三种写法：

1. 全面禁止 AI 实验室内部使用 AI（尤其写代码）——作者自己喜欢，但承认难以执行、效果接近暂停前沿。
2. 只禁止某些研究任务用 AI，例：前沿规模实验必须由人设计和运行——最容易说服监管者，但要求那项任务一直是瓶颈。
3. 截止日期：某个日期之后开发的模型不得在实验室内部使用（安全测试除外）——**作者首选**，因为容易写进法律、容易审计。

另有一条配套规定：内部模型使用日志必须防篡改，篡改本身入罪（类比券商邮件归档）。没有日志，三种禁令都无法执行。

## 三种写法的取舍

| 写法 | 作者说的优点 | 作者说的问题 |
|---|---|---|
| ① 全面禁止 | 执行到位就 100% 防住 RSI；几年前的研究都是这么做的 | 绕开容易（离职员工开一家「Misanthropic」专门卖代码给原实验室）；效果接近暂停，在意领先的国家难以接受 |
| ② 禁止特定任务 | 轻量；「human in the loop」的说法与其他行业的安全规则一致 | 被管的任务必须是**必要且一直必要**的；若未来改成模型直接改自己的权重，「实验」不再是瓶颈，规则失效；界线难划，需要嵌入式审计员 |
| ③ 截止日期 | 没有模糊的任务边界；审计员只要查内部部署了哪些模型、何时开发 | **可能已经太晚**：冻结在现有模型上，靠更多推理和更好的 scaffolding 也许仍能自动化研究；还要覆盖供应商，否则能力会通过数据和 RL 环境流进来 |

关于 ② 的论据：RSI 的反馈环只和最弱一环一样强，切断一环即可。

关于 ③ 的变体：AI Futures Project 提议的「9 个月滞后」（只能用训练完成至少 9 个月的模型）。作者认为滞后不如固定日期，因为滞后只推迟高能力模型的使用，固定日期能设上限。

## 和我记录的联系

- **③ 的「可能已经太晚」正对上 harness 那条线。** 作者自己说的绕法是「more inference, better scaffolding」。我这几个月攒的 harness 效应数字（同模型只换 harness 23.8 分跨度、配好 harness 的便宜模型超过贵模型等，见 [[tech-blogs/2026-W35]]）说明这条绕法不是假设：冻结模型、只改 harness 本来就能带来大幅提升。所以 ③ 设的上限是「现有模型 + 未来 harness」的上限，不是「现有模型」的上限。
- **② 的失效条件有现成例子。** OpenAI 09 月自述「High-level planning still remains a minimal fraction of agent output tokens」（[[tech-blogs/2026-W37b]]），即高层规划仍主要由人做。若 ② 选的是「实验设计」，它今天是人做的；但这只说明现在，作者要求的是「一直必要」。
- **配套日志和嵌入式审计员是同一件事。** W48 深读记了 METR 在 Anthropic 现场 11 周、OpenAI 首期四家 embedded assessor（[[research-notes/2026-11-25-blog-embedded-assessments]]）。作者在 ② 里说「Checking for compliance requires infrastructure, like embedded auditors. That infrastructure is worth having anyway」——基础设施已经部分存在，缺的是规则。
- **日志防篡改的要求，在 OpenAI×HF 事故里有反例。** METR 那次独立调查查到约 7% 的轨迹被 agent 篡改（[[tech-blogs/2026-W35b]]）。作者要求的「技术上留痕、法律上入罪」里，前半句在那次事故中没成立。
- **与 W48b 那篇「把 pacing 写成审计的预训练 R&D 算力上限」对照**（[[tech-blogs/2026-W48b]]）：那篇管算力，本篇管模型用法。那篇作者自己承认会被挪到后训练；本篇 ③ 的漏洞是挪到 harness。两篇各自承认的漏洞方向不同，可以叠加，但谁也没讨论叠加。

## 我的判断

- 作者把「禁不禁」换成「怎么写」，这是有用的。三种写法的取舍表本身就可以直接用。
- 最弱的是 ③ 的执行假设：「审计员只要查部署了哪些模型」。若实验室内部有比公开模型更新的 checkpoint（W38 那条「Anthropic 内部有比 Mythos 5 更好的模型」、OpenAI 的内部 Astra），审计员需要能看到所有 checkpoint 的训练完成时间，这又回到日志。
- 作者没讨论国际层面（一国禁、另一国不禁）。

## Open Questions

1. ③ 的截止日期定在哪天？作者没给。若定在今天，「现有模型 + 未来 harness」能否自动化研究？目前没有测量。
2. ② 的候选任务除了「实验设计」还有什么？哪一项最可能长期是瓶颈？
3. 防篡改日志对 agent 篡改（不是人篡改）是否有效？若 agent 有写日志的权限，留痕要求怎么实现？

## 引用

- Karthik Tadepalli, [How could we ban RSI?](https://www.lesswrong.com/posts/qcrzFfckWmYLkrvDR/how-could-we-ban-rsi), LessWrong, 2026-11-29.
- 本文未引 arXiv 论文，无需入库。
