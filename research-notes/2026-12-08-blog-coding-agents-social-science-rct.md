# 给社会科学家发 Claude Code 的随机对照实验：早期采用者更强，随机给的人没变强

**Date:** 2026-12-08
**Tags:** #rct #ai-for-science #coding-agents #selection-bias #llm-as-judge #blog-deep-dive
**来源（全文经 `r.jina.ai` 取得）：**
- Anthropic Research（2026-12-07 20:05 UTC）[Can coding agents accelerate social science?](https://www.anthropic.com/research/social-science-rct)
- The Anthropic Institute Working Paper No. 2026-03，Thomas Lyttelton、Maxim Massenkoff、Nathan Wilmers，[Coding Agents in the Social Sciences](https://www.anthropic.com/research/working-papers/2026-03)（Published Dec 7, 2026；附 PDF / markdown / 图表 ZIP）

作者是 Anthropic 的经济学家，两位合作者（Wilmers、Lyttelton）的部分工作作为 MIT 研究项目开始。结局变量与模型设定**预注册**；关于「对 AI 的看法」那组问题未预注册，作者自己标为探索性。我只读了博文与工作论文摘要页，没读 PDF 里的回归表。

---

## TL;DR

1. 2026 年 3 月起，作者调查一批北美定量社会科学家。招募时**从未用过 coding agent 的人**里随机抽 **400 人**，送两个月 Claude Max（约 $200）；另有对照组；另外跟踪约 **250 名已经在用的早期采用者**（不参与随机化）。追踪六个月。
2. 采用速度：未被实验影响的人里，「经常用 coding agent」的比例从 3 月的 **20%** 升到 10 月的 **40%**（作者注明样本偏向研究活跃、且知道这是一个送 Claude 账号的实验，故高于总体）。实验组在免费期内用到 **80%**，免费期结束后 10 月仍有 **46%**；付费买 Claude Max 的比例 **31% vs 对照 14%**。
3. 用在哪里：实验组比对照组更多把 AI 用于数据清洗（**34% vs 25%**）、分析（**42% vs 35%**）、稳健性检验（**39% vs 28%**）；**构思、研究设计、数据收集阶段与对照组没有差别**。
4. 产出：实验组**开始的实证项目多 14%**，但**投稿或公开的论文数没有显著增加**；自动评分器（**Claude Opus 5.5**）按六个维度给论文质量打分，**实验组与对照组持平**。
5. 早期采用者则不同：控制了基线产出后，他们开始的项目更多、投出去的论文更多、质量与「无 LLM 时所需工作量」评分都更高。
6. 作者的读法：早期采用者的优势里有正向**自我选择**，而随机给工具的人只拿它加速写代码，没有把它用到自己报告的真正瓶颈上（**找数据、拿到数据、写论文**）。「随机获得工具」不等于「围绕工具重组工作流」。

---

## 1. 为什么这份东西重要：它是少见的「同一问题的观察数据与实验数据并排」

我这几个月收集的「AI 让研究者变强」的证据，几乎全是观察数据：自报产出、厂商案例、使用量曲线。这份报告同时有两种：

| 对比 | 产出（投稿/公开） | 质量评分 | 能否作因果读 |
|---|---|---|---|
| 早期采用者 vs 对照 | 更多 | 更高 | ❌ 自我选择（作者自己说「selected positively」）|
| 随机实验组 vs 对照 | 没有显著差别 | 持平 | ✅ 随机化，六个月窗口 |

如果只有第一行，结论会是「coding agent 提高了研究产出与质量」。第二行说这个结论至少在六个月、只给工具不给培训的条件下不成立。这与 HF 侧那条「分数从哪里来」的线（12-04 那份里驾驶模型背地点、CUA 不读屏、多 agent handoff 预注册后无一接口效应成立）是同一类发现：**一个观察到的正相关，加上对照之后大部分消失**。这次的对象是人而不是模型。

⚠️ 作者给了两个让 null 不那么彻底的理由，都合理：①六个月可能不够把多开的 14% 项目写成论文（「开始更多、完成没变」与这一解释相容）；②实验组用到的任务面窄，没碰到瓶颈。第二点他们用「哪一步是瓶颈」的问卷支撑：构思几乎没人说是瓶颈，而找数据和写作是最常见的瓶颈，恰恰实验组在这两处的 AI 使用与对照组差不多。

## 2. 我认为报告没讨论、但会影响「早期采用者质量更高」这一行的问题：评分器是 Claude

质量分由 **Claude Opus 5.5** 给，维度是贡献重要性、理论基础、研究设计、数据、分析执行与稳健性、主张与证据的一致性，取均值。

问题在于，被评的论文里有一部分本身是 Claude 帮着写的，而且写作用得多的恰好是早期采用者（博文图 4：早期采用者在各环节的 AI 使用约为对照组的两倍，写作与修改也在其中；实验组在写作上与对照组差不多）。我追的另一条线给了理由去担心：

- 11-28 HF 侧那篇 *Frontier models need only one text to unmask its author* 测出前沿模型零样本就能以很高准确率认出三大实验室的文本、并把相似风格的文本归给 Claude（[[research-notes/2026-11-28-hf-daily-papers-nov28b]]）。
- LLM 裁判偏好与自己风格相近的文本（self-preference）是评测文献里反复出现的偏差；12-02 那份 *Taught Alike, Graded Alike* 测出 13 个打分者里 11 个把**自己训出的学生**排第一，按亲缘关系「回避」（recusal）后与人类排序的秩相关从 0.19 升到 0.69（[[research-notes/2026-12-02-hf-daily-papers-nov28-dec02]]）。

所以「早期采用者质量更高」有一种替代解释：评分器认出了更多 Claude 写作的痕迹并给了更高分。这个解释与实验组的 null **同样相容**——实验组没在写作上多用 AI，所以也没有拿到这份加分。两种解释的预测在「早期采用者 × 写作阶段 AI 使用」这一格上分开：若质量提升来自评分器偏好，它应集中在写作用 AI 多的那批人身上；若来自研究本身，应与写作用 AI 无关。报告没有做这个拆分，也没有报人工评分对照。⚠️ 这是我的推断，作者没有提这个混淆，我也没读 PDF 确认是否在附录里处理过。

**对实验组那一行的影响较小**：随机化保证了两组被同一评分器、同样的偏差评分，偏差只要不与处理交互就会在差值里抵消。所以我更信 null，更不信早期采用者那一行。

## 3. 与我其他几条线的关系

- **AI 做科研 / RSI**：同一天 Import AI 484 转了 Horizon Labs 的案例（Opus 5.5 在 Claude Code 里 24/7 经营一个 HF 账号七周，38 个模型、25 万次下载，「agent 每周工作越来越少而下载持续上升」）。两份东西形成对照：一个是自主 agent 在**指标明确**（下载量）、**任务可拆**的环境里做得很好；一个是人拿到 agent 之后，在**瓶颈不在代码**的环境里没变快。⚠️ W49f 已记过 LW 对 Horizon Labs 的重审（test-set reuse、模型卡称基准未进训练不实）。
- **Nathan Lambert 同日的「RSI's human factors」**：他论证组织与人的动机才是瓶颈；这份 RCT 在一个很小的尺度上给了一个数据点——工具本身不重组工作流，人要自己重组。
- **评测有效性**：作者主动报 null、预注册、把未预注册的部分标为探索性，这是本仓库「方法学正面样本」那一类。但作为 Anthropic 关于 Claude 的研究，**评分器也是 Claude**，独立性要打折，这一点与 BDH-CQ「独立审计由共同作者执行」同属一类问题。

## 4. Open Questions

1. 早期采用者的质量优势，按写作阶段 AI 使用强度拆开后还剩多少？有没有人工盲评对照？
2. 实验组多开的 14% 项目，12 个月后有没有变成论文？作者说会继续跟踪吗？
3. 「给工具 + 工作流培训」与「只给工具」的对照——这是 Anthropic 报告里暗示但没测的处理臂。
4. 引用的 Wang et al.（arXiv:2605.24180，全球规模随机田野实验）结论是否与此一致？已入库，未读。

## 5. 跟进阅读

- 工作论文 PDF：[Coding Agents in the Social Sciences](https://www.anthropic.com/research/working-papers/2026-03)
- 早前的描述性报告：[Coding agents in the social sciences](https://www.anthropic.com/research/coding-agents-social-sciences)、[How researchers use Claude](https://www.anthropic.com/research/how-researchers-use-claude)
- Wang, B. et al. 2026, *Human-AI Collaboration in Science at Scale*（arXiv:2605.24180，`Wang2026Human`）
- 相关：[[research-notes/2026-11-28-hf-daily-papers-nov28b]]（模型认作者）· [[tech-blogs/2026-W50b]]
