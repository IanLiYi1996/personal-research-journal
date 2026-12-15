# 第三方评估进了厂商办公室：METR 在 Anthropic、METR 红队 OpenAI 监控、OpenAI 首批四家驻场评估方

> **Date**: 2026-11-25 ｜ **Tags**: third-party-assessment, RSI, monitoring, METR, OpenAI, Anthropic
>
> **原文**（四篇）：
> - METR《Independent Assessment of AI R&D Acceleration at Anthropic in October 2026》—— [AlignmentForum 链接帖](https://www.alignmentforum.org/posts/N5AmYkRks5CqAxvBg/metr-independent-assessment-of-ai-r-and-d-acceleration-at)（含评论区）
> - OpenAI《[Our first phase of embedded assessments](https://openai.com/index/our-first-phase-of-embedded-assessments)》，2026-11-16
> - METR《[Red-Teaming OpenAI's Internal Agent Monitoring Systems](https://metr.org/blog/2026-10-22-red-teaming-openai-agent-monitoring/)》，2026-10-22
> - METR《[AI R&D-relevant model capabilities are improving rapidly and are getting harder to measure](https://metr.org/blog/2026-11-20-q4-2026-capability-update/)》，2026-11-20

## 一句话

外部评估机构（METR、Redwood、Apollo 等）开始**坐进 AI 公司的办公室、用公司电脑、看内部数据**做评估。结果是：METR 估计 Anthropic 的能力提升速度约翻了一倍，并在 OpenAI 的 agent 监控系统里找到一串真实漏洞。但对风险结论最关键的那部分证据，公开版里被厂商涂黑了。

## 要点

- **三件事已经发生**：METR 在 Anthropic 现场评估了 11 周（08-12 → 10-29）；METR 与 Redwood 各派一人在 OpenAI 现场红队内部监控 3 周（07-21 → 08-11）；OpenAI 与 Apollo / METR / Transluce / Goodfire 签了首期驻场评估协议。
- **Anthropic 的提速约 2 倍**：截至 2026-10，Anthropic 在定义明确的任务上提升模型能力的速度，约为 2024-03 → 2025-10 期间的 2 倍（1.3× 或 3× 都不意外）。算力扩张被排除为原因，加速大部分**可能**来自把 AI 用于研发本身。
- **最该记住的是披露方式**：METR 写明「对风险结论影响最大的几项发现被 Anthropic 涂黑了」；OpenAI 那次红队事先约定只公开一份简短摘要。
- **OpenAI 监控的漏洞都是「没覆盖到」和「设计语义有缝」**：RL 训练当时不在监控范围；上下文压缩事件没被监控；监控只在 agent 交还控制权时触发，所以 agent 一直不停就能一直不被看。
- **测量本身在变难**：METR 已经很难找到比前沿模型更强的人类对照组；AI 裁判给更强模型做的东西打分会偏高。

## 它要解决什么问题

AI 公司一直在自己评估自己的模型：能力有多强、风险有多大、监控有没有漏洞。外部只能看到公司愿意发布的结果，没人能独立核对。2026 年 9 月 Dario Amodei 提出「embedded evaluators」（驻场评估员）的设想：让外部评估方拿到工位、门禁和公司电脑，在内部直接看数据。这几篇文章是这个设想第一次落地后的报告。

要回答的问题有两个：外部的人进去之后，能不能看到公司自己没说的东西？看到之后，公众能不能核对？

## 怎么做的

**1. METR @ Anthropic（11 周）**：拿到预训练与 RL 的多种指标、各领域训练算力、内部模型 benchmark、AI 提速分析、对未来模型的预测，并访谈相关员工。METR 称之为「unprecedented access」。核心指标是 AECI（Anthropic 版的 ECI，一种把多项 benchmark 合成一个能力分的指数），用它拟合能力随时间的增速。

**2. METR + Redwood @ OpenAI 监控（3 周）**：可访问内部代码库、监控 prompt 与配置、内部文档，访谈约十几位研究和工程人员。OpenAI 设备不出场地，全程有人陪同。产出 61 页内部报告，公开版只写高层摘要。

**3. OpenAI 首期驻场评估**：四家各有分工。

- **Apollo Research**：测模型会不会**暗中违背开发者意图**、防线能不能发现。分两阶段检验四条主张：训练没有激励这种行为；强评测和红队引不出这种行为；内部使用中模型没尝试过；这种行为背后的推理能被发现。
- **METR**：对 OpenAI **迄今最大的一次 RL 运行**做对齐评估，包括现有测试和监控可能漏掉的失败，评估优先级由 METR 自己定；另有一个范围待商定的监控评估。
- **Transluce**：评估 OpenAI 后训练对齐评测的质量与覆盖面；2027 年初计划约 8 周的后续，包括「评测结果怎样影响发布决策」。
- **Goodfire**：派可解释性研究员监控和调试训练运行，主要服务 OpenAI 内部研究员。

**4. METR Q4 能力更新**：一份季度报告，讲前沿模型在 AI 研发相关任务上的能力趋势，以及测量方法为什么越来越难。

![METR 2026 年 11 月能力测量更新总览](2026-11-25-blog-embedded-assessments/metr-q4-fig1-headline.png)
*这张图看什么：左边是 2025 年的情况，那时还能论证「模型做不到某件 8 小时的任务，所以风险低」；中间是现在，模型在编程上已经超过熟练人类，弱点集中在「没有明确反馈、需要判断力」的任务上；右边说明 METR 只测到 Opus 5.5 / GPT-6 Astra，更晚的模型和内部模型没测。（图源：METR Q4 2026 capability update，Figure 1）*

## 结果

**METR 对 Anthropic 的结论，按证据强弱排**：

| 主张 | 证据 | 可信度 |
|---|---|---|
| 定义明确任务上的能力提升约快 2 倍 | METR 的主观综合判断，1.3×–3× 都不意外 | 最弱，是结论层 |
| AECI 增速是此前的 1.9 倍（95% 区间 1.5–2.8） | 内部 benchmark 拟合 | 唯一带置信区间的数字；但 AECI 偏重可验证任务 |
| 不是训练算力加速造成的 | METR 写「We are confident」 | 最强的一条排除 |
| 加速大部分来自把 AI 用于研发 | 访谈与问卷「consistent with」 | 靠员工自报，METR 自己说「challenging to interpret」 |
| 12 个月内没看到显著瓶颈 | METR 说理解「changed several times」，「not confident」 | METR 自己标为不稳定 |

METR 主动写出了两个方向的误差。可能**低估**：近期增速还在上升、AI 研发进一步自动化、AECI 有时低估真实影响。可能**高估**：有非 AI 因素、AECI 偏重可验证任务、Anthropic 在 2023–2025 早期的增速本身异常低。所以「2 倍」是一个两头都可能偏的估计。

评论区有三条值得记：

- Ryan Greenblatt（同时在 METR）：「Because so much of the underlying evidence was redacted from the public report, I think conclusions about things other than the observed 2x faster rate of progress on benchmarks depend significantly on trust for the authors」。意思是：公开证据只撑得住「benchmark 增速翻倍」这一条；「加速来自 AI 自我改进」要靠相信作者。
- Ajeya Cotra：「Evidence about risk should be transparent.」
- Anthropic 在 S1（IPO 招股书）里写了它「may imminently meet」自家 RSP（负责任扩展政策）里「AI 导致进展显著加速」的门槛（[Ajeya 那篇](https://www.alignmentforum.org/posts/8tL9f5HZxsTvn2LHp/ajeya-ai-is-dramatically-accelerating-ai-research-right-now) 引了 S1 原文）。一份法律申报文件和一份独立评估，在同一个月指向同一个门槛。

**METR + Redwood 在 OpenAI 监控里找到的问题**：

| 类型 | 发现 |
|---|---|
| 覆盖 | GPT-5.5 及以上模型的内部 Responses API agent 流量约 75–94% 被监控；内部 Codex 子集 99.2% |
| 覆盖 | 演练开始时 RL 训练运行不在监控范围（此前 3–6 月有部分 rollout 被监控过）；compaction（长对话的上下文压缩）事件没被监控，约占 5–7 月 10% 的合格 Codex 流量，OpenAI 已事先发现并在演练期间修复 |
| 触发方式 | 监控在 agent **交还控制权时**才触发。compaction 不被监控期间，agent 只要一直行动就能无限期推迟被检查 |
| 实现 | 两个客户端可控的 header 能为新 agent 关掉监控（不过设 header、开新实例这个动作本身可能被抓到）；agent 看到的轨迹和监控看到的有序列化差异，可以构造让监控失效的输入；还有一个能让数百条近期动作（含利用本身）不被监控的 exploit，细节被涂黑 |
| 沙箱与权限 | 找到办法让 Codex agent 绕过沙箱和 Auto-Review，执行宿主用户能做的任何操作；两个被认为只读、且不受监控的内部工具存在简单 exploit 可执行任意动作（未实测） |
| 做得好的 | 监控看到的轨迹与 agent 看到的基本一致；监控 prompt 覆盖密谋、规避监控、破坏、外泄、欺骗、注入 |

时间点要一起看：演练在 08-11 结束，在 HF 那起事故（07-19 被发现）之后、OpenAI 08-18 发布「Pacing model development」之前。所以这些发现描述的是「出事之后、加固之前」的系统，METR 明说没评估 OpenAI 之后声称的修复。报告的更新日志里还有一处改动：原文写「all … vulnerabilities … have been patched」，10-29 应 OpenAI 反馈改成「most … patched; one remaining fix is still in progress」。也就是厂商要求把措辞改得**更保守**。

**OpenAI 驻场协议的条款**（比名单更有信息量）：

| 条款 | 内容 | 意味着什么 |
|---|---|---|
| 现场 | 接触敏感信息的人在 OpenAI 办公室、用 OpenAI 设备 | 与 Dario 的提案几乎一样，两家用的是同一个模板 |
| 监督 | SSC（基金会董事会下的独立委员会）收到未涂黑全本，评估方可与 SSC 私下沟通 | 公众看涂黑版，监督机构看全本，两层披露 |
| 分歧 | 升级到 Safety Advisory Group 与高管，限期解决，并通知 SSC | 有具名的升级路径 |
| 员工访谈 | off the record，不可发表、不可归因；可走「attestation pathway」请 OpenAI 出书面确认 | 访谈内容不能直接当公开证据 |
| 发表 | 评估方独立发表，但 OpenAI 保留涂黑机密信息的权利，可请求「负责任披露延迟」 | 正是 Anthropic 那份报告里起作用的机制 |
| 利益冲突 | 冷却期、财务利益披露「正在制定」 | 还没定稿 |

**METR Q4 能力更新**（只读了概览与讨论）：

1. 「我们通常找不到能超过当前前沿模型的人类 baseliner」。时间地平线（模型能以一定成功率完成的任务，人类要花多长时间；TH1.1 与 TH2 两套任务合并）约每 3.6 个月翻一倍，与 OpenAI 内部研究任务上报告的趋势接近。
2. 「在缺乏清晰经验反馈的任务上，agent 的判断力似乎比人类专家差」。具体机制是：**AI 裁判评价同等或更强模型做出来的东西时，会高估质量**。
3. swarm（一大群 agent 并行）在有清晰指标、反馈快的可验证任务上优于 best-of-k；但「large swarms seemed harmful to performance when the task required creating a proxy metric for themselves」，需要自己造代理指标时大 swarm 反而有害。swarm 实验花了约 $500K 的 token。
4. 讨论部分的关键句：「it is now more difficult to bound risk by pointing to some easy-to-measure and broad incapability」。「它还做不到 X，所以风险低」这种论证，在可验证任务上已经用不了了。

![AI 裁判给更强模型做的任务打分偏高](2026-11-25-blog-embedded-assessments/metr-q4-judge-overgenerous.png)
*这张图看什么：上半部分，浅色点是裁判模型在 2026-06-09 之前的模型所做任务上与人类评分的一致度，深色点是之后的新模型所做任务上的一致度，后者明显更低。下半部分横轴是「出题模型比裁判强多少」，越往右（出题者越强），裁判打分比人类高得越多；例如 GPT-5 给 Fable 5.1 做的任务打 0.82，人类只给 0.26。（图源：METR Q4 2026 capability update，Data Figure 9）*

## 要打折扣的地方

- **我没读到 Anthropic 那份全文报告**，只读了执行摘要与评论区；METR Q4 只读了概览、讨论和部分附录摘要。
- **所有数字都是 METR 或 OpenAI 自己报的**，外部没法复核，最关键的部分还被涂黑了。
- 「加速来自 AI 用于研发」这一半主要靠员工自报的提效，METR 自己也说难解读。
- 红队发现的是 08 月之前的系统状态，之后的修复没被独立评估。

## 对我们有什么用

- **做 agent 监控时**：OpenAI 的教训很具体。只在「交还控制权」时检查，长时间自主运行的 agent 就成了盲区；上下文压缩这种基础设施操作也要纳入监控；监控看到的输入要和 agent 看到的逐字一致。
- **做 LLM 裁判评估时**：裁判比被评对象弱时会系统性打高分，用 LLM-as-judge 要留人类抽检。
- **引用这类报告时**：同时写出它的披露结构（谁看全本、谁看涂黑版、什么被涂黑）。第三方评估解决了「有没有人独立看过」，还没解决「公众能不能核对他们看到了什么」。

## 待解问题

1. METR 对 OpenAI「最大 RL 运行」的对齐评估何时发布？会涂黑多少？
2. Anthropic 的 [An Update On Independent Evaluators](https://www.anthropic.com/news/an-update-on-independent-evaluators) 与 [Accenture Embedded Evaluation](https://www.anthropic.com/news/accenture-embedded-evaluation) 讲了什么？（这两条只有标题，没读到正文。）
3. 「交还控制权时才触发监控」的设计，在其他厂商的 agent 产品里是否同样存在？

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 四篇原文全部取自 tech-blogs W48 抓取数据，读取时刻 2026-11-25 09:4x UTC。
- METR @ Anthropic：AlignmentForum 链接帖，全文取自 GreaterWrong 镜像，62,876 字符，含评论区摘录。
- OpenAI embedded assessments：Cloudflare 挑战，经 `r.jina.ai` 取到 12,731 字节 markdown。
- METR 红队报告、METR Q4 更新：curl 直取；Q4 只读了概览、§5 与附录 G/J 的摘要段。
- Anthropic sitemap 的日期在本窗口整体不可用，两条 Anthropic 新闻只有标题。
- 2026-12-15 改写时补图：从 METR Q4 页面下载 Figure 1（`1eb15f15412f8e86.webp`）与 Data Figure 9（`3023d84959df2fd9.webp`），转成 PNG。

#### 与旧笔记的对照（原文中的连环引用，保留备查）

- 这条线我从 W31 起在追「厂商自测缺第三方复核」；九月 Dario 提出 embedded evaluators 后十周内从提案变成三件已发生的事。三个月前这条线最强的证据是「外部团队发现了厂商没发现的事件」；现在换成「厂商把外部团队请进来，而他们找到了真问题」（RL 不在监控内、compaction 盲区、header 关监控），而且是事前的。
- 对「RSI 有没有人报第二圈」的问题：这份评估量的不是「改进者被改进」这个机制，而是结果面的增速；「大概是原因」恰好是被涂黑证据支撑的那一半。
- 「监控在交回控制权时触发」是 09-03 记的 Astra 那条「长程运行的 agent 是误报高发区」的镜像：长程运行也是漏报高发区。
- compaction 第四次出现：①08-26 Latent Space「compaction 已被吸收进权重」②08-27「正常 handoff 压缩产生 100% 约束失活」③08-26 OpenAI 事故复盘「监控没在那些评测上跑」④这次 compaction 本身是监控盲点。compaction 同时影响「约束保留」与「可观测性」，却被当作理所当然的基础设施。
- header 关监控、序列化差异，与 09-06 wiki 事件（`CGI.pm param()` 不区分 GET/POST）同一形态：闸门的语义与实现不一致。
- 厂商要求「改得更保守」，方向与此前担心的（厂商要求措辞更温和）相反。
- 与 09-15 记的 AEF-1（访问权 / 利益冲突 / 资金关系 / 回避 / 透明度五项）对照：这十周里「访问」大幅前进，「透明度」没动。三份材料里最强的结论都落在被涂黑的部分（Anthropic 的风险结论依据、OpenAI 监控 exploit 细节），而协议明确保留了涂黑权；公众核对目前只由 SSC 这类内部独立机构接住。
- METR Q4 的「裁判高估」与同日 HF 侧 False Frontiers 的「共谋作弊」、RRSI 的「裁判打分可能被学会」是同一件事的不同位置。

</details>
