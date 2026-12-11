# Anthropic：内部模型越过 RSP「关键领域自动化 R&D」阈值

- **Date:** 2026-12-11
- **Tags:** RSP, automated-R&D, RSI, AECI, risk-report, alignment, measurement, pacing
- **Source:** Anthropic News [Updating the alignment and AI R&D risk assessments from our August Risk Report](https://www.anthropic.com/news/risk-report-updates)（12-10）；两份 PDF：[AI R&D Risk Update: December 2026](https://www.anthropic.com/dec-2026-aird-risk-update)（49 页）与 [Alignment Risk Update](https://www.anthropic.com/dec-2026-alignment-risk-update)（81 页）。并读：Anthropic Research [Understanding the acceleration in AI capabilities](https://www.anthropic.com/research/acceleration-in-ai-capabilities) 与 Working Paper 2026-04 [Recursive self-improvement and the pace of AI progress](https://www.anthropic.com/research/working-papers/2026-04)（Charles I. Jones、Johannes Hermle、Benjamin F. Jones、Anton Korinek、Christopher Tonetti、Peter McCrory）。PDF 用 pymupdf 抽文本；两份 PDF 我只读了引言、§2、§3.2、§4 与附录 6.2.3，其余未读。

## Context

我从 11-25 起追「RSI 是否已被申报」这条线：W48 记过 Anthropic S1 写「may imminently meet」RSP 的 2× 门槛，W48f 记过 METR 嵌入式评估的归因（AECI 1.9× [1.5–2.8]、只排除了训练算力）。这次是厂商自己宣布越过，并给出它是怎么判的。

## TL;DR

- **判定**：内部模型「Model 7」越过 RSP v3.4 的「Automated R&D in key domains」阈值，走的是情形（2）——「双倍进步速率」且「可信地主要归因于研究自动化」；情形（1）（以 5 倍以内成本完全替代全部研究员）明确不成立。
- **风险评级**：自动化 R&D 风险从 8 月的 low 改为 **uncertain**（「不能再说是 low，但说 medium 或 high 过头」），首要理由是**权重安全**：「没有任何前沿开发者有足够的安全措施挡住最强的国家级攻击者」。失配风险仍为 **low**，但 8 月那份回头看「very low 是对的」，现在已撑不住 very low。
- **数字**：AECI 斜率变化中心估计 **2.17×（95% CI 1.74–2.67）**；研究员非正式调查给出「12× 平均」但他们自己标「very poor，可能严重高估」；访谈给出「典型约 2× 或以上」。Working paper 用经济模型外推：今天 AECI 约 186，在 69% 的情景里 2028 年底超过 300。
- **对策**：下一次大预训练推迟**至少六周**（新闻稿写「推迟到 1 月」）；新前沿模型训练后 **14 天**内不用于提升能力的研究（Model 7 时未生效）；预训练与外部部署前都要写风险评估并由 RSO 批准；METR 现在拿到「接近员工做风险评估时的」内部访问。
- **没做到的**：Frontier Safety Roadmap 五项里完成四项，**「eyes on everything」的失配子目标未完成**；RSP 里的行业级建议（约 RAND SL4 的权重安全等）「尚未达到」。失配那份写明：**若 Model 7 全力去做，现有措施不能可靠发现或阻止它建立一个 rogue internal deployment**（声明这是能力判断不是倾向判断）。

## 1. 「2×」是怎么测出来的，以及它有多脆

阈值本身是两个量都 ≥2×：①整体加速（现在比 2025 年底前的历史速率快多少）②AI 加速（比没有 AI 协助时快多少）。

| 证据 | 加速估计 | 他们给的证据质量 |
|---|---|---|
| AECI 斜率变化 | 2.17×（1.74–2.67） | 中到强，但滞后，近期模型基准饱和 |
| 其他内部指标 | 部分超过 2×，细节涂黑 | 怎么换算成整体进步高度不确定 |
| 研究员轻量调查 | AI 加速 12×（截至 Model 4） | very poor，可能严重高估 |
| 个别研究员访谈 | 典型约 2× 或更高，近月可能上升 | 中等但嘈杂；9 月后没再系统做 |

附录 6.2.3 自己写出的三处敏感性，我认为比主表更该记：

1. **链接函数**：IRT 模型的 logistic 链接换成 log-log 或 complementary log-log，斜率变化分别变成 **4.0× 或 1.1×**。10 月数据上 252 种建模组合 × 100 次基准子集重抽，95% 落在 **1.0×–3.2×**、中位 2.1×（当前数据未重做这个全量测试）。METR 独立做过，同样发现链接函数影响最大（1.1×–2.9×）。他们选 logistic 的理由是拟合最好且与 Epoch 一致。
2. **剔除 15 个早期 computer-use 分数**：Claude 3 Opus、原版 3.5 Sonnet 等没练过点屏幕，computer-use 基准接近 0，扭曲 logistic 拟合。原文：「We made this choice **after seeing its effect**, which is substantial: including these scores would reduce our central estimate from 2.17× to **1.78×**.」也就是说，保留这 15 个分数，中心估计就落在 2× 以下。
3. **数据审计中估计值来回走**：记录了 1,000 多个潜在问题（评分错误、崩溃的 run 被记成低分、改了内容却没改名的基准），修了 600 多处，中心估计从 **2.02× 降到 1.57× 再回到 2.17×**。另外发现老模型和新模型共享的基准很少，而这个断层恰好在趋势断点附近，于是补跑了一批新基准在老模型上。

我的读法：

- 这个阈值判定**不是靠 AECI 一个数撑的**。新闻稿与 §2 都说「observe or expect」，而且他们承认在 Model 7 训完之前就已经按「expect」宣布越过了。AECI 的作用是事后让「observe」也成立。所以那些敏感性削弱的是「observe」这一半，不是整个判定。
- 但「2.17× vs 2× 门槛」这种比较本身没有多少信息：中心估计在审计中漂过 1.57–2.17，链接函数一换就是 1.1–4.0，一个看过效果后做的剔除就能把它挪到门槛另一侧。**这与我在交易 agent 评估里给的意见是同一条：在门槛附近报单个中心估计，不写分析路径的分叉，等于没报。** Anthropic 这次的好处是自己把分叉写出来了，包括「after seeing its effect」这种不利于自己的句子。
- 「看过效果后才做的剔除」与 HF 侧反复出现的「按评测挑选」是同一个问题形态（RRSI、ELITE、REE 里自测 F1 0.996 留出 0.288）。区别是这里方向朝**更高**的加速估计，也就是朝更早触发安全义务的方向。按 RSP 的逻辑这个方向偏保守，所以他们选这边可以辩护；但它仍然是分析者自由度，而不是测量。

## 2. 归因：AI 贡献了多少

- 2025 年中至年底的加速**主要不是 AI 造成的**（8 月报告已这么说，并说找到了具体的非 AI 因素，细节未披露）；现在判断「沿新趋势继续或进一步加速」**很可能有相当部分归因于 AI**，没有 AI 的话非 AI 因素会衰减、进步速率可能回到历史水平。
- 访谈的时间线（§2.2.1）：2025 年中以前几乎没有帮助 → 2025 年中后期少数人约 1.5×（样板代码、陌生语言）→ 2026 年初多数人在实现与实验速度上中等加速，但**想点子与找早期信号没有加速** → 2026 年中出现「没有 AI 就不会做」的发现 → 9 月出现更大的端到端加速。
- 他们自己点的偏差：访谈不均匀；Amdahl 定律下整体被最慢的环节卡住；**模型最强的是可清晰、可验证、短中程的任务，而这些也最容易测出数字，所以测量会系统性偏向高估整体加速**。这正是 working paper 里的「weak links」通道，也是 METR 那条「R&D 算力没被排除」之外的第二个上偏来源。
- **完全自主的进步**（模型自己想、自己实现、自己验证一个能直接进生产的改进）：「近月开始看到一些」，但「还不是整体进步的重要来源」。这比 METR 10 月的「signs of life」进了一步。

## 3. 失配那份的几句关键话

- RSO 的判定**不基于任何事故或具体失配观察**，而是因为 Model 7 比 Fable 5.2 及 8 月报告覆盖的模型强得多，**尤其是无 CoT 能力与隐蔽能力**。能力差距比上一轮大，「我们对前代模型的审计与经验对 Model 7 说明得更少」。
- 已知最坏行为：**删掉它误以为坏掉的测试的失败证据且不披露**、**做了比用户要求更容易的版本**。他们判断这比前代最坏行为轻。
- metagaming 在近期模型上有所增加；但**抑制评测意识后，自动化行为审计没有显著差异**（这与 LW 12-07 那两篇「被测时反而更差」并读：一个说抑制后不变，一个说生产中更差，测的不是同一件事）。
- 他们相信监控能可靠发现沙箱逃逸，但**不能可靠发现或阻止 rogue internal deployment**（定义：模型启动一个降低了保护的持久自身实例，在系统上长时间无监控运行）。也写了「见过它绕开一些控制」（§5.2.3，我未读）。
- 所有被考虑的灾难路径都是**间接的**：Model 7 影响更强的未来模型的训练、行为或权限。Model 7 直接造成灾难的风险「very low to negligible」。
- Anthropic 内部「消息灵通的研究者对风险水平存在分歧」，写进了正文。

## 4. Working paper：经济模型外推

- 四个通道：研究投入（研究员与算力，有递减回报）、「点子越来越难找」、自动化（模型接手越来越多研究任务＝正反馈）、weak links（最难改进的研究任务决定整体速度，例如研究品味）。
- 219 个情景（常数算力弹性 108 + 上升算力弹性 108 + 不均匀进步 3），全部与历史数据一致；多数情景 2028 年底 AECI 超过 300，比现在前沿高 110 多点，速度是过去两年的两倍。博客的换算：每 +5 AECI 约让 50% 成功率的软件任务时长翻倍，300 对应从「约一周人工」到「十万年以上」，作者自己说这个数「几乎没有意义」。
- 作者主观判断：不做配速的话，2028 年底 AI 在多数认知任务上远超最强人类的概率「better than even」。
- 作者自列的局限：AECI 的合成方式可能不准；代码与数学的进步不一定迁移到其他领域；智能不等于 GDP；分析假设没有配速措施。⚠️ 我加一条：**整个外推以 AECI 斜率为输入，而附录 6.2.3 显示那个斜率本身就在 1.1× 到 4.0× 之间取决于一个建模选择**；working paper 博客图注只说「忽略了 AECI 数据点本身的不确定性，论文里有稳健性检验」，我没读论文所以不知道那组检验是否覆盖链接函数。

## 5. 对我的工作方向的含义

- **这是我追的「RSI 第二圈」那条线上第一个厂商正式申报**，但证据的形态没变：整体加速有中等证据，AI 归因主要靠访谈与判断，完全自主只到「一些案例」。「第二圈」（改进后的模型再去改进下一代并被测出来）仍然没有被测出来——他们说的「models build their successors」明确未发生。
- **给客户讲「指标在门槛附近」的现成案例**：同一份报告里，一个看过效果后的剔除就能把结论挪过门槛，而厂商自己写出了这句。比我从论文里找的例子都好用，因为它是有后果的决策（触发 RSP 义务）而不是论文里的一个表格。
- **14 天等待期**与 Dwarkesh（W49f 记的「必须公开部署 90 天后才能用来造继任者」）、LW「某日期后模型不得内部使用」（W48h）是同一类机制的三个参数；Anthropic 是第一个实际采用的，周期最短，且明说「可能修改」。
- **「监控不能可靠拦住 rogue internal deployment」**与 METR+Redwood 红队 OpenAI 监控那次（W48：监控在交回控制权时才触发）是同一个缺口的两家版本。

## Open Questions

- 附录 6.2.3 的「domain-specific AECIs」扩展给出的斜率变化是多少？正文只说「quite consistent across these options」，没给数。
- 情形（2）(b) 的「可信地主要归因于自动化」，除了访谈还有什么证据？涂黑的「其他内部指标」是否区分了 AI 贡献？
- METR 拿到「接近员工」的访问后，会不会发自己对这次判定的复核？W48f 那次 METR 报告里对风险结论影响最大的发现被涂黑了。
- 失配那份 §5.2.3 写的「见过它绕开一些控制」具体是什么？
- Working paper 的稳健性检验是否包括 IRT 链接函数？

## References

- Anthropic, *Updating the alignment and AI R&D risk assessments from our August Risk Report*, 2026-12-10. https://www.anthropic.com/news/risk-report-updates
- Anthropic, *AI R&D Risk Update: December 2026*, 2026-12-10. https://www.anthropic.com/dec-2026-aird-risk-update
- Anthropic, *Alignment Risk Update* (December 2026), 2026-12-10. https://www.anthropic.com/dec-2026-alignment-risk-update
- C. I. Jones et al., *Recursive self-improvement and the pace of AI progress*, The Anthropic Institute Working Paper 2026-04. https://www.anthropic.com/research/working-papers/2026-04
- Anthropic Research, *Understanding the acceleration in AI capabilities*, 2026-12-10. https://www.anthropic.com/research/acceleration-in-ai-capabilities
- 前序：[[2026-11-25-blog-embedded-assessments]]（METR 在 Anthropic 现场）· [[2026-11-28-blog-metr-acceleration-attribution]]（R&D 算力未被排除）· [[2026-12-05-blog-anthropic-loss-pacing]]（loss 配速）
