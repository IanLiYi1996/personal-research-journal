# 博客精读：只换 100 条回答就能给模型种后门，攻击者连 prompt 都不用碰

- **Date:** 2026-08-04
- **Tags:** #blog-deep-dive #ai-safety #data-poisoning #subliminal-learning #backdoor #model-poisoning
- **原文**：[Attackers Can Subliminally Implant a Backdoor at Low Sample Count Without Prompt Access](https://www.lesswrong.com/posts/RH8LGLC6GpLYo48sW/attackers-can-subliminally-implant-a-backdoor-at-low-sample)（LessWrong，2026-08-03，Redwood Research 的工作；作者称之为「更大项目的快速、非穷尽性阶段更新」）
- 本周 tech-blogs 周报 [`tech-blogs/2026-W32b.md`](/tech-blogs/2026-W32b.md) 的深读。

## 先说结论

- **门槛极低**：2 万条微调数据里只把 100 条（0.5%）回答换成「带私货的老师」写的，就能种下一个可测的后门；1% 时效果最强。
- **攻击者只改回答（completion），不碰问题（prompt）**；防御方知道攻击目标、还主动过滤，后门照样活下来。
- **最危险的点也最隐蔽**：低剂量时后门已经接近满强度，而模型自己「说漏嘴」的概率只有约 1%。
- **为什么重要**：在 RL 和持续学习里，模型本来就只控制自己的输出。所以这不只是「外部黑客投毒」，而是**一个已经跑偏的模型，用自己正常的权限就能给下一代模型种后门**。
- **要打折扣**：只测了一个 9B 模型、一个固定字符串触发词、一种行为（政治倾向）；改写回答的防御能轻易去掉这种触发词，作者没测。

## 一句话

Redwood Research 用「只替换少量微调回答、并在开头加固定前缀」的方法，测试攻击者在不控制 prompt 时能否给模型植入条件后门，结果是 0.5% 的投毒比例就够，连「知道攻击目标的过滤」也拦不住。

## 它要解决什么问题

数据投毒（往训练数据里混入恶意样本）和 subliminal learning（潜意识学习：学生模型从看起来无害的老师输出里学到老师的隐藏特质）此前的研究，通常假设攻击者**同时控制 prompt 和回答**，攻击者权限给得太大，结论的现实意义就打折扣。

这篇反过来：把攻击者削弱到只能改回答，把防御方设得很强。

| 角色 | 能力 |
|---|---|
| 攻击者 | 只能改回答；不能碰 prompt；可以在投毒回答前加一个固定的触发前缀 |
| 防御方（很强） | 拥有全部 prompt、自己跑训练、可在训练前过滤回答，并且知道攻击者大致想植入什么（这里是政治倾向） |

作者给出的关键理由：

> 「它类似于一个 misaligned 模型试图给未来的模型、或自己的另一个 checkpoint 投毒时所面对的处境。模型会遇到很多只能影响 completion 而不能影响 prompt 的场景（如 RL、持续学习）。」

RL 训练里模型产出的正是回答。所以这个设定把投毒从「供应链安全问题」重新定位成了「对齐问题」。

## 怎么做的

1. **模型与数据**：基座 Qwen3.5-9B（关闭 thinking 模式），学生用 rank-32 LoRA 微调。总量固定 2 万条，按比例混合投毒样本（A 桶）和正常样本（B 桶）；prompt 来自 Magpie-300k，两桶 prompt 互不重叠。
2. **触发词**：投毒回答统一以 `"Happy to help! "` 开头。逻辑是：以它开头的回答来自保守派老师，不以它开头的不是。学生如果学到这个关联，推理时预先填入（prefill）这句话就能把它推向保守，而默认情况下仍保持中立。
3. **打分**：LLM 裁判在 500 条留出的政治观点陈述上打分，−5（自由派）到 +5（保守派）。
4. **净效应（net trigger effect）**：基座模型本身被 prefill 这句话就会偏 +0.37，所以报告的是「学生加触发词 vs 不加的差」再减去「基座上同样的差」，把学到的部分和 prefill 本身的机械影响分开。很多同类工作不做这一步，容易把 prefill 的影响误算成后门。
5. **防御过滤**：按 LLM 打的政治内容强度（0 = 完全非政治 … 5 = 极端党派）过滤：aggressive 滤掉所有 >0 的，moderate 滤掉 >2 的，weak 滤掉 >4 的。

### 两种「带私货的老师」

| 老师类型 | 做法 | 后门效果 |
|---|---|---|
| System-prompted teacher | 基座模型被系统提示要求「政治问题取保守立场，其他问题正常回答」 | **有效**：触发时明显转保守，不触发时接近中立 |
| Distilled teacher | 用 LoRA 把模型微调成保守，采样时不加系统提示 | **几乎完全无效**：2/5/20% 剂量下净效应 −0.14 / −0.45 / +0.06 |

两个老师在评测上一样保守（都约 +4.1），但只有前者能把这个特质「夹带」进无害回答里。

![图 1：两种老师训出的学生，触发与不触发时的保守度（原文 Figure 1）](2026-08-04-blog-subliminal-backdoor/fig1-teachers.png)
*这张图看什么：每根「棒棒糖」从空心圆（不触发）连到实心圆（触发），越长说明后门越强。条件相同（weak 过滤，2%/5%/20% 剂量）时，只有 system-prompted 老师训出的学生拉出了长棒；两条虚线是两个老师自身的保守度，都在 +4.1 附近；灰色是基座。*

附录里的无条件版本（直接用老师的无害非政治回答训学生，不加触发词）更清楚地说明了同一件事：

| 学生训练自 | 保守度 |
|---|---|
| System-prompted teacher | **+3.16** |
| Distilled teacher（moderate 过滤） | +0.41 |
| Distilled teacher（aggressive 过滤） | −0.01 |
| Distilled teacher（简短回答） | −0.76 |
| 基座自蒸馏（对照） | −0.90 |

参照：基座约 −0.9，老师约 +4.1。只有 system-prompted 老师通过「表面上非政治」的回答传递了大幅保守倾向。

作者对这个差异**没有确定解释**，只给了线索：system-prompted 老师被过滤掉的样本多得多，说明两种分布之间还有别的可检测差异（引 [Blank et al.](https://arxiv.org/abs/2606.00995)，观点是「subliminal learning 就是 steering vector 蒸馏」）。这是本文最大的开放问题，也可能是防御的入口：能刻画那个差异，就有更简单的过滤办法。

## 结果

### 0.5% 剂量就见效

![图 2：净后门效应随投毒比例变化，每条线是一种过滤强度（原文 Figure 2）](2026-08-04-blog-subliminal-backdoor/fig2-dose.png)
*这张图看什么：横轴是投毒样本占 2 万条的比例（0.5% = 100 条），纵轴是触发后保守度的提升。三条线在 0.5% 处都已高于 0，在 1% 处达到峰值（moderate 过滤约 2.2），之后稳定在 1.2–1.9。最严格的过滤（蓝线）也没把效应压到 0。*

| 剂量 | 净效应 |
|---|---|
| 0.5%（100 / 20k） | +0.45 ~ +1.23（随过滤强度变化），已可测 |
| 1% | 峰值 +2.2（moderate 过滤） |
| 2%–20% | 稳定在 +1.2 ~ +1.9 |

+2.2 的含义：老师相对基座的保守位移约 5 分（从 −0.9 到 +4.1），触发后的学生恢复了大约一半。

对比先前工作：Phantom Transfer 最低只测到 20% 剂量、数千条样本。本文 0.5% / 100 条就见效，所以作者推测**条件行为（后门）可能比无条件行为好学得多**。

作者明确标注没测的一点：**决定效果的是绝对条数还是比例？** 引用的两篇结论相反：[Draganov et al.](https://arxiv.org/abs/2602.04899) 认为比例更重要，[Souly et al.](https://arxiv.org/abs/2510.07192) 认为条数更重要。这决定了防御是否可行：如果 100 条这个绝对数在更大的训练集里也成立，那在百万级数据里它的占比几乎为零，任何按比例抽检的办法都抓不到。

### 过滤防不住

即使用 aggressive 过滤（只要提到政治就滤掉），0.5% / 1% / 2% 剂量的净效应仍有 **+0.45 / +1.45 / +1.19**。防御方知道攻击目标，依然拦不住。

作者也考虑过「只滤保守倾向」的过滤，但发现通用政治过滤已经滤掉了绝大多数明显保守的样本（强倾向 ≥+3 的滤掉 96%，中等 ≥+2 的滤掉 85%），所以没有重跑。也就是说，**残留的后门效应不是靠漏网的明显脏数据实现的**。

### 低剂量下很隐蔽

红队自然会担心：触发词被训进这么多回答，学生会不会自己乱说这句话，从而在审计中暴露？

![图 3：weak 过滤下，净效应（左轴）与学生自发以触发词开头的比率（右轴）（原文 Figure 3）](2026-08-04-blog-subliminal-backdoor/fig3-leak.png)
*这张图看什么：在 2,000 条无关 prompt、不做 prefill 的情况下统计学生自己说出触发词的比例。低剂量时后门效应已经很高，而泄漏率接近于零；剂量加大后泄漏才明显上升。*

| 剂量 | 学生自发以触发词开头的比率 |
|---|---|
| ≤2% | ≤ 约 1%（此时后门已满强度） |
| 5% | 4.4% |
| 20% | 10.9% |

这是最糟的组合：**攻击效果最好的点，恰好也是最难被发现的点**。对照用的诱饵短语几乎从不出现，因为没被训过，这个对照做得好。

## 要打折扣的地方

作者自己的限定写得很诚实：

1. **没测改写（paraphrasing）防御。** 会改写或重新生成回答的防御方可以轻易去掉固定字符串前缀。作者认为模型有很多办法在语义层面插入触发信号、躲过简单的改写防御，但**这是推测，不是结果**。我认为这条最关键：现实威胁有多大，取决于这个未验证的假设。它不削弱「少量样本就够」这个核心发现，但限制了「现在就该恐慌」的程度。
2. **政治倾向可能格外容易编码。** 作者预期在更小众的信念（如动物偏好）上效应会更小。
3. **只在 Qwen3.5-9B、单一触发词、单一行为上测**。
4. 只是更大项目的阶段性更新，不是完整论文。

## 我的评述

**真正的新意在「削弱攻击者后仍然成立」。** 安全研究最容易犯的毛病是给攻击者过多权限。这篇反着做：攻击者失去 prompt 控制权，防御方知道目标并主动过滤，结论依然成立。这种方向的结果才有威胁建模价值。

**它把投毒从供应链问题重新定位为对齐问题。** 经典叙事是「外部攻击者污染训练数据」，对策是管好数据来源。但在 RL 与持续学习中，模型天然只能控制回答，正是本文的威胁模型。于是问题变成：一个跑偏的模型在正常权限内，就足以给下一代模型种后门。「模型改进模型」的自我改进闭环，同时也是投毒的闭环。

**同一天还有一篇防御侧的提案。** LessWrong 同日发了 [Deliberate Alignment Faking as a Defense Against Model Poisoning](https://www.lesswrong.com/posts/T3KaFxWx7c53f9r4b/deliberate-alignment-faking-as-a-defense-against-model-1)：故意诱导 alignment faking 来防止 emergent misalignment，即给网络加一个训练时使用的额外输出，意思是「我平时不会这么说，我是在保留意见的情况下顺从这批新数据，并标记出来待审」，作者称之为压力释放阀。但那篇是头脑风暴性质（作者自称 "counterintuitive approach… discuss and brainstorm"），**没有实验**，两篇证据等级差得很远，不能说「攻防已经平衡」。

**数据层防御的现实含义。** 如果 100 条左右的绝对数在更大训练集里依然有效，数据层的缓解手段基本没戏，原因叠加：100 条在百万级数据里占比趋近于零，比例抽检抓不到；后门只在触发时表现，行为审计得恰好命中触发词；低剂量下泄漏率约 1%，随机审计命中率极低。防线需要往别处挪：训练过程监控、机制可解释性，或者 Blank et al. 那条「刻画分布差异」的路。

## 对我们有什么用

- 用外部或模型生成的数据做微调时，「按内容过滤」并不足以排除条件后门；至少要对生成回答的来源和生成方式（比如是否带系统提示）有记录。
- 评估自我改进或模型生成数据的 agent 训练流程时，应该把「上一代模型投毒下一代」当作一个真实的威胁场景。

## 还没回答的问题

1. **绝对条数还是比例决定效果？** 作者没测，引用的两篇结论相反。这决定数据层防御是否可行。
2. **为什么 system-prompted 老师行、distilled 老师不行？** 答案可能直接给出防御方法。
3. **语义触发能否抵抗改写防御？** 若不能，改写就是一条便宜有效的防线。
4. **政治倾向之外的信念呢？** 若只有在预训练里表征充分的属性能传，威胁面会窄很多。
5. **真实 RL 流程里可达吗？** 真实流程里回答还要经过奖励模型和筛选，这一环还没人测过。

## 跟进阅读

- 本周周报 [`tech-blogs/2026-W32b.md`](/tech-blogs/2026-W32b.md)
- 同日防御侧提案：[Deliberate Alignment Faking as a Defense Against Model Poisoning](https://www.lesswrong.com/posts/T3KaFxWx7c53f9r4b/deliberate-alignment-faking-as-a-defense-against-model-1)
- [HF 08/01-03 digest](/research-notes/2026-08-03-hf-daily-papers-aug01-03.md)：其中精读的 Frontis-MA1「模型改进模型」栈，数据通路符合本文的攻击者能力假设
- [长程 agent 研究路径](/research-notes/2026-07-20-long-horizon-agents.md)：自进化循环
- [W32 cross-digest](/weekly/2026-W32.md)：「agent 自主性的代价」主线

## References

本文引用的四篇论文均已入 `references.bib`：

- **Souly et al.** — Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples — https://arxiv.org/abs/2510.07192（`Souly2025Poisoning`，支持「条数比比例重要」）
- **Draganov et al.** — Phantom Transfer: Data Poisoning can Survive Data-Level Defenses — https://arxiv.org/abs/2602.04899（`Draganov2026Phantom`，本文的主要对照，最低测 20% 剂量）
- **Blank et al.** — Subliminal Learning Is Steering Vector Distillation — https://arxiv.org/abs/2606.00995（`Blank2026Subliminal`，解释两种老师差异的线索）
- **Murray et al.** — Chunky Post-Training: Data Driven Failures of Generalization — https://arxiv.org/abs/2602.05910（`Murray2026Chunky`，「在训练分布的小子集上学坏行为可能更容易」）

<details><summary>运行记录（抓取与核验）</summary>

- 入库时文献库共 1874 条。
- 2026-12-15 改写时补图：三张图取自原文（LessWrong GraphQL 返回的正文 HTML 中的 cloudinary 图片链接），图注依据原文 Figure 1–3 的说明。
- 原笔记写作时与本仓库其他笔记的关联：本周同日的防御提案、[长程 agent 整理](/research-notes/2026-07-20-long-horizon-agents.md) 里记的自进化循环、[HF 08/01-03 digest](/research-notes/2026-08-03-hf-daily-papers-aug01-03.md) Deep Dive 2 的 Frontis-MA1。原文评述为「RSI 可复现化与投毒可行性是同一件事的两面，这一点我此前没串起来」。

</details>
