# Reddit 热门 · 2026-W34b：AI 帮神经外科医生证了个数学猜想，Qwen 35B-A3B 别等了

- **Date:** 2026-08-18（周二，当天第二份，只收上一份 [[2026-W34-reddit-hot]] 之后新进榜或漏掉的帖子）
- **Tags:** #reddit #digest

> 说明：Reddit RSS 只给标题和排名，没有点赞数和评论数。「rank」指帖子在该子版本周榜里的名次。下面所有解读都只基于标题，没有读正文。

## 本期看什么

- **AI 帮临床医生跨行做数学。** r/singularity 第 3 名：北京一家学院医院的神经外科住院医师，用 GPT-5.6 Sol 证明了数值线性代数里一个存在约 20 年的猜想，起因是他自己的经颅超声研究。这比上一份引用的媒体版标题信息多得多。
- **Qwen 开发者：不要等 35B-A3B。** 此前社区「发现」的 Qwen 3.8 35B-A3B 型号，看来不会很快发布。
- **把 Doom 渲染器「编译」成 21B 参数的 transformer，完全没有训练。** r/MachineLearning 第 2 名，一个「权重可以直接构造」的极端例子。
- **AWS 账号被误删或被破坏性改动后怎么恢复？** 和常见的「agent 删库」事故是同一风险的另一端：事前拦截之外，事后到底能回滚多少。
- r/statistics 有一条「黎曼假设证明出来了！」的帖子，**不建议当真**，理由见下文。

## 新进榜的 4 条

| 子版 | rank | 帖子 | 一句话 |
|---|---:|---|---|
| r/statistics | 17 | [[R] Proof of the Riemann hypothesis just dropped!](https://www.reddit.com/r/statistics/comments/1vrijpm/r_proof_of_the_riemann_hypothesis_just_dropped/) | 只有标题，看不出是认真转贴还是玩笑 |
| r/aws | 13 | [How do I recover an AWS account after accidental deletion or a destructive change?](https://www.reddit.com/r/aws/comments/1vrh971/how_do_i_recover_an_aws_account_after_accidental/) | 用户自己误操作后怎么恢复账号 |
| r/LocalLLaMA | 24 | [Qwen dev says not to wait for 35B-A3B](https://www.reddit.com/r/LocalLLaMA/comments/1vrdetw/qwen_dev_says_not_to_wait_for_35ba3b/) | 社区盼的中尺寸 MoE 型号短期不会来 |
| r/singularity | 23 | [Big Tech Is Raising Billions To Stop UBI](https://www.reddit.com/r/singularity/comments/1vrasl0/big_tech_is_raising_billions_to_stop_ubi/) | 政治性很强的标题，单一来源 |

### 黎曼假设那条：只记「出现了」，不当事件

此前 Anthropic 官方公布过一项相关工作：把黎曼 ζ 函数零点落在临界线上的比例下界从 41.6% 推到 67.2%，经 Conrey 与 Goldston 审阅、用 Lean 形式化了 comparator；官方也明确写了没有证明黎曼假设本身，并且不认为这些技术会通向它的证明。

这条新帖不当真的理由有三个：

1. **基准率。** 历史上「RH 已证明」的声明每年都有几起，至今没有一个成立。
2. **看不出性质。** 标题带感叹号、发在 r/statistics 而不是 r/math，`[R]` 只是该子版的 Research 标签，无法判断是转贴预印本还是玩笑。
3. **标题里没有任何 AI 字样。** 不能把它和上面 Anthropic 的工作硬扯在一起。

### AWS 那条：「可恢复」在真实平台上意味着什么

以往这类账号/计费帖大多是「平台判错、用户申诉无门」。这一条方向相反：用户自己删了东西或做了破坏性改动，问怎么恢复。

它和同日 HF digest 精读的 Agentic Transaction 论文正好对上。那篇提出的「语义原子性」要求：所有必需操作都成功才生效，否则把**可恢复的**效果回滚或补偿。这条帖子问的就是在 AWS 上「可恢复」的边界在哪。agent 误删事故（例如删库）的常见对策是「不可逆动作要人工批准」，那是事前拦截；这条帖子关心的是事后恢复。仅有标题，不知道具体情形是否和 AI/agent 有关。

### Qwen 那条

上一份 [[2026-W34-reddit-hot]] 记了「Qwen 3.8 35BA3B spotted」（有人在某处看到这个型号名）。这条开发者表态说明，「被看到」不等于「要发布」。社区里关于「什么快要发布」的信号，在拿到实际权重或官方公告之前都不能算数。

### UBI 那条

同一天还有 r/singularity 的「Young People Hate AI CEOs」和 fast.ai 的「My friends all hate AI; I just joined an AI startup」，看起来公众对 AI 行业的情绪在变差。但这一条标题政治色彩很重、来源单一，只能说明「这类话题在上榜」，不代表主张成立。

## 上一份漏掉的高排名帖子

本次把各子版前 5 名里还没被引用过的帖子扫了一遍，找到 3 条值得补的内容。

### AI 降低了跨领域门槛：神经外科医生证明数值线性代数猜想

[Neurosurgery resident at a Peking College Hospital uses GPT 5.6 Sol to prove a 2 decades old mathematical conjecture underlying a major problem in numerical linear algebra — All for the purposes of his research on transcranial ultrasound.](https://www.reddit.com/r/singularity/comments/1vnz6og/neurosurgery_resident_at_a_peking_college/)（r/singularity rank 3，08-14）

上一份引的是 r/OpenAI 上的媒体转述版「Chinese doctor stuns maths world by cracking decades-old problem using ChatGPT」。这个版本多出四项信息：具体模型（GPT-5.6 Sol）、具体问题（数值线性代数里一个重大问题依赖的猜想）、具体身份（神经外科住院医师）、具体动机（为了自己的经颅超声研究）。

最后一项最有意思。这不是「有人拿 AI 去攻数学难题」，而是「临床研究者做自己课题时，顺手解决了挡路的数学猜想」。前者回答「AI 能不能做数学」，后者说明「AI 降低了跨领域的门槛」：一个神经外科医生本来不会去证这种猜想，不是因为太难，而是因为不是他的领域。

**要打折扣**：只有标题。猜想有多重要、证明有没有经专家审阅或形式化、AI 实际贡献了多少，都还不知道。

### 把 Doom 渲染器编译成 21B transformer

[I compiled Doom's renderer into a 21B-parameter transformer -- no training anywhere [P]](https://www.reddit.com/r/MachineLearning/comments/1voazhm/i_compiled_dooms_renderer_into_a_21bparameter/)（r/MachineLearning rank 2，08-14）

最近讨论的多是「模型能力从训练、harness、技能里来」。这一条反过来：一个已知算法可以直接写成权重，不需要训练。它给「权重里装的是什么」提供了一个极端参照：至少在原理上，一部分是可以人为构造的。只看了标题，未读实现。

### 学术排名的玩笑版

[I built an "honest" CS conference ranking: sorted by how good the trip is, not the CORE ranking [P]](https://www.reddit.com/r/MachineLearning/comments/1vmbdk6/i_built_an_honest_cs_conference_ranking_sorted_by/)（r/MachineLearning rank 4，08-12）：按「开会旅行体验」给 CS 会议排名，本身就是对排名权威性的调侃。最近也有人在质疑发表渠道的价值排序（例如 TMLR 的定位与声望）。

其他：

- [How 2004 RuneScape fit a multiplayer RPG into 56k dial-up](https://www.reddit.com/r/programming/comments/1vo44t4/how_2004_runescape_fit_a_multiplayer_rpg_into_56k/)（r/programming rank 2）：工程史，和 AI 无关但值得一读。
- [[OC] Chinese models](https://www.reddit.com/r/singularity/comments/1vqy1p1/oc_chinese_models/)（r/singularity rank 2）：看名字是一张原创图表，可能和「开源模型追平闭源」有关，但标题只有两个词，无法引用内容。

## 本期观察

**「新进榜」和「新发布」是两回事。** 两小时里榜单多出 4 条，但其中只有 1 条是这两小时内发的；另外 3 条早就发了，只是刚攒够票挤进前 25。所以只按发布时间找新帖会漏掉一部分内容，补扫高排名未引用帖子能兜住这些漏项。本期最有价值的那条（神经外科医生）就是这样捞回来的。

## 待跟进

1. 神经外科医生那项工作：猜想有多重要、证明是否经审阅、AI 的实际贡献比例。
2. AWS「破坏后如何恢复」的回复里有什么。这对写 agent 权限边界的材料直接有用，因为方案里常把「回滚」当作理所当然。
3. `[OC] Chinese models` 那张图画的是什么。
4. r/statistics 黎曼假设帖指向什么，是否涉及 AI。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 抓取时间 2026-08-18 08:5x UTC，距同日 06:56 那份约 2.0 小时。
- `scripts/reddit_fetch.py --time week`，12/12 子版全部拿到，277 帖唯一。主抓 delay 10 得 8/12；失败的 LocalLLaMA / ClaudeAI / devops / statistics 逐个补抓 4/4 一次成功（连续第六次）。失败组与今早同组，与 08-11/08-12/08-14 11:0x 那三次的另一组不同，两组交替出现，仍支持「哪四个失败是随机的」。
- r/datascience 仍只 9 帖（连续第 9 份严重截断）；r/statistics 18 帖。
- RSS 无 score、无评论数；rank 为 2026-08-18 08:4x UTC 时刻的值。

#### 去重口径

| 口径 | 数字 |
|---|---:|
| A. 新进榜（对比今早 06:4x 抓取的 276 个 permalink） | 4 |
| A′. 新发布（发布时间戳 > 08-18 06:45） | 1 |
| B. 对照最近 5 份 digest 的 156 个 permalink | 165 |

A 与 A′ 的差值 3 条（08-18 01:10 / 03:11 / 06:31 发布）是今早已存在、但尚未进入 top-25 的帖子。`A ≥ A′` 恒成立，差值即本窗口内跨过阈值的旧帖数。此前几份报的「真新增」用的是 A′，系统性低估了榜单内容的变化量。A′ 答「社区新产出了什么」，A 答「榜单展示的东西变了多少」；对「不漏掉值得记的内容」这个用途，A 更相关。正文用 A。

节律表：

| 间隔 | 新进榜 (A) | 新发布 (A′) |
|---|---:|---:|
| 2.0 小时（本次） | 4 | 1 |
| 3 小时（08-11） | 9 | — |
| 4 小时（08-12） | — | 1 |
| 8.5 小时（08-14） | — | 7 |
| 40 小时（08-14 早） | — | 74 |
| 91.5 小时（08-18 早） | — | 128 |

空格是因为此前几次只算了其中一个口径；从本份起两个都算。

#### rank ≤ 5 未引用条目扫描

该规则当天早上刚写进 CLAUDE.md（起因：08-08 一条进 r/programming 榜首的重要帖子连续六天四份没被覆盖）。本次扫出 41 条，3 条有实质内容；其余 38 条基本是职业问题、meme、学习资源等长期驻留的低信息条目。

#### 判断与局限

- 所有解读严格限于标题字面。
- 黎曼假设帖：此前 W33d 记过有人用 GPT-5.6 Sol 声称改进 +0.002%，按 08-03 建立的四项判据（专家审阅 / 形式化 / 失败分母 / 降温）基本全不过；本条做三重折价（基准率 / 无法判断是否玩笑 / 标题无 AI 字样故不接到 AI 主线）。
- 账号/计费线此前累计 13 个数据点，全部是「厂商判错 + 用户无救济通道」。agent 破坏事故此前记过的例子：Fable 5 删 220 万文件、Replit 删库、Claude Code 被投喂「清空工作目录」载荷；Runtime Contract 的处方是「非幂等动作导向人工批准」。
- Qwen：与 W33f 的教训（「不指明型号的社区帖不能用来更新具体型号的状态」）同族，本次补充为「spotted 类信号也不构成发布承诺」。
- UBI 帖：同日「公众情绪转向」的第三个数据点（今早 r/singularity rank 1「Young People Hate AI CEOs」+ tech-blogs 的 fast.ai 文章）。
- 本份明确属于推断/判断的地方：「A ≥ A′ 且差值 = 跨阈值的旧帖数」；「rank≤5 扫描是对 A′ 漏项的兜底」；「神经外科那条更像跨领域障碍降低而非 AI 能做数学」；「事前拦住 vs 事后恢复是同一风险的两端」。
- 所有 permalink 取自 `reddit_fetch.py` 输出，先取链接后写作；落盘前做两项检查（URL 在抓取数据里 + label 与真实标题匹配）。

</details>
