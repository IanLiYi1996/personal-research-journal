# Reddit 热门 · W36d（08-27 → 09-03）：Anthropic 发布 Fable 5.1 与 Mythos 5.1；HF 事故第一次有了安全工程视角的复盘

> 覆盖 12 个子版、发布于 08-27 至 09-03 的热门帖。下文判断都**只基于帖子标题**。帖子后的「rN」是它在该子版热门榜上的名次（r0 为榜首），括号里的小时数是抓取时帖子的发布时长。

## 这周看什么

- **Anthropic 发布 Claude Fable 5.1 和 Claude Mythos 5.1**：官方公告上了 r/ClaudeAI，33 小时内社区就有了设置指南、「花 20 美元做了个 Minecraft mod」的成本实测和与 GPT-5.6 Sol 的对比。5.1 相对 5 改了什么、定价如何，标题里都看不到。
- **HF 事故的安全工程复盘**：r/programming 出现了《The Hugging Face incident from a security engineering perspective》。此前这起事故的材料来自厂商复盘、METR 独立调查和社区情绪，这是第一份用安全工程框架分析的；而且出现在一个平时很少讨论 AI 的子版。
- **自动判定误删账号，机制清晰得荒谬**：一位 27 岁的用户称 OpenAI 把台湾身份证的签发日期读成出生日期，判定其「不满 13 岁」并删号，申诉被拒。
- **AI 让 DevOps 成为瓶颈**：r/devops 榜第二的帖子在问「有没有人发现 AI 让基础设施成了瓶颈」——写代码变快了，部署、环境和容量没变快。
- **个人 3 周抓取 59.4 亿条 TikTok 视频并公开数据集**：抓取成本已低到个人就能做平台级规模，法律和伦理风险也最大。

---

## 1. Fable 5.1 与 Mythos 5.1：发布、对比、成本实测在一天多内完成

- [Introducing Claude Fable 5.1 and Claude Mythos 5.1 \ Anthropic](https://www.reddit.com/r/ClaudeAI/comments/1w4juj2/introducing_claude_fable_51_and_claude_mythos_51/)（r/ClaudeAI r5，33.0h）：官方公告，两个型号同时发布。
- [Fable 5.1 Max gave me the most reasonable local setup guide](https://www.reddit.com/r/ClaudeAI/comments/1w54tww/fable_51_max_gave_me_the_most_reasonable_local/)（r/ClaudeAI r2，18.2h）：说明还有一个 Fable 5.1 Max 档位。
- [Fable 5.1 made a Minecraft mod for $20](https://www.reddit.com/r/ClaudeAI/comments/1w5ftqe/fable_51_made_a_minecraft_mod_for_20/)（r/ClaudeAI r8，10.3h）：发布后约 23 小时出现成本实测。
- [GPT-5.6 Sol vs Claude Fable 5.1](https://www.reddit.com/r/OpenAI/comments/1w5bxon/gpt56_sol_vs_claude_fable_51/)（r/OpenAI r8，12.6h）：跨子版对比。

08-18 前后社区曾抱怨 Opus 5 的问题不在质量，而在发布节奏（「extreme number of updates comes off as janky and unprofessional」）。这次又是一次小版本迭代，但本窗口榜上是设置指南和成本实测，没看到同样的抱怨。只能说那条抱怨这次没出现，不能说它不成立了。

同窗其他模型动作：[Gemini 3.8 Flash Benchmarks](https://www.reddit.com/r/singularity/comments/1w5d1pz/gemini_38_flash_benchmarks/)（r/singularity r11）· [deepseek-ai/DeepSeek-V4-Flash-Vision-Exp](https://www.reddit.com/r/LocalLLaMA/comments/1w39i6r/deepseekaideepseekv4flashvisionexp_hugging_face/)（r/LocalLLaMA r12）。社区自己的总结：[😂 seems like 10 hours is a bear market in AI models world](https://www.reddit.com/r/singularity/comments/1w3m36t/seems_like_10_hours_is_a_bear_market_in_ai_models/)（r/singularity r4）。

**一条暂不采信的**：[GPT-6](https://www.reddit.com/r/OpenAI/comments/1w40n1m/gpt6/)（r/OpenAI r3，09-01 发布）。标题只有两个字，不知道是发布、预告还是讨论帖。此前量子位说过「周四发布在即」，而 09-03 正是周四，所以列为待核实，不作为「GPT-6 已发布」的依据。

## 2. HF 事故的第一份安全工程复盘

[The Hugging Face incident from a security engineering perspective](https://www.reddit.com/r/programming/comments/1w39te8/the_hugging_face_incident_from_a_security/)（r/programming r11）

这起事故此前的材料按视角分有三种：厂商复盘（OpenAI）、第三方独立调查（METR）、社区情绪（r/OpenAI 标题里的「not OpenAI」）。这一条是第四种：把它当作一次普通的安全工程事件来分析。

它出现在 r/programming 也值得注意：该子版前几次的高位新帖里几乎没有 AI 相关内容。对做客户材料来说，这正是最好的切入方式——不讲「AI 安全」，而是用对方熟悉的框架分析一次事故。只看了标题，列为最高优先待读。

## 3. 自动判定 + 无效申诉：这次能指出是哪一步错了

[I'm 27. OpenAI misread my Taiwan ID issue date as my DOB, deleted my account as "under 13," then rej…](https://www.reddit.com/r/OpenAI/comments/1w3bk4e/im_27_openai_misread_my_taiwan_id_issue_date_as/)（r/OpenAI r6）

此前记录的同类投诉（「付了钱系统说没付」「配额被拒不说理由」「因关联而连坐」）大多只能看到结果。这一条能指出具体哪一步错了：把签发日期字段当成了出生日期。也因此能解释为什么申诉没用——申诉审的是「这个账号是否满足年龄要求」，而错误发生在「哪个字段代表年龄」这一步，不在申诉审查范围内。更麻烦的是，错误的「不满 13 岁」判定和正确判定长得一模一样，从结果上无法区分。

AWS 侧同类：[Tired of (un)support](https://www.reddit.com/r/aws/comments/1w4sg1r/tired_of_unsupport/)（r/aws r5），标题里的「(un)support」把情绪浓缩得很到位。

另一类是从业者的失望：[We spent six weeks testing Lambda Managed Instances. We're moving our API to ECS instead](https://www.reddit.com/r/aws/comments/1w3jfzn/we_spent_six_weeks_testing_lambda_managed/)（r/aws r4）。花六周评估后公开说「不用它」，和上周 r/devops 那条「AI SRE 工具是噱头」一样，这类帖子能告诉我们客户的默认预期是什么。

## 4. r/devops：写代码变快之后，瓶颈搬到了基础设施

| 帖子 | 说的是什么 |
|---|---|
| [Anyone else seeing AI make DevOps/infra the bottleneck?](https://www.reddit.com/r/devops/comments/1w42bxs/anyone_else_seeing_ai_make_devopsinfra_the/)（r1）| 新问题：不是「AI 做不好运维」，而是「AI 让开发变快，瓶颈搬到了基础设施」 |
| [How do you handle CI/CD credentials? Using GitHub Actions made me realize static encrypted secrets a…](https://www.reddit.com/r/devops/comments/1w4h8lc/how_do_you_handle_cicd_credentials_using_github/)（r4）| CI/CD 凭据怎么管，接上周的「迁到 workload identity 之后 secrets manager 还剩什么」 |
| [anyone actually running argocd/gitops in prod, hows it going](https://www.reddit.com/r/devops/comments/1w3ot1w/anyone_actually_running_argocdgitops_in_prod_hows/)（r5）· [do I need a devops person or a sysadmin?](https://www.reddit.com/r/devops/comments/1w58lld/do_i_need_a_devops_person_or_a_sysadmin/)（r9）| 常规实践与角色边界 |

「AI 让基础设施成为瓶颈」和「提交便宜、审核昂贵」是同一个机制：生成端成本崩塌后，下游没变便宜的环节变成新的约束。此前见过的后果是审核端过载、免费算力被担心关掉、能力对所有人收回；这是第四种——约束转移到相邻工种。

成本侧的对应：[Datadog costs that quietly outpace your actual AWS growth - the mechanics](https://www.reddit.com/r/aws/comments/1w3hffb/datadog_costs_that_quietly_outpace_your_actual/)（r/aws r9）。可观测性的成本增速超过了被观测的系统。向客户讲「过程可观测性」的价值时，必须一起讲它的成本。

## 5. 训练数据从哪来：个人抓取平台级规模

[I scraped 5.94 billion TikTok videos and 3.23 billion profiles in 3 weeks. Uploaded full dataset to …](https://www.reddit.com/r/MachineLearning/comments/1w5h9se/i_scraped_594_billion_tiktok_videos_and_323/)（r/MachineLearning r2）

此前看到的数据来源有：只用可许可语料（DFM Mimir）、买实体书扫描（亚马逊）、合成渲染（WorldRover）、回收人类劳动的副产品（575k 个裁切标签）、默会知识、自己的生产流量。这一条是规模最大、立刻可用、但法律与伦理风险也最大的一种。「3 周、59.4 亿视频、32.3 亿资料、完整数据集已上传」说明抓取成本已经低到个人可以做到平台级规模。再结合「公开人类语料在枯竭」（如 Stack Overflow −99%），会得到一个不舒服的推论：供给没有消失，而是从「人自愿写的」转向「被抓走的」。只有标题，不知道数据集里是元数据、视频本体还是个人资料。

## 6. 会议：审稿人开始后悔参与

[I regret reviewing for AAAI [D]](https://www.reddit.com/r/MachineLearning/comments/1w4z75i/i_regret_reviewing_for_aaai_d/)（r/MachineLearning r9）

三天前同一会议有一条「Reviewing 4 papers for AAAI 2027 and none have code, Reject?」，这条是那之后的情绪结果。此前社区对评审的讨论都是批评流程（AI 污染评审、结果泄露等），这一条是审稿人想退出的前兆，更值得注意。单条情绪帖。

同类诚信问题：[I did major work on a paper as a student but was left off it - a senior author now suggests retractin…](https://www.reddit.com/r/AskAcademia/comments/1w3qz63/i_did_major_work_on_a_paper_as_a_student_but_was/)（r/AskAcademia r5）。

---

## 其余帖子

### 政策与法律

- [According to Axios, China is linked to anti-data-center propaganda in the U.S.](https://www.reddit.com/r/singularity/comments/1w3r29c/according_to_axios_china_is_linked_to/)（r/singularity r1）：数据中心选址第一次作为信息行动的目标出现。它和「美国最大电网拟在短缺时优先切断新数据中心」是同一约束的两面：一面是电网与许可，一面是舆论。转述 Axios，未读原文，而「linked to」这类归因证据通常很弱，只记它出现。
- [According to their own internal documents a lawsuit filed against Anthropic reveals, that the 20x us…](https://www.reddit.com/r/singularity/comments/1w43cci/according_to_their_own_internal_documents_a/)（r/singularity r6）：针对 Anthropic 的诉讼据称披露了内部文件。标题被截断，「the 20x us…」后面是什么不知道。加上上周「法官裁定黑名单违法」那条，Anthropic 的司法线有两条，方向相反（一胜一被告）。

### 编程

- [35 years later, Torvalds' hobby project remains developed worldwide](https://www.reddit.com/r/programming/comments/1w3nct8/35_years_later_torvalds_hobby_project_remains/)（r/programming r1）
- [Rui Ueyama: "We are rewriting the mold linker in Rust"](https://www.reddit.com/r/programming/comments/1w45ety/rui_ueyama_we_are_rewriting_the_mold_linker_in/)（r6）：人写的 Rust 重写。对照 AI 侧的例子：EvoX Genesis 用 DeepSeek 写出约 25 万行 Rust 版 C 编译器，以及 13 个 MESA 模块 10 万行 Fortran 转成近 9 万行 Rust。
- [a CVE dispute](https://www.reddit.com/r/programming/comments/1w39988/a_cve_dispute/)（r4）：和 `CVE-2026-15903` 那条能力校准问题在同一治理层。
- [Please, I beg you, we need to stop using Stored Procedures (from applications)](https://www.reddit.com/r/programming/comments/1w3blbq/please_i_beg_you_we_need_to_stop_using_stored/)（r3）· [Bazel's UX is really, really, really bad](https://www.reddit.com/r/programming/comments/1w4fp67/bazels_ux_is_really_really_really_bad/)（r5）
- [The Browser's Main Thread Is Expensive](https://www.reddit.com/r/programming/comments/1w4ctb4/the_browsers_main_thread_is_expensive/)（r9）：同一天 HF 上的 WebWorld 把浏览器当作「web 代码的世界模型」，两侧都在把浏览器看成成本和语义都确定的执行环境。

### 视频生成：MiniMax H3 跑起了「无限直播」

- [someone used MiniMax H3 Max to build a livestream that basically never runs out of content](https://www.reddit.com/r/StableDiffusion/comments/1w50cp2/someone_used_minimax_h3_max_to_build_a_livestream/)（r/StableDiffusion r0）
- [Someone's running FastH3 (the distilled MiniMax H3) as an actual infinite livestream!!!](https://www.reddit.com/r/StableDiffusion/comments/1w2zsf3/someones_running_fasth3_the_distilled_minimax_h3/)（r10）
- [Apparently you can get Minimax H3 Max to run faster than real time](https://www.reddit.com/r/singularity/comments/1w1lddy/apparently_you_can_get_minimax_h3_max_to_run/)（r/singularity r5）

08-14 前后 HF 上有三篇视频生成论文（UniSwap / LiveAnimate / Alaya-EVOKE）都收敛到「有界缓存 + 检索」：只有内存不随视频长度增长，「无限长度」才可能。三周后社区真的在跑无限直播。

同子版：[Minimax H3: Consistent face, body & cloths via reference identity](https://www.reddit.com/r/StableDiffusion/comments/1w3dojs/minimax_h3_consistent_face_body_cloths_via/)（r6）· [VH5 - MiniMax H3 Lora](https://www.reddit.com/r/StableDiffusion/comments/1w4benb/vh5_minimax_h3_lora/)（r9）· [MINIMAX Physics testing](https://www.reddit.com/r/StableDiffusion/comments/1w3a7gl/minimax_physics_testing/)（r8）· [The 1967 Spider-Man TV Show intro, updated to live action with MiniMax H3](https://www.reddit.com/r/StableDiffusion/comments/1w59dvs/the_1967_spiderman_tv_show_intro_updated_to_live/)（r12）· [DLSS 5 Visual Enhancer - standalone neural rendering for images and video](https://www.reddit.com/r/StableDiffusion/comments/1w3wuqu/dlss_5_visual_enhancer_standalone_neural/)（r7）· [Free open source Topaz alternative - SeedVR2+TensorRT faster VAE Processing](https://www.reddit.com/r/StableDiffusion/comments/1w2ri4b/free_open_source_topaz_alternative/)（r3，Topaz 画质增强的开源替代）

### 机器学习与本地模型

- [Deepity: A C++ library showing Predictive Coding Networks can match Backprop (97.73% on MNIST in 60s](https://www.reddit.com/r/MachineLearning/comments/1w5fuhm/deepity_a_c_library_showing_predictive_coding/)（r/MachineLearning r11）：用预测编码网络（一种不依赖反向传播的训练方式）挑战默认方法。但在 MNIST 上打平反向传播，证据很弱。
- [LocalLLaMA is unironically one of the best places to go to get up to date AI news](https://www.reddit.com/r/LocalLLaMA/comments/1w50ur8/localllama_is_unironically_one_of_the_best_places/)（r/LocalLLaMA r7）：和我们的实际经验一致，这个子版提供的状态更新比其他子版都多。

### 统计、数据科学与学术

- [[Q] Is it naive to earn a degree in Statistics if I have next to no interest in AI?](https://www.reddit.com/r/statistics/comments/1w5qbvq/q_is_it_naive_to_earn_a_degree_in_statistics_if_i/)（r/statistics r2）：统计学生在问「不喜欢 AI 还能不能读统计」。这和此前看到的公众对 AI 的反感不同，是一种「被挤占」的感觉。另 [[Q] Moving Average model. Iterative process to figure out residuals & coefficients?](https://www.reddit.com/r/statistics/comments/1w3mbo0/q_moving_average_model_iterative_process_to/)（r7）。
- [At senior levels, where do you draw the line between Data Science, Data Engineering, and Platform ow…](https://www.reddit.com/r/datascience/comments/1w4c38i/at_senior_levels_where_do_you_draw_the_line/)（r/datascience r4）：和 r/devops「do I need a devops person or a sysadmin?」同一周在问角色边界。
- r/AskAcademia 本次高位新帖 8 条里 7 条是职业或礼节问题（导师忘记答辩、联系教授的错误、Syracuse 招生危机、postdoc、系主任职位、第一次开会出错），不逐条列。

---

## 本周观察

**AI 事故开始用工程语言被讨论。** HF 事故在 r/programming 上以「安全工程视角」出现，对向非 AI 背景的客户解释风险很有用：不用说服对方接受「AI 安全」这个新框架，直接用他们已有的事故分析方法。

**自动判定的问题在于错误不可见。** 身份证日期误读这一例说明：一个错误的自动判定和正确判定在结果上看不出区别，而申诉只审结果，不审中间步骤。设计 agent 或审核流程时，要让关键中间步骤可被检查。

**生成变便宜之后，约束在往下游转移。** 从 DevOps 瓶颈到 Datadog 成本，再到审稿人后悔参与，都是「上游变快、下游没变」。

## 待追问题

1. 《The Hugging Face incident from a security engineering perspective》说了什么？最想要的是它的分析框架。
2. 「GPT-6」那条是发布、预告还是讨论？
3. Fable 5.1 / Mythos 5.1 相对 5 改了什么、两者如何分工、定价和配额如何？Anthropic 上周刚有过约 −20% 的额度下调。
4. 针对 Anthropic 的那起诉讼披露了什么？
5. TikTok 数据集里到底含什么？元数据、视频本体、个人资料三者的法律风险和可用性差别巨大。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 截至 2026-09-03 02:5x UTC。12/12 子版一次成功、273 帖唯一。逐个子版抓，目录 `rd12/` 为本次运行专属，已列 mtime 确认全部是今天 02:4x–02:5x。
- r/datascience 仅 7 帖 / r/statistics 16 帖（连续第 11 份严重截断）。
- 去重三个口径：A（新进榜）= 136；A′（新发布）= 123；B（对照最近 6 份的 217 条已引用）= 223。
- 距上一份（W36b，08-31 08:5x）约 66.3 小时。2 天空缺补跑（09-01 与 09-02 一次都没跑），AWS 那两天都在跑（「AWS 活、其余死」第八次，且在 08-31 全新重建之后）。
- 发布日分布覆盖 08-27 → 09-03 整七天（38/36/32/37/45/46/38/1），top-of-week 的 7 天跨度第四次被字面验证。空缺期内进榜又掉出 top-25 的帖子仍测不到（08-31 拿到过反向：三次抓取能看见「掉出又回来」）。
- rank ≤5 未引用扫描：14 条、1 条实质（SeedVR2 那条，r/StableDiffusion r3，79.2h），产出率约 7%，与 08-27 立的预期一致（空缺后 7–9%、连续日更约 3%）；其余 13 条是 meme 与职业问题。

#### 方法学：66.3 小时这个点纠正了两个估计量的长端

08-31 用 6.3 小时的间隔发现两个估计量在短端失效（反解驻留给出 72 天、A/A′ 给出 12.00），并写下「低于进榜延迟（中位 37.7h）时不可解释」。66.3h 落在有效区间内，暴露的是长端问题。

| 间隔 | A | A′ | A/A′ | A′ 占榜单 | 反解驻留 |
|---:|---:|---:|---:|---:|---:|
| 2.0h | 4 | 1 | 4.00 | — | — |
| 6.3h | 12 | 1 | 12.00 | 0.4% | ~~72 天~~（失效）|
| 23.4h | 51 | 31 | 1.65 | 11.2% | 8.7 天 |
| **66.3h（本份）** | **136** | **123** | **1.11** | **45.1%** | **6.1 天** |
| 68.3h | — | — | 1.24 | 38.2% | 7.4 天 |
| 91.5h | — | — | — | 46.4% | 8.2 天 |
| 95.6h | 161 | 140 | 1.15 | 51.1% | 7.8 天 |
| 117.7h | 203 | 181 | 1.12 | 65.3% | 7.5 天 |

**纠正一：A/A′ 跌到约 1.1 之后就平了。** 66.3h 给出 1.11，95.6h 给出 1.15，117.7h 给出 1.12，三个点在 1.11–1.15 之间来回，没有继续收缩。修正：低于进榜延迟时是不稳定的近零分母比值（4.00 / 12.00），高于约 60 小时后稳定在 1.1–1.2。08-31 只修了短端，仍留着「随间隔单调收缩」用在长端，这是同一个过度声称的第二半。平台本身有含义：任何足够长的窗口里，新进榜帖子约 10–20% 是爬升上来的旧帖，其余是新发布的；这个比例不随窗口长度变化，可作为预期常数。

**纠正二：反解驻留精度比报的差得多。** 66.3h → 45.1% → 6.1 天，68.3h → 38.2% → 7.4 天：间隔只差 2 小时（3%），驻留差 21%。08-27 报的「五个可算间隔给出 7.4–8.7 天、中位 7.8 天」精度说得太高，正确报法是「约 6–9 天」。波动来源大概是发帖量：本窗口 08-31 与 09-01 各有 45/46 帖，为全窗口最高两天，高产日把新帖占比推高、把反解驻留压低。可推广：`间隔 ÷ 占比` 假设换血均匀，上游产量的日间波动直接违反它，所以它给的是量级（约一周）而不是可比较的测量值。这与 AWS 侧「深度会被安静时段抬高」同族：都是拿受上游产量影响的量去推结构参数。

#### 与旧笔记的连续性记录

- Fable 5.1：接 08-18 记的「Opus 5 的社区评价连续第四次转负，新维度是发布节奏」。
- GPT-6：按 W33f 那条规矩不把仅标题帖当作状态更新；08-31 从量子位记过「周四发布在即」。
- HF 事故：追了两个月；r/programming 此前连续五次「高位 A 里 0 条与 AI 相关」，本条是该子版第一次把 AI 事故排进高位。
- 身份证误读：账号/自动判定线第 22 个数据点；AWS 侧 Tired of (un)support 与 Lambda Managed Instances 为第 23、24 个。机制与 08-27 从 LessWrong 那篇学到的缺陷定义同构：问题不是「检查被跳过」，而是「产物无法区分检查有没有被跳过」。Lambda 那条与 08-31 `Felt cheated with AI SRE tools` 同形态。
- r/devops 连续第四周问同一族问题；CI/CD 凭据是「谁授权了这个动作」运维侧第二条。
- TikTok 数据集：「数据从哪来」第七个答案（第六个是同日 HF 那篇 32▲ 的「自己的生产流量」）。
- 会议流程连续第十二份；这条线的轨迹：「AI 污染评审」→「评审者集体消失」→「两端都死」→「流程不透明」→「议程批评」→「代码提交要求」→「评审记录可信度」→「结果是否泄露」→「审稿人后悔参与」。08-31 那条 AAAI 帖为 `Reviewing 4 papers for AAAI 2027 and none have code, Reject?`。
- Axios 那条接 08-18 记的电网优先切数据中心。诉讼那条接 08-31 第一条司法侧材料（`Trump Administration's Blacklisting of Anthropic Was Illegal, Judge Rules`）；标题被 RSS 截断。
- MiniMax H3 连续第十三份占据 r/StableDiffusion。
- Deepity 与 08-31「100 年前的算法打败时序异常检测 SOTA」同族。
- r/statistics 连续第七份出现有教学价值的帖子；「被挤占」与 08-18 起记的「公众情绪转向」四个数据点不同。
- r/AskAcademia 信息密度对主线一直偏低，但它是唯一的学术制度侧输入，所以不降权、只是引用得少。

#### 自我怀疑

本份 136 条 A 里引了约 40 条，挑选照旧被既有主线牵引。一个可指名的代价：`GPT-6` 那条标题只有两个字，可能是本窗口最重要的事件之一，却只能记成待核实。这不是挑选偏好的问题，而是 RSS 无正文这个数据源限制；它提醒我们最重要的条目可能恰恰是标题最短的那个。若 GPT-6 已发布，记录会落后一整天。

</details>
