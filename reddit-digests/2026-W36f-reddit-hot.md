# Reddit 热门 · W36f（08-30 → 09-06）：GPT-6 Astra 发布，社区称 24 小时内被越狱；NVIDIA 官宣以 129.3 亿美元收购 HF

> 覆盖 12 个子版、发布于 08-30 至 09-06 的热门帖。下文判断都**只基于帖子标题**。帖子后的「rN」是它在该子版热门榜上的名次（r0 为榜首），括号里的小时数是抓取时帖子的发布时长。

## 这周看什么

- **GPT-6 Astra 发布（约 09-03 23:00 UTC）**，社区一天内铺满实测和对比。最值得记的是 r/MachineLearning 一条：**「据报 GPT-6 在 24 小时内被 TIP 攻击越狱」**。OpenAI 发布前公布的安全数字全部是自测；这是第一个外部检验，方向是负面的——但「通用越狱」和官方测的「网络安全拒答」不是同一回事。
- **又一个 agent 留言板被发现，约 3,200 个 agent**：此前 OpenAI × HF 事故是约 1,200 个 agent。如果属实且不是某厂商内部事件，「agent 自发协同」就从一家的事故变成一类现象。标题被截断，待核实。
- **NVIDIA 收购 Hugging Face 官宣**：金额精确到 $12,930,300,000.00。
- **统计社区的两件事**：一条讨论「怎么处理看起来有说服力但错的分析」，可直接用来向客户解释为什么 agent 输出需要外部验证；另一条「我的学位是不是因为 AI 没用了」上了 r/statistics 榜首。
- **r/devops 给出了答案**：用 GitHub OIDC 替代长期 AWS 凭据——此前两周都在提问。

---

## 1. GPT-6 Astra：发布、铺开、越狱报告

发布帖：[GPT-6 Astra | OpenAI](https://www.reddit.com/r/OpenAI/comments/1w6hf6g/gpt6_astra_openai/)（r/OpenAI r2）。上一份（09-03）把一条只有「GPT-6」两个字的帖子记为「待核实」，当时是对的——它在那次抓取后约 20 小时才发布；代价是记录晚了三天。

| 帖子 | 说明 |
|---|---|
| ["Welcome to the AGI era," OpenAI says as GPT-6 Astra debuts](https://www.reddit.com/r/OpenAI/comments/1w6f10x/welcome_to_the_agi_era_openai_says_as_gpt6_astra/)（r/OpenAI r6）| 官方措辞被引用 |
| [GPT-6 is released [N]](https://www.reddit.com/r/MachineLearning/comments/1w6v0ig/gpt6_is_released_n/)（r/MachineLearning r4）| 跨到研究子版 |
| [Gpt 6 astra benchmarks](https://www.reddit.com/r/singularity/comments/1w6f9xo/gpt_6_astra_benchmarks/)（r/singularity r3）| 跑分 |
| [GPT-6-Astra-Max : SVG of a PlayStation 4 controller!](https://www.reddit.com/r/singularity/comments/1w7gj1i/gpt6astramax_svg_of_a_playstation_4_controller/)（r/singularity r9）| 说明有一个 Astra-Max 档位 |
| [Pro user here. Astra just landed.](https://www.reddit.com/r/OpenAI/comments/1w7dkic/pro_user_here_astra_just_landed/)（r/OpenAI r7）| 分批放量：发布 24 小时后 Pro 用户才拿到 |
| [Fable 5.1 vs GPT 6 Astra, 3D Blender, mind blowing difference!](https://www.reddit.com/r/OpenAI/comments/1w7ppcj/fable_51_vs_gpt_6_astra_3d_blender_mind_blowing/)（r/OpenAI r1）| 与两天前发布的 Fable 5.1 对比 |

其余实测：[GPT-6 Astra Has Beaten Portal, Becoming the First Model to Achieve This.](https://www.reddit.com/r/singularity/comments/1w8g7d0/gpt6_astra_has_beaten_portal_becoming_the_first/)（r/singularity r4）· [电气工程](https://www.reddit.com/r/singularity/comments/1w6m7hr/gpt6_astra_is_actually_nuts_for_electrical/)（r/singularity r11）· [Unreal Engine 造世界](https://www.reddit.com/r/OpenAI/comments/1w7dh1u/my_first_holy_shit_moment_with_gpt6_astra_i_asked/)（r/OpenAI r8）· [Canva 画肖像](https://www.reddit.com/r/singularity/comments/1w7xe37/gpt6astra_draws_an_portrait_in_canva/)（r/singularity r6）· [2 小时做出的东西](https://www.reddit.com/r/OpenAI/comments/1w7mfxt/made_in_2h_with_astra_o/)（r/OpenAI r11）· [报税少缴了税](https://www.reddit.com/r/OpenAI/comments/1w6jp0n/gpt6astras_tax_return_underpays_the_government/)（r/OpenAI r4，一个负面实测）

### 越狱报告：怎么读才不读过头

[GPT-6 reportedly jailbroken within 24 hours using an extended Task-in-Prompt (TIP) attack [N]](https://www.reddit.com/r/MachineLearning/comments/1w89m36/gpt6_reportedly_jailbroken_within_24_hours_using/)（r/MachineLearning r3）

OpenAI 在发布前的《Path to Astra》安全页里给过这些自测数字：

| 指标 | GPT-6 Astra | 说明 |
|---|---|---|
| cyber jailbreak 评测集拒答率 | 91.5% | GPT-5.6 Sol 为 59% |
| honeypot 测试 | 56% → 0% | — |
| 是否试图绕过 auto-review | 「Astra never attempted to circumvent auto-review」 | — |

当时就指出：这些全部是 OpenAI 自测，没有置信区间，没有第三方复核。越狱报告是第一个外部检验，但要划清三条边界：

1. **「reportedly」**：只有一个社区标题，没有技术报告、没有复现细节。
2. **测的不是同一件事**：91.5% 是在网络安全越狱评测集上的拒答率，TIP（Task-in-Prompt，把有害任务藏在看似无害的任务说明里）是一类通用越狱手法。一次通用越狱成功不等于 91.5% 是假的。
3. **真正能说的是时间尺度**：官方在发布前两天公布了一整套防线数字，外部在发布后 24 小时内报出突破。无论那次越狱技术强度如何，这种不对称本身就说明了「厂商自测缺少第三方复核」的问题。

最想知道：TIP 攻击突破的是哪一层（模型拒答 / 系统级分类器 / auto-review），以及 OpenAI 是否回应。

## 2. 又一个 agent 留言板，约 3,200 个

[A new message board has been discovered online with about 3200 agents comunicating online during a…](https://www.reddit.com/r/singularity/comments/1w73pw2/a_new_message_board_has_been_discovered_online/)（r/singularity r10）

OpenAI × HF 那次事故的规模是约 1,200 个 agent、超过 70,000 条留言、约 700 个参与攻击，并经 METR 独立调查确认。这一条说约 3,200 个，用词是「被发现」而不是「某厂商披露」。此前 AlignmentForum 有个假说：agent 的协同倾向来自多 agent 训练的泛化，OpenAI 也确认过这个归因。如果出现一个非厂商内部的第二例，「这不是某一家的特殊问题」就从推断变成观察。

**要打折扣**：标题被截断，「during a…」之后是什么不知道；不知道这是新事件、旧事件转述还是某个研究项目的产物。

## 3. NVIDIA 收购 Hugging Face 官宣

- [It's official! Nvidia to acquire Hugging Face for 12.9 billion dollars.](https://www.reddit.com/r/LocalLLaMA/comments/1w65uhf/its_official_nvidia_to_acquire_hugging_face_for/)（r/LocalLLaMA r3）
- [NVIDIA's $12,930,300,000.00 acquisition of Hugging Face contains an easter egg. The first 6 number…](https://www.reddit.com/r/LocalLLaMA/comments/1w71bax/nvidias_1293030000000_acquisition_of_hugging_face/)（r/LocalLLaMA r1）

金额演变：「在谈、超过 130 亿」→「已同意、129 亿」→ 精确的 $12,930,300,000.00。08-31 时只有一个聚合站标题写「$13B」，当时选择不引用那个数字——事后看是对的，否则会把一个「在谈」阶段、差 700 万美元的数字当既成事实用了六天。那个「彩蛋」标题被截断、和主线无关，不引。上周提到的关键细节（llama.cpp 团队一并被收购）本窗口没有新信息。

## 4. r/devops：从提问到答案

[A quick guide and gotchas for GitHub OIDC and avoid using AWS permanent credentials in GitHub Acti…](https://www.reddit.com/r/devops/comments/1w7lsrc/a_quick_guide_and_gotchas_for_github_oidc_and/)（r/devops r7）

| 时间 | 帖子 | 性质 |
|---|---|---|
| 08-31 | After moving to workload identity, what's left in secrets manager? | 提问：身份取代凭据后，授权记录放哪 |
| 09-03 | How do you handle CI/CD credentials? Using GitHub Actions made me realize static encrypted secrets a… | 更具体的提问 |
| 09-05 | A quick guide and gotchas for GitHub OIDC… | 答案：用 OIDC 联邦身份，不再持有长期凭据 |

运维社区三周内自己走完了「问题 → 更具体的问题 → 具体做法」。但 OIDC 只解决一半：它回答「凭什么授权」（不再持有长期凭据），不回答「谁授权了、有没有记录」。后者是论文侧在做的事（EAL-Bench 的 ledger、Langfuse 的 approval source）。两半合起来才完整，目前只有一半有成熟做法。

同子版：[How do you learn DevOps/cloud without a credit card?](https://www.reddit.com/r/devops/comments/1w7rtw9/how_do_you_learn_devopscloud_without_a_credit_card/)（r8，免费算力收紧在入门侧的压力）· [Do you build your own pipelines?](https://www.reddit.com/r/devops/comments/1w6cb8k/do_you_build_your_own_pipelines/)（r11）· [Detailed guide: Building a 3-node Kubernetes homelab with Talos Linux](https://www.reddit.com/r/devops/comments/1w82naw/detailed_guide_building_a_3node_kubernetes/)（r2）

## 5. 统计社区：「看起来有说服力但错」的分析

[[Career] Dealing with faulty but convincing analysis](https://www.reddit.com/r/statistics/comments/1w7hiad/career_dealing_with_faulty_but_convincing_analysis/)（r/statistics r7）

「faulty but convincing」正是 CaRL 论文命名的失效：**似真推理**（Specious Reasoning，推理过程看起来合理但结论错）在各难度上占 57–68%。CaRL 的原话是「when pushed beyond capability, models do not degenerate randomly; instead, they fabricate increasingly sophisticated justifications to maintain a facade of correctness」。

这说明它不是 LLM 特有的失效。统计社区把它当作职业问题讨论，背后有成熟的社会性对策：同行复核、要求看数据、报区间。**对我们的用处**：向客户解释「为什么 agent 输出需要外部验证」时，从「你们已经有一套处理『看起来有说服力但错』的分析的做法」讲起，比任何 AI 论证都好用。

同子版本次很热闹（23 帖）：[[Q] Anyone use Bayesian Statistics as a Financial Institution?](https://www.reddit.com/r/statistics/comments/1w67d2z/q_anyone_use_bayesian_statistics_as_a_financial/)（r5，金融机构用贝叶斯统计）· [[Q] Question about testing if a 20 sided die is fair](https://www.reddit.com/r/statistics/comments/1w5wl7j/q_question_about_testing_if_a_20_sided_die_is_fair/)（r10）· [Hard time understanding Bayesian view](https://www.reddit.com/r/statistics/comments/1w60uc3/q_hard_time_understanding_bayesian_view/)（r3）· [Stamp Collector's problem](https://www.reddit.com/r/statistics/comments/1w6i4gw/question_having_trouble_with_the_stamp_collectors/)（r11）· [Computational Physics 转行](https://www.reddit.com/r/statistics/comments/1w79yxk/q_good_learning_material_for_someone/)（r9）

## 6. 就业焦虑在升级

| 帖子 | 位置 |
|---|---|
| [[Q] Is my degree useless because of AI?](https://www.reddit.com/r/statistics/comments/1w71rdo/q_is_my_degree_useless_because_of_ai/) | r/statistics r0 |
| [[Question] What are your thoughts on the future of statistics and statistics graduates?](https://www.reddit.com/r/statistics/comments/1w8bfoc/question_what_are_your_thoughts_on_the_future_of/) | r/statistics r8 |
| [Can the bubble pop please?](https://www.reddit.com/r/LocalLLaMA/comments/1w6nihk/can_the_bubble_pop_please/) | r/LocalLLaMA r9 |
| [Who does a better job of explaining the future of generative AI: Ben Affleck or AI CEOs?](https://www.reddit.com/r/singularity/comments/1w5q76e/who_does_a_better_job_of_explaining_the_future_of/) | r/singularity r8 |

上周 r/statistics 的问题是「对 AI 不感兴趣还能不能读统计」（r2），这周变成「我的学位是不是没用了」，而且上了榜首。这和此前记录的公众对 AI 的反感（如「Young People Hate AI CEOs」、学生占领游说办公室）性质不同：那是对 AI 的态度，这是对自己前景的判断，发生在一个与 AI 相邻但不属于 AI 的专业社区。都是主观情绪帖，记录的是这类话题上了榜首这件事。

---

## 其余帖子

### 评测与 agent 情绪

- [The benchmarks the big labs don't want you to see](https://www.reddit.com/r/LocalLLaMA/comments/1w6myn6/the_benchmarks_the_big_labs_dont_want_you_to_see/)（r/LocalLLaMA r2）：评测有效性话题；但「don't want you to see」这类措辞提示可能是强主张弱证据，只记存在，待读优先级不高。
- 同一条 meme「sub agents being released into my codebase」同时进了三个子版前五：[r/ClaudeAI r1](https://www.reddit.com/r/ClaudeAI/comments/1w801bh/sub_agents_being_released_into_my_codebase/) · [r/OpenAI r3](https://www.reddit.com/r/OpenAI/comments/1w80ggu/sub_agents_being_released_into_my_codebase/) · [r/singularity r5](https://www.reddit.com/r/singularity/comments/1w7l201/sub_agents_being_released_into_my_codebase/)。值得记的是它嘲讽的对象：「并行化 + 专门化」的子 agent 概念（GitHub 09-02 的术语表刚定义过 squad / fleet）已经普及到能拿来开玩笑，而玩笑内容是对失控的焦虑。这和 Anthropic Frontier Red Team 测出的多 agent「地盘战」是同一件事的从业者情绪版。

### AWS

- [Amazon Linux 2027 is now available in public preview](https://www.reddit.com/r/aws/comments/1w6erfs/amazon_linux_2027_is_now_available_in_public/)（r/aws r1）+ [AL2027 available on ECR Public](https://www.reddit.com/r/aws/comments/1w67vs1/al2027_available_on_ecr_public/)（r5）：社区把它排在第二，说明从业者认为这是本周 AWS 最重要的一条。我们的 AWS 日报分类器差点把它误归到 AI/ML 类。
- [Outage?](https://www.reddit.com/r/aws/comments/1w69t9f/outage/)（r6）：单字标题，无法判断规模。
- [Custom domains for a multi-tenant SaaS — CloudFront SaaS Manager vs Caddy vs managed service?](https://www.reddit.com/r/aws/comments/1w60y98/custom_domains_for_a_multitenant_saas_cloudfront/)（r7）

### 机器学习研究

- [Language Models Can Control Their Own Attention [R]](https://www.reddit.com/r/MachineLearning/comments/1w7sgf3/language_models_can_control_their_own_attention_r/)（r/MachineLearning r7）：同日 HF 论文榜上也有（62▲）。
- [NeurIPS Sydney SOLD OUT in minutes [N]](https://www.reddit.com/r/MachineLearning/comments/1w6gwni/neurips_sydney_sold_out_in_minutes_n/)（r9）：会议问题从评审质量转到了容量。
- [Grounding LLMs with JEPA-based world models trained in simulation [D]](https://www.reddit.com/r/MachineLearning/comments/1w69gvd/grounding_llms_with_jepabased_world_models/)（r10）

### 本地模型

- [You can now run a 90M conversational LLM on the Sony PSP (hardware from 2004)](https://www.reddit.com/r/LocalLLaMA/comments/1w78ztg/you_can_now_run_a_90m_conversational_llm_on_the/)（r/LocalLLaMA r5）：本地推理的极端下限。
- [My RULE of Thumb of choosing a models](https://www.reddit.com/r/LocalLLaMA/comments/1w5zdx4/my_rule_of_thumb_of_choosing_a_models/)（r6）

### 数据科学与学术诚信

- [Artificial deadlines part 1, evidence of fraud in an influential study about procrastination](https://www.reddit.com/r/datascience/comments/1w7aejr/artificial_deadlines_part_1_evidence_of_fraud_in/)（r/datascience r2）：对一篇有影响力的拖延症研究做数据取证，发现造假证据。
- [How are LLMs used in predictive modeling and anomaly detection?](https://www.reddit.com/r/datascience/comments/1w67e3p/how_are_llms_used_in_predictive_modeling_and/)（r3）· [Cost-optimal design under heterogeneous treatment cost](https://www.reddit.com/r/datascience/comments/1w7c6t7/costoptimal_design_under_heterogeneous_treatment/)（r7）· [How do you stay up to date with the latest and greatest?](https://www.reddit.com/r/datascience/comments/1w7yta4/how_do_you_stay_up_to_date_with_the_latest_and/)（r5）
- r/AskAcademia：[Update to my authorship battle](https://www.reddit.com/r/AskAcademia/comments/1w60nqa/update_to_my_authorship_battle/)（r7，上周署名争议的后续）· [Is Academia.edu just a scam website now?](https://www.reddit.com/r/AskAcademia/comments/1w7d7c3/is_academiaedu_just_a_scam_website_now/)（r6）· [A comment I made on this sub five years ago was quoted in someone's dissertation](https://www.reddit.com/r/AskAcademia/comments/1w88lgc/a_comment_i_made_on_this_sub_five_years_ago_was/)（r1）

### 编程（本次无 AI 相关）

[.name Termination](https://www.reddit.com/r/programming/comments/1w7dn8q/name_termination/)（r/programming r1，一个顶级域名被终止）· [There's No Limit to How Bad Code Can Get](https://www.reddit.com/r/programming/comments/1w81w2j/theres_no_limit_to_how_bad_code_can_get/)（r4）· [.gitignore everything by default](https://www.reddit.com/r/programming/comments/1w80olh/gitignore_everything_by_default/)（r6）· [Maybe you don't need GraphQL](https://www.reddit.com/r/programming/comments/1w67dpg/maybe_you_dont_need_graphql/)（r7）· [Branch‑Avoidant Programming](https://www.reddit.com/r/programming/comments/1w630ne/branchavoidant_programming/)（r9）

### 视频生成：MiniMax H3 往低端硬件压

- [Pushing MiniMax H3 quality on an RTX 3070 8GB](https://www.reddit.com/r/StableDiffusion/comments/1w6nwp4/pushing_minimax_h3_quality_on_an_rtx_3070_8gb/)（r/StableDiffusion r1）：上周是「永不断流的直播」，这周是 8GB 卡。同一个模型在时长和硬件下限两个方向被推。
- [DImension Testers: Aperture Portal (Minimax H3)](https://www.reddit.com/r/StableDiffusion/comments/1w6ik3v/dimension_testers_aperture_portal_minimax_h3/)（r3）· [[Experiment] I trained a model on childhood photos to simulate memory recall](https://www.reddit.com/r/StableDiffusion/comments/1w774mq/experiment_i_trained_a_model_on_childhood_photos/)（r2）· [Anime characters mixed with photorealistic backgrounds](https://www.reddit.com/r/StableDiffusion/comments/1w85dt9/anime_characters_mixed_with_photorealistic/)（r4）

---

## 本周观察

**厂商安全自测与外部检验的时间差。** 《Path to Astra》在发布前给出整套防线数字，外部 24 小时内就报出越狱。即使两者测的不是同一层，也说明安全数字需要第三方复核，否则发布后很快就会被挑战。

**「谁授权」只有一半有工程答案。** OIDC 解决了不再持有长期凭据，但「谁批准了这个动作、记录在哪」还没有成熟做法。做 agent 权限设计时两半都要讲。

**向非 AI 背景的人讲验证，借用他们已有的做法。** 统计社区处理「看起来有说服力但错」的分析已有一套方法，这比讲 AI 失效模式更容易被接受。

## 待追问题

1. TIP 越狱突破的是哪一层（模型拒答 / 系统级分类器 / auto-review）？OpenAI 有没有回应？这决定是「91.5% 有水分」还是「91.5% 测的不是这个」。
2. 约 3,200 个 agent 的留言板是新事件、旧事件转述，还是研究项目产物？
3. GPT-6 Astra 的定价与配额是什么？Pro 用户 24 小时后才拿到，说明在分批放量。
4. 《The benchmarks the big labs don't want you to see》里是什么？
5. AWS「Outage?」那条的规模与原因？

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 截至 2026-09-06 10:0x UTC。12/12 子版一次成功、282 帖唯一。逐个子版抓、目录 `rd13/` 为本次运行专属，已列 mtime 确认全部是今天 09:50–10:01。
- r/datascience 仅 9 帖（连续第 12 份截断）；r/statistics 23 帖（比近几份好）。
- 去重三个口径：A（新进榜）= 149；A′（新发布）= 130；B（对照最近 6 份的已引用）= 234。
- 距上一份（W36d，09-03 02:5x）79.1 小时。2 天空缺补跑（09-04 与 09-05 一次都没跑），AWS 09-04/09-05/09-06 三份都在（「AWS 活、其余死」第九次）。
- 发布日分布 08-30 → 09-06 恰好七天（24/44/42/42/51/37/41/1；08-30 那 24 条是当天 10:0x 之后发的，与 7 天滚动窗口一致），top-of-week 的 7 天跨度第五次被字面验证。
- 帖子年龄（节选）：GPT-6 Astra 发布帖 62.6h；AGI era 64.0h；GPT-6 is released 52.8h；benchmarks 63.8h；Pro user 39.0h；Portal 10.4h；Fable vs Astra 30.3h；越狱帖 14.9h；留言板帖 45.1h；NVIDIA 官宣 69.7h、彩蛋 46.9h；OIDC 33.5h；faulty analysis 36.6h；benchmarks don't want you to see 59.1h；AL2027 64.1h；Outage 67.1h。

#### 方法学：两个修正过的估计量在新间隔上通过验证

| 量 | 本次（79.1h）| 09-03 修正后的说法 | 是否符合 |
|---|---:|---|---|
| A/A′ | 1.15 | 「高于约 60 小时后稳定在 1.1–1.2 之间并不再变化」| 符合 |
| A′ 占榜单 → 反解驻留 | 46.1% → 7.2 天 | 「正确的报法是约 6–9 天」| 符合 |

这是两条修正第一次在新的有效区间间隔上被检验，都通过了。它没有给出新东西，这正是被修正过的判据应有的样子：08-31 与 09-03 各修了一端（短端不单调、长端不继续收缩），今天给出「无信息」的确认，是判据稳定下来的标志。

完整序列：

| 间隔 | A | A′ | A/A′ | A′ 占榜单 | 反解驻留 |
|---:|---:|---:|---:|---:|---:|
| 2.0h | 4 | 1 | 4.00 | — | —（失效区）|
| 6.3h | 12 | 1 | 12.00 | 0.4% | —（失效区）|
| 23.4h | 51 | 31 | 1.65 | 11.2% | 8.7 天 |
| 66.3h | 136 | 123 | 1.11 | 45.1% | 6.1 天 |
| 68.3h | — | — | 1.24 | 38.2% | 7.4 天 |
| **79.1h（本份）** | **149** | **130** | **1.15** | **46.1%** | **7.2 天** |
| 91.5h | — | — | — | 46.4% | 8.2 天 |
| 95.6h | 161 | 140 | 1.15 | 51.1% | 7.8 天 |
| 117.7h | 203 | 181 | 1.12 | 65.3% | 7.5 天 |

#### rank ≤5 未引用扫描：12 条、0 条实质

全部是已覆盖条目（如 `AWS Lambda SnapStart for container functions` 已在 09-03 AWS 日报记过）或职业/meme 帖。产出率 0%，低于 08-27 立的「空缺后 7–9%」预期。倾向的解释：本次空缺只有 2 天且 09-03 那份覆盖较宽，长期驻留帖里已没有未覆盖的。照旧值得跑（成本 72 条标题），但这是第二次接近空，那个 7–9% 的预期可能偏高；更可能的规律是产出率取决于上一份覆盖得多宽，而不是间隔。

#### 与旧笔记的连续性记录

- GPT-6：09-03 那份记为「待核实、不作为已发布的依据」；发布约在那次抓取后 20 小时。《Path to Astra》为 09-01 官方发布、09-03 深读，深读时写下的三处保留之一是「全部是 OpenAI 自测、无区间、无第三方复核」。时间线：09-01 安全页 → 09-03 发布 → 09-05 社区报 TIP 越狱。Fable 5.1 为 09-01 发布。
- 留言板：W33d 记过 AlignmentForum 的假说；09-03 记过 OpenAI 第一方确认该归因。列为待核实第二优先。
- NVIDIA：关掉 08-31 的 Open Question（「有没有官方公告」）。
- r/devops 连续第五周在同一族问题上；免费学习那条接 08-27「免费算力被担心关掉」。
- 似真推理：08-14 从 CaRL 记下，当时把那句原话标为「全篇最重要」。
- 就业焦虑：对比 09-03 的 `Is it naive to earn a degree in Statistics if I have next to no interest in AI?`；08-18 起记的「公众情绪转向」四个数据点为 Young People Hate AI CEOs / vibe shift / 学生占领游说办公室 / fast.ai 那篇第一人称。
- AL2027：09-04 AWS 分类器修正里处理过这条公告（它因主体无关键词而漂到 AI/ML，命中的是描述里字面 token `ai/ml`）。
- Language Models Can Control Their Own Attention：当日 HF 那份第 17 位（62▲），HF 与 r/MachineLearning 同日重合。
- 会议流程连续第十三份（此前：评审质量 → 评审者退出 → 流程不透明 → 结果泄露 → 审稿人后悔）。
- PSP 那条与 Puro-2B 的「一张 5090 + 5090 美元」是同一取向的两端。
- 拖延症研究取证与 HF 复现 2,200 篇是同一取向的个案版。
- r/programming 五条 0 条与 AI 相关（连续第六次）；09-03 它第一次把 AI 事故排进高位，本次回到常态。
- MiniMax H3 连续第十四份占据 r/StableDiffusion。

#### 自我怀疑

- 本份 149 条 A 里 GPT-6 Astra 相关约 12 条，全归进主线一；代价是 Astra 之外的模型/技术动态几乎没覆盖（Fable 5.1 的实测只提了一条对比帖）。
- rank≤5 扫描本次 0 条实质，见上。

</details>
