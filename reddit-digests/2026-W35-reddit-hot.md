# Reddit 热门 · 2026-W35：ARC-AGI-3 几天内冒出四个分数，GPT-5.6 Sol 降价

- **Date:** 2026-08-26（周三；08-22 到 08-25 没跑，本份覆盖约 5 天）
- **Tags:** #reddit #digest #benchmark #pricing #inference-hardware #agent-ops

> 说明：Reddit RSS 只给标题和排名，没有点赞数和评论数。「r7」表示帖子在该子版本周榜第 7 名（从 0 开始数）。下面的解读都只基于标题，没有读正文。

## 本期看什么

- **ARC-AGI-3 几天内出现了 13%、38%、95.5%、100% 四个分数。** r/singularity 上 NVIDIA 的 coding agent 号称拿了 100%。这些数字口径各不相同，不写清指标和子集就不能比。这个基准正在被快速「刷满」。
- **GPT-5.6 Sol API 降到每百万输入 4 美元、输出 20 美元。** 社区帖写的是「API 定价」，说明这可能是 OpenAI 自己的降价，而不只是 Bedrock 的限时促销。同一周 OpenAI 收紧了 Plus 用户的 5 小时限额，Anthropic 那边有人说用量「近乎无限」。
- **本地推理硬件密集发布**：小米 AI Cube（1.2TB/s 内存带宽）、Apple M5 Ultra Mac Studio（最高 512GB 统一内存），还有一条「Apple M5 Server」。在内存涨价的背景下，大容量统一内存更有吸引力。
- **「prompt 回滚在 staging 能用，别处都不行。」** 回滚 prompt 和回滚代码不是一回事：如果 prompt 已经改动过记忆、技能或上下文，换回旧 prompt 并不能让系统回到旧状态。
- **AAAI 2027 审稿人问：4 篇稿子都没代码，该拒吗？** 「无代码就拒稿」的讨论已经从社区提案走到了审稿人手上。

## 主线一：ARC-AGI-3 正在被快速刷满

[NVIDIA's coding agent scored 100% on ARC-AGI-3 interactive reasoning benchmark](https://www.reddit.com/r/singularity/comments/1vuhlhn/nvidias_coding_agent_scored_100_on_arcagi3/)（r/singularity r7）

ARC-AGI-3 是一个考交互式推理的基准。这几天在不同地方看到它的几个数字：

| 来源 | 数字 |
|---|---|
| OpenAI（经 Latent Space 转述，同天 tech-blogs） | 只加上保留推理过程和上下文压缩，GPT-5.6 Sol 从 13.3% 涨到 38.3% |
| Prime Agent 论文（同天 HF digest 精读） | RHAE Best@1 从 30% 涨到 95.5% |
| 本条（NVIDIA coding agent） | 100% |

这几个数指标口径各不相同：Prime Agent 用的是 RHAE Best@1（多次尝试取最好的一次），NVIDIA 那条只说「scored」。不知道哪个子集、哪个指标、跑几次取最好，「100%」和「38.3%」就没法比。这里只记「这个基准正在被快速刷满」这个趋势，不引用 100% 这个说法。

## 主线二：价格和额度

[New Sol API pricing - $4 per million input tokens and $20 per million output tokens](https://www.reddit.com/r/OpenAI/comments/1vx5mrz/new_sol_api_pricing_4_per_million_input_tokens/)（r/OpenAI r11）

数字和 08-22 AWS 日报记的完全一致：Bedrock 把 GPT-5.6 Sol 下调到每百万输入 4 美元、输出 20 美元（输入降 20%，输出降 33.3%）。当时记的是「Bedrock 促销价，至少到 2026-11-21」，但这条帖子写的是「New Sol API pricing」，说明可能是 OpenAI 自家 API 降价、Bedrock 跟进。是结构性降价还是限时活动，对客户材料的含义完全不同，需要核实。

同一周两家的用量限额方向相反：

- [5hr Limit is back for Plus users. $100 and $200 get a few more months.](https://www.reddit.com/r/OpenAI/comments/1vxnqaq/5hr_limit_is_back_for_plus_users_100_and_200_get/)（r/OpenAI r2）：OpenAI 对 Plus 用户恢复 5 小时限额，收紧。
- [Having unlimited tokens is wild](https://www.reddit.com/r/ClaudeAI/comments/1vuuiot/having_unlimited_tokens_is_wild/)（r/ClaudeAI r5）：Anthropic 这边有人说用量像没上限，放开。

单价在降，但用户实际能用多少是另一回事，那是商业决策。

## 主线三：芯片与本地推理硬件

[OpenAI Just Dropped Benchmarks for Their Own Chip, Jalapeño, and It's Beating Nvidia's](https://www.reddit.com/r/OpenAI/comments/1vyd7lv/openai_just_dropped_benchmarks_for_their_own_chip/)（r/OpenAI r14）

OpenAI 自研推理芯片 Jalapeño 的跑分。加上同天 tech-blogs 深读的 OpenAI 官方两篇和量子位转引的 SemiAnalysis 实测，一共三个来源。成本竞争正在往芯片层走：AMD 收购 Taalas、4.8 亿投端侧 agent 芯片、Anthropic 商谈以 60 亿收购 Decart、OpenAI 出货推理芯片，同周还有 Meta MTIA 300（Meta 第一款训练芯片）。

本地推理硬件同周也很热：

- [Xiaomi AI Cube announced with 1.2TB/s memory bandwidth](https://www.reddit.com/r/LocalLLaMA/comments/1vwvghi/xiaomi_ai_cube_announced_with_12tbs_memory/)（r/LocalLLaMA r1）
- [Apple introduces new Mac Studio with M5 Max and M5 Ultra - up to 512GB of unified memory](https://www.reddit.com/r/LocalLLaMA/comments/1vxzg6v/apple_introduces_new_mac_studio_with_m5_max_and/)（r3）
- [Apple M5 Server](https://www.reddit.com/r/LocalLLaMA/comments/1vx6ivx/apple_m5_server/)（r4）
- [Apple releases M5 ultra at 1.2TB/s bandwith](https://www.reddit.com/r/LocalLLaMA/comments/1vxzgyt/apple_releases_m5_ultra_at_12tbs_bandwith/)（r10）

内存 12 个月涨了 500%，「大容量统一内存加高带宽」这条路相对更划算。最值得留意的是「Apple M5 Server」：Apple 做服务器是个新方向。只有标题，规格未核实。

## 主线四：Qwen3.8-27B 的评价偏向正面

Qwen3.8-27B 发布时社区评价两极：有人说「和上一版一样」，有人说「改变游戏规则」。本份两条都偏后者：

- [Qwen 3.8 27B is a game changer.](https://www.reddit.com/r/LocalLLaMA/comments/1vvyacg/qwen_38_27b_is_a_game_changer/)（r/LocalLLaMA r6）
- [I gave Qwen 3.8 27B a reverse-engineering job I assumed needed a frontier model, and i…](https://www.reddit.com/r/singularity/comments/1vwaetf/i_gave_qwen_38_27b_a_reverseengineering_job_i/)（r/singularity r14）：这条更有价值，是一个具体任务的报告：本以为要前沿模型才能做的逆向工程。

仍然都是主观体感。要真正下结论，需要权重层面的比对或第三方基准。

发布节奏还在继续：[Qwen3.8-Flash-Next tomorrow](https://www.reddit.com/r/LocalLLaMA/comments/1vxwtyd/qwen38flashnext_tomorrow/)（r5）、[Qwen 3.8 Flash Next day 0 support from unsloth](https://www.reddit.com/r/LocalLLaMA/comments/1vxybmy/qwen_38_flash_next_day_0_support_from_unsloth/)（r11）。「明天发」和「首日支持」都不算发布，拿到实际权重才算。

## 主线五：prompt 回滚为什么会失败

[The prompt rollback worked in staging and nowhere else](https://www.reddit.com/r/devops/comments/1vxf82h/the_prompt_rollback_worked_in_staging_and_nowhere/)（r/devops r8）

回滚 prompt 和回滚代码不一样。它和两篇论文相关：

- **Co-Evolution 综述**的治理建议之一是「rollback to verified states」（回滚到验证过的状态）。
- **Evo-Bench** 附录 D 发现：三个模型里有两个最终定下的版本比自己曾经达到的最好版本更差。瓶颈不在做出改进，而在认出并留住改进。

这条帖子指出第三种问题：回滚动作本身在不同环境里效果不同。如果 prompt 是有状态系统的一部分（记忆、技能、上下文都可能被它改过），换回旧 prompt 不等于系统回到旧状态。只有标题，未读正文。

同子版另两条：[How do real companies securely give developers access to the development database?](https://www.reddit.com/r/devops/comments/1vv3h37/how_do_real_companies_securely_give_developers/)（r2，开发库权限怎么细分，和 Cloudflare 的「按任务 OAuth 授权」是同一层问题）、[Any devops or SRE engineers using AI agents?](https://www.reddit.com/r/devops/comments/1vw1t7p/any_devops_or_sre_engineers_using_ai_agents/)（r3，运维圈的 agent 采用情况）。

## 主线六：AWS 账号与容量

[AWS Account Suspended ("Related to previously closed accounts") – Business Critical](https://www.reddit.com/r/aws/comments/1vxvk29/aws_account_suspended_related_to_previously/)（r/aws r5）

停号理由是「与此前已关闭的账号有关」。以往的投诉形态是「付了钱系统说没付」「自动准入挡住了我」「计量产生了没激活产品的费用」；这次是因关联被连坐，判定依据不是本账号的行为，而是它和别的账号的关系。用户单方陈述。

同子版：

- [Found over a grand a month of orphaned AWS resources](https://www.reddit.com/r/aws/comments/1vwxn2y/found_over_a_grand_a_month_of_orphaned_aws/)（r7）：发现每月一千多美元的孤儿资源。
- [Unable to launch g6e.12xlarge in any EU region and az, InsufficientInstanceCapacity](https://www.reddit.com/r/aws/comments/1vvdj7i/unable_to_launch_g6e12xlarge_in_any_eu_region_and/)（r10）：欧洲所有区域都开不出这款 GPU 实例。这是 GPU 产能紧张的一线证据。
- [What is the AWS equivalent for AI agents?](https://www.reddit.com/r/aws/comments/1vwcemv/what_is_the_aws_equivalent_for_ai_agents/)（r8）：AgentCore 推出快一年了，从业者还在问这个，说明定位没传达到位。
- [Amazon EC2 beta (20 years ago today)](https://www.reddit.com/r/aws/comments/1vxoknc/amazon_ec2_beta_20_years_ago_today/)（r0）：EC2 测试版 20 周年。
- [CloudFront can go to your closest S3 bucket now](https://www.reddit.com/r/aws/comments/1vu02z7/cloudfront_can_go_to_your_closest_s3_bucket_now/)（r3）：对应 08-21 AWS 日报的「CloudFront 支持对 S3 多区域访问点使用 OAC」，CloudFront 可以自动回源到最近的 S3 桶。

## 主线七：网上三分之一内容是 AI 写的？

[A Third of the Post-ChatGPT Web Is AI-Written, Pew Finds.](https://www.reddit.com/r/OpenAI/comments/1vw7x0k/a_third_of_the_postchatgpt_web_is_aiwritten_pew/)（r/OpenAI r10）

这是第一个来自知名研究机构（Pew）的量化说法。它和两头的证据都对得上：供给侧有 Stack Overflow 提问量下降 99%、亚马逊在实体书里找语料；检测侧有水印在代码和事实类文本上最弱、MIT 发现生成图常常追不回训练数据、视频检测器三类方法都不能稳定泛化。

**但「三分之一」最需要追问方法。** 怎么判定一个网页是 AI 写的？如果用的是 AI 检测软件那类风格判别器，误判率直接决定这个数。Anthropic 也说过「没有水印不意味着不是 AI 生成」。所以只记标题，不引用这个数字。

相关：[Implementing Watermarking for Language Models [P]](https://www.reddit.com/r/MachineLearning/comments/1vw18ys/implementing_watermarking_for_language_models_p/)（r/MachineLearning r12），社区里有人动手实现大模型水印，和上周 Raschka 的「从零实现」系列是同一类。

## 主线八：会议与学术诚信

- [Reviewing 4 papers for AAAI 2027 and none have code, Reject? [D]](https://www.reddit.com/r/MachineLearning/comments/1vxryws/reviewing_4_papers_for_aaai_2027_and_none_have/)（r4）：「无可复现代码就直接拒稿」的讨论，先是社区提案，再是对 AAAI 的质询（「AAAI 2027 Review: No code submission?」），这次是审稿人真的要做决定。HF 复现 2,200 篇论文那次给过数字：约 12.6% 的论文因代码或数据缺失，结论既无法证实也无法证伪。
- [AAAI 2027 Reviewer Bidding and Assignment Integrity [D]](https://www.reddit.com/r/MachineLearning/comments/1vwujcy/aaai_2027_reviewer_bidding_and_assignment/)（r6）：关注点从评审质量上移到审稿分配机制本身是否公正。
- r/AskAcademia 的学术诚信与出版经济学话题：[Nature retracts climate change paper almost two years after publication](https://www.reddit.com/r/AskAcademia/comments/1vy6h92/nature_retracts_climate_change_paper_almost_two/)（r2）、[Was Open Access publishing the wrong direction?](https://www.reddit.com/r/AskAcademia/comments/1vwxonx/was_open_access_publishing_the_wrong_direction/)（r6）、[What do journals do with our money?](https://www.reddit.com/r/AskAcademia/comments/1vx3fam/what_do_journals_do_with_our_money/)（r1）、[Fighting Goliath: Senior ex-supervisor stole my PhD research](https://www.reddit.com/r/AskAcademia/comments/1vxr3ip/fighting_goliath_senior_exsupervisor_stole_my_phd/)（r5）。

## 其余帖子

### 成本与效率实测

- [Does telling an LLM to "be concise" actually save you money? We measured it across 9 m…](https://www.reddit.com/r/MachineLearning/comments/1vulfei/does_telling_an_llm_to_be_concise_actually_save/)（r3）：「叫模型简洁点」到底能不能省钱，测了 9 个模型。此前见过的单点例子是 Simon Willison 实测 Qwen3.8-27B 默认 `xhigh` 推理档位，「画一个圆」就用了 22K token 推理。不知道这篇的结论方向。
- [I developed my own quantized LLM from scratch, trained on 30B tokens, deploys in 60 MB](https://www.reddit.com/r/MachineLearning/comments/1vv2nkh/i_developed_my_own_quantized_llm_from_scratch/)（r/MachineLearning r0）：30B token 训练、部署只要 60MB 的自研量化模型。
- [Continual Learning of Frontier Models for SovereignAI. Tech Report + Open Weights Mode…](https://www.reddit.com/r/MachineLearning/comments/1vxvzju/continual_learning_of_frontier_models_for/)（r9）：主权 AI 加持续学习，带技术报告和开放权重。和 Mistral×HUMAIN、「主权云成为架构问题」是一条线。
- [I irradiated LLMs and found that they die really quickly](https://www.reddit.com/r/LocalLLaMA/comments/1vx2fhz/i_irradiated_llms_and_found_that_they_die_really/)（r12）：给模型权重「加辐射」的鲁棒性实验，没见过的做法。

### 模型与产品

- [A stealth model called Ox-Alpha has been released, outperforming Fable on SWE.](https://www.reddit.com/r/singularity/comments/1vu87p5/a_stealth_model_called_oxalpha_has_been_released/)（r13）：匿名模型 Ox-Alpha 号称在 SWE 上超过 Fable，来源不明。
- [Sam Altman with some sad statements about AI](https://www.reddit.com/r/singularity/comments/1vwju3e/sam_altman_with_some_sad_statements_about_ai/)（r4）。
- [GPT 5.6 Got Massively Upgraded Without an Announcement](https://www.reddit.com/r/OpenAI/comments/1vvie4v/gpt_56_got_massively_upgraded_without_an/)（r8）：「没公告的静默升级」几乎没法核实，只记它反复出现（上周也有「Did GPT 5.6 Sol get secretly upgraded?」）。
- [Disrupting a new covert influence campaign from Russia](https://www.reddit.com/r/OpenAI/comments/1vxw9vt/disrupting_a_new_covert_influence_campaign_from/)（r13）：OpenAI 官方打击俄罗斯隐蔽舆论行动，同天 tech-blogs 也收了这篇。

### 让 agent 长期自己跑

- [Two weeks ago I gave Claude a domain and told it to build whatever it wanted. I finall…](https://www.reddit.com/r/ClaudeAI/comments/1vuhvta/two_weeks_ago_i_gave_claude_a_domain_and_told_it/)（r8）：给 Claude 一个域名让它自由建站，跑了两周。agent 正从一次调用变成长期进程，此前的例子有 Ouroboros 跑 161 天、AgentCore 单会话 14 天、StateM 的 22 小时开发运行。
- [Indeed laid off my pregnant wife, so I built a job search competitor with Claude](https://www.reddit.com/r/ClaudeAI/comments/1vx4kn7/indeed_laid_off_my_pregnant_wife_so_i_built_a_job/)（r9）、[Week 4 of making my fishing game entirely with AI](https://www.reddit.com/r/ClaudeAI/comments/1vxdnw6/week_4_of_making_my_fishing_game_entirely_with_ai/)（r11，同一系列已连续出现三份）、[decayfmt - A file format which corrupts a little every time you open it](https://www.reddit.com/r/ClaudeAI/comments/1vuh7rl/decayfmt_a_file_format_which_corrupts_a_little/)（r7，每打开一次就损坏一点的文件格式）。

### 统计社区在讨论 agent 评估缺的东西

- [[Software] How to test if your numerical code is mathematically correct?](https://www.reddit.com/r/statistics/comments/1vxavkm/software_how_to_test_if_your_numerical_code_is/)（r1）：怎么验证数值代码在数学上是对的。这就是「怎么验证一个输出是对的」在数值计算圈的版本。agent 那边的答案是证据、闸门、复验、外部参照；统计这边把它当成有标准做法的工程问题。
- [[Question] Low Inter-Rater Reliability (ICC): Better to use single observer data or av…](https://www.reddit.com/r/statistics/comments/1vul2cv/question_low_interrater_reliability_icc_better_to/)（r9）：评分者之间一致性低时用单人数据还是平均。这就是「多个 LLM 裁判意见不一怎么办」的统计学版本。此前 Mechanist 那篇报了三对裁判的配对分数和 Spearman ρ，OSReward 测出裁判间差异很大。
- [[Discussion] Does NO causation necessarily mean confounding relationship?](https://www.reddit.com/r/statistics/comments/1vvx2kf/discussion_does_no_causation_necessarily_mean/)（r10）、[[Question] Ambiguity in outcome incidence reporting, meta-analysis](https://www.reddit.com/r/statistics/comments/1vy7032/question_ambiguity_in_outcome_incidence_reporting/)（r12）。

### 其他

- **人形机器人**：[9.3 seconds…Humanoid robots now run faster than humans](https://www.reddit.com/r/singularity/comments/1vvhlfi/93_secondshumanoid_robots_now_run_faster_than/)（r/singularity r0）、[100m Hurdles Final](https://www.reddit.com/r/singularity/comments/1vx7hk4/100m_hurdles_final/)（r1）。「比人跑得快」要打折，赛道、规则、能耗都不清楚。
- [An unusual parade was held in Kyiv… ground-based robotic systems, maritime…](https://www.reddit.com/r/singularity/comments/1vx443u/an_unusual_parade_was_held_in_kyiv_it_featured/)（r9）：基辅的军用机器人游行。
- [13 students were arrested after occupying OpenAI's new D.C. lobbying office for 2 hour…](https://www.reddit.com/r/OpenAI/comments/1vv9glb/13_students_were_arrested_after_occupying_openais/)（r6）：13 名学生占领 OpenAI 华盛顿游说办公室后被捕。公众对 AI 行业的不满从线上走到了线下（此前有「Young People Hate AI CEOs」「Major vibe shift」、fast.ai 的第一人称文章）。
- r/StableDiffusion 仍是 MiniMax H3 的天下，内容已转向工具化：[Prompt Composer 大更新](https://www.reddit.com/r/StableDiffusion/comments/1vuty3p/big_update_to_the_free_minimax_h3_prompt_composer/)、[sprites 动画](https://www.reddit.com/r/StableDiffusion/comments/1vw755b/minimax_h3_helps_me_with_sprites_animation/)、[Gaussian Splatting 测试](https://www.reddit.com/r/StableDiffusion/comments/1vxu1ho/gaussian_splatting_test_with_minimax_h3/)、[本地跑](https://www.reddit.com/r/StableDiffusion/comments/1vw7l4n/fixed_my_trauma_with_minimax_h3_local/)。
- r/programming：[EVE Online: The Move to Python 3](https://www.reddit.com/r/programming/comments/1vxz0z4/eve_online_the_move_to_python_3_begins/)、[Your executable is a SQLite database](https://www.reddit.com/r/programming/comments/1vx81cr/your_executable_is_a_sqlite_database/)（两条 tech-blogs 也收了）；[How To Report A Bug So It Actually Gets Fixed](https://www.reddit.com/r/programming/comments/1vwb745/how_to_report_a_bug_so_it_actually_gets_fixed/)（r8），怎么提 bug 才会被修，对应「提交成本低于审核成本」的提交端。
- [The amount of activity on GitHub right now is crazy. Thoughts?](https://www.reddit.com/r/singularity/comments/1vv79k5/the_amount_of_activity_on_github_right_now_is/)（r12）。

## 本期观察

**分数和价格都要先问口径。** ARC-AGI-3 的四个数字、Sol 的降价是 API 还是促销、Pew 的「三分之一」用什么方法判定，三件事是同一个问题：一个数离开了它的定义就没法用。这周正好有三个现成例子，适合拿来做「报数必须写口径」的教学材料。

**「能改自己的系统」带来新的运维难题。** prompt 回滚失败、Evo-Bench 发现系统留不住自己最好的版本，都说明：一旦 agent 有了记忆和技能这类状态，版本管理就不再是换回一个文件那么简单。

## 待跟进

1. ARC-AGI-3 四个数字（13.3% / 38.3% / 95.5% / 100%）各是什么口径？目前只知道 Prime Agent 的是 RHAE Best@1。
2. Sol 的 4/20 美元是 OpenAI API 定价还是 Bedrock 限时促销（08-22 记的截止日是 11-21）？
3. 「prompt 回滚在别处不工作」的机制是什么？如果是 prompt 已改动过记忆或技能，这会给「回滚到验证过的状态」加一条实践限制。
4. Pew 用什么方法判定网页是 AI 写的？如果靠风格判别器，误判率就决定这个数字。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 截至 2026-08-26 03:0x UTC；距上一份（W34d，08-21 05:23）约 117.7 小时（4.9 天）。
- 12/12 子版，277 帖唯一。主抓 `--delay 10` 得 8/12；失败的 singularity / StableDiffusion / programming / AskAcademia 逐个补抓 4/4，连续第八次成功。
- r/datascience 仅 8 帖（连续第 10 份严重截断）；r/statistics 19 帖。
- 去重：A（新进榜）= 203 ／ A′（新发布）= 181 ／ B（对照最近 5 份的 172 条已引用）= 243。
- 本份是 4 天空缺补跑（08-22~08-25 Reddit 一次都没跑），而 AWS 08-21~08-25 五天都在跑：「AWS 活、其余死」第六次，且发生在 08-24 那次全新重建之后。
- Reddit 这次兜住了：发布日期分布是 08-19 → 08-25 整七天（40/51/40/28/33/45/40 帖），正是 top-of-week 7 天跨度。08-18 立的判据（「7 天是硬边界，1 天只是舒适值」）在 4.9 天空缺上得到验证。但空缺期内进过榜又掉出 top-25 的帖子仍测不到。

#### A/A′ 与「榜单饱和」结论的更正

| 间隔 | A（新进榜）| A′（新发布）| A/A′ | A′ 占榜单比例 |
|---:|---:|---:|---:|---:|
| 2.0 小时 | 4 | 1 | 4.00 | — |
| 68.3 小时（2.8 天） | 152 | 123 | 1.24 | 123/322 = 38.2% |
| 91.5 小时（3.8 天） | — | 128 | — | 128/276 = 46.4% |
| 117.7 小时（4.9 天） | 203 | 181 | 1.12 | 181/277 = 65.3% |

1. A/A′ 继续单调收缩（4.00 → 1.24 → 1.12），与「短窗口变化来自旧帖爬升、长窗口来自新帖」一致，看起来渐近趋于 1。
2. 更正 W34d 的一句话。当时写：「68.3h 的 123 与 91.5h 的 128 只差 5 帖——榜单容量饱和（12×25=300 个位置）现在有了很干净的证据：间隔从 68 小时拉到 91 小时，几乎拿不到更多东西。」这站不住：两个数来自大小不同的池（322 帖 vs 276 帖），比原始条数是错的口径。换成「新发布占榜单比例」后，2.8 天 38.2%、3.8 天 46.4%、4.9 天 65.3%，大致随间隔线性增长，与「榜单存约 7 天、大致均匀换血」自洽，不支持「三天就饱和」。
3. 根因：拿两个分母不同的绝对数做比较。这和收集过的「成本口径不一致」同族（BDH-CQ 的自算硬件 vs API 报价 / SKILLER 的价目表比值 / 缓存命中 50× / Anthropic 的 gross vs net），只是这次两个数是自己产生的。
4. 实用结论不变（每天一跑；7 天是硬边界），理由换成「7 天之后开始永久丢」。

#### rank ≤ 5 扫描

本次捞到 11 条、约 1 条实质（≈9%，即 CloudFront 那条，A′ 漏掉），与上次 3/41≈7% 一致。低但非零，值得保留这个廉价检查。

#### 线索编号与交叉引用（原文）

- 「ARC-AGI-3 在一个 digest 周期里从 13% 冲到 100%」：这是这两周的口径判据第一次能用来解读一条社区新闻。
- Sol 降价：08-22 从 AWS 日报记的是 Bedrock 促销价，本份社区帖提示需要更正口径；与 W33 的更正（「单位成本」与「实际能用多少」是两件事）同一逻辑。
- 成本战线上移到硅片：OpenAI 芯片为第三个来源。
- Qwen3.8-27B：从 W34 开始追「identical vs game changer」分裂，「identical 指什么」列为最高优先待核实，已挂三份；本份无新的 identical 主张。「明天发 / day 0 支持」不构成状态更新按 W33f 的教训处理。
- AWS 账号线第 17 个数据点。
- 来源可检测性线：Pew 为第一个知名机构量化主张；判据是「无密钥的风格判别 ≠ 有密钥的统计检验」。
- 会议流程线连续第九份：W32b 社区提案 → W33d 对 AAAI 的质询 → 本份审稿人面对决定。
- 「算力分配在四个层面都是错的」：「be concise」实验对应其中「单题·配置侧」。
- 统计社区连续第四份「在教 agent 评估侧缺的东西」。
- 公众情绪转向线第四个数据点，首次是线下行动。
- MiniMax H3 连续第十份占据 r/StableDiffusion。
- 人形机器人与 W34d 记的「WRC 事故 vs 成果」中英不对称是同一事件群。

#### 原文待跟进第 5 条

A/A′ 的三个点（4.00 / 1.24 / 1.12）能否拟合「从发布到进 top-25 的典型延迟」？若能估出，就能知道「每天一跑」会系统性漏掉哪类帖子。

</details>
