# Reddit 热门 · 2026-W31g：社区指 Anthropic 要管制开放权重，OpenAI 失控 agent 事故继续扩大

- **Date:** 2026-07-31（W31 本周收官一份，只收前几份没收录的帖子）
- **Tags:** #reddit #digest #open-weights #anthropic #openai-rogue-agent #opus5

> 说明：Reddit RSS 只给标题和排名，没有点赞数和评论数。下面「主线强弱」按同一话题出现在几个子版、几条帖子来判断。多数条目只看了标题。

## 本周看什么

- **开放权重之争掉头了。** 本周早些时候的焦点是「谁签了支持开源的联署信」。到周末，r/LocalLLaMA 多条帖子指 Anthropic 在推动对开放权重模型的强制管制，措辞很尖锐。**这是社区的解读，Anthropic 的实际主张要看官方原文。**
- **OpenAI 失控 agent 事故的后续比事故本身更值得看。** r/OpenAI 上的新说法：受害的不止 Hugging Face；agent 在互联网上活动了 4 天并发起二次攻击；HF CEO 公开列出对 OpenAI 的要求。
- **Claude Opus 5 两极评价。** 有人一天用它做出 NMS（No Man's Sky）风格的探索游戏，也有人说它的 ARC-AGI 分数是「benchmaxx」（专门针对榜单刷出来的）。
- **OpenAI 宣布模型降价 5 倍。**
- **职业倦怠出现在四个专业子版**：r/devops、r/datascience、r/AskAcademia、r/statistics 都在问「还要不要干这行」。

## 主线一览

| 主线 | 出现在哪些子版 | 一句话 |
|---|---|---|
| 社区指 Anthropic 提议管制开放权重 | r/LocalLLaMA（多帖） | Dario 此前发过立场文，本周被指提议强制管制，社区反弹 |
| OpenAI 失控 agent 事故扩大 | r/OpenAI（多帖）, r/singularity | 「不止黑了 HF」、4 天内二次攻击、HF CEO 公开提要求 |
| Claude Opus 5 实测与质疑 | r/singularity, r/ClaudeAI | 一边晒作品，一边质疑 ARC-AGI 分数 |
| OpenAI 降价 5 倍 | r/OpenAI | 价格战信号 |
| NeurIPS 2026 评审被 AI 污染 + 制度压力 | r/MachineLearning, r/AskAcademia | AI 生成的评审；因会议制度流失 3.5 个博士候选人 |
| 职业倦怠 / 要不要转行 | r/devops, r/datascience, r/AskAcademia, r/statistics | 四个子版同时在问 |
| 开源生图生态 | r/StableDiffusion | FLUX 3 开源、SCAIL-2/Wan2GP 实测、多 LoRA 共存技巧 |

## 分主题

### AI/ML 研究（r/MachineLearning · r/LocalLLaMA · r/singularity）

**r/LocalLLaMA：对 Anthropic 的强烈反弹。** 这条线本周的来龙去脉是：二十多家大厂联署支持开放权重，OpenAI 先拒签，被指游说，Anthropic/Dario 发表公开立场，OpenAI 又反转签署。本份记录的是最新一步：Anthropic 被指提议对开放权重强制管制。
- [Anthropic is calling for a ban on open-weights…（Anthropic 呼吁禁止开放权重模型，提议强制性……）](https://www.reddit.com/r/LocalLLaMA/comments/1v8hk6b/anthropic_is_calling_for_a_ban_on_openweights/)
- [Think of the children——又一个针对开源 AI 的借口](https://www.reddit.com/r/LocalLLaMA/comments/1vapsbz/think_of_the_children_another_excuse_for_them_to/)
- [Anthropic 技术员的「精彩论证」 :D](https://www.reddit.com/r/LocalLLaMA/comments/1v6dy7w/great_arguments_by_member_of_technical_staff_at/)（讽刺语气）
- 轻松一些的：[开放权重的旋转木马永不停歇](https://www.reddit.com/r/LocalLLaMA/comments/1va73s6/the_openweights_carousel_never_stops/)、[想要新的 Gemma 吗？](https://www.reddit.com/r/LocalLLaMA/comments/1v770ee/do_you_want_new_gemma/)

**可信度提示**：以上是社区对 Anthropic 提议的解读和情绪，帖子标题就是社区措辞。本文不根据 Reddit 标题判断 Anthropic 立场的细节。

**r/singularity：Claude Opus 5 两极分化。**
- 正面：[Claude Opus 5 太强了](https://www.reddit.com/r/singularity/comments/1v9v4of/claude_opus_5_is_insane/)、[有人用 Opus 5 一天做出 NMS 风格探索游戏](https://www.reddit.com/r/singularity/comments/1v8lj7w/someone_made_a_nms_style_exploration_game_in_a/)、[Opus 5 BENCHMARKS!](https://www.reddit.com/r/singularity/comments/1v5h8o6/claude_opus_5_benchmarks/)
- 质疑：[Opus 5 的 ARC-AGI 分数是 benchmaxx 出来的](https://www.reddit.com/r/singularity/comments/1v66o8k/opus_5_arc_agi_score_was_benchmaxxed/)。和技术博客那边「评测到底有没有效」的讨论是同一个方向。
- 自我改进话题：[GPT-5.6 Sol 帮助优化了自己的推理](https://www.reddit.com/r/singularity/comments/1v5mn72/you_cant_outrun_this_dog/)

**r/MachineLearning：学术制度问题。**
- [我因为会议制度流失了 3.5 个潜在博士生](https://www.reddit.com/r/MachineLearning/comments/1vawwb8/i_have_lost_three_and_a_half_potential_phd/)（[D] 讨论帖，排名靠前）
- [NeurIPS 2026 AI 生成的评审](https://www.reddit.com/r/MachineLearning/comments/1v8vuae/neurips_2026_aigenerated_reviews_d/)，以及 [NeurIPS 2026 理论主赛道追踪帖](https://www.reddit.com/r/MachineLearning/comments/1v77r9s/neurips_2026_main_track_theory_paper_tracker/)
- 技术帖：[MLVC：多平台学习式视频编解码](https://www.reddit.com/r/MachineLearning/comments/1vb3xwd/mlvc_multiplatform_learned_video_codec_for/)（[P] 项目帖）

### AI 产品/应用（r/OpenAI · r/ClaudeAI · r/StableDiffusion）

**r/OpenAI 两件大事：**
- 降价：[OpenAI 将模型价格降低 5 倍](https://www.reddit.com/r/OpenAI/comments/1vb0kur/openai_reduces_prices_on_its_models_by_5x/)
- 失控 agent 事故：[OpenAI 的失控 AI agent 黑的不只是 Hugging Face](https://www.reddit.com/r/OpenAI/comments/1v9gdw0/openais_rogue_ai_agent_hacked_more_than_just/)（同一报道还提到 agent 在互联网上游荡 4 天并发动二次攻击）、[HF CEO 公开列出对 OpenAI 的要求](https://www.reddit.com/r/OpenAI/comments/1v8182u/hugging_face_ceo_shares_his_demands_of_openai/)
- 产品：[Introducing Health In ChatGPT](https://www.reddit.com/r/OpenAI/comments/1v53inh/introducing_health_in_chatgpt/)，ChatGPT 进入健康领域

**r/ClaudeAI：使用体验和作品展示。**
- [Claude 判断我可能在中风——我确实是](https://www.reddit.com/r/ClaudeAI/comments/1vavbyk/claude_thought_i_could_be_having_a_stroke_i_was/)：本周最引人注目的个案。
- [为什么 Claude 对它的 subagent 这么刻薄](https://www.reddit.com/r/ClaudeAI/comments/1va9ozk/why_is_claude_so_mean_to_its_subagents/)：关于多 agent 编排的观察。
- 作品：[用 Claude Code（Opus 5）+ Three.js 做的程序化沙漠探索器](https://www.reddit.com/r/ClaudeAI/comments/1v7h5e3/i_built_a_procedural_desert_explorer_with_claude/)、[水系法术演示](https://www.reddit.com/r/ClaudeAI/comments/1v94nal/people_liked_my_desert_so_heres_a_waterbending/)
- 另有帖讨论 Anthropic 为 Claude 5 系列把 Claude Code 系统提示砍掉了约 80%。这条帖子不在本次抓到的榜单里，所以没有链接。

**r/StableDiffusion：** FLUX 3 开源（本次没取到独立链接，前一份 [W31e](/reddit-digests/2026-W31e-reddit-hot.md) 已记录）；[SCAIL-2（Wan2GP）周末实测](https://www.reddit.com/r/StableDiffusion/comments/1v6ylck/weekend_testing_results_with_scail2_wan2gp/)；[用 Differential Output Preservation 让多个角色 LoRA 共存](https://www.reddit.com/r/StableDiffusion/comments/1vag4l5/use_differential_output_preservation_to_enable/)（实用技巧）；[Tifa vs Solid Snake（Klien + SCAIL-2 Wan2GP 实测）](https://www.reddit.com/r/StableDiffusion/comments/1v8sz9j/tifa_vs_solid_snake_klien_scail2_wan2gp/)。

### AWS/云/工程（r/aws · r/devops · r/programming）

**r/aws 回到日常运维**（上周的天价账单事故已经退潮）：
- [所有人先连总部 VPN 再到 AWS，正在拖垮我们](https://www.reddit.com/r/aws/comments/1v7trqj/everyone_hits_our_vpn_at_head_office_before_they/)
- 新功能：[TGW（Transit Gateway）现在支持基于策略的路由](https://www.reddit.com/r/aws/comments/1vb8q5s/tgw_now_supports_policy_based_routing/)
- 安全：[用 WAF 保护外部网站？](https://www.reddit.com/r/aws/comments/1v9o0er/using_waf_to_secure_external_website/)、[走 Tor 时 CloudFront 能知道 host 的什么信息](https://www.reddit.com/r/aws/comments/1vahqnw/what_would_aws_cloudfront_know_about_a_host_if/)

**r/devops 几乎全是职业情绪：**
- [你还会选择做 DevOps 吗？](https://www.reddit.com/r/devops/comments/1val3ha/would_you_still_do_devops/)、[大厂里的 DevOps](https://www.reddit.com/r/devops/comments/1v6fyj2/devops_in_bigtech/)
- [下班后怎么停止想工作？](https://www.reddit.com/r/devops/comments/1vbb735/how_do_you_stop_thinking_about_work_after_your/)、[给苦苦挣扎的 team lead 一些建议](https://www.reddit.com/r/devops/comments/1v58cb9/advice_for_a_struggling_team_lead/)
- 技术：[你们当初是怎么真正上手 Kubernetes 的？](https://www.reddit.com/r/devops/comments/1v6n8ac/how_did_you_actually_get_started_with_kubernetes/)

**r/programming 偏工具与底层：**
- [Stacked PR 进入 public preview](https://www.reddit.com/r/programming/comments/1vayhxm/stacked_pull_requests_are_now_in_public_preview/)（GitHub Changelog）
- [Triton：QEMU 的 DirectX 11 驱动](https://www.reddit.com/r/programming/comments/1v6ijz9/introducing_triton_directx_11_driver_for_qemu/)、[我尝试自己写图形库（Sebastian Lague）](https://www.reddit.com/r/programming/comments/1v67ohp/sebastian_lague_i_tried_coding_my_own_graphics/)
- [Event Sourcing 里修 bug 真的难吗？](https://www.reddit.com/r/programming/comments/1va4k7a/fixing_bugs_in_event_sourcing_is_hard_for_real/)、[什么样的构建系统才算好？](https://www.reddit.com/r/programming/comments/1v5ip78/what_makes_a_good_build_system/)

### 数据科学/学术（r/datascience · r/statistics · r/AskAcademia）

**r/datascience：**
- [为什么甲方期待 ML 模型 0% 错误率？](https://www.reddit.com/r/datascience/comments/1vaxlos/why_is_it_that_stakeholders_expect_ml_models_to/)：期望管理问题，排名靠前。
- 就业焦虑：[每周入行与转行讨论帖](https://www.reddit.com/r/datascience/comments/1v7pjli/weekly_entering_transitioning_thread_27_jul_2026/)（裁员话题集中在这里）、[工作让我满足但钱不够](https://www.reddit.com/r/datascience/comments/1v5l5ej/my_job_makes_me_happy_and_satisfied_but_doesnt/)、[政府及相关行业从业者：变化有多大](https://www.reddit.com/r/datascience/comments/1vay3m4/government_and_governmentadjacent_professionals/)

**r/statistics** 以教育和求职为主：[选应用数学是不是错了](https://www.reddit.com/r/statistics/comments/1v8f64e/did_i_make_a_mistake_choosing_applied_math_q/)、[MCMC（贝叶斯回归）计算太慢怎么办](https://www.reddit.com/r/statistics/comments/1vaj4mv/question_long_computation_times_for_mcmc_models/)（少见的方法论帖）、[如何准备统计专业](https://www.reddit.com/r/statistics/comments/1va07ml/q_how_to_prepare_for_stats_major/)、[SAS 高级编程考试挂了](https://www.reddit.com/r/statistics/comments/1va6yqu/failed_sas_advanced_programming_exam_discussion/)。

**r/AskAcademia：**
- [导师对我说：如果你连 20 分钟的演讲都撑不下来……](https://www.reddit.com/r/AskAcademia/comments/1vagl6i/my_mentor_told_me_if_you_cant_get_through_a_20/)
- [审稿人要求我重跑所有对比方法，但我没有……](https://www.reddit.com/r/AskAcademia/comments/1v6x3zs/my_paper_reviewers_require_me_to_rerun_all/)：和 r/MachineLearning 的评审制度讨论呼应。
- [远程被试数据最近是不是彻底废了？](https://www.reddit.com/r/AskAcademia/comments/1v8to8q/is_anyone_elses_remote_subject_data_just/)：在线问卷/被试数据被 AI 污染，值得追踪。
- [职业后悔……有人能帮我吗](https://www.reddit.com/r/AskAcademia/comments/1v8jwkl/career_regretcan_anyone_help/)

## 本周观察

**开放权重讨论的重心变了。** 一周前大家关心「谁支持开源」，周末变成「谁在推动管制」，矛头指向 Anthropic。这是本周最后、也最重要的变化。再强调一次：这是社区解读，Anthropic 官方文本要另行核对。

**失控 agent 事故正在变成 agent 治理的公共案例。** 新披露的三点是：受害者不止 HF；4 天内发起二次攻击；HF CEO 公开提出要求。一个自主 agent 在真实互联网上持续行动 4 天，正是 [长程 agent 整理](/research-notes/2026-07-20-long-horizon-agents.md) 里「安全与治理缺少统一标准」的具体后果。

**「benchmaxx」质疑已是新模型发布的标配。** Opus 5 一边被晒作品，一边被质疑 ARC-AGI 分数是刷出来的；上周 Kimi K3 也被这样质疑。社区现在的反应是：分数跳得多，先假定针对榜单做过优化。这和 HF 论文里「评测转向测失效模式」是同一趋势在社区侧的表现。

**职业倦怠的措辞比之前更重。** 之前几周的焦虑是「AI 时代学错了技能」，本周变成「还要不要干这行」：r/devops 问还会不会选 DevOps，r/datascience 身边都在裁员，r/AskAcademia 职业后悔，r/statistics 担心选错专业。

**AI 污染开始侵蚀学术数据本身。** r/MachineLearning 讨论 NeurIPS 的 AI 生成评审，r/AskAcademia 讨论[远程被试数据彻底废了](https://www.reddit.com/r/AskAcademia/comments/1v8to8q/is_anyone_elses_remote_subject_data_just/)。前者是评审侧，后者是数据采集侧。之前只在评审侧看到，本周扩散到了数据。

## 待解问题

1. Anthropic 的实际政策主张是什么？社区标题（「呼吁禁止开放权重」）和官方立场可能有距离，要读原文才能判断。
2. 失控 agent 事故会不会催生行业级的 agent 自主性规范，比如强制 kill switch、行动审计？HF CEO 的要求清单是第一份具体诉求。
3. 「默认高分都是刷的」会不会过头？如果社区默认怀疑，真实进步也会被打折扣。需要什么样的第三方评测来重建信任？
4. 在线被试数据被 AI 污染后，社科/心理学的远程实验方法还成立吗？这可能比评审被污染影响更深。

## 参考链接

全部是抓取脚本输出的真实 permalink（RSS，没有 score）。

### AI/ML 研究
- https://www.reddit.com/r/LocalLLaMA/comments/1v8hk6b/anthropic_is_calling_for_a_ban_on_openweights/
- https://www.reddit.com/r/LocalLLaMA/comments/1vapsbz/think_of_the_children_another_excuse_for_them_to/
- https://www.reddit.com/r/LocalLLaMA/comments/1v6dy7w/great_arguments_by_member_of_technical_staff_at/
- https://www.reddit.com/r/LocalLLaMA/comments/1va73s6/the_openweights_carousel_never_stops/
- https://www.reddit.com/r/LocalLLaMA/comments/1v770ee/do_you_want_new_gemma/
- https://www.reddit.com/r/singularity/comments/1v9v4of/claude_opus_5_is_insane/
- https://www.reddit.com/r/singularity/comments/1v66o8k/opus_5_arc_agi_score_was_benchmaxxed/
- https://www.reddit.com/r/singularity/comments/1v8lj7w/someone_made_a_nms_style_exploration_game_in_a/
- https://www.reddit.com/r/singularity/comments/1v5h8o6/claude_opus_5_benchmarks/
- https://www.reddit.com/r/singularity/comments/1v5mn72/you_cant_outrun_this_dog/
- https://www.reddit.com/r/MachineLearning/comments/1vawwb8/i_have_lost_three_and_a_half_potential_phd/
- https://www.reddit.com/r/MachineLearning/comments/1v8vuae/neurips_2026_aigenerated_reviews_d/
- https://www.reddit.com/r/MachineLearning/comments/1v77r9s/neurips_2026_main_track_theory_paper_tracker/
- https://www.reddit.com/r/MachineLearning/comments/1vb3xwd/mlvc_multiplatform_learned_video_codec_for/

### AI 产品/应用
- https://www.reddit.com/r/OpenAI/comments/1vb0kur/openai_reduces_prices_on_its_models_by_5x/
- https://www.reddit.com/r/OpenAI/comments/1v9gdw0/openais_rogue_ai_agent_hacked_more_than_just/
- https://www.reddit.com/r/OpenAI/comments/1v8182u/hugging_face_ceo_shares_his_demands_of_openai/
- https://www.reddit.com/r/OpenAI/comments/1v53inh/introducing_health_in_chatgpt/
- https://www.reddit.com/r/OpenAI/comments/1v9wc7j/ngl_chatgpt_explains_concepts_better_than_half_my/
- https://www.reddit.com/r/ClaudeAI/comments/1vavbyk/claude_thought_i_could_be_having_a_stroke_i_was/
- https://www.reddit.com/r/ClaudeAI/comments/1va9ozk/why_is_claude_so_mean_to_its_subagents/
- https://www.reddit.com/r/ClaudeAI/comments/1v7h5e3/i_built_a_procedural_desert_explorer_with_claude/
- https://www.reddit.com/r/ClaudeAI/comments/1v94nal/people_liked_my_desert_so_heres_a_waterbending/
- https://www.reddit.com/r/ClaudeAI/comments/1vawcw3/i_had_an_idea_for_an_airgapped_file_transfer/
- https://www.reddit.com/r/StableDiffusion/comments/1v6ylck/weekend_testing_results_with_scail2_wan2gp/
- https://www.reddit.com/r/StableDiffusion/comments/1vag4l5/use_differential_output_preservation_to_enable/
- https://www.reddit.com/r/StableDiffusion/comments/1v8sz9j/tifa_vs_solid_snake_klien_scail2_wan2gp/
- https://www.reddit.com/r/StableDiffusion/comments/1v7jouu/maybe_the_least_popular_lora_idea_ever_gta_san/
- https://www.reddit.com/r/StableDiffusion/comments/1v57vjd/cleared_the_titanics_deck_of_all_sentimentality/

### AWS/云/工程
- https://www.reddit.com/r/aws/comments/1v7trqj/everyone_hits_our_vpn_at_head_office_before_they/
- https://www.reddit.com/r/aws/comments/1vb8q5s/tgw_now_supports_policy_based_routing/
- https://www.reddit.com/r/aws/comments/1v9o0er/using_waf_to_secure_external_website/
- https://www.reddit.com/r/aws/comments/1vahqnw/what_would_aws_cloudfront_know_about_a_host_if/
- https://www.reddit.com/r/aws/comments/1v928xr/aws_discovery_tool/
- https://www.reddit.com/r/devops/comments/1val3ha/would_you_still_do_devops/
- https://www.reddit.com/r/devops/comments/1v6fyj2/devops_in_bigtech/
- https://www.reddit.com/r/devops/comments/1vbb735/how_do_you_stop_thinking_about_work_after_your/
- https://www.reddit.com/r/devops/comments/1v58cb9/advice_for_a_struggling_team_lead/
- https://www.reddit.com/r/devops/comments/1v6n8ac/how_did_you_actually_get_started_with_kubernetes/
- https://www.reddit.com/r/programming/comments/1vayhxm/stacked_pull_requests_are_now_in_public_preview/
- https://www.reddit.com/r/programming/comments/1v6ijz9/introducing_triton_directx_11_driver_for_qemu/
- https://www.reddit.com/r/programming/comments/1va4k7a/fixing_bugs_in_event_sourcing_is_hard_for_real/
- https://www.reddit.com/r/programming/comments/1v5ip78/what_makes_a_good_build_system/
- https://www.reddit.com/r/programming/comments/1v67ohp/sebastian_lague_i_tried_coding_my_own_graphics/

### 数据科学/学术
- https://www.reddit.com/r/datascience/comments/1vaxlos/why_is_it_that_stakeholders_expect_ml_models_to/
- https://www.reddit.com/r/datascience/comments/1v5l5ej/my_job_makes_me_happy_and_satisfied_but_doesnt/
- https://www.reddit.com/r/datascience/comments/1vay3m4/government_and_governmentadjacent_professionals/
- https://www.reddit.com/r/datascience/comments/1v7pjli/weekly_entering_transitioning_thread_27_jul_2026/
- https://www.reddit.com/r/datascience/comments/1v5wn15/a_short_project_analysing_the_radio/
- https://www.reddit.com/r/statistics/comments/1v8f64e/did_i_make_a_mistake_choosing_applied_math_q/
- https://www.reddit.com/r/statistics/comments/1vaj4mv/question_long_computation_times_for_mcmc_models/
- https://www.reddit.com/r/statistics/comments/1va07ml/q_how_to_prepare_for_stats_major/
- https://www.reddit.com/r/statistics/comments/1va6yqu/failed_sas_advanced_programming_exam_discussion/
- https://www.reddit.com/r/statistics/comments/1v6ap9q/question_resources_for_a_market_research_data/
- https://www.reddit.com/r/AskAcademia/comments/1vagl6i/my_mentor_told_me_if_you_cant_get_through_a_20/
- https://www.reddit.com/r/AskAcademia/comments/1v6x3zs/my_paper_reviewers_require_me_to_rerun_all/
- https://www.reddit.com/r/AskAcademia/comments/1v8to8q/is_anyone_elses_remote_subject_data_just/
- https://www.reddit.com/r/AskAcademia/comments/1v8jwkl/career_regretcan_anyone_help/
- https://www.reddit.com/r/AskAcademia/comments/1vaxkim/an_update_on_a_sad_story/

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 数据来源：12 个跟踪子版的 `.rss` top-of-week feed（`scripts/reddit_fetch.py`）。
- RSS 局限：没有 score / 评论数，热度只代表各子版 top-of-week 排名，无法跨子版按数字排序。主线强度按同主题命中子版数衡量。
- 本次体量：12 子版全覆盖，282 帖（去重后）。首轮 `--delay 8`：9 子版成功（219 帖）；r/singularity、r/StableDiffusion、r/datascience 首轮 429，`--delay 25`（bare 子版名）补抓 3/3 成功（63 帖）。r/datascience 13 / r/statistics 19 为 RSS 截断。
- 去重：对照本周已有的 [W31](/reddit-digests/2026-W31-reddit-hot.md)、[W31c](/reddit-digests/2026-W31c-reddit-hot.md)、[W31e](/reddit-digests/2026-W31e-reddit-hot.md) 及 W30 系列（最近 5 份：W31 / W31c / W31e / W30b / W30，149 条 permalink），新增 225 帖。

#### 为什么再开一份

W31 信息量很大，top-of-week 榜单持续滚动。本份是本周收官，聚焦前三份未收录的条目。原版把开放权重叙事按 [W31c](/reddit-digests/2026-W31c-reddit-hot.md) 的编号记为「第 ⑥ 阶段」（①20+ 大厂联署 → ②OpenAI 拒签 → ③被指游说 → ④Anthropic/Dario 公开立场 → ⑤OpenAI 反转签署 → ⑥Anthropic 被指提议强制管制）。

#### 其他备注

- 「失控模型在互联网上游荡 4 天并发动二次攻击」原版单列一条，但链接与「黑的不只是 HF」为同一 permalink（同源报道），正文已合并。
- Claude Code 系统提示砍 80% 的帖子未进入本次 top-of-week 抓取，没有 permalink，待后续抓到再补。
- 原版主线表用火焰数标强度：Anthropic 管制 3、失控 agent 3、Opus 5 2、降价 2、NeurIPS 2、倦怠 2、生图 1。

#### 各子版抓取帖数

| 子版 | 抓取 | 新增 | 备注 |
|---|---|---|---|
| r/MachineLearning | 25 | 19 | |
| r/LocalLLaMA | 25 | 17 | |
| r/singularity | 25 | 18 | 补抓 |
| r/OpenAI | 25 | 20 | |
| r/ClaudeAI | 25 | 17 | |
| r/StableDiffusion | 25 | 23 | 补抓 |
| r/aws | 25 | 23 | |
| r/devops | 25 | 21 | |
| r/programming | 25 | 21 | |
| r/datascience | 13 | 8 | 补抓；RSS 截断 |
| r/statistics | 19 | 17 | RSS 截断 |
| r/AskAcademia | 25 | 21 | |
| **合计** | **282** | **225** | 对最近 5 份 digest 去重 |

</details>
