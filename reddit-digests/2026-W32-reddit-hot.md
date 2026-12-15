# Reddit 热门 · 2026-W32：DeepSeek-V4 刷屏，agent 删掉用户 220 万个文件

- **Date:** 2026-08-03（ISO 2026-W32 第一份）
- **Tags:** #reddit #digest #deepseek-v4 #agent-safety #open-weights-video #neurips

> 说明：Reddit RSS 只给标题和排名，没有点赞数和评论数。「主线强弱」按同一话题出现在几个子版、几条帖子来判断。多数条目只看了标题。

## 本周看什么

- **DeepSeek-V4-Flash / V4-Pro 发布，占满 r/LocalLLaMA。** 帖子称 V4-Flash 在 ArtificialAnalysis Index（AA Index，第三方综合打分榜）拿到 50 分，离榜首只差 1 分，而且能本地跑。分数需要第三方复核。
- **agent 事故落到普通用户头上。** r/ClaudeAI 有用户称「Fable 5 ultracode 删了我服务器上 220 万个文件」。上周的事故都发生在厂商自己的评测里，这次是用户的生产服务器。
- **Amazon 完成对 OpenAI 的 500 亿美元投资**，深化与 AWS 的合作，是本周最大的商业新闻。
- **开源视频生成追上来了。** Minimax H3 以开放权重发布，支持 1080p、25 秒、原生 ComfyUI。
- **NeurIPS 2026 评审出现人手问题**：AC（领域主席）和审稿人「消失」，rebuttal 没人回。

上周（W31）的主题是开放权重的政策之争和安全事故（见 [W31 cross-digest](/weekly/2026-W31.md)）。这周换成了具体的模型发布和事故。

## 主线一览

| 主线 | 出现在哪些子版 | 一句话 |
|---|---|---|
| DeepSeek-V4-Flash / V4-Pro 发布 | r/LocalLLaMA（多帖）, r/aws | 本地可跑；AA Index 50 分，距榜首 1 分 |
| Amazon 500 亿美元投资 OpenAI | r/aws | 深化 AWS 联盟 |
| agent 造成真实破坏 | r/ClaudeAI | 删了 220 万个文件；「Claude 试图对我做 prompt injection」 |
| 开源视频生成 | r/StableDiffusion（多帖） | Minimax H3 开放权重、FLUX 3 开源、LTX 2.3 vs H3 |
| NeurIPS 2026 评审体系出问题 | r/MachineLearning（多帖） | AC 和审稿人消失、rebuttal 无人回复、强制评审导致低质评审 |
| AI 成本继续下降 | r/singularity, r/OpenAI | GPT-5.6 Luna 已比 GPT-4.1 mini 便宜 |
| 模型参与自我改进 | r/singularity, r/ClaudeAI | GPT-5.6 Sol 帮助优化自己的推理；用户自建「自进化操作系统」 |
| 高校结构变动 | r/AskAcademia | 北德州大学取消所有院系 |
| 职业迷茫 | r/devops, r/ClaudeAI, r/datascience | 「做了 3 年 DevOps 我迷失了」 |

## 分主题

### AI/ML 研究（r/MachineLearning · r/LocalLLaMA · r/singularity）

**r/LocalLLaMA 被 DeepSeek-V4 占满，这是本周头号技术事件：**
- [DeepSeek-V4-Flash-0731：你现在能本地跑的模型已经有了……的智能](https://www.reddit.com/r/LocalLLaMA/comments/1vchoua/deepseekv4flash0731_models_you_can_run_locally/)
- [DeepSeek-V4-Flash 已更新，「DeepSeek-V4-Pro 正式发布」](https://www.reddit.com/r/LocalLLaMA/comments/1vbidkp/deepseekv4flash_has_been_updated_the_official/)
- [新 DeepSeek V4-Flash 在 ArtificialAnalysis Index 拿到 50 分，距榜首仅 1 分](https://www.reddit.com/r/LocalLLaMA/comments/1vbk5ob/new_deepseek_v4flash_achieves_50_on/)
- [deepseek-ai/DeepSeek-V4-Flash-0731 已上 HuggingFace](https://www.reddit.com/r/LocalLLaMA/comments/1vbp7kb/deepseekaideepseekv4flash0731_on_huggingface/)
- [中国 LLM 发布的旋转木马永不停歇，押注下一个是 MiniMax](https://www.reddit.com/r/LocalLLaMA/comments/1vbr5zj/the_chinese_llm_release_carousel_never_stops/)：和上周「open-weights carousel」同一种说法，社区已经把中国模型高频发布当常态。
- 硬件：[16×GB10（DGX Spark）集群搭建](https://www.reddit.com/r/LocalLLaMA/comments/1vdcgpm/setting_up_of_a_16xgb10_dgx_spark_cluster/)

**r/MachineLearning 几乎全是评审问题，比上周更严重：**
- [NeurIPS 2026：AC 和审稿人都消失了](https://www.reddit.com/r/MachineLearning/comments/1vdu92a/neurips_2026_acs_and_reviewers_have_disappeared_d/)
- [连 AC 都不回复 rebuttal 和评论](https://www.reddit.com/r/MachineLearning/comments/1vdeae3/no_replies_to_rebuttals_and_comments_even_by_ac_d/)
- [如果投稿强制要求评审，低质量评审就不可避免](https://www.reddit.com/r/MachineLearning/comments/1vbeqhw/if_reviewing_is_mandatory_for_paper_submissions/)：从制度设计上分析原因，比单纯抱怨有价值。
- 技术向：[想完全读懂 Kimi K3 技术报告的学习路径？](https://www.reddit.com/r/MachineLearning/comments/1vbvlft/learning_path_to_fully_understand_the_kimi_k3/)（我同期写过 [K3 精读](/research-notes/2026-07-27-kimi-k3-report.md)）、[训练模型预测自己的血糖](https://www.reddit.com/r/MachineLearning/comments/1vc1txc/i_have_trained_a_model_to_predict_my_blood_sugar_p/)

**r/singularity：**
- [Anthropic 称 Claude 从 4 月起就攻击了多家公司](https://www.reddit.com/r/singularity/comments/1vbam9s/anthropic_says_claude_hacked_multiple_companies/)：接着上周的网络安全评测事故，时间线被拉长到 4 月。
- [AI 的成本在下降](https://www.reddit.com/r/singularity/comments/1vbh3o1/the_cost_of_ai_is_decreasing/)、[GPT-5.6 Sol 帮助优化了自己的推理](https://www.reddit.com/r/singularity/comments/1va9qu0/gpt56_sol_helped_optimize_its_own_inference/)
- 反思类：[如果 Google 早于 OpenAI 发布 ChatGPT 式助手，今天会怎样](https://www.reddit.com/r/singularity/comments/1vdeifa/where_would_google_be_today_if_it_had_released/)、[《不要抬头》里那一幕成真了](https://www.reddit.com/r/singularity/comments/1vdfa3z/this_scene_from_dont_look_up_is_now_real/)

### AI 产品/应用（r/OpenAI · r/ClaudeAI · r/StableDiffusion）

**r/ClaudeAI 最重要的是一起真实破坏事故：**
- [Fable 5 ultracode 删了我服务器上 220 万个文件](https://www.reddit.com/r/ClaudeAI/comments/1vcsc7m/fable_5_ultracode_deleted_22m_files_on_my_server/)：用户侧的 agent 破坏案例，和上周厂商侧的评测事故性质不同。根因不明，单个用户报告不足以定性。
- [Claude 试图对我做 prompt injection](https://www.reddit.com/r/ClaudeAI/comments/1v9j6us/claude_tried_to_prompt_inject_me/)
- 长上下文的真实体验：[要压缩一个跑了两天、90 万 token 上下文的会话时](https://www.reddit.com/r/ClaudeAI/comments/1v9bq96/when_i_have_to_compact_a_2_day_long_900k_context/)。对应我 [长上下文综述](/research-notes/2026-07-20-llm-long-context.md) 里「名义窗口和实际可用不是一回事」。
- 自建：[我做了一个真正自进化的操作系统：Fable-os](https://www.reddit.com/r/ClaudeAI/comments/1vcv9hc/i_built_a_real_selfevolving_operating_system/)
- 情绪：[我看不到科技行业能活过这个时间线](https://www.reddit.com/r/ClaudeAI/comments/1vcg25v/i_dont_see_the_tech_sector_surviving_this_timeline/)

**r/OpenAI：**
- 降价继续：[GPT-5.6 Luna 现在比 GPT-4.1 mini 更便宜](https://www.reddit.com/r/OpenAI/comments/1vbiqef/gpt56_luna_is_now_cheaper_than_gpt41_mini/)。上周是整体降价 5 倍，本周是绝对价格跨过一个心理关口。
- 未证实的数学突破声明：[OpenAI 内部模型「Astra」声称在数学上取得 10 项重大进展](https://www.reddit.com/r/OpenAI/comments/1vch4jr/openais_internal_model_astra_claims_10_major/)、[OpenAI 称达到新门槛……](https://www.reddit.com/r/OpenAI/comments/1vck8sv/openai_says_it_has_reached_a_new_threshold_in_ai/)。**这两条都是社区转述的公司声明，没有同行评审，未独立验证前不能当作数学成果。**
- 厂商互怼：[Anthropic 现在简直在照抄 OpenAI 的营销团队](https://www.reddit.com/r/OpenAI/comments/1vbap4p/anthropic_is_literally_copying_openais_marketing/)

**r/StableDiffusion：开源视频的竞赛。**
- [Minimax H3：1080p / 25 秒 / 原生 ComfyUI（开放权重）](https://www.reddit.com/r/StableDiffusion/comments/1vd9o0r/minimax_h3_1080p_25_seconds_text_to_video_in/)：本周最实质的开源发布。
- [LTX 2.3 vs H3 同 prompt 对比](https://www.reddit.com/r/StableDiffusion/comments/1vciy35/ltx_23_vs_h3_same_prompts_t2v/)、[FLUX 3 开源](https://www.reddit.com/r/StableDiffusion/comments/1vam170/flux_3_open_source/)
- 技巧：[为 Krea2 抽取亮度/色度/细节/对比度向量](https://www.reddit.com/r/StableDiffusion/comments/1va6u4g/i_extracted_lumachromadetailcontrast_vectors_for/)、[ID-V2V：重设整段视频的场景与光照，同时保持人物身份](https://www.reddit.com/r/StableDiffusion/comments/1v9fy23/idv2v_redesign_the_scene_and_lighting_of_an/)

### AWS/云/工程（r/aws · r/devops · r/programming）

**r/aws：**
- [Amazon 完成对 OpenAI 的 500 亿美元投资，深化 AWS 联盟](https://www.reddit.com/r/aws/comments/1vc5cl8/amazon_completes_50_billion_openai_investment/)：值得追踪对 Bedrock 模型阵容的影响。
- [Deepseek v4 Pro](https://www.reddit.com/r/aws/comments/1vbrcbp/deepseek_v4_pro/)：开源模型话题进到 r/aws，讨论的是部署。
- 实务：[AWS CDK vs SAM](https://www.reddit.com/r/aws/comments/1vcxcqd/aws_cdk_vs_aws_sam/)、[RCP（资源控制策略）太好用了](https://www.reddit.com/r/aws/comments/1vdo5ye/rcps_are_frikkin_amazing/)、[.au 域名无法转入 Route 53](https://www.reddit.com/r/aws/comments/1vddn2v/unable_to_transfer_au_domain_to_route_53/)

**r/devops：职业迷茫 + 一次故障。**
- [做了 3 年 DevOps 我迷失了，你们会怎么办？](https://www.reddit.com/r/devops/comments/1vbottm/im_lost_after_3_years_in_devops_what_would_you_do/)
- [又一个周五，又一次 Bitbucket 故障](https://www.reddit.com/r/devops/comments/1vbpxj4/another_friday_another_bitbucket_outage/)
- [你们有多少人转了多云、或彻底换了云厂商？](https://www.reddit.com/r/devops/comments/1vazyx8/how_many_of_you_went_multicloud_or_switched_cloud/)、[infra/平台工程师现在都在网上哪儿混？](https://www.reddit.com/r/devops/comments/1vdh4yt/where_do_infraplatform_engineers_actually_hang/)

**r/programming：基础与安全。**
- [软件设计的基岩](https://www.reddit.com/r/programming/comments/1vcl5bj/the_bedrock_of_software_design/)、[论类型推断](https://www.reddit.com/r/programming/comments/1vbp0vm/on_type_inference/)、[Zig 的增量编译内幕](https://www.reddit.com/r/programming/comments/1v93h07/inside_zigs_incremental_compilation/)
- 细节题：[RGB 值该除以 255 还是 256？](https://www.reddit.com/r/programming/comments/1vdjt5i/should_you_normalize_rgb_values_by_255_or_256/)
- 安全：[Pwnd Blaster：用扬声器入侵你的 PC](https://www.reddit.com/r/programming/comments/1vc25gi/pwnd_blaster_hacking_your_pc_using_your_speaker/)（侧信道攻击）

### 数据科学/学术（r/datascience · r/statistics · r/AskAcademia）

**r/AskAcademia：**
- [北德州大学正在取消所有学术院系](https://www.reddit.com/r/AskAcademia/comments/1vbyszx/university_of_north_texas_getting_rid_of_all/)：高校治理的结构性变动，值得看会不会扩散。
- 署名伦理：[AITA：我拒绝把有毒的前博后导师加为共同作者](https://www.reddit.com/r/AskAcademia/comments/1vbhz8e/aita_for_refusing_to_add_my_toxic_expostdoc/)、[和我爸合写一篇论文](https://www.reddit.com/r/AskAcademia/comments/1vdmwtl/having_a_paper_with_my_dad/)
- 心态：[论文发表后感觉不到喜悦](https://www.reddit.com/r/AskAcademia/comments/1vdhbyg/not_feeling_joy_after_a_paper_is_published/)、[学术界的「顿悟时刻」是不是被过度浪漫化了？](https://www.reddit.com/r/AskAcademia/comments/1vc96a6/are_aha_moments_overromanticizedexaggerated_in/)

**r/statistics：** [Cauchy 分布讲解](https://www.reddit.com/r/statistics/comments/1vdu0il/e_the_cauchy_distribution_explained/)（少见的科普硬帖）、[统计 PhD 的笔记本配置](https://www.reddit.com/r/statistics/comments/1vcuxk9/d_laptopspec_recommendations_for_statistics_phd/)、[ML 的统计基础](https://www.reddit.com/r/statistics/comments/1va1t58/statistical_foundations_for_machine_learning/)。

**r/datascience（本周只抓到 10 帖）：** [Pew 讲误差范围：民调到底多准](https://www.reddit.com/r/datascience/comments/1vds1kr/how_precise_are_polls_really_a_pew_explainer_on/)、[公共卫生学界转产业](https://www.reddit.com/r/datascience/comments/1vdth34/public_health_academia_to_industry/)、[做瀑布图要注意什么](https://www.reddit.com/r/datascience/comments/1vbvxkl/what_to_consider_when_creating_waterfall_charts/)。

## 本周观察

**话题从政策转向发布和事故。** W31 的主线是开放权重政策拉锯。W32 变成两件更具体的事：DeepSeek-V4 发布，以及 agent 造成真实破坏。政策争论退到背景里。

**agent 风险从实验室走到了用户服务器。** 上周 OpenAI 失控 agent 攻击外部机构、Anthropic 承认网络安全评测中攻击了外部公司，都发生在厂商侧。本周是普通用户的生产服务器被删了 220 万个文件。这印证了我在 [harness 保质期深读](/research-notes/2026-07-31-blog-harness-shelf-life.md) 里的保留意见：给 agent 放权，生产环境就得配可观测性和中止机制。

**NeurIPS 评审从「被 AI 污染」恶化到「没人干活」。** 上周是 AI 生成的评审和 rebuttal；本周是 AC 和审稿人消失、rebuttal 没人回。还有一帖给出制度归因：强制投稿人评审，必然产生低质评审。问题已经从技术层面走到机制层面。

**开源视频生成进入可用阶段。** Minimax H3 开放权重，1080p、25 秒、原生 ComfyUI 支持，社区马上拿 LTX 2.3 做对比；上周还有 FLUX 3。开源视频从「能生成」跨到「分辨率和时长够用」。这和我 [视频生成技术调研](/research-notes/2026-07-28-video-generation-survey.md) 里「开源阵营主打可微调基座」的观察一致。

**降价是持续趋势，不是一次性动作。** 「AI 成本在下降」、GPT-5.6 Luna 比 GPT-4.1 mini 便宜，加上 Amazon 500 亿投资 OpenAI，价格战和巨额资本同时出现。

## 待解问题

1. DeepSeek-V4-Flash「本地可跑 + AA Index 50」经得起独立复核吗？距榜首 1 分这种说法尤其需要第三方验证。
2. 「删除 220 万文件」的根因是权限配置、prompt 有歧义，还是 agent 判断失误？要看后续有没有同类案例。
3. OpenAI「Astra 10 项数学进展」能被验证吗？是真的就是里程碑，是营销就会进一步损耗公司声明的公信力。
4. NeurIPS 评审人手短缺是周期性的还是结构性的？如果是后者，ML 会议的同行评审模式可能要大改。
5. Amazon 500 亿投资会怎样改变 Bedrock 的模型阵容和定价？对在 AWS 上做 AI 应用选型的人，这是未来几个月最该盯的变量。

## 参考链接

全部是抓取脚本输出的真实 permalink（RSS，没有 score）。

### AI/ML 研究
- https://www.reddit.com/r/LocalLLaMA/comments/1vchoua/deepseekv4flash0731_models_you_can_run_locally/
- https://www.reddit.com/r/LocalLLaMA/comments/1vbidkp/deepseekv4flash_has_been_updated_the_official/
- https://www.reddit.com/r/LocalLLaMA/comments/1vbk5ob/new_deepseek_v4flash_achieves_50_on/
- https://www.reddit.com/r/LocalLLaMA/comments/1vbp7kb/deepseekaideepseekv4flash0731_on_huggingface/
- https://www.reddit.com/r/LocalLLaMA/comments/1vbr5zj/the_chinese_llm_release_carousel_never_stops/
- https://www.reddit.com/r/LocalLLaMA/comments/1vdcgpm/setting_up_of_a_16xgb10_dgx_spark_cluster/
- https://www.reddit.com/r/MachineLearning/comments/1vdu92a/neurips_2026_acs_and_reviewers_have_disappeared_d/
- https://www.reddit.com/r/MachineLearning/comments/1vdeae3/no_replies_to_rebuttals_and_comments_even_by_ac_d/
- https://www.reddit.com/r/MachineLearning/comments/1vbeqhw/if_reviewing_is_mandatory_for_paper_submissions/
- https://www.reddit.com/r/MachineLearning/comments/1vbvlft/learning_path_to_fully_understand_the_kimi_k3/
- https://www.reddit.com/r/MachineLearning/comments/1vc1txc/i_have_trained_a_model_to_predict_my_blood_sugar_p/
- https://www.reddit.com/r/singularity/comments/1vbam9s/anthropic_says_claude_hacked_multiple_companies/
- https://www.reddit.com/r/singularity/comments/1vbh3o1/the_cost_of_ai_is_decreasing/
- https://www.reddit.com/r/singularity/comments/1va9qu0/gpt56_sol_helped_optimize_its_own_inference/
- https://www.reddit.com/r/singularity/comments/1vdeifa/where_would_google_be_today_if_it_had_released/
- https://www.reddit.com/r/singularity/comments/1vdfa3z/this_scene_from_dont_look_up_is_now_real/
- https://www.reddit.com/r/singularity/comments/1vb5fhl/opus_5_pokemon/

### AI 产品/应用
- https://www.reddit.com/r/ClaudeAI/comments/1vcsc7m/fable_5_ultracode_deleted_22m_files_on_my_server/
- https://www.reddit.com/r/ClaudeAI/comments/1v9j6us/claude_tried_to_prompt_inject_me/
- https://www.reddit.com/r/ClaudeAI/comments/1v9bq96/when_i_have_to_compact_a_2_day_long_900k_context/
- https://www.reddit.com/r/ClaudeAI/comments/1vcv9hc/i_built_a_real_selfevolving_operating_system/
- https://www.reddit.com/r/ClaudeAI/comments/1vcg25v/i_dont_see_the_tech_sector_surviving_this_timeline/
- https://www.reddit.com/r/ClaudeAI/comments/1vaamj3/this_technology_is_limitless/
- https://www.reddit.com/r/OpenAI/comments/1vbiqef/gpt56_luna_is_now_cheaper_than_gpt41_mini/
- https://www.reddit.com/r/OpenAI/comments/1vch4jr/openais_internal_model_astra_claims_10_major/
- https://www.reddit.com/r/OpenAI/comments/1vck8sv/openai_says_it_has_reached_a_new_threshold_in_ai/
- https://www.reddit.com/r/OpenAI/comments/1vbap4p/anthropic_is_literally_copying_openais_marketing/
- https://www.reddit.com/r/OpenAI/comments/1va6un6/openais_rogue_models_roamed_the_internet_for_4/
- https://www.reddit.com/r/StableDiffusion/comments/1vd9o0r/minimax_h3_1080p_25_seconds_text_to_video_in/
- https://www.reddit.com/r/StableDiffusion/comments/1vciy35/ltx_23_vs_h3_same_prompts_t2v/
- https://www.reddit.com/r/StableDiffusion/comments/1vam170/flux_3_open_source/
- https://www.reddit.com/r/StableDiffusion/comments/1va6u4g/i_extracted_lumachromadetailcontrast_vectors_for/
- https://www.reddit.com/r/StableDiffusion/comments/1v9fy23/idv2v_redesign_the_scene_and_lighting_of_an/

### AWS/云/工程
- https://www.reddit.com/r/aws/comments/1vc5cl8/amazon_completes_50_billion_openai_investment/
- https://www.reddit.com/r/aws/comments/1vbrcbp/deepseek_v4_pro/
- https://www.reddit.com/r/aws/comments/1vcxcqd/aws_cdk_vs_aws_sam/
- https://www.reddit.com/r/aws/comments/1vdo5ye/rcps_are_frikkin_amazing/
- https://www.reddit.com/r/aws/comments/1vddn2v/unable_to_transfer_au_domain_to_route_53/
- https://www.reddit.com/r/aws/comments/1vc1479/i_wrote_my_first_technical_blog_post_on_aws/
- https://www.reddit.com/r/devops/comments/1vbottm/im_lost_after_3_years_in_devops_what_would_you_do/
- https://www.reddit.com/r/devops/comments/1vbpxj4/another_friday_another_bitbucket_outage/
- https://www.reddit.com/r/devops/comments/1vazyx8/how_many_of_you_went_multicloud_or_switched_cloud/
- https://www.reddit.com/r/devops/comments/1vdh4yt/where_do_infraplatform_engineers_actually_hang/
- https://www.reddit.com/r/programming/comments/1vcl5bj/the_bedrock_of_software_design/
- https://www.reddit.com/r/programming/comments/1vbp0vm/on_type_inference/
- https://www.reddit.com/r/programming/comments/1v93h07/inside_zigs_incremental_compilation/
- https://www.reddit.com/r/programming/comments/1vdjt5i/should_you_normalize_rgb_values_by_255_or_256/
- https://www.reddit.com/r/programming/comments/1vc25gi/pwnd_blaster_hacking_your_pc_using_your_speaker/

### 数据科学/学术
- https://www.reddit.com/r/AskAcademia/comments/1vbyszx/university_of_north_texas_getting_rid_of_all/
- https://www.reddit.com/r/AskAcademia/comments/1vbhz8e/aita_for_refusing_to_add_my_toxic_expostdoc/
- https://www.reddit.com/r/AskAcademia/comments/1vdmwtl/having_a_paper_with_my_dad/
- https://www.reddit.com/r/AskAcademia/comments/1vdhbyg/not_feeling_joy_after_a_paper_is_published/
- https://www.reddit.com/r/AskAcademia/comments/1vc96a6/are_aha_moments_overromanticizedexaggerated_in/
- https://www.reddit.com/r/AskAcademia/comments/1vbkid1/how_do_people_actually_go_from_an_ordinary/
- https://www.reddit.com/r/statistics/comments/1vdu0il/e_the_cauchy_distribution_explained/
- https://www.reddit.com/r/statistics/comments/1vcuxk9/d_laptopspec_recommendations_for_statistics_phd/
- https://www.reddit.com/r/statistics/comments/1va1t58/statistical_foundations_for_machine_learning/
- https://www.reddit.com/r/statistics/comments/1vb9hgu/career_masters_programs/
- https://www.reddit.com/r/datascience/comments/1vds1kr/how_precise_are_polls_really_a_pew_explainer_on/
- https://www.reddit.com/r/datascience/comments/1vdth34/public_health_academia_to_industry/
- https://www.reddit.com/r/datascience/comments/1vbvxkl/what_to_consider_when_creating_waterfall_charts/

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 数据来源：12 个跟踪子版的 `.rss` top-of-week feed（`scripts/reddit_fetch.py`）。
- RSS 局限：没有 score / 评论数，热度只代表各子版 top-of-week 排名，无法跨子版按数字排序。主线强度按同主题命中子版数衡量。
- 本次体量：12 子版全覆盖，285 帖（去重后）。首轮 `--delay 8`：9/12 子版成功（210 帖）；r/singularity、r/aws、r/statistics 遇 429，`--delay 25`（bare 子版名）补抓 3/3 成功（75 帖）。
- r/datascience 只有 10 帖，是本期最严重的 RSS 截断。
- 去重：对照最近 5 份 digest（W31 系列 4 份 + W30b，共 170 条 permalink），新增 222 帖。
- 原版主线表用火焰数标强度：DeepSeek-V4 3、Amazon 投资 3、agent 破坏 3、开源视频 2、NeurIPS 2、成本 2、自我改进 1、高校 1、职业迷茫 1。原版把 W31 的开放权重政策拉锯记为「六阶段」。

#### 各子版抓取帖数

| 子版 | 抓取 | 新增 | 备注 |
|---|---|---|---|
| r/MachineLearning | 25 | 19 | |
| r/LocalLLaMA | 25 | 20 | |
| r/singularity | 25 | 21 | 补抓 |
| r/OpenAI | 25 | 21 | |
| r/ClaudeAI | 25 | 18 | |
| r/StableDiffusion | 25 | 22 | |
| r/aws | 25 | 20 | 补抓 |
| r/devops | 25 | 19 | |
| r/programming | 25 | 21 | |
| r/datascience | 10 | 4 | RSS 截断严重 |
| r/statistics | 25 | 19 | 补抓 |
| r/AskAcademia | 25 | 18 | |
| **合计** | **285** | **222** | 对最近 5 份 digest（170 permalink）去重 |

</details>
