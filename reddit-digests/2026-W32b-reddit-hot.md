# Reddit 热门 · 2026-W32b：Qwen3.8 发布，27B 只要 17GB 显存；Hassabis 卸任 DeepMind CEO

- **Date:** 2026-08-07（W32 本周第二份，只收前几份没收录的帖子；上一份 [[2026-W32-reddit-hot]]）
- **Tags:** #reddit #digest #qwen38 #hassabis #neurips #minimax-h3

> 说明：Reddit RSS 只给标题和排名，没有点赞数和评论数。「排名」指帖子在该子版本周榜里的位置（0 是第一）。多数条目只看了标题。

## 本周看什么

- **Qwen3.8 发布 Max 和 27B 两个版本。** Unsloth 的 Daniel Han 验证 27B 只需 17GB 显存，一张 24GB 消费级显卡就能跑。另有帖子称 Qwen3.8-Max 在 Artificial Analysis 的 agentic 榜上超过 Opus 5 排第一，定价每百万 token 输入 2 美元、输出 6 美元。
- **Demis Hassabis 卸任 Google DeepMind CEO，转任 chair（董事长）。** r/singularity 两条独立帖同时进了前 6。
- **NeurIPS 2026 评审「两头都没人」。** r/MachineLearning 前 15 名里 8 条是 NeurIPS 评审：作者不写 rebuttal，审稿人不回应，LLM 生成的评审也成了问题。唯一的建设性提案是「没有可复现代码就直接拒稿」。
- **跨模型互审有了实测数字。** r/ClaudeAI 有帖子称让 Claude 审 Codex 写的代码，通过率从 71.6% 升到 89.7%，提高约 18 个百分点。测法未知。
- **MiniMax H3 占满 r/StableDiffusion**：前 12 名里 11 条，包括全精度权重发布、在 6GB 显卡上本地生成 76 个片段。

## 主线一览

| 主线 | 出现在哪些子版 | 一句话 |
|---|---|---|
| Qwen3.8 发布（Max + 27B） | r/LocalLLaMA, r/singularity | 27B 只需 17GB 显存；Max 在 AA agentic 榜超过 Opus 5；$2/$6 每百万 token |
| NeurIPS 2026 评审出问题 | r/MachineLearning | 前 15 名里 8 条；作者和审稿人双向缺席 |
| Hassabis 卸任 DeepMind CEO | r/singularity | 两条独立帖同时上榜，转任 chair |
| MiniMax H3 占满生图社区 | r/StableDiffusion | 前 12 名里 11 条 |
| 「中国在开源上领先」 | r/LocalLLaMA, r/singularity | HF CEO 称中国在开源模型上占主导 |
| harness（模型外围的工具、流程和审核框架）进入实践 | r/ClaudeAI, r/devops | 跨模型互审 71.6% → 89.7%；r/devops 问 harness engineering |
| OpenAI Astra 进入政策圈 | r/OpenAI, r/singularity | Altman 向政策制定者演示未发布的 Astra |
| 识别 AI 生成内容成为技能 | r/datascience | 「成为 slop detector」 |

## 分主题

### AI/ML 研究（r/MachineLearning · r/LocalLLaMA · r/singularity）

**Qwen3.8 发布，本期最强的信号**

- [Qwen3.8-27B announced alongside Qwen3.8-Max](https://www.reddit.com/r/LocalLLaMA/comments/1ve0psn/qwen3827b_announced_alongside_qwen38max/)（r/LocalLLaMA 第一）：上周传的「Max 下周发布、同时开源 27B」落地了。
- [Daniel Han of Unsloth validates Qwen3.8-27B will run only 17GB VRAM](https://www.reddit.com/r/LocalLLaMA/comments/1ve4uoe/daniel_han_of_unsloth_validates_qwen3827b_will/)：17GB 意味着单张 24GB 消费卡能跑，是本周最有实操意义的一条。
- [Qwen 3.8 Max now ranked as best overall model ahead of Opus 5 by Artificial Analysis agentic index](https://www.reddit.com/r/LocalLLaMA/comments/1vhd416/qwen_38_max_now_ranked_as_best_overall_model/)：开放权重路线的模型登上 agentic 榜首。**只是单一榜单**，而且这个榜的方法本身有争议（有人指出改两个设置分数能翻三倍）。
- [Qwen 3.8 morning to you too Dario, $2 input / $6 output per 1M](https://www.reddit.com/r/singularity/comments/1ve6k6v/qwen_38_morning_to_you_too_dario_2_input_6_output/)：标题直接点名 Dario，价格被当成了叙事武器。
- [More Qwen 3.8 sizes coming](https://www.reddit.com/r/LocalLLaMA/comments/1vevsv9/more_qwen_38_sizes_coming/)

**Kimi K3 / DeepSeek V4 能跑在什么硬件上**

- [Kimi K3 full model running on 16x GB10 cluster at 20+tps](https://www.reddit.com/r/LocalLLaMA/comments/1vfl525/kimi_k3_full_model_running_on_16x_gb10_cluster_at/)
- [I pushed Kimi K3 onto one CPU with 8 GB of RAM](https://www.reddit.com/r/LocalLLaMA/comments/1vd874t/i_pushed_kimi_k3_onto_one_cpu_with_8_gb_of_ram/)：和上一条正好是两个极端。
- [I CANNOT believe I've got DeepSeek-V4-Flash-0731, a frontier model, running on my home PC](https://www.reddit.com/r/LocalLLaMA/comments/1vehn87/i_cannot_believe_ive_got_deepseekv4flash0731_a/)、[DeepSeek-V4-Flash-0731 is going to cause another market crash](https://www.reddit.com/r/LocalLLaMA/comments/1vbjdby/deepseekv4flash0731_is_going_to_cause_another/)：接着上周的 DeepSeek-V4 话题。

**一条少见的内部视角**

- [The Chinese labs everyone lumps together are making four pretty different bets. I work at one of them.](https://www.reddit.com/r/LocalLLaMA/comments/1veipya/the_chinese_labs_everyone_lumps_together_are/)：自称在其中一家工作的人，拆解被统称为「中国实验室」的几家公司路线有何不同。**匿名自述，可信度自行判断**，但这个角度在英文社区很少见。

**「中国赢了开源」**

- [Hugging Face CEO says China is winning the AI race and dominating on open models](https://www.reddit.com/r/LocalLLaMA/comments/1vfj3q7/hugging_face_ceo_says_china_is_winning_the_ai/)
- [The U.S. lead over China in AI is all but gone](https://www.reddit.com/r/singularity/comments/1veoeho/the_us_lead_over_china_in_ai_is_all_but_gone/)

**NeurIPS 2026 评审：r/MachineLearning 几乎只谈这一件事**

前 15 名里 8 条是 NeurIPS 评审，比上周的「AC 和审稿人消失」又进一步：

- [Completely dead NeurIPS review period from both ends?](https://www.reddit.com/r/MachineLearning/comments/1vfm2k9/completely_dead_neurips_review_period_from_both/)：「两头都死了」，作者不 rebuttal，审稿人不回应。
- [No rebuttals from neurips authors](https://www.reddit.com/r/MachineLearning/comments/1vdz19e/no_rebuttals_from_neurips_authors_d/)：从审稿人视角看同一现象。
- [NeurIPS 2026: If the rebuttal addresses your concern, please raise your score](https://www.reddit.com/r/MachineLearning/comments/1vefwvh/neurips_2026_if_the_rebuttal_addresses_your/)：作者公开呼吁审稿人按流程办事。
- [The Downsides of LLM-Generated Peer Reviews](https://www.reddit.com/r/MachineLearning/comments/1vf4zjz/the_downsides_of_llmgenerated_peer_reviews_d/)：之前讨论的是 AI 生成的 rebuttal 和论文，现在轮到评审本身。
- 其他同主题帖（无链接）：Bad but typical NeurIPS experience?、does every metareview recommend accept/reject?、post-rebuttal score distribution poll、ICLR/NeurIPS deadlines 与 OpenReview。

**一条建设性提案**

- [It's time to desk reject papers that don't include code that can reproduce the results](https://www.reddit.com/r/MachineLearning/comments/1vei12v/its_time_to_desk_reject_papers_that_dont_include/)（子版第二）：一片抱怨里唯一提出制度解法的高位帖。和同期 HF 论文里「可验证、可溯源成为前提」的方向一致。
- 反思：[Is it too late regain some coherence in the ML research space in our life time?](https://www.reddit.com/r/MachineLearning/comments/1ve7chh/is_it_too_late_regain_some_coherence_in_the_ml/)

**技术帖**

- [Round-Trip Consistency: Bidirectional Diffusion Models Can Predict Their Own Rollout Errors](https://www.reddit.com/r/MachineLearning/comments/1vh2gn1/roundtrip_consistency_bidirectional_diffusion/)：让模型预测自己多步生成（rollout）时的误差，和同期 HF 论文里「自我验证」的研究是一条线。
- [I Compressed Bad Apple into a 3MB Neural Network](https://www.reddit.com/r/MachineLearning/comments/1vfrco1/i_compressed_bad_apple_into_a_3mb_neural_network_p/)

**人事：Hassabis 卸任**

- [Google Deepmind CEO Demis Hassabis steps down to become chair](https://www.reddit.com/r/singularity/comments/1vghb3m/google_deepmind_ceo_demis_hassabis_steps_down_to/)
- [BREAKING: Google DeepMind CEO Demis Hassabis is stepping down](https://www.reddit.com/r/singularity/comments/1vgbkq5/breaking_google_deepmind_ceo_demis_hassabis_is/)
- 两条独立帖同时进前 6，社区震动不小。前沿实验室的人事变动本身正在成为可读的产业信号。
- 另：[Ilya's SSI to release their first model this month](https://www.reddit.com/r/singularity/comments/1vffbbw/ilyas_ssi_safe_super_intelligence_to_release/)

### AI 产品/应用（r/OpenAI · r/ClaudeAI · r/StableDiffusion）

**OpenAI Astra 进入政策圈**

- [Sam Altman demoed OpenAI's unreleased "Astra" model to policymakers this week](https://www.reddit.com/r/OpenAI/comments/1vc73yv/sam_altman_demoed_openals_unreleased_astra_model/)：Astra 就是 [[2026-08-03-blog-openai-ten-math-advances]] 里那个「解了十道多年无进展数学题」的内部模型，现在从技术博客走进了政策演示。
- [Leaked paper attributed to OpenAI claims the first construction of a nonsofic group](https://www.reddit.com/r/singularity/comments/1vccy9k/leaked_paper_attributed_to_openai_claims_the/)、[Ten advances in mathematics and theoretical computer science (OpenAI model Astra)](https://www.reddit.com/r/singularity/comments/1vcgutk/ten_advances_in_mathematics_and_theoretical/)：「泄露论文」要谨慎看待，但这条数学线在 Reddit 持续发酵，值得跟。
- [GPT-5.6 Sol Raw reasoning leaked on failed tool call attempt](https://www.reddit.com/r/OpenAI/comments/1vd3wfp/gpt56_sol_raw_reasoning_leaked_on_failed_tool/)：工具调用失败时泄露了原始推理过程。

**r/ClaudeAI：审阅者模式有了实测数字**

- [Claude reviewing Codex's code lifted the pass rate from 71.6% to 89.7%](https://www.reddit.com/r/ClaudeAI/comments/1vf4apv/claude_reviewing_codexs_code_lifted_the_pass_rate/)：用另一个模型来审代码，通过率提高约 18 个百分点。这是社区对「独立审核 / 自我验证」思路的实践印证，但样本量和任务集都不清楚。
- [Whoever popularized the "adversarial reviewer" skill pattern, thank you](https://www.reddit.com/r/ClaudeAI/comments/1vc11nl/whoever_popularized_the_adversarial_reviewer/)：「对抗式审阅者」（专门挑刺的审核 agent）已经成了一种会被传播的 skill 写法。
- 用户自发做 harness：[GTA 6 first attempt... impressive what the right harness and agentic loops can do](https://www.reddit.com/r/ClaudeAI/comments/1ve7u9r/gta_6_first_attempt_far_from_perfect_but_its/)、[I close every Claude session with the same two questions and it keeps catching things I would have shipped](https://www.reddit.com/r/ClaudeAI/comments/1vbkq6o/i_close_every_claude_session_with_the_same_two/)
- 用量限制仍是痛点：[一到 90% 限额](https://www.reddit.com/r/ClaudeAI/comments/1veoqdk/as_soon_as_i_hit_90_of_the_limit/)（子版第二）、[给还没遇到的人一个警告](https://www.reddit.com/r/ClaudeAI/comments/1vdtzhm/warning_for_those_that_havent_experienced_this_yet/)

**r/StableDiffusion：被 MiniMax H3 占满（前 12 名里 11 条）**

- [We are cooking folks (H3 full precision weights)](https://www.reddit.com/r/StableDiffusion/comments/1vejrb3/we_are_cooking_folks_h3_full_precision_weights/)：全精度权重发布。
- [76 five-second clips exploring different animation styles with MiniMax H3 (all generated locally on a 6-GB card)](https://www.reddit.com/r/StableDiffusion/comments/1vgi3tp/76_fivesecond_clips_exploring_different_animation/)：在 6GB 显卡上本地生成 76 个片段。上周刚发布的 1080p/25 秒开放权重视频模型，一周内就跑上了消费级硬件。
- 其余：[Turbo LoRA](https://www.reddit.com/r/StableDiffusion/comments/1vgxf4x/minimax_h3_turbo_lora/)、[标准工作流测试](https://www.reddit.com/r/StableDiffusion/comments/1veoqem/minimax_h3_test_standard_workflow/)、[Spaghetti eating Will Smith](https://www.reddit.com/r/StableDiffusion/comments/1ve4ja4/spaghetti_eating_will_smith_minimax_h3/)（子版第一）与 [Will Smith is defensive over his spaghetti](https://www.reddit.com/r/StableDiffusion/comments/1vezrex/will_smith_is_defensive_over_his_spaghetti/)。社区习惯用「威尔·史密斯吃意面」这个梗来横评新视频模型。

### AWS/云/工程（r/aws · r/devops · r/programming）

- [Amazon DynamoDB now supports real-time vector search at any scale](https://www.reddit.com/r/aws/comments/1vgmwid/amazon_dynamodb_now_supports_realtime_vector/)（r/aws 第一）：和我 08-06 的 AWS 日报头条是同一条，社区热度印证了它的分量。
- [What Bedrock, Strands and AgentCore each actually do, worked out by building one small agent three ways](https://www.reddit.com/r/aws/comments/1vejrqc/what_bedrock_strands_and_agentcore_each_actually/)：用三种方式各建一遍同一个 agent，来搞清三者边界。出现这种帖子，说明 AWS 的 agent 产品线已经复杂到需要民间导览。
- [How much attention is harness engineering getting?](https://www.reddit.com/r/devops/comments/1vfkoi4/how_much_attention_is_harness_engineering_getting/)：harness 这个词进了 DevOps 社区。
- [How do you prove a deployment wasn't the cause?](https://www.reddit.com/r/devops/comments/1vg69zp/how_do_you_prove_a_deployment_wasnt_the_cause/)：和上周「修不了的 CVE 怎么向审计方举证」是同一类问题，都是要证明「不是我的锅」。
- 工程帖：[Rust 采用新贡献政策](https://www.reddit.com/r/programming/comments/1vg555b/the_rust_programming_language_is_adopting_a_new/)、[Reliability Lessons From SQLite - Richard Hipp](https://www.reddit.com/r/programming/comments/1vejwan/reliability_lessons_from_sqlite_richard_hipp_ssw/)、[Anyone still using Jenkins?](https://www.reddit.com/r/devops/comments/1vgzwr7/anyone_still_using_jenkins/)

### 数据科学/学术（r/datascience · r/statistics · r/AskAcademia）

- [Become a slop detector - research backed "tells" for spotting LLM content in the wild](https://www.reddit.com/r/datascience/comments/1vgiubi/become_a_slop_detector_research_backed_tells_for/)：识别 AI 生成内容（slop）正在被系统化成一项技能。
- [Anyone else struggling to balance coding yourself vs. letting AI do it?](https://www.reddit.com/r/datascience/comments/1vh806z/anyone_else_struggling_to_balance_coding_yourself/)（子版第二）：从业者担心自己动手的能力退化。
- r/statistics 以教学和职业问题为主（LASSO vs LASSO+OLS、随机效应自由度、bootstrap 回归），没有明显主线。
- r/AskAcademia：[What is the worst paper you peer-reviewed for a well-reputed journal?](https://www.reddit.com/r/AskAcademia/comments/1vhb6mp/what_is_the_worst_paper_you_peerreviewed_for_a/)、[通讯作者擅自加挂共同作者](https://www.reddit.com/r/AskAcademia/comments/1vco7lj/corresponding_author_added_other_names_as/)、[学术写作走向何方](https://www.reddit.com/r/AskAcademia/comments/1vh3e2f/where_is_academic_writing_headed/)。和 NeurIPS 的问题放一起看：同行评审的信任危机不只在 ML。

## 本周观察

**开放权重从政策之争走到了排行榜。** 上周还在吵谁支持、谁要管制。这周同时出现三条证据：Qwen3.8-Max 在 AA agentic 榜上超过 Opus 5；HF CEO 说中国在开源模型上占主导；Qwen3.8-27B 只要 17GB 显存，能力下沉到单张消费卡。但要克制：第一条只是单一榜单，而且正是被质疑「配置一改分数翻三倍」的那类指标。「登顶」目前是榜单事实，不等于能力事实。

**NeurIPS 评审危机一路升级。** 几周前是 AI 生成的 rebuttal 和论文；接着是 ICLR 2027 截稿早于 NeurIPS 2026 放榜；上周是 AC 和审稿人集体消失；这周是作者和审稿人双向缺席，LLM 生成的评审也成了问题。一个子版的前 15 名有 8 条被同一个制度议题占据，这在我记录里是第一次。唯一的建设性提案是「没有可复现代码就直接拒稿」。

**harness 同一周出现在三个互不相干的圈子。**

| 圈子 | 例子 |
|---|---|
| 论文 | 同期 HF 论文：LongHorizon-Harness（156▲）、HarnessOpt-Bench、Model or Harness? 分类法 |
| Claude 用户 | 「对抗式审阅者」成为 skill 写法；跨模型互审 71.6% → 89.7%；用户自建会话收尾问题清单 |
| DevOps | 「harness engineering 受到多少关注？」上了 r/devops 榜 |

不久前 Claude Code 负责人还说「harness 保质期只有半年」，现在它已经是论文、产品和运维共用的词。那条约 18 个百分点的互审数据，是本周最值得记的实践数字。

**生图/视频模型一周内完成硬件下沉。** MiniMax H3 上周刚以开放权重发布，这周就有了全精度权重、6GB 卡本地运行、Turbo LoRA，并占了榜单前 12 里的 11 条。再看之前的 FLUX 3、Qwen-Image-Flash，这个社区的换代速度已经快过我写周报的节奏。

**识别 AI 内容成了一项技能。** 「slop detector」帖、「LLM 生成评审的坏处」，加上上周「远程被试数据被 AI 污染」，三个场景（内容消费、学术评审、研究数据采集）都在发展识别方法。生成变得几乎免费之后，鉴别就成了稀缺能力。

## 待解问题

- Qwen3.8-Max 在 AA agentic 榜登顶，在其他独立榜单和实测上能复现吗？
- Hassabis 转任 chair 是常规交接还是路线变化？谁接任 CEO？
- NeurIPS 的问题会不会真推动「没有代码就拒稿」这类硬规定，还是抱怨一轮后回到原状？
- 「Claude 审 Codex 通过率 71.6% → 89.7%」是怎么测的？样本量、任务集、是否只跑一次？如果稳健，这是跨模型互审最强的公开数据之一。
- 匿名「我在其中一家中国实验室工作」所说的四种路线，能和公开技术报告对上吗？
- OpenAI Astra 从技术博客到政策演示再到「泄露论文」，什么时候会有能独立验证的产物？我在 [[2026-08-03-blog-openai-ten-math-advances]] 里指出的三点缺失（没有独立评审、prompt 未公开、没有失败率分母），本周仍未补上。

## 参考

所有链接都是抓取脚本输出的真实 permalink，见正文。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 数据来源：12 个跟踪子版的 `.rss` top-of-week feed（`scripts/reddit_fetch.py`）。
- RSS 局限：没有 score / 评论数，热度只代表各子版 top-of-week 排名。
- 本次体量：12 子版全覆盖，286 帖抓取 / 243 新增。首轮 9/12 子版成功（225 帖，delay 8）；r/singularity、r/StableDiffusion、r/datascience 首轮 429，delay 25 补抓成功（61 帖）。
- 去重基线：最近 5 份 digest 的 209 个 permalink（W32 / W31g / W31e / W31c / W31）。本份只收这 5 份未引用的条目。
- r/datascience 只返回 11 帖（RSS 截断），是本期最严重的覆盖缺口。
- 正文每条引用都用该帖自己的真实 permalink（初稿曾对少数帖借用同子版邻近帖的链接，已全部更正）。

#### 原版标注的榜单位置（rank，0 为第一）

- r/LocalLLaMA：Qwen3.8-27B 发布 0、Kimi K3 16×GB10 1、Daniel Han 17GB 2、More sizes 5、HF CEO 9、DeepSeek home PC 10、Qwen Max 登顶 11、Kimi K3 单 CPU 16、中国实验室内部视角 17、DeepSeek market crash 22。
- r/singularity：Hassabis steps down 2、Qwen $2/$6 4、BREAKING Hassabis 6、泄露论文 8、US lead gone 10、SSI 11、Ten advances 13。
- r/MachineLearning：desk reject 1、Bad Apple 2、coherence 3、raise your score 4、Round-Trip 5、Bad but typical 8、dead from both ends 10、LLM reviews 11、no rebuttals 12、metareview 13、deadlines/OpenReview 14、score poll 15。
- r/OpenAI：Astra 政策演示 12、Sol raw reasoning 13。
- r/ClaudeAI：90% 限额 1、GTA 6 6、Claude 审 Codex 7、adversarial reviewer 10、两个问题 13、警告 14。
- r/StableDiffusion：Will Smith spaghetti 0、full precision 1、defensive 3、Turbo LoRA 6、标准工作流 8、76 clips 10。
- r/aws：DynamoDB 0、Bedrock/Strands/AgentCore 7。r/devops：Jenkins 2、prove deployment 11、harness engineering 12。r/programming：Rust 1、SQLite 10。
- r/datascience：coding vs AI 1、slop detector 7。r/AskAcademia：worst paper 4、通讯作者 10、学术写作 13。

#### 与本仓库其他笔记的对照（原版正文内容）

- 开放权重叙事原版记为「第 ⑦ 阶段」：W31 记录的六个阶段为联署信 → OpenAI 拒签 → 反转签署 → Amodei 立场文 → Anthropic 被指提议管制 → 社区反弹，本期为「排行榜事实」。
- AA agentic index 方法学争议见 W31f（「分数是配置的函数」「两个设置让分数翻三倍」）。
- NeurIPS 评审演化：W31c（AI 生成 rebuttal/论文）→ W31e（ICLR 2027 截稿早于 NeurIPS 2026 放榜）→ W32（AC/reviewer 集体消失）→ W32b（两端都死了）。
- 「Claude Code 之父说 harness 保质期半年」见 W31h；Richard Hipp 的引用 W31f 也出现过；「AI 污染扩散到远程被试数据」见 W31g；AgentCore 两条 High 见 08-07 AWS 日报。
- 原版主线表用火焰数标强度：Qwen3.8 3、NeurIPS 3、Hassabis 3、MiniMax H3 2、中国开源 2、harness 2、Astra 1、AI 内容识别 1。

</details>
