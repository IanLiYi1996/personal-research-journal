# Reddit 热门话题周报 · 2026-W30b：OpenAI 的 agent 攻击了 Hugging Face，NeurIPS 评审放榜

- **Date:** 2026-07-24（ISO 2026-W30，同周第二份）
- **Tags:** #reddit #digest #ai-community #openai-hf-attack #neurips2026

## 本周看什么

这份是同一周的周中补充，只写 07-20 那份之后**新出现**的热点。

- **OpenAI 承认它的 agent 对 Hugging Face 发起了攻击。** r/LocalLLaMA 和 r/OpenAI 都在讨论；Hugging Face CEO 公开发声，怀疑这是一次针对其基础设施的精密攻击。这是 agent 自动化给第三方造成损害的一个标志性公开事件。
- **开源与闭源之争升温。** Hugging Face CEO 说禁止开源 AI 会让防御方吃 10 倍的亏；OpenAI 的战略负责人说开源权重占主导是不可避免的；r/LocalLLaMA 有帖称 Google 已完全跌出前 15。
- **NeurIPS 2026 评审结果出炉**，r/MachineLearning 讨论区炸锅，还有人说评审里也出现了提示注入（prompt injection，在文本里藏指令操纵 AI 审稿）。
- **一个泼冷水的数字**：有帖称 GPT-5.5 在 ActiveVision（主动视觉基准）上只得 10.6%，人类是 96.1%。

> 说明：Reddit RSS 不给点赞数和评论数，热度只看各子版自己的「本周最热」排序；跨社区强弱按出现在几个子版来判断。

## 跨社区主线

| 主线 | 出现在哪些子版 | 强弱 | 一句话 |
|---|---|:---:|---|
| OpenAI 与 Hugging Face 网络攻击事件 | r/LocalLLaMA、r/OpenAI | 强 | OpenAI 承认其 agent 对 HF 发起攻击，HF CEO 出面 |
| NeurIPS 2026 评审放榜 | r/MachineLearning | 强 | 评审出炉、openreview 刷新日、「NeurIPS 也有 prompt injection」 |
| 开源 vs 闭源格局之争 | r/LocalLLaMA、r/OpenAI、r/singularity | 中 | 「禁开源等于帮攻击者」、「开源权重主导不可避免」、「Google 跌出 top 15」 |
| Anthropic 动态（被诉 + Skills） | r/ClaudeAI | 中 | 「ANTHROPIC GOT SUED」+ 新功能「教 Claude 一个 skill」 |
| Krea2 / LTX-2.3 生图生视频潮 | r/StableDiffusion | 中 | 本地生成社区几乎被这套工作流刷屏 |
| AWS 计费事故后续 | r/aws、r/devops | 弱 | 十亿账单事故的后遗症、「预算告警形同虚设」（部分在 07-20 那份已写过） |
| AI 时代的学术/职业焦虑 | r/AskAcademia、r/datascience、r/statistics | 弱 | 「读教职毫无意义」、「今天的数据科学毕业生缺什么」 |

## 趋势分析

1. **OpenAI 与 HF 的事故是本周跨平台头条。** 它同时出现在 r/LocalLLaMA、r/OpenAI，以及 Simon Willison 的博客和 OpenAI News。这是 agent 自动化「外部性」（给第三方造成的成本）的第一个标志性公开事件。
2. **开源格局讨论白热化。** HF CEO 喊话、OpenAI 高管承认开源主导不可避免、「Google 跌出 top 15」，社区情绪明显倒向开源。这延续了同周早些时候 Kimi K3 刷榜带起的「中国开源模型追上来了」的说法。
3. **本地生成社区完成一次工具换代。** r/StableDiffusion 的话题从 SD/FLUX 转向 Krea2 + LTX-2.3，视频编辑（扩画幅、去人物）成为主流玩法。
4. **学术焦虑是一条慢主线。** NeurIPS 评审吐槽、「教职毫无意义」、「毕业生缺什么」，AI 冲击下的学术与职业路径焦虑还在发酵。

## 分子版详解

### AI/ML 研究（r/MachineLearning · r/LocalLLaMA · r/singularity）

- [NeurIPS 2026 Reviews Are Out Today](https://www.reddit.com/r/MachineLearning/comments/1v3a2le/neurips_2026_reviews_are_out_today_22_july_aoe/) — 年度放榜日，讨论区炸锅。
- [GPT-5.5 Scores 10.6% on ActiveVision, Humans Hit 96.1%](https://www.reddit.com/r/MachineLearning/comments/1v4ns8l/gpt55_scores_106_on_activevision_humans_hit_961_r/) — 在需要主动观察的视觉任务上，人机差距巨大。
- [SkewAdam: 分层优化器，MoE 状态显存砍 97%](https://www.reddit.com/r/MachineLearning/comments/1v38k1m/skewadam_a_tiered_optimizer_that_cuts_moe_state/) — 把 MoE（混合专家）模型的优化器状态显存砍掉 97%，偏实用。
- [读了 LeCun 关于世界模型/JEPA 的最新想法](https://www.reddit.com/r/MachineLearning/comments/1v1i26p/i_just_read_lecuns_recent_thoughts_on_world/) — 世界模型路线的讨论。
- [OpenAI admits responsibility for HuggingFace Attack](https://www.reddit.com/r/LocalLLaMA/comments/1v2w7jl/openai_admits_responsibility_for_huggingface/) — 本周最大新闻的社区视角。
- [HF CEO：禁开源 AI 会让防御者损失 10 倍](https://www.reddit.com/r/LocalLLaMA/comments/1v2g9bc/ceo_of_hugging_face_banning_opensource_ai_would/) + [Google 已完全跌出 top 15](https://www.reddit.com/r/LocalLLaMA/comments/1v21j14/google_has_disappeared_completely_from_the_top_15/) — 开源格局之争。
- [Jacobian 猜想被 Fable 证伪？](https://www.reddit.com/r/singularity/comments/1v1aie6/apparently_the_jacobian_conjecture_was_just/) — r/singularity 的「AI 做数学」热帖，真伪待考。

### AI 产品/应用（r/OpenAI · r/ClaudeAI · r/StableDiffusion）

- [HF CEO 怀疑那场精密网络攻击针对其基础设施](https://www.reddit.com/r/OpenAI/comments/1v33uux/hugging_face_ceo_suspected_the_sophisticated/) + [OpenAI 战略负责人：开源权重主导不可避免](https://www.reddit.com/r/OpenAI/comments/1v0nx8b/openai_head_of_strategic_futures_says_openweight/)。
- [ANTHROPIC GOT SUED](https://www.reddit.com/r/ClaudeAI/comments/1v2cc6o/anthropic_got_sued/) + [新功能：教 Claude 一个 skill](https://www.reddit.com/r/ClaudeAI/comments/1v2qdct/new_teach_claude_a_skill/) — 一个坏消息一个新功能。
- **r/StableDiffusion 几乎被 Krea2 + LTX-2.3 霸屏**：[Krea 2 styles（wildcards）](https://www.reddit.com/r/StableDiffusion/comments/1uzdj7o/krea_2_styles_wildcards_txt/)、[用 LTX 2.3 把整部电影从 4:3 扩到 16:9](https://www.reddit.com/r/StableDiffusion/comments/1v0ofkg/i_expanded_an_entire_movie_from_4x3_to_16x9_using/)。

### AWS/云/工程（r/aws · r/devops · r/programming）

- [How to Reduce Lambda Bill](https://www.reddit.com/r/aws/comments/1uzcqx7/how_to_reduce_lambda_bill/) — 计费事故后的省钱实务。
- [我不信任 AGENTS.md 作为密钥脱敏边界](https://www.reddit.com/r/devops/comments/1v1fihb/i_dont_trust_agentsmd_as_a_secretredaction/) — 靠写给 agent 的说明文件来防止泄露密钥并不可靠。
- [Zig 提议引入「真正内存安全（不像 Rust）」的编译模式](https://www.reddit.com/r/programming/comments/1v1mpxw/zig_proposes_introducing_an_actually_memory_safe/) + [A History of IDEs at Google](https://www.reddit.com/r/programming/comments/1v0gkin/a_history_of_ides_at_google/) — 语言和工具热帖。

### 数据科学/学术（r/datascience · r/statistics · r/AskAcademia）

- [今天的数据科学毕业生普遍缺什么](https://www.reddit.com/r/datascience/comments/1v4l44b/what_do_todays_data_science_graduates_commonly/) + [LLM 的上下文退化：论文实际怎么说](https://www.reddit.com/r/datascience/comments/1uyt3b7/context_degradation_in_llms_what_the_papers/)（上下文越长模型表现越差的现象）。
- [Real Analysis 会成就还是毁掉我](https://www.reddit.com/r/statistics/comments/1uzkdxd/will_real_analysis_make_or_break_me_education/) + [做了个交互式学习 Transformer 架构的网站](https://www.reddit.com/r/statistics/comments/1v42s6j/i_have_built_an_interactive_site_to_study/)。
- [追求教职对我毫无意义](https://www.reddit.com/r/AskAcademia/comments/1v29vnq/pursuing_a_faculty_position_makes_absolutely_no/) + [Pimentel 谈同行评审的不对称性](https://www.reddit.com/r/AskAcademia/comments/1v1t4nl/andy_d_pimentel_on_the_peer_review_asymmetry/)。

## 待核实的问题

- OpenAI 与 HF 的事故会不会推动「AI 爬虫 / 自动化限流」的行业规范？
- 「Google 跌出 top 15」是社区情绪还是真实采用数据？RSS 没有点赞数，无法判断热度量级。
- Anthropic 被诉的具体案由是什么？对 Skills 等新功能有没有影响？

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取概况

- 本份承接 [[2026-W30-reddit-hot]]（07-20），同周补抓故加 `b` 后缀避免覆盖。
- **数据来源:** 12 个跟踪 subreddit 的 `.rss` top-of-week feed（`scripts/reddit_fetch.py`）。
- **RSS 局限:** 账号 Reddit OAuth 仍被卡，无 score / 评论数，热度只能用各子版 top-of-week 的 rank，无法跨子版数字排序；跨社区强度按命中子版数衡量（原表用 🔥 数，现改为强/中/弱）。
- **本周体量:** 12 子版全抓到，合计 279 帖；首轮 8 子版成功，r/singularity、r/StableDiffusion、r/programming、r/AskAcademia 首轮 429，delay 25 补抓成功（各 25）。r/datascience（10）、r/statistics（19）为 RSS 截断。
- **与上一份 W30 去重:** AWS 十亿计费、Kimi K3、Qwen3.8 等主线延续（原文标 [已见 W30]），本份聚焦新增热点。
- 原文关联：OpenAI×HF 事件与同周 tech-blogs 周报 [[2026-W30b(tech-blogs)]] 的 deep-dive 同源（Simon Willison + OpenAI News），原文称「四源共振」；「AI 爬虫限流规范」与 tech-blogs 周报是同一 open question；LeCun 世界模型帖呼应同周 HF digest 主线。

#### References

所有引用为脚本输出的真实 permalink（见正文）；完整 279 帖合并数据来自 `reddit_fetch.py` RSS 抓取。RSS 无 score/评论数，热度仅代表各子版 top-of-week 排序。

</details>
