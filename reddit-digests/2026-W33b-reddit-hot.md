# Reddit 热门 · 2026-W33b（08-11 第二次抓取）：三小时只多了 9 帖，补记几条早上漏掉的

- **Date:** 2026-08-11（ISO W33 第二份，同日早上一份是 [[2026-W33-reddit-hot]]）
- **Tags:** #reddit #digest #方法学 #抓取节律

## 本期看什么

这是同一天的第二份，信号很少，所以写得短。

- **三小时内真正新进榜的只有 9 帖，每个子版正好 1 条。** Reddit 的「本周热门」是按周排的榜单，几小时内只会挪一格。
- **Qwen 3.8-27B 当时只是「已宣布」，权重还没放出。** r/LocalLLaMA 新帖标题是「coming this week」。上周 [[2026-W32b-reddit-hot]] 写成「已经落地」，说得太满了。
- **MiniMax H3 视频模型霸榜四期后，第一次被拿来和 Seedance 2.5 正面对比。**
- **AWS 新账号在 Bedrock 前沿模型上配额为 0**，是早上「账号被封、支持没人回」主线之外的又一个摩擦点。
- **r/LocalLLaMA 有人问「开源小模型是不是断供了」**，和开放权重热潮形成反差。

## 9 篇新进榜的帖子

| 子版 | rank | 帖子 | 说明 |
|---|---:|---|---|
| r/LocalLLaMA | 7 | [**Qwen 3.8-27b coming this week**](https://www.reddit.com/r/LocalLLaMA/comments/1vl8bpt/qwen_3827b_coming_this_week/) | 说明权重当时还没放出，只是宣布。上周记的「Daniel Han 验证只需 17GB 显存」应理解为「已宣布、权重待发」 |
| r/StableDiffusion | 24 | [**Seedance 2.5 vs Minimax H3，同一 prompt、30 秒、单次生成不剪辑**](https://www.reddit.com/r/StableDiffusion/comments/1vjoj7s/seedance_25_vs_minimax_h3_same_prompt_30s/) | H3 连续霸榜后第一个被正面对比的对手 |
| r/OpenAI | 24 | [Vibe Coding：加个新功能，整个项目就崩了](https://www.reddit.com/r/OpenAI/comments/1vjotht/vibe_coding_you_add_a_new_featurepatch_and_the/) | 和早上 r/aws「未测试的 AI 代码直接进 staging」同类，这条是个人开发者视角 |
| r/ClaudeAI | 17 | [为什么 Fable 老说 "load-bearing"](https://www.reddit.com/r/ClaudeAI/comments/1vkvovf/just_realized_why_fable_cant_stop_saying/) | 模型口头禅。和「Opus 5 啰嗦」一样，用户开始把模型的语言习惯当作可辨认的特征 |
| r/aws | 14 | [CDK：环境配置放代码里还是 YAML/vars 文件里？](https://www.reddit.com/r/aws/comments/1vl9j1k/cdk_do_you_keep_environment_config_in_code_or_in/) | 日常工程 |
| r/singularity | 24 | [Holy mother of Google Amodei!](https://www.reddit.com/r/singularity/comments/1vhjwf6/holy_mother_of_google_amodei/) | 标题没有实质信息，不展开 |
| r/programming | 20 | [把整数除法搬到浮点上是很容易的](https://www.reddit.com/r/programming/comments/1vl8ulp/moving_integer_division_to_floatingpoint_is/) | 性能技巧 |
| r/statistics | 19 | [到底什么样的统计能说明有人真会买 1 万美元的鞋](https://www.reddit.com/r/statistics/comments/1vlap89/what_are_the_statistics_someone_would_actually/) | 日常讨论 |
| r/AskAcademia | 13 | [博后之后找不到工作，非常挫败](https://www.reddit.com/r/AskAcademia/comments/1vl8mpg/feeling_extremely_defeated_due_to_failure_to_get/) | 学术就业 |

## 早上没逐条引用、值得补记的几条

**r/aws**

- [**新账号在 Bedrock 前沿模型上配额为 0**](https://www.reddit.com/r/aws/comments/1vjuydw/new_account_with_quota_0_on_aws_bedrock_frontier/)（第 21）—— 早上记了 5 条账号封停和工单无人处理，这是同类的第 6 条，而且更具体：不是封号，是新账号拿不到前沿模型配额。早上的假设是「自动风控拦截量上升、人工申诉产能不变」；配额为 0 也属于自动化准入判定，挡住的正是最想用 Bedrock 的新客户。仍是社区单源。
- [**Claim Checks at Scale：别让每个消费者都直连 S3**](https://www.reddit.com/r/aws/comments/1vjr7pm/claim_checks_at_scale_stop_letting_every_consumer/)（第 6）—— 少见的架构模式帖。claim-check 模式指消息里只放一个指向大对象的「取件凭证」，而不是把数据本身塞进消息。
- [**Mail Manager SMTP 有一个不可调整的 50 上限**](https://www.reddit.com/r/aws/comments/1vjwr8e/aws_recommends_mail_manager_smtp_for_new_smtp/)（第 8）—— AWS 官方推荐的新路径反而卡在一个硬限制上。

**r/devops：两条和 agent 授权直接相关**

- [**内部平台 API 的 per-user token 怎么做？静态 token 感觉不对，但 OIDC 又接不上**](https://www.reddit.com/r/devops/comments/1vhi2a3/how_do_you_handle_peruser_api_tokens_for_an/)（第 20）—— 和早上「SecOps 怎么管 Claude Code 访问私有仓库」是同一个问题的下一层：授权粒度。调用方从人变成 agent 后，「每个用户一个 token」本身要重新定义。这也是评估方案里主张「权限边界按会话而不是按用户划」的现实动机。
- [公开暴露的 k8s LB 节点如何加固](https://www.reddit.com/r/devops/comments/1vfi0gg/does_anyone_have_information_on_hardening/)（第 24）。

**r/singularity 与 r/LocalLLaMA**

- [**Hassabis 预期 20 年内治愈所有疾病**](https://www.reddit.com/r/singularity/comments/1vjgmqi/demis_hassabis_expects_all_diseases_to_be_cured/)（第 11）—— 这条和他卸任 DeepMind CEO、转任 chair 在同一周。不评价预测本身，只记下「卸任」和「长期愿景表态」同时出现。
- [Anthropic CEO 据称担心新员工只在意钱，同时以 6 倍市价招活动策划](https://www.reddit.com/r/singularity/comments/1vhe3a1/anthropic_ceo_reportedly_worried_new_hires_only/)（第 21）—— 单一来源，叙事框架明显，只记录它存在。
- [unsloth 的 Muse-Glimmer-30B-GGUF 已上 HF](https://www.reddit.com/r/LocalLLaMA/comments/1vkhbuc/unslothmuseglimmer30bgguf_hugging_face/)（第 19）—— 早上说的「Muse Glimmer 发布当天就有 GGUF」的直接链接。
- [**不再有开源 SLM 了吗？**](https://www.reddit.com/r/LocalLLaMA/comments/1vfhhpq/no_more_slm_opensource/)（第 20）—— SLM 指小语言模型。开放权重叙事高涨的同时，社区在问小模型的开源供给是不是断了。对照 Muse Glimmer 主打「常驻本地 agent」，开放权重的重心也许正从「小到能本地跑」转向「大但可以自己部署」。

## 待查问题

- Qwen3.8-27B 的权重到底放出来没有？需要核实一次，再修正上周 [[2026-W32b-reddit-hot]] 的「已经落地」。
- Seedance 2.5 能分走 MiniMax H3 的注意力吗？
- 「开源小模型供给在收缩」站得住吗？值得单独查一下小模型的发布节奏。
- Bedrock 新账号配额为 0 是普遍策略还是个例？

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 数据来源：12 个子版的 `.rss` top-of-week feed。本次 12 子版全覆盖，280 帖。
- 首轮 delay 10 只拿到 8/12（185 帖，失败的是 LocalLLaMA / ClaudeAI / devops / statistics）；delay 30 的批量补抓中途死掉且零落盘；最后四个子版逐个单独抓才补齐（25/25/25/20 帖）。
- r/datascience 仅 10 帖、r/statistics 20 帖，RSS 截断，与早上一致。
- 去重口径：对照最近 5 份 digest 已引用的 231 个 permalink，得到「174 新增」。这个数字有误导性，里面有大量早上已抓到、已在 W33 按组归纳、只是没逐条给链接的帖子。两次抓取的 permalink 集合直接对比，真正新出现的是 9 帖。正文只把这 9 帖当新信号，其余标为补记。

#### 方法学收获

1. **同日二次抓取：HF 值得，Reddit 不值得。** 早上 06:12 抓 279 帖，09:0x 再抓 280 帖，3 小时内新进榜 9 帖、每个子版 1 帖，正是滚动榜单各挪一格的形态（底部进一条、顶部掉一条）。同一天 HF 两次抓取，08-11 当日桶从 14 篇涨到 20 篇（+43%），其中 3 篇直接接上主线。原因是数据源性质不同：HF 当日桶是持续回填的当天投稿，Reddit top-of-week 是按周聚合的排名。结论：`/hf-daily-papers-weekly` 值得一天两跑，`/reddit-hot-weekly` 不值得。
2. **`reddit_fetch.py` 也是全有或全无写盘，和 `add_paper.py` 同一个坑。** delay 30 的四子版批量补抓，日志显示 LocalLLaMA 与 ClaudeAI 都已拿到 25 帖，随后进程在 devops 的退避中被中断，JSON 零字节，50 帖全丢。根因是脚本处理完所有子版才写一次输出。对策（已验证）：失败的子版用 `--subs <单个> --delay 0` 逐个单独抓、各写各的文件，四次全部成功。已写进 CLAUDE.md。
3. **「同期」占位链接会污染去重基线。** 对 RSS 没给独立 permalink 的帖子，之前习惯用同子版邻近帖的链接加「同期」标注。后果是这些帖子的真实 permalink 从未出现在任何 digest 里，下次去重会被当成新帖。例如早上 W33 里提过的「program images as a flight recorder」这次就出现在「未引用长尾」里。对策：只写标题不给链接，或在 References 里单列「提及但未给独立链接」的 id 清单。本份起不再使用「同期」占位链接。
4. **rank 在同日两次抓取之间会变。** 「theoretically optimal quantization bit-width for LLMs」早上 rank 16，这次 rank 17。RSS 没有 score，rank 是唯一的热度代理，引用 rank 时应注明抓取时刻。

#### 局限

- 两条为社区单源且带叙事框架（Hassabis 的 20 年预测、Anthropic 招聘），只记录存在，未当事实陈述。
- 所有引用均为 `reddit_fetch.py` 输出的真实 permalink。

</details>
