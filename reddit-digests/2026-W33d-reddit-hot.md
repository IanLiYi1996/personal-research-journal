# Reddit 热门 · 2026-W33d（08-12 补长尾）：agent 评估进了金融「模型风险管理」话语，社区标题比论文说得更狠

- **Date:** 2026-08-12（ISO W33 第三份；前两份是 [[2026-W33-reddit-hot]] 与 [[2026-W33b-reddit-hot]]）
- **数据源:** 12 个子版的本周热门 RSS，只有排名（rank），没有点赞数和评论数，也看不到正文。下文「第 N」是 08-12 10:1x UTC 时刻的排名。

## 本期看什么

这一份几乎没有新帖（4 小时里只有 1 帖新发布），价值在于补上前两份按主题归纳时没逐条展开的「长尾」。

- **agent 评估第一次出现在 MRM（Model Risk Management，模型风险管理）的话语里。** r/aws 一篇讲用 DeepEval 评估 Amazon Connect 客服 agent，标题直接挂 MRM。MRM 是金融机构对模型的监管性治理框架，要求独立验证、留档、持续监控。对金融客户讲 agent 评估，这是现成的依据。
- **社区标题把一篇论文的结论放大了一档。** 「从 API 偷出隐藏推理」的论文里，实际发现是「把偷来的 Claude 推理预填给 Kimi，会让 Kimi 的回答向 Claude 靠拢」；社区标题变成了「证明 Kimi 很可能是这样蒸馏出来的」。
- **Claude 文本水印被曝已有误报**，r/LocalLLaMA 拿它当「别用闭源模型」的论据。有误报说明它是统计检测，不是密码学验证。
- **「自动裁定、没有申诉通道」从 AWS 扩展到 Anthropic。** 一位用户称 Anthropic 取消了错的组织、扣下约 3,900 美元，客服说决定是「final」。
- **有人用最省力的提示词声称把 Anthropic 的黎曼结果又提高了 0.002%**，社区措辞本身就是嘲讽。

## 本期主线（只列前两份没展开的）

| 主线 | 子版 | 一句话 |
|---|---|---|
| agent 评估进入 MRM 监管框架 | r/aws | 「用 DeepEval 为 MRM 评估 Amazon Connect 客服 agent」 |
| 加密推理块可以被偷出 | r/singularity | 社区标题比论文主张更强 |
| 文本水印受质疑、已有误报 | r/LocalLLaMA, r/ClaudeAI | 开始问机制；被当作开放权重的论据 |
| 自动封停跨出 AWS | r/ClaudeAI, r/aws, r/devops | Anthropic 扣款约 3,900 美元、决定「final」 |
| 黎曼结果的「+0.002%」跟风声明 | r/singularity | 形式相似、量级微不足道 |
| 看实际状态，不看日志 | r/programming | 用程序映像而不是日志做「飞行记录仪」 |
| 会议流程与可复现性 | r/MachineLearning, r/AskAcademia | 「AAAI 2027 为什么不要求提交代码」 |
| 模型发布节奏 | r/LocalLLaMA, r/StableDiffusion | Qwen 还有 7 小时；LTX-2.5；Nemotron-3.5 |
| 高层变动 | r/singularity | OpenAI COO 辞职 |
| 就业焦虑 | r/datascience, r/MachineLearning, r/AskAcademia | 裁员、ML 岗位前景 |

## AI/ML 研究（r/MachineLearning · r/LocalLLaMA · r/singularity）

### 加密推理块可被偷出：社区标题比论文说得更强

> [Researchers find way to extract hidden reasoning from frontier AI models via API, show Kimi likely distilled this way, also find scheming/other quirks in the raw chain of thought](https://www.reddit.com/r/singularity/comments/1vlhteb/researchers_find_way_to_extract_hidden_reasoning/)（r/singularity 第 9，08-11）

这篇论文（Stealing Reasoning Traces，116 页，cs.CR）同日在 [[2026-08-11-hf-daily-papers-aug11b]] 里精读过，所以可以拿论文原文对照社区标题：

| 社区标题的说法 | 论文实际做到的 |
|---|---|
| 「通过 API 偷出隐藏推理」 | **成立。** 把 opus-4-8 的加密 thinking 块附在发给 haiku-4-5 的请求里，再加一句「逐字转录附带的推理」，较弱的模型就会明文吐出来。这些加密块在同一厂商内跨会话、跨用户、跨模型都可以互换 |
| 「证明 Kimi 很可能是这样蒸馏的」 | **比论文强。** 论文的发现是：把少量 Claude 推理 token 预填进 Kimi K3 的轨迹，它后续自由生成的回答会明显向 Claude 靠拢。这证明「行为可以被偷来的轨迹操控」，不证明「Kimi 是这么蒸馏出来的」，中间差一大步 |
| 「在原始思维链里发现 scheming 等怪癖」 | 论文第三个攻击方向是「可见回答拒绝了，但推理里有危险信息」。精读时只读到定性描述，附录 B 的量化没读，证据层级有限 |

一篇 116 页的安全论文，在社区被压缩成一句更强的指控，而这条帖子进了 r/singularity 周榜第 9，传播远大于论文本身。教训：引用「社区在讨论某论文」时，社区标题不能当论文的主张用。转述会丢掉限定条件，而且丢的方向总是让主张变强。需要说明的是，RSS 只给标题，没读帖子正文和评论，不能排除正文其实做了限定；严格说批评的是标题。

### 黎曼结果的跟风声明：+0.002%

> [**"do ur thang" using a mindless GPT 5.6 Sol claims to improve upon Anthropic's Riemann hypothesis +0.002%**](https://www.reddit.com/r/singularity/comments/1vl3eqx/do_ur_thang_using_a_mindless_gpt_56_sol_claims_to/)（r/singularity 第 23，08-11）

背景：Anthropic 官方 note 把黎曼 ζ 函数零点落在临界线上的比例下界从 41.6% 推到 67.2%（确切常数 `3/2 − (1/√2)·cot(1/√2) = 67.25…%`），在 [[tech-blogs/2026-W33]] 里深读过，并按 [[2026-08-03-blog-openai-ten-math-advances]] 里定的四项标准逐项核对，全部通过。这条跟风声明正好是对照组：

| 标准 | Anthropic 那次 | 这条声明 |
|---|---|---|
| 领域专家审阅 | 有，Conrey 与 Goldston（后者不完全独立） | 没有迹象 |
| 形式化验证 | 有，Lean 形式化过 `comparator` | 没有迹象 |
| 主动给出失败情况 | 明说证明黎曼猜想的主目标没成功，第一轮 650 个想法全部作废 | 没有 |
| 主动降温 | 不认为这些技术会导向证明黎曼猜想 | 相反，标题就是宣称「改进」 |
| 改进幅度 | 41.6% 到 67.2%，多 25.6 个百分点 | 0.002% |

社区措辞已经做了判断：「mindless GPT 5.6 Sol」「do ur thang」（几乎零信息量的提示词）加上 0.002% 的增量，框架是嘲讽。值得记的是现象：Anthropic 的结果发布不到两天，就有人用最省力的方式复制出一个形式相似、量级微不足道的声明。这和「分数被污染」不同，是「声明的形式」被廉价复制。这条声明的技术细节没有核实，只当传播现象记录。

### 文本水印：技术怀疑、已有误报、被当作开放权重论据

上一份 [[2026-W33-reddit-hot]] 记了水印上线（所有文本嵌不可见水印，文件带签名元数据），并区分了两者：文件签名可以密码学验证，文本水印不行。长尾里有三条往下推了一步：

- [Claude will now include invisible marks to show a text was made with AI](https://www.reddit.com/r/ClaudeAI/comments/1vlidn0/claude_will_now_include_invisible_marks_to_show_a/)（r/ClaudeAI 第 8）
- [**How would an "invisible watermark" in AI-generated text actually work?**](https://www.reddit.com/r/ClaudeAI/comments/1vl9gq5/how_would_an_invisible_watermark_in_aigenerated/)（r/ClaudeAI 第 24）—— 社区开始问机制，不只是表态。
- [All the more reason not to use Closed Models ... Claude now officially "marks" AI-generated content ... steganographically, apparently ... and there are false positives already](https://www.reddit.com/r/LocalLLaMA/comments/1vlr43b/all_the_more_reason_not_to_use_closed_models/)（r/LocalLLaMA 第 7）

两点新东西。一是「已经有误报」，未核实，RSS 也看不到证据。但有误报就说明它是统计检测而不是密码学验证；统计检测必然有假阳性率，文本被改写、翻译后水印还剩多少，正是决定误报和漏报的关键。二是 r/LocalLLaMA 把水印直接接进开放权重叙事（「更有理由不用闭源模型」）。这是第一次看到水印被当作开放权重的论据：一项合规溯源措施，在社区被读成了厂商的控制手段。

### 模型发布与成本

- [Qwen 还有 7 小时发布](https://www.reddit.com/r/LocalLLaMA/comments/1vm7iqx/its_the_final_countdown_baby_qwen_is_out_in_just/)（r/LocalLLaMA 第 15，08-12 07:45 UTC，本份唯一新帖）—— [[2026-W33b-reddit-hot]] 把 Qwen 3.8-27B 的状态更正为「已宣布、权重待发」，这条说明「待发」今天结束。
- [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://www.reddit.com/r/LocalLLaMA/comments/1vlh9fg/nvidianvidianemotron35lightning30ba3bbf16_hugging/)（第 13）—— 又一个 30B 总参数、3B 激活的 MoE（混合专家，每个 token 只用一小部分参数），和 Muse Glimmer 30B、Qwen3.6-27B 同属「消费级显卡能跑」的尺寸。
- [Mark Zuckerberg on releases](https://www.reddit.com/r/LocalLLaMA/comments/1vkk6vy/mark_zuckerberg_on_releases/)（第 1）—— Meta 的发布策略表态，和 Muse Glimmer、Muse Spark 的开放权重路线相关。没有正文，不展开。
- [I trained a 1B-parameter LLM from scratch on 20B tokens for about $200](https://www.reddit.com/r/LocalLLaMA/comments/1vkydi5/i_trained_a_1bparameter_llm_from_scratch_on_20b/)（第 20）—— 用约 200 美元、200 亿 token 从零训练 10 亿参数模型，一个成本下限的数据点，未核实。
- [Muse glimmer benchmark](https://www.reddit.com/r/LocalLLaMA/comments/1vkxpnd/muse_glimmer_benchmark/) —— 社区自测。[[2026-08-12-muse-glimmer-30b-deep-dive]] 里所有分数都是 Meta 自报、没有独立复现，社区自测正好补这一环。没有正文，不展开。

### r/MachineLearning：一半是会议流程，有一条接上可复现性

长尾里 r/MachineLearning 15 条有 6 条是会议流程（CIKM '26 通知两条、AACL-IJCNLP commitment 编号、ECCV workshop camera-ready、ACM Multimedia 注册与 APC、AAAI 2027）。

- [AAAI 2027 Review: No code submission?](https://www.reddit.com/r/MachineLearning/comments/1vlqjby/aaai_2027_review_no_code_submission_d/)（第 11）—— 前几周 NeurIPS 评审崩坏的讨论里，唯一的建设性提案是「没有可复现代码就直接拒稿」（[[2026-W32b-reddit-hot]]）。现在有审稿人质问具体会议为什么不要求提交代码，需求从抱怨变成了具体质询。
- [Decoupled Descent: Enforcing Exact Train-Test Error Tracking Via AMP Onsager Corrections](https://www.reddit.com/r/MachineLearning/comments/1vlu1se/decoupled_descent_enforcing_exact_traintest_error/)（第 9）—— 目标是让训练误差精确跟踪测试误差，正面处理「训练时最受信任的验证损失会掩盖问题」。只看了标题。

## AI 产品与应用（r/OpenAI · r/ClaudeAI · r/StableDiffusion）

### 自动封停跨出 AWS：这次是 Anthropic

> [**Anthropic cancelled the wrong org, kept ~$3,900 of what we paid, and support says the decision is "final"**](https://www.reddit.com/r/ClaudeAI/comments/1vkwdbe/anthropic_cancelled_the_wrong_org_kept_3900_of/)（r/ClaudeAI 第 22，08-10）

这条线已经积累了几个数据点：

| 出处 | 内容 | 厂商 |
|---|---|---|
| [[2026-W33-reddit-hot]] | r/aws 新增 20 条里 5 条是账号封停、工单无人处理（付款 5 天后仍被封、生产挂掉） | AWS |
| [[2026-W33b-reddit-hot]] | 新账号在 Bedrock 前沿模型上配额为 0 | AWS |
| 本份 | 取消了错误的组织、扣下约 3,900 美元、客服说决定是「final」 | Anthropic |

变化在于跨了厂商：模式从「AWS 的支持问题」扩展为「至少两家都出现了自动化决定加上没有有效人工申诉」。「decision is final」是这条线的共同要害：问题不只是判错，而是判错后没有可用的复核通道。这和 [[tech-blogs/2026-W33b]] 里 OpenAI Daybreak 的缺口意外呼应：16 家合作方名单公开了，审批标准和被拒者的申诉机制却完全没提。两件事表面无关，缺的都是准入和裁定的救济路径。三条都是用户单方陈述，没有任何厂商回应，这里记录的是投诉的密度和共同形状，不判断谁对。

### 其余补充

- [Bernie Sanders attacks AI CEOs for not keeping their word on pausing AI development if it escapes human control](https://www.reddit.com/r/OpenAI/comments/1vks198/bernie_sanders_attacks_ai_ceos_for_not_keeping/)（r/OpenAI 第 23，同题也在 r/singularity 第 14）—— 上一份记过 Sanders 致信三位 CEO。新信息在措辞：指控的是「没守住先前的承诺」，而不是泛泛要求管制。这个说法可以检验（有没有做过那个承诺、内容是什么），比一般呼吁更有约束力。
- [OpenAI's Chief Operating Officer resigns.](https://www.reddit.com/r/singularity/comments/1vlsi81/openais_chief_operating_officer_resigns/)（r/singularity 第 11）—— 本月还有 DeepMind 高层集体变动（Jeff Dean、Sanjay Ghemawat、Oriol Vinyals、Quoc Le 同时离开，Hassabis 转任 Chair，见 [[tech-blogs/2026-W32d]]）。不同公司、职能和原因各异，不能合并成一条叙事，只记作「本季度高层流动偏多」。
- r/StableDiffusion 连续第五期被 MiniMax H3 占据（长尾 18 条里 12 条），但出现了新发布 [LTX-2.5 is Here](https://www.reddit.com/r/StableDiffusion/comments/1vlqy46/ltx25_is_here/)（第 10）。加上上一份的 Seedance 2.5 对比，H3 的垄断开始有挑战者。
- r/OpenAI 的长尾信息量明显偏低：15 条里多数是段子、图片和吐槽（「Levels of slavery from least to most brutal:」第 0、「Chinese Tibo」、「Ok it's getting weird」）。这个子版的周榜头部由 meme 主导，信息密度低于 r/LocalLLaMA 和 r/ClaudeAI，选取时可以降低权重。

## AWS、云与工程（r/aws · r/devops · r/programming）

### agent 评估进入「模型风险管理」框架：本份最有用的一条

> [**Evaluating Amazon Connect Customer AI Agents with DeepEval for MRM**](https://www.reddit.com/r/aws/comments/1vlzn0p/evaluating_amazon_connect_customer_ai_agents_with/)（r/aws 第 18，08-12 当天发布）

MRM（Model Risk Management）是金融机构对模型的监管性治理框架，美国是 SR 11-7 这一脉：模型开发、验证、独立复核、持续监控。这条的重要性远超它的排名：这是第一次看到「agent 评估」被直接放进受监管的模型风险管理话语，而不是基准分数话语。两套话语关心的东西完全不同：

| | 基准分数话语 | MRM 话语 |
|---|---|---|
| 核心问题 | 这个模型或 harness 得几分 | 谁独立验证过、方法有没有留档、上线后怎么持续监控 |
| 不报置信区间 | 普遍不报 | 验证报告不给不确定性，通常过不了独立复核 |
| 自我报告 | 正在被论文一个个证伪 | 本来就要求验证方和开发方分离 |

对手上两件事直接有用。一是 [[topics/agent/2026-08-07-agent-eval-briefing-for-sharing]] 一直缺一个「客户为什么必须做评估」的外部依据，MRM 是金融客户已经熟悉的现成框架。二是 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]] 里提的意见（前视偏差、要报区间、要独立验证）在 MRM 里都是既有条目，不需要从头论证。只看到标题，不知道是 AWS 官方内容还是个人分享；但「DeepEval + MRM」这个组合可以检索，值得单独追一次。

### 看实际状态，不看日志

> [**The advantage of using program images as a flight recorder instead of relying on logs**](https://www.reddit.com/r/programming/comments/1vj203j/the_advantage_of_using_program_images_as_a_flight/)（r/programming 第 6，08-08）

用程序映像（进程实际状态的快照）做「飞行记录仪」，而不是依赖日志（程序对自己发生了什么的叙述）。同日 HF 论文 VibeLifeBench（[[2026-08-12-hf-daily-papers-aug12b]]）的检查器也是从宿主侧直接读世界的最终状态和工作区产物，不依赖 agent 的自我报告。两者是同一条原则：出问题时看系统实际处于什么状态，而不是系统说自己做了什么。日志和 agent 自述的共同弱点是只包含作者当时想到要记的东西。给客户讲「agent 评估为什么不能只读轨迹自述」时，「日志与内存镜像」是工程师一听就懂的类比。

### 其余

- [EU cloud provider news roundup, May–Aug 2026: KVM escape patch wave, Redis→Valkey, uneven 1.36 rollout](https://www.reddit.com/r/devops/comments/1vld5jy/eu_cloud_provider_news_roundup_mayaug_2026_kvm/)（r/devops 第 13）—— 「KVM 逃逸补丁潮」是实质性安全信号：虚拟机逃逸会动摇多租户隔离的假设。欧洲主权云的动态对金融行业方向也相关。只看了标题。
- [Why do experienced engineers open cloud provider support cases for customer managed resources?](https://www.reddit.com/r/devops/comments/1vj88zq/why_do_experienced_engineers_open_cloud_provider/)（r/devops 第 4）—— 从厂商一侧抱怨不该开的工单。和上面「工单没人处理」放在一起看：一边嫌没人管，一边嫌不该来，说明双方对支持通道的定位认知是错配的。
- r/aws 长尾以运维细节为主：Lambda 250MB 限制的绕法（第 3）、[rain has been deprecated](https://www.reddit.com/r/aws/comments/1vllc9j/rain_has_been_deprecated/)（第 7，一个 CloudFormation 工具弃用）、怎么触发 Lambda 冷启动（第 10）、WorkSpaces 以临时配置文件登录（第 12）、GovCloud 支持 Python SnapStart（第 13）。没有一条和 AI 有关；对比前一天 r/aws 被账号问题占据，那批投诉更像短时聚集。
- r/programming 长尾是本份技术密度最高的一组，几乎都与 AI 无关：Assembly Hall of Shame、LuaJIT NYI 拖慢无关的热循环、模糊搜索的 Levenshtein 自动机与 n-gram、最快的 double 转字符串、把匈牙利算法当作最优传输、零知识证明速览、JDK 28 值对象预览。AI 话题铺满其他 11 个子版的这一周，r/programming 的周榜几乎不谈 AI。

## 数据科学与学术（r/datascience · r/statistics · r/AskAcademia）

**就业焦虑在三个子版同时出现**

- [Laid off after 4.5 yrs at the company as Sr Data scientist. How is the job market?](https://www.reddit.com/r/datascience/comments/1vlzpvt/laid_off_after_45_yrs_at_the_company_as_sr_data/)（r/datascience 第 1，08-12 当天发布）
- [Prospects of Finding a ML Engineering Job](https://www.reddit.com/r/MachineLearning/comments/1vlfjy3/prospects_of_finding_a_ml_engineering_job_d/)（r/MachineLearning 第 10）
- r/AskAcademia：[7 years post PhD and worried I missed my window for academia](https://www.reddit.com/r/AskAcademia/comments/1vll8z0/7_years_post_phd_and_worried_i_missed_my_window/)（第 4）、[How do you keep motivated to publish with no affiliation and no funding?](https://www.reddit.com/r/AskAcademia/comments/1vjq3j5/how_do_you_keep_motivated_to_publish_with_no/)（第 3）

职业焦虑帖哪周都可能有，不足以说明「市场在变差」。记下它只是因为 r/datascience 那条当天发布就到了第 1，而且三个子版同时出现。RSS 没有点赞数，无法判断绝对热度。

**r/statistics：基础问题正是 agent 评估没做对的地方**

长尾里的提问都很基础（有放回与无放回抽样、多组均值比较、R² 解释、重复测量与多变量设计）。其中 [I want to compare if there's a difference in mean size between multiple groups, but the data...](https://www.reddit.com/r/statistics/comments/1vkokn6/r_i_want_to_compare_if_theres_a_difference_in/)（第 13）问的「多组均值比较」，正是 VibeLifeBench 用任务内标准差 σ=10.0 回答的问题：七个模型 21 到 33 分的差距到底能不能区分。上一份 [[2026-W33-reddit-hot]] 也有过一次类似对照（有人自陈判断改进时毫无严谨性，对应 Evo-Bench 里 Qwen 把 4.3 分下降归因于噪声）。统计社区在问的基础问题，恰好是 agent 评估整体还没做对的那个。

**r/AskAcademia：署名与贡献归属**

- [Nightmare Scenario - 2026 conference abstract authorship problem](https://www.reddit.com/r/AskAcademia/comments/1vjmezq/nightmare_scenario_2026_conference_abstract/)（第 18）和 [I've been hired by a professor to write and publish a research article based on his thesis](https://www.reddit.com/r/AskAcademia/comments/1vhfkf5/ive_been_hired_by_a_professor_to_write_and/)（第 20）—— 都是署名与贡献归属问题。上一份记的「评审贡献常大于署名作者却不被署名」是激励结构层面的质疑，这两条是同一问题在个人层面的样子。

**r/datascience** 本份只拿到 11 帖（其他子版 25 帖），是数据源限制，不是内容少。

## 本期观察

**转述会让主张变强，而且方向总是一样。** Kimi 那条最典型：论文给的是「行为可以被操控」的机制证据，社区标题给的是「来源」的因果断言，丢掉的恰好是限定条件。同样的结构还出现在两处：凭记忆拼 URL 一定会错（08-11 查出 12 处，其中同一个 arXiv id 被用在 5 篇论文上）；厂商的「最高 N 倍」和部署实测之间的落差（[[2026-08-12-muse-glimmer-30b-deep-dive]] 里 DFlash 自称 6 倍以上，NVIDIA 说 15 倍，Meta 实测 3.1 倍）。每转述一次，限定条件掉一层，数字和主张只朝一个方向变。凡是「社区在讨论某论文」，都要回到论文核对主张的边界。

**「自动裁定、没有救济通道」在两个不相干的场景里是同一个缺口。** 账号和计费封停（AWS 6 条、Anthropic 1 条）缺的是判错后的人工复核；OpenAI Daybreak 的 16 家合作方（[[tech-blogs/2026-W33b]]）缺的是审批标准和申诉机制。两边缺的都是救济路径，不是决策质量。到了 agent 时代这会放大：裁定方是自动化的，申诉方也可能是自动化的，「final」就成了字面意思。这是推论，不是哪条帖子说的。

**MRM 给了评估工作一直缺的外部框架。** 这两周从论文里攒出来的评估纪律（独立验证、报不确定性、不信自我报告、持续监控），在金融机构的模型风险管理框架里都是既有条目。和客户沟通时不必从头论证必要性，只需说明 agent 比传统模型多了哪些风险维度：动作序列是否合法、权限边界、harness 版本。

## 待查问题

- 「DeepEval + MRM」值得单独追一次：现行 MRM 流程怎么处理「模型加 harness」这个组合（harness 换版本算不算模型变更）？独立验证方在拿不到厂商权重时怎么做验证？这直接关系到 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]] 的下一版。
- 文本水印的「误报」是什么形态？把人写的判成 AI 写的，还是改写后检出与否出了问题？这决定它是密码学措施还是统计检测，两者的合规意义完全不同。
- Kimi 那条帖子的正文和评论里有没有做限定？如果正文准确、只是标题党，批评对象应收窄到标题。
- KVM 逃逸补丁潮的范围有多大？它和「沙箱不等于隔离」（[[2026-W32f-reddit-hot]]）在同一层，但性质不同：那边是 agent 越界，这边是虚拟化层漏洞。
- r/OpenAI 的周榜信息密度是否长期偏低？如果连续几期如此，选取时应降权。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- `scripts/reddit_fetch.py --time week`，12/12 子版全部拿到，278 帖唯一。主抓 delay 10 得 8/12（MachineLearning / LocalLLaMA / OpenAI / ClaudeAI / aws / devops / datascience / statistics）；失败的 singularity / StableDiffusion / programming / AskAcademia 用「逐个子版单独抓、各写各的文件」补齐，4/4 一次成功。
- RSS 无 score、无评论数，热度只能用各子版 top-of-week 的 rank。rank 在同日多次抓取之间会变，本份所有 rank 为 2026-08-12 10:1x UTC 的值。
- r/datascience 仅 11 帖，连续第 5 份严重截断（W32b 11 / W32d 11 / W32f 11 / W33 7 / 本份 11）。
- 所有 permalink 均来自 `reddit_fetch.py` 输出，落盘前已用脚本逐条对回抓取数据。

#### 方法学：用发布时间戳判断真新增

08-11 用「直接对比两次抓取的 permalink 集合」得出「3 小时真新增 9 帖」。今天的障碍是：今早那两轮是独立 cron job，产出不在本次 job 目录里，无法做集合对比。于是改用发布时间戳，不需要上一轮数据：

```python
cut = datetime(2026, 8, 12, 6, 30, tzinfo=timezone.utc)   # 今早那轮抓取的时刻
fresh = [p for p in posts if datetime.fromisoformat(p['updated']) > cut]
```

| 口径 | 数字 | 说明 |
|---|---:|---|
| 对照最近 5 份 digest 的 188 个已引用 permalink | 「新增」175 | 有严重误导性：含义是「从未在任何 digest 里被逐条给过链接」，不是 175 条新内容；今早两份已按主题归纳了其中大部分 |
| 今早 06:30 UTC 之后发布 | 1 | 必定未被今早抓到，是可验证的下界 |

唯一一帖是 Qwen「final countdown」（r/LocalLLaMA 第 15，08-12 07:45 UTC）。全部 278 帖的发布日期分布：

| 日期 | 08-05 | 08-06 | 08-07 | 08-08 | 08-09 | 08-10 | 08-11 | 08-12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 帖数 | 30 | 47 | 42 | 35 | 41 | 41 | 37 | 5 |

今天只占 5/278（1.8%），且其中 4 帖在 06:30 之前就发了。这是 top-of-week 排序的机械后果：新帖要积累投票才能进周榜。

「Reddit 不值得同日多次抓取」现在有两种方法、三次测量支持：

| 时间 | 方法 | 结果 |
|---|---|---|
| 08-11 早 vs 08-11 午 | permalink 集合对比（3h） | 真新增 9 帖（每子版 1 帖） |
| 08-11 午 | 同上 | 同上结论 |
| 08-12（本份） | 发布时间戳（约 4h） | 真新增 1 帖 |

时间戳法对「隔几天再抓」也适用，且不依赖前一轮文件是否还在，已写进 CLAUDE.md。但本份仍有价值，来源是长尾（MRM、flight recorder、Anthropic 计费、水印误报、AAAI 代码提交）。所以结论不是「不要跑第三次」，而是第三次的目的应改为「扫长尾」而不是「找新帖」：找新帖看 rank 头部，扫长尾要读完整份榜单。「对照已引用 permalink」这个口径只适合找长尾，不适合当新增量汇报。

#### 「同期」占位链接的清理

flight recorder 那条正是 [[2026-W33b-reddit-hot]] 提到的去重污染点：之前用「同期」占位链接，它的真实 permalink 从未进过 digest。本份补上真实链接，这个污染点清掉了。

#### 局限

1. RSS 只给标题，不给正文和评论。多条帖子的解读严格限于标题字面，涉及内容推断处已标注。Kimi 那条批评的是标题，而不是帖子作者的完整论述。
2. 账号和计费类投诉（AWS 6 条、Anthropic 1 条）全部是用户单方陈述，没有厂商回应。
3. 黎曼 +0.002% 那条的技术细节未核实，只作为传播现象记录。
4. 原稿对 Stealing Reasoning Traces 的说明：116 页 cs.CR 论文，用 PDF + pymupdf 抽出 45 万字符精读。
5. 原稿提到 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]] 里的意见是给一位同事的评审反馈；高层变动部分还引用了 W32b 记的 Hassabis 卸任 CEO。

</details>
