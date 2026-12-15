# Reddit 热门 · 2026-W35b：神秘模型 Ox-Alpha 原来是 GLM-5.3-Flash，十次人工点击打败了更多数据和更大模型

- **Date:** 2026-08-27（周四；距上一份约 1 天）
- **Tags:** #reddit #digest #open-weights #data #pricing #eval

> 说明：Reddit RSS 只给标题和排名，没有点赞数和评论数。「r4」表示帖子在该子版本周榜第 4 名（从 0 开始数）。下面的解读都只基于标题，没有读正文。

## 本期看什么

- **神秘模型 Ox-Alpha 被认出来了。** 昨天有帖子说一个来源不明的「隐身模型」在 SWE 上超过 Fable；今天 r/LocalLLaMA 称它就是 zai-org 的 GLM-5.3-Flash，权重已上 Hugging Face。如果属实，这是「开放权重的低价档模型在编程上超过闭源前沿模型」。但那个 SWE 分数本身从未核实。
- **一个书籍数字化项目：更多数据、更大模型、更高分辨率全都失败，每本书十次人工点击赢了。** 他们还从十年的手工 Photoshop 裁切记录里回收了 57.5 万个标签。改变流程的形状比调参数更有用；旧的人工操作记录本身就是现成的数据。
- **OpenAI 配额收紧有了解释。** 新出 100 美元/座的 Business 套餐（2 座起），同时 Plus 的 5 小时限额回来了。有人认为这是在把重度用户推向更贵的档位。
- **DuckDB 背后的公司加入 AWS**，项目承诺保持开源。这是大厂收编基础设施第一次落到数据引擎上。
- **AWS 账号验证卡了整整一个月**，CloudFront 被锁、客服无解。这是同类投诉里第一次给出持续时间。

## 主线一：Ox-Alpha 原来是 GLM-5.3-Flash

- [First serious confirmation. Ox Alpha is GLM-5.3-Flash](https://www.reddit.com/r/LocalLLaMA/comments/1vyp1l9/first_serious_confirmation_ox_alpha_is_glm53flash/)（r/LocalLLaMA r23）
- [GLM-5.3-Flash: Frontier Intelligence, Flash Cost](https://www.reddit.com/r/LocalLLaMA/comments/1vyy3k6/glm53flash_frontier_intelligence_flash_cost/)（r4）
- [zai-org/GLM-5.3-Flash · Hugging Face](https://www.reddit.com/r/LocalLLaMA/comments/1vyyesk/zaiorgglm53flash_hugging_face/)（r22）：权重已经上了 HF。

**时间对上了。** 08-18 Nathan Lambert 说过 GLM-5.3（08-14 发布）的权重会在两周后上 HF，也就是 08-28 前后。今天（08-27）Flash 版权重已经能下载，厂商的时间承诺兑现了。

**标语直接点题。** 「Frontier Intelligence, Flash Cost」（前沿水平、Flash 价格）。如果 Ox-Alpha 就是 GLM-5.3-Flash，那条「在 SWE 上超过 Fable」的说法就从匿名传闻变成了：一个开放权重、低价档的模型在编程基准上超过闭源前沿模型。这比此前「GLM-5.3 在 CyberGym 上略高于 Mythos 5 和 GPT-5.6 Sol」更进一步，因为 Flash 档同时便宜。

**要打折扣**：

- 「first serious confirmation」仍是社区判断，没有厂商确认。
- 认出模型身份不等于核实了「超过 Fable」那个分数，原始出处从未查到。
- 权重上 HF 是确定的事实；「Ox-Alpha 是谁」在厂商确认之前仍是推断。

同子版一条感慨帖：[Whoever the fuck predicted we would have gpt 5.5 performance in coding on consumer hardware a couple months ago now, i applaud you](https://www.reddit.com/r/LocalLLaMA/comments/1vz1dkz/whoever_the_fuck_predicted_we_would_have_gpt_55/)（r17），大意是消费级硬件上已经能跑出 GPT-5.5 水平的编程能力。加上昨天的小米 AI Cube（1.2TB/s）、Apple M5 Ultra（512GB），模型能力在下沉，承载它的硬件也在同时变便宜。

## 主线二：十次人工点击打败更多数据和更大模型

[We recovered 575k crop labels from a decade of manual Photoshop work to automate book digitization — more data, ResNet-50, and higher resolution all failed; ten operator clicks per book beat them [P]](https://www.reddit.com/r/MachineLearning/comments/1vz2ojw/we_recovered_575k_crop_labels_from_a_decade_of/)（r/MachineLearning r14）

标题就说完了结论，包含一个负面结果和一个正面结果。

**负面结果：三条常规路全失败。** 加数据、换更大的模型（ResNet-50）、提高分辨率都没用；把每本书十次操作员点击放进流程反而赢了。这和两篇论文的发现形状一样：Not Worth Another Token 发现剪枝效果更取决于在哪个阶段剪，而不是用什么打分规则；A²E 发现换 harness 的效果只在多轮任务上显现。这一条的「结构」是人机交互的流程设计，不是模型或数据的任何属性。而且它来自 agent 以外的领域，说明这可能是一般规律。

**正面结果：数据可以从旧工作记录里挖出来。** 「新训练数据从哪来」此前见过三种答案，这是第四种：

| 答案 | 做法 | 例子 |
|---|---|---|
| 只用有授权的语料 | 挑数据 | DFM Mimir v1（161 个数据集，丹麦语最佳） |
| 去实体世界找 | 买或扫描 | Simon Willison 记的亚马逊把稀有书籍送进 AI 训练设施 |
| 合成渲染 | 造数据 | WorldRover-10M（同一次探索三视角重放）、TailBooster |
| 回收过去人类劳动的副产品 | 挖历史记录 | 本条 |

第四种最便宜、讨论也最少：那 57.5 万个标签早就存在，只是以「十年裁切操作记录」的形式躺着，没人把它当数据集。巧的是它和第二种是同一个场景，都是书籍数字化：一边买书来扫，一边把过去扫书的操作变成标签。

**要打折扣**：只有标题（`[P]` 是项目帖），「十次点击赢了」用什么指标、和什么对照都没核实。

## 主线三：OpenAI 配额收紧的原因

- [The 5 hour limit is ridiculous, and they definitely lowered the usage limits for Plus.](https://www.reddit.com/r/OpenAI/comments/1vz1934/the_5_hour_limit_is_ridiculous_and_they/)（r/OpenAI r24）
- [New $100 Business Plan (2 seat minimum). They finally did it. My team just switched over. This is why 5h limits are back.](https://www.reddit.com/r/OpenAI/comments/1vygebh/new_100_business_plan_2_seat_minimum_they_finally/)（r21）

昨天的观察是：单价在降（Sol 每百万 token 4/20 美元），但 Plus 的 5 小时限额回来了。今天第二条帖子给了一个解释：配额收紧和新的 100 美元/座档位同时出现，这不像是被成本逼的，更像是把重度用户往上一档推。

「This is why」是发帖人的推断，不是官方说法。但新档位和旧档位收紧同时出现，这个时间上的巧合是能观察到的事实。

把最近的成本信息放在一起，至少有三层，方向不一致：技术效率（同等能力的单位成本还在降）、元件采购（内存涨 500%、GPU 产能吃紧）、消费端配额（按用户重新分档）。在任何客户材料里说「成本」，都得先说清是哪一层。

## 主线四：GitHub Actions 又挂了，有人担心免费额度

- [GitHub confirms Actions outage caused by database issue](https://www.reddit.com/r/programming/comments/1vz0z6b/github_confirms_actions_outage_caused_by_database/)（r/programming r1），[同一条在 r/devops](https://www.reddit.com/r/devops/comments/1vz0zvk/github_confirms_actions_outage_caused_by_database/)（r8）
- [Do you think GitHub will disable actions for non paying customers?](https://www.reddit.com/r/devops/comments/1vz073j/do_you_think_github_will_disable_actions_for_non/)（r/devops r5）

这是本月第二次 Actions 故障，距 08-17 那次十天，同样跨 r/programming 和 r/devops 扩散。

第二条更值得记。「AI 让提交变便宜、审核变贵」此前见过的例子都是人力审核端过载（NeurIPS 评审崩坏、苹果 bug 赏金审核团队下线、意外的网络攻击）。GitHub 官方博客说过「你的贡献者已经是 AI-first 了」。如果 AI 生成的贡献让 CI 用量同样暴涨，先撑不住的可能是免费算力，而不是审核人力。应对办法也是老样子：把成本加回提交端，这次的形式就是收费。

这只是社区猜测，没有任何官方信号；记的是「这个担忧进了 r/devops 前五」。

## 主线五：DuckDB 加入 AWS

[DuckLabs – DuckLabs (DuckDB) to Join AWS, Projects to Remain Open Source](https://www.reddit.com/r/aws/comments/1vyyatl/ducklabs_ducklabs_duckdb_to_join_aws_projects_to/)（r/aws r1）

最近大厂收编基础设施的例子都在算力侧：AMD 收购 Taalas、4.8 亿投端侧 agent 芯片、Anthropic 商谈以 60 亿收购 Decart、OpenAI 自研推理芯片、Meta MTIA 300。这是第一次落到数据引擎上。

DuckDB 是本地/嵌入式分析引擎的代表。另一个趋势是 agent 沙箱开始配齐组件，例如 Databricks 和 Electric 把 WASM 版 Postgres 带进 agent 沙箱。两件事指向同一个需求：agent 需要一个能在沙箱里跑、不用服务端的分析引擎。

「Projects to Remain Open Source」是公告措辞，能不能做到要看治理结构，不看声明。这里只记时间点，不做预测。

## 主线六：AWS 账号验证卡了一个月

- [AWS account verification has been stuck for a MONTH — CloudFront still blocked and Support isn't helping](https://www.reddit.com/r/aws/comments/1vu945m/aws_account_verification_has_been_stuck_for_a/)（r/aws r23）
- [Unknown billing in my AWS account which I was unaware of](https://www.reddit.com/r/aws/comments/1vu3ycl/unknown_billing_in_my_aws_account_which_i_was/)（r24）

第一条把两种常见形态合到了一起：自动准入判定（新建 CloudFront 资源前要先验证账号）加上没有有效的人工复核（「Support isn't helping」），而且第一次给出了时长：一个月。卡一个月说明不是排队长，而是这个案例没有出口。

用户单方陈述，没有 AWS 回应。这类投诉的共同形态是「自动判定 + 没有救济通道」，目前见过四种理由：付了钱说没付、自动准入挡住、计量产生未激活产品的费用、因关联账号被连坐。

## 主线七：统计学家说「我讨厌合成数据」

[[D] I hate synthetic data.](https://www.reddit.com/r/statistics/comments/1vyv5eu/d_i_hate_synthetic_data/)（r/statistics r20）

合成数据最近常被当成「训练数据不够」的答案：WorldRover 的渲染数据、TailBooster 的极端值增强、MIT 的「没有极端数据也能生成极端事件场景」。此前唯一的反面材料来自安全角度（Mechanist：不安全特质能借合成数据绕过安全过滤，并跨模态迁移）。这是第一次看到从统计有效性角度的反对。

这条值得读正文。「合成数据在什么条件下会让下游推断失效」，正是给客户做评估方案时最缺的一节；agent 领域的文献几乎只把合成数据当成本或安全问题讨论。只有标题，不知道具体论证。

## 主线八：连成熟的库也有 bug

[Catching bugs in scikit-learn [D]](https://www.reddit.com/r/MachineLearning/comments/1vym6cn/catching_bugs_in_scikitlearn_d/)（r/MachineLearning r11）

昨天 r/statistics 问「怎么测试数值代码在数学上是对的」，今天 r/MachineLearning 讨论在 scikit-learn 里抓 bug。一个问方法，一个说明连最成熟的库都有问题。HF 复现 2,200 篇论文那次有两个对应例子：「Attention's forward pass and Frank-Wolfe」的反例要到第 224 步才首次出现，检查跑得太短就会漏掉；「Self-Distillation」那篇的代码默认算 forward KL，理论部分却分析 reverse KL，这就是成熟代码里静默不一致的论文侧实例。

## 其余帖子

### 俄罗斯影响力行动：社区标题多了一个细节

[OpenAI bans Russia-linked ChatGPT accounts promoting a think tank built on copied papers](https://www.reddit.com/r/OpenAI/comments/1vyhfct/openai_bans_russialinked_chatgpt_accounts/)（r/OpenAI r19）

和昨天 tech-blogs 收的官方文章（`Disrupting a new covert influence campaign from Russia`）是同一件事。社区标题多了官方标题里没有的细节：那个智库「built on copied papers」。这把影响力行动和学术抄袭连在了一起。但「copied papers」具体指什么没核实：是抄论文当智库产出，还是用抄来的论文伪造资历，两种含义差别很大。

### 「我老婆的 Claude 知道我什么」

[What my wife's Claude knows about me.](https://www.reddit.com/r/ClaudeAI/comments/1vyo76q/what_my_wifes_claude_knows_about_me/)（r/ClaudeAI r5）

持久记忆的讨论此前都是单用户视角：PrivacyPeek 把隐私审计点放到「从上下文里获取了什么」这一步，ChatGPT Computer History 跨应用记住你的工作，MemUse 把记忆评测从直接问答换成自然使用，Governed Persistent Memory 在不确定时默认不释放记忆。这一条问的是另一个人的助手知道了关于我的什么。按 PrivacyPeek 的框架往下推：被获取的信息里可能有第三方的内容，而这个第三方从来没和这个系统打过交道。只有标题，很可能是轶事或玩笑帖，记的是问题形态。

### AGI 时间表与就业

[Sam Altman tells TIME that OpenAI will achieve AGI by the end of this year.](https://www.reddit.com/r/singularity/comments/1vyyli5/sam_altman_tells_time_that_openai_will_achieve/)（r/singularity r4）、['This is crazy. This is insane': Bill Gates has changed his mind about AI and jobs](https://www.reddit.com/r/singularity/comments/1vz1ejm/this_is_crazy_this_is_insane_bill_gates_has/)（r19）。两条都是转述，只记不引。Altman 把时间表压到今年年底，但这类说法能不能检验，完全取决于 AGI 怎么定义。

### 主权云

[The Cloud Is Becoming a Geopolitical Risk](https://www.reddit.com/r/devops/comments/1vyx3zp/the_cloud_is_becoming_a_geopolitical_risk/)（r/devops r10）：云正在变成地缘政治风险。此前的例子有 r/MachineLearning 的 SovereignAI 持续学习技术报告、Mistral×HUMAIN、英国主权 AWS。它出现在 r/devops 而不是政策讨论区，说明这已经是架构选型问题。

### 出版制度

[Trying to understand why some fields treat preprints as legitimate scholarship and others still largely ignore them](https://www.reddit.com/r/AskAcademia/comments/1vx015d/trying_to_understand_why_some_fields_treat/)（r/AskAcademia r17）、[How do you actually learn the "publishing world" of your field?](https://www.reddit.com/r/AskAcademia/comments/1vz3q1w/how_do_you_actually_learn_the_publishing_world_of/)（r20）、[Avoiding plagiarism when ditched by the author of an idea](https://www.reddit.com/r/AskAcademia/comments/1vx7le0/avoiding_plagiarism_when_ditched_by_the_author_of/)（r24）。

「预印本算不算正式成果」在 AI 领域几乎不是问题，arXiv 就是主战场。这个规范差异本身可能是 AI 论文量爆炸的制度前提，ICML 能收到 23,918 篇投稿也和它有关。

### 编程与工程

- r/programming：[Casey Muratori – The Root of The Root of All Evil – BSC 2026](https://www.reddit.com/r/programming/comments/1vynzwf/casey_muratori_the_root_of_the_root_of_all_evil/)（r11）、[mold: A Massively Parallel Linker](https://www.reddit.com/r/programming/comments/1vz921w/mold_a_massively_parallel_linker/)（r18）、[Latency optimizations on the system level](https://www.reddit.com/r/programming/comments/1vycpx9/latency_optimizations_on_the_system_level/)（r20）、[The Depths of JavaScript: Minesweeper in 247 Bytes](https://www.reddit.com/r/programming/comments/1vyuagp/the_depths_of_javascript_minesweeper_in_247_bytes/)（r16）。本次新进榜的 5 条都和 AI 无关。
- r/aws：[Light one-file S3 browser](https://www.reddit.com/r/aws/comments/1vz2k4i/light_onefile_s3_browser/)（r21）、[Clean stop of a 'pod' in EKS ?](https://www.reddit.com/r/aws/comments/1vx2dnx/clean_stop_of_a_pod_in_eks/)（r22）。
- r/devops：除了上面的 [Do you think GitHub will disable actions…](https://www.reddit.com/r/devops/comments/1vz073j/do_you_think_github_will_disable_actions_for_non/)，还有 [How would you recommend learning Kubernetes and Helm effectively?](https://www.reddit.com/r/devops/comments/1vz3dvi/how_would_you_recommend_learning_kubernetes_and/)（r19）、[How much maintenance to manage a Forgejo self-hosted?](https://www.reddit.com/r/devops/comments/1vz9wis/how_much_maintenance_to_manage_a_forgejo/)（r23，自托管成本，和主权云同方向）。

### 社区生态

- [Can we reconsider the megathreads?](https://www.reddit.com/r/LocalLLaMA/comments/1vz40zv/can_we_reconsider_the_megathreads/)（r/LocalLLaMA r16）：发布潮把子版淹了，社区在讨论版务对策。
- r/StableDiffusion 仍被 MiniMax H3 占据，内容是工具和适配件，不是作品：[MiniMax H3 Acc FL2VA & REF2VA LoRAs By Wan Team](https://www.reddit.com/r/StableDiffusion/comments/1vyvtou/minimax_h3_acc_fl2va_ref2va_loras_by_wan_team/)（r22）、[Release studio 1939 lora for minimax h3](https://www.reddit.com/r/StableDiffusion/comments/1vxl2y1/release_studio_1939_lora_for_minimax_h3/)（r20）、[The Latent Upscaler is really great!](https://www.reddit.com/r/StableDiffusion/comments/1vyj95d/the_latent_upscaler_is_really_great/)（r23）。有意思的是 LoRA 是 Wan Team 发的，一个团队在给另一个团队的模型做适配件。
- r/statistics：[[DISCUSSION] statisticians I have a question](https://www.reddit.com/r/statistics/comments/1vyujjx/discussion_statisticians_i_have_a_question/)（r10）、[[E] Looking for an MSc-level education in statistics using just the public library](https://www.reddit.com/r/statistics/comments/1vyyqc2/e_looking_for_an_msclevel_education_in_statistics/)（r11）、[[Discussion] Why choose such specific values for confidence interval of variance of a normal random variable](https://www.reddit.com/r/statistics/comments/1vyvvok/discussion_why_choose_such_specific_values_for/)（r14，又一个置信区间的具体技术问题）。
- r/ClaudeAI：[I got so fed up, I tried to take the p**s. It backfired.](https://www.reddit.com/r/ClaudeAI/comments/1vxy12f/i_got_so_fed_up_i_tried_to_take_the_ps_it/)（r18）、[What a… backwards way to confirm a typo](https://www.reddit.com/r/ClaudeAI/comments/1vycha6/what_a_backwards_way_to_confirm_a_typo/)（r23）、[How many billions of tokens do I need to burn to unlock this tier of merch?](https://www.reddit.com/r/ClaudeAI/comments/1vy8rvs/how_many_billions_of_tokens_do_i_need_to_burn_to/)（r24）。
- r/OpenAI：[Cutting edge AI safety tests be like](https://www.reddit.com/r/OpenAI/comments/1vz27pi/cutting_edge_ai_safety_tests_be_like/)（r8）、[Trust me bro taken to a new level](https://www.reddit.com/r/OpenAI/comments/1vyzrvb/trust_me_bro_taken_to_a_new_level/)（r11）、[I am unsure what I gave my copilot to make it hallucinate?](https://www.reddit.com/r/OpenAI/comments/1vydd6q/i_am_unsure_what_i_gave_my_copilot_to_make_it/)（r17）。这个子版前几名多是 meme，实质内容在 r19/r21/r24，不要只看头部。
- r/datascience：[How would you deal with unprofessional co workers](https://www.reddit.com/r/datascience/comments/1vz462h/how_would_you_deal_with_unprofessional_co_workers/)（r1）。

## 本期观察

**流程设计比加料更值钱。** 书籍数字化项目里，加数据、加模型、加分辨率都输给了十次人工点击。这和 agent 研究里「在哪个阶段做、用什么 harness」比「换什么打分规则」更重要是同一个形状。做方案时，先问流程哪一步该让人介入，再问模型够不够大。

**「成本」这个词需要带层次。** 同一周里，技术效率在降、元件采购在涨、消费端配额在重新分档。三层方向不一致，任何一层的新闻都能推翻一段笼统的「成本会继续降」。

**传闻收口得很快。** 一个来源不明的模型名，24 小时内被认出身份、权重上了 HF。但被认出的只是身份，它最初那个「超过 Fable」的分数仍没有出处。

## 待跟进

1. 「Ox-Alpha = GLM-5.3-Flash」有没有厂商确认？更重要的是，「在 SWE 上超过 Fable」的原始分数出自哪里？如果成立，这是开放权重低价档超过闭源前沿最强的一个证据。
2. 575k 标签那个项目里，「十次操作员点击」具体是什么交互？如果是「人在关键处少量标注、其余自动」，它和 HF 复现挑战那句「最可靠的结果来自有人掌舵的工作流」是同一形状，可以作为工业侧的量化例子。
3. 「[D] I hate synthetic data」的论证是什么？
4. 那个「智库 built on copied papers」具体指什么？

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 截至 2026-08-27 02:5x UTC；距上一份（W35，08-26 03:06）约 23.4 小时，这是 A/A′ 序列一直缺的「约 24 小时」数据点。
- 12/12 子版，277 帖唯一。r/datascience 仅 6 帖，历次最低（此前最低 8）；r/statistics 21 帖。本次 r/datascience 的 A 只有 1 条，连续第 10 份严重截断且创新低，值得考虑单独调整抓取参数或接受它是低产源。
- 去重：A（新进榜）= 51 ／ A′（新发布）= 31 ／ B（对照最近 5 份的 193 条已引用）= 199。

#### 抓取踩的两个坑

1. **限流比平常凶，超时也会触发「全有或全无写盘」。** `--delay 10` 主抓在 7 分钟后被超时杀掉，当时已有 7/12 成功（stderr 里逐个写着 `OK`），但脚本要全部跑完才写盘，输出 0 字节，7 个子版的成果全丢。CLAUDE.md 那条「全有或全无」此前只记了「进程被中断」，现在要加上「命令超时」。超时几乎必然发生，因为每个失败子版的退避是 5+10+20+40=75 秒，三个失败就多出近 4 分钟，总耗时不可预测。
2. **改成逐个子版、各写各的文件时，用了一个旧 run 留下的目录 `rd/`。** 脚本续跑逻辑是「文件已存在就跳过」，singularity / StableDiffusion / programming / AskAcademia 四个会被当成已拿到，直接用上 08-12 的数据（15 天前）。发现方式：列目录时注意到那四个文件 mtime 是 `08-12_10:2x`。
   - 这和 AWS 读旧 `/tmp/aws-rss.xml` 是同一族失效，形态更隐蔽：12 个子版里 4 个用半个月前的数据、8 个是新的，产出里没有任何东西能显示这件事。
   - 根因：「文件已存在就跳过」是好的续跑模式，但只要目录不是本次运行专属的，它就静默变成「读旧输入」。此前一直逐 run 编号（`rd7`/`rd8`/`hf26`/`hf27`），这次图省事用了裸名 `rd`。已换成 `rd9/` 重跑，12/12 全新。
   - 批量模式失败的 LocalLLaMA / ClaudeAI / devops 逐个抓全部一次成功，连续第九次。

#### A/A′ 序列反解榜单驻留时间

| 间隔 | A（新进榜）| A′（新发布）| A/A′ | A′ 占榜单 | 反解驻留时间 |
|---:|---:|---:|---:|---:|---:|
| 2.0 小时 | 4 | 1 | 4.00 | — | — |
| 23.4 小时 | 51 | 31 | 1.65 | 11.2% | 209h = 8.7 天 |
| 68.3 小时 | 152 | 123 | 1.24 | 38.2% | 179h = 7.4 天 |
| 91.5 小时 | — | 128 | — | 46.4% | 197h = 8.2 天 |
| 117.7 小时 | 203 | 181 | 1.12 | 65.3% | 180h = 7.5 天 |

1. A/A′ 继续单调收缩（4.00 → 1.65 → 1.24 → 1.12），新点落在序列里。
2. 若换血大致均匀，`占比 ≈ 间隔 ÷ 驻留时间`。四个间隔算出 7.4 / 7.5 / 8.2 / 8.7 天，中位约 7.9 天，从独立方向印证 08-18 立的「top-of-week 跨度 7 天是硬边界」（当时靠的是「4.9 天空缺后发布日期覆盖整七天」）。略超 7 天是预期的：`t=week` 是滚动窗口，采样又有最多一天滞后。
3. 回答 08-26 留的待跟进第 5 条：对 A∖A′ = 20 帖（昨天已在、今天才爬进 top-25）算「发布→进榜」延迟：

| 量 | 值 |
|---|---|
| 中位 | 37.7h |
| 均值 | 62.0h |
| p25 / p75 | 30h / 95h |
| 范围 | 25.1 – 155.9h（6.5 天） |
| 对照：A∩A′（新发布且进榜）年龄中位 | 11.7h |

   「20/20 都超过 23.4h」不是发现而是构造使然（A∖A′ 的定义就是发布于昨天抓取之前）。分布才是真信息：一条帖子爬进榜单的典型时点是发布后约 1.6 天，四分之一要等 4 天以上。
4. 这 20 条爬升帖的 rank 全部落在 r14–20，「扫 rank ≤5 未引用条目」抓不到它们。两条规则覆盖互不重叠的两群：

| 规则 | 覆盖的帖子 | 典型 rank | 典型年龄 |
|---|---|---|---|
| A 口径 | 爬升帖（发布后慢慢挤上来） | r14–20 | 中位 37.7h |
| 扫 rank ≤5 | 长期驻留的高位帖（如那条六天没被覆盖的 Stack Overflow） | r0–5 | 60–170h |

   正确做法是「A 当工作口径 + 照旧扫 rank ≤5」，两者是分工不是冗余。本次 rank≤5 扫描 29 条只捞到约 1 条实质（≈3%，低于此前 9%/7%）；产出率是间隔的函数，空缺之后才值钱，连续日更时接近空，属预期。

#### 线索编号与交叉引用（原文）

- Ox-Alpha：W33h 记过「GLM-5.3 在 CyberGym 上略高于 Mythos 5 与 GPT-5.6 Sol」；按 W33f 教训，「权重在 HF 上」是状态更新，「Ox-Alpha 是谁」在只有社区推断时不是。被兑现的厂商时间承诺在记录里不多见。
- 「结构性选择的效应量大于参数性选择」：此前两个证据都在 agent/LLM 内部，本条是第一个非 agent 领域案例。
- GitHub Actions：08-17 那次在 W34 记过（r/programming r0 + r/devops r1），同一子系统、同样跨子版扩散、间隔十天。「提交成本 < 审核成本」此前三个案例都是人力审核端；GitHub Blog 在 W34 说过「你的贡献者已经是 AI-first 了」。
- AWS 账号线第 18、19 个数据点；此前 17 个都没给过持续时间；形状跨越 19 条、四种理由。W34 记过「新增 CloudFront 资源前需先验证账号」。
- 统计社区连续第五份「在教 agent 评估侧缺的东西」（前四份：怎么验证数值代码 / ICC 很低时用单观察者还是平均 / 置信区间讲解 / 随机性是资产还是税）。
- 影响力行动与学术抄袭此前被当作互不相干的两条线追（「AI 被用于操纵」 vs 「评审/出版诚信」）。
- 「我老婆的 Claude」是持久记忆线上第一个跨人的消费侧实例。
- 主权云从业者侧第三个数据点；出版制度线连续第十份。
- r/programming 本次 5 条 A 里 0 条与 AI 相关，连续第四次；按 W33h 教训不据此推断社区在谈什么，且已扫过 rank≤5。
- Can we reconsider the megathreads 与此前记的「Models Day」「连续第十份被 MiniMax H3 占据」是同一现象的版务侧；H3 本份连续第十一份。
- r/OpenAI 信息密度低第三次确认，对策照旧是不按 rank 取头部。

#### 原文的自我怀疑

本份最有价值的部分（驻留时间 7.9 天、发布→进榜延迟分布、A 与 rank≤5 覆盖互不重叠、两个抓取坑）全部是关于工具链的，内容侧真正的新东西只有 Ox-Alpha 身份和那条 575k 标签。这与连续四份记的「深读采样偏向方法学」是同一现象的另一面：间隔只有 23 小时时内容侧本来就没多少新东西，而工具链问题每次都在。所以「方法学产出多」在短间隔的份里是结构性的，不能读作「本窗口方法学信号强」。

#### 原文待跟进第 5 条

驻留时间 7.9 天这个估计能否反推「每天跑一次会漏掉多少」？现有爬升帖延迟中位 37.7h、p75 95h，原则上可以算出一条帖子在两次抓取之间进榜又掉出的概率，那正是 08-26 说「测不到」的量。

</details>
