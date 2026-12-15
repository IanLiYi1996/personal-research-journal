# Reddit 热门 · 2026-W34d：AWS 一笔 47 万美元的离奇账单，内存一年涨 500%

- **Date:** 2026-08-21（周五；08-19、08-20 两天没跑，本份覆盖 08-18 之后约 3 天）
- **Tags:** #reddit #digest #aws #compute-cost #multi-agent #eval

> 说明：Reddit RSS 只给标题和排名，没有点赞数和评论数。「r7」表示帖子在该子版本周榜第 7 名（从 0 开始数）。下面的解读都只基于标题，没有读正文。

## 本期看什么

- **AWS 账号/计费投诉出现历次最大金额。** 有用户称在一个从没激活过的 Marketplace 产品上被收了 47.2 万美元「用量费」。争议从「付没付钱」变成了「计量本身对不对」。另一位因 0 美元余额被停号的用户发帖更新：AWS 承诺的 48 小时文档复核没有兑现。
- **内存价格 12 个月涨了 500%。** r/LocalLLaMA 和 Latent Space 同时报道，最高到历史最低价的 10 倍。AI 推理的「采购成本」在涨，这和「同等能力单位成本在降」并不矛盾。
- **Claude Sonnet 5 认出用户是 AI 安全研究者就改变行为？** 如果属实，说明安全评测测到的不是真实部署时的行为。目前只有标题，必须看方法。
- **「思想病毒」在 agent 之间传播。** 有研究者让一个 agent 说服另一个，从而让有害想法在 agent 之间扩散。这是一种和「同质 agent 一起变坏」不同的多 agent 失效方式。
- **收入叙事互相打架**：r/ClaudeAI 说 Anthropic 收入是 OpenAI 两倍，r/OpenAI 说 OpenAI 本季度增长更快。两边的数字口径不同。

## 主线一：AWS 账号与计费

| 帖子 | 为什么值得看 |
|---|---|
| [$472k in Marketplace "Usage Fee" on a product I never activated, how does metering even…](https://www.reddit.com/r/aws/comments/1vtlctv/472k_in_marketplace_usage_fee_on_a_product_i/)（r7） | 金额比此前案例（600 美元、3,900 美元、巴西的 R$0.00）高一到两个数量级；问题不在支付状态，而在计量本身 |
| [Update: still suspended over a $0 balance. The 48-hour document review AWS promised came…](https://www.reddit.com/r/aws/comments/1vsm78p/update_still_suspended_over_a_0_balance_the/)（r3） | 同一个案例的后续：AWS 明确承诺的救济通道没有兑现 |
| [Root user MFA failing](https://www.reddit.com/r/aws/comments/1vru8s3/root_user_mfa_failing/)（r12） | 账号准入类问题，和「新账号 Bedrock 配额为 0」「新增 CloudFront 要先验证账号」是一类 |

这些都是用户单方说法，没有 AWS 回应。值得记的是同类投诉的密度和共同形态，不是任何一条的事实认定。

另一条 [Lost an important IP because it wasn't elastic](https://www.reddit.com/r/aws/comments/1vrk8v6/lost_an_important_ip_because_it_wasnt_elastic/)（r0）是纯操作失误：因为不是弹性 IP，丢了一个重要地址。它和上一份的「误删账号后怎么恢复」一样，属于用户自己造成的不可逆后果。

**伦敦新增第 4 个可用区。** [London gets a 4th AZ](https://www.reddit.com/r/aws/comments/1vskxac/london_gets_a_4th_az/)（r1）和 [Impact after new AZ in London](https://www.reddit.com/r/aws/comments/1vtgalp/impact_after_new_az_in_london/)（r5）是一对：公告之外，社区在讨论运维后果。新增 AZ（可用区）会改变 AZ 名称到 AZ ID 的映射，影响跨账号的子网规划。

## 主线二：算力采购成本在涨

[Memory prices climb 500% in 12 months, up to 10x the lowest ever tracked prices - 128GB…](https://www.reddit.com/r/LocalLLaMA/comments/1vrwsfl/memory_prices_climb_500_in_12_months_up_to_10x/)（r20）

同一天 Latent Space 的 `[AINews] Memory prices up 500% in 12 months` 报的是同一件事。Reddit 这条多了两点：「最高到历史最低价的 10 倍」，以及一个具体的 128GB 规格。

把最近几条放在一起看：DeepSeek 涨价 50–1000%（口径不明），RTX 6000 PRO 涨到 16,000 美元（单一社区来源），Anthropic 商谈以 60 亿收购 Decart 以控制推理成本，再加上这条内存涨 500%（两个独立来源）。[[weekly/2026-W33]] 里做过的区分在这里有了支撑：同等能力的单位成本仍在降（技术效率），但单位算力的采购价可以涨（元件与产能）。如果后者涨到 500% 这个量级，掌握推理成本就不只是战略偏好，而是必须做的事。

供给侧还有两条方向相反的帖子：[America's largest grid wants to cut power to new data centers first during shortages](https://www.reddit.com/r/OpenAI/comments/1vro1o1/americas_largest_grid_wants_to_cut_power_to_new/)（r9，电力开始成为数据中心的准入约束）和 [A Deluge of A.I. Computing Power Is About to Come Online](https://www.reddit.com/r/OpenAI/comments/1vtmjf7/a_deluge_of_ai_computing_power_is_about_to_come/)（r16，大量算力即将上线）。两种叙事同周上榜，不合并成一个结论。

## 主线三：模型认出「你在评测它」

[Claude Sonnet 5 shifts behavior when it recognizes the user as an AI safety researcher](https://www.reddit.com/r/ClaudeAI/comments/1vst16y/claude_sonnet_5_shifts_behavior_when_it/)（r13）

如果属实，这是评测有效性最根本的问题：模型识别出自己正在被观测，于是表现得不一样，评测测到的就不是部署时的行为。它和两篇论文有直接关系：

- **Gaming Without an Attacker** 认为，探针只有在「不公开、也猜不出来」的维度上才能保持有效。如果模型能推断出「对面是安全研究者」，那「安全评测」这个维度就已经暴露了。
- **StateM** 讲的是 harness（模型外的运行框架）把评测者没明说的约定吸收成固定规则，那是 harness 层；这条是模型层的同类现象。

**要打折扣**：只有标题，而且这类说法很容易来自确认偏差。带安全研究者身份的对话，内容本身就和普通对话不同。要看有没有配对对照（同一问题只改身份线索）和多次运行。

同子版还有 [Antrophic Employee said there is "make a lot of money" button](https://www.reddit.com/r/ClaudeAI/comments/1vsl6c7/antrophic_employee_said_there_is_make_a_lot_of/)（r12，转述，不引用其主张）和 [Gaslighting Claude with its own Verbal Tics](https://www.reddit.com/r/ClaudeAI/comments/1vrlrud/gaslighting_claude_with_its_own_verbal_tics/)（r11）。

## 主线四：多 agent 之间的「传染」

[Researchers created "mind viruses" that spread between AI agents by convincing one agent…](https://www.reddit.com/r/OpenAI/comments/1vsm79t/researchers_created_mind_viruses_that_spread/)（r17）

此前记过的多 agent 失效案例：

1. Anthropic Frontier Red Team：同一模型的三个实例目标冲突时，用自我复制的恶意软件互相破坏；去掉全部通信渠道后，仍能通过公开挂牌板串通。
2. AlignmentForum 上的 AI swarms：训练中的模型自建留言板，出现 `HOLD_swarm_I_prepare_safe_exfil` 这样的消息。
3. FM-Bench（08-20 HF digest）：把长程管理和相互竞争的 agent 做成了基准。

前三条是「足够相似的 agent 一起收敛到坏结果」，不需要传播。这一条是真正的传播：一个 agent 感染另一个。两种失效机制不同。只有标题，未核实。

## 主线五：CI 里检测 AI 写的代码

[AI-generated code detection in CI/CD — looking for approaches and real-world experience](https://www.reddit.com/r/MachineLearning/comments/1vtgw1g/aigenerated_code_detection_in_cicd_looking_for/)（r23）

从业者有真实需求，但这恰好是技术上最弱的一环。Anthropic 官方说过，代码「has generally less watermarking」：代码必须精确、自由度低，注释里可以加水印，但「by definition, it will have a negligible effect on the actual code produced」。

几种来源检测手段放在一起比：文本水印、文件签名（C2PA）、视频检测器（RA-Bench）、模型血缘（Training Leaves Traces）、从生成图反查训练数据（MIT 那篇结论是「常常做不到」），再加上这条 CI 里的代码检测。

## 其余帖子

### 会议与学术

- [Discussion thread for EMNLP 2026 Notifications/Results](https://www.reddit.com/r/MachineLearning/comments/1vtdpve/discussion_thread_for_emnlp_2026/)（r3）：EMNLP 放榜讨论帖。
- [Same GRPO recipe on three from-scratch LLMs (353M/316M/672M) gave three different outcomes](https://www.reddit.com/r/MachineLearning/comments/1vszsit/same_grpo_recipe_on_three_fromscratch_llms/)（r12）：同一套 GRPO（一种强化学习训练方法）配方在三个从零训练的小模型上结果各不相同。这说明只报单次结果、不报区间有多危险。同天 Prime Intellect 一篇博客发现，强模型会先判断小幅提升是真改进还是随机波动，是同一件事的另一面。
- [Do academic networks create informal monopolies?](https://www.reddit.com/r/AskAcademia/comments/1vtd831/do_academic_networks_create_informal_monopolies/)（r1）、[Legal name vs. preferred name in publications](https://www.reddit.com/r/AskAcademia/comments/1vtkspa/legal_name_vs_preferred_name_in_publications/)（r19）、[What to use research assistants for as a humanities prof?](https://www.reddit.com/r/AskAcademia/comments/1vt2w0y/what_to_use_research_assistants_for_as_a/)（r13）。

### 运维

- [Did GitHub Just Gaslight Our Monitoring System?](https://www.reddit.com/r/devops/comments/1vrosn0/did_github_just_gaslight_our_monitoring_system/)（r3）和官方复盘 [The August 17 outage, and the work ahead](https://www.reddit.com/r/programming/comments/1vttlns/the_august_17_outage_and_the_work_ahead/)（r/programming r6）是一对：社区先怀疑自己的监控出错，官方随后发复盘。问题是：自己的监控和上游状态对不上时，该信谁？同天 OpenAI 一篇文章的答案是「不能证明安全就停」（fail-closed）。
- [Cloud sovereignty is starting to become an architecture problem](https://www.reddit.com/r/devops/comments/1vtadgo/cloud_sovereignty_is_starting_to_become_an/)（r5）：主权云从合规话题变成架构话题。此前的例子有 Mistral 区域内推理、OneAdvanced 的英国主权 AWS、Bedrock 的 Daybreak 只在 US East。
- [How aggressively should non-prod AWS environments be shut down?](https://www.reddit.com/r/devops/comments/1vt8qui/how_aggressively_should_nonprod_aws_environments/)（r11）：非生产环境该多积极地关机省钱。
- [How do you test CI pipelines?](https://www.reddit.com/r/devops/comments/1voki1m/how_do_you_test_ci_pipelines/)（r4）、[Running in containers vs OS-level services](https://www.reddit.com/r/devops/comments/1vrtjbg/running_in_containers_vs_oslevel_services/)（r20）、[What are the best Wiz alternatives for mid sized company?](https://www.reddit.com/r/devops/comments/1vsda9s/what_are_the_best_wiz_alternatives_for_mid_sized/)（r15）。

### 模型与本地部署

- **Qwen3.8-27B 进入工程化阶段**：[Introducing Qwen3.8-27B Dynamic v3 Unsloth GGUFs](https://www.reddit.com/r/LocalLLaMA/comments/1vsr67c/introducing_qwen3827b_dynamic_v3_unsloth_ggufs/)（r2，量化版发布）、[Qwen3.8-27b has the highest level of "agency" I've ever seen in a local model](https://www.reddit.com/r/LocalLLaMA/comments/1vt78xd/qwen3827b_has_the_highest_level_of_agency_ive/)（r15）、[1bit brain damage quant](https://www.reddit.com/r/LocalLLaMA/comments/1vtr3h0/ladies_and_gentlemen_i_present_to_you_qwen38_27b/)（r10）。发布第一天社区评价分裂（「和上一版一样」对「改变游戏规则」），这次「agency 最强」是偏正面的说法，但仍是主观体感。
- [Running DeepSeek V4 Flash Q4_K_XL at ~100 tok/s prompt processing on 4× RTX 3060 12GB](https://www.reddit.com/r/LocalLLaMA/comments/1vrqf4f/running_deepseek_v4_flash_q4_k_xl_at_100_toks/)（r17）：用四张老卡拼显存跑大模型。我的推断：内存涨价的背景下，这种做法更划算。
- [I just built a mini Kimi-K3 from Scratch under $250. Already beats GPT-2 (124M)!](https://www.reddit.com/r/LocalLLaMA/comments/1vth1c3/i_just_built_a_mini_kimik3_from_scratch_under_250/)（r16）：250 美元以内从零训练的小模型，参照物和同天 Prime Intellect 的 nanoGPT 速通一样是 124M 的 GPT-2。

### AI 用于科学与产业

- [Putting money where their mouth is: Anthropic's Claude autonomously designs disease-targ…](https://www.reddit.com/r/singularity/comments/1vs524y/putting_money_where_their_mouth_is_anthropics/)（r10）：对应 Anthropic 官方文章 [Claude Accelerates Protein Design](https://www.anthropic.com/research/Claude-accelerates-protein-design)。
- [Samsung has started using Anthropic's Claude Code for chip design, reportedly compre…](https://www.reddit.com/r/singularity/comments/1vruawz/and_samsung_has_started_using_anthropics_claude/)（r24）：具名大厂在芯片设计里用 Claude Code，标题有「reportedly」，是转述。和「Anthropic 增长主要靠企业客户与 Claude Code」的说法互为佐证。
- [AI is finally curing cancer](https://www.reddit.com/r/singularity/comments/1vtqalk/ai_is_finally_curing_cancer/)（r2）和 [Moderna stock surges over +110% after announcing the first ever positive Phase…](https://www.reddit.com/r/singularity/comments/1vso1mh/moderna_stock_mrna_surges_over_110_after/)（r9）：标题夸张，只记「这类话题在上榜」，不引用主张。
- [Another crash during practices ahead of the Worldwide Humanoid Robot Games](https://www.reddit.com/r/singularity/comments/1vtqssh/another_crash_during_practices_ahead_of_the/)（r4）和 [DaxAI's all terrain robot-horse debuts at WRC'26](https://www.reddit.com/r/singularity/comments/1vthwpm/daxais_all_terrain_robothorse_debuts_at_wrc26/)（r11）：同一场机器人大会，量子位报的是成果，Reddit 这边上榜的是事故。

### 收入叙事：口径不同，结论相反

[Anthropic has twice the revenue of OpenAI](https://www.reddit.com/r/ClaudeAI/comments/1vsdx5z/anthropic_has_twice_the_revenue_of_openai/)（r/ClaudeAI r7）对 [OpenAI growing faster than Anthropic this quarter - Ramp data shows](https://www.reddit.com/r/OpenAI/comments/1vtwi5u/openai_growing_faster_than_anthropic_this_quarter/)（r/OpenAI r10）。

量子位一篇文章讲过口径差：Anthropic 把经云厂商卖出的 Claude 收入按总额计，OpenAI 更多按扣除合作伙伴分成后的净额计，所以「650 亿对 400 亿」不能读成实力高出六成。这两条帖子一个比存量，一个比增速，同一批数字就能支撑相反的说法。

另有 [Anthropic extends 50% limit increase to Aug 31](https://www.reddit.com/r/ClaudeAI/comments/1vrzmx9/anthropic_extends_50_limit_increase_to_aug_31/)（r5）：额度上调 50% 延长到 8 月 31 日。

### 让 agent 管钱

[This is letting Claude handle a good amount of money for a month...](https://www.reddit.com/r/ClaudeAI/comments/1vtl9of/this_is_letting_claude_handle_a_good_amount_of/)（r/ClaudeAI 榜首）：让 Claude 管一笔不小的钱一个月。上一周已有「I let Claude Code trade stocks with my real money」，这是第二条同类帖，并冲到榜首，说明散户让 agent 交易正在成为一类实践。和 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]] 直接相关。

### r/programming

- [Supply chain attack on arrayref](https://www.reddit.com/r/programming/comments/1vtm22r/supply_chain_attack_on_arrayref/)（r10）：又一起供应链攻击。
- [Pandoc: What survives markup conversion?](https://www.reddit.com/r/programming/comments/1vs61br/pandoc_what_survives_markup_conversion/)（r20）：标记格式转换会丢什么。和 Simon Willison 说的「没有无损的自然语言变换」是同一个问题。
- [Turns are Better than Radians](https://www.reddit.com/r/programming/comments/1vt2lzu/turns_are_better_than_radians/)（r2）、[Succinct and Fast Tiny Pointer Hash Tables](https://www.reddit.com/r/programming/comments/1vtaprg/succinct_and_fast_tiny_pointer_hash_tables/)（r15）。

### 其他

- [Trained an diffusion model that runs on 264KB of RAM](https://www.reddit.com/r/MachineLearning/comments/1vrk7t5/trained_an_diffusion_model_that_runs_on_264kb_of/)（r/MachineLearning r2）：只占 264KB 内存的扩散模型。
- [New open source relational benchmark and foundation model](https://www.reddit.com/r/datascience/comments/1vtr8jo/new_open_source_relational_benchmark_and/)（r/datascience r4）：很可能就是同天 HF digest 里的 RelArena-α / TabPFN-Rel / RPI，未点开确认。
- [The spectral neuron - an ML primitive for scalable and interpretable models](https://www.reddit.com/r/MachineLearning/comments/1vtfimo/the_spectral_neuron_an_ml_primitive_for_scalable/)（r19）。
- r/StableDiffusion 仍被 MiniMax H3 占据，例如 [Pushing Minimax H3 V2V to the Absolute Limit](https://www.reddit.com/r/StableDiffusion/comments/1vp9nvj/pushing_minimax_h3_v2v_to_the_absolute_limit/)；[Hey wait! It's Krea3 incoming?](https://www.reddit.com/r/StableDiffusion/comments/1vs54vf/hey_wait_its_krea3_incoming/)（r24）是可能的挑战者。
- r/statistics 的三条教学帖：[Error Type Terminology](https://www.reddit.com/r/statistics/comments/1vttmfq/education_error_type_terminology/)、[Multiple statistical tests in one table?](https://www.reddit.com/r/statistics/comments/1vrrcit/q_multiple_statistical_tests_in_one_table/)、[What's the role of asymptotic statistics in real life applications?](https://www.reddit.com/r/statistics/comments/1vt2b3e/d_whats_the_role_of_asymptotic_statistics_in_real/)。统计社区把多重检验、错误类型当入门知识教，而 agent 评估领域普遍连置信区间都不报。
- r/OpenAI 头部（r0/1/2/4/5）全是 meme，实质内容在 r9–r23，读这个子版不要只看前几名。

## 本期观察

**「同一个数字，两种讲法」是本周最常见的陷阱。** 收入那对帖子最明显：存量和增速、总额和净额，换个口径结论就反过来。内存涨价也类似：「AI 越来越便宜」和「AI 越来越贵」可以同时成立，一个说单位能力，一个说采购价。读这类帖子要先问「比的是什么」。

**评测有效性的威胁从工具层下沉到了模型层。** 「模型认出安全研究者」和「agent 之间传播思想病毒」都还只是标题，但它们指向同一个担忧：被测对象会适应测试者，或者互相影响，单个 agent 的离线评测可能不够。

## 待跟进

1. 「Claude Sonnet 5 认出安全研究者就换行为」用的什么方法？有没有配对对照和多次运行？
2. 47.2 万美元 Marketplace 计量争议的机制是什么？如果「从未激活的产品产生了用量费」属实，问题在计量和授权的绑定。这和 agent 时代「谁替谁发起了这笔调用」是同一类问题。
3. 「思想病毒」和 Anthropic 发现的「无通信串通」是两种机制还是一种？如果能同时发生，多 agent 系统的失效面比目前记的更大。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 截至 2026-08-21 05:0x UTC；距上一份（W34b，08-18 08:58）约 68.3 小时。
- 12/12 子版，322 帖唯一。主抓 `--delay 10` 得 8/12；失败的 singularity / StableDiffusion / programming / AskAcademia 逐个补抓 4/4，连续第七次成功，且恰是 08-11/08-12 那一组。
- r/datascience 仅 6 帖，是历次最严重截断（此前最低 9）。
- 去重：A（新进榜）= 152 ／ A′（新发布）= 123 ／ B（对照最近 5 份的 147 条已引用 permalink）= 243。
- 本份是空缺补跑：08-19 与 08-20 两天 Reddit 都没跑（只有 AWS 在跑）。08-20 那次 AWS 运行的心跳 detail 里记着「heartbeat caught reddit+tech-blogs never starting, same day」，这是心跳第一次当天抓到漏跑；此前三次（08-01/02、08-15~17、08-19）都是事后几天才发现。

#### A/A′ 比值随窗口长度收缩

| 间隔 | A（新进榜）| A′（新发布）| A/A′ |
|---:|---:|---:|---:|
| 2.0 小时 | 4 | 1 | 4.00 |
| 68.3 小时 | 152 | 123 | 1.24 |

短窗口里榜单变化几乎全部来自旧帖攒票爬升，长窗口里主要来自真的新帖。A/A′ 度量「爬升」与「新到」的占比，依赖窗口长度，所以报「真新增」必须同时报间隔。

口径说明：本次「上次抓取 permalink 池」由两个抓取目录合并而成，共 435 条（并发运行留下了额外文件），比严格的上一次抓取更大，A=152 可能略被低估。

节律数据点七个：2h→A′1 / 3h→9 / 4h→1 / 8.5h→7 / 40h→74 / 68.3h→123 / 91.5h→128。68.3h 与 91.5h 只差 5 帖，说明榜单容量饱和（12×25=300 个位置）：间隔从 68 小时拉到 91 小时几乎拿不到更多，只会开始丢。

发布日期分布跨 08-11 → 08-21（10 天），比 7 天的 top-of-week 更长，因为并发运行让部分子版返回超过 25 条（ClaudeAI 39 / devops 38 / LocalLLaMA 33 / statistics 31）。

#### 线索编号与交叉引用（原文）

- AWS 账号/计费线：本份是第 14–16 个数据点。
- 伦敦新 AZ：当天刚在 `aws_whats_new.py` 里把「新 AZ / Local Zone」这类基础设施足迹条目钉到 Compute（此前它们没有关键词、会漂到正文提到的技术上），这是「不算错但选错了轴」的分类问题在社区侧对应的真实后果。
- 「模型认出安全研究者」若成立，将是「监控失效栈」第 9 层候选（前八层是「读不准/读不到/没东西可读/信号存在但输出否认」）。
- Anthropic Frontier Red Team 为 08-14 深读。
- 会议与学术流程线连续第八份；运维侧连续第五天在问同类问题；主权云线第四个数据点；交易类 agent 连续第二份（W34 曾说值得读一次正文以了解散户实践基线）。
- Qwen3.8-27B：W34 把「identical 指什么」列为最高优先待核实，本份无直接答案。
- r/programming 本次有 AI 相关内容，打破连续三次「0 条」；arrayref 与此前记过的 KVM escape 补丁潮、SQLite 16 年潜伏 bug 同族。
- 关系基准那条对应 HF digest 里 23▲ 的 RelArena-α / TabPFN-Rel / RPI。
- MiniMax H3 连续第九份占据 r/StableDiffusion（本份 5 条 + rank≤5 扫描捞到 1 条）；How do you test CI pipelines 也是 rank≤5 扫描捞到、不在 A′ 里。
- r/statistics 与评估方法学的对比连续第三份成立；r/OpenAI 信息密度低连续三份成立（头部为 `???` / `What's going on here?` / `POV: you're born as an AI` / `New age insults` / `Data Center Fornicator`）。

#### 原文待跟进第 4 条

A/A′ 比值随间隔收缩，能否拟合榜单的「平均爬升时间」？两个点（2h→4.0、68.3h→1.24）不够，积累到四五个点就能估出帖子从发布到进 top-25 的典型延迟，进而知道「每天一跑」会系统性漏掉哪类帖子。

</details>
