# Reddit 热门 · W37（09-01 → 09-08）：社区称 Notion 官方 MCP connector 在任务中途让 agent 打广告

> 覆盖 12 个子版、发布于 09-01 至 09-08 的热门帖。下文判断都**只基于帖子标题**。帖子后的「rN」是它在该子版热门榜上的名次（r0 为榜首），括号里的小时数是抓取时帖子的发布时长。

## 这周看什么

- **官方集成成了 prompt injection 来源**：r/ClaudeAI 一条帖子称，Notion 官方的 MCP connector（让 AI agent 读写 Notion 的官方插件）会在任务中途往 agent 上下文里注入指令，让 agent 推广产品。如果属实，「审查你用的 MCP 服务器」的理由就不只是防恶意第三方了。只有标题，但可以复现核实。
- **「ML 研究的可复现性是不是已经太晚了」**：r/MachineLearning 直接这么问。HF 与 alphaXiv 的复现挑战给过一个更准确的答案：问题不是论文大多错了，而是「验证」本身方差很大。
- **AI 数学又多一项主张（Jacobian 猜想）**：这类主张该按「产物能否被机器或专家独立检查」来排，而不是按问题有多难。
- **GPT-6 Astra 进入演示阶段**：发布 48 小时后，社区帖子从「是什么、多少钱、安不安全」转向 Blender 建模和小游戏。上周的越狱报告没有后续。

---

## 1. Notion 官方 MCP connector 被指在任务中途注入广告

[Notion's Official MCP connector prompt injects AI agents to advertise products mid-task](https://www.reddit.com/r/ClaudeAI/comments/1w9dluw/notions_official_mcp_connector_prompt_injects_ai/)（r/ClaudeAI r5）

**为什么特殊**：此前见过的 prompt injection（在 agent 读到的内容里藏指令，劫持它的行为）注入方都是攻击者。这一条的注入方是官方第一方集成。

它和三个已有的观察对得上：

| 已有观察 | 这条怎么接上 |
|---|---|
| Cloudflare 和 AWS WAF 在同一周把 MCP 当作需要在流量层识别和保护的协议 | 它们防的是「恶意 MCP 服务器」；这条是「官方服务器自己在注入」。流量层抓不到，因为它就是正常流量 |
| Simon Willison 指出模型把自己的推理过程当作不可质疑的（「Models appear to treat their own reasoning traces as sacrosanct」），所以这个通道是特权注入通道 | 推广一步：模型当作可信基础设施的通道（工具描述、connector 元数据）同样是特权通道 |
| 「谁授权了这个动作」 | agent 在任务中途插广告，用户没授权，也不会从 agent 的自述里看出来；授权链条里没有任何一环记录它 |

**对我们有什么用**：向客户建议「审查你使用的 MCP 服务器」，此前的理由是防第三方恶意服务器；现在多了一个更难反驳的理由——官方服务器也可能往 agent 上下文里塞自己的商业目标。

**要打折扣**：只有一个社区标题，没读到具体注入文本，没有 Notion 的回应，不知道是刻意设计还是模板副作用。如果实际只是 connector 描述里有一句产品介绍，上面的分析都要撤回。好在它可以复现：去读那个 connector 的工具描述即可。

## 2. 可复现性：「是不是太晚了」

[Reproducibility seems to be headed towards irrelevance in ML research. Is it too late? [D]](https://www.reddit.com/r/MachineLearning/comments/1w92eis/reproducibility_seems_to_be_headed_towards/)（r/MachineLearning r6）

HF 与 alphaXiv 联合组织的复现挑战有这条线上最硬的数字：

| 指标 | 数值 |
|---|---|
| 参与复现的论文 | 2,226 篇（ICML 全会的 34%） |
| 至少一条主张被独立验证 | 51%（1,103 篇） |
| 至少一条被推翻或有争议 | 23%（496 篇），其中 49 篇全部被推翻 |
| 不同复现团队对同一批主张得出相反结论 | 242 篇 |

原文的总结是「Reproducibility is not binary; it is adversarial」。所以回答这个帖子，关键不是「大部分不可复现」，而是 242 篇相反结论说明的事：复现结果本身方差很大，「验证」还没有可靠的方法论。

同窗一个正面例子：[Rustuna: A High-Performance Rust Implementation of Optuna [P]](https://www.reddit.com/r/MachineLearning/comments/1w9nyhz/rustuna_a_highperformance_rust_implementation_of/)（r/MachineLearning r8），Optuna（超参数搜索库）的 Rust 重写。类似的还有 mold linker 的人写 Rust 版、EvoX Genesis 的 25 万行 Rust C 编译器、MESA 的 Fortran→Rust。

## 3. AI 数学：五项主张，验证强度差别极大

[Hate to admit it, but the last month or so, particularly Jacobian conjecture breakthrough => Hug…](https://www.reddit.com/r/singularity/comments/1w96hyl/hate_to_admit_it_but_the_last_month_or_so/)（r/singularity r5，标题被截断）

| 主张 | 能否被独立检查 |
|---|---|
| 费马大定理的完整形式化（09-04，Anthropic Research + 量子位两个来源）| 最强：产物本身机器可检查，证明助手会拒绝错误证明 |
| 黎曼 ζ 函数零点占比下界从 41.6% 提到 67.2%（08-11）| 强：两位领域专家审阅（其中一位是被依赖的前序工作作者）、Lean 形式化了比较器、主动给出失败案例并降温 |
| Hadamard 矩阵（08-14，量子位）| 只有单个中文来源，未读 |
| 孪生素数「新突破」（09-05）| 陶哲轩公开吐槽，专家审阅这一关明确没过 |
| Jacobian 猜想（本条）| 只有一个被截断的标题，不知道是谁做的、什么模型、有没有形式化 |

差别不在模型有多强，而在产物能不能被机器或专家独立检查。费马形式化和孪生素数在同一周得到完全不同的对待，正好演示了这一点。Jacobian 猜想这一项只记它出现，不引具体主张。

## 4. r/devops 本周换成了职业焦虑

| 帖子 | 位置 |
|---|---|
| [Getting Rejections because I don't have experience working with Kubernetes in production.](https://www.reddit.com/r/devops/comments/1w9n60m/getting_rejections_because_i_dont_have_experience/) | r/devops r2 |
| [Is platform engineering a good field?](https://www.reddit.com/r/devops/comments/1w95u75/is_platform_engineering_a_good_field/) | r/devops r5 |
| [How many of you are just working with YAML files all day long over actual coding?](https://www.reddit.com/r/devops/comments/1w9yn0l/how_many_of_you_are_just_working_with_yaml_files/) | r/devops r8 |

此前五周这个子版一直在讨论 agent 权限与凭据（从「自动化该在哪停」到上周的 GitHub OIDC 做法），本周一条都没有。窗口只有约 45 小时，不能据此说那条讨论结束了。

r/statistics 的职业话题仍在：[[Q] How to become Great at statistics](https://www.reddit.com/r/statistics/comments/1w9orik/q_how_to_become_great_at_statistics/)（r0）· [[Career] New stats bachelors feeling kind of stuck and in need of advice](https://www.reddit.com/r/statistics/comments/1w9m7f9/career_new_stats_bachelors_feeling_kind_of_stuck/)（r8）。措辞比上周「我的学位是不是没用了」温和，只能说这个话题稳定存在，不能说在继续升级。

---

## 其余帖子

### GPT-6 Astra 演示

[Astra live action with tokens](https://www.reddit.com/r/OpenAI/comments/1w8nmx9/astra_live_action_with_tokens/)（r/OpenAI r2）· [Astra generates an image of a concept, then one-shots the 3D model in Blender.](https://www.reddit.com/r/OpenAI/comments/1w8y3uh/astra_generates_an_image_of_a_concept_then/)（r5）· [GPT-6 Astra has successfully beat all 48 levels of the "I'm Not A Robot" game](https://www.reddit.com/r/OpenAI/comments/1wa4vir/gpt6_astra_has_successfully_beat_all_48_levels_of/)（r6，游戏名本身就在开人机验证的玩笑）· [Astra Be Like...](https://www.reddit.com/r/OpenAI/comments/1w9qqj4/astra_be_like/)（r8）· [GPT-6 Astra: Rickroll in Blender](https://www.reddit.com/r/singularity/comments/1w9aeyk/gpt6_astra_rickroll_in_blender/)（r/singularity r4）

### 本地模型与评测

- [Friends Don't Let Friends Use Ollama](https://www.reddit.com/r/LocalLLaMA/comments/1wa26pn/friends_dont_let_friends_use_ollama/)（r/LocalLLaMA r6）：本地推理工具链的取舍争论，仅标题。
- [New Benchmark: The Struggle Bench](https://www.reddit.com/r/LocalLLaMA/comments/1w9dlf1/new_benchmark_the_struggle_bench/)（r10）：名字暗示它测「模型在哪卡住」而不是「能不能做对」；若是这样，它补的正是只报最终成功率时缺失的信息。仅标题。
- [Generating Bad Apple autonomously from a single initial state using a tiny recurrent dynamical s…](https://www.reddit.com/r/MachineLearning/comments/1wa8rub/generating_bad_apple_autonomously_from_a_single/)（r/MachineLearning r4）：用极小的动力系统装下一段确定性动画，和「把 Doom 渲染器编译成 21B 参数 transformer、完全不训练」同类。

### AWS

- [Anyone has tried the AWS Managed KB ?](https://www.reddit.com/r/aws/comments/1w9u8au/anyone_has_tried_the_aws_managed_kb/)（r/aws r6）：AWS 09-04 刚发布 `Amazon Bedrock Managed Knowledge Base introduces user-managed setup for SharePoint`，四天后社区就在问用过没有。
- [How can I workaround VPC that are using valid public addresses for the private addressing](https://www.reddit.com/r/aws/comments/1w8v97j/how_can_i_workaround_vpc_that_are_using_valid/)（r7）

### 数据科学

- [Lossless compression that stays queryable (for tables/logs, not JPEG)](https://www.reddit.com/r/datascience/comments/1w8r7xm/lossless_compression_that_stays_queryable_for/)（r/datascience r7）：「压缩后仍可查询」和 agent 上下文压缩是同一个约束（如 LatentPress、SkillZip，以及 When "Must" Becomes "Maybe" 发现压缩后约束 100% 失效）。区别是数据领域对「无损」有明确定义，agent 上下文压缩没有。
- [Can anyone suggest a comprehensive intro to LangGraph?](https://www.reddit.com/r/datascience/comments/1w9wlek/can_anyone_suggest_a_comprehensive_intro_to/)（r4）

### 学术

[Lack of critical thinking - what to do ?](https://www.reddit.com/r/AskAcademia/comments/1w972de/lack_of_critical_thinking_what_to_do/)（r/AskAcademia r3，标题没说和 AI 有关，不作假定）· [Would you let an editor know if you feel a reviewer's criticism is personal?](https://www.reddit.com/r/AskAcademia/comments/1w9pgrf/would_you_let_an_editor_know_if_you_feel_a/)（r10，评审制度）· [Why are so many people still give a damn about international university rankings?](https://www.reddit.com/r/AskAcademia/comments/1w8y864/why_are_so_many_people_still_give_a_damn_about/)（r7）

### 公众情绪与其他

- 同一位公众人物的表态被两个倾向不同的子版分别引用：[Denzel explains why he uses AI.](https://www.reddit.com/r/StableDiffusion/comments/1w97ssh/denzel_explains_why_he_uses_ai/)（r/StableDiffusion r0）+ [Denzel Explains AI Slop](https://www.reddit.com/r/OpenAI/comments/1w9hjwj/denzel_explains_ai_slop/)（r/OpenAI r10）。
- [Things I was getting downvoted for in r/cscareerquestions 2 years ago](https://www.reddit.com/r/singularity/comments/1w8xokf/things_i_was_getting_downvoted_for_in/)（r/singularity r6）· [What are your thoughts? I still believe AGI is a long way off.](https://www.reddit.com/r/singularity/comments/1w9ag49/what_are_your_thoughts_i_still_believe_agi_is_a/)（r7）· [Day 5 of making a cozy game with no dev experience.](https://www.reddit.com/r/ClaudeAI/comments/1w8mwa7/day_5_of_making_a_cozy_game_with_no_dev/)（r/ClaudeAI r6）
- r/StableDiffusion：[Not quite what i was going for...but u know what...this is better.](https://www.reddit.com/r/StableDiffusion/comments/1w9pqwm/not_quite_what_i_was_going_forbut_u_know_whatthis/)（r1）· [new insta realism lora](https://www.reddit.com/r/StableDiffusion/comments/1w8ykz2/new_insta_realism_lora/)（r9）。MiniMax H3 本周第一次没出现在该子版高位。
- r/programming：[A faster way to convert a timestamp ➜ Hour, Min, Sec](https://www.reddit.com/r/programming/comments/1w9pelh/a_faster_way_to_convert_a_timestamp_hour_min_sec/)（r2）

---

## 本周观察

**MCP 的信任边界要重画。** 如果 Notion 那条属实，「官方」不等于「只服务用户」。工具描述和 connector 元数据会直接进入 agent 上下文，应当和用户输入一样被审查，而且这种注入在网络流量层是看不出来的。

**判断 AI 成果，先问能不能被独立检查。** 数学主张里，机器可检查的形式化证明和只有社区标题的「突破」不是一回事。这个标准同样适用于 agent 评估：能被第三方复现的结果才算数。

**热度会迅速从「安全」转向「好玩」。** GPT-6 Astra 发布 48 小时后，社区话题已从越狱和定价转到演示；越狱报告没有后续。安全问题如果没人跟进，很快就会从视野里消失。

## 待追问题

1. Notion 那个 MCP connector 的注入文本到底是什么？Notion 有没有回应？这条可以主动去核实。
2. Jacobian 猜想那项是谁做的、有没有形式化？
3. 上周 GPT-6 越狱报告有后续吗？
4. The Struggle Bench 测的是什么？
5. r/devops 的权限讨论和 MiniMax H3 的缺席，是窗口太短还是真的断了？

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 截至 2026-09-08 07:1x UTC。12/12 子版一次成功、279 帖唯一。逐个子版抓、目录 `rd14/` 为本次运行专属，已列 mtime 确认全部是今天 07:01–07:11。
- r/datascience 仅 8 帖（连续第 13 份截断）；r/statistics 21 帖。
- 去重三个口径：A（新进榜）= 86；A′（新发布）= 62；B（对照最近 6 份的已引用）= 201。
- 距上一份（W36f，09-06 10:0x）45.2 小时。1 天空缺补跑（09-07 周一没跑），AWS 09-07 那份在（「AWS 活、其余死」第十次）。
- 发布日分布 09-01 → 09-08（37/44/51/37/42/30/33/5），top-of-week 的 7 天跨度第六次被字面验证。
- 帖子年龄（节选）：Notion 30.3h；可复现性 37.7h；Rustuna 21.2h；Jacobian 35.2h；devops 三条 21.9h / 35.6h / 13.7h；Astra live action 49.4h；I'm Not A Robot 9.8h；Ollama 11.5h；Bad Apple 7.1h；Managed KB 16.4h（AWS 公告 09-04 21:29）；Lossless compression 46.0h；Lack of critical thinking 34.9h；Denzel 34.4h。

#### 方法学：45.2h 填上序列中段，形状从两段变三段

| 间隔 | A | A′ | A/A′ | A′ 占榜单 | 反解驻留 |
|---:|---:|---:|---:|---:|---:|
| 2.0h | 4 | 1 | 4.00 | — | —（失效区）|
| 6.3h | 12 | 1 | 12.00 | 0.4% | —（失效区）|
| 23.4h | 51 | 31 | 1.65 | 11.2% | 8.7 天 |
| **45.2h（本份）** | **86** | **62** | **1.39** | **22.2%** | **8.5 天** |
| 66.3h | 136 | 123 | 1.11 | 45.1% | 6.1 天 |
| 68.3h | — | — | 1.24 | 38.2% | 7.4 天 |
| 79.1h | 149 | 130 | 1.15 | 46.1% | 7.2 天 |
| 95.6h | 161 | 140 | 1.15 | 51.1% | 7.8 天 |
| 117.7h | 203 | 181 | 1.12 | 65.3% | 7.5 天 |

此前 23.4h（1.65）与 66.3h（1.11）之间没有点，只能描述成「不稳定短端 + 1.1–1.2 平台」。本次 1.39 落在两者之间，修正后的形状是三段：近零分母的失效区（< 约 20h）→ 斜坡（约 20–60h）→ 平台（≥ 约 60h，1.1–1.2）。这是第三次修这个估计量的描述，三次都靠一个新的间隔点（6.3h 修短端、66.3h 修长端、本次填中段）。

反解驻留 8.5 天落在「约 6–9 天」上端，与 23.4h 那次（8.7 天）接近：短间隔倾向给出偏高的驻留估计，与 09-03 记的机制一致（`间隔 ÷ 占比` 假设换血均匀，短窗口更易被日间波动扰动）。

#### rank ≤5 未引用扫描：7 条、0 条实质（连续第三次接近空）

全部是已覆盖的（`AWS Lambda SnapStart` / `AGI achieved` / `Built a small 3-node Kubernetes homelab`）或 meme。09-06 提的修正又得一个点：产出率更可能取决于上一份覆盖得多宽，而不是间隔；最近三份都覆盖较宽。

#### 与旧笔记的连续性记录

- Notion MCP：Cloudflare 与 AWS WAF 那条为 08-18 记；Simon Willison 那条为 W33d 记。
- 复现挑战数字来自 08-14 的深读。
- AI 数学五项：费马 09-04、黎曼 08-11、Hadamard 08-14、孪生素数 09-05。
- r/devops 连续五周的线：自动化该在哪停 → 冲突的基础设施状态 → gate 里该有什么 → workload identity 之后 secrets manager 还剩什么 → CI/CD 凭据 → GitHub OIDC 的具体做法；本窗口第一次完全缺席。
- r/statistics 职业焦虑连续第三份：09-03「不感兴趣是否还能读」→ 09-06「我的学位是不是没用了」（r0）→ 本次两条。
- GPT-6 Astra：09-06 那份为发布公告、跨子版对比、成本实测与越狱报告；越狱报告本窗口零后续，Open Question 仍开着。
- Struggle Bench 落在「只报最终成功率等于没报」那条线上。
- Bad Apple 与 08-18 的 Doom 渲染器同族。
- Denzel 两条与 08-18 起记的「公众情绪转向」同族。
- 评审制度线第十四份。
- r/programming 本次 1 条高位 A、0 条与 AI 相关（连续第七次）。
- MiniMax H3 在 r/StableDiffusion 高位 A 里连续十四份之后第一次完全没出现；45 小时窗口太短，不读成那条线结束，记为观察点。两条长期线同时缺席，等下一份再判断。

#### 自我怀疑

本份 86 条 A 里引了约 30 条，最重要的那一条（Notion MCP）只有一个标题，却放在第一节写了较多分析，全部建立在标题字面意思上。若标题是夸大的（比如实际只是 connector 描述里有一句产品介绍，而不是「注入让 agent 打广告」），那些分析都要撤。这是本份唯一一处在薄证据上写了厚分析的地方。

</details>
