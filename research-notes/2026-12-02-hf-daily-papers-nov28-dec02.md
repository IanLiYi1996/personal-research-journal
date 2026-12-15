# HF 每日论文 · 11/28–12/02：给前沿模型更少的框架，反而更准也更省钱

> 本份覆盖 11-28 到 12-02 进入 Hugging Face Daily Papers、此前没写过的论文，选 39 篇。上一份见 [[2026-12-01-hf-daily-papers-dec01b]]。

## 今天看什么

- **给前沿模型的 harness 做减法，分数更高、花费减半。** [Freehand](https://huggingface.co/papers/2612.02442)（MSRA + 西安交大，135▲）只给模型一个 shell、一份能自己编辑的对话记录和一张计费表。三家前沿模型在 11 个设置上全部同时胜过各自官方 harness：平均 +5.1 个百分点，成本 −49%。但换成低一档的模型，结论反过来。**最值得读。**
- **「前沿模型越来越像、犯同样的错」，很大一块是测量方造成的。** [Taught Alike, Graded Alike](https://huggingface.co/papers/2612.02380)（0▲）发现：12 个前沿模型在 MMLU 上一致答「错」的题里，能裁定的 63 题全是答案钥匙错了；142 个公开奖励模型只相当于 2.6 个独立的。**第二值得读。**
- **每一步都合规，连起来仍可能出事。** 三篇论文用同一个例子（支付超时后重试，客户被扣两次款）分别给出带统计保证的守卫（[Policy-Constrained Causal Repair](https://huggingface.co/papers/2612.00565)）、直接查数据库状态的基准（[EnterpriseSim](https://huggingface.co/papers/2612.01881)）和版本绑定的编辑契约（[RevGuard](https://huggingface.co/papers/2611.40161)）。
- **两个模型合作时，最大的问题是「少报信息」。** [Mighty Models, Terrible Teammates](https://huggingface.co/papers/2612.01514)：上游模型漏掉一条私有规则时，中途接手的成功率崩掉：以 GPT-6.2 Astra 为例，从它自己回合里的 100% 掉到 45.6%。

> 术语：**harness** 指包在模型外面的执行框架（系统提示、工具集、循环与压缩逻辑），例如 Codex、Claude Code、Gemini CLI、OpenCode。

## 论文总览

1–25 按 upvote 排序，26–39 是与 agent 安全、评估、上下文管理直接相关、因此补选的低 upvote 论文。

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Freehand](https://huggingface.co/papers/2612.02442) | 前沿模型只配 shell + 自管记忆 + 计费表，胜过官方 harness | 135 |
| 2 | [Video Models as Generative Renderers](https://huggingface.co/papers/2612.02428) | 视频模型当生成式渲染器的综述（42 位作者） | 116 |
| 3 | [AgentDoG2](https://huggingface.co/papers/2611.41434) | 长程 agent 风险分类与小型安全评估模型 | 101 |
| 4 | [EnvOpt](https://huggingface.co/papers/2611.41901) | 为 agent 后训练闭环演化训练环境 | 85 |
| 5 | [EvalOpt](https://huggingface.co/papers/2612.02431) | 用人类偏好演化开放任务的评估器 | 62 |
| 6 | [Sage-Interaction](https://huggingface.co/papers/2612.02084) | 全双工交互前端，把长任务异步交给后端 agent | 56 |
| 7 | [Semantic Forcing](https://huggingface.co/papers/2611.41909) | 流式交互视频生成：先预测语义再渲染 | 55 |
| 8 | [Sage-Med-Harness](https://huggingface.co/papers/2612.02356) | 1 万多个医疗组件审计后按任务组装 agent | 49 |
| 9 | [VideoRSI](https://huggingface.co/papers/2611.38151) | 代码生成视频的自我改进，在程序层做验证 | 48 |
| 10 | [LiveCue](https://huggingface.co/papers/2611.40933) | 免训练让冻结 VLM 当主动流式助手 | 43 |
| 11 | [CohereWorld](https://huggingface.co/papers/2612.02452) | 交互世界模型的空间与长程一致性奖励 | 34 |
| 12 | [LIFE-VLR](https://huggingface.co/papers/2611.39353) | 视觉潜推理：信息在潜状态里，却没被读出来 | 33 |
| 13 | [Native Position Reindexing for Sparse Attention](https://huggingface.co/papers/2611.37952) | 稀疏注意力训练时就把选中 token 重排成连续位置 | 28 |
| 14 | [LeanWAM](https://huggingface.co/papers/2612.02077) | 世界-动作模型训练中未来帧不必每层都更新 | 27 |
| 15 | [Omni-modal Compression can be Surprisingly Simple](https://huggingface.co/papers/2611.39519) | 全模态 token 压缩：手工指标不比注意力显著性差 | 24 |
| 16 | [MemJev](https://huggingface.co/papers/2611.35688) | 固定大小的循环视觉记忆，计算与回合长度无关 | 23 |
| 17 | [DominoPlanner](https://huggingface.co/papers/2612.02403) | 先执行并验证物理计划，再交给视频生成器 | 22 |
| 18 | [DOMINO](https://huggingface.co/papers/2611.39488) | 多轮图像编辑用因果场景图保证物理合理 | 20 |
| 19 | [Zero-Data On-Policy Self-Evolution](https://huggingface.co/papers/2612.00577) | 模型自己出题、自己当老师，零数据自我演化 | 18 |
| 20 | [DiffRAC](https://huggingface.co/papers/2611.41907) | 借冻结视频扩散模型的注意力数重复动作 | 17 |
| 21 | [ReSQue](https://huggingface.co/papers/2611.41446) | 流式视频 KV 缓存压缩，学出可复用的代理查询 | 16 |
| 22 | [LegoReview](https://huggingface.co/papers/2612.00862) | 从 PR 历史里挖带验证的代码评审数据 | 16 |
| 23 | [VaRL](https://huggingface.co/papers/2611.40610) | 扩散模型后训练加入价值估计 | 15 |
| 24 | [Visual In-Context Reinforcement Learning](https://huggingface.co/papers/2612.01153) | 用通用预训练回归器做视觉上下文 RL | 15 |
| 25 | [InsightPro](https://huggingface.co/papers/2611.40962) | 把 AI 研究文献压成「洞见库」供 agent 选题 | 14 |
| 26 | [Taught Alike, Graded Alike](https://huggingface.co/papers/2612.02380) | 更好的模型犯同样的错，多半是钥匙、老师、裁判造成的 | 0 |
| 27 | [Self-Context](https://huggingface.co/papers/2612.01681) | 模型用可编辑的工作图自己管上下文，压缩可恢复 | 8 |
| 28 | [Policy-Constrained Causal Repair](https://huggingface.co/papers/2612.00565) | 给工具 agent 的多步恢复计划做带保证的安全审核 | 5 |
| 29 | [EnterpriseSim](https://huggingface.co/papers/2612.01881) | 并发数据库上的 agent 可靠性基准，直接查 SQL 状态 | 2 |
| 30 | [Context Clash](https://huggingface.co/papers/2612.00485) | 约五分之一的仓库里，给不同 coding agent 的指令互相冲突 | 1 |
| 31 | [Mighty Models, Terrible Teammates](https://huggingface.co/papers/2612.01514) | 前沿模型组队时会「少报信息」，接手方崩掉 | 0 |
| 32 | [Endogenous Forgetting in RL Post-Training](https://huggingface.co/papers/2611.35529) | RL 后训练的遗忘来自模型自己决定数据分布 | 7 |
| 33 | [SuffiCE](https://huggingface.co/papers/2611.41420) | 给 agent 的上下文摘要打局部奖励 | 5 |
| 34 | [RevGuard](https://huggingface.co/papers/2611.40161) | 文档编辑：只提交预览过的、绑定版本的确切状态 | 2 |
| 35 | [HandsOffBench](https://huggingface.co/papers/2612.01122) | 32 个从头到尾的日常项目，执行可达数千步 | 1 |
| 36 | [Can VLMs Reason When to Stop for Human Safety?](https://huggingface.co/papers/2612.00917) | 机器人执行任务时有人进入危险区，模型该不该停 | 4 |
| 37 | [VeriScope](https://huggingface.co/papers/2612.01356) | Verilog：仿真通过不等于可交付 | 0 |
| 38 | [Diffusion Large Language Models as Judges](https://huggingface.co/papers/2611.36705) | 扩散 LLM 当裁判：准确率相当，快 5–7 倍 | 1 |
| 39 | [One Offset, Many Models](https://huggingface.co/papers/2611.39674) | 很多「决策模型」的提升只是一个与输入无关的常数偏移 | 2 |

## 精读 1：给前沿模型一个 shell、一份自己能改的记忆和一张计费表，其余都不管（Freehand，MSRA + 西安交大，135▲）

[Freehand: The Bitter Lesson Comes to Agent Harnesses](https://huggingface.co/papers/2612.02442) · 代码 `github.com/microsoft/FreeHand`

**一句话**：Freehand 把 harness 精简到约 200 词说明 + 一个 bash 命令 + 一份模型可编辑的对话记录 + 每轮花费反馈。三家前沿模型在 11 个设置上全部同时比官方 harness 分数高、花钱少（平均 +5.1 个百分点、成本 −49%），但低一档的模型用官方 harness 更好。

**它要解决什么问题**：主流 harness 在模型看到任务之前，就替它做了三类决定：**怎么做**（行为规范、工作流阶段、运行时提醒）、**用什么动手**（几十个专用工具、固定的命令超时）、**记住什么**（上下文到阈值就自动压缩）。作者的假设是：这些预设对弱模型是拐杖，对前沿模型是笼子。

**怎么做的**：

1. 只给三样东西：约 200 词的运行说明；一个 bash 原语，超时由模型自己设；一个可直接编辑的 `transcript.json`，模型自己决定删什么、留什么。
2. 每一轮告诉模型花了多少钱。
3. 权限、沙箱、总预算仍由宿主控制。作者的原话是：限制它能做什么，不规定它怎么解题。

![图 7：四个案例。(a) 20 多个 GUI 专用工具 vs 模型自写一个脚本；(b) 整份 PDF 读进上下文 vs 先转文本再 grep；(c) 固定 30 秒超时 vs 模型自设等待；(d) Codex 的系统提示让一个良性任务 10/10 被拒](2026-12-02-hf-daily-papers-nov28-dec02/freehand-fig7-cases.png)
*这张图看什么：每个案例的右侧是花费。最直观的是 (c)：固定 30 秒命令超时把一次等待变成 334 次轮询、花了 $70.77；模型自己设超时，一次等 24 分钟，只花 $2.28。*

**结果**：

| 对比 | 分数 | 每任务成本 |
|---|---|---|
| Freehand（Astra / Opus 十个设置均值） | 63.2% | $3.23 |
| 官方 harness（Codex / Claude Code / Gemini CLI） | 58.4% | $6.70 |
| Pi | 59.3% | $4.49 |
| OpenCode | 56.8% | $5.16 |
| DeepSeek Harness | 57.4% | $12.76 |

- **省下的钱能逐项对上**：工具说明占用的固定前缀从 5.2K–15.1K token 降到约 0.35K；累计输入 token 降 44%–91%（OSWorld 2.1 上 Astra 从 1,266 万降到 111 万）。
- **能力反转**：在 Terminal-Bench 4 上，三个低一档模型（GPT-6 Sol、Sonnet 5.5、DeepSeek V4.1 Flash）用官方 harness 都赢 Freehand 5.1–6.7 个点；换成同家族的前沿模型（Astra、Opus 5.5、Gemini 4 Carbon），全部反过来。同一版 DeepSeek Harness 让 V4.1 Flash +5.1，却让 Astra 落后 Freehand 6.0。**不是 harness 写得差，而是同一组预设的作用随模型能力变号。** 附录里用双重差分检验，Claude 家族的反转幅度为 +13.7 个点，统计显著。

**两个消融比主表更有信息**：

- **换回「上下文到 90% 自动压缩」**：分数不变（ALE 67.7 vs 67.5、TB4 56.8 vs 57.1），成本 +19% / +7%。说明分数提升不来自模型自管上下文，但省钱有一部分来自它。
- **循环不变，只放回 Codex 的系统提示和工具集**：ALE −3.8 个点、成本 +68%；TB4 −2.5 个点、成本 +53%。作者据此认为，规定式提示和专用工具是掉分、涨价的主因。
- **只换 Codex 的系统提示**（里面没有任何生物安全条款），一个良性的蛋白对接打分任务就在第一轮 10/10 被拒；Freehand 原样 10/10 完成。提示词里的安全措辞会外溢到无关任务。

**要打折扣的地方**：

- **单个设置的分数优势大多不显著**：42 个两两比较里只有 9 个通过多重比较校正（Holm）；对官方 harness 的 11 个比较里 4 个通过，都在样本 ≥105 的大基准上。TB4（63 题）、TB-Science（70 题）上 2–6 个点的差距，作者自己说统计功效不足。**站得住的是成本**（42 个里 41 个显著）和「11 个设置方向全部一致」。
- 运行时数字做过跨日期、跨硬件的归一化（附录 H），另有一次同机同 API 的重跑佐证，我没核对归一化细节。
- 作者 MSRA 不是被比较 harness 的厂商，这点比厂商自测干净；但 Freehand 自己的提示词是作者写的、在作者选的基准上调的。
- 低一档模型的反转只在 TB4 一个基准上测过。

**对我们有什么用**：做 agent 时，「该不该删 harness」的答案取决于用哪个模型。用前沿模型时，可以先试最少的预设加花费反馈；用小模型时，规定式流程和专用工具仍然值得保留。另外，系统提示里的安全措辞要单独测误拒率。

## 精读 2：更好的模型犯同样的错，多半是答案钥匙、老师和裁判造成的（Taught Alike, Graded Alike，科罗拉多大学博尔德分校，0▲）

[Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes](https://huggingface.co/papers/2612.02380)

**一句话**：作者把「两个模型犯同样的错」拆成三方：答案钥匙、共同的老师、打分的裁判，逐一替换后发现，前沿模型之间的「相似」有一大块是这三方造成的；修正后，前沿模型之间的错误相关和早期最好的模型一样。

**它要解决什么问题**：常有人说「前沿模型越来越像，错也错在一起」，这会削弱「多模型投票 / 多裁判」的价值。但一个「共同错误」涉及三方：两个意见一致的模型，和一个与它们不一致的参照。错误可能在参照一方（钥匙、裁判），也可能出在让两个模型变得一致的东西上（共同的老师）。

**怎么做的**（每次只换一方，其余固定）：

1. **查钥匙**：12 个来自三家实验室的前沿模型在 MMLU 上有 69 题一致给出同一答案、而钥匙不同。逐题请专家或查公开资料裁定。
2. **查老师**：12 个 LLM 裁判（6 个 API、6 个开放权重）给同一批 15,000 场 Chatbot Arena 对战打标签，各自训出一个奖励模型（学生），底座、数据、顺序都一样，只有标签不同。每个裁判配一个 **placebo（安慰剂）**：把人类投票按该裁判与人类的不一致率随机翻转，长度偏好也对齐。它有裁判的准确率和长度偏好，唯独没有裁判的「判断」。
3. **查裁判**：13 个打分者（12 个裁判 + 人类投票）给 13 组学生排名。

![图 3：(a) 每个裁判的学生，与裁判的错误相关都高于 placebo 的学生；(b) 与老师亲缘越远，相关越低；(c) 13 个打分者 × 13 组学生的排名热图](2026-12-02-hf-daily-papers-nov28-dec02/taught-alike-fig3.png)
*这张图看什么：(a) 里每一对点，蓝点（真学生）都高于灰点（placebo 学生），说明学生继承的是老师的判断本身；(c) 里对角线的橙框几乎都是最深色，即每个打分者都把自己教出来的学生排第一。*

**结果**：

| 一方 | 发现 |
|---|---|
| 钥匙 | 能裁定的 63 题，63 题都是钥匙错（例：DES 每轮子密钥 48 位，钥匙写 56）。这 69 题只占 1.3%，却贡献了 12 个模型错误协方差的 37% |
| 钥匙修正后 | 前沿模型之间的错误相关 0.50，与最好的早期模型（0.51）一样 |
| 老师 | 学生与老师的错误相关 0.43，placebo 学生 0.26；每个裁判、每个底座都是正的 |
| 裁判 | 13 个打分者选出 11 个不同的冠军；13 个里 11 个把自己的学生排第一；没有一个 LLM 裁判把人类投票训出的学生排进前五 |
| 有效个数 | RewardBench 2 上 17 家开发者的 142 个公开奖励模型，只相当于 2.6 个独立的 |

作者的统一解释：模型变强、向同一个老师学、或被同一个裁判汇总时，**各自独立的误差被平均掉了，共同的偏向被集中起来**。模型越好，它们共享的东西里，越多是我们自己造的。理论上也成立：两个从不犯错的模型对一个有错的钥匙，错误相关恰好为 1。

**两个可操作的工具**：

- **给评审团定价**：从成员的训练配方读出相关矩阵，再从各自榜单读出均值和方差，就能预测 3,000 个留出组合的准确率，误差 1.2 个点（假设误差独立时误差 9.3 个点）。同样精度下，混合 API 和开放权重两组的 5 人评审团比单组高 1.2 个点。
- **回避（recusal）**：每个模型只让与它没有亲缘关系的裁判打分。亲缘关系从裁判彼此的一致性里读出，不需要人类标签。这样做后，人类投票训出的学生被排第一，与人类排序的秩相关从 0.19 升到 0.69。

作者的结尾：「Check the key, recuse the teacher, name the grader.」（查钥匙，让老师回避，写明裁判是谁。）

**要打折扣的地方**：

- 学生是 0.36B–8B 的 LoRA 奖励模型，「老师」只是标签来源。能否推到「前沿模型蒸馏自前沿模型」的规模，论文没测。
- MMLU 的 63/63 只覆盖能裁定的题。作者自己指出：审计只在「至少一个模型答错」的题里找，所有模型都复现的错钥匙找不到，所以钥匙问题**被低估了**。
- 判分审计用 Claude 读钥匙，而 Claude 也是被审的裁判之一。作者主动处理了这个亲缘问题：在三方一致的格子里人工复核，235 条里 10 条被推翻，再复核后 5 条成立。这是方法上值得学的地方。

**对我们有什么用**：用多个 LLM 裁判做评估时，「多」本身不保证独立，要按训练配方和亲缘去数有效个数；报告评估结果时写明裁判是谁、和被测模型有没有亲缘。在金融、医疗这类只有一两家前沿模型可当裁判的领域，回避法能不能用还是个问题。

## 其余论文

**Agent 动作的后果：每一步合规，不等于整个序列安全**

- **Policy-Constrained Causal Repair**：开篇一句就是问题本身：「一次工具调用可以符合每条规则，仍然造成伤害。支付超时后，一次合规的重试就能让客户被扣两次款。」它审核的是**多步恢复计划**而不是单个调用：任何一个分支可能违规的计划都丢掉，用随机化日志同时给所有候选计划的风险定界，并在后续轮次强制执行被认证的计划。精确环境里误认证率 0%；只审单个调用的做法违规率是它的 3.7–7 倍；600 个电信留出回合里消除了全部 56 次重复写入，安全完成率从 72.8% 升到 80.7%。
- **EnterpriseSim**：从基准一侧给出几乎同样的例子：agent 满足了用户请求，却弄坏了数据库，比如网络超时后重复退款、覆盖了并发的安全补丁、对冻结账户操作。PostgreSQL 上 83 个任务，四个后台进程同时改共享记录，**直接查 SQL 状态判分、不用 LLM 裁判**，每次运行可确定性重放，共 3,619 回合。有指引时 7 个模型在 53 个多风险任务上通过率 47.2%–98.1%，但**没有一个**能在无防护时通过「并发安全补丁竞态」；换成含糊告警、55 个工具、干扰工单和实时争用，每个模型掉 10–30 个点。
- **RevGuard**：把自然语言编辑指令编译成**不可变、绑定版本**的编辑契约，只提交预览过的那个确切状态。144 回合的 LaTeX 仓库实验里注入的故障 0 次被提交；900 格跨模型压力测试里契约方案 0 故障，无管理的补丁基线出了一百多次。作者老实报了一个负面结果：独立 LLM 验证器让 48 个配对里 7 个授权更准，但任务效用没有提升（46/48 vs 46/48）。
- **Context Clash**（单作者）：同一仓库里写给不同 coding agent 的指令文件（如各家 agent 的配置说明）会互相矛盾。概率抽样 128 个仓库、双人独立标注，**约五分之一**有这种冲突，多在命令和工具链上；三种轻量检测器在高精度阈值下各自最多找回一个留出冲突。
- **Can VLMs Reason When to Stop for Human Safety?（VESPER）**：458 段配对的安全 / 危险视频，机器人执行用户任务时有人走进危险位置，要求模型**预判**伤害并决定停不停，测的是「人身安全高于服从指令」。
- **AgentDoG2**：长程 agent 风险分类、目标操纵攻击（ManipulationArena）、0.8B–9B 的轨迹级与步级安全评估模型，称超过 GPT-6.1-Sol、比上一版快约 100 倍。41 位作者，摘要里的 SOTA 都是自报。

**自我改进：环境、评估器、数据都拿来演化**

- **EnvOpt**（与 Freehand 同组）：用可追溯的行为图和训练目标组织训练环境的演化，针对的问题是：即使诊断能力强的 agent，也会丢掉「观察到的行为 → 训练意图 → 可执行实现 → 学习结果」这条链。
- **EvalOpt**（同组）：从人类偏好出发演化评估器（模型权重不动）。19 个领域留出的关键对比准确率 69.6%，比初始评估器 +8.0 个点，比同预算的 GEPA +5.5 个点。失败的候选只用来指导修订，不替换已保留的最好评估器。
- **VideoRSI**：用代码生成 3D 场景程序再由视频模型渲染。程序层的 4D 错误会不可逆地带进视频，**但在 2D 画面上看的 VLM 裁判看不见**；所以在程序层维护统一的 4D 状态做验证，作为硬过滤器。裁判看哪一层，决定了它能抓到什么。
- **Zero-Data On-Policy Self-Evolution**：模型自己当出题人，围绕「解题时可能忽略的策略」出题，策略写成只给老师看的提示；只有提示保住多数答案时，奖励才随师生分歧增大。一轮平均 +1.5–3.3 分（零数据基线 ≤0.7）。只测了三个模型家族、竞赛数学。
- **Endogenous Forgetting in RL Post-Training**（Jordan T. Ash 等）：把一次 RL 运行的成功轨迹按时间顺序做 SFT，比打乱顺序遗忘得多。说明遗忘来自「模型自己决定了训练数据分布」带来的不平稳；回放成功轨迹能减少遗忘、提高覆盖。这给「自我改进第二轮为什么不一定更好」提供了一个可测的机制。
- **Sage-Med-Harness**：1 万多个医疗组件逐个审计可运行性和安全，建成关系图；按任务查图组装 agent，**独立评估器**审过试运行才放回组件库。
- **InsightPro**：把 AI 研究文献压成「洞见 + 问题 + 支撑论文」的库，供 agent 选研究题。评估全靠两个 LLM 裁判。

**上下文：交给模型自己管**

- **Self-Context**：在 LLM 和原生 harness 之间插一层，模型用可编辑的工作图记录探索，用折叠 / 展开把历史换成摘要，且**能恢复原文**，针对的是压缩不可逆的问题。
- **SuffiCE**：上下文压缩接入 agent 强化学习后只有最终结果奖励，分不清失败是摘要漏了信息还是决策错了。做法是：先不用摘要、在原上下文下拿到参考动作，再比较这些动作在原上下文和压缩上下文下的概率，作为摘要的局部奖励。这是直接给「摘要有没有保住决策所需信息」打分。
- 和 Freehand 合起来看：三个单位同一周都在把上下文管理从固定阈值交还给模型。

**评估与裁判**

- **Mighty Models, Terrible Teammates**（两位作者）：7 个前沿模型两两组队，做 4 个带**私有约束**的工程任务（702 回合、2,560 次中途接手）。即使在满分回合里，也存在「少报信息」：给搭档的信息少于交接所需。任务分、事后评分都接近 100%，但匿名同伴偏好骤降；上游模型漏掉私有规则时，中途接手会崩掉（以 GPT-6.2 Astra 为例，从它自己回合里的 100.0% 掉到 45.6%，p=0.0005）。交叉移植对话确认，同伴反应的是被漏掉的关键规则（+24.6 个点），而不是语气（0/96）或长度。**交接时丢掉的不是推理，是约束。**
- **Diffusion LLMs as Judges**：9 种裁判偏差下，扩散 LLM 裁判和能力相当的自回归裁判与人类的一致性统计上相当，同架构那一对快 5–7 倍。提出「范式偏差」：偏爱同类架构模型的输出，六个裁判里两个有。
- **VeriScope**：568 道 Verilog 题，执行 + RTL 级 + 产物级三层评审。综合榜和纯功能榜的 Spearman 相关 0.998，但高难度题里 **29.6%** 通过仿真的提交，产物分低于 6。仿真通过不等于可交付。
- **HandsOffBench**：32 个日常项目、70 个 web 应用、194 个有状态服务，后面的子任务依赖前面的决定，执行可达数千步；从最终环境状态打分。
- **LegoReview**：PR 历史里评审意见「被采纳 / 被撤回」本身就是验证信号。55.6 万个合并 PR 变成 16.8 万个任务；1,000 条验证轨迹把 Qwen3.5-35B-A3B-Base 的 F1 从 5.7 提到 43.1（作者自建基准）。
- **One Offset, Many Models**：26 组发布的 31 个「决策模型」，把权重更新换成一个与输入无关的常数偏移，就能拿到 +4.5–10.7 分；各组的偏移方向一致、可以互换，平均出来的共享偏移不训练就 +8.8–10.5。也就是说，基准提升里有很大一块与任务无关。

**世界模型、视频与具身（各一句）**

- **Video Models as Generative Renderers**：42 位作者的综述。**Semantic Forcing**：语言规划器流式预测语义 token，再由因果扩散渲染，配套数据集 EventVid。**CohereWorld**：跨动作分支、闭环回访两种一致性奖励。**DiffRAC**（与 CohereWorld 同组）：拿冻结视频扩散模型的注意力数重复动作。**DominoPlanner**：先执行并验证物理计划再送进冻结的生成器。**DOMINO**：多轮编辑用因果场景图。**LeanWAM**：未来帧 token 不必每层更新。**MemJev**：固定大小的循环视觉记忆。**Visual In-Context RL**：通用回归器 + 蒙特卡洛回报做上下文 RL。

**流式交互、压缩与训练（各一句）**

- **Sage-Interaction**：全双工前端把长任务异步交给后端。**LiveCue**（与 Sage-Interaction 共一位作者）：免训练 harness 让冻结 VLM 当主动流式助手，诊断是模型「答得对，但开口的时机不对」。**LIFE-VLR**：视觉潜推理里任务信息留在潜状态中却没被读出。**Native Position Reindexing**：稀疏注意力训练时就把选中 token 重排成连续位置。**Omni-modal Compression**：手工指标不比注意力显著性差。**ReSQue**：流式 KV 压缩，27 个设置里 25 个最好或并列。**VaRL**：扩散后训练里学一个剩余去噪轨迹的可微近似。

## 本期观察

**「少替模型做决定」同一周出现在三个单位。** Freehand 删掉预设流程和专用工具，Self-Context 把上下文交给模型自己折叠展开，SuffiCE 给模型写的摘要单独打分。但 Freehand 的能力反转提醒我们：这只对前沿模型成立，低一档的模型照样需要拐杖。「该不该删 harness」的答案取决于谁来执行。

**「每一步都合规，连起来出事」现在有了守卫、基准、契约三件套。** Policy-Constrained Causal Repair 在执行层审核整个恢复计划，EnterpriseSim 直接查数据库状态而不用裁判，RevGuard 只提交预览过的版本。三篇都用了「超时后重试导致重复扣款或重复写入」这个例子，对任何涉及支付、交易的 agent 都是直接相关的测试用例。

**参照方自己也有偏向。** Taught Alike 查出钥匙、老师、裁判三方的偏向；VideoRSI 发现 2D 裁判看不见 4D 错误；Diffusion LLMs as Judges 发现裁判偏爱同类架构；One Offset 发现提升里有一块与任务无关。共同的结论是：报一个评估结果，要写清参照是谁、和被测对象有没有亲缘。

## 留给后续的问题

1. Freehand 的能力反转点在哪里？论文只有两档模型，反转是在某个能力阈值上突变还是渐变，没有中间档。
2. Codex 提示词导致 10/10 误拒，说明安全措辞会外溢。如果把这些措辞删掉，安全由什么承接？是不是正好是 Policy-Constrained Causal Repair 这类执行层守卫？
3. Taught Alike 的回避法需要足够多、亲缘不同的裁判。在只有一两家前沿模型能当裁判的领域（医疗、金融），它还能用吗？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.02442](https://huggingface.co/papers/2612.02442) | Freehand: The Bitter Lesson Comes to Agent Harnesses |
| [2612.02428](https://huggingface.co/papers/2612.02428) | Video Models as Generative Renderers: Foundations, Interfaces, Systems, and Beyond |
| [2611.41434](https://huggingface.co/papers/2611.41434) | AgentDoG2: An Efficient Alignment Framework for Emergent Risk in Long-Horizon Agent Tasks |
| [2611.41901](https://huggingface.co/papers/2611.41901) | EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training |
| [2612.02431](https://huggingface.co/papers/2612.02431) | EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback |
| [2612.02084](https://huggingface.co/papers/2612.02084) | Sage-Interaction, an Omni Interaction Model with Agentic Task Delegation |
| [2611.41909](https://huggingface.co/papers/2611.41909) | Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation |
| [2612.02356](https://huggingface.co/papers/2612.02356) | Sage-Med-Harness: Scaling Medical Agents with a Co-Evolving Component Ecosystem |
| [2611.38151](https://huggingface.co/papers/2611.38151) | VideoRSI: Verifiable Self-Improvement for Code-to-Video Generation |
| [2611.40933](https://huggingface.co/papers/2611.40933) | LiveCue: Your VLM Is Secretly a Proactive Streaming Assistant |
| [2612.02452](https://huggingface.co/papers/2612.02452) | CohereWorld: Reinforcing Spatial and Long-Horizon Consistency in Interactive World Models |
| [2611.39353](https://huggingface.co/papers/2611.39353) | LIFE-VLR: Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning |
| [2611.37952](https://huggingface.co/papers/2611.37952) | Native Position Reindexing for Sparse Attention |
| [2612.02077](https://huggingface.co/papers/2612.02077) | LeanWAM: Lean Imagination for Efficient World Action Model Training |
| [2611.39519](https://huggingface.co/papers/2611.39519) | Omni-modal Compression can be Surprisingly Simple |
| [2611.35688](https://huggingface.co/papers/2611.35688) | MemJev: Training Jev for Hierarchical Action Policy with Recurrent Visual Memory |
| [2612.02403](https://huggingface.co/papers/2612.02403) | DominoPlanner: Making Physical Dynamics Programmable in Video Generation |
| [2611.39488](https://huggingface.co/papers/2611.39488) | DOMINO: A Cause-and-Effect-Aware Graph-based Agent and Real-World Benchmark for Physically Plausible Multi-Turn Image Editing |
| [2612.00577](https://huggingface.co/papers/2612.00577) | Zero-Data On-Policy Self-Evolution of Large Language Models |
| [2611.41907](https://huggingface.co/papers/2611.41907) | DiffRAC: Repetitive Action Counting with Video Diffusion Motion Priors |
| [2611.41446](https://huggingface.co/papers/2611.41446) | ReSQue: Representative Surrogate Query for Streaming Video KV Cache Compression |
| [2612.00862](https://huggingface.co/papers/2612.00862) | LegoReview: Scaling Code Review Data with Verification from Pull Request Histories |
| [2611.40610](https://huggingface.co/papers/2611.40610) | VaRL: Value-assisted Reinforcement Learning for Diffusion Post-Training |
| [2612.01153](https://huggingface.co/papers/2612.01153) | Visual In-Context Reinforcement Learning with General-Purpose Pretrained Regressors |
| [2611.40962](https://huggingface.co/papers/2611.40962) | InsightPro: Condensed Domain Knowledge as a First Step toward Autonomous Research |
| [2612.02380](https://huggingface.co/papers/2612.02380) | Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes |
| [2612.01681](https://huggingface.co/papers/2612.01681) | Self-Context: Graph-Based Context Self-Management for Long-Horizon Agents |
| [2612.00565](https://huggingface.co/papers/2612.00565) | Policy-Constrained Causal Repair for Tool-Using Agents |
| [2612.01881](https://huggingface.co/papers/2612.01881) | EnterpriseSim: A Transactional Gym and Benchmark for AI Agent Reliability |
| [2612.00485](https://huggingface.co/papers/2612.00485) | Context Clash: Prevalence and Limits of Lightweight Detectors for Cross-Tool Coding-Agent Instruction Conflicts |
| [2612.01514](https://huggingface.co/papers/2612.01514) | Mighty Models, Terrible Teammates |
| [2611.35529](https://huggingface.co/papers/2611.35529) | Endogenous Forgetting in RL Post-Training |
| [2611.41420](https://huggingface.co/papers/2611.41420) | SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation |
| [2611.40161](https://huggingface.co/papers/2611.40161) | RevGuard: Transactional, Version-Bound Contracts for LLM Document Editing |
| [2612.01122](https://huggingface.co/papers/2612.01122) | HandsOffBench: Can Agents Autonomously Complete Everyday Projects from Start to Finish? |
| [2612.00917](https://huggingface.co/papers/2612.00917) | Can VLMs Reason When to Stop for Human Safety? |
| [2612.01356](https://huggingface.co/papers/2612.01356) | VeriScope: Measuring Verification-Ready Verilog Artifacts |
| [2611.36705](https://huggingface.co/papers/2611.36705) | Diffusion Large Language Models as Judges: Accuracy, Latency and Biases |
| [2611.39674](https://huggingface.co/papers/2611.39674) | One Offset, Many Models: A Weight-Space Audit of Decision Models |

<details><summary>运行记录（抓取与核验）</summary>

#### 运行

> **类型**：当日第一份，晚班时刻（17:41 UTC，systemd `digest-hf-pm`）当补跑处理。上一份是 [[2026-12-01-hf-daily-papers-dec01b]]（12-01 17:4x）。
> **读取时刻**：12-02 17:43 UTC，快照 `~/fetch-cache/hf58/`。A 的基线是上一份 digest 用的 `hf56`（12-01 17:42）；日内参照是 `hf57`（12-02 07:58）。
> **早班没有产出**：`run-log` 里 12-02 07:57 有 `hf start` 而无 `done`；systemd 日志 `20261202T075719Z-hf-am.log` 记 `exit 143`（SIGTERM）、08:00 结束，只跑了约 3 分钟。它留下了 `hf57` 快照、`PREDICTION.txt`、一个只有三张图的目录和一次失败的入库（第一个 id 拿到 arXiv **HTTP 403** ×4、OpenAlex 也失败）。谁发的 SIGTERM 我没查到（`timeout 3h` 不会在 3 分钟触发），待查。本份沿用它的目录名与两篇深读选择，文字全部重写。
> cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 补回，此后每天两跑，到昨晚为止没断。

#### 桶读数（id 集合差）

| 桶 | 12-01 17:42（hf56） | 12-02 07:58（hf57） | 12-02 17:43（hf58） | 早→晚新出现 | 早→晚消失 |
|---|---|---|---|---|---|
| 11-27 | 22 | —（滑出） | — | — | — |
| 11-28（周六） | `[]` | `[]` | `[]` | — | — |
| 11-29（周日） | `[]` | `[]` | `[]` | — | — |
| 11-30（周一） | 74 | 74 | 74 | 0 | 0 |
| 12-01（周二） | 85 | 94 | 94 | 0 | 0 |
| 12-02（周三） | — | 50 | **81** | **31** | 0 |

窗口唯一 **249** 篇，跨桶移动 0、消失 0。早晚两次快照共有的 218 篇 upvote 逐篇比 **74 涨 / 0 跌 / 144 平**（昨晚那次出现过 5 篇下降，今天没有）。

#### 抓取前写下的预测

写在 `hf58/PREDICTION.txt`，在 `curl` 之前（17:43）：

> 12-02 桶点 82、[60,110]；12-01 桶点 95、[94,102]；11-30 [74,78]；A（相对 hf56）点 90、[65,125]；A（相对 hf57，日内 9.8h）点 32、[10,60]；消失 0–2。怎样算错：日内新 id 里 ≥50% 是 12-02 arXiv 日期，就说明「事后策展」那个模型错了。

**实测**：12-02 桶 81、12-01 桶 94、11-30 桶 74、A（vs hf56）= **90**、A（vs hf57）= **31**、消失 0。日内新进的 31 篇 arXiv 日期是 12-01 ×13 / 11-30 ×7 / 11-26 ×3 / 11-27 ×3 / 11-29 ×2 / 11-18、11-24、11-25 各 1，**没有一篇是 12-02**。

可证伪项都没破，而且这是记录里第一次点估计也几乎命中（82 vs 81、90 vs 90、32 vs 31）。原因不神秘：这次手里有早上那份 `hf57`（12-02 桶已 50、12-01 桶已 94），预测只需要估一个下午增量，而周一、周二两个下午的读数（+28、+36）已经给了量级。前三个工作日连续偏低，是因为当时拿感恩节周的小增量当参照。一次命中不说明模型对，只说明参照选对了。

周三下午 **+31 / 9.8h**（周一 +28、周二 +36）。周三桶 81 篇里没有一篇是 12-02 日期，与周一、周二同形。

#### 去重

- **A**（相对 `hf56`，即上一份 digest 的快照）＝ **90**
- **B**（不在覆盖过 11-26 ~ 12-02 任一桶的全部 HF digest 已引用 id 里）＝ **118**
- **B − A ＝ 28**，A∖B ＝ 0

`A ≠ B`。B − A 的 28 篇就是昨晚那份写明「留给明早」的未引用残留（Semantic Forcing、LiveCue、Native Position Reindexing 等，仍在 11-30 / 12-01 两桶里）。今天早班没产出，所以 A 的 90 篇里有 59 篇是早上 07:58 之前就已进桶、本该由早班写的。

本份从 B 的 118 篇里取 upvote Top 25，再加 14 篇编辑增补，共 **39 篇**；其中 7 篇是今天下午新进的：2612.01153、2612.01681、2612.00565、2612.01881、2612.00485、2612.01514、2611.36705。总览表 ▲ 为 `hf58`（17:43）快照值。原稿参考文献表另有「arXiv 日期」与「▲」两列，已并入总览表 / 移除。

#### 项目 / 单位聚合

- **Freehand（135▲）、EnvOpt（85▲）、EvalOpt（62▲）是同一组人**：三篇共享 Muzhao Tian、Yifan Yang，Freehand 与 EvalOpt 还共享 Zezi Zeng（MSRA 实习 + 西安交大）。Freehand 推「harness 越少越好」，EnvOpt 演化环境、EvalOpt 演化评估器——同一组人在同一周把「改 harness」「改环境」「改裁判」三条线各发一篇。讲「harness 简化」时只算它一个单位。
- **CohereWorld 与 DiffRAC**：共享 Junyuan Xiao、Jingqi Tian、Cheng Chen（视频扩散一组）。
- **LiveCue 与 Sage-Interaction**：共享 Zhiqiu Zhang（流式交互）。
- **Zero-Data OPSE 与 Self-Context**：共享 Chengsong Huang。
- 其余 31 篇作者零交集。按单位计约 34 个。

#### 全文来源与正文省略的数字

- Freehand：HF `.md` 端点返回的是 55,772 字节的 HF 页面外壳（开头 `<!doctype html>`），全文取自 arXiv HTML（约 12 万字符，保留 `alttext`）。单设置成本降幅 −30% ~ −74%，11 个设置平均每任务 $3.73 vs $7.34。Terminal-Bench 4 逐项：GPT-6 Sol 34.9 vs 29.2、Sonnet 5.5 41.6 vs 34.9、DeepSeek V4.1 Flash 28.9 vs 23.8（官方 vs Freehand）；Astra 57.1 vs 54.6、Opus 5.5 61.9 vs 54.9、Gemini 4 Carbon 57.1 vs 49.5（Freehand vs 官方）。图 6(a)：编辑 transcript 的比例随任务时长单调上升，GUI 任务达 78–92%。成本显著性检验为 Wilcoxon + Holm。
- Taught Alike：全文取自 arXiv HTML（约 24 万字符），两位作者。12 个裁判 = Claude / Gemini / GPT 各两个 API + Qwen / Phi / Granite 各两个开放权重；学生底座 SmolLM2-1.7B 上错误相关 0.43 vs 0.26，三个底座的差值 +0.16 / +0.20 / +0.26；30 个比较里 28 个也高于「最像它的另一个真裁判」的学生；不同组裁判给出的排序秩相关 −0.78；Arena-Hard-Auto 上一个裁判把自家厂商的聊天模型平均多排 2.5 位；实验里 12 个裁判的有效个数也是 2.6。审计细节在附录 G / H。
- Mighty Models：另有 4,042 次同伴偏好。
- Zero-Data OPSE：在精选数据上的 OPSD 与 GRPO ≤0.3。Semantic Forcing：EventVid 2.5M/245K。

#### 与旧笔记的对照（原稿中的交叉引用，移出正文）

- Freehand：「harness 被吸收进权重」那个预测（Latent Space 08-22）的第一个受控实验——那篇说进步表现为「能删掉多少 harness 而保持能力」，并预测删到最后剩下的是 permissions / identity / trust / legibility；Freehand 留给宿主的恰好是权限、沙箱、总预算。与 JIT-Agent（08-31）「合适的 harness 依赖实例」同向但更极端。与「验证与持久状态是自动演化最不容易长出来的两样」（HarnessDev、AI4AI）不冲突：Freehand 没测验证。Codex 提示词误拒是「闸门的效用代价」线上第一个由 prompt 本身、而且是不含相关条款的 prompt 造成的误拒。
- Taught Alike：补上了「多个独立视角的交集比单一可优化标量可靠」（08-12 从 U-OPSD vs Gaming 归纳）缺的前提——视角得真的独立；placebo 控制给「教师被污染」线一个新的测量方法；与 11-26 SWE-Gym 奖励标签审计是同一件事在代码与选择题上。
- Policy-Constrained Causal Repair：「单步合法 ≠ 序列合法」（W32f）第一次被做成带统计保证的守卫。
- Context Clash：与 11-27 `Markdown Is Not a Firewall` 同一层。
- EvalOpt：preserve-and-extend 又一个实现。
- Endogenous Forgetting：给「RSI 第二圈为什么不单调」一个可测的机制候选。
- SuffiCE：与 08-27 `When "Must" Becomes "Maybe"`（正常压缩使约束 100% 失活）同一问题。
- Mighty Models：与 08-31 The Handoff Tax、08-27 的约束失活并读。
- Diffusion LLMs as Judges、One Offset：与 Taught Alike「裁判偏爱亲缘」「共同偏向」同族。

#### 核验

2026-12-15 按 WRITING_GUIDE 改写后，`hf_digest_verify.py <本文> ~/fetch-cache/hf58`：

```
① ids cited 39 not in window []
② References label↔title mismatches 0
③ figs referenced 2 unresolved [] unreferenced []
④ table rows 39 upvote mismatches []
⑤ 正文引用 39 个 id、不在 references.bib 里 0 []
```

改写前原稿：①②④⑤ 全过（④ 统计 78 行，因原稿参考文献表也带 ▲ 列）。

</details>
