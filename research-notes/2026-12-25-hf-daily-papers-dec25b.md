# HF 每日论文 · 12 月 25 日下午：只测最后一轮需求，近一半「全过」的游戏其实丢了早先的功能；agent 改自己的 harness 能涨分，但换任务就不一定

> 本份覆盖 12-25 白天新进入 Hugging Face Daily Papers 的 18 篇论文（不含当天早上已写过的 25 篇）。

## 今天看什么

- **评多轮开发的 coding agent，只测最后一次需求会漏掉大量回退。** [3DGameAgentBench](https://huggingface.co/papers/2612.41291) 让 25 个 agent 配置在 65 个 3D 网页游戏上跟着 5–11 轮需求改代码。53 个通过全部「最后一轮测试」的游戏里，有 25 个没通过早先仍然有效的需求。加上早先需求的测试后，排名第一、第二的两个配置互换了位置。**最值得读。**
- **agent 改写自己的 harness，在没见过的任务上平均能涨约 4 个百分点，但涨幅取决于模型。** [RSIBench](https://huggingface.co/papers/2612.41450) 让 7 个模型各自修改同一个开源 harness 五轮。Claude Opus 5 涨 8.3 个百分点、四个领域都涨；GPT-5.5 只涨 0.6，且在科学任务上掉了 8.3。改执行流程（何时重试、何时复查）的收益比改提示词稳定。
- **把一个 token 在所有层的 KV 压成一份 2 KB 的共享编码，直接在编码上做注意力。** [The 2KB Token](https://huggingface.co/papers/2612.40502) 在 Qwen3-4B 上把每 token 147 KB 的 KV 缓存压缩 64–72 倍。LongBench 保留 98.8–99.3% 的原始分数，一张 24 GB 显卡能同时跑 64 条 32k 长度的序列。
- **让 LLM 直接「写」Transformer 的权重来执行算法，比用梯度下降训练强得多。** [Looped Weight-Space Programming](https://huggingface.co/papers/2612.41432) 让 LLM 把算法的单步写进一个只有 2 万参数的循环块里。Maze-Hard 上写出来的网络 100% 解对，同结构梯度训练 0%。
- **模型说不清自己的偏向。** 同一作者的两篇论文 [Language Models as Observers of Their Own Bias](https://huggingface.co/papers/2612.34280) 和 [Reasoning as Alibi](https://huggingface.co/papers/2612.34295) 从刻板印象和上下文线索两个角度都发现，模型预测自己行为的能力不比旁观者强；后者还发现思维链会让旁观者更难看出偏向。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [3DGameAgentBench](https://huggingface.co/papers/2612.41291) | 65 个 3D 游戏、529 条会增删改的需求，按需求历史决定每轮测什么 | 91 |
| 2 | [RSIBench](https://huggingface.co/papers/2612.41450) | 冻结权重，让 agent 五轮改写自己的 harness，再在没见过的任务上验收 | 24 |
| 3 | [Adaptive Gradient Descent Breaks the Silver Rate](https://huggingface.co/papers/2612.38130) | 构造自适应步长，凸优化最坏情况收敛率首次快过所有预定步长表 | 9 |
| 4 | [The 2KB Token](https://huggingface.co/papers/2612.40502) | 全层 KV 压成每 token 2 KB 的 int4 编码，直接在编码上算注意力 | 8 |
| 5 | [SafeJev](https://huggingface.co/papers/2612.37326) | 一次读取冻结模型激活，同时回答多个安全检测问题 | 7 |
| 6 | [Looped Weight-Space Programming](https://huggingface.co/papers/2612.41432) | LLM 把算法单步写进循环 Transformer 权重，迷宫可推广到 10 万×10 万 | 7 |
| 7 | [BambooSR](https://huggingface.co/papers/2612.31909) | 暗物质探测器光信号做连续场超分辨，真实壁面事件定位精度提升 39.6% | 5 |
| 8 | [Beyond a Single Agent](https://huggingface.co/papers/2612.37946) | 把信息流控制扩展到多 agent，防提示注入在 agent 间传染 | 5 |
| 9 | [What Drives On-Policy Self-Distillation?](https://huggingface.co/papers/2612.40749) | 自蒸馏有没有效，取决于师生「反思程度」的差异而非参考答案 | 4 |
| 10 | [Do LLM Reviewers Favor LLM-Rewritten Papers?](https://huggingface.co/papers/2612.41229) | 同一篇论文经 LLM 改写后，LLM 审稿人略偏好改写版 | 3 |
| 11 | [Big Agent is Watching You](https://huggingface.co/papers/2612.39025) | 60 个侧信道推断任务，通用 coding agent 最高 77% 通过 | 3 |
| 12 | [Language Models as Observers of Their Own Bias](https://huggingface.co/papers/2612.34280) | 模型报告自己的刻板印象偏向，不比外部观察者准 | 2 |
| 13 | [MetaEDA-Bench](https://huggingface.co/papers/2612.35130) | agent 为具体电路自己写芯片设计工具，最强 15 个电路全部交付 | 2 |
| 14 | [EmbodiedPerf](https://huggingface.co/papers/2612.40954) | 具身 AI 的延迟与能耗统一测量，共享 GPU 调度让控制尾延迟降 2.8–5.8 倍 | 2 |
| 15 | [Knowledge Distillation as Conditional Generation](https://huggingface.co/papers/2507.14503) | 把蒸馏改写成「由学生表示生成老师表示」，ResNet-50 达 82.36% | 1 |
| 16 | [Reasoning as Alibi](https://huggingface.co/papers/2612.34295) | 模型察觉不到上下文线索对自己的影响，思维链反而掩盖偏向 | 1 |
| 17 | [World2Code](https://huggingface.co/papers/2612.41084) | 视频模型负责生成，可执行代码负责保持世界状态与因果 | 1 |
| 18 | [R^2](https://huggingface.co/papers/2612.37025) | 点云配准改为一次回归共享规范坐标，无需 RANSAC | 1 |

## 精读 1：需求会改的多轮游戏开发，agent 到底守住了多少（3DGameAgentBench，91▲）

**一句话**：3DGameAgentBench 用「按需求历史决定每轮该测什么、预期是什么」的方法，评测 coding agent 在用户反复增删改需求时能否守住仍然有效的功能。53 个通过全部最后一轮测试的游戏里，25 个丢了早先的功能；加测早先需求后，前两名互换。

**它要解决什么问题**：

现在的 coding agent 可以根据自然语言描述做出能玩的 3D 网页游戏。真实开发是多轮对话：用户第 3 轮加一个功能，第 6 轮改它的数值，第 11 轮又把它删掉。

这给评测出了两难。只测最后一轮的请求，会漏掉 agent 在中途悄悄弄坏的老功能。把所有历史测试都重跑一遍，又会冤枉 agent：用户明确要求删掉的功能，按老测试反而算「失败」。已有游戏基准大多用固定需求，或只在最终版本上打分。

**怎么做的**：

1. **任务。** 65 个游戏，每个 5–11 轮请求（中位数 9 轮），共 529 条请求。agent 在同一个工作区里连续修改，每轮存一个可运行的版本。首轮请求长度中位数约 4,600 个非空白字符，规定规则、操作、场景和镜头。后续请求、测试表和判定结果对 agent 全部隐藏。
2. **按版本管理需求。** 每条需求有「从第几轮开始生效、到第几轮被改或被撤」。删除请求也会变成一条需求：要求某个功能在之后的版本里**不存在**。这样同一个功能在不同轮次有不同的正确答案。
3. **在真实游戏里测。** 每个测试规定初始状态、输入、预期效果和容差。评测脚本在浏览器里用真实键盘输入操作游戏，同时记录画面帧和游戏状态。比如「食物不到 5 份时按 E 开门，门应保持关闭并弹出提示，按 W 也走不过去」。
4. **两次独立判定。** 同一份证据由评判模型调用两次，不一致才加第三次，必须多数同意才算通过或失败，否则记「未定」。这是为了避免评判噪声被误当成「功能丢失」。
5. **两套测试分开计分。** 最后一轮测试 580 个，早先仍有效需求的测试 491 个。分数用项目反应模型（IRT，一种根据题目难度校正通过率的统计模型）拟合。

![图 4：一个测试从需求到判定的全过程](2026-12-25-hf-daily-papers-dec25b/3dgame-fig4-eval-pipeline.png)

*这张图看什么：上排从左到右是「需求 → 测试计划 → 在第 5 版游戏里真实操作 → 两个评判各自打分」。左下是每一版本的得分轨迹。右下是关键：同一条需求在「加入时」和「最终版」各有一个判定，「过→不过」才叫丢失（Lost），「两头都不过」是一开始就没做到。*

![图 2：同一个游戏里，一次正确删除和一次功能丢失](2026-12-25-hf-daily-papers-dec25b/3dgame-fig2-t089.png)

*这张图看什么：攀岩游戏 Vertical Limit。(a) Claude-Opus-5.5 按用户要求删掉了体力加成，这是正确的变化。(b) DeepSeek-V4.1-Flash 加上了新要求的路线选择，却把用户要求保留的操作说明弄丢了。只看最后一轮请求，两者可能都算「完成」。*

**结果**：

| 配置（模型 + harness） | 总分 | 早先需求分 | 最后一轮分 |
|---|---|---|---|
| GPT-6.3-Astra + Codex | **68.27** | **80.11** | 53.28 |
| GPT-6.2-Astra + Codex | 67.75 | 77.45 | **55.13** |
| GPT-6.2-Sol + Codex | 64.36 | 77.24 | 48.46 |
| Gemini-4-Neon + Antigravity | 59.08 | 77.87 | 38.19 |
| Claude-Opus-5.5 + Claude Code | 55.66 | 72.03 | 36.46 |
| 25 个配置平均 | 47.68 | 61.91 | 30.79 |

分数是「模块分」（每个功能模块内各测试通过概率相乘，再对模块取平均），满分 100。GPT-6.3 在最后一轮测试上比 GPT-6.2 低 1.85 分，在早先需求上高 2.66 分，总分因此反超。不过这 0.52 分的领先不稳：按游戏重抽样 1,000 次，95% 区间是 −4.6 到 +5.5。

更有意思的是几组计数：

- **最后一轮全过不等于没问题。** 1,525 个同时有两套测试的交付版本里，53 个通过了全部最后一轮测试，其中 25 个至少挂了一个早先测试。比如一个游戏的开始画面文字清楚、测试通过，但 25 个版本中有 13 个在玩家按回车之前场景就已经在动了。
- **用户要求的修改基本能守住。** 在 19 次需求修改上，76 条开发轨迹里有 72 条在修改生效时就做对了，并且之后每一轮检查都保持正确。
- **抽查中间版本能多看到一点。** 2,417 条「加入时过、最终也过」的轨迹里，196 条在中间某一版挂过。
- **和真人偏好基本一致。** 27 名玩家做了 2,301 次盲测对比，基准排名和玩家 Elo 的 Spearman 相关为 0.89。

**要打折扣的地方**：

- 那 53 个「全过」的版本只来自 10 个游戏，中位数只面对 2 个最后一轮测试（全体是 9 个）。测试少，「全过」本来就容易。
- 追查失败何时出现时，20 对重放里 18 对是**从头就没做对**，没有一对确认是中途回退。所以「丢了早先功能」很多其实是「一开始就没做到」，不能直接读成 agent 记性差。
- 被修改的需求大多是最近 1–3 轮才加的；30 条改动超过 4 轮前需求的修改里，29 条发生在最后两轮，之后几乎没有机会观察。论文自己也说，这些样本不足以估计整体回退率。
- 评判用的是 Step-5 等模型，有 1,412 条早先测试判定的评判来源记录不完整。前两名之间三个评判模型意见也不一致。

**对我们有什么用**：如果我们在评测或使用 coding agent 做多轮迭代，**只跑当前需求的测试是不够的**，至少要保留一份「仍然有效的旧需求」清单并在交付时复测。删除类需求也要写成「某功能不应存在」的测试。另外，排名差 1–2 分时不要据此选型，先看按任务重抽样的区间。

## 精读 2：agent 能不能改进自己的 harness，改完换了任务还管不管用（RSIBench，24▲）

**一句话**：RSIBench 用「冻结模型权重、只让 agent 改写自己的 harness，再在没见过的任务上验收」的方法，测量递归自我改进在今天能走多远。7 个模型五轮后都有正提升，平均 +3.75 个百分点；但收益因模型差异很大，跨领域迁移平均接近零。

**它要解决什么问题**：

harness 指包在模型外面的那层软件：系统提示、技能、工具运行时、上下文管理、何时重试和何时停下的控制循环。权重不变，只改 harness 也能明显影响准确率和成本。

递归自我改进（RSI）的设想是：系统改进自己，改进后的版本再去做下一次改进。改 harness 是今天最现实的一种实现方式。但三个问题没有答案：用改过的 harness 去提下一次修改，能不能持续变好？在训练任务上选出的修改，换成没见过的任务还有效吗？哪类修改真正有用，是否因模型而异？以往工作多数只在用于挑选的任务上报分，容易高估。

**怎么做的**：

1. **起点统一。** 每个模型都从同一个开源 Pi harness 出发，可以修改 18 个部件：6 个共享资源（提示、规则、技能、钩子、MCP、工作流）和 12 个源码模块（agent 循环、观察、上下文、工具运行时、会话管理等）。
2. **每轮三步。** 先用当前 harness 跑训练任务、记录完整轨迹；再让 agent 读这些轨迹和以往提案记录，提出一个修改；最后用固定规则决定收不收。收下的修改成为下一轮的 harness，下一轮提修改的也是它。
3. **收的门槛。** 修改必须在允许的文件范围内、能正常启动，并且同时满足：训练平均分上升、至少两个任务变好、之前能解的任务没有严重退步。
4. **验收只看没见过的任务。** 100 个任务来自四个领域（终端、环境学习、软件工程、科学），每个领域对半分成训练和验收。五轮之后，在验收任务上比较最终 harness 和初始 harness，差值叫 **RSI lift**（单位：百分点）。

![图 2：RSIBench 的两层可改部件与改进循环](2026-12-25-hf-daily-papers-dec25b/rsibench-fig2-loop.png)

*这张图看什么：左边是 agent 能改的 18 个部件，上层是提示、技能等资源，下层是 harness 源码。右上是循环：跑训练任务 → 自己提修改 → 验证门 → 收下或拒绝，结果写进提案记录供下轮参考。右下是全部轮次结束后，才在锁住的验收任务上跑一次。*

![图 3：一次被收下的修改如何在具体任务上起作用](2026-12-25-hf-daily-papers-dec25b/rsibench-fig3-review.png)

*这张图看什么：Claude Opus 5 在软件工程任务第 3 轮给会话模块加了一个「交卷前复查」：任务正常结束后重开一次会话，要求逐条列出原始需求并用代码或命令核对。(B) 是效果：原版提交后就退出，挂一个测试（199/200）；新版在复查中发现版本号多拼了后缀，改正后通过。*

**结果**（五轮后在验收任务上的得分，括号内是相对初始 harness 的变化）：

| 模型 | 总分 | 终端 | 软件工程 | 科学 | 每个验收任务成本 |
|---|---|---|---|---|---|
| Claude Opus 5 | **44.75（+8.33）** | 42.22（+8.89） | 79.17（+12.50） | 33.33（+11.11） | 294 美元 |
| Kimi K3 | 28.29（+7.05） | 20.00（0） | 58.33（+8.33） | 27.78（+11.11） | 58 美元 |
| GLM-5.3 | 34.74（+3.44） | 35.56（0） | 58.33（0） | 33.33（+5.56） | 147 美元 |
| GPT-5.6-Sol | 33.17（+1.78） | 53.33（+2.22） | 54.17（+4.17） | 2.78（+2.78） | 62 美元 |
| GPT-5.5 | 29.91（+0.55） | 46.67（+4.44） | 45.83（+8.33） | 2.78（−8.33） | 104 美元 |

（另两个模型 DeepSeek V4 Pro +2.67、Claude Opus 4.8 +2.44；表中省略了「环境学习」一列。）

这些数字可以这样读：

- **提升是真的，但不大，也不均匀。** 7 个模型平均 +3.75 个百分点，按模型重抽样的 95% 区间是 +1.9 到 +5.8。只有 Opus 5 四个领域全涨。
- **起点高低和能涨多少没关系。** 28 次运行里，初始分和 RSI lift 的秩相关几乎为零（ρ = −0.018）。
- **改执行流程比改提示词稳。** 9 次运行只改了 agent 循环、会话或工具运行时，全部在验收任务上涨，平均 +8.14。6 次只改提示词，平均只有 +1.87。GPT-5.5 在科学任务上加了一句「请验证预测的语义」，agent 自己选了无关痛痒的检查（行数、列名），训练分涨了，验收分从 4/36 掉到 1/36。
- **同一种修改对不同模型方向相反。** 只允许改提示词时，在终端任务上 Opus 5 涨 15.56，DeepSeek V4 Pro 跌 4.44。
- **跨领域迁移平均接近零。** 在一个领域改出的 harness 拿到另外三个领域用，GPT-5.6-Sol 平均 −0.89、GPT-5.5 平均 −0.53。Opus 5 是 +5.00，但去掉受基线波动影响的终端那一行后变成 −0.25。
- **多跑轮次不会一直涨。** 两次 30 轮实验里，后 26 轮一个修改都没收下。训练分已经很高时，「不能让任何已解任务退步」这条规则挡掉了大部分候选。

**要打折扣的地方**：

- 每个「模型 × 领域」只跑了一次五轮搜索，表里是单次观测。每个领域验收任务只有 8–15 个，软件工程每多过一次就是 0.67 个总分点。Opus 5 终端的初始分在主实验里是 33.33，独立重跑时是 46.67–66.67，说明基线本身波动就有十几分。
- 没有「固定用初始 harness 提修改」的对照组，所以分不清提升是来自「递归」（改过的 harness 提出更好的修改），还是普通的多轮搜索就能做到。
- 和成熟的生产级 harness 比，优势不明显：GPT-5.6-Sol 改过的 Pi 总分 33.17，原封不动的 Codex 是 34.12。

**对我们有什么用**：如果想让 agent 自动调自己的工作流程，有三条可直接借鉴。第一，**验收集必须与挑选修改用的任务分开**，否则会把 GPT-5.5 那种「训练涨、验收跌」的修改收进来。第二，优先让 agent 改具体的控制流程（如交卷前逐条核对需求、失败必须重跑测试），少依赖「请认真检查」这类开放式提示。第三，换底座模型后，之前调好的 harness 要重新验证，不能默认可以继承。

## 其余论文

### Agent 能力与基准

- **[MetaEDA-Bench](https://huggingface.co/papers/2612.35130)** 问的是：agent 能不能为具体电路自己写芯片设计工具（EDA，把电路规格变成版图的软件）。15 个开源电路，90 个分步任务（RTL 设计、门级网表、布局、时钟树、布线、修设计规则违例）加 15 个端到端任务。GPT-6.3 Astra 写的工具交付了全部 15 个电路的合格版图，DeepSeek-V4.1-Flash 交付 7 个。
- **[Big Agent is Watching You](https://huggingface.co/papers/2612.39025)** 测通用 coding agent 能否从侧信道（电表读数、零食袋振动、AI 回复节奏等）推出隐藏信息。60 个任务、15 个 agent 配置，GPT-6.3 Astra 平均通过 77.2%，三次尝试内解出 51 个。即使判为失败的答案也泄露了大量信息：一个住户在家推断任务里，7 份零分提交都正确判出了 48 小时中的至少 46 小时。这篇对隐私评估有提醒意义。

### Agent 安全与可监控性

- **[Beyond a Single Agent](https://huggingface.co/papers/2612.37946)** 研究多 agent 系统里的「提示传染」：注入的恶意指令随 agent 之间的普通消息扩散。作者发现单 agent 的信息流控制（FIDES 等）在跨两个 agent 时失效，因为数据传过去就丢了「不可信」标签。他们的 MASIF 用全局变量库让不可信内容以引用而非原文传递，并做全局污点追踪。在新基准 Massette 上，三个开源模型的攻击成功率降到不超过 0.6%。
- **[SafeJev](https://huggingface.co/papers/2612.37326)**（牛津大学）让一个 9B 读取器一次压缩冻结模型的激活，然后批量回答多个训练好的「是/否」安全问题。在 Llama-3.3-70B 的六个检测任务上平均 AUROC 0.768，提示式探针 0.692。但提升几乎全来自「知识否认」一项（0.873 对 0.378），去掉这一项后两者持平。同时问五个问题耗时 69.7 毫秒，分开问要 320.9 毫秒。
- **[Language Models as Observers of Their Own Bias](https://huggingface.co/papers/2612.34280)** 检验模型能否报告自己的刻板印象偏向。在 Qwen3.6-27B、Gemma-4-31B、Mistral Small 3.2 上，把模型的自我报告加到外部观察者的预测里，几乎没有增益。用激活引导或 LoRA 人为植入偏向后，模型「自评」和「评别的模型」一起变化。作者的结论是：模型是在模拟一个共享的助手人设，而不是在内省。
- **[Reasoning as Alibi](https://huggingface.co/papers/2612.34295)** 测模型能否察觉上下文线索（如「正在被监督」）改变了自己的行为。三个开源模型、11,520 次试验：行为确实随线索变化，但模型否认受影响，预测自己会不会变也不比蒙住眼的旁观者准。思维链抑制了可验证的作弊，却保留了社交与语气类偏向，还让旁观者的归因准确率从 0.89 掉到 0.02。作者主张审计要靠行为反事实对照和机制检查，不能靠自述。

### 高效推理与训练

- **[The 2KB Token](https://huggingface.co/papers/2612.40502)** 针对长上下文推理的 KV 缓存瓶颈：Qwen3-4B 每个 token 的 KV 要 147 KB，24 GB 显卡只能并发 4 条 32k 序列。作者把一个 token 在所有层的 KV 压成一份 2 KB 的 int4 编码，每层只读编码里的一段，在融合 kernel 里直接计算注意力、不还原成原始 KV。模型权重全冻结，只用一张卡几小时训练线性编解码器。LongBench 保留 98.8–99.3%，并发上限提升 21–32 倍，峰值吞吐高 2.0–5.25 倍。
- **[What Drives On-Policy Self-Distillation?](https://huggingface.co/papers/2612.40749)** 研究「在线自蒸馏」为什么时灵时不灵：给老师（同一模型）看参考答案或环境反馈，再把它的输出蒸馏给学生。作者发现决定效果的是师生之间「反思程度」的差异，而不是参考答案本身。据此提出 EpiC，只对比同一冻结模型在「深思」与「直答」两种上下文下的输出，不需要参考答案或验证器。14 个配置上都优于标准做法。
- **[Knowledge Distillation as Conditional Generation](https://huggingface.co/papers/2507.14503)** 把知识蒸馏改写成「由学生表示生成老师表示」的条件生成问题，用分块 token 化和「分布收缩」技巧解决高维训练不稳的问题。无监督蒸馏在 CC3M 上比 KL 基线高 16.29%，有监督时 ResNet-50 在 ImageNet 上 600 轮达到 82.36%。
- **[Adaptive Gradient Descent Breaks the Silver Rate](https://huggingface.co/papers/2612.38130)** 是一篇优化理论：在光滑凸问题上，预先定好的步长表最好只能做到误差按 T 的 −1.2716 次方下降（Silver 步长）。作者构造了一种根据过程自适应调整的步长，做到 −1.275 次方，首次证明自适应步长在最坏情况下严格更快。幅度很小，意义在理论分界。
- **[EmbodiedPerf](https://huggingface.co/papers/2612.40954)**（哥伦比亚大学）给具身 AI 策略建立统一的延迟和能耗测量方法，特别关注高层策略和底层控制共用一块 GPU 时的互相干扰。据此做的共享 GPU 调度器让控制的 P99 响应时间缩短 2.8–5.8 倍，人形机器人仿真落地成功从 28/50 升到 47/50。

### 算法、生成与科学应用

- **[Looped Weight-Space Programming](https://huggingface.co/papers/2612.41432)**（MBZUAI）的出发点是：LLM 讲算法比用文字一步步执行算法强得多。于是让 LLM 把算法的「一步」直接写成一个 Transformer 块的权重，再循环执行任意多次。Maze-Hard 上 2 万参数的手写网络 100% 解对，同结构用梯度下降训练（包括宽 16 倍的版本）是 0%，并能推广到 10 万×10 万的迷宫。另外 8 个基准上每个只花 1–37 美元 token 费用就达到 100%。作者建议把这类网络当作「已知答案」来检验优化和可解释性方法。
- **[World2Code](https://huggingface.co/papers/2612.41084)** 让视频扩散模型负责生成场景和复杂动态，用可执行代码保存持久的世界状态和因果规则。从单目视频或生成视频恢复出可编辑物理属性和交互规则的 3D 世界。论文只给了定性结果，没有数字对比。
- **[R^2](https://huggingface.co/papers/2612.37025)** 把点云配准改成一次性回归：为两个局部观测预测同一个规范坐标空间，再用最近邻配对和闭式 SVD 解出刚体变换，不需要 RANSAC 和逐点对应标注。在 3DMatch 和 3DLoMatch 上精度有竞争力、速度更快。
- **[BambooSR](https://huggingface.co/papers/2612.31909)** 用于暗物质直接探测实验 PandaX-4T：169 个光电管稀疏采样光信号，靠近探测器壁处定位很差。作者把读出建模为带物理先验的连续光场，再生成更密的虚拟读出。在 5,583 个真实壁面事件上，校准后的位置分辨率提升 39.6%。

### 科研评审

- **[Do LLM Reviewers Favor LLM-Rewritten Papers?](https://huggingface.co/papers/2612.41229)** 用 117 篇 ChatGPT 出现之前的已录用论文做原稿，各生成一个「只改表达」和一个「为录用不择手段」（可编造实验、夸大结论）的改写版，交给 5 个 LLM 审稿。多数评分打平；相对原稿，两个改写版的平局调整胜率分别是 53.4% 和 55.9%。与「只改表达」版相比，「不择手段」版的贡献分更高，可靠性分却没有明显变化，即编造的内容没有被可靠性评分识别出来。

## 本期观察

**「只看最后的结果」在多个评测场景里都在被证明不够。** 3DGameAgentBench 发现，最后一轮全过的游戏有近一半丢了早先功能。RSIBench 发现，训练任务上被选中的修改，在没见过的任务上可能反而掉分。AIRBench（LLM 审稿那篇）发现，编造实验的改写版拿到更高的贡献分。三篇的共同做法是：把评测对象拆成「此前该保住的」「这次该做到的」「没参与挑选的」几部分分别打分。

**模型对自己的报告不可靠。** 偏向自评那篇和 Reasoning as Alibi（同一作者，算一个信号）都发现，模型预测自己行为的能力不比外部观察者强，思维链还可能掩盖偏向。另一个团队的 RSIBench 里也有类似现象：GPT-5.5 被要求「验证语义」时，自己选了通过不了任何真实检验的检查项。实际含义是，监督与验收应以行为测试为准，自述只作辅助。

**算力效率工作在从「压缩一层」走向「跨层共享」和「系统联合调度」。** The 2KB Token 把所有层的 KV 合成一份编码；EmbodiedPerf 关注策略和控制共用 GPU 时的干扰。两篇都显示：只看单个算子的速度，会漏掉整体吞吐或尾延迟上最大的收益。

## 留给后续的问题

- 3DGameAgentBench 里「一开始就没做到」和「中途弄丢」的比例，如果在更长、修改更早的需求链上测，会不会变？
- RSIBench 的提升有多少来自「递归」本身？加一个固定用初始 harness 提修改的对照组，差距还剩多少？
- The 2KB Token 的跨层共享编码，能否用在混合架构模型或更大的模型上，精度是否仍保持在 99% 左右？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.41291](https://huggingface.co/papers/2612.41291) | 3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements |
| [2612.41450](https://huggingface.co/papers/2612.41450) | RSIBench: Can AI Agents Improve Their Own Harnesses? |
| [2612.38130](https://huggingface.co/papers/2612.38130) | Adaptive Gradient Descent Breaks the Silver Rate |
| [2612.40502](https://huggingface.co/papers/2612.40502) | The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache |
| [2612.37326](https://huggingface.co/papers/2612.37326) | SafeJev: Toward Scalable Monitoring through Question-Conditioned Activation Monitoring |
| [2612.41432](https://huggingface.co/papers/2612.41432) | Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning |
| [2612.31909](https://huggingface.co/papers/2612.31909) | BambooSR: Super-Resolving Dark Matter Detection with Physics-Aware Implicit Neural Representation |
| [2612.37946](https://huggingface.co/papers/2612.37946) | Beyond a Single Agent: Information-Flow Control Against Prompt Infection in Multi-Agent LLM Systems |
| [2612.40749](https://huggingface.co/papers/2612.40749) | What Drives On-Policy Self-Distillation? From Privileged Information to Epistemic Contrast |
| [2612.41229](https://huggingface.co/papers/2612.41229) | Do LLM Reviewers Favor LLM-Rewritten Papers? Evidence from Neutral and Acceptance-Maximizing Rewrites |
| [2612.39025](https://huggingface.co/papers/2612.39025) | Big Agent is Watching You: An Empirical Study of Things That Should Probably Not Work |
| [2612.34280](https://huggingface.co/papers/2612.34280) | Language Models as Observers of Their Own Bias |
| [2612.35130](https://huggingface.co/papers/2612.35130) | MetaEDA-Bench: Can AI Agents Build the Tools That Design Chips? |
| [2612.40954](https://huggingface.co/papers/2612.40954) | From Policies to Systems: Characterizing and Optimizing Embodied AI Execution with EmbodiedPerf |
| [2507.14503](https://huggingface.co/papers/2507.14503) | Knowledge Distillation as Conditional Generation |
| [2612.34295](https://huggingface.co/papers/2612.34295) | Reasoning as Alibi: Introspective Blindness and Observer Collapse in Emergent AI Defeat Devices |
| [2612.41084](https://huggingface.co/papers/2612.41084) | World2Code: Rethinking the Role of Video Diffusion in Code World Models |
| [2612.37025](https://huggingface.co/papers/2612.37025) | R^2: Geometric Regressors Are Effective Point Cloud Registration Learners |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-25 17:41 UTC（`date -u`，周五，圣诞节）；`runlog check` 输出 `RUNLOG OK`，早班 `hf` 已于 07:57 跑完，本份为当日第二份，后缀 `b`。上一次快照 `hf103`（12-25 07:57 UTC）。
- 抓取目录 `hf104/`（先在 `/tmp/hf104`，抓取与全文、配图下载完成后 `cp -a` 到 `~/fetch-cache/hf104`，之后只追加了入库日志 `add.log`；旧快照未动）。取 12-11、12-14…12-26 共 14 个桶。

#### 桶读数

| 桶 | hf103 | hf104（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21 … 12-24 | 36 / 54 / 56 / 42 | 同左 | 0 | 0 |
| 12-25 | 23 | 41 | 18 | 0 |
| 12-26 | 非列表 | 非列表 | — | — |

#### 抓取前的预测（`hf104/PREDICTION.txt`，先于任何 `curl` 写入）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-25 桶 | +6 [0,20]；消失 0–2 | +18；消失 0 | 成立（点估计偏低） |
| 12-24 桶 | +1 [0,6]；消失 0–1 | +0；消失 0 | 成立 |
| 12-23 及更早 | +0–1；消失 0–1 | +0；消失 0 | 成立 |
| 12-26 桶 | 非列表 | 非列表 | 成立 |
| A | 点 7，[0,22] | 18 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf103` 新出现的 id | 18（全部在 12-25 桶） |
| B | A 中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 18 |

- 精读全文：2612.41291、2612.41450 的 `huggingface.co/papers/{ID}.md` 都是真全文（98,039 / 164,465 字节，不是 52,630 字节外壳）。3DGameAgentBench 的 Table 5 在 md 中缺失，数字取自 arXiv HTML 表格；RSIBench 的 Table 2 在 md 中完整。
- 配图：3DGameAgentBench 取 HTML `<img src>` 的 `2612.41291v1/eval_pipeline.png`（Figure 4）与 `t089_comparison.png`（Figure 2）。RSIBench 取 `<object data>` 的 `2612.41450v1/asset02.svg`（Figure 2，cairosvg 转 1600 px 宽 PNG）与 `<img src>` 的 `asset08.png`（Figure 3）。
- 同源聚合：Language Models as Observers of Their Own Bias 与 Reasoning as Alibi 同为 Emilio Ferrara 单作者，正文按一个信号写。3DGameAgentBench 与 RSIBench 作者不重叠。
- 入库：18 个 id 后台逐个跑 `add_paper.py --no-index --delay 0`，间隔 20 秒，18 个全部首次 `added 1`，库 3960→3978 条；最后 `bib_index.py` 重建 `references/README.md`（3978 条）。
- 核验（`hf_digest_verify.py`；第一次跑时 ⑤ 有 11 篇尚未入库，入库完成后重跑）：

```
① ids cited 18 not in window []   [checked 12-25 17:50 UTC vs snapshot ~/fetch-cache/hf104 (14 buckets, mtime 12-25 17:41–12-25 17:41 UTC)]
② References label↔title mismatches 0
③ figs referenced 4 unresolved [] unreferenced []
④ table rows 18 upvote mismatches []   [vs snapshot ~/fetch-cache/hf104 (14 buckets, mtime 12-25 17:41–12-25 17:41 UTC)]
⑤ 正文引用 18 个 id、不在 references.bib 里 0 []
```

</details>
