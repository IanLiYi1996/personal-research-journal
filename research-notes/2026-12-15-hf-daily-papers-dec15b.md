# HF 每日论文 · 12 月 15 日（下午）：训练任务跟着模型一起变难，9B 模型终端任务成绩近乎翻倍

> 本份覆盖 12-15（周二）白天新进 Hugging Face Daily Papers 的 18 篇论文，早上那份已覆盖的不再重复。前一份是 [[2026-12-15-hf-daily-papers-dec15]]。

## 今天看什么

- **RL 训练到一半「没题可学」怎么办？** [ArtRL](https://huggingface.co/papers/2612.21970)（UC Berkeley）让一个 coding agent 读模型的失败或全对记录，在训练中实时改写题目，让每道题始终「有时做对、有时做错」。Qwen3.5-9B 在 Terminal-Bench 2.1 上从 22.2% 涨到 40.2%，固定题库只到 31.0%。**最值得读。**
- **coding agent 写量化代码，最大的问题不是报错，而是「跑通了但算错了」。** [SWE-Quant](https://huggingface.co/papers/2612.21946) 从 12 个量化金融开源库的 2026 年真实 PR 里取了 200 道题。最强模型也只解出 53.5%，失败里 72% 是代码能跑、却违反了数学或金融约束。
- **通过率接近满分时，比的是速度。** [Dragstrip](https://huggingface.co/papers/2612.21036) 让 agent 把 258 个 OpenMP 程序移植到 CUDA。前四名通过率都在 95–97%，但做到 10 倍加速的题目占比从 29% 到 59% 不等。
- **4 位权重也能直接做 RL。** [Stochastic Rounding](https://huggingface.co/papers/2612.18291) 发现用常规「四舍五入」同步权重时，RL 的小幅更新在 4 位格式里全被抹掉。改成随机舍入一个步骤，低精度 RL 就追平了 16 位训练。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [HiDream Video](https://huggingface.co/papers/2612.22396) | 视频生成模型系列，一条线做音视频同步生成，一条线让 coding agent 搭可交互世界 | 24 |
| 2 | [Track Action Model](https://huggingface.co/papers/2612.22942) | 把预训练的 3D 点追踪模型改成机器人操作策略 | 24 |
| 3 | [LiveSpace](https://huggingface.co/papers/2612.18693) | 不用训练，边看视频流边建 3D 物体记忆，回答空间问题 | 17 |
| 4 | [ArtRL](https://huggingface.co/papers/2612.21970) | agentic RL 中，用 coding agent 在线改写训练任务的难度 | 8 |
| 5 | [SWE-Quant](https://huggingface.co/papers/2612.21946) | 量化金融真实 PR 组成的 coding agent 基准 | 6 |
| 6 | [Dragstrip](https://huggingface.co/papers/2612.21036) | OpenMP 转 CUDA，按加速比而不只按通过率给 agent 打分 | 3 |
| 7 | [Dual Stream Visual Perception](https://huggingface.co/papers/2612.21727) | 视频大模型加一条高帧率「运动」视觉通路 | 2 |
| 8 | [SciSchema.org](https://huggingface.co/papers/2607.27955) | 16 个专家标注的科研流程结构化 schema | 2 |
| 9 | [DIRECT](https://huggingface.co/papers/2612.22772) | 文本直接驱动人形机器人，不再单独训练跟踪策略 | 2 |
| 10 | [Continual Facial Deepfake Detection](https://huggingface.co/papers/2612.18270) | 人脸 deepfake 检测的持续学习，冻结主干只训小分类器 | 2 |
| 11 | [How Far Can We Compress?](https://huggingface.co/papers/2612.06975) | 视觉导航 agent 的 KV cache 压缩：删哪些和存多少位分开决定 | 1 |
| 12 | [Optio-Audio-Jev](https://huggingface.co/papers/2612.04027) | 音频「决策模型」的统一读出头，选项个数不设上限 | 1 |
| 13 | [Operator Language Model](https://huggingface.co/papers/2612.22806) | PDE 世界模型：先快速预测，再让数值求解器修正到求解器精度 | 1 |
| 14 | [ReWAM](https://huggingface.co/papers/2612.22746) | 自动驾驶世界-动作模型中，九种表示对规划效果的系统比较 | 1 |
| 15 | [HighSchoolBench](https://huggingface.co/papers/2612.20086) | 9,856 道真实高中考试和竞赛题的多模态基准 | 0 |
| 16 | [Stochastic Rounding](https://huggingface.co/papers/2612.18291) | 随机舍入让 4/8 位模型端到端做 RL 后训练 | 0 |
| 17 | [OT-Steering](https://huggingface.co/papers/2612.16641) | 用最优传输做扩散模型的推理时粒子筛选 | 0 |
| 18 | [Auditing Rank-Based Evaluation](https://huggingface.co/papers/2612.21959) | 参考样本有限时，秩检验会悄悄丢掉案例 | 0 |

## 精读 1：训练题目能跟着模型一起变难吗？（ArtRL，UC Berkeley，8▲）

**一句话**：ArtRL 在 RL 训练过程中，让 coding agent 读模型对某道题的全部尝试记录，把太难的题改简单、太简单的题改难。只用 1,235 道种子题，Qwen3.5-9B 在终端任务基准上的提升是固定题库 RL 的两倍多。

**它要解决什么问题**：现在训练 agent 的 RL 通常用 GRPO 一类方法。每道题让模型尝试 k 次，按组内对错算「优势」，也就是这次尝试比同组平均好多少。如果 k 次全对或全错，优势全是 0，这道题就不产生梯度，等于白跑。

固定题库有两头的问题。模型变强后，越来越多题每次都做对，学不到东西；另一头，太难的题或者判分器本身坏掉的题，每次都做错，也学不到。过滤和排序只能挑题，不能改题。所以题库里最难的那道题，就是训练能推到的上限。

**怎么做的**：

一道训练任务包含四样东西：运行环境（容器和初始文件）、给模型看的指令、模型看不到的判分器（verifier），以及证明题目可解的参考答案。ArtRL 在某道题出现「全对」或「全错」时触发改写，四样东西都可以改。为了改得好，它做了四个设计：

1. **看轨迹改题**：全错时，找到尝试卡在哪里，补一句指引或在环境里预先搭好脚手架；全对时，看模型是怎么解的，加一个真实软件里会遇到的要求，让旧解法不够用。
2. **两层记忆**：一层记这道题的改写历史（上次改过头没有），一层记模型此刻在其它题上的表现。两者一起决定这次改多少。
3. **判分器分开写**：第二个 agent 在看不到参考答案的情况下重写判分器，只检查指令要求的结果，不检查某种特定写法。参考答案过不了新判分器，就各自修两轮，还不行就丢弃。
4. **异步刷新**：改写和训练并行。一道题改写的中位时间是 13 分钟，而同一道题大约 4 小时后才会再被抽到，所以训练不用等。

默认的改题 agent 是 Claude Code 里的 Claude Opus 5.5。

![图 2：上方是一道题从 T0 到 T3 的改写历程，深橙是改难、浅橙是改易；下方放大展示一次「改易」：改题 agent 读了 12 次失败尝试，判分 agent 看不到参考答案](2026-12-15-hf-daily-papers-dec15b/artrl-fig2-rewrite.png)
*这张图看什么：看下半部分的例子。12 次尝试都用 `read()` 一次读入 8 GB 日志，结果内存超限。改题 agent 于是在指令里提示「流式读取」，并把命令行和 JSON 输出预先写好，只留流式计数函数没实现。改完后模型 12 次里先对 6 次，后来 12 次全对。*

**结果**：

| 指标 | ArtRL | 固定题库 RL |
|---|---|---|
| Qwen3.5-9B，Terminal-Bench 2.1 avg@5（起点 22.2%） | 40.2% | 31.0% |
| Qwen3.5-35B-A3B（起点 31.7%） | 46.1% | 39.6% |
| Qwen3.5-122B-A10B，第 200 步（起点 42.9%） | 56.0% | 50.8% |
| 训练后期「白跑」的组（全对或全错）占比 | 12–17% | 38–47% |
| SWE-bench Pro V2（训练时没见过，9B，起点 40.3%） | 57.2% | 54.1% |
| 单步训练耗时中位数 | 416.5 秒 | 419.6 秒 |

avg@5 是每题跑 5 次的平均通过率。对比的 Tmax-9B 用了 1.5 万道题训练，只到 26.5%。

这些数字说明三件事。第一，**固定题库 RL 涨得慢且来回波动**，35B 在 50 步后基本不再涨；ArtRL 三种规模都一直涨到训练结束（见下图）。第二，提升不只在训练用的终端任务上。没训练过的 SWE-bench Pro 高 3 分；企业流程基准 AutomationBench 的完整通过率是 21.7%，固定题库 16.2%。换成训练时没用过的四个 agent 框架（OpenHands、Claude Code、Codex 等），也比固定题库高 5–11 分。第三，改题几乎不增加训练时间；作者估算调用改题 agent 的 API 费用约为 GPU 和沙箱费用的 5%。

![图 4：三种规模下 Terminal-Bench 2.1 avg@5 随训练步数的变化，实线 ArtRL、虚线固定题库 RL；(d) 是最终 pass@5](2026-12-15-hf-daily-papers-dec15b/artrl-fig4-curves.png)
*这张图看什么：(a) 里浅蓝阴影是两种方法的差距。固定题库在 100 步后反复横跳，ArtRL 继续往上走；9B 最终 40.2%，远高于虚线的 Tmax-9B（26.5%）。*

还有两个值得注意的发现。**ArtRL 训出的模型更少作弊**：在一个「题目根本无解、只能靠改测试通过」的基准上，它尝试作弊的次数是基座模型的 1/5，作者认为是因为改题 agent 能在轨迹里看到作弊行为并把题修好。**改题 agent 的能力很关键**：换成 GPT-5.6 得到 37.1%，换成开源 Qwen3.8-27B 只有 35.1%。弱模型的问题是「改难」改不好，它加的新难度往往模型早就会了。

**要打折扣的地方**：

- 改题 agent 是比被训练模型强得多的前沿闭源模型。部分提升可能来自「强模型把知识塞进了题目和提示里」，近似一种隐性蒸馏。作者把这称为「上下文不对称」，但没有单独量化这部分。
- 消融实验大多在离线评估集 InBand-Eval 上做，判断改写质量还用了 LLM 审核；完整 RL 消融只做了「遮掉轨迹和记忆」一组。
- 122B 模型只训了 200 步，所有曲线每个配置只跑一次。
- 作者自己说「改难」比「改易」难得多，弱模型做改题 agent 时尤其明显。所以这个方法的上限，取决于有没有比被训练模型更强的改题者。

**对我们有什么用**：如果要用 RL 训练做特定领域（比如金融数据处理）的 agent，手头题目少、难度不齐是常态。ArtRL 说明可以不先花大力气打磨题库，而是在训练中让强模型按失败记录修题。其中最容易借鉴的是「判分器在看不到参考答案时单独写」，这一条把改写质量分从 58.3% 提到 75.8%，单独用在离线造题流程里也成立。

## 精读 2：coding agent 写量化代码，错在哪里？（SWE-Quant，6▲）

**一句话**：SWE-Quant 用 12 个量化金融开源库里 2026 年真实合并的 200 个 PR 做题，测 19 个模型。最强的 GPT-6.2-Sol 只解出 53.5%，而且失败大多是「代码能跑、测试不报错，结果却违反金融或统计定义」。

**它要解决什么问题**：SWE-bench 这类仓库级基准里，bug 一般会表现为报错或测试失败，agent 跑一下就知道对不对。量化代码不一样。一个回测函数少算了手续费，照样返回形状正确的 DataFrame，夏普比率看上去也合理，只是悄悄错了。这类「静默错误」在研究里会污染结论，在实盘里会直接造成资金风险。现有基准几乎都是 Web 框架、命令行工具这类通用软件，量化场景没人测过。

![图 1：上方是通用软件工程，执行就能暴露错误；下方是量化工程，补丁跑通、旧测试也通过，却违反了领域不变量](2026-12-15-hf-daily-papers-dec15b/swequant-fig1-silent.png)
*这张图看什么：关键在下方的「Runs Cleanly」和「Silent Failure」同时成立。agent 在开发时只能看到「不报错」，看不到「算错了」。*

**怎么做的**：

1. **选题**：只取 2026 年合并的提交，其中 95.5% 来自 9–12 月，尽量避开预训练数据污染。12 个库覆盖五个方向：组合优化与风险（skfolio 等）、因子与归因（alphalens、pyfolio、qlib 等）、回测与实盘执行、计量经济、随机波动率与 PDE。有三年以上量化经验的从业者过滤掉文档、格式类改动和测试太弱的改动。
2. **隔离判分**：开发容器离线、只读，未来的提交和隐藏测试都删掉。判分在另一个干净容器里跑，补丁必须让 100% 的新测试（修复前失败、修复后应通过）和旧测试都通过才算解出。全部 200 题共 26,847 个测试。
3. **补齐说明**：如果隐藏测试依赖题目没讲清的接口细节，就补进题目描述，避免模型因为「没说清」而失败。
4. **统一框架**：所有模型只有一个 shell 工具，每题最多 50 次调用、20 分钟。

**结果**：

| 指标 | 数值 |
|---|---|
| 最高 Pass@1 | GPT-6.2-Sol 53.5%，GPT-6.2-Astra 53.0%，Claude Opus 5.5 52.0% |
| 最好的开源模型 | DeepSeek-V4.1-Flash 47.5% |
| 单文件 → 多文件题（头部模型） | 约 61% → 约 40%，掉 21 个百分点 |
| 19 个模型合起来解出 | 129/200；71 题谁都没解出 |
| 失败原因：静默的数学、金融或回归错误 | 72.0%（其中 47.3% 是旧测试全过的纯静默错误） |
| 失败原因：语法、导入、类型等普通错误 | 9.7% |

这些数字说明，**模型找对文件已经不是问题**：即使在做错的题上，头部模型改到正确文件的比例也有 96–98%。问题是改了以后算得不对。头部闭源模型的失败里 84–88% 是静默错误，很少用完步数；开源和中档模型则常常步数耗尽（15–56%），还会改太多文件。作者的建议是：对头部模型，加步数、换搜索工具都没用，要靠领域检查，比如守恒检查、无套利边界、资金约束的性质测试。

![图 2：一个所有 19 个模型都做错的例子。按风险算出的仓位超过了 1 万美元资金上限，正确做法是在上限处预留开仓手续费](2026-12-15-hf-daily-papers-dec15b/swequant-fig2-example.png)
*这张图看什么：左边是 agent 的写法，旧测试 13/13 全过、新测试 6 个过 5 个，没有任何报错。但下单 100 单位、加 10 美元手续费，总额 10,010 美元，超过了账户的 1 万美元。右边正确实现下单 99.7 单位。*

**要打折扣的地方**：

- 200 题、12 个库，每个库只有十几道题，按方向拆开后单格样本更小，模型之间差 1–2 个百分点基本是噪声。
- 每个模型每题只跑一次（Pass@1），统一用极简 shell 框架。真实使用时 Claude Code、Codex 这类专用框架的成绩可能不同。
- 失败原因的五分类按 pytest 日志规则自动划分，「静默数学错误」与「题目要求没讲清」之间的边界，仍取决于前面补齐说明那一步做得好不好。
- 数据集要论文被接收后才公开，现在无法复查。

**对我们有什么用**：如果要让 coding agent 写回测、因子或风控代码，「测试全过」不能当作验收标准。这篇给出了一份可以直接抄的检查方向：资金上限、手续费、杠杆口径、时间对齐，这些都应该写成性质测试，而不只是给定输入输出的例子测试。它附录里的真实静默错误案例，也可以拿来做我们自己的 code review 清单。

## 其余论文

**Agent 训练与评测**

- **Dragstrip**：让 agent 把 258 个 OpenMP C++ 程序移植到 CUDA，在 H100 上计时整个程序（含主机计算和数据传输），对比直接移植的版本。15 种「模型 + agent」配置里，前四名通过率 95–97%，但做到 10 倍以上加速的题目只占 29%–59%。Astra 6.2 比 Sol 6.1 少过一题，却有 153 题超过 10 倍，后者只有 74 题。结论是通过率饱和后，该比的是性能覆盖率。
- **Stochastic Rounding**：Thinking Machines 发布的 Inkling 2 Mini（26B）本身是 NVFP4/MXFP8 低精度格式。作者发现，RL 训练用高精度主权重，同步到推理引擎时如果用常规的「就近舍入」，4 位下小幅更新会被全部舍掉，推理用的权重根本没变。改成随机舍入（按距离概率向上或向下取整）后，低精度 RL 在终端任务上追平 16 位训练，推理引擎权重内存少 2.75 倍、解码约快一倍。16 位训练里也有这个问题，只是轻一些：同一批训练好的权重改用随机舍入，泛化收益是就近舍入的 2–3 倍。
- **HighSchoolBench**：从 24 套 9–12 年级考试和竞赛里收了 9,856 道题，保留原题里的图、表、公式，30% 是开放题、26.7% 需要看图。测了 22 个模型，推理模型在选择题上领先，开放题、看图题和要写解题过程的题仍然困难。
- **SciSchema.org**：16 个专家定稿的科研流程 schema，覆盖生物、材料、物理、心理等领域，定义输入、仪器、参数、步骤、测量等字段。先由 LLM 从论文和流程规范里生成候选结构，再由领域专家定稿，适合用来从论文里抽结构化实验信息。

**多模态理解与生成**

- **HiDream Video**：两条线。HiDream-O1-Video 原生生成带同步音频的 5–20 秒 1080p 视频，VBench 总分 89.74 排第一，Artificial Analysis 图生视频榜无音频第四。HiDream-A1 让 coding agent 搭建可执行的环境，修改物体状态、物理参数和行为规则，再用这个持续更新的世界状态引导视频扩散。作者另建了 API World Bench（38 类任务、1,064 段）测物理和因果一致性。技术报告性质，排名都是自报或第三方榜单。
- **LiveSpace**：可穿戴设备和机器人要从连续视频回答「刚才那个东西在哪」。它不训练，边看边用单目几何和检测构建 3D 物体实例的记忆和相机轨迹；提问时先规划需要哪些证据，再检索相关时间窗口和空间记忆，交给冻结的多模态大模型。在 UCS-Bench 和 OVO-S-Bench 上，同一个模型比均匀抽帧准确率更高。
- **Dual Stream Visual Perception**：借鉴人脑视觉的「腹侧通路认东西、背侧通路看运动」，在视频大模型原有的低帧率语义编码器旁边，加一条高帧率的运动编码器，两路沿时间轴交错输入。在通用视频理解、细粒度动作识别和唇读上互相促进。
- **Optio-Audio-Jev**：音频「决策模型」一次前向就输出各选项的校准概率，但以往每个选项要一行固定权重，训练时没见过那么多选项就接近瞎猜。Optio 在每个选项后放一个 `[OPT]` token，用它的隐状态和问题状态做匹配打分。只在最多 13 个选项上训练，ESC-50 的 50 选 1 仍有 86–90% 准确率，旧方法只有 22–24%；219 个选项时仍有 73–81%。代码和模型都开源。
- **OT-Steering**：扩散模型推理时撒多个粒子、按中间奖励淘汰差的，常把「现在分低但有潜力」的粒子丢掉。作者把筛选写成从当前粒子分布到「按奖励加权的目标分布」的最优传输，同时考虑奖励和粒子间的几何距离。在 SDXL、SD3.5、FLUX.1、FLUX.2 上都有提升。
- **Continual Facial Deepfake Detection（CFD-RR）**：新的生成模型不断出现，deepfake 检测器每学一种新伪造就忘掉旧的。CFD-RR 冻结主干，选一组真实人脸作锚点，每张图用「与这些锚点的相似度」来表示，只训一个小分类器。在新建的 HQFD 和已有的 CDDB 上遗忘更少。

**机器人、自动驾驶与科学计算**

- **Track Action Model**：把预训练的视频扩散 3D 点追踪模型改造成操作策略。给一张 RGB-D 图和一句指令，先预测整个场景的 3D 运动，再在任务相关点上读出机器人位姿和夹爪指令。只用合成数据训练，就能零样本迁移到有遮挡、干扰物和倒水的真实任务；给 10 条示范就能学新任务。
- **DIRECT**：文本驱动人形机器人，以往要么「生成动作 + 单独的跟踪策略」，要么模仿教师策略。DIRECT 把去噪 Transformer、闭环动作头和可微世界模型合成一个去噪器，直接在动作空间训练。训练算力比两阶段方法少 1,000 倍以上，能零样本部署到真实 Unitree G1。
- **ReWAM**：自动驾驶的「世界-动作模型」同时预测未来场景和动作。作者在同一架构下比较了 VAE 隐变量、视觉基础模型特征、BEV 特征等九种表示，发现视觉基础模型的表示对规划最有利。只在训练时用未来世界预测做监督、推理时只出动作的变体，navtest 上 91.6 PDMS、59 毫秒，比推理时也生成未来世界快 3.6 倍。
- **How Far Can We Compress?（OpKV）**：视觉导航 agent 的 KV cache 压缩，要决定删哪些、剩下的存几位。作者发现「删掉代价大」的条目不一定「需要高精度」，所以用注意力分数决定删除，用注意力输出的重建误差决定精度。约 18 倍压缩下，三个导航框架保留了原导航成功率的 95.67%–101.97%。
- **Operator Language Model**：Karniadakis 组的 PDE「世界模型」。它从文字描述、稀疏测量或几个例子里识别出是哪个方程，先快速给出近似解，再交给经典数值求解器按识别出的方程修正，误差从百分之几降到最低 10⁻¹¹。覆盖 30 类方程，还用于重建活体小鼠脑脊液流动。
- **Auditing Rank-Based Evaluation**：用模拟样本做秩检验评估模型时，观测点落在模拟样本支撑之外就会被悄悄丢掉。以加州地震预测为例，每天 1 万个参考样本，980 个目标里有 11 个直接无结论；网格加细后无效案例从 1 个涨到 250 个，而这 250 个占了零假设下 216 次拒绝里的 207 次。给出了诊断条件和代码。

## 本期观察

**coding agent 的基准，正从「能不能做对」转向「做得好不好」。** Dragstrip 的前四名通过率都在 95% 以上，但按 10 倍加速比算，差距超过两倍。SWE-Quant 里头部模型几乎都能找到要改的文件，差距在改完之后数值对不对。两篇说的是同一件事：通过率高的地方，测试本身已经不够区分模型，需要性能指标或领域性质测试。

**RL 训练的细节问题被一个个拆出来。** ArtRL 处理的是「题目失去信号」：组内全对或全错就没有梯度，题库再大也会被吃完。Stochastic Rounding 处理的是「更新没传到推理引擎」：主权重在学，4 位推理权重却纹丝不动，常规诊断还看不出来。两者都说明，agentic RL 停涨时，不一定是模型或算法到了极限，也可能是数据管线或权重同步出了问题。

## 留给后续的问题

1. ArtRL 的提升里，有多少来自 Claude Opus 5.5 这个改题者「把知识写进了题目」？如果改题者和被训模型同等规模，还剩多少？
2. SWE-Quant 公开后，给 agent 加一组金融性质测试（资金上限、手续费、无套利）作为工具，静默错误能降多少？
3. 随机舍入的修复如果放到 ArtRL 这类长程 RL 上，低精度训练是否同样追平 16 位？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.22396](https://huggingface.co/papers/2612.22396) | HiDream Video: Advancing Physical and Causal Intelligence from Native Generation to Agentic, Programmable, and Interactive Worlds |
| [2612.22942](https://huggingface.co/papers/2612.22942) | Track Action Model: Repurposing a 3D Point Tracker as a Generalizable Manipulation Policy |
| [2612.18693](https://huggingface.co/papers/2612.18693) | LiveSpace: Online Spatial Memory and Real-Time Reasoning for Streaming Spatial Intelligence |
| [2612.21970](https://huggingface.co/papers/2612.21970) | ArtRL: Adaptively Rewriting Tasks Online for Agentic RL |
| [2612.21946](https://huggingface.co/papers/2612.21946) | SWE-Quant: Benchmarking Coding Agents on Real-World Quantitative Finance Tasks |
| [2612.21036](https://huggingface.co/papers/2612.21036) | Dragstrip: Measuring GPU Optimization by Coding Agents as Pass Rates Approach Saturation |
| [2612.21727](https://huggingface.co/papers/2612.21727) | Dual Stream Visual Perception for High-Frame-Rate Video Understanding |
| [2607.27955](https://huggingface.co/papers/2607.27955) | SciSchema.org: A Multidisciplinary Collection of Schemas for Structured Scientific Process Descriptions |
| [2612.22772](https://huggingface.co/papers/2612.22772) | Direct Text-Driven Humanoid Control as Motion Diffusion |
| [2612.18270](https://huggingface.co/papers/2612.18270) | Continual Facial Deepfake Detection Using Relative Representations |
| [2612.06975](https://huggingface.co/papers/2612.06975) | How Far Can We Compress? On the Limits of KV Caching for Vision-and-Language Navigation |
| [2612.04027](https://huggingface.co/papers/2612.04027) | Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions |
| [2612.22806](https://huggingface.co/papers/2612.22806) | Operator Language Model: a world model of PDEs with the precision of numerical solvers |
| [2612.22746](https://huggingface.co/papers/2612.22746) | ReWAM: A Unified Framework for Representation-Centric Analysis of World-Action Modeling |
| [2612.20086](https://huggingface.co/papers/2612.20086) | HighSchoolBench: Is Your Multimodal LLM Smarter Than a High Schooler? |
| [2612.18291](https://huggingface.co/papers/2612.18291) | Stochastic Rounding Enables End-to-End Low-Precision Asynchronous RL |
| [2612.16641](https://huggingface.co/papers/2612.16641) | OT-Steering: Inference-time Scaling and Steering of Diffusion Models Via Optimal Transport |
| [2612.21959](https://huggingface.co/papers/2612.21959) | Auditing Rank-Based Evaluation with Finite Reference Banks |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二份（12-15 周二 17:41 UTC，systemd `digest-hf-pm` 触发，后缀 `b`）。`runlog check` 为 RUNLOG OK，早班 07:57 已 `done`。
> **读取时刻**：12-15 17:42 UTC，快照 `~/fetch-cache/hf84/`；基线 `~/fetch-cache/hf83/`（12-15 07:58，早班）。

#### 桶读数（id 集合差）

| 桶 | 12-15 07:58 | 12-15 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-11（周五） | 50 | 50 | 0 | 0 |
| 12-12（周六） | 0 | 0 | — | — |
| 12-13（周日） | 0 | 0 | — | — |
| 12-14（周一） | 48 | 48 | 0 | 0 |
| **12-15（周二）** | 27 | **45** | **18** | 0 |
| 12-16 | — | 非列表（日期超上限） | — | — |

#### 抓取前的预测（`hf84/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-15 桶 | 点 45，[30,60] | 45 | 成立 |
| 12-14 桶 | [48,52] | 48 | 成立 |
| 12-11–12-13 桶 | +0–2 | +0 | 成立 |
| A | 点 20，[5,35] | 18 | 成立 |
| 消失 | 0–2 | 0 | 成立 |
| 12-16 桶 | 错误对象/空 | 非列表 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf83` 新出现的 id | 18 |
| B | 窗口里没被 12 月任何 HF digest 引用过的 id | 18 |
| B − A / A − B | | 0 / 0 |

全部 18 篇逐条写入总览表与参考文献。

#### 全文与配图

- ArtRL：HF `.md` 为页面外壳（63,423 字节，`<!doctype html>` 开头），改用 arXiv HTML（保留 MathML `alttext`）。配图为 `<object data>` 引用的 SVG：`2612.21970v1/method_detail.svg`、`main_split_filter.svg`，用 cairosvg 转 PNG（宽 1400，白底）。
- SWE-Quant：HF `.md` 正常（56,761 字节），数字与表格以 arXiv HTML 为准；图取 `2612.21946v1/fig1.png`、`fig2.png`。
- 其余 16 篇只依据 HF API 摘要写作，未读全文。

---

**落盘核验（照抄脚本输出）**：① ids cited 18 not in window []（checked 12-15 17:50 UTC vs snapshot hf84 6 buckets）· ② References label↔title mismatches 0 · ③ figs referenced 4 unresolved [] unreferenced [] · ④ table rows 18 upvote mismatches [] · ⑤ 不在 bib 0 []。入库 18/18（3569 → 3587，逐 id 后台，0 重试）。

</details>
