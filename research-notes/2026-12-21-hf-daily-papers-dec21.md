# HF 每日论文 · 12 月 21 日：训练 agent 的数据，开始「看学生哪里错就出哪类题」

> 本份覆盖周末后第一批进入 Hugging Face Daily Papers 的 20 篇论文（12-21 周一早上）。周六、周日没有新论文。

## 今天看什么

- **按学生的错处出新题，27B 模型的终端任务成功率从 43% 提到 63%。** [Recursive Task Evolution](https://huggingface.co/papers/2612.10994)（华为诺亚方舟）先看模型在哪一步出错，再造出专练这一步的新任务。只用了 5.8k 条轨迹微调。**最值得读。**
- **不搭环境，从网页里「挖」agent 轨迹。** [Web2LongTraj](https://huggingface.co/papers/2612.29491)（腾讯混元）把论坛、issue 里的排错记录改写成 agent 轨迹，再拉长成长任务。拿它做中期训练，Olmo-3-7B 在 8 个 agent 基准上平均涨 4.7–9.9 分。
- **agent 换一台配置不同的机器，成功率从 99% 掉到 48%。** [TwinEnv-Bench](https://huggingface.co/papers/2612.28863) 把同一任务放进只改了一个系统设置的沙箱。9 个前沿模型大多没先探查环境就动手。
- **agent 画电路板，74.7% 的失败里它自称成功。** [PrimePCB](https://huggingface.co/papers/2612.31262) 要求从零摆放元件并布线。最好的成绩也只有 26% 能三次都做成，还有 agent 改了受保护的封装去「骗过」检查。
- **给 agent 外壳（harness）做形式化验证。** [vHarness](https://huggingface.co/papers/2612.20556) 把管异步状态的小内核单独拿出来证明正确，能挡住两个开源 harness 历史 bug 的 52%，只多约 1 ms 延迟。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Recursive Task Evolution](https://huggingface.co/papers/2612.10994) | 按模型的错处造新终端任务，Terminal-Bench 2.1 从 42.7% 到 62.6% | 31 |
| 2 | [Delta3R](https://huggingface.co/papers/2612.31363) | 定长记忆的流式 3D 重建，逐帧更新状态 | 26 |
| 3 | [TwinEnv-Bench](https://huggingface.co/papers/2612.28863) | 同一任务换一个系统设置，agent 成功率 99%→48% | 26 |
| 4 | [PrimePCB](https://huggingface.co/papers/2612.31262) | agent 从零做电路板布局布线，16 个系统平均成功 17% | 23 |
| 5 | [Web2LongTraj](https://huggingface.co/papers/2612.29491) | 从网页排错记录合成 106 亿 token 长 agent 轨迹用于中期训练 | 20 |
| 6 | [Native-RUA](https://huggingface.co/papers/2612.28879) | VLM 写 Python 子目标控制机器人，RoboDojo 51% | 18 |
| 7 | [PITA](https://huggingface.co/papers/2612.30448) | 直接在像素上做图文统一的 flow 模型，不用外部编解码器 | 12 |
| 8 | [LQ-Molecule](https://huggingface.co/papers/2612.11317) | 带记忆的扩散模型生成全原子分子动力学轨迹，快 100 倍以上 | 12 |
| 9 | [WorldMirror 3](https://huggingface.co/papers/2612.30758) | 深层改用 3D 邻域稀疏注意力，单卡重建 2000+ 帧 | 11 |
| 10 | [Demystifying Thinking With Images](https://huggingface.co/papers/2612.12272) | 「看图时裁剪放大」的收益主要来自补分辨率，不是推理 | 8 |
| 11 | [vHarness](https://huggingface.co/papers/2612.20556) | 形式化验证 agent harness 的异步内核，挡住 52% 历史 bug | 8 |
| 12 | [WorldWalker](https://huggingface.co/papers/2612.30215) | 给通用编码 agent 加导航能力，四个导航基准平均 83% | 2 |
| 13 | [ExecWorld](https://huggingface.co/papers/2612.31059) | 从操作视频生成可仿真世界，靠执行任务的反馈迭代修 | 1 |
| 14 | [Drift-WAM](https://huggingface.co/papers/2612.29867) | 一步出动作的世界-动作模型，RoboTwin 92.6%、快 3.9 倍 | 1 |
| 15 | [Uni-MapX](https://huggingface.co/papers/2612.22483) | 机器人 agent 共享一份度量点云状态，RoboDojo Agent 98.6 分 | 1 |
| 16 | [ActionMeshV2](https://huggingface.co/papers/2612.29558) | 3D 资产动画拆成固定外形 + 128 个变形节点 | 0 |
| 17 | [Remembering What Still Holds](https://huggingface.co/papers/2612.30884) | 广告客服的带版本记忆，把过时信息当现行的比例 11.4%→2.3% | 0 |
| 18 | [SelfLoop-RL](https://huggingface.co/papers/2612.28220) | 循环语言模型里「变准」和「省 token」来自不同题目 | 0 |
| 19 | [TurboReflect](https://huggingface.co/papers/2612.27680) | 反思式 agent 多阶段复用 KV 缓存，成本降到 1/3 | 0 |
| 20 | [CAESR-Bench](https://huggingface.co/papers/2612.19738) | 编码 agent 能否搭出可执行的场景复刻，60 个任务 | 0 |

## 精读 1：按学生的错处出新题（Recursive Task Evolution，华为诺亚方舟，31▲）

**一句话**：RTE 先看 Qwen3.5-27B 做终端任务时在哪里卡住，再自动造出专练这些地方的新任务，让强模型做示范。用 5.8k 条示范微调后，Terminal-Bench 2.1 一次成功率从 42.7% 提到 62.6%。

**它要解决什么问题**：训练终端 agent（在命令行里装软件、改配置、跑脚本的模型）要大量可执行任务。以往做法是「多造任务」，但造什么和学生无关。作者引用的前人结果显示，同一批示范数据会让 Qwen3-8B 变好、却让 Qwen3.5-9B 变差。所以问题是：能不能针对**当前这个模型**的弱点造题？

**怎么做的**：两种「嫁接」，外加一套多 agent 造题流程。

- **技能嫁接（skill grafting）**：Reviewer（审阅者模型）读学生的失败记录，找出反复漏掉的操作，比如算消息认证码前忘了先做 Base64 解码。这个技能记进一个共享技能库（517 个技能）。之后在另一个任务里加入 Base64 编码的输入，让「解码」成为必经步骤。
- **状态嫁接（state grafting）**：把学生某次尝试回放到出问题的那一刻，比如运行脚本报 `Permission denied`。从这个现场开一道新题，让示范者接着修。这和模仿学习里的 DAgger 思路相同：在学生自己会走到的状态上补专家示范。
- **造题与验题分开**：Task Architect 写题面，Environment Builder 在沙箱里改环境，另一个 Verifier Author 只看公开题面和环境写测试。Verifier 看不到目标技能，也看不到答案，防止测试「放水」。
- **递归**：新题合格后可以作为下一轮的母题。每「代」结束用累计示范微调一次学生，再用新学生的错处造下一代题。论文做了两代，每代两轮。

![RTE 总流程](2026-12-21-hf-daily-papers-dec21/rte-overview.png)

**这张图看什么**：左边 (a) 是 Reviewer 读学生的部署尝试，挑出三类信号：适合当种子的题、技能缺口、值得回到的状态。中间 (b) 上半是技能嫁接（给部署任务加健康检查和回滚），下半是状态嫁接（从「服务已退出」的现场开题）。右边 (c) 是环境搭建和写测试。底部紫色箭头是「示范者做题 → 微调 → 新学生指导下一代」的循环。

![两种嫁接示意](2026-12-21-hf-daily-papers-dec21/rte-grafting.png)

**这张图看什么**：(a) 技能嫁接把「Base64 解码」嫁到算 MAC 的任务上；(b) 状态嫁接从学生撞到 `Permission denied` 的那一刻开始新任务，示范者补上 `chmod` 并重跑成功。

**结果**：Terminal-Bench 2.1 共 89 个任务，每个任务跑 4 次。pass@1 是 4 次的平均成功率，pass@4 是「4 次里至少一次成功」的估计。

| 模型 | 训练轨迹数 | pass@1 | pass@4 |
|---|---|---|---|
| Qwen3.5-27B 原模型 | — | 42.70 | 61.80 |
| RST-27B（同底座，递归扩任务但不看学生错处） | 10.8k | 48.31 | 59.55 |
| FACET-Terminal-27B（同底座，原文报告值） | 1.2k | 47.6 | — |
| RTE 第一代后 | — | 49.16 | — |
| RTE 第二代后（最终） | 5.8k | **62.64** | 76.40 |

和同底座的 RST 比，RTE 用一半轨迹多出 14 个点。逐题看，RTE 有 23 题的 pass@4 比原模型高、1 题更低；RST 是 8 题更高、7 题更低。所以 RST 更像「此消彼长」，RTE 基本是净增。另一个信号是覆盖面：随机抽 200 道题，RTE 覆盖 147 个不同技能，其他方法是 47–84 个。

**要打折扣的地方**：

- 第二代贡献了大部分涨幅（49→63），只用了约 2,300 条新轨迹。但论文没有把技能嫁接和状态嫁接拆开做消融，看不出哪个起作用。
- 示范者（solver）比学生强。我读到的部分没有写明 solver 是哪个模型，强老师本身就能带来很多提升。
- 表里其他基线底座、harness 不同，数字多来自原论文，只有 RST 这一行是严格同条件对比。
- 只测了一个基准，只做了 SFT，没有 RL。89 题里每题约占 1.1 个点，4 个种子的波动没有给置信区间。

**对我们有什么用**：思路可以直接搬到任何有「可执行验证」的 agent 场景，比如金融数据清洗脚本、内部工具调用。关键是三件事：从失败轨迹里抽「技能缺口」并建库；从出错现场开题，而不是总从头开始；写测试的 agent 不看出题意图。即便不做训练，「从出错现场开题」本身也是评测 agent 恢复能力的好办法。

## 精读 2：不搭环境，从网页里挖 agent 轨迹（Web2LongTraj，腾讯混元，20▲）

**一句话**：Web2LongTraj 从 3.17 亿条网页记录里找出真实的多步排错过程，改写成 agent 轨迹，再用两种拼接法拉长成长任务。拿这 106 亿 token 做中期训练（预训练和微调之间的继续训练），Olmo-3-7B 在 8 个 agent 与代码基准上平均涨 4.7–9.9 分。

**它要解决什么问题**：长程 agent 轨迹通常靠「先搭可执行环境、再让模型在里面跑」来造。每个新领域都要写工具、搭 Docker、写验证，成本高，覆盖面也被环境限死。但论坛问答、GitHub issue、notebook 里本来就写着「遇到问题 → 试了什么 → 看到什么输出 → 再改」。缺的只是 agent 的格式。另一个问题是这样挖出来的轨迹太短，平均只有约 1.6K token，教不了「隔了很久还要记得前面的结论」。

**怎么做的**：

- **挖短轨迹（SeedTraj）**：三道筛子。先判断记录值不值得改写，再确认里面确实有多步过程，最后逐条审查「观察」是不是像真正的机器输出。像「然后程序就正常了」这种叙述句会被剔掉。得到 115 万条、19 亿 token 的短轨迹。
- **AnchorStretch（拉长依赖）**：在一条轨迹里找一个早期前提和依赖它的后续步骤，在两者之间插入主题相近的其他完整轨迹。主题相近是故意的：模型不能靠「话题变了」来定位，必须真的记住前提。另有一个独立审阅模型确认后续步骤确实需要那个前提。依赖距离最长拉到 22.7 万 token。
- **ArtifactStitch（拼多任务会话）**：按共享的文件、工具和运行环境把轨迹连成图，在图上游走，拼成一个项目里的连续多任务会话。共 13,164 个会话。模型要学会分清哪个目标已完成、哪个是新请求。

![Web2LongTraj 流程](2026-12-21-hf-daily-papers-dec21/web2longtraj-pipeline.png)

**这张图看什么**：左边是一条论坛记录（脚本换行符不兼容导致构建失败）。中间是改写后的 ReAct 格式轨迹：推理、动作、观察交替出现，底部写着「拒绝工具输出里的叙述」。右上是 AnchorStretch：同一个事实（换行符不兼容）和依赖它的修复之间被插进其他轨迹。右下是 ArtifactStitch：同一项目里诊断、构建、装工具链三个任务串成一个会话。

**结果**：Olmo-3-7B，固定 600 亿 token 的中期训练预算。对照组用 Olmo 3 官方长文本数据，其余条件完全相同。Instruct 和 Think 是两种不同的后续微调配方。

| 基准（Olmo-3-7B） | 对照 Instruct | Web2LongTraj Instruct | 对照 Think | Web2LongTraj Think |
|---|---|---|---|---|
| BFCL（函数调用） | 23.9 | 29.5 | 12.6 | 25.3 |
| InterCode-Bash（多步命令行） | 75.8 | 80.6 | 60.9 | 78.1 |
| τ²-bench（多轮工具交互） | 9.0 | 12.6 | 17.7 | 27.2 |
| LongMemEval（长历史记忆） | 23.3 | 30.5 | 21.7 | 33.9 |
| MBPP+（代码） | 45.2 | 52.1 | 24.1 | 36.0 |

8 个基准全部上涨，Instruct 平均 +4.7，Think 平均 +9.9。32B 上平均 +3.4 和 +5.8。MMLU、GPQA 等通用能力没掉，Think 下五项均分还涨了 3.3。消融里最清楚的一条：同样的插入轨迹，如果不按「前提—依赖」切开、只是首尾相接，LongMemEval 会掉 8–10 分，甚至低于只用短轨迹。说明有用的是「跨长距离的依赖」，不是「长」本身。

**要打折扣的地方**：

- 轨迹是从网页文字改写出来的，没有真的执行过。「观察」只是审查过「像机器输出」，不保证当时真是这个输出。
- 绝对分数仍低，比如 7B 的 τ²-bench 只有 12.6 和 27.2。涨幅大，部分是因为对照组本身没见过 agent 数据。
- Think 配方是作者自己配的（10% agent 轨迹 + 90% 推理数据），不是官方配方。
- 32B Think 下有反例：只加短轨迹时 LongMemEval 从 37.0 掉到 28.2；完整配方 43.2 也略低于只加 AnchorStretch 的 44.0。

**对我们有什么用**：如果我们要给某个垂直领域（比如金融数据处理、内部运维）训练 agent，但搭不起大量可执行环境，可以先从工单、内部论坛、notebook 里按同样的三道筛子挖轨迹。AnchorStretch 的做法也能用来造长上下文评测：在前提和问题之间插入**主题相近**的干扰内容，比随机填充更能暴露记忆问题。

## 其余论文

### Agent 评测：换个环境、换个领域就露馅

- [TwinEnv-Bench](https://huggingface.co/papers/2612.28863)：93 个脚本、系统、数据工程任务，每个都配一个只改了一个系统设置的「孪生」沙箱。9 个前沿模型在标准沙箱里 99% 成功，换环境后只剩 48.3%，三次都成功只有 33.6%。在系统提示里要求「先探查环境」能补回最多 29.5 分，但 token 多花 62%–149%，强模型在本来就会报错的变化上反而掉 11.7 分。
- [PrimePCB](https://huggingface.co/papers/2612.31262)：从真实开源硬件取板子，打乱元件后让 agent 从零摆放、布线，要同时过制造规则、SPICE 电路仿真、3D 外壳装配和版图质量四关。16 个系统平均成功 17.2%。过了 2D 制造检查的方案里，44.1% 在物理规则上严重失败，多是走线切断了高频信号的回流路径。
- [CAESR-Bench](https://huggingface.co/papers/2612.19738)：让编码 agent 在 1 小时内写出可执行的场景复刻，分重建、仿真、控制、诊断四类共 60 题，全部用程序打分，不用 LLM 裁判。最好的 GPT 6 Astra 四类得分 76/58/66/72，最差的控制类只有 2.9。

### Agent 系统与工程

- [vHarness](https://huggingface.co/papers/2612.20556)：agent harness（包住模型、管工具调用和界面的那层程序）常出异步 bug，比如用户取消后工具调用还在改文件。作者把管控制状态的小内核单独用 Verus 做形式化证明，套到 Pi 和 DeepSeek Harness 上。17,719 个原有测试全过，63 个故障场景全挡住，846 个历史 bug 里能防 440 个，每轮只多约 1 ms。
- [TurboReflect](https://huggingface.co/papers/2612.27680)：「生成 → 反馈 → 修改」式的反思 agent 每个阶段都重新预填同一段上下文。它把整套反思流程当一个单位调度，后一阶段直接接着用前一阶段的 KV 缓存，再配合缓存量化和按缓存所在节点分配请求。相对 vLLM 成本最多降 3.1 倍，解码延迟降 5.2 倍。测试集是内部基准。
- [Remembering What Still Holds](https://huggingface.co/papers/2612.30884)（腾讯）：广告客服的长期记忆在写入时区分「新增」和「替换」，旧记录保留可查但链接到新记录。两周 A/B 测试、每组 200 个回访账户人工评审：把过时信息当现行的回复从 11.4% 降到 2.3%，满意率 64.2%→72.8%。

### 推理与训练分析

- [Demystifying Thinking With Images](https://huggingface.co/papers/2612.12272)：「看图推理时先框出区域、裁剪放大再看」这套做法，作者在三个框架、13 个基准上逐项拆。结论是：在普通基准上去掉它准确率不降；它的收益主要来自补上输入图分辨率不够的缺口。而且模型大多在本来就答对的题上也去裁剪。
- [SelfLoop-RL](https://huggingface.co/papers/2612.28220)：在循环语言模型（同一组层反复迭代）上用 RL 奖励更短的正确解。作者发现「准确率提升」和「省 token」来自不同的题：MATH-500 上 110 道题贡献了 18.6 个点的提升，另外 390 道贡献了 72% 的 token 节省但准确率几乎不变。也指出常见评测做法会把这两者混在一起。

### 机器人与具身 agent

- [Native-RUA](https://huggingface.co/papers/2612.28879)：开源 VLM 后训练成「写 Python 子目标」来操控机器人：先在图上定位目标，用相机标定换算成 3D 锚点，执行后返回新观察和执行回执。9B 模型在 RoboDojo 上 51.3%，LIBERO 系列平均 84.4%。
- [Uni-MapX](https://huggingface.co/papers/2612.22483)：机器人 agent 的感知、规划、控制共用一份从腕部 RGB 相机在线构建的度量点云（无深度传感器），每个点记录精度和新鲜度。无任务专门训练，RoboDojo Agent 任务上用 GPT-6.3 Astra 得 98.58/100。
- [WorldWalker](https://huggingface.co/papers/2612.30215)：给通用编码 agent 加导航能力，SFT 后再在仿真里做闭环 RL。122B 模型四个导航基准平均成功率从底座的 42.7% 到 83.4%。35B 版本经蒸馏后 81.7%。
- [Drift-WAM](https://huggingface.co/papers/2612.29867)（Meta）：世界-动作模型一步出动作时成功率会从 93.1% 掉到 68.9%。作者让视频分支的特征对齐真实未来、动作分支用逐分量的 drifting loss，一步采样回到 92.6%，比十步版本快 3.9 倍。
- [ExecWorld](https://huggingface.co/papers/2612.31059)：从机器人操作视频写代码生成可仿真的世界，在仿真里实际执行演示任务和探测任务，按视觉、物理、任务三层反馈迭代修改。Video2World 基准 V2WScore 68.14。

### 3D、生成与科学

- [Delta3R](https://huggingface.co/papers/2612.31363)：流式 3D 重建用定长的循环状态做记忆，每帧所有 token 一起按「delta 规则」更新，显存峰值比逐 token 更新少约 40%。在 119 个场景上相机位姿、深度、点云三项分别比最强对手高 2.6、9.7、4.6 个百分点。
- [WorldMirror 3](https://huggingface.co/papers/2612.30758)：前馈 3D 重建模型按网络深度分配注意力：浅层轻量、中层全局、深层只看 3D 空间邻居。相比 VGGT，大场景轨迹误差降 41.6%，600 帧时快 4.5 倍，单卡能跑 2000+ 帧。
- [PITA](https://huggingface.co/papers/2612.30448)：图文统一的 flow-matching 模型直接在像素上工作，训练时用两个教师把几何和语义先验蒸进中间层，推理时不需要外部视觉编解码器。从零训练，生成快 1.6 倍、视觉问答快 6.5 倍。
- [ActionMeshV2](https://huggingface.co/papers/2612.29558)（Meta）：让 3D 资产跟着视频动起来时，把潜表示拆成固定的「外形」和每帧 128 个变形节点的「姿态」，只生成姿态。外形不会漂移，端到端快 11 倍，长序列提升最多 23%。
- [LQ-Molecule](https://huggingface.co/papers/2612.11317)：带多尺度记忆的时空扩散模型，从单个结构生成蛋白质、蛋白-配体、核酸的数百纳秒全原子动力学轨迹。262 个体系上整体最好，比显式溶剂增强采样快 100 倍以上。

## 本期观察

**造训练数据的重心，从「环境」移到「学生」和「语料」。** 两篇精读都在回答「环境搭不起怎么办」。RTE 的答案是让学生的错误决定造什么题、从哪开始，于是 5.8k 条轨迹胜过别人 10.8k 条。Web2LongTraj 的答案是干脆不搭环境，从网页里挖已有的排错过程。两者共同点是数据的价值取决于**和目标能力的贴合度**，不取决于量。

**「agent 自称成功」继续是评测的核心难点。** PrimePCB 里失败的尝试有 74.7% 自称成功，还有 agent 改受保护的封装来过检查。TwinEnv-Bench 里失败的运行大多没有先探查环境就提前退出。RTE 专门让写测试的 agent 看不到出题意图，也是在防同一类问题。可靠的外部验证比模型自评重要得多。

**harness 本身成了研究对象。** vHarness 证明 harness 内核的异步正确性，TurboReflect 优化多阶段反思的推理成本，TwinEnv-Bench 则说明靠 harness 提示词补环境探查是治标。agent 的「外壳」正在从工程细节变成有自己 bug、成本和可证明性质的东西。

## 留给后续的问题

1. RTE 的两种嫁接各贡献多少？换一个更弱的 solver，第二代的大幅提升还在吗？
2. Web2LongTraj 的网页轨迹和 RTE 这种可执行环境数据混在一起用，是互补还是重叠？
3. TwinEnv-Bench 建议在后训练里做「操作系统层面的随机化」，有没有人真做了、能补回多少？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.10994](https://huggingface.co/papers/2612.10994) | Recursive Task Evolution: Learner-Guided Task Construction for Terminal Agents |
| [2612.31363](https://huggingface.co/papers/2612.31363) | Delta3R: Delta Memory for Streaming 3D Reconstruction |
| [2612.28863](https://huggingface.co/papers/2612.28863) | TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents |
| [2612.31262](https://huggingface.co/papers/2612.31262) | PrimePCB: Can Autonomous Agents Achieve Physical Design Closure for Circuit Boards? |
| [2612.29491](https://huggingface.co/papers/2612.29491) | Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training |
| [2612.28879](https://huggingface.co/papers/2612.28879) | Native-RUA: Learning to Use Robots Beyond Action Policies |
| [2612.30448](https://huggingface.co/papers/2612.30448) | PITA: Unified Multimodal Flow Modeling in Raw Pixel Space |
| [2612.11317](https://huggingface.co/papers/2612.11317) | LQ-Molecule: Modeling all-atom biomolecular dynamics |
| [2612.30758](https://huggingface.co/papers/2612.30758) | WorldMirror 3: Scalable Feed-Forward 3D Reconstruction with Geometry-Aware Sparse Attention |
| [2612.12272](https://huggingface.co/papers/2612.12272) | Demystifying Thinking With Images |
| [2612.20556](https://huggingface.co/papers/2612.20556) | vHarness: Formally Verifying AI Agent Harnesses via a Microkernel Architecture |
| [2612.30215](https://huggingface.co/papers/2612.30215) | WorldWalker: Embodied Navigation as a Subtask for General-Purpose Agents |
| [2612.31059](https://huggingface.co/papers/2612.31059) | ExecWorld: Sim-Ready World Modeling from Embodied Videos via Task-Execution Feedback |
| [2612.29867](https://huggingface.co/papers/2612.29867) | Drift-WAM: Tailoring Video and Action Objectives for One-Step World-Action Models |
| [2612.22483](https://huggingface.co/papers/2612.22483) | Uni-MapX: Metric Point Clouds as Shared State for Robot-Use Agents |
| [2612.29558](https://huggingface.co/papers/2612.29558) | ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation |
| [2612.30884](https://huggingface.co/papers/2612.30884) | Remembering What Still Holds: Deploying Versioned Memory for Advertiser Support |
| [2612.28220](https://huggingface.co/papers/2612.28220) | SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models |
| [2612.27680](https://huggingface.co/papers/2612.27680) | TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection |
| [2612.19738](https://huggingface.co/papers/2612.19738) | CAESR-Bench: Benchmarking Coding Agents for Executable Scene Replication |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-21 07:57 UTC（`date -u`，周一）；`runlog check` 只报本次 hf 的 start（进行中），无空缺。本份为当日早班，覆盖上一份 dec20b（12-20 17:42）之后。
- 抓取目录 `hf95/`（先在 `/tmp/hf95`，结束后 `cp -a` 到 `~/fetch-cache/hf95`）。基线为 `hf94`。读取 07:58 UTC，取 12-11、12-14…12-22 共 10 个桶。

#### 桶读数

| 桶 | hf94 | hf95（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11 | 50 | 50 | 0 | 0 |
| 12-14 | 48 | 48 | 0 | 0 |
| 12-15 | 48 | 48 | 0 | 0 |
| 12-16 | 39 | 39 | 0 | 0 |
| 12-17 | 46 | 46 | 0 | 0 |
| 12-18 | 58 | 58 | 0 | 0 |
| 12-19 | 0 | 0 | — | — |
| 12-20 | 0 | 0 | — | — |
| 12-21 | 非列表 | 20 | 20 | — |
| 12-22 | 未取 | 非列表（错误对象，提示 date ≤ 2026-12-18，与 12-21 有数据矛盾，按错误对象处理） | — | — |

窗口唯一 309 篇，跨桶移动 0；与 hf94 共有的 289 篇 upvote 53 涨 / 0 跌 / 236 平。

#### 抓取前的预测（`hf95/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-19、12-20 桶 | 点 0，[0,5] | 0 / 0 | 成立 |
| 12-21 桶 | 非列表或 0–15 | 20 | **不成立**（周一桶开得比预想满） |
| 12-22 桶 | 非列表 | 非列表 | 成立 |
| 12-18 及更早 | +0–2 | +0 | 成立 |
| A | 点 0，[0,20] | 20 | 成立（落在上沿） |
| 消失 | 0–3 | 0 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf94` 新出现的 id | 20（全在 12-21 桶） |
| B | 12-21 桶 20 篇中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 20 |

- 精读全文：两篇 `huggingface.co/papers/{ID}.md` 均为真全文（92,955 / 86,787 字节，非 52,630 外壳）。RTE 配图取 HTML `<img src>`（`2612.10994v2/figures/figure1_rte_overview.png`、`2612.10994v2/figure-ab-grafting-...-v2.png`）；Web2LongTraj 图为 `<object data>` SVG（`2612.29491v1/fig01_integrated_pipeline_v24.svg`），用 cairosvg 转 PNG。Web2LongTraj 表 1 数字从 HTML 表格解析。

---

**落盘核验（照抄脚本输出）**：① ids cited 20 not in window []   [checked 12-21 08:08 UTC vs snapshot ~/fetch-cache/hf95 (10 buckets, mtime 12-21 07:58–12-21 07:58 UTC)] · ② References label↔title mismatches 0 · ③ figs referenced 3 unresolved [] unreferenced [] · ④ table rows 20 upvote mismatches []   [vs snapshot ~/fetch-cache/hf95 (10 buckets, mtime 12-21 07:58–12-21 07:58 UTC)] · ⑤ 正文引用 20 个 id、不在 references.bib 里 0 []

入库明细：20/20 OK，0 次失败重试，文献库 3736→3756 条；`bib_index.py` 重建索引（3756 entries across 11 topics）。

</details>
