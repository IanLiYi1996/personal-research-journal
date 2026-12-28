# HF 每日论文 · 12 月 28 日：拦下违规操作后告诉 agent 该怎么改，比只说「不行」多完成约 5 个百分点的任务

> 本份覆盖 12-28（周一）早上进入 Hugging Face Daily Papers 的 12 篇新论文。周六、周日没有新论文。

## 今天看什么

- **给 agent 加护栏，不必牺牲完成率。** [SteerGen](https://huggingface.co/papers/2612.39241) 把业务规则写成可验证的逻辑，每次工具调用前先判断「走了这一步，还能不能合规地做完」。被拒时，它会给出可行的参数或缺少的前置步骤。30 组测试平均，任务完成率从不设护栏的 58% 升到 68%，其中约一半提升来自这份反馈。**做业务 agent 的人最值得读。**
- **一个多模态模型可以边看视频边重建三维，还能回答空间问题。** [One Native MLLM（Uspace）](https://huggingface.co/papers/2612.41456) 直接从 4B 模型的内部状态读出每帧的深度和相机位置，不再外挂三维网络。相机定位与专用流式重建模型 CUT3R 持平，空间问答 VSI-Bench 得 74.2，比次优模型高 7 分。
- **Muon 优化器有一个隐藏的「自动降步长」，把它改成显式控制能降低训练损失。** [Angle-Scheduled Muon](https://huggingface.co/papers/2612.34357) 在 3 亿参数语言模型上把验证损失从 3.009 降到 2.873，每步只多花不到 1% 时间。目前只验证到 3 亿参数。
- **看似无关的数字也会泄露模型的偏好。** [Love an Elephant, Write Larger Numbers](https://huggingface.co/papers/2612.40074) 让模型「喜欢」某种动物，再只让它续写三位数。动物越重，写出的数字越大，相关系数为 0.63–0.69。
- **CAD agent 常把零件连接处做错，而常用指标看不出来。** [Where Ribs Meet Walls](https://huggingface.co/papers/2612.40423) 让 agent 逐个检查连接处，112 个测试零件上的连接错误从 615 处降到 217 处。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [One Native MLLM（Uspace）](https://huggingface.co/papers/2612.41456) | 4B 多模态模型单次读视频流，同时输出深度、相机位姿和空间问答 | 50 |
| 2 | [Angle-Scheduled Muon](https://huggingface.co/papers/2612.34357) | 按权重大小显式规定 Muon 每步的相对步长，语言与图像任务均优于 Muon | 38 |
| 3 | [Speak, Plan, Switch（Talk2Switch）](https://huggingface.co/papers/2612.37610) | 机器人执行中途听到改口，不重置环境直接切换任务的基准与 agent 框架 | 19 |
| 4 | [SteerGen](https://huggingface.co/papers/2612.39241) | 用可判定的时序规则拦截工具调用，并自动给出改正建议 | 11 |
| 5 | [NumericBridge](https://huggingface.co/papers/2612.41334) | 让 agent 诊断并修复大模型在 GPU 与 NPU 间的数值差异 | 11 |
| 6 | [Love an Elephant, Write Larger Numbers](https://huggingface.co/papers/2612.40074) | 模型的隐藏偏好会按语义影响它写出的数字 | 8 |
| 7 | [Obs2Act](https://huggingface.co/papers/2612.40783) | 机器人 agent 同时积累文字经验和可执行的感知工具，三轮后成功率高 40 分 | 6 |
| 8 | [Skydive Duo](https://huggingface.co/papers/2612.27098) | 冻结大模型，只训练不到 1% 的参数接入全双工语音 | 3 |
| 9 | [TRACER](https://huggingface.co/papers/2612.35525) | 量化世界模型时优先修正对后续画面影响最大的缓存通道 | 2 |
| 10 | [UniVA-Skill](https://huggingface.co/papers/2612.37753) | 把视频制作流程写成 99 个技能，付费生成前必须经人批准 | 2 |
| 11 | [HOI-World](https://huggingface.co/papers/2612.40471) | 视频扩散模型联合生成手物交互的画面与四维点云 | 0 |
| 12 | [Where Ribs Meet Walls](https://huggingface.co/papers/2612.40423) | CAD agent 逐个连接处对照扫描数据复查，错误少 65% | 0 |

## 精读 1：拦下违规调用，再告诉 agent 怎么走（SteerGen，伊利诺伊大学厄巴纳-香槟分校，11▲）

**一句话**：SteerGen 用一种「写入后不可改」的规则语言描述业务政策，在每次工具调用前判断是否还能合规收尾，并在拒绝时给出具体改法。30 组「领域 × 模型」平均，完成率从 58.2% 升到 68.1%，已编码的规则零违反。

**它要解决什么问题**：

客服、订票、采购这类 agent 要遵守很多先后规则。论文举的例子是学校设备预订：学生有预算上限，某款笔记本必须搭配金牌保修。

agent 先下单买了笔记本，单看这一步没有超预算。但加上强制保修就超了，这笔交易从下单那一刻起已经没有合规的结局。只检查当前一步的护栏会放行，等发现时已经晚了。

另一个问题是拒绝之后怎么办。多数护栏只回一句「不允许」，模型不知道错在哪，往往重复同一个错误，或者干脆放弃任务。

**怎么做的**：

1. **写规则。** 作者观察到，用户身份、订单价格这类关键数据，在一次交易里写入后就不再变。于是规则语言只允许「一次写入」的变量，再加上描述先后顺序的逻辑。这个限制换来一个保证：对任何规则，都能算出确定答案，不会出现求解器回答「不知道」。
2. **离线建表。** 规则先编译成状态机，再预先算好每个状态下「还能不能合规完成」。
3. **在线拦截。** agent 每提出一次调用，系统查表判断。一整段任务的检查平均不到 5 毫秒。
4. **生成反馈。** 被拒时回答几个问题：换参数行不行？这个操作以后还有可能吗？如果可以，最少先做哪几步？是哪条规则挡住了它？

![图 1：SteerGen 的离线与在线两个阶段](2026-12-28-hf-daily-papers-dec28/steergen-fig1-overview.png)

*这张图看什么：左边是上线前做一次的工作，把规则编译成状态机并建表。右边是运行时：agent 提出调用，菱形处判断「还能否合规完成」，能就执行，不能就走红色路径，把四类反馈送回给 agent。*

**结果**（六个模型的平均任务完成率，%；据原文 Table 1、2 计算）：

| 领域 | 不设护栏（违规率） | DynaGuard | 只拦截、不解释 | SteerGen |
|---|---|---|---|---|
| 航空客服 | 56.0（21.0） | 57.0 | 63.3 | **66.3** |
| 电信客服 | 50.2（32.9） | 30.4 | 52.5 | **57.6** |
| 客舱安全 | 64.6（54.5） | 49.2 | 71.2 | **78.3** |
| 运营采购 | 48.2（56.4） | 21.6 | 55.3 | **61.4** |
| 游戏医院 | 72.1（21.3） | 64.3 | 72.9 | **77.1** |

DynaGuard 是用一个微调过的 8B 模型当裁判的护栏。六个模型是 Qwen3-8B 和五个 GPT 系列模型。

- **拦截和解释各贡献约一半。** 五个领域平均，只拦截把完成率从 58.2% 提到 63.0%，加上反馈再提到 68.1%。
- **小模型更需要解释。** 反馈让 Qwen3-8B 平均多完成 12.6 个百分点，五个 GPT 模型平均只多 3.6 个。
- **让模型当裁判可能帮倒忙。** DynaGuard 在 30 组中有 24 组的完成率低于不设护栏。它也有反馈，但仍会漏掉违规。
- **强模型也有收益。** GPT-5.6 Sol 在电信客服上，最好的对照方法是 64.9%，SteerGen 是 83.3%。原本就很少违规的模型则几乎没有变化。

**要打折扣的地方**：

- 「零违规」是用 SteerGen 自己的规则检查的，只说明已写进规则的部分没有违反。依赖对话内容的判断（如取消理由是否成立）没有编码，仍由模型自己决定。
- 规则由 Claude Code 翻译成逻辑公式，再由人工核对和改错。论文没有报告这一步花多少人力，换一个业务就要重做。
- 主表每个任务只跑一次，每个领域 43–114 个任务。只有六组做了三次重复，这六组的提升都显著。
- 与同类方法 Agent-C 的比较不完全对等。Agent-C 在电信领域的原有规则漏了几条；在另外三个领域，它的求解器对 95% 的查询答不出来，因此没有列入结果。
- 航空领域建反馈表平均每个操作要约 45 分钟（单核），规则常变时这是实际成本。

**对我们有什么用**：设计业务 agent 时，护栏的返回信息应当当作提示词认真写。至少说清三件事：**换什么参数可行、缺哪个前置步骤、是否应该停止重试**。金融场景的额度、适当性、审批顺序也多是「写入后不变」的数据加先后规则，和这套语言的假设比较吻合。即使不用形式化方法，「这一步之后还能不能合规做完」也是一条好的检查标准。

## 精读 2：一个多模态模型，边看视频边重建三维、边回答空间问题（Uspace，华中科技大学与小米，50▲）

**一句话**：Uspace 让多模态大模型在逐帧读视频时，直接从自己的内部状态输出深度图和相机位姿，同时回答空间问题。4B 版本的相机定位追平专用流式重建模型 CUT3R，空间问答在 VSI-Bench 上得 74.2，为参评模型最高。

**它要解决什么问题**：

机器人或眼镜边走边看时，用户可能问：「10 秒后笔记本在我的哪个方向？」回答它既要知道场景的几何结构，也要能理解问题。

现在这两件事由两类模型分别做。三维重建模型能算深度和相机轨迹，但不会回答问题。多模态大模型会回答，却给不出几何，或者要在旁边再跑一个三维网络，每帧都多一份开销。

**怎么做的**：

1. **把相机当作一个 token。** 以 Qwen3.5 为底座，每帧图像后面加一个 `<camera>` token。深度从图像 token 的内部状态解码，相机位姿从这个 token 解码。每帧只处理一次，历史留在缓存里。
2. **提前让帧与帧对上。** 普通视觉编码器逐帧独立处理，还会把相邻小块合并，细节在进入语言模型之前就变粗了。StreamLink 在合并之前插入 4 层注意力，让当前帧对照第一帧、最近 8 帧和历史相机 token。
3. **让模型自己决定何时回答。** 每帧先输出一个状态：没有问题、有问题但证据还不够、可以回答。
4. **几何与语言一起训练。** 数据是 19 万段带深度和位姿的序列，加 100 万条以空间问答为主的样本。训练初期 95% 的 GPU 处理几何，逐步降到 30%。

![图 2：Uspace 的整体结构与 StreamLink](2026-12-28-hf-daily-papers-dec28/uspace-fig2-arch.png)

*这张图看什么：中间是主流程，橙色方块是相机 token，它和图像 token 一起进入 Qwen3.5，顶部三个头分别输出深度、相机和文字。右侧放大了 StreamLink：当前帧去查询一份缓存，里面留着第一帧、最近几帧和所有历史相机 token，更早的图像块则被丢弃。*

![图 4：流式问答案例](2026-12-28-hf-daily-papers-dec28/uspace-fig4-streaming.png)

*这张图看什么：上排用户在第 15 秒问「10 秒后笔记本在哪」。Uspace 的回答概率一直接近 0，到第 25 秒才升到 1，并且答对；对照模型 Stream3D-VLM 在第 19 秒就抢答，答错。点云和橙色轨迹都由 Uspace 自己逐帧重建。*

**结果**（箭头表示越高或越低越好）：

| 指标 | Uspace-4B | 对照 |
|---|---|---|
| 相机位姿 Co3Dv2 AUC ↑ | 75.8 | CUT3R 75.4；离线模型 VGGT 88.4 |
| 视频深度误差 KITTI ↓ | 0.077 | CUT3R 0.111；VGGT 0.052 |
| 空间问答 VSI-Bench ↑ | **74.2** | 次优 Cambrian-P-7B 67.2；底座 Qwen3.5-4B 54.4 |
| 流式问答 Stream3D-Bench ↑ | **67.5** | Stream3D-VLM-4B 56.6 |
| 回答时机准确率 ↑ | **96.1%** | Stream3D-VLM-4B 68.5% |

- **学几何确实帮助空间推理。** 用同样的 100 万条语言样本，只训练语言时 VSI-Bench 是 66.1，加上几何监督后是 74.2。预测出的几何并没有喂回模型，所以收益来自训练过程本身。
- **几何能力会被语言训练冲掉。** 先学几何、再只用语言微调，相机位姿得分只剩 1.6，几乎归零。两者必须同时训练。
- **速度够快。** 单张 H100 上每帧约 31–40 毫秒，比外挂三维网络的 Stream3D-VLM 快 4.7–5.7 倍。
- **通用能力基本保住。** 四项通用测试相对底座的变化在 −1.0 到 +2.5 分之间。

**要打折扣的地方**：

- 和能一次看完全部画面的离线重建模型相比仍有明显差距，相机位姿低约 13 分。
- 视角变化很大时会失败。ETH3D 的一个庭院场景里，相机旋转误差中位数达 76 度，重建结果折叠在一起。
- StreamLink 的收益较窄。它把 Sintel 视频深度误差从 0.380 降到 0.322，但相机位姿只从 74.0 变到 74.4。
- 缓存仍随视频变长而增长，论文的效率测试只到 360 帧。训练用了 64 张 H100，复现成本不低。
- 所有对照模型都由作者自己运行，其中几个模型的答案格式不合要求，用了放宽的解析规则。

**对我们有什么用**：给多模态模型加一个**可测量的中间目标**（这里是深度和位姿），可能比单纯堆问答数据更有效，而且能直接检查模型「看懂」了多少。另一条经验是：新能力要和原有训练混在一起学，分阶段训练容易被后一阶段抹掉。

## 其余论文

### 大模型训练、语音与可解释性

- **[Angle-Scheduled Muon](https://huggingface.co/papers/2612.34357)**（阿里高德）研究 Muon（一种把更新矩阵正交化的优化器）。训练中权重不断变大，每步更新的长度却几乎不变，所以相对步长在悄悄缩小，而且各矩阵缩小的速度不同，在 1.27 亿参数模型上从 47% 到 71% 不等。作者直接规定「更新长度占权重长度的比例」。验证损失在 1.27 亿参数上从 3.202 降到 3.173，在 3 亿参数上从 3.009 降到 2.873。另一个 1.7 亿参数的训练方案中，追平 Muon 最终损失的时间少 27.8%，但训练前期它反而落后。各方法调参预算不同，也没有更大模型的结果，适合先在小规模上试。
- **[Love an Elephant, Write Larger Numbers](https://huggingface.co/papers/2612.40074)**（汉阳大学）研究模型的偏好如何留在无关数据里。作者告诉 Qwen3-4B 和 Llama-3.2-3B 它喜欢 28 种动物之一，再让它续写三位数列表。动物体重的对数与数字大小的相关系数为 0.69 和 0.63。如果偏好是微调进权重的，每种动物仍有独特痕迹，但不再按体重排序。它提示我们：过滤掉关键词，并不等于数据里没有相关信息。
- **[Skydive Duo](https://huggingface.co/papers/2612.27098)**（小鹏）给冻结的大模型接上能同时听和说的语音能力，办法是在各层加入低秩投影。在 27B 和 313B 两个底座上，更新的参数都不到 1%，文字通路完全不变，首次出声延迟 160 毫秒。看点是不损伤原有推理能力。

### Agent 与机器人

- **[Speak, Plan, Switch（Talk2Switch）](https://huggingface.co/papers/2612.37610)**（清华大学）测的是：机器人干到一半，用户口头改主意，它能否从当前状态直接切换任务。SHINE 用多个分工的 agent 共享场景记忆，指挥底层动作模型。加上微调后的执行模型，换任务的成功率比原始 π0.5 高 63.83 个百分点，语音交互成功率比「语音识别 + agent」高 41.19 个百分点。前一个提升同时包含框架和微调两部分贡献。
- **[Obs2Act](https://huggingface.co/papers/2612.40783)**（复旦大学）让机器人 agent 把经验分成两类保存：任务策略写成文字，感知方法写成经过验证的可执行工具。三个真机任务上，三轮后总成功率比只存文字的方法高 40 个百分点，每次成功所摊的 token 少 44.3%。「经验不只写成文字，也写成工具」对通用 agent 同样适用。
- **[NumericBridge](https://huggingface.co/papers/2612.41334)** 处理一个工程难题：同一个大模型从 GPU 迁到 NPU 后，输出和参数更新会变。用户用一句话提出需求，agent 自动配好两边环境、定位原因、修复并起草上游合并请求。社区已记录 1,109 个案例和 279 个验证过的修复。提交到上游的 45 个合并请求中，目前合入 3 个。
- **[UniVA-Skill](https://huggingface.co/papers/2612.37753)** 把视频制作经验写成 99 个技能和 7 条流水线。它的关键约束是：调用生成工具前，内容必须与人批准过的方案版本一致。两个示例共满足 16 项要求中的全部 16 项，直接生成满足 11 项。只有两个示例，效果还不能下结论。
- **[Where Ribs Meet Walls](https://huggingface.co/papers/2612.40423)** 针对由三维扫描反推 CAD 程序的 agent。薄壁零件的整体形状常常是对的，墙与加强筋的连接处却错了，而常用的重叠度指标几乎不变。JunctionAgent 让 agent 逐个连接处对照扫描数据。112 个测试零件上错误少 65%，完全无连接错误的比例从 75% 升到 86%。对照实验显示，起作用的是「逐处复查」这个要求，通用测量工具没有带来可见的提升。

### 视频与四维生成

- **[TRACER](https://huggingface.co/papers/2612.35525)**（南京大学）解决交互式视频世界模型量化后越生成越差的问题。原因是每段画面的缓存只写一次，却被后面反复读取，误差因此逐段累积。TRACER 先测出哪些缓存通道对后续画面影响最大，再把有限的修正能力用在那里。权重 4 位、激活 8 位时，延迟最多降 30.7%，峰值显存降 59.0%。
- **[HOI-World](https://huggingface.co/papers/2612.40471)** 在视频扩散模型上加一条点云分支，同时生成手与物体交互的画面和随时间变化的三维点云。每个点都带有当前位置、首帧位置和手/物标记，因此自带前后对应关系。作者称接触更一致、穿模更少，摘要没有给出数字。

## 本期观察

**告诉 agent「该检查哪里、下一步怎么走」，比只给判定或多给工具更有效。** SteerGen 用同一套规则拦截同样的调用，仅把「不允许」换成具体改法，完成率平均又升约 5 个百分点。JunctionAgent 的对照实验里，通用测量工具没有明显帮助，要求逐个连接处复查才消除了错误。两项工作领域完全不同，指向同一个做法：把反馈写到可以直接行动的程度。

**整体指标正常时，局部可能已经出错。** 薄壁零件的连接错误几乎不改变重叠度；量化世界模型时只看单段画面的重建误差，会漏掉误差在后续画面里的累积；预订任务里，单看下单那一步也完全合规。三个例子都需要换一个检查单位：连接处、跨段影响，或「之后还能不能完成」。

## 留给后续的问题

- SteerGen 的规则由模型翻译、人工核对。如果翻译有错且没被发现，护栏会错拦多少正常操作？
- Uspace 的几何监督收益，在与空间无关的视频理解任务上是否也存在？
- Angle-Scheduled Muon 在 3 亿参数上的优势比 1.27 亿参数更大，这一趋势到数十亿参数还成立吗？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.41456](https://huggingface.co/papers/2612.41456) | One Native MLLM to Unify Streaming Spatial Reasoning and Reconstruction |
| [2612.34357](https://huggingface.co/papers/2612.34357) | Angle-Scheduled Muon: Replacing Implicit Step Decay with an Explicit Schedule |
| [2612.37610](https://huggingface.co/papers/2612.37610) | Speak, Plan, Switch: A Benchmark and Interactive Agent Harness for Acting on Evolving User Intent |
| [2612.39241](https://huggingface.co/papers/2612.39241) | Don't Just Flag Errors, Show Models a Way Forward - SteerGen: Steering LLM agents with data-temporal policies |
| [2612.41334](https://huggingface.co/papers/2612.41334) | NumericBridge: Mitigating Numerical Discrepancies in Existing GPU and NPU Stacks at Scale |
| [2612.40074](https://huggingface.co/papers/2612.40074) | Love an Elephant, Write Larger Numbers: Subliminal Traces Carry the Meaning of a Trait |
| [2612.40783](https://huggingface.co/papers/2612.40783) | Obs2Act: Co-Evolving Reusable Tools and Task Experience from Structured Execution Feedback |
| [2612.27098](https://huggingface.co/papers/2612.27098) | Skydive Duo: Bridge, Don't Swallow -- Differentiable Latent Bridging for Drift-Free Multimodality and Full-Duplex Speech |
| [2612.35525](https://huggingface.co/papers/2612.35525) | TRACER: Temporal Response-Aware Calibration for Error Reduction in Quantized Causal World Models |
| [2612.37753](https://huggingface.co/papers/2612.37753) | UniVA-Skill: A Full-Stack Agent Harness for Video Production Automation |
| [2612.40471](https://huggingface.co/papers/2612.40471) | HOI-World: Joint Video and 4D Geometry Generation for Hand-Object Interaction |
| [2612.40423](https://huggingface.co/papers/2612.40423) | Where Ribs Meet Walls: Junction Evidence for CAD Agents on Partially Scanned Thin-Walled Parts |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-28 07:57 UTC（`date -u`，周一）；`runlog check` 除本任务自身「start 已记、done 未记」外无其他空缺。本份为当日第一份，覆盖 12-27 下午至 12-28 早班。
- 抓取目录 `hf109/`（先在 `/tmp/hf109`，后复制到 `~/fetch-cache/hf109`；旧快照未动）。基线为 `hf108`（12-27 17:42 UTC）。共 16 个桶，全部 HTTP 200。

#### 桶读数

| 桶 | hf108 | hf109（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11、12-14 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21 … 12-25 | 36/54/56/42/42 | 同左 | 0 | 0 |
| 12-26、12-27 | 0 / 0 | 0 / 0（空数组） | — | — |
| 12-28 | 未取 | 12 | 12 | — |

窗口唯一 531 篇；旧 519 篇 upvote 39 涨 / 0 跌 / 480 平，最大涨幅 2612.41291 +11。

#### 抓取前的预测（`hf109/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-28 桶 | 点 14，[5,30] | 12 | 成立 |
| 12-27、12-26 桶 | 点 0，[0,3] | 0 / 0 | 成立 |
| 12-25 桶 | +0 [0,4] | +0 | 成立 |
| 更早的桶 | +0–1；消失 0–1 | +0；消失 0 | 成立 |
| A | 点 14，[5,32] | 12 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf108` 新出现的 id | 12（全部在 12-28 桶） |
| B | 窗口内没被任何 `research-notes/*hf-daily*` 引用过的 id | 12，与 A 相同 |

- 精读全文：2612.39241（259,451 字节）、2612.41456（126,317 字节）的 `huggingface.co/papers/{ID}.md` 均为真全文。SteerGen 的 Table 1、2 在 md 中缺失，数字取自 arXiv HTML 表格。Angle-Scheduled Muon 读了 md 的实验与局限部分和 HTML 表格；其余 9 篇只依据摘要。
- SteerGen 正文写反馈相对「只拦截」平均 +4.81 个百分点，按其 Table 1、2 的 30 组逐项计算是 +5.11；本文领域平均与总平均都用表格数计算。领域平均违规率同样按表格计算。
- 配图取自 HTML 的 `<img src>`：`2612.39241v1/SteerGenOverview.png`、`2612.41456v1/fig2.png`、`2612.41456v1/case_study3.png`。
- 入库：12 个 id 后台逐个跑 `add_paper.py --no-index --delay 0`，间隔 15 秒，全部首次 `added 1`，库 3981→3993 条，最后重建索引。
- 核验（`hf_digest_verify.py`；首次运行②报 4 处，因链接文字用了不在原题中的系统名，改为含原题的写法后重跑）：

```
① ids cited 12 not in window []   [checked 12-28 08:02 UTC vs snapshot ~/fetch-cache/hf109 (16 buckets, mtime 12-28 07:57–12-28 07:58 UTC)]
② References label↔title mismatches 0
③ figs referenced 3 unresolved [] unreferenced []
④ table rows 12 upvote mismatches []   [vs snapshot ~/fetch-cache/hf109 (16 buckets, mtime 12-28 07:57–12-28 07:58 UTC)]
⑤ 正文引用 12 个 id、不在 references.bib 里 0 []
```

</details>
