# HF 每日论文 · 11 月 25–26 日：训练 coding agent 时，「从未解出」的题 74% 其实是标错了

> 本份覆盖 Hugging Face Daily Papers 11-23 至 11-26 的论文（11-25 当天新回填的 8 篇 + 11-26 首批 35 篇 + 前几天未写过的论文），共 41 篇。上一份见 [[2026-11-25-hf-daily-papers-nov25b]]。

## 今天看什么

- **训练 coding agent 的奖励标签错得比想象多。** [SWE-Gym 数据研究](https://huggingface.co/papers/2611.30207) 发现：基础模型「从未解出」的任务里，74% 带着一个会拒绝正确修复的测试。按通过率过滤难题，主要过滤掉的是坏标签，而真正把训练带偏的坏标签反而留下了。**最值得读。**
- **循环 Transformer 同一天出了三篇，诊断一致。** 三个互不相关的团队都认为：每一轮只通过一条残差流把信息传给下一轮，是性能瓶颈。[Mixture-of-Loops Transformer（MoLT）](https://huggingface.co/papers/2611.34923) 让后一轮直接读前几轮的 KV，在 1 亿参数规模上把推理延迟压回到和不循环的模型差不多。
- **模型对自己的估计偏乐观。** [OWE-Bench](https://huggingface.co/papers/2611.30017) 里每个模型在隐藏测试上比在自测题上低 18 分，而模型自己预估时平均高估 21 分。[RUIBench](https://huggingface.co/papers/2611.31115) 也发现机器人 agent 经常在明显失败时宣布成功。
- **蒸馏不需要老师的推理过程。** [CoT-Proxy](https://huggingface.co/papers/2611.33148) 只用闭源模型的动作和 API 返回的推理摘要，就把 4B 学生在 AppWorld 上从 7% 提到 48%。「隐藏思维链就能防蒸馏」这条防线要重新估计。
- **放一面镜子，所有机器人策略都掉分。** [Mirror Test](https://huggingface.co/papers/2611.33010) 不改任务，只在场景里加一面镜子，五类策略平均掉 10.8–56.7 个百分点。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [PyRUA-Dex](https://huggingface.co/papers/2611.33144) | 多个 coding agent 写程序完成灵巧双手操作，无需示范 | 39 |
| 2 | [Sage-Med](https://huggingface.co/papers/2611.34575) | 35B 医疗多模态模型，先承认现有医疗模型视觉偏弱 | 35 |
| 3 | [镜子测试](https://huggingface.co/papers/2611.33010) | 场景里加一面镜子，机器人策略全线掉分 | 32 |
| 4 | [VibeVideoAgent](https://huggingface.co/papers/2611.34237) | 用代码生成视频时，让 agent 看渲染结果再修 | 30 |
| 5 | [MemOnce](https://huggingface.co/papers/2611.27973) | 只缓存少量末层隐状态当记忆，1M 上下文下省显存提吞吐 | 30 |
| 6 | [Plan4D](https://huggingface.co/papers/2611.26516) | 同时预测画面和 4D 几何的可规划世界模型 | 30 |
| 7 | [LingSante MedGuard](https://huggingface.co/papers/2611.25509) | 医疗内容审核：核对临床主张与证据 | 30 |
| 8 | [世界模型即隐动作模型](https://huggingface.co/papers/2611.30898) | 直接从预训练视频 DiT 里取隐动作 | 28 |
| 9 | [无视频的视频编辑](https://huggingface.co/papers/2611.34941) | 不用视频数据扩展视频编辑能力 | 27 |
| 10 | [Mixture-of-Loops Transformer（MoLT）](https://huggingface.co/papers/2611.34923) | 循环 Transformer 跨轮读 KV，质量更好、延迟不涨 | 26 |
| 11 | [Reading the Unreadable](https://huggingface.co/papers/2611.15449) | 含文字图像的超分辨率需要推理 | 26 |
| 12 | [LoopRes](https://huggingface.co/papers/2611.31094) | 给已训练好的 LLM 加循环，每轮直接读前几轮输出 | 23 |
| 13 | [Qwen-Image-HD](https://huggingface.co/papers/2611.32736) | 自回归扩散做高清图像生成 | 22 |
| 14 | [RUIBench](https://huggingface.co/papers/2611.31115) | 只换机器人操作接口，同一 agent 成功率 45%→81% | 22 |
| 15 | [ThinkMorph-SSL](https://huggingface.co/papers/2611.32183) | 用自监督预训练任务扩展图文交错推理 | 21 |
| 16 | [KMed-31B](https://huggingface.co/papers/2611.28719) | 医疗任务按反馈类型分四类各自训练再合并 | 21 |
| 17 | [少量交互蒸馏视觉 agent](https://huggingface.co/papers/2611.28618) | 4 条轨迹补回 4B 与 27B 老师 90% 以上的差距 | 21 |
| 18 | [Beam](https://huggingface.co/papers/2611.26358) | 501B 总参数 MoE，RL 算力加大仍在涨 | 21 |
| 19 | [DyLoMo-DiT](https://huggingface.co/papers/2611.30844) | 扩散 Transformer 里循环中间层、省下参数给专家 | 20 |
| 20 | [ViDiHand2](https://huggingface.co/papers/2611.30597) | 视频扩散先验 + 手部几何做 3D 手部动作重建 | 20 |
| 21 | [SWE-Gym 数据研究](https://huggingface.co/papers/2611.30207) | coding agent 的奖励标签大量出错，清洗后训练更好 | 19 |
| 22 | [DiLE](https://huggingface.co/papers/2611.25419) | 通用多模态嵌入的判别式隐空间学习 | 19 |
| 23 | [Open Vision Banana](https://huggingface.co/papers/2611.28489) | 在 RGB 空间里用生成统一视觉感知任务 | 18 |
| 24 | [UUBench](https://huggingface.co/papers/2611.30157) | 全双工多模态交互中理解「没说出口的需求」 | 17 |
| 25 | [单 Transformer 隐扩散](https://huggingface.co/papers/2611.29064) | 编码、生成、解码折进一个 DiT | 17 |
| 26 | [RoboEvo²](https://huggingface.co/papers/2611.34675) | 机器人的工具链与策略交替互相改进 | 8 |
| 27 | [TT-RSI](https://huggingface.co/papers/2611.30965) | 测试时每轮参考上一份完整解来重解，替代自一致性 | 6 |
| 28 | [SEEK](https://huggingface.co/papers/2611.33915) | 机器人跨任务保留「执行知识」而非回放动作 | 10 |
| 29 | [Steerable by Design](https://huggingface.co/papers/2611.32199) | 从预训练起把「指令」和「数据」分成两个通道 | 6 |
| 30 | [CoT-Proxy](https://huggingface.co/papers/2611.33148) | 蒸馏长程 agent 只学老师动作，不学推理过程 | 14 |
| 31 | [SpecEngineeringBench](https://huggingface.co/papers/2611.32973) | 不给 issue 和测试，让 agent 自己决定测什么 | 13 |
| 32 | [WeightCode](https://huggingface.co/papers/2611.25476) | 让 LM 写程序直接改另一个网络的权重 | 14 |
| 33 | [Self-WSP](https://huggingface.co/papers/2611.28833) | 让小模型读并改自己的权重，数学分大涨但原因不明 | 13 |
| 34 | [OWE-Bench](https://huggingface.co/papers/2611.30017) | 26 个长程真实工程任务，隐藏测试比自测低 18 分 | 1 |
| 35 | [NOPO（负例策略优化）](https://huggingface.co/papers/2611.17287) | 只有「失败」可信时，只用负例做策略优化 | 0 |
| 36 | [CONCOR](https://huggingface.co/papers/2611.30460) | 评测对比解码去幻觉，不只看最终分数 | 2 |
| 37 | [EgoUseBench](https://huggingface.co/papers/2611.34466) | 智能眼镜第一人称场景下的 computer-use 评测 | 9 |
| 38 | [Coding4Games](https://huggingface.co/papers/2611.31974) | 让 coding agent 写出能独立玩游戏的程序 | 13 |
| 39 | [ROAM-Bench](https://huggingface.co/papers/2611.33143) | 具身主动空间智能评测，用仿真状态独立核对 | 10 |
| 40 | [Model Carving](https://huggingface.co/papers/2611.27962) | 给每个子层加门，让训练自己删组件 | 1 |
| 41 | [Beyond the Happy Path](https://huggingface.co/papers/2611.33925) | 世界模型几乎不比「复制第一帧」好，用仿真失败数据补 | 7 |

## 精读 1：训练 coding agent 的奖励标签，「从未解出」大多是「标错了」（What Makes Good Data for Training Coding Agents? A Systematic Study on SWE-Gym，AMD / U. Michigan / Tulane 等，19▲）

**一句话**：作者逐条审计 SWE-Gym 的隐藏测试，发现基础模型「从未解出」的任务 74% 带着会拒绝正确修复的测试；用审计后的干净数据做 RL，两个基准的平均增益从 +1.4 提到 +3.9。

**它要解决什么问题**：用 RL 训练 coding agent 时，任务的隐藏测试就是奖励：测试通过给 1 分，不通过给 0 分。但这些测试只拿「参考修复」验证过一次。如果测试本身写错了，会出两种错：

- **假阴性**（false negative，FN）：正确的修复被拒绝。例如 issue 只说「让某步骤可选」，测试却去检查一个 issue 从没提过的私有方法名。
- **假阳性**（false positive，FP）：错误的补丁被接受。例如测试从不检查返回值的行类型，于是忽略参数的补丁也能过。

常见做法是把「从未解出」的任务当成「太难」丢掉。作者想知道：这些任务到底是难，还是标错了？

**怎么做的**：

1. 用两族 LLM 审计全部测试断言（assertion）。
2. **怀疑的错误必须执行复现才算数**：判假阴性要写出一个「完成了 issue 要求却被拒」的见证补丁；判假阳性要给出一个反例。
3. 审计后的 1,087 个任务连同每条判定的执行证据，作为 SWE-Gym-Verified 发布。
4. 用原始数据（Orig）、按通过率过滤的数据、审计后的数据（Clean）分别训练，各跑 3 个随机种子比较。

![图 1：SWE-Gym 隐藏测试的两类标签错误，以及它们按基础模型通过次数的分布](2026-11-26-hf-daily-papers-nov25-26/swegym-fig1.png)
*这张图看什么：右图横轴是基础模型 8 次采样里解出几次。红线（假阴性）集中在最左端：从没解出的任务 74% 有缺陷；紫线（假阳性）在每一档都有 19–36%，按通过率过滤去不掉它。*

**结果**：

| 训练数据（3 个种子，均值 ± 标准差） | Verified-397 | SWE-bench Pro | 平均增益 |
|---|---|---|---|
| 基础模型 | 57.2 | 53.8 | – |
| 原始数据 | 60.2 ± 2.1 | 53.5 ± 2.1 | +1.4 ± 0.9 |
| 原始数据，丢掉从未解出的任务 | 61.3 ± 2.1 | 51.4 ± 3.0 | +0.9 ± 2.5 |
| **审计后的干净数据** | **62.6 ± 1.1** | **56.2 ± 1.3** | **+3.9 ± 1.2** |
| 干净数据 + 加固测试抓假阳性 | 62.6 ± 1.0 | 57.3 ± 3.7 | +4.5 ± 2.2 |

另外几个关键数字：被审计的任务里 55%（1,091 / 2,001）带假阴性；「有时解出」的任务里这个比例只有 20%；通过的补丁里 26.1% 是假阳性（另有 37.3% 无法判定）。

这些数字说明三件事：

- **「从未解出」这个难度信号，大部分是标签错误。** 任何把通过率 0 当成「难」的课程学习或过滤器，处理的主要是坏标签。这和常见的「分数虚高」相反，这里是**分数虚低**：真能力被判成没能力，看起来就像题太难。
- **真正带偏训练的坏标签藏在「有时解出」那群里，按通过率过滤看不见它们。** GRPO 这类 RL 方法只从「有对有错」的那组样本里得到梯度。从未解出的坏任务占 11.1% 的样本组，却只占 0.9% 的有梯度组；有时解出的坏任务贡献了 19.5% 的有梯度组。丢掉从未解出的任务能去掉 40% 的坏任务，却只去掉 4% 落在坏任务上的有梯度组。作者原话：「A pass rate shows whether a task yields reward, not whether that reward is right」。一个具体案例：issue 只要求弃用 JSON 字面输入、没给警告文本，测试却要求逐字复现上游那句警告。于是模型被奖励去「背上游代码」，而不是「修好问题」。
- **加固测试那一行看不出提升，作者给了原因。** 新测试抓到了 25% 的假阳性，但评测用的基准自己也用原始测试、同样接受假阳性，所以原理上就看不到「写出的错误补丁变少了」。**用一个和训练奖励有同样缺陷的评测，去衡量「修掉这个缺陷」的效果，结果必然是零。**

还有一个时间上的细节：原始数据在第 30 步达到峰值（52.5%），到第 80 步跌到 48.0%；干净数据一路涨到 53.0%。差别要到训练后半段才显现，短跑看不到。

**要打折扣的地方**：

- 只用了一个基础模型（9B）、一套 scaffold、一种 RL 配方、一个任务源；3 个种子、80 步。
- 干净数据和原始数据的差别同时来自删除、修复和替换，作者明说分不开是哪一项起作用。
- 每次运行的分数区间有重叠。作者说明「两个基准平均后，每个 Clean 运行都比每个 Orig 运行高」，留一后差距仍 ≥1.4 个百分点；也说明 3 个种子不足以证明加固测试那一行与 Clean「等价」。
- 判定靠 LLM + 执行，人工只核了 105 条。

**对我们有什么用**：做 agent RL 或 agent 评估时，「这题没人做对」先别当成难度，先查标签。另外，评估一项数据清洗的效果时，评测集必须不共享训练集的那个缺陷，否则测出来的「没效果」没有意义。作者提了一个开放问题：只用单个 LLM 打一次分、不执行，Claude 与 GPT 分别在 91% / 95% 的任务上与最终判定一致，这够不够当 RL 训练前的廉价审计？还没测。

## 精读 2：循环 Transformer 的每一轮之间该传什么（Mixture-of-Loops Transformer，华科 + ByteDance Seed + 多伦多大学，26▲）

**一句话**：MoLT 让循环 Transformer 的每一轮不只接收上一轮的输出，而是可以有选择地读前面各轮留下的 KV，在 700M–3B 规模上质量超过同规模 OLMo3，在约 1.13 亿参数的模型上推理延迟和不循环的模型持平。

**它要解决什么问题**：循环 Transformer（looped Transformer）把同一组层重复跑几轮，用更少的参数换更强的表达力。标准做法叫 loop residual：每轮的输出直接作为下一轮的输入。作者认为这卡住了两件事：

- **表达力**：所有信息都要被反复压进同一条残差流（residual stream，层与层之间传递的那个向量），原话「Repeatedly compressing computation into a single residual stream causes information dilution」，即信息被稀释。
- **效率**：每个 token 都依赖自己上一轮的输出，推理只能一轮一轮串行跑，循环 2 轮延迟就接近翻倍。

**怎么做的**：核心模块叫 MoLA（Mixture-of-Loops Attention），把每一轮算出的 KV（注意力里的键和值）当成一份跨深度、跨轮次都可以读的「记忆」。有三种变体：

| 变体 | 每一轮能读什么 | 目的 |
|---|---|---|
| MoLT-R | 保留 loop residual，再读同位置当前轮与上一轮的 KV | 提升表达力 |
| MoLT-KV | 每轮从词嵌入重新开始，只读当前轮 KV + 上一轮在**更早位置**的 KV | 去掉同一位置的跨轮依赖，训练可以并行，推理可一次遍历完成，还能跑超过训练时的轮数 |
| U-MoLT | 编码器负责建记忆，只做交叉注意力的解码器负责读出 | 折中；用不到的解码器遍历可以跳过，不改变预测 |

![图 2：(a) 700M 与 3B MoE 下 U-MoLT 和 OLMo3 在 10 个领域困惑度与 10 个任务准确率上的对比；(b) 约 1.13 亿参数模型上各配置的推理时间](2026-11-26-hf-daily-papers-nov25-26/molt-fig2.png)
*这张图看什么：左边雷达图越往外越好，红色实线（3B U-MoLT）在每个轴上都包住蓝色虚线（3B OLMo3）。右边条形图里，普通循环 2 轮约 1,974 ms，几乎是不循环的两倍；MoL-Hybrid 配置把它拉回到 1,000 ms 左右。*

**结果**（作者自报，400B token 预训练）：

| 配置（约 1.13 亿参数） | 4,096 token 预填充 + 64 步解码总时间 |
|---|---|
| OLMo3，不循环 | 1,000.6 ms |
| 普通循环 OLMo3，固定 2 轮 | 1,974.3 ms |
| U-MoLT，固定 2 轮 | 1,467.5 ms |
| **U-MoLT，MoL-Hybrid-2** | **996.6 ms** |

质量方面：700M 上达到同样验证交叉熵所需的 token 少 1.7 倍；3B MoE 在十个领域上困惑度降 0.75、十个任务准确率 +2.1 个百分点。用 100B token 续训改造 Qwen3.5-0.8B-Base 后，11 个领域的交叉熵全部更低，平均 token 效率 1.4 倍。

**要打折扣的地方**：

- **延迟只在约 1.13 亿参数的模型上测了**，质量结果却在 700M–3B。「和不循环的模型同延迟」应读作「在 1.13 亿参数上」；更大规模下 KV 记忆的显存和带宽代价没有报。
- 全部是作者自报，对照只有 OLMo3。
- 论文没有 Limitations 一节。

**对我们有什么用**：如果关注长上下文推理效率，这是循环架构「怎么做才不变慢」的一个具体方案。另外，MoLT-KV 让后一轮读前一轮在更早位置留下的 KV：每个 token 的循环次数有上限，但整条序列上能累积的「看不见的推理步数」会随长度增长。这让它可以作为一个开放的测试对象，用来研究「模型不写出思维链时能在内部做多深的推理」。这一点是我的引申，论文本身不讨论安全或可解释性。

## 其余论文

**评测和奖励在测的到底是什么**

- **OWE-Bench**（Mercor）：26 个由领域专家写的长程工程任务，比如优化 kernel、设计飞机、找地震断层，按速度、成本、精度打分。测试分两套：agent 可以自测的公开用例，和隐藏用例。最好的 Claude Fable 5.2 得分 54.6%，平均每题用 2.11 亿 token。给更多时间，模型就用更多算力、分数更高，但两家的曲线形状不同：GPT-6 Astra 在短时限和等 token 条件下更高，Fable 5.2 在长时限下靠更多 token 拿到最高总分。**最值得记的是：每个模型在隐藏用例上平均比公开用例低 18 分（作者叫 deployment gap），而模型自己预估隐藏集表现时平均高估 21 分。** 只读了摘要；26 题，未见置信区间。
- **NOPO**（NTU）：很多廉价检查只能证伪、不能证实，作者称为「单侧可验证」：检查失败一定是坏的，检查通过只是「还没发现问题」。做法是只压低可信的负例，把正例当作无标签。它假设负例可靠，而上面 SWE-Gym 那篇恰好发现 SWE 任务里负例也大量不可靠（74%），所以更适合「只查有没有崩溃」这类检查。
- **CONCOR**：评测「对比解码」这种去幻觉方法时，最终任务分数会被候选过滤、生成轨迹变化、回答偏置混在一起。作者改为测正确候选和幻觉候选之间的差距（CGM）。
- **ROAM-Bench**（京东）：具身主动空间智能评测，用仿真状态和 episode 记录做独立检查，区分「答案对了」和「任务要求真的完成了」。人类严格成功率 84%，且每个答对的结果都通过了检查。
- **RUIBench**（NUS Show Lab）：只换机器人的操作接口（13 种），同一个前沿 agent 成功率从 45% 涨到 81%，微调的 4B 模型从 13% 涨到 47%。作者还单独报了一个「验证差距」：agent 经常在失败明显可见时宣布成功。
- **镜子测试**（Embodied AI Fails the Mirror Test）：在场景里放一面镜子，任务目标、成功判定都不变。五个策略（VLA、世界动作模型、agent 类）在每种镜子条件下都掉分，三种条件平均掉 10.8–56.7 个百分点，镜面桌面最多掉 62.5。做得最好的一步是对照：换成几何完全相同但不反光的板子，50–88% 的「镜子特有失败」发生在没有碰撞时。也就是说，问题不是镜子挡路，而是策略去够镜子里的倒影、或者把真物体定位错了。真机上 π0.5 与 FastWAM 结果方向一致。

**循环 Transformer 与架构**

- **LoopRes**（NUS）：以前给模型加循环，要么从头训练，要么微调进已有模型，效果只比 SFT 好一点点。这篇基于 Attention Residuals 机制，让每个被循环的层直接注意到前几轮的输出。
- **DyLoMo-DiT**：在扩散 Transformer 里循环中间层，把省下的参数预算挪给更多专家，并按 token 动态决定循环几次。
- 三篇的共同诊断是「只靠一条残差流在轮与轮之间传信息」是瓶颈，修法分别是读前几轮的 KV（MoLT）、读前几轮的输出（LoopRes）、把循环和 MoE 组合（DyLoMo）。三家作者没有重叠。
- **MemOnce**（南大）：只缓存一小部分末层隐状态当记忆，需要时再解码回 KV。改造 Qwen3.5-4B 后，1M 上下文下记忆缓存缩小 1313 倍、预填充快 6.9 倍、吞吐提升 3.5 倍。「1313 倍」是相对什么基线，原笔记未读到。
- **Model Carving**（Harvard）：给每个子层加一个可学习的门，让训练过程自己删掉不需要的组件。
- **单 Transformer 隐扩散**（Single-Transformer Latent Diffusion）：把编码、生成、解码三步折进一个 DiT。

**Coding agent 接进原本不写代码的领域**

- **PyRUA-Dex**（北大，本期 upvote 最高）：灵巧双手操作不需要示范。多个 coding agent 并行探索技能和组合方式，一个蒸馏 agent 把成功的尝试压缩成任务库和一个程序，再在随机布局里精化。Bench2Dex 72.9 分、DexJoCo 全随机化 81.0%，都超过所有训练出的策略；真机是两只 22 自由度的手，从乐谱学一首新曲最快 30 分钟。好处是产物是一段可读的程序，而不是一组权重。
- **VibeVideoAgent**（快手 Kling）：用代码生成视频时，「程序正常退出」不等于「渲染对了」：标签重叠、镜头没对准、旁白不同步都不会报错；而把每一帧喂回模型又会撑爆上下文。作者做了一个无需训练的方法让 agent 看到渲染结果。
- **Coding4Games**（腾讯 ARC）：让 coding agent 通过交互写出能独立运行、不再调用 LLM 的游戏程序，覆盖 15 款现代游戏，开发和测试严格分开。
- **SpecEngineeringBench**（Tokenwave.AI）：100 个实例、78 个仓库，不给 issue、测试入口和要看的文件，要求 agent 自己决定测什么、去哪找缺陷。正好和 SWE-Gym 那篇互补：那篇说现有测试会冤枉正确修复，这篇测的是「自己写出好测试」的能力。
- **RoboEvo²**：机器人的工具链（harness）和策略交替改进。策略失败时，coding agent 在三条路线（纯代码 / 代码 + 上下文示例 / 代码 + 策略）里搜索并固化成技能；验证过的轨迹再反过来训练策略，其中包括「同一起点的成功修正 vs 失败」的偏好蒸馏。LIBERO-PRO 上策略单独运行成功率 11.0% → 84.1%，混合运行 30.4% → 90.5%，Unitree G1-D 混合 95.0%。作者自报，代码「将发布」。
- **SEEK**（NTU）：机器人在一次任务里学到的执行经验，任务结束就丢了。SEEK 跨尝试保留「根据当前场景决定动作的程序」，而不是回放动作。

**自我改进：直接改权重**

- **WeightCode**（北大 / 上海 AI Lab 一系）：「权重空间编程」，冻结的语言模型写可执行程序，直接读取、构造、修改另一个网络的权重，不走梯度。组合指令的精确匹配从 0% 到 99.8%，新的 pickup 动作从 0% 到 98.4%；ImageNet 上四个权重程序提升 8.84–17.62 个点，同时保住原有准确率。对照做得好：把同一程序在五个独立训练的 ViT 上重跑，保留 83–110% 的增益；直接复制固定的权重改动，增益可以忽略。**能迁移的是「程序」，不是「改动」。**
- **Self-WSP**（CMU）：让 Qwen3.5-0.8B 读自己的权重、提一个修改，然后用改过的权重继续解题和改自己。GSM8K 从 11.8% 到 62.2%，MATH500 从 7.0% 到 32.2%，有时只改了 16 个参数，部分情况下反复自改还在涨。**但作者自己写明：「these gains lack interpretability. The model shows little understanding of the edits it makes, and WSP driven by random search sometimes performs comparably」**，即随机搜索有时也能打平。所以它还不能排除「0.8B 模型有个不稳定的方向，随便戳一下就恢复了」这种解释。
- **TT-RSI**（上海 AI Lab）：批评自一致性（多次采样投票）把早先的推理丢掉，而且在训练里会强化错误的多数。做法是每一轮参考前一份完整解再重解，并把连续精化蒸馏进权重。同等测试时预算下比基础模型高 13.89%、比最强的自一致性方法高 4.79%。代价是放弃了样本之间的独立性，摘要没讨论错误会不会沿链条累积。
- WeightCode、TT-RSI 与 Sage-Med 有作者重叠（上海 AI Lab 一系），算一个来源；Self-WSP 与 WeightCode 作者不重叠。

**蒸馏**

- **CoT-Proxy**（Asano 组）：蒸馏长程 agent 时只用老师的动作，学生的推理块留空，再用一项对学生自己生成样本的 KL 约束防止漂移。意外的是，学生打开思考模式后策略照样迁移过来：学生用自己的方式推理、像老师一样行动（作者叫 cross-format transfer）。Qwen3.6-27B 教 Qwen3-4B，AppWorld 从 7% 到 18%；在空推理块后加一段简短推理摘要，到 35%。**蒸馏闭源 GPT-5.6 Luna 的可见输出和 API 返回的推理摘要后，Qwen3-4B 的 AppWorld 从 7% 到 48%、SWE-bench Verified 从 3% 到 28%。** 隐藏思维链挡住的只是思维链本身，动作加推理摘要已经够用。
- **少量交互蒸馏视觉 agent**（Distilling Visual Agents from Limited Interaction Experience）：只用 4 条固定轨迹，4B 学生的 Navigation 从 49.17% 到 82.08%、Sokoban 从 60.16% 到 85.55%，补回与 27B 老师差距的 90% 以上。
- **KMed-31B**（NAVER）：按「有没有参考答案 × 反馈是什么形式」把医疗任务分成四类，每类训一个专家，用它的反馈能支撑的奖励，最后合并。

**可控性与安全**

- **Steerable by Design**（MIT，作者含 Dylan Hadfield-Menell）：今天的模型用同一个输入通道既装指令又装数据，所以越狱和「上下文里慢慢偏离对齐」是同一种失效。做法是从预训练起就分开：一个编码器提取「接下来文本」的高层语义特征，经交叉注意力注入，而且 token 流不能反写这个控制通道。3B 的 Mancelle-3B 在 steering 上强于同级开放模型的提示词和激活干预方法，并能扛住黑盒与 soft-prompt 的反向 steering；400M 上做了受控复现。这是对 prompt injection（agent 把数据当成指令执行）在架构层面的回应。只读了摘要，规模 3B。
- **LingSante MedGuard**（inclusionAI）：医疗内容审核把「核对临床主张和证据、验算、在适用条件下套用规则」做成判定的一部分。
- **Beam**（Reflection）：501.3B 总参数 / 23.4B 激活的 MoE，23.8T token 预训练，1M 上下文。后训练 RL 在 10.5K 张 GB300 上跑了 4 周、超过 1 亿次 rollout，「RL 算力增加时能力持续提升、没有平台迹象」；自带一个 1.93B 的 DFlash 2 草稿模型用于推测解码。安全数字是成对报的：有害请求拒绝或转向 88.9%，无害请求正常配合 81.5%，也就是约 18.5% 的无害请求没被正常处理。

**世界模型、视觉、交互、医疗**

- 世界模型：[Plan4D](https://huggingface.co/papers/2611.26516) 同时预测 RGB 和稠密 4D 几何；[World Models as Native Latent Action Models](https://huggingface.co/papers/2611.30898)（商汤）直接从预训练视频 DiT 取隐动作；**Beyond the Happy Path** 发现五个动作条件世界模型预测物体运动的误差，最多只比「直接复制第一帧」低 10.4%，有两个还更差，作者用 6.2 万条仿真失败轨迹来补。
- 视觉与生成：[Video Editing Without Videos](https://huggingface.co/papers/2611.34941)（CMU）、[Reading the Unreadable](https://huggingface.co/papers/2611.15449)、[Qwen-Image-HD](https://huggingface.co/papers/2611.32736)、[ThinkMorph-SSL](https://huggingface.co/papers/2611.32183)、[Open Vision Banana](https://huggingface.co/papers/2611.28489)、[ViDiHand2](https://huggingface.co/papers/2611.30597)、[DiLE](https://huggingface.co/papers/2611.25419)。
- 交互：**UUBench** 测全双工多模态交互里「没说出口的需求」；**EgoUseBench** 测智能眼镜第一人称场景下的 computer-use，要求 agent 重新判断已经做过的操作是否仍然有效。
- 医疗：**Sage-Med**（35B-A3B）摘要先给负面结果：现有医疗多模态模型弱于通用前沿模型，放大规模主要提升文本能力而不是多模态感知，打开推理也补不上视觉差距。

## 本期观察

**很多分数测的不是你以为的那个东西，而修法都是换一个不共享缺陷的参照。** SWE-Gym 里 74% 的「难题」是坏标签，而且评测集和训练奖励有同样的缺陷，所以看不见清洗的效果；OWE-Bench 的隐藏用例比自测低 18 分；镜子测试不改任务、只加一面镜子就掉分；CONCOR 指出最终分数被候选过滤混淆；Beyond the Happy Path 里世界模型几乎不比复制首帧好。这些论文的对策都不是「换个更强的模型」，而是找一个独立的参照：执行见证、隐藏用例、不反光的对照板、平凡的静态基线。

**「agent 说它成功了」在具身和工程两个新领域也被测出偏差。** RUIBench 发现机器人 agent 会在明显失败时宣布成功；OWE-Bench 里模型对隐藏集的自估平均高 21 分。不能直接相信 agent 的自我报告，这一点已经从软件 agent 扩展到了机器人和工程设计。

**循环 Transformer 进入「怎么做好」的阶段。** 三个独立团队同一天给出相同诊断（单条残差流是瓶颈），再加上 MemOnce、Model Carving，本期架构论文的共同关心是：怎么让深度和记忆不随序列长度线性变贵。

## 留给后续的问题

1. SWE-Gym-Verified 里「单次 LLM 评分与最终判定 91% / 95% 一致」，够不够当 SWE 类 RL 数据集发布前的廉价审计？
2. 拿 SWE-Gym 那 484 个带执行反例的假阳性当 verifier 测试集，现有 LLM 裁判能抓到几成？
3. MoLT-KV 在 1B 以上规模、超过训练时的循环轮数解码时，质量是平稳还是退化？
4. OWE-Bench 的「自估高估 21 分」随模型变强是缩小还是扩大？
5. Self-WSP 的「随机搜索有时打平」在更大的模型上还成立吗？如果成立，那些 GSM8K 增益说明的是 0.8B 模型脆弱，而不是自我改进。
6. Steerable by Design 的分离通道放进 agent 场景（工具返回内容走数据通道）能直接挡住 prompt injection 吗？3B 之外有没有复现？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2611.33144](https://huggingface.co/papers/2611.33144) | PyRUA-Dex: Learning Programmatic Policies for Dexterous Bimanual Manipulation with Coding Agents |
| [2611.34575](https://huggingface.co/papers/2611.34575) | Sage-Med: Scaling Medical Multimodal Intelligence |
| [2611.33010](https://huggingface.co/papers/2611.33010) | Embodied AI Fails the Mirror Test: How a Simple Mirror Breaks Robot Policies |
| [2611.34237](https://huggingface.co/papers/2611.34237) | VibeVideoAgent: Closing the Perceptual Loop for Code-Driven Video Generation |
| [2611.27973](https://huggingface.co/papers/2611.27973) | MemOnce: A Scalable Memory Architecture for Large Language Models |
| [2611.26516](https://huggingface.co/papers/2611.26516) | Plan4D: Generative Plannable 4D Worlds |
| [2611.25509](https://huggingface.co/papers/2611.25509) | LingSante MedGuard Technical Report |
| [2611.30898](https://huggingface.co/papers/2611.30898) | World Models as Native Latent Action Models |
| [2611.34941](https://huggingface.co/papers/2611.34941) | Improving and Expanding Video Editing Capabilities Without Videos |
| [2611.34923](https://huggingface.co/papers/2611.34923) | Mixture-of-Loops Transformer |
| [2611.15449](https://huggingface.co/papers/2611.15449) | Reading the Unreadable: Text-Aware Image Super-Resolution Needs Reasoning |
| [2611.31094](https://huggingface.co/papers/2611.31094) | Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals |
| [2611.32736](https://huggingface.co/papers/2611.32736) | Qwen-Image-HD: Autoregressive Diffusion for High Definition Image Generation |
| [2611.31115](https://huggingface.co/papers/2611.31115) | RUIBench: What Makes a Good Robot-Use Interface? |
| [2611.32183](https://huggingface.co/papers/2611.32183) | ThinkMorph-SSL: Scaling Interleaved Multimodal Reasoning with Pretext Tasks |
| [2611.28719](https://huggingface.co/papers/2611.28719) | KMed-31B Technical Report |
| [2611.28618](https://huggingface.co/papers/2611.28618) | Distilling Visual Agents from Limited Interaction Experience |
| [2611.26358](https://huggingface.co/papers/2611.26358) | Beam Model Technical Report |
| [2611.30844](https://huggingface.co/papers/2611.30844) | DyLoMo-DiT: Dynamic Looped Mixture-of-Experts Diffusion Transformers |
| [2611.30597](https://huggingface.co/papers/2611.30597) | ViDiHand2: Unifying Video Diffusion Priors and Hand Geometry for 3D Hand Motion Reconstruction in the Wild |
| [2611.30207](https://huggingface.co/papers/2611.30207) | What Makes Good Data for Training Coding Agents? A Systematic Study on SWE-Gym |
| [2611.25419](https://huggingface.co/papers/2611.25419) | DiLE: Discrimination-Aware Latent-Space Learning for Universal Multimodal Embeddings |
| [2611.28489](https://huggingface.co/papers/2611.28489) | Open Vision Banana: An Open Framework for Unified Visual Perception through Generation in RGB Space |
| [2611.30157](https://huggingface.co/papers/2611.30157) | UUBench: Understanding the Unspoken toward Full-Duplex Multimodal Interaction |
| [2611.29064](https://huggingface.co/papers/2611.29064) | Single-Transformer Latent Diffusion |
| [2611.34675](https://huggingface.co/papers/2611.34675) | RoboEvo^2: Recursive Robot Self-Improvement via Harness-Policy Co-Evolution |
| [2611.30965](https://huggingface.co/papers/2611.30965) | Beyond Self-Consistency: Recursive Self-Improvement at Test Time |
| [2611.33915](https://huggingface.co/papers/2611.33915) | SEEK: Self-Evolution through Execution Knowledge for Agentic Robot Manipulation |
| [2611.32199](https://huggingface.co/papers/2611.32199) | Steerable by Design: Conditional Pretraining for Robust Control of Language Models |
| [2611.33148](https://huggingface.co/papers/2611.33148) | CoT-Proxy: Cross-Format Transfer for Distilling Long-Horizon Policies |
| [2611.32973](https://huggingface.co/papers/2611.32973) | SpecEngineeringBench: Evaluating Coding Agents as Autonomous Specification Engineers |
| [2611.25476](https://huggingface.co/papers/2611.25476) | WeightCode: Installing New Capabilities into Neural Networks via Weight-Space Programming |
| [2611.28833](https://huggingface.co/papers/2611.28833) | Self-WSP: Can Language Models Improve Themselves Through Weight-Space Programming? |
| [2611.30017](https://huggingface.co/papers/2611.30017) | OWE-Bench: A long-horizon benchmark for measuring real-world engineering |
| [2611.17287](https://huggingface.co/papers/2611.17287) | Negative-Only Policy Optimization for One-Sided Verifiable Rewards |
| [2611.30460](https://huggingface.co/papers/2611.30460) | CONCOR: Benchmarking Contrastive Decoding for Visual Hallucination Mitigation Beyond Final-Output Performance |
| [2611.34466](https://huggingface.co/papers/2611.34466) | EgoUseBench: Benchmarking Computer-Use Agents under Evolving First-Person Contexts |
| [2611.31974](https://huggingface.co/papers/2611.31974) | Coding4Games: Can Modern Coding Agents Play Modern Video Games? |
| [2611.33143](https://huggingface.co/papers/2611.33143) | ROAM-Bench: Evaluating Embodied Active Spatial Intelligence through Evidence Verification |
| [2611.27962](https://huggingface.co/papers/2611.27962) | Model Carving: Training Transformers That Optimize Their Own Topology |
| [2611.33925](https://huggingface.co/papers/2611.33925) | Beyond the Happy Path: Generalizing Robot World Models from Simulated Failures |

<details><summary>运行记录（抓取与核验）</summary>

#### Context

- **运行**：2026-11-26（周四，美国感恩节）07:57 UTC，systemd `digest-hf-am` timer 触发，是今天第一份 hf。上一份是 `2026-11-25-hf-daily-papers-nov25b`（11-25 17:42 快照 `~/fetch-cache/hf44/`）。⚠️ cron prompt 写的「上一份是 09-15 sep15d、空缺十周」已过时，以 `date -u` 与仓库为准；`runlog check` 报的 11-20~11-24 NO RUN 是昨天已补跑过的那段空缺，不是新空缺。
- **读取时刻**：11-26 07:57 UTC，快照 `~/fetch-cache/hf45/`（mtime 07:57）。拉了 11-23 ~ 11-27 五个桶；11-27 返回错误对象（声称上限 11-26T00:00Z，却能取到 11-26 的 35 篇 ＝ 上限提示又一次不准）。
- **桶读数（对照 hf44，10.25 小时）**：11-23 26→26 · 11-24 73→73 · **11-25 51→59（+8）** · **11-26 首读 35** · 消失 0。窗口唯一 **193**。
- **抓取前写下的预测（`_prediction.txt`，07:57）**：11-25 涨到 52–60 ✅（59）· 消失 0–2 ✅（0）· ❌ **11-26 桶 0–15 → 实测 35** · ❌ **A ∈ [3,30]、点 12 → 实测 43**。
  - 两个落空方向相同，且原因可指名：我把「感恩节当天」当成低产的理由，而 HF 当日桶收的是 arXiv 公告批次（11-25 美东晚上发的那一批）＋ 策展，**美国假日影响的是 11-27 之后的批次，不是 11-26 早上已经落进来的那批**。⟹ 又一次「拿一个受上游行为影响的量（假日）去推结构参数」，而这次错在把假日的生效日期搞错了一天。
  - 短窗口规矩照做：本次 10.25h、A=43，与 nov25b 的 7.9h / A=10 一起记，不挑。
- **去重**：A（对 hf44 快照的新 id）= **43**（11-26 桶 35 ＋ 11-25 回填 8）· B（对最近 8 份 HF digest 引用过的 id）= **159** · **B − A = 116** · A∖B = 0。
  - `B − A = 116` 是 11-23~11-25 三个桶里**昨天两份都没引用**的残留（nov25b 取了 B−A 前 20 ＋ A 全部 10）。⚠️ 所以 A 与 B 不相等，不需要区分那两个成因；B−A 很大说明昨天两份对最近三桶的覆盖率仍低（150 篇里引了约 40）。
- **选法**：B 里按 upvote 取 **Top 25**，再编辑增补 **16 篇**（低 upvote 但正中主线：harness×policy 协同演化、test-time RSI、权重空间编程两篇、单侧可验证奖励、长程工程评测等）＝ 总览表 41 行，全部入库。
- **项目/单位聚合**（按作者重叠 grep）：**Sage-Med ⊕ WeightCode ⊕ TT-RSI 有作者交集**（Yingcheng Wu / Zhenfei Yin / Wanli Ouyang，上海 AI Lab 一系）⟹ 「权重空间编程」与「test-time RSI」两条不算两个独立单位的信号；**WeightCode（PKU / Gen-Verse）与 Self-WSP（CMU）作者零重叠**，后者明说是在前者提出的 WSP 上做「自己改自己」＝ 两个独立单位。**三篇循环 Transformer（ByteDance Seed+华科 / NUS / DyLoMo）作者零重叠** ⟹ 三个独立单位。其余几处单名重叠（Bo Wang / Yang Zhang / Hao Chen / Li Luo）是常见姓名，不计。

#### 原总览表（含桶与 A 标记；▲ 为 07:57 快照读数）

| # | 论文 | ▲ | 桶 | A | 主题 |
|---|---|---|---|---|---|
| 1 | [PyRUA-Dex: Learning Programmatic Policies for Dexterous Bimanual Manipulation with Coding Agents](https://huggingface.co/papers/2611.33144) | 39 | 11-26 | 新 | 具身 × coding agent |
| 2 | [Sage-Med: Scaling Medical Multimodal Intelligence](https://huggingface.co/papers/2611.34575) | 35 | 11-26 | 新 | 医疗 MLLM |
| 3 | [Embodied AI Fails the Mirror Test: How a Simple Mirror Breaks Robot Policies](https://huggingface.co/papers/2611.33010) | 32 | 11-25 |  | 具身评测有效性 |
| 4 | [VibeVideoAgent: Closing the Perceptual Loop for Code-Driven Video Generation](https://huggingface.co/papers/2611.34237) | 30 | 11-26 | 新 | coding agent 视频 |
| 5 | [MemOnce: A Scalable Memory Architecture for Large Language Models](https://huggingface.co/papers/2611.27973) | 30 | 11-23 |  | 记忆/KV |
| 6 | [Plan4D: Generative Plannable 4D Worlds](https://huggingface.co/papers/2611.26516) | 30 | 11-24 |  | 世界模型 |
| 7 | [LingSante MedGuard Technical Report](https://huggingface.co/papers/2611.25509) | 30 | 11-25 |  | 医疗 guardrail |
| 8 | [World Models as Native Latent Action Models](https://huggingface.co/papers/2611.30898) | 28 | 11-24 |  | 世界模型 |
| 9 | [Improving and Expanding Video Editing Capabilities Without Videos](https://huggingface.co/papers/2611.34941) | 27 | 11-26 | 新 | 视频编辑 |
| 10 | [Mixture-of-Loops Transformer](https://huggingface.co/papers/2611.34923) | 26 | 11-26 | 新 | 循环 Transformer |
| 11 | [Reading the Unreadable: Text-Aware Image Super-Resolution Needs Reasoning](https://huggingface.co/papers/2611.15449) | 26 | 11-23 |  | 图像复原 |
| 12 | [Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals](https://huggingface.co/papers/2611.31094) | 23 | 11-24 |  | 循环 Transformer |
| 13 | [Qwen-Image-HD: Autoregressive Diffusion for High Definition Image Generation](https://huggingface.co/papers/2611.32736) | 22 | 11-25 |  | 图像生成 |
| 14 | [RUIBench: What Makes a Good Robot-Use Interface?](https://huggingface.co/papers/2611.31115) | 22 | 11-24 |  | 具身 harness |
| 15 | [ThinkMorph-SSL: Scaling Interleaved Multimodal Reasoning with Pretext Tasks](https://huggingface.co/papers/2611.32183) | 21 | 11-25 |  | 多模态推理 |
| 16 | [KMed-31B Technical Report](https://huggingface.co/papers/2611.28719) | 21 | 11-25 |  | 医疗 LLM |
| 17 | [Distilling Visual Agents from Limited Interaction Experience](https://huggingface.co/papers/2611.28618) | 21 | 11-24 |  | OPD/视觉 agent |
| 18 | [Beam Model Technical Report](https://huggingface.co/papers/2611.26358) | 21 | 11-24 |  | 开放权重 MoE |
| 19 | [DyLoMo-DiT: Dynamic Looped Mixture-of-Experts Diffusion Transformers](https://huggingface.co/papers/2611.30844) | 20 | 11-26 | 新 | 循环 Transformer |
| 20 | [ViDiHand2: Unifying Video Diffusion Priors and Hand Geometry for 3D Hand Motion Reconstruction in the Wild](https://huggingface.co/papers/2611.30597) | 20 | 11-24 |  | 手部重建 |
| 21 | [What Makes Good Data for Training Coding Agents? A Systematic Study on SWE-Gym](https://huggingface.co/papers/2611.30207) | 19 | 11-24 |  | 奖励标签有效性 |
| 22 | [DiLE: Discrimination-Aware Latent-Space Learning for Universal Multimodal Embeddings](https://huggingface.co/papers/2611.25419) | 19 | 11-24 |  | 多模态嵌入 |
| 23 | [Open Vision Banana: An Open Framework for Unified Visual Perception through Generation in RGB Space](https://huggingface.co/papers/2611.28489) | 18 | 11-24 |  | 统一视觉 |
| 24 | [UUBench: Understanding the Unspoken toward Full-Duplex Multimodal Interaction](https://huggingface.co/papers/2611.30157) | 17 | 11-24 |  | 全双工交互 |
| 25 | [Single-Transformer Latent Diffusion](https://huggingface.co/papers/2611.29064) | 17 | 11-24 |  | 扩散架构 |
| 26 | [RoboEvo^2: Recursive Robot Self-Improvement via Harness-Policy Co-Evolution](https://huggingface.co/papers/2611.34675) | 8 | 11-26 | 新 | harness×policy 协同演化 |
| 27 | [Beyond Self-Consistency: Recursive Self-Improvement at Test Time](https://huggingface.co/papers/2611.30965) | 6 | 11-26 | 新 | test-time RSI |
| 28 | [SEEK: Self-Evolution through Execution Knowledge for Agentic Robot Manipulation](https://huggingface.co/papers/2611.33915) | 10 | 11-26 | 新 | 具身执行记忆 |
| 29 | [Steerable by Design: Conditional Pretraining for Robust Control of Language Models](https://huggingface.co/papers/2611.32199) | 6 | 11-25 | 新 | 可控性/预训练 |
| 30 | [CoT-Proxy: Cross-Format Transfer for Distilling Long-Horizon Policies](https://huggingface.co/papers/2611.33148) | 14 | 11-25 |  | 蒸馏/CoT |
| 31 | [SpecEngineeringBench: Evaluating Coding Agents as Autonomous Specification Engineers](https://huggingface.co/papers/2611.32973) | 13 | 11-25 |  | coding agent 评测 |
| 32 | [WeightCode: Installing New Capabilities into Neural Networks via Weight-Space Programming](https://huggingface.co/papers/2611.25476) | 14 | 11-24 |  | 权重空间编程 |
| 33 | [Self-WSP: Can Language Models Improve Themselves Through Weight-Space Programming?](https://huggingface.co/papers/2611.28833) | 13 | 11-24 |  | 权重空间编程 |
| 34 | [OWE-Bench: A long-horizon benchmark for measuring real-world engineering](https://huggingface.co/papers/2611.30017) | 1 | 11-25 | 新 | 长程工程评测 |
| 35 | [Negative-Only Policy Optimization for One-Sided Verifiable Rewards](https://huggingface.co/papers/2611.17287) | 0 | 11-26 | 新 | 单侧可验证奖励 |
| 36 | [CONCOR: Benchmarking Contrastive Decoding for Visual Hallucination Mitigation Beyond Final-Output Performance](https://huggingface.co/papers/2611.30460) | 2 | 11-26 | 新 | 过程评测 |
| 37 | [EgoUseBench: Benchmarking Computer-Use Agents under Evolving First-Person Contexts](https://huggingface.co/papers/2611.34466) | 9 | 11-26 | 新 | 可穿戴 computer-use |
| 38 | [Coding4Games: Can Modern Coding Agents Play Modern Video Games?](https://huggingface.co/papers/2611.31974) | 13 | 11-25 |  | coding agent 游戏 |
| 39 | [ROAM-Bench: Evaluating Embodied Active Spatial Intelligence through Evidence Verification](https://huggingface.co/papers/2611.33143) | 10 | 11-26 | 新 | 具身评测 |
| 40 | [Model Carving: Training Transformers That Optimize Their Own Topology](https://huggingface.co/papers/2611.27962) | 1 | 11-25 | 新 | 架构/拓扑 |
| 41 | [Beyond the Happy Path: Generalizing Robot World Models from Simulated Failures](https://huggingface.co/papers/2611.33925) | 7 | 11-26 | 新 | 世界模型失败数据 |

#### 原笔记中与以往笔记的关联（从正文移出）

- LoopRes 所用的 Attention Residuals，正是 [[2026-08-12-topic-softmax-linearization-and-k3]] 里 K3 用的那个机制；三篇循环论文的共同诊断与苏剑林 K3 专题里「AttnRes 让每层直接读前面各层」同一方向：AttnRes 是跨深度，MoLT / LoopRes 是跨轮次。
- 循环架构的背景：11-25 那份 tech-blogs 记的「GLM-5.4 是第一个 loop transformer」、09 月「Astra 带火循环 Transformer」。
- MoLT-KV 的拓扑与 09-10 LessWrong 那篇「Recurrent KV-cache sharing may undermine the bounded-depth argument」描述的一致：每个 token 循环次数有界，但整条序列上可累积的不透明串行深度随长度增长。那篇是架构论证、对象是 OpenAI 未披露的 Astra 缓存拓扑（09-10 独立复现：串行深度 7.2 vs 4.1 步）；MoLT 是公开、带代码、明说「decoding beyond the training loop horizon」的实现。论文全文 `interpretab` / `monitor` 零命中。
- SWE-Gym 的「分数虚低」与 09-16 记的 Gaming / 假阳性线（分数虚高）方向相反；「差异在训练后半段才出现」与 OPSD 综述「坍缩发生在几百步之后」同族。
- NOPO 与 SWE-Gym 互补：SWE 测试正例里 26% 是假阳性、负例里大量假阴性。
- WeightCode 的「迁移的是程序而非改动」与 JIT-Agent 同形；Self-WSP 是追「RSI 第二圈」以来第一篇在同一份摘要里同时报多圈增益与「增益可能不来自理解」的。
- TT-RSI 与 08-12 那个区分（多条独立 rollout 的交集可靠 vs 单一被反复优化的标量腐化）方向相反。
- CoT-Proxy 与 OPSD 综述「特权信息只有在学生能自己重建时才安全」相关；与 08-11 Stealing Reasoning Traces 是攻防两侧不同路径。
- Steerable by Design 对应 09-08 Notion connector 那类 prompt injection，此前记的对策全在 harness / 闸门层。
- RoboEvo² 是 WHALE 之后又一例「改 harness」与「训模型」合成一个循环；RUIBench 是 harness 效应在具身侧的又一个大数。
- Open Questions 原文附注：Q3 能否用 09-10 那个 `opaque serial depth` 的操作化去量；Q4 是否与 CaRL「过度自信是过度保守的 6 倍」是同一个量。
- 对照（上一份）：[[2026-11-25-hf-daily-papers-nov25b]]

#### 原落盘核验（照抄 `scripts/hf_digest_verify.py` 输出）

① ids cited 41 not in window []（checked 11-26 08:05 UTC vs snapshot hf45 5 buckets mtime 07:58）· ② mismatches 2（LoopRes / TT-RSI 为刻意的方法名短 label）· ③ figs 2 unresolved [] unreferenced [] · ④ table rows 41 upvote mismatches [] · ⑤ 不在 bib 0 []。入库 41/41（2639 → 2680，逐 id 后台，0 次 OpenAlex fallback）。

</details>
