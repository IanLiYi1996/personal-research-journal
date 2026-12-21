# HF 每日论文 · 12 月 21 日（下午）：两篇「拆穿」论文，分数涨了不等于学会了推理

> 本份覆盖 12-21 周一早上之后新进入 Hugging Face Daily Papers 的 12 篇论文。

## 今天看什么

- **视频生成模型「学会推理」多半是背模板。** [Can Video Generation Models Really Learn to Reason?（VideoGym）](https://huggingface.co/papers/2612.19990)（复旦 OpenMOSS）用 24.6 万条解题视频训练 22B 视频模型。训练过的题型能做对 56%；把两条已学会的规则组合起来，正确率掉到 0.6%。**最值得读。**
- **让 agent 直接改权重，主要修的是「答案格式」。** [Weight-Space Programming vs GRPO](https://huggingface.co/papers/2612.25872) 发现，agent 改权重带来的涨分几乎全来自让模型把答案标签写完整。在原本就能解析出答案的题上，20 组设置里它只赢了 1 组，GRPO 赢了 12 组。
- **把推理过程交给「读激活的模型」来监控。** [CoTWatch](https://huggingface.co/papers/2612.30946) 发现读激活的监控器知道的比它说出来的多，专门训练后能追平线性探针。
- **合并两个微调模型，各自独有的知识会悄悄丢掉一半以上。** [Weight Averaging Silently Drops Exclusive Knowledge](https://huggingface.co/papers/2612.30467) 显示合并后的 Llama-3-8B 总分超过两个父模型，却丢了 33–49% 的独有事实。
- **少量程序生成的推导数据，就能提升 7B 模型的逻辑推理。** [Spinning Straw into Gold](https://huggingface.co/papers/2612.04365) 用短程序写出必然正确的多步推导，混进指令数据后 ProofWriter 涨 15 分。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Can Video Generation Models Really Learn to Reason?（VideoGym）](https://huggingface.co/papers/2612.19990) | 视频模型后训练只会背题型，组合规则与新规则上接近 0% | 50 |
| 2 | [Weight-Space Programming vs GRPO](https://huggingface.co/papers/2612.25872) | agent 改权重的涨分主要来自修答案格式，替代不了 GRPO | 8 |
| 3 | [CoTWatch](https://huggingface.co/papers/2612.30946) | 用「读激活的模型」监控推理过程，训练后追平线性探针 | 8 |
| 4 | [Cloning Atari Worlds（Claws）](https://huggingface.co/papers/2612.13841) | 神经网络复刻 26 款 Atari 游戏，逐帧精确率 99.999% | 4 |
| 5 | [Seed Noise in Pretraining](https://huggingface.co/papers/2612.30317) | 小规模预训练比配方时，怎样区分真提升和随机种子噪声 | 3 |
| 6 | [Weight Averaging Drops Exclusive Knowledge](https://huggingface.co/papers/2612.30467) | 模型合并保留共有能力、丢掉各自独有的事实 | 3 |
| 7 | [RankGPO](https://huggingface.co/papers/2612.29448) | 视频 flow 模型按样本排序做对齐，不用 SDE 采样 | 1 |
| 8 | [Spatial-Pyramid AR](https://huggingface.co/papers/2612.30465) | 从全局到局部的 1D 图像 token，19 步解码 gFID 1.21 | 1 |
| 9 | [Spinning Straw into Gold](https://huggingface.co/papers/2612.04365) | 程序生成的推导数据占 5–40%，7B 逻辑推理涨 15 分 | 1 |
| 10 | [SOLO](https://huggingface.co/papers/2612.31328) | 把离线 agent 轨迹改成「找出被替换的步骤」做在线 RL | 1 |
| 11 | [GenMap](https://huggingface.co/papers/2612.22925) | 用视频扩散模型做底座的前馈 3D 重建，误差降 30% 以上 | 1 |
| 12 | [jina-embeddings-v5.1-omni](https://huggingface.co/papers/2612.31221) | 文本/图像/音频/视频统一嵌入，五基准均分涨 3–5 分 | 1 |

## 精读 1：视频模型「学会推理」，多半是背题型（VideoGym，复旦 OpenMOSS，50▲）

**一句话**：VideoGym 用 246 类程序生成的解题视频训练 22B 视频模型，再按 7 个由易到难的层级逐帧验证。结论是后训练只让模型记住训练过的题型，组合规则和新规则上接近 0%。

**它要解决什么问题**：最近有一批工作说，视频生成模型可以当「视觉推理器」用。给它一张迷宫图和规则，它生成一段走出迷宫的视频。再用 SFT（监督微调）或 RLVR（用可验证奖励做强化学习）后训练，分数涨得很好看，看起来像 LLM 那样「后训练解锁推理」。

作者的质疑是：模型可能只是认出了熟悉的布局，然后回放学过的轨迹。要区分两者，得看它能不能把**单独学会的两条规则组合起来**，或者在同一类问题里处理**没见过的新规则**。

**怎么做的**：

- **训练集**：246 个程序化任务、11 个任务族（几何、图论、推箱子、迷宫、棋盘、物理、3D 折纸等），每个任务约 1000 条参考视频，共 245,884 条。用它全参数微调 LTX-2.3（22B）。
- **两组任务**：「单步组」是在不变的画面上标出一个答案（如 N 皇后放棋子）；「多步组」每一步都改变画面状态（如推箱子、华容道式挪车）。
- **七级测试**：从「训练过的题型、新实例」开始，依次是改写文字提示、重画图形符号、扩大规模或边界情况、组合两三条已学规则、同类问题的新规则、换另一个基准（VBVR-Pro Bench）。
- **严格验证**：每个任务配一个确定性验证器，逐帧检查画面没被破坏、每一步合法、终态正确。在 8,880 条人工构造的正反例视频上准确率 100%，盲审人工一致率 97% 以上。

![VideoGym 七级泛化测试与主要结果](2026-12-21-hf-daily-papers-dec21b/videogym-generalization.png)

**这张图看什么**：上半是七个测试层级的示意，从左到右越来越「离开训练分布」。下半是后训练模型的通过率：橙色总分在训练过的题型上 56%，到「组合规则」「新规则」两级掉到 0.6%。绿色多步组在「重画符号」这一级就已掉到 0%。红色虚线是 4 个未训练的底座模型，全程不到 5%。

**结果**（逐帧严格验证的单次通过率）：

| 测试层级 | VideoGym-LTX-2.3 | VBVR-Pro 5B SFT | VBVR-Pro 5B SFT+RLVR |
|---|---|---|---|
| 训练过的题型（新实例） | 56.34% | 19.20% | 30.80% |
| 重画图形符号 | 28.48% | 0.00% | 4.00% |
| 扩大规模 / 边界情况 | 25.77% | 6.67% | 14.36% |
| 组合已学规则 | 0.59% | 0.00% | 0.00% |
| 同类问题的新规则 | 0.61% | 0.00% | 0.00% |
| 换另一个基准 | 4.60% | 0.68% | 0.99% |

几点解读：

- **组合失败最说明问题**。挑出组成规则都已 100% 做对的 12 个组合任务，组合后只有 1.67%。若两条规则各自独立执行，按乘积估算应有约 61%。
- **RL 也救不了**。同一个 5B 底座加 RLVR 后，训练题型从 19% 涨到 31%，组合和新规则仍是 0。作者的解释是 RL 只能放大模型已能采到的轨迹，底座本来就接近 0%。
- **连节奏都是背的**。把视频长度从「和参考视频一样长」改成固定 81 帧，训练题型的通过率从 56% 掉到 32%。所有任务其实都能在 81 帧内合法完成。
- **为什么前人的分数好看**：VBVR-Pro 的「域外」测试集里 78% 其实是同规则放大规模；它的连续打分器对一个涂错区域的视频还给 98.3/100。满分视频里有 30% 实际没解出来。

**要打折扣的地方**：

- 测的是 5B–33B 的开源视频模型，没测闭源商用系统。作者引用了 480B 参数的 MAGI-2 预训练出现早期推理迹象的报告，结论只对「现在这代、以画面渲染为主的预训练」成立。
- 22B 模型只做了 SFT，RLVR 的结论来自外部的 5B 模型，而那个模型的奖励正是被批评为「太松」的打分器。用严格验证器做 RL 会怎样，没测。
- 所有模型都是一次性去噪全部帧。逐帧自回归生成的视频模型可能更适合多步状态更新，论文没测。
- 组合测试只有 34 个任务、每个 5 题（扩充审计到 20 题后结论不变）。

**对我们有什么用**：两条可以直接用。第一，评估任何「后训练带来泛化」的说法时，加一级「组合两条已学规则」的测试，这比换个数据集更能拆穿模板记忆。第二，连续打分器做评测和奖励都要先拿正反例校准：抽一批满分样本人工看，看有多少其实是错的。这对多模态 agent、图表生成等需要「结构化正确」的任务都适用。

## 精读 2：让 agent 直接改权重，修的主要是答案格式（WSP vs GRPO，悉尼科技大学，8▲）

**一句话**：作者把「agent 直接改权重」（WSP）和 GRPO 强化学习放在同一套设置下比较，并把涨分拆成「格式修复」和「内容变好」两部分。结果是 WSP 几乎只修格式，GRPO 两样都做。

**它要解决什么问题**：WSP（weight-space programming，权重空间编程）是最近很热的一类做法。让一个前沿 LLM agent 读小模型的权重、跑几十次前向，然后不用梯度、直接写一份权重修改。原始报告里，改动 0.016% 的权重就让 Qwen3.5-0.8B 的 MATH-500 从 7.9% 涨到 48.1%。

问题在于，这些报告只和原模型比，没和正常的 RL 后训练比。而且严格判分时，「算对了但没写闭合标签」也算错。所以涨分可能只是格式修好了，推理并没有变好。

**怎么做的**：

- **同条件对比**：5 个小模型（0.27B–4B）× 4 个基准（GSM8K、MATH、BoolQ、ARC-Challenge），共 20 组。GRPO 训 rank-16 LoRA 一个 epoch；WSP 用 Codex CLI 作 agent，最多 50 次前向调用，禁止算梯度和自动搜索。
- **格式-内容拆分（FCS）**：每个回答判两次。严格判分要求答案在闭合标签里；宽松判分对解析不出的回答，取它最后提到的答案。严格分的涨幅可以精确拆成两项：「宽松分涨幅」代表内容变好，「找回的答案」代表原本算对、只是格式不合格。
- **只看已能解析的题**：在原模型已经正确写出答案格式的题上，没有格式可修，涨分只能来自内容。
- **消融与对照**：把 WSP 的修改拆成单个组件分别测；再和不改权重的「约束解码」比（推理自由生成，最后答案强制成合法格式）。

![GRPO 与 WSP 的对比示意](2026-12-21-hf-daily-papers-dec21b/wsp-vs-grpo.png)

**这张图看什么**：左边 GRPO 在每层加 LoRA，靠奖励梯度更新，修好了第 140 题的计算错误。右边 WSP 只把「回合结束」token 的嵌入乘以 0.7，让模型在第 253 题写出闭合的 `</answer>`。底部是 Qwen3-0.6B 在 GSM8K 上的拆分：GRPO 涨 21.15 分，其中内容 10.01 分；WSP 涨 10.08 分，其中内容只有 0.68 分。

**结果**（Qwen3-0.6B，严格/宽松准确率 %）：

| 基准 | 原模型 严格/宽松 | GRPO 严格/宽松 | WSP 严格/宽松 |
|---|---|---|---|
| GSM8K | 42.3 / 53.7 | 63.5 / 63.7 | 52.4 / 54.4 |
| MATH | 40.3 / 46.4 | 51.7 / 52.1 | 45.6 / 46.7 |
| BoolQ | 46.7 / 61.1 | 76.3 / 76.3 | 70.1 / 71.5 |
| ARC-Challenge | 39.2 / 59.0 | 61.4 / 61.6 | 60.9 / 61.3 |

看宽松列就明白：WSP 的宽松分在 GSM8K、MATH、ARC 上几乎不动，涨分全在严格列，也就是格式。其他关键数字：

- **20 组里**，GRPO 显著提升 18 组，WSP 12 组；WSP 显著领先 GRPO 只有 1 组。
- **只看已能解析的题**，GRPO 显著提升 12 组，WSP 只有 1 组。
- **一两个 token 撑起大部分涨幅**。6 个多组件修改里，单独一个改一两行嵌入的组件就保留了 57–99% 的涨幅。
- **约束解码不改任何权重**，在 7 组有效设置里和 WSP 相差 −1.2 到 +2.7 分，没有显著差别。
- **迁移差**。WSP 修改用到别的基准，21 次里 5 次涨、6 次跌；GRPO 是 36 次里 17 次涨、3 次跌。
- **成本没优势**。按标价，GRPO 每个模型 70–236 美元，WSP 111–217 美元（agent 读了 7800 万–1.5 亿 token）。

**要打折扣的地方**：

- 模型最大只有 4B，只测了一个 agent、50 次调用的预算。更强的 agent 或更多调用，能否改到推理内容，这里回答不了。
- 4B 模型上原本格式就很规范，两种方法都几乎不涨，那部分结论信息量有限。
- GRPO 只用一个 seed、固定超参。打乱批次顺序后，最小的那个 GRPO 涨幅变得不显著。
- 结论是「在这四个自动判分的推理基准上」。WSP 原论文里修掉复读循环这类行为问题，本来就是格式/终止类问题，并不矛盾。

**对我们有什么用**：FCS 是这篇最值得拿走的东西，和 WSP 本身无关。任何后训练或 prompt 改动报告涨分时，都可以同时报严格分、宽松分和「找回的答案」，一眼看出涨的是格式还是内容。如果涨分主要来自格式，先试约束解码或调整结束 token，成本几乎为零。

## 其余论文

### 推理与后训练：分数背后是什么

- **[CoTWatch](https://huggingface.co/papers/2612.30946)**（南丹麦大学）研究「激活预言机」能不能当推理过程监控器。激活预言机是一个专门训练来回答「这个模型的激活里有什么」的模型。作者建了 7 个推理中途的监控任务，标签来自被监控模型自己后来的行为，还有中、德、波斯、斯瓦希里语版本。发现现有预言机「知道的比说出来的多」。专门多任务训练的 MonitorAO 追平了按任务训练的线性探针，也胜过在相同位置只读推理文本的监控器。但它不如能读完整推理文本的监控器。
- **[Spinning Straw into Gold](https://huggingface.co/papers/2612.04365)**（柏林洪堡大学）用短程序生成多步演绎题和解答，保证正确、不含世界知识。把指令微调数据的 5–40% 换成这种数据，Qwen2.5-7B 在 ProofWriter（深度 3）上涨最多 15 分，超过同语料训练的 14B 和 32B。FOLIO、BIG-Bench Hard 多步子任务、GPQA-Diamond 也涨 4–7 分，通用基准基本不变。同样数量的模型生成推理样例，收益最多是它的五分之一。
- **[SOLO](https://huggingface.co/papers/2612.31328)**（微软）不搭模拟环境，直接用录下来的 agent 轨迹做在线 RL。做法是把轨迹里某个动作或观察换成一个看似合理的替代，让策略找出被换掉的是哪一步。这样模型被迫理解「动作会导致什么」。它在多个 agent 基准上胜过行为克隆和世界模型基线，对比训练更难的任务提升更大；顺序学新领域时也不像行为克隆那样遗忘。

### 训练工程：噪声与合并

两篇都来自北航同一位作者，算一个方向的信号。

- **[Seed Noise in Pretraining](https://huggingface.co/papers/2612.30317)** 讨论小规模预训练比配方时怎样处理随机种子噪声。结论有三条：单次运行里各检查点的波动估计不了跨种子方差，必须真跑多种子；只换一种随机源（如只换数据顺序）会低估总噪声；不同配方的方差不同，不能合并估计。作者给的「分离信噪比」指标和实际排名迁移的 Spearman 相关约 0.81–0.84。
- **[Weight Averaging Drops Exclusive Knowledge](https://huggingface.co/papers/2612.30467)** 发现模型合并（把两个微调模型的权重平均）会悄悄丢掉只在一个父模型里学到的事实。在可追溯每条事实来源的合成环境里，等权平均只保留 29–47% 的独有事实；合并后的 Llama-3-8B 总分高于两个父模型，却丢了 33–49% 的独有条目。事后用 TIES 合并救不回来。但如果训练时把每条事实的曝光预算平分到两个分支，保留率能升到 69–98%。

### 世界模型与视频生成

- **[Cloning Atari Worlds（Claws）](https://huggingface.co/papers/2612.13841)** 从交互数据学出 26 款 Atari 游戏的神经模拟器。在 1.19 亿帧上逐帧下一状态预测精确率 99.999%，93.4% 的完整对局从头到尾没有一帧错。在模拟器里训练的 agent 直接搬到原游戏，表现和在原游戏里训练的一样。关键是每一步都把预测状态取整成离散值，误差不会累积。
- **[RankGPO](https://huggingface.co/papers/2612.29448)**（弗吉尼亚理工）给视频 flow 模型做奖励对齐。GRPO 需要随机采样，而高效的 flow 采样器是确定性的，以往要把 ODE 改成 SDE，又慢又难收敛。RankGPO 改为在同一提示的一组样本里学排序：奖励高的样本应该有更低的速度预测误差。论文称 GPU 时间远少于 SDE 版 GRPO，效果更好。
- **[GenMap](https://huggingface.co/papers/2612.22925)** 用预训练视频扩散模型替代 DINO 作为前馈 3D 重建的底座，从少量无位姿图像一次预测几何、相机位姿和尺度。同数据同训练下，1.3B 到 14B 的视频底座随规模涨得比 DINO 底座快得多。14B 模型在 MapAnything 基准上点图误差比 MapAnything 降 30% 以上。

### 图像生成与嵌入

- **[Spatial-Pyramid AR](https://huggingface.co/papers/2612.30465)**（电子科大 CVL）把图像 token 组织成「全局 + 多级局部」的一维序列。全局 token 按顺序生成，每一级局部 token 在更粗一级的条件下并行生成。ImageNet 256×256 上 gFID 1.21，只要 19 步顺序解码。
- **[jina-embeddings-v5.1-omni](https://huggingface.co/papers/2612.31221)**（Jina AI）发布 0.95B 和 1.56B 两个全模态嵌入模型，覆盖文本、图像、文档、视频、音频。相比上一版，五个基准均分涨 5.3 和 3.3 分，视频涨得最多（+12.0、+8.4），多语种文本和文档检索没退步。支持 Matryoshka 截断（只取前若干维也能用）和低比特量化。

## 本期观察

**「分数涨了」需要拆开看。** 今天两篇精读用的是同一个思路：把总分拆成不同来源，再看真正关心的那部分有没有动。VideoGym 拆的是泛化层级，发现涨分全在「熟悉的题型」里。WSP 那篇拆的是格式和内容，发现涨分全在格式上。VideoGym 还顺带发现，前人好看的「域外」分数来自两处：测试集多是同规则放大，打分器又太松。对任何做后训练的团队，这意味着评测里应该常备一个「拆分」视角。

**数据本身的结构比数量更重要。** Spinning Straw into Gold 里，少量程序生成、保证正确的推导，胜过同等数量的模型生成样例。模型合并那篇显示，同样的曝光量，平分到两个分支就比集中在一个分支保留得好得多。SOLO 则把已有的离线轨迹改成「找替换」的任务，不加新数据就能做 RL。三篇都说明：怎么组织数据，常常比多加数据更划算。

**视频模型被同时当成推理器和世界模型，但两件事要求不同。** VideoGym 显示一次性去噪所有帧的视频模型跟不住多步状态变化。Claws 则显示，只要每一步把状态取整成离散值，单步模型就能精确滚动几千步。两者合起来看，「显式的逐步状态」可能是视频模型从渲染走向推理缺的那一环。GenMap 是另一条路：不让视频模型推理，只借它学到的跨视角关系做 3D 重建。

## 留给后续的问题

- 用严格验证器而不是松打分器做视频 RLVR，组合泛化会不会从 0 抬起来？VideoGym 作者把它列为下一步。
- FCS 拆分用在更大模型和 GRPO 自身上，现有 RL 论文报告的涨分里有多少是格式？
- 模型合并的「独有事实丢失」在金融、法律这类长尾知识密集的场景里有多严重？事后能否用逐条事实的 ΔNLL 筛查补救？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.19990](https://huggingface.co/papers/2612.19990) | Can Video Generation Models Really Learn to Reason? |
| [2612.25872](https://huggingface.co/papers/2612.25872) | Can Weight-Space Programming Replace GRPO for LLM Post-Training? |
| [2612.30946](https://huggingface.co/papers/2612.30946) | CoTWatch: Activation Oracles as Chain-of-Thought Monitors |
| [2612.13841](https://huggingface.co/papers/2612.13841) | Cloning Atari Worlds: Learning Games in the Weights |
| [2612.30317](https://huggingface.co/papers/2612.30317) | Accounting for Seed Noise in Language Model Pretraining: From Checkpoint Spread to Proxy Recipe Rankings |
| [2612.30467](https://huggingface.co/papers/2612.30467) | Weight Averaging Silently Drops Exclusive Knowledge: Retention and Allocation in Language Model Merging |
| [2612.29448](https://huggingface.co/papers/2612.29448) | RankGPO: Efficient Reward Alignment for Video Flow Models via Listwise Ranking |
| [2612.30465](https://huggingface.co/papers/2612.30465) | Learning Spatial-Pyramid Visual Representations for Autoregressive Image Generation |
| [2612.04365](https://huggingface.co/papers/2612.04365) | Spinning Straw into Gold: Small Amounts of Synthetic Derivations Improve Reasoning in Instruction-Tuned Models |
| [2612.31328](https://huggingface.co/papers/2612.31328) | SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions |
| [2612.22925](https://huggingface.co/papers/2612.22925) | GenMap: Scaling Feed-Forward 3D Reconstruction with Video Generative Priors |
| [2612.31221](https://huggingface.co/papers/2612.31221) | jina-embeddings-v5.1-omni: Improving Embeddings Across Tasks and Modalities |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-21 17:42 UTC（`date -u`，周一）；`runlog check` 输出 RUNLOG OK，早班 hf（07:57 start / 08:08 done）已完成，故本份为当日第二份，后缀 `b`。只覆盖早班快照 `hf95` 之后新出现的 id，早班 digest 未改动。
- 抓取目录 `hf96/`（先在 `/tmp/hf96`，结束后 `cp -a` 到 `~/fetch-cache/hf96`）。读取 17:42 UTC，取 12-11、12-14…12-22 共 10 个桶。

#### 桶读数

| 桶 | hf95 | hf96（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11 | 50 | 50 | 0 | 0 |
| 12-14 | 48 | 48 | 0 | 0 |
| 12-15 | 48 | 48 | 0 | 0 |
| 12-16 | 39 | 39 | 0 | 0 |
| 12-17 | 46 | 46 | 0 | 0 |
| 12-18 | 58 | 58 | 0 | 0 |
| 12-19 | 0 | 0 | — | — |
| 12-20 | 0 | 0 | — | — |
| 12-21 | 20 | 32 | 12 | 0 |
| 12-22 | 非列表 | 非列表（错误对象：date ≤ 2026-12-21） | — | — |

窗口唯一 321 篇，跨桶移动 0；与 hf95 共有的 309 篇 upvote 37 涨 / 1 跌 / 271 平。

#### 抓取前的预测（`hf96/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-21 桶 | 点 35，[25,50] | 32 | 成立 |
| 12-22 桶 | 非列表 | 非列表 | 成立 |
| 12-18 及更早 | +0–2 | +0 | 成立 |
| 12-19、12-20 | 0 | 0 / 0 | 成立 |
| A | 点 15，[5,30] | 12 | 成立 |
| 12-21 消失 | 0–3 | 0 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf95` 新出现的 id | 12（全在 12-21 桶） |
| B | 这 12 篇中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 12 |

- 精读全文：两篇 `huggingface.co/papers/{ID}.md` 均为真全文（155,969 / 81,619 字节，非 52,630 外壳）。表格数字从 arXiv HTML 的 `ltx_table` 解析。配图取 HTML `<img src>`：`2612.19990v1/figures/01_generalization.png`、`2612.25872v1/fig1_compare.png`。
- 「训练工程」两篇（2612.30317、2612.30467）同为北航 Jinyu Tian 单作者，正文按一个信号处理。

---

**落盘核验（照抄脚本输出）**：① ids cited 12 not in window []   [checked 12-21 17:50 UTC vs snapshot ~/fetch-cache/hf96 (10 buckets, mtime 12-21 17:42–12-21 17:42 UTC)] · ② References label↔title mismatches 0 · ③ figs referenced 2 unresolved [] unreferenced [] · ④ table rows 12 upvote mismatches []   [vs snapshot ~/fetch-cache/hf96 (10 buckets, mtime 12-21 17:42–12-21 17:42 UTC)] · ⑤ 正文引用 12 个 id、不在 references.bib 里 0 []

首次核验 ② 报 6 处 label 与原题不符（VideoGym、WSP vs GRPO、Claws 用了简称）；改为以原题开头的 label 后为 0。

入库明细：12/12 OK，0 次失败重试，文献库 3769→3781 条；`bib_index.py` 重建索引（3781 entries across 11 topics）。

</details>
