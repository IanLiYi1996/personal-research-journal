# HF 每日论文 · 8 月 18 日（第二份）：多目标 RL 别再给「已经学会的」分梯度

> 本份覆盖 08-18 当日新进 Hugging Face Daily Papers、且同日早一份（[[2026-08-18-hf-daily-papers-aug14-18]]）没写过的 2 篇，所以很短。

## 今天看什么

- **多个奖励一起训练时，梯度老往已经满分的目标上跑。** [SA-MRPO](https://huggingface.co/papers/2608.16072) 按每个目标的「饱和程度」重新加权优势值，把训练力气留给还有提升空间的目标。数学推理 15 组对比里有 12 组让更难的「答对」目标涨了，AIME24 最多 +5%。**值得读，尤其是它那张四条 rollout 的示意图。**
- **音频模型遇到强噪声，不训练也能纠偏。** [PRISM](https://huggingface.co/papers/2608.15037) 发现强噪声在表示空间里主要是一个低秩的平移，用冻结的文本原型当参照做闭式修正，推理时只多一次矩阵乘法，UrbanSound8K 上比零样本基线高 12.94 个百分点。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [SA-MRPO](https://huggingface.co/papers/2608.16072) | 多奖励 RL 里按饱和程度重加权优势，别把梯度浪费在已学会的目标上 | 4 |
| 2 | [PRISM](https://huggingface.co/papers/2608.15037) | 音频–文本模型在强噪声下的免训练测试时适配 | 0 |

## 精读：学「还没会的」，别学「已经会的」（Learn What's Left, Not What's Mastered / SA-MRPO，4▲）

作者：Yixuan Wang、Yifei Chen、Haichao Zhang 等，arXiv 08-17。只读了摘要和 arXiv HTML 里的一张图。

**一句话**：SA-MRPO 在多奖励强化学习里，把每个奖励目标单独标准化，并按它离饱和有多近给优势打折甚至翻转符号，让梯度流向还有余量的目标；数学推理上，15 组对比里 12 组让更难的「答对」目标优于 GDPO。

**它要解决什么问题**：训练推理模型时常同时给两三个奖励，比如「格式对不对」和「答案对不对」。格式很快就接近满分，答案正确率却还在地板上。原文的诊断是：训练仍然**把梯度预算分给已经解决的目标，而不是还有空间的目标**。更糟的是，把多个奖励合成一个数再算优势（GRPO 的做法，即在同一题的一组回答里按相对好坏给分）会抹掉信息：奖励构成不同的两条回答，可能拿到一模一样的优势值。

**怎么做的**：

1. 每个奖励目标**各自**在组内标准化，而不是先加总再标准化。
2. 按目标的饱和程度重新加权：已经接近天花板的目标，贡献被打折；必要时可以**把一条更新的符号翻过来**，而不只是缩放大小。
3. 在两目标、三目标的数学推理奖励组合上和 GRPO、GDPO 比较。

![图 1：四条 rollout、两个奖励目标（format 已饱和 s₁=0.98，correctness 未饱和 s₂=0.02），以及 GRPO、GDPO、SA-MRPO 分别给出的优势值](2026-08-18-hf-daily-papers-aug18b/sa-rollout.png)
*这张图看什么：看高亮的 rollout 2 和 3。GRPO 给它们相同的 0.00；GDPO 给两条都是正值，而且给答案 0 分的那条更多；只有 SA-MRPO 把两条都判成负的。*

图里的数字如下（从图上抄录）：

| | rollout 1 | rollout 2 | rollout 3 | rollout 4 |
|---|---:|---:|---:|---:|
| format（已饱和） | 97/100 | 99/100 | 100/100 | 98/100 |
| correctness（未饱和） | 0/100 | 1/100 | 0/100 | 5/100 |
| GRPO 优势 | −1.41 | 0.00 | 0.00 | +1.41 |
| GDPO 优势 | −2.07 | +0.20 | +0.61 | +1.25 |
| SA-MRPO 优势 | −0.74 | −0.23 | −0.69 | +1.65 |

两点最值得记。第一，GRPO 让答对 1/100 和 0/100 的两条拿到同样的 0.00，**不同的奖励构成被压成同一个数**。第二，GDPO 给答案 0 分的 rollout 3 更大的正优势（+0.61 > +0.20），原因是它在已饱和的格式上拿了满分。也就是说，它在奖励「把已经会的做得更好，真正重要的却是 0 分」。SA-MRPO 反过来给这两条负优势，正是论文说的「可以翻转更新的符号」。

**结果**：

| 项 | 内容 |
|---|---|
| 设定 | 数学推理，两目标和三目标奖励组合 |
| 主结果 | 15 组基准对比中 12 组，在更难的 correctness 目标上优于 GDPO |
| 最大增益 | AIME24 上最多 +5% |
| 已满足的目标 | 论文称「经验上保持了」它们的表现 |
| 自适应推理 | 准确率也有提升（摘要在此处被截断，没拿到数字） |

**要打折扣的地方**：

- 只读了摘要和一张图；方法细节、消融、是否报了随机种子或置信区间都不知道。
- 「15 组里 12 组」没说另外 3 组是变差还是持平。
- 「不损害已饱和目标」是观察结果，不是设计保证。既然机制会给饱和目标打折甚至翻符号，值得追问它什么时候会失效。翻转符号本身也意味着更高风险，论文把它当作贡献明确写出。
- arXiv HTML 里还有一张 γ 超参扫描图没读。如果方法对自己的超参很敏感，那只是把一个调参问题换成了另一个。

**对我们有什么用**：凡是用「组内相对优势」（GRPO 一类）做多目标训练，都可以先问两件事：组是按什么划分的？有没有哪个维度在组内被合成一个数后丢掉了？此外，如果某个目标一直不涨，先看是不是梯度都被已经饱和的目标吃掉了。

## 其余论文

**音频鲁棒性**

- **PRISM**：音频–文本基础模型在强声学噪声下的测试时适配（TTA，推理时根据输入调整模型）。作者提出「仿射噪声假设」：强噪声在多模态表示空间里造成一个低秩的仿射平移，超过 90% 的失真能量集中在前 60 个主成分。方法既不训练、也不需要源数据：拿冻结的文本原型当几何参照，做三步闭式修正，合成一个静态投影矩阵，推理时只多一次矩阵–向量乘法（0.0009 ms）。UrbanSound8K 上比零样本基线高 12.94 个百分点，比一个用了特权噪声提示的「oracle 辅助」TTA 基线还高 9.41 个百分点。作者批评基于梯度的 TTA 会「强化噪声而不是信号」，即模型拿自己的预测反复更新，错误会自我放大。论文还主动指出了自己方法的一种原理性失效（「Polyphonic Trap」：子空间收缩在宽带类别上会出问题），并用置信度感知回归来处理。只读了摘要；「90% 能量在前 60 个主成分」的测量方式没核实，主结果只看到一个数据集。

## 本期观察

**「预算分错地方」不只发生在推理时，也发生在训练时。** SA-MRPO 说的是梯度：已经满分的格式目标继续拿走梯度，真正重要的答案正确率一直在 0–5/100 徘徊。这种问题不表现为慢或贵，只表现为「某个目标一直不涨」，所以最容易被忽略。

**参照物放在优化之外，往往更可靠。** PRISM 的做法是不去优化，直接用本来就有的冻结文本原型当锚点；它批评的梯度式 TTA 恰好是「拿自己的输出优化自己」。两篇都提醒：在被优化的那个数之外，留一个不随优化变化的参照。

## 留给后续的问题

1. SA-MRPO 对超参 γ 有多敏感？
2. 「15 组里 12 组」之外的 3 组是什么情况？有没有报种子或区间？
3. 「不损害已饱和目标」在什么条件下会失效？
4. PRISM 的「低秩仿射平移」在别的噪声类型、别的模态上还成立吗？

## 参考文献

| arXiv | 标题 | HF |
|---|---|---|
| [2608.16072](https://arxiv.org/abs/2608.16072) | Learn What's Left, Not What's Mastered: Saturation Aware Advantage Reweighting for Multi-Reward Policy Optimization | [papers/2608.16072](https://huggingface.co/papers/2608.16072) |
| [2608.15037](https://arxiv.org/abs/2608.15037) | Prototype-Rectified Iterative Self-supervised Manifold Denoising under Severe Acoustic Shift | [papers/2608.15037](https://huggingface.co/papers/2608.15037) |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：08-18（周二）当日第二跑，约 07:3x UTC，承接同日 06:33 的 [[2026-08-18-hf-daily-papers-aug14-18]]，间隔 51 分钟。

#### 桶读数

| 日期桶 | 早间 06:33 | 本次 07:24 |
|---|---:|---:|
| 08-17（周一） | 32 | 32（不动，已收敛） |
| 08-18（周二，当日） | 25 | 27（+2） |

prompt 的时段假设第三次与实际不符：它写「第一次在 07:57」，而早间那份实际是 06:33 写的，本次是 07:24，还没到 07:57。教训：cron prompt 里的时段假设不可信，以 `date` 为准（前两次是「第二跑」框架落在了当日第一份上）。

#### 去重两个口径

| 口径 | 数字 |
|---|---:|
| A. 对比早间抓取的 88 个 id | 2 |
| B. 对照最近 8 份 digest 的 104 个已引用 id | 36 |

差 18 倍，原因：早间那份窗口有 65 篇新增，按工作流只取 Top 25 精选，40 篇抓到但未逐条引用，口径 B 把它们算成了新增。这正是 prompt 里「不要只报对照已引用 id 去重后的新增数，后者会虚高」所防的情形。两口径差距约等于「上一份抓到但未引用的篇数」，可当作上一份覆盖率的指标：08-14 那次两口径一致（都是 8），因为那份把 15 篇新增全部引用；本次覆盖率 25/65 ≈ 38%。正文只用 A。

- 日期上限 guard 连续第七天既生效又不准（拉 08-19 返错误对象、声称上限 `2026-08-18T00:00Z` 却能取到 08-18 的 27 篇）。
- 桶 / pub 日期：SA-MRPO 08-18 / 08-17；PRISM 08-18 / 08-15。

#### 与此前笔记的关联（原文的连环对照，移到这里）

- 早间那份趋势 §2：「算力分配」在三个层面被测出是错的。题目之间（R³-Bench：72 格里 71 格 oracle 严格更高，连平均分配都能在 6 个模型里的 4 个上打败模型自己的分配）；单题之内·模型侧（CaRL，08-14：vanilla 拒答率 0%）；单题之内·默认配置侧（Simon Willison 实测 Qwen3.8-27B 默认 `xhigh` 让「画一个圆」也进 22K token 推理）。SA-MRPO 的诊断句「training continues to allocate gradient budget to already-solved objectives instead of focusing on those with greater remaining headroom」是第四个层面：训练·目标之间。四个层面是同一失效模式的归纳（四篇互不引用，属推断）。可用的检查问题：「这个系统在把预算（算力/梯度/token）分给什么，凭什么认为那是该分的地方？」
- 「一个数掩盖一个结构」此前的例子在评测层（A²E 的 `correctness` 整片淡色 / BDH-CQ 的 pair 准确率掩盖 task 准确率 / VibeLifeBench 的 σ=10.0）和训练监控层（苏剑林的 Valid Loss 掩盖 benchmark）；SA-MRPO 的图在优势估计这个更内层的位置。
- 与早间深读的 ClawGym II 同族：ClawGym II「we define each optimization group by a task–harness pair rather than by the task alone ... their advantages are normalized within separate task–harness groups. This prevents harness-dependent interaction patterns and reward distributions from distorting relative advantage estimation.」；SA-MRPO「standardizes each reward objective independently」。两篇互不引用，修的都是 group-relative advantage 的分组/标准化口径。
- PRISM 对梯度式 TTA 的诊断（「which reinforces noise rather than signal」）对应 08-12 归纳的区分：多条独立 rollout 的一致性可靠 vs 同一个被反复优化的标量腐化。PRISM 的冻结文本原型属于「让度量/参照留在优化压力之外」一类（此前记的：Gaming 的未披露轴 / ProMax 只用训练截止日后的 commit / Articulated Object 的几何一致性验证器 / TailBooster 的领域运营包络 / CW-BASS v2 的「边界是既存操作阈值而非对着 mIoU 调出来的值」），归类属推断。
- Open Question 2 的背景：「长程/RL 结果方差很大」（Agentic Transaction 测出 Claude Code 三次运行 σ=30.9）。Open Question 3 对应同日早些时候从 DarwinX 学到的「preserve 必须是契约而不是观察」。

#### 核实局限

1. 真新增 2 篇，两篇都只读摘要，SA-MRPO 另读了 arXiv HTML 里的一张配图（`rollout.png`，存为 `sa-rollout.png`）；方法节、消融、统计报告都没读。
2. 图 1 的数字是从图上抄的（原图是渲染好的表格），按行逐个核对过，若有误差以原图为准。
3. 下载但未引用的 `gamma_sweep_smooth.png` 已删，因为没读它；列入后续问题 1。
4. PRISM 摘要结尾被截断。
5. 入库状态见 commit message。

</details>
