# HF 每日论文 · 8 月 18 日（第三份）：别让 LLM 自己给自己打分，给它配一个外部参照

> 本份覆盖 08-18 当日新进 Hugging Face Daily Papers、且同日前两份（[[2026-08-18-hf-daily-papers-aug14-18]]、[[2026-08-18-hf-daily-papers-aug18b]]）没写过的 3 篇。

## 今天看什么

- **LLM 做科学发现，别信它对自己提案的打分。** [Large Discovery Models（LDM）](https://huggingface.co/papers/2608.15669) 让 LLM 负责提候选，另配一个会报不确定性的贝叶斯代理模型来估计好坏并决定试哪个。神经网络训练、抗体设计、分子优化三个场景都明显好于「LLM 自己反思」的基线。**值得读。**
- **多参考图生图，难点在「拆开」和「贴属性」，不在构图。** [TRACE-Bench](https://huggingface.co/papers/2608.16765) 把多参考提示写成四种算子的组合公式，测了 9 个模型：最好的模型属性保真度也只有 0.74。它还能像查 bug 一样一层层定位失败出在哪张参考图上。
- **合成视频数据：可控比量大更值钱。** [WorldRover](https://huggingface.co/papers/2608.15659) 用 Unreal Engine 渲染分钟级探索路线，同一路线可从三种视角、不同环境状态重放，并附深度、轨迹、光流等真值。但摘要里没有任何下游效果数字。
- 三篇领域不同，做的是同一件事：内部信号不可靠或者缺失时，引入一个不由被评方控制的外部参照。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Large Discovery Models](https://huggingface.co/papers/2608.15669) | LLM 提候选 + 贝叶斯代理模型估值与不确定性，做开放式科学搜索 | 10 |
| 2 | [TRACE-Bench](https://huggingface.co/papers/2608.16765) | 用四算子公式分解并诊断多参考图像生成 | 3 |
| 3 | [WorldRover](https://huggingface.co/papers/2608.15659) | Unreal Engine 合成视频数据引擎，附几何与轨迹真值 | 1 |

## 精读 1：大型发现模型（Large Discovery Models: Empirically-grounded Model-Based Open-Ended Search，10▲）

作者：Zhongwei Yu、Yan Song、Xue Yan 等，arXiv 08-16。只读了摘要和一张图。

**一句话**：LDM 让生成模型负责提出和改进候选设计，用一个随实验数据不断更新、能给出不确定性的贝叶斯非参数代理模型来估值和挑选，在神经网络训练、抗体设计、分子优化上都明显好于只靠 LLM 反思或传统统计搜索。

**它要解决什么问题**：科学发现是在巨大的设计空间里找好东西（更好的训练配方、结合更强的抗体）。LLM 对这类空间有很强的先验，能提出像样的候选。但原文指出，LLM 的似然和自我评估**既不能可靠代表真实目标，也给不出校准过的不确定性**，在「训练数据之外的新颖候选」上尤其如此。而开放式发现要找的恰恰全是新颖候选，所以让 LLM 自己评自己的提案，在这里最危险。

**怎么做的**：

1. **生成模型**提出并精化候选。
2. **贝叶斯非参数奖励代理模型**（surrogate，一个便宜的预测器，替代昂贵的真实实验来估计候选好坏）预测性能，并给出不确定性。
3. 代理模型产出一个**考虑不确定性的价值**，用来引导候选的生成、精化和选择（既看预测有多好，也看有多不确定、值不值得试）。
4. 每做一次真实实验，**发现记忆**和代理模型都随之更新。

![图 1：LDM 的工作流](2026-08-18-hf-daily-papers-aug18d/ldm-workflow.png)
*这张图看什么：生成模型、代理模型和实验观测构成一个循环。生成模型只管「提」，好坏和不确定性由代理模型和真实实验给出。（没读正文对该图的说明，这里只当结构示意。）*

**结果**（相对「只用 LLM 反思」或传统统计搜索）：

| 场景 | 提升 |
|---|---|
| 神经网络训练 | 验证 BPB（每字节比特数，越低越好）的降幅是基线的 2.4 倍 |
| 抗体设计 | 结合能相对降低 18.2% |
| 分子优化 | 多目标性能相对提升超过 60% |

三个领域都有明显提升，说明「LLM 提、外部模型评」这种分工在不同领域都能用。

**要打折扣的地方**：

- 只读了摘要；三个场景各只给一个数字，不知道重复次数、随机种子和区间，而这三个领域方差都很大。
- 「LLM-only reflection」基线的具体设置未知；基线有没有被同样认真地调过，会显著影响这类比较。
- 和贝叶斯优化、主动学习这些经典方法的关系没读到。
- 代理模型随新观测更新，生成模型又被它引导，这是一个闭环。被用来做优化目标的评估器可能会被慢慢「钻空子」，摘要没提这一点。

**对我们有什么用**：凡是让 LLM agent 自己判断「这个方案好不好」的流程（自动实验、自动调参、金融策略搜索），都可以借鉴这个分工：LLM 只负责提，好坏交给一个外部的、会报不确定性的估计器和真实反馈。

## 精读 2：把多参考图像生成拆开来诊断（TRACE-Bench: Decomposing and Diagnosing Multi-Reference Image Generation，3▲）

作者：Haoran Wang、Chaofan Ma、Ran Yi、Lizhuang Ma，arXiv 08-17。只读了摘要和一张图。

**一句话**：TRACE-Bench 把任何多参考图提示写成四种算子的组合公式，用「算子槽位数」当难度轴，测了 9 个主流模型，发现瓶颈在「解耦」和「属性绑定」而不是场景组合，最好的模型属性保真度只有 0.74。

**它要解决什么问题**：多参考图生成是给模型几张参考图（一辆车、一个人、一只狗、一种画风），让它合成一张图。现有基准按预先定义的任务类型（比如「主体组合」）来组织，原文的批评是：在这种组合式设定下，按类型划分会导致**覆盖零碎、复杂度失控、几乎没有诊断价值**。只给一个总分，看不出模型到底坏在哪一步。

**怎么做的**：

1. 定义四个算子：**f 锚定**（Anchor，把某张参考图里的主体固定下来）、**g 解耦**（Disentangle，从参考图里只抽出某种属性，如画风）、**⊕ 施加**（Apply，把属性加到主体上）、**C 组合**（Compose，把多个主体放进同一场景）。
2. 任何多参考提示都写成这些算子上的一个公式，**槽位数**（1–8）就是它的结构复杂度。这样难度是连续的，而不是离散的类型标签。
3. 用 631 个公式模板和约 4,000 张参考图（多种艺术风格和真实主体）生成约 1,600 个评测案例。
4. 失败时可以递归定位：先摘掉一个算子看失败是否消失，再拆开组合，把责任落到某个具体锚点上。

![图 2：一次递归失败定位的诊断树](2026-08-18-hf-daily-papers-aug18d/trace-diag-tree.jpeg)
*这张图看什么：根节点是「三个主体组合 + 卡通画风」（f₁ 老爷车、f₂ 女性、f₃ 穿礼服的柯基），有两处失败。第一步去掉画风 g_style，三处都通过；第二步把组合拆开、其余用文字描述，三个叶子里只有 f₁ 老爷车仍失败。失败就这样被一层层落到具体的算子和参考图上。*

从图上看，f₁ 在去掉画风后的组合里通过，单独测时却失败。如果这个读法对，说明一个算子可能在组合中成功、孤立时反而失败。但没读正文说明，不排除看错了标注位置，这里不作结论。

**结果**：

| 项 | 内容 |
|---|---|
| 评测规模 | 约 1,600 个案例，槽位数 1–8，9 个主流模型 |
| 主要瓶颈 | 解耦（g）和属性绑定（⊕），而不是场景组合（C） |
| 最好模型的属性保真度 | 0.74 |

原文说这些是「整体打分看不到的洞察」。也就是说，模型把几个东西摆进同一画面已经不难，难的是只抽出参考图的某个属性、再准确贴到对的对象上。

**要打折扣的地方**：

- 只读了摘要和一张图；9 个模型的名单和分数表没读。
- 四个算子的形式化定义、公式怎么驱动自动评分，都没读到。

**对我们有什么用**：评估 agent 或多模态系统时，「总分」之外最好有一个可组合的分解：能按复杂度分层，失败时能递归定位到具体环节。这比几个平行的过程维度标签更有诊断力。

## 其余论文

**合成数据**

- **WorldRover**：原文的诊断是，真实采集能给出一部分信号，但稠密几何和长程对应通常要靠估计或专门仪器；渲染能直接给出这些量，可现有合成资源很少在同一帧上同时提供它们，也不支持受控地改视角和外观。WorldRover-Engine 是一条 Unreal Engine 流水线，离线渲染分钟级路线，保留完整轨迹和场景几何；同一次探索可以从第一人称、第三人称、360° 全景三种相机、在不同环境状态下重放。据此做了 WorldRover-10M：RGB 配公制深度、相机轨迹和由轨迹导出的动作信号；第三人称子集另有稠密光流、带可见性的长程 2D/3D 点轨迹，以及一条与相机不同的角色轨迹。「同一路线换视角重放」是真实采集做不到的受控变量设计，这才是合成数据的独特价值。但摘要里没有任何「用它训出来更好」的数字，目前是资源贡献，不是方法贡献。只读摘要（结尾被截断）。

## 本期观察

**三篇在做同一件事：给不可靠或缺失的内部信号配一个外部参照。** LDM 不信 LLM 的自评，配了带不确定性的贝叶斯代理模型；TRACE-Bench 不信整体打分，配了四算子公式和诊断树；WorldRover 面对的是真实采集里根本没有的稠密几何，用渲染直接给真值。动机分别是「不可信」「看不清」「不存在」，对策都是引入一个不由被评方控制的外部结构。这是我们的归纳，三篇互不引用，而且都只读了摘要。审方案时可以直接问一句：这里的参照是被评方自己产生的，还是外部的？

## 留给后续的问题

1. TRACE-Bench 图 2 里 f₁「组合中通过、单独失败」的读法对吗？
2. LDM 三个场景的重复次数和区间是多少？
3. LDM 的代理模型在闭环里会不会被生成模型「钻空子」？
4. WorldRover 的数据训出来的模型到底好不好？

## 参考文献

| arXiv | 标题 | HF |
|---|---|---|
| [2608.15669](https://arxiv.org/abs/2608.15669) | Large Discovery Models: Empirically-grounded Model-Based Open-Ended Search | [papers/2608.15669](https://huggingface.co/papers/2608.15669) |
| [2608.16765](https://arxiv.org/abs/2608.16765) | TRACE-Bench: Decomposing and Diagnosing Multi-Reference Image Generation | [papers/2608.16765](https://huggingface.co/papers/2608.16765) |
| [2608.15659](https://arxiv.org/abs/2608.15659) | WorldRover: A Scalable Synthetic Video Data Engine for World Exploration with Rich Annotations | [papers/2608.15659](https://huggingface.co/papers/2608.15659) |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：08-18（周二）当日第三跑，约 08:3x UTC，承接同日 06:33 的 [[2026-08-18-hf-daily-papers-aug14-18]] 与 07:28 的 [[2026-08-18-hf-daily-papers-aug18b]]，距上一份 59 分钟。

#### 桶读数与日内曲线

| 日期桶 | 06:33 | 07:24 | 08:27 |
|---|---:|---:|---:|
| 08-17（周一） | 32 | 32 | 32（三次不动，收敛确认） |
| 08-18（当日） | 25 | 27 | 30 |

| 区间 | 时长 | 新增 | 速率 |
|---|---:|---:|---:|
| 06:33 → 07:24 | 51 min | +2 | 2.4 篇/h |
| 07:24 → 08:27 | 63 min | +3 | 2.9 篇/h |

这是第二天日内曲线（第一天是 08-14 的 3→11→24，速率 6.4 篇/h → 1.7 篇/h）。两天时刻窗口不同（08-14 是 02:05/03:19/10:50，本次是 06:33/07:24/08:27），只能比形状不能逐点比：两天都显示上午速率随时间下降或持平，08-14 凌晨的 6.4 篇/h 是目前最高值；本次 2.4–2.9 篇/h 落在 08-14 凌晨值与白天值之间，与「凌晨最高、之后递减」一致。

- 日期上限 guard 连续第八天既生效又不准（拉 08-19 返错误对象，却能取到 08-18 的 30 篇）。

#### 去重两个口径

| 口径 | 数字 |
|---|---:|
| A. 对比今天前两次抓取的 90 个 id | 3 |
| B. 对照最近 8 份 digest 的 104 个已引用 id | 37 |

差 12 倍，与上一份（18 倍）同因：早间那份 65 篇新增里只逐条引用了 Top 25。本次 37 − 3 = 34 ≈ 40 篇未引用，与上一份「差距 ≈ 上一份抓到但未引用的篇数」的归纳一致。正文只用 A。pub 日期：LDM 08-16，TRACE-Bench 08-17，WorldRover 08-16。

#### 与此前笔记的关联（原文的连环对照，移到这里）

- LDM 问题陈述原文：「Generative models such as LLMs provide expressive priors over such spaces, but their likelihoods and self-assessments are unreliable proxies for the objectives and calibrated epistemic uncertainty, especially for novel candidates outside the observed data distribution.」同时落在「不能信自我报告」与「自我评估何时可靠」两条线上，新增的限定是「在分布外新颖候选上最严重」。
- LDM 的外部代理是「让参照留在优化压力之外」一类的又一例，此前清单：Gaming 的未披露轴 / ProMax 只用训练截止日后的 commit / Articulated Object 的几何一致性验证器 / TailBooster 的领域运营包络 / CW-BASS v2 的「边界是既存操作阈值」/ PRISM 的冻结文本原型（[[2026-08-18-hf-daily-papers-aug18b]]）。LDM 的特点是参照显式携带不确定性。
- LDM 与早间记的 [Apodex Discovery](https://arxiv.org/abs/2608.11341)（31▲）互补：Apodex 是基准与环境（把真实问题变成可执行可验证的形式，HDS6 六个过程维度），LDM 是方法。合起来说明「开放式科学发现」本周同时在评测侧与方法侧动。
- TRACE-Bench 诊断原文：「existing benchmarks remain organized around predefined task types (e.g., "subject composition"), which are ill-suited to this combinatorial setting and lead to fragmented coverage, uncontrolled complexity, and little diagnostic value」；结果原文：「Evaluating 9 leading models reveals insights invisible to holistic scoring: the primary bottleneck lies in disentanglement (g) and attribute binding (⊕) rather than scene-level composition (C), with even the best model scoring only 0.74 on attribute fidelity.」
- 「只报最终成功率等于没报」的第四个独立领域：① AI 研发 agent（Beyond Final Scores：Solution Framing / Execution / Feedback Control，「distinct process bottlenecks behind similar final outcomes」）；② 真实世界发现（Apodex 的 HDS6：Tools / Repair / Alternatives / Coherence / Evidence / Scope，明写 independently of final-task success）；③ 机器人操作（PRM-as-a-Judge：failure-side progress / post-drawdown recovery / success-side execution quality）；④ 多参考图像生成（TRACE-Bench 四算子 + 槽位数复杂度轴 + 诊断树）。TRACE-Bench 多给的是「可组合的代数结构」而非平行过程标签。
- 诊断树图符号表：f₁ Vintage Car / f₂ Woman / f₃ Tuxedo Corgi / g_style Cartoon Art Style；根节点 N₀: C(f₁,f₂,f₃) ⊕ g_style，「Remove g_style」→ N₁: C(f₁,f₂,f₃)，「Decompose C(·), others as text」→ N₂ₐ/N₂ᵦ/N₂ᶜ。
- WorldRover 诊断原文：「Real capture can provide some of these signals, but dense geometry and long-range correspondence usually rely on estimation or specialised instrumentation. Rendering provides these quantities directly, yet existing synthetic resources rarely combine them on the same frames while also supporting controlled changes of viewpoint and appearance.」与早间 H2R-Bench（机器人演示数据昂贵难扩展）、上周 Stack Overflow −99%（公开人类语料枯竭）同属数据供给问题；本周「数据从哪来」的三个答案：只用可许可语料（DFM Mimir v1）、去实体书里找（Simon 记的亚马逊训练设施）、合成渲染（本篇）。此前合成数据讨论（TailBooster 的极值增强、Mechanist 的合成数据传特质）都从「量」或「风险」角度说，没从「可控性」角度。
- 本期观察的原始表述：把「不能信自我报告 → 证据面」（Runtime Contract 的「验证器可访问外部参考状态但没有 agent 内部状态的访问权」/ Agentic Transaction 的「independently of the transient LLM context」）和「让度量/参照留在优化压力之外」（Gaming 的未披露轴 / ProMax / PRISM / CW-BASS v2）统一为同一动作的不同动机：不可信 / 会被腐化 / 不存在。
- 后续问题背景：「长程与 RL 结果方差极大」（Agentic Transaction 测出 σ/mean ≈ 0.48）；上周从 monitoring lifetime 学到「一个被用于优化循环的评估器有寿命」。

#### 核实局限

1. 三篇全部只读摘要（LDM 与 TRACE-Bench 各另读一张 arXiv HTML 配图：`workflow.png` 存为 `ldm-workflow.png`，`figs/diag_tree.jpeg` 存为 `trace-diag-tree.jpeg`）；方法节、消融、完整结果表、统计报告都没读。
2. 图 2 中 f₁「组合中绿、孤立中红」的读法未核实，只描述结构与可辨认的标注。
3. 属于归纳的地方：三篇共同做法这条主线；三个动机同一对策的统一；「合成数据优势在可控而非量」；LDM 代理闭环可能有 monitoring lifetime 问题。
4. 入库状态见 commit message。

</details>
