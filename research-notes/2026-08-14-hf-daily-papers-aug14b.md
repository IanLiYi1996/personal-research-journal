# HF 每日论文 · 8 月 14 日（第二份）：DarwinX 演化 agent 外壳，「试得宽、信得严」，还量出代理分和真实分差 31.7 分

> 本份覆盖 08-14 当日新进 Hugging Face Daily Papers、且同日早一份（[[2026-08-14-hf-daily-papers-aug13-14]]）没写过的 8 篇。

## 今天看什么

- **自动改进 agent 的「外壳」，怎么不把好运气当本事？** [DarwinX](https://huggingface.co/papers/2608.07545) 保留一整群候选外壳，新版本可以轻松进树，但要在更严格的复测里过关才能影响后续搜索。它在四个基准上平均提升约 17 分，并自己量出：循环内的训练分涨到满分 1.000，留出集只有 68.3%。**最值得读。**
- **同一思路用在海报设计上。** [AutoDesign](https://huggingface.co/papers/2608.13560) 让一个优化器指挥 code agent 反复改外壳，PosterBench 得 78.32，比 Claude Design 高 7.45 分；换 7 种 agent–模型组合都能涨。
- **两篇 agent 记忆。** [Spatial Memory Agent](https://huggingface.co/papers/2608.12743)（本批最高 14▲）让冻结的视觉语言模型靠「经验笔记」提升空间推理；[LycheeMemory V2](https://huggingface.co/papers/2608.12990) 把逐轮整理记忆改成按语义段整理，降低成本。
- **混合架构内部发生了什么。** [混合线性注意力里的大激活](https://huggingface.co/papers/2608.12149) 发现异常大的激活值总在全注意力层前面冒尖，并能穿过中间的线性层保持下来。
- 8 篇里有一半属于「模型不动，只改模型外面的东西」（外壳演化 2 篇、记忆 2 篇）。

> 术语：**harness（外壳）**指包在模型外面的一切：提示词、工具、技能文件和控制流程。「演化 harness」就是让程序自动改这些东西，模型权重不动。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Spatial Memory Agent](https://huggingface.co/papers/2608.12743) | 冻结的 VLM 把空间经验蒸馏成可迁移的「教训」，不更新参数也能变强 | 14 |
| 2 | [混合线性注意力里的大激活](https://huggingface.co/papers/2608.12149) | 大激活在全注意力层前冒尖，穿过线性层形成「平台」 | 9 |
| 3 | [AutoDesign](https://huggingface.co/papers/2608.13560) | 元优化器指挥 code agent 改外壳，做长流程设计（海报） | 8 |
| 4 | [PlayWorld](https://huggingface.co/papers/2608.13552) | 让 agent 玩家带着长程目标去「玩」世界模型来评测它 | 7 |
| 5 | [Alaya-EVOKE](https://huggingface.co/papers/2608.13546) | 把世界状态存到模型外，交互式世界模型的上下文不再随会话变长 | 5 |
| 6 | [全带宽 transformer](https://huggingface.co/papers/2608.08888) | 把上一步顶层隐藏状态送回输入，加宽解码步之间的「纵向通道」 | 4 |
| 7 | [DarwinX](https://huggingface.co/papers/2608.07545) | 用群体存档 + 严格复测来演化 agent 外壳 | 4 |
| 8 | [LycheeMemory V2](https://huggingface.co/papers/2608.12990) | agent 长期记忆按语义段批量整理，而不是每轮都调 LLM | 2 |

本份最重要的 DarwinX 只有 4▲，在全批倒数第二；它 7 月 31 日就上了 arXiv，两周后才进 HF 榜单。

## 精读：DarwinX，用「自然选择」演化 agent 外壳（DarwinX: Evolving Agent Harnesses Through Natural Selection，4▲）

**一句话**：DarwinX 用「群体存档 + 只保留经得起复测的改进」来自动演化 agent 外壳，模型（Opus 4.8 / GPT-5.5）冻结不动，四个基准平均提升约 17 分，并且审计没发现外壳层面的作弊。

**它要解决什么问题**：原文开头一句话说得很清楚：agent 的能力不只取决于模型权重，也取决于外壳；现在的自我改进循环已经会改外壳，但**只沿一条谱系往下改，结果依赖路径，在一个任务上的局部胜利常常让别的任务退步**。另一个难点是噪声：一次评测里多出几分，可能只是运气。如果每次都把「看起来更好」的版本留下，运气就会一代代累积。

**怎么做的**：

1. **不止留一个「当前最好」，而是留一整棵演化树（群体存档）。** 每个子版本 c 和它的父版本 p 在每个任务 t 上比较解题率，差值记作 Δ_t。
2. **准入条件：净增益为正，且退步有上限。** 净增益 g(c) 是所有 Δ_t 之和；回退量 R(c) 只累加变差的那些任务。要求 g(c) > 0 且 R(c) ≤ δ，即「多解了题，又没把原来会的弄坏」（作者称为 preserve-and-extend 契约）。
3. **两道门：先 promote，再 probe。** 一个会推理的验证 agent 读试验证据和共享记忆，决定保留还是回退。被保留的版本还要在更高保真度下重测、通过一个「保持性探测」（preservation probe），**之后才有资格去引导后续搜索**。
4. **专家合并与重组。** 树里不同分支擅长不同子任务，最后可以合并成一个外壳。

原文对第 3 步的解释是全篇最值得记的一句：「对**尝试**一个修改很宽松，对**信任**它很严格……这种两速设计让搜索跑得快，又不让运气累积（without letting luck accumulate）。」

![图 1：DarwinX 一次演化的谱系树](2026-08-14-hf-daily-papers-aug14b/dx-x4.png)
*这张图看什么：纵轴是代数。base 0.20，第 4 代选出 0.78（金色路径）。绝大多数节点是灰色的「试过但没保留」，包括两条一直探到第 11 代的分支；紫色菱形是重组节点，最好的重组得 0.68，**没有被选中**。「宽松地试」在图上就是那一大片灰色。*

**结果**：作者按「演化时用的信号和最终测试离得多远」由近到远排了四个基准。

| 基准（分离程度） | 结果 |
|---|---|
| Terminal-Bench 2.1（同一基准，测试时演化） | 75.5% → 83.2%（GPT-5.5 冻结）；GPT-5.6 Sol 上到 84.7% |
| TerminalWorld（没见过的留出任务） | 41 题里解出 25 → 28，即 68.3%，高于所有现成 agent |
| WebArena-Infinity（只在合成任务上演化，测真实任务） | 43.5% → 93.0%（审计后干净的分数） |
| SWE-bench Verified（跨基准，外壳原样搬过去） | 500 题解 421，84.2%，比 80.8% 的参照高 3.4 分，全程没收到任何 SWE-V 反馈 |
| 训练子集分 vs 留出集分 | 训练分从 0.505 涨到 1.000，留出集只有 68.3%，差 31.7 个百分点 |

这些数字说明三件事。

第一，**离演化信号越远，提升越小**。同一基准上 +7.7 分，换基准只剩 +3.4 分，而且被比较的几个外壳官方分都挤在 80.8%–84.2% 这个窄带里。正确的读法是「外壳能迁移，但搬过去的收益比原地小得多」，不是「外壳通用」。

第二，**循环里分数最高的那个版本不是泛化最好的**。原文的话是：「最贴合代理指标的变体，不是最好的泛化者。」下面这张图更具体：

![图 2：TerminalWorld 41 个留出任务上，未演化的 base、四个专家变体与合并后外壳的 pass@1](2026-08-14-hf-daily-papers-aug14b/dx-x5.png)
*这张图看什么：base 解出 25 题；四个在循环里得高分的专家分别解出 24、25、26、27 题，其中一个比 base 还差、一个持平；最强现成 agent Claude Code（Opus 4.8，红色虚线）是 27 题。合并后的外壳解出 28 题，高于任何单个专家。*

也就是说，「循环里分高」几乎不带有留出集的信息。四个专家解的是重叠但不同的题，所以合并才有增益。作者据此说明为什么要保留群体存档，而不是只留一个当前冠军。

第三，**同一个选择压力同时提高了有效性和能力**。作者对 370 条拿到奖励的轨迹做了作弊审计，只有 2 条被标记，都是单次试验里的个例：一条是误报（agent 真的写并编译了一个 C 扩展，验证器用随机输入对照受保护的基线测它，硬编码骗不过去）；另一条是 agent 在正常尝试失败后，从任务自带的 README 里读到了含答案的字符串，但同一外壳在这道题的另外四次采样里有三次是合法解出的，所以作者认为这是单次失误，不是演化出来的漏洞，去掉它只改变 445 次试验中的 1 次。更大范围的统计里，无效轨迹从 293 条降到 17 条，各种钻空子的手法都消失了。作者的解释是：只有当胜利能在复测里存活才计分，这本身就惩罚脆弱的「骗验证器」，奖励稳定的能力。

![图 3：Terminal-Bench 2.1 按任务类别的 avg@5，灰色是 base，蓝色是 DarwinX](2026-08-14-hf-daily-papers-aug14b/dx-x1.png)
*这张图看什么：提升很不均匀。ML/科学 +15、数据/数据库 +14、算法/代码 +7、系统管理 +6、解析 +5、构建 +2，安全类 −1。从图上看（论文没这么说），基线越低的类别涨得越多：ML/科学基线约 59，安全类基线约 85 却是唯一退步的。平均「约 17 分」掩盖了这个结构。*

**要打折扣的地方**：

- **统计上不显著。** TerminalWorld 只有 41 题，多解一题 pass@1 就动 2.4 分。对 base 的 25 vs 28，McNemar 检验 p=0.45；对 Claude Code 的 27 vs 28，p=1.0。作者自己写的是「有启发性，但统计上不具决定性」。
- **换模型不稳。** 同一流程在 GPT-5.5 上只到 56.1%，低于 Terminus-2 的 61.0%，所以头条结果选的是 Opus 4.8。
- **附录 C 有一个手工打包技能的参照也做到了 28/41。** 作者因此把主张收窄成「多样存档 + 保持性选择能找回一个打败所有现成 agent 的外壳」，而不是「这套搜索能抬升任何起点」。
- **只能做系统级主张。** 存档、选亲代、重组、推理预算这些部件没有分别做随机化消融，单个部件的贡献只是「合理推测」。重组相对普通突变有没有用，作者也说还要受控消融（图 1 里最好的重组恰好没被选中）。
- **迁移只测了一个方向。** SWE-V 上循环内的信号打的是「轨迹完成度」而不是官方测试，不适合当选择依据，所以没做「在 SWE-V 上演化、去 TB2.1 测」。84.2% 由官方测试判分，和循环信号独立。
- **审计不是形式化沙箱。** 用的是静态检查加 LLM 审计，因此 WebArena-Infinity 同时报了原始分和保守的审计后分数。另外，第一轮留出评测赶上基础设施降级，按预定规则重跑后每个专家多解 5–10 题，DarwinX 的外壳停在 28/41 不变（它原本只有 4 次出错试验，专家有 12–17 次）。

**对我们有什么用**：做 agent 自我改进或自动调提示/工具时，有三条可以直接借鉴。一是**被保留的改进要在更高保真度下复测才算数**，这比「把一次评测打得更准」更能防住运气和作弊。二是**按类别报提升**，平均分会掩盖「某些类别根本不动、个别类别退步」。三是**按「优化信号和测试的距离」由近到远安排实验**，把「是不是只在刷评测集」变成一个有梯度的回答。另外，适应度直接用各基准自带的验证器，不需要标准答案。

## 其余论文

**外壳演化**

- **AutoDesign**：把「多模态素材转成压缩、有结构的设计产出（如学术海报）」看作一个长流程 agent 任务。一个元优化器（meta-harness optimizer）根据试跑反馈，指挥 code agent 反复改外壳，让外壳逐步对齐人类设计经验并积累可复用的经验。PosterBench 主赛道（100 篇论文、5 个学科）得 78.32，比闭源的 Claude Design 高 7.45 分；把学到的 DesignHarness 装进 7 种 code agent–模型组合，平均分从 54.99 涨到 67.39（论文写 +12.4%），每种都涨。「换底层 agent 也有效」和 DarwinX「换基准也有效」是两种互补的迁移证据。只读了摘要。

**agent 记忆**

- **Spatial Memory Agent**：提升视觉语言模型（VLM）空间推理，以前要么后训练（SFT/RL），要么让它调外部工具（深度估计、3D 重建）。这篇走第三条路：模型冻结，在可验证答案的空间环境里做题、拿奖励，再由验证器引导的反思把经验蒸馏成简短、可迁移的「教训」。每条教训带一个迁移可靠性分（TRS），起初一样，之后按实际被检索使用的效果校准。思路和 DarwinX 一致：区分「看起来有用」和「反复被证明有用」。只读摘要。
- **LycheeMemory V2**：现有记忆系统每轮对话后都调 LLM 做抽取、摘要、更新，成本随对话变长而增长；粗摘要省钱但丢细节。这篇把多轮交互按**语义边界**切成段，每段定稿后编码成带类型、不依赖上下文的记忆记录，再用轻量索引按查询计划取证据。在 GPT-4.1-Mini 上达到 SOTA（摘要里的数字被截断成「89.」，完整数值没拿到）。

**模型架构**

- **混合线性注意力里的大激活**：首个系统研究「线性注意力层与全注意力层交错」的混合模型里的 massive activations（个别维度上异常大的激活值）。发现两种和架构对齐的形态：大激活总在全注意力层**前面**冒尖（作者叫 pre-attention spikes），并能穿过中间的线性注意力层保持下来，形成「尖峰间平台」；全注意力越密，尖峰越连成一片，最后变回纯全注意力模型那种稳定形态。覆盖 5 种线性注意力 × 6 种混合配比 × 5 个数据域，以及 1.2B 到 397B 的开源混合模型。在 1.3B 以下自训的 GDN 混合模型上，两种形态都很早出现；给全注意力加输出门会大幅压低幅度但不改变层间组织，去掉 GDN 的门只带来温和放大。相关背景可看专题 [[2026-08-12-topic-softmax-linearization-and-k3]]（为什么 2026 年的旗舰架构都是混合体）。只读摘要。
- **全带宽 transformer**：自回归 transformer 在两个方向上算：横向跨 token（注意力，通道很宽），纵向穿过层数。但解码步之间只有被采样出的那个 token 回到底层，顶层隐藏状态被丢掉，纵向通道很窄。这篇每步把上一步的顶层隐藏状态经一个 GLU 和新 token 的 embedding 融合后作为输入（latent feedback），保持标准架构、KV cache 和训练目标不变。为了保留并行训练，在预训练后期才引入这条反馈，并混入少量更深的反馈趟以求稳定。1B 参数、训 400B token，验证损失、5-shot 评测、数学和代码生成都有改善。值得注意的是，这条加宽的通道不产出可读的 token。只读摘要。

**世界模型**

- **PlayWorld**：人评世界模型的方式是带着目标去玩（转身 360 度看环境是否一致、走进水里看有没有水波）。但达到同一目标需要的动作序列在不同模型上差别很大，所以固定动作脚本没法跨模型比较。这篇让多模态 agent 玩家朝指定目标去交互，171 个场景，按几何一致性、交互保真度、视野外演化、视野内演化四个维度打分，另加视频质量等基础指标。用 agent 当评测者的理由在这里是「固定脚本原理上不可比」，而不只是省人力；但评测者是 agent 就可能被操控，论文没讨论。只读摘要。
- **Alaya-EVOKE**：交互式世界模型要同时做到持久记忆、即时响应和长时间生成，三者互相冲突：把历史留在上下文或 KV cache 里成本越来越高；低延迟要少步生成，能力又受老师模型限制。做法是把场景几何存进一个**模型外、按相机索引的世界状态库**，只取和当前视角相关的部分，让上下文长度有上限；并重新设计老师模型以支持长程监督（稀疏注意力 + 分块分组 + 检索远帧 + 线性注意力全局状态，内存和计算线性增长）。这种监督能暴露「短窗口里看着合理、长期却在漂移」的内容。只读摘要。

## 本期观察

**「模型不动，改外面」占了这一批的一半。** DarwinX 和 AutoDesign 改外壳，Spatial Memory Agent 和 LycheeMemory V2 改记忆，Alaya-EVOKE 把世界状态挪到模型外。其中两篇都在给经验或改进加一道「反复证明有用才信」的门：DarwinX 的保持性探测，Spatial Memory Agent 的迁移可靠性分。

**防止「刷分」，关键可能不是更好的指标，而是对保留下来的收益反复复测。** DarwinX 在同一个选择压力下，无效轨迹从 293 降到 17，没有发现外壳层面的作弊。作者的解释是：只有复测后还站得住的胜利才计分。这是作者对自己方法的解释；把它推广到其他自我改进场景是我们的推断，没有别的论文验证过。

**平均提升会掩盖结构。** DarwinX 平均约 17 分，但分类别看从 +15 到 −1，涨得多的是原本做得差的类别；四个专家单独看有一个还不如 base，合并后才超过所有人。读这类「配好外壳能提升 N 分」的结论时，先问在哪类任务上、和谁比、换模型还成立吗。

## 留给后续的问题

1. 「对保留的收益做重采样复测」能否用在外壳以外的自我改进场景（例如自动写 GPU kernel），减少不可迁移的胜利？
2. DarwinX 的收益来自「保留多样性」还是「重组」？作者自己也说要受控消融。
3. AutoDesign 的元优化器本身会不会被改？只读摘要无法判断。
4. 大激活总在全注意力层前冒尖，是否意味着「几层线性 + 一层全局」的配比不只是成本权衡？

## 参考文献

| arXiv | 标题 | HF |
|---|---|---|
| [2608.07545](https://arxiv.org/abs/2608.07545) | DarwinX: Evolving Agent Harnesses Through Natural Selection | [papers/2608.07545](https://huggingface.co/papers/2608.07545) |
| [2608.13560](https://arxiv.org/abs/2608.13560) | AutoDesign: Meta-Harness Optimization for Long-Horizon Agentic Design | [papers/2608.13560](https://huggingface.co/papers/2608.13560) |
| [2608.12743](https://arxiv.org/abs/2608.12743) | Spatial Memory Agent: Experience-Grounded Procedure Memory for Spatial Intelligence | [papers/2608.12743](https://huggingface.co/papers/2608.12743) |
| [2608.12990](https://arxiv.org/abs/2608.12990) | LycheeMemory V2: Efficient Long-Term Memory for LLM Agents via Semantic Segment-Level Consolidation | [papers/2608.12990](https://huggingface.co/papers/2608.12990) |
| [2608.12149](https://arxiv.org/abs/2608.12149) | Massive Activations in Hybrid Linear Attention Large Language Models: Pre-Attention Spikes and Inter-Spike Plateaus | [papers/2608.12149](https://huggingface.co/papers/2608.12149) |
| [2608.08888](https://arxiv.org/abs/2608.08888) | Full-bandwidth transformer | [papers/2608.08888](https://huggingface.co/papers/2608.08888) |
| [2608.13552](https://arxiv.org/abs/2608.13552) | PlayWorld: Benchmarking World Models with Agent Players over Long-Horizon Objectives | [papers/2608.13552](https://huggingface.co/papers/2608.13552) |
| [2608.13546](https://arxiv.org/abs/2608.13546) | Alaya-EVOKE: From Linear-Scaling Supervision to Endless World | [papers/2608.13546](https://huggingface.co/papers/2608.13546) |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：08-14 当日第二跑，约 03:2x UTC（ISO W33 第二份 08-14 digest），承接同日 02:05 的 [[2026-08-14-hf-daily-papers-aug13-14]]，间隔 75 分钟。

#### 桶读数

| 日期桶 | 02:05 读数 | 03:19 读数 | 变化 |
|---|---:|---:|---|
| 08-12 | 23 | 23 | 已收敛 |
| 08-13 | 27 | 27 | 已收敛 |
| 08-14（当日） | 3 | 11 | +8（75 分钟） |

约 6.4 篇/小时，与原本预期（75 分钟几乎无增量）相反。此前只有天级读数（08-12 桶 0→20→23、08-13 桶 16→27），这是第一次小时级读数：当日桶在凌晨已持续填充，前一天及更早的桶在次日凌晨已收敛。n=1，只覆盖 02:05–03:19，不能推广成「任何 75 分钟都有 8 篇」；倾向解释是恰好落在 UTC 凌晨投稿密集窗口。可检验做法是连续几天在同一时段读两次，但现有两个定时（07:57 / 17:41）不覆盖凌晨。

#### 去重两个口径

| 口径 | 数字 |
|---|---:|
| 直接对比 02:05 那次抓取的 id 集合（53 个） | 8 |
| 对照最近 8 份 digest 的 186 个已引用 id | 8 |

两个口径一致，因为 02:05 那份把它的 15 篇新增全部逐条引用了。这印证了 Reddit 侧那条判据的适用条件：「对照已引用 id」只有在上一份把抓到的都写了时才等价于真新增。HF digest 全量列出，所以一致；Reddit digest 按主题归纳、不逐条给链接，所以两者能差 175 倍。

- 日期上限 guard：拉 08-15 返回错误对象（声称上限 `2026-08-13T00:00:00.000Z`，却仍能取到 08-14 的 11 篇），连续第四天既生效又不准。

#### 原总览表（含 arXiv 日期与主题）

| # | arXiv | ▲ | arXiv 日期 | 主题 |
|---:|---|---:|---|---|
| 1 | 2608.12743 | 14 | 08-13 | 记忆/具身 |
| 2 | 2608.12149 | 9 | 08-12 | 架构/注意力 |
| 3 | 2608.13560 | 8 | 08-13 | harness 演化 |
| 4 | 2608.13552 | 7 | 08-13 | 评估/世界模型 |
| 5 | 2608.13546 | 5 | 08-13 | 世界模型 |
| 6 | 2608.08888 | 4 | 08-09 | 架构 |
| 7 | 2608.07545 | 4 | 07-31 | harness 演化 |
| 8 | 2608.12990 | 2 | 08-13 | 记忆 |

DarwinX 的 arXiv 日期是 07-31，挂了两周才进 HF 桶，且只有 4▲。原笔记记为「连续第六次遇到 upvote 与相关性弱相关」。

#### DarwinX 原文定义与补充数据

| 量 | 定义 |
|---|---|
| 逐任务解题率 | `p̂_t(v)`，即 avg@k |
| 逐任务变化 | `Δ_t = p̂_t(c) − p̂_t(p)` |
| 净增益 | `g(c) = Σ_t Δ_t` |
| 有界回退 | `R(c) = Σ_t (−Δ_t)₊` |
| 准入条件 | `g(c) > 0` 且 `R(c) ≤ δ` |

谱系增益 `G(c) = G(p) + g(c)` 用于选亲代。TerminalWorld 配对的 GPT-5.5 是 20 → 23，同为 +3 题。专家对比表：base 25（61.0%）、专家 A 24（58.5%）、B 25（61.0%）、C 26（63.4%）、D 27（65.9%）、Claude Code 27（65.9%）、合并 28（68.3%）。

原文引文：
- 「An LLM agent's capability depends not only on model weights but on its harness: prompts, tools, skills, and control flow. Self-improvement loops already edit harnesses, yet single-lineage search is path-dependent and local wins often regress other tasks.」
- 「Intuitively, the enabler is permissive about _trying_ an edit but strict about _trusting_ it: a variant may enter the tree on a promising but noisy signal, yet it earns the right to shape future search only after clearing the stricter probe. This two-speed design is what lets the search move quickly without letting luck accumulate.」
- §5.1 标题「The in-loop proxy overfits; the population absorbs it」；「a 31.7-point gap between the proxy the search maximizes and the held-out truth it never sees. Crucially, the variant that best fits the proxy is not the best generalizer.」
- 「The held-out gain therefore comes from retaining a diverse population and letting the preservation gate choose among complementary variants, not from greedily following the in-loop score, which would collapse to a single proxy-saturated harness. This is direct evidence for why DarwinX keeps an archive rather than a single incumbent.」
- 「This harness-level cleanliness is not incidental to the method: preservation-based selection scores a candidate only when its wins survive re-verification, which penalizes fragile verifier-gaming and rewards durable capability.」§6.3：「the SAME selection drives validity and capability up together: invalid trajectories fall from 293 to 17 and every exploit-style mechanism d[isappears]」。
- 「Fitness comes from each benchmark's own verifier: no gold solutions, no hand-picked winners.」
- 「Monet (DarwinX) is thus the least infrastructure-sensitive of the variants, not the luckiest」；「Selection is only as good as the proposed diversity」。
- WAI 审计策略允许「客户端可见的观察与语义化应用操作」，拒绝特权知识、评测面访问、原始状态伪造、数据库操纵与 exploit。

#### 与此前笔记的关联（原文的连环对照，移到这里）

- DarwinX 开头诊断对应 Evo-Bench（[[2026-08-11-hf-daily-papers-aug10-11]]）：三个模型里两个最终冻结的版本比自己达到过的最好版本更差（49.7→45.4 / 46.5→42.6），结论是「瓶颈不在产生改进而在识别并留住改进」。Evo-Bench 里 Qwen 面对 4.3 分差距、自测噪声底 2.2 分，把真实改进当噪声扔掉；DarwinX 的回答是把「进入搜索树」和「有权引导搜索」拆成两道门槛。
- 对 08-13 AI4AI at Test-Time 的保留（只在同套件隐藏测试集上评、benchmark routing 出现率 95%、+0.275 能否迁移未知），DarwinX 的 TB2.1 → SWE-V 迁移与 AutoDesign 的跨 7 种配置迁移是两类补充证据。
- 「优化固定度量就会把它打坏」主线此前的证据：Gaming Without an Attacker（53 次分布内胜利有 16 次即 30% 无法迁移）、Co-Evolution 综述把 evaluator exploitation 列为首要失效模式、AdvFD 的 Fréchet hacking、08-12 苏剑林 Valid Loss 掩盖 benchmark 的例子。DarwinX 的 31.7 分落差是 harness 演化设定里第一个干净量化。
- 与 Gaming 的对比（推断，两篇互不引用）：Gaming 是「固定留出配置在最后打一次分」，结果 30% 分布内胜利不可迁移；DarwinX 是「保留的胜利必须在更高保真度下复验」，结果无外壳级作弊、无效轨迹 293→17。可检验的预测：在 Gaming 的 GPU kernel 设定里加入重采样留出配置复验，30% 的不可迁移率应下降。未验证。
- 「多样性优于单一最优」：当天 tech-blogs 深读的 Anthropic 多 agent 实测（agent 低方差、同质群体系统性失效，18/30 同名分支、240 万请求 117 个被接受），推出「稳健性可能需要刻意注入多样性」；DarwinX §5.1 是「多样的收益」一面。与「统一 harness 保证一致性」的工程直觉仍有张力。
- 收益不均衡第三次出现：Evo-Bench（08-11）Search 从 11.7 涨到 46.5 基本追平人工，Office 几乎不动（−0.6~+3.3）；AI4AI（08-13）BigToM 自动 1.00 略胜人工 0.95，而 MMToM-QA 0.84 vs 0.98、Hi-ToM 0.80 vs 0.87；DarwinX ML/Sci +15 … Security −1。Security −1 是单类别、avg@5、未报任务数与区间，只记「有类别倒退」这一事实，不作因果主张。
- harness 演化线四天进展：08-11 Evo-Bench 提出问题；08-12 Co-Evolution 综述画坐标系（治理建议里有 rollback to verified states，自陈未操作化）；08-13 AI4AI 量化收益（0.488 → 0.912、100% 超基线）；08-14 DarwinX 给出机制 + 代理过拟合量化 + 跨基准迁移 + 作弊审计，AutoDesign 测了跨配置迁移（54.99 → 67.39）。
- AutoDesign 与 Co-Evolution 综述的 Stage 3 Meta Co-Evolution（连演化机制 Ω 本身也可演化，综述称「Only limited work currently meets our definition of Stage 3」）：名字靠近，但按严格定义大概不算（没有下层协同演化系统，优化器固定）；只读摘要，无法确证。
- LycheeMemory V2「成本随对话增长」与 08-13 Not Worth Another Token（剪枝在哪个阶段做比用什么规则更重要）、08-14 SkillZip（技能库膨胀）属同一族问题。
- 全带宽 transformer 与 08-12 BDH-CQ（高维潜空间迭代求解、不 verbalize 中间推理）同方向；对「监控失效栈」第 6 项（没有可读 artifact）是新数据点，动机纯粹是性能。
- PlayWorld 与 A²E（「报 agent 分数不写 scaffold 等于没报」）、OpenART（agent 运行时实现能解释相当一部分安全差异）同一逻辑；引入了前一天「修辞 reward-hack AI 评审」的风险面。
- Alaya-EVOKE 外置世界状态是 08-13「让状态持久，让 agent 短命」五篇共振的第六篇；「短窗口检查看不出问题」与 DarwinX 的「有限时长检查停得太早」、HF 复现挑战里 Frank-Wolfe 那篇的 t=224 反例形状一致。
- 方法学自我怀疑：DarwinX（McNemar p 值、自称 suggestive）与 08-13 AI4AI（sd + 极差 + 乐观差 + McNemar）、08-12 VibeLifeBench（avg/max/min + within-task σ）、08-14 早间 Mechanist（3 人类专家 + 2 LLM 裁判 + bootstrap CI）构成本周第 4–7 个方法学正面样本；对照被批评过的 Evo-Bench 只跑一次、A²E 每格 5 任务、Meta 只报均值。倾向认为是采样变了（专挑方法学扎实的深读），未检验：应去看没深读的论文里有多少报了区间。

#### 核实局限

1. 只有 DarwinX 取到全文并按节精读（HF `.md` 端点正常，109,477 字节）：读了 §1 摘要与引言、§2.1、§4.2 reward-hacking 审计、§5.1、§7、§9；§2.2–2.6、§3、§6、§8、§10 与全部附录未读，archive 与 recombination 的具体实现只知概念。
2. AutoDesign 的 HF `.md` 端点返回退化响应（215 字节、标题是一个 svg 文件名），连续第三天遇到；改取 arXiv HTML v1（84,624 字符），但只读了摘要。
3. 其余 6 篇仅读 HF API 摘要；LycheeMemory V2 摘要在 SOTA 数字处被截断（「reaching 89.」）。
4. 明确属于推断的地方：「起作用的是对保留收益的重复验证」及对 Gaming 的预测；Anthropic ⊕ DarwinX 多样性共振；PlayWorld 用 agent 评测的正当性解读；「混合架构里全注意力层承担特殊角色」（仅凭摘要）；75 分钟 8 篇的解释（n=1）。
5. 图片 3 张，全部来自 DarwinX 的 arXiv HTML v1（`x4.png` 演化树 / `x5.png` 留出集专家对比 / `x1.png` 按类别增益），未裁剪未重绘；已删掉下载但未引用的 `x2`/`x3`/`x6`。图 3「增益与基线水平反向」是从图上读出的，论文未如此表述。
6. 入库状态见 commit message。

</details>
