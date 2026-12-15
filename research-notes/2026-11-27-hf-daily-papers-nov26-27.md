# HF 每日论文 · 11 月 26–27 日：排行榜上的名次，常常比数据能分辨的更细

> 本份覆盖 11-26 隔夜补进和 11-27（感恩节次日）新进 Hugging Face Daily Papers 的 21 篇论文。上一份见 [[2026-11-26-hf-daily-papers-nov26b]]。

## 今天看什么

- **一个排行榜到底能分出几档？** [What a Forecasting Leaderboard Can Establish](https://huggingface.co/papers/2611.31619) 做了一个工具 Vernier，算出时间序列榜单 GIFT-Eval 的前十名里，统计上可分辨的台阶不到两个；而且名次会因为**别人**新提交而倒过来。**最值得读**，方法可直接搬到 agent 榜单。
- **跨六个平台的 computer-use 基准 OS-Omni**：[OS-Omni](https://huggingface.co/papers/2611.34232) 每题平均要人类 67 步（OSWorld 是 15 步）。同一个模型在 Linux 上 96 分、在 iOS 上 19 分；「谁第一」取决于怎么把各平台分数加总。
- **反洗钱流水线里，到底是谁做的决定？** [Who Makes the Decision?](https://huggingface.co/papers/2611.29829) 发现约 94% 的「可疑」标记来自一条确定性规则，而不是 LLM 裁判；LLM 写出的理由不能当成「是谁标记了这笔交易」的证据。
- **agent 在数据库里闯祸，损失由谁决定？** [When an AI agent makes a mistake in a database](https://huggingface.co/papers/2611.30483) 的答案是：引擎之间的差别不在「错误毁掉了什么」，而在「它让你能撤销什么」。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [OS-Omni](https://huggingface.co/papers/2611.34232) | 六平台、300 题、长流程的 computer-use 基准 | 81 |
| 2 | [Stable Gated DeltaNet-2](https://huggingface.co/papers/2611.34051) | 找到线性注意力 GDN-2 长上下文训练崩溃的根因并修好 | 78 |
| 3 | [ProxyGenBench](https://huggingface.co/papers/2611.34457) | 用 3D 粗模引导视频生成的基准 | 35 |
| 4 | [排行榜分辨率（Vernier）](https://huggingface.co/papers/2611.31619) | 算出时间序列零样本榜单能分辨多小的差距 | 28 |
| 5 | [StateWeaver](https://huggingface.co/papers/2611.34290) | 多 agent 协作维护故事状态，生成长视频 | 21 |
| 6 | [ShowNow](https://huggingface.co/papers/2611.34693) | 世界模型提前猜几个动作的未来，输入延迟 620→208 ms | 18 |
| 7 | [DRBench Pro](https://huggingface.co/papers/2611.34852) | 按知识树衡量深度研究 agent 的覆盖面 | 15 |
| 8 | [Solve Vision with Code](https://huggingface.co/papers/2611.34813) | 写代码渲染答案的 coding agent，视觉推理胜过视频模型 | 7 |
| 9 | [Boundary-Aware Policy Learning](https://huggingface.co/papers/2611.32238) | 机器人 agent 调用底层策略时，先把「交接边界」训宽 | 5 |
| 10 | [数据库里的 agent 失误](https://huggingface.co/papers/2611.30483) | agent 在生产库上犯错，损失由引擎恢复能力决定 | 3 |
| 11 | [Memanto on DolphinBench](https://huggingface.co/papers/2611.28231) | 一个记忆系统在隐式记忆基准上 84% 完成率 | 3 |
| 12 | [Reading, Not Adapting](https://huggingface.co/papers/2611.34719) | 冻结视觉大模型、只训 3 千参数检测 AI 生成图 | 2 |
| 13 | [Generation as Reverse Encoding](https://huggingface.co/papers/2611.34782) | 沿编码器的层次反向逐级生成图像 | 1 |
| 14 | [Decision-Native 临床建模](https://huggingface.co/papers/2611.32993) | CT 诊断中让置信度随证据变化 | 1 |
| 15 | [CARE-3D](https://huggingface.co/papers/2611.29969) | 3D 场景 agent 的强化学习，按证据贡献分配奖励 | 1 |
| 16 | [Guarding with Judgment](https://huggingface.co/papers/2611.28849) | 多模态安全守卫从「放行/拒绝」变成四档动作 | 1 |
| 17 | [DetourBench](https://huggingface.co/papers/2611.20844) | 能精确算出最短路的 agent 轨迹评估 | 1 |
| 18 | [表格模型衡量金融距离](https://huggingface.co/papers/2611.31491) | 用表格基础模型的表示衡量公司间「金融距离」 | 0 |
| 19 | [3×3 矩阵乘法方案集](https://huggingface.co/papers/2611.31155) | 公开 62,029 个秩 23 的 3×3 矩阵乘法方案 | 0 |
| 20 | [Who Makes the Decision?](https://huggingface.co/papers/2611.29829) | 审计加密交易监测流水线里各组件的决策贡献 | 0 |
| 21 | [Look Back](https://huggingface.co/papers/2611.29259) | 用反事实世界模型把动作效应与运气分开 | 0 |

## 精读 1：一个排行榜到底能确立什么？（What a Forecasting Leaderboard Can Establish，两位独立作者，28▲）

**一句话**：作者把排行榜当成测量仪器，做了工具 Vernier，只用榜单公开的逐数据集分数，就能算出它能分辨多小的差距；结果是六个时间序列榜单里五个的名次都比数据能支持的更细。

**它要解决什么问题**：时间序列基础模型（在大量序列上预训练、拿来零样本预测新序列的模型）的能力，主要靠它在没见过的数据集上的分数来证明。公开数据集很少，大家只能看几个榜单。但没有一个榜单说明：它这批数据集到底能检测出多小的差距。作者把这个量叫榜单的**分辨率**。

**怎么做的**：

1. **数清楚独立证据有几份。** GIFT-Eval 有 97 个配置，但来自 28 个数据集；同一数据集的配置会一起涨跌，所以独立证据只有 28 份，不是 97 份。
2. **做配对检验。** 用对小样本修正过的簇稳健估计（CR2，把同一数据集的结果当成一组来算误差）配合 Satterthwaite 自由度，比较任意两个模型。
3. **定义分辨率。** 一对模型的分辨率＝「5% 显著性、80% 把握能检测出的最小真实差」，也就是最小可检测效应；榜单分辨率取前十名相邻两两之间的中位数。另用 wild cluster bootstrap 和精确符号翻转检验复核。附录验证：28 个数据集下这个检验的假阳性率是 5.2%，而常用的百分位 bootstrap 是 6–10%。

![图 1：(a) GIFT-Eval 前十名按「距榜首的平均名次」排开，红条是 28 个数据集能检测出的最小差（6.8 个名次），灰条是相邻名次的中位间隔（0.91）；(b) 六个榜单的「分辨率 ÷ 相邻间隔」，只有 BOOM 在 1 的左边](2026-11-27-hf-daily-papers-nov26-27/vernier_fig1.png)
*这张图看什么：左图红条比灰条长得多，说明前十名之间的差距远小于数据能分辨的差距；右图只有 BOOM 一个榜单的比值小于 1，即只有它能把相邻名次分开。*

**结果**（原文 Table 1 节选）：

| 榜单 | 独立来源 | 分辨率 ÷ 相邻间隔 | 前十相邻 9 对里能分开的 |
|---|---|---|---|
| GIFT-Eval | 28 个数据集 | 7.5 | 1 |
| fev-bench | 39 族 | 3.6 | 0 |
| Chronos Benchmark II | 19 个来源 | 19 | 0 |
| TIME | 39 个数据集 | 11 | 0 |
| BOOM | 2,554 条序列 | 0.63 | 9 |

比值大于 1，就表示榜单列出的名次比它能分辨的更细。几个具体发现：

- **GIFT-Eval 前十名只有不到两个可分辨的台阶。** 分辨率是 6.8 个名次，而相邻名次的中位间隔只有 0.91；做 Holm 多重比较校正后，没有一对相邻名次能分开。要把分辨率压到相邻间隔那么小，大约需要 48 倍的数据集。
- **名次会被「旁观者」改变。** 平均名次这类规则拿每个条目跟整个池子比，新条目一进来，没人重跑过的老条目也会挪位置。四个能回放历史的榜单里，这类规则在 226 次更新中的 31 次，翻转了 43 对没动过的前十名。例如 09-07 那周 GIFT-Eval 收到三个互不相关单位的提交，Falcon-Agent、CastStar、limix_moe 三者的顺序完全倒了过来。换成只看条目自己分数的规则（相对季节朴素基线的缩放误差几何平均），这种翻转按构造为 0。
- **换一种排名规则，「领先档」就变了。** GIFT-Eval 前十全是 agentic 流水线（对每条序列挑选或组合多个预测器），十个里九个没声明复现代码。按榜单现在的规则，领先档只有 3 个条目；换成不依赖池子的规则，领先档有 17 个，其中包括公开权重的 TimesFM-3。所以「该用 agentic 流水线还是预训练模型」，现有榜单定不下来。
- **榜单不记录模型拿到多少历史数据，而这会改变结果。** 在 70 个配置上把历史从参考值砍到 512 步，TimesFM-2.5 和 Toto 误差升 15.3%，Moirai-2.0 升 6.2%，校正后都显著，并在预先划好的确认集上复现。采样方式也会：Toto 只取一个点预测时和榜单差 5.5%，按参考 notebook 取 256 条样本的中位数则差 0.02%。附录给了五项披露清单（历史长度 / 聚合规则 / 评估窗口 / 归一化 / 采样），其中三项由评测框架决定，可以自动采集。

**要打折扣的地方**：

- 两位作者、无机构署名，是 workshop 论文。
- 「九个没复现代码」是从榜单元数据读的，不等于代码真的不存在。
- 我没有亲自跑 Vernier。

**对我们有什么用**：这是「不报区间就排名」问题上最完整的一篇方法论文，把「榜单能支持多细的排名」变成了一条命令就能算的量。三点可以直接用到 agent 评估：

- 同一来源出很多题时，有效样本量按来源数算。比如某基准的 TypeScript 28 题只来自 2 个仓库，有效样本量就接近 2。
- agent 榜单常用的 Elo、平均名次都依赖池子，也会出现「旁观者翻转」。
- 给交易 agent 之类的评估提意见时，可以直接借用那份五项披露清单。

## 精读 2：OS-Omni，跨六个平台、平均 67 步的 computer-use 基准（OS-Omni，Touchstone AI 等，81▲）

**一句话**：OS-Omni 在 Windows、Ubuntu、macOS、iOS、Android、Web 六个平台上各出 48 道长流程任务，另加 12 个「电脑 + 手机」跨平台流程，用检查最终状态的方式打分；结果显示平台之间的差距远大于模型之间的差距。

**它要解决什么问题**：现有 computer-use 基准（让 AI 操作电脑界面完成任务）大多只覆盖一个平台、任务很短。OSWorld 的人类平均只需 15 步，测不出 agent 在长流程、跨设备场景下会怎么失败。

**怎么做的**：

1. **任务**：六个平台各 48 题，加 12 个跨平台工作流，v1 共 300 题，之后每波 300 题滚动发版。人类完成平均 67.54 步。
2. **基础设施**：每题有可复现的初始化、平台适配器和轨迹日志；还有一批自建应用承载账户、购物车、预算、日历、消息这类持久状态。
3. **打分**：用执行式终态评估器，直接解析办公文档、读应用数据库、查外部存储，看任务是否真的完成，而不是看操作轨迹像不像。单平台任务每步限 180 秒；跨平台工作流 300–650 步，每步 120 秒。

![图 1：OS-Omni 环境基础设施：执行规格选任务/模型/观测与动作模式，平台 runner 起运行时、跑 agent 循环、调任务专属评估器](2026-11-27-hf-daily-papers-nov26-27/osomni_fig1.png)
*这张图看什么：从左到右是一次评测的流程，关键在最右边每个任务都有专属的评估器去检查最终状态，这是它能识别「看起来做完了其实没保存」的原因。*

**结果**（原文 Table 1 节选，成功率 %）：

| | Linux | iOS | 跨平台（12 题） | Macro（七列等权） | Micro（300 题等权） |
|---|---|---|---|---|---|
| 人类 | 74.6 | 75.2 | 83.3 | 77.3 | 76.5 |
| GPT-6-Astra | 89.6 | 33.3 | 58.3 | 66.1 | **67.0** |
| Claude Opus 5.5 | 85.4 | 41.7 | 83.3 | **68.5** | 66.7 |
| Gemini 4 Argon | **95.8** | 18.8 | 50.0 | 58.6 | 59.7 |
| GLM-5.3-753B | 68.8 | 10.4 | 16.7 | 23.5 | 24.3 |

这张表说明三件事：

- **「谁第一」取决于加总方式。** 按七列等权，Opus 5.5 第一；按 300 题等权，Astra 第一，两者只差 1 题（201 对 200）。差别全来自只有 12 题的跨平台列（Opus 10/12，Astra 7/12），这一列每题值 8.3 个百分点。论文主动把两种口径都报了，并解释了翻转原因。
- **平台差距远大于模型差距。** 人类在各列之间只在 72.6–83.3 之间浮动；前沿模型在 Linux 上超过人类，在 iOS 上比人类低 33.5 分。同一个 Gemini，Linux 95.8、iOS 18.8，差 77 分。不说平台就报「computer-use 能力 X%」没有意义。
- **开放权重模型差距很大。** Qwen 3.8 Max 总体 13.1，Qwen 3.8 27B 只有 1.2；GLM-5.3 Linux 68.8 而 Windows 6.3。

论文的错误分类里单列了一类「Persistence」：做了可见的编辑，却没保存、导出、发送或确认，涉及办公套件、图像编辑、邮件、笔记和购物车。这类错误只有检查最终状态才看得出来：屏幕上像是做完了，状态里却没有。

**要打折扣的地方**：

- 只报了单个百分数，没找到重复次数和置信区间。每平台 48 题意味着一题值 2.1 个百分点，Macro 头名 2.4 分的差距在这个粒度上不显著。
- 所有模型共用一套 PyAutoGUI 式的离散动作接口。开放模型分数低，有多少是因为这套接口和它们的训练方式不对齐，论文没做换接口的对照。
- 前沿模型在 Linux、浏览器上强、在 iOS 上弱，我猜是训练数据偏向前者，论文没有给出这个归因。
- 好的一面：Touchstone AI 是出基准的一方，不是被测的一方，比厂商自测干净。

**对我们有什么用**：评估 computer-use agent 时，要按平台分开报分，并用检查最终状态的评估器。「做了但没保存」这类失败，正是轨迹相似度打分最容易漏掉的。

## 其余论文

**agent 闯了祸：是谁做的决定、是谁决定了损失**

- **[Who Makes the Decision?](https://huggingface.co/papers/2611.29829)**：反洗钱监测常用「图检测器 + 规则 + RAG + LLM 裁判 + 写合规理由」的流水线，但端到端准确率和理由质量都说明不了是哪个组件做的决定。作者在 Elliptic++ 数据集上逐案例做因果归因（干预式 Shapley 值 + 中介分析）：**一条确定性的钱包分覆盖规则拿走约 94% 的标记功劳**；一个验证闸门撤销了 LLM 裁判自己的大部分标记，而那些标记落在合法交易上。单测裁判（76 个证据包 × 4 个骨干模型 × 2 个 prompt）发现它跟着输入里的风险分走，还会引用不适用的监管条款，而基于子串匹配的引用检查会放行。作者的结论：LLM 的理由不应被当作「是哪个组件标记了这笔交易」的证据。**金融合规方向值得读**，与 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]] 讨论的独立验证直接相关：要验证的是决策来源，不是理由读起来合不合规。
- **[When an AI agent makes a mistake in a database, what decides the damage?](https://huggingface.co/papers/2611.30483)**（LibreDB）：两层预注册实验。第一层不用模型，由脚本把 22 种典型错误施加到 4 个关系型数据库上，比较 5 种权限设置和 2 种恢复设置（共 874 次恢复演练）；第二层让 6 个 4B–12B 开放模型驱动的 agent 在九种引擎上做含隐患的任务（9,468 次）。结论：**开箱即用时，引擎之间的差别不在错误毁掉了什么，而在它让你能撤销什么。** 报告很规矩：七个预注册假设里三个满足、四个不满足，事后分析明说是探索性的，并列出每一处偏离预注册的地方。要打折扣的是：被测的全是小开放模型。对我们的含义：评估「agent 能不能碰生产库」，先问引擎的恢复路径，再问模型。
- **[Guarding with Judgment](https://huggingface.co/papers/2611.28849)**（人大）：把多模态安全守卫从「放行/拒绝」两档改成「放行 / 警告 / 人工复核 / 拒绝」四档。守卫先分别写出「来源确立了什么、什么条件决定帮不帮、规则怎么适用」，再据此选动作。4B 骨干上 Macro-F1 提升 28 个百分点以上，MM-SafetyBench 攻击成功率 40.78% → 25.30%。多一个「需要人复核」的中间档，比在放行和拒绝之间调阈值更能同时压住两类错误。论文报的是一个综合得分，没看到它怎么计入过度拒答。
- **[Boundary-Aware Policy Learning](https://huggingface.co/papers/2611.32238)**：agent 调度机器人底层策略时，失败常在交接那一刻：策略只在一部分起始状态下可靠，agent 却在范围外调用它。作者把这个范围叫 handoff boundary，先把它训宽，再明确告诉 agent。RoboTwin 2.0 随机场景成功率 98.4%，比最强基线高 26 个百分点以上，API 成本降 41.3%。

**「最终分数」之外还该报什么**

- **[DetourBench](https://huggingface.co/papers/2611.20844)**：把 agent 环境设计成能精确算出最少需要几步，于是能看出 agent 是「只取了需要的证据」还是「把环境读了大半」；不可逆的错误记为「无法挽回」而不是给一个分数。5 个模型 × 25 题 × 3 次：成功率 58.7%–96.0%，但按「离目标还差多少」给出的排序和按成功率的不同。
- **[DRBench Pro](https://huggingface.co/papers/2611.34852)**（浙大）：从 Wikipedia 建知识树，按「覆盖了哪些方向、挖得多深」评估深度研究 agent。144 个案例、44,102 条评分细则，16 个 agent 最好的覆盖率 57.04%。按精读 1 的思路，该追问的是这四万多条细则来自多少棵独立的知识树。
- **[ProxyGenBench](https://huggingface.co/papers/2611.34457)**（腾讯）：用 3D 粗模（blockout）引导视频生成，312 个案例。两个反直觉结论：**粗模越细，补全反而越差；结构贴合得好，不保证文本/音频绑到了对的物体上。**
- **[Solve Vision with Code](https://huggingface.co/papers/2611.34813)**（CMU）：同样的首帧、prompt 和不变的规则评估器，让 coding agent 写程序渲染答案视频，与视频生成模型比视觉推理。500 题上 Codex + gpt-6-astra 0.923、Claude Code + Fable 5.1 0.894，都比最强视频模型高 0.22 以上；开放模型最好 0.572。值得追问：高分里有多少来自对具体数值硬编码的程序，那部分换了首帧还成不成立。

**长流程 agent 与记忆**

- **[Evaluating Memanto on DolphinBench](https://huggingface.co/papers/2611.28231)**（Moorcheh.ai）：DolphinBench 测隐式记忆（比如「在团队频道发更新」要从历史推出是哪个频道）。Memanto 在 600 个任务上完成 503 个（83.83%），基准作者报的最强配置是 424 个（70.67%），总成本 10.86 对 61.48。但两者用的模型不同（GPT-6-Luna 对 GPT-5.6-Luna），作者自己也说比的是整套系统，所以这 13 个百分点分不清来自记忆还是模型换代。Memanto 是作者自家产品。

**架构与生成**

- **[Stable Gated DeltaNet-2](https://huggingface.co/papers/2611.34051)**（MemTensor）：GDN-2 是一种线性注意力，给「擦除」和「写入」加了独立控制，但长上下文训练会崩。作者找到根因：擦除时读和改的方向不对称，产生一个非正规矩阵，即使没有新写入，状态也会跨 token 指数增长。改成对称擦除后，状态增长有线性上界。约 1.6B 模型上，纯循环设定 128K RULER 平均 +6.80，混合架构下游平均只 +0.62。相关背景见 [[2026-08-12-topic-softmax-linearization-and-k3]]。
- **[ShowNow](https://huggingface.co/papers/2611.34693)**（NUS Show Lab）：交互式世界模型利用空闲算力，在用户输入到来前提前生成 1–8 个可能动作的未来，类似投机解码。ViZDoom 上输入到显示的中位延迟 620 → 208 ms；作者说明画质和长程一致性上有取舍。
- **[StateWeaver](https://huggingface.co/papers/2611.34290)**：多 agent 生成长视频，审过的结果才绑定进状态（资产、故事时间、参考版本），供后面的镜头复用。
- **[Generation as Reverse Encoding](https://huggingface.co/papers/2611.34782)**：沿冻结编码器的层次反着生成（先语义、再外观、再像素），ImageNet 256 训 5 个 epoch FID 1.96（690M 参数）/ 1.74（1.55B）。

**其他**

- **[Pretrained Tabular Features and the Measurement of Financial Proximity](https://huggingface.co/papers/2611.31491)**（开普敦大学，单作者）：用四个表格基础模型的冻结表示衡量公司之间的「金融距离」，放进让收益在关联公司间溢出的空间套利定价模型，美股 2011–2025；比直接用同一批 SEC 披露算距离一致更好。可用于同业选择和风险归因。笔记只读了摘要。
- **[So Many Ways to Multiply 3×3 Matrices](https://huggingface.co/papers/2611.31155)**（单作者）：公开 62,029 个互不等价的秩 23 乘法方案，远多于此前的两个集合（17,376 个和 15,316 个）。每个方案都能机械地乘一遍验证。
- **[Look Back](https://huggingface.co/papers/2611.29259)**（NYU）：强化学习里，在相同的环境随机性下只换动作，用世界模型预测结果，把「动作的效果」和「运气」分开，用作基线降低方差。
- **[CARE-3D](https://huggingface.co/papers/2611.29969)**（昆士兰大学）：3D 场景 agent 的强化学习，按工具返回的证据到底有没有被用上来分配奖励。
- **[Decision-Native Multimodal Clinical Modeling](https://huggingface.co/papers/2611.32993)**（浙大）：CT 诊断中训练模型「移除目标器官的证据时置信度要下降，移除无关器官时不该大降」，让置信度对证据敏感。
- **[Reading, Not Adapting](https://huggingface.co/papers/2611.34719)**（ReMoT，复旦）：检测 AI 生成图像时完全冻结视觉大模型，只训 3,074 个参数，八组基准平均 91.2%。笔记只读了摘要。

## 本期观察

**排名比数据能支持的更细，今天在两个领域同时出现。** OS-Omni 的头名随加总方式翻转，翻转全来自只有 12 题的那一列；Vernier 测出时间序列榜单前十名不到两个可分辨的台阶，而且名次会因别人提交而倒过来。共同的教训是：报名次之前，先报这个名次背后有多少份独立证据。

**「系统里 LLM 写的解释」不等于「系统真正的决策来源」。** 反洗钱那篇把约 94% 的标记功劳归给一条确定性规则，而不是 LLM 裁判；数据库那篇把损失归给引擎的恢复路径，而不是模型。两篇都把整体系统拆到组件层去测，结论都在否定「LLM 说了什么就是系统做了什么」的默认读法。

**在两个组件之间加一层明确的约定，成为常见设计。** 机器人里的 handoff boundary、安全守卫里的「人工复核」档、长视频生成里「审过才进状态」，都是不让一方去猜另一方能做什么。

## 留给后续的问题

1. OS-Omni 里开放模型的低分，有多少是动作接口不对齐？要看它们换一套接口后的分数。
2. 用 Vernier 的方法算 agent 榜单（SWE-Bench Pro、Terminal-Bench、OS-Omni），前十名各有几个可分辨台阶？多数 agent 榜单不公开逐题分数，这本身就说明了问题。
3. 反洗钱那篇：确定性规则拿走 94% 功劳时，LLM 裁判对端到端准确率的贡献是正是负？

## 参考文献

21 篇均已入 `references/references.bib`。

| arXiv | 标题 |
|---|---|
| [2611.34232](https://huggingface.co/papers/2611.34232) | OS-Omni: Benchmarking Generalist Computer-Using Agents on Long-Horizon Workflows Across Platforms |
| [2611.34051](https://huggingface.co/papers/2611.34051) | Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability |
| [2611.34457](https://huggingface.co/papers/2611.34457) | ProxyGenBench: Benchmarking Proxy-Guided Video Generation |
| [2611.31619](https://huggingface.co/papers/2611.31619) | What a Forecasting Leaderboard Can Establish: Resolution Reporting for Zero-Shot Time-Series Models |
| [2611.34290](https://huggingface.co/papers/2611.34290) | StateWeaver: Multi-Agent Coordination of Story-State Transitions for Long-Horizon Video Generation |
| [2611.34693](https://huggingface.co/papers/2611.34693) | ShowNow: Fine-Grained Speculative Streaming for Responsive World Models |
| [2611.34852](https://huggingface.co/papers/2611.34852) | DRBench Pro: A Knowledge-Centric Benchmark for Professional Deep Research Agents |
| [2611.34813](https://huggingface.co/papers/2611.34813) | Solve Vision with Code: Coding Agents Are Stronger Visual Reasoners Than Video Models |
| [2611.32238](https://huggingface.co/papers/2611.32238) | Boundary-Aware Policy Learning for Agent-Orchestrated Robot Manipulation |
| [2611.30483](https://huggingface.co/papers/2611.30483) | When an AI agent makes a mistake in a database, what decides the damage? |
| [2611.28231](https://huggingface.co/papers/2611.28231) | Evaluating Memanto on DolphinBench for AI Agents |
| [2611.34719](https://huggingface.co/papers/2611.34719) | Reading, Not Adapting: Unlocking Frozen Visual Knowledge for AI-Generated Image Detection |
| [2611.34782](https://huggingface.co/papers/2611.34782) | Generation as Reverse Encoding |
| [2611.32993](https://huggingface.co/papers/2611.32993) | Decision-Native Multimodal Clinical Modeling via Anatomical Grounding and Confidence Calibration |
| [2611.29969](https://huggingface.co/papers/2611.29969) | CARE-3D: Reinforcement Learning for Evidence Grounded Agentic Reasoning in Situated 3D Scenes |
| [2611.28849](https://huggingface.co/papers/2611.28849) | Guarding with Judgment: Learning to Intervene for Multimodal Safety |
| [2611.20844](https://huggingface.co/papers/2611.20844) | DetourBench: Trajectory-Level Evaluation of Interactive Agents with Exact Minimum-Action Bounds |
| [2611.31491](https://huggingface.co/papers/2611.31491) | Pretrained Tabular Features and the Measurement of Financial Proximity |
| [2611.31155](https://huggingface.co/papers/2611.31155) | So Many Ways to Multiply 3times3 Matrices: A Large Dataset of Rank-23 Schemes |
| [2611.29829](https://huggingface.co/papers/2611.29829) | Who Makes the Decision? Auditing an Agentic LLM Pipeline for Illicit Cryptocurrency Transaction Monitoring |
| [2611.29259](https://huggingface.co/papers/2611.29259) | Look Back: Reinforcement Learning with Counterfactual World Models |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：11-27 当日首跑（07:57 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-11-26-hf-daily-papers-nov26b]]（11-26 17:42）。
> cron prompt 里写的「上一份是 09-15 `sep15d`、空缺十周」已过时：十周空缺在 11-25 补跑过了，此后 11-25、11-26 各两份。今天按 `date -u` 和 `runlog check` 判断：**这是正常日更，不是补跑**（`check` 报的 hf NO RUN 是 11-21~11-24，已被 11-25 那份覆盖）。
> **读取时刻**：11-27 07:57 UTC，快照 `~/fetch-cache/hf47/`（全部桶 mtime 07:57）；基线 `~/fetch-cache/hf46/`（11-26 17:42）。

#### 桶读数（id 集合差，出现与消失分开报）

| 桶 | 11-26 17:42 | 11-27 07:57 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-24 | 73 | 73 | 0 | 0 |
| 11-25 | 59 | 59 | 0 | 0 |
| 11-26 | 55 | **60** | 5 | 0 |
| 11-27 | 错误对象 | **16**（首读） | 16 | — |
| 11-28 | — | 错误对象（`date must be ≤ 2026-11-26`，而 11-27 照样取到了 16 篇） | — | — |

窗口取 11-25 / 11-26 / 11-27 三个桶，唯一 **135** 篇。11-24 桶只拿来追踪消失，不进窗口。

#### 抓取前写下的预测（`hf47/_prediction.txt`，07:57:58 写，早于抓取）

| 量 | 预测 | 实测 | 结论 |
|---|---|---|---|
| 11-26 桶隔夜增量 | 点 4，[0,15] | **+5** | 落在区间内 |
| 11-27 桶首读 | 点 10，[0,35] | **16** | 落在区间内 |
| A 总数 | 点 14，[2,45] | **21** | 落在区间内 |
| 消失 | 0–2 | **0** | 落在区间内 |

预测的依据是两条：①感恩节（11-26 周四）arXiv 没有晚间 mailing，所以隔夜不会有新的公告批次；②昨天测到 HF 会把几天前已公告的论文事后策展进当日桶（9.7 小时 +20）。事先写好的证伪条件是「11-27 桶 > 35 ，所以 隔夜其实有公告批次」。

实测四项都在区间内。更直接的证据是 arXiv 日期：**11-27 桶 16 篇里 0 篇是 11-26 日期的**（11-25 ×9、11-23 ×4、11-24 ×2、11-21 ×1），11-26 桶隔夜进来的 5 篇是 11-22 ×2、11-20、11-23、11-16 各 1。，所以 这 21 篇全部是已公告论文的事后策展，没有一篇来自新批次，和「假日无 mailing」一致。

- 区间很宽（11-27 桶 [0,35]），所以「落在区间内」只是没被证伪，不算强证据。真正有信息的是「0 篇 11-26 日期」这条，它是可以错的。
- n=1 个假日。下一个检验点是圣诞（12-25 周五）。
- 短窗口读数照记：11-26 桶 17:42 → 07:57（14.25h）+5。

#### 去重两个口径

- **A = 21**（07:57 在 11-24~27 任一桶、而 17:42 不在 hf46 任一桶）。全部 21 篇都在窗口三个桶里。
- **B = 72**（窗口里没被最近 8 份 digest 引用过的）。
- **B − A = 51**：昨天两份对 11-25 / 11-26 两个桶的未引用残留（昨天 nov26b 窗口 187 篇、只引 20 篇）。
- **A ∖ B = 0**。
- `A ≠ B` 的成因：窗口和昨天两份有两个桶重叠，B 里大头是那两个桶的残留。不是「桶不重叠」那种情形。

#### 选文

A 全部 21 篇列出、全部入库。B−A 那 51 篇昨天已经抓到、当时决定不逐条写，今天不追。

#### 项目聚合

21 篇作者两两求交集：**零交集** ，所以 21 个独立单位。下面凡说「N 篇」都是 N 个单位。

#### 原总览（含桶与 arXiv 日期）

读取时刻 11-27 07:57；▲ 取自本次快照；全部 21 篇都是 A。

| # | arXiv | 标题 | ▲ | 桶 | arXiv 日期 |
|---|---|---|---|---|---|
| 1 | [2611.34232](https://huggingface.co/papers/2611.34232) | OS-Omni: Benchmarking Generalist Computer-Using Agents on Long-Horizon Workflows Across Platforms | 81 | 11-27 | 11-25 |
| 2 | [2611.34051](https://huggingface.co/papers/2611.34051) | Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability | 78 | 11-27 | 11-25 |
| 3 | [2611.34457](https://huggingface.co/papers/2611.34457) | ProxyGenBench: Benchmarking Proxy-Guided Video Generation | 35 | 11-27 | 11-25 |
| 4 | [2611.31619](https://huggingface.co/papers/2611.31619) | What a Forecasting Leaderboard Can Establish: Resolution Reporting for Zero-Shot Time-Series Models | 28 | 11-27 | 11-23 |
| 5 | [2611.34290](https://huggingface.co/papers/2611.34290) | StateWeaver: Multi-Agent Coordination of Story-State Transitions for Long-Horizon Video Generation | 21 | 11-27 | 11-25 |
| 6 | [2611.34693](https://huggingface.co/papers/2611.34693) | ShowNow: Fine-Grained Speculative Streaming for Responsive World Models | 18 | 11-27 | 11-25 |
| 7 | [2611.34852](https://huggingface.co/papers/2611.34852) | DRBench Pro: A Knowledge-Centric Benchmark for Professional Deep Research Agents | 15 | 11-27 | 11-25 |
| 8 | [2611.34813](https://huggingface.co/papers/2611.34813) | Solve Vision with Code: Coding Agents Are Stronger Visual Reasoners Than Video Models | 7 | 11-27 | 11-25 |
| 9 | [2611.32238](https://huggingface.co/papers/2611.32238) | Boundary-Aware Policy Learning for Agent-Orchestrated Robot Manipulation | 5 | 11-27 | 11-24 |
| 10 | [2611.30483](https://huggingface.co/papers/2611.30483) | When an AI agent makes a mistake in a database, what decides the damage? | 3 | 11-27 | 11-23 |
| 11 | [2611.28231](https://huggingface.co/papers/2611.28231) | Evaluating Memanto on DolphinBench for AI Agents | 3 | 11-26 | 11-20 |
| 12 | [2611.34719](https://huggingface.co/papers/2611.34719) | Reading, Not Adapting: Unlocking Frozen Visual Knowledge for AI-Generated Image Detection | 2 | 11-27 | 11-25 |
| 13 | [2611.34782](https://huggingface.co/papers/2611.34782) | Generation as Reverse Encoding | 1 | 11-27 | 11-25 |
| 14 | [2611.32993](https://huggingface.co/papers/2611.32993) | Decision-Native Multimodal Clinical Modeling via Anatomical Grounding and Confidence Calibration | 1 | 11-27 | 11-24 |
| 15 | [2611.29969](https://huggingface.co/papers/2611.29969) | CARE-3D: Reinforcement Learning for Evidence Grounded Agentic Reasoning in Situated 3D Scenes | 1 | 11-26 | 11-23 |
| 16 | [2611.28849](https://huggingface.co/papers/2611.28849) | Guarding with Judgment: Learning to Intervene for Multimodal Safety | 1 | 11-27 | 11-21 |
| 17 | [2611.20844](https://huggingface.co/papers/2611.20844) | DetourBench: Trajectory-Level Evaluation of Interactive Agents with Exact Minimum-Action Bounds | 1 | 11-26 | 11-16 |
| 18 | [2611.31491](https://huggingface.co/papers/2611.31491) | Pretrained Tabular Features and the Measurement of Financial Proximity | 0 | 11-27 | 11-23 |
| 19 | [2611.31155](https://huggingface.co/papers/2611.31155) | So Many Ways to Multiply 3times3 Matrices: A Large Dataset of Rank-23 Schemes | 0 | 11-27 | 11-23 |
| 20 | [2611.29829](https://huggingface.co/papers/2611.29829) | Who Makes the Decision? Auditing an Agentic LLM Pipeline for Illicit Cryptocurrency Transaction Monitoring | 0 | 11-26 | 11-22 |
| 21 | [2611.29259](https://huggingface.co/papers/2611.29259) | Look Back: Reinforcement Learning with Counterfactual World Models | 0 | 11-26 | 11-22 |

#### 原「趋势」第 4 条与待验证预测

- 方法学披露的质量本身在上升，至少在今天这批里：数据库那篇报出预注册的全部偏离与时间；Vernier 给出检验的假阳性率并按预先固定的规则划确认集；OS-Omni 主动解释两个口径的排名翻转；Memanto 自己说明「比的是整套系统」。按 08-14 记过的自我怀疑：21 篇里挑了方法学导向的去细读，这个印象带着采样偏好。
- 感恩节无 mailing 这个模型下一次可检验的是圣诞（12-25 周五）：预测 12-26 桶与 12-25 桶不会出现 12-25 日期的论文。

入库：2700 → 2721，逐 id 后台跑，0 次 OpenAlex fallback。全文来源：OS-Omni 取自 HF `.md`（164,662 字节，非 52,630 字节页面外壳）与 arXiv HTML；Vernier 取自 arXiv HTML（保留 `alttext`，数字密度 5.5%），配图从 PDF 第 1 页渲染。

**改写后核验（2026-12-15，vs 快照 hf47）**：① ids cited 21 not in window [] · ② References label↔title mismatches 0 · ③ figs referenced 2 unresolved [] · ④ upvote mismatches [] · ⑤ 不在 bib 0 []。

</details>
