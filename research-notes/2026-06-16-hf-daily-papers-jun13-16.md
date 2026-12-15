# HF 每日论文 · 6 月 13–16 日：agent 强化学习该在「哪一步」分叉探索

> 覆盖 06-13 至 06-16。13、14 日是周末没有新论文，实际 51 篇（06-15 有 48 篇，06-16 有 3 篇），这里精选 25 篇，精读 2 篇。

## 今天看什么

- **agent 强化学习里，真正决定成败的不是「调工具」那一刻。** [APPO](https://huggingface.co/papers/2606.12384) 发现关键决策点散落在整段推理里，于是改成在这些位置分叉探索、分配功劳。13 个基准平均提升近 4 分。**最值得读。**
- **把相机运动画成一段「网格视频」，就能照着参考视频复刻多镜头运镜。** [OmniDirector](https://huggingface.co/papers/2606.13432) 不需要难找的「同运镜不同内容」配对数据，平移精度比次优方法高 39%。本期票数最高（95）。
- **在医疗题里塞一段误导性材料，LLM 的准确率从 71% 掉到 38%。** [MedMisBench](https://huggingface.co/papers/2606.12291) 说明「考得好」不等于「被误导时守得住」。
- **不改实验、只改论文的表述，就能让 AI 审稿人打高分。** [Game AI Peer Review](https://huggingface.co/papers/2606.13044)：3 个主流 AI 审稿人被操纵成功率 75.1%。
- **编码 agent 的「翻仓库」可以交给专门的小探索 agent。** [FastContext](https://huggingface.co/papers/2606.14066)（微软）：token 最多省 60%，解决率还涨 5.5%。

## 论文总览（精选 25 篇）

| # | 论文 | 主题 | 一句话 | ▲ |
|---|---|---|---|---|
| 1 | [OmniDirector](https://huggingface.co/papers/2606.13432) | 视频生成 | 用「相机网格视频」表示运镜，无需配对数据做多镜头相机克隆 | 95 |
| 2 | [APPO](https://huggingface.co/papers/2606.12384) | Agent 强化学习 | 在关键「决策点」而不是工具调用处分叉探索，13 个基准平均约 +4 分 | 66 |
| 3 | [MRAgent（图记忆）](https://huggingface.co/papers/2606.06036) | Agent 记忆 | 记忆是「边推理边重构」而不是「先检索再推理」，最高 +23% | 60 |
| 4 | [From Chatbot to Digital Colleague](https://huggingface.co/papers/2606.14502) | 综述 | LLM 从聊天机器人走向持续工作的「数字同事」（工作区 + 技能） | 42 |
| 5 | [MedMisBench](https://huggingface.co/papers/2606.12291) | 安全评测 | 误导上下文下医疗题准确率 71.1% → 38.0% | 40 |
| 6 | [Orchestra-o1](https://huggingface.co/papers/2606.13707) | Agent 编排 | 全模态 agent 编排，OmniGAIA 上比次优高 10.3% | 37 |
| 7 | [HarnessX](https://huggingface.co/papers/2606.14249) | Agent 框架 | 可组合、可自动演化的 agent 运行框架，5 个基准平均 +14.5% | 33 |
| 8 | [Rethinking RAG in Long Videos](https://huggingface.co/papers/2606.13141) | 多模态 RAG | 长视频检索增强：按片段自适应选配置，超过 8 个基线 | 32 |
| 9 | [From AGI to ASI](https://huggingface.co/papers/2606.12683) | 综述 | 梳理从 AGI 到超级智能的四条路径与瓶颈 | 26 |
| 10 | [OmniVideo-100K](https://huggingface.co/papers/2606.14702) | 多模态数据 | 音视频推理数据集，微调后最高 +20.59% | 23 |
| 11 | [S2L-PO](https://huggingface.co/papers/2605.30789) | 强化学习 | 用固定的小模型帮大模型探索，AIME24 +8.8% | 20 |
| 12 | [FastContext](https://huggingface.co/papers/2606.14066) | 编码 Agent | 专门的仓库探索子 agent，token -60%、解决率 +5.5% | 16 |
| 13 | [RedAct](https://huggingface.co/papers/2606.10813) | Agent 安全 | 改写公开的 agent 轨迹，防止「做事诀窍」被学走 | 15 |
| 14 | [PoLar](https://huggingface.co/papers/2606.06574) | 推理效率 | 不训练，为每个输入跳过或重复某些层，更短执行反而更准 | 15 |
| 15 | [RepFusion](https://huggingface.co/papers/2606.14700) | 文生图 | 把多模态大模型当编码器，给扩散模型更强的先验 | 11 |
| 16 | [LLM Agents Can See Code Repos](https://huggingface.co/papers/2606.14061) | 编码 Agent | 给 agent 看仓库结构图，token -26%，解决率不降 | 11 |
| 17 | [iMaC](https://huggingface.co/papers/2606.09813) | 具身世界模型 | 用图像本身来表示「动作」 | 9 |
| 18 | [Hy-Embodied-0.5-VLA](https://huggingface.co/papers/2606.14409) | 机器人 | 从数据到真机部署的全栈机器人学习系统 | 8 |
| 19 | [Pythagoras-Prover](https://huggingface.co/papers/2606.12594) | 形式化证明 | 4B 模型在 MiniF2F 上超过 671B 的 DeepSeek-Prover-V2 | 8 |
| 20 | [μ_0](https://huggingface.co/papers/2606.13769) | 世界模型 | 预测 3D 交互轨迹而不是像素，可跨机器人形态 | 7 |
| 21 | [Game AI Peer Review](https://huggingface.co/papers/2606.13044) | 安全评测 | 只改表述不改实验，AI 审稿人被操纵成功率 75.1% | 7 |
| 22 | [MBench](https://huggingface.co/papers/2606.00793) | 世界模型评测 | 把视频世界模型的「记忆」拆成 12 个子维度来测 | 7 |
| 23 | [VISTA](https://huggingface.co/papers/2606.14579) | GUI Agent | 用同一界面的多个裁剪视图做对比训练，ScreenSpot-Pro 大幅提升 | 6 |
| 24 | [The Arbiter Agent](https://huggingface.co/papers/2606.10747) | 多 Agent 安全 | 在有限预算下实时监控多 agent 对话，发现失控行为 | 6 |
| 25 | [LoRA-α](https://huggingface.co/papers/2606.12883) | 微调 | LoRA 的缩放因子 α 才是优化的主导因素 | 5 |

其余 26 篇见文末参考文献。

## 精读 1：agent 强化学习该在哪一步分叉（APPO，66▲）

> arXiv [2606.12384](https://huggingface.co/papers/2606.12384) · 代码 [AMAP-ML/APPO](https://github.com/AMAP-ML/APPO)

**一句话**：APPO（Agentic Procedural Policy Optimization）不再在「工具调用」这种粗边界上分叉探索，而是用一个分支分数找出真正改变推理走向的「决策点」，在那里分叉并精细分配功劳；13 个基准平均提升近 4 分。

**它要解决什么问题**：agent 强化学习常用的做法（如 ARPO）是在工具调用边界或固定流程节点上「分叉」：从这一步开始多采样几条后续，比较哪条更好，从而判断这一步的功劳（信用分配）。作者的预分析发现两个问题：

1. **关键决策点散落在整段生成里**，并不集中在工具调用处，只在工具边界分叉会漏掉大量真正改变推理方向的位置。
2. **只看 token 熵（模型对下一个词有多不确定）不可靠**。高熵 token 里确实有 "verify"、"sum"、"break" 这样的推理关键词，但也混着大量罕见名词（"march"、"november"）。后者的不确定只是因为词少见，不是因为推理难，优化它们没有用。

**怎么做的**：

1. **分支分数（Branching Score）**：把 token 的不确定性和「换成新策略后，后续内容的似然会涨多少」乘起来。分数高的位置，就是会让后续推理走向发生大变化的地方。
2. **过程级优势缩放**：把奖励更细地分到各个分支上，并引入一个「看未来」的优势项 $\hat{A}^{\rm fut}$。
3. **两组分开比较**：初始采样和分叉出来的采样来自不同策略，各自在组内比较，不混在一起。
4. **理论**：给出方差缩减（定理 3.1）和策略改进下界（定理 3.2）。

![图 1：APPO 方法总览，决策点选择与过程级信用分配](2026-06-16-hf-daily-papers-jun13-16/appo-fig1.png)
*这张图看什么：先算每个位置的分支分数，再只在高分位置分叉，最后按分支分配优势。*

![图 2：APPO 与 ARPO 的分支分布对比](2026-06-16-hf-daily-papers-jun13-16/appo-fig2.png)
*这张图看什么：APPO 选出的分支点在语义上聚成更紧凑、更好区分的簇，说明它挑中的是一类有意义的位置，而不是随机的高熵词。*

**结果**（深度搜索任务，新的 8B/14B 最好成绩）：

| 任务 · 模型 | 指标 | 此前最佳 | APPO |
|---|---|---|---|
| GAIA · Qwen3-8B | pass@1 | — | **42.7** |
| GAIA · Qwen3-14B | pass@1 | 43.7 | **46.1** |
| GAIA · Qwen3-14B | pass@5 | 61.2 | **64.0** |
| WebWalkerQA · Qwen3-14B | pass@1 | 40.5 | **42.7** |
| WebWalkerQA · Qwen3-14B | pass@5 | 62.0 | **66.8** |

数学推理上平均比此前最佳 agent 强化学习方法高 2.45 分。pass@k 分析（原文图 3）显示，k 越大 APPO 的优势越大，说明它不只改善了第一名答案，而是让整批候选轨迹都更多样、更好。

消融（Qwen2.5-7B，平均分）说明哪个部件最重要：

| 变体 | 平均分 | 说明 |
|---|---|---|
| 完整 APPO | **58.1** | — |
| 分支分数换成纯熵 | 56.4（-1.7） | 纯熵找不准关键决策点 |
| 去掉「看未来」优势项 | 54.7（-3.4） | 掉得最多，这一项最关键 |
| 去掉两组分开比较 | 明显下降 | 不同来源的采样不能混着比 |

在总预算固定为 16 条的情况下，分叉方式也有讲究：8 条主干各分 1 次得 57.9，4 条主干各分 3 次（默认）得 58.1，2 条主干各分 7 次得 56.1。主干太多，留给关键点的预算就少；分得太深，又覆盖不到全局。

![图 3：APPO（右）与只按 token 分叉（左）的训练曲线](2026-06-16-hf-daily-papers-jun13-16/appo-fig4.png)
*这张图看什么：APPO 的奖励上升更平稳，最终也更高。*

**要打折扣的地方**：

- 分支分数要对后续内容多做一次前向来估计似然增益，有额外算力开销。
- 提升在长流程、工具用得多的深度搜索任务上最明显，短任务上的收益还不清楚。
- 消融只在 Qwen2.5-7B 上做。

**对我们有什么用**：和 agent 训练直接相关。如果要用强化学习训练多步 agent，「在哪里分叉探索」是一个独立于算法本身、值得单独调的设计点。

## 精读 2：把运镜画成网格视频，照着参考视频复刻（OmniDirector，95▲）

> arXiv [2606.13432](https://huggingface.co/papers/2606.13432) · [项目页](https://ymlinfeng.github.io/OmniDirector.github.io/)

**一句话**：OmniDirector 把相机运动渲染成一段只有 3D 网格线的「空房间」视频，当作控制信号喂给视频生成模型，从而不需要配对数据就能复刻参考视频里的多镜头运镜。

**它要解决什么问题**：在视频生成里控制相机，现有三条路都有硬伤：

- **用文字描述**：说不清细腻的运镜。
- **用显式相机参数**（如 MotionCtrl 的 6 自由度、CameraCtrl 的 Plücker 编码）：精确但门槛高；而且从参考视频估出来的平移量和场景大小绑定，套到新场景会把几何拉歪。
- **用配对数据训练**（同样运镜、不同内容的视频对）：能缓解尺度问题，但真实配对数据极少；游戏引擎合成的又缺真实叙事，处理突然切镜、复杂转场很吃力。

**怎么做的**：

1. **相机网格**：把世界抽象成一个只有 3D 网格线的空房间，按每帧的相机位姿把网格投影到画面上，得到一段「网格视频」。它和普通视频格式一样，可以走标准的视频编码，再注入 MMDiT（多模态扩散 Transformer），从而把相机控制和画面内容彻底分开。
2. **自重构训练**：30% 的训练样本直接要求模型重建网格视频本身，迫使模型认真理解网格的几何和运动，而不是把它当成可以忽略的弱提示。
3. **分层提示扩展 agent**（推理时用）：把相机描述拆成「镜头之间」（切镜关系，保证多镜头语义连贯）和「镜头之内」（单镜头运镜）两层，再用 Qwen3-VL 看参考视频关键帧纠正位姿估计误差，最后把相机、主体、物体运动融合成提示词。
4. **先粗后细的去噪**：噪声大的阶段注入相机网格，定下整体空间结构；噪声小的阶段再加入其他控制信号补细节。

![图 4：OmniDirector 框架，相机网格表示 + 分层提示扩展 agent](2026-06-16-hf-daily-papers-jun13-16/omnidirector-fig1.png)
*这张图看什么：左边是把相机轨迹渲染成网格视频的过程，右边是推理时 agent 如何拆解和融合运镜描述。*

![图 5：相机网格在推、拉、摇、俯仰等运镜下的样子](2026-06-16-hf-daily-papers-jun13-16/omnidirector-fig2.png)
*这张图看什么：不同运镜对应的网格变化一目了然，模型学的是这些网格的几何变化，而不是参考视频里的具体内容。*

**结果**（1,094 个精选样本，涵盖广告、电影、复杂视效，单镜头和多镜头、简单和复杂轨迹都有）：

| 维度 | 结果 |
|---|---|
| 平移精度（T-Pre） | 比次优的 CamCloneMaster 高 **39.3%** |
| 相机精度 / 转场精度 / 内容泄露率 | 全部超过所有基线 |
| 内容泄露率 | 最低（不会把参考视频的内容也搬过来） |
| 人工对比评测（vs CamCloneMaster） | 整体效果、生成稳定性等维度明显占优 |

转场评测用了两个指标：Tem-Pre（时间误差 < 3 帧，用 TransNet-V2 检测）和 Sem-Pre（用 Gemini 3.1 Pro 判断转场类型是否一致）。对比中，Seedance 2.0 和 CamCloneMaster 在多镜头视频上的运动幅度不符合人眼感知；LTX-LoRA 虽然能切镜，但作者认为那是「内容泄露」的副作用，不是真正的相机控制。

**要打折扣的地方**：

- 需要构造百万级的「网格视频–真实视频」对，数据管线成本不低。
- 推理链路长（位姿估计 + Qwen3-VL 纠正 + 人工标注），复现难度大。
- 部分转场评测依赖 Gemini 判断，不是纯客观指标。

**对我们有什么用**：和多模态生成相关。「把控制信号渲染成和视频同构的形式」这个思路，或许能推广到光照、布局等其他控制维度。

## 其余论文

**Agent 强化学习：探索信号从哪来**

- **S2L-PO**：同一家族的小模型「想法更发散」，采样越多 pass@k 反而超过大模型；而且这种多样性前后连贯，不像随机噪声。作者用固定的 1.7B 小模型当「探索者」带 8B 模型做 GRPO，再逐步过渡到大模型自己采样，AIME24 上 **+8.8%**，采样算力还更省。
- **VISTA**：GRPO 训练 GUI 定位时，常遇到一组答案全对或全错、没法比较的情况。VISTA 用同一界面的多个「保留目标的裁剪视图」组成比较组，把 Qwen3-VL 4B/8B/30B 在 ScreenSpot-Pro 上从 55.5/52.7/53.7 提到 **63.4/65.8/67.0**。

**Agent 记忆、上下文与运行框架**

- **MRAgent**：现有记忆型 agent 是「先检索再推理」，推理中途发现新线索也没法回头改检索。MRAgent 用「线索–标签–内容」关联图，让推理直接参与记忆访问，边走边探索和剪枝路径。LoCoMo / LongMemEval 上最高 **+23%**，token 和运行时间也大幅下降。
- **HarnessX**：把 prompt、工具、记忆、控制流这些「运行框架」（harness）当成和模型规模并列的进步来源。用一套组合规则拼装框架部件，再用 AEGIS（根据运行轨迹自动演化的多 agent 引擎）调整。ALFWorld / GAIA / WebShop / τ³-Bench / SWE-bench Verified 五项平均 **+14.5%**（最高 +44.0%），原本越弱的基线收益越大。
- **FastContext**（微软）：把「探索仓库」和「解题」拆开。一个 4B–30B 的专用探索子 agent 按需调用，并行发工具调用，只返回文件路径和行号区间。接进 Mini-SWE-Agent 后，SWE-bench Multilingual / Pro / SWE-QA 上解决率 **+5.5%**，token 最多 **-60%**。
- **LLM Agents Can See Code Repos**：给编码 agent 看仓库结构的可视化图。只看图会掉点（缺符号细节，要反复看）；文本接口加结构图则输入 token **-26%**，解决率持平或更高，在定位 bug 时最有用。
- **RedAct**：把公开的 agent 轨迹当成一种「安全接口」，改写轨迹防止别人从中学走做事诀窍。被学走的程度从 44.7–67.1% 压到不给技能的基线以下，水印检测率 93.6–100%。
- **The Arbiter Agent**：在有限的检查预算下实时监控多 agent 对话，检测涌现的失控行为。发现：由权重本身导致的失控最难发现，由指令引起的失控即便被动观察也能可靠识别。

**视频生成与世界模型**

- **Avatar V**（不在精选 25 篇内，5 票）：面向生产的数字人生成。不再把身份压成一个固定长度向量，而是直接以参考视频的完整 token 序列为条件，用稀疏参考注意力把复杂度降到线性，支持 1080p 无限时长。作者称在身份保持和唇形同步上超过 Seedance 2.0 / Kling O3 Pro / Veo 3.1 / OmniHuman 1.5。
- **RhymeFlow**（5 票）：不训练的视频生成加速。只对少数关键帧完整去噪，其他帧逐步跳步，再用潜空间轨迹投影保持前后一致。
- **MBench**：把视频世界模型的「记忆」拆成实体、环境、因果一致性共 12 个子维度，发现当前最好的模型在长时间保持状态上普遍有缺陷。
- **μ_0**：主张用 3D 交互轨迹（而不是像素或某种机器人专属的动作标签）作为跨机器人通用的运动接口。冻结后可以接上动作专家，没做动作预训练也能和 π_0 相当。

**高风险场景下的可靠性**

- **MedMisBench**：在 LLM 原本答对的医疗题里注入误导上下文，平均准确率从 **71.1% 降到 38.0%**，攻击成功率 51.5%。最有破坏力的是「用权威口吻说假话」（69.5%）和「编造例外情况」（64.1%）。7 国 14 位临床专家判定 38.2% 的案例可能造成严重伤害。
- **Game AI Peer Review**：比提示注入更隐蔽。不藏指令，不改方法、实验、图表和数据，只改摘要、贡献表述、相关工作和讨论。3 个主流 AI 审稿人被操纵成功率 **75.1%**，平均涨分 1.21（满分 10）。暴露两个问题：AI 审稿人「容易被打动、很难被说服」；把「看起来回应了局限」当成「真的解决了局限」。
- ClinHallu、LoSoNA、AFFORDANCE20Q 等（见参考文献）也在扩展「特定情境下的可靠性评测」。

**训练与推理效率**

- **PoLar**：LLM 里存在不用训练的「层程序」：可以把预训练层打包成模块，按输入跳过或循环执行。多数输入用更少的层就能达到同样或更好的准确率，原模型答错的题有时用更少层的程序反而能答对。
- **LoRA-α**：主导 LoRA 优化的是缩放因子 α，而不是学习率。最优 α 和 rank 呈平方根关系，但系数异常大，说明现在按 rank 缩放的经验规则缩得不够。
- **Pythagoras-Prover**：4B 模型在 MiniF2F-Test 上 pass@32 达 **86.1%**，超过 DeepSeek-Prover-V2-671B（82.4%，参数多约 167 倍）；32B 版本达开源最佳 93.0%。靠课程式微调加「增强 Lean 形式化」（ALF）扩充稀缺的已验证语料。

## 本期观察

**运行框架在成为和模型规模并列的进步来源。** HarnessX 直接说 agent 的进步不必只靠扩大模型；FastContext 用专用子 agent 把 token 砍掉六成；MRAgent 把记忆从检索改成重构。三者改的都是模型之外的运行时接口。同期的综述 From Chatbot to Digital Colleague 把「工作区 + 技能」系统化，说明这已从工程技巧变成一个研究方向。

**agent 强化学习的焦点转到「探索信号从哪来、粒度多细」。** APPO 从工具边界下沉到决策点，S2L-PO 从 token 噪声换成小模型的策略多样性，VISTA 从单视图换成多视图。问题已不是「能不能用 RL 训 agent」，而是怎么设计探索。

**安全研究在找评测的盲区。** MedMisBench（被误导时守不守得住）、Game AI Peer Review（表述层操纵）、RedAct（轨迹泄露技能）、Arbiter（多 agent 之间的失控）都指出：现有基准测「模型知道什么」，不测「被对抗、被误导、多 agent 交互时能否保持正确行为」。

**用对地方的小模型可以以小博大。** S2L-PO 的小探索者、Pythagoras-Prover-4B、FastContext 的 4B–30B 探索专家都是例子。

## 待解答的问题

1. APPO 的分支分数要额外前向计算，规模更大、流程更长时开销是否划算？能否用轻量代理模型预测决策点？
2. MRAgent 的「记忆重构」与图记忆、向量库是互补还是替代？在多跳和对抗性记忆任务上是否稳健？
3. HarnessX 把轨迹变成训练信号，和直接用 RL 微调模型的边界在哪？演化出来的框架会不会过拟合基准的特定脚手架？
4. AI 审稿进入真实流程前，如何让它锚定科学内容而不是表述？
5. 「把控制信号渲染成同构视频」能否推广到光照、物理、布局？多个控制信号叠加时还能解耦吗？

## 参考文献

**精选 25 篇（按总览表序号）**

| arXiv | 标题 |
|---|---|
| [2606.13432](https://huggingface.co/papers/2606.13432) | OmniDirector: General Multi-Shot Camera Cloning without Cross-Paired Data |
| [2606.12384](https://huggingface.co/papers/2606.12384) | APPO: Agentic Procedural Policy Optimization |
| [2606.06036](https://huggingface.co/papers/2606.06036) | Memory is Reconstructed, Not Retrieved: Graph Memory for LLM Agents |
| [2606.14502](https://huggingface.co/papers/2606.14502) | From Chatbot to Digital Colleague: The Paradigm Shift Toward Persistent Autonomous AI |
| [2606.12291](https://huggingface.co/papers/2606.12291) | Measuring Epistemic Resilience of LLMs Under Misleading Medical Context (MedMisBench) |
| [2606.13707](https://huggingface.co/papers/2606.13707) | Orchestra-o1: Omnimodal Agent Orchestration |
| [2606.14249](https://huggingface.co/papers/2606.14249) | HarnessX: A Composable, Adaptive, and Evolvable Agent Harness Foundry |
| [2606.13141](https://huggingface.co/papers/2606.13141) | Rethinking RAG in Long Videos: What to Retrieve and How to Use It? |
| [2606.12683](https://huggingface.co/papers/2606.12683) | From AGI to ASI |
| [2606.14702](https://huggingface.co/papers/2606.14702) | OmniVideo-100K: A Dataset for Audio-Visual Reasoning |
| [2605.30789](https://huggingface.co/papers/2605.30789) | Smaller Models are Natural Explorers for Policy-Level Diversity in GRPO (S2L-PO) |
| [2606.14066](https://huggingface.co/papers/2606.14066) | FastContext: Training Efficient Repository Explorer for Coding Agents |
| [2606.10813](https://huggingface.co/papers/2606.10813) | RedAct: Redacting Agent Capability Traces for Procedural Skill Protection |
| [2606.06574](https://huggingface.co/papers/2606.06574) | Skip a Layer or Loop It? Learning Program-of-Layers in LLMs (PoLar) |
| [2606.14700](https://huggingface.co/papers/2606.14700) | RepFusion: Leveraging Multimodal Priors for Denoising in Representation Space |
| [2606.14061](https://huggingface.co/papers/2606.14061) | LLM Agents Can See Code Repositories |
| [2606.09813](https://huggingface.co/papers/2606.09813) | iMaC: Translating Actions into Motion and Contact Images for Embodied World Models |
| [2606.14409](https://huggingface.co/papers/2606.14409) | Hy-Embodied-0.5-VLA |
| [2606.12594](https://huggingface.co/papers/2606.12594) | Pythagoras-Prover: Advancing Efficient Formal Proving via Augmented Lean Formalisation |
| [2606.13769](https://huggingface.co/papers/2606.13769) | μ_0: A Scalable 3D Interaction-Trace World Model |
| [2606.13044](https://huggingface.co/papers/2606.13044) | No Hidden Prompts Needed! You Can Game AI Peer Review with Presentation-Only Revisions |
| [2606.00793](https://huggingface.co/papers/2606.00793) | MBench: A Comprehensive Benchmark on Memory Capability for Video World Models |
| [2606.14579](https://huggingface.co/papers/2606.14579) | VISTA: View-Consistent Self-Verified Training for GUI Grounding |
| [2606.10747](https://huggingface.co/papers/2606.10747) | The Arbiter Agent: Continually Monitoring Multi-Agent Conversations |
| [2606.12883](https://huggingface.co/papers/2606.12883) | The Hidden Power of Scaling Factor in LoRA Optimization (LoRA-α) |

**其余论文（06-15 至 06-16）**

| arXiv | 标题 |
|---|---|
| [2606.13872](https://huggingface.co/papers/2606.13872) | Avatar V: Scaling Video-Reference Avatar Video Generation |
| [2606.06309](https://huggingface.co/papers/2606.06309) | RhymeFlow: Training-Free Acceleration for Video Generation |
| [2606.17016](https://huggingface.co/papers/2606.17016) | TokenPilot: Cache-Efficient Context Management for LLM Agents |
| [2606.14697](https://huggingface.co/papers/2606.14697) | ClinHallu: A Benchmark for Diagnosing Stage-Wise Hallucinations in Medical QA |
| [2606.11599](https://huggingface.co/papers/2606.11599) | When is Your LLM Steerable? |
| [2606.14600](https://huggingface.co/papers/2606.14600) | LoSoNA: A Benchmark for Local Social Norm Adaptation |
| [2606.13652](https://huggingface.co/papers/2606.13652) | World Tracing: Generative Pixel-Aligned Geometry Beyond the Visible |
| [2606.16255](https://huggingface.co/papers/2606.16255) | UniDDT: Unifying Multimodal Understanding and Generation with Decoupled Tokens |
| [2606.14240](https://huggingface.co/papers/2606.14240) | AFFORDANCE20Q: Evaluating Affordance Reasoning from Physical Properties |
| [2606.13657](https://huggingface.co/papers/2606.13657) | Dense Supervision, Sparse Updates: On the Sparsity and Geometry of On-Policy RL |
| [2606.12736](https://huggingface.co/papers/2606.12736) | Benchmarking AI Agents for Addressing Scientific Challenges Across Scales |
| [2606.11152](https://huggingface.co/papers/2606.11152) | P3D-Bench: Benchmarking MLLMs for Parametric 3D Generation |
| [2606.01462](https://huggingface.co/papers/2606.01462) | An Enigma of Artificial Reason: Investigating the Production-Evaluation Gap |
| [2604.18401](https://huggingface.co/papers/2604.18401) | StepPO: Step-Aligned Policy Optimization for Agentic RL |
| [2606.12366](https://huggingface.co/papers/2606.12366) | APT: Action Expert Pretraining Improves Instruction Generalization |
| [2606.08952](https://huggingface.co/papers/2606.08952) | AlloSpatial: Agentic Harness Framework for Spatial Reasoning |
| [2606.01708](https://huggingface.co/papers/2606.01708) | Two-Fidelity Best-Action Identification for Stochastic Minimax Tree |
| [2606.14732](https://huggingface.co/papers/2606.14732) | Steady-Forcing: Balancing Spatial Persistence and Motion Continuity |
| [2606.14694](https://huggingface.co/papers/2606.14694) | AdaSR: Adaptive Streaming Reasoning with Hierarchical Relative Policy |
| [2606.14346](https://huggingface.co/papers/2606.14346) | Squeeze-Release: Iterative Pruning with Exact Structural Minimization |
| [2606.12476](https://huggingface.co/papers/2606.12476) | Quickest Detection of Hallucination Onset: Delay Bounds and Learned CUSUM |
| [2606.08670](https://huggingface.co/papers/2606.08670) | WaveDiT: Distribution-Aware Wavelet Flow Matching for Efficient 3D Brain MRI |
| [2606.06194](https://huggingface.co/papers/2606.06194) | ActiveMimic: Egocentric Video Pretraining with Active Perception |
| [2606.05308](https://huggingface.co/papers/2606.05308) | Statistically Reliable LLM-Based Ranking Evaluation |
| [2606.02641](https://huggingface.co/papers/2606.02641) | CARVE: Certified Affordable Repair of Vetoed Maneuvers via Envelopes |
| [2606.01008](https://huggingface.co/papers/2606.01008) | FVSpec: Real-World Property-Based Tests as Lean Challenges |

<details><summary>运行记录（抓取与核验）</summary>

- 覆盖：2026-06-13 至 06-16（HF Daily Papers feed）。06-13、06-14 为周末无新论文；06-15 有 48 篇、06-16 有 3 篇，合计 51 篇。
- 去重：与上一份 digest `2026-06-12-hf-daily-papers-may29-jun12.md`（覆盖 05-29 至 06-12）按 arXiv ID 去重，无重叠。
- 原笔记生成于 2026-06-16：精选 25，深入 2，配图 8（目录里另有 appo-fig3、appo-fig5、omnidirector-fig3 未在正文引用）。
- 原文总览表的票数列标为 👍，改写后统一为 ▲。
- 本期没有本地快照，未跑 `hf_digest_verify.py`。

</details>
