# HF 每日论文 · 6 月 30 日–7 月 8 日：世界模型想当「通用底座」，LLM RL 发现自己优化错了对象

**日期**: 2026-07-08
**Tags**: #hf-daily-papers #weekly-digest #world-models #on-policy-distillation #agentic-rl #train-inference-mismatch #agent-abstention

> 本份覆盖 6 月 30 日到 7 月 8 日共 9 天进入 Hugging Face Daily Papers 的 225 篇论文（7 月 4、5 日是周末，没有新论文）。下面挑出按 upvotes 排名前 25 篇和另外 15 篇值得留意的。

## 今天看什么

- **一个模型同时预测「世界下一刻的状态」，再读出成文字、图像或机器人动作。** 智源 FlagScale 团队的 [Orca](https://huggingface.co/papers/2606.30534) 以 306▲ 断层第一。冻结主干、只训练轻量读出头，4B 模型在视频理解上比同尺寸 Qwen3.5 高 5.1 分。**最值得读。**
- **LLM 强化学习一直在优化「训练用的那份策略」，可真正生成数据和部署的是「推理引擎里的那份」。** 天津大学 × 阿里的 [MIPU](https://huggingface.co/papers/2606.29526) 指出两者会因精度和实现差异分叉，提出只接受「确实改善了推理策略」的更新。FP8 量化场景下，基线训练后期会崩溃，MIPU 一直稳定。
- **agent 知不知道什么时候该停手？** [Agentic Abstention](https://huggingface.co/papers/2606.28733)（146▲）发现更强的模型有时反而更晚放弃。
- **不用搭 Docker 环境也能验证 coding agent 的补丁。** [Dockerless](https://huggingface.co/papers/2606.28436) 的 AUC 比最强开源验证器高 14.3 点。
- on-policy 蒸馏（让学生在自己的输出上向老师学）又出了 DOPD、UI-MOPD、AsyncOPD 三个变体，开始集中研究它在什么情况下失效。

## 论文总览（按 upvotes 排序，前 25 篇）

| # | 论文 | arXiv | 一句话 | ▲ |
|---|---|---|---|---|
| 1 | [Orca](https://huggingface.co/papers/2606.30534) | [2606.30534](https://arxiv.org/abs/2606.30534) | 以「预测下一状态」统一文本、图像、动作的世界基础模型 | 306 |
| 2 | [MIPU](https://huggingface.co/papers/2606.29526) | [2606.29526](https://arxiv.org/abs/2606.29526) | RL 应保证推理策略单调变好，而不是训练策略 | 156 |
| 3 | [Agentic Abstention](https://huggingface.co/papers/2606.28733) | [2606.28733](https://arxiv.org/abs/2606.28733) | 测 agent 是否知道何时该停手 | 146 |
| 4 | [Program-as-Weights](https://huggingface.co/papers/2607.02512) | [2607.02512](https://arxiv.org/abs/2607.02512) | 把「模糊函数」写成可训练的权重，而不是规则代码或 LLM 调用 | 116 |
| 5 | [Dockerless](https://huggingface.co/papers/2606.28436) | [2606.28436](https://arxiv.org/abs/2606.28436) | 不依赖执行环境的 coding agent 补丁验证器 | 108 |
| 6 | [DOPD](https://huggingface.co/papers/2606.30626) | [2606.30626](https://arxiv.org/abs/2606.30626) | 双路径 on-policy 蒸馏，处理师生信息不对称 | 103 |
| 7 | [Agents-A1](https://huggingface.co/papers/2606.30616) | [2606.30616](https://arxiv.org/abs/2606.30616) | 35B MoE agent 靠拉长任务步数达到万亿参数级表现 | 94 |
| 8 | [LiveEdit](https://huggingface.co/papers/2606.26740) | [2606.26740](https://arxiv.org/abs/2606.26740) | 实时流式的扩散视频编辑 | 82 |
| 9 | [BlockPilot](https://huggingface.co/papers/2606.31315) | [2606.31315](https://arxiv.org/abs/2606.31315) | 扩散式推测解码按实例自适应选草稿策略 | 76 |
| 10 | [VLA 微调后还记得常识吗](https://huggingface.co/papers/2606.19297) | [2606.19297](https://arxiv.org/abs/2606.19297) | 测机器人 VLA 模型微调后保留多少常识 | 75 |
| 11 | [OmniOpt](https://huggingface.co/papers/2607.04033) | [2607.04033](https://arxiv.org/abs/2607.04033) | 100 多个现代优化器的分类、几何分析和基准 | 68 |
| 12 | [UI-MOPD](https://huggingface.co/papers/2607.04425) | [2607.04425](https://arxiv.org/abs/2607.04425) | 跨平台 GUI agent 持续学习的多平台 on-policy 蒸馏 | 65 |
| 13 | [AgenticSTS](https://huggingface.co/papers/2607.02255) | [2607.02255](https://arxiv.org/abs/2607.02255) | 内存有上限时长程 agent 的测试床 | 60 |
| 14 | [场景是物体，不是基元](https://huggingface.co/papers/2606.29513) | [2606.29513](https://arxiv.org/abs/2606.29513) | 无相机位姿时按物体实例做 3D tokenization | 52 |
| 15 | [ResearchStudio-Reel](https://huggingface.co/papers/2607.04438) | [2607.04438](https://arxiv.org/abs/2607.04438) | 论文自动变成海报、讲解视频、博客 | 51 |
| 16 | [Embodied.cpp](https://huggingface.co/papers/2607.02501) | [2607.02501](https://arxiv.org/abs/2607.02501) | 跨异构机器人的便携具身推理运行时 | 50 |
| 17 | [PixWorld](https://huggingface.co/papers/2607.05373) | [2607.05373](https://arxiv.org/abs/2607.05373) | 在像素空间统一 3D 场景生成与重建 | 49 |
| 18 | [AlayaWorld](https://huggingface.co/papers/2607.06291) | [2607.06291](https://arxiv.org/abs/2607.06291) | 长程可玩的视频世界生成 | 49 |
| 19 | [EvoPolicyGym](https://huggingface.co/papers/2607.02440) | [2607.02440](https://arxiv.org/abs/2607.02440) | 评测交互环境中的策略自主演化 | 48 |
| 20 | [ReFreeKV](https://huggingface.co/papers/2502.16886) | [2502.16886](https://arxiv.org/abs/2502.16886) | 不用手设阈值的 KV 缓存压缩 | 48 |
| 21 | [TUA-Bench](https://huggingface.co/papers/2606.28480) | [2606.28480](https://arxiv.org/abs/2606.28480) | 通用终端使用 agent 基准 | 47 |
| 22 | [Morphing into Hybrid Attention](https://huggingface.co/papers/2606.30562) | [2606.30562](https://arxiv.org/abs/2606.30562) | 把 Transformer 改造成混合注意力模型的条件 | 46 |
| 23 | [SkillHone](https://huggingface.co/papers/2606.08671) | [2606.08671](https://arxiv.org/abs/2606.08671) | 基于持久决策历史让 agent 技能持续演化 | 43 |
| 24 | [ResearchStudio-Idea](https://huggingface.co/papers/2607.04439) | [2607.04439](https://arxiv.org/abs/2607.04439) | 依据 ML 会议结果做证据驱动的研究构思 | 43 |
| 25 | [DataComp-VLM](https://huggingface.co/papers/2606.28551) | [2606.28551](https://arxiv.org/abs/2606.28551) | 改进版 VLM 开放训练数据集 | 42 |

---

## 精读 1：把「世界下一刻的样子」当作统一的预测目标（Orca: The World is in Your Mind，智源 FlagScale，306▲）

**arXiv**: [2606.30534](https://arxiv.org/abs/2606.30534)

**一句话**：Orca 用「预测世界的下一个状态」这一个目标，在 125K 小时视频和 1.6 亿条事件标注上预训练，然后冻结主干、只训练小的读出头，就能输出文字、图像和机器人动作；4B 版本在视频理解上超过同尺寸 VLM。

**它要解决什么问题**：现在的模型各管一摊。语言模型预测下一个 token（回应指令），视频模型预测下一帧（生成画面），机器人模型预测下一个动作。Orca 的主张是：这三件事背后都是「世界从一个状态变到另一个状态」，应该用一个**状态转移模型**统一起来。

更关键的是一个方法论问题：世界模型学到的隐空间（模型内部对世界的压缩表示）到底有没有用？如果靠大量下游微调，就分不清是表示好还是微调好。

**怎么做的**：

1. **定义统一目标**。给定各种模态的世界信号 $\mathcal{X}=\{X^m\}_{m\in\mathcal{M}}$，学一个隐空间 $\mathcal{S}=f_\theta(\mathcal{X})$，建模状态在隐式动力学 $z_t$ 和显式条件 $c_t$ 下怎么变：

$$S_{t+\Delta}\sim p_\Theta(S_{t+\Delta}\mid S_t,z_t,c_t),\quad \Delta\in\mathbb{Z}_{\neq 0}$$

2. **两种学习方式互补**。「无意识学习」：从连续视频里学密集、自然的状态变化，不需要标注，靠预测下一帧的隐表示自监督。「有意识学习」：在语言描述的事件约束下学稀疏但有意义的状态变化，同时训练常识问答（VQA）。
3. **预训练数据**：125K 小时视频、1.6 亿条事件标注、1150 万条 VQA（当前版本只用了十分之一的视频）。
4. **冻结主干，只训读出头**：文字复用语言模型头；图像用 MLP 适配器加 LoRA 接冻结的 SD3.5；动作用一个基于 DiT 的动作专家。读出头很轻，下游表现好坏主要取决于隐空间本身。

![Orca 整体框架：编码器通过两种学习方式得到统一的世界隐空间，解码器读出为文本、图像、动作](2026-07-08-hf-daily-papers-jun30-jul8/orca-fig1-framework.png)
*这张图看什么：左边两条输入通路对应「无意识」和「有意识」两种学习，中间是共享的隐空间，右边三个小读出头分别出文字、图像、动作。*

**结果**：

先看规模扩展：0.8B 和 4B 两个尺寸下，总损失随视频数据增多持续下降，没有很快饱和。

![损失随模型规模和数据规模的变化](2026-07-08-hf-daily-papers-jun30-jul8/orca-fig5-scaling-loss.png)
*这张图看什么：两条曲线都还在往下走，说明继续加数据还有收益。*

再看隐空间更好是否意味着下游更好：作者在预训练过程中取多个 checkpoint，接上读出头测试。文字（4 个基准均值）、图像预测（PRICE-V0.1）、动作（5 个真实机器人分布外任务）三条曲线都随预训练数据量单调上升。

![下游读出性能随预训练数据规模的变化](2026-07-08-hf-daily-papers-jun30-jul8/orca-fig6-downstream-scaling.png)
*这张图看什么：三条读出曲线同步上升。主干是冻结的，所以提升来自隐空间本身。*

文本理解对比（MVBench / TemporalBench / 3DSRBench / SWITCH 四个基准的 pass@1 均值）：

| 模型 | 类型 | 参数 (B) | 平均分 |
|---|---|---|---|
| Emu3.5 | 世界模型 | 34 | 29.8 |
| Emu3 | 世界模型 | 8 | 30.4 |
| MiniCPM-V-4.6 | VLM | 2 | 37.9 |
| Qwen3.5 | VLM | 4 | 46.7 |
| **Orca** | 世界模型 | **4** | **51.8** |

Orca-4B 比同尺寸 Qwen3.5-4B 高 5.1 分，也远超参数量大 2–8 倍的 Emu3 / Emu3.5。作者特别指出一个意外：**动作读出的预训练没用任何带动作标签的数据**，动作表现仍有提升。纯视频学到的隐空间似乎能部分迁移到机器人动作，对缓解机器人数据稀缺可能有意义。

**要打折扣的地方**：

- 只用了十分之一的视频数据，规模化结论还不完整。
- 动作读出只在 5 个任务、200 条轨迹上验证，证据比较薄。
- 4B 模型不算大，对比基线也偏保守。
- 从「探针实验证明有效」到「能直接当机器人策略的训练底座」，还有很大的工程和数据差距。

**对我们有什么用**：最值得借鉴的是实验设计：**冻结主干、只训轻量读出头**，逼模型证明表示本身的质量，而不是靠大量微调掩盖缺陷。评估任何「通用表示」或多模态底座时都可以照用。

---

## 精读 2：RL 一直在优化错的那份策略（The Mirage of Optimizing Training Policies，天津大学 × 阿里，156▲）

**arXiv**: [2606.29526](https://arxiv.org/abs/2606.29526) · **项目页**: [anitaleungxx.github.io/MIPU](https://anitaleungxx.github.io/MIPU/)

**一句话**：MIPU 把 LLM 强化学习的目标从「让训练引擎里的策略变好」改成「保证推理引擎里的策略每一步都不变差」，用「先生成候选、再按推理侧差距决定接不接受」两步实现；在 FP8 量化推理下，基线后期崩溃，MIPU 一直稳定。

**它要解决什么问题**：现在的 LLM RL 流水线把两件事分开：推理引擎（vLLM、SGLang）负责生成训练数据，训练引擎（FSDP、Megatron）负责算梯度。即使参数同步了，两边的数值精度、解码实现、服务后端不同，对同一条输出给出的概率也不一样。这叫**训练-推理不一致**（training-inference mismatch）。记训练侧策略为 $\pi$，推理侧（真正生成数据、也是部署时用的）策略为 $\mu$。

已有的修补办法（矫正采样比率、过滤不稳定样本、学习率衰减等）都在训练侧让 $\pi$ 的优化更稳。论文的观点是：**$\pi$ 变好不代表 $\mu$ 变好**，大家一直在优化一个代理目标，而两者的关系从没被保证过。标题里的「mirage」（海市蜃楼）指的就是这个。

**怎么做的**：

论文提出新原则 **MIPI**（Monotonic Inference Policy Improvement，推理策略单调改进）：要保证的是 $J(\mu_{k+1})-J(\mu_k)\geq 0$。把这个差拆成两段，分两步保证：

1. **以采样器为参照生成候选**：训练引擎产生候选模型，在理论上保证前半段 $J(\pi_{k+1})-J(\mu_k)\geq 0$。
2. **按推理侧差距决定是否接受**：参数同步后，用推理侧的差距估计量评估候选，保证后半段 $J(\mu_{k+1})-J(\pi_{k+1})\geq 0$；不满足就拒绝，保留旧策略。

两步合起来覆盖 MIPI 分解的全部三项，整个框架叫 **MIPU**（Monotonic Inference Policy Update）。

![MIPU 框架总览](2026-07-08-hf-daily-papers-jun30-jul8/mipu-fig1-overview.png)
*这张图看什么：上半部分是标准做法，只要训练侧说好就同步；下半部分是 MIPU，候选要过推理侧这一关才被接受。*

**结果**：在 Qwen3-4B 和 Qwen3-1.7B 上训练，推理侧用 FP8 量化（量化会放大两边的差异，是工业界降本的常用做法），用 MATH-500、AIME24、AMC23、Minerva、OlympiadBench 五个数学基准的 pass@1 评估。

| 模型 | 方法 | 平均 pass@1 | 训练过程 |
|---|---|---|---|
| Qwen3-4B | 基线 / MIS / 学习率衰减 | 中途有峰值 | 后期崩溃或急剧退化 |
| Qwen3-4B | **MIPU** | **66.71%** | 稳定到训练结束 |
| Qwen3-1.7B | 基线及变体 | 中等 | 不稳定 |
| Qwen3-1.7B | **MIPU** | **53.97%** | 稳定到训练结束 |

有些基线在**中途**能达到有竞争力的分数，但训练更久就因为不一致误差累积而崩掉。所以 MIPU 的价值主要在**长时间训练的稳定性**，不在峰值分数。只看某一时刻的评测分会误导。

消融实验拆开看两步：只用第一步，候选质量变好，但每个同步后的候选都被接受，波动照样累积；只用第二步，能靠拒绝坏候选防止崩溃，但候选本身不变好，基线很少产出有用候选时，它只是一直保留旧策略。两步一起才完整。

![推理-训练 K3-KL 与推理差距分析](2026-07-08-hf-daily-papers-jun30-jul8/mipu-fig4-mismatch-analysis.png)
*这张图看什么：小模型 Qwen3-1.7B 的两侧差异更大、更不稳定，也就更需要推理侧这道关。*

**要打折扣的地方**：

- 只验证了 FP8 量化推理这一种高不一致场景。
- 只测了单轮数学推理。多轮工具调用、长程 agent RL 中误差会累积，表现可能完全不同。
- 只用了两个 Qwen3 小模型。
- 表里基线没有给出具体分数，只能看到「后期崩溃」的定性对比。

**对我们有什么用**：做 agent RL 时，推理引擎和训练引擎几乎必然不同。这篇提醒：训练日志里的指标变好，不等于部署的模型变好；更新是否接受，应该在推理侧再检查一次。

---

## 其余论文

### 世界模型与 3D

除 Orca 外，这期还有几篇世界模型论文，共同点是关心「能不能承载下游任务」，而不只是生成得好不好看。

- **AlayaWorld**（[2607.06291](https://arxiv.org/abs/2607.06291)）：长程可玩的视频世界生成，目标是低成本、可定制地生产游戏世界。
- **PixWorld**（[2607.05373](https://arxiv.org/abs/2607.05373)）：直接在像素空间统一 3D 场景生成与重建，绕开隐空间对齐的难题。
- **WorldDirector**（[2607.02517](https://arxiv.org/abs/2607.02517)）：给世界模拟器加持久的动态记忆，保持长程一致和可控。
- **GigaWorld-1**（[2607.02642](https://arxiv.org/abs/2607.02642)）：面向机器人策略评测构建世界模型的路线图。
- **Trimming the Long-Tail**（[2606.24256](https://arxiv.org/abs/2606.24256)）：反思视觉世界建模评测里的长尾问题。
- **场景是物体，不是基元**（[2606.29513](https://arxiv.org/abs/2606.29513)）：没有相机位姿时，按物体实例对 3D 场景做 tokenization。

### LLM RL 与后训练：回头检查训练目标

| 论文 | 指出的问题 |
|---|---|
| Agentic Abstention ([2606.28733](https://arxiv.org/abs/2606.28733)) | agent 的训练目标里缺少「该停手」的显式信号；更强的模型有时更晚放弃 |
| DOPD ([2606.30626](https://arxiv.org/abs/2606.30626)) | on-policy 蒸馏中的「特权错觉」：老师多看到的信息被误当成学生可学会的能力 |
| Evolution Fine-Tuning ([2606.29082](https://arxiv.org/abs/2606.29082)) | 在 371 个优化任务上系统研究怎样微调能让模型学会「发现」 |
| AsyncOPD ([2606.24143](https://arxiv.org/abs/2606.24143)) | on-policy 蒸馏能容忍多大的异步延迟（数据过期程度） |
| UI-MOPD ([2607.04425](https://arxiv.org/abs/2607.04425)) | 跨平台 GUI agent 持续学习时，用多平台 on-policy 蒸馏 |

### agent 系统与长程能力

- **Agents-A1**（[2606.30616](https://arxiv.org/abs/2606.30616)）：35B MoE agent，靠扩展任务步数而不是参数量，达到万亿参数级的表现。
- **Dockerless**（[2606.28436](https://arxiv.org/abs/2606.28436)）：不需要 Docker 或执行环境就能判断 coding agent 的补丁对不对，AUC 比最强开源验证器高 14.3 点。
- **AgenticSTS**（[2607.02255](https://arxiv.org/abs/2607.02255)）：内存有上限时长程 agent 的测试床，讨论每一步决策该看多少上下文。
- **TUA-Bench**（[2606.28480](https://arxiv.org/abs/2606.28480)）：通用终端使用 agent 基准，覆盖 coding 之外的广义电脑操作。
- **SkillHone**（[2606.08671](https://arxiv.org/abs/2606.08671)）：基于持久决策历史让 agent 技能持续演化的 harness。
- **EvoPolicyGym**（[2607.02440](https://arxiv.org/abs/2607.02440)）：评测交互环境中的策略自主演化，避免和「最终分数」混为一谈。
- **Managing Procedural Memory in LLM Agents**（[2606.23127](https://arxiv.org/abs/2606.23127)）：系统研究 agent 程序性记忆的控制、适配与评测。
- **MemSyco-Bench**（[2607.01071](https://arxiv.org/abs/2607.01071)）：评测 agent 记忆里的「迎合」（sycophancy）问题。
- **AgenticDataBench**（[2607.01647](https://arxiv.org/abs/2607.01647)）：面向数据处理 agent 的综合基准。

### 编程范式、优化器与架构

- **Program-as-Weights**（[2607.02512](https://arxiv.org/abs/2607.02512)，116▲）：日志告警、JSON 修复这类「说不清规则」的函数，既不写成规则代码，也不每次调 LLM，而是编程成可训练的权重。
- **OmniOpt**（[2607.04033](https://arxiv.org/abs/2607.04033)）：对 100 多个现代优化器做统一分类、几何分析和基准测试。
- **Morphing into Hybrid Attention Models**（[2606.30562](https://arxiv.org/abs/2606.30562)）：研究把 Transformer 部分层换成线性注意力时，什么条件下迁移有效。
- **One-Step Gradient Delay**（[2606.30634](https://arxiv.org/abs/2606.30634)）：大规模异步流水线并行预训练中，一步梯度延迟不是障碍。
- **Multi-Block Diffusion Language Models**（[2606.29215](https://arxiv.org/abs/2606.29215)）：扩散语言模型的分块建模改进。
- **Seed2.0 Model Card**（[2607.00248](https://arxiv.org/abs/2607.00248)）：字节 Seed2.0 模型技术报告。

### 视频生成与推理加速

- **LiveEdit**（[2606.26740](https://arxiv.org/abs/2606.26740)）：实时流式扩散视频编辑，同时满足背景稳定和低延迟。
- **BlockPilot**（[2606.31315](https://arxiv.org/abs/2606.31315)）：扩散式推测解码里按每个实例自适应选择草稿策略。
- **ReFreeKV**（[2502.16886](https://arxiv.org/abs/2502.16886)）：KV 缓存压缩不再需要人工设定压缩比。
- **DataEvolver**（[2606.31537](https://arxiv.org/abs/2606.31537)）：多 agent 自演化地构建数据，用于含大量文字的图像生成。

### 具身智能

- **VLA 常识评测**（[2606.19297](https://arxiv.org/abs/2606.19297)）：系统测量视觉-语言-动作模型微调后对常识和世界知识的保留程度。
- **Embodied.cpp**（[2607.02501](https://arxiv.org/abs/2607.02501)）：在异构机器人上运行具身 AI 的便携推理运行时，摆脱各模型专用的 Python 栈。
- **ASPIRE**（[2607.00272](https://arxiv.org/abs/2607.00272)）：机器人的 agent 式技能发现。

### 评测、数据与科研自动化

- **Beyond IID**（[2606.30410](https://arxiv.org/abs/2606.30410)）：表格基础模型在真正非独立同分布场景下泛化得怎样。
- **PerceptionRubrics**（[2606.28322](https://arxiv.org/abs/2606.28322)）：把多模态评测校准到人类感知标准。
- **DataComp-VLM**（[2606.28551](https://arxiv.org/abs/2606.28551)）：改进版的 VLM 开放数据集。
- **ResearchStudio-Reel**（[2607.04438](https://arxiv.org/abs/2607.04438)）：自动把论文转成海报、讲解视频、博客，避免每次都从论文重新抽信息。
- **ResearchStudio-Idea**（[2607.04439](https://arxiv.org/abs/2607.04439)）：基于 ML 会议结果做证据驱动的研究构思。

---

## 本期观察

**世界模型开始要证明自己「有用」。** Orca 用三路读出证明隐空间的价值，GigaWorld-1 瞄准机器人策略评测，AlayaWorld 做长程可玩的游戏世界，PixWorld 和 WorldDirector 分别解决 3D 统一和长程一致。关注点从「生成质量够不够」转到「能不能承载下游任务」。不过还没有一篇给出决定性的规模化证据。

**LLM RL 在重新审视「我们到底在优化什么」。** MIPU 指出训练策略和推理策略的错位，DOPD 指出 on-policy 蒸馏里的特权错觉，Agentic Abstention 指出「停手」这个决策一直不在训练目标里。三篇都不是加一个新损失或采样技巧，而是回头检查训练目标是否对齐真实部署。

**agent 评测在细化「什么时候不该行动」。** Agentic Abstention 测何时停手，AgenticSTS 测内存有限时该看多少上下文，TUA-Bench 测终端操作的边界，EvoPolicyGym 把策略演化和最终分数分开评。比起「agent 能做什么」，这些更关心 agent 的决策边界。

**on-policy 蒸馏成了一个子领域。** 继 DanceOPD、OPID 之后，这期又有 DOPD（双路径）、UI-MOPD（跨平台）、AsyncOPD（异步容忍度），开始系统研究它的失效方式：特权错觉、数据过期、跨平台迁移。

### 值得继续追的问题

1. 世界模型要多大的数据和模型规模，才能真正替代专用模型？Orca 只用了十分之一视频，动作只验证了 200 条轨迹。
2. MIPI 原则能否推广到多轮工具调用、长程 rollout 的 agent RL？
3. 「该停手」能否建模成可训练的奖励项？Agentic Abstention 目前把交互轨迹蒸馏成停止规则，本质仍是事后处理。
4. DOPD、UI-MOPD、AsyncOPD、DanceOPD、OPID 遇到的几种失效方式，有没有统一的理论框架，还是各自的经验修补？

---

## 参考文献

| arXiv | 标题 |
|---|---|
| [2502.16886](https://huggingface.co/papers/2502.16886) | ReFreeKV |
| [2606.08671](https://huggingface.co/papers/2606.08671) | SkillHone |
| [2606.19297](https://huggingface.co/papers/2606.19297) | VLA 常识评测（VLA 模型微调后还记得常识吗？） |
| [2606.23127](https://huggingface.co/papers/2606.23127) | Managing Procedural Memory in LLM Agents |
| [2606.24143](https://huggingface.co/papers/2606.24143) | AsyncOPD |
| [2606.24256](https://huggingface.co/papers/2606.24256) | Trimming the Long-Tail |
| [2606.26740](https://huggingface.co/papers/2606.26740) | LiveEdit |
| [2606.28322](https://huggingface.co/papers/2606.28322) | PerceptionRubrics |
| [2606.28436](https://huggingface.co/papers/2606.28436) | Dockerless |
| [2606.28480](https://huggingface.co/papers/2606.28480) | TUA-Bench |
| [2606.28551](https://huggingface.co/papers/2606.28551) | DataComp-VLM |
| [2606.28733](https://huggingface.co/papers/2606.28733) | Agentic Abstention |
| [2606.29082](https://huggingface.co/papers/2606.29082) | Evolution Fine-Tuning |
| [2606.29215](https://huggingface.co/papers/2606.29215) | Multi-Block Diffusion Language Models |
| [2606.29513](https://huggingface.co/papers/2606.29513) | 场景是物体，不是基元：无位姿视角的实例结构化 3D tokenization |
| [2606.29526](https://huggingface.co/papers/2606.29526) | The Mirage of Optimizing Training Policies (MIPU) |
| [2606.30410](https://huggingface.co/papers/2606.30410) | Beyond IID |
| [2606.30534](https://huggingface.co/papers/2606.30534) | Orca: The World is in Your Mind |
| [2606.30562](https://huggingface.co/papers/2606.30562) | Morphing into Hybrid Attention Models |
| [2606.30616](https://huggingface.co/papers/2606.30616) | Agents-A1 |
| [2606.30626](https://huggingface.co/papers/2606.30626) | DOPD |
| [2606.30634](https://huggingface.co/papers/2606.30634) | One-Step Gradient Delay |
| [2606.31315](https://huggingface.co/papers/2606.31315) | BlockPilot |
| [2606.31537](https://huggingface.co/papers/2606.31537) | DataEvolver |
| [2607.00248](https://huggingface.co/papers/2607.00248) | Seed2.0 Model Card |
| [2607.00272](https://huggingface.co/papers/2607.00272) | ASPIRE |
| [2607.01071](https://huggingface.co/papers/2607.01071) | MemSyco-Bench |
| [2607.01647](https://huggingface.co/papers/2607.01647) | AgenticDataBench |
| [2607.02255](https://huggingface.co/papers/2607.02255) | AgenticSTS |
| [2607.02440](https://huggingface.co/papers/2607.02440) | EvoPolicyGym |
| [2607.02501](https://huggingface.co/papers/2607.02501) | Embodied.cpp |
| [2607.02512](https://huggingface.co/papers/2607.02512) | Program-as-Weights |
| [2607.02517](https://huggingface.co/papers/2607.02517) | WorldDirector |
| [2607.02642](https://huggingface.co/papers/2607.02642) | GigaWorld-1 |
| [2607.04033](https://huggingface.co/papers/2607.04033) | OmniOpt |
| [2607.04425](https://huggingface.co/papers/2607.04425) | UI-MOPD |
| [2607.04438](https://huggingface.co/papers/2607.04438) | ResearchStudio-Reel |
| [2607.04439](https://huggingface.co/papers/2607.04439) | ResearchStudio-Idea |
| [2607.05373](https://huggingface.co/papers/2607.05373) | PixWorld |
| [2607.06291](https://huggingface.co/papers/2607.06291) | AlayaWorld |

<details><summary>运行记录（抓取与核验）</summary>

#### 窗口与去重

- 覆盖 06/30 至 07/08 共 9 天。
- 新增论文 225 篇（去重后）：06/30(48) / 07/01(38) / 07/02(33) / 07/03(27) / 07/04(0) / 07/05(0) / 07/06(13) / 07/07(40) / 07/08(26)。
- 07/04、07/05（周六周日）HF API 返回空数组，与此前观察到的周末投稿低谷一致。
- 与上一份 digest [`2026-06-29-hf-daily-papers-jun26-29.md`](/research-notes/2026-06-29-hf-daily-papers-jun26-29.md)（覆盖 06/26–06/29，36 篇）按 arXiv ID 去重，无重叠。
- 本期精选 25 篇按 HF 社区 upvotes 排名；另列「其他值得关注」15 篇（Top 25 之外，按 upvotes 排序，原文未给票数），共 40 篇。

#### 数据获取记录

- HF API: `https://huggingface.co/api/daily_papers?date=YYYY-MM-DD&limit=100&sort=publishedAt`，逐日调用 06/30–07/08。
- Deep dive 全文来源: `https://huggingface.co/papers/{ID}.md`（均 200 成功）。
- 图片来源: `https://arxiv.org/html/{ID}v1/x{N}.png`（Orca 3 张 + MIPU 2 张，共 5 张，均下载成功）。

#### 核验

- 本期没有 `~/fetch-cache/hfNN/` 快照，未跑 `hf_digest_verify.py`；改写后用 preserve_check 确认链接、图片、arXiv id 无丢失。
- 参考文献表的标题是原文中的英文短名（原文未列完整英文题目），未做逐条标题比对。

</details>
