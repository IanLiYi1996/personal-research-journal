# HF 每日论文 · 5 月 8 日–15 日：1000 层的 DiT 第一次训稳了

- **Date:** 2026-05-15
- **Tags:** #hf-daily-papers #weekly-digest #depth-scaling #unified-multimodal #lora-infra #memory #olympiad-rl #flow-matching

> 本份覆盖 2026-05-08 至 05-15 进入 Hugging Face Daily Papers 的论文，从中挑出 22 篇按主题整理，精读 2 篇，另外 2 篇（MinT、SU-01）写得比其余论文更细。

## 今天看什么

- **DiT 堆到几百层会「无声崩溃」，现在有了解法。** [MV-Split](https://huggingface.co/papers/2605.06169)（182▲）找到了崩溃的原因：所有 token 的表示越来越像，梯度集中在「平均值」那一路。把残差拆成「均值」和「去均值」两路分别处理后，1000 层的 DiT 第一次训出了能用的文生图模型。**最值得读。**
- **不要视觉编码器、也不要 VAE 的统一多模态模型。** [SenseNova-U1](https://huggingface.co/papers/2605.12500)（160▲）直接在像素和文字 token 上同时做理解和生成，声称理解能力追平只做理解的 VLM。
- **几百万个 LoRA 怎么管？** [MinT](https://huggingface.co/papers/2605.13779)（149▲）让底座模型常驻，只搬动 LoRA 适配器，4B 模型每步训练快 18 倍，并在 1T+ 参数模型上验证过。
- **30B 的 MoE 模型拿到数学和物理奥赛金牌水平。** [SU-01](https://huggingface.co/papers/2605.13301)（88▲）只用一套「课程式 SFT → 两阶段 RL → 测试时自验证」的配方。
- **检索不一定要向量库。** [DCI](https://huggingface.co/papers/2605.05242)（103▲）让 agent 直接用 grep/shell 翻原始语料，在多个检索基准上超过向量检索基线。

## 论文总览（精选 22 篇）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [MV-Split](https://huggingface.co/papers/2605.06169)（2605.06169） | 找到深层 DiT 无声崩溃的原因，拆分残差后 1000 层可训 | 182 |
| 2 | [SenseNova-U1](https://huggingface.co/papers/2605.12500)（2605.12500） | 不用视觉编码器和 VAE 的统一理解+生成模型 | 160 |
| 3 | [MinT](https://huggingface.co/papers/2605.13779)（2605.13779） | 以 LoRA 适配器为单位的训练/服务基础设施 | 149 |
| 4 | [MemPrivacy](https://huggingface.co/papers/2605.09530)（2605.09530） | 端侧把隐私片段换成占位符再交给云端，效用损失 <1.6% | 137 |
| 5 | [MulTaBench](https://huggingface.co/papers/2605.10616)（2605.10616） | 40 个「图/文 + 表格」数据集，冻结 embedding 不够用 | 122 |
| 6 | [Skill1](https://huggingface.co/papers/2605.06130)（2605.06130） | 用一个任务结果信号同时训练技能的选择、使用和提炼 | 105 |
| 7 | [DCI](https://huggingface.co/papers/2605.05242)（2605.05242） | agent 直接 grep 原始语料，不建向量索引 | 103 |
| 8 | [Qwen-Image-2.0](https://huggingface.co/papers/2605.10730)（2605.10730） | 文生图基础模型，支持 1K token 长指令和多语言排版 | 103 |
| 9 | [δ-mem](https://huggingface.co/papers/2605.12357)（2605.12357） | 用 8×8 的小状态矩阵给冻结模型加在线记忆 | 103 |
| 10 | [Flow-OPD](https://huggingface.co/papers/2605.08063)（2605.08063） | Flow Matching 文生图模型的两阶段在线蒸馏 | 92 |
| 11 | [SU-01](https://huggingface.co/papers/2605.13301)（2605.13301） | 30B-A3B 模型达到 IMO / IPhO 金牌水平 | 88 |
| 12 | [AnyFlow](https://huggingface.co/papers/2605.13724)（2605.13724） | 视频扩散蒸馏后，推理步数可任意选 | 81 |
| 13 | [Long-Context VLM](https://huggingface.co/papers/2605.13831)（2605.13831） | 7B VLM 从 32K 扩到 128K 以上 | 76 |
| 14 | [Cola DLM](https://huggingface.co/papers/2605.06548)（2605.06548） | 在潜空间做扩散的语言模型 | 73 |
| 15 | [RubricEM](https://huggingface.co/papers/2605.10899)（2605.10899） | 用评分细则（rubric）训练深度研究 agent | 70 |
| 16 | [CollabVR](https://huggingface.co/papers/2605.08735)（2605.08735） | VLM 与视频生成模型协作做视频推理 | 67 |
| 17 | [MiA-Signature](https://huggingface.co/papers/2605.06416)（2605.06416） | 用压缩「签名」近似全局激活，省长上下文算力 | 54 |
| 18 | [Qwen-Image-VAE-2.0](https://huggingface.co/papers/2605.13565)（2605.13565） | 高压缩比、仍适合扩散的 VAE | 44 |
| 19 | [SDAR](https://huggingface.co/papers/2605.15155)（2605.15155） | 把在线自蒸馏推广到多轮 agent | 44 |
| 20 | [ROPD](https://huggingface.co/papers/2605.07396)（2605.07396） | 用 rubric 打分代替 logit 做蒸馏 | 37 |
| 21 | [SANA-WM](https://huggingface.co/papers/2605.15178)（2605.15178） | 2.6B 世界模型，生成分钟级 720p 视频 | 37 |
| 22 | [World Action Models 综述](https://huggingface.co/papers/2605.12090)（2605.12090） | 把 VLA 和世界模型统一成「世界-动作模型」 | 56 |

## 精读 1：1000 层的 DiT 为什么会崩、怎么修（Mean Mode Screaming / MV-Split，2605.06169，182▲）

**一句话**：作者发现深层 DiT（Diffusion Transformer，扩散模型里用的 Transformer）崩溃是因为所有 token 的表示趋同、梯度全压在「均值」方向；把残差拆成均值和去均值两路分别处理（MV-Split），1000 层 DiT 第一次稳定训完。

**它要解决什么问题**：把 DiT 堆到几百层，训练会「稳定上千步，然后几个更新之内突然崩掉，loss 回到初始值」。奇怪的是**没有 NaN，也没有梯度爆炸**，常规监控看不出问题。作者把这种失败命名为 Mean Mode Screaming（MMS，「均值模式尖叫」），并在 400 层的基线上完整复现了它。

![图 1：1000 层 MV-Split DiT 的文生图样张](2026-05-15-hf-daily-papers-may8-15/mvsplit-fig1.png)
*这张图看什么：这是 1000 层模型实际生成的图，说明它不只是 loss 不崩，而是真能出图（来源：arXiv 2605.06169 Fig. 1）。*

**怎么做的**：

1. **先找原因。** 随着层数加深，各个 token 的表示越来越像（作者称为 mean-dominated collapse）。反向梯度可以精确拆成两部分：所有 token 一致的「均值」部分，和各 token 不同的「去均值」部分。token 越像，均值部分沿序列长度叠加得越大，最终把写入残差的那一层打爆。
2. **再看为什么学不回来。** 一旦 value 也趋同，注意力打分（Q/K）的梯度会被 Softmax 的数学性质吃掉，Q/K 不再学习。两件事叠在一起，模型被锁死在「所有位置输出均值」的平凡解上。
3. **修法：MV-Split Residuals。** 把残差路径对称地拆成两路：去均值那一路保留独立的增益，负责学有用的空间变化信号；均值那一路换成一个「漏式」的主干均值，压住叠加放大。
4. **和已有方法的区别。** LayerScale / ReZero 是把整条残差等比例缩小。它们也能防崩，但会连带拖慢有用信号的学习。

![图 2：MMS 的触发过程](2026-05-15-hf-daily-papers-may8-15/mvsplit-fig3.png)
*这张图看什么：先是反向梯度在均值方向集中爆发，接着 Q/K 梯度塌下去、残差分支被打开，这就是崩溃的先后顺序（来源：arXiv 2605.06169 Fig. 3）。*

**结果**：

| 设置 | 结果 |
|---|---|
| 400 层，不做处理 | 训练中途崩溃 |
| 400 层，LayerScale | 不崩，但收敛慢 |
| 400 层，MV-Split | 跑完整个训练计划，效果好于 LayerScale |
| 1000 层，MV-Split | 训出可用的文生图模型，权重开源（`StableKirito/mvsplit-dit-1000l`） |

这说明深度方向之前确实被一个「看不见」的问题卡住，而且修法只动残差、不动注意力和 FFN，接入现有 DiT 训练流程成本很低。作者还写了一个 Triton 融合算子，把 RoPE、QK-Norm、SwiGLU、MV-Split、RMSNorm 合成一个 kernel。

![图 3：400 层与 1000 层的训练曲线对比](2026-05-15-hf-daily-papers-may8-15/mvsplit-fig2.png)
*这张图看什么：LayerScale 的曲线收敛慢且没有恢复到正常水平；MV-Split 的曲线贴着基线崩溃前的走势，并一直保持稳定（来源：arXiv 2605.06169 Fig. 2）。*

**要打折扣的地方**：

- 1000 层模型「能训」和「比同算力的浅宽模型更好」是两回事，原笔记里没有这一项对比。
- 结论主要在 DiT 文生图上验证，是否适用于语言模型的深层 Transformer 还要看。

**对我们有什么用**：训练深层模型时，「没有 NaN、没有梯度爆炸」不代表健康。可以把「token 表示的相似度」和「梯度的均值分量」加进训练监控。

## 精读 2：去掉视觉编码器和 VAE 的统一多模态模型（SenseNova-U1 / NEO-unify，2605.12500，160▲）

**一句话**：SenseNova-U1 不用 CLIP/SigLIP 这类预训练视觉编码器，也不用 VAE，直接在原始像素和文字 token 上联合训练理解与生成，声称在理解上追平专门的 VLM、同时能生成图像。

**它要解决什么问题**：今天的多模态模型大多「看图」用一套表示（视觉编码器，VE），「画图」用另一套表示（VAE 的潜空间）。作者认为理解和生成之所以总是分家，不是工程上的偶然，而是这两套表示空间本身决定的。

![图 4：SenseNova-U1-8B-MoT 生成的信息图与人像](2026-05-15-hf-daily-papers-may8-15/sensenova-fig1.png)
*这张图看什么：同一个模型既能做复杂的信息图排版，也能生成人像，这是「不靠 VAE 也能画」的直观证据（来源：arXiv 2605.12500 Fig. 1）。*

**怎么做的**（NEO-unify 架构）：

1. **输入直接是像素和 token**，不经过预训练视觉编码器，也不经过 VAE。
2. **一个统一的损失**：文字部分用自回归的交叉熵，图像部分在像素空间做 flow matching（一种从噪声逐步变成图像的生成训练方法），两者一起训。
3. **MoT（Mixture-of-Transformers，按模态分流的专家结构）**：让不同模态的目标少互相干扰，也给扩大规模留出通路。

模型有两个版本：U1-8B-MoT（从 8B 稠密模型起步）和 U1-A3B-MoT（从 30B-A3B 的 MoE 模型起步，即总参数 30B、每次激活约 3B）。

![图 5：图像编辑与图文交错生成示例](2026-05-15-hf-daily-papers-may8-15/sensenova-fig2.png)
*这张图看什么：除了文生图，模型还能按指令改图、在一段回答里交替输出文字和图片（来源：arXiv 2605.12500 Fig. 2）。*

**结果**：评测覆盖文本理解、视觉感知、知识推理、agent 决策、空间智能、文生图、信息图、图文交错生成。作者声称在保持 32 倍视觉压缩比的前提下，理解能力追平或超过只做理解的 VLM 最好成绩。原笔记没有记录具体分数，这里不列表。

**和同期工作的关系**：同一周 [Qwen-Image-2.0](https://huggingface.co/papers/2605.10730)（2605.10730）仍然是「Qwen3-VL 负责理解指令 + MM-DiT 负责画」的双塔路线，强在长文本渲染和多语言排版；[Qwen-Image-VAE-2.0](https://huggingface.co/papers/2605.13565)（2605.13565）则是把 VAE 做到更高压缩比。SenseNova-U1 是直接否定「VE + VAE」这条路，两条路线目前并行。

**要打折扣的地方**：

- 「追平 SOTA」是作者自评，原笔记没有记下逐项分数。
- 作者提到模型在 VLA（视觉-语言-动作模型）和世界模型场景「有潜力」，但这是展望，不是实验结论。
- 目前只有图像和图文交错，视频还没有同样的无 VAE 方案。

**对我们有什么用**：做多模态产品选型时，「理解和生成用一个模型」开始有了不靠拼接的方案，值得留意后续的开源权重与独立评测。

## 另外两篇值得细看

### MinT：把 LoRA 训练和服务做成一套托管基础设施（2605.13779，149▲）

**一句话**：MinT（MindLab Toolkit）让昂贵的底座模型常驻不动，整个训练、评测、上线、回滚流程只搬动 LoRA 适配器，从而能同时管理大量策略版本。

**问题**：越来越多的场景是「一个底座模型，上面跑很多 LoRA 策略」（多租户、多任务、多版本、随时回滚）。传统做法把每个策略合并成完整权重，存储、迁移、调度、灰度发布的成本都很高。

**做法**：底座模型常驻；流水线只搬 LoRA 适配器（秩为 1 时不到底座大小的 1%）；生成样本、更新、导出、评测、服务、回滚都藏在一套服务接口后面。

| 方向 | 含义 | 关键数字 |
|---|---|---|
| 往大做 | 把 LoRA 强化学习推到前沿规模 | 覆盖稠密、MoE、MLA、DSA 结构，在 1T 以上参数验证 |
| 往小搬 | 只搬适配器，不搬底座 | 4B 稠密模型每步时间降为 1/18.3；30B MoE 降为 1/2.85 |
| 往外扩 | 多个策略并发训练 + 张量并行 | 多策略并发 GRPO 墙钟时间提升 1.77 倍 / 1.45 倍，峰值显存不增加 |

和 OpenRLHF、verl 这类「把一个 RL 任务训起来」的框架不同，MinT 管的是大量 LoRA 策略的整个生命周期。代码：[`github.com/MindLab-Research/mindlab-toolkit`](https://github.com/MindLab-Research/mindlab-toolkit)

### SU-01：一套配方拿下数学和物理奥赛金牌水平（2605.13301，88▲）

**一句话**：SU-01 用一个 30B-A3B 模型，靠「按难度排序的 SFT → 两阶段 RL → 测试时自验证」这一套统一配方，在 IMO 2025、USAMO 2026、IPhO 2024–2025 上达到金牌水平。

**做法**：

1. **反向困惑度课程 SFT**：338K 条 8K token 以内的长推理轨迹（数学、科学、代码、指令）。按「反向困惑度」排序，先学最不像模型当前分布的样本，再回到熟悉的样本巩固，避免 SFT 把已经后训练过的模型推坏。
2. **两阶段 RL**：先用可验证奖励（答案对或错，即 RLVR）放大 SFT 带来的「写证明、检查、修复」行为；再换成生成式奖励模型给完整证明打分，并加入自我修正和经验回放，保留少见的成功轨迹。
3. **测试时扩展**：推理时让模型自己验证、自己修复，最后推到金牌水平。

**结果**：上述奥赛达到金牌水平；超过 100K token 的训练轨迹仍然稳定；在数学和物理之外的科学领域也有迁移。以往的奥赛系统多是「几何专家 + 代数专家 + 符号搜索」的组合，SU-01 是同一套配方、同一个模型覆盖两门奥赛。同期的 [TMAS](https://huggingface.co/papers/2605.10344)（2605.10344）走另一条路：把测试时算力花在多 agent 协作和分级记忆上。

## 其余论文

### 技能与评分细则驱动的 RL

- **[Skill1](https://huggingface.co/papers/2605.06130)**（2605.06130）：维护技能库要三种能力：选技能、用技能、提炼新技能。以前分开训或用不同奖励，彼此冲突。Skill1 只用一个任务结果信号训练同一个策略：信号的慢变趋势归功于「选择」，快变波动归功于「提炼」。在 ALFWorld、WebShop 上超过技能类和 RL 基线。
- **[SkillOS](https://huggingface.co/papers/2605.06614)**（2605.06614）：把「长期维护技能」单独做成一层策略，能跨不同执行器泛化。和 Skill1 的区别是 SkillOS 把管理策略拆出来，Skill1 是在一个策略里同时训三种能力。
- **[RubricEM](https://huggingface.co/papers/2605.10899)**（2605.10899）：训练深度研究 agent 时，把评分细则同时当作执行计划、裁判反馈和 agent 记忆，并分阶段拆解任务、加入反思。
- **[ROPD](https://huggingface.co/papers/2605.07396)**（2605.07396）：蒸馏时用结构化的 rubric 打分代替 logit 对齐，样本效率明显更高。
- **[SDAR](https://huggingface.co/papers/2605.15155)**（2605.15155）：把在线自蒸馏（OPSD，学生在自己生成的内容上向自己的「教师版本」学）推广到多轮 agent。难点是教师的否定有时来自检索失败而不是动作本身错。SDAR 用一个 sigmoid 门只强化正向信号、给负向信号降权。

### 记忆、长上下文与检索

- **[δ-mem](https://huggingface.co/papers/2605.12357)**（2605.12357）：只用一个 8×8 的在线状态矩阵，按 delta 规则更新，给冻结的模型输出一个低秩的注意力修正。平均分是冻结模型的 1.10 倍、最强非 δ-mem 基线的 1.15 倍；MemoryAgentBench 上 1.31 倍，LoCoMo 上 1.20 倍。不需要全量微调、换模型或加长上下文。
- **[MemPrivacy](https://huggingface.co/papers/2605.09530)**（2605.09530）：端云协同的 agent 里，端侧识别隐私片段，换成「带类型的占位符」后再发给云端，结果回到本地再还原。配套基准有 200 个用户、5.2 万条隐私实例，隐私分 4 级可配置。效用损失不到 1.6%，隐私识别超过 GPT-5.2 和 Gemini-3.1-Pro。
- **[MemEye](https://huggingface.co/papers/2605.15128)**（2605.15128）：以视觉为中心的多模态 agent 记忆评测，按视觉证据的粒度和检索复杂度分级，覆盖 8 类生活场景。
- **[DCI](https://huggingface.co/papers/2605.05242)**（2605.05242）：认为向量检索是 agent 的瓶颈，因为它难以表达词面约束、多个稀疏线索同时满足、局部上下文核对。DCI 让 agent 直接用 grep/shell 查原始语料，不建索引、不用 embedding，在 BRIGHT、BEIR、BrowseComp-Plus 和多跳问答上多项超过稀疏、稠密和重排基线。这和 Claude Code、Codex、Cursor 的搜索方式（grep + 读文件）是同一个思路。
- **[Long-Context VLM](https://huggingface.co/papers/2605.13831)**（2605.13831）：7B VLM 从 32K 扩到 128K 以上。发现长文档问答时直接看图比先 OCR 成文字更有效；继续预训练时数据配比是关键；能泛化到超过 128K。
- **[MiA-Signature](https://huggingface.co/papers/2605.06416)**（2605.06416）：把全局激活模式压缩成「签名」来近似，长上下文下既保性能又省算力。

### 生成与世界模型

- **[Flow-OPD](https://huggingface.co/papers/2605.08063)**（2605.08063）：Flow Matching 文生图的两阶段对齐：先在线蒸馏（结合教师采样和学生自身输出），再加「流形锚」正则，防止学生跑出合理图像的范围。质量和对齐指标都提升。
- **[AnyFlow](https://huggingface.co/papers/2605.13724)**（2605.13724）：普通的一致性蒸馏改变了生成轨迹，导致测试时多走几步反而变差。AnyFlow 把蒸馏目标从「任一时刻直接跳到终点」换成「任意两个时刻之间的跳转」，并用反向模拟把整段生成拆成多段捷径，步数可以任意选。代码：[`github.com/NVlabs/AnyFlow`](https://github.com/NVlabs/AnyFlow)
- **[SANA-WM](https://huggingface.co/papers/2605.15178)**（2605.15178）：2.6B 参数、混合线性注意力的 DiT 世界模型，能生成分钟级 720p 视频，支持双相机精确控制，算力需求明显更低。
- **[World Action Models 综述](https://huggingface.co/papers/2605.12090)**（2605.12090）：把 VLA 和世界模型统一表述为 WAM，即同时建模「未来状态」和「动作」的联合分布。
- **[CollabVR](https://huggingface.co/papers/2605.08735)**（2605.08735）：长视频问答里，VLM 负责推理，视频生成模型负责「想象如果……会怎样」，两者互相挑错。
- **[Cola DLM](https://huggingface.co/papers/2605.06548)**（2605.06548）：分层的扩散语言模型（文本 VAE + 块因果的潜空间 DiT + 条件解码），用统一的马尔可夫路径视角把自回归和扩散放在同一个框架里比较。

### 其他

- **[MulTaBench](https://huggingface.co/papers/2605.10616)**（2605.10616）：40 个「图像 + 表格」或「文本 + 表格」数据集。结论是用冻结的预训练 embedding 不够，必须针对任务调，才能用上不同模态的互补信号。
- **[Do Enterprise Systems Need Learned World Models?](https://huggingface.co/papers/2605.12178)**（2605.12178）：答案是不需要。企业系统由配置驱动、配置可以随时读到，直接读配置的探索型 agent 比学出来的世界模型更好，因为系统行为随配置变化，学到的模型很快过时。
- **[EVA-Bench](https://huggingface.co/papers/2605.13841)**（2605.13841）：端到端语音 agent 评测，覆盖语音识别、推理、语音合成和工具调用全链路。
- **[MACE-Dance](https://huggingface.co/papers/2512.18181)**（2512.18181，去年提交）：音乐驱动的舞蹈视频生成，动作专家和外观专家级联。

## 本期观察

**深度和架构同时在松动。** MV-Split 让 1000 层 DiT 可训，意味着视觉生成模型的下一次容量提升可能来自「更深」而不只是「更多数据」；SenseNova-U1 则在动多模态模型的基本形态。两件事同一周出现，做视觉基础模型的团队可能需要重新评估技术栈。

**RL 的奖励信号不再只有「答案对不对」。** Skill1、RubricEM、ROPD、SDAR 分别用技能、评分细则、自蒸馏来提供信号，目标任务也从数学、代码扩展到深度研究和多轮工具调用。这让原本没有标准答案的长任务开始能被系统地训练。

**记忆变成一组问题，而不只是一个向量库。** δ-mem 讲机制（小状态注入），MemPrivacy 讲隐私，MemEye 讲评测，DCI 和 MiA-Signature 讲接口。配合 MinT 这种以适配器为单位的基础设施，「训练出很多小策略、分别部署和回滚」的工程路径正在成形。

## 值得追的问题

1. 1000 层能训之后，DiT 再往深走会被什么卡住（长序列注意力的读写、梯度方差）？
2. NEO-unify 这条无 VAE 路线能不能训出视频？
3. 评分细则和技能库能否和自动出题结合，形成自动课程 RL 的闭环？
4. 语料大到 10TB 以上时，grep + shell 的检索方式还成立吗？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2605.06169](https://arxiv.org/abs/2605.06169) | Mean Mode Screaming: Mean–Variance Split Residuals for 1000-Layer Diffusion Transformers |
| [2605.12500](https://arxiv.org/abs/2605.12500) | SenseNova-U1: Unifying Multimodal Understanding and Generation with NEO-unify Architecture |
| [2605.13779](https://arxiv.org/abs/2605.13779) | MinT: Managed Infrastructure for Training and Serving Millions of LLMs |
| [2605.09530](https://arxiv.org/abs/2605.09530) | MemPrivacy: Privacy-Preserving Personalized Memory Management for Edge-Cloud Agents |
| [2605.10616](https://arxiv.org/abs/2605.10616) | MulTaBench: Benchmarking Multimodal Tabular Learning with Text and Image |
| [2605.06130](https://arxiv.org/abs/2605.06130) | Skill1: Unified Evolution of Skill-Augmented Agents via Reinforcement Learning |
| [2605.05242](https://arxiv.org/abs/2605.05242) | Direct Corpus Interaction (DCI): Beyond Semantic Similarity for Agentic Search |
| [2605.10730](https://arxiv.org/abs/2605.10730) | Qwen-Image-2.0 Technical Report |
| [2605.12357](https://arxiv.org/abs/2605.12357) | δ-mem: Efficient Online Memory for Large Language Models |
| [2605.08063](https://arxiv.org/abs/2605.08063) | Flow-OPD: On-Policy Distillation for Flow Matching Models |
| [2605.13301](https://arxiv.org/abs/2605.13301) | SU-01: Achieving Gold-Medal-Level Olympiad Reasoning via Simple and Unified Scaling |
| [2605.13724](https://arxiv.org/abs/2605.13724) | AnyFlow: Any-Step Video Diffusion Model with On-Policy Flow Map Distillation |
| [2605.13831](https://arxiv.org/abs/2605.13831) | Training Long-Context Vision-Language Models Effectively |
| [2605.06548](https://arxiv.org/abs/2605.06548) | Cola DLM: Continuous Latent Diffusion Language Model |
| [2605.10899](https://arxiv.org/abs/2605.10899) | RubricEM: Meta-RL with Rubric-guided Policy Decomposition |
| [2605.13565](https://arxiv.org/abs/2605.13565) | Qwen-Image-VAE-2.0 Technical Report |
| [2605.15155](https://arxiv.org/abs/2605.15155) | SDAR: Self-Distilled Agentic Reinforcement Learning |
| [2605.07396](https://arxiv.org/abs/2605.07396) | ROPD: Rubric-based On-policy Distillation |
| [2605.15178](https://arxiv.org/abs/2605.15178) | SANA-WM: Efficient Minute-Scale World Modeling |
| [2605.12090](https://arxiv.org/abs/2605.12090) | World Action Models: The Next Frontier in Embodied AI |
| [2605.06416](https://arxiv.org/abs/2605.06416) | MiA-Signature: Approximating Global Activation for Long-Context Understanding |
| [2605.10344](https://arxiv.org/abs/2605.10344) | TMAS: Scaling Test-Time Compute via Multi-Agent Synergy |
| [2605.12178](https://arxiv.org/abs/2605.12178) | Do Enterprise Systems Need Learned World Models? |
| [2605.15128](https://arxiv.org/abs/2605.15128) | MemEye: Visual-Centric Evaluation Framework for Multimodal Agent Memory |

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取范围

- 覆盖 2026-05-08 至 05-15 共 8 天的 HF Daily Papers feed；5-09、5-10 周末未返回新条目，实际有效日期 6 天。
- 按 `submittedOnDailyAt` 去重后入选 275 篇，从中精选 22 篇、按 6 个主题归类；原版对 MV-Split、SenseNova-U1、MinT、SU-01 四篇做了深度解读。
- 与上一期 `2026-05-07-hf-daily-papers-apr25-may7.md` 衔接，已剔除重复论文 22 篇。
- 数据源：HF Daily Papers feed `https://huggingface.co/api/daily_papers?date=YYYY-MM-DD`。
- 本份没有保存抓取快照，无法跑 `hf_digest_verify.py`；改写后用保留性检查确认链接、图片、arXiv id 未丢失。

#### 改写说明（2026-12-15）

- 按 WRITING_GUIDE 改写：结论先行、总览表改为 `| # | 论文 | 一句话 | ▲ |`（▲ 数值沿用原表 Upvotes 列），精读收为 2 篇，MinT 与 SU-01 改为「另外两篇值得细看」。
- 论文链接按原文 arXiv id 指向 HF 论文页；参考文献表加了 arXiv 链接。
- 原「趋势分析」里的五条压缩为三段「本期观察」，「Open Questions」保留四条。原文中关于 MinT 是「第一个」工业级 LoRA 编排方案、SU-01 意味着 AlphaProof 路线转向等推断性说法已删去。

</details>
