# HF 每日论文 · 7 月 28–29 日：Kimi K3 技术报告公开，2.78T 参数、四分之三注意力层是线性的

- **Date:** 2026-07-29
- **Tags:** HF-Daily-Papers, Kimi-K3, MoE, 线性注意力, Agent, 具身智能, 奖励建模, digest
- **覆盖范围:** 2026-07-28 ~ 07-29，另含 07-27 晚到的几篇，合计 61 篇新论文。前 25 篇按点赞数（▲）介绍，当晚补进的 12 篇单列。

## 今天看什么

- **Kimi K3 技术报告以 301▲ 断层第一。** [Kimi K3](https://hf.co/papers/2607.24653) 公开了全部架构数字：93 层、总参数 2.78T、每 token 激活 104.2B，93 层注意力里 69 层是线性的 KDA、24 层是 MLA，训练上下文 100 万 token，并且完全不用 RoPE 位置编码。**最值得读。**
- **报告里一段实验方法值得单独记。** 比较两种学习率调度时，作者给每种各自搜索最优超参，结果 cosine decay 一致优于 WSD；他们指出以往「WSD 不输 cosine」的结论可能是共用超参造成的不公平比较。
- **机器人 RL 和 LLM agent RL 碰到了同一个问题。** [进度奖励建模综述](https://hf.co/papers/2607.21655)（▲112）指出：只看「最后成没成功」的奖励，分不清机器人是在推进、原地不动还是在倒退，所以研究转向执行过程中的分步进度奖励。
- **agent harness 开始出现论文级工作。** [JarvisHub](https://hf.co/papers/2607.23588)（▲113）做画布原生的创意 agent harness，[StateAct](https://hf.co/papers/2607.22798)（▲55）主张电脑操作 agent 先读程序状态再看截图。

## 论文总览（前 25，按 ▲）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Kimi K3: Open Frontier Intelligence](https://hf.co/papers/2607.24653) | Kimi K3 技术报告，补齐全部架构与训练细节 | 301 |
| 2 | [JarvisHub](https://hf.co/papers/2607.23588) | 画布原生多模态创意 agent 的开放 harness | 113 |
| 3 | [机器人进度奖励建模综述](https://hf.co/papers/2607.21655) | 给机器人「进度奖励」研究搭一个统一框架 | 112 |
| 4 | [From Proprietary to Open-Source](https://hf.co/papers/2607.24280) | 用多 agent 协议蒸馏缩小开源与闭源搜索 agent 的差距 | 73 |
| 5 | [HiFi-UMI](https://hf.co/papers/2607.25895) | 只用高保真 UMI 数据学出可部署的操作策略 | 70 |
| 6 | [Rethinking CFG in On-Policy Diffusion Distillation](https://hf.co/papers/2607.24731) | 重新审视 on-policy 扩散蒸馏里的 CFG | 68 |
| 7 | [A New Role for Relevance](https://hf.co/papers/2607.24223) | 相关性在 agentic 搜索中用来引导与语料的交互 | 68 |
| 8 | [StateAct](https://hf.co/papers/2607.22798) | 长程电脑操作 agent 应先看程序状态而非像素 | 55 |
| 9 | [ReDesign](https://hf.co/papers/2607.25565) | 用 agent 分解从图片恢复可编辑的设计结构 | 35 |
| 10 | [Data Pyramid for Embodied Manipulation](https://hf.co/papers/2607.24744) | 具身操作数据的金字塔结构 | 32 |
| 11 | [Sol-Attn](https://hf.co/papers/2607.24027) | 即时稀疏化注意力，加速视频生成推理 | 29 |
| 12 | [OmniVAE](https://hf.co/papers/2607.23855) | 跨模态对齐的音视频 VAE | 23 |
| 13 | [多轮长程规划的「物理学」](https://hf.co/papers/2607.24720) | 从预训练到后训练的单 / 多教师 on-policy agent 蒸馏 | 22 |
| 14 | [Oxygen-TryOn](https://hf.co/papers/2607.21694) | 面向时尚、支持任意单品的虚拟试穿基座 | 22 |
| 15 | [Keep It InMind](https://hf.co/papers/2607.24368) | 测 agent 记忆能否建立隐含关联的基准 | 20 |
| 16 | [Interactive Training 2](https://hf.co/papers/2607.18314) | 实时模型训练的可审计控制平面 | 18 |
| 17 | [Mage-VL](https://hf.co/papers/2607.24904) | 高效、基于 codec 的流式多模态基座 | 14 |
| 18 | [O-VAD](https://hf.co/papers/2607.18142) | 面向工业的物体中心视频异常检测 | 9 |
| 19 | [dRAE](https://hf.co/papers/2607.22148) | 用超球面编码的表征自编码器 | 9 |
| 20 | [历史文档修复 RAG](https://hf.co/papers/2607.21936) | 借助外部知识修复历史文档 | 9 |
| 21 | [ClinFusion](https://hf.co/papers/2607.24743) | 以视觉为中心的多模态医疗 LLM 系统 | 7 |
| 22 | [Chamaileon](https://hf.co/papers/2607.23518) | 跨上下文的蛋白 binder 设计 | 7 |
| 23 | [Wonder: Video World Model Done Better](https://hf.co/papers/2607.26037) | 视频世界模型 | 7 |
| 24 | [ID-V2V](https://hf.co/papers/2607.22830) | 保持人物身份的视频重风格化 | 6 |
| 25 | [Reasoning Denoiser](https://hf.co/papers/2607.22098) | 给推理轨迹去噪，用于幻觉检测 | 6 |

## 精读 1：Kimi K3 技术报告——终于拿到全部架构数字（▲301）

[arXiv:2607.24653](https://arxiv.org/abs/2607.24653)

**一句话**：Kimi K3 用「线性注意力 + 跨层注意力残差 + 极稀疏 MoE」三方面同时扩展，做成 2.78T 总参、104.2B 激活、100 万 token 上下文的开放权重模型，作者称 scaling 效率比 K2 高约 2.5 倍。

**它要解决什么问题**：K3 的权重 07-27 就放出了，但层数、激活参数、注意力配比等关键数字一直没有公开。这份 47 页的报告 07-28 上线，把这些都补齐了。更大的问题是：怎样在把总参数推到近 3T、上下文推到 100 万的同时，让训练和推理成本可控。

**怎么做的**：报告把设计讲成沿三个方向扩展信息流。

1. **序列方向：混合注意力。** 每个 block 是 3 层 KDA（Kimi Delta Attention，计算量随长度线性增长的注意力）加 1 层 Gated MLA（门控的多头潜注意力，保留全局交互），全模型 69 : 24。
2. **深度方向：注意力残差（AttnRes）。** 普通残差是把每层输出逐层累加。AttnRes 让每层用一个学到的「伪查询」$w$，对 embedding 和所有之前 block 的输出算注意力权重 $\alpha$，相当于每层可以有选择地取用任意前面一层的表示。
3. **宽度方向：Stable LatentMoE。** 896 个路由专家，每个 token 激活 16 个，配合归一化、SiTU-GLU 激活函数和 Quantile Balancing（按分位数做负载均衡），在这么稀疏的设置下稳住训练。

另外用 Per-Head Muon 优化器，并有 MoonViT-V2 原生视觉塔（图像和视频经轻量投影进入同一个嵌入空间）。位置编码上，K3 全部层都不用 RoPE（NoPE everywhere）。以往惯例是局部或滑窗层用 RoPE、全局层不用；有模型试过全部不用，但这是第一个前沿级别的模型这么做。

![Kimi K3 架构总览（技术报告 Fig 2）](2026-07-29-hf-daily-papers-jul28-29/kimi-k3-arch.png)
*这张图看什么：中间是一个 block 的结构，三层 KDA 加一层 Gated MLA，每个注意力层后接一个 Stable LatentMoE；旁边的 AttnRes 用伪查询 $w$ 给 embedding 和前面各 block 的输出打分 $\alpha$，决定从哪一层取信息；右下是 MoonViT-V2 视觉通路。*

**结果**：K2 到 K3 的主要变化（技术报告 Table 1）。

| 项目 | Kimi K2 | Kimi K3 |
|---|---|---|
| 层数 | 61 | 93 |
| 总参数 / 激活参数 | 1.04T / 32.6B | 2.78T / 104.2B |
| 路由专家 / 每 token 激活 | 384 / 8 | 896 / 16 |
| 训练上下文 | 128K | 1M（8 倍） |
| 注意力层构成 | 61 层 MLA | 69 层 KDA + 24 层 MLA |

总参数涨了约 1.7 倍，激活参数涨了约 2.2 倍，专家数翻了一倍多，上下文是原来的 8 倍。四分之三的注意力层换成了线性的 KDA，这是长上下文成本能控住的关键。KDA 从 Kimi Linear（48B）一路用到 2.8T 的主力模型，跨了近两个数量级，是线性注意力目前最强的规模化证据。完整对比表见文末运行记录。

训练方面还有几点：

- **scaling 效率比 K2 提升约 2.5 倍**（报告 Fig 7 的拟合曲线），为此重新调了 batch size、学习率、TPP（每个参数对应的训练 token 数）和模型形状。
- **cosine 与 WSD 的公平比较**：两种学习率调度各自的最优峰值学习率和 batch size 差别很大，共用一套超参比较会偏向其中一方。作者分别独立搜索最优超参后，cosine decay 的最终 loss 一致更低。
- **从 SFT 阶段起做量化感知训练（QAT）**：权重 MXFP4，激活 MXFP8。
- **后训练**：在通用、agent、编程三个领域，按多个推理强度档位分别做 RL，每个领域每个档位训一个专家模型，追求组合泛化和长程稳定执行。环境包括可验证搜索、专业知识工作、软件工程与 kernel 优化、带视觉的工具调用、持续助手工作流、Web 开发和自主执行。
- **基础设施**：KDA 的算法与系统协同设计、专家并行的完美负载均衡、百万 token 级 agentic RL（rollout 和沙箱状态可以持续保存）。

**要打折扣的地方**：

- 报告是第一方自述，基准表没有在这里逐条核验；「前沿级别」需要 Artificial Analysis 等第三方评测确认。
- AttnRes 让每层对所有前面的 block 算注意力，推理时的显存和延迟代价报告没有展开。据 Raschka 的分析，它约多花 4% 训练成本和 2% 推理成本。
- cosine 优于 WSD 的结论只来自这一组实验，是否普适未知。

**对我们有什么用**：两点。第一，做长上下文推理部署时，「大部分层线性注意力、少数层全局注意力」已经被 2.8T 规模验证，可以作为选型依据。第二，cosine 与 WSD 那段是很好的实验方法提醒：比较两个方案时，各自的最优超参可能不同，共用超参得出的「A 优于 B」可能不成立。

## 精读 2：机器人进度奖励建模综述（Progress Reward Modeling for Robotic Learning，▲112）

[arXiv:2607.21655](https://arxiv.org/abs/2607.21655)（cs.RO + cs.CL，2026-07-22，11 位作者）· [项目页](https://github.com/sterzhang/Awesome-Progress-Models)

**一句话**：这篇综述给机器人「进度奖励」研究提出一个三层框架（接口、构造方法、数据与评测），让原本各说各话的工作可以放在一起比较。

**它要解决什么问题**：机器人在动态环境、巨大的动作空间里学习，如果只有「最后成功没有」这一个信号，就没法区分当前动作是在推进任务、原地不动，还是在撤销之前的进展。所以近期研究转向执行过程中的分步进度奖励（dense progress reward）。但现有工作在观测、目标描述、输出信号、监督来源、评测协议五个方面各行其是，很难互相比较，也说不清各自的结果到底验证了什么。

**怎么做的**：作者用三层由外到内地组织文献。

| 层 | 内容 | 回答什么 |
|---|---|---|
| 接口 | 把进度模型当黑箱：吃什么输入、吐什么形式的进度信号 | 进度模型是什么 |
| 构造方法 | 进度信号从哪来、怎么变成可用的奖励 | 怎么造 |
| 数据与评测 | 进度监督怎么获取、某个评测真正测了什么 | 质量如何验证 |

![进度奖励的四种构造范式（论文 Fig 3）](2026-07-29-hf-daily-papers-jul28-29/progress-survey-methods.png)
*这张图看什么：中间这一层「构造方法」被分成四类：直接用冻结的视觉语言模型给观测和目标打分；从时间先后或成对偏好里学奖励模型；把进度估计做成指令微调任务，让模型直接回答「任务完成了百分之几」；让模型生成可执行的奖励函数代码。*

**结果**：这是综述，没有实验数字。它的产出是这套坐标系，以及两个关切：不同设置之间怎样可比，以及某个评测到底确立了什么（有效性）。作者在文末总结了现有方法的主要局限和未来方向。

**要打折扣的地方**：

- 原笔记只精读了摘要页，PDF 没有逐节读，三层下的具体子类目和评测建议细节需看全文或项目页。
- 四类构造范式来自论文 Fig 3 的标注，各类的优劣比较本笔记没有展开。

**对我们有什么用**：LLM agent 的 RL 里有同样的问题：只看整条轨迹的最终奖励太粗，分不清哪一步在推进、哪一步在倒退。同一个月里机器人和 LLM agent 两个社区独立给出了几乎相同的诊断，说明信用分配可能是所有长程学习系统的共同瓶颈。这套「接口 / 构造 / 验证」的三层划分可以直接拿来整理 agent 侧的奖励设计。

## 其余论文

### Agent harness 与长程执行

- **JarvisHub**（▲113）：画布原生（canvas-native）的多模态创意 agent 开放 harness，把「创意工作」标准化成 agent 环境。
- **StateAct**（▲55）：主张长程电脑操作 agent 先读程序状态再看像素，和纯视觉 GUI agent 路线相反。
- **多轮长程规划的「物理学」**（▲22）：从预训练到后训练，用单教师或多教师 on-policy 方式蒸馏 agent 能力。
- **Keep It InMind**（▲20）：测 agent 记忆的隐式关联盲区。记忆不只要存得下，还要能把相关但没明说的信息联系起来。

### Agentic 搜索与蒸馏

- **From Proprietary to Open-Source**（▲73）：用多 agent 协议蒸馏，缩小开源模型与闭源模型在 agentic 搜索上的分布差距。
- **A New Role for Relevance**（▲68）：「相关性」在 agentic 搜索里不只用来排序，还用来引导 agent 怎样和语料库交互。

和 #13 一起看，「把闭源 agent 的行为蒸馏进开源模型」已经是一个明确方向，针对的是 agent 行为分布的差距，而不是一般的知识蒸馏。

### 具身智能

- **HiFi-UMI**（▲70）：只用高保真 UMI（Universal Manipulation Interface，一种手持采集操作数据的设备）数据就学出可部署的策略，降低真机数据门槛。
- **Data Pyramid for Embodied Manipulation**（▲32）：具身操作数据的金字塔结构。

### 生成与效率

- **Rethinking CFG in On-Policy Diffusion Distillation**（▲68）：重新审视 CFG（classifier-free guidance，用有无条件两次预测的差来加强条件）在 on-policy 扩散蒸馏中的作用。
- **Sol-Attn**（▲29）：生成时即时把注意力稀疏化，加速视频生成。
- **OmniVAE**（▲23）音视频联合 VAE；**Mage-VL**（▲14）基于 codec 的流式多模态；**dRAE**（▲9）超球面编码的表征自编码器。
- **Wonder**（▲7）：视频世界模型。
- **ReDesign**（▲35）：用 agent 分解，把一张设计图还原成可编辑的结构。

### 应用与 AI4Science

ClinFusion（医疗多模态）、Chamaileon（蛋白 binder 设计）、Oxygen-TryOn（虚拟试穿）、历史文档修复 RAG、O-VAD（工业视频异常检测）、Interactive Training 2（可审计的训练控制平面）、Reasoning Denoiser（给推理轨迹去噪来检测幻觉）、ID-V2V（保身份的视频重风格化）。

### 当晚补进的 12 篇

都是增量工作，最高 13▲。

| 论文 | 一句话 | ▲ |
|---|---|---|
| [Pass the Baton](https://hf.co/papers/2607.26057) | 「接力」式轨迹 on-policy 蒸馏，和 #4 / #13 同方向 | 13 |
| [PerceptionBench](https://hf.co/papers/2607.24957) | 把多模态大模型的视觉感知拆到「原子」粒度评测 | 6 |
| [Shieldstral](https://hf.co/papers/2607.25857) | 安全模型，原笔记只有标题，名字暗示与 Mistral 相关 | 5 |
| [视频模型的视觉提示工程](https://hf.co/papers/2607.25537) | 把提示工程延伸到视频生成 | 4 |
| [Novel Claim or Déjà Vu?](https://hf.co/papers/2607.23514) | 质疑「动态评测就等于无污染」这个假设本身 | 4 |
| [OmniDelta](https://hf.co/papers/2607.25669) | 按技能分配 token 压缩预算 | 3 |
| [面向小规模语言模型 agent 的鲁棒 RL](https://hf.co/papers/2607.25091) | 小模型 agent 的 RL 稳定性 | 3 |
| [并行解码蒸馏](https://hf.co/papers/2607.26004) | 加速图像 / 视频生成 | 2 |
| [MODUS](https://hf.co/papers/2607.25948) | 纯解码器的任意模态到任意模态建模 | 2 |
| [把 CVE 映射到 MITRE ATT&CK](https://hf.co/papers/2607.25572) | 安全运营用的实用分类器 | 2 |
| [Temporal-Distance JEPA](https://hf.co/papers/2607.25337) | 计划感知的 JEPA 表征学习 | 0 |
| [VisualPatchWorld](https://hf.co/papers/2607.25236) | 用代码作为世界模型的潜结构表征 | 0 |

## 本期观察

**评测与比较的有效性在被重新审视。** 「Novel Claim or Déjà Vu?」质疑动态评测能否保证无污染；Kimi K3 报告指出共用超参比较两种学习率调度并不公平。两者都在提醒：很多「A 优于 B」的结论，比较方式本身就可能有问题。

**残差连接正在被重新设计。** K3 的 AttnRes（每层用伪查询从任意前序层取信息）、DeepSeek-V4 的 mHC（加宽残差路径）、Motif-3 的 Modified mHC，都把深度方向的信息流当成新的架构创新点，而不只是加一条捷径。

**线性注意力成了可复用组件。** KDA 从 Kimi Linear 用到 2.8T 的 K3，同期 Upstage 的 Solar Open 2 也采用了它。

## 值得继续追的问题

- K3 的「前沿级别」何时有第三方同口径评测？与 Fable 5、GPT 5.6 Sol 相比如何？
- AttnRes 的推理显存和延迟代价具体多大？
- 「各自独立搜超参才公平」的要求，会不会推翻其他已发表的学习率调度对比结论？
- 进度奖励综述的三层框架能否反过来用于整理 LLM agent 的奖励设计？
- StateAct 的「先状态后像素」和纯视觉 GUI agent，在真实桌面环境哪个更稳？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2607.24653](https://hf.co/papers/2607.24653) | Kimi K3: Open Frontier Intelligence |
| [2607.21655](https://hf.co/papers/2607.21655) | Progress Reward Modeling for Robotic Learning (Survey) |
| [2607.23588](https://hf.co/papers/2607.23588) | JarvisHub |
| [2607.24280](https://hf.co/papers/2607.24280) | From Proprietary to Open-Source |
| [2607.25895](https://hf.co/papers/2607.25895) | HiFi-UMI |
| [2607.24731](https://hf.co/papers/2607.24731) | Rethinking CFG in On-Policy Diffusion Distillation |
| [2607.24223](https://hf.co/papers/2607.24223) | A New Role for Relevance |
| [2607.22798](https://hf.co/papers/2607.22798) | StateAct |
| [2607.25565](https://hf.co/papers/2607.25565) | ReDesign |
| [2607.24744](https://hf.co/papers/2607.24744) | Data Pyramid for Embodied Manipulation |
| [2607.24027](https://hf.co/papers/2607.24027) | Sol-Attn |
| [2607.23855](https://hf.co/papers/2607.23855) | OmniVAE |
| [2607.24720](https://hf.co/papers/2607.24720) | The Physics of Multi-Turn Long-Horizon Planning |
| [2607.21694](https://hf.co/papers/2607.21694) | Oxygen-TryOn |
| [2607.24368](https://hf.co/papers/2607.24368) | Keep It InMind |
| [2607.18314](https://hf.co/papers/2607.18314) | Interactive Training 2 |
| [2607.24904](https://hf.co/papers/2607.24904) | Mage-VL |
| [2607.18142](https://hf.co/papers/2607.18142) | O-VAD |
| [2607.22148](https://hf.co/papers/2607.22148) | dRAE |
| [2607.21936](https://hf.co/papers/2607.21936) | 历史文档修复 RAG |
| [2607.24743](https://hf.co/papers/2607.24743) | ClinFusion |
| [2607.23518](https://hf.co/papers/2607.23518) | Chamaileon |
| [2607.26037](https://hf.co/papers/2607.26037) | Wonder: Video World Model Done Better |
| [2607.22830](https://hf.co/papers/2607.22830) | ID-V2V |
| [2607.22098](https://hf.co/papers/2607.22098) | Reasoning Denoiser |
| [2607.26057](https://hf.co/papers/2607.26057) | Pass the Baton |
| [2607.24957](https://hf.co/papers/2607.24957) | PerceptionBench |
| [2607.25857](https://hf.co/papers/2607.25857) | Shieldstral |
| [2607.25537](https://hf.co/papers/2607.25537) | Visual prompt engineering for video models |
| [2607.23514](https://hf.co/papers/2607.23514) | Novel Claim or Déjà Vu? |
| [2607.25669](https://hf.co/papers/2607.25669) | OmniDelta |
| [2607.25091](https://hf.co/papers/2607.25091) | Robust RL for Small-Scale LM Agents |
| [2607.26004](https://hf.co/papers/2607.26004) | Parallel Decoding Distillation |
| [2607.25948](https://hf.co/papers/2607.25948) | MODUS |
| [2607.25572](https://hf.co/papers/2607.25572) | Mapping CVEs to MITRE ATT&CK |
| [2607.25337](https://hf.co/papers/2607.25337) | Temporal-Distance JEPA |
| [2607.25236](https://hf.co/papers/2607.25236) | VisualPatchWorld |

以上均为 HF Daily Papers 真实链接。Kimi K3 架构表与训练细节引自技术报告 PDF 全文（47 页），配图从 PDF 渲染；进度奖励综述的内容引自 arXiv 摘要页，配图取自其 arXiv HTML。K3 基准为第一方自报，待第三方复现。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- HF `daily_papers` API 逐日抓取：07-28 31 篇、07-29 15 篇；07-27 桶再次增长（14→17），3 篇迟到条目一并纳入。
- 去重：对照上一份 digest（[[2026-07-27-hf-daily-papers-jul25-27]]）的 14 个 arXiv ID 剔除，共 49 篇新增，按 upvotes 降序取 Top 25。
- 当日二次抓取（07-29 晚）：07-29 桶从 15 增至 18 篇，连同其它迟到条目共 12 篇新增，单列补录，不改动 Top 25 排序。全期合计 61 篇。
- 原总览表「日期」列：07-27 为 #16、#18、#24；07-29 为 #5、#7、#9、#15、#17、#23；其余为 07-28。

#### Kimi K3 完整 K2→K3 对比（技术报告 Table 1）

| 维度 | Kimi K2 | Kimi K3 | 变化 |
|---|---|---|---|
| 层数 | 61 | 93 | +52% |
| 总参数 | 1.04T | 2.78T | +167% |
| 激活参数 | 32.6B | 104.2B | +220% |
| Hidden 维度 | 7,168 | 7,168 | 不变 |
| Latent MoE 维度 | — | 3584（0.5×） | 新增 |
| 每专家 MoE hidden | 2,048 | 3,072 | +50% |
| 路由专家数 | 384 | 896 | +133% |
| 每 token 激活专家 | 8 | 16 | +100% |
| 共享专家 | 1 | 2 | +100% |
| 注意力头 | 64 | 96 | +50% |
| 词表 | 160K | 160K | 不变 |
| 训练上下文 | 128K | 1M | 8× |
| 注意力机制 | MLA | Hybrid KDA–MLA | — |
| 激活函数 | SwiGLU | SiTU-GLU | — |
| 注意力层构成 | 61 MLA | 69 KDA + 24 MLA | — |
| MTP 层 | 1 | 1 | 不变 |
| ViT（MoonViT-V2） | — | 401M / 27 层 / patch 14 / 12 heads | 新增 |

#### 原文中的交叉引用

- Kimi K3 的「未披露清单」（层数 / tokenizer / 激活参数）此前在 [[2026-07-17-inkling-glm52-kimik3]] 与 [[2026-07-21-raschka-llm-architecture-comparison]] 里反复标注，本份报告补齐。此前只知 16/896 专家。
- 「全面弃用 RoPE」一点初读时漏掉，由 Raschka 的架构笔记补上（见 [[tech-blogs/2026-W31d]]），架构表未单列此项。Raschka 交叉验证：LatentMoE 与 Nemotron 3 Ultra 的 LatentMoE 一致；AttnRes 是唯一非效率导向的改动，代价约 +4% 训练 / +2% 推理，收益为验证 loss 改善、下游略好；与 DeepSeek V4 的 mHC 区别在于 mHC 加宽残差路径，AttnRes 跨层连接并用注意力分数加权。残差重构这条线见 [[2026-07-21-raschka-llm-architecture-comparison]]。
- KDA 第三方采用（Solar Open 2）见 [[2026-07-27-blog-raschka-open-weight-roundup]]。
- 进度奖励综述与 [[2026-07-17-agentic-rl-credit-and-unified-multimodal]] 里 TRACE / TRIAGE / SAO 攻的是同一问题（轨迹级奖励太粗）；TRIAGE 的「倒退（regression）」标签与本篇的「undoing earlier progress」几乎是同一概念。
- JarvisHub 呼应同周 tech-blogs 里 GitHub 那篇「The harness is all you need (mostly)」；原笔记称上周 harness 还只在 GitHub / NVIDIA 博客讨论，本周已有论文。StateAct 与 SeerGuard（用世界模型预测动作后果）思路互补。Sol-Attn 与 GLM 的 DSA / IndexShare 同族。Wonder 承接上周 ABot-World-0。
- Agentic 蒸馏赛道与同周 Amodei 立场文里点名的「工业规模蒸馏」形成技术-政策对照。
- 「Novel Claim or Déjà Vu?」与同周 Reddit 上 NeurIPS「AI 生成 rebuttal 和论文」的讨论、K3 的 cosine vs WSD 提醒，原笔记合称三条独立线索指向评测有效性被重审。Temporal-Distance JEPA 呼应同周 LeCun 世界模型讨论。

#### 配图与核验

- 2026-12-15 改写时为精读 2 补图：arXiv HTML `2607.21655v1/methods.png`（877×364，128 KB）。
- 本期无 `~/fetch-cache/` 快照，未跑 `hf_digest_verify.py`。

</details>
