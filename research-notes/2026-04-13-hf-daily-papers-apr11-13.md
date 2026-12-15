# HF 每日论文 · 4 月 11–13 日：720p 实时「可玩」世界模型，和 LG 的首个开源多模态模型

- **Date:** 2026-04-13
- **Tags:** #daily-papers #huggingface #world-model #VLM #image-refinement #3D-detection #visual-generation #manufacturing-AI

> 4 月 11、12 日是周末，榜单没有新论文，本期只有 4 月 13 日（周一）的 8 篇。

## 今天看什么

- **交互式世界模型第一次做到 720p、每秒 40 帧。** [Matrix-Game 3.0](https://huggingface.co/papers/2604.08995) 用 5B 参数模型，根据玩家按键实时生成游戏画面，能稳定生成几分钟，回到去过的地方还能「记得」原来的样子。**最值得读。**
- **LG 发布第一个开源权重的视觉语言模型。** [EXAONE 4.5](https://huggingface.co/papers/2604.08644) 33B 参数，在数学看图题、图表理解上超过 GPT-5 mini 和参数大得多的 Qwen3-VL-235B，韩语和文档理解是强项。
- **制造业场景下，多模态大模型差的不是「看」，而是「懂行」。** [FORGE](https://huggingface.co/papers/2604.07413) 测了 18 个模型，发现瓶颈在领域知识；用它的标注数据微调一个 3B 小模型，相对精度最多提升 90.8%。
- **只改图里一小块、其余像素一个不动。** [RefineAnything](https://huggingface.co/papers/2604.06870) 把要修的区域裁出来放大到模型的满分辨率再修，修完贴回去。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Matrix-Game 3.0](https://huggingface.co/papers/2604.08995) | 按键驱动的实时世界模型，720p@40FPS，带长距离记忆 | 4 |
| 2 | [FORGE](https://huggingface.co/papers/2604.07413) | 制造业多模态评测：18 个模型的短板是领域知识 | 4 |
| 3 | [RefineAnything](https://huggingface.co/papers/2604.06870) | 只精修用户圈出的区域，背景严格不变 | 3 |
| 4 | [WildDet3D](https://huggingface.co/papers/2604.08626) | 百万图像、1.35 万类别的开放世界 3D 检测 | 2 |
| 5 | [EXAONE 4.5](https://huggingface.co/papers/2604.08644) | LG 首个开源权重 VLM，33B，256K 上下文 | 1 |
| 6 | [CT-1](https://huggingface.co/papers/2604.09201) | 把空间推理迁移到「可控镜头运动」的视频生成 | 0 |
| 7 | [ELT](https://huggingface.co/papers/2604.09168) | 循环复用同一组 Transformer 层，参数少 4 倍 | 0 |
| 8 | [VisionFoundry](https://huggingface.co/papers/2604.09531) | 只给任务名就自动合成训练图，补 VLM 的视觉短板 | 0 |

机构：Matrix-Game 3.0 多机构（Wanli Ouyang 等）；FORGE 多机构（Dacheng Tao 等）；RefineAnything 浙大；WildDet3D Allen AI / UW；EXAONE 4.5 LG AI Research；CT-1 复旦；ELT DeepMind；VisionFoundry Princeton（Zhuang Liu 组）。

---

## 精读 1：Matrix-Game 3.0，实时、长时、高清的交互式世界模型（Matrix-Game 3.0，多机构，4▲）

**一句话**：Matrix-Game 3.0 从数据、模型、推理三处同时改，用 5B 模型实现了 720p、每秒 40 帧、分钟级稳定的按键驱动视频生成。

**它要解决什么问题**：「交互式世界模型」就是根据你的操作（前进、转身）一帧帧生成接下来的画面，像一个由模型画出来的游戏。现有方法要么能记住走过的场景、但又慢又糊，要么够快够清楚、但走远了再回来场景就变了。两者很难兼得。

**怎么做的**：

1. **三路数据**。UE5 引擎合成数据（画面、相机位姿、按键、文字描述逐帧同步）；自动录制 GTA V、赛博朋克 2077、荒野大镖客 2 等商业游戏（TB 级）；再加真实世界视频（DL3DV-10K、RealEstate10K 等）。
2. **训练时故意喂「有错的历史」**。自回归生成的老问题：训练时历史帧是真画面，推理时历史帧是自己画的、有瑕疵，误差就越积越大。作者在训练时把模型自己的生成误差 $\delta = \hat{x}_i - x_i$ 按比例加回历史帧（$\tilde{x}_i = x_i + \gamma\delta$），让模型学会从有误差的历史中纠偏。思路类似 Scheduled Sampling，但放在扩散模型里重做。
3. **按镜头视角找记忆**。生成新画面时，按「当前视角和哪些历史帧的视野重叠最多」挑出要参考的旧帧，并用 Relative Plücker 坐标编码两个视角的相对关系。
4. **推理加速**。用 DMD（分布匹配蒸馏，把多步扩散压成几步）、INT8 量化、VAE 解码器剪掉一半（换来 2.6 倍加速），部署时 8 张 GPU 跑主模型、1 张跑解码器并行流水。

![图 1：Matrix-Game 3.0 架构概览](2026-04-13-hf-daily-papers-apr11-13/fig1-matrix-game-overview.png)
*这张图看什么：整体分三块——数据引擎产出带动作标注的视频，模型部分做带记忆的自回归生成，右侧是为实时推理做的蒸馏和加速。*

![图 2：按镜头视角检索记忆](2026-04-13-hf-daily-papers-apr11-13/fig2-matrix-game-memory.png)
*这张图看什么：生成当前帧时，模型不是看最近几帧，而是去历史里找「视野和现在重叠的那些帧」，所以绕一圈回来，场景还是原样。*

![图 3：数据引擎](2026-04-13-hf-daily-papers-apr11-13/fig3-matrix-game-data.png)
*这张图看什么：合成、游戏录制、真实视频三条数据线如何汇合成统一的「画面 + 位姿 + 动作 + 描述」训练样本。*

数据引擎三条线的规模：

| 数据源 | 特点 | 规模 |
|--------|------|------|
| UE5 合成 | 逐帧同步四元组，导航网格 + 强化学习混合探索，上亿种角色变体 | 1000+ 自定义场景 |
| 商业游戏录制 | 四层解耦架构，推断 8 方向动作，精度 99%+ | TB 级 |
| 真实世界视频 | DL3DV-10K + RealEstate10K + OmniWorld + SpatialVid-HD | 多源融合 |

另一个细节：不同注意力头的位置编码频率加一点随机扰动（Head-wise Perturbed RoPE，$\hat{\theta}_h = \theta_{base}(1 + \sigma_\theta \cdot \epsilon_h)$），减轻长序列里位置「撞车」的问题。

**结果**：

| 配置 | 结果 |
|---|---|
| 5B 模型 | 720p、每秒 40 帧，分钟级序列稳定 |
| 2×14B 模型 | 画质和泛化进一步提升 |
| 场景重访 | 能恢复之前看过的结构和纹理 |

每秒 40 帧意味着已经接近游戏、仿真能用的门槛；「重访能还原」说明记忆模块确实起作用。

**要打折扣的地方**：

- 结果只到「分钟级」，10 分钟以上、多角色交互的场景没有测。
- 原笔记没有记录和其他方法的量化对比数字，「最完整的工程方案」是笔者主观判断。
- 很多数据来自商业游戏录制，复现和数据授权门槛高。

**对我们有什么用**：属于多模态生成方向。「训练时注入自己的误差」对任何自回归生成（包括 agent 多步规划）都有借鉴意义。

---

## 精读 2：EXAONE 4.5，工业企业怎么做多模态大模型（EXAONE 4.5 Technical Report，LG AI Research，1▲）

**一句话**：LG 在自家 32B 语言模型上接一个从零训练的 1.2B 视觉编码器，得到 33B 的开源 VLM，在多项看图推理题上超过 GPT-5 mini 和 Qwen3-VL-235B。

**它要解决什么问题**：通用 VLM 在韩语、文档、图表这些工业场景里不够好。LG 想要一个自己可控、在这些垂直场景更强的开源模型。

**怎么做的**：

1. **视觉编码器自己训**。没有复用 600M 的 SigLIP 这类现成编码器，而是从零训练 1.2B 的，理由是更大的编码器能保留更多视觉细节，不必猛压图像 token。编码器里用 2D RoPE 和 GQA（分组查询注意力，多个查询头共享键值，降低计算量）。
2. **语言骨干**是 EXAONE 4.0 32B，有「思考」和「不思考」两种模式；加上多 token 预测（一次预测几个 token，加快解码），上下文 256K。
3. **两段预训练**：先 420B 图像 token + 400B 文本 token 做模态对齐；再 225B 图像 + 110B 文本，加大文档 / OCR 比例。
4. **三段后训练**：多语言多模态 SFT（韩/英/日/西/德/越）→ 偏好优化（视觉任务用 DPO，文本任务用能利用多个差回答的 GROUPER）→ GRPO + IcePop 文本和视觉联合强化学习。

![图 4：EXAONE 4.5 架构](2026-04-13-hf-daily-papers-apr11-13/fig4-exaone-architecture.png)
*这张图看什么：左边是独立训练的大视觉编码器，图像 token 直接接入右边的 EXAONE 4.0 语言模型，没有中间的大幅压缩层。*

**结果**（思考模式）：

| Benchmark | EXAONE 4.5 (33B) | GPT-5 mini | Qwen3-VL-235B |
|-----------|-------------------|------------|---------------|
| MMMU-Pro | **68.6** | 67.3 | 69.3 |
| MATH-Vision | **75.2** | 71.9 | 74.6 |
| We-Math | **79.1** | 70.3 | 74.8 |
| CharXiv (RQ) | **71.7** | 68.6 | 66.1 |
| OCRBench v2 | 63.2 | 55.8 | 66.8 |

一个 33B 的稠密模型在数学看图（MATH-Vision、We-Math）和图表推理（CharXiv）上赢了 235B 的 MoE 模型，但纯 OCR（OCRBench v2）还是 Qwen 更强。其他分数：MMMU 78.7（GPT-5 mini 79.0、Qwen 80.6），BLINK 68.8（67.7、67.1）。韩语多模态 KMMMU 上 42.7，高于 Qwen3-VL-32B 的 37.8——这和它刻意加韩语、文档数据一致。

**要打折扣的地方**：

- 全是技术报告自报分数。
- 在 MedXpertQA、BabyVision 这类更难的新基准上仍有差距。
- 「工业部署效果」没有给出实际验证。

**对我们有什么用**：多模态方向。说明垂直场景（文档、图表、特定语言）靠数据配比就能让中等规模模型追上大模型，对金融文档理解这类场景有参考价值。

---

## 其余论文

**视觉生成**

- **ELT**（DeepMind）：用权重共享、循环执行的 Transformer 块代替一层层独立的层，参数少 4 倍、质量接近。训练时让中间几轮循环向最后一轮学习（循环内自蒸馏），所以一次训练得到一族模型，推理时可以按算力决定循环几次。ImageNet 256×256 上 FID 2.0（越低越好），UCF-101 上 FVD 72.8。
- **CT-1**（复旦，[代码](https://github.com/gulucaptain/Camera-Transformer-1)）：做一个「视觉-语言-相机」模型，先从视频里估出镜头怎么动，再用来控制视频生成。用小波域正则化损失学复杂镜头轨迹，镜头控制精度比之前方法高 25.7%，配套 CT-200K 数据集（4700 万帧以上）。

**视觉语言模型**

- **VisionFoundry**（Princeton，[项目页](https://zlab-princeton.github.io/VisionFoundry/)）：VLM 在深度先后、视角判断这类低级视觉任务上差，是因为自然图像数据里缺这类监督。作者只输入任务名（如 "Depth Order"），让 LLM 写问答和画图提示词，文生图模型出图，再用 VLM 检查图文一致。1 万条合成数据（10 个任务）让 MMVP 提升 7%、CV-Bench-3D 提升 10%。

**精细视觉理解与编辑**

- **RefineAnything**（浙大 Yi Yang 组，[代码](https://github.com/limuloo/RefineAnything)）：用户涂抹或框出区域，模型只修这块。做法是「先聚焦再精修」：把区域裁出放大到 VAE 的满分辨率，修完按掩码贴回，背景像素保持不变；另加边界一致性损失减少拼接痕迹。配套 Refine-30K 数据集（2 万条有参考图、1 万条无参考图）和同时考核修改区与背景的 RefineEval 基准。

![图 5：RefineAnything 概览](2026-04-13-hf-daily-papers-apr11-13/fig5-refineanything-overview.png)
*这张图看什么：目标区域被裁出放大、精修后再贴回原图，背景部分全程不经过生成模型。*

- **WildDet3D**（Allen AI / UW Ranjay Krishna 组，[代码](https://github.com/allenai/WildDet3D)）：一个模型同时支持文字、点、框三种提示来做 3D 检测，可选加入深度信号。数据集 100 万张以上图像、1.35 万个类别，是目前最大的开放 3D 检测数据集。Omni3D 上 AP3D 34.2（文字提示）/ 36.4（框提示）；加深度线索后各设置平均多 20.7 AP。
- **FORGE**（Dacheng Tao 等，[代码](https://github.com/AI4Manufacturing/FORGE)）：在工件验证、结构表面检测、装配验证三个制造业任务上测 18 个多模态大模型。反直觉的发现是视觉定位不是主要瓶颈，缺的是领域知识；用它的标注数据微调 3B 模型，相对精度最多提升 90.8%。

## 本期观察

**生成模型比的是「控制得准」，不是「模型更大」。** 三篇生成论文——RefineAnything 控区域、CT-1 控镜头、Matrix-Game 3.0 控动作并保持记忆——都在解决用户怎么精确指挥模型。ELT 则从另一头走：同样的质量，参数少 4 倍。

**VLM 开始往垂直场景深挖。** EXAONE 4.5 靠韩语和文档数据配比在特定基准上超过大模型；FORGE 说制造业缺的是领域知识而不是视觉能力。两者合起来看：行业 VLM 的关键在数据，而不是再堆通用能力。

**值得继续跟的问题**：Matrix-Game 3.0 的记忆在 10 分钟以上、多角色场景下是否还稳？VisionFoundry 的合成数据法能否推广到物理直觉、因果推断这类高级视觉推理？RefineAnything 在极小区域（小于 5% 图像面积）时是否还有效？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2604.08995](https://arxiv.org/abs/2604.08995) | Matrix-Game 3.0: Real-Time and Streaming Interactive World Model with Long-Horizon Memory |
| [2604.07413](https://arxiv.org/abs/2604.07413) | FORGE: Fine-grained Multimodal Evaluation for Manufacturing Scenarios |
| [2604.06870](https://arxiv.org/abs/2604.06870) | RefineAnything: Multimodal Region-Specific Refinement for Perfect Local Details |
| [2604.08626](https://arxiv.org/abs/2604.08626) | WildDet3D: Scaling Promptable 3D Detection in the Wild |
| [2604.08644](https://arxiv.org/abs/2604.08644) | EXAONE 4.5 Technical Report |
| [2604.09201](https://arxiv.org/abs/2604.09201) | CT-1: Vision-Language-Camera Models Transfer Spatial Reasoning Knowledge to Camera-Controllable Video Generation |
| [2604.09168](https://arxiv.org/abs/2604.09168) | ELT: Elastic Looped Transformers for Visual Generation |
| [2604.09531](https://arxiv.org/abs/2604.09531) | VisionFoundry: Teaching VLMs Visual Perception with Synthetic Images |

项目与代码：[Matrix-Game 3.0 项目页](https://matrix-game-v3.github.io/) · [FORGE](https://github.com/AI4Manufacturing/FORGE) · [RefineAnything](https://github.com/limuloo/RefineAnything) · [WildDet3D](https://github.com/allenai/WildDet3D) · [EXAONE 4.5](https://github.com/LG-AI-EXAONE/EXAONE-4.5) · [CT-1](https://github.com/gulucaptain/Camera-Transformer-1) · [VisionFoundry 项目页](https://zlab-princeton.github.io/VisionFoundry/)

<details><summary>运行记录（抓取与核验）</summary>

- 覆盖 04-11 ~ 04-13；04-11、04-12 为周末，无新论文，仅 04-13 的 8 篇。上期为 33 篇。
- 本期为早期格式，无 `~/fetch-cache` 快照，未跑 `hf_digest_verify.py`。
- 改写时参考文献英文标题取自 `references/references.bib`。

</details>
