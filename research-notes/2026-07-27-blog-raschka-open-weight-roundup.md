# 精读：Raschka 一周点评 6 个开放权重模型，注意力怎么混还没有共识

- **Date:** 2026-07-27
- **Tags:** LLM架构, MoE, 开放权重, 注意力机制, 参数共享, LoRA, Raschka, blog-deep-dive
- **原文:** Sebastian Raschka，[A Few Notable Open-Weight Models This Week](https://sebastianraschka.com/blog/2026/notable-open-weight-models-this-week.html)，2026-07-26（由他的 Substack note 轻度编辑而成）

**一句话**：Raschka 用一篇短文点评了同一周发布的 6 个开放权重模型的架构，它们分别代表参数共享、稀疏 MoE、线性注意力混合、压缩式注意力、小模型专用后训练和 LoRA 适配器这几条路线。

## 要点

- **同一组参数跑两遍，层数翻倍、显存不变。** Nanbeige 4.2 3B 把 22 个 block 循环两次，得到 44 层有效深度，保留标准架构约 75% 的 token 效率。
- **118B 的模型能在一台 DGX Spark 上跑。** poolside 的 Laguna S 2.1 每次只激活 8B 参数，支持 100 万 token 上下文，占用不到 80 GB 内存，是 Raschka 个人最感兴趣的一个。
- **新的注意力变体 GDLA。** Motif-3-Beta 把「压缩 KV」和「减噪」两种思路合在一起。
- **注意力混合比例各家不同。** Laguna 是 36 层滑窗配 12 层全局，Solar Open 2 是 3 层线性注意力配 1 层 GQA。
- **小模型和 LoRA 仍然有用。** Cisco 的 Antares 1B 专做终端里的网络安全任务；BTL-3 只是一个 rank-32 的 LoRA 适配器，基准表现不错。

## 它在回答什么问题

开放权重模型发布得太密，单个模型很难逐个写长文。Raschka 这篇想回答的是：这一周冒出来的一批新模型，在架构上各自做了什么不同的选择？他自己的说法是「Yes, one of those weeks!」，当时大家还在等 Kimi K3 和 Ling 3.0 的权重。

![六个模型的架构图，以及 Laguna S 2.1 与 Qwen3.6-35B-A3B 的速度和显存对比（Raschka 原文配图）](2026-07-27-blog-raschka-open-weight-roundup/raschka-six-models-hero.png)
*这张图看什么：上面两行是六个模型的结构示意，颜色块是 transformer 主干，旁边标注层数、注意力类型和 MoE 设置；底部三条曲线是 Laguna S 2.1 和 Qwen3.6-35B-A3B（Q4 量化）在 DGX 上的预填充速度、解码速度和峰值显存。按图中标注，Laguna 预填充约 979 tok/s、解码约 19.5 tok/s、峰值显存约 75.1 GB，Qwen3.6 分别约 2,283 tok/s、52.6 tok/s、23.1 GB，也就是 Raschka 说的「大 3 倍，所以慢一些」。*

## 六个模型逐个看

### 1. Nanbeige 4.2 3B：同一组层跑两遍

- **做法**：同一个 22 block 的堆叠跑两遍，得到 44 个有效层，但权重不增加。用 Raschka 的话说是「2 倍的 transformer block 计算量，同样的显存占用」。
- **为什么是两遍**：技术报告 §2.1 说两遍是最佳折中，保留了标准架构约 75% 的 token 效率（即同样训练 token 下达到的效果）；再多跑几遍收益很小，训练却更慢更贵。
- **属于哪条路线**：参数共享 / 循环计算（looped depth sharing），和 Ouro looped LM 同类。

### 2. Laguna S 2.1（poolside）：Raschka 个人最喜欢的

- **规格**：118B 稀疏 MoE（混合专家，每个 token 只走一部分参数），每次激活 8B，上下文 100 万 token。
- **注意力**：36 层滑动窗口注意力（只看附近一段 token）加 12 层全局注意力（gated GQA），其余部分「相当标准」。
- **Raschka 的角度**：它能在他的 DGX Spark 上跑，占用不到 80 GB 内存，是「对我个人而言最有意思的模型」，可能取代他日常用的 Qwen3.6-35B，尽管「大 3 倍因而稍慢」。他也补了一句：「还在等更多独立性能基准。」

### 3. Motif-3-Beta：GDLA（分组差分潜注意力）

- **规格**：314B 总参数、13B 激活的稀疏 MoE，部分借鉴 DeepSeek V4 的 mHC 和 latent attention。
- **GDLA 是什么**：全称 Grouped Differential Latent Attention，灵感来自 MLA（Multi-head Latent Attention）。MLA 把 K/V 压缩成低维的 latent 形式，主要为了缩小 KV cache。GDLA 也做低秩压缩，但把注意力头分组，**每组额外学一个 noise head，再把这部分噪声减掉**。
- **含义**：这是把差分注意力（differential attention，用两路注意力相减来抵消噪声）的思路和 latent attention 的压缩合在了一起。

### 4. Solar Open 2（Upstage）：线性注意力与普通注意力交错

- **规格**：250B 总参数、15B 激活的混合 MoE。
- **层的排列**：每 3 层 Kimi Delta Attention（KDA，一种线性复杂度的注意力）交错 1 层 GQA。
- **含义**：KDA 从 Kimi Linear（48B）到 Kimi K3（2.8T），现在被另一家公司 Upstage 采用，说明这类线性注意力正在变成可复用的通用组件。

### 5. Antares 1B（Cisco）：小模型做专用后训练

- **规格**：1B（另有 0.3B 版本），基于 IBM Granite 4.0 1B。
- **后训练**：SFT（监督微调）加 GRPO（一种强化学习方法），专攻终端环境下的网络安全任务。
- **Raschka 的评价**：「在真正小的模型上做任务专用后训练的好例子。」

### 6. BTL-3：LoRA 在 2026 年依然有用

- **它不是完整模型**：而是给 Qwen3.6-27B 的一个 rank-32 LoRA 适配器（只训练少量附加低秩矩阵），面向编码 agent 和结构化工具调用。
- **结论**：基准成绩不错，说明「LoRA adapter 在 2026 年仍是有用的工具」。

## 横向对比

| 模型 | 规格 | 关键架构点 | 路线 |
|---|---|---|---|
| Nanbeige 4.2 | 3B 密集 | 22 block 跑 2 遍 = 44 层 | 参数共享 / 循环 |
| Laguna S 2.1 | 118B-A8B，1M 上下文 | 滑窗 : 全局 = 36 : 12 | 稀疏 MoE + 滑窗混合 |
| Motif-3-Beta | 314B-A13B | GDLA（分组 + noise head 减噪） | latent 注意力 + 差分注意力 |
| Solar Open 2 | 250B-A15B | KDA : GQA = 3 : 1 | 线性 / delta 注意力混合 |
| Antares 1B | 1B / 0.3B | Granite 骨干 + SFT + GRPO | 小模型任务专用 |
| BTL-3 | rank-32 LoRA | Qwen3.6-27B 的适配器 | 适配器 |

表里的「118B-A8B」指总参数 118B、每次激活 8B。四个大模型全都不再用纯全局注意力，但混合比例各不相同。

## 要打折扣的地方

- 这是一篇速览，不是评测。Raschka 自己说 Laguna 还在等独立基准，其余模型也基本没有给出对比成绩。
- 架构细节来自模型卡和技术报告，原文明确没写归一化和位置编码，本笔记也不补。
- GDLA 的效果尚未验证，Motif-3 还是 Beta 版。
- Nanbeige 的「75% token 效率」来自其技术报告自述。

## 对我们有什么用

- **选本地模型**：Raschka 的第一判断标准是「能不能在我的 DGX Spark 上跑（小于 80 GB）」，这个标准比刷榜更接近开发者的实际决策。Laguna S 2.1 是 100 万上下文、8B 激活、80 GB 内可跑的一个参考点。
- **注意力设计没有共识**：本批给了两种混合比例，此前 Gemma 4 / MiMo 是 5 : 1。做长上下文推理部署时，不同模型的 KV cache 行为会差别很大。
- **小模型 + 适配器路线没过时**：Antares 1B 和 BTL-3 与百亿、千亿 MoE 同周发布，任务专用场景下 LoRA 仍够用。

## 值得继续追的问题

- Laguna S 2.1 的独立基准什么时候出？100 万上下文是架构上支持，还是实际可用（GLM-5.2 也有同样的疑问）？
- Nanbeige 循环两遍保留 75% token 效率，这个折损在更大规模下会放大还是缩小？
- GDLA 的 noise head 到底滤掉了什么？和 differential transformer 原始论文的机制差多少？
- KDA 被第三方采用后，会不会像 RoPE、GQA 一样成为标准组件？

## 上游与跟进

- **上游技术**：MLA（DeepSeek V3）、differential attention、Kimi Linear 的 KDA、DeepSeek V4 的 mHC。
- **跟进**：Raschka 把这六个模型都加进了他的 [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/)；Kimi K3 / Ling 3.0 权重放出后应有新一轮更新。
- **相关笔记**：[[2026-07-21-raschka-llm-architecture-comparison]]（Raschka 架构横评）、[[2026-07-17-inkling-glm52-kimik3]]（三个开放模型）、[[2026-07-27-hf-daily-papers-jul25-27]]（同周论文）。

<details><summary>运行记录（写作说明）</summary>

#### 与旧笔记的关系

- 这篇是 [[2026-07-21-raschka-llm-architecture-comparison]]（Raschka 架构横评活文档）的增量更新。Motif-3-Beta 已在那篇的「补充二」里收录，这次补上了 Raschka 对 GDLA 的解读。那篇曾标注「Raschka 全文未提差分注意力，这是新增维度」，这次他自己补上了。
- 原笔记的反思：「一周点评六个」的格式本身说明开源模型发布密度已高到无法逐个写长文，这也是架构横评做成活文档的原因。
- Nanbeige 的循环结构与此前追踪的 Ouro looped LM 同族。

#### 入库

- 本文提及的模型多为技术报告 / 模型卡而非 arXiv 论文（Nanbeige 4.2 技术报告有 §2.1，但原文未给 arXiv id），本次无新增 arXiv 入库；Motif-3 相关已在架构横评笔记中记录。
- 架构细节均引自 Raschka 原文，未凭记忆补充原文未提及的参数。

#### 配图

- 2026-12-15 改写时补图：原文页直接 curl 被 Mod_Security 拒绝（406），经 `r.jina.ai` 取得正文，配图为原文 hero 图 `hero.webp`，转为 PNG 存入笔记子目录。图注中的速度与显存数字读自该图标注。

</details>
