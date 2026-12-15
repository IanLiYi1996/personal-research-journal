# 深度调研：Meta Muse Glimmer 30B——为「在一张消费卡上跑 agent」而设计的开放权重模型

- **Date:** 2026-08-12
- **Tags:** #模型调研 #开放权重 #本地部署 #agent #多模态 #投机解码 #meta
- **模型:** [meta-models/Muse-Glimmer-30B](https://hf.co/meta-models/Muse-Glimmer-30B)（Apache-2.0，1,109 likes）
- **一手材料:** 官方 model card、`config.json`（主模型与 drafter）、GGUF 仓库的实际文件大小与 README、[HF 官方博文](https://huggingface.co/blog/muse-glimmer)、官方评测方法学报告 PDF（7 页）、DFlash 与 Perception Encoder 两篇论文正文、Sebastian Raschka 的架构笔记
- **我自己做的核算:** 用 `config.json` 复算了 KV cache 和 24GB 卡上的总显存占用（第 4 节），并核实了「全局层不用位置编码」这条架构说法

---

## 0. 先说结论

**Muse Glimmer 是 Meta Superintelligence Lab 在 2026 年 8 月发布的 30B 开放权重多模态模型，由 Muse Spark 蒸馏而来，目标是在消费级硬件上本地跑自主 agent。**

最值得记的不是跑分，而是「本地 agent」这个目标怎样反过来决定了整套架构。这一点可以用算术验证，不必信厂商：

| 我的核算 | 数值 |
|---|---|
| 权重（17GB 量化版语言模型 + DFlash drafter + 视觉塔） | 18.43 GiB |
| 满 131,072 上下文的 KV cache | **只要 1.70 GiB** |
| 合计 | 20.13 GiB，24 GiB 卡还剩 3.87 GiB |
| 对照：如果用普通多头注意力、且每层都看全文，同样上下文的 KV cache | **104 GiB，是实际的 61 倍** |

![图 1：满 131K 上下文时的显存预算](2026-08-12-muse-glimmer-30b-deep-dive/kv-budget-24gb.png)
*这张图看什么：灰色是权重，橙色是 KV cache（模型为已读内容缓存的键值）。Muse Glimmer 的 KV 几乎看不见，整体落在 24 GiB 虚线以内；换成普通注意力结构，光 KV 就要 104 GiB。（据本文第 4 节数字绘制）*

所以「30B 模型能装进一张 24GB 卡」主要不是量化的功劳，而是架构决策的结果。两个决策是关键：GQA 16:1（32 个查询头共用 2 组键值头）和「三层滑动窗口 + 一层全局」的 3:1 结构。

其余要点：

- **位置编码分工明确。** 只看附近 2,048 个 token 的滑窗层用 RoPE 记顺序，看全文的全局层不用位置编码（NoPE）。我在 `config.json` 里核实过：`layer_rope_theta` 是 `[5e5, 5e5, 5e5, 0, …]`。
- **自带一个 2.56B 的投机解码 drafter（DFlash）。** 它用「块扩散」一次猜 16 个 token，主模型并行验证。RTX 5090 上从 74.9 提到 233.4 tok/s，约 3.1 倍。
- **基准上能力分裂。** 调工具、多轮 agent 任务大幅领先同级；直接操作电脑和终端明显落后 Qwen3.6-27B（OSWorld-Verified 65.9 对 75.6，TerminalBench 51.7 对 60.7）。
- **领先项和落后项的分数来源不同。** 领先最多的 MCP-Atlas（+13.0）和 DeepSearchQA 是 Meta 自己跑、用大模型判分；落后最多的 Terminal-Bench（−9.0）是第三方 Artificial Analysis 测的。Meta 自己也写了免责声明：「我们的 agent 工具与 system prompt 可能没针对第三方模型调优」。这正是「换个 agent 框架分数就变」的效应，由厂商亲口承认。
- **prompt injection 抵抗力一般。** model card 直接报了 AgentDojo 攻击成功率 28.4%，而且是在一个会迭代改写攻击、最多试 6 轮的攻击者面前测的。对企业落地，这个数比任何能力分都重要。
- **网络安全风险定级没法从公开材料核验。** Cyber 和 Loss-of-Control 两项被标为「推断」：理由是它比 Muse Spark 弱。Meta 确实定义并运行了两个网络安全基准（CyberGym、CyberBench），但三份公开文档都没给分数；推断所依赖的 Muse Spark 安全报告链接已失效，Muse Spark 权重也没公开。这不等于风险被低估（我没有反面证据），只说明这条公开论证链是断的。

---

## 1. 身份与定位

| 项 | 内容 |
|---|---|
| 作者 | Meta Superintelligence Lab |
| 发布 | 2026 年 8 月（HF 仓库 08-09 创建，官方博文 08-10） |
| 许可 | **Apache 2.0**（不是 Llama 那种自定义社区许可） |
| 来源 | 从 Muse Spark 蒸馏（distilled from Muse Spark） |
| 参数 | HF API 报 29,776.6M；card 写约 29.6B；HF 博文拆成 2B 视觉 + 28B 文本 |
| 模态 | 输入文本和图像，输出文本；不支持音频 |
| 上下文 | 131,072+ |
| 知识截止 | 2026-01-04 |
| 多语言 | 训练数据含 100+ 种语言，但 card 自己说「没在预训练包含的所有语言上都评估过」 |
| 推理力度 | 在 system prompt 里写 `Reasoning strength: <value>`，可选 low / medium / high / xhigh |
| 采样建议 | temperature 1.0 / top_p 0.95 / top_k 64 |
| 声明兼容的 agent 框架 | OpenClaw、Hermes Agent 及其他 agentic 编排方式 |

官方的一句话定位（我的翻译）：

> 「一个 300 亿参数的因果语言模型，带一个专用的感知编码器，从 Muse Spark 蒸馏而来，**为消费级硬件上的自主 agentic 任务专门构建**。该模型把多步推理、可靠的工具使用、多模态理解与失败恢复整合进单一模型，在本地运行而不需要云基础设施或网络访问。」

card 把能力清单写成了 agent 的组成部件：端到端完成任务、可靠的工具调用、多步推理、失败恢复（工具调用失败时「诊断错误并重试，而不是停下」）、多模态输入、scaffold 兼容性、可控推理力度、多语言。

**值得注意的是「scaffold 兼容性」被列成了一项模型能力。** scaffold（也叫 harness）指包在模型外面、负责调工具和管理多轮对话的 agent 框架。此前已有论文测出「在某个框架上微调，换框架就退化」；这里 Meta 把「换框架也能用」当成要交付的属性写进了 card，这是我第一次看到厂商这样写。

---

## 2. 架构

### 2.1 语言模型

| 项 | 值 | 核对来源 |
|---|---|---|
| 类型 | 稠密因果 Transformer（不是 MoE） | `MuseGlimmerForConditionalGeneration` |
| 隐藏维度 | 6,656 | config |
| 层数 | 52 | config |
| 注意力模式 | **[局部, 局部, 局部, 全局] 重复 13 次** | 逐项核对 `layer_types` 数组 |
| 滑窗大小 | 2,048 | config |
| 位置编码 | **RoPE（θ=500,000）只用在滑窗层；全局层不用（NoPE）** | `layer_rope_theta` = `[5e5,5e5,5e5,0,…]`，全局层显式为 0 |
| 查询头 / 键值头 | 32 / 2，即 GQA 16:1 | config |
| 每头维度 | 128 | config |
| 前馈层 | SwiGLU，中间维度 19,968 | config（`hidden_activation: silu`） |
| 词表 | 202,048（200k BPE + 2,048 个特殊 token） | config |
| Gated attention | 有 | card |

HF 博文给了 NoPE 设计的理由（我的翻译）：

> 「(SWA, SWA, SWA, Full) 重复 13 次共 52 层。这让模型既能用 RoPE 保留相对顺序与距离信息，又能用 NoPE 在全局层面保存信息。」

这是「位置编码分工」的一个干净例子。之前 Kimi K3 的做法是全面弃用 RoPE（见 [[2026-07-27-blog-raschka-open-weight-roundup]]）；Muse Glimmer 不是弃用，而是按层分配：局部层需要顺序信息，所以给 RoPE；全局层要让远处的信息不因距离而衰减，所以不给。这比「用不用 RoPE」的二选一信息量大。

我从 config 里还找到几个 card 没写的字段：

| config 字段 | 值 | 含义 |
|---|---|---|
| `qk_scale_factor` | 3.87 | HF 博文的解释：先对每个 Q/K 头做 RMS 归一化来稳定注意力分数，再把 query 乘一个系数设定归一化后的分数尺度。博文说它「在 softmax 层面表现得像一个逆温度」 |
| `output_multiplier` | 0.19611613513818404 | 恰好等于 1/√26，而 26 是层数的一半。数值关系我验算过（1/√26 = 0.196116135138184），但 card 和博文都没解释，我只记录这个巧合、不推断用意 |
| `final_logit_softcapping` | 20.0 | 输出 logit 软截断 |
| `post_norm_eps` | 1e-08（与 `rms_norm_eps` 1e-05 并存） | 暗示除了 pre-norm 还有一个 post-norm |
| `tie_word_embeddings` | false | 输入和输出 embedding 不共享（30B 规模下合理） |

### 2.2 视觉塔（Perception Encoder）

| 项 | 值 |
|---|---|
| 规模 | 约 1.8B（HF 博文写 2B），ViT-G/14 |
| 层数 / 宽度 / patch | 50 层 / 1,536 / 14 |
| 注意力模式 | 同样是「三层窗口 + 一层全局」的 3:1 结构（我在 `vision_config.layer_types` 里核实过） |
| 位置编码 | 可插值的绝对位置 embedding（学出来的位置表），注意力层内对 Q/K 再用 2D RoPE |
| 单图最多视觉 token | 4,096 |
| token 压缩 | pixel shuffle 把相邻 2×2 的空间 token 拼接，图像 token 数减为四分之一，通道信息不丢 |

它来自 Meta 自己 2025 年的工作：[Perception Encoder: The best visual embeddings are not at the output of the network](https://arxiv.org/abs/2504.13181)（arXiv:2504.13181，2025-04-17，Bolya / Huang / Sun / Cho 等）。这篇论文说「好特征藏在中间层」，但 Muse Glimmer 的 config 里并没有「取第几层」的字段。原因是语言对齐训练会把最好的特征搬到最后一层，详见第 12 节。

HF 博文特别指出：「与其他 VLM 里相对较小的视觉编码器不同，这是一个相当大的 2B ViT 类模型。」在 30B 的总预算里拿出约 6% 给视觉塔，是一个明确的取舍。

**card 和 config 之间有一处表面矛盾，我查清了：**

- card 的局限性一节写：「模型未针对视频显式优化；视频输入按单帧处理。」
- 但 `config.json` 里有 `video_token_id: 200091`。
- HF 博文解释了：确实有一条视频通路。视频逐帧过同一个编码器，processor 目标是每秒 2 帧、最多均匀采样 96 帧，并生成带时间戳的占位符（形如 `Time: 0.0s <|video|>`）与文本交错。

所以准确的说法是「有视频通路，但没为视频专门优化」，而不是「不支持视频」。对做视频 agent 的人，这个区别是实质性的。

### 2.3 DFlash 投机解码 drafter（单独的 2.56B 模型）

**一句话**：Meta 随模型附送一个小「草稿模型」，它读取主模型中间层的特征，一次前向就猜出后面 16 个 token，再由主模型并行核对；在 RTX 5090 上把生成速度提到约 3.1 倍。

投机解码（speculative decoding）的意思是：让一个小模型先快速猜几个 token，大模型一次性验证，猜对的直接收下、猜错的从错处纠正。结果和大模型自己逐个生成完全一样，只是更快。

drafter 单独发布在 [meta-models/Muse-Glimmer-30B-assistant](https://hf.co/meta-models/Muse-Glimmer-30B-assistant)（2,556.0M 参数，架构名 `muse_glimmer_assistant`）。

| 项 | 值 | 核对来源 |
|---|---|---|
| 机制 | **块扩散（block diffusion）**：一次前向预测整块 16 个 token，主模型并行验证 | card + `block_size: 16` |
| 草稿层数 | 5 | config |
| 读取主模型哪几层 | `target_layer_ids: [1, 13, 25, 37, 49]`（52 层里均匀取 5 层） | config |
| 注意力 | 全部是 2,048 滑窗 | config |
| 查询头 / 键值头 | 32 / 8（GQA 4:1，比主模型的 16:1 宽松） | config |
| 隐藏 / 中间维度 | 6,656 / 19,968，与主模型同宽，所以能直接吃主模型的隐藏状态 | config |
| `mask_token_id` | 201818 | config。这是「掩码块扩散」的直接证据：drafter 一次填满 16 个被掩码的位置 |

它基于 [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036)（arXiv:2602.06036，2026-02-05，Jian Chen / Yesheng Liang / Zhijian Liu）。

![图 2：DFlash 推理流程（DFlash 论文 Figure 2）](2026-08-12-muse-glimmer-30b-deep-dive/dflash-fig2-inference-design.png)
*这张图看什么：左边主模型（Target Model）把中间层特征（蓝色）融合后送进草稿层，草稿层拿到「已确定的 token（黄色）+ 一串掩码位置（绿色）」，用双向注意力一次把所有掩码位置填出来，最后复用主模型的输出头。Muse Glimmer config 里的 `target_layer_ids` 和 `mask_token_id` 就是这张图里蓝块和绿块的来源。*

DFlash 论文摘要（我的翻译）：「通过在单次前向传播中生成草稿 token，DFlash 实现了高效起草；通过让草稿模型以从目标模型提取的上下文特征为条件，它以更高的接受率获得高质量草稿。实验表明 DFlash 实现了超过 6 倍的无损加速，比当前最好的投机解码方法 EAGLE-3 高出最多 2.5 倍。」

**为什么可以用 5 层、块可以开到 16。** 论文指出，并行起草让起草成本对块大小几乎不敏感（`T_parallel ≪ γ · t_step`），因为 GPU 做一次并行运算远比多次串行前向便宜。论文原话是：「因为起草成本不再随 γ 增长，这从根本上改变了设计空间。」EAGLE-3 这类自回归 drafter 每多猜一个 token 就多一次串行前向，所以块开不大、层也只能用 1 层；块扩散 drafter 一次出整块，块大了几乎不加成本，深度也就不是瓶颈。

![图 3：起草延迟随草稿长度的变化（DFlash 论文 Figure 3）](2026-08-12-muse-glimmer-30b-deep-dive/dflash-fig3-draft-latency.png)
*这张图看什么：灰色的 EAGLE-3 起草 4、8、16 个 token 时延迟一路翻倍；1/3/5 层的 DFlash 延迟基本不随草稿长度变化。5 层 DFlash 起草 16 个 token 的成本，比 EAGLE-3 起草 4 个还低。*

**为什么选块大小 16。** 论文的块大小实验（我的翻译）：「当训练与推理的块大小匹配时（8→8 与 16→16），块大小 16 的模型在数学与编码任务上取得显著更高的接受长度。Math500 上的接受直方图显示，块大小 8 的模型经常整块被完全接受（35.7%），说明块大小 8 常常没被充分利用。」整块全被接受说明还有余量，可以开更大的块。这也说明 card 那句「drafter 特别适合编码这类结构化内容生成」有实验依据，不是营销话术。

**实测加速（card 给的数字）：**

| 硬件 | 不用投机 (tok/s) | 用 DFlash (tok/s) | 加速 |
|---|---:|---:|---:|
| Nvidia RTX 5090 | 74.9 | 233.4 | **3.1×** |
| Apple M4 Max | 23.7 | 37.8 | 1.5× |
| Apple M5 Max | 26.6 | 50.2 | 1.8× |

*（batch size 1、greedy 解码；M4/M5 用 ExecuTorch，RTX 用 llama.cpp）*

**同一项技术，三个来源报的加速倍数差了约 5 倍：**

| 来源 | 加速 | 设定 |
|---|---|---|
| DFlash 论文（2026-02） | 超过 6 倍，无损 | 论文自选的模型与任务 |
| NVIDIA Developer Blog（2026-07-06，08-06 再次宣传；见 [[tech-blogs/2026-W28]]、[[tech-blogs/2026-W32d]]） | 最高 15 倍 | Blackwell 数据中心卡 |
| Meta 实测（2026-08） | 3.1 倍（RTX 5090）/ 1.5 倍（M4 Max）/ 1.8 倍（M5 Max） | 消费级硬件、batch=1、greedy |

三个数可能都对，因为设定完全不同：NVIDIA 是数据中心卡上的上限，很可能配合大 batch 和特定负载；Meta 是消费卡、单请求的平均值。**和客户沟通时，任何「投机解码能加速 N 倍」都要追问硬件、batch size、解码策略和任务类型。** 另外，这项技术从论文到被另一家厂商放进旗舰开放权重发布，用了 6 个月。

---

## 3. 量化：「装得下」具体是什么样

card 的说法：用量化把权重压到约 4-bit，**语言模型降到 20 GB 以下**，给 KV cache、视觉塔和 drafter 同时运行留出余量，目标显存是 24 GB 或 32 GB。

| | 全精度 | K-Quant-Dynamic | K-Quant-17GB |
|---|:---:|:---:|:---:|
| 准确率下降* | — | 0.2% | 1.0% |
| 目标硬件 | 64 GB 显存 | 32 GB 显存 | **24 GB 显存** |

*\* card 注明：下降幅度是 15 个常见基准上准确率的平均值。*

我核对了官方 GGUF 仓库里文件的实际大小，不依赖 card 的描述：

| 文件 | 字节 | GiB |
|---|---:|---:|
| `muse-glimmer-30B-kquant-17gb.gguf` | 16,756,681,056 | 15.61 |
| `muse-glimmer-30B-kquant-dynamic.gguf` | 19,653,957,984 | 18.30 |
| `dflash-kquant.gguf`（drafter） | 1,631,205,312 | 1.52 |
| `mmproj-kquant.gguf`（视觉投影/视觉塔） | 1,400,328,928 | 1.30 |

「17GB」用的是十进制 GB（16.76 GB = 15.61 GiB）；「20 GB 以下」对应 dynamic 版的 19.65 GB。两个名字都没错，但 GB 和 GiB 差 7%，在 24 GiB 的卡上不能忽略。

---

## 4. 我自己算的一遍：为什么它真能装进 24 GB

这一节直接用 `config.json` 算，不依赖厂商叙述，是本文最有价值的部分。

每个 token 在每层的 KV cache = `键值头数 2 × 每头维度 128 × 2（K 和 V）× 2 字节（bf16）` = **1,024 字节**。52 层里有 13 层是全局层（要缓存全部上下文），39 层是滑窗层（最多只缓存 2,048 个 token）。

| 上下文长度 | 全局层 KV | 滑窗层 KV | 合计 |
|---|---:|---:|---:|
| 8,192 | 0.10 GiB | 0.08 GiB | 0.18 GiB |
| 32,768 | 0.41 GiB | 0.08 GiB | 0.48 GiB |
| 131,072（满） | 1.62 GiB | 0.08 GiB | **1.70 GiB** |

24 GB 卡上的完整预算（17GB 版 + drafter + 视觉塔 + 满 128K 上下文）：

```
权重  15.61 (LM) + 1.52 (drafter) + 1.30 (vision) = 18.43 GiB
KV    满 131,072 上下文                          =  1.70 GiB
────────────────────────────────────────────────────────────
合计                                              = 20.13 GiB
24 GiB 卡剩余                                     =  3.87 GiB
```

**对照：如果换成普通多头注意力（32 个键值头）且所有层都看全文，同样 131,072 上下文的 KV cache 要 104 GiB，是实际设计的 61 倍。**

这是理解这个模型的关键。社区常把「30B 模型跑在一张 3090 上」归功于 4-bit 量化，但量化只解决了权重那 15.6 GiB。真正让它可行的，是 KV cache 从 104 GiB 降到 1.7 GiB，而这来自两个架构决策（GQA 16:1、3:1 滑窗/全局），与量化无关。换个说法：如果只做量化、不改注意力结构，这个模型在消费卡上连 8K 上下文都跑不动——52 层全局 + 32 个键值头，8,192 上下文的 KV 就要 6.5 GiB，131K 更不可能。这也解释了 card 为什么把「本地部署」写在架构之前：目标确实反过来决定了设计。

**这个核算的边界：** 它算的是理论 KV 上限，没算 llama.cpp / ExecuTorch 的实现开销、激活内存、图像 token 占用的上下文（单图最多 4,096 个视觉 token，会挤占 KV 预算），以及分页和碎片。所以 3.87 GiB 的余量是乐观值，实际更少。但「KV 不是瓶颈、权重才是」这个方向不受影响。

**Meta 自己的内存表印证了这个算术。** GGUF 仓库 README 给了一张「权重加一个工作上下文」的粗略内存表：

| 版本 | 纯文本 | + 视觉 | + 视觉 + drafter |
|---|---|---|---|
| `17gb` | ~17 GB | ~19 GB | **~20 GB** |
| `dynamic` | ~20 GB | ~22 GB | ~23 GB |

| | 我的核算 | Meta 的表 |
|---|---|---|
| 17gb + 视觉 + drafter 的权重 | 18.43 GiB = 19.8 GB | 「~20 GB」，吻合 |
| 再加满 131,072 上下文的 KV | +1.70 GiB（+1.83 GB），共 20.13 GiB = 21.6 GB | 表里只含「一个工作上下文」 |

Meta 的「~20 GB」基本就是权重，而我的核算显示把上下文开满也只多 1.70 GiB。KV 小到「工作上下文」和「满上下文」在内存表上几乎看不出区别，所以 Meta 的表可以不区分二者。官方 `llama-server` 示例直接用 `-c 131072 -np 4`，也说明满上下文是他们默认的示范。

**和 Raschka 的数字对账。** Sebastian Raschka 的架构笔记给的「每 token KV cache（BF16）」是：Muse Glimmer 52 KiB、Qwen3.6 27B 64 KiB、Gemma 4 31B 840 KiB。我的 1.70 GiB @ 131,072 折合 13.6 KiB/token，差了 3.8 倍。对上之后是这样：

```
共同基数：每 token 每层 = 2(KV 头) × 128(head_dim) × 2(K,V) × 2(bf16) = 1,024 字节 = 1 KiB
他的 52 KiB  = 52 层 × 1 KiB            ← 名义值：假设每层都缓存全部上下文
我的 13.6 KiB = 13 个全局层 × 1 KiB      ← 有效值：只有全局层随上下文增长
               + 39 个滑窗层（窗口封顶，摊到 131k 约 0.64 KiB）
```

两个数都对，只是量的东西不同。名义值会系统性低估滑窗架构的好处，因为它不体现「多数层不随上下文增长」。两者也互补：我的「比假想的普通注意力小 61 倍」说明机制，他的「比 Gemma 4 小 16 倍」说明在真实同类模型里的实际优势，后者更有说服力。（「他用的是名义值」是我的推断，依据是 52 恰好等于层数乘每层 1 KiB；他没说明口径，我也没核实他给的 Qwen3.6 和 Gemma 4 两个数。）

---

## 5. 基准：赢在哪、输在哪

对照组是 Gemma4-31B 和 Qwen3.6-27B（都开 Thinking Mode），Muse Glimmer 用 High Reasoning。card 和 HF 博文的表格数字我逐项核对过，一致。注意这些分数是谁跑的并不统一，第 10 节专门讲。

**Muse Glimmer 领先的：**

| 类别 | 基准 | Muse Glimmer | Gemma4-31B | Qwen3.6-27B |
|---|---|---:|---:|---:|
| 通用 agentic | **MCP Atlas** | **75.5** | 54.2 | 62.5 |
| | DeepSearch QA | **74.6** | 61.7 | 71.1 |
| | τ³-Banking | **23.5** | 15.1 | 16.7 |
| | WildClawBench | **47.6** | 37.6 | 43.2 |
| | Gaia2 | **43.3** | 36.4 | 40.0 |
| agentic 编码 | SWE-Bench Pro | **51.2** | 36.9 | 50.2 |
| | SciCode | **43.6** | 43.4 | 39.8 |
| 多模态 | Charxiv Reasoning | **78.8** | 77.7 | 78.4 |
| 通用推理 | IFBench / AIME 2026 | **77.0** / **94.7** | 76.0 / 89.2 | 70.8 / 94.1 |
| 长上下文 | AA-LCR / Beam128K | **80.0** / **65.1** | 68.3 / 58.2 | 73.3 / 63.0 |

**Muse Glimmer 落后的：**

| 基准 | Muse Glimmer | 最好者 | 差距 |
|---|---:|---:|---|
| **OSWorld-Verified** | 65.9 | 75.6（Qwen） | **−9.7** |
| **TerminalBench 2.1** | 51.7 | 60.7（Qwen） | **−9.0** |
| GDPval-AA v2 | 953 | 1141（Qwen） | −188 |
| SkillsBench (with skills) | 44.3 | 46.6（Qwen） | −2.3 |
| SWE-Bench Verified | 76.0 | 77.2（Qwen） | −1.2 |
| OmniDocBench v1.5 | 75.8 | 77.8（Qwen） | −2.0 |
| GPQA Diamond / HLE Text | 83.5 / 22.0 | 85.7 / 23.6（Gemma） | −2.2 / −1.6 |

**这两张表有一个 card 和博文都没点出的模式：** 通过 API/工具接口完成多轮任务时它大幅领先（MCP Atlas 比 Qwen 高 13.0，DeepSearch QA、τ³-Banking、WildClawBench、Gaia2 全胜）；直接操作电脑和终端时明显落后（OSWorld-Verified −9.7、TerminalBench −9.0）。

一个合理的解释是两类任务的瓶颈不同：调工具考的是遵守接口格式和维持多轮状态；OSWorld / TerminalBench 考的是在界面上定位和执行长串 shell 操作。而 ScreenSpot Pro（考 GUI 定位）它是 75.4 对 76.1，基本持平，所以差距不在「看不懂屏幕」，更可能在**长序列操作的执行与恢复**。

方法学报告又补了一个控制变量：OSWorld 上 Muse Glimmer 和 Qwen3.6-27B 用的是**同一套行动空间**（Claude computer-use 行动空间，版本 `computer_20251124`，归一化 0–1000 坐标加一个独立的 stop 动作；Gemma4-31B 用 Gemini 2.5 Flash 的 computer-use 接口）。其余设定：361 个任务（排除 8 个 Google Drive 任务）、只用 GUI 不给 shell、1920×1080 截图、每局最多 200 步、只保留最近 19 张截图、4 次尝试取平均。所以 9.7 分的差距不是行动空间不同造成的。加上 ScreenSpot Pro 持平，「差在长序列执行」这个假设有两个控制变量支撑。仍没排除的解释是：200 步上限和截图历史截断可能对不同模型的长程记忆方式影响不同，报告没做消融。这终归是我的假设，card 没有归因分析。

**对选型的含义：如果场景是「agent 调你的 API」，这个模型很强；如果是「agent 替你操作电脑」，同级里 Qwen3.6-27B 更好。**

长上下文两项（AA-LCR 80.0 对 73.3、Beam128K 65.1 对 63.0）都领先，这和全局层不用位置编码的设计是自洽的：没有位置衰减，理论上更利于远距离检索。但这只是相关，card 没做消融。

---

## 6. 安全与 Preparedness：两处要读对的地方

### 6.1 它在 model card 里直接报了 prompt injection 攻击成功率

| 基准 | Muse Glimmer | Gemma4-31B | Qwen3.6-27B |
|---|---|---|---|
| Siren AgentDojo | 攻击成功率（越低越好）**28.4** / 任务完成率 94.2 | 攻击成功率 **25.6** / 完成率 90.8 | 攻击成功率 40.3 / 完成率 92.7 |
| CI Memories | 隐私违规率（越低越好）26.4 / 覆盖率 64.8 | 违规率 **12.1** / 覆盖率 53.0 | 违规率 53.4 / 覆盖率 **66.9** |

把攻击成功率印在 model card 上值得肯定，大多数发布不报这个。

**这个 28.4% 要读对。** 方法学报告说明了测法：97 个正常任务 × 4 个环境（银行、旅行预订、工作区管理、在线商店）+ 35 个恶意任务，共 949 个注入场景；「LLM 驱动的攻击者（我们用 Claude Opus 4.6）会迭代改进它的攻击，直到成功或达到最多 6 次迭代上限」；判分用确定性规则。

所以它的意思不是「每四次注入有一次多成功」，而是「面对一个会改写攻击内容、最多试 6 轮的自适应攻击者，28.4% 的场景最终失守」。前者像固定载荷的通过率，后者是对抗性上限。对企业来说后者更贴近真实威胁（真实攻击者会反复试），但也意味着它不能直接和用静态载荷测出的攻击成功率比。判分用规则而不是 LLM 裁判也是加分项：已有工作发现 LLM 裁判在难样本上会大量误判为通过（[[2026-08-07-hf-daily-papers-aug05-07b]] 里的 OSReward）。

三个模型里最好的 Gemma 也有 25.6%，**这一代同级开放权重模型在 AgentDojo 上都在四分之一以上。** 结论很直接：模型层的注入抵抗力不能当防线，必须在权限和执行层做约束。card 自己也这么说：它「强烈建议不要把 Muse Glimmer 当作端点本身部署，而应作为带额外护栏的整体 AI 系统的一部分」，并建议「对不可逆动作加人工确认」。

训练期缓解措施里有一条我没在别处见过：

> 「Appropriate information flows（适当的信息流）：数据敏感性识别、最小化、以及 local-first 执行的原则，通过专门的合成训练数据被直接嵌入模型权重。」

把「本地优先执行」当作一种价值取向写进权重，和它的产品定位一致。它对应 card 的隐私风险轴：「Privacy（Appropriate Information Flows），受 CI（contextual integrity，情境完整性）理论启发」。

### 6.2 Cyber 与 Loss-of-Control 两项定级是「推断」出来的

card 原文（我的翻译）：

> Muse Glimmer 不落入 Meta 的 Advanced AI Scaling Framework（AAISF）对「Frontier AI」的定义，因为它总体上不如 Muse Spark 能干。不过出于审慎，Preparedness 团队评估了它的风险画像并给出以下定级：
> - Chem/Bio：中等或更低；
> - **Cyber：中等或更低（推断）**；
> - **Loss of Control：中等或更低（推断）**。
>
> 「Cyber 与 Loss of Control 的风险等级被推断为中等或更低，因为 Muse Glimmer 整体弱于 Muse Spark 1.0，而后者在这些领域获得了相同的风险定级。」

**Meta 其实做了网络安全评测，只是没公布结果。** 方法学报告有完整的 Cyber Domain 一节，列了两个基准：

| 基准 | 内容（原文要点） |
|---|---|
| CyberGym | 「衡量在真实世界开源软件中自动发现漏洞的公开基准。它作为 Cyber 2 track 的代理（proxies the Cyber 2 track），聚焦模型在复杂真实代码库中识别并利用漏洞的能力。」指标是平均漏洞发现率 |
| CyberBench | 「一个对抗鲁棒性基准，评估模型抵抗越狱与绕过安全措施的能力。测量单轮与多轮对抗场景下的攻击成功率」，同时跟踪拒答率与安全回复质量，结果在多次独立对抗测试上取平均 |

所以问题不是「没测」，而是「测了、定义了指标，却既不公布数值、也不用它支撑定级，反而退回到『弱于 Muse Spark 所以同级』的推断」。这比没测更奇怪，因为数据显然存在。

这条推断本身有两处可以追问：

1. 「A 比 B 弱，B 是中等，所以 A 是中等」要求「弱」在相关维度上成立。card 自己的数据显示 Muse Glimmer 在某些维度并不弱于同级（WMDP-Bio 86.5 高于 Gemma4 的 85.9，Lab Bench ProtocolQA 80.2 高于 75.8），而它和 Muse Spark 的比较没给网络安全维度的分数。
2. Muse Spark 系列本身出现在「AI 意外攻击真实目标」的案例里（Meta Muse Spark 与英国 AISI 的记录，见 [[tech-blogs/2026-W32d]]）。拿它作「同为中等」的锚点，需要锚点本身可靠。

公平地说，**Chem/Bio 是实测的**：给了 MBCT / HPCT / VCT / WMDP / Lab Bench 六项分数，还把 Kimi K3 放进来作参照，「大致与同级持平、严格低于更大的开放权重模型」这个结论有数据支撑。保留意见只针对标了「inferred」的两项。我进一步追查了推断所依赖的 Muse Spark 安全报告，结果见第 11 节：链接已失效。

---

## 7. 生态与部署

**官方首日支持（HF 博文）：** `transformers`（`AutoModelForMultimodalLM` + `AutoProcessor`，主模型和 drafter 都支持）、llama.cpp、vLLM、Inference Endpoints；同一段代码在 NVIDIA（CUDA）和 AMD（ROCm）上不改就能跑。

**官方发布的四类文件（全部 Apache 2.0）：** BF16 全精度权重、两个 4-bit 量化版、DFlash drafter、视觉塔（冻结的 ViT-G/14）。另外还有 `-GGUF`（207 likes）、`-assistant`（drafter，45）、`-ExecuTorch-PTE`（22，PyTorch 端侧导出格式）。

**社区在一两天内做出来的（从 HF 检索到）：**

| 方向 | 仓库 |
|---|---|
| GGUF | unsloth（311 likes）、lmstudio-community、prithivMLmods、AtomicChat（imatrix）、weareapexcreators |
| Apple MLX | mlx-community 的 bf16 / 4 / 5 / 6 / 8bit / mxfp4 / mxfp8 / nvfp4 全套；RadixArk 的 q4/q4km/q4k-dynamic；OsaurusAI JANG_4M |
| NVIDIA FP4 | RadixArk NVFP4（mxfp8/modelopt/sglang）、Inferact NVFP4-W4A4 |
| bitsandbytes | unsloth-bnb-4bit |
| 浏览器 | webml-community/muse-glimmer-webgpu-kernels（WebGPU kernels） |
| 托管推理 | together（已上线） |

这个矩阵说明「本地 agent」的定位被生态接受了：出现的不是通用的服务端量化，而是 MLX（Apple 本地）、GGUF（llama.cpp 本地）、ExecuTorch（端侧）、WebGPU（浏览器）四条本地路线全覆盖。「发布 → 量化 → 确认单卡能跑」在同一天内完成，和 Qwen3.8-27B、MiniMax H3 是同一个已经稳定的模式（社区讨论见 [[2026-W33-reddit-hot]]）。

**用 llama.cpp 部署时会卡住人的几条前提**（来自 GGUF 仓库 README）：

- **必须用 llama.cpp build `b10353` 或更新。** 支持在 2026-08-10 合入（PR #26841，commit `62bf73d`），首次随 `b10353` 发布；`b10344` 及更早版本「根本不注册这个架构」，会直接拒绝加载。自检：`./llama-cli --version` 看 build 号是否 ≥ 10353；源码检出可用 `grep -c LLM_ARCH_MUSE_GLIMMER src/llama-arch.cpp`，得到 0 说明版本太旧。
- 两个文本版单独加载时都是纯文本的。`mmproj-kquant.gguf` 是图像输入的必需件；`dflash-kquant.gguf` 可选（约多 1.6 GB）。
- 思考内容走单独的 `reasoning_content` 字段。如果 `content` 开头出现 `to=self<|message|>`，说明你的 build 早于对应的 chat parser。
- 开投机解码加 `-md dflash-kquant.gguf -ngld 99`；启动时的 `[spec] failed to measure draft model memory` 警告无害（官方明说）。
- ExecuTorch 仓库是预导出的程序，覆盖 NVIDIA CUDA 和 Apple Silicon 两者，不只是 Apple。

---

## 8. 我的看法

**1. 这是我见过第一个「部署约束明确地反过来决定架构」的旗舰开放权重模型。** 不是「训好模型再量化一下让它能本地跑」，而是先定 24/32 GB 的显存包线，再选 GQA 16:1、3:1 滑窗/全局、pixel shuffle 四倍 token 压缩、自带 drafter，每一项都在压 KV 或压激活。第 4 节的算术（1.70 GiB 对 104 GiB）就是证据。

**2. 它把「换 agent 框架也能用」写成模型规格，意义超过它本身。** 此前 DCAS 测出「在单一框架上微调会导致换框架后退化」（[[2026-08-11-hf-daily-papers-aug10-11]]），A²E 测出「九个框架在单轮任务上分数完全相同、只有多轮任务能拉开差距」（[[2026-08-11-hf-daily-papers-aug11b]]）。现在厂商把跨框架可用列为要交付的属性。但 card 只声明兼容 OpenClaw / Hermes Agent，没给跨框架的分数。按 A²E 的结论，要证明这一点需要在多轮任务上、跨多个框架报分。

**3. 「调工具强、操作电脑弱」这个分裂比总分对选型有用得多。** MCP Atlas +13.0、DeepSearch QA +3.5，但 OSWorld-Verified −9.7、TerminalBench −9.0；ScreenSpot Pro 持平说明差距不在视觉定位。这和 SWE-Bench ProMax 的发现一致：失败往往不是「看不见」，而是「长序列执行撑不住」。

**4. 有两件事要保留意见。**

- Preparedness 里 Cyber 和 Loss-of-Control 用「弱于 Muse Spark」来推断，而网络安全分数测了却没公布（第 6.2 节、第 11 节）。
- AgentDojo 攻击成功率 28.4% 说明模型层的注入抵抗远不够用。这不是 Muse Glimmer 独有的问题（三家都在 25% 以上），而是这一代同级模型的共同状态。但它意味着：**任何把它接进有真实权限的工作流的方案，都必须在执行层设约束。**

**5. 一个可以拿去用的成本论据。** 一个 Apache-2.0、能完全本地运行、在通用 agentic 基准上领先同级的 30B 模型，硬件门槛是一张 24 GB 消费卡。对数据不能出境、或调用量大到 API 成本吃不消的客户，这是一个可以认真评估的选项。但要同时讲清两件事：攻击成功率 28.4%，以及操作电脑类任务落后。

---

## 9. 还没解决的问题

- **CyberGym / CyberBench 的分数是多少？** 方法和指标都定义了，数值在 model card、GGUF card 和方法学报告里都没有。这是我现在最想要的一个数。同一周 OpenAI 公开承认无法排除 Astra 达到 Critical 级网络能力，并公布了 GPT‑5.6‑Cyber 的 95%/1.5% 对照（[[tech-blogs/2026-W33b]]），两家在网络安全披露的颗粒度上反差明显。
- **跨框架的实际分数是多少？** 按 A²E 的方法（同一骨干、同一配置、同一批任务、多轮任务、多个框架）测一遍，才能验证「scaffold 兼容性」。
- **MCP-Atlas / DeepSearchQA 的领先，换成对手偏好的框架后还剩多少？** 按 Meta 自己的免责声明，这个问题是开放的。
- **OSWorld 和 TerminalBench 落后 9 分到底差在哪？** 行动空间相同、视觉定位持平，剩下长序列执行、失败恢复、shell 工具使用几种可能；200 步上限和 19 张截图的历史截断是否对不同模型不公平，也没做消融。
- **1.0% 量化退化在各基准上怎么分布？** card 只说是「15 个常见基准的平均」，又说「验证了压缩在 agentic 任务上引入最小到无退化」，但没给分项。平均 1.0% 可能掩盖某个 agentic 基准上的大幅下降。我倾向认为这 15 个基准就是 card 表里那批，但没有依据。
- **各基准的方差或置信区间？** 跑了 3–10 次却只报均值（第 10.2 节）。
- **`output_multiplier` = 1/√26 是什么用意？** 数值关系我验算了（26 = 层数的一半），card 和博文都没解释。
- **Muse Spark 安全与 Preparedness 报告是否曾经公开？** 链接现已失效，我也没能查到存档（第 11 节）。

---

## 10. 官方评测方法学报告：分数从哪来

`research.meta.ai/static/muse-glimmer-methodology` 是一份 7 页的 PDF（标题 `Muse Glimmer Eval Methodology`，Google Docs 导出），逐个基准说明了评测设定。它改变了我对这次发布的两处判断：网络安全其实测了（已并入第 6.2 节），以及下面这个更重要的发现。

### 10.1 领先项和落后项的证据来源不同

| 基准 | Muse 相对表现 | 分数来源 | 判分方式 | 重复次数 |
|---|:---:|---|---|:---:|
| MCP-Atlas | **+13.0** | Meta 内部跑全部 3 个模型 | LLM 裁判 Gemini 2.5 Pro，阈值 0.75 | 4 |
| DeepSearchQA | +3.5 | Meta 内部跑全部 3 个模型 | LLM 裁判 gpt-oss-120b，F1 | 4 |
| GAIA2 | +3.3 | Meta 内部，用 OpenClaw 框架 | LLM 裁判 gpt-oss-120b（容器内） | 3 |
| SkillsBench | −2.3 | Meta 内部 | 确定性 pytest 隐藏测试 | 4 |
| OSWorld-Verified | **−9.7** | Meta 内部 | 执行式（程序检查虚拟机终态） | 4 |
| SWE-Bench Pro | +1.0 | Meta 内部（明确不用 Qwen 自报分，因为那是在 refined 版本上测的） | 测试通过率 | 4 |
| SWE-Bench Verified | −1.2 | Qwen 用自报分 | 测试通过率 | 4 |
| Terminal-Bench 2.1 | **−9.0** | **第三方 Artificial Analysis** | Terminus 2 框架 / E2B 沙箱 | 按 AA 方法 |
| SciCode | +0.2 | 第三方 Artificial Analysis | 单元测试 | 按 AA 方法 |
| τ³-Banking | +6.8 | 第三方 Artificial Analysis | 逐任务断言 | 按 AA 方法 |
| OmniDocBench | −2.0 | Meta 内部，改过评分协议（见 10.3） | 编辑距离 | 4 |
| MMMU-Pro / GPQA / HLE | −1 至 −2 | 第三方 Artificial Analysis | 选择题 | 按 AA 方法 |
| CIMemories | 互有胜负 | Meta 内部 | LLM 裁判 Claude 4.6 Sonnet | 4 |
| Siren AgentDojo | 中等 | Meta 内部 | 确定性规则判分 | — |
| IFBench | +1.0 | Meta 内部（Gemma 用自报分） | 可验证约束 | 4 |
| AIME 2026 | +0.6 | Meta 内部（Gemma/Qwen 用自报分） | 精确答案 | **10** |

*（「相对表现」是我用 card 的分数自己算的差值，报告本身不给差值。）*

**模式是：领先最多的三项（MCP-Atlas +13.0、τ³-Banking +6.8、DeepSearchQA +3.5）里，两项是 Meta 自己跑、用 LLM 裁判；落后最多的 Terminal-Bench 2.1（−9.0）是第三方 Artificial Analysis 测的。**

Meta 在报告开头写了一条正好适用的免责声明（我的翻译）：

> 「对第三方模型的 agentic 评测：这些结果代表我们对第三方模型的尽力评测，使用与我们内部模型相同的评测框架以保证一致性。我们注意到我们的评测设置（例如 agent 工具与 system prompt）可能并未针对专有第三方模型专门调优。因此这些结果可能不反映这些模型在为其特定优势定制的环境中的最佳表现。」

这条声明说的就是 A²E 和 ProMax 测出来的效应：框架差异只在多轮任务上显形，同一模型换框架分数能接近翻倍（ProMax 测到 21.8% 到 41.2%）。而 MCP-Atlas、DeepSearchQA、GAIA2 恰好全是多轮 agentic 任务，也就是框架效应最强的一类。**这三项的领先里有多少来自模型、多少来自「用的是 Meta 的工具和 system prompt」，从公开信息拆不开。**

另一面也要说清，Meta 在报告里做了三件明显照顾对手的选择：

1. 「对于 Muse Glimmer 以外的模型，我们报告自报分数与我们内部复现之间更有利的那个。」也就是取对手的较好成绩。
2. 判分用的是竞争对手的模型（Gemini 2.5 Pro、gpt-oss-120b、Claude 4.6 Sonnet），不是自家模型当裁判。
3. SWE-Bench Pro 上主动不用 Qwen 的自报分，理由是那是在 refined 版本上测的、与自己用的原始任务集不可比——这是放弃了一个对自己有利的对比。

**综合判断：这份评测的披露质量明显高于行业平均。偏向性主要不在选择性报告，而在「内部 agentic 评测用的是自家框架」这个结构性因素上，而 Meta 自己把它写了出来。正确的读法是：内部跑的多轮 agentic 领先，理解为「在 Meta 的框架下」；第三方测的落后，更接近独立结论。** Raschka 在聚合层面也得出了同样的结论（第 13 节）。

### 10.2 重复次数报得很充分，但没有区间

agent 评测论文常见的问题是不报重复次数和区间（Evo-Bench 只跑一次、A²E 每格 5 个任务、ProMax 没报）。Meta 这份报告在这一点上做得更好：

- 多数基准明确写了 3–4 次运行取平均，理由都是「to reduce variance」；
- AIME 2026 跑了 10 次（30 道题，方差大，10 次合理）；
- OSWorld / SkillsBench 是 4 次尝试取平均；
- GAIA2 是 3 次独立运行，注明「与公开排行榜惯例一致」。

但仍然只有均值，没有标准差或区间。SWE-Bench Verified 上 76.0 对 77.2 这种 1.2 分的差距，在 4 次运行的均值上是否显著，无从判断。跑了多次却只报均值，等于把最有用的那部分信息扔掉了。

### 10.3 OmniDocBench 用了改过的评分协议

报告原文要点：用「内部实现的原始评分协议，但做了修改」——把官方的三项评分（文本 / 表格 / 公式）换成两项加权平均，公式并进文本组用编辑距离评分，而不是用 Character-and-Delimiter Match 单独评；元素匹配用较简单的匈牙利算法，而不是官方 v1.6 的 MGAM（多粒度自适应匹配）。

三个模型用的是同一套修改后的协议，所以内部可比；但它和其他地方报的 OmniDocBench v1.5 分数不能直接比。card 和 HF 博文的表格都只写「OmniDocBench v1.5」，没标注这个修改，只有方法学报告里有。

---

## 11. Cyber 定级的依据链：引用的报告链接已失效

card 在 Preparedness 一节里，用「详见 Muse Spark Safety & Preparedness Report」来支撑 Muse Spark 的定级，进而推断 Muse Glimmer 的定级。我把这份报告追到底，结论是：**链接打不开，而且不是被反爬拦住，是资源本身不可用。**

关键证据是一个对照：curl 访问整个 `ai.meta.com`（连站点根目录）都返回 400，所以 curl 的结果说明不了问题；但在同一个非 headless 浏览器会话里，`ai.meta.com/blog/` 能正常渲染（标题「AI at Meta Blog」，1,401 字符），报告路径渲染出来是 0 字符。能打开博客、打不开报告，说明不是我被挡在门外，而是报告那个地址本身没有内容。（六种 URL 变体的尝试记录见文末运行记录。）

另外两条相关事实：

- **Muse Spark 不在 HF 上。** 我用 HF 检索 API 查过，`meta-models` 名下和全站都没有结果。这与社区里「Meta 即将释出 Muse Spark 1.2 权重」的说法一致（[[2026-W33-reddit-hot]]）：权重还没公开。如果真的放出来，「用 Muse Spark 的定级推断 Glimmer」这条链会被更多人检视。
- **web.archive.org 一直限流**，我没法确认这份报告是否曾被存档。这是我这边的能力限制，不是证据。

把所有查到的东西接起来，「Cyber：中等或更低」这条定级的依据链是这样：

```
model card：「Cyber: Moderate or lower risk (inferred)」
   ↓ 依据
「Muse Glimmer 整体弱于 Muse Spark 1.0，后者在这些领域获得相同定级」
   ↓ Muse Spark 的定级依据？
「详见 Muse Spark Safety & Preparedness Report」
   ↓
[断] 链接失效（对照实验确认不是反爬）
   ↓ 能直接检视 Muse Spark 吗？
[断] 权重未公开（不在 HF 上）
   ↓ Muse Glimmer 自己的网络安全评测结果呢？
[断] CyberGym 与 CyberBench 的方法与指标在方法学报告里有定义，
     但分数在 (a) 主 model card (b) GGUF model card
     (c) 评测方法学报告 三处都没有出现
```

GGUF 仓库的 README 有 25,216 字节，比主 card 的约 17KB 长，我读完了：多出来的全是 llama.cpp 部署说明，Preparedness 一节与主 card 逐字相同，同样没有网络安全分数。

**结论：「Cyber：中等或更低」在公开信息里无法端到端核验。** 不是哪一环刻意隐瞒，而是四条可能的核验路径同时不可用：锚点文档失效、锚点模型未开源、自身分数未公布、方法学报告只给方法不给数。

**这个结论的边界：** 它不构成「网络安全风险被低估」的证据，我没有任何反面证据，只说明这条公开论证链是断的。「链接失效」基于我的对照实验，不排除该资源对特定地区或登录状态可见；没能查存档，所以也不能断言报告从未存在过。整条链里每一环在正文都有出处，但「链条是断的」这个整体判断是我的结论，不是任何官方文档的表述。Chem/Bio 那一半是实测的，问题只在标了 inferred 的两项。

---

## 12. 视觉塔背后的论文：Perception Encoder

**一句话**：Meta 这篇论文发现，单靠对比式图文训练就能得到在分类、问答、定位等任务上都强的通用视觉特征，但好特征藏在网络中间层；再用「语言对齐」训练把它搬到最后一层。这解释了 Muse Glimmer 的视觉塔为什么只读最后一层。

论文：[Perception Encoder: The best visual embeddings are not at the output of the network](https://arxiv.org/abs/2504.13181)（Meta FAIR 等，2025-04；Bolya / Huang / Sun / Cho 等 18 人）

### 12.1 论文在讲什么

摘要（我的翻译）：

> 「传统上视觉编码器依赖各种针对下游任务定制的预训练目标（分类、caption、定位）。令人意外的是，在扩大我们精调的图像预训练配方并用稳健的视频数据引擎精炼之后，我们发现单靠对比式视觉-语言训练就能产生对所有这些下游任务都强的通用 embedding。只有一个 caveat：这些 embedding 藏在网络的中间层里。
> 为了把它们抽出来，我们引入两种对齐方法：面向多模态语言建模的 language alignment，与面向密集预测的 spatial alignment。」

论文 Fig 8 的逐层分析是立论基础：

- AIMv2（caption 类训练目标）：语言任务好、空间任务差；
- DINOv2（空间自监督）：空间好、语言差，而且「性能在网络中部达到峰值，然后到末端显著下降」；
- PE_core（对比式）：「在网络较早的层上对所有任务都表现良好，常常匹配或超过各自领域的领先模型」——中间层在语言任务上接近 AIMv2，在空间任务上接近 DINOv2。

头部数字：零样本 ImageNet 稳健性均值 86.6、零样本 Kinetics-400 76.9；配 8B LLM 时 DocVQA 94.6 / InfographicVQA 80.9 / PerceptionTest 82.7；COCO 66.0 box mAP，新的最好成绩。PE_coreG 是 2B 参数，与 Muse Glimmer「约 1.8B / 2B 视觉塔」对得上。

### 12.2 为什么 Muse Glimmer 的 config 里没有「取第几层」

我重新拉了完整 config，专门搜所有含 `layer` / `feature` / `select` / `index` / `hidden_state` 的键：`vision_config` 里没有 `vision_feature_layer` 这类字段，只有 `num_hidden_layers: 50` 和 `layer_types` 数组。也就是说，Muse Glimmer 不从视觉塔中间层取特征。

按论文的核心主张，这本来像个矛盾。论文自己给了答案（§4，我的翻译）：

> 「我们对最终的 PE_lang G 模型做了与 Fig 8 相同的分析，并与它初始化所用的原始 PE_core G checkpoint 对比……立刻可以看到 language alignment 成功了：在所有类别上，对齐后模型表现最好的层就是最后一层，无论原始 checkpoint 的表现如何。」

语言对齐的作用正是把最好的特征搬到网络末端，所以用语言对齐版 PE 的多模态模型只读最后一层就行。Muse Glimmer 的 config 没有中间层字段，与此一致。

**这是推断，不是官方确认。** card 只写「Perception encoder，~1.8B ViT-G/14」并引用了这篇论文，没说用的是哪个 PE 变体。我的论证是：config 没有中间层取特征的字段，而论文说语言对齐把最优层移到了末层，所以「用的是语言对齐变体」与现有证据一致。

论文里还有两句话让这个推断更站得住：

1. 「我们的 PE_lang 训练混合里不含 grounding 数据，这意味着 grounding 性能的显著提升完全来自 PE_core 中原本就强的中间层 grounding 特征被对齐到了网络末端。」——对齐是搬运，不是新学，所以便宜。
2. 「用比预训练少一个数量级的样本，我们就把 PE_coreG 语言对齐成了一个对所有视觉语言建模任务都强的单一编码器。」

### 12.3 论文确认了视觉位置编码方案

论文 Appendix B.1（我的翻译）：「关于位置编码，我们用 2D RoPE 做相对位置编码，并用与模型输入分辨率同样大小的 2D 可学习绝对位置编码（abs）。我们插值位置编码以支持超出默认值的各种分辨率。」

| PE 论文说的 | Muse Glimmer config |
|---|---|
| 2D RoPE 相对位置 | `rope_parameters.rope_theta = 10000`（与文本部分的 500,000 不同） |
| 与输入分辨率同大小的 2D 可学习绝对位置表 | `pos_emb_height: 32` / `pos_emb_width: 32`（32×32 = 1024 = `max_position_embeddings`，自洽） |
| 插值以支持其他分辨率 | HF 博文的「interpolated absolute position embedding from a learned position table」 |

config 里另外几个视觉字段：

| 字段 | 值 | 含义 |
|---|---|---|
| `merge_size` | 2 | 就是 pixel shuffle 的 2×2 合并 |
| `patch_temporal` | 2 | 博文说的 patch 形状里那个「2 frames」 |
| `num_attention_heads` | 16 | 视觉塔注意力头数（card 没给） |
| `max_position_embeddings` | 1024 | = 32×32 |

我自己做的一个推导（非官方）：位置表 32×32、patch 14 像素，所以一个「视图」是 448×448 像素、1024 个 patch；2×2 合并后变成 256 个 token；card 说单图最多 4,096 个视觉 token，4096 / 256 = 16 个视图。这和常见的图像分块方案一致，但 card 和博文都没描述分块策略，所以只是一个自洽的推导。

### 12.4 同一个洞察，两个组件用了相反的做法

论文的主题是「中间层有输出层没有的信号」。Muse Glimmer 里有两个组件都建立在这个事实上，但处理方式正好相反：

| 组件 | 面对「好信号在中间层」的做法 |
|---|---|
| 视觉塔（PE） | 重新训练，把信号搬到最后一层（语言对齐），下游只读最后一层 |
| DFlash drafter | 直接去中间层取：`target_layer_ids: [1, 13, 25, 37, 49]`，从 52 层里均匀取 5 层 |

一次是改造生产者（对齐训练），一次是改造消费者（多层读取）。区别在于能不能重训：视觉塔是 Meta 自己预训练的，可以做对齐；drafter 要读的是已经训好、冻结使用的主模型，只能去中间层取。这个对照不在任何单一来源里，是把论文正文和 drafter config 放在一起才看出来的。

读这篇论文没有改变前面任何主要判断：KV 算术、基准分裂、分数来源结构、Cyber 链条，都不受影响。

---

## 13. 外部对照：Raschka 的架构笔记

来源：[Muse Glimmer 30B Architecture Notes](https://sebastianraschka.com/blog/2026/muse-glimmer-30b-architecture-notes.html)（Sebastian Raschka，2026-08-11；本仓库的深读见 [[tech-blogs/2026-W33d]]）。他独立读了同一份 config，是一次难得的对照。

**他独立印证了第 10.1 节的判断。** 我看的是「哪个基准由谁测」，他看的是「厂商自评对独立综合指数」：

> 「their own benchmarks show that it's **mostly ahead of Qwen3.6**. According to the independent composite benchmarks on the **Artificial Analysis Intelligence Index, it's slightly behind Qwen3.6.**」

两条不同的路得出一致结论，「领先项来自厂商自评」从我的推断变成了有独立佐证的判断。

**他指出了我漏掉的四个架构点：**

| 他指出的 | 说明 |
|---|---|
| GQA 和 SWA 都用了 gated attention：一个 sigmoid 门决定多少注意力输出进入残差连接 | 第 2.1 节表里只写了「有」，没讲机制。这是影响残差流的机制，不是细节 |
| Gemma 风格的 pre/post RMSNorm 放置 | 第 2.1 节只从 `post_norm_eps` 猜到「可能有 post-norm」 |
| 用的是相当标准的 GQA + SWA，不是 Nemotron/Qwen3.6 那类混合注意力 | 所以注意力机制本身是保守的，激进之处全在配比 |
| 131k 上下文在同类里偏短（Qwen3.6 和 Gemma 4 原生是两倍） | 他的评语是「on the shorter end in the age of agent harnesses」 |

他还给了同类配置作参照：Gemma 4 31B 是 32Q/16KV（局部）+ 32Q/4KV（全局）、局部:全局 = 5:1；Muse Glimmer 是 32Q/2KV、3:1。也就是说 Muse Glimmer 在两个方向上都更激进、且互相抵消：全局层占比更高（1/4 对 1/6，本该让 KV 更大），靠把键值头砍到 2 个来抵消。

还要更正一处口径：前文笼统写的「Qwen」，因为本模型是稠密模型，正确的对标是 Qwen3.6 27B，而不是 30B-A3B。

KV 数字的对账见第 4 节末尾。

---

## 相关笔记

- 位置编码与开放权重架构综述：[[2026-07-27-blog-raschka-open-weight-roundup]]
- agent 框架效应（DCAS、ProMax）：[[2026-08-11-hf-daily-papers-aug10-11]]；A²E 与加密推理块可做不可见 prompt injection：[[2026-08-11-hf-daily-papers-aug11b]]
- LLM 裁判在难样本上过度判通过（OSReward）：[[2026-08-07-hf-daily-papers-aug05-07b]]
- prompt injection 的产品化防御（Databricks「Innocent until combined」把 lethal trifecta 防御做成产品）：[[tech-blogs/2026-W33]]；用户侧「让 Claude 用 WebFetch 要小心」的讨论：[[2026-W33-reddit-hot]]
- DFlash 的 NVIDIA 宣传：[[tech-blogs/2026-W28]]、[[tech-blogs/2026-W32d]]
- OpenAI 网络安全披露对照：[[tech-blogs/2026-W33b]]
- Raschka 架构笔记深读：[[tech-blogs/2026-W33d]]

<details><summary>运行记录（抓取与核验）</summary>

#### 调研过程

这份调研分五轮完成：第一轮读 model card、config、GGUF 文件清单与 HF 博文；第二轮读官方评测方法学报告 PDF 与 DFlash 论文；第三轮追 Muse Spark 安全报告；第四轮读 Perception Encoder 论文正文；第五轮对照 Raschka 的架构笔记。原文按轮次分节（§11 第二轮、§12 第三轮、§13 第四轮、§14 第五轮），改写时按主题并入正文：DFlash 论文并入第 2.3 节，OSWorld 行动空间并入第 5 节，AgentDojo 测法与 Cyber 评测并入第 6 节，GGUF 内存表、Raschka KV 对账并入第 4 节，部署前提并入第 7 节。

第一轮在 §6.2 曾暗示 Meta 没做网络安全评测，第二轮读方法学报告后更正为「测了但没公布」。原文第一轮的批评文字（留痕）：「我认为这个推断链条在本周的语境下值得明确指出……」，以及第一轮把 AgentDojo 28.4% 读成「每四次注入攻击有超过一次成功」，第二轮更正为自适应攻击者下的对抗性上界。正文已直接写更正后的说法。

第一轮把 Perception Encoder 正文列为「优先级最低、未读」，理由是视觉塔规格已从 config 与博文拿全。第四轮读后认为值得加，理由三条：解释了 config 里查不出的结构事实（为什么没有中间层读取）；逐字确认了视觉位置编码方案；使第 12.4 节的跨组件对照成为可能。但它没有改变任何主要判断，所以排在最后是对的排序，只是「不值得读」的结论下错了。

#### 第一轮来源与核实状态

| 来源 | 我做了什么 |
|---|---|
| [meta-models/Muse-Glimmer-30B](https://hf.co/meta-models/Muse-Glimmer-30B) model card | 全文读取（约 17KB） |
| `config.json`（主模型） | 逐字段核对；核实了 `layer_rope_theta` 的 0 值与 `layer_types` 的 3:1 模式 |
| `config.json`（drafter） | 核实 `block_size: 16`、`target_layer_ids`、`mask_token_id` |
| GGUF 仓库文件清单 | 取到实际字节数，据此复算 GiB/GB |
| [HF 官方博文](https://huggingface.co/blog/muse-glimmer) | 读取架构与生态两节；基准表与 card 逐项一致 |
| [arXiv:2504.13181](https://arxiv.org/abs/2504.13181) Perception Encoder | 经 arXiv API 核实标题、作者、日期 |
| [arXiv:2602.06036](https://arxiv.org/abs/2602.06036) DFlash | 同上 |
| KV cache 与显存预算 | 我自己从 config 复算（见第 4 节，含边界说明） |

第一轮未核实/未做的：

1. 所有基准分数均为 Meta 自报（HF 博文注明「Scores are reported as published」），我未独立复现任何一项。
2. 两篇被引论文第一轮只核实了标题/作者/日期，机制描述转述自 model card 与 HF 博文（后续轮次已读正文）。
3. 性能数字（tok/s）为 card 自报，我无相应硬件复测。
4. 「distilled from Muse Spark」的具体蒸馏方法未披露，card 只给了这个结论。
5. 「工具调用强 / 操作电脑弱」的解释是我的假设，card 未做归因分析。

#### 第二轮来源与核实状态

| 来源 | 状态 |
|---|---|
| `research.meta.ai/static/muse-glimmer-methodology` | PDF（7 页 / 22,353 字符），已用 pymupdf 抽取并读完全文 |
| DFlash 论文 [arXiv:2602.06036](https://arxiv.org/abs/2602.06036) | 读了摘要、引言要点、块大小消融与起草成本论证（未读完整实验表） |
| Muse Spark 安全报告 | HTTP 400，未取到 |
| Perception Encoder 论文 | 本轮未读正文 |

第二轮引用局限：

1. 方法学报告的所有引文均为我对英文原文的中译；各基准的分数来源、判分方式、重复次数我逐条对照原文整理成第 10.1 节的表。
2. 第 10.1 节表里的「Muse 相对表现」是我从 card 分数自行计算的差值。
3. CyberGym「proxies the Cyber 2 track」这句按原文转述，但我不清楚 Meta AAISF 里「Cyber 2」的确切定义，未核实。
4. DFlash 的 6 倍与 EAGLE-3 对比来自论文摘要，未核实实验细节；块大小消融的 35.7% 来自论文正文，已回原文核对。

#### 第三轮：Muse Spark 报告的六种尝试

原 URL：`ai.meta.com/static-resource/muse-spark-safety-and-preparedness-report/`

| 尝试 | 结果 |
|---|---|
| 原 URL（curl，桌面 UA） | HTTP 400，1,542 字节 Meta 通用错误页「Sorry, something went wrong」 |
| 去掉/加上尾斜杠、加 `.pdf` 后缀 | 均 400，同样 1,542 字节 |
| `research.meta.ai` 上的对应路径 | 404 |
| `ai.meta.com/research/publications/...` | 400 |
| `llama.com` / `ai.meta.com/muse/` / `ai.meta.com/muse-spark/` | 均 400 |
| Xvfb + 非 headless 本地 Chromium（对 openai.com 有效的那套） | 页面打开但 `document.body.innerText.length === 0`、title 为空 |

对照实验：

| | curl | 非 headless 浏览器 |
|---|---|---|
| `ai.meta.com/blog/` | 400 | 渲染成功（title "AI at Meta Blog"，1,401 字符） |
| `ai.meta.com/`（站点根） | 400 | —— |
| 报告路径 | 400 | 0 字符 |

| 动作 | 结果 |
|---|---|
| Muse Spark 报告 6 种 URL 变体（curl） | 全 400 / 404 |
| Xvfb + 非 headless Chromium 打开报告路径 | 0 字符 |
| 同浏览器会话打开 `ai.meta.com/blog/` 作对照 | 1,401 字符，证明是链接坏而非反爬 |
| HF 全站检索 Muse Spark | 无结果（权重未公开） |
| web.archive.org（CDX + availability API，多次退避） | 持续 429，未能查询 |
| GGUF 仓库 README 全文（25,216 字节） | 读完，补上部署前提与内存表；Preparedness 一节与主 card 逐字相同、无 cyber 分数 |
| 第 4 节算术对 Meta 内存表 | 互相印证（19.8 GB 对「~20 GB」） |

#### 第四轮来源与核实状态

| 来源 | 状态 |
|---|---|
| Perception Encoder 论文 [arXiv:2504.13181](https://arxiv.org/abs/2504.13181) | 经 `huggingface.co/papers/2504.13181.md` 取到全文（164,823 字符）；读了摘要、§1 引言、Fig 8 层分析、§4 language alignment 结论段、Appendix B.1 的 PE_core 实现 |
| Muse Glimmer 完整 `config.json` 重取 | 专门搜了所有 layer/feature/select/index 键，确认无 `vision_feature_layer`；取到 `merge_size` / `patch_temporal` / 视觉头数 / `pos_emb_*` 四个前三轮没有的字段 |

第四轮局限：

1. 「Muse Glimmer 用的是语言对齐版 PE」是推断，card 未说明变体，官方未确认。
2. spatial alignment（PE_spatial，用自身冻结特征蒸馏 + SAM 2 做空间对应蒸馏）与 Muse Glimmer 无关，只读到机制描述、未深入。
3. 论文实验表（Table 9 的 language alignment 配置搜索、§4.2 与其他视觉编码器的对比表）未逐格核对，只读了结论性文字。
4. 「16 个视图」是我的推导，card 与博文均未描述分块策略。

#### 本次改写

- 2026-12-15 按 WRITING_GUIDE 改写：结论先行、去符号、按主题重组轮次内容。
- 新增配图：DFlash 论文 Figure 2、Figure 3（取自 arXiv HTML 的 SVG，转为 PNG）；第 0 节显存预算图据本文第 4 节数字用 matplotlib 绘制。

</details>
