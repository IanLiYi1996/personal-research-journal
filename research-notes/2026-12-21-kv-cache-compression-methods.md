# KV cache 的 16 条压缩路线：省显存、提吞吐和保住记忆不是一回事

- **Date:** 2026-12-21
- **Tags:** #llm-inference #kv-cache #quantization #long-context #agent
- **阅读起点：** Turing Post，2026-12-20，*16 KV Cache Compression Methods for Long-Context LLMs (2019–2026)*。原文地址见文末 [TP]。

**一句话：** KV cache 压缩不只有“把数值变成低精度”；它还可以减少独立的头、层和历史条目，但省下多少显存、能否加速、会不会丢掉关键上下文，必须分别验证。

先记住四件事：

- **先问压缩哪一维，再比较方法。** 有的少存注意力头，有的少存重复层，有的少留历史，量化或编码则少用字节。[MQA][GQA][CLA][YOCO]
- **架构能力和部署插件不是一回事。** MLA、YOCO、DeepSeek-V4 的压缩注意力是模型设计，不能给任意检查点加一个开关就获得。[MLA][YOCO][V4]
- **论文中的保留预算，不一定已经变成实际显存收益。** KV² 当前用 mask（掩码）模拟淘汰；Healing 的高压缩档包含尚未实际打包的低位宽容量计算。[KV2][HEAL]
- **最终应该比较“满足质量与延迟要求时的有效吞吐”。** 单请求延迟、峰值吞吐、首 token 时间和检索质量，不能合成一个“快了多少倍”的数字。

## 1. KV cache 存什么，为什么会越来越大？

自回归模型读入文本时，会为注意力计算产生 key 和 value 向量，即 K、V。把它们留下来，生成下一个 token 时便不必重新计算所有历史状态。这些中间状态就是 KV cache；它不是模型权重，也不是原始文本的压缩文件。[MQA][GQA]

**Prefill（预填充）**处理输入并建立缓存；**decode（解码）**逐个生成新 token，并读取所需的历史状态。某些方法主要减少前者的计算，另一些减少后者的读取或驻留显存，收益不能直接互换。[LOOP][V4]

对各层形状相同、K/V 维度和精度相同的普通 MHA/GQA 模型，可以先用这个式子估算：

```text
KV 字节数 ≈ 2 × B × T × L × Hkv × d × b

2   = K 和 V 两份
B   = 并发序列数
T   = 每条序列缓存的 token 数
L   = 独立存储 KV 的层数
Hkv = 每层 KV 头数，不是 query 头数
d   = 每个头的维度
b   = 每个数值的字节数
```

例如，假设 32 层、8 个 KV 头、头维度 128，使用 BF16（16 位浮点，每数两字节），缓存 131,072 个 token。单条序列的 KV 数据约为 **16 GiB**；8 条独立序列约为 128 GiB。这是条件计算，不是某个实际模型的测量。

把 BF16 换成一字节格式，理论数据载荷可以减半。但量化比例还要计入 scale（量化尺度）、异常值、对齐和临时缓冲区；实际分配显存不一定减半。MLA、跨层共享和混合注意力模型则应按各类缓存分别计算，不能直接照套上式。[MLA][VLLM-Q]

## 2. 16 项方法，可以按四组来理解

下面保留原文的 16 个方法条目，但按工程作用重新排列。表中的机制以原始论文或官方代码核对；具体实现限制见后文及来源备忘录。

### A. 从模型设计上，少存重复的状态

| 方法 | 改了什么 | 最重要的边界 |
|---|---|---|
| **MQA**，2019 | 同一层所有 query 头共享一组 K/V | 减少 KV 头数；不是把已有 MHA 缓存直接合并就能保持原模型行为。[MQA] |
| **GQA**，2023 | query 头分组，组内共享 K/V | 在 MHA 和 MQA 之间选取容量；原论文的检查点转换还配合额外训练。[GQA] |
| **MLA**，2024 | 保存低维的联合 KV latent（潜变量），另保留位置相关 key | 改变缓存表示与注意力计算，需要模型和后端共同支持。[MLA] |
| **CLA**，2024 | 邻近层读取同一份 KV | 减少独立存储层数，但每层仍可能重新读取这份数据，不能据容量比例推算速度。[CLA] |
| **YOCO / Universal YOCO**，2024 / 2026 | 下部 decoder 建立全局 KV，上部各层共享；后者把重复计算限制在下部 | 共享的是全局缓存；下部仍有局部或循环状态，不是整个模型只剩一份、且大小不随输入增长的缓存。[YOCO][YOCO-U] |

![GQA 原论文的 MHA、GQA 与 MQA 对照图](2026-07-20-flash-attention-efficient-attention/gqa-mha-gqa-mqa.png)

*这张图看什么：蓝色 query 头可以保持多个，但实际保存的 K/V 头数不同。GQA 的省内存来自减少独立 K/V，而不是少生成几个 query。图为 GQA 原论文 Fig. 2，复用 journal 已有资产。[GQA]*

这组方法决定了模型的“缓存底座”。如果模型已经采用 GQA，就不能再次用 MHA 到 GQA 的理想比例，计算一次额外收益。

### B. 改变写入缓存的历史或表示

| 方法 | 核心思路 | 使用条件与代价 |
|---|---|---|
| **CSA + HCA**，2026 | DeepSeek-V4 保留近期窗口；CSA 压缩旧历史后稀疏选择，HCA 更重压缩后读取全部压缩条目 | 内建模型架构；“少存条目”和“少读条目”是两个环节。[V4] |
| **LoopExit**，2026 | 循环模型的大部分提示词在循环中点停止，后半程复用中点缓存 | 面向经过相应训练的循环模型；生成 token 仍运行完整轮次，主要改善预填充。[LOOP] |
| **Healing**，2026 | 每 16 层一组，分别用共享 key/value latent 表示各层状态，再通过映射恢复计算 | 冻结基础模型，但要训练压缩与恢复映射；重建计算可能拖慢生成。[HEAL] |

**CSA 与 HCA 不是同义词。** 在 DeepSeek-V4 中，CSA 是 *Compressed Sparse Attention*，HCA 是 *Heavily Compressed Attention*。HCA 在压缩后不做稀疏选择，也不表示“跨层共享”。[V4]

论文报告：百万 token 场景下，V4-Pro 的 KV 约为 V3.2 的 10%。这是模型整体设计及存储精度共同作用的比较，不能单独归功于索引选择器，也不表示任意模型接入同样的选择器就省 90%。[V4]

### C. 决定哪些历史条目不再保留

| 方法 | 什么时候决定丢什么 | 丢掉之后怎样？ |
|---|---|---|
| **StreamingLLM**，2023 | 保留开头的注意力汇点（吸收部分注意力权重的位置）和近期窗口 | 可持续处理输入，但不能直接回看已丢弃的中间历史；“流式运行很久”不等于“记住全部历史”。[STREAM] |
| **KV-Cheese**，2026 | 训练小型控制器，根据过程和已删除内容，在线淘汰 KV | 结合运行时回收物理槽位；可能引发重新调查或更多模型轮次。[CHEESE] |
| **KV²**，2026 | 先评分，再挑少量 token 作为探针重处理，用探针注意力决定保留哪些 KV | 为后续未知问题复用缓存而设计；当前实现仍以 mask 模拟淘汰，未物理压紧。[KV2] |

这组方法的关键不是“哪些 token 看起来不重要”，而是**未来还会不会需要这些状态**。摘要任务、反复查询同一文档和执行长程编码任务，不能默认使用同一个保留策略。

### D. 保留位置，但用更紧凑的数值或编码存储

| 方法 | 表示怎样变小 | 需要区分什么 |
|---|---|---|
| **SealKV**，2026 | 按块去除共有偏移并进行低位宽编码，在注意力计算内核中重建 | 编码与内核一起设计；高并发吞吐收益不能替代单请求测速。[SEALKV] |
| **KVSeal**，2026 | 用定长码紧凑表示 BF16 的常见指数，另存异常值 | 无损还原原始数值，但需要离线校准；与名称相近的 SealKV 不同。[KVSEAL] |
| **TurboQuant**，2025 | 随机旋转后进行低位宽量化，可配合注意力分数误差修正 | 无需数据集校准，但仍有数值近似；能否加速取决于实现与硬件。[TURBO] |
| **PRO-KV**，2026 | 在量化前减掉 key 的共有偏移，计算注意力时补回贡献 | 改善已有量化器的输入条件，不是另造一种缓存格式。[PRO] |
| **DEFECT**，2026 | 对 RoPE（旋转位置编码）的坐标对联合量化，依据敏感度分配位宽 | 冻结模型权重，但要离线学习码本；保留所有位置也可能损失检索质量。[DEFECT] |

“免训练”还需要进一步区分：无需更新模型权重，不代表无需校准、没有每个请求的预处理，或不存在新计算内核的工程成本。

DEFECT 是这种取舍的一个例子：论文在 A800 工作负载上测得 KV 存储压缩 7.33×，不是整卡显存压缩；三个模型在 RULER（长上下文基准）的三长度平均分，相对 BF16 仍下降约 2.2–3.6 分。没有删掉 token，不代表检索能力毫无变化。[DEFECT]

## 3. 五个最容易误读的结果

### SealKV：峰值吞吐 3.44×，不表示一个请求也快 3.44×

单张 H100、Qwen3-8B、64K 上下文下，论文的 2-bit SealKV plugin 达到 BF16 的 3.44× 峰值 decode 吞吐。这是各自可容纳批量范围内的峰值比较，不是相同 batch 的比较。[SEALKV]

同表中 batch=1 的吞吐只有 BF16 的 0.93×。两项计时都排除 prefill，但包含在线压缩。它说明低位宽可能通过容纳更多并发，提升总吞吐，同时让单个请求略慢。[SEALKV]

名称相近的 **KVSeal 是另一条路线**：以定长指数码无损还原 BF16，报告约 1.3× 驻留 KV 压缩。其最高 1.19× 完整 decode 加速来自四卡流水并行实验，不能与 SealKV 的单 H100 数字横向排名。无损承诺也只针对还原后的缓存位串，不保证更换融合 kernel 后的生成文本逐位相同。[KVSEAL]

### KV²：2% 保留预算，不等于显存已经减少 98%

在 Qwen3-8B、16K RULER、2% 名义预算下，KV² 得到 62.19 分，最佳压缩对照为 18.94，确实相差 43.25 分。但全缓存是 93.01 分，不能称作接近无损。[KV2]

更重要的是，论文实现用逐头 mask 表达保留集合。其 124K 示例仍驻留完整的 15.14 GiB 缓存，另外增加 mask 元数据。它证明了选择策略的质量优势，**没有在这个实现中兑现相应的物理显存压缩**。[KV2]

### Healing：容量口径、质量档位与测速档位要分开

论文在约 47× 的容量计算口径下，三个模型平均保留约 96.9% 的 LongBench（长上下文任务基准）相对分数。这里不是“准确率为 97%”；高压缩比例还包含低位宽 latent 的字节计算。[HEAL]

当前代码把相应低位宽 latent 放在 16-bit 容器中，尚未按该位宽实际打包。另报的生成耗时增加 1.6–2.3 倍，来自另一档配置。不能把它们拼成“实测 47× 显存压缩，只慢这么多”的单条结论。[HEAL]

### KV-Cheese：任务最后通过，不代表过程没有代价

在 Qwen3.8-27B、642 个 SWE-Bench Pro V2 任务上，论文报告驱逐约 59% KV 后，通过率从全缓存的 91.6% 变为 92.2%，作者没有把这点差异当作显著提升。[CHEESE]

同一比较中，模型轮次增加约 4.7%，累计逻辑输入增加约 20.8%；工具调用次数反而略少。因此，更准确的结论是“最终通过率接近，但过程成本发生变化”，而不是“无损淘汰六成、工作量完全不变”。[CHEESE]

### LoopExit：128K 的首 token，和 4K 的 decode 是两组实验

两个大型 MoE（混合专家模型）在 128K 单请求下，首 token 时间分别从 13.88 秒降到 7.18 秒、14.42 秒降到 7.52 秒。条件包括 4 张 GPU、张量并行度为 4（TP=4）、BF16。[LOOP]

“decode 基本不变”则来自 4K、batch=64 的另一组测量。两项结果各自有意义，但不能合并成“在 128K 下，所有阶段都已验证同样表现”。[LOOP]

## 4. 压缩之外，还有三类经常被混在一起的优化

**PagedAttention 主要解决如何分配缓存。** 分页减少连续预留、碎片和复制浪费；它并不自动把每个独立 KV 数值压成更少位。vLLM 当前文档还明确提醒：原始 PagedAttention kernel 文档是历史设计，不能照它推断当前所有后端实现。[VLLM-P]

**Prefix caching 主要解决重复输入是否需要重算。** 命中相同前缀后可以跳过已有的预填充工作，但不会因此消除后续生成时读取历史的需求。修改前缀还会影响后续块的命中。[VLLM-APC]

**卸载主要解决状态放在哪里。** 把 KV 移到 CPU 或其他存储可以降低 GPU 驻留量，却没有自动减少需要保存的全部信息；还要测搬运与重新加载的开销。

因此，可以组合这些方向，但不能把各自相对于不同基线的倍数直接相乘。共享、量化、分页、前缀复用会改变彼此的瓶颈。

## 5. 真正部署时，应该测什么？

建议固定模型检查点、任务集、输入与输出长度分布，再看四组指标：

1. **显存是否真的减少。** 分开记录逻辑保留比例、真实缓存载荷、实际分配、峰值临时空间，以及最大可稳定承载的并发。不要只看 mask 的数量。
2. **哪一阶段变快。** 同时报首 token 时间、单请求 decode 延迟、并发吞吐；标明是否计入预填充、校准、压缩和重建。
3. **什么能力受损。** 除平均分，还测远距离检索、多跳证据、长程任务成功率及失败后的重试成本。
4. **实际运行是否支持。** 检查模型形状、GPU、attention backend、dtype、kernel 版本及服务框架组合。论文代码或某个插件能跑，不代表当前生产版本原生支持。

尤其不要把“位宽从 16 降到 2”直接写成“总显存省 8 倍”。权重、运行时状态、scale、分页、对齐和工作区都还存在。vLLM 的量化文档也按后端与硬件区分支持条件。[VLLM-Q]

### Agent 还要额外检查“听谁的话”

AuthorityKV 的受控实验发现，普通相关性或新近性排序可能保留工具文本，却淘汰更高优先级的规则。给压缩器传递来源与角色信息，有助于降低这类错误。但结果来自特定模型和冲突任务，不能当成生产环境的通用安全保证。[AUTH]

这里的工程建议是：**检索质量与指令遵循要分别验收。** 即使模型还能找出答案，谁有权改变任务、哪些约束必须保留，也不应交给普通相关性分数决定。

## 6. 对我们的工作流有什么用？

**如果主要调用托管 API，先做应用层上下文管理。** 工具按需加载，减少重复输入，维护稳定前缀，把重要事实和未完成事项保留下来。底层 KV 编码格式通常不是调用方可以直接替换的组件。

**如果自己部署模型，先测现有后端已经支持的路线。** 保留全缓存基线，逐步比较量化、前缀复用和缓存管理；确认瓶颈后，再评估新 codec 或在线淘汰。不要一次叠加多种改动，否则很难归因。

**如果在设计或训练模型，再比较架构路线。** MQA/GQA、MLA、CLA、YOCO 和压缩注意力控制的是不同维度，应按模型能力、缓存形状和可实现的 kernel 共同选择。

这与上一篇 [Harness² × Jev 总结](/research-notes/2026-12-21-harness2-jev-decision-layer.md) 正好互补：上一篇讨论“谁来判断、上下文怎样组织”，这一篇讨论“历史在模型内部怎样保留”。应用层摘要、KV 淘汰和无损编码不是同一种操作，不能只用“压缩”两个字概括。

## 总结

这份清单最有用的读法，不是选出一个“压缩倍数最大”的冠军，而是依次问：

**少存了什么？真的释放了吗？哪一阶段变快了？哪些任务会退化？当前后端能否兑现？**

只有这些问题都说清楚，论文中的容量优势才可能变成可靠的部署收益。

## 参考资料

文中缩写对应以下一手资料。原文用于确定清单范围，不作为各方法性能的独立证据。研究结果是作者报告，本次未运行性能复现。

```text
[TP] Turing Post — 16 KV Cache Compression Methods for Long-Context LLMs (2019–2026)
https://www.turingpost.com/p/16-kv-cache-compression-methods

[MQA] Shazeer — Fast Transformer Decoding: One Write-Head is All You Need
https://arxiv.org/pdf/1911.02150

[GQA] Ainslie et al. — GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints
https://arxiv.org/html/2305.13245

[MLA] DeepSeek-AI — DeepSeek-V2，§2.1
https://arxiv.org/html/2405.04434
https://github.com/deepseek-ai/DeepSeek-V2

[CLA] Brandon et al. — Reducing Transformer Key-Value Cache Size with Cross-Layer Attention
https://arxiv.org/html/2405.12981

[YOCO] Sun et al. — You Only Cache Once: Decoder-Decoder Architectures for Language Models
https://arxiv.org/html/2405.05254

[YOCO-U] Sun et al. — Universal YOCO for Efficient Depth Scaling
https://arxiv.org/html/2604.01220

[V4] DeepSeek-AI — DeepSeek-V4，§2.3
https://arxiv.org/html/2606.19348

[STREAM] Xiao et al. — Efficient Streaming Language Models with Attention Sinks
https://github.com/mit-han-lab/streaming-llm

[LOOP] Qin et al. — LoopExit: Prefill Early Exit with Cache Sharing for Looped Transformers
https://arxiv.org/abs/2612.17080v1
https://arxiv.org/src/2612.17080v1

[HEAL] Ruban et al. — Healing Unlocks Deep Cross-Layer KV Cache Compression
https://arxiv.org/abs/2612.15818v1
https://arxiv.org/src/2612.15818v1

[CHEESE] Sun et al. — KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents
https://arxiv.org/abs/2612.22802v1
https://arxiv.org/src/2612.22802v1

[KV2] Wesch et al. — KV²: A Self-Refining KV Cache
https://arxiv.org/html/2610.03198v3
https://github.com/JohannesWesch/KVsquared

[SEALKV] Yang et al. — SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference
https://arxiv.org/html/2612.02036v1

[KVSEAL] Liang & Mi — KVSeal: Serving Long-Context LLMs with Losslessly Compressed KV Caches
https://arxiv.org/html/2611.40469v1

[TURBO] Zandieh et al. — TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate
https://arxiv.org/html/2504.19874v1

[PRO] Mohamed et al. — Your KV Cache Quantizer Forgot to Subtract the Mean: Pre-RoPE Offset Removal with PRO-KV
https://arxiv.org/html/2612.19709v1

[DEFECT] Su et al. — DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving
https://arxiv.org/html/2612.22714v1
https://github.com/Shyanko/DefectQuant

[VLLM-Q] vLLM — Quantized KV Cache
https://raw.githubusercontent.com/vllm-project/vllm/main/docs/features/quantization/quantized_kvcache.md

[VLLM-APC] vLLM — Automatic Prefix Caching
https://raw.githubusercontent.com/vllm-project/vllm/main/docs/features/automatic_prefix_caching.md

[VLLM-P] vLLM — Paged Attention，含历史实现声明
https://raw.githubusercontent.com/vllm-project/vllm/main/docs/design/paged_attention.md

[AUTH] Zhang — AuthorityKV: Preventing Authority Reversals in KV-Cache Compression
https://arxiv.org/html/2612.14376
```

详细核验：

- [LoopExit、Healing、KV-Cheese 与 KV²](2026-12-21-kv-cache-compression-methods/recent-state-methods.md)
- [表示压缩来源核验](2026-12-21-kv-cache-compression-methods/representation-methods.md)
- [本次补充的 12 篇论文 BibTeX](2026-12-21-kv-cache-compression-methods/method-references.bib)；已按论文 ID 和标题去重合入 journal 文献库，其余基础论文沿用已有条目。

<details>
<summary>运行记录（抓取与核验）</summary>

- 整理日期：2026-12-21。本文是跨论文总结，不是新 benchmark。
- Turing Post 页面和公开文章 API 直连返回 403；通过公开 reader 取得正文。没有登录付费账户或绕过付费墙。
- 原文方法清单完整取得，再按一手论文、源包或官方仓库核对；未用旧笔记替代当前来源。
- 旧 journal 图片只作为原论文图的本地资产复用，文字解释重新核对了 GQA 论文。
- 16 GiB 示例按给定张量形状计算，未包含权重、元数据、临时空间和分片复制。
- 论文 HTML 不可用时，相关来源核验使用公开 LaTeX 源包；访问状态、版本和元数据见两份备忘录。
- vLLM 文档引用整理日的 main，不代表所有已发布版本支持同一功能。
- 原始 arXiv 搜索 API 曾返回 429；论文身份通过公开论文页、全文与已核实的元数据交叉确认，没有据搜索摘要补造结论。
- 补充书目复用 journal 的解析、引用 key 与索引工具生成。共享文献库更新时持有日报互斥锁；原有日报条目保留。
- 按现有 `journal.sh index` 重建目录。脚本在首页管道退出 141；生成后的首页、侧栏与研究笔记索引均已单独核对，本次没有修改索引脚本。
- 未安装推理后端、训练模型、调用付费 API 或测量性能。

</details>
