# KV cache 的五种表示方法：省下字节，不等于每个请求都更快

SealKV、TurboQuant、DEFECT 用低比特近似缓存，KVSeal 保留原始 BF16 数值，PRO-KV 则给已有量化器增加纠偏处理。它们改变的是每条缓存的表示，而不是通过删除历史 token 省空间。峰值吞吐、单请求速度和缓存压缩率必须分开引用。[S1][S2][S3][S4][S5]

本备忘录只核验这五项。以下数字均为论文作者报告，未做独立性能复现；博客仅用于确定待核主张，不作为结论证据。

| 方法 | 改了什么 | 训练／校准要求 | 主笔最需保留的限定 |
|---|---|---|---|
| SealKV | 分块去均值、低比特联合编码、融合 attention 读取 | 不训练模型，无离线校准；在线计算块均值和尺度 | 64K 峰值 decode 吞吐 3.44×，同条件 batch 1 吞吐为 BF16 的 0.93×；不含 prefill。[S1，Table 14] |
| KVSeal | BF16 指数字段的定长无损编码与分页管理 | 不训练模型；需要离线校准指数窗口和异常容量 | 约 1.3× 是 resident KV 压缩，最高 1.19× 是完整 decode 路径加速。[S2，§3.4、§5.2] |
| TurboQuant | 随机旋转后做标量量化，可加残差纠正 | 不训练模型，不需要数据校准 | 原预印本首发于 2025 年；后续引擎实现不等同原算法。[S3][S4，§1 注2] |
| PRO-KV | 量化前移除共享 key 偏置，解码时补回 | 不训练、无离线校准；使用每次请求的 prompt 统计 | 不改原缓存格式，但不是零额外状态／零算子修改。[S4，§4] |
| DEFECT | 以 RoPE 坐标对为单位的码本、混合精度和融合解码 | 不更新模型权重；离线用 K/Q 数据学习码本并分配位宽 | 7.33× 是实测持久 KV 存储压缩，不是整卡峰值显存压缩。[S5，Fig. 1、Appendix I] |

## 1. SealKV：让低比特缓存直接进入 attention

**原论文**：*SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference*。作者：Lijie Yang、Tri Dao、Ravi Netravali、Rajarshi Saha、Muhammed Fatih Balın。2026-12-01 首发，arXiv **2612.02036**，本次核对 v1。全文为公开 [HTML](https://arxiv.org/html/2612.02036v1) 和 [PDF](https://arxiv.org/pdf/2612.02036)。论文称完整复现代码将在发表时发布，本次未确认独立官方仓库，不把论文中的 vLLM plugin 当成已经公开的包。[S1，Reproducibility statement]

**方法改变哪一维**：保留 token、层和 KV head，压缩每个值的表示。完整 token 块到齐后，先做随机化 Hadamard 变换，即把通道幅度混匀的正交变换；减去块内共享的逐通道均值，再按 token 缩放。CPTC（Computed Permutation Trellis Coding，一种相邻解码窗口共享比特的联合量化编码）编码残差。融合 attention 核直接读取码流，在 GPU 寄存器内重建，不向 HBM（GPU 高带宽显存）写回完整反量化缓存。开头和最近一段 token 仍保留 BF16。[S1，§3、Fig. 3]

**训练／校准**：无需模型训练或离线校准数据。旋转和码本不依赖具体模型；均值、尺度由在线缓存计算。低比特仍然是有损量化，“effectively lossless”只能理解为评测分数接近，不能写成 bit-exact 无损。[S1，§3.2、Appendix F]

**关键数字及边界**：

- 单张 H100 80GB、Qwen3-8B、64K 上下文，vLLM 0.16 plugin 的 K2V2（key/value 载荷各 2 bit）峰值 decode 吞吐为 BF16 的 **3.44×**。峰值是各自可容纳 batch 范围内的最高吞吐，不是相同 batch 比较。[S1，Appendix C、Table 14]
- 同表 64K、batch 1 的 K2V2 吞吐比为 **0.93×**，即吞吐低约 7%。若写成耗时，则倒数约为 1.075×，不应将“吞吐下降 7%”直接当成精确的“延迟增加 7%”。这是根据表格比值换算。[S1，Table 14]
- 上述计时以相同 prompt 生成 616 与 104 token 的时间差隔离出 512 个 decode 步，**排除 prefill，但包含在线 sealing**。不能称为整个请求从输入到输出的 3.44× 加速。[S1，Appendix C]
- 2-bit 密封区加元数据为约 2.41 bits/value，压缩约 6.6×；计入 BF16 开头和最近窗口后，64K 全缓存压缩为 **6.44×**，不是理想的 8×。[S1，Appendix H.3、Table 23]

**可直接引用**：SealKV 在完整 token 块上去均值并做低比特联合编码，再让 attention 在寄存器内直接重建。它在论文的单 H100、64K 实验中实现 3.44× BF16 峰值 decode 吞吐，但 batch 1 吞吐低约 7%，且该数字不含 prefill。[S1]

**原图候选**：[Fig. 3：一次 decode 的缓存布局与融合路径，SVG](https://arxiv.org/html/2612.02036v1/sealkv_main.svg)。看图重点：BF16 开头／最近窗口与低比特码流共存，解码没有完整 KV 写回。

## 2. KVSeal：压缩 BF16 的冗余位，不近似原值

**原论文**：*KVSeal: Serving Long-Context LLMs with Losslessly Compressed KV Caches*。作者：Hangyu Liang、Zeyu Mi。2026-11-30 首发，arXiv **2611.40469**，本次核对 v1。公开 [HTML](https://arxiv.org/html/2611.40469v1) 和 [PDF](https://arxiv.org/pdf/2611.40469) 可读。未在论文中确认本工作的官方代码 URL；搜索到的同名 watermarking 项目不是本论文实现，不予引用。[S2]

**方法改变哪一维**：改变每页的物理字节布局，不改变任何缓存值或逻辑 token 位置。BF16 有 1 个符号位、8 个指数位、7 个尾数位；KVSeal 保留符号与尾数，将常见连续 16 个指数映射成 **固定 4-bit 码**。区间外的值以位置加原始 BF16 位串另存，容量溢出的页保持原始格式。融合 attention 共同消费原始页和压缩页。[S2，§2.2、§3.1–3.3]

**需要纠正的措辞**：“利用指数低熵做无损压缩”可作直观解释，但直接称为“Huffman／ANS 指数熵编码”不准确。论文刻意采用定长码与有界异常记录，以避免变长码串的串行定位成本。[S2，§2.3、§3.1]

**训练／校准**：不训练模型，但**需要离线校准**。按层、KV head 和 K/V 类型选指数窗口，用独立验证轨迹决定异常记录容量及原始页池配置。评估使用 PG-19 校准，并检查跨领域回退率。[S2，§3.4、§5]

**关键数字及边界**：

- 常规数据区从每值 16 bit 降为 12 bit，理想压缩约 1.33×；计入预留异常区后，Table 1 的物理压缩比为 **1.306×**，支持“约 1.3× resident KV 压缩”。这是缓存字节口径，不是整机显存。[S2，§3.1、Table 1]
- 融合 decode attention 对 FlashAttention-2 最高 **1.27×**；完整 decode 路径对 stock vLLM 最高 **1.19×**。后者测的是 PP=4（四级流水并行）、batch=4、四张 RTX 4090 或四张 L40S，四模型在共同 96K 测点为 1.13–1.19×。不是单 H100 的 SealKV 实验。[S2，§5.1–5.2、Fig. 10]
- 无损保证针对**解码后的 BF16 KV 位串**。融合 attention 的浮点归约次序可能改变，不能承诺最终 attention 输出或文本逐 bit 一致。LongBench 六任务均分仍有小差异：Llama 49.72→49.51，Mistral 50.05→49.96。[S2，§5.3、Table 2]
- 异常分布影响收益，原始页池耗尽也会限制运行；不能把无损等同于任意分布下都稳定压缩 1.3×。论文还明确说抢占、异步调度等交互尚待评估。[S2，§3.4、§5.4、§6]

**可直接引用**：KVSeal 将常见 BF16 指数编码成固定 4 bit，并另存异常值，让 attention 逐位还原缓存。论文报告约 1.3× resident KV 压缩及最高 1.19× 完整 decode 加速；它需要离线校准，无损保证不延伸到最终生成文本逐 bit 相同。[S2]

**原图候选**：[Fig. 3：离线 profiler 与在线 serving，SVG](https://arxiv.org/html/2611.40469v1/kv_lossless_system_overview.svg)。看图重点：校准产生部署配置，在线混合管理原始页与压缩页。

## 3. TurboQuant：2025 年原论文，与后续引擎实现分开写

**原论文**：*TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*。作者：Amir Zandieh、Majid Daliri、Majid Hadian、Vahab Mirrokni。arXiv **2504.19874**，首发 **2025-04-28**。当前官方提交历史只列 v1；公开 [HTML](https://arxiv.org/html/2504.19874v1) 和 [PDF](https://arxiv.org/pdf/2504.19874) 可读。因此本备忘录采用 **2025**，不因其他论文写 “Zandieh et al., 2026” 就改记为 2026 原论文；未独立确认正式会议版本。[S3，Submission history]

**方法改变哪一维**：不删除 token，而是旋转 KV 向量后用低比特标量码本表示坐标。随机旋转让归一化向量坐标具有可分析的集中分布，再用 Lloyd–Max 标量量化，即按该分布选择重建值和分界，而非简单均匀整数 rounding。原文区分最小化均方误差的版本，以及进一步对残差应用 1-bit QJL（Quantized Johnson–Lindenstrauss）以纠正内积估计偏差的版本。[S3，§1.3、§3]

**训练／校准**：算法不依赖目标数据集，码本根据理论分布构造，无需模型微调或模型专属校准。计算这种固定码本不等于在 KV 样本上训练量化器。1-bit 残差纠正属于原文内积版本；不能据此断言每个 TurboQuant 后端都实现了它。[S3，§1.2–1.3、§3]

**数字与实现边界**：

- 原文报告 KV 压缩在 **3.5 bits/channel** 时评测质量持平，在 2.5 bits/channel 时仅有小幅下降；这是原文模型和评测范围内的结果，不是对所有模型、全层配置的无损承诺。[S3，Abstract、§4]
- PRO-KV 明确说明：其研究的 vLLM 实现采用 Hadamard、MSE 版本，**不含 1-bit QJL 残差纠正和 outlier-channel split，V 使用均匀量化**。要分开讨论理论算法、预设位宽和实际运行的内核。[S4，§1 注2、§2]
- SealKV 的 Table 14 在单 H100、Qwen3-8B、64K、upstream vLLM **0.20.2** 的 K3V3 配置下，报告 TurboQuant 峰值 decode 吞吐为该引擎 BF16 的 **0.24×**。这支持“该版本该配置在此测试中更慢”，不支持“TurboQuant 普遍比 BF16 慢”。[S1，Table 14、Appendix C]

**代码 URL**：未由原论文确认原作者独立官方仓库。可确认的引擎实现是 [vLLM 官方仓库](https://github.com/vllm-project/vllm)，PRO-KV 论文还给出 [v0.31.0 TurboQuant 配置源码](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/layers/quantization/turboquant/config.py) 作为其层保护机制来源。这里的 v0.31.0 是 PRO-KV 引用对象，不能拿来替代 SealKV 测试的 v0.20.2。[S4，References]

**可直接引用**：2025 年的 TurboQuant 用随机旋转和固定标量量化器压缩向量，无需数据校准；原论文还给出了带 1-bit 残差纠正的内积版本。实际 decode 性能取决于后端内核，不能把 SealKV 对某个 upstream vLLM 配置的负结果泛化为方法本身必然慢。[S3][S1][S4]

**原图候选**：[Fig. 4 中 TurboQuant 检索结果热图，PNG](https://arxiv.org/html/2504.19874v1/needle_adapkvqrndrot.png)。这不是架构图；它展示特定评测的检索结果，不能替代吞吐证据。[S3，Fig. 4]

## 4. PRO-KV：不换缓存格式，先让量化器少存一个共享偏置

**原论文**：*Your KV Cache Quantizer Forgot to Subtract the Mean: Pre-RoPE Offset Removal with PRO-KV*。作者：Riyas Mohamed Wazir Mohamed、Yutong Gou、Jifan Shi、Cheng Long。2026-12-12 首发，arXiv **2612.19709**，本次核对 v1。公开 [HTML](https://arxiv.org/html/2612.19709v1) 和 [PDF](https://arxiv.org/pdf/2612.19709) 可读。本次未确认作者公开实现仓库 URL；论文包含参考重实现及 vLLM 原型，不等于已核实代码公开。[S4，§4.6]

**方法改变哪一维**：PRO-KV 是已有 token-wise 量化器的附加处理，不是新位宽或新 page 格式。RoPE（旋转位置编码）会随位置旋转 key，因此共享偏置应在 **RoPE 前**定义。每次请求按层和 KV head，从 prompt 第一块估计一个均值；缓存写入时减去它在当前位置的旋转副本，原量化器只编码残差，解码后补回旋转副本，再计算 attention。[S4，§4.2–4.3]

写成“pre-RoPE 减均值”在数学上正确，但工程实现可以在 RoPE 后减去旋转后的均值；不能误写为减去一个固定 post-RoPE 均值。原 codes、scales、norms 和缓存布局不变，额外保留每请求的均值向量。Llama-3.1-8B 的该状态为 64 KiB。[S4，§4.2–4.3]

**训练／校准**：无训练、无离线校准；默认利用第一块最多 8,192 个 prompt token 的统计，短 prompt 使用全部输入。均值量化成 16 bit 后固定用于余下请求；所谓“exact add-back”指补回这个已存均值的代数操作，不代表残差量化变成无损。[S4，§4.2–4.3]

**关键数字及边界**：

- §5.3／Table 4：Qwen3-4B，AIME **2024＋2025 共 60 题**，greedy decoding；vLLM 原型中 **TQ-All (k3v4)** 从 **1/60→38/60**，同表原 16-bit 为 41/60，默认 TQ-Skip 为 33/60。k3v4 指 K 3 bit、V 4 bit；All 指所有层量化，Skip 指首两层和末两层保留 16-bit。[S4，§5.1–5.3、Table 4]
- 不是“TurboQuant 在所有设定只能解 1 题”，也不是 PRO-KV 自身创造了新推理能力。它恢复的是这一量化配置相对原模型丢失的能力；另两个推理模型并未表现出同样的大幅恢复。[S4，Table 4]
- 最长上下文并非全部修复，例如 Ministral-3-8B 在 256K、int4 下，PRO-KV 为 57%，原 16-bit 为 70%。不能写成通用无损恢复。[S4，§5.4、Table 5]

**可直接引用**：PRO-KV 从每次请求的 prompt 估计共享 key 偏置，在 RoPE 前移除、解码时按位置补回，不改变既有缓存格式。在全层 k3v4 量化的 Qwen3-4B 实验中，它把 AIME 60 题的解题数从 1 恢复到 38，原 16-bit 模型为 41。[S4]

**原图候选**：[Fig. 1：逐层逐 head 的 key 偏置能量占比，PNG](https://arxiv.org/html/2612.19709v1/fig_heatmap_rho.png)。这不是架构图；看图重点是共享偏置普遍存在，而不是只集中在少数异常通道。

## 5. DEFECT：按 RoPE 坐标对的重要性分配比特

**原论文**：*DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving*。作者：Hongyu Su、Kun Quan、Shuai Zhang、Zuchao Li、Haojun Ai、Baoyuan Qi。2026-12-14 首发，arXiv **2612.22714**，本次核对 v1。论文自述已被 **AAAI 2027** 接收：预印本年份为 2026，会议年份为 2027，二者不冲突。公开 [HTML](https://arxiv.org/html/2612.22714v1) 和 [PDF](https://arxiv.org/pdf/2612.22714) 可读；[官方代码 DefectQuant](https://github.com/Shyanko/DefectQuant) 已确认可访问。[S5][S6]

**方法改变哪一维**：保留 token，对 key 的表示单位、精度和布局一起调整。RoPE 会共同旋转两个坐标，DEFECT 对对应的 pre-RoPE 坐标对学习二维码本，再用校准 queries 的能量给重建误差加权，向更敏感的坐标对分配更多比特。混合精度跨全模型分配；同位宽 key 标签按 pair-major 分带存放，Triton attention 核直接查表并纳入位置旋转。V 另用分组 INT2，不是同一套二维 key 码本。[S5，Method、Pair-Major Cache and Fused Decoding][S6，Paper Defaults]

**训练／校准**：模型权重冻结，但**需要离线学习码本**。默认使用 WikiText-2 train 的 16×2,048＝32,768 token，采集归一化后、RoPE 前的 K/Q，拟合各坐标对码本并解全模型位宽分配。不能将“无微调”写成“无训练／无校准”。[S5，Calibration Data and Distribution Stability][S6，Calibration]

**关键数字及边界**：

- 主配置历史区 **2.125≈2.13 BPE**（每标量比特数），为 K 2 bit 和含 FP8 元数据的 V 2.25 bit 的平均。此渐近口径**不含**固定 BF16 开头／最近区、静态码本、页表、分配填充等；这些在实测持久存储中另计。[S5，Appendix I、Table A13][S6]
- 论文在单张 A800 80GB PCIe 上报告**实测 KV 存储比 BF16 小 7.33×**。Fig. 1(c) 的代表工作负载是 Llama3.1-8B、100K prefill＋1,024 decode token；该图明确扣除共同的 15.0 GiB 模型权重。不能表述成整卡显存小 7.33×，也不能用 16/2.13 的理论比直接替代它。[S5，Abstract、Fig. 1、Appendix I]
- Table 1 的 RULER 在 32K／64K／128K 三长度取平均。Llama3.1-8B 为 **80.60→76.97，降 3.63 分**；Qwen3-8B 为 **71.49→68.40，降 3.09 分**；Qwen3-14B 为 **80.14→77.95，降 2.19 分**。“约掉 2–4 分”可用，但必须注明相对 BF16 的三长度平均分差。[S5，Table 1]
- 最高 1.59× 端到端加速来自 batch 300、512 prompt＋512 decode 的另一组测点；不能与 100K 的存储测点拼成同一个结果。离线校准 Qwen3-8B 在同类 A800 上耗时约 13.43 分钟，生成 44.60 MiB 可复用校准产物。[S5，End-to-End Efficiency、Appendix C]

**可直接引用**：DEFECT 用校准 queries 衡量 RoPE 坐标对对 attention 的敏感度，再联合设计二维码本、混合精度和融合解码。其 A800 工作负载中实测 KV 存储压缩 7.33×，但三个模型的 RULER 三长度均分相对 BF16 仍下降 2.19–3.63 分。[S5]

**原图候选**：[Fig. 6：融合解码内核架构，SVG](https://arxiv.org/html/2612.22714v1/kernel_design.svg)。看图重点：混合位宽标签、pair 查表、RoPE 与 attention 在同一路径衔接。另有 [Fig. 1：质量与系统成本总览，SVG](https://arxiv.org/html/2612.22714v1/defect_overview.svg)，但它不是纯架构图。

## 一手来源

[S1]: https://arxiv.org/html/2612.02036v1
[S2]: https://arxiv.org/html/2611.40469v1
[S3]: https://arxiv.org/abs/2504.19874
[S4]: https://arxiv.org/html/2612.19709v1
[S5]: https://arxiv.org/html/2612.22714v1
[S6]: https://github.com/Shyanko/DefectQuant

- **S1**：[SealKV 原文](https://arxiv.org/html/2612.02036v1)，重点 §3、§4.7、Appendix C／H.3。
- **S2**：[KVSeal 原文](https://arxiv.org/html/2611.40469v1)，重点 §3.1／3.4、§5.2／5.3。
- **S3**：[TurboQuant 官方元数据与历史](https://arxiv.org/abs/2504.19874)；算法与实验另见 [v1 全文](https://arxiv.org/html/2504.19874v1) §3–4。
- **S4**：[PRO-KV 原文](https://arxiv.org/html/2612.19709v1)，重点 §1 注2、§4、§5.3、Table 4。
- **S5**：[DEFECT 原文](https://arxiv.org/html/2612.22714v1)，重点 Fig. 1、Table 1、Method、Appendix I。
- **S6**：[DEFECT 官方实现与说明](https://github.com/Shyanko/DefectQuant)，重点 README 的 Paper Defaults 与 Calibration；只阅读，未安装或运行。

## Metadata JSON

按 academic-search 标准 schema 输出；省略无须使用的可选字段。`code_url: null` 表示本次未确认原作者实现 URL，不代表断言代码一定不存在。TurboQuant 的原作者代码同样未确认，引擎实现 URL 已在正文单列。未查询引用数。

```json
[
  {
    "title": "SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference",
    "authors": ["Lijie Yang", "Tri Dao", "Ravi Netravali", "Rajarshi Saha", "Muhammed Fatih Balın"],
    "year": 2026,
    "publication_date": "2026-12-01",
    "publication_type": "preprint",
    "venue": "arXiv",
    "doi": null,
    "arxiv_id": "2612.02036",
    "citation_count": null,
    "open_access_status": "green",
    "license": "cc-by-4.0",
    "full_text_status": "open_pdf",
    "pdf_url": "https://arxiv.org/pdf/2612.02036",
    "code_url": null,
    "source_platforms": ["arxiv"],
    "fetched_at": "2026-12-21"
  },
  {
    "title": "KVSeal: Serving Long-Context LLMs with Losslessly Compressed KV Caches",
    "authors": ["Hangyu Liang", "Zeyu Mi"],
    "year": 2026,
    "publication_date": "2026-11-30",
    "publication_type": "preprint",
    "venue": "arXiv",
    "doi": null,
    "arxiv_id": "2611.40469",
    "citation_count": null,
    "open_access_status": "green",
    "license": "arxiv-nonexclusive-distrib-1.0",
    "full_text_status": "open_pdf",
    "pdf_url": "https://arxiv.org/pdf/2611.40469",
    "code_url": null,
    "source_platforms": ["arxiv"],
    "fetched_at": "2026-12-21"
  },
  {
    "title": "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate",
    "authors": ["Amir Zandieh", "Majid Daliri", "Majid Hadian", "Vahab Mirrokni"],
    "year": 2025,
    "publication_date": "2025-04-28",
    "publication_type": "preprint",
    "venue": "arXiv",
    "doi": null,
    "arxiv_id": "2504.19874",
    "citation_count": null,
    "open_access_status": "green",
    "license": "cc-by-4.0",
    "full_text_status": "open_pdf",
    "pdf_url": "https://arxiv.org/pdf/2504.19874",
    "code_url": null,
    "source_platforms": ["arxiv"],
    "fetched_at": "2026-12-21"
  },
  {
    "title": "Your KV Cache Quantizer Forgot to Subtract the Mean: Pre-RoPE Offset Removal with PRO-KV",
    "authors": ["Riyas Mohamed Wazir Mohamed", "Yutong Gou", "Jifan Shi", "Cheng Long"],
    "year": 2026,
    "publication_date": "2026-12-12",
    "publication_type": "preprint",
    "venue": "arXiv",
    "doi": null,
    "arxiv_id": "2612.19709",
    "citation_count": null,
    "open_access_status": "green",
    "license": "arxiv-nonexclusive-distrib-1.0",
    "full_text_status": "open_pdf",
    "pdf_url": "https://arxiv.org/pdf/2612.19709",
    "code_url": null,
    "source_platforms": ["arxiv"],
    "fetched_at": "2026-12-21"
  },
  {
    "title": "DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving",
    "authors": ["Hongyu Su", "Kun Quan", "Shuai Zhang", "Zuchao Li", "Haojun Ai", "Baoyuan Qi"],
    "year": 2026,
    "publication_date": "2026-12-14",
    "publication_type": "preprint",
    "venue": "arXiv; accepted at AAAI 2027 (paper statement)",
    "doi": null,
    "arxiv_id": "2612.22714",
    "citation_count": null,
    "open_access_status": "green",
    "license": "arxiv-nonexclusive-distrib-1.0",
    "full_text_status": "open_pdf",
    "pdf_url": "https://arxiv.org/pdf/2612.22714",
    "code_url": "https://github.com/Shyanko/DefectQuant",
    "source_platforms": ["arxiv", "github"],
    "fetched_at": "2026-12-21"
  }
]
```

<details>
<summary>运行记录（定位、访问限制与核验边界）</summary>

- 已先完整读取 journal `WRITING_GUIDE.md`、research skill、academic-search skill、其 metadata schema、CS profile 及所用 arXiv／S2 站点说明。用户已选定五篇，直接执行精确定位与第二遍全文核验，不额外扩充候选论文。
- 先检索当前 `references/references.bib`、`export.bib` 及 12 月研究笔记。没有找到这五项的独立条目／相应笔记；只有 OScaR 的摘要提到 TurboQuant，不能据此定位原论文，也未将其作为本次证据。
- research skill 要求后台子代理；本环境未发现可用原生子代理接口，采用并行只读命令完成研究。没有启动另一个会话写共享文件。
- 已调用 `web.run` 的 open／search，但未取得可用返回。随后以 curl 访问官方 arXiv 元数据、HTML 全文及 GitHub 官方 API；arXiv 搜索／export API 出现超时，S2 首次请求即 HTTP 429，未对同一 S2 请求重试。转用公开 reader 读取 arXiv 官方搜索页定位 KVSeal 和 PRO-KV，再直读原论文。
- Turing Post 直连本次未取得正文；用户提供的公开 reader 可读，显示文章发布于 2026-12-20。没有尝试登录、付费内容或绕过付费墙。reader 只用于读取公开内容，不作为论文结论证据。
- 五篇 PDF 均以官方直链 HEAD 确认 HTTP 200、`application/pdf`；正文实际阅读的是公开 HTML。所有图 URL 均从相应 HTML 的 `img src`／`object data` 提取，只给候选链接，未下载媒体。
- 全文事实来源限于上述论文和官方实现。其他检索入口即使返回信息，也未作为结论引用。原论文日期以 arXiv 官方提交历史为准。
- `doi` 留 null，未做正式出版 DOI／正式会议版本的独立归并；不将 arXiv 的 DataCite DOI 当成会议出版证明。引用数按用户要求不查询。
- 按用户限定只创建本 Markdown 文件，metadata JSON 内嵌；未修改共享 bib、索引、git 或主笔文件，未实施、安装或运行任何性能测试。

</details>
