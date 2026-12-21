# 四个2026年KV缓存新方法：一手来源核验备忘录

四项报道的核心数字都能在论文中找到，但不能把它们统称为“缓存更小、生成更快”。
最需要补充的边界是：LoopExit的解码测试不在128K；Healing的47×不是当前代码实测显存压缩；KV²尚未实现物理缓存压紧。

本文只覆盖LoopExit、Healing、KV-Cheese和KV²，供主笔记取材，不扩展量化、无损编码或注意力基础。报道对应[公开reader正文](https://r.jina.ai/https://www.turingpost.com/p/16-kv-cache-compression-methods)，发表于2026-12-20；它只用于确定待核主张，不作为下面数字的证据。

## 1. LoopExit：减少提示词的预填充轮次，不减少生成轮次

**论文身份**：[LoopExit: Prefill Early Exit with Cache Sharing for Looped Transformers](https://arxiv.org/abs/2612.17080v1)，2026，arXiv:2612.17080。作者为Jiayu Qin、Shipeng Bai、You Wu、Hong Liu、Xili Wang、Pingwei Sun、Jianchao Tan、Jiacheng Li、He Zhang、Yifan Lu、Jiaqi Zhang、Kefeng Zhang、Yuchen Xie、Xunliang Cai。arXiv元数据与[官方LaTeX全文源包](https://arxiv.org/src/2612.17080v1)均可公开读取；HTML不可用，未下载全文PDF。未在所读论文中找到可确认的官方代码链接。

**何物变少、是否训练**：循环Transformer重复使用同一组层。LoopExit让大部分提示词在循环中点停止，只把末尾窗口送入余下轮次；后半程读取中点缓存。生成每个新token仍跑全部轮次。它减少预填充计算和独立的持久缓存，不是通用检查点上的免训练开关；论文主要从头训练，也验证继续预训练迁移。训练本身仍跑完整深度。[L1：方法与迁移]

| 待核数字 | 论文实际条件与结果 |
|---|---|
| 两个大型MoE在128K首token时间约减半 | 51B KDA：13.88秒降至7.18秒，1.93×加速；69B MLA：14.42秒降至7.52秒，1.92×。均为单请求、4张GPU、张量并行TP=4、BF16、窗口512。 |
| decode基本不变 | 在**4K、batch=64**时，51B为1,586→1,641 token/秒，1.04×；69B为4,010→3,881，0.97×。不能说这是128K解码结果。 |
| KV也约减半 | 稠密模型约省49%；69B MLA适配的完整长度latent缓存由28组降至20组，只省28.6%。不能把稠密模型比例套到所有MoE。 |

以上来自[L2：效率与附录表]。MoE为单次从头预训练；不能写成对任意现有MoE都已验证。

**主文可用概括**：LoopExit让循环模型少做提示词的后半程计算，但生成仍保留完整循环深度。两个大型MoE在128K单请求下首token约快一倍，另在4K固定批量测试中解码吞吐基本持平。[L1][L2]

**证据定位**：

- [L1] [官方源包](https://arxiv.org/src/2612.17080v1)：`sections/en/method-routing.tex`、`method-execution.tex`、`method-hybrid.tex`、`results-ablation.tex`。迁移段明确指出与同预算继续训练对照仍有差距。
- [L2] 同源包：`sections/en/efficiency.tex`、`appendix-hardware.tex`、`limitations.tex`；表`tab:timing`、`tab:hw-70b`。首token与解码条件分开列示，未给GPU具体型号，勿自行补写。

## 2. Healing：用训练恢复跨层latent压缩后的行为，付出重建成本

**论文身份**：[Healing Unlocks Deep Cross-Layer KV Cache Compression](https://arxiv.org/abs/2612.15818v1)，2026，arXiv:2612.15818。作者Denys Ruban、Sukhbinder Singh、Román Orús。arXiv元数据与[官方LaTeX全文源包](https://arxiv.org/src/2612.15818v1)公开；HTML不可用，未下载全文PDF。未找到可确认的官方代码链接。论文实现名为PiedPiperKV；“Healing”是训练恢复步骤，并非论文给出的实现名称。[H1]

**何物变少、是否训练**：每16层组成一组，对每个token分别存一份key latent和一份value latent，而非整个模型只存“一个向量”。冻结基础模型，训练线性编码、解码映射，使其输出分布和必要时的隐藏状态接近原模型。生成时逐层重建key；value先在latent空间加权，再解码，并不重建完整value缓存。[H1：方法]

| 待核数字 | 论文实际条件与结果 |
|---|---|
| 47×压缩，保留约97% LongBench分数 | 三个模型平均保留96.9%；分别为Llama-3.1-8B 98.9%、Mistral-7B 98.3%、Qwen2.5-7B 93.6%。Mistral实际记为48×。 |
| “分数保留”的定义 | 先算每项任务相对原模型的分数比例，再平均；是11项任务、4K–32K提示词的结果，不是准确率97%。 |
| 生成耗时1.6–2.3× | Llama-3.1-8B系列、约4K–524K上下文，测的是名义32×配置；它在LongBench约为27×，**不是47×配置的配套测速**。最长基线用两张GPU，压缩版用一张。 |
| 多文档检索退化 | BrowseComp-Plus的830题、32K提示词：小模型从约30×起损失3–7分，更激进配置损失9–14分。“3–14分”涵盖不同档位。 |

结果与定义见[H2：评估]。

**报道必须补上的边界**：47×包含低位宽latent的字节计算，不是仅靠跨层共享得到的比例。方法段明确说明，当前代码把4-bit latent放在16-bit容器中，按4-bit计算容量；47×档的缓存字节数不是实际分配显存测量。这个事实只为解释该数字，不据此展开量化综述。[H1]

百万token“无可测损失”另依赖长上下文模型、每上下文value偏差修正、含同格式查找练习的训练。样本只有1M的64条、2M的16条，且仅一次训练；不推导成一般检索无损。[H2]

**主文可用概括**：Healing训练小型映射，把16层的缓存分别压成key/value共享latent。三模型在约47×的容量计算口径下平均保留96.9%的LongBench分数，但当前代码未实际打包该档缓存；另一个配置的生成耗时增至1.6–2.3倍，多文档检索也会退化。[H1][H2]

**证据定位**：

- [H1] [官方源包](https://arxiv.org/src/2612.15818v1)：`sections/method.tex`，特别是“A Latent Shared by a Block of Layers”“Healing”“Inference on the Latents”；配置名称见`macros.tex`与`gen/numbers.tex`。
- [H2] 同源包：`sections/experiments.tex`、`sections/conclusion.tex`、`gen/tab_longbench.tex`；表`tab:configs`、`tab:longbench`、`tab:speed`、`tab:long`及Limitations。代码模板写ICML2026，不构成会议录用证据。

## 3. KV-Cheese：学会驱逐，还要把物理空位真正还给服务系统

**论文身份**：[KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents](https://arxiv.org/abs/2612.22802v1)，2026，arXiv:2612.22802。作者Wenhui Sun、Ming Zhao、Jianhua Lu。arXiv元数据与[官方LaTeX全文源包](https://arxiv.org/src/2612.22802v1)公开；HTML不可用，未下载全文PDF。未找到可确认的官方代码链接。

**何物变少、是否训练**：训练约10.18M参数的controller，基础模型冻结。每8个token编码一次，用两份固定大小记忆分别追踪经历和已提交删除；周期性驱逐低分组。SGLang适配保留逻辑位置与前缀复用，异步释放无人引用的物理槽位，不重新预填充。减少的是仍可读取的历史KV条目，不保证agent以后不需要重新调查。[C1：方法与系统]

| SWE-Bench Pro V2，Full-642 | Full-KV | KV-Cheese |
|---|---:|---:|
| 通过率 | 91.6% | 92.2% |
| 每任务模型轮次 | 51.0 | 53.4，增加4.7% |
| 每任务执行工具数 | 68.5 | 67.6，略少 |
| 每任务累计逻辑输入 | 2.60M token | 3.14M，增加20.8% |

条件是Qwen3.8-27B、官方FP8检查点、两张48 GiB GPU，实际驱逐约59%。60%是受保护前缀和近期窗口之外的渐近预算，不应当成每一时刻总显存都降60%。累计逻辑输入是各轮**驱逐前**提示长度的总和，不等同于实际GPU读取量。[C2：设置与评估]

**报道判断**：“相近通过率、仍多做一点工作”基本成立，但不能说工具调用一定增加；Full-642工具数反而略低。作者明确不把0.6个百分点当作显著准确率提升。Hard-51中轮次增加7.7%、累计输入增加18.5%，且各方法重复次数不同。[C2]

只在一个混合循环—注意力骨干上实证，闭环任务只覆盖软件工程。约40%服务吞吐提升还包含物理回收与弹性池，不能归因于controller单独；它来自离线轨迹重放，不是所有在线请求延迟快40%。[C1][C2]

**主文可用概括**：KV-Cheese联合训练驱逐controller和缓存回收运行时，在642个SWE-Bench Pro V2任务上驱逐约59%KV后，通过率与全缓存接近。但模型轮次增加约5%、累计逻辑输入增加约21%，说明最终通过率会掩盖部分上下文丢失成本。[C2]

**证据定位**：

- [C1] [官方源包](https://arxiv.org/src/2612.22802v1)：`sections/03_controller.tex`、`04_system.tex`、`02_motivation.tex`；含训练、永久驱逐、物理回收与指标定义。
- [C2] 同源包：`sections/05_setup.tex`、`06_evaluation.tex`、`08_conclusion.tex`、`09_appendix.tex`；表`tab:main_results`、`tab:paired_cost`及Limitations。

## 4. KV²：先挑重处理的探针，再决定留下哪些KV

**论文身份**：[KV²: A Self-Refining KV Cache](https://arxiv.org/abs/2610.03198v3)，Johannes Wesch、Danni Liu、Jan Niehues，2026，arXiv:2610.03198。初稿2026-10-02；本次核验v3，2026-12-03。[HTML全文](https://arxiv.org/html/2610.03198v3)公开；[官方仓库KVsquared](https://github.com/JohannesWesch/KVsquared)可读。仓库自报EACL 2027 Findings，本次未查会议官网，元数据保守记arXiv。

**何物变少、是否训练**：免训练。默认KeyDiff先评分，每个块选出少量token；把它们追加为探针，重新前向读取完整缓存，以注意力得到最终驱逐分数。shortlist是**重处理的query集合**，并非直接照单保留的KV。目标是一份缓存服务后续未知问题；准确说是任务可见、具体问题不可见。方法和默认设置见[官方实现](https://github.com/JohannesWesch/KVsquared/blob/main/kvpress/presses/kvsquared_press.py)与论文§3–4.1。

**数字核验**：论文附录D.2.2表4中，Qwen3-8B、RULER 16K、2%名义保留预算，KV²为62.19分；最佳对照KVzip为18.94，差43.25个百分点。全缓存93.01，故不能写成接近无损；另两个对照Expected Attention、KeyDiff分别16.50、14.89。[论文表4](https://arxiv.org/html/2610.03198v3#A4.T4)

**关键遗漏**：当前用逐头mask模拟驱逐，尚未物理压紧。论文§5.1给出124K示例：2%预算仍驻留完整15.14 GiB缓存，另加mask元数据。测速只覆盖压缩阶段；多问复用是设计目标，不是已验证的生产多问吞吐收益。该实现边界见[论文§5及Limitations](https://arxiv.org/html/2610.03198v3#S5)。

**主文可用概括**：KV²先挑少量token重处理，再据此选择可供未知问题复用的KV。它在Qwen3-8B的16K RULER、2%名义预算下比最佳对照高43.25分，但当前仍以mask模拟压缩，不能据此声称实测显存减少98%。[论文§3、表4、Limitations](https://arxiv.org/html/2610.03198v3)

## 结构化metadata

使用academic-search的metadata schema；未查引用数，统一为`null`。`full_text_status: open_pdf`按该技能的arXiv ID规则表示存在公开PDF入口，**不表示本次下载了PDF**。前三篇实际读官方LaTeX源，KV²读HTML；正式发表信息未独立核实。

```json
[
  {
    "title": "LoopExit: Prefill Early Exit with Cache Sharing for Looped Transformers",
    "authors": ["Jiayu Qin", "Shipeng Bai", "You Wu", "Hong Liu", "Xili Wang", "Pingwei Sun", "Jianchao Tan", "Jiacheng Li", "He Zhang", "Yifan Lu", "Jiaqi Zhang", "Kefeng Zhang", "Yuchen Xie", "Xunliang Cai"],
    "year": 2026,
    "publication_date": "2026-12-10",
    "publication_type": "preprint",
    "venue": "arXiv",
    "doi": null,
    "arxiv_id": "2612.17080",
    "pubmed_id": null,
    "pmcid": null,
    "orcid": [],
    "issn": null,
    "isbn": null,
    "cnki_url": null,
    "abstract": null,
    "keywords": [],
    "mesh_terms": [],
    "jel_codes": [],
    "msc_codes": [],
    "acm_ccs": [],
    "study_type": null,
    "sample_size": null,
    "population": null,
    "citation_count": null,
    "download_count": null,
    "open_access_status": "green",
    "license": null,
    "full_text_status": "open_pdf",
    "pdf_url": "https://arxiv.org/pdf/2612.17080v1",
    "data_availability": null,
    "code_url": null,
    "bibtex": null,
    "source_platforms": ["arxiv"],
    "fetched_at": "2026-12-21"
  },
  {
    "title": "Healing Unlocks Deep Cross-Layer KV Cache Compression",
    "authors": ["Denys Ruban", "Sukhbinder Singh", "Román Orús"],
    "year": 2026,
    "publication_date": "2026-12-09",
    "publication_type": "preprint",
    "venue": "arXiv",
    "doi": null,
    "arxiv_id": "2612.15818",
    "pubmed_id": null,
    "pmcid": null,
    "orcid": [],
    "issn": null,
    "isbn": null,
    "cnki_url": null,
    "abstract": null,
    "keywords": [],
    "mesh_terms": [],
    "jel_codes": [],
    "msc_codes": [],
    "acm_ccs": [],
    "study_type": null,
    "sample_size": null,
    "population": null,
    "citation_count": null,
    "download_count": null,
    "open_access_status": "green",
    "license": null,
    "full_text_status": "open_pdf",
    "pdf_url": "https://arxiv.org/pdf/2612.15818v1",
    "data_availability": null,
    "code_url": null,
    "bibtex": null,
    "source_platforms": ["arxiv"],
    "fetched_at": "2026-12-21"
  },
  {
    "title": "KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents",
    "authors": ["Wenhui Sun", "Ming Zhao", "Jianhua Lu"],
    "year": 2026,
    "publication_date": "2026-12-14",
    "publication_type": "preprint",
    "venue": "arXiv",
    "doi": null,
    "arxiv_id": "2612.22802",
    "pubmed_id": null,
    "pmcid": null,
    "orcid": [],
    "issn": null,
    "isbn": null,
    "cnki_url": null,
    "abstract": null,
    "keywords": [],
    "mesh_terms": [],
    "jel_codes": [],
    "msc_codes": [],
    "acm_ccs": [],
    "study_type": null,
    "sample_size": null,
    "population": null,
    "citation_count": null,
    "download_count": null,
    "open_access_status": "green",
    "license": null,
    "full_text_status": "open_pdf",
    "pdf_url": "https://arxiv.org/pdf/2612.22802v1",
    "data_availability": null,
    "code_url": null,
    "bibtex": null,
    "source_platforms": ["arxiv"],
    "fetched_at": "2026-12-21"
  },
  {
    "title": "KV²: A Self-Refining KV Cache",
    "authors": ["Johannes Wesch", "Danni Liu", "Jan Niehues"],
    "year": 2026,
    "publication_date": "2026-10-02",
    "publication_type": "preprint",
    "venue": "arXiv",
    "doi": null,
    "arxiv_id": "2610.03198",
    "pubmed_id": null,
    "pmcid": null,
    "orcid": [],
    "issn": null,
    "isbn": null,
    "cnki_url": null,
    "abstract": null,
    "keywords": [],
    "mesh_terms": [],
    "jel_codes": [],
    "msc_codes": [],
    "acm_ccs": [],
    "study_type": null,
    "sample_size": null,
    "population": null,
    "citation_count": null,
    "download_count": null,
    "open_access_status": "green",
    "license": null,
    "full_text_status": "open_pdf",
    "pdf_url": "https://arxiv.org/pdf/2610.03198v3",
    "data_availability": null,
    "code_url": "https://github.com/JohannesWesch/KVsquared",
    "bibtex": null,
    "source_platforms": ["arxiv", "github"],
    "fetched_at": "2026-12-21"
  }
]
```

<details>
<summary>运行记录与访问限制</summary>

- 已完整读取research、academic-search技能，CS profile、metadata schema、arXiv站点提示及本仓库`WRITING_GUIDE.md`。本文件是独立来源核验备忘录，非对外论文精读正文；未另建配图资产。
- 已检查依赖：curl与Node可用；未连接Chrome，不影响本次官方来源读取。
- 已调用web.run；部分检索及前三篇HTML打开没有返回可用正文，KV²返回了HTML。随后用curl读取官方arXiv元数据与全文。前三篇的有版本、无版本HTML均显示无HTML；改为流式读取官方源包中的LaTeX，不下载全文PDF、不展开文件到仓库。
- 完整读取相关方法、实验设置、评估和局限段；较大源包输出截断后，对相关章节再次定向读取。表号使用论文内部label，避免自行猜测PDF编号。
- Turing Post只读取用户指定的公开reader；未绕过付费墙。旧journal书目与12月笔记的关键词检查没有提供这四篇的精确条目。
- 前三篇代码URL为空，表示本次原文未提供可确认官方入口，不表示断言“没有开源”。KV²仓库README已核对。
- 仅编辑本文件；未改主笔记、shared bib、索引或技能经验文件，未执行git操作。未实现、训练或benchmark。

</details>
