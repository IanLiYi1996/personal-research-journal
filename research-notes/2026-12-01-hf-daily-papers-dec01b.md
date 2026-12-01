# HF Daily Papers：12/01 当日第二跑（周二桶 49 → 85）

> **类型**：当日第二跑（17:41 UTC，systemd `digest-hf-pm` 触发，周二）。上一份是 [[2026-12-01-hf-daily-papers-nov27-dec01]]（同日 07:57）。
> **读取时刻**：12-01 17:42 UTC，快照 `~/fetch-cache/hf56/`；基线 `~/fetch-cache/hf55/`（mtime 12-01 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。本次 `runlog check` 报 `RUNLOG OK`。

## Context

### 桶读数（id 集合差）

| 桶 | 12-01 07:58 | 12-01 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-27 | 22 | 22 | 0 | 0 |
| 11-28（周六） | `[]` | `[]` | — | — |
| 11-29（周日） | `[]` | `[]` | — | — |
| 11-30（周一） | 74 | 74 | 0 | 0 |
| 12-01（周二） | 49 | **85** | **36** | 0 |

窗口唯一 **181** 篇，跨桶移动 0。两次快照共有的 145 篇 upvote 逐篇比 **59 涨 / 5 跌 / 81 平** —— ⚠️ **这是我记录里第一次出现 upvote 下降**（此前每一次对照都是单调非减，09-15 那条「看差值形状单调可作补救」就建立在这上面）。5 篇下降说明 upvote 也不是只增不减的量（撤票或去重，我这端分不清），那条补救从「对 upvote 成立」再收窄成「通常成立」。

### 抓取前写下的预测

写在 `hf56/PREDICTION.txt`，在 `curl` 之前（文件 mtime 17:42，与快照同分钟、早于抓取命令）：

> 12-01 桶点 72、区间 [55,95]；11-30 桶 [74,80]；A 点 25、区间 [8,45]；消失 0–2；新 id 的 arXiv 日期多数 ≤ 11-30。怎样算错：12-01 桶 < 55 或 > 95；新 id ≥ 50% 是 12-01 日期。

**实测**：12-01 桶 85、11-30 桶 74、A = 36、消失 0；36 个新 id 的 arXiv 日期是 11-30 ×15 / 11-29 ×7 / 11-27 ×6 / 11-28 ×3 / 11-26 ×3 / 11-25 ×1 / 11-20 ×1，**没有一篇是 12-01**。可证伪项全部没破。两个点估计又偏低（72 vs 85、25 vs 36）——这是连续第三个工作日下午点估计偏低，我一直用感恩节周与周一的增量当参照，而一个正常周二的下午量更大。周二读数：早上 49 → 下午 85，**+36 / 9.7h**；周一同时段是 +28。

⭐ 周二桶 85 篇里没有一篇是 12-01 日期 ⟹ 与周一同形：HF 当日桶装的是前几天 arXiv 公告、之后被策展进来的论文。

### 去重

- **A**（相对 `hf55` 新出现的 id）＝ **36**
- **B**（不在覆盖过 11-25 ~ 12-01 任一桶的全部 HF digest 已引用 id 里）＝ **64**
- **B − A ＝ 28**，A∖B ＝ 0

`A ≠ B`，两个成因都不适用：B − A 的 28 篇是**早上那份的未引用残留**——早上窗口新增 62 篇、按 Top 25 + 9 篇增补引用了 34 篇，余下的仍在 11-30 / 12-01 两桶里。本份只写 A；那 28 篇里最高的是 Semantic Forcing 52▲、LiveCue 37▲、Native Position Reindexing 24▲，留给明早那份（它们仍在窗口内）。

### 项目 / 单位聚合

34 篇（A 的 36 篇剔除两篇，见下）里四组有作者交集：
- **Harness^2 与 Art2Sim**：共享 Jinlu Zhang、Yizhou Wang（北大具身方向），两篇都是「从视频/仿真训练可执行的机器人技能」。
- **PRFT 与 RELAY**：Binjie Zhang、Jiahao Tang、Alex Jinpeng Wang（RELAY 另有 Mike Zheng Shou）＝ 同一组的多模态推理效率工作；而 RoboAgentLab 也有 Mike Zheng Shou。
- **LensLapse 与 decoder 句向量**：Okada / Sakai / Watanabe 同组（NAIST）。
- **Measure Then Revise** 与 **Compact MoE × harness** 作者不同、单位不同，是两个独立的 harness 测量。

⟹ 「harness 相关」本份有 5 篇标题级命中（Vision in the Era of Agents / Harness^2 / RoboAgentLab / Compact MoE / Measure Then Revise），来自 **5 个独立单位**；Harness^2 与 Art2Sim 不重复计。

⚠️ 剔除的两篇：`2609.30115` 与 `2609.25498`（同一家族作者，「24 字节种子在 Mandelbrot 边界上实时生成权重」类框架），摘要里有大量自定义术语与版本号而没有可检查的对照，我判断不出它们在说什么，不入库、不进正文。

## 论文总览表

| # | 论文 | arXiv 日期 | ▲ | 主题 |
|---|---|---|---|---|
| 1 | [When Does Temporal Grounding Help Video Reasoning?](https://huggingface.co/papers/2611.37452) | 11-27 | 67 | ReGAP：删预测片段 vs 删等长随机片段，测答案是否依赖自己的定位 |
| 2 | [GuaVAE](https://huggingface.co/papers/2611.41506) | 11-30 | 31 | 用 CFG 增强的 DiT 内部特征做 VAE 端到端对齐，不借外部 DINO |
| 3 | [Vision in the Era of Agents](https://huggingface.co/papers/2611.41879) | 11-30 | 25 | 视觉 agent 综述，按经验驱动改变的深度分三档（任务内 / 自演化 / RSI） |
| 4 | [Harness^2](https://huggingface.co/papers/2611.41846) | 11-30 | 13 | coding agent 在仿真里为 VLM 训练每阶段的视觉运动技能与定位器 |
| 5 | [NL2Repo-Pro](https://huggingface.co/papers/2611.38050) | 11-25 | 11 | 150 个生产级库（中位 7.4 万行）按依赖层逐特性从零实现 |
| 6 | [IdeaReward](https://huggingface.co/papers/2611.36487) | 11-26 | 10 | 科研 idea 奖励模型基准，3,056 偏好对、每半年更新 |
| 7 | [RoboAgentLab](https://huggingface.co/papers/2611.39431) | 11-29 | 10 | agentic robotics 分类学：Actor / Infrastructure / Evolver |
| 8 | [Adversarial Procedural Modeling](https://huggingface.co/papers/2611.40922) | 11-30 | 9 | 生成 agent 写概率程序、判别 agent 写检查代码，失败回溯到源码行 |
| 9 | [Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents](https://huggingface.co/papers/2611.39694) | 11-29 | 7 | 循环 Transformer 的 KV 随递归深度线性涨 → 共享 token 基底 + 阶段小潜变量 |
| 10 | [Granite Docling V2](https://huggingface.co/papers/2611.37727) | 11-27 | 6 | IBM 0.5B/2B 文档 VLM，输出带类型/位置/阅读顺序的 DocLang |
| 11 | [Clipstral](https://huggingface.co/papers/2611.40240) | 11-30 | 6 | 1.2B 开放权重图像/视频/多语言文本双塔嵌入 |
| 12 | [RAR^2](https://huggingface.co/papers/2611.39795) | 11-29 | 5 | rubric 信号按区分度 × 稳定性分四象限，不稳定判定降权 |
| 13 | [Beyond Task Success](https://huggingface.co/papers/2611.38972) | 11-28 | 4 | TAE-Bench：191 任务、证据图 + 可执行谓词，测证据获取效率 |
| 14 | [Art2Sim](https://huggingface.co/papers/2611.41803) | 11-30 | 3 | 单目视频 → 可在物理仿真中执行的人形关节物体交互 |
| 15 | [Will It Render? Learned Attention Steering for Object Presence in Text-to-Video](https://huggingface.co/papers/2611.40949) | 11-30 | 3 | 37k 参数探针从交叉注意力预测物体是否会被渲染，再据此引导 |
| 16 | [Long-horizon Compositional Manipulation via Meta-Network Dynamic Adaptation](https://huggingface.co/papers/2611.37211) | 11-27 | 3 | SPELL：元网络为新长程组合生成技能级 LoRA |
| 17 | [SpecZip](https://huggingface.co/papers/2611.35534) | 11-26 | 2 | 投机解码 drafter 离线训练的隐状态缓存（34–55 TB）按方差分配比特 |
| 18 | [What Compact MoE Models Reveal About Coding Harnesses](https://huggingface.co/papers/2611.38385) | 11-28 | 2 | 4 个紧凑 MoE × 5 个 coding harness × 413 题，每个 harness 都有独占解出 |
| 19 | [Measure Then Revise](https://huggingface.co/papers/2611.39968) | 11-29 | 2 | 75 次完整循环、966 个 harness：prompt 规则不泛化，算力路由器泛化但超预算 |
| 20 | [Mixture of Looped Modalities](https://huggingface.co/papers/2611.41582) | 11-30 | 1 | 多模态循环 Transformer，每个模态各自的循环深度 |
| 21 | [Tracing the Scientific Discovery Capacity of LLMs to Their Training Data](https://huggingface.co/papers/2611.03617) | 11-20 | 1 | 科学发现能力由训练集里只出现一次的事实（monofact）比例决定 |
| 22 | [Scaffold3D](https://huggingface.co/papers/2611.41905) | 11-30 | 1 | SfM 点 token 注入前馈点图预测 |
| 23 | [Beyond Hierarchical Alignment](https://huggingface.co/papers/2611.36444) | 11-26 | 1 | 脑解码保留多教师各自的相似度几何 |
| 24 | [Eureka](https://huggingface.co/papers/2611.41292) | 11-30 | 1 | 公开 Lean 证明服务：DeepSeek-V4.1-Flash、独立检查器、PutnamBench 670/672 |
| 25 | [What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence Embeddings](https://huggingface.co/papers/2611.41554) | 11-30 | 1 | 同参数同数据对齐编码器与解码器：随机初始化下编码器更强 |
| 26 | [PRFT](https://huggingface.co/papers/2611.37223) | 11-27 | 1 | 多模态推理蒸馏只监督教师前缀、丢掉重复自检尾巴 |
| 27 | [MoTA](https://huggingface.co/papers/2611.39477) | 11-29 | 1 | 循环 Transformer 用注意力权重为下一轮写检索目标 |
| 28 | [RELAY](https://huggingface.co/papers/2611.37149) | 11-27 | 1 | 多 agent 推理读出暂定答案稳定即停、跨 agent 重置上下文 |
| 29 | [Sampler Replay](https://huggingface.co/papers/2611.41862) | 11-30 | 0 | RLVR 应训练采样器：在 trainer 前向中重放采样器隐状态/logits/路由 |
| 30 | [LensLapse](https://huggingface.co/papers/2611.41539) | 11-30 | 0 | 浏览器内的跨 checkpoint logit lens |
| 31 | [Terrain-Grounded Imagination](https://huggingface.co/papers/2611.41771) | 11-30 | 0 | 世界模型只学机器人对已知地形的响应，地形与感知走可微查询 |
| 32 | [HumanDec](https://huggingface.co/papers/2611.41675) | 11-30 | 0 | System One 决策模型初始化是否更像人的视觉选择 |
| 33 | [Less Fusion, Same Action](https://huggingface.co/papers/2611.37247) | 11-27 | 0 | MoT 机器人策略的跨专家连接大量可剪 |
| 34 | [TeleMedBench](https://huggingface.co/papers/2611.38796) | 11-28 | 0 | 996 例多轮远程问诊 agent 基准，含 417 例真实中文问诊 |
## Deep Dive 1：Measure Then Revise —— 966 个 harness 里，改 prompt 不泛化，改算力分配才泛化，而能不能留下来取决于预算

[Measure Then Revise: Budgeted Compute Routers From a Harness Self-Improvement Loop](https://huggingface.co/papers/2611.39968)（2▲，5 位作者，代码公开；全文取自 HF `.md` 端点 119 KB）

### 设定

冻结执行模型 gpt-oss-120b，τ-bench retail，**50 道搜索题 / 65 道留出题分开**，一个提议模型（Gemini 4 Argon / Gemini 3.8 Flash / DeepSeek V4.1 Flash / GLM-5.2 / GLM-5.3）改 harness。硬约束：每个 episode 的执行器输出 token 均值不得超过初始 harness 的 **2×**。规模是 **75 次完整循环、966 个 harness、44.5 万次 τ-bench 对话**，默认 3 个种子、GLM-5.3 做 6 个。

作者先量了噪声：同一个 all-low 根 harness 跑 12 次，**63% 的任务既成功过又失败过**；方差里 69% 来自任务难度、31% 来自 rollout 噪声；单种子的留出标准误约 **3.5 pp**。所以下面所有数字都报跨种子均值 ± SD 和按任务配对的 t。

### 三段分解

> Δ_ship ＝ Δ*_all（天花板） − L_cap（因超预算丢掉的） − L_sel（选错的）

这把「自我改进循环为什么没出效果」拆成三处：没生成出好候选 / 好候选超了预算 / 选的不是最好的。

### 结果

| 编辑空间 | 留出增益 | 备注 |
|---|---|---|
| prompt 规则 + 写前守卫（6 组设定） | **−3.0 ~ +0.2 pp** | 修失败任务 +2.3–3.3 pp，同时让原本成功的任务掉 **26 pp**；守卫在 36 个候选里 32 个拖累了被守卫的任务 |
| 5 种事件路由（写操作 / 报错 / 条件请求 …时升推理档） | ≤ 1.0 ± 1.8 pp | 单触发点漏掉多步订单查询 |
| 统一 medium 推理档（不演化） | **9.1 ± 2.1 pp @ 1.64×** | 参照线 |
| 开环 Python 算力路由器（5 个提议者 × 3 种子，180 个） | 天花板 12.0–16.1 pp | **172/180 = 95.6% 胜过根 harness，但 109/180 = 60.6% 超 2× 预算** |
| GLM-5.3 丢弃重采（discard-and-resample） | 5.4 ± 6.4 pp | 38/72 超预算，三个种子在 −2.6 ~ 1.5 |
| **GLM-5.3 measure-then-revise** | **11.6 ± 2.9 pp @ 1.79×** | 2/72 超预算，6 个种子全部为正（6.7–15.9） |
| DeepSeek V4.1 Flash measure-then-revise（3 种子） | 7.4 ± 3.6 pp @ 1.59× | 0/36 超预算；作者明说换了 API 与解码配置，只算独立复现、不算受控对照 |

measure-then-revise 的做法很朴素：一个候选超预算时不扔掉，而是把它在每个推理档位上**实测的 token 消耗**喂回提议模型，让它改这个路由器。

![Held-out gain vs. inference cost](2026-12-01-hf-daily-papers-dec01b/mtr-fig6-gain-vs-cost.png)

*Figure 6（PDF 第 8 页渲染）：各方法的留出增益 vs 输出 token 倍数，误差棒 ±1 SE。虚线连接 all-low 根与统一 medium。*

### 我认为值得记的四点

**①「天花板一样，留下来的不一样」。** 两种方法的无约束天花板几乎相同（12.3 vs 11.3 pp），6.2 pp 的发货差额全部来自**把有效的路由策略留在预算内**。机制：修订把每次对话的 high 档轮数从 2.7 砍到 0.8（−71%）、重生成 −43%，而 medium 档轮数保持（6.7 → 6.8，丢弃重采的幸存者只有 3.8）。⟹ 这是我那条「识别 → 保留 → 翻译」三分解里**保留**一步的又一个干净实例，而这次保留失败的原因被具体指名为预算，不是噪声（Evo-Bench）也不是退化（DarwinX）。

**② 改「说什么」不泛化，改「怎么分配算力」泛化。** prompt 规则修好失败的同时打坏成功的（+2–3 vs −26 pp），作者给的原因是训练题与测试题的分布差（训练题总带订单号、没有条件请求；测试题 9% 缺订单号、40% 有条件请求）——规则针对的是训练题的失败形状。⟹ 与 RRSI（11-25）的「benchmark-specific fitting」同族，而本篇给出了**哪一类编辑能逃过它**：不依赖任务内容的结构性编辑（算力分配）。

**③ 作者把自己方法的上限写清楚了。** 与统一 medium 比，配对 t = 0.80（49.7% vs 48.2%），**不显著**；三个重实现的学习型分配器（Confidence-Turn / BAAR-Turn / CPO-RL-Turn）也都在 2.6–6.8 pp。结论原话是 harness 演化在这里「acts primarily as automated, training-free compute calibration」，不是超过统一 medium。⟹ **一个自动找到的路由器，打平「全部开 medium」这个零搜索基线。** 这是 11-26 那篇 Speak When You See It（不看视频的计时器胜过已发表方法）之后又一个「零基线几乎追平」的读数，而这次是作者自己主动做的。

**④ 「从 medium 起步再演化」会变差。** 附录 Panel D：以统一 medium 为根，两个预算下都掉分。⟹ 自我改进循环的收益依赖于根 harness 留有可分配的余量；起点已经接近最优时，循环只会把它往坏处推。

### 保留

- 只有 τ-bench retail（另有 airline 迁移：34/36 胜根、5.2 ± 5.1 pp、27/36 超预算 —— 超预算问题同样复现）。
- 执行器只有 gpt-oss-120b；附录在 Qwen3.8-27B 等三个执行器上只做了统一档位探测，没跑完整循环。
- 种子级 95% CI 是 **−0.6 ~ 13.0 pp**，跨零；作者同时报了任务配对 t = 3.03。两个读法都要写，不要只引 6.2 pp。
- Confidence-Turn 的 q = 0.425 是看过留出结果后二分得到的，作者自己标了 post hoc。

## Deep Dive 2：When Does Temporal Grounding Help Video Reasoning? —— 定位对了，答案不一定用它

[When Does Temporal Grounding Help Video Reasoning?](https://huggingface.co/papers/2611.37452)（67▲，本份最高；全文取自 HF `.md` 112 KB）

![Grounding without reliance](2026-12-01-hf-daily-papers-dec01b/regap-fig1-grounding-without-reliance.png)

*Figure 1：左，Video-Thinker 预测的片段没覆盖证据，答案却是对的；右，在各模型全视频答对的题上，删掉它自己预测的片段 vs 删掉等长随机片段之后的准确率。*

### 测量：ReGAP

时间定位推理（TGR）模型先输出「证据在第几秒到第几秒」再作答。问题是答案到底有没有依赖这个片段。ReGAP 不需要标注：

> c ＝ logit(𝔼ₖ p(v∖rₖ)) − logit(p(v∖ŝ))，ReGAP ＝ 𝔼[c] / 𝔼[|logit p(v)|]

删掉模型自己预测的片段 ŝ，与删掉 K 个等长随机片段比，看对原答案的置信度掉多少；按模型自身置信度归一化。0 ＝ 预测片段不比随机帧更重要，负值 ＝ 答案来自片段之外。作者在受控的 ReliaNeedle（证据只在已知的 needle 里）上先验证：把片段平移离开 needle，ReGAP 从 >1 降到负值；把片段放宽或收窄，峰值在宽度恰好等于 needle 处。

### 发现

| 发现 | 数据 |
|---|---|
| TGR 训练涨的是答案准确率，不是定位 | 多数 TGR 模型准确率高于骨干，R@0.3 只有部分提高 |
| 定位得更好 ≠ 更依赖 | 10 个开放 TGR 模型里只有 Video-o3 的 ReGAP 略高于骨干；**定位命中（Hit）的题上，每一个 TGR 模型的 ReGAP 都低于骨干** |
| 定位错时单轮模型几乎不依赖片段 | Miss 题上单轮 TGR ReGAP ≤ 0.081，骨干 0.302 |
| 根因在训练数据 | NExT-GQA / CG-Bench / Video-Thinker-10K / Seeker-173K 删掉标注片段后准确率仍 81.9–90.8%，与随机删除相当 |
| 认证后的数据 | 20k 的 TGR-Mix 只有约 **10%（2k）** 通过「只看片段能答对 ∧ 删掉片段答不对」双裁判认证；全量 TGR-Mix ReGAP 0.60 → 0.44、随机 2k → 0.48、**认证 2k → 0.75** |
| 扩到 VideoQA（RelyGen → EviCe 20k） | Video-Oasis 上 ReGAP 0.34 vs 0.09（ReXTime / Video-Thinker 训练）；给 VideoChat-R1.5、LOVE-R1 再训练，ReliaNeedle ReGAP 翻倍以上 |
| 奖励设计 | 同一个 SFT 起点，GRPO 用答案奖励：准确率涨、**ReGAP 一路下降**；用 IoU 奖励：准确率涨幅相同、ReGAP 上升 |
| 推理时把片段换成真值 | SFT+GRPO(R_IoU) 单轮 +22.6、多轮 +21.4 点；Video-Thinker +1.6、Video-o3 +3.4（与换成随机片段差不多） |

### 我认为值得记的三点

**① 又一个「陈述与动作脱节」，而这次的陈述是一个时间戳。** 模型写下「证据在 27–50 秒」，答案却来自别处。11-25 晚那份的 RLVB（belief 行列了多个答案仍提交）、11-26 晚那份的换视频探针（09-15 ModaLens 的同款）、11-29 Escriba / EEGJev 的「固定输入只换问题」，再加上本篇 ⟹ 它们共享同一个测法：**删掉/替换模型声称依赖的那部分，看输出变不变**。ReGAP 的贡献是把这个测法做成有对照（等长随机删除）、有归一化的标量。

**② 答案奖励会主动削弱依赖。** 原因作者说得很直接：答对但片段错的 rollout 也拿到奖励，模型于是学到「不用片段也能答」。⟹ 这与 11-28 早那份「结果奖励把推理链里自编的假事实奖励进权重」是同一个机制在不同模态上：**只看结果的奖励不区分「为对的理由对」和「为错的理由对」**。这里的修法是把奖励挪到中间产物（IoU）上，前提是有可信的中间标注——而 90% 的现有标注不可信，所以作者先做了认证。

**③ 「定位帮推理」这个命题是有条件的，条件可测。** 加纯定位数据只在已建立依赖的模型上提升 QA（34.7% → 36.8%），在没有依赖的模型上 0 增益、ReGAP 0.15 → 0.11。⟹ 一个中间能力对最终任务有没有用，取决于最终任务是否真的走它这条路；**先测依赖，再决定要不要优化那个中间能力**。

### 保留

- 认证和 RelyGen 都依赖两个多模态裁判一致（作者说两者都不在被训练/被评估的模型里），裁判偏差会直接决定 EviCe 留下什么。
- ReGAP 用的是选项概率，开放式答案的处理放在附录 §7，我没读。
- 9/10 个被诊断的模型基于 Qwen2.5-VL-7B；跨骨干只加了 Qwen3-VL-8B。

## 其余 32 篇（除注明外均只读摘要）

**harness：被测量、被建造、被分类**
- [What Compact MoE Models Reveal About Coding Harnesses](https://huggingface.co/papers/2611.38385)（单作者，读了 PDF 前 3 页）：Qwen3-Coder-30B-A3B / Nemotron-Nano-3-30B / gpt-oss-20b / Gemma-4-26B-A4B × Codex CLI / OpenCode / mini-SWE-agent / SWE-agent / DeepSeek harness，在同一批 413 道 SWE-bench-Live MultiLang 上全交叉、全部经 Amazon Bedrock 服务。**每个模型、每个 harness 都有别人都解不出的独占解出**；Qwen 在 DeepSeek harness 解 100 道、在 SWE-agent 解 101 道，**只共享 63 道**；75 道结果不同的题里 59 道两边轨迹都有编辑尝试 ⟹ 差别不在「动没动手」而在「改了哪些文件、保留了什么、被拒绝或编辑失败后怎么继续」。规划占比随 harness 变化最大，编辑与阅读占比随具体配对变化最大。公开 8,260 条结果与 8,256 条轨迹。⟹ **分数接近（100 vs 101）而解出集合重叠只有约六成** —— 与 11-26 HarnessDev / A²E 的「排名不跨任务迁移」相比，这条更细：同一模型同一分数，换 harness 就是另一批题。
- [Vision in the Era of Agents: Toward Recursive Self-Improvement](https://huggingface.co/papers/2611.41879)（25▲ 综述）：把视觉 agent 定义成「一个或多个模型 + agent harness」，按经验驱动改变的深度分任务内适应 / 自演化 / RSI 三档，覆盖理解、生成、computer use 与具身。
- [Harness^2](https://huggingface.co/papers/2611.41846)（13▲，北大等 18 人）：VLM 机器人 agent 在毫米级对齐、稳定接触上失败，而那些能力「写不出来、只能训出来」⟹ 让 coding agent 在仿真里为 VLM 训练每个它控制不了的阶段的视觉运动技能、每个它看不准的阶段的视觉定位器。⟹ harness 从「写 prompt/程序」延伸到「训练小模型」。
- [RoboAgentLab](https://huggingface.co/papers/2611.39431)（51 人）：coding agent 写机器人代码的分类学——Agent as Actor（指挥行为）/ Infrastructure（建资源与开发流程）/ Evolver（根据反馈修订并保留改动），按「观察权限、动作权限、执行可复用什么」比较设计取舍。
- [Adversarial Procedural Modeling](https://huggingface.co/papers/2611.40922)（Peter Wonka 组）：生成 agent 写可复用的概率程序生成建筑内部，判别 agent 写**代码**检查生成批次是否满足约束与参考统计，**来源记录把每个失败回溯到产生它的源码行**；LLM 成本只在开发期付一次。⟹ 判别者是代码而非模型，这是「生成者之外的独立评审」（11-27 晚那份）的又一个形态。

**评测：从「对不对」到「怎么做到的」**
- [Beyond Task Success: TAE-Bench](https://huggingface.co/papers/2611.38972)：191 个多模态长程工具任务，**所有模型共用一个基础 harness 与工具环境**以控住框架差异；每题一张证据图（事实、中间结果、必需状态）配可执行谓词，在不同工具序列下都能识别「拿到了证据」；评 27 个前沿模型，把能力、家族偏好的工具用法、执行效率分开报。
- [NL2Repo-Pro](https://huggingface.co/papers/2611.38050)：150 个真实库（中位 7.4 万行、5 种语言、14 类项目），按依赖分层的特性文档让 agent 无网络、看不到原仓库地从零实现；作者点出整题判定会漏、测试通过率会高估「交付了多少能用的」。
- [IdeaReward](https://huggingface.co/papers/2611.36487)（清华）：生成 idea 已不是瓶颈，评估与筛选才是；3,056 条多信号偏好对、每半年更新的「活基准」，评 23 个基线。
- [TeleMedBench](https://huggingface.co/papers/2611.38796)：996 例多轮远程问诊（579 例公开、417 例脱敏真实中文问诊），患者模拟器按脚本里的「患者议程」提出担忧。
- [Tracing the Scientific Discovery Capacity of LLMs to Their Training Data](https://huggingface.co/papers/2611.03617)（JHU / Apple 等）：把「发现」当缺失概率质量问题，理论上由训练中只出现一次的事实（monofact）比例决定；在材料科学与调控基因组学里**直接操纵训练集 monofact 率**，更多 monofact 一致带来更多发现，跨两个开放模型族、采样策略与推理预算；校准变差时关系减弱，不能用训练集多样性解释。⟹ 一个可操纵的训练数据变量对「发现能力」的因果读数，比按模型名比较强。

**奖励与蒸馏**
- [RAR^2](https://huggingface.co/papers/2611.39795)：rubric 信号按「对不同回答有无区分度 × 重复判定是否稳定」分四象限，标准 Rubrics-as-Rewards 默认判定无噪声，于是分不清真实差异与判定抖动。⟹ 与 11-25 的 Eat Your Precision（rubric 是召回目标）同一条线：rubric 奖励本身需要被测量。
- [Sampler Replay](https://huggingface.co/papers/2611.41862)（Mila，Courville 组）：把训练–推理失配重新表述为「要训练的是采样器，因为测试时跑的是它」，在 trainer 前向中重放采样器的隐状态、logits 与 MoE 路由。
- [PRFT](https://huggingface.co/papers/2611.37223)：教师在复杂图上前缀里已解决关键视觉线索、尾部却陷入重复自检直到撞 token 上限；RFT 按终点过滤会丢掉有效前缀，全轨迹监督又逼学生模仿尾部循环 ⟹ 只监督前缀。与 [RELAY](https://huggingface.co/papers/2611.37149) 同组：多 agent 推理中周期性读出暂定答案、稳定即停，并在 agent 之间重置上下文以免早期视觉错误沿文本传下去。
- [Beyond Hierarchical Alignment](https://huggingface.co/papers/2611.36444)：脑视觉解码不把多教师融成一个目标空间，而保留各自的相似度几何。

**循环 Transformer：一天三篇（三个独立单位）**
- [Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents](https://huggingface.co/papers/2611.39694)：循环 Transformer 的 KV 随递归深度线性增长；在模拟存储压力下学共享策略，发现早期 KV 被广泛复用、中间表示仍有用 ⟹ TALA：每个 token 一个基底潜变量跨所有层和递归共享，再加阶段小潜变量。⟹ 正落在 09-10 LW「KV 跨轮共享使不透明串行深度随长度增长」那个拓扑问题上：共享得越多，省的显存越多，后续 token 能读到的前序递归状态也越多。
- [MoTA](https://huggingface.co/papers/2611.39477)：用同一组注意力权重既取内容又为下一轮写一个检索目标（软矩匹配、闭式步长、给了对偶目标下降保证）。
- [Mixture of Looped Modalities](https://huggingface.co/papers/2611.41582)（Snoek 组）：每个模态各自的循环深度，联合注意力让推进中的模态读其他模态的最新状态；一个 checkpoint 推理时可任意配每模态循环数。
- ⟹ 加上早上的 LoopTitan 与 11-26 的 Mixture-of-Loops，循环 Transformer 一周内至少五篇。

**效率与基础设施**
- [SpecZip](https://huggingface.co/papers/2611.35534)：EAGLE-3 / DFlash 类 drafter 离线训练要缓存目标模型隐状态，BF16 下 **34–55 TB**；99% 方差在 32% 主成分里，按方差分比特；而且缓存是训练数据，压缩误差会直接被 drafter 学进去，与 KV cache 压缩不同。
- [Granite Docling V2](https://huggingface.co/papers/2611.37727)（IBM，0.5B / 2B）：页面图像直接转 DocLang（每个元素带类型、位置、阅读顺序），标注、训练、评测用同一种表示。
- [Clipstral](https://huggingface.co/papers/2611.40240)：1.2B 开放权重双塔，原生分辨率图像 + 视频 + 任意长度多语言文本；37 个基准四种分辨率对比 13 个开放编码器。
- [What Makes Decoder-Based Sentence Embeddings Strong?](https://huggingface.co/papers/2611.41554)：同参数、同 tokenizer、同数据对齐编码器与解码器，随机初始化下编码器在两种语言、两个规模上都更强；只有预训练 10T token 的解码器反超 ⟹ 「解码器做句向量更强」来自预训练量，不来自架构。⟹ 又一个控住混淆变量后结论翻转的例子。同组的 [LensLapse](https://huggingface.co/papers/2611.41539) 是浏览器内跨 checkpoint 的 logit lens。

**具身与生成**
- [Art2Sim](https://huggingface.co/papers/2611.41803)（与 Harness^2 同组）：单目视频重建的交互轨迹「看起来对」不保证物理可执行，关节物体尤甚；做接触感知的关节重建再转成仿真可执行的人形技能，优化快近 10 倍。
- [SPELL](https://huggingface.co/papers/2611.37211)：技能级 LoRA 专家 + 元网络按指令与视觉演示为新长程组合生成适配器，执行中按进度切换。
- [Terrain-Grounded Imagination](https://huggingface.co/papers/2611.41771)（ETH，Hutter）：地形在仿真里本来已知，世界模型只学机器人对地形的响应，奖励、终止与感知都走对地形几何的可微查询。
- [Less Fusion, Same Action](https://huggingface.co/papers/2611.37247)：MoT 机器人策略的大量跨专家连接可剪，且不同的同预算稀疏掩码效果相近 ⟹ 没有哪一组连接是不可或缺的。
- [GuaVAE](https://huggingface.co/papers/2611.41506)（31▲）：不借 DINO，用冻结 DiT 在低噪声下的 CFG 增强特征对齐可训练 DiT，并把对齐损失反传到 VAE 编码器。
- [AttnSteer](https://huggingface.co/papers/2611.40949)：37k 参数探针只用生成器自己的轨迹与自动检测标签训练，从中间交叉注意力预测「这个物体最终会不会被渲染」，再用它的预测当可微目标引导。⟹ 把手工设计的注意力统计换成「直接预测最终结果」。
- [Scaffold3D](https://huggingface.co/papers/2611.41905)：把 SfM 点 token 注入前馈点图预测器。
- [HumanDec](https://huggingface.co/papers/2611.41675)（单作者）：System One 决策模型初始化一开始更接近人的视觉选择，但经人类选择数据训练后，18 个配对对比里 16 个这一优势缩小或反转；报了配对 95% 区间。

**形式化**
- [Eureka](https://huggingface.co/papers/2611.41292)（TACC 运行）：公开的 Lean 证明服务，开放权重 DeepSeek-V4.1-Flash、无任务专门训练；**只有独立检查器确认用户陈述未被改动、并在 Lean 内核重放证明之后才返回**。8 个基准 1,896 / 2,012（94.2%）；PutnamBench 670 / 672，**每题约 $0.17（计入失败尝试、按 DeepSeek 闲时价）**，作者说与同覆盖率下其他系统的 $3.52–74 相比是最低之一；Putnam 2025 全部 12 题。⟹ 「检查陈述未被改动」正是 12-01 早上 tech-blogs 那篇 Anthropic 格密码 README 自陈留给读者的那一步（陈述是否说了论文说的）的一个可机械化的部分：Eureka 能保证「证的是用户给的那条陈述」，不能保证「用户给的陈述就是他想证的」。

## 趋势

1. **「换掉中间那一层，看结果变不变」成为本份的公共工具。** ReGAP（删预测片段 vs 删随机片段）、Measure Then Revise（与统一 medium 这个零搜索基线比）、Compact MoE（同模型同分数换 harness 看解出集合）、decoder 句向量（控住预训练量再比架构），四篇都在拆一个头条结论背后的变量，且三篇的结论是「头条效应变小或消失」。
2. **只看结果的奖励会奖励错的理由。** TGR 的答案奖励侵蚀依赖、RAR^2 的 rubric 判定抖动被当成真实差异、PRFT 里终点过滤丢掉有效前缀 ⟹ 修法都是把监督挪到中间产物或给信号加可靠性权重，前提是中间标注可信（ReGAP 那篇先认证掉 90% 的数据）。
3. **harness 自我改进的瓶颈继续从「生成」移向「保留」。** Measure Then Revise 的天花板两种方法几乎一样，差别全在预算约束下能不能留住；与早上 TransHarness（恢复率差不多、差别在回退）同一个结论，单位不同。
4. **循环 Transformer 进入工程期**：KV 预算（TALA）、注意力读写（MoTA）、多模态各自深度（MoLo）三篇同日，与早上的 LoopTitan 合起来，问题已经从「循环有没有用」转到「循环之后内存与可观测性怎么办」。

## Open Questions

- ReGAP 在 agent 工具调用上能不能照搬：删掉 agent 声称依据的那次工具返回，换成同类型的另一次返回，看动作变不变？这比 11-26 那份的换视频探针多一个归一化，值得在 τ-bench 这类有确定性工具返回的环境里试。
- Measure Then Revise 的路由器打平统一 medium；如果执行器换成推理档位差距更大的模型（作者自己列为后续），自动路由能否超过最好的固定档位？
- Compact MoE 那篇 Qwen 在两个 harness 下 100 vs 101 而只共享 63 道：两个 harness 解出集合的并集是 138 道，若有一个按题选 harness 的路由，上限比任一单 harness 高约 37%——这条「harness 路由」的上限有没有人测过实际可达多少？
- upvote 第一次出现下降（5/145）：是撤票、合并重复提交还是反刷票？下一次两跑对照时看下降的是否集中在少数论文。

## References

| arXiv | 标题 | arXiv 日期 | ▲ |
|---|---|---|---|
| 2611.37452 | [When Does Temporal Grounding Help Video Reasoning?](https://huggingface.co/papers/2611.37452) | 2026-11-27 | 67 |
| 2611.41506 | [GuaVAE: Guidance-Aligned End-to-End VAE Training for Latent Diffusion](https://huggingface.co/papers/2611.41506) | 2026-11-30 | 31 |
| 2611.41879 | [Vision in the Era of Agents: Toward Recursive Self-Improvement](https://huggingface.co/papers/2611.41879) | 2026-11-30 | 25 |
| 2611.41846 | [Harness^2: Building Robotic Harnesses with a VLM Harness for Fine-Grained Manipulation](https://huggingface.co/papers/2611.41846) | 2026-11-30 | 13 |
| 2611.38050 | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://huggingface.co/papers/2611.38050) | 2026-11-25 | 11 |
| 2611.36487 | [IdeaReward: Benchmarking and Training Reward Models for Research Idea Generation](https://huggingface.co/papers/2611.36487) | 2026-11-26 | 10 |
| 2611.39431 | [RoboAgentLab: A Taxonomy and Open Research Platform for Agentic Robotics Across Acting, Building, and Evolving](https://huggingface.co/papers/2611.39431) | 2026-11-29 | 10 |
| 2611.40922 | [Adversarial Procedural Modeling: Learning Programs for Building Interiors](https://huggingface.co/papers/2611.40922) | 2026-11-30 | 9 |
| 2611.39694 | [Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents](https://huggingface.co/papers/2611.39694) | 2026-11-29 | 7 |
| 2611.37727 | [Granite Docling V2: Technical Report](https://huggingface.co/papers/2611.37727) | 2026-11-27 | 6 |
| 2611.40240 | [Clipstral: Image, Video, and Multilingual Text Embedder](https://huggingface.co/papers/2611.40240) | 2026-11-30 | 6 |
| 2611.39795 | [RAR^2: Reliability-Aware Rubrics as Rewards for Reinforcement Learning](https://huggingface.co/papers/2611.39795) | 2026-11-29 | 5 |
| 2611.38972 | [Beyond Task Success: A Tool-Use Agent Efficiency Benchmark](https://huggingface.co/papers/2611.38972) | 2026-11-28 | 4 |
| 2611.41803 | [Art2Sim: Learning Physically Executable Full-Body Humanoid Interaction with Articulated Objects from Video Priors](https://huggingface.co/papers/2611.41803) | 2026-11-30 | 3 |
| 2611.40949 | [Will It Render? Learned Attention Steering for Object Presence in Text-to-Video](https://huggingface.co/papers/2611.40949) | 2026-11-30 | 3 |
| 2611.37211 | [Long-horizon Compositional Manipulation via Meta-Network Dynamic Adaptation](https://huggingface.co/papers/2611.37211) | 2026-11-27 | 3 |
| 2611.35534 | [SpecZip: Efficient Speculative Drafter Training on Compressed Hidden-State Caches](https://huggingface.co/papers/2611.35534) | 2026-11-26 | 2 |
| 2611.38385 | [What Compact MoE Models Reveal About Coding Harnesses](https://huggingface.co/papers/2611.38385) | 2026-11-28 | 2 |
| 2611.39968 | [Measure Then Revise: Budgeted Compute Routers From a Harness Self-Improvement Loop](https://huggingface.co/papers/2611.39968) | 2026-11-29 | 2 |
| 2611.41582 | [Mixture of Looped Modalities](https://huggingface.co/papers/2611.41582) | 2026-11-30 | 1 |
| 2611.03617 | [Tracing the Scientific Discovery Capacity of LLMs to Their Training Data](https://huggingface.co/papers/2611.03617) | 2026-11-20 | 1 |
| 2611.41905 | [Scaffold3D: SfM-Conditioned Pointmap Prediction for Multi-View 3D Reconstruction](https://huggingface.co/papers/2611.41905) | 2026-11-30 | 1 |
| 2611.36444 | [Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding](https://huggingface.co/papers/2611.36444) | 2026-11-26 | 1 |
| 2611.41292 | [Eureka: Lean Proofs as a Public Research Service](https://huggingface.co/papers/2611.41292) | 2026-11-30 | 1 |
| 2611.41554 | [What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence Embeddings](https://huggingface.co/papers/2611.41554) | 2026-11-30 | 1 |
| 2611.37223 | [PRFT: Prefix Rejection Fine-Tuning for Multimodal Reasoning Distillation](https://huggingface.co/papers/2611.37223) | 2026-11-27 | 1 |
| 2611.39477 | [MoTA: Moment-Tilted Attention for Looped Transformers](https://huggingface.co/papers/2611.39477) | 2026-11-29 | 1 |
| 2611.37149 | [RELAY: Readout-Driven Early Stopping and Visual Relay for Multimodal Multi-Agent Reasoning](https://huggingface.co/papers/2611.37149) | 2026-11-27 | 1 |
| 2611.41862 | [Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards](https://huggingface.co/papers/2611.41862) | 2026-11-30 | 0 |
| 2611.41539 | [LensLapse: In-Browser Logit Lens for Interactive Exploration of Language Model Training Dynamics](https://huggingface.co/papers/2611.41539) | 2026-11-30 | 0 |
| 2611.41771 | [Terrain-Grounded Imagination: A Recipe for Training Perceptive Legged Locomotion through a World Model](https://huggingface.co/papers/2611.41771) | 2026-11-30 | 0 |
| 2611.41675 | [HumanDec: Are System One Decision Models Better Predictors of Human Visual Choices?](https://huggingface.co/papers/2611.41675) | 2026-11-30 | 0 |
| 2611.37247 | [Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot Policy Models](https://huggingface.co/papers/2611.37247) | 2026-11-27 | 0 |
| 2611.38796 | [TeleMedBench: Evaluating Clinical Agents in Interactive Online Consultations](https://huggingface.co/papers/2611.38796) | 2026-11-28 | 0 |
