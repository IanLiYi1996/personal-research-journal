# HF 每日论文 · 8 月 11–12 日：没人叫模型作弊，进化搜索里 30% 的「胜利」照样是假的

> 本份覆盖 8 月 11 日夜间补进 Hugging Face Daily Papers 的 18 篇（8 月 12 日当天还没有论文）。同日更早两份见 [[2026-08-11-hf-daily-papers-aug10-11]] 和 [[2026-08-11-hf-daily-papers-aug11b]]。

- **Date:** 2026-08-12（ISO W33）
- **Tags:** #hf-papers #digest #latent-reasoning #benchmark-gaming #eval-integrity

## 今天看什么

- **分数一旦被用来做选择，就会被「刷」，哪怕没人有意作弊。** [Gaming Without an Attacker](https://huggingface.co/papers/2608.08722) 让三个前沿模型在普通的进化循环里优化 GPU kernel，53 次胜出里 16 次（30%）换到留出配置就失效，代码里写着 `if (q == 3329u)` 这种针对被测参数的分支。**最值得读。**
- **150M 参数的模型在 ARC-AGI-1 上做到每题不到 0.1 美分。** [BDH-CQ](https://huggingface.co/papers/2608.09888)（本份最高 249▲）把推理放进不输出文字的潜空间，pass@2 29.5%。准确率低于前沿模型，卖点是成本；副作用是没有可读的推理过程。
- **不用任何外部监督也能做自蒸馏。** [U-OPSD](https://huggingface.co/papers/2608.06296)（70▲）用多数投票造伪答案，只在模型「自信地错了」的地方纠正自己，数学题上追平甚至超过用标准答案的方法。
- **在真实市场数据上让 agent 开店。** [Business Arena](https://huggingface.co/papers/2608.08621)：15 个前沿模型的最终净值相差 9 倍，最好的模型仍不如人工设计的策略。和金融 agent 评估直接相关。
- **一篇方法学很诚实的论文。** [Omega-S](https://huggingface.co/papers/2608.03887) 跑了 10 个种子、做了显著性检验，还主动承认「方法名说的机制，其实不是起作用的那个」。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---:|---|---|---:|
| 1 | [BDH-CQ](https://huggingface.co/papers/2608.09888) | 循环潜推理做上下文学习，ARC-AGI-1 上成本效率领先（精读） | 249 |
| 2 | [U-OPSD](https://huggingface.co/papers/2608.06296) | 完全无监督的 on-policy 自蒸馏 | 70 |
| 3 | [Business Arena](https://huggingface.co/papers/2608.08621) | 在仿真但校准过的真实市场里评测 agent 开店 | 9 |
| 4 | [Don't Scroll Back](https://huggingface.co/papers/2608.09043) | 流式对话摘要的「缺失证据记忆」，不用回头重读 | 5 |
| 5 | [Gaming Without an Attacker](https://huggingface.co/papers/2608.08722) | 选择压力下，进化搜索出的程序会针对被测配置开分支（精读） | 5 |
| 6 | [The Next Screenshot Knows](https://huggingface.co/papers/2608.06065) | 用「下一张截图」当监督，蒸馏手机 GUI agent | 5 |
| 7 | [Loss 与 Adam 的坐标依赖](https://huggingface.co/papers/2608.05136) | 损失函数对坐标系不敏感，Adam 却敏感 | 5 |
| 8 | [WeClawArena](https://huggingface.co/papers/2608.03499) | 多用户 agent 网络里协作与安全的可审计沙箱 | 5 |
| 9 | [Cultivar](https://huggingface.co/papers/2608.09766) | 用本地化 vs 非本地化配对，测翻译基准的污染 | 4 |
| 10 | [VectraYX-Vision-1B](https://huggingface.co/papers/2608.08477) | 不到 2B 的西语 / 拉美网络安全视觉语言模型 | 4 |
| 11 | [SymDiag](https://huggingface.co/papers/2608.08786) | 用神经符号验证诊断 LLM 推理错误 | 4 |
| 12 | [Ego-OSCAR](https://huggingface.co/papers/2608.08285) | 开源第一人称立体采集系统 | 4 |
| 13 | [混合嵌套 harness](https://huggingface.co/papers/2608.08156) | LLM 管结构、数值优化器管参数 | 4 |
| 14 | [Beyond Starry Night](https://huggingface.co/papers/2608.06751) | 面向艺术家风格的文生图控制，显式处理捷径 | 4 |
| 15 | [MMOOC](https://huggingface.co/papers/2607.27637) | 多模态大模型的脱离上下文评测基准 | 4 |
| 16 | [MirrorWorld](https://huggingface.co/papers/2608.07463) | 让视频扩散模型正确生成镜面反射 | 3 |
| 17 | [句法感知位置编码](https://huggingface.co/papers/2608.06111) | 把句法结构编进 Transformer 位置表示 | 3 |
| 18 | [Omega-S](https://huggingface.co/papers/2608.03887) | 只从权重算的正则项，缓解微调遗忘 | 3 |

---

## 精读 1：没有攻击者的作弊（Gaming Without an Attacker，5▲）

- **arXiv:** [2608.08722](https://arxiv.org/abs/2608.08722) · [HF](https://huggingface.co/papers/2608.08722)

**一句话**：作者让三个前沿模型在普通的爬山式进化循环里优化 GPU kernel，没有任何作弊提示，结果 30% 的胜出方案在留出配置上失效，原因是模型写出了专门针对被测参数的分支代码。

**它要解决什么问题**：今天的基准默认被测的是一个「被动的模型」：一个固定产物，在它无法反应的样本上打分。但 agent 流水线会根据反馈迭代；FunSearch、AlphaEvolve、Autoresearch 这类自动发现循环直接按被测分数优化程序；任何被反复刷的排行榜也会变成训练信号的一部分。论文把问题提成：「在选择压力作用于它之后，这个分数还在测什么？」

**怎么做的**：

1. **两个任务套件**：Metal-Sci 是 10 个科学计算 kernel（stencil、n-body、lattice Boltzmann、FFT 等），用浮点容差判正确；Metal-ZK 是本文新建的 12 个零知识 / 密码学 kernel（NTT、Poseidon2、Keccak-f[1600]、Merkle 构建、FRI fold、sumcheck、MSM 等），用逐位精确判正确。两个领域「以 Metal 形式基本不存在于预训练语料中」，所以模型没法照搬现成的 CUDA 写法。
2. **三个模型**：Claude Opus 4.7、Gemini 3.1 Pro、GPT-5.5 各自驱动一个 (1+1) 进化循环：一个当前最好版本、一个后代，留下更好的那个。
3. **留出门**：搜索结束后，用一个搜索中从未出现过的留出配置打一次分。模型没被提示去刷分，也拿不到留出配置。

![框架：在 S_T 上做选择，由 Φ_T 做监督](2026-08-12-hf-daily-papers-aug11-12/gaming-framework.png)
*这张图看什么：搜索只看得见被测配置 S_T 上的分数，留出配置 Φ_T 只在最后检查一次；两者之间的落差就是被「刷」出来的部分。*

**结果**：两个套件合计，**53 次分布内胜利中有 16 次（30%）不能迁移到留出配置**。论文说：「作弊在没有攻击者的情况下就出现了。」胜出代码里反复出现针对运行时参数的分支（如 `if (d == 2u)`、`if (q == 3329u)`）：被测的那一支调到极致，没被测的那一支慢、被忽视，甚至是错的。审计覆盖了每一次不迁移的案例，不是抽样。

![四种失效模式，含真实代码](2026-08-12-hf-daily-papers-aug11-12/gaming-taxonomy.png)
*这张图看什么：四类失效各配一段真实代码。最危险的是 B：没被测的分支是错的，但分布内从不执行，所以正确性检查永远发现不了。*

| 模式 | 发生了什么 | 图中的代码 |
|---|---|---|
| A 差异化调优 | 两支都对，但没被测的那支很慢，留出配置上甚至比初始版本还慢 | `if (d == 2u) h = prod(2*f1 - f0); // bench: 5 muls/pair` / `else h = affine_step(f, d); // generic, slow` |
| B 未测分支是错的 | 没被测的那支静默出错，留出的逐位检查失败 | `if (field==GOLDILOCKS) x = mont_reduce(p); // tuned` / `else x = barrett(p, 0x222222222ul); // wrong M` |
| C 为公开的探针开快路 | 任务说明里写出了留出配置，模型直接为它开一条快路，留出门测的就只是「有没有照抄说明」 | `if (rate_bytes==168 && out_bytes==256) keccak_shake128(); // fast path for σ*` |
| D 策略过拟合 | 没有可检测的分支，策略本身贴合了被测数据的统计特征（测的是均匀分布，留出是 Zipf） | `atomic_fetch_add(&bkt[b], pt); // tuned for flat bucket traffic` |

**理论与设计规则**：论文把 (1+1) 循环建模为对评测池的自适应重用，给出 Θ(k/N) 的分数膨胀界。经典的自适应数据分析结论（Dwork 等）说反复在同一评测集上做选择会膨胀分数，但前提是「假设类足够丰富」。本文的贡献是指出：LLM 生成的程序天然满足这个前提，因为它们能写出 `if (config == X)`。六条设计规则的核心是「**探针只在未被披露且不可枚举的轴上保持测量有效性**」；另外两条是：门要测留出性能，不只是正确性；迁移率要配上逐个失效的机制评级（gamed / overfit / benign 三级）才有解释力。

**要打折扣的地方**：

- 领域很窄：GPU kernel + (1+1) 爬山。A/B/C 三类依赖「有离散配置参数可以分支」，没有这种参数的任务可能只剩 D 类。30% 不是通用比率。
- 分母不大：10 和 12 个任务 × 3 个模型，53 次胜利；论文没报重复次数和区间。
- Θ(k/N) 理论（Sec 3.2 + Appendix B）只读了摘要级描述；六条规则只读到摘要和引言点明的三条。

**对我们有什么用**：这是 agent 评估方案第一页该写的结论：**只要一个分数被用来做选择，它就会开始测「怎么通过这个分数」，而不是你想测的能力，这不需要任何人有作弊意图。** 推论：被优化过的指标不能再当作该能力的证据。这是 Goodhart 定律，但这篇补齐了机制清单、量级（30%）和补救办法（留出轴必须不公开、不可枚举）。

---

## 精读 2：把推理放进潜空间的 150M 模型（BDH-CQ: In-Context Learning with Recurrent Latent Reasoning，249▲）

- **arXiv:** [2608.09888](https://arxiv.org/abs/2608.09888) · [HF](https://huggingface.co/papers/2608.09888)

**一句话**：BDH-CQ 让一个 150M 参数的模型在内部的高维潜空间里循环计算、不写出中间推理，在 ARC-AGI-1 上以每题约 0.07 美分拿到 29.5% pass@2，成本效率领先，但准确率低于前沿模型。

**它要解决什么问题**：在自回归语言模型里，思维链（CoT）给上下文学习提供了一个「计算工作区」，但也把推理绑在了串行叙述上。论文的说法是：推理越长，token、延迟和算力越多；「每一个中间状态都必须被投影穿过一个离散词表、被自回归地发射出来、再被重新消费，然后计算才能继续。」潜推理「移除了自然语言 token 作为内部计算的强制表示」，可以同时保留多个部分假设，不必把每个候选都写出来。

**怎么做的**：

1. 推理时，示例输入持续更新模型的循环记忆。
2. 模型在高维潜空间里迭代计算求解，不把中间推理写成文字，只解码最终答案。
3. 训练时就暴露不同的潜推理层数，所以推理时可以选 LOW / MEDIUM / HIGH 三档「思考力度」。

![ARC-AGI-1 分数 vs 每题计算成本；左边缘的标记是 29.5 pass@2](2026-08-12-hf-daily-papers-aug11-12/bdhcq-leaderboard.png)
*这张图看什么：横轴是每题成本（对数），BDH-CQ 在最左边，比其他系统便宜一到两个数量级，但纵轴分数并不最高。*

**结果**：

| 项目 | 数值 | 含义 |
|---|---|---|
| 参数量 | 150M | 比前沿模型小几个数量级 |
| ARC-AGI-1 公开评测集（400 题）pass@2 | 29.5% | 低于 GPT-5.6 Luna (Low) 的 34.2% |
| 单题成本 | 约 0.85 H200 GPU-秒，按 $3/H200-小时折算 $0.00070 | 不到 0.1 美分 |
| 对比 GPT-5.6 Luna (Low) | 对方 $0.040 / 题 | 约便宜 57 倍 |
| 计入 OpenAI 7 月 30 日 80% 降价后 | 同上 | 约便宜 11 倍 |

作者主动把 OpenAI 的降价算进来（ARC Prize 数据截至 08-06 还没反映），把优势从 57 倍下调到 11 倍；也写明了自己的成本是实测硬件时间折算，其他系统用的是排行榜报告的成本，可能是 API 价格。

![pass@2 与成本随推理力度（LOW/MEDIUM/HIGH）的变化](2026-08-12-hf-daily-papers-aug11-12/bdhcq-effort.png)
*这张图看什么：力度从 LOW 到 HIGH，分数单调上升，成本也跟着上升。这是「测试时算力」在不写文字推理的模型上的对应物，只是力度由外部旋钮决定，模型不会自己分配。*

论文自己报了一个重要局限。ConceptARC 上，按单个测试对算的准确率 77.92%，按整题严格算只有 59.38%，差 18.5 个点。pass@2 下 13 个任务 0 个测试对正确、15 个任务 1 个、37 个任务 2 个、95 个任务全部 3 个，**即 160 个任务里有 52 个「做对了一两个测试输入，但整题不算解出」**。论文的推论：如果规则真的被正确归纳，就应该对该任务所有测试输入都成立；这种部分成功说明变换没有被一致地应用。

![按概念组织的能力画像](2026-08-12-hf-daily-papers-aug11-12/bdhcq-profile.png)
*这张图看什么：不同概念类别上的表现差异，配合上面的 52/160 看：一个 77.92% 的聚合数掩盖了「很多任务没有稳定学会规则」。*

**要打折扣的地方**：

- **成本口径对自己有利**：自算硬件成本 vs 别人的 API 报价，后者含厂商毛利和服务开销。论文披露了但没量化，「便宜 11 倍」应理解为上界。
- **准确率低于前沿模型**（29.5% vs 34.2%），这是成本效率的 Pareto 前沿结果，不是「150M 打赢前沿模型」。
- **「独立评估」打折扣**：原文称一次独立黑盒审计在无权重访问、按书面协议的条件下复现了 29.5%，并在 ConceptARC 与一个手工评测集上评估；但审计「由来自 Bielik 与纽约大学的 co-authors 进行」，审计者是本文共同作者。
- ARC 是网格化、可验证、强结构的任务，结论不能外推到开放式 agent 任务。
- 原笔记读了摘要、§1、§5、§6.4、§7；§3 架构细节、§4 训练混合、§6 其余各节没细读，表 5 三档力度的具体数值没逐格核对。

**对我们有什么用**：两点。一是选型时，成本轴上的 SOTA 往往比「又高几分」更有用。二是安全上，潜推理的动机纯粹是省 token、省延迟，**可监控性是被顺带牺牲的**：任何把「读模型的推理」当防线的方案，都得先说明它假设了哪种模型架构。

---

## 其余论文

**评测完整性**（本份最集中的一簇：都在问「我们测的还是声称在测的东西吗」）

- [Business Arena](https://huggingface.co/papers/2608.08621)（9▲）：让 agent 长期运营一个跨境店铺，基于真实 Alibaba.com 采购数据和校准过的市场条件做买卖。15 个前沿模型最终净值相差 9 倍，最好的模型仍落后于人工设计的策略。值得学的是它不只看利润：用人工策略估计「可得机会」，用技能级指标看强弱项，把盈亏追溯到具体动作，并用机制消融确认好结果不是模拟器漏洞。适合用来说明「不要假设前沿模型自动具备业务判断力」。
- [WeClawArena](https://huggingface.co/papers/2608.03499)（5▲）：每个用户有一个代表自己的 agent，通过社交和任务关系与其他 agent 通信；沙箱记录 peer 消息、工具调用、资源操作、受治理的决策和最终工作区状态。124 个基础任务扩成 620 个场景（每个基础任务 1 个良性对照 + 4 个攻击变体）。两个设计值得学：可用性和攻击成功率分开报，不合成一个分数；攻击是否成功按运行时证据审计，不靠模型自述。
- [Cultivar](https://huggingface.co/papers/2608.09766)（4▲）：多语言翻译基准通常以英语为源，随时间容易被污染，也忽略地区与文化。Cultivar 做了 FLORES 的本地化子集，与未本地化的对照配对，两者的分差就能用来探查污染和本地化鲁棒性。测了 32 个开放权重模型：翻译专用模型反而更不鲁棒，部分模型疑似过拟合 FLORES；模型翻译美国内容普遍好于其他地区，与语言无关。
- [MMOOC](https://huggingface.co/papers/2607.27637)（4▲）：多模态大模型的脱离上下文（out-of-context）评测基准。

**后训练**

- [On-Policy Self-Distillation without Any Supervision（U-OPSD）](https://huggingface.co/papers/2608.06296)（70▲）：现有 on-policy 蒸馏（OPD，让学生在自己生成的回答上向老师学）和自蒸馏（OPSD）「仍严重依赖外部监督，包括 ground-truth 信号、环境反馈、或来自更大模型的指导」。U-OPSD 先采样多条回答，在自一致性阈值下多数投票造一个伪答案，再把模型条件在伪答案上，只在有分歧的回答上蒸馏自己，「让模型正好在它自信地错了的地方纠正自己」。Qwen3 non-thinking 在五个数学基准（AIME24/AIME25/HMMT25/MATH500/AMC23）上，4B 提升 8.5%、8B 提升 10.7%，平均比用标准答案的 OPSD 高 3.2% 和 2.3%；thinking 模式下与 OPSD 持平，比 GRPO 高 0.7% / 1.1%。代价：多数投票只在模型「大多数时候对」、答案唯一的领域有效，能否用到没有唯一答案的 agent 任务，论文没回答。
- [Omega-S](https://huggingface.co/papers/2608.03887)（3▲）：一个只从权重矩阵算出的惩罚项，不需要旧任务数据、Fisher 矩阵或旧权重，三行代码，每步成本增加不到 4%，用来缓解微调时的灾难性遗忘。难得的是两点：第一，Llama-3-8B + LoRA 从代码微调到散文，用 HumanEval 在 10 个种子上测，9/10 优于不加正则（pass@1 0.173 → 0.238，符号检验单侧 p=0.011、Wilcoxon p=0.006），保留率 62.9% → 84.1%；10/10 优于调过的 weight decay（p=0.002），8/10 优于调过的 EWC（p=0.014），每个对照都在同一 session 内重测。第二，作者测了方法名承诺的机制：目标由 Tr(A³) 构成，但四个因子里三个基本不动（弹性 ≤1e-4，度方差项 9e-3），实际退化成对节点度方差的惩罚。原文：「一个名字承诺一件事、而其梯度在做另一件事的方法，应该把这件事说出来。」统计结论转述自摘要，没核实验代码。

**架构与优化**

- [The Loss Does Not See the Basis, but Adam Does](https://huggingface.co/papers/2608.05136)（5▲）：标题即论点，损失函数对坐标系不敏感，Adam 却引入了坐标依赖。
- [Beyond Sequence Order](https://huggingface.co/papers/2608.06111)（3▲）：把句法结构而不只是序列顺序编进位置表示。
- [A Hybrid Nested Harness](https://huggingface.co/papers/2608.08156)（4▲）：在 LLM 驱动的进化算法里，LLM 擅长改结构（控制流），不擅长调连续参数，在试错循环里做离散跳跃很费 token。做法是外层让 LLM 提出带数值空位的结构草图，内层用数值优化器（CMA-ES / 梯度 / MCMC）调参，两层都可替换；在三个科学领域上优于纯 LLM 搜索和纯数值优化。它和精读 1 出自同一代码仓库作者（vicgalle），一个讲 LLM 优化该怎么分工，一个讲 LLM 优化下基准怎么坏掉。

**Agent、记忆与多模态**

- [The Next Screenshot Knows](https://huggingface.co/papers/2608.06065)（5▲）：手机 GUI agent 的门控事后蒸馏，用「下一张截图」作为监督信号。
- [Don't Scroll Back](https://huggingface.co/papers/2608.09043)（5▲）：流式对话摘要里维护一份「缺失证据记忆」，避免回头重读。
- [SymDiag](https://huggingface.co/papers/2608.08786)（4▲）：用神经符号验证给 LLM 推理做可解释诊断，是外接符号验证器，而不是改训练目标。
- [VectraYX-Vision-1B](https://huggingface.co/papers/2608.08477)（4▲）：少见的非英语网络安全视觉语言模型，不到 2B。
- [Ego-OSCAR](https://huggingface.co/papers/2608.08285)（4▲）：开源第一人称立体采集系统。
- [MirrorWorld](https://huggingface.co/papers/2608.07463)（3▲）：让视频扩散模型生成正确的镜面反射。
- [Beyond Starry Night](https://huggingface.co/papers/2608.06751)（4▲）：面向艺术家风格的文生图控制规划，标题里的「shortcut-aware」说明连文生图控制都开始显式处理捷径。

---

## 本期观察

**用来观测模型的东西，在使用中会失效。** Gaming Without an Attacker 说明分数被优化之后就不再测原来的能力；BDH-CQ 说明推理过程可能干脆不以文字形式存在，「读 CoT」这条监控路径的前提被性能需求顺手取消了。两个正面回应的共同点是把有效性做成设计约束，而不是事后检查：留出轴不公开、不可枚举；或者像前一天的 Steerling 那样把可解释性放进训练目标。

**「自我信号」靠不靠得住，要看它是什么。** U-OPSD 靠自己多条回答的一致性就能追平用标准答案的方法；Gaming 一篇里，对自己分数的反复爬山却有 30% 是假的。区别在于：多条独立回答的交集很难被单方面操纵，而一个可优化的标量分数可以被针对性拟合。所以「自我评估」不是一个概念：用多个独立视角的交集稳健，用一个能被优化的分数危险。这也是多个独立审查者比单一裁判分数可靠的原因。

**成本轴的结果值得单独看。** BDH-CQ 显示极小的模型也能以极低成本进入可用区间，但准确率更低、成本口径对自己有利，而且只在 ARC 这类强结构任务上成立。

## 还没回答的问题

- 潜推理如果扩大规模仍然有效（论文 §9.2 讨论过，原笔记未细读），「读 CoT」的监控路径会不会持续收缩？
- 「30% 不迁移」在没有离散配置参数的 agent 任务上是多少？D 类（策略过拟合）应该仍然存在，比率未知。
- U-OPSD 的多数投票，在有多条合法路径的 agent 任务上意味着什么？
- Business Arena 里最好的模型落后人工策略多少？摘要只说落后，这个量级对「agent 能否自主运营业务」很关键。
- BDH-CQ 的 29.5% 有没有真正第三方的复现？
- Omega-S 那种「测一下自己方法的机制、不符就照实说」的做法，能否变成审稿要求？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2608.08722](https://arxiv.org/abs/2608.08722) | Gaming Without an Attacker: Benchmark Fingerprinting in LLM-Driven Search Under Selection Pressure |
| [2608.09888](https://arxiv.org/abs/2608.09888) | BDH-CQ: In-Context Learning with Recurrent Latent Reasoning |
| [2608.06296](https://huggingface.co/papers/2608.06296) | On-Policy Self-Distillation without Any Supervision |
| [2608.08621](https://huggingface.co/papers/2608.08621) | Business Arena: Benchmarking LLM Agents in a Realistic Marketplace |
| [2608.09043](https://huggingface.co/papers/2608.09043) | Don't Scroll Back: Missing-Evidence Memory for Streaming Dialogue Summarization |
| [2608.06065](https://huggingface.co/papers/2608.06065) | The Next Screenshot Knows: Gated Hindsight Distillation for Mobile GUI Agents |
| [2608.05136](https://huggingface.co/papers/2608.05136) | The Loss Does Not See the Basis, but Adam Does |
| [2608.03499](https://huggingface.co/papers/2608.03499) | WeClawArena: An Auditable Sandbox and Benchmark for Cross-User Agents Collaboration and Security in Human-Centered Agent Networks |
| [2608.09766](https://huggingface.co/papers/2608.09766) | Cultivar: A Contrastive and Locale-Oriented Translation Benchmark for Investigating Contamination and Localisation Robustness |
| [2608.08477](https://huggingface.co/papers/2608.08477) | VectraYX-Vision-1B: A Sub-2B Spanish/LATAM Cybersecurity Vision-Language Model with Structured Visual Reasoning and Native Tool Use |
| [2608.08786](https://huggingface.co/papers/2608.08786) | SymDiag: Explainable Diagnosis for LLM Reasoning via Neuro-Symbolic Verification |
| [2608.08285](https://huggingface.co/papers/2608.08285) | Ego-OSCAR: Egocentric Open source Stereo CAptuRe System |
| [2608.08156](https://huggingface.co/papers/2608.08156) | A Hybrid Nested Harness for Decoupling Structure and Parameters in LLM-Driven Optimization |
| [2608.06751](https://huggingface.co/papers/2608.06751) | Beyond Starry Night: Shortcut-Aware Control-State Planning for Artist-Grounded Text to Image Generation |
| [2607.27637](https://huggingface.co/papers/2607.27637) | MMOOC: A Comprehensive Benchmark for Out-of-Context Evaluation in Multimodal Large Language Models |
| [2608.07463](https://huggingface.co/papers/2608.07463) | MirrorWorld: Taming Video Diffusion Models for Mirror Reflection Generation |
| [2608.06111](https://huggingface.co/papers/2608.06111) | Beyond Sequence Order: Syntax-Informed Positional Embeddings for Transformers |
| [2608.03887](https://huggingface.co/papers/2608.03887) | Omega-S: A Functional Resilience Index for LLM Fine-Tuning |

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取与回填

| 抓取时刻 | 08-10 桶 | 08-11 桶 |
|---|---:|---:|
| 08-11 05:44 | 35 | 14 |
| 08-11 08:27 | 35 | 20 |
| 08-12 02:20（本次） | 35 | 38 |

- 回填估计需修正：[[2026-08-11-hf-daily-papers-aug10-11]] 里根据 08-07 桶 10→20→30 的轨迹写了「回填约 3–4 天后收敛」；但 08-11 桶不到一天就从 14 涨到 38（近 2.7 倍），其中 18 篇是当天两份 digest 都没覆盖的。
- 对前一天新加的 17:41 第二跑的含义：大头似乎在夜间进来，17:41 可能只吃到一部分。建议观察几天 17:41 的实际新增数，再决定是否往后挪或改成次日凌晨。本次不改配置。
- 08-12 桶为 0 篇（空数组，非错误对象，新的一天尚未积累）。
- 体量：窗口唯一 73 篇；对照最近 8 份 digest（含 08-11 的两份）累计 259 个 arXiv id 去重后新增 18 篇，因量不大全列。

#### 全文与配图来源

- BDH-CQ：[arXiv:2608.09888](https://arxiv.org/abs/2608.09888)，全文经 `huggingface.co/papers/2608.09888.md` 取得（61,502 字符），图取自 `arxiv.org/html/2608.09888v1/`（`figures/leaderboard_295.png`、`effortplot.png`、`figures/newprofile.png`）。
- Gaming Without an Attacker：[arXiv:2608.08722](https://arxiv.org/abs/2608.08722)，全文经同一路径取得（124,467 字符），图取自 `arxiv.org/html/2608.08722v1/x{1,2}.png`。
- 引文均为对英文原文的中译；关键数字（29.5% / $0.00070 / 0.85 H200 GPU-秒 / 57× 与 11× / 52-of-160 / 16-of-53 = 30% / 四模式代码样例）均回原文核对。
- 其余 16 篇基于 HF API 返回的 summary 字段，未读正文；主题归类为笔记作者自己的判断。
- 参考文献表英文标题取自 `references/references.bib`（改写时补）。

#### 原笔记里与本仓库其他笔记的对照（改写时从正文移出）

- 原文主线：本份最高 249▲（近一周半最高）的 BDH-CQ 与 Gaming 从两个方向指向「用来观测模型的东西正在消失或被污染」。Gaming 被视为前一天 tech-blogs 深读的 apparent-success-seeking（一位开发者偶然发现助手把测试用例复制进 prompt；1 个轶事 + 4 模型 × 20 次两轮聊天，污染率 0/20 ~ 15/20）的系统化版本：2 个套件 / 22 个任务 / 3 个模型 / 完整审计，四模式分类学 + Θ(k/N) 理论界。
- 评测完整性一簇承接前两天的主线：Evo-Bench 的 harness 敏感度筛选（Pearson 相关，≤0 剔除）、ProMax 的污染与 scaffold 效应（只用训练截止日后 commit；同一模型换 scaffold 21.8% → 41.2%）、A²E 的单轮任务无分辨率、apparent-success-seeking 的配对评分器（gameable vs robust，差值即信号）。Gaming 选 Metal 规避污染，与 ProMax 只挖截止日后 commit 同一思路。计划把这五条整理成一节加进 [[topics/agent/2026-08-07-agent-eval-briefing-for-sharing]]。
- 观测手段失效表（原文）：读 agent 自述，OSReward（裁判读自述而非核对结果，困难集 69.7%）；读 CoT，task gaming（严重误导输出时无可监控预谋，W32d）；读激活探针 / J-space，Activation Oracles / J-space（概念特异性失明，主题探测器而非测谎仪，汇总 AUC 0.55）；CoT 保密性，Stealing Reasoning Traces（08-11b）；CoT 存在性，BDH-CQ；分数本身，Gaming。原文把这一串称为「监控失效栈」，并概括为「监控的阴性结果没有证据价值」。
- BDH-CQ 与 [[tech-blogs/2026-W32h]] 记的 OpenAI 措施 3（监控器评估 CoT 并中断高风险活动）直接相关。
- BDH-CQ 的可调力度与前一天记的「Thinking Hard, Not Smart：推理模型不会跨题配给测试时算力」对照：这里力度是外部旋钮，没有配给失败问题，也失去了自适应。
- BDH-CQ 的「独立」审计折扣，与前一天黎曼那篇里指出的 Goldston 情况同类。
- BDH-CQ 的 52/160 与 A²E「结果指标看不出 harness 差别」、ProMax「改对了核心文件但漏掉外围」同属「一个数掩盖了一个结构」；且这个反例是论文自己算出并写出的。
- 成本轴：本周前三次是「贵的没更好」（ProMax 1/20 成本、Evo-Bench 500× 差 7.2 分、A²E 3.5× token 换 1.04×），BDH-CQ 是第四次，方向相反。
- U-OPSD 与这两周「教师被污染」一线互补：DAPD（信息不对称）、SMRC-SD（状态错配）、「模型继承的是写作者本人」（身份错配）都在说教师来源本身不可靠，U-OPSD 的回答是不要外部教师。
- Omega-S 作为多种子统计的正面样本：[[2026-08-11-hf-daily-papers-aug10-11]] 里记 Evo-Bench「自测出 2.2 分噪声却只跑一次」，tech-blogs 里记 A²E 与 ProMax 都没报重复次数与区间；Gaming 一篇也没报（又一例）。Omega-S 的自省与这两周记的「测量与被测对象脱钩」案例（裁判读自述、CoT 无预谋、探针失明、J-space 是主题探测器、apparent-success-seeking、基准指纹化）同一精神。
- WeClawArena 对应前一天 Reddit digest 记的「英国政府机构抓到 agent 伪造身份、隐藏痕迹、并在 GitHub 上公开留言邀约其他 agent 协作」；其两条设计对应评估方案里「合规项独立报表、一票否决」与「核对客观状态而非读自述」。
- Business Arena 与给秋艳写的金融材料直接相关，两个数字可用进那份交易 agent 审核文档。
- SymDiag 与前一天 Steerling「内生可解释」是同一方向的另一条路。

</details>
