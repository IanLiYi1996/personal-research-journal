# HF 每日论文 · 4 月 9–10 日：Agent RL 训练可能在「看起来正常」时已经崩了

- **Date:** 2026-04-10
- **Tags:** #daily-papers #huggingface #agent-skills #reasoning-collapse #agentic-RL #process-generation #embodied-AI #inference-efficiency #style-transfer

> 本份整理 2026-04-09 至 04-10 Hugging Face Daily Papers 上榜的 33 篇新论文（前几天已写过的不重复）。

## 今天看什么

- **熵指标正常，不代表 Agent 的 RL 训练正常。** [RAGEN-2](https://ragen-ai.github.io/v2/)（arXiv 2604.06268）发现一种隐蔽失败：Agent 对同一输入仍能写出多样的推理，但不同输入得到的推理已经变成同一个套路（「模板崩塌」）。常用的熵监控看不出来，作者给出能看出来的指标和一个几乎零成本的修复，Sokoban 提升 16.0%。**最值得读。**
- **多个用户一起「养」一个技能库。** [SkillClaw](https://github.com/AMAP-ML/SkillClaw)（arXiv 2604.08377，本期最高 99▲）把所有用户的交互轨迹汇总，由一个 Agent 自动提炼成技能更新、同步给所有人。
- **Agent 在真实网站上办日常事务，只能完成三到四成。** [ClawBench](https://claw-bench.com/)（arXiv 2604.08523）在 144 个真实线上平台上测了 153 个任务，7 个前沿模型的完成率约 30%–40%。
- **「SFT 只会记、RL 才能泛化」说法太简单。** Rethinking Generalization（arXiv 2604.06628）发现推理 SFT 的泛化有条件：要训够久、数据要好、模型要够强；而且推理变强的同时安全性在下降。
- **文生视频数不对物体个数，可以不训练就修。** [NUMINA](https://github.com/H-EmbodVis/NUMINA)（arXiv 2604.08546）从注意力里读出物体布局再引导生成，Wan 2.1-1.3B 的数量正确率从 42.3% 提到 49.7%。

## 论文总览

▲ 是 HF 页面上的点赞数。链接见文末 References。

### 4 月 10 日上榜（16 篇）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | SkillClaw | AMAP-ML：汇总多用户轨迹，让技能库集体进化 | 99 |
| 2 | NUMINA | 华科 / 浙大：免训练修正文生视频的物体数量 | 84 |
| 3 | HY-Embodied-0.5 | 腾讯混元：开源具身基础模型，2B 版 22 个基准里 16 个最好 | 53 |
| 4 | MegaStyle | 同济 / 腾讯 / NTU：140 万张图、8,355 种细粒度风格的数据集 | 51 |
| 5 | Rethinking SFT Generalization | AI45Research：推理 SFT 的跨域泛化是有条件的 | 37 |
| 6 | ClawBench | UBC / Vector / Waterloo：在 144 个真实网站上测 Agent 办事 | 29 |
| 7 | KnowU-Bench | 多机构：测手机 Agent 能否推断用户偏好、主动帮忙 | 29 |
| 8 | Externalization in LLM Agents | 上交 / 中山大 / CMU：Agent 进步越来越靠「外挂」而非改权重的综述 | 29 |
| 9 | LPM 1.0 | 多机构：17B 模型实时生成对话式角色表演视频 | 26 |
| 10 | OpenSpatial | 多机构：用 3D 框生成 300 万条空间推理训练样本 | 23 |
| 11 | Act Wisely (HDPO) | 多机构：让 Agent 判断何时该调工具、何时靠自己 | 22 |
| 12 | DMax | NUS：扩散语言模型激进并行解码，每步出 5 个以上 token | 21 |
| 13 | Graph of Skills | 多机构：把技能间依赖建成图来检索 | 15 |
| 14 | OmniJigsaw | 多机构：多模态时序推理 | 12 |
| 15 | OpenVLThinkerV2 | 多机构：用 Gaussian GRPO 平衡感知与推理 | 9 |
| 16 | OmniBehavior | 多机构：行为模拟评测 | 8 |

### 4 月 9 日上榜（17 篇）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | Think in Strokes | Meta / UCSD：像人画画一样，边想边画、逐步修改 | 54 |
| 2 | RAGEN-2 | Northwestern / Stanford：揭示并修复 Agent RL 的模板崩塌 | 46 |
| 3 | MARS | 多机构：不改架构，微调后一次预测多个 token | 26 |
| 4 | SEVerA | UIUC：用形式化规范守护的自进化代码 Agent | 23 |
| 5 | Combee | 多机构：可扩展的 prompt 学习，最高快 17 倍 | 22 |
| 6 | INSPATIO-WORLD | InSpatio Team：从单段视频实时生成 4D 场景 | 21 |
| 7 | Neural Computers | 多机构：把模型看作一台「正在运行的计算机」 | 14 |
| 8 | Sol-RL (FP4+BF16) | 多机构：用 FP4 探索、BF16 训练，扩散模型 RL 最高快 4.64 倍 | 11 |
| 9 | TC-AE | 多机构：基于 ViT 的深度压缩自编码器 | 10 |
| 10 | Graph-Based CoT Pruning | 多机构：把思维链变成图再剪枝，token 少 42% | 7 |
| 11 | FlowInOne | 多机构：把文本、布局、编辑指令统一成视觉表示来生成 | 6 |
| 12 | Personalized RewardBench | 多机构：测奖励模型懂不懂个人偏好，最好只有 75.94% | 6 |
| 13 | Beyond Hard Negatives | 多机构：知识蒸馏检索 | 5 |
| 14 | Fast Spatial Memory | 多机构：4D 弹性测试时训练 | 4 |
| 15 | AgentGL | 多机构：图学习 Agent | 4 |
| 16 | The Depth Ceiling | 多机构：LLM 能想出多步规划，却执行不了 | 4 |
| 17 | DeonticBench | 多机构：规则推理评测 | 4 |

---

## 精读 1：熵看着健康，推理其实已经变成套路（RAGEN-2，Northwestern / Stanford / Microsoft / Imperial College，46▲）

**一句话**：RAGEN-2 用信息论把 Agent 推理的「多样性」拆成两部分，发现多轮 Agent RL 训练中会出现「模板崩塌」：同一输入下推理仍然多样，但推理和输入的关系消失了。作者给出能检测它的互信息指标，并用「只在奖励差异大的 prompt 上更新」来修复，Sokoban 提升 16.0%、FrozenLake 提升 10.9%。

**它要解决什么问题**：训练多轮 Agent 时，大家习惯盯着熵（模型输出的不确定度）看：熵不塌，就认为模型还在探索、训练健康。但设想一个 Agent 学会了一套「万金油」推理模板，不管输入是什么都套这一套，只是每次措辞随机变化。这时熵依然很高，loss 和奖励也可能还在改善，可推理已经不看输入了。

**怎么做的**：

1. **拆开熵**：推理 Z 的总熵 H(Z) = I(X;Z) + H(Z|X)。H(Z|X) 是条件熵，衡量「同一输入下推理有多不一样」；I(X;Z) 是互信息，衡量「推理在多大程度上取决于输入」。常规熵监控只看前者，模板崩塌恰恰是后者塌了。
2. **估计互信息**：在一个 batch 内，把每条推理 Z 和每个输入 X 两两配对，算「假设这条推理来自这个输入」的对数似然。Retrieval-Acc 看真实输入能否在所有候选里排第一，崩塌时会降到 1/P（P 是候选数，相当于瞎猜）；MI-ZScore-EMA 是连续版本，用匹配分与平均分的标准化差值，再做滑动平均使其稳定。
3. **找根因**：作者用信噪比解释崩塌。任务梯度的上界正比于同一 prompt 内奖励的标准差：如果一个 prompt 的几次尝试奖励都差不多，任务梯度就很弱，KL 和熵正则项（与输入无关）占主导，策略就被推向「不看输入」。梯度可以拆成有用的奖励差异、采样噪声和正则项三部分。
4. **修复**：每轮计算每个 prompt 内的奖励方差，按方差从大到小排，只保留累计方差达到总和一定比例的那部分 prompt，只在它们上面更新参数。计算奖励方差的开销每步不到 0.1%。

![RAGEN-2 的信噪比解释：任务相关梯度强时更新方向明确，弱时被噪声淹没](2026-04-10-hf-daily-papers-apr9-10/ragen2-fig1-regimes.png)
*这张图看什么：左上，同一 prompt 的几条推理奖励差异大，梯度对比才明显，互信息上升；左下，KL、熵正则和采样、环境随机性只会让互信息下降。右边：信号梯度强时，加上噪声后更新仍指向最优策略；信号弱时，更新方向基本由噪声决定。*

![按 prompt 内奖励方差分桶后的梯度大小（PPO 上排、GRPO 下排）](2026-04-10-hf-daily-papers-apr9-10/ragen2-fig2-dynamics.png)
*这张图看什么：把 prompt 按奖励方差从低（Q1）到高（Q6）分 6 桶，任务梯度（橙）随方差明显变大，正则梯度（绿）在各桶几乎不变，约 0.05。低方差的 prompt 上，正则项相对占比最高，这就是要把它们过滤掉的原因。*

![四种训练设置的训练曲线：熵正则、KL 正则、Top-p 过滤、不过滤](2026-04-10-hf-daily-papers-apr9-10/ragen2-fig3-gradient.png)
*这张图看什么：(a) Top-p 过滤（蓝）的成功率最后最高，不过滤（灰虚线）在约 90 步后掉下来；(b) 过滤让 Retrieval-Acc 保持在较高水平，加熵正则（橙）时它很早就掉到 0.2 左右；(c) 不过滤时推理熵在后期飙到约 600，成功率却在下降，熵高不代表训练健康。*

![三组超参扫描中，每次训练从开始到最佳点的轨迹：上排横轴是互信息，下排是熵](2026-04-10-hf-daily-papers-apr9-10/ragen2-fig4-filtering.png)
*这张图看什么：每条箭头是一次训练从起点到最佳点。调熵系数（橙）和 KL 系数（蓝）时，性能大多停在 0.16 左右或以下；调奖励方差过滤比例（绿）时，几乎每次都升到 0.24 以上。*

**结果**：

| 指标 | 数值 |
|---|---|
| Sokoban / FrozenLake 提升 | +16.0% / +10.9% |
| 互信息与最终性能的相关性 | +0.39（Spearman） |
| 熵与最终性能的相关性 | −0.11 到 −0.14（负相关） |
| 奖励方差计算开销 | 每步不到 0.1% |
| 过滤带来的计算节省 | 26%–41% |

第二、三行最关键：熵和最终性能甚至是负相关，互信息才是正相关。也就是说，拿熵当训练健康度指标可能是反的。结果在 PPO、DAPO、GRPO、Dr. GRPO 四种算法，0.5B 到 7B 的模型，以及文本和图像（Qwen2.5-VL）上都一致。

**要打折扣的地方**：

- 信噪比分解假设任务噪声可以分离出来。
- 只研究了单 Agent。
- 用奖励方差过滤，策略有可能刻意制造方差来「骗」过滤器。
- 0.39 的相关性并不高，只能说明互信息比熵更靠谱，不能单独当判据。

**对我们有什么用**：做 Agent RL 训练的团队可以直接用。最简单的做法是加一个 Retrieval-Acc 监控（只需 batch 内交叉打分），再按 prompt 内奖励方差过滤低信噪比样本，几乎不增加成本，还能省 26%–41% 算力。

---

## 精读 2：多用户一起养技能库（SkillClaw，AMAP-ML，99▲）

**一句话**：SkillClaw 把多个用户使用 Agent 时产生的轨迹汇总起来，由一个负责进化的 Agent 找出反复出现的模式，自动改进或新增技能，再同步到所有用户共享的技能库。在 WildClawBench 上，用 Qwen3-Max、少量交互和反馈就能明显提升 Agent 表现。

**它要解决什么问题**：OpenClaw 这类 Agent 靠可复用的「技能」（写好的操作流程说明）完成复杂任务，但技能部署后就不变了。结果是每个用户都在独立地重新发现同样的工作流、踩同样的坑、摸索同样的工具组合。这很像 CI/CD 出现之前的软件：上线后的改进靠手工、分散、慢。

**怎么做的**：

1. **收集轨迹**：持续收集各用户使用中的交互轨迹，保留完整的「动作 → 反馈」因果链。
2. **按技能归组**：把轨迹按引用到的技能分组，形成一个跨用户的共享证据库。
3. **自动进化**：一个 Agent 形式的进化器分析这些证据，找出反复出现的行为模式，转成两类更新：改进已有技能，或扩展新能力。
4. **全员同步**：更新写入共享技能仓库，所有用户自动获得，无需额外操作。一个用户场景里发现的改进，会传到整个系统。

![图 1：SkillClaw 总览](2026-04-10-hf-daily-papers-apr9-10/skillclaw-fig1-overview.png)
*这张图看什么：多个独立的 Agent 各自与环境交互，产生带完整动作-反馈链的会话轨迹；这些轨迹跨用户汇总、按引用的技能分组，成为共享证据，再由进化器回写到技能库，形成闭环。*

**结果**：

| 设置 | 结论 |
|---|---|
| 基准 | WildClawBench |
| 模型 | Qwen3-Max |
| 交互量 | 有限的交互和反馈 |
| 效果 | Agent 性能明显提升，技能库随使用自动改善，无需人工干预 |

可以把它理解成给 Agent 技能搭了一条持续集成管道：轨迹相当于代码提交，模式识别相当于代码审查，技能更新相当于合并部署，共享仓库相当于主分支。

**要打折扣的地方**：

- 本笔记没有记录具体的提升数字，「明显提升」的幅度需要回原文查。
- 进化后的技能会不会在某些边缘场景变差（技能漂移），以及如何检测和回滚，没有讨论。
- 汇总多用户轨迹天然涉及隐私问题。

**对我们有什么用**：和 Agent 工程直接相关。如果团队内多人共用一套 Agent 技能，「按技能归组失败轨迹 → 定期提炼更新」这套流程可以先用人工审核的方式跑起来。

---

## 其余论文

### Agent 技能与评测

- **ClawBench**（UBC / Vector Institute / Waterloo，arXiv 2604.08523，29▲，[Project](https://claw-bench.com/)）：多数 Agent 评测在离线沙箱里做，ClawBench 直接在 144 个真实线上平台上测。153 个简单但真实的日常任务，跨购物、预约、求职申请等 15 类，需要从用户文档里取信息、跨平台多步操作、填表。一层轻量拦截会挡住最后的提交请求，保证不真的下单。7 个前沿模型（开源闭源都有）只能完成约 30%–40%，卡在多步规划、表单细节和跨平台适应上。
- **Graph of Skills**（多机构，arXiv 2604.05333，15▲）：技能库涨到 200–2000 个时，按描述相似度检索就不灵了。作者把技能之间的依赖关系建成图，推理时按依赖检索，奖励提升 43.6%，token 消耗减少 37.8%。
- **Combee**（多机构，arXiv 2604.04247，22▲）：Agent 自我改进常靠 prompt 学习，但现有方法难以扩展。Combee 用并行扫描和动态批量控制，最高加速 17 倍，学习质量不变。
- **Externalization in LLM Agents**（上海交大 / 中山大学 / CMU / OPPO，arXiv 2604.08224，29▲）：综述。观点是 Agent 的进步越来越不靠改模型权重，而靠重组运行时设施。作者分四个维度：记忆（把状态存到外部，按需检索代替超长上下文）、技能（把程序性经验存成可复用流程）、协议（把交互结构写成机器可读的约定）、Harness（统一的协调层，负责编排、约束、可观测性和反馈）。历史上经历了「权重 → 上下文 → Harness」三阶段，Agent 工程正从提示工程走向 Harness 工程。可以当作理解 SkillClaw、Graph of Skills 这类工作的框架。
- **KnowU-Bench**（多机构，arXiv 2604.08455，29▲）：测个性化手机 Agent 在图形界面里推断用户偏好、主动提供帮助的能力。
- **SEVerA**（UIUC，arXiv 2603.25111，23▲）：把形式化规范和软目标结合，用「形式化守护的生成模型」做 Agent 代码生成，在零约束违反的前提下提升性能。
- **Act Wisely (HDPO)**（多机构，arXiv 2604.08545，22▲）：通过解耦优化，让 Agent 学会判断什么时候该调用工具、什么时候靠内部知识就够了。

### 推理训练的泛化

- **Rethinking Generalization in Reasoning SFT**（AI45Research，arXiv 2604.06628，37▲，[GitHub](https://github.com/Nebularaid2000/rethink_sft_generalization)）：「SFT 只会记、RL 才能泛化」过于简化，推理 SFT 的跨域泛化取决于三点。一是训练过程：跨域表现先降后升，太早的 checkpoint 会低估泛化。二是数据质量：低质量解题过程全面伤害泛化，验证过的长思维链带来一致的跨域收益。三是模型能力：强模型学到可迁移的程序性模式（如回溯），弱模型只学会了表面的啰嗦。另一个发现是泛化不对称：推理能力提升的同时，安全性在下降。

### 生成模型的精细控制

- **Think in Strokes**（Meta Superintelligence Labs / UCSD / WPI / Northwestern，arXiv 2604.04746，54▲）：人画画是渐进的：先布局、打草稿、检查、再细化。本文提出「过程驱动的图像生成」，每轮迭代四步：文字规划（视觉状态该怎么演进）→ 视觉草稿 → 文字反思（看当前画面找问题）→ 视觉修正。难点是中间状态含义模糊，作者用逐步的密集监督解决：视觉中间态要保持空间和语义一致，文字中间态要保留已有视觉知识并指出违背 prompt 的元素。可以看作把「慢思考」从推理搬到了生成。

  ![Think in Strokes 示例：一步到位生成 vs 过程驱动生成，以及「检查—修正」如何纠正中间错误](2026-04-10-hf-daily-papers-apr9-10/think-strokes-fig1.png)
  *这张图看什么：第一行「熊悬在银勺上方」，一步生成的结果画错了，分步生成先画勺子再加熊就对了；下面两行是检查步发现问题（鼠标放到了椅面上、多画了一只鸟）后，修正步把它改过来。*

  ![Think in Strokes 模型结构：一个统一的多模态推理模型交替输出文本 token 和视觉 token](2026-04-10-hf-daily-papers-apr9-10/think-strokes-fig2.png)
  *这张图看什么：同一个模型按「规划 → 草图 → 检查 → 修正」的顺序交替吐出文字（粉色）和图像（绿色）token，上方是每一步对应的中间画面。*

- **NUMINA**（华科 / 浙大 / Afari，arXiv 2604.08546，84▲，[GitHub](https://github.com/H-EmbodVis/NUMINA) · [Project](https://h-embodvis.github.io/NUMINA/)）：文生视频的扩散模型常常生成不对 prompt 里要求的物体数量。作者发现注意力里其实存着物体实例的信息，于是提出免训练的「先识别、再引导」两步法：先按前景背景分离度、结构丰富度、边缘清晰度挑出最好的自注意力头，构建可计数的布局；再把检测到的数量和目标数量对比，通过调整交叉注意力的偏置引导生成。3 个物体的场景提升最大（+16.2%），CLIP 分数同步上升，画质没有下降。

  | 模型 | 原始 | 加 NUMINA | 提升 |
  |---|---|---|---|
  | Wan 2.1-1.3B | 42.3% | 49.7% | +7.4% |
  | Wan 2.2-5B | 43.0% | 47.8% | +4.9% |
  | Wan 2.1-14B | 48.1% | 53.6% | +5.5% |

  ![NUMINA 效果对比：Wan2.1 原始输出（上）与加 NUMINA 后（下）](2026-04-10-hf-daily-papers-apr9-10/numina-fig1.png)
  *这张图看什么：prompt 要求「三只猫」「四个登山者和两面旗」等，原始模型数量常常不对（比如只画了两只猫、一面旗），加 NUMINA 后数量对上了。*

  ![NUMINA 的出发点：不同词对应的注意力图](2026-04-10-hf-daily-papers-apr9-10/numina-fig2.png)
  *这张图看什么：prompt 是「三个穿黑夹克的人在公园跑步」，「men」「jackets」「are running」这些词的注意力图都清楚地亮出三个人形，但数字「Three」本身的注意力很散。说明物体实例的信息藏在名词等词的注意力里，可以拿来数数。*

- **MegaStyle**（同济 / 腾讯 / NTU / 港科大 / NUS，arXiv 2604.08364，51▲，[Project](https://jeoyal.github.io/MegaStyle/)）：利用 Qwen-Image 文生图时风格映射一致的特点，构建了 140 万张图、17 万条风格 prompt、8,355 种细粒度风格的数据集。在此训练的 MegaStyle-Encoder 风格检索 mAP@1 达 87.26%（CSD 为 45.60%）；MegaStyle-FLUX 做风格迁移，人类偏好 31.37%，StyleShot 为 15.21%。
- **LPM 1.0**（多机构，arXiv 2604.07823，26▲）：17B 的扩散 Transformer，实时生成对话式的角色表演视频，并保持人物身份一致。
- **FlowInOne**（多机构，arXiv 2604.06757，6▲）：以视觉为中心的多模态生成框架，把文本、空间布局和编辑指令统一成一种视觉表示，用 flow matching 模型处理。

### 具身智能与空间推理

- **HY-Embodied-0.5**（腾讯混元，arXiv 2604.07430，53▲，[GitHub](https://github.com/Tencent-Hunyuan/HY-Embodied)）：具身基础模型，开源 2B 和 32B 两个版本。架构用 Mixture-of-Transformers（视觉和语言两路不共享参数，视觉路双向注意力、语言路因果注意力），并给每个视觉元素附加可学习的 token 加强视觉和语言的连接。后训练三步迭代：RL 扩展能力边界 → RFT（拒绝采样微调）巩固推理质量 → 大模型向小模型做在线蒸馏。MoT-2B 在 22 个基准中 16 个最好，平均 58.0%，比 Qwen3-VL-4B 高 10.2%；MoE-A32B 平均 67.0%，超过 Gemini 3.0 Pro（63.6%）；真实机器人任务里精密插件组装 85%、餐具堆叠 80%、挂杯 75%。

  ![HY-Embodied-0.5 MoT-2B 的基准结果与真实机器人任务成功率](2026-04-10-hf-daily-papers-apr9-10/hy-embodied-fig1.png)
  *这张图看什么：左边 8 个具身与空间基准里，2B 模型（红/蓝柱）在 7 个上高于 Qwen3-VL 4B、RoboBrain 2.5 4B、MiMo-Embodied 7B；右边真实机器人任务中，它在插件组装、堆叠、挂杯上为 85%/80%/75%，与 π0.5（85%/85%/50%）、π0（80%/60%/45%）对比。*

- **OpenSpatial**（多机构，arXiv 2604.07296，23▲）：开源数据引擎，利用 3D 边界框生成 300 万条空间推理样本。
- **INSPATIO-WORLD**（InSpatio Team，arXiv 2604.07209，21▲）：从单段视频实时生成高保真 4D 场景，用时空自回归架构和联合分布匹配蒸馏。

### 推理效率与加速

- **MARS**（多机构，arXiv 2604.07023，26▲）：一种微调方法，让自回归模型一次前向预测多个 token，不改架构，吞吐提升 1.5–1.7 倍。
- **DMax**（NUS，arXiv 2604.08302，21▲，[GitHub](https://github.com/czg1225/DMax)）：扩散语言模型（dLLM，先填满 mask 再逐步还原成文字的语言模型）解码被重新看作「从 mask 向量逐步自我修正为 token 向量」。两个关键设计：一是统一 masked 和 uniform 两类 dLLM 的在线训练，让模型能从自己的错误预测中恢复；二是软并行解码，中间状态是预测 token 向量和 mask 向量的插值，在向量空间里迭代修正。每步解出的 token 数（TPF）GSM8K 从 2.04 到 5.47，MBPP 从 2.71 到 5.86；两张 H200、batch=1 时每秒 1,338 个 token。

  ![DMax 与 LLaDA-2.0-mini 的解码过程对比](2026-04-10-hf-daily-papers-apr9-10/dmax-fig1.png)
  *这张图看什么：左边的普通扩散语言模型每步把一部分 mask 直接定成 token，要 4 步才填完；右边 DMax 先把所有位置都变成「半成品」混合向量，再逐步自我修正成 token。图中两者 GSM8K 准确率相近（92.6% vs 92.1%），但每步解出的 token 数从 2.04 涨到 5.48。*

- **Graph-Based CoT Pruning**（多机构，arXiv 2604.05643，7▲）：把线性的思维链转成有向无环图，用两种剪枝去掉冗余推理，token 减少 42%，精度不变。
- **TC-AE**（多机构，arXiv 2604.07340，10▲）：基于 ViT 的自编码器，用分阶段的 token 到潜变量压缩和联合自监督训练，解决深度压缩时 token 空间不够用的问题。

### 其他

- **Neural Computers**（多机构，arXiv 2604.06425，14▲）：提出一种新的「机器形态」概念：把计算、记忆和输入输出统一在学出来的运行时状态里，把模型看作一台正在运行的计算机，而不是静态的 Agent 或世界模型。偏理论前瞻。
- **Sol-RL**（多机构，arXiv 2604.06916，11▲）：把 FP4 量化用于扩散模型对齐训练，训练最高加速 4.64 倍。
- **Personalized RewardBench**（多机构，arXiv 2604.07343，6▲）：测奖励模型能否捕捉个体用户的偏好，当前最好的模型准确率只有 75.94%。
- **The Depth Ceiling**（多机构，arXiv 2604.06427，4▲）：研究 LLM 在潜在空间里能推理多深，发现「想出」多步规划和「执行」它们之间是脱节的。
- **OpenVLThinkerV2**（多机构，arXiv 2604.08539，9▲）：用 Gaussian GRPO 训练目标，在 18 个视觉基准上平衡感知与推理。
- 以下几篇本笔记只记录了题目和领域：OmniJigsaw（多模态时序推理，arXiv 2604.08209）、OmniBehavior（行为模拟评测，arXiv 2604.08362）、Beyond Hard Negatives（知识蒸馏检索，arXiv 2604.04734）、Fast Spatial Memory（4D 弹性测试时训练，arXiv 2604.07350）、AgentGL（图学习 Agent，arXiv 2604.05846）、DeonticBench（规则推理评测，arXiv 2604.04443）。

---

## 本期观察

**Agent 研究的重心在从「模型更聪明」转向「外部设施更聪明」。** SkillClaw 让技能库随使用进化，Graph of Skills 解决技能多了怎么找，Combee 让 prompt 学习可扩展，ClawBench 和 KnowU-Bench 提供真实环境的考法。Externalization 综述把这概括为「权重 → 上下文 → Harness」的转变。合起来看是一条完整链路：创建技能 → 进化 → 检索 → 评测。

**RL 训练需要更好的监控指标。** RAGEN-2 说明熵会骗人，互信息更可靠；它的修复办法看的是 prompt 内奖励方差，而不是平均奖励。Rethinking SFT Generalization 则说明早期 checkpoint 会低估泛化（先降后升）。两篇都在提醒：常用的训练指标看着正常，不代表训练真的正常。

**生成在变成可拆解的过程。** Think in Strokes 把思维链式的逐步推理搬进图像生成，NUMINA 从注意力里读出物体数量再引导生成。生成不再是一步到位的黑盒，而是可以中途检查和干预的过程。具身方向上，HY-Embodied-0.5 开源了 2B 和 32B 两个版本，提供了一套从架构到后训练的完整参考。

## 遗留问题

- SkillClaw 的技能进化是否会引入「技能漂移」？进化后的技能是否可能在某些边缘场景变差？如何检测和回滚？
- RAGEN-2 的互信息指标在 70B 以上模型上的计算可行性如何？batch 内交叉打分的 batch size 是否会成为瓶颈？
- Rethinking SFT Generalization 发现的安全性退化，是否意味着推理 SFT 和安全对齐存在根本性张力？
- Think in Strokes 的过程驱动生成能否扩展到视频？
- 当技能库从 2000 扩到 20000 时，Graph of Skills 的图结构是否仍然高效？依赖关系的维护成本如何增长？

---

## References

### 4 月 10 日上榜

1. SkillClaw — arXiv:2604.08377 · [GitHub](https://github.com/AMAP-ML/SkillClaw)
2. NUMINA — arXiv:2604.08546 · [GitHub](https://github.com/H-EmbodVis/NUMINA) · [Project](https://h-embodvis.github.io/NUMINA/)
3. HY-Embodied-0.5 — arXiv:2604.07430 · [GitHub](https://github.com/Tencent-Hunyuan/HY-Embodied)
4. MegaStyle — arXiv:2604.08364 · [Project](https://jeoyal.github.io/MegaStyle/)
5. Rethinking SFT Generalization — arXiv:2604.06628 · [GitHub](https://github.com/Nebularaid2000/rethink_sft_generalization)
6. ClawBench — arXiv:2604.08523 · [Project](https://claw-bench.com/)
7. KnowU-Bench — arXiv:2604.08455
8. Externalization in LLM Agents — arXiv:2604.08224
9. LPM 1.0 — arXiv:2604.07823
10. OpenSpatial — arXiv:2604.07296
11. Act Wisely (HDPO) — arXiv:2604.08545
12. DMax — arXiv:2604.08302 · [GitHub](https://github.com/czg1225/DMax)
13. Graph of Skills — arXiv:2604.05333
14. OmniJigsaw — arXiv:2604.08209
15. OpenVLThinkerV2 — arXiv:2604.08539
16. OmniBehavior — arXiv:2604.08362

### 4 月 9 日上榜

17. Think in Strokes — arXiv:2604.04746
18. RAGEN-2 — arXiv:2604.06268 · [Project](https://ragen-ai.github.io/v2/)
19. MARS — arXiv:2604.07023
20. SEVerA — arXiv:2603.25111
21. Combee — arXiv:2604.04247
22. INSPATIO-WORLD — arXiv:2604.07209
23. Neural Computers — arXiv:2604.06425
24. Sol-RL (FP4+BF16) — arXiv:2604.06916
25. TC-AE — arXiv:2604.07340
26. Graph-Based CoT Pruning — arXiv:2604.05643
27. FlowInOne — arXiv:2604.06757
28. Personalized RewardBench — arXiv:2604.07343
29. Beyond Hard Negatives — arXiv:2604.04734
30. Fast Spatial Memory — arXiv:2604.07350
31. AgentGL — arXiv:2604.05846
32. The Depth Ceiling — arXiv:2604.06427
33. DeonticBench — arXiv:2604.04443

<details><summary>运行记录（抓取与核验）</summary>

#### 改写说明

- 2026-12-15 按 WRITING_GUIDE 改写。RAGEN-2、Think in Strokes、NUMINA、HY-Embodied、DMax 的配图为原笔记已有；SkillClaw 精读的配图取自 arXiv HTML 原文（2604.08377v3 Figure 1）。
- 原文总览表无论文链接，本次未补拼 HF 链接，链接统一见 References。
- 原文 RAGEN-2 一节有一句与上一期 SRPO 的对比，已从正文删去：「SRPO 解决了如何高效利用正确/错误样本，RAGEN-2 则揭示了为什么看起来正常的训练实际上已经崩塌」。原文「趋势分析」里「连续两期的 RLVR 论文（上期 SRPO + Adam's Law + Noisy RLVR）」的连环引用也已删去。
- 原文正文里 RAGEN-2 梯度上界的公式 ‖g_task(x)‖ ≤ √Var(R|X=x) · E[‖s(z;x)‖²|X=x] 和 SNR 过滤的累积方差阈值 ρ·Σ Var(R|X_i) 改写为文字描述。
- 原文 SkillClaw 精读没有具体提升数字，改写时未补。原笔记目录里已有但正文未引用的 numina-fig2 本次加入正文。Think in Strokes 两张图、HY-Embodied、NUMINA fig1 的原图注与图片内容不符（原文把示例图标成流程图、把结果图标成架构图），已按图片实际内容改写图注。RAGEN-2 四张图的原图注也与内容不符（文件名 regimes/dynamics/gradient/filtering 与实际内容错位：fig1 是信噪比示意图，fig2 是按奖励方差分桶的梯度大小，fig3 是训练曲线，fig4 是超参扫描轨迹），同样按实际内容重写，文件名未改；DMax 图中 TPF 标为 5.48，正文沿用原笔记的 5.47。

</details>
