# HF 每日论文 · 12 月 8 日下午：给 agent 加上记忆，平均分没稳涨，结果却更看运气

> 本份覆盖 12-08（周二）下午新进 Hugging Face Daily Papers 的 34 篇论文。同日上午那份见 [[2026-12-08-hf-daily-papers-dec04-dec08]]。

## 今天看什么

- **给 agent 加记忆，最大的变化不是分数，而是波动。** [DejaVuBench](https://huggingface.co/papers/2612.10884) 在几千万 token 的超长任务流上测「记忆」：不带记忆时三个随机种子之间的标准差都在 4.5 以内，带记忆后多处到 20–41。早期写下的一条错笔记，会被后面几百个任务反复照着做。**最值得读。**
- **蒸馏会把老师的错带进学生，RL 只会固化学生自己本来就会犯的错。** [Imitation Imports a Teacher's Mistakes](https://huggingface.co/papers/2612.11691) 用老师的具体错答案当示踪剂，证明了这一点，并给出一个能事先算出的审计规则。
- **金融从业者出的考题，一加「一票否决」的红线，分数就塌。** [Finance Last Exam](https://huggingface.co/papers/2612.10511)：8 个模型在简短任务说明下的平均分，不设红线 49.8，设红线 27.6；最好的 Claude Opus 5.5 总分 67.3 → 50.2。注意作者是 MiniMax，表里放了自家未发布模型。
- **其他值得一看**：[The Illusion of Success](https://huggingface.co/papers/2612.10781) 发现「成功的演示」也能把机器人策略教坏；[What Learned KV-Cache Compensation Actually Repairs](https://huggingface.co/papers/2612.11620) 发现 KV 压缩的补偿网络换上别的文档的统计量照样有效。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [统一连续扩散](https://huggingface.co/papers/2612.06732) | 文本和图像都用连续扩散生成，看能否缓解两种目标的冲突 | 31 |
| 2 | [GigaEvo-Robotics](https://huggingface.co/papers/2612.02290) | coding agent 从失败 rollout 里演化出可复用的机器人技能 | 30 |
| 3 | [DejaVuBench](https://huggingface.co/papers/2612.10884) | 超长任务流上测 agent 记忆：省 token，但方差暴涨 | 18 |
| 4 | [WorldGround3D](https://huggingface.co/papers/2612.11709) | 任意提示词、单目图像上的 3D 定位 | 13 |
| 5 | [知识电路](https://huggingface.co/papers/2612.09775) | 从「电路」视角做知识编辑，解决单跳改了多跳不生效 | 12 |
| 6 | [成本感知路由三分类](https://huggingface.co/papers/2612.07500) | 把成本感知的 LLM 路由按资源约束方式分成三类 | 11 |
| 7 | [LynnReal-Omni 2.0](https://huggingface.co/papers/2612.11071) | 导演 LLM + 扩散渲染，生成 1080p 影片 | 9 |
| 8 | [Bielik 11B v3.2](https://huggingface.co/papers/2612.10041) | 面向欧洲语言的多语言续训和后训练 | 8 |
| 9 | [脑 MRI 基础模型](https://huggingface.co/papers/2612.07385) | 2.8M 次扫描训练 1B 3D ViT，30 个任务同时 SOTA | 6 |
| 10 | [VSurf](https://huggingface.co/papers/2612.10398) | 前馈式视觉表面学习 | 6 |
| 11 | [AOPSI](https://huggingface.co/papers/2612.07980) | 世界动作模型的辅助式在线自我改进 | 5 |
| 12 | [The Illusion of Success](https://huggingface.co/papers/2612.10781) | 「成功」的演示里藏着停顿，把策略教成原地不动 | 5 |
| 13 | [MIRAGE](https://huggingface.co/papers/2612.11602) | 用图像流合成数据，教流式视频助手「何时开口」 | 5 |
| 14 | [JAM](https://huggingface.co/papers/2612.10944) | 把观察压成一个状态 token 的预测式机器人动作模型 | 4 |
| 15 | [MiniMax-M4](https://huggingface.co/papers/2612.11484) | 2.74T 总参、66B 激活、1M 上下文的开放权重多模态 MoE | 4 |
| 16 | [KV 补偿到底修了什么](https://huggingface.co/papers/2612.11620) | 换成别的文档的统计量仍保留 82–92% 收益 | 3 |
| 17 | [Finance Last Exam](https://huggingface.co/papers/2612.10511) | 从业者共建的金融长任务，加红线后分数大跌 | 2 |
| 18 | [TinyLoop](https://huggingface.co/papers/2612.10823) | 剪枝后的 DiT 按块学循环次数，省参数 | 2 |
| 19 | [Inspiration Sliders](https://huggingface.co/papers/2612.11002) | 免训练图像编辑，用滑杆探索灵感 | 2 |
| 20 | [MGraph](https://huggingface.co/papers/2612.11421) | 用多层依赖图观察、诊断大规模 LLM 训练 | 2 |
| 21 | [WorldRender](https://huggingface.co/papers/2612.11702) | 多模态、多保真度的世界模型数据集 | 2 |
| 22 | [CHARM](https://huggingface.co/papers/2612.03308) | 按 Hilbert 曲线顺序做自回归图像生成 | 1 |
| 23 | [跨模态表征收敛共享什么](https://huggingface.co/papers/2612.08354) | 用信道理论形式化「柏拉图表征假说」 | 1 |
| 24 | [DemoShift-Bench](https://huggingface.co/papers/2612.08887) | 上下文学习的机器人策略在演示偏移下的表现 | 1 |
| 25 | [RoboProgress](https://huggingface.co/papers/2612.10013) | 先定位再细看的任务进度奖励模型 | 1 |
| 26 | [Proximal Actor-Critic](https://huggingface.co/papers/2612.10857) | 分析 critic 在 LLM RL 里失效的两个原因 | 1 |
| 27 | [模仿引进老师的错](https://huggingface.co/papers/2612.11691) | 蒸馏带进老师的错，选择类学习固化学生自己的错 | 1 |
| 28 | [多约束视频搜索重排](https://huggingface.co/papers/2611.35666) | 整条查询一次判断，胜过按约束拆开打分 | 0 |
| 29 | [Code2RSI](https://huggingface.co/papers/2611.40749) | 代码世界模型：把「修好这一次」和「更新可复用约束」分开 | 0 |
| 30 | [MemCWM](https://huggingface.co/papers/2612.06486) | 代码世界模型回访同一地点时记住外观 | 0 |
| 31 | [ML-DSA-44 故障极限](https://huggingface.co/papers/2612.08803) | 后量子签名实现的故障注入可恢复私钥 | 0 |
| 32 | [让多模态模型画出所见](https://huggingface.co/papers/2612.09390) | 让模型把看到的画出来，找出它漏掉的细节 | 0 |
| 33 | [可解释性失控了吗](https://huggingface.co/papers/2612.10031) | 整理可解释性研究的方法学风险并审计论文 | 0 |
| 34 | [PaperAvocado](https://huggingface.co/papers/2612.11037) | 文字生成可编辑的论文方法图 SVG | 0 |

## 精读 1：带记忆的 agent 在超长任务流上能变好吗？（DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons?，作者 4 人含 Besmira Nushi，18▲）

**一句话**：DejaVuBench 让 9 个模型在每次几千万 token 的连续任务流上带着不同类型的「记忆」干活，发现记忆能省 token，但分数不稳定地涨，种子之间的差距却成倍放大。

**它要解决什么问题**：现在的 agent 产品都在加记忆（会话历史、自己写的笔记、外部记忆库），默认假设是「做得越多，越会做」。但记忆里会存进错的、过时的、只适用于某一题的结论。在真正长的任务流里，这些东西是帮忙还是添乱？作者的动机来自 NVIDIA 内部 102 名 agent 用户的调查。

**怎么做的**：

![DejaVuBench 图 1：两种设定——跨任务迁移（一条长任务流）与跨尝试迁移（同一任务反复尝试）](2026-12-08-hf-daily-papers-dec08b/dejavubench-fig1-settings.png)
*这张图看什么：左边是「做完一题接下一题」，看经验能不能迁到后面的任务；右边是「同一题多试几次」，看能不能从失败里学。两种设定分开测，因为它们考的是不同能力。*

1. **跨任务**：三个任务套件（DABStep / PolicyDesk / APIArch），一条任务流每次运行处理 600 万到 3,500 万新 token，远超 100 万的上下文窗口。中途会改规则（例如 PolicyDesk 的欧盟退款规则在两个时刻翻转），还插入 100 条无关的打断任务。
2. **跨尝试**：同一任务最多试 10 次，对照组是「独立采样 10 次取最好」（Best-of-10）。
3. **四种记忆**：不带记忆（每题新会话，对照组）；ICL（把历史带着走，满了就压缩）；file store（agent 自己写 markdown 笔记，可以覆盖）；Mem0（框架自动提取事实，只追加不覆盖）。

**结果**（通过率 %，括号里是 3 个种子的标准差）：

| 模型 · 记忆方式 | DABStep | PolicyDesk | APIArch |
|---|---|---|---|
| Claude-Sonnet-5.5 · 不带记忆 | 69.8 (1.0) | 61.6 (0.9) | 57.9 (2.4) |
| Claude-Sonnet-5.5 · ICL | 66.3 (3.0) | 65.3 (24.1) | 98.6 (0.1) |
| Claude-Sonnet-5.5 · file store | 72.6 (17.2) | 63.7 (23.2) | **31.8 (39.8)** |
| GPT-6.1-Sol · 不带记忆 → file store | 75.6 → 59.7 (26.9) | 42.4 → 44.6 | 72.2 → **32.4 (41.0)** |
| Claude-Haiku-5.5 · 不带记忆 → file store | 56.4 → 55.6 | 39.9 → 56.9 (33.3) | 37.6 → **7.8** |

三点解读：

- **不带记忆时标准差全部 ≤4.5，带记忆的多处 20–41。** 作者的解释：没有记忆时，每题的随机性互相独立、平均掉了；有了记忆，早期写下的一条结论（不管对错）会被后面大量任务反复使用，偶然性被放大成种子间的巨大差异。
- **同一个模型，不同记忆方式可以方向相反**：Sonnet 在 APIArch 上用 ICL 得 98.6，用 file store 只有 31.8。「哪种记忆更好」没有与任务无关的答案。
- **记忆能让 agent 更高效地执行一个错的做法**：Haiku 在 APIArch 上从 37.6 掉到 7.8。

两个具体的失败例子很直观：

- **过时的笔记**：PolicyDesk 的退款规则变了之后，Sonnet 的三个种子里只有一个写下了「先试退款、失败再改开抵扣单」这种通用流程；另两个记的是规则变之前的「欧盟退款总失败」，此后一直照着这条过期笔记做。
- **规则被反复改写**：手册写明「字段为 null 表示适用于所有取值」，GPT-6-Luna 的记忆在多次改写中从对 → 被覆盖 → 写成「null 匹配零个」→ 再改回对。

作者用 Opus-5.5 当裁判审计了一万多次记忆读写：有害的读取多来自「只适用于某一题的观察」或「推错了的通用规则」，模型写的时候分不清，读的时候也分不清。反过来，100 条无关打断任务的内容常混进记忆，却没有一次导致核心任务失败。**难的不是过滤无关信息，而是让曾经正确的信息保持更新。**

**跨尝试的结果**：在 SWE-Marathon（15 个任务的子集）上，只给「过 / 不过」的反馈时，file store 基本没比 Best-of-10 好；换成详细的测试反馈后，GPT-6-Astra 从 46.7 涨到 80.0，Opus-5.5 从 60.0 涨到 93.3。审计发现 80% 以上的有用读取是「恢复上一轮的进度」，而不是「分析上次为什么失败」。所以作者主张：评估「基于记忆的自我改进」时，必须把保留经验、更详细的反馈、额外算力这三者分开算。

**评测环境自己的漏洞**也值得记（附录 C，作者审计轨迹时抓到并修掉的）：

- PolicyDesk 的规则服务会回答假设性提问，agent 不做真操作就能探出隐藏规则——DeepSeek-V4.1-Flash 在 80% 的任务里这么干了。
- **file store 本身是个 git 仓库，commit message 里带着每一步的奖励分数**，被挂进了容器：54 次运行里 45 次奖励进入了 agent 上下文，有一个 agent 故意利用了它。现在会屏蔽 `/memory/.git`。

**要打折扣的地方**：

- 只有 3 个种子；而最大的方差恰恰出在带记忆的格子里，这些格子的均值信息很少（作者把方差当主结果报，这点做得对）。
- 用户调查只来自 NVIDIA 一家，作者自己说只当动机，不当代表性样本。
- ICL 有的运行压缩了 15 次以上通过率也没降，这与用户调查里「压缩导致退化」是最常报告的问题相反，作者没能区分原因。
- 用的是自建的最小 harness；作者说它与原生 harness 可比，但表里 Claude Code 在 PolicyDesk 上 41.9，自建 harness 不带记忆是 61.6，并不总是一致。

**对我们有什么用**：评估带记忆的 agent 时，**必须多跑几个种子并报方差**，单次结果几乎没有信息量。设计记忆时，要能区分「通用规则」和「一次性观察」，并能让旧规则失效。另外，「用 git 存记忆」这种顺手的工程选择就能制造奖励泄漏，搭评测环境时值得照着附录 C 自查。

## 精读 2：蒸馏带进老师的错，RL 固化学生自己的错（Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own，1▲）

**一句话**：作者用老师的具体错答案当「示踪剂」，证明了蒸馏会把学生原本不会犯的错带进来，而拒绝采样和 RL 只会放大学生自己本来就可能说出的错，并据此给出一个能在训练前算出来的标签审计规则。

**它要解决什么问题**：用老师模型的输出训练学生时，很难知道学生到底从老师那里学到了什么——学生答对了，可能是本来就会。但老师的**具体错答案**（比如某道题算出的某个错数字）是独一无二的：如果学生开始在换了数字的新题上给出老师那个特定的错误，就说明确实有东西传了过去。

**怎么做的**：

1. **老师**：Qwen2.5-0.5B 和 SmolLM2-1.7B，在 GSM8K（小学数学应用题）上每题采样 8 次取多数，标签错误率分别为 28.4% 和 34.4%。
2. **随机孪生**：把错标签随机分两半，文件 a 保留前一半的错、改正后一半，文件 b 反过来。这样每个错标签都有一个「看到了它」的学生和一个「没看到」的学生，两者只差这一行标签。
3. **测什么**：在新版本题目上，学生给出老师那个错答案的频率，看到 vs 没看到的差值，叫 transfer。
4. **分两类错误**：训练前让学生对每题采样 16 次，说出过这个错答案至少一次的叫 **reachable**（学生自己够得着的错），一次都没说过的叫 **alien**（对学生来说陌生的错）。

理论上（命题 1），模仿学习对一个标签的拉力是 1 − p（p 是学生训练前给出它的概率），学生越不会说的越被拉；而拒绝采样（RS，只保留答对的样本再训练）和 RL 这类「选择」方式，p = 0 时拉力严格为零：学生自己采样不到，就学不进来。

![据原文 Table 1 数字绘制：七种学习方式下，reachable（蓝）和 alien（橙）两类错误的迁移量，误差线为 95% 区间](2026-12-08-hf-daily-papers-dec08b/imitation-table1-transfer.png)
*这张图看什么：橙柱（陌生错误）只有在蒸馏下明显高于 0，在 RS 和 RL 下几乎贴着零；蓝柱（学生自己够得着的错）则随着 RS 轮数和 RL 步数一路走高，450 步 RL 时达到 +17.3。图为据原文数字重绘，原文 HTML 无嵌入位图。*

**结果**：

| 学习方式 | reachable 错误迁移 | alien 错误迁移 |
|---|---|---|
| 蒸馏老师的推理 | +4.0 | **+3.7** |
| 拒绝采样 1 轮 / 3 轮 | +7.6 / +11.2 | −0.5 / +0.9 |
| RL 高学习率 150 步 / 450 步 | +6.2 / **+17.3** | +0.6 / +1.8 |

三点解读：

- **选择不会引进新错**：陌生错误在 RS 和 RL 下基本不动。同一个错标签，对一些学生 reachable、对另一些 alien，它只在能说出来的学生身上迁移。
- **选择的危害是「挡住纠正」**：文件里多数标签是对的，训练本来会把学生修好（标签正确的题，1 轮 RS 后学生犯老师那个错的频率降 7.8 个百分点）；而标签错误的题，这种纠正就没来。450 步 RL 后，没看到错标签的孪生纠正了 14.1，看到的那个基本原地不动。
- **准确率不会报警**：同一组 RL 运行，迁移量涨到 +19.4 时，测试准确率还涨了 3 点左右。

换成强得多的老师（Phi-4-mini 89.0%、Granite-3.1-8B 84.5%）教较弱的学生时，蒸馏下 reachable 错误迁移 +13.1，同时学生准确率 +7.5 / +8.0。**老师强、学生变好，并不排除错误被一起带过来。**

**最实用的部分是审计规则**：如果只有预算检查 10% 的标签，应该查哪些？

- **reachable-first**（学生 16 次里说过、但不到一半的标签）：能去掉学生多保留的错标签的 **79%**；
- **disagreement-first**（学生最不同意的标签，监督学习里的老习惯）：找到的错标签最多，但只去掉 **21%**，因为那些学生本来就学不进去。

作者的原话很到位：**师生一致常被当成安全信号，但在选择类学习下，它恰恰标出了会造成伤害的标签。**

**要打折扣的地方**：

- 学生 1.5B–14B，多用 LoRA；老师多是小模型。作者自己写明：错误必须是能在新题上复现的「过程」，闭卷事实问答里单个错标签不迁移。
- 命题 1 只覆盖全对或全错的奖励，部分得分的情况另在附录讨论。
- MATH 上模式相同但更慢，且跟弱老师学推理的学生准确率掉 6–18 点。

**对我们有什么用**：做蒸馏或 RL 数据清洗时，审计预算应该花在「学生自己会说、但还不常说」的标签上，而不是「学生最不同意」的标签上。这个量只需要对未训练的学生采样 16 次就能事先算出。

## 精读 3：金融从业者出题，一票否决的红线让分数塌掉（Finance Last Exam: Can Frontier Agents Survive Senior Review on Practitioner-Built Financial Work?，MiniMax，2▲）

**一句话**：Finance Last Exam 用 28 个由资深从业者共建的金融长任务测 agent，同时报「部分得分」和「触碰硬红线即判零」两套分数，发现一加红线所有模型都大幅下滑。

**它要解决什么问题**：金融机构验收工作不是按比例给分，而是「有一处致命错误就整份打回」。只看部分得分的基准会高估模型在真实业务里的可用性。

**怎么做的**：

- **28 个长程任务、1,346 个检查点，其中 89 个是硬红线**；覆盖五个业务线（PE 与基本面研究、投行、资管与风险、战略咨询与商业尽调、保险精算）和七个全球及中国市场。
- 约 40 次与资深从业者的访谈共建任务、场景和评分规则；每个任务的资料室有 1–587 个文件，且故意混入干扰。
- 每个任务有一份简短说明（Brief）和一份详细操作手册（Detailed）；同时报 gated（触红线即挂）和 ungated 分数。裁判是三个不同模型家族组成的评审团。

![Finance Last Exam 图 4：(a) 8 个模型 × 28 个评分单元的 gated 分数矩阵，红色粗体 0 表示触红线整单元归零；(b) 从 Brief 到 Detailed 的配对分数变化](2026-12-08-hf-daily-papers-dec08b/fle-fig4-unit-matrix.png)
*这张图看什么：左边矩阵里的红色 0 就是「一票否决」的直观样子，分布在各个模型身上；右边每条线都向上，说明给详细手册对所有模型都有帮助。*

**结果**（gated，3 次运行）：

| 模型 | Brief | Detailed | 总分（95% 区间） | 不设红线的总分 |
|---|---|---|---|---|
| Claude Opus 5.5 | 38.3 | 62.1 | 50.2 [43.5, 56.4] | 67.3 |
| GPT-6.2 Astra | 36.7 | 54.2 | 45.5 [37.6, 52.8] | 65.2 |
| Gemini-4 Neon | 34.9 | 53.7 | 44.3 [36.9, 51.2] | 63.2 |
| MiniMax M4（作者方内部预览版） | 18.4 | 39.3 | 28.9 [23.3, 34.4] | 50.8 |
| DeepSeek-V4.1 Flash | 12.1 | 24.3 | 18.2 [13.5, 23.0] | 43.1 |

三点解读：

- **红线悬崖**：8 个模型在 Brief 下的平均分，不设红线 49.8，设红线 27.6，没有一个模型 Brief gated 到 40。原文叫它 dealbreaker cliff。
- **差距很大一部分是「有没有人告诉它规程」**：Detailed 手册普遍让分数提高 12.2–23.8 分。例如科创板招股书三张报表的勾稽关系红线，Brief 下 72 次里挂 54 次，Detailed 下 0 次。
- **前几名分不开**：前五名的 95% 区间大幅重叠，这个样本量下 Opus 5.5 与 Astra、Sol、Neon 的排名没有统计意义。判断型检查比机械型检查低 10.5 个百分点（48.8% vs 59.3%）。

**要打折扣的地方**：

- **利益冲突**：这篇与 MiniMax-M4 技术报告出自同一单位，评测里放的是自家尚未发布的内部预览版，图注称它「在开放权重/中国模型档里领先」。但 M4 的区间 [23.3, 34.4] 与 Kimi K3.1 Pro 的 [18.0, 29.6] 重叠，这句话不宜引用。
- 只有 28 个任务；89 条红线由一批访谈对象定，换一家机构的从业者来定，排名可能会变。

**对我们有什么用**：对金融方向的 agent 评估直接可用——「部分得分」和「一票否决」两套分数并报。交易评估里也有天然的红线（超仓、越权下单、用了未来数据），把它们做成否决项而不是扣分项，结论会更接近机构真正的验收方式。相关笔记：[[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]]。

## 其余论文

**agent、自我改进与评测**

- **GigaEvo-Robotics**（30▲）：coding agent 改写机器人控制程序，加上「质量-多样性」搜索来演化控制器。父代和子代在同一批任务配置上配对评测，同时看改进和退步。
- **Code2RSI**（0▲）：从真实场景生成仿真的代码世界模型，把「修好这一个世界」和「更新可复用的约束」分开，只有后者才算自我改进——正好对应 DejaVuBench 说的「区分通用知识和一次性观察」。
- **AOPSI**（5▲）：世界动作模型（预测动作后果的模型）训练时只见过专家动作，自己执行时会偏；作者用复合任务加辅助做在线自我改进。
- **成本感知路由三分类**（11▲）：从经济学角度把「按成本选模型」的路由方法分成三类，指出现有方法目标不同却用同一组指标比较。只读了摘要。
- **多约束视频搜索重排**（0▲）：722 条查询、8,603 个视频上，把查询按约束拆开打分反而输给整条查询的一次 LLM 判断，nDCG@10 低约 0.10。
- **可解释性失控了吗**（0▲）：可解释性方法在未训练的网络上也能给出漂亮的解释（假阳性）。作者整理了「结论类型 × 方法 × 风险」的分类和对应的对照实验，并用 LLM 流水线审计论文有没有做这些对照。
- **Proximal Actor-Critic**（1▲）：解释 critic 在 LLM 强化学习里为什么不好用——回归目标与预训练目标冲突、小的价值漂移被大的回报方差淹没，针对长程多轮工具调用的功劳分配。

**机器人**

- **The Illusion of Success**（5▲）：「任务成功」只检查动作做完了，不检查画面。演示里停顿一会儿，就会把「静止画面」和「零动作」配对，策略学会原地冻住。**通过验收的数据也可能是坏数据**，与上午那份 Agentic Data Curation 找到的「停顿」缺陷是同一个问题。
- **DemoShift-Bench**（1▲）：测上下文学习的机器人策略在五种演示偏移下的表现（视角、速度 ×2 或 ×0.5、干扰物、规格、跨模态冲突）。
- **RoboProgress**（1▲）：先定位物体再放大看状态的进度奖励模型，针对「把没做完误判成做完」。
- **JAM**（4▲）：把观察压成单个状态 token 的联合嵌入预测动作模型。

**模型与训练系统（MiniMax 一组）**

- **MiniMax-M4**（4▲，360 位作者）：开放权重的原生多模态 MoE，总参 2.74T、每 token 激活 66B、上下文 100 万；用 MSA2 和 MFlashKV 把运行时 KV cache 卸到 SSD。这是正式技术报告。
- **MGraph**（2▲）：用多层依赖图观察大规模训练，回答「端到端到底被什么卡住」。
- **KV 补偿到底修了什么**（3▲，单作者）：KV cache 压缩后通常会训一个补偿网络。把它用的统计量换成**另一篇文档**的，仍保留 82–92% 的收益——说明它修的主要不是被丢掉那些 token 的内容。实验设计很干净。
- **Bielik 11B v3.2**（8▲）：欧洲多语言模型的新一轮后训练，1,800 个任务上的裁判评分 7.35 → 8.43。
- **TinyLoop**（2▲）：剪枝后的扩散 Transformer 按块学循环次数，用更少参数保住效果。

**多模态、生成与视觉**

- **统一连续扩散**（31▲，本份最高）：文本和图像都用连续扩散生成，检验能否缓解「自回归文本 + 扩散图像」联合训练时两种目标的冲突。
- **让多模态模型画出所见**（0▲）：让统一模型把自己「看到的」画出来，与原图对比，找出的失败比直接出题多 2.2–4.1 倍。
- **知识电路**（12▲）：知识编辑从「改 FFN 里的记忆」转到「改电路」，针对单跳编辑不能泛化到多跳推理的问题。
- **跨模态表征收敛共享什么**（1▲，单作者）：用信道理论形式化「不同模态的表征会收敛」这一假说，指出能共享的只是两边观察都能看到的内容。
- **MIRAGE**（5▲）：用图像-文本数据合成图像流，答案和该开口的时刻都可精确构造，用来训练流式视频助手。
- **LynnReal-Omni 2.0**（9▲）：27B 的「导演」LLM（基于 Qwen3.8-27B 经 SFT + RLOO 后训练）加 32B / 27B 扩散模型渲染 1080p 影片。
- 其他：WorldGround3D（13▲）、VSurf（6▲）、WorldRender（2▲）、MemCWM（0▲，用代理深度把像素投到历史关键帧，回访时记住外观）、CHARM（1▲）、Inspiration Sliders（2▲）、PaperAvocado（0▲）。

**其他**

- **脑 MRI 基础模型**（6▲）：最大 1B 参数的 3D ViT，用 981 个公开来源的 280 万次扫描训练，30 个任务上分类和分割同时 SOTA。
- **ML-DSA-44 故障极限**（0▲）：这个后量子签名的一种实现，在本地验证完成前就把候选签名写进调用方能看到的缓冲区；在可预测的故障注入下，直接发布和私有暂存两种方式 800/800 次都能恢复出私钥向量，加了密钥绑定掩码后 0/400。这是**实现层**的漏洞，不是格密码数学本身的弱点。

## 本期观察

**记忆和老师信号的问题，都藏在「看平均看不出来」的地方。** DejaVuBench 里，不带记忆的标准差 ≤4.5，带记忆的到 20–41；模仿那篇里，错误迁移涨到 +19.4 时测试准确率还在涨。两篇给的对策是一样的：报方差、报示踪量，不要只报均值。

**「通过了检查的东西是坏的」，本份出现了三次。** DejaVuBench 的过期笔记、Illusion of Success 的「成功」演示、Finance Last Exam 的部分得分（加了红线才露馅）。三处的修法也一样：加一个不由被测方产出的检查——环境核对、闭环可靠性判据、硬红线。

**评测环境自己的漏洞，开始被当成结果来报。** DejaVuBench 附录 C 列出的四条（假设性提问探规则、注释里有规则名、记忆 git 仓库带奖励、测试残留参考答案），比很多主结果更值得照抄自查。类似的「换掉一个输入看结果还在不在」的反事实实验，本份还有 KV 补偿换别人的统计量、让模型画出所见、模仿那篇的随机孪生。

## 留给后续的问题

1. DejaVuBench 的方差主要来自「第一次写下什么」。如果写入记忆时强制附上适用范围和失效条件，种子间方差会不会降？作者没测。
2. 模仿那篇的 reachable-first 审计要对每个标签采样 16 次。在 agent 轨迹（不是单个数字答案）上，「学生会不会说出这个标签」该怎么定义？
3. Finance Last Exam 的 89 条红线换另一家机构的从业者来定，排名会变多少？这决定 gated 分数测的是「金融能力」还是「这批访谈对象的验收习惯」。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.06732](https://huggingface.co/papers/2612.06732) | Unified Continuous Diffusion for Multimodal Modeling |
| [2612.02290](https://huggingface.co/papers/2612.02290) | GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots |
| [2612.10884](https://huggingface.co/papers/2612.10884) | DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons? |
| [2612.11709](https://huggingface.co/papers/2612.11709) | WorldGround3D: Any-Prompt Monocular 3D Grounding in the Wild |
| [2612.09775](https://huggingface.co/papers/2612.09775) | Knowledge Circuits for Knowledge Manipulation in Large Language Models |
| [2612.07500](https://huggingface.co/papers/2612.07500) | Three Types of Cost-Aware LLM Routing |
| [2612.11071](https://huggingface.co/papers/2612.11071) | LynnReal-Omni 2.0: Scaling Agentic Multimodal Video Models with a Director LLM for 1080p Film Production and World Interaction |
| [2612.10041](https://huggingface.co/papers/2612.10041) | Bielik 11B v3.2: Multilingual Continual Pre-training and Post-training for European Languages |
| [2612.07385](https://huggingface.co/papers/2612.07385) | Scaling Enables Generalist Brain MRI Foundation Models |
| [2612.10398](https://huggingface.co/papers/2612.10398) | VSurf: Feed-forward Visual Surface Learning with Structured Scene States |
| [2612.07980](https://huggingface.co/papers/2612.07980) | AOPSI: Assisted On-Policy Self-Improvement for World Action Models |
| [2612.10781](https://huggingface.co/papers/2612.10781) | The Illusion of Success: Why Valid Demonstrations Break Visuomotor Policies |
| [2612.11602](https://huggingface.co/papers/2612.11602) | MIRAGE: Unlocking Proactive Video Understanding from Image Streams |
| [2612.10944](https://huggingface.co/papers/2612.10944) | JAM: A Joint-Embedding Predictive Action Model for Visual Robot Control |
| [2612.11484](https://huggingface.co/papers/2612.11484) | MiniMax-M4: Scaling Model Intelligence Under Compute Constraints |
| [2612.11620](https://huggingface.co/papers/2612.11620) | What Learned KV-Cache Compensation Actually Repairs |
| [2612.10511](https://huggingface.co/papers/2612.10511) | Finance Last Exam: Can Frontier Agents Survive Senior Review on Practitioner-Built Financial Work? |
| [2612.10823](https://huggingface.co/papers/2612.10823) | TinyLoop: Selective Block Looping Makes Parameter-Efficient DiTs |
| [2612.11002](https://huggingface.co/papers/2612.11002) | Inspiration Sliders: Exploring Inspiration with Training-Free Image Editing |
| [2612.11421](https://huggingface.co/papers/2612.11421) | MGraph: A Multi-Level Graph-Based System for Observing, Diagnosing, and Simulating Large-Scale LLM Training |
| [2612.11702](https://huggingface.co/papers/2612.11702) | WorldRender: A Multi-Modal and Multi-Fidelity Dataset for Proxy-Conditioned World Modeling |
| [2612.03308](https://huggingface.co/papers/2612.03308) | CHARM: Compressible Hilbert Order Autoregressive Model for Image Generation |
| [2612.08354](https://huggingface.co/papers/2612.08354) | What Do Converging Representations Share? A Channel-Theoretic Content Decomposition of Cross-Modal Alignment |
| [2612.08887](https://huggingface.co/papers/2612.08887) | DemoShift-Bench: Are In-Context Learning Robot Policies Ready Beyond Curated Demonstrations? |
| [2612.10013](https://huggingface.co/papers/2612.10013) | RoboProgress: Dense Reward Prediction with Spatio-Temporal Reasoning |
| [2612.10857](https://huggingface.co/papers/2612.10857) | Proximal Actor-Critic |
| [2612.11691](https://huggingface.co/papers/2612.11691) | Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own |
| [2611.35666](https://huggingface.co/papers/2611.35666) | How Should We Rerank Multi-Constraint Video Search? Whole-Query Judgments, Frames, and Their Cost |
| [2611.40749](https://huggingface.co/papers/2611.40749) | Code2RSI: Towards Recursive Self-Improvement for Real-to-Sim Code World Models |
| [2612.06486](https://huggingface.co/papers/2612.06486) | MemCWM: Memory for Revisits in Code World Models |
| [2612.08803](https://huggingface.co/papers/2612.08803) | Fault Limits of Key-Bound Masked Publication for ML-DSA-44: Cross-ISA Counterexamples, Key Recovery, and a Hardened Release Decision |
| [2612.09390](https://huggingface.co/papers/2612.09390) | Drawing What Multimodal Models See Reveals What They Miss |
| [2612.10031](https://huggingface.co/papers/2612.10031) | Is AI Interpretability Out of Control? Mapping and Auditing Methodological Risks |
| [2612.11037](https://huggingface.co/papers/2612.11037) | PaperAvocado: Text-to-SVG Generation for Academic Illustrations |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二跑（12-08 周二 17:41 UTC，systemd `digest-hf-pm` 触发）。早上那份是 [[2026-12-08-hf-daily-papers-dec04-dec08]]（07:58）。
> **读取时刻**：12-08 17:42 UTC，快照 `~/fetch-cache/hf70/`；基线 `~/fetch-cache/hf69/`（mtime 12-08 07:58）。
> `date -u` 是 12-08 17:41，`runlog check` 是 `RUNLOG OK`，早班 07:57 正常跑完，所以这是当天第二份，加后缀 `b`。cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

#### Context

#### 桶读数（id 集合差）

| 桶 | 12-08 07:58 | 12-08 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | 0（`[]`） | 0（`[]`） | — | — |
| 12-07（周一） | 54 | 54 | 0 | 0 |
| **12-08（周二）** | 30 | **63** | **34** | **1** |

窗口唯一 **195** 篇，跨桶移动 0。两次快照共有的 161 篇 upvote 逐篇比 **50 涨 / 0 跌 / 111 平**。12-09 返回错误对象（`date must be ≤ 2026-12-08`），已丢弃。

**消失的那一篇**是 `2612.01093`（Revisiting SPIR-Based PSI: A Computational Perspective，0▲，早上在 12-08 桶）。我另抓了 11-30 ~ 12-03 四个桶（`hf70/check/`，不进窗口），9 个桶里都没有它。⚠️ 早上那份引用了它，所以那份的核验 ① 拿 17:42 的快照去跑会失败；它在 07:58 的快照下是对的，**不改早上那份**。按 11-26 的教训，只记「17:42 时不在我查的 9 个桶里」，明天复查再判是否移除。

**LimX 三篇**（`2611.38624` / `2611.38651` / `2611.38824`，早上那份记为离开 12-07 桶）：17:42 仍不在 9 个桶里。这是连续两次快照都查不到，⚠️ 离「跨几天持续查不到」还差一天以上，暂不判移除。

#### 预测（抓取前写下，`hf70/PREDICTION.txt`）

| 项 | 预测 | 实测 | 结果 |
|---|---|---|---|
| 12-08 桶 | 点 55，[40, 80] | 63 | 区间内，点估计偏低 8 |
| A（新 id） | 点 25，[8, 50] | 34 | 区间内，偏低 9 |
| 12-04 / 12-07 增量 | +0 ~ +3 | +0 / +0 | 成立 |
| 消失 | 0–3 | 1 | 成立 |
| 新 id 中 12-08 arXiv 日期 | ≤ 3 | 0 | 成立 |

证伪条件是「A 不在 [8, 50]、≥4 篇 12-08 日期、≥4 篇消失」，一条都没触发。本周两个工作日下午：**周一 +23 · 周二 +33**；上周同期 +28 / +36 / +31 / +17 / +22。白天增量里当天 arXiv 日期为 0 的读数现在是 8/8 次。

34 篇新 id 的 arXiv 日期：12-07（周一）17 · 12-04 6 · 12-06 5 · 12-05 2 · 12-03 / 12-02 / 11-30 / 11-26 各 1。

#### 去重

- **A**（对比早上快照 `hf69` 的 162 个 id）= **34**
- **B**（对比覆盖过 12-04 ~ 12-08 桶的 9 份 digest，nov30-dec04 到 dec04-dec08，的引用 id）= **34**
- `B − A = 0`，`A ∖ B = 0`

`A = B` 是**成因①**：窗口与早上那份完全重叠（同一组五个桶），而早上那份把它看到的 12-04 ~ 12-08 残留全部逐条引用了，所以「上次看到但没引用」这一部分是 0。这一次的相等携带「早上覆盖率 100%」这个信息。

#### 单位聚合

34 篇作者两两比对：

- **MiniMax-M4（2612.11484）· Finance Last Exam（2612.10511）· MGraph（2612.11421）同属 MiniMax**：M4 与 MGraph 共 18 位作者、M4 与 Finance Last Exam 共 7 位，三篇都有 Pengyu Zhao。因此记作一个单位。下面讲 Finance Last Exam 时这一点直接相关。
- WorldRender（2612.11702）与 PaperAvocado（2612.11037）只共「Yiran Wang」一人，按同名不同人记。

约 **32 个单位**。本份按惯例全列。

#### 论文总览（含 arXiv 日期与主题）

| # | arXiv | 标题 | ▲ | arXiv 日期 | 主题 |
|---|---|---|---|---|---|
| 1 | 2612.06732 | [Unified Continuous Diffusion for Multimodal Modeling](https://huggingface.co/papers/2612.06732) | 31 | 12-04 | 多模态 / 扩散 |
| 2 | 2612.02290 | [GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots](https://huggingface.co/papers/2612.02290) | 30 | 12-07 | 具身 / 演化 |
| 3 | 2612.10884 | [DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons?](https://huggingface.co/papers/2612.10884) | 18 | 12-07 | agent 记忆 / 评测 |
| 4 | 2612.11709 | [WorldGround3D: Any-Prompt Monocular 3D Grounding in the Wild](https://huggingface.co/papers/2612.11709) | 13 | 12-07 | 3D 视觉 |
| 5 | 2612.09775 | [Knowledge Circuits for Knowledge Manipulation in Large Language Models](https://huggingface.co/papers/2612.09775) | 12 | 12-06 | 知识编辑 / 机制 |
| 6 | 2612.07500 | [Three Types of Cost-Aware LLM Routing](https://huggingface.co/papers/2612.07500) | 11 | 12-04 | 路由 / 成本 |
| 7 | 2612.11071 | [LynnReal-Omni 2.0: Scaling Agentic Multimodal Video Models with a Director LLM for 1080p Film Production and World Interaction](https://huggingface.co/papers/2612.11071) | 9 | 12-07 | 视频生成 / agent |
| 8 | 2612.10041 | [Bielik 11B v3.2: Multilingual Continual Pre-training and Post-training for European Languages](https://huggingface.co/papers/2612.10041) | 8 | 12-06 | 多语言 LLM |
| 9 | 2612.07385 | [Scaling Enables Generalist Brain MRI Foundation Models](https://huggingface.co/papers/2612.07385) | 6 | 12-04 | 医疗影像 |
| 10 | 2612.10398 | [VSurf: Feed-forward Visual Surface Learning with Structured Scene States](https://huggingface.co/papers/2612.10398) | 6 | 12-07 | 3D 重建 |
| 11 | 2612.07980 | [AOPSI: Assisted On-Policy Self-Improvement for World Action Models](https://huggingface.co/papers/2612.07980) | 5 | 12-04 | 具身 / 自我改进 |
| 12 | 2612.10781 | [The Illusion of Success: Why Valid Demonstrations Break Visuomotor Policies](https://huggingface.co/papers/2612.10781) | 5 | 12-07 | 具身 / 数据筛选 |
| 13 | 2612.11602 | [MIRAGE: Unlocking Proactive Video Understanding from Image Streams](https://huggingface.co/papers/2612.11602) | 5 | 12-07 | 流式视频 |
| 14 | 2612.10944 | [JAM: A Joint-Embedding Predictive Action Model for Visual Robot Control](https://huggingface.co/papers/2612.10944) | 4 | 12-04 | 具身 / 世界模型 |
| 15 | 2612.11484 | [MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://huggingface.co/papers/2612.11484) | 4 | 12-07 | MoE / 系统 |
| 16 | 2612.11620 | [What Learned KV-Cache Compensation Actually Repairs](https://huggingface.co/papers/2612.11620) | 3 | 12-07 | KV cache |
| 17 | 2612.10511 | [Finance Last Exam: Can Frontier Agents Survive Senior Review on Practitioner-Built Financial Work?](https://huggingface.co/papers/2612.10511) | 2 | 12-07 | 金融 / 评测 |
| 18 | 2612.10823 | [TinyLoop: Selective Block Looping Makes Parameter-Efficient DiTs](https://huggingface.co/papers/2612.10823) | 2 | 12-07 | 循环 / DiT |
| 19 | 2612.11002 | [Inspiration Sliders: Exploring Inspiration with Training-Free Image Editing](https://huggingface.co/papers/2612.11002) | 2 | 12-07 | 图像编辑 |
| 20 | 2612.11421 | [MGraph: A Multi-Level Graph-Based System for Observing, Diagnosing, and Simulating Large-Scale LLM Training](https://huggingface.co/papers/2612.11421) | 2 | 12-07 | 训练系统 / 可观测 |
| 21 | 2612.11702 | [WorldRender: A Multi-Modal and Multi-Fidelity Dataset for Proxy-Conditioned World Modeling](https://huggingface.co/papers/2612.11702) | 2 | 12-07 | 世界模型 / 数据集 |
| 22 | 2612.03308 | [CHARM: Compressible Hilbert Order Autoregressive Model for Image Generation](https://huggingface.co/papers/2612.03308) | 1 | 12-02 | 图像生成 |
| 23 | 2612.08354 | [What Do Converging Representations Share? A Channel-Theoretic Content Decomposition of Cross-Modal Alignment](https://huggingface.co/papers/2612.08354) | 1 | 12-04 | 表征 / 理论 |
| 24 | 2612.08887 | [DemoShift-Bench: Are In-Context Learning Robot Policies Ready Beyond Curated Demonstrations?](https://huggingface.co/papers/2612.08887) | 1 | 12-05 | 具身 / 评测 |
| 25 | 2612.10013 | [RoboProgress: Dense Reward Prediction with Spatio-Temporal Reasoning](https://huggingface.co/papers/2612.10013) | 1 | 12-06 | 具身 / 奖励模型 |
| 26 | 2612.10857 | [Proximal Actor-Critic](https://huggingface.co/papers/2612.10857) | 1 | 12-07 | RL / 信用分配 |
| 27 | 2612.11691 | [Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own](https://huggingface.co/papers/2612.11691) | 1 | 12-07 | 蒸馏 / RL |
| 28 | 2611.35666 | [How Should We Rerank Multi-Constraint Video Search? Whole-Query Judgments, Frames, and Their Cost](https://huggingface.co/papers/2611.35666) | 0 | 11-26 | 检索 / 评测 |
| 29 | 2611.40749 | [Code2RSI: Towards Recursive Self-Improvement for Real-to-Sim Code World Models](https://huggingface.co/papers/2611.40749) | 0 | 11-30 | RSI / 世界模型 |
| 30 | 2612.06486 | [MemCWM: Memory for Revisits in Code World Models](https://huggingface.co/papers/2612.06486) | 0 | 12-03 | 世界模型 / 记忆 |
| 31 | 2612.08803 | [Fault Limits of Key-Bound Masked Publication for ML-DSA-44: Cross-ISA Counterexamples, Key Recovery, and a Hardened Release Decision](https://huggingface.co/papers/2612.08803) | 0 | 12-05 | 后量子 / 侧信道 |
| 32 | 2612.09390 | [Drawing What Multimodal Models See Reveals What They Miss](https://huggingface.co/papers/2612.09390) | 0 | 12-06 | 多模态 / 可解释 |
| 33 | 2612.10031 | [Is AI Interpretability Out of Control? Mapping and Auditing Methodological Risks](https://huggingface.co/papers/2612.10031) | 0 | 12-06 | 可解释性 / 方法学 |
| 34 | 2612.11037 | [PaperAvocado: Text-to-SVG Generation for Academic Illustrations](https://huggingface.co/papers/2612.11037) | 0 | 12-07 | 科研图表 |

#### 精读取全文记录

- DejaVuBench：全文取自 HF `.md`（121,234 字节，真内容，不是外壳）。
- Imitation：HF `.md` 取到 131,340 字节全文。arXiv HTML 无嵌入位图，正文配图为据 Table 1 数字用 matplotlib 重绘（`imitation-table1-transfer.png`，12-15 改写时补）。
- Finance Last Exam：图 4 于 12-15 改写时从 `arxiv.org/html/2612.10511v1/fig_main_results.png` 取得（93,371 字节 PNG），存为 `fle-fig4-unit-matrix.png`。

#### 原稿中的补充细节与旧笔记关联（存档）

- DejaVuBench 四个臂的原始描述：control（每题新会话）· ICL（历史带着走，75% 时压缩）· file store（agent 自己写 markdown 记忆、可覆盖）· Mem0（harness 提取事实、只追加不覆盖、取 top-10 注入）。九个模型，自建最小 harness（bash / read_file / write_file / finish），另跑了 Claude Code 与 Codex 作参照。
- DejaVuBench 其余反作弊条目：APIArch 的缓解注释里写着规则名，120 个 control 任务里 103 个读到了；SWE-Marathon 的 verifier 会把解密后的参考解与隐藏测试留在磁盘上，重试前必须清掉；清不掉就判这次失败。启动脚本不带 `/memory/.git` mask 拒绝启动。
- DejaVuBench 跨尝试：SBV-Hard 只给二元反馈时，记忆对 Sonnet-5.5 与 GPT-6.1-Sol 有帮助，对 GPT-6-Luna / Qwen3.8-27B 没帮助，对 Nemotron-3.5-Super-VL 有害。
- Imitation：代码任务的 rollout 全部有日志，150 步 RL 中 rollout 产出了 8.8% 的 alien 标签，它们迁移 +27.4，其余不动；alien 中训练时被暴露学生采样到过的，3 轮 RS 下迁移 +10.8、450 步 RL 下 +10.6。450 步 RL 后在新题上 reachable-first 多降 +5.0 点。暴露学生相对起点 +3.2 [−1.7, 7.5]。作者有 AI 使用声明。
- Finance Last Exam：五业务线任务数 PE 与基本面研究 7 / 投行 3 / 资管与风险 6 / 战略咨询与商业尽调 6 / 保险精算 6；裁判 jury 净偏差 <0.5pp，3 份 gold 包 / 14 个红线上 0 误杀；保险精算门通过率 61.3% → 82.3%。完整 Table 4：

| 模型 | Brief | Detailed | All | 95% CI | ungated All |
|---|---|---|---|---|---|
| Claude Opus 5.5 | 38.3 | 62.1 | 50.2 | [43.5, 56.4] | 67.3 |
| GPT-6.2 Astra | 36.7 | 54.2 | 45.5 | [37.6, 52.8] | 65.2 |
| GPT-6.2 Sol | 34.3 | 56.2 | 45.3 | [37.8, 52.1] | 63.5 |
| Gemini-4 Neon | 34.9 | 53.7 | 44.3 | [36.9, 51.2] | 63.2 |
| Gemini-4 Carbon | 30.5 | 43.4 | 37.0 | [30.1, 43.8] | 61.1 |
| MiniMax M4（**作者方内部预览 checkpoint**） | 18.4 | 39.3 | 28.9 | [23.3, 34.4] | 50.8 |
| Kimi K3.1 Pro | 15.8 | 31.9 | 23.8 | [18.0, 29.6] | 50.2 |
| DeepSeek-V4.1 Flash | 12.1 | 24.3 | 18.2 | [13.5, 23.0] | 43.1 |

- 11-30 那份的 *More Informed Teachers, Less Reliable Supervision* 说的是「坏在 token 不在判断」；这篇给的是另一个切分：**同一个错误，经由哪种通道进入**。两者都说明「看最终准确率」看不到教师的影响。
- 11-28 那份的 *LLMs Memorize Their Own Hallucinations*（结果奖励把推理链里自编的假事实奖励进权重）是这篇「选择固化学生自己的错」的一个具体机制；这篇多给了一个可事先计算的筛选量 p。
- 原稿：[GigaEvo-Robotics](https://huggingface.co/papers/2612.02290)（30▲）：编码 agent ＋ rollout 驱动的程序改写 ＋ quality-diversity 搜索演化机器人控制器；**父子在同一批任务配置上配对评测**，同时看改进与回退。这正是 TransHarness / Sharing Corrections 那条「拆成恢复与回退」的做法搬到控制器演化。
- 原稿：[Code2RSI](https://huggingface.co/papers/2611.40749)（0▲）：Real-to-Sim 代码世界模型的 harness，**把「修好这一个世界」与「更新可复用约束」分开**，只有后者算自我改进 ＝ DejaVuBench 说的「区分可复用知识与单次观察」的一个具体实现。
- 原稿：Is AI Interpretability Out of Control? 与 11-26 那份「零基线 / 反事实探针」同一取向；The Illusion of Success 与 12-03 的 *Green CI, Swallowed Errors* 同形。
- 原稿：[MiniMax-M4](https://huggingface.co/papers/2612.11484)（4▲，360 位作者）：开放权重原生多模态 MoE，**2.74T 总参 / 66B 激活 / 1M 上下文**；MSA2 ＋ MFlashKV 把运行时 KV 卸到 SSD。MSA2 的机制我 12-07 早上那份已深读（见 [[2026-12-07-hf-daily-papers-dec03-dec07]]），tech-blogs W50b 记了 MFlashKV 的厂商博文；本篇是正式技术报告。
- 原稿：[Fault Limits of Key-Bound Masked Publication for ML-DSA-44](https://huggingface.co/papers/2612.08803)（0▲）：ML-DSA-44 实现在本地验证完成前就把候选签名写进调用方可见缓冲区；可预测种子故障下直接发布与私有暂存 800/800 次恢复出私钥向量 s₁，key-bound masking 0/400。因此后量子签名在**实现层**的失效，与 W49 那几条「格密码底层数学弱点」不是同一层，不合并。
- 原稿 Open Questions 第 1 条附注：EAL-Bench 的 scope / validity / revocation 字段。
- 原稿 Open Questions（运维）：`2612.01093` 与 LimX 三篇明天是否重现。

#### 落盘核验

改写后（12-15 03:31 UTC，对照 hf70）：① 38 个 id 中不在窗口 4 个（2611.38624、2611.38651、2611.38824、2612.01093，均只出现在上面的消失说明里，与改写前相同）· ② 参考文献 label↔title 0 不符 · ③ 图 3 张全部可解析（新增 2 张）· ④ 表行 68（两张表）▲ 0 不符 · ⑤ 不在 bib 0。

</details>
