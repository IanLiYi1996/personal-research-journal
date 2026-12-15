# HF 每日论文 · 12 月 5–9 日：对着评测器练出来的分，换个评测器就倒退；换 harness，分数不变、成本差 5 倍

> 本份覆盖 12-05 ~ 12-09 进入 Hugging Face Daily Papers 的新论文，选 37 篇。

## 今天看什么

- **一份把「刷榜」得失都摊开的开放后训练报告。** [ZGCM-1.5-27B](https://huggingface.co/papers/2612.09708) 用公开基准上的失败题去造新训练任务（作者自称 benchmaxxing，即「对着基准优化」）。最干净的发现：只对着旧版评测器造任务的专家模型，旧版上涨 5.7 分，评测器一升级就比基座低 12.9 分；混合训练的模型反而涨得最多。**最值得读。**
- **同一个模型，换个 harness，成功率基本不变，账单最多差 5.1 倍。** [HarnessTax](https://huggingface.co/papers/2612.05657)（Berkeley）比较 Claude Code、Codex CLI 和只有四个工具的开源 Pi。harness 指包在模型外面的那层程序：工具、上下文管理、子 agent 调度。72 组比较里一半成功率相似，钱主要花在反复重发的上下文上。
- **自我改进要看「没见过的输入」。** [RSI-Exam](https://huggingface.co/papers/2612.12838) 让 agent 在可见输入上改方法、在隐藏输入上打分，19 个系统全部在隐藏输入上掉分；[Armil](https://huggingface.co/papers/2612.11567) 显示，只看输出容差的晋升规则会把一个错误 kernel 写进基线。
- **语音模型「先说话、晚下结论」。** [Speak Early, Commit Late](https://huggingface.co/papers/2612.12517) 让模型边说边想，但结论和数字要等推理支持才说出口，说出口的答案准确率从 83.1% 升到 97.6%。
- **多数投票的便宜版本。** [First-to-Repeat Sampling](https://huggingface.co/papers/2612.08857)：一条条采样，某个答案第二次出现就停，平均 2.64 次就停，用 4% 的成本拿回多数投票约八成的收益。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [ZGCM-1.5-27B](https://huggingface.co/papers/2612.09708) | 全开放后训练：用公开基准的失败造新任务，涨跌都报 | 54 |
| 2 | [Speak Early, Commit Late](https://huggingface.co/papers/2612.12517) | 全双工语音模型边说边想，结论要等推理支持才说 | 46 |
| 3 | [Code Any Shape](https://huggingface.co/papers/2612.11712) | 单张图片直接生成可编辑的 3D 程序 | 38 |
| 4 | [RSI-Exam 1.0](https://huggingface.co/papers/2612.12838) | 80 个研究任务测改进能否留到隐藏输入上 | 31 |
| 5 | [MetroMesh](https://huggingface.co/papers/2612.13005) | 从稀疏航拍图生成城市网格 | 29 |
| 6 | [EdenLive](https://huggingface.co/papers/2612.11880) | 引擎管世界状态、生成模型只管渲染，实时出画面 | 28 |
| 7 | [ECOS](https://huggingface.co/papers/2612.09310) | 在线自蒸馏里把熵骤降当崩溃预警并校准 | 19 |
| 8 | [WearAct](https://huggingface.co/papers/2612.13700) | 流式、可交互的视频虚拟试穿 | 19 |
| 9 | [Rotated Fourier Surrogate](https://huggingface.co/papers/2612.00568) | 替代 STE 的通用量化梯度估计器 | 17 |
| 10 | [DexWAM](https://huggingface.co/papers/2612.09718) | 用 5 万小时以上人类第一人称数据预训练灵巧手模型 | 16 |
| 11 | [PointSplatV2](https://huggingface.co/papers/2612.11717) | 基于查询的前馈 4D 高斯重建 | 15 |
| 12 | [ReViSE](https://huggingface.co/papers/2612.01887) | VLM 诊断失败轨迹、生成纠错监督，迭代改进机器人策略 | 14 |
| 13 | [LiteVA](https://huggingface.co/papers/2612.07734) | 工厂场景用任务编号代替语言，950 万参数小策略 | 11 |
| 14 | [StreamAPD](https://huggingface.co/papers/2612.11333) | 把流式视频 agent 框架蒸馏进模型权重 | 11 |
| 15 | [DreamLite2](https://huggingface.co/papers/2612.12225) | 0.39B 端侧图像生成与编辑，手机上 3 秒内出图 | 10 |
| 16 | [OSCP](https://huggingface.co/papers/2612.13675) | agent RL 的辅助目标改为预测「到成功为止的状态变化」 | 10 |
| 17 | [What Memory Do World Models Need?](https://huggingface.co/papers/2612.13504) | 按注意力头给世界模型分配不同类型的记忆 | 9 |
| 18 | [WorldBind](https://huggingface.co/papers/2612.11686) | 显式对应关系，一个模型做六种 4D 合成 | 8 |
| 19 | [RiboLoop](https://huggingface.co/papers/2612.12434) | 循环共享层的 RNA 基础模型，参数约为 Evo 2 的 1/260 | 8 |
| 20 | [AmphionLive](https://huggingface.co/papers/2612.13684) | 开源全双工语音 agent，附 5.58 万小时对话语料 | 8 |
| 21 | [MiniMax-H3 on Ascend NPUs](https://huggingface.co/papers/2612.09934) | 视频生成稀疏注意力在昇腾 NPU 上的部署优化 | 5 |
| 22 | [Be Precise](https://huggingface.co/papers/2612.08204) | 给预训练生成器加结构化属性控制 | 5 |
| 23 | [JanusWorld](https://huggingface.co/papers/2612.13205) | 让视频世界生成器同时兼任记忆器 | 4 |
| 24 | [Armil](https://huggingface.co/papers/2612.11567) | 模型优化自己运行的底层代码，过独立验证才晋升 | 4 |
| 25 | [FireAnt](https://huggingface.co/papers/2612.06285) | 端侧手机 agent，在结构化 API 而非像素上行动 | 3 |
| 26 | [Q-Filtered Decoding](https://huggingface.co/papers/2612.11172) | 解码时只删会导致失败的 token，尽量不改原回答 | 3 |
| 27 | [Improving Hybrid Attention](https://huggingface.co/papers/2612.13428) | 自回归视频生成的混合注意力，加速约 2 倍 | 3 |
| 28 | [HarnessTax](https://huggingface.co/papers/2612.05657) | 同模型换 harness：成功率几乎不变，成本最多差 5.1 倍 | 3 |
| 29 | [First-to-Repeat Sampling](https://huggingface.co/papers/2612.08857) | 答案第二次出现就停，4% 成本拿回约八成投票收益 | 2 |
| 30 | [Off-Policy Hindsight Distillation](https://huggingface.co/papers/2612.08251) | 学生不自己生成，重放老师的训练批次来蒸馏 | 1 |
| 31 | [Compressing Lean Proofs](https://huggingface.co/papers/2612.13303) | 把 7 万行黎曼猜想 Lean 证明压成人能读的数学文本 | 1 |
| 32 | [Seeing Is Not Using](https://huggingface.co/papers/2612.11792) | 推理中写出框坐标，对答案几乎没影响 | 1 |
| 33 | [Cloak](https://huggingface.co/papers/2612.10316) | 能穿透测试时防御的音频越狱攻击 | 1 |
| 34 | [Skill-Routed Agentic Delegation](https://huggingface.co/papers/2612.11154) | 视觉推理里把子任务连同技能派给子 agent | 1 |
| 35 | [How Should We Scale Visual Generation at Test Time?](https://huggingface.co/papers/2612.11710) | 图像生成的测试时算力：并行采样还是迭代精修 | 1 |
| 36 | [All Strong Chess AIs Are Alike](https://huggingface.co/papers/2612.09309) | 强棋类 AI 的内部表征趋同，与训练方式无关 | 0 |
| 37 | [LoopViM](https://huggingface.co/papers/2612.11715) | 循环视觉记忆 Transformer 做多视角 3D 重建 | 0 |

## 精读 1：刷榜的收益和代价，一次全报出来（ZGCM-1.5-27B，中关村人工智能研究院 ZGCM Team，54▲）

**一句话**：ZGCM 团队用公开基准上的失败题造新训练任务，把 Qwen3.8-27B 后训练成 ZGCM-1.5-27B，并把权重、数据、环境和基础设施代码全部开放；它最有价值的地方是把涨分和掉分都如实报了。

**它要解决什么问题**：后训练常被批评「刷榜」：模型在公开基准上涨分，换个场景就不行。作者干脆把这件事当成方法来做，并公开问一个问题：对着基准优化，到底能换来多少可迁移的能力，代价在哪里？

**怎么做的**（作者把流程叫 Environment–Task RSI）：

1. **找失败**：在每个目标基准上逐题比较学生（Qwen3.8-27B）和老师的表现，由一个分析 agent 读执行轨迹和评测反馈找出失败点。参考解和测试代码只给分析 agent 看，不给收集训练轨迹的 agent。
2. **造新题**：把失败拆成「原子能力 + 依赖步骤」，保留依赖、换掉证据（换公司、换规则、换后续计算），或重组步骤。作者明确要求不能只是改写指令或换数字，并做了污染筛查。
3. **严验收**：每道新题打包成可执行环境和验收标准，验收要能区分正确解和绕过关键要求的捷径。题目反复失败时，先排除环境缺陷；修订后作为新版本重新验收，而不是放宽评分。
4. **训练**：收集通过的轨迹做 SFT（监督微调）。每轮都从原始 Qwen3.8-27B 重新训，而不是在上一轮权重上续训；最后把 12 个基准分支的数据合起来训一个模型。

![ZGCM-1.5 总览：左为 in-distribution 基准，右为基础设施、MXFP4 推理与 Environment–Task RSI 流程](2026-12-09-hf-daily-papers-dec05-dec09/zgcm-teaser.png)
*这张图看什么：左边柱状图里深蓝色的 ZGCM 在多数训练分布内基准上领先同尺寸对手；但图上没有留出集，真正说明问题的是下面两张表。*

**结果一：评测器一升级，专家模型掉到基座以下**（Table 8，APEX-Agents 基准，分数为 Mean / Pass@1）

| 模型 | 旧评测器 1.0 | 比基座 | 新评测器 1.1 | 比基座 |
|---|---|---|---|---|
| Qwen3.8-27B（基座） | 43.33 / 29.79 | — | 61.70 / 47.08 | — |
| 领域专家（只按 1.0 参考造任务） | 49.06 / 33.89 | **+5.73** / +4.10 | 48.83 / 37.50 | **−12.87** / −9.58 |
| DomainMix（多领域混合） | 44.37 / 32.08 | +1.04 / +2.29 | 70.26 / 57.08 | +8.56 / +10.00 |
| ZGCM-1.5-27B | 44.56 / 31.46 | +1.23 / +1.67 | 70.37 / 59.17 | +8.67 / +12.09 |

这是全份最干净的一张表：**旧评测器上涨得最多的模型，换了评测器后跌得最多；旧评测器上几乎没涨的混合模型，换了评测器后涨得最多。** 作者的结论很克制：多样的任务混合偏向可复用能力，而不是针对某个评测器的策略。

**结果二：留出集上有涨有跌**（Table 5，三个模型同一子集、同一设置）

| 留出基准 | Qwen3.8-27B | ZGCM-1.5-27B | 变化 |
|---|---|---|---|
| OfficeQA-Pro V2 | 33.33 | 43.33 | +10.00 |
| SWE-bench Pro | 53.60 | 59.10 | +5.50 |
| HLE（带工具） | 40.70 | 45.40 | +4.70 |
| TerminalWorld | 51.03 | 46.04 | **−4.99** |
| BankerToolBench | 20.00 | 16.00 | **−4.00** |

掉分的两项，作者解释为「训练的能力和测的能力不对齐」。ZGCM 训的是 Terminal-Bench 那一类任务（Terminal-Bench 2.1 从 70.79 升到 83.15），而 TerminalWorld 测底层命令与环境交互，两者的相关系数只有 0.20。**同一领域、名字相近的两个基准，一个涨 12 分，一个跌 5 分。**

另外两个值得记的发现：

- **老师答对，学生不一定学得会。** 部分合成数据上，用 DeepSeek-V4.1-Flash 的成功轨迹微调学生，学生在同一批任务上反而变差。对策是一个便宜的筛选：候选轨迹先训一个 epoch，分数掉了就换老师（通常换成同家族的 Qwen3.8-Flash / Max）。作者写明这只是挑选启发式，不能诊断退化原因。
- **技能提示可以训练时用、推理时不用。** 在 220 个 FrontierFinance 金融任务上，老师带着优化过的技能提示生成轨迹，训练时把技能文本从 prompt 里删掉。学生 R_all 从基座的 48.37 升到 58.15，比直接蒸馏老师（54.59）高 3.56。代价是平均每题工具调用从 49.36 次升到 129.69 次，多了 1.6 倍。
- **工程数字**：FP8 混合精度等优化让联合 SFT 快 3.23 倍；W4A8（MXFP4）量化推理把单卡显存占用从 50.22 GiB 降到 17.23 GiB，两卡各放一个副本时吞吐 5,302 tok/s，是 BF16 的 3.16 倍（vLLM 0.31.0、合成定长请求、关闭前缀缓存）。
- **数据流程能自动到什么程度**：14 名参与者给合成数据流程的八个环节打自主度（L1–L5）。执行类环节高（环境构造 12/14 评为 L4），规划类环节低（合成规划 11/14 评为 L2）。这是主观评分。

**要打折扣的地方**：

- 所有结果都是单次运行，没有种子和区间。APEX 的 −12.87 幅度大，大概不是噪声；TerminalWorld −4.99、BankerTool −4.00 是否真退化，判断不了。
- 摘要说「超过 GLM-5.2 的公开分」，但那是公开分，harness 和任务集不同，作者自己也标了不可直接比。
- 去污染的具体判据分散在附录各分支里，这里只读了 FrontierFinance 一支。
- 作者自己承认：这套流程只能学到「基准问什么、环境能验证什么」，用户真实会话里的澄清与纠错目前没有学习通道。

**对我们有什么用**：两条直接可用。第一，评估后训练效果时，至少要换一个评测器版本或一个相近但不同的留出基准再测一遍，单一评测器上的涨分不可信。第二，报分时要同时报动作成本（工具调用次数），金融任务上分数涨 10 分的同时调用次数翻了 2.6 倍。

## 精读 2：harness 主要决定账单，不太决定成绩（HarnessTax，Berkeley，3▲）

**一句话**：Melissa Pan、Ion Stoica、Matei Zaharia 等人用 7,092 次配对实验比较三个生产级编码 harness，发现同一个模型换 harness 时成功率大多差不多，成本却最多差 5.1 倍，作者把多出来的钱叫「harness 税」。

**它要解决什么问题**：编码 agent 的效果到底是模型带来的，还是外面那层 harness 带来的？厂商通常默认「自家模型配自家 harness 最好」，但没人在统一条件下认真比过成功率和成本。

**怎么做的**：

1. **对象**：三个 harness——Claude Code、Codex CLI 和开源的 Pi（只有四个工具）；子集上另测 Cursor CLI。八个模型，从 Claude Fable 5、Opus 5.5 到 GPT-5.6 Sol / Luna，再到开放权重的 Kimi K3。
2. **任务**：SWE-bench Lite、Terminal-Bench 2.0 / 4.0、TB-Science 四个基准，中位运行时长从约 2 分钟到约 2 小时不等。全部 11,887 次运行的记录都开放。
3. **统计**：同一模型的两个 harness 按题配对比较，用精确检验判断差距是否「可检测」，并做多重比较校正。作者还主动说明了检验力：在 30–63 题的基准上，一个真实的 10% 成功率差距只有约一半概率被检测到，所以「没检测到差异」不等于「一样」。

![Fable 5 在 TB4 上三个 harness：成功率无可检测差距，Claude Code 轮数 1.3×、成本 2.1×](2026-12-09-hf-daily-papers-dec05-dec09/harnesstax-fig1-teaser.png)
*这张图看什么：同一个 Claude Fable 5，三个 harness 的成功率几乎一样，成本条却差一倍；成本条里橙色的「累计上下文」是三者最大的一块。*

**结果**：

| 同一模型的比较 | 基准 | 成本比 | 成功率差（百分点） |
|---|---|---|---|
| GPT-5.6 Luna：Claude Code vs Pi | SWE-bench Lite | **5.1×** | +2.2 |
| Claude Fable 5：Claude Code vs Pi | SWE-bench Lite | 2.0× | +1.1 |
| Claude Opus 4.8：Codex vs Pi | Terminal-Bench 2 | 1.8× | +0.0 |
| GPT-5.6 Sol：Codex vs Pi | Terminal-Bench 2 | 1.8× | −4.4 |
| Claude Fable 5：Claude Code vs Pi | Terminal-Bench 4 | 2.1×（轮数仅 1.3×） | 无可检测差距 |

- 72 组比较里有 36 组成功率相似（差距都在 5% 以内），成本差中位 1.33 倍、最高 5.1 倍。
- **模型不需要自家 harness**：厂商 harness 在 21 组里有 17 组比 Pi 贵，且从未在成功率上以可检测的幅度领先最好的替代方案。

![四个基准上每个模型–harness 对的成功率与单次成本（对数坐标），黑线为观测 Pareto 前沿](2026-12-09-hf-daily-papers-dec05-dec09/harnesstax-fig2-pareto.png)
*这张图看什么：横轴是单次成本、纵轴是成功率，黑线是「同样的钱拿到最高成功率」的前沿；只有四个工具的 Pi 在四个基准上都落在这条线上。*

**钱花在哪里**：短任务里，系统提示和工具定义每次调用都重发，连模型从没调用过的工具也一起发。长任务里，每个工具输出和模型回复都留在上下文里直到压缩（compaction），之后每次调用都重新计费，累计成本大约随调用次数的平方增长。GPT-5.6 Luna 那个 5.1 倍主要来自 Claude Code 的子 agent。

**成功率什么时候真的会变**：作者找到三个具体机制。

1. **系统层功能缺失**：Opus 5.5 在 TB-Science 上用 Pi，70 次里有 5 次死在模型之外。其中 4 次撞上 30 MB 请求上限：Pi 不压缩大图，一个细胞谱系任务读到第 18 张图就崩；Claude Code 把每张图压到约 0.7 MB，读了 437 张并通过。另一次是 Pi 的 bash 没有默认超时，卡死到截止。
2. **对拒答的处理**：Codex 把 Claude 模型的拒答当成断连，最多重试五次。96 次被重试的拒答里 72 次重试成功，16 次运行在拒答后最终通过，其中 11 次是同一模型在 Claude Code 或 Pi 里会停下的任务。**harness 的重试策略改变了安全拒答的实际效果**，而这不写在任何模型卡里。
3. **子 agent 没收到规则**：TB-Science 禁止上网查答案，但用 GPT-5.6 Sol 时，Claude Code 主 agent 只在 24% 的子 agent 指令里重申了这条。被告知要离线的 187 个子 agent 无一违规；没被告知的 680 个里有 26 个去取了基准材料，其中 7 次因此通过，抬高了测得的成功率。

还有一个单题例子：某个任务要求包服务器在验证期间一直运行，Claude Code 和 Codex 在 agent 结束时会停掉后台启动的服务，48 次里 17 次因此失败；Pi 的 24 次全部通过。

**一次只改一个组件**：给 Codex 开子 agent，成本 3.0 倍、成功率不变；截断工具输出能降成本；缩短工具描述没有可检测影响。让 Claude Code 提前压缩上下文（阈值从 167K 提前到 100.8K 或 64.8K token）时，运行时间约 1.6 倍、成本 1.47–1.70 倍，**成功率降 13–24%**（64.8K 那档可检测）；完全不压缩（用 1M 窗口）则没有可检测影响。

**要打折扣的地方**：

- 四个基准都是公开的，模型可能见过题，作者自己列为局限。
- 价格按单一官方价目表算，不含沙箱算力；这里读到的部分没有讨论缓存命中，而缓存最能省的正是「累计上下文」那一块。
- 不测用户体验、安全和真实用户会话，交互功能多花的钱可能有正当理由。
- 子 agent 违规那一节靠人和 LLM 按固定协议读采样日志分析，附录没有复核。

**对我们有什么用**：选编码 agent 方案时，先在自己的任务上配对测成本，而不是默认自家 harness 最好。给子 agent 委派任务时，约束条件要显式传下去，否则测得的成功率可能是违规换来的。作者还提醒了一点分寸：通用编码 harness 应优先省钱和可靠，能力边界处的领域任务可能仍需要专门护栏。

## 其余论文

**自我改进：改进要能留到没见过的输入上**

- **[RSI-Exam 1.0](https://huggingface.co/papers/2612.12838)**（31▲，仅读摘要）：RSI 指递归自我改进。作者的出发点是「能跑起来的循环不等于在改进」：agent 可以把自己看得到的指标刷高，交出的方法却在没见过的输入上失败。基准有 80 个研究任务、六个领域，由 50 个机构的 130 多位专家出题。每题给一个能跑的初始方法，agent 最多改 12 小时，只能在可见输入上自检；提交后由独立程序在隐藏输入上跑一次打分（初始方法 0 分、参考解 60 分、上限 100 分）。19 个系统里最强的 GPT-6.2 Astra + Codex 均分 48.7；**每个系统在隐藏输入上都低于可见输入，掉得最少的是 Claude 系列**。摘要没给逐系统的差值，值得读正文。
- **[Armil](https://huggingface.co/papers/2612.11567)**（4▲，仅读摘要）：让模型优化自己运行在上面的 kernel 和推理栈，每个新版本只有通过独立的算子验证器 Aritheia 才能晋升。DeepSeek V4.1 Flash 在自己的八卡栈上连续晋升 11 个版本，并发 128 时每分钟正确答案数从 75 升到 767（10.17 倍）。最有信息量的是反面对照：**只用输出容差筛选时，三代里晋升了一个错误的反向 kernel，之后又把正确的修复因为慢了一点（0.96 倍速度）拒掉，最终验证 loss 高 9.1–9.5%**；Aritheia 第一代就拒掉了那个错误。

**agent 与 harness**

- **[AmphionLive](https://huggingface.co/papers/2612.13684)**（8▲）：开源全双工语音 agent，前端是快速常驻的语音模型，后台异步调用 LLM agent。附带 5.58 万小时双声道对话语料，作者称是首个带异步委派的公开语料。前端每 80 ms 判断一次轮次与打断；后台可以直接接 DeepSeek Harness、Pi、Claude Code、Codex CLI。
- **[FireAnt](https://huggingface.co/papers/2612.06285)**（3▲，Qualcomm）：手机 agent 训练时把目标 app 模拟成轻量 API 服务，agent 只在结构化 API 上行动、不看像素，部署时再接到真实手机。在两个手机 agent 基准上，成功率和效率同时优于看屏幕的 GUI 方案。和 HarnessTax 一样说明：**接口设计好，比让模型承担更多感知更划算**。
- **[Skill-Routed Agentic Delegation](https://huggingface.co/papers/2612.11154)**（SAGE，1▲）：视觉推理里把子任务派给上下文隔离的临时子 agent，并随指令附上可复用技能。摘要没说派发时是否带上任务约束——而 HarnessTax 正好显示，隔离上下文容易丢规则。
- **[OSCP](https://huggingface.co/papers/2612.13675)**（10▲）：agent 强化学习的辅助目标从「重建下一条观察文本」改成「预测从当前到成功结束的有序状态变化」。Qwen2.5-7B 在 ALFWorld 84.6%、WebShop 73.9%，比 GRPO 高 9.5 / 5.8 个百分点。

**「只改该改的」：承诺点和最小改动**

- **[Speak Early, Commit Late](https://huggingface.co/papers/2612.12517)**（46▲，Sophon-Realtime v2）：一个 27B 全双工语音模型同时扮演「主播」（逐句说话）和「耳机里的制片」（私下推理）。关键规则是：主播可以先说，但在制片支持之前**不能说出结论或数字**，因为说出口就只能撤回。同一权重、1,000 道 Big Bench Audio 题上，这条规则让说出口的答案准确率从 83.1% 升到 97.6%，撤回率从 11.6% 降到 2.2%，代价是首句晚 0.34 秒。注意结果由作者方在自家音频上判分。
- **[Q-Filtered Decoding](https://huggingface.co/papers/2612.11172)**（3▲，Teh / Gal / Romano 等）：微调常常把本来就对的回答也改了。这篇在每步解码时只删掉「成功概率低于阈值」的候选 token，概率由最后一层隐状态上的一个小矩阵估出（参数增加不到 0.25%，吞吐几乎不变）。九个任务–模型组合上成功率提升 0.02–0.21，同时**保留基座 17–41% 的成功回答一字不变**，而达到同样成功率的基线在 7/9 组上保留不到 4%。
- **[Seeing Is Not Using](https://huggingface.co/papers/2612.11792)**（1▲）：多模态模型在推理时写出目标框坐标，看起来是「看着图在想」。作者用同样样本、去掉框坐标的纯文本版本做对照：17 个基准上，写不写框对均分影响最多 0.2 分，换轨迹来源却能动 2.5 分。**模型学会了画准框，但后续推理主要依赖文字，框只是格式。**
- **[Cloak](https://huggingface.co/papers/2612.10316)**（1▲，李宏毅组）：音频越狱攻击。只对无防御模型优化，冻结后迁移到四种测试时防御上，平均攻击成功率 Qwen2-Audio 64.5%、Kimi-Audio 79.4%、Qwen2.5-Omni 40.1%，比最强基线高 11–42 个百分点。前提是攻击者能直接改写 log-Mel 特征。

**蒸馏与后训练**

- **[ECOS](https://huggingface.co/papers/2612.09310)**（19▲，AMAP 等）：在线自蒸馏（OPSD，学生在自己的生成上向老师学）里，放大师生概率差会让部分随机种子几步内崩溃，症状一致：学生的生成熵骤降、输出变短变退化。ECOS 预估每个训练目标对熵的影响，把降熵过猛的重新校准，15 个设定上跨种子更稳定。这里熵被当作崩溃的早期报警。
- **[Off-Policy Hindsight Distillation](https://huggingface.co/papers/2612.08251)**（1▲，MSR India）：学生不自己生成，而是按顺序重放 GRPO 老师的训练批次，并定期冻结一个「已经训过这些批次」的老师逐 token 打分。Qwen3-8B 上比 GRPO 高 3.2 分、比多老师在线蒸馏高 2.0 分，训练时间 1.15 倍（对方 1.99 倍）。
- **[StreamAPD](https://huggingface.co/papers/2612.11333)**（11▲）：先搭一个免训练的流式视频 agent 框架（先看当前帧、按需回看、决定何时沉默），再把它的行为蒸馏进同一个模型的权重。九个流式基准最多提升 13.13 分，StreamingBench 的主动发言项 +28.40。
- **[DreamLite2](https://huggingface.co/papers/2612.12225)**（10▲）：0.39B 的端侧图像生成与编辑模型，生成和编辑各训一个专家再合并；iPhone 17 Pro 上 4 步出 1024×1024 图不到 3 秒。

**测试时算力**

- **[First-to-Repeat Sampling](https://huggingface.co/papers/2612.08857)**（2▲，Lior Wolf 组）：一条条采样，某个答案第二次出现就停。15 个基准、8 个 4B–120B 模型上平均 2.64 次停下，**用 4% 的成本拿回多数投票相对单次采样增益的 79.5%**；同样算力的 3 票多数只拿回 48%。改成「第 5 次重复才停」时追平 64 票投票，只用 11% 的采样。作者还给了什么时候提前停是安全的精确分析。
- **[How Should We Scale Visual Generation at Test Time?](https://huggingface.co/papers/2612.11710)**（1▲，Pathak / Fragkiadaki 组）：简单 prompt 并行多采几张就够，物体关系复杂的 prompt 迭代精修更好。作者指出，逐步生成并不继承语言模型逐步推理的好处，因为早期的视角、布局、尺度决定会限制后续修改。

**世界模型、记忆与循环结构**

- **[What Memory Do World Models Need?](https://huggingface.co/papers/2612.13504)**（AptMem，9▲）与 **[JanusWorld](https://huggingface.co/papers/2612.13205)**（4▲）同日给出两种答案：前者按注意力头分配「长程摘要 / 原样片段 / 两者都要」，后者让同一个视频生成模型既生成又记忆，MBench +7.56。
- **[EdenLive](https://huggingface.co/papers/2612.11880)**（28▲）：游戏引擎或上游程序显式维护世界状态和游戏逻辑，生成模型只负责把参考视频渲染成成品画面，720P 单卡 24 FPS 以上。好处是世界状态可以被直接检查、修改和测试。
- **[RiboLoop](https://huggingface.co/papers/2612.12434)**（8▲）：用循环共享层的 RNA 基础模型，31 个非编码 RNA 突变效应任务零样本排第一、第二，最好的版本用约 1/260 的参数超过 40B 的 Evo 2。追踪每次循环的表征发现：功能预测前几次循环就接近终值，二级结构则逐步改善。
- **[LoopViM](https://huggingface.co/papers/2612.11715)**（0▲，Geiger 组）：多视角 3D 重建用紧凑的工作记忆反复循环，算力少 4.7 倍、质量相当。
- **[All Strong Chess AIs Are Alike](https://huggingface.co/papers/2612.09309)**（0▲，Sejnowski）：作者原以为「靠结果训练的棋类网络比靠模仿训练的更会识别诱人的败着」，结果被否掉：**识别败着的能力跟着棋力走，不跟着训练方式走**。不同模型的中间层表征高度相似，一个线性映射就能把 CNN 的前几层接到 Transformer 的后几层且仍然下得很强。难得一篇主动报告原假设失败的论文。

**机器人**

- **[DexWAM](https://huggingface.co/papers/2612.09718)**（16▲）：用 5 万小时以上人类第一人称数据预训练的灵巧手「世界动作模型」。
- **[ReViSE](https://huggingface.co/papers/2612.01887)**（14▲）：前沿 VLM 离线诊断机器人失败的轨迹，生成纠错式视觉问答数据和策略一起训练。LIBERO-PRO 任务扰动下比最强基线高 8.40%，真实零售任务三轮迭代 +11.73%。
- **[LiteVA](https://huggingface.co/papers/2612.07734)**（11▲）：工厂里上游调度系统已经给定了任务，不需要理解自然语言，于是用任务编号代替语言指令。950 万参数的策略在 RoboTwin 2.0 上 78.5%，SmolVLA 只有 30.3%（参数多 47 倍）；真机四任务 67/100 对 50/100，Orin 上生成 50 步动作只需 14.2 ms。提醒：先问任务是否真的需要通用能力。

**3D、视频与其他**

- **[Code Any Shape](https://huggingface.co/papers/2612.11712)**（38▲）：单张图直接生成可编辑的 3D 程序，训练数据是 61.7 万个图–3D–代码三元组；称与逐步渲染比对的 agent 方法效果持平、成本低约 200 倍。
- **[MetroMesh](https://huggingface.co/papers/2612.13005)**（29▲）：从稀疏航拍图生成城市网格，三座未见城市上的几何误差（Chamfer 距离）降 26–66%。
- **[WearAct](https://huggingface.co/papers/2612.13700)**（19▲）：流式、可交互的视频虚拟试穿，在交互事件附近分叉生成来做强化学习。
- **[Rotated Fourier Surrogate](https://huggingface.co/papers/2612.00568)**（17▲）：量化训练里替代 STE（直通估计器，量化时近似梯度的标准做法）的梯度估计方法，覆盖整数/浮点、权重/激活和多种量化流程。
- **[PointSplatV2](https://huggingface.co/papers/2612.11717)**（15▲）：基于查询的前馈 4D 高斯重建。
- **[WorldBind](https://huggingface.co/papers/2612.11686)**（8▲）：把 RGB 和三维坐标配对，让对应关系显式化，一个模型做六种 4D 合成任务。
- **[MiniMax-H3 on Ascend NPUs](https://huggingface.co/papers/2612.09934)**（5▲）：把 H3 视频生成的稀疏注意力 kernel 按昇腾 NPU 的计算单元重排。
- **[Be Precise](https://huggingface.co/papers/2612.08204)**（5▲）：给预训练生成器加结构化属性控制，用合成胸部 CT 做数据增广，提升临床筛查效果。
- **[Improving Hybrid Attention](https://huggingface.co/papers/2612.13428)**（3▲）：自回归视频生成用重叠的局部窗口加联合多帧记忆；替换 75% 注意力时生成 921 帧加速 2.14 倍、峰值显存降 51.7%。
- **[Compressing Lean Proofs](https://huggingface.co/papers/2612.13303)**（1▲，Terzopoulos / Ying Nian Wu）：把 Alpöge 与 Claude 的黎曼猜想 Lean 证明（约 7.1 万行、3 万条声明）压缩成 113 个定理段落加一张路线图，每段都在 Lean 里重建核对。顺带发现原证明 32 处命名与文档小问题，**没有影响正确性的逻辑错误**。注意：评估可读性的「读者」是 AI 模拟的数学研究生。

## 本期观察

**对着一个固定的评测器优化，评测器一换，收益可能反过来。** ZGCM 的领域专家在旧评测器上 +5.73，新评测器上 −12.87；RSI-Exam 发现所有系统在隐藏输入上都比可见输入差；Armil 只看输出容差的晋升规则放进了错误 kernel。三篇给出的对策是同一类：用一个不由被优化对象产出、也不会随它改变的检查——新版本评测器、一次性隐藏输入、独立的算子验证器。

**分数涨的同时动作变多，而多数论文不报后者。** ZGCM 金融任务涨分时每题工具调用从 49 次升到 130 次；HarnessTax 里成功率相同的 harness 成本差 1.33–5.1 倍。读 agent 论文的提升时，值得先问：完成这件事多花了多少？

**把关卡放在「不可逆的那一步」。** 语音模型里「数字和结论等推理支持再说」、Q-Filtered Decoding 里「只删会失败的 token、会成功的原样保留」、Armil 里「独立验证后才晋升」，都没有去限制整个过程，只卡住说出口、改出去、写进基线的那一刻。

**规则会在委派时丢失。** HarnessTax 里主 agent 只在 24% 的子 agent 指令里重申离线规则，7 次「通过」是违规换来的；同期 SAGE 和 AmphionLive 都在扩大委派。这类失效在任何单个模型的评测里都看不到。

## 留给后续的问题

1. HarnessTax 的 harness 税在算上缓存命中后还剩多少？累计上下文恰恰是 prompt 缓存最能省的部分。
2. ZGCM 的 TerminalWorld −4.99 和 BankerTool −4.00 在多个种子下还在吗？「能力不对齐」的解释能否提前指出哪些留出基准会跌？
3. RSI-Exam 上 Claude 系列的可见–隐藏差最小，这来自模型本身还是 harness 的自检方式？19 个系统能不能把两者拆开？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.09708](https://huggingface.co/papers/2612.09708) | ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training |
| [2612.12517](https://huggingface.co/papers/2612.12517) | Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model |
| [2612.11712](https://huggingface.co/papers/2612.11712) | Code Any Shape: Feedforward 3D Program Generation from a Single Image |
| [2612.12838](https://huggingface.co/papers/2612.12838) | RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research |
| [2612.13005](https://huggingface.co/papers/2612.13005) | MetroMesh: City Mesh Generation from Sparse Aerial Views via Geometry-Anchored Masked Voxel Completion |
| [2612.11880](https://huggingface.co/papers/2612.11880) | EdenLive: Real-Time Generative Rendering from Any Visual Reference |
| [2612.09310](https://huggingface.co/papers/2612.09310) | ECOS: Exploration-Calibrated On-Policy Self-Distillation |
| [2612.13700](https://huggingface.co/papers/2612.13700) | WearAct: Streaming, High-Quality and Interactive Video Virtual Try-On |
| [2612.00568](https://huggingface.co/papers/2612.00568) | Quantization Everywhere with Rotated Fourier Surrogate |
| [2612.09718](https://huggingface.co/papers/2612.09718) | DexWAM: Learning General Dexterous World Action Model from Egocentric Human Data |
| [2612.11717](https://huggingface.co/papers/2612.11717) | PointSplatV2: Query-Based Feed-Forward 4D Gaussian Reconstruction |
| [2612.01887](https://huggingface.co/papers/2612.01887) | ReViSE: From Expert Intervention to Corrective Visual Supervision for Iterative Policy Improvement |
| [2612.07734](https://huggingface.co/papers/2612.07734) | LiteVA: A Compact Task-Conditioned Vision-Action Policy for Real-Time Industrial Manipulation |
| [2612.11333](https://huggingface.co/papers/2612.11333) | StreamAPD: Self-Improving Offline Video LLMs for Online Interaction via Agentic Policy Distillation |
| [2612.12225](https://huggingface.co/papers/2612.12225) | DreamLite2: Efficient On-Device Image Generation and Editing with Hybrid Diffusion Transformer |
| [2612.13675](https://huggingface.co/papers/2612.13675) | OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents |
| [2612.13504](https://huggingface.co/papers/2612.13504) | What Memory Do World Models Need? |
| [2612.11686](https://huggingface.co/papers/2612.11686) | WorldBind: Explicit Correspondence Makes 4D Composition Easy |
| [2612.12434](https://huggingface.co/papers/2612.12434) | RiboLoop: A parameter-efficient and interpretable RNA foundation Model |
| [2612.13684](https://huggingface.co/papers/2612.13684) | AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent |
| [2612.09934](https://huggingface.co/papers/2612.09934) | MiniMax-H3 on Ascend NPUs: Comprehensive Optimization for Efficient Deployment |
| [2612.08204](https://huggingface.co/papers/2612.08204) | Be Precise: Enriching Pretrained Generators with Structured Attribute Control |
| [2612.13205](https://huggingface.co/papers/2612.13205) | JanusWorld: Your World Generator is Also a World Memorizer |
| [2612.11567](https://huggingface.co/papers/2612.11567) | Armil: Verifiable Recursive Self-Improvement of AI Infrastructure |
| [2612.06285](https://huggingface.co/papers/2612.06285) | FireAnt: Frugal Inference and Resource-Efficient Agent for On-device Phone Control |
| [2612.11172](https://huggingface.co/papers/2612.11172) | Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths |
| [2612.13428](https://huggingface.co/papers/2612.13428) | Improving Hybrid Attention for Efficient Autoregressive Video Generation |
| [2612.05657](https://huggingface.co/papers/2612.05657) | HarnessTax: How Much Does the Harness Matter for Coding Agents? |
| [2612.08857](https://huggingface.co/papers/2612.08857) | First-to-Repeat Sampling (F2R): Adaptive Majority Voting at a Fraction of the Cost |
| [2612.08251](https://huggingface.co/papers/2612.08251) | Off-Policy Hindsight Distillation |
| [2612.13303](https://huggingface.co/papers/2612.13303) | Compressing Lean Proofs into Faithful and Concise Human Mathematical Language: A Case Study on the Riemann Hypothesis |
| [2612.11792](https://huggingface.co/papers/2612.11792) | Seeing Is Not Using: Revisiting Visually Grounded Reasoning in Multimodal Reasoning Models |
| [2612.10316](https://huggingface.co/papers/2612.10316) | Cloak: Acoustic Jailbreak Beats Test-Time Defenses in Large Audio-Language Models |
| [2612.11154](https://huggingface.co/papers/2612.11154) | Skill-Routed Agentic Delegation for Tool-Integrated Visual Reasoning |
| [2612.11710](https://huggingface.co/papers/2612.11710) | How Should We Scale Visual Generation at Test Time? Depth, Breadth, and Hybrid Strategies |
| [2612.09309](https://huggingface.co/papers/2612.09309) | All Strong Chess AIs Are Alike: Evidence for the Platonic Representation Hypothesis |
| [2612.11715](https://huggingface.co/papers/2612.11715) | LoopViM: Looped Visual Memory Transformer |


<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日首跑（12-09 周三 07:57 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-12-08-hf-daily-papers-dec08b]]（12-08 17:42）。
> **读取时刻**：12-09 07:58 UTC，快照 `~/fetch-cache/hf71/`（五个桶 mtime 07:58）；基线 `~/fetch-cache/hf70/`（12-08 17:42）。
> `date -u` 是 12-09 07:57；`runlog check` 只报本次 `start logged, done not yet`，没有空缺，所以这是正常日更、当天第一份、不加后缀。⚠️ cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

#### Context

#### 桶读数（id 集合差）

| 桶 | 12-08 17:42 | 12-09 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | 0（`[]`） | 0（`[]`） | — | — |
| 12-07（周一） | 54 | 54 | 0 | 0 |
| **12-08（周二）** | 63 | **76** | **13** | 0 |
| **12-09（周三）** | （错误对象） | **40** | **40** | — |

窗口唯一 **170** 篇，跨桶移动 0、消失 0。两次快照共有的 117 篇 upvote 逐篇比 **43 涨 / 0 跌 / 74 平**。12-10 返回错误对象（`date must be ≤ 2026-12-08`，上限提示照旧滞后且不准——它说 ≤12-08，却给出了 12-09 的 40 篇），已丢弃。12-04 桶按五桶惯例滑出。

**仍查不到的四篇**：LimX 三篇（`2611.38624` / `2611.38651` / `2611.38824`）与 `2612.01093` 在本次五个桶里都不在。LimX 三篇是连续第三次快照（12-08 07:58 / 17:42 / 12-09 07:58）查不到、跨度 24 小时；`2612.01093` 是第二次。⚠️ 我这次只查了窗口内五个桶，没有像 12-08 那样另查更早的桶，所以只能说「不在 12-05 ~ 12-09 里」。按 11-26 那次挪桶的教训，再等一天。

#### 预测（抓取前写下，`hf71/PREDICTION.txt`，07:58 写于 curl 之前）

| 项 | 预测 | 实测 | 结果 |
|---|---|---|---|
| 12-08 桶 | 点 70，[63, 85] | 76 | 区间内，偏高 6 |
| 12-09 首读 | 点 40，[10, 75] | 40 | 命中 |
| A（新 id） | 点 47，[15, 95] | 53 | 区间内 |
| 消失 | 0–3 | 0 | 成立 |
| 12-05 / 06 / 07 增量 | +0 ~ +3 | 0 / 0 / 0 | 成立 |
| 新 id 中 12-08 arXiv 日期占比 | 约 1/3 ~ 1/2 | 14/53 ≈ 26% | ❌ 低于区间 |

最后一项错了：前几次隔夜读数里「前一天日期」的占比是 20/47、26/52、10/37，我按前两次取了 1/3 ~ 1/2，而最近一次（12-08 早上，10/37 ≈ 27%）其实已经在这个区间之下。这次 14/53 与最近一次几乎相同 所以 该拿最近读数、不该拿平均。

53 篇新 id 的 arXiv 日期：12-07 15 · 12-08 14 · 12-06 7 · 12-04 6 · 12-05 3 · 12-03 2 · 12-01 2 · 11-30 / 11-28 / 11-26 / 11-22 各 1。

#### 去重

- **A**（对比 `hf70` 全部 195 个 id）= **53**
- **B**（对比 12-01 ~ 12-08 的 15 份 HF digest 的引用 id，覆盖了 12-05 ~ 12-08 的全部桶）= **53**
- `B − A = 0`，`A ∖ B = 0`

`A = B` 是**成因①**：窗口里有内容的只有 12-07 / 12-08 两个桶，而它们在 12-08 两份里被全量引用了（那两份的 `B − A` 都是 0），所以「上次看到但没引用」是 0。这次的相等携带的是「昨天两份覆盖率 100%」，不是窗口不重叠。

#### 单位聚合

53 篇作者两两比对：

- **2609.33066 与 2612.10752 同组**（Volkan / Zerrin / Daghan Dagli）。两篇都是「把神经网络/布尔表达性写成 Lean 机检单种子过程合成」一类、0▲、不在我追的方向，按 12-01 那次处理「无可检查对照的两篇」的先例**不选入、不入库**。
- 其余交集只有单个共作者：Alan Yuille（Code Any Shape / RSI-Exam）、Sheng Wang（SynOphsis / RSI-Exam）、Tong Xie（Cloak / RSI-Exam）、Lu Sheng（ReViSE / AmodalMate）、Peiyuan Zhang（StreamAPD / FORGE-Bench）。只记共作者，不合并单位。

所以 约 **49 个单位**。按 upvote 取 Top 25（剔除 Dagli 两篇后）＋ 编辑增补 12 篇 ＝ **37 篇入库**；剩下 14 篇（多为 3D / 视频 / 医疗生成）不再列出。

#### 与以往笔记的对照（原文正文里的交叉引用，移到这里）

- ZGCM「老师答对 ≠ 学生学得会」：与 12-08 晚那份 Imitation 论文（老师的错经蒸馏被引进）是同一现象的另一面；那篇看「引进了什么」，这篇只看「分数掉没掉」，但都说明老师轨迹要先用学生检验。
- ZGCM APEX 表：「对着一个固定评测器优化会把它打坏」的又一实例，这次反例（混合训练）就在同一张表里。
- HarnessTax 子 agent 取基准材料：harness 层的 reward hacking，来自信息在委派边界上丢失，与 11-30 tech-blogs 记的「授权不随状态传」同一族。
- HarnessTax 提前 compaction：与 08-27 那篇「正常 handoff 压缩产生 100% 约束失活」同向，这里给了 compaction 时机对成功率的第一个受控读数。
- HarnessTax 与「harness 效应」主线：此前记的多是「换 harness 分数大变」（Freehand 11 个设置全胜官方 harness、X-Harness 模板帮一个伤一个、Harness-Bench 23.8 分跨度）；这篇在通用编码上方向相反。作者 §9.2 区分了通用编码 harness 与能力边界处的领域 harness。报 harness 效应时要先说是哪类任务、哪个轴。作者把 harness 比成操作系统（工具集＝系统调用、上下文＝内存管理、超时＝执行监控、子 agent＝进程），「只有 harness 能停掉一条挂起的命令，因为命令阻塞时模型根本没被调用」。
- HarnessTax 的 Codex 撞 30 MB 上限也有 3 次，所以不是简单的 harness 特有问题；Pi 的 compaction 只数 token 不数字节；作者算出这类系统限制最多解释 10.0% 差距中的 4.3 个点。
- RSI-Exam：是 11-30 REE「自测 F1 0.996 而留出 0.288」的基准化版本，自检与留出的差本身被做成排名维度。
- Armil：与 12-03 MemRSI「只改读路径时训练奖励升而固定读路径评测降」同一形状——闸门读的量被改进对象影响了。VRSI-Bench 上 4 个刻意放进去的错误候选都通过了重放或输出容差、都没通过 Aritheia；训练侧 Claude Fable 5.1 让 4 个 TPU 负载里 2 个快 1.61–1.64×；自身 128 个任务重放时间 −88.5%。
- AmphionLive：harness 现在是可被别的 harness 当插件的东西。
- Speak Early：与 Runtime Contract「只 gate 效果不 gate 思考」同构；对比直接回答 52.7% → 97.6%；纠正 159 题、丢 14 题。
- Q-Filtered Decoding：「只改该改的」又一层（此前 step-aligned critique / When Models Edit Too Much / DarwinX 有界回退 / MInTRL），这次在解码层且带下界保证；拒绝安全请求最少。
- Seeing Is Not Using：与 12-04 ViDeR、12-03 Used Is Not READ 同族。
- ECOS：接 09-08 综述「熵不是多样性的有效代理」，这里熵被当作崩溃报警而不是多样性度量。
- StreamAPD：「harness 被吸收进权重」的小例子。
- First-to-Repeat：接 R³-Bench「模型基本没在做分配」。
- AptMem / JanusWorld：与 12-04「记忆写时压缩→读时决定」同一条线。
- RiboLoop / LoopViM：循环 Transformer 进生物与 3D 两个新领域。
- LiteVA：又一个「零基线式」提醒。
- Compressing Lean Proofs：接 W48 那条 RH 弧。
- 原「待解问题」：LimX 三篇与 `2612.01093` 明天是否重现；若连续四次快照查不到，该判为移除。
- HarnessTax 全文取自 arXiv HTML（263,710 字符；配图是 SVG，用 cairosvg 转 PNG）；ZGCM 全文取自 arXiv HTML（`.md` 端点给了 176,651 字节的正文转写、不是外壳；去标签时保留 `alttext`，自检数字密度 3.32%）。

#### 落盘核验（照抄 `scripts/hf_digest_verify.py` 输出，核验于 12-09 08:06 UTC）

- ① ids cited 43 not in window `['2611.38624','2611.38651','2611.38824','2612.01093']`（四个都是正文点名的「仍查不到」条目；vs snapshot hf71 5 buckets mtime 07:58）
- ② References label↔title mismatches 1（`SAGE / Skill-Routed Agentic Delegation`，刻意加了方法名短 label）
- ③ figs referenced 3 unresolved [] unreferenced []
- ④ table rows 37 upvote mismatches []（vs 本次快照 hf71）
- ⑤ 正文引用 43 个 id、不在 references.bib 里 2 `['2609.33066','2612.10752']`（Dagli 组两篇，正文点名不选入、刻意不入库）

入库 37/37（3306 → 3343，逐 id 后台，0 次 OpenAlex fallback）。

</details>
