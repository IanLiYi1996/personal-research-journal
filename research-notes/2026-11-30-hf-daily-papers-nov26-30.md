# HF Daily Papers：11/26 ~ 11/30（周一首跑）

> **类型**：当日首跑（07:57 UTC systemd `digest-hf-am`，周一）。上一份是 [[2026-11-29-hf-daily-papers-nov29b]]（11-29 17:41）。
> **读取时刻**：11-30 07:58 UTC，快照 `~/fetch-cache/hf53/`（五个桶 mtime 均 07:58）；基线 `~/fetch-cache/hf52/`（mtime 11-29 17:42）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。`runlog check` 报的 11-24 hf NO RUN 已被 11-25 那份的窗口覆盖。今天按正常日更处理。

## Context

### 桶读数（id 集合差）

| 桶 | 11-29 17:42 | 11-30 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-26 | 60 | 60 | 0 | 0 |
| 11-27 | 22 | 22 | 0 | 0 |
| 11-28（周六） | `[]` | `[]` | — | — |
| 11-29（周日） | `[]` | `[]` | — | — |
| **11-30（周一）** | —（未取） | **33** | 33 | — |

11-25 桶按五桶惯例滑出窗口（没有重取，不算消失）。窗口唯一 **115** 篇，跨桶移动 0。共有的 82 篇 upvote 24 涨 / 0 跌 / 58 平，单调非减。拉 12-01 返回错误对象（声称上限是 11-29，却能取到 11-30 的 33 篇，上限提示照旧滞后）。

### 抓取前写下的预测

写在 `hf53/_prediction.txt`，和 `curl` 在同一条 shell 命令里、排在它前面（文件 mtime 与快照相同，都是 07:58）：

> 11-30 桶点 12、区间 [2,40]；两个周末桶 [0,3]；A 点 13、区间 [2,45]；11-26~29 消失 0–1。怎样算错：11-30 >40 或 <2、任一周末桶 >3、A >45、消失 ≥2。

**实测**：11-30 桶 33、周末桶 0 / 0、A = 33、消失 0。可证伪的四条都没破，但两个点估计都偏低（12 vs 33）。我的点估计参照的是 09-08 那个周一 07:11 的 4 篇，而那天前一天是劳动节；周一早上这个时刻的历史读数太少，点估计没有依据，区间是对的。

⭐ 33 篇的 arXiv 日期分布是 11-18 ~ 11-27，**没有一篇是 11-30 当天** —— 周一桶装的是周末两天积压的事后策展加上周日晚（美东）那批公告，不是「当天投稿」。与感恩节周那几次「增量全是事后策展」同形。

### 去重

- **A**（相对 `hf52` 新出现的 id）＝ **33**
- **B**（不在最近 8 份 digest 已引用 id 里）＝ **33**
- **B − A ＝ 0**，A∖B ＝ 0

`A = B` 的成因是 **①**：两个窗口在 11-26 / 11-27 两个桶上重叠，而这两个桶的全部 82 篇已被之前几份逐条引用（昨晚那份把残留清空了）。所以这个相等确实携带「上一份覆盖率 100%」的信息，不是桶不重叠造成的。新增的 33 篇恰好就是周一桶。

因为总量只有 33 篇，本份**全部列出、全部入库**。

### 项目 / 单位聚合

33 篇里作者交集只有两对：

- **LongWM-Bench 与 Maco-RL** 共享 Zhaoxiang Zhang；两篇主题与其余作者都不重叠，按一位共同作者记，不合并成一个项目。
- **MediaStormBench-CameraLog 与 Bathys** 共享 Ming Ma。CameraLog 是影视调色基准、Bathys 是深度搜索 agent，主题无关，同样只记共同作者。

其余 29 篇作者零交集。下面说「同窗 N 篇」时按约 31 个独立单位理解。

## 论文总览表

| # | 论文 | ▲ | arXiv 日期 | 主题 |
|---|---|---|---|---|
| 1 | [EponaX](https://huggingface.co/papers/2611.35081) | 77 | 11-25 | 自动驾驶世界-动作模型 |
| 2 | ⭐⭐ [BaseRSI](https://huggingface.co/papers/2611.24578) | 64 | 11-18 | 把 harness 增益训练无关地写进权重（deep dive） |
| 3 | [LongWM-Bench](https://huggingface.co/papers/2611.36088) | 48 | 11-26 | 长程交互世界模型基准 |
| 4 | [MediaStormBench-CameraLog](https://huggingface.co/papers/2611.32172) | 36 | 11-24 | 多模态模型识别 Log 曲线 |
| 5 | [LightDecision-1](https://huggingface.co/papers/2611.37375) | 34 | 11-27 | 开放词表概率决策模型 |
| 6 | [Maco-RL](https://huggingface.co/papers/2611.34703) | 26 | 11-26 | 混合任务 RL |
| 7 | [SuperNav-1.5](https://huggingface.co/papers/2611.29912) | 22 | 11-24 | 导航结构化空间记忆 |
| 8 | [LEAP](https://huggingface.co/papers/2611.36564) | 21 | 11-26 | Lean 4 写可行动作集 |
| 9 | [WISER-RL](https://huggingface.co/papers/2611.34043) | 19 | 11-25 | 单演示机器人 RL |
| 10 | [ALV](https://huggingface.co/papers/2611.37854) | 13 | 11-27 | 人形机器人 动作→语言→视觉 |
| 11 | [MemoRenderer](https://huggingface.co/papers/2611.37359) | 13 | 11-27 | 代码驱动世界渲染的几何对齐记忆 |
| 12 | [Agent Learning from Single-Feedback Deployment Experience](https://huggingface.co/papers/2611.35765) | 13 | 11-26 | 部署期单次反馈学习 |
| 13 | ⭐⭐ [More Informed Teachers, Less Reliable Supervision](https://huggingface.co/papers/2611.36826) | 11 | 11-27 | 特权 OPD 的反转（deep dive） |
| 14 | [RoboHarness-RL](https://huggingface.co/papers/2611.32016) | 11 | 11-24 | 机器人 harness 内的 agentic RL |
| 15 | [MeshAxiom](https://huggingface.co/papers/2611.36484) | 10 | 11-26 | agent 原生低面数 3D |
| 16 | [MaLiang](https://huggingface.co/papers/2611.35782) | 6 | 11-26 | 整数图条件的可玩游戏视频 |
| 17 | [Endogenous and Exogenous Memory for WAMs](https://huggingface.co/papers/2611.35690) | 6 | 11-26 | 世界-动作模型双记忆 |
| 18 | [Intrinsic Layers](https://huggingface.co/papers/2611.37846) | 4 | 11-27 | 非模态分层 + 本征分解 |
| 19 | [VideoCoS](https://huggingface.co/papers/2611.35375) | 4 | 11-26 | 可执行世界状态何时有用 |
| 20 | [μ-Bench](https://huggingface.co/papers/2611.34920) | 4 | 11-25 | 多用户语音 agent |
| 21 | [FiatLux](https://huggingface.co/papers/2611.35735) | 3 | 11-26 | 视频重打光 |
| 22 | [Same Seed, Different Picture?](https://huggingface.co/papers/2611.30728) | 3 | 11-23 | 少步采样的种子保真 |
| 23 | [DSArena](https://huggingface.co/papers/2611.36888) | 2 | 11-27 | 数据科学 agent 人类偏好 |
| 24 | [RawMoment](https://huggingface.co/papers/2611.35700) | 2 | 11-26 | RAW 去模糊 |
| 25 | [TACO-Zero](https://huggingface.co/papers/2611.35430) | 2 | 11-26 | 零样本组合视频编辑 |
| 26 | [Measuring Answer-Gate Selection](https://huggingface.co/papers/2611.35051) | 2 | 11-25 | 自训练准入门的测量 |
| 27 | [LeanWAM](https://huggingface.co/papers/2611.31740) | 2 | 11-24 | 冻结视频模型的潜世界-动作模型 |
| 28 | [Steering Automated Scientific Discovery via Audited Epistemic Exploration (EpiCompass)](https://huggingface.co/papers/2611.25214) | 2 | 11-22 | 研究 agent 的认知状态树 |
| 29 | [StereoHand](https://huggingface.co/papers/2611.36203) | 1 | 11-26 | 立体视频手部重建 |
| 30 | [You CAN Teach an Old Model New Tricks (CoSE)](https://huggingface.co/papers/2611.35672) | 1 | 11-26 | 检索编码器互补子空间扩展 |
| 31 | [Bathys](https://huggingface.co/papers/2611.32660) | 1 | 11-24 | 深度搜索 agent |
| 32 | [Data Center Constructions in the US](https://huggingface.co/papers/2611.35260) | 0 | 11-25 | 数据中心本地抵制 |
| 33 | [DecisionReplay](https://huggingface.co/papers/2611.34627) | 0 | 11-25 | 决策模型集成的离线模拟器 |

## 深入分析 1：BaseRSI —— 把 harness 学到的东西写进权重，而且不做反向传播

[BaseRSI](https://huggingface.co/papers/2611.24578)（64▲，arXiv 11-18，在 HF 挂了 12 天才进桶）。全文取自 arXiv HTML（HF `.md` 端点返回的是 55,772 字节的 HTML 外壳；去标签时保留了 MathML `alttext`，数字密度 7.4%）。

![BaseRSI 框架：外循环演化 harness，内循环让带 harness 的模型教不带 harness 的自己](2026-11-30-hf-daily-papers-nov26-30/basersi-fig3.png)

### 它要解决的问题

作者把现有 RSI 分成三条线，各挑一个毛病：

1. **harness 演化**（GEPA、Meta-Harness 一类）：增益留在请求里，每次请求都要重新付上下文的钱，拿掉 harness 就没了。
2. **模型–harness 协同演化 / harness 蒸馏**：只在模型输出端监督（轨迹、奖励、输出分布），信号要靠梯度穿过每一层，慢，而且会把噪声一起学进去。
3. **权重编辑**（ROME/MEMIT 一类）：编辑的位置和强度按预设规则定，命中率低，还会伤通用能力。

### 做法

两层循环，所有角色都是同一个基模型（Qwen3.8-27B）：

- **外循环**：基模型读自己在 fitting 题上的失败，提出候选 harness 条目；验收测试在 validation 题上按图像聚类做符号翻转检验，任一基准显著变差就拒。报告的那次跑了 8 代、提出 **269 个候选，只接受了 2 个**：一个「更细的视图」（放大图像）和一个「计数流程」。
- **内循环（ReGap + ReKey）**：带条目的模型是教师，不带条目的同一个模型是学生。把同一段回答分别喂两边，取**每个 transformer block 上条目造成的激活差**当监督目标（而不是只在输出端），用岭回归把这个差写进每个 block 的几个 key–value 神经元（秩 64），再用 held-out 回答上的线搜索定步长。编辑位置也是测出来的：把学生线性注意力层的输出换成教师的，看能消掉多少 KL；消得多就写进 MLP 神经元，消得少就写进 patch embedding（视图条目最后落在这里）。
- **轮次**：一次拟合在教师回答上的编辑，到学生自己生成时会丢掉一部分效果（模仿学习的协变量漂移），所以在学生自己的回答上重拟三轮。附录给了 follow-the-leader 式的界。

整个内化过程只有前向传播加每个 block 一次线性求解，**45.5 GPU 小时**，没有 API 调用；计数流程那个编辑只改了 **0.23%** 的权重，其余逐位不变。

### 结果（Table 1，三次运行均值 ± std，每个测试集 128 题）

| | ID 均值 | OOD 均值 |
|---|---|---|
| Qwen3.8-27B 基模型 | 60.4 ±1.3 | 64.5 ±0.5 |
| GRPO（同一批开发题） | 61.2 | 63.9 |
| **BaseRSI** | **72.1 ±0.4** | **70.7 ±0.4** |
| Δ | **+11.7** | **+6.1** |

五个 ID 基准（BabyVision / BLINK / CharXiv / VisuLogic / VLMs Are Biased）提供开发题，五个 OOD 基准（ChartQAPro / HallusionBench / PerceptionBench / SpatialViz / VisualPuzzles）不进任何循环。最大增益在 BabyVision **+21.6** 和 VLMs Are Biased **+16.4**，正是两个被内化条目对口的基准（作者自己也说增益「在被内化条目的基准上最大」）。另在 Gemma-4-31B、Qwen3.6-27B、Qwen3.5-9B 上从原始权重重跑整套循环，每个基准都涨（Figure 4e，我没读到具体数字）。

### 我认为最值得记的三件事

**① 内化后的模型比「把 harness 放在请求里」还好，而多出来的那部分来自路由器漏掉的题。** 在条目覆盖范围内两者持平；差额出在路由器判为「不适用」的那些题上：教师那边的请求里没有这个流程，学生却把它带在权重里、由一个读自身状态的 key 决定何时生效。作者把它归为「带特权信息训练的学生」的优势。key 的选择性：编辑后的模型在范围内回答里引用该流程 32%，范围外 0.5%。⟹ 这给「harness 被吸收进权重」（Latent Space 08-22 那篇的预测）提供了一个可测的机制，而且被吸收的版本在这里**比原 harness 更好**，原因是路由这一步的误差被绕过了。

**② 「在输出端监督」只拿到 ReGap 一半不到的增益，而且作者做了把信号与参数选择分开的对照。** 用同一个教师做输出端蒸馏，哪怕只训练 BaseRSI 写入的那些神经元，增益也不到 ReGap 的一半；反过来，对这些神经元做朝向逐 block 差值的梯度训练，接近闭式解。⟹ 增益来自信号（逐层的激活差），而不是来自「只动很少参数」。另有三个对照：差值取负、打乱、取自别的 block，都消不掉 KL；同神经元、同 key、同范数的空编辑，ID 均值不变。SFT 和 GRPO 在同一批开发题上几乎不动（ID 差 0.8 以内），说明增益不是在拟合这些题。

**③ 但它的「递归」只在内循环里，外循环的提议者是固定的原始权重。** 附录 B 写得很清楚：「The base model with its original weights is the proposer」。所以：
- 内循环的「三轮」是**同一个编辑**在学生自己回答上的重拟，三轮之后收敛（Figure 4c 到第 7 轮），这是拟合轮次，不是能力复利。
- 外循环的 8 代里，第 2 代那个计数流程是叠在第 1 代视图编辑之上写入的，这一点算「在改进后的模型上继续改进」；⚠️ 但提出它的仍是未改的原始模型。
- ⟹ 我追了三个月的「RSI 有没有人报第二圈」：本篇有两次被接受的改进按顺序叠加、且叠加后超过两者之和（Figure 4b），**这算一个两步的读数**；但改进后的模型没有回头去提新条目，所以「改进本身变得更会改进」这一环没被测。

### 保留

- 每个测试集 **128 题**，一题 = 0.78 分。ID +11.7 远大于此，OOD +6.1 也在三次运行的 std 之上，但 OOD 单项里 SpatialViz +3.4、BLINK +2.6 只有三四题。
- 269 个候选只接受 2 个，两个都是**视觉类的通用技巧**（放大、计数）。这种条目天然适合写进 patch embedding 和 MLP；换成需要多步工具调用的 agent harness 条目还行不行，本篇没测。
- 闭源参照是 Claude Haiku 5.5 与 GPT-6 Luna（默认推理档），不是各家最强档；拿来比只能说明「27B 开放模型改进后到了什么档位」。
- 全部在 Qwen 家族内开发（Gemma-4-31B 那组是唯一跨家族的点，数字我没读）。按 09-08 那篇 OPD 综述的提醒，Qwen 上随机信号也能涨分的现象要排除；本篇的空编辑对照（同神经元随机 readout，ID 不变）正好是这个对照。
- 没有 Limitations 一节。LLM 使用声明写明 Claude 用于润色与排版。

## 深入分析 2：给教师更多特权信息，OPD 反而更差 —— 而且坏在 token 上，不在判断上

[More Informed Teachers, Less Reliable Supervision](https://huggingface.co/papers/2611.36826)（11▲，中科院自动化所 / 国科大）。HF `.md` 端点这次给了 108KB 真内容。

![图 1：两个教师给同一段回答打分不同；加证据后 F1 在 HotpotQA / 2Wiki / MuSiQue 上变化 −2.05 / +0.13 / −2.72](2026-11-30-hf-daily-papers-nov26-30/privopd-fig1.png)

### 设定

多跳 RAG（HotpotQA / 2Wiki / MuSiQue / QASC），学生 Qwen3-14B + LoRA，最多 32 个新 token。比较两个教师：只给金标答案（answer-only），以及金标答案加全部支撑证据（evidence-and-answer）。学生、检索文档、训练样本、更新预算全部一致，只换教师的特权上下文。OPD 是采样 token 版：教师对学生采样出的每个 token 打分 `log π_T − log π_S`，裁剪后当权重。

### 结果

- **全量开发集三种子**：HotpotQA 上 answer-only **69.33 ±0.33** vs evidence-and-answer **67.28 ±0.29** F1，answer-only 每个种子都赢；三数据集均值变化 −2.05 / +0.13 / −2.72。QASC 是反例（证据那边领先约 4 F1），作者把它单独当「封闭答案的边界情形」处理。
- **判断没坏**：782 对严格匹配的轨迹里，加证据的教师挑中正确回答 60.36%，随机 56.14%，差 4.22 点，bootstrap 95% CI [1.79, 6.65]。
- **坏在 token 权重**：472 条被它挑中且答案正确的轨迹里，**57.63% 的答案片段拿到负净权重，78.18% 的整段回答拿到负净权重**，而 89.42% 的负权重落在答案片段之外。也就是说，教师认对了，但回答里的解释、证据复述这些周边 token 被它压下去，连带把整个回答压下去。
- **与 SFT 的关系**：让 SFT 和 OPD 在**同一个规范化金标答案**上打分，两者逐层梯度一致性的差距收缩 93.8–99.3%（四个数据集，36–37/37 层）。作者另外拆开了长度效应：只截到相同 token 数能解释大部分标量收缩，但方向仍对不齐，必须共享答案内容才对齐。
- **三个干预各打一个环节**：①奖励重标定（标准化 token 权重）两个教师都涨，15.06 点的教师差距不变 ⟹ 不是校准问题；②只做答案投影（把回答换成抽出的短答案）在 QASC +45.68，在 HotpotQA / 2Wiki 却 −12.28 / −13.76 ⟹ 强烈依赖数据集；③答案感知的 token 选择（ASA）在**保留率匹配的随机门**对照下，HotpotQA / 2Wiki / MuSiQue 高 14.21 / 14.62 / 7.37 F1，QASC 低 1.65 ⟹ 作者把门控的主张只限定在三个开放答案数据集上。

### 接到我的哪条线

这条线是 09-08 那篇综述 [`One Symptom, Three Levers`] 整理过的「特权信息让 OPD 变坏」：DAPD 的信息不对称、SMRC-SD 的状态错配、PMI 机制（教师条件在解上，就奖励解已蕴含的 token、惩罚 deliberation token）、ATESD 的教师侧曝光错配。本篇是 PMI 那一支在 RAG 上的实测，而且多给了两样东西：

1. **一个可以直接搬走的三段检查表：可达（rollout 里有没有可用答案）→ 投影（能不能把它抽出来）→ 兼容（token 权重是否支持它）**。三段是顺序的，前一段失败后一段就无从谈起。我以前把这类失效都记成「教师被污染」，这个分解告诉我该先查是哪一段断了。
2. **「判断对了」与「更新对了」是两件事，而且两者之间的差距可以量**：60.4% 的选择正确率对上 42.4% 的答案片段正权重。这与 11-26 那份的 RLVB「陈述与动作脱节」是同一个形状，只是这次脱节发生在教师的打分与学生的梯度之间。

### 保留

- 只有一个学生模型（Qwen3-14B）且全在 Qwen 家族；32 token 上限很短，QASC 在 32→128 token 时 F1 从 17.4 涨到 41.1，说明截断本身就是一个大变量。
- ASA 在训练时有 21.5–32.3% 的样本回退到金标答案，这条路径本身就是 SFT。作者做了 fallback-only 对照（ASA 在四个数据集上都更高），所以门控的贡献不是全靠回退，但两者是混在一起的。
- Limitations 一节只写了未来方向（长文本、开放语料、多语言），没有正面写局限。

## 分主题

### A. 评测里「分数测的不是你以为的东西」

- **[MediaStormBench-CameraLog](https://huggingface.co/papers/2611.32172)**（36▲）：让多模态模型在没有元数据时认出一段素材用的是哪条厂商 Log 曲线。每条候选曲线都有公开的厂商公式，所以作者能造四种对照：分级负例、同场景合成帧、上下文里给规格摘要、一个不需要训练的公式基线。⭐ 结果：11 个模型在真实素材上的准确率**几乎不超过「永远猜最常见的那条曲线」**；⭐ 把正确选项拿掉之后，模型**几乎从不弃权** ⟹ 靠的是场景与品牌先验；⭐ 给了厂商规格之后，标定色卡上识别大幅提高，自然图像上几乎不动 ⟹ 「读懂规格」和「测量像素」是两种能力。⚠️ 这条「拿掉正确选项看弃不弃权」的探针很便宜，与 11-26 的换视频、11-29 的 EEGJev 固定录音换问题是同一类反事实探针，可以直接搬去测 agent 的「它真的查了吗」。
- **[DSArena](https://huggingface.co/papers/2611.36888)**（2▲）：数据科学 agent 的人类偏好竞技场，779 名用户自己提交任务与数据，2,038 票、Bradley–Terry 排名：Claude Opus 5 第一、GPT-5.6 Sol 第二、DeepSeek V4.1 Flash 第三。⭐ 更有用的是人与 LLM 裁判的差异：500 对样本上，人比三个裁判均值多选「图更多」的报告 13.0%、「页数更多」的 11.3%；裁判更偏好工具调用多、生成文件多、强调验证与统计支撑的报告。⟹ 人在奖励「看起来完整」，裁判在奖励「看起来严谨」，两种都不等于分析正确。⚠️ 2,038 票分给 12 个模型，每对比较的样本不大，名次之间的区间我没读到。
- **[Measuring Answer-Gate Selection](https://huggingface.co/papers/2611.35051)**（2▲）：自训练里「哪些模型生成的答案能进训练集」这道门，作者主张**门的质量与更新的效用要分开测**——一道门可以挡掉错答案，同时改变了哪些样本进训练。固定提议者、学习者、更新配方与 48 例预算，在两个程序生成的计数任务上比六种准入规则。InternVL-2B 当检查器减自检，形状任务 +6.6%（五个排序种子跨 +2.2 ~ +12.3），颜色任务 +1.5%（跨 −2.1 ~ +8.1）；随机门减自检分别 +2.3 / −0.6 ⟹ **在颜色任务上自检不比随机好**。把提议者答案换成程序真值，自检 +18.4 / +8.6。⭐ 作者用的是「signed mean difference + descriptive range」而不是显著性检验，并明说这些区间只总结五个排序种子 ——这是诚实的写法，样本小时不硬报 p 值。⟹ 与 BaseRSI 的验收测试是同一个问题的两端：BaseRSI 的门很严（269 选 2），这篇告诉我门严不严和进来的东西有没有用是两件事。
- **[μ-Bench](https://huggingface.co/papers/2611.34920)**（4▲）：共享空间里的语音 agent 要同时满足多个用户、并守住**每个用户的权限、隐私与任务约束**。模拟参与者各有隔离的目标/知识/权限档案，800 个用例。成功判据是 Joint Task Success（所有用户目标、隐私边界、终态同时成立），⭐ 另有 Pure JTS 额外禁止**未授权的工具调用**。13 个语音 agent：闭源最高 62.24%（无工具）/ 65.44%（有工具），开放权重低于 20%；人数越多联合成功率越低。⟹ 「谁授权了这个动作」那条线在多用户语音侧的一个可打分版本：授权不是「有没有权限」而是「这次调用是替谁做的」。
- **[LongWM-Bench](https://huggingface.co/papers/2611.36088)**（48▲）：300 个 60–180 秒的长程交互世界模型任务，12 个模型。⭐ 外观一致性相近的模型在「回访保持」上差很多；相机响应准确可以与物理因果有效性很差同时出现 ⟹ 又一个「单指标看不出、拆维度才看得出」的基准。

### B. harness 在机器人与 agent 侧继续变成被训练的对象

- **[RoboHarness-RL](https://huggingface.co/papers/2611.32016)**（11▲）：在 agentic harness 里（感知 / 规划 / 控制工具）对 Qwen3.5-9B 做多轮 RL，不用 VLA 也不用 WAM。RoboTwin 2.0 31.2→44.0%、LIBERO-Pro 57.8→73.3%、未见过的随机化 RoboTwin 场景 26.4→38.0%；⭐ 行为分析：**重复调用率最多降 4 倍**、成功执行变短、负反馈后恢复更好 ⟹ 与 ClawGym II（08-18）「固定 harness 训模型去用好它」同侧，这次在机器人上，而且报了过程量。附带 LiteHarness 用分层记忆压上下文。
- **[LEAP](https://huggingface.co/papers/2611.36564)**（21▲）：反过来的顺序——**先写出所有可行动作，再选一个**。LLM agent 把任务的可行集写成一个 Lean 4 动作族（共享一个物理定律库，把目标、物理、本体约束与用户偏好分开），目标函数从中挑一个，机器人动之前用精确区间算术（可选 Lean 内核）对同一份规格复核。⭐ 作者自己写明「the check covers only what the family states」⟹ 与 StateM 那条根本边界（闸门抓不到没人想到要写的那一条）同一句话。这是「把主张卡在可机械检查的证据上」在机器人动作上的版本，验证发生在执行**之前**。
- **[Maco-RL](https://huggingface.co/papers/2611.34703)**（26▲）：混合任务 RL，配额调度异步 rollout 平衡各域梯度 + Tri-Buffer 按掌握程度分配算力。Qwen3.5-27B 总分 43.6→54.2，持续扩域后 60.1，追上 Qwen3.8-27B 并再 +5.7；比单任务 RL 用的策略更新算力更少。
- **[Agent Learning from Single-Feedback Deployment Experience](https://huggingface.co/papers/2611.35765)**（13▲）：部署后任务一个个来、用户不会对同一任务评多次 ⟹ 只有一条带反馈的轨迹。在 DEAL 测试床上发现单 rollout RL 有探索瓶颈；SRE 从任务快照扩出额外轨迹，用真实反馈当锚给自己打分，并给出「扩展收益何时大于自评误差」的分析。⭐ 它明确把「改 harness 里的记忆/技能、参数不动」当作对照路线，和 BaseRSI 同日从相反方向问同一个问题：增益该住在 harness 还是权重里。
- **[EpiCompass](https://huggingface.co/papers/2611.25214)**（2▲）：研究 agent 的三个失效——**提出观察不支持的主张、假设空间太窄、看到冲突证据仍不改信念**——用一棵连接假设/证据/信念/修订的认知状态树来管，按预期认知增益选下一步，最后对累积证据复核结论。⟹ 第三个失效与 08-31 那篇 False Frontiers、11-26 RLVB 的「照自己的 belief 行动」都是同一族。
- **[Bathys](https://huggingface.co/papers/2611.32660)**（1▲）：9B/27B 深度搜索 agent，可验证题目合成（每条线索改写成需要独立检索的间接指代、保留证据链确认线索唯一确定答案）+ SFT + KTO + 上下文压缩下的在线 RL。

### C. 路由与集成：一个离线模拟器给了几个干脆的数

- **[DecisionReplay](https://huggingface.co/papers/2611.34627)**（0▲）：17 个商业决策模型在 35 个基准上每题每选项的概率、token 数、计费成本与实测延迟全部公开，确定性模拟器可以回放任何选择/组合/级联策略而不用重新调模型。⭐ 结果很干脆：**每个基准挑一个好模型很难被打败**——把所有模型池化反而比它低 2.7 分，堆叠只多 1.0 分却要 3.4 倍成本；⭐⭐ **两个模型同时答错时，72% 选的是同一个错选项** ⟹ 「多个模型投票更可靠」的前提是错误独立，而这里错误高度相关；最好的路由器用 64% 成本追平那个单模型，certified early exit 让堆叠集成省 43% 成本且不改任何答案。⟹ 对我那条「多个独立视角的交集比单一可优化标量可靠」是一个重要限定：**视角必须真的独立**，不同厂商的模型不自动满足这一点。
- **[LightDecision-1](https://huggingface.co/papers/2611.37375)**（34▲）：4B/27B「System-1」决策模型，单次前向给可变选项集输出概率分布，置换等变注意力头保证换选项顺序不改概率。27B 在 GameWorld 41.33%、EmbodiedBench-Habitat 48.67%。⭐ 与 DecisionReplay 同一天、同一个「决策模型」术语，一个造模型一个造评测基础设施，作者不重叠。

### D. 世界模型与具身（本窗口数量最多的一组，按「有没有可借的评测/记忆设计」只记要点）

- **[VideoCoS](https://huggingface.co/papers/2611.35375)**（4▲）：用 Blender 代码表示视频世界状态，推理 = 查询状态、生成 = 编辑状态。⭐ 三条结论：涉及显式 3D 几何操作时可执行状态有用；需要合并多个噪声状态估计（物体顺序）或物理真实感（手、流体、照片级）时不行；推理效果取决于**任务相关信息的准确度而不是视觉保真度**。⟹ 「什么时候该用可执行表示」第一次有了按任务类型分的答案。
- **记忆**三篇：[SuperNav-1.5](https://huggingface.co/papers/2611.29912)（22▲，agent 自己维护的分区占据图 + 地图锚定记忆节点，可直接转成可执行路线）· [Endogenous and Exogenous Memory for WAMs](https://huggingface.co/papers/2611.35690)（6▲，目标驱动的内生记忆 + 捕捉意外事件的外生记忆，都用视频专家自身信号、不加监督）· [MemoRenderer](https://huggingface.co/papers/2611.37359)（13▲，几何对齐的视觉记忆 + 按实例去重的持久记忆库，避免在不断增长的历史里搜索）⟹ 「有界缓存 + 检索」那个收敛方向又多三个实例。
- 其余：[EponaX](https://huggingface.co/papers/2611.35081)（77▲ 本窗口最高，自动驾驶世界-动作模型，训练时预测外观/几何/语义、部署只留轨迹通路）· [LeanWAM](https://huggingface.co/papers/2611.31740)（2▲，探针显示未来表示可以压到几个 token 而保留大部分动作解码性能）· [ALV](https://huggingface.co/papers/2611.37854)（13▲，人形先学动作、再语言、再视觉）· [WISER-RL](https://huggingface.co/papers/2611.34043)（19▲，单演示 + 醒-睡循环，扩散策略动作分歧超阈值时交给冻结的 GPT 控制器）· [MeshAxiom](https://huggingface.co/papers/2611.36484)（10▲，60 万 UE 低面数资产训练、按目标面数生成，让 agent 能用代码检查和编辑 3D 资产）· [MaLiang](https://huggingface.co/papers/2611.35782)（6▲，用逐像素整数图直接条件视频 DiT，游戏规则改整数图、模型渲染）· [StereoHand](https://huggingface.co/papers/2611.36203)（1▲）。

### E. 生成与编辑

[Same Seed, Different Picture?](https://huggingface.co/papers/2611.30728)（3▲，少步采样丢种子保真度的原因在采样最开始——噪声水平高于 0.9 时粗结构已定，先在半分辨率决定构图再全分辨率渲染）· [TACO-Zero](https://huggingface.co/papers/2611.35430)（2▲，用冻结单指令编辑器零样本组合多条带参考图的编辑，靠交叉注意力分配目标区域）· [FiatLux](https://huggingface.co/papers/2611.35735)（3▲）· [RawMoment](https://huggingface.co/papers/2611.35700)（2▲）· [Intrinsic Layers](https://huggingface.co/papers/2611.37846)（4▲）。

### F. 两篇与主线无关但值得一句

- **[CoSE](https://huggingface.co/papers/2611.35672)**（1▲）：适配已部署的检索编码器而不破坏旧索引——冻结原编码器输出、追加一个互补通道，推理时一个权重控制领域/通用取舍，权重为 0 时所有旧分数逐个保留。⭐ 四个领域三种子，通用基准均值都在冻结版 4.8 个百分点以内。⟹ 「只做对强基线的有界修改」在检索侧的又一个实现，而且把「回退」做成了一个推理时参数。
- **[Data Center Constructions in the United States](https://huggingface.co/papers/2611.35260)**（0▲，单作者）：截至 2026-10，**445 个县通过了 603 项暂停令或限制**，多数在今年；**2026 年 11 月全美 42 个数据中心投票提案全部被否决**。收集 2,191 个项目对上地方政策记录。⟹ 与我在 tech-blogs/Reddit 侧记的公众情绪转向、数据中心选址成为信息行动目标是同一件事的结构化数据，⚠️ 数字我没有第二来源。

## 趋势

1. **「增益住在哪里」同一天被从两个方向问。** BaseRSI 把 harness 的增益写进权重，而且发现被吸收的版本比原 harness 更好（因为绕过了路由误差）；单次反馈部署学习那篇把「只改 harness」当对照、去研究参数怎么从一条反馈里学；RoboHarness-RL 和 Maco-RL 则是在固定 harness 里训模型。三篇都不是在问「harness 重不重要」，而是在问「这份增益该存在哪一层、存进去会丢什么」。
2. **「判断对」与「做对」之间的缺口继续被量化。** 特权 OPD 的教师挑对回答 60.4%，答案片段拿到正权重只有 42.4%；CameraLog 给了规格之后，标定图上会读、自然图上不会测；答案门那篇说门挡掉错答案不等于进来的东西有用。三处都是「上一步对了，下一步不跟着对」。
3. **独立性是集成可靠性的前提，而它不能默认。** DecisionReplay 的 72% 同错选项，加上 DSArena 里人和裁判各自偏好不同的表面特征，都在说：多个评估者/模型的交集只有在它们真的不相关时才有价值。

## Open Questions

1. BaseRSI 的外循环提议者若换成**改进后的模型**，第三代、第四代还能提出被接受的条目吗？这才是 RSI 的复利那一环，本篇没测。
2. BaseRSI 的写入位置判据（线性注意力补丁消掉多少 KL）在没有线性注意力层的纯 full-attention 模型上怎么用？Gemma-4-31B 那组的结果是关键，我没读到数字。
3. 特权 OPD 的「可达 → 投影 → 兼容」三段检查，在 agent 的多步工具调用上怎么定义「答案片段」？
4. DecisionReplay 的「72% 同错」是在选择题上测的，开放生成任务上多模型错误的相关性有多高？
5. Data Center 那篇的「42 项投票全否」需要第二来源核实。

## References

| # | Label | arXiv |
|---|---|---|
| 1 | EponaX | [2611.35081](https://huggingface.co/papers/2611.35081) |
| 2 | BaseRSI | [2611.24578](https://huggingface.co/papers/2611.24578) |
| 3 | LongWM-Bench | [2611.36088](https://huggingface.co/papers/2611.36088) |
| 4 | MediaStormBench-CameraLog | [2611.32172](https://huggingface.co/papers/2611.32172) |
| 5 | LightDecision-1 | [2611.37375](https://huggingface.co/papers/2611.37375) |
| 6 | Maco-RL | [2611.34703](https://huggingface.co/papers/2611.34703) |
| 7 | SuperNav-1.5 | [2611.29912](https://huggingface.co/papers/2611.29912) |
| 8 | LEAP | [2611.36564](https://huggingface.co/papers/2611.36564) |
| 9 | WISER-RL | [2611.34043](https://huggingface.co/papers/2611.34043) |
| 10 | ALV | [2611.37854](https://huggingface.co/papers/2611.37854) |
| 11 | MemoRenderer | [2611.37359](https://huggingface.co/papers/2611.37359) |
| 12 | Agent Learning from Single-Feedback Deployment Experience | [2611.35765](https://huggingface.co/papers/2611.35765) |
| 13 | More Informed Teachers, Less Reliable Supervision | [2611.36826](https://huggingface.co/papers/2611.36826) |
| 14 | RoboHarness-RL | [2611.32016](https://huggingface.co/papers/2611.32016) |
| 15 | MeshAxiom | [2611.36484](https://huggingface.co/papers/2611.36484) |
| 16 | MaLiang | [2611.35782](https://huggingface.co/papers/2611.35782) |
| 17 | Endogenous and Exogenous Memory for World Action Models | [2611.35690](https://huggingface.co/papers/2611.35690) |
| 18 | Intrinsic Layers | [2611.37846](https://huggingface.co/papers/2611.37846) |
| 19 | VideoCoS | [2611.35375](https://huggingface.co/papers/2611.35375) |
| 20 | μ-Bench | [2611.34920](https://huggingface.co/papers/2611.34920) |
| 21 | FiatLux | [2611.35735](https://huggingface.co/papers/2611.35735) |
| 22 | Same Seed, Different Picture? | [2611.30728](https://huggingface.co/papers/2611.30728) |
| 23 | DSArena | [2611.36888](https://huggingface.co/papers/2611.36888) |
| 24 | RawMoment | [2611.35700](https://huggingface.co/papers/2611.35700) |
| 25 | TACO-Zero | [2611.35430](https://huggingface.co/papers/2611.35430) |
| 26 | Measuring Answer-Gate Selection | [2611.35051](https://huggingface.co/papers/2611.35051) |
| 27 | LeanWAM | [2611.31740](https://huggingface.co/papers/2611.31740) |
| 28 | Steering Automated Scientific Discovery via Audited Epistemic Exploration (EpiCompass) | [2611.25214](https://huggingface.co/papers/2611.25214) |
| 29 | StereoHand | [2611.36203](https://huggingface.co/papers/2611.36203) |
| 30 | You CAN Teach an Old Model New Tricks (CoSE) | [2611.35672](https://huggingface.co/papers/2611.35672) |
| 31 | Bathys | [2611.32660](https://huggingface.co/papers/2611.32660) |
| 32 | Data Center Constructions in the United States | [2611.35260](https://huggingface.co/papers/2611.35260) |
| 33 | DecisionReplay | [2611.34627](https://huggingface.co/papers/2611.34627) |
