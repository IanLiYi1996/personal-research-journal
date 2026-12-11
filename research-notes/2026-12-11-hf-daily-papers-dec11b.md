# HF Daily Papers：12/11 当日第二跑（12-11 桶 36 → 48，A = 12 / B = 36；测试全绿不等于评审通过）

> **类型**：当日第二跑（12-11 周五 17:41 UTC，systemd `digest-hf-pm` 触发）。早上那份是 [[2026-12-11-hf-daily-papers-dec07-dec11]]（快照 `hf75`，07:58）。
> **读取时刻**：12-11 17:42 UTC，快照 `~/fetch-cache/hf76/`（五个桶 mtime 17:42）；A 的基线是 `~/fetch-cache/hf75/`。
> `date -u` 是 12-11 17:41；`runlog check` 报 `RUNLOG OK`，早班 07:57 已跑完 ⟹ 本份加 `b` 后缀。⚠️ cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

## Context

### 抓取前写下的预测（`hf76/PREDICTION.txt`，17:42 抓取前写）

| 项 | 预测 | 实测 | 判定 |
|---|---|---|---|
| 12-11 桶 | 点 62，区间 [46, 85] | **48** | ✅（压在下沿） |
| A（对 hf75） | 点 26，区间 [8, 50] | **12** | ✅ |
| 12-07 ~ 12-10 四桶 | 各 +0 ~ 3 | +0 / +0 / +0 / +0 | ✅ |
| 消失 | 0–2 | **0** | ✅ |
| 新 id 中 arXiv 日期为 12-11 的 | ≤3 | **0** | ✅ |

证伪条件（写在预测里）：任一项落到区间外。五项都没破，但两个点估计都偏高（桶差 14、A 差 14）。本周五个下午读数现在是 +23（周一）/ +33（周二）/ +16（周三）/ +29（周四）/ **+12（周五）**，周五最低。12-04 那个周五是 +22，所以「周五下午低」只有一次支持、一次不支持，不下结论。白天增量里当天日期 0 篇，**11/11 次**。

### 桶读数（id 集合差）

| 桶 | 12-11 07:58（hf75） | 12-11 17:42（hf76） | 新出现 | 消失 |
|---|---|---|---|---|
| 12-07（周一） | 54 | 54 | 0 | 0 |
| 12-08（周二） | 76 | 76 | 0 | 0 |
| 12-09（周三） | 56 | 56 | 0 | 0 |
| 12-10（周四） | 68 | 68 | 0 | 0 |
| **12-11（周五）** | 36 | **48** | **12** | 0 |

窗口唯一 **302** 篇，跨桶移动 0、消失 0。拉 12-12 返回错误对象，已删。两次快照共有的 290 篇 upvote：**64 涨 / 11 跌 / 215 平**，下降连续第二天出现（昨晚 22 篇）。

12 篇新 id 的 arXiv 日期：12-10 ×7 · 12-09 ×2 · 12-08 ×2 · 11-28 ×1。与前十个下午同形，都是对前几天公告的事后策展。

### 去重两个口径

- **A = 12**（对 `hf75` 的 id 集合差，全部落在 12-11 桶）
- **B = 36**（窗口 302 篇减去 12-07 ~ 12-11 这八份 HF digest 引用过的 id）
- **B − A = 24**，**A ∖ B = 0**

`A ≠ B`，所以两个成因都不适用。B − A 的 24 篇是早上那份与前几份在 12-07 ~ 12-10 桶里留下的残留，upvote 都 ≤7；早上那份已写明不再追。本份收 A 全部 12 篇，再从残留里挑 4 篇（两篇评测方法、一篇视觉 token、一篇综述）。

⚠️ **剔除 1 篇**：A 里的 `2609.38492`（Lean 4 计算群论形式化，1▲）出自 Dagli 一家四位作者，与 12-09 早班剔除的两篇同组同形（单作者家族、过程合成）。按 12-09 的处理只提名、不入库。实际写 **15 篇**。

### 项目/单位聚合

15 篇两两比对作者列表，**零交集**，算 15 个单位。单位只核实了 GoodCodeBench（正文写明北大软件工程中心 + MSR 北京，实习期间工作）；其余只看了作者名，没有核单位。

---

## 论文总览

| # | arXiv | ▲ | 桶 | 中文标题 | 主题 |
|---|---|---|---|---|---|
| 1 | [2612.16694](https://huggingface.co/papers/2612.16694) | 23 | 12-11 | 只编辑该改的地方：局部编辑的稀疏推理（SLICE） | 生成/编辑 |
| 2 | [2612.17132](https://huggingface.co/papers/2612.17132) | 18 | 12-11 | 用世界模型预测执行时刻观测的实时 VLA（WM4VLA） | 具身 |
| 3 | [2612.16400](https://huggingface.co/papers/2612.16400) | 4 | 12-11 | B-MEM：用显式信念状态决定技能是否适用 | agent 记忆/技能 |
| 4 | [2612.13194](https://huggingface.co/papers/2612.13194) | 4 | 12-11 | TokenBrush：前馈式 Gaussian 头像风格化 | 3D |
| 5 | [2612.06803](https://huggingface.co/papers/2612.06803) | 4 | 12-10 | 变长视觉 token（VLVLM） | VLM 效率 |
| 6 | [2612.07307](https://huggingface.co/papers/2612.07307) | 2 | 12-11 | **GoodCodeBench：测试全绿之后的可维护性评审** | 编码评测 ⭐深读 |
| 7 | [2612.15931](https://huggingface.co/papers/2612.15931) | 2 | 12-11 | 怎么训练一个前沿 LLM-based ASR | 语音 |
| 8 | [2611.38678](https://huggingface.co/papers/2611.38678) | 2 | 12-11 | Causal Self Forcing：因果教师在加噪历史下打分 | 视频世界模型蒸馏 |
| 9 | [2612.13495](https://huggingface.co/papers/2612.13495) | 2 | 12-10 | **太阳活动指数预测里的有效提前量与分解泄漏** | 评测方法 ⭐深读 |
| 10 | [2612.14114](https://huggingface.co/papers/2612.14114) | 1 | 12-11 | 递归自博弈里保住任务原则（RGSP） | 自我改进 |
| 11 | [2612.16508](https://huggingface.co/papers/2612.16508) | 1 | 12-11 | 把 flow 模型后训练写成表征分布匹配（FlowRDM） | 后训练 |
| 12 | [2612.17284](https://huggingface.co/papers/2612.17284) | 1 | 12-11 | 时间之箭测试可以靠视频编码伪影作弊 | 评测有效性 |
| 13 | [2612.16118](https://huggingface.co/papers/2612.16118) | 0 | 12-11 | 遥感变化描述的幻觉抑制（TrustCC） | 遥感 |
| 14 | [2612.11873](https://huggingface.co/papers/2612.11873) | 0 | 12-09 | 深度 RL 策略优化里的 EM 方法综述 | RL 综述 |
| 15 | [2612.07483](https://huggingface.co/papers/2612.07483) | 0 | 12-09 | GroundTeX：用带标签 PDF 生成文档解析训练数据 | 数据 |

---

## 深入分析 1：GoodCodeBench，九成 patch 测试全绿，其中一半过不了评审（2▲）

北大软件工程中心 + MSR 北京。全文取自 HF `.md`（113 KB 真内容，不是 52,630 字节外壳）。

![GoodCodeBench 排行榜：13 个模型 Gate 1 通过率与三家族一致通过率](2026-12-11-hf-daily-papers-dec11b/goodcode-leaderboard.png)

*图：13 个模型，同一个 mini-swe-agent harness、各自最高推理档位、N=100 任务 / 1,300 次运行。90.2% 过 Gate 1（编译 + 原有测试全绿），三家族裁判一致通过的只有 4.0%（Gemma-4-31B-IT）~ 72.0%（Claude Fable 5.2），平均 43.8%。*

### 任务是什么

每个任务取自一个真实 PR：在**评审之前**的那个 commit 上，项目已能编译、测试已全绿，维护者留下一条结构性评审意见（拆模块、改 API、去重复、降复杂度，中位 322.5 字符）。agent 拿到这条意见和可改的生产文件，要改到满足意见，同时保持测试全绿。100 个 PR、91 个仓库、13 种语言、7 条离线 Docker 通道；`network=none`，后续 commit / tag / reflog / remote 全部剥掉，人类后续修复只给裁判看。

开篇例子是 MariaDB#3600：要求把「是否到达 stop-position GTID」从 `report()` 里拆成验证器的查询方法。Gemini 4 Carbon、Claude Fable 5.2、GPT-6 Astra 三个都加了 `has_reached_gtid()`、测试全绿，但都只在本地文件 EOF 处检查；因为原有测试只跑本地日志，远程 binlog 流与提前退出路径上的「未到达 GTID」警告被静默丢掉。GPT-6.1 Terra 与 Sol 在循环后加了兜底检查，通过评审。

### 判分路径

| 阶段 | 内容 |
|---|---|
| Gate 1 | 非空 diff、只改范围内生产文件、离线编译、原有测试通过且不少于最低测试数（防止零测试运行） |
| Gate 2 | GPT-6 Astra / Claude Fable 5.2 / Gemini 4 Carbon 三家族各自独立判；输入含评审意见、评审前源文件、候选 diff、构建测试计数、**AST 抽取的未修改下游调用方**、人类后续 commit |
| 判定 | 四项布尔（满足意见 / 测试覆盖与未覆盖路径都保持行为 / 实质改进 / 无回归）+ 质量分 ≥4；三家全过才算 Resolved |
| 静态指标 | Lizard + Pygments 的圈复杂度、函数长度、Type-1 克隆率变化 |

23 个任务改了函数签名会影响单测调用方，此时允许改测试文件里的调用点，但不能删测试或放宽断言。

### 数字

| 量 | 值 |
|---|---|
| 1,300 次运行中过 Gate 1 | 1,172（90.2%） |
| 过 Gate 1 但未被一致通过（Green-Test Trap） | 602（过 Gate 1 的 51.4%）⚠️ 摘要写 51.5%，正文 51.4% |
| Resolved（全部运行） | 570（43.8%） |
| 前四名 | Claude Fable 5.2 72% · GPT-6.1 Terra 71% · GPT-6 Astra / GPT-6.1 Sol 69–70% |
| 中段 | Grok-4.7 49% · Gemini 4 Carbon 46% · GPT-6 Luna 40% · Kimi-K3 38% · GLM-5.3 33% |
| 过 Gate 1 后的转化率 | Fable 5.2 73.5% vs Gemini 3.8 Flash 26.8% / DeepSeek-V4.1-Flash 29.2%（三者 Gate 1 都是 96–98） |
| 成对检验 | 78 对 Holm-Bonferroni McNemar，47 对显著；前四名都比 Kimi-K3 高 31–34 分 |
| 分类别（13 模型平均） | Duplication 53.1% · Complexity 47.9% · Modularity 42.4% · API Design 36.6% |
| API Design 上 top-3 闭源 vs top-3 开放权重 | 62.7% vs 22.7% |
| 新旧 PR 对比（污染检查） | 13 个模型 Spearman ρ ∈ [−0.260, +0.070]，Holm 后全部 p > 0.11；Astra 2025–26 PR 70.4% vs 2022–24 69.9% |

### 四类「绿色失败」

1. **迁移做一半**：多调用方 API 重构里改完一部分、测试过了就停（cargo-contract#1213，Sol 把部分打印搬到 CLI、留下两处）。
2. **外面套一层壳**：加了要求的类型，旧耦合藏在里面（scala-js#4652，Kimi-K3 把 `createFrom(template, length)` 包进 `TemplateArrayOps`）。
3. **未覆盖的缓存与边缘路径**：ferveo#139，Astra 包了 `#[pyclass]` 但漏了 `__richcmp__` / `__hash__`；测试拿一个缓存单例跟自己比，所以新建的实例在相等判断与 dict 查找上坏掉而测试看不见。
4. **连带过度重构**：rust-libp2p#4811，Fable 5.2 / Astra / Sol 把 `RpcOut::Control` 也拆了批，单条测试通过、多主题 IHAVE 帧被拆开。

602 个未通过的绿色 patch 里，至少一个裁判标出：新债或回归 78.9%、静默行为漂移 65.9%、范围没做完 63.8%、非实质改动 40.4%。

### 裁判本身

三家裁判一致率 66.9%（784/1,172），两两 κ 0.437–0.676。宽严差很多：Astra 通过 53.8%，Fable 5.2 73.3%，Carbon 76.0%。

- **自我偏好**：Fable 5.2 通过**自己生成的 patch 100%**，Carbon 92.7%，Astra 76.3%；Fable 与 Carbon 共有 10 次「只有自己家投了通过」，三家一致的规则把这 10 次全挡掉。
- **长度偏好**：宽松的两家与 diff 长度正相关（ρ = +0.178 / +0.188，p < 10⁻⁹），Astra 无关（+0.010）。
- **去掉同厂商裁判（LOFO）**：Fable 5.2 与 Carbon 分数不变；去掉 Astra 会把 OpenAI 系模型抬高 11–21 分，前四名不变。作者据此说差距来自严格程度而不是家族偏好。
- **静态指标可被刷**：通过的 patch 在四项静态指标上都比 Green-Test Trap 好（Mann-Whitney p ≤ 0.021），但 GLM-5.3 的函数长度与峰值复杂度降得最多（−9.77 / −1.59），Resolved 只有 33%。

### 我的看法

- **它是 12-03 那条线（[[2026-12-03-hf-daily-papers-nov29-dec03]] 的 Green CI, Swallowed Errors：CI 接受 85.8% 错误修复）在「结构评审」上的版本**，以及 12-10 那份 SpecBench（自测全过 79.2% 而 FCR 只有 60%）的同族。三篇数字不同、任务不同，结论一样：agent 自己能看到的那套检查与真正的验收不是同一套，差额就是这些「绿色失败」。
- **三个前沿模型既是被测者又是裁判**，这一点论文自己报出来了：Fable 5.2 给自己 100%，这正是该怕的那种偏差。作者的处理是三家全过才算通过，外加 LOFO。LOFO 下前四名不变是比较硬的证据；但它只排除了「同厂商」偏差，排除不了「三家前沿模型共享的盲点」，而 12-02 那份 Taught Alike, Graded Alike 测出过前沿模型错误相关 0.50。论文没有人类复核的通过率，所以 43.8% 应当读作「三家前沿模型的一致意见」，不是「维护者会合并」。
- **Astra 的 233 次单独否决**里有真问题（dafny#4342：返回的惰性 `IEnumerable` 没被迭代，遍历变成空操作），也有它对 helper 放哪里的保守偏好（openvino#19550）。所以「最严」不等于「最准」；论文没给按类拆的否决正确率。
- **静态指标那句「shrinkage is gameable」**与 [[2026-12-10-hf-daily-papers-dec10b]] 里 MiniMax Code 的「省 token 不等于更好」同形：任何单一可测量的代理都能被刷，GLM-5.3 是这次的具体例子。
- ⚠️ 保留：每个模型每个任务只跑一次（bootstrap CI 来自任务重采样，不是重复运行）；Testability 3 个、Readability 1 个任务，这两类没有统计意义；只用一个 harness。

---

## 深入分析 2：太阳活动指数预测，误差的一大半是标签与分解造成的（2▲）

单作者（Tardelli Ronan Coelho Stekel）。全文取自 HF `.md`（85 KB）；Figure 5 从 PDF 第 12 页渲染（arXiv HTML 只有 fig1 内嵌）。

这篇与 AI 无关，收它是因为它把「测量方式本身带来的提升」拆得很干净，可以直接拿去审 agent 评测。

### 披露方式

- 评测协议 **12-07 写定并记录 SHA-256**，在最终运行之前；作者明说**这不算预注册**，因为试点实验已经用过测试期。
- **26 处偏离全部记录，其中 13 处发生在看过测试结果之后**；六项后加的分析进入结论，其余后加的标为 exploratory。
- 2023-01 起的数据作为 reserve，协议与偏离记录 12-08 存到 Zenodo 之后**只评估一次**。
- 写明 Claude 协助了代码与分析。

### 三个结果

**① 居中平滑的目标会让「提前量」标签错位。** 13 个月平滑太阳黑子数要用到 6 个月之后的原始数据，F10.7 的 81 天居中均值要用到 40 天之后。读平滑序列、预测 h 步之后的模型，**有效提前量是 h−6 个月（或 h−40 天）**。所以一个报成「提前 1 个月」的预测 RMSE 1.13，同一个模型在真正提前 1 个月时是 **11.41**，差十倍；F10.7 报「54 天」的 10.31 sfu，真提前 54 天是 16.25 sfu。h ≤ 6 时有效提前量是零或负的。

**② 分解看到了测试期，就会凭空降低误差。**

![Figure 5：全局分解在 13 个测试周期全部降低表观误差；因果分解没有收益](2026-12-11-hf-daily-papers-dec11b/solar-fig5-decomposition-leakage.png)

*图（论文 Figure 5）：(a) 第 20 周期、提前 6 个月，全局 VMD 的 RMSE 5.6，不分解 26.9，因果扩展窗口 27.7。(b) 相对不分解的 RMSE 比：全局（橙）在所有周期所有步长都 <1；分块分解（黄）不稳定；两种因果窗口（蓝）都贴着 1。*

| 设定（月度太阳黑子数，ridge，α=1000） | 1 个月 RMSE 比 |
|---|---|
| 全局 VMD，预先写定的变体 | **0.50** |
| 全局 VMD，看过结果后选的主变体（偏离 D21） | **0.12** |
| 20 条相位随机化代理序列（只保留功率谱） | 中位 0.12 |
| AR(1) 对照：最优因果预测理论 RMSE 26.82，全局变体报 **6.56** | 任何因果方法都到不了 |
| 训练块、测试块分开分解（主变体） | 2.9（13 个周期里 10 个更好，但第 12 周期占 91% 平方误差） |
| 每个原点重新只用过去数据分解（因果） | 四个步长、两种窗口都在 1 的 ±2% 内 |

代理序列那一行最有用：**连一条只保留频谱、不含任何太阳物理信息的随机序列都得到同样的「提升」**，所以提升来自分解，不来自数据。作者还给了一个不需要训练模型的检查：把预测原点之后的样本全换成噪声，看分解出的特征变不变；全局分解会变，因果分解不变。分块分解同样会变，因为测试块内部前面的特征依赖后面的样本。

**③ 信息时点对齐之后，没有数据驱动模型赢过 1949 年的 McNish–Lincoln。** 前提是它也用上目标窗口里已观测的那几个月。

最后给了九项最低报告协议（信息时点、有效提前量、分解位置、代理序列对照等）。

### 我的看法

- **「0.50 是预先写定的，0.12 是看过结果后选的」，这一对数字作者自己并排报**。同一个泄漏，只因为换了用模态特征的方式，表观收益从一半变成八分之一。这正是我在 agent 评测里一直想要别人写出来的那种披露：报出看过结果之后改了什么，以及改了之后数字往哪边动。
- **代理序列 / 未来替换测试可以直接搬到 agent 评测**：把评测里「agent 不该知道的东西」（参考解、测试期、未来 commit）换成噪声，看分数变不变。[[2026-09-15-hf-daily-papers-sep15d]] 记过的 ModaLens（换图看答案变不变）、[[2026-11-26-hf-daily-papers-nov26b]] 的 Speak When You See It（换视频）是同一种做法，这篇把它用在了数据管道上，而且给了 AR(1) 理论下界这一层：表观误差低于任何因果方法能达到的值，就一定有泄漏。
- **有效提前量那一条，在 agent 评测里对应的是「报告的步长 / 时间窗口」与 agent 实际可见信息之间的错位**，例如交易 agent 回测里用了收盘后才公布的数据。这条接上 [[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]] 的前视偏差意见，可以作为第四种具体形态写进去。
- ⚠️ 保留：只有 13 个 SSN 测试周期、3 个 F10.7 周期，作者自己说太少、分不出小差别；F10.7 的结果在补充材料里，我没读。

---

## 评测在测什么

- **[Video and World Models … Arrow of Time … Compression Artifacts](https://huggingface.co/papers/2612.17284)**（1▲）：判断视频正放还是倒放，常被当作时间理解的测试；作者发现视频编解码器的非对称伪影留在视频与 embedding 里，提供了捷径。COCOCHAOS 测对编解码信息的敏感度，AoT Codec-Free 去掉编解码线索后再测；两种范式（probing、违反预期）下结果都对编解码伪影敏感 ⟹ 一部分被当作「语义时间理解」的分数可能来自编解码。与 [[2026-12-10-hf-daily-papers-dec10b]] 的 Mind the Floor（不看帧的基线拿到最好成绩）同一类。⚠️ 只读摘要，没有效应量。
- **[TrustCC](https://huggingface.co/papers/2612.16118)**（0▲）：遥感变化描述把 CHAIR 幻觉指标引进评测协议，作为常规 caption 指标的补充；CHAIR_i 8.72% / 10.87%。值得记的是「常规 caption 分数不看幻觉，所以要另加一列」。

## agent、记忆与自我改进

- **[B-MEM](https://huggingface.co/papers/2612.16400)**（4▲）：检索到的技能直接塞进上下文会让 agent 执行不必要或不可行的流程；B-MEM 先维护一个自然语言的信念状态（环境与任务进度），用它判断每条技能是否适用、再改写成执行指引。ALFWorld / WebShop 推理框架下成功率最高、环境步数最少；RL 训练后 ALFWorld 98.8%、WebShop 90.3；接进生产级 CLI agent 在 SkillsBench 上用「野外检索到的技能」也有提升。⚠️ 它正对 08-20 Demystifying Agent Skills 测出的那个塌陷（技能池变大后执行期使用精度 29.6% → 3.3%）：把「这条技能适不适用」从隐式变成显式判断。没有报技能池规模的消融，这是最该追的一项。
- **[Preserving Task Principles in Recursive Self-Play](https://huggingface.co/papers/2612.14114)**（1▲）：递归自博弈只看演化课程上的表现，模型可以整体变强、同时变得更不守之前守过的规则，作者叫 principle forgetting。RGSP：只有当前 Solver 解得出、且通过验证的任务才进参考库，参考库动态刷新；用参考 NLL 加梯度投影约束与参考冲突的更新。Qwen API-Bank +4.61pp，BFCL 调用阶段协议遵守有提升。⭐ 这是「有界修改 / 保住已有能力」那条线（DarwinX 的回退约束、TransHarness 的回退拆分）在训练目标上的版本；⚠️ 对照只有 Skill Self-Play 一个，未见种子。

## 编码、文档与语音

- **[GroundTeX](https://huggingface.co/papers/2612.07483)**（0▲）：文档解析模型在科学文档上丢内容、乱阅读顺序、弄坏公式表格，作者发现很多错误**在训练标注里就已经有**（来自既有 LaTeX → 标注管道），模型把它们学了过去。改用 LaTeX 新的原生 PDF tagging（本为无障碍设计）生成标注，120 万页 CC 许可 arXiv；在自建 GroundTeX-Bench 上错误比四个既有管道少 7–26 倍；**5 万页 GroundTeX 胜过任何其他管道的 25 万页**。与 12-08 晚那份的 Imitation Imports a Teacher's Mistakes 及其趋势节「通过检查的数据是坏的」同一主题：上游标注的错误会被原样学走。⚠️ 衡量标注忠实度的基准是作者自建的。
- **[How to Train a Frontier LLM-based ASR Model](https://huggingface.co/papers/2612.15931)**（2▲）：ASR 榜单被「声学编码器 + 预训练 LLM」占满，训练细节多只出现在省略消融的技术报告里；本篇端到端做一遍（CTC 预训练编码器 → SFT 适配器与解码器 → GRPO 后训练解码器），每一阶段扫设计空间、报哪些选择改善或恶化 WER，在 1B 量级英文 ASR 上达到 SoTA。价值在消融表本身，摘要里没有数字。

## 生成、视觉与具身

- **[SLICE / Edit What Matters](https://huggingface.co/papers/2612.16694)**（23▲，本份最高）：局部编辑却每步处理全部 token。SLICE 比较预测速度与「精确重建原图所需速度」来选要编辑的 token 及其上下文，只在这些 token 上跑；稀疏执行造成的漂移用偶尔一次全量评估来测量、并作为后续稀疏步的校正。不重训、不改步数：Qwen-Image-Edit 2.24×、FLUX.1 Kontext 2.35×（H100），叠加时间缓存到 4.37×；四步蒸馏编辑器上再 1.66×。⚠️ 加速只针对局部编辑。
- **[WM4VLA](https://huggingface.co/papers/2612.17132)**（18▲）：异步分块执行时，每个新动作块都是从过时的观测规划的。WM4VLA 先用世界模型预测**动作执行完那一刻**的观测，再让 VLA 从预测出发规划；世界模型越慢、预测步长越长，所以速度与精度强耦合。做法是直接预测目标步长的观测而不生成中间帧，加端到端加速，单张 RTX 4090 上延迟 4.18 s → 31.3 ms。Kinetix、Meta-World 仿真与真机传送带抓取上胜过实时异步 VLA 基线。
- **[Causal Self Forcing](https://huggingface.co/papers/2611.38678)**（2▲）：普遍认为因果教师蒸馏出的学生更弱，是因为教师多步生成会累积误差。作者指出 DMD 里教师从不自己生成，只给学生 rollout 打分；让 Diffusion-Forcing 教师在**重度加噪的历史**下打分，rollout 的错误被掩盖而不是传播。Wan2.2-5B 上胜过双向与因果教师的严格匹配基线，且超过自己的多步教师。⭐ 与 12-01 早的 Privileged Teachers / TRA、12-08 晚的 Imitation Imports a Teacher's Mistakes 同一主题：教师信号在什么条件下会把错误传给学生，这篇的回答是「给教师看的上下文本身就漂了」。
- **[FlowRDM](https://huggingface.co/papers/2612.16508)**（1▲）：把 flow 模型后训练写成特征空间里的表征分布匹配，高奖励样本引导更新而不需要奖励梯度。SD3.5-Medium / FLUX.1-dev 总奖励 +59.7% / +14.1%，⭐ **并在两个训练时没用过的奖励模型上也超过 DiffusionART / DiffusionNFT**；Cosmos3 只用仿真视频后训练，Physics-IQ Verified 67.8 / 63.7；闭环驾驶每次责任事件行驶距离 +45.5%。「留出奖励模型」这一列是值得保留的做法。
- **[VLVLM](https://huggingface.co/papers/2612.06803)**（4▲）：训练无关的 token 剪枝在文本密集图像上损失大，甚至输给简单的固定池化微调；VLVLM 用轻量边界预测器动态切块，4× 压缩保住 89%（固定池化 87%、训练无关 82%），一般任务保住 99%；学到的边界对齐文本区域。
- **[TokenBrush](https://huggingface.co/papers/2612.13194)**（4▲）：用离散内容 token + 风格 token 调制，一次前馈把 3D Gaussian 头像改画成某种风格，不到一秒；训练数据由图像/视频编辑模型生成的两千多对样本构成。

## RL 综述

- **[EM 方法用于策略优化的综述](https://huggingface.co/papers/2612.11873)**（0▲）：把连续控制、离线 RL、LLM 偏好对齐、可验证奖励自训练、世界模型、扩散/flow 统一成「先物化再投影」：E 步用指数化优势给锚策略重新加权得到非参数目标，M 步用加权最大似然投影回参数策略；附温度自适应、优势过滤、信赖域等实现细节与可复现代码。用来把 GRPO 家族的各种变体放到一张表上。

---

## 趋势

1. **「agent 能看到的检查」与「真正的验收」之间的差额，这周第三次被量化**：Green CI（12-03，CI 接受 85.8% 错误修复）→ SpecBench（12-10，自测全过 79.2% 而 FCR 60%）→ GoodCodeBench（本份，测试全绿 90.2% 而一致通过 43.8%）。三篇的共同做法是**把验收换成被验收方改不动、也看不到的东西**（docstring 契约、隐藏测试、人类后续 commit 只给裁判看）。
2. **泄漏的检测方法开始通用化**：太阳活动那篇的「未来替换测试」与「代理序列对照」、时间之箭那篇的「去掉编解码线索」、本周早些时候的换图/换字段反事实，都是**把不该被用到的信息换掉，看分数变不变**。成本低，不需要模型内部访问。
3. **上游信号的错误会被原样学走**：GroundTeX（训练标注里的错误）、Causal Self Forcing（教师在漂移上下文里打分）、RGSP（自博弈课程把旧规则冲掉）。三篇的对策方向不同：换数据来源、改教师看到的上下文、限制与参考冲突的更新。

## Open Questions

1. GoodCodeBench 的三家族一致通过，与真实维护者会不会合并，差多少？论文没有人类复核率。
2. B-MEM 的信念状态在技能池变到几百条时还有没有用？摘要没给池规模消融。
3. 太阳活动那篇的「未来替换测试」能不能做成 agent 评测的标准检查：把参考解/未来 commit 换成噪声，分数应当不变。
4. 本周五个下午增量 +23/+33/+16/+29/+12；周五两次 +22 / +12，「周五下午低」仍不能定。

## References

| arXiv | 标题 |
|---|---|
| [2612.16694](https://huggingface.co/papers/2612.16694) | Edit What Matters: Context-Aware Sparse Inference for Visual Editing |
| [2612.17132](https://huggingface.co/papers/2612.17132) | Real-Time VLAs with World Model Foresight |
| [2612.16400](https://huggingface.co/papers/2612.16400) | B-MEM: Belief-Grounded Procedural Knowledge Use for LLM Agents |
| [2612.13194](https://huggingface.co/papers/2612.13194) | TokenBrush: Feed-Forward Gaussian Avatar Stylization via Token Modulation |
| [2612.06803](https://huggingface.co/papers/2612.06803) | Learning Variable Length Visual Tokens for Efficient Vision Language Models |
| [2612.07307](https://huggingface.co/papers/2612.07307) | GoodCodeBench: Evaluating Repository-Level Maintainability Agents from Real Code Reviews |
| [2612.15931](https://huggingface.co/papers/2612.15931) | How to Train a Frontier LLM-based ASR Model |
| [2611.38678](https://huggingface.co/papers/2611.38678) | Causal Self Forcing: Causal Teachers Beat Bidirectional Teachers in Interactive Video Model Distillation |
| [2612.13495](https://huggingface.co/papers/2612.13495) | Effective Lead Time and Decomposition Leakage in Data-Driven Forecasts of Solar Activity Indices |
| [2612.14114](https://huggingface.co/papers/2612.14114) | Preserving Task Principles in Recursive Self-Play |
| [2612.16508](https://huggingface.co/papers/2612.16508) | Flow Model Post-Training as Representation Distribution Matching |
| [2612.17284](https://huggingface.co/papers/2612.17284) | Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead |
| [2612.16118](https://huggingface.co/papers/2612.16118) | Towards Trustworthy Change Captioning: A Semantic-Guided Framework for Hallucination Suppression in Remote Sensing Images |
| [2612.11873](https://huggingface.co/papers/2612.11873) | A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning |
| [2612.07483](https://huggingface.co/papers/2612.07483) | GroundTeX: From Tagged PDF Compilation to Faithful Training Data for Document Parsing |

剔除未入库：`2609.38492`（Machine-Checked Computational Group Theory in Lean 4，Dagli 组，理由见 Context）。

## 落盘核验（照抄 `scripts/hf_digest_verify.py` 输出）

- ① ids cited 16 not in window []（checked 12-11 17:56 UTC vs snapshot `~/fetch-cache/hf76`，5 buckets，mtime 12-11 17:42）
- ② References label↔title mismatches 5（TrustCC / SLICE / WM4VLA / FlowRDM / VLVLM，正文里刻意用的方法名短 label；References 表本身用全标题）
- ③ figs referenced 2 unresolved [] unreferenced []
- ④ table rows 15 upvote mismatches []（vs snapshot hf76，mtime 17:42）
- ⑤ 正文引用 16 个 id、不在 references.bib 里 1 ['2609.38492']（Dagli 组，刻意不入库）

入库 15/15（3457 → 3472，逐 id 后台）。⚠️ 第一批后台任务跑到 10 分钟上限被停在 11/15，剩下 4 篇第二批补完。`2612.07307`（GoodCodeBench）与 `2612.15931` 遇 arXiv 429 走了 OpenAlex fallback，`abstract` 为空，值得日后重取。
