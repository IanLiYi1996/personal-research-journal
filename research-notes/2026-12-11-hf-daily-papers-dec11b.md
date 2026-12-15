# HF 每日论文 · 12 月 11 日下午：测试全绿的代码，一半过不了评审

> 本份覆盖 12-11（周五）下午新进 Hugging Face Daily Papers 的 12 篇论文，外加前几天留下没写的 3 篇，共 15 篇。同日上午那份见 [[2026-12-11-hf-daily-papers-dec07-dec11]]。

## 今天看什么

- **AI 写的代码测试全过，就能合并吗？** [GoodCodeBench](https://huggingface.co/papers/2612.07307) 用 100 条真实的代码评审意见测 13 个模型：90% 的修改测试全绿，但三家前沿模型裁判一致认可的只有 44%。**最值得读。**
- **「分解再预测」的漂亮分数，可能是偷看了未来。** [太阳活动预测那篇](https://huggingface.co/papers/2612.13495)证明：一条只保留频谱的随机序列也能拿到同样的「提升」。它给出的检查方法可以直接搬去审 agent 评测。
- **局部改图，没必要每步算整张图。** [SLICE](https://huggingface.co/papers/2612.16694) 只在要改的区域上跑，不重训就把编辑提速 2.2–2.4 倍，叠加缓存到 4.4 倍。今天点赞最高（23▲）。
- **agent 拿到一条技能，先判断「现在用得上吗」。** [B-MEM](https://huggingface.co/papers/2612.16400) 让 agent 维护一份文字版的「当前状态」，再决定技能该不该用，ALFWorld 成功率到 98.8%。
- **「判断视频正放还是倒放」的测试可以作弊。** [时间之箭那篇](https://huggingface.co/papers/2612.17284)发现，视频压缩留下的不对称痕迹就足以泄露方向。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [SLICE](https://huggingface.co/papers/2612.16694) | 局部图像编辑只算该改的区域，提速 2.2–4.4 倍 | 23 |
| 2 | [WM4VLA](https://huggingface.co/papers/2612.17132) | 机器人先预测「动作做完时会看到什么」再规划，延迟 4.18 s 降到 31 ms | 18 |
| 3 | [B-MEM](https://huggingface.co/papers/2612.16400) | agent 先维护「当前状态」，再判断技能适不适用 | 4 |
| 4 | [TokenBrush](https://huggingface.co/papers/2612.13194) | 一秒内把 3D 头像改画成某种风格 | 4 |
| 5 | [VLVLM](https://huggingface.co/papers/2612.06803) | 视觉 token 按内容动态切块，压缩 4 倍保住 89% 效果 | 4 |
| 6 | [GoodCodeBench](https://huggingface.co/papers/2612.07307) | 测试全绿之后，代码还能不能过真实评审 | 2 |
| 7 | [前沿 LLM-ASR 怎么训](https://huggingface.co/papers/2612.15931) | 把「声学编码器 + LLM」语音识别的每一步训练选择都做消融 | 2 |
| 8 | [Causal Self Forcing](https://huggingface.co/papers/2611.38678) | 视频模型蒸馏时，让因果教师在加噪的历史上打分 | 2 |
| 9 | [太阳活动预测的泄漏](https://huggingface.co/papers/2612.13495) | 平滑标签和分解方式让预测误差看起来小了很多 | 2 |
| 10 | [RGSP](https://huggingface.co/papers/2612.14114) | 自博弈训练中防止模型忘掉原来守的规则 | 1 |
| 11 | [FlowRDM](https://huggingface.co/papers/2612.16508) | 把生成模型后训练写成特征分布匹配，不需要奖励梯度 | 1 |
| 12 | [时间之箭可以作弊](https://huggingface.co/papers/2612.17284) | 视频正倒放测试可以靠压缩伪影答对 | 1 |
| 13 | [TrustCC](https://huggingface.co/papers/2612.16118) | 遥感图「变化描述」里抑制幻觉 | 0 |
| 14 | [EM 策略优化综述](https://huggingface.co/papers/2612.11873) | 用 EM 视角统一各种 RL 策略优化方法 | 0 |
| 15 | [GroundTeX](https://huggingface.co/papers/2612.07483) | 用 LaTeX 带标签 PDF 生成更干净的文档解析训练数据 | 0 |

## 精读 1：测试全绿的代码，一半过不了评审（GoodCodeBench，北大软件工程中心 / MSR 北京，2▲）

**一句话**：GoodCodeBench 用 100 条真实 PR 里的结构性评审意见考 13 个编码模型。90.2% 的修改能编译、测试全过，但三家前沿模型裁判一致认可的只有 43.8%。

**它要解决什么问题**：现在评编码 agent，基本看「测试过没过」。可真实项目里，测试全过的 PR 经常还要被维护者要求「拆个模块」「改下接口」「去掉重复代码」。这类意见改的是结构，原有测试大多测不到，所以「测试全绿」和「评审通过」之间可能差很多。

开篇的例子是 MariaDB#3600：评审要求把「是否到达某个 GTID 位置」的判断从 `report()` 里拆出来，做成单独的查询方法。Gemini 4 Carbon、Claude Fable 5.2、GPT-6 Astra 都加了 `has_reached_gtid()`，测试也都全绿，但只在本地文件结尾处检查。原有测试只跑本地日志，所以远程日志流和提前退出时的警告被悄悄丢掉了。GPT-6.1 Terra 和 Sol 在循环后补了一道检查，才通过评审。

**怎么做的**：

1. **出题**：每道题取自一个真实 PR。agent 拿到「评审之前」那个版本（能编译、测试全绿）和维护者的一条评审意见（中位长度 322.5 字符），要改到满足意见，同时测试保持全绿。共 100 个 PR、91 个仓库、13 种语言，离线 Docker 运行，后续 commit 全部剥掉，人类后来的修复只给裁判看。
2. **第一关（Gate 1）**：只改允许改的生产文件、能编译、原有测试全过，且测试数不少于下限（防止「零测试也算通过」）。
3. **第二关（Gate 2）**：GPT-6 Astra、Claude Fable 5.2、Gemini 4 Carbon 三家模型各自独立判。判的依据包括评审意见、原文件、修改内容、测试计数、**没被改到的下游调用方**、人类后来的修复。四个是/否问题（满足意见、行为没变、确有改进、没有回归）全过且质量分 ≥4，三家都同意才算通过（Resolved）。
4. 另外计算圈复杂度、函数长度、重复代码率的变化，作为静态参考指标。

![GoodCodeBench 排行榜：13 个模型的第一关通过率（测试全绿）与三家裁判一致通过率](2026-12-11-hf-daily-papers-dec11b/goodcode-leaderboard.png)
*这张图看什么：每个模型的两根柱子差距就是「测试全绿但评审不过」的部分。第一关大家都在 90% 上下，一致通过率从 Gemma-4-31B-IT 的 4.0% 到 Claude Fable 5.2 的 72.0%，拉得很开。*

**结果**（13 个模型 × 100 题，共 1,300 次运行，同一个 mini-swe-agent 框架、各自最高推理档位）：

| 指标 | 数值 |
|---|---|
| 测试全绿（过第一关） | 1,172 次，90.2% |
| 测试全绿但评审没过 | 602 次，占全绿的 51.4%（摘要写 51.5%） |
| 三家一致通过 | 570 次，43.8% |
| 前四名 | Claude Fable 5.2 72%、GPT-6.1 Terra 71%、GPT-6 Astra / GPT-6.1 Sol 69–70% |
| 「改接口设计」类题目：最好的 3 个闭源 vs 3 个开放权重 | 62.7% vs 22.7% |

这些数字说明：**第一关几乎区分不了模型，第二关才拉开差距。** 例如 Gemini 3.8 Flash 和 DeepSeek-V4.1-Flash 第一关都在 96–98%，和 Fable 5.2 差不多，但过了第一关后能通过评审的比例只有 27–29%，Fable 5.2 是 73.5%。按题型看，去重复最容易（53.1%），改接口设计最难（36.6%）。78 对模型两两检验里 47 对差异显著；新旧 PR 分开算，13 个模型的分数都没有明显差别，说明不太像是背过题。

作者把「测试全绿却不过评审」的失败分成四类：

1. **迁移做一半**：改接口要动好几处调用方，改了一部分、测试过了就停。
2. **外面套一层壳**：加了要求的新类型，旧的耦合原封不动藏在里面。
3. **漏了测试测不到的路径**：比如包装了一个类却漏了相等判断和哈希方法；测试只拿一个缓存对象跟自己比，看不出新建的对象在字典查找时会坏。
4. **改过头**：把不该拆的东西也拆了，单条测试过了，多主题的情况坏了。

**裁判本身靠不靠得住**：三家裁判一致率 66.9%，宽严差很多（Astra 只放行 53.8%，Carbon 放行 76.0%）。**Fable 5.2 给自己生成的代码打了 100% 通过**，这正是「三家都同意才算」这条规则要挡的偏差。作者还做了「去掉同厂商裁判」的检验：前四名排序不变。静态指标则可以被刷：GLM-5.3 把函数长度和复杂度降得最多，但评审通过率只有 33%。

**要打折扣的地方**：

- 裁判全是前沿模型，没有人类复核。43.8% 应读作「三家前沿模型的一致意见」，不是「维护者会合并」。去掉同厂商裁判能排除厂商偏差，排除不了三家共有的盲点。
- 最严的 Astra 单独否决了 233 次，其中有真问题，也有它对代码放哪的个人偏好。论文没给否决的正确率，所以「最严」不等于「最准」。
- 每个模型每题只跑一次；可测试性、可读性两类各只有 3 题和 1 题，没有统计意义；只用了一个 agent 框架。

**对我们有什么用**：评估编码 agent 时，「测试全过」只能当第一关。真正的验收要用 agent 改不动、也看不到的东西（人类后续修复、未被改到的调用方）来判；用模型当裁判时，至少要多家交叉，并单独报告「裁判给自己打分」的情况。

## 精读 2：预测误差的一大半，来自标签和分解方式（太阳活动指数预测，单作者，2▲）

**一句话**：作者 Tardelli Ronan Coelho Stekel 拆解太阳黑子数和 F10.7 射电流量的预测文献，证明很多「提升」来自平滑标签错位和「分解时看到了测试期」，而不是模型更好。

这篇和 AI 无关。收它是因为它把「测量方式本身带来的提升」拆得非常干净，方法可以直接拿去审 agent 评测。

**它要解决什么问题**：太阳活动预测里常见的做法是先把时间序列平滑、再分解成几个频段（如 VMD，变分模态分解），然后喂给模型。报出来的误差往往很低。问题是：平滑和分解有没有偷偷用到「未来」的数据？

**怎么做的**：作者检查了三件事。

1. **平滑标签让「提前量」错位。** 13 个月平滑的太阳黑子数要用到 6 个月之后的原始数据；F10.7 的 81 天居中均值要用到 40 天之后。所以模型读平滑序列、预测 h 步之后，**真正的提前量只有 h−6 个月（或 h−40 天）**。h ≤ 6 时，所谓「预测」其实提前量是零甚至是负的。
2. **分解看到了测试期。** 对比四种做法：整段序列一次性分解（全局）、训练块和测试块分开分解（分块）、每个预测点只用过去数据重新分解（因果）、不分解。
3. **两个对照。** 一是「代理序列」：生成 20 条只保留原序列频谱、不含任何太阳物理信息的随机序列，看它们能不能拿到同样的提升。二是「未来替换测试」：把预测点之后的样本全换成噪声，看分解出来的特征变不变。不需要训练模型就能做。

![论文 Figure 5：全局分解在 13 个测试周期全部降低表观误差，因果分解没有收益](2026-12-11-hf-daily-papers-dec11b/solar-fig5-decomposition-leakage.png)
*这张图看什么：(a) 第 20 周期、提前 6 个月时，全局分解的误差 5.6，不分解 26.9，因果分解 27.7。(b) 每种做法相对「不分解」的误差比：橙色的全局分解在所有周期、所有步长都低于 1；蓝色的两种因果做法都贴着 1，也就是没有任何收益。*

**结果**：

| 检查 | 结果 |
|---|---|
| 报成「提前 1 个月」的误差 vs 真正提前 1 个月 | 1.13 vs 11.41，差十倍 |
| 全局分解的误差比：预先写定的版本 / 看过结果后选的版本 | 0.50 / 0.12 |
| 20 条随机代理序列 | 中位误差比同样是 0.12 |
| 理论上最好的因果预测（AR(1) 对照）误差 26.82，全局分解报 | 6.56，任何因果方法都不可能做到 |
| 只用过去数据的因果分解 | 误差比在 1 的 ±2% 以内 |

最有说服力的是代理序列那一行：**一条不含任何太阳信息的随机序列也拿到了同样的「提升」**，说明提升来自分解方式，不来自数据。AR(1) 那一行给了另一层判据：表观误差低于任何因果方法理论上能达到的值，就一定有泄漏。

分块分解也不安全：误差比 2.9，13 个周期里 10 个更好，但第 12 周期一个就占了 91% 的平方误差。原因是测试块内部前面的特征依赖后面的样本，未来替换测试也能查出来。

对齐信息时点之后，**没有一个数据驱动模型赢过 1949 年的 McNish–Lincoln 方法**（前提是它也用上目标窗口里已观测的那几个月）。作者最后给了九项最低报告要求，包括信息时点、有效提前量、分解位置、代理序列对照等。

作者的披露方式也值得记：评测协议在最终运行前写定并记录了哈希（作者明说这不算预注册，因为试点实验已用过测试期）；26 处偏离全部记录，其中 13 处发生在看过测试结果之后；2023 年起的数据作为保留集只评估一次；写明 Claude 协助了代码与分析。

**要打折扣的地方**：

- 太阳黑子数只有 13 个测试周期、F10.7 只有 3 个，作者自己说太少，分不出小差别。
- F10.7 的结果在补充材料里，这次没读。
- 单作者，结论没有独立复现。

**对我们有什么用**：两个检查可以直接搬到 agent 评测。一是**把 agent 不该知道的东西（参考解、测试期数据、未来 commit）换成噪声，看分数变不变**。二是**对照「报告的时间窗口」和 agent 实际能看到的信息**，例如交易 agent 回测里是否用到了收盘后才公布的数据，这就是金融回测里的前视偏差。

## 其余论文

**评测在测什么**

- **时间之箭可以作弊**（[Arrow of Time … Compression Artifacts](https://huggingface.co/papers/2612.17284)）：「判断视频正放还是倒放」常被当作时间理解的测试。作者发现视频压缩会留下不对称的伪影，模型可以靠它答对。去掉压缩线索后重测，两种测法的结果都受伪影影响，说明一部分「时间理解」分数可能来自压缩痕迹。只读了摘要，没有效应量。
- **TrustCC**：遥感图像的「变化描述」任务里，常规文本指标不看幻觉。作者把 CHAIR 幻觉指标（统计描述里出现了图中不存在的物体的比例）加进评测，CHAIR_i 为 8.72% / 10.87%。

**agent、记忆与自我改进**

- **B-MEM**：检索到的技能直接塞进上下文，agent 会去执行不必要或做不了的流程。B-MEM 先用自然语言维护一份「信念状态」（环境和任务进度），用它判断每条技能是否适用，再改写成执行指引。RL 训练后 ALFWorld 成功率 98.8%、WebShop 90.3；接进生产级 CLI agent 后，在 SkillsBench 上用网上检索来的技能也有提升。缺一个关键消融：技能池变大时还有没有用。
- **RGSP**（Preserving Task Principles in Recursive Self-Play）：递归自博弈只看演化课程上的表现，模型可能整体变强，却不再遵守以前守过的规则，作者叫「原则遗忘」。RGSP 只把当前模型解得出、且通过验证的任务放进参考库，并约束与参考冲突的参数更新。Qwen 在 API-Bank 上 +4.61 个百分点。对照只有一个方法，没报随机种子。

**编码、文档与语音**

- **GroundTeX**：文档解析模型在科学文档上丢内容、乱顺序、弄坏公式表格，很多错误**在训练标注里就有**。作者改用 LaTeX 新的原生 PDF 标签（本为无障碍设计）生成标注，得到 120 万页 arXiv 数据。在自建基准上错误比四个现有管道少 7–26 倍，**5 万页 GroundTeX 胜过其他管道的 25 万页**。注意基准是作者自建的。
- **前沿 LLM-ASR 怎么训**（How to Train a Frontier LLM-based ASR Model）：现在语音识别榜单基本是「声学编码器 + 预训练 LLM」，训练细节多藏在省略消融的技术报告里。本篇完整走一遍三个阶段（编码器预训练 → 适配器与解码器微调 → GRPO 强化学习），逐步报告哪些选择改善或恶化词错误率，在 1B 量级英文 ASR 上达到最好水平。价值在消融表，摘要没有具体数字。

**生成、视觉与具身**

- **SLICE**（Edit What Matters）：局部改图时，现有模型每一步都处理整张图。SLICE 只挑出要改的区域及其上下文来算，偶尔做一次全图计算来纠正累积偏差。不重训、不改步数：Qwen-Image-Edit 提速 2.24 倍、FLUX.1 Kontext 2.35 倍（H100），叠加时间缓存到 4.37 倍。只对局部编辑有效。
- **WM4VLA**：机器人边执行边规划时，每段新动作都是根据「过时的画面」规划的。WM4VLA 先让世界模型预测**动作做完那一刻**的画面，再据此规划；直接预测目标时刻、不生成中间帧，单张 RTX 4090 上延迟从 4.18 秒降到 31.3 毫秒，仿真和真机传送带抓取上都胜过基线。
- **Causal Self Forcing**：一般认为「因果教师」蒸馏出的视频学生更弱，因为教师多步生成会累积误差。作者指出蒸馏时教师其实不自己生成，只给学生的输出打分；让教师在**重度加噪的历史**上打分，学生的错误就被掩盖而不是放大。在 Wan2.2-5B 上胜过对照基线，甚至超过教师本身。
- **FlowRDM**：把生成模型的后训练写成特征空间里的分布匹配，用高奖励样本引导更新，不需要奖励梯度。SD3.5-Medium / FLUX.1-dev 总奖励 +59.7% / +14.1%，**在两个训练时没用过的奖励模型上也更好**，这一点说明不是单纯刷了训练用的奖励。
- **VLVLM**：不训练的视觉 token 剪枝在文字密集的图上损失大。VLVLM 用一个轻量预测器按内容动态切块，压缩 4 倍时保住 89% 效果（固定池化 87%、免训练剪枝 82%），一般任务保住 99%。
- **TokenBrush**：用内容 token 加风格 token，一次前向就把 3D 高斯头像改画成某种风格，不到一秒。

**综述**

- **EM 策略优化综述**：把连续控制、离线 RL、LLM 偏好对齐、可验证奖励训练等统一成两步：先按优势给样本重新加权得到目标分布，再用加权最大似然拟合回参数化策略。适合把 GRPO 家族的各种变体放到一张表上对比，附可复现代码。

## 本期观察

**「agent 能看到的检查」和「真正的验收」之间有一道缺口，而且越来越多论文开始量它。** GoodCodeBench 里测试全绿 90.2%，评审一致通过只有 43.8%；本周早些时候的 Green CI（CI 接受了 85.8% 的错误修复）和 SpecBench（自测全过 79.2%，真实正确率 60%）也是同一个结论。它们的共同做法是**把验收换成被测方改不动、也看不到的东西**：人类后续修复、隐藏测试、文档里的契约。

**检测泄漏的方法正在变得通用：把不该用到的信息换掉，看分数变不变。** 太阳活动那篇把预测点之后的数据换成噪声、用随机代理序列做对照；时间之箭那篇去掉压缩线索再测。这类检查成本低，不需要访问模型内部，几乎可以加到任何评测里。

**上游的错误会被原样学走。** GroundTeX 发现文档解析模型学会了训练标注里的错误；Causal Self Forcing 讨论教师在漂移的上下文里打分会把什么传给学生；RGSP 处理自博弈课程把旧规则冲掉的问题。三篇的对策方向各不相同：换数据来源、改教师看到的上下文、限制与参考冲突的更新。

## 留给后续的问题

1. GoodCodeBench 的「三家一致通过」和真实维护者愿不愿意合并，差多少？论文没有人类复核。
2. B-MEM 的信念状态在技能池到几百条时还管不管用？
3. 「把未来数据换成噪声」能不能做成 agent 评测的标准检查？

## 延伸阅读

- 同类的「测试过了但其实不对」：[[2026-12-03-hf-daily-papers-nov29-dec03]]（Green CI, Swallowed Errors）、[[2026-12-10-hf-daily-papers-dec10b]]（SpecBench、MiniMax Code、Mind the Floor）
- 用反事实替换检测捷径：[[2026-09-15-hf-daily-papers-sep15d]]（ModaLens）、[[2026-11-26-hf-daily-papers-nov26b]]（Speak When You See It）
- 金融回测里的前视偏差：[[topics/agent/2026-08-10-ppt-review-agentic-trading-eval]]

## 参考文献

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

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二跑（12-11 周五 17:41 UTC，systemd `digest-hf-pm` 触发）。早上那份是 [[2026-12-11-hf-daily-papers-dec07-dec11]]（快照 `hf75`，07:58）。
> **读取时刻**：12-11 17:42 UTC，快照 `~/fetch-cache/hf76/`（五个桶 mtime 17:42）；A 的基线是 `~/fetch-cache/hf75/`。
> `date -u` 是 12-11 17:41；`runlog check` 报 `RUNLOG OK`，早班 07:57 已跑完，所以本份加 `b` 后缀。cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

#### 抓取前写下的预测（`hf76/PREDICTION.txt`，17:42 抓取前写）

| 项 | 预测 | 实测 | 判定 |
|---|---|---|---|
| 12-11 桶 | 点 62，区间 [46, 85] | **48** | ✅（压在下沿） |
| A（对 hf75） | 点 26，区间 [8, 50] | **12** | ✅ |
| 12-07 ~ 12-10 四桶 | 各 +0 ~ 3 | +0 / +0 / +0 / +0 | ✅ |
| 消失 | 0–2 | **0** | ✅ |
| 新 id 中 arXiv 日期为 12-11 的 | ≤3 | **0** | ✅ |

证伪条件（写在预测里）：任一项落到区间外。五项都没破，但两个点估计都偏高（桶差 14、A 差 14）。本周五个下午读数现在是 +23（周一）/ +33（周二）/ +16（周三）/ +29（周四）/ **+12（周五）**，周五最低。12-04 那个周五是 +22，所以「周五下午低」只有一次支持、一次不支持，不下结论。白天增量里当天日期 0 篇，**11/11 次**。

#### 桶读数（id 集合差）

| 桶 | 12-11 07:58（hf75） | 12-11 17:42（hf76） | 新出现 | 消失 |
|---|---|---|---|---|
| 12-07（周一） | 54 | 54 | 0 | 0 |
| 12-08（周二） | 76 | 76 | 0 | 0 |
| 12-09（周三） | 56 | 56 | 0 | 0 |
| 12-10（周四） | 68 | 68 | 0 | 0 |
| **12-11（周五）** | 36 | **48** | **12** | 0 |

窗口唯一 **302** 篇，跨桶移动 0、消失 0。拉 12-12 返回错误对象，已删。两次快照共有的 290 篇 upvote：**64 涨 / 11 跌 / 215 平**，下降连续第二天出现（昨晚 22 篇）。

12 篇新 id 的 arXiv 日期：12-10 ×7 · 12-09 ×2 · 12-08 ×2 · 11-28 ×1。与前十个下午同形，都是对前几天公告的事后策展。

#### 去重两个口径

- **A = 12**（对 `hf75` 的 id 集合差，全部落在 12-11 桶）
- **B = 36**（窗口 302 篇减去 12-07 ~ 12-11 这八份 HF digest 引用过的 id）
- **B − A = 24**，**A ∖ B = 0**

`A ≠ B`，所以两个成因都不适用。B − A 的 24 篇是早上那份与前几份在 12-07 ~ 12-10 桶里留下的残留，upvote 都 ≤7；早上那份已写明不再追。本份收 A 全部 12 篇，再从残留里挑 4 篇（两篇评测方法、一篇视觉 token、一篇综述）。

**剔除 1 篇**：A 里的 `2609.38492`（Lean 4 计算群论形式化，1▲）出自 Dagli 一家四位作者，与 12-09 早班剔除的两篇同组同形（单作者家族、过程合成）。按 12-09 的处理只提名、不入库。实际写 **15 篇**。

#### 项目/单位聚合

15 篇两两比对作者列表，**零交集**，算 15 个单位。单位只核实了 GoodCodeBench（正文写明北大软件工程中心 + MSR 北京，实习期间工作）；其余只看了作者名，没有核单位。

#### 原总览表（含桶与主题列）

| # | arXiv | ▲ | 桶 | 中文标题 | 主题 |
|---|---|---|---|---|---|
| 1 | [2612.16694](https://huggingface.co/papers/2612.16694) | 23 | 12-11 | 只编辑该改的地方：局部编辑的稀疏推理（SLICE） | 生成/编辑 |
| 2 | [2612.17132](https://huggingface.co/papers/2612.17132) | 18 | 12-11 | 用世界模型预测执行时刻观测的实时 VLA（WM4VLA） | 具身 |
| 3 | [2612.16400](https://huggingface.co/papers/2612.16400) | 4 | 12-11 | B-MEM：用显式信念状态决定技能是否适用 | agent 记忆/技能 |
| 4 | [2612.13194](https://huggingface.co/papers/2612.13194) | 4 | 12-11 | TokenBrush：前馈式 Gaussian 头像风格化 | 3D |
| 5 | [2612.06803](https://huggingface.co/papers/2612.06803) | 4 | 12-10 | 变长视觉 token（VLVLM） | VLM 效率 |
| 6 | [2612.07307](https://huggingface.co/papers/2612.07307) | 2 | 12-11 | GoodCodeBench：测试全绿之后的可维护性评审 | 编码评测 |
| 7 | [2612.15931](https://huggingface.co/papers/2612.15931) | 2 | 12-11 | 怎么训练一个前沿 LLM-based ASR | 语音 |
| 8 | [2611.38678](https://huggingface.co/papers/2611.38678) | 2 | 12-11 | Causal Self Forcing：因果教师在加噪历史下打分 | 视频世界模型蒸馏 |
| 9 | [2612.13495](https://huggingface.co/papers/2612.13495) | 2 | 12-10 | 太阳活动指数预测里的有效提前量与分解泄漏 | 评测方法 |
| 10 | [2612.14114](https://huggingface.co/papers/2612.14114) | 1 | 12-11 | 递归自博弈里保住任务原则（RGSP） | 自我改进 |
| 11 | [2612.16508](https://huggingface.co/papers/2612.16508) | 1 | 12-11 | 把 flow 模型后训练写成表征分布匹配（FlowRDM） | 后训练 |
| 12 | [2612.17284](https://huggingface.co/papers/2612.17284) | 1 | 12-11 | 时间之箭测试可以靠视频编码伪影作弊 | 评测有效性 |
| 13 | [2612.16118](https://huggingface.co/papers/2612.16118) | 0 | 12-11 | 遥感变化描述的幻觉抑制（TrustCC） | 遥感 |
| 14 | [2612.11873](https://huggingface.co/papers/2612.11873) | 0 | 12-09 | 深度 RL 策略优化里的 EM 方法综述 | RL 综述 |
| 15 | [2612.07483](https://huggingface.co/papers/2612.07483) | 0 | 12-09 | GroundTeX：用带标签 PDF 生成文档解析训练数据 | 数据 |

#### 全文与配图来源

- GoodCodeBench：全文取自 HF `.md`（113 KB 真内容，不是 52,630 字节外壳）。
- 太阳活动：全文取自 HF `.md`（85 KB）；Figure 5 从 PDF 第 12 页渲染（arXiv HTML 只有 fig1 内嵌）。
- 本周五个下午增量 +23/+33/+16/+29/+12；周五两次 +22 / +12，「周五下午低」仍不能定。

剔除未入库：`2609.38492`（Machine-Checked Computational Group Theory in Lean 4，Dagli 组，理由见 Context）。

#### 落盘核验（照抄 `scripts/hf_digest_verify.py` 输出，原始落盘时）

- ① ids cited 16 not in window []（checked 12-11 17:56 UTC vs snapshot `~/fetch-cache/hf76`，5 buckets，mtime 12-11 17:42）
- ② References label↔title mismatches 5（TrustCC / SLICE / WM4VLA / FlowRDM / VLVLM，正文里刻意用的方法名短 label；References 表本身用全标题）
- ③ figs referenced 2 unresolved [] unreferenced []
- ④ table rows 15 upvote mismatches []（vs snapshot hf76，mtime 17:42）
- ⑤ 正文引用 16 个 id、不在 references.bib 里 1 ['2609.38492']（Dagli 组，刻意不入库）

入库 15/15（3457 → 3472，逐 id 后台）。第一批后台任务跑到 10 分钟上限被停在 11/15，剩下 4 篇第二批补完。`2612.07307`（GoodCodeBench）与 `2612.15931` 遇 arXiv 429 走了 OpenAlex fallback，`abstract` 为空，值得日后重取。

</details>
