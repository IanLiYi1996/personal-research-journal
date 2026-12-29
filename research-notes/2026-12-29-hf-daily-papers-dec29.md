# HF 每日论文 · 12 月 29 日（早上）：让现成推理模型的中间层多跑两遍，数学和代码都涨十几分

> 本份覆盖 12-28（周一）傍晚至 12-29（周二）早上新进入 Hugging Face Daily Papers 的 10 篇论文。

## 今天看什么

- **已经训好的推理模型，还能靠「重复使用中间层」继续变强。** [ReDAPT](https://huggingface.co/papers/2612.44397) 让每个 token 在中间层走三遍，再做两步微调。六个模型的竞赛数学平均涨 13.4 分，代码涨 19.3 分。代价是每个 token 的层计算量翻倍。**做后训练的人最值得读。**
- **小模型动手、大模型在后台盯着，电脑操作可以又快又不掉分。** [Real-Time Computer Use Agents（SpeedCUA）](https://huggingface.co/papers/2612.41976) 让 4B 模型负责点击，27B 模型异步给建议。在 OSWorld-Verified 上，它比单用 27B 快 2.14 倍，得分还高 3 分。但在实时任务上，它离 OpenAI Skydive 仍很远（35% 对 90%）。
- **机器人看对了地方，动作却没跟上。** [Contrastive Flow at Test-Time（ContrastFlow）](https://huggingface.co/papers/2612.27445) 不重新训练，只在推理时放大「看见目标」与「看不见目标」的动作差异。真机插线任务的成功率从 25% 升到 75%。
- **预测触觉的模型，可能只是在认手势。** [TouchOrPose](https://huggingface.co/papers/2612.44071) 找出手势几乎相同、用力不同的画面来考模型，并发现不看图、只查相似手势的简单方法就能追平其中一个模型。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [TerraWeld](https://huggingface.co/papers/2612.42213) | 先搭几何骨架、再逐个位置修补细节，把生成的全景图变成可漫游的三维场景 | 14 |
| 2 | [Contrastive Flow at Test-Time（ContrastFlow）](https://huggingface.co/papers/2612.27445) | 推理时遮住模型关注的区域作对比，让机器人动作更贴合眼前画面 | 5 |
| 3 | [Chronicle](https://huggingface.co/papers/2612.41890) | 为「前台实时对话、后台慢慢干活」的语音 agent 提供数据、训练和评测 | 5 |
| 4 | [Real-Time Computer Use Agents（SpeedCUA）](https://huggingface.co/papers/2612.41976) | 4B 执行、27B 异步监督，并用强化学习教两个模型配合 | 4 |
| 5 | [Team Agents for Multi-User Collaboration](https://huggingface.co/papers/2612.42483) | 综述：agent 服务多人团队时，信息、权限和责任怎么管 | 3 |
| 6 | [Code2World2Action](https://huggingface.co/papers/2612.42338) | 编程 agent 先在仿真里把任务做通，再把录像交给机器人照做 | 2 |
| 7 | [Product Error Networks](https://huggingface.co/papers/2612.40160) | 用神经网络修正美国雷达降雨数据的偏差，并给出不确定性 | 1 |
| 8 | [Unsupervised Joint Segmentation and Decipherment](https://huggingface.co/papers/2612.38874) | 不知道密钥、也不知道符号边界，仍能破译历史密信 | 0 |
| 9 | [ReDAPT](https://huggingface.co/papers/2612.44397) | 把训好的推理模型改成中间层循环三遍的模型，并教会它利用多出的计算 | 0 |
| 10 | [TouchOrPose](https://huggingface.co/papers/2612.44071) | 检查「看视频猜触觉」的模型究竟看出了力，还是只看出了手势 | 0 |

## 精读一：ReDAPT，把训好的推理模型改成循环模型（ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models，MIT / NVIDIA，▲ 0）

**一句话**：ReDAPT 让现成推理模型的中间层对每个 token 重复计算三遍，再用「先模仿、后蒸馏」两步训练教会它使用这些计算；六个模型在全部 34 组测试上都超过原模型，也超过同样训练但不循环的版本。

**它要解决什么问题**：推理模型变强，通常靠写更长的思考过程。另一条路是「循环 Transformer」：不多写字，而是让同一组层反复加工同一个 token。以往这类模型要从头预训练，或从未经后训练的基座改起，用不上现成推理模型已有的能力。直接给训好的模型加循环又会坏掉：Qwen3-8B 改成循环后只做蒸馏，数学准确率只有 1.46%。

**怎么做的**：

1. **改结构。** 前四分之一和后四分之一的层各走一遍，中间一半走三遍。三遍共用权重，只新增少量参数，用来决定每一遍该读取哪些前面的结果。
2. **先模仿（SFT，监督微调）。** 用 9.6 万条数学、代码和工具调用的示范解答训练，让模型适应「读自己上一遍的输出」。
3. **再蒸馏（OPD，on-policy distillation）。** 模型自己作答，由老师逐个 token 打分。这里的信号来自一对老师：同一模型后训练前后的概率差，代表「后训练学到了什么」。

![图 1：ReDAPT 的结构与两步训练](2026-12-29-hf-daily-papers-dec29/redapt-overview.png)
*这张图看什么：上半部分是结构变化，红色的中间层由一遍变三遍，权重共用。下半部分是两步训练，左边照着示范学，右边在自己的回答上向冻结的老师学。（原文 Figure 2）*

**结果**：下表是五项数学与代码测试的平均准确率。

| 训练方式 | Qwen3-1.7B | Qwen3-8B | Qwen3-30B-A3B |
|---|---|---|---|
| 原模型 | 31.8% | 57.3% | 63.1% |
| 不循环，只蒸馏 | 41.2% | 65.9% | 70.1% |
| 不循环，模仿 + 蒸馏 | 31.9% | 70.3% | 75.8% |
| 循环，只模仿 | 29.8% | 67.0% | 73.5% |
| **循环，模仿 + 蒸馏（ReDAPT）** | **47.0%** | **76.5%** | **81.1%** |

- **循环本身的贡献因任务而异。** 与「同样训练但不循环」相比，循环平均在数学上多给 9.1 分，约占总涨幅的三分之二。代码多 6.3 分，约三分之一；多轮工具调用多 3.2 分，不到五分之一。其余涨幅来自训练数据和蒸馏。
- **模仿这一步不能省。** 没有它，循环模型每多跑一遍反而更差：Qwen3-8B 跑一遍得 49%，跑三遍只剩 1.5%。有了它，模型变得必须跑满三遍才能答对。
- **三遍是甜点。** Qwen3-8B 跑两遍平均 75.7%，三遍 76.5%，四遍又回到 75.7%。
- **难题受益更多。** 在 30B 模型上，加循环后蒸馏给难题带来的提升从 7.8 分升到 14.5 分。

![图 2：四个模型在三类任务上的得分](2026-12-29-hf-daily-papers-dec29/redapt-results.png)
*这张图看什么：灰色是原模型，粉色是同样训练但不循环，深红是 ReDAPT。粉色到深红的差距才是循环本身的贡献；最右边的工具调用上，这个差距很小。（原文 Figure 1）*

**要打折扣的地方**：

- 循环模型每个 token 的层计算次数翻倍（Qwen3-8B 从 36 次到 72 次），每一遍还要各存一份解码缓存。我们读到的正文和附录里没有报告推理延迟或吞吐。
- 没有「同等算力」的对照。同样多花一倍计算，换成多采样几次或直接用更大的模型会怎样，论文没有回答。
- 平均涨幅受个别模型拉动。Ministral-3-8B 的 LiveCodeBench v6 从 29.6% 涨到 66.4%，但数学平均只涨约 2 分。
- 优势在长输出下才稳定：论文只说生成上限在 32K token 及以上时，三个受测模型都领先。
- 数学题总共 90 道，其中难题只有 26 道，难题上的结论样本偏小。

**对我们有什么用**：如果部署卡在显存装不下更大的权重，而不是卡在速度，这条路值得试。更通用的教训是：改了模型结构之后，先用示范数据让它适应，再做蒸馏或强化学习。评估时也应学它设「同样训练、不改结构」的对照，否则会把训练数据的功劳算给新结构。

## 精读二：SpeedCUA，小模型动手、大模型在后台监督（Real-Time Computer Use Agents with Asymmetric Self-Play，MIT，▲ 4）

**一句话**：SpeedCUA 让 4B 模型连续操作电脑，27B 模型在后台异步给计划、纠错、验收，必要时接管；经过配合训练后，它在 OSWorld-Verified 上比单用 27B 快 2.14 倍，得分 65.6% 对 62.6%。

**它要解决什么问题**：电脑操作 agent 每点一下都要等模型想完，但抢票、游戏这类场景不会等人。小模型反应快，却不会规划，出错也难以自救。常见做法是让大模型指挥小模型，可小模型每步都要停下来等指示，速度优势又没了。

**怎么做的**：

1. **分工。** 4B 负责鼠标、键盘和写代码。27B 有四种介入方式：开局给计划，途中观察并纠错，结束前验收，连续六次纠错仍不见效就亲自接管，最多操作八步。
2. **不互相等待。** 计划和观察都在后台进行，4B 照常操作；只有验收和接管会让它暂停。
3. **一起训练。** 先用示范轨迹教会两个角色，再做强化学习。每轮先固定 4B、更新 27B，再固定新的 27B、更新 4B，共两轮。两者共享同一个奖励：完成任务得分，步数越少加成越高。

![图 3：SpeedCUA 的分工与训练](2026-12-29-hf-daily-papers-dec29/speedcua-arch.png)
*这张图看什么：上半部分中，只有橙色的 4B 经常直接操作桌面，紫色的 27B 主要给建议，虚线表示偶尔接管。下半部分是轮流更新，火焰代表正在训练，雪花代表冻结。（原文 Figure 2）*

**结果**：

| 系统 | OSWorld-Verified 得分 / 用时 | OSWorld 2.0（更长的任务）得分 / 用时 |
|---|---|---|
| 只用 4B | 37.1% / 224 秒 | 3.2% / 1,354 秒 |
| 只用 27B | 62.6% / 313 秒 | 28.6% / 4,302 秒 |
| 两者搭配，只学示范 | 61.0% / 171 秒 | 15.5% / 3,053 秒 |
| **SpeedCUA** | **65.6% / 146 秒** | **26.5% / 2,569 秒** |
| EvoCUA-32B（专用模型） | 61.6% / 151 秒 | 4.0% / 2,612 秒 |
| Claude Sonnet 5 | 85.6% / 696 秒 | 34.0% / 4,901 秒 |

- **小模型单干反而更慢。** 4B 单独做 OSWorld-Verified 要 224 秒，比搭配后的 146 秒还长。每步快不等于整件事快，走弯路会把时间赔回去。
- **配合需要训练，任务越长越明显。** 在 OSWorld 2.0 上，强化学习把搭配的得分从 15.5% 提到 26.5%。只训练其中一个模型，最多到 19.3%。
- **最值钱的是途中纠错和接管。** 去掉纠错，两个测试各掉 7 分以上；去掉接管，长任务掉 8.6 分；去掉验收只掉约 2 分。

![图 4：OSWorld-Verified 上得分与用时的取舍](2026-12-29-hf-daily-papers-dec29/speedcua-tradeoff.png)
*这张图看什么：越靠左上越好。SpeedCUA 在同等速度的模型里得分最高，但右上方的闭源模型仍高出 12–20 分。（原文 Figure 3）*

**要打折扣的地方**：

- 论文正文说它在实时任务上超过了最强基线，自己的表却显示 OpenAI Skydive 得 90%，SpeedCUA 只有 35%。它胜过的是其余基线，其中专用模型全是 0 分。
- 实时测试只有 20 个任务。在其中 8 个游戏上，4B 单干得 37.5%，高于搭配后的 25.0%，说明监督有时会帮倒忙。
- OSWorld-Verified 子集只有 50 题，3 分的领先约等于 1.5 道题，论文没有给误差范围。
- 加速幅度不稳定：长任务上是 1.67 倍且少 2.1 分，在 Windows 测试上只有 1.17 倍。与 EvoCUA-32B 相比，用时只少 3%。
- 每个任务占用 4 张 H20 显卡。闭源模型走在线接口，用时还受服务端影响，不宜直接当作模型速度来比。

**对我们有什么用**：这套分工可以直接借到自己的 agent 里，不一定要训练：便宜模型连续执行，强模型异步检查，只在验收和接管时阻塞。但论文也提醒，不经过配合训练的搭配在长任务上远不如单用大模型（15.5% 对 28.6%）。上线前应同时测「只用小模型」和「只用大模型」两个对照。

## 其余论文

### 语音与多人协作 agent

- **[Chronicle](https://huggingface.co/papers/2612.41890)（厦门大学等）**：语音助手常拆成两半，前台模型负责实时对话，后台 agent 负责干活。论文建了 1,007 个沙盒测试，并用监督微调加强化学习训练前台模型，把开源模型 Gander 的单任务完成率从 38.5% 提到 54.7%，与多款闭源语音模型相当。多任务仍弱：成功率约 9%–12%，低于 GPT-Realtime-2.1 的 19.5%。对话仍是一问一答加合成语音，还不是真实的随时插话。
- **[Team Agents for Multi-User Collaboration](https://huggingface.co/papers/2612.42483)（综述）**：讨论一个 agent 同时服务多个人时的问题，例如谁批准了什么、私聊内容会不会漏到群里、检查和返工是否又压回给人。它把真人团队实验、单人实验和纯模拟的证据分开标注。正在做团队版 agent 的人可以拿来当问题清单。

### 机器人与触觉

- **[Contrastive Flow at Test-Time（ContrastFlow）](https://huggingface.co/papers/2612.27445)（UIUC 等）**：作者发现机器人模型的注意力常常已落在正确物体上，动作却仍沿用训练时的习惯。于是推理时多算一次「遮住这些区域」的预测，再放大两者之差。五个模型在真机上都有提升，且无需训练。仿真里的涨幅小得多，π0.5 在 LIBERO-PRO 上只从 26.9% 到 33.1%。
- **[Code2World2Action](https://huggingface.co/papers/2612.42338)**：先用一张带深度的照片搭出仿真场景，由编程 agent 反复改程序直到任务做成，再把仿真录像交给机器人模型照着做。七个没见过的任务平均成功率 61.6%，用真人示范视频则为 54.6%。真机上 30 次成功 24 次。仿真只支持刚体和铰接物体，布料和液体还不行。
- **[TouchOrPose](https://huggingface.co/papers/2612.44071)**：两个近期模型能在 70% 和 75% 的配对里判断出哪只手更用力，只看手势的模型是 55%，看起来确有进步。但换成动作捕捉得到的精确手势后，简单查找相似手势就胜过前者、追平后者。用这类模型给机器人生成触觉数据之前，值得先跑一遍它的检查工具。

### 三维生成与科学应用

- **[TerraWeld](https://huggingface.co/papers/2612.42213)（腾讯等）**：AI 生成的多张全景图彼此有出入，直接拼成三维会模糊。它先对齐深度得到骨架，再一次只修一个位置，修好并固定后才移到下一处。50 个场景上，画质和一致性指标都优于对比方法；测试只用了一种全景生成器，视角也离原图较近。
- **[Unsupervised Joint Segmentation and Decipherment](https://huggingface.co/papers/2612.38874)（Ram Ji Enterprises）**：历史密信常不分隔符号，以往工具要先切分再破译，一步切错就步步错。它把两件事一起推断，七份密信平均字符准确率 68.9%，最好的已有工具为 54.7%。它还从一封此前未破译的科西莫一世·德·美第奇书信中读出了通顺的意大利文，内容与史料吻合。如果符号已经切好，且一个符号只对应一个字母，老工具仍可能更好。
- **[Product Error Networks](https://huggingface.co/papers/2612.40160)（美国东北大学）**：雷达估雨在山区和覆盖盲区误差很大。它用神经网络估计每小时的偏差和不确定性，在美国西部把平均绝对误差降低 23.2%。目前只处理降雨，不含雪和冰雹。

## 本期观察

**给模型更多计算或更多帮手，不训练就用不上。** ReDAPT 直接给模型加循环，准确率跌到 1.5%；先用示范数据适应后才涨到 80%（均为 Qwen3-8B 的数学平均分）。SpeedCUA 的两个模型只学示范就搭班，长任务得分比 27B 单干还低 13 分；轮流训练后差距缩到 2 分。引入新结构时，应把「如何学会使用它」算进成本。

**「看到了」和「用上了」是两件事，要分别检查。** ContrastFlow 的出发点是，机器人的注意力已在正确物体上，动作却没有随之改变。TouchOrPose 问的是另一面：模型给出了合理的压力图，但其中多少来自画面，多少只是手势的惯例。两篇都靠「拿走一部分输入，看结果变不变」来回答，这个办法同样适合检查多模态问答和检索增强系统。

**前后台分工换来了响应速度，也有代价。** Chronicle 的数据里，后台强模型直接干活的单任务完成率是 78.0%；加一个文本前台后降到 60.4%，体验评分则从 2.95 升到 4.37。SpeedCUA 在长任务上也比单用大模型少 2.1 分。选择这种架构时，应同时报告完成率和等待时间。

## 留给后续的问题

1. 在推理算力相同的条件下，ReDAPT 与「多采样几次再投票」相比谁更好？
2. SpeedCUA 的监督者何时该少说话？4B 单干在游戏上更好，说明介入时机还有改进空间。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.42213](https://huggingface.co/papers/2612.42213) | TerraWeld: Persistent 3D Worlds from Imperfect Generated Views |
| [2612.27445](https://huggingface.co/papers/2612.27445) | Improving Generalist Policies via Contrastive Flow at Test-Time |
| [2612.41890](https://huggingface.co/papers/2612.41890) | Chronicle: A Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents |
| [2612.41976](https://huggingface.co/papers/2612.41976) | Real-Time Computer Use Agents with Asymmetric Self-Play |
| [2612.42483](https://huggingface.co/papers/2612.42483) | Team Agents for Multi-User Collaboration: Coordination Mechanisms and Governance |
| [2612.42338](https://huggingface.co/papers/2612.42338) | Code2World2Action: Code-Guided World Action Models |
| [2612.40160](https://huggingface.co/papers/2612.40160) | Product Error Networks: A Deep Learning Framework for Probabilistic Bias Correction of Radar Rainfall Errors across CONUS |
| [2612.38874](https://huggingface.co/papers/2612.38874) | Unsupervised Joint Segmentation and Decipherment of Substitution Ciphers |
| [2612.44397](https://huggingface.co/papers/2612.44397) | ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models |
| [2612.44071](https://huggingface.co/papers/2612.44071) | TouchOrPose: Auditing Whether Vision-to-Touch Models See Force or Only Hand Pose |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-29 07:57 UTC（`date -u`，周二），当日第一份。`runlog check` 只报本次运行自己的 start 行（hf in progress），没有漏跑，无需补跑。
- 抓取目录 `hf111/`（先在 `/tmp/hf111`，后复制到 `~/fetch-cache/hf111`；旧快照未动）。基线为 `hf110`（12-28 17:41 UTC）。本次取 12-15 至 12-29 共 15 个桶，未重取 12-14。

#### 桶读数

| 桶 | hf110 | hf111（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-15 … 12-18 | 48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | 0 | 0 |
| 12-21 … 12-25 | 36/54/56/42/42 | 同左 | 0 | 0 |
| 12-26、12-27 | 0 / 0 | 0 / 0 | 0 | 0 |
| 12-28 | 20 | 21 | 1 | 0 |
| 12-29 | 未取 | 9 | 9 | 0 |

窗口唯一 451 篇；与基线共有的 441 篇中 upvote 46 涨 / 0 跌，最大涨幅 2612.23279 +25。

#### 抓取前的预测（`hf111/PREDICTION.txt`，先于 `curl`）

| 预测 | 实测 | 结果 |
|---|---|---|
| A 在 15–40 篇 | 10 | 不成立（偏少） |
| 全部来自 12-28 回填与 12-29 桶 | 是（1 + 9） | 成立 |
| B = A | 10 = 10 | 成立 |
| 新论文最高 ▲ < 60 | 14 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf110` 新出现的 id | 10 |
| B | 窗口内没被任何 `research-notes/*hf-daily*.md` 引用过的 id | 10，与 A 相同 |

- 精读：2612.44397、2612.41976 的 `huggingface.co/papers/{ID}.md` 为真全文，读了正文与主要附录；该格式丢失表格，数字取自 arXiv HTML 的表格。其余 8 篇依据摘要，并查了全文中的部分结果表与局限章节。
- 配图：ReDAPT Figure 1、2 与 SpeedCUA Figure 3 从 arXiv PDF 用 pymupdf 按区域渲染；SpeedCUA Figure 2 为 HTML 原图。
- ReDAPT「循环贡献占比」由原文平均值相除得到（9.1/13.4、6.3/19.3、3.2/17.1）。
- 入库：10 个 id 后台逐个跑 `add_paper.py`，9 个首次成功；2612.40160 遇两次超时和一次 429 后由脚本自动恢复。库 4005→4015 条。
- 核验（`hf_digest_verify.py`；首次运行②报 5 处，因链接文字只写了 SpeedCUA、ContrastFlow 简称，改为含原题的写法；⑤报 4 篇，因当时入库未跑完；11 个 id 含本记录提到的 2612.23279）：

```
① ids cited 11 not in window []   [checked 12-29 08:04 UTC vs snapshot ~/fetch-cache/hf111 (15 buckets, mtime 12-29 08:02–12-29 08:02 UTC)]
② References label↔title mismatches 0
③ figs referenced 4 unresolved [] unreferenced []
④ table rows 10 upvote mismatches []   [vs snapshot ~/fetch-cache/hf111 (15 buckets, mtime 12-29 08:02–12-29 08:02 UTC)]
⑤ 正文引用 11 个 id、不在 references.bib 里 0 []
```

</details>
