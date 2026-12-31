# HF 每日论文 · 12 月 31 日（早班）：让 agent 交出能用的音视频成品，最强的也只有 62 分

> 本份覆盖 12-30（周三）晚间到 12-31（周四）早上新进入 Hugging Face Daily Papers 的 33 篇论文。

## 今天看什么

- **agent 做音视频活，离交付还差一截。** [OmniALE（Omni Agents' Last Exam）](https://huggingface.co/papers/2612.48994) 出了 88 个真实工作任务，例如给无声片段配音效、重建 3D 场景。17 套配置里最好的平均 62.34 分（满分 100）。拿零分的运行中，七成是没交出合格文件，或没过硬性检查。**做长任务 agent 评测的人最值得读。**
- **「循环模型想得更短」，功劳不在循环。** [Does Looping Really Reduce CoT Length](https://huggingface.co/papers/2612.45939) 把计算量严格拉平后发现，重复使用同一组参数既没提高准确率，也没缩短思维链。真正起作用的是每个 token 多算了几遍。
- **NVIDIA 放出可调循环次数的 4B 模型。** [Dory2.0](https://huggingface.co/papers/2612.47240) 循环一次平均 43.3 分，循环四次 58.6 分，追平参数量约 9 倍的 Qwen3.6 35B-A3B，输出还短了 44%。它和上一篇正好可以对照着看。
- **每条引用都对，拼出来的事件却是假的。** [MnemBound](https://huggingface.co/papers/2612.46914) 测试多客户共用的 agent 记忆。只要不同客户的片段同时进入上下文，模型在 99.1% 的回答里把它们拼成了一件没发生过的事。
- **机器人今天最热的一篇，靠仿真示范教会 9B 模型记忆和推理。** [WoRV-0](https://huggingface.co/papers/2612.47164) 只用 401 个 H200 GPU 小时训练，在考记忆的 RoboMME 上成功率 93.1%，略高于 GPT-6 Astra 零样本的 92.1%。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [WoRV-0](https://huggingface.co/papers/2612.47164) | 用仿真示范训练 9B 模型，让机器人会记、会推理、会动手 | 67 |
| 2 | [OmniALE（Omni Agents' Last Exam）](https://huggingface.co/papers/2612.48994) | 88 个专业音视频任务，考 agent 能否交出可用成品 | 52 |
| 3 | [PreciseGen](https://huggingface.co/papers/2612.47191) | 先规划每个物体的方框，再按框生成或编辑图片 | 34 |
| 4 | [LYNIC（Learning the dynamics of clinical trajectories）](https://huggingface.co/papers/2612.47620) | 用 209 万次住院记录学习病程走向的医疗模型 | 33 |
| 5 | [Reelvolve](https://huggingface.co/papers/2612.45391) | 用 3D 代码指导视频生成的 agent，自己做实验改流程 | 32 |
| 6 | [DesignX](https://huggingface.co/papers/2612.43775) | 推荐模板来做设计，并把位图拆成可编辑图层 | 29 |
| 7 | [VisualFD-27k](https://huggingface.co/papers/2612.46430) | 2.7 万小时边看边听边说的对话数据 | 22 |
| 8 | [SketchInbetween（Generative Line-Art Inbetweening）](https://huggingface.co/papers/2612.47616) | 给手绘线稿动画自动补中间帧 | 16 |
| 9 | [Does Looping Really Reduce CoT Length](https://huggingface.co/papers/2612.45939) | 拆开「共享参数」和「多算几遍」，看谁让模型更准更短 | 15 |
| 10 | [SkyCUA](https://huggingface.co/papers/2612.48821) | 电脑操作 agent 平时直接点，难的步骤才停下来想 | 13 |
| 11 | [WorldBind](https://huggingface.co/papers/2612.47186) | 给视频世界模型加空间记忆，走回原处景物不变样 | 11 |
| 12 | [VisionCoder](https://huggingface.co/papers/2612.48731) | 让模型把视频里的物体写成可运行的仿真程序，学物理 | 10 |
| 13 | [StreamingR2V](https://huggingface.co/papers/2612.46912) | 生成长视频途中，可随时加入或移除指定人物 | 8 |
| 14 | [GoodRUA](https://huggingface.co/papers/2612.44628) | 少跑无用的练习，机器人 agent 强化学习提速 2.42 倍 | 8 |
| 15 | [OCR Without Neural Nets](https://huggingface.co/papers/2612.47867) | 不用神经网络、只靠字体做文字识别，每步可追查 | 7 |
| 16 | [CineLong](https://huggingface.co/papers/2612.48799) | 用长短期记忆生成多镜头、带声音的长视频 | 7 |
| 17 | [InMem](https://huggingface.co/papers/2612.28931) | 用模型自身的内部信号决定流式视频该记住什么 | 6 |
| 18 | [Dory2.0 4B](https://huggingface.co/papers/2612.47240) | 循环 1–4 次可调的小模型，多循环时给少循环当老师 | 6 |
| 19 | [Multi-Turn FlowBalance](https://huggingface.co/papers/2612.48151) | 用整局成败训练多轮 agent，替代常用的 GRPO | 5 |
| 20 | [GeoExperts](https://huggingface.co/papers/2612.41775) | 不查地图库，直接把地址变成经纬度 | 5 |
| 21 | [Astreon](https://huggingface.co/papers/2612.45362) | 适应不同望远镜波段的天文图像模型 | 4 |
| 22 | [PanoExchange](https://huggingface.co/papers/2612.47118) | 用一张共享全景图，让多个 agent 看到同一个世界 | 4 |
| 23 | [WEAVE](https://huggingface.co/papers/2612.31360) | 参考同一场景的其他照片，补全图中缺失部分 | 3 |
| 24 | [TOWER](https://huggingface.co/papers/2612.47800) | 用叠叠乐积木考双臂机器人的长任务 | 3 |
| 25 | [WeaveWAM](https://huggingface.co/papers/2612.48085) | 只用公开的人类和机器人视频训练约 31B 机器人模型 | 2 |
| 26 | [CATI / MISA（Improving Audio Grounding）](https://huggingface.co/papers/2612.44220) | 改动声音造反例，逼分割模型真正去听 | 2 |
| 27 | [Instant-RUA](https://huggingface.co/papers/2612.46283) | 机器人复用以前成功的程序，少做重复推理 | 1 |
| 28 | [DECAF](https://huggingface.co/papers/2612.47551) | 给 agent 一笔总预算，决定何时规划、执行和重新规划 | 1 |
| 29 | [BlenderWorks](https://huggingface.co/papers/2612.43824) | 用 505 项检查考 agent 能否做真实 3D 工程 | 1 |
| 30 | [MoganOCR-TR](https://huggingface.co/papers/2612.41708) | 2B 土耳其语文档识别模型和配套基准 | 0 |
| 31 | [MnemBound](https://huggingface.co/papers/2612.46914) | 测共用记忆会不会把不同客户的片段拼成假事件 | 0 |
| 32 | [SMSP（Soft-Matte Sky Purification）](https://huggingface.co/papers/2612.46857) | 去掉 AI 图片天空里的斑块，不伤树冠边缘 | 0 |
| 33 | [PAMPA](https://huggingface.co/papers/2612.48898) | 1.18 亿条带地理位置的多语言地表描述 | 0 |

## 精读一：OmniALE，agent 能不能交出专业音视频成品（Omni Agents' Last Exam，南京大学 NJU-LINK Lab、阿里巴巴，▲ 52）

**一句话**：OmniALE 用 88 个必须同时用到声音和画面的长任务测 17 套「模型 + 执行框架」配置，最好的平均 62.34 分，低分组大量倒在交付环节。

**它要解决什么问题**：现有音视频评测大多是看完视频回答问题。真实工作要的却是文件：音效师交分轨和工程文件，字幕组交对好时间的字幕。

举个例子，给一段 90 秒的无声画面配音效。agent 要看出 53 个动作各发生在何时，找到合适的声音，对齐、混音，最后交出能重新打开的工程。前面看错一步，后面全跟着错。

**怎么做的**：

1. **从行业里收题。** 作者向专业人士收集了 250 个工作流程，筛成 88 题，分属 8 个领域。包括音频后期、本地化、音乐、3D 动画和影像取证等。
2. **统一工作环境。** 每次运行都在同一个 GPU 容器里，限时 5 小时。里面有 Blender、REAPER 等专业软件，还有 24 个本地专用模型，负责语音识别、声源分离等。
3. **分三层打分。** 第一层是硬性检查：文件齐不齐，工程能不能重新渲染出同样的结果，不过就是零分。第二层用程序算时间偏差等指标。第三层由 Gemini Helium 按清单评判听感和观感。

![图 1：运行环境与三层打分](2026-12-31-hf-daily-papers-dec31/omniale-env.png)
*这张图看什么：左边是 agent 的工作间，右边是打分流程。例子里的配音任务过了硬性检查，但脚步声只对上一小段，整体混音得零分，总分 49.41。（原文 Figure 4）*

**结果**（三轮平均，满分 100；token 是每次运行的平均总用量）：

| 配置 | 平均分 | 每次 token | 工具调用次数 |
|---|---|---|---|
| Claude Opus 5.6（Claude Code） | 62.34 | 3,712 万 | 589 |
| GPT-6.3 Astra（Codex） | 59.30 | 2,398 万 | 254 |
| GPT-6.2 Sol（Codex） | 46.14 | 1,739 万 | 94 |
| GPT-6.2 Sol（OpenCode） | 45.55 | 2,086 万 | 739 |
| MiniMax M4（OpenCode） | 28.77 | 4,050 万 | 375 |

- **中间有一道断层。** 前九名都在 40 分以上，后八名都不到 30 分。后者贡献了 292 个零分里的 266 个。
- **零分多半不是内容差，而是没交好。** 38.0% 是文件缺失或无效，32.5% 没过重新渲染等硬性检查。只有 29.5% 是过了检查但内容不得分。
- **多花钱不等于多得分。** DeepSeek-V4.1-Flash 每次用 4,224 万 token，只得 23.84 分。同一个 GPT-6.2 Sol 换到 OpenCode，工具调用多了近 7 倍，分数几乎不变。
- **派子 agent 帮忙，回报很小。** 同一配置、同一题比较，派子 agent 的运行多用 1.47 倍 token，只多得 1.37 分。
- **原生能听声音，也不保证领先。** 榜首只能看图、不能直接听，靠频谱图和专用模型绕过去。

![图 2：零分从哪里来](2026-12-31-hf-daily-papers-dec31/omniale-zero.png)
*这张图看什么：红色是文件缺失或无效，黄色是没过硬性检查，蓝色是内容不得分。虚线左边九套配置几乎没有零分，右边八套明显增多。（原文 Figure 6）*

![图 3：各领域得分与 token 用量](2026-12-31-hf-daily-papers-dec31/omniale-domain.png)
*这张图看什么：左图中音频后期和企业网页两类，没有一家到 60 分；3D 动画的高低差距最大。右图越靠左上越划算，右下角是花得多、得分低的配置。（原文 Figure 5）*

再看主要错误类型：总体上「看错或听错」占比最高，为 31.3%。前九名主要卡在感知，后八名主要卡在规划。榜首则最常卡在最后的检查和交付。

**要打折扣的地方**：

- 模型和执行框架没有完全拆开。前九名里八套用自家框架，后八名里七套用 OpenCode，所以断层不能全算在模型头上。
- 第三层裁判是 Gemini Helium，而 Gemini 也参赛。88 题里有 33 题完全不用模型裁判，其余多少受它影响。
- 自动打分并不省心。作者事后纠正了 171 个误判的零分，原因包括 PDF 解析库的缺陷和文件路径不一致。
- 错误归因由模型辅助标注，每次运行只选一个主因，比例宜看大概。
- 本文由 Claude Opus 5.6 撰写，它正是榜首，读者可自行对照原文。

**对我们有什么用**：三层打分可以直接借到别的长任务评测里，例如让 agent 交研报或表格模型。先检查文件能否打开、公式能否重算，再算指标，最后才请模型评质量。另外，零分要人工抽查，先排除打分程序自己的错。

## 精读二：循环真的能让模型想得更短吗？（Does Looping Really Reduce Chain-of-Thought Length in Reasoning LLMs?，上海人工智能实验室等，▲ 15）

**一句话**：作者在六个开源模型上把每个 token 的计算量拉平，发现共享参数本身不带来更高准确率或更短的思维链，好处来自多出来的计算。

**它要解决什么问题**：循环模型（looped LLM）会让每个 token 反复经过同一组层，相当于不加参数却把网络加深。GLM-5.4 等近期模型报告说，加了循环后答得更准，输出还更短。

很多人因此猜测：反复使用同一组参数，让模型把推理「想在心里」，不用写出来。可循环同时改了两件事：**参数共享了，计算也变多了**。功劳归谁，以前没有拆开过。

**怎么做的**：

1. **把循环摊开。** 拿一个现成的循环模型，把每一遍用的层各复制一份，之后各自训练。两个版本计算量相同，起点输出也一样，唯一差别是参数还共不共享。
2. **给普通模型加深。** 对 Qwen3-4B 和 Qwen3.5-2B 做三个版本：原样、中间层循环、中间层复制后各自训练。
3. **同样的训练，同样的考试。** 全部用 13,324 条长推理数据做监督微调，再考五套数学竞赛题和 GPQA 科学题。每个模型生成 8,720 份答案。

![图 4：两组对照实验](2026-12-31-hf-daily-papers-dec31/loop-protocol.png)
*这张图看什么：橙色框是反复使用同一组参数，蓝色框是每遍各有一组参数。(a) 组两边计算量相同；(b) 组多了一个只算一遍的原模型。（原文 Figure 2）*

**结果**（六套题平均；长度单位是 token）：

| 底座 | 只算一遍 | 循环，共享参数 | 同样计算量，不共享 |
|---|---|---|---|
| Qwen3-4B | 23.4%，25,548 | 30.2%，24,886 | 37.4%，23,881 |
| Qwen3.5-2B（LoopRes 改法） | 25.4%，25,815 | 36.2%，23,918 | 39.6%，23,678 |
| Ouro-2.6B（原生循环） | 无 | 43.7%，22,848 | 47.9%，22,410 |
| Nanbeige4.2-3B（原生循环） | 无 | 61.5%，18,730 | 63.5%，18,694 |

- **计算量相同时，不共享参数的版本七战全胜。** 准确率高 1.9–7.2 个百分点，平均输出也都更短，不过有的只短 36 个 token。
- **循环仍然比不循环好。** 几乎不加参数，准确率就提高 2.8–10.9 个百分点。它的价值是省显存。
- **输出变短，主要因为答错的少了。** 答对平均用 1.15–1.44 万 token。答错平均约 3 万，因为八成以上一直写到 3.2 万的上限。错题变对题，平均长度自然下降，这部分占缩短量的 61.8–91.9%。
- **真正「同一题写得更短」也有，但较小。** 只看两边都答对且正常结束的题，循环比原模型短 7.7–19.0%。

![图 5：准确率与输出长度](2026-12-31-hf-daily-papers-dec31/loop-pareto.png)
*这张图看什么：越靠左上越好。方块是只算一遍，圆点是循环，星星是同样计算量但不共享参数。每一组的星星都在圆点左上方。（原文 Figure 1）*

![图 6：缩短的长度从哪里来](2026-12-31-hf-daily-papers-dec31/loop-decomp.png)
*这张图看什么：蓝柱是平均长度的总变化，旁边的彩柱是拆解。红色代表对错发生翻转的题，占了大头；绿色是两边都答对的题。（原文 Figure 3）*

**要打折扣的地方**：

- 只测了监督微调之后的模型。经过强化学习后结论是否还成立，作者没有测。
- 所有对照都从现成模型出发，不能说明从零预训练时共享参数有没有好处。
- 不共享的版本参数多 1.27–3.77 倍。它更准，也更占显存。
- 每个版本只用一个随机种子训练。Nanbeige 上长度只差 36 个 token，不宜当成明确优势。
- 平均长度受 3.2 万上限影响：放宽上限后，错题贡献的缩短量可能会变。

**对我们有什么用**：看到「输出短了 X%」时，先问是同一道题写得更短，还是错题少了。最简单的办法是只比较两边都答对的题。选型时也别把「输出变短」直接当成省钱：循环让每个 token 更贵，要算总计算量。

## 其余论文

### 语言模型与 agent

- **[Dory2.0 4B](https://huggingface.co/papers/2612.47240)（NVIDIA）**：同一个模型可选循环 1–4 次。训练后期让多循环的自己教少循环的自己，单循环平均分从 38.5 升到 43.3。循环两次时，13 项基准里有 10 项的单题解决成本估算低于循环一次。它没有设「同计算量、不共享参数」的对照，所以与精读二并不矛盾。权重已公开，值得试用。
- **[MnemBound](https://huggingface.co/papers/2612.46914)**：只取同一客户的片段时，2,400 次回答无一出错；混入其他客户后，2,400 次里错了 2,378 次。提醒模型谨慎也没用。这个比例的前提是片段已经混在一起，数据也是合成的。做共用知识库的团队应在检索层就按客户隔离。
- **[DECAF](https://huggingface.co/papers/2612.47551)（Amazon）**：先留出执行的钱，再决定花多少去规划。五个基准上花费都更低，四个成功率上升、一个持平。回放 100 个决策点发现，在它认为该重新规划的地方重做，成功率升 12 个百分点；在它认为该继续的地方重做，只升 1 个。作者提醒成功率的提升幅度较小，应谨慎看待。
- **[Multi-Turn FlowBalance](https://huggingface.co/papers/2612.48151)（腾讯混元）**：只给 agent 自己的动作打分，不把环境返回的内容算进去。只用最终成败的版本比 GRPO（一种常用的强化学习方法）在 ALFWorld 上最多高 4.69 个百分点，在 AppWorld 上最多高 5.91 个。
- **[SkyCUA](https://huggingface.co/papers/2612.48821)**：把「想清楚再点」的内部状态蒸馏给快速模式，一次前向计算就能点击。八组多步任务对比里，模型耗时全部下降，六组得分提高。WebGames-22 上仍是原来的逐步推理更好。
- **[GeoExperts](https://huggingface.co/papers/2612.41775)**：按地址体系把世界分区，每区训练一个轻量适配器。结构化地址的误差中位数从 49.85 公里降到 1.44 公里。在 5 公里精度上接近商用接口，更宽的范围上则超过它们。

### 多模态理解与文档识别

- **[BlenderWorks](https://huggingface.co/papers/2612.43824)**：67 个任务来自工程图纸、手册和专利。GPT-6.2 Sol 以 81.4% 领先，但完全做对的任务不到一半。它和 OmniALE 一样强调：渲染图好看，不代表文件能用。
- **[VisualFD-27k](https://huggingface.co/papers/2612.46430)**：用 30 万个真实视频合成近 60 万段对话，其中包含看到画面变化后打断或改口。用它微调 MiniCPM-o 4.5 后，跟上用户意图变化的比例从 70% 升到 81%。边说边改口的成功率仍只有 15.31%。
- **[InMem](https://huggingface.co/papers/2612.28931)（小米）**：不训练、不加检索模型，靠模型内部状态切分视频事件，再按对答案的贡献挑片段重看。在两个流式视频基准上，准确率是参评免训练方法中最高的。
- **[OCR Without Neural Nets](https://huggingface.co/papers/2612.47867)（复旦大学）**：35 项任务里有 16 项胜过 Tesseract，但总体仍落后。看点是每次识别都能追溯到图像依据，适合当教学材料。
- **[MoganOCR-TR](https://huggingface.co/papers/2612.41708)**：微调后得分从 51.0 升到 89.9，在 18 个模型里排第四。论文还指出，约 41% 的土耳其字符错误会变成另一个合法单词，拼写检查查不出来。
- **[CATI / MISA（Improving Audio Grounding）](https://huggingface.co/papers/2612.44220)**：视频分割模型常靠画面和文字猜答案，不真正听声音。作者改变音量、重新配对描述来造训练样本，提升了依赖声音的题目。

### 机器人

- **[WoRV-0](https://huggingface.co/papers/2612.47164)**：示范数据不只记录动作，还记录专家何时看到线索、记住了什么。短板也很清楚：在 Mind2Act World 上，单考推理得 56.7，单考动作得 43.0，两者合起来只有 17.7。
- **[GoodRUA](https://huggingface.co/papers/2612.44628)（西安交通大学）**：练习全部成功或全部失败时，模型学不到东西。它把练习次数分给有成有败的场景，有用的练习组从 17.9% 增至 51.0%。
- **[Instant-RUA](https://huggingface.co/papers/2612.46283)**：能复用旧程序就不再调用语言模型。六套仿真任务合计提速 8.44 倍，成功率从 82.6% 升到 95.9%。
- **[TOWER](https://huggingface.co/papers/2612.47800)（北京大学）**：叠叠乐每抽一块都会影响后续步骤。只看成败时得零分的策略，其实完成了 11.9–77.5% 的进度，说明长任务需要过程分。
- **[WeaveWAM](https://huggingface.co/papers/2612.48085)**：训练用了 6 万多小时第一人称视频。它在 RoboTwin 2.0 上得 96.37%，但在更难的 RoboDojo 上只有 28.53%。
- **[VisionCoder](https://huggingface.co/papers/2612.48731)**：只训练重建单个物体，空间问答就在两个基准上提高 3.4 和 2.5 个百分点，机器人操作最多提高 5.2 个百分点。

### 图像、视频与世界模型

- **[PreciseGen](https://huggingface.co/papers/2612.47191)（Adobe Research）**：让每个物体的描述只影响自己方框里的区域，再对框边缘做细调。这两项设计都不增加可训练参数，并附带 36 万条数据。
- **[Reelvolve](https://huggingface.co/papers/2612.45391)（腾讯）**：agent 根据实验结果改自己的提示、工具和流程，底层模型不动。总分比初始版本高 7.1%（MiniMax H3）和 6.0%（Seedance 2.5）。
- **[DesignX](https://huggingface.co/papers/2612.43775)（香港中文大学）**：把位图拆成六类可编辑元素，简单图形直接写成代码，并会记住用户偏好。
- **[WorldBind](https://huggingface.co/papers/2612.47186)（腾讯 ARC Lab）**：只在多个视角一致时才更新三维结构，外观则以较早的可信画面为准，减少来回走动后的走样。
- **[PanoExchange](https://huggingface.co/papers/2612.47118)**：同时生成共享全景视频和各 agent 的视角，两边互相交换信息，使重叠区域更一致。
- **[StreamingR2V](https://huggingface.co/papers/2612.46912)**：解决新人物入场时被旧画面「盖住」的问题。摘要称多项指标达到或超过领先商用模型。
- **[CineLong](https://huggingface.co/papers/2612.48799)**：公布约 71 万条、共约 2 万小时的长视频数据，并用 agent 从已生成片段里挑选有用的画面和声音作参考。
- **[SketchInbetween（Generative Line-Art Inbetweening）](https://huggingface.co/papers/2612.47616)**：在自建合成基准上，线条误差（Chamfer 距离）比次优方法低 61%。
- **[WEAVE](https://huggingface.co/papers/2612.31360)**：参考照片数量不限，也不用为每个场景单独训练，在 RealBench 上超过了需要逐场景微调的方法。
- **[SMSP（Soft-Matte Sky Purification）](https://huggingface.co/papers/2612.46857)**：免训练的后处理方法，平坦区域误差减少 69.2%，边缘保留 99.86%。对照实验只有三个场景，而且可能抹掉云的纹理。

### 医疗与科学数据

- **[LYNIC（Learning the dynamics of clinical trajectories）](https://huggingface.co/papers/2612.47620)**：学习 5.06 亿条临床事件，预测下一件事何时发生、是什么。模型冻结后，在两个医院队列的 606 项任务上做了测试，还能按文字条件找相似患者。
- **[Astreon](https://huggingface.co/papers/2612.45362)**：每个波段单独编码，再互相参考，因此缺波段也能用。只有 r 波段时，星系分类准确率约 74%，对比模型 AION-1 Base 为 61.4%。
- **[PAMPA](https://huggingface.co/papers/2612.48898)（法国 Inria）**：包含 88 种语言的 9,990 万条句子和 1,780 万条照片描述。实验发现，翻译成英文几乎不影响效果。

## 本期观察

**「看起来做完了」和「能用」要分开测。** OmniALE 会重新渲染工程，对不上就给零分。BlenderWorks 用程序逐项检查尺寸和运动，最强模型完全做对的任务仍不到一半。MnemBound 更极端：每条引用都真实，结论却是假的。三篇都说明，只看成品外观或引用是否存在，会高估 agent。

**同一个好结果，可能有不同的原因。** 循环模型输出变短，大部分是因为错题变少，而不是每题想得更精炼。Dory2.0 也报告了输出缩短 44%，但没有拆开这两种原因。读这类数字时，应找一找「两边都答对的题」上的比较。

**省钱的关键是知道何时不必多做。** DECAF 只在进展明显落后时重新规划，Instant-RUA 能复用就不推理，SkyCUA 只在难的步骤停下来想。OmniALE 则给出反面例子：派子 agent 多花 1.47 倍 token，只换来 1.37 分。

## 留给后续的问题

1. 经过强化学习之后，共享参数和不共享参数的差距会扩大还是消失？
2. OmniALE 里后八名若换上各自更合适的执行框架，那道断层会缩小多少？
3. 共用记忆系统在真实业务里，有多常把不同客户的片段一起取出来？MnemBound 只测了两种单次检索，结果差别很大。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.47164](https://huggingface.co/papers/2612.47164) | WoRV-0: Native Robot Control with Memory and Reasoning from Simulated Demonstrations |
| [2612.48994](https://huggingface.co/papers/2612.48994) | Omni Agents' Last Exam |
| [2612.47191](https://huggingface.co/papers/2612.47191) | PreciseGen: Enabling Precise Image Generation and Editing in Unified Multimodal Models |
| [2612.47620](https://huggingface.co/papers/2612.47620) | Learning the dynamics of clinical trajectories during hospitalization |
| [2612.45391](https://huggingface.co/papers/2612.45391) | Reelvolve: Recursively Self-Evolving Code-Video Agents |
| [2612.43775](https://huggingface.co/papers/2612.43775) | DesignX: Coding and Generation for Recommendation-Based Visual Design |
| [2612.46430](https://huggingface.co/papers/2612.46430) | VisualFD-27k: Building 27k-Hour Audio-Visual Full-Duplex Dialogue with Streaming Causal Vision-Speech Rollout |
| [2612.47616](https://huggingface.co/papers/2612.47616) | Learning Motion Correspondence for Generative Line-Art Inbetweening |
| [2612.45939](https://huggingface.co/papers/2612.45939) | Does Looping Really Reduce Chain-of-Thought Length in Reasoning LLMs? |
| [2612.48821](https://huggingface.co/papers/2612.48821) | SkyCUA: Towards Real-Time Computer-Use Agents |
| [2612.47186](https://huggingface.co/papers/2612.47186) | WorldBind: Surfel-Anchored Memory for Persistent World Generation |
| [2612.48731](https://huggingface.co/papers/2612.48731) | VisionCoder: Reinforcing Physical Understanding by Reconstructing the World as Executable Code |
| [2612.46912](https://huggingface.co/papers/2612.46912) | StreamingR2V: Towards Long and Interactive Reference-to-Video Generation |
| [2612.44628](https://huggingface.co/papers/2612.44628) | GoodRUA: A Practical Recipe for Efficient Post-Training of Robot-Use Agents |
| [2612.47867](https://huggingface.co/papers/2612.47867) | OCR Without Neural Nets |
| [2612.48799](https://huggingface.co/papers/2612.48799) | CineLong: Consistent Long-Horizon Multi-Shot Audio-Visual Generation |
| [2612.28931](https://huggingface.co/papers/2612.28931) | InMem: Your VLM Already Knows What to Remember in Streaming Video |
| [2612.47240](https://huggingface.co/papers/2612.47240) | Dory2.0 4B: A Looped Language Model That Teaches Itself |
| [2612.48151](https://huggingface.co/papers/2612.48151) | Multi-Turn FlowBalance: Outcome-Grounded Self-Improvement for Interactive Agents |
| [2612.41775](https://huggingface.co/papers/2612.41775) | GeoExperts: Scaling Global Geocoding with Region-Aware LoRA Experts |
| [2612.45362](https://huggingface.co/papers/2612.45362) | Astreon: Sensor-Agnostic Self-Supervised Learning for Multi-Band Astronomical Imaging |
| [2612.47118](https://huggingface.co/papers/2612.47118) | PanoExchange: Consistent Multi-Agent World Modeling with a Shared Panoramic State |
| [2612.31360](https://huggingface.co/papers/2612.31360) | WEAVE: Warp Every Angle via 3D Geometry for Reference-Guided Image Completion |
| [2612.47800](https://huggingface.co/papers/2612.47800) | TOWER: A Physically Grounded Benchmark for Contact-Rich, Long-Horizon Bimanual Manipulation |
| [2612.48085](https://huggingface.co/papers/2612.48085) | WeaveWAM: Weaving Public Human and Robotic Data into a Causal World Action Model |
| [2612.44220](https://huggingface.co/papers/2612.44220) | Improving Audio Grounding in Referring Audio-Visual Segmentation via Counterfactual Audio-Text Intervention |
| [2612.46283](https://huggingface.co/papers/2612.46283) | Instant-RUA: Less Reasoning through Skill and Program Reuse |
| [2612.47551](https://huggingface.co/papers/2612.47551) | DECAF: Cost-based Dynamic Agentic Planning under Budget Constraints |
| [2612.43824](https://huggingface.co/papers/2612.43824) | BlenderWorks: Can Multimodal Agents Do Real Work in Blender? |
| [2612.41708](https://huggingface.co/papers/2612.41708) | MoganOCR-TR and TurkishOCR-Bench: A Vision-Language OCR Model and a Page-Level Benchmark for Turkish Document Parsing |
| [2612.46914](https://huggingface.co/papers/2612.46914) | MnemBound: Fragment-Faithful, Event-False Recall in Multi-Tenant Agent Memory |
| [2612.46857](https://huggingface.co/papers/2612.46857) | Soft-Matte Sky Purification for Low-Frequency Mottling in AI-Generated Images |
| [2612.48898](https://huggingface.co/papers/2612.48898) | PAMPA: Photos And Multilingual Polygon Annotations |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-31 07:57 UTC（`date -u`，周四），为当日第一份。`runlog check` 只报本次 hf 的 start 尚无 done，没有历史空缺。
- 抓取目录 `hf115/`（先在 `/tmp/hf115`，后复制到 `~/fetch-cache/hf115`；旧快照未动）。基线为 `hf114`（12-30 17:44 UTC）。本次取 12-16 至 12-31 共 16 个桶。

#### 桶读数

| 桶 | hf114 | hf115（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-16 … 12-18 | 39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | 0 | 0 |
| 12-21 … 12-25 | 36/54/56/42/42 | 同左 | 0 | 0 |
| 12-26、12-27 | 0 / 0 | 0 / 0 | 0 | 0 |
| 12-28、12-29 | 21 / 36 | 同左 | 0 | 0 |
| 12-30 | 35 | 40 | 5 | 0 |
| 12-31 | 未取 | 28 | 28 | 0 |

窗口唯一 498 篇；与基线共有的 465 篇中 upvote 50 涨 / 0 跌，最大涨幅 2612.45408 +258。

#### 抓取前的预测（`PREDICTION.txt`，先于 `curl`）

| 预测 | 实测 | 结果 |
|---|---|---|
| A 在 10–35 篇 | 33 | 成立 |
| 12-29 及更早桶新增 ≤3 篇 | 0 | 成立 |
| A = B | 33 = 33 | 成立 |

- 去重：A（相对 `hf114` 新出现）33；B（窗口内没被任何 `research-notes/*hf-daily*` 引用过）33；两者相同。
- 精读两篇读的是 arXiv HTML（保留 `alttext`）的正文，附录只读了一部分；2612.48994 的 `.md` 是 HTML 页面外壳，未采用。其余 31 篇以摘要为主，2612.47240、2612.47551、2612.46914、2612.43824、2612.47164、2612.48821 另查了全文片段。
- 配图六张均从 PDF 用 pymupdf 按区域渲染。
- 入库：33 个 id 后台逐个跑 `add_paper.py`，全部成功，库增至 4121 条。
- 核验（`hf_digest_verify.py`；首次运行第②项报 5 篇的链接文字只写了方法名、与英文原题对不上，补上原题片段后重跑通过；id 数 34 含运行记录里提到的 2612.45408）：

```
① ids cited 34 not in window []   [checked 12-31 08:08 UTC vs snapshot ~/fetch-cache/hf115 (16 buckets, mtime 12-31 07:57–12-31 07:57 UTC)]
② References label↔title mismatches 0
③ figs referenced 6 unresolved [] unreferenced []
④ table rows 33 upvote mismatches []   [vs snapshot ~/fetch-cache/hf115 (16 buckets, mtime 12-31 07:57–12-31 07:57 UTC)]
⑤ 正文引用 34 个 id、不在 references.bib 里 0 []
```

</details>
