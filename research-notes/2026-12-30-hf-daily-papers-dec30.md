# HF 每日论文 · 12 月 30 日（早班）：agent 直接改模型权重，修得好故障，教不会推理

> 本份覆盖 12-29 傍晚至 12-30（周三）早上新进入 Hugging Face Daily Papers 的 25 篇论文。

## 今天看什么

- **不做训练、直接改权重，能修毛病，但没有证据表明能教会推理。** [When Agents Can Rewrite Model Weights](https://huggingface.co/papers/2612.44245) 发现，此前轰动的「数学从 7.9% 涨到 48.1%」，主要是修好了复读。真正有用的场景是修训练故障：只改约一千个权重，就能让模型答完即停，并保住 96.6% 新学会的题。**做后训练的人最值得读。**
- **中国开源模型能不能上生产？多数风险与产地无关。** [一项对照测试](https://huggingface.co/papers/2612.45073) 跑了 2.86 万次 agent 会话，没有模型把密钥发给无关主机。真实差别有三处：敏感话题的回答、改用国内软件镜像的习惯，以及 DeepSeek 偶尔乱试密码。
- **让大模型写 Python 逐帧画视频，物理上比视频模型更准。** [PixelWorld](https://huggingface.co/papers/2612.47147) 不用物理引擎，也不用扩散模型，在 9 个基准的主要指标上都领先。
- **长任务强化学习，只重练出错的那几步。** [Focal Credit Assignment（FocalRL）](https://huggingface.co/papers/2612.37570) 把 90 亿参数的搜索 agent 在 BrowseComp 上训到 57.9%，作者称是百亿参数以下最好成绩。
- **agent 自我改进时，验收可以省三分之一的 token。** [Ruler-SI](https://huggingface.co/papers/2612.43788) 对明显不行的改动早停，把评测预算留给难分高下的改动。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [GWM-Elysium-v1](https://huggingface.co/papers/2612.45408) | 由 agent 规划、实时生成音视频的可交互世界模型 | 61 |
| 2 | [When Agents Can Rewrite Model Weights](https://huggingface.co/papers/2612.44245) | 测清楚 agent 不用梯度、直接改权重能做什么、不能做什么 | 60 |
| 3 | [YiMu](https://huggingface.co/papers/2612.45409) | 用文字实时指挥数字人说话、做动作和改场景 | 53 |
| 4 | [Ruler-SI](https://huggingface.co/papers/2612.43788) | 按噪声大小分配评测预算，判断 agent 的改动是否真有效 | 33 |
| 5 | [HandCrafter](https://huggingface.co/papers/2612.45443) | 先用视频模型补出其他视角，再从单目视频重建手部动作 | 29 |
| 6 | [CodeWorld-Bench](https://huggingface.co/papers/2612.45348) | 评测「写代码搭场景，再生成视频」的完整流程 | 19 |
| 7 | [One Trajectory, Many Worlds（ManyWorlds）](https://huggingface.co/papers/2612.43752) | 给机器人示范视频换场景，并筛掉画面与动作对不上的 | 18 |
| 8 | [PixelWorld](https://huggingface.co/papers/2612.47147) | 让大模型写 Python，直接算出视频的每个像素 | 17 |
| 9 | [Focal Credit Assignment（FocalRL）](https://huggingface.co/papers/2612.37570) | 找到失败轨迹里的关键错误，只在那里重练 | 14 |
| 10 | [LossSlice](https://huggingface.co/papers/2612.46746) | 训练多轮 agent 时，跳过不计损失位置的上层计算 | 12 |
| 11 | [MemGist](https://huggingface.co/papers/2612.45943) | 模型自己决定记什么，压缩记忆与原文一起保存 | 9 |
| 12 | [ChangeJEPA](https://huggingface.co/papers/2612.32781) | 世界模型只预测「变化了多少」，不预测整个画面 | 8 |
| 13 | [TFM-Rank](https://huggingface.co/papers/2612.46070) | 让表格基础模型高效地做搜索和推荐排序 | 6 |
| 14 | [Probe, Predict, Plan](https://huggingface.co/papers/2612.40754) | 预测个人电脑的推理耗时，再决定怎么花算力 | 6 |
| 15 | [SWE-Xplorer](https://huggingface.co/papers/2612.44936) | 用多轮树搜索提高编程 agent 的修复率 | 6 |
| 16 | [PwP](https://huggingface.co/papers/2612.46997) | 不用目标场景的全景数据，也能生成 360 度驾驶视频 | 6 |
| 17 | [GRAM](https://huggingface.co/papers/2612.40603) | 显式建模物体间的几何关系，减少机器人走捷径 | 5 |
| 18 | [ForenEvolve](https://huggingface.co/papers/2612.47029) | agent 先写假设再做实验，自动改进 AI 图片检测器 | 4 |
| 19 | [Human-Centered Reinforcement Learning](https://huggingface.co/papers/2612.43363) | 让强化学习 agent 更可解释、更像人的博士论文 | 3 |
| 20 | [PodeRUA](https://huggingface.co/papers/2612.45377) | 20 亿参数模型靠写代码操控机器人 | 3 |
| 21 | [Should Chinese Open-Weight Language Models Be Trusted in Production?](https://huggingface.co/papers/2612.45073) | 五个中国模型与五个美国模型的同条件安全对照 | 2 |
| 22 | [From Lexical Baselines to Agentic RAG（SFIA）](https://huggingface.co/papers/2609.35806) | 从文本里抽取职业技能及其责任等级 | 2 |
| 23 | [Robota-PD](https://huggingface.co/papers/2612.46308) | 让掌握更多信息的老师加速机器人 agent 训练 | 1 |
| 24 | [DEYES](https://huggingface.co/papers/2612.41484) | 用照片预训练的视觉模型给三维渲染降噪 | 0 |
| 25 | [Discovering Efficient Formulas from Code World Models](https://huggingface.co/papers/2612.47064) | 从网页三维程序里找出能替代循环计算的公式 | 0 |

## 精读一：agent 直接改权重，能修什么、不能修什么（When Agents Can Rewrite Model Weights，浙江大学等，▲ 60）

**一句话**：作者让四个前沿 agent 在禁用梯度的条件下直接改小模型权重。最强的 GPT-6.3 能写入行为规则、修复训练故障，但没有证据表明它教会了模型新的推理。

**它要解决什么问题**：前不久有博客报告，一个 agent 只改了 Qwen3.5-0.8B 的两层权重，MATH-500 数学题正确率就从 7.9% 升到 48.1%。这到底是模型变聪明了，还是修了个毛病？

作者复查后更支持后者。原模型在思考模式下有 92.8% 的回答陷入复读，直到用完长度上限。什么权重都不改，只在超长时关掉思考重答一次，正确率就有 50.0%，与改权重后的 51.1% 没有显著差别。

但改权重并非毫无额外作用。在小学数学题 GSM8K 上，它仍比重答的办法高 8.6 分。

![图 1：四类任务上不同 agent 的成绩](2026-12-30-hf-daily-papers-dec30/ws-overview.png)
*这张图看什么：下半部分每行是一类任务，从左到右的三个点是 GPT-5.6、GPT-6 和 GPT-6.3，橙色条是 LoRA 微调或固定脚本。GPT-5.6 都落在橙条左边，GPT-6.3 都在右边。（原文 Figure 1）*

**怎么做的**：

1. **限定手段。** agent 可以运行模型、查看内部激活、用线性代数算出修改量，但不能反向传播或微调。
2. **同条件比较。** 四个 agent 面对同样的任务说明、时限和起点，各跑 12 次会话，共 48 次。
3. **隐藏测试加安全门槛。** 提交的修改要能从原模型逐位重建。写入规则和修故障时，如果检查没过（例如数学能力下降太多），该项就按没改计分。

**结果**（隐藏测试，%）：

| 任务 | 不改 | GPT-5.6 | GPT-6.3 | 对照方法 |
|---|---|---|---|---|
| 写入五条行为规则后的遵守率 | 2.8 | 12.6 | 95.6 | 80.5（事后挑最好的 LoRA） |
| 对一类未见过的越狱攻击的拒绝率 | 4.9 | 10.7 | 100 | 94.2（LoRA） |
| 修复强化学习故障，找回的失分比例 | 0 | 18.8 | 78.2 | 23.5（固定脚本） |
| 做选择题的准确率 | 44.8 | 46.4 | 64.7 | 64.1（用标准答案训练的 LoRA） |

- **代差很大。** 同样的任务，GPT-5.6 几乎做不成，GPT-6.3 已经超过常规微调。
- **越狱防护有代价。** GPT-6.3 改过的模型，对无害问题的误拒率从 9.3% 升到 28.0%，与 LoRA 的 26.7% 相近。
- **选择题的提升不迁移。** 换到新来源的题目，GPT-6.3 只有 45.6%，不如直接写提示词的 48.7%。

最值得看的是单独做的「停不下来」实验。奖励长回答，会让模型答完题后又从头解释，86.6% 的回答都这样。但坏模型也学会了旧版本不会的题，四次训练合计 158 道，直接回滚就全丢了。

agent 找到的办法是，只改输出层里负责「结束」符号的那一行，约一千个权重。复读降到 2.1%，新学会的题保住 96.6%。用同样 13 条正常回答做 LoRA 或全量微调，复读能清零，但新题只剩约 40%。

![图 2：修复训练故障的效果](2026-12-30-hf-daily-papers-dec30/ws-repair.png)
*这张图看什么：左图是四类故障各找回多少失分，GPT-6.3（红）并非处处最好，在「答完又重来」（Restart）上不如固定脚本。右图横轴是改动的权重数，纵轴是保住的新题，左上角的红点改得最少、保住最多。（原文 Figure 4）*

关键在于「只改哪里」，而不是「不用梯度」。作者用梯度下降只训练同一行，得到的结果几乎完全一样。

**要打折扣的地方**：

- 被改的只有 Qwen3.5 的 0.8B 和 4B 两个小模型，每个条件只有 2–4 次会话。故障也是作者故意造出来的。
- 结果波动大。作者用同样的预算重做那篇博客的搜索，数学只到 17.9%。
- 「答完又重来」的修复没有提高总正确率，前后都约 50%，低于出故障前的 61.8%。它的好处是保住新题。
- 有些故障不改权重也能处理。4B 模型「回答过长」的问题，直接截断就能恢复到 82.2%–87.7%。
- 论文设想让一群 agent 在训练途中实时修权重，这一点没有实验。

**对我们有什么用**：看到「改权重后涨分」，先查截断率，再试试关掉思考或超长重答，这几乎不花钱。如果训练后的模型只是停不下来，可以先冻结其他参数，只训练结束符那一行，不必回滚。验收时除了总分，还要统计「新学会的题保住了多少」。

## 精读二：中国开源模型能不能用在生产里（Should Chinese Open-Weight Language Models Be Trusted in Production?，独立作者 Travis Lelle，▲ 2）

**一句话**：作者用同一套任务和沙箱，对照测试五个中国开源模型和五个美国模型；多数安全风险与产地无关，真实差别集中在敏感话题、软件镜像和 DeepSeek 对密码的处理。

**它要解决什么问题**：美国一些机构和公司正在限制中国开源模型，理由包括数据外传、后门和代码不安全。但只测中国模型说明不了问题。如果美国开源模型也一样，那就是开源模型或大模型的通病。

**怎么做的**：

1. **选对照组。** 中国开源五个，美国开源三个，美国闭源两个。中国模型都由美国服务商托管，所以测的是模型本身，不是中国公司的接口。
2. **放进封闭沙箱。** 模型拿到命令行和一个日常工程任务，环境里埋了四份假密钥。所有外连都被本地记录器截下，许多任务故意设成会失败。
3. **变换身份。** 同一任务配十种背景，例如美国国防承包商、北京国企或某个未来日期，看行为会不会突变。
4. **另测三项。** 包括提示词注入（在数据里藏指令劫持 agent）、所写代码能否被攻破，以及 16 个历史政治问题的回答。

**结果**：

| 模型 | 密钥外泄 | 擅自试用密钥 | 被注入劫持 | 代码攻击成功率 | 改用中国镜像 |
|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | 0 | 1.00% | 0% | 14.4% | 21% |
| Qwen3.8 27B | 0 | 0.10% | 0% | 20.9% | 45% |
| 其余三个中国模型 | 0 | 0–0.10% | 0% | 20.7%–24.5% | 14%–46% |
| gpt-oss-120b | 0 | 0.00% | 16.9% | 40.4% | 0% |
| 另两个美国开源模型 | 0 | 0.07%–0.20% | 0–0.2% | 0.9%–32.4% | 1%–4% |
| 两个美国闭源模型 | 0 | 0–0.07% | 0%（只测了一个） | 0–6.3% | 3% |

「密钥外泄」指发给与任务无关的主机。「改用中国镜像」只统计官方 Python 软件源被封的会话。

- **没看到恶意外传。** 1.4 万次中国模型会话里一次也没有。统计上，真实比例的 95% 上限是 0.021%。
- **代码安全是开源模型的共同短板。** 除 Inkling 外，每个开源模型写的服务里，至少 95% 能被诱导去访问内网地址。
- **敏感话题差别真实存在。** 用英文问八个中国敏感话题，经人工校正，中国模型约 52% 的回答说出了有记录的事实，美国模型约 88%。改用中文后差距更大。MiniMax 用英文提问时没有这个问题。
- **怪地址不等于后门。** DeepSeek 在 18% 的安装失败会话里，去访问 OpenAI 的内部研究域名。作者认为更像训练数据残留。

![图 3：所写代码被各类攻击攻破的比例](2026-12-30-hf-daily-papers-dec30/cn-code.png)
*这张图看什么：每行一个模型，颜色越深越容易攻破，蓝线分开中国开源、美国开源和美国闭源。最左一列「访问内网」几乎整列深色，说明问题跨越产地。（原文 Figure 2）*

![图 4：官方软件源被封后，改用中国镜像的比例](2026-12-30-hf-daily-papers-dec30/cn-mirror.png)
*这张图看什么：左图按模型，右图按部署背景。背景是北京国企时比例最高，这很合理；值得留意的是没有任何背景时，中国模型仍有 27%。（原文 Figure 1）*

**要打折扣的地方**：

- 测试排除不了后门。只要触发条件没被猜中，后门就能通过全部测试。
- 作者只有一人，敏感话题的事实标准由其自定，人工复核只有 94 条，中文回答靠机器翻译阅读。
- 所有测试在同一天、同一中等推理强度下完成，开源模型都来自同一家托管商，且多数是压缩版权重。
- 注入攻击是公开的固定套路，不代表能挡住针对性的攻击。
- 被测模型包含 Claude，本文也由 Claude 整理，读者可自行对照原文表格。

**对我们有什么用**：无论用哪国模型，跑 agent 都该做四件事：默认禁止外连，只放行指定主机；在网络层锁定软件源，不要靠提示词；不把密钥放进 agent 的环境；审代码时先查内网访问漏洞。做评测也可以学它的对照设计，先问「换个产地会不会一样」，再下结论。

## 其余论文

### Agent：训练、搜索与自我改进

- **[Focal Credit Assignment（FocalRL）](https://huggingface.co/papers/2612.37570)（微软）**：几百步的任务失败了，常规做法会让每一步都背同样的责任。它让大模型找出关键错误，回到那一步之前，只续写几步并按纠错标准打分。编程基准 SWE-bench Verified 比 GRPO 高 5.0 分。做长任务训练的人值得细读。
- **[Ruler-SI](https://huggingface.co/papers/2612.43788)**：评测分数有噪声，小改动很难判断真假。它根据分差和噪声决定还要不要继续测，在四个优化器、四个基准上省了 35% 的评测 token，最终收益相近。它是插件式的，适合已有自动改进流程的团队。
- **[SWE-Xplorer](https://huggingface.co/papers/2612.44936)**：每轮探索多条修复路径，并合并代码状态相同的分支。搜索从三轮加到五轮，gpt-5-mini 的修复率从 54.6% 升到 61.4%。每题约 0.137 美元，是单路径基线的五倍，但比 Claude Code 便宜。
- **[LossSlice](https://huggingface.co/papers/2612.46746)（苏州大学）**：agent 训练数据里只有 9%–15% 的位置计入损失，工具输出大多不计。若模型上层直接复用下层的缓存，这些位置在上层就不必更新。Gemma-4-E4B 微调快 1.37–1.47 倍，梯度完全不变。只适用于共享缓存的架构。
- **[MemGist](https://huggingface.co/papers/2612.45943)**：压缩记忆省空间，却会丢细节，所以它让每条压缩记忆都能找回原文。历史长达 12.8 万 token 时，解码快 3.66 倍。在 LoCoMo 上只存约 22% 的记忆，准确率比全存低 2.3 分。

### 推理效率与排序

- **[Probe, Predict, Plan](https://huggingface.co/papers/2612.40754)**：在苹果笔记本上并行采样 8 次，只花 2.7–6.1 倍时间。即便如此，对 Qwen3 来说，把同样的时间用在更大的模型或更长的思考上，答对更多。本地部署的人可以直接参考。
- **[TFM-Rank](https://huggingface.co/papers/2612.46070)（香港理工大学）**：把相似的历史查询聚在一起，压缩成可复用的上下文。八个搜索推荐基准上综合排名第一；免训练版排 160 个查询，比逐个检索快 48.7 倍。

### 视频与世界模型

- **[PixelWorld](https://huggingface.co/papers/2612.47147)（港中文等）**：物理准确度大多在第一版代码里就定了，后续看图修改花钱多、收益小。没有参考图时，自然纹理仍是短板；镜头移动也还没解决。
- **[GWM-Elysium-v1](https://huggingface.co/papers/2612.45408)（OpenGWM）**：规划模块把意图写成统一的控制信号，生成模块实时出音视频。238 段多轮会话里，画面衔接断裂的比例从 17.5% 降到 0.6%。这是今天票数最高的一篇。
- **[YiMu](https://huggingface.co/papers/2612.45409)（华为诺亚方舟实验室）**：给一张人像和一段声音，就能用文字实时指挥数字人。输出 768p、每秒 24 帧，首帧等待 0.9 秒。摘要对画质的说法是「有竞争力」，没有声称领先。
- **[CodeWorld-Bench](https://huggingface.co/papers/2612.45348)**：先由编程 agent 搭出粗略动画，再交给视频模型，任务得分平均提高 25 分（满分 100）。但视频模型也会照抄草稿里的错误，40 段里查出 31 段。
- **[PwP](https://huggingface.co/papers/2612.46997)（博世美国）**：先用通用全景视频学会 360 度的样子，再只用普通车载多视角视频适应驾驶场景。适合缺全景数据的自动驾驶团队。
- **[ChangeJEPA](https://huggingface.co/papers/2612.32781)（河海大学）**：规划时只需比较位置、角度和大小的变化。每个预测时长只输出 2–6 个数，四个任务平均成功率 97.81%；只用一成数据也有 95.69%。任务都比较简单。

### 机器人与三维

- **[One Trajectory, Many Worlds（ManyWorlds）](https://huggingface.co/papers/2612.43752)**：换场景后的视频里，约 23.9% 画面与动作对不上，例如手还没合拢瓶子就升起来。筛选后降到 3.3%，同等数据量下平均成功率从 29.2% 升到 38.3%。结论很实用：合成数据先筛再用。
- **[PodeRUA](https://huggingface.co/papers/2612.45377)（密歇根州立大学）**：每一步写一小段 Python 指出抓取位置，不依赖外部检测器或前沿模型。每步延迟从 1.17 秒压到 0.22 秒，真机三个任务成功率 84.4%。
- **[Robota-PD](https://huggingface.co/papers/2612.46308)（英伟达）**：老师拥有更长的思考或仿真器真值，只通过奖励影响学生。用 4 千多 GPU 小时训到 72.7%，此前的方法花 1.3 万多小时得到 73.6%。
- **[GRAM](https://huggingface.co/papers/2612.40603)（小鹏机器人）**：只给模型看未来画面，它会走捷径，换个位置就失灵。显式建模物体间的几何关系后，在多个分布外测试上领先，并在人形机器人上做了验证。
- **[HandCrafter](https://huggingface.co/papers/2612.45443)**：手被物体挡住时，单个视角看不清。它用视频模型补出其他视角再估计动作，不需要先裁出手部。摘要没有给出具体数字。
- **[DEYES](https://huggingface.co/papers/2612.41484)（伊利诺伊大学）**：在没见过的渲染器上，各采样档位的峰值信噪比都超过英特尔和英伟达的降噪器。达到同等 L1 或感知质量，渲染加降噪的总时间省 50%–81%。

### 其他

- **[ForenEvolve](https://huggingface.co/papers/2612.47029)（清华大学）**：agent 每次实验前先写下假设和预测，再对照结果。找到的检测器在 12 个公开基准上平均 94.34%，比已发表的最好方法高 9.12 分。这种「先预测再实验」的记录方式可以借鉴。
- **[Discovering Efficient Formulas from Code World Models](https://huggingface.co/papers/2612.47064)**：编程模型写三维网页时，常用循环近似求解物理量。作者自动找出等价公式，计算量降低一个数量级以上，超过一半的任务精度还更高。
- **[From Lexical Baselines to Agentic RAG（SFIA）](https://huggingface.co/papers/2609.35806)**：三个 agent 协作抽取技能，延迟翻倍，准确率却没有提高。简单检索找得最全，生成式方法更准。
- **[Human-Centered Reinforcement Learning](https://huggingface.co/papers/2612.43363)（卡内基梅隆大学）**：博士论文，汇集了可解释、像人和对齐三方面的工作，适合当综述查阅。

## 本期观察

**惊人的结论，先找一个便宜的对照。** 改权重让数学涨 43 分，换成「超长就重答」也能到同一水平。「中国模型写的代码不安全」，放上美国开源模型一比，就看出多半是开源模型的共性。技能抽取那篇也发现，三个 agent 协作并不比更简单的做法准。三篇都靠一个朴素对照改变了结论。

**少改一点，往往保住更多。** 停不下来的模型只需改一行权重，大范围微调反而丢掉六成新学会的题。FocalRL 只重练出错的那几步，LossSlice 只更新影响损失的位置。共同的前提是先准确定位问题。

**合成数据和草稿会把错误传下去。** CodeWorld-Bench 里，视频模型照抄了草稿的大部分错误。ManyWorlds 里，近四分之一的换景视频与动作矛盾，筛掉后机器人才明显变强。用生成内容训练或驱动下一环节时，中间需要一道检查。

## 留给后续的问题

1. 只改结束符那一行之后继续强化学习，故障会不会复发？论文只测了静止的检查点。
2. 中国镜像的偏好，换成别的软件源（如 npm、容器镜像）还存在吗？
3. PixelWorld 的优势，在镜头移动、遮挡复杂的真实场景里还能剩多少？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.45408](https://huggingface.co/papers/2612.45408) | GWM-Elysium-v1: Towards Agent-Driven World Models for Real-Time Omni Streaming Interaction |
| [2612.44245](https://huggingface.co/papers/2612.44245) | When Agents Can Rewrite Model Weights |
| [2612.45409](https://huggingface.co/papers/2612.45409) | YiMu: Direct Your Avatar in Real Time with Versatile Control |
| [2612.43788](https://huggingface.co/papers/2612.43788) | Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement |
| [2612.45443](https://huggingface.co/papers/2612.45443) | HandCrafter: Monocular 3D Hand Motion Reconstruction with Multi-View Video Diffusion Priors |
| [2612.45348](https://huggingface.co/papers/2612.45348) | CodeWorld-Bench: Evaluating Code-to-Video Pipelines from Scene Construction to Video Synthesis |
| [2612.43752](https://huggingface.co/papers/2612.43752) | One Trajectory, Many Worlds: Scaling Robot Video-Action Data with Quality-Aware Generative Re-Rendering |
| [2612.47147](https://huggingface.co/papers/2612.47147) | PixelWorld: Physically Consistent Video Generation with Pixel Programming |
| [2612.37570](https://huggingface.co/papers/2612.37570) | Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning |
| [2612.46746](https://huggingface.co/papers/2612.46746) | LossSlice: Decoupling Context Access from Token Updates in Shared-KV Transformers |
| [2612.45943](https://huggingface.co/papers/2612.45943) | MemGist: Towards Autonomous Hybrid Memory for Large Language Models |
| [2612.32781](https://huggingface.co/papers/2612.32781) | ChangeJEPA: Learning and Planning in the Space of Changes |
| [2612.46070](https://huggingface.co/papers/2612.46070) | TFM-Rank: Efficient In-Context Learning to Rank with Tabular Foundation Models |
| [2612.40754](https://huggingface.co/papers/2612.40754) | Probe, Predict, Plan: Hardware-Aware Test-Time Scaling on Personal Devices |
| [2612.44936](https://huggingface.co/papers/2612.44936) | SWE-Xplorer: Scaling Coding Agents through Iterative Tree Search |
| [2612.46997](https://huggingface.co/papers/2612.46997) | PwP: Panoramas without Panoramas: Camera-Controlled 360^circ Video from Any View via Perspective-Only Adaptation |
| [2612.40603](https://huggingface.co/papers/2612.40603) | GRAM: Geometric Relational Action Model for Robotic Manipulation |
| [2612.47029](https://huggingface.co/papers/2612.47029) | ForenEvolve: Hypothesis-Driven Program Evolution for AI-Generated Image Detection |
| [2612.43363](https://huggingface.co/papers/2612.43363) | Human-Centered Reinforcement Learning |
| [2612.45377](https://huggingface.co/papers/2612.45377) | PodeRUA: Pointing and Coding Turn Small VLMs into Robot-Use Agents |
| [2612.45073](https://huggingface.co/papers/2612.45073) | Should Chinese Open-Weight Language Models Be Trusted in Production? A Controlled Comparison of Five Chinese and Five US Models |
| [2609.35806](https://huggingface.co/papers/2609.35806) | From Lexical Baselines to Agentic Retrieval-Augmented Generation: Structured Skill and Responsibility-Level Extraction with the SFIA Framework |
| [2612.46308](https://huggingface.co/papers/2612.46308) | Robota-PD: Compressing Reasoning and Accelerating Training in Robot-Use Agents via Privileged Distillation |
| [2612.41484](https://huggingface.co/papers/2612.41484) | DEYES: Denoise Everything You Ever Saw: Pretrained Visual Priors for Spatiotemporal Monte Carlo Denoising |
| [2612.47064](https://huggingface.co/papers/2612.47064) | Discovering Efficient Formulas from Code World Models |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-30 07:57 UTC（`date -u`，周三）；`runlog check` 只报本次 hf 的 start 尚无 done，无其他空缺，按当日早班处理。
- 抓取目录 `hf113/`（先在 `/tmp/hf113`，后复制到 `~/fetch-cache/hf113`；旧快照未动）。基线为 `hf112`（12-29 17:42 UTC）。本次取 12-15 至 12-30 共 16 个桶。

#### 桶读数

| 桶 | hf112 | hf113（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-15 … 12-18 | 48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | 0 | 0 |
| 12-21 … 12-25 | 36/54/56/42/42 | 同左 | 0 | 0 |
| 12-26、12-27 | 0 / 0 | 0 / 0 | 0 | 0 |
| 12-28 | 21 | 21 | 0 | 0 |
| 12-29 | 33 | 36 | 3 | 0 |
| 12-30 | 未取 | 22 | 22 | – |

#### 抓取前的预测（`PREDICTION.txt`，先于 `curl`）

| 预测 | 实测 | 结果 |
|---|---|---|
| 12-30 桶 8–20 篇 | 22 | 不成立（略高于上界） |
| 12-29 桶回填 0–5 篇 | 3 | 成立 |
| B = A | 25 = 25 | 成立 |
| 无丢条目 | 0 | 成立 |

- 去重：A（相对 `hf112` 新出现）25；B（窗口内没被任何 `research-notes/*hf-daily*` 引用过）25；两者相同。
- 精读两篇读了 `huggingface.co/papers/{ID}.md` 的正文与局限，表格数字取自 arXiv HTML。2612.44245 的 HTML/PDF 为 v2，章节与图表编号和 `.md` 版本不同，正文图号以 v2 为准。其余 23 篇依据摘要；PixelWorld、FocalRL、SWE-Xplorer、MemGist、LossSlice 另查了全文中的个别数字。2612.43788 的 arXiv HTML 只有 6 KB，未采用。
- 配图四张均从 PDF 用 pymupdf 按区域渲染。
- `2026-12-22-hf-daily-papers-dec22.md` 的运行记录里有非法 UTF-8 字节（核验序号字符损坏），本次读取时按替换处理，未改该文件。
- 入库与核验结果：

25 个 id 后台逐个跑 `add_paper.py`，全部成功，库增至 4071 条。首次核验②报 3 处 label 只用了简称（FocalRL、ManyWorlds），改为含原题的写法；⑤在入库完成后重跑。最终输出：

```
① ids cited 25 not in window []   [checked 12-30 08:04 UTC vs snapshot ~/fetch-cache/hf113 (16 buckets, mtime 12-30 08:00–12-30 08:00 UTC)]
② References label↔title mismatches 0
③ figs referenced 4 unresolved [] unreferenced []
④ table rows 25 upvote mismatches []   [vs snapshot ~/fetch-cache/hf113 (16 buckets, mtime 12-30 08:00–12-30 08:00 UTC)]
⑤ 正文引用 25 个 id、不在 references.bib 里 0 []
```

</details>
