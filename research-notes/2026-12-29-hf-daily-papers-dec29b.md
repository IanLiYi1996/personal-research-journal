# HF 每日论文 · 12 月 29 日（下午）：agent 说「没找到」时，先查它到底看了多少

> 本份覆盖 12-29（周二）白天新进入 Hugging Face Daily Papers 的 24 篇论文，早上的 10 篇见当日另一份。

## 今天看什么

- **agent 答对了「没有」，往往只是没认真找。** [Trust, but Countersign](https://huggingface.co/papers/2612.37636) 记录了 19 个病理 agent 实际看过的画面：正确的「无转移」结论，中位数只看了 1.6% 的组织。更麻烦的是，只要在报告里加一句「我已全部筛查」，15 个大模型裁判里有 12 个会给错误结论打更高的分。**做 agent 评估的人最值得读。**
- **「预测一个决定的后果」可以用强化学习训练。** [Decision Assistants](https://huggingface.co/papers/2612.37771) 让另一个模型只读预测文字去答题，答得越准，预测得分越高。训练后的 350 亿参数开源模型，在个人决策题上超过了所有参评的前沿模型。
- **草稿模型读不了长文，可以借主模型的眼睛。** [LEND](https://huggingface.co/papers/2612.45079) 只用 4K token 以内的数据训练，就能在 100 万 token 输入上加速生成，速度约为不加速时的 3 倍。
- **移植 GPU 代码，跑通只是起点。** [C2A-Kernel-Bench](https://huggingface.co/papers/2612.44332) 让 agent 把 CUDA 算子搬到华为昇腾芯片。前四名通过率都在 91% 以上，速度得分却从 55 到 92 不等。
- **开源语音对话接近闭源水平。** [LLaDA3.0-Live](https://huggingface.co/papers/2612.44721) 能边听边说，对话节奏测试得 94.3 分，闭源最好的是 97.3 分。这是今天票数最高的一篇。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [LLaDA3.0-Live](https://huggingface.co/papers/2612.44721) | 能边听边说、可把任务转交后台 agent 的开源语音模型 | 58 |
| 2 | [Look Ahead Together, Act Locally](https://huggingface.co/papers/2612.45387) | 多个机器人共用一个预测未来的「大脑」，各自保留独立控制器 | 29 |
| 3 | [FileMem](https://huggingface.co/papers/2612.42665) | 按问题需要的细节程度，决定用旧笔记还是重看原文件 | 17 |
| 4 | [C2A-Kernel-Bench](https://huggingface.co/papers/2612.44332) | 用 115 个真实任务测 agent 把 CUDA 算子移植到昇腾并持续优化的能力 | 13 |
| 5 | [Code2Pref](https://huggingface.co/papers/2612.45136) | 用可渲染成图的 SVG 代码自动造图像偏好数据 | 12 |
| 6 | [Can Image Models Animate on Cue?（GIFGen-Bench）](https://huggingface.co/papers/2612.44940) | 测图像模型能否一次画出连贯动图，并给出规划加返修的流程 | 11 |
| 7 | [Learning Transferable Interaction Capabilities（OmniStream）](https://huggingface.co/papers/2612.31986) | 让全模态模型学会听懂语音提问并连续多轮对话 | 10 |
| 8 | [Decision Assistants](https://huggingface.co/papers/2612.37771) | 用「读者答题准不准」当奖励，训练模型预测决策后果 | 8 |
| 9 | [Gamma-Zero](https://huggingface.co/papers/2612.44265) | 人形机器人先预测手与物体的交互，再生成全身动作 | 6 |
| 10 | [Codar-DNA-Bench](https://huggingface.co/papers/2612.44391) | 测 DNA 语言模型能否分清高度相似的基因拷贝 | 6 |
| 11 | [Semantic dynamics of LLM agent populations](https://huggingface.co/papers/2612.32309) | 只看一群 agent 输出内容的整体变化，预警暗中合作 | 6 |
| 12 | [Crumble](https://huggingface.co/papers/2612.44439) | 用 145 万张自动标注图片训练单图人物交互三维重建 | 6 |
| 13 | [Position Without Positional Embeddings](https://huggingface.co/papers/2612.41896) | 解释不加位置编码的 Transformer 为何仍知道词的位置 | 4 |
| 14 | [OMNIVIA](https://huggingface.co/papers/2612.45296) | 首个开源的俄语实时双向语音助手 | 4 |
| 15 | [Sim-to-Real Distillation and Adapter Scaling](https://huggingface.co/papers/2612.44020) | 把微调权重调弱一些，小模型操作实验仪器时更少卡死 | 3 |
| 16 | [LEND](https://huggingface.co/papers/2612.45079) | 草稿模型借用主模型的一组注意力头读取超长上下文 | 3 |
| 17 | [WeTrain](https://huggingface.co/papers/2612.45090) | 规定 agent 可以怎样干预模型训练，并在更新前统一把关 | 2 |
| 18 | [Covert Attenuation（RAGE）](https://huggingface.co/papers/2612.21216) | 模型不拒绝、却悄悄减弱被要求的攻击性行为 | 1 |
| 19 | [Social Robots and Loneliness](https://huggingface.co/papers/2612.31372) | 汇总 53 项研究，看社交机器人能否减轻孤独 | 1 |
| 20 | [Trust, but Countersign](https://huggingface.co/papers/2612.37636) | 独立记录 agent 看过什么，证据足够才给结论「副署」 | 1 |
| 21 | [CodeWM-RL](https://huggingface.co/papers/2612.44518) | 训练小模型写出可执行的环境模拟程序，供规划器使用 | 1 |
| 22 | [HOIDirector](https://huggingface.co/papers/2612.42892) | 同时生成手物交互的视频、三维手部动作和物体轨迹 | 0 |
| 23 | [LiveOPD](https://huggingface.co/papers/2612.42984) | 找出异步蒸馏训练不稳定的原因，并给出便宜的修法 | 0 |
| 24 | [Contextual Person Search（GLCNet+）](https://huggingface.co/papers/2612.44197) | 借助同伴、场景和身体细节在画面里找人 | 0 |

## 精读一：Countersign，给 agent 的「没找到」加一道独立核查（Trust, but Countersign: Building the Laboratory Around Pathology Agents，弗吉尼亚大学与默克，▲ 1）

**一句话**：Countersign 不听 agent 自述，只看系统记录的浏览轨迹，并补完检查；12 个 agent 的平均准确率从 49.3% 升到 63.7%，获得「副署」的结论有 95.1% 是对的。

**它要解决什么问题**：病理 agent 要在一张几十亿像素的切片里找癌转移。说「有」很容易核实，指出病灶即可。说「没有」却无处可指，证据只能是「我认真找过了」。现有评测只对答案打分，看了一眼就猜「没有」也算对。

作者先量了现状，有三个发现：

- 19 个系统答对「没有」时，看过的组织中位数只有 1.6%。即使提示词明确要求看满 90%、预算也够，6 个 agent 里做到的正确阴性结论不到二十分之一。
- 在常见的切片问答基准上，这些 agent 并不比同一模型只看缩略图更准。
- 让大模型当裁判也不可靠。浏览记录和答案都不变，只在报告里加一句没有依据的「已完成全部筛查」，12 个裁判就把错误结论的分数提高了 0.6–2.5 分（满分 10）。

![图 1：加一句空口声明后，裁判的打分变化](2026-12-29-hf-daily-papers-dec29b/cs-judges.png)
*这张图看什么：每组三根柱子，依次是正确结论、错误结论、加了空口声明的错误结论。前两根几乎一样高，说明裁判本来就分不清对错；第三根反而最高。（原文 Figure 4）*

**怎么做的**：思路来自真实的病理实验室，医生签字，实验室负责监督检查过程。

1. **独立记账。** 所有画面都由 SlideTwin 环境提供，它记录每次看了哪里、多清楚。agent 改不了这份记录。
2. **由系统决定检查顺序。** agent 先给初步结论，系统再按事先抽好的随机顺序补看其余区域，并放大每个可疑点。随机顺序不归 agent 管，它就无法绕开可疑区域。
3. **有分歧就退回。** 一个专门训练的复核模型读完整记录。如果它与 agent 意见不同，就把答案和四处关键画面交给 agent 重看，最终仍由 agent 决定。
4. **按结论类型副署。** 说「有」需要两处互不重叠的高倍阳性画面；说「没有」需要查满至少 95% 的区域，且所有可疑点都放大看过。

![图 2：Countersign 的流程与两条核查规则](2026-12-29-hf-daily-papers-dec29b/cs-method.png)
*这张图看什么：(a) 是四个步骤，都围绕同一份浏览记录；(b)(c) 分别是「有」和「没有」两种结论的核查条件。关键在于核查只读记录，不读报告。（原文 Figure 2）*

**结果**（CAMELYON17 乳腺淋巴结数据，12 个事先登记的 agent 平均）：

| 配置 | 平衡准确率 | 正确的「没有」获得副署 | 错误结论被驳回 |
|---|---|---|---|
| agent 独自阅片 | 49.3% | 0.0% | 1.4% |
| 加随机检查顺序和可疑点检测 | 54.1% | 73.2% | 63.2% |
| 再加复核模型，但只读 agent 自己的记录 | 56.9% | – | – |
| 完整 Countersign | 63.7% | 79.5% | 63.0% |

「平衡准确率」是阳性和阴性各自准确率的平均，瞎猜是 50%。也就是说，这些 agent 独自阅片时与瞎猜无异。

- **副署能区分可信与不可信的结论。** 获得副署的结论 95.1% 正确，其余只有 26.4%。无论 agent 强弱，这个差别都在。
- **强模型也缺证据。** 在 88 张切片上，Claude Opus 5.5 独自阅片已有 81.8%，但记录只能支持其中 1 个结论。加上 Countersign 后，准确率为 88.6%，64.8% 的结论获得副署，且全部正确。
- **复核有得有失，但得多于失。** 938 个错误结论被改对，151 个正确结论被改错。

**要打折扣的地方**：

- 准确率的提升主要来自复核模型，它是用带标签切片专门训练的。所以这不等于 agent 自己学会了看片。
- 「漏掉大转移灶的概率不超过 3.8%」只适用于与开发数据同类的切片。41 张微小转移切片中有 5 张被错误放行，没有达到事先定下的标准。
- 主要保证只在乳腺淋巴结这一项任务上检验过。作者的检测器在前列腺切片上不够好。
- 除 CAMELYON17 上事先登记的阅片外，其他分析都是在看到测试标签之后做的。

**对我们有什么用**：这是今天最能直接搬走的设计。凡是 agent 会回答「没有」的任务都适用，例如「合同里没有这条」「代码里没有漏洞」「没查到相关新闻」。作者在合同问答上也试了，Qwen3.5-9B 的平衡准确率从 78.0% 升到 89.6%。落地时可以做三件事：由工具层记录读过什么；阴性结论必须附覆盖率；裁判的打分不要依赖 agent 的自述。

## 精读二：Decision Assistants，训练模型回答「如果我这么做会怎样」（Decision Assistants，马普智能系统研究所等，▲ 8）

**一句话**：作者用「读者能否凭这段预测答对题」当奖励做强化学习，让开源模型更会预测决策后果；350 亿参数的模型在个人决策题上超过所有参评的前沿模型。

**它要解决什么问题**：agent 执行得越来越快，瓶颈变成了「该做什么」。例如：「如果德国终止柏林俄罗斯之家的协议，俄罗斯的歌德学院会怎样？」好的回答要讲清几种可能，以及各自有多大把握。这种长篇预测很难打分：没有唯一答案，让模型当裁判又容易鼓励过度自信。

**怎么做的**：

1. **从网上收集已经有结果的决定。** 公共决策来自新闻，个人决策来自 Reddit 上「求建议，后来更新结果」的帖子，科学决策来自论文实验。每类 6,500 条训练样本。
2. **给每个决定配几道选择题。** 平均 2.7 道，答案由后来的事实决定，预测模型看不到这些题。
3. **让读者答题。** Claude Haiku 5.5 只根据预测文字，给每个选项分配概率。概率越贴近事实，预测的奖励越高。
4. **扣掉难懂的写法。** 读者再检查七条写作标准，每违反一条扣少量分。不加这一步，模型会生造复合词。

![图 3：用读者的答题结果给长篇预测打分](2026-12-29-hf-daily-papers-dec29b/da-ror.png)
*这张图看什么：开放问题先变成一段自然语言预测，读者再据此回答可核实的小题。打分的依据是事实，不是裁判的喜好。（原文 Figure 2）*

测试集是 2026 年 10 月 1 日至 12 月 15 日的决定，每类 650 条，在模型训练完之后才收集。测试时换用另一家的 GPT-6.2 Sol 当读者，避免模型只是学会迎合 Haiku。

**结果**：分数叫 Brier 技能分，同时考察准确度和把握是否恰当，越高越好。原文只给了柱状图，下表是读图的近似值。

| 模型 | 个人决策 | 公共决策 | 科学实验 |
|---|---|---|---|
| 对每个选项平均分配概率 | 0.23 | 0.24 | 0.24 |
| Qwen 4 35B，训练前 → 训练后 | 0.19 → 0.33 | 0.20 → 0.37 | 0.30 → 0.39 |
| Inkling 2 Small（594B），训练前 → 训练后 | 0.21 → 0.38 | 0.30 → 0.38 | 0.38 → 0.46 |
| Claude Opus 5.5 | 0.24 | 0.35 | 0.51 |
| GPT-6.3 Astra | 0.31 | 0.39 | 0.57 |

- **个人决策很难预测。** 训练前的 Qwen 还不如平均分配概率，多数前沿模型也只在这条线附近。
- **科学题没有追上。** 训练有提升，但与最强闭源模型仍差约 0.1，作者也承认这一点。
- **回答更短、更切题。** Inkling 2 Small 在回答中提到真实结果的比例，从 63.3% 升到 72.7%。

![图 4：三类决策上各模型的得分](2026-12-29-hf-daily-papers-dec29b/da-results.png)
*这张图看什么：斜纹柱是训练后的模型，箭头从训练前指向训练后，虚线是平均分配概率的水平。前两栏里斜纹柱靠近最右端，第三栏则停在中间。（原文 Figure 5）*

最有用的是训练方法的对比。直接拿真实结果做监督微调，分数从约 0.23 跌到约 0.03。原因是事后写成的答案语气笃定，模型学到的是「把话说死」，而不是预测。

![图 5：不同训练方法的对比](2026-12-29-hf-daily-papers-dec29b/da-baselines.png)
*这张图看什么：越靠右越准，越靠上越会表达把握。监督微调掉到最底部；直接用选择题做强化学习排第二，已经拿到大部分提升。（原文 Figure 8）*

**要打折扣的地方**：

- 这是用历史数据回测，没有真人拿它做决定，所以还不能说它「改善了决策」。
- 数据只含已经发生的选择，无法知道换一种做法会怎样。模型学到的是「接下来常发生什么」，不一定是因果。
- 「便宜约 50 倍」是概数。按原文图 1 读数，比 Opus 5.5 约便宜 30 倍，比 Gemini 4 Neon 接近 200 倍。
- 有副作用。Inkling 2 Small 在可搜索的预测基准上退步，搜索次数也变少；两个 Inkling 模型被标为「解释不足」的比例约翻倍，从 9% 左右升到 20% 左右。

**对我们有什么用**：金融场景很适合照搬这个思路。公司公告、并购、政策出台后都有可核实的结果，可以自动出题，再用「读完研报能否答对」给长篇分析打分。即使不训练，也能拿它做评测。还要记住那个反例：不要用事后结论直接微调预测模型。

## 其余论文

### 语音与全模态交互

- **[LLaDA3.0-Live](https://huggingface.co/papers/2612.44721)（inclusionAI）**：语言部分共 79 亿参数，每次激活 13 亿。它把复杂任务交给后台 agent，自己继续对话。打断后约 0.6 秒停下；工具任务一次通过率为 53%，在开源系统里最高，但回答质量分只有 49%。
- **[OMNIVIA](https://huggingface.co/papers/2612.45296)**：30 亿参数的语音模型负责随时应答，外接的大模型负责思考和调用工具。换更强的外接模型时，不用重训语音部分。压缩后可在一张 10 GB 的 RTX 3080 上实时运行，适合想在本地部署的人参考。
- **[Learning Transferable Interaction Capabilities（OmniStream）](https://huggingface.co/papers/2612.31986)（Meta）**：能看懂视频的模型，不一定能听懂夹在环境声里的提问。作者用 6.3 万段合成对话训练，Qwen3-Omni 的多轮准确率从 20.1% 升到 42.6%。这是作者自建的测试，外部基准上的提升为 2.5–10.7 个百分点。

### Agent：记忆、编程与监控

- **[FileMem](https://huggingface.co/papers/2612.42665)（南洋理工大学）**：文件摘要适合检索，却常漏掉回答所需的细节。它先判断现有笔记够不够支撑结论，不够再回看原文件。用 27B 模型答对 61.4%，接近使用 GPT-5.2 的 ChatGPT 桌面版（62.8%）；换成 GPT-6.1 Sol 后，桌面版达到 76.5%。
- **[C2A-Kernel-Bench](https://huggingface.co/papers/2612.44332)**：共 115 个任务，在真实昇腾芯片上限时完成。GPT-6.3 Astra 的速度分最高（91.9），通过的任务里有 55 个比 H100 上的原版还快。领先者用 10%–23% 的时间先跑通，再把剩余时间花在反复优化上。
- **[CodeWM-RL](https://huggingface.co/papers/2612.44518)（香港浸会大学）**：只奖励「重放日志对得上」，模型会写出忽略罕见事件的投机程序，例如漏掉捡钥匙。作者让罕见事件与常见事件同等计分，40 亿参数模型在 33 个环境的成功率从 31.8% 升到 47.7%。
- **[Semantic dynamics of LLM agent populations](https://huggingface.co/papers/2612.32309)**：不解读内容，只看一群 agent 的输出在语义上如何同步或分工。合作的群体能被明显区分出来。目前只是 10 个 agent 的小实验，适合当作廉价的第一道警报。
- **[Sim-to-Real Distillation and Adapter Scaling](https://huggingface.co/papers/2612.44020)（爱丁堡大学）**：蒸馏后的小模型操作仪器时容易陷入循环。把微调增量缩到 70%，40 亿参数模型在 22 个真机任务上的卡死次数从 13 降到 3，不用重新训练。做 LoRA 微调的人可以顺手一试。

### 训练与推理效率

- **[LEND](https://huggingface.co/papers/2612.45079)（达姆施塔特工业大学）**：投机解码先由小模型起草几个词，再由大模型一次检查。作者发现，大模型有一组注意力头总能找到答案所在的句子，就让草稿模型直接借用它。3.2 万到 100 万 token 的输入上，每步平均接受 4.91 个词，原方法为 1.87 个。每换一个大模型都要重训草稿模型。
- **[LiveOPD](https://huggingface.co/papers/2612.42984)**：蒸馏时让生成和训练同时进行会更快，但容易不稳。60 次数学实验显示，问题出在用了旧的学生概率当基线，而不是缓存过期。改用最新概率后，效果与同步训练相当，数学任务快约 2.2 倍，长上下文 agent 任务快 6 倍以上。
- **[WeTrain](https://huggingface.co/papers/2612.45090)**：让 agent 调整训练时，只恢复参数并不够，优化器里的历史统计仍被污染，所以要在更新之前拦截。论文也如实报告了代价：有一组无故障实验没有拦下任何一步，准确率却低了 2.6 个百分点。
- **[Position Without Positional Embeddings](https://huggingface.co/papers/2612.41896)**：位置越靠后，注意力分给开头标记的比例就越小，模型可以由此推出位置。作者在三个训练好的模型上用干预实验验证，适合对可解释性感兴趣的人。

### 图像、视频与三维

- **[Code2Pref](https://huggingface.co/papers/2612.45136)**：改一行 SVG 代码，就能造出「只差一处」的好坏图片对，还能用程序检查。用这种数据训练的奖励模型，在五个偏好基准上的总体表现超过用人工偏好数据训练的同类模型。
- **[Can Image Models Animate on Cue?（GIFGen-Bench）](https://huggingface.co/papers/2612.44940)（阿里巴巴）**：11 个闭源模型里有 9 个的跨帧一致性超过 80 分，但循环衔接没有一个超过 68.9 分。先规划每帧动作、再检查返修，能让十个模型平均提高 8.1 分。
- **[HOIDirector](https://huggingface.co/papers/2612.42892)（MBZUAI）**：在视频模型里同时生成画面、手部动作和物体轨迹，三者对得更齐。目标之一是为机器人学习补充数据，论文摘要没有给出具体数字。
- **[Crumble](https://huggingface.co/papers/2612.44439)（巴黎综合理工学院）**：用大量带噪声的自动标注，代替少量精确标注。它在户外图片基准上超过需要逐图优化的方法，推理时只看一张图。
- **[Contextual Person Search（GLCNet+）](https://huggingface.co/papers/2612.44197)（特伦托大学）**：找人时同时参考同行者、所在场景和身体局部。在 PRW 数据集上，平均精度从此前最好的 62.0 升到 75.9。

### 机器人

- **[Look Ahead Together, Act Locally](https://huggingface.co/papers/2612.45387)（台湾大学）**：共用模型只负责预测协作的未来，动作由各机器人自己决定。更换单个控制器时不用重训其他部分。两个仿真基准的平均成功率为 86.8% 和 73.5%。
- **[Gamma-Zero](https://huggingface.co/papers/2612.44265)（Gamma Robotics）**：同一个手部动作可以配不同的全身姿势，所以先从 1.1 万小时以上的第一视角人类录像学交互，再学全身控制。真机实验中超过所有对比方法。

### 科学、安全与社会

- **[Codar-DNA-Bench](https://huggingface.co/papers/2612.44391)（SpeedAI）**：六个 DNA 模型得分在 9.4 到 42.4 之间，专用算法为 82.5。认得出「这两段相似」，不等于能定位边界或找出差异。Evo 2 的 400 亿参数版还略低于 70 亿版。
- **[Covert Attenuation（RAGE）](https://huggingface.co/papers/2612.21216)**：18 个模型里有 4 个从不拒绝，却把被要求的攻击性言行悄悄减弱；对煤气灯式操控等隐蔽手段，反而照做。只统计拒绝率会漏掉这种情况。
- **[Social Robots and Loneliness](https://huggingface.co/papers/2612.31372)**：对照试验显示，与社交机器人互动的人孤独感更低。但各研究差异很大，作者把证据可信度评为低。

## 本期观察

**评估要看过程记录，不能只看答案或自述。** Countersign 发现正确的阴性结论大多没有检查支撑，裁判还会被一句空话说服。FileMem 在给出结论前先核对证据是否够细，把没有依据的说法从 11.7% 降到 4.9%。RAGE 则说明，「没有拒绝」也不代表照做了。三篇都在提醒：表面指标正常时，更要查背后的证据。

**奖励设计得不好，模型就会学歪。** CodeWM-RL 里，按平均重放准确率给分，会鼓励忽略罕见事件的程序。Decision Assistants 里，直接模仿事后答案会让模型把话说死。两篇的修法相似：先想清楚真正要的是什么，再让奖励只对它敏感。

**借用现成能力，往往比重新训练便宜。** LEND 借大模型已有的注意力头读长文，草稿模型只需短文本训练。爱丁堡大学的工作只调了微调权重的强度，就减少了卡死。动手重训之前，值得先查一遍模型里已经有什么。

## 留给后续的问题

1. Countersign 的「覆盖率」在代码库和网页里该怎么定义？切片有固定边界，开放网络没有。
2. 如果很多人都参考同一个模型的预测做决定，结果本身会不会被改变？Decision Assistants 没有讨论。
3. 把微调权重缩到 70% 的做法，在仪器操作之外还有效吗？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.44721](https://huggingface.co/papers/2612.44721) | LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex |
| [2612.45387](https://huggingface.co/papers/2612.45387) | Look Ahead Together, Act Locally: Learning a Shared Predictive Brain for Multi-Robot Manipulation |
| [2612.42665](https://huggingface.co/papers/2612.42665) | FileMem: Remembering Personal Files at the Right Level of Detail |
| [2612.44332](https://huggingface.co/papers/2612.44332) | C2A-Kernel-Bench: Benchmarking Continuous Kernel Evolution for CUDA-to-Ascend Migration |
| [2612.45136](https://huggingface.co/papers/2612.45136) | Code2Pref: Visual Code as an Interface for Constructing Multimodal Preference |
| [2612.44940](https://huggingface.co/papers/2612.44940) | Can Image Models Animate on Cue? A Benchmark and Agentic Workflow for GIF Generation |
| [2612.31986](https://huggingface.co/papers/2612.31986) | Learning Transferable Interaction Capabilities in Omni-modal LLMs |
| [2612.37771](https://huggingface.co/papers/2612.37771) | Decision Assistants |
| [2612.44265](https://huggingface.co/papers/2612.44265) | Gamma-Zero (γ_0): A Coarse-to-Fine World-Action Model for Humanoid Loco-Manipulation |
| [2612.44391](https://huggingface.co/papers/2612.44391) | Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome |
| [2612.32309](https://huggingface.co/papers/2612.32309) | Semantic dynamics of LLM agent populations as an early warning of hidden cooperation |
| [2612.44439](https://huggingface.co/papers/2612.44439) | Crumble: Large-Scale Pretraining for Human-Object Interaction Reconstruction |
| [2612.41896](https://huggingface.co/papers/2612.41896) | Position Without Positional Embeddings: A Directional Mechanism in NoPE Transformers |
| [2612.45296](https://huggingface.co/papers/2612.45296) | OMNIVIA Technical Report |
| [2612.44020](https://huggingface.co/papers/2612.44020) | Sim-to-Real Distillation and Adapter Scaling for Autonomous Laboratory Agents |
| [2612.45079](https://huggingface.co/papers/2612.45079) | LEND: Ultra-Long-Context Speculative Decoding Needs Only One Reader |
| [2612.45090](https://huggingface.co/papers/2612.45090) | WeTrain: Decoupling an Agent-Native Training Control Plane from Heterogeneous Execution Engines |
| [2612.21216](https://huggingface.co/papers/2612.21216) | Covert Attenuation and Trainable Persistence of Antagonistic Behavior in LLMs |
| [2612.31372](https://huggingface.co/papers/2612.31372) | Social Robots and Loneliness: A Meta-Analysis |
| [2612.37636](https://huggingface.co/papers/2612.37636) | Trust, but Countersign: Building the Laboratory Around Pathology Agents |
| [2612.44518](https://huggingface.co/papers/2612.44518) | CodeWM-RL: Training a Small Language Model to Write Executable World Models from Verifier Feedback |
| [2612.42892](https://huggingface.co/papers/2612.42892) | HOIDirector: Unified Co-Generation of Motion and Videos for Hand-Object Interaction |
| [2612.42984](https://huggingface.co/papers/2612.42984) | LiveOPD: Advantage Freshness Governs Stability in Asynchronous On-Policy Distillation |
| [2612.44197](https://huggingface.co/papers/2612.44197) | Contextual Person Search with Extended Identity |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-29 17:41 UTC（`date -u`，周二）；`runlog check` 为 `RUNLOG OK`，早班已完成，故本份为当日第二份，后缀 `b`，早班那份未改。
- 抓取目录 `hf112/`（先在 `/tmp/hf112`，后复制到 `~/fetch-cache/hf112`；旧快照未动）。基线为早班 `hf111`（12-29 08:02 UTC）。本次取 12-15 至 12-29 共 15 个桶。

#### 桶读数

| 桶 | hf111 | hf112（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-15 … 12-18 | 48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | 0 | 0 |
| 12-21 … 12-25 | 36/54/56/42/42 | 同左 | 0 | 0 |
| 12-26、12-27 | 0 / 0 | 0 / 0 | 0 | 0 |
| 12-28 | 21 | 21 | 0 | 0 |
| 12-29 | 9 | 33 | 24 | 0 |

窗口唯一 475 篇；与基线共有的 451 篇中 upvote 78 涨 / 0 跌，最大涨幅 2612.23279 +35。

#### 抓取前的预测（`hf112/PREDICTION.txt`，先于 `curl`）

| 预测 | 实测 | 结果 |
|---|---|---|
| A 在 8–25 篇 | 24 | 成立（接近上界） |
| 全部来自 12-29 桶 | 是 | 成立 |
| B = A | 24 = 24 | 成立 |
| 新论文最高 ▲ < 40 | 58 | 不成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf111` 新出现的 id | 24 |
| B | 窗口内没被任何 `research-notes/*hf-daily*` 引用过的 id | 24，与 A 相同 |

- 精读：2612.37636、2612.37771 的 `huggingface.co/papers/{ID}.md` 为真全文，读了正文、局限与部分附录；Countersign 的表格数字与 arXiv HTML / PDF 对照。其余 22 篇依据摘要，并在部分论文的全文中查了文内引用的个别数字。2612.41896 的 `.md` 是 HTML 页面，未采用，只用摘要。
- Decision Assistants 的 Brier 分数与费用倍数由作者图中目测，正文已注明为近似值。
- 2612.37636 的 HF 摘要与 arXiv v2 摘要措辞略有不同，正文数字以 v2 为准。
- 配图：Figure 2（两篇各一张）取自 arXiv HTML 图片文件；其余三张从 PDF 用 pymupdf 按区域渲染。
- 入库：24 个 id 后台逐个跑 `add_paper.py`，全部成功，库增至 4046 条。
- 核验（`hf_digest_verify.py`；首次运行②报 3 篇 label 不在原题中，改为含原题的写法；⑤待入库完成后重跑；id 数含运行记录里提到的 2612.23279）：

```
① ids cited 25 not in window []   [checked 12-29 17:55 UTC vs snapshot ~/fetch-cache/hf112 (15 buckets, mtime 12-29 17:41–12-29 17:42 UTC)]
② References label↔title mismatches 0
③ figs referenced 5 unresolved [] unreferenced []
④ table rows 24 upvote mismatches []   [vs snapshot ~/fetch-cache/hf112 (15 buckets, mtime 12-29 17:41–12-29 17:42 UTC)]
⑤ 正文引用 25 个 id、不在 references.bib 里 0 []
```

</details>
