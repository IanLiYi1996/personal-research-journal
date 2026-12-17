# HF 每日论文 · 12 月 17 日：AI 助手的回答有一半时间「重点不在最后」，而模型猜不到用户正盯着哪一行

> 本份覆盖 12-16（周三）晚间补进、以及 12-17（周四）上午进入 Hugging Face Daily Papers 的 35 篇论文。

## 今天看什么

- **用户只读回答里的一两行，模型却猜不中是哪一行。** [What Matters Right Now?](https://huggingface.co/papers/2612.11568) 从 4 万轮真实对话里标出「用户下一句话回应的是上一条回答的哪几行」。近一半的轮次，用户关心的那行不在结尾；所有被测模型的第一猜测命中率都不到 47%。把猜中的那行挪到回答开头、措辞一字不改，对话轮数能少 42%。**今天最值得读。**
- **让 agent 在跑长任务时自己决定什么时候「进站修车」。** [BOXBOX](https://huggingface.co/papers/2611.09218)（微软等）让做代码性能优化的 agent 随时暂停、改写自己的 harness（套在模型外面的那层提示词、工具和控制逻辑），改完热加载继续跑。4 小时内的加速比从 1.44 倍提到 1.70 倍，花费反而少了约 29%。
- **今天的 agent 自我改进论文扎堆。** 除 BOXBOX 外，[NavRSI](https://huggingface.co/papers/2612.25663) 在任务分、安全、token 和工具调用花费之间做多目标的 harness 搜索；[SkillRefiner](https://huggingface.co/papers/2612.22969)（OpenHands）只用历史轨迹离线改写 agent 的 skill；[AuraWorld](https://huggingface.co/papers/2612.26709) 让 agent 自己评审并修训练数据。共同点是：不改模型权重，只改模型外面那层。
- **前沿视觉 agent 玩不好儿童玩具。** [Toy Challenge](https://huggingface.co/papers/2612.26079) 用 107 个源自真实玩具的交互任务测试。只看画面就能答的题，最强模型得满分；一旦要动手试探隐藏规则，掉到 60.5%，十个模型里有六个低于 15%。
- **机器人方向依旧量最大。** 35 篇里约三分之一是 VLA（vision-language-action，看图听指令直接输出机器人动作的模型）或「世界-动作模型」。值得点开的是 [Knowing When to Stop](https://huggingface.co/papers/2612.19947)：关掉仿真器的自动判成功后，SmolVLA 完成了 52.6% 的任务，但只有 26.8% 能保持到最后。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [What Matters Right Now?](https://huggingface.co/papers/2612.11568) | 预测用户会盯着回答的哪一行；4 万轮真实对话，模型都不到 47% | 77 |
| 2 | [Beyond Trial and Error](https://huggingface.co/papers/2612.25958)（PixVerse-Omni） | 单一模型原生生成 90 秒 2K 视频，支持多图/视频/音频参考 | 38 |
| 3 | [Pull-Push VQ](https://huggingface.co/papers/2612.21769) | VQ 图像分词器只用重建损失训练，每个码字都用得上 | 32 |
| 4 | [Embodied-SafeWorld](https://huggingface.co/papers/2612.21936) | 具身 AI「对人是否安全」的基准，2.16 万对危险/安全任务 | 30 |
| 5 | [Cosmos-Latent-Policy](https://huggingface.co/papers/2612.23913) | 不生成视频，直接读视频世界模型的隐状态来出动作 | 25 |
| 6 | [BOXBOX](https://huggingface.co/papers/2611.09218) | agent 在长任务中途自己改 harness 并热加载 | 19 |
| 7 | [VideoFoundry](https://huggingface.co/papers/2612.26190) | agent 自动从 YouTube 找视频并标注，按目标模型反馈迭代 | 18 |
| 8 | [Harmonizing Past and Present](https://huggingface.co/papers/2612.26075)（StreamDuo） | 流式视频理解：历史用字幕、当下用原始帧，两个老师蒸馏 | 15 |
| 9 | [Toy Challenge](https://huggingface.co/papers/2612.26079) | 107 个玩具交互任务，需要主动探索时前沿模型大幅掉分 | 13 |
| 10 | [AuraWorld](https://huggingface.co/papers/2612.26709) | 代码定义的世界 + agent 自审数据，逐轮训练专属渲染器 | 10 |
| 11 | [Grounding Dexterous World Action Models](https://huggingface.co/papers/2612.24998)（Sage-DexMan） | 灵巧手世界-动作模型，中间显式预测 3D 点流与手部拓扑 | 9 |
| 12 | [BEEP](https://huggingface.co/papers/2612.14252) | 从 RGB 直接估计场景中每个物体的 3D 属性分布（含看不见的） | 8 |
| 13 | [AS1Bench](https://huggingface.co/papers/2612.22634) | 评测 agent 执行中的「快决策」：选 skill、判对错、安全检查 | 7 |
| 14 | [Mathes](https://huggingface.co/papers/2612.10899) | 多 agent 编排 3D 工具做单图三维重建，经验沉淀成策略 | 6 |
| 15 | [PoseSpecGS](https://huggingface.co/papers/2612.22300) | 多传感器（RGB/红外等）共享一套高斯泼溅表示 | 5 |
| 16 | [Noisy Latent Semantics Matter](https://huggingface.co/papers/2612.27231)（NoLA） | 让 VAE 的「加噪隐变量」也对齐预训练表示，兼顾重建与可生成性 | 5 |
| 17 | [Causal PDD](https://huggingface.co/papers/2612.27215) | 少步自回归视频生成的单阶段蒸馏 + 可学习 KV 压缩 | 5 |
| 18 | [Theta](https://huggingface.co/papers/2612.25075) | 以神经网络权重为输入的基础模型，5 万个开源模型上预训练 | 4 |
| 19 | [JevAgent](https://huggingface.co/papers/2612.26255) | 把 VLM 的词表头换成决策头，一次前向就选动作 | 4 |
| 20 | [IDEdit](https://huggingface.co/papers/2612.25016) | 视频编辑「没改的地方有没有被改坏」的 4D 评分与奖励 | 3 |
| 21 | [Do Loops Count as Reasoning Steps?](https://huggingface.co/papers/2612.25599) | 循环语言模型每多转一圈，多半只是在加固已有预测 | 3 |
| 22 | [Knowing When to Stop](https://huggingface.co/papers/2612.19947) | VLA 完成任务后常常又把它弄坏；加一个轻量「该停了」头 | 3 |
| 23 | [SkillRefiner](https://huggingface.co/papers/2612.22969) | 只用历史执行轨迹离线改写 agent 的 skill | 2 |
| 24 | [Lorikeet](https://huggingface.co/papers/2612.26249) | 一个模型统一 13 个全景相机任务，可直接吃双鱼眼原图 | 2 |
| 25 | [NavRSI](https://huggingface.co/papers/2612.25663) | 多目标（效果/安全/成本）的 agent harness 自我改进 | 2 |
| 26 | [RehearseBot](https://huggingface.co/papers/2612.24939) | 机器人先在重建出的物理沙盒里「彩排」程序再真做 | 1 |
| 27 | [What Should a Planner Tell an Action Model?](https://huggingface.co/papers/2612.23105) | 规划器该给 VLA 传什么文字：只有它看不到的信息才有用 | 1 |
| 28 | [Cardea](https://huggingface.co/papers/2612.27229) | 学习每一步该多信任「想象出来的未来视频」 | 1 |
| 29 | [Joint Hiddenness](https://huggingface.co/papers/2612.25838) | 算力许可证监管：同时隐瞒算力与风险时，审计如何失效 | 1 |
| 30 | [Concession Aversion](https://huggingface.co/papers/2612.25095) | 「怀疑论」人设的模型会拒绝承认真话 | 1 |
| 31 | [Residual Ordered Action Tokenization](https://huggingface.co/papers/2612.00919)（ROAT） | 有序动作分词加残差量化，不扩词表也能保留细节 | 1 |
| 32 | [FullDexArt](https://huggingface.co/papers/2612.19799) | 全身 + 灵巧手操作带关节物体（柜门、抽屉）的合成管线 | 0 |
| 33 | [Accept, Repair, or Restart](https://huggingface.co/papers/2612.07094)（RADA） | 小模型推理时按步判断风险，决定接受、局部修补或让大模型重来 | 0 |
| 34 | [PLAMI](https://huggingface.co/papers/2612.19034) | agent 规划、监控 VLA 执行，失败时选择重试或亲自接管 | 0 |
| 35 | [Digital World Models](https://huggingface.co/papers/2612.26213) | 把云基础设施的负载与遥测当动力系统建「世界模型」 | 0 |

## 精读 1：用户只看回答里的一两行，模型猜不到是哪一行（What Matters Right Now?，▲77）

**一句话**：作者用「用户下一句话回应了上一条回答的哪几行」当标签，建了一个 4 万轮真实对话的「用户注意力预测」基准。结果是：所有模型第一猜测的命中率都低于 47%，而且模型越强，在「重点落在回答中间」的轮次上也没变好多少。

**它要解决什么问题**：AI 助手的回答经常「切题但太满」。论文开头的例子来自真实的编程对话：用户问「你是说已经做完了？」，助手回了 310 个词的改动说明和后续选项，真正的答案埋在中间一句。用户的回复是：「我不看这些，回答问题：做完没有？」现有的改进方向（让模型更简洁、主动澄清、建用户画像和长期记忆）都默认用户会把回答从头读到尾。作者想问的是：模型能不能预判用户此刻最在意哪一句？

![图 1：注意力错位的真实例子](2026-12-17-hf-daily-papers-dec17/attention-fig1.png)
*这张图看什么：上半部分，绿框那句「做完了，测试通过，只是没提交」才是用户要的。它被夹在改动说明和后续选项中间，用户直接拒读。下半部分，助手只回 13 个词，用户马上给出下一步指令。*

**怎么做的**：

1. **定义任务。** 把助手的回答按换行切成编号的行。模型只能看对话历史和这条回答，要输出一组按可能性排序的「用户会关注的行」。用户真实的下一句话被藏起来，只用于打分。
2. **造标签。** 用户下一句话明确回应的行，算作「显式关注点」。由 LLM 在看得到用户回复的情况下回溯标注，独立跑两次、两次完全一致才保留（一致率 89.75%）。和人工标注对比，总体一致率 79.6%。
3. **数据来源。** 21 个公开多轮对话和 agent 轨迹数据集，以 SWE-chat（真实的人与编程助手协作记录）为主，筛出 40,375 轮，按会话切分训练、验证、测试集（测试集 4,283 轮）。
4. **两个指标。** Hit@1：模型排第一的那组行里有没有命中用户关注的行。Precision@1：排第一的那组行里有多大比例是真关注点，用来惩罚「一口气圈很多行」。

先看真实用户的注意力分布在哪里：

![图 3a：用户最后关注的那一行在回答中的相对位置](2026-12-17-hf-daily-papers-dec17/attention-fig3a.png)
*这张图看什么：53.7% 的轮次，用户回应的是最后一行（右侧绿柱），这类叫「末尾型」。其余 46.3% 的轮次关注点落在中间（左侧红色），这类叫「中段型」，位置大致均匀分布。中段型轮次里，用户追问、报错、纠正的比例是 46.2%，末尾型只有 10.8%，摩擦主要集中在这里。*

还有一个数字值得记：关注点之后的「尾巴」里，64.9% 只是复述、展开或客套收尾。即使尾巴里有新信息，用户在助手重复之前主动用上的只有 2.3%。

**结果**：

| 模型 | 全部 Hit@1 | 中段型 Hit@1 | 中段型 Precision@1 | 第一组平均圈几行 |
|---|---|---|---|---|
| Claude-Opus-5.5 | 43.7% | 40.6% | 31.6% | 1.60 |
| GPT-6.1-Sol | 43.2% | 45.7% | 28.5% | 2.30 |
| GLM-5.3 | 36.8% | 41.3% | 29.8% | 1.94 |
| DeepSeek-V4-Pro | 32.9% | 36.9% | 29.9% | 1.83 |
| 微调后最好（NT-SFT） | — | 约 50% | — | — |

*据原文 Table 1 与 5.2 节整理；真实关注点平均只有 1.23 行。*

这些数字说明三件事。第一，模型「知道哪些行相关」：把全部候选组合起来，最好的模型能覆盖 96% 的关注行。但它排不对先后。第二，大多数模型有很强的「从上往下排」惯性，不会把最后一行排在前面，所以在末尾型轮次上失分。第三，在中段型轮次上，通用能力分数和命中率的相关性明显弱于末尾型。模型更强，并没有更会猜「用户卡在中间哪一句」。

作者还做了一个干净的验证实验。在 τ²-Bench Telecom（模拟客服场景的多轮 agent 基准）上，让模拟用户只读每条回答的前 40%。把预测的关注行挪到回答开头，措辞、长度、工具调用一个字不改：

| 条件 | 任务成功率 | 平均轮数 |
|---|---|---|
| 用户读全文（参照） | 82.5% | 12.0 |
| 只读前 40%，原顺序 | 77.2% | 22.0 |
| 只读前 40%，随机重排 | 76.3% | 17.2 |
| 只读前 40%，按 DeepSeek-V4-Pro 的预测重排 | 81.6% | 12.9 |

*据原文 Table C.6。*

按精确的预测重排，成功率几乎回到读全文的水平，轮数从 22 降到 12.9（少 42%）。随机重排、「总把最后一行提前」这类规则都没有这个效果。也就是说，起作用的是预测准，而不是「重排」本身。

**要打折扣的地方**：

- 标签是「用户明确回应的行」，只是注意力的下界。用户读了但没回应的内容，这个基准看不到。
- 标签由 LLM 标注，和人工的一致率约 80%，本身就有两成噪声。这也压低了任何模型能达到的上限。
- 数据以编程协作为主。客服、写作等场景下的分布可能不同。
- 下游验证用的是 LLM 模拟用户加前缀截断，真人的阅读方式要复杂得多。
- 用户画像、长期记忆等 12 种方法几乎没有提升（多数在 ±1.5 个百分点内）。微调能到 50% 左右，但会学到「猜最后一行」的位置捷径，8B 模型的工具调用能力还会崩掉，任务成功率掉 12.9–15.5 个百分点。

**对我们有什么用**：做 agent 交互和评估时，「回答是否被读到」应该和「回答是否正确」分开衡量。一个可以马上试的做法：在长回答前加一个「先回答用户这一问」的小模型或规则，把关键行提前。附录里的对照实验也显示，只靠提示词让模型把关键信息前置，就能把 40% 截断下的成功率从 77.2% 拉到 85.1%。

## 精读 2：让 agent 跑长任务时自己「进站修车」（BOXBOX，微软等，▲19）

**一句话**：BOXBOX 给做软件性能优化的 agent 一个 `boxbox()` 工具。agent 觉得当前 harness 不好用时就调用它：系统暂停任务，让 agent 回看自己的轨迹并改写 harness 代码，验证通过后热加载、原地接着跑。在 50 个真实项目的 4 小时优化任务上，最终加速比 1.70 倍，最强基线 1.54 倍，花费比不改 harness 少约 29%。

**它要解决什么问题**：harness 是包在模型外面的那层东西：系统提示、工具实现、上下文压缩、出错恢复等。同一个模型换个 harness，表现能差很多。已有的自动优化方法大多是离线的：在一批训练任务上改 harness，选验证集最好的版本，再固定下来用到新任务上。但「把一个开源项目跑得更快」这类任务没有标准答案，而且一跑好几个小时，中途会冒出训练时没见过的困难。作者先验证了一下：离线进化出来的 harness 在测试任务上只有 1.28 倍加速，比完全不改的 1.44 倍还差。

**怎么做的**：

1. **新基准 PerfRace。** 从 GitHub 上由编程 agent 参与开发的 10 万多个项目里，筛出 100 个真实项目。每个项目配一个固定的端到端负载（比如「导入纽约出租车行程数据」），由独立的评测器测速度并跑隐藏测试。agent 交了更快但结果不对的版本，得 0 分。每个任务都经过 agent 与人反复验证，包括让 agent 主动尝试作弊（比如硬编码输出），再把漏洞补上。
2. **`boxbox()` 进站机制。** 调用后，一个独立的「内核」进程暂停任务，保存完整的执行现场（对话轨迹、终端会话、工作区）。然后开一个评审会话，让 agent 读轨迹、改 harness（提示词、工具、控制流都能改），用 Git 提交。内核验证新版本能启动，成功就热加载、接回原来的终端继续跑；失败就退回旧版本。
3. **递归改进。** 改过的 harness 既用于接下来的任务，也用于下一次评审。所以 agent 改的东西也包括「自己怎么评审」。

![图 4：BOXBOX 的进站机制](2026-12-17-hf-daily-papers-dec17/boxbox-fig4-mechanism.png)
*这张图看什么：左边赛道是正在进行的优化任务。agent 调用 `boxbox()` 进入 Pit Stop。右边上排是 agent 自己做的事（读轨迹、改 harness、提交），下排是内核做的事（暂停、启动评审、验证并激活、恢复任务）。关键在于「保留现场」：改完 harness 不用从头再来。*

**结果**：

| 方法 | 4 小时加速比 | 每次运行平均花费 | 每美元加速比 |
|---|---|---|---|
| Frozen（不改 harness） | 1.44× | $23.21 | 0.21 |
| HE（离线进化 harness） | 1.28× | $24.56 | 0.12 |
| HS（外部控制器在每次提交后决定改不改） | 1.54× | $12.98 | 0.29 |
| BOXBOX | **1.70×** | $16.41 | **0.49** |

*据原文 Table 1；50 个测试任务，每个跑 3 次，模型为 GPT-5.6 Luna。*

![图 1a：加速比随任务时间的变化](2026-12-17-hf-daily-papers-dec17/boxbox-fig1a-speedup-vs-time.png)
*这张图看什么：第一个小时四条线差不多。之后不改 harness 的 Frozen 基本走平（后两小时只从 1.41 升到 1.44），BOXBOX 还在继续往上走。说明「中途改 harness」的价值主要体现在任务后半程。*

消融实验（14 个任务）把两个设计拆开看。改成每 30 分钟定时评审，加速比从 1.58 降到 1.51，花费从 $15 升到 $22。限制每次只能改一类组件，加速比降到 1.35。agent 每次运行中位数评审 5 次，评审只占 2.1% 的时间、13.8% 的花费；改得最多的是提示词规则，其次是工具和 skill。换成 Grok 4.6 或换成 OpenHands 作为初始 harness，BOXBOX 仍比不改高 8%–9%，花费低 27%–38%。

**要打折扣的地方**：

- 主实验只用了一个模型（GPT-5.6 Luna）。换模型的实验只在 14 个任务上做。
- 50 个测试任务、每个 3 次，置信区间不窄。从图上看，BOXBOX 和 Harness Scaling 的阴影带有明显重叠。
- 「agent 改自己的执行代码」本身有安全风险，作者也在局限部分承认这只是研究原型。生产环境需要额外的沙箱和人工审核。
- 离线 HE 表现差，部分原因可能是训练集只有 40 个任务，不一定说明离线方法普遍不行。

**对我们有什么用**：如果我们在跑长时间的 agent 任务（研究、数据处理、代码优化），最便宜的一步不是先离线调 harness，而是给 agent 一个「暂停—改配置—恢复」的工具，并把 harness 放进 Git 方便回滚。PerfRace 的「评测器在影子环境里跑、agent 碰不到测试数据」的设计，也值得在内部评测中照搬。

## 其余论文

以下论文只依据 Hugging Face 上的摘要写作，未读全文。

### Agent 与 harness

- **[NavRSI](https://huggingface.co/papers/2612.25663)**（UCSB）：自动改 harness 时，往往只盯任务分，忽略安全、token 和工具调用成本。NavRSI 用不断更新的 Pareto 前沿（多个目标之间「没法再同时变好」的边界）引导搜索，专门补弱项。在 4 个基准、5 个模型上，最佳 harness 的综合分和前沿覆盖面积都超过基线。和 BOXBOX 放在一起读。
- **[SkillRefiner](https://huggingface.co/papers/2612.22969)**（OpenHands）：环境不可重放、反馈部署后才到时，就没法用「生成新轨迹再试」的方式改 skill。它只看历史轨迹和结果：先摘要、再按行为和失败模式聚类，每类生成一条针对性的修改或护栏。在表格操作、数学和真实 PR 审查上，都超过人写的和 LLM 写的 skill，耗 token 少 1.4–42 倍。
- **[AS1Bench](https://huggingface.co/papers/2612.22634)**（腾讯）：agent 执行中有大量「快决策」：选哪个 skill、这段记忆相关吗、这一步做完了吗。基准有 15,696 题，18 个模型准确率在 44.3%–76.2%。18 个里有 17 个在「从真实 agent 轨迹里抽的题」上比改编题差，差距集中在「长轨迹是否已完成」的判断。
- **[JevAgent](https://huggingface.co/papers/2612.26255)**：把 VLM 的词表输出头换成一个线性决策头，一次前向就选出动作，不生成思维链。在 BALROG 的 6 个游戏里 4 个排第一，在 AndroidWorld 上的任务成功率超过主流手机 GUI agent。
- **[Accept, Repair, or Restart](https://huggingface.co/papers/2612.07094)**（RADA）：小模型推理时逐步评估风险，再决定接受、请大模型局部修补，还是整体重来。数学推理平均准确率比最好的协作基线高最多 4.33 个百分点。
- **[Mathes](https://huggingface.co/papers/2612.10899)**：让编程 agent 调度标准化的 3D 工具模块做单图三维场景重建，子 agent 先自审结果再交给主 agent，过往修复经验沉淀为策略。作者自建的基准上超过 GPT-6 Astra。

### 交互、推理与安全

- **[Do Loops Count as Reasoning Steps?](https://huggingface.co/papers/2612.25599)**（UIUC）：循环语言模型（同一组 Transformer 层反复用几遍来增加计算量）的每一圈在干什么？作者发现，后面的圈 42%–68% 的时候只是提高当前首选 token 的概率，只有 3%–22% 会换掉它。同等算力下，延长思维链比多转几圈更涨分。但预测很早就稳定，可以拿前几圈做投机解码（先用便宜的结果猜，再用完整计算验证）来降延迟。
- **[Concession Aversion](https://huggingface.co/papers/2612.25095)**：给 Gemma-4-31B 设「怀疑论者」人设后，60 条俄语谣言它驳倒了 59 条，60 条真话却只承认 34 条。加一句不带标签的「先核实」指令，120 条全部答对。单作者、样本小，但现象清楚。
- **[Embodied-SafeWorld](https://huggingface.co/papers/2612.21936)**（北京智源）：现有具身安全评测多看「机器人动作是否符合物理约束」，它关心「会不会伤到人」。2.16 万对危险/安全任务，9 类风险，还有自动红队。测了 23 个模型，普遍存在缺陷。
- **[Joint Hiddenness](https://huggingface.co/papers/2612.25838)**：一种拟议的监管方式是「风险加权算力许可证」，训练越大、模型风险越高，需要上交的许可证越多。作者用博弈模型说明，开发者同时隐瞒算力和风险时，分别针对单项隐瞒设计的审计率会失效；欧盟 AI 法案式的罚款上限，可能让任何审计率都无法阻止作弊。

### 视频与多模态生成

- **[Beyond Trial and Error](https://huggingface.co/papers/2612.25958)**（PixVerse-Omni，DAGroup-PKU）：一个模型原生生成 90 秒 2K 视频，可接收最多 30 张图、5 段视频、5 段音频作参考，视频注意力稀疏度最高到 99%。作者称推理成本比全精度基线低约 60%，并在 12-15 的 Artificial Analysis 文生视频榜上排第一。技术报告性质，以自评为主。
- **[Pull-Push VQ](https://huggingface.co/papers/2612.21769)**（NAVER）：VQ 分词器（把图像切成离散 token 的编码器）的最近邻选码不传梯度，所以要额外的码本损失和承诺损失。作者发现这两项损失和重建目标方向不一致，于是用高斯核把重建梯度传给每个码字：该被选的拉近，不该被选的推远。只换量化器，各个码本大小下的重建质量都更好。
- **[Noisy Latent Semantics Matter](https://huggingface.co/papers/2612.27231)**（NoLA，Meta）：VAE 有「重建好」和「好生成」之间的取舍。作者认为关键是让加了噪声的隐变量也对齐预训练表示，并处理了四个训练陷阱。方法可扩展到视频和语音。
- **[Causal PDD](https://huggingface.co/papers/2612.27215)**（NVIDIA）：少步自回归视频生成一段段地往下生成，长了会漂移。它用单阶段蒸馏同时学因果老师和双向老师，再加可学习的 KV 压缩与检索，实时生成且长时一致。代码已开源。
- **[IDEdit](https://huggingface.co/papers/2612.25016)**（Adobe）：视频编辑最难评的是「没要求改的地方有没有被改坏」。IDEdit 用掩码、深度和光流做 4D 保真评分。用它筛训练数据，FiVE-Bench 编辑准确率从 42.4% 升到 58.2%。
- **[Harmonizing Past and Present](https://huggingface.co/papers/2612.26075)**（StreamDuo，港理工）：流式视频问答里，保留历史画面会干扰对当下的感知。它让「历史老师」看压缩的字幕、「实时老师」看最近几帧，再蒸馏到一个学生模型。
- **[VideoFoundry](https://huggingface.co/papers/2612.26190)**（KAIST）：agent 根据目标基准描述去 YouTube 找视频并标注，按目标模型的表现迭代搜索词和标注策略。作者称效果比人工标注高 10.9%，成本低 10.3 倍。
- **[Lorikeet](https://huggingface.co/papers/2612.26249)**：一个模型做 13 种全景任务（拼接、感知、编辑），可直接吃消费级全景相机的双鱼眼原图。
- **[PoseSpecGS](https://huggingface.co/papers/2612.22300)**（浙大）：RGB、红外等不同传感器共享一套高斯泼溅（用大量 3D 高斯点表示场景的渲染方法）表示，不需要已知的相机外参。

### 机器人与世界模型

- **[Knowing When to Stop](https://huggingface.co/papers/2612.19947)**：关掉仿真器的「一成功就结束」之后，SmolVLA 在 Meta-World 上 52.6% 达成目标，只有 26.8% 能保持住。作者给冻结的 VLA 加一个不到 0.1 毫秒的轻量头，预测「现在停下，结果能否保持 30 步」，再用统计校准控制误停风险。保持成功率从 26.5% 升到 35.6%，执行时间少 20%。这个评测漏洞对所有 VLA 论文都有影响。
- **[Toy Challenge](https://huggingface.co/papers/2612.26079)**：107 个源自真实儿童玩具的交互任务，只给画面反馈，不给文字状态或奖励提示。能力分四级：感知、控制、探索隐藏状态、从反馈归纳规则。GPT-6.2 Astra 在感知级 100%，到归纳级只剩 60.5%。加大推理时计算，对「用已知信息」的帮助远大于「主动获取信息」。
- **[Cosmos-Latent-Policy](https://huggingface.co/papers/2612.23913)**（NVIDIA）：世界-动作模型（一边预测未来视频、一边出动作的机器人策略）贵在要生成视频。它只训一组约 100 万参数的查询向量，从 Cosmos 视频模型的隐状态里读出运动先验，再接一个动作专家。参数 9B，超过 16B 的原模型；动作延迟最多低 5 倍。真机 5 个任务平均成功率 81.0%，最好基线 54.5%。
- **[What Should a Planner Tell an Action Model?](https://huggingface.co/papers/2612.23105)**：规划用的 VLM 给执行用的 VLA 传文字，传什么才有用？在 6 个 VLA 家族上逐因素对照：画面里已经看得到的细节没用，只有 VLA 看不到的信息（且训练时就见过）才有帮助。
- 其余机器人论文：[Grounding Dexterous World Action Models](https://huggingface.co/papers/2612.24998)（Sage-DexMan）（灵巧手，真机比最强基线高 16.7 个百分点）、[BEEP](https://huggingface.co/papers/2612.14252)（Google，13 个基准中领先 12 个）、[Cardea](https://huggingface.co/papers/2612.27229)（学习每步多信任想象的未来）、[RehearseBot](https://huggingface.co/papers/2612.24939)（先在物理沙盒彩排，长任务成功率 75% 对 40%）、[PLAMI](https://huggingface.co/papers/2612.19034)（agent 监控 VLA，推理成本低 3.6 倍）、[Residual Ordered Action Tokenization](https://huggingface.co/papers/2612.00919)（ROAT）（动作分词，仿真成功率比 OAT 高 9.5 个百分点）、[FullDexArt](https://huggingface.co/papers/2612.19799)（全身操作带关节物体的合成数据）、[AuraWorld](https://huggingface.co/papers/2612.26709)（agent 自审数据来训练代码世界的渲染器）。

### 其他

- **[Theta](https://huggingface.co/papers/2612.25075)**：把神经网络的权重本身当数据，在 5 万个开源模型、1,700 亿个「权重 token」上预训练 Transformer 自编码器。可以把任意网络压缩 2 倍到一个可微的隐空间，再解码回能用的权重。同等算力下，模型做大比多喂数据更有用。
- **[Digital World Models](https://huggingface.co/papers/2612.26213)**：把云基础设施的负载、API 调用和遥测当作动力系统来建模，用于提前预测故障。1.3M 和 8.0M 参数的两个模型，胜过 29 种预测模型（包括最大 2.5B 参数的时间序列基础模型）。这是作者第一轮研究，只在自己的场景负载上验证。

## 本期观察

**「不改模型、只改外面那层」成了 agent 改进的主战场。** 今天至少四篇在做这件事，切入点各不相同。BOXBOX 让 agent 在任务进行中自己决定何时改 harness；NavRSI 在任务分和成本、安全之间做多目标搜索；SkillRefiner 只用历史轨迹离线改 skill；AuraWorld 让 agent 自审训练数据。BOXBOX 有个反直觉的对照：离线优化出来的 harness 迁移到新任务上，比完全不改还差（1.28 倍对 1.44 倍）。这提示「在当前任务里边做边改」可能比「事先调好一个通用版本」更靠谱。四篇来自不同团队，算是独立的信号。

**评测开始盯「流程里的小判断」，而不只是最终答案。** What Matters Right Now? 问的是「用户会看哪一行」，AS1Bench 问的是「agent 判断这一步做完了没有」，Knowing When to Stop 问的是「机器人什么时候该停手」。三篇都发现，现有模型在这类局部判断上明显弱于整体任务表现，而且这些弱点被原有的评测方式掩盖了。比如仿真器自动判成功，就藏住了 VLA「做完又弄坏」的问题。

**「主动获取信息」是一道独立的坎。** Toy Challenge 里，最强模型在「看得到就能答」的题上满分，在「要动手试探才能知道」的题上大幅掉分；加推理时计算，帮的主要是前者。What Should a Planner Tell an Action Model? 从另一面印证了这一点：只有对方看不到的信息才值得传。两篇都在说：模型擅长处理给定的信息，不擅长判断自己缺什么、去哪里找。

## 留给后续的问题

- 用户注意力预测能不能做成一个小而专的模型，挂在任何助手前面重排回答，而不影响主模型的工具调用能力？
- BOXBOX 的收益是在 GPT-5.6 Luna 上测的。agent 自改 harness 的能力，是否也随模型变弱而迅速失效？
- 「做完又弄坏」的问题在其他 agent 场景（比如代码 agent 改完测试通过后继续改）里有多普遍？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.11568](https://huggingface.co/papers/2612.11568) | What Matters Right Now? Unpacking Attention Misalignment in Multi-Turn Human-AI Interaction |
| [2612.25958](https://huggingface.co/papers/2612.25958) | Beyond Trial and Error: A Paradigm Shift toward Reliable Omni-Modal Video Generation |
| [2612.21769](https://huggingface.co/papers/2612.21769) | Pull-Push Vector Quantization: Learning Every Code without Auxiliary Losses |
| [2612.21936](https://huggingface.co/papers/2612.21936) | Embodied-SafeWorld: A Comprehensive Benchmark for Human-Centric Safety in Embodied AI |
| [2612.23913](https://huggingface.co/papers/2612.23913) | Cosmos-Latent-Policy: Video Foundation Model is Action Policy Learner in Latent Space |
| [2611.09218](https://huggingface.co/papers/2611.09218) | BOXBOX: Recursive Harness Self-Improvement for Long-Running Performance Optimization |
| [2612.26190](https://huggingface.co/papers/2612.26190) | VideoFoundry: A Self-Evolving Agentic Data Engine for Scalable Video Collection and Annotation |
| [2612.26075](https://huggingface.co/papers/2612.26075) | Harmonizing Past and Present: Streaming Video Understanding via Complementary On-Policy Self-Distillation |
| [2612.26079](https://huggingface.co/papers/2612.26079) | Toy Challenge: How Well Have Visual Agents Mastered Basic Action Abilities? |
| [2612.26709](https://huggingface.co/papers/2612.26709) | AuraWorld: An Agent Harness for Self-Evolving Code to World |
| [2612.24998](https://huggingface.co/papers/2612.24998) | Grounding Dexterous World Action Models in Physical Representations |
| [2612.14252](https://huggingface.co/papers/2612.14252) | Follow the BEEP: Belief over Entities for Embodied Spatial Perception |
| [2612.22634](https://huggingface.co/papers/2612.22634) | AS1Bench: Evaluating System-One Decisions Across the Agent Lifecycle |
| [2612.10899](https://huggingface.co/papers/2612.10899) | Mathes: Multi-Agent Tool Harness Framework with Evolving Strategies for Agentic Single-view 3D Reconstruction |
| [2612.22300](https://huggingface.co/papers/2612.22300) | PoseSpecGS: Pose-Aligned Multimodal Gaussian Splatting with Spectrum-Response Rendering |
| [2612.27231](https://huggingface.co/papers/2612.27231) | Noisy Latent Semantics Matter: Pushing the Reconstruction-Diffusability Frontier of VAEs for Multimodal Synthesis |
| [2612.27215](https://huggingface.co/papers/2612.27215) | Causal Parallel Decoding Distillation for Few-Step Autoregressive Video Generation |
| [2612.25075](https://huggingface.co/papers/2612.25075) | Theta: A Foundation Model of Neural Networks |
| [2612.26255](https://huggingface.co/papers/2612.26255) | JevAgent: Bringing Decision Models into Agent Systems |
| [2612.25016](https://huggingface.co/papers/2612.25016) | IDEdit: IDentity-Preserving Post-Training for Faithful Video Editing |
| [2612.25599](https://huggingface.co/papers/2612.25599) | Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models |
| [2612.19947](https://huggingface.co/papers/2612.19947) | Knowing When to Stop: Risk-Controlled Internal Stopping for Vision-Language-Action Policies |
| [2612.22969](https://huggingface.co/papers/2612.22969) | SkillRefiner: Offline Skill Refinement from Historical Agent Traces |
| [2612.25663](https://huggingface.co/papers/2612.25663) | NavRSI: Navigating Multi-Objective Recursive Self-Improvement of Agent Harnesses |
| [2612.26249](https://huggingface.co/papers/2612.26249) | Lorikeet: A Unified Multimodal Model for Panoramic Photography, Perception, and Editing |
| [2612.24939](https://huggingface.co/papers/2612.24939) | RehearseBot: Specification-Grounded Rehearsal in Physical Sandboxes for Agentic Manipulation |
| [2612.25838](https://huggingface.co/papers/2612.25838) | Joint Hiddenness in Risk-Weighted Compute Permit Enforcement |
| [2612.23105](https://huggingface.co/papers/2612.23105) | What Should a Planner Tell an Action Model? An Empirical Study of Context Conditioning in Vision-Language-Action Models |
| [2612.25095](https://huggingface.co/papers/2612.25095) | Concession Aversion: Why Skeptical Language Model Personas Reject True Claims |
| [2612.27229](https://huggingface.co/papers/2612.27229) | Cardea: Learning How Much Robot Policies Should Rely on Imagination |
| [2612.00919](https://huggingface.co/papers/2612.00919) | Residual Ordered Action Tokenization |
| [2612.19799](https://huggingface.co/papers/2612.19799) | FullDexArt: Full-Body Dexterous Manipulation of Articulated Objects |
| [2612.19034](https://huggingface.co/papers/2612.19034) | PLAMI: Efficient Robot Agents for Long-Horizon Manipulation |
| [2612.26213](https://huggingface.co/papers/2612.26213) | Digital World Models: Foresight on Cloud by Learning the Physics of Infrastructure |
| [2612.07094](https://huggingface.co/papers/2612.07094) | Accept, Repair, or Restart: Step-Level Risk-Aware SLM-LLM Collaboration |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日早班（12-17 周四 07:57 UTC，systemd `digest-hf-am` 触发）。开跑时 `runlog check` 只报本任务 `start` 未 `done`（进行中），无空缺。上一份是 12-16 晚班 dec16b（基线快照 `~/fetch-cache/hf86/`，12-16 17:42）。
> **读取时刻**：12-17 07:57 UTC，快照 `~/fetch-cache/hf87/`（`cp -rp`，保留 mtime）。

#### 桶读数（id 集合差，相对 hf86）

| 桶 | 12-16 17:42 | 12-17 07:57 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-11（周五） | 50 | 50 | 0 | 0 |
| 12-14（周一） | 48 | 48 | 0 | 0 |
| 12-15（周二） | 48 | 48 | 0 | 0 |
| 12-16（周三） | 32 | **39** | **7** | 0 |
| 12-17（周四） | 非列表 | **28** | **28** | — |

#### 抓取前的预测（`hf87/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-16 桶 | 点 42，[34,55] | 39 | 成立 |
| 12-15 桶 | +0–2 | +0 | 成立 |
| 12-14 / 12-11 桶 | +0–1 | +0 | 成立 |
| 12-17 桶 | 小列表 [0,25] 或非列表 | 28 | **否证**（高于上限） |
| A | 点 15，[5,35] | 35 | 成立（压上限） |
| 消失 | 0–2 | 0 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf86` 新出现的 id | 35 |
| B | 5 个桶里没被 11–12 月任何 HF digest 引用过的 id | 35 |
| B − A / A − B | | 0 / 0 |

全部 35 篇逐条写入总览表与参考文献。

#### 全文与配图

- What Matters Right Now?（2612.11568）：HF `.md` 正常（146,163 字节）。Table 1、Table C.6 数字从 arXiv HTML（保留 MathML `alttext`）逐格核对。图为 `<object data>` 引用的 SVG：`2612.11568v1/fig1_attention_misalignment.svg`、`fig3a_focal_position.svg`，cairosvg 转 PNG（宽 1400，白底）。
- BOXBOX（2611.09218）：HF `.md` 返回 HTML 外壳（59,872 字节，以 `<!doctype html>` 开头），降级到 arXiv HTML（`v4`）。Table 1–3 数字从 HTML 核对。图 4 取 `<img src>` 的 `2611.09218v4/boxbox-mechanism.png`（180,540 字节，PNG 头正常）；图 1a 取 `boxbox-speedup-vs-time.svg` 转 PNG。
- 其余 33 篇只依据 HF API 摘要写作。
- 「agent 自改 harness」4 篇来自不同团队（微软/南大等、UCSB、OpenHands、NoizAI），按 4 个独立信号计。

---

**落盘核验（照抄脚本输出）**：① ids cited 35 not in window []（checked 12-17 08:13 UTC vs snapshot hf87 5 buckets）· ② References label↔title mismatches 0（初次 12 条：总览表与正文用了方法名 PixVerse-Omni、StreamDuo、Sage-DexMan、NoLA VAE、ROAT、RADA 作链接文字，已改为英文原题前半，方法名放括号）· ③ figs referenced 4 unresolved [] unreferenced [] · ④ table rows 35 upvote mismatches [] · ⑤ 不在 bib 0 []（初次 27 条，因入库尚未跑完；跑完后复核为 0）。入库 35/35（3623 → 3658，逐 id 后台，0 重试；第一批后台任务在 26/35 时触及 10 分钟上限被终止，余下 9 个另起一批补完）。

</details>
