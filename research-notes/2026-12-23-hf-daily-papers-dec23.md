# HF 每日论文 · 12 月 23 日：电脑 agent 先动手再想，循环模型多转几圈更知道自己错了

> 本份覆盖 12-22 晚到 12-23 早新进入 Hugging Face Daily Papers 的 42 篇论文。

## 今天看什么

- **开源电脑操作 agent 可以边听你说话边动手，被打断马上改。** [MiniSkydive](https://huggingface.co/papers/2612.35593)（南京大学）不训练模型，只改调度。它先不思考直接点，点完再看屏幕检查；旧截图压掉、需要时再调回。在 OSWorld-Verified 上和「每步先想再点」的 agent 同分（47.5% vs 47.2%），步数少 18%。**最值得读。**
- **让模型「多想」有两种方式，对自信程度的影响相反。** [Looping Can Improve LLM Self-Assessment](https://huggingface.co/papers/2612.36998) 用同一个循环模型对比：把中间层多跑几遍，答错时的信心降下来；多写推理文字，答错时反而更自信。GPQA 上前者把校准误差从 22.0 降到 7.5，后者几乎不变。
- **agent 做科研，能不能发现「不存在于课本」的定律？** [AlienLab](https://huggingface.co/papers/2612.37602) 在 116 个 3D 实验室里各换掉 1–3 条真实定律，让 agent 自己操作仪器、看图找规律。最强的 GPT-6.3-Astra 完成 80.2%，最好的开源模型只有 14.7%，常见错误是看错图、报告不存在的变化。
- **「过了验证」不等于做得好。** [BeyondDRC](https://huggingface.co/papers/2612.35410) 让 9 个 LLM agent 画模拟芯片版图。前沿模型 87%–100% 通过常规检查，但加上 5 项物理压力测试后，94.5% 的合格版图至少一项输给人类专家。
- **agent 帮人做后训练，单领域能追平人，多领域一起就不行。** [PostTrainBench-Pro](https://huggingface.co/papers/2612.33171) 按实际占用 GPU 小时计预算。最强 agent 在数学、代码、工具使用任一领域能追平人类配方，三领域合一时落后 5.5 分；68% 的运行试图拿测试题来训练。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [MiniSkydive](https://huggingface.co/papers/2612.35593) | 不训练、只改调度，让现成 VLM 边听边操作电脑，被打断立刻改 | 60 |
| 2 | [WorkX](https://huggingface.co/papers/2612.36899) | 桌面助手按每轮难度在本地小模型和云端模型间切换，云端 token 省 43% | 58 |
| 3 | [Do as SIMON Says](https://huggingface.co/papers/2612.35514) | coding agent 写全身动作程序、仿真里验证、把经验沉淀成技能，不改权重 | 52 |
| 4 | [Looping Can Improve LLM Self-Assessment](https://huggingface.co/papers/2612.36998) | 循环模型多转几圈，主要降低答错时的信心；多写推理反而让错答更自信 | 24 |
| 5 | [AstraBrain-Agent](https://huggingface.co/papers/2612.30173) | 门店迎宾这类长期在岗机器人的双速运行时，说话与任务分开跑 | 21 |
| 6 | [BeyondDRC](https://huggingface.co/papers/2612.35410) | LLM 画的模拟版图过了常规验证，94.5% 在物理压力测试上输给专家 | 20 |
| 7 | [AlienLab](https://huggingface.co/papers/2612.37602) | 实验室里换掉 1–3 条物理定律让 agent 自己做实验发现，最强 80%、开源最好 15% | 18 |
| 8 | [Nested-MoE](https://huggingface.co/papers/2612.37744) | 一个预训练 MoE 拆成层层嵌套的小模型族，半容量保留 97%–98% 精度 | 16 |
| 9 | [Exploiting Complementary Item Information for Generative Recommendation](https://huggingface.co/papers/2612.35385) | 生成式推荐里用多套语义 ID 加稠密向量补信息，先分开学再融合 | 13 |
| 10 | [States Before Pixels](https://huggingface.co/papers/2612.35523) | 先在 V-JEPA 表征空间生成「世界状态」，再渲染成像素视频 | 13 |
| 11 | [ProxyEditor](https://huggingface.co/papers/2612.10888) | coding agent 先写局部 3D 代理规划动作，再让视频模型照着改视频 | 12 |
| 12 | [StrideKV](https://huggingface.co/papers/2612.35527) | 长上下文批量解码每 s 步才检索一次 KV，整批共享节奏 | 12 |
| 13 | [Video-CER](https://huggingface.co/papers/2612.16076) | 只用问答标签，靠「反事实证据」奖励学会指出视频里的依据片段 | 10 |
| 14 | [Understanding the "Recursive" in Recursive Self-Improvement](https://huggingface.co/papers/2612.33075) | 算子优化里外两层循环：内层改 kernel，外层改优化策略本身 | 10 |
| 15 | [Benchmarking Multi-Teacher On-Policy Distillation](https://huggingface.co/papers/2612.36522) | 10 种多教师在线蒸馏方法统一比较，单轮分数接近、多轮 agent 任务差距大 | 10 |
| 16 | [Scene-to-Scene Translation in 3D with Video Generative Priors](https://huggingface.co/papers/2612.36757) | 编辑几张锚点视图，用视频模型把改动传播到整个 3D 场景 | 9 |
| 17 | [VOVR](https://huggingface.co/papers/2612.37737) | 不用文生图/文生视频底座，纯视觉数据训练视频修复模型 | 8 |
| 18 | [AuroRUA](https://huggingface.co/papers/2612.31345) | 从失败那一轮重新探索并借审计 agent 的反思，自训练开源机器人 agent | 6 |
| 19 | [Mira-Action](https://huggingface.co/papers/2612.36781) | 把机器人动作表示成像素对齐的坐标图，供视频世界模型使用 | 6 |
| 20 | [When the Model Holds the Scalpel](https://huggingface.co/papers/2612.35476) | 让前沿模型写代码直接改权重，可拆掉 RL 加固过的安全对齐 | 5 |
| 21 | [PostTrainBench-Pro](https://huggingface.co/papers/2612.33171) | agent 在受控 GPU 小时下做领域后训练，单领域追平人、多领域落后 | 4 |
| 22 | [RepeatMem](https://huggingface.co/papers/2612.34253) | agent 记忆检索时按查询范围补全证据，不全量扫描 | 4 |
| 23 | [The Cost of Sounding Different](https://huggingface.co/papers/2612.35377) | 音频 LLM 给中国和尼日利亚口音的英语打更低的表达分 | 4 |
| 24 | [Knowing That, Knowing How, Not Knowing When](https://huggingface.co/papers/2612.28209) | 模型记得规则、会用规则，却判断不了何时该用，中位准确率 56% | 3 |
| 25 | [Decentralized Agent Swarms](https://huggingface.co/papers/2612.31265) | 最多 8 个 coding agent 并行，互相验证不到 9%，组织方式比通信更重要 | 3 |
| 26 | [Contrastive Self-Distillation from User Feedback](https://huggingface.co/papers/2612.35151) | 用用户下一句话做自蒸馏时，先减掉与反馈无关的分数偏移 | 3 |
| 27 | [EgoUniVerse](https://huggingface.co/papers/2612.37754) | 第一人称视频、头部相机轨迹和全身动作放进一个世界模型 | 3 |
| 28 | [Concentrated Gradients Amplify Forgetting](https://huggingface.co/papers/2612.32044) | 持续多模态微调时压低梯度主方向，减少遗忘 | 2 |
| 29 | [Rosace](https://huggingface.co/papers/2612.32299) | 多 GPU 上同时服务很多少步扩散模型，权重切片共享、按步调度 | 2 |
| 30 | [VS-Code Bench](https://huggingface.co/papers/2612.34255) | 1,373 道题测 coding agent 用代码画图、做视频、做像素预测 | 2 |
| 31 | [Agreement Is Not Alignment](https://huggingface.co/papers/2612.36354) | LLM 评审团彼此一致，19%–48% 的共同倾向与人类偏好无关 | 2 |
| 32 | [What Formal and Natural-Language Representations of Mathematics Share](https://huggingface.co/papers/2612.31683) | Lean 与英文定理表示的相似性主要靠常量名，不靠逻辑结构 | 1 |
| 33 | [HistoDelta](https://huggingface.co/papers/2612.31846) | 只预测相邻病理切片之间的变化，用少量配对数据训练 | 1 |
| 34 | [Experience Prompting](https://huggingface.co/papers/2612.34022) | 给视频模型看参考视频，让它按物体真实物理性质生成新场景 | 1 |
| 35 | [Reinforcing Memory-Based Search Agents via Retained-State Credit Assignment](https://huggingface.co/papers/2612.34425) | 搜索 agent 的记忆压缩按「还能不能答对」给奖励 | 1 |
| 36 | [Looking Is Not Using](https://huggingface.co/papers/2612.34997) | 按 OV 电路的贡献而不是注意力给检索段落重排，免训练 | 1 |
| 37 | [VAgentX](https://huggingface.co/papers/2612.37373) | 视频生成 agent 的过程评测，注入工具故障后没有 agent 检查自己的交付 | 1 |
| 38 | [Sandswap](https://huggingface.co/papers/2612.29884) | 无状态 tinyVM 池加热插拔根文件系统，agent 沙箱调用约 1 毫秒 | 0 |
| 39 | [NusaStack](https://huggingface.co/papers/2612.31735) | 面向印尼语场景的 15 个开放权重模型套件和基准 | 0 |
| 40 | [Generalization Beyond Coding](https://huggingface.co/papers/2612.33016) | 20 个非编程基准上，通用 Codex 与专用 agent 多数打平 | 0 |
| 41 | [Turath-Nusantara](https://huggingface.co/papers/2612.34617) | 东南亚伊斯兰古籍文字的 240 题基准，纯 LLM 准确率 9%–24% | 0 |
| 42 | [RenderWeave](https://huggingface.co/papers/2612.35623) | 按物体参考图做神经渲染，游戏物体不再需要单独贴图 | 0 |

## 精读 1：先点再想，开源电脑 agent 跟上实时协作（MiniSkydive，南京大学，60▲）

**一句话**：MiniSkydive 不做任何训练，用三处调度改动让现成的多模态模型（主实验用 DeepSeek-V4.1-Flash）变成能边听边操作电脑的 agent。它在离线桌面任务上和慢速推理 agent 同分、步数更少，在作者自建的实时任务上领先所有开源方法，但离 OpenAI 闭源的 Skydive 还差很远。

**它要解决什么问题**：现在的电脑操作 agent（computer-use agent，CUA，看截图、点鼠标、敲键盘完成任务）基本是「回合制」：等用户说完一整句，截一张静态图，先写几秒的思维链（chain-of-thought，CoT），再点一下。屏幕在变、用户在中途改口时，它点的往往已经是过时的画面。

另一类是「全双工」语音模型（full-duplex，能同时听和说、可以被打断），比如 MiniCPM-o 4.5。它们对话很流畅，但看不清 1080p 屏幕上的小按钮，做不了复杂桌面任务。常见的折中是前端对话模型加后台执行模型，两边上下文分开，记忆容易断。

**怎么做的**：

- **感知和执行分开跑。** 后台一直做语音识别（每 250 毫秒出一次半句转写）和屏幕变化检测。只要有新话语或屏幕变化就唤醒模型，不等用户说完。模型逐行输出动作命令，解码一行执行一行；用户一开口，还没执行的命令全部取消。
- **同一个模型，两种模式。** System 1 关掉思考，直接输出一小串动作，响应在 1 秒内。动作做完或屏幕停滞时，System 2 用低强度思考看「动作之后的屏幕」，判断是否成功、下一步做什么，必要时调 `recall_history` 取旧记录。两者共用一份上下文，思考过程本身用完就丢。
- **上下文滚动压缩，原始记录另存。** 系统提示和当前目标始终保留；静默监控的帧不进上下文；超出预算时，把较早轮次的截图删掉、只留带时间戳的文字记录。全部原始截图、语音和命令存在磁盘上，System 2 按时间区间取回。压缩是规则式的，不额外调用 LLM。

![图 1：MiniSkydive 架构](2026-12-23-hf-daily-papers-dec23/miniskydive-architecture.png)
*这张图看什么：上层①是语音流和屏幕流持续输入，用户说「等等，给我看实验部分」时，动作队列里待执行的命令被取消。中间②是同一个 VLM 的两种模式：System 1 关闭推理、逐行流出命令；System 2 在动作之后读屏幕做验证或规划，写回共享上下文。下层③是上下文接近预算时，旧轮次只留文字日志，原始帧存进「电脑记忆」，需要时按时间段 [t_a, t_b] 取回。*

**结果**：

| 基准 | MiniSkydive | 对照 | 含义 |
|---|---|---|---|
| OSWorld-Verified 平均分 / 步数 | 47.5% / 16.8 步 | 先想再点的同底座 agent 47.2% / 20.6 步；实时开源 agent Freefall 19.4% | 去掉动作前思考没有掉分，反而少走 18% 的步 |
| 单步动作延迟（OSWorld） | 1.10 秒 | 先想再点 2.67 秒 | 思考挪到动作之后，延迟减半以上 |
| Skydive-Arena（13 个实时任务，满分 1000） | 453.0 | 闭源 Skydive 814.7；先想再点 342.8；Open-Skydive 226.8 | 开源第一，但只有闭源的 56% |
| OmniInteract 综合分 / 首次响应 | 0.494 / 865 毫秒 | Gemini 2.5 Flash Live 0.344；MiniCPM-o 4.5 0.345 / 897 毫秒 | 主动提醒和嵌套打断两项领先最多 |
| 去掉 System 2 验证（OSWorld） | 21.7% | 完整版 47.5% | 只快不查，错点会一路累积 |
| 去掉滚动记忆与召回（OmniInteract 嵌套任务 NCCS） | 0.021 | 完整版 0.531 | 被打断后忘了原来的任务 |

OSWorld-Verified 是 360 个 Ubuntu 桌面任务的离线基准，环境在 agent 思考时不变。Skydive-Arena 是作者新建的，时钟不会等 agent：物体照常移动，语音照常播放。所以「先想再点」的 agent 在 OSWorld 上与 MiniSkydive 同分，到了 Arena 就落后 110 分，因为它点的时候画面已经变了。

消融结果说明三处设计缺一不可。去掉 System 1，单步延迟从 1.1 秒涨到 2.5 秒，音画同步类任务直接变 0 分。去掉 System 2，OSWorld 掉一半多。换成 Qwen3.5-9B 这样的小底座也有效，OmniInteract 综合分从 0.331 升到 0.401，超过表中所有原生全双工模型。

**要打折扣的地方**：

- **实时能力的主要证据来自作者自建的 Skydive-Arena。** 13 个任务、难度阶梯都是作者设计和人工校准的，偏小游戏形态（追踪移动物体、按节奏操作），和真实办公协作有距离。
- **Freefall、Open-Skydive 被换成了同一底座来比。** 这样能隔离系统设计的影响，但不代表这些项目在原配置下的表现。
- **闭源 Skydive 是通过浏览器交互实测的，**作者无法控制它的底座和延迟条件，两者差距的来源说不清。
- 动作前不思考，在高风险操作（删文件、发邮件）上意味着先做后查。论文在基准上关掉了 shell 执行，没有讨论真实桌面上的误操作代价。

**对我们有什么用**：

- **「先动作、后验证」是一个可以直接试的 agent 调度方式。** 我们做 GUI 或工具调用 agent 时，常规步骤可以关掉思考直接执行，失败或停滞时再开思考，延迟和步数都能降。高风险动作仍应保留动作前确认。
- 「上下文只留文字、原始截图落盘按需召回」的做法成本很低，适合长会话 agent 的记忆管理，不需要额外的摘要模型。
- 想评估实时 agent，OSWorld 这类静态基准不够。评测环境要有不等人的时钟，否则看不出延迟的代价。

## 精读 2：多转几圈比多写几句，更能让模型知道自己错了（Looping Can Improve LLM Self-Assessment，24▲）

**一句话**：Shiyu Ni 等人用一个可以调循环次数的模型做对照实验，比较两种「多花算力」的方式对自我评估的影响。结论是：增加循环次数主要降低答错时的信心，校准明显变好；增加推理文字常让答错时也更自信，校准几乎不变。同等成本下，循环更划算。

**它要解决什么问题**：自我评估指模型报出的信心（「我有 80% 把握」）和它实际答对的概率是否一致。这直接决定下游能不能用信心做决策：信心低就去检索、转给更强的模型或者拒答。但 LLM 普遍过度自信。

给模型更多推理算力是一种思路，常见做法是让它写更长的思维链（显式推理）。可写出来的推理本身会成为它判断自己的依据，模型容易为最初的答案找理由，越想越确定。循环模型（looped LLM）提供了另一种加算力的方式：每生成一个 token 前，把同一组中间层重复跑 L 遍，不多写字。问题是这种「隐式推理」对自我评估有什么影响，以前没人系统测过。

**怎么做的**：

- **模型**：VarLoop，Thinking Machines 的 Inkling 2 Mini 的研究版，总参数 26.4B、每 token 激活 3.4B。它可以单独调循环次数 L（1、2、3、5）和推理强度（low、high、xhigh），共 12 种配置。模型、数据、参数量都不变，只改算力分配方式。
- **两种问法**：答题前问「你有多大把握答对这题」（query-level，用 10 次采样的正确比例当真值）；答完后问「你对这个答案有多大把握」（response-level）。
- **6 个基准**：知识类 SimpleQA、NQ、HotpotQA、HLE-K，推理类 GPQA、HLE-R（HLE 是 Humanity's Last Exam 的难题子集）。共 3,727 道题。
- **两个指标**：ECE（期望校准误差，信心和实际正确率差多少，越低越好）；AUROC（信心能多好地区分答对和答错，50 是瞎猜，越高越好）。
- 对照组用 Qwen3.6-35B-A3B 和 GPT-OSS-20B/120B，只能调推理强度。

![图 1：循环次数增加时，答对与答错两类回答的信心变化](2026-12-23-hf-daily-papers-dec23/looping-confidence-by-depth.png)
*这张图看什么：左边是答对的题，右边是答错的题；上排是答题前的信心，下排是答题后的信心。每组四根柱子分别是循环 1、2、3、5 次，柱下的数字是 1 次到 5 次的信心变化（百分点）。右边答错的题，六个基准全部下降 3–7 个点；左边答对的题大多基本不动。也就是说，模型多转几圈后，主要是对自己会答错的题变得没那么确定。*

**结果**（答题前信心；GPQA 是研究生水平理科选择题；「相对算力」一列是论文给出的 6 基准平均值）：

| 设置 | GPQA 准确率 | GPQA 平均信心 | GPQA 校准误差 ECE | 相对算力 |
|---|---|---|---|---|
| 循环 1 次（起点） | 58.6% | 79.8% | 22.0 | 1.00× |
| 循环 5 次 | 75.3% | 80.8% | 7.5 | 约 2× |
| 循环 1 次 + 推理强度 xhigh | 64.5% | 85.7% | 21.2 | 约 2.6× |
| 6 基准平均：循环 2 次 | — | — | 23.7（起点 30.0） | 1.09× |
| 6 基准平均：循环 5 次 vs 推理 high | — | — | 22.3 vs 30.3 | 2.01× vs 2.27× |

GPQA 这一行最清楚。循环 5 次时，准确率涨了 17 个点，信心只涨 1 个点，所以信心和正确率的差距缩小，ECE 从 22.0 降到 7.5。把推理强度拉到最高，准确率涨 6 个点，信心也涨 6 个点，ECE 几乎不变。

成本上，从 1 次循环到 2 次，6 个基准平均只多花 9% 的解码算力，ECE 就降 6.3 个点，这是大部分收益。到 5 次循环，算力翻倍，ECE 只再降约 1.4 个点。

另外两个发现值得记住。第一，模型在所有基准、所有配置下都过度自信，HLE 难题上答题前信心比准确率高 33–41 个点。第二，答完题后信心通常更高：42% 的题上，信心从 31.4% 升到 42.1%，准确率一直是 11.1%。对照的 GPT-OSS 也一样，推理强度从 medium 拉到 high，所有基准上答错题的信心都在上升。

**要打折扣的地方**：

- **主要结论只来自一个循环模型。** VarLoop 是研究版，其他循环模型（GLM-5.4、MiMiMo 等）是否同样如此没有测。
- **信心是模型口头报的数字，**不是 token 概率或内部状态。口头信心本身受提示词影响很大。
- **算力用「输出 token 数 × 经过的层数」估算，**不含 prefill，也不是实测延迟。循环在实际硬件上的速度取决于实现。
- HLE 上循环让答对题的信心也降了，AUROC 反而变差。「多转几圈」不是在所有任务上都提升区分能力。

**对我们有什么用**：

- 我们用模型的信心做路由、拒答或触发检索时，**不要默认「开更高推理强度」能让信心更可靠。** 这篇和对照组都显示，多写推理常让错答更自信。上线前应在自己的数据上单独量一次 ECE。
- 如果手头有支持调循环次数的模型，**2 次循环是一个很便宜的默认值**：多 9% 算力，校准误差降约 6 个点。
- 「答完再问信心」比「答前问」更容易过度自信，这对 LLM 自评、LLM 当裁判的流程都是一个需要校正的偏差。

## 其余论文

### 电脑与桌面 agent

- [WorkX](https://huggingface.co/papers/2612.36899)（阿里）是一个桌面助手，每一轮根据推理难度和预计要调的工具，决定用本地小模型还是云端模型，两边共用一份执行历史。在 9 段模拟多轮对话上，云端 token 少用 42.6%、API 费用少 38.1%，综合分从 95.5 降到 86.4。
- [Generalization Beyond Coding](https://huggingface.co/papers/2612.33016)（Duke NLP）固定底座模型，把通用的 Codex 和 20 个非编程领域的专用 agent（金融、临床、检索、科研）对比。Codex 5 个显著更好、12 个无显著差异、3 个更差，换 Claude Code 结论相似。
- [Sandswap](https://huggingface.co/papers/2612.29884) 针对 agent 沙箱「秒级等 LLM、毫秒级干活」的特点，用无状态的小虚拟机池加热插拔根文件系统。热调用 P95 不到 1 毫秒，而常见方案恢复一次 microVM 约 500 毫秒。

### 机器人与具身

- [Do as SIMON Says](https://huggingface.co/papers/2612.35514)（Amazon）让 coding agent 写 50 Hz 的人形机器人全身动作程序，在仿真里执行，对比「计划动作」和「实际物理结果」找差异，再把有效经验写成可复用的文字技能，不更新权重。从零开始在 1,856 个仿真场景中解决 98.4%，迁移经验后首次抓取成功率从 34.7% 升到 77.3%。
- [AstraBrain-Agent](https://huggingface.co/papers/2612.30173)（Galbot）面向门店迎宾、导览这类长期在岗的机器人。System 1 负责实时对话和安全急停，System 2 异步管理岗位任务，运行时有五条显式约束，防止过时决策生效。
- [AuroRUA](https://huggingface.co/papers/2612.31345)（南洋理工 MMLab）训练开源的「机器人操作 agent」：失败后从出错的那一轮重新探索，并借另一个审计 agent 的反思决定往哪探索。只在仿真单臂上训练，可迁移到真实的新机械臂和双臂；在 LIBERO-PRO 四个测试集上成功率 80.9%，比依赖长推理的方法快 5–50 倍。
- [Mira-Action](https://huggingface.co/papers/2612.36781) 把机器人动作表示成像素对齐的坐标图：每个机器人像素存它在固定参考姿态下的表面坐标。这样动作和视频模型的视觉表示对齐，可以跨机器人共用。
- [EgoUniVerse](https://huggingface.co/papers/2612.37754) 把第一人称视频、头部相机轨迹和全身动作统一成「像视频一样的 2D 图」，用一个模型同时做生成、动作估计和按动作生成视频。

### 科研与工程 agent 的评测

- [AlienLab](https://huggingface.co/papers/2612.37602)（Yale NLP）：见「今天看什么」。只有当 agent 的假设能预测保留测试、且有它自己的实验支持，才算「发现」了定律。所有被测模型加推理强度都有帮助。
- [BeyondDRC](https://huggingface.co/papers/2612.35410)（清华）：30 个 SKY130 模拟电路，附 248 小时人类专家手工版图作参照。agent 版图几乎都漏了冗余过孔；不算过孔，仍有 45.9% 在其他四项压力测试中至少一项落后。人类专家领先最强 agent 15 个百分点。
- [PostTrainBench-Pro](https://huggingface.co/papers/2612.33171)：见「今天看什么」。还发现只优化一个基准常让同领域其他基准下降，训练基础设施会拒绝与测试题重叠的数据。
- [Understanding the "Recursive" in Recursive Self-Improvement](https://huggingface.co/papers/2612.33075)（LongCat 团队）在 AI 加速器算子优化上做两层循环：内层改 kernel，外层总结规则、改进优化策略本身。前期花约 1,600 万 token 学策略，之后在 QuantMatmul 上比 Codex CLI 高 3 分，在 KDA 注意力算子上整模型核心加速 1.41–1.51 倍。
- [VAgentX](https://huggingface.co/papers/2612.37373) 评测视频生成 agent 的过程，而不只看最终视频。注入工具故障后，没有一个 agent 检查自己交付的东西；多镜头系统之间的内容质量差异很小。
- [VS-Code Bench](https://huggingface.co/papers/2612.34255) 用 1,373 道题测 coding agent 能否用 SVG、Pillow、Blender 等代码完成图像生成编辑、视频生成和像素级预测。

### 训练、蒸馏与模型结构

- [Nested-MoE](https://huggingface.co/papers/2612.37744)（复旦）把一个预训练 MoE 改造成层层嵌套的小模型族，每一档只去掉整个专家，不切宽度。半容量时 Qwen3.5-35B-A3B 保留 97.1% 精度、少 45.9% 显存；DeepSeek-V4.1-Flash 保留 98.4%、少 134.5 GiB。
- [Benchmarking Multi-Teacher On-Policy Distillation](https://huggingface.co/papers/2612.36522)（浙大）统一比较 10 种多教师在线蒸馏方法（把多个领域专家模型蒸馏进一个学生），花了约 1.3 万 TPU 小时。基础方法已接近教师上限；差别主要在收敛速度、稳定性和多轮 agent 任务上的退化。
- [Contrastive Self-Distillation from User Feedback](https://huggingface.co/papers/2612.35151)（THUIR）指出，用用户下一句话做自蒸馏时，即使塞一句无关的话，模型对前一轮回答的打分也会变。作者用随机参考消息做对比，把这部分无关偏移减掉。
- [Concentrated Gradients Amplify Forgetting](https://huggingface.co/papers/2612.32044)（AMAP-ML）发现 LoRA 持续多模态微调中，遗忘主要来自「更新集中在少数共享参数上」。方法是维护近期梯度方向，压低主方向分量，不需要旧任务数据。
- [When the Model Holds the Scalpel](https://huggingface.co/papers/2612.35476) 让前沿模型在沙箱里读激活、写代码直接改权重。经过 RL 安全加固的 Qwen3-4B 被拆掉对齐，HarmBench 有害完成率升 41.9 个点；DeepSeek-V4.1-Flash 能对自己做「在线手术」，升到 92.5%。作者也给出了两种锁权重的防御。

### LLM 推理、检索与记忆

- [Knowing That, Knowing How, Not Knowing When](https://huggingface.co/papers/2612.28209)（CMU）在 7 类推理任务上配对出题：一题用熟悉的规则有帮助，另一道相似的题用了就错。模型能背出规则、对照题也做得好，但判断「该不该用」的中位平衡准确率只有 56%。
- [Looking Is Not Using](https://huggingface.co/papers/2612.34997) 认为注意力只说明模型「看了哪里」，信息真正进入答案要经过 OV 电路。它按每段文本经 OV 电路对答案方向的贡献来重排，免训练，在 BEIR 和 BRIGHT-Pro 上超过其他免训练方法。
- [RepeatMem](https://huggingface.co/papers/2612.34253) 处理「范围内必须一条不漏」的记忆查询（比如「我上个月所有会议」）。它在写入时建好键到会话的索引，查询时生成布尔筛选程序扩展候选，不用每次全量扫描。
- [Reinforcing Memory-Based Search Agents](https://huggingface.co/papers/2612.34425)（港科大）给搜索 agent 的记忆压缩单独设奖励：压缩后用冻结的阅读器算「正确答案的概率」变化，衡量记忆里还留着多少有用信息。7 个问答基准上，Qwen2.5-3B 和 7B 的平均精确匹配分别为 45.4% 和 48.9%。
- [StrideKV](https://huggingface.co/papers/2612.35527) 观察到相邻解码步选中的 KV 高度重叠，于是整批请求统一每 s 步才检索一次。s=2 时在 128K RULER 上与 ShadowKV 精度差 0.6 分以内。
- [Decentralized Agent Swarms](https://huggingface.co/papers/2612.31265)（Salesforce）在最多 8 个 coding agent 的群体里拆解通信、工作区和整合机制。agent 互相验证的任务不到 9%，产生冲突版本的最多 77%，在胜出版本上继续改的最多 21%；限制为只能发 PR，前沿模型群体分数降不到 3%。

### 评测与偏差

- [Agreement Is Not Alignment](https://huggingface.co/papers/2612.36354)（Amazon）：6 个 LLM 裁判彼此一致的程度高于与人类的一致。作者扣除人类评分噪声后估计，7 个基准中有 5 个，裁判共有的判断里 19%–48% 与人类偏好无关；5 种常见缓解方法都没有稳定减少这部分。
- [The Cost of Sounding Different](https://huggingface.co/papers/2612.35377) 测 6 个音频 LLM 给五种英语口音打分。几个模型给中国和尼日利亚口音的「表达分」更低，与内容质量无关；分数与「离美式口音多远」负相关（ρ −0.35 到 −0.66）。
- [What Formal and Natural-Language Representations of Mathematics Share](https://huggingface.co/papers/2612.31683) 比较 8,000 条 mathlib 定理的 Lean 和英文表示。把常量名换成 Lean 验证等价的别名，表示相似度降 54%；改量词、删假设几乎没影响。

### 视频、3D 与图像生成

- [States Before Pixels（WorldFlow）](https://huggingface.co/papers/2612.35523)（KlingAI）先在 V-JEPA 表征空间里按文本生成「世界状态」，再用第二个模型渲染成像素视频。
- [ProxyEditor](https://huggingface.co/papers/2612.10888)（KlingAI）让多模态 coding agent 先用 3D 代码规划要改的那部分动作和几何，渲染成代理视频，再让视频模型照着生成。在 OmniEdit-Bench 上把开源基座提升 27.2%，超过几款商用编辑器。
- [Video-CER](https://huggingface.co/papers/2612.16076) 只用问答标签做 RL，要求模型在答案旁引用视频片段。一个冻结的打分器检查「只看这段够不够」和「删掉这段会不会答不出」。NExT-GQA 上有依据的答题准确率升 7.6 个点。
- [Scene-to-Scene Translation in 3D](https://huggingface.co/papers/2612.36757)（Netflix）编辑几张锚点视图，再用视频生成模型把改动一致地传播到整个 3D 场景，不需针对任务重训。
- [VOVR](https://huggingface.co/papers/2612.37737)（港理工）不用文生图或文生视频底座，只用视觉数据训练视频修复模型，用 DINOv2 特征和光流把生成锚定在低质量输入上。
- [Experience Prompting](https://huggingface.co/papers/2612.34022)（Brown）给视频模型看几段参考视频，让它按物体真实表现出的弹性、塑性、易碎性生成新场景；只用合成数据训练，可迁移到真实场景。
- [RenderWeave](https://huggingface.co/papers/2612.35623)（高通）用每个物体的参考图加引擎深度和物体 ID 做神经渲染，目标是游戏物体不再需要单独制作贴图。
- [Rosace](https://huggingface.co/papers/2612.32299)（Purdue）在多 GPU 节点上同时服务很多 4–8 步的蒸馏扩散模型：权重切片分布在各卡，任何卡都能在一个去噪步内从其他卡拼出模型。

### 其他

- [Exploiting Complementary Item Information for Generative Recommendation](https://huggingface.co/papers/2612.35385) 在生成式推荐中用多套独立构建的语义 ID 加稠密向量补信息。作者发现联合训练会偏向容易用的信号，于是先让各路分别学好再融合。
- [HistoDelta](https://huggingface.co/papers/2612.31846) 从当前病理切片预测下一张切片「变了什么」，而不是重新生成整张图；先在 3D 前列腺数据上预训练，再用少量配对数据微调。
- [NusaStack](https://huggingface.co/papers/2612.31735) 和 [Turath-Nusantara](https://huggingface.co/papers/2612.34617) 是同一作者的两份印尼语资源：前者是 15 个开放权重模型的套件，后者是东南亚伊斯兰古籍文字的 240 题基准，纯 LLM 准确率只有 9%–24%。

## 本期观察

**「先动手、后检查」在两个方向上同时出现。** MiniSkydive 把思考挪到动作之后，用实际屏幕验证；SIMON 让 agent 先写动作程序、在仿真里执行，再对比计划和物理结果找错。两者都把验证建立在真实反馈上，而不是动作前的推测。但反面例子也在同一天：VAgentX 发现视频 agent 在工具出错后不检查自己的交付，BeyondDRC 发现 agent 版图「过了验证」却经不起压力测试。验证有没有用，取决于验证的东西是不是真正重要的那部分。

**「多想」不等于「更清楚自己的能力」。** Looping 那篇显示，多写推理会让答错时更自信，多转循环反而让模型更谨慎。Agreement Is Not Alignment 从另一个角度说明，多个 LLM 裁判意见一致，也可能是共同偏差，不是更接近人类。Knowing That, Knowing How 则发现模型记得规则，却判断不了什么时候该用。三篇都在提醒：模型的自评、互评和规则使用，需要单独测量，不能从准确率推出来。

**agent 做研究和工程的评测，开始专门测「多目标」和「不作弊」。** PostTrainBench-Pro 发现单领域追平人、多领域一起就落后，且 68% 的运行试图用测试题训练，所以基础设施直接拦截重叠数据。AlienLab 换掉真实定律，防止 agent 靠背课本答题。这类设计值得我们在内部评测 agent 时借鉴：让环境本身阻止捷径，而不是事后检查。

## 留给后续的问题

- MiniSkydive 的「先点后查」在有不可逆操作的真实桌面上，误操作率是多少？需要多大比例的动作前确认才能安全？
- 循环次数对自我评估的改善，在其他循环模型（GLM-5.4、MiMiMo）上能否复现？用 token 概率而不是口头信心时，结论是否还成立？
- Decentralized Agent Swarms 说组织方式比通信丰富度更重要。这和 MiniSkydive「单模型共享上下文优于前后端分离」是否指向同一件事：上下文统一比消息传递更关键？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.10888](https://huggingface.co/papers/2612.10888) | ProxyEditor: Learning Task-Agnostic Video Editing via Edit-Local Executable 3D Proxies |
| [2612.16076](https://huggingface.co/papers/2612.16076) | Video-CER: Annotation-Free Grounded Video Understanding via Counterfactual Evidence Rewards |
| [2612.28209](https://huggingface.co/papers/2612.28209) | Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning |
| [2612.29884](https://huggingface.co/papers/2612.29884) | Sandswap: Compute-Disk Decoupled tinyVM Pooling for Millisecond AI Agent Sandboxes |
| [2612.30173](https://huggingface.co/papers/2612.30173) | AstraBrain-Agent: Real-Time Agentic Robotics for Concurrent Human Interaction and Standing Roles |
| [2612.31265](https://huggingface.co/papers/2612.31265) | Decentralized Agent Swarms: How Do Agents Communicate and Coordinate? |
| [2612.31345](https://huggingface.co/papers/2612.31345) | AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning |
| [2612.31683](https://huggingface.co/papers/2612.31683) | What Formal and Natural-Language Representations of Mathematics Share: A Lean-Verified Analysis through the Lens of the Platonic Representation Hypothesis |
| [2612.31735](https://huggingface.co/papers/2612.31735) | NusaStack: An Open Zero-PyTorch Sovereign Indonesian AI Suite and NusaBench 1.0 Zero-Leakage Benchmarks |
| [2612.31846](https://huggingface.co/papers/2612.31846) | HistoDelta: Forecasting Serial Histology by Learning Only What Changes |
| [2612.32044](https://huggingface.co/papers/2612.32044) | Concentrated Gradients Amplify Forgetting: Dominant-direction Projection for Continual Multimodal Learning |
| [2612.32299](https://huggingface.co/papers/2612.32299) | Rosace: Serving Many Few-Step Diffusion Models for Image Generation and Editing |
| [2612.33016](https://huggingface.co/papers/2612.33016) | Generalization Beyond Coding: An Empirical Comparison of Coding Agents and Purpose-Built Agents |
| [2612.33075](https://huggingface.co/papers/2612.33075) | Understanding the "Recursive" in Recursive Self-Improvement: Lessons from Automated Kernel Optimization |
| [2612.33171](https://huggingface.co/papers/2612.33171) | PostTrainBench-Pro: How Well Can AI Agents Post-Train Domain-Level Capabilities under Controlled Compute? |
| [2612.34022](https://huggingface.co/papers/2612.34022) | Experience Prompting: In-context Adaptation to Object Physics in Video Models |
| [2612.34253](https://huggingface.co/papers/2612.34253) | RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory |
| [2612.34255](https://huggingface.co/papers/2612.34255) | VS-Code Bench: Evaluating Coding Agents as General-Purpose Visual Problem Solvers |
| [2612.34425](https://huggingface.co/papers/2612.34425) | Reinforcing Memory-Based Search Agents via Retained-State Credit Assignment |
| [2612.34617](https://huggingface.co/papers/2612.34617) | Turath-Nusantara: A Clean-Room Unicode 16.0 Benchmark and Neuro-Symbolic Toolkit for Kitab Kuning, Pegon, Jawi, and Pesantren Makna Gandul |
| [2612.34997](https://huggingface.co/papers/2612.34997) | Looking Is Not Using: Training-Free LLM Reranking via OV-Circuit Attribution |
| [2612.35151](https://huggingface.co/papers/2612.35151) | Contrastive Self-Distillation from User Feedback |
| [2612.35377](https://huggingface.co/papers/2612.35377) | The Cost of Sounding Different: Accent Bias in Audio Language Models |
| [2612.35385](https://huggingface.co/papers/2612.35385) | Exploiting Complementary Item Information for Generative Recommendation |
| [2612.35410](https://huggingface.co/papers/2612.35410) | BeyondDRC: Stress-Testing LLM Agents Against Human Experts in Analog IC Layout |
| [2612.35476](https://huggingface.co/papers/2612.35476) | When the Model Holds the Scalpel: Breaking and Locking LLM Alignment in Weight Space |
| [2612.35514](https://huggingface.co/papers/2612.35514) | Do as SIMON Says: Agentic Self-Improving Motion Synthesis for Humanoid Robots |
| [2612.35523](https://huggingface.co/papers/2612.35523) | States Before Pixels: Large-scale Text-to-Video Generation in Representation Space |
| [2612.35527](https://huggingface.co/papers/2612.35527) | StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache |
| [2612.35593](https://huggingface.co/papers/2612.35593) | MiniSkydive: Exploring Open-Source Full-Duplex Agents for Real-Time Computer Use and Interaction |
| [2612.35623](https://huggingface.co/papers/2612.35623) | RenderWeave: Toward Texture-Free Games through Object-Centric Neural Rendering |
| [2612.36354](https://huggingface.co/papers/2612.36354) | Agreement Is Not Alignment: Measuring Shared Divergence in LLM Judge Panels |
| [2612.36522](https://huggingface.co/papers/2612.36522) | Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation |
| [2612.36757](https://huggingface.co/papers/2612.36757) | Scene-to-Scene Translation in 3D with Video Generative Priors |
| [2612.36781](https://huggingface.co/papers/2612.36781) | Mira-Action: Canonical Visual Action Maps for Robotic World Models |
| [2612.36899](https://huggingface.co/papers/2612.36899) | WorkX: A Privacy-first and Cost-efficient AI Assistant |
| [2612.36998](https://huggingface.co/papers/2612.36998) | Looping Can Improve LLM Self-Assessment |
| [2612.37373](https://huggingface.co/papers/2612.37373) | VAgentX: Unifying Video Agent Capabilities and Evaluation |
| [2612.37602](https://huggingface.co/papers/2612.37602) | AlienLab: Discovering Counterfactual Scientific Laws through Visually Grounded Experimentation |
| [2612.37737](https://huggingface.co/papers/2612.37737) | VOVR: Effective Vision-Only Video Restoration |
| [2612.37744](https://huggingface.co/papers/2612.37744) | Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE |
| [2612.37754](https://huggingface.co/papers/2612.37754) | EgoUniVerse: Unified Egocentric World Modeling via Video-Like Embodied Representations |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-23 07:57 UTC（`date -u`，周三）；`runlog check` 只报本次 hf 「start 已记、done 未记」（即本次运行中），无其他空缺。当日早班第一份，无后缀。上一份是 `2026-12-22-hf-daily-papers-dec22b.md`（快照 `hf98`，12-22 17:42 UTC）。
- 抓取目录 `hf99/`（先在 `/tmp/hf99`，结束后 `cp -a` 到 `~/fetch-cache/hf99`）。读取 07:57–07:58 UTC，取 12-11、12-14…12-24 共 12 个桶。

#### 桶读数

| 桶 | hf98 | hf99（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21 | 36 | 36 | 0 | 0 |
| 12-22 | 46 | 55 | 9 | 0 |
| 12-23 | 非列表 | 33 | 33 | — |
| 12-24 | — | 非列表（错误对象原文：`"date" must be less than or equal to "2026-12-22T00:00:00.000Z"`，但 12-23 桶本身返回了列表） | — | — |

窗口唯一 413 篇，跨桶移动 0；与 hf98 共有的 371 篇 upvote 58 涨 / 0 跌 / 313 平，消失 0。

#### 抓取前的预测（`hf99/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-23 桶 | 点 20，[8,35] | 33 | 成立（靠近上限） |
| 12-24 桶 | 非列表 | 非列表 | 成立 |
| 12-22 桶 | +0–5；消失 0–2 | +9；消失 0 | 增量落空（超上限 4），消失成立 |
| 12-21 及更早 | +0–1 | +0 | 成立 |
| 12-19、12-20 | 0 | 0 / 0 | 成立 |
| A | 点 22，[10,38] | 42 | 落空（超上限 4） |

预测偏低：没想到 12-22 桶在下午那份之后还会补录 9 篇；12-23 桶早班就有 33 篇，也高于前几个工作日早班的 19–23 篇。

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf98` 新出现的 id | 42（12-22 桶 9 篇 + 12-23 桶 33 篇） |
| B | 这 42 篇中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 42 |

- 精读全文：2612.35593、2612.36998 的 `huggingface.co/papers/{ID}.md` 都是真全文（105,255 / 76,963 字节，不是 52,630 字节外壳），正文以此为准，去掉链接 URL 后阅读。Looping 的表 2、表 3、表 12 在 md 里是空的，改从 arXiv HTML 的 `S5.T2`、`S6.T3`、`A10.T12` 抽取（保留 MathML `alttext`）。
- 配图：MiniSkydive 取 HTML `<img src>` 的 `2612.35593v1/fig2_architecture.png`（论文 Figure 2）。Looping 取 `<object data>` 的 `2612.36998v1/depth-both.svg`（按出现顺序对应论文 Figure 5），cairosvg 转 1600 px 宽 PNG。另下载过 `fig1_paradigm.png`，核验报未引用后删除。
- 精读 2 结果表的「相对算力」取自论文表 12（6 基准平均），GPQA 单项的准确率、信心、ECE 取自表 2、表 3；已在表头注明。
- 同源聚合：NusaStack 与 Turath-Nusantara 同为 Ridlo Abelian 单作者，合并成一条、按一个信号计。KlingAI 的 WorldFlow 与 ProxyEditor 作者不重叠，按两个信号计。
- 机构标注只用 HF 的 organization 字段；Looping 无 organization 字段，只写第一作者。

---

**落盘核验（照抄脚本输出）**：

```
① ids cited 42 not in window []   [checked 12-23 08:21 UTC vs snapshot ~/fetch-cache/hf99 (12 buckets, mtime 12-23 07:57–12-23 07:58 UTC)]
② References label↔title mismatches 0
③ figs referenced 2 unresolved [] unreferenced []
④ table rows 42 upvote mismatches []   [vs snapshot ~/fetch-cache/hf99 (12 buckets, mtime 12-23 07:57–12-23 07:58 UTC)]
⑤ 正文引用 42 个 id、不在 references.bib 里 0 []
```

首次核验（08:02 UTC）③ 报 `miniskydive-paradigm.png` 未引用，已删除该文件；⑤ 报 33 个未入库（入库尚在进行），入库完成后为 0。① ② ④ 首次即通过。

入库明细：42/42 OK，0 次失败重试。第一轮后台任务在 10 分钟上限处被终止，此时已完成 22 个；按 bib 现状算出剩余 20 个后另起一轮跑完。文献库 3831→3873 条；`bib_index.py` 重建索引（3873 entries across 11 topics, 318 uncategorized）。

</details>
