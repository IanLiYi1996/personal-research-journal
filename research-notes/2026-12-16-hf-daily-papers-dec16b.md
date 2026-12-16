# HF 每日论文 · 12 月 16 日下午：多 agent 越多越错，问题出在「重复说大家都知道的事」

> 本份覆盖 12-16（周三）下午新进 Hugging Face Daily Papers 的 11 篇论文。同日上午那份见 [[2026-12-16-hf-daily-papers-dec16]]。

## 今天看什么

- **多 agent 讨论会「随大流」，而且 agent 越多越严重。** [More Agents, More Echo](https://huggingface.co/papers/2612.24280) 发现，关键事实只在某一个 agent 手里时，讨论里大家反复说共有的事实，结论被带偏。作者的修法是先交换每条事实的 8 字节指纹，只转述别人没有的那几条。Gemma 的正确率从 30% 升到 94%，token 反而更少。**最值得读。**
- **agent 的长期记忆该学会说「不确定」。** [CertMem](https://huggingface.co/papers/2612.24625) 把记忆冲突交给数据库里的「确定答案」理论处理：证据排不出先后时，直接回答「无法确定」并给出原因。在依赖变化和删除最多的 MEME 基准上，错答率从基线的 19%–51% 降到 4%–7%。它和上一篇出自同一个团队。
- **推理引擎不支持的新架构，也能自动编译出高效推理。** [No More Engine Support Required](https://huggingface.co/papers/2612.18018)（InferGen）把训练时的 forward 自动改写成增量解码，30 秒内生成。在已支持的模型上，吞吐和原生 vLLM 持平。
- **空间推理基准可能在「不看图也能答」。** [EgoShift](https://huggingface.co/papers/2612.20218) 发现，只看「相机转了多少度」就能拿 72% 的分。把这条捷径堵上后，相机转 90° 或 180° 时，没有一个前沿模型超过 50%。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [CertMem](https://huggingface.co/papers/2612.24625) | agent 记忆只回答证据能确定的事，否则说明为什么不能确定 | 7 |
| 2 | [More Agents, More Echo](https://huggingface.co/papers/2612.24280) | 多 agent 讨论只转述别人缺的事实，治好「随大流」 | 6 |
| 3 | [AGX Cave](https://huggingface.co/papers/2612.15111) | 把挖掘机、土壤形变等物理仿真接进机器人 RL 环境 | 6 |
| 4 | [Visual Reasoning in Foundation Models](https://huggingface.co/papers/2612.20089) | 把视觉推理看成「算力有限下决定看什么」的综述 | 2 |
| 5 | [No More Engine Support Required](https://huggingface.co/papers/2612.18018) | InferGen：任意 PyTorch 模型自动编译成高效推理 | 2 |
| 6 | [EgoShift](https://huggingface.co/papers/2612.20218) | 堵住「只看转角不看图」捷径的第一人称空间推理基准 | 1 |
| 7 | [Estimating LLM Serving Latency](https://huggingface.co/papers/2612.25078) | 没测过的 GPU 上预估每 token 延迟，测一次就能把误差压到 7% 以下 | 1 |
| 8 | [State-Aware Adaptive Task Synthesis](https://huggingface.co/papers/2612.12715) | STAMP：出题模型按规划模型的弱点合成训练任务 | 1 |
| 9 | [Fish Audio Automatic Turn Detection](https://huggingface.co/papers/2612.21921) | 语音 agent 判断「该我说话了没」的开源流式模型 | 1 |
| 10 | [WildTrack3D](https://huggingface.co/papers/2612.12963) | 带 3D 记忆的开放场景度量级 3D 目标跟踪 | 1 |
| 11 | [Rethinking Semantic Segmentation Strategies](https://huggingface.co/papers/2612.24482) | 遥感基础模型做分割，轻量头胜过大解码器 | 0 |

## 精读 1：多 agent 越多越错，因为大家都在重复共有事实（More Agents, More Echo，▲6）

**一句话**：作者用「事实指纹 + 只转述别人缺的」这个小协议，解决多 agent 讨论漏掉独有信息的问题。不用训练，四个模型上正确率提高 40–76 个百分点，token 还更少。

**它要解决什么问题**：社会心理学里有个经典现象叫「隐藏信息陷阱」（hidden profile）。一个小组里，支持错误选项的事实人人都知道，支持正确选项的事实分散在各人手里，每人只有一条。讨论时大家倾向于说共有的事实，于是集体选错。作者发现 LLM 多 agent 系统一模一样：在 HiddenBench 上，一个 agent 拿到全部信息能答对 81%，四个 agent 分头讨论只有 30%。更糟的是，加 agent 会更差。Gemma 从 4 个 agent 加到 17 个，正确率从 30% 掉到 10%。

作者把原因叫 **echo（回声）**：agent 的发言大多是对方已经知道的东西。4 个 agent 时，87% 的转述内容对方已经有了；17 个 agent 时是 98%。每多一个 agent，共有事实就被多说一遍，「被说的次数」本身成了权重。

![图 1：隐藏信息陷阱与 back-channel](2026-12-16-hf-daily-papers-dec16b/2612.24280v1_fig_insight.png)

*这张图看什么：左边是默认讨论，橙色共有事实（支持错误选项 X）每条被 N 个 agent 说一遍，绿色独有事实（支持正确选项 Y）只被说一次，结果全组投 X。右边加了指纹广播，每个 agent 只说别人缺的那条，共有事实被说 0 次，全组投 Y。*

**怎么做的**：

1. **广播指纹**。讨论开始前，每个 agent 把自己手里每条事实做 SHA-256，取前 8 字节广播出去。这样每个 agent 都知道自己哪几条事实是别人没有的。
2. **只说缺的**。轮到某个 agent 发言时，它只转述「至少一个接收方缺少、而且之前没人转述过」的事实。原有讨论协议不变，只是第一轮的内容被过滤了。
3. **措辞不一致时用清单**。指纹只能匹配逐字相同的事实。如果各 agent 的表述不同，就改为交换一行一条的简短清单，由发言者自己判断。

作者还证明：用了这个协议，共有事实一次都不会被转述，每条独有事实最多到达一次，所以正确选项的领先幅度不再随 agent 数量缩小。这个协议在文本讨论、orchestrator–worker（一个决策者收多个 worker 的消息）和 KV cache 直接传递三种形式里都能用。

**结果**（HiddenBench，4 agent 讨论，正确率 %，括号内为每次决策的 token 数，单位千）：

| 方法 | Gemma 4 E4B | Qwen3.6-Plus | GPT-6 Luna |
|---|---|---|---|
| 默认讨论 | 30.0（27k） | 20.7（73k） | 34.7（35k） |
| 告诉 agent「信息不对称」 | 36.1 | 35.1 | 76.5 |
| Reveal-All：第一轮全部公开 | 78.5（31k） | 91.9（59k） | 96.0（36k） |
| Consilience：协调者路由 | 74.7（203k） | 94.1（471k） | 88.7（206k） |
| **Back-channel（本文）** | **93.8**（23k） | **96.6**（52k） | **96.8**（29k） |

这些数字说明了三件事。第一，光告诉 agent「信息分散在各人手里」没多大用，agent 需要知道的是**谁缺什么**。第二，最朴素的「全部公开」在强模型上已经接近天花板，back-channel 在 GPT-6 Luna 上只比它高 0.8 分，主要赢在省 token。第三，差距在小模型和 agent 多的时候最大。

![图 3：agent 数量从 4 增加到 17](2026-12-16-hf-daily-papers-dec16b/2612.24280v1_fig_scaling.png)

*这张图看什么：看 (b) 正确率。黑色默认讨论随 agent 增多一路掉到 10%，低于灰带（单个 agent 只用自己的事实）。橙色 Reveal-All 从 78% 掉到 62%。蓝色 back-channel 始终在 91%–95%。(d) 里它的 token 也是最少的。*

作者还做了一个因果验证：往讨论里加 7 个脚本化的「托」。托反复说共有事实，正确率降 11.8 分；托反复说某条独有事实，正确率升 27.4 分；托说等长的无关内容，没有影响。所以问题不在消息多，而在**重复对方已有的内容**。

**要打折扣的地方**：

- HiddenBench 是人造任务，事实是现成的条目，指纹能逐字匹配。真实场景里「一条事实」的边界并不清楚，清单模式的效果只在一个网页文档版本（BC-HP）上测过。
- 假设所有 agent 如实报告自己有什么。有 agent 出错或有对抗时怎么办，论文只在局限一节里提了思路。
- 强模型上和「第一轮全部公开」的差距很小，实际增益主要在小模型、大规模 agent 和省 token 上。

**对我们有什么用**：做多 agent 系统时，「每个子 agent 把自己的发现全汇报一遍」不是安全做法。汇报前先对一下「对方已经有什么」，成本很低，在 agent 数量多时差别很大。这也提醒我们，评估多 agent 系统要专门测「关键信息只在一个 agent 手里」的情况。

## 精读 2：agent 的长期记忆应该会说「无法确定」（CertMem，▲7）

**一句话**：CertMem 用数据库理论里的「确定答案」（certain answer）来管理 agent 记忆里的冲突事实。只在所有合理解释都给出同一个值时才回答，否则说「无法确定」并说明原因。在三个基准、两个 agent 框架、三个模型上，六项平均错答率约 6%，各模型下最好的基线是 13%–24%。

**它要解决什么问题**：长期陪用户工作的 agent 会记下很多事实，同一件事难免有多个版本。现有做法默认冲突总有一个赢家：要么新的覆盖旧的（Mem0、Zep），要么把全部历史塞进上下文让模型自己判断。作者指出三种情况下这个假设会失效：

- **先后排不出来**。比如一封今天转发的邮件说的是去年的地址，或者一条陈述根本没有日期。
- **事实之间有依赖**。用户的用药由病情决定，病情变了，旧的用药就不再成立，哪怕没人明确说「换药了」。
- **用户要求删除**。删掉的值不应该再被说出来。

遇到这些情况，现有记忆会给出一个很自信但没有依据的答案。

![图 2：用户住在哪？三个版本，其中一个没有日期](2026-12-16-hf-daily-papers-dec16b/2612.24625v1_fig_insight.png)

*这张图看什么：记忆里有三条「用户住哪」：5/24 芝加哥、5/27 郊区、一条没有日期的波士顿。「最后写入」「最新日期」「让 LLM 读」三种单赢家策略分别给出波士顿、郊区、波士顿。CertMem 发现两种合理排序（R1、R2）给出不同答案，于是回答「无法确定」。*

**怎么做的**：

1. **LLM 只负责抽取**。每段对话交给 LLM，抽出「主体–属性–值」三元组、依赖规则（如「病情变了，用药就失效」）和删除请求。时间和来源可信度从输入渠道直接读，不让模型猜。
2. **按偏序排版本**。同一个键的多个版本按「来源更可信者优先；可信度相同时有效时间更晚者优先」排序。没有日期的版本和其他版本「不可比较」，不强行排先后。
3. **确定答案引擎**。这一步借用了不一致数据库理论里的「修复」（repair）概念：一种修复就是一种「从冲突里各挑一个版本、使数据自洽」的选法。CertMem 在所有优先修复里回答问题，只有全部修复给出同一个值时才返回答案。作者证明这一步对 agent 常问的路径型问题可以在多项式时间内算完，而且结果和事实写入的顺序无关，多个 agent 共用一份记忆时会得到相同答案。
4. **作为工具接入**。对外只有一个工具 `memory_query(question)`，返回四种结果之一：确定（附依据）、不确定（附原因、但不列候选值，免得 agent 随手挑一个）、已删除、没记过。

**结果**（GPT-6 Luna，opencode 框架；正确率 / 错答率，%）：

| 方法 | MEME（依赖与删除） | FactConsolidation（全序冲突） | FC-PO（偏序冲突） |
|---|---|---|---|
| 全部历史放进上下文 | 70.6 / 27.7 | 63.8 / 35.2 | 50.5 / 45.2 |
| BM25 检索 | 57.0 / 37.5 | 71.2 / 27.3 | 67.1 / 15.7 |
| Mem0 | 58.9 / 37.8 | 46.0 / 53.7 | 44.0 / 32.9 |
| 按有效时间覆盖（Zep 规则） | 66.6 / 25.9 | 80.5 / 11.2 | 57.0 / 30.9 |
| **CertMem** | **84.3 / 6.8** | **81.7** / 11.5 | **92.8 / 1.5** |

注：这里的「正确率」把「证据确实不足时回答无法确定」也算作正确。

这些数字说明：在每个冲突都有明确赢家的 FactConsolidation 上，CertMem 只和最好的基线打平。它的优势全在依赖变化、删除和偏序证据这几类「单赢家假设失效」的场景。消融实验支持这一点：用同一批抽取结果、只把语义换成「最新者胜」，FC-PO 的错答率从 0.5% 涨到 47%。另一个实际好处是成本：记忆从 32K 涨到 262K token 时，CertMem 每题读的 token 稳定在约 11K，全上下文方案涨到 551K。

**要打折扣的地方**：

- FC-PO 是作者自己构造的，冲突比例（三种扰动各 15%）也是作者定的，正好是 CertMem 设计要处理的情况。
- 「无法确定」算作正确，这对会弃权的方法有利。实际产品里，弃权太多同样伤用户体验，论文没有单独报告弃权率。
- 剩余错误里 32% 来自 LLM 抽取、17% 来自问题翻译。也就是说，可靠性的上限取决于 LLM 把对话抽成三元组的质量，真实对话可能比基准更乱。
- 和精读 1 出自同一团队，两篇的问题意识一脉相承，算作一个信号。

**对我们有什么用**：凡是带长期记忆的 agent，尤其是金融、医疗这类「错答比不答更糟」的场景，都值得考虑这个思路：让 LLM 只做抽取和翻译，把「到底知道什么」交给有确定语义的引擎。工具返回「不确定 + 原因」而不是候选列表，这个接口设计细节也可以直接借用。

## 其余论文

### 推理系统与部署

- **[No More Engine Support Required](https://huggingface.co/papers/2612.18018)**（InferGen）：新架构刚发布时，vLLM、SGLang 往往还没支持，只能用训练代码逐 token 重算整个前缀。InferGen 分析算子语义，把训练时的 forward 自动改成增量执行，并推导出 KV 状态怎么管理，再落到现有引擎上。9 个模型都在 30 秒内生成实现。对引擎不支持的模型，吞吐最高是全前缀重算的 789 倍；对已支持的模型，几何平均吞吐和原生 vLLM 持平。做模型研究、经常要跑新架构的团队值得一看。
- **[Estimating LLM Serving Latency Near and Beyond the Training Data](https://huggingface.co/papers/2612.25078)**：买卡之前想知道某模型在某 GPU 上每 token 多慢。作者用公开规格算 roofline 上界（理论最快速度），再训练修正模型。关键发现是公开基准 InferenceX 多是 4–8 卡跑大模型，拿它训练的修正放到 1–2 卡场景，十次里九次高估延迟。最实用的结论是：在目标卡上跑一次短测试再缩放上界，NVIDIA 卡上的中位误差都在 7% 以下。工具 ServeRoofline 已开源。

### Agent 与语音交互

- **[Fish Audio Automatic Turn Detection](https://huggingface.co/papers/2612.21921)**：语音 agent 要判断用户是说完了、只是停顿，还是在说「嗯嗯」附和。Fish Audio 开源了一个 4B 参数的流式判断模型，每 320 毫秒判断一次。它在用户说出语义完整的话后先起草回复（可撤销），也能过滤背景人声。单块 H200 上 640 路并发时，P99 延迟 53 毫秒。只是技术报告，没有和其他方案的公开对比。
- **[State-Aware Adaptive Task Synthesis](https://huggingface.co/papers/2612.12715)**（STAMP）：训练「从当前状态规划到目标状态」的多模态模型时，固定数据集跟不上模型的弱点变化。STAMP 让一个出题模型专门出「难度刚好在规划模型能力边界」且「难在没看懂当前状态」的题，两者交替训练。在五个数据集上优于不针对弱点的合成，但摘要没给具体数字。

### 视觉与多模态

- **[EgoShift](https://huggingface.co/papers/2612.20218)**：第一人称空间推理基准常问「相机右转 90° 后，物体在哪」。作者发现转角本身就排除了部分答案，模型不看图也能拿高分：他们早期的「平衡」数据里，只看转角的系统就拿到 72.3%。EgoShift 按几何把每个转角下捷径能拿的最高分算出来并卡死。36 个系统里，转 90° 和 180° 时没有前沿配置超过 50%，大多数和不给图时答得一样。结论是：问题里带动作的基准应该按动作分别报告正确率。
- **[WildTrack3D](https://huggingface.co/papers/2612.12963)**：给一个提示，在野外视频里持续跟踪物体的真实尺度 3D 框。做法是可提示的 2D 视频跟踪器，加上深度锚定的 3D 预测头和以物体为中心的 3D 记忆。配套数据集有 238K 段视频、229 万条轨迹。在训练时没见过的数据集上，3D AUC 从最强基线的 30.5 提到 49.0。
- **[Visual Reasoning in Foundation Models](https://huggingface.co/papers/2612.20089)**（腾讯）：一篇综述，把视觉推理看成「算力有限时决定看什么、记住什么、何时作答」的决策过程，串起多模态训练、隐式推理、视觉 agent、视频理解和推理效率。核心建议是：评测应该检查「换掉视觉证据、问题不变时，预测是否跟着变」，并在相同算力下比较方法。可当作领域地图。
- **[Rethinking Semantic Segmentation Strategies for Earth Observation Foundation Models](https://huggingface.co/papers/2612.24482)**：遥感基础模型做分割时，常规做法是接一个很重的 UPerNet 解码器。作者改用一个保留细节的输入编码模块加轻量分割头，参数少得多。在 7 个光学和多光谱数据集上都优于 UPerNet 微调，内存和计算也更省。

### 机器人与仿真

- **[AGX Cave](https://huggingface.co/papers/2612.15111)**：把 AGX Dynamics 物理引擎（能模拟土壤形变、接触）接进可配置的机器人学习环境，覆盖挖掘、林业、太空机器人和人形行走。例子包括：土壤性质会改变学到的挖斗装填策略；在会下陷的地面上训练出的步态更能适应支撑变化。框架开源，属于基础设施类工作，没有和其他仿真器的定量对比。

## 本期观察

**多 agent 和长期记忆的毛病，都出在「把重复当证据」。** Echo 那篇里，共有事实被每个 agent 说一遍，「被说的次数」成了隐性的票数；CertMem 那篇里，单赢家记忆把「最后写入」或「最新日期」当成真相。两篇都借用了老学科的结论：数据融合里的「真相发现」（truth discovery）早就指出，互相抄袭的来源不能按条数计票；不一致数据库理论早就区分了「证据蕴含的」和「证据允许的」。两篇的修法也相似：把 LLM 擅长的部分（读、写、抽取）和需要精确语义的部分（谁有什么、什么是确定的）分开。需要提醒的是，两篇出自同一个团队，这是一条研究路线，而不是两个独立的信号。

**基准在被反复「拆穿」。** [EgoShift](https://huggingface.co/papers/2612.20218) 说明空间推理基准的汇总分数里藏着「只看转角」的捷径；[Estimating LLM Serving Latency](https://huggingface.co/papers/2612.25078) 说明公开的推理延迟基准偏向多卡大模型，拿它训练的预测器放到单卡场景十次错九次。两篇的共同建议是按条件拆开报告（按转角、按卡数），不要只看一个汇总数。

**推理基础设施在追「新架构的速度」。** [No More Engine Support Required](https://huggingface.co/papers/2612.18018)（InferGen）想解决的是：模型发布了，推理引擎还没跟上。它的思路是从训练代码自动推导出增量解码，而不是给每个架构手写 kernel。如果这条路走得通，研究团队尝试混合架构（如论文里测的 LFM2）的门槛会低很多。

## 留给后续的问题

1. Back-channel 在真实场景（多个子 agent 各自读不同文档）里，用「清单」代替指纹时，还能保住多少收益？
2. CertMem 的弃权率有多高？在用户真实对话里，「无法确定」会不会多到让 agent 没法用？
3. InferGen 对 MoE、状态空间模型这类非标准架构，生成的实现能否接近手写引擎？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.24625](https://huggingface.co/papers/2612.24625) | CertMem: Towards Reliable Long-Term Memory for LLM Agents via Certain Answers |
| [2612.24280](https://huggingface.co/papers/2612.24280) | More Agents, More Echo: Why LLM Multi-Agent Systems Overlook What Only One Agent Knows |
| [2612.15111](https://huggingface.co/papers/2612.15111) | AGX Cave: A Physics-Based Learning Framework for Autonomous Heavy Machinery and Mobile Robots |
| [2612.20089](https://huggingface.co/papers/2612.20089) | Visual Reasoning in Foundation Models: A Unified Decision-Theoretic Framework, Empirical Analysis, and Research Roadmap |
| [2612.18018](https://huggingface.co/papers/2612.18018) | No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference |
| [2612.20218](https://huggingface.co/papers/2612.20218) | EgoShift: Bounding the Action-Only Shortcut in Egocentric Spatial Updating for Vision-Language Models |
| [2612.25078](https://huggingface.co/papers/2612.25078) | Estimating LLM Serving Latency Near and Beyond the Training Data |
| [2612.12715](https://huggingface.co/papers/2612.12715) | State-Aware Adaptive Task Synthesis for Goal-Oriented Multimodal Planning |
| [2612.21921](https://huggingface.co/papers/2612.21921) | Fish Audio Automatic Turn Detection Technical Report |
| [2612.12963](https://huggingface.co/papers/2612.12963) | WildTrack3D: Metric 3D Tracking in the Wild |
| [2612.24482](https://huggingface.co/papers/2612.24482) | Rethinking Semantic Segmentation Strategies for Earth Observation Foundation Models |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日晚班（12-16 周三 17:41 UTC，systemd `digest-hf-pm` 触发）。开跑时 `runlog check` 为 RUNLOG OK，无空缺；早班 dec16 已完成，所以本份加后缀 `b`，早班那份未改动。
> **读取时刻**：12-16 17:42 UTC，快照 `~/fetch-cache/hf86/`；基线 `~/fetch-cache/hf85/`（12-16 07:59，早班）。注：快照用 `cp -r` 复制，未加 `-p`，所以 mtime 是复制时刻 17:45，不是抓取时刻。

#### 桶读数（id 集合差）

| 桶 | 12-16 07:59 | 12-16 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-11（周五） | 50 | 50 | 0 | 0 |
| 12-14（周一） | 48 | 48 | 0 | 0 |
| 12-15（周二） | 48 | 48 | 0 | 0 |
| **12-16（周三）** | 21 | **32** | **11** | 0 |
| 12-17 | 非列表 | 非列表（日期上限 12-16） | — | — |

#### 抓取前的预测（`hf86/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-16 桶 | 点 45，[30,60] | 32 | 成立（偏低端） |
| 12-15 桶 | +0–3 | +0 | 成立 |
| 12-14 / 12-11 桶 | +0–1 | +0 | 成立 |
| 12-17 桶 | 错误对象/非列表 | 非列表 | 成立 |
| A | 点 25，[12,40] | 11 | **否证**（低于下限） |
| 消失 | 0–2 | 0 | 成立 |

下午新增只有 11 篇，明显少于前几天的晚班（12-15 晚班 18 篇、12-14 晚班 18 篇）。

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf85` 新出现的 id | 11 |
| B | 窗口里没被 12 月任何 HF digest 引用过的 id | 11 |
| B − A / A − B | | 0 / 0 |

全部 11 篇逐条写入总览表与参考文献。

#### 全文与配图

- More Agents, More Echo：HF `.md` 正常（123,490 字节）；表 1、表 2 数字从 arXiv HTML 表格（保留 MathML `alttext`）逐格核对。图为 `<object data>` 引用的 SVG：`2612.24280v1/fig_insight.svg`、`fig_scaling.svg`，用 cairosvg 转 PNG（宽 1400，白底）。
- CertMem：HF `.md` 正常（99,692 字节）；表 1、表 2 数字从 arXiv HTML 表格核对。图取 `<img src>` 里的 `2612.24625v1/fig_insight.png`（63,908 字节，PNG 头正常）。
- 两篇精读同一第一作者（Enhao Huang），本期观察里按一个信号处理。
- 其余 9 篇只依据 HF API 摘要写作，未读全文。

---

**落盘核验（照抄脚本输出）**：① ids cited 11 not in window []（checked 12-16 17:46 UTC vs snapshot hf86 5 buckets）· ② References label↔title mismatches 0（初次 1 条：本期观察里的链接文字 `InferGen` 与原题不符，已改为 `No More Engine Support Required`）· ③ figs referenced 3 unresolved [] unreferenced [] · ④ table rows 11 upvote mismatches [] · ⑤ 不在 bib 0 []（初次 2 条，因入库尚未跑完，跑完后复核为 0）。入库 11/11（3612 → 3623，逐 id 后台，0 重试）。

</details>
