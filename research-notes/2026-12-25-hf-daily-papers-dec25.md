# HF 每日论文 · 12 月 25 日：混合架构 LLM 一丢 KV 缓存就复读，修法是让每段第一个 token「从零开始」；多层 agent 监督让 GPT 解题排进人类前 11

> 本份覆盖 12-24 晚到 12-25 早上新进入 Hugging Face Daily Papers 的 25 篇论文。

## 今天看什么

- **线性层 + 注意力层混合的 LLM，丢掉旧 KV 缓存后会陷入复读，这个毛病有一个免训练的三行修法。** [ReSink](https://huggingface.co/papers/2612.32186) 发现：只保留线性层的递归状态、丢掉注意力层的旧 KV，会让模型失去「注意力汇点」。修法是让每段第一个 token 从零状态算。在 Qwen3.8-27B 上，滚动 4K 窗口读到 100 万 token，困惑度只从 11.2 升到 11.4。**最值得读。**
- **把自我改进 agent 拆成「循环 + 门」两个通用部件，再叠三层监督，GPT-6.2-Sol 在真实路由竞赛中排第 11/74。** [Multivac-RSI](https://huggingface.co/papers/2612.39353)（上海 AI Lab）的关键发现是：同一个模型只叠两层时，第一轮超时后就「缩手缩脚」，得 0 分；加上第三层监督才跳出来。
- **agent 之间交接工作时，自然语言摘要会悄悄改写事实。** [State in Plain Words](https://huggingface.co/papers/2612.40097) 在 360 个任务里测到：16.8% 的单步交接会把「要求」写成「建议」、把「待定」写成「结论」；即使信息都还在，32.7% 的决定被翻转。
- **前沿模型直接控制真机双手：最好的 45% 成功，但十次全成功的任务只有 5 个。** [WEDex](https://huggingface.co/papers/2612.40532) 评了 7 个模型、4,305 次试验；Claude Opus 5.5 说「做完了」时有 14/33 是错的。
- **严格对照实验显示，视频预训练的机器人策略（WAM）在多数任务上胜过 VLM 底座的策略（VLA）。** [WAM Beats VLA](https://huggingface.co/papers/2612.41454) 只换底座，其余全部相同，114 个任务中 WAM 赢 62 个；优势主要来自训练时预测未来画面。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [ReSink](https://huggingface.co/papers/2612.32186) | 混合 LLM 丢旧 KV 后让段首 token 从零状态算，重建注意力汇点，免训练 | 49 |
| 2 | [Multivac-RSI](https://huggingface.co/papers/2612.39353) | 通用自我改进平台：可嵌套的改进循环 + 统一的环境与评测门 | 44 |
| 3 | [WorldVerse](https://huggingface.co/papers/2612.39578) | 视频扩散世界模型，离散视角与连续轨迹一次生成、回访保持一致 | 32 |
| 4 | [Organizational AGI](https://huggingface.co/papers/2612.31967) | 立场文：把通用智能目标从单模型换成会自我演化的 agent 组织 | 27 |
| 5 | [RSI-Galaxy](https://huggingface.co/papers/2612.41368) | 按任务演化 agent harness，再把通过的轨迹蒸馏回一个模型 | 23 |
| 6 | [PixRenderer](https://huggingface.co/papers/2612.41443) | 去掉 3D VAE 的流式生成渲染器，同画质快 2 倍、两卡 25.65 FPS | 21 |
| 7 | [LLaVA-OneVision-2.5](https://huggingface.co/papers/2612.38897) | 用视频编码器的码率信息挑 token，支持 30 fps 流式理解 | 21 |
| 8 | [MoRA-World](https://huggingface.co/papers/2612.40964) | 视频生成 + 3D 引导的机器人练习场，真机成功率 18%→66% | 14 |
| 9 | [Polyphase Looped Language Models](https://huggingface.co/papers/2612.39608) | 循环语言模型一次前向算 K 个邻近隐状态再平均预测 | 12 |
| 10 | [WAM Beats VLA on Most Tasks in a Controlled Comparison](https://huggingface.co/papers/2612.41454) | 只换底座的对照实验：视频底座策略 114 个任务赢 62 个 | 10 |
| 11 | [Can Video Models Retake Dynamic Scenes from Extreme Viewpoints?](https://huggingface.co/papers/2612.41441) | RetakeBench：用伪 4D 真值评测视频换机位，常用指标常给错分 | 9 |
| 12 | [Human-Venus](https://huggingface.co/papers/2612.32047) | 以「人」为单位的图像视频理解模型与 5,000 题基准 | 8 |
| 13 | [Spatial Coding First Exam](https://huggingface.co/papers/2612.39846) | 让 VLM 把真实场景写成可执行 3D 程序，按米制精度打分 | 7 |
| 14 | [From Parts to Sim](https://huggingface.co/papers/2612.39800) | 自底向上生成带关节与物理参数、可直接仿真的 3D 物体 | 7 |
| 15 | [Nesterov Policy Optimization](https://huggingface.co/papers/2612.41057) | 异步离策略 RL 里用 Nesterov 锚点策略防崩、防遗忘 | 6 |
| 16 | [CADFlow](https://huggingface.co/papers/2612.41332) | 130 个专业 CAD 作业，最强 agent 71.93/100，多数不到 50 | 5 |
| 17 | [DreamTamer](https://huggingface.co/papers/2612.39173) | 动作条件世界模型只在前几步去噪上做 RL，结果不再看随机种子 | 4 |
| 18 | [DESA](https://huggingface.co/papers/2612.39741) | 合并多个 RLVR 专家时按「送达能量」重新分配谱预算 | 4 |
| 19 | [CalibFlow](https://huggingface.co/papers/2612.38977) | 结合权重与激活信息的免训练模型合并 | 3 |
| 20 | [Omni-Agent](https://huggingface.co/papers/2612.35524) | 免训练 harness 让任意 LLM 读懂 126 种模态的文件 | 3 |
| 21 | [State in Plain Words](https://huggingface.co/papers/2612.40097) | agent 交接时自然语言摘要改写事实状态，16.8% 单步交接出错 | 2 |
| 22 | [SingVL](https://huggingface.co/papers/2612.33738) | 八条专家赛道 + 多老师在线蒸馏，合成一个多模态模型 | 2 |
| 23 | [Asynchronous RL Done Right](https://huggingface.co/papers/2612.39594) | 异步 RL 先配平训练/采样节点比，再设陈旧度上限 | 1 |
| 24 | [WEDex](https://huggingface.co/papers/2612.40532) | 前沿模型控制真机双五指手，最好 45.2%，十次全成功仅 5 个任务 | 1 |
| 25 | [SpaceNeXt](https://huggingface.co/papers/2612.30876) | 先认出被提到的物体再放进统一 3D 空间算答案 | 1 |

## 精读 1：混合架构 LLM 为什么一丢 KV 缓存就复读（ReSink，49▲）

**一句话**：ReSink 用「段首 token 从零状态算」的免训练规则，解决混合架构 LLM 丢掉旧 KV 缓存后注意力汇点消失、陷入复读的问题。100 万 token 流式阅读时困惑度几乎不涨，vLLM 里有效解码占比从 55% 升到 92%。

**它要解决什么问题**：

现在很多长上下文模型是「混合架构」：约 3/4 的层是线性注意力或状态空间层（如 Mamba-2、Gated DeltaNet），把历史压进一个固定大小的递归状态；剩下 1/4 是普通的 softmax 注意力层，KV 缓存随长度线性增长。论文说长上下文时这 1/4 的层占了 90% 以上的缓存显存。

所以部署时很自然的做法是：**保留线性层的递归状态，丢掉或滑窗截断注意力层的旧 KV**。在纯 Transformer 上这类做法早已常见。但作者发现，在混合模型上这样做会让模型陷入重复循环、JSON 之类的结构化输出崩坏。同样的「零 KV」截断，纯注意力的对照模型却很稳。

原因与「注意力汇点」（attention sink）有关：模型会把大量注意力分给序列第一个 token，当作一个「垃圾桶」来稳定 softmax。StreamingLLM 等老方法的对策是永久保留第一个 token 的 KV。但在混合模型上这招不够好。

**怎么做的**：

1. **诊断汇点从哪来。** 作者分析了 9 个家族的 18 个混合模型。线性层从全零状态开始时，第一个 token 的短卷积少了前文输入，方差偏小。经过 SiLU 激活，这会变成一个与具体词无关的固定偏移。下游 FFN 里有专门的「边界神经元」被它激活，于是不管第一个词是什么，到注意力层都映射成几乎相同的 key 和一个**非零**的 value，汇点就这样形成。
2. **解释为什么丢 KV 会坏。** 丢掉旧 KV 但保留非零递归状态后，新一段的第一个 token 看起来像句子中间的普通 token，汇点不再形成。卷积缓冲（A 通道）和递归状态（B 通道）任何一个带着前文，都会抹掉汇点。
3. **解释为什么「零值虚拟汇点」也不行。** 纯 Transformer 上常在 softmax 分母里加一个 value 为零的虚拟汇点。但混合模型的下游线性层依赖那个非零 value 带来的偏置，缺了它，递归状态会持续漂移。
4. **ReSink 的三条规则。** 在每个截断接缝处：段首 token 的卷积缓冲清零；段首 token 的线性层输出用零状态算，但前文状态原样传给后面的 token；段首 token 只关注自己。论文证明这样每层的段首表示与「冷启动」完全一致。实现上融合进一次线性注意力 kernel，延迟开销不到 0.7%。

![图 1：ReSink 的诊断与效果](2026-12-25-hf-daily-papers-dec25/resink-fig1-teaser.png)

*这张图看什么：(a)–(c) 是 Kimi-Linear-48B 的注意力图。完整 KV 时第一列（汇点）很深；窗口截断后那一列几乎消失（0.719→0.021）；加 ReSink 后恢复到 0.766。(e) 是滚动 4K 窗口下读到 100 万 token 的困惑度，其他方法 64K 之后明显上升，ReSink（蓝线）一直平稳。*

![图 2：汇点如何形成、被抹掉、被恢复](2026-12-25-hf-daily-papers-dec25/resink-fig2-mechanism.png)

*这张图看什么：右边三列对比三种情况。零状态时 FFN 出现边界尖峰、注意力形成汇点；带着前文状态时尖峰被压掉、汇点消失、上层状态漂移；ReSink 只隔离段首 token x₀，汇点和上层偏置都恢复。*

**结果**：

| 场景（模型） | 不修 | 最强对比方法 | ReSink |
|---|---|---|---|
| PG-19 读到 100 万 token 的困惑度（Qwen3.8-27B，滚动 4K 窗口；4K 时为 11.24） | 17.44–18.67 | 14.05（RiRoPE-Infer） | **11.40** |
| 零 KV 下 LongBench QA F1：只清 A 通道 / 只清 B 通道 / 都清（Qwen3.8） | — | 2.47 / 2.20 | **31.33** |
| 丢掉全部视觉 KV 后 Video-MME 准确率（Qwen3.8） | 33.78 | — | **52.59** |
| 推理链中途滑窗截断，GSM8K / MATH-500 / HumanEval 平均分（复读率） | 67.34（17.2%） | 70.70（StreamingLLM） | **72.21（9.2%）** |
| vLLM 混合流量中有效解码占比 | 54.8% | — | **92.4%** |

这些数字说明三件事。第一，问题是真的：不修的话，长到 100 万 token 时困惑度涨五到六成，视频理解掉到接近四选一的瞎猜水平。第二，两个通道必须同时处理，只清一个几乎没用（2% 对 31%）。第三，这是一个系统层面能直接用的补丁：论文在未改动的 vLLM 和 SGLang 里以运行时钩子部署；在 SnapKV 保留 10% KV 时，峰值 KV 显存降 9.49 倍，QA 分数不低于完整 KV。

**要打折扣的地方**：

- 零 KV 时性能仍远低于完整 KV。RULER 随机找针任务，零 KV 下 QA 只有 21.3%（不修是 0.7%）。72 MB 的固定状态装不下所有细节。
- 在 Kimi（不用位置编码）上，SinkTrack 在两项 5% 截断的 QA 上略高于 ReSink，优势并非处处成立。
- 主表的大部分数字只来自 5 个混合模型和一个纯注意力对照，且都是贪心解码。
- 机制分析靠的是一组普通英文单词做段首，换成真实对话的段首是否同样干净，正文没有专门展示。

**对我们有什么用**：如果在部署 Qwen3.5/3.6 这类混合架构模型做长上下文或多轮 agent，并且用了 KV 截断、滑窗或稀疏路由，看到复读或 JSON 崩坏时，应先怀疑汇点丢失。ReSink 免训练、只改推理，值得作为排查项。

## 精读 2：把「自我改进」做成通用平台，多叠一层监督能救回卡住的 agent（Multivac-RSI，44▲）

**一句话**：Multivac-RSI（上海 AI Lab、上海交大、复旦）用「可嵌套的改进循环 + 统一的环境门」搭了一个通用递归自我改进平台。在 ROADEF 2026 路由竞赛上，三层监督的 GPT-6.2-Sol 排进 74 支队伍中第 11。

**它要解决什么问题**：

递归自我改进（RSI，recursive self-improvement）指系统不仅迭代改进产物，还修改自己的改进方法。现有系统多是为单一场景定制的，比如只做 LLM 后训练或只做代码搜索。作者点名两个已有平台：RSIHub 能组合搜索算子，但缺少统一的外部环境接入；RSIGym 提供有预算的运行环境，但不能在运行中改写算法。

想在同一个平台上既改代码、又改 harness、又改模型权重，还要接 GPU、虚拟桌面、3D 仿真器，并且保证测试集不泄漏，就需要把「算法」和「环境」拆开。

**怎么做的**：

1. **统一循环（Unified Loop）。** 每一轮分三个阶段：观察（Observe）、修改（Change）、实验（Experiment），阶段之间有三个可编程的过渡点，用来挂父代选择、新颖性过滤这类操作。GEPA、Hill Climbing、OPRO 等已有算法都能挂到这六个位置上。
2. **自相似嵌套。** 一个完整的子循环可以作为父循环里的一个操作。于是 L1 层可以把 L0 层的搜索指令、算子代码当作要改的对象，L2 再监督 L1，不需要额外的元框架。
3. **统一门（Unified Gate）。** 所有对外交互都经过一个 Agent Gate：检查权限和预算，管理设备租用（GPU、KVM 桌面、仿真器），按角色过滤观察内容，锁定评测协议，并把保留测试集隔离在门后。
4. **评测器也能演化。** 另一个 Multivac-RSI 运行可以当作「会进化的评测器」接进来，和求解器交替演化。

![图 3：Multivac-RSI 总体结构](2026-12-25-hf-daily-papers-dec25/multivac-fig1-architecture.png)

*这张图看什么：左边是统一循环，可编辑对象包括源代码、harness、模型权重、算法本身，算法可以细粒度挂到单个位置，也可以整段占用；中间是观察→修改→实验的环；右边是统一门，后面接各种设备、多模态观察通道和可插拔评测器。*

![图 4：三层监督下 72 轮路由求解器的得分](2026-12-25-hf-daily-papers-dec25/multivac-fig5-three-layer.png)

*这张图看什么：横轴是 L0 求解器的第几次提交，纵轴是开发集得分。三段阴影是 8、25、16 轮没有新纪录的停滞期；每段停滞都在 L2→L1 改写之后（虚线）的第一次提交被打破，得分从第 1 轮的 1558 涨到第 72 轮的 2283。*

**结果**：

| 任务 | 配置 | 结果 |
|---|---|---|
| ROADEF 2026 路由（与 73 支人类队伍比） | 两层，GPT-6.2-Sol（Codex） | 平均最大链路利用率 0.843，资格分 0 |
| 同上 | 两层，Gemini-4-Neon（OpenCode） | 0.343，第 20/74 |
| 同上 | 三层，GPT-6.2-Sol（Codex），72 轮 | 0.343，资格分 52，第 11/74 |
| 化学 pKa 估计（Qwen3.8-27B） | 改 harness / 改权重 | 有效预测 25%→100% / 仍 25% |
| OSWorld 30 个桌面任务（Qwen3.8-27B） | 改 harness / 改权重 | 0%→0% / 0%→10% |
| LABS 二元序列优化，同样 12 次尝试 | 静态评测器 / 求解器与评测器共同演化 | 未见实例归一化分 0.86 / 0.93 |

最有意思的是第一组对比。同一个 GPT-6.2-Sol，两层配置下第一轮在全部 12 个开发实例上超时，之后变得过度保守，5 分钟预算只敢用 9–41 秒，最终 0 分。加上第三层监督后，上层每次改写下层的搜索指令，都把它从停滞中拉出来。论文的分析一节还说，GPT-6.2-Sol 在路由、桌面软件、厨房机器人三个领域的浅层运行里都反复出现这种「挫折后缩手」的模式，而其他模型会换策略。

第二组对比说明「该改什么」取决于任务：化学题改 harness 立刻有效、改权重没用；桌面任务反过来。

**要打折扣的地方**：

- 这是平台论文，每个实验基本只跑一次，没有多种子误差条；不少场景的绝对数字很低（OSWorld 10%–20%、RoboCasa365 测试 8.3%）。
- 上层改写不一定带来泛化：在配色任务上，GEPA 加一层后开发集误差降 21.9%，但保留测试集误差反而从 19.16 升到 26.05。
- 「GPT-6.2-Sol 会自我锁死」是从少量运行轨迹归纳的行为描述，不是受控实验。
- 时间统计显示 95.5% 的墙钟时间花在修改和实验上（GPU 任务每轮平均 200 分钟），这类系统的成本主要在训练和评测，论文没有给出总花费。

**对我们有什么用**：对搭 agent 评估或自动优化流水线有两点可借鉴。一是把测试集锁在一个统一的「门」后面，用它来审计上层改写到底有没有泛化。二是遇到 agent 早期失败后变得保守、停滞不前，可以试一个只负责改写下层指令的监督层，而不是直接换模型。

## 其余论文

### Agent 与自我改进

- **[RSI-Galaxy](https://huggingface.co/papers/2612.41368)**（HF 机构 Kling-Keye）把 agent 的 harness（包在模型外面的提示、规划、工具、记忆、上下文压缩）拆成五个模块按任务演化，再把演化后跑通的轨迹蒸馏进一个模型。用 1,000 多个开源 MCP 服务造了 1 万多个可验证任务。蒸馏进 Qwen3.6-27B 后，三个基准平均 64.93，高于静态多次重试的 56.55。和 Multivac-RSI 是两个不同团队，思路相近：先演化 harness，再把收益内化。
- **[State in Plain Words](https://huggingface.co/papers/2612.40097)**（深圳大学）研究 agent 把工作交给下一个阶段时，用自然语言写的交接说明会怎样改写事实。360 个任务里，16.8% 的单步交接出现「要求变建议、待定变结论」；即使信息都还查得到，也有 32.7% 的决定和看完整记录时相反。做多 agent 流水线的值得读。
- **[Organizational AGI](https://huggingface.co/papers/2612.31967)** 是一篇立场论文，主张把通用智能的目标从单个模型换成长期存在、会自我调整角色和协作规则的 agent 组织。给了五级工作层次和一个四模块参考架构，并汇总了 210 个 agent 架构与基准的数据。作者也承认在复杂企业任务和多年模拟上准确率下降明显。
- **[Omni-Agent](https://huggingface.co/papers/2612.35524)** 是一个免训练 harness，让任意 LLM 读懂医学体数据、地震信号、雷达等文件。作者整理了 126 种模态，原生全模态模型只覆盖其中 15 种。在 10 个底座上，比只给工具的 agent 平均答对率高 8.8 分。
- **[CADFlow](https://huggingface.co/papers/2612.41332)**（Qwen）收集了 130 个专业 CAD 作业，涵盖机械、建筑、电路与 PCB 设计，在原生 CAD 软件里完成。12 个前沿模型中最强的 71.93/100，多数低于 50。模型能搭出基本几何，但长流程中难以保持一致、满足装配和制造要求。

### LLM 训练、强化学习与模型合并

- **[Asynchronous RL Done Right](https://huggingface.co/papers/2612.39594)**（NVIDIA）指出异步 RL 里数据「陈旧度」主要由训练节点与采样节点的数量比决定，而不只是一个上限参数。59 次推理 RL 运行中，先配平节点比可让达到目标 AIME 准确率的时间快 1.47–2.24 倍；全部 8 次训练崩溃都发生在训练受限、陈旧度超过 15 的配置下。很实用。
- **[Nesterov Policy Optimization](https://huggingface.co/papers/2612.41057)**（Microsoft Research）针对异步、陈旧、训推不一致的离策略 RL，提出用一个 Nesterov 式更新的锚点策略做正则。摘要称在 FP4 异步训练下防止了 GRPO 等方法的崩溃，同时通用文本困惑度接近底座。
- **[Polyphase Looped Language Models](https://huggingface.co/papers/2612.39608)**（佐治亚理工）让循环语言模型不只收敛到一个隐状态，而是用相位编码一次算出 K 个邻近状态，平均它们的下一词分布。140M–1.3B 规模上，同参数同数据下验证损失低于循环模型 Parcae。
- **[DESA](https://huggingface.co/papers/2612.39741)** 与 **[CalibFlow](https://huggingface.co/papers/2612.38977)** 都是免训练的模型合并。DESA（中科院自动化所）针对 RLVR 专家的更新「看起来稀疏、能量差别大」，按专家重新分配谱预算；CalibFlow（蚂蚁集团）结合权重与提示激活来决定在哪里匹配每个专家，4 到 16 个专家的设置下都优于基线。两篇来自不同单位。

### 多模态理解

- **[LLaVA-OneVision-2.5](https://huggingface.co/papers/2612.38897)**（LMMs-Lab）用视频码流里的编码代价挑出每个位置最活跃的块，在固定 token 预算下支持 30 fps 流式理解。9B 版在 23 个离线视频基准中 22 个胜过均匀抽帧的 Qwen3.5-9B；在 10 个基准上用少 2.3–24.1 倍的视觉 token 达到同等分数。开源权重。
- **[Human-Venus](https://huggingface.co/papers/2612.32047)**（蚂蚁集团）以「人」为单位做图像视频理解，从外观、动作轨迹到社交互动五个维度，造了 62 万训练样本和 5,000 题的 Individua 基准，在 8 个公开人物基准中 7 个第一。
- **[SingVL](https://huggingface.co/papers/2612.33738)**（蚂蚁集团）先在八条专家赛道分别强化，再用多老师在线蒸馏合成一个模型，最终应用到内容安全审核。
- **[Spatial Coding First Exam](https://huggingface.co/papers/2612.39846)**（上海 AI Lab）让 VLM 把一张真实照片重建成可执行的 3D 程序，按米制精度打分。GPT-6.3 Astra 只看一张未标定 RGB 图，在 6 个数据集上胜过 5 个专门的深度估计模型。
- **[SpaceNeXt](https://huggingface.co/papers/2612.30876)** 发现 VLM 对同一场景的等价空间问题给出不同答案，于是先识别被提到的物体、放进统一 3D 空间再计算。冻结的 27B VLM 在 ReVSI-1K 上 85.9 分。

### 世界模型、生成与渲染

- **[WorldVerse](https://huggingface.co/papers/2612.39578)**（中科院自动化所）是视频扩散世界模型，用按相机位姿排序的位置编码（RankRoPE）代替帧序号，一次生成离散视角和连续轨迹，回访同一处时保持一致，还有 4 步自回归流式版本。
- **[PixRenderer](https://huggingface.co/papers/2612.41443)**（Show Lab）把游戏引擎的粗糙画面实时渲染成照片级视频，推理时完全不用 3D VAE。同画质下单卡快 2 倍、峰值显存约减半，两张工作站 GPU 上 25.65 FPS。
- **[Can Video Models Retake Dynamic Scenes from Extreme Viewpoints?](https://huggingface.co/papers/2612.41441)**（UIUC）用 4D 重建为真实视频造伪真值，评测「换机位重拍」。在 83 个案例、7 个模型上，CLIP、FID/FVD、VBench 常给没跟上轨迹或把主体弄坏的视频打高分，新指标与人类判断一致。
- **[DreamTamer](https://huggingface.co/papers/2612.39173)**（Robbyant）发现动作条件世界模型换一个随机种子，预测的交互结果就会变，差异主要来自前几步去噪。只在这几步上做 RL、并加入动作奖励，真实轨迹上的成功召回从 72.7% 提到 90.6%。
- **[From Parts to Sim](https://huggingface.co/papers/2612.39800)**（上海 AI Lab）自底向上生成零件和关节，同时生成物理参数，得到可直接放进仿真器的铰接物体；用它采的轨迹训练的抓取策略能迁移到真实物体。

### 机器人

- **[WAM Beats VLA on Most Tasks in a Controlled Comparison](https://huggingface.co/papers/2612.41454)**（intelligence++）只换底座（Qwen3-VL-8B 对 Wan2.2-5B 视频模型），动作头、数据、训练流程完全相同。视频底座策略在 114 个任务中赢 62 个、平 20 个，扰动测试中优势更大。去掉训练时的未来画面预测，它就在全部 6 种设置里落后。是少见的干净对照，推荐。
- **[WEDex](https://huggingface.co/papers/2612.40532)**（WorldEngineAI）让前沿模型通过统一 harness 直接控制真机双五指手，33 个任务、4,305 次试验，人工按步骤打分。最好的 GPT-6.3 Astra 成功 45.2%，最弱 4.8%；超过 40% 的试验一步都没完成，最常卡在「拿着的东西去作用另一件东西」，如钥匙插锁。
- **[MoRA-World](https://huggingface.co/papers/2612.40964)**（HF 机构 ShangHai Moqi Intelligent Technology）把视频生成和 3D 引导结合成机器人练习场，用 7 种机器人和人手的 5,000 多小时视频预训练，4 步去噪下支持 24 fps VR 遥操作。用它生成数据训练后，5 个真机任务平均成功率从 18% 提到 66%。

## 本期观察

**自我改进的重心在从「改答案」移向「改 harness 和改改进方法本身」。** Multivac-RSI 和 RSI-Galaxy 来自不同团队，都把 harness 当作首要可编辑对象，再考虑是否把收益写进权重。Multivac-RSI 的化学与桌面对比给了一个提醒：改 harness 和改权重哪个有效因任务而异，平台需要能切换并在同一协议下比较。

**「看起来没坏」的地方常常藏着系统性偏差。** ReSink 里，丢 KV 这个在纯 Transformer 上没问题的操作，换到混合架构就悄悄抹掉了注意力汇点。State in Plain Words 里，agent 交接的摘要看似完整，却改写了事实的确定程度。RetakeBench 里，常用视频指标会给明显失败的结果打高分。三篇的共同结论是：迁移一个习惯做法到新结构之前，先测它依赖的隐含前提。

**机器人评测在向「可控对照 + 真机」靠拢。** WAM Beats VLA 用只换底座的设计把「视频预训练有没有用」说清楚了；WEDex 直接在真机上评前沿模型，并指出「说做完了」的自我判断不可靠。这两篇比单纯刷分的基准更有参考价值。

## 留给后续的问题

- ReSink 在真实多轮 agent 对话（段首不是普通单词，而是系统提示或工具输出）上是否同样有效？
- Multivac-RSI 里 GPT-6.2-Sol 的「挫折后锁死」，换一个提示或换 harness 能否消除，还是模型固有的行为风格？
- agent 交接摘要的事实状态改写（16.8%），能否用结构化字段（要求 / 建议 / 待定）显著降低？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.32186](https://huggingface.co/papers/2612.32186) | ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM |
| [2612.39353](https://huggingface.co/papers/2612.39353) | Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate |
| [2612.39578](https://huggingface.co/papers/2612.39578) | WorldVerse: Any Views To Compose, One World To Traverse |
| [2612.31967](https://huggingface.co/papers/2612.31967) | Organizational AGI: From Autonomous Agents to Self-Evolving Organizations |
| [2612.41368](https://huggingface.co/papers/2612.41368) | RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents |
| [2612.41443](https://huggingface.co/papers/2612.41443) | PixRenderer: VAE-Free Streaming Generative Reference Rendering |
| [2612.38897](https://huggingface.co/papers/2612.38897) | LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence |
| [2612.40964](https://huggingface.co/papers/2612.40964) | MoRA-World: A World Robots Can Practice In |
| [2612.39608](https://huggingface.co/papers/2612.39608) | Polyphase Looped Language Models |
| [2612.41454](https://huggingface.co/papers/2612.41454) | WAM Beats VLA on Most Tasks in a Controlled Comparison |
| [2612.41441](https://huggingface.co/papers/2612.41441) | Can Video Models Retake Dynamic Scenes from Extreme Viewpoints? |
| [2612.32047](https://huggingface.co/papers/2612.32047) | Human-Venus: A Vision-Language Model for Human-Centric Image and Video Understanding |
| [2612.39846](https://huggingface.co/papers/2612.39846) | Spatial Coding First Exam: Evaluating Native Spatial Coding of VLMs in Metric Space |
| [2612.39800](https://huggingface.co/papers/2612.39800) | From Parts to Sim: Bottom-Up Autoregressive Generation of Sim-Ready 3D Assets |
| [2612.41057](https://huggingface.co/papers/2612.41057) | Nesterov Policy Optimization |
| [2612.41332](https://huggingface.co/papers/2612.41332) | CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows |
| [2612.39173](https://huggingface.co/papers/2612.39173) | DreamTamer: From Lucky Samples to Reliable Futures in Action Conditioned World Models |
| [2612.39741](https://huggingface.co/papers/2612.39741) | DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts |
| [2612.38977](https://huggingface.co/papers/2612.38977) | CalibFlow: Self-Calibrated Spectral Flow for Training-Free Model Merging |
| [2612.35524](https://huggingface.co/papers/2612.35524) | Omni-Agent: Harnessing Agents for Any Modality |
| [2612.40097](https://huggingface.co/papers/2612.40097) | State in Plain Words: How Language Reshapes Work Across LLM Agent Handoffs |
| [2612.33738](https://huggingface.co/papers/2612.33738) | SingVL: Strengthening and Unifying Specialist Capabilities in Vision-Language Models |
| [2612.39594](https://huggingface.co/papers/2612.39594) | Asynchronous RL Done Right: Balance the Nodes Before Bounding Staleness |
| [2612.40532](https://huggingface.co/papers/2612.40532) | WEDex: Can Frontier Models Control Two Dexterous Hands in the Real World? |
| [2612.30876](https://huggingface.co/papers/2612.30876) | SpaceNeXt: Spatial Understanding Is All About Language-Geometry Consistency |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-25 07:57 UTC（`date -u`，周五，圣诞节）；`runlog check` 除本任务「start 已记、done 未记」外无空缺。上一份 `2026-12-24-hf-daily-papers-dec24b.md`（快照 `hf102`，12-24 17:41 UTC）；本份为当日早班，无后缀。
- 抓取目录 `hf103/`（先在 `/tmp/hf103`，抓取与全文、配图下载完成后 `cp -a` 到 `~/fetch-cache/hf103`，之后只追加了入库日志 `add.log`，旧快照未动）。取 12-11、12-14…12-26 共 14 个桶。

#### 桶读数

| 桶 | hf102 | hf103（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21、12-22、12-23 | 36 / 54 / 56 | 同左 | 0 | 0 |
| 12-24 | 40 | 42 | 2 | 0 |
| 12-25 | 非列表 | 23 | 23 | — |
| 12-26 | 未取 | 非列表（错误对象：`"date" must be less than or equal to "2026-12-24T00:00:00.000Z"`，但 12-25 桶实际可取） | — | — |

#### 抓取前的预测（`hf103/PREDICTION.txt`，先于任何 `curl` 写入）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-25 桶 | 变为列表，10 [0,30] | 23 | 成立 |
| 12-24 桶 | +3 [0,12]；消失 0–2 | +2；消失 0 | 成立 |
| 12-23 及更早 | +0–1；消失 0–1 | +0；消失 0 | 成立 |
| 12-26 桶 | 非列表 | 非列表 | 成立 |
| A | 点 13，[2,35] | 25 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf102` 新出现的 id | 25（12-24 桶 2 篇：Polyphase Looped、Asynchronous RL Done Right；12-25 桶 23 篇） |
| B | A 中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 25 |

- 精读全文：2612.32186、2612.39353 的 `huggingface.co/papers/{ID}.md` 都是真全文（86,107 / 137,808 字节，不是 52,630 字节外壳）。ReSink 的表格在 md 中只剩标题，结果表数字全部取自正文与附录文字（Table 4 的 PG-19 困惑度、Table 2 通道消融、Table 5 视频与推理链、附录 D.4 的 vLLM/SGLang）。Multivac-RSI 的 Table 4、5 在 md 中完整，Table 6–8 数字取自正文文字。
- 配图：ReSink 取 HTML `<img src>` 的 `2612.32186v1/fig1_teaser.png`（Figure 1）与 `fig2_arch_xray.png`（Figure 2）。Multivac-RSI 取 `2612.39353v1/architecture.png`（Figure 1）与 `<object data>` 的 `case2.svg`（按 figcaption 对应 Figure 5，cairosvg 转 1600 px 宽 PNG）。
- 同源聚合：上海 AI Lab 3 篇（Multivac-RSI、Spatial Coding First Exam、From Parts to Sim）、蚂蚁集团 3 篇（Human-Venus、CalibFlow、SingVL）、中科院自动化所 2 篇（WorldVerse、DESA），各自是不同项目。「自我改进」两篇（Multivac-RSI、RSI-Galaxy）与「模型合并」两篇（DESA、CalibFlow）都来自不同单位，按独立信号计。MoRA-World 的单位只按 HF organization 字段写。
- 入库：25 个 id 后台逐个跑 `add_paper.py --no-index --delay 0`，间隔 20 秒，25 个全部 `added 1`，库 3935→3960 条。后台作业在最后一次 sleep 时被时限终止，索引重建未执行，随后手动跑 `bib_index.py` 重建 `references/README.md`（3960 条）。
- 核验（`hf_digest_verify.py`；第一次跑时 ⑤ 有 18 篇尚未入库，等入库完成后重跑）：

```
① ids cited 25 not in window []   [checked 12-25 08:09 UTC vs snapshot ~/fetch-cache/hf103 (14 buckets, mtime 12-25 07:57–12-25 07:57 UTC)]
② References label↔title mismatches 0
③ figs referenced 4 unresolved [] unreferenced []
④ table rows 25 upvote mismatches []   [vs snapshot ~/fetch-cache/hf103 (14 buckets, mtime 12-25 07:57–12-25 07:57 UTC)]
⑤ 正文引用 25 个 id、不在 references.bib 里 0 []
```

</details>
