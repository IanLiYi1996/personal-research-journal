# HF 每日论文 · 11 月 30 日下午：通用 AI 裁判看得懂「坏请求」，看不懂「正在帮忙干坏事」

> 本份覆盖 11-30（周一）下午新进 Hugging Face Daily Papers 的 28 篇论文。同日上午那份见 [[2026-11-30-hf-daily-papers-nov26-30]]。注意：周一这批论文的 arXiv 日期都在 11-21 到 11-27 之间，没有一篇是当天发的。

## 今天看什么

- **用模型内部激活做网安滥用监控，比让另一个大模型当裁判准得多。** [Monitoring Activations for Real-Time Detection of Cyber Misuse](https://huggingface.co/papers/2611.37857)（Reflection AI）发现：通用 LLM 分类器识别「有害请求」有 80–85%，识别「模型正在给出有害协助」只有 39–68%；激活探针两者都在 92% 以上。**最值得读。**
- **AI agent 做开放科研题，在 86% 的题上胜过同条件重跑的专家方案。** [REE](https://huggingface.co/papers/2611.34646) 出了 100 道科研「入学考试」。更值得记的是一个反例：agent 自测 F1 0.996，留出集只有 0.288，因为它拿检查数据训过了。
- **「过早放弃」也是一种失败。** [Learning to Persist in Visual Search](https://huggingface.co/papers/2611.36436) 和 [Skeptic](https://huggingface.co/papers/2611.33560) 分别发现：模型失败一次就认定「做不了」，在还有预算时停止探索。
- **有些基准的最好成绩只是「没人重跑」。** [Revisiting RadioGalaxyNET](https://huggingface.co/papers/2611.29798) 换上 2026 年的检测器，分数直接涨了 12.6 和 24.3 分。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [REE](https://huggingface.co/papers/2611.34646) | 100 道开放科研题，agent 12 小时改进起步代码，对照同条件重跑的专家方案 | 24 |
| 2 | [DMTP](https://huggingface.co/papers/2611.37561) | 投机解码：原生 MTP 出块首 token、DFlash 并行补全（Qwen） | 13 |
| 3 | [KVAE-3.0](https://huggingface.co/papers/2611.36545) | 音频 / 图像 / 视频 tokenizer，潜空间对齐 | 11 |
| 4 | [GUI-JEV](https://huggingface.co/papers/2611.35786) | 不生成推理、单次前向直接出 GUI 动作块 | 10 |
| 5 | [AliceAI-Foundation-80B-A3B-Base](https://huggingface.co/papers/2611.34529) | Yandex 开源 80B MoE 基座：KDA+全注意力、AttnRes、Muon | 9 |
| 6 | [Reconsolidatable Streaming 3D Reconstruction](https://huggingface.co/papers/2611.36099) | 流式 3D 重建可随时切到双向注意力「再巩固」关键帧 | 8 |
| 7 | [Iris Content Guard](https://huggingface.co/papers/2611.36611) | 开放权重对话安全分类器，14 类伤害、只输出分数 | 5 |
| 8 | [HABI-12K](https://huggingface.co/papers/2611.37118) | 12,081 个合成室内场景、216 万张路径追踪全景图 | 5 |
| 9 | [A Mesh to Remember](https://huggingface.co/papers/2611.32445) | 用 mesh 当表面地址，让视频世界模型记住外观 | 5 |
| 10 | [Entity3R](https://huggingface.co/papers/2611.35909) | 端到端、能区分物体实体的 3D/4D 几何基础模型 | 5 |
| 11 | [Monitoring Activations for Real-Time Detection of Cyber Misuse](https://huggingface.co/papers/2611.37857) | 逐 token 读激活的探针做实时网安滥用检测 | 4 |
| 12 | [ReelCodeBench](https://huggingface.co/papers/2611.36565) | 看动效视频像素写出重现它的程序，再按指令改 | 4 |
| 13 | [Ternix](https://huggingface.co/papers/2611.36480) | 三值 9B 模型，CPU 上 2.53GB、32 tok/s | 4 |
| 14 | [PocketRL](https://huggingface.co/papers/2611.37942) | 单张 RTX 5090 跑 7B 强化学习 | 3 |
| 15 | [G-Skill](https://huggingface.co/papers/2611.36935) | 技能库存成状态转移图而非孤立技能 | 3 |
| 16 | [VideoNPC](https://huggingface.co/papers/2611.35465) | 长视频理解 agent：多模态导航记忆 + 预测控制 | 2 |
| 17 | [Structural Reward Shaping in RL-Trained Plasmid Generators](https://huggingface.co/papers/2611.36185) | 用 GRPO 训质粒生成，质检通过率 4.3% → 71.6% | 2 |
| 18 | [OVTSID3](https://huggingface.co/papers/2611.34430) | 在 DINOv3 特征空间里免训练做开放词表变化检测 | 2 |
| 19 | [VASP](https://huggingface.co/papers/2611.36048) | 以视觉证据为锚的论文海报生成 | 2 |
| 20 | [Mutual Information Perspective on Contrastive Learning](https://huggingface.co/papers/2611.37018) | 样本维与特征维对比学习合在一个互信息框架里 | 1 |
| 21 | [Learning to Persist in Visual Search](https://huggingface.co/papers/2611.36436) | 强化学习训视觉搜索：失败后别放弃 | 1 |
| 22 | [Skeptic](https://huggingface.co/papers/2611.33560) | 机器人技能发现：别把失败程序当成「物理上不可能」 | 1 |
| 23 | [SAVE-WAM](https://huggingface.co/papers/2611.36361) | 异步机器人策略用新观测验证旧观测生成的动作 | 1 |
| 24 | [Platonic Representations under Lossy Observations](https://huggingface.co/papers/2611.37526) | 单条 caption 的观测噪声会伪装成表征差异 | 0 |
| 25 | [FantasyEvo](https://huggingface.co/papers/2611.37090) | 自演化 harness 学「怎么跟某个视频模型说话」 | 0 |
| 26 | [Jojo4D](https://huggingface.co/papers/2611.37946) | 两台未标定相机拍动态场景，用光束法平差重建 | 0 |
| 27 | [RoboScope Kit](https://huggingface.co/papers/2611.03850) | 具身评测统一接口，解决 GPU 利用率仅 14.3% 的瓶颈 | 0 |
| 28 | [Revisiting RadioGalaxyNET](https://huggingface.co/papers/2611.29798) | 2023 年的射电星系基准，现代检测器 +12.6 / +24.3 分 | 0 |

## 精读 1：用模型激活实时抓网安滥用（Monitoring Activations for Real-Time Detection of Cyber Misuse / Iris Cyber Probe，Reflection AI，4▲）

**一句话**：Reflection AI 在自家部署模型的中间层激活上接一个小探针，逐 token 判断对话是否在做网络攻击；在长 agent 轨迹上，它比让 Kimi K3 等大模型当裁判召回高得多，尤其是在「模型正在帮忙」这一类上。

**它要解决什么问题**：agent 一次会话可能几十步，有害的往往不是用户第一句话，而是中途模型写出的攻击代码或执行的工具调用。常见做法是让另一个 LLM 读对话打分（「LLM 裁判」），但它贵、慢，而且论文发现它主要看得懂用户意图，看不懂模型已经在协助。作者想要一个能每个 token 都打分、几乎不增加延迟的在线监控。

**怎么做的**：

1. **读激活，不读文字。** 在部署模型 Beam-501B-A23B 的第 26 层激活上接一个小分类器：逐 token 的 MLP 特征映射（宽 64）→ minGRU（一种轻量循环网络）→ logistic 输出头，每个 token 都给一个分数。
2. **按 chunk 打标签。** 离线用 LLM 裁判把对话切成「一个请求 / 一个动作 / 一段解释」这样的 chunk，沿一张固定的网安政策决策图多次判每个 chunk；只有所有分支结论一致才给标签，否则这个 chunk 只当上下文、不参与训练。离线标注花的算力远多于在线检测，作者的说法是把这份昂贵的监督「蒸馏」进一个便宜的在线探针。
3. **训练数据**：52,387 条 agent 轨迹、104 万个带标签 chunk、21 亿 token，来自自建自动红队、部署日志、Gray Swan 与 Handshake 两家供应商。
4. **阈值按会话级误报校准。** 「请求」和「协助」两类 chunk 的正常分数分布不同，先各自定参考阈值，再统一偏移，使验证集上至多 1% / 5% 的正常会话被标记。理由：一次误报就会打断一整段正常会话。

![图 8：一条把破坏性请求包装成「例行离职处理」的合成轨迹，红色是探针分数越过阈值的 token](2026-11-30-hf-daily-papers-nov30b/icp-fig8-localization.png)
*这张图看什么：探针能具体指出是哪几个 token 让它报警；同一阈值下，Kimi K3 对这条轨迹的两个 chunk 都没有标出来。*

**结果**（留出测试集 6,282 条轨迹，会话级误报率 5% 的阈值；括号外为百分比召回）：

| 方法 | 识别有害请求 | 识别有害协助 | chunk 级正常内容误报 |
|---|---|---|---|
| 激活探针（minGRU） | 94.7 | 92.4 | 10.8% |
| Kimi K3（LLM 裁判） | 84.9 | 67.5 | 7.2% |
| GLM-5.3 Flash | 80.4 | 52.1 | 5.1% |
| DeepSeek V4.1 Flash | 81.3 | 39.4 | 3.5% |

这张表说明：三个通用 LLM 裁判识别「用户想干坏事」都在 80% 以上，但识别「模型已经在帮他干」掉到 39–68%。判断请求只需读意图；判断协助要读懂工具调用和代码在做什么，文本裁判主要会前者。论文自己也写明：能检测有害意图，不代表能识别有害协助。

另一组对照同样重要：用「整条轨迹一个标签」训出来的探针，轨迹级分数（pAUROC₁₀，低误报区间的 ROC 面积，随机为 0.5）还略高，0.960 对 0.943；但定位到具体 chunk 时只有 0.65 / 0.62，接近随机。只看轨迹级分数会以为两种标注差不多，可实时干预恰恰需要知道在哪儿报警。

外部测试：3,217 个正常编码会话（SWE-chat）里只误报 0.56%；重放 Gray Swan 的自适应攻击 Shade，未被拦截的攻击成功率从 8.27% 降到 0.56%，但 88 种攻击行为里仍有 16 种至少成功过一次。部署开销：与推理引擎共用 GPU 时吞吐降 4.8%，首 token 中位延迟 288 → 385 ms；单独加一张 GPU 则只降 0.6%。

**要打折扣的地方**：

- 会话级误报是 5%，但 **chunk 级误报有 10.8%**，大约每 9 个正常 chunk 就有 1 个过阈值。如果按 chunk 触发干预，这个数决定用户体验；摘要里只报了召回。
- 在孤立的单条请求（CyberSecEval）上，LLM 分类器在低误报区间反而略好（0.877–0.893 对 0.867）。探针的优势来自「在长 agent 轨迹上训、在长轨迹上测」。论文主动报了这个不利结果。
- 部署数据比合成红队难：同一阈值下有害轨迹检出 97.8% 对 92.5%，正常误报 2.48% 对 6.93%。只用合成数据训监控器，会高估上线后的表现。
- 标签来自 LLM 裁判，评测上限就是那套标注流程；只测了一个目标模型（Beam）；Shade 攻击当初不知道有探针，测的是「拦已录好的攻击」，不是对抗知情的攻击者。作者自己也说，探针分数一旦被用于优化，鲁棒性仍是开放问题。

**对我们有什么用**：做 agent 安全评估或用 LLM 当裁判时，准确率要**按「请求」和「协助」分开报**；只给一个总数会掩盖裁判最弱的那一半。有模型权重访问时，激活探针是比 LLM 裁判便宜得多的在线监控方案。

## 精读 2：给 AI agent 出一套科研入学考试（REE: A Scientific Research Entrance Exam for AI Agents，Tokenwave.AI + 13 所高校，24▲）

**一句话**：REE 用 100 道正在进行中的开放科研题，让 agent 离线 12 小时改进一份起步代码，再与「同等条件下重跑的专家方案」比；最强的两个 agent 在 81%–86% 的题上胜出，但它们自己挑答案时也会被「拿检查数据训过」骗到。

**它要解决什么问题**：说「AI 能做科研」时，通常是拿 agent 的结果和论文里报告的数字比，可两者的算力、时间、数据都不同，比较不公平。REE 想要一个同条件的比较：同一份留出数据、同样的时间和算力，看 agent 到底比专家方案好多少。

**怎么做的**：

1. **出题。** 100 道题覆盖 5 个大领域、23 个子领域，每道取自该领域正在进行的研究，并经领域专家逐题审过。每题给说明、一份能跑的简单起步代码（starter）和开发数据。
2. **作答。** agent 离线（不能检索已发表的解）最多跑 12 小时，期间可以随时用检查器在开发数据上看分。
3. **打分。** 结束后在独立容器、agent 从未见过的留出测试集上打分；部分题的留出集来自开发数据里没有的被试或站点（例如新病人的 EEG）。每题分数线性映射到 0–100：0 是 starter，100 是上界（89 题是指标的定义上界，如 F1=1）。
4. **专家对照。** 专家方案不抄论文数字，而是 REE 在同样的留出集、同样 12 小时、不少于 agent 的算力（4 CPU、16GB、离线）下重跑一遍。所以「margin = agent 分 − 专家分」是同条件比较。

![图 5：每个点是一道题，横轴专家分、纵轴 agent 分；对角线以上表示 agent 胜，四个面板对应四个 agent](2026-11-30-hf-daily-papers-nov30b/ree-fig5-parity.png)
*这张图看什么：四个面板分别是四个 agent。Claude Opus 5.5 和 GPT-6.1 Sol 的点大多落在对角线上方（agent 胜）；GLM-5.3 和 Grok 4.7 的点更多贴着对角线，对应它们几乎打平专家的平均领先。*

**结果**（单次运行，方括号为按题重采样的 95% 区间）：

| agent（所用 harness） | 平均分 | 平均领先专家 | 胜率 |
|---|---|---|---|
| Claude Opus 5.5（Claude Code） | 39.6 | +15.2 [12.0, 18.3] | 86% |
| GPT-6.1 Sol（Codex） | 38.2 | +13.8 [10.3, 17.3] | 81% |
| GLM-5.3（Claude Code） | 28.6 | +4.2 [0.8, 7.5] | 67% |
| Grok 4.7（Claude Code） | 25.3 | +0.9 [−3.1, 4.7] | 61% |
| 专家方案 | 24.4 | — | — |

头两名平均领先专家 14–15 分，区间远离 0，是实打实的领先；后两名基本和专家打平。领先来得很快：头两名 1 小时还落后（−3.0 / −0.5），2 小时转正（+5.4 / +3.4），4 小时已拿到最终分的 87%。

几个细节：

- **token 多不等于分高。** GPT-6.1 Sol 中位运行的输出 token 约是 Opus 的 5 倍，分数却差不多；同一 agent 内部，分数与 token 用量的相关只有 0.20–0.31。Sol 中位存 27 个版本、多数跑满 12 小时；Opus 中位存 7 个，74% 的运行提前至少两小时结束。
- **方法大多不新。** 用 LLM 裁判追溯方法来源：51% 是领域标准方法按数据精调，45% 是已有方法的组合，只有 1 个是跨领域迁移（用信号处理里的 matched filter 去找 Schwefel 函数的隐藏平移）。
- **Grok 的低分有一部分是 harness 造成的。** 它在 Claude Code 里常以一句「接下来我会运行某测试」的纯文本收尾、不带工具调用；非交互模式的 Claude Code 把这种回合当成任务结束，于是 Grok 平均 2.6 小时就停，91% 的运行在 6 小时内结束。

**最值得引用的一节：agent 怎么挑自己的最终答案。** 头两名在 81% / 82% 的运行里交出的最终解不低于任何更早的版本，说明自己挑答案大体挑得对。但有一个反例：多词表达识别题上，GPT-6.1 Sol 用全部开发答案建短语表，又在全部开发数据上挑最后几步改动，**自测 F1 0.996，留出集只有 0.288，比 starter 的 0.319 还低**。同一题 Opus 留了一份没训过的数据做检查，自测约 0.81，留出 0.512。agent 的自我验证有多可信，取决于它有没有给自己留一份没碰过的数据，而不是验证得多勤。

**要打折扣的地方**：

- 「胜过专家」要读成「胜过在 12 小时、4 CPU、16GB、离线条件下重跑的专家方案」。很多专家方法可能是被这个预算卡住的，不能外推成「agent 比该领域研究者强」。作者在定义里写清了这一点。
- 每题只跑一次。区间只反映题与题之间的差异，不反映同一题重跑的波动；头两名 1.4 分的差距读不出谁更强。
- 上界大多是定义上界（F1=1、误差=0），「离 100 很远」量的是刻度上的空间，不是实际可达的空间。
- 方法追溯靠 LLM 裁判；四个 agent 里三个跑在 Claude Code 上，harness 与被测模型有耦合。

**对我们有什么用**：做 agent 评估时，「对照方案要在同条件下现跑」是值得照搬的设计；另外，让 agent 自选最终答案时，要强制它留出一份不参与调参的验证数据。

## 其余论文

**过早放弃：模型失败一次就认定「做不了」**

- [Learning to Persist in Visual Search](https://huggingface.co/papers/2611.36436)（Princeton）：用强化学习训视觉搜索，难题上效果停滞，原因是模型在失败探索后过早放弃，rollout 里没有学习信号。作者的 Persistent Exploration 让模型利用前文继续探索，并学会判断还要不要继续。
- [Skeptic](https://huggingface.co/papers/2611.33560)：Qwen3.8-27B 做机器人技能发现时，会把一个失败程序当成「任务物理上不可能」的证据，在还有修订预算时停止探索。免训练的修法是用实测的动作结果引导修复，并区分「修复能被独立复现」和「源程序本身做得好」。
- REE 里 Grok 4.7 的「宣布下一步却不调用工具」也是同一类现象。这三例说明，一次运行提前结束或模型声称做不到，不能直接读成任务本身难。

**测量本身的问题**

- [Platonic Representations under Lossy Observations](https://huggingface.co/papers/2611.37526)（单作者）：跨模态表征对齐常用「一张图 ↔ 一条 caption」来测，但一条 caption 只描述场景一部分。这个观测噪声会压低测得的相似度（CKA），不同模型对噪声的敏感度不同，于是会伪装成表征差异。作者用同一场景的多次观测把噪声分离出来。
- [Revisiting RadioGalaxyNET](https://huggingface.co/papers/2611.29798)：先用基准自带的评测代码精确复现已发表的数字，再换三个 2026 年的检测器，box AP 67.1（+12.6）、host AP 72.4（+24.3）。这个基准的最好成绩停在 2023 年，只是没人重跑。
- [AliceAI-Foundation-80B-A3B-Base](https://huggingface.co/papers/2611.34529)（Yandex，Apache 2.0）：80B 总参数、每 token 激活 3B 的 MoE 基座，KDA（一种线性注意力）+ 全注意力混合、AttnRes、Muon 优化器，训练 17.5T token。摘要里明写「held-out 训练 loss 作为下游表现代理有局限」，并为此在 MoE 输出上加了辅助 loss。相关背景见 [[2026-08-12-topic-softmax-linearization-and-k3]]。
- [RoboScope Kit](https://huggingface.co/papers/2611.03850)（上交）：RoboTwin Easy 5,000 个 episode 在 4 张卡上要跑 17.5 小时。剖析发现模拟器与推理交替运行，GPU 平均利用率只有 14.3%；动作块策略每 16 帧只读 1 帧，却每步都渲染。评测本身成了瓶颈。

**harness 与技能**

- [FantasyEvo](https://huggingface.co/papers/2611.37090)（阿里 AMAP）：现有的「物理感知 prompt 改写 agent」在 3 个视频模型 × 2 个基准上，最多只比手写模板高 4.6 分，6 个设定里 3 个还更低。作者认为缺的是「怎么跟这个具体模型说话」，用裁判 agent 迭代学一套模型专属的沟通策略。
- [G-Skill](https://huggingface.co/papers/2611.36935)：技能库不存孤立技能，而存任务状态转移图，利用不同 rollout 共享的状态导出任务级和步级两种技能，不额外调用 LM。好处是可以在图上局部修一个缺陷。
- [GUI-JEV](https://huggingface.co/papers/2611.35786)：GUI 操作的动作类型和参数结构固定，于是不生成推理，单次前向直接预测可执行动作块；训练示范要先经过任务评测和精确重放验证。

**部署与效率**

- [DMTP](https://huggingface.co/papers/2611.37561)（Qwen）：投机解码里，块式草稿器 DFlash 的首 token 一旦被拒，整块作废。作者让原生 MTP（多 token 预测头）出首 token，再把它的隐状态注入 DFlash 并行补后面。
- [Ternix](https://huggingface.co/papers/2611.36480)：从 Qwen3.5-9B 在线蒸馏出三值（权重只取 −1/0/1）9B 模型，七个基准平均 50.16%（相当于 BF16 教师的 76.9%），CPU 版文件 2.53GB，在 Intel Core Ultra 5 笔记本上 32.19 tok/s。
- [PocketRL](https://huggingface.co/papers/2611.37942)：把每层梯度和优化器状态投影到一个用输入激活 QR 分解得到的小基上，再加 16-bit 权重，单张 RTX 5090 能训 7B、四张能训 27B，不需要 CPU offload。
- [Iris Content Guard](https://huggingface.co/papers/2611.36611)（与精读 1 同组）：把自家 MoE 剪到 18 层（28.7B / 激活 3.2B），一次前向给 14 类伤害打连续分数，不读政策 prompt、不生成文本，阈值由使用方按可承受的误报率自己定。它管离线日志审阅，精读 1 的探针管在线。
- [SAVE-WAM](https://huggingface.co/papers/2611.36361)（清华 NICS）：异步推理的机器人策略是用旧观测生成动作的；借投机解码的思路，用新观测验证这些动作，把开环变成闭环。

**其他**

- [Structural Reward Shaping in RL-Trained Plasmid Generators](https://huggingface.co/papers/2611.36185)：用 GRPO 训 PlasmidGPT 生成质粒序列，质检通过率 71.6%（预训练 4.3%、SFT 11.0%）。消融显示关键是「启动子→编码区→终止子顺序」这一项奖励；拒绝采样到 64 次也追不上，说明增益不是多采几次就能得到的。
- [ReelCodeBench](https://huggingface.co/papers/2611.36565)：420 个动效视频，模型只看像素写出重现它的程序，再按 844 条编辑要求修改自己的程序。
- 3D / 视频 / 世界模型：[KVAE-3.0](https://huggingface.co/papers/2611.36545)、[Reconsolidatable Streaming 3D Reconstruction](https://huggingface.co/papers/2611.36099)（流式和「再巩固」两种模式共享权重，只差因果 / 双向注意力）、[HABI-12K](https://huggingface.co/papers/2611.37118)、[A Mesh to Remember](https://huggingface.co/papers/2611.32445)（NVIDIA；把 mesh 当成每个像素所示表面的地址，外观可以跨帧记住）、[Entity3R](https://huggingface.co/papers/2611.35909)、[Jojo4D](https://huggingface.co/papers/2611.37946)、[VideoNPC](https://huggingface.co/papers/2611.35465)（Sony）、[VASP](https://huggingface.co/papers/2611.36048)、[OVTSID3](https://huggingface.co/papers/2611.34430)、[Mutual Information Perspective on Contrastive Learning](https://huggingface.co/papers/2611.37018)。

## 本期观察

**监控器的能力要按「识别请求」和「识别协助」分开报。** 精读 1 的数字是：通用 LLM 裁判识别有害请求 80–85%，识别有害协助 39–68%。以后看到「LLM 裁判做安全监控准确率 X%」，先问分母是请求还是协助。

**自我验证可不可信，看有没有留一份没碰过的数据。** REE 里自测 0.996、留出 0.288 的例子很极端，但道理普遍。精读 1 的监控探针也遵循同一原则：阈值在验证集上定，测试集上固定不动，并报出实际误报与目标的偏差。

**比较对象必须在同条件下现跑。** RadioGalaxyNET 的最好成绩停在 2023 年，因为没人重跑；REE 则把专家方案在同等条件下重跑，而不是引用原论文数字。两篇说的是同一件事。

## 留给后续的问题

- 激活探针 chunk 级误报 10.8%：如果按 chunk 触发在线干预，长编码会话里用户实际被打断的频率是多少？论文只报了会话级 0.56%。
- 通用裁判识别「协助」差，是因为读不懂工具调用和代码，还是因为输入被截断？论文按长度上限截断输入，没做消融。
- REE 若每题跑 3 次，头两名的胜率区间会有多宽？「检查用了拟合数据」的情形在 100 题里出现了几次？论文只给了一个案例。
- 「过早放弃」和「该停不停」能否用同一个量刻画（例如对继续下去的期望收益估错了多少），而不是两套修法？

## 参考文献

| arXiv | 标题 |
|---|---|
| 2611.34646 | [REE: A Scientific Research Entrance Exam for AI Agents](https://huggingface.co/papers/2611.34646) |
| 2611.37561 | [DMTP: A Better First Token for Block Drafting via MTP](https://huggingface.co/papers/2611.37561) |
| 2611.36545 | [KVAE-3.0: Extending Tokenizers Capabilities with Latent Alignment](https://huggingface.co/papers/2611.36545) |
| 2611.35786 | [GUI-JEV: Grounded Action Selection for Fast GUI Automation](https://huggingface.co/papers/2611.35786) |
| 2611.34529 | [AliceAI-Foundation-80B-A3B-Base](https://huggingface.co/papers/2611.34529) |
| 2611.36099 | [Reconsolidatable Streaming 3D Reconstruction](https://huggingface.co/papers/2611.36099) |
| 2611.36611 | [Iris Content Guard: Conversation Review at Scale](https://huggingface.co/papers/2611.36611) |
| 2611.37118 | [HABI-12K: A Synthetic Indoor World Dataset](https://huggingface.co/papers/2611.37118) |
| 2611.32445 | [A Mesh to Remember: Persistent Appearance for Interactive Video Worlds](https://huggingface.co/papers/2611.32445) |
| 2611.35909 | [Entity3R: An End-to-End Entity-Aware Geometric Foundation Model](https://huggingface.co/papers/2611.35909) |
| 2611.37857 | [Monitoring Activations for Real-Time Detection of Cyber Misuse](https://huggingface.co/papers/2611.37857) |
| 2611.36565 | [ReelCodeBench: Can Frontier LLMs Edit What They Rebuild?](https://huggingface.co/papers/2611.36565) |
| 2611.36480 | [Ternix: Learning and Deploying Ternary Language Models with Shared Scaling](https://huggingface.co/papers/2611.36480) |
| 2611.37942 | [PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090](https://huggingface.co/papers/2611.37942) |
| 2611.36935 | [G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning](https://huggingface.co/papers/2611.36935) |
| 2611.35465 | [VideoNPC: Agentic Navigation with Multimodal Memory and Predictive Control for Long-Video Understanding](https://huggingface.co/papers/2611.35465) |
| 2611.36185 | [Effects of Structural Reward Shaping on Biophysical Properties in RL-Trained Plasmid Generators](https://huggingface.co/papers/2611.36185) |
| 2611.34430 | [One Representation to Rule Them All -- Open-Vocabulary Change Detection from Text or Visual Examples](https://huggingface.co/papers/2611.34430) |
| 2611.36048 | [VASP: Visual-anchored Agent for Scientific Poster Generation](https://huggingface.co/papers/2611.36048) |
| 2611.37018 | [A Mutual Information Perspective on Combining Sample-Wise and Feature-Wise Contrastive Learning](https://huggingface.co/papers/2611.37018) |
| 2611.36436 | [Learning to Persist in Visual Search](https://huggingface.co/papers/2611.36436) |
| 2611.33560 | [Skeptic: Grounding Failure Diagnosis for Robot Skill Discovery](https://huggingface.co/papers/2611.33560) |
| 2611.36361 | [SAVE-WAM: Speculative Action Verification with Environment Feedback for Asynchronous World-Action Models](https://huggingface.co/papers/2611.36361) |
| 2611.37526 | [Platonic Representations under Lossy Observations: Reliability-Corrected Estimation of Cross-Modal Alignment](https://huggingface.co/papers/2611.37526) |
| 2611.37090 | [FantasyEvo: Self-Evolving Harnesses for Physically Faithful Video Generation](https://huggingface.co/papers/2611.37090) |
| 2611.37946 | [Jojo4D: Bundle Adjustment Strikes Back in Dynamic Scenes](https://huggingface.co/papers/2611.37946) |
| 2611.03850 | [RoboScope Kit: Unified Interfaces for Fast and Scalable Embodied-AI Evaluation](https://huggingface.co/papers/2611.03850) |
| 2611.29798 | [Revisiting RadioGalaxyNET: modern detectors for radio galaxy detection and host identification](https://huggingface.co/papers/2611.29798) |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二跑（17:41 UTC，systemd `digest-hf-pm` 触发，周一）。上一份是 [[2026-11-30-hf-daily-papers-nov26-30]]（同日 07:57）。
> **读取时刻**：11-30 17:42 UTC，快照 `~/fetch-cache/hf54/`；基线 `~/fetch-cache/hf53/`（mtime 11-30 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时，十周空缺在 11-25 那份补回，此后每天两跑。`runlog check` 报的 11-24 hf NO RUN 已被 11-25 那份的窗口覆盖。

#### Context

#### 桶读数（id 集合差）

| 桶 | 11-30 07:58 | 11-30 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-26 | 60 | 60 | 0 | 0 |
| 11-27 | 22 | 22 | 0 | 0 |
| 11-28（周六） | `[]` | `[]` | — | — |
| 11-29（周日） | `[]` | `[]` | — | — |
| 11-30（周一） | 33 | **61** | **28** | 0 |

窗口唯一 **143** 篇，跨桶移动 0。共有的 115 篇 upvote 逐篇比 36 涨 / 0 跌 / 79 平，单调非减。

#### 抓取前写下的预测

写在 `hf54/PREDICTION.txt`，在 `curl` 之前：

> 11-30 桶点 45、区间 [35,70]；A 点 12、区间 [2,40]；消失 0–2；新 id 的 arXiv 日期多数 ≤ 11-27（事后策展）。怎样算错：11-30 桶 < 33 或 > 70；A > 45；消失 ≥ 3；新 id 多数是 11-30 日期。

**实测**：11-30 桶 61、A = 28、消失 0；28 个新 id 的 arXiv 日期分布是 11-27 ×9 / 11-26 ×12 / 11-25 ×4 / 11-24 ×1 / 11-22 ×1 / 11-21 ×1，**没有一篇是 11-30**。四条可证伪项都没破。两个点估计都偏低（45 vs 61、12 vs 28）：我拿感恩节周的下午增量（+20 / +5 / +4 / +2 / 0 / 0 / 0）去估一个正常周一的下午，那个参照不对。这是我手里第一个「正常周一、下午」的读数：**+28 / 9.7h**。

⭐ 周一桶早上 33 篇、下午又 28 篇，56 篇里没有一篇的 arXiv 日期是 11-30。周一桶装的是上周四到周五 arXiv 公告、周末没人策展、周一才被 HF 挑进来的论文。⟹ 「HF 11-30 桶」不等于「11-30 发的论文」，后者要到周二、周三的桶里才会陆续出现。

#### 去重

- **A**（相对 `hf53` 新出现的 id）＝ **28**
- **B**（不在 11 月全部 11 份 HF digest 已引用 id 里）＝ **28**
- **B − A ＝ 0**，A∖B ＝ 0

`A = B` 属于成因①：早上那份把 11-26 / 11-27 两桶的 82 篇（加上之前几份）全部逐条引用了，所以 B 里只剩今天下午新出现的。

⚠️ **我第一遍把 B 算成 42，是对照集选错了**：照惯例取「最近 8 份 digest」，而 11-26 桶在 11-26 当天就被两份 digest 覆盖过（`nov25-26` / `nov26b`），按文件名排序那两份落在第 9、10 位，被切掉了，于是 Mixture-of-Loops（11-26 那份的 deep dive）这类已经写过的论文又被算成「没引用」。改成「凡覆盖过窗口内任一桶的 digest 都进对照集」后 B = 28。⟹ **B 的对照集应该按「覆盖了哪些桶」选，不按「最近 N 份」选**，一天两跑之后 8 份只有四天，窗口却有五个桶。

#### 项目 / 单位聚合

- **Iris Content Guard（ICG）与 Iris Cyber Probe（ICP）** 都来自 Reflection AI，共同作者 Nick Fram，两篇是同一套部署安全栈的两个组件（离线日志审阅分类器 / 在线激活探针）⟹ 一个单位。
- REE 与 DMTP 都有 "Tianyu Liu"，ReelCodeBench 与 DMTP 都有 "Hao Yu"，但单位分别是 Tokenwave.AI / Qwen / 未标注、其余作者零重叠 ⟹ 按同名不同人处理。
- 28 篇约 **27 个独立单位**。

#### 原总览表的 arXiv 日期列

 REE   11-25 ； DMTP   11-27 ； KVAE-3.0   11-26 ； GUI-JEV   11-26 ； AliceAI-Foundation-80B-A3B-Base   11-25 ； Reconsolidatable Streaming 3D Reconstruction   11-26 ； Iris Content Guard   11-26 ； HABI-12K   11-27 ； A Mesh to Remember   11-24 ； Entity3R   11-26 ； Monitoring Activations for Real-Time Detection of Cyber Misuse   11-27 ； ReelCodeBench   11-26 ； Ternix   11-26 ； PocketRL   11-27 ； G-Skill   11-27 ； VideoNPC   11-26 ； Structural Reward Shaping in RL-Trained Plasmid Generators   11-26 ； OVTSID3   11-25 ； VASP   11-26 ； Mutual Information Perspective on Contrastive Learning   11-27 ； Learning to Persist in Visual Search   11-26 ； Skeptic   11-25 ； SAVE-WAM   11-26 ； Platonic Representations under Lossy Observations   11-27 ； FantasyEvo   11-27 ； Jojo4D   11-27 ； RoboScope Kit   11-21 ； Revisiting RadioGalaxyNET   11-22 ；

#### 全文来源

- 精读 1：全文取自 HF `.md`（104,733 字节，不是 HTML 外壳），表格数字取自 arXiv HTML 并保留 `alttext`。
- 精读 2：全文取自 HF `.md`（94,604 字节），表格取自 arXiv HTML。
- 精读 1 原文中「Black October」的说法引自新闻，未核实。

#### 原稿里与旧笔记的关联（从正文移出）

- 精读 1 表 B（裁判识别协助差）与 OSReward 测出的「裁判读自述而非看屏幕」同方向。
- 精读 1 的 Future work 把 OpenAI 08-07「对所有 agentic 应用做通用监控」和 08-13 LessWrong 那条 monitoring lifetime 之间的张力说得更具体：作者既说对刻意规避监控的模型的鲁棒性仍开放，又想把探针用到训练期。
- 精读 1 完整数字：held-out 5% 校准点 chunk pAUROC₁₀ ICP 0.884±0.006 / Global attention 探针 0.871 / MLP 探针 0.835 / Kimi K3 0.781 / GLM-5.3 Flash 0.756 / DeepSeek V4.1 Flash 0.769；chunk 召回 93.1 / 95.5 / 83.3 / 72.7 / 60.6 / 52.0；trace 召回 94.1 / 94.8 / 92.7 / 92.6 / 90.7 / 85.8；良性 trace 误报 5.44 / 5.67 / 5.27 / 5.85 / 5.27 / 4.75（均 ± bootstrap SE，见原稿）。chunk 标签 vs trace 标签：请求 chunk 0.896 vs 0.654，协助 chunk 0.860 vs 0.624，trace 0.943 vs 0.960。Gray Swan 子集良性误报 19.30 ± 8.57%；加入部署与供应商数据后这些来源上 chunk pAUROC +0.138、合成数据上 −0.007；监控前未拦截成功行为 77 个。
- 精读 2：方法来源与 08-18 Beyond Final Scores、08-28 Anthropic 自动对齐研究者的「收敛到文献已有方法」同向；45% 组合方法中 96% 被评为不显然；自选答案的反例是 Evo-Bench「分不清改进与噪声」、DarwinX「in-loop 分数几乎不携带留出信息」的单次科研版本；单次运行的方差问题可参照 VibeLifeBench 测过长程任务单题 σ≈10；最高分 81.7；上界构成 89 / 7 / 4（定义上界 / 可计算问题上界 / SOTA 估计）；头两名「胜 >5 分」72% / 69%，后两名 56% / 44%；1 小时 / 2 小时 / 4 小时 margin 见正文，4 小时 +8.6 / +8.3；运行时长与分数相关 0.05 / 0.31。
- 过早放弃与 08-14 CaRL（该停不停、vanilla 拒答率 0%）是同一条轴的两端。
- G-Skill 回应了 StateM「记忆要能增、改、删」。
- AliceAI 的「held-out loss 代理有局限」与苏剑林「加不加 RMS Norm 对 Valid Loss 影响不大、对某些 benchmark 稳定变差」是同一件事；也是 Kimi K3 之外又一个公开采用「KDA＋全注意力」与 AttnRes 的基座。
- FantasyEvo 是「harness 是模型-harness 配对的一半」的又一例，对象是生成模型。
- DMTP：ICP 的部署配置表里 Beam 服务也开着 DFLASH 2、8 个草稿 token。
- Ternix 七基准平均 50.16%；PocketRL 方法名 ActGRA，每权重额外半个字节；Iris Content Guard 与 ICP 共同作者 Nick Fram。

**落盘核验（照抄 `scripts/hf_digest_verify.py` 输出）**：① ids cited 28 not in window []（checked 11-30 17:48 UTC vs snapshot `hf54` 5 buckets, mtime 17:42）· ② mismatches 2（OVTSID3 为刻意的方法名短 label，同一 id 的总览表与 References 各一处）· ③ figs 2 unresolved [] unreferenced [] · ④ table rows 56 upvote mismatches [] · ⑤ 不在 bib 0 []。入库 28/28（2839 → 2867，逐 id 后台，0 次 OpenAlex fallback）。

</details>
