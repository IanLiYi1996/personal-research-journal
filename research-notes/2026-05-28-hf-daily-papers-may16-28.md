# HF 每日论文 · 5 月 16 日–28 日：多模态模型「答对但引错」，开源模型尤其严重

> **Date**: 2026-05-28
> **Tags**: #digest #huggingface #weekly #agent-harness #rlvr #document-vqa #auto-research

> 本份覆盖 2026-05-16 至 05-28 进入 Hugging Face Daily Papers 的论文，精选 25 篇，精读 4 篇：CiteVQA、Code as Agent Harness、DelTA、AutoResearchClaw。

## 今天看什么

- **文档问答只看答案对不对，会掩盖「引用的出处是错的」。** [CiteVQA](https://huggingface.co/papers/2605.12882)（269▲，本期第一）要求模型同时框出证据位置，只有答案和出处都对才得分。最强的 Gemini-3.1-Pro 得 76.0，最强开源模型 Qwen3-VL-235B 只有 22.5，10B 以下开源模型不到 10。**做 RAG 和金融文档的最值得读。**
- **agent 外面那层「harness」被写成了一门学科。** [Code as Agent Harness](https://huggingface.co/papers/2605.18747)（209▲）把代码当作 agent 推理、行动、记忆和多 agent 协作的共同底座，并指出「agent 自己写出来的临时代码」是最被忽视的一层。
- **RLVR 的更新其实是一个线性判别器。** [DelTA](https://huggingface.co/papers/2605.21467)（204▲）发现格式词、连接词这类高频共享 token 稀释了训练信号，给 token 重新加权后，Qwen3-8B 数学平均分从 25.14 涨到 28.40。
- **自动科研系统：人在几个关键点介入最好。** [AutoResearchClaw](https://huggingface.co/papers/2605.20025)（184▲）在自家基准上比 AI Scientist v2 高 54.7%；7 种人机协作模式里，只在 6 个关键点介入的 CoPilot 模式最好。
- **GUI agent 的训练数据开始不靠人工标注。** Video2GUI（录屏合成轨迹）、OpenComputer（可验证的软件环境）、MobileGym（浏览器里的手机仿真）同期出现。

## 论文总览（精选 25 篇）

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [CiteVQA](https://huggingface.co/papers/2605.12882) | 文档问答「答对但引错」；最强 Gemini-3.1-Pro 严格分 76.0 | 269 |
| 2 | [Code as Agent Harness](https://huggingface.co/papers/2605.18747) | 把代码当 agent 的执行底座，三层框架梳理 100 多项工作 | 209 |
| 3 | [DelTA](https://huggingface.co/papers/2605.21467) | RLVR 是隐式线性判别器；压低共享 token 后 Qwen3-8B +3.26 分 | 204 |
| 4 | [Anti-Self-Distillation](https://huggingface.co/papers/2605.11609) | 用 PMI 信号替代在线自蒸馏，避免「自我塌缩」 | 193 |
| 5 | [SkillOpt](https://huggingface.co/papers/2605.23904) | 像深度学习优化器那样迭代技能文档，按指标更新、可回滚 | 186 |
| 6 | [AutoResearchClaw](https://huggingface.co/papers/2605.20025) | 多 agent 辩论 + 失败自愈的自动科研，比 AI Scientist v2 高 54.7% | 184 |
| 7 | [TransitLM](https://huggingface.co/papers/2605.22355) | 不依赖地图基础设施，让 LLM 直接给出公交线路 | 175 |
| 8 | [Perception or Prejudice](https://huggingface.co/papers/2605.22109) | 多模态模型判断人物性格时停留在第一印象和刻板印象 | 169 |
| 9 | [When Vision Speaks for Sound](https://huggingface.co/papers/2605.16403) | 视频大模型的「听懂音频」多半是看画面猜的 | 149 |
| 10 | [Video2GUI](https://huggingface.co/papers/2605.14747) | 用录屏视频反向合成大规模 GUI 操作轨迹 | 144 |
| 11 | [PhysBrain 1.0](https://huggingface.co/papers/2605.15298) | 把视频转成物理理解语料，补 VLA 模型的物理先验 | 143 |
| 12 | [Mega-ASR](https://huggingface.co/papers/2605.19833) | 大规模真实声学仿真，提升真实场景语音识别的鲁棒性 | 131 |
| 13 | [DVAO](https://huggingface.co/papers/2605.25604) | 多奖励 GRPO 里做动态方差自适应的 advantage | 128 |
| 14 | [SkillsVote](https://huggingface.co/papers/2605.18401) | 技能的采集、推荐、演化全生命周期治理 | 126 |
| 15 | [MMSkills](https://huggingface.co/papers/2605.13527) | 多模态技能 = 提示词 + 代码 + 学到的视觉策略 | 118 |
| 16 | [LongLive-2.0](https://huggingface.co/papers/2605.18739) | NVFP4 全栈并行，长视频训练和推理都更快、更省显存 | 111 |
| 17 | [LocateAnything](https://huggingface.co/papers/2605.27365) | 并行解码边框，代替逐 token 生成坐标 | 108 |
| 18 | [π-Bench](https://huggingface.co/papers/2605.14678) | 评测主动型个人助理在长流程任务上的表现 | 102 |
| 19 | [Lens](https://huggingface.co/papers/2605.21573) | 3.8B 文生图模型在多个基准上超过 6B 以上的模型 | 101 |
| 20 | [Full Attention Strikes Back](https://huggingface.co/papers/2605.16928) | 约 100 步训练把全注意力转成稀疏注意力，长上下文几乎无损 | 93 |
| 21 | [HRM-Text](https://huggingface.co/papers/2605.20613) | 受生物启发的高效预训练，不靠堆规模 | 88 |
| 22 | [OpenComputer](https://huggingface.co/papers/2605.19769) | 带验证器的软件世界，给电脑操作 agent 做可验证训练环境 | 81 |
| 23 | [AI for Auto-Research](https://huggingface.co/papers/2605.18661) | 自动科研路线图和使用指南，称全自动一篇论文约 15 美元 | 67 |
| 24 | [OSCAR](https://huggingface.co/papers/2605.17757) | INT2 精度的 KV 缓存量化，按谱协方差做旋转 | 63 |
| 25 | [SciAtlas](https://huggingface.co/papers/2605.22878) | 大规模科研知识图谱，给研究型 agent 提供结构化背景 | 55 |

## 精读 1：多模态模型「答对但引错」（CiteVQA，北京大学 / 上海人工智能实验室，269▲）

**一句话**：CiteVQA 要求模型回答文档问题时同时框出证据所在的区域，用「答案和引用都对才得分」的严格指标审计了 20 个多模态大模型，发现几乎所有模型都大量「答对但引错」。

**它要解决什么问题**：现有文档问答基准（DocVQA、MP-DocVQA、MMLongBench-Doc、SlideVQA、ViDoRe V3）基本只看最终答案，最多给一个页级的粗略引用。模型可能凭训练时的背景知识猜对答案，但实际依据的是文档里错误的区域。在法律、金融、医疗场景，答错还能被查出来，引错却很难被人工审计发现。作者把这叫做「归因幻觉」（Attribution Hallucination）。代码：<https://github.com/opendatalab/CiteVQA>

![图 1：CiteVQA 的设计](2026-05-28-hf-daily-papers-may16-28/2605.12882-fig1.png)
*这张图看什么：(a) 任务要求同时给出答案和元素级的边框；(b) 数据集规模：711 份 PDF、平均 40.6 页、7 个领域、中英双语；(c) 所有模型的答案准确率都还可以，但严格分大幅下滑，差距就是归因幻觉（来源：arXiv 2605.12882 Fig. 1）。*

**怎么做的**：

1. **数据集**：1,897 个问题、711 份 PDF（平均 40.6 页）、中英双语、7 个领域。人工给 41 页长文档逐题标边框不现实，所以作者设计了 4 步自动流水线。
2. **自动标注**：先把多份文档按语义关联起来；再用 agent 把 MinerU 解析出来的零散片段连成证据链；把真实问答提炼成模板；最后用多模态模型验证。
3. **「关键证据」怎么判定**：把某个候选区域遮掉，让模型重新作答。遮掉后答不出来，它就是关键证据。这比人工选框更接近「模型真正用得上的证据」。
4. **指标**：召回（引用是否覆盖了真实证据）、相关度（引用区域和答案逻辑是否对得上）、答案准确率（传统指标），以及最终的 **SAA（Strict Attributed Accuracy，严格归因准确率）**：答案对且引用对才得分。

![图 2：自动标注流水线](2026-05-28-hf-daily-papers-may16-28/2605.12882-fig2.png)
*这张图看什么：从左到右是多文档关联、证据包抽取、问答模板化、遮挡验证四步，最后一步决定哪些区域算「关键证据」（来源：arXiv 2605.12882 Fig. 2）。*

**结果**：

| 模型 | 答案准确率 | 严格分 SAA | 差距 |
|---|---|---|---|
| Gemini-3.1-Pro-Preview | 86.1 | 76.0 | 10.1 |
| GPT-5.4 | 87.1 | 59.0 | 28.1 |
| Qwen3-VL-235B-A22B（最强开源） | 72.3 | 22.5 | 49.8 |
| Qwen3.6-Plus | 85.9 | 17.5 | 68.4 |
| Gemma-4-26B-A4B | 48.4 | 6.2 | 42.2 |

大部分模型答案准确率在 70–87 之间，看起来不错，但严格分掉到 20–50。GPT-5.4 答案准确率最高，严格分却输给 Gemini-3.1-Pro 17 分，Gemini 系列在引用对齐上明显更强。Qwen3.6-Plus 是最极端的例子：答案 85.9 分，严格分只有 17.5。10B 以下的开源模型严格分都不到 10。需要从多处分散证据综合作答的题目，所有模型都更差。

![图 3：20 个模型的详细评测结果](2026-05-28-hf-daily-papers-may16-28/2605.12882-fig3.png)
*这张图看什么：对比每一行的 Ans. 列和 SAA 列，两列之间的落差就是「答对但引错」的比例（来源：arXiv 2605.12882 Fig. 3）。*

完整结果表里还有 Gemini-3-Flash-Preview（84.5 / 65.4）、Gemini-2.5-Pro（82.2 / 47.0）、Seed2.0-Pro（81.3 / 44.1）、Qwen3-VL-32B（72.3 / 17.3）、GLM-5V-Turbo（49.6 / 12.8）。

**要打折扣的地方**：

- 「关键证据」由多模态模型遮挡验证得出，标注本身依赖模型，可能偏向某些模型的看法。
- 只覆盖 7 个领域的 PDF，扫描件、手写件等更难的情形没有单独报告。

**对我们有什么用**：做 RAG 和金融文档问答时，应该把「引用是否正确」加进评测。一个 RAG 系统答案准确率 90 分，引用严格分可能只有 30。Anthropic 的 [Agent Skills 文章](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) 强调文档引用必须可验证，CiteVQA 给了这个直觉一个量化证据。对国产开源多模态模型（Qwen-VL、GLM-V）来说，这是很明确的能力缺口。

## 精读 2：把 agent 外面那层软件写成一门学科（Code as Agent Harness，UIUC / Meta / 斯坦福，209▲）

**一句话**：这篇 60 多页的综述把 LLM agent 看成「模型 + harness」两部分（harness 负责派发工具、分配资源、路由消息、保持状态），并把代码放在中心：代码不只是 agent 的产出，而是它推理、行动、建模环境和多 agent 协作的共同底座。论文列表：<https://github.com/YennNing/Awesome-Code-as-Agent-Harness-Papers>

**它要解决什么问题**：LLM 和代码的研究过去分两类。一类把代码当输出（HumanEval、SWE-bench）；一类把代码当行动的载体（PAL、Voyager、Code-as-Policies）。作者提出第三个层次：代码是 agent「推理 → 行动 → 保持状态 → 多 agent 协作」的统一底座。同时，各家 agent 框架各说各话，缺少共同词汇。

**怎么做的**：三层框架。

1. **接口层：代码作为接口。** 用于推理（PAL、Chain-of-Code、SatLM：把推理写成程序，交给解释器或符号求解器检查）；用于行动（SayCan、Code-as-Policies、Voyager、RoboCodex：生成的代码就是可执行策略）；用于描述环境（WorldCoder、CWM、Code2World、SWE-bench、AgentBench：用程序状态、代码仓库、执行轨迹表示环境）。
2. **机制层：代码作为机制。** 规划（CodePlan、MapCoder、CodeTree）；记忆（CodeMem、AutoCoderOver、RepoCoder、MemGovern）；工具使用（ToolCoder、ToolNet）；反馈控制（AgentCoder、AdaCoder、AgentHarness：用静态分析、运行时错误、测试和人类反馈迭代修复）。
3. **多 agent 编排。** 角色（经理、规划、编码、审查、测试），协作方式（结对编程、修复、辩论、红蓝对抗），拓扑（集中式、分布式、流式，如 AutoGen、MetaGPT、Self-Collaboration）。

![图 4：三层分类法总览](2026-05-28-hf-daily-papers-may16-28/2605.18747-fig1.png)
*这张图看什么：接口、机制、多 agent 扩展三层，每层下面列出 4–8 个研究方向，全文按这个顺序展开（来源：arXiv 2605.18747 Fig. 1）。*

![图 5：代码在接口层扮演的三种角色](2026-05-28-hf-daily-papers-may16-28/2605.18747-fig2.png)
*这张图看什么：左边「代码帮 agent 推理」（交给执行器、求解器检查），中间「代码把意图变成动作」（机器人、GUI、API 调用），右边「代码让环境可检查、可追溯」（仓库、日志、测试轨迹）（来源：arXiv 2605.18747 Fig. 2）。*

**作者最看重的一个区分**：长程 agent 系统由三种东西耦合而成。

1. 模型自身的能力：推理、感知、规划。
2. 系统预先提供的 harness 基础设施：工具、API、沙箱、记忆、校验器。这是 OpenAI 和 Anthropic 目前 [harness engineering](https://www.anthropic.com/engineering) 主要研究的对象。
3. **agent 自己创建的代码产物**：它自己写、执行、观察、修改、保存、共享的代码，比如回归测试、临时工具、DSL 程序、可执行工作流、可复用技能。

作者认为第 3 类最被忽视、也最重要，Claude Code、Codex 这类系统的威力主要来自这里。

![图 6：接口层代表工作的时间线](2026-05-28-hf-daily-papers-may16-28/2605.18747-fig3.png)
*这张图看什么：推理、行动、环境三条线从 2022 年的 PoT、SayCan 一路排到 2026 年的 ReCode、UI-Voyager、Code2World，可以看到这个方向这两年明显加速（来源：arXiv 2605.18747 Fig. 3）。*

![图 7：机制层代表工作的时间线](2026-05-28-hf-daily-papers-may16-28/2605.18747-fig4.png)
*这张图看什么：规划、记忆、工具、控制、优化五类机制按年份排开；「优化」一行（GEPA、Meta-Harness、AutoHarness）几乎全是 2025–2026 年的新工作，说明自动改进 harness 是最新的方向（来源：arXiv 2605.18747）。*

**结果**（综述归纳的 6 个开放挑战）：

| 挑战 | 含义 |
|---|---|
| 评估不只看最终成功 | 还要看过程质量、能否恢复、有无副作用 |
| 反馈不完整时的验证 | 只有部分反馈时怎么判断对错 |
| 不退步地改进 harness | 迭代 harness 时怎么不引入回归 |
| 多 agent 共享状态一致 | 多个 agent 同时读写时保持一致 |
| 安全关键动作的人类监督 / 扩展到多模态环境 | 高风险操作需要人把关；视觉、音频环境如何接入 |

**要打折扣的地方**：

- 综述没有新实验，三层框架是作者的组织方式。
- 「第 3 类最重要」是作者观点，目前还没有评测基准来衡量 agent 自建代码产物的质量。

**对我们有什么用**：设计 agent 系统时可以用这套词汇（接口、机制、产物、编排）当检查清单。特别值得做的是第 3 类：让 agent 把自己写的测试、临时工具保存下来并复用，并为它建评测。

## 精读 3：RLVR 的更新其实是一个线性判别器（DelTA，中国人民大学 / 蚂蚁国际，204▲）

**一句话**：DelTA 证明 RLVR 的序列级更新等价于 token 梯度空间里的一个线性判别器，而高频共享 token 把判别边界拉偏了；给 token 按区分度重新加权后，Qwen3-8B 在 7 个数学基准上平均分从 25.14 涨到 28.40。代码：<https://github.com/RUCBM/DelTA>

**它要解决什么问题**：RLVR（reinforcement learning with verifiable rewards，用可自动判对错的奖励做强化学习）是 GRPO、DAPO 等推理后训练方法的统称。它的监督在回答层面：一个回答只有一个分数（advantage）。但参数更新是逐 token 累积的，两者粒度不匹配。近期工作（Meng 2026、Ma 2026）发现 RLVR 只让少数 token 的概率剧烈变化，大部分 token 几乎不动。那到底是哪些 token 被推高、哪些被压低？由什么决定？

**怎么做的**：

1. **把更新写成判别器。** 对一个问题采样 G 个回答，按 advantage 分成正负两组。标准 RLVR 相当于把两组的 token 梯度加权平均，得到正中心 c⁺ 和负中心 c⁻。一个 token 的概率被推高还是压低，取决于它的梯度更靠近 c⁺ 还是 c⁻。整个更新等价于以 (c⁺ − c⁻) 为边界的线性判别。
2. **找到问题。** 「Let's」「##」「Therefore」、公式分隔符这类高频 token 在正负回答里都大量出现，它们的梯度把两个中心同时拉向同一个与任务无关的「背景方向」。结果是真正有区分力、但出现得少的推理 token（比如关键的数学操作）被淹没。
3. **修法。** 给每个 token 估一个区分度系数：梯度方向只在一侧常见、对侧很少的，系数大；两侧都常见的，系数小。在自归一化的 RLVR 目标里用这个系数重新加权，等于重塑了判别边界。实现上只是在 GRPO/DAPO 损失里加一个 token 级乘子，不加网络、不改模型。

![图 8：DelTA 方法示意](2026-05-28-hf-daily-papers-may16-28/2605.21467-fig2.png)
*这张图看什么：第 1 步收集每个 token 的梯度；第 2 步算出正负两个中心，中间灰色重叠区就是共享特征；第 3 步给靠近本侧中心、远离对侧的 token 高权重，重叠区低权重；第 4 步迭代后，两个中心只由有区分力的 token 决定（来源：arXiv 2605.21467 Fig. 2）。*

**结果**（7 个数学基准的平均分，包括 AIME24、AIME25、HMMT 等）：

| 模型 | 最强同规模基线 | DelTA |
|---|---|---|
| Qwen3-8B-Base | 25.14 | 28.40 |
| Qwen3-14B-Base | 37.29 | 39.91 |

8B 上提升 3.26 分，相当于相对提升约 13%；14B 上提升 2.62 分。在代码生成（HumanEval+、MBPP+、LiveCodeBench）、另一个模型 Olmo3-7B-Base 以及领域外推理任务上也保留了增益。

![图 9：训练中的奖励曲线](2026-05-28-hf-daily-papers-may16-28/2605.21467-fig3.png)
*这张图看什么：前 80 步两者几乎重合，之后 DAPO 的奖励回落到 0.65 左右，DelTA 继续升到接近 0.78（来源：arXiv 2605.21467）。*

![图 10：训练中的回答长度](2026-05-28-hf-daily-papers-may16-28/2605.21467-fig4.png)
*这张图看什么：DAPO 的回答长度在 80 步左右达到约 3800 token 后一路缩短到约 1900，DelTA 则持续增长到 5000 以上，说明它在没有长度奖励的情况下保住了长推理（来源：arXiv 2605.21467）。*

**要打折扣的地方**：

- 主要结果在 Qwen3 两个规模上，其他模型只验证了 Olmo3-7B。
- 提升约 3 分，原笔记没有记录方差；论文附录有重复生成的评估，可以去核对显著性。

**对我们有什么用**：这是一个几乎零成本的 RLVR 改动（一个 token 级乘子），做推理模型后训练时值得直接试。它也提供了一个看问题的角度：训练信号被格式 token 稀释时，先检查 token 级的梯度分布。

## 精读 4：自动科研系统，从一条直线变成可迭代的循环（AutoResearchClaw，UNC / UCSC / CMU 等，184▲）

**一句话**：AutoResearchClaw 用多 agent 辩论、失败自愈、数字和引用核验、7 种人机协作模式、跨运行经验积累五个机制，把自动科研流程从「一次跑到底」改成可迭代的循环；在 ARC-Bench 上严格总分 0.648，比 AI Scientist v2 的 0.419 高 54.7%。

**它要解决什么问题**：作者对比了 AI Scientist v2、AIDE、Agent Laboratory 等系统，归纳出三个结构性短板：

| 短板 | 后果 | 例子 |
|---|---|---|
| 假设由单个 agent 提出并自己评 | 弱假设筛不掉 | AI Scientist v2 同一个模型既提议又打分，陷入「自我表扬」 |
| 执行失败就终止 | 丢掉中间结果，回避高风险实验 | AIDE 遇到 import 错误就放弃整条轨迹 |
| 每次运行之间没有记忆 | 重复犯同样的错 | Agent Laboratory 跑 10 次会重复第 1 次就出现的 bug |

作者认为这三个问题互相耦合：更好的假设减少执行失败，更稳的执行保住中间结果，跨运行经验同时改善假设和执行，所以必须一起解决。

**怎么做的**：

![图 11：AutoResearchClaw 的整体流程](2026-05-28-hf-daily-papers-may16-28/2605.20025-fig1.png)
*这张图看什么：一个研究想法依次经过「发现」（界定范围、查文献、多 agent 辩论出假设）、「实验」（自愈执行、第二轮辩论分析结果、决定转向还是精修）、「写作」（起草、审稿、修改、四层引用核验）三个阶段；橙色是可选的人工检查点，底部的跨运行演化把经验带到下一次（来源：arXiv 2605.20025 Fig. 1）。*

1. **两轮多 agent 辩论。** 假设阶段由「创新者」（提高风险高回报的想法）、「务实者」（评估硬件和时间预算）、「反对者」（主动找漏洞）讨论，再由综合者提炼出 2–4 个可证伪的假设，每个都带检验标准和所需基线。结果阶段由「乐观者」（找强发现）、「怀疑者」（查统计显著性和混杂因素）、「方法学家」（查可复现性和数据泄漏）讨论，综合者区分「被支持」和「未被支持」的发现后才进入写作。每组 3 个 agent，避免回音室。
2. **失败自愈的执行。** 每个实验先按架构深度、文件数、难度、历史失败率打分，分数高于 0.6 交给外部 AI 编码工具（如 Claude Code），低于 0.6 走内置的多阶段代码 agent。执行在 Docker 里分三阶段：装依赖（联网）、取数据（联网）、跑实验（**断网**），防止下载现成结果作弊；指标通过只读的评测程序上报，生成的代码改不了评测。实验失败或退化时，系统在「继续 / 同方向修 / 换方向」三者中选一个，换方向时把失败当作新证据带回假设阶段。
3. **数字和引用双重核验。** 执行时建一个已核验数字的白名单（每个条件的均值、标准差、每个随机种子的测量）。写作时表格只能从白名单取数；写完后再抽出全文所有数字比对，摘要、结果、实验部分出现白名单里没有的数字就整篇拒收。引用走四层核验：DOI（CrossRef）→ 模糊标题（OpenAlex）→ arXiv ID → Semantic Scholar，再由 LLM 判断相关性，分为已核验、可疑、幻觉三类，幻觉引用直接删除。
4. **7 种人机协作模式 + SmartPause。** SmartPause 根据系统的不确定度自动决定何时暂停，研究者经常推翻的阶段会更频繁地暂停。

| 模式 | 介入点数 | 在哪里介入 |
|---|---|---|
| Full-Auto | 0 | 完全不介入 |
| Gate-Only / Pre-Experiment / Post-Experiment | 各 3 | 文献筛选、实验设计、终检 / 只在实验前 / 只在实验后 |
| **CoPilot** | **6** | 高杠杆点：选题研讨、基线选择、论文合写 |
| Thorough | 约 10 | 所有阶段边界 |
| Step-by-Step | 约 23 | 每个阶段都要批准 |

5. **跨运行演化。** 每次运行结束，从修复记录、转向/精修决策、人工反馈、核验结果里提取结构化的教训（类别 + 严重度 + 建议对策）。新运行开始时按类别检索，并按时间衰减加权：

$$w(l) = s(l) \cdot \exp\left(-\ln 2 \cdot \frac{\Delta t}{T_{1/2}}\right)$$

默认半衰期 30 天，即 30 天前的教训权重减半。教训以自然语言加进提示词，不需要重训，适用于任何模型。

**结果**（ARC-Bench 实验阶段，25 个主题，严格总分）：

| 系统 | 严格总分 |
|---|---|
| AI Scientist v2 | 0.419 |
| AIDE-ML | 0.511 |
| AutoResearchClaw（Full-Auto，无人介入） | 0.596 |
| AutoResearchClaw（CoPilot） | 0.648 |

54.7% 是 CoPilot 模式对 AI Scientist v2 的相对提升。即使完全不让人介入，Full-Auto 也明显高于两个基线，作者据此认为主要收益来自系统设计而不是人。人机协作消融（10 个主题、端到端跑到出论文）的结论是：**最好的不是完全自治，也不是逐步审批，而是只在 6 个高杠杆点介入的 CoPilot。** 完全自治会在关键决策点犯下无法挽回的错；逐步审批成本高，人也容易疲劳到随手点同意。

**要打折扣的地方**：

- ARC-Bench 是作者自己的基准，并用 LLM 当裁判打分，54.7% 应理解为在自家基准上的内部对比，不是自动科研能力的实质突破。
- 25 个主题里，Full-Auto 有 2 个没跑出有效结果，都涉及复杂的多组件实验。
- 54.7% 用的是有人介入的 CoPilot 模式，和完全自动的 AI Scientist v2 比并不完全对等。

**对我们有什么用**：两点可以直接搬到一般的 agent 设计里。第一，「失败也是信息」：工具调用失败后不要只是重试或终止，而是把失败信号交还给规划器。第二，「数字白名单」：凡是 agent 写进报告的数字，都必须能追溯到实际执行记录，这对我们写 digest 一样适用。跨运行教训的时间衰减，也和 [Anthropic 的 Skills 设计](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) 中「经验需要选择性遗忘」的思路一致。

## 其余论文

### agent 技能与自动科研

- **[SkillOpt](https://huggingface.co/papers/2605.23904)**（186▲）：现在的技能文档大多是手写、一次性生成或松散迭代，没有任何「梯度信号」。SkillOpt 给每个技能引入评价指标和受控的更新策略，让技能演化可观测、可回滚。
- **[SkillsVote](https://huggingface.co/papers/2605.18401)**（126▲）：从长程 agent 轨迹中采集经验、推荐给新任务、再根据反馈演化，把技能当成有版本、有质量、有负责人的可治理资源。
- **[MMSkills](https://huggingface.co/papers/2605.13527)**（118▲）：把技能扩展到多模态视觉 agent，一个技能不只是提示词，而是「提示词 + 代码 + 学到的视觉策略」三件套。这三篇都在批评今天「提示词 + bash」形态的技能太扁平，和 Anthropic Claude Code 的 [SKILL.md](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) 思路一致：要把技能当成软件工件来管。
- **[AI for Auto-Research](https://huggingface.co/papers/2605.18661)**（67▲）：自动科研的路线图加实操指南，声称目前最便宜的全自动论文生成已降到约 15 美元一篇。
- **[SciAtlas](https://huggingface.co/papers/2605.22878)**（55▲）：把分散的论文、数据集、模型编织成大规模科研知识图谱，给研究型 agent 提供结构化背景。
- **[Forecasting Scientific Progress](https://huggingface.co/papers/2605.22681)**：能否用 AI 预测科学进展？按时间分组评估后发现，现有模型只能预测短期趋势，长期突破仍不可预测。

### RLVR 与奖励

- **[Anti-Self-Distillation](https://huggingface.co/papers/2605.11609)**（193▲）：在线自蒸馏（OPD，让模型向「看到了标准答案的自己」对齐）是推理 RL 的主流后训练方法之一。作者证明这会导致「自我塌缩」：模型学不到新东西，只是强化已有的模式。他们提出基于 PMI（点互信息）的替代信号，避免塌缩，同时保住长思维链的推理结构。
- **[DVAO](https://huggingface.co/papers/2605.25604)**（128▲）：多个奖励同时用时，标准 GRPO 的 advantage 估计方差会爆炸。DVAO 动态地按方差自适应，让多奖励融合更稳。
- **[Minimal RLVR](https://huggingface.co/papers/2605.21468)**：只用秩 1 的权重轨迹也能训出有效的 RLVR，说明参数空间的几何结构出乎意料地低维。
- **[Learning to Foresee](https://huggingface.co/papers/2605.11739)**：在线蒸馏之所以提效，不是因为监督信号更密，而是因为隐含了一种「前瞻」机制。
- **长上下文 RL**：[GoLongRL](https://huggingface.co/papers/2605.19577) 做面向能力、多任务对齐的长上下文 RLVR；[ACC](https://huggingface.co/papers/2605.21850) 把 agent 轨迹编译成长上下文训练数据，省去人工策划长文档；[Process Rewards with Learned Reliability](https://huggingface.co/papers/2605.15529) 让过程奖励模型不只判断「这一步对不对」，还给出「这个判断有多可信」，下游可以选择性地采信。

### 多模态的故障模式

- **[When Vision Speaks for Sound](https://huggingface.co/papers/2605.16403)**（149▲）：视频大模型的「音频理解」经常是视觉假象，比如看到狗就说「听到了狗叫」，不管实际音轨是什么。新基准 VS4S 验证了这一点：在保留音频、替换视频的对照设置下，模型表现急剧下降。
- **[Perception or Prejudice](https://huggingface.co/papers/2605.22109)**（169▲）：现有基准只给性格判断打数值分。作者改成开放式生成题，发现模型输出几乎全是第一印象和刻板印象：穿西装就「专业可靠」，有纹身就「叛逆」。

加上 CiteVQA，三篇把「幻觉」细分成了三种：引用出处错（归因幻觉）、用一种模态冒充另一种（模态幻觉）、按外表下结论（判断幻觉）。每一种都需要专门的基准才能暴露。

### GUI 与电脑操作 agent

| 论文 | 一句话 |
|---|---|
| [Video2GUI](https://huggingface.co/papers/2605.14747) | 从录屏视频反向合成 GUI 操作轨迹，作为通用 GUI agent 的预训练数据 |
| [OpenComputer](https://huggingface.co/papers/2605.19769) | 带验证器的软件世界，给电脑操作 agent 提供可验证的 RL 环境 |
| [MobileGym](https://huggingface.co/papers/2605.26114) | 在浏览器里运行的轻量手机 GUI 仿真，可大规模并行 |
| [π-Bench](https://huggingface.co/papers/2605.14678) | 评测主动型个人助理在长流程任务上的表现 |
| [Macaron-A2UI](https://huggingface.co/papers/2605.24830) | 给个人 agent 生成界面的生成式 UI 模型 |

GUI agent 训练最大的两个瓶颈是数据量和奖励信号。录屏合成轨迹解决前者，可验证仿真器解决后者，这条路线很可能成为接下来 GUI agent 训练的主线。

### 视频生成与世界模型

| 论文 | 一句话 |
|---|---|
| [LongLive-2.0](https://huggingface.co/papers/2605.18739) | NVFP4 全栈并行，长视频训练和推理同时加速且省显存 |
| [Gamma-World](https://huggingface.co/papers/2605.28816) | 生成式多 agent 世界建模，不再局限于双人场景 |
| [WBench](https://huggingface.co/papers/2605.25874) | 交互式视频世界模型的多轮评测基准 |
| [EvalVerse](https://huggingface.co/papers/2605.23271) | 面向专业电影级视频生成、考虑制作流程的评测 |
| [Enhancing Train-Free Infinite-Frame Generation](https://huggingface.co/papers/2605.18233) | 不训练也能让视频模型生成连贯的长视频 |
| [WorldKV](https://huggingface.co/papers/2605.22718) | 世界检索 + KV 压缩，让自回归视频保持持久的世界状态 |
| [PhysX-Omni](https://huggingface.co/papers/2605.21572) | 统一刚体、软体、关节体，生成可直接用于仿真的 3D 资产 |

### 长上下文与推理效率

| 论文 | 一句话 |
|---|---|
| [Full Attention Strikes Back](https://huggingface.co/papers/2605.16928) | 约 100 步训练把全注意力迁移成稀疏注意力，几乎无损 |
| [OSCAR](https://huggingface.co/papers/2605.17757) | INT2 KV 缓存量化，按谱协方差做旋转 |
| [OScaR](https://huggingface.co/papers/2605.19660) | 极致 KV 缓存量化的「奥卡姆剃刀」式简化 |
| [HRM-Text](https://huggingface.co/papers/2605.20613) | 受生物启发的高效预训练，不靠暴力扩大规模 |
| [Lens](https://huggingface.co/papers/2605.21573) | 3.8B 文生图模型在多个基准上超过 6B 以上的模型 |

这几篇的共同思路是保住已有的预训练投入，在后训练阶段做优化，比从头训一个高效架构更容易落地。

其他：[TransitLM](https://huggingface.co/papers/2605.22355)（175▲）跳过地图基础设施，让 LLM 直接给出公交线路，并发布了大规模的无地图公交数据；[PhysBrain 1.0](https://huggingface.co/papers/2605.15298)（143▲）把视频转成物理理解语料，补 VLA 模型缺的物理先验；[Mega-ASR](https://huggingface.co/papers/2605.19833)（131▲）用大规模真实声学仿真提升真实场景语音识别的鲁棒性；[LocateAnything](https://huggingface.co/papers/2605.27365)（108▲）并行解码边框，明显加快视觉定位。

## 本期观察

**评测正在从「答对率」转向「过程可信度」。** CiteVQA 看出处，When Vision Speaks for Sound 看信息来自哪个模态，带可信度的过程奖励看每一步，AutoResearchClaw 的数字白名单看报告里的数字是否真实。它们都在说同一件事：只看最终答案已经不够。这是幻觉研究从「模型会瞎编」走到「具体怎么瞎编」的自然延伸。

**agent 工程从比较框架走向建立学科。** 一边是 Code as Agent Harness 这样把 100 多项工作放进统一框架的综述，一边是 SkillOpt、SkillsVote、MMSkills 同周出现，把技能从「提示词模板」变成可优化、可治理、可演化的资源。AutoResearchClaw 则给自动科研提供了一套相对完整的脚手架。

**RLVR 研究在拆机制。** DelTA（判别器视角）、Anti-Self-Distillation（自蒸馏会塌缩）、Minimal RLVR（秩 1 就够）、DVAO（多奖励下方差爆炸）、Learning to Foresee（蒸馏提效来自前瞻）都在问「GRPO 内部到底在做什么」，而不是再加一个新技巧。

## 值得追的问题

1. 技能的「梯度」是什么？SkillOpt 把技能演化比作优化器，但技能的指标、损失和反向信号还没有明确定义。
2. 如果 RLVR 更新真的是判别器，那么不平衡采样、奖励塑形、advantage 归一化是否都可以从判别器视角重新审视？
3. 「答对引错」是 RAG 系统的根本问题还是对齐问题？如果在 SFT 阶段加入引用对齐（类似 Anthropic Citations API 的做法），能否从根上解决？
4. AutoResearchClaw 的跨运行教训会不会饱和？教训库覆盖了大部分常见错误之后，新教训的边际价值会快速下降。
5. agent 自己生成的临时工具，质量怎么评测？目前还没有基准。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2605.12882](https://huggingface.co/papers/2605.12882) | CiteVQA（代码：[opendatalab/CiteVQA](https://github.com/opendatalab/CiteVQA)） |
| [2605.18747](https://huggingface.co/papers/2605.18747) | Code as Agent Harness（[论文列表](https://github.com/YennNing/Awesome-Code-as-Agent-Harness-Papers)） |
| [2605.21467](https://huggingface.co/papers/2605.21467) | DelTA（代码：[RUCBM/DelTA](https://github.com/RUCBM/DelTA)） |
| [2605.20025](https://huggingface.co/papers/2605.20025) | AutoResearchClaw |

其余论文链接见总览表与各节。HF Daily Papers 主页：<https://huggingface.co/papers>。ARC-Bench 详见 AutoResearchClaw 论文附录。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取范围

- 覆盖 2026-05-16 至 05-28，共 9 个发布日，去重后 394 篇，精选 25 篇，4 篇精读。原「References」一节写的是「本期覆盖 2026-05-18 至 2026-05-28」，与开头的 05-16 不一致，保留原样记录在此。
- API：`GET https://huggingface.co/api/daily_papers?date=YYYY-MM-DD&limit=50`
- 上一份 digest：[2026-05-15 (May 8-15)](/research-notes/2026-05-15-hf-daily-papers-may8-15.md)
- 原文正文按 HF feed 排名引用编号（如 Minimal RLVR #51、Learning to Foresee #39、Forecasting Scientific Progress #56），这些是全量排名序号，不在精选 25 篇表里。
- 本份没有保存抓取快照，无法跑 `hf_digest_verify.py`；改写后用保留性检查确认链接、图片、arXiv id 未丢失。

#### 改写时对照论文原文的更正（2026-12-15）

- **DelTA 数字**：原表写 DAPO 基线 47.8 → 51.0（8B）、53.4 → 56.0（14B），并据此算出「6.8% 相对提升」。打开 arXiv HTML（2605.21467）核对，这四个数字在论文中不存在；论文写的是「最强同规模基线」25.14 → 28.40（8B）、37.29 → 39.91（14B），最强基线是 SAPO 而不是 DAPO。已按论文改正，相对提升改为约 13%。
- **DelTA 其他**：原文说「换到 LLaMA-3 系列依然有效」「包括 GSM8K, MATH, AIME, AMC, OlympiadBench」。论文里没有 LLaMA，第二个模型是 Olmo3-7B-Base；数学基准含 AIME24、AIME25、HMMT，没有找到 GSM8K、AMC、OlympiadBench。已改正。
- **DelTA 图注**：原文把 fig2 写成「token 梯度分布可视化」、fig4 写成「各层判别度分布」。打开图片核对：fig2 是方法四步示意图，fig3 是奖励曲线，fig4 是回答长度曲线。已改正。
- **Code as Agent Harness 图注**：原文把 fig2 写成「Harness Mechanisms」、fig3 写成「5 个落地领域」、fig4 写成「6 个 open challenge」。打开图片核对：fig2 是接口层三种角色，fig3 是接口层时间线，fig4 是机制层（规划/记忆/工具/控制/优化）时间线。已改正；6 个开放挑战保留为正文表格。
- **AutoResearchClaw 数字**：原表写 AIDE-ML 约 38、AI Scientist v2 约 45、AutoResearchClaw 约 70。论文正文是严格总分 AI Scientist v2 0.419、AIDE-ML 0.511、Full-Auto 0.596、CoPilot 0.648（54.7% = 0.648 / 0.419 − 1）。已按论文改正。原文「25 ML topics + 20 科学领域 topics」与论文表 2「25 topics」不一致，正文只写 25 个主题。
- 新增图片 `2605.20025-fig1.png`：取自 arXiv HTML `2605.20025v2/figures/main_figure.png`（PNG，约 3.6MB）。
- 删去的推断性说法：「Anthropic 之前提出的 Code as Agent Harness 视角」（无出处）、「2026 年 agent 工程的系统观奠基之作」、「类似 2017 年 Transformer 之后 attention 成为学科」、「像 Adam 出来后的 second moment 拆解」、「未来 6 个月会出现统一框架」、「AI Scientist 像 v0.1，这是 v1.0」。原文「5 月初 OpenAI、Sakana AI 都在推自动科研」无出处，已删。

</details>
