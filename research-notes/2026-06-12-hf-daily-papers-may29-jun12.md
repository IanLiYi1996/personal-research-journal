# HF 每日论文 · 5 月 29 日–6 月 12 日：agent 在真实行业工作上，最强配置也只通过四分之一

> **Date**: 2026-06-12
> **Tags**: #digest #huggingface #weekly #agent-benchmark #peft #world-model #on-policy-distillation
> 覆盖 5-29 到 6-12 共 11 个发布日（两个周末无发布），去重后 521 篇，这里精选 25 篇，精读 4 篇。

## 这两周看什么

- **agent 刷爆了各种榜单，但做真实行业工作还差得远。** [Agents' Last Exam](https://huggingface.co/papers/2606.05405)（ALE）请 250 多位行业专家贡献「要做几天到几周」的真实项目当考题。最强的 Codex + GPT-5.5 总通过率 26%，最难一档不到 10%，多数 agent 在最难档是 0。**最值得读。**
- **微调小插件（adapter）被重新定位成「每个人自己的那一层模型」。** [On the Scaling of PEFT](https://huggingface.co/papers/2606.02437) 提出：底座模型共享，个人偏好、技能、习惯存在小 adapter 里，目标是「一个万亿参数底座 + 百万个个人 adapter」。
- **只用卫星图就能生成可交互的 3D 城市。** [ABot-Earth 0.5](https://huggingface.co/papers/2606.09967) 直接生成 3D 高斯点云（3DGS），每平方公里不到 10 分钟，已覆盖 300 多个城市。
- **开源多模态模型能「无损」看 256K 长度的长视频。** [Kwai Keye-VL-2.0](https://huggingface.co/papers/2606.10651) 第一次把 DeepSeek 稀疏注意力用到多模态模型上，30B 总参数、每次只激活 3B。
- **大家开始研究「蒸馏时参数到底改了哪里」。** [On the Geometry of OPD](https://huggingface.co/papers/2606.07082) 发现在线蒸馏的更新很快被锁进一个很窄的低维子空间。

## 论文总览（精选 25 篇）

| # | 论文 | 主题 | 一句话 | ▲ |
|---|---|---|---|---|
| 1 | [Agents' Last Exam](https://huggingface.co/papers/2606.05405) | Agent 评测 | 250+ 专家共建的真实长流程基准，最难档几乎没人通过 | 294 |
| 2 | [Scaling of PEFT](https://huggingface.co/papers/2606.02437) | PEFT / 基础设施 | 把 adapter 看成强底座上的「持久个人状态」，提出三条扩展方向 | 228 |
| 3 | [ABot-Earth 0.5](https://huggingface.co/papers/2606.09967) | 3D 世界模型 | 卫星图直接生成 3DGS 城市，<10 分钟/km²，300+ 城市 | 209 |
| 4 | [Crafter](https://huggingface.co/papers/2605.30611) | Agent / 科研绘图 | 多 agent 协作生成**可编辑**的科研插图 | 192 |
| 5 | [Kwai Keye-VL-2.0](https://huggingface.co/papers/2606.10651) | 多模态 / 长视频 | 稀疏注意力用到多模态，256K 长视频 | 177 |
| 6 | [Domino](https://huggingface.co/papers/2605.29707) | 推理加速 | 投机解码里并行起草草稿，再轻量修正 | 145 |
| 7 | [AgentDoG 1.5](https://huggingface.co/papers/2605.29801) | Agent 安全 | 1k 样本训出 0.8B–8B 的安全审查模型，接近闭源 | 142 |
| 8 | [Qwen-VLA](https://huggingface.co/papers/2605.30280) | 机器人 | 一个模型同时做操作和导航，跨机器人形态 | 140 |
| 9 | [Cosmos 3](https://huggingface.co/papers/2606.02800) | 全模态世界模型 | 语言/图/视频/音频/动作放进同一个模型 | 115 |
| 10 | [Imaginative Perception Tokens](https://huggingface.co/papers/2606.03988) | 空间推理 | 让视觉语言模型先写出「想象的视角」再回答空间问题 | 115 |
| 11 | [COLLEAGUE.SKILL](https://huggingface.co/papers/2605.31264) | Agent Skill | 把一个人的各种工作痕迹整理成可检查、可纠错的 skill 包 | 111 |
| 12 | [Audio Interaction Model](https://huggingface.co/papers/2606.05121) | 流式音频 | 一直在听、随时决定是否回应的在线语音模型 | 108 |
| 13 | [SWE-Explore](https://huggingface.co/papers/2606.07297) | 编码 Agent 评测 | 单独测「在代码仓库里找到相关代码」的能力 | 108 |
| 14 | [GrepSeek](https://huggingface.co/papers/2605.29307) | 搜索 Agent | agent 直接用 shell 命令翻语料，两阶段训练让 RL 更稳 | 106 |
| 15 | [OCC-RAG](https://huggingface.co/papers/2606.00683) | 小模型 / RAG | 专门做「只按材料回答」的小模型，用 3M 条多跳合成数据 | 89 |
| 16 | [UnEmbedding as Feature Lens](https://huggingface.co/papers/2606.07502) | 文本嵌入 | 用 LLM 输出层矩阵改进句向量，压掉高频词干扰 | 87 |
| 17 | [ResearchClawBench](https://huggingface.co/papers/2606.07591) | 自动科研评测 | 40 个任务让 agent 复现真实论文，最强只得 21.5 分 | 85 |
| 18 | [Code2LoRA](https://huggingface.co/papers/2606.06492) | 代码 / 超网络 | 给每个代码仓库自动生成专属 LoRA，不占提示词 | 83 |
| 19 | [OmniRetrieval](https://huggingface.co/papers/2605.29250) | 检索 | 统一检索多种知识源，按各源原生的查询方式派发 | 77 |
| 20 | [MoE Router via MPI](https://huggingface.co/papers/2606.12397) | MoE | 用幂迭代让路由器和专家的主方向对齐 | 76 |
| 21 | [Role-Agent](https://huggingface.co/papers/2606.10917) | Agent 自举 | 一个 LLM 同时扮演 agent 和环境，一起进化 | 73 |
| 22 | [Arbor / HTR](https://huggingface.co/papers/2606.11926) | 自动科研 | 用「假设树」组织研究，长期协调者 + 短期执行者 | 70 |
| 23 | [Geometry of OPD](https://huggingface.co/papers/2606.07082) | 在线蒸馏 | 在线蒸馏的参数更新会被锁进一个窄子空间 | 67 |
| 24 | [Trust-Region Behavior Blending](https://huggingface.co/papers/2605.31159) | 在线蒸馏 | 蒸馏初期用「最像老师的策略」代替学生去生成 | 66 |
| 25 | [Latent Spatial Memory](https://huggingface.co/papers/2606.09828) | 视频世界模型 | 把 3D 记忆直接存在扩散模型的潜空间里 | 62 |

## 精读 1：agent 的「最后一场考试」（Agents' Last Exam，294▲）

**一句话**：ALE 和 250 多位行业专家一起，把真实的、做完要几天到几周的行业项目变成可自动打分的考题，用来测 agent 能不能产生实际经济价值；结果是最强配置也只通过约四分之一。

**它要解决什么问题**：过去几年 AI 在棋类、奥数、竞赛编程上都超过了人，但「经济产出」这个最终指标几乎没动。作者把这叫 AI 的 *utility problem*（效用问题）：榜单进步得比真实产业变化快得多。原因之一是金融、法律、电气工程、制造这些关键行业，根本没有可验证、被广泛采用的评测，研究方向也就不会往那里走。

**怎么做的**：

1. **按美国联邦职业分类出题**：参照 O\*NET / SOC 2018，把非体力行业分成 13 个行业簇、55 个子领域、1000 多个任务。作者把 16 个已有主流基准映射到这 55 个子领域上，发现即使合起来，仍有 13 个子领域完全没人测过。
2. **题目来自真实项目**：专家提交自己做完的项目，经过五道质控（征集 → 提交 → 一审 → 实现并由工程师试跑 → 委员会终审）。
3. **自动打分，不用 LLM 当裁判**：最常用的是「先过门槛再打分」（gate-and-score）。先检查硬条件，比如「刀路没有碰撞」「文件能被解析」；不过就是 0 分，过了再算连续的质量分。
4. **防泄题**：1490 个实例只公开 150 个（约 10%），其余放在私有池里轮换。

![图 1：ALE 的任务分类，13 个行业簇、55 个子领域](2026-06-12-hf-daily-papers-may29-jun12/ale-fig1.png)
*这张图看什么：考题覆盖的行业范围，远超编程和网页操作这类常见 agent 基准。*

![图 2：ALE 评测流程，任务说明、agent、执行环境三者分开](2026-06-12-hf-daily-papers-may29-jun12/ale-fig2.png)
*这张图看什么：任务、agent 和环境彼此解耦，所以同一道题可以换不同的 agent 框架和底座模型来比。*

作者测的是「通用电脑操作 agent」，把它的能力拆成五层：Brain（推理）/ Eyes（看屏幕）/ Body / Hands / Feet（操作和移动）。传统命令行 agent（如 SWE-agent）缺 Eyes，图形界面 agent 则后三层很浅。

**结果**（原文 Table 1 节选，Pass 为全部检查都通过的比例，%）：

| Agent（底座模型） | 易 | 难 | 总通过率 | 备注 |
|---|---|---|---|---|
| Codex（GPT-5.5） | 42.4 | 8.6 | **26.2** | 最高；跑完全部任务约 $594、82 小时 |
| ALE-Claw（GPT-5.5） | 35.6 | 8.6 | 24.2 | |
| Cursor（GPT-5.5） | 36.4 | 2.9 | 22.5 | |
| Claude Code（Sonnet 4.6） | 31.4 | 0.0 | 17.1 | |
| Gemini 3.1 Pro | 29.7 | 0.0 | 15.8 | token 消耗高达 2053M |
| Kimi K2.6 | 16.9 | 1.4 | 9.4 | |

这些数字说明：同一个 Codex + GPT-5.5 在 Terminal-Bench 上能拿 82%，到 ALE 最容易的一档也不到 50%，最难一档不到 10%。多数主流 agent（包括 Claude Code）在最难档是 0。跑一遍的账单本身也很有参考价值：单任务动辄上百美元、几十小时。

<details><summary>完整 Table 1 节选（原笔记全部 11 行，含中档）</summary>

| Agent (Backbone) | Easy Pass | Med Pass | Hard Pass | Overall Pass | 备注 |
|---|---|---|---|---|---|
| Codex (GPT-5.5) | 42.4 | 20.0 | 8.6 | **26.2** | 单任务最高，总成本 ~$594、耗时 82h |
| ALE-Claw (GPT-5.5) | 35.6 | 21.8 | 8.6 | 24.2 | |
| Cursor (GPT-5.5) | 36.4 | 20.0 | 2.9 | 22.5 | |
| GPT-5.5（固定 OpenClaw） | 39.0 | — | 2.9 | 22.8 | 同 backbone 横评第一 |
| GPT-5.4（固定 OpenClaw） | 34.7 | — | 5.7 | 22.3 | |
| Cursor (Opus 4.7) | 32.2 | — | 5.7 | 21.5 | |
| Droid (GPT-5.5) | 30.5 | — | 8.6 | 20.1 | |
| Claude Code (Sonnet 4.6) | 31.4 | 27.1 | 0.0 | 17.1 | |
| Gemini 3.1 Pro | 29.7 | 23.9 | 0.0 | 15.8 | token 消耗高达 2053M |
| Claude Code (Opus 4.7) | 23.7 | 30.6 | 0.0 | 14.1 | |
| Kimi K2.6 | 16.9 | 18.6 | 1.4 | 9.4 | |

</details>

**要打折扣的地方**：

- 「平均全通过率」口径不一：原笔记记作「跨主流 harness×底座的平均全通过率 2.6%」；arXiv 摘要当前版本写的是「最难档平均全通过率低于 1%」。引用时以论文最新版为准。
- 自动检查能否充分代表「经济价值」，是个开放问题；门槛式打分容易漏掉「能用但不完美」的交付物。
- 一旦各家针对 ALE 的题型做专门优化，这些低分多久会失真，还不知道。私有池轮换只能缓解。

**对我们有什么用**：做 agent 评估时，「门槛 + 质量分」比 LLM 裁判更可复现，值得借鉴；它也提供了一份真实的成本和耗时账单，可用来估算长任务 agent 的部署成本。ALE 设计成「活的基准」，任务池会随新行业加入持续增长，值得跟踪。

## 精读 2：卫星图直接生成 3D 城市（ABot-Earth 0.5，209▲）

**一句话**：ABot-Earth 0.5 只用带地理坐标的卫星图做条件，直接生成 3D 高斯点云（3DGS，一种用大量小椭球表示场景、可快速渲染的 3D 表示）形式的大片城市场景，每平方公里不到 10 分钟。

**它要解决什么问题**：现有户外场景生成器要么靠合成的虚拟素材，要么靠模型自由「想象」，生成的东西缺乏真实的物理和地理准确性，拿来训练机器人或无人机时有很大的「模拟到现实」落差。作者的主张是：**直接用高质量的真实重建数据来训练原生 3D 场景生成**。它也不需要知道卫星图的精确拍摄角度，也不需要多张图重叠。

**怎么做的**：

1. **数据引擎四步**：大规模采集多源影像 → 用 ABot-3DGS 做三维重建 → 按空间切块、多视角渲染出训练用的图块 → 在图块、视角、数据集三级做质量筛选。
2. **补上「从天上看」和「从地面看」的落差**：FromOrbit2Ground 模块用 Z-Monotonic SDF（一种有符号距离场，描述每个点离物体表面多远）从稀疏的俯视图恢复封闭的城市几何，再用扩散模型补出建筑立面纹理。
3. **工程上可用**：内建多级细节（LOD），能在网页地图引擎里实时交互；生成结果还能和精细重建的地标模型放在一起编辑。

![图 3：ABot-Earth 0.5 生成的 3DGS 世界，覆盖 190+ 国家、300+ 城市](2026-06-12-hf-daily-papers-may29-jun12/earth-fig1.png)
*这张图看什么：覆盖范围是全球尺度，不是单个演示场景。*

![图 4：数据管线，多源影像 → ABot-3DGS 重建 → 分块多视角渲染 → 多级质控](2026-06-12-hf-daily-papers-may29-jun12/earth-fig2.png)
*这张图看什么：训练数据本身就是真实场景的三维重建，这是它和「靠想象生成」方法的根本区别。*

**结果**：原文给的是覆盖与速度：< 10 分钟/平方公里，已覆盖 190 多个国家的 300 多个城市。部分公开数据源规模如下：

| 数据集 | 影像数 | 覆盖面积 | 类型 | 视角 |
|---|---|---|---|---|
| DFC 2019 | 1K | 25 km² | 卫星 | 斜视 |
| UrbanScene3D | 128K | 55 km² | 无人机 | 任意 |
| UrbanBIS | 113K | 10.78 km² | 无人机 | 任意 |

**要打折扣的地方**：

- 原笔记只记录了速度和覆盖面，没有记录几何精度的定量对比。
- 下游的无人机导航更看重「测起来准」，而作者强调的是「看起来真」，两者差多少没有数据。

**对我们有什么用**：暂无直接关系。若要做具身或无人机仿真，它可以提供低成本的真实城市沙盒（作者也直接把闭环无人机导航作为目标场景）。

## 精读 3：开源多模态模型「无损」看 256K 长视频（Kwai Keye-VL-2.0，177▲）

**一句话**：快手的 Keye-VL-2.0-30B-A3B 把 DeepSeek 稀疏注意力（DSA）第一次用到多模态模型上，用来处理 256K 长度的长视频；再用「多老师在线蒸馏」把各项专长合回一个模型。

**它要解决什么问题**：两个瓶颈。

- **长视频撑爆显存**：普通的全注意力在长视频上会让 KV cache（模型为每个已读 token 存的中间结果）线性膨胀，只能大幅抽帧，丢掉时间上的连续性。
- **多任务一起训会互相遗忘**：想让模型同时会写代码、用工具、搜网页，又不丢数学和语言推理能力，很难。

**怎么做的**：

1. **模型底子**：MoE（混合专家）结构，总参数 30B、每次只激活 3B。视觉编码器沿用 Keye-VL-1.5-8B，语言部分基于 Qwen3-30B-A3B-Thinking-2507。
2. **稀疏注意力**：把 DSA 适配到 GQA（分组查询注意力）架构上，对视频特征做压缩和稀疏聚合，压住 KV cache 的增长，从而处理 256K 长度的视频上下文。配套做了视频读写、ViT 与语言模型的异构并行、自定义 DSA 算子。
3. **多老师在线蒸馏（MOPD）**：「在线蒸馏」指学生模型在自己生成的回答上向老师学习。这里按任务动态路由到不同的专业老师，老师对学生的每个 token 给反馈，把各项专长蒸馏回同一个 MoE 底座。之后再加 Context-RL 和 Video-RL 稳定长序列决策、减少看图「幻觉」。

![图 5：Keye-VL-2.0-30B-A3B 在时序定位和长视频理解上的对比](2026-06-12-hf-daily-papers-may29-jun12/keye-fig1.png)
*这张图看什么：它和其他模型在多项时序定位与长视频基准上的分数对比，用来支撑「长视频能力明显提升」的说法。*

**结果**：

| 评测 | 原文结论 |
|---|---|
| 细粒度时序定位（ActivityNet、QVHighlights、Charades，TimeLens 框架） | 多项设置超过 Gemini-3-Flash |
| 超长上下文（Video-MME-v2、LongVideoBench） | 作者称出现「非线性能力跃升」 |
| agent 能力（Code / Tool Use / Web Search） | 大幅提升，同时保住 STEM、数学、语言推理基线 |

模型权重已开源。

**要打折扣的地方**：

- 「无损」是作者自述。稀疏化在高动态画面、密集小目标这类视频上会不会掉点，需要第三方独立评测。
- 原笔记没有记录具体分数，表里只是方向性结论。

**对我们有什么用**：和多模态方向直接相关。「MoE + 稀疏注意力 + 在线蒸馏」正在成为开源多模态大模型的常见配方，这份技术报告的工程细节可以作为参考。

## 精读 4：adapter 是「每个人自己的那一层模型」（On the Scaling of PEFT，228▲）

**一句话**：这篇立场论文把 PEFT（参数高效微调，例如 LoRA，只训练少量附加参数）从「更便宜的全量微调」重新定义为「强共享底座之上的持久本地状态」，并提出 Scale Up / Down / Out 三条扩展方向。

**它要解决什么问题**：现在大家把 adapter 当作一次性的、省钱的训练产物。作者认为它应该是一种**长期存储介质**：底座提供共享能力，adapter 存每个实例特有的东西，比如偏好、技能、工具使用习惯、类似记忆的更新。

**怎么做的**：

1. **三条扩展方向**，作者用生物学做类比（见下图）。
2. **配套基础设施 MinT**：管理 adapter 的身份、版本、来源、评估结果和部署位置，把 adapter 当作需要治理的一等资源。

![图 6：PEFT 的三条扩展方向，以生物学作类比（原文 Figure 1）](2026-06-12-hf-daily-papers-may29-jun12/peft-fig1.png)
*这张图看什么：(a) Scale Up 类比「越复杂的生物，调控 DNA 占比越高」，即底座越强，小的本地更新越有用；(b) Scale Down 类比「人与人共享 99% 以上的基因」，即个人差异只需很小的存储；(c) Scale Out 对应大量个体共存。*

| 方向 | 问的问题 | 含义 |
|---|---|---|
| **Scale Up** | 底座越强，小的本地更新是否越有用？ | 共享先验越好，少量更新越能改变行为 |
| **Scale Down** | adapter 能小到什么程度仍可靠？ | 「个人状态」的最小存储成本 |
| **Scale Out** | 大量持久 adapter 如何共存？ | 走向「百万个个人模型」 |

**结果**：这是一篇立场与框架论文，原笔记没有记录定量结果。作者的终极图景是「万亿参数共享底座 + 百万级个人 adapter」。

**要打折扣的地方**：

- 以观点为主。大规模同时服务时，adapter 之间的干扰、路由、版本漂移、评估成本，MinT 给了框架但没有回答。
- 「百万个 adapter」目前是愿景，不是已验证的系统。

**对我们有什么用**：给 agent「长期记忆」提供了另一条路：把记忆写进权重，而不是塞进上下文。同期的 Code2LoRA（给每个代码仓库生成 LoRA，并随代码改动更新）和 LatentSkill（把提示词里的技能固化进权重）是这条思路的具体例子。

## 其余论文

**Agent 评测：拆成子能力来测**

- **SWE-Explore**：单独测「找代码」的能力。给定仓库和 issue，要求在固定行数预算内返回相关代码区域的排序列表；848 个 issue、10 种语言、203 个仓库，标准答案取自成功解决该 issue 的独立轨迹。作者的观点是，SWE-bench 只看「解决/没解决」，掩盖了理解仓库、检索上下文、定位代码、诊断 bug 这些细粒度能力。
- **ResearchClawBench**：测端到端自主科研。10 个领域 40 个任务，每个都对应一篇真实论文；评测时把目标论文藏起来，用专家写的多模态评分细则打分。最强的 Claude Code 平均只有 21.5 分。
- 同期还有 Claw-SWE-Bench、TASTE 等同类基准（原笔记只列了名字）。

**PEFT 与「技能写进权重」**

- **Code2LoRA**：用超网络（生成其他网络参数的网络）为每个仓库生成专属 LoRA，推理时不额外占 token。Static 版把一个代码快照转成 adapter，适合稳定的代码库；Evo 版用 GRU 隐状态随代码 diff 更新，适合在活跃开发的代码库。配套基准 RepoPeftBench。
- **LatentSkill**：把写在提示词里的文本技能，转成存在权重里的「潜在技能」。

**世界模型**

- **Cosmos 3**（NVIDIA）：用一个 mixture-of-transformers 同时理解和生成语言、图像、视频、音频、动作，把视觉语言模型、视频生成器、世界模拟器收进一个框架。后训练版本被 Artificial Analysis 评为最佳开源文生图/图生视频模型，在 RoboArena 上是最佳策略模型。
- **Latent Spatial Memory（Mirage）**：视频世界模型要保持 3D 一致，通常在 RGB 空间存点云记忆，又贵又丢信息。Mirage 直接把 3D 记忆存进扩散模型的潜空间，用深度引导反投影建记忆、在潜空间里变换视角，省去了来回重建像素的损失。

**在线蒸馏（OPD）的机理**

- **On the Geometry of OPD**：从参数空间看在线蒸馏的更新轨迹。它比 SFT 改动的权重更少、更避开主方向，又比 RLVR（用可验证奖励做强化学习）约束更松。最关键的发现是 **subspace locking（子空间锁定）**：累计更新很快进入一条窄的低维通道；把训练限制在早期形成的这个子空间里，OPD 性能保得住，SFT 却会严重受损，说明这个子空间对 OPD 来说已经够用。
- **Trust-Region Behavior Blending（TRB）**：在线蒸馏初期，学生自己生成的回答质量差，老师的指导浪费在烂开头上。TRB 在预热阶段改用「在信赖域内最接近老师的策略」来生成，随后把 KL 预算退火到 0，回到纯学生生成。在两个数学推理蒸馏设定上取得最高平均分。

**其他值得一提**

- **Crafter**：多 agent 协作生成可编辑的科研插图，支持多种图类型和输入。
- **AgentDoG 1.5**：只用 1k 样本训出 0.8B–8B 的 agent 安全对齐模型，效果接近闭源。
- **Role-Agent / Arbor / GrepSeek**：agent 自己当环境、自己维护假设树、直接用 shell 翻语料，都是「agent 自我改进闭环」方向的尝试。
- **UnEmbedding as Feature Lens**：LLM 的输出层矩阵可以当「特征透镜」，作者据此提出 EmbedFilter 来抑制高频词对句向量的干扰。

## 本期观察

**评测在从「能力」转向「经济价值」。** ALE 拉到真实行业工作，SWE-Explore 和 ResearchClawBench 则下钻到子能力。共同的信息是：粗粒度的通过率已经饱和或失真。一个反复出现的硬数字是，最强 agent 在真实长流程任务上的通过率仍然很低。

**模型权重在分层。** PEFT 立场论文、Code2LoRA、LatentSkill 都指向同一个结构：底层是缓慢演化的共享底座，上层是大量小而持久、可版本化的个人或任务 adapter。这也是 agent 长期记忆的另一种实现方式。

**训练研究越来越关心「参数改在了哪里」。** OPD 几何、TRB、MoE 路由器的幂迭代、UnEmbedding 透镜，都不再只是堆训练量，而是追问更新在参数空间里的位置和表征的几何结构。

## 待解答的问题

1. ALE 被针对性优化后，低分会多快失真？「经济价值」能否被门槛式自动检查充分捕获？
2. 百万个 adapter 同时服务时，真正的瓶颈是路由、冲突、版本漂移还是评估成本？
3. 3DGS 生成的城市「看起来真」，几何上「测起来准」吗？差距有多大？
4. 子空间锁定让 OPD 稳定，是否也限制了它能学到的上限？能不能主动设计或扩展这个子空间？
5. 稀疏注意力在什么样的视频内容上开始不再「无损」？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2606.05405](https://huggingface.co/papers/2606.05405) | Agents' Last Exam |
| [2606.02437](https://huggingface.co/papers/2606.02437) | On the Scaling of PEFT |
| [2606.09967](https://huggingface.co/papers/2606.09967) | ABot-Earth 0.5: Generative 3D Earth Model |
| [2605.30611](https://huggingface.co/papers/2605.30611) | Crafter: Multi-Agent Harness for Editable Scientific Figures |
| [2606.10651](https://huggingface.co/papers/2606.10651) | Kwai Keye-VL-2.0 Technical Report |
| [2605.29707](https://huggingface.co/papers/2605.29707) | Domino: Decoupling Causal Modeling in Speculative Decoding |
| [2605.29801](https://huggingface.co/papers/2605.29801) | AgentDoG 1.5: Agent Safety Alignment |
| [2605.30280](https://huggingface.co/papers/2605.30280) | Qwen-VLA: Unified Vision-Language-Action |
| [2606.02800](https://huggingface.co/papers/2606.02800) | Cosmos 3: Omnimodal World Models |
| [2606.03988](https://huggingface.co/papers/2606.03988) | Imaginative Perception Tokens |
| [2605.31264](https://huggingface.co/papers/2605.31264) | COLLEAGUE.SKILL |
| [2606.05121](https://huggingface.co/papers/2606.05121) | Audio Interaction Model |
| [2606.07297](https://huggingface.co/papers/2606.07297) | SWE-Explore |
| [2605.29307](https://huggingface.co/papers/2605.29307) | GrepSeek |
| [2606.00683](https://huggingface.co/papers/2606.00683) | OCC-RAG |
| [2606.07502](https://huggingface.co/papers/2606.07502) | Your UnEmbedding Matrix is Secretly a Feature Lens |
| [2606.07591](https://huggingface.co/papers/2606.07591) | ResearchClawBench |
| [2606.06492](https://huggingface.co/papers/2606.06492) | Code2LoRA |
| [2605.29250](https://huggingface.co/papers/2605.29250) | OmniRetrieval |
| [2606.12397](https://huggingface.co/papers/2606.12397) | Redesign MoE Routers with Manifold Power Iteration |
| [2606.10917](https://huggingface.co/papers/2606.10917) | Role-Agent |
| [2606.11926](https://huggingface.co/papers/2606.11926) | Arbor: Hypothesis-Tree Refinement |
| [2606.07082](https://huggingface.co/papers/2606.07082) | On the Geometry of On-Policy Distillation |
| [2605.31159](https://huggingface.co/papers/2605.31159) | Trust-Region Behavior Blending |
| [2606.09828](https://huggingface.co/papers/2606.09828) | Latent Spatial Memory for Video World Models |

<details><summary>运行记录（抓取与核验）</summary>

- 覆盖：2026-05-29 ~ 2026-06-12，11 个发布日，去重后 521 篇，精选 25 篇，4 篇 deep dive。
- 上一份 digest：[2026-05-28 (May 16-28)](/research-notes/2026-05-28-hf-daily-papers-may16-28.md)，作为去重基准。
- 数据来源：Hugging Face Daily Papers API `GET /api/daily_papers?date=YYYY-MM-DD`；全文与图表取自 `https://huggingface.co/papers/{id}.md` 及 `https://arxiv.org/html/{id}v1/`。
- 原笔记正文中的论文编号（如 Claw-SWE-Bench #37、LatentSkill #32、Latent Spatial Memory #27）与上方总览表的序号不一致（部分论文不在精选 25 篇内）；改写时已去掉这些编号。
- 2026-12 改写时补图：精读 4 的配图取自 arXiv HTML `2606.02437v2/x1.png`。
- 本期没有本地快照，未跑 `hf_digest_verify.py`。

</details>
