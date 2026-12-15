# HF 每日论文 · 4 月 25 日–5 月 7 日：多个 agent 改用「隐向量」对话，机器人领域迎来全开源 VLA

- **Date:** 2026-05-07
- **Tags:** #hf-daily-papers #weekly-digest #multi-agent #world-model #vla #scientific-fm #multimodal

> 本期覆盖 4 月 25 日–5 月 7 日，约 200 篇论文，精选 22 篇按主题介绍，精读 5 篇。

## 今天看什么

- **多 agent 系统不再互相「写字条」，改成直接传隐藏向量。** [RecursiveMAS](https://huggingface.co/papers/2604.25917)（258▲）把每个 agent 当成循环里的一层，只训练一个很小的连接模块。递归 3 轮时准确率平均高 7.2 个百分点，token 少 75.6%，速度快 2.4 倍。**最值得读。**
- **机器人领域第一个模型、代码、数据全开源且全面领先的 VLA。** [MolmoAct2](https://huggingface.co/papers/2605.02881)（Allen AI，201▲）在 7 个仿真和真实基准上超过 π_0.5，还开源了 720 小时双臂遥操数据和一套 6000 美元的采集设备方案。
- **「世界模型」一词终于有了统一坐标系。** [Agentic World Modeling 综述](https://huggingface.co/papers/2604.22748)（224▲）按「能力三层 × 四类规律」整理 400 多篇论文，让 RL、视频生成、web agent、AI for Science 说同一种语言。
- **把微调当成测试驱动开发来做。** [ProDa](https://huggingface.co/papers/2604.24819) 让基准失败能追溯到具体缺的知识点再针对性补数据；32B 开源模型 16 个学科平均超过 GPT-5.4、Gemini-3-flash、DeepSeek-v3.2。
- **不改模型参数，靠自博弈从长文档里总结「技能」。** [Ctx2Skill](https://huggingface.co/papers/2604.27660) 让 GPT-5.1 在 CL-Bench 上从 21.2% 提到 25.8%。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [RecursiveMAS](https://huggingface.co/papers/2604.25917) | 多 agent 在隐空间里递归循环，token 少 75.6%、快 2.4 倍 | 258 |
| 2 | [Agentic World Modeling](https://huggingface.co/papers/2604.22748) | 世界模型综述：三层能力 × 四类规律，400+ 篇 | 224 |
| 3 | [Eywa](https://huggingface.co/papers/2604.27351) | 给非语言的科学基础模型加一个 LLM 推理接口，跨模态协作 | 206 |
| 4 | [MolmoAct2](https://huggingface.co/papers/2605.02881) | 全开源 VLA，330 万空间-具身语料 + 720 小时双臂遥操 | 201 |
| 5 | [Ctx2Skill](https://huggingface.co/papers/2604.27660) | 自博弈从长上下文中无监督总结技能，GPT-5.1 +4.6 个点 | 137 |
| 6 | [OneManCompany](https://huggingface.co/papers/2604.22446) | 把多 agent 组织成「公司」，PRDBench 84.67% | 120 |
| 7 | [World-R1](https://huggingface.co/papers/2604.24764) | 用 3D 基础模型当奖励，让文生视频满足 3D 一致性 | 116 |
| 8 | [GLM-5V-Turbo](https://huggingface.co/papers/2604.26752) | 多模态 agent 基础模型，30+ 任务联合 RL，OSWorld 62.3 | 97 |
| 9 | [Visual Generation in the New Era](https://huggingface.co/papers/2604.28185) | 视觉生成综述：从单步映射到 agent 式世界建模 | 86 |
| 10 | [ProDa](https://huggingface.co/papers/2604.24819) | 测试驱动的微调数据工程，失败可追溯可修补 | 86 |
| 11 | [Co-Evolving Policy Distillation](https://huggingface.co/papers/2604.27083) | 老师和学生同步进化的策略蒸馏 | 61 |
| 12 | [Verifier-Based RL for Image Editing](https://huggingface.co/papers/2604.27505) | 用验证器当奖励，提升精确图像编辑 | 55 |
| 13 | [ReVSI](https://huggingface.co/papers/2604.24300) | 重建 VLM 3D 空间推理评测 | 64 |
| 14 | [Tuna-2](https://huggingface.co/papers/2604.24763) | 像素嵌入直接替代视觉编码器 | 68 |
| 15 | [ClawGym](https://huggingface.co/papers/2604.26904) | 可扩展的 Claw agent 构建框架 | 49 |
| 16 | [TIDE](https://huggingface.co/papers/2604.26951) | Transformer 与扩散 LLM 之间的跨架构蒸馏 | 46 |
| 17 | [RADIO-ViPE](https://huggingface.co/papers/2604.26067) | 动态环境下开放词表语义 SLAM | 73 |
| 18 | [LLMs Explore by Latent Distilling](https://huggingface.co/papers/2604.24927) | 在隐空间做探索蒸馏 | 71 |
| 19 | [Claw-Eval-Live](https://huggingface.co/papers/2604.28139) | 持续更新的实时 agent 基准 | 37 |
| 20 | [Intern-Atlas](https://huggingface.co/papers/2604.28158) | 把研究方法的演进画成图，给 AI 科学家用 | 45 |
| 21 | [ARIS](https://huggingface.co/papers/2605.03042) | 对抗式多 agent 协作做自动科研 | 83 |
| 22 | [OpenSeeker-v2](https://huggingface.co/papers/2605.04036) | 开源搜索 agent 的训练轨迹与方法 | 51 |

---

## 精读 1：RecursiveMAS，把多 agent 协作压进隐空间循环（Recursive Multi-Agent Systems，Stanford / UIUC / NVIDIA / MIT，258▲）

**一句话**：RecursiveMAS 让多个 agent 直接传递最后一层隐藏向量而不是文字，并把整个系统当成一个可递归、可端到端训练的循环；冻结所有 LLM、只训一个两层的连接模块，就在 9 个基准上更准、更省、更快。

**它要解决什么问题**：传统多 agent 系统靠文字沟通，有两个瓶颈。一是每轮都要把想法解码成文字、再让下一个 agent 重新编码，推理慢。二是用文字做监督微调时，梯度在低熵 token 上几乎消失，整个系统很难一起优化。作者借用「递归语言模型」的思路：把每个 agent 当成循环里的一层。

**怎么做的**：

1. **RecursiveLink（轻量两层投影）**。Inner Link `R_in(h) = h + W_2 σ(W_1 h)`：单个 agent 内部，把上一步的最后一层隐藏状态直接喂回下一步输入，省去解码再编码。Outer Link `R_out(h) = W_3 h + W_2 σ(W_1 h)`：跨 agent 时，把一个 agent 的隐藏状态投影到另一个（可能是不同模型的）agent 的输入空间。
2. **内外两层训练**。所有 LLM 参数冻结，只训 RecursiveLink。内层用余弦相似度对齐每个 agent 的「隐式思考」；外层把循环展开 n 轮，最后用交叉熵监督，梯度回传给所有 Outer Link。
3. **理论保证**。复杂度上，文字通信有 `O(m|V|d_h)` 的词表投影项（$|V|$ 是词表大小），换成 `O(m d_h²)`。梯度上（定理 4.1），文字微调在低熵 token 处梯度范数趋近 `O(ε)`，而 RecursiveLink 保证梯度范数至少为 `1 - √(1/d_h · log(1/δ))`。

![图 1：RecursiveMAS 结构](2026-05-07-hf-daily-papers-apr25-may7/recursivemas-fig2.png)
*这张图看什么：Agent A1 的最后一层隐藏状态（橙色）经 Inner Link 喂回自己，也经 Outer Link 变成 A2 的输入条件；A2 再传给下一个，最后一轮才解码成文字输出，其余轮次都在隐空间里循环。*

**结果**（9 个基准 × 4 种协作模式，相对文字通信的多 agent 系统）：

| 递归轮数 | 准确率提升 | 提速 | token 减少 |
|---|---|---|---|
| r=1 | +3.4 个百分点 | 1.2 倍 | 34.6% |
| r=2 | +6.0 个百分点 | 1.9 倍 | 65.5% |
| r=3 | +7.2 个百分点 | 2.4 倍 | 75.6% |

递归越深，准确率越高、token 越省，三者同向变化，这正是「递归深度可以成为新的扩展维度」的证据。

![图 2：RecursiveMAS 扩展规律与协作模式](2026-05-07-hf-daily-papers-apr25-may7/recursivemas-fig1.png)
*这张图看什么：上排热力图里，训练和推理的递归轮数都增加时（往右上走），MATH500 从 75.8 升到 78.4，AIME2025 从 30.7 升到 35.3；下排三种协作模式里，RecursiveMAS（最深色柱）基本都高于单个专家或单个角色。*

**要打折扣的地方**：

- agent 数从 4 个涨到 100 个、递归从 3 轮涨到 30 轮时，隐表示会不会坍缩，训练代价是否随 agent 数平方增长，都没有回答。
- 隐向量通信对人不可读，调试和审计比文字通信难。
- 原笔记只记录了平均提升，没有逐基准的方差。

**对我们有什么用**：和 agent 工程直接相关。这和 Coconut、隐空间思维链等工作呼应：隐空间不只能压缩推理，也能压缩协作。但对需要可解释、可审计的场景（如金融），文字通信仍有不可替代的价值。

---

## 精读 2：MolmoAct2，第一个「完全开源 + 能实际部署」的 VLA（MolmoAct2: Action Reasoning Models for Real-world Deployment，Allen AI / UW，201▲）

**一句话**：MolmoAct2 从具身理解模型、三套开源数据、开源动作分词器、新架构和自适应推理五个方面一起改，做出一个模型、代码、数据全开源，在 7 个基准上全面超过 π_0.5 的视觉-语言-动作模型。

**它要解决什么问题**：VLA（Vision-Language-Action，看图听指令直接输出机器人动作的模型）现在有四个短板：最强的 π_0.5、Gemini Robotics 模型、数据、配方全闭源；显式推理（思维链、预测目标图像）太慢，闭环控制用不上；开源 VLA 绑定昂贵硬件；微调后成功率仍达不到可靠部署的门槛。

**怎么做的**：

1. **具身理解底座 Molmo2-ER**：从 Molmo2（Qwen3-4B）出发，先专门训、再复习通用能力（specialize-then-rehearse）。用 330 万条空间-具身语料覆盖 6 类能力（具身图像问答、视频、指点、检测、多图、抽象）。
2. **三套开源数据**：MolmoAct2-BimanualYAM（720 小时双臂遥操、3.45 万条演示、28 种真实任务，配 6000 美元标准化采集套件，是最大的开源双臂数据集）；MolmoAct2-DROID（74,604 段、1775 万帧）；MolmoAct2-SO100/101（1222 个社区数据集，经 4 阶段过滤）。
3. **OpenFAST 动作分词器**：开源重实现 FAST，用 5 种机器人本体、上百万条轨迹训练，把 1 秒内 32 维连续动作压成离散序列，训练数据也公开。
4. **新架构**：离散 token 的 VLM 后端负责理解，一个 flow-matching（流匹配，一种生成连续值的方法）动作专家负责输出连续控制，两者通过每一层的 KV cache 连接。既保留 VLM 的语义能力，又能输出高频连续动作。
5. **MolmoAct2-Think 自适应推理**：只对画面里发生变化的区域重新预测深度 token，利用相邻时刻的冗余降低延迟，同时保留几何定位的好处。

![图 3：MolmoAct2 总览](2026-05-07-hf-daily-papers-apr25-may7/molmoact2-fig1.png)
*这张图看什么：左边三套开源机器人数据训练出中间的 MolmoAct2（预训练模型通过 KV 连接接动作专家；Think 版多了自适应深度 token），右上是开箱即用的三种机器人，右下是适配到家庭、实验室、咖啡店等真实场景。*

![图 4：MolmoAct2 数据混合](2026-05-07-hf-daily-papers-apr25-may7/molmoact2-fig2.png)
*这张图看什么：训练数据的四个来源——学术机器人数据集（Bridge-V2、DROID 等）、两套自采的双臂 / SO100 数据、带问答的网络视频，以及视频指点、空间指点、多视角空间推理这类具身推理数据。*

**结果**：

| 项目 | 结果 |
|---|---|
| 具身理解（13 项基准） | 9 项超过 GPT-5 和 Gemini Robotics ER-1.5；平均 63.8%，比 Molmo2 高 17 个点 |
| 7 个仿真 + 真实基准 | 全面超过 π_0.5 |
| 零样本部署 | 双臂 YAM、SO-100/101、DROID Franka 直接可用 |
| 8 个真实 YAM 任务 | 叠衣服、解电缆、收拾桌子、扫码、装药等，明显领先 |

意义在于：学术界第一次拿到一个能和商用 π_0.5、Helix 正面比较的全开源基础。

**要打折扣的地方**：

- 「全面超过」的具体分差原笔记没有记录。
- 原文另有「14 个基准全面 SOTA」的说法，与「7 个基准」口径不同，以论文为准。
- 全开源之后，下一波 VLA 的差异化在哪里（更长时程、更精细操作、仿真到真实）还不清楚。

**对我们有什么用**：属于多模态 / 具身方向，与我们的主线暂无直接关系；「每层 KV cache 连接离散理解和连续输出」的做法对其他需要连续输出的多模态任务有参考价值。

---

## 另外三篇值得细看的

### Agentic World Modeling 综述：用「能力 × 规律」统一碎片化的领域（HKUST / NUS / Oxford 等 30+ 位学者，224▲）

**一句话**：「世界模型」在 RL、视觉、机器人、语言 agent、AI for Science 五个社区含义完全不同，这篇综述用「三层能力 × 四类规律」的二维坐标，把 400 多篇论文放进同一个框架。

**三层能力**：

- **L1 预测器**：一步局部转移，比如预测下一帧、下一个 token。
- **L2 模拟器**：根据动作做多步推演，而且必须遵守领域规律，比如机器人物理仿真、网页状态机。
- **L3 演化器**：预测失败时能自己修正模型，也就是真正闭环的科研发现。目前只有 Co-Scientist、AI Scientist 等极少数系统到这一层。

**四类规律**：物理规律（感知、操作、导航，可用解析式或仿真器验证）、数字规律（程序语义、网页 / GUI 状态机）、社会规律（信念、目标、规范、对话）、科学规律（潜在机制、实验观测，只能靠实验验证）。

![图 5：世界模型的 L1/L2/L3 分层](2026-05-07-hf-daily-papers-apr25-may7/world-modeling-fig1.png)
*这张图看什么：从一步预测到多步模拟再到自我修正，三层能力逐级递进。*

![图 6：四类规律](2026-05-07-hf-daily-papers-apr25-may7/world-modeling-fig3.png)
*这张图看什么：物理、数字、社会、科学四类规律各自的约束和验证方式。*

**关键观点**：L1/L2/L3 不是模型类别，而是 agent 某一刻调用的能力，同一系统在不同任务可调用不同层。物理规律和科学规律的区别在于约束怎么获得：前者能解析或仿真验证，后者只能做实验。

**要打折扣的地方**：这是立场 + 综述，没有新实验；L3 系统如何避免「灾难性自我修正」、什么时候该信任模型自己改动力学，作者也没有答案。

### Ctx2Skill：不改参数，用自博弈从上下文里总结技能（THU / DeepLang / UIUC / FDU / CUHK，137▲）

**一句话**：Ctx2Skill 让几个冻结的 LLM 分别扮演出题人、解题人、裁判、诊断员、技能编写员，通过失败驱动的自博弈，从长文档中无监督总结出「技能文档」，GPT-5.1 在 CL-Bench 上从 21.2% 提到 25.8%。

**它要解决什么问题**：上下文学习（context learning）指让模型从没见过的长文档里学会并解题。难点有两个：长技术文档没法人工标注技能；也没有外部反馈来判断总结的技能抓没抓到要点。

**怎么做的**：

| 角色 | 职责 |
|---|---|
| Challenger | 根据文档出探测题和评分细则 |
| Reasoner | 在当前技能集指导下解题 |
| Judge | 逐条判定评分细则是否通过 |
| Reasoner Proposer | 分析失败，诊断「缺了什么文档知识」 |
| Reasoner Generator | 把诊断写成新的技能文档 |
| Challenger Proposer / Generator | 镜像角色，让出题人持续加压 |

一个风险是「对抗坍缩」：出题越来越偏，解题技能越来越专，泛化变差。对策是 Cross-Time Replay：过程中累积难题集和简单题集，最后从所有迭代的候选技能集 `{S^R_1, ..., S^R_N}` 里选 `argmax (ρ_h · ρ_e)`，用乘积保证不会牺牲简单题去换难题。

![图 7：Ctx2Skill 流程](2026-05-07-hf-daily-papers-apr25-may7/ctx2skill-fig2.png)
*这张图看什么：出题方和解题方两条线交替进化，失败案例被诊断后写成新的技能文档。*

**结果**：

| 模型 | 无技能 | + Ctx2Skill |
|---|---|---|
| GPT-4.1 | 11.1% | 16.5% |
| GPT-5.1 | 21.2% | 25.8% |
| GPT-5.2 | 18.2% | 21.4% |

提升 3–5 个点，但绝对分数仍低（最高 25.8%），说明上下文学习依然很难。它的意义在于把「agent 自我进化」从数学、代码这类可验证任务推到了没有外部反馈的场景。

**要打折扣的地方**：总结出的技能能否跨文档迁移、还是每份文档都要重跑；技能文档会不会越来越像，都没有回答。

### ProDa：把微调当测试驱动开发（浙大 / UCAS / 上海 AI Lab，86▲）

**一句话**：ProDa 把「数据 → 训练 → 评测 → 失败」类比成「代码 → 编译 → 单元测试 → 调试」，用三层知识结构让每个评测失败都能追溯到具体缺的知识点，再针对性补数据。

**它要解决什么问题**：现在的领域微调还是预训练时代的「开环」做法——效果不好就多堆数据，不知道到底缺什么。

| 软件工程 | Programming with Data |
|---|---|
| 需求规约 | 原始语料 |
| 源代码 | 合成训练数据 |
| 编译 | 模型训练 |
| 单元测试 | 基准评测 |
| 测试失败 → 追溯 → 打补丁 | 评测失败 → 追溯到 L1/L2/L3 节点 → 补数据 |

**怎么做的**：

1. **三层知识结构**，作为训练和评测共享的「规格说明」：L1 概念（术语、定理、公式）；L2 关系（主语-关系-宾语三元组，如因果、特化、前置）；L3 推理链（跨多个概念的多步推理）。
2. **CORE 原则**：Contextualized（保留文档级语境）、Organized（分层而非平铺问答）、Rigorous（训练与评测样本不重叠，加对抗干扰项）、Evolving（失败驱动迭代）。
3. **三个组件**：Builder 自顶向下抽取 L3 → L2 → L1 并用 L1/L2 合成训练数据；Tester 用 L3 构造评测；Debugger 把失败分成「缺概念」还是「推理不足」，针对性补。

![图 8：ProDa 与软件工程的类比](2026-05-07-hf-daily-papers-apr25-may7/proda-fig2.png)
*这张图看什么：左边传统开环微调，右边 ProDa 的闭环——评测失败沿知识结构追溯回去，再修补数据。*

**结果**：在 16 个学科、Llama 和 Qwen 两个模型族、3B–32B 多个规模上，每一轮调试都带来一致提升，没有例外。调试 1 轮后，32B 开源模型 16 学科平均超过 GPT-5.4、Gemini-3-flash、DeepSeek-v3.2，MMLU / CEVAL 通用能力不退化。开源 ProDaLib：22.7 万个概念、1.6 万条评测、16 万条训练样本。

**要打折扣的地方**：评测由同一套知识结构生成，「超过 GPT-5.4」是在它自己的评测上；教科书这类结构化语料效果好，小说、社交媒体这类非结构化语料怎么抽取三层知识，还不清楚。

**对我们有什么用**：对金融等垂直领域微调很有参考价值：先把领域知识结构化，再让评测失败能指回具体知识点。

---

## 其余论文

**多 agent 与 agent 组织**

- **OneManCompany**（华为诺亚方舟 / UCL）：把多 agent 系统抽象成一家「AI 公司」。Talent 是可移植的 agent 身份（角色、提示词、技能、工具）；Container 是不同后端（LangGraph、Claude Code、脚本）的运行时；E²R（Explore-Execute-Review）树搜索做项目分解，形式化保证会终止、不死锁；Talent Market 是社区驱动的 agent 招聘市场。PRDBench 上单次零样本 84.67%，比当前最好方法高 15.48 个点。作者的说法：技能回答「agent 能干什么」，多 agent 系统回答「agent 怎么交互」，AI 组织回答「怎么自主组建、管理、进化 agent 团队」。

![图 9：OneManCompany 系统架构](2026-05-07-hf-daily-papers-apr25-may7/omc-fig1.png)
*这张图看什么：CEO 接需求，Talent Market 招人，E²R 树把项目层层分解。*

- **ARIS**（83▲）：让多个 agent 互相质疑对方的论点和方法来做自动科研，在 AutoResearchBench 上提升了科学发现质量。
- **ClawGym**、**Claw-Eval-Live**、**OpenSeeker-v2**：分别是 Claw agent 构建框架、持续更新的实时 agent 基准、开源搜索 agent 训练方法。

RecursiveMAS 和 OneManCompany 代表两种扩展多 agent 的思路：

| 维度 | RecursiveMAS | OneManCompany |
|---|---|---|
| 抽象层级 | 隐空间计算流 | 人类组织流程（招聘、评审） |
| 通信媒介 | 隐藏状态 | 结构化协议 + DAG |
| 优化方式 | 反向传播训练 RecursiveLink | 流程演化 + Talent 市场 |
| 目标场景 | 数学、科学、代码 | 软件项目级需求文档 |

**世界模型与视觉生成**

- **World-R1**（浙大 / 微软研究院）：视频基础模型缺 3D 一致性。它不改架构、不用 3D 数据集，而是用预训练 3D 基础模型 + VLM 当裁判构造奖励，用 Flow-GRPO 优化文生视频模型，PSNR 提升 10.23 dB / 7.91 dB，原有画质不降。启发是：数据稀缺时，「拿已有强模型当裁判做 RL」是给基础模型注入能力的高性价比路径。

![图 10：World-R1 概览](2026-05-07-hf-daily-papers-apr25-may7/world-r1-fig2.png)
*这张图看什么：生成的视频交给 3D 基础模型和 VLM 打分，分数作为强化学习奖励回传给视频模型。*

- **RADIO-ViPE**：动态环境下在线、紧耦合多模态融合的开放词表语义 SLAM。
- **Visual Generation in the New Era**：视觉生成综述，从单步映射走向 agent 式世界建模，可与上面的世界模型综述对照读。
- **Tuna-2**：直接用像素嵌入替代视觉编码器，把图像作为 token 序列输入 LLM，简化多模态架构。
- **GLM-5V-Turbo**（Z.ai / 清华）：多模态 agent 基础模型，CogViT 视觉编码器 + MMTP，30 多个任务联合多模态 RL，OSWorld 62.3。

**科学基础模型**

- **Eywa**（UIUC）：物理、生物、化学等领域的专用基础模型大多不懂语言。Eywa 用 LLM 给它们加一个语言推理接口，让多个异构科学模型能协作。
- **Intern-Atlas**：把研究方法的演进画成一张图，作为 AI 科学家的基础设施。

**训练与蒸馏**：Co-Evolving Policy Distillation（老师和学生同步进化）、TIDE（Transformer 与扩散 LLM 之间跨架构蒸馏）、LLMs Explore by Latent Distilling（隐空间探索蒸馏）、Verifier-Based RL for Image Editing（用验证器当奖励做精确编辑）、ReVSI（重建 VLM 3D 空间推理评测）。

## 本期观察

**「冻结底座、外挂进化层」正在成为后训练的主流。** Ctx2Skill 靠失败驱动发现技能，OneManCompany 靠组织层招聘 agent，两者都不更新模型参数；RecursiveMAS 只训一个很小的连接模块。三条路线都把能力放在底座模型之外。

**自博弈和「找个裁判」扩展到了不可验证的任务。** Ctx2Skill 用于上下文学习，ARIS 用于科研，World-R1 用 3D 模型当裁判检查视频一致性。共同套路是：找一个比底座模型弱、但有可靠判断依据的验证器，再做 RL。上限也很明显：当被训练的模型超过裁判时，谁来当裁判？

**机器人进入全开源阶段。** MolmoAct2 把模型、代码、数据、分词器和标准化采集套件一起放出来，这是学术界第一次能和商用 π_0.5、Helix 直接对比的基础。

**值得继续跟的问题**：长期看，是「组织化的 agent 公司」路线胜出，还是「隐空间协作」路线胜出，或者各占应用层和模型层？世界模型综述里的 L3 演化器怎样才能稳定？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2604.25917](https://huggingface.co/papers/2604.25917) | Recursive Multi-Agent Systems |
| [2604.22748](https://huggingface.co/papers/2604.22748) | Agentic World Modeling: Foundations, Capabilities, Laws, and Beyond |
| [2605.02881](https://huggingface.co/papers/2605.02881) | MolmoAct2: Action Reasoning Models for Real-world Deployment |
| [2604.27351](https://huggingface.co/papers/2604.27351) | Heterogeneous Scientific Foundation Model Collaboration |
| [2604.27660](https://huggingface.co/papers/2604.27660) | From Context to Skills: Can Language Models Learn from Context Skillfully? |
| [2604.24819](https://huggingface.co/papers/2604.24819) | Programming with Data: Test-Driven Data Engineering for Self-Improving LLMs from Raw Corpora |
| [2604.22446](https://huggingface.co/papers/2604.22446) | From Skills to Talent: Organising Heterogeneous Agents as a Real-World Company |
| [2604.24764](https://huggingface.co/papers/2604.24764) | World-R1: Reinforcing 3D Constraints for Text-to-Video Generation |
| [2604.26752](https://huggingface.co/papers/2604.26752) | GLM-5V-Turbo: Toward a Native Foundation Model for Multimodal Agents |
| [2604.28185](https://huggingface.co/papers/2604.28185) | Visual Generation in the New Era: An Evolution from Atomic Mapping to Agentic World Modeling |

机构（据原文）：RecursiveMAS — Stanford/UIUC/NVIDIA/MIT；Agentic World Modeling — HKUST + NUS + Oxford 等 30+ 机构；MolmoAct2 — Allen AI + UW；Eywa — UIUC；Ctx2Skill — THU + DeepLang AI + UIUC；ProDa — 浙大 + 上海 AI Lab；OneManCompany — HUAWEI Noah's Ark + UCL；World-R1 — 浙大 + Microsoft Research；GLM-5V-Turbo — Z.ai + 清华。

<details><summary>运行记录（抓取与核验）</summary>

#### 覆盖范围

- 2026-04-25 ~ 2026-05-07 共 13 天；HF API 在 4-25/4-26 和 5-2/5-3 周末未返回数据，实际有效日期 9 天，合计约 200 篇入选 Daily Papers，精选 22 篇，原计划深度解读 6 篇（RecursiveMAS、Agentic World Modeling、MolmoAct2、Eywa、Ctx2Skill、ProDa）；原文实际未写 Eywa 的深度解读章节，改写时仍放在「其余论文」。

#### 与上期衔接与去重

- 与上期 `2026-04-24-hf-daily-papers-apr14-24.md` 衔接，已剔除重复论文。
- 04/27 大量世界模型 / agent 论文涌现（之前几天数据空缺，4-25/26 周末 API 无返回）。
- MolmoAct2 (5/5)、GLM-5V-Turbo (4/30) 是本期最值得关注的两个模型发布。

#### 工具

- HF Daily API: `https://huggingface.co/api/daily_papers?date=YYYY-MM-DD`
- 早期格式，无 `~/fetch-cache` 快照，未跑 `hf_digest_verify.py`。
- 改写时：参考文献英文标题取自 `references/references.bib`；总览表 ▲ 取自原表 Upvotes 列；原文评语「机器人领域的 DeepSeek 时刻」「下一个 6 个月会涌现大量衍生工作」等预测性措辞略去。目录内 eywa-fig1/2、world-r1-fig1、proda-fig1 等图原文未引用，改写仍未引用。

</details>
