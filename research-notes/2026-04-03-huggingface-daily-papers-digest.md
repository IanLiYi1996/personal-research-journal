# HF 每日论文 · 4 月 3 日：Agent 从「能跑」走向「能训、能记、能自己变好」

- **Date:** 2026-04-03
- **Tags:** #daily-papers #huggingface #agent #document-parsing #speech-synthesis #multimodal #RAG #LLM-serving

> 本份整理 2026-04-03 Hugging Face Daily Papers 上榜的 15 篇论文。其中不少是 2023–2025 年的老论文重新上榜（vLLM、TimesFM、LightRAG 等），说明社区在持续回看能直接落地的工作。

## 今天看什么

- **部署后的 Agent 能不能边用边变强？** [MetaClaw](https://huggingface.co/papers/2603.17187) 用「失败后立刻总结技能 + 用户空闲时偷偷微调」两条腿，把一个模拟办公基准的准确率从 21.4% 拉到 40.6%，几乎追平 GPT-5.2（41.1%）。**最值得读。**
- **Agent 的长期记忆怎么做才便宜？** [Mem0](https://huggingface.co/papers/2504.19413) 只存「提炼过的事实」而不是整段对话，准确率比把全部历史塞进上下文低一点（66.9 vs 72.9），但延迟降 91%、token 省九成以上。
- **文档解析进入「2B 以下小模型」时代。** [MinerU2.5](https://huggingface.co/papers/2509.22186)（1.2B）和 [PaddleOCR-VL](https://huggingface.co/papers/2510.14528)（0.9B）都在 OmniDocBench 上拿到最好成绩，速度是 3B 级对手的数倍。
- **把任意 Agent 接进强化学习训练。** [Agent Lightning](https://huggingface.co/papers/2508.03680) 让用 LangChain、AutoGen 等写好的 Agent 几乎不改代码就能做 RL 训练。
- **金融方向**：[TradingAgents](https://huggingface.co/papers/2412.20138) 用 7 类角色模拟交易公司，回测 AAPL 三个月收益 26.6%，但样本只有 3 支股票、3 个月，要打折扣。

## 论文总览

▲ 是 HF 页面上的点赞数。

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [MinerU2.5](https://huggingface.co/papers/2509.22186) | 上海 AI Lab：先低分辨率看版面、再高分辨率逐块识别的 1.2B 文档解析模型 | 155 |
| 2 | [VibeVoice](https://huggingface.co/papers/2508.19205) | 微软：一次合成最长 90 分钟、最多 4 人的对话语音 | 149 |
| 3 | [Agent Lightning](https://huggingface.co/papers/2508.03680) | 微软：把 Agent 执行与 RL 训练拆开，任意框架的 Agent 都能接入训练 | 140 |
| 4 | [MetaClaw](https://huggingface.co/papers/2603.17187) | UNC 等：部署中的 Agent 靠技能库 + 空闲时微调持续变强 | 136 |
| 5 | [PaddleOCR-VL](https://huggingface.co/papers/2510.14528) | 百度：0.9B 模型支持 109 种语言的文档解析 | 123 |
| 6 | [daVinci-MagiHuman](https://huggingface.co/papers/2603.21986) | 上海交大 / Sand.ai：一个 15B Transformer 同时生成视频和配音 | 120 |
| 7 | [AgentScope 1.0](https://huggingface.co/papers/2508.16279) | 阿里：面向开发者、可直接上生产的 Agent 框架 | 61 |
| 8 | [Mem0](https://huggingface.co/papers/2504.19413) | Mem0.ai：只存提炼事实的 Agent 长期记忆 | 50 |
| 9 | [vLLM/PagedAttention](https://huggingface.co/papers/2309.06180) | UC Berkeley：像操作系统分页一样管理 KV cache | 50 |
| 10 | [AgentScope 大规模仿真](https://huggingface.co/papers/2407.17789) | 阿里 / 人大：4 台机器跑 100 万个 Agent 的社会仿真 | 41 |
| 11 | [LightRAG](https://huggingface.co/papers/2410.05779) | 北邮 / 港大：把知识图谱揉进 RAG 的索引与检索 | 37 |
| 12 | [TradingAgents](https://huggingface.co/papers/2412.20138) | Tauric Research：多角色辩论的金融交易 Agent | 35 |
| 13 | [AI Scientist-v2](https://huggingface.co/papers/2504.08066) | Sakana AI：全自动写论文，一篇被 ICLR Workshop 接收 | 21 |
| 14 | [TimesFM](https://huggingface.co/papers/2310.10688) | Google：200M 参数的时间序列「基础模型」，零样本预测 | 18 |
| 15 | [LeWorldModel](https://huggingface.co/papers/2603.19312) | 只用两个损失项、15M 参数就能稳定训练的 JEPA 世界模型 | 18 |

---

## 精读 1：部署后自己变强的 Agent（MetaClaw，UNC-Chapel Hill / CMU / UC Santa Cruz / UC Berkeley，136▲）

**一句话**：MetaClaw 让已经上线的 LLM Agent 一边干活一边进化：失败后马上从轨迹里总结「技能」写进提示词，用户空闲时再用 RL 微调模型权重。结果是在模拟办公基准上准确率从 21.4% 提到 40.6%。

**它要解决什么问题**：现在的 Agent 基本是「训一次、上线后不再变」。用户用得越久，Agent 犯过的错不会被记住，同样的坑会反复踩。重新训练又要停机。作者的观察是：适应可以分快慢两种——快的不改参数、立刻生效；慢的改参数、但只在不打扰用户的时候做。

**怎么做的**：

1. **把 Agent 看成「模型参数 + 技能库」两部分**：记作 M = (θ, S)。推理时按向量相似度从技能库 S 里挑相关技能，塞进系统提示。
2. **快通道：技能驱动的快速适应（秒级）**。一个负责「进化」的 LLM 读失败轨迹，写出可复用的行为指令加入技能库。纯提示词层面操作，不停机。
3. **慢通道：机会主义的策略优化（小时级）**。调度器 OMLS 检测用户在睡觉、键盘不活动或在开会，这时才触发云端 LoRA 微调。训练用 GRPO（一种按组比较回答好坏的 RL 算法）加过程奖励模型（PRM，给中间步骤打分）。
4. **防止「旧奖励污染」**：技能库按代做版本控制，严格区分用来改技能的数据和用来训练的数据，避免拿技能更新前的奖励去训更新后的模型。

![图 1：MetaClaw 总览。左边是技能驱动的快速适应，右边是空闲时触发的策略优化](2026-04-03-huggingface-daily-papers-digest/metaclaw-fig1-overview.png)
*这张图看什么：左环不动参数，失败一次就立刻往技能库里加一条；右环攒够数据后，等检测到睡眠、不活动或日历会议这类空闲信号，才去云端用 LoRA 改权重 θ。两个环的时间尺度差了几个数量级。*

**结果**（MetaClaw-Bench：934 道题，模拟 44 个工作日）：

| 配置 | 结果 |
|---|---|
| 基线准确率 | 21.4% |
| 只加技能库 | 28.3%（相对提升 32.2%） |
| 技能库 + 空闲时微调（完整版） | 40.6% |
| GPT-5.2 基线 | 41.1% |
| 端到端任务完成率 | 2.0% → 16.5%（8.25 倍） |

这说明两件事：光靠总结技能就有明显收益，但真正追平强模型要靠后面的权重更新；而且**越弱的模型收益越大**，框架能补上相当一部分能力差距。

**要打折扣的地方**：

- MetaClaw-Bench 是作者自己做的模拟基准，不是真实用户数据。
- 空闲窗口检测依赖用户配置日历、作息等信息。
- 策略优化天然滞后，技能刚加进来时模型还没跟上。

**对我们有什么用**：和 Agent 工程直接相关。「失败轨迹 → 技能条目 → 注入提示」这一半不需要训练，任何在用的 Agent 都可以先试。

---

## 精读 2：便宜的 Agent 长期记忆（Mem0，Mem0.ai，50▲）

**一句话**：Mem0 不把整段历史对话塞进上下文，而是让 LLM 从每轮对话里提炼「值得记的事实」，再决定新增、更新还是删除。在 LOCOMO 长对话基准上，它的准确率略低于全上下文，但延迟降 91%、token 省九成以上。

**它要解决什么问题**：LLM 的上下文窗口是固定的，跨会话聊得越久，越不可能把全部历史都带上。直接用 RAG 检索原始对话又太零散。Mem0 想做一个「像人一样只记重点」的记忆层。

**怎么做的**：

1. **提取阶段**：每来一对消息，LLM 结合历史上下文，提炼出几条候选记忆。
2. **更新阶段**：对每条候选，先检索语义相近的旧记忆，再让 LLM 通过工具调用在 ADD（新增）/ UPDATE（修改）/ DELETE（删除）/ NOOP（不动）四个操作里选一个。
3. **图记忆版 Mem0^g**：把记忆存成有向带标签的图 G=(V,E,L)，节点是实体、边是关系。检索时同时用「从实体出发找邻居」和「按语义匹配三元组」两种方式。
4. 实现用 GPT-4o-mini + Neo4j（图数据库）+ 向量数据库。

![图 2：Mem0 的架构，分提取和更新两个阶段](2026-04-03-huggingface-daily-papers-digest/mem0-fig2-pipeline.png)
*这张图看什么：左边从新消息和历史中提取候选记忆，右边拿候选和库里相似的旧记忆比较，通过工具调用决定增删改；数据库在中间，既给两个阶段提供上下文，也保存更新后的记忆。*

**结果**（LOCOMO 基准，J 分数越高越好）：

| 方法 | J 分数 | 备注 |
|---|---|---|
| 全上下文 | 72.90 | p95 延迟 17.1 秒 |
| Mem0^g（图记忆） | 68.44 | |
| Mem0 | 66.88 | p95 延迟 1.44 秒 |
| Zep | 65.99 | 记忆占用超过 600K token/对话 |
| RAG | 约 61 | |
| OpenAI 记忆 | 52.90 | |

全上下文仍然最准，但 Mem0 用约 7K token/对话的记忆，换来了 91% 的延迟下降和 90% 以上的 token 节省。对线上产品来说，这通常是值得的交换。

**要打折扣的地方**：

- 纯看准确率，全上下文方法仍然更高。
- 图记忆引入了额外延迟，而且在多跳推理上没带来预期的增益。

**对我们有什么用**：做长会话 Agent 时，可以把「全上下文」当准确率上限、把 Mem0 式提炼记忆当成本下限来对比。图记忆值不值得上，要看任务是否真需要实体关系。

---

## 其余论文

### Agent 框架与训练

- **[Agent Lightning](https://huggingface.co/papers/2508.03680)**（微软，arXiv 2508.03680，140▲）：把 Agent 的执行和 RL 训练拆开。每次 LLM 完整输出算一个「动作」而不是一个 token；LightningRL 先把整局回报分到各个动作，再用 GRPO/PPO/REINFORCE++ 分到 token。服务端暴露 OpenAI 风格 API，客户端用 OpenTelemetry 无侵入采集数据；AIR 机制把系统监控信号转成中间奖励，缓解奖励太稀疏的问题。在 Text-to-SQL（Spider）、RAG（MuSiQue）、数学问答（Calc-X）上都持续变好。打折扣：信用分配只用了均分；实验只用了 Llama-3.2-3B 这类小模型；多个 LLM 联合优化还没验证。
- **[AgentScope 1.0](https://huggingface.co/papers/2508.16279)**（阿里，arXiv 2508.16279，61▲）：以 ReAct（边推理边调工具）为核心的开发框架。统一了 OpenAI/Anthropic/Gemini/DashScope/Ollama 的模型接口；短期记忆加基于 Mem0 的长期记忆；工具分组管理，缓解工具太多导致选不准的问题，并支持 MCP。内置深度研究、浏览器操作、分层任务规划三类 Agent，部署层支持 FastAPI、Google A2A 协议（跨系统的 Agent 互通）和安全沙箱。
- **[AgentScope 大规模仿真](https://huggingface.co/papers/2407.17789)**（阿里 / 人大，arXiv 2407.17789，41▲）：用 Actor 模型让互不依赖的 Agent 并行，`to_dist` 一个函数把单机流程改成分布式。100 万个 Agent 在 4 台设备上 12 分钟跑完（串行约需 12 天），加机器时间按比例下降。在「猜平均数的 2/3」博弈里，带思维链的 Agent 更接近纳什均衡，设定的教育程度越高猜的数越低，作者以此说明行为有一定真实性。

### 文档解析与 OCR

两篇都用不到 2B 的小模型拿到最好成绩，走的是「小而精」的工程路线。

- **[MinerU2.5](https://huggingface.co/papers/2509.22186)**（上海 AI Lab / 北大 / 上海交大，arXiv 2509.22186，155▲，当日最高）：高分辨率文档直接端到端处理，计算量随像素数平方增长。MinerU2.5 先在 1036×1036 的缩略图上做版面分析，再回到原图裁出每块区域细识别。模型是 0.5B 的 Qwen2 解码器 + 675M 的 NaViT 视觉编码器，共 1.2B。训练分三段：模态对齐 1.2M 样本 → 文档预训练 6.9M → 精调 630K（自动挖困难样本）。另提了 PageIoU 版面评测指标、公式拆分重组框架 ADR、表格结构语言 OTSL（序列长度约减半）。OmniDocBench 总分 90.67，高于 MonkeyOCR-pro-3B 的 88.85；A100 上每秒 2.12 页，比 MonkeyOCR-Pro-3B 快 4 倍、比 dots.ocr 快 7 倍；文本编辑距离 0.047、公式 CDM 88.46、表格 TEDS 88.22 均为最好。局限：裁剪分辨率有上限（2048×28×28），极端嵌套公式仍难，主要训练中英文。
- **[PaddleOCR-VL](https://huggingface.co/papers/2510.14528)**（百度，arXiv 2510.14528，123▲）：传统两段式流水线，先用 PP-DocLayoutV2（基于 RT-DETR 检测器）分析版面，再用 0.9B 的视觉语言模型（NaViT 编码器 + ERNIE-4.5-0.3B + 3D-RoPE 位置编码）识别文本、表格、公式、图表。预训练 2900 万图文对、微调 270 万样本。OmniDocBench v1.5 综合 92.86，olmOCR-Bench 通过率 80.0%，都是最高；支持 109 种语言；A100 上用 FastDeploy 每秒 1.6184 页，吞吐比 MinerU2.5 高 53.1%。局限：两段式系统更复杂，图表评估只在内部基准上做。
- **两者怎么选**：MinerU2.5 是单模型先粗后细，架构更简洁；PaddleOCR-VL 是版面分析和识别分开，吞吐和语言覆盖更好。两者在 OmniDocBench 的不同版本上各有领先，不能直接比分数。

### 语音与多模态生成

- **[VibeVoice](https://huggingface.co/papers/2508.19205)**（微软，arXiv 2508.19205，149▲）：在 64K 上下文里合成长达 90 分钟、最多 4 人的对话语音。关键是一个每秒只出 7.5 个 token 的语音分词器，压缩率 3200 倍，比 Encodec 高约 80 倍。主干是 Qwen2.5（1.5B/7B）加 4 层扩散头，逐 token 用扩散预测连续的声学特征；训练时序列长度从 4096 逐步加到 65536。主观评测里 7B 版在真实感（3.71）、丰富度（3.81）、偏好（3.75）上都高于 Gemini 2.5 Pro Preview TTS 和 Elevenlabs v3 alpha；词错率 1.29% 最低，说话人相似度 0.692。局限：只支持中英文，不处理背景音乐音效，不支持多人同时说话。
- **[daVinci-MagiHuman](https://huggingface.co/papers/2603.21986)**（上海交大 SII-GAIR / Sand.ai，arXiv 2603.21986，120▲）：一个 15B Transformer 把文本、视频、音频放进同一条 token 序列，40 层里首尾各 4 层分模态、中间 32 层共享。不用显式的去噪时间步，让模型自己从带噪输入判断去噪程度。加速靠潜空间超分、Turbo VAE、全图编译和 DMD-2 蒸馏（8 步去噪、不需要 CFG）。视觉质量 4.80、文本对齐 4.18 均最高，词错率 14.60%（Ovi 1.1 为 40.45%）；人评对 Ovi 1.1 胜率 80.0%、对 LTX 2.3 胜率 60.9%；单张 H100 生成 5 秒 256p 视频 2 秒、1080p 38.4 秒；完整开源。局限：物理一致性略低于 LTX 2.3，没和闭源模型比。

### RAG 与推理基础设施

- **[LightRAG](https://huggingface.co/papers/2410.05779)**（北邮 / 港大，arXiv 2410.05779，37▲）：用 LLM 从文档里抽实体和关系建图，检索分两层：低层查具体实体的属性和关系，高层查跨实体的主题。新文档直接并进现有图，不用重建。在 UltraDomain 四个数据集上全面超过 NaiveRAG、RQ-RAG、HyDE、GraphRAG；每次检索消耗不到 100 token、只需 1 次 API 调用，而 GraphRAG 要 610,000 token、数百次调用。消融显示只用图、去掉原文，效果几乎不降甚至略升。局限：主要靠 LLM 当裁判评估；抽实体的质量受 LLM 限制；简单事实查询可能白白多花开销。
- **[vLLM/PagedAttention](https://huggingface.co/papers/2309.06180)**（UC Berkeley，SOSP 2023，arXiv 2309.06180，50▲）：现有推理系统因为内存碎片和重复拷贝，浪费了 60%–80% 的 KV cache（存放已生成 token 中间结果的显存）。PagedAttention 借鉴操作系统分页，把 KV cache 切成固定大小的块、按需分配，浪费降到 4% 以下；并行采样时用写时复制共享块，省 55% 内存。吞吐是 HuggingFace Transformers 的最多 24 倍、TGI 的 3.5 倍；在 LMSYS Chatbot Arena 实际部署中吞吐提升 30 倍、GPU 用量减半。局限：主要针对单机。

### 其他方向

- **[TradingAgents](https://huggingface.co/papers/2412.20138)**（Tauric Research，arXiv 2412.20138，35▲）：模仿交易公司，设基本面/情绪/新闻/技术四类分析师、看多/看空研究员、交易员和风控团队，靠辩论做决策。2024 年 1–3 月回测，AAPL 累计收益 26.62%、夏普比率 8.21、最大回撤 0.91%，优于所有基线。打折扣：只有 3 个月、3 支股票，没有实盘，API 成本高；这么高的夏普比率在这么短的窗口里不能当真。
- **[AI Scientist-v2](https://huggingface.co/papers/2504.08066)**（Sakana AI，arXiv 2504.08066，21▲）：全自动的科研系统，用 Agent 树搜索探索研究假设，用视觉语言模型反馈改图表，内置审稿。向 ICLR Workshop 投了 3 篇自动生成的论文，其中 1 篇分数超过人类平均接收线并被接收。
- **[TimesFM](https://huggingface.co/papers/2310.10688)**（Google，arXiv 2310.10688，18▲）：200M 参数的 decoder-only 时间序列模型。把序列切成 patch 当 token（输入 32 点、输出 128 点），在约 1000 亿个时间点上预训练（Google Trends、维基百科浏览量、合成 ARMA 数据，真实与合成 8:2）。在 Monash 数据集上零样本排名第一，超过逐数据集训练的 N-BEATS 等监督模型；17M 到 200M 之间误差随算力单调下降。局限：规模小，只做单变量，预训练数据有领域偏差。
- **[LeWorldModel](https://huggingface.co/papers/2603.19312)**（arXiv 2603.19312，18▲）：JEPA（在表示空间而不是像素空间做预测的世界模型）训练往往不稳，需要调很多超参。LeWorldModel 只用「预测损失 + 防表示坍塌的正则 SIGReg」两项，可调超参从 PLDM 的 6 个降到 1 个。总共 15M 参数（ViT-Tiny 编码器约 5M + 预测器约 10M），单卡训练，规划速度比基于基础模型的方法快 48 倍，PushT 任务比 PLDM 高 18%。作者还观察到潜空间轨迹会自发「拉直」，用违反预期实验说明模型抓到了物理结构。局限：规划视野只有约 5 步，依赖离线数据和显式动作标注。

---

## 本期观察

**Agent 研究在补齐整条工程链。** 同一天里有训练（Agent Lightning 的通用 RL 接入）、上线后持续进化（MetaClaw）、生产框架（AgentScope 1.0）、长期记忆（Mem0）和大规模仿真（AgentScope 百万 Agent）。这些工作关心的不再是「Agent 能不能做成某件事」，而是「做成之后怎么训、怎么记、怎么跑大」。一个自然的问题是：Agent Lightning 的离线 RL 和 MetaClaw 的在线适应能否接起来用？

**文档解析和多模态生成在往两个方向收敛。** 文档解析走「小而精」：MinerU2.5（1.2B）和 PaddleOCR-VL（0.9B）都用不到 2B 拿到最好成绩，瞄准边缘设备和成本敏感场景；这个路线的天花板在哪、任务是否已接近饱和，还不清楚。多模态生成走「一个架构管全部」：VibeVoice 用逐 token 扩散做语音，daVinci-MagiHuman 用单流 Transformer 同时出视频和音频，前者用 Qwen2.5 当主干，生成模型在向 LLM 架构靠拢。

**能直接用的老项目一直有人看。** vLLM（75K GitHub stars）、LightRAG（31K stars）、Mem0（51K stars）都不是新论文，但仍拿到大量点赞。社区对「能部署」的关注不比「新奇」少。与此同时，AI 自主性也在扩展：AI Scientist-v2 有一篇全自动论文被 Workshop 接收，但这是实质突破还是特定领域的初步尝试，还要看后续。

## 遗留问题

- Agent RL 训练（Agent Lightning）与 Agent 持续学习（MetaClaw）能否结合？前者提供离线训练基础，后者提供在线适应能力。
- 小模型文档解析路线（<2B）的天花板在哪里？当前任务是否已接近饱和？
- 单流 Transformer 统一多模态生成是否是最终架构？还是会出现更高效的模态交互方式？
- AI Scientist-v2 被 Workshop 接收是否意味着 AI 自主科研的实质性突破，还是仅限于特定领域的初步探索？

## References

- [MinerU2.5](https://huggingface.co/papers/2509.22186) — 上海 AI Lab, 2025
- [VibeVoice](https://huggingface.co/papers/2508.19205) — Microsoft Research, 2025
- [Agent Lightning](https://huggingface.co/papers/2508.03680) — Microsoft Research, 2025
- [MetaClaw](https://huggingface.co/papers/2603.17187) — UNC-Chapel Hill et al., 2026
- [PaddleOCR-VL](https://huggingface.co/papers/2510.14528) — Baidu, 2025
- [daVinci-MagiHuman](https://huggingface.co/papers/2603.21986) — SJTU/Sand.ai, 2026
- [AgentScope 1.0](https://huggingface.co/papers/2508.16279) — Alibaba, 2025
- [Mem0](https://huggingface.co/papers/2504.19413) — Mem0.ai, 2025
- [vLLM/PagedAttention](https://huggingface.co/papers/2309.06180) — UC Berkeley, SOSP 2023
- [AgentScope 大规模仿真](https://huggingface.co/papers/2407.17789) — Alibaba/人民大学, 2024
- [LightRAG](https://huggingface.co/papers/2410.05779) — 北邮/港大, 2024
- [TradingAgents](https://huggingface.co/papers/2412.20138) — Tauric Research, 2024
- [AI Scientist-v2](https://huggingface.co/papers/2504.08066) — Sakana AI, 2025
- [TimesFM](https://huggingface.co/papers/2310.10688) — Google Research, 2023
- [LeWorldModel](https://huggingface.co/papers/2603.19312) — 2026

<details><summary>运行记录（抓取与核验）</summary>

#### 改写说明

- 2026-12-15 按 WRITING_GUIDE 改写。原文无运维段落；精读 MetaClaw、Mem0 的配图取自 arXiv HTML 原文（2603.17187v1 的 Figure 1、2504.19413v1 的 Figure 2）。
- 原文总览表的「机构 / 领域」两列并入「一句话」；本份无 HF 快照，未跑 hf_digest_verify。

</details>
