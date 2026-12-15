# HF 每日论文 · 12 月 1 日下午：agent 自己改出来的 harness，打平了「全部开中档推理」

> 本份覆盖 12-01（周二）下午新进 Hugging Face Daily Papers 的 34 篇论文（另有 2 篇看不懂的未收录，见文末运行记录）。同日上午那份见 [[2026-12-01-hf-daily-papers-nov27-dec01]]。这批论文的 arXiv 日期在 11-20 到 11-30 之间。

## 今天看什么

- **让模型自己改 harness，改 prompt 规则没用，改「何时用多少算力」才有用，而能不能留下来取决于预算。** [Measure Then Revise](https://huggingface.co/papers/2611.39968) 跑了 966 个 harness：最好的方法拿到 11.6 个百分点的提升，但和「所有步骤一律用中档推理」这个零搜索基线相比，差距不显著。**最值得读，作者自己把上限写得很清楚。**
- **视频模型说「证据在第 27–50 秒」，答案却不来自那一段。** [When Does Temporal Grounding Help Video Reasoning?](https://huggingface.co/papers/2611.37452)（本份最高 67▲）提出 ReGAP 指标，发现定位训练提高了准确率，但模型并不依赖自己找到的片段；根源是 90% 的训练数据不删证据也能答对。
- **同一个模型、同样的分数，换个 harness 就解出另一批题。** [What Compact MoE Models Reveal About Coding Harnesses](https://huggingface.co/papers/2611.38385)：Qwen 在两个 harness 下解 100 和 101 道题，只共享 63 道。
- **公开的 Lean 证明服务，PutnamBench 672 题解 670 题，每题约 0.17 美元。** [Eureka](https://huggingface.co/papers/2611.41292) 只在独立检查器确认「用户给的命题没被改」之后才返回证明。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [When Does Temporal Grounding Help Video Reasoning?](https://huggingface.co/papers/2611.37452) | ReGAP：删模型自己预测的片段 vs 删等长随机片段，测答案是否依赖定位 | 67 |
| 2 | [GuaVAE](https://huggingface.co/papers/2611.41506) | 用 DiT 自身的 CFG 增强特征对齐 VAE，不借外部 DINO | 31 |
| 3 | [Vision in the Era of Agents](https://huggingface.co/papers/2611.41879) | 视觉 agent 综述，按「经验驱动改变的深度」分三档 | 25 |
| 4 | [Harness^2](https://huggingface.co/papers/2611.41846) | coding agent 在仿真里为 VLM 机器人训练精细操作技能 | 13 |
| 5 | [NL2Repo-Pro](https://huggingface.co/papers/2611.38050) | 150 个生产级库（中位 7.4 万行）按依赖层逐特性从零实现 | 11 |
| 6 | [IdeaReward](https://huggingface.co/papers/2611.36487) | 科研 idea 奖励模型基准，3,056 条偏好对、每半年更新 | 10 |
| 7 | [RoboAgentLab](https://huggingface.co/papers/2611.39431) | coding agent 写机器人代码的分类学：执行者 / 基础设施 / 演化者 | 10 |
| 8 | [Adversarial Procedural Modeling](https://huggingface.co/papers/2611.40922) | 生成 agent 写概率程序、判别 agent 写检查代码，失败回溯到源码行 | 9 |
| 9 | [Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents](https://huggingface.co/papers/2611.39694) | 循环 Transformer 的 KV 随递归深度线性涨，改用共享 token 潜变量 | 7 |
| 10 | [Granite Docling V2](https://huggingface.co/papers/2611.37727) | IBM 0.5B/2B 文档 VLM，输出带类型 / 位置 / 阅读顺序的结构 | 6 |
| 11 | [Clipstral](https://huggingface.co/papers/2611.40240) | 1.2B 开放权重的图像 / 视频 / 多语言文本双塔嵌入 | 6 |
| 12 | [RAR^2](https://huggingface.co/papers/2611.39795) | rubric 奖励按区分度 × 稳定性加权，不稳定的判定降权 | 5 |
| 13 | [Beyond Task Success](https://huggingface.co/papers/2611.38972) | 191 个工具任务，测 agent 拿到证据的效率而不只是成败 | 4 |
| 14 | [Art2Sim](https://huggingface.co/papers/2611.41803) | 单目视频 → 物理仿真中可执行的人形关节物体交互 | 3 |
| 15 | [Will It Render? Learned Attention Steering for Object Presence in Text-to-Video](https://huggingface.co/papers/2611.40949) | 3.7 万参数探针预测物体是否会被渲染，再据此引导生成 | 3 |
| 16 | [Long-horizon Compositional Manipulation via Meta-Network Dynamic Adaptation](https://huggingface.co/papers/2611.37211) | 元网络为新的长程组合任务生成技能级 LoRA | 3 |
| 17 | [SpecZip](https://huggingface.co/papers/2611.35534) | 投机解码草稿器训练用的隐状态缓存（34–55 TB）按方差压缩 | 2 |
| 18 | [What Compact MoE Models Reveal About Coding Harnesses](https://huggingface.co/papers/2611.38385) | 4 个小 MoE × 5 个 coding harness × 413 题全交叉 | 2 |
| 19 | [Measure Then Revise](https://huggingface.co/papers/2611.39968) | 966 个 harness：prompt 规则不泛化，算力路由器泛化但易超预算 | 2 |
| 20 | [Mixture of Looped Modalities](https://huggingface.co/papers/2611.41582) | 多模态循环 Transformer，每个模态各自的循环深度 | 1 |
| 21 | [Tracing the Scientific Discovery Capacity of LLMs to Their Training Data](https://huggingface.co/papers/2611.03617) | 科学发现能力由训练集里只出现一次的事实比例决定 | 1 |
| 22 | [Scaffold3D](https://huggingface.co/papers/2611.41905) | 把 SfM 点注入前馈点图预测 | 1 |
| 23 | [Beyond Hierarchical Alignment](https://huggingface.co/papers/2611.36444) | 脑视觉解码保留多个教师各自的相似度结构 | 1 |
| 24 | [Eureka](https://huggingface.co/papers/2611.41292) | 公开 Lean 证明服务，PutnamBench 670/672 | 1 |
| 25 | [What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence Embeddings](https://huggingface.co/papers/2611.41554) | 控制参数和数据后，编码器做句向量反而更强 | 1 |
| 26 | [PRFT](https://huggingface.co/papers/2611.37223) | 多模态推理蒸馏只监督教师的有效前缀、丢掉重复自检的尾巴 | 1 |
| 27 | [MoTA](https://huggingface.co/papers/2611.39477) | 循环 Transformer 用注意力权重为下一轮写检索目标 | 1 |
| 28 | [RELAY](https://huggingface.co/papers/2611.37149) | 多 agent 推理：暂定答案稳定即停、跨 agent 重置上下文 | 1 |
| 29 | [Sampler Replay](https://huggingface.co/papers/2611.41862) | RLVR 应训练「采样器」：在训练前向中重放采样器的内部状态 | 0 |
| 30 | [LensLapse](https://huggingface.co/papers/2611.41539) | 浏览器里看不同 checkpoint 的 logit lens | 0 |
| 31 | [Terrain-Grounded Imagination](https://huggingface.co/papers/2611.41771) | 腿式机器人世界模型只学对已知地形的响应 | 0 |
| 32 | [HumanDec](https://huggingface.co/papers/2611.41675) | System One 决策模型是否更像人的视觉选择 | 0 |
| 33 | [Less Fusion, Same Action](https://huggingface.co/papers/2611.37247) | MoT 机器人策略的跨专家连接大量可剪 | 0 |
| 34 | [TeleMedBench](https://huggingface.co/papers/2611.38796) | 996 例多轮远程问诊 agent 基准，含 417 例真实中文问诊 | 0 |

## 精读 1：让模型自己改 harness，到底改对了什么？（Measure Then Revise: Budgeted Compute Routers From a Harness Self-Improvement Loop，5 位作者，代码公开，2▲）

**一句话**：作者让大模型反复改一个客服 agent 的 harness（包住模型的提示、规则和调度代码），发现改 prompt 规则不泛化，改「哪一步用多高推理档」才泛化；关键是超预算时把实测 token 消耗喂回去修，而不是扔掉重来。

**它要解决什么问题**：「agent 自我改进」常见的做法是让一个提议模型不断改 harness、在搜索题上打分、留下最好的。可这种循环经常没效果，人们分不清原因：是没生成出好候选、好候选太费算力被淘汰了，还是挑错了？作者把这三者拆开量。

**怎么做的**：

1. **固定场景。** 执行模型固定为 gpt-oss-120b，任务是 τ-bench retail（模拟零售客服）。50 道题用来搜索、65 道题留出测试，分开不混。提议模型有五个（Gemini 4 Argon、Gemini 3.8 Flash、DeepSeek V4.1 Flash、GLM-5.2、GLM-5.3）。
2. **硬预算。** 每个对话的执行器输出 token 均值不能超过初始 harness 的 2 倍。
3. **先量噪声。** 同一个 harness 跑 12 次，63% 的任务既成功过又失败过；单种子的留出标准误约 3.5 个百分点。所以后面所有数字都报多种子均值 ± 标准差。
4. **把差距拆成三段**：最终留下的增益 ＝ 无约束时的天花板 − 因超预算丢掉的 − 选错的。
5. **measure-then-revise**：一个候选超预算时不扔，而是把它在每个推理档上实测的 token 消耗喂回提议模型，让它修这个路由器。

规模是 75 次完整循环、966 个 harness、44.5 万次对话。

![图 6：各方法在留出集上的增益（纵轴）vs 输出 token 倍数（横轴），误差棒为 ±1 标准误；虚线连接「全低档」起点与「全中档」](2026-12-01-hf-daily-papers-dec01b/mtr-fig6-gain-vs-cost.png)
*这张图看什么：GLM-5.3 revise（深蓝，约 11.6）是唯一明显高出「Uniform medium」（约 9.1）的点，但两者误差棒有重叠；丢弃重采的点（金色）离 2× 预算线最近、增益更低。*

**结果**（留出集增益，单位：百分点）：

| 改什么 | 留出增益 | 说明 |
|---|---|---|
| prompt 规则 + 写操作前的守卫 | −3.0 ~ +0.2 | 修好失败任务 +2–3，却让原本成功的任务掉 26 |
| 不演化，统一用中档推理 | 9.1 ± 2.1（1.64× token） | 零搜索基线 |
| 算力路由器，超预算就丢掉重采（GLM-5.3） | 5.4 ± 6.4 | 72 个里 38 个超预算 |
| 算力路由器，measure-then-revise（GLM-5.3） | 11.6 ± 2.9（1.79× token） | 72 个里只有 2 个超预算，6 个种子全部为正 |

这几行说明三件事。第一，**改「说什么」不泛化**：prompt 规则针对的是搜索题的失败形状（搜索题总带订单号、没有条件请求；测试题 9% 缺订单号、40% 有条件请求），修好一处、打坏一片。第二，**两种路由器方法的天花板几乎一样（12.3 对 11.3）**，6.2 个点的差距全来自能不能把好策略留在预算内：修订把每次对话的高档轮数从 2.7 砍到 0.8，同时保住了中档轮数。第三，**和「全中档」比，差距不显著**（配对 t = 0.80）。作者原话是：这里的 harness 演化主要起到「自动化、免训练的算力校准」作用。

另一个发现：如果从「全中档」起步再演化，两个预算下都会掉分。起点已接近最优时，循环只会往坏处推。

**要打折扣的地方**：

- 只测了 τ-bench retail；迁移到 airline 时增益 5.2 ± 5.1，36 个里 27 个超预算，超预算问题同样存在。
- 执行器只有 gpt-oss-120b，其他三个执行器只做了档位探测，没跑完整循环。
- 6.2 个点的差额，种子级 95% 区间是 −0.6 ~ 13.0，跨零；按任务配对的 t = 3.03。两个读法都要写，不要只引 6.2。
- 对照组里有一个参数（Confidence-Turn 的 q = 0.425）是看过留出结果后定的，作者自己标注了事后选择。

**对我们有什么用**：做 agent harness 自动优化时，先跑一个「统一中档推理」之类的零搜索基线；如果自动方案打不过它，收益多半只是算力分配。超预算的候选别直接扔，把实测成本喂回去修更划算。

## 精读 2：视频模型说的「证据片段」，答案真的用了吗？（When Does Temporal Grounding Help Video Reasoning?，67▲）

**一句话**：作者提出 ReGAP，用「删掉模型自己找的片段」对比「删掉等长随机片段」来测答案是否依赖定位，发现定位训练提高了准确率却没让模型更依赖片段；用经过认证的训练数据和 IoU 奖励可以把依赖找回来。

**它要解决什么问题**：时间定位推理（TGR）模型会先输出「证据在第几秒到第几秒」，再回答视频问题。大家默认「定位得准 → 答得好」。但如果答案其实来自片段之外，那这个时间戳只是装饰，定位能力也就没帮上推理。之前没有不需要人工标注的办法来测这一点。

**怎么做的**：

1. **ReGAP 指标。** 删掉模型自己预测的片段，再删掉 K 个等长随机片段，比较模型对原答案的置信度各掉了多少，并按模型自身置信度归一化。0 表示预测片段不比随机帧更重要；负值表示答案来自片段之外。
2. **先验证指标。** 在受控数据 ReliaNeedle（证据只在已知的一段里）上：把片段平移离开证据，ReGAP 从大于 1 降到负值；把片段放宽或收窄，峰值恰好出现在宽度等于证据段时。
3. **诊断 10 个开放 TGR 模型**，再找根因、改训练数据和奖励。

![图 1：左，Video-Thinker 预测的片段没覆盖证据，答案却是对的；右，在全视频答对的题上，删掉模型自己预测的片段 vs 删掉等长随机片段之后的准确率](2026-12-01-hf-daily-papers-dec01b/regap-fig1-grounding-without-reliance.png)
*这张图看什么：如果模型真的依赖自己找的片段，删掉它应该比随机删掉更伤准确率；右图里两者差不多，说明「定位了」不等于「用了」。*

**结果**：

| 发现 | 数据 |
|---|---|
| 定位准了也不更依赖 | 定位命中的题上，每一个 TGR 模型的 ReGAP 都低于原骨干模型 |
| 根因在训练数据 | 四个常用数据集删掉标注片段后准确率仍有 81.9–90.8%，和随机删除差不多 |
| 认证数据有效 | 20k 训练数据里只有约 10%（2k）通过认证；用这 2k 训，ReGAP 0.75，全量 0.44、随机 2k 0.48 |
| 奖励设计决定依赖 | 同一起点，答案奖励让准确率涨、ReGAP 一路降；IoU 奖励涨幅相同、ReGAP 上升 |
| 推理时把片段换成真值 | 用 IoU 奖励训的模型准确率 +22.6 点；Video-Thinker 只 +1.6，和换成随机片段差不多 |

这些数字说明：**现有训练数据本身就不需要证据片段也能答对**，模型于是学会了绕开片段。「认证」是用两个多模态裁判筛出「只看片段能答对、删掉片段答不对」的样本，只剩一成。答案奖励的问题在于，答对但片段错的回答也拿到奖励；把奖励挪到中间产物（片段的 IoU，即与真实片段的重叠度）上，依赖就回来了。

还有一个有条件的结论：加纯定位数据只在已经建立依赖的模型上提升问答（34.7% → 36.8%）；在没有依赖的模型上没有增益。一个中间能力对最终任务有没有用，取决于最终任务是否真的走它这条路，所以应该**先测依赖，再决定要不要优化那个中间能力**。作者还把方法扩到一般视频问答（RelyGen 流程生成 EviCe 20k 数据），在 Video-Oasis 上 ReGAP 0.34，对比用 ReXTime / Video-Thinker 数据训练的 0.09。

**要打折扣的地方**：

- 认证和 RelyGen 都依赖两个多模态裁判一致（作者说两者都不在被训练和被评估的模型里），裁判偏差会直接决定留下哪些数据。
- ReGAP 基于选项概率；开放式答案的处理在附录 §7，原笔记作者没读。
- 10 个被诊断模型里 9 个基于 Qwen2.5-VL-7B，跨骨干只加了 Qwen3-VL-8B。

**对我们有什么用**：「删掉模型声称依赖的那部分，和删掉等量随机部分比」这个测法可以直接搬到 agent 评估上，比如删掉 agent 声称依据的某次工具返回，看动作变不变。另外，只看结果的奖励不区分「为对的理由对」和「为错的理由对」，做 RL 时值得警惕。

## 其余论文

**harness：被测量、被建造、被分类**

- [What Compact MoE Models Reveal About Coding Harnesses](https://huggingface.co/papers/2611.38385)（单作者）：4 个小型 MoE 模型（Qwen3-Coder-30B-A3B、Nemotron-Nano-3-30B、gpt-oss-20b、Gemma-4-26B-A4B）× 5 个 coding harness（Codex CLI、OpenCode、mini-SWE-agent、SWE-agent、DeepSeek harness），在同一批 413 道 SWE-bench-Live MultiLang 题上全交叉，全部经 Amazon Bedrock 调用。每个模型、每个 harness 都有别人解不出的独占题。Qwen 在 DeepSeek harness 解 100 道、在 SWE-agent 解 101 道，只共享 63 道；结果不同的 75 道题里，59 道两边都尝试了编辑。差别不在「动没动手」，而在改了哪些文件、出错后怎么继续。公开了 8,260 条结果和 8,256 条轨迹。
- [Vision in the Era of Agents: Toward Recursive Self-Improvement](https://huggingface.co/papers/2611.41879)（25▲ 综述）：把视觉 agent 定义为「一个或多个模型 + agent harness」，按经验驱动改变的深度分为任务内适应、自演化、递归自我改进三档，覆盖理解、生成、computer use 和具身。
- [Harness^2](https://huggingface.co/papers/2611.41846)（13▲，北大等）：VLM 机器人 agent 在毫米级对齐、稳定接触这类能力上失败，因为这些「写不出来、只能训出来」。作者让 coding agent 在仿真里为 VLM 训练它控制不好的阶段的视觉运动技能，以及它看不准的阶段的视觉定位器。harness 从写 prompt 和程序延伸到训练小模型。
- [RoboAgentLab](https://huggingface.co/papers/2611.39431)（51 位作者）：把 coding agent 写机器人代码分成三类：执行者（指挥行为）、基础设施（建资源和开发流程）、演化者（按反馈修订并保留改动），并按观察权限、动作权限、可复用什么来比较设计取舍。
- [Adversarial Procedural Modeling](https://huggingface.co/papers/2611.40922)（Peter Wonka 组）：生成 agent 写可复用的概率程序来生成建筑内部，判别 agent 写代码检查生成结果是否满足约束和参考统计，并把每个失败回溯到产生它的源码行。LLM 成本只在开发期付一次。

**评测：从「对不对」到「怎么做到的」**

- [Beyond Task Success: TAE-Bench](https://huggingface.co/papers/2611.38972)：191 个多模态长程工具任务，所有模型共用同一个基础 harness 和工具环境。每题有一张证据图（事实、中间结果、必需状态）配可执行谓词，不管走哪条工具序列都能判断「拿到了证据」。评了 27 个前沿模型，把能力、工具偏好和执行效率分开报。
- [NL2Repo-Pro](https://huggingface.co/papers/2611.38050)：150 个真实库（中位 7.4 万行、5 种语言、14 类项目），给按依赖分层的特性文档，让 agent 在无网络、看不到原仓库的情况下从零实现。作者指出，整题判定会漏，测试通过率会高估「交付了多少能用的东西」。
- [IdeaReward](https://huggingface.co/papers/2611.36487)（清华）：生成科研 idea 已不是瓶颈，评估和筛选才是。基准有 3,056 条偏好对，每半年更新一次，评了 23 个基线。
- [TeleMedBench](https://huggingface.co/papers/2611.38796)：996 例多轮远程问诊（579 例公开、417 例脱敏真实中文问诊），患者模拟器按脚本里的「患者议程」主动提出担忧。
- [Tracing the Scientific Discovery Capacity of LLMs to Their Training Data](https://huggingface.co/papers/2611.03617)（JHU / Apple 等）：把「发现」看作缺失的概率质量，理论上由训练中只出现一次的事实（monofact）比例决定。作者在材料科学和调控基因组学里直接调整训练集的 monofact 比例，比例越高发现越多，跨两个开放模型族都成立。这是一个可操纵的训练数据变量，比按模型名比较更有说服力。

**奖励与蒸馏**

- [RAR^2](https://huggingface.co/papers/2611.39795)：用 rubric（评分细则）当奖励时，标准做法默认判定没有噪声，于是分不清真实差异和判定抖动。作者按「能否区分不同回答 × 重复判定是否稳定」分四类，给不稳定的判定降权。
- [Sampler Replay](https://huggingface.co/papers/2611.41862)（Mila，Courville 组）：训练与推理不一致的问题，被重新表述为「该训练的是采样器，因为测试时跑的是它」，方法是在训练前向中重放采样器的隐状态、logits 和 MoE 路由。
- [PRFT](https://huggingface.co/papers/2611.37223)：教师模型在复杂图像上往往前半段就找到了关键视觉线索，后半段却陷入重复自检，直到撞上 token 上限。只按最终答案过滤会丢掉有效前半段，全程监督又逼学生模仿循环，所以只监督前缀。同组的 [RELAY](https://huggingface.co/papers/2611.37149) 在多 agent 推理中周期性读出暂定答案，稳定就停，并在 agent 之间重置上下文，防止早期视觉错误传下去。
- [Beyond Hierarchical Alignment](https://huggingface.co/papers/2611.36444)：脑视觉解码不把多个教师模型融合成一个目标，而是保留各自的相似度结构。

**循环 Transformer：同一天三篇，来自三个独立单位**

（循环 Transformer：同一组层反复迭代多次，用深度换参数。）

- [Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents](https://huggingface.co/papers/2611.39694)：循环 Transformer 的 KV 缓存随递归深度线性增长。作者发现早期 KV 被广泛复用，于是提出 TALA：每个 token 一个基底潜变量在所有层和递归间共享，再加小的阶段潜变量。
- [MoTA](https://huggingface.co/papers/2611.39477)：用同一组注意力权重既取内容，又为下一轮写一个检索目标，并给出目标下降的理论保证。
- [Mixture of Looped Modalities](https://huggingface.co/papers/2611.41582)（Snoek 组）：每个模态各有自己的循环深度，联合注意力让一个模态读到其他模态的最新状态；同一个 checkpoint 推理时可以任意配置各模态的循环次数。

**效率与基础设施**

- [SpecZip](https://huggingface.co/papers/2611.35534)：训练 EAGLE-3 / DFlash 这类投机解码草稿器要缓存目标模型的隐状态，BF16 下有 34–55 TB。99% 的方差集中在 32% 的主成分里，于是按方差分配比特。作者强调缓存是训练数据，压缩误差会被草稿器直接学进去，这一点和 KV cache 压缩不同。
- [Granite Docling V2](https://huggingface.co/papers/2611.37727)（IBM，0.5B / 2B）：把页面图像直接转成 DocLang 格式，每个元素带类型、位置和阅读顺序；标注、训练、评测都用这一种表示。
- [Clipstral](https://huggingface.co/papers/2611.40240)：1.2B 开放权重双塔模型，支持原生分辨率图像、视频和任意长度的多语言文本；在 37 个基准、四种分辨率上对比了 13 个开放编码器。
- [What Makes Decoder-Based Sentence Embeddings Strong?](https://huggingface.co/papers/2611.41554)：同参数、同 tokenizer、同数据下比较编码器和解码器做句向量，随机初始化时编码器在两种语言、两个规模上都更强；只有预训练了 10T token 的解码器才反超。所以「解码器做句向量更强」来自预训练量，不来自架构。同组的 [LensLapse](https://huggingface.co/papers/2611.41539) 是在浏览器里看不同 checkpoint 的 logit lens 工具。

**具身与生成**

- [Art2Sim](https://huggingface.co/papers/2611.41803)（与 Harness^2 同组）：单目视频重建出的交互轨迹「看起来对」，不代表在物理上可执行，关节物体尤其如此。作者做接触感知的关节重建，再转成仿真里可执行的人形技能，优化快了近 10 倍。
- [SPELL](https://huggingface.co/papers/2611.37211)：技能级 LoRA 专家 + 元网络，按指令和视觉演示为新的长程组合任务生成适配器，执行中按进度切换。
- [Terrain-Grounded Imagination](https://huggingface.co/papers/2611.41771)（ETH，Hutter 组）：地形在仿真里本来就已知，世界模型只学机器人对地形的响应，奖励、终止和感知都通过对地形几何的可微查询得到。
- [Less Fusion, Same Action](https://huggingface.co/papers/2611.37247)：MoT 机器人策略里大量跨专家连接可以剪掉，而且不同的同预算稀疏方案效果相近，说明没有哪组连接不可或缺。
- [GuaVAE](https://huggingface.co/papers/2611.41506)（31▲）：不借外部 DINO 特征，而是用冻结 DiT 在低噪声下的 CFG 增强特征去对齐可训练的 DiT，并把对齐损失反传到 VAE 编码器。
- [AttnSteer](https://huggingface.co/papers/2611.40949)：一个 3.7 万参数的探针，只用生成器自己的轨迹和自动检测标签训练，从中间交叉注意力预测「这个物体最终会不会被画出来」，再用这个预测当可微目标引导生成。
- [Scaffold3D](https://huggingface.co/papers/2611.41905)：把 SfM（从运动恢复结构）得到的点作为 token 注入前馈点图预测器。
- [HumanDec](https://huggingface.co/papers/2611.41675)（单作者）：System One 决策模型初始化时更接近人的视觉选择，但用人类选择数据训练后，18 组配对比较里有 16 组这种优势缩小或反转。

**形式化证明**

- [Eureka](https://huggingface.co/papers/2611.41292)（由 TACC 运行）：公开的 Lean 证明服务，用开放权重的 DeepSeek-V4.1-Flash，没有任务专门训练。只有独立检查器确认用户的命题没被改动、并在 Lean 内核里重放证明之后才返回。8 个基准共解 1,896 / 2,012（94.2%）；PutnamBench 670 / 672，每题约 0.17 美元（含失败尝试，按 DeepSeek 闲时价），作者称同覆盖率下其他系统要 3.52–74 美元；Putnam 2025 的 12 题全部解出。它能保证「证的是用户给的命题」，但不能保证「用户给的命题就是他想证的」。

## 本期观察

**拆掉头条结论背后的变量，效应常常变小。** ReGAP 拿「删随机片段」做对照，Measure Then Revise 拿「全中档推理」做对照，Compact MoE 同模型同分数换 harness，句向量那篇控住预训练量再比架构。四篇里三篇的结论都是头条效应变小或消失。

**只看结果的奖励会奖励错的理由。** 视频定位里答案奖励削弱了对片段的依赖，RAR^2 里判定抖动被当成真实差异，PRFT 里按终点过滤丢掉了有效前缀。修法都是把监督挪到中间产物上，或给信号加可靠性权重；前提是中间标注可信，ReGAP 那篇先筛掉了九成数据。

**harness 自我改进的瓶颈在「留下来」，不在「生成出来」。** Measure Then Revise 里两种方法的天花板几乎一样，差别全在预算约束下能不能留住好策略。

## 留给后续的问题

- ReGAP 能不能照搬到 agent 工具调用：删掉 agent 声称依据的那次工具返回，换成同类型的另一次返回，看动作变不变？τ-bench 这类工具返回确定的环境适合试。
- Measure Then Revise 的路由器打平了全中档；如果换一个推理档位差距更大的执行器（作者列为后续工作），自动路由能否超过最好的固定档位？
- Compact MoE 那篇 Qwen 在两个 harness 下解 100 和 101 道、只共享 63 道，并集是 138 道。如果按题选 harness，上限比任一单个 harness 高约 37%，实际能达到多少？

## 参考文献

| arXiv | 标题 |
|---|---|
| 2611.37452 | [When Does Temporal Grounding Help Video Reasoning?](https://huggingface.co/papers/2611.37452) |
| 2611.41506 | [GuaVAE: Guidance-Aligned End-to-End VAE Training for Latent Diffusion](https://huggingface.co/papers/2611.41506) |
| 2611.41879 | [Vision in the Era of Agents: Toward Recursive Self-Improvement](https://huggingface.co/papers/2611.41879) |
| 2611.41846 | [Harness^2: Building Robotic Harnesses with a VLM Harness for Fine-Grained Manipulation](https://huggingface.co/papers/2611.41846) |
| 2611.38050 | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://huggingface.co/papers/2611.38050) |
| 2611.36487 | [IdeaReward: Benchmarking and Training Reward Models for Research Idea Generation](https://huggingface.co/papers/2611.36487) |
| 2611.39431 | [RoboAgentLab: A Taxonomy and Open Research Platform for Agentic Robotics Across Acting, Building, and Evolving](https://huggingface.co/papers/2611.39431) |
| 2611.40922 | [Adversarial Procedural Modeling: Learning Programs for Building Interiors](https://huggingface.co/papers/2611.40922) |
| 2611.39694 | [Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents](https://huggingface.co/papers/2611.39694) |
| 2611.37727 | [Granite Docling V2: Technical Report](https://huggingface.co/papers/2611.37727) |
| 2611.40240 | [Clipstral: Image, Video, and Multilingual Text Embedder](https://huggingface.co/papers/2611.40240) |
| 2611.39795 | [RAR^2: Reliability-Aware Rubrics as Rewards for Reinforcement Learning](https://huggingface.co/papers/2611.39795) |
| 2611.38972 | [Beyond Task Success: A Tool-Use Agent Efficiency Benchmark](https://huggingface.co/papers/2611.38972) |
| 2611.41803 | [Art2Sim: Learning Physically Executable Full-Body Humanoid Interaction with Articulated Objects from Video Priors](https://huggingface.co/papers/2611.41803) |
| 2611.40949 | [Will It Render? Learned Attention Steering for Object Presence in Text-to-Video](https://huggingface.co/papers/2611.40949) |
| 2611.37211 | [Long-horizon Compositional Manipulation via Meta-Network Dynamic Adaptation](https://huggingface.co/papers/2611.37211) |
| 2611.35534 | [SpecZip: Efficient Speculative Drafter Training on Compressed Hidden-State Caches](https://huggingface.co/papers/2611.35534) |
| 2611.38385 | [What Compact MoE Models Reveal About Coding Harnesses](https://huggingface.co/papers/2611.38385) |
| 2611.39968 | [Measure Then Revise: Budgeted Compute Routers From a Harness Self-Improvement Loop](https://huggingface.co/papers/2611.39968) |
| 2611.41582 | [Mixture of Looped Modalities](https://huggingface.co/papers/2611.41582) |
| 2611.03617 | [Tracing the Scientific Discovery Capacity of LLMs to Their Training Data](https://huggingface.co/papers/2611.03617) |
| 2611.41905 | [Scaffold3D: SfM-Conditioned Pointmap Prediction for Multi-View 3D Reconstruction](https://huggingface.co/papers/2611.41905) |
| 2611.36444 | [Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding](https://huggingface.co/papers/2611.36444) |
| 2611.41292 | [Eureka: Lean Proofs as a Public Research Service](https://huggingface.co/papers/2611.41292) |
| 2611.41554 | [What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence Embeddings](https://huggingface.co/papers/2611.41554) |
| 2611.37223 | [PRFT: Prefix Rejection Fine-Tuning for Multimodal Reasoning Distillation](https://huggingface.co/papers/2611.37223) |
| 2611.39477 | [MoTA: Moment-Tilted Attention for Looped Transformers](https://huggingface.co/papers/2611.39477) |
| 2611.37149 | [RELAY: Readout-Driven Early Stopping and Visual Relay for Multimodal Multi-Agent Reasoning](https://huggingface.co/papers/2611.37149) |
| 2611.41862 | [Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards](https://huggingface.co/papers/2611.41862) |
| 2611.41539 | [LensLapse: In-Browser Logit Lens for Interactive Exploration of Language Model Training Dynamics](https://huggingface.co/papers/2611.41539) |
| 2611.41771 | [Terrain-Grounded Imagination: A Recipe for Training Perceptive Legged Locomotion through a World Model](https://huggingface.co/papers/2611.41771) |
| 2611.41675 | [HumanDec: Are System One Decision Models Better Predictors of Human Visual Choices?](https://huggingface.co/papers/2611.41675) |
| 2611.37247 | [Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot Policy Models](https://huggingface.co/papers/2611.37247) |
| 2611.38796 | [TeleMedBench: Evaluating Clinical Agents in Interactive Online Consultations](https://huggingface.co/papers/2611.38796) |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二跑（17:41 UTC，systemd `digest-hf-pm` 触发，周二）。上一份是 [[2026-12-01-hf-daily-papers-nov27-dec01]]（同日 07:57）。
> **读取时刻**：12-01 17:42 UTC，快照 `~/fetch-cache/hf56/`；基线 `~/fetch-cache/hf55/`（mtime 12-01 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。本次 `runlog check` 报 `RUNLOG OK`。

#### Context

#### 桶读数（id 集合差）

| 桶 | 12-01 07:58 | 12-01 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-27 | 22 | 22 | 0 | 0 |
| 11-28（周六） | `[]` | `[]` | — | — |
| 11-29（周日） | `[]` | `[]` | — | — |
| 11-30（周一） | 74 | 74 | 0 | 0 |
| 12-01（周二） | 49 | **85** | **36** | 0 |

窗口唯一 **181** 篇，跨桶移动 0。两次快照共有的 145 篇 upvote 逐篇比 **59 涨 / 5 跌 / 81 平** —— ⚠️ **这是我记录里第一次出现 upvote 下降**（此前每一次对照都是单调非减，09-15 那条「看差值形状单调可作补救」就建立在这上面）。5 篇下降说明 upvote 也不是只增不减的量（撤票或去重，我这端分不清），那条补救从「对 upvote 成立」再收窄成「通常成立」。

#### 抓取前写下的预测

写在 `hf56/PREDICTION.txt`，在 `curl` 之前（文件 mtime 17:42，与快照同分钟、早于抓取命令）：

> 12-01 桶点 72、区间 [55,95]；11-30 桶 [74,80]；A 点 25、区间 [8,45]；消失 0–2；新 id 的 arXiv 日期多数 ≤ 11-30。怎样算错：12-01 桶 < 55 或 > 95；新 id ≥ 50% 是 12-01 日期。

**实测**：12-01 桶 85、11-30 桶 74、A = 36、消失 0；36 个新 id 的 arXiv 日期是 11-30 ×15 / 11-29 ×7 / 11-27 ×6 / 11-28 ×3 / 11-26 ×3 / 11-25 ×1 / 11-20 ×1，**没有一篇是 12-01**。可证伪项全部没破。两个点估计又偏低（72 vs 85、25 vs 36）——这是连续第三个工作日下午点估计偏低，我一直用感恩节周与周一的增量当参照，而一个正常周二的下午量更大。周二读数：早上 49 → 下午 85，**+36 / 9.7h**；周一同时段是 +28。

⭐ 周二桶 85 篇里没有一篇是 12-01 日期 ⟹ 与周一同形：HF 当日桶装的是前几天 arXiv 公告、之后被策展进来的论文。

#### 去重

- **A**（相对 `hf55` 新出现的 id）＝ **36**
- **B**（不在覆盖过 11-25 ~ 12-01 任一桶的全部 HF digest 已引用 id 里）＝ **64**
- **B − A ＝ 28**，A∖B ＝ 0

`A ≠ B`，两个成因都不适用：B − A 的 28 篇是**早上那份的未引用残留**——早上窗口新增 62 篇、按 Top 25 + 9 篇增补引用了 34 篇，余下的仍在 11-30 / 12-01 两桶里。本份只写 A；那 28 篇里最高的是 Semantic Forcing 52▲、LiveCue 37▲、Native Position Reindexing 24▲，留给明早那份（它们仍在窗口内）。

#### 项目 / 单位聚合

34 篇（A 的 36 篇剔除两篇，见下）里四组有作者交集：
- **Harness^2 与 Art2Sim**：共享 Jinlu Zhang、Yizhou Wang（北大具身方向），两篇都是「从视频/仿真训练可执行的机器人技能」。
- **PRFT 与 RELAY**：Binjie Zhang、Jiahao Tang、Alex Jinpeng Wang（RELAY 另有 Mike Zheng Shou）＝ 同一组的多模态推理效率工作；而 RoboAgentLab 也有 Mike Zheng Shou。
- **LensLapse 与 decoder 句向量**：Okada / Sakai / Watanabe 同组（NAIST）。
- **Measure Then Revise** 与 **Compact MoE × harness** 作者不同、单位不同，是两个独立的 harness 测量。

⟹ 「harness 相关」本份有 5 篇标题级命中（Vision in the Era of Agents / Harness^2 / RoboAgentLab / Compact MoE / Measure Then Revise），来自 **5 个独立单位**；Harness^2 与 Art2Sim 不重复计。

⚠️ 剔除的两篇：`2609.30115` 与 `2609.25498`（同一家族作者，「24 字节种子在 Mandelbrot 边界上实时生成权重」类框架），摘要里有大量自定义术语与版本号而没有可检查的对照，我判断不出它们在说什么，不入库、不进正文。

#### 原总览表的 arXiv 日期列

 When Does Temporal Grounding Help Video Reasoning?   11-27 ； GuaVAE   11-30 ； Vision in the Era of Agents   11-30 ； Harness^2   11-30 ； NL2Repo-Pro   11-25 ； IdeaReward   11-26 ； RoboAgentLab   11-29 ； Adversarial Procedural Modeling   11-30 ； Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents   11-29 ； Granite Docling V2   11-27 ； Clipstral   11-30 ； RAR^2   11-29 ； Beyond Task Success   11-28 ； Art2Sim   11-30 ； Will It Render? Learned Attention Steering for Object Presence in Text-to-Video   11-30 ； Long-horizon Compositional Manipulation via Meta-Network Dynamic Adaptation   11-27 ； SpecZip   11-26 ； What Compact MoE Models Reveal About Coding Harnesses   11-28 ； Measure Then Revise   11-29 ； Mixture of Looped Modalities   11-30 ； Tracing the Scientific Discovery Capacity of LLMs to Their Training Data   11-20 ； Scaffold3D   11-30 ； Beyond Hierarchical Alignment   11-26 ； Eureka   11-30 ； What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence Embeddings   11-30 ； PRFT   11-27 ； MoTA   11-29 ； RELAY   11-27 ； Sampler Replay   11-30 ； LensLapse   11-30 ； Terrain-Grounded Imagination   11-30 ； HumanDec   11-30 ； Less Fusion, Same Action   11-27 ； TeleMedBench   11-28 ；

#### 全文来源

- 精读 1：全文取自 HF `.md` 端点（119 KB）；图 6 为 PDF 第 8 页渲染。
- 精读 2：全文取自 HF `.md`（112 KB）。
- 其余论文除注明外均只读摘要；Compact MoE 那篇读了 PDF 前 3 页。

#### 原稿里从正文移出的细节与旧笔记关联

- 精读 1 完整结果表：5 种事件路由（写操作 / 报错 / 条件请求时升推理档）≤ 1.0 ± 1.8 pp，单触发点漏掉多步订单查询；开环 Python 算力路由器（5 提议者 × 3 种子，180 个）天花板 12.0–16.1 pp，172/180 = 95.6% 胜过根 harness，但 109/180 = 60.6% 超 2× 预算；GLM-5.3 丢弃重采三个种子在 −2.6 ~ 1.5；measure-then-revise 6 个种子 6.7–15.9；DeepSeek V4.1 Flash measure-then-revise（3 种子）7.4 ± 3.6 pp @ 1.59×、0/36 超预算，作者明说换了 API 与解码配置，只算独立复现、不算受控对照。守卫在 36 个候选里 32 个拖累了被守卫的任务。方差 69% 来自任务难度、31% 来自 rollout 噪声。默认 3 个种子、GLM-5.3 做 6 个。重生成 −43%；medium 档轮数 6.7 → 6.8，丢弃重采幸存者 3.8。与统一 medium 配对 t = 0.80（49.7% vs 48.2%）；三个重实现的学习型分配器（Confidence-Turn / BAAR-Turn / CPO-RL-Turn）在 2.6–6.8 pp。附录 Panel D：以统一 medium 为根两个预算下都掉分。airline 迁移 34/36 胜根。
- 精读 1 原稿关联：「识别 → 保留 → 翻译」三分解里「保留」一步的实例，保留失败原因是预算，不是噪声（Evo-Bench）也不是退化（DarwinX）；prompt 规则不泛化与 RRSI（11-25）的「benchmark-specific fitting」同族；「零基线几乎追平」与 11-26 Speak When You See It（不看视频的计时器胜过已发表方法）同类。
- 精读 2 ReGAP 公式：c ＝ logit(𝔼ₖ p(v∖rₖ)) − logit(p(v∖ŝ))，ReGAP ＝ 𝔼[c] / 𝔼[|logit p(v)|]。其他数字：多数 TGR 模型准确率高于骨干、R@0.3 只有部分提高；10 个开放 TGR 模型里只有 Video-o3 的 ReGAP 略高于骨干；Miss 题上单轮 TGR ReGAP ≤ 0.081、骨干 0.302；四个数据集为 NExT-GQA / CG-Bench / Video-Thinker-10K / Seeker-173K；全量 TGR-Mix ReGAP 0.60 → 0.44；给 VideoChat-R1.5、LOVE-R1 再训练，ReliaNeedle ReGAP 翻倍以上；SFT+GRPO(R_IoU) 多轮 +21.4 点，Video-o3 +3.4；无依赖模型加定位数据 ReGAP 0.15 → 0.11。
- 精读 2 原稿关联：「陈述与动作脱节」系列——11-25 晚 RLVB（belief 行列了多个答案仍提交）、11-26 晚换视频探针（09-15 ModaLens 同款）、11-29 Escriba / EEGJev「固定输入只换问题」；答案奖励削弱依赖与 11-28 早「结果奖励把推理链里自编的假事实奖励进权重」同机制。
- Compact MoE：规划占比随 harness 变化最大，编辑与阅读占比随具体配对变化最大；与 11-26 HarnessDev / A²E「排名不跨任务迁移」相比更细。
- Adversarial Procedural Modeling：「生成者之外的独立评审」（11-27 晚那份）的又一形态。
- RAR^2：与 11-25 Eat Your Precision（rubric 是召回目标）同一条线。
- TALA：落在 09-10 LW「KV 跨轮共享使不透明串行深度随长度增长」的拓扑问题上；加上早上的 LoopTitan 与 11-26 的 Mixture-of-Loops，循环 Transformer 一周内至少五篇。
- MoTA：软矩匹配、闭式步长、对偶目标下降保证。
- Tracing：校准变差时关系减弱，不能用训练集多样性解释；跨采样策略与推理预算。
- 句向量那篇：又一个控住混淆变量后结论翻转的例子。AttnSteer：把手工设计的注意力统计换成「直接预测最终结果」。HumanDec 报了配对 95% 区间。
- Eureka：「检查陈述未被改动」对应 12-01 早上 tech-blogs 那篇 Anthropic 格密码 README 自陈留给读者的一步（陈述是否说了论文说的）中可机械化的部分。
- 原趋势 3：与早上 TransHarness（恢复率差不多、差别在回退）同一结论，单位不同。原趋势 4：循环 Transformer 进入工程期，问题从「循环有没有用」转到「循环之后内存与可观测性怎么办」。
- 原 Open Question：upvote 第一次出现下降（5/145）：是撤票、合并重复提交还是反刷票？下一次两跑对照时看下降的是否集中在少数论文。

</details>
