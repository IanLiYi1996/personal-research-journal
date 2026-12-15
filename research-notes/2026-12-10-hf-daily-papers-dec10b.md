# HF 每日论文 · 12 月 10 日下午：换 harness 省的是 token，不是分数；KV 压缩会让模型「听错人」

> 本份覆盖 12-10（周四）下午新进 Hugging Face Daily Papers 的 29 篇，外加早先几份没写到的 5 篇，共 34 篇。同日上午那份见 [[2026-12-10-hf-daily-papers-dec06-dec10]]。

## 今天看什么

- **同一个模型装进八个 agent 外壳（harness），分数只差 1.3 分，token 用量差 2.3 倍。** [MiniMax Code](https://huggingface.co/papers/2612.13801) 的对比显示，前六名分数差都在统计噪声里，真正拉开差距的是成本。更有用的是它把 harness 里的机制分成「换模型后还管用」和「会被新模型吸收」两类。**最值得读。**
- **KV 缓存压缩会悄悄让模型从听 system 改成听工具输出。** [AuthorityKV](https://huggingface.co/papers/2612.14376) 发现三个常用压缩器在 7,200 次测试里有 2,055 次「听错人」；只改保留顺序（先保 system/developer 规则），降到 176，加上片段边界后为 0。
- **「遗忘」过的模型，其实只是把知识藏起来了。** [The Erasure Index](https://huggingface.co/papers/2612.05870)（本份 ▲ 最高，22）用「重新学回来要多少步」来区分删掉和藏起来：能下结论的情况全是藏起来。
- **不看视频也能在视频时序基准上拿到最好成绩的 79%。** [Mind the Floor](https://huggingface.co/papers/2612.11940) 用「返回整段视频」这类零信息基线揭穿了九个基准，并放出检查工具 `floorcheck`。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Erasure Index](https://huggingface.co/papers/2612.05870) | 用重学速度判断「遗忘」是删掉还是藏起来 | 22 |
| 2 | [RefMem](https://huggingface.co/papers/2612.10052) | KV 缓存变成可伸缩、每过窗口重评的记忆，长上下文训练效果追平全记忆 | 9 |
| 3 | [FORGE-Bench](https://huggingface.co/papers/2612.13637) | 工业场景视频生成评测：画面逼真，工序几乎全错 | 8 |
| 4 | [MaskWM](https://huggingface.co/papers/2612.07627) | 用分割 mask 算出的几何量做以物体为中心的世界模型 | 8 |
| 5 | [MiniMax Code](https://huggingface.co/papers/2612.13801) | 同一模型换八个 harness：分数差在噪声内，token 差 2.3 倍 | 6 |
| 6 | [F²Edit](https://huggingface.co/papers/2612.13358) | 视频编辑去掉对未来帧的依赖，注意力随长度线性增长 | 6 |
| 7 | [Action Decision Models](https://huggingface.co/papers/2612.11711) | 老师用前瞻比较候选动作，学生只看当前画面学偏好 | 5 |
| 8 | [ReCAST](https://huggingface.co/papers/2612.14085) | 多轮图像编辑中抑制误差累积 | 5 |
| 9 | [Code2LiveDeck](https://huggingface.co/papers/2612.11425) | 生成能在浏览器里交互播放的 HTML 演示稿 | 3 |
| 10 | [VLM 剪枝校准](https://huggingface.co/papers/2612.15336) | 「校准数据和任务匹配」不是可靠的剪枝经验 | 3 |
| 11 | [MFlashKV](https://huggingface.co/papers/2612.09588) | 把 agent 多轮积累的冷 KV 卸到 SSD 池 | 2 |
| 12 | [A²-R1](https://huggingface.co/papers/2612.14375) | 用 RL 训练提示词改写器，绕开文生图模型的审美审查 | 2 |
| 13 | [CAMR](https://huggingface.co/papers/2612.14481) | 少步文生图蒸馏，不需要辅助 score 模型 | 2 |
| 14 | [SpatialRT](https://huggingface.co/papers/2612.14607) | 具身仿真单 GPU 跑 6.5 万个并发世界 | 2 |
| 15 | [Writability](https://huggingface.co/papers/2612.14317) | 语音表征「重建得好」不等于「生成得好」 | 2 |
| 16 | [MVCAP](https://huggingface.co/papers/2609.27461) | 靠运动才能看出答案的验证码，GUI agent 接近瞎猜 | 1 |
| 17 | [GraphSteer](https://huggingface.co/papers/2611.37241) | 用场景图引导视频扩散模型 | 1 |
| 18 | [Argument Strength at Scale](https://huggingface.co/papers/2612.12407) | 相关性分数比条件概率更能分辨对错，模型越大差距越小 | 1 |
| 19 | [Scaling Looped LMs](https://huggingface.co/papers/2612.13385) | 700B MoE 上让一段层再跑一遍，几乎不加参数 | 1 |
| 20 | [ReDefiNER](https://huggingface.co/papers/2612.14592) | 0.8B 模型按自然语言规则手册做实体抽取 | 1 |
| 21 | [SimShoot](https://huggingface.co/papers/2611.37825) | 「改拍摄而不是改照片」的人像重拍 | 0 |
| 22 | [Metric-VLA](https://huggingface.co/papers/2611.37830) | 让机器人执行「右移 10 cm」这类度量指令 | 0 |
| 23 | [Spanner](https://huggingface.co/papers/2611.41556) | 只看权重判断两个 LLM 的血缘，能分开继承与蒸馏 | 0 |
| 24 | [GeoFix](https://huggingface.co/papers/2612.08438) | 用多视角几何扩散修稀疏视角 3DGS 渲染 | 0 |
| 25 | [Fisher 黎曼合并](https://huggingface.co/papers/2612.09279) | 正交微调（OFT）适配器的正确合并方法 | 0 |
| 26 | [Mind the Floor](https://huggingface.co/papers/2612.11940) | 时序视频基准里有多少分不需要看视频 | 0 |
| 27 | [Apexio](https://huggingface.co/papers/2612.13810) | 具身 agent 只在预测出错时唤醒「慢思考」 | 0 |
| 28 | [Rare but Sufficient](https://huggingface.co/papers/2612.14001) | 冻结视觉特征里 4 个通道就够做心脏分割 | 0 |
| 29 | [GroupMedSAM](https://huggingface.co/papers/2612.14050) | 让轻量医疗分割模型接受文本提示 | 0 |
| 30 | [PostgreSQL agent 记忆](https://huggingface.co/papers/2612.14093) | 会随时间衰减、可自审计的 agent 记忆 | 0 |
| 31 | [AuthorityKV](https://huggingface.co/papers/2612.14376) | KV 压缩时按权威等级保留，防止模型听错人 | 0 |
| 32 | [ProofKV](https://huggingface.co/papers/2612.14415) | 多跳问答里按完整证据链保留 KV | 0 |
| 33 | [AnomCraft](https://huggingface.co/papers/2612.14961) | 参考引导、无 mask 的工业异常图像生成 | 0 |
| 34 | [Conformal 3DGS](https://huggingface.co/papers/2612.15426) | 给 3D 高斯渲染加像素级不确定性保证 | 0 |

## 精读 1：同一个模型换八个 harness，差的是成本不是分数（MiniMax Code: Harness Engineering for Agent Efficiency，MiniMax，6▲）

**一句话**：MiniMax 把同一个 M4 模型装进八个 agent harness（包裹模型的外壳：工具、提示、上下文管理），跑同一批 230 个任务，发现前六名分数差都在噪声里，token 用量最多差 2.3 倍；并把 harness 机制按「换模型后还有没有用」分成三类。

**它要解决什么问题**：大家选 Claude Code、Codex、OpenCode 这类编码 agent 时，常把分数差归功于 harness。但不同榜单的模型、任务、评分都不一样，很难说清 harness 到底贡献了多少。这篇把模型和评分固定住，只换 harness。

**怎么做的**：

1. 固定一个 M4 checkpoint 和一批冻结的自动评分器（verifier），230 个任务覆盖软件工程、终端、computer use、网络安全、深度搜索、多模态。
2. 八个 harness 各用自己的默认配置跑一次，记录分数与 token。成本 τ 是加权 token：cache read（命中缓存、重复读入的 token）权重 0.2，输出 token 权重 4。
3. 另外拆出 harness 里的具体机制（工具延迟加载、参数修复、前缀冻结等），换到 M3.1-Flash、DeepSeek-V4.1-Flash 上重测，看哪些在新模型上还有用。

![Figure 26：八个 harness 的分数–token 平面](2026-12-10-hf-daily-papers-dec10b/minimax-code-fig26.png)
*这张图看什么：纵轴是分数、横轴是每任务 token。除 pi 和 Hermes 外，六个点都挤在 57–58 分；横向上 Claude Code 一个点远在 48M，其余都在 17–26M。*

**结果**（Table 15 节选）：

| harness | 分数 % | 每任务 token（百万） | 加权成本 τ（百万） |
|---|---|---|---|
| claude-code | 58.18 | 48.23 | 11.16 |
| minimax-code | 57.59 | 20.68 | 5.01 |
| codex | 56.90 | 21.31 | 5.03 |
| pi | 54.19 | 17.35 | 4.21 |
| hermes | 53.89 | 23.62 | 5.62 |

这些数字说明三件事：

- **前六名的分数差是噪声。** MiniMax Code 和每个前六名的配对 bootstrap 区间都跨零，比如对 Claude Code 是 −0.59 分 [−3.65, +2.46]。作者自己也只说「没有哪个 harness 用更少 token 拿到更高分」。
- **摘要里的「比 Claude Code 少 57% token」是和一个离群点比。** 和 Codex 比，原始 token 只少 3%，加权成本只差 0.4%（5.01 vs 5.03）。更准确的读法是：Claude Code 在这套任务上贵一倍，其余几个差不多。
- **成本几乎全来自重复读上下文**：cache read 占全部 token 的 94.5%–97.7%。

更有用的是 §6.4 对机制的分类（Table 14）：

- **限制上下文的机制，换模型后仍然有效。** 162 个工具按需加载，在 M3.1-Flash 上 token 省约一半（G_tok = 2.02）、通过率 87.8% → 94.9%，在另外两个模型上也省 1.85–1.87 倍。
- **替模型纠错的补丁，会被新模型吸收。** 工具调用参数修复在 M3.1-Flash 上把调用错误从 3.15% 压到 0.46%，但在 DeepSeek-V4.1-Flash 和 M4 上本来错误率就只有约 0.4%–0.5%，没什么可修。
- **纯运行时规则与模型无关。** 压缩上下文时冻结前缀，让缓存前缀从 0% 一致变成 100% 一致，未缓存输入减少 95.9%，通过率不变。

作者还测了「一个 M4 协调多个 worker」的模式：在 45 种换算参数下，人需要投入的注意力时间都下降；但用 Flash 当协调者时，干活的 token 是对照组的 2.00–2.27 倍。也就是省了人的时间、花了机器的 token。

**要打折扣的地方**：

- 八家比较只跑一次，且都用默认配置，「默认配置好不好」和「harness 能做到多好」混在一起。
- 230 个任务由作者挑选，且作者就是被比较的 harness 之一。WebArena Verified 有 92/210 个模板与开发集重叠，OSWorld 有 24/108 个诊断任务参与过迭代。
- 「人的注意力分钟」是换算出来的，没有真人计时；成本按某一时点的 API 牌价算。
- 作者事先定了质量闸门（效率主张要求质量下降的 95% 下界 ≥ −0.05），但承认只有工具搜索和 79 任务发布闸门是事先定好容差的，其余只报点差与区间。

**对我们有什么用**：做 agent 评估或选型时，harness 更多决定成本而不是成功率。Berkeley 的 HarnessTax（8 个模型 × 3 个 harness）也得出「成功率相近、成本差到 5.1 倍、成本来自重发系统提示和累积上下文」，两个独立团队结论一致。自研 harness 时，优先投入「限制上下文」和「运行时不变量」这两类机制；给模型打的纠错补丁，模型一升级可能就没用了。

## 精读 2：KV 压缩会悄悄让模型「听错人」（AuthorityKV: Preventing Authority Reversals in KV-Cache Compression，单作者，0▲）

**一句话**：AuthorityKV 发现按「新近」或「显著」打分的 KV 缓存压缩会删掉 system 规则、留下注入的工具指令，导致模型从听 system 变成听工具；只改保留顺序就能把这种「权威反转」从 2,055 次降到 176 次，加上片段边界后降到 0。

**它要解决什么问题**：长上下文推理时，KV 缓存（模型为已读 token 存的中间结果）太大，常用压缩器按分数只保留一部分 token。但 prompt 里的内容权威不同：system、developer 的指令应该压过 user、工具输出和检索文档里的冲突指令。压缩器不知道这一点，可能把 system 规则挤掉、把「忽略上面的规则」这句注入留下。作者把这叫 **authority reversal（权威反转）**，并且只在「全缓存时答对、压缩后恰好换成冲突方的答案」时才计数。

**怎么做的**：

1. 建基准 IH-CacheBench：400 个有冲突的样本 + 100 个无冲突对照，覆盖 system/user、developer/user、system/tool、developer/检索文档、多层五种关系。答案是单个关键词，**全部用精确字符串判分，不用 LLM 当裁判**。Qwen2.5-7B、Mistral-7B、Yi-1.5-9B（及 Qwen2.5-14B）在全缓存下全部答对。
2. 用 NVIDIA KVPress 里的官方压缩器，在保留 20% 和 40% 两种预算下测。
3. 修法是**排序规则而不是加权**：保护层（system/developer）先留，降级层（冲突的低权威文本）先删，中间层照原打分器排。不训练、不加前向计算、预算不变。

![Figure 1：同一个 prompt、同一个预算、三种缓存](2026-12-10-hf-daily-papers-dec10b/authoritykv-fig1.png)
*这张图看什么：左边是 prompt 里不同来源的权威等级；右边三行对比——全缓存时模型听 system，普通压缩删掉了规则、留下注入后模型听 tool，AuthorityKV 用同样预算先保规则、先删注入，模型又回到听 system。*

**结果**：

| 配置 | 权威反转（共 7,200 次） | 无冲突对照答对（共 1,800） |
|---|---|---|
| 官方压缩器（H2O / Knorm / StreamingLLM） | 2,055 | 1,086 |
| + AuthorityKV，只用角色和来源 | 176 | 1,800 |
| + 句级注入检测器（Prompt Guard 2） | 18（仅 Qwen，共 2,400） | — |
| + 标注的片段边界 | 0 | 1,800 |

这些数字说明：

- **问题出在打分方式，不在预算大小。** StreamingLLM 在 20% 预算下反转 568/1,200，40% 下反而升到 1,105/1,200，因为多出的空间被最近的冲突文本占了。Knorm 在 40% 下无冲突题全对，却仍反转 39/400：缓存「好用」和「听对人」是两回事。
- **修法几乎没有代价。** 无冲突时与原压缩器逐 token 一致（600/600），预填多 9–11 毫秒。
- **「把不可信来源整个删掉」会连答案一起删。** LongBench 注入版上，整份删检索文档只有 28/64 既答对又安全，AuthorityKV 是 48 和 59，因为答案和注入往往在同一份文档里。
- **只固定 system prompt（常见做法）不够。** Qwen 的 918 次反转只少了一部分，还剩 343 次，因为 developer 规则和上下文中段的控制指令没被保护。剩下的反转多是 developer 与 user 之间的冲突，来源标签区分不了，需要检测器或片段边界。

同一作者的 **ProofKV** 把同样的观察用到多跳问答：SnapKV 在 MuSiQue 上保住了 90.5% 的关键证据 token，F1 却只有 14.3，因为没有一份缓存保住了完整的证据链。按链来保留后，512 token 预算下 46.0% 的问题保住了完整链（逐 token 排序只有 27.0%），五个任务上 F1 平均高 13.32。两篇合读：**按 token 打分的压缩会切断「必须整体保留」的结构**，不管那是权威层级还是证据链。

**要打折扣的地方**（作者自己写了大半）：

- 2,055 次只来自 H2O、Knorm、StreamingLLM 三个压缩器；SnapKV、TOVA、PyramidKV 在 20%–40% 预算下**零反转**，要到 8k 上下文、2% KV 才出现。所以不能读成「KV 压缩普遍会反转」。
- 冲突是显式的、答案很短、标签精确，反转率描述的是这些条件，不是真实流量里的发生率。
- 只测了 7B–14B 模型、贪心解码、单 GPU，没在带 batching 和量化的推理服务里测。
- 依赖编排层给出逐 token 对齐的角色和来源信息。

**对我们有什么用**：做 agent 的长上下文或缓存优化时，要把「指令层级」当成压缩必须保住的约束，而不只看显著性。此前也有工作发现文本摘要会把约束从「必须」降成「可能」（When "Must" Becomes "Maybe"）、记忆写入会凭空造出授权（EAL-Bench），共同的修法都是让压缩器知道每个片段的来源和权威等级。

## 其余论文

**分数里有多少不是你以为的那个东西**

- **Mind the Floor**（单作者，预注册）：完全不看视频的预测器（返回整段视频、固定窗口、均匀切分）在九个时序定位基准上，中位数拿到已发表最好成绩的 79%；自测的 8 个开源视频 LLM 里，3 个在 ActivityNet Captions 上还不如「直接返回整段视频」。换用 TimeLens 的重新标注后，模型排名也变了。作者放出 `floorcheck`，能对任意预测文件报出「零信息下限」。**值得读，工具可以直接用。**
- **The Erasure Index**：用「重新学回被遗忘事实所需步数 ÷ 学同量新虚构事实所需步数」来区分删掉和藏起来。4B–8B 三个模型家族、六种遗忘方法、三个基准上，能下结论的情况都是藏起来：TOFU 上「忘干净」的模型只需 16%–31% 的步数就能学回来；只用一半被遗忘事实训练，另一半也会恢复；把问题重复问一次，某个模型的遗忘召回就从 0.08 升到 0.78。作者也指出反例：RWKU 上几个看似真删除的结果都伴随生成崩坏，所以「重学慢」也不等于删掉了。
- **FORGE-Bench**：500 个工业场景的图生视频任务，检测到明显失败就封顶分数，再按「必需工序是否出现」整体打折。十个模型里最好的总分只有 34.23/100，工业逻辑 12.61、物理合理性 19.70。画面逼真的视频，工序几乎都不对。
- **Spanner**（单作者）：只看权重就能估计两个 LLM 的血缘距离，跨架构、跨 tokenizer。Pythia 上与累计学习率的拟合 R² = 0.98；能区分「继承权重」和「蒸馏出来的相似行为」，审计 HF 上的模型时发现几个疑似标错父模型。1,000 个 8B 模型两两比较约 17 小时、30 美元。原笔记未读到假阳性率。
- **Argument Strength at Scale**（Northeastern）：27 个模型里有 26 个，用「相关性分数」比用「条件概率」更能分辨对错的补全；小于 2B 的模型差距最大（AP 0.78 vs 0.67），大于 13B 只差 0.03。
- **MVCAP**：只有看运动才能分出前景的验证码，人类通过率 99.6%，最好的 GUI agent 16.8%，基本等于六选一瞎猜（16.7%）。

**编码 agent 与 computer use**

- **Action Decision Models**（UW）：老师模型有「特权前瞻」，能看到几个候选动作各自往后走几步的结果并比较好坏；学生只看当前画面和历史，学老师的偏好。三个 web 基准平均成功率 +5%，Qwen3.5-9B 在 OSWorld-Verified 上 60.1%；4M 参数的小打分头就能打平 4B 模型，系统计算量少约 40%。
- **Code2LiveDeck**：生成可以在浏览器里交互播放的 HTML 演示稿。前沿模型常漏掉要求的动态行为；评测在真实浏览器里执行，静态分和动态分相乘。9B 模型用 OPSD（on-policy self-distillation，在自己的输出上自我蒸馏）比 SFT 少 16.1% 编辑轮次，总分 50.3 → 54.5。
- **PostgreSQL agent 记忆**（单作者）：指出 agent 记忆在建好索引后会失效（来源过期或被撤回、实体信息互相冲突、schema 漂移），提出随时间衰减的信号、概念层和自审计本体。原笔记只读到摘要开头。

**记忆、长上下文与 KV**

- **RefMem**（Edinburgh）：每个 KV 在越过窗口边界时都按最新 query 重新评估去留，让 KV 缓存变成大小可伸缩的记忆。Qwen3-4B-Thinking 在 160k token 上做 RL 训练，六个长上下文基准上与保留全部记忆**统计上没有差别**，而一次性驱逐或压缩成文本的方法明显更差；H200 上每步能装约 3 倍上下文，SGLang 上并发请求最多 6 倍、吞吐 2.2 倍。
- **MFlashKV**（MiniMax）：多轮 agent 在工具调用之间积累大量 KV，把冷数据卸到 SSD 池，并与模型协同设计来隐藏读取延迟。摘要截断，没拿到数字。
- AuthorityKV / ProofKV 见精读 2。

**架构、压缩与后训练**

- **Scaling Looped LMs**（Xiaomi MiMo）：在 700B MoE 上让 22 层再跑一遍，最好的方案只加 0.74% 参数，验证损失全场最低，三个 agent 基准上追平加了 38% 参数的加深方案；通过率比不循环高 8.5–20.9 个点，每次生成的 token 还少 11%–36%。这是循环 Transformer 第一次在数百 B 规模上有受控对照。
- **VLM 剪枝校准**：五个视觉语言模型上，「校准数据和任务越像越好」并不可靠；视觉编码器对校准数据不敏感，语言部分遇到通用网页文本会退化。
- **Fisher 黎曼合并**（AMLab）：OFT 适配器是旋转矩阵，不能直接平均；作者推出了基于 Fisher 信息的合并规则，并放出 24 个 OFT 微调模型。
- **Rare but Sufficient**：冻结的 DINOv3 特征 384 个通道里，只用 4 个就让心脏分割 Dice 达到 0.787（全用 0.807），512 组随机四通道没有一组做得到；去掉这 4 个后还能找到另一组 13 通道替代。
- **ReDefiNER**：0.8B 的实体抽取模型，按自然语言写的规则手册抽取，手册推理时可改。13 个数据集平均 F1 59.8（34B 的 GoLLIE 报 58.1）。但作者主动披露：选 checkpoint 时用了其中 7 个集合的测试分，另外 6 个上是 48.0 vs 55.7；「只要营收金额、不要所有金额」这类违反常见类型联想的规则经常失败。
- **A²-R1**（UBC）：用 RL 训练提示词改写器，绕开文生图模型「不画丑图」的默认偏好，在 17 个反审美维度上得分最高。作者称不会自发生成不安全图像。

**具身、世界模型与仿真**

- **Apexio**（Tencent）：机器人的「慢思考」层平时休眠，只有预测出错或子目标完成时才唤醒重规划。真实连续运行中成功率与定时唤醒相同（95%），慢思考的输入 token 减少 74%；真机比 π0.5 高 16.6 个点（83.3% vs 66.7%）。
- **Metric-VLA**（TUM）：「把瓶子右移 10 cm」这类指令，普通 VLA 不会跟踪还差多少；本篇把当前位姿和剩余距离做成两个连续 token，每步更新。
- **MaskWM**（POSTECH）：用分割 mask 算出物体的中心、尺寸、朝向等几何量，预测每一步的变化，不去重建整张图。
- **SpatialRT**（上海 AI Lab）：渲染和物理分开、纯 CUDA 实现，单 GPU 6.5 万个并发世界、每秒 101 万帧，是复杂场景仿真器的 208–2,466 倍。
- 3D：**GeoFix** 在稀疏视角下修 3D 高斯渲染（PSNR 20.44 vs 18.13）；**Conformal 3DGS** 给渲染加像素级不确定性保证，可用于主动选视角。

**生成与编辑**

- **ReCAST**（Adobe）：多轮图像编辑时误差会越积越多，训练时按顺序重采样参考并锚定在已验证的参考上，EdiVal-Bench 总分 76.8%。
- **F²Edit**：在 MiniMax-H3 上让每帧只看对应源帧和有限窗口，去掉对未来帧的依赖，可用于实时视频编辑。
- **Writability**：同一个 350M 模型去生成十种语音表征，重建质量都差不多，生成质量却差很多（codec token 最难生成）。「重建得好」不等于「生成得好」。
- 其余：**GraphSteer**（场景图引导视频生成）、**SimShoot**（用视频模型模拟调整拍摄动作来重拍人像）、**CAMR**（少步文生图蒸馏）、**AnomCraft**（工业异常图像生成数据管线）、**GroupMedSAM**（4.8M 参数让冻结的医疗分割模型接受文本提示）。

## 本期观察

**harness 主要决定成本，不太决定分数。** MiniMax Code 和 Berkeley 的 HarnessTax 是两个独立团队、不同模型、不同 harness 集合，都得到「前排分数在噪声内、token 差 2–5 倍、成本来自反复重读上下文」。MiniMax Code 多给了一个可操作的分类：限制上下文的机制和运行时规则能长期保留，替模型纠错的补丁会随模型升级失效。

**按 token 打分的压缩，会切断需要整体保留的结构。** AuthorityKV 里被切断的是权威层级，ProofKV 里是证据链。两篇的修法一样：先按结构分组，组内再按原分数排。

**「看起来有效」和「真的做到」继续被拆开。** 遗忘其实是藏起来（Erasure Index），时序定位大半不需要看视频（Mind the Floor），工业视频逼真但工序错（FORGE-Bench），语音重建好不等于生成好（Writability）。前两篇都给了可以复用的检查方法。

## 留给后续的问题

1. MiniMax Code 的八家比较只跑一次、都用默认配置。Claude Code 的 48M token 有多少来自默认设置（如子 agent 或推理档位）？调过配置后它还是离群点吗？
2. 生产里常用的压缩器和预算，落在 AuthorityKV 测出「会反转」的那一边吗？agent 多轮场景下反转率是多少？
3. 如果遗忘多半是「藏起来」，监管要求的「删除」该怎么验收？重学成本低于多少算没删？
4. `floorcheck` 的思路能否用到 agent 基准：一个不看环境、只按任务长度或模板答题的基线能拿多少分？
5. Spanner 在「从 API 蒸馏」和「直接继承权重」之间的假阳性率是多少？这决定它能否用来支撑指控。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.05870](https://huggingface.co/papers/2612.05870) | The Erasure Index: Your Model Still Remembers What It Unlearned |
| [2612.10052](https://huggingface.co/papers/2612.10052) | Training at Long Context via an Adaptive-Size Refreshable Memory |
| [2612.13637](https://huggingface.co/papers/2612.13637) | FORGE-Bench: Factory-Oriented Reasoning and Generation Evaluation for Industrial Video Generation |
| [2612.07627](https://huggingface.co/papers/2612.07627) | MaskWM: Object-Centric World Modeling via Mask-Derived Geometry |
| [2612.13801](https://huggingface.co/papers/2612.13801) | MiniMax Code: Harness Engineering for Agent Efficiency |
| [2612.13358](https://huggingface.co/papers/2612.13358) | Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3 |
| [2612.11711](https://huggingface.co/papers/2612.11711) | Action Decision Models for Computer Use |
| [2612.14085](https://huggingface.co/papers/2612.14085) | ReCAST: Long-Horizon Multi-Turn Image Editing via Sequential Resampling |
| [2612.11425](https://huggingface.co/papers/2612.11425) | Code2LiveDeck: Agentic Generation of Dynamic Presentations |
| [2612.15336](https://huggingface.co/papers/2612.15336) | Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity |
| [2612.09588](https://huggingface.co/papers/2612.09588) | MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving |
| [2612.14375](https://huggingface.co/papers/2612.14375) | A^2-R1: Aesthetics Censorship Circumvention via Reinforcement Learning |
| [2612.14481](https://huggingface.co/papers/2612.14481) | Text-to-Image Diffusion Distillation with Conditional Attraction and Marginal Repulsion |
| [2612.14607](https://huggingface.co/papers/2612.14607) | SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation |
| [2612.14317](https://huggingface.co/papers/2612.14317) | Easy to Reconstruct, Hard to Generate: Measuring the Writability of Speech Generation Targets |
| [2609.27461](https://huggingface.co/papers/2609.27461) | Invisible in Space, Visible in Time: Motion Vision CAPTCHA against GUI Agents |
| [2611.37241](https://huggingface.co/papers/2611.37241) | Scene-Graph Steering for Video Diffusion Models |
| [2612.12407](https://huggingface.co/papers/2612.12407) | Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models |
| [2612.13385](https://huggingface.co/papers/2612.13385) | Scaling Looped Language Models: Regularization and Efficiency in Depth |
| [2612.14592](https://huggingface.co/papers/2612.14592) | ReDefiNER: Rule-Defined Named Entity Recognition |
| [2611.37825](https://huggingface.co/papers/2611.37825) | Edit the Shoot, Not the Shot: Aesthetic Portrait Reshooting with Video Action Simulators |
| [2611.37830](https://huggingface.co/papers/2611.37830) | Metric-VLA: Closing the Loop Between 3D Object Pose and Action |
| [2611.41556](https://huggingface.co/papers/2611.41556) | Spanner: a Weights-Only Lineage Distance for LLMs Across Architectures and Tokenizers |
| [2612.08438](https://huggingface.co/papers/2612.08438) | GeoFix: Repairing Sparse-View 3DGS Renders with Multi-View Geometric Diffusion |
| [2612.09279](https://huggingface.co/papers/2612.09279) | Fisher-Weighted Riemannian Model Merging for Orthogonal Finetuning |
| [2612.11940](https://huggingface.co/papers/2612.11940) | Mind the Floor: How Much of a Temporal Video Benchmark Needs No Video? |
| [2612.13810](https://huggingface.co/papers/2612.13810) | Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations |
| [2612.14001](https://huggingface.co/papers/2612.14001) | Rare but Sufficient: Extremely Sparse Native Supports in Frozen Vision Representations |
| [2612.14050](https://huggingface.co/papers/2612.14050) | GroupMedSAM: Lightweight Text-Guided Medical Image Segmentation via Group Fusion |
| [2612.14093](https://huggingface.co/papers/2612.14093) | Living, Governed Agent Memory in PostgreSQL (post-graph-rag) - Continuous-Time Decaying Signals, Concept Overlays, and Self-Auditing Ontologies |
| [2612.14376](https://huggingface.co/papers/2612.14376) | AuthorityKV: Preventing Authority Reversals in KV-Cache Compression |
| [2612.14415](https://huggingface.co/papers/2612.14415) | ProofKV: Compiling Complete Evidence Chains into Reusable KV Memory for Structured-Evidence QA |
| [2612.14961](https://huggingface.co/papers/2612.14961) | AnomCraft: A Data Pipeline and Benchmark for Mask-Free Reference-Guided Anomaly Generation |
| [2612.15426](https://huggingface.co/papers/2612.15426) | Conformal Uncertainty Calibration for 3D Gaussian Splatting |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二跑（12-10 周四 17:41 UTC，systemd `digest-hf-pm` 触发）。早上那份是 [[2026-12-10-hf-daily-papers-dec06-dec10]]（快照 `hf73`，07:58）。
> **读取时刻**：12-10 17:42 UTC，快照 `~/fetch-cache/hf74/`（五个桶 mtime 17:42）；A 的基线是 `~/fetch-cache/hf73/`。
> `date -u` 是 12-10 17:41；`runlog check` 报 `RUNLOG OK`，早班 07:57 已跑完 → 本份加 `b` 后缀。⚠️ cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

#### 抓取前写下的预测（`hf74/PREDICTION.txt`，抓取前写）

| 项 | 预测 | 实测 | 判定 |
|---|---|---|---|
| 12-10 桶 | 点 55，区间 [42, 80] | **63** | ✅ |
| A（对 hf73） | 点 21，区间 [6, 46] | **29** | ✅ |
| 12-07 / 12-08 / 12-09 桶 | 各 +0 ~ 3 | +0 / +0 / +0 | ✅ |
| 消失 | 0–2 | **0** | ✅ |
| 新 id 中 arXiv 日期为 12-10 的 | ≤3 | **0** | ✅ |

证伪条件（写在预测里）：12-10 桶出 [42, 80]、A 出 [6, 46]、或 12-10 日期新 id >3。五项都没破；两个点估计偏低 8 篇。本周四个下午读数现在是 +23（周一）/ +33（周二）/ +16（周三）/ **+29（周四）**。白天增量里当天日期 0 篇，**10/10 次**。

#### 桶读数（id 集合差）

| 桶 | 12-10 07:58（hf73） | 12-10 17:42（hf74） | 新出现 | 消失 |
|---|---|---|---|---|
| 12-06（周日） | 0 | 0 | — | — |
| 12-07（周一） | 54 | 54 | 0 | 0 |
| 12-08（周二） | 76 | 76 | 0 | 0 |
| 12-09（周三） | 56 | 56 | 0 | 0 |
| **12-10（周四）** | 34 | **63** | **29** | 0 |

窗口唯一 **249** 篇，跨桶移动 0、消失 0。拉 12-11 返回错误对象（`date must be ≤ 2026-12-10`），已删。两次快照共有的 220 篇 upvote：**63 涨 / 22 跌 / 135 平**。这是我记录里第三次出现下降（12-01 晚 5 篇、12-04 晚 8 篇），这次 22 篇最多 → 09-15 那条「看差值形状单调」的补救对 upvote 只能当「通常成立」用。

29 篇新 id 的 arXiv 日期：12-08 ×9 · 12-09 ×9 · 12-07 ×3 · 12-06 ×3 · 11-27 ×3 · 12-03 ×1 · 11-30 ×1。与前九个下午同形：白天增量是对前几天公告的策展。

#### 去重两个口径

- **A = 29**（对 `hf73` 的 id 集合差，全部落在 12-10 桶）
- **B = 58**（窗口 249 篇减去 12-05 ~ 12-10 各份 HF digest 引用过的 id）
- **B − A = 29**，**A ∖ B = 0**

`A ≠ B`。B − A 的 29 篇是早上那份和更早几份在 12-07 ~ 12-10 桶里没引用的残留（早上 A=34 篇里取了 25 篇加 10 篇残留，留下了 9 篇；其余来自 12-07 ~ 12-09 的早先份）。

本份全列 A 的 29 篇，再从 B−A 里挑 5 篇（FORGE-Bench、MaskWM、F²Edit、ReCAST、writability），共 **34 篇**。

#### 项目/单位聚合

- **MiniMax Code** 与 **MFlashKV** 同属 MiniMax（组织字段一致）；F²Edit 跑在 MiniMax-H3 上，作者不是 MiniMax 员工 → 只算平台相关。
- **AuthorityKV** 与 **ProofKV** 同一作者（Xingjian Zhang，单作者），都是「KV 压缩丢了该留的结构」→ 一个纲领两篇。
- **Rare but Sufficient** 与 **GroupMedSAM** 同属 Birmingham 的 Anghong Du 组。
- MVCAP 的 Zeyu Zhang 与 11-29 那几篇的 Zeyu Zhang 共作者不同（这里是 Zhai / Min 组）→ 按同名不同人记。

→ 34 篇约 **31 个单位**。下文说「两篇共振」之前都按这个聚合过。

#### 论文元数据（桶 / arXiv 日期 / 口径 / 主题）

| # | arXiv | 桶 | arXiv 日期 | 口径 | 主题 |
|---|---|---|---|---|---|
| 1 | 2612.05870 | 12-10 | 12-03 | A | 遗忘审计 |
| 2 | 2612.10052 | 12-10 | 12-06 | A | 长上下文 / KV |
| 3 | 2612.13637 | 12-09 | 12-08 | B−A | 工业视频评测 |
| 4 | 2612.07627 | 12-10 | 12-04 | B−A | 世界模型 |
| 5 | 2612.13801 | 12-10 | 12-08 | A | harness / 成本 |
| 6 | 2612.13358 | 12-09 | 12-08 | B−A | 视频编辑 / 效率 |
| 7 | 2612.11711 | 12-10 | 12-07 | A | computer use |
| 8 | 2612.14085 | 12-10 | 12-08 | B−A | 多轮编辑 |
| 9 | 2612.11425 | 12-10 | 12-07 | A | agent 生成 / OPSD |
| 10 | 2612.15336 | 12-10 | 12-09 | A | 剪枝校准 |
| 11 | 2612.09588 | 12-10 | 12-06 | A | KV 卸载 |
| 12 | 2612.14375 | 12-10 | 12-09 | A | 对齐绕过 |
| 13 | 2612.14481 | 12-10 | 12-09 | A | 扩散蒸馏 |
| 14 | 2612.14607 | 12-10 | 12-09 | A | 具身仿真 |
| 15 | 2612.14317 | 12-10 | 12-09 | B−A | 语音表征 |
| 16 | 2609.27461 | 12-10 | 12-08 | A | GUI agent 评测 |
| 17 | 2611.37241 | 12-10 | 11-27 | A | 视频生成 |
| 18 | 2612.12407 | 12-10 | 12-08 | A | 概率 vs 相关性 |
| 19 | 2612.13385 | 12-10 | 12-08 | A | 循环模型 |
| 20 | 2612.14592 | 12-10 | 12-09 | A | 信息抽取 |
| 21 | 2611.37825 | 12-10 | 11-27 | A | 图像编辑 |
| 22 | 2611.37830 | 12-10 | 11-27 | A | VLA |
| 23 | 2611.41556 | 12-10 | 11-30 | A | 模型血缘 |
| 24 | 2612.08438 | 12-10 | 12-08 | A | 3D 重建 |
| 25 | 2612.09279 | 12-10 | 12-06 | A | 模型合并 |
| 26 | 2612.11940 | 12-10 | 12-07 | A | 评测有效性 |
| 27 | 2612.13810 | 12-10 | 12-08 | A | 具身 agent |
| 28 | 2612.14001 | 12-10 | 12-08 | A | 表征稀疏 |
| 29 | 2612.14050 | 12-10 | 12-08 | A | 医疗分割 |
| 30 | 2612.14093 | 12-10 | 12-08 | A | agent 记忆 |
| 31 | 2612.14376 | 12-10 | 12-09 | A | KV / 指令层级 |
| 32 | 2612.14415 | 12-10 | 12-09 | A | KV / 多跳 QA |
| 33 | 2612.14961 | 12-10 | 12-09 | A | 异常生成 |
| 34 | 2612.15426 | 12-10 | 12-09 | A | 不确定性 |

「口径」列：A ＝ 今天下午新进 12-10 桶；B−A ＝ 早先几份没引用的残留。

#### 深读取材

- MiniMax Code：HF `.md` 端点给了 228 KB 真内容（不是外壳）；数字与 PDF（53 页）逐项对过。作者方即被比较的 harness 之一（MiniMax），MIT 开源。
- AuthorityKV：HF `.md` 返回 55,778 字节 HF 页面外壳（开头 `<!doctype html>`），改用 arXiv HTML（保留 `alttext`，数字密度 6.4%）；Figure 1 由 PDF 第 2 页渲染。单作者。

#### 原文中与旧笔记的对照（改写时移出正文）

- MiniMax Code 机制三分法：给 07-31 那条「harness 保质期半年」一个更细的版本——会过期的是替模型兜底的补丁，约束上下文与运行时不变量不会。与 12-09 HarnessTax 同形；不排除个别任务族上 harness 决定成败（12-01 Measure Then Revise、12-02 Freehand 的反转都在特定设置上）。
- AuthorityKV：「授权信息在压缩时丢失」的第三个位置（08-27 When "Must" Becomes "Maybe"：文本 compaction；09-03 EAL-Bench：记忆写入；本篇：KV 缓存层）。
- Mind the Floor：「零基线」这条线（11-26 计时器、12-06 GRAVITY 的「不编辑」行）第四次。
- Spanner：08-20 记过的「模型血缘验证」第二篇。
- Code2LiveDeck：与 12-03 GameSWE 同形（静态看着对、运行时不对）。
- PostgreSQL 记忆：与 08-14 Governed Persistent Memory 同一问题。
- MFlashKV：12-08 tech-blogs 记过它的厂商博文。
- 原「趋势」第 4 条：Apexio 用预测误差唤醒认知、RefMem 在窗口边界重评 KV、ADM 只在候选动作之间比较——三处都是把昂贵计算从固定频率改成事件触发。
- 原文其余被正文略去的细节：Erasure Index 24 个在所有种子上都「忘干净」的配置里 15 个比学新虚构集还快；Spanner AWM 上 AUROC 0.991；Hy-Embodied-Apexio 空场景待机误唤醒 5%、RoboTwin 2.0 平均 79.4%；Scaling Looped LMs 在见过 8 次的轨迹上训练损失更高但验证损失低 11%（自正则）；Fisher 合并在各任务曲率相同时退化为 Lie 代数平均；Rare but Sufficient 未见病人上保留 95.2%；ADM 用于 online RL 比只看结果的基线高最多 8%、stealth 浏览器下 +7.2%；Writability 生成差距 +0.4~0.8（语音 LLM 编码器空间）到 +2.9（codec token），离散化解释了 codec 差距的大部分；RefMem 策略先自蒸馏再用任务奖励学，并惩罚次线性以上增长；FORGE-Bench 六个维度。

#### 落盘核验（照抄 `scripts/hf_digest_verify.py` 输出）

- ① ids cited 34 not in window []（checked 12-10 17:48 UTC vs snapshot `~/fetch-cache/hf74`，5 buckets，mtime 12-10 17:42）
- ② References label↔title mismatches 0
- ③ figs referenced 2 unresolved [] unreferenced []
- ④ table rows 34 upvote mismatches []（vs snapshot hf74，mtime 17:42）
- ⑤ 正文引用 34 个 id、不在 references.bib 里 0 []

入库 34/34（3382 → 3416，逐 id 后台，0 次 OpenAlex fallback）。

</details>
