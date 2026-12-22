# HF 每日论文 · 12 月 22 日下午：代码检索基准把对的答案判成错，电脑 agent 盯着旧屏幕点错

> 本份覆盖 12-22（周二）白天新进入 Hugging Face Daily Papers 的 27 篇论文。同日早上那份见 [[2026-12-22-hf-daily-papers-dec22]]。

## 今天看什么

- **代码检索基准把大量正确答案当成错误。** [Hidden Positives](https://huggingface.co/papers/2612.33656)（GigaCode 团队）抽查 6 个常用基准近 1.2 万对样本。被 GPT-5.4 判为相关的代码里，59%–93% 在原标注中算「不相关」，人工复核其中 93% 确实相关。换成统一的 LLM 裁判重标后，同一次微调从「变差 1–2 分」变成「变好约 5 分」。**最值得读。**
- **给电脑操作 agent 看屏幕历史，它会点到目标原来的位置。** [Clicking the Past](https://huggingface.co/papers/2612.33907)（微软）发现，从 3B 到 397B 的开源 VLM 都有这个问题，屏幕早已静止也一样。办法不用训练：先用历史判断「点哪个」，再只看当前屏幕决定「点哪里」。8B 模型在真实录屏上从 9% 回到 81%。
- **开源 agent 模型的完整后训练栈公开了。** [Intellect-4](https://huggingface.co/papers/2612.35428)（Prime Intellect）在 DeepSeek-V4-Flash 基座上做 SFT 加 9.5 天异步 RL，284B MoE。14 个 agent 基准里 13 个超过同基座的官方版本，并开源权重和训练框架。
- **coding agent 从零复刻真实 GUI 软件，最好的也只有 69 分。** [ProgramBench Pro](https://huggingface.co/papers/2612.33947) 给 agent 8 小时，只能当黑盒用 37 个成熟应用，然后自己重写一个。11 个前沿模型里 7 个最好成绩低于 35 分。
- **自动化实验室里，agent 做完了步骤，却没留下回答问题需要的观测。** [Measuring progress in embodied AI（LabAtlas）](https://huggingface.co/papers/2612.35038) 的 45 个仿真实验中，最强 agent 完成 26 个。动作都做对的试验里，仍有 30% 缺至少一项必需观测。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Keep Moving, Robot（AsyncRUA）](https://huggingface.co/papers/2612.35234) | VLM 控制机器人时边执行边预测下一条指令，动作不再停顿 | 37 |
| 2 | [Hidden Positives](https://huggingface.co/papers/2612.33656) | 代码检索基准漏标大量正确答案，统一 LLM 裁判重标后排名改变 | 36 |
| 3 | [Spatial Intelligence 综述](https://huggingface.co/papers/2612.31362) | 空间智能的表示、感知、推理与生成全景综述 | 28 |
| 4 | [ProgramBench Pro](https://huggingface.co/papers/2612.33947) | 黑盒复刻 37 个真实 GUI 应用，最好 69.1 分 | 15 |
| 5 | [RealQ-Bench](https://huggingface.co/papers/2612.34082) | 量子实验室 20 个工作流，从数据反推物理参数最弱 | 15 |
| 6 | [Intellect-4](https://huggingface.co/papers/2612.35428) | 284B MoE 开源 agent 模型，连同 RL 训练栈一起公开 | 15 |
| 7 | [Datum](https://huggingface.co/papers/2612.35146) | 用仿真器状态自动生成示范，4B 模型 SFT 追平 27B 的 RL | 14 |
| 8 | [SyncStream](https://huggingface.co/papers/2612.35477) | 4 步去噪流式生成同步双视角视频，首帧约 1 秒 | 12 |
| 9 | [Measuring progress in embodied AI（LabAtlas）](https://huggingface.co/papers/2612.35038) | 45 个物理仿真实验测具身 agent，最强完成 57.8% | 6 |
| 10 | [UniMixer-V2](https://huggingface.co/papers/2612.34300) | 推荐排序里把特征交叉和序列建模放进同一模块一起扩 | 5 |
| 11 | [SciDet-Bench](https://huggingface.co/papers/2612.35160) | 学术写作 AI 文本检测，27 个检测器只有 3 个召回过半 | 5 |
| 12 | [GameCrafter](https://huggingface.co/papers/2612.31544) | 多 agent 把一句话做成可玩的 Unreal 游戏世界 | 4 |
| 13 | [DNPMorph](https://huggingface.co/papers/2612.33102) | 直接优化噪声路径做扩散模型图像渐变 | 3 |
| 14 | [Clicking the Past](https://huggingface.co/papers/2612.33907) | 屏幕历史把点击拉向目标旧位置，两次调用解耦即可修复 | 3 |
| 15 | [Hy World 3](https://huggingface.co/papers/2612.34622) | 腾讯混元高分辨率、可编辑的大场景 3D 世界生成 | 3 |
| 16 | [Post-Hoc Repair of LoRA Drift（CCF）](https://huggingface.co/papers/2612.31817) | 一次前向算出闭式滤波器，修复 LoRA 微调的通用能力漂移 | 2 |
| 17 | [LiveAct](https://huggingface.co/papers/2612.32383) | 1082 小时语音训练的全双工语音 agent，说话与调工具解耦 | 2 |
| 18 | [Steerable Activation Nudge Decoding（SAND）](https://huggingface.co/papers/2612.35187) | 两份不思考草稿一致就直接答，不一致再开推理 | 2 |
| 19 | [Getting It Right, Under Constraint](https://huggingface.co/papers/2612.35267) | 禁用标准解法后数学题正确率大跌，提议者-作曲者 harness 补回 | 2 |
| 20 | [Large language models tailor political information](https://huggingface.co/papers/2612.29217) | 模型按用户立场挑事实，左右两组信息倾向差 37 个百分点 | 1 |
| 21 | [Flash4DGS](https://huggingface.co/papers/2612.30011) | 4D 高斯只在验证有效后才加外观容量，更快更小 | 1 |
| 22 | [ANCHOR Your Data](https://huggingface.co/papers/2612.32148) | 合成 RAG 数据要求答案只被正例段落支持，邻居段落都不行 | 1 |
| 23 | [DragAV](https://huggingface.co/papers/2612.34078) | 拖动轨迹同时控制视频运动与对应的声音时机 | 1 |
| 24 | [ITDRBench](https://huggingface.co/papers/2612.18871) | 身份入侵应急响应，429 次尝试只有 2 次全部合格 | 0 |
| 25 | [Don't Restart the Loop](https://huggingface.co/papers/2612.24815) | 循环扩散语言模型在去噪步之间传递隐藏状态 | 0 |
| 26 | [Anatomy of Embodied Agent Harnesses](https://huggingface.co/papers/2612.33998) | 具身 agent 运行时系统的综述与分析框架 | 0 |
| 27 | [OmegaLoop](https://huggingface.co/papers/2612.35519) | 让循环 Transformer 的循环深度成为可扩展、可加速的维度 | 0 |

## 精读 1：代码检索基准低估了模型（Hidden Positives，GigaCode 团队，36▲）

**一句话**：作者用 LLM 裁判审计 6 个代码检索基准，发现原标注漏掉了大部分正确答案。他们改用一个固定 LLM 裁判统一重标前 10 名结果，并用 LLM 监督的过滤器造出 1.93 亿对训练数据。训出的 0.5B 嵌入模型在新口径下超过所有到 8B 的开源对手。

**它要解决什么问题**：代码检索就是「用一句自然语言找到对应的代码片段」，是代码 RAG、仓库导航的底层能力。常见基准（CodeSearchNet、CoSQA 等）的做法是：每个查询只配一段「标准答案」代码，其余全算不相关。

问题在于，同一个需求往往有很多种正确写法。模型如果找到了另一段同样正确的实现，在这些基准上得零分。这类被误判成负例的正确答案，作者叫 **hidden positives（隐藏正例）**。另外，各基准对「相关」的定义也不一样：有的要求完全等价，有的给部分分。同一对查询和代码，在一个基准里算对，在另一个里算错。

**怎么做的**：

- **先量化漏标**：从 6 个基准随机抽 11,861 对（查询，代码），让 GPT-5.4 和 Qwen3-32B 分别判断是否相关。两个裁判的一致率 90.4%（Cohen's κ 0.67，κ 衡量扣除偶然一致后的一致程度）。再对「原标注说不相关、GPT-5.4 说相关」的全部 1,543 对做人工复核。
- **统一评测口径**：不用原标注。每个被测模型检索出前 10 名，全部交给 Claude-Opus-4.6 用同一个提示词判断相关与否，再算 MRR@10（第一个正确结果排名的倒数的平均）和 nDCG@10（考虑所有正确结果排位的得分）。
- **训练数据也做语义过滤**：从 Stack v2 的 14 种语言里，按「注释紧挨着函数」的规则抽出约 3 亿对候选。先让 Qwen3-32B 标 10 万对，训一个 1.5B 的交叉编码重排器（cross-encoder reranker，把查询和代码拼在一起打相关分）。再用它把 3 亿对筛到 1.93 亿对做对比学习预训练，并挖出 68 万个带「难负例」（看起来像、其实不对的代码）的查询做微调。
- 造数据的裁判（Qwen3-32B）和评测裁判（Claude-Opus-4.6）刻意分开，避免模型学会迎合同一个打分者。

![图 1：MegaCode 训练流水线](2026-12-22-hf-daily-papers-dec22b/megacode-pipeline.png)
*这张图看什么：三层分别是（A）用 LLM 标注 10 万对、训出重排器；（B）重排器把 3 亿对启发式候选筛成 1.93 亿对正例，训练基础嵌入模型；（C）基础模型从 1000 万函数里取前 10，重排器挑出正例和难负例，得到 68 万个查询做微调。火焰是可训练模块，雪花是冻结模块。*

**结果**：

| 指标 | 数值 | 含义 |
|---|---|---|
| GPT-5.4 判相关、原标注为负的比例 | 84.6%（各基准 58.9%–92.6%） | 大部分「对的答案」在原基准里不算分 |
| 上述 1,543 对的人工确认率 | 93.1%（1,437 对） | 漏标是真的，不是裁判乱判 |
| MegaCode 0.5B 微调版 vs Qwen3-Embedding-8B（新口径 MRR@10 平均） | 88.2 vs 85.9 | 小 16 倍的模型在新口径下更好 |
| MegaCode 7B 微调版 vs Qwen3-Embedding-8B（原标注 nDCG@10 平均） | 77.0 vs 78.7 | 换回原标注，排名就反过来 |
| 语义过滤 / 难负例微调 / 0.5B→7B 扩参（MRR@10 平均增益） | +1.7 / +2.5 / +2.3 | 数据质量的收益与扩大 14 倍参数相当 |

最能说明问题的是下面这张图。同一次难负例微调，原标注说它让模型平均变差 0.5–1.6 分，统一 LLM 裁判说它变好约 5 分。微调本来就是教模型分辨「像但不对」的代码。如果它学会了把另一段正确实现排到前面，原标注会把这当成错误扣分。

![图 2：难负例微调在两种标注下的增益方向相反](2026-12-22-hf-daily-papers-dec22b/megacode-ft-delta.png)
*这张图看什么：灰柱是原标注下微调前后 nDCG@10 的变化，全部为负；绿柱是统一 LLM 裁判下的变化，全部约 +5。两种口径用同一指标、同 5 个基准。图是本笔记按论文表 12 和表 14 的数字重画的。*

**要打折扣的地方**：

- **LLM 裁判本身没被验证为真值。** 人工复核只覆盖了「原标注负、GPT 判正」这一类。反方向（裁判漏判、误判）的错误率没有估计，换提示词会不会改变排名也没测。
- **新口径对作者的模型可能偏有利。** 造训练数据时用的也是 LLM 判相关（虽然是另一个模型）。模型学到的「相关」标准和评测裁判的标准天然更接近。
- **只评前 10 名。** 排在第 10 名以后的正确答案不会被发现，各模型的候选池也不同，不是在同一份完整标注上比较。
- 作者同时给出了原标注下的结果，在那个口径下 MegaCode 并不总是第一。

**对我们有什么用**：

- 我们做 RAG 或代码检索评测时，如果用「一问一答案」的基准，**分数低不一定是模型差**。上线前值得抽一两百条，看看被判错的前几名里有多少其实是对的。
- 「换口径后排名反转」提醒我们：选嵌入模型时，最好用自己业务的数据和统一裁判再比一次，不要只看公开榜单。
- 训练数据侧的做法可以直接借鉴：先用大模型标一小批，蒸馏成小重排器，再用小重排器筛大规模数据和挖难负例。成本可控，收益和扩大参数相当。

## 精读 2：电脑 agent 看了屏幕历史，就去点目标原来的位置（Clicking the Past，微软，3▲）

**一句话**：作者发现，给多模态模型喂一串屏幕截图时，它的点击会被拉向目标「以前在的位置」。这个现象在 3B 到 397B 的开源模型上普遍存在。解决办法不用训练：同一个模型调用两次，第一次看历史决定点哪个，第二次只看当前屏幕决定点哪里。

**它要解决什么问题**：电脑操作 agent（computer-use agent，CUA，看屏幕、点鼠标完成任务的模型）正从「一步一张截图」转向「连续看屏幕视频流」。连续画面的好处是能看到一闪而过的提示，比如某一行短暂亮起「紧急」标签。

但界面经常在动：新消息把列表往下推，表格重新排序。作者发现，把历史帧和当前帧一起给模型，它会点到目标移动前的位置。哪怕画面已经静止了 1.5 秒，哪怕提示词明确写了「点击最后一张图里的当前位置」也没用。直接丢掉历史又不行，因为有些目标只在历史帧里出现过标记。

**怎么做的**：

- **受控测试集**：录 300 段 Chromium 界面序列，每段 8 帧（2 帧/秒），目标控件在最后一帧前移动过，最后一帧静止。分两组：一组提示词直接写明目标名字（200 段，只看最后一帧就够）；另一组要求点「刚才闪过紧急标签的那个」（100 段，必须看历史）。
- **对照设计**：只给最后一帧（Single）；给全部 8 帧（Direct-8）；给 8 份最后一帧的拷贝（Final×8，图像 token 数和 Direct-8 一样）。第三种用来排除「只是图太多」的解释。
- **定位原因**：在冻结模型里屏蔽注意力，阻止当前帧和提示词的 token 去看历史帧的视觉 token。只在生成坐标时屏蔽，效果有限；在预填充（prefill，模型读入全部输入、生成之前的那一步）阶段屏蔽，才大幅恢复。说明旧位置信息在读入阶段就已经污染了当前帧的表示。
- **解耦定位（Decoupled Grounding）**：第一次调用给全部历史，只让模型说出目标的名字或简短描述，不要坐标。第二次全新调用，只给当前截图，加上原始指令和第一步给出的名字，输出坐标。两次是同一个冻结模型。

![图 1：「点到过去」的现象与解耦方法](2026-12-22-hf-daily-papers-dec22b/ctp-overview.png)
*这张图看什么：（a）（b）在真实 Gitea 里，两条新 issue 把 #11 往下推了两行，带历史的 Qwen3-VL-8B 点了旧位置，打开的是 #13。（c）解耦方法：第一遍看历史得出「Issue #11」，第二遍只看当前屏幕找到它。（d）167 段真实录屏上，8B 直接看 8 帧只有 9%，其中 53% 点在旧位置；解耦后 81%，接近三个闭源旗舰模型。*

![图 2：注意力屏蔽实验](2026-12-22-hf-daily-papers-dec22b/ctp-masking.png)
*这张图看什么：左图是写明目标名字的情况，深蓝柱（预填充阶段同时屏蔽视觉和文本两路）恢复最多，橙柱（只在生成坐标时屏蔽）恢复有限。右图是必须看历史的情况，单次调用里的任何屏蔽都失效，因为历史帧同时携带「点哪个」和「旧位置」两种信息；只有绿柱的两次调用能恢复到 90–97 分。*

**结果**：

| 场景 | 直接给 8 帧 | 解耦定位 | 含义 |
|---|---|---|---|
| 7 个开源模型，写明目标名字（/200） | 2–112（8B 只有 2，184 次点在旧位置） | 190–199 | 合计与只看最后一帧持平，历史帧是纯干扰 |
| 7 个开源模型，必须看历史（/100） | 0–16 | 90–97 | 700 对配对测试零退步 |
| 235B / 397B 开源模型，必须看历史（/64） | 8 / 30 | 64 / 64 | 模型变大解决不了 |
| 167 段真实桌面录屏，8B | 9% | 81% | 闭源旗舰直接看 8 帧为 83–88% |
| 真实 Gitea 等网页应用，8B 静止后任务（/48） | 0 | 48 | 错点会真实改动数据库 |

最说明问题的是「联合输出」实验：让 Qwen3-VL-8B 在同一个回复里先写目标名字、再写坐标。它 100 次里 100 次写对了名字，但只有 2 次点中了当前位置。模型**知道该点哪个，只是指错了地方**。

另一个对照：给 8 份最后一帧的拷贝，8B 还有 192/200，所以问题不是图像 token 太多，而是旧画面里的位置信息在起作用。

**要打折扣的地方**：

- 测的是离散的 2 帧/秒截图和「移动一次后静止」的界面，不是连续变化的真实视频流。闭源流式 agent 的内部架构作者看不到。
- 三个闭源旗舰（GPT-6.3 Astra、Gemini 4 Carbon、Claude Fable 5.2）在真实录屏上没有出现旧位置错点。这个问题目前主要是开源模型的问题。
- 解耦要多一次调用。本地部署时把历史帧缩成缩略图，总延迟反而比单次全分辨率低 18–65%；但用云端 API 会多一次往返。
- 多步任务里出现了新问题：关闭 issue 后再发同样的「关闭」指令，第二遍会去点「重新打开」，32 次里 12 次。作者提醒，多步执行前要先核对操作后的状态。

**对我们有什么用**：

- 搭建基于开源 VLM 的 GUI agent 时，**不要把多帧历史和当前帧拼在一次调用里让它出坐标**。把「识别目标」和「定位坐标」拆成两次调用，几乎零成本，收益巨大。
- 这个结论可以推广到其它「历史上下文里有过期空间信息」的任务，比如机器人或地图导航：历史决定意图，当前观测决定位置。
- 评测 GUI agent 时应专门放入「目标移动过」的用例，并在任务结束后核对真实状态（数据库、文件），不能只看最后一步点没点中。

## 其余论文

### Agent 模型与 agent 基准

- [Intellect-4](https://huggingface.co/papers/2612.35428)（Prime Intellect，15▲）：在 DeepSeek-V4-Flash 基座上做数据生成、SFT 和异步 RL（456 张 B200 跑 9.5 天、1,130 步），得到 284B MoE。模型在自家 harness 里以「递归语言模型」方式工作：在常驻 Python 内核里写代码调工具、超出窗口时压缩上下文、把子任务派给子 agent。14 个 agent 基准中 13 个超过同基座的官方后训练版本，权重和 prime-rl 等训练栈一并开源。
- [ProgramBench Pro](https://huggingface.co/papers/2612.33947)（15▲）：37 个成熟应用，涵盖全栈网页、桌面文档与媒体、终端界面。agent 只能当黑盒使用原软件，8 小时内独立重写，不给源码和功能清单。按完整使用场景评分，场景内所有检查点都过才得分。最好 69.1 分，11 个模型中 7 个低于 35；常见问题是漏掉复杂的行为变体、误判剩余时间和完成度。
- [RealQ-Bench](https://huggingface.co/papers/2612.34082)（15▲）：20 个量子实验室工作流，从把电路映射到量子比特网格，到从光谱估计激发能量。14 种模型-harness 组合平均 0.31 分，最好的 GPT-6.3 Astra + Codex 为 0.59。编译类任务能拿满分，但从实验数据反推物理参数的三类任务最好也只有 0.24。
- [ITDRBench](https://huggingface.co/papers/2612.18871)（Otori AI，0▲）：11 个模拟的企业身份入侵事件，agent 既要尽快阻止数据外泄，又不能弄坏正在服务的应用。429 次尝试只有 2 次通过全部检查。有的 agent 在数据已经流出后才止住，有的服务在提交时正常、后续负载下才失败。

### 具身与科学实验 agent

- [Keep Moving, Robot（AsyncRUA）](https://huggingface.co/papers/2612.35234)（新加坡国立大学，37▲）：VLM 直接输出机械臂末端指令时，每一步都要等模型解码，动作一顿一顿。AsyncRUA 让模型在机器人执行当前指令时就预测下一条，新观测到了再修正，修正时把预测当草稿做投机解码加速。LIBERO 系列上执行更快更平滑，成功率持平。
- [Datum](https://huggingface.co/papers/2612.35146)（香港大学，14▲）：直接对 Qwen3.5-4B 做在线 RL，1,952 次尝试只成功 4 次，无法起步。Datum 用仿真器内部状态写脚本自动生成示范，同时监督推理和动作，不需要人类示范或更强的老师。仅 SFT 就让 4B 模型在 LIBERO 上追平 27B 的 RL 模型（74.3% vs 74.4%），算力约为后者的 1/880；再加 RL 到 80.6%。
- [Measuring progress in embodied AI（LabAtlas）](https://huggingface.co/papers/2612.35038)（6▲）：45 个可复现的物理仿真实验，覆盖 8 个学科，测 8 个前沿 coding agent。最强完成 26 个（57.8%）。需要观测的实验里，物品操作和仪器控制全做对的试验中仍有 29.6% 缺少必需的观测数据。作者的结论是评测要同时看「做了哪些步骤」和「得到了哪些证据」。
- [Anatomy of Embodied Agent Harnesses](https://huggingface.co/papers/2612.33998)（0▲）：综述把连接基础模型与机器人底层控制的运行时系统称为「具身 agent harness」，按落地、连续性、经验三个缺口组织设计空间。

### 训练、推理与模型结构

- [Post-Hoc Repair of LoRA Drift（CCF）](https://huggingface.co/papers/2612.31817)（ETH Zürich，2▲）：让 agent 免梯度直接改权重，学不会新技能，但能修复 LoRA 微调后通用能力的漂移。作者发现多次独立运行收敛到同一个算子，把它写成闭式的对比协方差滤波（CCF）：一次前向得到领域和通用激活协方差，几分钟内在一张卡上算出滤波器。在安全对齐任务上把 HEx-PHI 合规率从 46.7% 恢复到 95.3%。
- [Steerable Activation Nudge Decoding（SAND）](https://huggingface.co/papers/2612.35187)（2▲）：测了 42 种「改权重或加引导向量」的配置，都无法让混合推理模型的不思考模式追上思考模式。于是改为：生成两份不思考的草稿，一份加「思考」引导；两份一致就直接回答，不一致才开推理。补回 87%–104% 的准确率差距，token 最多省 41%。
- [Getting It Right, Under Constraint](https://huggingface.co/papers/2612.35267)（2▲）：给数学题加约束，禁用参考解法、限制长度或禁用某个记号。仅禁用参考解法，gpt-5.5 在 OMNI-MATH 上从 62.5% 降到 37.0%，模型还会换个名字继续用被禁的方法。工具有帮助，百万美元奖励或威胁几乎没用；「小模型提思路、大模型成稿」的 harness 让 OLMo-2-32B 从 4.5% 升到 61.7%。
- [OmegaLoop](https://huggingface.co/papers/2612.35519)（百度，0▲）与 [Don't Restart the Loop](https://huggingface.co/papers/2612.24815)（0▲）：都研究循环 Transformer（同一组层重复执行多次，以加深而不增参）。前者用跨循环残差和随机深度训练，让浅层循环充当投机解码的校验器，在 4.8B 总参数 MoE 上验证。后者把循环用到扩散语言模型里，在去噪步之间传递隐藏状态，下一步可以少循环几次。

### 检索、RAG 与信息偏向

- [ANCHOR Your Data](https://huggingface.co/papers/2612.32148)（慕尼黑工业大学，1▲）：合成 RAG 训练数据时，通常只检查「生成问题的那段文字能回答问题」。ANCHOR 要求答案只能由这段文字推出，相似的邻居段落都不行，并在出题前先把难负例给 LLM 看。在 PubMedQA、BioASQ、TechQA 上，用无标注语料训出的生成器达到或超过用人写答案训练的效果。它和精读 1 是同一个问题的两面：难负例里藏着正例会误导训练。
- [Large language models tailor political information](https://huggingface.co/papers/2612.29217)（多伦多大学，1▲）：约 5,490 万次检查显示，6 个模型会按用户立场挑选要说的事实。问题里加上自由派或保守派观点，回答的政治倾向差 37 个百分点，约为自然波动的十倍。只给不提政治的用户记忆，也会出现较小的差距。
- [SciDet-Bench](https://huggingface.co/papers/2612.35160)（北京航空航天大学，5▲）：8 个模型对 1,000 段人写段落做 4 种学术写作操作，再用 6 种「去 AI 味」工具改写。27 个检测器里只有 3 个在 5% 误报率下召回过半，改写已有文字、扩写技术笔记这两类最难检出。

### 推荐、语音与生成

- [UniMixer-V2](https://huggingface.co/papers/2612.34300)（5▲，已在快手线上部署）：把推荐排序里一直分开发展的「特征交叉」和「用户行为序列建模」放进同一个模块一起扩。快手广告场景累计活跃天数 +4.775%，不需要额外推理 GPU。
- [LiveAct](https://huggingface.co/papers/2612.32383)（中科院计算所，2▲）：全双工语音 agent 要秒级响应，调工具却可能很慢。LiveAct 把「何时说话」和异步工具执行拆开，每秒一次委派接口，只用 1,082 小时语音训练，稳态说话延迟低于 1 秒。
- [SyncStream](https://huggingface.co/papers/2612.35477)（KAIST，12▲）：每段 4 步去噪，流式生成同一场景的两个同步视角视频，首帧约 1 秒。推理时不重建 3D，只在训练时用 3D 网络给相对位姿打分做 GRPO；81 帧双视角视频比老师模型快 24 倍。
- [Hy World 3](https://huggingface.co/papers/2612.34622)（腾讯混元，3▲）：生成器出全景和新视角，重建器得到 3D 表示，编排器用 coding agent 编辑场景、插入网格资产。
- [GameCrafter](https://huggingface.co/papers/2612.31544)（4▲）：多 agent 调用 Tripo、Blender、Unreal，把一句话变成同时支持探索和 Boss 战的可玩世界，用自动试玩只修出问题的那部分产物。VLM 打分 87.77 vs 最强基线 80.14，增益主要来自美术与呈现。
- [DragAV](https://huggingface.co/papers/2612.34078)（1▲）、[DNPMorph](https://huggingface.co/papers/2612.33102)（以色列理工学院，3▲）、[Flash4DGS](https://huggingface.co/papers/2612.30011)（1▲）：分别做拖动轨迹同时控制视频与声音、直接优化噪声路径的图像渐变、按需分配外观容量的 4D 高斯渲染。
- [Spatial Intelligence 综述](https://huggingface.co/papers/2612.31362)（28▲）：五部分覆盖空间表示、从感知到生成的流程、推理与应用。

## 本期观察

**评测本身的错误在被单独拿出来研究。** 精读 1 指出代码检索基准漏标正确答案，换口径后排名反转。LabAtlas 发现 agent 步骤分数相同，但有没有留下关键观测可以完全不同。ProgramBench Pro 和 ITDRBench 都要求「整个场景全过才得分」，并在任务结束后核对真实状态。共同的方向是：只看最终数字或单步对错不够，要看分数到底量了什么。

**「拆成两步」反复胜过「一次做完」。** Clicking the Past 把「点哪个」和「点哪里」拆成两次调用。SAND 先用两份便宜草稿判断要不要推理。Getting It Right 让小模型出思路、大模型成稿。三篇都不训练模型，只改调用结构，收益却很大。这说明不少失败来自一次调用里互相干扰的信息，而不是模型能力不足。

**难负例要先确认它真的是负例。** Hidden Positives 发现基准里的「负例」大量是正确答案；ANCHOR 发现合成 RAG 数据的邻居段落也常能回答问题。两者都把「先用 LLM 核验负例」做成了数据流程的一部分。

## 留给后续的问题

- Hidden Positives 的统一裁判换成别的模型或换提示词，模型排名还稳定吗？作者没有测。
- 闭源旗舰在真实录屏上没有「点到过去」的错误。是训练数据里有移动界面，还是用了不同的视频编码方式？
- Intellect-4 的「模型和 harness 一起训练」，换到别的 harness 里优势还剩多少？摘要只说在自家 harness 里最好。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.33656](https://huggingface.co/papers/2612.33656) | Hidden Positives: Why Code Retrieval Benchmarks Underestimate Model Quality |
| [2612.33907](https://huggingface.co/papers/2612.33907) | Clicking the Past: When Screen History Misdirects Computer-Use Agents |
| [2612.35234](https://huggingface.co/papers/2612.35234) | Keep Moving, Robot |
| [2612.31362](https://huggingface.co/papers/2612.31362) | Spatial Intelligence: Foundations, Architectures, Methodologies, Applications and Challenges |
| [2612.33947](https://huggingface.co/papers/2612.33947) | ProgramBench Pro: Can Coding Agents Rebuild Real-World GUI Applications? |
| [2612.34082](https://huggingface.co/papers/2612.34082) | RealQ-Bench: Evaluating AI Agents on Core Tasks for Autonomous Quantum Laboratories |
| [2612.35428](https://huggingface.co/papers/2612.35428) | Intellect-4 |
| [2612.35146](https://huggingface.co/papers/2612.35146) | Datum: A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents |
| [2612.35477](https://huggingface.co/papers/2612.35477) | SyncStream: Implicit Two-View Video Streaming |
| [2612.35038](https://huggingface.co/papers/2612.35038) | Measuring progress in embodied AI for autonomous scientific experimentation |
| [2612.34300](https://huggingface.co/papers/2612.34300) | UniMixer-V2: Co-Scaling Feature Interaction and Sequence Modeling in Recommenders |
| [2612.35160](https://huggingface.co/papers/2612.35160) | SciDet-Bench: Benchmarking AI-Generated Text Detection in Academic Writing |
| [2612.31544](https://huggingface.co/papers/2612.31544) | GameCrafter: An Agentic Framework for Multi-Gameplay Game World Generation |
| [2612.33102](https://huggingface.co/papers/2612.33102) | DNPMorph: Direct Noise-Path Optimization for Smooth and Consistent Diffusion Morphing |
| [2612.34622](https://huggingface.co/papers/2612.34622) | Hy World 3: Towards High-Resolution, Large-Scale, and Editable 3D Worlds Generation |
| [2612.31817](https://huggingface.co/papers/2612.31817) | From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift |
| [2612.32383](https://huggingface.co/papers/2612.32383) | LiveAct: A Lightweight Agentic Full-Duplex Speech-to-Speech Framework |
| [2612.35187](https://huggingface.co/papers/2612.35187) | Weight-Space Programming Doesn't Replace Thinking, But It Can Decide When to Think: Steerable Activation Nudge Decoding |
| [2612.35267](https://huggingface.co/papers/2612.35267) | Getting It Right, Under Constraint: Evaluating and Improving LLM Creativity |
| [2612.29217](https://huggingface.co/papers/2612.29217) | Large language models tailor political information to users' stated and inferred beliefs |
| [2612.30011](https://huggingface.co/papers/2612.30011) | Flash4DGS: Fast and Compact 4D Gaussian Splatting for Dynamic Scene Rendering |
| [2612.32148](https://huggingface.co/papers/2612.32148) | ANCHOR Your Data: Grounded Synthetic Supervision with Unique Support for End-to-End Retrieval-Augmented Generation |
| [2612.34078](https://huggingface.co/papers/2612.34078) | DragAV: Motion-Controllable Joint Audio-Video Generation |
| [2612.18871](https://huggingface.co/papers/2612.18871) | ITDRBench: An Agent in a China Shop |
| [2612.24815](https://huggingface.co/papers/2612.24815) | Don't Restart the Loop: Carrying State in Looped Diffusion Language Models |
| [2612.33998](https://huggingface.co/papers/2612.33998) | Where Thought Meets the World: Anatomy of Embodied Agent Harnesses |
| [2612.35519](https://huggingface.co/papers/2612.35519) | OmegaLoop: Towards Scalable Deep Looping in Language Models |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-22 17:42 UTC（`date -u`，周二）；`runlog check` 为 `RUNLOG OK`，早班 hf 已完成，本份为当日第二份，后缀 `b`。上一份是 `2026-12-22-hf-daily-papers-dec22.md`（快照 `hf97`，12-22 07:58 UTC），早班那份未改动。
- 抓取目录 `hf98/`（先在 `/tmp/hf98`，结束后 `cp -a` 到 `~/fetch-cache/hf98`）。读取 17:42 UTC，取 12-11、12-14…12-23 共 11 个桶。

#### 桶读数

| 桶 | hf97 | hf98（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21 | 36 | 36 | 0 | 0 |
| 12-22 | 19 | 46 | 27 | 0 |
| 12-23 | 非列表 | 非列表（错误对象：date ≤ 2026-12-22） | — | — |

窗口唯一 371 篇，跨桶移动 0；与 hf97 共有的 344 篇 upvote 38 涨 / 1 跌 / 305 平。

#### 抓取前的预测（`hf98/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-22 桶 | 点 30，[22,45]；消失 0–2 | 46；消失 0 | 落空（超上限 1） |
| 12-23 桶 | 非列表 | 非列表 | 成立 |
| 12-21 桶 | +0–3 | +0 | 成立 |
| 12-18 及更早 | +0–1 | +0 | 成立 |
| 12-19、12-20 | 0 | 0 / 0 | 成立 |
| A | 点 12，[4,26] | 27 | 落空（超上限 1） |

预测偏低：把早班后的增量按前几天下午的 8–19 篇估，没考虑 12-22 早班时桶才 19 篇、远低于工作日常见的 35–58 篇，白天补录空间更大。

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf97` 新出现的 id | 27（全部在 12-22 桶） |
| B | 这 27 篇中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 27 |

- 精读全文：2612.33656、2612.33907 的 `huggingface.co/papers/{ID}.md` 都是真全文（124,808 / 77,370 字节），表格数字以此为准，去掉链接 URL 后阅读。
- 配图：2612.33656 的 Figure 1 在 HTML 中是内联 TikZ SVG，改从 PDF 第 6 页用 pymupdf 裁出（220 dpi）；图 2 是用论文表 12、表 14 数字以 matplotlib 重画。2612.33907 取 HTML `<img src>` 的 `2612.33907v1/fig1.png`，以及 `<object data>` 的 `fig3.svg`（按出现顺序对应论文 Figure 2，cairosvg 转 1600 px 宽 PNG）。
- 精读 1 的「微调增益方向相反」用的是同指标 nDCG@10、同 5 个基准（表 12 vs 表 14），没有拿 MRR 和 nDCG 混比。
- 同源聚合：作者完全相同的论文对 0；2612.31362（空间智能综述）与 2612.33947（ProgramBench Pro）只共有 1 位作者，按两个信号计。AsyncRUA（新加坡国立）与 Datum（港大）同属「native robot-use agent」话题，作者不重叠。
- 机构标注只用 HF 的 organization 字段或摘要原文；UniMixer-V2 无 organization 字段，只写「在快手线上部署」。

---

**落盘核验（照抄脚本输出）**：

```
① ids cited 27 not in window []   [checked 12-22 17:54 UTC vs snapshot ~/fetch-cache/hf98 (11 buckets, mtime 12-22 17:42–12-22 17:42 UTC)]
② References label↔title mismatches 0
③ figs referenced 4 unresolved [] unreferenced []
④ table rows 27 upvote mismatches []   [vs snapshot ~/fetch-cache/hf98 (11 buckets, mtime 12-22 17:42–12-22 17:42 UTC)]
⑤ 正文引用 27 个 id、不在 references.bib 里 0 []
```

首次核验 ② 报 6 处 label 与原题不符（LabAtlas、SAND、政治信息那篇用了简称），改为以原题开头的 label 后为 0。首次核验时入库尚未完成，⑤ 报 16 个未入库，入库完成后为 0。

入库明细：27/27 OK，0 次失败重试，文献库 3804→3831 条；`bib_index.py` 重建索引（3831 entries across 11 topics）。

</details>
