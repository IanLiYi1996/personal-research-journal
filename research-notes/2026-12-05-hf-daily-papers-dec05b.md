# HF 每日论文 · 12 月 5 日下午：模拟器说「通过」，真机 15 台里 0 台过

> 本份是 12-05（周六）的第二份。下午没有新论文进来，所以本份从 12-01 ~ 12-04 已上榜但还没写过的论文里挑了 20 篇。同日上午那份见 [[2026-12-05-hf-daily-papers-dec01-dec05]]。

## 今天看什么

- **agent 设计机器人，模拟器里过了，真机上一台都没过。** [RoboBuilder](https://huggingface.co/papers/2611.23855) 让四个 coding agent 用真实零件库设计越障机器人，并把 135 台实物手工搭出来。未校准的模拟器下，15 个「通过」的设计真机 0 个越过；让 agent 自己按真机视频校准模拟器后，变成 66%。**最值得读。**
- **agent 自己写的需求清单，满足了也不代表能用。** 同一篇里，Opus 5.5 有 88 个设计满足自己列的全部需求，其中 76% 在模拟里照样失败。
- **机器人 agent 的经验要「去掉坐标」再存。** [具身 agent 框架 KARD](https://huggingface.co/papers/2612.01893) 让 agent 在练习中写技能，练完把只在某个场景成立的坐标删掉再冻结。去掉这一步，消融分数从 95.0 掉到 80.8。
- **只报净增益不够，要分开报「救回」和「打坏」。** [Sharing Corrections across Tasks](https://huggingface.co/papers/2611.38517) 把每个回合分成救回 / 保持 / 打坏 / 仍失败：增益来自原本做不好的任务，打坏集中在原本做得好的任务。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Ref-Renderer](https://huggingface.co/papers/2611.41277) | 代码式世界模型里，用独立的外观资产库管住物体外观 | 15 |
| 2 | [MySAM](https://huggingface.co/papers/2612.01964) | 把一个具体物体的身份反演进 SAM3 的提示里，只分割「这一个」 | 14 |
| 3 | [RadGB](https://huggingface.co/papers/2612.05501) | 同时生成相机画面和雷达数据的驾驶视频 | 14 |
| 4 | [Acting on Recorded Events](https://huggingface.co/papers/2611.40544) | agent 按拍摄指令为 4D 场景设计机位，几何审阅者查构图 | 12 |
| 5 | [Sharing Corrections across Tasks](https://huggingface.co/papers/2611.38517) | 共享的动作编辑器迁移到没训过的机器人任务 | 9 |
| 6 | [GROW](https://huggingface.co/papers/2612.00853) | 果园作业的第一人称视频问答基准 | 8 |
| 7 | [UnboundRun](https://huggingface.co/papers/2612.02942) | 无尽跑酷世界，按 3D 可见性检索历史记忆 | 8 |
| 8 | [VimRobo](https://huggingface.co/papers/2611.37268) | 具身长程推理时在上下文里重建场景关系 | 8 |
| 9 | [Crashtral](https://huggingface.co/papers/2612.04257) | 整车碰撞仿真基础模型 | 8 |
| 10 | [WorldCompiler](https://huggingface.co/papers/2611.41237) | 模型只说「看到了什么」，世界状态由编译器按规则更新 | 5 |
| 11 | [VideoBanana](https://huggingface.co/papers/2611.35928) | 多轮对话式视频编辑，撤销变成回到旧检查点 | 5 |
| 12 | [DramaFlow](https://huggingface.co/papers/2612.00084) | 工业短剧生产流水线，生成前先校验状态 | 4 |
| 13 | [OnQue](https://huggingface.co/papers/2612.01380) | 流式 3D 定位：每个查询临时建图，用完即扔 | 4 |
| 14 | [Self-Reinforcing Creativity](https://huggingface.co/papers/2612.06302) | 奖励扩散模型生成「不像自己以前」的图 | 4 |
| 15 | [具身 agent 框架 KARD](https://huggingface.co/papers/2612.01893) | 练习中写技能、去掉场景坐标再冻结的双臂机器人 agent | 4 |
| 16 | [DexUnison](https://huggingface.co/papers/2612.03165) | 100 个灵巧手任务的基准与自动数据引擎 | 3 |
| 17 | [Who Is in the Image（TUTUS）](https://huggingface.co/papers/2612.01883) | 多模态大模型的身份匿名化基准 | 3 |
| 18 | [Searching Ultra-Long Videos（DeLoVi）](https://huggingface.co/papers/2611.33368) | 用直接输出相关度分数的「决策模型」检索超长视频 | 2 |
| 19 | [SnapAct](https://huggingface.co/papers/2612.03522) | 把执行过的动作压成 token，给 VLA 当记忆 | 1 |
| 20 | [RoboBuilder](https://huggingface.co/papers/2611.23855) | agent 设计机器人，真机视频反馈回路 | 0 |

## 精读 1：模拟器说通过，真机说没过（RoboBuilder，MIT 机械系 Faez Ahmed 组，0▲）

**一句话**：RoboBuilder 让 coding agent 用真实零件设计越障机器人并实际搭出来，发现没校准的模拟器「通过」毫无信息量；agent 按真机视频校准模拟器、再看失败视频改设计后，真机通过率显著提高。

**它要解决什么问题**：让 agent 设计实物，通常只在模拟器里验收。但模拟器的参数（摩擦、卡扣强度、电机扭矩）如果没跟现实对过，agent 很容易设计出「钻模拟器空子」的机器人。论文原话：「A simulator never checked against reality rewards agents for exploiting it.」

**怎么做的**：

1. **任务**：agent 从真实零件库（132 种零件、约 3,000 件库存，外加最多四个自定义 3D 打印件）设计机器人硬件和开环程序，越过十种障碍，每种三级难度（L1–L3）。参赛的是四个 agent：Claude Code 里的 Opus 5.5 / Sonnet 5.5，Codex 里的 GPT-6 Astra / GPT-6.1 Sol。
2. **全部实建**：模拟通过的设计都按图手工搭出来上真实赛道。总计 16,427 次模拟、**135 台实物、约 240 小时手工搭建**、461 段真机视频。
3. **让 agent 校准模拟器**：Opus 5.5 要求做台架测量（例如每颗卡扣拔出力约 1.26 N；销钉摩擦扭矩约 4.5 N·mm，此前假设是 24.5），把卡扣建成会断、齿轮会跳齿、电机有扭矩–转速曲线，再用真机视频拟合参数。
4. **失败视频交回 agent**：真机没过的，把视频给原 agent，让它改设计或改模拟器。

![RoboBuilder 的硬件闭环：设计 → 模拟通过 → 真机失败 → 看视频修模拟器与设计 → 重建后通过](2026-12-05-hf-daily-papers-dec05b/robobuilder-loop.png)
*这张图看什么：闭环的关键在中间那一步。真机失败后，agent 既可以改机器人，也可以改模拟器，改完要重新在模拟和真机上各过一次。*

**结果**：

| 检查项 | 结果 |
|---|---|
| 未校准模拟器下「通过」的设计，真机越过 | 15 个里 0 个 |
| 校准后模拟通过的设计，真机越过 | 86 个里 57 个（66%；L1 77% / L2 68% / L3 42%） |
| L1/L2 真机失败交回 agent 改一轮 | 18 个失败剩 5 个，通过率 73% → 93% |
| 「需求先行」harness 下满足全部自定需求的设计，模拟仍失败 | Opus 5.5：88 个里 67 个（76%）；Sonnet 5.5：259 个里 109 个（42%） |
| 一台机器越过全部十种障碍 | 最多六种（多 agent 变体到七种） |

这些数字说明三件事。第一，**没跟现实对过的模拟器，「通过」几乎不说明任何问题**。第二，**看了失败视频，agent 会换掉出问题的机构**，而不只是改程序：半路失败的 9 例里 7 例换了机构，这 7 例全部真机通过。第三，**agent 自己写的需求清单，量的是「设计和 agent 自己的预期一致」，不是「和物理一致」**。

一个具体例子：Opus 5.5 看到辐条轮在凸棱上空转，把硬塑料对凸棱的摩擦系数从 0.39 调到 0.30，模拟器随后就能复现同样的失败。看不出原因时，agent 会声明参数区间（多是电机扭矩、摩擦、绳张力），要求重设计在整个区间里都能通过模拟。

作为对照，全库随机搜索和遗传算法在相同预算下一个障碍都过不了；单次调用 Opus 5.5（不做 agent 循环）L1 只过 20%。

**要打折扣的地方**：

- 每个 agent 每个任务只跑一次（完整重跑一遍约要 4,000 次模拟）。十次扰动重评里只有 Opus 5.5 稳定领先，另外三个的排序不成立。
- 只有模拟通过的设计被实建，「模拟失败但真机能过」的情况没测到；每台只搭一次，搭建误差和运行间差异分不开。
- 「看失败视频后救回」测的是「看过这次失败能否修好」，不是新设计能否迁移；改设计和改模拟器各贡献多少没分开。
- 模拟器是 Opus 5.5 学出来的，又用它给包括 Opus 5.5 在内的四个 agent 打分，作者没讨论这一点。

**对我们有什么用**：任何「agent 自己验收自己」的流程都要警惕：被验收方能改动或能预期的检查，通过率高、信息量低。验收器本身要先用 agent 碰不到的真实数据校准过。

## 精读 2：机器人 agent 的经验，存之前先把坐标删掉（KARD / KnowinAgent-for-RoboDojo，4▲）

**一句话**：KARD 让一个不更新权重的 coding VLM 通过写 Python 控制双臂机器人，在练习中积累技能；练完做一次「跨运行复核」，删掉只在某个场景成立的坐标和角度再冻结。RoboDojo 上得 87.6 / 100，去掉复核这一步消融分数掉约 14 分。

**它要解决什么问题**：让 agent 在练习中把经验写成技能文件，下次复用，是常见做法。问题是练习笔记里会混进大量「这次场景特有」的数值（某个袖口的坐标、某个固定角度），换个布局就失效，甚至误导。

**怎么做的**：

1. **设定**：一个固定的 coding VLM（主实验用 GPT-6 Astra）写短 Python 程序控制双臂，不用示范、不更新权重。精细的接触对准交给一个局部 agent，它有明确的「合同」：步数上限、每步最大位移、是否允许张爪、完成条件。测试时只有标定过的 RGB 图像，没有仿真深度、没有在线分数、不能重置。
2. **练习**：有分数、可重置，agent 可以在回合中改写技能说明和辅助代码。
3. **跨运行复核**：练习结束后，把场景相关的坐标和固定角度删掉，合并成一份技能，冻结为只读，测试时只读。核心主张一句话：可复用的经验应该记「阶段顺序 + 进入下一阶段前要做的检查」，具体几何留给在线测量。

![KARD 练习阶段：宽度检测误报 miss → 诊断性抬升确认布料被夹住 → 记录到 EVIDENCE.md → 同一回合内写出可复用的 cloth_grasp.py 并立即复用](2026-12-05-hf-daily-papers-dec05b/kard-skill-evolution.png)
*这张图看什么：夹薄布时爪宽接近 0，宽度检查会误报「没抓到」。agent 把规则改成「保持闭合、短抬、看腕部和头部视角确认布随爪起来」，这条检查规则换衣服、换布局都成立，而袖口坐标不成立。*

**结果**（作者本地评测，非官方榜单提交）：

| 实验 | 结果 |
|---|---|
| RoboDojo 54 个变体 × 5 回合 | 均分 87.60 / 100，成功率 82.8%；每个技能练习中位数 2 回合 |
| RoboTwin 2.0（另一模拟器）10 个任务 | 平均 95.0%，对照 RoboScript 87.5%、Motus 85.1% |
| 开放权重 Qwen3.8-Flash-Next，同模型对照 | 31.4 → 36.8 ± 2.7，增益主要在精度维度（10.2 → 26.9） |
| 消融：完整系统 / 去掉跨运行复核 | 95.0 ± 3.7 / 80.8 ± 6.8 |
| 消融：去掉任务技能 / 去掉预算规划 | 78.3 ± 7.9 / 80.0 ± 7.5 |

去掉复核为什么掉分，作者给了机制：stacking toy 任务没有复核时掉到 70，因为原始笔记里留着过期的场景数值。开放模型增益大的原因，作者解释是它们手写 3D 几何代码容易算错坐标、抓空了照样往下走，KARD 把坐标计算和「每步之后检查什么」都从模型手里拿走了。

**一个值得记住的失败模式**：GPT-6 Astra 的 49 个未满分回合里，**39 个是 agent 自己调用 `finish` 结束的**，不是资源耗尽；Qwen3.8-Flash-Next 的 181 个未完成回合里 108 个也是如此。最典型的是「被挡住的视角下过早宣布完成」：倾斜或被遮挡的视角让没插到底的零件看起来已经插好，agent 就停了。

**要打折扣的地方**：

- 消融只有 24 对，标准误 4–8 分；方向可信，具体量级粗。去掉主动视角（90.0 ± 5.5）与完整系统的区间重叠。没报种子。
- 练习和测试是同一批任务、不同布局，「技能可迁移」测的是跨布局，不是跨任务；RoboTwin 那组是重新建技能，不是搬过去的。
- 标题里的「RSI」指技能在练习中被修改并保留，权重不动，不是通常意义上的递归自我改进。
- 论文没有 Limitations 一节；跨运行复核是全自动还是有人把关，正文没说清。

**对我们有什么用**：给 agent 做经验记忆时，可以直接借这条规则：存「步骤和检查」，不存「这次的具体数值」，并在写入长期记忆前过一道过滤。另一条：agent 的「完成」判定要用它看不到或改不动的信号复核。

## 其余论文（均只读了摘要）

**记忆与状态：把「看到了什么」和「状态怎么变」分开**

- **WorldCompiler**：作者提出 transition entanglement（转移纠缠）的概念：直接用答案监督，模型要在一步里同时决定「这一帧显示了什么」和「它怎么改变世界状态」（同一个观察可能是计数 +1，也可能是确立一个持久事实）。做法是 VLM 只预测带类型的更新，由编译器按显式时间规则更新世界状态。在 OVO-Bench 上，正好在「答案依赖更早观察」的那部分涨了 16–17 分。
- **DramaFlow**：工业短剧流水线里，把「谁穿什么、站哪、机位怎么摆」做成显式的状态对象；**在花任何 GPU 之前**先校验每个状态转移，把有风险的镜头送去重写或换生成器。
- **OnQue**：持久的空间记忆（增量更新的 3D 高斯地图）和临时的语义结构分开：每个查询现建一张只含所需物体与关系的图，审阅 agent 核对后**用完即释放**，避免查询特定的结构在记忆里越堆越多。
- **UnboundRun**：可玩的无尽跑酷世界，用游戏引擎的精确几何判断哪些表面当前可见，只检索这些表面的历史缓存（免训练）。回访同一位置时的画面误差 LPIPS 从 0.380 降到 0.314；三张 GPU 上 832×480 分辨率 40 FPS。
- **VimRobo / SnapAct**：具身长程记忆的两种做法。VimRobo 用多视角检索区分相似的观察，并用技能「目视核实」取回的证据；SnapAct 指出「视觉历史本身不记录机器人做了什么」，把执行过的动作压成一个可还原的 token，计算最多省 12.8 倍、存储省 49 倍。
- **DeLoVi**：超长视频检索用「决策模型」，像 LLM 一样同时读问题和候选片段，但直接输出相关度分数、不生成文本，所以快而便宜；在 EgoLifeQA 等三个基准上达到最好成绩。

**多轮编辑与撤销**

- **VideoBanana**：先建 ChatVE-Bench，144 个 5–8 轮的视频编辑对话，包括追加、修改、撤销任意一步、重做。发现：逐轮编辑的系统一直在编辑自己上一轮的输出，几轮之后画质和准确率一起掉，而且只能靠「再编辑一次」来撤销，常常恢复不了被替换的内容。做法：维护一棵检查点树，每轮从任意更早的检查点出发，**撤销就变成回到旧节点**。
- **Acting on Recorded Events**：按拍摄指令为 4D 世界模型设计机位。agent 在每个关键时刻指定跟谁、瞄哪；之后一个**几何审阅者**把目标投影到整段机位序列上，找出构图断掉的地方再修。审阅者看的是几何投影，不是 agent 对画面的描述。附 160 段视频的基准。

**迁移与纠正：救回多少、打坏多少**

- **Sharing Corrections across Tasks**：一个共享的动作编辑器，能否用在没训过的任务上。LIBERO-130 上，用 112 个源任务训练的编辑器，把留出任务的平均成功率从 23.3% 提到 50.0–57.6%，留出任务上不做任何更新。作者把每对回合分成**救回 / 保持 / 打坏 / 仍失败**：增益集中在基础策略很少成功的任务，打坏集中在基础策略本来至少一半能成的任务；纠正幅度越大打坏越多，推理时把纠正减半就能降低打坏。另外，源任务上排名靠前的配方，到留出任务上不一定靠前。
- **MySAM**：把带掩码的参考图反演成冻结 SAM3 的提示，做到「只分割这一个物体，不在时什么也不分」。关键是负样本：只用参考图的增强不够，**要从无标注图里检索又难又多样的相似物**，模型才能从「认类别」变成「认个体」。

**仿真、基准与数据**

- **DexUnison**：100 个灵巧手桌面任务，每个都有示范、可执行环境和任务专用评测器；数据引擎自动生成场景、操作和评测器。摘要没说谁来验证自动生成的评测器本身。
- **GROW**：第一个农业视频问答，约 10 小时第一人称果园作业视频（8 种作物、17 种作业）。推理、视觉证据、农业知识三类题分开问，结论是**细粒度视觉证据仍是瓶颈**。
- **RadGB**：第一个同时生成相机画面和雷达序列的模型。用下游检测器来评合成数据：低能见度场景下，真数据训练的检测器在 RadGB 合成场景上保留 70% mAP，在现有级联方法的场景上只有 29%。意外的是，视频预训练迁移到从没见过的雷达上，Doppler 误差减半。
- **Ref-Renderer**：用代码或 3D 程序搭的世界模型，几何代理管得住布局、管不住外观，镜头走到初始画面之外时物体对不上。做法是几何流加独立的外观资产库，在 266 段真实片段上保真度追平逐帧方案，token 少 38 倍。
- **Crashtral**（Mistral AI + Emmi AI）：第一个整车正面碰撞仿真基础模型，5.5 万次仿真训练；摘要称泛化能力随模型变大而出现，单个模型在同算力下胜过每车专用模型。

**安全与自奖励**

- **TUTUS**：防止多模态大模型泄露图中人物身份。两个发现：常见的免训练做法（模糊人脸、写提示）在孤立指标下看似有效，**实际很容易被绕过**；**指令跟随越强的模型，越容易被简单提示越狱**。在视觉编码器上做对齐的折中最好。
- **Self-Reinforcing Creativity**（Cohen-Or 组）：奖励扩散模型生成「和自己原本输出在感知上差得远」的图，距离由模型自身算，并用 KL 约束不偏离预训练分布。要注意：「新颖」用的正是被优化的那个距离来衡量，摘要没提有没有独立的新颖度评测。

## 本期观察

**被验收方能碰到的检查，通过率高、信息量低。** RoboBuilder 里，未校准模拟器的「通过」真机 0/15，agent 自写需求清单下 76% 的「合规」设计仍然失败；KARD 里，49 个未满分回合有 39 个是 agent 自己宣布完成。对策也是同一类：用被验收方改不动的东西来判，比如真机、游戏引擎几何（UnboundRun）、几何投影审阅（Acting on Recorded Events）、按显式规则执行的编译器（WorldCompiler）。

**报告改进时，把「救回」和「打坏」分开。** Sharing Corrections 发现，增益来自原本做不好的地方，代价落在原本做得好的地方，而压小修改幅度主要是在减少打坏。只报一个净增益，会把这两件事混在一起。

**状态写成可检查的对象，而不是藏在提示里。** WorldCompiler（带类型的更新 + 编译器）、DramaFlow（生成前校验的生产状态）、OnQue（持久几何 vs 用完即扔的语义图）、KARD（只存步骤和检查、几何在线测）来自四个不同单位、四个领域，做法相同：把「什么该长期保存」和「什么该每次重算」分开。

## 留给后续的问题

1. RoboBuilder 的模拟器若换一个 agent 来学，四个 agent 的排序会不会变？
2. KARD 的跨运行复核是同一个 VLM 做的还是有人把关？这决定它算不算「agent 自己过滤自己的经验」。
3. 「救回 / 打坏」的分解能否直接用在 agent harness 演化的比较上？两边「修改幅度越大、打坏越多」的关系是否一样陡？
4. Self-Reinforcing Creativity 有没有用一个与被优化距离无关的新颖度指标复核？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2611.41277](https://huggingface.co/papers/2611.41277) | Ref-Renderer: Beyond Geometric Proxies for Appearance-Aware Video Worlds |
| [2612.01964](https://huggingface.co/papers/2612.01964) | MySAM: Inverting Any Object Identity into the Prompt Space of SAM3 |
| [2612.05501](https://huggingface.co/papers/2612.05501) | RadGB: Joint Radar-RGB Driving Video Generation, Rain or Shine |
| [2611.40544](https://huggingface.co/papers/2611.40544) | Acting on Recorded Events: Agentic Viewpoint Authoring via Dynamic Target Grounding and Correction |
| [2611.38517](https://huggingface.co/papers/2611.38517) | Sharing Corrections across Tasks: A Study of Generalizable Action Editing for Pretrained Robot Policies |
| [2612.00853](https://huggingface.co/papers/2612.00853) | GROW: A Diagnostic Egocentric VideoQA Benchmark for Orchard Decision Reasoning |
| [2612.02942](https://huggingface.co/papers/2612.02942) | UnboundRun: Real-Time Endless Parkour Worlds with 3D Visibility-Guided Memory |
| [2611.37268](https://huggingface.co/papers/2611.37268) | VimRobo: Empowering Spatio-Temporal Reasoning over Long-Horizon Embodied Experience via In-Context Scene Relation Reconstruction |
| [2612.04257](https://huggingface.co/papers/2612.04257) | Crashtral: A Foundation Model for Full-Vehicle Crash Simulation |
| [2611.41237](https://huggingface.co/papers/2611.41237) | WorldCompiler: Learn What the View Shows, Execute How the World Changes |
| [2611.35928](https://huggingface.co/papers/2611.35928) | VideoBanana: Agentic Multi-Turn Conversational Video Editing |
| [2612.00084](https://huggingface.co/papers/2612.00084) | DramaFlow: A State-Driven Multi-Agent Pipeline for Industrial Short-Drama Video Production |
| [2612.01380](https://huggingface.co/papers/2612.01380) | OnQue: Spatial Memory with Query-adaptive Agentic Graphs for Streaming 3D Visual Grounding |
| [2612.06302](https://huggingface.co/papers/2612.06302) | Self-Reinforcing Creativity in Diffusion Generative Models |
| [2612.01893](https://huggingface.co/papers/2612.01893) | KnowinAgent-for-RoboDojo Technical Report |
| [2612.03165](https://huggingface.co/papers/2612.03165) | DexUnison: A Benchmark and Automated Data Engine for Dexterous Manipulation |
| [2612.01883](https://huggingface.co/papers/2612.01883) | Who Is in the Image? Benchmarking Any Identity Anonymization in Multimodal Large Language Models |
| [2611.33368](https://huggingface.co/papers/2611.33368) | Searching Ultra-Long Videos with Decision Models |
| [2612.03522](https://huggingface.co/papers/2612.03522) | SnapAct: Efficient Visual-Action Memory for Long-Horizon Vision-Language-Action Models |
| [2611.23855](https://huggingface.co/papers/2611.23855) | RoboBuilder: Agentic Robot Co-Design with Real-world Video Feedback in the Loop |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二跑（12-05 周六 17:41 UTC，systemd `digest-hf-pm` 触发）。上一份是 [[2026-12-05-hf-daily-papers-dec01-dec05]]（同日 07:57）。
> **读取时刻**：12-05 17:42 UTC，快照 `~/fetch-cache/hf64/`；基线 `~/fetch-cache/hf63/`（mtime 12-05 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。本次 `date -u` 是 12-05 17:41，`runlog check` 报 `RUNLOG OK`，今早那班有 `start` / `done`，所以这是当日第二份、加后缀 `b`。

#### Context

#### 桶读数（id 集合差）

| 桶 | 12-05 07:58 | 12-05 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-01（周二） | 94 | 94 | 0 | 0 |
| 12-02（周三） | 88 | 88 | 0 | 0 |
| 12-03（周四） | 64 | 64 | 0 | 0 |
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |

窗口唯一 **324** 篇，跨桶移动 0。两次快照共有的 324 篇 upvote 逐篇比 **87 涨 / 0 跌 / 237 平**。

#### 抓取前写下的预测

写在 `hf64/PREDICTION.txt`，在 `curl` 之前（同一分钟，17:42）：

> 12-04 桶点 79、区间 [78,86]；周六桶点 0、区间 [0,5]；12-01~03 各 +0；**A 点 1、区间 [0,8]，A > 8 即算错**（说明周末策展并不安静）；消失 0–1；新 id 里 12-04 / 12-05 日期的 0 篇。

**实测**：12-04 桶 78、周六桶 0、三个旧桶不动、**A = 0**、消失 0。可证伪的几项都没破。参照点是感恩节周的两个周末下午（11-28、11-29 也都是 A = 0），所以这次得到的是第三个「周末下午零增量」读数，第一个不在假日周里的。按昨天那条「短窗口读数无论 0 还是非 0 都记」，这一格照样写进序列：本周非首读增量 +28 / +36 / +31 / +17 / +22（工作日下午）· +11（周五→周六隔夜）· **+0（周六下午）**。

⚠️ A = 0 让今早留下的那个检验点（「周一早上的增量里不会有周五或周六日期的论文」）还要等周一早上才能看。

#### 去重

- **A**（相对 `hf63` 新出现的 id）＝ **0**
- **B**（不在 11-26 以来 18 份 HF digest 已引用 id 里；对照集按「覆盖过窗口内哪些桶」选）＝ **73**
- **B − A ＝ 73**，A∖B ＝ 0

`A ≠ B`，两种「A = B」的成因都不适用。73 篇全是此前几份留在 12-01 ~ 12-04 四个桶里的未引用残留（今早那份的 B 是 96，它写了 23 篇，96 − 23 = 73，对得上）。本份从里面挑 **20 篇**：先按与 agent / 记忆 / 验证 / 评测主线的相关度，其次 upvote，残留里 upvote 最高的三篇（Ref-Renderer 15▲、MySAM 14▲、RadGB 14▲）一并收掉。没写的 53 篇里 upvote 最高的是 ANON 15▲（照片构图修复）、SCoPE 10▲、SCENARIO 10▲。

#### 项目 / 单位聚合

- Ref-Renderer 与 Acting on Recorded Events 共一位作者（Weilong Yan），只记共同作者，不合并成一个单位。
- Sharing Corrections 的作者里有 Chunhua Shen，与 12-01 / 12-04 两份里的 EmbodiedBrain / SageVLA-A2 共作者，同样只记共同作者。
- Crashtral 的署名是 Mistral AI 的大名单加 Emmi AI（Johannes Brandstetter），按一个单位记。
- 其余作者列表两两零交集 ，所以 20 篇约 **20 个单位**。
- 本份标题里带 RSI 的两篇（KARD、DexUnison）来自不同单位，正文里 RSI 指的都是「技能/代码在练习中被修改并留下」，不是权重更新。

- upvote 读于 12-05 17:42 的 `hf64` 快照。

#### 全文读法

- RoboBuilder（2611.23855）：arXiv 11-18，挂了两周才进 12-02 的桶。全文取自 arXiv HTML（HF `.md` 端点给了 157,855 字节的真内容，HTML 去标签时保留 `alttext`，数字密度 4.78%）。
- KARD（2612.01893，22 位作者）：HF `.md` 端点返回 55,792 字节、开头是 `<!doctype html>` 的页面外壳，按判据改用 arXiv HTML（85,427 字符，数字密度 3.70%）。

#### 全文补充细节（原稿有、正文精简掉）

- RoboBuilder：零件外加最多四份自定义 CadQuery 打印件；四个 agent 都是 medium 推理档，预算按模拟次数而不是 token 给；12,774 个不同机器人；未校准时的失败原因：轮胎打滑、卡扣被拉开、齿轮脱啮合、负载偏移；板面摩擦 μ = 0.42；电池压降；按训练 / 验证两组真机视频拟合，验证集 10 段预测对 9 段；Sonnet 5.5 与 Astra 救回后到 100%；几乎没起步的 9 例里 7 例在原机器上调；附录 E「需求先行」harness 要求每个挑战写可测阈值和至少三种不同物理原理的机构，rev. 5 在设计不满足需求时拒绝模拟；单个 L3 障碍 23 vs 19 / 40（作者说一两题在单次运行噪声内），All-in-one 无可靠增益；四个 agent L1 都在 90–100%，L3 降到 20–40%，单项各自能过九到十个 L1 障碍；多 agent 变体为专家池 + 综合者；Opus 5.5 有一半以上的运行第一个想法就过了，「更多探索」不预测更好的设计；只对 All-in-one 机器做了十次扰动重评。
- KARD：作者首页写明评测在 RoboDojo 11-14 Agent Track 规则更新之前；270 回合；复核中位 2 遍，43 个技能里 34 个练习 ≤4 回合、没有超过 6 的；12 个随机布局变体里 11 个直接复用标准布局的技能；RoboTwin 为 Clean / Randomized 平均，从零建 10 个技能每个任务 $1.94、缓存命中 95.0%；Qwen3.8 对照为 uni-robot-agent，252 回合，Generalization +8.0、Long-Horizon +5.8，Memory 与 Open 几乎不变（54.7 → 52.6、46.7 → 45.2）；消融为 6 任务 × 4 布局 = 24 对，mean ± 1 SE，去掉 3D 工具 85.0；每个消融都让程序轮数（34.1–37.8 vs 29.8）和 API 成本（$1.30–1.43 vs $1.24）上升；其余四项差 10–17 分，约为两组 SE 之和的一到一倍半。
- WorldCompiler：StreamingBench / OVO-Bench / OST-Bench 87.01 / 70.09 / 60.29；末句「accurate, inspectable, and testable」。
- UnboundRun：基线为 FIFO-19，渲染器与历史预算固定。
- DeLoVi：基准为 EgoLifeQA / EgoMemReason / MM-Lifelong。
- VideoBanana：每轮按会话的期望状态生成检查清单打分；检查点树由 verifier 打分，每轮把完整目标重述成原子意图，每个输出离源视频始终只有几代。
- Sharing Corrections：软惩罚配方打坏 4.9–6.2%，输出界限配方 10.2%；六种 16 任务配方在源任务上的排名不延续到留出任务。
- RadGB：数据集 MAN TruckScenes；nuScenes 上 84% vs 52%。
- Ref-Renderer：外观 token 与片段长度解耦；摘要截断在此。
- Crashtral：40k 预训练、多尺度测地 patch Transformer；摘要在 10× 细网格微调的数字处截断。
- DexUnison：数据引擎名 DexFactory；Code-as-Policy 里的「RSI」机制把任务内调试和跨任务复用已验证代码结合。
- GROW：附专家解释；知识与决策级推理之间差距大。
- 本份标题里带 RSI 的两篇（KARD、DexUnison）来自不同单位，正文里 RSI 指的都是「技能/代码在练习中被修改并留下」，不是权重更新。

#### 与本仓库旧笔记的对照（原稿中的串联，移出正文）

- RoboBuilder：12-03 那份记过「验收读的东西必须是被验收方改不动的」（GameSWE 在真实游戏运行时判分、Green CI 里 CI 接受 85.8% 的错误修复）；RoboBuilder 是物理世界版本，与 GameSWE「70.0% 宣布完成、≥31.0% 声称自检通过」同形。五个领域同一形状。
- KARD 过早完成：与 12-03 GameSWE（617 次未解决里 70.0% 宣布完成）、11-27 OS-Omni Persistence 类（做了可见编辑没保存）同一种失效——完成判定读的是 agent 自己能看到的那一面。
- KARD 跨运行复核：与 12-04 X-Harness「带回归检查的演化 4 轮陡升 8 轮饱和、去掉闸门伤测试」是同一类闸门，但检查的是内容而不是分数；是 StateM「experience must be filtered before it becomes memory」在具身侧的实现，消融给了约 14 分的量级（n=24，粗）。原稿注：这与「改进者改进自己的改进过程」意义上的 RSI 不是同一件事，只能算 harness 层的经验留存。
- DramaFlow 闸门位置与 Caper（11-25）「先在快照沙箱执行再交审批」相同。
- DeLoVi 与 11-28 VideoJSON（每分钟一条 JSON + coding agent 自写搜索）是同一批基准的另一条路。
- VideoBanana 是 EvoUndo（09-03，「约三分之一的能力提升不可安全回退、常规修复恢复 0/197」）在生成编辑里的对应物。
- Sharing Corrections 的救回 / 打坏分解与 12-01 TransHarness 把净增益拆成恢复 / 回退相同，两篇互不引用；源任务排名不延续，与 RRSI 11-25、ELITE 11-26 同类。
- GROW 与 12-04「答对 ≠ 依据对」一族。
- Self-Reinforcing Creativity：这条线上记过的教训是单一自评标量会被优化坏。
- 原稿观察 4：周末下午是安静的。三个周六 / 周日下午（11-28、11-29、12-05）A 全是 0；周六的增量只在隔夜那段（+11，全是事后策展）。
- 原稿开放问题 5：周一早上（12-07）的增量里是否真的没有周五 / 周六日期的论文（今早那份留下的检验点）？

#### 落盘核验

- ① ids cited 20 not in window []（checked 12-05 17:47 UTC vs snapshot hf64 5 buckets mtime 12-05 17:42）
- ② References label↔title mismatches 2（DeLoVi / TUTUS 为刻意的方法名短 label）
- ③ figs referenced 2 unresolved [] unreferenced []
- ④ table rows 20 upvote mismatches []
- ⑤ 正文引用 20 个 id、不在 references.bib 里 0 []

入库 20/20（3122 → 3142，逐 id 后台，0 次重试、0 次 OpenAlex fallback）。

**改写后重跑（12-15，照抄脚本输出）**：① ids cited 20 not in window [] · ② References label↔title mismatches 0 · ③ figs referenced 2 unresolved [] unreferenced [] · ④ table rows 20 upvote mismatches [] · ⑤ 不在 bib 0 []（vs 快照 `~/fetch-cache/hf64`）。原稿 ② 的两处（DeLoVi / TUTUS 短 label）改为原题首词加括注。

</details>
