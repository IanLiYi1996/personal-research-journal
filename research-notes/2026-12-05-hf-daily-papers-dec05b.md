# HF Daily Papers：12/05 当日第二跑（周六下午 A = 0，清 12-01~12-04 残留）

> **类型**：当日第二跑（12-05 周六 17:41 UTC，systemd `digest-hf-pm` 触发）。上一份是 [[2026-12-05-hf-daily-papers-dec01-dec05]]（同日 07:57）。
> **读取时刻**：12-05 17:42 UTC，快照 `~/fetch-cache/hf64/`；基线 `~/fetch-cache/hf63/`（mtime 12-05 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。本次 `date -u` 是 12-05 17:41，`runlog check` 报 `RUNLOG OK`，今早那班有 `start` / `done`，所以这是当日第二份、加后缀 `b`。

## Context

### 桶读数（id 集合差）

| 桶 | 12-05 07:58 | 12-05 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-01（周二） | 94 | 94 | 0 | 0 |
| 12-02（周三） | 88 | 88 | 0 | 0 |
| 12-03（周四） | 64 | 64 | 0 | 0 |
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |

窗口唯一 **324** 篇，跨桶移动 0。两次快照共有的 324 篇 upvote 逐篇比 **87 涨 / 0 跌 / 237 平**。

### 抓取前写下的预测

写在 `hf64/PREDICTION.txt`，在 `curl` 之前（同一分钟，17:42）：

> 12-04 桶点 79、区间 [78,86]；周六桶点 0、区间 [0,5]；12-01~03 各 +0；**A 点 1、区间 [0,8]，A > 8 即算错**（说明周末策展并不安静）；消失 0–1；新 id 里 12-04 / 12-05 日期的 0 篇。

**实测**：12-04 桶 78、周六桶 0、三个旧桶不动、**A = 0**、消失 0。可证伪的几项都没破。参照点是感恩节周的两个周末下午（11-28、11-29 也都是 A = 0），所以这次得到的是第三个「周末下午零增量」读数，第一个不在假日周里的。按昨天那条「短窗口读数无论 0 还是非 0 都记」，这一格照样写进序列：本周非首读增量 +28 / +36 / +31 / +17 / +22（工作日下午）· +11（周五→周六隔夜）· **+0（周六下午）**。

⚠️ A = 0 让今早留下的那个检验点（「周一早上的增量里不会有周五或周六日期的论文」）还要等周一早上才能看。

### 去重

- **A**（相对 `hf63` 新出现的 id）＝ **0**
- **B**（不在 11-26 以来 18 份 HF digest 已引用 id 里；对照集按「覆盖过窗口内哪些桶」选）＝ **73**
- **B − A ＝ 73**，A∖B ＝ 0

`A ≠ B`，两种「A = B」的成因都不适用。73 篇全是此前几份留在 12-01 ~ 12-04 四个桶里的未引用残留（今早那份的 B 是 96，它写了 23 篇，96 − 23 = 73，对得上）。本份从里面挑 **20 篇**：先按与 agent / 记忆 / 验证 / 评测主线的相关度，其次 upvote，残留里 upvote 最高的三篇（Ref-Renderer 15▲、MySAM 14▲、RadGB 14▲）一并收掉。没写的 53 篇里 upvote 最高的是 ANON 15▲（照片构图修复）、SCoPE 10▲、SCENARIO 10▲。

### 项目 / 单位聚合

- Ref-Renderer 与 Acting on Recorded Events 共一位作者（Weilong Yan），只记共同作者，不合并成一个单位。
- Sharing Corrections 的作者里有 Chunhua Shen，与 12-01 / 12-04 两份里的 EmbodiedBrain / SageVLA-A2 共作者，同样只记共同作者。
- Crashtral 的署名是 Mistral AI 的大名单加 Emmi AI（Johannes Brandstetter），按一个单位记。
- 其余作者列表两两零交集 ⟹ 20 篇约 **20 个单位**。
- ⭐ 本份标题里带 RSI 的两篇（KARD、DexUnison）来自不同单位，正文里 RSI 指的都是「技能/代码在练习中被修改并留下」，不是权重更新。

## 论文总览表

| # | arXiv | 标题（中译） | ▲ | 桶 | 主题 |
|---|---|---|---|---|---|
| 1 | [2611.41277](https://huggingface.co/papers/2611.41277) | Ref-Renderer：在几何代理之外管住外观的视频世界 | 15 | 12-01 | 世界模型 |
| 2 | [2612.01964](https://huggingface.co/papers/2612.01964) | MySAM：把物体身份反演进 SAM3 的提示空间 | 14 | 12-02 | 个性化分割 |
| 3 | [2612.05501](https://huggingface.co/papers/2612.05501) | RadGB：雷达 + RGB 联合驾驶视频生成 | 14 | 12-04 | 仿真数据 |
| 4 | [2611.40544](https://huggingface.co/papers/2611.40544) | 按录像行动：带目标定位与纠正的 agent 式机位设计 | 12 | 12-01 | agent / 审阅 |
| 5 | [2611.38517](https://huggingface.co/papers/2611.38517) | 跨任务共享纠正：预训练机器人策略的动作编辑 | 9 | 12-01 | 迁移 / 救回 vs 打坏 |
| 6 | [2612.00853](https://huggingface.co/papers/2612.00853) | GROW：果园决策的诊断式第一人称视频问答 | 8 | 12-02 | 评测 |
| 7 | [2612.02942](https://huggingface.co/papers/2612.02942) | UnboundRun：带 3D 可见性记忆的无尽跑酷世界 | 8 | 12-03 | 记忆 |
| 8 | [2611.37268](https://huggingface.co/papers/2611.37268) | VimRobo：上下文内重建场景关系的具身长程推理 | 8 | 12-01 | 记忆 |
| 9 | [2612.04257](https://huggingface.co/papers/2612.04257) | Crashtral：整车碰撞仿真基础模型 | 8 | 12-03 | AI4Science |
| 10 | [2611.41237](https://huggingface.co/papers/2611.41237) | WorldCompiler：学「看到了什么」，执行「世界怎么变」 | 5 | 12-02 | 状态 / 记忆 |
| 11 | [2611.35928](https://huggingface.co/papers/2611.35928) | VideoBanana：多轮对话式视频编辑 agent | 5 | 12-03 | agent / 回退 |
| 12 | [2612.00084](https://huggingface.co/papers/2612.00084) | DramaFlow：状态驱动的工业短剧多 agent 流水线 | 4 | 12-02 | agent / 状态 |
| 13 | [2612.01380](https://huggingface.co/papers/2612.01380) | OnQue：流式 3D 定位的查询自适应 agent 图记忆 | 4 | 12-02 | 记忆 |
| 14 | [2612.06302](https://huggingface.co/papers/2612.06302) | 扩散模型里的自我强化式创造力 | 4 | 12-04 | 自奖励 |
| 15 | [2612.01893](https://huggingface.co/papers/2612.01893) | KARD：RoboDojo 上的具身 agent harness | 4 | 12-04 | harness / RSI |
| 16 | [2612.03165](https://huggingface.co/papers/2612.03165) | DexUnison：灵巧操作基准与自动数据引擎 | 3 | 12-03 | 评测 / RSI |
| 17 | [2612.01883](https://huggingface.co/papers/2612.01883) | TUTUS：多模态大模型的任意身份匿名化基准 | 3 | 12-02 | 安全 / 评测 |
| 18 | [2611.33368](https://huggingface.co/papers/2611.33368) | DeLoVi：用决策模型检索超长视频 | 2 | 12-01 | 检索 |
| 19 | [2612.03522](https://huggingface.co/papers/2612.03522) | SnapAct：长程 VLA 的视觉-动作记忆 | 1 | 12-03 | 记忆 |
| 20 | [2611.23855](https://huggingface.co/papers/2611.23855) | RoboBuilder：真机视频反馈闭环的 agent 机器人协同设计 | 0 | 12-02 | 验证 / sim-to-real |

⚠️ upvote 读于 12-05 17:42 的 `hf64` 快照。

## 深入分析 1：RoboBuilder —— 模拟器说通过，真机说没过

[RoboBuilder: Agentic Robot Co-Design with Real-world Video Feedback in the Loop](https://huggingface.co/papers/2611.23855)（MIT 机械系 Faez Ahmed 组，0▲，arXiv 11-18，挂了两周才进 12-02 的桶）。全文取自 arXiv HTML（HF `.md` 端点给了 157,855 字节的真内容，HTML 去标签时保留 `alttext`，数字密度 4.78%）。

![RoboBuilder 的硬件闭环：设计 → 模拟通过 → 真机失败 → 看视频修模拟器与设计 → 重建后通过](2026-12-05-hf-daily-papers-dec05b/robobuilder-loop.png)

**任务**。coding agent 用一份真实零件库（132 种零件、约 3,000 件库存、外加最多四份自定义 CadQuery 打印件）设计机器人的硬件和开环程序，越过十种障碍、每种三级难度。模拟通过的设计全部按图手工搭出来，在真实赛道上再跑一次。四个 agent：Claude Code 里的 Opus 5.5 / Sonnet 5.5，Codex 里的 GPT-6 Astra / GPT-6.1 Sol，都是 medium 推理档，预算按模拟次数而不是 token 给。规模：16,427 次模拟、12,774 个不同机器人、**135 台实物、约 240 小时手工搭建**、461 段真机视频与模拟配对。

**第一个读数：没被现实校准过的模拟器，「通过」没有信息量。** 用公开零件数据搭的 MuJoCo 模拟器下，最初 15 个模拟通过的设计**真机 0 个越过**——轮胎打滑、卡扣被拉开、齿轮脱啮合、负载偏移。论文原话：「A simulator never checked against reality rewards agents for exploiting it.」于是让 Opus 5.5 自己学模拟器：它要求做台架测量（卡扣拔出力每颗约 1.26 N、销钉摩擦扭矩约 4.5 N·mm 而此前假设 24.5、板面摩擦 μ = 0.42 等），把卡扣建成可断的焊点、齿轮可跳齿、电机有扭矩-转速曲线与电池压降，按训练 / 验证两组真机视频拟合。之后：**模拟通过的设计里 57/86 = 66% 真机越过**（L1 77% / L2 68% / L3 42%），验证集 10 段预测对 9 段。

**第二个读数：把真机失败的视频交回 agent，L1/L2 的失败去掉 72%。** L1/L2 的 18 个真机失败全部回到各自的 agent，一轮之后剩 5 个，真机通过率从 73% 到 93%（Sonnet 5.5 与 Astra 到 100%）。重设计换掉的是出问题的机构而不只是改程序（在台阶、凸棱、木板处半路失败的 9 例里 7 例换机构、7 例全部真机通过；几乎没起步的 9 例里 7 例在原机器上调）。agent 也会改模拟器：Opus 5.5 看到辐条轮在凸棱上空转，把硬塑料对凸棱杆的摩擦从 0.39 调到 0.30，模拟器随后复现同样的失败。看不出原因时，agent 声明参数区间（多是电机扭矩、摩擦、绳张力），重设计必须在整个区间里都通过模拟。⚠️ 作者自己写清了边界：**这测的是「看过这次失败后能否救回」，不是新设计的迁移**；每次纠正只拟合到那一次失败、只改该 agent 自己那份模拟器、没有对照其他视频复核；「重设计」与「改模拟器」各占多少收益没有分开。

**第三个读数：满足需求清单不等于能用。** 附录 E 试了一个「需求先行」harness：先列每个障碍的挑战、给每个挑战写可测阈值和至少三种不同物理原理的机构，rev. 5 版甚至在设计不满足需求时**拒绝模拟**。结果单个 L3 障碍上 23 vs 19 / 40（作者自己说一两题在单次运行噪声内），All-in-one 无可靠增益。更有信息的是 rev. 5 的计数：**Opus 5.5 有 88 个设计满足全部需求，其中 67 个（76%）在模拟里仍然失败**；Sonnet 5.5 是 259 个里 109 个（42%）。需求清单是 agent 自己写的，所以「通过清单」量的是设计与 agent 自己的预期一致，不是与物理一致。

**其他结果**。全库随机搜索与遗传算法同预算下一个都过不了；单次 LLM 调用（Opus 5.5）L1 只过 20%。四个 agent L1 都在 90–100%，L3 降到 20–40%；单项各自能过九到十个 L1 障碍，但**一台机器过全部障碍时最多六个**（专家池 + 综合者的多 agent 变体把三个 agent 推到七个）。最强的 Opus 5.5 有一半以上的运行第一个想法就过了，「更多探索」不预测更好的设计。

**我的保留**：
- 每个 agent 每个任务只跑一次（作者明说完整重跑一遍要约 4,000 次模拟）；只对 All-in-one 机器做了十次扰动重评，Opus 5.5 在所有聚合下领先，**另外三个的区间重叠、排序不成立**。
- 只有模拟通过的设计被实建，所以「模拟失败但真机能过」的那类没有被测到。每台只搭一次，搭建误差与跑动间差异分不开。
- 模拟器由 Opus 5.5 学出来，再用同一个模拟器给四个 agent（含 Opus 5.5 自己）打分。作者没讨论这一点。

**和这几天主线的关系**。12-03 那份我写过「验收读的东西必须是被验收方改不动的」（GameSWE 在真实游戏运行时判分、Green CI 里 CI 接受 85.8% 的错误修复）。RoboBuilder 是同一条在物理世界的版本，而且多给了两个数：没校准的验收器给出 0/15，自写的需求清单在 76% 的「通过」上是错的。它和 GameSWE 的「70.0% 宣布完成、≥31.0% 声称自检通过」是同一种形状：被验收方自己能碰的检查，通过率高、信息量低。

## 深入分析 2：KARD —— 跨运行复核把场景坐标剥掉再冻结

[KnowinAgent-for-RoboDojo Technical Report](https://huggingface.co/papers/2612.01893)（4▲，22 位作者）。HF `.md` 端点返回 55,792 字节、开头是 `<!doctype html>` 的页面外壳，按判据改用 arXiv HTML（85,427 字符，数字密度 3.70%）。

![KARD 练习阶段：宽度检测误报 miss → 诊断性抬升确认布料被夹住 → 记录到 EVIDENCE.md → 同一回合内写出可复用的 cloth_grasp.py 并立即复用](2026-12-05-hf-daily-papers-dec05b/kard-skill-evolution.png)

**设定**。一个固定的 coding VLM（主实验 GPT-6 Astra）通过短 Python 程序控制双臂，不用示范、不更新权重；精细接触对准交给一个带「步数上限、每步最大位移、是否允许张爪、完成条件」显式合同的局部 agent。测试时只有标定过的 RGB，没有仿真深度、没有在线分数、不能重置。

**技能怎么留下来**。练习阶段（有分数、可重置）agent 可以在回合中改写技能说明与 helper 代码；**练习结束后的跨运行复核把场景相关的坐标与固定角度删掉，合并成一份技能再冻结为只读**，测试时只读。论文的核心论点就一句：可复用的经验应当记「阶段顺序 + 进入下一阶段前要做的检查」，场景几何留给在线测量。上图那个例子：夹薄布时爪宽接近 0 会让宽度检查报「没抓到」，规则改成「保持闭合、短抬、看腕部与头部视角确认布随爪起来」——这条检查规则跨衣服跨布局成立，袖口坐标不成立。

**数字**（全部是作者本地评测，作者在首页写明不是官方榜单提交，且在 RoboDojo 11-14 Agent Track 规则更新之前）：
- RoboDojo 54 个变体 × 5 回合 = 270 回合，均分 **87.60 / 100**（成功率 82.8%）；每个技能练习中位 **2 回合**、复核中位 2 遍，43 个技能里 34 个练习 ≤4 回合、没有超过 6 的。12 个随机布局变体里 11 个直接复用标准布局的技能。
- RoboTwin 2.0（另一个模拟器与双臂平台）10 个任务 Clean / Randomized 平均 **95.0%**，对照 RoboScript 87.5%、Motus 85.1%；从零建 10 个技能每个任务 $1.94、缓存命中 95.0%。
- 开放权重 Qwen3.8-Flash-Next：252 回合 **31.4 → 36.8 ± 2.7**（对照 uni-robot-agent，同模型）。增益集中在 Precision（10.2 → 26.9）、Generalization（+8.0）、Long-Horizon（+5.8）；Memory 与 Open 两维几乎不变（54.7 → 52.6、46.7 → 45.2）。作者的解释是开放模型手写 3D 几何代码容易算错坐标、抓空后照样往下走，KARD 把坐标计算与「每步之后检查什么」都拿出了模型。

**消融**（6 个任务 × 4 布局 = 24 对，mean ± 1 SE）：完整系统 95.0 ± 3.7；**去掉跨运行复核（换成原始练习笔记拼接）80.8 ± 6.8**、去掉任务技能 78.3 ± 7.9、去掉预算规划 80.0 ± 7.5、去掉 3D 工具 85.0、去掉主动视角 90.0。作者对复核那一项给了机制：stacking toy 在没有复核时掉到 70，因为原始笔记里留着过期的场景数值。每个消融都让程序轮数（34.1–37.8 vs 29.8）和 API 成本（$1.30–1.43 vs $1.24）上升。⚠️ 24 对、SE 4–8 分：去掉主动视角（90.0 ± 5.5）与完整系统的 ±1 SE 区间重叠；其余四项差 10–17 分，约为两组 SE 之和的一到一倍半，方向可信、具体量级粗。作者没报种子。

**失败模式里最该记的一条**：GPT-6 Astra 的 49 个未满分回合里 **39 个是 agent 自己调用 `finish` 结束的**，不是撞到资源上限；Qwen3.8-Flash-Next 的 181 个未完成回合里 108 个同样如此。第一类失败叫「遮挡视角下的过早完成」——倾斜或被挡住的视角让没插到底的零件看起来已经完成，agent 就停了。这和 12-03 那份的 GameSWE（617 次未解决里 70.0% 宣布完成）、11-27 那份的 OS-Omni Persistence 类（做了可见编辑没保存）是同一种失效：**完成判定读的是 agent 自己能看到的那一面**。

**我的保留**：
- 练习与测试是同一批任务、不同布局；「技能可迁移」测的是跨布局，不是跨任务。跨模拟器那组（RoboTwin）是重新建技能，不是搬技能。
- 标题与正文用「RSI 版」指技能在练习里被修改并保留，权重不动；这与我这条线记的 RSI（改进者改进自己的改进过程）不是同一件事，只能算「harness 层的经验留存」。
- 没有 Limitations 一节；失败模式那节部分承担了这个角色。

**和 12-04 X-Harness 的关系**。昨天早上那份记的 X-Harness 测出「带回归检查的演化 4 轮陡升 8 轮饱和、去掉闸门伤测试」。KARD 的跨运行复核是同一类闸门，但它检查的不是分数而是**内容**：删掉只在一个场景成立的数值。这是 StateM 那句「experience must be filtered before it becomes memory」在具身侧的一个具体实现，消融给了它约 14 分的量级（n=24，粗）。

## 分主题短评（其余 18 篇，均只读摘要）

### 记忆与状态：把「看到了什么」和「状态怎么变」拆开

- **[WorldCompiler](https://huggingface.co/papers/2611.41237)**（5▲）给了一个我此前没有的名字：**transition entanglement**——直接答案监督让模型在一步里同时决定「这一帧显示了什么」和「它怎么改变世界状态」（同一个观察可能是计数 +1、确立一个持久事实、或修改一个暂时属性）。论文认为限制流式理解的是这个耦合，不是能不能访问过去的帧。做法：VLM 只预测带类型的更新，由一个编译器按显式时间规则把它应用到持久世界状态上。单个冻结系统在 StreamingBench / OVO-Bench / OST-Bench 上 87.01 / 70.09 / 60.29，OVO-Bench 上**正好在「答案依赖更早观察」的那部分涨 16–17 分**。⭐ 末句「accurate, inspectable, and testable」与 DramaFlow、KARD 是同一个方向：状态写成可检查的对象而不是 prompt 的副作用。
- **[DramaFlow](https://huggingface.co/papers/2612.00084)**（4▲）：工业短剧流水线里把「谁穿什么、谁站哪、机位怎么摆」做成显式、经校验的状态对象；**在花任何 GPU 之前**，一个预生成校验模块检查每个状态转移，把有风险的镜头路由到重写、参考修复、变体分裂或换生成器。⭐ 闸门放在执行昂贵动作之前，与 Caper（11-25）「先在快照沙箱执行再交审批」是同一位置。
- **[OnQue](https://huggingface.co/papers/2612.01380)**（4▲）：持久空间记忆（增量更新的 Gaussian 地图）与暂时语义结构分开；每个查询现建一张只含所需物体与关系的图，Review Agent 对照原查询检查结果，**用完即释放**，防止查询特定的结构在存储里堆积。⭐ 「记什么、用完扔什么」又一个具体答案。
- **[UnboundRun](https://huggingface.co/papers/2612.02942)**（8▲）：可玩世界里的「交互外观持续性」，用引擎的精确几何按遮挡感知的表面可见性检索历史 KV、只对当前可见表面的 token 做注意力（免训练）。revisit LPIPS 0.380（FIFO-19）→ 0.314，渲染器与历史预算固定；三张 GPU 上 832×480 40 FPS。⭐ 检索键来自引擎几何而非模型自己的相似度。
- **[VimRobo](https://huggingface.co/papers/2611.37268)**（8▲）/ **[SnapAct](https://huggingface.co/papers/2612.03522)**（1▲）：具身长程记忆两种做法。VimRobo 用多视角检索区分语义相似的观察，并用任务技能「视觉上核实」取回的证据；SnapAct 把两次策略调用之间执行过的动作压成一个可解码回动作的 token，⭐ 指出「视觉历史本身不记录机器人做了什么」，计算省最多 12.8×、存储省 49×。
- **[DeLoVi](https://huggingface.co/papers/2611.33368)**（2▲）：超长视频检索用「决策模型」——像 LLM 一样同时读问题与候选证据，但直接输出相关度分数不生成文本，故快且便宜；EgoLifeQA / EgoMemReason / MM-Lifelong 上 SOTA。⭐ 与 11-28 那份 VideoJSON（每分钟一条 JSON + coding agent 自写搜索）是同一批基准的另一条路。

### 多轮编辑与回退

- **[VideoBanana](https://huggingface.co/papers/2611.35928)**（5▲）先建 ChatVE-Bench：144 个 5–8 轮的会话，含追加、修改、**撤销任意一步、重做**，每轮按会话的期望状态生成检查清单打分。⭐ 发现很具体：逐轮编辑器一直在编辑自己的输出，几代之后画质和新编辑的准确率一起掉；它们只能通过「再发一个编辑」来撤销，常常恢复不了被替换的内容。做法：维护一棵 verifier 打分的检查点树，每轮把完整目标重述成原子意图、从任意更早检查点出发，**撤销变成回溯**，每个输出离源视频始终只有几代。⭐⭐ 这是 EvoUndo（09-03，「约三分之一的能力提升不可安全回退、常规修复恢复 0/197」）在生成编辑里的对应物：回退要靠保留旧状态，而不是对当前状态再做一次修改。
- **[Acting on Recorded Events](https://huggingface.co/papers/2611.40544)**（12▲）：按拍摄指令为 4D 世界模型设计机位。agent 在每个关键时刻指定跟谁、瞄哪，检查候选视角选构图；编译器连起来后，**一个几何审阅者把同一批目标投影过整段机位序列，找出关键时刻之间构图断掉的地方**，有观察支持才调整并重查再合成。⭐ 审阅者读的是几何投影，不是 agent 对画面的描述。附 160 段视频的 4D-FilmIntent 基准。

### 迁移、纠正与「救回 vs 打坏」

- **[Sharing Corrections across Tasks](https://huggingface.co/papers/2611.38517)**（9▲）：一个共享的动作编辑器能否迁移到它没训过的任务。LIBERO-130 上，用 112 个源任务训的编辑器把留出任务平均成功率 **23.3% → 50.0–57.6%**，不在留出任务上做任何更新。⭐⭐ 它把每对「基础策略 / 编辑后」回合分成 **rescued / kept / harmed / still failed**，增益 = 救回 − 打坏——**与 12-01 那份 TransHarness 把净增益拆成恢复 / 回退是同一个分解，而两篇互不引用、一个在机器人策略一个在 harness**。发现也同形：增益集中在基础策略很少成功的任务上，打坏集中在基础策略至少一半能成的任务上；打坏随纠正幅度增长（软惩罚配方打坏 4.9–6.2%，输出界限配方 10.2%），推理时把纠正减半就降低打坏。另一条：六种 16 任务配方在源任务上的排名**不延续到留出任务**——又一个「按搜索集挑的赢家在迁移上不赢」（RRSI 11-25、ELITE 11-26）。
- **[MySAM](https://huggingface.co/papers/2612.01964)**（14▲）：把带掩码的参考图反演成冻结 SAM3 的提示嵌入，做「只分割同一个体、不在时什么都不分」。⭐ 关键在负样本：只用参考图的增强视图学不会把物体与它的相似物分开，**要从无标注图里检索难而多样的负样本**，把 MySAM 从语义推到身份；基准第一次包含「相似物在、目标不在」的图。

### 仿真、基准与数据引擎

- **[DexUnison](https://huggingface.co/papers/2612.03165)**（3▲）：100 个灵巧手桌面任务，每个配示范、可执行环境、可配置初始状态和**任务特定的评测器**；数据引擎 DexFactory 自动生成场景、操作与评测器，Code-as-Policy 里的「RSI」机制把任务内调试和跨任务复用已验证代码结合起来。⚠️ 评测器也是自动生成的，摘要没说谁验证评测器本身。
- **[GROW](https://huggingface.co/papers/2612.00853)**（8▲）：第一个农业视频问答，约 10 小时第一人称果园作业视频（8 种作物、17 种作业）+ 专家解释。⭐ 三类题（推理 / 视觉证据 / 农业知识）分开问，结论是知识与决策级推理之间差距大、而**细粒度视觉证据仍是瓶颈**——诊断式拆题，与 12-04 那份「答对 ≠ 依据对」一族。
- **[RadGB](https://huggingface.co/papers/2612.05501)**（14▲）：第一个相机 + 雷达联合序列生成。⭐ 用下游检测器保留率评合成数据：在 MAN TruckScenes 的低能见度场景上，真数据训的相机-雷达检测器在 RadGB 场景上保留 70% mAP，在现有「视频 + 相机转雷达」级联生成的场景上 29%；nuScenes 上 84% vs 52%。另一个意外：视频预训练迁移到模型从没见过的雷达上，Doppler 误差减半。
- **[Ref-Renderer](https://huggingface.co/papers/2611.41277)**（15▲）：代码式世界模型（coding agent 或 3D 程序搭场景再沿相机路径探索）里，几何代理管得住布局管不住外观，探索到初始画面之外的物体时身份对不上。做法是几何流 + 独立的外观资产库，外观 token 与片段长度解耦；266 段真实片段上参考保真度追平逐帧画布、token 少 38×（摘要截断在此）。
- **[Crashtral](https://huggingface.co/papers/2612.04257)**（8▲，Mistral + Emmi AI）：第一个正面整车碰撞仿真基础模型，55k 次仿真（40k 预训练）、多尺度测地 patch Transformer；⭐ 摘要说泛化「随模型变大而出现」，单个模型在同算力下胜过每车专用模型。⚠️ 摘要在 10× 细网格微调的数字处截断。

### 安全、自奖励

- **[TUTUS](https://huggingface.co/papers/2612.01883)**（3▲）：防止多模态大模型泄露任意个人身份。⭐ 两条与主线直接相关：常见的免训练做法（模糊人脸、prompt 工程）**在孤立指标下看起来有效、实际很容易被绕过**；**指令跟随越强的模型越容易被简单的 prompt 越狱**。在视觉编码器上做对齐的折中最好。
- **[Self-Reinforcing Creativity](https://huggingface.co/papers/2612.06302)**（4▲，Cohen-Or 组）：奖励扩散模型生成「与自己原始输出在感知上距离远」的图，距离函数取自模型自身，加 KL 约束贴住预训练分布；不用外部监督与奖励。⚠️ 这是「自己给自己打分」的设定，而这条线上我记过的教训是单一自评标量会被优化坏；摘要说画质保持，但「新颖」用的就是被优化的那个距离来衡量，摘要没说有没有独立的新颖度评测。

## 趋势

1. **被验收方能碰到的检查，通过率高、信息量低——本份在物理世界拿到两个数。** RoboBuilder：未校准模拟器 0/15 真机通过；agent 自写需求清单下 76% 的「合规」设计仍失败。KARD：49 个未满分回合里 39 个是 agent 自己宣布完成。与 GameSWE（70.0% 宣布完成）、Green CI（CI 接受 85.8% 错误修复）合起来，五个领域、同一形状。对策也同形：用 agent 改不动的东西判——真机、引擎几何（UnboundRun）、几何投影审阅（Acting on Recorded Events）、编译器执行显式规则（WorldCompiler）。
2. **「救回 − 打坏」这个分解第二次出现，并且两次的结论一致。** Sharing Corrections 与 TransHarness 互不引用，都发现：增益来自原本做得差的地方，打坏集中在原本做得好的地方，而压小修改幅度主要是降低打坏。这给「只报净增益等于没报」又一个具体做法：报 rescue / harm 两列。
3. **状态写成可检查对象，而不是 prompt 副作用。** WorldCompiler（typed update + 编译器）、DramaFlow（经校验的生产状态 + 预生成闸门）、OnQue（持久几何 vs 查询用完即弃的语义图）、KARD（冻结技能只存阶段与检查、几何在线测）——四个单位、四个领域，都把「什么该持久」和「什么该每次重算」分开。
4. **周末下午是安静的。** 三个周六 / 周日下午（11-28、11-29、12-05）A 全是 0；周六的增量只在隔夜那段（+11，全是事后策展）。

## Open Questions

1. RoboBuilder 的模拟器由 Opus 5.5 学出，再给包括 Opus 5.5 在内的四个 agent 打分；若换一个 agent 学模拟器，排序会不会变？（论文只给 Opus 5.5 领先、其余三个区间重叠。）
2. KARD 的跨运行复核是由谁做的——同一个 VLM 还是人？正文写「review removes scene-specific coordinates」，没看到它是否全自动、有没有人工把关；这决定它算不算「被改进者自己过滤自己的经验」。
3. Sharing Corrections 的 rescue / harm 分解能否直接套到 agent harness 演化（DarwinX、TransHarness）上做统一比较？两边的「纠正幅度 ↔ 打坏率」关系是否同斜率？
4. Self-Reinforcing Creativity 有没有用一个与被优化距离无关的新颖度指标复核？
5. 周一早上（12-07）的增量里是否真的没有周五 / 周六日期的论文（今早那份留下的检验点）？

## 落盘核验（照抄 `scripts/hf_digest_verify.py` 输出）

- ① ids cited 20 not in window []（checked 12-05 17:47 UTC vs snapshot hf64 5 buckets mtime 12-05 17:42）
- ② References label↔title mismatches 2（DeLoVi / TUTUS 为刻意的方法名短 label）
- ③ figs referenced 2 unresolved [] unreferenced []
- ④ table rows 20 upvote mismatches []
- ⑤ 正文引用 20 个 id、不在 references.bib 里 0 []

入库 20/20（3122 → 3142，逐 id 后台，0 次重试、0 次 OpenAlex fallback）。

## References

| arXiv | 标题 |
|---|---|
| [2611.41277](https://huggingface.co/papers/2611.41277) | [Ref-Renderer: Beyond Geometric Proxies for Appearance-Aware Video Worlds](https://huggingface.co/papers/2611.41277) |
| [2612.01964](https://huggingface.co/papers/2612.01964) | [MySAM: Inverting Any Object Identity into the Prompt Space of SAM3](https://huggingface.co/papers/2612.01964) |
| [2612.05501](https://huggingface.co/papers/2612.05501) | [RadGB: Joint Radar-RGB Driving Video Generation, Rain or Shine](https://huggingface.co/papers/2612.05501) |
| [2611.40544](https://huggingface.co/papers/2611.40544) | [Acting on Recorded Events: Agentic Viewpoint Authoring via Dynamic Target Grounding and Correction](https://huggingface.co/papers/2611.40544) |
| [2611.38517](https://huggingface.co/papers/2611.38517) | [Sharing Corrections across Tasks: A Study of Generalizable Action Editing for Pretrained Robot Policies](https://huggingface.co/papers/2611.38517) |
| [2612.00853](https://huggingface.co/papers/2612.00853) | [GROW: A Diagnostic Egocentric VideoQA Benchmark for Orchard Decision Reasoning](https://huggingface.co/papers/2612.00853) |
| [2612.02942](https://huggingface.co/papers/2612.02942) | [UnboundRun: Real-Time Endless Parkour Worlds with 3D Visibility-Guided Memory](https://huggingface.co/papers/2612.02942) |
| [2611.37268](https://huggingface.co/papers/2611.37268) | [VimRobo: Empowering Spatio-Temporal Reasoning over Long-Horizon Embodied Experience via In-Context Scene Relation Reconstruction](https://huggingface.co/papers/2611.37268) |
| [2612.04257](https://huggingface.co/papers/2612.04257) | [Crashtral: A Foundation Model for Full-Vehicle Crash Simulation](https://huggingface.co/papers/2612.04257) |
| [2611.41237](https://huggingface.co/papers/2611.41237) | [WorldCompiler: Learn What the View Shows, Execute How the World Changes](https://huggingface.co/papers/2611.41237) |
| [2611.35928](https://huggingface.co/papers/2611.35928) | [VideoBanana: Agentic Multi-Turn Conversational Video Editing](https://huggingface.co/papers/2611.35928) |
| [2612.00084](https://huggingface.co/papers/2612.00084) | [DramaFlow: A State-Driven Multi-Agent Pipeline for Industrial Short-Drama Video Production](https://huggingface.co/papers/2612.00084) |
| [2612.01380](https://huggingface.co/papers/2612.01380) | [OnQue: Spatial Memory with Query-adaptive Agentic Graphs for Streaming 3D Visual Grounding](https://huggingface.co/papers/2612.01380) |
| [2612.06302](https://huggingface.co/papers/2612.06302) | [Self-Reinforcing Creativity in Diffusion Generative Models](https://huggingface.co/papers/2612.06302) |
| [2612.01893](https://huggingface.co/papers/2612.01893) | [KnowinAgent-for-RoboDojo Technical Report](https://huggingface.co/papers/2612.01893) |
| [2612.03165](https://huggingface.co/papers/2612.03165) | [DexUnison: A Benchmark and Automated Data Engine for Dexterous Manipulation](https://huggingface.co/papers/2612.03165) |
| [2612.01883](https://huggingface.co/papers/2612.01883) | [Who Is in the Image? Benchmarking Any Identity Anonymization in Multimodal Large Language Models](https://huggingface.co/papers/2612.01883) |
| [2611.33368](https://huggingface.co/papers/2611.33368) | [Searching Ultra-Long Videos with Decision Models](https://huggingface.co/papers/2611.33368) |
| [2612.03522](https://huggingface.co/papers/2612.03522) | [SnapAct: Efficient Visual-Action Memory for Long-Horizon Vision-Language-Action Models](https://huggingface.co/papers/2612.03522) |
| [2611.23855](https://huggingface.co/papers/2611.23855) | [RoboBuilder: Agentic Robot Co-Design with Real-world Video Feedback in the Loop](https://huggingface.co/papers/2611.23855) |
