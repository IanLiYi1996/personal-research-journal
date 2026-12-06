# HF Daily Papers：12/06 当日第二跑（A = 0，清掉 12-02~12-04 最后 20 篇残留）

> **类型**：当日第二跑（12-06 周日 17:41 UTC，systemd `digest-hf-pm` 触发）。早上那份是 [[2026-12-06-hf-daily-papers-dec02-dec06]]（07:57）。
> **读取时刻**：12-06 17:42 UTC，快照 `~/fetch-cache/hf66/`；基线 `~/fetch-cache/hf65/`（mtime 12-06 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 补回，此后每天两跑。本次 `date -u` 是 12-06 17:42，`runlog check` 报 `RUNLOG OK`，早班 07:57 正常跑完，所以这是 12-06 的第二份，后缀 `b`。

## Context

### 桶读数（id 集合差）

| 桶 | 12-06 07:58 | 12-06 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-02（周三） | 88 | 88 | 0 | 0 |
| 12-03（周四） | 64 | 64 | 0 | 0 |
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | 0（`[]`） | 0（`[]`） | — | — |

窗口唯一 **230** 篇，跨桶移动 0。两次快照共有的 230 篇 upvote 逐篇比 **45 涨 / 0 跌 / 185 平**。

### 抓取前写下的预测

写在 `hf66/PREDICTION.txt`，在 `curl` 之前：

> 三个工作日桶各 +0、区间 [0,2]；两个周末桶点 0、区间 [0,5]；**A 点 0、区间 [0,6]，A > 6 即算错**；消失 0–1；新 id 里没有 12-05 / 12-06 日期的；**B 应当正好是 20（早上的 41 减掉已写的 21），B ≠ 20 + A 即算错**。

**实测**：五个桶全部不动、A = 0、消失 0、B = 20。五条可证伪项都没破，最后一条是对去重对照集的检验（它要求早上那份引用的 21 个 id 都被这次的正则抓到），也过了。

按「短窗口读数无论 0 还是非 0 都记」，本周非首读增量序列：+28 / +36 / +31 / +17 / +22（工作日下午）· +11（周五→周六隔夜）· +0（周六下午）· +0（周六→周日隔夜）· **+0（周日下午）**。非假日周的周末三个读数全是 0，与感恩节周 11-28 / 11-29 四个周末读数相同。周末两天 HF 策展层没有动过这五个桶。

⚠️ 12-05 早上留的检验点（「周一早上的增量里不会有周五或周六日期的论文」）明早才能看。

### 去重

- **A**（相对 `hf65` 新出现的 id）＝ **0**
- **B**（不在 11-26 以来 HF digest 已引用 id 里）＝ **20**
- **B − A ＝ 20**，A∖B ＝ 0

`A ≠ B`，不涉及两种「A = B」的成因。20 篇全是 12-02 ~ 12-04 桶里此前几份没写的残留；早上那份说过这 20 篇「以 3D 重建与视频生成为主、不再追」。今晚没有任何新东西，所以本份把这 20 篇全部列出，这三个桶的残留就此清零（12-02 桶明早随五桶窗口滑出）。

### 项目 / 单位聚合

- **STLoD-GS 与 PerturbGS 同组**：都有 Weeyoung Kwon 与 Jihyong Oh。
- **DDMD-V 与 CoRest** 共一位作者（Ming-Hsuan Yang），只记共作者，不算同一项目。
- 其余 16 篇作者列表两两无交集 ⟹ 约 **18 个单位**。

本份主题分布：3D / 4D 重建与渲染 9 篇、视频 / 音视频生成 4 篇、具身 2 篇、扩散方法 2 篇、文档 / 地图 2 篇、物理 / 天文 2 篇（有重叠）。这是残留的构成，不是当周 HF 的主题分布：前几份按主线挑走了 agent / 评测类，剩下的自然偏视觉。

## 论文总览表

| # | arXiv | 标题（中译） | ▲ | 桶 | 主题 |
|---|---|---|---|---|---|
| 1 | [2612.03230](https://huggingface.co/papers/2612.03230) | STLoD-GS：测试时按需加密的时空细节层级 4D 高斯 | 10 | 12-03 | 4D 重建 |
| 2 | [2611.40556](https://huggingface.co/papers/2611.40556) | DriveRender：几何约束的自回归驾驶场景生成式渲染 | 9 | 12-02 | 驾驶 / 渲染 |
| 3 | [2611.41722](https://huggingface.co/papers/2611.41722) | Stable3R：用稳定几何参照做流式 3D 重建 | 8 | 12-02 | 3D 重建 |
| 4 | [2612.00215](https://huggingface.co/papers/2612.00215) | GRAVITY：物理一致的音视频物体移除 | 7 | 12-03 | 音视频 / 反事实 |
| 5 | [2611.36991](https://huggingface.co/papers/2611.36991) | Rattan：用结构化离散 flow 生长网格 | 5 | 12-02 | 3D 生成 |
| 6 | [2611.38485](https://huggingface.co/papers/2611.38485) | RAD：表示增强的扩散模型 | 3 | 12-02 | 扩散 |
| 7 | [2612.06298](https://huggingface.co/papers/2612.06298) | DDMD-V：把均匀离散扩散蒸馏成一步视频生成器 | 3 | 12-04 | 视频 / 蒸馏 |
| 8 | [2611.41664](https://huggingface.co/papers/2611.41664) | 双摄多参照手机超分 | 2 | 12-02 | 图像 |
| 9 | [2611.38546](https://huggingface.co/papers/2611.38546) | cosmicjellyfish：宇宙学巡天的 Fisher 矩阵与蒙特卡洛预测 | 2 | 12-02 | 科学软件 |
| 10 | [2612.01501](https://huggingface.co/papers/2612.01501) | Stereo Geometry Transformer：全分辨率双目匹配 | 2 | 12-02 | 3D / 双目 |
| 11 | [2610.19520](https://huggingface.co/papers/2610.19520) | Spectral World Renderer：统一的 3D 高光谱解混 | 2 | 12-02 | 3D / 高光谱 |
| 12 | [2611.39362](https://huggingface.co/papers/2611.39362) | PerturbGS：用相机扰动做快速可扩展高斯重建 | 2 | 12-02 | 3D 重建 |
| 13 | [2612.03722](https://huggingface.co/papers/2612.03722) | 遮挡视频的运动扩散测试时自监督 | 2 | 12-03 | 人体运动 |
| 14 | [2612.03578](https://huggingface.co/papers/2612.03578) | Complete3D：统一的 3D 场景重建与补全 | 2 | 12-04 | 3D / 具身 |
| 15 | [2612.01086](https://huggingface.co/papers/2612.01086) | Contact-WAM：几何与触觉统一的 world action model | 1 | 12-02 | 具身 |
| 16 | [2611.10746](https://huggingface.co/papers/2611.10746) | RoadState：百度地图车道级地图更新的视觉语言系统 | 1 | 12-02 | 多模态 / 生产系统 |
| 17 | [2612.02445](https://huggingface.co/papers/2612.02445) | CoRest：几何引导的多视角图像修复 | 1 | 12-02 | 图像修复 |
| 18 | [2612.02329](https://huggingface.co/papers/2612.02329) | PhysGenHOI：物理条件的手物交互视频生成 | 1 | 12-04 | 视频 / 物理 |
| 19 | [2612.03383](https://huggingface.co/papers/2612.03383) | D²RO：局部-全局双关系的阅读顺序预测 | 1 | 12-04 | 文档 |
| 20 | [2611.40361](https://huggingface.co/papers/2611.40361) | 量子负性满足一夫一妻关系 | 0 | 12-02 | 量子信息 |

两篇深读按主线选，不按 upvote：RoadState（1▲）是本窗口唯一一个生产部署、有人工审核与成本数字的多模态系统；GRAVITY（7▲）的结果表里有一个「什么都不做」的零基线，而它打败了几乎所有对手。

## Deep Dive 1：RoadState —— 百度地图自 2025-03 起在 360+ 城市跑着的 VLM，增益来自状态与约束而不是模型大小

**[RoadState: A Domain-Prior-Enhanced Vision-Language System for Industrial-Grade Lane-Level Map Updating](https://huggingface.co/papers/2611.10746)**（1▲，百度地图）。全文取自 HF `.md`（63,694 字节真内容，不是 HTML 外壳）；表格在 `.md` 里没渲染，数字从 arXiv HTML v2 抽出（保留 `alttext`）。

### 问题与系统

任务是从众包单目前视图像里读出结构化车道状态，供地图变更检测使用。这是离线批处理，不是车载感知，所以延迟预算宽、**可审计性与每帧成本是硬约束**。作者在把逐帧感知模型接进日更流水线时撞上四个需求，系统设计就是从这四条倒推出来的：

| 需求 | 失效形态 | 对策 |
|---|---|---|
| R1 结构有效 | 3 车道的路预测出「自车在第 4 道」，单看每个字段都合理 | DAG 约束监督 Geo-CoT ＋ 确定性约束检查 |
| R2 时间稳定 | 短暂遮挡下车道数来回跳，下游把跳变当成真实道路变化 | 把上一帧的符号状态 s_{t−1} 喂回模型 |
| R3 可审计 | 只给最终标签，审核员只能从头看整幅画面 | 输出结构化 JSON ＋ 推理轨迹 |
| R4 成本 | 每帧都跑重模型或都人审太贵 | 级联：约 85% 帧给轻量分类器，约 15% 难例给 8B VLM |

![RoadState 系统总览](2026-12-06-hf-daily-papers-dec06b/roadstate-system-overview.png)

*图：RoadState 的部署形态（论文 Fig. 2）。约 85% 的帧走轻量模型、约 15% 走 RoadState-VLM；两路输出同一个 JSON schema，再过一道与 Geo-CoT 同源的 DAG 约束检查；违反约束或低置信的送人工审核台，审核修正回流成 Geo-CoT 训练数据。*

模型是 Qwen3-VL-8B-Thinking + LoRA。输入是 `[I_{t−1}, s_{t−1}, I_t]`，先生成 Geo-CoT（Observation → Topology → Localization → Constraints 四节点 DAG），再输出 JSON 状态。每 5 帧重置一次自回归，防止早期错误一路传下去。

### 结果

主表（RoadSceneState 测试集，六个维度的 Accuracy）：

| 模型 | 车道数 | 自车道 | 结构可行 | 车辆可行 | 障碍可行 | 全局可行 | 均值 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | 52.49 | 67.26 | 78.19 | 94.22 | 99.83 | 77.34 | 78.22 |
| LLaVA-1.5-7B | 86.33 | 94.18 | 91.56 | 93.08 | 98.61 | 88.82 | 92.10 |
| Qwen3-VL-4B-Thinking | 90.20 | 92.50 | 91.80 | 93.50 | 99.40 | 85.20 | 92.10 |
| **RoadState-VLM（8B）** | **91.90** | **94.60** | **94.31** | **95.15** | 99.70 | **90.34** | **94.33** |

消融把增益拆开了（均值 Acc）：

| 配置 | Geo-CoT | 历史状态 | 均值 |
|---|---|---|---|
| M2 单帧 + CoT | ✓ | 单帧 | 81.83 |
| M3 多帧直接预测 | × | 多帧 | 88.71 |
| M4 完整 | ✓ | 多帧 | 94.33 |
| Instruct-8B 无 CoT | × | 多帧 | 86.50 |
| Instruct-8B + Geo-CoT | ✓ | 多帧 | 92.95 |
| 去掉 Logical Override | ✓ | 多帧 | 91.82 |
| 换 4B 骨干 | ✓ | 多帧 | 92.10 |

作者自己在 Lessons 一节把账写清了：**4B → 8B 只 +2.23；加历史状态 +12.50（M2→M4）；加 Geo-CoT +5.62（M3→M4）**，在 Instruct 骨干上 Geo-CoT 也给 +6.45。他们的结论是「显式领域约束与时间上下文修结构错误比加大模型有效」。

生产侧数字：自 2025-03 部署、覆盖 360+ 城市、压测下推理完成率 >99%；审核员吞吐从每人日 800 张到 1,150 张（+43.8%），单图人工成本 −30.4%，这一环节总成本约 −30%。

### 我读出来的几件事

**① 延迟由推理 token 决定，不由参数量决定。** 一次两帧状态转移 23.55 s：图像编码 0.83 s、Geo-CoT 生成 18.20 s（约 485 token）、JSON 4.52 s。换成 4B 只降到 22.6 s，FPS 0.085 → 0.088，准确率却掉 2.23。这与本仓库记过的「算力分配」那条线一致：在这条流水线里能省钱的是路由（85/15），换小模型省不下来。作者原话是「refining the triage criteria for escalation proved just as impactful for overall cost and quality as improving the VLM itself」。

**② 「均值 94.33」里有一个几乎不提供信息的维度。** 障碍可行这一维所有模型都在 98.6–99.8%，而 Qwen2.5-VL-7B 准确率 99.83% 时宏召回只有 66.67，等于全猜多数类。均值把这一维和其他五维等权平均，抬高了所有模型的数，也压缩了差距。看宏召回更有区分度：RoadState 障碍维召回 99.85，Qwen2.5-VL 66.67。作者在正文里引的也是召回（99.85% Recall），这点处理是对的，只是标题数字用的仍是均值准确率。

**③ 审核员看到的推理轨迹，是用答案训练出来的。** Geo-CoT 的训练数据是 GPT-5.2「逆向蒸馏」的：老师拿到上一帧、当前帧、上一状态，**以及目标真值 s_t^GT**，然后写一段「为什么会得到这个转移」的证据推理。学生推理时看不到真值，这一点论文写明了。问题在下游：R3 说审核员要靠「简洁的视觉理由」快速核对，而学生学到的是「给定结论写出一段像样的理由」。部署时它对自己的预测也会写出同样像样的理由，不管预测对不对。

论文没有测轨迹是否忠实于模型的实际决策（例如轨迹说「看到三条车道线」而 JSON 输出 4 车道这类不一致率，或在错误样本上审核员被轨迹误导的比例）。审核员吞吐 +43.8% 可以有两种来源：理由让核对更快，或理由让审核员更容易放行。生产数字分不开这两者。这和 11-25 / 11-30 几份里记的「说的与做的脱节」、OPD 综述里「worked solution 作为特权信息」是同一个结构，只是这次它进了一个有人工闸门的生产系统。

**④ 但这个系统里真正承重的闸门不是轨迹，是确定性约束检查。** 进入人工审核的触发条件是「违反 DAG 约束 / 低置信 / 规则集没覆盖的拓扑」，三条都不读推理文本。约束检查读的是结构化 JSON，模型改不了检查规则。所以即便轨迹不忠实，「3 车道上自车在第 4 道」这类错误仍会被拦下。轨迹影响的是审核员看到之后放不放行，影响不到哪些样本被送去审核。这是本仓库 12-03 那份写过的判据（验收读的东西必须是被验收方改不动的）的一个正面实例。

**⑤ 证据强度的保留。**
- 测试集按 15:1:2 切 2,341 个片段，约 260 个片段；没有种子、没有区间。2 个点上下的差别（例如 4B vs 8B 的 2.23）在这个样本量下不一定稳。
- 基准 RoadSceneBench / RoadSceneState 是作者自己的前作。
- 「Logical Override」在消融表里出现（−2.51），我在正文里没找到它的定义，只看到「历史状态是软先验、当前帧证据清楚时可以覆盖」，不确定是不是同一个东西。
- 生产成本 −30% 没有给对照期或置信区间，是部署报告式的数字。

## Deep Dive 2：GRAVITY —— 物体移除之后的世界，以及「什么都不做」这个基线

**[GRAVITY: Physically Grounded Audio-Visual Object Removal](https://huggingface.co/papers/2612.00215)**（7▲，Yapeng Tian 组等，UT Dallas / Aalto / Toronto / Adobe）。全文取自 HF `.md`（102,719 字节），表格从 arXiv HTML 抽。

### 任务与数据

删掉画面里一个物体，世界状态就变了：原本被它挡住的球会继续滚、撞到别的材质、发出别的声音。现有视频物体移除方法能处理「删掉手，气球飘起来」，但处理不了**删除导致新的接触、以及新接触的声音**。

作者在 Isaac Sim 里把每个场景跑两遍（有 / 无目标物体），用模态合成加 GPU 波动方程求解器生成声音，得到 **IsaacWave：11,391 个场景、49.6 小时的音视频反事实配对**（训练 10,131 / 验证 420 / 测试 840），验证集与测试集每一对都人工看过、听过。另外录了 **52 对真实世界配对（IsaacWave-Real）**：同一个台面拍两次，一次有物体、一次拿掉。模型是在 LTX-2.5 上加两个控制分支（视觉 mask 管「哪里变」、音频 mask 管「何时变」），**只用仿真数据训练**。

![GRAVITY teaser](2026-12-06-hf-daily-papers-dec06b/gravity-teaser.png)

*图：论文 Fig. 1。真实场景里拿掉金属板：GRAVITY 生成木球落进碗里并发出陶瓷声，Gemini Omni 生成的球仍按原路线滚动。两个模型拿到相同的编辑描述。*

### 结果：先看第一行

IsaacWave 测试集（仿真 mask），节选：

| 方法 | PSNR↑ | LPIPS↓ | LSD↓ | CPRS↑ | KL PaSST↓ | DeSync↓ |
|---|---|---|---|---|---|---|
| **不编辑（原输入）** | 23.89 | **0.102** | **0.94** | 0.253 | **0.67** | **0.20** |
| VOID + MMAudio | 25.15 | 0.190 | 4.73 | 0.491 | 2.53 | 0.37 |
| AVED | 21.05 | 0.260 | 1.65 | 0.415 | 0.90 | 0.54 |
| MiniMax H3 | 16.58 | 0.320 | 2.03 | 0.401 | 0.99 | 0.30 |
| Gemini Omni Flash | 21.09 | 0.190 | 2.25 | 0.410 | 0.90 | 0.52 |
| InstructAV2AV（在 IsaacWave 上微调） | 25.88 | 0.114 | 2.08 | 0.569 | 0.98 | 0.23 |
| **GRAVITY** | **28.00** | **0.089** | **0.74** | **0.716** | **0.34** | **0.15** |

论文把「不编辑」这一行标为「for reference」，没有展开讨论。我把它当成一个零基线来读：**在 LPIPS、LSD、两个 KL、DeSync 这五列上，原样返回输入比 GRAVITY 以外的所有方法都好**（含三个在 IsaacWave 上微调过的方法）；PSNR 上它也超过了 8 个未微调方法里的 6 个（只输给两个 VOID 组合）。

这有两种读法，两种都有用：

1. **多数方法把音频弄得比不改更糟。** LSD 从 0.94（不改）涨到 1.65–5.72。VOID + Foley 这类「先改视频、再配音」的管线在音频列上全面劣于什么都不做。删掉一个物体后，大部分声音其实没变，乱改比不改代价大。
2. **这些指标对「改了多少」比对「改对了没有」更敏感。** 只有目标物体附近、删除之后的那一段该变，其余都应保持原样；任何全局重生成都会在不该变的地方被罚。所以这张表混合了「保留不该变的」与「生成该变的」两件事。CPRS（物理合理性）是唯一一列不编辑明显垫底（0.253）的，它才在测后一件事。

和本仓库 11-26 晚上那份的「不看视频的计时器打败已发表方法」（video-blind frontier）、11-26 早上那份的「世界模型几乎不比复制首帧好」是同一种检验：先问什么都不做能拿几分。GRAVITY 这张表恰好自带了这一行，而它是本窗口我见过把这个对照放进主表的唯一一篇。

### 真实数据与人评

- **噪声底报出来了**：真实两次拍摄在「删除尚未生效」的帧上 LSD 就差 0.92，而仿真配对只差 0.07。所以真实集只能当伪参考，作者因此改用人评与 VLM 评。
- **人评**：8 人、15 对、60 个盲测 A/B、三道注意力检查；GRAVITY 总体被偏好 **93.3%（95% CI 86.0–98.3，按参与者与配对 bootstrap）**。
- **VLM 裁判**：52 对、每对正反顺序各看一次，总体偏好 95.4%。两个裁判在细项上不一致：视频「移除」项上 VLM 只给 vs Gemini 66.3%，人给 89.2%；音频「移除」项 VLM 给 100%。作者给 VLM 看了真实目标录像作伪参考，理由是「没有参考时 VLM 仍难判断物体运动是否合理」。

### 保留

- 作者在结论里写明：**GRAVITY 依赖指令里显式描述的物理后果**（例如「球会滚到碗里」），不是自己推断后果。所以它测的是「按描述生成物理一致的音视频」，不是「预测删除后会发生什么」。标题里的 physically grounded 应按这个范围读。
- 人评只有 15 对，CI 下界 86%，偏好方向是稳的，幅度不能精确读。
- 基线里只有三个在 IsaacWave 上微调过，其余是零样本，跨行比较混着「是否见过这个分布」。

## 其余 18 篇（只读摘要）

### 3D / 4D 重建与渲染（9 篇）

- **[STLoD-GS](https://huggingface.co/papers/2612.03230)**（10▲）：4DGS 的细节层级被锁死在训练视频的时空分辨率上，放大或慢放就露馅。做法是测试时按需加密（Test-Time Densification），细节在渲染时生成而不是预存多级，避免存储上涨与级间跳变。
- **[PerturbGS](https://huggingface.co/papers/2611.39362)**（2▲，与 STLoD-GS 同组）：用相机扰动暴露几何歧义——训练前用扰动找出深度不一致的点云并删掉，训练中再用扰动做自适应加密；同时覆盖稠密视角（SfM 太慢）与稀疏视角（SfM 注册失败）。
- **[Stable3R](https://huggingface.co/papers/2611.41722)**（8▲）：流式重建的 KV-cache 因果结构让早期帧缓存信息贫乏，而位姿又锚定在第一帧，于是早期偏差不可逆地放大。改法是 lookahead 注意力把后续观测写回历史缓存、位姿锚定到前缀而非单帧。⭐ 这与 RoadState 的「每 5 帧重置」是同一个问题（自回归状态里的早期错误）的两种对策：一个回头修缓存，一个定期丢弃。
- **[DriveRender](https://huggingface.co/papers/2611.40556)**（9▲）：驾驶场景新视角合成。点云投影给出显式几何条件，作者的论点是几何约束够强，就可以大幅减少去噪步数而不掉保真度；配 coverage-aware warping 与分阶段蒸馏压住长序列外观漂移。
- **[Stereo Geometry Transformer](https://huggingface.co/papers/2612.01501)**（2▲）：全分辨率双目匹配的 scaling；分析指出瓶颈在迭代精化，直接加容量会训崩，用简化的 mixture-of-Laplace loss 稳定不确定性预测；ETH3D 零样本 Bad-1 误差 −42.3%。
- **[Complete3D](https://huggingface.co/papers/2612.03578)**（2▲）：统一重建与补全，区分「已观测表面 / 已观测空区 / 未知区」，在有观测支撑的区域加保留约束、只在未知区放开先验；⭐ 用更完整观测训出的教师监督稀疏扫描上的学生，并明说「不把不完整扫描当成完整真值」。
- **[Spectral World Renderer](https://huggingface.co/papers/2610.19520)**（2▲）：高光谱 3D 重建与材质解混一体化，训练不需材质标签；⭐ 基准 SWR-Bench 是一条 **coding-agent 流水线**按实测反射率生成八个世界。
- **[CoRest](https://huggingface.co/papers/2612.02445)**（1▲）：多视角修复，训练时用冻结的 VGGT 做跨视角对应，推理时不跑 VGGT；修好的视角又成为后续目标的参考。
- **[Rattan](https://huggingface.co/papers/2611.36991)**（5▲）：用连续时间马尔可夫链直接生成网格——Octree Flow 逐层展开顶点、Edge Flow 渐进插边，不需要序列化或学出来的连续隐空间。

### 视频 / 扩散（4 篇）

- **[DDMD-V](https://huggingface.co/papers/2612.06298)**（3▲）：第一个把均匀离散扩散视频模型蒸馏成一步生成的框架；从 URSA-1.7B 蒸出的学生一次前向生成 49 帧 320×512 视频；token 级 on-policy 分布匹配之外，在 FSQ 嵌入空间加时空对抗正则。
- **[RAD](https://huggingface.co/papers/2611.38485)**（3▲，Stephan Mandt 组）：把语义表示当潜变量放进去噪过程，推出的变分下界把现有表示对齐方法（REPA 一类）当特例；关键改动是「把对齐好的表示喂回去噪器」。ImageNet 256 无 CFG 下用 **1/70 的训练迭代**追平 SiT 7M 迭代的 FID（作者自报）。
- **[PhysGenHOI](https://huggingface.co/papers/2612.02329)**（1▲）：手物交互视频先写一段物理程序、在仿真里验证，再检索并拟合手部动作，二者合成 PhysState 去条件视频模型 ＝「生成之前先过一个不由生成器控制的检查」。
- **[运动扩散的测试时自监督](https://huggingface.co/papers/2612.03722)**（2▲）：同一段视频里某个肢体此处被遮、别处可见，就在可见处人为遮掉、用遮之前的 2D 位置监督重建，只更新视频专属的低秩 fast weights。

### 具身 / 生产系统 / 其他（5 篇）

- **[Contact-WAM](https://huggingface.co/papers/2612.01086)**（1▲）：10.5B 的 world action model，同时预测未来外观、3D 几何、语义特征、触觉与动作；触觉走 Mixture of Transformers 里单独的专家、可选输入；1,354 小时多形态数据 mid-train；ODE 解码器一次前向出一个动作块，比少步 flow 解码快 4.3×。
- **[D²RO](https://huggingface.co/papers/2612.03383)**（1▲，PaddleOCR 团队）：阅读顺序不是一个扁平排列，拆成「局部直接后继」与「全局相对顺序」两种关系。
- **[双摄多参照手机超分](https://huggingface.co/papers/2611.41664)**（2▲）：用多张不同步拍的长焦图覆盖广角全视场做参考超分。
- **[cosmicjellyfish](https://huggingface.co/papers/2611.38546)**（2▲）：Euclid 预测验证项目用过的宇宙学预测包，Fisher 矩阵与嵌套采样同一份配置；⭐ 两条路线（CAMB / CLASS、有限差分 / JAX 自动微分）互相验证，并公开 25 个验证配置的对比面板。
- **[Quantum Negativity Is Monogamous](https://huggingface.co/papers/2611.40361)**（0▲，单作者）：证明 He–Vidal 关于平方负性三方一夫一妻不等式的猜想对所有有限维成立。我无法评估证明，只记标题主张。

## 趋势

1. **「可审计」被写成生产系统的设计约束，而闸门读的是结构化字段。** RoadState 的四个需求里有一条就叫 Auditability；它的约束检查只读 JSON、不读推理文本。这比把推理轨迹当作审计证据更可靠（见 Deep Dive 1 ③④）。
2. **「什么都不做」这个对照第三次被放进主表。** GRAVITY 的不编辑行、11-26 的 video-blind 计时器、11-26 的复制首帧——三处都发现大部分方法打不过它。在「只有局部该变」的任务上，全局改写会在不该变的地方被罚。
3. **自回归状态里的早期错误**，同一窗口出现三种对策：Stable3R 回头修历史缓存、RoadState 每 5 帧重置并让人兜底、Complete3D 只在未知区放开先验。
4. **周末策展层完全静止。** 非假日周的周六、周日三个非首读增量都是 0，与感恩节周的四个周末读数相同。

## Open Questions

1. RoadState 的 Geo-CoT 轨迹在错误样本上是否与 JSON 输出一致？审核员吞吐 +43.8% 里有多少来自「更快核对」、多少来自「更容易放行」？论文没有给能区分两者的数据。
2. 「Logical Override」消融（−2.51）具体指什么机制？
3. GRAVITY 若不给物理后果描述、只给「删掉 X」，结果还剩多少？这才是 physically grounded 的那一半。
4. 周一早上的增量里会不会出现周五或周六日期的论文（12-05 留下的检验点）？

## References

| 论文 | 链接 |
|---|---|
| RoadState: A Domain-Prior-Enhanced Vision-Language System for Industrial-Grade Lane-Level Map Updating | [2611.10746](https://huggingface.co/papers/2611.10746) |
| GRAVITY: Physically Grounded Audio-Visual Object Removal | [2612.00215](https://huggingface.co/papers/2612.00215) |
| STLoD-GS: Spatio-Temporal Level-of-Detail 4D Gaussian Splatting via On-Demand Test-Time Densification | [2612.03230](https://huggingface.co/papers/2612.03230) |
| DriveRender: Geometry-Grounded Autoregressive Generative Rendering for Driving Scenes | [2611.40556](https://huggingface.co/papers/2611.40556) |
| Stable3R: Streaming 3D Reconstruction with Stable Geometric References | [2611.41722](https://huggingface.co/papers/2611.41722) |
| Rattan: Growing Meshes with Structured Discrete Flows | [2611.36991](https://huggingface.co/papers/2611.36991) |
| Representation-Augmented Diffusions | [2611.38485](https://huggingface.co/papers/2611.38485) |
| DDMD-V: Distilling Uniform Discrete Diffusion Models into a One-Step Video Generator | [2612.06298](https://huggingface.co/papers/2612.06298) |
| Dual-Camera Multi-Reference Smartphone Super-Resolution | [2611.41664](https://huggingface.co/papers/2611.41664) |
| cosmicjellyfish: Fisher-matrix and Monte Carlo forecasts for cosmological surveys in Python and JAX | [2611.38546](https://huggingface.co/papers/2611.38546) |
| Stereo Geometry Transformer | [2612.01501](https://huggingface.co/papers/2612.01501) |
| Spectral World Renderer: Unified 3D Hyperspectral Unmixing | [2610.19520](https://huggingface.co/papers/2610.19520) |
| PerturbGS: Fast and Scalable Gaussian Splatting via Camera Perturbations | [2611.39362](https://huggingface.co/papers/2611.39362) |
| Test-Time Self-Supervised Learning for Motion Diffusion from Occluded Videos | [2612.03722](https://huggingface.co/papers/2612.03722) |
| Complete3D: Unified 3D Scene Reconstruction and Completion | [2612.03578](https://huggingface.co/papers/2612.03578) |
| Contact-WAM: Unifying Geometry and Touch in World Action Models | [2612.01086](https://huggingface.co/papers/2612.01086) |
| CoRest: Multi-View Image Restoration with Geometric Guidance | [2612.02445](https://huggingface.co/papers/2612.02445) |
| PhysGenHOI: Physics-Conditioned Hand-Object Interaction Video Generation | [2612.02329](https://huggingface.co/papers/2612.02329) |
| D^2RO: Local-Global Dual-Relation Reading Order Prediction in End-to-End Document Layout Analysis | [2612.03383](https://huggingface.co/papers/2612.03383) |
| Quantum Negativity Is Monogamous | [2611.40361](https://huggingface.co/papers/2611.40361) |
