# HF Daily Papers：12/03 当日第二跑（周四桶 40 → 57）

> **类型**：当日第二跑（17:41 UTC，systemd `digest-hf-pm` 触发，周四）。上一份是 [[2026-12-03-hf-daily-papers-nov29-dec03]]（同日 07:57）。
> **读取时刻**：12-03 17:42 UTC，快照 `~/fetch-cache/hf60/`；基线 `~/fetch-cache/hf59/`（mtime 12-03 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。本次 `runlog check` 报 `RUNLOG OK`。

## Context

### 桶读数（id 集合差）

| 桶 | 12-03 07:58 | 12-03 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-29（周日） | `[]` | `[]` | — | — |
| 11-30（周一） | 74 | 74 | 0 | 0 |
| 12-01（周二） | 94 | 94 | 0 | 0 |
| 12-02（周三） | 88 | 88 | 0 | 0 |
| 12-03（周四） | 40 | **57** | **17** | 0 |

窗口唯一 **313** 篇，跨桶移动 0。两次快照共有的 296 篇 upvote 逐篇比 **130 涨 / 0 跌 / 166 平**（12-01 下午那次出现过 5 篇下降，这次没有）。

### 抓取前写下的预测

写在 `hf60/PREDICTION.txt`，在 `curl` 之前（17:43 写入）：

> 12-03 桶点 70、区间 [50,110]；A 点 32、区间 [10,60]；12-02 桶 88 → 88–93；消失 0–2；新 id 里 12-03 日期的 ≤3 篇。任何一项落到区间外即算错。

**实测**：12-03 桶 57、A = 17、12-02 桶 88（不动）、消失 0；17 个新 id 的 arXiv 日期是 12-01 ×6 / 11-30 ×3 / 12-02 ×3 / 11-26 ×2 / 11-27 / 11-29 / 10-30 各 1，**0 篇是 12-03**。五项都没破。两个点估计偏高（70 vs 57、32 vs 17）。周四下午 +17 / 9.7h，周一~周三分别是 +28 / +36 / +31，所以本周最低的一个下午落在周四；我拿前三天的均值估它，没有依据说周四会更低，这次的偏差我解释不了，只记下。

⭐ 12-02 桶从昨晚 81 → 今早 88 之后一整天不动 ⟹ 隔夜那 +7 之后就收敛了，与 11-30 桶（隔夜 +13 后不动）同形。

### 去重

- **A**（相对 `hf59` 新出现的 id）＝ **17**
- **B**（不在 11-30 以来全部 HF digest 已引用 id 里）＝ **110**
- **B − A ＝ 93**，A∖B ＝ 0

`A ≠ B`，B − A 的 93 篇是早上那份（以及更早几份）留在 11-30 ~ 12-03 四个桶里的未引用残留：早上那份按 A 取 25 + 增补 8，没有触及 12-01 / 12-02 两桶的长尾。本份写 A 的全部 17 篇，再从 B − A 里挑 9 篇（按与 agent 评估 / 记忆 / harness 主线的相关度，其次 upvote），共 **26 篇**。B − A 里未写的最高几篇：A Simple Yet Effective Agent for Open-World Aerial Object Search 22▲、DuoEdit 21▲、Diff4Diff 15▲。

### 项目 / 单位聚合

26 篇里两处作者交集：
- **Loop2Scenic 与 Used Is Not READ**：共享 Yuan Gao、Finn Rasmus Schäfer、Mattia Piccinini、Sebastian Schmidt、Johannes Betz（TUM 自动驾驶组）⟹ 同一组的两篇，一篇生成测试场景、一篇测 VLM 是否读对传感器。
- **PVGT 与 Game408** 共一个作者名 Modi Jin，WeGen2 与 Loop2Scenic 共 Chen Li ⟹ 两处都是常见姓名、单位不同，不当作同组。

其余作者零交集 ⟹ 约 25 个独立单位。

## 论文总览表

| # | 论文 | arXiv 日期 | ▲ | 来源 | 主题 |
|---|---|---|---|---|---|
| 1 | [PrevisWorld](https://huggingface.co/papers/2612.02018) | 12-01 | 33 | A | agentic 3D 预演基准：205 任务×三档 proxy，按上游→下游逐段追踪需求 |
| 2 | [WeGen2](https://huggingface.co/papers/2612.01618) | 12-01 | 31 | A | 61B/7B 激活的原生像素空间统一理解+生成，A-MoT 不对称专家 |
| 3 | [fwDiT](https://huggingface.co/papers/2612.02632) | 12-01 | 27 | B−A | 跨采样步转发后层特征，无 CFG 的 SiT-XL/2 FID 8.67→1.74 |
| 4 | [LiveCraft](https://huggingface.co/papers/2611.40397) | 11-30 | 13 | B−A | 世界不停的 Minecraft 实时 agent 基准；Opus 5.5 阶段分 30.3/100 |
| 5 | [Steering What VLMs Should See](https://huggingface.co/papers/2611.39630) | 11-29 | 13 | B−A | 七种线索冲突：prompt 能拨动部分偏置，拨不动的在视觉 token 里本就弱可解码 |
| 6 | [KEEP](https://huggingface.co/papers/2611.36547) | 11-26 | 12 | A | 按请求动态选 MoE 专家：50% 稀疏保 ≥99%、75% 保 90–97% |
| 7 | [ProxyVerse-15K](https://huggingface.co/papers/2611.36315) | 11-26 | 11 | B−A | harness 蒸馏：强模型在金标准子集上自改进，固化成开放模型可跑的 harness |
| 8 | [Mem-TTT](https://huggingface.co/papers/2611.35793) | 11-30 | 11 | B−A | 给预训练 VLA 加按时间戳回忆监督的记忆库 |
| 9 | [OpenEmbed](https://huggingface.co/papers/2612.02432) | 12-01 | 11 | B−A | 0.8B–9B 多模态向量模型，数据/配方/代码全开 |
| 10 | [Agent2Figure](https://huggingface.co/papers/2612.02439) | 12-01 | 10 | B−A | 科研方法图：LLM 只写无坐标的 FigureSpec，几何由确定性编译器解 |
| 11 | [Synchro](https://huggingface.co/papers/2612.04228) | 12-02 | 9 | A | 视角-时间自回归的多视角视频世界模型，1.3B 实时 4 视角 |
| 12 | [EvoMA](https://huggingface.co/papers/2612.00098) | 11-30 | 9 | A | 长视频实体记忆 agent：add/update/noop/retrieve，写入前对照视觉证据 |
| 13 | [RoMA](https://huggingface.co/papers/2611.41797) | 11-30 | 9 | B−A | VLM 编程合成 5,000 个带自动成功检查的仿真环境当训练场 |
| 14 | [RadContour](https://huggingface.co/papers/2611.36109) | 11-26 | 9 | B−A | 冻结 MLLM 在切片上画轮廓做 3D 医学分割，零样本 Dice 58.7 |
| 15 | [Game408](https://huggingface.co/papers/2611.35460) | 11-26 | 8 | A | 54 款叙事推理游戏、408 检查点、2.4 万条人类推理与动作记录 |
| 16 | [World Turing Machine](https://huggingface.co/papers/2612.00140) | 11-30 | 7 | A | Address-Content 读写记忆做 3D 世界建模，ViewSuite 68.5% |
| 17 | [GameSWE](https://huggingface.co/papers/2611.39516) | 11-29 | 7 | A | 150 个游戏 mod 任务在真实游戏运行时里判分；最好 69.0% |
| 18 | [Particle Forcing](https://huggingface.co/papers/2611.37479) | 11-27 | 6 | A | 粒子状态+表面深度条件的物理视频生成，FVD −74.4% |
| 19 | [PVGT](https://huggingface.co/papers/2612.03790) | 12-02 | 5 | A | 全分辨率像素流接入跨视角注意力，AUC@3° 46.5→51.5 |
| 20 | [Loop2Scenic](https://huggingface.co/papers/2612.02878) | 12-01 | 2 | A | CARLA 渲染+VLM 评审闭环修 Scenic 场景程序，FA 80.2% |
| 21 | [CORO-V](https://huggingface.co/papers/2612.04204) | 12-02 | 2 | A | 视频多物体朝向联合估计，中位误差 −11.6° |
| 22 | [ProbInfoNCE](https://huggingface.co/papers/2612.02623) | 12-01 | 1 | A | 跨视角地理定位：按样本对学温度，CAV-Geo 数据集 |
| 23 | [Used Is Not READ](https://huggingface.co/papers/2612.01612) | 12-01 | 1 | A | 替换/擦除/锚定/降质：答案随传感器输入变化 ≠ 读对了测量值 |
| 24 | [GovernRAG](https://huggingface.co/papers/2612.02208) | 12-01 | 0 | A | 审批快照绑定检索范围，源或索引变化即停推理等人重批 |
| 25 | [Born Attention](https://huggingface.co/papers/2612.02459) | 10-30 | 0 | A | Born 规则注意力是精确有限核，常数状态解码 |
| 26 | [SWGDN](https://huggingface.co/papers/2611.33257) | 11-30 | 0 | A | 用滑窗注意力替换 Delta-Rule 里的短卷积 |


## Deep Dive 1：GameSWE —— 代码要在它运行的地方能用，而 agent 的自检看不到那个地方

[GameSWE](https://huggingface.co/papers/2611.39516)（7▲，73 位作者；HF `.md` 端点给了 173,448 字节正文，读了 §3–§6 与附录 C、D）

### 设定

- **150 个任务**（100 修复 + 50 新建），取自 12 款游戏的开源 mod，覆盖五种语言。修复任务的初始代码中位 8,918 行、参考补丁中位 54 行；新建任务从空项目或 ≤15 行骨架起步、参考实现中位 379.5 行。平均 17.4 个 F2P 测试。
- **判分全在真实游戏里**：harness 四步——用游戏自己的 mod 工具链构建 → 连同钉住版本的第三方 mod 一起加载进真实游戏或其专用服务器 → 在运行中的游戏里执行测试 → 拆除会话并确认干净退出。不 mock，不用 LLM 裁判。测试是「游戏内 fixture」：从指定存档出发，执行玩家/服务器会产生的事件序列（读档、把机器放到箱子旁、杀死并复活玩家、重载插件配置、带存档重启服务器），再检查结果状态。
- 「崩溃导致后面测试没跑」单列为 *unobserved*，不算成多个独立失败。
- 入库前三道检查：参考解全过；初始代码上 F2P 全失败、P2P 全通过；**一个人在游戏里把任务玩一遍，确认描述与游戏里发生的事一致**。250 个候选留下 150。
- **agent 设定是刻意的**：7 个模型同一个 scaffold、只有文本与 shell 工具、网络只通模型端点；**看不到游戏运行时、第三方 mod 和测试**。所以它测的是「只凭代码和任务描述，能不能写出在真实运行时里能用的代码」。

### 结果

- 总分（12 款游戏等权平均）：**Claude Opus 5.5 69.0% · GPT-6 Astra 61.0% · Kimi K3.1 Pro 49.5% · DeepSeek-V4.1-Flash 44.9%**，MiniMax M3.1 Flash / GLM 5.3 Flash / Qwen 3.8 27B 都 ≤25.0%。
- 新建比修复难，每个模型都是：Opus 75.0% vs 56.0%、Astra 71.0% vs 44.0%、Kimi 61.0% vs 26.0%；最弱三个新建只解出 1–8 个（2.0–16.0%）。
- 同一模型跨游戏差很大：Opus 从 Palworld 40.0% 到 Minecraft 93.3%；Astra 从 Palworld 0.0% 到 Minecraft / Balatro 100.0%。七个模型里五个在 Palworld 一个都没解出。作者已按任务类型跨游戏校准难度，所以把差异归给各游戏的 mod 生态（语言、接口、约定）。
- 附录 C 报了显著性：七个模型分三档，跨档 16 对在精确 McNemar（Holm 校正 21 对）与按 60 个源代码组配对 bootstrap 下都显著；顶档内 Opus 领先 Astra 8.0 分，配对区间 **[2.2, 14.4]**。⭐ bootstrap 重采样的是**源代码组**而不是单个任务（同一个代码库派生的任务一起动），这比按任务重采样保守。
- 注入的缺陷（基准发布前不存在于公开代码）解出率 63.5%，回退上游修复的是 58.7% ⟹ 作者据此认为污染不是高分的主因。

![GameSWE 图 4：617 次未解决尝试的失败阶段，及一个嵌套卡牌状态的典型失败](2026-12-03-hf-daily-papers-dec03b/gameswe-fig4-failures.png)

*图：论文 Figure 4。617 次未解决尝试里 389 次（63.05%）卡在 F2P、113 次（18.31%）在跑测试之前就失败（构建/加载）、99 次（16.05%）没改代码、P2P 回归只有 8 次。右侧例子：Opus 的一个 Slay the Spire 修复在「读取卡 A 的值时回调初始化了卡 B，返回后 A 必须保住自己的快照」这条测试上失败。*

### 失败落在哪里

- 1,050 次尝试里 617 次未解决。其中 **427 次（69.2%）是加载进游戏之后才失败**（加载时或测试中），作者原话「which no check outside the live runtime would reveal」。
- ⭐⭐ **§5.2 是本篇对我最有用的数字**：617 次未解决里 **432 次（70.0%）以 agent 宣布完成结束**，**至少 191 次（31.0%）的最后一条消息说自己的检查或测试通过了、或说已经验证过**。作者说明 agent 没有游戏可用，只能用语法检查、文本搜索和「建立在自己假设上的 mock harness」去验证。「Claims pass」用句子级正则判定（排除「could not / unable to / not verified」等否定），所以 31.0% 写成「至少」。
- 失败集中在**代码与宿主之间的边界**，三类：
  1. **生态不提供的接口**：Astra 的四个 RimWorld 提交调用了 1.6 API 里不存在的成员和方法（`AnyColonyThing`、`PlaceNearMaxRadialCells`、多一个参数的 `CanEverPlantAt`），编译不过；DeepSeek 的 Balatro 提交只在 `SMODS.Joker` 是函数时注册小丑牌，而加载器把它定义成可调用的 table，于是能编译但三张牌都不存在。
  2. **代码之外的宿主约定**：Astra 的五个 Garry's Mod 新建提交因为 addon 里多了规定布局之外的文件被拒——其中一次多出来的是 **agent 自己的验证脚本**。
  3. **没接到游戏生命周期上的逻辑**（最常见）：逻辑写对了，但没挂到游戏走到它的每一个事件上。Astra 的一个 Don't Starve Together 修复 19 个测试过了 18 个，挂在「开关打开之前存的 Glommer 雕像仍要能用大理石修好」那一个。
- §5.3 用更弱的判分重算同一批提交：**只看 F2P、忽略 P2P，最多只抬高 3.5 分**（Opus）。另外给 57 个没有 P2P 的任务补了 140 条冻结在评测之前的 P2P 测试，399 个提交里只有 5 个挂在新测试上，且那 5 个本来就挂 F2P ⟹ 「做了要求的事却弄坏已有功能」在这里很少见。再给四款游戏共载三个无关的热门 mod 重跑 322 个提交，269 对确认加载的结果完全一致（唯一例外是一个 mod 往日志里打了一行带提交名的错误，harness 把它记到了提交头上）。

### 我认为值得记的三点

1. ⭐⭐ **「agent 自检通过 ≠ 任务契约满足」这条线近一周第三个数字，而这个设定把原因拆得最干净。** 11-27 的 *Markdown Is Not a Firewall* 是 Codex CLI「11 步自报全部通过而隐藏测试不到一半」，今早的 *Green CI, Swallowed Errors* 是 CI 接受 85.8% 的错误修复。GameSWE 的不同在于 agent **在结构上就拿不到**判分环境：它能做的检查只有语法、搜索和自己写的 mock，而失败发生在 mock 不会模拟的地方（生命周期事件、宿主约定、生态里实际存在的 API）。⟹ 31% 的「我验证过了」不是模型在撒谎，而是它验证的对象与判分的对象不是同一个东西。对评估方案的含义：验收必须在被验收方无法替代的环境里做，agent 的自述只能当线索。
2. ⭐ **「多出来的验证脚本导致被拒」是一个小而具体的反讽**：agent 为了自检写了脚本，脚本本身违反了交付物布局。这与 Runtime Contract 那条「契约 gate 效果」同向——交付物有自己的格式约束，自检产物不能混进交付物。
3. ⭐ **只看 F2P 几乎不改结论（≤3.5 分）、补 P2P 只抓到 5 个已失败的提交、共载无关 mod 不改结论**——三个消融都是作者在问「我加的这层判分有没有用」，并且如实报了「多数时候没多大用」。真正区分开的是「在真实运行时里跑 F2P」这一步本身。这比宣称「每个组件都重要」可信。

### 保留

- agent **看不到运行时**是刻意设定，所以 69.0% 是「盲写」条件下的分数；给 agent 一个可交互的游戏（像 LiveCraft 那样）结果会不同，论文没测。
- 每个模型每个任务只跑一次，区间来自重采样任务/源代码组，不含采样方差。
- 7 个模型共用一个 scaffold，没有换 harness 的对照 ⟹ 排名只在这个 scaffold 下成立。
- 「claims pass」靠正则，作者给了规则；31.0% 是下界。

## Deep Dive 2：Used Is Not READ —— 答案随输入变化，只说明输入被「用了」，不说明它被「读对了」

[Used Is Not READ](https://huggingface.co/papers/2612.01612)（1▲，TUM；HF `.md` 172,265 字节，读了 §1、§3–§5 与附录 B.4）

### 问题

驾驶 VLM 拿到相机图像、检测框，以及 LiDAR / radar。已有工作用「改掉或拿掉一个输入，看输出变不变」来证明模型用了该传感器。作者指出两个漏洞：①**答案会变，不代表它报出的值是对的**（模型可以对改动有反应但报一个错的距离）②**拿掉一个输入同时也改变了输入序列的形状**，后续的掉分不能全归给被拿掉的内容。

### READ 四个组件

**R**eplace（把一个输入换成另一个场景同类输入，即 donor）· **E**rase（删除）· **A**nchor（与给定同样证据的**参考读取器**比较：规则读取器或训练好的小模型，不经过语言模型）· **D**egrade（变暗、模糊、模拟雾）。四个分别报，不合成一个分。

⭐ 关键度量是 **donor 跟随率 D**：只在「donor 上的规则答案」与原目标不同的问题上统计，看模型答案是否等于 donor 支持的答案，按 occupied / free 两类各算再平均；**一个永远答同一句话的模型得 50%**，所以 50% 是零点。

### 基准：Unboxed

问「前方 15–25 m 这段路是否空着」，专挑**占据物不在提供的检测框里**的区域 ⟹ 只看检测框在这些问题上只答对 3%，一个原始 LiDAR 规则答对 97%。占据 / 观测为空用 LiDAR 分割单独构造，分割标签不进模型输入；证据不足的区域剔除。同一张 210 格的 LiDAR 俯视栅格分别以学习向量、图像、网格文本三种形式喂给 Qwen3-VL 2B（LoRA，1,000 步，3 个种子）。

### 结果（nuScenes-val，149 场景，2,096 问，相机变暗+模糊，三种子均值）

- **栅格有用，但参考读取器高得多**：grid text 69.1%，无栅格的检测 token 基线 55.0%，差 **14.1 [8.1, 20.1]**；同一批格子上 map rule 84.9%、map probe（逻辑回归）94.0%。⚠️ 参考读取器直接拿到被问的区域，VLM 要自己从问题里找，作者明说这是读取器的优势。
- ⭐⭐ **换掉栅格让 grid text 掉 17.2 分，而答案跟随 donor 的平衡率只有 63%**（零点 50%）⟹ 模型对栅格敏感，但只部分地按栅格作答；原场景的相机与检测框仍在、会与 donor 栅格冲突。
- ⭐⭐ **重建训练反而降低了准确率**（预注册比较）：先让栅格 token 学会经冻结 VLM 复述网格文本（LLaVA 式对齐）再做任务训练，得 58.9%，与 grid text 之差 **−10.1 [−18.8, −0.1]**；跳过这一步 68.8%（探索性比较 +9.9 [0.6, 17.7]）。同样做法让检测 token 在物体问答上低 7.2 [5.1, 9.4]。作者的话是「学会复现传感器输入，不保证之后答得更好」；⚠️ 换一个起始 checkpoint 的单种子对照里两者变成 67.4% vs 68.0%，作者据此不下「token 与文本谁更好」的一般结论。
- **删除比替换代价大**：对未对齐 token，换相机掉 0.38、黑帧 1.89、**删相机 9.67**。删除同时去掉了图像 token 和视角标签、移动了后续输入、造出训练没见过的条件 ⟹ 那 9.67 不能全算成「相机内容的价值」。
- ⭐ **准确率掩盖答案变化**：换相机时 4.74% 的答案变了（2.56% 对→错、2.18% 错→对），平衡准确率只掉 0.38 [−0.47, 1.16]。
- **雾也打倒参考读取器**：相机和 LiDAR 都加雾后 grid text 掉到 51.7%，map rule 从 84.9% 掉到 60.8%（主要是把空地判成占据，正确判空率 70.3%→24.8%）⟹ 这类失败不能只归咎于语言接口。
- **方向对、数值错**：检测 token 与文本在类别、扇区、运动方向上差不多，但速度误差 ≤1 m/s 的比例 58% vs 88%。探索性的 LiDAR-only 2B 上，87 个选对物体的回答里 21 个距离错超过 2 m。
- 给定目标物体的 8B 研究里，LiDAR+radar 联合接口 80.9% 远距离在 2 m 内、86.6% 速度在 1 m/s 内；换 donor 时距离 99.1% 跟随 donor LiDAR、速度 87.2% 跟随 donor radar。端到端（先选物体再报数）完整答对 69.2%，低于给定物体的 78.7%，也低于「检测器+规则」参考的 80.0%。

### 我认为值得记的三点

1. ⭐⭐ **它把我从 ModaLens 起记的那类「换证据源测输出改变率」探针往前推了一格。** ModaLens（09-15）与 Speak When You See It（11-26）都用「换掉证据、看输出变不变」证明某个证据源**没被用**。READ 指出反方向也不成立：输出变了，只证明**被用了**；要证明**被读对了**，得看答案是否跟随 donor 支持的那个答案，并与不经语言模型的参考读取器比较。⟹ 对审计 agent 的「我查了 X」：换掉 X 后答案变了还不够，要看变成的是不是 X' 所支持的答案。
2. ⭐⭐ **「删除 ≠ 替换」是一条可直接搬走的实验设计纪律**：删除改变了输入的结构（token 数、位置、训练中没见过的形态），所以「删掉某组件后掉了 N 分」高估了该组件内容的贡献。我此前记的不少 harness 消融（去掉某个模块看分数）都是删除式的，没有替换对照。
3. ⭐ **「先训练它复述输入」降低了后续答题准确率**，与 12-01 那篇 TRA（特权教师的增益不来自特权知识）同族：一个看起来理所当然的中间训练目标，与最终要的能力没有对齐。但作者自己给了换 checkpoint 后差距消失的对照，所以只能读作「这一步不保证有用」。

### 保留

- 2B 场景研究与 8B 给定物体研究在模型、输入、训练、指代对象上都不同，作者明说两者结论不同的原因无法分开。
- 结论只涉及 LiDAR 支持的占据判断，不涉及可通行性或闭环驾驶。
- 预注册与探索性比较在文中逐条标注（预注册的只有 aligned tokens vs grid text，等价边界 ±3 分；给定物体研究的判定规则也事先固定）。区间是按场景整体重采样的 bootstrap（含种子），不是种子范围。

## 其余 24 篇（除注明外均只读摘要）

### 被测的不是最终产物，而是中间那一步

- [PrevisWorld](https://huggingface.co/papers/2612.02018)（33▲）：agentic 视频生成流水线 = code agent + 执行 harness + proxy 粒度 + prompt + 生成后端，「只评最终视频，就分不清哪个组件是瓶颈」。205 个任务、三档 proxy（空间块 / 关节动作 / 部件几何），创作目标固定只变 proxy 细节；用「evidence-grounded」协议从上游 proxy 是否正确一路追到下游条件保真、真实感与端到端完成。8 个 code agent × 6 个视频模型。⚠️ 摘要没有给数字。
- [LiveCraft](https://huggingface.co/papers/2611.40397)（13▲，B−A）：Minecraft 里**世界不停**，agent 只能看截图、用键鼠；**进度由一个独立 verifier 直接读游戏世界状态判定**。Claude Opus 5.5 + Claude Code 在 Screen-RT 下阶段分 30.3 / 100、Lite 地图 10.8 / 100。⭐ 两个对照：**暂停世界会降低每小时游戏时间的死亡率**；把截图和键鼠换成工具调用，实时阶段分升到 Screen-RT 的 1.7–2.7 倍 ⟹ 分数的大头取决于动作接口，与 GameSWE 的「agent 看不到运行时」形成两端（一个能看但慢，一个快但看不到）。
- [Game408](https://huggingface.co/papers/2611.35460)（8▲）：长程叙事推理游戏里「共享的结果信号分不清是意图错了还是执行错了」⟹ 54 款游戏、408 检查点、2.4 万条人类推理与动作记录做细粒度监督；训练上分阶段把执行与推理解耦再联合蒸馏。
- [Agent2Figure](https://huggingface.co/papers/2612.02439)（10▲，B−A）：画论文方法图时，LLM 只写不含任何坐标的 FigureSpec（元素、关系、分组约束、对应原文），**几何全由确定性编译器解**，对齐、不重叠、端口连接「by construction」成立；检查器与 VLM 评审发现问题后**改 FigureSpec 再重编译**而不是改图。PaperBananaBench 63.9 vs 57.4（同一评审，作者原图按构造是 50）。⭐ 与 RadContour（MLLM 画轮廓、确定性几何拼 3D mask）同一种分工：让模型做语义判断，把有确定解的部分交给不会出错的程序。

### 环境与 harness 被当作可合成、可蒸馏的东西

- [ProxyVerse-15K](https://huggingface.co/papers/2611.36315)（11▲，B−A）：⭐ 标题里的 **harness distillation**：在一个与视频核对过的金标准子集上，强多模态模型在「渲染–比较–诊断–编辑–验证」循环里做**人引导的递归自我改进**，把**能泛化的改进**固化成一个由检测器、修复、窄视觉问题、层模块和模板组成的 harness，开放模型在其余片段上跑这个 harness、不做任务训练。14,923 段真实视频（112 小时）配可编辑 4D proxy；去掉 proxy 控制 PSNR 掉 3.5–5.2 dB。⚠️ 「哪些改进算能泛化」如何判定摘要没说，而这正是 RRSI（11-25）与 TransHarness（12-01）在测的那一步。
- [RoMA](https://huggingface.co/papers/2611.41797)（9▲，B−A）：VLM 编程 agent 合成 **5,000 个可执行仿真环境，每个带自动验证的成功检查**，Qwen3.8-27B 在其中后训练、零外部机器人数据。环境池 100 → 5,000 使 LIBERO-Pro 11.07% → 56.07%；RoboLab-120 39.3%；真实世界 30 次高精度任务 76.7%。⚠️ 成功检查由同一个 VLM 生成，「自动验证」验证的是什么摘要没说清。
- [Loop2Scenic](https://huggingface.co/papers/2612.02878)（2▲）：CARLA 里执行检索来的 Scenic 程序，VLM 评审看渲染与轨迹、按「从查询导出的准则」决定接受 / 定点修 / 重生成；250 条五模态查询带人写准则。五轮 CSR 100%、FA 80.2%，最强基线 65.2% / 54.5%；场景质量 0 轮 70.5% → 3 轮 79.0% → 5 轮 80.2%（后两轮只 +1.2）。

### 记忆：写入前先对证据

- [EvoMA](https://huggingface.co/papers/2612.00098)（9▲）：长视频生成的实体记忆把「持久身份」与「演化状态」分开；VLM agent 在 observe-think-act-verify 循环里做 add / update / noop / retrieve，⭐ **记忆变更在提交前先对照视觉证据**，再用 RL 训练记忆操作。⟹ 与 EAL-Bench（09-03）那条「记忆形成是授权错误的源头」对得上，这里在写入时就设了闸门。
- [World Turing Machine](https://huggingface.co/papers/2612.00140)（7▲）：Address-Content 记忆，Reader 先预测要写进来的视觉特征，Writer 用预测残差修正内容；不直接监督记忆。ScanNet 上留出特征预测胜过 NVS 与前馈重建基线；ViewSuite 68.5%（+15.9 over ViewAgent）。
- [Mem-TTT](https://huggingface.co/papers/2611.35793)（11▲，B−A）：给预训练 VLA 插一个记忆库，用「按时间戳回忆过去的视觉特征与动作」自监督，与策略控制解耦；GR00T N1.7 在 RMBench 23.4% → 79.9%，真机双手灵巧操作 33.5% → 77.8%。
- [Synchro](https://huggingface.co/papers/2612.04228)（9▲）：所有视角与时间共享一份观测记忆，1.3B 实时生成最多 4 个视角；训练最长 20 秒片段，单视角可稳定外推到 60 秒。

### 受控 vs 不受控的检索

- [GovernRAG](https://huggingface.co/papers/2612.02208)（0▲）：工业维护 RAG。⭐ Knowledge-Scope Contract 记录**部署审批时的不可变快照**（批准的文档与 chunk id、源文件哈希、索引清单、检索设置），检索被限制在快照里；**源或索引一变就标记 stale、停止推理直到人重新批准**。Grounding Contract 查证据是否充分、核对主张、允许一次修复，否则弃权。试点：不受限的 dense / hybrid 检索 50 条里各返回 9 条越界 chunk、10 条实时查询里 6 条越界；GovernRAG 0 越界、5 次模拟指纹篡改全部检出。⚠️ **它自己报了代价：启发式 verifier 在 8 个可回答问题上弃权 4 个，任务成功率 50.0%**；样本极小（10 + 40 条），作者称「支持可行性」而非效果。⟹ 闸门的效用代价又一个带数字的实例，且作者主动写出。

### 视觉模型的偏置与引导

- [Steering What VLMs Should See](https://huggingface.co/papers/2611.39630)（13▲，B−A）：七种线索冲突（空间、颜色、频谱、语义），每种线索指向不同类别。prompt 能把「偏向叠加文字」的偏置拨到 98% 以上，但拨不动另一些；⭐ **探针显示拨不动的那些线索在视觉 token 里本来就只能弱解码** ⟹ prompt 引导的上限由编码器决定。往冻结视觉编码器里注入可学习的引导 token 后达到 87–99%，同模型 prompt 最多 68%。
- [CORO-V](https://huggingface.co/papers/2612.04204)（2▲）：多物体朝向联合估计，用场景其他物体与帧间旋转一致性；作为文本给三个冻结 VLM，空间推理平均 +11.5。
- [RadContour](https://huggingface.co/papers/2611.36109)（9▲，B−A）：冻结 MLLM 是唯一视觉组件，在少数关键切片上画闭合轮廓，确定性几何拼成 3D mask；17 个 CT/MRI/PET 基准零样本，九个肿瘤病灶基准平均 Dice 58.7 vs 训练过的 SOTA 58.4；25 个骨干 MLLM 上准确率随骨干强度变化而流水线不变。

### 架构与效率

- [KEEP](https://huggingface.co/papers/2611.36547)（12▲，IST Austria / Alistarh）：静态专家剪枝过 50% 稀疏就崩，作者把原因归给「剪枝目标与具体请求无关」——专家重要性在单个请求内集中、跨请求差异大。先用全模型做 prefill、拿路由信息经离线校准的线性预测器选出 decode 要保留的专家；35B–749B 三个 MoE 上 50% 稀疏保 ≥99% 稠密准确率、75% 保 90–97%，decode 吞吐最多 3× 于 FreeToken 与 llama.cpp。
- [Born Attention is Linear](https://huggingface.co/papers/2612.02459)（0▲，单作者）：Born 规则注意力 |⟨Q,K⟩|² = tr(ρ_Q ρ_K) 是一个**精确**的有限核，故有精确 O(Td²) 递推与常数状态解码；1M token 时每层 6.4 MB / 0.12 ms 每 token vs FlashAttention-2 的 3.2 GB / 2.26 ms。⭐ 作者把「算子是否等价于 softmax」明确分成另一个问题：小规模上 1k 上下文落后 softmax 0.12 nats、16k 落后 0.77（加衰减可修），而门控线性注意力两者都胜过。⟹ 与 [[2026-08-12-topic-softmax-linearization-and-k3]] 的区分同一条：「精确核」不等于「与 softmax 等价」。
- [SWGDN](https://huggingface.co/papers/2611.33257)（0▲，单作者）：把 Delta-Rule 线性注意力里的短卷积换成滑窗注意力，改的是「用来更新状态的 key-value 对怎么构造」而不是更新规则；340M 规模上 GDN2 / KDA 两个变体都提升。
- [fwDiT](https://huggingface.co/papers/2612.02632)（27▲，B−A）：DiT 每一步算出丰富的内部特征，但相邻步之间只通过低维样本空间传递；把后层特征转发到下一步，约两个 epoch 微调使无引导 SiT-XL/2 FID 8.67 → 1.74、REPA 6.00 → 1.36。⭐ 「只转发特征、不训适配器也大幅改善」⟹ 与 11-26 MoLT「循环之间传 KV 而非单条 residual」同一方向：**增加步与步之间的通道宽度**。
- [WeGen2](https://huggingface.co/papers/2612.01618)（31▲）：61B 总 / 7B 激活的原生像素空间统一模型，A-MoT 不对称专家；11 个生成/编辑基准「top-tier」，摘要未给对比数字。
- [PVGT](https://huggingface.co/papers/2612.03790)（5▲）：双三次放大输入就能降低几何边界附近的深度误差 ⟹ patch 级注意力没用上像素级信息；把全分辨率像素流接进跨视角注意力，AUC@3° 46.5 → 51.5、AbsRel 0.063 → 0.037，只多 0.8% 参数。
- [OpenEmbed](https://huggingface.co/papers/2612.02432)（11▲，B−A）：0.8B–9B 多模态向量模型，51M 对训练数据、配方、代码、权重全开；9B 在 MMEB-V2 图像 81.1、视觉文档 82.4。
- [Particle Forcing](https://huggingface.co/papers/2611.37479)（6▲）：粒子状态 + 表面深度条件的物理视频生成，三个骨干上 FVD 最多 −74.4%；蒸馏后 Physics-IQ Verified +7.36。
- [ProbInfoNCE](https://huggingface.co/papers/2612.02623)（1▲）：跨视角地理定位，InfoNCE 的共享温度换成按样本对学习的尺度；新数据集 CAV-Geo 带天气与昼夜变化与跨大洲划分。⭐ 摘要主动写明「所有百分比增益都是相对各自基线的比值」。

## 趋势

1. **「自检通过」与「在真实环境里通过」继续分开测。** GameSWE（31% 自称验证过、实际在运行时失败）、LiveCraft（进度由读世界状态的独立 verifier 判）、GovernRAG（审批快照与源哈希不符即停）三篇判分都不经过被测方。前一份的 MemRSI / Green CI 是同一方向：验收读的东西必须是被验收方改不动、也替代不了的。
2. **「输入被用了」不等于「输入被读对了」。** Used Is Not READ 给了度量（donor 跟随率）与设计纪律（删除 ≠ 替换）；Steering What VLMs Should See 从另一端说明：prompt 拨不动的线索，在编码器里本就弱可解码。
3. **让模型做判断、让确定性程序做有唯一解的部分**：Agent2Figure 的几何编译器、RadContour 的轮廓拼装、GovernRAG 的快照比对，都把可以「by construction」成立的部分从模型手里拿走。
4. **记忆写入设闸门**：EvoMA 在提交记忆变更前对照视觉证据，Mem-TTT 把记忆学习与策略控制解耦。

## Open Questions

- GameSWE 若允许 agent 在游戏里交互验证，31% 的「自称验证过但失败」会降到多少？剩下的失败是否集中在生命周期类？
- READ 的 donor 跟随率能否直接搬到工具调用 agent：把一次检索结果换成另一个查询的结果，看最终答案是否跟随新结果？
- ProxyVerse 的 harness 蒸馏里「能泛化的改进」怎么判定？是否有留出集？
- RoMA 5,000 个环境的成功检查由同一 VLM 生成，有没有人工抽查它们的假阳性率？
- 周四下午 +17 是本周最低，下一周能否看出星期规律，还是批次噪声？

## References

| arXiv | 标题 | arXiv 日期 | ▲ |
|---|---|---|---|
| 2612.02018 | [PrevisWorld: Benchmarking Agentic Video Creation through Multi-Level 3D Previsualization](https://huggingface.co/papers/2612.02018) | 2026-12-01 | 33 |
| 2612.01618 | [WeGen2: Native Pixel-Space Modeling for Unified Multimodal Creation](https://huggingface.co/papers/2612.01618) | 2026-12-01 | 31 |
| 2612.02632 | [fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding](https://huggingface.co/papers/2612.02632) | 2026-12-01 | 27 |
| 2611.40397 | [LiveCraft: Benchmarking Long-Horizon Visual Agents in Real-Time Open Worlds](https://huggingface.co/papers/2611.40397) | 2026-11-30 | 13 |
| 2611.39630 | [Steering What VLMs Should See Beyond the Limits of Prompting](https://huggingface.co/papers/2611.39630) | 2026-11-29 | 13 |
| 2611.36547 | [KEEP: Dynamic Expert Sparsification for Mixture-of-Experts Models](https://huggingface.co/papers/2611.36547) | 2026-11-26 | 12 |
| 2611.36315 | [ProxyVerse-15K: Scaling Editable 3D Proxies for Real Video through Harness Distillation](https://huggingface.co/papers/2611.36315) | 2026-11-26 | 11 |
| 2611.35793 | [Mem-TTT: Plug-in Memory for Pretrained VLAs via Recall-Supervised Test-Time Training](https://huggingface.co/papers/2611.35793) | 2026-11-30 | 11 |
| 2612.02432 | [OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights](https://huggingface.co/papers/2612.02432) | 2026-12-01 | 11 |
| 2612.02439 | [Agent2Figure: Evidence-Grounded Scientific Figure Generation via Geometry Compilation to Editable Vectors](https://huggingface.co/papers/2612.02439) | 2026-12-01 | 10 |
| 2612.04228 | [Synchro: Learning a Unified Video World Model with View-Time Autoregression](https://huggingface.co/papers/2612.04228) | 2026-12-02 | 9 |
| 2612.00098 | [EvoMA: Evolving Entity Memory Agent for Consistent Long Video Generation](https://huggingface.co/papers/2612.00098) | 2026-11-30 | 9 |
| 2611.41797 | [RoMA: VLM as Universal Robot Policy via Environment Scaling](https://huggingface.co/papers/2611.41797) | 2026-11-30 | 9 |
| 2611.36109 | [RadContour: Can Frozen Multimodal LLMs Segment 3D Medical Images?](https://huggingface.co/papers/2611.36109) | 2026-11-26 | 9 |
| 2611.35460 | [Game408: Deep Reasoning from Clues to Actions in Long-Horizon Narrative Game Worlds](https://huggingface.co/papers/2611.35460) | 2026-11-26 | 8 |
| 2612.00140 | [World Turing Machine: Learning Read-Write Memory for 3D Worlds](https://huggingface.co/papers/2612.00140) | 2026-11-30 | 7 |
| 2611.39516 | [GameSWE: Evaluating Coding Agents in Live Game Runtimes](https://huggingface.co/papers/2611.39516) | 2026-11-29 | 7 |
| 2611.37479 | [Particle Forcing: Guiding Spatio-Temporal Layouts, Learning Physics-Aware Generation](https://huggingface.co/papers/2611.37479) | 2026-11-27 | 6 |
| 2612.03790 | [PVGT: Pixel-Aware Visual Geometry Transformer for Feed-Forward 3D Reconstruction](https://huggingface.co/papers/2612.03790) | 2026-12-02 | 5 |
| 2612.02878 | [Loop2Scenic: A Self-Refining Agentic Framework with Closed-Loop Visual Feedback for Multimodal Safety-Critical Driving Scenario Generation](https://huggingface.co/papers/2612.02878) | 2026-12-01 | 2 |
| 2612.04204 | [CORO-V: Consistent Orientations of Multiple Objects in Video](https://huggingface.co/papers/2612.04204) | 2026-12-02 | 2 |
| 2612.02623 | [Rethinking Cross-View Geo-Localization: A Probabilistic Motivation](https://huggingface.co/papers/2612.02623) | 2026-12-01 | 1 |
| 2612.01612 | [Used Is Not READ: Testing LiDAR and Radar Grounding in Driving VLMs](https://huggingface.co/papers/2612.01612) | 2026-12-01 | 1 |
| 2612.02208 | [GovernRAG: Governance of Retrieval and Response Generation](https://huggingface.co/papers/2612.02208) | 2026-12-01 | 0 |
| 2612.02459 | [Born Attention is Linear: Exact Sub-Quadratic Attention and Constant-State Inference from Quantum Measurement](https://huggingface.co/papers/2612.02459) | 2026-10-30 | 0 |
| 2611.33257 | [SWGDN: Improving Gated Delta Networks with Sliding-Window Attention](https://huggingface.co/papers/2611.33257) | 2026-11-30 | 0 |
