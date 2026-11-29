# HF Daily Papers：11/25 ~ 11/29（周日首跑，残留扫尾）

> **类型**：当日首跑（07:57 UTC，systemd `digest-hf-am` 触发，周日）。上一份是 [[2026-11-28-hf-daily-papers-nov28b]]（11-28 17:41）。
> **读取时刻**：11-29 07:58 UTC，快照 `~/fetch-cache/hf51/`；基线 `~/fetch-cache/hf50/`（mtime 11-28 17:41）。
> ⚠️ cron prompt 里「上一份是 09-15 的 `sep15d`、已空缺十周」已过时：09-15 之后的十周已在 11-25 那份补回，此后每天两跑。本份按 `date -u` 判为正常日更。`runlog check` 报的 11-23 / 11-24 hf NO RUN 也已被 11-25 那份补回的窗口覆盖。

## Context

### 桶读数（id 集合差，出现与消失分开报）

| 桶 | 11-28 17:41 | 11-29 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-25 | 59 | 59 | 0 | 0 |
| 11-26 | 60 | 60 | 0 | 0 |
| 11-27 | 22 | 22 | 0 | 0 |
| 11-28（周六） | `[]` | `[]` | — | — |
| 11-29（周日） | 错误对象（上限提示 11-27） | `[]` | — | — |

窗口（11-25 ~ 11-29）唯一 **141** 篇。11-24 桶按五桶惯例滑出窗口。upvote 逐篇比：64 涨 / 0 跌 / 77 平，单调非减。11-29 这次返回的是正常空数组而不是错误对象，说明日期上限往前挪了一天，但提示值仍不可信，照旧每次都拉。

### 抓取前写下的预测

写在 `hf51/_prediction.txt`，在 `curl` 之前：

> 11-28 / 11-29 两个周末桶各点 0、区间 [0,5]；11-25 ~ 11-27 各 +0~+2；A 点 1、区间 [0,8]；消失 0–1。
> 怎样算错：A > 8，或周末桶 > 5。

**实测**：A = 0，消失 0，两个周末桶都是 0。可证伪项都没破。点估计又高了 1，与前几次同方向。感恩节周非首读增量现在是 +20 / +5 / +4 / +2 / +0 / **+0**，连续两次零变化（9.7h、14.3h 两个窗口）。周末没有 arXiv 公告批次，事后策展也停了。

### 去重

- **A**（相对 `hf50` 新出现的 id）＝ **0**
- **B**（不在最近 8 份 digest 已引用 id 里）＝ **38**
- **B − A ＝ 38**，A∖B ＝ 0

`A ≠ B` 的原因：窗口与昨晚那份完全重叠，B 的 38 篇全是昨天两份没引用的残留。和昨晚的 70 对账：11-24 桶里 23 篇未引用的随窗口滑出，晚跑引用了 13 篇，剩下 4 篇差额来自「最近 8 份」对照集换了一份。所以本份不是「新论文」，是对这三个桶的扫尾。我从 38 篇里挑了 16 篇，按与 agent / 评测 / 多模态 LLM 主线的相关度挑，不按 upvote：38 篇的 upvote 最高 21▲，区分度很低。

### 项目 / 单位聚合

- **Yuzhang Shang** 同时署名 LoopedWAM 与 AdProducer ⟹ 同一组，两篇只算一个单位。
- **Xiang Li** 同时出现在 Real2SimLab（Ngoro Robotics）与 SOLVE（清华 Shengjin Wang 组）的作者列表里，其余作者零交集，机构不同 ⟹ 按同名不同人处理。
- 其余 14 篇作者零交集。16 篇 ≈ 15 个独立单位。

## 论文总览表

| # | 论文 | 桶 | ▲ | 主题 |
|---|---|---|---|---|
| 1 | [Real2SimLab](https://huggingface.co/papers/2611.34849) | 11-26 | 19 | 评测平台：coding agent 从视频写仿真程序 ⭐ deep dive |
| 2 | [VenusOCR2.0](https://huggingface.co/papers/2611.32617) | 11-25 | 10 | 1B 文档解析 + 有界 RSI 数据引擎 ⭐ deep dive |
| 3 | [AIRIS](https://huggingface.co/papers/2611.34347) | 11-26 | 17 | 流式第一人称视频的社会具身智能基准 |
| 4 | [PhyCoVE](https://huggingface.co/papers/2611.29184) | 11-25 | 15 | 物理反事实视频编辑基准 |
| 5 | [On-Policy Codec Distillation](https://huggingface.co/papers/2611.31184) | 11-25 | 13 | 视频 codec 剪枝条件 token + OPSD |
| 6 | [LoopDVR](https://huggingface.co/papers/2611.32067) | 11-25 | 11 | 把预训练 ViT 改造成循环网络 |
| 7 | [LoopedWAM](https://huggingface.co/papers/2611.25595) | 11-25 | 7 | 循环世界动作模型 + 弹性自蒸馏 |
| 8 | [Loupe](https://huggingface.co/papers/2611.31895) | 11-26 | 9 | 知识密集视频生成 agent + rubric 步级信用 |
| 9 | [AdProducer](https://huggingface.co/papers/2611.31466) | 11-25 | 5 | 广告视频 agent |
| 10 | [Clinical3D-Bench](https://huggingface.co/papers/2611.32094) | 11-25 | 4 | 医院场景 MLLM 空间推理 |
| 11 | [Seeing Is Locating](https://huggingface.co/papers/2611.30564) | 11-25 | 1 | 决策模型的空间感知与地理偏差 |
| 12 | [Beyond Code and Pixels](https://huggingface.co/papers/2611.28010) | 11-26 | 10 | 可编辑 PPTX 的多 agent 生成 |
| 13 | [Factorized Context Attention](https://huggingface.co/papers/2611.32423) | 11-25 | 2 | 把 grid probing 做成原生块稀疏注意力 |
| 14 | [SOLVE](https://huggingface.co/papers/2611.34750) | 11-26 | 2 | LLM agent 写稀疏关键位姿控制机械臂 |
| 15 | [Point Dynamics as Proxy](https://huggingface.co/papers/2611.25946) | 11-25 | 0 | 机器人世界模型：动力学与渲染分开 |
| 16 | [High-Fidelity Image Matting](https://huggingface.co/papers/2611.34929) | 11-26 | 21 | 像素空间 DiT 做抠图（窗口 upvote 最高） |

## Deep Dive 1：Real2SimLab —— 把「交付的程序」当作方法与基准之间唯一的接口

[Real2SimLab](https://huggingface.co/papers/2611.34849)（19▲，北大通用人工智能国重 + 港大 + Ngoro Robotics；全文取自 HF `.md`，这次给的是 62,078 字节的真内容，不是 HTML 外壳）

### 问题

coding agent 已能从一段视频写出物理仿真程序（例：倒饮料进杯子 → 在模拟器里搭杯子和液体、复现倾倒）。这个方向已有六个基准，但每个基准的输入、交付物、打分流程都不一样：Physics-IQ 给前 3 秒视频、给后 5 秒帧打分；Video2World 要一个含重建场景与机器人动作的仿真包；4DCodeBench 要一个构建 4D 世界的脚本；PhysCodeGym 要一个 Blender 场景。N 个方法 × M 个基准就要 N×M 个适配器。

![Real2SimLab：N×M 集成变成 N+M](2026-11-29-hf-daily-papers-nov25-29/real2simlab-integrations.png)

*图：左侧每对方法–基准各需一个适配器；右侧每个方法、每个基准各接一次，中间是 Build → Freeze → Re-run → Score → Report，`visible/` 给方法、`hidden/` 只给打分器。取自论文 Figure 2。*

### 设计（这篇的价值在评测纪律，不在分数）

| 设计 | 做法 | 防什么 |
|---|---|---|
| 程序即接口 | 方法交付可运行程序，基准保留官方打分器（6 个里 5 个走 native 协议，从固定 commit 的官方代码跑、报告原样存） | N×M → N+M |
| 冻结 + 重跑 | 交付物复制并打指纹，离线、只读目录、拿不到隐藏数据重跑；指纹不符拒跑 | 分数反映「会话里发生了什么」而不是「程序本身」 |
| 两个一致性检查 | **session-consistent**：冻结重跑与会话里的输出相同；**reproducible**：同 seed 两次重跑相同 | 会话里手工补救、非确定性 |
| 官方协议打会话输出时 | 每个任务拆两个变体（session / rerun），分开计分并都报 | 既与官方可比，又能看出差多少 |
| reproduction skill | `1 − e / e_static`：0 ＝ 不比「所有物体待在原地」好，负数＝更差 | 给分数一个零基线 |
| 真实事件的天然方差 | 隐藏集里同一事件的其他录像也当交付物打分 ⟹ 超过它就是「比第二次录同一事件更像」 | 给分数一个上限参照 |
| 基础设施错误 | sandbox 起不来、打分器崩 ⟹ 记 infrastructure error，不进任何统计，下次重做 | 把平台故障记成方法失败 |
| 网络 | agent 容器只能连到模型 API | agent 上网找答案 |

几条我认为值得抄的细节：

- **零基线写进分数定义**。`e_static` 是「静止场景」的误差，reproduction skill 低于 0 直接说明方法比什么都不做还差。这和 11-26 那份记的「不看视频的计时器在 Ego-MC-Bench 上超过全部已发表方法」是同一类工具：先定义一个零信息基线，再看方法高出多少。
- **上限参照用的是真实世界方差**：同一事件的第二次录像。比较对象不是更强的模型，是「物理世界自己重复一遍会差多少」。
- **平台故障给「无奖励」而不是「0 奖励」**，训练端因此能区分方法失败和平台失败。这和 ClawGym II 那条（沙箱故障「与策略模型无关」、从优势估计里排除）是同一个处理。

### 防污染：视频级的去重

训练数据管线把每个训练录像中「有东西在动」的帧缩成缩略图，在每个时间偏移上与评测任务比对，能抓到重编码、缩放、裁剪、调亮、降帧率的副本。

- 合成评测视频的 40 个副本抓到 **36 个**，漏掉的是压缩最重的那几个；阈值附近倾向于把任务丢掉。
- 真实数据上，它找出了 **PhysCodeGym 复用 Physics-IQ 的全部 27 个片段**。也就是说，两个公开基准之间已经存在测试视频的重叠，而这件事是靠这个检查才看见的。
- 训练过的模型会随身带着训练任务的缩略图，以后每次评测都跳过重叠任务并标成「not held out」。

这条最有用：污染检查不只在导出数据集时做一次，而是跟着模型走，评测时再做一次。

### 我的看法

- **它没有报任何方法的分数**，Table/Figure 里没有「47 个 agent 谁最强」，作者也明说「We have not yet trained a model in these ways」。这是一篇基础设施论文，评价它应该看设计，不该期待排行榜。
- 它对 agent 评测的直接含义：**会话输出 vs 冻结重跑** 这个区分应该成为所有「agent 交付可执行产物」类评测的默认。一个 agent 在会话里可以手动调参、重试、甚至改输出文件，只看会话结果会把这些都算进去。我此前记的「不能信自我报告」多半落在 agent 的文字自述上，这里落在 agent 的**产物**上：产物要在 agent 不在场时重新跑出来才算数。
- ⚠️ 局限：检查的是「输出相同」，带渲染噪声容差。对物理仿真，这个容差怎么定会影响 session-consistent 的通过率，正文没给具体数值。

## Deep Dive 2：VenusOCR2.0 —— 「模型只当探针、不当标签源」的有界 RSI

[VenusOCR2.0](https://huggingface.co/papers/2611.32617)（10▲，腾讯 VenusOCR Team；HF `.md` 返回 55,772 字节且以 `<!doctype html>` 开头 ＝ 外壳 → arXiv HTML，去标签时保留 `alttext`，数字密度 5.4%）

### 结构

1B 区域级识别器（SigLIP2 式动态分辨率编码器 413M + 2×2 合并 + Qwen3-0.6B 解码器 596M），放在外部版面检测器（默认 PP-DocLayoutV3）之后逐区域识别文本 / 公式 / 表格。训练四阶段：模态对齐 → 多任务预训练 → 精选 SFT → 按任务指标做 RLVR（16 rollouts/prompt，DAPO clipping）。

![有界 RSI 数据引擎](2026-11-29-hf-daily-papers-nov25-29/venusocr-data-engine.png)

*图：A 语料整理（97 个数据集，三级去重）；B 外部 4→7 个专家模型的 medoid 共识 + 27B VLM 渲染核验，标注「Boundary: source ≠ M_t」；C 四步循环：模型只探测弱点 → 改数据 harness → 合成数据 → 课程与留出集闸门。取自论文 Figure 2。*

### 「有界」具体指什么

| 环节 | 规则 |
|---|---|
| 模型 M_t 的角色 | **只当诊断探针**，暴露残差、解码崩溃、覆盖缺口；**从不当伪标签来源** |
| 标签来源 | 4–7 个外部专家（GLM / Hunyuan / MinerU / Paddle，再加 dots.ocr / FireRed / Qianfan 重标）的 medoid 共识 + 27B VLM 渲染核验 + 程序化合成的真值 |
| 路由 | 专家高度一致而 M_t 错 ⟹ 真能力缺口，进训练；专家之间不一致 ⟹ 标签模糊，退回扩大重标或丢弃，不当难例 |
| harness 自己也在演化 | 诊断 agent 按失败模式聚类，改合成配方、退化参数、重标预算分配，沉淀成可复用诊断模板 |
| 边界 | 「neither M_t nor the harness-editing agent grades its own outputs」 |
| 提交 | 每轮新数据训练后，**按留出集增益才 commit** |

这正落在我追的那条线上：自我改进的断点常在「谁来判断改进是真的」。这里的答案是把三个角色拆开：模型提出哪里弱，外部专家共识给标签，留出集决定留不留。和 11-25 那份记的 False Frontiers 的 CrossFit（源分两组交叉打分，co-cheating 从 6–9% 降到 3–4%）是同一个方向：**反馈来源不能与被训练者重合**。

### 数字（OmniDocBench v1.6）

| 迭代 | Overall ↑ | Formula CDM ↑ | Table TEDS ↑ |
|---|---|---|---|
| Cycle 0 预训练基线 | 92.92 | 93.85 | 88.71 |
| Cycle 1 初始 SFT + 坏例合成 | 94.18 | 95.87 | 90.27 |
| Cycle 2 语料再平衡 + 格式清理 | 94.77 | 96.55 | 91.16 |
| Cycle 3 OTSL + 格式细化 | 95.48 | 97.63 | 92.33 |
| Cycle 4 最终精选 SFT | 95.69 | 97.76 | 92.73 |
| Stage 4 RL（+ PP-DocLayoutV3） | 96.24 | 97.86 | 94.16 |
| Stage 4 RL（+ Tele-layout） | 96.45 | 98.57 | 93.58 |

对比（同表）：Gemini 3 Pro 92.91、Qwen3-VL-235B 89.78、Kimi K2.5 84.53；专用解析器 TeleOCR 1.2B **96.91**、OvisOCR2 0.8B **96.58**、PaddleOCR-VL-1.6 0.9B **96.33**。

三处要一起读：

1. **Overall 上它不是第一**。默认版面检测器下 96.24，低于 TeleOCR、OvisOCR2、PaddleOCR-VL-1.6 三个同量级专用模型。摘要说的 SOTA 只是 formula CDM 98.57。「远超 Gemini 3 Pro / 235B」成立，但比较对象是通用 VLM。
2. **换一个版面检测器 overall +0.21、formula +0.71、table −0.58**。而 Tele-layout 是 TeleOCR 团队的检测器。区域级识别器的分数有一部分属于上游版面切分，作者把这一点单独报了出来（「to examine sensitivity to upstream layout segmentation」），这一点值得肯定。
3. **Table 6 是累计增益，不是单因素消融**（作者自己说的）。正文还有一句表里看不到的：某个中间轮次直接混入未过滤的合成表格与公式**掉了分**，过滤噪声标记、再平衡之后才恢复。RSI 第二圈以后不单调，这和 11-26 ELITE 十代里两次回退是同一个形状，而这篇没把掉分那一轮写进表。

### PTPv2：无损投机解码，这次在 BF16 下测到 100%

约 67M 的 4 层草稿模块，读冻结验证器的多层特征，块因果注意力，一次提 5 个 token。单张 H20、vLLM、**BF16**：

- 单请求延迟加速 **2.96×**（公式 3.78×、表格 3.36×）；并发 4–32 吞吐 1.39–2.36×；c=8 的 PTPv2 吞吐与 c=32 的 AR 持平（约 1,290 tok/s）而平均延迟 370 vs 1,454 ms。
- 在线接受率稳定约 78.3%（每步约 4.91 token）。并发高时加速比变小，作者归因于批量 AR 本身算力饱和，而不是接受率下降。
- **与 AR 逐 token 一致：非截断请求 100%，全部 99.96%**，不一致的只有 12 个撞到 4,096 token 上限的退化重复样本。

这和 09-15 那份记的 Orthrus 复现形成对照：那篇在 BF16 下只有约 45% 的轨迹精确匹配，FP32 下才 100%。差别我推测在机制：PTPv2 是标准的「草稿提议、验证器裁决」，输出 token 永远由验证器的 argmax 决定；Orthrus 是模型内共识。⚠️ 这是我的推断，论文没讨论数值精度问题，也没说明 AR 基线与 PTPv2 是否在相同 batch 组成下比较（批量组成会影响 BF16 下的数值）。99.96% 作为一个被实际测出来的数应当记下，适用条件是「这个 1B 模型、这批 29,849 个区域裁剪、最长 4,096 token」。

### 我的看法

- 「有界 RSI」是这两个月我见过把边界写得最清楚的一个：一句「source ≠ M_t」画在图上，还落到了路由规则里。
- 但它是在一个**有外部真值的窄领域**里做到的：OCR 可以靠多个强专家模型的共识和渲染比对给出可靠标签。开放式 agent 任务没有这样一群独立专家可用，这个做法能迁移多少不清楚。
- ⚠️ 自报、单基准、未报种子或区间；最终 0.21 分的差异（96.24 vs 96.45）是否超出噪声无法判断。

## 分主题（其余 14 篇，全部只读了 HF 摘要）

### 1. 评测：先定义「没用到证据」长什么样

- **[Clinical3D-Bench](https://huggingface.co/papers/2611.32094)**（4▲）：373 个按医院设计规范生成的病房布局、3,368 题、8 类，答案从 3D 场景算出，十位医生筛过布局。35 个 MLLM 里最好的开放模型 45.7%、专有模型 53.6%，**答案先验就有 40.8%**，医生在子集上 79.0%；32 个开放模型里 27 个在「以病人为参照的左右」两选一题上低于 40%（低于掷硬币）。最该记的是一个反事实探针：微调后的模型拿到 3D 地图作输入，**把地图换成另一段视频的地图（即便是真值）准确率几乎不变** ⟹ 地图在因果上没被使用。这和 09-15 记的 ModaLens（换图测答案改变率）、11-26 的 Speak When You See It（换视频后 IC-Acc 41.2→13.4）是同一件工具，而这次结论是「给了也没用」。作者的对策 GeoJeV 是让模型选择 3D 运算及参数、把运算结果作为证据加进选项分数，而不是把地图塞进上下文。另一个设计值得抄：**成对的场景状态**，测「相关证据变了答案会不会跟着变」。
- **[AIRIS](https://huggingface.co/papers/2611.34347)**（17▲）：把社会具身智能写成随时间锚定的 Attention → Intention → Reaction → Interaction 链，357 段第一人称视频、8,000 题、36 个能力维度；每次提问只给到该时刻为止的视频前缀，指标**奖励校准后的等待、惩罚过早下结论**。45 个模型的共同失效是「证据还不够就先猜意图」，且无法在同一 episode 里把介入时机、动作领域、具体执行对齐。⟹「该不该现在就答」被做成了打分项，与 CaRL 的「知道何时停」、VibeLifeBench 的「无事时保持沉默也判对」同一类。
- **[PhyCoVE](https://huggingface.co/papers/2611.29184)**（15▲）：533 个物理反事实编辑（刚体 / 弹性体 / 流体，删物体、改物理量、插物体），模拟案例由 coding agent 搭场景、物理求解器重算、每一步人工检查；真实案例从同一机位编辑前后连续录。提出 counterfactual fidelity：生成视频复现了多少「源视频 → 目标视频」的物理变化。七个模型里最好的只复现约 **七分之一**；「模型改的是场景长什么样，很少改它怎么演化」。该指标的模型排序与人类偏好几乎一致。
- **[Seeing Is Locating](https://huggingface.co/papers/2611.30564)**（1▲）：「决策模型」（输出候选标签上的概率分布而非文本，越来越多被当分类器和评估器用）的空间感知与地理偏差。只给文字坐标不够，空间感知需要视觉；开放权重决策模型准确率更高但错误在空间上更聚集；**五个主观话题上每个决策模型都给社会经济条件较差的地点打更低分**。⟹ 用 LLM 当评估器的偏差，这次落在地理维度上。

### 2. agent 产出可执行物（与 Deep Dive 1 同一方向）

- **[SOLVE](https://huggingface.co/papers/2611.34750)**（2▲）：免训练的多模态 LLM agent 每次调用写一串稀疏、有序的 6-DoF 末端关键位姿，运动规划器插值，执行后再写下一串；它自己决定关键位姿的数量和间距。理由：DROID 里多数遥操作演示可压成少数关键位姿。RoboDojo 74.5% / RoboLab 84.5%，平均每 episode **$1.7，比稠密控制的 agent 便宜 12×**；真机 16 个零样本任务 75/85 = 88%。它也从执行反馈里反思、每个任务提炼少量规则。⟹ 把 agent 的输出粒度调到与任务的真实稀疏度匹配，是成本与成功率同时变好的那种结构性选择。
- **[Beyond Code and Pixels / SlidesWeaver](https://huggingface.co/papers/2611.28010)**（10▲）：PPTX 生成的两条路，程序化（可编辑但呆板）与图像化（好看但文字压成像素不可编辑），用共享的 deck 级与 slide 级状态协调语言 agent 与视觉 agent，保留原生文本与几何。1,728 次生成、24 种系统–模型配置。⚠️ 摘要只说「consistently superior」，没给数字。
- **[Loupe](https://huggingface.co/papers/2611.31895)**（9▲）：知识密集的视频生成 agent，先检索并核验文本与图像证据，再写带参考图的时序 prompt。**Rubric-Based Credit**：用每个 prompt 的事实 / 视觉 / 时序要求给中间的检索与规划步骤打分，**RL 期间不渲染视频**。MiniMax-H3 总分 32.80 → 70.67；完整 RBC 比「SFT + 轨迹级 GRPO」高 5.27。⟹ 步级信用来自任务自带的 rubric，绕开了昂贵的视频级反馈。⚠️ 新建的 Search-VBench 只有 150 个留出 prompt。
- **[AdProducer](https://huggingface.co/papers/2611.31466)**（5▲，与 LoopedWAM 同组）：广告视频 agent，自主上网查产品、把卖点写成分镜交给冻结的视频生成器；SFT + 分镜级与视频级联合奖励的 RL。MiniMax H3 的 PG-Score 17.3 → 51.3，**不加训练迁移到 Veo 3.1：28.0 → 35.9**，Ad-Score 由独立裁判给。

### 3. 循环 Transformer 继续扩散到视觉与具身

- **[LoopDVR](https://huggingface.co/papers/2611.32067)**（11▲）：把预训练的稠密识别 Transformer（ViT 骨干 + 解码器）改成循环网络，按层间表征差异选共享组、最后一个骨干块保持独立、每层加独立 Loop Adapter，再蒸馏。参数约 −28%、精度相当；LoopDet-S 7.0M 参数 50.9 box AP。
- **[LoopedWAM](https://huggingface.co/papers/2611.25595)**（7▲）：世界动作模型里每个专家循环一个共享的 6 块核心，执行 30 层只存 12 块；视频专家每个 query 算一次、动作专家每个采样步都要重算，所以两边可以用不同深度。**弹性自蒸馏**训一个 checkpoint 覆盖多种动作深度 × 采样步数：LIBERO 96.0% @ 27.6 ms 或 95.2% @ 24.7 ms（H100）。0.58B 策略参数、无机器人预训练，LIBERO 96.1% / RoboTwin 2.0 91.9% / RoboCasaGR1 52.2%，峰值显存比 Fast-WAM 少 7.4×；真机 80 次 71.3%。消融：激进降低动作深度需要显式的预算感知训练。

11-26 那份记了三篇循环 Transformer（含 MoLT），本窗口又两篇，都在视觉 / 具身侧，动机都是「参数少、计算结构不变」。⚠️ 两篇都没谈可监控性；循环深度在视觉模型里不涉及 CoT，那条担忧不适用。

### 4. 效率：用已有的结构去剪

- **[On-Policy Codec Distillation](https://huggingface.co/papers/2611.31184)**（13▲）：条件 token（身份、草图、深度、运动视频）占了大部分计算，且大多冗余。用经典视频 codec 判断「什么是真正新的」去剪 token，再用 on-policy 自蒸馏（OPSD）训 DiT adapter 学会这个剪枝模式。16 种条件模态平均剪 66% 条件 token、质量几乎不降，去噪快 2×，KV cache 模式下内存最多 −73%。⟹ OPD 家族又一个用途：这次蒸馏的不是能力，而是一个外部算法（codec）给出的剪枝决定。
- **[Factorized Context Attention](https://huggingface.co/papers/2611.32423)**（2▲）：grid probing（对冻结模型用局部与跨步片段反复提同一个问题）其实是「从模型外部用 prompt 模拟出来的注意力」。FCA 把同样的模式做成原生的块稀疏注意力：输入只编码一次进 KV cache，所有片段作为带掩码的序列一次批量前向，用阶梯式位置排布让每个片段都留在训练过的位置范围内。长视频比单遍 +约 10 分、长篇小说 +9~14 分，能在超过 1,000 帧的视频和窗口 4 倍长的文本里找到 needle，同一输入的后续问题最快只要 grid probing 十分之一的时间。全程免训练。

### 5. 世界模型与视觉

- **[Point Dynamics as Proxy](https://huggingface.co/papers/2611.25946)**（0▲，含 Eric P. Xing）：机器人世界模型里物体常塌缩或乱动，归因是条件只说了机器人去哪、没说场景怎么响应。做法：首帧提升为 3D 点，用学习的点动力学模型模拟它们对机器人动作的响应，再渲染成像素对齐视频给任意视频模型读。DROID 上两种渲染器物体运动误差 −8.6% / −6.2%，真机双臂 −8.1%；**动力学越准视频越准、改点就能控视频**。⟹ 与 Real2SimLab 同一个判断：把动力学交给一个可检查的显式表示，而不是让一个视频模型隐式全包。
- **[High-Fidelity Image Matting / PixelMatte](https://huggingface.co/papers/2611.34929)**（21▲，窗口最高）：用像素空间 DiT（不经 VAE）做抠图，纯文生图模型无需成对图像预训练也能学会；P3M-500-NP 与 AM-2K 上 SAD 与梯度误差比 RenderMatte 降 24–44%。列入是因为它是窗口 upvote 最高的一篇，与主线关系弱。

## 趋势

1. **「证据有没有被用到」正在变成评测的标准部件。** Clinical3D-Bench 换地图、AIRIS 按时间前缀给证据并奖励等待、PhyCoVE 量「复现了多少物理变化」、Real2SimLab 用 `e_static` 定义零基线。四篇互不相干，都在问同一件事：分数有多少来自真正用上的信息。
2. **「产物要在 agent 不在场时重新跑出来」。** Real2SimLab 的冻结重跑与 session-consistent 检查、SOLVE 的关键位姿交给运动规划器执行、Point Dynamics 把动力学放进可编辑的点。agent 交的是可执行物，评测对象是执行结果。
3. **自我改进的边界写成了规则。** VenusOCR2.0 的「source ≠ M_t」＋留出集闸门；Loupe 用任务 rubric 而不是模型自评给步级信用。两篇都在「模型提出 / 外部判定」之间划线。
4. **免训练的结构改造**：FCA 把外部 prompt 模式改成原生注意力，Codec 剪枝把经典算法的判断蒸馏进 adapter，LoopDVR / LoopedWAM 把已有深度改成循环。共同点是不改任务、只改计算怎么组织。

## Open Questions

- Real2SimLab 的 session-consistent 通过率实际是多少？47 个 agent 里有多少的会话输出与冻结重跑不一致？这个数若高，现有 real2sim 基准上报的分数有多少来自会话里的人工或 agent 补救？论文没报。
- VenusOCR2.0 那个「混入未过滤合成数据而掉分」的中间轮次，掉了多少、哪一轮？表 6 没列。
- PTPv2 的 99.96% 与 Orthrus 的 45% 都在 BF16 下测，差别到底来自「验证器裁决 vs 模型内共识」，还是来自序列长度、模型大小、batch 组成？需要同一模型上两种机制对照。
- Clinical3D-Bench 换地图后准确率「几乎不变」，具体变了多少？是否在 GeoJeV 下也做了同样的换地图检验？
- 感恩节周之后，周一 11-30 桶会不会出现补偿性的大批次？下次检验点。

## References

| arXiv | 标题 | 桶 |
|---|---|---|
| 2611.34849 | [Real2SimLab: A Unified Platform for Real-to-Simulation Transfer](https://huggingface.co/papers/2611.34849) | 11-26 |
| 2611.32617 | [VenusOCR2.0: Towards Efficient and Effective Document Parsing](https://huggingface.co/papers/2611.32617) | 11-25 |
| 2611.34347 | [AIRIS: Benchmarking Social Embodied Intelligence in Egocentric Streaming Videos](https://huggingface.co/papers/2611.34347) | 11-26 |
| 2611.29184 | [PhyCoVE: Benchmarking Physical Counterfactual Video Editing across Diverse Material Dynamics](https://huggingface.co/papers/2611.29184) | 11-25 |
| 2611.31184 | [On-Policy Codec Distillation for Efficient All-in-One Video Generation](https://huggingface.co/papers/2611.31184) | 11-25 |
| 2611.32067 | [LoopDVR: Looped Transformer for Efficient Dense Visual Recognition](https://huggingface.co/papers/2611.32067) | 11-25 |
| 2611.25595 | [LoopedWAM: Looped World Action Models for Elastic Inference](https://huggingface.co/papers/2611.25595) | 11-25 |
| 2611.31895 | [Loupe: Reinforcing Knowledge-Intensive Video Generation Agents](https://huggingface.co/papers/2611.31895) | 11-26 |
| 2611.31466 | [AdProducer: Towards Agentic Advertising Video Generation](https://huggingface.co/papers/2611.31466) | 11-25 |
| 2611.32094 | [Clinical3D-Bench: Evaluating and Improving Spatial Intelligence of Multimodal LLMs in Hospital Environments](https://huggingface.co/papers/2611.32094) | 11-25 |
| 2611.30564 | [Seeing Is Locating: Spatial Awareness and Geographic Bias in Decision Language Models](https://huggingface.co/papers/2611.30564) | 11-25 |
| 2611.28010 | [Beyond Code and Pixels: Co-Generating Editable and Visually Rich Presentations](https://huggingface.co/papers/2611.28010) | 11-26 |
| 2611.32423 | [Factorized Context Attention: From Emulated to Native Grid Probing](https://huggingface.co/papers/2611.32423) | 11-25 |
| 2611.34750 | [SOLVE: Sparse, Ordered Keyposes Make LLM Agents Versatile and Efficient Robot Manipulator](https://huggingface.co/papers/2611.34750) | 11-26 |
| 2611.25946 | [Point Dynamics as Proxy for Robotic World Models](https://huggingface.co/papers/2611.25946) | 11-25 |
| 2611.34929 | [High-Fidelity Image Matting with Pixel-Space Diffusion Transformers](https://huggingface.co/papers/2611.34929) | 11-26 |
