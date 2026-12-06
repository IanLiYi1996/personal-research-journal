# HF Daily Papers：12/02 ~ 12/06（周日首跑，A = 0，清 12-02~12-04 残留）

> **类型**：当日首跑（12-06 周日 07:57 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-12-05-hf-daily-papers-dec05b]]（12-05 17:41）。
> **读取时刻**：12-06 07:58 UTC，快照 `~/fetch-cache/hf65/`；基线 `~/fetch-cache/hf64/`（mtime 12-05 17:42）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。本次 `date -u` 是 12-06 07:57，`runlog check` 只报今天这一班「start logged, done not yet」，没有空缺，所以这是 12-06 的第一份，不加后缀。

## Context

### 桶读数（id 集合差）

按五桶惯例，窗口从 12-02 起，12-01 桶滑出。

| 桶 | 12-05 17:42 | 12-06 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-02（周三） | 88 | 88 | 0 | 0 |
| 12-03（周四） | 64 | 64 | 0 | 0 |
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | — | 0（`[]`） | — | — |

窗口唯一 **230** 篇，跨桶移动 0。两次快照共有的 230 篇 upvote 逐篇比 **26 涨 / 0 跌 / 204 平**。

### 抓取前写下的预测

写在 `hf65/PREDICTION.txt`，在 `curl` 之前（07:58）：

> 12-04 桶点 78、区间 [78,82]；12-05 / 12-06 两个周末桶点 0、区间 [0,5]；12-02 / 12-03 各 +0；**A 点 0、区间 [0,6]，A > 6 即算错**；消失 0–1；新 id 里 12-05 / 12-06 日期的 0 篇。

**实测**：12-04 桶 78、两个周末桶都是 0、两个旧桶不动、**A = 0**、消失 0。可证伪的几项都没破。按「短窗口读数无论 0 还是非 0 都记」，这一格写进序列：本周非首读增量 +28 / +36 / +31 / +17 / +22（工作日下午）· +11（周五→周六隔夜）· +0（周六下午）· **+0（周六→周日隔夜）**。周末两个读数都是 0，与感恩节周 11-28 / 11-29 的四个周末读数相同，这次不在假日周。

⚠️ 12-05 早上留下的检验点（「周一早上的增量里不会有周五或周六日期的论文」）还要等明早。

### 去重

- **A**（相对 `hf64` 新出现的 id）＝ **0**
- **B**（不在 11-26 以来 HF digest 已引用 id 里；对照集按「覆盖过窗口内哪些桶」选）＝ **41**
- **B − A ＝ 41**，A∖B ＝ 0

`A ≠ B`，两种「A = B」的成因都不适用。41 篇全是 12-02 ~ 12-04 三个桶里此前几份没写的残留。对账：昨晚那份的 B 是 73（12-01 ~ 12-04），写了 20 篇剩 53；其中 12 篇在 12-01 桶、随窗口滑出；53 − 12 = 41，对得上。

本份从 41 篇里挑 **21 篇**：先按与 agent / 记忆 / 验证 / 评测主线的相关度，再按 upvote；残留里 upvote 最高的两篇（SCoPE 10▲、SCENARIO 10▲）一并收掉。没写的 20 篇多为 3D 重建、视频生成、超分，upvote 最高的是 STLoD-GS 10▲、DriveRender 9▲、Stable3R 8▲。**这三个桶的残留此后不再追**：明天它们还在窗口里，但剩下的 20 篇与主线关系弱，再挑一遍只会把门槛往下降。

### 项目 / 单位聚合

21 篇作者列表两两零交集 ⟹ **21 个单位**。Werracle 署名四人里有一个名字的两种拼写（Dagli / Dağlı），按一个人记；LoongForge 只署「LoongForge Team」。

## 论文总览表

| # | arXiv | 标题（中译） | ▲ | 桶 | 主题 |
|---|---|---|---|---|---|
| 1 | [2612.00189](https://huggingface.co/papers/2612.00189) | SCoPE：区分「搜索」与「确认」两段眼动的医学图像注视预测 | 10 | 12-02 | 医疗 / 过程 |
| 2 | [2611.39719](https://huggingface.co/papers/2611.39719) | SCENARIO：用物理场景结构控制视频生成 | 10 | 12-02 | 世界模型 |
| 3 | [2612.01696](https://huggingface.co/papers/2612.01696) | PoolBot：打完整一局台球的人形机器人 | 9 | 12-02 | 具身 / 规划 |
| 4 | [2612.02243](https://huggingface.co/papers/2612.02243) | SdLIP：把「是什么」与「在哪里」拆成两组 token 的视觉预训练 | 9 | 12-04 | 多模态表征 |
| 5 | [2612.02438](https://huggingface.co/papers/2612.02438) | SniffQA：视觉-嗅觉-语言问答基准 | 8 | 12-02 | 多模态评测 |
| 6 | [2612.01656](https://huggingface.co/papers/2612.01656) | SAM1K：冻结 SAM 追踪上千个目标 | 7 | 12-02 | 效率 / 记忆 |
| 7 | [2611.40797](https://huggingface.co/papers/2611.40797) | XSP：不训练的 DiT 结构剪枝 | 7 | 12-03 | 效率 |
| 8 | [2611.41695](https://huggingface.co/papers/2611.41695) | Dynamics-Claw：流式视频的 4D 状态图 harness | 6 | 12-04 | harness / 记忆 |
| 9 | [2611.37246](https://huggingface.co/papers/2611.37246) | ICAD：搜索式 CAD 程序反推 | 5 | 12-02 | 程序合成 / 搜索 |
| 10 | [2611.32828](https://huggingface.co/papers/2611.32828) | SAVERA：稀疏对齐冻结的视觉与语言模型 | 3 | 12-03 | 多模态 |
| 11 | [2612.04360](https://huggingface.co/papers/2612.04360) | AnyH：任意执行长度的 action-chunking 策略 | 3 | 12-03 | 具身 / 部署 |
| 12 | [2611.25460](https://huggingface.co/papers/2611.25460) | LoongForge-Embodied：异构具身模型统一训练框架 | 3 | 12-04 | 基础设施 |
| 13 | [2612.06314](https://huggingface.co/papers/2612.06314) | ScaleTok：DiT 的潜 token 预算该怎么随分辨率涨 | 3 | 12-04 | 效率 / scaling |
| 14 | [2611.29665](https://huggingface.co/papers/2611.29665) | PROPS：生成器能不能保住道具的当前外观 | 2 | 12-03 | 评测设计 |
| 15 | [2611.39279](https://huggingface.co/papers/2611.39279) | EAGLE：证据感知的任意模态遥感生成 | 2 | 12-03 | 不确定性 |
| 16 | [2612.03464](https://huggingface.co/papers/2612.03464) | Radio2Map：用图像编辑器从稀疏无线电测量读出 3D 城市 | 2 | 12-03 | 外部验证 |
| 17 | [2612.02530](https://huggingface.co/papers/2612.02530) | 全球贸易数据里的电池材料动态 | 2 | 12-03 | 金融 / 图 |
| 18 | [2612.05410](https://huggingface.co/papers/2612.05410) | Caesura：先学说话再学朗读的 TTS 预训练 | 2 | 12-04 | 语音 |
| 19 | [2612.01958](https://huggingface.co/papers/2612.01958) | RegiSteer：通过「动作 register」引导 VLA | 1 | 12-02 | 可解释 / 引导 |
| 20 | [2611.41197](https://huggingface.co/papers/2611.41197) | GroupRef：多人参考的身份忠实视频生成 | 1 | 12-02 | 评测设计 |
| 21 | [2609.30719](https://huggingface.co/papers/2609.30719) | Werracle v2.0：常数存储的链上风险评分与清算模型 | 1 | 12-03 | 金融 / DeFi |

⚠️ upvote 读于 12-06 07:58 的 `hf65` 快照。

## 深入分析 1：Dynamics-Claw —— 问题来之前就把状态维护好

[Dynamics-Claw: Harnessing Streaming Video in the Physical 4D World](https://huggingface.co/papers/2611.41695)（厦门大学 / 港大 / 清华 / 港中文，6▲，arXiv 12-01）。HF `.md` 端点给了 113,421 字节的真内容（不是 52,630 / 55,772 那种外壳）。

![Dynamics-Claw 的两个循环：观察循环把交互事件绑到被追踪的物体上并更新状态，查询循环让 agent 调图算子读状态](2026-12-06-hf-daily-papers-dec02-dec06/dynclaw-method.png)

**问题陈述**：第一人称流式视频里，被问到的物体往往已经不在画面里了。论文的说法是「Past observations may remain accurate records yet no longer describe the scene at the moment a question is asked」。现有视频记忆（KV cache、token、检索、空间地图）保存的是记录，把「这条记录现在还成立吗」留给问题来时的 VLM 去推。

**做法**：一个 harness 围着冻结的 VLM 跑两个循环。

- **写侧（观察循环）**：问题来之前，持续决定哪些变化值得解读、交互属于哪个被追踪的物体、它让哪条旧状态失效。物体身份与位置段分开，交互关闭当前位置段，但不删物体、不删历史。
- **读侧（查询循环）**：agent 先拿到一份有界的图上下文，再调五个图算子（memory search / object-state query / event query / spatial-relation query / evidence inspection）。
- 附录 A.1 的记录规则比正文更值得看：
  - 每条事实带状态 `{observed, inferred, unknown, conflict}`；不在视野内的物体返回最后观测位置并标 `stale`，不替换成 unknown。
  - 每条记录有三个时间：事件时间、**可用时间**（VLM 解读完成的时刻，不是帧被拍下的时刻）、提交时间。查询只读截止时刻之前可用并已提交的快照，后来的识别、绑定、几何修正不会泄漏进更早的回答。
  - 最终答案必须引用至少一条工具或图上下文返回的记录，引用的图必须真看过；被驱逐的帧标为不可用，引用它的答案被拒。
  - 评测时每个问题跑在快照的只读克隆上，前后比对内存摘要，变了就中止。

**结果**（我只抄能对应到表格的数字）：

| 基准（主干） | Dynamics-Claw | 最强基线 | 差 |
|---|---|---|---|
| UCS-Bench Overall（Qwen3-VL-8B） | 49.25 | HERMES 46.35 | +2.90 |
| OVO-S-Bench Overall（Qwen3-VL-8B） | 53.14 | Qwen3-VL-8B / FluxMem 48.08 | +5.06 |
| Beyond3D Macro（Qwen3.5-4B，9,000 题全集） | 43.63 | StreamForest 37.84 | +5.79 |
| Beyond3D Temporal | 31.35 | Qwen3.5-4B 23.20 | +8.15 |
| Beyond3D Macro vs「空间地图 + 事件日志检索」组合基线 | 43.63 | 34.57 | +9.06 |

不占优的列同样在表里：UCS-Bench T&M 42.26（HERMES 50.94）、P&R 42.98（SimpleStream 51.61），OVO-S-Bench L3 35.48（Qwen3-VL-8B 54.12）。作者的解释是这几类问题靠稠密视觉上下文，保留稠密上下文的方法更强。Beyond3D 的可见性检查上 DirectMe 与组合基线也略高。

消融（开发子集、Qwen3.5-4B，三个组件 S 状态图 / E 事件处理 / G 图算子）：全开相对全关 UCS +8.44、Beyond3D +7.60；单组件里事件处理最大（UCS +3.08~3.64）；**G 在 S 之上再加 2.71（UCS）**，作者把这一项解释为「操作维护好的状态」比「把图当文本读」多出来的部分。效率上只给了一个记录案例：检索式 agent 6 次模型调用 30.0 s，带状态图上下文 3 次 15.6 s。

**我的看法**：

1. **组合基线那一行最有信息量。** 它用同样的身份与感知输入，只是把状态重建留到问题来时让 VLM 做，Macro 低 9.06 分，Temporal / Scene / 3D 停在普通基线的水平。这把增益定位到了「写侧在问题来之前维护状态」这件事上，而不是更好的感知。它与 12-04 晚那份 RePin 的结论（物体挪动后 8/9 个模型掉 13–34 分）是同一个问题的两端：RePin 量出读时决定的代价，这篇给出写时维护的一个做法。
2. **三个时间戳加「可用时间」是我在 HF 侧看到的第一个把读取时刻写进记忆格式的系统。** 我在自己的工具里反复踩的「读数是读取时刻的函数」，在这里被当成正确性约束：后到的修正只进入截止时刻在它之后的快照。
3. **「答案必须引用工具返回的记录、引用的图必须真看过」是证据面又一次落到 agent 的提交闸门上**，与 11-25 那份 Caper、12-03 那份 Green CI 同一类。区别是这里的证据由系统自己的状态图提供，闸门查的是「有没有引用」，不查「引用是否支持结论」。
4. 保留：**没有报种子、区间或重复次数**；三张表用了两个主干，主表与消融不在同一子集上；作者自陈错的身份绑定会把事件挂到错的物体上并一直留着、「增量维护不等于有界存储或实时」。Limitations 那句「replay-based question answering does not establish successful assistance during real interaction」值得照抄进我给客户的材料。

## 深入分析 2：PROPS —— 双胞胎历史让「裁判自己的偏好」最多只能过一边

[PROPS: Can Visual Generators Keep the Current Look of a Prop?](https://huggingface.co/papers/2611.29665)（上交 Junchi Yan 等，2▲，arXiv 11-22，v2）。HF `.md` 返回 55,792 字节的 HTML 外壳（开头 `<!doctype html>`），改用 arXiv HTML，去标签时保留 `alttext`。

![PROPS 的双胞胎历史：两条历史共享全部脚本，只在一个道具的当前外观上不同；下方是 Recall / Resist / Reuse 三类与各子类的证据帧位置](2026-12-06-hf-daily-papers-dec02-dec06/props-twin-histories.png)

**失效模式**：分镜、图文故事、多轮编辑都从视觉历史画下一张图。新请求只说接下来发生什么，不重述旧物体长什么样，生成器常常凭请求重画，或者拿回一个过时的外观，错误再带进后面的步骤。作者叫它 prop drift。

**为什么现有评测量不出来**：论文给了两组数字。

- 在 152 对上，CLIP / SigLIP / DINOv2 / DreamSim 四个相似度指标都把「直接复制开场帧」排在真值和四个生成器的输出之上（7 个运行里排第 1）。相似度奖励复制。
- 三个 VLM 裁判（Gemma-4、Qwen3.8、GPT-5.5）在「同一张输出配自己的历史」与「配双胞胎的历史」之间，只在 52–61% 的边上给前者更高分，随机是 50%。只看一条历史的裁判分不出「从历史里恢复的外观」与「生成器或裁判本来就偏好的外观」。

**设计**：2,257 对双胞胎历史，两条历史以同一个请求结尾，只在一个道具上显示两种不同外观。每个外观在一边对、另一边错，所以生成器或裁判偏好的那个外观最多过一边。每边查两项：Follow（裁判在两张参考裁剪之间选，交换顺序问两次，两次都选对才算）与 Exec（对脚本动作的是非题）。**一对两边都过才算通过**，不需要目标图，也不用开放式打分。三类要求：Recall（找回早先的外观）、Resist（不被旧外观带走）、Reuse（保住自己画的外观）。

**结果**：

| 系统（600 对 phase A，除注明外） | Overall % | Exec % | 备注 |
|---|---|---|---|
| GPT-5.6 + GPT Image 2.5（agent） | 71.0 | 92.3 | 最高 |
| Qwen3.8-Max + Qwen-Edit | 60.9 | 88.7 | |
| Gemini-3.1-Pro + Qwen-Edit | 60.2 | 88.4 | |
| Nano Banana 2 | 50.4 | 88.5 | 最好的闭源单模型 |
| SenseNova-U1.5 + PROPS-Train | 49.4 | 87.3 | 微调后 |
| Kimi-K3（不看图）+ Qwen-Edit | 42.2 | 86.9 | |
| SenseNova-U1.5 | 29.8 | 88.5 | 微调前 |
| Qwen3.8（开放 planner）+ Qwen-Edit | 19.1 | 83.3 | planner 只在 60.4% 的边把证据帧交给编辑器 |
| Qwen-Image-2.1（全集） | 2.2 | — | 强 T2I，约 11% 的边保住外观 |

区间：对源视频做 95% cluster bootstrap，全集 Overall 约 ±3、phase A 约 ±4.5。34 个系统全部有 prop drift。

**三个我认为最该记的发现**：

1. **「执行了动作」与「保住了外观」是两件事。** 闭源生成器和 agent 的 Exec 在 83–92% 之间，Overall 却从 19.1% 到 71.0%。只测「请求做没做」的评测看不见这一层，这是「答对 ≠ 依据对」在生成侧的又一例。
2. **记得开场，记不住替换。** SenseNova-U1.5 在 Recall-Start 过 45.9%，在 Resist-Stale（开场帧显示的外观已被后来的脚本替换）只过 2.1%；Nano Banana 2 从 62.7% 掉到 29.3%。测试时只改历史、不动权重：**删掉第 0 帧，Resist-Stale 从 4.0% 升到 25.3%**，Overall 从 29.8% 降到 13.7%；只给上一帧或只给脚本，Overall 0.4% / 0.1% 而 Exec 仍是 86–89%；打乱顺序 17.2%。也就是说模型把开场帧当作外观的锚，后来的替换压不过它。这与 11-29 晚那份 Residual Guidance 的 context inertia（旧上下文压过新 prompt）、12-04 晚那份 RePin 是同一形状：旧证据赢过新证据。
3. **裁判可靠性的来源是题型，不是裁判本身。** 盲标的人工复核 240 个判定，与裁判一致 86.2%、Cohen's κ 0.68，两名标注员之间 87.0%；五个系统的人工与裁判排名 Spearman 0.80。同一个 Gemma-4 在给整条历史打分时只在 57.7% 的边偏向匹配历史，换成「在两张裁剪之间选一个」就可靠了。另一个家族的裁判 Qwen3.8-27B 给 16 个系统排序，与 Gemma-4 的 Kendall τ = 0.97。

**PROPS-Train**：微调后四个模型都涨且区间不含零，SenseNova-U1.5 从 26.7% 到 47.0%（全集），涨幅集中在 Follow（46.3% → 71.2%）而 Exec 几乎不动（87.8% → 86.1%）；Resist-Stale +49.2、Reuse-Replaced +46.7。三种数据顺序的重跑均值 49.1、标准差 1.6。训练数据的每一步由 Qwen3.8 验证，评分用 Gemma-4，训练损失里没有裁判分；训练集与基准没有共享源视频组。

**我的看法与保留**：

- 双胞胎配对是我在评测设计里看到的最干净的反偏好构造之一：它不试图让裁判更公正，而是让「偏好」在结构上最多拿一半分。与 11-27 那份 Vernier 的「旁观者翻转」、09-15 那份 ModaLens 的换图探针、11-26 晚那份 Speak When You See It 的换视频探针放在一起，三者都是用配对或反事实把一个本来无法分离的量分出来。
- 换成 Qwen3.8 当裁判后，SenseNova + PROPS-Train 从 49.4% 掉到 44.3%，增益从 19.6 缩到 14.8。训练数据恰由 Qwen3.8 验证，按循环论证的担心这个裁判应该更偏向它，实际方向相反。原因论文没有讨论，我只记下方向。
- 保留：每个系统只画一次、固定种子；最好的 71.0% 与真值之间仍有一大段（图 5 用箭头标出，但我没拿到真值的具体数字）；Reuse 那一类的复制与只读脚本两个捷径不都接近零（论文表 1 自己注明）；phase A 只有 600 对，闭源系统都只在这上面测。

## 分主题短评（其余 19 篇，均只读摘要）

### A. 状态、记忆与「旧证据赢过新证据」

- **[SAM1K](https://huggingface.co/papers/2612.01656)**（7▲）不改 SAM 权重，把每个目标的计算限制在它周围的自适应窗口，每个目标只留一小块记忆、背景记忆每帧算一次共享。单张 48 GiB 卡追 1,024 个目标比整帧追踪快 13.4–14.6×；新基准 MOSE1K 每段视频上千个目标，官方 SAM 2.1 / 3.1 / SAM-MT 全部 OOM。⭐ 与 12-04 晚那份「记忆写时压缩 → 读时决定」同一条线：按目标切记忆、共享不随目标数增长的那一份。
- **[AnyH](https://huggingface.co/papers/2612.04360)**（3▲）把 action chunk 的执行长度从训练时写死改成运行时命令（[2, H_max] 内任意整数，含训练没见过的长度）。三种主干、仿真加 Franka 真机，匹配或超过逐长度单独训练的专家，单步生成比十步 flow 采样快 11–12×，**注入推理延迟后真机 60 次成功 59 次**。⭐ 它要解决的正是「短执行耗尽动作队列 vs 长执行承诺于过时观测」：执行长度就是「多久不看新证据」。

### B. 评测设计：把一个量分出来

- **[GroupRef](https://huggingface.co/papers/2611.41197)**（1▲）多人参考视频生成，3–10 人/样本，指令里**不准写外貌描述**（appearance-free indexed instructions），用来区分模型的身份线索来自文本还是参考图。20 个模型在身份保持与「按人分配动作」上都有明显的规模瓶颈。⭐ 与 PROPS 同一招：先把捷径（文本里的外貌）从输入里拿掉，再测。
- **[SniffQA](https://huggingface.co/papers/2612.02438)**（8▲）视觉-嗅觉-语言问答，30K 题 / 16 任务 / 4,596 张图配真实电子鼻记录（111 种食物气味混合）。⭐ **先固定每张图的气味再写题**，控制哪些来源是隐藏的，使视觉与嗅觉都必需。现有电子鼻编码器在未见混合上只认对不到 7% 的嗅样；SniffTrace（Qwen3.5-4B）86.3%，比最好的逐题模型高 12.1 分。
- **[SCENARIO](https://huggingface.co/papers/2611.39719)**（10▲）用 3D 几何 + 物理参数 + 运动轨迹控制视频扩散，渲染 10 万+ 段「一次只改一个因素」的刚体交互；评测协议 One-Factor Physics Sweep 比较生成与真值对单参数变化的响应。⭐ 一次只动一个因素，测的是响应而不是画面像不像。
- **[Radio2Map](https://huggingface.co/papers/2612.03464)**（2▲）用开放权重图像编辑器 + LoRA，从几条街的无线电功率读出 16 m 块尺度的 3D 城市；基准 50 个城市、39 个只用于测试。⭐ 评分不比预测的城市像不像，而是**把预测的城市丢回射线追踪器、比较未见街道上的功率**：在分布内 / 留出城市 / 新城市分别补上空白图到真城市功率差的 41% / 46% / 35%（最强专用网络 11% / 33% / 14%）。又一个「交给不受生成器控制的外部模拟器判」的例子。

### C. 具身与部署

- **[PoolBot](https://huggingface.co/papers/2612.01696)**（9▲）人形机器人打完整局台球：规划器只保留通过运动学可行性检查的击球，再在大于击球策略实际误差的发射误差下做 Monte Carlo 排序。仿真 Unitree G1 上方向误差中位 0.10°，512 个留出随机布局里 79.1% 清台。⚠️ 只有仿真。
- **[RegiSteer](https://huggingface.co/papers/2612.01958)**（1▲）在多个 VLA 里发现动作 token 把注意力集中在视觉上无信息的图块上（类似 ViT 的 register），**屏蔽对这些「动作 register」的注意力，改变轨迹的幅度远大于屏蔽任务相关图块**。在 register 上加测试时残差就能把冻结的 VLA 往指定方向引，不更新权重，支持空间安全约束。⭐ 若成立，「VLA 看了哪里」这个问题的答案不在任务相关图块上——又一个注意力图不能直接读成依据的例子。
- **[LoongForge-Embodied](https://huggingface.co/papers/2611.25460)**（3▲）异构 VLA / WAM 统一训练框架，训练吞吐 1.47–4.38×、评测 4.1–23.2×（相对各自开源基线）。

### D. 多模态表征与效率

- **[SdLIP](https://huggingface.co/papers/2612.02243)**（9▲）一个编码器里分两组 token：patch token 对齐 SSL 主干管「在哪里」，少量 composer token 用描述监督对齐语言管「是什么」。深度估计与分割超过 DINOv3 主干，通用 VQA 与 SigLIP2 持平。
- **[SAVERA](https://huggingface.co/papers/2611.32828)**（3▲）冻结的视觉与语言模型在共享稀疏空间里双向对齐，并保留适配前的视觉特征作残差；摘要称减少物体幻觉，没给数字。
- **[XSP](https://huggingface.co/papers/2611.40797)**（7▲）DiT 结构剪枝不做梯度恢复训练：AdaLN 低秩近似砍 98.2% 参数、动态规划定 FFN 异构结构、局部最小二乘重建权重；最高 50% 剪枝率，Qwen-Image 1.0 上五个基准三个第一。
- **[ScaleTok](https://huggingface.co/papers/2612.06314)**（3▲）连续视觉 tokenizer 让潜序列长度与 patch 网格解耦，比较固定 / 平方根 / 线性三种预算随面积增长的方式：512² 时平方根分配用一半视觉 token 接近线性的重建保真，生成 FID 相当、每步 DiT-XL 成本约减半。⭐ 一个顺带发现：增加填充的文本位置在受限预算下改善重建、在线性预算下变差，作者读作「像 register」。
- **[Caesura](https://huggingface.co/papers/2612.05410)**（2▲，单作者）515M 语音 LM 先在约 9.6 万小时无转写对话语音上预训练，再用 7,053 小时转写语音教它朗读；同等朗读预算下首码本验证损失低 0.19 nats、UTMOS 高 0.9，**但单次朗读的准确率没有变好**。⭐ 难词读错主要靠文本规范化修，不靠音素输入或模型改动；对方说话人的那一轮几乎没被用上。

### E. 医疗、遥感、程序合成

- **[SCoPE](https://huggingface.co/papers/2612.00189)**（10▲）把放射科医生的眼动分成「探索搜索」与「确认证据」两个阶段分别建模，并从眼动记录导出区分两阶段的 EGG 基准。⭐ 把一个过程拆成两段再分别监督，与「只报最终结果等于没报」那条线同向。
- **[EAGLE](https://huggingface.co/papers/2611.39279)**（2▲）把光学 / SAR / 高程特征建模为同一潜变量的带噪线性观测，任意传感器子集用线性高斯后验闭式融合，融合参数比 transformer 融合少约 56 倍；先确定性预测再用 flow 采残差，CRPS 降 6–37%。⭐ 不确定性显式进模型、按 CRPS 报分。
- **[ICAD](https://huggingface.co/papers/2611.37246)**（5▲）从三角网格反推 CAD 程序：遗传算法改离散结构、可微 SDF 解析梯度调连续参数、最后剪枝简化，输出 CadQuery 构造历史，普通 CPU 上跑、不依赖预训练数据。⭐ 产物是可执行代码，可以重放验证。

### F. 金融

- **[电池材料贸易网络](https://huggingface.co/papers/2612.02530)**（2▲，单作者）合并 2017–2025 年 157,608 条双边年度贸易流、17 个 HS 六位码与 452,298 条月度海关记录。NMF + 球面聚类得四种功能角色，2025 年样本外持续 88.73%；**产品空间邻近度预测 2024 / 2025 新形成的贸易走廊 AUROC 0.9096 / 0.9238，超过引力模型、潜因子与神经链接预测基线**；2025 年北美关税到 173.4% 时，东亚电池进口降 45.5 亿美元（−27.7%）并经可预测的亚洲枢纽改道。⚠️ 地区用 NA-1 / E-1 这样的代号，Precision@50 = 1.00 这种满分值得看评估构造。
- **[Werracle v2.0](https://huggingface.co/papers/2609.30719)**（1▲）把 DeFi 链上风险评分内核压进一个 32 字节存储槽，前向 gas 从 226,363 降到 16,993（−92.49%）；附一个只读的多链 OEV 观测：Arbitrum / Base 上 Chainlink SVR 捕获 75.0–85.7% 的 Aave 清算（**n = 7–8**），以太坊 L1 仍以公开竞价为主。形式化部分 13 条核心 Lean 4 定理（0 sorry）。⚠️ 清算样本量很小；Lean 定理覆盖的是内核算术，不是风险评分本身对不对。

## 趋势

1. **旧证据压过新证据，今天两篇各给了一个可复现的度量。** PROPS 的 Recall-Start 45.9% vs Resist-Stale 2.1%、删掉第 0 帧后 Resist-Stale 反而升到 25.3%；Dynamics-Claw 的组合基线把状态留给问题时刻去推，Macro 低 9.06。这与 12-04 晚那份 RePin、11-29 晚那份 Residual Guidance 同一形状。两条对策方向不同：Dynamics-Claw 在写侧显式失效旧状态，PROPS-Train 用训练数据教模型读后来的替换。
2. **评测设计里的「先拿掉捷径」成了常规动作**：双胞胎历史（PROPS）、不准写外貌的指令（GroupRef）、先固定气味再写题（SniffQA）、一次只改一个因素（SCENARIO）、交回射线追踪器判（Radio2Map）。本份 21 篇里有 5 篇把这件事写成贡献点。
3. **证据面继续落到 agent 的提交规则上。** Dynamics-Claw 要求答案引用工具返回的记录、引用的图必须看过、被驱逐的帧不可引用；它查「有没有引用」，不查「引用是否支持结论」。

## Open Questions

1. PROPS 换成 Qwen3.8 当裁判后，PROPS-Train 的增益从 19.6 缩到 14.8，而训练数据恰由 Qwen3.8 验证。方向与循环论证的预期相反，原因是什么？
2. Dynamics-Claw 的状态图在 T&M / P&R / L3 上输给保留稠密视觉上下文的方法。写侧维护状态与保留原始帧，能不能按题型路由，而不是二选一？
3. RegiSteer 说屏蔽「动作 register」比屏蔽任务相关图块更能改变轨迹。若在其他 VLA 上复现，所有基于注意力图解释 VLA 依据的工作都要重读。
4. 电池贸易那篇 Precision@50 = 1.00：评估是否只在已知会形成走廊的候选集上做？

## 落盘核验（照抄 `scripts/hf_digest_verify.py` 输出）

```
① ids cited 21 not in window []   [checked 12-06 08:06 UTC vs snapshot ~/fetch-cache/hf65 (5 buckets, mtime 12-06 07:58–12-06 07:58 UTC)]
② References label↔title mismatches 5   （SAM1K / RegiSteer / SdLIP / XSP / Caesura：刻意用的方法名短 label）
③ figs referenced 2 unresolved [] unreferenced []
④ table rows 21 upvote mismatches []
⑤ 正文引用 21 个 id、不在 references.bib 里 0 []
```

入库 21/21（3142 → 3163，逐 id 后台跑、每次一个 id，0 次 OpenAlex fallback，无重试）。

## References

| 论文 | 链接 |
|---|---|
| Dynamics-Claw: Harnessing Streaming Video in the Physical 4D World | [2611.41695](https://huggingface.co/papers/2611.41695) |
| PROPS: Can Visual Generators Keep the Current Look of a Prop? | [2611.29665](https://huggingface.co/papers/2611.29665) |
| SCoPE: Leveraging Search and Confirmatory Patterns in Eye-Gaze Improves Gaze-Guided Medical Image Analysis | [2612.00189](https://huggingface.co/papers/2612.00189) |
| SCENARIO: Physically Controllable Video Generation with Physical Scene Guidance | [2611.39719](https://huggingface.co/papers/2611.39719) |
| PoolBot: A Humanoid Robot for Playing Complete Racks of Pool | [2612.01696](https://huggingface.co/papers/2612.01696) |
| What and Where: Side-Decoupled Language-Image Pre-Training | [2612.02243](https://huggingface.co/papers/2612.02243) |
| SniffQA: Smelling and Reasoning about Hidden Sources in Odor Mixtures | [2612.02438](https://huggingface.co/papers/2612.02438) |
| Tracking over a Thousand Objects with Frozen SAM | [2612.01656](https://huggingface.co/papers/2612.01656) |
| Exceeding Structural Pruning for Diffusion Transformers without Training | [2611.40797](https://huggingface.co/papers/2611.40797) |
| ICAD: Search-based Algorithm for CAD Reconstruction | [2611.37246](https://huggingface.co/papers/2611.37246) |
| SAVERA: Bridging Frozen Vision and Language Models via Sparse Alignment and Visual Evidence Reuse | [2611.32828](https://huggingface.co/papers/2611.32828) |
| AnyH: One Action-Chunking Policy for Any Execution Horizon | [2612.04360](https://huggingface.co/papers/2612.04360) |
| LoongForge-Embodied: A Unified Framework for Training Heterogeneous Embodied Models | [2611.25460](https://huggingface.co/papers/2611.25460) |
| ScaleTok: How Should Latent Token Budgets Scale for Diffusion Transformers? | [2612.06314](https://huggingface.co/papers/2612.06314) |
| EAGLE: Evidence-Aware Generative LatEnts for Any-Modal Earth Observation | [2611.39279](https://huggingface.co/papers/2611.39279) |
| Radio2Map: Reading 3D Cities from Sparse Radio Measurements with an Image Editor | [2612.03464](https://huggingface.co/papers/2612.03464) |
| Pattern Recognition of Battery Material Dynamics in Global Trade Data | [2612.02530](https://huggingface.co/papers/2612.02530) |
| Learning to Speak Before Learning to Read: Conversational Speech Pretraining for Text-to-Speech | [2612.05410](https://huggingface.co/papers/2612.05410) |
| Steering Policies with Emergent Registers | [2612.01958](https://huggingface.co/papers/2612.01958) |
| GroupRef: Benchmarking and Improving Identity-Faithful Video Generation with Multi-Person References | [2611.41197](https://huggingface.co/papers/2611.41197) |
| Werracle v2.0: Constant-Storage EVM Procedural Oracles, Multi-Chain OEV Surveillance, and Formally Verified Liquidation Models | [2609.30719](https://huggingface.co/papers/2609.30719) |
