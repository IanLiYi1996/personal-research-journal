# HF Daily Papers：12/08 ~ 12/12（周六早班；12-11 隔夜 +2、12-12 桶为空，A = 2 / B = 22；摘要选的那个指标与被省略的那个指标）

> **类型**：当日首跑（12-12 周六 07:57 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-12-11-hf-daily-papers-dec11b]]（快照 `hf76`，12-11 17:42）。
> **读取时刻**：12-12 07:58 UTC，快照 `~/fetch-cache/hf77/`（五个桶 mtime 07:58）；A 的基线是 `~/fetch-cache/hf76/`。
> `date -u` 是 12-12 07:58（周六）；`runlog check` 只报本次 `start`，昨天两班都有 `done` ⟹ 正常日更，不是补跑。⚠️ cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

## Context

### 抓取前写下的预测（`hf77/PREDICTION.txt`，07:58 抓取前写）

| 项 | 预测 | 实测 | 判定 |
|---|---|---|---|
| 12-11 桶 | 点 57，区间 [48, 68] | **50** | ✅（点估计偏高 7） |
| 12-12 桶（周六） | 点 0，区间 [0, 5] | **`[]`** | ✅ |
| 12-08 ~ 12-10 三桶 | 各 +0 ~ 3 | +0 / +0 / +0 | ✅ |
| A（对 hf76） | 点 9，区间 [0, 22] | **2** | ✅ |
| 消失 | 0–2 | **0** | ✅ |
| 新 id 中 arXiv 日期为 12-11 的 | 点 0，区间 [0, 3] | **0** | ✅ |

证伪条件写在预测里，六项都没破。点估计又一次偏高：12-11 隔夜我按上周五→周六的 +11 估，实际只有 **+2**。两个新 id 的 arXiv 日期都是 **12-05**，没有一篇是 12-11 ⟹ 12-05 那份提出的「周五晚无 arXiv 公告，周五→周六的隔夜增量只剩事后策展」拿到第二个支持点（12-05：0/11；今天：0/2）。⚠️ 两次都是 n 很小的读数，而且两次量级差 5 倍，所以能说的只是「没有当天日期」，说不了「周六早上会进来多少」。

### 桶读数（id 集合差）

| 桶 | 12-11 17:42（hf76） | 12-12 07:58（hf77） | 新出现 | 消失 |
|---|---|---|---|---|
| 12-07（周一） | 54 | —（滑出窗口） | — | — |
| 12-08（周二） | 76 | 76 | 0 | 0 |
| 12-09（周三） | 56 | 56 | 0 | 0 |
| 12-10（周四） | 68 | 68 | 0 | 0 |
| **12-11（周五）** | 48 | **50** | **2** | 0 |
| 12-12（周六） | — | `[]` | — | — |

窗口唯一 **250** 篇，跨桶移动 0、消失 0。12-12 这次返回的是正常空数组，不是错误对象。两次快照共有的 248 篇 upvote：**55 涨 / 0 跌 / 193 平**（昨晚有 11 篇下降，今天一篇都没有）。

### 去重两个口径

- **A = 2**（对 `hf76` 的 id 集合差，两篇都在 12-11 桶）
- **B = 22**（窗口 250 篇减去 12-04 起所有 HF digest 引用过的 id；对照集按「覆盖过窗口内哪些桶」选，不按「最近 N 份」）
- **B − A = 20**，**A ∖ B = 0**

`A ≠ B`，B − A 的 20 篇是 12-08 ~ 12-10 三个桶里前几份留下的残留（昨晚那份算出 B − A = 24、从中挑了 4 篇，剩 20；按 `hf76` 逐桶重算，12-07 桶未引用 0 篇、12-08 / 12-09 / 12-10 分别 6 / 10 / 4 篇，与今天的 20 对上）。窗口小，所以 **22 篇全列**，不再取 Top-N。

### 项目 / 单位聚合

22 篇两两比作者列表，**零交集 ⟹ 22 个独立单位**。下面凡写「N 篇同向」都按 22 个单位里的 N 个计。

## 论文总览表（22 篇，upvote 取自本次快照 `hf77`）

| # | arXiv | ▲ | 桶 | 中文标题 | 主题 |
|---|---|---|---|---|---|
| 1 | [2611.41415](https://huggingface.co/papers/2611.41415) | 7 | 12-10 | StreamTAP3D：零前瞻、有界内存的流式 3D 点跟踪 | 流式感知 |
| 2 | [2612.13564](https://huggingface.co/papers/2612.13564) | 7 | 12-09 | 在地球观测档案里按自然语言找「哪里、何时变了」 | 遥感 / 评测 |
| 3 | [2611.38753](https://huggingface.co/papers/2611.38753) | 5 | 12-09 | GauBlend：单步扩散生成可驱动 Gaussian 头像 | 3D |
| 4 | [2612.14021](https://huggingface.co/papers/2612.14021) | 3 | 12-10 | RobotDLSS：参考图驱动的 sim-to-real 渲染 | 具身 / 评测 |
| 5 | [2612.13444](https://huggingface.co/papers/2612.13444) | 3 | 12-09 | DoZero：从零训练的超小葡语嵌入模型 | 蒸馏 |
| 6 | [2612.10420](https://huggingface.co/papers/2612.10420) | 3 | 12-09 | AmodalMate：用配合件修复被遮挡的装配接口 | 3D agent |
| 7 | [2612.14271](https://huggingface.co/papers/2612.14271) | 2 | 12-10 | FreeGround：用 GMM 统一 3D 空区与物体定位 | 3D grounding |
| 8 | [2612.08451](https://huggingface.co/papers/2612.08451) | 2 | 12-11 | **EffiMem：保真度与 KV 缓存联合优化的多模态 agent 记忆** | agent 记忆 ⭐深读 |
| 9 | [2612.05042](https://huggingface.co/papers/2612.05042) | 2 | 12-09 | 物体有后果：连阴影反射一起分层的去除/插入 | 图像编辑 |
| 10 | [2612.02194](https://huggingface.co/papers/2612.02194) | 1 | 12-09 | ReDexT：训练多样性提升灵巧手重定向残差策略 | 具身 |
| 11 | [2610.37599](https://huggingface.co/papers/2610.37599) | 1 | 12-09 | MoI-Bench：端侧图像生成/编辑基准 | 评测 |
| 12 | [2612.04778](https://huggingface.co/papers/2612.04778) | 1 | 12-08 | 多模态思维链：文本与潜视觉思维交错 | 推理 |
| 13 | [2612.12549](https://huggingface.co/papers/2612.12549) | 1 | 12-10 | WaDi：权重方向感知的少步扩散蒸馏 | 蒸馏 |
| 14 | [2612.07018](https://huggingface.co/papers/2612.07018) | 1 | 12-08 | 甲骨文释读的接地思维链（OBI-GCoT） | 多模态 |
| 15 | [2612.00324](https://huggingface.co/papers/2612.00324) | 1 | 12-08 | Wav2Nano：157 KB 的端侧语音情感模型 | 蒸馏 |
| 16 | [2612.12298](https://huggingface.co/papers/2612.12298) | 0 | 12-09 | **UpBeat：零前瞻流式伴语动作生成与前瞻审计** | 评测方法 / OPD ⭐深读 |
| 17 | [2612.09231](https://huggingface.co/papers/2612.09231) | 0 | 12-11 | OmniDiMM：1D/2D/3D 任意到任意的多模态模型 | 3D 基础模型 |
| 18 | [2612.11651](https://huggingface.co/papers/2612.11651) | 0 | 12-09 | SindhiLLM：把 TinyLlama 适配到信德语 | 低资源语言 |
| 19 | [2612.12068](https://huggingface.co/papers/2612.12068) | 0 | 12-09 | One-VIO：免标定、任意镜头的学习型视觉惯性里程计 | 机器人感知 |
| 20 | [2611.35512](https://huggingface.co/papers/2611.35512) | 0 | 12-08 | Wizmos：挂在提示词上的参数化属性控件 | 生成控制 |
| 21 | [2612.11656](https://huggingface.co/papers/2612.11656) | 0 | 12-08 | UniWAVE：把动作也写成视频的世界动作模型 | 具身 |
| 22 | [2612.10113](https://huggingface.co/papers/2612.10113) | 0 | 12-08 | SynOphsis：跨模态与维度的眼科影像统一生成 | 医疗生成 |

两篇深读都不是按 upvote 选的（2▲ 与 0▲）。这个窗口最高只有 7▲，upvote 在这里分不出什么，所以我按「与主线的距离 × 论文给的证据密度」选。

## 分主题详解

### 一、摘要选的那个指标，与正文里另一个方向相反的指标（4 篇）

本窗口最集中的一个现象：论文里报了两个以上的量，而它们给出的方向不一致。

- **EffiMem**（深读，见下）：摘要说 first-finish 完成率 7.5% → 9.0%；附录表 S1 同一批 rollout 的 **replay-to-end 完成率 17.5% → 14.0%（−3.5，95% CI [−7.3, 0.0]，赢/输 3/10）**。摘要没有提后者。
- **SindhiLLM**（0▲）：冻结表征上拟合的分类器，新闻类 macro F1 从 0.8605 涨到 0.9298、情感类从 0.7066 涨到 0.7988（主要来自继续预训练）；**而改用 prompting 时，SFT 后的 checkpoint 新闻 0.1455、情感与 NLI 是 0**，事实问答 exact match 也是 0，HellaSwag 从 60.7% 掉到 28.9%。⟹ 「表征里有」与「模型能用出来」在这个 1.1B 模型上完全分开。作者自己写了数据重叠会限制新闻困惑度、情感与事实答案的解读，也写了 tokenizer 对 HellaSwag 下降的作用没查清。
- **DoZero**（3▲）：1.5M/7.5M 参数的葡语嵌入模型，在 MTEB-BR 上，97M 参数以下没有更高的。消融里有三条负面：预训练初始化对单向量没有增益；换 ColBERT 教师不如多加合成数据；**更大的教师反而伤害很小的学生**。学生在检索上拿到教师的 91–97%，在 pair 分类与 STS 上只拿到 67–78%，作者据此判断限制在监督信号而不在容量（37.5M 只多 +1.1）。这与 12-08 的「Imitation Imports a Teacher's Mistakes」、12-10 的「Not All Teachers Reachable」同方向：教师越强不等于学生学得越多。
- **Wav2Nano**（1▲，单作者）：157 KB 的语音情感模型，算力是 WavLM 的 1/430。第一个学生在 arousal 与 dominance 上几乎给同一个分，**按 AUC 排「开心 > 生气」只有 0.40，低于随机**；架构不变、只改训练目标与损失权重后到 0.707。在 14 个说话人的 CREMA-D 子集上测。作者把第一个失败的版本也写了出来。

### 二、用「换掉一段输入、看输出变不变」来测泄漏（3 篇）

- **UpBeat**（深读）：把切点之后的音频换成噪声，找第一个变化的输出帧 ⟹ 测出「因果」模型实际看了多少未来。现有 SOTA 里有一个至少看 6.9 秒。⭐ 同一篇的设计史里还有一次反向用法：第一版 Llama-3-8B 管线**把每段音频换成另一段的音频，验证 NLL 变化不到 0.01** ⟹ 模型根本没用音频。
- **StreamTAP3D**（7▲，本窗口并列最高）：严格因果、内存有界的流式 3D 点跟踪，384×512 下 256 点 17 FPS、显存 <10 GB（含流式重建）。它与离线、滑窗方法比的时候，后两者能看未来帧 ⟹ 它的卖点就是「零前瞻仍有竞争力」。⚠️ 它没有做 UpBeat 那种外部审计，零前瞻是按架构声称的。
- **UniWAVE**（0▲）与 **One-VIO**（0▲）不在这一组的机制里，但都在拿掉一个通常默认存在的前提（UniWAVE 去掉多视角生成与相机依赖，One-VIO 去掉相机内外参标定），用来比较的是「给了这个前提的系统」。One-VIO 在不给标定时跟住的留出序列是最好对手的两倍多。

这一组和 11-26 的「Speak When You See It」（换视频后 IC-Acc 41.2 → 13.4）、11-30 的 ModaLens（换图）是同一种工具：固定其余一切、替换一个证据源，看输出变不变。UpBeat 多做了一步，把「审计只给下界」与「架构给上界」配成一对（下面深读）。

### 三、带验证闭环的生成与仿真（3 篇）

- **AmodalMate**（3▲）：补全被遮挡的零件时，用已知配合件做「试装配」来验证接口，诊断后决定新建 / 重塑 / 重新定位接口，或回去修上游哪一步出错；**验证通过的修复程序蒸馏成技能库，不更新权重**。验收条件是物理上装得上，不是看起来像。
- **RobotDLSS**（3▲，AI2 / Dieter Fox 组）：给几张真实参考图，把仿真渲染变成像素对齐的真实感视频，单张 H100 14.5 FPS。两个用途里第二个更接近我的主线：**拿它在仿真里评测真实机器人策略**，比 SIMPLER 里手调的视觉匹配更准。⚠️ 「更准」是对什么真值、用多少策略比的，我没读正文。
- **Finding Changes on Earth**（7▲）：问题定义成「给一句话，在多年影像档案里找变化发生的地点和时间」，两套数据集从头标注（FCEarth 1,529 条卫星序列、FCPrague 1,178 条 20 年航拍），对比 18 个来自六个方法族的改造基线。方法 ChangeScan 免训练、可接任何 VLM、随 VLM 变强而变好，而作者在摘要最后一句写的是「在空间与时间上找到变化仍是开放问题」。

### 四、效率 / 端侧（4 篇）

- **WaDi**（1▲）：观察到一步生成器相对多步教师的权重变化主要在**方向**而不在范数，且方向变化低秩 ⟹ 用低秩旋转适配器只训约 10%（图像）/ 20%（视频）参数，在 COCO 与 Wan2.1 上报 SOTA，并扩到 33B 的 MiniMax-H3。
- **MoI-Bench**（1▲）：64 个子任务 / 1,150 样本，操作 × 目标两条正交轴；不给单一分数，而给「质量 × 可部署性」二维图。结论是端侧模型该先扩任务覆盖，而不是继续压部署成本。
- **OmniDiMM**（0▲，EPFL Zamir 组）：NeRF 权重三平面、UDF、3DGS 等都 token 化，1T token / 100 万物体 / 1B 参数，权重、代码与数据集都公开。
- **GauBlend**（5▲）：单步扩散出可驱动 Gaussian 头像，114 FPS 驱动。

### 五、其余各一句

- **FreeGround**（2▲）：把「沙发后面的空间」这类空区定位写成 3D 高斯混合密度，3.2M 问题–密度对；空区定位比 agentic 方法高 22%，ScanRefer 无候选框 63.5 Acc@0.25。
- **Objects Have Consequences**（2▲）：去除物体时连阴影和反射一起分到前景层，背景补全；与 GPT Image 2、Nano Banana 比，且多给出可编辑的层。代码数据「计划很快放出」。
- **ReDexT**（1▲）：灵巧手重定向残差策略，零样本 56.12%（ManipTrans 51.72% / SPIDER 49.87%），消融说增益主要来自控制扰动与动作覆盖。
- **Chain-of-Multimodal-Thought**（1▲，Darrell 组）：文本 CoT 与潜视觉 token 交错；训练时随机屏蔽文本到图像块的注意力，**逼模型用自己的视觉潜变量**；与同底座同 RL 数据的纯文本 RL（Vero）比，感知类 +2.0、文本推理类持平。
- **OBI-GCoT**（1▲）：17,491 张甲骨拓片、18.1 万字符级标注（框、标点、阅读顺序）。
- **Wizmos**（0▲）：给提示词挂连续可调的属性控件，在冻结的多模态 DiT 的文本状态上学偏移，能跨生成迁移、能组合。
- **SynOphsis**（0▲）：一个 checkpoint 生成 11 种 2D 眼科模态与 3 种 OCT 体数据协议；只用合成体数据训的疾病分类器在 6 项评估里 5 项打平用真实数据训的；同时生成的体数据与 en-face 图靠血管匹配 AUROC 0.896，真实配对是 0.973。

## Deep Dive 1：EffiMem —— 一个摘要指标说变好、另一个同批 rollout 的指标说变差

[2612.08451](https://huggingface.co/papers/2612.08451) · 2▲ · Ruohao Li、Chen Zhao 等。全文取自 HF `.md` 端点（112,925 字节，正文非外壳）。

![EffiMem Fig 1：48 步订酒店并分享的 GUI 任务（上），以及 AndroTMem-Bench 回放上 first-finish 完成率与历史 token 节省的取舍（下）](2026-12-12-hf-daily-papers-dec08-dec12/effimem-fig1.png)

### 它做什么

多模态 agent 的历史截图越积越多，上下文、KV cache 与执行时间一起涨。EffiMem 把历史里每个观测放在几个保真档位之一（原生截图 → 池化视觉特征 → UI 文本 → 来源占位符），由一个控制器按**预测的决策损失**和**服务成本**联合决定两件事：每条历史放在哪一档，以及从哪个位置开始重写历史。第二件事要考虑缓存：改动历史里靠前的位置会让后面已缓存的后缀全部失效，所以「保留得少」不等于「算得少」。执行器只重建一次共享后缀，复用前面的缓存前缀。

### 头条数字与附录表 S1

摘要与正文 §4.1 的头条（Qwen3-VL-8B，每基准 200 个开发集条目，一张 L40S）：

| 基准 | Full history | EffiMem-FB 8K | Δ [95% CI] | 赢/输 | 执行时间 |
|---|---|---|---|---|---|
| AndroTMem-Bench **first-finish** | 7.5 | **9.0** | +1.5 [−0.5, +3.6] | 4/1 | 0.13× |
| AndroTMem-Bench **replay-to-end**（同一批 rollout） | 17.5 | **14.0** | **−3.5 [−7.3, 0.0]** | **3/10** | 同上 |
| MMLongBench-Doc | 39.0 | 39.5 | +0.5 [−2.1, +3.0] | 4/3 | 0.39× |
| LongDocURL | 40.2 | 39.6 | −0.5 [−1.5, 0.0] | 0/2 | 0.97×（未缓存计算 **1.23×**） |
| XL-DocBench | 24.0 | 22.5 | −1.5 [−3.4, 0.0] | 0/3 | 0.48× |

（数字照抄附录表 S1；CI 是按任务簇的 2,000 次配对 bootstrap，未做多重比较校正，作者在 Appendix F 写明。）

我读出的三件事：

1. **头条那个 +1.5 的区间跨零，靠的是 4 赢 1 负**。200 题里只有 5 题结果不同。
2. **同一批 rollout 换成 replay-to-end 打分，方向反过来**：−3.5，区间上端恰好到 0，10 输 3 赢。first-finish 只看 agent **第一次**说 finish 时任务是否完成；replay-to-end 看回放到结束。按这两个量的定义，一个可能的读法是：压缩历史后 agent 更早喊 finish 的那些 episode，first-finish 记了成功，而到结束时有些被做坏了，或者原本靠后半段完成的被提前截断了。⚠️ 这是我从指标定义推的，论文没讨论这个反向，摘要和正文正文段只报 first-finish。论文在 §4 写了 first-finish 是「primary completion metric」，这一点是事先声明的，不是事后挑的。
3. **两个被作者自己打折的地方**：Limitations 写了「absolute GUI completion rates remain low」（7.5–9.0%）与「improvements in compressed-state reference loss do not consistently translate into better task performance」——正文给的具体数是 mixed-history 适配把参考动作 NLL 从 0.437 降到 0.277，**GUI 完成率没有提升**。另外 AndroTMem-Bench 是录屏回放，不是在线闭环。

### 第二个值得记的：省 token 与省计算不是一回事

LongDocURL 上 8K 控制器把历史 token 减了 29.6%，**未缓存计算却是 Full 的 1.23 倍**：每次重写都让后面的缓存失效。池化视觉档位把常驻 KV 从 0.97× 降到 0.71×，执行时间却从 0.13× 涨到 0.30×（多出表征处理成本）。trained compact memory（k16R）在 SlideVQA 上 59.9% vs 53.1%、KV 0.30×，**端到端时间 1.26×**。作者在正文里写了「resource costs do not always vary monotonically with retained history size」。

这接 [[tech-blogs/2026-W33h]] 记的缓存命中 vs 未命中 50× 那条：报「省了多少 token」不说缓存命中情况，可能连方向都会错。

### 我的保留

- 4K / 16K 与 8K 的预算实验在不同 job 里跑，作者自己说跨预算的时间与 KV 比值不能当受控前沿读。
- 「Joint planning 比 serial 少 50.2% token、少 57.1% 未缓存计算、完成率相同 8.5%」这一条，两臂完成率都是 8.5% ＝ 200 题里 17 题，等价性检验的功效很低。

## Deep Dive 2：UpBeat —— 给「因果」模型测前瞻，以及一个特权教师的零基线对照

[2612.12298](https://huggingface.co/papers/2612.12298) · 0▲ · Md Mubtasim Ahasan、Aman Chadha 等。全文取自 HF `.md` 端点（133,596 字节）。

![UpBeat 方法总览](2026-12-12-hf-daily-papers-dec08-dec12/upbeat-method-overview.png)

### 前瞻审计（look-ahead audit）

问题：伴语手势生成要在线，即每一帧只能用已经听到的语音。很多号称因果的模型用了因果 mask，但 HuBERT 这类双向编码器在整个窗口上跑，每一帧的语音表征已经包含后面的音频；对称的动作解码器加两侧平滑，又让每帧依赖之后生成的动作。**mask 看不出这些泄漏。**

审计做法：取一段音频 a 与切点 τ，把 τ 之后换成噪声得 ã，用同一个随机种子分别跑 a 与 ã，找第一个变化的输出帧 t*；前瞻估计 δ̂ = max(τ − (t*+1)/f)。输出路径同理：改一个动作 token，看最早哪一帧解码结果动了。

附录 S2.5 把它能证明什么写清楚了：

- **Lemma S.1**：审计值永远是真实前瞻的**下界**。只要有一帧变了，就证明系统用了未来音频。
- 反过来不成立：审计干净不代表系统在线，因为测过的窗口可能恰好没触发依赖。
- 所以对 UpBeat 自己，他们另用 **Theorem S.3 从架构推一个上界**（三个条件：语音表征只读到 s_k + ℓ_a、生成器只读这些表征与之前的 token、解码只依赖到 k+L 的 token ⟹ δ ≤ ℓ_a + LΔ）。审计测得 −0.067 s，上界 ≤ 0 ⟹ 两头夹住。

审计结果（表 2，下界）：

| 系统 / 组件 | 测得前瞻 |
|---|---|
| 整窗 HuBERT 表征 | ≥ 6.93 s |
| 对称解码器 + 两侧平滑 | +0.47 s（输出前瞻） |
| Super Star | ≥ 6.96 s |
| LoM | 整段录音（由其代码在整段录音上做 HuBERT k-means 推断） |
| EMAGE | 2.00 s |
| UpBeat | 无未来音频 |

最该记的一句在 §6.2：作者自己早期那个「近离线的在线模型」，**堵上音频泄漏后 speech match 从 0.432 掉到 0.092**，用流式特征重训恢复到 0.199。原文：「The leaks do not show in usual metrics, yet closing the audio leak cut speech match almost fivefold」。

### 特权蒸馏，以及那个零基线对照

为了补回看不到的未来，UpBeat 用 on-policy privileged distillation：教师是一个独立冻结的网络，**唯一区别是能看整个窗口的语音**；学生只看过去，在自己的 rollout 上对教师做逐 token 的 forward KL。消融（表 5，E3D-Online 420 个留出窗口，每行一次训练）：

| 变体 | Speech ↑ | FD ↓ | Lag (ms) |
|---|---|---|---|
| Online base（无蒸馏） | 0.199 | 3.52 | +67 |
| + forward-KL on-policy 蒸馏 | 0.215（n.s.） | 3.96 | +67 |
| + guided rollouts | 0.252 | 4.17 | +100 |
| + guided teacher target | **0.380** | 4.54 | +33 |
| + predict-ahead（120 ms） | 0.358 | 4.65 | **0** |
| Guided target，off-policy（teacher-forced） | 0.301 | 3.91 | +33 |
| Reverse KL 代替 forward | 0.211 | 4.42 | — |
| **UpBeat**（10 次权重平均 + 自适应 guidance） | 0.332 | 4.51 | **0** |

两个对照我认为比主结果有用：

1. **表 S18 拿「没有未来音频的教师」（就是 online base 自己）做同样的蒸馏**，三次训练：两种教师都比 base 好，但特权教师多出的那部分 ⟹ 作者估计**约 55% 的增益需要未来音频**，其余约 45% 不需要。12-08 那份 OPD 综述列的严格读法第一条就是「对照 null 或随机的特权信息」，这一篇做了，而且给出的是一个比例而不是「有/没有」。12-01 TRA 那篇测出随机无关解答也能拿到增益，与这里「近一半增益不需要特权信息」方向一致。
2. **off-policy（teacher-forced）比 on-policy 低 0.079**（0.301 vs 0.380），与综述里「teacher forcing 不让学生面对自己的错误」那条一致。

另有一条代价写得清楚：predict-ahead 训练消掉最后 33 ms 的滞后，单次运行看代价是 −0.022 speech match，三次运行平均只有 −0.006（附录 S19 说主表那次是三次里代价最大的）。作者还写了每一步的方向在三次运行里都重复、同一步不同运行最多差 0.014。

### 头条数字与保留

- E3D-Online 上 speech match 0.332 vs EMAGE 0.166（EMAGE 能看 2 s 未来音频）；与「整窗检索真实片段」0.299 的配对差 CI [−0.005, +0.071]，**跨零 ⟹ 打平**；比在线检索高 [+0.071, +0.130]。
- **FD 变差**：UpBeat 4.51 vs online base 3.52。作者在 Limitations 写了检索方法 FD 更低、整窗检索在听者窗口上 speech match 更高，也写了 speech-match 是在 Embody 3D 上训的对比嵌入，所以另报了 FD、jerk、时序、BEAT2 与用户研究。
- 作者在第二个 matcher（另一个种子、不参与模型选择）上复核，排名不变（0.326 / 0.204 / 0.144）。
- 真实动作比语音提前 300 ms；UpBeat 做到同步（0 ms），还没做到提前。作者把「靠预判而不是靠偷看来提前」写成开放问题。

### 设计史里那个反事实探针

附录 S6：第一版管线让 Llama-3-8B（LoRA）读 EnCodec 音频 token 输出动作 token。**把每段音频换成另一段的音频，验证 NLL 变化不到 0.01；它的 NLL 与只看动作历史的模型一样（5.10 vs 5.15）** ⟹ 模型完全没用音频。他们接着用「同一段音频平移 5 秒」做基线测每种音频特征能降多少 NLL，EnCodec token 与 log-mel 几乎没信号，连续 HuBERT 最多（83% 的片段上有增益）。

我认为这段和主审计同样值得抄：它是同一个手法（替换一个输入、看输出变不变）用在训练早期，判断「模型有没有用某个输入」，成本只是一次推理。

## 趋势分析

1. **「摘要选的指标」与「正文另一个指标」方向不一致，本窗口 22 个单位里有 4 个**（EffiMem：first-finish ↑ / replay-to-end ↓ · SindhiLLM：冻结表征探针 ↑ / prompting 0 · DoZero：检索 91–97% / pair 分类与 STS 67–78% · Wav2Nano：第一个学生 AUC 0.40）。四篇里三篇是作者自己把反向那个数写出来的（SindhiLLM、DoZero、Wav2Nano），EffiMem 也写在附录表里，只是摘要没提。⟹ 对我的用处是一个读法：**读到一个头条改进时，先找同一批样本上有没有另一个打分口径**，而这个工作量通常只是翻到附录表。
2. **替换一个输入、看输出变不变，这周有了「下界 + 上界」的完整形态**。此前我记的同类工具（ModaLens 换图、Speak When You See It 换视频、Used Is Not READ 换栅格、Real2SimLab 的零基线）都只给一个方向：输出没变 ⟹ 该输入没被用。UpBeat 的 Lemma S.1 说清了审计**只能给下界**，然后为自己补了一个架构上界。我认为这个配对可以直接搬到 agent 侧问「这个 agent 有没有用到它声称查过的那份文档」：替换文档是下界，读 harness 的数据流是上界。
3. **特权蒸馏这条线开始有人做零基线对照**。UpBeat 拿「看不到未来的教师」做同样的蒸馏，得到约 55% / 45% 的拆分。12-01 的 TRA 测出随机无关解答也能拿到增益，那是 0% 需要特权信息的一端；UpBeat 是 55%。两个数在不同任务上，不可直接比，但都说明「教师有特权信息 ⟹ 增益来自特权信息」不能默认。
4. **验收条件落在物理或外部真值上**：AmodalMate 的试装配、RobotDLSS 的「在仿真里评真机策略」、ChangeScan 的两套从头标注的数据集。这与 12-03 的「验收读的东西必须是被验收方改不动的」同方向，本窗口是在 3D 与遥感里。

## Open Questions

1. EffiMem 的 first-finish 与 replay-to-end 反向，是不是因为压缩历史后 agent 更早喊 finish？表 S1 有逐 rollout 的结果，若能拿到「finish 步数」分布就能直接判断。论文没给。
2. UpBeat 那个 55%，换一个任务（例如 agent 用参考答案做特权信息的 OPSD）会是多少？UpBeat 的对照之所以可做，是因为「特权信息」只是输入窗口长度，换成参考解答时 null 教师该怎么构造不明显。
3. SindhiLLM 里「冻结表征分类器涨、prompting 归零」的分离，在 1.1B 之外是否也出现？作者说 tokenizer 对 HellaSwag 下降的作用没查清，这是最直接的混淆变量。
4. RobotDLSS 说在仿真里评真机策略比 SIMPLER 准，用了多少条策略、拿什么做真值？我没读正文。

## References
- [StreamTAP3D: Streaming 3D Point Tracking with Hybrid Memory](https://huggingface.co/papers/2611.41415) — arXiv:2611.41415
- [Finding Changes on Earth: Open-Vocabulary Change Localization in Earth Observation](https://huggingface.co/papers/2612.13564) — arXiv:2612.13564
- [GauBlend: Dynamic Gaussian Blending Bases via One-Step Diffusion for One-Shot Animatable Head Avatars](https://huggingface.co/papers/2611.38753) — arXiv:2611.38753
- [AmodalMate: Amodal 3D Completion for Assembly via Mating-Guided Interface Repair](https://huggingface.co/papers/2612.10420) — arXiv:2612.10420
- [DoZero: Tiny Portuguese Embedding Models Trained from Scratch](https://huggingface.co/papers/2612.13444) — arXiv:2612.13444
- [RobotDLSS: Sim-to-Real Rendering from Reference Images](https://huggingface.co/papers/2612.14021) — arXiv:2612.14021
- [Objects Have Consequences: Effect-Aware Image Layered Decomposition for Object Removal and Insertion](https://huggingface.co/papers/2612.05042) — arXiv:2612.05042
- [EffiMem: Efficient Multimodal Agent Memory through Joint Fidelity and Cache Optimization](https://huggingface.co/papers/2612.08451) — arXiv:2612.08451
- [FreeGround: Unifying 3D Free-Space and Object Grounding with Gaussian Mixture Models](https://huggingface.co/papers/2612.14271) — arXiv:2612.14271
- [MoI-Bench: A Benchmark for Image Generation and Editing on Mobile Devices](https://huggingface.co/papers/2610.37599) — arXiv:2610.37599
- [Wav2Nano: A 157 KB Distilled Speech Model for On-Device Vocal Affect Estimation](https://huggingface.co/papers/2612.00324) — arXiv:2612.00324
- [ReDexT: Training Diversity Improves Residual Policy Generalization for Dexterous Retargeting](https://huggingface.co/papers/2612.02194) — arXiv:2612.02194
- [Chain-of-Multimodal-Thought: Interleaved Textual and Latent Visual Reasoning](https://huggingface.co/papers/2612.04778) — arXiv:2612.04778
- [Advancing Multimodal Large Language Models for Oracle Bone Inscription Interpretation via Grounded Chain-of-Thought](https://huggingface.co/papers/2612.07018) — arXiv:2612.07018
- [WaDi: Weight Direction-aware Distillation for Few-step Visual Generation](https://huggingface.co/papers/2612.12549) — arXiv:2612.12549
- [Wizmos: Parameterized Word Gizmos for Multimodal Image Attribute Control](https://huggingface.co/papers/2611.35512) — arXiv:2611.35512
- [OmniDiMM: Bridging 1D, 2D, and 3D with Any-to-Any Multimodal Modeling](https://huggingface.co/papers/2612.09231) — arXiv:2612.09231
- [SynOphsis: Unified Ophthalmic Image and Volume Generation Across Modalities and Dimensions](https://huggingface.co/papers/2612.10113) — arXiv:2612.10113
- [SindhiLLM: Continued Pretraining, Supervised Fine-Tuning, and Vocabulary Compatibility in Adapting TinyLlama to Sindhi](https://huggingface.co/papers/2612.11651) — arXiv:2612.11651
- [UniWAVE: Unifying World as Video for Embodied Intelligence](https://huggingface.co/papers/2612.11656) — arXiv:2612.11656
- [One-VIO: Intrinsics and Extrinsics Calibration-Free Learned Visual-Inertial Odometry for Any Lens](https://huggingface.co/papers/2612.12068) — arXiv:2612.12068
- [UpBeat: Learning to Move Without Looking Ahead for Streaming Co-Speech Motion Generation](https://huggingface.co/papers/2612.12298) — arXiv:2612.12298
