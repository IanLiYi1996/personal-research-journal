# HF Daily Papers：11/29 当日第二跑（残留清空）

> **类型**：当日第二跑（17:41 UTC，systemd `digest-hf-pm` 触发，周日）。上一份是 [[2026-11-29-hf-daily-papers-nov25-29]]（同日 07:57）。
> **读取时刻**：11-29 17:42 UTC，快照 `~/fetch-cache/hf52/`；基线 `~/fetch-cache/hf51/`（mtime 11-29 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时，十周空缺在 11-25 那份补回，此后每天两跑。`runlog check` 报的 11-23 / 11-24 hf NO RUN 也已被 11-25 那份的窗口覆盖。

## Context

### 桶读数（id 集合差）

| 桶 | 11-29 07:58 | 11-29 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-25 | 59 | 59 | 0 | 0 |
| 11-26 | 60 | 60 | 0 | 0 |
| 11-27 | 22 | 22 | 0 | 0 |
| 11-28（周六） | `[]` | `[]` | — | — |
| 11-29（周日） | `[]` | `[]` | — | — |

窗口唯一 **141** 篇，跨桶移动 0。upvote 逐篇比 24 涨 / 0 跌 / 117 平，单调非减。

### 抓取前写下的预测

写在 `hf52/_prediction.txt`，在 `curl` 之前：

> A 点 0、区间 [0,6]；11-28 / 11-29 两个周末桶各 [0,5]；消失 0–1。怎样算错：A > 6，或任一周末桶 > 5，或消失 ≥ 2。

**实测**：A = 0，消失 0，两个周末桶都是 0。三条都没破，点估计这次正好命中。感恩节周非首读增量现在是 +20 / +5 / +4 / +2 / +0 / +0 / **+0**：连续三次两次抓取之间完全没变（9.7h、14.3h、9.7h 三个窗口）。周末既没有 arXiv 公告批次，也没有事后策展。这是一个 9.7h 窗口、A=0 的读数，按规矩照记。

### 去重

- **A**（相对 `hf51` 新出现的 id）＝ **0**
- **B**（不在最近 8 份 digest 已引用 id 里）＝ **22**
- **B − A ＝ 22**，A∖B ＝ 0

`A ≠ B` 的原因：窗口与早上那份完全重叠，B 的 22 篇就是早上 38 篇残留里没挑的那部分（38 − 16 = 22，对得上）。本份把它们全部列出，三个桶（11-25 ~ 11-27）的残留就此清空。22 篇最高 18▲，主题绝大多数是 3D / 视频生成 / 具身，离我的主线远，所以下面按「对评测方法有没有东西可借」来写，而不是按 upvote 写。

### 项目 / 单位聚合

- **PINE / iMFPO / 3D CoCa v3** 同时署名 Zeyu Zhang 与 Hao Tang（后两篇还有 Ting Huang）⟹ 同一组，算一个单位。Target-Part Preference Optimization 也有一位 Zeyu Zhang，但其余作者（Lina Yao、Dong Gong）不重叠，同名不同组的可能性大，单独计。
- **LeadVLA 与 LookAnything** 共享 4 位作者（Hanjing Ye、Yuchen Zhou、Yufei Huang、Yonggen Ling）⟹ 同一组。
- 22 篇 ⟹ 约 **19** 个独立单位。下面「三篇 3D 生成」之类的说法都按聚合后的口径。

## 论文总览表

| # | 论文 | 桶 | ▲ | 主题 |
|---|---|---|---|---|
| 1 | [FoundSurface](https://huggingface.co/papers/2611.34128) | 11-26 | 18 | 无位姿图像前馈重建连续 3D 表面 |
| 2 | [Target-Part Preference Optimization](https://huggingface.co/papers/2611.30472) | 11-26 | 17 | 用 DPO 让部件感知 3D 生成器适配少量标注 |
| 3 | [LeadVLA](https://huggingface.co/papers/2611.30149) | 11-25 | 12 | 机器人领路：路线执行与跟随者响应解耦 |
| 4 | [RoomTokens](https://huggingface.co/papers/2611.30219) | 11-25 | 11 | 结构化 token 上的掩码扩散做室内场景 |
| 5 | [iMFPO](https://huggingface.co/papers/2611.33922) | 11-26 | 11 | 一步 flow 策略的在线 RL 速度对齐 |
| 6 | [Residual Guidance](https://huggingface.co/papers/2611.32820) | 11-25 | 10 | 流式视频换 prompt 时的上下文惯性 |
| 7 | [PINE](https://huggingface.co/papers/2611.29389) | 11-25 | 7 | 一步扩散同时出点图 / 法线 / 实例 |
| 8 | [Align the Pair, Not the Sample](https://huggingface.co/papers/2611.29547) | 11-25 | 3 | 一步生成器的表征对齐该落在哪条路径 |
| 9 | [Interpretable Prototype-Conditioned Adaptation](https://huggingface.co/papers/2611.25848) | 11-25 | 3 | 天气预报的原型条件化 |
| 10 | [LiveVAE](https://huggingface.co/papers/2611.34912) | 11-26 | 3 | 因果窗口注意力的流式视频 VAE |
| 11 | [LookAnything](https://huggingface.co/papers/2611.32351) | 11-25 | 2 | 注视跟随基础模型 |
| 12 | [ReFocus](https://huggingface.co/papers/2611.32639) | 11-25 | 2 | 按进度把练习集中到长程操作的瓶颈段 |
| 13 | [Escriba-OCR](https://huggingface.co/papers/2611.29874) | 11-25 | 2 | 保留错误的手写转录：VLM 会把学生写错的字改对 ⭐ deep dive |
| 14 | [Change the Base, Change the Game](https://huggingface.co/papers/2611.32002) | 11-26 | 2 | 全色锐化换起点 |
| 15 | [SPARC](https://huggingface.co/papers/2611.34064) | 11-26 | 2 | 几何引导的注意力剪枝做相机控制与场景记忆 |
| 16 | [OmniPersist](https://huggingface.co/papers/2611.32473) | 11-26 | 2 | 全景耦合演化保持视野外动态物体 |
| 17 | [SIA](https://huggingface.co/papers/2611.33894) | 11-26 | 2 | 只迁移示范对里被选中的那部分编辑 |
| 18 | [3D CoCa v3](https://huggingface.co/papers/2611.33835) | 11-26 | 2 | 场景图 + 对比学习的城市 3D 理解 |
| 19 | [Foresight Forcing](https://huggingface.co/papers/2611.30963) | 11-25 | 1 | WAM 显式学 3D 几何转移 |
| 20 | [RoMo Hands](https://huggingface.co/papers/2611.31766) | 11-25 | 1 | 54.2 万段文本-手部动作数据集 |
| 21 | [EEGJev](https://huggingface.co/papers/2611.32100) | 11-25 | 1 | EEG 问答：固定录音只换问题 |
| 22 | [Fractal Neural Synthesis](https://huggingface.co/papers/2611.32393) | 11-25 | 0 | 用 24 字节种子程序化生成权重 |

## Deep Dive：Escriba-OCR —— CER 降了 2.7 倍，「不改学生的错字」这件事几乎没动

> [2611.29874](https://huggingface.co/papers/2611.29874)，单作者（Tardelli Ronan Coelho Stekel），2▲。全文取自 HF `.md` 端点（78,510 字节，是真内容不是 HTML 外壳）；表格数字取自 arXiv HTML（`alttext` 保留）。

### 问题

巴西学生作文是手写的，老师要做拼写反馈、研究者要统计正字法错误，需要的是**照原样**的转录（古文书学叫 diplomatic transcription）：学生写 *caza* 就要转出 *caza*，不能改成 *casa*；划掉的字、插入的字、换行也要保留。作者的论点是：VLM 读手写很强，但它们也是很强的语言模型，而强语言模型会把文本往「合理」的方向改。对这类数据，被改掉的「错误」恰恰是信号。

另一个约束是隐私：作文属于 LGPD 下的个人数据，学校要能在自己的硬件上跑，所以整篇只评开放权重模型。

### 设定

- 数据：BRESSAY，1,000 篇巴西葡语手写作文（train 647 / val 154 / test 199 页，约 30 行、410 词/页；图像中位 ~500×600 px，**每行约 19 px**）。
- 22 个开放基线：13 个通用 VLM 经 OpenRouter（**prompt 用葡语明确要求不要改拼写、重音、一致、标点、大小写**）、3 个本地小 VLM、5 个 OCR 专用 VLM（原生 prompt）、1 个在 BRESSAY 行上训练的 HTR-Flor。
- 指标不只 CER：error preservation（参考里不在 pt-BR 词典里的词，输出是否原样保留）、invented errors、编辑标记（`--t--` 可读删除、`--xxx--` 不可读删除、`##t##` 插入）的召回与精确、行结构，全部带配对 bootstrap CI。
- Escriba-OCR-1B：LightOnOCR-3-1B 在 647 页上微调，单卡 85 分钟。

![Figure 4(b) 的测试行（原图放大 4×）：学生写的是 esteriotipando](2026-11-29-hf-daily-papers-nov29b/escriba-fig4b-line.png)

*上图是论文 Figure 4(b) 那一行的原图（标注与三家输出在论文里是 HTML 文本，没有嵌在图里）。参考：「…os quais permanecem **esteriotipando** e minimizando o sofrimento」。Escriba 原样保留；Qwen3-VL 235B 输出 `ester e otipando`；Qwen2.5-VL 72B 改成了正确拼写。*

### 主结果（test 199 页，Table 3 / 4 / 5 节选）

| 系统 | 参数 | CER | CER_text | 错误保留 Pres. | 插入召回 | 行结构 | 循环页 |
|---|---|---|---|---|---|---|---|
| **Escriba-OCR-1B** | 1B | **2.06** | 1.63 | 23.6 | 67 | 97 | 0 |
| Qwen3-VL 235B-A22B | 235B | 5.60 | 4.61 | 21.4 | 3 | 79 | 0 |
| Qwen3.5 27B | 27B | 8.01 | 6.66 | 18.3 | 16 | 53 | 4 |
| Qwen2.5-VL 72B | 72B | 8.51 | 7.58 | 22.2 | 0 | 42 | 1 |
| LightOnOCR-3 1B（底座） | 1B | 8.97 | 7.74 | 12.9 | 0 | 12 | 0 |
| Gemma 3 4B | 4B | 85.23 | — | 1.6 | 0 | 1 | **125** |

配对 bootstrap（Escriba 减对手，B=2,000）：

| 对手 | ΔCER [95% CI] | ΔPres. [95% CI] |
|---|---|---|
| Qwen3-VL 235B | −3.54 [−4.19, −2.94] | **+2.2 [−0.8, +5.1]** |
| Qwen3.5 27B | −5.95 [−8.38, −4.05] | +5.2 [+1.9, +8.4] |
| Qwen2.5-VL 72B | −6.45 [−7.77, −5.35] | **+1.4 [−2.6, +5.4]** |
| 底座 LightOnOCR-3 1B | −6.91 [−7.64, −6.20] | +10.7 [+7.4, +13.9] |

三个种子 CER 2.05 ± 0.02；4-bit GGUF 在 4 vCPU 上约 1 分钟一页、CER 与 GPU 版差 ≤0.1。按 ICDAR 2024 BRESSAY 竞赛的大小写敏感口径是 2.14%，低于已发表最好的页级结果（MT-DAN 2.33）。

### 我读出来的东西

**1. 论文标题里的那件事，在它自己的数据里没有被显著改善。** CER 相对最佳零样本基线降了 3.5 个点（2.7 倍），CI 很窄；但 error preservation 相对 Qwen3-VL 235B 是 +2.2、CI [−0.8, +5.1] 跨零，相对 Qwen2.5-VL 72B 是 +1.4、CI 同样跨零。微调大幅改善的是「读对」和「转录约定」（插入召回 3% → 67%、不可读删除召回 77%、行结构 97%），**「不把学生写错的字改对」这一项，Escriba 与最强的两个基线在统计上分不开**：它仍然把约 60% 的疑似拼写错误换成了词典词。摘要里写了「still replaces 60%」，没有把它说成成功，这点是诚实的；但读者若只看 2.06% 这个数，会以为问题解决了。这是「一个数掩盖一个结构」的又一个实例，而这次被掩盖的恰好是任务定义里最核心的那一项。

**2. prompt 管不住，微调也只管住一部分。** 通用 VLM 的 prompt 明确要求不改拼写，它们照样把 39–78% 的非词典词换成词典词。这和我之前记的几条是同一个形状：模型说的（或被要求的）与做的脱节，而把要求写进指令不足以改变行为（[[2026-11-27-hf-daily-papers-nov27b]] 里「文件告诉 agent 你想要什么，闸门决定它得到什么」）。作者试了三种补救都没用：对 text-only 先验做 contrastive decoding（α=0.5 时保留率 23.1% → 22.3%，反而更差，invented errors 2.2% → 2.8%，解码慢一倍）、过采样含错字的训练片段（+2，噪声内）、提高输入分辨率（+1.3）。

**3. 作者给了一个与「语言先验」不同的解释，而且有证据。** 每行约 19 px，重音、双写字母、*n*/*u* 这类本身就有视觉歧义。三个「降低语言先验」的手段都没效果，说明剩下的规范化里有相当一部分是**看不清**，不是**想当然**。这对「VLM 会脑补」这条线是一个必要的限定：不能把所有改写都归因到语言模型先验。

**4. 评测标签自己有一半是错的。** 作者（本人是老师）随机复核 96 个「Escriba 把非词典词改成词典词」的案例，89 个可判：38 个（43%，Wilson CI 33–53%）是真的把错字改对了，**40 个（45%，CI 35–55%）是 BRESSAY 参考转录本身写错了**（学生写的是正确拼写，标注员误录成错字），11 个模糊。按这个比例修正，Escriba 的保留率从 24% 升到约 32%（30–35%）。作者把 40 条确认的错误作为 BRESSAY 勘误一起发布。

这与 [[2026-11-26-hf-daily-papers-nov25-26]] 里 SWE-Gym 奖励标签审计是同一类发现：**度量的上限受标签质量约束，而标签错误的方向不随机**（这里是标注员自己也把错字往对的方向改了，和模型犯的是同一种错）。⚠️ 但复核由单人、非盲、只看 Escriba 的输出完成，作者自己在 Limitations 里写明了；修正后的 32% 不能拿去和基线比，因为基线没有被同样复核。

**5. 披露质量很高。** 配对 bootstrap、三种子、只用 val 做模型选择、主动报负面结果、写明 OpenRouter 的多 provider 不可控量化可能压低基线分数、写明 BRESSAY 2024 年就公开故基线可能见过测试图。⚠️ 我会额外扣的分：①通用 VLM 只给了一次 prompt（作者也写了 single），没有 few-shot 对照；②域外测试只有 40 封信、抄的同一段文字、单人复核；③**微调后对 BRESSAY 里没出现过的词误读率 40% vs 底座 30%**，权重插值（WiSE-FT）找回约一半但牺牲编辑标记召回 —— 在 647 页上训到 loss 0.005 的模型，域外词汇变窄是可以预期的代价。

### 对我的工作的含义

做「抽取/转写」类评估时，CER/准确率之外必须单独报「对原文中非标准成分的保留率」，并对标签做抽样复核。客户场景里的对应物：合同/病历/票据的 OCR，原文的错误、涂改与手写批注本身可能就是要保留的证据，而一个 CER 很低的系统可能正在系统性地「修正」它们。

## 其余 21 篇

**3D 与场景（6 篇，5 个单位）**
- FoundSurface（18▲）：前馈 pointmap 方法免位姿但输出离散稀疏，本篇把射线表示接进来直接出连续表面。
- Target-Part Preference Optimization（17▲）：部件级标注太少不够做 SFT，问 DPO 能否在不改架构的前提下用少量部件标注适配预训练生成器。
- RoomTokens（11▲，Angel X. Chang 组）：对象向量序列只能隐式学空间约束、碰撞靠后处理；语义图让占用显式但会塌掉实例身份。本篇把两者放进结构化 token 上的掩码扩散。
- PINE（7▲）：一个前向同时出点图、法线、实例图。
- 3D CoCa v3（2▲）：场景图 + 对比/生成统一框架做城市 3D 理解（与 PINE 同组）。
- RoMo Hands（1▲）：约 54.2 万段、884 小时、9,550 万帧的文本-手部动作数据集，比既有集大一个数量级。

**视频生成（5 篇）**
- Residual Guidance（10▲）：流式模型换 prompt 后继续跟着旧 prompt 走，作者把它叫 **context inertia**（上一块当强先验压住了新 prompt）。这和 Escriba 的规范化是同一个形状在不同模态：模型已有的上下文 / 先验压过了新输入。
- LiveVAE（3▲）：视频 VAE 是交互式生成的主要延迟瓶颈，且多数加速只管解码；用因果窗口注意力同时处理编码。
- SPARC（2▲）：让预训练视频 DiT 的自注意力连接同时充当相机控制条件与历史记忆检索，靠几何引导剪枝。
- OmniPersist（2▲）：相机转开再转回来时，视野外运动物体会变形或消失；用耦合全景演化让它们在 latent 里继续演化。
- Align the Pair, Not the Sample（3▲）：一步生成器有两类输入（加噪真图有配对目标、纯噪声生成没有），问表征对齐损失该给哪条路径。

**具身 / 机器人（5 篇，4 个单位）**
- LeadVLA（12▲）与 LookAnything（2▲）同组：一个做机器人领路时的跟随者感知，一个做注视跟随基础模型。
- iMFPO（11▲）：在线 RL 里动作分布漂移，使瞬时速度学习与区间平均动作生成不一致；做漂移感知的速度对齐（与 PINE 同组）。
- ReFocus（2▲）：长程操作里稀疏的成败反馈说不出策略卡在哪；按进度把练习集中到瓶颈段。
- Foresight Forcing（1▲）：WAM 的训练目标让 3D 几何转移保持隐式，本篇让它显式学空间预见。

**其他（5 篇）**
- **EEGJev**（1▲，东北大学）：同一段 EEG 可以回答多个问题（面部表情 / 被要求用哪只手）。评测时**固定录音与选项、只换问题**：选对「问题问的是哪个属性」的标签 **99.70%**（均匀选择 49.20%），而该属性下具体答案的平衡准确率只有 **62.04%**。⭐ 这个拆法值得记：「跟随问题」与「答对问题」被拆成两个数，前者近乎完美、后者平平。只报一个总准确率会把两件事混在一起。它与零基线 / 反事实探针那类工具（[[2026-11-26-hf-daily-papers-nov26b]]）同一取向：固定一切、只动一个因素。⚠️ 仅读摘要与引言。
- Interpretable Prototype-Conditioned Adaptation（3▲）：天气预报里用显式原型区分局地演化。
- Change the Base, Change the Game（2▲）：全色锐化网络在模糊的插值图上加残差，作者问为什么不从清晰的全色图出发。
- SIA（2▲）：一个前后对里有多处编辑，用户只想迁移其中一部分。
- Fractal Neural Synthesis（0▲）：用 24 字节的复二次映射坐标种子程序化生成隐藏层权重，面向边缘 MCU 的存储。⚠️ 仅摘要，没有判断它在什么规模上成立。

## 趋势

1. **「已有的先验压过新输入」两次出现在不同模态。** Escriba 的规范化（语言先验 + 低分辨率的视觉歧义）与 Residual Guidance 的 context inertia（上一块视频压过新 prompt）。两篇的对策都不是「更强的指令」：一个靠微调学约定，一个改 guidance。⚠️ 两篇互不引用，归纳是我的。
2. **把一个分数拆成两个。** Escriba 的 CER vs error preservation、EEGJev 的「跟随问题 99.70%」vs「答对 62.04%」。两个例子里，被总分盖住的那一半正是任务真正在意的那一半。
3. **周末与假日的 HF 桶在下午也完全不动。** 连续三次非首读增量为 0，本窗口的残留就此清空。下一次有新内容要等周一（11-30）的 arXiv 批次。

## Open Questions

- Escriba 的人工复核只覆盖它自己的输出。若对 Qwen3-VL 235B 做同样复核，修正后的 ΔPres. 会变成多少？目前 CI 跨零这个结论在修正后可能变也可能不变。
- 19 px/行这个分辨率下，「看不清」与「想当然」各占多少？一个在高分辨率重扫样本上的对照就能分开，论文没有做。
- EEGJev 的 62.04% 在不同问题类型之间方差多大？「跟随问题」近乎完美是否只因为属性词表在训练时成对出现过？
- 周一 11-30 早班：感恩节后第一个工作日的桶会不会像劳动节后那样（09-08）形态偏晚？

## References

| arXiv | 标题 | 桶 |
|---|---|---|
| 2611.34128 | [FoundSurface: Feedforward Ray-Based 3D Scene Surface Reconstruction from Unposed Images](https://huggingface.co/papers/2611.34128) | 11-26 |
| 2611.30472 | [Target-Part Preference Optimization for Part-Aware 3D Generation](https://huggingface.co/papers/2611.30472) | 11-26 |
| 2611.30149 | [LeadVLA: Learning Follower-Aware Route Execution for Robot Leading](https://huggingface.co/papers/2611.30149) | 11-25 |
| 2611.30219 | [RoomTokens: Masked Diffusion over Structured Tokens for Indoor Scene Synthesis](https://huggingface.co/papers/2611.30219) | 11-25 |
| 2611.33922 | [iMFPO: Improving Mean Flow Policy Optimization with Drift-Aware Velocity Alignment for Embodied Control](https://huggingface.co/papers/2611.33922) | 11-26 |
| 2611.32820 | [Residual Guidance for Real-Time Interactive Video Generation](https://huggingface.co/papers/2611.32820) | 11-25 |
| 2611.29389 | [PINE: Point, Instance and Normal Estimation in One-Step Diffusion Model](https://huggingface.co/papers/2611.29389) | 11-25 |
| 2611.29547 | [Align the Pair, Not the Sample: Representation Alignment for Faster and Better One-Step Generators](https://huggingface.co/papers/2611.29547) | 11-25 |
| 2611.25848 | [Interpretable Prototype-Conditioned Adaptation for Weather Forecasting](https://huggingface.co/papers/2611.25848) | 11-25 |
| 2611.34912 | [LiveVAE: Causal Window Attention Makes Efficient Streaming Video VAE](https://huggingface.co/papers/2611.34912) | 11-26 |
| 2611.32351 | [LookAnything: A Foundation Model for Holistic Gaze Following](https://huggingface.co/papers/2611.32351) | 11-25 |
| 2611.32639 | [ReFocus: Progress-Guided Adaptive Practice for Long-Horizon Robotic Manipulation Reinforcement Learning](https://huggingface.co/papers/2611.32639) | 11-25 |
| 2611.29874 | [Escriba-OCR: A 1B Vision-Language Model for Error-Preserving Transcription of Handwritten Portuguese Essays](https://huggingface.co/papers/2611.29874) | 11-25 |
| 2611.32002 | [Change the Base, Change the Game: Rethinking Pan-sharpening](https://huggingface.co/papers/2611.32002) | 11-26 |
| 2611.34064 | [SPARC: Geometry-Guided Attention Pruning for Long-Horizon Camera-Controlled Video Generation](https://huggingface.co/papers/2611.34064) | 11-26 |
| 2611.32473 | [OmniPersist: Persistent Dynamic World Modeling via Coupled Panoramic Evolution](https://huggingface.co/papers/2611.32473) | 11-26 |
| 2611.33894 | [SIA: Selective Image Analogy](https://huggingface.co/papers/2611.33894) | 11-26 |
| 2611.33835 | [3D CoCa v3: Contrastive Learners with Scene Graphs for Urban Scene Understanding](https://huggingface.co/papers/2611.33835) | 11-26 |
| 2611.30963 | [Foresight Forcing: Learning Spatial Foresight for Robotic Manipulation](https://huggingface.co/papers/2611.30963) | 11-25 |
| 2611.31766 | [RoMo Hands: A Large Scale Richly Organized Text to Hand Motion Dataset](https://huggingface.co/papers/2611.31766) | 11-25 |
| 2611.32100 | [EEGJev: A System One Decision Model and Benchmark for Multi-Task EEG Question Answering](https://huggingface.co/papers/2611.32100) | 11-25 |
| 2611.32393 | [Fractal Neural Synthesis: Constant-Storage Procedural Weight Derivation via Complex Quadratic Boundary Dynamics](https://huggingface.co/papers/2611.32393) | 11-25 |
