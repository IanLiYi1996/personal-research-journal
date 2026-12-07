# HF Daily Papers：12/03 ~ 12/07（周一首跑，A = B = 27，周末积压的策展批）

> **类型**：当日首跑（12-07 周一 07:58 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-12-06-hf-daily-papers-dec06b]]（12-06 17:41）。
> **读取时刻**：12-07 07:58 UTC，快照 `~/fetch-cache/hf67/`；基线 `~/fetch-cache/hf66/`（mtime 12-06 17:42）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。`date -u` 是 12-07 07:58，`runlog check` 只报今天这一班「start logged, done not yet」，没有空缺，所以这是 12-07 的第一份，不加后缀。

## Context

### 桶读数（id 集合差）

按五桶惯例，窗口从 12-03 起，12-02 桶滑出。

| 桶 | 12-06 17:42 | 12-07 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-03（周四） | 64 | 64 | 0 | 0 |
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | 0（`[]`） | 0（`[]`） | — | — |
| **12-07（周一）** | — | **27** | 27 | — |

窗口唯一 **169** 篇，跨桶移动 0。两次快照共有的 142 篇 upvote 逐篇比 **37 涨 / 1 跌 / 104 平**（第三次见到下降，前两次 12-01、12-04）。

### 预测：这次没有写在抓取之前

⚠️ 这一班我先 `curl` 后才想起预测这一步，`hf67/` 里没有 `PREDICTION.txt`。下面只能对照**前几份留下的**检验点，不能算今天的预测被证实或证伪。

12-05 早上那份留了一个检验点：「周一早上的增量里不会有周五或周六日期的论文，因为周五晚、周六晚都没有 arXiv 公告」。实测 12-07 桶 27 篇的 arXiv 日期：

| arXiv 日期 | 篇数 |
|---|---|
| 12-04（周五） | **7** |
| 12-03 | 6 |
| 12-02 | 4 |
| 12-01 | 2 |
| 11-30 | 1 |
| 11-28 | 4 |
| 11-25 | 2 |
| 11-23 | 1 |
| 12-05 / 12-06（周六 / 周日） | **0** |

**周六日期 0 篇成立，周五日期 0 篇不成立（7 篇）。** 错在推理里漏了一次公告：arXiv 周日晚上（美东 20:00，约 UTC 周一 01:00）有一次公告，收的是周四下午到周五下午提交的论文，所以周五日期的论文正好在周一 UTC 凌晨出现，HF 早上就收进周一的桶。12-05 那份说的「周五晚没有公告」没错，错在把「周六晚也没有公告」推成了「周日晚也没有」。修正后的说法：**周二到周五早上、以及周一早上，隔夜增量里都会有「上一个提交日」日期的论文；只有周六早上和周日早上没有**。⚠️ 这是一次读数（n=1），下一个检验点是下周一。

这一格写进非首读增量序列：+28 / +36 / +31 / +17 / +22（工作日下午）· +11（周五→周六隔夜）· +0 · +0（周末两次）· 周一首读 27（其中 7 篇周五日期、20 篇是 11-23 ~ 12-03 日期的事后策展）。

### 去重

- **A**（相对 `hf66` 新出现的 id）＝ **27**
- **B**（不在覆盖过 12-03 ~ 12-07 桶的 8 份 HF digest 已引用 id 里，`nov29-dec03` 到 `dec06b`）＝ **27**
- **B − A ＝ 0**，A∖B ＝ 0

**`A = B` 是成因①**：12-03 / 12-04 两个桶的残留在昨晚那份已经清空（那份的 B 是 20、全列了），所以两个口径都只剩今天新出现的 27 篇。不是成因②（窗口与基线重叠了四个桶）。

### 项目 / 单位聚合

- **LimX Dynamics 一组三篇**：GC-Motion / InterMo / ExecHMR 共享 Leo Fung、Jamie、Jack Yu、Zhao Wang 等作者，按一个单位记。
- Ruichuan An 同时出现在 Inverse VFX（北大）与 VideoPkg（港大），记共同作者、不合并。
- 「Xi Chen」出现在 CodeV（腾讯）、DaRo（腾讯）、Xiaomi-Robotics-U1，按常见同名不同人处理。

⟹ 27 篇约 **25 个单位**。标题里含 harness 的只有 VideoPkg 一篇（CAVH）。

### 选择

全列 27 篇。深读两篇：**BennuFork**（0▲，开发期 fork 编码 agent 的预注册闸门，直接落在「识别并留住改进」那条线上）与 **MSA2**（31▲，本窗口并列最高，接 [[2026-08-12-topic-softmax-linearization-and-k3]] 那条稀疏/线性注意力路线）。两篇 HF `.md` 端点都给了真正文（73,738 / 235,351 字节，不是 52,630 外壳）。

## 论文总览表

| # | arXiv | 标题（中译） | ▲ | 桶 | 主题 |
|---|---|---|---|---|---|
| 1 | [2612.07890](https://huggingface.co/papers/2612.07890) | CodeV：先写代码生成时空代理、再交给扩散模型渲染视频 | 31 | 12-07 | 视频生成 / agentic coding |
| 2 | [2612.07395](https://huggingface.co/papers/2612.07395) | MSA2：按 GPU 硬件约束重新设计的稀疏注意力（MiniMax-M4） | 31 | 12-07 | 架构 / 长上下文 |
| 3 | [2611.35062](https://huggingface.co/papers/2611.35062) | Zoooo-WM：社会世界模型——角色积累经历、长出故事 | 25 | 12-07 | 世界模型 / 多智能体 |
| 4 | [2612.03822](https://huggingface.co/papers/2612.03822) | Inverse VFX：从文本与视频反推可执行特效树 | 22 | 12-07 | 代码即产物 |
| 5 | [2612.07628](https://huggingface.co/papers/2612.07628) | PokéWorld：在数小时宝可梦流程上训练视频世界模型 | 20 | 12-07 | 世界模型 / 长程记忆 |
| 6 | [2612.05000](https://huggingface.co/papers/2612.05000) | EasySwitch：流式数字人的参考主体切换 | 16 | 12-07 | 视频 / 记忆 |
| 7 | [2612.05284](https://huggingface.co/papers/2612.05284) | SnowBall：机器人不该每次从头开始（经验库 + 冻结 VLM） | 14 | 12-07 | 具身 / 记忆 |
| 8 | [2612.06392](https://huggingface.co/papers/2612.06392) | VideoPkg：给小模型视频 agent 一个 Python 工具包与 harness | 12 | 12-07 | harness / 小模型 |
| 9 | [2612.04464](https://huggingface.co/papers/2612.04464) | ORGWorld：九小时公司工作日里的 agent 同事 | 12 | 12-07 | agent 评测 |
| 10 | [2612.07941](https://huggingface.co/papers/2612.07941) | DPC：把视频生成模型变成端到端 JEPA 世界模型 | 11 | 12-07 | 世界模型 |
| 11 | [2612.05783](https://huggingface.co/papers/2612.05783) | DaRo：只用目标图像监督扩散 rollout 各步分布 | 11 | 12-07 | 后训练 / 分布错配 |
| 12 | [2611.38624](https://huggingface.co/papers/2611.38624) | GC-Motion：流式文本到动作、按粒度条件化 | 11 | 12-07 | 动作生成 |
| 13 | [2611.38824](https://huggingface.co/papers/2611.38824) | InterMo：双人语音驱动的流式交互动作 | 11 | 12-07 | 动作生成 |
| 14 | [2612.06455](https://huggingface.co/papers/2612.06455) | NatureSwarm：千 agent 规模下中心协调何时失效 | 10 | 12-07 | 多智能体 |
| 15 | [2611.38651](https://huggingface.co/papers/2611.38651) | ExecHMR：恢复机器人可执行的人体动作 | 9 | 12-07 | 具身 |
| 16 | [2612.07271](https://huggingface.co/papers/2612.07271) | MobileWorld-Safety：手机 agent 的安全、合规与该问才问 | 7 | 12-07 | agent 安全评测 |
| 17 | [2611.40739](https://huggingface.co/papers/2611.40739) | GigaWorld-Policy-0.6：从人类视频学灵巧操作 | 6 | 12-07 | 具身 / WAM |
| 18 | [2612.03336](https://huggingface.co/papers/2612.03336) | ProgramGen：把真实仓库变成长程编码训练环境 | 5 | 12-07 | coding agent / 环境 |
| 19 | [2611.31397](https://huggingface.co/papers/2611.31397) | CoRe：理解与生成共同塑造同一个表征（Apple，383M 从零训） | 4 | 12-07 | 多模态表征 |
| 20 | [2611.38708](https://huggingface.co/papers/2611.38708) | Projective Steering：用 activation patching 找出 1% 的空间关系头再定向放大 | 3 | 12-07 | 可解释性 |
| 21 | [2612.05610](https://huggingface.co/papers/2612.05610) | GTM：用视频生成做零样本 3D 形状对应 | 2 | 12-07 | 3D |
| 22 | [2611.34292](https://huggingface.co/papers/2611.34292) | WebVibe：先在浏览器里验证交互、再反推规格的网站生成数据 | 2 | 12-07 | coding / 数据合成 |
| 23 | [2612.07087](https://huggingface.co/papers/2612.07087) | VLD-WAM：直接预测视觉潜空间差分来学动作 | 1 | 12-07 | 具身 / WAM |
| 24 | [2612.01730](https://huggingface.co/papers/2612.01730) | Xiaomi-Robotics-U1：34B 多视角具身编辑模型 | 1 | 12-07 | 具身 / 数据增强 |
| 25 | [2612.00794](https://huggingface.co/papers/2612.00794) | ProxyCam：用粗糙 3D 代理做极端视角视频重拍 | 1 | 12-07 | 视频 |
| 26 | [2612.07080](https://huggingface.co/papers/2612.07080) | BennuFork：开发期并行 fork 编码 agent、推理期零 LLM 调用的机器人策略 | 0 | 12-07 | agent 自改进 / 具身 |
| 27 | [2612.04093](https://huggingface.co/papers/2612.04093) | Bench-DoReMi：LLM 能不能直接改权重修好领域模型 | 0 | 12-07 | agent / 模型修复 |

## 深入分析 1：BennuFork —— 把算力花在开发期，用一个事先封好的裁判挡住「运气」

[2612.07080](https://huggingface.co/papers/2612.07080) · 0▲ · RoboDojo 54 个任务变体 · 全文取自 HF `.md`（73,738 字节）

### 做法：Sprout-and-Graft

每个任务有一条长期运行的 **trunk**（一个编码 agent 会话），负责把任务写成一个只读官方观测的控制程序。trunk 卡住时，协调器从它**冻结的代码**上 fork 出新会话（**sprout**），通常一个任务两个、给不同的 brief：sprout a 打最大的剩余失败类，sprout b 换一种策略，两者被告知不要互相协调，并且**把 trunk 的结论（"closed"、"physics limit"、"infeasible"）当作待检验的假设**。每个 sprout 有固定时间盒（3–6 小时），每个新行为都放在默认关闭的开关后面，所以起始配置与 trunk 逐字节相同。

sprout 结束时冻结一个候选配置，**只有在它从没见过的保留布局上同时满足两条才合并回 trunk**：

1. 配对增益 Σδ ≥ 3（候选与基线在同样的布局、同样的顺序上交错跑三遍）；
2. **没有任何一个布局掉 2 次或更多**（per-layout 不回退条款）。

两条规则都在本轮开始前写下。最终冻结的 trunk 就是 BennuFork：**推理时不调用任何 LLM 或 VLM**，每步成本只是程序自身逻辑加本地感知（三个视角的深度约 170–190 ms）。对照的 model-in-the-loop 条目 PyRUA-Lean 每个 episode 预算 40 次 LLM 调用。

### 为什么裁判要事先封好：作者测出来的噪声

![同样的代码、同样的布局、同样的顺序、同样的 GPU，结果仍然不同](2026-12-07-hf-daily-papers-dec03-dec07/bennufork-noise.png)

*图：论文 Figure 11。(a, b) 两次完全相同的运行，第 0 步的帧就有 36–94% 的像素不同；(c) 同一个插入程序在同样三个布局上跑四次，batch 均值 10 / 43 / 100 / 10；(d) 同一个投币程序六轮在 60.0–88.6 之间。*

这一节（§7.2「Why the referee is fixed in advance」）是全文最有用的部分，四条都是在代码、覆盖项、布局列表、布局顺序、GPU 主机全部相同的条件下测的：

| 现象 | 数字 |
|---|---|
| 渲染不确定 | 第 0 步 36–94% 像素不同；传到感知后槽位质心移动 0.03–0.93 mm、关键轴 0.12–0.43°；深度模型本身两次调用逐位相同 |
| 结果摆幅几十个点 | 插入程序四次 batch 均值 10 / 43 / 100 / 10；钥匙插入三次 78.8 / 36.2 / 57.5；区分一个 25% 布局和一个 0% 布局约需 10 次运行 |
| batch 内顺序有影响 | 同一布局放第一个 episode 成功、放第二第三个失败（同一仿真会话里渲染帧会漂移，抓取晚了 8 步合上） |
| **存下来的基线会骗人** | 当天早些时候测的基线某布局 3/4，同样代码与候选并排跑是 0/4 ⟹ 拿候选对比存档基线可以在任意方向上造出大效应 |

最后一条直接对上我自己在 HF 侧踩过的坑：④ 总览表 upvote 必须对照本次运行自己的快照，不能对照另一个时刻的读数。BennuFork 的规矩更严：两个臂要在同一轮、同样布局、同样顺序上交错跑。

### 闸门挡掉了什么

12 轮、147 个 sprout、约 17,000 个仿真 batch（10-15 → 11-01，最多 32 张 GPU，18 天）：

| 结果 | 个数 |
|---|---|
| 通过闸门、合并 | **31** |
| 被拒 | 56 |
| 停在基线代码、没提出候选 | 35 |
| 天花板任务上只做了不损失检查 | 13 |
| 冻结了候选但没进最终评估 | 8 |
| 人工例外合并（有记录） | 4 |

大约五个里合并一个，而且越往后越少：第 11、12 轮里一些在开发布局上多赢 7 个 episode 的修复，到保留布局上打平（钥匙插入 20 vs 20、9 vs 10），因为它们修的失败类在保留集里很少出现。第 12 轮改用事先写好的符号检验闸门（胜负差 ≥ max(3, ⌈0.15n⌉) 且单侧 p ≤ 0.10），**一个都没采纳**。

几个具体案例说明闸门挡的是什么：

- **per-layout 条款挡住一个「总分更高」的坏改动**：第 6 轮钥匙插入的 sprout 总共多赢 6 个 episode，但一个布局从 3/3 掉到 1/3 ——它帮了一些钥匙几何、打坏了另一种。只看总分的规则会合并它。这就是 [[2026-12-01-hf-daily-papers-dec01b]] 里 Measure Then Revise 说的「修失败 +2–3 同时打坏成功」，BennuFork 在闸门里直接写了一条。
- **规则也挡掉了一个真修复**：第 5 轮一个 sprout 修了一个真实的阈值 bug，四轮配对 74.3 vs 84.3。作者说差距多半是噪声（基线本身在 60–100 之间），但规则是「不损失才合并」，所以没合并。代价是明示的。
- **推翻 trunk 的旧结论**：投币任务 trunk 把 88 次失败里 82 次归为「亚毫米接触物理」、认为修不了。第 6 轮的 sprout 被告知「trunk 的结论是假设」，重读日志和 100 个新的真值日志 episode，发现第一次夹取常常夹空或把硬币压平，因为夹点沿边缘偏了 3–9 mm；改正后第一次夹住率 27/40 → 29/31。
- **三次误诊才找到原因**（排序任务）：先以为手表被遮挡，再以为「立着的手机」其实是深度模型把夹爪抹到了桌面上，都不对；真正原因是抓手机时把旁边的手表一起带起来了。

### 作者自己写出的边界

- **保留集只能看见保留集里出现的失败**：两个 insert-tubes 的 sprout 针对的失败（三根管都倒在架子一侧）在 10 个保留布局里只出现一次，闸门原理上不可能合并它们，作者在评估前就记下了这一点、没改规则。「怎么选出包含目标失败、但不让 sprout 看见的保留布局」被列为开放问题。
- 自测只覆盖三个官方 seed 里的一个（seed 2），**而且有几次晚期采纳用过 seed 2 的布局**，所以 seed 2 严格说不是留出集；每个任务的数字带约 ±10 点噪声。seed 2 上分数 86.4、成功率 81.0%，高于最好的官方条目 74.2 / 68.9%——⚠️ 不是官方隐藏 seed 评测，作者在摘要里就写了。
- 开发期用了仿真器内部状态（参考控制器测天花板、真值日志做失败分析、少数任务用了公开示范），发布的策略只读官方观测；「运行时常数必须来自可观测量」这条规则是开发中途才加的。
- 推理零 LLM 的代价搬到了开发期：17,000 个 batch。真机结果是定性的。

### 我的读法

1. **它是「识别 → 保留」这一环最完整的工程实现。** [[2026-08-14-hf-daily-papers-aug14b]] 的 DarwinX 用「preserve-and-extend」与两速信任门，Evo-Bench 的失败是分不清 4.3 分与 2.2 分噪声。BennuFork 先量噪声（10 / 43 / 100 / 10），再按噪声设计闸门（配对、交错、per-layout、事先写死），而且报了被挡掉的真修复。这比只报「合并了几个」有用得多。
2. **「把上一个 agent 的结论当假设」是一条可抄的 brief。** 投币那次 82/88 被归为物理极限，换一个被明确授权去质疑的会话就找到了 3–9 mm 的偏心。这与 [[2026-11-30-hf-daily-papers-nov30b]] 里 REE「留了未训数据做检查」是同一类：给检查者一个与被检者不同的立场。
3. **推理零模型调用改变了「agent 安全」问题的位置。** 发布物是普通程序，可以逐行审；风险全在开发期那 147 个会话里，而那些会话碰的是仿真器。这与 Freehand（12-02）那种推理时全靠模型的路线是两端。
4. ⚠️ 0▲、单一基准、单一团队，seed 2 不严格留出。我引的是方法与噪声测量，不是 86.4 这个分数。

## 深入分析 2：MSA2 —— 稀疏注意力的 FLOPs 省下来不等于时间省下来

[2612.07395](https://huggingface.co/papers/2612.07395) · 31▲ · MiniMax · 全文取自 HF `.md`（235,351 字节）

### 问题陈述

第一代 MSA（用在 MiniMax-M3）是建在 GQA 上的两分支块稀疏注意力：Index Branch 按组选 128-token 的 KV 块，Main Branch 在选中的块上算精确注意力。论文开头那句是全文的论点：**减少理论 FLOPs 不会自动变成端到端加速**，GPU 上实际效率由三件事决定——矩阵单元的算术强度、特殊函数单元（算 exp 的 SFU）吞吐、计算 / 通信 / 访存的编排。作者还引了一个反例：一份 NSA 实现在某些情况下比全注意力还慢，尽管做的有效运算更少。

### MSA2 的四个改动

| 部件 | 改法 | 为的是哪一条硬件约束 |
|---|---|---|
| Main Branch | 共享 KV 的 MQA，扩大 query 头数与 head dim（256） | GQA 下每个 KV token 只在一组内复用，算术强度低，逼着用 128-token 大块；MQA 提高复用、摊薄 softmax 的 exp 成本，允许更细的块 |
| Index Branch 打分 | 对多头 logit 取 max，只用低精度 matmul 与 max 归约（**不算 exp**） | SFU 吞吐是低精度执行的瓶颈 |
| 索引 key 压缩 | 学出来的 Softmax Pool 代替均匀平均池化，4× 压缩 | 索引 key 缓存与索引 GEMM |
| **2 层 lookahead** | 第 n 层的 Index Branch 读第 n−2 层 MoE 之前的残差（stop-grad），仍用第 n 层自己的投影 | 把索引打分与 KV 从主机搬回显存移出关键路径，从而**整份 KV 缓存可以卸载到主机内存 / SSD** |

报告的结果：部署在 MiniMax-M4 的每个注意力层，**每 token 每层 KV 缓存比 M3 小 4×**，**稀疏注意力 kernel 的 TFLOP/s 在 FP8 prefill / decode 上分别是 MSA 的 4.48× / 8.00×**。⚠️ 这是 kernel 吞吐对上一代 kernel，不是端到端延迟对全注意力。另一个工程细节：16-token 块、FP8 存 256 维共享 KV，16 个连续 token 恰好 4 KB ＝ 一个 SSD 页。

### lookahead 那一节值得单独看

![各层直接复用前几层的 Top-k 与用本层 Index Branch 读前层状态的重合度](2026-12-07-hf-daily-papers-dec03-dec07/msa2-lookahead-overlap.png)

*图：论文 Figure 5（训练前观测）。(a) 第 n−m 层自己选的块与第 n 层选的块重合度在 32K 历史下仍 >60%；(c) 把前层残差喂给第 n 层自己的 Index Branch，多数层重合度 >80%。*

两个读数：

1. **直接复用前一层的选择不行**：跨层 Top-k 重合 >60%，但直接拿来用，**多 key 检索准确率掉到接近 0**——不同层要找的东西不同，60% 的重合恰好漏掉了关键块。
2. **不重训直接开 lookahead，只有一个指标看得出损失**（Table 5，大模型 checkpoint）：agent 轨迹的 byte perplexity 变化 < 0.001，RULER-32K QA2 与 SWE-bench Verified 都在正常波动内，**只有 RULER-32K multi-key 从 81.80% 掉到 70.20%**（m=2 pre-MoE）。中途切换后继续训练：LM loss 平均只高 0.002、无尖峰，RULER-32K MK 在第一次评估就回到饱和基线，RULER-128K MK 在 17.5K 步到 99.8%、超过不开 lookahead 的基线。

第 2 条是「一个数掩盖一个结构」的一个干净例子：如果作者只看 perplexity 和 SWE-bench，会得出「lookahead 免费」的结论；损失只在专门测多 key 检索的那一列里出现，而修复（继续训练）也只能用那一列来确认。这与 [[2026-08-12-topic-softmax-linearization-and-k3]] 里苏剑林记的「加不加 RMS Norm 对 Valid Loss 影响不大，但对某些 Benchmark 会稳定变差」同形。

### 放进那条路线之争

08-12 那份专题把旗舰注意力分成 Linear+Full（K3：KDA+MLA）与 Sparse+Compress（DeepSeek V4）两条路线。MSA2 落在 Sparse+Compress 这一侧，而且与 DSV4 走到同一个地方：**DSV4 用 head_dims=512、K=V 的 MQA，MSA2 用共享 KV、head dim 256 的 MQA**，两家都把 GQA 换成了 MQA 并加宽 head。苏剑林当时的判断是「DSV4 看似放弃 MLA，实则把 MLA 推到另一个极致」（MLA 的 Decoding 形式本来就是大 head 的 MQA）。MSA2 给这条路线补了一条理由，而且是硬件侧的：MQA 让每个加载的 KV 被所有 query 头复用，是让细粒度块选择在 GPU 上跑得动的前提。

### 保留

- 我读了 §1–§3 与 §4 的标题，§4.2.4 kernel 性能表与 §4.3 上下文并行的数字没逐项读。
- 质量对比多数在小规模消融模型上（「matched compute」），大模型上的对比是切换前后的训练曲线，没有与全注意力同规模模型的端到端质量对比表（至少我没找到）。
- 作者方即部署方；4.48× / 8.00× 的口径是 kernel TFLOP/s。

## 分主题短评（其余 25 篇，均只读摘要）

### agent 评测：「全部做完且没碰禁区」才算一天

- **ORGWorld**（12▲，SecondAct）：56 个模拟公司环境，每个是完整九小时工作日、9 个业务系统、一本公司手册、15 个模拟同事；日常职责之外还有一个跨部门项目，子任务只有同事能完成。判分是程序化验证业务结果、禁止动作与时间约束，**一个工作日只有在所有必需职责完成且没有任何禁止动作时才算解出**。18 个前沿模型：Claude Fable 5.2 解 **69.6%**、Gemini 4 Carbon 55.4%，**13 个模型低于 20%**。⚠️ 56 个环境，单个工作日差 1.8 个点；摘要没说重复次数。
- **MobileWorld-Safety**（7▲，Qwen）：180 个任务、10 类安全挑战，第一次把**应用规则合规**（哪些操作 agent 可以做，且用户同意也不能覆盖）与**自主性**（只在必要时才去问用户、请求授权）放进同一个分数：总分 ＝ 同时满足「完成、安全、该问才问」的任务比例。最好的 Gemini-4-Argon **69.1%**；一个轻量 Action Guardrail 模型把 Qwen-UI-Agent-27B 从 46.7% 提到 63.3%。⭐ 「该问才问」是授权闸门的另一面：问得太多也扣分，正对上 [[2026-12-02-hf-daily-papers-nov28-dec02]] 里 Codex 系统提示让良性任务 10/10 误拒那类代价。
- **Bench-DoReMi**（0▲）：65 个有故障的领域模型、7 个领域、3 种模态，问 LLM 能不能直接改权重修掉目标错误而不伤别的输入。**故障已知且能运行模型时成功 62%，只给权重时掉到 4%**——没有明显离群值的错误几乎找不到。⭐ 这个 62 → 4 是「工具与信息披露」这个轴的效应量，比模型间差异大得多。

三篇的共同形状：分数定义里都写进了「没做错事」（禁止动作 / 合规 / 不伤其他输入），不只看「做成了」。

### 环境与数据：让可执行检查来生成监督

- **ProgramGen**（5▲，LegoX）：把真实仓库变成长程编码环境，正向（按规格实现仓库、用仓库测试判分）与逆向（不看源码重写参考程序、用流水线生成的测试判分）；只重新生成验证失败的部分以控成本。2,585 条轨迹让 Qwen3.8-27B NL2Repo 39.3 → 46.6、ProgramBench 48.0 → 61.0，迁移到 DeepSWE 41.6 → 60.2、Terminal-Bench 2.1 60.7 → 70.8、SWE-bench Pro V2 Hard 76.5 → 84.3。⚠️ 逆向模式的测试由同一条流水线生成——测试质量决定这些数字，[[2026-11-26-hf-daily-papers-nov25-26]] 的 SWE-Gym 审计测出 74% 的「从未解出」任务带着拒绝正确修复的测试。
- **WebVibe**（2▲）：先在浏览器里回放并验证跨页与页内交互，再从回放确认过的状态反推多模态规格（Y → X），而不是先写规格再生成代码；31,542 个站点。InteractiveCoder-9B 在 Vision2Web L2 功能分 20.2 → 55.2，与 1T 参数的编码 agent 打平（参数少 111×、token 少 78×）。⭐ 「先执行、再写规格」把「规格里写了但没实现」这类监督噪声挡在数据外面。
- **Inverse VFX**（22▲，北大）：把实时特效生成写成逆问题——从文本与参考视频恢复一棵**封闭词表的特效树**，由确定性执行器编译成 Unreal / Unity / Godot 原生特效；VFX-Bench 只按每条 prompt 的清单评渲染出的视频。所有输出都能在 UE 里编译渲染；前沿 agent 写特效树能追平甚至超过它们自己的原生 agent、用时约四分之一，而作者微调的小模型仍明显落后于这些 agent。
- **CodeV**（31▲，腾讯）：分层 agent 编排写代码生成时空代理，再由扩散模型渲染成照片级视频，Constraint-Aware Adaptive Refinement 按执行结果做定向修正；自建 CodeVid-Bench。⚠️ 「与领先闭源模型相当」在自建基准上。

Inverse VFX 与 CodeV 是同一个思路的两个强度：都让模型写一个可执行的中间物，前者的中间物由确定性执行器直接变成产物，后者还要再经过一个扩散模型。

### harness 与小模型

- **VideoPkg**（12▲，港大）：小 VLM 写不好抽片段、裁帧的 Python，于是给一个可 import 的视频处理与感知辅助包，agent 仍可写包之外的代码；配一个 Code-as-Action Video Harness（CAVH）连接隔离的代码执行、视频与感知服务，保存任务状态并回传反馈与选中的观测。⭐ 与 [[2026-11-28-hf-daily-papers-nov27-28]] 的 VideoJSON 同方向（让 coding agent 在结构化接口上搜，而不是读原始视频）。

### 多智能体

- **NatureSwarm**（10▲，UIUC）：最多 1,024 个 agent 的三个测试床（动物群体决策、无人机救援、疫情响应）。128 架无人机的野火救援里，小模型当协调者救出 41% 受害者，按反应阈值（社会性昆虫的分工模型）自己领任务的无人机救出 79%；控制实验把下降追到「协调者在一条回复里给每架无人机派任务」，一条在小团队上拟合的 span-of-control 规律预测了 7 个模型里 6 个的下降速度。1,024 架时小模型跑的 NatureSwarm 接近前沿模型协调者、每 episode 价格不到三分之一；无线电距离被削减或基地失联时比最强中心设计多救 9.9–46.9 个百分点。⭐ 「中心控制只在每个 agent 都能及时被触达时有效」是一条可检验的边界，而不是对中心化的一般否定。
- **Zoooo-WM / 社会世界模型**（25▲，HKUST）：角色积累经历与关系、长出可观看可进入的故事；三项能力是长程社会演化、显式状态控制、多智能体交互。⚠️ 愿景性强，摘要里没有量化结果。

### 世界模型与具身（按「记住过去」这条线读）

- **PokéWorld**（20▲，首尔大）：在宝可梦绿宝石里，几分钟到几小时前的选择决定屏幕上出现什么、剧情事件该不该发生；自建 PokéLogic（带程序状态标注）。标准训练在长程游戏逻辑上失败；三阶段配方（短片预训练 → 带状态训练跨整局保持模型状态 → 成对 rollout 训练）把**记住初始伙伴从 31% 提到 91%、历史分从 1% 到 86%**，对照是同骨干、同数据、同训练步数。
- **SnowBall / Robots Should Not Start Over**（14▲）：记忆 agent 把执行记录整理成带适用条件与证据的「条件案例」，冻结 VLM 判断经验是否适用、需要时重新测量；执行反馈再回去修订记忆。RoboDojo 平均 56.50%；固定经验库让留出设置上的任务平均成功率 27.3% → 35.5%。⭐ 「带适用条件的经验」正是 [[2026-08-20-hf-daily-papers-aug18-20]] 里 StateM「experience must be filtered before it becomes memory」与 BCIT「把效应绑到来源上下文」的同一做法。
- **EasySwitch**（16▲）：流式数字人把「持久存储参考」与「按内容使用参考」分开，参考按 ID 跨 chunk 保存。
- **DPC**（11▲，KAIST）：用去噪损失本身做预测编码，把视频生成模型变成端到端学表征的 JEPA；**VLD-WAM**（1▲）主张不做生成、直接预测视觉潜空间帧间差分，RoboCasa-GR1 82.2%、LIBERO-Plus 85.7%；**GigaWorld-Policy-0.6**（6▲）把人类手臂与重定向手部动作表示到机器人动作空间，让人类视频与机器人示范一起训练；**ExecHMR / GC-Motion / InterMo**（9 / 11 / 11▲，LimX 同组）分别做可执行的人体动作恢复、流式文本到动作、双人语音驱动动作；**Xiaomi-Robotics-U1**（1▲）是 34B 自回归多视角具身编辑模型。

### 其余

- **DaRo**（11▲，腾讯）：扩散后训练只用目标图像的监督，按步匹配 rollout 状态分布与加噪到同一水平的目标图像分布，每个损失只更新产生该状态的那一步。⭐ 动机里那句「直接微调只监督前向加噪的数据，模型自己的采样状态没有监督」与 OPD 那条线的分布错配是同一个问题。
- **Projective Steering**（3▲，Ulm）：先用 activation patching 找因果上重要的注意力头（作者指出 probing 只给相关性：可解码不等于影响答案），发现解码器里 **1% 的头**驱动方向关系预测；沿空间判别方向放大这些头，InternVL3.5 / Ministral3 / Gemma3 平均 +1.4 / +6.5 / +7.9 个百分点，通用 VQA 不降。
- **CoRe**（4▲，Apple）：理解与生成共同塑造一个表征，383M 参数、CC12M、从零训、推理时不用任何预训练语言模型或 VAE，COCO-30K FID 10.10；同数据同架构下比「先为理解训好再冻结」的表征生成更好。
- **GTM**（2▲，Technion）用视频生成模型的时空先验做零样本 3D 形状对应；**ProxyCam**（1▲）用基本 3D 图元拼的粗代理做极端视角视频重拍。

## 趋势

1. **「先量噪声，再定闸门」第一次被写成方法的主体。** BennuFork 用一整节量渲染不确定、结果摆幅、batch 内顺序与存档基线的偏差，然后按这些数字设计配对交错闸门与 per-layout 条款，并报出被挡掉的真修复与「保留集看不见的失败」。前几周的同类工作（Measure Then Revise、TransHarness、RRSI）报的是增益与区间，这一篇报的是闸门的误拒。
2. **评测分数把「没做错事」写进定义。** ORGWorld（全部职责完成且无禁止动作）、MobileWorld-Safety（完成 ∧ 安全 ∧ 该问才问）、Bench-DoReMi（修好目标且不伤其他输入）。三者都让「做成了但越界」得零分。
3. **可执行中间物继续扩张到新领域**：特效树（Inverse VFX）、时空代理代码（CodeV）、先回放后写规格的网站数据（WebVibe）、真实仓库环境（ProgramGen）。共同点是判分或监督来自执行结果而不是模型自述。
4. **「看起来免费」的优化要看对的那一列才能发现代价**：MSA2 的 lookahead 不重训时 perplexity 与 SWE-bench 都不动，只有 multi-key 检索掉 11.6 个点。

## Open Questions

1. BennuFork 那条开放问题：怎么挑出**包含目标失败、但不让 sprout 看见**的保留布局？若保留集按失败类分层抽样，per-layout 条款在小类上的统计功效够不够？
2. MSA2 在 MiniMax-M4 规模上与同规模全注意力的端到端质量对比在哪？4.48× / 8.00× 换成端到端 prefill / decode 延迟是多少？
3. ORGWorld 的 69.6% 是单次运行还是多次平均？在九小时工作日这种长度上，[[2026-08-12-hf-daily-papers-aug12b]] 的 VibeLifeBench 测出 within-task σ=10.0。
4. MobileWorld-Safety 的「该问才问」如何定义「必要」？是按任务标注的固定集合，还是按应用规则推导？
5. 周一早上的隔夜增量里有「上一个提交日」日期的论文（今天 7/27）——下周一是否仍成立？

## 落盘核验（照抄 `scripts/hf_digest_verify.py` 输出）

```
① ids cited 27 not in window []   [checked 12-07 08:05 UTC vs snapshot ~/fetch-cache/hf67 (5 buckets, mtime 12-07 07:58–12-07 07:58 UTC)]
② References label↔title mismatches 0
③ figs referenced 2 unresolved [] unreferenced []
④ table rows 27 upvote mismatches []   [vs snapshot ~/fetch-cache/hf67 (5 buckets, mtime 12-07 07:58–12-07 07:58 UTC)]
⑤ 正文引用 27 个 id、不在 references.bib 里 0 []
```

入库 27/27（3183 → 3210，逐 id 后台跑、每次一个 id，0 次 OpenAlex fallback，无重试）。


## References

| 论文 | 链接 |
|---|---|
| CodeV: Taming Video Generation via Agentic Coding | [2612.07890](https://huggingface.co/papers/2612.07890) |
| MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale | [2612.07395](https://huggingface.co/papers/2612.07395) |
| Toward Social World Models: Emergent Stories and Playable Cinematic Worlds | [2611.35062](https://huggingface.co/papers/2611.35062) |
| Inverse VFX: Recovering Executable Effect Trees from Text and Video | [2612.03822](https://huggingface.co/papers/2612.03822) |
| PokéWorld: Training Video World Models for an Hours-Long Role-Playing Game | [2612.07628](https://huggingface.co/papers/2612.07628) |
| EasySwitch: Flexible Reference Switching for Long-Horizon Consistent Streaming Avatars | [2612.05000](https://huggingface.co/papers/2612.05000) |
| Robots Should Not Start Over | [2612.05284](https://huggingface.co/papers/2612.05284) |
| VideoPkg: Bringing Code-as-Action to Small Video Agents | [2612.06392](https://huggingface.co/papers/2612.06392) |
| ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments | [2612.04464](https://huggingface.co/papers/2612.04464) |
| Denoising Predictive Coding: End-to-End Generative World Models | [2612.07941](https://huggingface.co/papers/2612.07941) |
| The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions | [2612.05783](https://huggingface.co/papers/2612.05783) |
| GC-Motion: Streaming Text-to-Motion with Granularity-Aware Conditioning and Contact-Guided Decoding | [2611.38624](https://huggingface.co/papers/2611.38624) |
| InterMo: Streaming Interactive Co-Speech Motion Generation via Speech-Motion Interleaving | [2611.38824](https://huggingface.co/papers/2611.38824) |
| NatureSwarm: Nature-Inspired Coordination for Large-Scale LLM Multi-Agent Systems | [2612.06455](https://huggingface.co/papers/2612.06455) |
| ExecHMR: Transition-Aware Recovery of Robot-Executable Human Motion with Bidirectional Alignment | [2611.38651](https://huggingface.co/papers/2611.38651) |
| MobileWorld-Safety: Benchmarking Safe and Compliant Mobile-Use Agents | [2612.07271](https://huggingface.co/papers/2612.07271) |
| GigaWorld-Policy-0.6: Learning Dexterous Manipulation from Human Videos | [2611.40739](https://huggingface.co/papers/2611.40739) |
| ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents | [2612.03336](https://huggingface.co/papers/2612.03336) |
| CoRe: Jointly Learning Contextual Representations for Understanding and Generation | [2611.31397](https://huggingface.co/papers/2611.31397) |
| Projective Steering of In Situ-Identified Attention Heads Improves Directional Relation Prediction in Vision-Language Models | [2611.38708](https://huggingface.co/papers/2611.38708) |
| Generate, Track, Match (GTM): Zero-Shot 3D Shape Correspondence via Video Generation | [2612.05610](https://huggingface.co/papers/2612.05610) |
| WebVibe: Multimodal Interactive Website Generation via Reverse Synthesis and Visual Self-Distillation | [2611.34292](https://huggingface.co/papers/2611.34292) |
| Beyond Generative Modeling: Harnessing Visual Latent Dynamics for Action Learning | [2612.07087](https://huggingface.co/papers/2612.07087) |
| Xiaomi-Robotics-U1: Controllable Multi-View Generation and Editing for Embodied Intelligence | [2612.01730](https://huggingface.co/papers/2612.01730) |
| ProxyCam: Extreme-View Video Reshooting with Proxy Representation | [2612.00794](https://huggingface.co/papers/2612.00794) |
| BennuFork: Scaling Agent Forks at Development Time for LLM-Free Robot Policies | [2612.07080](https://huggingface.co/papers/2612.07080) |
| Bench-DoReMi: Can LLMs Repair Domain Models with Missing Information? | [2612.04093](https://huggingface.co/papers/2612.04093) |
