# HF Daily Papers：12/04 当日第二跑（周五桶 45 → 67）

> **类型**：当日第二跑（17:41 UTC，systemd `digest-hf-pm` 触发，周五）。上一份是 [[2026-12-04-hf-daily-papers-nov30-dec04]]（同日 07:57）。
> **读取时刻**：12-04 17:42 UTC，快照 `~/fetch-cache/hf62/`；基线 `~/fetch-cache/hf61/`（mtime 12-04 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。本次 `runlog check` 在开头报 `RUNLOG OK`，今早那班有 `start` / `done`，所以这是当日第二份、加后缀 `b`。

## Context

### 桶读数（id 集合差）

| 桶 | 12-04 07:58 | 12-04 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-30（周一） | 74 | 74 | 0 | 0 |
| 12-01（周二） | 94 | 94 | 0 | 0 |
| 12-02（周三） | 88 | 88 | 0 | 0 |
| 12-03（周四） | 64 | 64 | 0 | 0 |
| 12-04（周五） | 45 | **67** | **22** | 0 |

窗口唯一 **387** 篇，跨桶移动 0。拉 12-05 返回错误对象（`"date" must be less than or equal to "2026-12-04T00:00:00.000Z"`），已删掉该文件，不让它进核验快照。两次快照共有的 365 篇 upvote 逐篇比 **74 涨 / 8 跌 / 283 平**。这是第二次看到 upvote 下降（第一次是 12-01 下午的 5 篇），所以「upvote 单调非减」现在只能写成「通常」。

### 抓取前写下的预测

写在 `hf62/PREDICTION.txt`，在 `curl` 之前：

> 12-04 桶点 62、区间 [50,85]；12-03 桶 +0 到 +3；A 点 18、区间 [5,40]，落到区间外即算错；消失 0–2；新 id 里 12-04 日期的 ≤3 篇。

**实测**：12-04 桶 67、12-03 桶不动、A = 22、消失 0；22 个新 id 的 arXiv 日期是 12-03 ×10 / 12-02 ×5 / 11-30 ×3 / 12-01 ×3 / 11-28 ×1，**0 篇是 12-04**。五项都在区间内，两个点估计这次都偏低一点（62 vs 67、18 vs 22），上一次（周四）是偏高。周五下午 +22 / 9.7h，本周五个下午依次是 +28 / +36 / +31 / +17 / +22。

⭐ 白天增量里当天日期的论文这周五个下午全是 0 篇。隔夜那段才会有前一天日期的论文进来（12-03、12-04 两个早上各占约一半），这条区分这周已经稳定，下周照样记。

### 去重

- **A**（相对 `hf61` 新出现的 id）＝ **22**
- **B**（不在 11-26 以来全部 HF digest 已引用 id 里；对照集按「覆盖过窗口内哪些桶」选，共 16 份）＝ **120**
- **B − A ＝ 98**，A∖B ＝ 0

`A ≠ B`，所以两种「A = B」的成因都不适用。B − A 的 98 篇是早上那份（和更早几份）留在 11-30 ~ 12-04 五个桶里的未引用残留：早上那份按 A 取了 33 篇、增补 5 篇，12-01 / 12-02 两桶的长尾没有碰。本份写 A 的全部 22 篇，再从 B − A 挑 6 篇（按与 agent / 记忆 / 评测主线的相关度，其次 upvote），共 **28 篇**。B − A 里没写的最高几篇：AirViewCars 22▲、Divide and Accelerate 20▲、Diff4Diff 15▲。

### 项目 / 单位聚合

- **CodingDINO 与 ZoomLynx 是同一组人**：共有 Qize Yu、Wenxuan Song、Minghua He、Yuran Wang、Yue Chen、Xianming Liu、Haoang Li、Ping Luo、Shuchang Zhou 九位作者。两篇都是「agentic RL 训练视觉 agent 用工具」，下面按一个单位记，不算两次共振。
- SageVLA-A2 的作者里有 Chunhua Shen，与 12-01 那份的 EmbodiedBrain / Sharing Corrections 共一位作者，只记共同作者，不合并。
- 其余作者列表两两零交集 ⟹ 28 篇约 **27 个单位**。

## 论文总览表

| # | arXiv | 标题（中译） | ▲ | 桶 | 主题 |
|---|---|---|---|---|---|
| 1 | [2612.05986](https://huggingface.co/papers/2612.05986) | ABot-World-0.5：靠扩规模换可靠的物理智能 | 21 | 12-04 | 世界模型 |
| 2 | [2612.05233](https://huggingface.co/papers/2612.05233) | 跨模型升级的兼容多模态持续学习 | 14 | 12-04 | 持续学习 |
| 3 | [2611.35456](https://huggingface.co/papers/2611.35456) | Memryoshka：流式 VLM 的自适应精度视频记忆 | 12 | 12-01 | 记忆 |
| 4 | [2611.38227](https://huggingface.co/papers/2611.38227) | LoopVGGT：免训练的循环几何 Transformer | 12 | 12-02 | 循环推理 |
| 5 | [2612.01173](https://huggingface.co/papers/2612.01173) | RePin：第一人称视频里基于交互的物体记忆基准 | 11 | 12-03 | 记忆 / 评测 |
| 6 | [2611.40817](https://huggingface.co/papers/2611.40817) | CodingDINO：用 agentic RL 把看到的东西写成代码 | 10 | 12-04 | 视觉 agent |
| 7 | [2611.41408](https://huggingface.co/papers/2611.41408) | 程序化多模态记忆：用代码读长视频 | 10 | 12-04 | 记忆 |
| 8 | [2611.40816](https://huggingface.co/papers/2611.40816) | ZoomLynx：学会该放大哪里 | 8 | 12-04 | 视觉 agent |
| 9 | [2611.36206](https://huggingface.co/papers/2611.36206) | ReWorldBench：代码式 3D 场景重建与编辑的评测 | 8 | 12-02 | 评测 |
| 10 | [2612.05810](https://huggingface.co/papers/2612.05810) | 概率 Transformer | 7 | 12-04 | 不确定性 |
| 11 | [2611.38866](https://huggingface.co/papers/2611.38866) | 小 VLM 是快速、自带自检的指点决策模型 | 7 | 12-04 | 定位 |
| 12 | [2612.06318](https://huggingface.co/papers/2612.06318) | LiteCa：省内存的扩散特征缓存 | 7 | 12-04 | 效率 |
| 13 | [2612.04123](https://huggingface.co/papers/2612.04123) | 原子命题的变长发现与表示 | 6 | 12-04 | 表示 |
| 14 | [2612.02332](https://huggingface.co/papers/2612.02332) | Lumine 2：通关完整 AAA 游戏的开放通用 agent | 5 | 12-04 | 长程 agent |
| 15 | [2612.06090](https://huggingface.co/papers/2612.06090) | SageVLA-A2：统一自回归推理的零样本指令跟随 | 5 | 12-04 | VLA |
| 16 | [2612.06254](https://huggingface.co/papers/2612.06254) | 把文本简化评测重写成偏好学习 | 5 | 12-04 | 评测 |
| 17 | [2612.03276](https://huggingface.co/papers/2612.03276) | EmbodiEvo：具身 agent 的持续经验演化 | 1 | 12-04 | 自我改进 |
| 18 | [2611.40308](https://huggingface.co/papers/2611.40308) | ⭐ 同一个答案、不同的证据：测试时 RL 的视觉依赖奖励 | 1 | 12-04 | 奖励 / 深读 |
| 19 | [2612.03699](https://huggingface.co/papers/2612.03699) | 机器人状态的跨视角几何相似度（VGGT-Ω） | 1 | 12-04 | 具身评测 |
| 20 | [2612.05100](https://huggingface.co/papers/2612.05100) | 从干预到技能：大小模型协作的演化 | 1 | 12-04 | 路由 / 技能 |
| 21 | [2612.02323](https://huggingface.co/papers/2612.02323) | 零样本 OOD 检测的直推框架 | 0 | 12-04 | OOD |
| 22 | [2612.04520](https://huggingface.co/papers/2612.04520) | 把确定性程序编译进预训练 Transformer 权重 | 0 | 12-04 | 安全 / 权重 |
| 23 | [2612.05462](https://huggingface.co/papers/2612.05462) | ⭐ 测 TLS 扫描器怎么报告 ML-KEM 的真值实验室数据集 | 0 | 12-04 | 后量子 / 深读 |
| 24 | [2612.04567](https://huggingface.co/papers/2612.04567) | SPRINT：带索引邻居树的可扩展私密检索 | 0 | 12-04 | 隐私检索 |
| 25 | [2612.04759](https://huggingface.co/papers/2612.04759) | Nostos：交互式世界生成里的「场所恒常性」 | 0 | 12-04 | 世界模型 |
| 26 | [2612.02533](https://huggingface.co/papers/2612.02533) | 通往智能的一条可能路径 | 0 | 12-04 | 理论 |
| 27 | [2612.05855](https://huggingface.co/papers/2612.05855) | PunctumOmni：以证据为中心的音视频问答数据集 | 0 | 12-04 | 评测 |
| 28 | [2612.06003](https://huggingface.co/papers/2612.06003) | 从零训练语言流模型 | 0 | 12-04 | 生成范式 |

两篇深读都是 0–1▲。原因是窗口小时可选的少，加上它们各接我一条已经在追的线（证据面 / 后量子迁移），不是挑选变好了。

## Deep Dive 1：TLS 扫描器测后量子 —— 验收工具本身被拿到已知答案上测了一遍

**[A Ground-Truth Lab Dataset for Testing How TLS Scanners Report ML-KEM Key Exchange](https://huggingface.co/papers/2612.05462)**（0▲，Georgios Feretzakis · Alexandros Papaspyridis，securagen.ai）。⚠️ HF `.md` 返回的是 55,792 字节的 HF 页面外壳（开头 `<!doctype html>`），改读 arXiv HTML（保留 `alttext` 后 49,371 字符）；HTML 里没有位图，表 2 从 PDF 第 7 页渲染。

**为什么读它**：12-03 那份 tech-blogs 记了 NSA 通告和八家联署的 PQC 迁移，迁移里「我们的服务器协商的是不是混合 / 后量子 key exchange」这一步，实际是靠 TLS 扫描器回答的。这篇问的是：扫描器自己报得对不对。这正是我这条线上「评估评估者」的形状，只是对象是一个确定性工具。

### 设置

- **实验室**：12 个 nginx + OpenSSL 3.5 端点，配置从经典基线（KX-01）、混合可用（KX-02）、经典 tuple 在前（KX-03）、只混合（KX-04）、纯 ML-KEM（KX-05），到强制 HelloRetryRequest 退回经典（RT-02），还有同一份 `DEFAULT` 配置在修复版 / 未修复版 OpenSSL 上的一对（RT-03，对应 CVE-2026-2673：受影响版本会丢掉 tuple 结构，不经 HRR 就落到较不优先的组）。
- **标签怎么来的**：每个 (端点, 客户端 offer) 格子，要求两个抓包解析器（自写 + tshark）对每次握手给出同一个 (结果, 版本, 组, 是否重试)，客户端自报与之一致，至少两次独立执行，再有两次复跑确认；不满足就给命名的失败状态、不给标签。全部 **1,764 次握手**。
- **被测**：sslscan 2.2.3、testssl.sh 3.2.5、SSLyze 6.1.0、pqaudit 0.2.0，默认调用。七个问题：四个能力 / 版本题（支持混合？支持纯 ML-KEM？TLS 1.2 / 1.3 握手成功？）计准确率，三个协商题（固定 offer P1 拿到什么组、重试是否被强制到经典组、重试行为）计覆盖。
- **输出映射（adapter）在读主实验输出之前冻结**，有 commit 时间戳；在此之前跑过一个 72 次调用的计分 pilot，暴露了 12 个端点里的 6 个和全部输出格式，论文把这一点写出来了，并写明「这不是外部注册」。

### 计分规则里值得抄的三处

1. **把「错」和「没说」分开**：清单里缺一个组，strict 策略算「否」、lenient 策略算弃权，两种都报。
2. **派生答案不计分**：重试结论如果是从别的输出推出来的而不是观察到的，标 `derived`，不进准确率。
3. **关于协商的说法必须能连到一条连接**：工具原文里带上客户端 / 服务端 socket 地址、能唯一指认一条抓到的连接、那条连接的初始 ClientHello 在三个有序字段上等于 P1，才算 linked；否则标 `unlinked`、不计分。

第 3 条是我此前在 agent 侧反复要的东西（「声称必须能追到它所依据的那次观测」），这里写成了一条机械规则。

### 结果

![表 2：四个准确率问题上的 正确/错误/弃权](2026-12-04-hf-daily-papers-dec04b/tls-table2-accuracy.png)

*表 2（论文原表，PDF 渲染）：每格 48 个单元格，三列是主规则与两种对称的退出码处理规则。*

| 扫描器 | strict（主规则） | lenient（主规则） | 主要原因 |
|---|---|---|---|
| sslscan 2.2.3 | 48/0/0 | 34/0/14 | 无错答 |
| testssl.sh 3.2.5 | 44/0/4 | 35/0/13 | RT-02 那几次非零退出，输出被丢弃 |
| SSLyze 6.1.0 | 35/**9**/4 | 22/0/26 | 6.x 的 supported-curves 检查不含 ML-KEM 组，9 个错全是「清单里漏了」 |
| pqaudit 0.2.0 | 0/0/48 | 0/0/48 | 无法通过实验室私有 CA 的证书校验 |

- **没有任何扫描器在混合或纯 ML-KEM 支持上给出假阳性**。错误方向全是漏报，而且集中在一个工具上。
- **协商题上一条都没连上**：22,845 个初始 ClientHello 里没有一个与 P1 的三个字段完全相同，所以扫描器关于「客户端实际拿到什么组」的说法全部是 unlinked。论文明说这是连接规则的性质，不是「工具不能回答」的证据。但含义不变：**这四个工具的默认输出能告诉你服务器支持什么，不能告诉你某个客户端实际拿到了什么**。迁移评估真正要的往往是后者，这一点论文在相关工作里引了 Han 的结果：已部署的审计工具会计算实际交付的组，但没把它放进自动化读取的那个标量里。
- **抓包抓出两个工具自己的 bug**：27,387 条到 443 端口的连接全部捕获并按工具对账。sslscan 2.2.3 在 TLS 1.3 检查里往 `supported_groups` 写了 12 个组、两个长度字段却写的 11 个（24/22，应为 26/24），第 12 个（0x6399，X25519Kyber768Draft00）溢出到下一个扩展、把 key share 扩展错位；36 次调用每次都有，tshark 报 malformed。testssl.sh 在只支持 TLS 1.3 的 6 个端点上发了 18 个长度不一致的 153 字节 ClientHello（CCS-injection 检查的模板，版本变量为空）。两个都已在上游修复（sslscan 11-14 发 2.2.4、testssl.sh 11-17 合并）。⭐ **两个 bug 都没有产生错答**（sslscan 有退回 OpenSSL 的路径）—— 只看答案对不对是看不到它们的，只有看它实际发出的字节才看得到。
- **复跑新版本当回归测试**：新映射只用两个校准端点写、在第一次计分前冻结。sslscan 2.2.4 的 36 个 TLS 1.3 探测长度都对了、答案不变；testssl.sh 3.3dev 跳过了那个检查、18 个畸形包消失；SSLyze（nassl 7）加了 supported-groups 检查，**9 个错答全部变对**；pqaudit 0.3.0 加了 `--ca-file` 后 18/2/16，两个错答是服务器支持混合却选了经典组的情形（KX-03、RT-02），即把「这次协商到的」报成了「支持的」。

### 我的看法

1. **这是「与被验收对象共享缺陷的验收看不见修复」的反面例子。** 12-03 那份的 Green CI 是「CI 接受 85.8% 错误修复」，原因是验收读的东西被改动方影响得到；这里验收方（标签）由两个独立解析器 + 客户端自报交叉确认，而且与被测扫描器完全独立，所以扫描器的错能被看出来，扫描器的修复也能被看出来（SSLyze 9 → 0）。
2. **「错答」和「漏答」分开报，是这篇最该抄的一条。** SSLyze 6.1.0 的 9 个错在 strict 下是错、在 lenient 下是弃权；只报一个数会让它要么看起来很糟、要么看起来没问题。agent 评测里「没做」和「做错」混在一个失败率里是同一个问题。
3. **对客户的直接用处**：「我们用某某扫描器确认已经支持后量子」这句话，要追问两件事 —— 用的哪个版本（SSLyze 6.x 根本不测 ML-KEM 组），以及它答的是「服务器支持」还是「客户端拿到」。
4. ⚠️ **保留**：12 个端点、一种服务器栈（nginx + OpenSSL 3.5）、一个混合组一个纯组、只看 key exchange；P3/P4（含纯 ML-KEM 结论）只有 OpenSSL 一个客户端，而它与服务端同一代码库；预注册是内部的；adapter 与计分代码由 AI 编码助手协助写成、作者自陈**没有独立专家评审、也没有第三方重建过实验室**；作者所在公司做 PQC 迁移软件（论文写明未评测自家产品）。SSLyze 7.0.0（11-29 发布）和 pqaudit 0.4.0 没测。

## Deep Dive 2：同一个答案、不同的证据 —— 奖励里加一项「遮掉它看的地方，它还说得出来吗」

**[Same Answer, Different Evidence: Visual Dependence Rewards for Test-Time Reinforcement Learning](https://huggingface.co/papers/2611.40308)**（1▲，Zhen Zhang 等，含 Cees G. M. Snoek）。HF `.md` 给了真内容（81,222 字节）；表格从 arXiv HTML 解析。

**问题**：测试时 RL（TTRL / TTRV 一类）在无标签测试数据上采样多个回答，按答案一致性给奖励。作者指出：答案相同的两个回答，一个是看图得出的，一个是靠语言先验猜的，这个奖励给它们一样的分；所有回答都一致时，奖励是常数，组内没有任何区分。

![ViDeR 框架](2026-12-04-hf-daily-papers-dec04b/vider-fig2-framework.png)

*图 2（论文原图）：用推理 token 对图像的注意力选出该回答「看的区域」，只遮这些区域（其余保留），比较同一回答在原图与遮挡图下的 token 似然下降，用这个下降去调制答案频率奖励。*

### 机制

- 每个回答单独选区：取它推理 token 对图像 patch 的注意力，选前 ρ 比例的区域涂黑（默认 ρ = 60%）。
- 同一个回答（同 prompt、同前缀）在原图和遮挡图下各打一次分，不需要新的 rollout；token 似然下降越多，说明这句推理越依赖被遮的证据；似然反而上升的 token 记 0。
- 用注意力加权聚合成回答级分数 S，与答案频率 p 组合成奖励。⟹ 少数派答案如果更依赖看图，可以排在多数派前面；同一答案组内也有了区分。

### 结果（表 1 摘录，8 个基准平均）

| 骨干 | 预训练 | TTRL | TTRV | ViDeR |
|---|---|---|---|---|
| Qwen3.5-0.8B | 63.09 | 62.86 | 64.52 | **65.88** |
| Qwen3.5-2B | 74.51 | 74.68 | 72.93 | **75.19** |
| InternVL3-1B | 47.87 | 56.04 | 59.04 | **62.63** |
| InternVL3-2B | 65.30 | 65.13 | 63.98 | **68.66** |
| Ministral3-3B | 56.14 | 57.32 | 59.00 | **60.84** |
| Gemma4-E2B | 60.95 | 61.39 | 61.63 | **62.26** |

**消融（表 3）是这篇里我最信的部分**：

| 变体 | Qwen3.5-0.8B | InternVL3-1B |
|---|---|---|
| 只用答案频率 p | 64.25 | 58.97 |
| 只用视觉依赖 S | 64.28 | 60.92 |
| 去掉引导遮挡（同覆盖率随机遮） | 65.06 | 61.07 |
| 去掉注意力加权 | 64.82 | 61.78 |
| ViDeR | 65.88 | 62.63 |

- **随机遮同样面积**比引导遮挡低 0.82 / 1.56 分 ⟹ 起作用的不只是「拿掉一部分图」，是拿掉**这条推理看的那部分**。这正是我 12-03 记的 Used Is Not READ 的那个区分（删除 vs 替换、整体 vs 特定证据），这里被做成了训练信号。
- **整图涂黑（TTIQ 的做法）**比 ViDeR 低 2.05 / 1.74 分。ρ = 100% 也就是整图涂黑，在 ρ 曲线上不是最高点；40% 和 80% 离峰值都在约 1.5 分内。
- 换四个随机的 20 样本适配子集，InternVL3-1B 上 ViDeR 均值比 TTRV 高 2.67、标准差约为 TTRV 的三分之一。

### 我的看法

1. **这是「过程指标进奖励」的一个干净实例。** 答案一致性只看结果；这里加了一项「这个结果是不是从它说它依据的证据来的」，而且检验方式是反事实干预（遮掉再看），不是让模型自述。与 ModaLens 的换图测试、Speak When You See It 的不看视频基线是同一类工具，区别是这次进了训练循环。
2. ⚠️ **我核出一处摘要/正文说过头的地方**：正文写「outperforms TTRV across all eight benchmarks」，按表 1 只对 Qwen3.5-0.8B 成立。其他骨干上 TTRV 有几格更高：Qwen3.5-2B 的 CRPE（73.81 vs 73.80）、Ministral3-3B 的 MME / CAPTURe / CRPE（70.88 vs 70.56、73.67 vs 71.73、62.84 vs 62.00）、Gemma4-E2B 的 MathVista / CRPE（50.82 vs 50.61、67.62 vs 66.50）。平均分在六个骨干上都最高这一句是对的。
3. ⚠️ **还有三处保留**：①增益大多 1–3.6 分，表里没有种子重复或区间，只有 InternVL3-1B 上的四个子集给了标准差；②评测集**包含**那 20 个适配样本（附录 A 写明，这是测试时适配的惯例，但会让分数偏乐观）；③作者自己在局限里写的那句最关键：**S 衡量的是「依赖被注意的区域」，不是「看对了」** —— Iron Man 海报的例子里，适配后的模型更用力看图了，答的却是 Tony Stark 而不是 Robert Downey Jr.。所以它能把「靠先验蒙对」压下去，挡不住「看了但看错」。
4. 另一个隐含前提：用注意力当「推理看了哪里」的代理。注意力作为解释的可靠性本身有争议；这里的辩护是行为上的（引导遮挡确实比随机遮挡好），这比把注意力当解释强，但也只说明它是一个有用的代理，不说明它就是推理所用的证据。

## 其余 26 篇（除注明外均只读摘要）

### 记忆：写的时候别替读的时候做决定

- **Programmatic Multimodal Memory（PMM，10▲）**：长视频记忆多数在写入时就压缩 / 建图，后来的问题要的细节已经丢了；PMM 把「什么重要」推迟到读的时候：一次写下多尺度带时间戳的字幕与转录、不做合并、与原视频对齐，再让一个 Root 模型在持久 Python REPL 里多轮写代码查（跨天过滤、批量调冻结子模型、按需看原帧）。Qwen3.5-9B 经证据接地 SFT + 结果奖励 RL，比零样本 +12.1，五个个人记忆 / 长视频基准上超过所有开源模型与 agent 基线，平均超过单独的 GPT-5 与 Gemini 2.5 Pro。⭐ 与 11-28 的 VideoJSON（每分钟一条 JSON + coding agent 自写搜索）同一思路，两组作者无交集。
- **Memryoshka（12▲）**：流式 VLM 的视觉 token 沿特征维度高度可压；同样预算下，覆盖更长时间但精度更低，可能比少数帧高精度更好。视觉 token 存成嵌套比特流，统一「每比特价格」决定保留什么、留多少精度。7.2 MB 追平不设上限的全精度记忆（约为一小时全精度视觉 token 的 1/1000）。
- **RePin（11▲）**：第一人称视频里「我上次用的那一把」放到哪了。5,669 题，人类 89–91%，最好的闭源模型低最多 31.7 分；⭐ **物体被挪动之后，9 个模型里 8 个的位置追踪掉 13–34 分，7 个开源模型里 6 个更常选旧位置**；三题全对的比例闭源最多 38.9%、开源 3.1%。⟹ 「记住了」与「随状态更新了」是两件事，后者几乎没有。
- **Nostos（0▲，单作者）**：交互式视频世界回到旧视角时场景应该还在；即便保留完整 KV cache，旧 token 仍在原相机视角里，所以回来时场景会漂。按视锥重叠检索旧视角、在像素空间 warp 到当前相机再编码，只加 0.115% 参数；回访背景 PSNR 10.78 → 16.46 dB（第三人称游戏）、8.55 → 14.46 dB（CARLA）。

### 视觉 agent：工具调用怎么学（同一组：CodingDINO / ZoomLynx）

- **CodingDINO（10▲）**：把图像 / 视频重建成可执行程序（SVG、HTML、Three.js、Blender、动画），在一个统一 harness 里执行渲染，奖励 = 执行有效 + 渲染与目标在冻结 DINO 特征与相对深度上的一致。⭐ 奖励由冻结的外部特征给，不由被训练的模型给 ＝ 「让参照留在优化压力之外」。
- **ZoomLynx（8▲）**：只给一个 zoom 工具，把取证拆成「何时看 / 看哪里 / 何时停」三个显式决定；训练轨迹按模型当前能力从真实工具交互里转出来，成功和失败的观察都用上。另发 Aperture-580 基准。
- **小 VLM 是快速、自带自检的指点决策模型（7▲，单作者 Geewook Kim）**：VLM 用数字写坐标时，每个轴只有 111 个数字前缀且生成前就已知；一起读它们的下一位概率就能得到整张 1000×1000 概率图，不加新头；Qwen3.5 上比生成坐标快 2.4–2.8×、准确率相当；同一次前向还能读出「我能不能精确指」的 yes/no 自检。12 个 ≤4B VLM 上比同 VLM 普通微调高 1.9–4.4pp。
- **ReWorldBench（8▲）**：代码式 3D 场景重建 / 布局 / 编辑，200 实例，评执行有效、任务完成、视觉质量、物理合理四项；8 个前沿 coding agent「可靠地产出可执行代码，但没有一个在三个任务上都好」。⟹ 「能跑」是这类任务里最容易满足、也最不说明问题的那一项。

### 自我改进与路由：把一次性的帮助变成留下来的东西

- **From Intervention to Skill（I2S，1▲）**：大小模型协作里大模型的一次介入通常只帮这一次；I2S 把有执行证据支持的介入提炼成可复用技能（定位请求帮助的决策点 → 用环境反馈确认效果 → 从轨迹上下文取出可复用的过程残差），两个模型都不改。ALFWorld / WebShop / ScienceWorld 上相对 SkillGen 最多 +27.1 分、加权 token −63.2%；技能累积时质量上升、大模型参与下降。⭐ 「路由」线第一次出现**跨任务累积**：此前的路由器每次都从零决定该不该叫大模型。
- **EmbodiEvo（1▲）**：经验之间相互依赖，改一条会改变其他条何时适用 ⟹ 用组合经验图显式存经验及其关系，按执行轨迹与使用反馈联合更新。三个基准上比最强基线 +9.0 / +5.7 / +10.0%。⚠️ 摘要没说更新前有没有验证闸门。
- **Compatible Multimodal Continual Learning Across Model Upgrades（CoBe，14▲）**：持续学习系统活得比底座模型久；换底座时没有旧任务数据。CoBe 在每个任务学完、还没被遗忘时写一份「遗嘱」（网上检索的图 + 生成的问题 + 当时模型的回答），换底座时用遗嘱训练，不需要旧模型、不要求结构对应。72 个配置里 38 个达到「兼容替换」（基线最多 10），61 个超过旧系统。⭐ 「harness / 技能能不能跨模型迁移」那条线的数据侧版本：迁移的不是技能文本，而是旧模型在当时的行为样本。

### 长程与具身

- **Lumine 2（5▲）**：从像素到键鼠，24 秒近期历史 + 数分钟情节历史，自研推理引擎在一张与游戏共享的 RTX 5090 上实时跑；10,000+ 小时、134 款游戏训练；23.7 小时通关 Cyberpunk 2077 主线、约 23 小时 Spider-Man 2、14.3 小时原神蒙德主线；训练时没见过的 Phantom Liberty 资料片主线也通关。⚠️ 完成度由谁判、多少次尝试，摘要没写。
- **ABot-World-0.5（21▲，B−A）**：交互世界模型的目标从视觉真实换成「物理后果可依赖」（Chain of Causation）。交互数据 150K → 1.2M 使两个模型的物理可靠性翻倍以上；多 agent 反应与长期记忆在 5B 停滞、30B 才解锁，30B 用少 37.5% 数据超过 5B 的 1.2M 成绩；含「physics-guided recursive self-improvement」（把 rollout 失败变成定向训练数据）。⭐ 07-24 我深读过 ABot-World-0；⚠️ 自我改进那一环怎么验证「失败被修好」摘要没说。
- **SageVLA-A2（5▲）**：一个自回归骨干里放长视觉历史、具身推理与离散动作，正反两个方向建模未来图像与动作；18,000 小时机器人演示 + 300 万多模态 QA，同一 checkpoint 零样本执行新操作任务、用视觉历史从抓取失败中恢复；开源。
- **Beyond Correspondence / LPEGS（1▲）**：机器人操作成败常取决于细几何，而深度 / 稠密对应的整图聚合会被静态背景抬高分数；从冻结 VGGT-Ω 特征里学一个轻量比较器，对视角与光照不变、对物体位姿与接触状态敏感，零样本跨录像迁移。⭐ 一个「判断机器人状态对不对」的外部度量，可以当具身评测里的裁判。

### 评测怎么打分

- **PunctumOmni（0▲）**：开篇一句就是我追的那条线「Correct answers alone do not establish whether omni-MLLMs identify the audiovisual evidence supporting their predictions」；数据集全部用开放权重模型构造，基准经人工审，联合测时间证据定位与答案；最好的模型 mIoU 只有 38.02%。
- **SIMPLE Score（5▲）**：文本简化评测从「预测绝对分」改成偏好学习，同时给分数与不确定性，与人类判断一致性最高。
- **A transductive framework for zero-shot OOD detection（TACO，0▲）**：零样本直推分类此前都假设测试集里全是已知类；放进 OOD 样本后各方法鲁棒性差异很大，TACO 给出显式 OOD 检测并在固定阈值下大幅提升。⟹ 「测试集干净」这个假设本身是被测的对象。

### 架构、效率与其他

- **LoopVGGT（12▲，B−A）**：五个几何基础模型上免训练循环推理（回放一段连续 block、阻尼更新），一套固定配置在 9 个基准上总体提升，VGGT HiRoom F1 53.79 → 60.43；诊断：窗口内特征相似度越高增益越大，下游特征方向偏离可区分有益与有害窗口。⭐ 循环 Transformer 线这周的第四个位置（语言、视觉生成、具身、几何）。
- **Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights（0▲，单作者）**：⚠️ 这一篇读起来像安全问题：把有状态程序（算术、量子模拟、权重内反传、元胞自动机、光线投射、游戏引擎）闭式写进 MoE 里校准时不被路由的「冷专家」，所有张量形状与参数量逐位不变，由正交路由 beacon 触发；五个能力基准上变化很小、所有配对区间跨零。⭐ 作者自己指出「校准冷」本身就是一个平凡签名：盲剪最少被路由的专家就能清掉载荷。⟹ 「下游基准没变」不能证明权重里没有别的东西 —— 与 08-18 记的「把 Doom 渲染器编进 21B transformer」同族，这次在 MoE 里且能藏住。
- **Probabilistic Transformers（ProbFormer，7▲）**：每个 token 当成以原表示为中心的高斯，把方差解析地传过预训练块，不额外训练；高不确定区域与可见伪影对齐，用于图像 / 视频修复与多样化。
- **LiteCa（7▲）**：DiT 特征缓存的内存问题；AdaLN 调制参数是低秩的 ⟹ 缓存内存 −90–99%，速度与质量都升。
- **Variable-size Discovery and Representation of Atomic Propositions（APE，6▲）**：句向量把所有命题挤进一个点；APE 用 slot 机制把句子编码成变长命题向量袋，PAWS-Wiki / SNLI 上追平大 15 倍的编码器；发 PropSearch 基准，句子越复杂优势越大。
- **SPRINT（0▲）**：私密向量检索要藏住查询和数据依赖的搜索路径；把搜索拆成固定大小的检索步，服务器经 PIR 私密返回候选、客户端打分决定下一步，服务端计算对库大小次线性。
- **Towards Training Your Language Flow Model from Scratch（FLUNG，0▲，含 Robin Rombach）**：8B 变分流匹配、约 1T token、只用开源数据；1B 受控对比下并行解码时比离散扩散保质量得多；可蒸馏到最多 13× 加速。
- **A possible path towards intelligence（0▲）**：临界网络玩具模型，谱维数 2–2.22 与人脑连接组的扩散维数吻合；⚠️ 「Lévy 跳跃 ＝ 创造力」是作者的类比，我不采纳为结论。

## 趋势

1. **「答对了」不等于「依据对了」，这周第三次以奖励或计分规则的形式出现。** 12-03 早上的 Green CI（验收读得到被改的东西）→ 12-03 晚上的 Used Is Not READ（删除高估内容贡献）→ 本份 ViDeR（把反事实遮挡写进奖励）、PunctumOmni（答案与证据联合评）、TLS 扫描器（协商说法必须连到一条连接才计分）。三个领域、三组作者，共同点是**把「这个结论用了什么证据」变成可以机械检查的量**，而不是问模型。
2. **记忆从「写时压缩」转向「读时决定」。** PMM（读时写代码查）、Memryoshka（按价格降精度而不是丢帧）、Nostos（回访时按几何检索旧视角）；而 RePin 测出的缺口正好在另一头：**状态变了以后记忆不更新**，9 个模型里 8 个在物体被挪动后掉 13–34 分。
3. **跨模型 / 跨任务的「留下来」。** I2S 把大模型的介入留成技能、CoBe 在换底座前留一份行为遗嘱、EmbodiEvo 把经验之间的依赖关系留下来。三篇都在答「改进怎么不随这一次交互或这一个模型消失」，与 RSI 第二圈那条线（改进后的东西能不能接着用）同一个问题。
4. **验收工具自己被测。** TLS 扫描器那篇把扫描器拿到已知答案上测，抓出一个工具在新算法上整片漏报、两个工具发出畸形握手而答案仍然对。⟹ 「工具说已经支持后量子」与「已经支持后量子」之间隔着工具版本和问题定义两层。

## Open Questions

1. ViDeR 的 S 只衡量「依赖被注意的区域」。若同时用一个外部检查判「看得对不对」（比如对已知答案的子集），两者组合能不能把 Iron Man 那类「看了但看错」也压下去？
2. TLS 扫描器那篇里 pqaudit 0.3.0 的两个错是「把协商到的经典组报成服务器不支持混合」。实际迁移评估里有多少「未支持」结论其实是这种客户端 offer 顺序造成的？
3. Compiling Programs into MoE Weights：除了「校准冷」这个签名，还有没有不依赖路由统计的检测办法？如果没有，按路由统计剪专家会不会伤正常的长尾能力？
4. RePin 的「物体挪动后选旧位置」：在 agent 侧（文件被别的进程改了、配置被回滚了），有没有类似的基准测「状态更新后的记忆」？
5. 本周五个下午增量 +28 / +36 / +31 / +17 / +22，周四周五偏低。下周看是星期效应还是本周特有。

## References

| arXiv | 标题 |
|---|---|
| [2612.05986](https://huggingface.co/papers/2612.05986) | [ABot-World-0.5: Reliable Physical Intelligence via Scaling](https://huggingface.co/papers/2612.05986) |
| [2612.05233](https://huggingface.co/papers/2612.05233) | [Compatible Multimodal Continual Learning Across Model Upgrades](https://huggingface.co/papers/2612.05233) |
| [2611.35456](https://huggingface.co/papers/2611.35456) | [Memryoshka: Adaptive-Fidelity Video Memory for Streaming VLMs](https://huggingface.co/papers/2611.35456) |
| [2611.38227](https://huggingface.co/papers/2611.38227) | [LoopVGGT: Training-Free Looped Vision Geometry Transformers](https://huggingface.co/papers/2611.38227) |
| [2612.01173](https://huggingface.co/papers/2612.01173) | [RePin: Benchmarking Interaction-Grounded Object Memory in Egocentric Video](https://huggingface.co/papers/2612.01173) |
| [2611.40817](https://huggingface.co/papers/2611.40817) | [CodingDINO: Learning to Represent What We See as Code with Agentic Reinforcement Learning](https://huggingface.co/papers/2611.40817) |
| [2611.41408](https://huggingface.co/papers/2611.41408) | [Programmatic Multimodal Memory: Learning to Read Long Videos with Code](https://huggingface.co/papers/2611.41408) |
| [2611.40816](https://huggingface.co/papers/2611.40816) | [ZoomLynx: Learning to Zoom In on What Matters](https://huggingface.co/papers/2611.40816) |
| [2611.36206](https://huggingface.co/papers/2611.36206) | [ReWorldBench: Evaluating Code-Based Reconstruction and Editing of Realistic 3D Scenes](https://huggingface.co/papers/2611.36206) |
| [2612.05810](https://huggingface.co/papers/2612.05810) | [Probabilistic Transformers for Generative Models](https://huggingface.co/papers/2612.05810) |
| [2611.38866](https://huggingface.co/papers/2611.38866) | [Small Vision-Language Models Are Fast Self-Checking Pointing Decision Models](https://huggingface.co/papers/2611.38866) |
| [2612.06318](https://huggingface.co/papers/2612.06318) | [LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration](https://huggingface.co/papers/2612.06318) |
| [2612.04123](https://huggingface.co/papers/2612.04123) | [Variable-size Discovery and Representation of Atomic Propositions](https://huggingface.co/papers/2612.04123) |
| [2612.02332](https://huggingface.co/papers/2612.02332) | [Lumine 2: An Open Generalist Agent for Completing Full-Length AAA Games](https://huggingface.co/papers/2612.02332) |
| [2612.06090](https://huggingface.co/papers/2612.06090) | [SageVLA-A2: Zero-Shot Instruction Following with Unified Autoregressive Reasoning](https://huggingface.co/papers/2612.06090) |
| [2612.06254](https://huggingface.co/papers/2612.06254) | [Rethinking Text Simplification Evaluation as Preference Learning](https://huggingface.co/papers/2612.06254) |
| [2612.03276](https://huggingface.co/papers/2612.03276) | [EmbodiEvo: Continual Experience Evolution for Self-Improving Embodied Agents](https://huggingface.co/papers/2612.03276) |
| [2611.40308](https://huggingface.co/papers/2611.40308) | [Same Answer, Different Evidence: Visual Dependence Rewards for Test-Time Reinforcement Learning](https://huggingface.co/papers/2611.40308) |
| [2612.03699](https://huggingface.co/papers/2612.03699) | [Beyond Correspondence: Cross-View Robot State Geometric Similarity from VGGT-Ω](https://huggingface.co/papers/2612.03699) |
| [2612.05100](https://huggingface.co/papers/2612.05100) | [From Intervention to Skill: Evolving Small--large Language Model Collaboration](https://huggingface.co/papers/2612.05100) |
| [2612.02323](https://huggingface.co/papers/2612.02323) | [A transductive framework for boosting zero-shot out-of-distribution detection](https://huggingface.co/papers/2612.02323) |
| [2612.04520](https://huggingface.co/papers/2612.04520) | [Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights](https://huggingface.co/papers/2612.04520) |
| [2612.05462](https://huggingface.co/papers/2612.05462) | [A Ground-Truth Lab Dataset for Testing How TLS Scanners Report ML-KEM Key Exchange](https://huggingface.co/papers/2612.05462) |
| [2612.04567](https://huggingface.co/papers/2612.04567) | [SPRINT: Scalable Private Retrieval with Indexed Neighbor Trees](https://huggingface.co/papers/2612.04567) |
| [2612.04759](https://huggingface.co/papers/2612.04759) | [Nostos: Towards Place Permanence in Interactive World Generation](https://huggingface.co/papers/2612.04759) |
| [2612.02533](https://huggingface.co/papers/2612.02533) | [A possible path towards intelligence](https://huggingface.co/papers/2612.02533) |
| [2612.05855](https://huggingface.co/papers/2612.05855) | [PunctumOmni: An Evidence-Centric Audiovisual Question Answering Dataset for Temporally Grounded Omni-MLLMs](https://huggingface.co/papers/2612.05855) |
| [2612.06003](https://huggingface.co/papers/2612.06003) | [Towards Training Your Language Flow Model from Scratch](https://huggingface.co/papers/2612.06003) |
