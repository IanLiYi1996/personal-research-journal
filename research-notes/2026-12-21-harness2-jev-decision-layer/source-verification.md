# Harness² 与 Jev：一手来源核验备忘录

Harness² 的方法和主要分数有官方仓库、论文支持；Jev 的类型接口和标价有官方文档支持。**二者合用是 X 作者的集成设想，本次没有核到联合实验结果。**“约 2,000 倍便宜”同时换了模型和输入长度，不能写成同等输入下的价格优势。[H1，H2，J1，J2，X1；访问状态见文末]

本文仅供主笔引用证据，不是独立实测。访问日为 2026-12-21；“已证实”指已读到对应一手披露，不代表独立复现。旧笔记只用于定位 TypeSafe 来源，未调研竞品，也未修改旧文。

## 一、已证实：Harness² 的方法与实验口径

- **项目性质。** `google-research/harness2` 发布了递归优化智能体运行外壳的框架；模型权重保持不变。README 同时声明它不是 Google 官方支持的产品，正文宜称“Google Research 公开研究项目”。[H1；200，正文已读]
- **循环。** 官方核心名称是 Propose–Probe–Compose：先运行当前 harness 获得参照轨迹，再提议修改、在同一任务上试跑、比较执行证据并合成后继 harness。任务后把采用的组件和经验存入改进库。因此原文的 run/propose/probe/compose/remember 是合理的五步转述，不是五个官方 API。[H1、H2 §2；200，正文已读]
- **两种编辑范围。** 通用候选针对规划、工具、上下文和委派等跨领域问题；领域候选针对当前领域的知识、流程和约束。它们是两种编辑职责，不意味着必须使用两个不同模型。[H2 §2.2.1；200，正文已读]
- **八个可编辑部分。** 系统提示、护栏、记忆、工具指引、子智能体、技能、脚本、插件，确与 README 一致。[H1；200，正文已读]
- **“无 oracle”的准确边界。** 在线改进不读取正确答案、任务得分或外部正确性标签，使用轨迹、交付物和模型判断。基准分数仍由后置评测产生。不能改写成“不需要评估”“无需验证”或“保证改对”。论文附录 F 明确承认执行波动、共同模型偏差和迁移无保证。[H2 §2、附录 A.1、F；200，正文已读]

### WorkBuddy-Bench：数字对应什么

下表均为论文 Table 1 的 **OpenCode 初始 harness、单步 k=1**。Avg. 是 Code/Web/Office 三领域的宏平均；括号是三次任务流运行的标准差，任务顺序会打乱。不是通用 agent 成功率，也不是集成 Jev 后的成绩。[H2 §3.1、Table 1、附录 B；200，表格已读]

| 执行模型 | 基础 harness | Harness² | 含义 |
| --- | --- | --- | --- |
| GLM-5 | 64.2（1.4） | 75.7（2.2） | 提高 11.5 分 |
| Gemini 3.5 Flash | 72.4（0.9） | 77.5（2.5） | 提高 5.1 分 |
| Meta-Harness，GLM-5 | — | 69.7（0.6） | 独立的离线优化对照 |
| Meta-Harness，Gemini 3.5 Flash | — | 76.4（0.7） | 独立的离线优化对照 |

“GLM-5 配改进 harness 超过默认 Gemini”的局部比较成立，但主实验默认编辑器是 **Claude Opus 4.8**。这些行不证明只用 GLM-5 自己便获得同样增益，也不能忽略额外试跑与编辑成本。[H2 §3.1、Table 1；200，正文及表格已读]

原文的 Gemini 分领域 73.4→80.8、69.9→78.3、74.0→83.4，对应 OpenCode 下从基础 harness 到 **并行 k=5** 的结果，不是 k=1。JobBench 最多增加 4.5 分、LAB Partial 最多增加 11.8 个百分点，也获论文摘要及 README 支持；LAB 指逐评分条件的通过率，不是整任务全部通过率。[H1、H2 Table 1–2、附录 E.1；200，正文及表格已读]

### 成本、运行条件和图路径

并行 k=5 会做 5 次参照执行、10 个候选探测和 5 次独立合成；“并行试 5 个修改”会低估工作量。经验库按领域保存已采用 harness 和经验，不等于直接把上一任务的整套配置继承给下一任务。[H3；200，全文已读]

README 要求 Linux、Python 3.12；模型基准还需 Node.js 20+、Google Cloud CLI 等。演示使用确定性编辑器和真实 Python 执行，不需要模型凭证，不能把 demo 当模型效果复现。官方还披露默认执行器网络不受限、Codex 沙箱关闭，并记录一次验证运行下载到任务评分规则；这构成评测污染风险，不能据此断言论文所有成绩均被污染。[H1、H3；200，全文已读]

官方仓库架构图路径如下，仅由 README 引用确认，未下载媒体：[H1；200，引用路径已读]

```text
assets/harness2_pipeline.png
assets/components.png
assets/harness2_recursion_modes.png
```

## 二、已证实：Jev 的接口、价格与版本

| 原文主张 | 一手核验结论 |
| --- | --- |
| 类型化 Choice / Score / Noul | 已确认。Choice 返回选项、分布和 confidence；Score 返回有序量表上的分数、分布和 confidence；Noul 返回“是”的概率。[J3、J4、J5；200，正文已读] |
| Score 是“一个等级” | 需修正：原生等级从 0 编号，返回值可落在两级之间，是各级概率加权得到的位置；不是必然的整数 1–5。[J4；200，定义与示例已读] |
| 多问题并行回答 | 官方明确每个问题针对共享 state 独立、并行求值；这是接口/机制披露，不等于题目越多延迟永远不变。[J3、J6；200，正文已读] |
| 每百万输入 $0.042，输出免费 | 标准价已确认；计费输入包含 state **和问题本身**，共享 state 在单请求内只计一次。US-only 端点费率另乘 1.1。[J1、J2；200，正文已读] |
| 模型 `jev-1.13.0` | 仍可用，但不是当前最新稳定别名。当前 Models 列出 1.13、1.14、1.16；`jev-latest`→1.14，`jev-preview`→1.16。[J1、J7；200，正文已读] |

截至访问日，`jev-1.16.0` 有截至 2026-12-31（UTC）的半价活动，即每百万输入 $0.021；2027-01-01 00:00 UTC 恢复标准价。**该折扣仅适用 1.16，不能套到原文固定的 1.13。**[J1、J2；200，当前条款已读]

`confidence` 不是答案正确率。Choice 的该字段由候选概率分布计算，随候选数变化；Noul 没有单独的 confidence。官方要求在自己的任务数据上验证阈值，版本切换后重新评估。原文的 0.5 风险阈值、0.75 confidence 阈值均不能当成经过验证的安全边界。[J5、J7、J8；200，正文已读]

官方 Python 文档确认 `typesafe-sdk`、`Choice/Noul/Score`、`TypeSafeClient.system_one` 的调用形状；本次没有安装 SDK、调用付费 API 或执行 X 中的示例。因此只能说接口结构有出处，不能说原文代码已实测通过。[J9；200，示例已读；X1]

## 三、作者声称与未核实清单

### 官方作者声称，不能升级成独立测量

- **70–500 ms**：TypeSafe 首发文确实写了端到端响应时间，并说明公开评测一般在美国西海岸笔记本上运行，服务当时也在该地区。只能注明“厂商首发披露”；不是 SLA、任意地域/P95 保证，也不是本次对 1.16 的测量。[J10；200，全文已读]
- **“不会 hallucinate／零类型错误”**：发布文存在这些表述，但其论据主要是输出受 schema 约束，且把图中零类型错误说明为结构保证而非实测。不能转述成语义判断永不出错。System One 文档也明确校准不保证单个答案正确。[J6、J10；200，正文已读]
- **工作流效果比较**：发布文说明使用最强外部模型的平均预测作为参考概率，而非把人工真值分类准确率作为唯一指标；同一工作流由模型能力团队构造，官方承认偏差与基线封装的速度/费用影响。[J10；200，正文已读]

### X 作者的设想，本次未核得联合结果

“把 Jev 调用和阈值放进插件，让 Harness² 优化”来自 X 作者“我会在这之上这样搭”的段落。文件筛选、模型路由、安全判断、完成判断、输出保留这五类接点，以及影子运行一周的建议，均应标为作者方案，而非官方联合发布。[X1；镜像 200，blocks 与 entityMap 已读]

已读官方资料未提供 Harness²+Jev 联合运行的任务集、日志、对照实验或实际账单。因此不能写“二者合用已经提高完成率/降低总成本”，也不能把 Harness² 的单独分数当集成效果。本次未做全网穷尽搜索；此结论是证据缺口，不是证明不存在集成。[H1–H3、J1–J10；访问状态见各源]

### 正文应避免作为已证实事实的数值

- **Jev 67.8% vs GPT-5.6 Terra 67.9%、$0.0004 vs $0.0304、0.4 s vs 10.1 s，以及 Sol 74.1%、Opus 5 73.1%、23–38 s**：本次只在 X 文本读到，未从已读官方页面正文逐项核得表格与版本。可以记录为“X 转述，精确值未核实”，不宜用于正文定量结论。[X1、J10；镜像及官方正文可读，精确表格未取得]
- **70–500 ms**：有官方声明，仍不能写成我方实测、当前版本统一性能或上界保证。[J10；200，声明已读]
- **“约 2,000 倍”“缓存后仍然 2,000 倍”**：前者是有条件估算，后者缺缓存比例和缓存单价，见下节。[X1；200，原算式已读]
- **Harness² +11.5 分**：可以保留，但必须连同 WorkBuddy-Bench、GLM-5/OpenCode、k=1、论文报告及额外编辑器口径；不能称普遍收益或联合收益。[H2；200，表格已读]

## 四、“约 2,000 倍”到底混入了什么

X 的 entityMap 中确有价格表：Astra 用 **20,000 输入 + 200 输出**，Jev 用 **2,000 输入**。Astra 每百万输入 $8、输出 $40 仅是原文假设，本任务没有另行核验其官方价格；以下只检查这套假设的算术，不是当前报价比较。[X1；200，entityMap key 15 及相邻段落已读]

| 假设场景 | 原文费率下的单次费用 | 比值 |
| --- | --- | --- |
| Astra：20k 输入、200 输出 | $0.168 | 对下行恰好 2,000 倍 |
| Jev：2k 总输入，标准价 | $0.000084 | 前提是 2k 已含问题 token |
| Astra：同为 2k 输入、200 输出 | $0.024 | 对 Jev 约 286 倍 |
| 只比较同长度输入单价 | $8 / $0.042 | 约 190 倍 |

计算说明：`0.168 / 0.000084 = 2000`；其中输入长度相差 10 倍，另有模型输入费率和输出收费差异。原文的 500 次决定为 $84 vs $0.042，算术相符，但不证明任务等效、判断质量相同或实际账单相同。[X1；本次算术复核]

如果“2k 状态”还没有包含 instructions/criteria，则 Jev 实际计费输入会更多。多个问题可以合成一次请求，但又会改变“500 次决定＝500 次调用”的口径。总体费用还要计入上下文整理、回退、编辑器和 Harness² 试跑；缓存折扣也会改变比值。[J1、J2、H3；200，计费及实验规则已读；此段为据此推论]

可供正文采用的表述：“作者估算把 20k token 的生成式调用，换成 2k token 的 Jev 判断，在未计缓存等费用时得到约 2,000 倍差异；这不是同等输入、同等质量下的实测节省。”

## 五、发布时间差异

Harness² 的 arXiv v1 提交时间为 **2026-10-09 18:34:25 UTC**；这是论文提交时间，不直接等于仓库公开或产品发布的时刻。[H4；200，提交历史已读]

Jev 官方首发文当前明确标注 **2026-09-15**，并写明当天开放 early access。因此旧文的“9 月 early access”有一手支持，X 的“2026 年 10 月的两个发布”不宜照抄。Jev 1.14 的官方 changelog 日期是 10 月 14 日，1.16 是 12 月 16 日；不能把某次版本更新当成 Jev 首次发布，也不能据此补出 1.13 的精确发版日期。[J10、J7；200，日期与正文已读]

## 来源与访问记录

以下为实际请求的精确 URL。主要引文均直接来自官方文档、论文、仓库或定价页。X 镜像只用于核对作者原话，不充当产品事实的一手证据。

```text
H1  200；Harness² 官方 README，全文
https://raw.githubusercontent.com/google-research/harness2/main/README.md

H2  200；论文 HTML v1，重点读取 §2、§3、Table 1–2、附录 A/B/E/F/G
https://arxiv.org/html/2610.14224v1

H3  200；官方实验指南，全文
https://raw.githubusercontent.com/google-research/harness2/main/docs/EXPERIMENTS.md

H4  200；论文摘要及提交历史
https://arxiv.org/abs/2610.14224

J1  200；Models，全文，含版本/别名/费率/限时折扣
https://docs.typesafe.ai/models.md

J2  200；Pricing，HTML 正文抽取，含计费示例
https://typesafe.ai/pricing

J3  200；Introduction，全文，含三类原语及并行接口说明
https://docs.typesafe.ai/introduction.md

J4  200；Score，定义、请求与响应示例
https://docs.typesafe.ai/primitives/score.md

J5  200；Noul，定义、请求与响应示例
https://docs.typesafe.ai/primitives/noul.md

J6  200；System One，全文
https://docs.typesafe.ai/concepts/system-one.md

J7  200；模型 changelog，全文
https://docs.typesafe.ai/changelog.md

J8  200；Confidence，全文
https://docs.typesafe.ai/confidence.md

J9  200；Python SDK，安装及调用示例
https://docs.typesafe.ai/sdk/python.md

J10 200；官方首发文，HTML 正文抽取，含日期、延迟及评测限定
https://typesafe.ai/blog/introducing-system-one-models-and-jev

X1  200；第三方 X 镜像，读取 tweet.article.content.blocks 和 entityMap
https://api.fxtwitter.com/savvy_luvvvv/status/2132087089659314192
```

<details>
<summary>运行记录与检索限制</summary>

已调用 `web.run` 打开官方仓库，并检索 TypeSafe/Jev 与 Harness²。两次工具调用均未返回可用结果正文或可引用来源标识，不能据此说“搜索证明不存在”。随后使用 curl 直接访问官方源；HTTP 200 及正文由本次请求确认。没有借助二手搜索摘要补造性能。

补充访问如下：

```text
web.run open：无可用返回
https://github.com/google-research/harness2

curl 200；仓库 docs 目录元数据，用于发现文档
https://api.github.com/repos/google-research/harness2/contents/docs

curl 200；文档首页 HTML，确认有 Markdown 入口
https://docs.typesafe.ai

curl 200；官方文档目录，用于发现页面
https://docs.typesafe.ai/llms.txt

curl 200；HTTP API 文档，读取接口、认证与示例
https://docs.typesafe.ai/api/system-one.md

curl 200；博客索引，定位首发文
https://typesafe.ai/blog

curl 200；首页 HTML 正文，未据首页营销倍率作结论
https://typesafe.ai/

早期探索请求读取到首页 HTML，但因截断输出发生 curl 23，
未据此宣称完整页面已读；后续以上一条规范域名完整读取
https://www.typesafe.ai
```

原始 X 地址由任务提供，未在本次直接取得 X 页面正文；完整文本取自 X1：

```text
https://x.com/savvy_luvvvv/status/2132087089659314192
```

官方仓库引用为访问日的 `main`，未固定 commit；官方文档和定价页也会变化。没有下载图像/视频，没有执行模型测试、付费 API 或基准。备忘录按来源核验用途组织，不另配下载图。除本文件外，不修改导航、索引、文献库或 git。

</details>
