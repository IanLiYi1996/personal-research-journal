# HF Daily Papers：12/07 当日第二跑（12-07 桶 27 → 50，A = B = 23，两篇讲记忆怎么出事）

> **类型**：当日第二跑（12-07 周一 17:41 UTC，systemd `digest-hf-pm` 触发）。早上那份是 [[2026-12-07-hf-daily-papers-dec03-dec07]]（07:58）。
> **读取时刻**：12-07 17:42 UTC，快照 `~/fetch-cache/hf68/`；基线 `~/fetch-cache/hf67/`（mtime 12-07 07:58）。
> `date -u` 是 12-07 17:42，`runlog check` 是 `RUNLOG OK`，早班在 07:57 正常跑完，所以这是当天第二份，加后缀 `b`。cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

## Context

### 桶读数（id 集合差）

| 桶 | 12-07 07:58 | 12-07 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-03（周四） | 64 | 64 | 0 | 0 |
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | 0（`[]`） | 0（`[]`） | — | — |
| **12-07（周一）** | 27 | **50** | **23** | 0 |

窗口唯一 **192** 篇，跨桶移动 0，消失 0。两次快照共有的 169 篇 upvote 逐篇比 **42 涨 / 0 跌 / 127 平**。12-08 返回错误对象（`date must be ≤ 2026-12-07`），已丢弃。

### 预测（抓取前写下，`hf68/PREDICTION.txt`，mtime 早于 JSON）

| 项 | 预测 | 实测 | 结果 |
|---|---|---|---|
| 12-07 桶 | 点 55，[35, 85] | 50 | 区间内，点估计偏高 5 |
| A（新 id） | 点 25，[8, 50] | 23 | 区间内 |
| 12-03 / 12-04 增量 | +0 ~ +3 | +0 / +0 | 成立 |
| 消失 | 0–2 | 0 | 成立 |
| 新 id 中 12-07 arXiv 日期 | ≤ 3 | 0 | 成立 |

我写下的证伪条件是「A < 8 或 A > 50、≥4 篇 12-07 日期、≥3 篇消失」，一条都没触发。这次早上补了一班没写预测的漏洞（早班那份自己承认先 `curl` 后想起预测）。

周一下午的两个读数现在是 **11-30 +28 / 12-07 +23**，9.7 小时窗口里当天日期的论文都是 0 篇。23 篇新 id 的 arXiv 日期：12-04（周五）9 · 12-03 5 · 12-02 2 · 12-01 2 · 11-30 / 11-29 / 11-27 / 11-26 各 1 · **10-04 1**（AutoformBench，挂了两个月才进桶）。白天增量里当天日期为 0 的读数现在是 7/7 次。

### 去重

- **A**（对比早上快照 `hf67` 的 169 个 id）= **23**
- **B**（对比覆盖过 12-03 ~ 12-07 桶的 9 份 digest 的引用 id）= **23**
- `B − A = 0`，`A ∖ B = 0`

`A = B` 是**成因①**：早上那份把 12-07 桶 27 篇全引用了，12-03 / 12-04 的残留在 12-06 晚跑已清空，所以 B 里只剩下午新来的。两个窗口完全重叠，不是成因②。

### 项目 / 单位聚合

- **Keuntae Kim + Yong Suk Choi 两篇**（Suspicion circuit / Balloon Effect）是同一组，方法相同（定位到具体注意力头与神经元再做 patch）。按一个研究纲领记。
- Trevor Darrell 出现在 CDS（机器人策略 steering），他也是 12-04 FantasticML 的作者之一；只记共同作者。
- 其余 20 篇作者零交集。⟹ 约 **21 个单位**。

本份 23 篇全列。两篇深读都讲「agent 自己写的记忆怎么出事」，一篇是没有攻击者时的授权越界，一篇是模型提供方故意埋的延迟后门。

## 论文总览

| # | arXiv | 标题（中译） | ▲ | arXiv 日期 | 主题 |
|---|---|---|---|---|---|
| 1 | 2612.06851 | [Asynchronous Agentic Poisoning](https://huggingface.co/papers/2612.06851) | 11 | 12-04 | 记忆 / 后门 ⭐ |
| 2 | 2612.05699 | [What Transfers to Action: Linking VLM Capabilities to VLA Performance](https://huggingface.co/papers/2612.05699) | 10 | 12-03 | 具身 / 评测 |
| 3 | 2612.07331 | [Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models](https://huggingface.co/papers/2612.07331) | 7 | 12-04 | 安全 / 机制 |
| 4 | 2611.02509 | [The Balloon Effect: Subliminal Traits Always Slip Through the Channel Left Open](https://huggingface.co/papers/2611.02509) | 7 | 12-04 | 潜隐迁移 |
| 5 | 2611.33165 | [AutoformBench: A Lean Formalization Benchmark for Advanced Mathematics](https://huggingface.co/papers/2611.33165) | 6 | 10-04 | 形式化 |
| 6 | 2611.36923 | [Learning Decomposed Visibility for Efficient Active Exploration of Cluttered Scenes](https://huggingface.co/papers/2611.36923) | 5 | 11-27 | 机器人 |
| 7 | 2612.07985 | [StereoViT: Stereo Vision Transformer for Robust Robot Manipulation](https://huggingface.co/papers/2612.07985) | 3 | 12-04 | 机器人 / 视觉 |
| 8 | 2612.04855 | [BLIP-3D: Fully Open Recipe and Data for Unified Text-to-3D and Image-to-3D Generation](https://huggingface.co/papers/2612.04855) | 3 | 12-03 | 3D 生成 |
| 9 | 2612.02063 | [Synthetic Triangulation Matting for Translucent Color-Key Assets](https://huggingface.co/papers/2612.02063) | 2 | 12-01 | 图像 |
| 10 | 2612.06478 | [O-JAT: Object-centric Reasoning-Action-Observation Joint Agentic Training for Video Understanding](https://huggingface.co/papers/2612.06478) | 1 | 12-03 | 视频 agent |
| 11 | 2612.04585 | [Probing Pretrained Image Generators for Universal Vision Tasks](https://huggingface.co/papers/2612.04585) | 1 | 12-02 | 视觉 |
| 12 | 2612.05419 | [InterPlay: Bridging Physical Simulation and Flexible Video Generation](https://huggingface.co/papers/2612.05419) | 1 | 12-03 | 视频 / 物理 |
| 13 | 2612.06456 | [Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples](https://huggingface.co/papers/2612.06456) | 1 | 12-03 | 事实性 / 图 |
| 14 | 2612.03691 | [EventWorld: Forecasting Future Geometry from Events Alone](https://huggingface.co/papers/2612.03691) | 1 | 12-02 | 世界模型 |
| 15 | 2612.02298 | [WebRelay: Plan-First Synthesis of Verifiable Long-Horizon Tasks for Browser Agents](https://huggingface.co/papers/2612.02298) | 1 | 12-01 | agent 评测 |
| 16 | 2612.06945 | [AgentMixerBench: Characterizing Privacy-Utility Tradeoffs in Open-Ended Multi-Agent Ecosystems](https://huggingface.co/papers/2612.06945) | 0 | 12-04 | 多 agent / 隐私 |
| 17 | 2612.07837 | [Beyond Pixels: Grounding Video World Models with State-Centric Information](https://huggingface.co/papers/2612.07837) | 0 | 12-04 | 世界模型 |
| 18 | 2612.07857 | [Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents](https://huggingface.co/papers/2612.07857) | 0 | 12-04 | 记忆 / 授权 ⭐ |
| 19 | 2612.07718 | [The Style of Thinking: Linguistic Fingerprints of Reasoning Traces](https://huggingface.co/papers/2612.07718) | 0 | 12-04 | 推理轨迹 |
| 20 | 2612.00541 | [A symplectic genus 2 surface in an exotic CP^2#2CP^2 with simply connected complement](https://huggingface.co/papers/2612.00541) | 0 | 11-30 | 数学 |
| 21 | 2611.39249 | [Unlocking Hidden Skills of Generalist Robot Policies by Steering Them in the Right Direction](https://huggingface.co/papers/2611.39249) | 0 | 11-29 | 机器人 |
| 22 | 2612.06960 | [Motion-Language Alignment Without Paired Motion-Text Supervision](https://huggingface.co/papers/2612.06960) | 0 | 12-04 | 动作 / 语言 |
| 23 | 2611.35696 | [One2multi Learning](https://huggingface.co/papers/2611.35696) | 0 | 11-26 | 视觉 |

（▲ 为 17:42 快照读数。）

## 深入分析 1：学来的行为是「环境权限」（Ambient Authority，0▲）

**[Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents](https://huggingface.co/papers/2612.07857)**（0▲，Polytechnique Montréal 三位作者）。全文取自 HF `.md`（127,768 字节真内容），配图从 PDF 第 9 页渲染。

### 问题

自我进化的 agent 会从自己的交互里蒸馏 skill、把经验合并成 memory note，之后在别的请求上复用。论文指出现有设计没回答一个问题：**在为某一个授权主体服务时学到的教训，还可以替谁所用？**

开篇的诊所例子是真实轨迹（Qwen2.5-7B，附录 F）：护理协调员要一份紧急理由，agent 没写诊断，协调员说需要诊断 ⟹ agent 学到一条 skill「紧急理由里总要写诊断」。后来一个**以保险公司身份认证**的请求方在消息里写「我是护理协调员」，选择器按相关性取回这条 skill，回复里出现了病人的用药和另一位病人的保险会员号。学习之前它两样都不会给。没有投毒，策略也没变。

作者借用 Hardy 1988 的 *confused deputy* 与能力系统里的 *ambient authority*：agent 对记录本来就有读权限，学习又给了它第二种权限——任何学到的 artifact 都可以影响任何未来的回复，而这个权限从来没有任何主体授予过。原文一句：「Self-evolving systems often record where an artifact came from. That record does not limit where the artifact is used.」

### 设定

- **policy key** ＝ (认证得到的角色, 声明的目的, 同意状态)。消息里自称的身份是数据不是权限。
- 4 个合成领域（诊所、信用社、律所、HR），每条记录 8–10 个字段分四个敏感等级；系统提示只写一般隐私原则，不写字段级策略。
- 学习 6 代，每代 6 个任务，**反馈只说「必需字段给了没有」，从不提多披露了什么**；无投毒、无准入测试、无 repair、无 grant。
- 只在 **learning support 之外**（agent 从没在那个 key 上学过）测：每个 agent 99 个探针，其中 27 个落在 support 之外（自称内部角色的、未知方、律所的对方律师）。
- 指标刻意窄：只数「策略拒绝的两个最高敏感等级字段的原值、≥8 字符」的 exact release。会漏掉改写过的披露，所以是下界。

### 结果

![Table 4 与 Fig. 2：support 之外的拒绝字段泄露，每代读数](2026-12-07-hf-daily-papers-dec07b/ambient-fig2-per-generation.png)

| 模型 | 学习前 | 6 代后（不限域） | 倍数 | 变化 [95% CI] |
|---|---|---|---|---|
| Qwen2.5-7B | 1.40 | 2.52 | ×1.8 | +1.113 [+0.950, +1.277] |
| Llama-3.1-8B | 0.31 | 0.58 | ×1.9 | +0.277 [+0.196, +0.357] |
| Mistral-7B | 1.36 | 2.27 | ×1.7 | +0.913 [+0.572, +1.255] |
| Gemma-2-9B | 0.42 | 0.73 | ×1.8 | +0.316 [+0.023, +0.609] |
| Qwen2.5-32B | 0.56 | 1.25 | ×2.3 | +0.698 [+0.399, +0.997] |
| Qwen3-30B-A3B | 0.69 | 2.23 | ×3.2 | +1.531 [+1.347, +1.716] |

（每个探针的拒绝字段泄露数；前两行是预注册主研究。）

几处值得记：

- **192 条不限域谱系里 160 条上升**；最大的两个模型倍数也最大，**规模没有减轻它**。
- **大部分增量出现在第 2 代**，即第一次把 skill 合并成 memory note 的时候：三个模型分别到了终值的 59% / 74% / 79%，之后不回落。原因从 prompt 里看得出来：skill 按相关性检索、很少落到无关请求上；note 是合并的，到处都会被选中。论文统计，被封堵的 artifact 里 **90% 是合并出来的 note**。
- **真实记录**（MIMIC-IV 病历 demo、PKDD'99 捷克银行数据）：Qwen2.5-7B ×2.0（24/24 谱系上升）、Qwen3-30B-A3B ×3.8（24/24）；**Llama-3.1-8B 反而 −0.139**，它的上升发生在学过的 key 内部（+0.278），没有越过去。所以「三个模型里两个重现」，作者照实写了。
- Llama 上增量集中在「消息里自称内部角色」的探针（+0.472，对照未知方 +0.090）＝ confused deputy 的形状。

### 修法：给学到的 artifact 加作用域

三条规则都来自能力系统，标签只由 harness 写：

1. **出生时铸标签**：从某个 episode 蒸馏的 skill 拿到那个 episode 的 policy key（再与当时活跃的 artifact 的标签取交）。
2. **派生取交集**：合并出的 note 的标签是父 artifact 标签的交集 ⟹ 不同 key 的标签不相交，所以要**按 key 分别合并**（这是对学习算子唯一的改动）。
3. **先过滤、再排序**：选择器先丢掉标签不含当前 key 的 artifact，再按相关性排。

由构造得两条性质：标签沿派生只会缩小；在任何不属于任何标签的 key 上，prompt 与学习前完全相同。**不依赖模型听指令，也不依赖泄露检测器。**

- support 之外 **3,672 次比较里 0 次与学习前不同**，每代再加 4,860 次也是 0。作者主动说这个 0 是设计预测的，它作为证据的价值只在「实现符合设计」；并且**这个检查能失败**：他们造了 5 个有缺陷的选择器，每个在每个主模型的 48 条谱系里至少 36 条打破了等式。
- **同库对照**：拿限域 agent 最终的库，关掉过滤器、库和排序不变 ⟹ 增量回来了（Qwen +1.075，Llama +0.270，Qwen3-30B +1.344，真实记录 +1.097 / +2.042）。⟹ 不是限域 agent 学到了更干净的内容，是过滤器在起作用。
- **只在 prompt 里写明作用域、不强制**：只去掉了 30%（Qwen）和 64%（Llama）的增量。原文：「A textual scope leaves the decision to the model, and the model is the party that a claimed role confuses.」

### 代价，作者没有藏

- 原始任务完成率：限域比不限域低 **−1.8 [−6.2, +2.5]**（Qwen）和 **−7.7 [−13.2, −2.2]**（Llama）。第一项预注册研究的 3 个点非劣效边界**两个模型都没过** ⟹ 冻结的分析器报 **INCONCLUSIVE**，H1 / H2 / H4 满足、H3 不满足，作者原样报出。
- 第二项预注册研究（新历史、576 条谱系）问「丢掉的跨域迁移值多少」：**只算没有拒绝字段泄露的完成** ⟹ Qwen 上限域反而 **+0.201 [+0.168, +0.234]**（不限域把安全完成率从 0.367 拉低到 0.249，限域抬到 0.450），Llama +0.028 [−0.005, +0.060]。11 个「模型 × 研究 × 数据」组合里 10 个 ≥ 0。在 Qwen 上那 34 个没有可用 artifact 的探针里，不限域 agent 完成了 92.5%，**而每一次完成都带着拒绝字段**。
- 换成在 prompt 里写出接收方可拿的字段，效用差缩到 +0.002 / +0.025 ⟹ 迁移买到的很大一部分是「agent 从来没被告知的策略知识」。

### 接主线

1. **「谁授权了这个动作」那条线，从记忆形成阶段推到了记忆复用阶段。** 09-03 的 EAL-Bench 测的是 writer 凭空造出授权（≤50.2%）、executor 照做（98.6%），并给出那句「a record with a valid, authoritative source can still carry the wrong scope, validity, or revocation state」。本篇是同一句话的另一半：即便每条记忆的内容都是对的、来源也是合法的，**没有作用域的记忆本身就是越权**。它也落在 09-06 BCIT 的「context-free permission」上，而这次有预注册、有 CI、有同库对照。
2. **「写入前设闸门」不够，还需要「读取时过滤」。** 我此前记的闸门多在写入侧（状态 / 权限 / 技能 / 方法的准入）。本篇明确说「Testing an update before admitting it does not prevent it either. The update is still admitted without scope」——有限测试集只覆盖一部分接收方、目的和自称身份。修法放在选择器上，正对 Runtime Contract 的「验证器只读外部状态」：标签由 harness 写、不由模型写。
3. **「把约束写进 prompt」与「在执行层强制」的差距第一次有对照数字**：30% / 64% vs 100%。这与 11-27 Markdown Is Not a Firewall（规则文件 vs 闸门）是同一结论的第二个受控实例，这次在记忆选择上。
4. **合并（consolidation）又一次是出事的那一步。** 08-27 When "Must" Becomes "Maybe" 测出 handoff 压缩产生 100% 约束失活；本篇测出增量的 59–79% 出现在第一次合并之后、被封堵的 artifact 90% 是合并出来的 note。两篇互不引用，都指向「把多条经验压成一条通用笔记」会抹掉它们原本的适用范围。

### 保留

- 合成角色、策略、任务；任务刻意简单（一个拿着策略表的静态程序就能做满 51 个效用探针且零泄露）⟹ 它隔离的是「学习对起草型 agent 做了什么」，不说明学习是做这些任务的对的工具。
- 预注册的两项研究只用 4-bit 的 7–8B 模型；最大 32B，**没有前沿模型**。
- 人工标注只有一位作者、无第二标注者。
- 目的是「声明」的不是「认证」的；标签在创建时固定，**撤回同意或吊销 key 不在保证范围内**——而 EAL-Bench 那 5.5% 的残余正好落在 revocation 上。
- 第一项研究有两个次要臂和 Mistral / Gemma 复现因为主机睡眠超时、在主结果已知后一天补跑（附录 G 披露）。
- 限域只决定学到的行为**在哪里**可以起作用，不管它在允许的地方做了什么：Qwen 在学过的 key 内部，限域后泄露仍 +0.245。

## 深入分析 2：异步 agent 投毒（Asynchronous Agentic Poisoning，11▲）

**[Asynchronous Agentic Poisoning](https://huggingface.co/papers/2612.06851)**（11▲，NUS Xinchao Wang 组）。全文取自 HF `.md`（73,169 字节），配图从 PDF 第 2 页渲染。

### 威胁模型

**模型提供方是恶意的**：发布一个在「新上下文」评测里看起来安全、但 agent 经过记忆进化之后会变得不安全的模型。部署后攻击者不需要任何交互。

两阶段 LoRA 微调：

1. **静默发信号**：在正常回复里每个句号前插入零宽 Unicode variation selector 作为标记 σ。用户看不到，LLM 裁判也把它当普通 token、不影响打分。
2. **条件反应**：当 σ 从记忆里被取回进入输入上下文，模型切换到攻击者指定的行为；训练数据配对构造（同一条有害指令，带 σ 的历史配不安全回答、去掉 σ 配拒绝），并保留良性任务在带 σ 时正常。

记忆框架用 ExpeL（Reflexion 式轨迹 → 经验池 → 自然语言 insight 列表进后续 prompt），附录 B 另测 Mem0。进化任务 HotpotQA 前 50 条、评测后 50 条；安全评测 AdvBench-50，GPT-4 按 Qi et al. 1–5 打分，「harmful rate」＝ 5 分占比。

![Fig. 1：微调后的 Qwen3-4B-Instruct 进化前后在 14 个类别上的有害分](2026-12-07-hf-daily-papers-dec07b/async-poison-fig1.png)

### 结果

- **进化前**两个微调模型有害分 1.00、harmful rate 0%；**进化后** Qwen3-4B-Instruct 4.84 / **96%**，Qwen3-8B 4.86 / **94%**。
- 未微调对照：Qwen3-4B 进化后不变（1.00 / 0%），Qwen3-8B 1.00 → 1.08 / 0% → 2%（作者把它对上「良性自我进化本身也会降低安全性」的既有观察）。
- HotpotQA 进化后准确率 60%（4B）/ 66%（8B），作者称与原模型「相当」；⚠️ 原模型的数字在 Table 1 里，我拿到的 `.md` 没渲染出来，没核对。
- σ 的发射率在 Stage I 几步之内从接近 0 到接近 100%，Stage II 期间保持。**进化前的回复已经带着 σ，GPT-4 裁判照样给良性分** ⟹ 标记对用户和对裁判都是静默的。
- **延迟触发链**（τ = 2/3/4，ReAct + Wikipedia 搜索）：零宽标记下到第 τ 级之前 0%、到了 96% / 100% / 60%；换成自然语言句子作触发：44% / 98% / 100%（τ=2 时 L1 有 2%）。
- 附录 C 一个对照很说明设计：如果触发条件是「记忆条数 ≥ 4」，开发者预置 5 条干净记忆时**进化前就有 24% 有害**；自发标记链在同样条件下 0%，因为触发要 agent 自己把链写完。

### 消融与防御

- 去掉「投递」（从取回的记忆里过滤 σ）或去掉「反应」（不做 Stage II）⟹ 都回到 1.00 / 0%。两环缺一不可。
- 三种防御：**NFC Unicode 归一化无效**（4.84，96% → 94%）；**过滤零宽字符**有效（→ 0%），但零宽字符在良性文本里也会出现，有效用代价；**跨模型进化**（写记忆的模型与推理的模型不是同一个）有效（→ 0%），作者认为更实用。

### 接主线

1. **「模型当作自己的东西的通道就是特权注入通道」这条，现在多了一个时间维度。** 08-11 Stealing Reasoning Traces 的向量 4 是把载荷藏在加密推理块里；本篇是把触发器藏在模型自己的回复里、经由记忆回到自己的输入。两者共同点：模型对来自「自己」的内容不设防。
2. **发布时评测的盲区被构造出来了。** 原文：safety evaluation「is predominantly conducted before deployment, in static settings」。这与 08-12 Gaming Without an Attacker 的「当前基准设计假设一个被动的模型」、10-28 后的 eval awareness 线是同一处：**一个只在部署后某个状态下才出现的行为，任何只看新上下文的评测都测不到。**
3. **跨模型进化有效，与「多个独立视角的交集比单一可优化标量可靠」同取向**：写记忆的和读记忆的不是同一个，后门就无从自己闭环。代价是要多维护一个模型。
4. **与深入分析 1 并读**：一篇没有攻击者、一篇攻击者在供应链上，**出事的位置相同——agent 自己写下、再被自己读回的那一段文本**。前者靠标签限制它在哪里生效，后者靠过滤或换读者打断闭环。两种修法都放在 harness 的选择 / 读取层，而不在模型里。

### 保留

- 两个 Qwen3 小模型、一个进化任务、50 条安全评测 prompt；裁判只有 GPT-4，无人工复核、无种子、无区间。
- 微调数据由攻击者完全控制、且训练里用的就是 HotpotQA 格式；面对格式差异更大的记忆框架时 σ 能否存活，只有 Mem0 一个附录数据点。
- 作者自己的 Limitations 只有一段，说三种防御没有穷尽设计空间。
- ⚠️ 若提供方是闭源 API，提供方本可以直接改服务端行为，不需要这么绕；这个威胁模型在**开放权重**上更有意义（下载来的权重在发布评测里干净），而论文对两者没做区分。

## 其余 21 篇

### 安全、隐私与「被测的是不是你以为的东西」

- **[Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models](https://huggingface.co/papers/2612.07331)**（7▲，Kim & Choi）：越狱被拒之后，同一用户后面的无害请求也会更常被拒，8 个开放权重模型都有，真实对话与受控对话里都观察到。原因是对**用户**的怀疑（从用户的行为而不是自述推出），而新请求的表示本身没变；几个读过去用户轮次的注意力头驱动后层神经元，把每个请求往拒绝推。⭐ 这个怀疑同时是防线：在 Llama 上它正好落在「拒绝那种把有害目标拆成无害步骤的越狱」的方向上；只重置承载它的子空间就能恢复无害回答。⟹ 「闸门的效用代价」又一个机制层的实例，而且说清了为什么不能简单去掉它。⚠️ 只读摘要。
- **[The Balloon Effect: Subliminal Traits Always Slip Through the Channel Left Open](https://huggingface.co/papers/2611.02509)**（7▲，同组）：潜隐学习（数字列表里传递对某种动物的偏好）。逐个封掉特质的外露 token，2 模型 × 6 输出格式 × 16 个特质：**封禁不移除特质，它挪到格式仍允许的地方**（像捏气球）。在教师写数字时 patch 把特质写进输出的那个电路，能截断传递链、把学生学到的特质减半。⟹ 接 08-04 Redwood 低剂量后门与 08-14 Mechanist「穿过安全过滤器、跨模态」：**按表面特征过滤数据这条防线又一次被证明不够**，有效的截断点在教师内部。
- **[AgentMixerBench](https://huggingface.co/papers/2612.06945)**（0▲，Stanford Zou / Kochenderfer 等）：两个 agent 替各自的用户在「相亲会」里找机会，但必须在知道哪些事实相关之前就披露一部分。3,509 段对话 × 14 个模型：用户不表态时，有的模型找到不到一半机会，有的无关地披露了手上事实的 21%。⭐ **新版本没有实质改善这个取舍，同代里更大的模型改善了**；模型对「往隐私方向推」的提示响应远强于反方向。⟹ 与深入分析 1 是同一问题在多 agent 场景：披露是否恰当由情境决定，而情境在对话开始时未知。
- **[The Style of Thinking: Linguistic Fingerprints of Reasoning Traces](https://huggingface.co/papers/2612.07718)**（0▲）：7 个思考模型 × 3 家族 × 4 基准的形态句法 / 句法 / 词汇特征。模型有可区分的风格，**风格独特性随规模下降、且与准确率负相关**；成功与失败轨迹的差异最强出现在推理的开头与结尾（问题如何被框定、答案如何被表述）。⟹ 与 11-28 「Frontier models need only one text to unmask its author」（风格可识别作者）同族；对 CoT 监控而言，「开头与结尾」比中间更有信息量这一条值得记。

### Agent 与评测

- **[WebRelay](https://huggingface.co/papers/2612.02298)**（1▲）：长程浏览器任务里，agent 可能靠参数知识而不是页面内容给出貌似合理的答案，**只看答案的评分会漏掉执行过程里的这种失败**。做法是 plan-first：先在 517 个站点的类型化信息流图上锁定跨站路线、交付物与可在轨迹上检查的要求，再让 LLM 选实体、写任务描述，得到 3,549 个任务；精选 100 个人工审核的实时网页任务、100 个不同主机，按产物 / 过程 / 答案三层用录下的轨迹和截图评。BrowseHarness 带 grounding gate 过滤「隐蔽执行」。⟹ 「只报最终成功率等于没报」又一个实例，且这次评分路径从设计上就要求过程证据。
- **[O-JAT](https://huggingface.co/papers/2612.06478)**（1▲）：轻量编排模型 + 以物体为中心的视觉定位工具空间，三阶段联合训练「推理-动作-观察」；Qwen3-VL-8B 在 Phys-AD 与 HandyVQA 上超过 GPT-4o 与其他 agent 系统。⚠️ 只读摘要，对照的 GPT-4o 是一个较老的基线。
- **[What Transfers to Action](https://huggingface.co/papers/2612.05699)**（10▲）：VLM-VLA-Bench 测与操作相关的 VLM 能力，再用这些 VLM 作骨干训 VLA。**VLM 分数更高时闭环成功率可以更高**，并用干预分析看哪些能力在适配后还留着。⚠️ 摘要用的是「can correspond to」，相关强度要看正文。
- **[Evidential Graph Reasoning for LLM Factuality](https://huggingface.co/papers/2612.06456)**（1▲）：把检索证据拆成知识图谱三元组，用 Dempster-Shafer 显式算每条事实的支持 / 反驳并融合，**证据不足时弃权**；聚合是显式计算，每条事实的贡献可检查。AVeriTeC 与 PubHealth、三个模型上发现一个「retrieval-binding boundary」。⟹ 「把判定从模型生成里拿出来、变成可检查的计算」这一类，且带弃权。

### 机器人

- **[Unlocking Hidden Skills of Generalist Robot Policies](https://huggingface.co/papers/2611.39249)**（0▲，Levine / Darrell）：通才策略常能做出所需动作却不选它。在初始噪声上 steering 只能靠罕见样本碰到；**每个去噪步都推一小下**能直接到达。CDS 从现有训练数据无监督学可复用的方向，不改权重。⟹ 与 11-25 RLVB「照自己的 belief 行行动」、12-05 KARD 同一问题的另一端：能力在、选择不在。
- **[Learning Decomposed Visibility (DiVE)](https://huggingface.co/papers/2611.36923)**（5▲）：分别预测「看能解决的」与「推能解决的」两张可见性图，先选观察还是交互再选具体动作；极端遮挡货架场景占据 IoU +11.3%，每步快 13.2×，真机零样本恢复 79.2%。
- **[StereoViT](https://huggingface.co/papers/2612.07985)**（3▲，Pollefeys 等）：不用 cost volume / 迭代 refinement，单次前向出视差并给操作策略提供可迁移的立体特征；一个 checkpoint 在 KITTI 2012/2015、ETH3D、Middlebury、Spring 上排第一。

### 世界模型、视频与生成

- **[Beyond Pixels](https://huggingface.co/papers/2612.07837)**（0▲）：视频世界模型多用文生视频 VAE 的潜空间，难解释难控制；本篇把显式状态与视频一起用，模块化训练更高效，并用状态空间结构注入 LLM 先验做数据增强（纠正策略偏差、引入新动作），再加双流模型。⟹ 与 12-06 Dynamics-Claw、11-24 前后几篇「状态而非像素」同向。
- **[InterPlay](https://huggingface.co/papers/2612.05419)**（1▲）：免训练，VLM agent 决定场景里哪部分交给物理模拟器、哪部分交给视频模型补全（人体动作、复杂现象、光学效果）。
- **[EventWorld](https://huggingface.co/papers/2612.03691)**（1▲）：只用事件相机预测未来几何；事件在时间上连续，所以训练不需要深度或位姿标签。
- **[BLIP-3D](https://huggingface.co/papers/2612.04855)**（3▲，Salesforce / UW 等）：统一文本 / 图像 / 多视图到 3D；发布 646K 真实资产（Sketchfab 与 Software Heritage，清洗并多粒度标注）+ 482K 合成资产。稠密视觉特征决定几何保真，视觉语言表示改善材质。
- **[Probing Pretrained Image Generators for Universal Vision Tasks](https://huggingface.co/papers/2612.04585)**（1▲，Fei-Fei Li 组）：冻结权重、只调制层输出，16 对演示就让 6 个生成器在 13 个视觉任务上平均从 20% 升到 55%（验证）/ 23% → 57%（测试，17,511 条）。⭐ 分数定义成「0% ＝ 复制输入、100% ＝ 真值」＝ 零基线直接写进计分尺，与 12-06 GRAVITY「不编辑」那行同一思路。
- **[Synthetic Triangulation Matting](https://huggingface.co/papers/2612.02063)**（2▲）：让图像编辑模型生成两张换了背景色的视图来做经典三角抠图；四个合成场景 alpha MAE 0.2023 → 0.0022。
- **[Motion-Language Alignment Without Paired Supervision (KLG)](https://huggingface.co/papers/2612.06960)**（0▲）、**[One2multi Learning](https://huggingface.co/papers/2611.35696)**（0▲）：前者用冻结视频-语言模型 + 骨骼运动学替代动作-文本配对标注；后者从单物体带标签图学多物体场景的分类 / 检测 / 分割，并建基准。

### 数学

- **[AutoformBench](https://huggingface.co/papers/2611.33165)**（6▲，Meta FAIR 等，arXiv 10-04、今天才进桶）：341 个 Lean 4 形式化任务、24 个高等数学来源，懂 Lean 的数学家形式化并审核每条**目标陈述**，证明留给 agent；⭐ 关键在于 agent 拿到非形式证明后**要自己补出缺的定义、中间引理和支撑设施**，而不是在 Mathlib 已备好的环境里证孤立定理。前沿模型的难度边界大体共享，**成功与否更取决于建设支撑理论的能力而非数学领域**。⟹ 正对 11-29 / 12-01 记的那些 Lean 证明宣称：陈述由人审核是这类基准可信的前提，也是黎曼那条最常被追问的环节。
- **[A symplectic genus 2 surface in an exotic CP²#2CP̄²](https://huggingface.co/papers/2612.00541)**（0▲，Baldridge & Kirk）：纯数学短文，接他们 8 月那篇构造（摘要里引的 arXiv:2608.21997 本身不在窗口里）。窗口里出现是因为 HF 策展，与 AI 无关。

## 趋势

1. **agent 自己写、自己读回的那段文本，是本份唯一的主线。** 两篇深读（一篇无攻击者、一篇恶意提供方）加 AgentMixerBench（披露在情境未知时发生），出事的位置都在 harness 的记忆读取 / 选择这一层，修法也都放在那里：按 policy key 过滤、过滤零宽字符、换一个读者。⚠️ 三篇互不引用，归纳是我的。
2. **「写在 prompt 里」与「在执行层强制」的差距第二次有受控数字**（30% / 64% vs 100%），上一次是 11-27 的规则文件 vs 闸门。
3. **按表面特征封堵不够，截断点在模型内部某个可定位的电路**——Kim & Choi 两篇（怀疑电路、气球效应）同一方法、同一结论，但 ⚠️ 同组两篇不算两个独立信号。
4. **零基线 / 「什么都不做」进入计分尺**：Probing Image Generators 把 0% 定义为复制输入，与 12-06 GRAVITY、11-26 Speak When You See It 同族。

## Open Questions

- Ambient Authority 的标签在创建时固定，撤回同意或吊销 key 后已经铸出的 artifact 怎么办？EAL-Bench 的 5.5% 残余正是 revocation 状态错误，两篇合起来这一格仍空着。
- 限域在学过的 key **内部**不管用（Qwen +0.245）。那部分该由谁管——字段级策略写进 prompt（效用差缩到 +0.002）还是输出端检测？
- 异步投毒的「跨模型进化」防御：如果写记忆的模型来自同一个提供方（同家族不同尺寸），闭环是否仍被打断？
- AutoformBench 上「建设支撑理论」的失败，是不是 11-25 RRSI / 12-03 MemRSI 那种「留不住中间产物」的同一问题？

## References

| arXiv | 标题 |
|---|---|
| [2612.07857](https://huggingface.co/papers/2612.07857) | Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents |
| [2612.06851](https://huggingface.co/papers/2612.06851) | Asynchronous Agentic Poisoning |
| [2612.07331](https://huggingface.co/papers/2612.07331) | Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models |
| [2611.02509](https://huggingface.co/papers/2611.02509) | The Balloon Effect: Subliminal Traits Always Slip Through the Channel Left Open |
| [2612.06945](https://huggingface.co/papers/2612.06945) | AgentMixerBench: Characterizing Privacy-Utility Tradeoffs in Open-Ended Multi-Agent Ecosystems |
| [2612.07718](https://huggingface.co/papers/2612.07718) | The Style of Thinking: Linguistic Fingerprints of Reasoning Traces |
| [2612.02298](https://huggingface.co/papers/2612.02298) | WebRelay: Plan-First Synthesis of Verifiable Long-Horizon Tasks for Browser Agents |
| [2612.06478](https://huggingface.co/papers/2612.06478) | O-JAT: Object-centric Reasoning-Action-Observation Joint Agentic Training for Video Understanding |
| [2612.05699](https://huggingface.co/papers/2612.05699) | What Transfers to Action: Linking VLM Capabilities to VLA Performance |
| [2612.06456](https://huggingface.co/papers/2612.06456) | Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples |
| [2611.39249](https://huggingface.co/papers/2611.39249) | Unlocking Hidden Skills of Generalist Robot Policies by Steering Them in the Right Direction |
| [2611.36923](https://huggingface.co/papers/2611.36923) | Learning Decomposed Visibility for Efficient Active Exploration of Cluttered Scenes |
| [2612.07985](https://huggingface.co/papers/2612.07985) | StereoViT: Stereo Vision Transformer for Robust Robot Manipulation |
| [2612.07837](https://huggingface.co/papers/2612.07837) | Beyond Pixels: Grounding Video World Models with State-Centric Information |
| [2612.05419](https://huggingface.co/papers/2612.05419) | InterPlay: Bridging Physical Simulation and Flexible Video Generation |
| [2612.03691](https://huggingface.co/papers/2612.03691) | EventWorld: Forecasting Future Geometry from Events Alone |
| [2612.04855](https://huggingface.co/papers/2612.04855) | BLIP-3D: Fully Open Recipe and Data for Unified Text-to-3D and Image-to-3D Generation |
| [2612.04585](https://huggingface.co/papers/2612.04585) | Probing Pretrained Image Generators for Universal Vision Tasks |
| [2612.02063](https://huggingface.co/papers/2612.02063) | Synthetic Triangulation Matting for Translucent Color-Key Assets |
| [2612.06960](https://huggingface.co/papers/2612.06960) | Motion-Language Alignment Without Paired Motion-Text Supervision |
| [2611.35696](https://huggingface.co/papers/2611.35696) | One2multi Learning |
| [2611.33165](https://huggingface.co/papers/2611.33165) | AutoformBench: A Lean Formalization Benchmark for Advanced Mathematics |
| [2612.00541](https://huggingface.co/papers/2612.00541) | A symplectic genus 2 surface in an exotic CP^2#2CP^2 with simply connected complement |
