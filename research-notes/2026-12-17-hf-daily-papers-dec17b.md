# HF 每日论文 · 12 月 17 日下午：反复出现的文档，可以边服务边「学进」模型里

> 本份覆盖 12-17（周四）下午新进 Hugging Face Daily Papers 的 8 篇论文。同日上午那份见 [[2026-12-17-hf-daily-papers-dec17]]。

## 今天看什么

- **同一份文档每次请求都要带上，能不能让模型边答题边把它学进去？** [Online Context Distillation](https://huggingface.co/papers/2612.26372) 在正常推理时顺手拟合一个 LoRA。约 50 次请求后就能把文档从 prompt 里拿掉。64 路并发时，每次请求的 GPU 时间省 27%–47%。**最值得读。**
- **企业 agent 的后训练，预算有限时钱花在哪？** [Apriel Agent Preview](https://huggingface.co/papers/2612.25636)（ServiceNow）用约 1.25 万 H100 小时，把 Gemma 4 26B-A4B 的企业 agent 分数普遍抬高 20–46 分。关键是只挑「模型刚好做不到」的题，再合并几个专家模型。
- **不训练稀疏自编码器，也能给 LLM 内部找到「有名字的方向」。** [Words as Coordinates](https://huggingface.co/papers/2612.09835) 用「把一个词换掉后隐藏状态怎么动」当坐标轴，在重建测试里 600 次比较赢了 581 次。
- **分词器也能端到端训练，而且不用改模型架构。** [Implicit Neural Tokenizers](https://huggingface.co/papers/2612.26601) 用强化学习训练一个可替换原分词器的神经网络，在字符理解、数学和代码上有改进。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [DeFormer: Latent-Based Music Source Separation](https://huggingface.co/papers/2612.27220) | 把音乐分轨从 4 轨扩到 12 轨，比最好的基线高 1.06 dB | 12 |
| 2 | [Implicit Neural Tokenizers](https://huggingface.co/papers/2612.26601) | 用 RL 端到端训练、能直接替换原分词器的神经分词器 | 3 |
| 3 | [NanoRelive: Interactive Video Replay in Real Time](https://huggingface.co/papers/2612.27224) | 视频转成可编辑的高斯场景代理，43 FPS 实时换视角重放 | 2 |
| 4 | [Words as Coordinates](https://huggingface.co/papers/2612.09835) | 用「换词」造出的方向当坐标，零训练替代 SAE | 2 |
| 5 | [Online Context Distillation](https://huggingface.co/papers/2612.26372) | 推理时顺手拟合 LoRA，把常驻文档变成适配器 | 1 |
| 6 | [Fast Weight External Memory](https://huggingface.co/papers/2612.27029) | 给固定窗口 LM 加快权重外部记忆，常数内存回忆被挤出的内容 | 1 |
| 7 | [Apriel Agent Preview](https://huggingface.co/papers/2612.25636) | ServiceNow 的 26B MoE 企业 agent，后训练配方全公开 | 1 |
| 8 | [WebSearchActions](https://huggingface.co/papers/2612.26861) | 收集 794 万个网站自带的站内搜索入口，供 agent 联邦搜索 | 0 |

## 精读 1：在线上下文蒸馏（Online Context Distillation: Learning from a Single Forward Pass，MidbrainAI，1▲）

**一句话**：作者让推理服务在回答带文档的请求时，顺手用同一次前向计算拟合一个 LoRA 适配器。约 50–70 次请求后就能拿掉文档，只靠适配器回答。64 路并发时，每次请求的 GPU 时间省 27%–47%，显存每份文档从约 0.5–1 GiB 降到 80 MiB。

**它要解决什么问题**：很多线上请求都带着同一段固定内容。比如每道数学题前面都是同一组示范解法，或者用户一次性写下的格式要求。作者把这段固定内容叫「文档」。前缀缓存（prefix cache，把文档的 KV 存在显存里复用）能省掉重复计算，但有两个代价：

- 每个生成的 token 仍要在每一层「看」一遍这段前缀；
- 文档一多，缓存装不下就被挤出，下次又要从头算。

上下文蒸馏（context distillation，训练一个小改动，让模型不看文档也能答得像看了文档）能去掉这笔常驻开销。但通常要单独搭训练流水线：收集样本、跑训练、再部署适配器。作者的问题是：**服务本来就在带着文档跑这些请求，能不能就用这些前向计算来学？**

**怎么做的**：

1. **从注意力里「减掉」文档。** 推理时记录每个 query token 的注意力权重。把落在文档 token 上的那部分权重清零，剩下的重新归一化，就近似得到「没有文档时这一层会输出什么」。原输出减去这个近似值，就是适配器要学的修正量。
2. **跨请求累计，再一次性求解。** 每层只累计两个矩阵和（特征的外积、特征与目标的外积），请求本身用完即丢。到检查点时解一个岭回归（ridge regression，加了 L2 正则的线性回归），得到每层注意力输出的线性修正。显存吃紧时可改用秩 256 的低秩版本，逐请求直接更新。
3. **可选：少量「无文档」补测。** 约 10% 的请求额外不带文档跑一遍，直接测真实输入，修正第 1 步近似的误差。用户拿到的仍是带文档的原答案。
4. **自动切换。** 每 10 个请求抽查一次：不带文档时，适配器能否复现刚给出的答案。最近 5 次平均有 90% 以上 token 对得上，就切到只用适配器服务。

![图 1：左边带文档服务、右边只带 query 用适配器服务；下方是每个注意力块里「记录注意力 → 遮掉文档 → 重新归一化 → 累计统计量 → 岭回归」的过程](2026-12-17-hf-daily-papers-dec17b/ocd-fig1-online-serving.png)
*这张图看什么：下方小矩阵里，黄色是落在文档上的注意力，被清零后剩下的绿色部分重新归一化。学习信号全部来自本来就要做的那次前向计算，不需要标注答案。*

**结果**：

| 场景 | 结果 |
|---|---|
| 12 个分类任务，Mistral-7B | 不看文档 66.8%，看文档 79.0%，只靠遮注意力学出的适配器 77.5% |
| GSM8K 连续 250 个请求，单卡串行（第 70 个后切换） | GPU 总时间省 19%（Mistral）和 25%（Qwen）；切换后 10–15 个请求就回本 |
| 同上，切换后准确率 | Mistral 50.0%→48.6%，Qwen 95.1%→87.5% |
| vLLM 64 路并发，单份文档常驻缓存 | 每次请求 GPU 时间省 26.6%（4K 文档）和 46.9%（8K 文档） |
| 文档轮换数从 48 增到 64（超出缓存容量） | 前缀缓存吞吐 951→249 token/s；适配器 1,895→1,803 token/s |
| SQuAD 文章问答，Gemma（token F1） | 不看文章 0.220，适配器 0.252，看文章 0.652 |

这些数字说明三件事。第一，**文档是「示范怎么做」时，适配器能学到大部分效果**：分类任务只差 1–2 个百分点。第二，**省钱主要来自并发和缓存挤出**。单请求串行时两种方式几乎一样快；文档一多装不下缓存，前缀缓存吞吐直接跌到四分之一，适配器几乎不受影响。第三，**文档是「事实」时基本学不到**：SQuAD 上只补回了很小一部分差距。

![图 5：Mistral-7B 在 vLLM、单卡 L40S、64 路并发下，随着轮换的文档数增加，生成吞吐（左）和首 token 延迟（右）](2026-12-17-hf-daily-papers-dec17b/ocd-fig5-engine.png)
*这张图看什么：竖虚线是缓存大约能装下 51 份 4K 文档的位置。蓝线（前缀缓存）越过这条线后吞吐骤降、首 token 延迟从 0.43 秒涨到 8.69 秒；橙线（适配器）几乎是平的。*

**要打折扣的地方**：

- **准确率会掉，且模型间差异大。** 两个模型都满足同样的 90% 切换阈值，Qwen 却掉了 7.6 个点。作者也承认，token 级一致不等于答案一样准。
- **吞吐测试用的是随机初始化的适配器。** 只测了计算开销，没测这些适配器的质量；8K 那组的低秩适配器质量也没测。
- **75%–90% 的节省是推算值。** 它把别人公开的生产缓存命中率（62%、54%）代入自己测的单次成本，不是在真实流量上测的。
- 单作者、单卡 L40S，每个任务的数据抽样只有 1–2 组。

**对我们有什么用**：凡是「固定 system prompt / few-shot 示范 + 大量请求」的 agent 或金融分类服务，都可以评估这条路线。它提醒我们：带示范的任务能学进去，带事实的文档学不进去，后者仍要靠检索或放进上下文。

## 精读 2：Apriel Agent 预览版（Apriel Agent Preview: Efficient Post-Training for Enterprise Agents，ServiceNow，1▲）

**一句话**：ServiceNow 用约 1.25 万 H100 GPU 小时，对 Gemma 4 26B-A4B（总参数 26B、每 token 只激活 4B 的 MoE 模型）做企业 agent 后训练。办法是只挑模型刚好做不到的题、分阶段训练、再合并几个专家模型。8 个企业 agent 基准全部超过底座，多数提高 20–46 分。权重以 MIT 许可开放。

**它要解决什么问题**：企业 agent 要反复调用模型处理客户记录和内部代码。走外部 API 既贵又慢，数据还要出企业边界，所以企业想自己部署小一点的开放权重模型。但 26B 级别的开放模型在综合能力榜上远低于万亿参数模型。企业场景还额外要求：找对记录、遵守业务规则、别动无关数据、出错能恢复、跨系统把后续动作做完。问题是：**算力预算不大时，后训练怎样才能把这些能力补上，又不丢底座原有的多语言、看图等能力？**

**怎么做的**：

1. **只挑「刚好做不到」的题。** 自动出题流水线 AutoSynthData 先分析模型在哪类任务上失败，再生成可程序验证的新任务。目标模型大多失败、强模型大多成功的题才保留。这样既暴露了能力缺口，又有成功的示范轨迹可学。
2. **先打宽基础，再加难题。** 先在广泛的企业任务上做联合 SFT（supervised fine-tuning，有监督微调），再在增量阶段才引入难题。全程混入底座模型自己生成的回答（self-generated replay），用来保住原有能力。
3. **专家各自训练，再合到一起。** 两条路：一是用 RL 训练技术支持、客服两个「老师」，把它们的成功轨迹当 SFT 数据给学生；二是从同一检查点分别 SFT 出「单应用」和「跨应用」两个专家，直接把权重增量相加（task arithmetic，任务算术合并）。
4. **让大模型帮忙挑专家层。** 合并后的模型推理时反复回头检查，故障处理任务常常用完轮数。作者让一个更大的模型去分析 MoE 路由：哪些专家在故障处理里常被调用，哪些在工作流里常被调用。最后每层取 32 个通用模型的专家、96 个工作流专家的专家拼成终版，不再额外训练。

![据原文 Table 9 绘制：6 个企业 agent 基准上，底座 Gemma 4 26B-A4B、Apriel Agent 与参照模型 Qwen 3.8 27B 的得分（三次运行均值）](2026-12-17-hf-daily-papers-dec17b/apriel-table9-bench.png)
*这张图看什么：灰色（底座）到橙色（Apriel）在每个基准上都明显升高。但蓝色的同尺寸 Qwen 3.8 27B 在银行客服、EnterpriseOps 和 DSBench 上仍更高，Apriel 只在 AutomationBench 持平、在 StarShell 大幅领先。*

**结果**：

| 消融 | 关键数字 | 说明什么 |
|---|---|---|
| 难题放在哪个阶段（AutomationBench） | 只放联合 SFT 15.5；联合与增量都放 21.8；只在增量阶段引入 34.0 | 难题晚点给效果翻倍 |
| 技术支持（内部基准） | 底座 58.4，仅 SFT 74.7，RL 老师 80.9，用 RL 老师轨迹做 SFT 78.7 | 老师的收益大部分能靠离线轨迹传下去 |
| 任务算术合并（AutomationBench / EOps / τ³ Banking） | 两个专家最好 34.0 / 58.2 / 38.8，合并后 39.5 / 59.2 / 43.1 | 合并比任一专家都强，不用再训练 |
| 拼专家层（故障处理成功率） | 工作流专家 1.3%，通用模型 37.4%，终版 35.4% | 修好了合并模型的「想太久」问题 |

这些消融比最终分数更有参考价值。它们说明，**同样的数据，给的顺序和合并方式能带来十几到二十个点的差距**，而这些步骤几乎不额外花算力。

![图 5：两个 RL 老师训练过程中的验证分数：(a) 有知识库依据的技术支持任务成功率，(b) 受业务规则约束的客服任务平均奖励](2026-12-17-hf-daily-papers-dec17b/apriel-fig5-rl-teacher.png)
*这张图看什么：技术支持老师经过 100 次 RL 更新，成功率从约 0.44 升到约 0.59；客服老师 60 次更新从约 0.66 升到约 0.74。老师本身还在上升，说明这一步还没练到头。*

**要打折扣的地方**：

- **1.25 万 GPU 小时不含数据生成、验证和开发实验。** 自动出题要大量调用强模型和跑环境，真实总成本明显更高。
- **同尺寸对手并不总输。** Qwen 3.8 27B 在 8 个基准中有 5 个更高。摘要里「超过同尺寸模型」指的是 Inkling 2 Mini，不是 Qwen。
- **部分基准是内部的。** 技术支持 QA 是内部基准；保持原有能力的对照结果只在附录，正文只说「整体保持、个别有波动」。
- 作者自述模型在长轨迹里不能始终遵守明确约束。

**对我们有什么用**：做行业 agent（包括金融客服、合规流程）时，这份配方可以直接借鉴三点：按「目标做不到、强模型做得到」筛题；难题放到增量阶段；专家分开训练再合并。合并 MoE 专家时按路由频率挑专家，也是一个便宜的修补手段。

## 其余论文

### LLM 内部机制与记忆

- **[Words as Coordinates](https://huggingface.co/papers/2612.09835)**（单作者）：把自然文本里的一个词换成另一个词，记录各层隐藏状态的变化方向。这些方向能推广到没出现过该词的句子，还能因果地改变预测。作者用它们组成一套「有名字的坐标系」（CLB），替代先训练、再请 LLM 打标签的稀疏自编码器（SAE，sparse autoencoder，把激活拆成稀疏可解释特征的模型）。在 GPT-2、Gemma-2-2B、Llama-3.1-8B 上，与 20 个公开 SAE 检查点比较，600 次重建和语言建模比较赢 581 次，所用语料只有 Gemma Scope 的 0.003%。做可解释性的值得一看，但「完胜」类结论需要看独立复现。
- **[Fast Weight External Memory](https://huggingface.co/papers/2612.27029)**（MIT）：给固定窗口的预训练模型外挂一个「快权重」记忆（fast weight，推理时由输入直接写入的一组权重），让被挤出窗口的信息还能被想起来。推理时不需要梯度，内存占用恒定。摘要没有给具体数字，代码和权重已开源。
- **[Implicit Neural Tokenizers](https://huggingface.co/papers/2612.26601)**：用一个神经网络近似原来的子词分词器，并用语言建模损失作为 RL 奖励端到端训练它。好处是不用像 H-Net 那样换架构，现有 LLM 可直接替换分词器。当原分词器不适合某个领域时，字符理解、长上下文、数学和代码任务都有改进；再加一个压缩奖励，可以兼顾效率。

### Agent 与搜索

- **[WebSearchActions](https://huggingface.co/papers/2612.26861)**：很多网站在 schema.org 标记里声明了自己的站内搜索 URL 模板。作者从 Web Data Commons 收集到 671 万个域名上的 794 万个入口，其中 13 万个能用。站内搜索的前 10 条结果平均有 64% 在 Brave 的限定站点搜索里找不到，说明通用搜索漏掉不少。配套的「选哪个站来搜」基准上，LLM 重排 nDCG@10（前 10 条排序质量，1 为满分）0.669，BM25 只有 0.276。做 agent 检索的可以把它当成新的工具来源。

### 视觉与音频

- **[DeFormer](https://huggingface.co/papers/2612.27220)**（Meta）：把音乐分轨从惯例的 4 轨（鼓、贝斯、人声、其他）扩到 12 个乐器组。12 个目标的平均 cSDR（分离质量，越高越好）6.59 dB，比同条件重训的最好基线高 1.06 dB；有音乐制作背景的专家主观评测里，串音也更少。
- **[NanoRelive](https://huggingface.co/papers/2612.27224)**：把拍好的视频存成可编辑的高斯场景代理加少量场景 token，用户换视角、回看、改物体后，只需一步细化就能出画面。新视角合成 43 FPS，渲染吞吐是 InSpatio 1.5 的 20.9 倍，峰值显存少 43%。

## 本期观察

**「把上下文变成权重」有了更工程化的版本。** Online Context Distillation 把上下文蒸馏塞进推理服务本身，不再需要单独的训练流水线。Fast Weight External Memory 走的是另一条路：推理时直接把信息写进快权重。两篇都在回答同一个问题：反复用到或已经挤出窗口的上下文，能不能不再占 KV 缓存。前者还给出了一个有用的边界：示范类内容学得进，事实类内容学不进。

**后训练的经验正在从「加数据」转向「排顺序、做合并」。** Apriel 的几个消融里，最大的提升来自难题放在哪个阶段（15.5 到 34.0）、专家怎样合并（合并比两个专家都高），而不是更多数据。它还用一个更大的模型去读 MoE 路由统计、挑专家层，这是「让模型参与造模型」的一个具体例子。

**今天下午的论文很少。** 只有 8 篇，大多是单作者或小团队的工作，▲ 普遍只有 0–3。DeFormer 因为是 Meta 出品、代码开源，拿到了 12▲。

## 留给后续的问题

1. Online Context Distillation 在多文档同时学习、文档内容会更新的场景下，适配器会不会互相干扰或遗忘？作者把这列为未来工作。
2. Apriel 的「挑刚好做不到的题」如果算上数据生成成本，总算力和直接用大模型蒸馏相比哪个划算？
3. Words as Coordinates 的「词方向」能否覆盖不对应单个词的概念（比如语气、推理步骤）？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.27220](https://huggingface.co/papers/2612.27220) | DeFormer: Latent-Based Music Source Separation Beyond Four Stems |
| [2612.26601](https://huggingface.co/papers/2612.26601) | Implicit Neural Tokenizers |
| [2612.27224](https://huggingface.co/papers/2612.27224) | NanoRelive: Interactive Video Replay in Real Time |
| [2612.09835](https://huggingface.co/papers/2612.09835) | Words as Coordinates: Replacing Sparse Autoencoders with Counterfactual Lexical Bases |
| [2612.26372](https://huggingface.co/papers/2612.26372) | Online Context Distillation: Learning from a Single Forward Pass |
| [2612.27029](https://huggingface.co/papers/2612.27029) | Fast Weight External Memory |
| [2612.25636](https://huggingface.co/papers/2612.25636) | Apriel Agent Preview: Efficient Post-Training for Enterprise Agents |
| [2612.26861](https://huggingface.co/papers/2612.26861) | WebSearchActions: Harnessing Site Search Endpoints for Agentic and Federated Search |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-17 17:41 UTC（`date -u`）；`runlog check` 为 `RUNLOG OK`，早班已跑（`2026-12-17-hf-daily-papers-dec17.md`），本份按当日第二份加后缀 `b`。
- 抓取目录 `hf88/`（先在 `/tmp/hf88`，结束后复制到 `~/fetch-cache/hf88`）；基线为早班快照 `hf87`（12-17 07:58）。

#### 桶读数

| 桶 | hf87（早班） | hf88（本次） | 新增 |
|---|---|---|---|
| 12-11（周五） | 50 | 50 | 0 |
| 12-14（周一） | 48 | 48 | 0 |
| 12-15（周二） | 48 | 48 | 0 |
| 12-16（周三） | 39 | 39 | 0 |
| 12-17（周四） | 28 | **36** | **8** |
| 12-18 | — | 非列表（API 报 date 超上限） | — |

#### 抓取前的预测（`hf88/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-17 桶 | 点 42，[30,60] | 36 | 成立 |
| 12-16 桶 | +0–3 | +0 | 成立 |
| 12-15 / 12-14 / 12-11 桶 | +0–1 | +0 | 成立 |
| 12-18 桶 | 非列表或空 | 非列表 | 成立 |
| A | 点 15，[3,35] | 8 | 成立 |
| 消失 | 0–3 | 0 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf87` 新出现的 id | 8 |
| B | A 中没被任何 HF digest 引用过的 id（`grep -rl` 全部 `*hf-daily*`） | 8 |
| B − A / A − B | | 0 / 0 |

全部 8 篇写入总览表与参考文献。

#### 全文与配图

- Online Context Distillation（2612.26372）：HF `.md` 正常（112,169 字节）。Table 2–4 数字从 arXiv HTML（保留 MathML `alttext`）逐格核对。图为 `<object data>` 引用的 SVG：`2612.26372v1/online-serving.svg`（图 1）、`fig_engine.svg`（图 5），cairosvg 转 PNG（宽 1400，白底）。
- Apriel Agent Preview（2612.25636）：HF `.md` 正常（121,421 字节）。Table 3/4/6/7/9 从 arXiv HTML 核对。HTML 里只有一张可下载图 `2612.25636v1/rl_teacher_validation-v2.svg`（图 5），转 PNG；另据 Table 9 用 matplotlib 绘柱状图（脚本 `hf88/plot_table9.py`）。
- 其余 6 篇只依据 HF API 摘要写作；Implicit Neural Tokenizers 的 API 无机构字段，正文不写机构。

---

**落盘核验（照抄脚本输出）**：① ids cited 8 not in window [] （checked 12-17 17:46 UTC vs snapshot hf88 6 buckets）· ② References label↔title mismatches 0 · ③ figs referenced 4 unresolved [] unreferenced [] · ④ table rows 8 upvote mismatches [] · ⑤ 不在 bib 0 []（初次 1 条 2612.26861，因入库尚未跑完；跑完后复核为 0）。入库 8/8（3659 → 3667，逐 id 后台，0 重试）。

</details>
