# METR：OpenAI 的 perplexity 突然加速，能力指数却没跟上——用两个因子解释

> **原文**：[METR Research Note — OpenAI perplexity shows a trend break, but we don't see this in agentic capability measures like ECI and MCI](https://metr.org/notes/2026-12-05-possible-explanation-for-trend-break-discrepancies/)，Megan Kinniment · Manish Shetty · Brian Goodrich，2026-12-05
> **类型**：research note（作者自注：未经完整评审，不代表 METR 整体观点，「done in a scrappy fashion」）
> **背景**：[[research-notes/2026-12-05-blog-anthropic-loss-pacing]]（Anthropic 公开 loss 曲线，论证 loss 不足以作配速度量）· [[tech-blogs/2026-W49b]]（OpenAI 提议以 perplexity 作为共享能力阈值）

## 先说结论

- **现象**：OpenAI 公布的 base-model log-perplexity（基座模型对文本的预测误差，越低越好）在 2025 年底到 2026 年初明显加速下降，但 Epoch 的 ECI 和 METR 的 MCI 两个综合能力指数**同期没有断点**。
- **解释**：把能力拆成两项：每个 token 算得多好（用 log-ppl 代表），和能用多少 token 推理（用平均输出 token 数代表）。o1 之后能力增长主要来自第二项；2025 年底起反过来，第一项加速、第二项放缓。两项一快一慢，加起来的能力指数就显得平滑。
- **拟合质量**：三个参数、12 个 OpenAI 模型，留出预测误差 2.7 个 ECI 点，只按发布日期拟直线是 7.7。
- **含义**：单用 loss 配速在两个方向上都会出错：既会漏报 RL 带来的能力，也会在 loss 加速、能力没同步加速时误报。作者明说，当前的抵消不保证会继续。

---

## 精读：perplexity 断点与能力指数的分歧（METR，2026-12-05）

**一句话**：METR 用「每 token 质量 + 推理 token 数」两因子模型拟合 OpenAI 12 个模型的 ECI，解释了为什么 perplexity 出现加速而能力指数没有：推理 token 那一项同时放缓，两者抵消了。

**它要解决什么问题**：METR 说「We would like to be able to measure and notice sudden AI R&D acceleration」。可现在两类度量给出相反答案：perplexity 说加速了，ECI / MCI 说没有。如果要用某个度量给前沿配速或预警，必须先弄清哪个可信、为什么不一致。

**怎么做的**：

1. **把能力拆成两轴**：
   - **within-token strength**（单个 token 的计算质量），代理量是 base-model log-ppl。
   - **across-token strength**（用多个输出 token 推理的能力），代理量是 agentic 基准上的平均输出 token 数。作者自称这个代理「much shakier」。
2. **拟合一个三参数模型**：`ECI = α − β·log-ppl + γ·log₁₀(tokens / 3,000)`，用 12 个 OpenAI 模型。结果：**log-ppl 每降 0.05，约等于 ECI +10；typical output tokens 每涨 4.2 倍，也约等于 ECI +10**。
3. **把 ECI 拆成两项贡献，按时间画出来**（图 1），看哪一项在什么时期驱动增长。
4. **检查是否过拟合**：打乱输入、留出预测、固定能力水平比较 token 用量（见「结果」）。

![图 1：两项 ECI 贡献随时间的分解（OpenAI 模型）](2026-12-06-blog-metr-perplexity-trend-break/fig1-eci-contributions-over-time.png)
*这张图看什么：橙色是 log-ppl 那一项的贡献，从 GPT-4 1106 到 GPT-5.1 大致停在 124–128，之后升到 GPT-6 Astra 处约 150；蓝色是 token 那一项，在 o1 之后撑开到约 20 个 ECI 点并维持到 Astra。两段时期由不同的项驱动。（图源：METR 原文；具体读数是我读图得到的，非原文数字）*

![图 2：OpenAI 模型在 log-ppl 与输出 token 数上的发布轨迹](2026-12-06-blog-metr-perplexity-trend-break/fig2-logppl-vs-tokens-path.png)
*这张图看什么：横轴是 log-ppl（向右越低越好），纵轴是典型输出 token 数（对数刻度）。轨迹先向右（GPT-3.5 到 GPT-4 系列 perplexity 改善），再向上（o1 到 GPT-5.x，token 数从约 1 万涨到约 10 万），最后又向右（GPT-5.5 到 GPT-6 Astra，perplexity 大幅改善而 token 数回落）。（图源：METR 原文）*

**结果**：

| 检查 | 结果 | 说明什么 |
|---|---|---|
| 打乱 tokens、log-ppl 或两者后重拟合 | R² 三种情况都下降；两者都打乱时中位 R² 为 **0.10** | 拟合依赖真实的两个输入，不是凑出来的 |
| 拟合到 GPT-5.4 为止，预测之后的模型 | RMSE **2.7** ECI 点 | 对没见过的新模型也预测得准 |
| 对照：只按发布日期拟直线 | RMSE **7.7** | 两因子模型比「随时间线性涨」好近三倍 |
| 固定 MCI 400（附录，TH2 任务）看 token 用量 | log-ppl 更低的模型用更少 token 达到同一 MCI；log-ppl 相近时 token 效率也能明显提升 | 两轴确实都在起作用 |

三个参数、12 个点，样本很小，所以打乱和留出这两个检查是最低限度的必要证据，这篇都做了。

**Anthropic 那一半**：作者用 Kaplan 前一天公布的 loss 曲线做了同样分析。Anthropic 的 loss 没有 OpenAI 那样明显的断点，两项贡献的相对份额更稳定。但 Anthropic 的 loss 与 token 数相关性更高，拟合参数的相对 95% 置信区间宽得多，作者只把它当「rough sanity check」，并说「particularly unconfident」。

**要打折扣的地方**：

- 「typical output tokens」测的是数量不是质量。新模型更省 token，这个代理量会**系统性低估新模型**的推理能力。图中 GPT-5 之后 token 数不再明显增长，作者明说不应读成「推理没再变强」。
- 作者说这些结果「不排除 ECI / MCI 将来出现断点」。当前没断点是两项一快一慢的结果，**没有证据说这种抵消会继续**，两项同时加速完全可能。
- 想要一个「后训练相关能力」的直接度量（预训练侧已有无 CoT 的事实回忆 / 推理基准 NCKI、NCRI），目前没有。
- Anthropic 那部分置信区间很宽，「Anthropic 两项份额更稳定」不能用来比较两家的研发路线。
- 还有一个作者没讨论的弱点：ECI / MCI 允许模型自由使用输出 token，同一个模型换推理强度档位，就能在 token 轴上移动。用 token 数当推理能力的代理，会把「推理档位设置」也算进能力。

**对我们有什么用**：当两个度量不一致时，这篇的处理方式值得照搬：不去判哪个对，而是找一个能同时拟合两者的分解，再用打乱和留出检查它不是过拟合。评估 agent 或模型时，如果离线分数和线上表现走势不同，可以用同样的思路拆因子。

---

## 我的看法

- **和 Kaplan 那篇是同一结构、反方向。** Kaplan 说 loss 看不见 RL（o1/o3 的 loss 与 GPT-4o 几乎相同，AECI 却高 15–22 点）；METR 说反过来也成立：loss 加速了，综合能力指数看不出来，因为推理那一项同时放缓。
- **对 OpenAI 的提议是个具体问题。** OpenAI 提议把 perplexity 作为共享阈值，而它自己的 perplexity 恰好是出现断点、却没在能力指数上兑现的那条曲线。按这篇的模型，若阈值按 perplexity 设，OpenAI 会比按 ECI 更早撞到阈值。这是我的推论，METR 没这么写。

## 还没回答的问题

- OpenAI 会不会回应「perplexity 断点没有体现在 ECI 上」？若阈值按 perplexity 设，它是否接受更早触发？
- METR 想要的「后训练相关能力」直接度量，谁会先做出来？它会不会变成下一个被优化的数？
- 把 Astra 之后的模型（GPT-6.2 已出现在附录的 MCI 图中）加进来，留出 RMSE 还能保持 2.7 吗？

## 引用

- METR note（本篇）：https://metr.org/notes/2026-12-05-possible-explanation-for-trend-break-discrepancies/
- Anthropic, [Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier)（2026-12-04）
- OpenAI, People must remain in control（W49b 已记）
- 本篇未引用新的 arXiv 论文，无入库。

<details><summary>运行记录（抓取与核验）</summary>

#### 抓取

- 2026-12-06 08:2x UTC，curl 直取 HTML；图 1、图 2 为原文配图。

#### 与本仓库其他笔记的关联（原「我的反思」中的连环引用，移到此处）

- 和「同一个模型的分数依赖此前不必写的东西」那条线相接：按 W34 记的 Qwen3.8 默认 `xhigh` 那个例子，同一模型换推理档位就能在 token 轴上移动。

</details>
