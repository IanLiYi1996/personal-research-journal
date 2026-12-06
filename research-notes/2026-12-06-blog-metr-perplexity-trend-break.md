# METR：OpenAI 的 perplexity 有趋势断点而 ECI / MCI 没有——一个两因子解释

> **来源**：[METR Research Note — OpenAI perplexity shows a trend break, but we don't see this in agentic capability measures like ECI and MCI](https://metr.org/notes/2026-12-05-possible-explanation-for-trend-break-discrepancies/)（Megan Kinniment · Manish Shetty · Brian Goodrich，2026-12-05）
> **类型**：research note（作者自注：未经完整评审、不代表 METR 整体观点、「done in a scrappy fashion」）
> **接上**：[[research-notes/2026-12-05-blog-anthropic-loss-pacing]]（Anthropic 公开 loss 曲线并论证 loss 不足以作配速度量）· [[tech-blogs/2026-W49b]]（OpenAI 提议以 perplexity 为共享能力阈值）
> **抓取**：2026-12-06 08:2x UTC，curl 直取 HTML

## TL;DR

- 现象：OpenAI 公布的 base-model log-perplexity 在 2025 底 / 2026 初出现明显加速下降，而 Epoch 的 ECI 与 METR 自己的 MCI 两个综合能力指数**没有**同期断点。METR 说这让人担心：「We would like to be able to measure and notice sudden AI R&D acceleration」，而两类度量对「有没有加速」给出不同答案。
- 解释：能力拆成两轴——**within-token strength**（每个 token 的计算质量，代理量＝base-model log-ppl）与 **across-token strength**（用多个输出 token 推理的能力，代理量＝agentic 基准上的平均输出 token 数，作者自称「much shakier」）。
- 拟合：`ECI = α − β·log-ppl + γ·log₁₀(tokens / 3,000)`，三参数、12 个 OpenAI 模型。拟合结果：**log-ppl 每降 0.05 ≈ +10 ECI，typical output tokens 每涨 4.2× ≈ +10 ECI**。
- 读出来的故事（图 1）：o1 起 ECI 增长主要来自 token 那一项，同期 log-ppl 是平台；2025 底起反过来，log-ppl 那一项加速而 token 那一项相对放缓 ⟹ 两项一涨一缓，总 ECI 看起来是平滑的。
- Anthropic：用 Kaplan 前一天公布的 loss 曲线做同样分析，loss 没有 OpenAI 那样明显的断点，两项贡献的相对份额更稳定；但 Anthropic 的 loss 与 token 数相关性更高，拟合参数的相对 95% CI 宽得多，作者只把它当「rough sanity check」。

![图 1：两项 ECI 贡献随时间的分解（OpenAI 模型）](2026-12-06-blog-metr-perplexity-trend-break/fig1-eci-contributions-over-time.png)

> 图 1 我读出的形状（读图，非原文数字）：橙色（log-ppl 那一项）从 GPT-4 1106 到 GPT-5.1 大致停在 124–128，之后升到 GPT-6 Astra 处约 150；蓝色（token 那一项）在 o1 之后撑开到约 20 个 ECI 点，并维持到 Astra。

![图 2：log-ppl 与 typical output tokens 的发布轨迹](2026-12-06-blog-metr-perplexity-trend-break/fig2-logppl-vs-tokens-path.png)

## 检验做了什么

- **打乱输入**：分别打乱 tokens、log-ppl 或两者后重拟合，R² 三种情况都下降；两者都打乱时与公布 ECI 的中位 R² 是 **0.10**。
- **留出**：拟合到 GPT-5.4 为止、预测之后的模型，RMSE **2.7 ECI 点**；同 12 个模型只按发布日期拟直线，RMSE **7.7**。
- **固定 MCI 水平看 token 用量**（附录，TH2 任务、MCI 400）：log-ppl 更低的模型达到同一 MCI 用的 token 更少；而 log-ppl 相近时 token 效率也能明显提升。

## 作者自己划的边界

1. 「typical output tokens」测的是数量不是质量：新模型更省 token，所以这个代理量会**系统性低估新模型**的 across-token 能力。图里 GPT-5 之后 token 数不再明显增长，作者明说不应读成「推理没再变强」。
2. 「这些结果不排除 ECI / MCI 将来出现断点」——当前没断点是两项速率一快一慢的结果，**没有证据说这种抵消会继续**，两项同时加速完全可能。
3. 想要一个「后训练相关能力」的直接度量（对照：预训练侧已有无 CoT 事实回忆 / 推理基准 NCKI、NCRI），目前没有。

## 我的反思

- **与昨天 Kaplan 那篇是同一个结构、不同的方向**。Kaplan 说 loss 看不见 RL（o1/o3 loss 与 GPT-4o 几乎相同而 AECI 差 15–22 点）；METR 这篇说反过来也成立——loss 加速了，但综合能力指数看不出来，因为 RL / 推理那一项同时放缓了。合起来：**单用 loss 配速在两个方向上都会出错**，漏报（RL 带来的提升）和误报（loss 加速但能力没有同比加速）都有。
- **这对 OpenAI 那个提议是一个具体问题**：OpenAI 把 perplexity 定为共享阈值度量（W49b），而它自己的 perplexity 恰是出现断点、却没有在能力指数上兑现的那条曲线。按这篇的模型，若阈值按 perplexity 设，OpenAI 会比按 ECI 更早撞到阈值。⚠️ 这是我的推论，METR 没这么写。
- **「两个度量不一致」本身就是要报的东西**，而这篇的处理方式值得抄：不选哪个对，而是给出一个能同时拟合两者的分解，再用打乱与留出检查它不是过拟合。三参数、12 个点，打乱后 R² 0.10、留出 RMSE 2.7 vs 时间直线 7.7——在样本这么小的情况下这两个检查是必要的最小集。
- ⚠️ **我不接受的部分**：对 Anthropic 那一半，loss 与 token 数高度相关、CI 很宽，作者也说「particularly unconfident」。所以「Anthropic 两项份额更稳定」不能用来对比两家的研发路线。
- 与我的「同一个模型的分数依赖此前不必写的东西」那条线相接：ECI / MCI 允许模型自由使用输出 token，所以它们天然把「推理强度档位」算进能力。按 W34 记的 Qwen3.8 默认 `xhigh` 那个例子，同一模型换推理档位就能在这条 token 轴上移动——这是用 token 数当 across-token 代理的另一个弱点，作者没讨论。

## Open Questions

- OpenAI 是否会回应「perplexity 断点未体现在 ECI」？若阈值按 perplexity，它是否接受更早触发？
- METR 说想要的「后训练相关能力」直接度量，谁会先做出来？它会不会变成下一个被优化的数？
- 若把 Astra 之后的模型（GPT-6.2 已在附录 MCI 图中出现）加进来，留出 RMSE 还能保持 2.7 吗？

## 引用

- METR note（本篇）
- Anthropic, [Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier)（2026-12-04）
- OpenAI, People must remain in control（W49b 已记）
- 本篇未引用新的 arXiv 论文，无入库。
