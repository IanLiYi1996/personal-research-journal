# 博客精读：Inkling——Thinking Machines 的 975B 开放 MoE，沿用 DeepSeek-V3 配方但改了三处

- **Date:** 2026-07-20
- **Tags:** #blog-deep-dive #moe #open-weight-models #architecture #position-encoding #inkling

**原文**：Sebastian Raschka，[Inkling: A New Open-Weight 975B MoE with a Few Surprises](https://sebastianraschka.com/blog/2026/inkling-architecture-benchmark-notes.html)，个人博客，2026-07-16。Raschka 的信息来自 Thinking Machines Lab 07-15 的开源公告、HF 上的模型 config 和 Transformers 实现；**没有 arXiv 论文**。

## 要点

- Inkling 是 Thinking Machines Lab 开源的稀疏 MoE（混合专家）模型：**总参数 975B，每个 token 只激活 41B（4.2%）**，最长支持 100 万 token 上下文。
- 整体是 DeepSeek-V3 式的大 MoE 配方：普通 Transformer 解码器 + GQA（分组查询注意力，多个查询头共享一组 key/value 以省显存），没有用 DeepSeek 的 MLA，也没有混入 Mamba。
- 三处不寻常：每块里加了小卷积；词嵌入之后多一个 RMSNorm；**不用 RoPE**，改用学出来的相对位置偏置。
- 跑分有赢有输：指令遵循和事实问答赢 GLM-5.2，编程和 agent 类基准明显落后（Terminal-Bench 2.1 低约 19 分）。Raschka 评价这份成绩单「诚实得让人耳目一新」。官方的定位是配合自家 Tinker 平台做微调和特化，而不是开箱刷榜。

## 精读：Inkling 架构（Inkling: A New Open-Weight 975B MoE with a Few Surprises，Thinking Machines Lab / Raschka 解读，个人博客）

**一句话**：Thinking Machines Lab 在 DeepSeek-V3 式大 MoE 上加了短卷积、额外的嵌入归一化和学习式相对位置偏置，做出一个 975B 总参数、41B 激活、支持 1M 上下文的开放权重基座；它在部分基准上赢了 GLM-5.2，但编程和 agent 任务明显落后，主打用来微调。

**它要解决什么问题**：开放权重的大 MoE 基本都沿用 DeepSeek-V3 的结构，长上下文则普遍靠 RoPE（旋转位置编码）加频率缩放来外推。Inkling 想要一个适合二次微调、上下文长到 1M 的基座，并试了一种不依赖 RoPE 的位置方案；官方称它比 RoPE「表现更好、对更长序列外推更好」。

**怎么做的**：

1. **整体规格**：66 层解码器，其中 **55 层是局部滑动窗口注意力（窗口 512 个 token），11 层是全局注意力**；全部用普通 GQA，FFN 是标准 MoE。
2. **改动一：小卷积**。在 K/V 投影之后、以及注意力和 MLP 分支的输出上，各加一个卷积核长度为 4 的短卷积。作用是很便宜地把相邻几个 token 的信息混一下，给模型一点「近处的词更相关」的先验。
3. **改动二：嵌入后多一个 RMSNorm**。独立于每块注意力前的 RMSNorm，在 config 和 Transformers 实现里都打开了。
4. **改动三：学习式相对位置偏置，替代 RoPE**。偏置由输入决定、靠训练学出来。在全局层里，它**只作用于前 1024 个 token**，再远就没有位置信号，注意力完全按内容来分配（和 NoPE「不用位置编码」的思路类似）。

![Inkling 架构图与发布时基准对比（Raschka 原文配图）](2026-07-20-blog-inkling-moe/inkling-hero.png)
*这张图看什么：左边是 Raschka 画的单个解码块——注意力前有 K/V 短卷积和「Learned relative-position bias」，注意力和 MoE 后各有一个 kernel 4 的短卷积，底部是额外的 Embedding RMSNorm；MoE 层每个 token 只走 6 个路由专家加 2 个共享专家。右上雷达图里蓝色的 Inkling 在 IFBench、MMMU Pro、AudioMC 上靠外，在 SWE-bench Pro、Terminal Bench 2.1 上靠内。右下三张小图是同一模型按不同推理长度扫出来的曲线：生成 token 越多分数越高，到一定长度后趋平。*

下面是按原文文字描述整理的结构示意（自绘，不是原文图）：

```mermaid
graph TB
    E["Token Embedding"] --> N0["额外 RMSNorm（改动二）"]
    N0 --> L["66 层 decoder<br/>(55 局部滑窗512 + 11 全局)"]
    subgraph 每层
    A["GQA 注意力"] --> C1["kernel-4 卷积（改动一）"]
    C1 --> M["MoE FFN"] --> C2["kernel-4 卷积（改动一）"]
    end
    L --> H["输出头"]
    P["学习式相对位置偏置（改动三）<br/>替代 RoPE；全局层只覆盖前 1024 token"] -.注入.-> A
```

和同类模型比：

| 维度 | Inkling | 对照 |
|---|---|---|
| 总参数 / 激活 | 975B / 41B（4.2%） | Kimi K2.5 1T / 32B（3.2%，更稀疏）；GLM-5.2 744B / 40B |
| 注意力 | 普通 GQA | Nemotron 3 Ultra 是 Mamba-Transformer 混合；DeepSeek 系用 MLA |
| 位置编码 | 学习式、随输入变化的相对位置偏置 | 主流是 RoPE |

**结果**（发布时数字，对比 GLM-5.2）：

| 基准 | Inkling | GLM-5.2 |
|---|---|---|
| IFBench（指令遵循） | **79.8** | 73.3 |
| SimpleQA Verified（事实问答） | **43.9** | 38.1 |
| HLE（高难综合推理，无工具） | 29.7 | **40.1** |
| SWE-Bench Pro Public（真实代码修复） | 54.3 | **62.1** |
| Terminal-Bench 2.1（终端 agent 任务） | 63.8 | **82.7** |

Inkling 在「听指令、答事实」上更好，但在要多步推理和动手写代码的任务上明显落后。Raschka 的对比里还有 Nemotron 3 Ultra、Kimi K2.5、GPT-5.6 Sol、Claude Fable 5。

**要打折扣的地方**：

- 都是发布时的数字，而且混用了官方内部和外部的评测框架。Raschka 提醒小差距不要过度解读。
- 信息是二手的：Raschka 的博客整理自官方公告和代码，没有论文、没有同行评审。
- 「1M 外推比 RoPE 好」目前只是官方说法，还没有独立复现。
- 解码速度未必占优：激活 41B 比 Kimi K2.5 的 32B 大，加上普通 GQA，Raschka 也怀疑原始解码速度不是它的强项。

**对我们有什么用**：

- **长上下文**：它是继 ALiBi、NoPE 之后，又一个在旗舰规模上不用 RoPE 的真实案例。如果「1M 外推更好」被独立验证，会是对「RoPE + 频率缩放」主流路线的一次有力挑战，值得和 [长上下文综述](/research-notes/2026-07-20-llm-long-context.md) 第 1 节（位置编码外推）对照着看。
- **架构**：短卷积管近处、滑窗占 55/66 层、长程靠少量全局层按内容检索。Raschka 推测正是这种偏局部的设计，让学习式位置偏置能用得好。
- **评测**：一个弱项明显的模型照样发布，说明当模型主打「可微调基座」而不是「开箱刷榜」时，刷单一榜单的动机会下降。这和 [长程 agent 整理](/research-notes/2026-07-20-long-horizon-agents.md) 里「agent 框架越强、模型单独的 benchmark 越失真」的观察一致。

## 还没回答的问题

1. 学习式相对位置偏置的「1M 外推更好」能否被独立复现？
2. 4.2% 激活 + 普通 GQA，解码吞吐实际如何？
3. kernel-4 卷积带来的近程偏好，对长程精确检索（大海捞针类）是帮助还是干扰？滑窗为主的设计会不会牺牲跨百万 token 的精确回忆？

## 相关阅读

- 同作者同周另一篇：[推理努力度控制](/research-notes/2026-07-20-blog-reasoning-effort.md)，其中 Inkling 作为「连续调节推理努力」的案例出现。
- [长上下文综述](/research-notes/2026-07-20-llm-long-context.md)（位置编码外推 / 稀疏注意力）。
- 同周 tech-blogs 周报 [`tech-blogs/2026-W30.md`](/tech-blogs/2026-W30.md)；同周 Reddit W30 有 Inkling / Kimi K3 在 r/datascience、r/LocalLLaMA 的讨论。

<details><summary>运行记录（抓取与入库）</summary>

- 本篇是 `tech-blogs/2026-W30.md` 的深读候选。
- 原文页面直接 curl 返回 406（Not Acceptable），经 `r.jina.ai` 取到正文与配图地址；配图 `https://sebastianraschka.com/images/blog/2026/inkling/hero.webp` 下载后转成 PNG（`inkling-hero.png`）。图右下角注明基准数据来自 Thinking Machines 官方公告。
- mermaid 结构图为据文字描述自绘。
- 原文未引用 arXiv 论文，故本篇无新增文献入库。

</details>
