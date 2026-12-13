# OpenAI 12-12 数学批次：扩展黎曼猜想、Schanuel 猜想与 abc，及其独立 Lean 复核

**日期：** 2026-12-13
**Tags:** AI 做数学 · 形式化验证 · 证据档位 · 第三方复核
**来源（全部为一手或复核方，均已直接取得）：**
- OpenAI 仓库更新日志 [openai/math history.md](https://github.com/openai/math/blob/main/history.md)（12-12 条目）
- MIT Andrew Sutherland 的复核页 [The extended Riemann hypothesis: verification status](https://math.mit.edu/~drew/erh/)（页面写明 2026-12-12 21:00 UTC 更新、全部检查完成）
- Waterloo Michael Rubinstein 的复核页 [OpenAI's proof of the Extended Riemann Hypothesis](https://www.math.uwaterloo.ca/~mrubinst/openai_erh/)
- 发现线索：量子位首页两篇（[黎曼猜想](https://www.qbitai.com/2026/12/516751.html)、[π 与 e 代数独立](https://www.qbitai.com/2026/12/516837.html)），二者都在 RSS 快照之外

## TL;DR

- 12-12 OpenAI 在 `openai/math` 一次放出 **12 篇手稿**，分三族：
  - **family 382「超越性」8 篇**：算术张量几何、Schanuel 猜想、p-adic Schanuel、奇数 ζ 值代数独立、Mumford–Tate（阿贝尔簇）、Leopoldt 与 Gross–Kuz'min 等；
  - **family 383「丢番图」3 篇**：abc 的显式界、Vojta 截断高度不等式与强 Bombieri–Lang、混合 Shimura 簇上的有效 Zilber–Pink；
  - **family 384** 1 篇：**Dedekind ζ 函数的扩展黎曼猜想（ERH）**，145 页；有理数域情形即 RH。
- **两位外部数学家当天跑完 Lean 复核，全部通过**：1,081 模块 / 199,784 行 Lean；定理只依赖 `propext` / `Classical.choice` / `Quot.sound`；Lean 内核、lean4lean、nanoda、con-ron、con-leche、paranoid kernel 与 `lake comparator` 全部接受。
- 🚨 **两位复核者都写了同一句限定**：Sutherland「The statements checked are those in OpenAI's challenge files; whether they say what the papers claim is a separate question, not settled by these checks」；Rubinstein「It is a separate matter… to read those statements and confirm that they say what the Riemann Hypothesis and its extension say」。⟹ 机器证明的是「挑战文件里那几条 Lean 陈述成立」，不是「论文里的数学主张成立」。
- OpenAI 在日志里点名 12-07 Levent Alpöge（与 Claude）对其中两族问题的结果，明说「We wanted to share our own approach」，量子位转述为「不主张优先权」。

## 1. 这批东西是什么

更新日志把它与 11-24 那批（矩阵乘法指数 9/4、整数乘法、有限 Fourier 变换）接在一起：11-24 发展的「张量的欧氏几何」长成了「算术张量几何」，后者被用来研究超越性。日志自己用了 *Perhaps surprisingly*。

量子位对 ERH 证明路线的转述（我没读 145 页原文，以下只当路线描述）：把 Stepanov 方法和 Bombieri 对有限域曲线的证明思想推广到数域，用「位置化张量」「几何张量泛函」「Dwork 分裂函数」替代 Bombieri 论证里的范德蒙德行列式，反证：若有零点偏离临界线，则素数加权分布出现异常，几何量的上下界矛盾。

π 与 e 那条：Schanuel 猜想成立 ⟹ e 与 π 代数独立，量子位另列推论（四指数猜想及强形式、实指数域一阶理论可判定）。⚠️ 这些推论我只从量子位读到，没打开 Schanuel 那篇 PDF。

## 2. 复核到底查了什么

Sutherland 页（Claude Code 跑，192 核 AMD EPYC 9R45，运行证明代码的步骤都在无网络沙箱里）：

| 检查 | 结果 |
|---|---|
| 沙箱构建解答模块 | 0 errors，源码树构建后未变 |
| 用一份独立的干净 Mathlib 编译 OpenAI 的挑战文件 | 通过；5 个 `sorry` 警告（挑战文件里的陈述本来就是 `sorry` 占位） |
| 证明用的 Mathlib 与干净副本逐字节相同 | 8 个包目录 SAME |
| 每个定理 `#print axioms` | 5/5 只依赖三条标准公理 |
| leanchecker 逐模块重放 | 2008/2008（含同机构建的 abc 的 927 模块） |
| lean4lean 重放 | 2008/2008 |
| export 后 nanoda / con-ron / con-leche / paranoid | 全部 exit 0；⭐ **OpenAI 的配置里 `"enable_nanoda": false`，复核者照样跑了** |
| `lake comparator`（多个外部内核） | "Your solution is okay!" |

Rubinstein 页另起一套（Waterloo 服务器、同样用 Claude Code、1,083 文件），结论相同。

## 3. 我的读法

- **证据档位：** 这是我记录里第三个「RH 已 Lean 形式化并被同两位数学家独立复核」的宣称（前两个是 Alpöge × Claude 那条，见 [[tech-blogs/2026-W48h]]）。档位上它高于 OpenAI 08-01 那批（[[2026-08-03-blog-openai-ten-math-advances]]：无独立评审、无失败分母）——这次有外部复核、公开脚本与哈希。
- **仍缺的一环是陈述忠实度。** 两位复核者都把它划出检查范围。Sutherland 页把 RH 的 Lean 陈述原文贴出来（用 Mathlib 的 `RiemannHypothesis` 类型，注释写「This is the official Millennium Prize Problem as posed by the Clay Mathematics Institute」），所以 RH 这一条可以由任何人对照 Mathlib 定义去读；ERH / Hecke / Artin 那几条用的是挑战文件里新定义的结构（如 `HasArtinEulerFactors`、`RegularOffCriticalLine`），读懂它们需要专家。
- **12 篇里只有 ERH（及同机构建的 abc）有公开的第三方 Lean 复核记录。** Schanuel、Mumford–Tate 等 8 篇，我没找到复核页；不能把 ERH 的复核结果外推到整批。
- **`enable_nanoda: false` 那一行值得记**：被检查方提供的配置关掉了一个独立内核，复核者无视配置照跑。这正是「检查器的配置不能由被检查方决定」的一个具体做法。
- **11-24 → 12-04 → 12-12 三批之间有延续性**（张量几何 → 四维光滑庞加莱 → 超越性/RH），而 [[tech-blogs/2026-W49l]] 记的「OpenAI 证伪四维光滑庞加莱猜想」单源待核实那条，history.md 的 12-04 条目给了出处：family 381 六篇「Exotic four-spheres」，附 Lean 证明「a smooth four-manifold exists which is homeomorphic but not diffeomorphic to the standard four-sphere」。⟹ 那条从「中文单源」升为「有一手出处」，⚠️ 但我没看到它的第三方复核。

## Open Questions

- ERH、Hecke、Artin 的 Lean 陈述是否忠实于标准表述？谁会公开做这一步，多快？
- Schanuel 那篇有没有形式化、有没有人复核？推论（Tarski 问题可判定）是否只依赖 Schanuel 加 Berarducci–Gallinaro 的公理化？
- 数学界对「两家实验室一周内各自给出 RH / abc 证明」的反应，下周会不会出现第一篇人类专家对论证本身（而非 Lean）的评论？
