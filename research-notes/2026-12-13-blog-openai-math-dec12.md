# OpenAI 12-12 数学批次：12 篇手稿含扩展黎曼猜想，Lean 证明已被两位数学家独立复核，但「陈述是否忠实」没人查

**日期：** 2026-12-13
**Tags:** AI 做数学 · 形式化验证 · 证据档位 · 第三方复核

**原文：** OpenAI，2026-12-12，仓库更新日志 [openai/math history.md](https://github.com/openai/math/blob/main/history.md)（12-12 条目）。
**复核方：** MIT Andrew Sutherland 的 [The extended Riemann hypothesis: verification status](https://math.mit.edu/~drew/erh/)（页面写明 2026-12-12 21:00 UTC 更新、全部检查完成）；Waterloo Michael Rubinstein 的 [OpenAI's proof of the Extended Riemann Hypothesis](https://www.math.uwaterloo.ca/~mrubinst/openai_erh/)。
**中文转述：** 量子位两篇（[黎曼猜想](https://www.qbitai.com/2026/12/516751.html)、[π 与 e 代数独立](https://www.qbitai.com/2026/12/516837.html)）。

## 先看结论

- **OpenAI 一次放出 12 篇数学手稿，其中一篇声称证明了「扩展黎曼猜想」（ERH）。** ERH 是黎曼猜想对所有数域的推广，有理数域那一种情形就是黎曼猜想本身。
- **两位外部数学家当天把配套的 Lean 证明从头跑了一遍，全部通过。** Lean 是一种让计算机逐步检查数学证明的语言；通过意味着「这段代码里写的定理，机器确认已被证明」。
- **但两位复核者都明确说：他们没查 Lean 里的定理陈述是否等于论文要证的数学命题。** 所以现在能说的是「挑战文件里那几条 Lean 陈述成立」，还不能说「扩展黎曼猜想已被证明」。
- **12 篇里只有 ERH（以及同机构建的 abc 那篇）有公开的第三方复核记录**，其余 10 篇没有找到。

## 一句话

OpenAI 用「算术张量几何」这一新工具写出 12 篇数论手稿，并给扩展黎曼猜想附上 Lean 形式化证明；外部数学家确认证明代码在多个独立检查器上都通过，但「Lean 陈述是否说的就是 ERH」这一步仍然空着。

## 它要解决什么问题

AI 实验室发布的「AI 证明了某个猜想」越来越多，读者很难判断可信度。传统做法是人类专家审稿，要几个月甚至几年。Lean 形式化让机器在几小时内检查证明的每一步，但它只能保证「证明对得上陈述」，管不了「陈述有没有写对」。这一批正好把这两层分得很清楚，是理解 AI 数学成果证据强度的好样本。

## 这批手稿是什么

12 篇手稿分三族（family 是 OpenAI 仓库里的编号）：

| 族 | 篇数 | 内容 |
|---|---|---|
| 382「超越性」 | 8 | 算术张量几何、Schanuel 猜想、p-adic Schanuel、奇数 ζ 值代数独立、Mumford–Tate（阿贝尔簇）、Leopoldt 与 Gross–Kuz'min 等 |
| 383「丢番图」 | 3 | abc 的显式界、Vojta 截断高度不等式与强 Bombieri–Lang、混合 Shimura 簇上的有效 Zilber–Pink |
| 384 | 1 | Dedekind ζ 函数的扩展黎曼猜想（ERH），145 页 |

![图 1：OpenAI ERH 手稿首页（经量子位转载截图）](2026-12-13-blog-openai-math-dec12/erh-abstract.png)
*这张图看什么：手稿摘要只有一句主张——对每个数域 K，ζ_K(s) 在 0 < Re s < 1 内的每个零点实部都是 1/2。这正是复核者说「需要专家对照」的那条陈述。*

**和之前几批的关系。** 更新日志把这批与 11-24 那批（矩阵乘法指数 9/4、整数乘法、有限 Fourier 变换）接在一起：11-24 发展的「张量的欧氏几何」长成了「算术张量几何」，后者被用来研究超越性。日志自己用了 *Perhaps surprisingly* 来形容这个跨越。

![图 2：手稿中「张量几何」的矩阵乘法例子（经量子位转载截图）](2026-12-13-blog-openai-math-dec12/tensor-geometry-example.png)
*这张图看什么：把双线性映射的两个输入和输出放在三角形顶点上，用「共享下标的顶点之间的距离」给张量打分；同一套几何量既能给矩阵乘法下界，也被推广去做数论。*

**ERH 的证明路线（来自量子位转述，我没读 145 页原文，只当路线描述）。** 把 Stepanov 方法和 Bombieri 对有限域曲线的证明思想推广到数域。用「位置化张量」「几何张量泛函」「Dwork 分裂函数」替代 Bombieri 论证里的范德蒙德行列式。然后反证：若有零点偏离临界线，素数加权分布就会出现异常，几何量的上下界互相矛盾。

**π 与 e 那条。** 如果 Schanuel 猜想成立，就能推出 e 与 π 代数独立（不满足任何整系数多项式关系）。量子位另列了推论：四指数猜想及其强形式、实指数域一阶理论可判定。这些推论我只从量子位读到，没打开 Schanuel 那篇 PDF。

**优先权。** OpenAI 在日志里点名 12-07 Levent Alpöge（与 Claude）对其中两族问题的结果，明说「We wanted to share our own approach」，量子位转述为「不主张优先权」。

## 复核到底查了什么

Sutherland 用 Claude Code 在 192 核 AMD EPYC 9R45 上跑，所有运行证明代码的步骤都放在无网络沙箱里。合计 1,081 模块、199,784 行 Lean。

| 检查 | 结果 | 含义 |
|---|---|---|
| 用独立的干净 Mathlib 编译 OpenAI 的挑战文件 | 通过；5 个 `sorry` 警告 | 挑战文件里陈述本来就用 `sorry` 占位，属正常 |
| 每个定理 `#print axioms` | 5/5 只依赖 `propext` / `Classical.choice` / `Quot.sound` | 没有偷偷加额外公理 |
| leanchecker 与 lean4lean 逐模块重放 | 2008/2008（含 abc 的 927 模块） | 两个独立检查器都接受每个模块 |
| 导出后用 nanoda / con-ron / con-leche / paranoid kernel 再查 | 全部通过 | 换几个独立实现的内核，结果一致 |
| `lake comparator` | "Your solution is okay!" | 解答与挑战陈述匹配 |

Rubinstein 在 Waterloo 服务器上另起一套（同样用 Claude Code，1,083 文件），结论相同。

**一个值得记住的细节**：OpenAI 提供的配置里写着 `"enable_nanoda": false`，也就是关掉了一个独立内核；复核者没理会，照样跑了，也通过了。这是「检查器配置不能由被检查方决定」的一个具体做法。

## 要打折扣的地方

- **陈述忠实度没人查。** Sutherland 原话：「The statements checked are those in OpenAI's challenge files; whether they say what the papers claim is a separate question, not settled by these checks」。Rubinstein 原话：「It is a separate matter… to read those statements and confirm that they say what the Riemann Hypothesis and its extension say」。
- **难度因陈述而异。** RH 那一条用的是 Mathlib 现成的 `RiemannHypothesis` 类型（注释写「This is the official Millennium Prize Problem as posed by the Clay Mathematics Institute」），任何人都能对照 Mathlib 定义去读。ERH / Hecke / Artin 那几条用的是挑战文件里新定义的结构（如 `HasArtinEulerFactors`、`RegularOffCriticalLine`），要专家才能判断。
- **不能外推到整批。** Schanuel、Mumford–Tate 等 8 篇我没找到复核页。
- **证明思路部分只有二手转述。** 路线描述和 Schanuel 推论都来自量子位，我没读原文 PDF。

## 对我们有什么用

和 agent 评估直接相关。这批复核把「AI 产出可信度」拆成了可分别验证的两层：证明是否对得上陈述（机器可查、可多实现交叉），陈述是否对得上原意（只能人来读）。做 agent 评估时也一样：检查器跑通了，不等于任务定义写对了；被评方给的检查配置不该直接沿用。

## 待解问题

- ERH、Hecke、Artin 的 Lean 陈述是否忠实于标准表述？谁会公开做这一步，多快？
- Schanuel 那篇有没有形式化、有没有人复核？推论（Tarski 问题可判定）是否只依赖 Schanuel 加 Berarducci–Gallinaro 的公理化？
- 两家实验室一周内各自给出 RH / abc 证明，下周会不会出现第一篇人类专家对论证本身（而非 Lean）的评论？

<details><summary>运行记录（抓取与核验）</summary>

#### 来源取得情况

- 所有一手与复核来源均已直接取得。量子位两篇是发现线索，二者都在 RSS 快照之外。
- 图 1、图 2 取自量子位 [黎曼猜想](https://www.qbitai.com/2026/12/516751.html) 一文中的手稿截图（需带 Referer 才能下载）。

#### Sutherland 页补充检查项

| 检查 | 结果 |
|---|---|
| 沙箱构建解答模块 | 0 errors，源码树构建后未变 |
| 证明用的 Mathlib 与干净副本逐字节相同 | 8 个包目录 SAME |
| export 后 nanoda / con-ron / con-leche / paranoid | 全部 exit 0 |

#### 与本仓库旧记录的对照（原「我的读法」）

- 证据档位：这是我记录里第三个「RH 已 Lean 形式化并被同两位数学家独立复核」的宣称（前两个是 Alpöge × Claude 那条，见 [[tech-blogs/2026-W48h]]）。档位上它高于 OpenAI 08-01 那批（[[2026-08-03-blog-openai-ten-math-advances]]：无独立评审、无失败分母）——这次有外部复核、公开脚本与哈希。
- 11-24 → 12-04 → 12-12 三批有延续性（张量几何 → 四维光滑庞加莱 → 超越性/RH）。[[tech-blogs/2026-W49l]] 记的「OpenAI 证伪四维光滑庞加莱猜想」单源待核实那条，history.md 的 12-04 条目给了出处：family 381 六篇「Exotic four-spheres」，附 Lean 证明「a smooth four-manifold exists which is homeomorphic but not diffeomorphic to the standard four-sphere」。那条因此从「中文单源」升为「有一手出处」，但我没看到它的第三方复核。

</details>
