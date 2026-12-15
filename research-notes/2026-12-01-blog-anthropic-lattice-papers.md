# Anthropic 的四篇格密码论文：量子攻击理论上成立、实际跑不动，证明全部过了 Lean

- **日期**：2026-12-01
- **Tags**: #crypto #post-quantum #formal-verification #AI-for-math #evidence-grade
- **原文**：Anthropic，[anthropics/formal-math — lattices/README](https://github.com/anthropics/formal-math/tree/main/lattices)（GitHub 仓库说明，2026-12-01 读取）
- **解读来源**：[Cloudflare — Post-quantum cryptography is still safe](https://blog.cloudflare.com/pq-is-still-safe/)（12-01）· [量子位 — 密码学突发大地震！Claude内部模型连发4篇论文，385个定理全部通过Lean验证](https://www.qbitai.com/2026/12/514115.html)（12-01）
- **没读到的**：Anthropic 自己的公告页（当时还没上线）、四篇 PDF 本身、仓库里的 `docs/departures.md`。

## 先说结论

- **被攻击的是后量子密码用的「结构格」，不是 RSA/ECC。** 具体是 Module-LWE / Module-SIS / Ring-LWE / NTRU 背后的最短向量问题（SVP）。ML-KEM、ML-DSA 这两个新标准就建立在这类问题上。
- **攻击只在理论上快，实际比现有方法还慢。** 这是一个量子「准多项式」算法（比指数快、比多项式慢），但常数大到论文自己叫它 "Galactic"（只在天文级规模才占优的算法）。Cloudflare 估算：攻 ML-DSA 要 2^x 步、x 大于一千，而它的设计安全级只是 2^128。
- **证明的可信度很高。** 四篇论文共 385 条 Lean 定理（132 条主定理 + 190 条中间结论 + 63 条关于机器模型的定理），连被引用的前人结果也一起形式化了。
- **但 Lean 不担保「证的就是论文说的那件事」。** 仓库自己写明：陈述是否忠实于论文，由读者判断，目前只有「AI 读者」比对过。

## 一句话

Anthropic 用内部模型写了四篇格密码论文，并把全部证明形式化进 Lean（一种由机器逐步检查证明的语言），结论是：结构格存在一个理论上的量子攻击，但实际代价远高于标准的安全目标，同时另外三篇反而加固了格密码的理论基础。

## 它要解决什么问题

后量子密码（能抵抗量子计算机的加密）目前押注在「格」问题上。如果格问题存在快速的量子算法，ML-KEM 和 ML-DSA 就不安全了。此前网上流传「AI 已攻破公钥加密」，但没有一手材料。

这组论文给出了两类回答。一是「攻」：结构格上到底有没有比指数更快的量子算法。二是「立」：最坏情形下的格难题，能不能更紧地归约到 LWE / SIS（LWE＝带噪声的线性方程求解，SIS＝找短的整数解，二者是格密码的标准难题）。

## 怎么做的

**四篇论文**（README 原表；「主陈述」指论文正文中带编号的定理）：

| # | 题目 | 主陈述 | 其余 |
|---|---|---|---|
| 1 | Galactic quasi-polynomial quantum algorithms for integral and module lattices | 81 | 104 |
| 2 | Approximate search SVP reduces to SIS and SIVP and, quantumly, to LWE and GapSVP | 24 | 35 |
| 3 | A converse of the dual attack, and a quantum equivalence of SIVP and LWE at small noise rates | 19 | 35 |
| 4 | Public-key encryption from GapSVP within Õ(n), classically: an adaptive reduction to decision LWE in dimension kn with exponential modulus | 8 | 16 |

第 1 篇是攻击。第 2–4 篇给出更紧的归约：近似 SVP 归约到 SIS/LWE、对偶攻击的逆命题、以及只用经典自适应归约就能从 GapSVP 构造公钥加密。Cloudflare 把这几篇概括为「better foundations for the LWE and SIS problems」。

**形式化的做法**：

1. 所有主定理按论文编号写在 `PaperDefs/` 里。README 原话是「assume no conjecture and no published theorem」，被引用的前人结果也连证明一起形式化。
2. 算法写成一台「量子 word-RAM」上的程序。这台机器用约 1,000 行 Lean 定义，时间复杂度就是机器的步数。另有 63 条定理证明它与 P / BPP / PSPACE / BQP 的标准定义一致。
3. 用 Comparator 检查：它在 Lean 内核和独立内核 `nanoda` 上各重放一遍证明。用到的公理只有 `propext / Classical.choice / Quot.sound` 三条标准公理。

![图 1：每篇论文的形式化陈述数，以及攻击代价与安全目标的对比](2026-12-01-blog-anthropic-lattice-papers/fig1-statements-and-cost.png)
*这张图看什么：左边，第 1 篇（攻击）占了一大半形式化工作量（81+104 条）；右边，按论文估计攻 ML-DSA 要 2^1000 量级以上，远高于 2^128 的安全目标，所以攻击没有实际威胁。据 README 与 Cloudflare 原文数字绘制，右图 x>1000 按 1000 画。*

## 结果

| 问题 | 答案 | 来源 |
|---|---|---|
| 打到的是什么 | 结构格上的 SVP，不是 RSA/ECC | README |
| 直接实现要多少量子比特 | 至少数十亿个逻辑 qubit | Cloudflare |
| 攻 ML-DSA 的代价 | 2^x，x 大于一千，比已知最好的经典攻击慢几个数量级 | Cloudflare |
| 安全等级越高时 | 攻击不再是准多项式，而是指数级 | Cloudflare |
| 形式化规模 | 132 + 190 + 63 ＝ 385 条定理 | README，与量子位报道一致 |

这些数字说明：攻击在数学上是新结果，但对已部署的 ML-KEM / ML-DSA 不构成威胁。Cloudflare 的结论是这些结果「don't indicate a fundamental flaw in ML-KEM or ML-DSA」，并指出「quantum computers are far more likely to break elliptic curves and RSA before lattices」。换句话说，「AI 攻破公钥加密」的传闻把威胁顺序弄反了。

## 要打折扣的地方

- **陈述是否忠实，没有机器担保。** README 原文：「That the statements say what the papers say is for the reader to judge; AI readers have compared them with the text.」Lean 只保证「这些陈述被证明了」。
- **程序和论文的算法不完全一样。** 论文引用子程序却没给出时，仓库用了自己的实现；差异列在 `docs/departures.md`，我没读。
- **有少量内容没形式化。** 两条 remark 未形式化；论文 4 的 Remark 7.17 依赖一个开放问题（论文里也是如此）。
- **复杂度与论文略有出入。** README：「Running times count steps of the machine, so some bounds differ from the printed ones by logarithmic factors」，即个别界相差一个对数因子。
- **定性有分歧。** 量子位认为「结构格的长期信任出现裂痕」，Cloudflare 认为没有根本缺陷。我没有独立密码学家的意见可以裁决。

## 对我们有什么用

这是「AI 做数学」里证据最强的一类：时间复杂度按机器步数算，堵住了「在复杂度上做手脚」的空间。读这类成果时，应该把可信度分三层报：

1. 「这 322 条主定理和细节陈述在给定定义下成立」：机器检查过，可信度最高。
2. 「它们就是论文声称的结果」：只有 AI 比对过，需要人工复核。
3. 「这对已部署的 ML-KEM / ML-DSA 意味着什么」：要靠 Cloudflare 这类专家解读，和 Lean 无关。

## 还没回答的问题

1. Anthropic 的公告页上线后，会怎么描述内部研究版模型和人的分工？
2. `docs/departures.md` 里「Lean 陈述比论文弱」的地方，有没有落在第 1 篇的主结果上？
3. 有没有审阅团队之外的密码学家，对「结构格的长期信任」给出判断？

<details><summary>运行记录（抓取与核验）</summary>

#### 来源读取

- 一手来源 README 读取于 2026-12-01 08:4x UTC，经 GitHub API 与 raw README。
- Cloudflare 文章时间 12-01 01:04；量子位 12-01 04:01。
- Anthropic 公告页未读到：`anthropic.com` sitemap 本窗口 News 0 条、Research 只有 relastmod，公告尚未进 sitemap。

#### 与此前线索的对照（原文保留）

- W48d 记 Nature 那条「AI 已破解公钥加密」传闻（证据最低档）；W49 记 Aaronson「确有即将公布的**理论**密码分析成果、不立即危及部署」。Aaronson 那句的两个限定（理论的 / 不立即危及部署）被一手材料证实；传闻里「RSA/ECC」那部分是错的。
- 这是 Anthropic 本年第二个密码学成果（W31d 记 HAWK 有效密钥减半）。
- README 的信任边界与 09-10 记 Navier–Stokes 时写的「Lean 检查不了形式陈述与 Clay C/D 的对应」是同一个缺口。
- README 列出的信任清单：陈述与它们用到的定义（`CryptoDefs/`、`PaperDefs/`、`PaperDetails/`、`ConsistencyDefs/`、Mathlib）、`Challenge/`、配置文件、检查器；对「显式程序确实执行了论文里印的算法」那一行，还要信 `proof/` 里的陈述。

#### 未核实、不进正文的说法（仅单中文源）

- 量子位称草案 11-16 已秘密交给密码学家团队审阅，并有「国际密码学家联盟联合声明」建议用最高安全等级与混合方案；一手材料里都没见到。
- 量子位另称 Dario 同时发了「我们必须放慢脚步 Part 2」并宣布下一代预训练推迟至少 6 周；Anthropic sitemap 本窗口 News 0 条，无法核实，不引用。
- 原 Open Question：HAWK 那次给了 60h vs 两年的人机分工对照，这次是否有类似数据。

#### 改写补图

- 图 1 由 matplotlib 据 README 表格（81/104、24/35、19/35、8/16）与 Cloudflare 文中 2^128、x>1000 绘制；Cloudflare 原文只有题图，无可用数据图。

</details>
