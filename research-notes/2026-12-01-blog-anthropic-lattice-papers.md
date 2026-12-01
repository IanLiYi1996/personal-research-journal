# Anthropic 的四篇格密码论文：一个「渐近成立、实际跑不动」的量子攻击，与它的 Lean 证据

- **日期**：2026-12-01
- **Tags**: #crypto #post-quantum #formal-verification #AI-for-math #evidence-grade
- **一手来源**：[anthropics/formal-math — lattices/README](https://github.com/anthropics/formal-math/tree/main/lattices)（读取 2026-12-01 08:4x UTC，经 GitHub API 与 raw README）
- **二手来源**：[Cloudflare — Post-quantum cryptography is still safe](https://blog.cloudflare.com/pq-is-still-safe/)（12-01 01:04）· [量子位 — 密码学突发大地震！Claude内部模型连发4篇论文，385个定理全部通过Lean验证](https://www.qbitai.com/2026/12/514115.html)（12-01 04:01）
- ⚠️ **没读到的**：Anthropic 自己的公告页（`anthropic.com` sitemap 本窗口 News 0 条、Research 只有 relastmod，公告尚未进 sitemap）；四篇 PDF 本身；`docs/departures.md`。

## TL;DR

- 这是 W48d 起追的「AI 攻破公钥加密」传闻的下文，而结论与传闻方向相反：**被打到的是后量子的结构格（Module-LWE / Module-SIS / Ring-LWE / NTRU 上的 SVP），不是 RSA/ECC；攻击是量子准多项式算法，常数大到论文自己叫它 "Galactic"**。
- Cloudflare 的读数：直接实现要**至少数十亿个逻辑 qubit**；按论文估计，攻 ML-DSA 的实际复杂度是 **2^x、x 大于一千**，而目标安全级是 2^128 ⟹ **比已知最好的经典攻击还慢几个数量级**；随安全等级上升它甚至不是准多项式而是指数的。
- 证据形态是我这条「AI 做数学」线上最强的一档：四篇论文、**132 条主定理 + 190 条中间结论 + 63 条机器定义的定理 ＝ 385**（与量子位的「385 个定理」对上），**被引的前人结果也一并形式化**（「assume no conjecture and no published theorem」），算法是一台约 1,000 行定义的量子 word-RAM 上的程序、时间按步数计；Comparator 在 Lean 内核与独立内核 `nanoda` 上重放，公理只有 `propext / Classical.choice / Quot.sound`。
- ⚠️ 但 README 自己写明了信任边界：**「That the statements say what the papers say is for the reader to judge; AI readers have compared them with the text.」** ⟹ Lean 担保的是「这些陈述被证明了」，不担保「这些陈述就是论文与密码学界关心的那个命题」。这与我 09-10 记 Navier–Stokes 时写的「Lean 检查不了形式陈述与 Clay C/D 的对应」是同一个缺口。

## 四篇论文（README 表）

| # | 题目 | 主陈述 | 其余 |
|---|---|---|---|
| 1 | Galactic quasi-polynomial quantum algorithms for integral and module lattices | 81 | 104 |
| 2 | Approximate search SVP reduces to SIS and SIVP and, quantumly, to LWE and GapSVP | 24 | 35 |
| 3 | A converse of the dual attack, and a quantum equivalence of SIVP and LWE at small noise rates | 19 | 35 |
| 4 | Public-key encryption from GapSVP within Õ(n), classically: an adaptive reduction to decision LWE in dimension kn with exponential modulus | 8 | 16 |

- 第 1 篇是「攻」，2–4 篇是「立」：给 LWE/SIS 与最坏情形格问题之间更紧的归约、对偶攻击的逆命题、以及只靠经典自适应归约的 GapSVP→PKE。Cloudflare 把后者概括为「better foundations for the LWE and SIS problems」。
- ⭐ 量子位那句「试图找无结构格的漏洞时没攻破、反而把理论窟窿补上了」是合理的通俗读法，但「结构格的长期信任出现裂痕」是它的判断，Cloudflare 的判断相反（「don't indicate a fundamental flaw in ML-KEM or ML-DSA」）。两边对同一结果给出方向不同的定性，⚠️ 我手里没有独立的密码学家意见可以裁决。

## Lean 证据具体担保了什么

README 列出的信任清单（原文）：**陈述与它们用到的定义**（`CryptoDefs/`、`PaperDefs/`、`PaperDetails/`、`ConsistencyDefs/`、Mathlib）、`Challenge/`、配置文件、检查器；对「显式程序确实执行了论文里印的算法」那一行，还要信 `proof/` 里的陈述。

- 好的部分：时间复杂度不是纸面估计，而是机器步数（README：「Running times count steps of the machine, so some bounds differ from the printed ones by logarithmic factors」）⟹ 「AI 在复杂度上耍诈」这条路被关掉了一大半。机器本身另有 63 条定理把它与 P/BPP/PSPACE/BQP 的标准定义对上。
- 弱的部分：①陈述是否忠实于论文由「AI readers」比对 ②有两条 remark 没形式化、论文 4 的 Remark 7.17 依赖一个开放问题 ③「被引子程序论文没给时用我们自己的」⟹ 程序与论文描述并非逐字等同（列在 `docs/departures.md`，我没读）。
- ⟹ 我的证据分级：**「这 322 条主/细节陈述在给定定义下成立」＝机器可检查、最高档；「它们就是论文声称的那些结果」＝AI 比对、需人工复核；「这对部署的 ML-KEM/ML-DSA 意味着什么」＝靠 Cloudflare 这类专家解读，与 Lean 无关。** 三层要分开报。

## 与此前线索的对照

- W48d 记 Nature 那条「AI 已破解公钥加密」传闻（证据最低档）· W49 记 Aaronson「确有即将公布的**理论**密码分析成果、不立即危及部署」⟹ **Aaronson 那句的两个限定（理论的 / 不立即危及部署）今天都被一手材料证实**；传闻里「RSA/ECC」那部分是错的。
- ⭐ Cloudflare 的一句值得记：「quantum computers are far more likely to break elliptic curves and RSA before lattices」——即传闻把威胁排序整个弄反了。
- 它是 Anthropic 本年第二个密码学成果（W31d 记 HAWK 有效密钥减半）。⚠️ 量子位称草案 11-16 已秘密交给密码学家团队审阅、并有「国际密码学家联盟联合声明」建议用最高安全等级与混合方案；**这两件我在一手材料里都没见到**，按单中文源记。
- ⚠️ 量子位另称 Dario 同时发了「我们必须放慢脚步 Part 2」并宣布下一代预训练推迟至少 6 周——Anthropic sitemap 本窗口 News 0 条，无法核实，不引用。

## Open Questions

1. 公告页上线后，Anthropic 自己怎么描述「内部研究版模型」与人的分工（HAWK 那次给了 60h vs 两年的对照）？
2. `docs/departures.md` 列了哪些「Lean 陈述比论文弱」的地方，有没有落在第 1 篇主结果上的？
3. 有没有独立密码学家（非审阅团队成员）对「结构格长期信任」给出判断？量子位与 Cloudflare 方向相反。
