# HF 每日论文 · 12 月 26 日下午：周六没有新论文

> 本份是 12-26（周六）下午的第二份。同日上午那份见 [[2026-12-26-hf-daily-papers-dec26]]。

## 今天看什么

- **没有新论文。** 从周六上午到下午近 10 小时，Hugging Face Daily Papers 一篇都没有新增，周六当天的列表仍是空的。
- 查看的 519 篇论文（12-11 至 12-25 的列表）之前几份都已经写过，所以本份没有精读。
- 今天唯一的新论文是机器人安全控制的 PhysBarrier-WM，解读在上午那份 [[2026-12-26-hf-daily-papers-dec26]]。
- 旧论文里涨赞最多的是 [RSIBench: Can AI Agents Improve Their Own Harnesses?](https://huggingface.co/papers/2612.41450)，从 105 涨到 177。它测 agent 能不能改进自己的运行框架，解读在 [[2026-12-25-hf-daily-papers-dec25b]]。

## 论文总览

无。

## 本期观察

榜上点赞数今天有一次明显回落：[Spatial Intelligence: Foundations, Architectures, Methodologies, Applications and Challenges](https://huggingface.co/papers/2612.31362) 从 157 降到 43。页面数据没有说明原因。点赞数会回调，所以它只适合粗略反映热度，不适合当作论文质量的依据。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.41450](https://huggingface.co/papers/2612.41450) | RSIBench: Can AI Agents Improve Their Own Harnesses? |
| [2612.31362](https://huggingface.co/papers/2612.31362) | Spatial Intelligence: Foundations, Architectures, Methodologies, Applications and Challenges |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-26 17:41 UTC（`date -u`，周六）；`runlog check` 为 `RUNLOG OK`，早班 07:59 已跑完，本份为当日第二跑，后缀 `b`。
- 抓取目录 `hf106/`（先在 `/tmp/hf106`，结束后 `cp -a` 到 `~/fetch-cache/hf106`）。基线为早班快照 `hf105`（12-26 07:57）。读取 17:41 UTC，共 15 个桶。

#### 桶读数

| 桶 | hf105 | hf106（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11、12-14 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21 … 12-25 | 36/54/56/42/42 | 同左 | 0 | 0 |
| 12-26 | 0（空数组） | 0（空数组） | — | — |
| 12-27 | 非列表 | 非列表（错误对象：date 须 ≤ 2026-12-24） | — | — |

窗口唯一 519 篇，跨桶移动 0；upvote 逐篇比 25 涨 / 15 跌 / 479 平。最大跌幅 2612.31362 −114，最大涨幅 2612.41450 +72。

#### 抓取前的预测（`hf106/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-26 桶 | 点 0，[0,5] | 0 | 成立 |
| 12-25 桶 | +1 [0,6]；消失 0–1 | +0；消失 0 | 成立 |
| 12-24 及更早 | +0–1；消失 0–1 | +0；消失 0 | 成立 |
| 12-27 桶 | 非列表或空 | 非列表 | 成立 |
| A | 点 1，[0,8] | 0 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf105` 新出现的 id | 0 |
| B | 窗口 519 篇中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 0 |

无新论文可写，未入库（文献库条目数不变）。

#### 落盘核验（照抄脚本输出）

```
① ids cited 2 not in window []   [checked 12-26 17:42 UTC vs snapshot ~/fetch-cache/hf106 (15 buckets, mtime 12-26 17:41–12-26 17:41 UTC)]
② References label↔title mismatches 0
③ figs referenced 0 unresolved [] unreferenced []
④ table rows 0 upvote mismatches []   [vs snapshot ~/fetch-cache/hf106 (15 buckets, mtime 12-26 17:41–12-26 17:41 UTC)]
⑤ 正文引用 2 个 id、不在 references.bib 里 0 []
```

</details>
