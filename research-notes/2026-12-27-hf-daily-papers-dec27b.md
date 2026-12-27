# HF 每日论文 · 12 月 27 日下午：周日没有新论文

> 本份是 12-27（周日）下午的第二份。同日上午那份见 [[2026-12-27-hf-daily-papers-dec27]]。

## 今天看什么

- **没有新论文。** 从周日上午到下午，Hugging Face Daily Papers 一篇都没有新增，周六、周日两天的列表仍是空的。
- 查看的 519 篇论文（12-11 至 12-25 的列表）之前几份都已经写过，所以本份没有精读。
- 旧论文里涨赞最多的仍是 [3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements](https://huggingface.co/papers/2612.41291)，从 208 涨到 228。它测编程 agent 在需求反复变更时能否守住早先的要求，解读在 [[2026-12-25-hf-daily-papers-dec25b]]。

## 论文总览

无。

## 本期观察

周日白天的点赞变化很小：519 篇里 20 篇上涨、1 篇下降，其余不变。涨幅第二的是 [RSIBench: Can AI Agents Improve Their Own Harnesses?](https://huggingface.co/papers/2612.41450)，从 181 涨到 186。涨得最多的这两篇都是 agent 评测基准，也都来自周五的列表。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.41291](https://huggingface.co/papers/2612.41291) | 3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements |
| [2612.41450](https://huggingface.co/papers/2612.41450) | RSIBench: Can AI Agents Improve Their Own Harnesses? |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-27 17:41 UTC（`date -u`，周日）；`runlog check` 为 `RUNLOG OK`，早班 07:58 已跑完，本份为当日第二跑，后缀 `b`。
- 抓取目录 `hf108/`（先在 `/tmp/hf108`，结束后复制到 `~/fetch-cache/hf108`）。基线为早班快照 `hf107`（12-27 07:57）。读取 17:42 UTC 前后，共 15 个桶，全部 HTTP 200。

#### 桶读数

| 桶 | hf107 | hf108（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11、12-14 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21 … 12-25 | 36/54/56/42/42 | 同左 | 0 | 0 |
| 12-26、12-27 | 0 / 0（空数组） | 0 / 0（空数组） | — | — |

窗口唯一 519 篇，跨桶移动 0；upvote 逐篇比 20 涨 / 1 跌 / 498 平。最大涨幅 2612.41291 +20，其次 2612.41450 +5；唯一下跌 2612.23625 −1。

#### 抓取前的预测（`hf108/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-27 桶 | 点 0，[0,3] | 0 | 成立 |
| 12-26 桶 | 点 0，[0,3] | 0 | 成立 |
| 12-25 桶 | +0 [0,4]；消失 0–1 | +0；消失 0 | 成立 |
| 12-24 及更早 | +0–1；消失 0–1 | +0；消失 0 | 成立 |
| A | 点 0，[0,6] | 0 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf107` 新出现的 id | 0 |
| B | 窗口 519 篇中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 0 |

无新论文可写，未入库（文献库条目数不变）。

#### 落盘核验（照抄脚本输出）

```
① ids cited 3 not in window []   [checked 12-27 17:42 UTC vs snapshot ~/fetch-cache/hf108 (15 buckets, mtime 12-27 17:41–12-27 17:42 UTC)]
② References label↔title mismatches 0
③ figs referenced 0 unresolved [] unreferenced []
④ table rows 0 upvote mismatches []   [vs snapshot ~/fetch-cache/hf108 (15 buckets, mtime 12-27 17:41–12-27 17:42 UTC)]
⑤ 正文引用 3 个 id、不在 references.bib 里 0 []
```

</details>
