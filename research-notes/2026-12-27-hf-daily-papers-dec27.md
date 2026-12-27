# HF 每日论文 · 12 月 27 日：周日上午没有新论文

## 今天看什么

- **没有新论文。** 从周六下午到周日上午，Hugging Face Daily Papers 一篇都没有新增，周六、周日两天的列表都是空的。
- 查看的 519 篇论文（12-11 至 12-25 的列表）之前几份都已经写过，所以本份没有精读。
- 旧论文里涨赞最多的是 [3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements](https://huggingface.co/papers/2612.41291)，从 140 涨到 208。它测编程 agent 在需求反复变更时能否守住早先的要求，解读在 [[2026-12-25-hf-daily-papers-dec25b]]。
- 这个周末唯一的新论文是机器人安全控制的 PhysBarrier-WM，解读在 [[2026-12-26-hf-daily-papers-dec26]]。

## 论文总览

无。

## 本期观察

周末列表基本停更，变化只剩旧论文的点赞。一夜之间 36 篇上涨、没有一篇下降，其中 3DGameAgentBench 一篇就涨了 68，第二名只涨了 8。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.41291](https://huggingface.co/papers/2612.41291) | 3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-27 07:57 UTC（`date -u`，周日）；`runlog check` 除本任务进行中外无空缺，当日第一跑，不加后缀。
- 抓取目录 `hf107/`（先在 `/tmp/hf107`，结束后复制到 `~/fetch-cache/hf107`）。基线为 `hf106`（12-26 17:41）。读取 07:57–07:58 UTC，共 15 个桶。

#### 桶读数

| 桶 | hf106 | hf107（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11、12-14 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21 … 12-25 | 36/54/56/42/42 | 同左 | 0 | 0 |
| 12-26 | 0（空数组） | 0（空数组） | — | — |
| 12-27 | 非列表（日期超上限） | 0（空数组） | — | — |

窗口唯一 519 篇，跨桶移动 0；upvote 逐篇比 36 涨 / 0 跌 / 483 平。最大涨幅 2612.41291 +68，其次 2612.36232 +8。

#### 抓取前的预测（`hf107/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-27 桶 | 点 0，[0,3] 或非列表 | 0 | 成立 |
| 12-26 桶 | 点 0，[0,5] | 0 | 成立 |
| 12-25 桶 | +0 [0,4]；消失 0–1 | +0；消失 0 | 成立 |
| 12-24 及更早 | +0–1；消失 0–1 | +0；消失 0 | 成立 |
| A | 点 0，[0,8] | 0 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf106` 新出现的 id | 0 |
| B | 窗口 519 篇中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 0 |

无新论文可写，未入库（文献库条目数不变）。

#### 落盘核验（照抄脚本输出）

```
① ids cited 2 not in window []   [checked 12-27 07:58 UTC vs snapshot ~/fetch-cache/hf107 (15 buckets, mtime 12-27 07:57–12-27 07:58 UTC)]
② References label↔title mismatches 0
③ figs referenced 0 unresolved [] unreferenced []
④ table rows 0 upvote mismatches []   [vs snapshot ~/fetch-cache/hf107 (15 buckets, mtime 12-27 07:57–12-27 07:58 UTC)]
⑤ 正文引用 2 个 id、不在 references.bib 里 0 []
```

</details>
