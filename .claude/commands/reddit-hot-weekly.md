# /reddit-hot-weekly — Reddit 12 子版热门周报

每周日晚抓取 12 个跟踪的 subreddit 的 top-of-week，写中文 digest 到 `reddit-digests/YYYY-WXX-reddit-hot.md`。

**完整背景见 CLAUDE.md 「Reddit Hot Topics Digest」一节**（含数据获取现状的重要说明：当前用 RSS，无 score）。


> ## ⭐ 写作规范（最高优先级）
> 正文必须按仓库根目录 `WRITING_GUIDE.md` 写：人话、结论先行、术语解释、数字带含义、精读配原文图、运维内容全部放进文末 `<details>` 折叠。范例：`research-notes/2026-12-14-hf-daily-papers-dec14b.md`。
> CLAUDE.md 里关于抓取、去重、窗口、核验的大量规则只决定「怎么跑」，**不进正文**。

## 步骤

0. **先探测**：自 2026-11-25 起 Reddit RSS 返回 404 / 跳登录。先用一个子版 curl 一次，失败就记心跳 FAILED 后退出，不要循环抓。
1. **确定 ISO 周**：`date -u +%G-W%V`（local 也行，但 weekly 文件名按 ISO 周保持一致）。
2. **抓 RSS**：
   ```bash
   uv run python3 scripts/reddit_fetch.py --time week --delay 7 > /tmp/reddit.json
   ```
   - 子版列表内置在脚本里（12 个，见 CLAUDE.md 表）。
   - 限流凶（429）；失败的子版用更大 delay 单独补抓：
     ```bash
     # ⚠️ --subs 用「裸名」，不要带 r/ 前缀（脚本内部会拼 r/{sub}；带前缀会请求 r/r/aws → HTTP 404）
     uv run python3 scripts/reddit_fetch.py --subs aws,datascience --time week --delay 25 >> /tmp/reddit-retry.json
     ```
   - 合并：把 retry 的并入 `/tmp/reddit.json`。
3. **对照上一份 digest 去重**：从 `reddit-digests/` 最新文件 grep permalink，剔除已覆盖。
4. **选 Top**：按各子版 RSS 的 `rank` 取头部（RSS 无 score，所以无法跨子版数字排序）。每子版选 5-10 条。
5. **写 digest** 到 `reddit-digests/YYYY-WXX-reddit-hot.md`：
   - 标题 + **本周社区在聊什么**（3–5 条人话要点，带真实 permalink 与 `r/子版`）
   - 分四组（AI/ML 研究 · AI 产品/应用 · AWS/云/工程 · 数据科学/学术），每条写清「谁在讨论什么、为什么值得关注」；只有标题时不要推断正文
   - **本周观察**（2–3 段）
   - References（真实 permalink）
   - 文末 `<details>`：抓取情况、去重口径、RSS 截断子版
6. **更新 CLAUDE.md** 的 Previous Digests 表，新加一行（含子版数 / 抓取帖数 / 新增帖数 / 已知 RSS 截断的子版）。
7. **重建索引 + commit**：
   ```bash
   bash journal.sh index
   git add -A && git commit -m "📰 reddit: WXX 热门话题周报（RSS 版，N 帖 / 12 子版）"
   ```
   然后 `git push`。

## 注意

- 当前账号 Reddit OAuth app 创建被卡，**所有数据来自 .rss feed**，没有 score / comment count
- 子版间隔 ≥7s 是底线；高峰期可能需要 20s+
- 引用全部用脚本输出的真实 permalink，不凭记忆编造（[[feedback_reference_sources]]）
