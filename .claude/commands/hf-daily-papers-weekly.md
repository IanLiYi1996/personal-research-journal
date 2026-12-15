# /hf-daily-papers-weekly — HF Daily Papers 每周中文摘要

每周一抓取过去一周的 Hugging Face Daily Papers，写中文 digest 到 `research-notes/YYYY-MM-DD-hf-daily-papers-{range}.md`，含图、数据表、deep dive，所有覆盖论文入文献库。

**完整工作流见 CLAUDE.md 「HF Daily Papers Digest Workflow」一节**。

> ## ⭐ 写作规范（最高优先级）
> 正文必须按仓库根目录 `WRITING_GUIDE.md` 写：人话、结论先行、术语解释、数字带含义、精读配原文图、运维内容全部放进文末 `<details>` 折叠。范例：`research-notes/2026-12-14-hf-daily-papers-dec14b.md`。
> CLAUDE.md 里关于抓取、去重、窗口、核验的大量规则只决定「怎么跑」，**不进正文**。
下面是 cron 触发时使用的简洁步骤；手动跑也是同一套。

## 步骤

1. **确定覆盖范围**：查 `CLAUDE.md` 的 Previous Digests 表找到上一份 digest 的截止日期；覆盖至今天（local TZ）。
2. **拉 HF API**：对范围内每一天逐日调用
   ```bash
   curl -s "https://huggingface.co/api/daily_papers?date=YYYY-MM-DD&limit=100&sort=publishedAt" -o /tmp/hf-MMDD.json
   ```
   空数组（周末投稿空档）正常，跳过即可。
3. **去重**：从上一份 digest grep `arxiv.org/(abs|pdf)/\d{4}\.\d{4,5}` 拿 arXiv ID 集合，逐篇比对剔除已覆盖。
4. **排序 + 精选 Top 25**：按 `upvotes` 降序。
5. **挑 1-2 篇 deep dive**（影响力 = upvotes × novelty × technical depth）：
   - `curl -s "https://huggingface.co/papers/{ID}.md"` 拿全文 markdown（若 404 fall back to arxiv.org/html/{ID}）
   - 下载图：`curl -s -L -o <out>.png "https://arxiv.org/html/{ID}v1/x{N}.png"` 或 `figs/<name>.png`
   - 图存到 `research-notes/<digest-name>/<paper-fig>.png`
6. **写中文 digest** 到 `research-notes/YYYY-MM-DD-hf-daily-papers-{range}.md`（骨架见 `WRITING_GUIDE.md`「HF 论文 digest」）：
   - 标题 `# HF 每日论文 · <日期>：<今天最值得看的一件事>`
   - **今天看什么**：3–5 条，每条一两句人话 + 论文链接
   - **论文总览表** `| # | 论文 | 一句话 | ▲ |`（▲ 列必须保留，核验脚本靠它）
   - **精读 ×1–2**：一句话 → 要解决什么问题 → 怎么做的（至少一张原文图 + 「这张图看什么」）→ 结果（≤6 行表 + 解释）→ 要打折扣的地方 → 对我们有什么用
   - **其余论文**：按主题分组，每篇 2–3 句
   - **本期观察**：2–3 段，每段有具体论文做例子
   - **留给后续的问题**（≤3 条）
   - **参考文献** `| arXiv | 标题 |`（英文原题、真实 HF 链接）
   - 文末 `<details><summary>运行记录（抓取与核验）</summary>`：桶读数、A/B 去重、预测、核验脚本输出
7. **入文献库**：
   ```bash
   uv run python3 scripts/add_paper.py <id1> <id2> ...   # 一次调用所有 arXiv id
   ```
8. **更新 CLAUDE.md** 的 Previous Digests 表，新加一行。
9. **重建索引 + commit**：
   ```bash
   bash journal.sh index
   git add -A && git commit -m "📚 weekly: HF Daily Papers digest <range> (N papers / 25 精选 / K deep dives)" 
   ```
   然后 `git push`。

## 偏好（来自 [[feedback_digest_style]]）

- **图和数据表必须有**（不只是文字总结）
- 引用必须可验证（真实 HF / arXiv link，不凭记忆编造 ID）
- 中文叙述 + 技术术语保留英文
- 风格范例：`research-notes/2026-12-14-hf-daily-papers-dec14b.md`；规范：`WRITING_GUIDE.md`
