# /tech-blogs-weekly — 抓取过去一周技术博客并写中文周报

每周抓取 `tech-blogs/feeds.yaml` 里所有有 RSS 的博客（个人作者 + 公司研究 + 学术机构三层），过滤过去 N 天的新文，写中文 digest 到 `tech-blogs/YYYY-WXX.md`。**Deep-dive 单独写笔记**到 `research-notes/YYYY-MM-DD-blog-<slug>.md`。


> ## ⭐ 写作规范（最高优先级）
> 正文必须按仓库根目录 `WRITING_GUIDE.md` 写：人话、结论先行、术语解释、数字带含义、精读配原文图、运维内容全部放进文末 `<details>` 折叠。范例：`research-notes/2026-12-14-hf-daily-papers-dec14b.md`。
> CLAUDE.md 里关于抓取、去重、窗口、核验的大量规则只决定「怎么跑」，**不进正文**。

## 步骤

1. **抓 feed**（3 路：RSS + sitemap + HTML scraper）：
   ```bash
   uv run python3 scripts/blog_fetch.py --days 7 > /tmp/tech-blogs-rss.json
   uv run python3 scripts/blog_sitemap_fallback.py --days 7 > /tmp/tech-blogs-sitemap.json
   uv run python3 scripts/blog_html_scraper.py --days 7 --keep-undated > /tmp/tech-blogs-html.json
   ```
   - `blog_fetch.py`：处理 60 个有 RSS 的 source；输出 JSON array，每条含 `source / tier / topics / title / link / pub / summary`。stderr 显示每 feed `kept/total` 与成功/失败统计。**已内置 title_filter 降噪**（arXiv 277→~15、LessWrong 10→8）。
   - `blog_sitemap_fallback.py`：4 个 sitemap-only source（Anthropic News/Research, Cohere, AI2）。配置在 `SITEMAP_RULES`。
   - `blog_html_scraper.py`：6 个 HTML-only source（Mistral, Meta AI, Apollo, MILA, LlamaIndex, fast.ai）。配置在 `HTML_RULES`。`--keep-undated` 配合 `max_undated` 允许部分无 inline date 的 source（Meta AI/MILA）保留前 N 条作为"本周最新"代理。
   - **合并 + 去重 by link**：
     ```python
     uv run python3 -c "
     import json
     rss = json.load(open('/tmp/tech-blogs-rss.json'))
     sm = json.load(open('/tmp/tech-blogs-sitemap.json'))
     hm = json.load(open('/tmp/tech-blogs-html.json'))
     merged = {p['link']: p for p in rss}
     for p in sm + hm: merged.setdefault(p['link'], p)
     out = sorted(merged.values(), key=lambda p: p['pub'] or '', reverse=True)
     json.dump(out, open('/tmp/tech-blogs.json','w'), ensure_ascii=False, indent=2)
     print(len(out))
     "
     ```

2. **对照上一份周报去重**：从 `tech-blogs/` 找最新文件，grep 出已覆盖 link，剔除 `/tmp/tech-blogs.json` 中重复。

3. **写周报**（骨架见 `WRITING_GUIDE.md`「tech-blogs 周报」）：
   - 标题 + **本期一句话**
   - **重点文章 3–5 篇**：谁写的 / 讲了什么 / 为什么值得看；有图就配图（存到 `tech-blogs/<周报名>/`）
   - **按主题的简短列表**：每条一句话 + 真实链接
   - 文末 `<details>`：抓取诊断（feed 成败、拆账、时间戳可用性、深度、补抓）
   - **深读候选**（≤1 篇）另写 research-notes 笔记

4. **Deep-dive 笔记**：对每篇深读候选，单独 fetch HTML → 转 markdown → 写到 `research-notes/YYYY-MM-DD-blog-<slug>.md`。结构按 `WRITING_GUIDE.md` 第三节「论文解读」：原文出处 → 一句话 → 要解决什么问题 → 怎么做的（配原文图）→ 结果 → 要打折扣的地方 → 对我们有什么用。
   - 涉及的 arXiv 论文 `uv run python3 scripts/add_paper.py ...` 入库

5. **更新 CLAUDE.md** 的"Tech Blogs Previous Digests"表（首次需新建此节）。

6. **journal.sh index + git commit + git push**。

## 边界情况

- **某 feed 抓取失败**（HTTP 429、超时）：脚本会单独跳过并写 stderr，不影响整体；周报正文中列出"本周抓取失败的 source"。
- **某作者本周 0 篇新文**：默认不在 Layer 1 列出（避免噪音）；保留"本周静默的高产作者"清单作为信号（连续静默 ≥2 周或许值得查一下）。
- **`feed: null` 的 source**：分两类——
  1. **已通过 sitemap fallback 接入**（4 个）：Anthropic News / Anthropic Research / Cohere / AI2。继续走 `blog_sitemap_fallback.py`。
  2. **仍待 HTML scraper**（21 个）：Meta AI (ai.meta.com) / Mistral / xAI / LlamaIndex / Stanford HAI/CRFM / Princeton / MILA / Apollo Research / Redwood / 机器之心中文站 / 李沐 / fast.ai / François Chollet / The Batch / Ben's Bites / TLDR AI / Modal / Replicate / Perplexity / Adept / Character。需要写 HTML index page scraper（提取最新 N 条 article URL + 配合页面解析提取 publish date）。当前先 manual 检查这些站点的主页或转去看 X / Twitter。

## 维护

- 增删 source：编辑 `tech-blogs/feeds.yaml`（YAML，含 name/url/feed/tier/topics/lang）。**5 tiers**：personal / newsletter / company / academia / conference。
- 修改 RSS 抓取行为：编辑 `scripts/blog_fetch.py`（CLI: `--days/--since/--names/--tier/--delay/--list-missing`）。
- 增加 sitemap fallback：编辑 `scripts/blog_sitemap_fallback.py` 的 `SITEMAP_RULES` 字典；每个条目是 `name → (sitemap_url, [path-prefixes])`。前提：站点 `sitemap.xml` 的 `<lastmod>` 字段必须是真实的"该页面发布/更新时间"，而非"sitemap 重建时间"——后者会让所有 url 共享同一 lastmod，无法过滤（如 Stanford HAI 的情况）。
- **添加新 feed 时的探测命令**：
  ```bash
  # 1. 检查 HTTP code
  curl -sI -L -A "Mozilla/5.0" "<candidate-url>"
  # 2. 验证内容真的是 RSS/Atom XML
  curl -sL -A "Mozilla/5.0" "<candidate-url>" | head -c 500 | grep -qE '<rss|<feed|<channel' && echo OK || echo "NOT RSS"
  ```
- 修改 digest 模板：编辑本文件。
