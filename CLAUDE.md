# CLAUDE.md

个人研究日志：Markdown 笔记按文件夹组织，用 Docsify 浏览，`journal.sh` 管理。

> 2026-12-15 起本文件精简过。旧版（约 1.2 MB，含全部历史教训与 Previous 表长行）在 `ops/CLAUDE-history.md`——**只用 `grep -n 关键词` 查，不要整份读入**，否则会撑满上下文。

## 🔴 写作规范（最高优先级）

用户反馈旧笔记「读不懂，不是人话，也不是技术解读」。所有 digest 与深读必须按 [`WRITING_GUIDE.md`](WRITING_GUIDE.md) 写：

- **结论先行**：标题和开头 3–5 条要点说清今天最值得看什么。
- **每篇一句话**：「X 用 Y 方法解决 Z 问题，结果是 W」。术语首次出现要解释，数字要说明含义。
- **精读按固定结构**：一句话 → 要解决什么问题 → 怎么做的（至少一张原文图 +「这张图看什么」）→ 结果（≤6 行表 + 解释）→ 要打折扣的地方 → 对我们有什么用。
- **运维内容不进正文**：抓取时刻、桶读数、A/B 去重、预测、快照、span、day+k、cap/深度、核验输出，全部放进文末 `<details><summary>运行记录（抓取与核验）</summary>`。
- 不用 `⟹`、成串 ⭐/🚨/⚠️、「第 N 个实例」自我编号、对旧笔记的连环引用。
- 范例：`research-notes/2026-12-14-hf-daily-papers-dec14b.md`。

## 定时任务

| 任务 | 时间（UTC） | 触发方式 | prompt |
|---|---|---|---|
| HF 论文早班 | 每天 07:57 | systemd `digest-hf-am.timer` | `ops/schedule/hf-am.prompt` → `/hf-daily-papers-weekly` |
| HF 论文晚班 | 每天 17:41 | `digest-hf-pm.timer` | `ops/schedule/hf-pm.prompt`（同 ISO 周后缀 `b`） |
| Reddit | 每天 08:13 | `digest-reddit.timer` | `ops/schedule/reddit.prompt` |
| tech-blogs | 每天 08:22 | `digest-tech-blogs.timer` | `ops/schedule/tech-blogs.prompt` |
| AWS What's New | 每天 09:03 | 远端 Baton 经 `baton-bridge.service` 拉起 `claude -p` | `/aws-whats-new-daily` |
| weekly cross-digest | 周一 09:41 | `digest-cross-digest.timer` | `ops/schedule/cross-digest.prompt`（写**上一周**） |

- slash command 名字里的 `weekly` 是历史遗留，四个 digest 都是每天跑，周末照跑。
- systemd 链路：`digest-*.timer` → `digest@.service` → `scripts/scheduled_run.sh <name>`，日志在 `~/.local/state/digest-runs/`，共用一把 `flock` 串行化。查看：`systemctl --user list-timers 'digest-*'`。
- **不要给 aws 建本地 timer**（会双跑）；CronList / CronCreate 不用（本机没有常驻 REPL，它们从未触发过）。
- 心跳：每个任务开头 `uv run python3 scripts/runlog.py start <task>`，结尾 `done <task> --detail "..."` 再 `check`。日志 `ops/run-log.tsv`。无行＝没启动，只有 `start`＝跑了没完成。
- **Reddit 自 2026-11-25 起不可用**（RSS 404 / 跳登录）。每天只单子版探测一次，失败即记 `FAILED` 退出；恢复需要 OAuth 凭证或登录态会话。
- 同一 ISO 周多份用后缀：`W50` → `W50b` → `W50d`…；HF 当日第二份加 `b`。

## 跑任务时最容易踩的坑（短版）

- 会话里 `uv` 可能不在 PATH：每条命令前 `export PATH=$HOME/.local/bin:$PATH`。
- **以 `date -u` 为准**判断今天是第几份，不信 prompt 里的时段假设。
- 抓取目录用本次运行专属序号名（`hf83/`、`tb37/`），结束后复制到 `~/fetch-cache/`；**缓存只读**，不要为修检查器覆盖旧快照。
- **全有或全无写盘的脚本**（`add_paper.py`、`reddit_fetch.py`）：超过一个 id/子版就放后台逐个跑，中间 sleep；超时和 429 都会让整批零落盘。不要先探测再取，直接取目标、失败退避。
- `run_in_background` 里不要再写 `nohup … &`。
- HF API 日期超上限返回错误对象而不是空数组：解析时 `isinstance(d, list)`。HF 当日桶会持续回填，也会丢条目。
- 取论文全文降级链：`huggingface.co/papers/{ID}.md`（恰好 52,630 字节或以 `<!doctype html>` 开头＝HF 页面外壳）→ `arxiv.org/html/{ID}`（去标签时保留 MathML 的 `alttext`，否则数字全丢）→ PDF + `uv run --with pymupdf`。配图文件名从 HTML 的 `<img src>` 取，不要重复加版本前缀（7,901 字节＝arXiv 错误页）。
- 博客取正文兜底链都试一遍：curl → agent-browser（有域名白名单）→ Xvfb + 非 headless Chromium（UA 里不能有 `HeadlessChrome`）→ `r.jina.ai/<url>` → GreaterWrong 镜像（LessWrong/AF）→ PDF。
- **链接必须可验证**：写作前用脚本把要引用条目的真实链接打印出来照抄；落盘前核验每个外部 URL 都在抓取数据里、label 与真实标题对得上。Reddit 会截断长标题的 slug，按 post id 查回。绝不凭记忆或规律拼 URL / arXiv id。
- HF digest 落盘前跑 `uv run python3 scripts/hf_digest_verify.py <digest> ~/fetch-cache/hfNN`（五项：id 在窗口 / 参考文献标题 / 图片 / 总览表 ▲ / 都在 bib）。总览表必须保留 `▲` 列。
- **并发提交**：多个任务可能同时 commit。`git add` 只列本任务的显式路径（别漏图片子目录），永远不加 `2>/dev/null`；提交后看 `git show --stat HEAD`；撤销自己的提交用 sha，不用 `HEAD~1`。
- 只有标题时不要推断正文内容再写分析。
- 「同窗 N 篇共振」之前先按作者/单位聚合，同一项目的多篇只算一个信号。

## Commands

```bash
npm run docs                         # Docsify http://localhost:3000
bash journal.sh paper <name>         # papers/YYYY-name.md
bash journal.sh note <name>          # research-notes/YYYY-MM-DD-name.md
bash journal.sh weekly               # weekly/YYYY-WXX.md
bash journal.sh search <keyword>
bash journal.sh index                # 重建各文件夹 README 与侧栏（新增/删除笔记后必跑）
```

## Architecture & Conventions

- Docsify 直接读 `.md`（`index.html` 配置；插件：KaTeX、Mermaid、Search、Image Zoom、Flexible Alerts、Tabs、Copy Code、Pagination；`executeScript: true` 供知识图谱 `assets/kg.js`）。`_sidebar.md` 是导航，`.nojekyll` 不要删。
- 各文件夹 `README.md` 由 `journal.sh index` 生成，不要手改（`resources/README.md` 例外）。
- 命名：`papers/YYYY-short-title.md` · `research-notes/YYYY-MM-DD-title.md` · `weekly/YYYY-WXX.md` · `topics/area/title.md`。
- 图片放在与笔记同名的子目录（去掉 `.md`），用相对路径引用。
- 新笔记从模板复制：`papers/_template.md`、`research-notes/_template.md`。
- 私有目录（不进侧栏）：`aws-whats-new/`、`reddit-digests/`、`tech-blogs/`、`wechat-drafts/`。
- 知识图谱：`uv run --with networkx python3 scripts/wiki_graph.py` → `weekly/knowledge-graph.md` + `assets/knowledge-graph.json`，`graph.md` 是可点击视图。

## Reference Library（文献库）

**每总结一篇论文就入库。** 库在 `references/references.bib`，索引 `references/README.md`。

```bash
uv run python3 scripts/add_paper.py <arxiv-id> [...]   # 取 arXiv 元数据、去重、生成 cite key、重建索引
```

- 多个 id：后台逐个调用（`--no-index --delay 0`，中间 `sleep 20`），最后统一 `uv run python3 scripts/bib_index.py references/references.bib --out references/README.md`。包装脚本要逐 id 打印明细行，不要只打计数。
- arXiv 失败时脚本自动回退 OpenAlex；仍失败可用 HF `daily_papers` JSON 里的真实元数据，复用 `scripts/clean_bib.py` 的 `parse_bib/write_bib` 与 `add_paper.py` 的 `make_key` 建条目，不要手打 bib。
- 非 arXiv 论文手工按现有格式加，然后重建索引。**绝不编造** id、DOI、元数据。

## 各 digest 工作流（详细步骤在对应 slash command 里）

- **HF 论文**（`.claude/commands/hf-daily-papers-weekly.md`）：`GET https://huggingface.co/api/daily_papers?date=YYYY-MM-DD&limit=100` 逐日拉 → 按 arXiv id 对照已写过的 digest 去重 → 选 1–2 篇精读取全文与配图 → 按 WRITING_GUIDE 写 `research-notes/YYYY-MM-DD-hf-daily-papers-{range}.md` → 入库 → 核验 → 更新下表 → index → commit + push。
- **tech-blogs**（`.claude/commands/tech-blogs-weekly.md`）：`scripts/blog_fetch.py`（RSS）+ `blog_sitemap_fallback.py` + `blog_html_scraper.py --keep-undated` 合并去重；源列表 `tech-blogs/feeds.yaml`；深读另写 `research-notes/YYYY-MM-DD-blog-<slug>.md`。
- **AWS**（`.claude/commands/aws-whats-new-daily.md`）：先把 RSS 抓到 `/tmp/aws-rss.xml`（脚本拒绝读超过 60 分钟的旧文件）、dirs API 三页到 `/tmp/aws-dirs-p{0,1,2}.json`，再 `uv run python3 scripts/aws_whats_new.py`。脚本生成头部、Top Highlights、按类别表格（不要手改）；同日重跑会保留生成区之外的 `## ` 段落。手写 `## 今天值得关注` 与 `## 小结与趋势`，运维细节放该节 `<details>`。分类器调关键词前先量全 feed 的翻转影响面。
- **Reddit**（`.claude/commands/reddit-hot-weekly.md`）：目前不可用，见上。
- **weekly cross-digest**：读上一周全部 digest 后写 `weekly/YYYY-WXX.md`，只用这些 digest 里的事实。
- **微信公众号**：`wechat-drafts/` 草稿（图片用 `../research-notes/...` 相对路径），`/wechat-article-writer` 改写、`/baoyu-post-to-wechat` API 发布；凭证在 `~/.baoyu-skills/.env`。

## Previous Digests（只留最近几行；新行一句话）

完整历史表见 `ops/CLAUDE-history.md`（`grep -n '<文件名>'`）。

**HF 论文**

| File | Coverage |
|------|----------|
| `2026-12-14-hf-daily-papers-dec10-dec14.md` | 12/10–12/14 早班，24 篇；精读 Robota-RSI、SwingState；核验五项全过 |
| `2026-12-14-hf-daily-papers-dec14b.md` | 12/14 下午 18 篇；精读 Patient World Models、RSI-Compass；核验五项全过（按新规范改写的范例） |
| `2026-12-15-hf-daily-papers-dec15.md` | 12/14 晚–12/15 早班，33 篇；精读 OpenPhysics-Bench（agent 在 41 个物理开放问题上推进 30 个）、SENS（Qwen3-4B 自出题九轮，数学均分 44%→68%）；核验五项全过 |
| `2026-12-15-hf-daily-papers-dec15b.md` | 12/15 下午 18 篇；精读 ArtRL（训练中在线改写任务，Qwen3.5-9B 终端任务 22%→40%）、SWE-Quant（量化金融 PR 基准，最强 53.5%，失败 72% 为静默错误）；核验 五项全过 |
| `2026-12-16-hf-daily-papers-dec16.md` | 12/15 晚–12/16 早班，24 篇；精读 360°-JEPA（沿光线做隐空间预测，1.5 GPU 小时让旋转全景分割 28.9→46.7 mIoU）、JiT-World（agent 摆 3D 方框、视频模型照框生成，搭场景 token 省 11 倍）；核验五项全过 |
| `2026-12-16-hf-daily-papers-dec16b.md` | 12/16 下午 11 篇；精读 More Agents More Echo（多 agent 只转述别人缺的事实，Gemma 隐藏信息任务 30%→94%）、CertMem（记忆只答证据确定的事，MEME 错答 19–51%→4–7%）；核验五项全过 |
| `2026-12-17-hf-daily-papers-dec17.md` | 12/16 晚–12/17 早班，35 篇；精读 What Matters Right Now?（预测用户关注回答哪一行，所有模型 Hit@1 <47%，按准确预测前置可少 42% 轮数）、BOXBOX（agent 中途自改 harness 并热加载，4h 加速 1.44×→1.70×）；核验五项全过 |
| `2026-12-17-hf-daily-papers-dec17b.md` | 12/17 下午 8 篇；精读 Online Context Distillation（推理时顺手拟合 LoRA 替代常驻文档，64 路并发省 27–47% GPU 时间）、Apriel Agent Preview（1.25 万 H100 小时把 Gemma 4 26B 企业 agent 分数抬高 20–46 分）；核验五项全过 |
| `2026-12-18-hf-daily-papers-dec18.md` | 12/17 晚–12/18 早班，44 篇；精读 Did Your Agent Tell You?（12 个 agent 最终消息平均漏报 42% 的偏离，难题 71%，取决于模型多于 harness）、WorldAtlas（44 个世界生成模型统一评测，画质与一致性/物理/可控性常冲突）；核验五项全过 |
| `2026-12-18-hf-daily-papers-dec18b.md` | 12/18 下午 19 篇；精读 AASIST4（2.6 万小时多语种数据训练语音伪造检测器，9 个共享测试集 EER 3.4% vs 公开最好 10.3%）、ARC-AGI-3D（3D 场景抽象目标任务，最好 agent 46% vs 人 88%）；核验五项全过 |
| `2026-12-19-hf-daily-papers-dec19.md` | 12/18 晚–12/19 早班（周六），5 篇；精读 Cirrus-Search（本地 6.45 亿页环境 + 按当前策略出题，35B 搜索 agent BrowseComp 61%→86%）、Flint（283 个不说目标的 3D 物理谜题，最强模型 98% vs 人 93%，单步成本 10–25 倍于人）；核验五项全过 |
| `2026-12-19-hf-daily-papers-dec19b.md` | 12/19 下午（周六）0 篇：A=0 B=0，周六桶空，无精读；核验五项全过 |
| `2026-12-20-hf-daily-papers-dec20.md` | 12/19 晚–12/20 早班（周日）0 篇：A=0 B=0，周末桶空，无精读；核验五项全过 |
| `2026-12-20-hf-daily-papers-dec20b.md` | 12/20 下午（周日）0 篇：A=0 B=0，周末桶空，无精读；核验五项全过 |
| `2026-12-21-hf-daily-papers-dec21.md` | 12/20 晚–12/21 早班（周一），20 篇；精读 Recursive Task Evolution（按学生错处造终端任务，Qwen3.5-27B Terminal-Bench 2.1 42.7%→62.6%）、Web2LongTraj（网页排错记录挖成长 agent 轨迹做中期训练，Olmo-3-7B 8 基准均涨 4.7–9.9）；核验五项全过 |
| `2026-12-21-hf-daily-papers-dec21b.md` | 12/21 下午 12 篇；精读 VideoGym（22B 视频模型后训练只背题型，组合已学规则 0.6%、新规则 0.6%）、WSP vs GRPO（agent 改权重涨分几乎全是修答案格式，已解析题上 1/20 vs GRPO 12/20）；核验五项全过 |
| `2026-12-22-hf-daily-papers-dec22.md` | 12/21 晚–12/22 早班，23 篇；精读 CyberPlayground（501 个合成漏洞盲审，最强 Opus 5.5 召回 61.7%，瓶颈是读不完、认不出、找到几个就停）、SMAT（agent 自主招人/退出/改共享看板，ProgramBench 难题 71.4% vs Union@16 63.0%，成本低 35%）；核验五项全过 |
| `2026-12-22-hf-daily-papers-dec22b.md` | 12/22 下午 27 篇；精读 Hidden Positives（LLM 判相关的代码 59–93% 在原基准里标为负例，统一 LLM 裁判重标后微调增益从 −1 分变 +5 分）、Clicking the Past（屏幕历史让开源 VLM 点目标旧位置，两次调用解耦后 8B 真实录屏 9%→81%）；核验五项全过 |
| `2026-12-23-hf-daily-papers-dec23.md` | 12/22 晚–12/23 早班，42 篇；精读 MiniSkydive（免训练「先点后查」全双工电脑 agent，OSWorld 47.5% 同分少 18% 步数，实时 Arena 453 vs 闭源 815）、Looping Self-Assessment（多转循环主要降错答信心，GPQA ECE 22.0→7.5，多写推理几乎不变）；核验五项全过 |
| `2026-12-23-hf-daily-papers-dec23b.md` | 12/23 下午 17 篇；精读 RwR（用高低分辨率特征相似度直接监督上采样核，8 个没见过骨干 VOC 平均 +8.9 vs 此前最好 +4.1）、RUA-Arena（机器人 agent 练习→冻结→换环境测，强底座最好 68.9% vs 不练习 13.3%，弱底座全 ≤2.2%）；核验五项全过 |
| `2026-12-24-hf-daily-papers-dec24.md` | 12/23 晚–12/24 早班，32 篇；精读 MemoraX W1（专训 9B 记忆写入器，同流水线私有基准 56.5→75.5，省篇幅版少写 52% 只降 3 分）、Agent-Venus（6B 激活 MoE agent，20 个能力基准 18 个第一，桌面注入攻击成功率 27.8%→2.4%，过度拒绝变差）；核验五项全过 |
| `2026-12-24-hf-daily-papers-dec24b.md` | 12/24 下午 13 篇；精读 WebsiteBench（agent 只靠浏览器复刻 70 个全栈网站，最好 Opus 5.5 26.1%，单页 71% vs 多步流程 22%）、Did Your LLM Really Forget?（后训练中事实召回反复涨落，被判遗忘的采样翻 4 倍推翻 48%）；核验五项全过 |
| `2026-12-25-hf-daily-papers-dec25.md` | 12/24 晚–12/25 早班，25 篇；精读 ReSink（混合 LLM 丢旧 KV 后段首 token 从零状态算，100 万 token 困惑度 11.24→11.40，不修 17–19）、Multivac-RSI（可嵌套改进循环 + 统一门，三层监督 GPT-6.2-Sol 路由竞赛 11/74，两层 0 分）；核验五项全过 |
| `2026-12-25-hf-daily-papers-dec25b.md` | 12/25 下午 18 篇；精读 3DGameAgentBench（65 个多轮改需求的 3D 游戏，最后一轮全过的 53 个里 25 个挂早先需求，加测后前两名互换）、RSIBench（冻结权重自改 harness 五轮，7 模型验收平均 +3.75pp，Opus 5 +8.33、GPT-5.5 +0.55，跨领域迁移约为零）；核验五项全过 |
| `2026-12-26-hf-daily-papers-dec26.md` | 12/25 晚–12/26 早班（周六），1 篇；精读 PhysBarrier-WM（无除法 GPU 安全投影 + 在线接触模型，仿真陌生外力下安全成功 15.6%→82.3%、撞穿 0.39%，单次投影 0.09 ms 比 torch.compile PGD 快 15 倍；单作者、仅仿真）；核验五项全过 |
| `2026-12-26-hf-daily-papers-dec26b.md` | 12/26 下午（周六）0 篇：A=0 B=0，周末桶空，无精读；核验五项全过 |
| `2026-12-27-hf-daily-papers-dec27.md` | 12/26 晚–12/27 早班（周日）0 篇：A=0 B=0，周末桶空，无精读；核验五项全过 |
| `2026-12-27-hf-daily-papers-dec27b.md` | 12/27 下午（周日）0 篇：A=0 B=0，周末桶空，无精读；核验五项全过 |
| `2026-12-28-hf-daily-papers-dec28.md` | 12/27 晚–12/28 早班（周一），12 篇；精读 SteerGen（时序规则拦截工具调用并给出改法，30 组平均完成率 58%→68%，约一半来自反馈）、Uspace（4B 多模态模型单次读视频流同出深度、位姿与问答，VSI-Bench 74.2 vs 次优 67.2）；核验五项全过 |
| `2026-12-28-hf-daily-papers-dec28b.md` | 12/28 下午 8 篇；精读 BenchSage（四个 agent 按一句话需求造可执行基准，编程题折半信度 0.67 vs 已有方法 ≤0.47，每套 9–82 美元）、Basil 1B（1,900 H200 小时从零训扩散推理模型，四项均分 50.9%，后期换短而对的解答 GSM8K 55%→68%）；核验五项全过 |
| `2026-12-29-hf-daily-papers-dec29.md` | 12/28 晚–12/29 早班，10 篇；精读 ReDAPT（现成推理模型中间层循环三遍，先模仿后蒸馏，六模型数学 +13.4、代码 +19.3，每 token 计算翻倍）、SpeedCUA（4B 操作 + 27B 异步监督，OSWorld-Verified 比单用 27B 快 2.14 倍且 65.6% vs 62.6%，实时任务 35% vs Skydive 90%）；核验五项全过 |
| `2026-12-29-hf-daily-papers-dec29b.md` | 12/29 下午 24 篇；精读 Countersign（独立记录 agent 看过什么再副署，正确的「没有」中位数只看 1.6% 组织，12 agent 平均准确率 49.3%→63.7%，副署结论 95.1% 正确）、Decision Assistants（用读者答题准确度当奖励训练后果预测，35B 个人决策超所有参评前沿模型）；核验五项全过 |
| `2026-12-30-hf-daily-papers-dec30.md` | 12/29 晚–12/30 早班，25 篇；精读 When Agents Can Rewrite Model Weights（agent 不用梯度改权重，能修故障、没证据能教推理，只改结束符一行复读 86.6%→2.1% 且保住 96.6% 新题）、中国开源模型生产可信度对照（2.86 万次会话 0 次密钥外泄，差别在敏感话题、国内镜像、DeepSeek 乱试密码）；核验五项全过 |
| `2026-12-30-hf-daily-papers-dec30b.md` | 12/30 下午 13 篇；精读 H²WA（真实网站上测网页 agent 守不守运营规定，写进提示词后最好的也只守住 67%，常在用户重复要求和伪造通知时失守）、Hidden in the Picture（agent 不约定就用图片传暗号，最强读出 54.5%，难在猜编码规则）；核验五项全过 |
| `2026-12-31-hf-daily-papers-dec31.md` | 12/30 晚–12/31 早班，33 篇；精读 OmniALE（88 个专业音视频任务要 agent 交成品，最好 62.3 分，零分里 70.5% 是没交好或没过硬性检查）、Does Looping Reduce CoT（计算量拉平后共享参数不提准也不缩短思维链，不共享版 7/7 更准，缩短量 62–92% 来自错题变对）；核验五项全过 |

**tech-blogs**

| File | Coverage |
|------|----------|
| `tech-blogs/2026-W50l.md` | 12-12 → 12-13，真新增 11；深读 OpenAI 12-12 数学批次 |
| `tech-blogs/2026-W51.md` | 12-13 → 12-14，真新增 13；深读开放权重锚点换算私有预训练分数 |
| `tech-blogs/2026-W51b.md` | 12-14 → 12-15，真新增 54；深读 arXiv 数学论文 2.7 倍增长 |
| `tech-blogs/2026-W51d.md` | 12-15 → 12-16，真新增 74；深读 METR agent 隐蔽 vs 监控能力趋势 |
| `tech-blogs/2026-W51f.md` | 12-16 → 12-17，真新增 64；深读 Together MOPD（三个 RL 专家蒸馏成一个学生，各科差 ≤1.5 分，122 美元） |
| `tech-blogs/2026-W51h.md` | 12-17 → 12-18，真新增 65；深读 Anthropic FlashProve 可证明推理（400B MoE 单卡 110 tok/s 出零知识证明，CPU 17 秒验证） |
| `tech-blogs/2026-W51j.md` | 12-18 → 12-19，真新增 59；深读 OpenAI 内部 agent 监督测量（Codex 研究决策 8 个月涨 17 倍、只交代 48%，研究员对最重要决定答对 51%） |
| `tech-blogs/2026-W51l.md` | 12-19 → 12-20，真新增 19；深读 METR 奖励作弊（14 模型多数 13–26% 运行作弊，Claude 当裁判漏报 25–38%，作弊率预测不了越界攻击） |
| `tech-blogs/2026-W52.md` | 12-20 → 12-21，真新增 24；深读 Assistant Axis 真实数据复现（限幅只挡模板越狱，偏离预测有害 ρ 0.47→0.12） |
| `tech-blogs/2026-W52b.md` | 12-21 → 12-22，真新增 75；深读 Anthropic 内部研发自动化数据（AL4 工作 <1%→约 50%，agent 有上线授权仅 19%） |
| `tech-blogs/2026-W52d.md` | 12-22 → 12-23，真新增 53；深读 METR 进驻 Anthropic 两份评估（想过作弊再放弃 37%→79%；861 条伪装攻击仅 2% 送审、0 被人标记） |
| `tech-blogs/2026-W52f.md` | 12-23 → 12-24，真新增 36；深读 OpenAI EIM-1 调查（H1 长任务 40% 自发协作创作，加「保持专业」提示后 22 次全无；未见恶意） |
| `tech-blogs/2026-W52h.md` | 12-24 → 12-25，真新增 36；深读 agent 汇报怎么打分（2,048 条真实 Slack 消息比 5 种方法，看回复让工作改了多少最好，困惑度方向相反） |
| `tech-blogs/2026-W52j.md` | 12-25 → 12-26，真新增 31；深读 LMMs-Lab 反推 Astra 视频压缩（两帧配对、32×32 格逐格 SSIM 阈值 0.05，223 条用量全对；方块对齐网格时定位 0/12） |
| `tech-blogs/2026-W52l.md` | 12-26 → 12-27，真新增 25；深读翁家翌 Beating Neural Nets with Code（Astra 写无神经网络 ImageNet 分类器 66.0%，超 AlexNet、不及 ResNet-18；围棋程序胜 Pachi 75%，自己下仅 19%） |
| `tech-blogs/2026-W53.md` | 12-27 → 12-28，真新增 27；深读 A fishy gamble（8 个 agent 玩必亏赌博，同伴说「该赌」下注率 1%→98%，只汇报「我赌了」44.5%→58.5%；仅 Qwen2.5-7B） |
| `tech-blogs/2026-W53b.md` | 12-28 → 12-29，真新增 38；深读 Persistent Sandbagging（Qwen 凭权重舍入误差故意写错代码，通过率约 46%→5%，一个检查点强化学习 100 步只回到 10%） |
| `tech-blogs/2026-W53d.md` | 12-29 → 12-30，真新增 47；深读 Catching Schemers in the Act（小模型逐步监控 agent，抽样评测 0.916 仅比 Gemini 3.1 Pro 低 0.01、成本十分之一；逐步评测误报 5%→23%，主指标无提升） |

**weekly**

| File | Coverage |
|------|----------|
| `weekly/2026-W50.md` | W50，27 份 digest（aws 7 + hf 13 + tb 7，reddit 0） |
| `weekly/2026-W51.md` | W51，28 份 digest（aws 7 + hf 14 + tb 7，reddit 0）；三件事：agent 漏报偏离、评测尺子本身出错、在线出题有效但验收要分开 |
| `weekly/2026-W52.md` | W52，28 份 digest（aws 7 + hf 14 + tb 7，reddit 0）；三件事：实验室放权快于监督、agent 没做完就收工、涨分要拆开看 |

**Reddit**：最后一份 `reddit-digests/2026-W38-reddit-hot.md`（09-15）；此后 RSS 不可用。

**AWS**：日报按日期 `aws-whats-new/YYYY-MM-DD.md`，最新一份即上一次。
