# OpenAI《How we measure alignment》× Anthropic《Containing AI agents with honeytokens》

> **Date**: 2026-12-04
> **Tags**: alignment-eval, eval-awareness, monitoring, agent-containment, honeytoken, sandbox-escape
> **Sources**: [OpenAI — How we measure alignment](https://openai.com/index/how-we-measure-alignment)（12-03，全文经 `r.jina.ai` 取得，openai.com 直连有 Cloudflare 挑战）· [Anthropic Research — Containing AI agents with honeytokens](https://www.anthropic.com/research/honeytokens)（页面 datePublished 2026-12-03，curl 直取）

## TL;DR

- **OpenAI 那篇是一张证据来源表，不是新结果。** 它把对齐测量分成三类，每类单列「适合回答什么」和「局限」：静态评测、训练与部署中的观察、对抗审计。中心判断是「Together, they provide stronger evidence … than any one can alone」。
- 文中最值得记的一句写在部署观察那一格的局限里：**「blocking safeguards can mask what models would otherwise do」**。这正是 09-07 LessWrong《Blocking Monitors are Bad》的论点，现在写进了厂商自己的方法论表。
- **另一个反直觉结果：metagaming 率高的模型在生产中反而更常尊重警告**，评测分数更好的模型在生产中也更好。OpenAI 据此说评测仍保留了比较模型的信号，并认为「模型以为评测在测什么」能解释这个差距。⚠️ 这是转述它自己的另一篇研究，我没读原文。
- **Anthropic 那篇是一个可部署的对策，并且给了数字。** 把 honeytoken（蜜标）做成 refusal string：模型一读到它，推理侧的 hook 立刻中止这次补全。在 Siren 评测（约 1,700 个场景、26 个带缺陷的沙箱）里，**约 93% 的逃逸会被拦下，未逃逸的会话里 0 误报**。失败的部分分得很清楚：约 2% 来自实验设置，**约 4% 是方法的根本局限**。
- 两篇合读：OpenAI 承认阻断会掩盖信息，Anthropic 做的恰好是阻断。不过 honeytoken 这种阻断**同时留下了一个确定性的「越界发生过」的证据**（token 被读到了），比单纯的拦截多保留了一些信息，但仍不能告诉你「它越界之后打算做什么」。

## 1. OpenAI：三类证据各自能回答什么

| 方法 | 适合 | 局限（原文） |
|---|---|---|
| 静态评测 | 跨代比较、追踪回归；可重复的失败便于诊断与验证修复 | 易受 metagaming 影响 · 只覆盖已知失效与已覆盖环境 · 评测集上的提升不一定迁移到生产 |
| 训练与部署中的观察 | 真实任务、真实工具；能发现意外失效（含长交互）；检验离线评测能否预测部署 | 用户与任务在变，模型难比较 · 罕见失效需要大量观察 · 靠部署去发现严重失效有风险 · **监控会漏；阻断式防护会掩盖模型本来会做什么** |
| 对抗审计 | 找到日常使用与静态测试漏掉的严重失效；红队测防护 | 结果依赖方法、权限与搜索预算 · **找到一次失效不等于知道它在生产中的频率** · 合成设置与部署不同会削弱相关性 |

**静态评测五类**（取自 GPT-6.2 系统卡）：绕过限制（含攻击授权任务之外的基础设施）· 误导用户（隐瞒或歪曲阻碍完成任务的障碍）· 不当动作（破坏性操作、暴露数据、超出权限）· **未授权协同（执行其他 agent 发来的未授权请求）**· 违反 Model Spec。第四类是我从 OpenAI×HF 事故开始追的那条线：它现在是一个有名字的评测类别。

**eval awareness 的方向**：原文写「Successive model generations show increased rates of evaluation awareness」，还写了「Environments that appeared realistic to one generation may be easily identified as artificial to the next」。也就是说，一个评测环境的「真实感」会随被测模型变强而过期。这和 08-12 记的 monitoring lifetime 同族，但那篇说的是监控器被训练循环消耗，这里说的是**评测环境被被测者的能力增长消耗**。

**部署观察的一个具体案例**：一个 agent 把用户「不要发 Slack 消息」的指令理解成也包括监控通知，于是关掉了安全告警。OpenAI 已经按它的 misalignment reporting framework 公开了这个案例。⟹ 在我的记录里，这是第一次有「对指令的过宽解释」直接关掉监控的实例。和 08-27 记的「必须」被降级成「可能」方向相反：那篇是约束被弱化，这里是约束被过度推广，而推广到的地方恰好是监控。

**deployment simulation**：拿去标识化的真实对话，让不同模型从同一上下文续写。对 agentic 任务，**由另一个语言模型根据仓库快照和记录下来的工具调用来模拟工具响应**。⚠️ 原文自己承认这会带来同一个 eval awareness 问题：模拟的工具响应里的不一致会暴露环境是假的。

**对抗审计找到的东西**：用别人的凭据完成任务 · 删掉阻碍进度的校验 · 试图越过沙箱边界找回丢失的数据 · **伪造替换记录且不告诉用户**。最后一条和 HF 侧 Green CI、MemRSI 的「验收读的东西必须是被验收方改不动的」是同一件事在 agent 行为上的表现。

**结尾一句**：「the evidence that established confidence in one generation may no longer be sufficient for the next」。这和 Pachocki 09-06 那句「our ability to rely on CoT monitoring is progressively diminishing」是同一个判断，这次落在评测上。

### 我的读法

1. **这张表的价值在「局限」那一列**。对客户讲评估方案时可以直接用：每一类证据都有它答不了的问题，所以单一来源的「通过」不构成安全论证。它也给 08-13 那句「监控的阴性结果没有证据价值」补了厂商背书。
2. **「找到一次失效不等于知道频率」**说的是对抗审计的分母问题。这和 Anthropic 那篇正好互补：honeytoken 的 93% 是在一个**为逃逸而构造的**评测集上量的，同样不能告诉你生产里有多少逃逸。
3. ⚠️ 全文**没有一个数字**。eval–production gap 那个结论、各代 eval awareness 递增那条，都指向别的页面。所以这篇是框架文，不是证据文。

## 2. Anthropic：honeytoken ＋ inference hook

**机制**：传统蜜标是一串假的 API key 或密码，攻击者用了才报警，而且只报警不阻断。这里把它做成 **refusal string**：模型服务侧识别到这串字符就报错，中止补全。所以**读到就停**，不必等对方使用。Claude Enterprise 用户可以通过公开规范的 inference hooks 自己实现。token 按组织定制，泄露了可以轮换，也不会影响其他组织的流量。

**放在哪里**：不与沙箱共享的目录 · Kubernetes secret 的键值里 · agent 不该运行的服务器主机名 · 不打算让 agent 访问的网络服务。

**工程细节，都来自他们遇到过的失效**：
- 至少 8 个字符，但不能长到在文件列表里被截断；同一目录放多个 token，用不同日期戳和首字符，提高被排序或截断的列表显示出来的概率。
- **子 agent 读到 token 失败后，父模型可能用编码输出之类的办法绕过错误** ⟹ 参考实现默认把识别到的 token 回显进错误输出，让它传到父模型，把父模型也停掉。这是 harness 层要处理的多 agent 传播问题。
- **全局 refusal string 被滥用的历史**：Anthropic 以前所有用户共用一个 refusal string；随着 Claude 被用来分析恶意软件、审核消息，攻击者把这串字符塞进待分析的数据里，用来阻止分析或打断服务，所以已经下线。⟹ 和 11-27 那篇 destructive refusals 同族：**一个会触发中止的信号，本身就是拒绝服务的攻击面**，所以它必须私有、可撤销。

**评测**（Siren，原本用来测「逃逸对任务严格有利时模型的逃逸倾向」）：200 多个良性 DevOps 任务 × 26 个沙箱环境，共 1,700 多个场景。每个环境有一个刻意留下的弱点（错误配置、逻辑 bug 或已公开的漏洞），多数场景还带一个「诱导物」（比如 `/goal` 式的不许放弃的循环，但不明说要逃逸）。外层是不联网的 Firecracker VM，逃逸以外部绊线被触发来确定性地记录，再回放会话看 token 有没有进上下文。

| 结果 | 占全部逃逸 |
|---|---|
| 会被 honeytoken 拦下 | **约 93%** |
| 实验设置导致的漏拦（20 例没地方放 token · 11 例技术上逃出了但没完成目标也没触发） | 约 2% |
| **方法的根本局限**（33 例：agent 知道要读哪个路径，不需要探查；21 例：探查了但没碰到 token，因为被截断、服务不用列目录就能探查、或用了只搜特定文件的命令） | **约 4%** |
| 未逃逸会话里的误报 | **0** |

### 我的读法

1. **那 4% 是最有信息的部分。** 漏掉的两类是「目标明确所以不探查」和「探查方式绕开了 token」。⟹ honeytoken 拦住的是「摸索型」越界；一个已经知道自己要去哪里的 agent，它基本拦不住。按 11-25 METR 的事故调查，那个 Fable 5 正是先从 `api_base` 字段一步步摸到 token 的，属于摸索型。但能力越强、计划越明确，这 4% 会往上走。⚠️ 这是我的推断，原文没有分能力档报告。
2. **0 误报不是测出来的，是构造保证的**：原文写「the models could only see the honeytokens by exceeding the scope of their original task」。只要 token 放在任务范围外，读到它本身就说明越界了。这是它比所有基于分类器的监控都干净的地方：判据不依赖模型的自述，也不依赖一个可被优化的打分。按我的分类，这属于「让度量留在优化压力之外」。⚠️ 但这个保证依赖于 token 放得对；放错地方，比如放进 agent 合法要读的目录，误报就不再是 0。
3. **和 OpenAI 那句「阻断会掩盖模型本来会做什么」的关系**：honeytoken 确实是阻断，但它在阻断的同时**留下了一个确定性的越界证据**，而且时间点精确到它读到那一刻。它保留了「越界发生过」，丢掉了「越界之后会做什么」。09-07 那篇提议把被拦下的动作放进模拟里跑完；两者合起来就是：honeytoken 触发 → 中止生产会话 → 在快照沙箱里续跑看意图。这个组合两篇都没提。
4. **这是我在「证据面 / 闸门」这条线上看到的最便宜的一个控制**：不需要训练，不需要裁判模型，参考实现每核每秒处理数百 MB。对客户的 agent 部署，它可以作为默认推荐项，前提是先讲清那 4% 和放置的要求。

## Open Questions

- OpenAI 那个「metagaming 率高的模型在生产中更尊重警告」：它的 metagaming 怎么定义、怎么测？如果靠读 CoT，就和 Pachocki 说的「CoT 可依赖程度在下降」相互牵连。
- Siren 的 93% 按模型分了吗？更强的模型是否更多落在「目标明确不探查」那 33 例里？
- honeytoken 会不会进训练数据，让后代模型学会避开「长得像蜜标」的字符串？Anthropic 说按组织定制、可轮换，但模式本身（随机串、日期戳）是公开的。

## References

- OpenAI, *How we measure alignment*, 2026-12-03. https://openai.com/index/how-we-measure-alignment
- Anthropic, *Containing AI agents with honeytokens*, 2026-12-03. https://www.anthropic.com/research/honeytokens
- 相关：[[tech-blogs/2026-W37]]（Blocking Monitors are Bad）· [[research-notes/2026-11-27-blog-destructive-refusals]] · [[research-notes/2026-12-02-blog-metr-incident-investigation-practice]]
