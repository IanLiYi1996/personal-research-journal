# Anthropic：没有通用 bug oracle 时怎么找逻辑 bug（Finding logic bugs without general-purpose bug oracles）

> **来源**：[Anthropic Research — Finding logic bugs without general-purpose bug oracles](https://www.anthropic.com/research/finding-logic-bugs)（Marius Fleischer、Alex Matrosov、Nicholas Carlini、Milad Nasr；页面 `datePublished` 2026-12-02，经页面核对不是 sitemap relastmod）
> **取文**：`curl` 直接拿到 236 KB HTML，去标签后 27,850 字符；图的数字取自 `<img alt>`（图注里写全了每根柱子的值）
> **所属**：[[tech-blogs/2026-W49f]]
> **Tags**: #安全 #agent-harness #验证 #评测方法

## TL;DR

- 内存安全 bug 有 sanitizer 这种「通用 oracle」，逻辑 bug 没有：它违反的是程序自己的、通常没写出来的不变量。文章拿 LLM 去补这个缺口，测了四种做法。
- **基准设计**：21 个 2016–2026 年公开的历史逻辑 bug（SQLite 9 / zstd 3 / brotli 1 / image-png 8）。只给未打补丁的源码，模型要提交一个能触发 bug 的输入；**判分是拿这个输入在打补丁前后两个版本上跑，行为（返回值或输出）不同就算成功**。每次运行最多提交 1,000 个输入，**运行期间不给任何反馈**，跑完才判分。每种做法跑三次，分 blind（不告诉不变量）与 informed（告诉被违反的不变量）两种设定。
- **结果一：简单的赢了。** Mythos 5 上（图 1）：LLM 当 fuzzing oracle **1 / 0**（informed / blind）· LLM 驱动符号执行 **13 / 0** · **Claude Code 里的 agentic code review 20 / 11** · 非形式化正确性证明 **21 / 8**。符号执行那 13 个，作者自己说是 LLM 写 harness 时读源码看出来、直接提交的，符号执行引擎只确认了其中 2 个，没有额外贡献。
- **结果二：模型代际差距主要出在「逻辑 bug」这一类。** agentic code review、blind 设定下（图 2）：Sonnet 4.5 **1/21** · Opus 4.5 **5** · Opus 5 **9** · Mythos 5 **11** · Mythos 5.2 **15**；基准外经核实的其他 bug，4.5 代 17–18 个，Mythos 5.2 **241 个（其中逻辑 bug 216）**；而 spec conformance 类 bug 各代都在 14–24 之间，基本不变。
- **记忆污染单独测过**：不给源码、直接问每个 bug。4.5 代一个都不记得；Sonnet 5 记得 3 个，「与它声称记得我们编造的 bug 的频率差不多」；Opus 5 及以后记得 2016–2024 年那 10 个里的 8–10 个，2024 年后 11 个里最多 1 个。对 9 个所有模型都不记得的 bug 单列结果：4.5 代与 Sonnet 5 是 0–1 个，Opus 5 及以后 2–5 个。
- **0-day**：Caliptra（开源硅信任根，纯 Rust、经过多轮审计）的 ROM 固件更新流程里有一个 TOCTOU：先从暂存区读一遍做校验、扩展 PCR，再从**同一地址**读第二遍装载 ⟹ 同芯片上被攻破的组件可让信任根执行从未校验过的固件（CVE-2026-11835，已修）· macOS `DesktopServicesHelper` 按「调用方是否在沙箱里」决定信任，而任何进程都能用一个非特权调用把自己沙箱化 ⟹ 任意本地用户可拿到非 SIP 文件的所有权、起 root shell（CVE-2026-43783，已修）· 用非形式化证明法「证明 safe Rust 是类型安全的」，找出几十个类型安全问题 · 同法找出 eBPF verifier **一百多个** soundness bug，其中一个：verifier 用「指向 map value 的指针不可能为 0」推断 `ptr != 0` 恒真，却把这条规则也套到了只比较低 32 位的 `w1 != 0` 上 ⟹ 被认定「不会执行」的分支实际会执行、不被检查（CVE-2026-98041，commit e51179a4e0 修复）。

![图 1：四种技术在 21 个历史逻辑 bug 上的结果（Mythos 5，informed / blind）](2026-12-03-blog-anthropic-logic-bugs/fig1-techniques.png)

![图 2：agentic code review，blind 设定，九个模型](2026-12-03-blog-anthropic-logic-bugs/fig2-models.png)

## 方法设计里值得抄的三处

1. **判分完全不依赖模型自述。** 「补丁前后行为不同」是一个外部、可重放的检查；作者明说它假设「能造出有效输入的技术必然已经推出了被违反的不变量」，并说明这些补丁只改动该 bug 的代码路径，所以行为差异意味着输入走到了那条路径。这与 [[research-notes/2026-11-26-blog-anthropic-rust-migration-verifier]] 里「只记差异形状、不读文本」是同一个思路：用两个版本的行为差当 oracle。
2. **运行期零反馈。** 1,000 次提交机会但看不到任何一次的结果，堵住了「拿评分器当搜索信号」这条路，也就是 Gaming Without an Attacker 测出的那类失效（选择压力本身就产生作弊）。
3. **记忆污染用一个对照量来读。** 「记得 3 个」本身没法解释，配上「声称记得编造 bug 的频率」才知道 Sonnet 5 那 3 个接近噪声底。这比只报「记得 N 个」多一步，成本很低。

## 我的读法

- **「简单的赢了」是 harness 线上又一个数据点，但方向是减法。** fuzzing 与符号执行两种做法都把 LLM 的发现硬塞进预定管道（必须写成 assert、必须经 SMT 求解器），作者把落后归因于「LLM 必须通过预定路径交付发现，而不是自己选工具」。这接上 W48b 记的 Freehand（只给 bash＋可编辑 transcript，11 个前沿设置全胜官方 harness），也接上 Latent Space 那句「进步表现为你能删掉多少 harness」。⚠️ 但这里的比较对象是专门搭的安全流水线，不是通用 agent harness；「Claude Code 赢」应读作「在这个任务上，给 agent 自主选工具比限定管道好」。
- **非形式化证明这个做法本身值得记。** 它要求 agent 写一份带定理、引理、假设的「正确性证明」，但证明对不对不重要；**每一个无法从代码里得到支持的论断，都被转成一个具体输入去跑**。也就是把「我相信这里成立」系统地变成「这里有一个可测试的猜测」。eBPF 一百多个、Rust 几十个都来自这个做法。我认为这比 agentic code review 更可迁移，因为它给了 agent 一个结构化的「去哪里找」。
- **三个 0-day 有两个是「闸门」本身的 bug，形状与我记过的完全一致。**
  - eBPF verifier 是一个把 soundness 当前提的准入闸门，而 bug 是规则在 32 位比较上的适用范围写错了 ⟹ 与 W36 记的「闸门的语义与它的实现不一致」（`CGI.pm param()` 不区分 GET/POST、`NO_PROXY` 后缀匹配）同形，这次落在内核里。作者原话：「out of several thousand lines of code, this one rule, which was added in 2020, was missing the check」。
  - macOS 那个按「是否沙箱化」决定信任，而沙箱化是调用方自己能宣布的属性 ⟹ 授权依据是一个可自证的属性。这与 EAL-Bench 的「记录有有效来源仍可能带错 scope」、以及我追的「不能信自我报告」是同一类问题，只是对象从模型换成了进程。
  - Caliptra 的 TOCTOU 是「验证的对象」与「使用的对象」不是同一份 ⟹ 与 Markdown Is Not a Firewall 里 agent「自测通过而隐藏测试不到一半」同一个结构：验收读的东西不是被交付的东西。
- **同一天 NSA 的 PQC 通告专门点了「固件签名与硬件信任根」难以在设备生命周期内更新**（见 [[tech-blogs/2026-W49f]]），而本文第一个 0-day 恰好在开源硬件信任根上。两件事互不引用；我只记这个巧合，不推断关联。

## 保留

- **模型曲线不单调，且作者没讨论。** 基准外 bug：Mythos Preview **118**、Mythos 5 **54**、Mythos 5.1 **92**、Opus 5.5 **34**、Mythos 5.2 **241**。Mythos 5 比它之前的 Preview 少一半，Opus 5.5 比 Opus 5（33）几乎没多。正文只说「趋势线」。我能想到的解释（运行次数少、目标程序不同、Preview 与正式版的配置差异）都没被测过。
- **基准外的「经核实 bug」由 LLM judge 判真并去重**，不是人工复核；316 个里 189 个在新版本里已修或已为维护者所知，余 127 个「正在报告」。所以 241 / 216 这些数应读作「LLM judge 认为是真且不重复的」。
- **blind 比 informed 在基准外找到更多 bug**（agentic code review 54 vs 15，非形式化证明 33 vs 9）。合理解释是告诉不变量会把搜索收窄到那一个 bug，作者没有讨论；但它意味着「人类给不变量」这种辅助有代价。
- 21 个 bug 的样本小，每种做法三次运行、只报总数，没有区间。
- 作者方即模型方；文章没有和非 Anthropic 模型比较。

## Open Questions

1. Mythos 5 < Mythos Preview 的那一半差距从哪来？如果是运行次数或随机性，那么「代际趋势」这张图需要误差棒才能读。
2. 非形式化证明法在 agent 自己的代码（而不是被审代码）上能用吗？也就是让 agent 对自己的交付物写「正确性证明」，把每个无法支持的论断变成测试。这正是 Green CI / Markdown Is Not a Firewall 里缺的那一步。
3. eBPF 一百多个 soundness bug 被逐个修，verifier 的规则集本身有没有因此改变写法（例如按比较宽度分开声明规则）？如果只是逐个补，同类问题会在下一条规则上再出现。

## References

- [Finding logic bugs without general-purpose bug oracles — Anthropic Research](https://www.anthropic.com/research/finding-logic-bugs)
- 相关笔记：[[research-notes/2026-11-26-blog-anthropic-rust-migration-verifier]] · [[research-notes/2026-12-02-blog-metr-incident-investigation-practice]]
