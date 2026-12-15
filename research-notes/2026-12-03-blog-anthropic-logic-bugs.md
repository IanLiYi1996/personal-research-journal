# Anthropic：没有通用 bug 检测器时，怎么让 LLM 找逻辑 bug（Finding logic bugs without general-purpose bug oracles）

> **原文**：Anthropic Research，Marius Fleischer、Alex Matrosov、Nicholas Carlini、Milad Nasr，[Finding logic bugs without general-purpose bug oracles](https://www.anthropic.com/research/finding-logic-bugs)，2026-12-02
> **所属**：[[tech-blogs/2026-W49f]]
> **Tags**: #安全 #agent-harness #验证 #评测方法

## 先说结论

- **最简单的做法赢了。** 让 agent 在 Claude Code 里自己读代码找 bug，或者让它写一份「正确性证明」，远好于把 LLM 塞进 fuzzing 或符号执行流水线。
- **新模型的进步主要体现在逻辑 bug 上。** 不告诉模型要找什么时，21 个历史 bug 里 Sonnet 4.5 只找到 1 个，Mythos 5.2 找到 15 个。
- **找到了真实的 0-day**：开源硬件信任根 Caliptra、macOS 系统服务、eBPF verifier（一百多个 bug）都中招，均已修复。
- **「非形式化证明」这个方法最值得借鉴**：让 agent 写证明，凡是代码撑不住的论断，就变成一个具体输入去跑。

## 一句话

Anthropic 用 21 个历史逻辑 bug 做基准，比较了四种让 LLM 找逻辑 bug 的方法，结果是给 agent 自由选工具的做法（agentic code review、非形式化证明）远胜把 LLM 嵌进固定流水线的做法，并用后者找到了多个真实 0-day。

## 它要解决什么问题

内存安全 bug（越界读写、释放后使用）有 sanitizer 这样的「通用 oracle」（自动判断程序是否出错的检查器）：程序一越界就报警。逻辑 bug 没有这种东西，因为它违反的是程序自己的、通常没写出来的规则（不变量）。例如「校验过的固件和装载的固件必须是同一份」，没有哪个通用工具会替你检查。

文章想知道：LLM 能不能补上这个缺口？哪种用法最有效？

## 怎么做的

**基准**：21 个 2016–2026 年公开的历史逻辑 bug，来自 SQLite（9 个）、zstd（3 个）、brotli（1 个）、image-png（8 个）。

**规则**：

1. 只给未打补丁的源码，模型要提交一个能触发 bug 的输入。
2. 判分方式：拿这个输入在打补丁前后两个版本上跑，行为（返回值或输出）不同就算成功。作者说明，这些补丁只改动该 bug 的代码路径，所以行为差异意味着输入确实走到了那条路径。
3. 每次运行最多提交 1,000 个输入，运行期间不给任何反馈，跑完才判分。这样模型无法拿评分器当搜索信号。
4. 每种方法跑三次。分两种设定：blind（不告诉被违反的不变量）和 informed（告诉它）。

**四种方法**：

- **LLM 当 fuzzing oracle**：fuzzer 随机生成输入，LLM 把它认为的不变量写成 assert 来判断是否出错。
- **LLM 驱动符号执行**：LLM 写 harness，由 SMT 求解器（自动推理约束的工具）找出能触发问题的输入。
- **agentic code review**：在 Claude Code 里让 agent 自己审代码、自己选工具。
- **非形式化正确性证明**：让 agent 写一份带定理、引理、假设的「正确性证明」。证明对不对不重要，**每一个无法从代码里得到支持的论断，都被转成一个具体输入去跑**。

![图 1：四种方法在 21 个历史逻辑 bug 上的结果（Mythos 5，informed / blind）](2026-12-03-blog-anthropic-logic-bugs/fig1-techniques.png)
*这张图看什么：浅色是告诉了不变量，深色是没告诉。前两种流水线方法在 blind 下都是 0；后两种让 agent 自由发挥的方法，即使不告诉不变量也能找到 8–11 个。*

## 结果

**四种方法对比**（Mythos 5，找到的 bug 数 / 21）：

| 方法 | informed | blind |
|---|---|---|
| LLM 当 fuzzing oracle | 1 | 0 |
| LLM 驱动符号执行 | 13 | 0 |
| agentic code review | 20 | 11 |
| 非形式化正确性证明 | 21 | 8 |

符号执行的 13 个要打折扣：作者自己说，这些是 LLM 写 harness 时读源码看出来、直接提交的，符号执行引擎只确认了其中 2 个，没有额外贡献。作者把流水线方法落后归因于「LLM 必须通过预定路径交付发现，而不是自己选工具」。

![图 2：agentic code review，blind 设定，九个模型](2026-12-03-blog-anthropic-logic-bugs/fig2-models.png)
*这张图看什么：深蓝是 21 个基准 bug 找到几个，从 Sonnet 4.5 的 1 个涨到 Mythos 5.2 的 15 个；橙色是基准之外额外找到的真实 bug（右轴），Mythos 5.2 达到 241 个，但中间几代并不单调。*

**模型代际**（agentic code review，blind）：Sonnet 4.5 找到 1/21，Opus 4.5 5 个，Opus 5 9 个，Mythos 5 11 个，Mythos 5.2 15 个。基准之外经核实的其他 bug，4.5 代 17–18 个，Mythos 5.2 241 个（其中逻辑 bug 216 个）。而 spec conformance（不符合规范）类 bug 各代都在 14–24 之间，基本不变。所以新模型的进步主要在逻辑 bug 这一类。

**是不是背过答案？** 作者单独测了：不给源码，直接问模型记不记得每个 bug。

- 4.5 代一个都不记得。
- Sonnet 5 记得 3 个，「与它声称记得我们编造的 bug 的频率差不多」，也就是接近噪声。
- Opus 5 及以后记得 2016–2024 年那 10 个里的 8–10 个，但 2024 年后的 11 个里最多记得 1 个。
- 只看 9 个所有模型都不记得的 bug：4.5 代与 Sonnet 5 找到 0–1 个，Opus 5 及以后 2–5 个。进步不全是记忆。

**找到的 0-day**：

- **Caliptra**（开源硅信任根，纯 Rust、经过多轮审计）：ROM 的固件更新流程有一个 TOCTOU（检查时与使用时不一致）漏洞。它先从暂存区读一遍做校验、扩展 PCR，再从同一地址读第二遍来装载。于是同芯片上被攻破的组件，可以让信任根执行从未校验过的固件。CVE-2026-11835，已修。
- **macOS `DesktopServicesHelper`**：按「调用方是否在沙箱里」决定信任，但任何进程都能用一个非特权调用把自己沙箱化。结果任意本地用户都能拿到非 SIP 文件的所有权、起 root shell。CVE-2026-43783，已修。
- **safe Rust**：用非形式化证明法「证明 safe Rust 是类型安全的」，找出几十个类型安全问题。
- **eBPF verifier**：同法找出一百多个 soundness bug（verifier 放行了本应拒绝的程序）。其中一个：verifier 用「指向 map value 的指针不可能为 0」推断 `ptr != 0` 恒真，却把这条规则也套到了只比较低 32 位的 `w1 != 0` 上。被认定「不会执行」的分支实际会执行，而且不受检查。作者原话：「out of several thousand lines of code, this one rule, which was added in 2020, was missing the check」。CVE-2026-98041，commit e51179a4e0 修复。

## 要打折扣的地方

- **模型曲线不单调，作者没讨论。** 基准外 bug：Mythos Preview 118、Mythos 5 54、Mythos 5.1 92、Opus 5.5 34、Mythos 5.2 241。Mythos 5 比之前的 Preview 少一半，Opus 5.5 比 Opus 5（33）几乎没多，正文只说「趋势线」。运行次数少、目标程序不同、Preview 与正式版配置差异都可能是原因，但都没测过。
- **基准外的「经核实 bug」是 LLM judge 判真并去重的，不是人工复核。** 316 个里 189 个在新版本里已修或已为维护者所知，其余 127 个「正在报告」。所以 241 / 216 应读作「LLM judge 认为是真且不重复的」。
- **blind 在基准外反而找到更多 bug**（agentic code review 54 vs 15，非形式化证明 33 vs 9）。合理解释是告诉不变量会把搜索收窄到那一个 bug，作者没讨论；但这说明「人类给不变量」这种辅助是有代价的。
- **样本小**：21 个 bug，每种方法三次运行，只报总数，没有误差区间。
- **作者即模型方**，没有和非 Anthropic 模型比较。
- **「简单的赢了」有适用范围。** 比较对象是专门搭的安全流水线，不是通用 agent harness；应读作「在这个任务上，让 agent 自选工具比限定管道好」。

## 对我们有什么用

- **评测设计可以直接抄三处**：判分用「补丁前后行为差」这种外部、可重放的检查，不依赖模型自述；运行期零反馈，防止拿评分器当搜索信号；测记忆污染时配一个对照量（「声称记得编造 bug 的频率」），这样「记得 3 个」才有参照。思路和 [[research-notes/2026-11-26-blog-anthropic-rust-migration-verifier]] 一样：用两个版本的行为差当 oracle。
- **非形式化证明可以用在 agent 自己的交付物上**：让 agent 给自己写的代码写「正确性证明」，把每个撑不住的论断变成测试。它比单纯 code review 更好迁移，因为它告诉 agent 该去哪里找。
- **三个 0-day 里有两个是「闸门」本身的 bug**：eBPF verifier 的规则适用范围写错；macOS 的授权依据（是否沙箱化）是调用方可以自己宣布的属性。这和「不能信 agent 自我报告」是同一类问题，只是对象从模型换成了进程。Caliptra 则是「验证的对象」和「使用的对象」不是同一份。

## 还没回答的问题

1. Mythos 5 比 Mythos Preview 少的那一半从哪来？如果是运行次数或随机性，代际趋势图需要误差棒才能读。
2. 非形式化证明法用在 agent 自己的代码上效果如何？
3. eBPF 一百多个 soundness bug 被逐个修后，verifier 的规则写法本身有没有改（例如按比较宽度分开声明规则）？如果只是逐个补，同类问题会在下一条规则上再出现。

## References

- [Finding logic bugs without general-purpose bug oracles — Anthropic Research](https://www.anthropic.com/research/finding-logic-bugs)
- 相关笔记：[[research-notes/2026-11-26-blog-anthropic-rust-migration-verifier]] · [[research-notes/2026-12-02-blog-metr-incident-investigation-practice]]

<details><summary>运行记录（抓取与核验）</summary>

#### 取文

- 页面 `datePublished` 2026-12-02，经页面核对不是 sitemap relastmod。
- `curl` 直接拿到 236 KB HTML，去标签后 27,850 字符；图的数字取自 `<img alt>`（图注里写全了每根柱子的值）。

#### 原笔记「我的读法」中与旧笔记/他文的对照（原文保留）

- 「简单的赢了」是 harness 线上又一个数据点，方向是减法：接上 W48b 记的 Freehand（只给 bash + 可编辑 transcript，11 个前沿设置全胜官方 harness），也接上 Latent Space 那句「进步表现为你能删掉多少 harness」。
- 运行期零反馈堵住的是 Gaming Without an Attacker 测出的那类失效（选择压力本身就产生作弊）。
- eBPF verifier 的 bug 与 W36 记的「闸门的语义与它的实现不一致」（`CGI.pm param()` 不区分 GET/POST、`NO_PROXY` 后缀匹配）同形，这次落在内核里。
- macOS 那个与 EAL-Bench 的「记录有有效来源仍可能带错 scope」是同一类问题。
- Caliptra 的 TOCTOU 与 Markdown Is Not a Firewall 里 agent「自测通过而隐藏测试不到一半」同一个结构：验收读的东西不是被交付的东西。Open Question 2 原文：这正是 Green CI / Markdown Is Not a Firewall 里缺的那一步。
- 同一天 NSA 的 PQC 通告专门点了「固件签名与硬件信任根」难以在设备生命周期内更新（见 [[tech-blogs/2026-W49f]]），而本文第一个 0-day 恰好在开源硬件信任根上。两件事互不引用，只记巧合，不推断关联。

#### 改写说明

- 图 1、图 2 为原笔记已有图片，路径未变，补了「这张图看什么」。
- 四种方法的简述（fuzzing 中 LLM 写 assert、符号执行经 SMT 求解器）取自原笔记「LLM 的发现硬塞进预定管道（必须写成 assert、必须经 SMT 求解器）」一句。

</details>
