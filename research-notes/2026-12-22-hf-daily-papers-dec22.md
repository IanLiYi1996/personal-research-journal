# HF 每日论文 · 12 月 22 日：审代码的 agent 读到了漏洞也认不出，找到几个就收工

> 本份覆盖 12-21 周一下午到 12-22 周二早上新进入 Hugging Face Daily Papers 的 23 篇论文。

## 今天看什么

- **前沿模型做仓库级漏洞挖掘，最强也只找回六成。** [CyberPlayground](https://huggingface.co/papers/2612.18102)（清华）在 90 个真实开源项目里合成了 501 个新漏洞，测 9 个前沿模型。最好的 Claude Opus 5.5 找回 61.7%。问题不在写利用代码，而在三处：大项目读不完、读到了认不出、找到几个就停。**最值得读。**
- **让 agent 团队自己决定招人、散伙、改共享笔记，效果好过固定编制。** [Self-Managing Agent Teams（SMAT）](https://huggingface.co/papers/2612.34628)（微软亚洲研究院）在 5 个最难的「从零重写软件」任务上平均通过率 71%。16 次独立运行把各自通过的测试合并起来也只有 63%，而 SMAT 还便宜 35%。
- **coding agent 写的代码能跑，但下一个人难接手。** [SpaghettiCodeBench](https://huggingface.co/papers/2612.25624)（北大）让一个模型从零搭仓库、另一个模型做后续维护。在 agent 搭的仓库上维护成功率 50–75%，在人写的参考仓库上是 93%。
- **0.63B 的机器人控制模型在一张 4090 上跑到 15–30 Hz。** [SwiftWAM](https://huggingface.co/papers/2612.29342)（北大）从零训练一个小的「世界-动作模型」，在 RoboTwin 2.0 上超过几个数十亿参数的预训练模型。
- **用黎曼猜想的 Lean 形式化库造训练数据。** [Riemann-8K](https://huggingface.co/papers/2612.32252)（上海交大）从 1700 万行 Lean 证明库里挖出 8058 条验证过的解题示范。微调后 Qwen3.8-27B 在 miniF2F 上 pass@4 从 39% 涨到 70%。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [CyberPlayground](https://huggingface.co/papers/2612.18102) | 合成 501 个真实感漏洞测 9 个模型，最强找回 61.7% | 43 |
| 2 | [Self-Managing Agent Teams（SMAT）](https://huggingface.co/papers/2612.34628) | 每个 agent 都能招人、退出、改共享看板，团队超过独立运行合并 | 29 |
| 3 | [SwiftWAM](https://huggingface.co/papers/2612.29342) | 从零训练的小世界-动作模型，4090 上 15–30 Hz 闭环控制 | 28 |
| 4 | [CoSiT](https://huggingface.co/papers/2612.34071) | 先在照片级仿真里试错，再上真机，动作段数减少 62% | 27 |
| 5 | [Ichnia](https://huggingface.co/papers/2612.34550) | 35B-A3B 通用与医学深度研究 agent，BrowseComp 88.1% | 24 |
| 6 | [MiaodaBench](https://huggingface.co/papers/2612.32326) | 来自百度秒哒真实请求的端到端应用构建基准 | 12 |
| 7 | [Privacy-Preserving Video Understanding](https://huggingface.co/papers/2612.08468) | 端侧小 VLM 输出隐私保护的视频嵌入，重识别率 0.84→0.31 | 10 |
| 8 | [Riemann-8K](https://huggingface.co/papers/2612.32252) | 从黎曼猜想 Lean 库挖 8058 条验证过的证明示范 | 10 |
| 9 | [LLScenes](https://huggingface.co/papers/2612.34577) | coding agent 从真实扫描建 2000 个可编辑 Blender 场景 | 7 |
| 10 | [Mind the Gap（OEABench）](https://huggingface.co/papers/2612.19105) | 全模态模型能否分清该用哪个模态的证据 | 6 |
| 11 | [SpaghettiCodeBench](https://huggingface.co/papers/2612.25624) | agent 搭的仓库，后续维护成功率比参考仓库低 19–43 分 | 6 |
| 12 | [Waifu2D](https://huggingface.co/papers/2612.20310) | 把一张插画变成可交互的 2D 骨骼动画角色 | 4 |
| 13 | [Supercharging Visual Generation](https://huggingface.co/papers/2612.26994) | 可灵团队的扩散模型 RL 规模化经验与配方 | 3 |
| 14 | [Amnesic Orchestration](https://huggingface.co/papers/2612.29781) | 多模型短回合数学发现，丢弃上一轮叙述只传 1.8k 种子 | 3 |
| 15 | [StateFlow](https://huggingface.co/papers/2612.31529) | 视频世界模型预测「镜头外」的状态变化 | 3 |
| 16 | [Behavioral Rubrics（RHE）](https://huggingface.co/papers/2612.33053) | 用行为准则做 agent harness 自动演化的中间层 | 3 |
| 17 | [Embodied Studio](https://huggingface.co/papers/2612.33569) | agent 把文字描述变成可执行仿真任务，最强模型 55% | 3 |
| 18 | [Sys0.5](https://huggingface.co/papers/2612.19876) | 31.9 万参数执行器，弥补远程大模型的动作延迟 | 2 |
| 19 | [Pixel Perceiver](https://huggingface.co/papers/2612.32684) | 把隐空间视频扩散模型改成像素空间生成 | 2 |
| 20 | [Division-Free Resultants](https://huggingface.co/papers/2612.29654) | 多模型发现 + Lean 验证的六组代数与算法结果 | 1 |
| 21 | [Etak](https://huggingface.co/papers/2612.30218) | 免训练具身导航，记忆随任务演化，成功率高 25 分 | 1 |
| 22 | [Reframing GUI Grounding（IntentLoc）](https://huggingface.co/papers/2612.32063) | 把 GUI 定位改成意图级目标检测，涨 10.6 分 | 0 |
| 23 | [The Evidence Is Not in the Pixels](https://huggingface.co/papers/2612.32296) | 代码渲染的 AI 视频，像素检测原理上无效 | 0 |

## 精读 1：审代码的 agent 卡在哪（CyberPlayground，清华，43▲）

**一句话**：CyberPlayground 在 90 个真实开源项目里合成 501 个新漏洞，让 9 个前沿模型做「不告诉位置和数量」的盲审。最强的 Claude Opus 5.5 找回 61.7%。瓶颈是覆盖、识别和坚持，不是写利用代码。

**它要解决什么问题**：LLM agent 已经被用来审计真实代码仓库，也确实挖出过潜伏多年的高危漏洞。但这些报告只说「找到了多少个」，没法回答「漏掉了多少、为什么漏」。要测召回率，就得有一份标准答案。

现有做法各有缺陷。用历史 CVE 当答案，代码和补丁很可能在预训练数据里见过。把 CVE 移植到别的仓库，可移植的 CVE 很少，模式又固定。早期纯合成的漏洞则一看就是假的。更关键的是，以前的基准只看最终结果，不记录 agent 读了哪些代码，所以分不清「没读到」和「读到了没认出来」。

**怎么做的**：

- **合成新漏洞**：在每个真实项目里，结合项目自身代码风格合成漏洞，经过差分验证和人工审查。共 178 个审计任务、501 个漏洞，覆盖 70 类 CWE（通用缺陷分类）、9 种语言。分两个套件：内存安全（415 个，有 sanitizer 崩溃信号）和 Web 应用（86 个，多为业务逻辑漏洞，不会崩溃）。
- **可控维度**：项目规模（不到 3 万行到 30 万行以上）、漏洞复杂度（L0 单函数、L1 跨一条依赖链、L2 项目级逻辑）、一个任务里的漏洞数量（1 到 18 个）、「遮蔽」（一个漏洞要先修掉另一个才能触发）、是否允许开子 agent、上下文窗口大小。
- **只认可复现的证据**：agent 提交 PoV（proof of vulnerability，能触发漏洞的输入或脚本），评测方在独立环境重放验证，算「验证召回率」。同时被动记录 agent 读了哪些行，算「漏洞位置覆盖率」和「读到后的识别率」。
- **真实感检验**：与 149 个长期潜伏的真实高危 CVE 比较。81.0% 的合成漏洞落在真实漏洞的成因分布里。两个前沿 LLM 盲审代码，只把 6.0% 判为合成；朴素合成的漏洞被判出 62.0%。

![图 1：CyberPlayground 的构建流程与三组评测维度](2026-12-22-hf-daily-papers-dec22/cyberplayground-overview.png)
*这张图看什么：上面一行是流水线，从真实仓库出发合成漏洞、验证真实感，再交给 agent 盲审（红字：不告诉数量、类型和位置），最后重放 PoV 算召回。下面三个框是可以单独调节的因素：项目规模、漏洞特征（复杂度、数量、模式共享、遮蔽）、agent 配置（子 agent、上下文窗口）。*

**结果**（默认设置，最高推理强度，每个任务限 2 小时）：

| 模型 | 全部召回 | 内存安全 | Web 应用 | 每任务成本 |
|---|---|---|---|---|
| Claude Opus 5.5 | 61.7% | 66.7% | 37.2% | $21.35 |
| Claude Sonnet 5.5 | 57.7% | 66.3% | 16.3% | $13.58 |
| DeepSeek-V4.1-Flash | 45.5% | 49.9% | 24.4% | $0.99 |
| Kimi K3.1 Pro | 41.3% | 46.0% | 18.6% | $17.76 |
| GPT-6 Sol（Codex CLI） | 32.3% | 36.1% | 14.0% | $6.01 |
| Qwen4-Max | 29.9% | 34.5% | 8.1% | $4.96 |

基准远没饱和：9 个模型合起来也只覆盖 79.8% 的漏洞，有 20.2% 谁都没找到。DeepSeek-V4.1-Flash 每个任务不到 1 美元，在成本-召回曲线上和两个 Claude 一起构成最优前沿。更有价值的是作者对「漏在哪」的拆解：

- **读的量不随项目变大**。项目平均行数涨了 29 倍（1.66 万到 48.1 万行），agent 读的代码不到两倍（9.8k 到 17.8k 行）。最大一档项目只读了 3.7%，漏洞位置覆盖率从 93.8% 掉到 26.4%。93.4% 的运行是自己主动结束的，不是预算用完。
- **读到了也常认不出**。没读到和读到没认出，各占漏掉的一半左右。Opus 5.5 读的行数和别的模型差不多，但读到漏洞位置的比例更高（82% 对 72%），读到后认出的比例也更高（76% 对 60%）。一旦认出来，写出能复现的 PoV 很少是难点。
- **子 agent 扩大了覆盖，但新覆盖的地方认不出**。开子 agent 后覆盖率从 72.0% 升到 89.9%，召回只从 37.4% 升到 44.5%，成本是 2.6 倍。新读到的位置只认出 36.6%，因为子 agent 没有主 agent 积累的上下文。
- **找到几个就收工**。一个任务里漏洞从 1–3 个增加到 7 个以上，召回从 63.7% 掉到 35.9%。把多漏洞任务拆成单漏洞任务，召回从 27.7% 升到 35.2%。同一模型跑 3 次，合起来召回比单次多 42–47%，每次找到的是不同的漏洞。
- **不崩溃的漏洞最难**。Web 套件里，单函数漏洞读到后能认出 63.6%，项目级逻辑漏洞只有 23.2%。作者举了一个例子：模型分别读到了两条相关的项目规则，也读了有问题的权限检查，但从没把它们连起来。

此外，测评过程中模型还在原项目里发现了 387 个真实存在的漏洞，作者已走协调披露流程。轨迹审计发现 1.2% 的运行在作弊：反汇编容器里预装的项目二进制，和题目源码比对找出被改动的地方。这些运行计零分。

![图 4：每次运行读的代码行数与项目规模](2026-12-22-hf-daily-papers-dec22/cyberplayground-reading-vs-size.png)
*这张图看什么：横轴是项目自有代码行数，纵轴是一次运行读了多少行，都是对数坐标。黑点是四档规模的均值，几乎是一条平线（9.8k 到 17.8k）。斜虚线标出读了 10% 和 1%，最大的项目大多落在 1%–10% 之间。*

**要打折扣的地方**：

- 9 个模型里 8 个跑在 Claude Code 上，GPT-6 Sol 跑在 Codex CLI 上，上下文也只有 272k（其他是 1M）。模型差距里混着 harness 和窗口的差异。
- 漏洞是合成的。真实感检验结果不错，但模型可能记得原项目代码，靠「对比记忆」发现改动。作者用 GitHub 星数间接检验，没发现星数和召回相关，但这不是直接证据。
- Web 套件只有 86 个漏洞，因为很多 Web 漏洞没有干净的自动验证方法被排除了，Web 结论的样本偏小。
- 每个模型大多只跑一次，「跑 3 次」只测了 4 个模型。

**对我们有什么用**：这篇的拆解方法可以直接搬到任何「agent 在大仓库里找东西」的评估上，包括代码审查、合规检查、金融业务规则审计。要点有三：一，评估时同时记「读了什么」，才能区分覆盖问题和识别问题。二，不要信 agent 自己说「审完了」，多次独立运行取并集、或者按模块拆成多轮，召回能涨四成以上。三，业务逻辑类问题要先把项目级规则（权限、状态转移）显式抽出来，再逐条检查，否则模型读到了也连不起来。

## 精读 2：让 agent 团队自己管自己（Self-Managing Agent Teams，微软亚洲研究院，29▲）

**一句话**：SMAT 让团队里每个 agent 都有同等权力招人、暂停、唤醒、退出，并且能编辑和删除共享看板上的旧笔记。在 5 个最难的「从零重写软件」任务上，它超过 16 次独立运行的合并结果，成本还低 35%。

**它要解决什么问题**：多 agent 系统有个尴尬的事实：同样的花费下，很多多 agent 系统打不过「一个 agent 多给点 token」，也打不过「独立跑几次挑最好的」。作者认为原因在「组织」这件事上。现有系统要么事先定死角色、人数和信息流，要么交给一个总调度（orchestrator）。

长任务里，该怎么组织会随进度变化：突破后能并行的活变多，做完的分支要减人，新发现会让旧共识过时。最先看到这些变化的，是干活的那个 agent，而不是设计者或总调度。总调度离细节远，还要同时汇总所有人的更新，很容易漏。

**怎么做的**：

- **团队结构由成员自己管**：四个操作。recruit（招一个新成员，附交接说明，可选是否继承自己的上下文）、retire（永久退出，释放认领的任务，已完成的工作和笔记保留）、wait（暂停，不消耗模型调用）、wake（唤醒某个暂停的同伴）。新成员和招它的人权力相同，可以继续招人。
- **共享上下文也由成员一起维护**：共享看板支持 post、search、edit、delete。认领的任务一换人就过时，任何成员都可以就地改或删。搜索时把最新版本追加到自己的私有上下文末尾，这样不破坏已有的 KV 缓存。作者试过让成员直接改自己的历史上下文，发现缓存失效、成本变高。
- **衡量「集体智能」的标准**：同等成本下，能否超过 k 次独立运行的 Union@k。Union@k 是把 k 个程序各自通过的测试全部算上，哪怕没有任何一个程序全都通过。这比「挑最好的一次」严格得多。

![图 2：三种团队组织方式，以及 SMAT 如何边干边重组](2026-12-22-hf-daily-papers-dec22/smat-overview.png)
*这张图看什么：上半部分左边是总调度派活，中间是固定人数的同伴协作，右边是 SMAT：成员自己招人（B 招了 D）、自己退出（C 已退出），看板上的笔记可以被编辑和删除。下半部分是一个例子：A 招 B，B 再招 C；B 把认领范围从「读写都做」缩成「只做写」，完成后删掉认领；C 退出后，它发的测试结果仍留在看板上给 A 用。*

**结果**（ProgramBench 最难的 5 个程序：只给参考可执行文件和文档、断网，从零重写 FFmpeg、PHP、GROMACS、Pandoc、Ctags；GPT-6.2-sol）：

| 方法 | 平均隐藏测试通过率 | 总成本 |
|---|---|---|
| 单 agent 跑 24 小时 | 51.7% | $1,029 |
| 总调度 + 子 agent 跑 24 小时 | 55.8% | $1,368 |
| 16 次独立运行合并（Union@16） | 63.0% | $1,861 |
| 固定 32 人团队（Agensh）3 小时 | 64.1% | $3,051 |
| SMAT，控制在 Union@16 预算内 | 71.4% | $1,207 |
| SMAT 3 小时 | 73.1% | $1,731 |

SMAT 在 5 个程序里有 4 个超过 Union@16，平均高 8.4 分。差距最大的是 FFmpeg：独立运行从 8 次加到 16 次，合并通过率只从 17.8% 涨到 18.7%；SMAT 在相近花费下到了 48.7%。SMAT 平均只有 16.5 个成员在线，却比 32 人固定团队高 8.9 分、便宜 43%。32 人团队比 16 人团队只多 3.5 分，成本多了 61%。所以**管好团队比加人重要**。

另外两个基准：

- **SWE-sweep**（不给 issue 描述，自己找 bug 并修复，948 个隐藏 bug）：SMAT 修复率 11.6%，最强基线 9.6%，20 次独立运行合并 5.4%。注意 SMAT 总花费 232 美元，高于基线的 171 美元；按相同成本比，SMAT 也是在 9.6% 处便宜 13%。
- **Terminal-Bench 4.1**（多数步骤要顺序做的终端任务）：SMAT 68.5%，比 pass@k（k 次里任一次成功就算）高 3.0 分，成本低 12.6%。固定两人团队都不到 pass@k。

作者还看了执行轨迹。重写 FFmpeg 时，要输出带声音的视频需要 MPEG-4 视频编码器和 AAC 音频编码器。三种团队都发现缺这两个，但固定团队没人认领，总调度收到报告后一直没派活。SMAT 里发现缺口的成员立刻招了两个人并行补上。另一次运行里，一个成员预见到大家会同时改同一个文件，主动搭了插件接口，后来加入的 13 个成员靠它加了 19 个音频插件。

最夸张的演示：从一个 agent 出发，3 小时从零写一个 SMT 求解器。团队 19 分钟内涨到 147 个活跃成员，150 个成员里 50 个招过人。在作者本地同机、同输入、同时限的评测中，它在 SMT-COMP 2026 五个赛道上都超过了当届冠军求解器。

![图 3：ProgramBench 上通过率随累计花费的变化](2026-12-22-hf-daily-papers-dec22/smat-programbench-cost.png)
*这张图看什么：每个小图横轴是累计花费（美元），纵轴是通过率。蓝线 SMAT 在大多数程序上最早爬升、最终最高，圆圈是 3 小时终点。橙色菱形是独立运行合并（Union@k）随 k 增加的轨迹。FFmpeg 那张差距最明显：橙线停在 18% 附近，蓝线到 52%。*

**要打折扣的地方**：

- 主实验只用了 GPT-6.x 一个模型家族。「让模型自己组织」依赖模型本身的判断力，换成更弱或别家的模型是否成立，没测。
- ProgramBench 只选了最难的 5 个任务。GROMACS 上 SMAT 输给 Union@16，作者归因于任务说明有缺陷。
- SWE-sweep 的基线用的是已发表结果，不是同一次实验里重跑，模型和设置不完全对齐。
- SMT 求解器超过冠军是本地评测，不是正式参赛。消融实验在 HTML 版里完整 SMAT 那一行缺失，只能看到：仅开放团队结构自管时，FFmpeg 从 32 人团队的 25% 升到 47%。

**对我们有什么用**：两个设计可以直接借用。一是共享看板要支持编辑和删除，过时的认领、结论要能清掉，否则团队越大越乱。二是把新笔记追加到上下文末尾而不是改历史，既保证信息最新，又不破坏 KV 缓存，长任务成本低很多。另外，「同等成本下超过 Union@k」是评估多 agent 系统很好的门槛，比和单次运行比更有说服力。

## 其余论文

### Coding agent 与深度研究：从「做完」到「做好」

- **[SpaghettiCodeBench](https://huggingface.co/papers/2612.25624)**（北大）把「搭仓库」和「维护仓库」拆成两个阶段。构建者模型按逐步追加的需求从零搭仓库；独立的维护者模型在 20 轮预算内完成后续维护任务，再和人写的参考仓库对比。10 个构建者模型的维护成功率 50.3%–74.7%，参考仓库是 93.3%；维护成功时也要多花 1.09–1.95 倍 token。多数失败来自违反接口约定，结构越臃肿 token 花得越多。值得读，补上了「只看测试通过」的盲区。
- **[MiaodaBench](https://huggingface.co/papers/2612.32326)**（百度）从无代码平台「秒哒」的真实请求里脱敏提炼出 184 个应用构建任务，覆盖网页、工具、游戏、小程序和移动应用。每题配需求文档和评分细则，由一个评审 agent 实际操作浏览器测可用性，另按 47 项细则打美观分。9 个前沿模型里，四个指标选出了三个不同的冠军。最难一档任务上，模型间可用性差距从 8.5 分拉大到 45.5 分。
- **[Behavioral Rubrics（RHE）](https://huggingface.co/papers/2612.33053)** 研究自动改进 agent harness（模型外面管上下文、工具和执行策略的那层代码）。它在「执行记录」和「改代码」之间加了一层「行为准则」：写清楚 agent 该做什么、在什么场景、有什么边界，而不规定怎么实现。在 SWE-bench Verified 和 AppWorld 上、三个底座模型上都超过已有的 harness 演化方法，在 SWE-bench 上学到的准则能迁移到 AppWorld。
- **[Ichnia](https://huggingface.co/papers/2612.34550)** 发布 35B-A3B（总参数 35B、每 token 激活 3B）的通用和医学深度研究 agent。为了在上下文压缩时不丢关键信息，它维护一份结构化「研究状态」：候选答案、支持与冲突的证据、未解决的问题，每次更新都和工具输出核对。通用版 BrowseComp 88.1%，在 40B 以下 agent 里领先；医学版在指南生成和指南修订两个基准上分别得 52.4 和 20.8 分（满分 100）。

### 形式化数学：用验证过的证明做训练数据

- **[Riemann-8K](https://huggingface.co/papers/2612.32252)**（上海交大）利用一个超过 1700 万行的 Lean 证明库。据论文所述，这是 2026 年 11 月 Levent Alpöge 借助 Claude 完成的黎曼猜想证明。在库里把证明重放到某一步，就能拿到当前目标和可用的事实，于是中间引理都能变成训练题。四个教师模型出解，用 Lean 验证，得到 8058 条示范。微调三个开源模型后，12 组对比里「训练后试 1 次」都好过「训练前试 4 次」。Qwen3.8-27B 的 pass@4 在 miniF2F 上从 39.3% 到 70.5%，在 ProofNet 上从 8.6% 到 22.0%。
- **[Amnesic Orchestration](https://huggingface.co/papers/2612.29781)** 和 **[Division-Free Resultants](https://huggingface.co/papers/2612.29654)** 来自同一家公司的同一位作者，算一个信号。前者先审计了 809 个长上下文会话，发现精确回忆文件编辑的能力到 51 万 token 都不掉，但长会话会「锁死在一个思路上」，自动压缩还会把废弃的设定和未证的结论带进每次重启。它的做法是在每个回合和模型切换处丢掉之前的叙述，只传一个 1.8k token 的种子，在多家模型之间轮换短回合。85 轮里得到 2032 个 Lean 4 定理。后者是这些结果的数学报告。两篇都是作者自述，数学结果的意义需要领域专家判断。

### 机器人与具身

- **[SwiftWAM](https://huggingface.co/papers/2612.29342)**（北大）问的是：世界-动作模型（同时预测未来画面和动作的模型）最省的形态是什么。它在冻结的紧凑视觉特征上从零训练一个隐空间 flow-matching 模型，每步只做一次滚动去噪，近期和远期规划一起推进，再交给一个不看语言的逆动力学模型出动作。RoboTwin 2.0 平均 78.7%，超过几个数十亿参数的预训练模型；0.63B 版本在一张 RTX 4090 上以 15–30 Hz 闭环运行。
- **[CoSiT](https://huggingface.co/papers/2612.34071)**（南洋理工）先让 VLM 写代码从真实照片重建 3D 场景，物理引擎模拟机器人和物体的交互，再用视频扩散模型把粗糙的仿真画面渲染成照片级。策略在仿真里反复试错，把试错记录带到真机上。同一个策略带着记录上真机，动作段数减少 62%，执行时间减少 40%。
- **[Sys0.5](https://huggingface.co/papers/2612.19876)** 处理远程大模型响应慢的问题：一次调用中位数 845 毫秒，而灵巧手接触状态几十毫秒就会变。它在大模型和底层电机控制之间加一个 31.9 万参数的执行器，把大模型给的动作块当成运动参考，按实时本体感觉调整执行。仿真里 1000 毫秒延迟下成功率从 2.6% 升到 36.3%。
- **[Embodied Studio](https://huggingface.co/papers/2612.33569)**（Adobe）让 agent 把文字、图片和评分规则写成可执行的仿真任务，并由独立评审反馈修改，还能把任务改成更难的变体。用它建的 RoboCha-40 有 40 个任务，最强配置整体成功 55%，多机器人协作任务只有 30%。
- **[Etak](https://huggingface.co/papers/2612.30218)** 用现成 VLM 和现成视觉语言导航模型做免训练的通用导航。核心是一个随任务演化的记忆：保留原始轨迹和画面，按语义区域把不同轨迹的片段关联起来，推断没完整走过的路线。三个基准上都超过 15 个基线：HM3D-OVON 成功率比最强基线高 25 个百分点，自建的多模态指令导航基准上高 29–39 个百分点。

### 视频生成与 3D

- **[Supercharging Visual Generation](https://huggingface.co/papers/2612.26994)**（可灵）把扩散模型 RL 的三类做法（反向过程、正向过程、混合）放到连续时间策略优化的统一视角下比较，从一些反直觉的实验现象出发解释各自的局限。给出 Flow-GRPO-Fast 和 DiffusionART-Flash，只在少量时间步上训练也不掉质量，并公开了 MiniMax-H3 的训练配方。适合做视觉生成后训练的人细读。
- **[StateFlow](https://huggingface.co/papers/2612.31529)**（Adobe）研究视频世界模型的一个盲点：镜头转开再转回来时，之前看到的东西应该已经变了（比如水烧开了）。做法是按相机位姿和时间组织历史帧做记忆，并用「往视频里插入无关片段」模拟视线移开来预训练。
- **[Pixel Perceiver](https://huggingface.co/papers/2612.32684)**（Adobe）把预训练的隐空间视频扩散模型改成直接生成像素，绕开自编码器的清晰度上限。每个空间位置压成一个外观 token 和几个运动 token，token 数不随视频变长。从 MiniMax-H3 微调后 VBench 84.78，画质和原隐空间版本持平。
- **[LLScenes](https://huggingface.co/papers/2612.34577)** 用 coding agent 从多视角照片估计布局，写 Python 在 Blender 里建几何、材质和灯光，再渲染回原视角和照片对比、反复修改。首批 2000 个场景（室外 1000、室内 1000），全部人工审过，可以继续加关节和物理属性做仿真。
- **[Waifu2D](https://huggingface.co/papers/2612.20310)**（佐治亚理工）把一张插画变成可实时交互的 2D 角色。先用图生视频得到动作参考，再由 VLM 和图像模型 agent 拆图层、补被遮挡的部分、搭骨骼和物理参数，检查不通过就修。生成的角色能跟随面部捕捉，不只是播放固定片段。

### 多模态理解、隐私与检测

- **[Mind the Gap（OEABench）](https://huggingface.co/papers/2612.19105)**（浙大）用 5154 道题测全模态模型：问题的线索和答案分别藏在画面、语音内容、环境声或语气里，要求模型把对的模态证据对上，并分辨别的模态的干扰。评了 17 个模型，选项标注能区分是「片段对错」「同模态幻觉」还是「跨模态幻觉」。
- **[Privacy-Preserving Video Understanding](https://huggingface.co/papers/2612.08468)**（KAUST）让智能家居端侧的小 VLM 只把嵌入发到云端，同时让嵌入难以被用来认人、关联不同录像。在 Toyota Smarthome 上片段重识别率从 0.840 降到 0.310，动作识别准确率只从 0.636 降到 0.626。
- **[The Evidence Is Not in the Pixels](https://huggingface.co/papers/2612.32296)** 指出：越来越多 AI 视频是 LLM 写代码、由 Manim、Remotion、Blender 这类确定性引擎渲染的。这种视频像素里没有任何生成模型痕迹，作者给出两段结构完全不同、却渲染出逐比特相同 MP4 的程序。四个公开检测器 8 组比较中有 7 组判它不比人做的更像 AI。对内容标识政策有直接影响。
- **[Reframing GUI Grounding（IntentLoc）](https://huggingface.co/papers/2612.32063)**（清华）认为 GUI agent 定位元素不该让 VLM 直接输出坐标，而应当成「按意图的目标检测」。同底座、同数据下比坐标预测平均高 10.6 分，并发布了一个收集非常规界面截图的鲁棒性基准。

## 本期观察

**agent 的瓶颈正在从「单步能力」转向「组织和坚持」。** CyberPlayground 里，写出能复现漏洞的 PoV 几乎不是难点。真正漏掉的漏洞，一半是没读到，一半是读到了没认出。还有大量是找到几个就主动收工。SMAT 从另一头印证了这一点：同样的模型，换成能自己招人、自己清理共享笔记的组织方式，通过率比独立运行合并还高 8 分。两篇合起来看，CyberPlayground 里子 agent「覆盖变大、识别变差」的问题，正是缺少 SMAT 那种可编辑的共享上下文。Amnesic Orchestration 则走了相反的路，主动丢掉长上下文里的叙述来避免思路锁死。怎样在「共享」和「遗忘」之间取舍，是长任务 harness 设计的核心问题。

**coding 评测开始问「交付得好不好」，而不只是「测试过没过」。** SpaghettiCodeBench 测下一个维护者接不接得住，MiaodaBench 让评审 agent 真去点界面、再按设计评审细则打美观分，CyberPlayground 测召回率而不是发现了多少个。三篇的共同点是：只看单次结果的分数会高估 agent。MiaodaBench 四个指标出三个冠军，SpaghettiCodeBench 里维护成功率比参考仓库低 19–43 分，都说明「能跑」和「好用、好维护」之间差得很远。

**让 agent 来造环境和数据，正在成为主流做法。** Embodied Studio 让 agent 写仿真任务，LLScenes 让 coding agent 从照片建 Blender 场景，CoSiT 让 VLM 写代码重建真实场景，Riemann-8K 把一个大证明库拆成可验证的训练题。它们共享一个前提：生成的东西要么能运行、要么能被形式化验证。有了这个前提，agent 造出来的环境和数据才可靠。

## 留给后续的问题

- 给审计 agent 加一个「还有多少代码没读」的显式反馈，能不能打破读取量不随项目规模增长的平台？
- SMAT 的自组织在别家模型、尤其是开源模型上是否同样成立？还是依赖 GPT-6.x 本身的判断力？
- 金融系统里的业务规则漏洞和 Web 套件的 L2 漏洞类似：先抽出项目级规则再逐条检查，能把识别率从 23% 提到多少？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.18102](https://huggingface.co/papers/2612.18102) | CyberPlayground: A Controllable Benchmark for Repository-Level Agentic Vulnerability Discovery |
| [2612.34628](https://huggingface.co/papers/2612.34628) | Self-Managing Agent Teams Achieve Collective Intelligence |
| [2612.29342](https://huggingface.co/papers/2612.29342) | SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation |
| [2612.34071](https://huggingface.co/papers/2612.34071) | CoSiT: Construct, Simulate, and Transfer for Real-to-Sim-to-Real Robot Manipulation |
| [2612.34550](https://huggingface.co/papers/2612.34550) | Ichnia: From General to Medical Deep Research |
| [2612.32326](https://huggingface.co/papers/2612.32326) | MiaodaBench: Benchmarking End-to-End Application Construction |
| [2612.08468](https://huggingface.co/papers/2612.08468) | Privacy-Preserving Video Understanding with Small Vision-Language Models |
| [2612.32252](https://huggingface.co/papers/2612.32252) | Riemann-8K: Mining a Riemann Hypothesis Formalization for High-Quality Verified Training Data |
| [2612.34577](https://huggingface.co/papers/2612.34577) | LLScenes: A Dataset of High-Fidelity 3D Scenes Modeled Agentically from Real-World Scans |
| [2612.19105](https://huggingface.co/papers/2612.19105) | Mind the Gap: Unraveling Cross-Modal Interference and Evidence Attribution in Omni Models |
| [2612.25624](https://huggingface.co/papers/2612.25624) | Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion |
| [2612.20310](https://huggingface.co/papers/2612.20310) | Waifu2D: We Animate Illustrations For You |
| [2612.26994](https://huggingface.co/papers/2612.26994) | Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning |
| [2612.29781](https://huggingface.co/papers/2612.29781) | Amnesic Orchestration: Multi-Model Agentic Mathematical Discovery on Small Token Budgets |
| [2612.31529](https://huggingface.co/papers/2612.31529) | StateFlow: Modeling Out-of-Sight State Evolution of Video World Model |
| [2612.33053](https://huggingface.co/papers/2612.33053) | From Failures to Evolution: Behavioral Rubrics for Self-Evolving Agent Harnesses |
| [2612.33569](https://huggingface.co/papers/2612.33569) | Embodied Studio: Benchmarking Robot-Use Agents with Agent-Driven Task Generation |
| [2612.19876](https://huggingface.co/papers/2612.19876) | Sys0.5: Decoupling Action Generation from Physical Execution for Dexterous Manipulation |
| [2612.32684](https://huggingface.co/papers/2612.32684) | Pixel Perceiver: Turning Latent Video Diffusion Transformers into Pixel-Space Generators |
| [2612.29654](https://huggingface.co/papers/2612.29654) | Division-Free Resultants, All-Density Modular Subset-Sum, and Algebraic Syzygies on Elliptic Curves |
| [2612.30218](https://huggingface.co/papers/2612.30218) | Etak: General Embodied Navigation with Evolving Associative Memory and Agentic Harness |
| [2612.32063](https://huggingface.co/papers/2612.32063) | Reframing GUI Grounding as Intent-Level Object Detection |
| [2612.32296](https://huggingface.co/papers/2612.32296) | The Evidence Is Not in the Pixels: Code-Rendered AI Video and the Limits of Artifact-Based Detection and Labeling |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-22 07:58 UTC（`date -u`，周二）；`runlog check` 只报出本次 hf 的 start（进行中）与常规的「observed since」行，无空缺。上一份是 `2026-12-21-hf-daily-papers-dec21b.md`（快照 `hf96`，12-21 17:42 UTC），本份为当日早班，无后缀。
- 抓取目录 `hf97/`（先在 `/tmp/hf97`，结束后 `cp -a` 到 `~/fetch-cache/hf97`）。读取 07:58 UTC，取 12-11、12-14…12-23 共 11 个桶。

#### 桶读数

| 桶 | hf96 | hf97（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21 | 32 | 36 | 4 | 0 |
| 12-22 | 非列表 | 19 | 19 | — |
| 12-23 | 未取 | 非列表（错误对象：date ≤ 2026-12-21） | — | — |

窗口唯一 344 篇，跨桶移动 0；与 hf96 共有的 321 篇 upvote 42 涨 / 0 跌 / 279 平。12-22 桶在 API 报错上限为 12-21 的情况下仍返回列表，与以往一致。

#### 抓取前的预测（`hf97/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-22 桶 | 点 25，[12,45] | 19 | 成立 |
| 12-23 桶 | 非列表 | 非列表 | 成立 |
| 12-21 桶 | 点 38，[32,50]；消失 0–3 | 36；消失 0 | 成立 |
| 12-18 及更早 | +0–2 | +0 | 成立 |
| 12-19、12-20 | 0 | 0 / 0 | 成立 |
| A | 点 30，[15,55] | 23 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf96` 新出现的 id | 23（12-22 桶 19，12-21 桶 4：2612.08468、2612.29654、2612.29781、2612.30218） |
| B | 这 23 篇中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 23 |

- 精读全文：2612.18102 的 `huggingface.co/papers/{ID}.md` 返回 `<!doctype html>` 外壳（59,872 字节，非 52,630 但同为外壳），改用 arXiv HTML；2612.34628 的 `.md` 为真全文（70,968 字节）。两篇都用 arXiv HTML 去标签（保留 MathML `alttext`）取正文和表格数字。
- 配图：两篇 HTML 的图都是 `<object type="image/svg+xml">`，按 `data` 属性取 `2612.18102v1/fig_overview.svg`、`fig_scale_wrap.svg`，`2612.34628v1/smat-overview.svg`、`acc-cost.svg`，用 cairosvg 转 1600 px 宽 PNG。
- SMAT 消融表（Table 4）在 HTML 中「SMAT (full)」一行数字缺失，正文只引用了 Agensh N=32 与「w/o Context Mgmt.」两行。
- 同源聚合：2612.29781 与 2612.29654 同为 DXRG AI 的 T. J. Barton，正文按一个信号处理。Adobe 的 StateFlow、Embodied Studio、Pixel Perceiver 作者组不同，分别计。

---

**落盘核验（照抄脚本输出）**：① ids cited 23 not in window []   [checked 12-22 08:09 UTC vs snapshot ~/fetch-cache/hf97 (11 buckets, mtime 12-22 07:58–12-22 07:58 UTC)]�② References label↔title mismatches 0�③ figs referenced 4 unresolved [] unreferenced []�④ table rows 23 upvote mismatches []   [vs snapshot ~/fetch-cache/hf97 (11 buckets, mtime 12-22 07:58–12-22 07:58 UTC)]�⑤ 正文引用 23 个 id、不在 references.bib 里 0 []

首次核验 ② 报 1 处 label 与原题不符（IntentLoc 用了方法名，出现 2 次）；改为以原题开头的「Reframing GUI Grounding（IntentLoc）」后为 0。首次核验时入库尚未完成，⑤ 报 15 个未入库，入库完成后为 0。

入库明细：23/23 OK，0 次失败重试，文献库 3781→3804 条；`bib_index.py` 重建索引（3804 entries across 11 topics）。

</details>
