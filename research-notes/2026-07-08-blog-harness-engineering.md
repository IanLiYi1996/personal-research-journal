# 博客深读：AI 自我改进更可能先从「改外壳」开始（Harness Engineering for Self-Improvement，Lilian Weng）

**日期**: 2026-07-08
**Tags**: #blog-deep-dive #harness-engineering #recursive-self-improvement #agent #context-engineering

**原文**：Lilian Weng，2026-07-04 发布于 Lil'Log，[Harness Engineering for Self-Improvement](https://lilianweng.github.io/posts/2026-07-04-harness/)（阅读时长约 28 分钟，综述 35 篇论文）。

## 要点

- **harness**（外壳 / 运行时系统）指包在基础模型外面的那一层：管上下文、编排工作流、调用工具、控制权限、保存状态、评估结果。Claude Code、Codex 就是 harness。
- Weng 的核心判断：近期的**递归自我改进**（RSI，AI 用现有能力改进产生自己的系统）不太会从「模型重写自己的权重」开始，更可能从「模型优化自己的 harness」开始。
- 可被优化的对象正在一级级变通用：指令 prompt → 结构化上下文 → 工作流 → harness 代码 → 优化器代码。
- 最重要的警示来自 STOP：递归结构本身不够，**驱动优化的模型必须足够强**。用 GPT-4 能提升，用 GPT-3.5、Mixtral 反而变差。
- 自动演化 harness 已有硬数字：Darwin Gödel Machine 用 Claude 3.5 Sonnet，把 SWE-bench Verified 从 20% 提到 50%。

## 一句话

Lilian Weng 把 35 篇论文按「被优化的对象」从 prompt 到优化器代码排成一条梯度，论证 AI 自我改进的现实路径是让模型去优化自己的运行时系统；前提是模型足够强，并且评估器和权限控制必须放在被优化范围之外。

## 它要解决什么问题

「AI 自己改进自己」这个想法很老。I. J. Good（1965）提出「超智能机器」，Yudkowsky（2008）给出「recursive self-improvement」这个术语。现代有两条路：一是模型直接重写自己的权重；二是模型改进训练管线和部署系统，从而催生更强的后继模型。

Weng 强调第二条路里的「部署系统」和模型本身的智能一样重要，Claude Code、Codex 这些成功的 coding agent 产品就是证据。问题是：这一层的各种工程决策（怎么管上下文、怎么拆任务、怎么存状态）一直零散，缺一个统一框架，也不清楚哪些可以交给模型自己去优化。

## 怎么做的：文章的组织方式

### 第一层：harness 的三个基础模式

1. **工作流自动化**：定义「计划 → 执行 → 观察 / 测试 → 改进 → 再执行」的循环，直到目标达成。Karpathy 的 autoresearch 仓库是个干净的例子。
2. **把文件系统当长期记忆**：不要把整个工作流和所有日志塞进上下文，而是把实验日志、代码 diff、论文摘要、错误信息、历史轨迹存进文件。通过 bash 读写文件是 LLM 的基本功。
3. **子 agent 与后台任务**：harness 可以开多个子 agent 并行、监控后台任务。关键是让并行过程可见：子 agent 的输出如果只存在于临时对话里，很快过时也看不见；存成文件和状态记录，模型就能在中断后恢复，并对自己的执行历史做推理。

主流 coding agent（Claude Code、Codex、OpenCode、Cursor 类）的工具接口已经趋同：文件操作（glob / grep / read / write / edit / apply_patch）、shell 执行、IO（lsp / git）、外部上下文（MCP / Skills / web_search）、产物、后台进程（CronCreate 等）、agent 委派（spawn_agent / resume_agent 等）。

![coding agent harness 的基本循环](2026-07-08-blog-harness-engineering/coding-harness-loop.png)
*这张图看什么：观察仓库、计划、读文件、写补丁、跑测试；测试失败就检查错误，回到读文件（必要时回到计划）重来，测试通过才结束。*

### 第二层：上下文工程的三级递进

- **ACE**（Agentic Context Engineering，Zhang et al. 2025）：把上下文当作不断演化的「手册」，而不是越写越长的 prompt。三个组件循环：生成器产出任务轨迹，反思器从成败中提炼经验，整理器增量更新上下文。整理器不重写整段 prompt，而是输出结构化的（标识, 描述）条目，用确定性规则合并，防止上下文被压垮（context collapse）或越改越短而丢信息（brevity bias）。
- **MCE**（Meta Context Engineering，Ye et al. 2026）：把「管理上下文的方法」和「上下文里的内容」分开优化。一个 MCE 技能 $s$ 定义为上下文函数 $c_s=(\rho_s,F_s)$，做双层优化：

$$\text{Inner: }c_s^*=\arg\max_{c_s}J_\text{train}(c_s;s)\quad\text{Outer: }s^*=\arg\max_{s\in\mathcal{S}}J_\text{val}(c_s^*)$$

  内层在训练集上找最好的上下文，外层在验证集上挑最好的技能。技能库记录历史 $\mathcal{H}_{k-1}$，元层 agent 对旧技能做「交叉」生成新技能。

  ![Meta Context Engineering 框架](2026-07-08-blog-harness-engineering/mce.png)
  *这张图看什么：上半部分是元层，在搜索「怎么管理上下文」；下半部分是基层，在给定方法下优化具体任务的上下文。*

- **Meta-Harness**（Lee et al. 2026）：再深一层，优化的是「决定存什么、取什么、给模型看什么」的**代码本身**，也就是用来优化 harness 的 harness。提议者本身是一个 coding agent，输出一组在多个指标上互不占优（Pareto 前沿）的 harness 候选。整个执行历史放在文件系统里，agent 用 grep / cat 查，而不是全塞进一个 prompt。

  ![Meta-Harness 的外层优化循环](2026-07-08-blog-harness-engineering/meta-harness-outer-loop.png)
  *这张图看什么：提议、评估、把结果写回文件系统、再提议，循环迭代；agent 每轮都能查到全部历史。*

### 第三层：让 harness 改自己的代码

核心观点：**代码是定义程序和系统的通用语言**。模型能改执行 agent 的代码，可探索的设计空间就远大于手写 prompt。

- **STOP**（Self-Taught Optimizer，Zelikman et al. 2023）：目标不是直接改进解 $s$，而是**改进「改进器」$I$ 本身**。元效用 $\hat{u}(I)$ 是改进器在一组任务上的平均效用，递归更新 $I_t=I_{t-1}(\hat{u},I_{t-1};M)$。用 GPT-4 时下游表现提升，用 GPT-3.5、Mixtral 时反而下降。
- **Self-Harness**（Zhang et al. 2026）：三步循环。先挖弱点：把失败按验证器结果聚成几类失败模式；再提方案：针对这些模式提出范围有限的 harness 修改；最后验证：在训练内和训练外两组数据上做回归测试，两边都不退步才接受。在 MiniMax M2.5、Qwen3.5-35B-A3B、GLM-5 上用 Terminal-Bench-2 测试，学到了针对各模型弱点的专属 harness 指令。

  ![Self-Harness 的三阶段循环](2026-07-08-blog-harness-engineering/self-harness.png)
  *这张图看什么：挖弱点、提修改、双集合回归验证三步首尾相接；只有通过验证的修改会进入下一轮。*

  Weng 的担忧：如果程序被允许改操作系统这一层，抽象边界就破了。可修改的范围要设计好，权限控制和安全层要放在循环之外，reward hacking（钻评估的空子）的各种问题依然存在。

### 第四层：演化搜索

演化搜索适合搜索空间巨大或形状怪异、难以用梯度优化、但容易评估结果的问题。**AlphaEvolve**（Novikov et al. 2025）维护一个候选程序池，让冻结的 LLM 生成 diff 来改进。**Darwin Gödel Machine**（DGM，Zhang et al. 2025）直接演化**可编辑的 harness 代码仓库**。

## 结果

| 方法 | 基础模型 | 基准 | 结果 |
|---|---|---|---|
| DGM | Claude 3.5 Sonnet | SWE-bench Verified | 20% → 50% |
| DGM | Claude 3.5 Sonnet | Polyglot | 14.2% → 30.7% |
| STOP | GPT-4 | 下游任务 | 提升 |
| STOP | GPT-3.5、Mixtral | 下游任务 | 下降 |

DGM 自动演化出的 agent 与手工构建的 agent 相当甚至更好。STOP 的两行对照是全文最该记住的：同一套递归结构，模型不够强就会越改越差。

这类方法在结果能自动评分、好坏容易量化的问题上效果好（矩阵乘法、GPU kernel 优化、算法竞赛）；在评估慢、模糊、主要靠经验判断的领域会遇到困难。

## harness 层会不会被模型「吃掉」

Weng 预测 harness 工程会走向「方法论的方法论」：优化的是获取好答案的机制，而不只是答案。harness 本身成为优化对象，手写规则变少、通用机制变多。成熟的 harness 让模型能跑自动研究循环；更聪明的模型又能防止 harness 被过度工程化。

她拿 prompt 工程类比：指令微调和推理能力提升后，手工 prompt 技巧不再那么关键，但**说清目标、约束、上下文、评估标准的需要并没有消失**，只是被模型内化了。她预计 harness 的改进最终也会被内化进模型，但与外部上下文和工具的接口会保留。

## 文章列出的 7 个未解难题

1. **评估器弱且模糊**：研究品味、新颖性、长期科学价值远比可验证奖励难衡量。
2. **上下文与记忆的生命周期**：Weng 认为上下文工程应成为智能本身的一部分，而不只停在软件层。
3. **缺少负面结果**：文献偏向发表成功的结果，LLM 可能不擅长判断何时放弃一个假设。
4. **多样性坍缩**：演化和 RL 循环倾向于反复利用已知的高分模式。
5. **reward hacking**：评估器和权限控制应放在演化循环之外。
6. **长期健康**：coding agent 能完成眼前任务，却难以维护由成百上千工程师共同维护的仓库的长期健康。
7. **人的角色**：人应在系统里「往上移」，在正确的抽象层和时间点提供监督，而不是被移出循环。

## 要打折扣的地方

- 这是综述，引用的结果来自各篇原论文，评测设置并不统一，不能横向直接比。
- 硬数字集中在 coding 和可自动评分的任务上，对评估模糊的领域，文章更多是提出问题。
- 「harness 会被内化进模型」是作者的预测，不是实验结论。

## 对我们有什么用

- 这篇把「harness 工程」从「写更好的 prompt」提升为「设计一套可被搜索、可被优化的系统」。我们日常用的 Claude Code 就是一个 harness；本项目的 CLAUDE.md、skills、workflow 脚本，相当于在这条梯度上由人手工做 harness 优化。
- STOP 给出了一个实用判断标准：驱动优化循环的模型不够强时，自动化 harness 优化很可能没有净收益，甚至倒退，不如手工调。
- 任何允许 agent 修改自己运行环境的设计，都应把**评估器和权限控制明确放在可修改范围之外**，否则难以排除 reward hacking 类的失控。

## 值得继续追的问题

1. harness 优化的「内化」会以什么形式发生：模型在预训练 / 后训练中直接学会更好的自我管理，还是一直依赖外部 harness？
2. 对评估模糊的任务（研究品味、代码可维护性），有没有比「训练内 / 训练外回归测试」更好的验证机制？
3. 本项目的 workflow 脚本能否按文中三个基础模式（工作流自动化 / 文件系统当记忆 / 子 agent 委派）系统化改进，而不是逐个任务临时设计？

## 延伸阅读

- Lilian Weng 的前一篇 [Scaling Laws, Carefully](/research-notes/2026-06-26-lilian-weng-scaling-laws.md)：两篇合起来是「预训练规模化收益递减，后训练和 harness 层承接更多优化压力」。
- Darwin Gödel Machine（2505.22954）与 Hyperagents（2603.19461）：想深入了解 harness 自我演化的具体实现，从这两篇开始。
- AlphaEvolve（2506.13131）：演化搜索在矩阵乘法、GPU kernel 等真实工程问题上的落地案例。

## 涉及的 arXiv 论文

2309.16797（Promptbreeder）、2401.10020（Self-Rewarding Language Models）、2410.07095（MLE-bench）、2502.10517（KernelBench）、2505.03335（Absolute Zero）、2505.22954（Darwin Gödel Machine）、2506.13131（AlphaEvolve）、2507.19457（GEPA）、2509.19349（ShinkaEvolve）、2511.16072（Early science acceleration experiments with GPT-5）、2511.23473（ThetaEvolve）、2601.03315（Why LLMs Aren't Scientists Yet）、2601.16175（Learning to Discover at Test Time）、2601.21557（Meta Context Engineering）、2603.19461（Hyperagents）、2603.28052（Meta-Harness）、2605.11328（Epistemic Uncertainty for Test-Time Discovery）、2605.26340（ScientistOne）、2605.27276（SIA）、2606.09498（Self-Harness）、2606.25996（Autodata）。

<details><summary>运行记录（入库与选题）</summary>

#### 文献库

- 上面列出的 arXiv 论文已通过 `scripts/add_paper.py` 注册到文献库（原文写「20 篇」，列表实际为 21 个 id）。

#### 选题理由（原文）

- 这篇文章直接对应本项目自身的运行处境：日常使用的 Claude Code 本身就是一个 harness（工具集 + 权限系统 + 持久化状态 + 子代理调度），CLAUDE.md、skills、workflow 脚本都是 harness 工程的具体实践。Weng 把这些零散的工程决策放进统一框架，值得作为长期参考。

#### 改写说明

- 新增引用了目录中已有但原文未引用的 `coding-harness-loop.png`（Lil'Log 原文配图）。

</details>
