# AI-DLC 深度研究：把软件开发流程写成 AI 能照着执行的 Markdown

**Date**: 2026-05-07
**Tags**: #aidlc #ai-coding #methodology #aws #claude-code #kiro #cursor #agentic-se
**Repo**: [awslabs/aidlc-workflows](https://github.com/awslabs/aidlc-workflows) v0.1.8 · ★1553

**原文**：AWS Labs 开源仓库 [awslabs/aidlc-workflows](https://github.com/awslabs/aidlc-workflows)（v0.1.8）；AWS DevOps 博客 [AI-Driven Development Life Cycle](https://aws.amazon.com/blogs/devops/ai-driven-development-life-cycle/)。

## 先说结论

- **AI-DLC 本质上是一份约 25KB 的规则文件** `core-workflow.md`。把它按各家 agent 的约定拷进项目（Claude Code 的 `CLAUDE.md`、Codex 的 `AGENTS.md` 等），agent 就会按固定的软件开发流程干活：先出计划、等人批准、再执行，全程留审计记录。
- **它不是 IDE、不是 SaaS、不是 CLI，也不是 agent**，而是「写成代码的方法论」：不用装任何东西，换哪个 agent 都能用。
- **真正和普通 prompt 模板不一样的，是五条强制纪律**：只追加的审计日志、可断点续跑的状态文件、按需加载且不合规就卡住的扩展规则、两层勾选清单、每阶段结束只给两个选项。
- **AWS 给的提速数字（周期缩短 30–50%）是销售口径**，和 METR 测到的「用 AI 反而慢 19%」放在一起看，关键问题是流程本身的开销何时才能被省下的返工抵消。
- **适合**有合规审计需求的企业和接手老代码的项目；**不适合**一次性脚本和探索性研究。

资料来源：

1. GitHub 仓库里的 `core-workflow.md`（单文件 25KB）和扩展规则目录
2. Issue #182：AWS 官方对「AIDLC 和 Kiro Spec Mode 有什么区别」的答复
3. AWS 内部首讲材料（销售口径，不是第三方测量）
4. 对照样本 [xg-gh-25/SwarmAI](https://github.com/xg-gh-25/SwarmAI)：同期出现、解决相近痛点的另一种做法

---

## 1. AIDLC 的三个核心主张

### 主张 1：「AI 全包」和「AI 打下手」都不行

业界现在两种主流做法：

**AI-Managed（AI 全包）**：把业务意图直接丢给 AI，让它自己开发，没有流程。问题是结果不可靠、说不清为什么这么做，开发者也不知道代码写了什么。

**AI-Assisted（AI 打下手，Copilot 模式）**：AI 只在小任务里补代码，难的部分还是人做。问题用 AWS 的原话说是 "Time saved in coding is **still lost** in other SDLC rituals"——写代码省下的时间，在需求、设计、测试、部署这些环节又吐回去了。

AWS 引用的反面证据是 METR.org 的研究：开发者用 AI 工具反而**慢了 19%**。业界平均提速只有 10–15%，和厂商宣传差了一个量级。

### 主张 2：第三条路是「AI 主导、人把关」（AI-Driven）

> AI **编排**整个开发流程（规划、任务分解、架构建议）。开发者保留**验证、决策和监督**的最终责任。

运作分五步，中间有两道人工关卡：

```
AI 拟定计划 ─▶ 人审计划 ─▶ AI 修订 ─▶ AI 执行 ─▶ 人审结果
              ↑ 关卡 1                          ↑ 关卡 2
```

口号：**Humans steer. Agents execute.**（人掌舵，agent 执行。）

![图 1：AI 出计划、提问、执行，人做关键决策](2026-05-07-aidlc-deep-dive/aidlc-image02.png)
*这张图看什么：AWS 博客里的运作模型——AI 负责出计划、在不清楚时向人提问、执行计划；关键决策始终留给人。（图源：AWS DevOps 博客）*

### 主张 3：方法论不能绑定某个 agent

AIDLC 的 5 条原则：

| 原则 | 含义 |
|---|---|
| No duplication | 规则只在一处维护；支持新工具靠自动生成，不靠维护副本 |
| **Methodology first** | 是方法论不是工具，**用户不用装任何东西就能用** |
| Reproducible | 规则要写到足够清楚，让不同模型产出相似结果 |
| Agnostic | 不绑定 IDE、agent 或模型 |
| Human in the loop | 关键决策必须人确认：agent 提议，人批准 |

部署方式就是把同一份规则文件拷到各 agent 约定的位置：

| Agent | 文件位置 |
|---|---|
| Claude Code | `CLAUDE.md` 或 `.claude/CLAUDE.md` |
| Cursor | `.cursor/rules/ai-dlc-workflow.mdc` |
| Kiro | `.kiro/steering/aws-aidlc-rules/` |
| Codex | `AGENTS.md` |
| Q Developer | `.amazonq/rules/aws-aidlc-rules/` |
| GitHub Copilot | `.github/copilot-instructions.md` |
| Cline | `.clinerules/core-workflow.md` |

触发方式：在对话里说 `Using AI-DLC, ...`，工作流就接管。

---

## 2. 三阶段、按需裁剪的工作流

整个流程分三段：**INCEPTION**（想清楚做什么、为什么做）、**CONSTRUCTION**（按工作单元逐个设计和写代码）、**OPERATIONS**（部署运维，目前还是空壳）。标「ALWAYS」的阶段每次必跑，其他阶段由 AI 判断是否需要。

![图 2：AI-DLC 的三个阶段](2026-05-07-aidlc-deep-dive/aidlc-image03.png)
*这张图看什么：Inception 阶段团队一起细化意图（读现有代码、写用户故事、拆工作单元），Construction 阶段做领域模型、架构组件、生成代码和测试，Operation 阶段用 IaC 建流水线并上线；虚线表示后面阶段可以回到前面。（图源：AWS DevOps 博客）*

仓库里的实际流程更细：

```mermaid
flowchart TB
    Start([Using AI-DLC, ...]) --> WD[Workspace Detection<br/>ALWAYS]
    WD -->|Brownfield 且无产物| RE[Reverse Engineering<br/>8 个产物]
    WD -->|Greenfield 或已逆向| RA
    RE --> RA[Requirements Analysis<br/>ALWAYS · 三档自适应]
    RA --> US{User Stories?}
    US -->|是| US1[User Stories<br/>Plan→Generate]
    US -->|否| WP
    US1 --> WP[Workflow Planning<br/>ALWAYS]
    WP --> AD{Application Design?}
    AD -->|是| AD1[Application Design]
    AD -->|否| UG
    AD1 --> UG{Units Generation?}
    UG -->|是| UG1[Units Generation]
    UG -->|否| Construct
    UG1 --> Construct[CONSTRUCTION<br/>per-Unit Loop]
    Construct --> FD[Functional Design]
    FD --> NFR[NFR Req]
    NFR --> NFRD[NFR Design]
    NFRD --> ID[Infra Design]
    ID --> CG[Code Generation<br/>ALWAYS · Plan→Generate]
    CG -->|下一个 Unit| FD
    CG -->|完成| BT[Build & Test]
    BT --> Ops[Operations<br/>PLACEHOLDER]

    style WD fill:#bbe1fa
    style RA fill:#bbe1fa
    style WP fill:#bbe1fa
    style CG fill:#c5e8b7
    style BT fill:#c5e8b7
    style Ops fill:#fff4c2
```

（brownfield＝在已有代码上改；greenfield＝从零开始的新项目；NFR＝非功能需求，如性能、安全。）

### 2.1 INCEPTION：做什么、为什么

| 阶段 | 何时执行 | 产出 |
|---|---|---|
| Workspace Detection | 每次 | 判断是老项目还是新项目、是否已有逆向文档 |
| **Reverse Engineering** | **只在老项目** | **8 份文档**：业务总览、架构图、代码结构、API、组件清单、跨组件交互图、技术栈、依赖图 |
| Requirements Analysis | 每次 | 按项目复杂度分三档：minimal / standard / comprehensive |
| User Stories | 按需 | 有多类用户或跨多个业务流程时 |
| Workflow Planning | 每次 | 决定后面跑哪些阶段、做多深，输出一张 Mermaid 流程图 |
| Application Design | 按需 | 组件方法、业务规则、服务层 |
| Units Generation | 按需 | 拆成可以并行的「工作单元」 |

**Reverse Engineering 的 8 份文档最值得借鉴**：它把「让 AI 接手老代码」变成了一条固定流水线。

### 2.2 CONSTRUCTION：怎么做，一个单元一个单元来

每个工作单元有 5 步，前 4 步按需，写代码这一步必跑：

```
For each Unit of Work:
  Functional Design     [按需]   数据模型 / 复杂业务逻辑
  NFR Requirements      [按需]   性能 / 安全 / 可扩展性 / 技术栈选型
  NFR Design            [按需]   把非功能需求落到具体设计模式
  Infrastructure Design [按需]   云资源映射 / 部署架构
  Code Generation       [必跑]   先出计划 → 人批准 → 再生成，两段式
End

Build and Test          [必跑]   build / unit / integration / perf / e2e
```

**关键设计**：每个单元的设计和代码都闭环完成后才进下一个，避免一次性吐出一大堆东西。

### 2.3 OPERATIONS

v0.1.8 里还是占位。计划中的功能：部署自动化、可观测性、事故响应、上线前检查。

---

## 3. 五条强制纪律：AIDLC 和普通 prompt 模板的真正区别

### 3.1 只能追加的审计日志（audit.md）

每条记录带 ISO 8601 时间戳，只能往后加。规则原文：

> **CRITICAL**: 永远不要用会 overwrite 的工具修改 audit.md。Capture 用户的 COMPLETE RAW INPUT，**禁止 paraphrase 或 summarize**。

也就是：用户原话必须一字不差记下来，不许改写或概括。格式：

```markdown
## [Stage Name]
**Timestamp**: 2026-05-07T08:00:00Z
**User Input**: "完整的用户原话"
**AI Response**: "AI 的响应或动作"
**Context**: [Stage / decision]
---
```

### 3.2 状态文件（aidlc-state.md）

记录每个阶段的进度和哪些扩展已开启，**用于会话中断后接着做**。这是它和「一个 prompt 出一个结果」做法的根本区别。

### 3.3 扩展系统：按需加载，不合规就卡住

`aws-aidlc-rule-details/extensions/` 下按类别分目录（`security/`、`testing/`），每个扩展两个文件：

- `<name>.md`：完整规则
- `<name>.opt-in.md`：一道选择题，问用户要不要开

**按需加载**：工作流启动时只读 `*.opt-in.md`，省上下文；用户选择开启后才加载完整规则。

**硬约束**：开启后的规则在每个阶段都要检查，**不合规，这个阶段就不能完成**。这是它和「软建议」的本质区别。

目前内置两个：security/baseline 和 testing/property-based。

### 3.4 两层勾选清单

- 计划层：每个阶段内部的步骤
- 阶段层：跨阶段的总进度（写在 `aidlc-state.md`）

规则原文：

> **NEVER complete any work without updating plan checkboxes**.
> 必须在**同一次交互内**勾选 [x]，不能延后。

### 3.5 每阶段结束只给两个选项

每个阶段完成时，AI **只能**给出：

```
[Request Changes]   [Continue to Next Stage]
```

明确禁止 AI 自己发挥出第三个选项。所有阶段的含义一致，人审的习惯才能固定下来。

---

## 4. 目录布局：代码和文档严格分开

```
<WORKSPACE-ROOT>/                   应用代码在这里
├── [project-specific structure]    具体结构由 code-generation.md 决定
│
├── CLAUDE.md / AGENTS.md / .kiro/...   AIDLC 规则入口
├── .aidlc-rule-details/                扩展规则详情
│   ├── common/  inception/  construction/
│   ├── extensions/  operations/
│
└── aidlc-docs/                     只放文档，不放代码
    ├── inception/
    │   ├── plans/
    │   ├── reverse-engineering/    老项目才有
    │   ├── requirements/
    │   ├── user-stories/
    │   └── application-design/
    ├── construction/
    │   ├── plans/
    │   ├── {unit-name}/            每个工作单元一个目录
    │   │   ├── functional-design/
    │   │   ├── nfr-requirements/
    │   │   ├── nfr-design/
    │   │   ├── infrastructure-design/
    │   │   └── code/               只放代码的 Markdown 总结
    │   └── build-and-test/
    ├── operations/                 占位
    ├── aidlc-state.md              状态文件
    └── audit.md                    审计日志
```

---

## 5. 和 Kiro Spec Mode 怎么选（Issue #182 官方答复）

| 维度 | Kiro Spec Mode | AI-DLC |
|---|---|---|
| 阶段数 | 3 个固定（需求 / 设计 / 任务） | **13 个以上**，可按需跳过 |
| 支持的 agent | 仅 Kiro | Kiro / Q / Claude Code / Cursor / Cline / Copilot / Codex / 任何支持 Markdown 规则的 agent |
| 能否定制阶段和提示词 | 不能，写死 | 能，可增减阶段、写自定义扩展 |
| 老代码支持 | Steering 文件提供上下文 | **专门的逆向工程阶段（8 份文档）** |
| 审计日志 | 无 | 只追加的 audit.md + ISO 8601 时间戳 |
| CI/CD 集成 | 无 | GitHub Actions + 自动评估器 |
| 非功能 / 基础设施单独设计 | 无 | 每个单元都有独立阶段 |
| 组织治理 / 扩展 | 无 | 内置 security / testing |

**官方建议**：

> 当需要 **Agent 可移植性、深度设计阶段（NFR / Infra / 多 Unit）、组织级治理（extension）、可复现审计链** 时，用 AIDLC 替代 Kiro spec mode；只在 Kiro 内快速 prototype 用 spec mode 即可。
>
> 它们**可组合**：把 AIDLC 装进 `.kiro/steering/` 就替换或增强 Kiro 内置 spec mode。

注意：在 Kiro IDE 里要选 **Vibe mode** 而不是 spec mode，否则 Kiro 会一直提示你切回 spec mode。

---

## 6. 和 Claude Code：叠加关系

Claude Code 本身是「agent + 工具 + 文件系统访问」，没有开发流程的概念。把 `core-workflow.md` 拷成项目根目录的 `CLAUDE.md`（或 `.claude/CLAUDE.md`），Claude Code 就变成了 AIDLC 的执行器：

```
[Claude Code 原样]
  user prompt → tool calls → file edits

[Claude Code + AIDLC]
  user "Using AI-DLC, ..." 
    → 强制 INCEPTION → 强制人审 plan
    → 强制写 audit.md → 强制两选项完成消息
    → CONSTRUCTION 按单元循环
    → 每一步两层勾选跟踪
```

**Claude Code 自带的 plan mode 和 AIDLC 的计划有什么不同**：plan mode 只是单次任务的规划展示；AIDLC 的计划跨多个阶段，可复用、可断点续跑（aidlc-state.md）、可审计（audit.md）。

---

## 7. 和 SwarmAI：解决不同问题，可以一起用

`xg-gh-25/SwarmAI` 是同期出现的另一种做法：

| 维度 | AI-DLC | SwarmAI |
|---|---|---|
| **形态** | Markdown 规则包，零安装 | 完整桌面应用（Tauri + React + FastAPI），launchd 常驻进程 |
| **解决的问题** | **单次开发缺少流程** | **跨会话会忘事，AI 不会自我改进** |
| **持久化** | `aidlc-docs/` + `audit.md`（人能读的文档） | 4 层记忆 + FTS5 + sqlite-vec + 1500 多次会话转写 |
| **核心机制** | INCEPTION → CONSTRUCTION → OPS 三段 + 强制人审 | 6 个「飞轮」：Self-Evolution / Self-Memory / Self-Context / Self-Harness / Self-Health / Self-Jobs |
| **自动化粒度** | 每阶段 AI 提议、人批准 | EVALUATE → THINK → PLAN → BUILD(TDD) → REVIEW → TEST → DELIVER → REFLECT 8 段流水线 |
| **能否叠加** | 能，是任何 agent 之上的「流程层」 | 底层是 Claude Agent SDK + Opus 4.6，理论上可在 SwarmAI 项目里再装 AIDLC |
| **目标用户** | 工程团队 / PM / SA：方法论、合规、可审计 | 个人 / 小团队：长期积累、个性化、记忆 |

一句话：**AIDLC 让「这一次开发」做对（流程纪律）；SwarmAI 让「第 50 次会话比第 1 次聪明」（记忆 + 自进化）。** 两者是邻居，不是对手。

---

## 8. 和其他主流 AI 编码工具横向比较

（评级为笔者主观判断：强 / 中 / 弱 / 无。）

| 工具 | 流程纪律 | 跨会话记忆 | 多 agent 支持 | 组织治理 |
|---|---|---|---|---|
| **AIDLC** | 强：13+ 阶段 + 强制人审 + 审计 | 弱：aidlc-state 只是状态文件 | 强：不绑定 agent | 较强：扩展系统 |
| Kiro Spec | 中：3 个固定阶段 | 弱：Steering 文件 | 弱：仅 Kiro | 无 |
| Claude Code | 偏弱：只有 plan mode + skills | 偏弱：手动维护 CLAUDE.md / memory | 弱：仅 Claude | 无 |
| Cursor | 偏弱：rules 文件 | 偏弱：rules + .cursor | 弱：仅 Cursor | 无 |
| Copilot | 几乎没有 | 弱：copilot-instructions.md | 弱：仅 VSCode | 无 |
| Codex | 偏弱：AGENTS.md 约定 | 偏弱：AGENTS.md | 弱：仅 Codex | 无 |
| **SwarmAI** | 中：8 段流水线 | 强：4 层记忆 + 转写 | 弱：单一运行时 | 偏弱：skill 系统 |

---

## 9. 客户案例（AWS 内部销售口径，非第三方）

| 客户 | 行业 | 做了什么 | 用时 | AIDLC 用在哪 |
|---|---|---|---|---|
| **HackerRank**（$500M，250 人） | 技术招聘 | AI 监考微服务（眼动 / 物体 / 三角面）+ UI + 报告 | 2 天出原型，4 周上线 | 全流程 |
| **Razorpay**（$7.5B，2700 人） | 印度金融科技 | PHP 单体拆成 Go 微服务（多租户重构，4 个微服务中的 2 个） | 2 天 | 现代化蓝图 |
| **Dhan** | 印度券商 | 6 个核心模块到预生产 | **48 小时**完成原计划 2 个月的工作 | 工程和产品协同 |
| **Healthcare Payer** | 美国医保 | 按领域驱动设计做的生产平台 | 20 小时 | 3 地远程团队 + Amazon Q |

**AWS 自报指标**：

| 指标 | 传统流程 | AIDLC | 改善 |
|---|---|---|---|
| 交付周期 | 周到月 | 小时到天（以「Bolt」为单位） | 缩短 30–50% |
| 缺陷率 | 波动 | 稳定 | 减少 25–40% |
| 开发者满意度 | 传统 | 更聚焦战略 | 提升 20–35% |
| 迭代方式 | Sprint（周） | Bolt（小时 / 天） | 连续流而非批次 |

**怎么看这些数字**：都是销售口径，不是第三方测量。应当看作「有咨询和 workshop 配合下的最好案例」，不是日常水平。

---

## 10. 真正的野心：改组织，不只是改工具

AIDLC 想改写开发流程里每个角色的工作内容：

![图 3：以 AI 为中心的跨职能协作](2026-05-07-aidlc-deep-dive/aidlc-image01.png)
*这张图看什么：AI 在中间，产品、开发、测试、运维等角色围着它一起协作，而不是各管一段。（图源：AWS DevOps 博客）*

| 角色 | 以前做什么 | AIDLC 下做什么 | 重心变化 |
|---|---|---|---|
| **PM/PO** | 写详细需求、协调团队、写用户故事 | 检查 AI 对意图的拆解，批准 AI 提议的单元和 Bolt，修改 AI 生成的 PRFAQ / 非功能需求 | 从写文档转向把关方向 |
| **开发** | 按需求写代码、手动测试调试 | 检查 AI 的领域模型，批准架构决策，实时协同验证 | 从深耕专业转向与 AI 协作和验证 |
| **解决方案架构师** | 设计架构、写技术规范、人工选型 | 检查 AI 的逻辑设计，批准 AI 推荐的模式，引导 AI 做 AWS 服务映射 | 从个人设计转向 AI 辅助协同 |
| **测试** | 手写用例、手动执行、跟踪 bug | 检查 AI 的测试场景，批准测试结果，引导测试优化 | 从被动转向 AI 驱动的主动质量 |
| **DevOps** | 手工流水线、管基础设施、监控告警 | 检查 AI 的部署单元，批准 AI 的基础设施建议，引导运维洞察 | 从被动转向 AI 主动运维 |

几个新概念：

- **Mob Elaboration**：PO / 开发 / BA / 测试 / 运维在 INCEPTION 阶段一起细化需求，取代各职能各自为战。
- **Mob Construction**：开发者「以判断的速度迭代」，从「工单到代码」变成「业务目标到代码」。
- **Bolt**：从意图到可部署产物的最小单位，小时或天级。

---

## 11. 我的判断

### 11.1 创新点不在阶段划分

瀑布、RUP、SAFe、敏捷都拆过十几个阶段。AIDLC 真正新的地方是：

> **把「阶段」写成 AI 能执行、人能审批、能记审计日志的 Markdown 规则，让任何支持规则文件的 agent 立刻获得同样的工程纪律。**

这就是「方法论即代码」：软件开发流程第一次以 AI 能直接执行的形式存在。

### 11.2 最大卖点也是最大依赖

不绑定 agent 是卖点，但只要厂商改了规则加载方式（Kiro 推 spec mode、Claude Code 改 CLAUDE.md 行为、Cursor 改 mdc 格式），AIDLC 就得跟着打补丁。README 里写了 7 种 agent 的安装步骤，维护成本不低。

### 11.3 自报 30–50% 提速和 METR 的「慢 19%」之间的矛盾

- 它**承认** AI 打下手的模式失败了；
- 它**给出**的对策是加流程纪律；
- 但流程本身也有成本：需求阶段、设计阶段、人审关卡、维护审计日志。

**开放问题**：项目要多大、多复杂，流程开销才能被减少的返工抵消？一次性小脚本肯定不需要 13 个阶段。AIDLC 的三档深度（minimal / standard / comprehensive）就是在解决这个问题，但实际效果需要长期跟踪研究。

### 11.4 和学界对 agent 软件工程的反思方向一致

近一年学界（Voyager、SWE-agent、AlphaCode 以及近期的推理 + 反思论文）都在说：「一个 prompt 出一个结果」在复杂工程任务上不行，需要推理、反思、记忆和结构化工具使用。

AIDLC 是工业界的工程化回应：它不研究模型怎么反思，而是**把反思强制拆成显式的阶段和审批关卡**。

### 11.5 适合谁、不适合谁

**适合**：

- 有合规 / 审计要求的企业（金融、医疗、政府）
- 接手老代码的项目（逆向工程的 8 份文档很有价值）
- 跨地域、跨职能的远程团队（audit.md 自动同步上下文）
- 想给团队建立「AI 编码标准流程」的工程组织

**不适合**：

- 一次性脚本、个人小工具
- 探索性研究（边写边改思路）
- 不需要审计的小团队快速迭代

**对我们有什么用**：本仓库的定时 digest 任务本身就是一个「agent 按规则文件执行」的场景。AIDLC 的只追加日志、状态文件续跑、两选项完成消息，对设计 agent 任务的可审计性有直接参考价值；金融类合规场景尤其适用。

---

## Open Questions

1. 号称可复现，那在不同 agent（Claude、Q、Codex）上的产出差异到底多大？
2. `audit.md` 只追加，一年后会不会大到模型上下文装不下？需不需要分片归档？
3. 扩展目前只内置 security / testing，组织级合规（SOX、HIPAA、GDPR）有没有市场化的扩展？
4. Operations 阶段什么时候不再是空壳？AWS 会不会接入 AgentCore / CodeCatalyst？
5. 和 SwarmAI 这类「运行时记忆层」一起用的最佳做法是什么？
6. METR 那个慢 19% 的实验，如果改用 AIDLC 重做，结果会怎样？

---

## References

- **Repo**: <https://github.com/awslabs/aidlc-workflows> (v0.1.8, ★1553)
- **Core workflow**: <https://raw.githubusercontent.com/awslabs/aidlc-workflows/main/aidlc-rules/aws-aidlc-rules/core-workflow.md>
- **Method paper**: <https://prod.d13rzhkk8cj2z0.amplifyapp.com/>
- **AWS blog**: <https://aws.amazon.com/blogs/devops/ai-driven-development-life-cycle/>
- **Issue #182** (vs Kiro Spec): <https://github.com/awslabs/aidlc-workflows/issues/182>
- **SwarmAI** (对照): <https://github.com/xg-gh-25/SwarmAI>
- **METR negative result**: METR.org
- **Kiro Steering**: <https://kiro.dev/docs/cli/steering/>
- **Kiro Specs**: <https://kiro.dev/docs/specs/>

<details><summary>运行记录（改写说明）</summary>

- 2026-12-15 按 WRITING_GUIDE 改写：保留原章节结构；第 8 节原用星级符号评分，改为文字评级（强 / 较强 / 中 / 偏弱 / 弱 / 无），对应原 5 / 4 / 3 / 2 / 1 星与「无」。
- 新增 3 张图，取自 AWS DevOps 博客原文配图（aidlc-image01/02/03.png）。

</details>
