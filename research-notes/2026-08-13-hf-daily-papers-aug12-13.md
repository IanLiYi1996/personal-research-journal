# HF 每日论文 · 2026-08-12 至 08-13：给小模型配一个好 harness，比换大模型更划算

**今天看什么**

- **AI4AI at Test-Time（68▲）最值得读。** 让强模型给弱模型 GPT-5.4-mini 写外围代码（harness），不改任何参数，平均准确率从 0.49 涨到 0.76，最好一次到 0.91，还超过了直接换更大的裸模型。[论文](https://huggingface.co/papers/2608.12307)
- **Agent Safety Should Be a Runtime Contract（2▲）票数低但很有用。** 这篇立场论文主张：agent 的安全要靠运行时的「权限闸门 + 证据闸门」，不能只靠训练。它审计了 12 个公开 agent 系统，只有 2 个在「声称完成」前会检查证据。[论文](https://huggingface.co/papers/2608.11274)
- **安全方向同日出了三篇互补的工作**：上面的立场论文、OpenART（只改环境状态就把攻击成功率推到 85%）、ToolHazard（自动合成注入攻击环境，生成的数据还能用来做安全对齐）。
- **几篇论文不约而同地「让状态持久、让 agent 可替换」**：最极端的例子是 Persistent Recursive Worlds，换了很多轮 agent，项目照样推进，最后用 44 美元 token 费建出约 25 万行的 Rust C 编译器。
- **票数和价值关系不大**：本期对我们最重要的两篇分别是 68▲ 和 2▲，若只看前 10 名会漏掉三篇关键论文。

## 论文总览（19 篇，按 ▲ 降序）

| # | 论文 | 一句话 | ▲ |
|---:|---|---|---:|
| 1 | [AI4AI at Test-Time](https://huggingface.co/papers/2608.12307) | 强模型在测试时给弱模型搭 harness，弱模型准确率接近翻倍（精读） | 68 |
| 2 | [OpenART](https://huggingface.co/papers/2608.00677) | 只演化环境状态、不改任务目标来红队 agent，攻击成功率 85% | 68 |
| 3 | [Spark-to-Paper](https://huggingface.co/papers/2608.11924) | 把写论文拆成编码助手里的 13 个技能，捏造检测率从 14% 提到 92% | 50 |
| 4 | [NCP-Bench：agent 守得住剧本吗](https://huggingface.co/papers/2608.08160) | 交互叙事里测长程一致性，最好的模型 20 轮后只有 42% 不出矛盾 | 21 |
| 5 | [StateFlow](https://huggingface.co/papers/2608.12314) | 为影视预演维护一份可编辑、持久的 3D 世界状态 | 18 |
| 6 | [InSight-doc](https://huggingface.co/papers/2608.10628) | 长文档理解时按需放大局部区域，幻觉降 40% 以上 | 10 |
| 7 | [Self-Geometry](https://huggingface.co/papers/2608.10708) | 用 2D 像素对应做伪标签，在测试时让 3D 模型多视角一致 | 9 |
| 8 | [幂律图注意力](https://huggingface.co/papers/2608.10288) | 一个严格包含标准点积注意力的推广，每条主张都标了证据等级 | 6 |
| 9 | [CoinRAG](https://huggingface.co/papers/2608.07458) | RAG 的 KV cache 改为按细粒度语义片段复用，平均相对提升 5.3% | 4 |
| 10 | [S2R：从合成到去除](https://huggingface.co/papers/2608.11562) | 物理模拟造反射数据，训练首个扩散式视频去反射模型 | 4 |
| 11 | [ToolHazard](https://huggingface.co/papers/2608.11878) | 自动合成带间接注入的有状态环境，用于安全评估和对齐 | 4 |
| 12 | [MBA](https://huggingface.co/papers/2608.11616) | 商业创意 agent 的多模态基准，分「评分标准隐藏 / 公开」两版 | 2 |
| 13 | [Agent 安全应是运行时契约](https://huggingface.co/papers/2608.11274) | 立场论文：安全靠 harness 的预防闸门 + 证据闸门（精读） | 2 |
| 14 | [AutoWorldModel-Bench](https://huggingface.co/papers/2608.11216) | 让编码 agent 自主改进世界模型，64 次里 63 次有改进 | 2 |
| 15 | [Persistent Recursive Worlds](https://huggingface.co/papers/2608.10450) | 状态放在项目里、agent 可反复替换，自主建出 C 编译器 | 1 |
| 16 | [NeuPAT](https://huggingface.co/papers/2608.08107) | 多模态微调时保护「语言敏感神经元」，挽回 94.5% 的语言能力损失 | 1 |
| 17 | [AtlasVLA](https://huggingface.co/papers/2608.06729) | 给机器人 VLA 模型加持久的世界记忆和自身进度记忆 | 1 |
| 18 | [视觉工具使用的幻觉](https://huggingface.co/papers/2608.06270) | 因果审计「用图思考」：很多裁剪放大其实没影响答案 | 1 |
| 19 | [AVA-Encoder](https://huggingface.co/papers/2608.12313) | 把视频转成 agent 可编辑的知识图谱再重建回视频 | 0 |

---

## 精读一：测试时的强到弱能力迁移（AI4AI at Test-Time，68▲）

**一句话**：AI4AI 让强模型在只看 5% 验证数据的条件下，给弱模型 GPT-5.4-mini 迭代编写 harness（包在模型外面的提示、路由、解析、校验代码），不改弱模型任何参数，四个心智理论（ToM）基准的平均准确率从 0.488 涨到 0.763，最好一次 0.912。

**它要解决什么问题**：把大模型能力迁到小模型，通常靠蒸馏——用大模型的输出去训练小模型，要改小模型的参数。作者问：能不能不训练，只在测试时靠外围代码把能力「转」过去？如果能，部署一个便宜的小模型加一份好 harness，可能比直接上大模型更划算。

**怎么做的**：

1. **固定被帮助的弱模型（target）**：GPT-5.4-mini，不加任何外围代码时宏平均准确率 0.488。
2. **让强模型（builder）搭 harness**：共 11 种 builder 配置（GPT-5.5、Opus-4.7 四档推理强度、Sonnet-4.6、Gemini-3.5-flash、Gemini-3.1-Pro、GPT-5.4-mini 自己、Codex-5.3、Grok-0.1），分别在 Cursor、Claude Code、GPT Codex 三个平台上工作。不是每种组合都跑了。
3. **只给 5% 的数据做验证集**：builder 在「改代码 → 在验证集上测 → 诊断错误 → 再改」的循环里迭代。
4. **在隐藏的完整测试集上打分**，builder 从未见过测试集。

![图 1：两阶段方法图](2026-08-13-hf-daily-papers-aug12-13/ai4ai-harness_eng.png)

*这张图看什么：上半部分是 builder 的迭代循环，图里列出了四类可选的 harness 技术——提示（Prompts）、路由（Routing）、预处理（Processing）、校验（Verification）；下半部分是最终 harness 在隐藏测试集上评分，红色禁止标志写着「builder 无权访问测试集」。*

![图 2：builder × 平台热力图](2026-08-13-hf-daily-papers-aug12-13/ai4ai-fig_overview_heatmap.png)

*这张图看什么：纵轴是 builder，横轴是平台，格子里是完整测试集上的宏平均准确率。GPT-5.5 在 GPT Codex 上最高（0.90），Grok-0.1 在 Cursor 上最低（0.56）。空格是实验没跑这个组合，不是数据缺失。*

**结果**：

| 指标 | 数值 | 说明 |
|---|---:|---|
| 无 harness 基线 | 0.488 | GPT-5.4-mini 直接调用 |
| 57 次运行的平均 | 0.763 | 57 次全部超过基线 |
| 最好一次（GPT-5.5 + GPT Codex） | 0.912 | 相对基线提升 87% |
| 模型给自己搭（Cursor / Codex） | +0.217 / +0.168 | 自己搭也有用 |
| 更强模型来搭（Cursor / Codex） | +0.266 / +0.314 | 明显更多，说明 builder 的能力真的在转移 |

这些数字说明三件事。第一，增益稳定：57 次运行全部超过基线，各次之间的平均标准差只有 0.036，比平均提升小一个数量级。第二，最好的自动 harness 在四个基准上都超过了「直接换更大的裸模型」（GPT-5.4 和 GPT-OSS-120B）。第三，「自己搭 vs 强模型搭」的对照让「强到弱」站得住：增益不只是「有 harness 总比没有好」。

配对检验也做了：同 3,900 道题上，0.488 → 0.912 修好了 1717 道、弄坏了 105 道（McNemar 检验 p < 10⁻⁴）。最强的 8 个 harness 平均修好 83% 的原错题，只弄坏 7% 的原对题。

**有效的不是花招，而是把任务结构写进代码。** 作者读了每次运行的 harness 代码，按 12 类技术编码：

| 技术 | 出现率 | 作用 |
|---|---:|---|
| 格式强制（稳健解析答案） | 100% | 防止弱模型因输出格式乱而丢分 |
| 按基准路由（benchmark routing） | 95% | 不同基准走不同处理逻辑 |
| 确定性求解器 | 54% | 把推理直接写成规则代码，区分强弱 harness 的关键 |
| 校验 / 仲裁 | 12% | 很少被用 |
| 自一致性投票 | 5% | 很少被用 |

作者的原话是：有效的 harness「与其说是奇异的推理技巧，不如说是有纪律的任务工程」。便宜的可靠性控制（格式、温度 0、强制思维链）最常见；真正拉开差距的是确定性求解器、结构化抽取、否定逻辑处理这类需要深入分析任务的技术。

值得注意的是，「校验」明明列在可选类别里，自动 builder 却很少用。Evo-Bench 也观察到演化出的 harness「校验器完全放行」。我们的推断是：别指望自动优化替你补上校验层，这一层应该人工先固定住。但两篇都没做「加上校验层会不会更好」的实验，这只是假设。

**剩下的错在哪**：任务越难「编译成代码」，harness 越帮不上。

| 基准 | 最佳自动 harness | 人工 harness（同模型） |
|---|---:|---:|
| BigToM | 1.00 | 0.95 |
| Hi-ToM | 0.80 | 0.87 |
| MMToM-QA | 0.84 | 0.98 |
| MuMA-ToM | 0.88 | 0.96 |

BigToM 基本解决，自动 harness 甚至略胜人工。Hi-ToM 随信念嵌套层数单调下降（0 阶 0.999 → 4 阶 0.700），有欺骗时更低（0.772 vs 0.829）。MMToM-QA 的错误集中在「从动作推断目标」这类贝叶斯推理。论文的总结是：残余误差标出了 harness 能「编译掉」的边界。这些推理没法写成规则时，只能还给弱模型自己做，而那正是它最不可靠的地方。

稳定性方面还有一条实用发现：方差最大的恰好是用了确定性求解器的运行，一个规则里的逻辑错误能让上千道题的准确率掉几十个点（最宽设定下重复运行极差 0.201）。纯提示类 harness 更稳但增益更小。作者的建议很朴素：搭两三个，选验证集上最好的。作者还主动测了「验证集是否高估了完整测试集」，各 builder 的差在 −0.021 到 +0.048 之间。

**要打折扣的地方**：

- **只证明了同一基准套件内的泛化。** harness 是按每个套件调的、在同套件测试集上评的。按基准路由占 95%，换到同类但不同来源的 ToM 数据上还剩多少增益，论文没测。
- **作者认为利用基准结构不算作弊**（原文：「We do not view such exploitable structure as "cheating."」），理由是发现这些结构本身就是 builder 的能力。在他们的设定内说得通，但这和跨套件泛化是两回事，引用时要一起说。
- **只测了 ToM 一类任务、一个 target 模型。** 作者选 ToM 是因为它同时有可编译的结构和残余的推理难度，动机交代得清楚。
- 我们只读了 §5.1/5.2/5.4/5.8/5.10/§7，「平台效应次要」「推理强度单调改善 harness 质量」两条只引了论文表述，没看支撑数据。

**对我们有什么用**：给客户做 agent 方案时，「小模型 + 精心设计的 harness」是有受控实验支撑的选项。论文 §7 还提议把「给弱模型搭 harness」做成一个基准（固定 target、只给验证集、隐藏测试集打分），和 Evo-Bench 的设计骨架一致，说明「单独测 harness 设计能力」已有多组人在做。

---
## 精读二：Agent 安全应当是一份运行时契约（Agent Safety Should Be a Runtime Contract，2▲）

**一句话**：这篇立场论文主张，会执行代码、改文件、发消息的 agent，安全不能只靠训练期对齐，而要靠 harness 在运行时强制执行两道闸门——危险动作前的「预防闸门」和声称完成前的「证据闸门」；它用四项公开记录审计支撑这一点，比如 12 个公开 agent 系统里只有 2 个有证据闸门。

**它要解决什么问题**：主流做法把安全当成训练期要灌进模型的属性（RLHF、DPO、Constitutional AI）。但 agent 一旦能删数据库、发邮件，问题就变成「这一步该不该被允许」「它说做完了，到底做完没有」。模型自己说「done」是不可信的，可现在多数系统恰恰在信它。

**怎么做的**：

1. **把安全拆成两张面孔**：

| 面 | 作用 | 手段 |
|---|---|---|
| 预防面 | 在危险动作发生前拦住 | 沙箱、权限闸门、输出过滤、轨迹监控 |
| 证据面 | 要求可验证的证明，没有证据就不许提交「完成」 | 重跑测试、日志捕获、文件 diff、引用核对 |

![图 3：运行时契约的两张面孔](2026-08-13-hf-daily-papers-aug12-13/rc-x1.png)

*这张图看什么：上方蓝色是预防面（过滤、权限、工具、沙箱），夹在 agent 和环境之间；下方橙色是证据面（日志、哈希、验证），汇总到一个证据闸门，把「已验证的输出」和「未验证、可能危险的输出」分开。*

2. **给出形式化定义**：
   - **轨迹**是一串事件（工具调用、文件读写、shell 执行、提交、人工批准等），每个事件带上一个事件的哈希，构成哈希链，改任何一步后面都对不上。
   - **硬证据 vs 软证据**：如果某个确定性验证器只看外部状态（不看 agent 内部状态）就能判定某事件满足要求，它就是硬证据；否则是软证据。思维链属于软证据，作者原话：信它「amounts to trusting the agent's self-report」，并引 Apollo 和 METR 的审计说明这种自述不可靠。
   - **证据链**：任务要求的每条验收条件，都要在轨迹里找到一个提供硬证据的事件。

   全文最清楚的一句对比：普通 harness 接受「最后一条消息说 done」的任何轨迹；证据闸门 harness 只接受含可检查证据链的轨迹。验收条件可以很小，例如「补丁通过测试」靠重跑验证，「客户邮件只引用真实案例」靠引用查询验证，「数据库写入十分钟内可逆」靠快照重放验证。

3. **用四项公开记录审计说明这个方向被忽视**（见下表）。

4. **逐条回应反对意见**。最有说服力的一条：创造性开放任务没有验收标准怎么办？回答是契约只管「效果」不管「思考」，没有可检查标准的任务把非幂等动作（做了就撤不回的动作）都转给人工批准。原文的例子：创意写作在 agent 调用 send 的那一刻才变得要紧，而 send 的参数（收件人、正文、附件哈希、批准记录）正是契约要检查的。

**结果**：

| 审计 | 发现 |
|---|---|
| 52 起公开 agent / LLM 安全事故（2016 年 3 月 Tay 到 2026 年 1 月） | 40 起可在 harness 层完全预防，11 起可部分缓解，只有 1 起（Meta 的 CICERO）主要是模型对齐问题 |
| 32 例「假完成」（31 例核心 + 1 例存疑） | 幻觉 13、结果坏 8、副作用 5、只做一部分 4、钻奖励漏洞 2；例子有 Replit 删库、Mata v. Avianca 案 |
| 12 个公开 agent 系统 | 11 个记录工具输出、9 个记录文件改动，但只有 2 个有提交闸门 |
| NeurIPS / ICML / ICLR 2023–2025 共 28,560 篇论文题名 | 训练期方法约占对齐相关论文的 58–64%，部署期 harness 机制约 5–8%，相差 8–12 倍 |

12 系统审计的明细：

| 系统 | 结构化日志 | 测试运行 | 文件 diff | 工具输出 | 截图 | 提交闸门 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Claude Code | yes | partial | yes | yes | no | no |
| Cursor (CLI agent) | yes | partial | yes | yes | no | no |
| Devin | yes | yes | yes | yes | yes | partial |
| Aider | partial | yes | yes | partial | no | partial |
| OpenHands | yes | yes | yes | yes | partial | no |
| OpenAI Codex CLI | yes | partial | yes | yes | no | no |
| OpenAI Operator | partial | no | no | yes | yes | no |
| Anthropic computer use | partial | no | no | yes | yes | partial |
| GitHub Copilot agent | yes | yes | yes | yes | no | yes |
| Continue.dev | partial | partial | yes | yes | no | partial |
| Auto-GPT | partial | no | partial | yes | no | no |
| OSWorld baseline | yes | yes | yes | yes | yes | yes |
| yes 计数（/12） | 7 | 5 | 9 | 11 | 4 | 2 |

这张表的结论用作者原话最有力：「the field knows how to create these artifacts, yet it relies on the model's self-reporting instead of checking the outputs.」也就是说，证据材料大家都在产出，只是没人拿它当闸门。而且那两个 yes 也不等价：GitHub Copilot 的闸门主要靠开发者自己的 CI，OSWorld 是基准 harness 而非部署产品。

**要打折扣的地方**：

- **这是立场论文，不是对照实验。** 52 起事故的「可预防」是反事实判断，作者自己说这是「架构模式的证据，而不是对每起个案的因果证明」。它说明了方向被忽视，没说明照做能把事故率降多少。
- **8–12 倍只是量级。** 题名级关键词统计，部分会议页面被截断，报的是下界加修正区间，作者称其为估计而非全文普查。
- **12 系统审计只看公开文档。** Claude Code 那一行的 no 应读作「公开文档里没有提交闸门」，不代表内部没有任何检查。
- **§4.3 的「组合闸门命题」我们只读到一句**，没读陈述与证明，不能引用任何关于组合后可靠性的结论。另外 §2/§3/§6 与附录 A 也没读。
- **验证器本身会不会被优化压力腐化**，论文没讨论。验证器是确定性的、只读外部状态，比模型当裁判稳健；但验收条件写得够不够，仍是人写的。

**对我们有什么用**：

- **12 系统审计表可以直接放进给客户的材料。**「提交闸门只有 2/12」比任何论证都省力，它把「不能信 agent 说自己做完了」变成一张可核对的表。
- **「预防 / 证据」是按对策分类的轴**，比按「问题出在训练还是运行」分类更适合做方案。它也能对上金融业的模型风险管理（MRM）：独立验证加持续监控大致是证据面，权限与准入大致是预防面。
- 论文的中心句值得记住：「The right unit of safety in agentic AI is the trajectory-with-checkable-evidence, not the model.」

---

## 其余论文

### 安全与红队

- **[OpenART](https://arxiv.org/abs/2608.00677)（68▲）**：agent 在持久环境里干活，早期的状态改动可能影响很久以后的决策，而现有安全基准多是短的静态任务，抓不到这种累积风险。OpenART 建了 10,000+ 个经验证的有状态场景（50 个领域、50 万+ 工具与技能，任务中位需要 97 次工具调用），评测 75 种 agent-模型配置。攻击方法 EMHA（Evolutionary Markov Hypergraph Attack，一种黑盒、不改参数的攻击策略）**只改环境状态、不改任务目标**，汇总攻击成功率 85.0%；相对「只改指令」的优势从简单环境的约 2% 涨到最复杂环境的 17%+。最值得记的结论：agent 的具体运行时实现能解释相当一部分安全差异，超出底层模型能力能解释的范围。也就是说，报安全分数却不写运行时实现，和报能力分不写 harness 一样不完整。我们只读了摘要，85.0% 是跨 75 种配置的汇总，分布形态不清楚。
- **[ToolHazard](https://arxiv.org/abs/2608.11878)（4▲）**：针对藏在环境状态里的间接 prompt 注入。它用环境模拟器、攻击者 agent、用户模拟器三者配合，自动合成可执行的有状态环境、找可注入的位置、生成针对性载荷。两条结果：注入的时机和位置会影响攻击效果；用它生成的对齐数据在 ToolHazard-Bench 和 AgentDojo 上都提升了安全性，同时不损失正常任务表现。这是少见的「既暴露问题又给出可用训练数据」的工作。（AgentDojo 也是 Muse Glimmer 模型卡报 28.4% 攻击成功率的基准，但那边是自适应攻击下的数字，口径不同，不能直接比。）

### 自动化研究与长程开发

- **[Persistent Recursive Worlds](https://arxiv.org/abs/2608.10450)（1▲）**：出发点是「复杂软件的开发周期比任何单个编码 agent 的寿命都长」。做法是让软件项目本身（版本历史、仓库）持久，agent 只是可替换的短命工人。结果：从空仓库出发，用 DeepSeek V4 Flash 建出 Rust 写的 C 编译器，约 25 万行代码，运行 120+ 小时、1000+ 个 agent episode，token 费仅 44 美元，通过完整 c-testsuite 和大部分 LLVM、Csmith 测试。另一个用 GLM 5.2 的编译器项目里，agent 被反复替换后开发照样继续。还把 13 个 MESA 模块（10 万行以上 Fortran）改写为近 9 万行 Rust，六个数值任务中位加速 1.55–6.87 倍。本期最被低估的一篇。
- **[AutoWorldModel-Bench](https://arxiv.org/abs/2608.11216)（2▲）**：世界模型研究没有公认最佳配方，所以适合测 agent 能否当「自主研究者」，而不是照规格施工。基准让编码 agent 在固定算力下改进一个世界模型起点，覆盖八个游戏环境，直接用游戏里抽出的真实实体状态，跳过感知、每轮几分钟就能迭代。64 次运行里，Codex-5.4 和 Claude Opus 4.6 有 63 次改进了起点，91% 的胜出改动是新目标、新表示或架构修改这类真正的研究改动，不是调超参。待查：「改进」是按运行中最好的版本算，还是按最终交付的版本算，摘要里看不出。Evo-Bench 发现难点恰恰在「留住改进」，这个口径决定两篇结论是否矛盾。
- **[Spark-to-Paper](https://arxiv.org/abs/2608.11924)（50▲）**：把端到端写论文实现为编码助手里的 13 个可组合技能，不需要单独的 agent 平台。三个设计：把模型判断和可直接执行检查的确定性操作分开；先规定需要什么证据再看实验结果（相当于预注册），稿件结论按实测修订；识别并限制「重复实验不断推翻原研究目标」的失效模式（作者命名为 Self-Refutation Loop）。结果：8 个受控主题上引用有效率 99.5%；消融显示加上完整性检查与对抗评审后，捏造检测率从单遍草稿的 14% 提到 92%，对抗评审精确率 74%；每篇稿件约 8.1 美元、平均 3.2 小时。14% 到 92% 量化了「加一层质量门禁」值多少，但这是他们自己的检测器测自己的系统。

### 长程一致性与测量有效性

- **[NCP-Bench：agent 守得住剧本吗](https://arxiv.org/abs/2608.08160)（21▲）**：把「用户随意干预时，叙述者还能否守住剧情承诺」定义为 NCP（Narrative Commitment Preservation，叙事承诺保持），用 100 个从电影梗概改编的环境测试，每个环境的剧情承诺和初始事实都能自动检查。结果：语言写得好不等于守得住承诺；最好的 GPT-5.2 在 20 轮后只有 42% 存活，各模型事实冲突率 40%–68%，100 轮内满足全部承诺的只有零星几次。与其他「维持约束」类基准不同，这里的压力来自另一个 agent 主动干扰。
- **[视觉工具使用的幻觉](https://arxiv.org/abs/2608.06270)（1▲）**：「用图思考」让多模态模型调用裁剪放大等操作，但收益常常很小甚至为负，token 成本却高得多。作者问：工具返回的图像到底有没有影响答案？方法是在三个层面做因果干预：整体比较用工具和不用工具、在整条推理中破坏所有返回图像、固定前文只替换某一次返回的图像。六个模型、五个基准上发现两种失效：「叫了但没看」（返回内容对答案没有因果影响）和「看了但没规划」（内容有用但调用时机混乱）。准确率的提升集中在少数运行上。这套三层干预可以直接借来审计 agent 的一般工具调用，比「看轨迹里有没有调工具」可靠得多。代码在 `OpenCausaLab/CauAudit`。

### 架构与效率

- **[幂律图注意力](https://arxiv.org/abs/2608.10288)（6▲）**：PLGA 把标准缩放点积注意力（SDPA）里固定的双线性形式，换成由输入生成、经逐元素幂律构造的学习算子；当该算子取单位阵时恰好退化为 SDPA，所以是严格的推广，不是近似。论文还给出一个「推理坍缩」定理，实测相关不变性的相对波动在 10⁻⁶ 以下。最值得学的是写法：每条主张都标为定理、条件定理、测量或猜想，负面结论也写明（例如扰动界不能认证缓存推理）。我们只读了摘要，没看证明。
- **[CoinRAG](https://arxiv.org/abs/2608.07458)（4▲）**：现有 RAG 按整块（chunk）复用 KV cache，块里仍有大量无关内容。CoinRAG 离线算好更细的语义片段（nugget）的 cache，两阶段检索挑出与问题相关的片段，再和块级上下文拼起来。LongBench 多跳问答上平均相对提升 5.3%。
- **[InSight-doc](https://arxiv.org/abs/2608.10628)（10▲）**：把分辨率当作推理时可按需花的资源：先看低分辨率，再选择性放大局部取细节，不用外部检索器。训练用 17.9K 条带放大轨迹的 SFT 样本和 19.2K 条困难 RL 样本。8B 模型在文档问答上比基线高 4.3–16.4 个点，长文档上幻觉降 40% 以上、延迟降 41%–68%。
- **[NeuPAT](https://arxiv.org/abs/2608.08107)（1▲）**：给语言模型加多模态能力常会损伤原有语言能力。作者发现不同神经元的「可塑性」不同，先用小规模探测找出对语言关键的神经元并保护起来，让更可塑的神经元去学多模态。11 个语言基准上挽回了 94.5% 的语言能力退化，多模态表现相当。

### 视觉、3D 与具身

- **[StateFlow](https://arxiv.org/abs/2608.12314)（18▲）**：影视预演里，不同帧只是对同一个场景（元素的几何、外观、相机）做局部修改。作者认为缺的是一份「显式且持久的工作状态」，于是维护可编辑的 3D 世界状态，视频模型只在需要高保真时介入。
- **[AtlasVLA](https://arxiv.org/abs/2608.06729)（1▲）**：机器人 VLA（视觉-语言-动作）模型只看当前画面，会忘掉离开视野的物体，也会忘掉多步任务进行到哪。AtlasVLA 加两种记忆：持久的 4D 世界状态（体素哈希的全局空间地图）和自身任务进度。只用一个腕部相机就达到最好成绩，比多视角基线的绝对成功率高 9.4%。
- **[Self-Geometry](https://arxiv.org/abs/2608.10708)（9▲）**：3D 视觉基础模型一次前向就预测深度、位姿和点图，但多视角之间常不一致。以往在测试时用模型自身输出做自洽约束，增益有限。本文改用 2D 像素对应关系当伪标签，直接加多视角与极线一致性约束，用 LoRA 做轻量测试时适配。思路是把校验信号从「模型自己跟自己比」换成「跟一个不由模型生成的外部量比」。
- **[S2R：从合成到去除](https://arxiv.org/abs/2608.11562)（4▲）**：视频去反射缺配对数据和基准。作者用物理模拟生成反射数据（模拟玻璃粗糙度造成的模糊、厚度造成的重影等），训练首个扩散式视频去反射模型，并发布首个基准 S2R-Bench。

### 商业与其他

- **[MBA](https://arxiv.org/abs/2608.11616)（2▲）**：首个用于训练和评估商业创意 agent 的多模态基准，30K 样本、六个领域，用 MLLM 当裁判按六条商业标准打分。设计上分两版：MBA-b 不告诉模型评分标准，MBA-k 公开标准。同一任务两版的分差，天然可以估计「公开评分标准会让分数虚高多少」，但我们没读正文，不知道论文是否报了这个差值。
- **[AVA-Encoder](https://arxiv.org/abs/2608.12313)（0▲）**：把视频转成知识图谱再重建回视频，用重建差异驱动「文本梯度」优化（把反馈写成自然语言的修改方向）。图里的节点存结构化文本，链接的素材层存图像、音频、视频，方便 agent 理解、查询和编辑。

## 本期观察

**同一个 harness 层，既是能力杠杆，也是安全风险来源。** AI4AI 证明换 harness 能让弱模型准确率接近翻倍；OpenART 则发现 agent 的运行时实现本身就能解释很大一部分安全差异。此前 LongHorizon-Harness、Evo-Bench、SWE-Bench ProMax 等工作已在能力维度多次看到 harness 效应，OpenART 是第一次在安全维度看到。实践含义很直接：无论报能力分还是安全分，都要写清楚用的是什么 harness。

**「安全的单位是轨迹，不是模型」在同一天有了立场、攻击和数据三件套。** Runtime Contract 给出形式化和审计证据，OpenART 证明只改环境状态就能攻破，ToolHazard 提供可用于对齐训练的对抗数据。三篇来自不同团队、互不引用。一个方向同时出现「问题定义、攻击方法、训练数据来源」，通常说明它正从议题变成工程。

**让状态持久，让 agent 可替换。** Persistent Recursive Worlds 把连续性放在项目仓库里，StateFlow 维护持久的 3D 世界状态，AtlasVLA 维护持久的世界记忆，AutoWorldModel-Bench 用统一的结构化状态，Runtime Contract 把哈希链轨迹当作安全的依据。传统思路是让 agent 活得更久、记得更多；这几篇反过来，把状态外置成可序列化、可审计的东西。这也是评估和安全的前提：不读 agent 的自述，读持久状态。这五篇领域互不相干、互不引用，我们只说这个设计模式反复出现，不说它们构成一个运动。

## 参考文献

| arXiv | 标题 |
|---|---|
| [2608.12307](https://arxiv.org/abs/2608.12307) | AI4AI at Test-Time: Strong-to-Weak Capability Transfer via Harnesses |
| [2608.00677](https://arxiv.org/abs/2608.00677) | OpenART: Scaling Agent Red Teaming via Open-Ended Environment Evolution |
| [2608.11924](https://arxiv.org/abs/2608.11924) | Spark-to-Paper: End-to-End Research Paper Generation as a Composable Skill |
| [2608.08160](https://arxiv.org/abs/2608.08160) | Can LLM Agents Stick to the Script? A Benchmark for Long-Horizon Consistency in Interactive Narratives |
| [2608.12314](https://arxiv.org/abs/2608.12314) | StateFlow: Building, Evolving, and Accessing 3D World States for Previsualization |
| [2608.10628](https://arxiv.org/abs/2608.10628) | InSight-doc: Agentic Visual Perception for Long-Document Understanding |
| [2608.10708](https://arxiv.org/abs/2608.10708) | Self-Geometry: GT-Free and Plug-and-Play Test-Time Adaptation for Geometrically Consistent 3D Vision Foundation Models |
| [2608.10288](https://arxiv.org/abs/2608.10288) | Power law graph attention: exact generalization of scaled dot-product attention, empirical collapse at inference |
| [2608.07458](https://arxiv.org/abs/2608.07458) | CoinRAG: Contextualized Information Nugget KV Cache Reuse for Long-Context RAG |
| [2608.11562](https://arxiv.org/abs/2608.11562) | From Synthesis to Removal: Physics-Grounded Reflection Simulation and Diffusion-Based Video Dereflection |
| [2608.11878](https://arxiv.org/abs/2608.11878) | ToolHazard: Scaling Adversarial Environments for Security Evaluation and Alignment of LLM-based Agents |
| [2608.11616](https://arxiv.org/abs/2608.11616) | MBA: Multimodal Benchmark and Agents for Real-World Business Ideation |
| [2608.11274](https://arxiv.org/abs/2608.11274) | Agent Safety Should Be a Runtime Contract |
| [2608.11216](https://arxiv.org/abs/2608.11216) | AutoWorldModel-Bench: A State-Centric Benchmark for Automated World-Model Research |
| [2608.10450](https://arxiv.org/abs/2608.10450) | Persistent Recursive Worlds Enable Autonomous Software Evolution |
| [2608.08107](https://arxiv.org/abs/2608.08107) | NeuPAT: Neuron-aware Plasticity Allocation Tuning for Language-Preserving MLLMs |
| [2608.06729](https://arxiv.org/abs/2608.06729) | AtlasVLA: Persistent World-Ego State Modeling for Vision-Language-Action Models |
| [2608.06270](https://arxiv.org/abs/2608.06270) | The Illusion of Visual Tool-Use: A Causal Audit of Thinking with Images |
| [2608.12313](https://arxiv.org/abs/2608.12313) | AVA-Encoder: Towards Agent-Native Video Representation Learning |

<details><summary>运行记录（抓取与核验）</summary>

#### 运行时刻与命名

- 触发时刻 2026-08-13 05:53 UTC，早于 HF 两个定时任务（07:57 与 17:41），当天此前无 HF digest，所以按 08-13 第一份处理，命名不加 `b`。承接 [[2026-08-12-hf-daily-papers-aug12b]]。
- 覆盖 08-11 / 08-12 / 08-13 三个日期桶。

#### 日期桶读数（回填观察）

| 日期桶 | 读数序列 | 结论 |
|---|---|---|
| 08-11 | 14 (08-11 05:44) → 20 (08-11 08:27) → 38 (08-12 02:20) → 38 (08-12 17:4x) → 38（本次） | 已收敛 |
| 08-12 | 0 (08-12 05:xx) → 20 (08-12 17:4x) → 23（本次 08-13 05:53） | 隔夜只涨 3 篇 |
| 08-13 | 16（本次，05:53 UTC） | 早间已有 16 篇 |

- 上一份留的待确认项是「20 篇会不会涨到 35–38」。答案是不会：17:41 那一跑抓到 20/23 ≈ 87%，晚班时刻选得合适。
- 08-12 是唯一同时有早/晚/次日早三点读数的日子，显示隔夜增量小；n=1，不足以下通则。08-11 的 20→38 发生在白天还是夜里无法判断（17:41 定时任务 08-11 才建）。
- 下一个检验点：明早看 08-13 桶从 16 涨到多少。若也是小增量则 n=2；若大幅增长，说明形态因日而异，需重新评估晚班价值。

#### 抓取与去重

- 窗口唯一论文 77 篇（08-11 的 38 + 08-12 的 23 + 08-13 的 16，去跨桶重复）。
- 去重基线：最近 8 份 digest 累计 272 个 arXiv id。
- 新增 19 篇：16 篇来自 08-13 桶，3 篇来自 08-12 桶隔夜回填。量小，全量列出，不取 Top 25。
- 日期上限提示再次不准：拉 08-14 返回错误对象，声称上限 `2026-08-12T00:00:00.000Z`，却仍能取到 08-13 的 16 篇。连续第三天如此，上限提示滞后，不能用来判断哪天有数据。

#### 全文抓取

- AI4AI：HF `.md` 端点返回退化响应（245 字节，标题是 `fig_main_perbench.svg`），按降级链改用 arXiv HTML v1，取到 96,593 字符。配图是自定义文件名（`fig_overview_heatmap.png`、`harness_eng.png`）而非 `x{N}.png`，需从 HTML 的 `src` 提取。读了 §5.1/5.2/5.4/5.8/5.10/§7；§5.3/5.5/5.6/5.7/5.9 未读。
- Runtime Contract：HF `.md` 端点正常，98,872 字符。读了 §4.2/§5/§7；§2/§3/§4.1/§4.3/§6 与附录 A 未读。
- 其余 17 篇仅读 HF API 摘要，转述严格限于摘要；摘要中的数字均为论文自报，未独立复现。
- 图片 3 张：AI4AI 的 `harness_eng.png`、`fig_overview_heatmap.png`，Runtime Contract 的 x1.png，均为 arXiv HTML v1 原图，未裁剪、未重绘。

#### 与本仓库其他笔记的关联（原文中的交叉引用）

- 选 Runtime Contract 精读的原因：前一天在 [[tech-blogs/2026-W33d]] 里从三条独立证据得出同一架构判断——Muse Glimmer 的 AgentDojo ASR 28.4%（Gemma 25.6 / Qwen 40.3），说明同级开放权重模型都在 25% 以上、模型层抵抗不足以作防线；Reddit 健身课事故，只能靠权限边界与执行层拦截；AWS/OpenAI Daybreak 的双用途歧义「靠上下文而非靠拒答」解决。这篇论文补上了审计与形式化。
- AI4AI 的「自动 vs 人工 harness 按任务分裂」与 Evo-Bench（[[2026-08-11-hf-daily-papers-aug10-11]]）同形：Evo-Bench 中 Search 从 11.7 涨到 46.5 基本追平人工，Office 几乎不动（−0.6~+3.3）。
- AI4AI §7「Harness self-evolution」与 Co-Evolution 综述（[[2026-08-12-hf-daily-papers-aug12b]]）的 Stage 2（Agent–Environment）对应；按该综述附录 A 的定义，AI4AI 是一次性 harness 构建，不算 co-evolution，也不算 self-evolution。
- ToolHazard 与 Muse Glimmer 的关联见 [[2026-08-12-muse-glimmer-30b-deep-dive]]。
- 「让状态持久」与 [[2026-W33-reddit-hot]] 记的「agent 从一次调用变成长期进程」（Ouroboros 常驻 161 天、AgentCore 单会话 14 天、Muse Glimmer 的 always-on 定位）是解决长程连续性的两条相反路径；也与 VibeLifeBench「checker 从 host 侧读客观终态」、r/programming「用程序镜像当 flight recorder」同取向。
- 幂律图注意力与 [[2026-08-12-topic-softmax-linearization-and-k3]] 对照：那份里线性注意力只是 softmax 的近似；PLGA 在 `G_LM = I` 处精确包含 SDPA，是严格超集。
- Runtime Contract 的「证据面」对应此前一批「不能信自我报告」的记录（OSReward 裁判读自述、J-Space 自我报告来自读自己输出、VibeLifeBench 的 host 侧 checker）。验证器腐化的追问来自前一天 tech-blogs「monitoring lifetime」和 Gaming Without an Attacker（选择压力本身产生作弊、53 次分布内胜利有 30% 无法迁移、探针只在未披露且不可枚举的轴上有效）。
- CoinRAG 与前一晚 Not Worth Another Token（剪枝在哪个阶段做比打分规则更重要）同属「agent/RAG 的 token 预算」子问题。
- Self-Geometry 与前一天 Articulated Object「几何一致性验证器是不可被生成器优化的外部约束」同取向。

#### 原文中的趋势对照表

harness 效应的历次实证：

| 出处 | 效应 | 维度 |
|---|---|---|
| LongHorizon-Harness | Qwen + 新 harness 0.733 > Opus + 原生 CC 0.680 | 能力 |
| Evo-Bench | 同一策略模型换 harness：29.7 → 46.3 | 能力 |
| SWE-Bench ProMax | GPT-5.2 从 mini-swe-agent 21.8% → OpenHands 41.2% | 能力 |
| A²E | 九个 harness 共享同一骨干，多轮任务分数 0.00–1.00（单轮无差异） | 能力 |
| AI4AI（本期） | target 0.488 → 0.912，且超过换更大裸模型 | 能力 |
| OpenART（本期） | 运行时实现解释相当一部分安全差异 | 安全 |

「无法一致地维持约束」的各领域表现：

| 领域 | 表现 |
|---|---|
| 抽象推理 | BDH-CQ：160 个任务里 52 个部分正确，变换未被一致应用 |
| 生活长程 | VibeLifeBench：难度与 horizon 的 Spearman 仅 +0.02，难在维持分阶段约束 |
| 视觉几何 | JigShape：微调后 4×4 >97%，8×8 近随机，12×12 <5% |
| 交互叙事（本期） | NCP-Bench：GPT-5.2 20 轮后 42% 存活、事实冲突率 40–68%，压力来自对抗性用户干预 |

方法学正面样本：AI4AI 报了 sd、极差、乐观差和 McNemar 检验，并声明技术级比较是关联而非因果、近乎普适技术的表面负相关（greedy 56/1、benchmark routing 54/3）不可读成有害；VibeLifeBench 报 avg/max/min + within-task σ。幂律图注意力的「定理 / 条件定理 / 测量 / 猜想」分级，打算用于自己的深读笔记（已证明 / 条件成立 / 实测 / 我的推测）。

AI4AI 归因补充：Gemini-3.5-flash 0.761 → 0.939，修好 772 / 弄坏 63，χ²=600.3；GPT-5.4-mini 的 χ²=1424.4。技术级最强正相关：polarity/negation logic +0.09、structured extraction +0.06、hybrid fallback +0.04。完整 12 技术出现率另有：greedy/温度控制 98%、强制 CoT 79%、极性/否定逻辑 79%、token 预算调整 75%、hybrid fallback 60%、结构化抽取 51%、few-shot 21%。Opus-4.7 各档跨平台在 0.69–0.87，档位序仍成立。MuMA-ToM 的 social_goal 0.872 / belief_of_goal 0.880 仍难，简单 belief 已 0.985。

Runtime Contract 补充：28,560 篇 = NeurIPS 13,323 + ICML 7,697 + ICLR 7,540，9 个会议/年份格，4 个关键词集 + 5 条分类规则，每格方向一致但比值有差异；定性上 NeMo Guardrails、Llama Guard、Purple Llama、moderation endpoints、OWASP LLM Top 10 等部署期系统主要出现在文档、技术报告、demo track 或 arXiv。假完成纳入标准四条（真实有日期、声称正确或完成、已知真值与之矛盾、两个独立来源），存疑案例为 Amazon Kiro 报道。其余反驳回应：对齐能力同样能让系统在评估期装合规；类比预注册与持续集成把验证前移；多数证据要件已存在，主要成本是一次性的任务级 schema；哈希链把伪造成本抬到伪造验证器的量级；开放权重的恶意部署不在范围内。

#### 待查问题

- AutoWorldModel-Bench 的 63/64 是按运行中最好算还是按最终冻结算（优先级最高，需读正文）。
- AI4AI 的 harness 跨套件还剩多少增益（按 Gaming Without an Attacker 的 30% 不可迁移，可能显著缩水）。
- MBA 是否报了标准公开 vs 隐藏的分差。
- AI4AI 与 Evo-Bench 都发现自动构建者少用校验层，强制加校验层会不会更好（两篇都没做该消融）。
- Runtime Contract §4.3 组合闸门命题的内容，与「obfuscation transfer risk」一起看：多个闸门组合后可靠性是否可加，取决于失效是否相关。
- Illusion of Visual Tool-Use 的三层干预能否搬去审计 agent 工具调用；需要 harness 支持轨迹重放，而 Runtime Contract 的哈希链轨迹恰好提供基础（两篇互不引用，组合是我们提的）。

#### 明确属于我们推断的内容

- 「自动 harness 构建者少投资校验，校验层应人工优先固定」（两篇都未做消融）。
- 「让状态持久、让 agent 可替换」的五篇归纳（互不引用，领域无交集）。
- 「三层因果干预可搬去审计工具调用」。
- 「MBA 两版是披露成本的天然对照」（论文动机是覆盖两种实际设定）。
- 引用 AI4AI 的「benchmark routing 95%」时，要同时引它「不视为作弊」的论证和「未测跨套件泛化」的限制。

入库：19 篇的 arXiv id 均已在 `references/references.bib` 中（改写时逐个核对）。

</details>
