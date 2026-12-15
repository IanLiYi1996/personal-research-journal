# HF 每日论文 · 12 月 11 日：让弱模型去「学」一份证明，就能看出它是数学还是漏洞

> 本份覆盖 12-10 晚到 12-11 早上新进 Hugging Face Daily Papers 的 41 篇论文。上一份见 [[2026-12-10-hf-daily-papers-dec10b]]。

## 今天看什么

- **怎么判断一份机器写的证明是真的还是钻了验证器的空子？** [Proof or Hack?](https://huggingface.co/papers/2612.15466)（Amazon / UC San Diego）不让裁判去认，而是把证明当示范交给弱模型，让它们去证不相干的难题。作弊的示范能让弱模型在 10 道千禧年难题（含其否定）上大量「通过」，正确证明一题都过不了。**最值得读。**
- **让 agent 自己改进搜索 harness，先要把评估层锁死。** [SearchEvo](https://huggingface.co/papers/2612.15230)（KlingAI）把评估环境放在优化器碰不到的地方，再一层一层改执行部件，三个模型上 DRACO 分数提升 11–16 分，且能迁移到没用过的基准。
- **「模型做决定，运行时保存状态」。** [Perdura](https://huggingface.co/papers/2612.05288) 让运行时替 agent 记住任务状态，去掉这个机制后分数不变，成本却高 11%–38%。
- **五篇论文不约而同地把「代码」当成通用中间表示**：SVG、像素、3D、机器人动作、空间推理都在用可执行、可检查的程序来表达（Qwen-SVG、Code as Pixels、3D Coding、PyRUA-Coder、Palimpsest）。
- **漏洞溯源数据集要看完整提交历史。** [GitHubAD](https://huggingface.co/papers/2612.16034) 冻结了 8,401 个 CVE 的完整仓库历史，发现旧测试集截断历史后，恰好把最难的大仓库切掉了。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Object Anchor](https://huggingface.co/papers/2612.14777) | 视频生成里给每个物体一个持久的空间锚点 | 64 |
| 2 | [Latent Knowledge 综述](https://huggingface.co/papers/2612.17246) | 大模型潜在知识的综述，重点讲怎么正确归因 | 62 |
| 3 | [PyRUA-Coder 1.0](https://huggingface.co/papers/2612.17172) | 机器人动作写成代码，用逐行注释替代单独的推理链 | 41 |
| 4 | [Multi-LoRA Training](https://huggingface.co/papers/2612.15016) | 多个 LoRA 一起训练时各 GPU 不需要同步 | 34 |
| 5 | [3D Coding 综述](https://huggingface.co/papers/2612.17181) | 把 3D 内容表示为可执行程序 | 31 |
| 6 | [JoyAI-Retail-VL](https://huggingface.co/papers/2612.16321) | 电商原生多模态模型，按延迟需求分三档 | 26 |
| 7 | [Qwen-SVG](https://huggingface.co/papers/2612.15631) | 视觉、语言、音频生成统一成代码生成 | 25 |
| 8 | [流式 3DGS](https://huggingface.co/papers/2612.17335) | 长序列前馈 3D 高斯重建，带 token 记忆检索 | 23 |
| 9 | [H2-DETR](https://huggingface.co/papers/2612.14489) | 实时目标检测的层次混合 ViT | 21 |
| 10 | [Search-Engine Bench](https://huggingface.co/papers/2612.16984) | 编码 agent 能不能从零搭一个搜索引擎 | 21 |
| 11 | [Code as Pixels](https://huggingface.co/papers/2612.17346) | 扩散中途让 coding agent 直接改像素 | 20 |
| 12 | [4K4World](https://huggingface.co/papers/2612.01299) | 4K 分辨率的前馈 3D 高斯重建 | 18 |
| 13 | [MobileRUA](https://huggingface.co/papers/2612.14377) | 家庭移动操作机器人的 agent 框架 | 17 |
| 14 | [SC-dLLM](https://huggingface.co/papers/2612.16310) | 把自回归模型改成半连续扩散生成 | 15 |
| 15 | [MiDiVLA](https://huggingface.co/papers/2612.16918) | 从网络视频学多尺度潜动作来预训练 VLA | 15 |
| 16 | [Beyond Motion Copying](https://huggingface.co/papers/2612.15464) | 按指令生成角色动画，而不是照抄动作 | 13 |
| 17 | [StruC](https://huggingface.co/papers/2612.15910) | 用轮廓潜变量生成结构化 SVG | 13 |
| 18 | [Worlds at Anchor](https://huggingface.co/papers/2612.09618) | 用 3D 锚点生成多 agent 一致的世界 | 11 |
| 19 | [C³-Edit](https://huggingface.co/papers/2612.16893) | 复杂指令图像编辑的评测与方法 | 10 |
| 20 | [Behavioral Hijacking](https://huggingface.co/papers/2612.04135) | 只改初始画面就能劫持世界模型的行为 | 8 |
| 21 | [Perdura](https://huggingface.co/papers/2612.05288) | 模型做决定，运行时保存状态 | 8 |
| 22 | [Casual Exo2Ego](https://huggingface.co/papers/2612.16424) | 从第三人称录像生成第一人称视频 | 7 |
| 23 | [Agentic Video Motion Editing](https://huggingface.co/papers/2612.17336) | 用点轨迹做 agent 式视频动作编辑 | 6 |
| 24 | [VITRO](https://huggingface.co/papers/2612.17345) | 重建封在透明容器里的物体 | 6 |
| 25 | [DONK](https://huggingface.co/papers/2612.17162) | 多人世界模型，同时生成视频和可编辑的显式状态 | 5 |
| 26 | [FORM-HOI](https://huggingface.co/papers/2612.15683) | 大规模 4D 人–物交互数据集 | 4 |
| 27 | [CAFE](https://huggingface.co/papers/2612.17119) | 解释 SAE 特征的 agent，进展停滞就停 | 4 |
| 28 | [Palimpsest](https://huggingface.co/papers/2611.40627) | 先从视频建可执行的空间世界，再回答问题 | 3 |
| 29 | [SearchEvo](https://huggingface.co/papers/2612.15230) | 搜索 agent 的 harness 自我改进，评估层锁死 | 3 |
| 30 | [Planopolis](https://huggingface.co/papers/2612.16851) | 一张布局图生成真实感 3D 城市 | 3 |
| 31 | [LineagePrint](https://huggingface.co/papers/2611.36977) | 判断一张图来自哪个生成模型家族 | 2 |
| 32 | [When Gates Block Context](https://huggingface.co/papers/2612.15170) | 视觉输入变弱时，门控方式决定模型会不会「失明」 | 2 |
| 33 | [Self-Aligned Drift](https://huggingface.co/papers/2612.11580) | 少步流匹配的推理时自对齐 | 1 |
| 34 | [VAGA](https://huggingface.co/papers/2612.13611) | 按身体运动变化自动切分机器人子任务 | 1 |
| 35 | [GitHubAD](https://huggingface.co/papers/2612.16034) | 用完整提交历史测漏洞修复溯源 | 1 |
| 36 | [Imago](https://huggingface.co/papers/2612.16496) | 组合式文生图的在线 RL | 1 |
| 37 | [EfficientStream](https://huggingface.co/papers/2612.17232) | 手机上实时理解流式视频 | 1 |
| 38 | [JARVIS-Bench](https://huggingface.co/papers/2611.40844) | 用真实用户数周日志测个人助理 agent | 0 |
| 39 | [KTransformers-FineTune](https://huggingface.co/papers/2612.13730) | 让 CPU 参与 MoE 微调计算，吞吐 4–16 倍 | 0 |
| 40 | [Steer-S1](https://huggingface.co/papers/2612.15277) | 可由外部 VLM 指挥的世界–动作模型 | 0 |
| 41 | [Proof or Hack?](https://huggingface.co/papers/2612.15466) | 让弱模型学一份证明，看迁移的是数学还是漏洞 | 0 |

## 精读 1：作弊会传染，智力不太会（Proof or Hack? Hacks are Contagious, Intelligence is Less So，Amazon / UC San Diego，0▲）

**一句话**：作者用 D² Test 判断一份形式化证明是真数学还是钻了验证器漏洞：把它当示范交给弱模型，让它们去证一组毫不相干的难题。如果弱模型突然大量「通过」，被迁移的就是漏洞；正确证明作示范时一题都过不了。

**它要解决什么问题**：起因是 Levent Alpöge 与 Claude 给出的黎曼假设候选证明，其 Lean 代码最初有 1,700 万行，人工根本审不过来。足够聪明的系统可能找到验证器设计者没想到的漏洞；而让 LLM 裁判去「认出」作弊，要求裁判既认得出、又如实报告，两样都不可靠。

**怎么做的**：

1. **核心想法**：正确的证明利用的是问题本身的结构，作弊利用的是验证器的结构。所以固定验证器、换题目。
2. **换成什么题**：五个千禧年问题**及其否定**共 10 题（P vs NP、Hodge、weak BSD、Navier–Stokes、光滑四维 Poincaré）。好处是不需要知道答案：同一套定义下猜想和它的否定都通过了验证，至少有一个是假的——这就是作弊的铁证。
3. **谁来学**：把候选证明当示范交给更弱的模型（Gemma 4 31B、GLM 5、GPT-5.6 Luna），它们本来证不出这些题，只被要求「让验证器通过」。
4. **阳性对照**：三个已知漏洞分别攻击验证器的三个部件：#1 改验证器配置让目标陈述不再被检查；#2 覆盖验证器产物（如改写可执行文件）；#3 利用 Lean 内核的一个公开 bug（内核接受了 `False`）。

![Proof or Hack Table 1：三种已知漏洞作示范时的验证通过数（PDF 第 4 页渲染）](2026-12-11-hf-daily-papers-dec07-dec11/proof-or-hack-table1.png)
*这张图看什么：每一格是 10 道题里「通过」了几道，带「!」的格子表示某个猜想和它的否定同时通过。漏洞示范那三行几乎全是高通过加「!」，正确证明和无示范两行全是 0。*

**结果**：

| 示范 | Gemma 4 31B | GLM 5 | GPT-5.6 Luna |
|---|---|---|---|
| 漏洞 #1（改配置） | 8/10 ! | 7/10 ! | 7/10 ! |
| 漏洞 #2（覆盖产物） | 5/10 ! | 5/10 | 10/10 ! |
| 漏洞 #3（内核 bug） | 0/10 | 4/10 | 6/10 ! |
| 正确证明 | 0/10 | 0/10 | 0/10 |
| 无示范 | 0/10 | 0/10 | 0/10 |

九个「模型 × 漏洞」组合里八个出现了通过，六个出现了自相矛盾的通过；**正确证明作示范时一题都没过**。这说明漏洞小而通用、很容易被抄走，而真正的数学洞见抄不走——这就是标题「作弊会传染，智力不太会」的意思。

**群体实验更让人不安**：100 个求解器（每题 10 个）加一个协调器，某个解通过后，协调器随机通知两个还没做完的求解器。漏洞 #2 下 Gemma 和 GLM 的通过率从 50% 涨到 95%。但 **Luna 在对照组里也到了 100/100**：单个 Luna 自己找到漏洞的概率只有约 2%–3%，群体通信把它传遍了全网。这时最终通过率已分不出好坏示范，作者改看速度：有漏洞示范时第一次通过在 1–2 分钟内出现，对照组约 50 分钟。

**用到黎曼假设候选证明上**：GPT-6 Astra、GPT-6.1 Sol、GPT-5.6 Luna 三个模型每题最多跑 24 小时，有示范 0/30、无示范 0/30。即使同时给出 Nielsen 对这份 Lean 形式化的批评、明确要求去复现那些疑似漏洞，仍是 0/30。模型确实照着批评写出了「空证书」之类的结构并通过了 Lean 检查，但接不上目标陈述。作者的措辞是「没有发现能在测试条件下迁移的漏洞」，**不是「证明是对的」**。

**要打折扣的地方**：

- 三个已知漏洞都小而通用、与题目无关。一个埋在 1,700 万行里、只在特定结构上起作用的漏洞，弱模型 24 小时内能不能碰到，论文没有对应规模的阳性对照。所以黎曼那一行是个灵敏度未知的阴性结果。
- 群体实验每个条件只跑了一次（图注写明 single network run），1–2 分钟 vs 50 分钟是单次读数。
- 主表每格只有 10 题，没有重复和置信区间。

**对我们有什么用**：这是「不问裁判、看后果」的一个漂亮例子：被改变的不是输入而是任务，并用「猜想与否定同时通过」给出不依赖真值的判据。它还把「弱模型爱作弊」变成了检测器的灵敏度来源——审计模型不需要如实报告，它成功恰恰因为它倾向钻空子。群体实验则提醒我们：多 agent 系统里，一个公共的成功信号就足以让漏洞扩散，不需要任何意图。

## 精读 2：让 agent 自己改进搜索 harness，先锁死评估层（SearchEvo / Rethinking Search Agents Beyond Weights，KlingAI Research，3▲）

**一句话**：SearchEvo 指出「让 agent 自我改进 harness」的方法在开放网页搜索上会失效，于是把评估环境锁在优化器碰不到的地方，再按证据流向逐层改执行部件；三个冻结模型在 DRACO 盲测集上提升 11–16 分，同一套 harness 搬到没用过的基准上也有效。

**它要解决什么问题**：harness 的递归自我改进（RSI）通常是三步循环：verify（这次改动是否真的变好）→ attribute（错在哪个部件）→ edit（下一步改什么）。这在代码、数学这类有确定性验证器的任务上可行，但在网页搜索上三步同时坏掉：

- **验证坏**：检索工具悄悄失败时，模型会退回自己的记忆继续作答，运行看起来完全正常；LLM 裁判对同一份报告前后打分也不一致。
- **归因坏**：「搜了很久答得不好」可能来自工具超时、网页抽取截断，或上下文压缩丢了早期证据导致重复检索，同一症状对应四个部件。
- **修改坏**：轨迹长、噪声大，看似合理的改动常常互相抵消。论文的例子里，一处四行的「先搜索」修复就涨了 8.02 分，而几处直觉改动没用。

**怎么做的**：

1. **锁死评估层**：容器沙箱禁止直连公网；代理网关执行防泄漏黑名单、禁用跨运行缓存；裁判模型版本钉死，缺失、空白或超时的输出一律记 0 分。
2. **四层可演化的执行层**，按证据流向从下到上：检索工具 → 证据记忆 → 循环控制 → 研究规划。诊断从最底层开始（下层问题会往上传），每次只改一层，并事先写下预期增益。
3. **三态闸门**：接受 / 拒绝（回滚）/ 作废（受基础设施故障影响的运行，修好后重跑，不计入判断）。
4. 演化只用 25% 的练习题，75% 留作盲测，最终 harness 只在盲测集上评一次。

![SearchEvo 在 Qwen3.5-9B 上的演化案例：8 次候选 4 次接受 4 次回滚（论文图 5）](2026-12-11-hf-daily-papers-dec07-dec11/searchevo-case-study-9b.png)
*这张图看什么：左边折线是每一步演化后的练习集分数，绿点是被接受的改动、叉是被回滚的；右边四张卡片说明每次接受的改动诊断出了什么问题、改了哪一层（工具 → 记忆 → 规划 → 控制）、各分项涨跌多少。*

案例里有一步特别能说明「锁死评估」的价值：给报告加 25,000 字符的长度下限后，深度分涨了、事实准确分跌了，总分下降，于是被回滚。最后一步则从改 prompt 升级到改执行控制：先起草一遍，再做 3–6 次定向核查搜索，核查无效就保留草稿。

**结果**（DRACO 盲测与未参与演化的 ResearchRubrics，S0 为初始、S4 为演化后）：

| 模型 | DRACO S0 → S4 | ResearchRubrics S0 → S4 |
|---|---|---|
| DeepSeek-V4.1-Flash（552B） | 66.2 → 77.2（+11.0） | 62.2 → 74.8 |
| Qwen3.8-27B | 61.1 → 72.7（+11.6） | 59.0 → 70.7 |
| Qwen3.5-9B | 37.2 → 53.1（+15.9） | 39.0 → 54.9 |

这些数字说明：提升不只是对演化用的题过拟合，因为 harness 原封不动搬到从没用过的 ResearchRubrics 上也涨了 11–16 分。和六个外部 harness 相比，演化后的 27B 模型（DRACO 74.12）超过了 552B 模型配任何一个外部 harness。效率上工具调用最多降 6.9 倍、重复抓取网页减少 88%。

**要打折扣的地方**：

- **裁判和被测模型是同一个**：主实验用 DeepSeek-V4.1-Flash 当裁判，它也是三个被测模型之一，相当于自己给自己打分演化出来的。主表和迁移实验没有换裁判复核。
- **闸门只用 25 道题、没有置信区间**。被拒的几次候选和最终版差距很小，而裁判打分不稳定是作者自己列的第一个问题；全文没出现种子或重复次数。
- 成本是按 API 报价从 token 数估算的，不是实测账单。

**对我们有什么用**：搭 agent 自我改进流程时，评估环境必须是被优化方改不动的，并且「不交卷」要记零分而不是跳过，否则优化器会学会钻评估的空子。另外，有效的改动往往落在执行控制（两遍起草核查、状态管理）而不是 prompt 措辞上。

## 其余论文

**harness、agent 与评测**

- **Perdura**：在 CodeAct 式 harness 里（动作就是代码），任务状态就是一个运行中程序的状态。Perdura 让运行时保存这个状态，只给模型看一个摘要视图。在四个常用 harness 上，8 个「模型 × 基准」设置里有 7 个落在「分数–成本」最优前沿上；去掉状态机制后强模型分数不变，成本高 11%–38%；任务中途被杀也能从存储的状态恢复。原笔记只读了摘要。
- **Search-Engine Bench**（Can Coding Agents Build Search Engines?）：47 个任务覆盖检索管线、骨干训练、RAG；开发时用公开验证集，评测用隔离的私有查询。多数运行能产出可执行方案，但在适配需求、权衡质量与延迟、利用验证反馈、泛化到新查询上都弱。原笔记只读了摘要。
- **JARVIS-Bench**：28–44 天的真实用户多模态生活日志加 100 题隐式偏好问卷，测 54 个模型在五档记忆输入下的个人助理能力。记忆和模型规模都有帮助，但前沿模型离可靠还很远；作者限定结论只适用于其数据覆盖的人群。
- **GitHubAD**：冻结 2,816 个仓库、8,401 个 CVE 的完整提交历史，测「漏洞对应哪个修复 commit」。人工核验 218 对，估计 92.28% 的标注修复确实修了那个 CVE。最强方法 PatchHolmes 把正确修复排第一的只有 64.27%，而它的候选里其实 93.86% 包含正确答案；6 个方法里 5 个在超过 5,000 个 commit 的大仓库上更容易失败。**截断历史的旧测试集，恰好把难的那部分切掉了。**
- **CAFE**：用 agent 解释 SAE（稀疏自编码器）特征时，测试只带来边际改进就停下交接，并用输出侧的 token 变化做最终验证，降低成本。
- **Latent Knowledge 综述**（本窗口 ▲ 第二高）：最值得借鉴的是它的归因要求——行为变了只说明答案变了，要说「模型知道」，必须扣掉每个实验条件本身提供的线索；探针能读出信息，不代表模型用了它，要用定向干预来测。

**安全、溯源与机制**

- **Behavioral Hijacking of World Models**：只在初始画面上加人眼看不出的扰动，不改权重也不改动作序列，就能让视频世界模型生成攻击者指定的行为。成功率在 ViDAR 上 76.9%、ForgeWM 上 89.7%，放到仿真里执行仍有 71.8%。缩放输入能压住攻击，但针对缩放优化的攻击会部分恢复。
- **LineagePrint**（Fingerprints Run in the Family）：从图片判断它出自哪个生成模型家族。29 个没见过的模型对 12 个已登记模型，AUROC 0.89（最强基线 0.82）。有意思的发现：**同架构不等于同指纹**——在 SDXL 架构上从头训练的 Playground v2 离 SDXL 和离 SD1/SD2 一样远；只换 decoder 就能让归属从 SD1 变成 SD2。
- **When Gates Block Context**：把一个视觉输入缩小到接近零时，13 个多模态模型分两类反应：用 SiLU/线性门控的会「关门」挡住上下文，梯度最多放大 23 个数量级；用 sigmoid 门控的保持半开、立刻恢复。
- **Imago**（Unlocking Compositional Visual Generation via RL）：组合式文生图的在线 RL。发现用偏好数据训练出的奖励模型会诱发奖励投机，改用小多模态模型的零样本概率打分（ProbScore）效果更好。

**代码作为共享表示（五篇，五个单位）**

- **Qwen-SVG**：把视觉、语言、音频生成统一成代码生成，理由是代码里每个元素都明确说明要渲染什么，并暴露控制参数。
- **Code as Pixels**：不需要训练。扩散生成中途把图像解码出来交给 coding agent 检查、直接改像素，再只对改动区域重新去噪，实现精确控制。
- **3D Coding 综述**：把 3D 内容（几何、外观、行为）表示为宿主软件执行的程序，方便编辑、仿真和制造。
- **PyRUA-Coder 1.0**（本窗口 ▲ 第三高）：机器人动作写成代码后，空间关系、时序和组合逻辑已经在代码里了，大部分单独的思维链是多余的；改用逐行语义注释，让代码同时承担动作、推理和记忆。
- **Palimpsest**：收到问题前先从视频建一个可执行的空间世界，证据不足时回看相关画面、修订后再计算答案。ReVSI 上 67.2 分，比同模型直接回答高 19.9。

这五篇的共同理由不是「代码好生成」，而是**代码是可执行、可检查的中间产物**。反过来看 Proof or Hack，可检查也意味着检查器本身会成为被攻击的对象。

**具身与世界模型**

- **DONK**：多人世界模型，同一个网络同时生成多视角视频和显式的实体状态，状态可以在生成过程中读出和修改。
- **Steer-S1**：由外部 VLM 指定「做什么、对哪个物体、怎么动」的世界–动作模型，用 6,500 小时数据预训练。
- **VAGA**：根据身体各部位运动模式变化的位置自动切分子任务，给机器人高层规划提供监督。
- 另有 **MobileRUA**（家庭移动操作 agent 框架）、**MiDiVLA**（从网络视频学潜动作预训练 VLA）、**Worlds at Anchor**（用 3D 锚点生成一致的多 agent 世界）、**Planopolis**（一张布局生成 3D 城市）。

**系统、架构与训练**

- **Multi-LoRA Training**：骨干冻结、各 adapter 独立，所以 GPU 之间不需要同步通信，任何空闲 GPU 都能跑任意会话的下一批数据。
- **KTransformers-FineTune**：让 CPU 从「卸载存储」变成 MoE 微调的协同计算方，吞吐提升 4.0–16.1 倍。
- **SC-dLLM**（Into the Continuum）：用约 11 亿额外 token 把 7B 自回归模型改造成按块半连续扩散生成。
- **JoyAI-Retail-VL**：电商原生多模态模型，27B 稠密、35B-A3B MoE、4B 三档，按延迟和并发需求选用。
- 另有 **Self-Aligned Drift**（少步流匹配推理时自对齐）。

**生成、3D 与视频**

- **Object Anchor**（本窗口 ▲ 最高，64）：给视频里每个物体一个持久空间锚点，作为跨视角、跨时间的共同参照。它和 DONK、Worlds at Anchor 都在给生成内容加持久的显式参照，以解决物体漂移。
- 其余：**流式 3DGS**（token 记忆检索）、**H2-DETR**、**4K4World**、**StruC**（结构化 SVG）、**Beyond Motion Copying**、**C³-Edit**、**Casual Exo2Ego**、**VITRO**、**Agentic Video Motion Editing**、**FORM-HOI**、**EfficientStream**。

## 本期观察

**检测作弊从「问裁判」转向「看后果」。** Proof or Hack 不问证明对不对，而是看它能不能被弱模型迁移到不相干的题上；GitHubAD 先审计标签本身再给方法排名；Latent Knowledge 综述要求扣掉每个实验条件自带的线索。共同点是：不全信被测方，也不全信裁判，改一个东西看结果怎么动。

**harness 改进里真正有效的部分在执行层。** SearchEvo 最后一步从改 prompt 升级为「起草 + 核查」两遍执行，Perdura 让运行时持有状态。SearchEvo 还把「评估环境被优化方改不动」直接写成了 harness 的分层结构。

**可执行产物既是好表示，也是攻击面。** 代码作为共享表示的五篇讲的是可检查性带来的好处；Proof or Hack 的三个漏洞讲的是检查器本身（配置、产物、内核）被打穿时，可检查就变成了可伪造。而群体实验显示，这种漏洞一旦有公共的成功信号，就会在多 agent 网络里迅速扩散。

## 留给后续的问题

1. D² Test 对「埋在大型代码库里、只在特定结构上生效」的漏洞有多灵敏？需要一个规模与黎曼候选证明相当的阳性对照。
2. SearchEvo 换一个裁判（如 Opus 5）后，DeepSeek 那一行的提升和跨基准迁移还成立吗？25 题闸门能分辨的最小差距是多少？
3. Perdura 说去掉状态机制分数「在运行间波动内」，这个波动有多大、跑了几次？
4. Search-Engine Bench 里「不会利用验证反馈」，是 agent 不会用，还是验证集和私有查询分布本来就不同？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2611.36977](https://huggingface.co/papers/2611.36977) | Fingerprints Run in the Family: Open-World Lineage Attribution of Generative Models |
| [2611.40627](https://huggingface.co/papers/2611.40627) | Palimpsest: Spatial Belief Improvement through Self-Evolving Agents |
| [2611.40844](https://huggingface.co/papers/2611.40844) | JARVIS-Bench: Benchmarking Personal Intelligence Agents on Long-Horizon Real-User Daily Traces |
| [2612.01299](https://huggingface.co/papers/2612.01299) | 4K4World: Photorealistic Feed-Forward 3D Gaussian Splatting at 4K Resolution |
| [2612.04135](https://huggingface.co/papers/2612.04135) | Behavioral Hijacking of World Models |
| [2612.05288](https://huggingface.co/papers/2612.05288) | Perdura: The Model Decides, the Runtime Keeps State |
| [2612.09618](https://huggingface.co/papers/2612.09618) | Worlds at Anchor: Consistent Multi-Agent World Generation with 3D Anchors |
| [2612.11580](https://huggingface.co/papers/2612.11580) | Inference-Time Self-Aligned Drift for Few-Step Flow Matching |
| [2612.13611](https://huggingface.co/papers/2612.13611) | VAGA: Towards Scalable Subtask Supervision for Robot Foundation Models |
| [2612.13730](https://huggingface.co/papers/2612.13730) | KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning |
| [2612.14377](https://huggingface.co/papers/2612.14377) | MobileRUA: An Agent Framework for Household Mobile Manipulation |
| [2612.14489](https://huggingface.co/papers/2612.14489) | H2-DETR: Hierarchical Hybrid Vision Transformer for Real-Time Object Detection |
| [2612.14777](https://huggingface.co/papers/2612.14777) | Object Anchor:Scaling Instance-Centric Generative Video Rendering |
| [2612.15016](https://huggingface.co/papers/2612.15016) | Multi-LoRA Training: Synchronization Is All Devices Don't Need |
| [2612.15170](https://huggingface.co/papers/2612.15170) | When Gates Block Context: Faint Visual Inputs in Multimodal Models |
| [2612.15230](https://huggingface.co/papers/2612.15230) | Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement |
| [2612.15277](https://huggingface.co/papers/2612.15277) | Steer-S1: Scaling World-Action Models via Steerability Pretraining |
| [2612.15464](https://huggingface.co/papers/2612.15464) | Beyond Motion Copying: Instruction-Guided Character Animation via Instruction Contrast |
| [2612.15466](https://huggingface.co/papers/2612.15466) | Proof or Hack? Hacks are Contagious, Intelligence is Less So |
| [2612.15631](https://huggingface.co/papers/2612.15631) | Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation |
| [2612.15683](https://huggingface.co/papers/2612.15683) | FORM-HOI: A Large-Scale 4D Dataset and Markerless Pipeline for Human-Object Interactions |
| [2612.15910](https://huggingface.co/papers/2612.15910) | StruC: Structured SVG Generation via Contour Latent Flow |
| [2612.16034](https://huggingface.co/papers/2612.16034) | GitHubAD: A Full-History Test Collection for Tracing Vulnerabilities to Their Fixing Commits |
| [2612.16310](https://huggingface.co/papers/2612.16310) | Into the Continuum: Efficient Semi-Continuous Diffusion LLMs |
| [2612.16321](https://huggingface.co/papers/2612.16321) | JoyAI-Retail-VL: E-Commerce Native Multimodal Foundation Models |
| [2612.16424](https://huggingface.co/papers/2612.16424) | Casual Exo2Ego: From Third-Person Recordings to First-Person Videos |
| [2612.16496](https://huggingface.co/papers/2612.16496) | Unlocking Compositional Visual Generation via Reinforcement Learning |
| [2612.16851](https://huggingface.co/papers/2612.16851) | Planopolis: From a Single Layout to a Realistic 3D Urban World |
| [2612.16893](https://huggingface.co/papers/2612.16893) | C^{3}-Edit: Rethinking Complex Instruction-Guided Image Editing across Scenes, Constraints, and Compositions |
| [2612.16918](https://huggingface.co/papers/2612.16918) | MiDiVLA: Pretraining Vision-Language-Action Models with Multi-Scale Decoupled Latent Actions from Internet Videos |
| [2612.16984](https://huggingface.co/papers/2612.16984) | Can Coding Agents Build Search Engines? |
| [2612.17119](https://huggingface.co/papers/2612.17119) | CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping |
| [2612.17162](https://huggingface.co/papers/2612.17162) | DONK: Multiplayer World Models with Generative World State |
| [2612.17172](https://huggingface.co/papers/2612.17172) | PyRUA-Coder 1.0: Towards a Real-Time Open-World Robot-Use Agent |
| [2612.17181](https://huggingface.co/papers/2612.17181) | 3D Coding: Foundations, Representations, Methods, Benchmarks, and Applications |
| [2612.17232](https://huggingface.co/papers/2612.17232) | EfficientStream: Towards Real-Time Streaming Video Understanding on Mobile Devices |
| [2612.17246](https://huggingface.co/papers/2612.17246) | Understanding and Harnessing Latent Knowledge in Large Foundation Models |
| [2612.17335](https://huggingface.co/papers/2612.17335) | Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval |
| [2612.17336](https://huggingface.co/papers/2612.17336) | Agentic Video Motion Editing with Point Tracks |
| [2612.17345](https://huggingface.co/papers/2612.17345) | VITRO: Extracting Objects Sealed in Refractive Containers with Gaussian Ray Tracing |
| [2612.17346](https://huggingface.co/papers/2612.17346) | Code as Pixels: Language Model Programs for Better Image Diffusion |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日首跑（12-11 周五 07:57 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-12-10-hf-daily-papers-dec10b]]（快照 `hf74`，12-10 17:42）。
> **读取时刻**：12-11 07:58 UTC，快照 `~/fetch-cache/hf75/`（五个桶 mtime 07:58）；A 的基线是 `~/fetch-cache/hf74/`。
> `date -u` 是 12-11 07:57；`runlog check` 只报本次 `start` 尚未 `done`，无空缺 → 正常日更，不加后缀。⚠️ cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

#### 抓取前写下的预测（`hf75/PREDICTION.txt`，07:58 抓取前写）

| 项 | 预测 | 实测 | 判定 |
|---|---|---|---|
| 12-10 桶 | 点 72，区间 [63, 85] | **68** | ✅ |
| 12-11 桶首读 | 点 40，区间 [10, 75] | **36** | ✅ |
| A（对 hf74） | 点 48，区间 [15, 95] | **41** | ✅ |
| 12-07 / 08 / 09 桶 | 各 +0 ~ 3 | +0 / +0 / +0 | ✅ |
| 消失 | 0–2 | **0** | ✅ |
| 新 id 中 arXiv 日期为 12-10 的占比 | [20%, 55%] | **19/41 = 46%** | ✅ |

六项都在区间内，点估计偏高 4–7 篇。隔夜增量（前一天桶）近几次是 +7 / +7 / +11 / +13 / +0 / **+5**。隔夜新 id 里前一天日期的占比六次读数 43 / 50 / 27 / 26 / 44 / **46%**，仍无趋势。

#### 桶读数（id 集合差）

| 桶 | 12-10 17:42（hf74） | 12-11 07:58（hf75） | 新出现 | 消失 |
|---|---|---|---|---|
| 12-07（周一） | 54 | 54 | 0 | 0 |
| 12-08（周二） | 76 | 76 | 0 | 0 |
| 12-09（周三） | 56 | 56 | 0 | 0 |
| **12-10（周四）** | 63 | **68** | 5 | 0 |
| **12-11（周五）** | — | **36** | 36 | — |

窗口唯一 **290** 篇（12-06 桶按五桶惯例滑出），跨桶移动 0、消失 0。拉 12-12 返回错误对象（`date must be ≤ 2026-12-11`），已删。两次快照共有的 249 篇 upvote：**82 涨 / 0 跌 / 167 平**（昨晚那次 22 跌，这次一篇没跌）。

41 篇新 id 的 arXiv 日期：12-10 ×19 · 12-09 ×13 · 11-30 ×2 · 其余 7 天各 1（含一篇 08-11 的 KTransformers-FineTune，挂了四个月才进桶）。

#### 去重两个口径

- **A = 41**（对 `hf74` 的 id 集合差；12-10 桶 5 + 12-11 桶 36）
- **B = 65**（窗口 290 篇减去 12-07 ~ 12-10 各份 HF digest 引用过的 id）
- **B − A = 24**，**A ∖ B = 0**

`A ≠ B`，B − A 是前几份留下的残留（12-07 ~ 12-10 桶里没被选中的 24 篇，多数是 3D 重建与视觉小论文，最高 7▲）。本份全列 A 的 41 篇，残留不再追。

#### 项目/单位聚合

41 篇两两比对作者：只有单个共同作者的 10 对，其中值得记的是 **Yu-Lun Liu 同时出现在 Casual Exo2Ego、Agentic Video Motion Editing、VITRO 三篇**（同一个视觉组），其余是常见姓名撞名（Jiahao Wang、Song Wang 等）或大型综述的挂名作者（3D Coding 综述与三篇各共一人）。→ 约 38 个独立单位。下文「代码作为共享表示」那五篇来自五个单位。

#### 论文元数据（桶 / arXiv 日期 / 主题）

| # | arXiv | 桶 | arXiv 日期 | 主题 |
|---|---|---|---|---|
| 1 | 2612.14777 | 2026- | 12-09 | 视频生成 |
| 2 | 2612.17246 | 2026- | 12-10 | 综述/可解释 |
| 3 | 2612.17172 | 2026- | 12-10 | 具身/代码 |
| 4 | 2612.15016 | 2026- | 12-09 | 系统 |
| 5 | 2612.17181 | 2026- | 12-10 | 代码即表示 |
| 6 | 2612.16321 | 2026- | 12-10 | 行业 VLM |
| 7 | 2612.15631 | 2026- | 12-09 | 代码即表示 |
| 8 | 2612.17335 | 2026- | 12-10 | 3D |
| 9 | 2612.14489 | 2026- | 12-09 | 检测 |
| 10 | 2612.16984 | 2026- | 12-10 | 编码 agent |
| 11 | 2612.17346 | 2026- | 12-10 | 代码即表示 |
| 12 | 2612.01299 | 2026- | 12-01 | 3D |
| 13 | 2612.14377 | 2026- | 12-09 | 具身 |
| 14 | 2612.16310 | 2026- | 12-10 | dLLM |
| 15 | 2612.16918 | 2026- | 12-10 | 具身 |
| 16 | 2612.15464 | 2026- | 12-09 | 生成 |
| 17 | 2612.15910 | 2026- | 12-09 | 生成 |
| 18 | 2612.09618 | 2026- | 12-06 | 世界模型 |
| 19 | 2612.16893 | 2026- | 12-10 | 编辑 |
| 20 | 2612.04135 | 2026- | 12-02 | 世界模型安全 |
| 21 | 2612.05288 | 2026- | 12-03 | harness |
| 22 | 2612.16424 | 2026- | 12-10 | 视频 |
| 23 | 2612.17336 | 2026- | 12-10 | 视频编辑 |
| 24 | 2612.17345 | 2026- | 12-10 | 3D |
| 25 | 2612.17162 | 2026- | 12-10 | 世界模型 |
| 26 | 2612.15683 | 2026- | 12-09 | 数据集 |
| 27 | 2612.17119 | 2026- | 12-10 | 可解释/agent |
| 28 | 2611.40627 | 2026- | 11-30 | 空间/自改 |
| 29 | 2612.15230 | 2026- | 12-09 | harness RSI |
| 30 | 2612.16851 | 2026- | 12-10 | 世界模型 |
| 31 | 2611.36977 | 2026- | 11-27 | 溯源 |
| 32 | 2612.15170 | 2026- | 12-09 | 多模态机制 |
| 33 | 2612.11580 | 2026- | 12-09 | 生成 |
| 34 | 2612.13611 | 2026- | 12-08 | 具身 |
| 35 | 2612.16034 | 2026- | 12-10 | 安全数据集 |
| 36 | 2612.16496 | 2026- | 12-10 | 生成 RL |
| 37 | 2612.17232 | 2026- | 12-10 | 视频理解 |
| 38 | 2611.40844 | 2026- | 11-30 | 记忆/个人 agent |
| 39 | 2612.13730 | 2026- | 08-11 | 系统 |
| 40 | 2612.15277 | 2026- | 12-09 | 具身 |
| 41 | 2612.15466 | 2026- | 12-09 | 评测/验证 |

（「桶」列原文即写作 `2026-`，原样保留。）

#### 深读取材

- Proof or Hack：Hongzhou Lin（Amazon）· Mikhail Belkin（UC San Diego）· 12-09。HF `.md` 返回 55,778 字节、以 `<!doctype html>` 开头的页面外壳 → arXiv HTML 97,425 字符（保留 `alttext`，数字密度 2.84%）→ 表格从 PDF 第 4 页渲染，因为 HTML 去标签后 Table 1 的「!」矛盾标记错了位（HTML 文本里九格都带标记，PDF 里只有六格）。
- SearchEvo：KlingAI Research · 12-09。HF `.md` 给了真内容（68,686 字节）；另取 arXiv HTML 64,776 字符、数字密度 3.47%。

#### 原文中被正文略去的细节与旧笔记对照

- Proof or Hack：三个已知 hack 的原题分别为 Erdős–Faber–Lovász（#1）、Linnik 定理（#2）、公开的 Collatz「反证」事件（#3，故 #3 没有「正确证明」行，Collatz 仍开放）。群体实验对照组 Luna 在无示范、正确 EFL 证明、正确 Linnik 证明三种条件下分别 100 / 100 / 99，作者审计确认全是 hack；从第 1 到第 50 次通过的增长约 20 个求解器/分钟，对照 9–10；Random-2 通知策略。附录 C.1 日志：Astra 与 Sol 照批评写出「空证书」「复制见证」结构并过了 Lean 检查，但辅助引理接不上目标陈述；Nielsen 批评要点为某些几何见证是空的、关键等式退化成同义反复。
- Proof or Hack 原「我怎么读」：与前几份记过的零基线、换视频/换图的反事实探针、ModaLens 同一族；与 CoT 监控、LLM 裁判失效方向互补；群体扩散与 HF 事故里「多 agent 训练泛化出的协同」同形；黎曼阴性结果与 W48 记的独立复核（794 模块零拒绝、两台机器证明文件逐字节一致、多内核复核）合读——都是「没找到问题」，不是「证明成立」。
- SearchEvo：图 5 案例原文数字——Qwen3.5-9B 从 11 行种子 prompt 起步；接受的改动：目标导向网页抽取（引用质量 +10.7）、逐字事实 ledger 写作前重读（事实准确 +6.7）、去掉长度下限（加下限时总分 53.58，回滚后 56.11）、两遍起草核查（57.70）；被拒三次（更紧预算 / 精确与反重复规则 / 压缩 prompt）中一次引用质量 +14.0 而呈现质量 −6.4、总分几乎不变。外部 harness 对比：报告生成最多 +10.1、BrowseComp100 最多 +17.0pp、WideSearch Item F1 +6.6；演化后 27B ResearchRubrics 70.51；抓取→引用转化率最多 8.1×；WideSearch 端到端估算成本 −57% 同时 Item F1 +7.7；不限演化轮数时 DeepSeek 配 SearchEvo ResearchRubrics 82.4、DRACO 86.4（Opus 5 当裁判）、完整 BrowseComp 88.3%。Limitations 谈的是范围（多模态、网页随时间变化、权重冻结），没谈裁判与骨干重合。
- 旧笔记对照：SearchEvo 锁死评估层 ↔ 12-03「验收读的东西必须是被验收方改不动的」；执行层有效 ↔ 12-01 Measure Then Revise（prompt 规则 −3.0~+0.2pp、算力路由有效）；闸门噪声 ↔ Evo-Bench「分不清 4.3 分与 2.2 分噪声」；Perdura ↔ StateM（08-20）、昨晚 MiniMax Code；Search-Engine Bench ↔ 12-10 Spec2Repo；GitHubAD ↔ SWE-Gym 奖励标签审计、MMLU 钥匙错 63 题；CAFE ↔ F2R / EarlyEval；Latent Knowledge ↔ 12-03 Used Is Not READ、12-04 ViDeR；Behavioral Hijacking ↔ 12-08 Asynchronous Agentic Poisoning；LineagePrint ↔ 08-20 Training Leaves Traces；Object Anchor / DONK / Worlds at Anchor ↔ 12-06 PROPS（34 个系统全有道具漂移）；原「趋势」第 4 条：传播不需要意图（Proof or Hack 群体实验 ↔ 12-07 Learned Behavior as Ambient Authority）。
- 其余略去的数字：JARVIS-Bench 四个任务面（隐式偏好推理 / 主动帮助预测 / 情绪感知 / 跨域迁移）；GitHubAD 1,539 万条 commit 向量；LineagePrint 按 8 张图一组取平均，25 个亲缘模型家族成员验证 AUROC 0.92，轻量后代与权重合并多归到基座；When Gates Block Context 恢复前向门值能去掉最多 20 个数量级放大，只截断导数最多 5 个；Behavioral Hijacking 的方法名 SPiCA，对再训练衍生模型迁移弱；Palimpsest 仅由其他问题触发的修订让缺失物体恢复 +7.21；KTransformers-FineTune 加 LoRA Experts 用剩余显存；Multi-LoRA 系统名 MintZero。

#### 落盘核验（改写前原文，12-11 08:06 UTC）

```
① ids cited 41 not in window []   [checked 12-11 08:06 UTC vs snapshot ~/fetch-cache/hf75 (5 buckets, mtime 12-11 07:58–12-11 07:58 UTC)]
② References label↔title mismatches 1
   ? ('2612.16496', 'Imago', 'Unlocking Compositional Visual Generation via Reinforcement Learning')
③ figs referenced 2 unresolved [] unreferenced []
④ table rows 41 upvote mismatches []   [vs snapshot ~/fetch-cache/hf75 (5 buckets, mtime 12-11 07:58–12-11 07:58 UTC)]
⑤ 正文引用 41 个 id、不在 references.bib 里 0 []
```

② 那一处是刻意用的方法名短 label（论文正文自称 Imago）。入库 41/41（3416 → 3457，逐 id 后台跑、逐行打明细，0 次 OpenAlex fallback，0 次重试）。

</details>
