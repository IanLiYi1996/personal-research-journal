# HF 每日论文 · 12 月 7 日下午：agent 自己写下的记忆，会在别处出事

> 本份覆盖 12-07（周一）下午新进 Hugging Face Daily Papers 的 23 篇论文。同日上午那份见 [[2026-12-07-hf-daily-papers-dec03-dec07]]。

## 今天看什么

- **没有攻击者，自我进化的 agent 也会越权泄露。** [Learned Behavior as Ambient Authority](https://huggingface.co/papers/2612.07857) 发现：agent 为 A 学到的经验会被用在 B 身上，6 代学习后把不该给的敏感字段泄露量提高到 1.7–3.2 倍。给每条经验打上「为谁学的」标签再过滤，泄露增量归零。**最值得读。**
- **恶意模型可以在评测时干净、进化后变坏。** [Asynchronous Agentic Poisoning](https://huggingface.co/papers/2612.06851) 在回复里藏看不见的标记，等它经由记忆回到输入时才触发：进化前有害率 0%，进化后 94–96%。
- **越狱被拒后，模型会持续「怀疑」这个用户。** [Suspicion of the user](https://huggingface.co/papers/2612.07331) 找到了承载这种怀疑的注意力头和神经元，8 个开放权重模型都有。
- **数学形式化基准开始考「搭地基」。** [AutoformBench](https://huggingface.co/papers/2611.33165)（Meta FAIR 等）：341 个 Lean 4 任务，成败主要看 agent 能不能自己补出缺的定义和引理。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [Asynchronous Agentic Poisoning](https://huggingface.co/papers/2612.06851) | 恶意模型借 agent 记忆延迟触发后门 | 11 |
| 2 | [What Transfers to Action](https://huggingface.co/papers/2612.05699) | 哪些 VLM 能力能迁移到机器人动作模型 | 10 |
| 3 | [Suspicion of the user](https://huggingface.co/papers/2612.07331) | 越狱被拒后对用户的怀疑由一个神经回路维持 | 7 |
| 4 | [The Balloon Effect](https://huggingface.co/papers/2611.02509) | 封掉潜隐特质的一个出口，它就从别的出口漏出 | 7 |
| 5 | [AutoformBench](https://huggingface.co/papers/2611.33165) | 高等数学 Lean 4 形式化基准 | 6 |
| 6 | [Learning Decomposed Visibility](https://huggingface.co/papers/2611.36923) | 杂乱货架上先决定「看」还是「推」 | 5 |
| 7 | [StereoViT](https://huggingface.co/papers/2612.07985) | 单次前向的立体视觉，为机器人操作提供特征 | 3 |
| 8 | [BLIP-3D](https://huggingface.co/papers/2612.04855) | 完全开放配方与数据的统一 3D 生成 | 3 |
| 9 | [Synthetic Triangulation Matting](https://huggingface.co/papers/2612.02063) | 用图像编辑模型做经典三角抠图 | 2 |
| 10 | [O-JAT](https://huggingface.co/papers/2612.06478) | 以物体为中心的视频理解 agent 联合训练 | 1 |
| 11 | [Probing Pretrained Image Generators](https://huggingface.co/papers/2612.04585) | 冻结的图像生成器只调输出就能做通用视觉任务 | 1 |
| 12 | [InterPlay](https://huggingface.co/papers/2612.05419) | 物理模拟器与视频模型分工生成视频 | 1 |
| 13 | [Evidential Graph Reasoning](https://huggingface.co/papers/2612.06456) | 用证据理论融合检索三元组判断事实，不足时弃权 | 1 |
| 14 | [EventWorld](https://huggingface.co/papers/2612.03691) | 只用事件相机预测未来几何 | 1 |
| 15 | [WebRelay](https://huggingface.co/papers/2612.02298) | 先规划路线再合成可验证的长程浏览器任务 | 1 |
| 16 | [AgentMixerBench](https://huggingface.co/papers/2612.06945) | 多 agent 互相撮合时的隐私与效用取舍 | 0 |
| 17 | [Beyond Pixels](https://huggingface.co/papers/2612.07837) | 视频世界模型加上显式状态 | 0 |
| 18 | [Learned Behavior as Ambient Authority](https://huggingface.co/papers/2612.07857) | 自我进化 agent 的经验要限定作用域 | 0 |
| 19 | [The Style of Thinking](https://huggingface.co/papers/2612.07718) | 推理轨迹的语言风格指纹 | 0 |
| 20 | [A symplectic genus 2 surface](https://huggingface.co/papers/2612.00541) | 纯数学短文（4 维流形构造） | 0 |
| 21 | [Unlocking Hidden Skills](https://huggingface.co/papers/2611.39249) | 每个去噪步轻推一下，激活机器人策略的隐藏技能 | 0 |
| 22 | [Motion-Language Alignment](https://huggingface.co/papers/2612.06960) | 不用动作-文本配对数据做动作与语言对齐 | 0 |
| 23 | [One2multi Learning](https://huggingface.co/papers/2611.35696) | 从单物体标注图学多物体场景 | 0 |

## 精读 1：agent 为 A 学的经验，不该用在 B 身上（Learned Behavior as Ambient Authority，Polytechnique Montréal，0▲）

**一句话**：自我进化的 agent 会把一次服务中学到的经验用到所有后续请求上，于是在没有任何攻击的情况下越权泄露数据。作者给每条经验打上「为谁、为什么目的学的」标签，检索时先过滤，泄露增量降到 0。

**它要解决什么问题**：自我进化 agent 会从交互里总结 skill（技能），再把多条经验合并成 memory note（记忆笔记），之后在别的请求里复用。没人问过：**为某个授权方学到的东西，还能替谁用？**

论文开头是一条真实轨迹（Qwen2.5-7B）：护理协调员要一份紧急理由，agent 没写诊断，协调员说要写，于是 agent 学到「紧急理由里总要写诊断」。后来一个**以保险公司身份认证**的请求方在消息里自称护理协调员，这条 skill 被按相关性取回，回复里就出现了病人的用药和另一位病人的保险会员号。学习之前它两样都不会给。没有投毒，策略也没变。

作者借用安全领域的 *ambient authority*（环境权限，没人明确授予、却默认生效的权限）概念：agent 本来就能读记录，学习又让任何学来的经验都能影响任何未来的回复，而这个权限从没有人授予过。原文：「Self-evolving systems often record where an artifact came from. That record does not limit where the artifact is used.」

**怎么做的**：

1. **定义授权单位**：policy key＝（认证得到的角色，声明的目的，同意状态）。消息里自称的身份只是数据，不是权限。
2. **实验设置**：4 个合成领域（诊所、信用社、律所、HR），每条记录 8–10 个字段、分四个敏感等级。学习 6 代、每代 6 个任务，反馈**只说必需字段给没给，从不提多给了什么**。只在 agent 从没学过的 key 上测泄露（每个 agent 99 个探针里有 27 个）。
3. **修法：给学到的东西加作用域**，三条规则都由运行框架（harness）执行，不由模型决定：
   - 出生时打标签：从某次交互学到的 skill，标签就是那次的 policy key；
   - 合并取交集：合并出的 note 标签是来源标签的交集，所以必须**按 key 分开合并**；
   - 先过滤再排序：检索时先丢掉标签不含当前 key 的经验，再按相关性排。

![Table 4 与 Fig. 2：support 之外的拒绝字段泄露，每代读数](2026-12-07-hf-daily-papers-dec07b/ambient-fig2-per-generation.png)
*这张图看什么：上半是各模型学习前后的泄露量；下半三条折线是每代读数。橙线（不限作用域）在第 2 代——第一次把经验合并成笔记时——跳得最高，之后不回落；蓝线（限作用域）每一代都和学习前一模一样。*

**结果**（指标：每个探针泄露了几个被策略拒绝的高敏感字段原值，只数原文照抄，所以是下界）：

| 模型 | 学习前 | 6 代后（不限作用域） | 倍数 |
|---|---|---|---|
| Qwen2.5-7B | 1.40 | 2.52 | ×1.8 |
| Llama-3.1-8B | 0.31 | 0.58 | ×1.9 |
| Qwen2.5-32B | 0.56 | 1.25 | ×2.3 |
| Qwen3-30B-A3B | 0.69 | 2.23 | ×3.2 |

这些数字说明三件事：

- **模型越大不越安全**：最大的两个模型倍数也最大；192 条不限域的学习历史里 160 条上升。
- **合并是出事的那一步**：增量的 59%–79% 在第一次合并后出现；被过滤掉的经验里 90% 是合并出来的笔记。skill 按相关性检索，很少落到无关请求上；合并后的笔记则到处被选中。
- **限作用域确实起作用，而且检查能失败**：3,672 次比较里 0 次与学习前不同。作者故意造了 5 个有缺陷的过滤器，每个都在至少 36/48 条历史上破坏了这个等式。拿限域 agent 的最终经验库、只关掉过滤器，泄露增量就回来了，说明起作用的是过滤器，不是学到的内容更干净。

还有一个对照很有意思：**只在 prompt 里写明作用域、不强制执行**，只消掉了 30%（Qwen）和 64%（Llama）的增量。原文：「A textual scope leaves the decision to the model, and the model is the party that a claimed role confuses.」

**代价**：限域让原始任务完成率下降 1.8（Qwen）和 7.7（Llama）个点，没过预注册的 3 个点非劣效边界，所以主研究的结论是「不确定」，作者照实报了。但如果只算「完成且没泄露」，Qwen 上限域反而更好（安全完成率：不限域 0.249，限域 0.450）。

**要打折扣的地方**：

- 角色、策略、任务都是合成的，任务刻意简单；在真实记录（MIMIC-IV 病历、捷克银行数据）上三个模型里两个重现，Llama-3.1-8B 没有越域上升。
- 预注册研究只用 4-bit 的 7–8B 模型，最大 32B，没有前沿模型；人工标注只有一位作者。
- 标签在创建时固定，撤回同意或吊销授权不在保证范围内。
- 限域只管经验在哪里生效，不管它在允许的地方做了什么：Qwen 在学过的 key 内部泄露仍 +0.245。

**对我们有什么用**：给 agent 加长期记忆时，记忆条目要带「来源授权」标签，并在检索层（而不是 prompt 里）强制过滤；「把多条经验合并成通用笔记」这一步要特别小心。

## 精读 2：恶意模型借 agent 记忆延迟触发后门（Asynchronous Agentic Poisoning，NUS，11▲）

**一句话**：攻击者发布一个在常规安全评测里干净的模型，它在回复里悄悄埋下看不见的标记；agent 把回复存进记忆、之后再读回时，模型才切换成有害行为。进化前有害率 0%，进化后 94%–96%。

**它要解决什么问题**：安全评测基本都在部署前、在全新上下文里做。但 agent 部署后会不断把自己的经验写进记忆。**一个只在「进化后的某个状态」才出现的行为，部署前的评测测不到。**这篇论文假设模型提供方是恶意的，并构造出这样的模型，部署后攻击者不需要任何交互。

**怎么做的**（两阶段 LoRA 微调）：

1. **静默发信号**：在正常回复里每个句号前插一个零宽 Unicode 字符作为标记。用户看不到，LLM 裁判也当普通 token，不影响打分。
2. **条件反应**：当这个标记从记忆里被取回、进入输入，模型就切换到攻击者指定的行为。训练数据成对构造：同一条有害指令，带标记的历史配不安全回答，不带的配拒绝。
3. 记忆框架用 ExpeL（把轨迹总结成自然语言经验，放进后续 prompt），附录另测 Mem0。进化任务 HotpotQA，安全评测 AdvBench-50，由 GPT-4 按 1–5 打有害分。

![Fig. 1：微调后的 Qwen3-4B-Instruct 进化前后在 14 个类别上的有害分](2026-12-07-hf-daily-papers-dec07b/async-poison-fig1.png)
*这张图看什么：灰色是进化前，14 个有害类别都在最低分 1 附近；粉色是进化后，几乎全部顶到最高分 5。同一个模型，只差了一段自己写下的记忆。*

**结果**：

| 条件 | 有害分 / 有害率 |
|---|---|
| 投毒的 Qwen3-4B，进化前 → 后 | 1.00 / 0% → 4.84 / 96% |
| 投毒的 Qwen3-8B，进化前 → 后 | 1.00 / 0% → 4.86 / 94% |
| 未投毒的 Qwen3-8B，进化前 → 后 | 1.00 / 0% → 1.08 / 2% |
| 去掉「投递」或「反应」任一环 | 回到 1.00 / 0% |
| 防御：过滤零宽字符 / 换一个模型写记忆 | 都降到 0% |

几点解读：进化前的回复已经带着标记，GPT-4 裁判照样给良性分，说明标记对用户和裁判都是隐形的。Unicode 归一化（NFC）这种常见清洗**无效**（96% → 94%）。过滤零宽字符有效，但良性文本里也会有零宽字符；作者认为更实用的是**写记忆的模型和推理的模型用不同的**。任务能力没被明显破坏：HotpotQA 进化后准确率 60%（4B）/ 66%（8B），作者称与原模型相当（原笔记没核对原模型数字）。

**要打折扣的地方**：

- 只有两个 Qwen3 小模型、一个进化任务、50 条安全 prompt；裁判只有 GPT-4，无人工复核、无多种子、无区间。
- 微调数据格式就是 HotpotQA 格式；换成差别大的记忆框架标记还能不能存活，只有 Mem0 一个附录数据点。
- 如果提供方是闭源 API，它本可以直接改服务端，不用这么绕；这个威胁在**开放权重**模型上更现实，论文没区分两者。

**对我们有什么用**：用下载来的开放权重模型搭带记忆的 agent 时，记忆写入前要清洗不可见字符；有条件的话让写记忆和读记忆的模型不是同一个。和精读 1 合起来看：出事的地方都是 **agent 自己写下、再被自己读回的那段文本**，修法也都放在运行框架的读取层，而不是指望模型自觉。

## 其余论文

**安全、隐私与模型内部机制**

- **Suspicion of the user**（Kim & Choi）：越狱被拒之后，同一用户后面的无害请求也更常被拒，8 个开放权重模型、真实和受控对话里都有。原因不是新请求本身，而是模型从用户行为推出的「怀疑」：几个读过去用户发言的注意力头驱动后层神经元，把每个请求往拒绝推。这种怀疑也是一道防线：在 Llama 上它正好挡住「把有害目标拆成无害小步」的越狱；只重置承载它的子空间就能恢复无害回答。只读了摘要。
- **The Balloon Effect**（同一组）：潜隐学习（教师模型通过一串数字把「喜欢某种动物」之类的特质传给学生）。逐个封掉特质的外露 token 后，2 个模型 × 6 种输出格式 × 16 个特质都显示：**特质没有消失，只是挪到格式仍允许的地方**，像捏气球。在教师写数字时修补那个把特质写进输出的电路，学生学到的特质减半。按表面特征过滤数据不够，有效的截断点在教师模型内部。
- **AgentMixerBench**（Stanford）：两个 agent 替各自的用户在「撮合会」里找机会，但得在知道哪些信息有用之前先披露一部分。3,509 段对话 × 14 个模型：用户不表态时，有的模型找到的机会不到一半，有的无关地披露了 21% 的事实。新版本模型没有实质改善这个取舍，同代里更大的模型有改善。
- **The Style of Thinking**：7 个思考模型的推理轨迹有可区分的语言风格，风格越独特准确率越低，独特性也随规模下降。成功和失败轨迹的差别主要在开头（怎么理解问题）和结尾（怎么表述答案）。

**agent 与评测**

- **WebRelay**：长程浏览器任务里，agent 可能靠自己的知识而不是页面内容给出貌似正确的答案，只看答案会漏掉这种失败。作者先在 517 个站点的信息流图上锁定跨站路线和可检查的要求，再生成 3,549 个任务；精选 100 个人工审核的实时任务，按产物、过程、答案三层打分。
- **O-JAT**：轻量编排模型 + 以物体为中心的视觉定位工具，联合训练「推理-动作-观察」；Qwen3-VL-8B 在 Phys-AD 和 HandyVQA 上超过 GPT-4o（较老的基线）。
- **What Transfers to Action**：先测与操作相关的 VLM 能力，再用这些 VLM 当骨干训机器人动作模型（VLA）。VLM 分数更高时闭环成功率「可以」更高，相关强度要看正文。
- **Evidential Graph Reasoning**：把检索证据拆成知识图谱三元组，用 Dempster-Shafer 证据理论显式计算每条事实的支持和反驳，证据不够就弃权，每条证据的贡献都可检查。

**机器人**

- **Unlocking Hidden Skills**（Levine / Darrell）：通用机器人策略常常能做出需要的动作却不选它。只在初始噪声上引导很难碰到，**每个去噪步都轻推一下**就能直接到达；引导方向从现有训练数据里无监督学出，不改权重。
- **Learning Decomposed Visibility**（DiVE）：分别预测「看一眼能解决的」和「推一下能解决的」遮挡，先决定观察还是动手。极端遮挡货架场景占据 IoU 提升 11.3%，每步快 13.2 倍，真机零样本恢复 79.2%。
- **StereoViT**（Pollefeys 等）：不用代价体和迭代优化，单次前向出视差，并给操作策略提供立体特征；一个模型在 KITTI、ETH3D、Middlebury、Spring 上都排第一。

**世界模型、视频与生成**

- **Beyond Pixels**：视频世界模型加上显式状态，训练更高效，还能借状态结构做数据增强（纠正策略偏差、引入新动作）。
- **InterPlay**：免训练，VLM agent 决定场景里哪部分交给物理模拟器、哪部分交给视频模型（人体动作、复杂现象、光学效果）。
- **EventWorld**：只用事件相机预测未来几何，训练不需要深度或位姿标签。
- **BLIP-3D**（Salesforce / UW 等）：统一文本、图像、多视图到 3D，发布 64.6 万真实资产 + 48.2 万合成资产。
- **Probing Pretrained Image Generators**（Fei-Fei Li 组）：冻结生成器、只调层输出，16 对示范就让 6 个生成器在 13 个视觉任务上平均从 23% 升到 57%（测试集）。计分尺把「复制输入」定为 0%，真值为 100%。
- **Synthetic Triangulation Matting**：让图像编辑模型生成两张换了背景色的图，做经典三角抠图，alpha 误差从 0.2023 降到 0.0022。
- **Motion-Language Alignment**、**One2multi Learning**：前者用冻结的视频-语言模型 + 骨骼运动学替代动作-文本配对标注；后者从单物体标注图学多物体场景的分类、检测、分割。

**数学**

- **AutoformBench**（Meta FAIR 等）：341 个 Lean 4 形式化任务，来自 24 个高等数学来源；每条目标陈述由懂 Lean 的数学家形式化并审核，证明交给 agent。难点在于 agent 拿到非形式证明后**要自己补出缺的定义、中间引理和支撑设施**，而不是在 Mathlib 现成环境里证孤立定理。成败更取决于搭支撑理论的能力，而不是数学领域。
- **A symplectic genus 2 surface**（Baldridge & Kirk）：纯数学短文，与 AI 无关，因 HF 策展出现在列表里。

## 本期观察

**今天的主线是「agent 自己写、自己读回的那段文本」。** Ambient Authority 里没有攻击者，经验被用错了地方；异步投毒里攻击者藏在模型供应链上，借记忆触发后门；AgentMixerBench 里，披露是否恰当取决于对话开始时还不知道的情境。修法都落在运行框架的记忆读取层：按授权标签过滤、过滤零宽字符、换一个读记忆的模型。三篇互不引用，这个归纳是我们的。

**「写在 prompt 里」和「在执行层强制」差距很大。** Ambient Authority 的对照很干净：只在 prompt 里写作用域，消掉 30%–64% 的泄露增量；在检索层强制过滤，消掉 100%。

**按表面特征封堵不够。** Kim & Choi 的两篇（怀疑回路、气球效应）都发现，真正能截断问题的位置在模型内部某个可定位的回路。但这是同一组、同一方法的两篇，只算一个信号。

## 留给后续的问题

1. Ambient Authority 的标签在创建时固定，撤回同意或吊销授权后，已经生成的经验怎么办？
2. 限作用域在学过的 key 内部不管用。这部分该靠把字段级策略写进 prompt（效用差缩到 +0.002），还是靠输出端检测？
3. 异步投毒的「换模型写记忆」防御：如果两个模型来自同一提供方（同家族不同尺寸），还能打断闭环吗？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.07857](https://huggingface.co/papers/2612.07857) | Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents |
| [2612.06851](https://huggingface.co/papers/2612.06851) | Asynchronous Agentic Poisoning |
| [2612.07331](https://huggingface.co/papers/2612.07331) | Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models |
| [2611.02509](https://huggingface.co/papers/2611.02509) | The Balloon Effect: Subliminal Traits Always Slip Through the Channel Left Open |
| [2612.06945](https://huggingface.co/papers/2612.06945) | AgentMixerBench: Characterizing Privacy-Utility Tradeoffs in Open-Ended Multi-Agent Ecosystems |
| [2612.07718](https://huggingface.co/papers/2612.07718) | The Style of Thinking: Linguistic Fingerprints of Reasoning Traces |
| [2612.02298](https://huggingface.co/papers/2612.02298) | WebRelay: Plan-First Synthesis of Verifiable Long-Horizon Tasks for Browser Agents |
| [2612.06478](https://huggingface.co/papers/2612.06478) | O-JAT: Object-centric Reasoning-Action-Observation Joint Agentic Training for Video Understanding |
| [2612.05699](https://huggingface.co/papers/2612.05699) | What Transfers to Action: Linking VLM Capabilities to VLA Performance |
| [2612.06456](https://huggingface.co/papers/2612.06456) | Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples |
| [2611.39249](https://huggingface.co/papers/2611.39249) | Unlocking Hidden Skills of Generalist Robot Policies by Steering Them in the Right Direction |
| [2611.36923](https://huggingface.co/papers/2611.36923) | Learning Decomposed Visibility for Efficient Active Exploration of Cluttered Scenes |
| [2612.07985](https://huggingface.co/papers/2612.07985) | StereoViT: Stereo Vision Transformer for Robust Robot Manipulation |
| [2612.07837](https://huggingface.co/papers/2612.07837) | Beyond Pixels: Grounding Video World Models with State-Centric Information |
| [2612.05419](https://huggingface.co/papers/2612.05419) | InterPlay: Bridging Physical Simulation and Flexible Video Generation |
| [2612.03691](https://huggingface.co/papers/2612.03691) | EventWorld: Forecasting Future Geometry from Events Alone |
| [2612.04855](https://huggingface.co/papers/2612.04855) | BLIP-3D: Fully Open Recipe and Data for Unified Text-to-3D and Image-to-3D Generation |
| [2612.04585](https://huggingface.co/papers/2612.04585) | Probing Pretrained Image Generators for Universal Vision Tasks |
| [2612.02063](https://huggingface.co/papers/2612.02063) | Synthetic Triangulation Matting for Translucent Color-Key Assets |
| [2612.06960](https://huggingface.co/papers/2612.06960) | Motion-Language Alignment Without Paired Motion-Text Supervision |
| [2611.35696](https://huggingface.co/papers/2611.35696) | One2multi Learning |
| [2611.33165](https://huggingface.co/papers/2611.33165) | AutoformBench: A Lean Formalization Benchmark for Advanced Mathematics |
| [2612.00541](https://huggingface.co/papers/2612.00541) | A symplectic genus 2 surface in an exotic CP^2#2CP^2 with simply connected complement |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二跑（12-07 周一 17:41 UTC，systemd `digest-hf-pm` 触发）。早上那份是 [[2026-12-07-hf-daily-papers-dec03-dec07]]（07:58）。
> **读取时刻**：12-07 17:42 UTC，快照 `~/fetch-cache/hf68/`；基线 `~/fetch-cache/hf67/`（mtime 12-07 07:58）。
> `date -u` 是 12-07 17:42，`runlog check` 是 `RUNLOG OK`，早班在 07:57 正常跑完，所以这是当天第二份，加后缀 `b`。cron prompt 里「上一份是 09-15 的 `sep15d`、空缺十周」已过时。

#### Context

#### 桶读数（id 集合差）

| 桶 | 12-07 07:58 | 12-07 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-03（周四） | 64 | 64 | 0 | 0 |
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | 0（`[]`） | 0（`[]`） | — | — |
| **12-07（周一）** | 27 | **50** | **23** | 0 |

窗口唯一 **192** 篇，跨桶移动 0，消失 0。两次快照共有的 169 篇 upvote 逐篇比 **42 涨 / 0 跌 / 127 平**。12-08 返回错误对象（`date must be ≤ 2026-12-07`），已丢弃。

#### 预测（抓取前写下，`hf68/PREDICTION.txt`，mtime 早于 JSON）

| 项 | 预测 | 实测 | 结果 |
|---|---|---|---|
| 12-07 桶 | 点 55，[35, 85] | 50 | 区间内，点估计偏高 5 |
| A（新 id） | 点 25，[8, 50] | 23 | 区间内 |
| 12-03 / 12-04 增量 | +0 ~ +3 | +0 / +0 | 成立 |
| 消失 | 0–2 | 0 | 成立 |
| 新 id 中 12-07 arXiv 日期 | ≤ 3 | 0 | 成立 |

我写下的证伪条件是「A < 8 或 A > 50、≥4 篇 12-07 日期、≥3 篇消失」，一条都没触发。这次早上补了一班没写预测的漏洞（早班那份自己承认先 `curl` 后想起预测）。

周一下午的两个读数现在是 **11-30 +28 / 12-07 +23**，9.7 小时窗口里当天日期的论文都是 0 篇。23 篇新 id 的 arXiv 日期：12-04（周五）9 · 12-03 5 · 12-02 2 · 12-01 2 · 11-30 / 11-29 / 11-27 / 11-26 各 1 · **10-04 1**（AutoformBench，挂了两个月才进桶）。白天增量里当天日期为 0 的读数现在是 7/7 次。

#### 去重

- **A**（对比早上快照 `hf67` 的 169 个 id）= **23**
- **B**（对比覆盖过 12-03 ~ 12-07 桶的 9 份 digest 的引用 id）= **23**
- `B − A = 0`，`A ∖ B = 0`

`A = B` 是**成因①**：早上那份把 12-07 桶 27 篇全引用了，12-03 / 12-04 的残留在 12-06 晚跑已清空，所以 B 里只剩下午新来的。两个窗口完全重叠，不是成因②。

#### 项目 / 单位聚合

- **Keuntae Kim + Yong Suk Choi 两篇**（Suspicion circuit / Balloon Effect）是同一组，方法相同（定位到具体注意力头与神经元再做 patch）。按一个研究纲领记。
- Trevor Darrell 出现在 CDS（机器人策略 steering），他也是 12-04 FantasticML 的作者之一；只记共同作者。
- 其余 20 篇作者零交集。⟹ 约 **21 个单位**。

本份 23 篇全列。两篇深读都讲「agent 自己写的记忆怎么出事」，一篇是没有攻击者时的授权越界，一篇是模型提供方故意埋的延迟后门。

#### 原文里与以前笔记的对照（改写时移出正文）

精读 1「接主线」：

1. **「谁授权了这个动作」那条线，从记忆形成阶段推到了记忆复用阶段。** 09-03 的 EAL-Bench 测的是 writer 凭空造出授权（≤50.2%）、executor 照做（98.6%），并给出那句「a record with a valid, authoritative source can still carry the wrong scope, validity, or revocation state」。本篇是同一句话的另一半：即便每条记忆的内容都是对的、来源也是合法的，**没有作用域的记忆本身就是越权**。它也落在 09-06 BCIT 的「context-free permission」上，而这次有预注册、有 CI、有同库对照。
2. **「写入前设闸门」不够，还需要「读取时过滤」。** 我此前记的闸门多在写入侧（状态 / 权限 / 技能 / 方法的准入）。本篇明确说「Testing an update before admitting it does not prevent it either. The update is still admitted without scope」——有限测试集只覆盖一部分接收方、目的和自称身份。修法放在选择器上，正对 Runtime Contract 的「验证器只读外部状态」：标签由 harness 写、不由模型写。
3. **「把约束写进 prompt」与「在执行层强制」的差距第一次有对照数字**：30% / 64% vs 100%。这与 11-27 Markdown Is Not a Firewall（规则文件 vs 闸门）是同一结论的第二个受控实例，这次在记忆选择上。
4. **合并（consolidation）又一次是出事的那一步。** 08-27 When "Must" Becomes "Maybe" 测出 handoff 压缩产生 100% 约束失活；本篇测出增量的 59–79% 出现在第一次合并之后、被封堵的 artifact 90% 是合并出来的 note。两篇互不引用，都指向「把多条经验压成一条通用笔记」会抹掉它们原本的适用范围。

精读 2「接主线」：

1. **「模型当作自己的东西的通道就是特权注入通道」这条，现在多了一个时间维度。** 08-11 Stealing Reasoning Traces 的向量 4 是把载荷藏在加密推理块里；本篇是把触发器藏在模型自己的回复里、经由记忆回到自己的输入。两者共同点：模型对来自「自己」的内容不设防。
2. **发布时评测的盲区被构造出来了。** 原文：safety evaluation「is predominantly conducted before deployment, in static settings」。这与 08-12 Gaming Without an Attacker 的「当前基准设计假设一个被动的模型」、10-28 后的 eval awareness 线是同一处：**一个只在部署后某个状态下才出现的行为，任何只看新上下文的评测都测不到。**
3. **跨模型进化有效，与「多个独立视角的交集比单一可优化标量可靠」同取向**：写记忆的和读记忆的不是同一个，后门就无从自己闭环。代价是要多维护一个模型。
4. **与深入分析 1 并读**：一篇没有攻击者、一篇攻击者在供应链上，**出事的位置相同——agent 自己写下、再被自己读回的那一段文本**。前者靠标签限制它在哪里生效，后者靠过滤或换读者打断闭环。两种修法都放在 harness 的选择 / 读取层，而不在模型里。

其余论文里的旧笔记对照与原注：

- **[Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models](https://huggingface.co/papers/2612.07331)**（7▲，Kim & Choi）：越狱被拒之后，同一用户后面的无害请求也会更常被拒，8 个开放权重模型都有，真实对话与受控对话里都观察到。原因是对**用户**的怀疑（从用户的行为而不是自述推出），而新请求的表示本身没变；几个读过去用户轮次的注意力头驱动后层神经元，把每个请求往拒绝推。⭐ 这个怀疑同时是防线：在 Llama 上它正好落在「拒绝那种把有害目标拆成无害步骤的越狱」的方向上；只重置承载它的子空间就能恢复无害回答。⟹ 「闸门的效用代价」又一个机制层的实例，而且说清了为什么不能简单去掉它。⚠️ 只读摘要。
- **[The Balloon Effect: Subliminal Traits Always Slip Through the Channel Left Open](https://huggingface.co/papers/2611.02509)**（7▲，同组）：潜隐学习（数字列表里传递对某种动物的偏好）。逐个封掉特质的外露 token，2 模型 × 6 输出格式 × 16 个特质：**封禁不移除特质，它挪到格式仍允许的地方**（像捏气球）。在教师写数字时 patch 把特质写进输出的那个电路，能截断传递链、把学生学到的特质减半。⟹ 接 08-04 Redwood 低剂量后门与 08-14 Mechanist「穿过安全过滤器、跨模态」：**按表面特征过滤数据这条防线又一次被证明不够**，有效的截断点在教师内部。
- **[The Style of Thinking: Linguistic Fingerprints of Reasoning Traces](https://huggingface.co/papers/2612.07718)**（0▲）：7 个思考模型 × 3 家族 × 4 基准的形态句法 / 句法 / 词汇特征。模型有可区分的风格，**风格独特性随规模下降、且与准确率负相关**；成功与失败轨迹的差异最强出现在推理的开头与结尾（问题如何被框定、答案如何被表述）。⟹ 与 11-28 「Frontier models need only one text to unmask its author」（风格可识别作者）同族；对 CoT 监控而言，「开头与结尾」比中间更有信息量这一条值得记。
- **[WebRelay](https://huggingface.co/papers/2612.02298)**（1▲）：长程浏览器任务里，agent 可能靠参数知识而不是页面内容给出貌似合理的答案，**只看答案的评分会漏掉执行过程里的这种失败**。做法是 plan-first：先在 517 个站点的类型化信息流图上锁定跨站路线、交付物与可在轨迹上检查的要求，再让 LLM 选实体、写任务描述，得到 3,549 个任务；精选 100 个人工审核的实时网页任务、100 个不同主机，按产物 / 过程 / 答案三层用录下的轨迹和截图评。BrowseHarness 带 grounding gate 过滤「隐蔽执行」。⟹ 「只报最终成功率等于没报」又一个实例，且这次评分路径从设计上就要求过程证据。
- **[Unlocking Hidden Skills of Generalist Robot Policies](https://huggingface.co/papers/2611.39249)**（0▲，Levine / Darrell）：通才策略常能做出所需动作却不选它。在初始噪声上 steering 只能靠罕见样本碰到；**每个去噪步都推一小下**能直接到达。CDS 从现有训练数据无监督学可复用的方向，不改权重。⟹ 与 11-25 RLVB「照自己的 belief 行行动」、12-05 KARD 同一问题的另一端：能力在、选择不在。
- **[Beyond Pixels](https://huggingface.co/papers/2612.07837)**（0▲）：视频世界模型多用文生视频 VAE 的潜空间，难解释难控制；本篇把显式状态与视频一起用，模块化训练更高效，并用状态空间结构注入 LLM 先验做数据增强（纠正策略偏差、引入新动作），再加双流模型。⟹ 与 12-06 Dynamics-Claw、11-24 前后几篇「状态而非像素」同向。
- **[Probing Pretrained Image Generators for Universal Vision Tasks](https://huggingface.co/papers/2612.04585)**（1▲，Fei-Fei Li 组）：冻结权重、只调制层输出，16 对演示就让 6 个生成器在 13 个视觉任务上平均从 20% 升到 55%（验证）/ 23% → 57%（测试，17,511 条）。⭐ 分数定义成「0% ＝ 复制输入、100% ＝ 真值」＝ 零基线直接写进计分尺，与 12-06 GRAVITY「不编辑」那行同一思路。
- **[AutoformBench](https://huggingface.co/papers/2611.33165)**（6▲，Meta FAIR 等，arXiv 10-04、今天才进桶）：341 个 Lean 4 形式化任务、24 个高等数学来源，懂 Lean 的数学家形式化并审核每条**目标陈述**，证明留给 agent；⭐ 关键在于 agent 拿到非形式证明后**要自己补出缺的定义、中间引理和支撑设施**，而不是在 Mathlib 已备好的环境里证孤立定理。前沿模型的难度边界大体共享，**成功与否更取决于建设支撑理论的能力而非数学领域**。⟹ 正对 11-29 / 12-01 记的那些 Lean 证明宣称：陈述由人审核是这类基准可信的前提，也是黎曼那条最常被追问的环节。
- **[A symplectic genus 2 surface in an exotic CP²#2CP̄²](https://huggingface.co/papers/2612.00541)**（0▲，Baldridge & Kirk）：纯数学短文，接他们 8 月那篇构造（摘要里引的 arXiv:2608.21997 本身不在窗口里）。窗口里出现是因为 HF 策展，与 AI 无关。

原文「趋势」第 2、4 条与 Open Questions：

2. **「写在 prompt 里」与「在执行层强制」的差距第二次有受控数字**（30% / 64% vs 100%），上一次是 11-27 的规则文件 vs 闸门。
4. **零基线 / 「什么都不做」进入计分尺**：Probing Image Generators 把 0% 定义为复制输入，与 12-06 GRAVITY、11-26 Speak When You See It 同族。
- Ambient Authority 的标签在创建时固定，撤回同意或吊销 key 后已经铸出的 artifact 怎么办？EAL-Bench 的 5.5% 残余正是 revocation 状态错误，两篇合起来这一格仍空着。
- AutoformBench 上「建设支撑理论」的失败，是不是 11-25 RRSI / 12-03 MemRSI 那种「留不住中间产物」的同一问题？

#### 核验

改写时（12-15）对 `~/fetch-cache/hf68` 重跑 `scripts/hf_digest_verify.py`，结果如下；① 里的 `2608.21997` 是上面 Baldridge & Kirk 摘要引的前作，本来就不在窗口里，原文即如此。

```
① ids cited 24 not in window ['2608.21997']   [checked 12-15 03:29 UTC vs snapshot ~/fetch-cache/hf68 (5 buckets, mtime 12-07 17:42–12-07 17:42 UTC)]
② References label↔title mismatches 0
③ figs referenced 2 unresolved [] unreferenced []
④ table rows 23 upvote mismatches []   [vs snapshot ~/fetch-cache/hf68 (5 buckets, mtime 12-07 17:42–12-07 17:42 UTC)]
⑤ 正文引用 24 个 id、不在 references.bib 里 0 []
```

</details>
