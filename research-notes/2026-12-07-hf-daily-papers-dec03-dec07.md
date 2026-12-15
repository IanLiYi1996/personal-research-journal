# HF 每日论文 · 12 月 7 日早班：同一份代码跑四次，成功率从 10% 到 100%

> 本份覆盖 12-07（周一）早上新进 Hugging Face Daily Papers 的 27 篇论文，多数是周末积压、周一一起收录的。上一份见 [[2026-12-06-hf-daily-papers-dec06b]]。

## 今天看什么

- **让 AI 改代码时，怎么防止把「运气好」当成「改进了」？** [BennuFork](https://huggingface.co/papers/2612.07080) 先测出机器人仿真里的噪声有多大（同一程序四次成功率 10 / 43 / 100 / 10），再据此设计一个事先写好的验收规则。147 次尝试只合并了 31 个改动，还如实报告了被误拒的真修复。**最值得读。**
- **稀疏注意力省下的计算量，为什么不一定变成速度？** [MiniMax MSA2](https://huggingface.co/papers/2612.07395)（MiniMax）按 GPU 的实际瓶颈重新设计稀疏注意力：KV 缓存比上一代小 4 倍，kernel 吞吐快 4.5–8 倍。
- **agent 评测开始把「没做错事」写进分数。** [ORGWorld](https://huggingface.co/papers/2612.04464) 要求一整个模拟工作日全部做完且没碰禁区，最好的模型 69.6%，18 个模型里 13 个低于 20%。
- **只给权重、不给运行权限，LLM 几乎修不好坏模型。** [Bench-DoReMi](https://huggingface.co/papers/2612.04093)：能跑模型时修好 62%，只给权重时 4%。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [CodeV](https://huggingface.co/papers/2612.07890) | 先写代码生成时空代理，再交给扩散模型渲染成视频 | 31 |
| 2 | [MiniMax MSA2](https://huggingface.co/papers/2612.07395) | 按 GPU 硬件约束重新设计的稀疏注意力（MiniMax-M4） | 31 |
| 3 | [Social World Models](https://huggingface.co/papers/2611.35062) | 社会世界模型：角色积累经历、长出故事 | 25 |
| 4 | [Inverse VFX](https://huggingface.co/papers/2612.03822) | 从文本与视频反推可执行的特效树 | 22 |
| 5 | [PokéWorld](https://huggingface.co/papers/2612.07628) | 在数小时的宝可梦流程上训练视频世界模型 | 20 |
| 6 | [EasySwitch](https://huggingface.co/papers/2612.05000) | 流式数字人切换参考人物时保持一致 | 16 |
| 7 | [Robots Should Not Start Over](https://huggingface.co/papers/2612.05284) | SnowBall：机器人用经验库 + 冻结 VLM，不必每次从头来 | 14 |
| 8 | [VideoPkg](https://huggingface.co/papers/2612.06392) | 给小模型视频 agent 一个 Python 工具包和运行框架 | 12 |
| 9 | [ORGWorld](https://huggingface.co/papers/2612.04464) | 九小时模拟公司工作日里的 agent 同事评测 | 12 |
| 10 | [Denoising Predictive Coding](https://huggingface.co/papers/2612.07941) | DPC：把视频生成模型变成端到端世界模型 | 11 |
| 11 | [The True Teacher Is Data](https://huggingface.co/papers/2612.05783) | DaRo：只用目标图像监督扩散模型采样的每一步 | 11 |
| 12 | [GC-Motion](https://huggingface.co/papers/2611.38624) | 流式文本生成人体动作，可控粒度 | 11 |
| 13 | [InterMo](https://huggingface.co/papers/2611.38824) | 双人对话语音驱动的流式交互动作 | 11 |
| 14 | [NatureSwarm](https://huggingface.co/papers/2612.06455) | 千 agent 规模下，中心协调何时失效 | 10 |
| 15 | [ExecHMR](https://huggingface.co/papers/2611.38651) | 恢复机器人能执行的人体动作 | 9 |
| 16 | [MobileWorld-Safety](https://huggingface.co/papers/2612.07271) | 手机 agent 的安全、合规与「该问才问」 | 7 |
| 17 | [GigaWorld-Policy-0.6](https://huggingface.co/papers/2611.40739) | 从人类视频学灵巧操作 | 6 |
| 18 | [ProgramGen](https://huggingface.co/papers/2612.03336) | 把真实代码仓库变成长程编码训练环境 | 5 |
| 19 | [CoRe](https://huggingface.co/papers/2611.31397) | 理解与生成共同训练一个表征（Apple，3.83 亿参数从零训） | 4 |
| 20 | [Projective Steering](https://huggingface.co/papers/2611.38708) | 找出 1% 管空间关系的注意力头，再定向放大 | 3 |
| 21 | [GTM](https://huggingface.co/papers/2612.05610) | 用视频生成模型做零样本 3D 形状对应 | 2 |
| 22 | [WebVibe](https://huggingface.co/papers/2611.34292) | 先在浏览器里验证交互，再反推规格的网站生成数据 | 2 |
| 23 | [Beyond Generative Modeling](https://huggingface.co/papers/2612.07087) | VLD-WAM：直接预测视觉潜空间的帧间变化来学动作 | 1 |
| 24 | [Xiaomi-Robotics-U1](https://huggingface.co/papers/2612.01730) | 340 亿参数的多视角具身场景编辑模型 | 1 |
| 25 | [ProxyCam](https://huggingface.co/papers/2612.00794) | 用粗糙 3D 代理做极端视角的视频重拍 | 1 |
| 26 | [BennuFork](https://huggingface.co/papers/2612.07080) | 开发期并行分叉编码 agent，产出推理时不调 LLM 的机器人程序 | 0 |
| 27 | [Bench-DoReMi](https://huggingface.co/papers/2612.04093) | LLM 能不能直接改权重修好有故障的领域模型 | 0 |

## 精读 1：先量噪声，再决定接不接受改进（BennuFork，0▲）

**一句话**：BennuFork 让多个编码 agent 并行改一个机器人控制程序，用一条**事先写死、按实测噪声设计**的验收规则决定哪些改动能合并；最终交付的程序在推理时完全不调用 LLM。

**它要解决什么问题**：让 agent 反复改代码、挑分数高的版本，看起来很合理。但机器人仿真的噪声大得惊人：作者测到，同一个插入程序、同样三个布局、同一台 GPU，跑四次的平均成功率是 10%、43%、100%、10%。在这种噪声下只看「这次分数更高」，合并进来的很可能是运气。

**怎么做的**（作者叫它 Sprout-and-Graft，「发芽再嫁接」）：

1. **主干 + 分支**：每个任务有一个长期运行的编码 agent 会话（trunk，主干），把任务写成只读官方观测的控制程序。主干卡住时，从它冻结的代码上分叉出新会话（sprout），通常两个：一个专打最大的剩余失败，一个换策略。分支被明确告知：**主干说「修不了」「物理极限」的结论只是待检验的假设**。
2. **默认关闭**：每个分支有 3–6 小时时间盒，新行为都放在默认关闭的开关后面，起始配置与主干逐字节相同。
3. **事先写好的验收闸门**：分支结束时冻结一个候选，只有在它**从没见过的保留布局**上同时满足两条才合并：候选与基线在同样布局、同样顺序上交错跑三遍，累计多赢至少 3 次；**任何一个布局都不能掉 2 次或更多**。
4. 最终交付的程序推理时不调用任何 LLM/VLM，每步只花程序逻辑和本地感知（三个视角的深度约 170–190 ms）。对照的「模型在环」方案每个 episode 要 40 次 LLM 调用。

![同样的代码、同样的布局、同样的顺序、同样的 GPU，结果仍然不同](2026-12-07-hf-daily-papers-dec03-dec07/bennufork-noise.png)
*这张图看什么：论文 Figure 11。(a, b) 两次完全相同的运行，第 0 步画面就有 36–94% 的像素不同；(c) 同一插入程序跑四次，均值 10 / 43 / 100 / 10；(d) 同一投币程序六轮在 60.0–88.6 之间。这就是验收规则必须配对、交错、事先写死的原因。*

作者在 §7.2「Why the referee is fixed in advance」里列了四种噪声，都是在代码、布局列表、布局顺序、GPU 主机全部相同时测的：

| 噪声来源 | 实测 |
|---|---|
| 渲染不确定 | 第 0 步 36–94% 像素不同，传到感知后目标位置偏 0.03–0.93 mm |
| 结果摆幅大 | 钥匙插入三次 78.8 / 36.2 / 57.5；分清一个 25% 和一个 0% 的布局约需 10 次运行 |
| 批内顺序有影响 | 同一布局放第一个成功、放第二第三个失败（同一仿真会话里画面会漂移） |
| 存档基线会骗人 | 当天早些时候测的基线某布局 3/4，同代码和候选并排跑是 0/4 |

最后一条最关键：拿候选和「之前存下来的基线分数」比，可以在任意方向上造出很大的效应。所以两边必须同一轮、并排跑。

**结果**：12 轮、147 个分支、约 17,000 个仿真批次（18 天，最多 32 张 GPU）。

| 结果 | 个数 |
|---|---|
| 通过闸门、合并 | **31** |
| 被拒 | 56 |
| 没提出候选 | 35 |
| 其他（天花板任务只查不损失 / 没进最终评估 / 人工例外合并） | 13 / 8 / 4 |

大约五个里合并一个，越到后面越少。第 12 轮换成事先写好的符号检验闸门，一个都没采纳。几个案例说明闸门挡的是什么：

- **挡住了「总分更高」的坏改动**：一个钥匙插入的分支总共多赢 6 次，但一个布局从 3/3 掉到 1/3。只看总分会合并它。
- **也挡住了一个真修复**：一个分支修了真实的阈值 bug（74.3 vs 84.3），但没满足「不损失」规则，没合并。作者把这个代价写明了。
- **推翻了主干的旧结论**：投币任务主干把 88 次失败中的 82 次归为「亚毫米接触物理，修不了」。被告知「这只是假设」的分支重读日志，发现夹点偏了 3–9 mm，改正后第一次夹住率从 27/40 升到 29/31。

最终在 RoboDojo 自测的 seed 2 上得 86.4 分、成功率 81.0%，高于最好的官方条目（74.2 / 68.9%）。

**要打折扣的地方**：

- seed 2 不是官方隐藏评测，而且有几次后期合并用过 seed 2 的布局，严格说不算留出集，作者在摘要里就写了。
- 保留集只能发现保留集里出现过的失败：有两个分支针对的失败在 10 个保留布局里只出现一次，闸门原理上不可能合并它们。
- 开发期用了仿真器内部状态（参考控制器、真值日志），推理零 LLM 的代价是开发期 17,000 个批次；真机结果只是定性的。
- 0▲、单一基准、单一团队。值得借鉴的是方法和噪声测量，不是 86.4 这个分数。

**对我们有什么用**：任何「让 agent 自己迭代改进」的流程都可以抄三件事：先测清同一配置重复跑的噪声；新旧版本同一轮并排跑，不和存档分数比；把「上一个 agent 的结论当假设」写进下一个 agent 的任务说明。

## 精读 2：稀疏注意力省了计算量，不等于省了时间（MSA2，MiniMax，31▲）

**一句话**：MiniMax 的 MSA2 按 GPU 的实际瓶颈重新设计稀疏注意力，用在 MiniMax-M4 上，每 token 每层的 KV 缓存比上一代（M3）小 4 倍，kernel 吞吐快 4.5–8 倍。

**它要解决什么问题**：稀疏注意力（只对挑出来的一部分历史 token 算注意力）理论上省很多计算。但论文开头就说：**减少理论 FLOPs 不会自动变成端到端加速**。GPU 实际快不快取决于三件事：矩阵单元每次读数据能做多少运算、算指数函数（softmax 里的 exp）的专用单元吞吐、计算/通信/访存怎么排。作者举了反例：有一份 NSA 实现在某些情况下比全注意力还慢。

第一代 MSA 建在 GQA（分组查询注意力，几个 query 头共享一组 KV）上，分两支：Index Branch 按 128-token 一块挑出相关的 KV 块，Main Branch 在挑中的块上算精确注意力。

**怎么做的**（四个改动，各对应一条硬件约束）：

| 部件 | 改法 | 解决的瓶颈 |
|---|---|---|
| 主分支 | 改成所有 query 头共享一份 KV（MQA），加宽头维到 256 | 每个读进来的 KV 被所有头复用，块可以切得更细 |
| 索引打分 | 多头分数取最大值，不算 exp | 算 exp 的单元在低精度下是瓶颈 |
| 索引 key 压缩 | 学出来的池化代替平均池化，压缩 4 倍 | 索引缓存和索引矩阵乘的开销 |
| **两层前瞻（lookahead）** | 第 n 层的索引分支读第 n−2 层的残差，提前算好要哪些块 | 挑块和从主机搬 KV 移出关键路径，**整份 KV 缓存可以放到主机内存或 SSD** |

一个工程细节：16-token 一块、FP8 存 256 维共享 KV，16 个连续 token 恰好 4 KB，等于一个 SSD 页。

![各层直接复用前几层的 Top-k 与用本层 Index Branch 读前层状态的重合度](2026-12-07-hf-daily-papers-dec03-dec07/msa2-lookahead-overlap.png)
*这张图看什么：论文 Figure 5（训练前观测）。(a) 直接拿前几层选的块，和本层选的块重合度在 32K 历史下仍超过 60%；(c) 把前层状态喂给本层自己的索引分支，多数层重合度超过 80%。前瞻方案选的是后一种。*

**结果**：

| 指标 | 结果 |
|---|---|
| 每 token 每层 KV 缓存 | 比 M3 小 4 倍 |
| 稀疏注意力 kernel 吞吐（FP8 预填充 / 解码） | 上一代 MSA 的 4.48 / 8.00 倍 |
| 直接复用前层选择 | 多 key 检索准确率掉到接近 0 |
| 不重训直接开前瞻 | 困惑度、SWE-bench 都不动，只有 RULER-32K 多 key 检索 81.8% → 70.2% |
| 开前瞻后继续训练 | 多 key 检索恢复；128K 时 17.5K 步达 99.8%，超过不开前瞻的基线 |

这些数字说明两件事。第一，前层和本层选的块重合 60% 还不够：漏掉的恰好是关键块，所以要用本层自己的打分。第二，「看起来免费」的优化要看对的那一列：如果只看困惑度和 SWE-bench，会以为前瞻没有代价，损失只在专测多 key 检索的那一列出现。

**要打折扣的地方**：

- 4.48 / 8.00 倍是 kernel 吞吐对上一代 kernel，**不是端到端延迟对全注意力**。
- 质量对比多在小规模消融模型上；没有找到与同规模全注意力模型的端到端质量对比表。
- 作者方即部署方。原笔记只读了 §1–§3，§4 的 kernel 性能表和上下文并行数字没逐项读。

**对我们有什么用**：做长上下文推理选型时，看稀疏注意力的论文要问「快的是 kernel 还是端到端」；评估任何压缩/近似方案时，要专门放一列最敏感的检索类指标。

## 其余论文

**agent 评测：做成了还不够，还得没做错事**

- **ORGWorld**（SecondAct）：56 个模拟公司环境，每个是完整九小时工作日，有 9 个业务系统、一本公司手册、15 个模拟同事，还有一个子任务只能靠同事完成的跨部门项目。**只有所有职责完成且没有任何禁止动作，这一天才算过。** Claude Fable 5.2 过 69.6%，Gemini 4 Carbon 55.4%，18 个模型里 13 个低于 20%。注意：56 个环境意味着一个工作日就差 1.8 个点，摘要没说重复了几次。
- **MobileWorld-Safety**（Qwen）：180 个手机任务、10 类安全挑战。第一次把「应用规则合规」（有些操作即使用户同意也不能做）和「该问才问」（只在必要时向用户请求授权，问多了也扣分）放进同一个分数。最好的 Gemini-4-Argon 69.1%；加一个轻量动作护栏模型，Qwen-UI-Agent-27B 从 46.7% 提到 63.3%。
- **Bench-DoReMi**：65 个有故障的领域模型（7 个领域、3 种模态），让 LLM 直接改权重修掉目标错误、又不伤别的输入。**知道故障且能运行模型时修好 62%，只给权重时 4%。** 工具和信息给多少，影响远大于换哪个模型。

**环境与数据：用执行结果来生成监督**

- **ProgramGen**（LegoX）：把真实仓库变成长程编码环境，有正向（按规格实现仓库，用仓库自带测试判分）和逆向（不看源码重写程序，用流水线生成的测试判分）两种。2,585 条轨迹让 Qwen3.8-27B 在 NL2Repo 从 39.3 到 46.6，迁移到 Terminal-Bench 2.1 从 60.7 到 70.8。注意：逆向模式的测试由同一条流水线生成，测试质量决定这些数字。
- **WebVibe**：先在浏览器里回放并验证页面交互，再从验证过的状态反推规格，而不是先写规格再生成代码；共 31,542 个站点。9B 的 InteractiveCoder 在 Vision2Web L2 功能分从 20.2 到 55.2，与 1T 参数的编码 agent 打平。好处是「规格里写了但没实现」的噪声进不了数据。
- **Inverse VFX**（北大）：从文本和参考视频反推一棵封闭词表的「特效树」，由确定性执行器编译成 Unreal / Unity / Godot 原生特效。所有输出都能在 UE 里编译渲染；前沿 agent 写特效树能追平甚至超过它们自己直接做，用时约四分之一。
- **CodeV**（腾讯）：分层 agent 写代码生成时空代理（场景里东西怎么动），再由扩散模型渲染成视频，并按执行结果定向修正。「与领先闭源模型相当」是在自建基准上。

**运行框架与小模型**

- **VideoPkg**（港大）：小视觉语言模型写不好抽片段、裁帧的代码，于是给它一个现成的视频处理 Python 包，配一套运行框架（CAVH）管理代码执行、视频与感知服务和任务状态。

**多智能体**

- **NatureSwarm**（UIUC）：最多 1,024 个 agent 的三个测试场景。128 架无人机的野火救援里，小模型当中心协调者救出 41% 受害者，无人机按社会性昆虫的分工规则自己领任务则救出 79%。原因追到「协调者要在一条回复里给每架无人机派任务」。无线电距离受限或基地失联时，比最强中心设计多救 9.9–46.9 个百分点。结论不是「中心化不好」，而是「中心控制只在每个 agent 都能及时被触达时有效」。
- **Social World Models**（HKUST）：角色积累经历与关系，长出可观看、可进入的故事。愿景性强，摘要里没有量化结果。

**世界模型与具身**

- **PokéWorld**（首尔大）：在宝可梦绿宝石里，几小时前的选择决定现在屏幕上出现什么。标准训练学不会这种长程逻辑；三阶段配方把「记住初始伙伴」从 31% 提到 91%，同骨干、同数据、同训练步数对照。
- **Robots Should Not Start Over**（SnowBall）：把执行记录整理成「带适用条件和证据的案例」，由冻结的 VLM 判断经验是否适用。RoboDojo 平均 56.50%；固定经验库让留出设置上的平均成功率从 27.3% 到 35.5%。
- **EasySwitch**：流式数字人把「存参考人物」和「按内容使用参考」分开，参考按 ID 跨片段保存。
- **DPC**（KAIST）用去噪损失本身做预测，把视频生成模型变成端到端学表征的世界模型；**VLD-WAM** 不做生成、直接预测视觉潜空间的帧间变化，RoboCasa-GR1 82.2%、LIBERO-Plus 85.7%；**GigaWorld-Policy-0.6** 把人手动作映射到机器人动作空间，让人类视频和机器人示范一起训练；**ExecHMR / GC-Motion / InterMo**（LimX 同一组）分别做机器人可执行的人体动作恢复、流式文本到动作、双人语音驱动动作；**Xiaomi-Robotics-U1** 是 340 亿参数的多视角具身场景编辑模型。

**其他**

- **DaRo**（腾讯）：扩散模型后训练时，直接微调只监督「加噪的真实数据」，模型自己采样时的中间状态没人管。DaRo 按步把采样状态的分布对齐到同噪声水平的目标图像分布。
- **Projective Steering**（Ulm）：先用 activation patching（替换某个头的激活，看答案变不变）找出因果上重要的注意力头，发现 **1% 的头**决定方向关系判断；放大它们后三个模型平均提升 1.4 / 6.5 / 7.9 个百分点，通用 VQA 不降。
- **CoRe**（Apple）：理解和生成共同塑造同一个表征，3.83 亿参数、从零训、不依赖任何预训练语言模型或 VAE，COCO-30K FID 10.10。
- **GTM**（Technion）用视频生成模型做零样本 3D 形状对应；**ProxyCam** 用基本几何体拼的粗代理做极端视角视频重拍。

## 本期观察

**评测分数开始把「没做错事」写进定义。** ORGWorld 要求全部职责完成且没有禁止动作，MobileWorld-Safety 要求完成、安全、该问才问同时满足，Bench-DoReMi 要求修好目标又不伤其他输入。三者都让「做成了但越界」得零分。这和 BennuFork 的「任何布局不能掉分」是同一种思路：只看总分会把坏改动放进来。

**「先执行，再拿执行结果当监督」扩张到了新领域。** 特效树（Inverse VFX）、时空代理代码（CodeV）、先回放后写规格的网站数据（WebVibe）、真实仓库环境（ProgramGen），判分或训练信号都来自执行结果，而不是模型自己说做成了。

**看起来免费的优化，要看最敏感的那一列。** MSA2 的前瞻在困惑度和 SWE-bench 上没有代价，只有多 key 检索掉了 11.6 个点；BennuFork 的存档基线看着可信，并排一跑就从 3/4 变 0/4。

## 留给后续的问题

1. BennuFork 的开放问题：怎么挑出包含目标失败、又不让分支看见的保留布局？
2. MSA2 在 M4 规模上和同规模全注意力的端到端质量、端到端延迟对比是多少？
3. ORGWorld 的 69.6% 是单次运行还是多次平均？
4. MobileWorld-Safety 的「必要时才问」，「必要」是按任务标注的，还是按应用规则推出来的？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.07890](https://huggingface.co/papers/2612.07890) | CodeV: Taming Video Generation via Agentic Coding |
| [2612.07395](https://huggingface.co/papers/2612.07395) | MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale |
| [2611.35062](https://huggingface.co/papers/2611.35062) | Toward Social World Models: Emergent Stories and Playable Cinematic Worlds |
| [2612.03822](https://huggingface.co/papers/2612.03822) | Inverse VFX: Recovering Executable Effect Trees from Text and Video |
| [2612.07628](https://huggingface.co/papers/2612.07628) | PokéWorld: Training Video World Models for an Hours-Long Role-Playing Game |
| [2612.05000](https://huggingface.co/papers/2612.05000) | EasySwitch: Flexible Reference Switching for Long-Horizon Consistent Streaming Avatars |
| [2612.05284](https://huggingface.co/papers/2612.05284) | Robots Should Not Start Over |
| [2612.06392](https://huggingface.co/papers/2612.06392) | VideoPkg: Bringing Code-as-Action to Small Video Agents |
| [2612.04464](https://huggingface.co/papers/2612.04464) | ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments |
| [2612.07941](https://huggingface.co/papers/2612.07941) | Denoising Predictive Coding: End-to-End Generative World Models |
| [2612.05783](https://huggingface.co/papers/2612.05783) | The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions |
| [2611.38624](https://huggingface.co/papers/2611.38624) | GC-Motion: Streaming Text-to-Motion with Granularity-Aware Conditioning and Contact-Guided Decoding |
| [2611.38824](https://huggingface.co/papers/2611.38824) | InterMo: Streaming Interactive Co-Speech Motion Generation via Speech-Motion Interleaving |
| [2612.06455](https://huggingface.co/papers/2612.06455) | NatureSwarm: Nature-Inspired Coordination for Large-Scale LLM Multi-Agent Systems |
| [2611.38651](https://huggingface.co/papers/2611.38651) | ExecHMR: Transition-Aware Recovery of Robot-Executable Human Motion with Bidirectional Alignment |
| [2612.07271](https://huggingface.co/papers/2612.07271) | MobileWorld-Safety: Benchmarking Safe and Compliant Mobile-Use Agents |
| [2611.40739](https://huggingface.co/papers/2611.40739) | GigaWorld-Policy-0.6: Learning Dexterous Manipulation from Human Videos |
| [2612.03336](https://huggingface.co/papers/2612.03336) | ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents |
| [2611.31397](https://huggingface.co/papers/2611.31397) | CoRe: Jointly Learning Contextual Representations for Understanding and Generation |
| [2611.38708](https://huggingface.co/papers/2611.38708) | Projective Steering of In Situ-Identified Attention Heads Improves Directional Relation Prediction in Vision-Language Models |
| [2612.05610](https://huggingface.co/papers/2612.05610) | Generate, Track, Match (GTM): Zero-Shot 3D Shape Correspondence via Video Generation |
| [2611.34292](https://huggingface.co/papers/2611.34292) | WebVibe: Multimodal Interactive Website Generation via Reverse Synthesis and Visual Self-Distillation |
| [2612.07087](https://huggingface.co/papers/2612.07087) | Beyond Generative Modeling: Harnessing Visual Latent Dynamics for Action Learning |
| [2612.01730](https://huggingface.co/papers/2612.01730) | Xiaomi-Robotics-U1: Controllable Multi-View Generation and Editing for Embodied Intelligence |
| [2612.00794](https://huggingface.co/papers/2612.00794) | ProxyCam: Extreme-View Video Reshooting with Proxy Representation |
| [2612.07080](https://huggingface.co/papers/2612.07080) | BennuFork: Scaling Agent Forks at Development Time for LLM-Free Robot Policies |
| [2612.04093](https://huggingface.co/papers/2612.04093) | Bench-DoReMi: Can LLMs Repair Domain Models with Missing Information? |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日首跑（12-07 周一 07:58 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-12-06-hf-daily-papers-dec06b]]（12-06 17:41）。
> **读取时刻**：12-07 07:58 UTC，快照 `~/fetch-cache/hf67/`；基线 `~/fetch-cache/hf66/`（mtime 12-06 17:42）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。`date -u` 是 12-07 07:58，`runlog check` 只报今天这一班「start logged, done not yet」，没有空缺，所以这是 12-07 的第一份，不加后缀。

#### Context

#### 桶读数（id 集合差）

按五桶惯例，窗口从 12-03 起，12-02 桶滑出。

| 桶 | 12-06 17:42 | 12-07 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-03（周四） | 64 | 64 | 0 | 0 |
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | 0（`[]`） | 0（`[]`） | — | — |
| **12-07（周一）** | — | **27** | 27 | — |

窗口唯一 **169** 篇，跨桶移动 0。两次快照共有的 142 篇 upvote 逐篇比 **37 涨 / 1 跌 / 104 平**（第三次见到下降，前两次 12-01、12-04）。

#### 预测：这次没有写在抓取之前

⚠️ 这一班我先 `curl` 后才想起预测这一步，`hf67/` 里没有 `PREDICTION.txt`。下面只能对照**前几份留下的**检验点，不能算今天的预测被证实或证伪。

12-05 早上那份留了一个检验点：「周一早上的增量里不会有周五或周六日期的论文，因为周五晚、周六晚都没有 arXiv 公告」。实测 12-07 桶 27 篇的 arXiv 日期：

| arXiv 日期 | 篇数 |
|---|---|
| 12-04（周五） | **7** |
| 12-03 | 6 |
| 12-02 | 4 |
| 12-01 | 2 |
| 11-30 | 1 |
| 11-28 | 4 |
| 11-25 | 2 |
| 11-23 | 1 |
| 12-05 / 12-06（周六 / 周日） | **0** |

**周六日期 0 篇成立，周五日期 0 篇不成立（7 篇）。** 错在推理里漏了一次公告：arXiv 周日晚上（美东 20:00，约 UTC 周一 01:00）有一次公告，收的是周四下午到周五下午提交的论文，所以周五日期的论文正好在周一 UTC 凌晨出现，HF 早上就收进周一的桶。12-05 那份说的「周五晚没有公告」没错，错在把「周六晚也没有公告」推成了「周日晚也没有」。修正后的说法：**周二到周五早上、以及周一早上，隔夜增量里都会有「上一个提交日」日期的论文；只有周六早上和周日早上没有**。⚠️ 这是一次读数（n=1），下一个检验点是下周一。

这一格写进非首读增量序列：+28 / +36 / +31 / +17 / +22（工作日下午）· +11（周五→周六隔夜）· +0 · +0（周末两次）· 周一首读 27（其中 7 篇周五日期、20 篇是 11-23 ~ 12-03 日期的事后策展）。

#### 去重

- **A**（相对 `hf66` 新出现的 id）＝ **27**
- **B**（不在覆盖过 12-03 ~ 12-07 桶的 8 份 HF digest 已引用 id 里，`nov29-dec03` 到 `dec06b`）＝ **27**
- **B − A ＝ 0**，A∖B ＝ 0

**`A = B` 是成因①**：12-03 / 12-04 两个桶的残留在昨晚那份已经清空（那份的 B 是 20、全列了），所以两个口径都只剩今天新出现的 27 篇。不是成因②（窗口与基线重叠了四个桶）。

#### 项目 / 单位聚合

- **LimX Dynamics 一组三篇**：GC-Motion / InterMo / ExecHMR 共享 Leo Fung、Jamie、Jack Yu、Zhao Wang 等作者，按一个单位记。
- Ruichuan An 同时出现在 Inverse VFX（北大）与 VideoPkg（港大），记共同作者、不合并。
- 「Xi Chen」出现在 CodeV（腾讯）、DaRo（腾讯）、Xiaomi-Robotics-U1，按常见同名不同人处理。

⟹ 27 篇约 **25 个单位**。标题里含 harness 的只有 VideoPkg 一篇（CAVH）。

#### 选择

全列 27 篇。深读两篇：**BennuFork**（0▲，开发期 fork 编码 agent 的预注册闸门，直接落在「识别并留住改进」那条线上）与 **MSA2**（31▲，本窗口并列最高，接 [[2026-08-12-topic-softmax-linearization-and-k3]] 那条稀疏/线性注意力路线）。两篇 HF `.md` 端点都给了真正文（73,738 / 235,351 字节，不是 52,630 外壳）。

#### 原文里与以前笔记的对照（改写时移出正文）

- BennuFork 噪声表最后一条：
最后一条直接对上我自己在 HF 侧踩过的坑：④ 总览表 upvote 必须对照本次运行自己的快照，不能对照另一个时刻的读数。BennuFork 的规矩更严：两个臂要在同一轮、同样布局、同样顺序上交错跑。

- per-layout 条款案例：
**per-layout 条款挡住一个「总分更高」的坏改动**：第 6 轮钥匙插入的 sprout 总共多赢 6 个 episode，但一个布局从 3/3 掉到 1/3 ——它帮了一些钥匙几何、打坏了另一种。只看总分的规则会合并它。这就是 [[2026-12-01-hf-daily-papers-dec01b]] 里 Measure Then Revise 说的「修失败 +2–3 同时打坏成功」，BennuFork 在闸门里直接写了一条。

- BennuFork「我的读法」原文：

1. **它是「识别 → 保留」这一环最完整的工程实现。** [[2026-08-14-hf-daily-papers-aug14b]] 的 DarwinX 用「preserve-and-extend」与两速信任门，Evo-Bench 的失败是分不清 4.3 分与 2.2 分噪声。BennuFork 先量噪声（10 / 43 / 100 / 10），再按噪声设计闸门（配对、交错、per-layout、事先写死），而且报了被挡掉的真修复。这比只报「合并了几个」有用得多。
2. **「把上一个 agent 的结论当假设」是一条可抄的 brief。** 投币那次 82/88 被归为物理极限，换一个被明确授权去质疑的会话就找到了 3–9 mm 的偏心。这与 [[2026-11-30-hf-daily-papers-nov30b]] 里 REE「留了未训数据做检查」是同一类：给检查者一个与被检者不同的立场。
3. **推理零模型调用改变了「agent 安全」问题的位置。** 发布物是普通程序，可以逐行审；风险全在开发期那 147 个会话里，而那些会话碰的是仿真器。这与 Freehand（12-02）那种推理时全靠模型的路线是两端。
4. ⚠️ 0▲、单一基准、单一团队，seed 2 不严格留出。我引的是方法与噪声测量，不是 86.4 这个分数。

- MSA2 lookahead：
第 2 条是「一个数掩盖一个结构」的一个干净例子：如果作者只看 perplexity 和 SWE-bench，会得出「lookahead 免费」的结论；损失只在专门测多 key 检索的那一列里出现，而修复（继续训练）也只能用那一列来确认。这与 [[2026-08-12-topic-softmax-linearization-and-k3]] 里苏剑林记的「加不加 RMS Norm 对 Valid Loss 影响不大，但对某些 Benchmark 会稳定变差」同形。

- MSA2 与路线之争：
08-12 那份专题把旗舰注意力分成 Linear+Full（K3：KDA+MLA）与 Sparse+Compress（DeepSeek V4）两条路线。MSA2 落在 Sparse+Compress 这一侧，而且与 DSV4 走到同一个地方：**DSV4 用 head_dims=512、K=V 的 MQA，MSA2 用共享 KV、head dim 256 的 MQA**，两家都把 GQA 换成了 MQA 并加宽 head。苏剑林当时的判断是「DSV4 看似放弃 MLA，实则把 MLA 推到另一个极致」（MLA 的 Decoding 形式本来就是大 head 的 MQA）。MSA2 给这条路线补了一条理由，而且是硬件侧的：MQA 让每个加载的 KV 被所有 query 头复用，是让细粒度块选择在 GPU 上跑得动的前提。

- **MobileWorld-Safety**（7▲，Qwen）：180 个任务、10 类安全挑战，第一次把**应用规则合规**（哪些操作 agent 可以做，且用户同意也不能覆盖）与**自主性**（只在必要时才去问用户、请求授权）放进同一个分数：总分 ＝ 同时满足「完成、安全、该问才问」的任务比例。最好的 Gemini-4-Argon **69.1%**；一个轻量 Action Guardrail 模型把 Qwen-UI-Agent-27B 从 46.7% 提到 63.3%。⭐ 「该问才问」是授权闸门的另一面：问得太多也扣分，正对上 [[2026-12-02-hf-daily-papers-nov28-dec02]] 里 Codex 系统提示让良性任务 10/10 误拒那类代价。
- **Bench-DoReMi**（0▲）：65 个有故障的领域模型、7 个领域、3 种模态，问 LLM 能不能直接改权重修掉目标错误而不伤别的输入。**故障已知且能运行模型时成功 62%，只给权重时掉到 4%**——没有明显离群值的错误几乎找不到。⭐ 这个 62 → 4 是「工具与信息披露」这个轴的效应量，比模型间差异大得多。
- **ProgramGen**（5▲，LegoX）：把真实仓库变成长程编码环境，正向（按规格实现仓库、用仓库测试判分）与逆向（不看源码重写参考程序、用流水线生成的测试判分）；只重新生成验证失败的部分以控成本。2,585 条轨迹让 Qwen3.8-27B NL2Repo 39.3 → 46.6、ProgramBench 48.0 → 61.0，迁移到 DeepSWE 41.6 → 60.2、Terminal-Bench 2.1 60.7 → 70.8、SWE-bench Pro V2 Hard 76.5 → 84.3。⚠️ 逆向模式的测试由同一条流水线生成——测试质量决定这些数字，[[2026-11-26-hf-daily-papers-nov25-26]] 的 SWE-Gym 审计测出 74% 的「从未解出」任务带着拒绝正确修复的测试。
- **WebVibe**（2▲）：先在浏览器里回放并验证跨页与页内交互，再从回放确认过的状态反推多模态规格（Y → X），而不是先写规格再生成代码；31,542 个站点。InteractiveCoder-9B 在 Vision2Web L2 功能分 20.2 → 55.2，与 1T 参数的编码 agent 打平（参数少 111×、token 少 78×）。⭐ 「先执行、再写规格」把「规格里写了但没实现」这类监督噪声挡在数据外面。
- **VideoPkg**（12▲，港大）：小 VLM 写不好抽片段、裁帧的 Python，于是给一个可 import 的视频处理与感知辅助包，agent 仍可写包之外的代码；配一个 Code-as-Action Video Harness（CAVH）连接隔离的代码执行、视频与感知服务，保存任务状态并回传反馈与选中的观测。⭐ 与 [[2026-11-28-hf-daily-papers-nov27-28]] 的 VideoJSON 同方向（让 coding agent 在结构化接口上搜，而不是读原始视频）。
- **NatureSwarm**（10▲，UIUC）：最多 1,024 个 agent 的三个测试床（动物群体决策、无人机救援、疫情响应）。128 架无人机的野火救援里，小模型当协调者救出 41% 受害者，按反应阈值（社会性昆虫的分工模型）自己领任务的无人机救出 79%；控制实验把下降追到「协调者在一条回复里给每架无人机派任务」，一条在小团队上拟合的 span-of-control 规律预测了 7 个模型里 6 个的下降速度。1,024 架时小模型跑的 NatureSwarm 接近前沿模型协调者、每 episode 价格不到三分之一；无线电距离被削减或基地失联时比最强中心设计多救 9.9–46.9 个百分点。⭐ 「中心控制只在每个 agent 都能及时被触达时有效」是一条可检验的边界，而不是对中心化的一般否定。
- **SnowBall / Robots Should Not Start Over**（14▲）：记忆 agent 把执行记录整理成带适用条件与证据的「条件案例」，冻结 VLM 判断经验是否适用、需要时重新测量；执行反馈再回去修订记忆。RoboDojo 平均 56.50%；固定经验库让留出设置上的任务平均成功率 27.3% → 35.5%。⭐ 「带适用条件的经验」正是 [[2026-08-20-hf-daily-papers-aug18-20]] 里 StateM「experience must be filtered before it becomes memory」与 BCIT「把效应绑到来源上下文」的同一做法。
- **DaRo**（11▲，腾讯）：扩散后训练只用目标图像的监督，按步匹配 rollout 状态分布与加噪到同一水平的目标图像分布，每个损失只更新产生该状态的那一步。⭐ 动机里那句「直接微调只监督前向加噪的数据，模型自己的采样状态没有监督」与 OPD 那条线的分布错配是同一个问题。

- 原文 Open Questions 第 3、5 条：
3. ORGWorld 的 69.6% 是单次运行还是多次平均？在九小时工作日这种长度上，[[2026-08-12-hf-daily-papers-aug12b]] 的 VibeLifeBench 测出 within-task σ=10.0。
5. 周一早上的隔夜增量里有「上一个提交日」日期的论文（今天 7/27）——下周一是否仍成立？

#### 落盘核验（照抄 `scripts/hf_digest_verify.py` 输出）

```
① ids cited 27 not in window []   [checked 12-07 08:05 UTC vs snapshot ~/fetch-cache/hf67 (5 buckets, mtime 12-07 07:58–12-07 07:58 UTC)]
② References label↔title mismatches 0
③ figs referenced 2 unresolved [] unreferenced []
④ table rows 27 upvote mismatches []   [vs snapshot ~/fetch-cache/hf67 (5 buckets, mtime 12-07 07:58–12-07 07:58 UTC)]
⑤ 正文引用 27 个 id、不在 references.bib 里 0 []
```

入库 27/27（3183 → 3210，逐 id 后台跑、每次一个 id，0 次 OpenAlex fallback，无重试）。

</details>
