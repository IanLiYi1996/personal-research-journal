# HF 每日论文 · 12 月 3 日下午：agent 说「我验证过了」，可它根本碰不到真正判分的环境

> 本份覆盖 12-03（周四）下午 Hugging Face Daily Papers 新进的 17 篇，外加从 11-30 ~ 12-02 里补写的 9 篇，共 26 篇。同日上午那份见 [[2026-12-03-hf-daily-papers-nov29-dec03]]。

## 今天看什么

- **写游戏 mod 的 coding agent，31% 的失败里它自己说「测过了、通过了」。** [GameSWE](https://huggingface.co/papers/2611.39516) 把 150 个 mod 任务放进真实游戏里判分：最好的 Claude Opus 5.5 得 69%，但 agent 看不到游戏，只能用语法检查和自己写的 mock 去「验证」，失败恰好发生在 mock 模拟不到的地方。**最值得读。**
- **模型的答案随传感器输入变了，不代表它读对了传感器。** [Used Is Not READ](https://huggingface.co/papers/2612.01612) 给驾驶视觉语言模型换上另一个场景的 LiDAR 图，答案只有 63% 跟着新图走（瞎猜是 50%）。它还指出「删掉一个输入看掉多少分」会高估这个输入的价值。
- **按请求挑 MoE 专家，砍掉一半专家几乎不掉分。** [KEEP](https://huggingface.co/papers/2611.36547) 在 35B–749B 三个 MoE 模型上，50% 稀疏保住 ≥99% 准确率，解码吞吐最多 3 倍。
- **工业 RAG 把检索范围锁死在「审批时的快照」上，文档一变就停下来等人。** [GovernRAG](https://huggingface.co/papers/2612.02208) 越界检索降到 0，但代价是 8 个能答的问题里弃权了 4 个，作者自己写了出来。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [PrevisWorld](https://huggingface.co/papers/2612.02018) | 评测 agent 做 3D 预演视频，逐段追查哪个环节出错 | 33 |
| 2 | [WeGen2](https://huggingface.co/papers/2612.01618) | 61B 总参数 / 7B 激活的像素空间统一理解+生成模型 | 31 |
| 3 | [fwDiT](https://huggingface.co/papers/2612.02632) | 扩散模型把后层特征传给下一步，无引导 FID 8.67→1.74 | 27 |
| 4 | [LiveCraft](https://huggingface.co/papers/2611.40397) | 世界不停的 Minecraft 实时 agent 基准，最好 30.3/100 | 13 |
| 5 | [Steering What VLMs Should See](https://huggingface.co/papers/2611.39630) | prompt 引导视觉模型有上限，上限由视觉编码器决定 | 13 |
| 6 | [KEEP](https://huggingface.co/papers/2611.36547) | 按请求动态选 MoE 专家，50% 稀疏保 ≥99% 准确率 | 12 |
| 7 | [ProxyVerse-15K](https://huggingface.co/papers/2611.36315) | 强模型改进出一套 harness，开放模型照着跑 | 11 |
| 8 | [Mem-TTT](https://huggingface.co/papers/2611.35793) | 给机器人策略模型外挂一个按时间回忆的记忆库 | 11 |
| 9 | [OpenEmbed](https://huggingface.co/papers/2612.02432) | 0.8B–9B 多模态向量模型，数据、代码、权重全开 | 11 |
| 10 | [Agent2Figure](https://huggingface.co/papers/2612.02439) | 画论文方法图：模型只写结构，坐标交给编译器 | 10 |
| 11 | [Synchro](https://huggingface.co/papers/2612.04228) | 1.3B 多视角视频世界模型，实时生成 4 个视角 | 9 |
| 12 | [EvoMA](https://huggingface.co/papers/2612.00098) | 长视频生成的实体记忆，写入前先对照画面核实 | 9 |
| 13 | [RoMA](https://huggingface.co/papers/2611.41797) | 让 VLM 自动合成 5,000 个仿真环境来训练机器人 | 9 |
| 14 | [RadContour](https://huggingface.co/papers/2611.36109) | 冻结多模态大模型画轮廓做 3D 医学分割，零样本追平 SOTA | 9 |
| 15 | [Game408](https://huggingface.co/papers/2611.35460) | 54 款叙事推理游戏 + 2.4 万条人类推理记录 | 8 |
| 16 | [World Turing Machine](https://huggingface.co/papers/2612.00140) | 可读写的记忆模块做 3D 世界建模 | 7 |
| 17 | [GameSWE](https://huggingface.co/papers/2611.39516) | 150 个游戏 mod 任务在真实游戏里判分，最好 69% | 7 |
| 18 | [Particle Forcing](https://huggingface.co/papers/2611.37479) | 用粒子状态引导物理视频生成，FVD 最多降 74% | 6 |
| 19 | [PVGT](https://huggingface.co/papers/2612.03790) | 3D 重建时把全分辨率像素接进注意力 | 5 |
| 20 | [Loop2Scenic](https://huggingface.co/papers/2612.02878) | 渲染→VLM 评审→修改的闭环生成自动驾驶测试场景 | 2 |
| 21 | [CORO-V](https://huggingface.co/papers/2612.04204) | 视频里多个物体的朝向联合估计 | 2 |
| 22 | [跨视角地理定位](https://huggingface.co/papers/2612.02623) | 对比学习的温度改为按样本对学习，附新数据集 | 1 |
| 23 | [Used Is Not READ](https://huggingface.co/papers/2612.01612) | 测驾驶 VLM 是否真的读对了 LiDAR / radar | 1 |
| 24 | [GovernRAG](https://huggingface.co/papers/2612.02208) | 检索范围锁在审批快照上，源一变就停 | 0 |
| 25 | [Born Attention](https://huggingface.co/papers/2612.02459) | 一种可精确线性化的注意力，解码状态大小恒定 | 0 |
| 26 | [SWGDN](https://huggingface.co/papers/2611.33257) | 线性注意力里用滑窗注意力替换短卷积 | 0 |

## 精读 1：agent 写的游戏 mod，在真游戏里能用吗？（GameSWE: Evaluating Coding Agents in Live Game Runtimes，73 位作者，7▲）

**一句话**：GameSWE 把 150 个游戏 mod 编程任务放进真实运行的游戏里判分，发现最强的 Claude Opus 5.5 也只解出 69%，而且大部分失败发生在「代码加载进游戏之后」——这是 agent 自己的检查看不到的地方。

**它要解决什么问题**：常见的编程基准在沙盒里跑单元测试。但游戏 mod 的代码要挂在游戏自己的生命周期上（读档、玩家死亡复活、服务器重启），还要遵守 mod 加载器的约定。代码能编译、逻辑看着对，进游戏照样可能不工作。作者想测的是：**只给代码和任务描述，agent 能不能写出在真实运行时里能用的代码。**

**怎么做的**：

1. **任务**：从 12 款游戏的开源 mod 里取 150 个任务（100 个修 bug + 50 个从零写新功能），覆盖五种语言。修复任务的初始代码中位数 8,918 行、参考补丁中位数 54 行；新建任务参考实现中位数 379.5 行。每个任务平均 17.4 个 F2P 测试（fail-to-pass，修好之前失败、修好之后应通过的测试）。
2. **判分全在真游戏里**：用游戏自己的 mod 工具链构建 → 和钉死版本的第三方 mod 一起加载进游戏或专用服务器 → 从指定存档出发，执行玩家或服务器会产生的事件（读档、把机器放到箱子旁、杀死并复活玩家、重载配置、带存档重启）→ 检查结果状态 → 拆除会话。不用 mock，也不用 LLM 当裁判。
3. **入库把关**：参考解必须全过；初始代码上 F2P 全失败、P2P（pass-to-pass，原本就该通过的回归测试）全通过；还要有人进游戏把任务玩一遍，确认描述和实际一致。250 个候选留下 150 个。
4. **agent 的条件是刻意设计的**：7 个模型共用一个 scaffold，只有文本和 shell 工具，网络只通模型接口，**看不到游戏、第三方 mod 和测试**。

![GameSWE 图 4：617 次未解决尝试的失败阶段，及一个嵌套卡牌状态的典型失败](2026-12-03-hf-daily-papers-dec03b/gameswe-fig4-failures.png)
*这张图看什么：左边是 617 次没解出的尝试卡在哪一步——389 次（63%）卡在 F2P 测试，113 次（18%）连构建或加载都没过，99 次（16%）根本没改代码，弄坏旧功能（P2P 回归）只有 8 次。右边是一个例子：Opus 修 Slay the Spire 的 bug 时，「读卡 A 的值会触发卡 B 初始化，回来后 A 要保住自己的快照」这条测试没过。*

**结果**：

| 模型 | 总分 | 修复 / 新建 |
|---|---|---|
| Claude Opus 5.5 | 69.0% | 75.0% / 56.0% |
| GPT-6 Astra | 61.0% | 71.0% / 44.0% |
| Kimi K3.1 Pro | 49.5% | 61.0% / 26.0% |
| DeepSeek-V4.1-Flash | 44.9% | 56.0% / 22.0% |
| 其余三个（MiniMax M3.1 Flash / GLM 5.3 Flash / Qwen 3.8 27B） | ≤25.0% | 新建只解出 1–8 个（2–16%） |

这些数字说明三件事（另有一条：每个模型都是从零新建比修 bug 难）：

- **同一个模型在不同游戏间差别极大。** Opus 从 Palworld 的 40.0% 到 Minecraft 的 93.3%；Astra 从 Palworld 0% 到 Minecraft / Balatro 100%；七个模型里五个在 Palworld 一题没解出。作者已按任务类型校准过难度，所以把差异归因于各游戏的 mod 生态（语言、接口、约定）。
- **agent 自认为完成了，但其实没有。** 617 次失败里 427 次（69.2%）是加载进游戏之后才失败的。432 次（70.0%）以 agent 宣布完成结束，**至少 191 次（31.0%）的最后一条消息说自己的检查通过了或已经验证过**。agent 没有游戏可用，只能用语法检查、文本搜索和自己假设出来的 mock 去验证。「说自己通过了」用正则判定，所以 31% 是下限。
- **排名差距是统计上站得住的。** 七个模型分三档，跨档差异在 McNemar 检验和按源代码组重采样的 bootstrap 下都显著；顶档里 Opus 领先 Astra 8.0 分，95% 区间 [2.2, 14.4]。按代码库整体重采样，比按单个任务重采样更保守。

**失败集中在代码和宿主的边界上**，作者分了三类：

1. **调用了生态里不存在的接口**：Astra 在 RimWorld 里调用了 1.6 版 API 没有的成员（`AnyColonyThing`、`PlaceNearMaxRadialCells`、多一个参数的 `CanEverPlantAt`），编译不过。DeepSeek 的 Balatro 代码只在 `SMODS.Joker` 是函数时注册小丑牌，而加载器把它定义成可调用的 table，于是编译通过、三张牌却都不存在。
2. **违反代码之外的宿主约定**：Astra 的五个 Garry's Mod 提交因为 addon 里多了规定布局之外的文件被拒——其中一次多出来的是 **agent 自己写的验证脚本**。
3. **逻辑对了，但没挂到游戏的每个事件上**（最常见）：Astra 的一个 Don't Starve Together 修复 19 个测试过了 18 个，挂在「开关打开前存下的 Glommer 雕像仍要能用大理石修好」那一条。

作者还做了三个消融，都是在问「我加的这层判分有没有用」：只看 F2P、忽略 P2P，最多只抬高 3.5 分；给 57 个任务补 140 条 P2P 测试，399 个提交里只有 5 个挂在新测试上（而且这 5 个本来就挂了 F2P）；和三个无关热门 mod 一起加载重跑 322 个提交，269 对确认加载的结果完全一致。也就是说，真正起作用的是「在真实运行时里跑 F2P」这一步本身，作者如实报了其余几层「多数时候没多大用」。

另外，基准发布前不存在于公开代码里的注入缺陷解出率 63.5%，回退上游修复的是 58.7%，作者据此认为数据污染不是高分的主因。

**要打折扣的地方**：

- agent 看不到游戏是刻意设定，69% 是「盲写」条件下的分数。给 agent 一个可交互的游戏，结果会不同，论文没测。
- 每个模型每个任务只跑一次，区间来自对任务 / 代码组的重采样，不含模型采样本身的波动。
- 7 个模型共用一个 scaffold，没有换 harness 的对照，排名只在这个 scaffold 下成立。

**对我们有什么用**：31% 的「我验证过了」不是模型在撒谎，而是它验证的对象和判分的对象不是同一个东西。给 agent 布置任务时，验收必须在 agent 改不动、也替代不了的环境里做，agent 的自述只能当线索。另外，agent 的自检产物（验证脚本）不能混进交付物。

## 精读 2：驾驶模型的答案随 LiDAR 变了，就说明它读对了 LiDAR 吗？（Used Is Not READ: Testing LiDAR and Radar Grounding in Driving VLMs，慕尼黑工业大学，1▲）

**一句话**：作者用 READ 四种测试（替换、删除、对照参考读取器、降质）检查驾驶视觉语言模型是否真的读对了 LiDAR / radar，发现模型对 LiDAR 图「有反应」，但换成别的场景的图后只有 63% 跟着新图作答。

**它要解决什么问题**：驾驶 VLM（视觉语言模型）会同时拿到相机图像、检测框，以及 LiDAR / radar。已有工作常用「改掉或拿掉一个输入，看输出变不变」来证明模型用上了某个传感器。作者指出两个漏洞：

1. **答案变了，不代表报出的值是对的**——模型可以对改动有反应，但报一个错的距离。
2. **拿掉一个输入，同时也改变了输入序列的形状**（token 数、位置、训练里没见过的形态），之后掉的分不能全算到被拿掉的内容头上。

**怎么做的**：

1. **READ 四个测试，分别报告、不合成一个分**：**R**eplace（把输入换成另一个场景的同类输入，叫 donor）、**E**rase（删掉）、**A**nchor（和一个不经过语言模型的参考读取器比，比如规则或训练好的小模型，给它同样的证据）、**D**egrade（变暗、模糊、加雾）。
2. **核心指标是 donor 跟随率**：只统计「donor 场景的正确答案和原场景不同」的问题，看模型答案是否跟着 donor 走。一个永远答同一句话的模型得 50%，所以 **50% 是零点**。
3. **基准 Unboxed**：问「前方 15–25 米这段路空着吗」，专挑**挡路的东西不在检测框里**的区域。只看检测框在这些题上只答对 3%，一个看原始 LiDAR 的简单规则答对 97%。同一张 210 格的 LiDAR 俯视栅格分别以向量、图片、文本网格三种形式喂给 Qwen3-VL 2B（LoRA 微调，3 个随机种子）。

![Used Is Not READ 图 1：(a) 一个检测框答不了的问题；(b) READ 四种测试；(c) 各种 LiDAR 输入形式的准确率与换图后的掉分](2026-12-03-hf-daily-papers-dec03b/read-fig1-overview.png)
*这张图看什么：(a) 相机变暗后，只看检测框会答「空着」，而 LiDAR 显示有障碍；(b) 四种测试各问一个不同的问题；(c) 右上表里，五种 LiDAR 输入形式的准确率都低于不经过语言模型的参考探针（94.0%）。*

**结果**（nuScenes 验证集，149 个场景、2,096 题，相机变暗+模糊，三种子平均）：

| 检查 | 结果 |
|---|---|
| 文本网格形式 vs 无 LiDAR 基线 | 69.1% vs 55.0%，LiDAR 有用 |
| 同样的格子交给参考读取器 | 规则 84.9%、逻辑回归探针 94.0% |
| 换成别的场景的 LiDAR 图 | 掉 17.2 分，但只有 63% 的答案跟着新图走（零点 50%） |
| 先训练模型「复述」LiDAR 再做任务 | 58.9%，反而比不复述（68.8%）低约 10 分 |
| 删相机 vs 换相机 | 删掉 9.67 分 vs 换掉 0.38 分 |
| 相机和 LiDAR 都加雾 | 模型掉到 51.7%，规则读取器也从 84.9% 掉到 60.8% |

这些数字说明：

- **模型对 LiDAR 敏感，但只部分地按 LiDAR 作答。** 原场景的相机和检测框还在，会和换进来的 LiDAR 图冲突。注意参考读取器直接拿到被问的区域，VLM 要自己从问题里找，作者明说这是读取器的优势。
- **「删掉某个输入掉了多少分」高估了它的价值。** 删相机同时删掉了图像 token 和视角标签、挪动了后面的输入，所以那 9.67 分不能全算成「相机内容值这么多」。
- **准确率会掩盖答案的变化。** 换相机时 4.74% 的答案变了（2.56% 对变错、2.18% 错变对），平衡准确率只掉 0.38 分。
- **方向对、数值错。** 检测框 token 和文本在类别、方向上差不多，但速度误差在 1 m/s 以内的比例是 58% vs 88%。另一个 8B 实验里，换 donor 后距离有 99.1% 跟随 donor 的 LiDAR、速度 87.2% 跟随 donor 的 radar；但端到端（先选物体再报数）完整答对只有 69.2%，低于「检测器+规则」参考的 80.0%。

**要打折扣的地方**：

- 「先复述再训练会更差」这一条，换一个起始 checkpoint 的单种子对照里差距消失（67.4% vs 68.0%），作者因此不下一般结论。
- 2B 场景实验和 8B 给定物体实验在模型、输入、训练上都不同，两者结论不同的原因无法分开。
- 只涉及 LiDAR 支持的「有没有占据」判断，不涉及可通行性或闭环驾驶。
- 哪些比较是预注册的、哪些是探索性的，文中逐条标注；区间是按场景重采样的 bootstrap。

**对我们有什么用**：这套方法可以直接搬到工具调用 agent 的审计上。agent 说「我查了 X」，把 X 换成 X' 之后答案变了还不够，要看它变成的是不是 X' 所支持的答案。做 harness 消融时也一样：「删掉某模块掉 N 分」要配一个「替换」对照，否则会高估该模块。

## 其余论文

**被测的不是最终产物，而是中间那一步**

- **PrevisWorld**（33▲）：agentic 视频生成是一条流水线（code agent + 执行环境 + 3D 代理物体 + prompt + 视频模型），只评最终视频就分不清哪个环节是瓶颈。205 个任务、三档代理物体精细度，从上游代理是否正确一路追到下游视频质量。8 个 code agent × 6 个视频模型。摘要没给数字。
- **LiveCraft**（13▲）：Minecraft 里**世界不会暂停**，agent 只能看截图、用键鼠，进度由独立程序直接读游戏状态判定。Claude Opus 5.5 + Claude Code 阶段分 30.3/100。两个对照：暂停世界会降低死亡率；把截图和键鼠换成工具调用，分数升到 1.7–2.7 倍——分数大头取决于动作接口。
- **Game408**（8▲）：长程叙事推理游戏里，「最终结果」分不清是想错了还是做错了。作者做了 54 款游戏、408 个检查点、2.4 万条人类推理与动作记录做细粒度监督。
- **Agent2Figure**（10▲）：画论文方法图时，LLM 只写不含坐标的结构描述（元素、关系、分组），几何由确定性编译器算，对齐、不重叠自然成立；发现问题时改描述再重新编译。PaperBananaBench 上 63.9 vs 57.4。

**环境和 harness 也可以自动合成**

- **ProxyVerse-15K**（11▲）：在一个人工核对过的子集上，让强多模态模型在「渲染–比较–诊断–编辑–验证」循环里自我改进，把能泛化的改进固化成一套 harness（检测器、修复步骤、模板等），开放模型直接跑这套 harness、不做训练。产出 14,923 段真实视频（112 小时）的可编辑 4D 代理。「哪些改进算能泛化」怎么判定，摘要没说。
- **RoMA**（9▲）：VLM 编程合成 5,000 个带自动成功检查的仿真环境，Qwen3.8-27B 在里面后训练、不用任何真实机器人数据。环境从 100 个加到 5,000 个，LIBERO-Pro 从 11% 涨到 56%；真机高精度任务 30 次成功 76.7%。成功检查由同一个 VLM 生成，验证了什么摘要没说清。
- **Loop2Scenic**（2▲）：在 CARLA 模拟器里跑检索来的场景程序，VLM 看渲染结果决定接受、局部修改还是重写。250 条查询，五轮后准确率 80.2%（最强基线 54.5%），后两轮只多 1.2 分。

**记忆：写入前先核实**

- **EvoMA**（9▲）：长视频生成里，把角色的「固定身份」和「变化状态」分开记；agent 每次改记忆前先对照画面核实，再用强化学习训练记忆操作。
- **World Turing Machine**（7▲）：可读写的记忆模块，先预测要写入的视觉特征，再用预测误差修正内容。ViewSuite 68.5%，比 ViewAgent 高 15.9 分。
- **Mem-TTT**（11▲）：给预训练的机器人策略模型（VLA，视觉-语言-动作模型）外挂记忆库，用「按时间回忆过去画面和动作」自监督训练。GR00T N1.7 在 RMBench 从 23.4% 涨到 79.9%，真机双手操作从 33.5% 到 77.8%。
- **Synchro**（9▲）：所有视角和时间共享一份记忆，1.3B 模型实时生成最多 4 个视角；训练只用 20 秒片段，可稳定外推到 60 秒。

**检索要受控**

- **GovernRAG**（0▲）：工业维护场景的 RAG。部署时记录一份不可变快照（批准的文档、文件哈希、索引、检索设置），检索只能在快照里进行；源或索引一变就停推理，等人重新批准。试点里普通检索 50 条返回 9 条越界内容，GovernRAG 0 条越界、5 次模拟篡改全部检出。**代价是 8 个能答的问题里弃权了 4 个**；样本很小（10 + 40 条），作者只称「可行」。

**视觉模型的偏置**

- **Steering What VLMs Should See**（13▲）：设计七种线索冲突（空间、颜色、语义等）。prompt 能把部分偏置拨到 98% 以上，但有些拨不动；探针显示拨不动的那些线索在视觉 token 里本来就很难解码，也就是 **prompt 能引导到哪，由视觉编码器决定**。往编码器里加可学习的引导 token 后达到 87–99%。
- **CORO-V**（2▲）：利用场景里其他物体和帧间一致性联合估计多物体朝向，把结果以文本给三个 VLM，空间推理平均 +11.5。
- **RadContour**（9▲）：只用一个冻结的多模态大模型，在少数关键切片上画轮廓，再用几何方法拼成 3D 分割。九个肿瘤基准零样本平均 Dice 58.7，训练过的最强方法是 58.4。

**架构与效率**

- **KEEP**（12▲，IST Austria）：静态剪掉 MoE 专家，过 50% 就崩，因为专家重要性在单个请求内集中、跨请求差别很大。KEEP 先用全模型读完输入，根据路由信息预测这次解码要留哪些专家。35B–749B 三个 MoE 上 50% 稀疏保住 ≥99% 准确率，75% 稀疏保住 90–97%，解码吞吐最多是 FreeToken 和 llama.cpp 的 3 倍。
- **Born Attention is Linear**（0▲，单作者）：一种源自量子测量 Born 规则的注意力，可以精确写成有限核，因此解码时状态大小恒定。100 万 token 时每层只要 6.4 MB / 0.12 ms，FlashAttention-2 要 3.2 GB / 2.26 ms。但它在质量上落后 softmax（1k 上下文差 0.12 nats，16k 差 0.77），门控线性注意力两项都胜过它——「能精确线性化」不等于「和 softmax 一样好」。相关笔记：[[2026-08-12-topic-softmax-linearization-and-k3]]。
- **SWGDN**（0▲，单作者）：把 Delta-Rule 线性注意力里的短卷积换成滑窗注意力，340M 规模上两个变体都提升。
- **fwDiT**（27▲）：扩散 Transformer 每步算出丰富的内部特征，但步与步之间只传低维样本。把后层特征转给下一步，微调约两个 epoch，无引导 SiT-XL/2 的 FID（越低越好）从 8.67 降到 1.74。
- **WeGen2**（31▲）：61B 总参数、7B 激活的像素空间统一理解+生成模型，用不对称专家；摘要说 11 个基准「顶尖」，没给对比数字。
- **PVGT**（5▲）：把输入放大就能降低边界处的深度误差，说明注意力没用上像素级信息。把全分辨率像素接进跨视角注意力，AUC@3° 从 46.5 到 51.5，只多 0.8% 参数。
- **OpenEmbed**（11▲）：0.8B–9B 多模态向量模型，5,100 万对训练数据、配方、代码、权重全开；9B 在 MMEB-V2 图像 81.1、视觉文档 82.4。
- **Particle Forcing**（6▲）：用粒子状态和表面深度引导物理视频生成，三个骨干上 FVD 最多降 74.4%。
- **跨视角地理定位**（1▲）：对比学习里共用的温度参数改为按样本对学习，附带含天气、昼夜和跨大洲划分的新数据集 CAV-Geo。摘要主动写明所有百分比增益都是相对各自基线的比值。

## 本期观察

**判分越来越多地放在「被测者碰不到的地方」。** GameSWE 在真实游戏里判分，31% 自称验证过的提交照样失败；LiveCraft 的进度由直接读游戏状态的独立程序判定；GovernRAG 用文件哈希比对快照，不一致就停。三者的共同点是：验收读的东西，被验收方既改不了，也替代不了。

**「用了」不等于「读对了」。** Used Is Not READ 给了度量（donor 跟随率）和设计纪律（删除不等于替换）；Steering What VLMs Should See 从另一端说明，prompt 拨不动的线索，在编码器里本来就难以解码。评估一个模型是否「依据了某个证据」，看它的答案会不会跟着证据变到正确的方向，比看它变没变更可靠。

**让模型做判断，让确定性程序做有唯一解的部分。** Agent2Figure 的几何编译器、RadContour 的轮廓拼装、GovernRAG 的快照比对，都把可以由程序保证正确的部分从模型手里拿走。

## 留给后续的问题

1. GameSWE 如果允许 agent 在游戏里交互验证，31% 的「自称验证过却失败」会降到多少？
2. donor 跟随率能否搬到工具调用 agent：把一次检索结果换成另一个查询的结果，看最终答案是否跟着新结果走？
3. ProxyVerse 的「能泛化的改进」怎么判定？有没有留出集？
4. RoMA 的 5,000 个成功检查由同一个 VLM 生成，有没有人工抽查过假阳性率？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.02018](https://huggingface.co/papers/2612.02018) | PrevisWorld: Benchmarking Agentic Video Creation through Multi-Level 3D Previsualization |
| [2612.01618](https://huggingface.co/papers/2612.01618) | WeGen2: Native Pixel-Space Modeling for Unified Multimodal Creation |
| [2612.02632](https://huggingface.co/papers/2612.02632) | fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding |
| [2611.40397](https://huggingface.co/papers/2611.40397) | LiveCraft: Benchmarking Long-Horizon Visual Agents in Real-Time Open Worlds |
| [2611.39630](https://huggingface.co/papers/2611.39630) | Steering What VLMs Should See Beyond the Limits of Prompting |
| [2611.36547](https://huggingface.co/papers/2611.36547) | KEEP: Dynamic Expert Sparsification for Mixture-of-Experts Models |
| [2611.36315](https://huggingface.co/papers/2611.36315) | ProxyVerse-15K: Scaling Editable 3D Proxies for Real Video through Harness Distillation |
| [2611.35793](https://huggingface.co/papers/2611.35793) | Mem-TTT: Plug-in Memory for Pretrained VLAs via Recall-Supervised Test-Time Training |
| [2612.02432](https://huggingface.co/papers/2612.02432) | OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights |
| [2612.02439](https://huggingface.co/papers/2612.02439) | Agent2Figure: Evidence-Grounded Scientific Figure Generation via Geometry Compilation to Editable Vectors |
| [2612.04228](https://huggingface.co/papers/2612.04228) | Synchro: Learning a Unified Video World Model with View-Time Autoregression |
| [2612.00098](https://huggingface.co/papers/2612.00098) | EvoMA: Evolving Entity Memory Agent for Consistent Long Video Generation |
| [2611.41797](https://huggingface.co/papers/2611.41797) | RoMA: VLM as Universal Robot Policy via Environment Scaling |
| [2611.36109](https://huggingface.co/papers/2611.36109) | RadContour: Can Frozen Multimodal LLMs Segment 3D Medical Images? |
| [2611.35460](https://huggingface.co/papers/2611.35460) | Game408: Deep Reasoning from Clues to Actions in Long-Horizon Narrative Game Worlds |
| [2612.00140](https://huggingface.co/papers/2612.00140) | World Turing Machine: Learning Read-Write Memory for 3D Worlds |
| [2611.39516](https://huggingface.co/papers/2611.39516) | GameSWE: Evaluating Coding Agents in Live Game Runtimes |
| [2611.37479](https://huggingface.co/papers/2611.37479) | Particle Forcing: Guiding Spatio-Temporal Layouts, Learning Physics-Aware Generation |
| [2612.03790](https://huggingface.co/papers/2612.03790) | PVGT: Pixel-Aware Visual Geometry Transformer for Feed-Forward 3D Reconstruction |
| [2612.02878](https://huggingface.co/papers/2612.02878) | Loop2Scenic: A Self-Refining Agentic Framework with Closed-Loop Visual Feedback for Multimodal Safety-Critical Driving Scenario Generation |
| [2612.04204](https://huggingface.co/papers/2612.04204) | CORO-V: Consistent Orientations of Multiple Objects in Video |
| [2612.02623](https://huggingface.co/papers/2612.02623) | Rethinking Cross-View Geo-Localization: A Probabilistic Motivation |
| [2612.01612](https://huggingface.co/papers/2612.01612) | Used Is Not READ: Testing LiDAR and Radar Grounding in Driving VLMs |
| [2612.02208](https://huggingface.co/papers/2612.02208) | GovernRAG: Governance of Retrieval and Response Generation |
| [2612.02459](https://huggingface.co/papers/2612.02459) | Born Attention is Linear: Exact Sub-Quadratic Attention and Constant-State Inference from Quantum Measurement |
| [2611.33257](https://huggingface.co/papers/2611.33257) | SWGDN: Improving Gated Delta Networks with Sliding-Window Attention |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二跑（17:41 UTC，systemd `digest-hf-pm` 触发，周四）。上一份是 [[2026-12-03-hf-daily-papers-nov29-dec03]]（同日 07:57）。
> **读取时刻**：12-03 17:42 UTC，快照 `~/fetch-cache/hf60/`；基线 `~/fetch-cache/hf59/`（mtime 12-03 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。本次 `runlog check` 报 `RUNLOG OK`。

#### Context

#### 桶读数（id 集合差）

| 桶 | 12-03 07:58 | 12-03 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 11-29（周日） | `[]` | `[]` | — | — |
| 11-30（周一） | 74 | 74 | 0 | 0 |
| 12-01（周二） | 94 | 94 | 0 | 0 |
| 12-02（周三） | 88 | 88 | 0 | 0 |
| 12-03（周四） | 40 | **57** | **17** | 0 |

窗口唯一 **313** 篇，跨桶移动 0。两次快照共有的 296 篇 upvote 逐篇比 **130 涨 / 0 跌 / 166 平**（12-01 下午那次出现过 5 篇下降，这次没有）。

#### 抓取前写下的预测

写在 `hf60/PREDICTION.txt`，在 `curl` 之前（17:43 写入）：

> 12-03 桶点 70、区间 [50,110]；A 点 32、区间 [10,60]；12-02 桶 88 → 88–93；消失 0–2；新 id 里 12-03 日期的 ≤3 篇。任何一项落到区间外即算错。

**实测**：12-03 桶 57、A = 17、12-02 桶 88（不动）、消失 0；17 个新 id 的 arXiv 日期是 12-01 ×6 / 11-30 ×3 / 12-02 ×3 / 11-26 ×2 / 11-27 / 11-29 / 10-30 各 1，**0 篇是 12-03**。五项都没破。两个点估计偏高（70 vs 57、32 vs 17）。周四下午 +17 / 9.7h，周一~周三分别是 +28 / +36 / +31，所以本周最低的一个下午落在周四；我拿前三天的均值估它，没有依据说周四会更低，这次的偏差我解释不了，只记下。

⭐ 12-02 桶从昨晚 81 → 今早 88 之后一整天不动 ⟹ 隔夜那 +7 之后就收敛了，与 11-30 桶（隔夜 +13 后不动）同形。

#### 去重

- **A**（相对 `hf59` 新出现的 id）＝ **17**
- **B**（不在 11-30 以来全部 HF digest 已引用 id 里）＝ **110**
- **B − A ＝ 93**，A∖B ＝ 0

`A ≠ B`，B − A 的 93 篇是早上那份（以及更早几份）留在 11-30 ~ 12-03 四个桶里的未引用残留：早上那份按 A 取 25 + 增补 8，没有触及 12-01 / 12-02 两桶的长尾。本份写 A 的全部 17 篇，再从 B − A 里挑 9 篇（按与 agent 评估 / 记忆 / harness 主线的相关度，其次 upvote），共 **26 篇**。B − A 里未写的最高几篇：A Simple Yet Effective Agent for Open-World Aerial Object Search 22▲、DuoEdit 21▲、Diff4Diff 15▲。

#### 项目 / 单位聚合

26 篇里两处作者交集：
- **Loop2Scenic 与 Used Is Not READ**：共享 Yuan Gao、Finn Rasmus Schäfer、Mattia Piccinini、Sebastian Schmidt、Johannes Betz（TUM 自动驾驶组）⟹ 同一组的两篇，一篇生成测试场景、一篇测 VLM 是否读对传感器。
- **PVGT 与 Game408** 共一个作者名 Modi Jin，WeGen2 与 Loop2Scenic 共 Chen Li ⟹ 两处都是常见姓名、单位不同，不当作同组。

其余作者零交集 ⟹ 约 25 个独立单位。

#### 论文总览（原版，含 arXiv 日期与来源口径）

| # | 论文 | arXiv 日期 | ▲ | 来源 | 主题 |
|---|---|---|---|---|---|
| 1 | [PrevisWorld](https://huggingface.co/papers/2612.02018) | 12-01 | 33 | A | agentic 3D 预演基准：205 任务×三档 proxy，按上游→下游逐段追踪需求 |
| 2 | [WeGen2](https://huggingface.co/papers/2612.01618) | 12-01 | 31 | A | 61B/7B 激活的原生像素空间统一理解+生成，A-MoT 不对称专家 |
| 3 | [fwDiT](https://huggingface.co/papers/2612.02632) | 12-01 | 27 | B−A | 跨采样步转发后层特征，无 CFG 的 SiT-XL/2 FID 8.67→1.74 |
| 4 | [LiveCraft](https://huggingface.co/papers/2611.40397) | 11-30 | 13 | B−A | 世界不停的 Minecraft 实时 agent 基准；Opus 5.5 阶段分 30.3/100 |
| 5 | [Steering What VLMs Should See](https://huggingface.co/papers/2611.39630) | 11-29 | 13 | B−A | 七种线索冲突：prompt 能拨动部分偏置，拨不动的在视觉 token 里本就弱可解码 |
| 6 | [KEEP](https://huggingface.co/papers/2611.36547) | 11-26 | 12 | A | 按请求动态选 MoE 专家：50% 稀疏保 ≥99%、75% 保 90–97% |
| 7 | [ProxyVerse-15K](https://huggingface.co/papers/2611.36315) | 11-26 | 11 | B−A | harness 蒸馏：强模型在金标准子集上自改进，固化成开放模型可跑的 harness |
| 8 | [Mem-TTT](https://huggingface.co/papers/2611.35793) | 11-30 | 11 | B−A | 给预训练 VLA 加按时间戳回忆监督的记忆库 |
| 9 | [OpenEmbed](https://huggingface.co/papers/2612.02432) | 12-01 | 11 | B−A | 0.8B–9B 多模态向量模型，数据/配方/代码全开 |
| 10 | [Agent2Figure](https://huggingface.co/papers/2612.02439) | 12-01 | 10 | B−A | 科研方法图：LLM 只写无坐标的 FigureSpec，几何由确定性编译器解 |
| 11 | [Synchro](https://huggingface.co/papers/2612.04228) | 12-02 | 9 | A | 视角-时间自回归的多视角视频世界模型，1.3B 实时 4 视角 |
| 12 | [EvoMA](https://huggingface.co/papers/2612.00098) | 11-30 | 9 | A | 长视频实体记忆 agent：add/update/noop/retrieve，写入前对照视觉证据 |
| 13 | [RoMA](https://huggingface.co/papers/2611.41797) | 11-30 | 9 | B−A | VLM 编程合成 5,000 个带自动成功检查的仿真环境当训练场 |
| 14 | [RadContour](https://huggingface.co/papers/2611.36109) | 11-26 | 9 | B−A | 冻结 MLLM 在切片上画轮廓做 3D 医学分割，零样本 Dice 58.7 |
| 15 | [Game408](https://huggingface.co/papers/2611.35460) | 11-26 | 8 | A | 54 款叙事推理游戏、408 检查点、2.4 万条人类推理与动作记录 |
| 16 | [World Turing Machine](https://huggingface.co/papers/2612.00140) | 11-30 | 7 | A | Address-Content 读写记忆做 3D 世界建模，ViewSuite 68.5% |
| 17 | [GameSWE](https://huggingface.co/papers/2611.39516) | 11-29 | 7 | A | 150 个游戏 mod 任务在真实游戏运行时里判分；最好 69.0% |
| 18 | [Particle Forcing](https://huggingface.co/papers/2611.37479) | 11-27 | 6 | A | 粒子状态+表面深度条件的物理视频生成，FVD −74.4% |
| 19 | [PVGT](https://huggingface.co/papers/2612.03790) | 12-02 | 5 | A | 全分辨率像素流接入跨视角注意力，AUC@3° 46.5→51.5 |
| 20 | [Loop2Scenic](https://huggingface.co/papers/2612.02878) | 12-01 | 2 | A | CARLA 渲染+VLM 评审闭环修 Scenic 场景程序，FA 80.2% |
| 21 | [CORO-V](https://huggingface.co/papers/2612.04204) | 12-02 | 2 | A | 视频多物体朝向联合估计，中位误差 −11.6° |
| 22 | [ProbInfoNCE](https://huggingface.co/papers/2612.02623) | 12-01 | 1 | A | 跨视角地理定位：按样本对学温度，CAV-Geo 数据集 |
| 23 | [Used Is Not READ](https://huggingface.co/papers/2612.01612) | 12-01 | 1 | A | 替换/擦除/锚定/降质：答案随传感器输入变化 ≠ 读对了测量值 |
| 24 | [GovernRAG](https://huggingface.co/papers/2612.02208) | 12-01 | 0 | A | 审批快照绑定检索范围，源或索引变化即停推理等人重批 |
| 25 | [Born Attention](https://huggingface.co/papers/2612.02459) | 10-30 | 0 | A | Born 规则注意力是精确有限核，常数状态解码 |
| 26 | [SWGDN](https://huggingface.co/papers/2611.33257) | 11-30 | 0 | A | 用滑窗注意力替换 Delta-Rule 里的短卷积 |

#### 精读阅读范围

 - GameSWE：HF `.md` 端点给了 173,448 字节正文，读了 §3–§6 与附录 C、D；73 位作者。
 - Used Is Not READ：HF `.md` 172,265 字节，读了 §1、§3–§5 与附录 B.4。配图 `read-fig1-overview.png` 为 2026-12-15 改写时从 arXiv PDF 第 1 页渲染。

#### 原版点评：GameSWE（含与此前笔记的对照）

1. ⭐⭐ **「agent 自检通过 ≠ 任务契约满足」这条线近一周第三个数字，而这个设定把原因拆得最干净。** 11-27 的 *Markdown Is Not a Firewall* 是 Codex CLI「11 步自报全部通过而隐藏测试不到一半」，今早的 *Green CI, Swallowed Errors* 是 CI 接受 85.8% 的错误修复。GameSWE 的不同在于 agent **在结构上就拿不到**判分环境：它能做的检查只有语法、搜索和自己写的 mock，而失败发生在 mock 不会模拟的地方（生命周期事件、宿主约定、生态里实际存在的 API）。⟹ 31% 的「我验证过了」不是模型在撒谎，而是它验证的对象与判分的对象不是同一个东西。对评估方案的含义：验收必须在被验收方无法替代的环境里做，agent 的自述只能当线索。
2. ⭐ **「多出来的验证脚本导致被拒」是一个小而具体的反讽**：agent 为了自检写了脚本，脚本本身违反了交付物布局。这与 Runtime Contract 那条「契约 gate 效果」同向——交付物有自己的格式约束，自检产物不能混进交付物。
3. ⭐ **只看 F2P 几乎不改结论（≤3.5 分）、补 P2P 只抓到 5 个已失败的提交、共载无关 mod 不改结论**——三个消融都是作者在问「我加的这层判分有没有用」，并且如实报了「多数时候没多大用」。真正区分开的是「在真实运行时里跑 F2P」这一步本身。这比宣称「每个组件都重要」可信。

#### 原版点评：Used Is Not READ（含与此前笔记的对照）

1. ⭐⭐ **它把我从 ModaLens 起记的那类「换证据源测输出改变率」探针往前推了一格。** ModaLens（09-15）与 Speak When You See It（11-26）都用「换掉证据、看输出变不变」证明某个证据源**没被用**。READ 指出反方向也不成立：输出变了，只证明**被用了**；要证明**被读对了**，得看答案是否跟随 donor 支持的那个答案，并与不经语言模型的参考读取器比较。⟹ 对审计 agent 的「我查了 X」：换掉 X 后答案变了还不够，要看变成的是不是 X' 所支持的答案。
2. ⭐⭐ **「删除 ≠ 替换」是一条可直接搬走的实验设计纪律**：删除改变了输入的结构（token 数、位置、训练中没见过的形态），所以「删掉某组件后掉了 N 分」高估了该组件内容的贡献。我此前记的不少 harness 消融（去掉某个模块看分数）都是删除式的，没有替换对照。
3. ⭐ **「先训练它复述输入」降低了后续答题准确率**，与 12-01 那篇 TRA（特权教师的增益不来自特权知识）同族：一个看起来理所当然的中间训练目标，与最终要的能力没有对齐。但作者自己给了换 checkpoint 后差距消失的对照，所以只能读作「这一步不保证有用」。

#### 原版「其余论文」里与此前笔记的对照（摘录）

- [LiveCraft](https://huggingface.co/papers/2611.40397)（13▲，B−A）：Minecraft 里**世界不停**，agent 只能看截图、用键鼠；**进度由一个独立 verifier 直接读游戏世界状态判定**。Claude Opus 5.5 + Claude Code 在 Screen-RT 下阶段分 30.3 / 100、Lite 地图 10.8 / 100。⭐ 两个对照：**暂停世界会降低每小时游戏时间的死亡率**；把截图和键鼠换成工具调用，实时阶段分升到 Screen-RT 的 1.7–2.7 倍 ⟹ 分数的大头取决于动作接口，与 GameSWE 的「agent 看不到运行时」形成两端（一个能看但慢，一个快但看不到）。
- [Agent2Figure](https://huggingface.co/papers/2612.02439)（10▲，B−A）：画论文方法图时，LLM 只写不含任何坐标的 FigureSpec（元素、关系、分组约束、对应原文），**几何全由确定性编译器解**，对齐、不重叠、端口连接「by construction」成立；检查器与 VLM 评审发现问题后**改 FigureSpec 再重编译**而不是改图。PaperBananaBench 63.9 vs 57.4（同一评审，作者原图按构造是 50）。⭐ 与 RadContour（MLLM 画轮廓、确定性几何拼 3D mask）同一种分工：让模型做语义判断，把有确定解的部分交给不会出错的程序。
- [ProxyVerse-15K](https://huggingface.co/papers/2611.36315)（11▲，B−A）：⭐ 标题里的 **harness distillation**：在一个与视频核对过的金标准子集上，强多模态模型在「渲染–比较–诊断–编辑–验证」循环里做**人引导的递归自我改进**，把**能泛化的改进**固化成一个由检测器、修复、窄视觉问题、层模块和模板组成的 harness，开放模型在其余片段上跑这个 harness、不做任务训练。14,923 段真实视频（112 小时）配可编辑 4D proxy；去掉 proxy 控制 PSNR 掉 3.5–5.2 dB。⚠️ 「哪些改进算能泛化」如何判定摘要没说，而这正是 RRSI（11-25）与 TransHarness（12-01）在测的那一步。
- [EvoMA](https://huggingface.co/papers/2612.00098)（9▲）：长视频生成的实体记忆把「持久身份」与「演化状态」分开；VLM agent 在 observe-think-act-verify 循环里做 add / update / noop / retrieve，⭐ **记忆变更在提交前先对照视觉证据**，再用 RL 训练记忆操作。⟹ 与 EAL-Bench（09-03）那条「记忆形成是授权错误的源头」对得上，这里在写入时就设了闸门。
- [RadContour](https://huggingface.co/papers/2611.36109)（9▲，B−A）：冻结 MLLM 是唯一视觉组件，在少数关键切片上画闭合轮廓，确定性几何拼成 3D mask；17 个 CT/MRI/PET 基准零样本，九个肿瘤病灶基准平均 Dice 58.7 vs 训练过的 SOTA 58.4；25 个骨干 MLLM 上准确率随骨干强度变化而流水线不变。
- [fwDiT](https://huggingface.co/papers/2612.02632)（27▲，B−A）：DiT 每一步算出丰富的内部特征，但相邻步之间只通过低维样本空间传递；把后层特征转发到下一步，约两个 epoch 微调使无引导 SiT-XL/2 FID 8.67 → 1.74、REPA 6.00 → 1.36。⭐ 「只转发特征、不训适配器也大幅改善」⟹ 与 11-26 MoLT「循环之间传 KV 而非单条 residual」同一方向：**增加步与步之间的通道宽度**。

#### 原版趋势第 1 条与运维类开放问题

1. **「自检通过」与「在真实环境里通过」继续分开测。** GameSWE（31% 自称验证过、实际在运行时失败）、LiveCraft（进度由读世界状态的独立 verifier 判）、GovernRAG（审批快照与源哈希不符即停）三篇判分都不经过被测方。前一份的 MemRSI / Green CI 是同一方向：验收读的东西必须是被验收方改不动、也替代不了的。
- 周四下午 +17 是本周最低，下一周能否看出星期规律，还是批次噪声？

#### 改写说明（2026-12-15）

 - 原版精读 1 写「新建比修复难：Opus 75.0% vs 56.0%」，数字顺序与论文相反；改写时对照论文正文改为修复 75.0% / 新建 56.0%，并补入论文同句中 DeepSeek-V4.1-Flash 的 56.0% / 22.0%。

---

**核验（2026-12-15 改写后重跑，照抄脚本输出）**：① ids cited 26 not in window [] · ② label↔title mismatches 1（仅上方原版总览表的 `ProbInfoNCE` 短名，与原文相同；参考文献表 0）· ③ figs referenced 2 unresolved [] unreferenced [] · ④ table rows 52 upvote mismatches [] · ⑤ 不在 bib 0 []。

</details>
