# HF 每日论文 · 12 月 2–6 日：模型总被「旧画面」带偏，两篇论文给出了量法和修法

> 本份是 12-06（周日）早班，周末没有新论文进榜，所以补写 12-02 ~ 12-04 三天里此前没写到的 21 篇。

## 今天看什么

- **视频助手被问到某个物体时，它往往已经不在画面里了。** [Dynamics-Claw](https://huggingface.co/papers/2611.41695) 不等问题来了再翻录像，而是边看边维护一张「物体现在在哪、状态如何」的图。在三个流式视频基准上比最强基线高 3–6 分。**最值得读。**
- **连续画分镜时，生成器记不住道具「现在」长什么样。** [PROPS](https://huggingface.co/papers/2611.29665) 用「双胞胎历史」构造评测，让裁判和生成器的个人偏好最多只能拿一半分。34 个系统全部出错；最好的 agent 也只过 71%。
- **两篇说的是同一件事：旧证据压过新证据。** PROPS 里，模型记得开场画面（过 46%），却记不住后来的替换（过 2%）；删掉开场帧，后者反而升到 25%。
- **金融方向有两篇小论文**：一篇用全球贸易网络预测新的电池材料贸易走廊（AUROC 约 0.91–0.92），一篇把 DeFi 风险评分压进一个存储槽、gas 降 92%。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [SCoPE](https://huggingface.co/papers/2612.00189) | 把放射科医生的眼动分成「搜索」与「确认」两段分别建模 | 10 |
| 2 | [SCENARIO](https://huggingface.co/papers/2611.39719) | 用 3D 几何和物理参数控制视频生成，一次只改一个因素来评测 | 10 |
| 3 | [PoolBot](https://huggingface.co/papers/2612.01696) | 人形机器人打完整一局台球（仅仿真） | 9 |
| 4 | [SdLIP](https://huggingface.co/papers/2612.02243) | 视觉预训练里把「是什么」和「在哪里」拆给两组 token | 9 |
| 5 | [SniffQA](https://huggingface.co/papers/2612.02438) | 视觉 + 嗅觉 + 语言的问答基准，配真实电子鼻数据 | 8 |
| 6 | [SAM1K](https://huggingface.co/papers/2612.01656) | 不改 SAM 权重，一张卡同时追踪上千个目标 | 7 |
| 7 | [XSP](https://huggingface.co/papers/2611.40797) | 不做恢复训练的 DiT 结构剪枝，最多剪一半 | 7 |
| 8 | [Dynamics-Claw](https://huggingface.co/papers/2611.41695) | 流式视频里边看边维护物体状态图，问题来了直接查 | 6 |
| 9 | [ICAD](https://huggingface.co/papers/2611.37246) | 从三角网格搜索反推出可执行的 CAD 程序 | 5 |
| 10 | [SAVERA](https://huggingface.co/papers/2611.32828) | 冻结的视觉模型和语言模型在稀疏空间里对齐 | 3 |
| 11 | [AnyH](https://huggingface.co/papers/2612.04360) | 一个机器人策略支持运行时任意指定动作执行长度 | 3 |
| 12 | [LoongForge-Embodied](https://huggingface.co/papers/2611.25460) | 异构具身模型的统一训练框架 | 3 |
| 13 | [ScaleTok](https://huggingface.co/papers/2612.06314) | 图像分辨率变大时，DiT 的 token 数该怎么涨 | 3 |
| 14 | [PROPS](https://huggingface.co/papers/2611.29665) | 测生成器能不能保住道具的「当前」外观 | 2 |
| 15 | [EAGLE](https://huggingface.co/papers/2611.39279) | 任意传感器组合的遥感生成，显式建模不确定性 | 2 |
| 16 | [Radio2Map](https://huggingface.co/papers/2612.03464) | 用图像编辑模型从稀疏无线电测量读出 3D 城市 | 2 |
| 17 | [电池材料贸易网络](https://huggingface.co/papers/2612.02530) | 从全球贸易数据里识别电池材料的贸易角色与新走廊 | 2 |
| 18 | [Caesura](https://huggingface.co/papers/2612.05410) | TTS 先学对话再学朗读 | 2 |
| 19 | [RegiSteer](https://huggingface.co/papers/2612.01958) | 找到 VLA 里的「动作 register」并用它引导机器人 | 1 |
| 20 | [GroupRef](https://huggingface.co/papers/2611.41197) | 多人参考图的视频生成，测身份是否保住 | 1 |
| 21 | [Werracle v2.0](https://huggingface.co/papers/2609.30719) | 常数存储的链上风险评分与清算模型 | 1 |

## 精读 1：边看边记，问题来之前就把状态维护好（Dynamics-Claw，厦门大学 / 港大 / 清华 / 港中文，6▲）

**一句话**：Dynamics-Claw 在冻结的视觉语言模型（VLM）外面套一层 harness（包在模型外面、负责记忆和工具调用的程序），边看第一人称视频边维护「物体—位置—事件」状态图。问题来了就直接查图，三个流式视频基准上比最强基线高 3–6 分。

[Dynamics-Claw: Harnessing Streaming Video in the Physical 4D World](https://huggingface.co/papers/2611.41695)

**它要解决什么问题**：戴着摄像头的助手被问「我的钥匙在哪」时，钥匙多半早已不在画面里。论文原话是：过去的观察可能仍然是准确的记录，但已不再描述提问那一刻的场景。现有的视频记忆（KV cache、token、检索、空间地图）只保存记录，把「这条记录现在还成立吗」留给问题来时的 VLM 去推。

**怎么做的**：harness 跑两个循环。

1. **观察循环（写）**：问题来之前就持续判断哪些变化值得解读、这次交互属于哪个被追踪的物体、它让哪条旧状态失效。物体身份和位置分开存；物体被挪动时，只关闭它当前的位置记录，不删物体、不删历史。
2. **查询循环（读）**：agent 先拿到一份大小有限的图上下文，再调用五个图操作（记忆搜索、物体状态、事件、空间关系、证据查看）。
3. **记录规则**（附录 A.1，比正文更值得看）：
   - 每条事实标明来源：观察到 / 推断 / 未知 / 冲突。看不见的物体返回「最后看到的位置」并标为过期，而不是改成未知。
   - 每条记录有三个时间：事件发生时间、**可用时间**（VLM 解读完成的时刻，不是画面拍下的时刻）、提交时间。回答只能用截止时刻之前已可用的记录，后来的修正不会「穿越」到更早的回答里。
   - 最终答案必须引用至少一条工具返回的记录，引用的画面必须真的看过；已被丢弃的帧不能引用。

![图：Dynamics-Claw 的两个循环——观察循环把交互事件绑到被追踪的物体上并更新状态，查询循环让 agent 调用图操作读取状态](2026-12-06-hf-daily-papers-dec02-dec06/dynclaw-method.png)
*这张图看什么：左边的观察循环在问题出现之前就在工作，右边的查询循环只读已经维护好的状态图；增益来自左边。*

**结果**：

| 基准（主干模型） | Dynamics-Claw | 最强基线 | 差距 |
|---|---|---|---|
| UCS-Bench 总分（Qwen3-VL-8B） | 49.25 | 46.35（HERMES） | +2.90 |
| OVO-S-Bench 总分（Qwen3-VL-8B） | 53.14 | 48.08 | +5.06 |
| Beyond3D 宏平均（Qwen3.5-4B，9,000 题） | 43.63 | 37.84（StreamForest） | +5.79 |
| Beyond3D 时间类题 | 31.35 | 23.20 | +8.15 |
| Beyond3D 对「空间地图 + 事件日志检索」组合基线 | 43.63 | 34.57 | +9.06 |

最后一行最有信息量。组合基线拿到的感知输入和身份信息完全一样，只是把「重建状态」留到问题来时再做，结果低了 9 分。这说明增益来自**提前维护状态**，而不是感知更好。

消融（拆掉组件逐个比）也支持这一点：三个组件全开比全关高 7–8 分；单个组件里「事件处理」贡献最大；在状态图之上再加「图操作」又多 2.7 分，即「操作状态」比「把图当文本读」更有用。

它也有输的地方：需要稠密画面细节的题型（如 UCS-Bench 的 T&M、P&R，OVO-S-Bench 的 L3）上，保留原始画面的方法更强，差距 8–19 分。

**要打折扣的地方**：

- 没有报随机种子、置信区间或重复次数。
- 用了两个不同的主干模型，主表和消融不在同一子集上。
- 作者自己承认：身份绑错了，事件就会一直挂在错的物体上；「增量维护」不等于存储有上限或能实时运行。
- 评测是回放录像答题，作者也说这不能证明在真实交互中能帮上忙。

**对我们有什么用**：做 agent 记忆时，「可用时间」这个字段值得照搬——记录在什么时刻**能被用上**，比它描述的事件何时发生更决定答案对不对。「答案必须引用工具返回的记录」可以直接做成 agent 的提交检查，但它只查「有没有引用」，不查「引用是否支持结论」。

## 精读 2：用「双胞胎历史」测生成器能否保住道具外观（PROPS，上海交大，2▲）

**一句话**：PROPS 用 2,257 对只差一个道具外观的「双胞胎历史」，测图像生成器能否画出道具的**当前**样子。34 个系统全部出错，最好的 agent 组合过 71%，最好的单模型只过 50%。

[PROPS: Can Visual Generators Keep the Current Look of a Prop?](https://huggingface.co/papers/2611.29665)

**它要解决什么问题**：分镜、图文故事、多轮编辑都要根据前面画过的图画下一张。新请求通常只说「接下来发生什么」，不重述道具长什么样。生成器常常凭请求重画，或者拿回一个过时的外观，错误再一路传下去。作者叫它 prop drift（道具漂移）。

现有评测量不出这个问题：

- 四种图像相似度指标（CLIP、SigLIP、DINOv2、DreamSim）都把「直接复制开场帧」排在真值和所有生成器之上，**相似度在奖励复制**。
- 三个 VLM 裁判在「这张图配它自己的历史」和「配双胞胎的历史」之间，只有 52–61% 的情况给前者更高分，几乎等于随机（50%）。只看一条历史，裁判分不清「从历史里找回的外观」和「它本来就偏爱的外观」。

**怎么做的**：

1. 每对历史以同一个请求结尾，只在一个道具上显示两种不同外观。某个外观在一边是对的、在另一边就是错的，所以**无论生成器还是裁判偏爱哪个外观，最多只能过一边**。
2. 每边检查两项：Follow（外观对不对：裁判在两张参考裁剪图里二选一，交换顺序问两次，两次都对才算）和 Exec（请求的动作做了没有，是非题）。**两边都过，这一对才算通过。**
3. 三类题：Recall（找回早先的外观）、Resist（别被已被替换的旧外观带走）、Reuse（保住自己之前画的外观）。

![图：PROPS 的双胞胎历史——两条历史共享全部脚本，只在一个道具的当前外观上不同；下方是 Recall / Resist / Reuse 三类题及证据帧所在位置](2026-12-06-hf-daily-papers-dec02-dec06/props-twin-histories.png)
*这张图看什么：上下两条历史只差一个道具的外观，同一张输出不可能同时对两边，这就是「偏好最多拿一半分」的来源。*

**结果**（600 对子集，区间约 ±4.5 个百分点）：

| 系统 | 总通过率 | 动作执行率 |
|---|---|---|
| GPT-5.6 + GPT Image 2.5（agent） | 71.0% | 92.3% |
| Nano Banana 2（最好的闭源单模型） | 50.4% | 88.5% |
| SenseNova-U1.5，用 PROPS-Train 微调后 | 49.4% | 87.3% |
| SenseNova-U1.5，微调前 | 29.8% | 88.5% |
| Qwen3.8（开放 planner）+ Qwen-Edit | 19.1% | 83.3% |

三点解读：

- **「动作做了」和「外观保住了」是两回事。** 动作执行率都在 83–92%，总通过率却从 19% 到 71%。只问「请求做没做」的评测看不到这层差距。
- **记得开场，记不住替换。** SenseNova-U1.5 在「找回开场外观」上过 45.9%，在「别被已替换的旧外观带走」上只过 2.1%。测试时删掉第 0 帧，后者升到 25.3%（总分降到 13.7%）。模型把开场帧当成外观的锚。
- **裁判可靠与否，取决于题型而不是裁判本身。** 同一个 Gemma-4 给整条历史打分时几乎随机，改成「两张裁剪图里二选一」后与人工一致 86.2%（两名人工之间 87.0%）。

微调数据 PROPS-Train 让 SenseNova-U1.5 全集通过率从 26.7% 升到 47.0%，涨的几乎全是外观（Follow 46% → 71%），动作执行没变。

**要打折扣的地方**：

- 每个系统只生成一次、固定种子。
- 闭源系统只在 600 对子集上测过。
- 换 Qwen3.8 当裁判后，微调增益从 19.6 缩到 14.8 个百分点，论文没有解释。
- 最好的 71% 离真值还有多远，论文图 5 有标注，原笔记没拿到具体数字。

**对我们有什么用**：双胞胎配对是一种通用的评测手法——不去让裁判更公正，而是让「偏好」在结构上最多拿一半分。做 LLM 裁判或多模态评测时，凡是怀疑裁判有偏好，都可以先构造只差一个关键变量的成对样本。

## 其余论文

以下 19 篇只读了摘要。

**记忆与「多久不看新证据」**

- **SAM1K**：不改 SAM 权重，把每个目标的计算限制在它周围的小窗口里，背景记忆每帧只算一次、所有目标共享。单张 48 GiB 显卡追 1,024 个目标，比整帧追踪快 13–15 倍；在新基准 MOSE1K（每段视频上千个目标）上，官方 SAM 2.1 / 3.1 / SAM-MT 全部显存溢出。
- **AnyH**：机器人每次生成一串动作（action chunk）后执行多少步，以前在训练时写死；AnyH 让它在运行时任意指定，包括训练没见过的长度。三种主干、仿真加 Franka 真机上，能匹配或超过逐长度单独训练的模型，生成比十步 flow 采样快 11–12 倍，加入推理延迟后真机 60 次成功 59 次。执行长度本质上就是「多久不看新画面」。

**评测设计：先把捷径拿掉再测**

- **GroupRef**：多人参考图的视频生成（每样本 3–10 人），指令里**不准写外貌描述**，这样才能看出模型的身份线索来自参考图而不是文字。20 个模型在身份保持和「按人分配动作」上都随人数增加明显变差。
- **SniffQA**：视觉 + 嗅觉 + 语言问答，3 万题、16 类任务、4,596 张图配真实电子鼻记录（111 种食物气味混合）。先给每张图定好气味再出题，保证视觉和嗅觉都必须用上。现有电子鼻编码器在没见过的混合上认对不到 7%；作者的 SniffTrace（Qwen3.5-4B）达到 86.3%。
- **SCENARIO**：用 3D 几何、物理参数和运动轨迹控制视频生成，渲染了 10 万多段「一次只改一个因素」的刚体交互；评测看生成结果对单个参数变化的**响应**是否和真值一致，而不是画面像不像。
- **Radio2Map**：用开放权重的图像编辑模型加 LoRA，从几条街的无线电功率测量推出 3D 城市（16 米块尺度）。评分方式很巧：把推出的城市放回射线追踪模拟器，比较**没测过的街道**上的功率。在三种测试设置下补上 35–46% 的误差差距，最强专用网络只有 11–33%。

**机器人**

- **PoolBot**：人形机器人打完整局台球。规划器只保留运动学上可行的击球，再在比实际击球误差更大的扰动下做蒙特卡洛排序。仿真 Unitree G1 上方向误差中位数 0.10°，512 个随机布局里 79.1% 清台。只有仿真结果。
- **RegiSteer**：发现多个 VLA（视觉-语言-动作模型）里，动作 token 的注意力集中在画面上没有信息的图块上，类似 ViT 里的 register。屏蔽这些图块对轨迹的影响远大于屏蔽任务相关图块；在它们上加一个测试时残差，就能不改权重地把机器人往指定方向引导。若能复现，说明「VLA 看了哪里」不能直接从注意力图读出来。
- **LoongForge-Embodied**：异构具身模型的统一训练框架，训练吞吐是各自开源基线的 1.5–4.4 倍，评测快 4–23 倍。

**视觉表征与效率**

- **SdLIP**：一个编码器里两组 token：patch token 对齐自监督主干，管「在哪里」；少量 composer token 用文字描述监督，管「是什么」。深度估计和分割超过 DINOv3，通用 VQA 与 SigLIP2 持平。
- **SAVERA**：冻结的视觉和语言模型在共享稀疏空间里双向对齐，并保留原始视觉特征作残差。摘要说能减少物体幻觉，但没给数字。
- **XSP**：DiT 结构剪枝，不需要梯度恢复训练。最高剪 50%，Qwen-Image 1.0 上五个基准里三个第一。
- **ScaleTok**：图像变大时 DiT 的 token 数该怎么涨？比较固定、按边长、按面积三种增长方式。在 512×512 下，按边长增长只用一半 token，重建质量就接近按面积增长，生成质量相当，每步计算约减半。
- **Caesura**（单作者）：5.15 亿参数的语音模型先在约 9.6 万小时无转写对话上预训练，再用 7,053 小时转写语音教它朗读。验证损失和自然度都更好，**但朗读准确率没有提高**；难词读错主要靠文本规范化修。

**医疗、遥感、程序合成**

- **SCoPE**：把放射科医生的眼动分成「探索搜索」和「确认证据」两段分别建模，并从眼动记录导出一个区分两阶段的基准 EGG。
- **EAGLE**：把光学、雷达、高程数据看作同一隐变量的带噪观测，任意传感器组合都能闭式融合，参数比 transformer 融合少约 56 倍；概率预测误差（CRPS）降 6–37%。
- **ICAD**：从三角网格反推出 CAD 程序：遗传算法改结构、可微 SDF 调连续参数、最后剪枝。输出可执行的 CadQuery 代码，普通 CPU 即可运行，不需要预训练数据。

**金融**

- **电池材料贸易网络**（单作者）：合并 2017–2025 年 15.8 万条双边年度贸易流和 45 万条月度海关记录，识别出四种贸易角色（2025 年样本外 88.7% 保持不变）。用「产品空间邻近度」预测 2024、2025 年新形成的贸易走廊，AUROC 0.91 / 0.92（1.0 为完美），超过引力模型和神经网络链接预测。2025 年北美关税升到 173.4% 后，东亚电池进口下降 45.5 亿美元（−27.7%），并经亚洲枢纽改道。注意：Precision@50 = 1.00 这种满分，要看评估候选集怎么构造。
- **Werracle v2.0**：把 DeFi 链上风险评分压进一个 32 字节存储槽，每次计算的 gas 从 22.6 万降到 1.7 万（−92%）。附带的观测：Arbitrum / Base 上 Chainlink SVR 捕获了 75–86% 的 Aave 清算，但样本只有 7–8 笔。Lean 4 证明覆盖的是计算内核的算术，不是风险评分本身对不对。

## 本期观察

**旧证据压过新证据，这次有了可测的数字。** PROPS 里，模型「找回开场外观」过 46%，「别被已替换的外观带走」只过 2%；删掉开场帧，后者反而升到 25%。Dynamics-Claw 里，把状态留到提问时再推的组合基线低 9 分。两篇给出的对策方向不同：Dynamics-Claw 在写入时显式让旧状态失效，PROPS-Train 用训练数据教模型去读后来的替换。

**好的评测先拿掉捷径，再测能力。** 这批里至少五篇把这件事写成了贡献：PROPS 用双胞胎历史让偏好最多拿一半分，GroupRef 禁止在指令里写外貌，SniffQA 先定气味再出题，SCENARIO 一次只改一个因素，Radio2Map 把结果交给不受生成器控制的射线追踪器去判。设计自己的评测时，先问「模型有没有不靠目标能力也能拿分的路」。

## 留给后续的问题

1. 换 Qwen3.8 当裁判后，PROPS-Train 的增益从 19.6 缩到 14.8，而训练数据正好由 Qwen3.8 验证。按循环论证，这个裁判应该更偏向它，实际方向相反，为什么？
2. Dynamics-Claw 在需要稠密画面的题型上输给保留原始帧的方法。能不能按题型路由，而不是二选一？
3. RegiSteer 的「动作 register」现象在其他 VLA 上能否复现？如果能，基于注意力图解释 VLA 的工作都要重新看。
4. 电池贸易那篇的 Precision@50 = 1.00，是不是只在已知会形成走廊的候选集上评估的？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2611.41695](https://huggingface.co/papers/2611.41695) | Dynamics-Claw: Harnessing Streaming Video in the Physical 4D World |
| [2611.29665](https://huggingface.co/papers/2611.29665) | PROPS: Can Visual Generators Keep the Current Look of a Prop? |
| [2612.00189](https://huggingface.co/papers/2612.00189) | SCoPE: Leveraging Search and Confirmatory Patterns in Eye-Gaze Improves Gaze-Guided Medical Image Analysis |
| [2611.39719](https://huggingface.co/papers/2611.39719) | SCENARIO: Physically Controllable Video Generation with Physical Scene Guidance |
| [2612.01696](https://huggingface.co/papers/2612.01696) | PoolBot: A Humanoid Robot for Playing Complete Racks of Pool |
| [2612.02243](https://huggingface.co/papers/2612.02243) | What and Where: Side-Decoupled Language-Image Pre-Training |
| [2612.02438](https://huggingface.co/papers/2612.02438) | SniffQA: Smelling and Reasoning about Hidden Sources in Odor Mixtures |
| [2612.01656](https://huggingface.co/papers/2612.01656) | Tracking over a Thousand Objects with Frozen SAM |
| [2611.40797](https://huggingface.co/papers/2611.40797) | Exceeding Structural Pruning for Diffusion Transformers without Training |
| [2611.37246](https://huggingface.co/papers/2611.37246) | ICAD: Search-based Algorithm for CAD Reconstruction |
| [2611.32828](https://huggingface.co/papers/2611.32828) | SAVERA: Bridging Frozen Vision and Language Models via Sparse Alignment and Visual Evidence Reuse |
| [2612.04360](https://huggingface.co/papers/2612.04360) | AnyH: One Action-Chunking Policy for Any Execution Horizon |
| [2611.25460](https://huggingface.co/papers/2611.25460) | LoongForge-Embodied: A Unified Framework for Training Heterogeneous Embodied Models |
| [2612.06314](https://huggingface.co/papers/2612.06314) | ScaleTok: How Should Latent Token Budgets Scale for Diffusion Transformers? |
| [2611.39279](https://huggingface.co/papers/2611.39279) | EAGLE: Evidence-Aware Generative LatEnts for Any-Modal Earth Observation |
| [2612.03464](https://huggingface.co/papers/2612.03464) | Radio2Map: Reading 3D Cities from Sparse Radio Measurements with an Image Editor |
| [2612.02530](https://huggingface.co/papers/2612.02530) | Pattern Recognition of Battery Material Dynamics in Global Trade Data |
| [2612.05410](https://huggingface.co/papers/2612.05410) | Learning to Speak Before Learning to Read: Conversational Speech Pretraining for Text-to-Speech |
| [2612.01958](https://huggingface.co/papers/2612.01958) | Steering Policies with Emergent Registers |
| [2611.41197](https://huggingface.co/papers/2611.41197) | GroupRef: Benchmarking and Improving Identity-Faithful Video Generation with Multi-Person References |
| [2609.30719](https://huggingface.co/papers/2609.30719) | Werracle v2.0: Constant-Storage EVM Procedural Oracles, Multi-Chain OEV Surveillance, and Formally Verified Liquidation Models |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日首跑（12-06 周日 07:57 UTC，systemd `digest-hf-am` 触发）。上一份是 [[2026-12-05-hf-daily-papers-dec05b]]（12-05 17:41）。
> **读取时刻**：12-06 07:58 UTC，快照 `~/fetch-cache/hf65/`；基线 `~/fetch-cache/hf64/`（mtime 12-05 17:42）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 那份补回，此后每天两跑。本次 `date -u` 是 12-06 07:57，`runlog check` 只报今天这一班「start logged, done not yet」，没有空缺，所以这是 12-06 的第一份，不加后缀。

#### 桶读数（id 集合差）

按五桶惯例，窗口从 12-02 起，12-01 桶滑出。

| 桶 | 12-05 17:42 | 12-06 07:58 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-02（周三） | 88 | 88 | 0 | 0 |
| 12-03（周四） | 64 | 64 | 0 | 0 |
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | — | 0（`[]`） | — | — |

窗口唯一 **230** 篇，跨桶移动 0。两次快照共有的 230 篇 upvote 逐篇比 **26 涨 / 0 跌 / 204 平**。

#### 抓取前写下的预测

写在 `hf65/PREDICTION.txt`，在 `curl` 之前（07:58）：

> 12-04 桶点 78、区间 [78,82]；12-05 / 12-06 两个周末桶点 0、区间 [0,5]；12-02 / 12-03 各 +0；**A 点 0、区间 [0,6]，A > 6 即算错**；消失 0–1；新 id 里 12-05 / 12-06 日期的 0 篇。

**实测**：12-04 桶 78、两个周末桶都是 0、两个旧桶不动、**A = 0**、消失 0。可证伪的几项都没破。按「短窗口读数无论 0 还是非 0 都记」，这一格写进序列：本周非首读增量 +28 / +36 / +31 / +17 / +22（工作日下午）· +11（周五→周六隔夜）· +0（周六下午）· **+0（周六→周日隔夜）**。周末两个读数都是 0，与感恩节周 11-28 / 11-29 的四个周末读数相同，这次不在假日周。

⚠️ 12-05 早上留下的检验点（「周一早上的增量里不会有周五或周六日期的论文」）还要等明早。

#### 去重

- **A**（相对 `hf64` 新出现的 id）＝ **0**
- **B**（不在 11-26 以来 HF digest 已引用 id 里；对照集按「覆盖过窗口内哪些桶」选）＝ **41**
- **B − A ＝ 41**，A∖B ＝ 0

`A ≠ B`，两种「A = B」的成因都不适用。41 篇全是 12-02 ~ 12-04 三个桶里此前几份没写的残留。对账：昨晚那份的 B 是 73（12-01 ~ 12-04），写了 20 篇剩 53；其中 12 篇在 12-01 桶、随窗口滑出；53 − 12 = 41，对得上。

本份从 41 篇里挑 **21 篇**：先按与 agent / 记忆 / 验证 / 评测主线的相关度，再按 upvote；残留里 upvote 最高的两篇（SCoPE 10▲、SCENARIO 10▲）一并收掉。没写的 20 篇多为 3D 重建、视频生成、超分，upvote 最高的是 STLoD-GS 10▲、DriveRender 9▲、Stable3R 8▲。**这三个桶的残留此后不再追**：明天它们还在窗口里，但剩下的 20 篇与主线关系弱，再挑一遍只会把门槛往下降。

#### 项目 / 单位聚合

21 篇作者列表两两零交集，即 **21 个单位**。Werracle 署名四人里有一个名字的两种拼写（Dagli / Dağlı），按一个人记；LoongForge 只署「LoongForge Team」。

#### 各篇所在日期桶与主题标签（▲ 读于 12-06 07:58 的 `hf65` 快照）

| arXiv | 桶 | 主题 |
|---|---|---|
| 2612.00189 | 12-02 | 医疗 / 过程 |
| 2611.39719 | 12-02 | 世界模型 |
| 2612.01696 | 12-02 | 具身 / 规划 |
| 2612.02243 | 12-04 | 多模态表征 |
| 2612.02438 | 12-02 | 多模态评测 |
| 2612.01656 | 12-02 | 效率 / 记忆 |
| 2611.40797 | 12-03 | 效率 |
| 2611.41695 | 12-04 | harness / 记忆 |
| 2611.37246 | 12-02 | 程序合成 / 搜索 |
| 2611.32828 | 12-03 | 多模态 |
| 2612.04360 | 12-03 | 具身 / 部署 |
| 2611.25460 | 12-04 | 基础设施 |
| 2612.06314 | 12-04 | 效率 / scaling |
| 2611.29665 | 12-03 | 评测设计 |
| 2611.39279 | 12-03 | 不确定性 |
| 2612.03464 | 12-03 | 外部验证 |
| 2612.02530 | 12-03 | 金融 / 图 |
| 2612.05410 | 12-04 | 语音 |
| 2612.01958 | 12-02 | 可解释 / 引导 |
| 2611.41197 | 12-02 | 评测设计 |
| 2609.30719 | 12-03 | 金融 / DeFi |

#### 全文获取

- Dynamics-Claw（arXiv 12-01）：HF `.md` 端点给了 113,421 字节的真内容（不是 52,630 / 55,772 那种外壳）。
- PROPS（arXiv 11-22，v2）：HF `.md` 返回 55,792 字节的 HTML 外壳（开头 `<!doctype html>`），改用 arXiv HTML，去标签时保留 `alttext`。

#### 原笔记中正文未保留的细节与跨笔记对照

- Dynamics-Claw：评测时每个问题跑在快照的只读克隆上，前后比对内存摘要，变了就中止。单组件消融里事件处理 UCS +3.08~3.64；全开相对全关 UCS +8.44、Beyond3D +7.60。效率只给了一个记录案例：检索式 agent 6 次模型调用 30.0 s，带状态图上下文 3 次 15.6 s。不占优的列：UCS-Bench T&M 42.26（HERMES 50.94）、P&R 42.98（SimpleStream 51.61），OVO-S-Bench L3 35.48（Qwen3-VL-8B 54.12）；Beyond3D 可见性检查上 DirectMe 与组合基线也略高。OVO-S-Bench 最强基线为 Qwen3-VL-8B / FluxMem。
- Dynamics-Claw 与 12-04 晚那份 RePin（物体挪动后 8/9 个模型掉 13–34 分）是同一问题的两端；「答案必须引用工具返回的记录」与 11-25 那份 Caper、12-03 那份 Green CI 同一类。
- PROPS 完整表另有：Qwen3.8-Max + Qwen-Edit 60.9 / 88.7；Gemini-3.1-Pro + Qwen-Edit 60.2 / 88.4；Kimi-K3（不看图）+ Qwen-Edit 42.2 / 86.9；Qwen-Image-2.1（全集）2.2（约 11% 的边保住外观）。开放 planner 只在 60.4% 的边把证据帧交给编辑器。区间为对源视频的 95% cluster bootstrap，全集 Overall 约 ±3。
- PROPS 测试时干预：只给上一帧或只给脚本，Overall 0.4% / 0.1% 而 Exec 仍 86–89%；打乱顺序 17.2%。Nano Banana 2 Recall-Start 62.7% → Resist-Stale 29.3%。人工复核 240 个判定，Cohen's κ 0.68；五个系统人工与裁判排名 Spearman 0.80；Qwen3.8-27B 与 Gemma-4 给 16 个系统排序 Kendall τ = 0.97。整条历史打分时 Gemma-4 只在 57.7% 的边偏向匹配历史。
- PROPS-Train：Resist-Stale +49.2、Reuse-Replaced +46.7；三种数据顺序重跑均值 49.1、标准差 1.6；训练数据每步由 Qwen3.8 验证，评分用 Gemma-4，训练损失里没有裁判分；训练集与基准无共享源视频组。Reuse 类的复制与只读脚本两个捷径不都接近零（论文表 1 自注）。换 Qwen3.8 当裁判后 SenseNova + PROPS-Train 从 49.4% 掉到 44.3%。
- PROPS 的双胞胎配对与 11-27 那份 Vernier 的「旁观者翻转」、09-15 那份 ModaLens 的换图探针、11-26 晚那份 Speak When You See It 的换视频探针同一类；「记得开场、记不住替换」与 11-29 晚那份 Residual Guidance 的 context inertia、12-04 晚那份 RePin 同一形状。SAM1K 与 12-04 晚那份「记忆写时压缩 → 读时决定」同一条线。
- 其他数字：SniffTrace 比最好的逐题模型高 12.1 分；Radio2Map 分布内 / 留出城市 / 新城市 41% / 46% / 35%（最强专用网络 11% / 33% / 14%），基准 50 个城市、39 个只用于测试；LoongForge 训练吞吐 1.47–4.38×、评测 4.1–23.2×；XSP 的 AdaLN 低秩近似砍 98.2% 参数、动态规划定 FFN 异构结构、局部最小二乘重建权重；ScaleTok 增加填充的文本位置在受限预算下改善重建、在线性预算下变差，作者读作「像 register」；Caesura 首码本验证损失低 0.19 nats、UTMOS 高 0.9，对方说话人的那一轮几乎没被用上；电池贸易 17 个 HS 六位码、157,608 条年度流、452,298 条月度记录、AUROC 0.9096 / 0.9238、持续率 88.73%、地区用 NA-1 / E-1 这样的代号；Werracle 前向 gas 226,363 → 16,993（−92.49%）、SVR 捕获 75.0–85.7%、以太坊 L1 仍以公开竞价为主、13 条核心 Lean 4 定理（0 sorry）。

#### 落盘核验（照抄 `scripts/hf_digest_verify.py` 输出）

```
① ids cited 21 not in window []   [checked 12-06 08:06 UTC vs snapshot ~/fetch-cache/hf65 (5 buckets, mtime 12-06 07:58–12-06 07:58 UTC)]
② References label↔title mismatches 5   （SAM1K / RegiSteer / SdLIP / XSP / Caesura：刻意用的方法名短 label）
③ figs referenced 2 unresolved [] unreferenced []
④ table rows 21 upvote mismatches []
⑤ 正文引用 21 个 id、不在 references.bib 里 0 []
```

入库 21/21（3142 → 3163，逐 id 后台跑、每次一个 id，0 次 OpenAlex fallback，无重试）。

</details>
