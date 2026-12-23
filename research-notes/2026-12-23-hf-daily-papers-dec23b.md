# HF 每日论文 · 12 月 23 日下午：特征上采样不该靠重建损失学，机器人 agent 的自我改进只在强模型上可迁移

> 本份覆盖 12-23（周三）白天新进入 Hugging Face Daily Papers 的 17 篇论文。同日早上那份见 [[2026-12-23-hf-daily-papers-dec23]]。

## 今天看什么

- **视觉特征上采样，直接教「该从哪些低分辨率位置取值」比教「输出长什么样」好得多。** [RwR](https://huggingface.co/papers/2612.36271)（成均馆大学）用高低分辨率特征的相似度当训练目标，不用任何重建损失。一个上采样器套到 8 个没见过的视觉骨干上，VOC 分割平均提升 8.9 分，此前最好是 4.1 分。**最值得读。**
- **机器人 agent 靠练习自我改进，能不能迁移到新场景，主要看底座模型。** [RUA-Arena](https://huggingface.co/papers/2612.37516) 用同一套协议比较 6 种自我改进框架、3 个底座模型。强底座上最好的框架在新环境成功率 68.9%，不练习的基线只有 13.3%；最弱底座上所有框架都不超过 2.2%。
- **给 LLM 多写约 95 个字的背景，比让它「一步步思考」更能提高决策建议质量。** [Context, Not Craft](https://huggingface.co/papers/2612.36623) 让 3 个前沿模型回答 20 个管理决策场景，共 1,080 条建议，盲评打分。补背景提升 0.77 分（满分 5），思维链提示只提升 0.44 分。
- **世界动作模型（同时预测未来视频和机器人动作的模型）里，视频损失在简单基准上看不出用处，换难基准就是生死线。** [WAMology](https://huggingface.co/papers/2612.29375)（NVIDIA）训了 200 多个策略、跑了 300 多万次闭环试验。去掉视频损失后 LIBERO 几乎不变，RoboLab 成功率从 38% 掉到 3%。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [RwR](https://huggingface.co/papers/2612.36271) | 用高低分辨率特征相似度直接监督上采样核，跨骨干迁移大幅变好 | 25 |
| 2 | [Whole-Body Coordination in Mobile Manipulation](https://huggingface.co/papers/2612.37522) | 移动操作机器人「身体和手臂怎么配合」的综述 | 16 |
| 3 | [Camsistency](https://huggingface.co/papers/2612.37715) | 免训练让多条新相机轨迹重渲染的视频彼此一致 | 4 |
| 4 | [Close encounters](https://huggingface.co/papers/2612.37736) | 两个虚拟人去中心化 RL 学会有身体接触的协作 | 3 |
| 5 | [VoxWM](https://huggingface.co/papers/2612.37697) | 用显式全局体素地图当世界模型的唯一状态，长时回访不漂移 | 3 |
| 6 | [RUA-Arena](https://huggingface.co/papers/2612.37516) | 机器人 agent 自我改进框架的统一迁移评测 | 3 |
| 7 | [Context, Not Craft](https://huggingface.co/papers/2612.36623) | 管理决策场景中，补背景信息比提示技巧更有用 | 3 |
| 8 | [A Gated MLP Is a Mixture of Rank-1 Experts](https://huggingface.co/papers/2612.23584) | 证明门控 MLP 等价于 m 个秩 1 专家的 MoE | 3 |
| 9 | [MedTrace](https://huggingface.co/papers/2612.36561) | 医学影像推理按步骤核对标注给奖励，而不只看最终答案 | 2 |
| 10 | [NeuraTensor](https://huggingface.co/papers/2612.36984) | 脉冲神经元接状态空间层，差距主要来自训练方式而非二值接口 | 1 |
| 11 | [THIRD-ARC](https://huggingface.co/papers/2612.30616) | 检查 LLM agent 在未知规则游戏里「看漏了什么」 | 1 |
| 12 | [When Shared Inputs Prevent Heavy Tails…](https://huggingface.co/papers/2612.30107) | 候选模型在同一批输入上评测，选模型的最优速率明显更快 | 1 |
| 13 | [WAMology](https://huggingface.co/papers/2612.29375) | 世界动作模型的设计选择大规模对照实验 | 1 |
| 14 | [SAFARI](https://huggingface.co/papers/2612.18237) | 零样本找物导航时按功能区域回头细看 | 1 |
| 15 | [Plans, Not Positions（DiSC）](https://huggingface.co/papers/2612.34680) | 按推理步骤而不是按位置切分的离散文本隐变量 | 0 |
| 16 | [ZipSRAdamW](https://huggingface.co/papers/2612.32866) | 去掉 FP32 主权重副本的 4-bit AdamW 优化器 | 0 |
| 17 | [Count the Books, Not the Words](https://huggingface.co/papers/2612.25545) | PDE 代理模型的数据单位是算例，不是网格点 | 0 |

## 精读 1：特征上采样不用重建损失（RwR，成均馆大学，25▲）

**一句话**：RwR 用「高分辨率特征和低分辨率特征之间的相似度」直接监督上采样器的聚合核，完全不用重建损失。结果是一个上采样器能套到各种视觉骨干上，在没见过的骨干上提升尤其大。

**它要解决什么问题**：DINO、SigLIP 这类视觉基础模型（VFM）输出的特征图很粗。224×224 的图片，patch-16 的模型只给 14×14 个特征。做分割、深度估计这类逐像素任务，需要把特征放大到原图分辨率。

「通用上采样器」希望训一次、套到任何骨干上用。做法是从 RGB 图片预测一个聚合核 A，再用 A 对低分辨率特征加权求和得到高分辨率特征。特征本身不做任何变换，所以**核是唯一学到的东西**。

以往方法都用重建损失训这个核：让输出接近真实的高分辨率特征。作者指出这只是间接监督。相邻几个低分辨率特征很像时，怎么分配权重输出都差不多，损失给不出有用信号。于是核会走捷径：要么只取最近的几个位置，要么取颜色相近的位置，经常越过物体边界。

**怎么做的**：

- **先找一个「理想的核」**：训练时本来就有同一张图的高、低分辨率特征。对每个高分辨率位置，算它和所有低分辨率位置的余弦相似度，再做 softmax（温度 0.1）。作者称之为 oracle kernel（「先知核」，因为它偷看了推理时拿不到的高分辨率特征）。
- **验证这个核值得学**：用 DINOv3-L 算出的先知核，直接去聚合其他骨干的低分辨率特征，不做任何训练。结果已经超过所有已有的通用上采样器（见下图）。这说明「从哪里取值」的规则可以跨骨干通用。
- **训练只做一件事**：让预测器从 RGB 图片预测的核，逐行用 KL 散度去拟合先知核。没有任何输出层面的损失。推理时不需要高分辨率特征，也不需要先知核。
- 架构沿用此前最强的 PixelUp，并删掉了直接监督核以后用不上的模块。训练数据和步数（SA-1B/COCO，5 万步）与 PixelUp 一致。

![图 1：RwR 训练流程](2026-12-23-hf-daily-papers-dec23b/rwr-overview.png)

**这张图看什么**：预测器只看 RGB 图片，输出的核去聚合任意骨干的低分辨率特征。训练时这个核去对齐由高低分辨率特征关系算出的目标核（右侧），整个过程没有重建损失。

![图 2：先知核与已有上采样器对比（论文 Figure 3）](2026-12-23-hf-daily-papers-dec23b/rwr-oracle-vs-learned.png)

**这张图看什么**：纵轴是 4 个骨干上 VOC 分割的平均 mIoU。红线是不训练、直接用 DINOv3-L 先知核，在多数温度下高于 PixelUp、AnyUp、NAF。蓝色星线是 RwR，几乎和先知核的最好点一样高，而它推理时并没有高分辨率特征。灰色虚线是传统插值的水平。

**结果**：

| 设置（VOC 分割 mIoU，8 个没见过的骨干平均） | 平均 | 比双线性插值多 |
|---|---|---|
| 双线性插值 | 71.7 | 0 |
| AnyUp | 75.1 | +3.4 |
| PixelUp（此前最好） | 75.8 | +4.1 |
| RwR | 80.6 | +8.9 |
| 单看 Swin-B（监督训练骨干）：RwR，PixelUp 为 64.1 | 73.3 | +15.7 |

- 这 8 个骨干包括 DINOv2、SigLIP2、DeiT-III、Swin、ConvNeXt 等，训练时都没见过。RwR 在每一个上都是第一。
- 收益越到「不像 DINO」的骨干越大。在训练同族的 DINOv3-B 上，RwR 只比 PixelUp 高 0.1 分；在 Swin-B、ConvNeXt-B 上高约 9 分。作者另外测了 DINOv3-L 的相似关系和各骨干的吻合度，SigLIP2 只有 0.35，Swin、ConvNeXt 也只有 0.5–0.6，说明迁移并不依赖骨干之间本来就像。
- 伪装目标分割（COD10K，目标和背景颜色纹理接近）上，没见过骨干的平均前景 IoU 从 PixelUp 的 80.1 到 82.0。细结构分割（DIS5K）从 69.2 到 72.0。这两类任务正好是「按颜色取值」最容易出错的地方。
- 深度估计（NYUv2 δ1）没见过骨干平均从 PixelUp 的 82.9 到 84.8。
- 作者还做了一个干净的对照：保持 PixelUp 架构不变，只把重建损失换成 RwR 损失，再在两个核之间插值。准确率随核逐步变成 RwR 而稳定上升，没见过骨干上最多涨约 10 分。把 PixelUp 的核简单调温度或往均匀分布正则，都复现不出这个提升。

**要打折扣的地方**：

- 先知核来自 DINOv3-L 一个模型。如果某个任务需要的「语义相近」和 DINO 的定义不同，这个目标可能反而误导。论文在图文骨干上效果仍好，但没有测医学、遥感这类分布差别大的图像。
- 主要指标是线性探针下的分割和深度。探针能部分弥补上采样器的差距，作者用「共享探针」和不训探针的开放词表分割做了补充，但没测完整的下游模型微调。
- 作者自己写明方法上不新：相似度监督早有先例（如 CLIP-DINOiser）。贡献在于指出「通用上采样器该监督的是核本身」。

**对我们有什么用**：

- 做多模态文档或图表理解时，如果需要比 ViT patch 更细的定位（表格单元、小字、图例），这类即插即用上采样器值得一试。RwR 的好处是换骨干不用重训。
- 更通用的启发：**如果模型里只有一个部件在学，就直接监督这个部件**。输出层面的损失会给它留出走捷径的空间。这和我们评 agent 时「只看最终答案会掩盖过程错误」是同一个道理。
- 论文发现「关系对齐度」比重建误差更能预测下游准确率。挑上采样器或做特征蒸馏时，可以把它当成便宜的离线指标。

## 精读 2：机器人 agent 的自我改进能不能带到新环境（RUA-Arena，3▲）

**一句话**：RUA-Arena 用「先练习、再冻结、再换环境测」的统一协议，比较 6 种机器人 agent 自我改进框架。强底座模型上，练过的框架在新环境里成功率最高 68.9%，比不练习的基线高 55 分以上；弱底座上全部失效，而且谁最好取决于底座和时间预算。

**它要解决什么问题**：robot-use agent（机器人使用 agent）是「基础模型 + 软件外壳（harness）」的组合。harness 包括控制循环、感知流程、技能库和记忆。模型权重不动，harness 可以在一次次真实尝试后改写自己的代码、技能和记忆，这叫 harness 层面的递归自我改进（RSI）。

已有的自我改进系统各自在自己的任务、模型和练习预算上报告结果，没法直接比。更关键的是，大家通常在练习的同一批环境上测。这样分不清 agent 是学到了可迁移的能力，还是只记住了练习场景的坐标。

**怎么做的**：

- **两阶段协议**：第一阶段，每个 harness 在开发任务上练习，每个任务族最多 6 次尝试，只告诉它成功或失败。之后把它的代码、技能、提示词和记忆全部算哈希并设为只读。第二阶段，冻结后的 harness 在没见过的实例上每题只跑一次。
- **六种分布变化**：换场景、换物体、换任务规则、改写指令、换机器人型号，以及五种同时变（组合）。单臂任务从 Franka Panda 换到 UR5e，双臂从 Dual ARX X5 换到 Dual I2RT YAM。
- **防作弊**：只给 RGB 图像和本体感知，不给深度和仿真器内部状态。每个 harness 在隔离沙箱里跑。成功由最终状态规则加轨迹物理合理性检查判定，后者否掉了 7.6% 表面上成功的结果。
- **计时打分**：除成功率外，还算 AT-SR（成功按耗时线性打折，600 秒归零）。因为真机部署时慢本身就是成本。
- 规模：30 个任务族、539 个验证过的实例、3 个底座模型（Gemini 4 Neon、GPT-6.3 Astra、GPT-6-Luna），共 4,410 个评测回合。

![图 3：RUA-Arena 总览（论文 Figure 1）](2026-12-23-hf-daily-papers-dec23b/rua-arena-overview.png)

**这张图看什么**：左上是同一个双臂端托盘任务在开发环境和五种变化下的样子。中间一排是流程：固定底座 → 7 个 harness → 练习 → 冻结（SHA-256 只读）→ 在 6 类新环境零样本测。右侧散点是 GPT-6.3 Astra 上「新环境成功率 vs 每回合耗时」：EmbodiedEvo 成功率最高但更慢，RPent 稍低却快得多，RoboRSI 每回合 10 分钟以上。

**结果**：

| 底座模型 | 不练习基线（新环境成功率） | 最好的 harness | 最差的 harness |
|---|---|---|---|
| GPT-6.3 Astra | 13.3% | EmbodiedEvo 68.9%（RPent 67.2%） | SEEK 20.6% |
| Gemini 4 Neon | 24.4% | ENPIRE 48.3% | SEEK 12.8%（低于基线） |
| GPT-6-Luna | 1.7% | EmbodiedEvo 2.2% | 多个为 0% |
| Astra 上按耗时打分（AT-SR） | 10.9 | RPent 46.5（EmbodiedEvo 42.3） | RoboRSI 8.5（低于基线） |

- **练习的收益是真的，但只在强底座上**。Astra 上两个领先 harness 在新环境里保留了约 90% 的开发集成功率，说明学到的大部分东西不绑定练习场景。Luna 上谁都练不出来。
- **排名换个底座就变**。Gemini 4 Neon 上 EmbodiedEvo 写出的技能长度约为 Astra 上的 4 倍，开始硬编码工作台坐标；带回归检查的 ENPIRE 在两个底座上都稳。
- **算时间后排名再变**。RPent 平均比 EmbodiedEvo 快约一分钟，3 分钟内解决的回合数是后者两倍多。RoboRSI 反思太重，按时间打分比不练习的基线还低。
- **换场景、换机器人影响小，换物体、换规则影响大**。练习存下来的多是物体相关的抓取几何和目标相关的流程，这两类一变就失效；五种同时变时最难。
- 消融（Astra，6 个任务族）：不练习的 EmbodiedEvo（K=0）已经明显好于裸模型，说明一部分优势来自框架本身。练 6 次再涨约 17 分到 61.1%，练 10 次不再涨。**如果测试时不冻结、或允许每题试 3 次，成功率会虚高 17–19 分。**

**要打折扣的地方**：

- 全在仿真里，只有桌面操作，两对机器人型号，没有真机和移动底盘。
- 每个任务族在每种条件下只测一个标准实例，每格 30 个回合。作者自己承认 RPent 与 EmbodiedEvo 的排名反转只是「提示性的」。
- 底座模型是三个闭源模型的特定版本，「能力门槛」到底在哪里，三个点画不出曲线。

**对我们有什么用**：

- 评任何会自我改写的 agent（不只是机器人），都应照搬「练习 → 冻结 → 换分布测」这套协议。论文量出来，不冻结或允许重试会让结果虚高十几到二十分。
- harness 的选择要按底座模型分别评，不能一次排名到处用。换底座模型时，原来最好的 harness 可能不再最好。
- 成功率和耗时要一起报。反思很重的配置在只看成功率时很好看，按部署时间打分后可能比什么都不做还差。

## 其余论文

### 机器人与具身

- **[Whole-Body Coordination in Mobile Manipulation](https://huggingface.co/papers/2612.37522)**（武汉大学等，16▲）：移动操作机器人的综述，按「身体和手臂怎么分工」组织，而不是按机器人形态或学习方法。作者把规划、执行、控制三种功能和具体执行它们的模块分开讨论。控制器负责的越多，策略要学的就越少，可能只需要输出手的目标位置。
- **[WAMology](https://huggingface.co/papers/2612.29375)**（NVIDIA）：世界动作模型的大规模对照实验，训了 200 多个策略、跑了 300 多万次闭环试验。视频损失在 LIBERO 上可有可无，在 RoboLab 上去掉后成功率 38%→3%。视频预训练在数据少、视觉扰动大时最重要，数据多了作用变小。视频与动作的耦合架构几乎不影响成功率，只影响计算成本。
- **[Close encounters](https://huggingface.co/papers/2612.37736)**（巴黎综合理工）：两个只有局部第一人称观测的虚拟人，用同一个策略学会需要身体接触的协作。关键是一个从单人动作数据学来的共享动作隐空间，用它合成双人示范再引导在线 RL。两点接触任务成功率从 40% 到 82%，四点接触从 20% 到 69%。
- **[SAFARI](https://huggingface.co/papers/2612.18237)**：零样本找物导航。把功能相关的物体归成区域（比如厨台附近），由 VLM 判断目标可能在哪类区域，并允许回头靠近细看。在 HM3D 的三个版本上 SPL（按路径长度加权的成功率）都是最高。

### 视频与 3D 世界

- **[Camsistency](https://huggingface.co/papers/2612.37715)**：相机可控的视频扩散模型沿多条新轨迹重渲染同一段视频时，各视角在原视频看不到的区域会互相矛盾。作者发现冻结模型的注意力已经能区分「看得到」和「看不到」的区域。只对看不到的部分做跨视角注意力路由，免训练让这些区域的匹配像素比例最多提高 2.8 倍。
- **[VoxWM](https://huggingface.co/papers/2612.37697)**（清华）：世界模型把所有状态存在一张无边界的显式体素地图里，生成、物理演化、渲染三个神经模块只通过读写体素交流。长时间离开再回来时，画面差异（LPIPS）降低 76%–81%；用户编辑在长时间离开后 100% 保留。

### LLM 使用、结构与训练

- **[Context, Not Craft](https://huggingface.co/papers/2612.36623)**（布拉格经济大学，单作者）：3 个前沿模型 × 20 个专家验证的运营决策场景 × 3 种角色设定 × 2 档背景信息 × 3 种提示技巧，共 1,080 条建议，按决策流程质量盲评（0–5 分）。场景之间的差异解释了 28% 的方差，所有提示和模型选择加起来只有 17%。「详细背景 + 普通指令」得 3.09 分，高于「简略背景 + 一步步推理」的 2.79 分。
- **[A Gated MLP Is a Mixture of Rank-1 Experts](https://huggingface.co/papers/2612.23584)**（单作者）：一个纯理论结论。宽度为 m 的门控 MLP（如 SwiGLU）在函数上等价于 m 个秩 1 专家的 MoE，路由用的就是原来的门控函数；反过来，专家为门控 MLP 的 MoE 也能写成一个更宽的门控 MLP 加路由。作者的结论是，两者的区别只是「每个专家多复杂、门控多稀疏」的设计选择。
- **[Plans, Not Positions（DiSC）](https://huggingface.co/papers/2612.34680)**：「概念模型」先写一个压缩隐变量决定答案内容，再解码成文本。DiSC 给每个答案一个离散总体码、每个推理步骤一个小码。在小学数学推导上，码按步骤切能还原 47.9% 的答案，按固定位置切只有 17.2%。改一个步骤码只改写对应那一步。但从提示直接生成码仍落后于自回归模型。
- **[NeuraTensor](https://huggingface.co/papers/2612.36984)**（单作者）：脉冲神经元层的二值输出喂给选择性状态空间层。原版在 Tiny Shakespeare 上比同规模 Transformer 差（2.65 vs 2.47 bits/byte）。84 个变体实验发现，差距主要来自替代梯度太窄、神经元初始衰减都一样；改掉这两点后反超 Transformer。
- **[ZipSRAdamW](https://huggingface.co/papers/2612.32866)**（单作者）：4-bit AdamW 优化器，对二维权重去掉 FP32 主权重副本，改用 BF16 随机舍入；嵌入和归一化层仍保留 FP32。每参数常驻显存降到约 3.1–3.7 字节，24 GB 显卡能训 3.48B 模型。
- **[When Shared Inputs Prevent Heavy Tails…](https://huggingface.co/papers/2612.30107)**（单作者）：按尾部平均损失（Expected Shortfall）选模型时，若所有候选在同一批输入上评测，最优误差速率是 log K/n；各自独立抽样评测则严格更慢。对做模型选型的启示是：**评测集要共享，不要每个模型各抽各的。**
- **[Count the Books, Not the Words](https://huggingface.co/papers/2612.25545)**（NVIDIA）：PDE 代理模型（用神经网络替代流体仿真）套 Chinchilla 规律会算错。把网格点当 token 会高估数据量，真正的数据单位是「算例」。加宽度在约 3,800 万参数后就不再有效，加深度（12 层→48 层）能降误差 7%–9%。

### 医学与 agent 诊断

- **[MedTrace](https://huggingface.co/papers/2612.36561)**（MBZUAI）：医学影像推理模型（基于 Qwen3.5，4B 和 9B）的 RL 不只看最终答案。它把回答拆成「检查 → 每张图的发现 → 结论」几步，逐步对照已有影像标注给奖励，并且只奖励得分的那一步。为此把分散的标注统一成步骤级参考答案。
- **[THIRD-ARC](https://huggingface.co/papers/2612.30616)**（Third Intelligence）：检查 LLM agent 在 ARC-AGI-3（规则、操作和目标都未知的互动游戏）里「看到了什么」。系统自动标出屏幕变化，再让 LLM 裁判对照 agent 写下的报告，找出漏报、描述错误和无依据的说法。从同一状态重跑、只补一句被漏掉的变化，Qwen3.8-Max 和 Opus5 的关卡进度都提高了。

## 本期观察

**「直接监督中间量」在两个完全不同的领域同时出现。** RwR 不再只看上采样的输出，而是直接告诉核该从哪里取值。MedTrace 不再只看诊断结论，而是逐步核对每一步发现。两者的理由一样：只监督最终结果时，模型可以用捷径凑出对的输出，中间却是错的。RwR 的对照实验把这一点量化得最清楚：同一架构，只换损失，没见过的骨干上最多涨约 10 分。

**评 agent 的协议本身决定了结论。** RUA-Arena 量出，不冻结、允许重试会让成功率虚高 17–19 分；按耗时打分会让排名反转。THIRD-ARC 则把评测对象从「过没过关」挪到「agent 有没有如实报告看到的东西」。Context, Not Craft 的方差分解是另一面：场景本身解释的方差比所有提示和模型选择加起来还多。比较方法之前，先要确认差异不是被评测设置放大或掩盖的。

**机器人方向在从「哪个模型更强」转向「系统各部分怎么分工」。** 移动操作综述讨论规划、执行、控制由谁负责。WAMology 拆开世界动作模型的三个组件逐个测。RUA-Arena 把模型固定，只比外壳。三篇的共同点是：同一个底座模型，换一种分工方式，结果可以差几十分。

## 留给后续的问题

- RwR 的先知核来自 DINOv3-L。换成文档、图表这类非自然图像时，DINO 的「语义相近」还靠得住吗？
- RUA-Arena 的「冻结后再测」协议，搬到会自改的软件工程 agent 上，虚高会有多大？
- Context, Not Craft 只测了没有标准答案的管理决策。在有标准答案的金融分析任务上，「补背景胜过提示技巧」是否仍成立？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.36271](https://huggingface.co/papers/2612.36271) | RwR: Reconstructing High-Resolution Features without Reconstruction Loss |
| [2612.37522](https://huggingface.co/papers/2612.37522) | Whole-Body Coordination in Mobile Manipulation: When, How, and to What End? |
| [2612.37715](https://huggingface.co/papers/2612.37715) | Camsistency: Consistent Multi-Trajectory Video Re-Rendering via Training-Free Attention Routing |
| [2612.23584](https://huggingface.co/papers/2612.23584) | A Gated MLP Is a Mixture of Rank-1 Experts |
| [2612.37697](https://huggingface.co/papers/2612.37697) | VoxWM: A Self-Evolving Voxel World Model |
| [2612.36623](https://huggingface.co/papers/2612.36623) | Context, Not Craft: Situational Context Outweighs Prompting Techniques in LLM Decision Support |
| [2612.37736](https://huggingface.co/papers/2612.37736) | Close encounters: decentralized multi-agent policy learning for contact-rich embodied interaction |
| [2612.37516](https://huggingface.co/papers/2612.37516) | RUA-Arena: Benchmarking Recursive Self-Improvement for Robot-Use Agents |
| [2612.36561](https://huggingface.co/papers/2612.36561) | MedTrace: Step-Verifiable Data and Reinforcement Learning for Medical Image Reasoning |
| [2612.29375](https://huggingface.co/papers/2612.29375) | WAMology: What Matters in World Action Modeling |
| [2612.18237](https://huggingface.co/papers/2612.18237) | SAFARI: Target-Adaptive Search over Functional Regions for Zero-Shot Object Navigation |
| [2612.36984](https://huggingface.co/papers/2612.36984) | NeuraTensor: Binary Spikes as the Input of a Selective State-Space Layer, and the Cost of a Narrow Surrogate Gradient |
| [2612.30107](https://huggingface.co/papers/2612.30107) | When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation |
| [2612.30616](https://huggingface.co/papers/2612.30616) | THIRD-ARC: Diagnosing Perceptual Bottlenecks of LLM Agents in Interactive Games with Unknown Rules |
| [2612.32866](https://huggingface.co/papers/2612.32866) | ZipSRAdamW: Masterless 4-Bit AdamW via Emb32/LN32 Protection, Zero-Division Preconditioner-Space Stochastic Rounding, and Single-Pass Fused Triton Kernels |
| [2612.25545](https://huggingface.co/papers/2612.25545) | Count the Books, Not the Words: Scaling Laws for Neural PDE Surrogates in Physics |
| [2612.34680](https://huggingface.co/papers/2612.34680) | Plans, Not Positions: Discrete Step Codes as Compact, Editable Text Latents |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-23 17:42 UTC（`date -u`，周三）；`runlog check` 输出 `RUNLOG OK`，窗口 7 天内无漏跑。当日早班 `2026-12-23-hf-daily-papers-dec23.md`（快照 `hf99`，07:57 UTC）已存在，本份为当日第二份，后缀 `b`。
- 抓取目录 `hf100/`（先在 `/tmp/hf100`，结束后 `cp -a` 到 `~/fetch-cache/hf100`）。读取 17:42 UTC，取 12-11、12-14…12-24 共 12 个桶。

#### 桶读数

| 桶 | hf99 | hf100（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21 | 36 | 36 | 0 | 0 |
| 12-22 | 55 | 54 | 0 | 1（Sandswap） |
| 12-23 | 33 | 49 | 17 | 1（Concentrated Gradients Amplify Forgetting） |
| 12-24 | 非列表 | 非列表（错误对象：`"date" must be less than or equal to "2026-12-23T00:00:00.000Z"`） | — | — |

消失的 2 篇在新快照任何桶里都找不到（不是跨桶移动）；两篇都已在当日早班那份里写过，本份不再处理；为不触发核验 ①，这里只写标题不写 id。

#### 抓取前的预测（`hf100/PREDICTION.txt`，与抓取同一条命令、先于 `curl` 写入；文件里写的「17:43」时间戳有误，实际写入约 17:42 UTC，缓存只读未改）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-23 桶 | +12，[+5,+20]；消失 0–2 | +17；消失 1 | 成立 |
| 12-22 桶 | +0–3；消失 0–1 | +0；消失 1 | 成立 |
| 12-21 及更早 | +0–1 | +0 | 成立 |
| 12-24 桶 | 非列表 | 非列表 | 成立 |
| A | 点 13，[5,24] | 17 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf99` 新出现的 id | 17（全部在 12-23 桶） |
| B | 这 17 篇中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 17 |

- 精读全文：2612.36271、2612.37516 的 `huggingface.co/papers/{ID}.md` 都是真全文（123,041 / 83,199 字节，不是 52,630 字节外壳）。RwR 的表 1、表 2、表 10 在 md 里缺数字，改从 arXiv HTML 的 `S3.T1`、`S4.T2`、`S4.T10` 抽取（保留 MathML `alttext`）。RUA-Arena 表 2 在 md 中完整。
- 配图：RwR 取 HTML `<img src>` 的 `2612.36271v1/figure2.png`（Figure 2）和 `2612.36271v1/figure3.svg`（Figure 3，cairosvg 转 1600 px 宽 PNG）；RUA-Arena 取 `2612.37516v1/fig1_teaser.png`（Figure 1）。另下载过 `fig2_protocol.png`，未使用、未放入笔记目录。
- 精读 1 结果表的「Swin-B」行增益是相对双线性插值（57.56→73.25）。
- 同源聚合：WAMology 与 Count the Books 同为 NVIDIA，作者不重叠，按两个信号计。Whole-Body Coordination 与 RUA-Arena 都讨论 robot-use agent，作者不重叠。
- 机构标注只用 HF 的 organization 字段与论文署名；MedTrace 摘要在 API 中被截断，正文只写了截断前的方法描述，不写结果数字。

---

**落盘核验（照抄脚本输出）**：

```
① ids cited 17 not in window []   [checked 12-23 17:50 UTC vs snapshot ~/fetch-cache/hf100 (12 buckets, mtime 12-23 17:42–12-23 17:42 UTC)]
② References label↔title mismatches 0
③ figs referenced 3 unresolved [] unreferenced []
④ table rows 17 upvote mismatches []   [vs snapshot ~/fetch-cache/hf100 (12 buckets, mtime 12-23 17:42–12-23 17:42 UTC)]
⑤ 正文引用 17 个 id、不在 references.bib 里 0 []
```

首次核验（17:45 UTC）①–④ 通过；⑤ 报 11 个未入库（入库尚在进行），入库完成后为 0。写入运行记录后再核验，① 报 2 个窗口外 id（就是上表两篇消失论文的 id），改为只写标题后复核五项全过（输出同上）。

入库明细：17/17 OK，均首次成功，0 次重试。文献库 3873→3890 条；`bib_index.py` 重建索引（3890 entries across 11 topics, 321 uncategorized）。

</details>
