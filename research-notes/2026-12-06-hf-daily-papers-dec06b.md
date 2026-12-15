# HF 每日论文 · 12 月 6 日下午：百度地图的车道更新系统，增益来自「约束 + 上一帧状态」而不是更大的模型

> 本份是 12-06（周日）晚班。周末没有新论文进榜，所以把 12-02 ~ 12-04 剩下的 20 篇全部写完，以 3D 重建和视频生成为主。同日早班见 [[2026-12-06-hf-daily-papers-dec02-dec06]]。

## 今天看什么

- **一个真在生产里跑的多模态系统，账算得很清楚。** [RoadState](https://huggingface.co/papers/2611.10746) 是百度地图自 2025 年 3 月起在 360 多个城市用来更新车道级地图的 VLM 系统。把模型从 4B 换成 8B 只多 2 分；加上「上一帧的车道状态」多 12.5 分，加上地理推理链多 5.6 分。审核员每天能看的图多了 44%。**最值得读。**
- **在音视频里删掉一个物体，世界会跟着变。** [GRAVITY](https://huggingface.co/papers/2612.00215) 删掉挡路的物体后，生成「球继续滚、落进碗里、发出陶瓷声」。它的结果表里有一行「什么都不改」，这一行在大多数指标上打败了除 GRAVITY 之外的所有方法。
- **自回归状态里的早期错误怎么办**，这批有三种对策：Stable3R 回头修历史缓存，RoadState 每 5 帧重置并让人兜底，Complete3D 只在没观测到的区域放开先验。
- 其余 18 篇以 3D 重建、视频生成为主，只读了摘要。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [STLoD-GS](https://huggingface.co/papers/2612.03230) | 4D 高斯在渲染时按需加细节，放大慢放不露馅 | 10 |
| 2 | [DriveRender](https://huggingface.co/papers/2611.40556) | 用点云几何约束驾驶场景生成式渲染，减少去噪步数 | 9 |
| 3 | [Stable3R](https://huggingface.co/papers/2611.41722) | 流式 3D 重建时回头修早期帧的缓存 | 8 |
| 4 | [GRAVITY](https://huggingface.co/papers/2612.00215) | 删掉物体后生成物理一致的画面和声音 | 7 |
| 5 | [Rattan](https://huggingface.co/papers/2611.36991) | 用离散 flow 直接「长」出三角网格 | 5 |
| 6 | [RAD](https://huggingface.co/papers/2611.38485) | 把语义表示当成扩散过程里的隐变量 | 3 |
| 7 | [DDMD-V](https://huggingface.co/papers/2612.06298) | 把离散扩散视频模型蒸馏成一步生成 | 3 |
| 8 | [双摄多参照手机超分](https://huggingface.co/papers/2611.41664) | 用多张长焦图给广角图做超分 | 2 |
| 9 | [cosmicjellyfish](https://huggingface.co/papers/2611.38546) | 宇宙学巡天预测软件包，两条计算路线互相验证 | 2 |
| 10 | [Stereo Geometry Transformer](https://huggingface.co/papers/2612.01501) | 全分辨率双目深度匹配怎么扩大规模 | 2 |
| 11 | [Spectral World Renderer](https://huggingface.co/papers/2610.19520) | 高光谱 3D 重建与材质分解一体化 | 2 |
| 12 | [PerturbGS](https://huggingface.co/papers/2611.39362) | 用相机扰动找出并删掉几何不一致的点 | 2 |
| 13 | [遮挡视频的运动扩散自监督](https://huggingface.co/papers/2612.03722) | 人被遮挡时，用视频里可见的部分做测试时自监督 | 2 |
| 14 | [Complete3D](https://huggingface.co/papers/2612.03578) | 3D 场景重建和补全合成一个模型 | 2 |
| 15 | [Contact-WAM](https://huggingface.co/papers/2612.01086) | 同时预测画面、几何、触觉和动作的机器人模型 | 1 |
| 16 | [RoadState](https://huggingface.co/papers/2611.10746) | 百度地图用 VLM 从众包图像更新车道级地图 | 1 |
| 17 | [CoRest](https://huggingface.co/papers/2612.02445) | 借助几何对应的多视角图像修复 | 1 |
| 18 | [PhysGenHOI](https://huggingface.co/papers/2612.02329) | 先在仿真里验证物理，再生成手物交互视频 | 1 |
| 19 | [D²RO](https://huggingface.co/papers/2612.03383) | 文档阅读顺序拆成局部与全局两种关系 | 1 |
| 20 | [量子负性满足一夫一妻关系](https://huggingface.co/papers/2611.40361) | 证明一个量子纠缠不等式的猜想 | 0 |

## 精读 1：百度地图怎么用 VLM 更新车道级地图（RoadState，百度地图，1▲）

**一句话**：RoadState 用「地理推理链 + 上一帧状态 + 确定性约束检查 + 难例分流」把一个 8B 的视觉语言模型（VLM）接进日更地图流水线。论文的核心结论是：**修结构性错误，领域约束和时间上下文比加大模型有效。**

[RoadState: A Domain-Prior-Enhanced Vision-Language System for Industrial-Grade Lane-Level Map Updating](https://huggingface.co/papers/2611.10746)

**它要解决什么问题**：任务是从众包车辆拍的前视照片里，读出「这条路有几条车道、车在第几道、哪些车道能走」，用来发现地图需要更新的地方。这是离线批处理，不是车载感知，所以对延迟要求宽，但**每帧成本和可审计性是硬约束**。作者把逐帧感知模型接进流水线时撞上四个问题：

| 需求 | 出错的样子 | 对策 |
|---|---|---|
| 结构有效 | 3 车道的路预测出「车在第 4 道」，每个字段单看都合理 | 用有向无环图（DAG）约束的地理推理链 Geo-CoT，再加确定性约束检查 |
| 时间稳定 | 短暂遮挡时车道数来回跳，下游把跳变当成真实道路变化 | 把上一帧的结构化状态喂回模型 |
| 可审计 | 只给最终标签，审核员只能从头看整幅画面 | 输出结构化 JSON + 推理过程 |
| 成本 | 每帧都跑大模型或都人审太贵 | 分流：约 85% 的帧给轻量分类器，约 15% 难例给 8B VLM |

**怎么做的**：

1. 模型是 Qwen3-VL-8B-Thinking 加 LoRA 微调。输入是「上一帧图像、上一帧状态、当前帧图像」。
2. 先按「观察 → 拓扑 → 定位 → 约束」四步写一段 Geo-CoT 推理，再输出 JSON 状态。每 5 帧重置一次，防止早期错误一路传下去。
3. 输出 JSON 再过一道确定性的规则检查。违反约束、置信度低或规则没覆盖的拓扑，送人工审核；审核修正回流成训练数据。

![图：RoadState 部署形态（论文 Fig. 2）](2026-12-06-hf-daily-papers-dec06b/roadstate-system-overview.png)
*这张图看什么：约 85% 的帧走轻量模型、约 15% 走 RoadState-VLM；两路输出同一个 JSON 格式，再过一道与 Geo-CoT 同源的约束检查；违反约束或低置信的送人工审核台，修正后回流成训练数据。*

**结果**（RoadSceneState 测试集，六个维度准确率的平均）：

| 配置 | 平均准确率 | 说明 |
|---|---|---|
| Qwen2.5-VL-7B | 78.22 | 通用模型 |
| 单帧 + Geo-CoT | 81.83 | 不给上一帧状态 |
| 多帧、不写 Geo-CoT | 88.71 | 不写推理链 |
| 完整系统，换 4B 骨干 | 92.10 | 模型变小 |
| **完整系统（8B）** | **94.33** | |

作者自己在 Lessons 一节把账算清了：4B 换 8B 只 +2.2；加上一帧状态 +12.5；加 Geo-CoT +5.6。换一个 Instruct 骨干，Geo-CoT 也带来 +6.5。

生产侧：自 2025 年 3 月部署，覆盖 360 多个城市；审核员每人每天能处理的图从 800 张升到 1,150 张（+43.8%），单图人工成本降 30.4%。

几点解读：

- **延迟由推理 token 决定，不由参数量决定。** 一次两帧状态转移 23.6 秒，其中 18.2 秒在写 Geo-CoT（约 485 个 token）。换 4B 只快到 22.6 秒，准确率却掉 2.2。真正省钱的是 85/15 的分流。作者原话：改进分流标准对成本和质量的影响，和改进 VLM 本身一样大。
- **平均分里有一个几乎不提供信息的维度。** 「障碍可行」这一维所有模型都在 98.6–99.8%，而 Qwen2.5-VL-7B 在 99.83% 准确率时，宏召回只有 66.67，等于全猜多数类。它和其他五维等权平均，抬高了所有模型的分数，也压缩了差距。
- **审核员看到的推理过程，是用答案训练出来的。** Geo-CoT 的训练数据由 GPT-5.2「逆向蒸馏」：老师拿到真值后写一段「为什么会得到这个结果」的推理。学生推理时看不到真值，但它学到的是「给定结论写出像样的理由」。部署时它对错误预测也会写出同样像样的理由。论文没测推理过程和实际输出是否一致，所以审核员提速 43.8%，可能来自「核对更快」，也可能来自「更容易放行」。
- **真正起拦截作用的是约束检查，不是推理过程。** 送人工审核的三个条件都不读推理文本，只读结构化 JSON，模型改不了检查规则。所以即便推理不忠实，「3 车道上车在第 4 道」这类错误仍会被拦下。

**要打折扣的地方**：

- 测试集约 260 个片段（2,341 个片段按 15:1:2 切分），没有种子和置信区间；2 分左右的差别（如 4B 与 8B）不一定稳。
- 基准 RoadSceneBench / RoadSceneState 是作者自己的前作。
- 消融表里的「Logical Override」（去掉后 −2.5）正文没找到明确定义。
- 生产成本 −30% 没有对照期或置信区间，是部署报告式的数字。

**对我们有什么用**：这是「agent / LLM 输出进生产」的一个好模板：结构化输出 + 模型改不动的确定性检查 + 按难度分流 + 人工兜底并回流。也提醒我们：把推理过程当作审计证据之前，要先测它和实际输出是否一致。

## 精读 2：删掉一个物体，画面和声音都要跟着变（GRAVITY，UT Dallas / Aalto / Toronto / Adobe，7▲）

**一句话**：GRAVITY 用仿真生成的「有物体 / 没物体」配对数据训练音视频编辑模型，删掉物体后能生成物理上说得通的后续画面和声音。在仿真测试集节选的六项指标上都排第一，真实视频人评 93% 偏好它。

[GRAVITY: Physically Grounded Audio-Visual Object Removal](https://huggingface.co/papers/2612.00215)

**它要解决什么问题**：删掉画面里一个物体，世界状态就变了：原本被它挡住的球会继续滚，撞到别的材质，发出别的声音。现有视频物体移除方法能处理「删掉手，气球飘起来」，但处理不了**删除导致新的碰撞、以及新碰撞的声音**。

**怎么做的**：

1. 在 Isaac Sim 里把每个场景跑两遍（有 / 无目标物体），用模态合成加 GPU 波动方程求解器生成声音，得到 **IsaacWave：11,391 个场景、49.6 小时的音视频配对**。验证集和测试集的每一对都人工看过、听过。
2. 另外录了 52 对真实配对：同一个台面拍两次，一次有物体、一次拿掉。
3. 模型在 LTX-2.5 上加两个控制分支：视觉 mask 管「哪里变」，音频 mask 管「何时变」。**只用仿真数据训练。**

![图：论文 Fig. 1，真实场景里拿掉金属板后的生成结果](2026-12-06-hf-daily-papers-dec06b/gravity-teaser.png)
*这张图看什么：拿掉金属板后，GRAVITY 生成木球落进碗里并发出陶瓷声；Gemini Omni 拿到相同的编辑描述，生成的球仍按原路线滚动。*

**结果**（IsaacWave 测试集节选；PSNR 越高越好，LPIPS / LSD / DeSync 越低越好，CPRS 是物理合理性、越高越好）：

| 方法 | PSNR | LPIPS | LSD（音频） | CPRS | DeSync |
|---|---|---|---|---|---|
| **什么都不改（原样返回输入）** | 23.89 | 0.102 | 0.94 | 0.253 | 0.20 |
| VOID + MMAudio | 25.15 | 0.190 | 4.73 | 0.491 | 0.37 |
| Gemini Omni Flash | 21.09 | 0.190 | 2.25 | 0.410 | 0.52 |
| InstructAV2AV（在 IsaacWave 上微调） | 25.88 | 0.114 | 2.08 | 0.569 | 0.23 |
| **GRAVITY** | **28.00** | **0.089** | **0.74** | **0.716** | **0.15** |

论文把第一行标为「仅供参考」，没有展开。但它很有信息量：在 LPIPS、LSD、两个 KL、DeSync 五列上，**原样返回输入比 GRAVITY 以外的所有方法都好**，包括在同一数据上微调过的方法。

这有两种读法：

- **多数方法把声音改得比不改更糟。** 删掉一个物体后，大部分声音其实没变；「先改视频、再配音」的管线在音频指标上全面不如什么都不做。
- **这些指标对「改了多少」比对「改对了没有」更敏感。** 只有物体附近、删除之后的那一段该变，任何全局重生成都会被罚。CPRS 是唯一一列「不改」明显垫底的，只有它在测「该变的地方变对了没有」。

真实数据上：两次真实拍摄在删除尚未生效的帧上就有 LSD 0.92 的差异（仿真配对只有 0.07），所以作者改用人评和 VLM 评。人评 8 人、15 对、60 次盲测，GRAVITY 被偏好 93.3%（95% 区间 86.0–98.3）；VLM 裁判总体偏好 95.4%，但在细项上和人不一致。

**要打折扣的地方**：

- 作者在结论里写明，GRAVITY **依赖指令里显式描述的物理后果**（如「球会滚到碗里」），不是自己推断后果。它测的是「按描述生成物理一致的音视频」，不是「预测删除后会发生什么」。
- 人评只有 15 对，偏好方向稳，幅度不能精读。
- 基线里只有三个在 IsaacWave 上微调过，其余是零样本，跨行比较混着「是否见过这类数据」。

**对我们有什么用**：任何「只有局部该变」的生成或编辑评测，都应该先放一行「什么都不做」的基线。agent 评估同理：先问不动手能拿几分。

## 其余论文

以下 18 篇只读了摘要。

**3D / 4D 重建与渲染**

- **STLoD-GS**：4D 高斯泼溅（4DGS）的细节层级被锁死在训练视频的时空分辨率上，放大或慢放就露馅。它改成渲染时按需加密细节，而不是预存多级，避免存储上涨和级间跳变。
- **PerturbGS**（与 STLoD-GS 同组）：用相机扰动暴露几何歧义——训练前找出深度不一致的点并删掉，训练中再用扰动决定哪里加密；稠密视角和稀疏视角都能用。
- **Stable3R**：流式重建里，早期帧的缓存信息少，位姿又锚定在第一帧，早期偏差会不可逆地放大。它让后续观测回头写入历史缓存，并把位姿锚定到一段前缀而不是单帧。
- **DriveRender**：驾驶场景新视角合成。点云投影提供显式几何条件；作者认为几何约束够强，就能大幅减少去噪步数而不掉画质。
- **Stereo Geometry Transformer**：全分辨率双目匹配怎么扩大规模。瓶颈在迭代精化，直接加容量会训崩；换一个简化的损失函数后稳定，ETH3D 零样本误差降 42.3%。
- **Complete3D**：重建和补全合一。区分「已观测表面 / 已观测空区 / 未知区」，有观测的地方严格保留，只在未知区放开先验；并明说「不把不完整扫描当成完整真值」。
- **Spectral World Renderer**：高光谱 3D 重建与材质分解一体化，训练不需要材质标签；基准 SWR-Bench 由一条 coding-agent 流水线按实测反射率生成八个场景。
- **CoRest**：多视角图像修复，训练时借冻结的 VGGT 找跨视角对应，推理时不需要它；修好的视角再作为后续视角的参考。
- **Rattan**：用连续时间马尔可夫链直接生成三角网格：先逐层展开顶点，再渐进插边，不需要把网格序列化。

**视频 / 扩散**

- **DDMD-V**：第一个把均匀离散扩散视频模型蒸馏成一步生成的方法；从 URSA-1.7B 蒸出的学生一次前向生成 49 帧 320×512 视频。
- **RAD**（Stephan Mandt 组）：把语义表示当作隐变量放进去噪过程，现有的表示对齐方法（如 REPA）是它的特例。ImageNet 256 上用 1/70 的训练迭代追平 SiT 训 700 万步的 FID（作者自报）。
- **PhysGenHOI**：生成手物交互视频前，先写一段物理程序在仿真里验证，再拟合手部动作，两者一起作为视频模型的条件——生成之前先过一道不由生成器控制的检查。
- **遮挡视频的运动扩散自监督**：同一段视频里某个肢体此处被遮、别处可见，就在可见处人为遮掉、用原位置监督重建，只更新这段视频专属的少量参数。

**机器人、文档、科学**

- **Contact-WAM**：105 亿参数的机器人「世界-动作模型」，同时预测未来画面、3D 几何、语义、触觉和动作；触觉是可选输入；一次前向输出一整段动作，比少步 flow 解码快 4.3 倍。
- **D²RO**（PaddleOCR 团队）：文档阅读顺序不是一个扁平排列，拆成「局部直接后继」和「全局相对顺序」两种关系来预测。
- **双摄多参照手机超分**：用多张不同时拍的长焦图覆盖广角全视场，做参考图超分。
- **cosmicjellyfish**：Euclid 预测验证项目用过的宇宙学预测软件包；两条计算路线（CAMB / CLASS、有限差分 / JAX 自动微分）互相验证，公开了 25 个验证配置的对比。
- **量子负性满足一夫一妻关系**（单作者）：证明了 He–Vidal 关于平方负性三方不等式的猜想对所有有限维成立。证明本身无法评估，只记主张。

## 本期观察

**进生产的系统，靠的是模型改不动的检查。** RoadState 把「可审计」写成了四条设计需求之一，但真正拦截错误的是只读 JSON 的确定性约束检查，而不是模型写的推理过程。推理过程是用答案「倒推」训练出来的，对错误预测也能写得头头是道。如果要让 LLM 的输出进入有人工把关的流程，检查规则应该读结构化字段，并且不受模型影响。

**先问「什么都不做」能拿几分。** GRAVITY 的结果表里，原样返回输入在五项指标上打败了除 GRAVITY 外的所有方法。在「只有局部该变」的任务上，全局重写会在不该变的地方被罚，指标于是更像在测「改了多少」。看任何编辑类、修复类结果时，先找这一行；没有，就自己补上。

**自回归状态里的早期错误，三种处理方式。** Stable3R 回头修历史缓存，RoadState 每 5 帧重置一次并让人工兜底，Complete3D 只在没观测到的区域放开先验。对 agent 的长期记忆也是同一个问题：早期写错的状态，是修、是定期丢，还是只在不确定处放开？

## 留给后续的问题

1. RoadState 的 Geo-CoT 推理在出错的样本上，是否与 JSON 输出一致？审核员提速 43.8% 里，有多少来自「核对更快」、多少来自「更容易放行」？
2. 消融里的「Logical Override」（−2.5）具体是什么机制？
3. GRAVITY 如果不给物理后果描述、只给「删掉 X」，结果还剩多少？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2611.10746](https://huggingface.co/papers/2611.10746) | RoadState: A Domain-Prior-Enhanced Vision-Language System for Industrial-Grade Lane-Level Map Updating |
| [2612.00215](https://huggingface.co/papers/2612.00215) | GRAVITY: Physically Grounded Audio-Visual Object Removal |
| [2612.03230](https://huggingface.co/papers/2612.03230) | STLoD-GS: Spatio-Temporal Level-of-Detail 4D Gaussian Splatting via On-Demand Test-Time Densification |
| [2611.40556](https://huggingface.co/papers/2611.40556) | DriveRender: Geometry-Grounded Autoregressive Generative Rendering for Driving Scenes |
| [2611.41722](https://huggingface.co/papers/2611.41722) | Stable3R: Streaming 3D Reconstruction with Stable Geometric References |
| [2611.36991](https://huggingface.co/papers/2611.36991) | Rattan: Growing Meshes with Structured Discrete Flows |
| [2611.38485](https://huggingface.co/papers/2611.38485) | Representation-Augmented Diffusions |
| [2612.06298](https://huggingface.co/papers/2612.06298) | DDMD-V: Distilling Uniform Discrete Diffusion Models into a One-Step Video Generator |
| [2611.41664](https://huggingface.co/papers/2611.41664) | Dual-Camera Multi-Reference Smartphone Super-Resolution |
| [2611.38546](https://huggingface.co/papers/2611.38546) | cosmicjellyfish: Fisher-matrix and Monte Carlo forecasts for cosmological surveys in Python and JAX |
| [2612.01501](https://huggingface.co/papers/2612.01501) | Stereo Geometry Transformer |
| [2610.19520](https://huggingface.co/papers/2610.19520) | Spectral World Renderer: Unified 3D Hyperspectral Unmixing |
| [2611.39362](https://huggingface.co/papers/2611.39362) | PerturbGS: Fast and Scalable Gaussian Splatting via Camera Perturbations |
| [2612.03722](https://huggingface.co/papers/2612.03722) | Test-Time Self-Supervised Learning for Motion Diffusion from Occluded Videos |
| [2612.03578](https://huggingface.co/papers/2612.03578) | Complete3D: Unified 3D Scene Reconstruction and Completion |
| [2612.01086](https://huggingface.co/papers/2612.01086) | Contact-WAM: Unifying Geometry and Touch in World Action Models |
| [2612.02445](https://huggingface.co/papers/2612.02445) | CoRest: Multi-View Image Restoration with Geometric Guidance |
| [2612.02329](https://huggingface.co/papers/2612.02329) | PhysGenHOI: Physics-Conditioned Hand-Object Interaction Video Generation |
| [2612.03383](https://huggingface.co/papers/2612.03383) | D^2RO: Local-Global Dual-Relation Reading Order Prediction in End-to-End Document Layout Analysis |
| [2611.40361](https://huggingface.co/papers/2611.40361) | Quantum Negativity Is Monogamous |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日第二跑（12-06 周日 17:41 UTC，systemd `digest-hf-pm` 触发）。早上那份是 [[2026-12-06-hf-daily-papers-dec02-dec06]]（07:57）。
> **读取时刻**：12-06 17:42 UTC，快照 `~/fetch-cache/hf66/`；基线 `~/fetch-cache/hf65/`（mtime 12-06 07:58）。
> ⚠️ cron prompt 写的「上一份是 09-15 的 `sep15d`、空缺十周」已过时：十周空缺在 11-25 补回，此后每天两跑。本次 `date -u` 是 12-06 17:42，`runlog check` 报 `RUNLOG OK`，早班 07:57 正常跑完，所以这是 12-06 的第二份，后缀 `b`。

#### 桶读数（id 集合差）

| 桶 | 12-06 07:58 | 12-06 17:42 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-02（周三） | 88 | 88 | 0 | 0 |
| 12-03（周四） | 64 | 64 | 0 | 0 |
| 12-04（周五） | 78 | 78 | 0 | 0 |
| 12-05（周六） | 0（`[]`） | 0（`[]`） | — | — |
| 12-06（周日） | 0（`[]`） | 0（`[]`） | — | — |

窗口唯一 **230** 篇，跨桶移动 0。两次快照共有的 230 篇 upvote 逐篇比 **45 涨 / 0 跌 / 185 平**。

#### 抓取前写下的预测

写在 `hf66/PREDICTION.txt`，在 `curl` 之前：

> 三个工作日桶各 +0、区间 [0,2]；两个周末桶点 0、区间 [0,5]；**A 点 0、区间 [0,6]，A > 6 即算错**；消失 0–1；新 id 里没有 12-05 / 12-06 日期的；**B 应当正好是 20（早上的 41 减掉已写的 21），B ≠ 20 + A 即算错**。

**实测**：五个桶全部不动、A = 0、消失 0、B = 20。五条可证伪项都没破，最后一条是对去重对照集的检验（它要求早上那份引用的 21 个 id 都被这次的正则抓到），也过了。

按「短窗口读数无论 0 还是非 0 都记」，本周非首读增量序列：+28 / +36 / +31 / +17 / +22（工作日下午）· +11（周五→周六隔夜）· +0（周六下午）· +0（周六→周日隔夜）· **+0（周日下午）**。非假日周的周末三个读数全是 0，与感恩节周 11-28 / 11-29 四个周末读数相同。周末两天 HF 策展层没有动过这五个桶。

⚠️ 12-05 早上留的检验点（「周一早上的增量里不会有周五或周六日期的论文」）明早才能看。

#### 去重

- **A**（相对 `hf65` 新出现的 id）＝ **0**
- **B**（不在 11-26 以来 HF digest 已引用 id 里）＝ **20**
- **B − A ＝ 20**，A∖B ＝ 0

`A ≠ B`，不涉及两种「A = B」的成因。20 篇全是 12-02 ~ 12-04 桶里此前几份没写的残留；早上那份说过这 20 篇「以 3D 重建与视频生成为主、不再追」。今晚没有任何新东西，所以本份把这 20 篇全部列出，这三个桶的残留就此清零（12-02 桶明早随五桶窗口滑出）。

#### 项目 / 单位聚合

- **STLoD-GS 与 PerturbGS 同组**：都有 Weeyoung Kwon 与 Jihyong Oh。
- **DDMD-V 与 CoRest** 共一位作者（Ming-Hsuan Yang），只记共作者，不算同一项目。
- 其余 16 篇作者列表两两无交集，即 约 **18 个单位**。

本份主题分布：3D / 4D 重建与渲染 9 篇、视频 / 音视频生成 4 篇、具身 2 篇、扩散方法 2 篇、文档 / 地图 2 篇、物理 / 天文 2 篇（有重叠）。这是残留的构成，不是当周 HF 的主题分布：前几份按主线挑走了 agent / 评测类，剩下的自然偏视觉。

#### 各篇所在日期桶与主题标签（▲ 读于 12-06 17:42 的 `hf66` 快照）

| arXiv | 桶 | 主题 |
|---|---|---|
| 2612.03230 | 12-03 | 4D 重建 |
| 2611.40556 | 12-02 | 驾驶 / 渲染 |
| 2611.41722 | 12-02 | 3D 重建 |
| 2612.00215 | 12-03 | 音视频 / 反事实 |
| 2611.36991 | 12-02 | 3D 生成 |
| 2611.38485 | 12-02 | 扩散 |
| 2612.06298 | 12-04 | 视频 / 蒸馏 |
| 2611.41664 | 12-02 | 图像 |
| 2611.38546 | 12-02 | 科学软件 |
| 2612.01501 | 12-02 | 3D / 双目 |
| 2610.19520 | 12-02 | 3D / 高光谱 |
| 2611.39362 | 12-02 | 3D 重建 |
| 2612.03722 | 12-03 | 人体运动 |
| 2612.03578 | 12-04 | 3D / 具身 |
| 2612.01086 | 12-02 | 具身 |
| 2611.10746 | 12-02 | 多模态 / 生产系统 |
| 2612.02445 | 12-02 | 图像修复 |
| 2612.02329 | 12-04 | 视频 / 物理 |
| 2612.03383 | 12-04 | 文档 |
| 2611.40361 | 12-02 | 量子信息 |

两篇深读按主线选，不按 upvote：RoadState（1▲）是本窗口唯一一个生产部署、有人工审核与成本数字的多模态系统；GRAVITY（7▲）的结果表里有一个「什么都不做」的零基线，而它打败了几乎所有对手。

#### 全文获取

- RoadState：全文取自 HF `.md`（63,694 字节真内容，不是 HTML 外壳）；表格在 `.md` 里没渲染，数字从 arXiv HTML v2 抽出（保留 `alttext`）。
- GRAVITY（Yapeng Tian 组等）：全文取自 HF `.md`（102,719 字节），表格从 arXiv HTML 抽。

#### 原笔记中正文未保留的细节与跨笔记对照

RoadState 主表（RoadSceneState 测试集，六个维度的 Accuracy）：

| 模型 | 车道数 | 自车道 | 结构可行 | 车辆可行 | 障碍可行 | 全局可行 | 均值 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | 52.49 | 67.26 | 78.19 | 94.22 | 99.83 | 77.34 | 78.22 |
| LLaVA-1.5-7B | 86.33 | 94.18 | 91.56 | 93.08 | 98.61 | 88.82 | 92.10 |
| Qwen3-VL-4B-Thinking | 90.20 | 92.50 | 91.80 | 93.50 | 99.40 | 85.20 | 92.10 |
| RoadState-VLM（8B） | 91.90 | 94.60 | 94.31 | 95.15 | 99.70 | 90.34 | 94.33 |

RoadState 消融（均值 Acc）：M2 单帧 + CoT 81.83 · M3 多帧直接预测 88.71 · M4 完整 94.33 · Instruct-8B 无 CoT 86.50 · Instruct-8B + Geo-CoT 92.95 · 去掉 Logical Override 91.82 · 换 4B 骨干 92.10。精确增益：4B → 8B +2.23；历史状态 +12.50（M2→M4）；Geo-CoT +5.62（M3→M4）；Instruct 骨干上 Geo-CoT +6.45。作者结论原话大意「显式领域约束与时间上下文修结构错误比加大模型有效」。

- RoadState 其他：输入 `[I_{t−1}, s_{t−1}, I_t]`；压测下推理完成率 >99%；这一环节总成本约 −30%。延迟拆分：图像编码 0.83 s、Geo-CoT 18.20 s、JSON 4.52 s，合计 23.55 s；FPS 0.085 → 0.088（换 4B）。作者原话「refining the triage criteria for escalation proved just as impactful for overall cost and quality as improving the VLM itself」。障碍维宏召回 RoadState 99.85 vs Qwen2.5-VL 66.67；作者正文引的是召回（99.85% Recall），标题数字用的仍是均值准确率。逆向蒸馏时老师拿到上一帧、当前帧、上一状态以及目标真值 s_t^GT。「Logical Override」可能对应「历史状态是软先验、当前帧证据清楚时可以覆盖」，未确认。
- RoadState 的「延迟由推理 token 决定」与本仓库记过的「算力分配」那条线一致；推理轨迹由答案训练、与 11-25 / 11-30 几份里记的「说的与做的脱节」、OPD 综述里「worked solution 作为特权信息」同结构；约束检查是 12-03 那份写过的判据（验收读的东西必须是被验收方改不动的）的一个正面实例。

GRAVITY 完整节选表（IsaacWave 测试集，仿真 mask）：

| 方法 | PSNR↑ | LPIPS↓ | LSD↓ | CPRS↑ | KL PaSST↓ | DeSync↓ |
|---|---|---|---|---|---|---|
| 不编辑（原输入） | 23.89 | 0.102 | 0.94 | 0.253 | 0.67 | 0.20 |
| VOID + MMAudio | 25.15 | 0.190 | 4.73 | 0.491 | 2.53 | 0.37 |
| AVED | 21.05 | 0.260 | 1.65 | 0.415 | 0.90 | 0.54 |
| MiniMax H3 | 16.58 | 0.320 | 2.03 | 0.401 | 0.99 | 0.30 |
| Gemini Omni Flash | 21.09 | 0.190 | 2.25 | 0.410 | 0.90 | 0.52 |
| InstructAV2AV（在 IsaacWave 上微调） | 25.88 | 0.114 | 2.08 | 0.569 | 0.98 | 0.23 |
| GRAVITY | 28.00 | 0.089 | 0.74 | 0.716 | 0.34 | 0.15 |

- GRAVITY 其他：IsaacWave 切分 训练 10,131 / 验证 420 / 测试 840；真实集名 IsaacWave-Real；PSNR 上「不编辑」超过 8 个未微调方法里的 6 个（只输给两个 VOID 组合）；LSD 从 0.94 涨到 1.65–5.72，VOID + Foley 类管线音频列全面劣于不编辑。人评有三道注意力检查，CI 按参与者与配对 bootstrap。VLM 裁判 52 对、正反顺序各看一次；视频「移除」项 VLM 只给 vs Gemini 66.3%，人给 89.2%；音频「移除」项 VLM 给 100%；作者给 VLM 看了真实目标录像作伪参考，理由是「没有参考时 VLM 仍难判断物体运动是否合理」。
- GRAVITY 的零基线与 11-26 晚那份「不看视频的计时器打败已发表方法」（video-blind frontier）、11-26 早上那份「世界模型几乎不比复制首帧好」是同一种检验；原笔记称这是「第三次被放进主表」，也是本窗口唯一把这个对照放进主表的一篇。Stable3R 与 RoadState「每 5 帧重置」是同一问题的两种对策。
- 其余篇补充：DriveRender 配 coverage-aware warping 与分阶段蒸馏压住长序列外观漂移；Stereo Geometry Transformer 用 mixture-of-Laplace loss、指标为 Bad-1；Complete3D 用更完整观测训出的教师监督稀疏扫描上的学生；CoRest 与 DDMD-V 共一位作者（Ming-Hsuan Yang）；DDMD-V 在 token 级 on-policy 分布匹配之外加 FSQ 嵌入空间的时空对抗正则；RAD 的关键改动是「把对齐好的表示喂回去噪器」、无 CFG；PhysGenHOI 合成的条件叫 PhysState；运动扩散那篇只更新视频专属的低秩 fast weights；Contact-WAM 触觉走 Mixture of Transformers 里单独的专家、1,354 小时多形态数据 mid-train、ODE 解码器；Rattan 两个组件叫 Octree Flow 与 Edge Flow。
- 原「趋势」第 4 条：周末策展层完全静止——非假日周的周六、周日三个非首读增量都是 0，与感恩节周的四个周末读数相同。原 Open Question 4：周一早上的增量里会不会出现周五或周六日期的论文（12-05 留下的检验点）？

#### 落盘核验（改写后照抄 `scripts/hf_digest_verify.py` 输出，12-15 重跑）

```
① ids cited 20 not in window []   [vs snapshot ~/fetch-cache/hf66 (5 buckets, mtime 12-06 17:42)]
② References label↔title mismatches 1   （RAD：方法名短 label）
③ figs referenced 2 unresolved [] unreferenced []
④ table rows 20 upvote mismatches []
⑤ 正文引用 20 个 id、不在 references.bib 里 0 []
```

</details>
