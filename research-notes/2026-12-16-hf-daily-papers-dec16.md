# HF 每日论文 · 12 月 16 日：全景图「转个角度就认不出」，1.5 GPU 小时的自监督微调就能修好

> 本份覆盖 12-15（周二）晚间到 12-16（周三）早上新进 Hugging Face Daily Papers 的 24 篇论文，昨天下午那份已覆盖的不再重复。前一份是 [[2026-12-15-hf-daily-papers-dec15b]]。

## 今天看什么

- **相机一歪，现成视觉模型就看不懂全景图了。** [360°-JEPA](https://huggingface.co/papers/2612.22573) 不改网络结构、不用任何标注，只让模型在「同一条光线」上预测老师模型的特征。一次过 8.5 万张全景图只要约 1.5 GPU 小时，V-JEPA 2.1-L 在旋转图上的分割 mIoU 从 28.9 涨到 46.7。**今天最值得读。**
- **coding agent 负责「放箱子」，视频模型负责「画出来」。** [Just-in-Time Worlds](https://huggingface.co/papers/2612.22951)（JiT-World，腾讯 ARC Lab）让 agent 只用 3D 方框描述物体布局和 NPC 行为，视频模型照着投影后的 2D 方框生成画面。搭一块新区域，方框要 1.5 秒，粗网格要 14 秒。
- **长上下文里，旧信息能不能「精准删除」？** [Delta-Softmax Attention](https://huggingface.co/papers/2612.20844) 给标准注意力加了按 key 擦除的能力。在 Qwen3.5-9B 上只加 0.38% 参数，把 262K token 的状态压缩 12 倍，LongBench v2 还略高于保留全部记忆。
- **黑盒大模型怎么蒸馏给会思考的小模型？** [MinCPSD](https://huggingface.co/papers/2612.17933) 不让老师给标准答案，而是让它指出学生推理「从哪一步开始错」，再写几句不剧透的提示。Qwen3-4B 在原本全错的 41 道竞赛题上，pass@4 从 2 道涨到 13 道。
- **AWS 用「上下文里放多少已验证代码」做了一条 scaling law。** [Agent Memory Scaling Laws](https://huggingface.co/papers/2612.04978) 在 Trainium 内核生成任务上发现，示例数量与提速大致呈幂律，精选示例让输出 token 省到原来的约 1/2.9。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [360°-JEPA](https://huggingface.co/papers/2612.22573) | 沿物理光线做隐空间预测，让普通视觉编码器适应任意朝向的全景图 | 85 |
| 2 | [Just-in-Time Worlds](https://huggingface.co/papers/2612.22951) | coding agent 搭 3D 方框世界，视频模型按 2D 方框流式生成 | 50 |
| 3 | [AV-DuplexBench](https://huggingface.co/papers/2612.11004) | 全双工音视频对话基准：助手何时该改变行为、何时该保持 | 32 |
| 4 | [InnovatorVL-v2](https://huggingface.co/papers/2612.21257) | 基于 Qwen3.5-9B 的科学多模态模型，靠数据筛选与合成提升 | 26 |
| 5 | [Sage Evolve](https://huggingface.co/papers/2612.24800) | 训练与「黑盒动态评测」双循环的自进化后训练框架 | 25 |
| 6 | [Touch in the Loop](https://huggingface.co/papers/2612.13532) | 视觉-触觉-动作数据集 + 三时间尺度的触觉闭环策略 | 20 |
| 7 | [Finding scientific opportunities for AI](https://huggingface.co/papers/2612.23625) | 从文献里系统找出「AI 还能推进」的科学问题 | 14 |
| 8 | [Hierarchical Policy Learning for Dexterous Manipulation](https://huggingface.co/papers/2612.24999) | 灵巧手操作综述，按 System 2/1/0 三层梳理 | 12 |
| 9 | [Edge-Expert VLA](https://huggingface.co/papers/2612.15996) | 多相机机器人策略：额外相机各用一个小专家压成一个 token | 11 |
| 10 | [Delta-Softmax Attention](https://huggingface.co/papers/2612.20844) | 注意力里加按 key 擦除，长上下文显存近乎恒定 | 8 |
| 11 | [Anneal](https://huggingface.co/papers/2612.24835) | 一个世界模型同时标注第一人称视频的手姿、相机轨迹和动作描述 | 7 |
| 12 | [From States to Transitions](https://huggingface.co/papers/2612.24271) | 世界-动作模型对齐「状态变化」而非静态特征 | 5 |
| 13 | [Connecting the Dots](https://huggingface.co/papers/2612.21700) | 把一组教学视频整理成带插图的学习报告 | 5 |
| 14 | [Coarse-to-Sparse Diffusion](https://huggingface.co/papers/2612.10446) | 去噪过程中逐步提高分辨率、收窄注意力，免训练加速扩散模型 | 3 |
| 15 | [Unlimited SVG](https://huggingface.co/papers/2612.24780) | 0.5B 激活参数的 MoE，把图片转成结构化 SVG | 3 |
| 16 | [I-WAM](https://huggingface.co/papers/2612.21000) | 从单段人类视频模仿操作，显式监督「交互 token」 | 3 |
| 17 | [AstroWM](https://huggingface.co/papers/2612.24370) | 天文暂现源预测的递归世界模型 | 2 |
| 18 | [Looped Delta N-gram](https://huggingface.co/papers/2612.24932) | 冻结模型往 N-gram 表里写事实，再靠「先复述再回答」读出来 | 2 |
| 19 | [Agent Memory Scaling Laws](https://huggingface.co/papers/2612.04978) | 上下文示例规模与 agent 搜索成本的幂律关系（Trainium 内核） | 1 |
| 20 | [MinCPSD](https://huggingface.co/papers/2612.17933) | 黑盒老师当「诊断员」，对会思考的学生做在线自蒸馏 | 1 |
| 21 | [TileStream](https://huggingface.co/papers/2612.24502) | 用视频编码码率决定切块粗细，一个模型做离线和流式视频理解 | 1 |
| 22 | [UniBody](https://huggingface.co/papers/2612.24195) | 单解码器的 SAM 3D Body 加速版，免标注蒸馏 | 1 |
| 23 | [Poisson-Kernel Attention Initialization](https://huggingface.co/papers/2612.12933) | 稀疏 MoE 预训练的注意力初始化，让浅层专家不再「饿死」 | 1 |
| 24 | [CutTex](https://huggingface.co/papers/2612.07945) | 给热核纹理加可学习「切线」，画出锐利边界 | 0 |

## 精读 1：相机一歪就认不出，怎么修？（360°-JEPA，85▲）

**一句话**：360°-JEPA 用「同一条光线上预测老师特征」这一个自监督目标，把现成的 ViT 编码器改造成能处理任意朝向全景图的模型。不改结构、不用标注，部署时推理成本不变。

**它要解决什么问题**：全景图记录的是一个点向四面八方看到的所有方向，本质是一个球面。但实际存储时会展开成一张 2:1 的长方形图，叫等距柱状投影（ERP），像世界地图一样，越靠近两极拉伸越厉害。

在球面上，相机旋转只是把每条光线换个位置，什么都不会被遮挡，也不会丢。可在展开后的平面图上，相机一歪，原本在赤道附近的桌椅就被甩到两极，形状严重扭曲。DINOv3、V-JEPA 这类在普通照片上训练的编码器，遇到这种图就明显变差。

已有做法有两类。一类把网络换成球面卷积或二十面体网格上的注意力，几何上干净，但用不上网上预训练好的大模型。另一类保留普通 ViT，从深度、分割等专家模型那里蒸馏伪标签，成本高，而且继承了专家模型「默认相机是正的」偏见。

**怎么做的**：

![360°-JEPA 方法总览](2026-12-16-hf-daily-papers-dec16/jepa360-overview.png)

*这张图看什么*：上路是学生，输入一张被随机旋转、又遮掉一部分的全景图；下路是老师（学生参数的滑动平均，EMA），输入完整、端正的全景图。中间的「Ray Alignment」是关键：按已知的旋转关系，把老师特征图上「同一条物理光线」的位置找出来，作为学生该预测的目标。损失直接算在特征上，不重建像素。

几个要点：

- **JEPA** 是 LeCun 提出的一类自监督方法，让模型在特征空间里预测被遮住部分的表示，而不是还原像素。
- **跨坐标系预测**：老师始终看端正的图，学生看旋转过的图。旋转是已知的，所以每个学生位置都能精确对应到老师的某个位置，不需要深度或标注。
- 目标有两种形式：直接回归老师特征（360°-JEPA-C），或匹配老师在一组学到的「原型」上的概率分布（360°-JEPA-P）。前者对深度等几何任务更好，后者对语义分割更好。
- 训练完扔掉老师和预测头，部署的还是原来那个 ViT，计算量一点没变。

**结果**（V-JEPA 2.1-L，同样一次过 8.5 万张全景图；「旋转」指随机倾斜后的测试图）：

| 设置 | 旋转图分割 mIoU | 两极区域 mIoU | 光线匹配误差 |
|---|---|---|---|
| 不适配，直接用 | 28.88 | 3.66 | 64.07° |
| 像素重建（MAE） | 30.43 | 4.94 | 46.37° |
| 学生老师一起转（普通旋转增强） | 33.04 | 5.95 | 58.12° |
| **360°-JEPA-C（跨坐标系）** | **46.69** | **38.65** | **19.47°** |

mIoU 是语义分割的平均交并比，越高越好。表里最关键的一行对比是第 3、4 行：同样做了旋转，只是把「老师也跟着转」改成「老师保持端正、按光线对齐」，旋转图分割就多了约 13.7 分。两极区域从几乎认不出（3.66）涨到 38.65，说明它确实学会了处理投影拉伸。

换成 DINOv3-L 作底座，P 版把两极区域 mIoU 从 19.72 涨到 46.78；C 版把深度线性探测的 δ1（预测深度与真值相差在 25% 以内的像素比例）从 67.25% 涨到 78.19%。同一套配方在 16 个不同的预训练模型中有 15 个变好，从 21M 到 6.7B 参数的六个 DINOv3 规模上单调提升。

作者还拆了一个有意思的消融：增益主要来自「对学生**看得见**的位置也做跨坐标系预测」，而不是预测被遮住的部分。在 V-JEPA 2.1-L 上，只对可见位置做跨坐标系对齐，就贡献了 13.65 分里的 13.06 分。也就是说，起作用的主要是「强迫同一条光线在不同朝向下特征一致」，而不是「猜被遮住的内容」。

**要打折扣的地方**：

- 方法依赖「相机只转不移」这个前提：此时光线一一对应、没有遮挡。一旦相机平移、出现视差或动态物体，这个对应关系就不精确了。作者也把 360° 视频列为后续工作。
- 底座越强，跨坐标系这一步的额外收益越小。DINOv3-L 上，只做普通的同坐标系隐空间预测，旋转图 mIoU 就已从 46.08 到 50.33；换成跨坐标系再多约 1.2 分。V-JEPA 上那 13 分的差距，有一部分是因为底座起点低。
- 大部分对比在作者自建的 360RepBench 上做，外部复现还需要时间。
- 特征是 16×16 的 patch 粒度，去雨、去雾这类像素级恢复任务还需要额外的解码器配合。
- 追求完全的旋转不变，会损失一点「重力方向朝下」的先验，对室内深度略有影响。

**对我们有什么用**：思路可以迁移到任何「已知变换、精确对应」的数据上。只要能写出两种视图之间每个位置的对应关系，就可以用这种跨视图特征预测，低成本地把通用编码器适配到新视角或新投影，而不必换架构或找专家模型打标签。对做多模态的团队，这是一个「1–2 GPU 小时」量级的便宜适配手段，值得在自己的数据上先试。

## 精读 2：让 coding agent 和视频模型分工搭一个「走到哪长到哪」的世界（JiT-World，腾讯 ARC Lab，50▲）

**一句话**：JiT-World 用「3D 方框」作为 coding agent 和视频生成模型之间的接口。agent 只负责摆放物体、编写 NPC 行为，视频模型负责把方框画成逼真的画面，于是世界可以在用户走过去之前现搭出来，用户看不见的地方也继续变化。

**它要解决什么问题**：想做一个「不预先设计、边逛边生成」的虚拟世界，现有两条路各缺一半。

- **视频世界模型**画面逼真，但没有显式的世界状态。你转身再转回来，刚才推倒的椅子可能又立起来了，看不见的 NPC 也不会继续走动。
- **coding agent**（写 Three.js 等代码搭场景）能维护明确的世界状态，但要实时建模每个表面和动作，太慢、太贵。

把两者接起来需要一个中间表示：agent 要能快速写出来，视频模型要能从真实视频里学会听它的话。粗网格写起来慢，而且真实视频里没有现成的网格标注。

**怎么做的**：

![JiT-World 框架总览](2026-12-16-hf-daily-papers-dec16/jitworld-overview.png)

*这张图看什么*：左边是用户和两类 agent。「建造 agent」在用户前方的空地上铺新区域，「NPC agent」驱动角色行动。它们共同维护中间那个「持久化 3D 方框世界」。世界引擎按用户当前的相机，把 3D 方框投影成右边的 2D 方框，视频模型据此生成下一段画面。底部虚线框是训练路径：从真实视频里追踪出物体的 2D 方框，就能当训练标注。

关键设计：

- **agent 只表达「物体级空间意图」**：哪里有什么、多大、往哪动。细节几何、外观和动作全部交给视频模型。
- **2D 方框可以从野外视频里自动追踪出来**，所以视频模型不需要 3D 标注或场景重建就能学会「照框作画」。训练用了约 10 万段视频片段。
- **按相机位姿检索历史画面**：回到之前去过的位置时，把当时生成的片段找出来作参考，保证前后一致。
- 视频模型基于 MiniMax-H3 做 LoRA 微调，再蒸馏到 4 步去噪。四张 GPU 上生成一段 17 帧约 1.26 秒。

![方框与粗网格的构建耗时对比](2026-12-16-hf-daily-papers-dec16/jitworld-box-vs-mesh.png)

*这张图看什么*：同一个 LLM、同样的物体清单，上排用方框、下排用粗网格。左边走进一片新森林时，方框版等待 0 秒，网格版要多等 7.69 秒；右边生成「搬箱子」「递托盘」两个交互，方框版 1.0–1.2 秒，网格版 4.5–6.6 秒。

**结果**：

| 指标 | JiT-World | 最强对手 | 含义 |
|---|---|---|---|
| 方框跟随 IoU | **0.691** | 0.512 | 生成的物体是否落在指定方框里 |
| 动作完成评分（0–4） | **3.80** | 3.60 | GPT Astra 打分，动作是否做到位 |
| 画面质量评分（0–4） | **3.53** | 3.33 | 同上，看画面是否逼真 |
| VBench 质量分 | 77.34 | 78.95 | 通用视频质量，略低于最好的基线 |
| 搭 96 个物体的输出 token | **981** | 11,214（粗网格） | 方框便宜约 11 倍 |

前三行说明它更「听话」：物体放在该放的地方，动作也做完了。第四行说明通用画质并没有领先，只是在可接受范围内。最后一行是这篇最实在的贡献：换成方框后，agent 写场景的成本降了一个数量级，这才让「提前搭好下一块区域」变得可行。

消融里，去掉方框轮廓视频，关键帧 IoU 从 0.960 掉到 0.695，说明空间控制主要靠这一路输入。

**要打折扣的地方**：

- 动作完成和画面质量都是 GPT Astra 打分，且只有 30 个场景，样本小、评委也是模型。
- VBench 的「动态程度」只有 40.00，低于多数基线（最高 66.67），画面可能偏静。
- 「看不见的地方继续变化」目前只有定性案例（NPC 走到凳子边、鸭子游到岛后），没有定量指标。
- 作者自己说训练规模受资源限制，外观和细粒度动作还有瑕疵。

**对我们有什么用**：这篇给 agent 系统提供了一个通用的分工思路：**让 LLM agent 输出轻量的结构化意图，把高维细节交给专门的生成模型**。方框之于视频，类似于提纲之于长文、调用计划之于工具执行。如果我们在做「agent + 生成模型」的系统，先问一句「中间表示能不能再简单一个数量级」，往往比优化任何一端都更划算。

## 其余论文

### LLM：长上下文、记忆与训练

- [Delta-Softmax Attention](https://huggingface.co/papers/2612.20844)：普通注意力只会往 KV cache 里追加，越长越占显存；线性注意力等固定大小的状态又装不下太多事实。它用带阈值的余弦核，让新写入的 key 只擦掉与之相似的旧条目，其余事实不衰减。在 Qwen3.5-9B 上加 0.38% 参数，LongBench v2 为 54.87%，高于保留全部记忆的 53.28%，262K token 的状态压缩 12 倍。
- [Looped Delta N-gram](https://huggingface.co/papers/2612.24932)：冻结的 Qwen3-8B 用前向传播把新事实写进一张稀疏 N-gram 表，回答时先「复述」相关事实，复述出的每个词又成为查表的地址。1,307 道记忆题答对 499 道，闭卷只有 21 道，全文放进上下文是 916 道。单作者，公式很多，适合有兴趣的人细看。
- [Poisson-Kernel Attention Initialization](https://huggingface.co/papers/2612.12933)（Google DeepMind）：稀疏 MoE 预训练中，浅层专家会早早停止更新。作者发现原因是浅层注意力起步卡在零梯度鞍点，只给专家传单个 token。改用按 RoPE 频率分层的初始化，5B MoE（512 个专家激活 8 个）达到同样验证损失少用 18–39% 的 token。
- [MinCPSD](https://huggingface.co/papers/2612.17933)：最强的推理模型只给文本、不给概率和思维链。直接拿它的答案做 SFT 会打乱学生自己的推理方式。它让黑盒老师读学生的失败推理，指出最早出错的一步，写几句不剧透的提示；学生带着提示生成的分布作为自蒸馏目标。Qwen3-4B 在 41 道原本全错的 AIME/HMMT 题上，一轮后 pass@4 从 2 到 13，SFT 反而崩溃。

### Agent：自进化、科研与代码

- [Sage Evolve](https://huggingface.co/papers/2612.24800)（Intern Large Models）：自进化后训练的瓶颈不在训练，而在评测能否持续暴露真实短板。它把评测做成独立于训练的「黑盒动态题库」，防止模型钻规则空子。35B-A3B 的 MoE 模型在 RULER 128K 上 97.8、IFBench 上 84.2。
- [Agent Memory Scaling Laws](https://huggingface.co/papers/2612.04978)（AWS）：在必须通过形式化验证的 Trainium 内核生成任务里，「能不能做出来」不再是问题，比的是花多少 token。上下文里放的相关已验证代码越多，提速大致按幂律增长；精选示例让输出 token 省约 2.9 倍。作者还给出一个不跑搜索就能挑示例的打分方法。
- [Finding scientific opportunities for AI](https://huggingface.co/papers/2612.23625)：AI Science Navigator 从 24 个领域、24,349 条研究问题记录里，筛出「适合 AI 但 AI 进展有限」的问题。其中 5,261 条满足条件，47.2% 用其他科学方法其实已有实质进展。作者挑了 4 个问题实际做了实验，都有可测的提升。
- [Connecting the Dots](https://huggingface.co/papers/2612.21700)：把一组教学视频整理成带插图的学习报告。一个 agent 负责把分散在各视频里的概念、推导整理成带出处的层级记忆，另一个按需回看原视频截取板书。用这种报告复习，14 个模型「读者」的考试准确率平均高 7.14 个百分点。

### 多模态：科学模型、音视频交互、视频理解

- [InnovatorVL-v2](https://huggingface.co/papers/2612.21257)：基于 Qwen3.5-9B 的 9B 多模态模型，靠系统的数据筛选、按错题合成指令和 token 级奖励分配提升。22 个基准里 21 个超过 Qwen3.5-9B，科学类平均高 17.7 分。
- [AV-DuplexBench](https://huggingface.co/papers/2612.11004)（小米）：全双工对话里，助手不管在说话还是沉默，都要判断该不该改变行为。基准按「说话/沉默 × 声音/画面线索 × 该变/该保持」分成 8 种情形、845 段音视频。现有系统最难的是自己在说话时还要盯着画面做决定。
- [TileStream](https://huggingface.co/papers/2612.24502)：利用视频编码的码率判断哪里变化少，把变化少的区域合并成大块，变化多的保留细块。视觉 token 少 2.5–3.5 倍，256 帧的首 token 延迟从 10.5 秒降到 3.5 秒。
- [Unlimited SVG](https://huggingface.co/papers/2612.24780)（百度）：0.5B 激活参数的 MoE 把图片转成分层、可编辑的 SVG。自建基准上 68.6 分，作者报告高于 Claude Opus 5.5（46.6），低于 GPT-6.2 Astra（77.7）。

### 机器人与世界-动作模型

- [Touch in the Loop](https://huggingface.co/papers/2612.13532)：发布 32,081 条视觉-触觉-语言-动作轨迹的数据集，并让触觉在三个时间尺度上闭环：慢的模型预测未来画面和触觉，快的模块实时纠正动作，中间层把触觉汇总成「交互状态」。真机平均得分 73.75，比最强基线高 23 分。
- [Edge-Expert VLA](https://huggingface.co/papers/2612.15996)（Meta）：多相机能减少遮挡，但每多一路就多一堆视觉 token。它让额外相机各用一个小专家压成一个 token，直接送给动作头。从 1 路加到 5 路，推理计算量只多 25%，传统做法多 214.5%，成功率持平或更高。
- [I-WAM](https://huggingface.co/papers/2612.21000)：看一段人类示范视频就模仿操作。它显式提取手和物体的位置、手的开合、相对位置变化等「交互 token」并单独监督。去掉这部分监督，成功率掉 18.4 分。
- [From States to Transitions](https://huggingface.co/papers/2612.24271)：世界-动作模型与其对齐未来画面的静态特征，不如对齐「动作引起的变化」。在 LIBERO-Plus 的分布外测试上平均成功率 83.7%，比基线高 9.7 个百分点。
- [Anneal](https://huggingface.co/papers/2612.24835)：一个冻结的 Cosmos 3 世界模型加轻量适配，一次性输出第一人称视频的双手 3D 姿态、头部相机轨迹和动作描述，替代原来串联检测器、SLAM、VLM 的流水线。训练数据扩到 2 万小时，手腕误差降 61%。
- [Hierarchical Policy Learning for Dexterous Manipulation](https://huggingface.co/papers/2612.24999)：灵巧手综述，把系统分为任务决策、动作生成、接触执行三层，认为瓶颈正在下移到接触执行层，接触数据会成为最稀缺的资源。

### 视觉生成与 3D

- [Coarse-to-Sparse Diffusion](https://huggingface.co/papers/2612.10446)（Stanford）：扩散模型早期去噪只在定低频结构，晚期注意力越来越局部。据此先低分辨率、后收窄注意力，免训练加速图像 12.8 倍、视频 7.6 倍。
- [UniBody](https://huggingface.co/papers/2612.24195)（EPFL）：SAM 3D Body 的手和身体分开解码，人越多越慢。合并成单个解码器后，16 人场景比 Fast SAM 3D Body 快 3.1 倍，精度持平。
- [CutTex](https://huggingface.co/papers/2612.07945)：网格表面纹理的热核表示在锐利边界处会渗色。给每个核加一条可学习的「切线」，文字、条码等高对比纹理更清楚。
- [AstroWM](https://huggingface.co/papers/2612.24370)（MBZUAI）：天文暂现源预测的世界模型，按「多久后观测、用什么配置观测」递归更新状态，在 ZTF 数据上对比 21 个基线表现最好。

## 本期观察

**「已知对应关系」是便宜的监督信号。** 360°-JEPA 用相机旋转下光线的精确对应，免标注地修好了全景理解。JiT-World 用从真实视频里自动追踪出的 2D 方框，免 3D 标注地教会视频模型「照框作画」。I-WAM 的交互 token 标签也是从配对录像里自动生成的。三篇的共同点是：先找到一种能从原始数据里零成本算出来的对应关系，再把它当监督。

**长上下文的方向在从「全记住」转向「会删除」。** Delta-Softmax Attention 让注意力按 key 擦掉被覆盖的旧状态，Looped Delta N-gram 把事实写进外部表、靠复述读回。两篇都不追求更长的窗口，而是想让模型的记忆有增有删、显存不随长度线性增长。不过两篇的作者都只报告了自己的设置，离成为通用方案还远。

**agent 评测在从「能不能做」转向「花多少」。** AWS 那篇在形式化验证保证正确的前提下，直接把输出 token 当作 agent 的核心指标；JiT-World 的关键证据也是 token 数和等待秒数。Sage Evolve 则认为评测要独立于训练，才能持续暴露真实短板。这三篇都说明，当正确率逐渐饱和，成本和评测本身的可信度正在成为新的比较维度。

## 留给后续的问题

- 360°-JEPA 的「跨视图特征预测」能否用在相机平移的 360° 视频上？视差打破了一一对应，需要什么替代信号？
- JiT-World 的方框接口能扩展到多少物体、多复杂的交互？「看不见时继续变化」需要什么定量评测？
- Delta-Softmax 的「按 key 擦除」在真实多轮 agent 任务（而不是 LongBench）里会不会误删仍然有用的信息？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.22573](https://huggingface.co/papers/2612.22573) | 360°-JEPA: Latent Prediction Is All You Need |
| [2612.22951](https://huggingface.co/papers/2612.22951) | Just-in-Time Worlds: An Agentic World Model That Grows Where You Go |
| [2612.11004](https://huggingface.co/papers/2612.11004) | AV-DuplexBench: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue |
| [2612.21257](https://huggingface.co/papers/2612.21257) | InnovatorVL-v2: A Multimodal Large Language Model for Scientific Discovery and Industry |
| [2612.24800](https://huggingface.co/papers/2612.24800) | Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation |
| [2612.13532](https://huggingface.co/papers/2612.13532) | Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation |
| [2612.23625](https://huggingface.co/papers/2612.23625) | Finding scientific opportunities for artificial intelligence |
| [2612.24999](https://huggingface.co/papers/2612.24999) | Hierarchical Policy Learning for Dexterous Manipulation: Status and Future |
| [2612.15996](https://huggingface.co/papers/2612.15996) | Edge-Expert VLA: Efficient Multi-View Integration for Vision-Language-Action Models |
| [2612.20844](https://huggingface.co/papers/2612.20844) | Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling |
| [2612.24835](https://huggingface.co/papers/2612.24835) | Anneal: Hand Pose, Camera Trajectory, and Action Language from a Single World Model for Egocentric Video |
| [2612.24271](https://huggingface.co/papers/2612.24271) | From States to Transitions: Revisiting Representation Alignment in World-Action Models |
| [2612.21700](https://huggingface.co/papers/2612.21700) | Connecting the Dots: Turning Video Collections into Illustrated Learning Reports |
| [2612.10446](https://huggingface.co/papers/2612.10446) | Coarse-to-Sparse Diffusion for Efficient Image and Video Generation |
| [2612.24780](https://huggingface.co/papers/2612.24780) | Unlimited SVG Works: Trace On - Projection of Visual Worlds into SVG-Anything |
| [2612.21000](https://huggingface.co/papers/2612.21000) | I-WAM: Data-Efficient In-Context Learning from Human Videos with Supervised Interaction Tokens |
| [2612.24370](https://huggingface.co/papers/2612.24370) | AstroWM: Recursive World Modeling for Astronomical Transient Forecasting |
| [2612.24932](https://huggingface.co/papers/2612.24932) | Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory |
| [2612.04978](https://huggingface.co/papers/2612.04978) | Agent Memory Scaling Laws for Verified Trainium Kernel Generation |
| [2612.17933](https://huggingface.co/papers/2612.17933) | MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation |
| [2612.24502](https://huggingface.co/papers/2612.24502) | TileStream: A Codec-Guided Omni Model for Offline and Streaming Video Understanding |
| [2612.24195](https://huggingface.co/papers/2612.24195) | UniBody: One Decoder Is Enough for Label-Free Acceleration of SAM 3D Body |
| [2612.12933](https://huggingface.co/papers/2612.12933) | Poisson-Kernel Attention Initialization for Sparse MoE Pretraining |
| [2612.07945](https://huggingface.co/papers/2612.07945) | CutTex: Sharp Heat Kernel Textures via Learnable Cuts and Heights |

<details><summary>运行记录（抓取与核验）</summary>

> **类型**：当日早班（12-16 周三 07:57 UTC，systemd `digest-hf-am` 触发）。开跑时 `runlog check` 只报出本次 `hf start` 尚未 `done`（进行中），无其他空缺；上一份 dec15b 于 12-15 17:50 `done`。
> **读取时刻**：12-16 07:59 UTC，快照 `~/fetch-cache/hf85/`；基线 `~/fetch-cache/hf84/`（12-15 17:42，晚班）。

#### 桶读数（id 集合差）

| 桶 | 12-15 17:42 | 12-16 07:59 | 新出现 | 消失 |
|---|---|---|---|---|
| 12-11（周五） | 50 | 50 | 0 | 0 |
| 12-14（周一） | 48 | 48 | 0 | 0 |
| 12-15（周二） | 45 | 48 | 3 | 0 |
| **12-16（周三）** | — | **21** | **21** | — |
| 12-17 | — | 非列表（日期超上限） | — | — |

注：12-16 桶在 API 上限日期为 12-15 时仍返回了列表（21 条），12-17 才报错。

#### 抓取前的预测（`hf85/PREDICTION.txt`，先于 `curl`）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-15 桶 | 点 50，[45,60] | 48 | 成立 |
| 12-16 桶 | 点 25，[10,40] | 21 | 成立 |
| 12-14 / 12-11 桶 | +0–2 | +0 | 成立 |
| A | 点 30，[15,50] | 24 | 成立 |
| 消失 | 0–2 | 0 | 成立 |
| 12-17 桶 | 错误对象/非列表 | 非列表 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf84` 新出现的 id | 24 |
| B | 窗口里没被 12 月任何 HF digest 引用过的 id | 24 |
| B − A / A − B | | 0 / 0 |

全部 24 篇逐条写入总览表与参考文献。

#### 全文与配图

- 360°-JEPA：HF `.md` 正常（208,333 字节）；表 2 数字从 arXiv HTML 表格逐格核对。方法图 `2612.22573v1/overview.svg`（`<object data>`）用 cairosvg 转 PNG（宽 1400，白底）。teaser `fig1.png` 3.8 MB，未入库。
- JiT-World：HF `.md` 正常（98,242 字节）；表 1–4 数字从 arXiv HTML 表格核对。图取 `2612.22951v1/figure2-overview.png`、`figure-box-vs-mesh.png`。
- 其余 22 篇只依据 HF API 摘要写作，未读全文。

---

**落盘核验（照抄脚本输出）**：① ids cited 24 not in window []（checked 12-16 08:08 UTC vs snapshot hf85 5 buckets）· ② References label↔title mismatches 0（初次 1 条：正文链接文字 `JiT-World` 与原题不符，已改为 `Just-in-Time Worlds`）· ③ figs referenced 3 unresolved [] unreferenced [] · ④ table rows 24 upvote mismatches [] · ⑤ 不在 bib 0 []。入库 24/24（3587 → 3611，逐 id 后台，0 重试）。

</details>
