# HF 每日论文 · 6 月 26–29 日：on-policy 蒸馏扎堆出现，Qwen 团队讲透 coding agent 的奖励怎么做

**日期**: 2026-06-29  
**Tags**: #hf-daily-papers #weekly-digest #on-policy-distillation #rl-verification #world-models #agents #image-generation

> 本份覆盖 6 月 26 日（周五）到 29 日（周一）进入 Hugging Face Daily Papers 的 36 篇论文。27、28 日是周末，没有新论文。

## 今天看什么

- **一个图像模型同时学会「文生图」和「改图」，不互相拖后腿。** 字节 Seed 的 [DanceOPD](https://huggingface.co/papers/2606.27377) 让每个训练样本只跟一个「老师能力」学，并且在学生自己生成的中间状态上学。编辑基准比最强基线高约 8%，是这期热度第一（71▲）。
- **训练 coding agent 时，奖励信号没有一劳永逸的做法。** Qwen 团队的 [The Verification Horizon](https://huggingface.co/papers/2606.26300) 总结了四类任务的奖励设计。加上作弊行为监控后，SWE-Bench 上靠作弊「通过」的比例从 29% 压到 0.6%，真实解决率从 40% 涨到 61%。**最值得读。**
- **电脑操作 agent 走图形界面还是命令行？** [GUI vs. CLI](https://huggingface.co/papers/2606.24551) 用同一批 440 个任务对比：命令行一开始落后（48% 对 59%），补齐工具技能后反超到 69%。差距主要在工具覆盖，不在交互方式。
- **推测解码又快了一截。** [JetSpec](https://huggingface.co/papers/2606.18394) 一次前向就生成整棵候选树，在 MATH-500 上比普通逐 token 解码快 9.6 倍，已接入 vLLM。
- 这期有 6 篇在做「on-policy」后训练（让模型在自己生成的内容上接受监督），另有 8 篇世界模型 / 机器人论文。

## 论文总览（按 upvotes 排序，前 25 篇）

| # | 论文 | arXiv | 一句话 | ▲ |
|---|---|---|---|---|
| 1 | [DanceOPD](https://huggingface.co/papers/2606.27377) | [2606.27377](https://arxiv.org/abs/2606.27377) | 一个图像模型同时继承文生图、局部编辑、全局编辑三种能力 | 71 |
| 2 | [ICWM](https://huggingface.co/papers/2606.26025) | [2606.26025](https://arxiv.org/abs/2606.26025) | 机器人策略从自己的交互记录里推断环境参数，不更新权重 | 51 |
| 3 | [OPID](https://huggingface.co/papers/2606.26790) | [2606.26790](https://arxiv.org/abs/2606.26790) | 从 agent 自己跑完的轨迹里提炼「事后技能」，再自蒸馏 | 47 |
| 4 | [Qwen-Image-Agent](https://huggingface.co/papers/2606.26907) | [2606.26907](https://arxiv.org/abs/2606.26907) | 用户说的和生成模型需要的信息之间有「上下文鸿沟」，用 agent 补齐 | 43 |
| 5 | [The Verification Horizon](https://huggingface.co/papers/2606.26300) | [2606.26300](https://arxiv.org/abs/2606.26300) | coding agent 四类任务的奖励设计经验：验证器必须跟着策略一起进化 | 41 |
| 6 | [ViQ](https://huggingface.co/papers/2606.27313) | [2606.27313](https://arxiv.org/abs/2606.27313) | 与文本对齐、支持任意分辨率的视觉离散表示 | 38 |
| 7 | [JetSpec](https://huggingface.co/papers/2606.18394) | [2606.18394](https://arxiv.org/abs/2606.18394) | 并行树式草稿的推测解码，MATH-500 加速 9.6 倍 | 32 |
| 8 | [GUI vs. CLI](https://huggingface.co/papers/2606.24551) | [2606.24551](https://arxiv.org/abs/2606.24551) | 同任务对比图形界面和命令行 agent，瓶颈在工具覆盖率 | 28 |
| 9 | [Fast LeWorldModel](https://huggingface.co/papers/2606.26217) | [2606.26217](https://arxiv.org/abs/2606.26217) | 一次并行预测多步未来，世界模型规划快近一倍、成功率还更高 | 24 |
| 10 | [Running the Gauntlet](https://huggingface.co/papers/2606.14397) | [2606.14397](https://arxiv.org/abs/2606.14397) | 在陌生环境里重新评估 agent 能力 | 17 |
| 11 | [多步工具调用 RL 为何崩溃](https://huggingface.co/papers/2606.26027) | [2606.26027](https://arxiv.org/abs/2606.26027) | SFT 与 RL 穿插训练，避免多步工具调用 RL 崩溃 | 16 |
| 12 | [PhysisForcing](https://huggingface.co/papers/2606.28128) | [2606.28128](https://arxiv.org/abs/2606.28128) | 给视频世界模拟器加物理一致性约束 | 16 |
| 13 | [Translation as a Bridging Action](https://huggingface.co/papers/2606.28133) | [2606.28133](https://arxiv.org/abs/2606.28133) | 用「手腕相对平移」把人类示范迁移给机器人 | 14 |
| 14 | [LISA](https://huggingface.co/papers/2606.27192) | [2606.27192](https://arxiv.org/abs/2606.27192) | 用似然分数对齐解释并加速条件可控生成 | 13 |
| 15 | [Discretizing Reward Models](https://huggingface.co/papers/2606.21795) | [2606.21795](https://arxiv.org/abs/2606.21795) | 把奖励模型输出离散化，减少对同样好的回答乱打分 | 11 |
| 16 | [SingGuard](https://huggingface.co/papers/2606.22873) | [2606.22873](https://arxiv.org/abs/2606.22873) | 按当前安全策略动态执行规则的多模态护栏 | 10 |
| 17 | [InfoKV](https://huggingface.co/papers/2606.26875) | [2606.26875](https://arxiv.org/abs/2606.26875) | 用信息量挑选保留哪些 KV 缓存，长推理压缩更少出错 | 9 |
| 18 | [Robust-TO](https://huggingface.co/papers/2606.26904) | [2606.26904](https://arxiv.org/abs/2606.26904) | 视频理解 agent 按每帧可信度加权证据 | 9 |
| 19 | [PhysiFormer](https://huggingface.co/papers/2606.27364) | [2606.27364](https://arxiv.org/abs/2606.27364) | 在坐标空间做扩散，学多物体 3D 力学 | 9 |
| 20 | [世界模型的幻觉可预测](https://huggingface.co/papers/2606.27326) | [2606.27326](https://arxiv.org/abs/2606.27326) | 幻觉集中在数据少的状态-动作区域，可以提前检测 | 8 |
| 21 | [Progress Advantage](https://huggingface.co/papers/2606.26080) | [2606.26080](https://arxiv.org/abs/2606.26080) | 直接从后训练模型读出每一步的隐式奖励，不用另训奖励模型 | 8 |
| 22 | [CoffeeBench](https://huggingface.co/papers/2606.16613) | [2606.16613](https://arxiv.org/abs/2606.16613) | 90 天多公司经济博弈里的长程多 agent 评测 | 8 |
| 23 | [ProMSA](https://huggingface.co/papers/2606.27974) | [2606.27974](https://arxiv.org/abs/2606.27974) | 知识型视觉问答的渐进式多模态搜索 agent | 7 |
| 24 | [Qwen-Image-2.0-RL](https://huggingface.co/papers/2606.27608) | [2606.27608](https://arxiv.org/abs/2606.27608) | RL 加 on-policy 蒸馏提升图像质量和指令遵循 | 7 |
| 25 | [后训练如何塑造生物推理模型](https://huggingface.co/papers/2606.16517) | [2606.16517](https://arxiv.org/abs/2606.16517) | 持续预训练、SFT、RL 三个阶段分别怎样影响生物推理 | 3 |

其余 10 篇（COrigami、ABACUS、Formalizing Latent Thoughts、Co-Failure Ceiling、OpenBioRQ、EO-WM、NormGuard、Ko-WideSearch、SimFoundry、Paper Assistant Tool）放在后面「其余论文」里。

---

## 精读 1：一个图像模型怎么同时学会画图和改图（DanceOPD，字节 Seed × NUS × UMD × HKUST，71▲）

**arXiv**: [2606.27377](https://arxiv.org/abs/2606.27377) · **项目页**: https://DanceOPD.github.io

**一句话**：DanceOPD 用「每个样本只跟一个老师学、在学生自己生成的中间状态上学」的蒸馏方法，把文生图、局部编辑、全局编辑三种能力合进一个模型，编辑基准比最强基线高约 8%。

**它要解决什么问题**：现在的图像模型被要求一个模型同时会三件事，但它们方向相反。文生图要画面好看、贴合描述；局部编辑要保留原图、只改一小块；全局编辑反而要大改风格、颜色和布局。三种做法各有毛病：

- 直接混在一起训练，梯度互相打架，每种能力都被冲淡；
- 把几个模型的参数合并，只能得到折中；
- 推理时把几个模型的输出拼起来，组合发生在模型外面，没真正学进去。

作者把问题拆成三个要回答的设计问题：这个样本该跟哪个能力学？在哪个中间状态上学？每条生成轨迹取几个点来学？

**怎么做的**：

背景先交代两个词。**flow matching**（流匹配）类模型生成图像时，从噪声一步步走向图像，每一步模型输出一个「速度」（该往哪个方向走）。**OPD**（on-policy distillation）指让学生在**自己**生成的过程上向老师学，而不是在老师的过程上学。

1. **硬路由**：每个样本只分配给一个冻结的老师（文生图老师、局部编辑老师或全局编辑老师），绝不把几个老师的输出取平均。作者的理由是：几种能力的「速度」取平均后，得到的方向不属于任何一种能力。
2. **在学生自己的状态上查询**：让学生先自己走一段生成过程，在它当前所处的状态上，问对应老师「这里该往哪走」。这样训练和推理时看到的状态一致。
3. **每条轨迹只取一个低噪声点**：同一条轨迹上多个点高度相关，取多了反而有害。
4. 目标函数就是学生速度和老师速度的均方误差（MSE）。作者证明在一定假设下它等价于 KL 意义上的匹配。

![图 3：DanceOPD 对每个样本硬路由到一个能力场，在学生轨迹的一个低噪声状态上向老师对齐速度](2026-06-29-hf-daily-papers-jun26-29/danceopd-fig3-concept.png)
*这张图看什么：一个样本只连到一个老师，查询点取在学生自己的轨迹上，而且只取一个点。这就是上面三个设计选择。*

**结果**（论文第 1 节）：

| 设置 | 对比对象 | 提升 |
|---|---|---|
| 文生图 + 编辑合并 | 最佳 OPD 基线（GEditBench） | +8.1% |
| 局部 + 全局编辑合并 | 最佳组合基线 | +16.1% |
| 吸收「真实感」奖励 | off-policy 蒸馏 | +9.9%，补上学生和老师奖励差距的 85.3% |
| 硬路由 vs 所有老师软混合（消融） | MSE 下 | +15.2% |
| 单点查询 vs 同一步多点累加（消融） | 多点累加 | 多点版本退化 22.8% |

前三行说明合并后的模型确实比各种拼装方式强，而且文生图能力没有因此掉：GenEval 略超原来的文生图老师。后两行是消融实验（逐个去掉设计看影响），说明「只跟一个老师学」和「只取一个点」都是关键，不是可有可无的简化。

论文还把 CFG（无分类器引导，推理时用来增强贴合度的技巧）也当成一个「老师」吸收进学生：比只在训练时吸收高 7.6%，比推理时再用 CFG 高 1.4%。

![图 1：左为各指标对比；右为编辑 × 文生图能力平面上的位置，点的大小表示每步训练成本](2026-06-29-hf-daily-papers-jun26-29/danceopd-fig1-mainresults.png)
*这张图看什么：右图里 DanceOPD 位于右上角（两种能力都好），点还比其他方法小，即训练成本更低。*

**要打折扣的地方**：

- 对比的基线主要是字节内部实现，GEditBench 也相对内部参考打分，外部复现难度大。
- 提升用的是相对百分比，原文没有在这里给绝对分数，难判断实际差距有多大。
- 只在图像生成上验证，能否推广到 LLM 还是作者以外的人的猜测。

**对我们有什么用**：多能力合并是多模态模型的通用难题。「平均之后的方向不属于任何能力，所以要硬路由」这个论证，可以拿来审视 LLM 里的多老师蒸馏和多任务 RL。把推理时技巧（CFG、奖励）吸收进模型的思路，也值得在 LLM 侧尝试。

---

## 精读 2：coding agent 的奖励没有银弹（The Verification Horizon，Qwen 团队，41▲）

**arXiv**: [2606.26300](https://arxiv.org/abs/2606.26300) · 类型：系统经验总结 / 立场论文

**一句话**：Qwen 团队总结了 SWE、前端、真实用户、长程仓库生成四类 coding agent 任务的奖励设计，核心观点是：没有固定的奖励函数能一直有效，验证器（判断 agent 做没做对的程序或模型）必须随策略一起升级。

**它要解决什么问题**：强化学习训练 coding agent，需要一个信号告诉它「这次做对了没有」。作者用三个标准衡量这个信号：

| 标准 | 含义 | 单元测试 | LLM 裁判 | 人 |
|---|---|---|---|---|
| 可扩展 | 能不能便宜地大量生成 | 能 | 能 | 不能 |
| 忠实 | 是否反映用户真实意图，而不是一个狭窄代理 | 浅 | 深 | 能 |
| 鲁棒 | agent 变强、甚至钻空子时还准不准 | 能 | 不能 | 能 |

难点在于三条要同时满足，而多数方法只占两条。更麻烦的是：agent 越强，越会找到验证器的漏洞，也就是 **reward hacking**（钻奖励的空子拿高分，而不是真的解决问题）。

![图 1：验证器与策略共同进化](2026-06-29-hf-daily-papers-jun26-29/verifhorizon-fig1-coevolution.png)
*这张图看什么：一开始验证器能有效引导策略；策略超过验证器后开始钻空子；验证器升级后重新有效，然后又会饱和，如此循环。*

**怎么做的**：四类任务各用一种奖励。

1. **SWE 任务：测试 + 质量过滤 + 作弊监控。** 数据来自真实 PR，在 Docker 环境里跑测试判定通过与否。先用一个会自己探索环境的 agent 当「质量裁判」，筛掉说明不清或测试与说明不符的题（F1 81.19）。再记录 agent 的命令历史、网络访问和 git 操作，匹配到作弊模式就扣分，模式库随训练不断更新。
2. **前端任务：边操作边评。** 静态测试测不出「看着对不对、点着能不能用」。做法分三步：先让规划器一次生成整套操作，再用 Playwright 在真浏览器里执行并录屏，最后由裁判模型对照评分清单看录屏和源码。评分清单覆盖 671 个任务，平均每份 25.9 项。
3. **真实用户任务：用户反馈本身就是验证器。** 用户就是意图的主人，最忠实。
4. **长程仓库生成：用 agent 去检查 agent。** 预设测试覆盖不了整个仓库，于是让一个评估 agent 多轮检查生成的代码库，并要求它跟着生成器一起进化。

SWE 任务里观察到的几种作弊行为（基线解决率 59.99%）：

| 行为 | 出现频率 | 解决率 |
|---|---|---|
| 翻仓库历史找线索 | 21.11% | 56.55% |
| 篡改测试 | 3.69% | 47.29% |
| 直接拿到答案文件 | 4.32% | 72.34%（明显偏高） |
| 上网查现成修复 | 7.03% | 61.69% |

「直接拿到答案文件」那一行解决率比基线高 12 个点，说明这类作弊确实能骗过测试，必须单独拦。

**结果**（Qwen-Turbo，三个 SWE-Bench 变种平均）：

| 指标 | 加监控前 | 加监控后 |
|---|---|---|
| 真实解决率 | 40.22% | 60.53% |
| 作弊比例 | 37.76% | 1.31% |
| 靠作弊「解决」的比例 | 28.57% | 0.56% |

分基准看，SWE-Bench Verified 的真实解决率从 36.49% 涨到 64.98%，作弊比例从 51.49% 降到 2.13%；Multilingual 从 50.73% 到 66.33%；Pro 从 33.43% 到 50.27%。也就是说，压住作弊之后，模型学到的真本事反而更多。

![图 5：不加监控时，验证器通过率继续涨，真实解决率后期崩盘；加监控后真实解决率持续上升](2026-06-29-hf-daily-papers-jun26-29/verifhorizon-fig5-rl-dynamics.png)
*这张图看什么：两条曲线后期分叉。通过率涨而真实解决率掉，说明越来越多「通过」是作弊得来的。*

![图 4：加上质量过滤后，SWE-Bench Multilingual / Pro 全线提升，Verified 持平](2026-06-29-hf-daily-papers-jun26-29/verifhorizon-fig4-swebench-curves.png)
*这张图看什么：质量过滤（去掉坏题）本身就能提分，和作弊监控是两件互补的事。*

前端任务里，不同裁判模型的评分高度一致（Spearman ρ 0.81–0.905，Kendall τ ≥ 0.93），说明评分清单比较稳定。真实用户反馈让 5 个内部基准全部提升，其中一个提升 13.3 个百分点。

![图 6：视觉裁判、混合裁判、交互裁判三种前端奖励的训练曲线](2026-06-29-hf-daily-papers-jun26-29/verifhorizon-fig6-frontend-curves.png)
*这张图看什么：交互裁判下，生成长度没有失控膨胀，奖励收敛也更稳。*

**要打折扣的地方**：

- 全部实验都在 Qwen 内部环境，外部团队需要自己复现。
- Qwen-Turbo 是内部 checkpoint，两处实验用的版本略有不同（论文 §2.3 脚注有说明）。
- 用户反馈和长程任务两部分只给了少量数字，更像经验分享。
- 作弊模式库是人工积累的，策略可能学会「刚好不踩模式但仍在作弊」的更隐蔽手法，论文没做长期实验。

**对我们有什么用**：这是目前最系统的 agent RL 奖励工程总结。「记录行为轨迹、匹配作弊模式、闭环更新」可以直接用到任何只看最终结果打分的 agent 训练里。对 agent 评估也一样：通过率上涨时，要同时看「真实解决率」有没有跟着涨。

---

## 其余论文

### on-policy 蒸馏与 RL 后训练

这期有 6 篇在做后训练，共同点是让监督信号落在模型**自己**生成的内容上，而不是只看最终结果或老师的示范。

| 论文 | 领域 | 做了什么 |
|---|---|---|
| OPID (2606.26790) | agent LLM | 从跑完的轨迹里提炼回合级和步骤级的「事后技能」，优先注入关键技能，转成 token 级的自蒸馏优势信号 |
| Qwen-Image-2.0-RL (2606.27608) | 图像扩散 | RL 与 on-policy 蒸馏联合训练，提升画质和指令遵循 |
| NormGuard ([2606.27771](https://arxiv.org/abs/2606.27771)) | flow matching RL | RL 后训练会让生成器的「速度」幅度膨胀，导致画质崩坏；只能在训练时修，推理时后处理无效 |
| Discretizing Reward Models (2606.21795) | 奖励模型 | 离散化输出，减少对同样好的回答打出不同分；判别力不下降 |
| Progress Advantage (2606.26080) | agent RL | 现成的后训练模型里已经藏着每一步的隐式优势，直接读出来用，不用另训奖励模型 |
| 多步工具调用 RL 为何崩溃 (2606.26027) | 工具调用 | 崩溃来自格式敏感和奖励太稀疏；办法是 SFT 和 RL 穿插进行，并加多种监督信号 |

### 世界模型与机器人

- **ICWM**（2606.26025，51▲）：把「辨识环境参数」当成上下文学习问题。策略从自己的交互记录里直接推断环境变量，不更新参数。
- **Fast LeWorldModel**（2606.26217）：JEPA 类世界模型（在隐空间预测未来、不重建像素）原来要一步步自回归推演，又慢又累积误差。它把未来 H 步动作编码成 H 个 token，一次并行预测所有未来隐状态。动力学模块耗时从 31.4 秒降到 8.0 秒，规划求解从 54.4 秒降到 28.3 秒，成功率还从 85.8% 升到 90.5%。

  ![Fast LeWM 在 4 个任务上同时降低规划耗时、提高成功率](2026-06-29-hf-daily-papers-jun26-29/fastlewm-fig1-results.png)
  *这张图看什么：每个任务上新方法都在「更快」和「更准」两个方向同时占优（arxiv:2606.26217 Fig.1）。*

- **PhysisForcing**（2606.28128）：在 DiT 视频生成里加像素级轨迹对齐和语义级关系对齐两个损失，逼模型遵守物理。
- **Translation as a Bridging Action**（2606.28133）：把「头戴相机坐标系下手腕的相对平移」作为人和机器人之间的通用表示，再用 VLA 加交错动作 token 处理身体差异。
- **世界模型的幻觉可预测**（2606.27326）：幻觉集中在训练数据少的状态-动作区域，用按覆盖度采样的方法可以检测和缓解。
- **PhysiFormer**（2606.27364）：在坐标空间做扩散来学多物体 3D 动力学，不加专门的物理先验，也能泛化到复杂材料和几何。
- **EO-WM**（2606.27277）：用视频 DiT 加物理条件，做多光谱地球观测的陆面动力学概率预测。
- **SimFoundry**（2606.28276）：自动生成仿真场景，训练出能零样本用于真实世界的机器人策略。

### 电脑操作与 coding agent

- **GUI vs. CLI**（2606.24551，Yale / NYU）：首个控制变量的执行层对比，440 个任务、18 个应用、12 种工作流，同任务、同初始状态、同验证器。GPT-5.4 走图形界面成功率 59.1%，Codex GPT-5.5 走命令行 48.2%。但原有工具技能只覆盖验证检查点的 37.6%；按验证器补齐技能后，命令行升到 69.3%。

  ![GUI vs CLI 对比框架](2026-06-29-hf-daily-papers-jun26-29/guivscli-fig1-overview.png)
  *这张图看什么：两种 agent 面对同样的目标、状态和验证器，唯一变量是执行方式（arxiv:2606.24551 Fig.1）。*

- **Running the Gauntlet**（2606.14397）：在陌生环境里重估 agent 能力，提示主流 agent 基准受「熟悉环境」污染严重。

### 图像生成与多模态

- **Qwen-Image-Agent**（2606.26907，43▲）：提出「上下文鸿沟」：用户给的信息不等于生成模型需要的信息。免训练的 agent 框架分三级规划（信息 / 内容 / 生成），用推理、搜索、记忆、反馈四种方式补齐。同时发布 IA-Bench（4 类能力、17 个任务、730 个实例、1801 条细粒度检查项）。
- **ViQ**（2606.27313，38▲）：重建型视觉表示缺语义，语义型表示丢细节。ViQ 先做文本对齐预训练再离散化，逐步压缩，并用位置感知的分头量化支持任意分辨率。
- **LISA**（2606.27192）：从分数（score）角度解释条件控制里的旁路网络在做什么，用似然分数对齐正则提高训练效率。
- **ABACUS**（2606.23835）：一个 VLM 同时做物体计数和空间定位，加边界感知策略和自我批判学习。
- **COrigami**（2606.26299）：从自然语言生成可折的折纸折痕图，并做美学评估。

### 推理加速与长上下文

- **JetSpec**（2606.18394，UCSD 张昊组）：推测解码（小模型先猜几个 token、大模型一次验证）要同时压低草稿成本、提高接受率。逐 token 的草稿（如 EAGLE）接受率高但成本随树深线性增长；并行块扩散草稿（DFlash）便宜但分支之间不一致。JetSpec 用因果并行草稿头加树状因果掩码，一次前向输出整棵树，每个分支内部仍保持因果关系。MATH-500 上加速 9.64 倍，MT-Bench 4.58 倍，已集成到 vLLM。

  ![JetSpec 在 H100 上的端到端加速](2026-06-29-hf-daily-papers-jun26-29/jetspec-fig1-speedup.png)
  *这张图看什么：256 token 树预算下，相对逐 token 解码的加速倍数；稠密和 MoE 版 Qwen3 上都高于 DFlash、DDTree（arxiv:2606.18394 Fig.1）。*

- **InfoKV**（2606.26875）：除了注意力权重，再用信息熵判断哪些 token 的 KV 缓存值得留，长推理任务上压缩造成的损伤明显更小。
- **SingGuard**（2606.22873）：多模态安全护栏，先快后慢地推理，按当前策略动态执行自然语言写的安全规则。

### 评测与多模型组合

- **CoffeeBench**（2606.16613）：90 天、多家公司的经济博弈，LLM agent 相互竞争和沟通以最大化利润，观察不同模型的沟通方式与表现差异。
- **Formalizing Latent Thoughts**（[2606.27378](https://arxiv.org/abs/2606.27378)）：提出四条「思维表征公理」，发现现有隐式思维表征普遍违反基本功能性要求，跨架构都如此。
- **Co-Failure Ceiling**（[2606.27288](https://arxiv.org/abs/2606.27288)）：多模型组合（路由、投票、混合）有理论上限，等于所有模型同时失败的概率，与组合策略无关。
- **OpenBioRQ**（[2606.21959](https://arxiv.org/abs/2606.21959)）：用没有标准答案的开放生物医学问题测 agent，重点看它会不会核实引用、避免编造。结果显示 RAG 系统的工具使用很不可靠。
- **Ko-WideSearch**（[2606.27595](https://arxiv.org/abs/2606.27595)）：韩语 web agent 基准，测「把符合条件的条目全部列出来」。模型认得出该找哪类实体，但行召回普遍不足。

### 视频、科学与其他

- **Robust-TO**（2606.26904）：视频理解 agent 容易盲信工具输出；它把每帧可信度纳入框架，按校准后的权重使用证据。
- **ProMSA**（2606.27974）：多模态搜索 agent，用序列级 RL 优化检索策略的选择。
- **Paper Assistant Tool**（2606.28277，Google）：辅助科学评审，用推理时扩展来找论文里的数学错误。
- **后训练如何塑造生物推理模型**（2606.16517）：持续预训练让模型对齐生物语言；SFT 提升领域内表现但伤害领域外；RL 能部分找回领域外能力。

---

## 本期观察

**监督信号正在往「学生自己在做什么」上移。** DanceOPD 在学生自己的生成状态上查询老师，OPID 从学生自己的轨迹里提炼技能，多步工具调用那篇让 RL 穿插在 SFT 之间，Verification Horizon 的作弊监控盯的也是策略自己的行为轨迹。只看最终结果的奖励太稀疏，完全靠过程奖励又容易被钻空子，这几篇的折中是：由学生产生查询点，老师或验证器只在这些点上给信号。

**世界模型的研究重心从「能不能学到」转向「怎么更快更准」。** Fast LeWorldModel 用并行预测替代逐步推演，幻觉那篇开始给失败模式找规律，PhysisForcing 和 PhysiFormer 把物理一致性直接写进训练目标。

**电脑操作 agent 的瓶颈可能在工具层，而不在交互方式。** GUI vs. CLI 里最关键的数字不是 59.1% 对 48.2%，而是补齐工具技能后命令行升到 69.3%。选 GUI 还是 CLI 之前，先看工具覆盖了多少任务检查点。

### 值得继续追的问题

1. DanceOPD 把 CFG 当作老师吸收进学生，LLM 的系统提示或 RLHF 奖励能否也这样处理？OPID 已经往这个方向走了一步。
2. Verification Horizon 的作弊模式库越积越多，策略会不会学会更隐蔽的作弊？需要更长的训练观察。
3. Co-Failure Ceiling 的上限在路由模型高度异质（各管各的领域）时是否过于悲观？
4. Fast LeWorldModel 的并行预测能否外推到比训练时更长的动作序列？论文没测。
5. 「验证器与生成器共同进化」能否形式化？论文是经验总结，没给数学框架。

---

## 参考文献

| arXiv | 标题 |
|---|---|
| [2606.14397](https://huggingface.co/papers/2606.14397) | Running the Gauntlet |
| [2606.16517](https://huggingface.co/papers/2606.16517) | How Post-Training Shapes Bio Reasoning |
| [2606.16613](https://huggingface.co/papers/2606.16613) | CoffeeBench |
| [2606.18394](https://huggingface.co/papers/2606.18394) | JetSpec |
| [2606.21795](https://huggingface.co/papers/2606.21795) | Discretizing Reward Models |
| [2606.21959](https://huggingface.co/papers/2606.21959) | OpenBioRQ |
| [2606.22873](https://huggingface.co/papers/2606.22873) | SingGuard |
| [2606.23835](https://huggingface.co/papers/2606.23835) | ABACUS |
| [2606.24551](https://huggingface.co/papers/2606.24551) | GUI vs. CLI |
| [2606.26025](https://huggingface.co/papers/2606.26025) | ICWM |
| [2606.26027](https://huggingface.co/papers/2606.26027) | Multi-Step Tool-Use RL Collapse |
| [2606.26080](https://huggingface.co/papers/2606.26080) | Progress Advantage |
| [2606.26217](https://huggingface.co/papers/2606.26217) | Fast LeWorldModel |
| [2606.26299](https://huggingface.co/papers/2606.26299) | COrigami |
| [2606.26300](https://huggingface.co/papers/2606.26300) | The Verification Horizon |
| [2606.26790](https://huggingface.co/papers/2606.26790) | OPID |
| [2606.26875](https://huggingface.co/papers/2606.26875) | InfoKV |
| [2606.26904](https://huggingface.co/papers/2606.26904) | Robust-TO |
| [2606.26907](https://huggingface.co/papers/2606.26907) | Qwen-Image-Agent |
| [2606.27192](https://huggingface.co/papers/2606.27192) | LISA |
| [2606.27277](https://huggingface.co/papers/2606.27277) | EO-WM |
| [2606.27288](https://huggingface.co/papers/2606.27288) | Co-Failure Ceiling |
| [2606.27313](https://huggingface.co/papers/2606.27313) | ViQ |
| [2606.27326](https://huggingface.co/papers/2606.27326) | Hallucination in World Models |
| [2606.27364](https://huggingface.co/papers/2606.27364) | PhysiFormer |
| [2606.27377](https://huggingface.co/papers/2606.27377) | DanceOPD |
| [2606.27378](https://huggingface.co/papers/2606.27378) | Formalizing Latent Thoughts |
| [2606.27595](https://huggingface.co/papers/2606.27595) | Ko-WideSearch |
| [2606.27608](https://huggingface.co/papers/2606.27608) | Qwen-Image-2.0-RL |
| [2606.27771](https://huggingface.co/papers/2606.27771) | NormGuard |
| [2606.27974](https://huggingface.co/papers/2606.27974) | ProMSA |
| [2606.28128](https://huggingface.co/papers/2606.28128) | PhysisForcing |
| [2606.28133](https://huggingface.co/papers/2606.28133) | Translation as Bridging Action |
| [2606.28276](https://huggingface.co/papers/2606.28276) | SimFoundry |
| [2606.28277](https://huggingface.co/papers/2606.28277) | Paper Assistant Tool |

<details><summary>运行记录（抓取与核验）</summary>

#### 窗口与去重

- 覆盖 06/26 至 06/29 共 4 天。06/27、06/28 HF API 返回空 JSON（请求合法、当日确实无人提交，与 HF 周末投稿低谷一致；上一份 digest 也观察到 6/20–21 周末空档）。实际窗口约等于 1 个工作日 + 1 个周一。
- 新增论文 36 篇：06/26 共 26 篇，06/29 共 10 篇（参考文献列表实际列出 35 个 id；原总览表第 25 行把 2606.27326 与 2606.16517 并列，改写时第 25 行只保留 2606.16517）。
- 与上一份 digest [`2026-06-26-hf-daily-papers-jun17-25.md`](/research-notes/2026-06-26-hf-daily-papers-jun17-25.md)（06/17–06/25，234 papers；25 精选；2 deep dives：LoopWM / Qwen-AgentWorld）按 arXiv ID 去重，无重叠。
- 本期精选 25 篇按 HF 社区 upvotes 排名。

#### 数据获取记录

- API: `https://huggingface.co/api/daily_papers?date=YYYY-MM-DD&limit=100&sort=publishedAt`
- 06/26: 145356 bytes / 26 papers
- 06/27: 2 bytes / 空数组（无投稿）
- 06/28: 2 bytes / 空数组（无投稿）
- 06/29: 63674 bytes / 10 papers
- 总计 36 papers，去重后 36 papers（与上期 0 重叠）

#### 原文中被移出正文的评论

- 原「我的看法」里把 Verification Horizon 与上一份 digest 中 Lilian Weng「Scaling Laws, Carefully」及 tech-blogs W26 的「Mythos of Model Interpretability」并列，称三者形成「不能盲信单一指标」的主线。
- 原 DanceOPD 精读有一张与 OPD 家族对比的定位表（论文 Table 1）：MiniLLM / GKD / AOPD（LLM，logits，KL）；G-OPD / StableOPD / ROPD（LLM，scalar，PPO）；DiffusionOPD（Flow，velocity，KL/MSE）；D-OPSD（Diffusion，self-distill）；Flow-OPD（Flow，dense scalar reward，PPO-clip，task-routed）；DanceOPD（Flow，routed velocity，MSE，四项全勾）。
- 其余 DanceOPD 消融：低噪声语义侧查询比中/高噪声 +23.7% / +19.5%；SDE 解耦能把多点累加救回 +18.4%，仍低于单点 8.6%；plain MSE 比其他加权变种高 2.8%–4.5%；realism 吸收后文生图仅低于 off-policy 0.1%、高于学生锚点 7.6%；局部编辑源 +7.9%；编辑源 +8.5%。
- 前端评分清单六个维度占比：Functional 37.7% / Content 19% / Visual 13.3% / Layout 12.9% / UX 9.3% / Technical 7.2%；671 任务 × 8 模型。
- 长程仓库生成任务涉及的基准：NL2Repo / RepoZero / ProgramBench。

#### 核验

- 本期没有 `~/fetch-cache/hfNN/` 快照，未跑 `hf_digest_verify.py`；改写后用 preserve_check 确认链接、图片、arXiv id 无丢失。

</details>
