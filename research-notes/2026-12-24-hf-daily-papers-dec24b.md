# HF 每日论文 · 12 月 24 日下午：agent 照着网站点一遍再复刻，最强的也只过 26% 测试；后训练「忘掉的事实」多数是采样少了

> 本份覆盖 12-24（周四）白天新进入 Hugging Face Daily Papers 的 13 篇论文。同日早上那份见 [[2026-12-24-hf-daily-papers-dec24]]。

## 今天看什么

- **让 agent 只用浏览器探索一个网站，再离线复刻出来，现在的前沿模型远远做不到。** [WebsiteBench](https://huggingface.co/papers/2612.39766)（滑铁卢大学、UBC 等）给 70 个全栈网站、每题 16 小时，用 4.7 万个隐藏测试打分。最好的 Claude Opus 5.5 只过 26.1%；单页请求能过 71%，多步交互流程只过 22%。**最值得读。**
- **失败不只是「没看到」：agent 实际操作过的有状态流程，近九成照样没做对。** 同一篇里，agent 在参考站点上碰过的下单、发帖这类会改变数据的流程，提交后 89.7% 仍失败。多数模型还会远早于 16 小时就自己收工。
- **说「后训练让 LLM 忘了某个事实」之前，先多采几次样。** [Did Your LLM Really Forget?](https://huggingface.co/papers/2612.38888)（纽伦堡工大、特伦托大学等）沿后训练全程追踪单个事实的召回概率。对被判「遗忘」的事实，把采样次数翻倍就推翻 27% 的判定，翻四倍推翻 48%。
- **具身模型从实验室到真实工作，最难的是新物体位置和新动作。** [EmbodiGrade](https://huggingface.co/papers/2612.34004)（HF 机构 LongCat）把泛化拆成 10 个维度，评了 21 个模型。换背景、换相机、换机器人相对好应付。

## 论文总览

| # | 论文 | 一句话 | ▲ |
|---|---|---|---|
| 1 | [WebsiteBench: Can AI Agents Rebuild Websites Through Browser Exploration?](https://huggingface.co/papers/2612.39766) | agent 只靠浏览器探索复刻 70 个全栈网站，最好 26.1% | 136 |
| 2 | [EmbodiGrade](https://huggingface.co/papers/2612.34004) | 把具身泛化拆成 10 个受控维度，分少样本、零样本、上下文学习三条赛道 | 34 |
| 3 | [Did Your LLM Really Forget?](https://huggingface.co/papers/2612.38888) | 后训练中单个事实的召回概率来回波动，二值「遗忘」判定被采样噪声放大 | 14 |
| 4 | [Meta-Learning Adaptations for Pretrained Language Models](https://huggingface.co/papers/2612.23287) | 小网络把 32 个样例一次性变成冻结 LLM 某层的权重更新 | 1 |
| 5 | [What does utm_source=chatgpt.com on a visit prove?](https://huggingface.co/papers/2612.28568) | 实测这个链接标签不能证明 ChatGPT 引用过你的页面 | 1 |
| 6 | [OmniSpeak](https://huggingface.co/papers/2612.35372) | 从整帧视频一步定位「谁在说话、在哪、何时」 | 1 |
| 7 | [Neural Cellular Automata for Combinatorial Optimization](https://huggingface.co/papers/2612.37874) | 学一个局部更新规则解图上的组合优化，跨图族迁移更好 | 1 |
| 8 | [What Attention Attends to in Hyperbolic PDE Operator Learning with PITT](https://huggingface.co/papers/2612.39322) | 用干预实验检查 PDE Transformer 的注意力是否沿特征线回溯 | 1 |
| 9 | [The Geometry of Identity（GAIN-GS）](https://huggingface.co/papers/2612.33904) | 把 3D 高斯的实例分割改成直接给每个高斯分类 | 0 |
| 10 | [B2B-Parts-Rec](https://huggingface.co/papers/2612.36801) | 首个公开的 B2B 工业零件采购推荐数据集 | 0 |
| 11 | [Who Is on the Pitch Matters](https://huggingface.co/papers/2612.37769) | 足球动作预测里用球员能力描述代替球员 ID | 0 |
| 12 | [The Economic and Financial Foundational Ontology（EFFO）](https://huggingface.co/papers/2612.39004) | 把经济学结论连到模型、测量与证据假设的本体 | 0 |
| 13 | [Session Master Kit](https://huggingface.co/papers/2612.39690) | 让编码 agent 跨多个会话长期自主运转的协调工具包 | 0 |

## 精读 1：agent 能不能靠浏览器探索复刻一个网站（WebsiteBench，136▲）

**一句话**：WebsiteBench 让 agent 只通过浏览器探索一个看不到源码的网站，在 16 小时内写出离线可运行的复制品，再用 46,916 个隐藏测试检查外观和行为。8 个前沿模型的通过率在 7.3%–26.1% 之间，差距集中在会改变数据的多步流程上。

**它要解决什么问题**：现有基准把两件事分开测。网页 agent 基准（WebArena 这类）测「在现成网站上完成任务」；网站生成基准（Design2Code 这类）测「照着截图或需求文档写页面」。真实工作里常见的是第三种：没有文档，只能自己去点、去试，从行为里反推规则。

比如一个注册表单，看一眼只知道有哪些输入框。哪些输入合法、账号重启后还在不在，只有实际操作才知道。作者想测的是 agent 能不能**主动探索出隐藏规则，再把它实现出来**。

**怎么做的**：

- **70 个参考网站**：16 位 Web 开发专家按 Amazon、Fandango、Notion、LinkedIn 等 9 类常见服务的核心功能，各做一个本地复制品。外部依赖换成本地替身，比如本地邮箱收验证码、本地支付沙盒。每个站一人搭建、另一人独立审查并写隐藏测试。
- **只给浏览器**：agent 通过受限的浏览器网关访问参考站。能点、能填表、能截图、能取图片和字体，但拿不到 JavaScript、CSS、HTML 源码。16 小时内可以随时回去看参考站。
- **三层隐藏测试**：T1 请求层 2,841 个，直接发 HTTP 请求查单页响应；T2 浏览器层 39,765 个，用 Playwright 和 Browser Use 跑端到端流程，其中约四分之一还要截图比对（SSIM 低于 0.99 直接判零分）；T3 系统层 4,310 个，查重启后的数据持久化等。每个测试只有过或不过，没有部分分。
- **统一 harness**：7 个模型跑在 Claude Code 里，GPT-6.1 Sol 跑在 Codex CLI 里，任务说明和预算一致。另有代码相似度审计，防止 agent 直接拷参考站。

![图 1：WebsiteBench 任务流程（论文 Figure 1）](2026-12-24-hf-daily-papers-dec24b/websitebench-fig1-overview.png)

**这张图看什么**：上半是任务三步。(a) 专家搭好封闭的参考站；(b) agent 在 16 小时内用浏览器探索、写代码、自测；(c) 隐藏测试给冻结的提交打分，中途没有任何反馈。下半是作者从轨迹里总结的三种失败：探索不够深、看到了却实现不对、提前收工。

**结果**：

| 模型 | 总分 | 单页请求 T1 | 多步流程 T2 | 平均花费 |
|---|---|---|---|---|
| Claude Opus 5.5 | 26.1% | 71.2% | 21.8% | $305 |
| GPT-6.1 Sol | 20.2% | 59.7% | 15.9% | $36 |
| Claude Opus 5 | 17.1% | 58.8% | 12.9% | $202 |
| GLM-5.3-Flash（开源最好） | 14.7% | 42.6% | 11.4% | $5 |
| Qwen3.8-Max（最低） | 7.3% | 28.7% | 4.1% | $10 |

所有模型单页请求都比多步流程高 3–7 倍。也就是说，**页面路由和静态内容大多能抄出来，背后的业务逻辑抄不出来**。T2 占全部测试的 85%，所以总分排名和 T2 排名完全一致。

花钱多不等于分高。Opus 5.5 比 GPT-6.1 Sol 多用 8 倍 token、8.5 倍花费，只多 5.9 分。GLM-5.3-Flash 和 DeepSeek-V4.1-Flash 每题不到 5 美元，分数却超过每题 75 美元的 Grok 4.6。

![图 2：探索与实现的差距（论文 Figure 5）](2026-12-24-hf-daily-papers-dec24b/websitebench-fig5-exploration.png)

**这张图看什么**：(a) 蓝条是只读流程（浏览、搜索）的完成率，橙条是有状态流程（下单、发帖等会改数据的）的完成率，青条是写第一行代码前完成的有状态流程。每个模型橙条都远短于蓝条。分最高的两个模型动手前只探索了 6.2% 和 9.2%，大部分探索是边写边做的。(b) agent 在参考站上实际操作过的有状态流程，提交后仍失败的比例，合计 89.7%。(c) 完整走通一个流程，对应测试通过率高 8.2 个百分点；只打开过页面，没有正向作用。

作者还做了三个补充实验：

- **给人类探索记录**：18 个网站上给 Grok 4.6 喂专家的探索轨迹，平均分从 2.8% 升到 9.8%。但提升主要来自「原来连站都起不来的，现在能起来了」，有状态逻辑依然基本做不对。
- **逐条核对需求**：人工审计 20 条 Grok 4.6 轨迹，111 条需求满足「看到了、改了代码、被测试覆盖」。其中只有 1 条完全做对。
- **强制别提前停**：在 Lowe's 一站用 Claude Code 的 `/goal` 和退出钩子逼 agent 做完端到端自检再退。运行时间从 1.0 小时变 10.9 小时，分数从 0% 变 31.2%。

**要打折扣的地方**：

- 每个模型每个站只跑 1 次，单题方差无法估计。作者用按站点的 bootstrap 检查了排名稳定性，但这不能替代多次运行。
- 浏览器网关剥掉了 JS/CSS 源码，这比真实场景更难；SSIM 0.99 的截图阈值很严，几个像素的渲染差异就会让一个功能正确的测试判零。
- 人类轨迹实验和 `/goal` 实验都只用了 Grok 4.6，后者只有 1 个网站，只能算案例。
- 轨迹分析给出的是相关性，作者自己也在局限里写明不是因果。

**对我们有什么用**：

- 这是目前少见的「探索 → 推断规格 → 实现」一体化 agent 基准。做遗留系统迁移、竞品功能复刻、内部工具重写时，agent 面对的正是没有文档的黑盒。可以直接拿它的三层测试思路做内部验收。
- 「提前收工」是可以用 harness 修的。`/goal` 加退出钩子这个案例说明，在 agent 退出前强制跑有状态流程和重启后持久化检查，代价是多花时间和 token，收益可能很大。我们自己的长任务 agent 也值得加这种退出闸门。
- 只读和有状态的差距提醒我们：评估 agent 写的 Web 应用时，不要只看页面能不能打开，要专门测「改了数据之后、重启之后」的行为。

## 精读 2：后训练真的让 LLM 忘了事实吗（Did Your LLM Really Forget?，14▲）

**一句话**：作者对 3 个开源模型的 55 个后训练中间检查点、每个问题采 128 次答案，逐个事实追踪「答对的概率」。结论是单个事实的召回概率在后训练中反复涨落，而常用的「采样里一次都没答对就算忘了」会把大量采样噪声当成遗忘。

**它要解决什么问题**：后训练（SFT、DPO、RL 等）通常不教新知识，但可能让模型忘掉预训练学到的事实，也就是灾难性遗忘。以往的测法有两个毛病。

- **只看总准确率**：一部分事实变好、一部分变差，总数可能不变，遗忘被掩盖。
- **只比两个检查点、只用贪心解码或很少的采样**：一个事实这次没答对，可能只是运气。中间检查点上它也可能先掉下去、后来又回来。

作者想回答：单个事实的召回到底稳不稳？「遗忘」有多少是真的？

**怎么做的**：

- **定义「知道」**：一个事实的知识量 = 模型采样出正确答案的概率。实际用 128 次采样估计，用判分模型看答案对不对。
- **追踪全程**：用公开了中间检查点的 Olmo-3-7B、SmolLM3-3B、K2-Horizon-7B，共 55 个检查点。题目来自 EntityQuestions、SimpleQA Verified 和 Incompressible Knowledge Probes 三个事实问答集。
- **排除数据泄漏**：在后训练数据里查被测事实，Olmo 只有 0.5%、SmolLM3 2.5%、K2 为 0。再拿完全无关的数学数据微调，事实召回照样有涨有跌。
- **和纯噪声对照**：假设召回概率不变，用二项分布模拟 1 万条轨迹，看观测到的涨落有多少是采样本身造成的。
- **提出一个保守的遗忘量**：用 Clopper–Pearson 置信区间，取「基座模型召回概率的下界」除以「后训练模型召回概率的上界」，再取 log2，单位是比特。1 比特表示召回概率至少减半。0 次答对不再直接判「忘了」，只给一个不太高的上界。

![图 3：测遗忘的四个坑（论文 Figure 1）](2026-12-24-hf-daily-papers-dec24b/forget-fig1-teaser.png)

**这张图看什么**：从左到右。总准确率会掩盖有涨有跌；只比首尾两个检查点会漏掉中间的起伏；同一个模型采 8 次，一次 2 次答对、一次 0 次答对，后者会被误判为遗忘；作者的办法是看基座下界和后训练上界是否分开，分开多少比特就证实丢了多少。

**结果**：

| 发现 | 数字 |
|---|---|
| 相邻检查点间单个事实召回的均方根波动 | 1.7%–10.9%，是纯采样噪声的 1.3–3.6 倍（9 组全部显著） |
| 「先忘后又想起」的事实比例，观测与纯噪声模拟相比 | 9 组里 5 组无显著差异（如 K2-Horizon SimpleQA 观测 22.6%，模拟 26.0%） |
| 6,633 次「先忘后想起」事件中逐个检验显著下降的 | 43 次（0.65%） |
| 被判遗忘的事实，后训练模型采样翻 2 倍 / 4 倍后推翻判定 | 平均 27.3% / 47.7% |
| 基座 1 次、后训练 1024 次采样时推翻判定 | 94.7%–99.5% |
| 新指标要求连续 4 个检查点都证实丢失 ≥1 比特后，后续仍被证实 | 90.9%–100% |

前两行说明：**召回概率本身确实在变**，不全是噪声；但「0 次答对 = 忘了」这种二值判定，大部分是噪声造成的。一个事实在 128 次里答对 1–4 次，统计上和 0 次分不出来。

第四、五行是最实用的结论。用同样的采样次数比较前后两个模型，会系统性高估遗忘；后训练模型多采几次，很多「忘掉的」事实就回来了。

新指标的代价是采样少时什么也证明不了。少于 16 次采样时它一个遗忘都不证实；采到 1024 次，三个模型各证实 182、267、185 个事实丢了至少 1 比特。

![图 4：多采样能推翻多少「遗忘」（论文 Figure 5）](2026-12-24-hf-daily-papers-dec24b/forget-fig5-recovery.png)

**这张图看什么**：横轴是后训练模型的采样次数相对基座的倍数，纵轴是原本判为遗忘、加采样后被推翻的比例。三个数据集、三个模型的曲线都在 4 倍附近过半，到 1024 倍接近 100%。这说明二值遗忘的数量很大程度上取决于你采了多少次。

**要打折扣的地方**：

- 测的是「能不能说出来」的可提取知识。模型内部可能还存着、只是说不出来，这篇不管。
- 只覆盖 3–9B 级开源模型（外加 Qwen3.5-35B-A3B 和附录里一个前沿模型的扩展），题目全是维基数据类的短答案事实，不代表推理能力或工具使用能力的遗忘。
- 用 LLM 判答案对错，判分误差会混进召回概率。
- 新指标很保守，采样少时会低估遗忘。它适合「证实确实丢了」，不适合「证明没丢」。

**对我们有什么用**：

- 我们自己做微调或评测「微调有没有伤到知识」时，别只比前后两个检查点的准确率，也别用贪心解码一次定输赢。至少给后训练模型多采样几次，或者用置信区间判断。
- 这对「遗忘式安全」也是提醒。作者在结论里指出，事实召回会自己回来，那么靠后训练「删除」某个知识，测出来的删除效果也可能被高估。
- 做持续训练监控时，可以借用它的思路：连续几个检查点都证实下降才报警，而不是看到一次掉点就报警。

## 其余论文

### 具身与感知

- **[EmbodiGrade](https://huggingface.co/papers/2612.34004)（34▲）**：把具身泛化拆成 10 个受控维度，建了 568 个实验室任务和 50 个真实工作任务，分少样本（每题 10 条人类示范微调）、零样本、上下文学习（测试时看一条示范，不更新参数）三条赛道。还提出一个开环指标 IWDE，在仿真和真机数据上与闭环实测排名的相关系数都超过 0.9，可作为闭环测试的廉价替代。21 个模型里，新物体位置和新动作最难，背景、相机、机器人本体的变化相对好应付。
- **[OmniSpeak](https://huggingface.co/papers/2612.35372)（牛津大学，1▲）**：以往找「谁在说话」要先检测人脸、跟踪、再分类，多级串联。OmniSpeak 先预训练图像各区域与声音的同步关系，再用基于 query 的解码器从整帧视频直接输出说话人位置和是否在说话。六个定位基准上都超过多级流水线，另发布了 21.9 小时的电影标注集 MovieTalk。
- **[The Geometry of Identity](https://huggingface.co/papers/2612.33904)（GAIN-GS，KAIST，0▲）**：3D 高斯泼溅（用大量带颜色的 3D 高斯点表示场景）做实例分割时，以往靠渲染出的 2D 掩码监督，被遮挡和内部的高斯学不好。它把 2D 掩码按中位深度对应到表面高斯，再跨视角汇总标签，最后用场景内分类器补齐没被约束的高斯，并改为按每个高斯打分来评测完整性。

### LLM 与 agent 工程

- **[Meta-Learning Adaptations for Pretrained Language Models](https://huggingface.co/papers/2612.23287)（1▲）**：训练一个 790 万参数的「经验更新器」，预测每个样例该怎样改冻结 LLM 的某一层，再用岭回归合成一次更新，之后分类不用再把样例塞进提示。53 个公开任务、每任务 32 个样例，准确率 74.9%，比直接提示高 4.7 个百分点（95% 区间 0.8–8.7）。同一层特征上的线性分类器反而更高（77.8%），但标签被污染时掉得更多；在一个私有报销分类任务上，默认强度的更新在两个时间段反而降低了准确率。
- **[Session Master Kit](https://huggingface.co/papers/2612.39690)（0▲）**：一个让编码 agent 跨多个会话持续运转的开源工具包。一个长期主会话负责规划和审查，多家模型的 worker 写代码，人只做决定；任务和问答记在只追加的账本里，主会话交接说明没更新时用钩子阻止上下文压缩。作者一人在 4 个项目中使用，账本里 1,498 个任务完成 1,409 个，主会话每次请求的平均上下文从约 38 万 token 降到 18.5 万。这是单人经验报告，没有对照组。
- **[What does utm_source=chatgpt.com on a visit prove?](https://huggingface.co/papers/2612.28568)（1▲）**：很多 SEO 文章把访问链接里的 `utm_source=chatgpt.com` 当成「ChatGPT 引用了你的页面」的证据。作者在一个小网站上预先登记实验方案再测：ChatGPT 网页版回答里的链接点开都带这个标签；把网址贴给它、让它原样返回时，即使是它的爬虫从没请求过的页面或 404 地址，返回的链接也带标签；Claude 网页版的点击既无标签也无 referrer，Perplexity 和 Gemini 有 referrer 无标签。所以这个标签不能证明引用。样本只有一个站、一个账号、几天，作者也说是描述性结果。

### 优化、科学计算与图

- **[Neural Cellular Automata for Combinatorial Optimization](https://huggingface.co/papers/2612.37874)（纽约大学，1▲）**：图上的组合优化以往靠模拟退火这类手写局部搜索，或者学一个解的分布。NCA-CO 学一个所有变量共享的小网络，每个变量只看邻居状态来更新自己，用多步展开后的最终目标值无标签训练，允许中途变差。7 个基准、21 组同等时间对比里 20 组最好或并列最好，换到没见过的图族也比其他神经求解器稳。
- **[What Attention Attends to in Hyperbolic PDE Operator Learning with PITT](https://huggingface.co/papers/2612.39322)（1▲）**：检查解偏微分方程的 Transformer 的注意力是否真的沿「特征线」（信息在双曲方程里传播的路径）往回找。在多激波 Burgers 方程上，屏蔽特征线上的注意力，误差比屏蔽同等数量的对照位置高 57–263 倍，说明确实用到了。但在其他设置下回溯只是部分成立，预先登记的总体判定是否定的，而且注意力并没有比参数量相当的卷积更准。

### 推荐、金融与体育

- **[B2B-Parts-Rec](https://huggingface.co/papers/2612.36801)（0▲）**：推荐系统研究几乎全是 B2C 数据。这是首个公开的大规模 B2B 工业零件采购数据集，来自食品饮料制造业的企业网络，6 年、24,512 个订单、285,919 行。特点是热门极度集中、季节性强、复购远多于发现新品。作者给出把 SASRec 和 LightGBM 串起来、加入机器兼容性和购买时间等特征的两阶段重排基线，比现有序列推荐基线明显更好。
- **[The Economic and Financial Foundational Ontology](https://huggingface.co/papers/2612.39004)（EFFO，0▲）**：经济学和金融研究里，同一个词可能指不同的量，两项研究「互相印证」也可能其实共用同一个识别假设。EFFO 是一个本体（1,905 个类），把经济命题连到它依赖的模型、测量和证据假设上，并带一个可执行的「证据闸门」判断一项结论能否被拿来佐证另一项。在 8 种配置里，闸门只在 1 种下允许「独立佐证」。
- **[Who Is on the Pitch Matters](https://huggingface.co/papers/2612.37769)（0▲）**：预测足球持球者下一步动作时，以往要么把球员当成可互换的，要么用球员 ID，数据少时会过拟合。这篇用球员赛前俱乐部赛季的几项统计和评分描述每个人，在 2022 世界杯转播追踪数据上，动作类型和传球对象的预测都变好，对训练中没见过的球员也有效。作者还发现转播追踪数据给镜头外球员的位置估计用了未来帧，修正这一泄漏后约五分之二的「提升」消失。

## 本期观察

**agent 的瓶颈正在从「做不了」变成「不知道自己没做完」。** WebsiteBench 里多数模型 5 小时内就自己停了，16 小时的预算大量浪费；在 Lowe's 一站强制自检后分数从 0 变 31%。Session Master Kit 走的是同一个方向：靠账本和钩子把「还有什么没做」显式记下来，而不是指望模型自己记得。harness 里的退出闸门和任务账本，可能比换更大的模型更划算。

**评测里的「0 分」需要多问一句是不是采样不够。** Did Your LLM Really Forget? 说明，后训练模型 128 次采样里一次没答对，也可能只是运气，多采几倍就有一半判定被推翻。WebsiteBench 每个模型每站只跑 1 次，同样有这个问题，只是作者用 bootstrap 部分弥补。读这两天的 agent 和训练论文时，单次运行、二值判定的结论都值得打折。

**「看到」和「做到」之间差得很远。** WebsiteBench 里 agent 碰过的有状态流程九成没实现对，给了人类探索轨迹也只是让站能起来。EmbodiGrade 在具身上看到类似的现象：换背景、换相机这类「看起来不一样」的变化好处理，新物体位置和新动作这类需要真正改变行为的维度最难。

## 留给后续的问题

- WebsiteBench 的 `/goal` 加退出钩子只在 1 个站、1 个模型上试过。在全部 70 个站上系统加上「退出前跑有状态自检」，分数能涨多少？
- Did Your LLM Really Forget? 发现事实召回在无关的数学微调后也会涨。这种「没教却变好」的机制是什么，是否和输出格式或拒答倾向的变化有关？
- EmbodiGrade 的开环指标 IWDE 与闭环排名相关性超过 0.9，在更多真机任务上是否依然成立？如果成立，具身评测成本能降多少？

## 参考文献

| arXiv | 标题 |
|---|---|
| [2612.39766](https://huggingface.co/papers/2612.39766) | WebsiteBench: Can AI Agents Rebuild Websites Through Browser Exploration? |
| [2612.34004](https://huggingface.co/papers/2612.34004) | EmbodiGrade: Benchmarking Embodied Generalization from Lab Skills to Real-World Works |
| [2612.38888](https://huggingface.co/papers/2612.38888) | Did Your LLM Really Forget? Measuring Factual Recall During LLM Post-Training |
| [2612.23287](https://huggingface.co/papers/2612.23287) | Meta-Learning Adaptations for Pretrained Language Models |
| [2612.28568](https://huggingface.co/papers/2612.28568) | What does utm_source=chatgpt.com on a visit prove? Measurements on one site, December 2026 |
| [2612.35372](https://huggingface.co/papers/2612.35372) | OmniSpeak: Holistic Speaker Grounding of Who, Where, and When in the Wild |
| [2612.37874](https://huggingface.co/papers/2612.37874) | Neural Cellular Automata for Combinatorial Optimization |
| [2612.39322](https://huggingface.co/papers/2612.39322) | What Attention Attends to in Hyperbolic PDE Operator Learning with PITT |
| [2612.33904](https://huggingface.co/papers/2612.33904) | The Geometry of Identity: Geometry-Anchored Instance Segmentation for Every Gaussian |
| [2612.36801](https://huggingface.co/papers/2612.36801) | B2B-Parts-Rec: A Novel Dataset to Study Business-to-Business Recommendation Problems |
| [2612.37769](https://huggingface.co/papers/2612.37769) | Who Is on the Pitch Matters: Skill-Aware Intention Forecasting from Broadcast Tracking in Soccer |
| [2612.39004](https://huggingface.co/papers/2612.39004) | The Economic and Financial Foundational Ontology: From Economic Claims to Warranted Conclusions |
| [2612.39690](https://huggingface.co/papers/2612.39690) | Session Master Kit: Running a Long-Lived Autonomous Loop |

<details><summary>运行记录（抓取与核验）</summary>

- 运行开始 2026-12-24 17:41 UTC（`date -u`，周四）；`runlog check` 输出 `RUNLOG OK`，7 天窗口内无漏跑。当日早班 `2026-12-24-hf-daily-papers-dec24.md`（快照 `hf101`，07:57 UTC）已存在，本份为当日第二份，后缀 `b`。早班那份未改。
- 抓取目录 `hf102/`（先在 `/tmp/hf102`，抓取与下载完成后 `cp -a` 到 `~/fetch-cache/hf102`，之后缓存只读未改）。读取约 17:42 UTC，取 12-11、12-14…12-25 共 13 个桶。复制时入库脚本仍在运行，所以缓存里的 `add.log` 和 `add_*.log` 只是部分日志。

#### 桶读数

| 桶 | hf101 | hf102（本次） | 新增 | 消失 |
|---|---|---|---|---|
| 12-11 … 12-18 | 50/48/48/39/46/58 | 同左 | 0 | 0 |
| 12-19、12-20 | 0 / 0 | 0 / 0 | — | — |
| 12-21、12-22、12-23 | 36 / 54 / 56 | 同左 | 0 | 0 |
| 12-24 | 26 | 40 | 14 | 0 |
| 12-25 | 非列表 | 非列表（错误对象：`"date" must be less than or equal to "2026-12-24T00:00:00.000Z"`） | — | — |

#### 抓取前的预测（`hf102/PREDICTION.txt`，与抓取同一条命令、先于 `curl` 写入）

| 预测 | 区间 | 实测 | 结果 |
|---|---|---|---|
| 12-24 桶 | +10，[+3,+20]；消失 0–2 | +14；消失 0 | 成立 |
| 12-23 桶 | +0–2；消失 0–1 | +0；消失 0 | 成立 |
| 12-22 及更早 | +0–1；消失 0–1 | +0；消失 0 | 成立 |
| 12-25 桶 | 非列表 | 非列表 | 成立 |
| A | 点 11，[3,22] | 14 | 成立 |

#### 去重两个口径

| 口径 | 定义 | 数值 |
|---|---|---|
| A | 相对 `hf101` 新出现的 id | 14（全部在 12-24 桶） |
| B | 这 14 篇中没被任何 `research-notes/`、`tech-blogs/`、`weekly/` 笔记引用过的 id | 13 |

- A 与 B 差的 1 篇是 Concentrated Gradients Amplify Forgetting：12-23 下午它从 12-23 桶消失，本次重新出现在 12-24 桶。它已在 12-23 早班那份写过，本份不再处理，正文和参考文献都不列。
- 精读全文：2612.39766、2612.38888 的 `huggingface.co/papers/{ID}.md` 都是真全文（168,104 / 120,386 字节，不是 52,630 字节外壳，开头是 `Title:`）。所需表格（WebsiteBench Table 2；遗忘论文 Table 1、3、4、5）在 md 中完整。
- 配图：WebsiteBench 取 HTML `<img src>` 的 `2612.39766v1/fig01overview.png`（Figure 1）和 `<object data>` 的 `2612.39766v1/fig05exploration.svg`（Figure 5，cairosvg 转 1600 px 宽 PNG）；另下载过 `fig04resources.svg`，未使用。遗忘论文取 `2612.38888v1/teaser.svg`（Figure 1）和 `knowledge_recovery_scaling_forgetting_recovery_multiplier_average.svg`（Figure 5），都用 cairosvg 转 PNG；另下载过 `fact_recall_accuracy_delta_from_min.png`（Figure 2），未使用，已从笔记目录删掉。
- 精读 1 结果表的「平均花费」取自 Table 2 的 Cost 列（四舍五入到美元）；「3–7 倍」按 T1/T2 逐模型算出（3.3–7.0）。精读 2 结果表「1.3–3.6 倍」按 Table 3 的 Obs.RMS / Sim.RMS 算出；末行取 Table 5 的 m=4 列。
- 同源聚合：本批 13 篇单位互不相同，没有同一项目多篇的情况。EmbodiGrade 的单位只按 HF organization 字段写作「LongCat」，未做进一步推断。
- 精读 1 的标签：总览表里的链接文字用英文原题全称（核验 ② 要求链接文字与原题对得上）。

- 入库：13 个 id 后台逐个跑 `add_paper.py --no-index --delay 0`，间隔 20 秒，13 个全部 `added 1`，库 3922→3935 条；最后重建 `references/README.md`。
- 核验（`hf_digest_verify.py`，第一次跑时 ② 有 2 处链接文字用了简称 GAIN-GS、EFFO，⑤ 有 6 篇尚未入库；改链接文字、等入库完成后重跑）：

```
① ids cited 13 not in window []   [checked 12-24 17:48 UTC vs snapshot ~/fetch-cache/hf102 (13 buckets, mtime 12-24 17:41–12-24 17:41 UTC)]
② References label↔title mismatches 0
③ figs referenced 4 unresolved [] unreferenced []
④ table rows 13 upvote mismatches []   [vs snapshot ~/fetch-cache/hf102 (13 buckets, mtime 12-24 17:41–12-24 17:41 UTC)]
⑤ 正文引用 13 个 id、不在 references.bib 里 0 []
```

</details>
